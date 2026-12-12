"""Eval-frequency sensitivity: is onset detection sensitive to how often
test accuracy is polled? The paper's existing "onset-threshold family" robustness
check (Appendix) varies the detection threshold tau and window W but always reads
them off a trajectory logged at eval_every=100. This script logs trajectories at a
FINE granularity (eval_every=20) once per run, then re-applies the SAME detect_onset
(tau=0.95, W=3) after subsampling that trajectory to emulate eval_every in
{20 (native), 100 (paper default), 200, 500}. No retraining across the eval_every
grid -- one dense trajectory per run, subsampled to emulate coarser polling, so it can only
delay detection (by construction), and we ask whether it delays it by enough to
change the conditioning ranking or the grok/no-grok event pattern.

Usage: python _eval_freq_sensitivity.py --seeds 4 --device cuda
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from _robustness import make_ladder
from _parity_decisive import build_from_counts
from src.parity_composition import make_test_set
from src.onset import detect_onset
from src.parity_task import ParityMLP, seed_everything, device_from_string

FINE_EVAL_EVERY = 20
EMULATED = [20, 100, 200, 500]


def train_dense(train_inputs, train_labels, test_inputs, test_labels, n_bits, width,
                 depth, lr, weight_decay, steps, seed, device):
    seed_everything(seed)
    dev = device_from_string(device)
    tx = torch.tensor(train_inputs, dtype=torch.float32, device=dev)
    ty = torch.tensor(train_labels, dtype=torch.long, device=dev)
    ex = torch.tensor(test_inputs, dtype=torch.float32, device=dev)
    ey = torch.tensor(test_labels, dtype=torch.long, device=dev)
    model = ParityMLP(n_bits, width, depth).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.CrossEntropyLoss()
    eval_steps, test_accs = [], []
    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = crit(model(tx), ty)
        loss.backward()
        opt.step()
        if step % FINE_EVAL_EVERY == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                acc = (model(ex).argmax(-1) == ey).float().mean().item()
            eval_steps.append(step)
            test_accs.append(acc)
    return eval_steps, test_accs


def subsample(eval_steps, test_accs, emulated_every):
    stride = max(1, round(emulated_every / FINE_EVAL_EVERY))
    return eval_steps[stride - 1::stride], test_accs[stride - 1::stride]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_bits", type=int, default=16)
    ap.add_argument("--train_size", type=int, default=512)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/robustness/eval_freq_sensitivity.json")
    args = ap.parse_args()
    support = (0, 3, 7)
    test = make_test_set(args.n_bits, support, 2048, 999)
    ladder = make_ladder(args.n_bits, support, args.train_size)
    print("ladder conditioning:", [f"{c[1]:.4f}" for c in ladder], flush=True)

    per_run = []  # one dense trajectory per (rung, seed)
    t0 = time.time()
    for ci, (c, cond, cov) in enumerate(ladder):
        for s in range(args.seeds):
            inp, lab = build_from_counts(np.array(c), args.n_bits, support, seed=s)
            es, ta = train_dense(inp, lab, test.inputs, test.labels, args.n_bits,
                                  256, 2, 1e-3, 1e-2, args.steps, s, args.device)
            per_run.append({"rung": ci, "conditioning": cond, "coverage": cov,
                             "seed": s, "eval_steps": es, "test_acc": ta})
            print(f"[rung {ci} seed {s}] cond={cond:.4f} done ({time.time()-t0:.0f}s)", flush=True)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump({"per_run": per_run, "ladder_conditioning": [c[1] for c in ladder]},
                   open(args.out, "w"), indent=2)

    print("\n=== Onset detection under emulated eval_every (tau=0.95, W=3) ===")
    summary = {}
    for every in EMULATED:
        rows = []
        for r in per_run:
            es, ta = subsample(r["eval_steps"], r["test_acc"], every)
            res = detect_onset(es, ta, threshold=0.95, window=3)
            rows.append({"rung": r["rung"], "conditioning": r["conditioning"],
                         "onset": res.onset_step, "event": 0 if res.censored else 1,
                         "onset_or_max": res.onset_step if not res.censored else res.max_step})
        conds = np.array([x["conditioning"] for x in rows])
        onsets = np.array([x["onset_or_max"] for x in rows], dtype=float)
        events = [x["event"] for x in rows]
        rho = spearmanr(conds, onsets).statistic
        by_rung = {}
        for x in rows:
            by_rung.setdefault(x["rung"], []).append(x["event"])
        pattern = [f"{np.mean(by_rung[k]):.2f}" for k in sorted(by_rung)]
        summary[str(every)] = {"spearman_cond_onset": float(rho), "event_pattern": pattern,
                                "n_events": int(sum(events)), "n": len(rows)}
        print(f"emulated eval_every={every:4d}: Spearman(cond,onset)={rho:+.3f}  "
              f"events={sum(events)}/{len(rows)}  pattern={pattern}")

    json.dump({"per_run": per_run, "ladder_conditioning": [c[1] for c in ladder],
               "summary": summary}, open(args.out, "w"), indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
