"""Optimizer-diversity robustness: does the conditioning->grokking
relationship survive under SGD and momentum-SGD, not just AdamW?

The main robustness sweep (_robustness.py / results/robustness/robustness.json)
varies width, depth, learning rate, and weight decay but keeps the AdamW optimizer
fixed. We test whether the relationship holds under different optimizers
(SGD vs AdamW). This script reuses the same conditioning
ladder from _robustness.py and re-runs it under plain SGD and momentum-SGD with a
self-contained training loop. We report Spearman(conditioning, onset) and
the grok-event pattern for each optimizer.

Usage: python _robustness_optim.py --seeds 4 --device cuda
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


def train_with_optimizer(train_inputs, train_labels, test_inputs, test_labels,
                         n_bits, width, depth, lr, weight_decay, steps, seed, device,
                         optimizer_name):
    seed_everything(seed)
    dev = device_from_string(device)
    tx = torch.tensor(train_inputs, dtype=torch.float32, device=dev)
    ty = torch.tensor(train_labels, dtype=torch.long, device=dev)
    ex = torch.tensor(test_inputs, dtype=torch.float32, device=dev)
    ey = torch.tensor(test_labels, dtype=torch.long, device=dev)
    model = ParityMLP(n_bits, width, depth).to(dev)
    if optimizer_name == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "sgd_momentum":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(optimizer_name)
    crit = nn.CrossEntropyLoss()
    eval_steps, test_accs = [], []
    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = crit(model(tx), ty)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1 or step == steps:
            model.eval()
            with torch.no_grad():
                acc = (model(ex).argmax(-1) == ey).float().mean().item()
            eval_steps.append(step)
            test_accs.append(acc)
            if acc > 0.999 and len(test_accs) >= 3 and all(a > 0.95 for a in test_accs[-3:]):
                break
    return eval_steps, test_accs


def eval_optimizer(ladder, n_bits, support, test, seeds, steps, device, optimizer_name, lr):
    rows = []
    for c, cond, cov in ladder:
        ons, evs = [], []
        for s in range(seeds):
            inp, lab = build_from_counts(np.array(c), n_bits, support, seed=s)
            es, ta = train_with_optimizer(inp, lab, test.inputs, test.labels, n_bits,
                                          256, 2, lr, 1e-2, steps, s, device, optimizer_name)
            r = detect_onset(es, ta, 0.95, 3)
            ons.append(r.onset_step if not r.censored else r.max_step)
            evs.append(0 if r.censored else 1)
        rows.append({"conditioning": cond, "coverage": cov,
                     "mean_onset": float(np.mean(ons)), "event_rate": float(np.mean(evs))})
    conds = np.array([r["conditioning"] for r in rows])
    onsets = np.array([r["mean_onset"] for r in rows])
    return rows, float(spearmanr(conds, onsets).statistic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_bits", type=int, default=16)
    ap.add_argument("--train_size", type=int, default=512)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/robustness/robustness_optim.json")
    args = ap.parse_args()
    support = (0, 3, 7)
    test = make_test_set(args.n_bits, support, 2048, 999)
    ladder = make_ladder(args.n_bits, support, args.train_size)
    print("ladder conditioning:", [f"{c[1]:.4f}" for c in ladder], flush=True)

    # SGD needs a larger lr than AdamW to move at a comparable rate.
    settings = [("adamw", 1e-3), ("sgd", 5e-2), ("sgd_momentum", 2e-2)]
    out = {"ladder_conditioning": [c[1] for c in ladder], "settings": {}}
    t0 = time.time()
    for name, lr in settings:
        rows, rho = eval_optimizer(ladder, args.n_bits, support, test, args.seeds,
                                   args.steps, args.device, name, lr)
        out["settings"][name] = {"optimizer": name, "lr": lr, "rows": rows, "spearman_cond_onset": rho}
        ers = " ".join(f"{r['event_rate']:.1f}" for r in rows)
        print(f"[{name} lr={lr}] Spearman(cond,onset)={rho:+.3f}  event_rates=[{ers}]  ({time.time()-t0:.0f}s)", flush=True)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=2)

    rhos = [v["spearman_cond_onset"] for v in out["settings"].values()]
    print(f"\n=== Spearman(cond,onset) across optimizers: {[f'{r:+.3f}' for r in rhos]} ===")


if __name__ == "__main__":
    main()
