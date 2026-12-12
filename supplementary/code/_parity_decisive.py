"""DECISIVE coverage-vs-conditioning experiment on sparse parity.

Substrate rationale: on Z/pZ the output-Fourier conditioning is structurally a
function of the output marginal, so conditioning and coverage are near-collinear
(the reason coverage tied/beat conditioning in FIG05). Sparse parity's Walsh
design uses all 2^k-1 subset characters, so at MATCHED pattern-marginal entropy
(coverage) the minimum eigenvalue (conditioning) still varies up to ~250x. That
decoupling makes a partial correlation identifiable: we can ask whether onset
follows conditioning controlling for coverage, and vice versa.

Design:
  - support k=3 (8 patterns, 7 characters). Every pattern present -> full rank
    (identifiability HELD FIXED throughout).
  - Compositions: build a training set directly from a pattern-count vector f.
    We generate f from (a) a graded grid and (b) Dirichlet draws, then KEEP a
    stratified set that spans the (coverage, conditioning) plane, plus explicit
    matched-coverage / opposite-conditioning pairs.
  - Train tiny MLP, measure grok onset on a fresh uniform test set.
  - Repeat over seeds.

Usage:
  python _parity_decisive.py --pilot   # small, quick gate
  python _parity_decisive.py --full
"""
import argparse, json, os, time
import numpy as np

from src.parity_conditioning import parity_conditioning, support_pattern_rank
from src.parity_composition import ParityDataset, make_test_set
from src.parity_task import ParityConfig, train_parity_on_inputs
from src.onset import detect_onset


def pattern_coverage(inputs, support):
    k = len(support)
    codes = inputs[:, list(support)] @ (1 << np.arange(k))
    counts = np.bincount(codes, minlength=1 << k).astype(np.float64)
    probs = counts / counts.sum()
    pos = probs > 0
    ent = -np.sum(probs[pos] * np.log(probs[pos]))
    return float(np.exp(ent) / (1 << k))


def build_from_counts(counts, n_bits, support, seed):
    """Materialize a parity training set with exactly `counts[c]` rows of support
    pattern c. Non-support bits i.i.d. fair. Labels = parity on support."""
    rng = np.random.default_rng(seed)
    k = len(support)
    total = int(counts.sum())
    inputs = rng.integers(0, 2, size=(total, n_bits), dtype=np.int64)
    support_list = list(support)
    row = 0
    for code in range(1 << k):
        bits = [(code >> j) & 1 for j in range(k)]
        for _ in range(int(counts[code])):
            inputs[row, support_list] = bits
            row += 1
    perm = rng.permutation(total)
    inputs = inputs[perm]
    labels = np.mod(np.sum(inputs[:, support_list], axis=1), 2)
    return inputs, labels


def _counts_signature(counts, n_bits, support):
    inp0, _ = build_from_counts(counts, n_bits, support, seed=0)
    return parity_conditioning(inp0, support), pattern_coverage(inp0, support)


def make_count_vectors(train_size, npat, n_comps, seed, n_bits=16, support=(0, 3, 7),
                       band=(0.004, 0.07)):
    """Generate pattern-count vectors, then STRATIFY into the grokking transition
    band (cond in `band`) while spreading coverage, so a partial correlation is
    identified. Oversample Dirichlet draws, bin by (cond, cov), keep a spread.
    Always include a few well-conditioned (grok-fast) and a few collapsed anchors."""
    rng = np.random.default_rng(seed)
    pool = []  # (counts, cond, cov)

    def add(counts):
        c = np.maximum(np.round(counts).astype(np.int64), 1)
        while c.sum() > train_size:
            j = int(np.argmax(c));  c[j] -= 1
        while c.sum() < train_size:
            c[int(np.argmax(c))] += 1
        cond, cov = _counts_signature(c, n_bits, support)
        pool.append((c, cond, cov))

    # anchors: uniform (well conditioned) and near-collapsed
    add(np.full(npat, train_size / npat))
    f = np.ones(npat); f[0] += train_size; add(f)
    # oversample Dirichlet across concentrations
    for _ in range(n_comps * 25):
        alpha = float(np.exp(rng.uniform(np.log(0.08), np.log(6.0))))
        p = rng.dirichlet(np.full(npat, alpha))
        add(p * (train_size - npat) + 1)

    pool = [pc for pc in pool if _counts_signature(pc[0], n_bits, support)]  # keep all
    # We want the FULL conditioning range (incl. grok-fast well-conditioned comps)
    # AND, at matched coverage, a spread of conditioning. Stratify on a 2D
    # (cond-decile x cov-decile) grid, taking one comp per occupied cell.
    conds = np.array([pc[1] for pc in pool])
    logc = np.log10(np.clip(conds, 1e-4, None))
    lo, hi = logc.min(), logc.max()
    grid = {}
    rng.shuffle(pool)
    for pc in pool:
        cb = int(np.clip((np.log10(max(pc[1], 1e-4)) - lo) / max(hi - lo, 1e-9) * 10, 0, 10))
        vb = int(np.clip(pc[2] * 12, 0, 12))
        grid.setdefault((cb, vb), pc)
    picked = [pc[0] for pc in grid.values()]
    # cap to a reasonable number, keeping the spread (sort by cond so we thin evenly)
    picked_sorted = sorted(grid.values(), key=lambda pc: pc[1])
    if len(picked_sorted) > n_comps:
        idx = np.linspace(0, len(picked_sorted) - 1, n_comps).round().astype(int)
        picked = [picked_sorted[i][0] for i in idx]
    else:
        picked = [pc[0] for pc in picked_sorted]
    return picked


def run_train(inputs, labels, test_inputs, test_labels, cfg):
    _, hist = train_parity_on_inputs(inputs, labels, test_inputs, test_labels, cfg,
                                     early_stop_onset_threshold=0.95, early_stop_onset_window=3)
    res = detect_onset(hist.eval_steps, hist.test_acc, threshold=0.95, window=3)
    onset = res.onset_step if not res.censored else None
    return onset, (0 if res.censored else 1), res.max_step, float(np.max(hist.test_acc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--n_bits", type=int, default=16)
    ap.add_argument("--train_size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--n_comps", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/decisive_parity/parity_decisive.json")
    args = ap.parse_args()

    support = (0, 3, 7)
    npat = 1 << len(support)
    if args.pilot:
        args.n_comps = 8; args.seeds = 3

    count_vecs = make_count_vectors(args.train_size, npat, args.n_comps, seed=123,
                                    n_bits=args.n_bits, support=support)
    # dedup by coverage+conditioning signature via a canonical build (seed 0)
    prepared = []
    for ci, c in enumerate(count_vecs):
        inp0, _ = build_from_counts(c, args.n_bits, support, seed=0)
        cond = parity_conditioning(inp0, support)
        cov = pattern_coverage(inp0, support)
        cert = support_pattern_rank(inp0, support)
        prepared.append({"cid": ci, "counts": c.tolist(), "conditioning": cond,
                         "coverage": cov, "full_rank": cert["full_rank"]})
    # keep only full-rank (identifiability fixed)
    prepared = [p for p in prepared if p["full_rank"]]
    print(f"{len(prepared)} full-rank compositions; "
          f"cond {min(p['conditioning'] for p in prepared):.5f}..{max(p['conditioning'] for p in prepared):.5f}  "
          f"cov {min(p['coverage'] for p in prepared):.3f}..{max(p['coverage'] for p in prepared):.3f}", flush=True)

    test_ds = make_test_set(args.n_bits, support, size=1024, seed=999)
    records = []
    t0 = time.time()
    total = len(prepared) * args.seeds
    done = 0
    for comp in prepared:
        counts = np.array(comp["counts"], dtype=np.int64)
        for seed in range(args.seeds):
            inputs, labels = build_from_counts(counts, args.n_bits, support, seed=seed)
            cfg = ParityConfig(n_bits=args.n_bits, support=support, train_size=int(counts.sum()),
                               test_size=1024, width=256, depth=2, lr=1e-3, weight_decay=1e-2,
                               steps=args.steps, batch_size=0, eval_every=100, seed=seed, device=args.device)
            onset, event, maxstep, bestacc = run_train(inputs, labels, test_ds.inputs, test_ds.labels, cfg)
            records.append({"cid": comp["cid"], "seed": seed,
                            "conditioning": comp["conditioning"], "coverage": comp["coverage"],
                            "onset": onset, "event": event, "max_step": maxstep, "best_test_acc": bestacc})
            done += 1
            if done % 6 == 0 or done == total:
                print(f"[{done}/{total}] {time.time()-t0:.0f}s cid={comp['cid']} seed={seed} "
                      f"cond={comp['conditioning']:.4f} cov={comp['coverage']:.3f} onset={onset} ev={event}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"records": records, "compositions": prepared, "support": support,
               "n_bits": args.n_bits, "train_size": args.train_size, "steps": args.steps,
               "seeds": args.seeds}, open(args.out, "w"), indent=2)
    print(f"\nWrote {args.out} ({len(records)} runs, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
