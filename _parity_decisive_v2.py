"""DECISIVE v2 — power-boosted coverage-vs-conditioning experiment on sparse parity.

Why v2 (diagnosis of v1, results/decisive_parity/parity_decisive.json):
  Of 28 compositions, 20 NEVER grok (conditioning < 0.023) and only 5 sit in the
  transition band. 168 runs -> only 41 grok events; the CIs are wide because most
  runs are pure censored mass carrying no timing signal. Worse, WITHIN the naive
  transition band conditioning and coverage are ~0.88 collinear, so densifying the
  band alone would DE-identify the partial correlation.

v2 design (fixes both):
  1. STRATIFIED MATCHED-COVERAGE sampling. Bin the (coverage) axis; inside each
     coverage bin pick compositions spanning the FULL conditioning range (15-27x
     within a bin, verified offline). This is the explicit matched-coverage /
     opposite-conditioning structure that breaks the collinearity and makes the
     partial correlation identifiable INSIDE the grokking band.
  2. Concentrate samples in the transition band (cond in [~0.02, ~0.12]) so most
     runs land near the grok boundary and contribute events, while keeping a few
     well-conditioned (fast-grok) and collapsed (no-grok) anchors for range.
  3. 8 seeds/composition (pre-registered N_seed), ~40 compositions -> ~320 runs.

Identifiability (full-rank Walsh certificate) is held fixed throughout, exactly
as in v1. Everything else (model, optimizer, budget, uniform test set) matches
train_parity_on_inputs so v1 and v2 are directly comparable.

Usage:
  python _parity_decisive_v2.py --pilot
  python _parity_decisive_v2.py --full --seeds 8 --n_comps 40
"""
import argparse, json, os, time
import numpy as np

from src.parity_conditioning import parity_conditioning, support_pattern_rank
from src.parity_composition import make_test_set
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


def _sig(counts, n_bits, support):
    inp = build_from_counts(counts, n_bits, support, seed=0)[0]
    if not support_pattern_rank(inp, support)["full_rank"]:
        return None
    return parity_conditioning(inp, support), pattern_coverage(inp, support)


def make_count_vectors(train_size, npat, n_comps, seed, n_bits, support,
                       cov_bins=(0.50, 0.62, 0.74, 0.86, 0.98),
                       band=(0.020, 0.125), n_pool=20000):
    """Stratified matched-coverage sampler.

    Build a big Dirichlet pool, keep full-rank comps, then for each coverage bin
    select a spread of compositions across the conditioning range that falls in
    (or near) the transition band. This yields, at each coverage level, low- and
    high-conditioning compositions -> partial correlation identified in-band.

    Also always include:
      - a uniform anchor (max coverage, well conditioned, fast grok),
      - a couple of collapsed anchors (very low cond, no grok) for range.
    """
    rng = np.random.default_rng(seed)
    pool = []  # (counts, cond, cov)
    for _ in range(n_pool):
        a = float(np.exp(rng.uniform(np.log(0.05), np.log(10.0))))
        p = rng.dirichlet(np.full(npat, a))
        c = np.maximum(np.round(p * (train_size - npat) + 1).astype(np.int64), 1)
        while c.sum() > train_size:
            c[int(np.argmax(c))] -= 1
        while c.sum() < train_size:
            c[int(np.argmax(c))] += 1
        s = _sig(c, n_bits, support)
        if s is None:
            continue
        pool.append((c, s[0], s[1]))

    picked = []
    # per coverage bin, take a conditioning-spread. If band is given, restrict to it
    # (fine when the grok boundary sits inside the band, as for k=3). If band is None,
    # span the FULL in-bin conditioning range (needed when the boundary is near the
    # band edge, else the spread is compressed and coverage steals the leverage).
    per_bin = max(2, int(round(n_comps / (len(cov_bins) - 1))))
    for lo, hi in zip(cov_bins[:-1], cov_bins[1:]):
        if band is None:
            cell = [pc for pc in pool if lo <= pc[2] < hi]
        else:
            cell = [pc for pc in pool if lo <= pc[2] < hi and band[0] <= pc[1] <= band[1]]
        if len(cell) < 2:
            continue
        cell.sort(key=lambda pc: pc[1])  # by conditioning
        idx = np.linspace(0, len(cell) - 1, min(per_bin, len(cell))).round().astype(int)
        for i in idx:
            picked.append(cell[i])
    # anchors: uniform (well conditioned) + two collapsed
    unif = np.full(npat, train_size / npat)
    su = _sig(np.maximum(np.round(unif).astype(np.int64), 1), n_bits, support)
    if su is not None:
        c = np.maximum(np.round(unif).astype(np.int64), 1)
        while c.sum() > train_size: c[int(np.argmax(c))] -= 1
        while c.sum() < train_size: c[int(np.argmax(c))] += 1
        picked.append((c, su[0], su[1]))
    collapsed = sorted(pool, key=lambda pc: pc[1])[:2]
    picked.extend(collapsed)

    # dedup by (cond,cov) signature
    seen = set()
    out = []
    for c, cond, cov in picked:
        key = (round(cond, 5), round(cov, 4))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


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
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--n_comps", type=int, default=40)
    ap.add_argument("--support", default="0,3,7")
    ap.add_argument("--band", default="0.020,0.125",
                    help="transition-band conditioning range lo,hi (k=3 default; k=4 use ~0.008,0.045)")
    ap.add_argument("--cov_bins", default="0.50,0.62,0.74,0.86,0.98")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/decisive_parity_v2/parity_decisive_v2.json")
    args = ap.parse_args()

    support = tuple(int(x) for x in args.support.split(","))
    band = None if args.band.lower() == "none" else tuple(float(x) for x in args.band.split(","))
    cov_bins = tuple(float(x) for x in args.cov_bins.split(","))
    npat = 1 << len(support)
    if args.pilot:
        args.n_comps = 12; args.seeds = 3

    count_vecs = make_count_vectors(args.train_size, npat, args.n_comps, seed=123,
                                    n_bits=args.n_bits, support=support,
                                    cov_bins=cov_bins, band=band)
    prepared = []
    for ci, c in enumerate(count_vecs):
        inp0 = build_from_counts(c, args.n_bits, support, seed=0)[0]
        cert = support_pattern_rank(inp0, support)
        if not cert["full_rank"]:
            continue
        prepared.append({"cid": ci, "counts": c.tolist(),
                         "conditioning": parity_conditioning(inp0, support),
                         "coverage": pattern_coverage(inp0, support),
                         "full_rank": True})
    prepared.sort(key=lambda p: p["conditioning"])
    for i, p in enumerate(prepared):
        p["cid"] = i
    print(f"{len(prepared)} full-rank compositions; "
          f"cond {min(p['conditioning'] for p in prepared):.5f}..{max(p['conditioning'] for p in prepared):.5f}  "
          f"cov {min(p['coverage'] for p in prepared):.3f}..{max(p['coverage'] for p in prepared):.3f}", flush=True)

    test_ds = make_test_set(args.n_bits, support, size=1024, seed=999)
    total = len(prepared) * args.seeds

    # resume from any existing checkpoint (match on the prepared conditioning values)
    records, done_cids = [], set()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        try:
            prev = json.load(open(args.out))
            if (len(prev.get("compositions", [])) == len(prepared) and
                    all(abs(a["conditioning"] - b["conditioning"]) < 1e-9
                        for a, b in zip(prev["compositions"], prepared))):
                records = prev["records"]
                # only treat a comp as done if all its seeds are present
                from collections import Counter
                cnt = Counter(r["cid"] for r in records)
                done_cids = {ci for ci, n in cnt.items() if n >= args.seeds}
                records = [r for r in records if r["cid"] in done_cids]
                print(f"resuming: {len(records)} runs / {len(done_cids)} comps done", flush=True)
        except Exception as e:
            print(f"(no usable checkpoint: {e})", flush=True)

    def save():
        json.dump({"records": records, "compositions": prepared, "support": list(support),
                   "n_bits": args.n_bits, "train_size": args.train_size, "steps": args.steps,
                   "seeds": args.seeds}, open(args.out, "w"), indent=2)

    t0 = time.time()
    done = len(records)
    for comp in prepared:
        if comp["cid"] in done_cids:
            continue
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
            if done % 8 == 0 or done == total:
                ev = sum(r["event"] for r in records)
                print(f"[{done}/{total}] {time.time()-t0:.0f}s cid={comp['cid']} "
                      f"cond={comp['conditioning']:.4f} cov={comp['coverage']:.3f} onset={onset} ev={event} "
                      f"| total_events={ev}", flush=True)
        save()  # checkpoint after every composition

    save()
    ev = sum(r["event"] for r in records)
    print(f"\nWrote {args.out} ({len(records)} runs, {ev} events, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
