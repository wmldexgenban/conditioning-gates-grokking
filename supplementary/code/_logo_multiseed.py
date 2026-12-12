"""Multi-seed LOGO conditioning-ablation causal test.

The dose-graded conditioning ablation uses:
  - draws the removal batch at MULTIPLE removal seeds per dose (n_removal),
  - trains at MULTIPLE init seeds per removal (n_init),
  => multiple onset samples per dose, with confidence intervals and a formal
  monotonicity test.

Identifiability is held fixed (rank-preserving repair keeps the base certificate),
so only conditioning varies with dose. We report, per dose: mean onset delay vs the
base, bootstrap CI, and the excitation (conditioning) of the reduced set. Then we
test monotonicity (isotonic R^2 + Spearman(dose, delay) with bootstrap CI) and,
more to the point, Spearman(conditioning, onset) which is the mechanistic claim.
"""
import argparse, json, os, time
import numpy as np

from src.group_tasks import modular_addition_group, build_full_dataset, sample_full_rank_subset
from src.identifiability import spanning_certificate
from src.logo import build_conditioning_ablation_groups
from src.score import spectral_excitation, g_score
from src.train_grok import TransformerConfig, train_model
from src.onset import detect_onset


def onset_of(train_ds, test_ds, seed, steps, lam, device):
    cfg = TransformerConfig(d_model=128, n_head=4, n_layer=2, d_mlp=256, dropout=0.0,
                            lr=1e-3, weight_decay=lam, batch_size=0, steps=steps,
                            eval_every=100, seed=seed, device=device)
    _, hist = train_model(train_ds, test_ds, cfg,
                          early_stop_onset_threshold=0.95, early_stop_onset_window=3)
    res = detect_onset(hist.eval_steps, hist.test_acc, 0.95, 3)
    return (res.onset_step if not res.censored else None,
            0 if res.censored else 1, res.max_step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=29)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--doses", type=float, nargs="+",
                    default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--n_removal", type=int, default=4)
    ap.add_argument("--n_init", type=int, default=3)  # 4x3 = 12 onset samples/dose
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--base_seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/logo_multiseed/logo_multiseed.json")
    args = ap.parse_args()

    full = build_full_dataset(modular_addition_group(args.p))
    train_size = len(full) // 2
    # Reconstruct a full-rank base subset (the LOGO base). Use output axis skew 0
    # (uniform, well-conditioned) as the frozen candidate family; base groks.
    base = sample_full_rank_subset(full, size=train_size, seed=args.base_seed, skew=0.0, axis="output")
    mask = np.ones(len(full), dtype=bool); mask[base.indices] = False
    test_ds = full.subset(np.flatnonzero(mask))
    base_cert = spanning_certificate(base)
    base_excite = spectral_excitation(base)
    print(f"base: n={len(base)} rank={base_cert.rank} excite={base_excite:.5f}", flush=True)

    # base onset (grok reference), n_init seeds
    base_onsets = []
    for s in range(args.n_init):
        o, ev, mx = onset_of(base, test_ds, seed=s, steps=args.steps, lam=args.lam, device=args.device)
        if ev: base_onsets.append(o)
    base_mean = float(np.mean(base_onsets)) if base_onsets else float(args.steps)
    print(f"base onset mean={base_mean:.0f} (n_grok={len(base_onsets)}/{args.n_init})", flush=True)

    records = []
    t0 = time.time()
    for dose in args.doses:
        for rseed in range(args.n_removal):
            groups = build_conditioning_ablation_groups(
                base, args.p, doses=[dose], budget=args.budget, seed=rseed, preserve_certificate=True)
            remove_idx = list(groups.values())[0]
            keep = np.setdiff1d(np.arange(len(base)), remove_idx)
            reduced = base.subset(keep)
            cert = spanning_certificate(reduced)
            excite = spectral_excitation(reduced)
            for iseed in range(args.n_init):
                o, ev, mx = onset_of(reduced, test_ds, seed=iseed, steps=args.steps, lam=args.lam, device=args.device)
                records.append({
                    "dose": float(dose), "removal_seed": rseed, "init_seed": iseed,
                    "onset": o, "event": ev, "max_step": mx,
                    "conditioning": float(excite),
                    "cert_rank": int(cert.rank), "cert_preserved": bool(cert.rank == base_cert.rank and cert.support == base_cert.support),
                    "delta_onset": (float((o if ev else mx) - base_mean)),
                })
        el = time.time() - t0
        dr = [r for r in records if r["dose"] == dose]
        ev_rate = np.mean([r["event"] for r in dr])
        print(f"dose={dose:.1f} {el:.0f}s excite={excite:.4f} event_rate={ev_rate:.2f} "
              f"mean_delta={np.mean([r['delta_onset'] for r in dr]):.0f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"records": records, "base_mean_onset": base_mean, "base_excite": base_excite,
               "doses": args.doses, "budget": args.budget, "n_removal": args.n_removal,
               "n_init": args.n_init, "p": args.p, "lam": args.lam, "steps": args.steps},
              open(args.out, "w"), indent=2)
    print(f"\nWrote {args.out} ({len(records)} runs, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
