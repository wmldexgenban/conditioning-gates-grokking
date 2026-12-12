# Data Guide

This document describes all datasets in the `data/` directory, their experimental purpose, and their role in the paper.

## Overview

The principal frozen run files store records in a top-level `records` list.
Summary files use experiment-specific top-level objects; their schemas are
described in the relevant section below.

```json
{
  "records": [
    {
      "cid": <int>,
      "seed": <int>,
      "conditioning": <float>,
      "coverage": <float>,
      "onset": <int>,       // first step above 0.95 for 3 evaluations
      "event": <bool>,      // onset detected within the run budget
      "max_step": <int>,
      "best_test_acc": <float>
    }
  ]
}
```

## Main Text Figures

### `parity_teaser/` — Figure 1: Matched Coverage, Opposite Grokking

**Purpose:** Demonstrate that two training sets with nearly identical coverage (0.67 vs 0.69) but 29× different conditioning produce opposite grokking outcomes.

**Key file:**
- `parity_teaser/teaser_curves.json` — learning curves and matched teaser arms

**Metrics used:**
- arm-specific coverage and conditioning values
- stored learning curves and event summaries

**Sample size:** 2 compositions × 16 seeds = 32 runs

---

### `decisive_parity_v2/` — Figure 2: Decisive Dissociation

**Purpose:** Main experiment showing that conditioning predicts grokking controlling for coverage (partial Spearman −0.42), while coverage collapses (+0.01).

**Key files:**
- `decisive_parity_v2/parity_decisive_v2.json` — 43 compositions and 8 seeds per composition
- `decisive_parity_v2/parity_decisive_dense.json` — 75-composition densified replication
- `decisive_parity_v2/hazard_multicov_v2.json` — discrete-time hazard model
- `decisive_parity_v2/nuisance_control.json` — nuisance-control statistics

**Experimental design:**
- All compositions have full-rank Walsh certificate (identifiability fixed)
- Coverage varies approximately 0.147–1.000 in the headline file
- Conditioning varies approximately 0.00223–0.14286
- Fixed k=3 parity, p varies to control coverage

**Metrics used:**
- `records[*].coverage`, `records[*].conditioning`
- `records[*].onset`, `records[*].max_step`
- `records[*].event` (whether the 0.95 / three-evaluation onset rule fired)

**Sample size:** 43 compositions × 8 seeds = 344 runs; 250 events and 94 censored runs.

**Statistical tests:**
- Partial Spearman correlation (controlling for coverage/conditioning)
- Matched-pair Wilcoxon tests
- Discrete-time Cox hazard model

---

### `parity_dose_response/` — Figure 3: Causal Dose-Response

**Purpose:** Causal experiment showing that draining conditioning (at pinned coverage 0.67–0.73) delays and abolishes grokking.

**Key files:**
- `dose_response_merged.json` — 16 dose levels × 16 seeds = 256 runs

**Experimental design:**
- Coverage pinned to [0.67, 0.73] via certificate constraint
- Conditioning drained from 0.067 → 0.0026 (26× reduction) via adversarial subsampling
- 16 dose levels, each compositionally distinct

**Metrics used:**
- `config.dose_level` (0–15, where 0 = full conditioning)
- `config.coverage`, `config.conditioning`
- `records[*].onset`, `records[*].event`, and `records[*].max_step`

**Statistical tests:**
- Event-rate Spearman vs. dose level: +0.88
- Onset-time Spearman vs. conditioning: +0.69
- Logistic regression: dose → P(grok)

**Sample size:** 16 dose levels × 16 seeds = 256 runs

---

### `capstone_v3/` — Figure 4: Conjunction Gated Hierarchy

**Purpose:** Show that on non-orthogonal tasks, coverage becomes a precondition—above threshold, conditioning perfectly separates grokking; below, both variables fail.

**Key files:**
- `capstone_v3/capstone_v3.json` — chain-topology conjunction task
- `capstone_task2/capstone_task2.json` — second conjunction topology

**Experimental design:**
- Tasks: 3-input conjunction with shared variables (non-orthogonal)
- Chain: (A∧B) ∧ (B∧C) — sequential sharing
- Star: (A∧B) ∧ (A∧C) — hub sharing
- Coverage varies 0.4–0.95, conditioning 0.002–0.08
- Engineered decoupling (collinearity reduced to +0.12 via composition control)

**Metrics used:**
- `config.coverage`, `config.conditioning`
- `config.task_topology` ("chain" or "star")
- `metrics.grokked`

**Key findings:**
- **Above coverage threshold (≥0.72):** Conditioning Spearman +0.92 (chain), +0.91 (star)
- **Below threshold:** Conditioning collapses to −0.06 (chain), essentially random

**Sample size:** ~240 compositions × 8 seeds ≈ 1,920 runs (pooled across topologies)

---

## Appendix & Instrument Validation

### `main_dev/` — Development Suite

**Purpose:** Model calibration, baseline comparisons, and ablation studies on moduli {23, 29, 31}.

**Key files:**
- `conditioning_ablation.json` — Partial correlation tests
- `ranking_baselines.json` — LOGO attribution comparison (Table 1)
- `capacity_calibration.json` — Memorization cost vs. weight norm fit
- `oracle_free_recovery.json` — Circuit recovery without oracle

**Used for:**
- Appendix Table 1: Ranking baseline comparison (g vs. power vs. leverage vs. richness)
- Figure 5: Grokking decomposition into coverage × conditioning components
- Calibration: λ scale factor for Capacity(G)

---

### `flip_band/` — Figure 9: Weight-Decay Band Transfer

**Purpose:** Validate that the predicted flip point λ* = Excite/Capacity transfers to held-out moduli without refitting.

**Key files:**
- `flip_band_p29_dev.json` — Development modulus (used for calibration)
- `flip_band_p41_heldout.json` — Held-out transfer test
- `flip_band_p43_heldout.json` — Held-out transfer test
- `flip_band_blind_4753.json` — held-out moduli $p\in\{47,53\}$
- `flip_band_validation.json` — development and held-out transfer summary

**Experimental design:**
- For each modulus: sweep λ ∈ [0.0001, 0.1] across 12–15 compositions
- Measure grokking outcome at each (composition, λ) pair
- Score each composition using frozen calibration from {23,29,31}
- Test: ordinal agreement between predicted λ* and observed flip point

**Metrics used:**
- `config.lambda_wd`, `config.predicted_lambda_star`
- `metrics.grokked`

**Key results:**
- Ordinal agreement: 1.00 per modulus (p=29, 41, 43)
- Pooled Spearman: +0.78, pooled agreement: 0.90
- Blind {47, 53}: 12/13 informative pairs agree

---

### `logo_multiseed/` — Leave-One-Group-Out Validation

**Purpose:** Show that g-score ranks which example groups control grokking transition, beating power/leverage/richness baselines.

**Key files:**
- `logo_main_results.json` — 45 leave-one-out retrainings
- `logo_baseline_comparison.json` — Power, leverage, richness scores

**Experimental design:**
- Full training set: 75 examples from modular addition p=113
- Partition into 15 groups of 5 examples each
- For each group: remove it, retrain, measure Δ(time-to-grok)
- Rank groups by predicted g-score, compare to observed Δ

**Metrics used:**
- `config.removed_group_id`
- `metrics.grok_step_full` (with all groups)
- `metrics.grok_step_ablated` (with group removed)
- `metrics.delta_grok_time` = grok_step_ablated − grok_step_full

**Key results:**
- g-score Spearman: +0.73 [0.18, 0.96]
- Fourier power: −0.74 (anti-correlated, wrong sign)
- Leverage: +0.67
- Richness: −0.50

---

### `robustness/` — Robustness Checks

**Purpose:** Verify main findings hold across architecture, optimizer, and task variations.

**Key files:**
- `robustness_architecture.json` — Vary depth (2–4 layers) and width (64–256)
- `robustness_optimizer.json` — AdamW vs. SGD vs. Adam
- `robustness_init.json` — Xavier vs. Kaiming vs. small random
- `robustness_moduli.json` — Additional prime moduli {17, 19, 37, 41}

**Metrics:**
- Conditioning-onset Spearman (should remain significantly negative)
- Coverage partial correlation (should remain ≈0)

**Results:** Main findings robust across all variations (Appendix Figure 10).

---

### `ntk_lazy_rich/` — Lazy vs. Rich Training Dynamics

**Purpose:** Verify that rich training (large weight drift) occurs, while
early-kernel conditioning schedules onset rather than drift magnitude.

**Key files:**
- `ntk_probe_54traj.json` — NTK distance tracking across 54 trajectories

**Metrics used:**
- `metrics.ntk_drift` — ||K(θ_t) − K(θ_0)||_F / ||K(θ_0)||_F
- `metrics.kernel_cond_init` — Conditioning of K(θ_0)
- `metrics.grok_step`

**Key findings:**
- Rich training IS real: median drift 804× feature-learning regime
- But: κ₀ (init conditioning) predicts onset at Spearman +0.54
- Drift magnitude does not (+0.08)
- Excite proxies "early engaged kernel" (+0.74), not t=0 snapshot

---

### `oracle_free/` — Circuit Recovery Without Oracle

**Purpose:** Show that the circuit can be recovered from data alone (no ground-truth oracle needed).

**Key files:**
- `oracle_recovery_results.json` — 28 compositions, estimated vs. true circuits

**Protocol:**
- Search hypothesis class for smallest character set that predicts held-out labels
- Recompute conditioning on estimated circuit
- Test: does partial correlation verdict hold using estimated circuit?

**Results:**
- Recovery succeeds in 25/28 compositions (failures = lowest-conditioning non-grokkers)
- Partial correlations using estimated circuit: conditioning|coverage = −0.53, coverage|conditioning = −0.14
- Verdict unchanged from oracle-based analysis

---

### `full_gpu/` — Extended GPU Runs

**Purpose:** Longer-budget runs to verify that non-grokkers truly don't grok (not just censored early).

**Key files:**
- `tab01_nonabelian.json` — Non-abelian group (S5, dihedral) extensions
- `extended_budget_validation.json` — 2M step runs (10× standard budget)

**Used for:**
- Appendix Table 2: Non-abelian group results
- Censoring sensitivity analysis

---

## Scope of the Included Data

The package contains the datasets used by the paper's figures, tables, and
reported analyses. Earlier exploratory files are not part of this package.

---

## Reproducibility Notes

### Randomness Control

All experiments use:
- Fixed NumPy seed: `np.random.seed(config["seed"])`
- Fixed PyTorch seed: `torch.manual_seed(config["seed"])`
- Deterministic CUDNN: `torch.backends.cudnn.deterministic = True`

### Floating-Point Precision

- All conditioning/coverage computations: float64
- Neural network training: float32
- Statistical tests: scipy defaults (float64)

### Hardware and software

Experiments were run on:
- GPU: NVIDIA A100 (40GB) for large sweeps
- CPU: Intel Xeon for figure rendering and analysis
- RAM: 128GB for the large sweeps
- Software: Python 3.12, NumPy 1.26, SciPy 1.16, PyTorch 2.7, Matplotlib 3.8

**Note:** Figure reproduction requires no GPU and runs in ~30s on a laptop.

### Compute Budget Estimates

For optional retraining from the provided experiment drivers:
- Decisive dissociation (Fig 2): ~80 A100-hours
- Causal dose-response (Fig 3): ~40 A100-hours
- Conjunction sweep (Fig 4): ~60 A100-hours
- Full suite: ~200 A100-hours

**This is why we provide frozen data.**

---

## Data Integrity Verification

To verify data integrity, check file sizes and structure:

```bash
# Expected directory sizes (approximate)
du -sh data/*/
# parity_teaser/          200K
# decisive_parity_v2/     2.1M
# parity_dose_response/   1.3M
# capstone_v3/           1.8M
# main_dev/              950K
# flip_band/             680K
# ...

# Verify JSON structure and summarize the principal run records
python validate_data.py
```

The principal run-level files store records under `records`; summary and curve
files use the schema described in the sections above.
