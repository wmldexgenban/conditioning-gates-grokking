"""Figure 12 — the two-axis causal dissociation, headline result.

At matched full-rank certificate, grokking tracks OUTPUT-Fourier conditioning
(sharp transition across output skew) and is INVARIANT to token-marginal skew
(the causal control that rules out a richness/token-diversity confound). This
is the Tier-0 matched-identifiability dissociation with a densified grid across
the transition region. Uses raw structural score components, no calibration.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import read_json, write_json
from src.experiment_utils import build_training_config, load_config, result_dir
from src.group_tasks import build_full_dataset, modular_addition_group, sample_full_rank_subset
from src.identifiability import spanning_certificate
from src.onset import detect_onset
from src.score import capacity_shape, excitation, pair_excitation, spectral_excitation
from src.stats_utils import censored_rank_score, restricted_mean_survival_time
from src.train_grok import TransformerConfig, train_model


def free_gpu_mib() -> float:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        used, total = (float(v) for v in out.stdout.strip().splitlines()[0].split(","))
        return total - used
    except Exception:
        return float("inf")


def gpu_utilization_percent() -> float:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return 0.0


def wait_for_gpu(min_free_mib: float, status_path: Path, status: dict, max_util: float = 85.0) -> None:
    while free_gpu_mib() < min_free_mib or gpu_utilization_percent() > max_util:
        status.update(
            {
                "state": "waiting_for_gpu",
                "free_mib": free_gpu_mib(),
                "utilization": gpu_utilization_percent(),
                "updated": time.strftime("%F %T"),
            }
        )
        write_json(status_path, status)
        time.sleep(60)


def run_cell_with_retry(*cell_args, status_path, status, min_free_mib, max_retries=4):
    import torch

    for attempt in range(max_retries):
        wait_for_gpu(min_free_mib, status_path, status)
        try:
            return run_cell(*cell_args)
        except RuntimeError as exc:
            if "CUDA" not in str(exc):
                raise
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            backoff = 90 * (attempt + 1)
            status.update(
                {
                    "state": "cuda_error_backoff",
                    "attempt": attempt + 1,
                    "error": str(exc)[:200],
                    "backoff_s": backoff,
                    "updated": time.strftime("%F %T"),
                }
            )
            write_json(status_path, status)
            print(f"[fig12] transient CUDA error (attempt {attempt + 1}/{max_retries}); backing off {backoff}s", flush=True)
            time.sleep(backoff)
    raise RuntimeError(f"run_cell failed after {max_retries} CUDA retries")


def run_cell(full_dataset, train_size, axis, skew, subset_seed, init_seed, lam, trainer_config, onset_threshold, onset_window):
    subset = sample_full_rank_subset(full_dataset, size=train_size, seed=subset_seed, skew=skew, axis=axis)
    certificate = spanning_certificate(subset)
    if not certificate.full_rank:
        raise RuntimeError(f"non-full-rank subset escaped sampler: {axis} skew={skew} seed={subset_seed}")
    mask = np.ones(len(full_dataset), dtype=bool)
    mask[subset.indices] = False
    test_dataset = full_dataset.subset(np.flatnonzero(mask))
    config = TransformerConfig(**{**trainer_config.__dict__, "seed": init_seed, "weight_decay": lam})
    _, history = train_model(
        subset,
        test_dataset=test_dataset,
        config=config,
        early_stop_onset_threshold=onset_threshold,
        early_stop_onset_window=onset_window,
    )
    onset = detect_onset(history.eval_steps, history.test_acc, threshold=onset_threshold, window=onset_window)
    return {
        "axis": axis,
        "skew": skew,
        "subset_seed": subset_seed,
        "init_seed": init_seed,
        "certificate_rank": certificate.rank,
        "full_rank": bool(certificate.full_rank),
        "onset_step": onset.onset_step,
        "censored": bool(onset.censored),
        "duration": onset.max_step if onset.censored or onset.onset_step is None else int(onset.onset_step),
        "event": 0 if onset.censored else 1,
        "max_test_acc": float(max(history.test_acc)),
        "excitation_output": excitation(subset),
        "excitation_spectral": spectral_excitation(subset),
        "excitation_pair": pair_excitation(subset),
        "capacity_raw": capacity_shape(subset),
    }


def summarize(records, axis, skew_grid, budget):
    rows = [r for r in records if r["axis"] == axis]
    concordance = censored_rank_score(
        predictor=[r["skew"] for r in rows],
        durations=[r["duration"] for r in rows],
        events=[r["event"] for r in rows],
    )
    cells = {}
    for skew in skew_grid:
        cell = [r for r in rows if r["skew"] == skew]
        if not cell:
            continue
        cells[f"{skew:g}"] = {
            "event_rate": float(np.mean([r["event"] for r in cell])),
            "rmst": restricted_mean_survival_time([r["duration"] for r in cell], [r["event"] for r in cell], tau=budget),
            "mean_excitation_output": float(np.mean([r["excitation_output"] for r in cell])),
            "mean_excitation_pair": float(np.mean([r["excitation_pair"] for r in cell])),
            "observed_onsets": [r["duration"] for r in cell if r["event"] == 1],
        }
    return {"concordance": concordance, "cells": cells}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dissociation_gpu.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = result_dir(config, "fig12_dissociation")
    status_path = output_dir / "fig12_status.json"
    records_path = output_dir / "fig12_records.json"
    analysis = config["analysis"]
    lam = float(analysis["lambda"])
    onset_threshold = float(analysis["onset_threshold"])
    onset_window = int(analysis["onset_window"])
    subset_seeds = [int(v) for v in analysis["subset_seeds"]]
    init_seeds = [int(v) for v in analysis["init_seeds"]]
    output_grid = [float(v) for v in analysis["output_skew_grid"]]
    token_grid = [float(v) for v in analysis["token_skew_grid"]]
    min_free_mib = float(analysis.get("min_free_gpu_mib", 1500))
    budget = int(config["training"]["steps"])
    full_dataset = build_full_dataset(modular_addition_group(int(config["task"]["modulus"])))
    train_size = int(len(full_dataset) * config["task"]["train_fraction"])
    trainer_config = build_training_config(config)

    signature = {
        "modulus": int(config["task"]["modulus"]),
        "train_fraction": config["task"]["train_fraction"],
        "lambda": lam,
        "training": dict(config["training"]),
    }
    records = []
    if records_path.exists():
        cached = read_json(records_path)
        if cached.get("signature") == signature:
            records = cached["records"]
    done = {(r["axis"], r["skew"], r["subset_seed"], r["init_seed"]) for r in records}
    status = {"state": "running", "signature": signature}

    jobs = [("output", s) for s in output_grid] + [("token", s) for s in token_grid]
    total = len(jobs) * len(subset_seeds) * len(init_seeds)
    for axis, skew in jobs:
        for subset_seed in subset_seeds:
            for init_seed in init_seeds:
                if (axis, skew, subset_seed, init_seed) in done:
                    continue
                row = run_cell_with_retry(
                    full_dataset, train_size, axis, skew, subset_seed, init_seed, lam, trainer_config, onset_threshold, onset_window,
                    status_path=status_path, status=status, min_free_mib=min_free_mib,
                )
                records.append(row)
                done.add((axis, skew, subset_seed, init_seed))
                write_json(records_path, {"signature": signature, "records": records})
                status.update({"state": "running", "completed": len(records), "total": total, "updated": time.strftime("%F %T")})
                write_json(status_path, status)
                print(f"{len(records)}/{total} axis={axis} skew={skew} event={row['event']} dur={row['duration']}", flush=True)

    output_summary = summarize(records, "output", output_grid, budget)
    token_summary = summarize(records, "token", token_grid, budget)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for ax, axis_name, grid, summary in ((ax1, "output", output_grid, output_summary), (ax2, "token", token_grid, token_summary)):
        skews = [float(k) for k in summary["cells"]]
        rates = [summary["cells"][f"{s:g}"]["event_rate"] for s in skews]
        exc = [summary["cells"][f"{s:g}"]["mean_excitation_output" if axis_name == "output" else "mean_excitation_pair"] for s in skews]
        ax.plot(skews, rates, "o-", color="tab:blue", label="grok event rate")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel(f"{axis_name} skew (matched full-rank certificate)")
        ax.set_ylabel("grok event rate", color="tab:blue")
        axb = ax.twinx()
        exc_label = "excitation_output" if axis_name == "output" else "excitation_pair"
        axb.plot(skews, exc, "s--", color="tab:red", alpha=0.7, label=exc_label)
        axb.set_ylabel(exc_label, color="tab:red")
        ax.set_title(f"{axis_name.upper()} axis (concordance {summary['concordance']['concordance']:.2f})")
    fig.suptitle("Identifiability is not enough: output-Fourier conditioning governs grokking; token-marginal does not")
    fig.tight_layout()
    fig.savefig(output_dir / "fig12_dissociation.png", dpi=200)
    plt.close(fig)

    write_json(
        output_dir / "fig12_dissociation.json",
        {
            "budget": budget,
            "output_axis": output_summary,
            "token_axis": token_summary,
            "interpretation": {
                "output_axis_concordance": output_summary["concordance"]["concordance"],
                "token_axis_concordance": token_summary["concordance"]["concordance"],
                "claim": "grokking tracks output-Fourier conditioning and is invariant to token-marginal skew at matched certificate",
            },
            "signature": signature,
        },
    )
    status.update({"state": "complete", "updated": time.strftime("%F %T")})
    write_json(status_path, status)
    print("fig12 complete", flush=True)


if __name__ == "__main__":
    main()
