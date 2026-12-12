"""Frozen-protocol target-alignment experiment; bounded shared-GPU execution.

Each group trains eight independent initializations. The manifest, source
hashes, data hashes, and all histories are retained. No legacy result is edited.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from _parity_decisive_v2 import build_from_counts
from rebuttal.analysis.batched_training import train_batched_parity_on_inputs
from rebuttal.analysis.shared_gpu_runner import gpu_status, now, save_json
from rebuttal.analysis.target_modes import calc_spectral, walsh_rows
from src.onset import detect_onset
from src.parity_composition import make_test_set
from src.parity_task import ParityConfig, train_parity_on_inputs


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(array):
    arr = np.ascontiguousarray(array)
    h = hashlib.sha256(str(arr.dtype).encode() + str(arr.shape).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def audit_manifest(manifest):
    cfg = manifest["training_config"]
    assert manifest["status"] == "frozen_before_training"
    assert manifest["init_seeds"] == list(range(8))
    assert cfg["train_size"] == 512 and cfg["n_bits"] == 16
    assert cfg["support"] == [0, 3, 7]
    assert cfg["steps"] == 15000 and cfg["eval_every"] == 100
    assert cfg["weight_decay"] == .01
    assert manifest["event_definition"] == {"threshold": .95, "consecutive_evaluations": 3}
    rows, masks = walsh_rows(3)
    pairs, seen_cid, seen_count = {}, set(), set()
    max_eigen_error, max_coverage_error = 0., 0.
    for group in manifest["groups"]:
        cid, pair, arm = group["cid"], group["pair_id"], group["arm"]
        assert cid not in seen_cid
        seen_cid.add(cid)
        counts = np.asarray(group["counts"], dtype=np.int64)
        assert counts.shape == (8,) and counts.min() >= 1 and counts.sum() == 512
        assert tuple(counts) not in seen_count
        seen_count.add(tuple(counts))
        assert arm in ("fast_geometry", "slow_geometry")
        assert arm not in pairs.setdefault(pair, {})
        geo = calc_spectral(counts.tolist(), rows, masks.index(7), calculate_t95=False)
        p = counts / counts.sum()
        coverage = float(np.exp(-np.sum(p * np.log(p))) / 8)
        labels = [sum(int(counts[c]) for c in range(8) if c.bit_count() % 2 == y) for y in (0, 1)]
        pairs[pair][arm] = (counts, geo, coverage, labels)
        for seed in manifest["init_seeds"]:
            x, y = build_from_counts(counts, cfg["n_bits"], tuple(cfg["support"]), seed)
            assert x.shape == (512, 16)
            assert np.bincount(y, minlength=2).tolist() == labels
    for pair, arms in pairs.items():
        assert set(arms) == {"fast_geometry", "slow_geometry"}
        f, s = arms["fast_geometry"], arms["slow_geometry"]
        assert sorted(f[0].tolist()) == sorted(s[0].tolist())
        assert f[3] == s[3]
        assert np.array_equal(f[0] @ ((np.arange(8)[:, None] >> np.arange(3)) & 1),
                              s[0] @ ((np.arange(8)[:, None] >> np.arange(3)) & 1))
        err = float(np.max(np.abs(f[1]["eigenvalues_ascending"] - s[1]["eigenvalues_ascending"])))
        cov_error = abs(f[2] - s[2])
        assert err < 2e-12 and cov_error < 2e-12
        assert f[1]["target_modal_time_constant_wd_0_01"] < s[1]["target_modal_time_constant_wd_0_01"]
        target_sign = rows[:, masks.index(7)]
        for count, geo in ((f[0], f[1]), (s[0], s[1])):
            resolvent_diagonal = 1 / ((8 / 7) * count / 512 + .01)
            closed_tau = (np.sum(resolvent_diagonal)
                          - np.dot(target_sign, resolvent_diagonal)**2 / np.sum(resolvent_diagonal)) / 8
            assert abs(closed_tau - geo["target_modal_time_constant_wd_0_01"]) < 2e-10
        for seed in manifest["init_seeds"]:
            fx, _ = build_from_counts(f[0], cfg["n_bits"], tuple(cfg["support"]), seed)
            sx, _ = build_from_counts(s[0], cfg["n_bits"], tuple(cfg["support"]), seed)
            assert np.array_equal(fx.sum(axis=0), sx.sum(axis=0))
        max_eigen_error = max(max_eigen_error, err)
        max_coverage_error = max(max_coverage_error, cov_error)
    assert len(pairs) == manifest["n_pairs"]
    return {"n_pairs": len(pairs), "n_groups": len(manifest["groups"]),
            "n_runs": len(manifest["groups"]) * 8, "max_eigenvalue_error": max_eigen_error,
            "max_coverage_error": max_coverage_error, "all_data_builders_checked": True,
            "all_16_input_bit_margins_exactly_matched_each_pair_seed": True,
            "closed_form_resolvent_matches_projector_calculation": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "rebuttal/results/target_alignment_design.json")
    ap.add_argument("--output", type=Path, default=ROOT / "rebuttal/results/target_alignment_training.json")
    ap.add_argument("--engine", choices=("batched", "eager"), default="batched")
    ap.add_argument("--max-groups", type=int, default=1)
    ap.add_argument("--min-free-mib", type=int, default=2300)
    ap.add_argument("--memory-fraction", type=float, default=.10)
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    acceptance = audit_manifest(manifest)
    if args.audit_only:
        print(json.dumps(acceptance), flush=True)
        return
    assert args.engine == manifest["training_engine"]
    source_files = [Path(__file__), ROOT / "rebuttal/analysis/batched_training.py",
                    ROOT / "src/parity_task.py", ROOT / "src/parity_composition.py",
                    ROOT / "src/common.py", ROOT / "src/onset.py", ROOT / "_parity_decisive_v2.py"]
    source_sha = {str(p.relative_to(ROOT)): file_hash(p) for p in source_files}
    config = dict(manifest["training_config"])
    config["support"] = tuple(config["support"])
    test_seed = manifest["test_seed"]
    test = make_test_set(config["n_bits"], config["support"], config["test_size"], test_seed)
    state = {"status": "starting", "started_utc": now(), "manifest": str(args.manifest),
             "manifest_sha256": hashlib.sha256(raw).hexdigest(), "source_sha256": source_sha,
             "python": sys.executable, "torch": torch.__version__, "training_engine": args.engine,
             "planned_runs": acceptance["n_runs"], "geometry_acceptance": acceptance,
             "test_input_sha256": array_hash(test.inputs), "test_label_sha256": array_hash(test.labels),
             "records": [], "resource_admissions": []}
    if args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        for key in ("manifest_sha256", "source_sha256", "training_engine", "test_input_sha256", "test_label_sha256"):
            if previous[key] != state[key]:
                raise ValueError(f"Resume mismatch: {key}")
        state = previous
    done = {(r["cid"], r["seed"]) for r in state["records"]}
    assert len(done) == len(state["records"])
    torch.set_num_threads(2)
    initialized, groups_done = False, 0
    for group in manifest["groups"]:
        pending = [s for s in manifest["init_seeds"] if (group["cid"], s) not in done]
        if not pending:
            continue
        subsets = [pending] if args.engine == "batched" else [[s] for s in pending]
        for seeds in subsets:
            if args.engine == "batched" and len(seeds) != 8:
                raise ValueError("A batched checkpoint must contain every seed of its group or none")
            gpu = gpu_status()
            if gpu["free_mib"] < args.min_free_mib:
                state.update(status="waiting_for_shared_gpu", last_gpu=gpu, updated_utc=now())
                save_json(args.output, state)
                print(json.dumps({"event": "resource_wait", "gpu": gpu}), flush=True)
                return
            if not initialized:
                torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
                initialized = True
            state["resource_admissions"].append({"utc": now(), "cid": group["cid"], "seeds": seeds, **gpu})
            ds = [build_from_counts(np.asarray(group["counts"]), config["n_bits"], config["support"], s) for s in seeds]
            cfg = ParityConfig(**{**config, "device": "cuda", "seed": seeds[0]})
            state.update(status="running", current_group=group["cid"], current_seeds=seeds, updated_utc=now())
            save_json(args.output, state)
            torch.cuda.reset_peak_memory_stats()
            tic = time.monotonic()
            try:
                if args.engine == "batched":
                    model, histories, _, _ = train_batched_parity_on_inputs(
                        np.asarray([d[0] for d in ds]), np.asarray([d[1] for d in ds]),
                        test.inputs, test.labels, cfg, seeds,
                        early_stop_onset_threshold=.95, early_stop_onset_window=3)
                else:
                    model, h = train_parity_on_inputs(*ds[0], test.inputs, test.labels, cfg,
                                                      early_stop_onset_threshold=.95, early_stop_onset_window=3)
                    histories = [h]
            except torch.cuda.OutOfMemoryError:
                state.update(status="paused_cuda_memory", updated_utc=now(), last_gpu=gpu_status())
                save_json(args.output, state)
                print("paused_cuda_memory; completed groups retained", flush=True)
                return
            seconds = time.monotonic() - tic
            peak = torch.cuda.max_memory_allocated() / 2**20
            for seed, data, history in zip(seeds, ds, histories):
                onset = detect_onset(history.eval_steps, history.test_acc, .95, 3)
                state["records"].append({"key": f"alignment_cid{group['cid']}_seed{seed}", **group,
                                         "seed": seed, "event": int(not onset.censored),
                                         "onset": onset.onset_step, "max_step": onset.max_step,
                                         "budget": cfg.steps, "best_test_acc": max(history.test_acc),
                                         "history": history.to_dict(), "seed_batch_size": len(seeds),
                                         "batch_seconds": seconds, "peak_allocated_mib": peak,
                                         "input_bit_ones": data[0].sum(axis=0).astype(int).tolist(),
                                         "class_conditional_input_bit_ones_y0_y1": [
                                             data[0][data[1] == label].sum(axis=0).astype(int).tolist()
                                             for label in (0, 1)],
                                         "train_input_sha256": array_hash(data[0]),
                                         "train_label_sha256": array_hash(data[1])})
                done.add((group["cid"], seed))
            state.update(status="checkpointed", completed_runs=len(done), updated_utc=now())
            save_json(args.output, state)
            print(json.dumps({"done": len(done), "total": state["planned_runs"], "cid": group["cid"],
                              "pair": group["pair_id"], "arm": group["arm"],
                              "events": sum(not detect_onset(h.eval_steps, h.test_acc, .95, 3).censored for h in histories),
                              "seconds": round(seconds, 2), "peak_mib": round(peak, 1)}), flush=True)
            del model, histories, ds
            gc.collect()
            torch.cuda.empty_cache()
        groups_done += 1
        if args.max_groups and groups_done >= args.max_groups:
            break
    state.update(status="complete" if len(done) == state["planned_runs"] else "checkpointed",
                 completed_runs=len(done), updated_utc=now())
    save_json(args.output, state)


if __name__ == "__main__":
    main()
