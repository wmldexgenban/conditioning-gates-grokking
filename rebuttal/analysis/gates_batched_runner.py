"""One-composition-at-a-time seed-batched gate validation on a shared GPU."""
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
from rebuttal.analysis.batched_training import train_batched_parity_on_inputs
from rebuttal.analysis.shared_gpu_runner import gpu_status, now, save_json
from src.parity_task import ParityConfig
from src.onset import detect_onset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "rebuttal/results/gates_design_geometry_v2.json")
    ap.add_argument("--output", type=Path, default=ROOT / "rebuttal/results/gates_training.json")
    ap.add_argument("--max-groups", type=int, default=1)
    ap.add_argument("--seed-batch-size", type=int, choices=(2, 4, 8), default=8)
    ap.add_argument("--min-free-mib", type=int, default=2300)
    ap.add_argument("--memory-fraction", type=float, default=.10)
    args = ap.parse_args()
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    impl_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    kernel_sha = hashlib.sha256((ROOT / "rebuttal/analysis/batched_training.py").read_bytes()).hexdigest()
    state = {"started_utc": now(), "manifest": str(args.manifest),
             "manifest_sha256": hashlib.sha256(raw).hexdigest(), "implementation_sha256": impl_sha,
             "kernel_sha256": kernel_sha, "python": sys.executable, "torch": torch.__version__,
             "planned_runs": len(manifest["task_designs"]) * len(manifest["init_seeds"]),
             "records": [], "status": "starting"}
    if args.output.exists():
        old = json.loads(args.output.read_text())
        for key in ("manifest_sha256", "implementation_sha256", "kernel_sha256"):
            if old[key] != state[key]:
                raise ValueError(f"Resume mismatch: {key}")
        state = old
    done = {(r["cid"], r["seed"]) for r in state["records"]}
    torch.set_num_threads(2)
    initialized, groups_done = False, 0
    for group in manifest["task_designs"]:
        seeds = [s for s in manifest["init_seeds"] if (group["cid"], s) not in done]
        if not seeds:
            continue
        for first in range(0, len(seeds), args.seed_batch_size):
            subset = seeds[first:first + args.seed_batch_size]
            if len(subset) not in (2, 4, 8):
                raise ValueError("Unexpected partial seed batch; resume with a divisor of the pending count")
            gpu = gpu_status()
            if gpu["free_mib"] < args.min_free_mib:
                state.update(status="waiting_for_shared_gpu", last_gpu=gpu, updated_utc=now())
                save_json(args.output, state)
                print(json.dumps({"event": "resource_wait", "gpu": gpu}), flush=True)
                return
            if not initialized:
                torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
                initialized = True
            if group["task"] == "chain":
                from src.composition_task import build_from_config_counts, make_test_set
            else:
                from src.composition_task2 import build_from_config_counts, make_test_set
            ds = [build_from_config_counts(np.array(group["counts"]), 20, s) for s in subset]
            test = make_test_set(20, 2048, 999)
            cfg = ParityConfig(n_bits=20, support=(0, 1, 2, 3), train_size=768, test_size=2048,
                               width=256, depth=2, steps=group["steps"], lr=.001,
                               weight_decay=group["weight_decay"], eval_every=200,
                               batch_size=0, device="cuda")
            state.update(status="running", current_group=group["cid"], current_seeds=subset,
                         last_gpu=gpu, updated_utc=now())
            save_json(args.output, state)
            tic = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            try:
                model, histories, stops, _ = train_batched_parity_on_inputs(
                    np.array([d.inputs for d in ds]), np.array([d.labels for d in ds]),
                    test.inputs, test.labels, cfg, subset,
                    early_stop_onset_threshold=.95, early_stop_onset_window=3)
            except torch.cuda.OutOfMemoryError:
                state.update(status="paused_cuda_memory", updated_utc=now(), last_gpu=gpu_status())
                save_json(args.output, state)
                print("paused_cuda_memory; checkpoint retained; reduce seed batch size on resume", flush=True)
                return
            seconds = time.monotonic() - tic
            peak = torch.cuda.max_memory_allocated() / 2**20
            for s, h in zip(subset, histories):
                onset = detect_onset(h.eval_steps, h.test_acc, .95, 3)
                state["records"].append({"key": f"{group['task']}_cid{group['cid']}_seed{s}",
                                         **group, "seed": s, "event": int(not onset.censored),
                                         "onset": onset.onset_step, "max_step": onset.max_step,
                                         "budget": cfg.steps, "best_test_acc": max(h.test_acc),
                                         "history": h.to_dict(), "seed_batch_size": len(subset),
                                         "batch_seconds": seconds, "peak_allocated_mib": peak})
                done.add((group["cid"], s))
            state.update(status="checkpointed", completed_runs=len(done), updated_utc=now())
            save_json(args.output, state)
            print(json.dumps({"done": len(done), "total": state["planned_runs"], "cid": group["cid"],
                              "task": group["task"], "events_in_batch": sum(r["event"] for r in state["records"]
                                                                          if r["cid"] == group["cid"] and r["seed"] in subset),
                              "seconds": round(seconds, 2), "peak_mib": round(peak, 1)}, ensure_ascii=False), flush=True)
            del model, histories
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
