"""Root acceptance and outcome-blind protocol freeze for E5, without CUDA."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from rebuttal.analysis.target_alignment_runner import audit_manifest
from rebuttal.analysis.target_modes import calc_spectral, walsh_rows
from rebuttal.analysis.design_target_alignment import load_exclusions


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    pilot_path = ROOT / "rebuttal/results/target_alignment_feasibility_pilot.json"
    destination = ROOT / "rebuttal/results/target_alignment_design.json"
    if destination.exists():
        raise FileExistsError("The frozen E5 manifest already exists; refusing to replace it")
    if (ROOT / "rebuttal/results/target_alignment_training.json").exists():
        raise FileExistsError("E5 training results already exist; refusing a retrospective freeze")
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    assert pilot["outcomes_read"] is False and pilot["training_performed"] is False
    assert len(pilot["preliminary_pairs"]) == 16
    forbidden, exclusion = load_exclusions()
    x, masks = walsh_rows(3)
    seen, groups, differences = set(), [], []
    for pair in pilot["preliminary_pairs"]:
        pair_id = pair["pair_id"]
        count_set = tuple(pair["count_multiset_ascending"])
        assert count_set not in seen and count_set not in forbidden
        seen.add(count_set)
        a = np.asarray(pair["fast_geometry"]["counts_by_pattern_code_0_to_7"])
        b = np.asarray(pair["slow_geometry"]["counts_by_pattern_code_0_to_7"])
        assert tuple(sorted(a)) == count_set == tuple(sorted(b))
        d = b - a
        assert d.sum() == 0
        moment = x.T @ d
        for mask in (1, 2, 4, 7):
            assert moment[masks.index(mask)] == 0
        changed = [mask for mask in (3, 5, 6) if moment[masks.index(mask)] != 0]
        assert len(changed) == 1
        for arm, count in (("fast_geometry", a), ("slow_geometry", b)):
            raw = pair[arm]
            geo = calc_spectral(count.tolist(), x, masks.index(7), calculate_t95=False)
            assert np.allclose(geo["eigenvalues_ascending"], raw["eigenvalues_ascending"], atol=2e-12, rtol=0)
            assert abs(geo["target_modal_time_constant_wd_0_01"] - raw["target_modal_tau_wd_0_01"]) < 2e-10
            assert abs(geo["target_min_mass"] - raw["target_min_eigenspace_mass"]) < 2e-10
            assert np.isclose(sum(q["q_projector_mass"] for q in raw["target_eigenspace_weights"]), 1)
            groups.append({"cid": len(groups), "pair_id": pair_id, "arm": arm,
                           "counts": count.astype(int).tolist(), "coverage": raw["coverage"],
                           "lambda_min_raw": geo["lambda_min"],
                           "target_tau": geo["target_modal_time_constant_wd_0_01"],
                           "target_min_mass": geo["target_min_mass"],
                           "eigenspace_groups": geo["eigenspace_groups"],
                           "eigenvalues_ascending": geo["eigenvalues_ascending"].tolist(),
                           "label_counts_y0_y1": [raw["negative_label_count_y0_even_parity"],
                                                  raw["positive_label_count_y1_odd_parity"]]})
        differences.append({"pair_id": pair_id, "changed_degree_two_mask": changed[0],
                            "count_difference_slow_minus_fast": d.tolist(),
                            "walsh_moment_difference_masks_basis_order": moment.astype(int).tolist(),
                            "tau_ratio_slow_over_fast": groups[-1]["target_tau"] / groups[-2]["target_tau"]})
    created = datetime.now(timezone.utc).isoformat()
    manifest = {
        "status": "frozen_before_training", "created_utc": created, "n_pairs": 16,
        "experiment": "E5 target spectral alignment under exact count-multiset and first-moment matching",
        "selection_timing": "After the first-phase results and review, before every new E5 training outcome; geometry-only selection",
        "pilot_path": str(pilot_path.relative_to(ROOT)), "pilot_sha256": sha(pilot_path),
        "init_seeds": list(range(8)), "test_seed": 999, "training_engine": "batched",
        "training_config": {"n_bits": 16, "support": [0, 3, 7], "train_size": 512, "test_size": 1024,
                            "width": 256, "depth": 2, "lr": .001, "weight_decay": .01,
                            "steps": 15000, "batch_size": 0, "eval_every": 100},
        "event_definition": {"threshold": .95, "consecutive_evaluations": 3},
        "selection_protocol": pilot["selection_protocol"], "pool_summary": pilot["pool"],
        "exclusions_verified": exclusion, "groups": groups, "paired_differences": differences,
        "estimands": {
            "independent_intervention_unit": "one unique count multiset / matched assignment pair; 16 units",
            "seed_repetitions": "eight crossed common initialization/data seeds, nested within each arm; no result selection",
            "direction": "fast_geometry means lower tau from geometry, with all arm labels fixed before training",
            "co_primary": ["mean pair fast-minus-slow event rate", "mean pair fast-minus-slow RMST through 15000"],
            "inference": "20000 crossed pair by common-seed bootstrap; retain all pairs; exact pair sign flips require sign-symmetry, report both endpoints and Holm-adjusted values",
            "scope": "Target-aware refinement at fixed full spectrum; does not identify raw lambda_min as the unique neural cause",
        },
        "controlled": ["N and full support-pattern count multiset", "all unlabeled count order statistics and entropy coverage",
                       "full seven-dimensional Gram eigenvalue spectrum and rank", "both target label counts",
                       "all sixteen global input-bit marginals for each paired seed"],
        "not_matched": ["complete empirical distribution / Gram eigenvectors", "one degree-two support moment",
                        "label-conditional nuisance correlations", "all higher-order MLP-relevant statistics"],
        "resource_policy": {"max_project_training_processes": 2, "per_process_memory_fraction": .10,
                            "min_physical_free_mib": 2300, "never_modify_other_project_processes": True},
        "source_sha256_before_training": {
            str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__),
                ROOT / "rebuttal/analysis/design_target_alignment.py", ROOT / "rebuttal/analysis/target_alignment_runner.py",
                ROOT / "rebuttal/analysis/batched_training.py", ROOT / "_parity_decisive_v2.py",
                ROOT / "src/parity_task.py", ROOT / "src/parity_composition.py"]},
    }
    manifest["root_geometry_acceptance"] = audit_manifest(manifest)
    manifest["protocol_sha256_before_this_field"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    destination.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"frozen": str(destination), "manifest_sha256": sha(destination),
                      "acceptance": manifest["root_geometry_acceptance"],
                      "lambda_range": [min(g["lambda_min_raw"] for g in groups), max(g["lambda_min_raw"] for g in groups)],
                      "tau_ratio_range": [min(d["tau_ratio_slow_over_fast"] for d in differences),
                                          max(d["tau_ratio_slow_over_fast"] for d in differences)]}))


if __name__ == "__main__":
    main()
