"""Check E4 label identifiability in all degree<=2 polynomials on 20 bits.

The solver sees only the original training X,y. True edges are consulted after
solving, solely to check the solution. No validation/test data or NN training.
"""
import hashlib
import importlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rebuttal.analysis.label_audit_gf2 import solve_affine_parity_from_xy


def main():
    manifest_path = ROOT / "rebuttal/results/fiber_design_geometry.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    train = json.loads((ROOT / "rebuttal/results/fiber_training.json").read_text())
    assert train["status"] == "complete" and len(train["records"]) == 64
    assert hashlib.sha256(raw).hexdigest() == train["manifest_sha256"]
    expected = {(g["task"], g["cid"], s) for g in manifest["task_designs"] for s in manifest["init_seeds"]}
    keys = [(r["task"], r["cid"], r["seed"]) for r in train["records"]]
    assert len(set(keys)) == 64 and set(keys) == expected
    monomials = [(i,) for i in range(20)] + list(combinations(range(20), 2))
    rows = []
    for g in manifest["task_designs"]:
        module = importlib.import_module("src.composition_task" + ("2" if g["task"] == "star" else ""))
        for seed in manifest["init_seeds"]:
            ds = module.build_from_config_counts(np.array(g["counts"]), 20, seed)
            features = np.column_stack([np.prod(ds.inputs[:, m], axis=1) for m in monomials])
            result = solve_affine_parity_from_xy(features, ds.labels)
            selected = ([list(monomials[i]) for i, x in enumerate(result["solution_weights"]) if x]
                        if result["unique_solution"] else None)
            truth = {tuple(p) for p in module.CONJ_PAIRS}
            correct = (selected is not None and {tuple(p) for p in selected} == truth
                       and result["solution_intercept"] == 0)
            rows.append({"task": g["task"], "cid": g["cid"], "arm": g["arm"], "seed": seed,
                         "n_training_labels": len(ds.labels), "rank": result["coefficient_design_rank_gf2"],
                         "n_unknown_coefficients": 211, "consistent": result["system_consistent"],
                         "unique": result["unique_solution"], "recovered_monomials": selected,
                         "reconstructed_xy_sha256": hashlib.sha256(ds.inputs.tobytes() + ds.labels.tobytes()).hexdigest(),
                         "matches_truth_after_solving": correct})
    source_files = ["src/composition_task.py", "src/composition_task2.py", "rebuttal/analysis/label_audit_gf2.py"]
    report = {"manifest_sha256": train["manifest_sha256"],
              "solver_input": "all degree<=2 features constructed from training X, and training y",
              "training_xy_reconstruction": "manifest counts and seed, original production builders; source/RNG implementation assumed unchanged since execution",
              "current_source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in source_files},
              "python": sys.executable, "numpy_version": np.__version__, "complete_unique_training_grid_checked": True,
              "hypothesis_class": "all GF(2) polynomials of degree <=2 in 20 input bits, free intercept",
              "known_support_or_number_of_edges_given_to_solver": False,
              "validation_or_test_labels": 0, "neural_training": False,
              "n_training_sets": len(rows), "all_full_rank_211": all(r["rank"] == 211 for r in rows),
              "all_unique_correct": all(r["unique"] and r["matches_truth_after_solving"] for r in rows),
              "rows": rows}
    out = ROOT / "rebuttal/results/fiber_train_only_quadratic.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    text = ("# E4 train-only quadratic identifiability\n\n"
            "The 64 E4 datasets were reconstructed with their original 768 training X,y rows. "
            "A GF(2) solve used all 20 linear terms, all 190 pairwise products, and a free intercept "
            "(211 unknown coefficients), without support, edge count, validation/test labels, or NN training.\n\n"
            f"Results: full rank 211 in {sum(r['rank'] == 211 for r in rows)}/64 datasets; "
            f"unique correct quadratic target in {sum(r['matches_truth_after_solving'] for r in rows)}/64. "
            "Every high/low coverage arm is retained. Truth was checked only after solving. "
            "This certifies target identifiability within the full degree<=2 Boolean polynomial class on 20 bits; "
            "it is distinct from the 7-dimensional real-valued circuit Gram and from reliable neural acquisition.\n")
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
