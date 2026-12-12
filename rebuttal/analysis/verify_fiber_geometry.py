"""Independently verify E4 with the exact builders used by GPU execution."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
path = ROOT / "rebuttal/results/fiber_design_geometry.json"
raw = path.read_bytes()
manifest = json.loads(raw)
rows, grouped = [], {}
for g in manifest["task_designs"]:
    module = importlib.import_module("src.composition_task" + ("2" if g["task"] == "star" else ""))
    data = module.build_from_config_counts(np.array(g["counts"]), 20, 37)
    design = module.conj_design_matrix(data.inputs)
    gram = design.T @ design / len(data.inputs)
    codes = data.inputs[:, :4] @ (1 << np.arange(4))
    np.testing.assert_array_equal(np.bincount(codes, minlength=16), g["counts"])
    conditioning = float(np.linalg.eigvalsh(gram)[0] + 1e-8)
    coverage = module.config_coverage(data.inputs)
    assert np.linalg.matrix_rank(design) == 7
    assert abs(conditioning - g["conditioning"]) < 1e-14
    assert abs(coverage - g["coverage"]) < 1e-14
    assert np.min(g["counts"]) > 0 and sum(g["counts"]) == 768
    label_counts = np.bincount(data.labels, minlength=2).tolist()
    if g["task"] in grouped:
        ref, labels = grouped[g["task"]]
        np.testing.assert_allclose(gram, ref, rtol=0, atol=1e-14)
        assert label_counts == labels
    else:
        grouped[g["task"]] = (gram, label_counts)
    rows.append({"cid": g["cid"], "task": g["task"], "coverage": coverage,
                 "conditioning": conditioning, "label_counts": label_counts,
                 "rank": 7, "positive_configs": 16, "passed": True})
out = {"manifest_sha256": hashlib.sha256(raw).hexdigest(), "builder_seed": 37,
       "source": "exact original production data builders and conj_design_matrix",
       "groups": rows, "all_same_task_full_grams_and_label_counts_equal": True,
       "pass": len(rows) == 8}
(ROOT / "rebuttal/results/fiber_geometry_acceptance.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
