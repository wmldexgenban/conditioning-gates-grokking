# Reproduction guide

Run commands from the root of the repository unless specified. All datasets in the artifact are synthetic. The frozen-record route verifies the submitted results and renders the figures without training.

## Rebuild archived figures

```bash
python -m pip install -r requirements.txt
python supplementary/validate_data.py
python supplementary/import_check.py
node paper/camera_ready/draw.cjs          # or --svg-only on Linux/Windows
python supplementary/reproduce_all.py
```

The last command also produces 10 submission-era figures in `supplementary/outputs/`. Use the root README table for the camera-ready figure numbering.

## Recompute the matched comparisons

| Comparison | Frozen per-seed input | Expected result |
| --- | --- | --- |
| Full-Gram conjunction (Fig. 4a) | `rebuttal/results/fiber_training.json` | Four pairs, each with 8/8 events at higher coverage and 0/8 at lower coverage |
| Target alignment at fixed spectrum (Fig. 3) | `rebuttal/results/target_alignment_training.json` | 40/128 versus 19/128 events; lower-score RMST shorter by 2,128 steps |

```bash
python rebuttal/analysis/analyze_fiber_control.py --output-dir outputs/fiber
```

The target-alignment analyzer also reconstructs training inputs using the parity dataset code, which imports PyTorch. A CPU installation suffices for this analysis.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python rebuttal/analysis/analyze_target_alignment.py --outdir outputs/target --no-plot
```

The eight-seed held-out conjunction grid is in `rebuttal/results/gates_training.json`. Its frozen cutoffs and design are in `gates_design_geometry_v2.json` and its composition-level outcomes are in `followup_analysis_e3_compositions.csv` in the same directory. For the held-out conjunction and minimum-count parity analyses, run the following in a separate checkout if you want to retain the archived copies of the derived reports in place.

```bash
python rebuttal/analysis/analyze_followups.py \
  --e2-manifest rebuttal/results/paired_design_geometry.json \
  --e3-manifest rebuttal/results/gates_design_geometry_v2.json
```

## Retrain selected experiments

The submitted training drivers and YAML presets are under `supplementary/code/` and `supplementary/configs/`. Settings such as the seeds, optimization budget, and event definition are in the relevant configuration or driver. For example, run the modular calibration and parity dissociation drivers from the `supplementary/` directory:

```bash
cd supplementary
python -m pip install -r requirements.txt
python code/experiments/fig00_calibration.py --config configs/full_gpu.yaml
python code/experiments/fig12_dissociation.py --config configs/dissociation_gpu.yaml
```

Use a CUDA-capable PyTorch installation for the supplied GPU configurations. Training runtime depends on the device and the selected sweep. Frozen-output checks and plot rendering were verified with Python 3.12.7; the local training environment had PyTorch 2.7.1 with CUDA 12.8.
