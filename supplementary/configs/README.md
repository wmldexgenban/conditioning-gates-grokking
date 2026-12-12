# Experiment configurations

These YAML files are the configurations used by the optional training drivers
under `code/experiments/`. Run commands from the `supplementary/` directory so
that relative paths resolve to the packaged data and output directories.

The supported frozen-data reproduction remains:

```bash
python reproduce_all.py
```

The training drivers are optional and require PyTorch; the larger sweeps also
require a CUDA-capable GPU. The frozen calibration bundle is stored at
`data/main_dev/fig00_calibration/calibration_bundle.json`.
