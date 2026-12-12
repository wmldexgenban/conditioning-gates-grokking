# Conditioning Gates Grokking in Structured Algorithmic Tasks

Research code and experimental records for the AAAI-27 Main Technical Track paper by **Hongxiang Sun** and **Cuiyao Mai** (equal contribution).

The experiments vary the composition of synthetic training data on sparse parity, Boolean conjunctions, and modular addition. The artifact contains the frozen run records, analysis scripts, experiment configurations, and the renderer for the five camera-ready figures.

## Reproduce the five paper figures on CPU

Clone the paper snapshot:

```bash
git clone --branch v1.0.0 https://github.com/wmldexgenban/conditioning-gates-grokking.git
cd conditioning-gates-grokking
```

From the repository root (Node.js 20+ for vector SVG; macOS Swift CLI additionally exports vector PDFs):

```bash
python -m pip install -r requirements.txt
python supplementary/validate_data.py
node paper/camera_ready/draw.cjs          # writes vector SVG + PDF to paper/camera_ready/figures/
# node paper/camera_ready/draw.cjs --svg-only   # cross-platform SVG-only mode (Linux/Windows)
```

The figure script reads the included frozen records and writes vector figures directly to `paper/camera_ready/figures/`. It does not train models, require PyTorch, or download datasets.

| Paper figure | Output PDF | Main evidence |
| --- | --- | --- |
| 1 | `parity_matched.pdf` | Near-matched coverage, with grokking in 16/16 versus 0/16 seeds |
| 2 | `parity_summary.pdf` | Parity composition sweep, adjusted timing, dose intervention, and unseen compositions |
| 3 | `target_matched.pdf` | Fixed-spectrum target alignment, with 40/128 versus 19/128 events |
| 4 | `conjunction_controls.pdf` | Full-Gram matches and held-out chain/star comparisons |
| 5 | `modular_validation.pdf` | Graded removal, weight-decay boundaries, and circuit competition |

## Inspect and recompute results

- [Technical addendum](paper/camera_ready/technical_addendum.pdf) provides full per-composition tables, matched-pair records, and closed-form derivations accompanying the camera-ready paper.
- [Data guide](supplementary/DATA_GUIDE.md) describes the submission-era frozen files and record fields. Its figure numbers refer to the submission version.
- `rebuttal/results/` contains the frozen follow-up manifests, per-seed outcomes, and analysis outputs used by the camera-ready paper.
- `rebuttal/analysis/` contains the corresponding follow-up analysis and training code. See [analysis and training commands](REPRODUCTION.md) for inputs, outputs, and the optional GPU path.

## Cite this work

```bibtex
@inproceedings{sunmai2027conditioning,
  title = {Conditioning Gates Grokking in Structured Algorithmic Tasks},
  author = {Sun, Hongxiang and Mai, Cuiyao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

Code and synthetic experiment records are released under the [MIT license](LICENSE).
