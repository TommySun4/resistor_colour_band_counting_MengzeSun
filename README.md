# Resistor Colour Band Counting

The V3 pipeline uses separate YOLO models for resistor detection and colour band detection, then orders and decodes the bands. Run the commands below from the project root in the PyCharm Terminal.

## Setup

Reuse the project's `.venv` interpreter. To set up a fresh environment, create one with Python 3.11 or later and run `.venv/bin/python -m pip install -r requirements.txt`. The current inference weights are `models/resistor_best.pt` and `models/colour_band_best.pt`.

## Single-image inference

```bash
.venv/bin/python -m src.v3_main --image data/images/test.jpg \
  --device cpu --no-overlap-fix --output outputs/single_test1
```

The command uses the same overlap setting as the batch trial. Use a separate output folder for each run so that its previews, debug files and JSON stay together.

## Dataset batch and English visualisation

The batch script reads `data/resistor.zip`. The report also uses the matching extracted originals in `data/resistor/`. Use a new output directory for each batch and a new HTML filename for each report.

```bash
.venv/bin/python scripts/run_v3_archive.py --output outputs/resistor_batch_rerun
.venv/bin/python src/visualize_results.py --results outputs/resistor_batch_rerun \
  --output outputs/resistor_visualization_rerun.html
```

To visualise the existing 81-image batch, omit `--results` to use `data/results/`. The HTML report opens locally in a browser.

## Quantitative evaluation

```bash
.venv/bin/python src/evaluate.py \
  --gt scripts/evaluation/pilot_gt \
  --predictions scripts/evaluation/pilot_gt/predictions.csv \
  --output outputs/v3_eval_pilot --detection
```

Use `scripts/evaluation/templates/` for manual ground truth and `src/run_v3_batch.py` for a fresh run on a labelled image list. The bundled trial covers a small development sample. Batch totals describe predictions. Accuracy requires independent annotations.

## Tests and training reference

```bash
.venv/bin/python -m pytest -q tests
.venv/bin/python tests.py
```

The historical training script and one-class dataset configuration are in `scripts/train.py` and `data/dataset.yaml`. Its referenced train/val data and labels are required before it can train a model. Retain the current two inference weights for V3.
