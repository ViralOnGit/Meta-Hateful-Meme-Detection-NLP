# Meta Hateful Meme Detection

This project explores multimodal hate speech detection on the Facebook Hateful Memes benchmark. The core idea is to classify a meme as hateful or not hateful by combining the image and its text, rather than relying on either modality alone.

The repository is organized as a notebook-driven research workflow:

- `notebooks/00_setup.ipynb` to `notebooks/04_ocr_pipeline.ipynb` establish the dataset, task framing, data inspection, exploratory analysis, and OCR workflow.
- Later notebooks extend the pipeline into baselines, model training, evaluation, explainability, counterfactual analysis, error analysis, HITL, packaging, and demo work.

## Purpose

The project focuses on a moderation-style binary classification task for memes. The dataset and supporting report material emphasize that the challenge is multimodal: harmful meaning can come from the interaction between the caption and the image, not just from obvious toxic words or a suspicious picture.

The report material in `outputs/evaluation/` highlights the main modeling priorities used in the project:

- multimodal reasoning over image and text
- class-imbalance awareness
- AUROC as the primary metric, with accuracy and F1 also tracked
- inspection of confounders, duplicates, OCR quality, and leakage risks

## Reports

The repository includes several report-style artifacts that document the project framing and results:

- `outputs/evaluation/notebooks_00_04_deep_guide.pdf` and `.tex` provide a detailed guide for the early notebooks and explain the dataset, metrics, and design choices.
- `phase1_report.pdf` captures an earlier project report.
- `report_with_links (1).pdf` is another report artifact included in the workspace.
- `1-s2.0-S0952197623011752-main.txt` and `1-s2.0-S2666827025000301-main.txt` are paper extracts used as background references for multimodal hate speech detection.

## Outputs

The logged outputs in this repository show a baseline comparison over several model families. The most relevant summary is in `outputs/baselines/baseline_results.csv`.

Recorded results:

- TF-IDF + LR (text): accuracy 0.560, AUROC 0.5939
- RoBERTa (text only): accuracy 0.548, AUROC 0.6446
- CLIP image + linear (img): accuracy 0.564, AUROC 0.6475
- CLIP simple concat fusion: accuracy 0.634, macro F1 0.6285, AUROC 0.6996

The supporting output files also include:

- `outputs/baselines/baseline_comparison.png`
- `outputs/evaluation/extract_notebook_stats.py`

## Data

The dataset lives in `data/` and follows the standard Hateful Memes layout:

- `train.jsonl`
- `dev.jsonl`
- `test.jsonl`
- image files under `data/img/`

See `data/README.md` for the original benchmark description and citation details.

## Repository Layout

- `data/` - dataset files and dataset README
- `notebooks/` - analysis, modeling, evaluation, and demo notebooks
- `outputs/` - generated reports, baseline summaries, and evaluation artifacts
- `requirements.txt` - Python dependencies for the notebook environment

## Setup

Install the project dependencies with:

```bash
pip install -r requirements.txt
```

If you are running the notebooks, start a Jupyter session or open the workspace in VS Code with notebook support enabled.

## Notes

- The dataset metric recommended by the benchmark is AUROC.
- The project is structured so each notebook can be run independently.
- The outputs in this repository are documentation and experiment artifacts, not a production deployment.
