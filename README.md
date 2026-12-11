# TB-Screen AI

**Tuberculosis Chest X-Ray Screening & ML Experimentation Platform**

A retrospective healthcare AI research workbench for dataset curation, reproducible model training, validation-only threshold selection, independent cross-site evaluation, error analysis and explainability. Built with Python, PyTorch, scikit-learn, FastAPI and Streamlit.

> **Research only. Not clinically validated. Do not use for patient screening, diagnosis, treatment or individual risk estimation.** Use only public, de-identified research images. Model scores are not calibrated disease probabilities.

## Highlights

- 800 NLM chest X-rays validated; zero rejected; exact decoded-pixel and case-ID duplicate checks passed.
- HOG + Logistic Regression, custom CNN and ImageNet-initialized ResNet-18 benchmarked.
- Frozen-checkpoint evaluation on 100 Shenzhen internal test images and 138 independent Montgomery images.
- Validation-only threshold selection, Wilson confidence intervals, 48 ResNet-18 error cases and 16 Grad-CAM examples.
- Cross-site image and prediction-score distribution analysis.
- FastAPI research inference with checkpoint SHA-256 verification and an 11-module Streamlit dashboard.
- Seven automated tests passed on Windows (Python 3.11.9).

## Results: v1.0

| Model | Internal accuracy | Internal sensitivity | Internal ROC-AUC | External accuracy | External sensitivity | External ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| HOG + LR | 79.00% | 90.20% | 0.8984 | 48.55% | 72.41% | 0.6263 |
| Custom CNN | 80.00% | 92.16% | 0.9124 | 57.97% | 8.62% | 0.5485 |
| ResNet-18 | 86.00% | 94.12% | 0.9364 | 75.36% | 63.79% | 0.8336 |

ResNet-18 was selected using validation ROC-AUC (0.9310). The frozen screening-oriented threshold was `0.3354181945323944` (validation sensitivity 92%, specificity 75.51%). Internal specificity was 77.55%, external specificity 83.75%. Internal F1 was 0.8727; external F1 was 0.6852.

External sensitivity fell by 30.33 percentage points; 21 of 58 external positive cases were missed. The 95% Wilson sensitivity intervals were 84.08–97.98% internally and 50.93–74.95% externally. The experimental 90% sensitivity target was not maintained on independent data. Differences in image dimensions, encoding, normalized intensity and score distributions are consistent with domain shift, but their causal contribution is not established. Grad-CAM is positive-logit attribution, not verified lesion localization.

See [experiment report](reports/experiment_report.md), [model card](reports/model_card.md) and [dataset card](reports/dataset_card.md).

## Architecture

```mermaid
flowchart TD
  A[NLM public research datasets] --> B[Data integrity and stratified splits]
  B --> C[HOG + LR / CNN / ResNet-18]
  C --> D[Validation-only checkpoint and threshold selection]
  D --> E[Frozen experiment lock]
  E --> F[Shenzhen internal test]
  E --> G[Montgomery external test]
  F --> H[Error, domain shift and Grad-CAM analysis]
  G --> H
  E --> I[FastAPI research inference]
  I --> J[Streamlit research dashboard]
  H --> J
```

## Dataset and split

Official source: [NLM Tuberculosis Chest X-ray Datasets](https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html).

| Split | Normal label | TB-associated label | Total |
|---|---:|---:|---:|
| Shenzhen train | 228 | 235 | 463 |
| Shenzhen validation | 49 | 50 | 99 |
| Shenzhen internal test | 49 | 51 | 100 |
| Montgomery external test | 80 | 58 | 138 |

Raw X-rays, model weights and per-case results are intentionally excluded from Git. Review the original dataset terms before use or redistribution. Exact pixel and case-ID checks cannot rule out near-duplicates or patient overlap beyond available identifiers.

## Local setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -v
```

For GPU installations use the matching PyTorch/torchvision packages from https://pytorch.org/get-started/locally/. Dependency ranges are not an exact environment lock.

## Reproduce the research workflow

Run in a **fresh workspace**; do not overwrite the original v1.0 artifacts. Exact numerical reproducibility across platforms or library versions is not guaranteed. The published test data have already been evaluated, so reproduction is not a new independent validation.

Download and extract the official datasets to `data/raw/shenzhen/CXR_png/` and `data/raw/montgomery/CXR_png/` with original filenames. If `scripts/download_data.py` is available, it automates download from the NLM directory indexes.

```powershell
python -m src.data
python -m src.train --model hog
python -m src.train --model cnn --epochs 10 --batch-size 8 --size 224 --cpu
python -m src.train --model resnet18 --pretrained --epochs 5 --batch-size 8 --size 224 --lr 0.0001 --cpu
python -m src.threshold --model hog --target-recall 0.90
python -m src.threshold --model cnn --target-recall 0.90
python -m src.threshold --model resnet18 --target-recall 0.90
python -m src.final_evaluation
python -m src.research_analysis
python -m src.research_analysis --repair-summary
```

Use `src.final_evaluation` to evaluate saved checkpoints without retraining. Do not use the legacy `src.train --final-eval` for frozen evaluation. Preserve thresholds selected on validation only. The evaluator and analysis modules protect existing outputs. Future model development requires a separate untouched evaluation set.

## Run the application

After generating local artifacts (including `checkpoints/resnet18.pt` and `results/final_evaluation/experiment_lock.json`), run:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another activated terminal:

```powershell
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

- Dashboard: http://127.0.0.1:8501
- API health: http://127.0.0.1:8000/health
- Model metadata: http://127.0.0.1:8000/model-info
- Swagger: http://127.0.0.1:8000/docs
- Research scoring: `POST /research-score?explain=true` with a multipart image file.

The root API URL is not defined. A clean clone needs locally generated artifacts for the complete dashboard and inference. The local Windows dashboard was verified by its developer; Docker configuration is included but container execution is not verified. Optional: `docker compose up --build` after generating artifacts and stopping local servers to avoid port conflicts.

## Repository layout

```text
src/          Data, models, training, metrics, thresholds, frozen evaluation, research analysis
backend/      FastAPI research scoring
dashboard/   Streamlit research workbench
scripts/      Dataset downloader (if retained)
configs/      Experiment protocol
reports/      Aggregate findings, dataset card, model card
tests/        Automated component and API tests
.github/      CI workflow
```

## Future work

Investigate acquisition and preprocessing effects under a new experimental protocol, with another untouched evaluation set. Assess calibration, robustness and subgroup performance where suitable metadata are available. No clinical readiness claims are made.
