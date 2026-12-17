# Temporal ECG Apnea Event Detection and Prediction

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place the supplied WFDB files in `data/`. The expected record prefix pattern is `a01.hea`, `a01.dat`, `a01.apn`, plus any supplied `r`/`er` companions.

## Run

```bash
python src/run_pipeline.py --data data --out outputs --epochs 5
```

The pipeline:

1. Reads ECG and one-minute apnea annotations with `wfdb`.
2. Uses 60-second, non-overlapping detection windows.
3. Uses five minutes of history to predict a new apnea onset in the following minute. A positive requires the current minute to be N and the next minute to be A.
4. Uses a subject-level 60/20/20 train/validation/test split.
5. Trains a logistic-regression ECG feature baseline and a three-layer 1D-CNN, for both tasks.
6. Writes `outputs/results.json`, `outputs/detection_windows.npz`, `outputs/prediction_windows.npz`, and root `predictions.csv`.

## Split

Random seed 42, subject-level split:

- Train: 18 subjects
- Validation: 6 subjects
- Test: 6 subjects

Test subjects are `a02, a03, a06, a11, a16, c08`. The test set was not used for fitting or threshold selection.

## Model choices

The baseline uses robustly normalized ECG one-minute features (distribution, variability, derivative, and spectral-band features), with a StandardScaler and class-balanced logistic regression. For prediction, five consecutive minute feature vectors are concatenated.

The deep model is a lightweight 1D-CNN on 10 Hz ECG sequences: 600 samples for detection and 3000 samples for five-minute prediction history. BCE loss is weighted by positive prevalence. Deep runs use seeds 42, 43, and 44; seed 42 is the final test-model choice.

Only ECG is used. Respiratory and SpO₂ channels are intentionally excluded, so inference does not depend on those modalities.

## Hardware

Runs on CPU or CUDA. A CPU run took less than the assignment's practical Colab target with five epochs. All random seeds are explicitly set in NumPy, Python, and PyTorch.
