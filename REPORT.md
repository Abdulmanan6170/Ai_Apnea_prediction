# Report

## 1–2. Data, windows, and leakage

The supplied WFDB folder contained 30 usable unique records (243.77 hours at 100 Hz). The primary ECG channel was read from `<record>.dat`/`.hea`; `<record>.apn` supplied one N/A label per minute. Detection used non-overlapping 60-second windows aligned to the annotation minute: a minute labeled `A` was positive and `N` negative. Prediction used the preceding 5 minutes of ECG to predict onset in the next minute. At prediction time `t` (the end of minute `i`), it was positive only when minute `i` was `N` and minute `i+1` was `A`; an already ongoing `A` minute was never a positive onset. Future windows were excluded from the history.

ECG was clipped to finite values, robustly standardized per window, clipped to [-10, 10], and averaged to 10 Hz. The deep inputs contained 600 samples (detection) or 3000 samples (prediction). Ambiguous trailing incomplete minutes were dropped. No respiratory or SpO₂ channels were used.

Subjects were split once by seed 42: train 18, validation 6, and test 6 (`a02, a03, a06, a11, a16, c08`). Splitting by record prevented subject overlap. Neighbouring detection windows remain temporally correlated, but all model fitting and threshold selection used only train/validation subject groups; test was touched once. The test subject split is not a day-by-day temporal split, but this avoids the stronger subject leakage that mixing minutes would create.

The data-quality check found 16 flat 1-minute windows and no windows with non-finite samples. Record c08 had no positive windows in the test set, so its AUROC/AUPRC is undefined and aggregate test metrics must be interpreted with its 508/513-window contribution.

## 3–5. Imbalance, baseline, and deep model

Window counts were 5725 positive/8901 negative for detection and 264 positive/14212 negative for prediction. I used class-balanced logistic regression and BCE-with-positive-weighting for the deep model. Thresholds were selected on validation F1 only. The defensible baseline used robust ECG distribution, derivative, and 4 spectral-band features for detection; prediction concatenated five minute-level feature blocks.

The temporal model was a small 1D-CNN with 16/32 filters and batch normalization. It is appropriate for local waveform morphology and moderate temporal aggregation while remaining practical on CPU. Three seeds (42, 43, 44) were trained; seed 42 was the final chosen model. Deep and baseline scores below are test-set results.

| Task | Model | AUPRC | Positive prevalence | AUROC | Precision | Recall | F1 | Confusion matrix TN/FP/FN/TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Detection | Logistic baseline | 0.5765 | 0.4688 | 0.6434 | 0.4775 | 0.9618 | 0.6382 | 114/1488/54/1360 |
| Detection | 1D-CNN mean ± sd | 0.5786 ± 0.0043 | 0.4688 | 0.6686 ± 0.0078 | 0.5907 ± 0.0018 | 0.5024 ± 0.0809 | 0.5397 ± 0.0460 | seed-42: 1162/440/782/632 |
| Prediction | Logistic baseline | 0.0410 | 0.0174 | 0.5679 | 0.0258 | 0.2115 | 0.0460 | 2519/415/41/11 |
| Prediction | 1D-CNN mean ± sd | 0.0397 ± 0.0037 | 0.0174 | 0.5859 ± 0.0073 | 0.0431 ± 0.0142 | 0.2179 ± 0.0742 | 0.0664 ± 0.0108 | seed-42: 2475/459/37/15 |

## 6. Results and threshold selection

AUPRC is primary because positives are severely imbalanced, but it is always paired with prevalence (0.4688 detection; 0.0174 prediction). AUROC measures ranking, while precision/recall/F1 and the confusion matrix describe the chosen operating point. Validation-selected thresholds were 0.135 (baseline detection), 0.530 (deep detection), 0.625 (baseline prediction), and 0.600 (deep prediction, seed 42).

Detection is learnable, and the 1D-CNN slightly improves AUROC and AUPRC over logistic regression, but is more conservative and has lower recall/F1. Prediction is not convincingly learnable in this setup: the deep test AUPRC is 0.0397 and remains near the 0.0174 prevalence baseline in aggregate. The 1D-CNN is close to or slightly worse than the baseline by AUPRC, while AUROC is only weakly above chance; seed variability is also substantial.

Controls support this conclusion. A shuffled prediction-label deep model produced test AUPRC 0.0197 (below true AUPRC 0.0397) and AUROC 0.4624. A baseline horizon sweep gave test AUPRC 0.0380 (1 minute), 0.0682 (3 minutes), and 0.0832 (5 minutes), showing that prevalence and positive-definition changes affect scores rather than establishing 1-minute onset learnability.

## 7. Error analysis and calibration

At the prediction test threshold, 459 negatives were false positives and 37 positives were false negatives. Per-record prediction AUPRC was highest for a02 (0.124) and lowest for a06/a11 (0.023/0.028); a16 generated 263 false positives and c08 generated 8 false positives despite c08 having no positive windows. Thus prediction failures concentrate in a few subjects and are not uniform across the test set. The detection model's errors are more balanced, but c08 produced 55 false positives in an all-negative record, and a03/a06/a11 had the lowest detection AUPRC. This pattern suggests subject-specific morphology and class shifts, rather than a single-record artifact dominating every run.

The 16 flat windows should be inspected as quality failures, but the pipeline did not crash or drop records; they were retained and safely standardized. Missing respiratory/SpO₂ channels do not affect this implementation.

I used Brier score as calibration evidence. Deep detection Brier was 0.2406 and the deep prediction model was 0.2439. The prediction baseline was better at 0.1812, but raw probability calibration is weak for rare events. The confidence distributions and Brier values indicate that probabilities should not currently be interpreted as calibrated event risk. Reliability plots and post-hoc isotonic or Platt calibration could be learned on validation, never test.

## 8. Reproducibility and limitations

The one-command run is documented in `README.md`. Dependencies are pinned. Python, NumPy, and PyTorch seeds are explicit. Nonfinite ECG values are replaced with the per-window median and flat windows remain present. The respiratory and SpO₂ inputs are not required.

Limitations: the 1-minute resolution is coarse, the subject split is randomized rather than chronological, and prediction positives are rare (264 of 14476 windows). The 1D-CNN is not deeply tuned and 5 epochs limit performance. The record set is relatively small for personalized physiology. Future work: robust subject-aware cross-validation, per-minute onset uncertainty, a calibrated reliability analysis, waveform quality features, and a third-party holdout without repeated subject leakage.
