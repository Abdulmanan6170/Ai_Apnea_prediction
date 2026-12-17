# Required analysis: is short-horizon prediction genuinely hard?

## 1. Detection was not used to leak prediction answers

The detection setup uses the subject-split subject groups and labels each complete minute independently. The prediction setup uses a stricter label: minute `i` must be `N` and minute `i+1` must be `A`. Thus, a window whose apnea episode is already in progress is negative, even if the sample is inside an apnea region. Prediction history is `[t-5 min, t]` and never includes future samples.

The positive-prevalence split is not evidence of leakage by itself: detection prevalence was 41.5% in validation and 46.9% in test, while prediction prevalence was only 1.3% in validation and 1.7% in test. Detection therefore has a separate, much more favorable definition. It was not mislabeled into prediction, and prediction subjects and windows do not overlap across train/validation/test.

The detection result also rules out a catastrophic setup failure. It achieved test AUPRC 0.5765 for the feature baseline and 0.5786 mean across deep seeds, versus prevalence 0.4688, and AUROC 0.6434–0.6686. This shows that the WFDB annotations, 100 Hz alignment, window boundaries, subject split, preprocessing, and evaluation code can find a real ECG/annotation relationship. In particular, the minute labels and samples are aligned enough for a moderate detection signal.

## 2. Controls separating setup from task difficulty

I used four controls:

- **Subject-level isolation:** 18 train, 6 validation, and 6 test subjects. No subject appears in two splits.
- **Shuffled prediction labels:** a 1D-CNN trained on training-window labels shuffled within the training set gave test AUPRC 0.0197 and AUROC 0.4624, compared with true prediction AUPRC 0.0397 and AUROC 0.5859 at mean seed 42–44. This is consistent with the real model retaining weak signal rather than pipeline-label leakage.
- **Horizon sweep:** a fixed baseline style on prospective windows produced test AUPRC 0.0380 for 1 minute, 0.0682 for 3 minutes, and 0.0832 for 5 minutes. Prevalence also changes in this sweep (1.7%, 5.0%, 7.9%), so absolute AUPRC rises partly from the changed label. More importantly, AUROC stayed weak (0.4671, 0.5082, 0.4681), not showing a convincing horizon relationship.
- **Record-level class shift:** c08 has no positive detection or prediction windows in the test set and would be impossible to rank by a positive class. This is handled honestly in the results, and it explains why aggregate and per-record interpretation differ.

The controls do not prove every form of leakage absent, but they make a specific alternative unlikely: the low prediction result is not simply caused by broken labels or the wrong metric. It is primarily consistent with very rare, weakly predictable onset events and substantial subject-specific variation.

## 3. Repeated runs

I ran the deep model with seeds 42, 43, and 44. Detection test AUPRC was 0.5786 ± 0.0043 and AUROC was 0.6686 ± 0.0078. Prediction test AUPRC was 0.0397 ± 0.0037 and AUROC was 0.5859 ± 0.0073. The prediction ranking was modestly above chance on average, but F1 variability was 0.0664 ± 0.0108 and recall was 0.2179 ± 0.0742. This is not enough seed-stable evidence for clinical or practical use.

The final submitted predictions use seed 42. I did not choose seed 42 after looking at test performance: it was the designated reproducible final seed, while validation controlled threshold selection.

## 4. Error pattern

The seed-42 prediction model has 15 true positives, 37 false negatives, 459 false positives, and 2475 true negatives. It catches only 29% of true next-minute onset windows at the validation-selected threshold. A particularly important pattern is subject concentration: a16 has AUPRC 0.064 and 263 threshold-predicted positives, while a02 has AUPRC 0.124 and 193 predicted positives. a06 and a11 have per-record AUPRC near 0.023 and 0.028. c08 has no positives and still receives 8 predicted positives. These results indicate that a substantial fraction of false positives are subject- and morphology-driven rather than evenly distributed random noise.

Detection per-record AUPRC ranges from 0.361 on a11 to 0.706 on a02, while c08 is undefined because it has no positives. Detection is therefore workable but still subject-sensitive. The 16 flat 1-minute windows are retained, but no record is silently dropped.

## 5. What result would convince me prediction is learnable?

I would require all of the following:

1. Test AUPRC materially and repeatedly above positive prevalence in a held-out subject set, not merely one decimal improvement or a small AUROC difference.
2. A seed-stable, confidence-interval-supported ranking improvement over both the feature baseline and shuffled-label control.
3. Clear calibration or at least a large, clinically justified precision-recall operating point, especially because 264 of 14476 prediction windows are positive.
4. Consistent per-record behavior, rather than a few subjects accounting for most of the gain.
5. A likely discovery that survives a horizon sweep and a future-start label check, preferably with a detection-vs-prediction control showing that prediction is weaker because the target is harder rather than because of label or window bugs.

We did not observe this level of evidence. The most important comparison is between true and shuffled prediction labels: real AUPRC 0.0397 versus shuffled 0.0197 is weak and not a definitive separation. The deep model's mean test AUPRC 0.0397 is close to the feature baseline 0.0410 and the true test prevalence 0.0174. AUROC 0.5859 is modest and inconsistent with a practical early-warning system. Therefore, the honest conclusion is that short-horizon onset prediction is difficult with this ECG-only feature/model setup and is not demonstrated as learnable here.
