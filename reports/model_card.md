# TB-Screen AI v1.0 — model card

**Research only. Not for clinical screening, diagnosis, treatment, or risk estimation.**

Primary model: ImageNet-initialized ResNet-18 fine-tuned on Shenzhen. Binary dataset labels, not confirmed clinical outcomes for new patients. Frozen threshold: 0.3354181945323944, chosen on validation only to maximize specificity subject to sensitivity >= 90%. Input: 224 x 224, aspect-ratio preserving padding, robust grayscale scaling and ImageNet normalization. Checkpoint SHA-256: `db0543953fd3115196ee316551791e5585f0f74750636411305cdcd05018909b`.

800 NLM images validated: Shenzhen train 463, validation 99, internal test 100; Montgomery external 138. Exact decoded-pixel and case-ID duplicate checks passed; near-duplicates and patient-level overlap beyond available identifiers cannot be ruled out. Dataset labels and small retrospective samples limit inference.

| Metric | Internal | External |
|---|---:|---:|
| Accuracy | 86.00% | 75.36% |
| Sensitivity | 94.12% | 63.79% |
| Specificity | 77.55% | 83.75% |
| F1 | 0.8727 | 0.6852 |
| ROC-AUC | 0.9364 | 0.8336 |
| Average precision | 0.9225 | 0.8086 |
| FN / FP | 3 / 11 | 21 / 13 |
| Sensitivity 95% Wilson CI | 84.08–97.98% | 50.93–74.95% |
| Specificity 95% Wilson CI | 64.12–86.98% | 74.16–90.25% |

External sensitivity fell by 30.33 percentage points. The experimental target was not achieved externally. Model scores are not calibrated probabilities. No prospective clinical validation, subgroup performance or deployment safety study. Grad-CAM is positive-logit attribution, not lesion localization. Keep frozen artifacts unchanged; future model development requires another independent test set.

Source datasets: [NLM Tuberculosis Chest X-ray Datasets](https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html).
