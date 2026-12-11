# v1.0 experiment protocol and final decisions

This records the workflow actually used, including the validation-stage change from the original fixed 0.5 threshold. It is not a prospective clinical protocol.

- Seed 42. Shenzhen stratified split: 463 train, 99 validation, 100 internal test. Montgomery: 138 external only.
- HOG + standardized logistic regression: 128 x 128 preprocessing. Custom CNN: 10 epochs, 224 x 224, batch size 8, AdamW learning rate 0.001. ResNet-18: ImageNet initialization, 5 epochs, 224 x 224, batch size 8, AdamW learning rate 0.0001 (see local config.json for run settings).
- Neural checkpoint selection: highest validation ROC-AUC. Initial baseline threshold 0.5; before held-out testing, select threshold maximizing specificity subject to validation sensitivity >= 0.90, with deterministic tie-breaking in src/threshold.py. This is an experimental target, not a clinical requirement.
- Primary model: highest validation ROC-AUC among models meeting the experimental sensitivity target. ResNet-18 selected. Exact threshold: 0.3354181945323944.
- Freeze checkpoint and manifest hashes and thresholds with src/final_evaluation.py; use saved checkpoints, not retraining. Report accuracy, precision, sensitivity, specificity, F1, ROC-AUC, average precision, confusion counts and Wilson confidence intervals for sensitivity and specificity.
- No threshold tuning or training on held-out sets. Subsequent analysis is descriptive and retrospective only. Future development requires a new untouched evaluation set.
- Exact decoded-pixel and case-ID checks cannot exclude near-duplicates or patient overlap beyond available identifiers. Model outputs are dataset-label scores, not calibrated clinical probabilities.
