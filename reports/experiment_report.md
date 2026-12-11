# TB-Screen AI v1.0 — retrospective experiment report

## Protocol
800 images passed integrity, exact decoded-pixel duplicate and case identifier checks (79.05 seconds reported). Shenzhen 463/99/100 train/validation/test; Montgomery 138 external. Seed 42. HOG + logistic regression, CNN and pretrained ResNet-18 were trained using Shenzhen only. Checkpoints and thresholds selected on validation only, then frozen before held-out testing. Six original automated tests passed. No further fitting or threshold selection during retrospective analysis.

| Model | Internal AUC | External AUC | Internal sensitivity | External sensitivity |
|---|---:|---:|---:|---:|
| HOG + LR | .8984 | .6263 | 90.20% | 72.41% |
| CNN | .9124 | .5485 | 92.16% | 8.62% |
| ResNet-18 | .9364 | .8336 | 94.12% | 63.79% |

ResNet-18 was selected by validation ROC-AUC (.9310), with validation sensitivity 92% and specificity 75.51% at the frozen threshold. See model card for detailed test metrics and Wilson intervals. External generalization is limited; this is not a clinically validated system.

## Descriptive domain differences
| Split / label | n | Mean width | Mean height | Mean scaled intensity | Mean scaled std | Mean model score |
|---|---:|---:|---:|---:|---:|---:|
| Shenzhen / 0 | 49 | 2738.88 | 2772.20 | .6642 | .2603 | .2214 |
| Shenzhen / 1 | 51 | 2635.53 | 2755.02 | .6295 | .2785 | .8934 |
| Montgomery / 0 | 80 | 4336.10 | 4575.90 | .4406 | .3215 | .1508 |
| Montgomery / 1 | 58 | 4200.41 | 4711.59 | .4466 | .3209 | .4983 |

Shenzhen test: 95 palette-indexed and 5 RGB images. Montgomery: 138 grayscale images. Normalized intensity statistics are not measurements of raw exposure. Source differences and positive-score shift are consistent with domain shift; causal mechanisms are unestablished. ResNet-18 produced 48 total errors (14 internal and 34 external). Sixteen Grad-CAM examples were generated, but no clinical localization conclusions were verified. Do not select models or thresholds using these retrospective test observations.

## Reproducibility
Use the experiment lock and saved model checkpoint; run the final evaluator only in a new evaluation directory if needed. Existing outputs are intentionally preserved. Raw images and individual-case results should not be published by default. Refer to the NLM dataset terms before redistribution.
