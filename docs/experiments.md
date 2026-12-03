# CUB-200 experiment record

The frozen Adam run selected epoch 15 on internal validation. Its single authorized evaluation on the official course split yielded 17.632% top-1 (210/1,191), cross-entropy 3.584577, and macro F1 14.890%.

## Seven-arm optimizer screen

Each arm used seed 42, 400 training images, 1,581 shared internal validation images, two epochs and 50 optimizer updates. Every arm selected epoch 2. Cross-entropy is the sample-weighted mean.

| Optimizer | Initial LR | Momentum | Weight decay | Epoch 2 correct | Internal top-1 | Internal cross-entropy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGD | 0.010 | 0 | 0 | 12 | 0.759% | 5.295631 |
| SGD | 0.010 | 0.9 | 0 | 7 | 0.443% | 5.273547 |
| SGD | 0.001 | 0.9 | 0 | 12 | 0.759% | 5.296228 |
| Adam | 0.001 | — | 0 | 13 | 0.822% | 5.261208 |
| Adam | 0.010 | — | 0 | 16 | 1.012% | 5.432315 |
| Adam | 0.001 | — | 0.0001 | 11 | 0.696% | 5.261035 |
| AdamW | 0.001 | — | 0.0001 | 12 | 0.759% | 5.261051 |

At zero decay, Adam at 0.010 got three more images right than Adam at 0.001 but had higher cross-entropy, which rose between the two epochs. The frozen full-data plan used Adam at 0.001 with zero decay. Its lower screen loss and the small, single-seed top-1 difference supported that choice. Adam with coupled decay had the lowest observed screen loss, only 0.000173 below the zero-decay 0.001 arm.

## Frozen full-data run

The reviewed cohort contains 9,012 training images and 1,581 internal validation images from the course training root. The review resolved exact cross-split matches, including an ambiguous conflicting-label pair. The run pinned the split and image-content hashes. The screen and full run shared 1,580 of 1,581 internal validation paths.

BirdCNN trained for 15 epochs and 8,460 updates using deterministic CPU settings (four threads, zero loader workers), seed 42, batch size 16, 96 × 96 RGB inputs, training-only augmentation, dropout 0.4 and Adam with no decay. ReduceLROnPlateau monitored internal loss with factor 0.5 and patience 2. The learning rate stayed at 0.001 and both loss curves fell at every epoch.

Selection maximized unrounded internal top-1, then minimized internal cross-entropy, then preferred the earlier epoch. Epoch 15 uniquely maximized accuracy and also had the minimum loss. Both checkpoints loaded and their deserialized states matched, including the selected model and optimizer state. The exported MLflow best checkpoint matched the local file byte for byte.

## Internal and official results

Internal validation is an allocation of the course training root used for screening, learning-rate scheduling and checkpoint selection. Its epoch-15 metrics were reproduced in an independent inference pass. Official validation is the course-provided `data/val` split. It was used once for the final scored evaluation of the frozen checkpoint after selection. The split has 200 classes and differs from the canonical CUB-200-2011 benchmark split. The screen and frozen-run manifests resolve within the course training root, with no official image byte-identical to an image in those manifests.

| Cohort | Correct / images | Top-1 | Cross-entropy |
| --- | ---: | ---: | ---: |
| Internal validation | 275 / 1,581 | 17.394% | 3.627109 |
| Official course validation | 210 / 1,191 | 17.632% | 3.584577 |

Official macro precision, recall and F1 were 17.929%, 17.567% and 14.890%. The official confusion matrix independently reproduces the saved classification metrics. Official top-1 was 0.238 percentage points higher and loss was 0.042532 lower. The metrics describe different cohorts and the small difference does not establish improved generalization.

## Interpretation and limits

- The screen has one seed, 400 images and 50 updates per arm. Its rankings describe early learning under that budget. The full run changed the training cohort and update budget, so the absolute improvement does not isolate optimizer effects.
- The full run also has one seed. Internal validation was used to select the checkpoint, and the official evaluation captures one selected model on one course split. No estimate of between-seed variability or canonical benchmark result is available.
- The fixed 96 × 96 CPU configuration trades input detail for runtime. The official classes have five or six examples each, so per-class estimates are sensitive to individual predictions.
- Fingerprints, manifests and exact byte overlap checks support reproducibility and split isolation. Byte matching alone cannot exclude every transformed near-duplicate. The current source matches the frozen source record, while saved run artifacts do not independently contain a launch-time source digest or console journal.

## Historical coursework results

The original coursework artifacts and reports remain a separate record. The ten-class SVM used 384-dimensional features and had 56/57 correct for both kernels (98.25%). The original 200-class CNN used AdamW and obtained 216/1,191 (18.14%) at 15 epochs and 361/1,191 (30.31%) in the extended experiment. The extension restarted optimizer moments and RNGs. It therefore represents a different training procedure from the frozen 15-epoch Adam run. These historical results do not establish a controlled optimizer comparison.
