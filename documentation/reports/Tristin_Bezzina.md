# Tristin Bezzina · RF-DETR

Author draft for the [technical report](../latex/technical-report.pdf) · [Build guide](../pipeline.md#technical-report) · [Detector notebook](../../notebooks/2_RFDETR_TristinBezzina.ipynb) · [AI journal](../ai-journal.md)

## Shared contribution

My shared contribution focused on the comparative analysis of the five detectors. I developed the [comparison notebook](../../notebooks/3_results_comparison.ipynb), using the existing shared evaluation framework to compare the validation-selected checkpoints on the same 150 held-out test frames containing 467 annotated logos. Before comparing performance, I verified that the saved predictions and evaluation results followed the same dataset partitions, CPU inference protocol and scoring criteria.

In addition to comparing AP50, AP75, AP50–95, precision, recall and F1, I investigated how detection performance varied according to logo size, the number of logos per frame and bounding-box localisation. The size groups were motivated by the dataset EDA, which identified a predominance of small logos. I also examined false positives on empty-label frames and investigated whether missed logos were associated with insufficient prediction confidence or poor localisation.

I compared predictions from all five detectors on the same representative test frames to investigate differences that were not apparent from the aggregate metrics alone. The comparison identified strengths and weaknesses across the detectors, including differences in small-logo recall, false alarms and performance in crowded scenes. These findings were discussed in relation to the respective architectures and training methodologies, acknowledging that differences in performance cannot be attributed solely to architecture.

[Comparison notebook](../../notebooks/3_results_comparison.ipynb) · [Comparison tables and figures](../../results/comparison/) · [Shared evaluation protocol](../pipeline.md#evaluation)

## Detector implementation

### Architecture and adaptation

I selected RF-DETR Small to investigate a transformer-based approach to physical logo detection. Unlike detectors that rely on predefined anchor boxes, RF-DETR uses object queries to identify potential objects within an image. Its DINOv2 backbone extracts visual features from image patches, while the transformer decoder uses attention to retrieve relevant information from these features. Separate classification and bounding-box regression heads determine whether a query represents a logo and predict its location.

I started with the official COCO-pretrained RF-DETR Small weights to retain previously learned visual representations. The classification head was adapted from 91 internal outputs to two, consisting of the Logo foreground class and an internal background slot. The remaining pretrained parameters, including those of the backbone and bounding-box regression head, were retained at initialisation.

Before training, I verified that the native dataset loader correctly interpreted the shared YOLO annotations and retained images with empty labels. Forward passes on training images containing zero, one and multiple logos produced valid classification and regression losses. Images without logos contributed classification loss but no bounding-box regression loss, since there were no objects to localise. These checks were performed without updating the model parameters.

### Training and checkpoint selection

I trained three [configurations](../../configs/rfdetr-search.json) using RF-DETR 1.14.0 on an RTX 3090. Each run started independently from the original COCO-pretrained weights and used the same frozen v3 partitions, seed 42, batches of 16 and AdamW.

I retained the documented fine-tuning settings of a main learning rate of 0.0001, encoder learning rate of 0.00015 and weight decay of 0.0001. The default step scheduler kept the learning rates constant within the 50-epoch budget. Validation was performed after each epoch using exponential moving average (EMA) weights. Early stopping used a patience of ten validation checks, while the checkpoint with the highest validation AP50–95 was retained.

Rather than conducting an exhaustive hyperparameter search, I investigated two targeted modifications motivated by the weaknesses identified through validation analysis. Other training settings were kept unchanged to isolate the effect of each modification.

### Input resolution and small-logo detection

The [512-pixel baseline](../../results/rfdetr/training/baseline_20261226T172618736211Z/validation/summary.json) achieved 21.85% shared validation AP50–95. At confidence 0.25 and IoU 0.50, it detected 110 of 293 small logos, compared with 322 of 498 larger logos.

RF-DETR Small uses 16-pixel patches. Increasing its input resolution from 512 × 512 to 640 × 640 expands the spatial patch grid from 32 × 32 to 40 × 40. I investigated whether finer spatial sampling would improve the representation of small logos and allow their bounding boxes to be localised more accurately. Upscaling the existing 512-pixel export cannot recover visual detail already lost during dataset preparation.

The [640-pixel configuration](../../results/rfdetr/training/high_resolution_20261227T100942931645Z/validation/summary.json) recovered 25 additional small logos at IoU 0.50 and 21 additional small logos at IoU 0.75. However, overall AP50–95 increased by only 0.03 percentage points, while recorded training time increased by approximately 55%. The results support the use of higher resolution for small-logo detection but do not establish a substantial overall performance advantage.

### Hard-negative sampling investigation

Increasing the input resolution reduced false negatives from 359 to 331, but false positives increased from 593 to 611. I therefore considered presenting challenging negative training images more frequently to improve the detector's ability to reject logo-like distractors.

The 640-pixel checkpoint produced detections on 85 of the 338 empty-label training frames at confidence 0.25. Visual inspection of selected examples revealed inconsistent treatment of official and institutional emblems. For instance, a courtroom crest was annotated in `img_c86a0340ef0c` but remained unlabelled in `img_33e0a145bcda`, despite both frames originating from the same source video.

I did not proceed with hard-negative sampling because oversampling inconsistently labelled images could reinforce contradictory training signals and encourage the detector to reject genuine logos. The dataset annotations remained unchanged.

### Colour augmentation

Both unaugmented configurations reached their highest validation AP50–95 at epoch 5, while training loss continued to decrease through epoch 15. This indicated that further optimisation of the training objective did not necessarily improve performance on unseen validation images.

I investigated mild colour augmentation at 640 × 640 to determine whether additional appearance variation during training could improve generalisation. The transform varied brightness and contrast by up to 10% and saturation by up to 8%, with a probability of 0.50 per image. Hue remained unchanged to preserve useful brand colour information.

The augmentation was inserted after the existing resize operation and before normalisation, preserving the original preprocessing and bounding-box coordinates. Validation and test images were not augmented.

### Validation comparison and final model selection

The three configurations were evaluated on the same 300 validation frames using the shared COCO evaluator. Small logos are defined as those with a shorter bounding-box side below ten pixels at a fixed 300 × 300 reference resolution. This keeps the size groups independent of the model's input resolution.

Precision, recall, F1 and error counts use confidence 0.25 and matching IoU 0.50.

| Configuration | AP50 | AP75 | AP50–95 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 512 | 42.55% | 19.67% | 21.85% | 42.15% | 54.61% | 47.58% |
| Higher resolution 640 | 41.38% | 20.21% | 21.88% | 42.95% | 58.15% | 49.41% |
| **640 with colour augmentation** | **43.35%** | **22.17%** | **22.91%** | 42.24% | 58.15% | 48.94% |

| Configuration | Small recall at IoU 0.50 | Small recall at IoU 0.75 | False positives | False negatives |
|---|---:|---:|---:|---:|
| Baseline 512 | 37.54% | 17.75% | 593 | 359 |
| Higher resolution 640 | 46.08% | 24.91% | 611 | 331 |
| **640 with colour augmentation** | **47.10%** | **27.99%** | 629 | 331 |

Relative to the unaugmented 640-pixel configuration, colour augmentation improved validation AP50–95 by 1.03 percentage points and AP75 by 1.96 points. It also recovered nine additional small logos at IoU 0.75. Overall recall remained unchanged at the fixed confidence threshold, while false positives increased by 18.

I selected the epoch-5 [colour augmentation checkpoint](../../weights/rfdetr/manifest.json) because it achieved the highest validation AP50–95. The unaugmented 640-pixel configuration retained higher precision and F1 at confidence 0.25. All three runs stopped after 15 epochs, and colour augmentation did not eliminate the early validation peak.

## Test results and analytics

I evaluated the selected checkpoint on all 150 held-out frames from the frozen v3 split using CPU inference and the [shared evaluation protocol](../pipeline.md#evaluation). Predictions were exported in the original dataset coordinates.

| AP50 | AP75 | AP50–95 | Precision | Recall | F1 | TP | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 45.56% | 30.11% | 27.59% | 47.92% | 59.10% | 52.92% | 276 | 300 | 191 |

At the shared confidence threshold, RF-DETR produced 576 detections and matched 276 of the 467 annotated logos. It produced 32 false positives across 21 of the 44 empty-label frames, while the remaining 268 false positives occurred in frames containing annotated logos.

### Performance by logo size and localisation

| Short side at 300 × 300 | Annotated | Recall at IoU 0.50 | Recall at IoU 0.75 |
|---|---:|---:|---:|
| Below 10 px | 189 | 47.62% | 33.86% |
| At least 10 px | 278 | 66.91% | 56.12% |
| Overall | 467 | 59.10% | 47.11% |

Small logos accounted for 99 of the 191 missed annotations. The median IoU among the 276 matched detections was 0.845, indicating that many successful detections were well localised. However, only 220 annotations remained matched when the IoU requirement increased to 0.75.

For 137 of the 191 missed logos, a candidate reached an IoU of at least 0.50 but scored below confidence 0.25. This suggests that insufficient confidence, rather than localisation alone, contributed to many missed detections.

![RF-DETR test recall by logo size, false-positive distribution and missed-logo diagnostics.](../../results/rfdetr/evaluation/test_analytics.png)

### Representative detections

In `img_27932b7a1abf`, RF-DETR matched all three annotated wall and lectern emblems without additional detections. Their IoU values ranged from 0.852 to 0.958, demonstrating accurate localisation against the existing annotations.

In `img_60ea4d064b28`, the detector matched five of six annotated pitch-side logos. The missed logo had a candidate with IoU 0.790 but confidence 0.209, illustrating how a correctly localised candidate can be excluded by the confidence threshold.

In `img_2a9327597ee5`, the digitally presented *inkontru* title received a confidence score of 0.580 despite the frame containing no annotated logos. In `img_ca6de994773d`, the detector matched only one of twelve logos in a crowded hockey scene. These examples demonstrate difficulties distinguishing physical logos from broadcast graphics and detecting small marks in crowded scenes.

![Representative RF-DETR detections showing correct matches, localisation and confidence errors, a broadcast-graphic false positive and missed logos in a crowded scene.](../../results/rfdetr/evaluation/test_examples.png)

### Findings and limitations

Increasing the input resolution improved small-logo recall, while colour augmentation additionally improved AP50–95 and matching at stricter IoU thresholds. Nevertheless, the final detector missed over half of the smallest annotated logos at the shared confidence threshold and continued to produce false positives.

The patch-based feature representation may contribute to difficulties representing small and narrow logos, particularly after resizing the dataset export. However, the presence of well-localised candidates with insufficient confidence indicates that spatial resolution alone does not explain these errors.

Inconsistent annotations also limit the interpretation of individual detections. Official emblems are annotated in some frames but not in others, while some unmatched predictions appear to cover physical sponsor boards. Such inconsistencies may affect both training and measured detection performance. Their prevalence across the dataset has not been established.

Each configuration was trained using one random seed, meaning that the observed improvements do not establish statistical significance. Furthermore, the higher test AP50–95 compared with validation AP50–95 reflects performance on different dataset partitions rather than an additional improvement to the model.

## References and figures

- [RF-DETR paper](https://arxiv.org/abs/2511.09554).
- [RF-DETR Small API](https://rfdetr.roboflow.com/latest/reference/small/) and [training parameters](https://rfdetr.roboflow.com/latest/learn/train/training-parameters/).
- [Detector notebook](../../notebooks/2_RFDETR_TristinBezzina.ipynb) and [training configurations](../../configs/rfdetr-search.json).
- [Selected training configuration](../../results/rfdetr/training/colour_augmentation_20261227T125221273861Z/training_config.json) and [checkpoint manifest](../../weights/rfdetr/manifest.json).
- [Test metrics](../../results/rfdetr/evaluation/comparison_metrics.csv), [frame-level analytics](../../results/rfdetr/evaluation/frame_analytics.csv) and [bounding-box detections](../../results/rfdetr/evaluation/detections.csv).