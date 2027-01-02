# Jake Desira · SSD

Author draft for the [technical report](../technical-report.pdf) · [Build guide](../pipeline.md#technical-report) · [Detector notebook](../../notebooks/2_SSD_JakeDesira.ipynb) · [AI journal](../ai-journal.md)

## Shared contribution

## Detector implementation

### Why use SSD300 for small logos?

At 300 × 300 pixels, 1,172 of the 2,849 training logos (41.1%) have a shorter side below ten pixels. I chose SSD300 because it let me test two possible explanations for missed logos. The default boxes might fit small marks poorly, or resizing the frame might remove the detail needed to recognise them.

SSD predicts from six feature maps. The finest map places candidate boxes more closely together, which is useful when several small logos appear side by side. Each location has four or six default boxes of different shapes. For each of the 8,732 boxes, the detector predicts a class score and adjusts the box coordinates.

I retained the VGG16 feature extractor and box regression layers from the COCO-pretrained SSD300. I replaced the classification head because the task groups every physical logo into one foreground class. The second score represents background, allowing SSD to reject candidate boxes that contain no logo.

### Training and checkpoint selection

I trained the [five configurations](../../configs/ssd-search.json) on an RTX 3090. Each run used seed 42, batches of 16 and SGD with momentum 0.9 and weight decay 0.0005. The initial learning rate was 0.001 except in the lower-rate run. The learning-rate scheduler halved the rate on a validation plateau, with a patience of five epochs. I retained the epoch with the highest validation AP50–95 and stopped after 20 epochs without improvement, subject to a 100-epoch limit.

The [baseline](../../results/ssd/training/baseline_20261222T133048599739Z/history.csv) used the standard boxes and no augmentation. Its validation AP50–95 peaked at epoch 14. Training loss continued to fall until early stopping at epoch 34, so lower training loss alone was a poor guide to checkpoint selection. The second run reduced the first box scale to 0.045. The third restored the standard boxes and randomly varied brightness and contrast by up to 20% and saturation by up to 15% during training. The last two runs each changed one aspect of this augmented model. One halved the initial learning rate. The other used a 512 × 512 input and recomputed the default box grid from the feature maps, giving 24,656 candidates.

### What changed on validation?

The [validation comparison](../../results/ssd/training/high_resolution_20261222T162405900565Z/validation_comparison.csv) uses the same 293 small and 498 larger logos throughout. The 10-pixel boundary refers to the shorter side at a common 300-pixel reference resolution. Recall uses confidence 0.25 and IoU 0.50. All scores are percentages. The final column counts empty frames with a false alarm out of 83.

| Variant | AP50 | AP50–95 | Small recall | Larger recall | Empty alerts |
|---|---:|---:|---:|---:|---:|
| Baseline | 20.46 | 9.27 | 7.51 | 51.41 | 68 |
| Smaller boxes | 19.48 | 8.72 | 9.22 | 41.16 | 64 |
| **Colour jitter** | **21.21** | **9.59** | **7.51** | **42.37** | **66** |
| Lower rate | 19.85 | 8.73 | 4.44 | 43.57 | 64 |
| 512-pixel input | 19.67 | 9.35 | 3.75 | 41.97 | 53 |

Reducing the first box scale increased the share of small training logos with a default box at IoU 0.50 or higher from 2.3% to 15.9%. On validation, small-logo matches rose from 22 to 27, while larger-logo matches fell from 256 to 205. The improvement in initial overlap translated into few additional detections, and overall AP50–95 fell by 0.55 percentage points. I therefore restored the standard boxes for the remaining experiments.

The 512-pixel run is best compared with the colour jitter run because both used the same augmentation and learning rate. It halved small-logo matches from 22 to 11, while reducing the number of empty frames with false alarms from 66 to 53. Increasing resolution also changed the prediction grid. These results leave open whether the loss of recall came from the grid or from how the model scored its candidates at the fixed threshold.

Colour jitter achieved the highest [validation AP50–95 at epoch 28](../../results/ssd/training/augmentation_20261222T145742164691Z/history.csv). I used that [checkpoint](../../weights/ssd/manifest.json) for testing after training stopped at epoch 48. Its advantage over the baseline was 0.32 percentage points with one seed. At the fixed threshold it missed more large logos than the baseline. This matters when the intended use is counting appearances at a single confidence setting.

### What does SSD learn from empty frames?

The dataset includes 338 training frames without logos. [TorchVision’s SSD loss](https://docs.pytorch.org/vision/stable/_modules/torchvision/models/detection/ssd.html#SSD.compute_loss) selects up to three hard negatives per positive match in each image. With zero matches it selects zero negatives. I checked the empty training frame `img_00aca6bb6fdb.jpg` and both classification and regression losses were zero. SSD still learns from background regions in frames with logos. Empty evaluation frames provide a direct check on false alarms.

## Test results and analytics

I evaluated the selected checkpoint on all 150 test frames in the [grouped v3 split](../../data/splits/v3.csv) using the CPU. The [shared evaluator](../../results/ssd/evaluation/comparison_metrics.csv) used pycocotools 2.0.11 for average precision (AP). AP50–95 averages over ten IoU thresholds from 0.50 to 0.95. Precision, recall, F1 and counts use confidence 0.25 and matching IoU 0.50.

| AP50 | AP50–95 | Precision | Recall | F1 | TP | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24.07% | 11.34% | 36.47% | 33.19% | 34.75% | 155 | 270 | 312 |

SSD produced 425 detections and matched 155 of the 467 annotated logos. It raised 47 false alarms across 25 of the 44 empty frames. In 43 frames the predicted count equalled the annotated count, but only 29 had every box matched with no extras. Counting alone would have hidden localisation errors in the other 14 frames.

Using the same short-side definition as in validation, SSD recovered [20 of 189 small logos and 135 of 278 larger ones](../../results/ssd/evaluation/recall_by_size.csv). That is 10.58% recall against 48.56%. The short-side measure captures narrow wordmarks that may fall into a larger area group in the exploratory analysis.

Of the 169 small logos SSD missed, 97 had a candidate with IoU of at least 0.50 but confidence below 0.25. For the other 72, no exported box reached that overlap. Low confidence therefore contributed to missed detections alongside poor localisation.

![SSD predictions on grouped NGD test frames. From left to right, three correct matches, a false alarm over a broadcast graphic and a sports scene with twelve missed logos.](../../results/ssd/evaluation/test_examples.png)

In `img_27932b7a1abf`, the three matched detections scored 0.742, 0.482 and 0.303. One [predicted box](../../results/ssd/evaluation/detections.csv) began at (176.45, 76.09) and measured 17.83 × 37.40 pixels in the 512-pixel export. The detector located both the wall emblem and the smaller marks on the lecterns.

In `img_3b78c30a8236`, a news graphic attracted a score of 0.993. The false detection began at (377.56, 351.06) and measured 122.35 × 39.92 pixels. A threshold high enough to remove this error would also remove all three correct detections above. In `img_ca6de994773d`, SSD missed all twelve logos. These examples illustrate two different problems for visibility monitoring, confusing an overlay with a physical mark and missing small instances in a crowded scene.

## References and figures

- W. Liu et al. [SSD: Single Shot MultiBox Detector](https://arxiv.org/abs/1512.02325), 2016. Original architecture and default box design.
- [SSD notebook](../../notebooks/2_SSD_JakeDesira.ipynb) and [training configuration](../../configs/ssd-search.json). The notebook records the box coverage and empty-frame loss checks.
- [Frame-level results](../../results/ssd/evaluation/frame_analytics.csv) and [box-level results](../../results/ssd/evaluation/detections.csv). The example frames are from Group 9’s LogoSpotter-G9 v3 export of the News Graphics Dataset.
