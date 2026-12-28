# Nathan Vella · RetinaNet

[Detector notebook](../../notebooks/2_RetinaNet_NathanVella.ipynb) · [Run instructions](../../results/retinanet/README.md) · [AI journal](../ai-journal.md)

## Shared contribution

Each group member annotated 300 frames in Roboflow. We peer-reviewed a sample from each allocation. The grouped v3 split keeps all frames from each video together, including frames without logos.

Two examples check the [group scoring rules](../../pipeline/evaluation.py). Intersection over union (IoU) measures the area shared by two boxes divided by the area they cover together.

**Two detections for one logo.** After duplicate suppression, suppose two boxes remain. The first scores 0.90 with IoU 0.90. It claims the logo because the evaluator processes detections in confidence order. The second scores 0.80 and overlaps the logo perfectly, but the logo has already been counted. One match and one false alarm give 50% precision, 100% recall and 66.67% F1.

**One low-confidence detection.** In a separate example, a single perfect box scores 0.10. It ranks first and gives 100% average precision (AP) for this example. At the group's confidence cutoff of 0.25 it counts as a miss. The [tests](../../tests/test_retinanet.py) show why we keep low scores when calculating AP.

The [analysis code](../../pipeline/retinanet_analysis.py) checks every frame. Matches plus false alarms must equal the number of detections. Matches plus misses must equal the number of annotations. It also recalculates precision, recall and F1 from the totals.

## Detector implementation

I used TorchVision RetinaNet ResNet-50 FPN v2 with COCO_V1 weights. The feature pyramid looks for objects at five scales, useful because 2,282 of 2,849 training logos occupy less than 1% of a frame. The new classification layer predicts one logo score per starting box (anchor). Focal loss (alpha 0.25, gamma 2) gives less weight to easy background examples. Generalised IoU loss trains the model to adjust the box edges.

The standard anchor sizes were 32, 64, 128, 256 and 512 pixels, with three scales and three aspect ratios at each level. Before training, 1,056 of 2,282 small logos overlapped an anchor at IoU ≥ 0.50. Halving the anchor sizes raised this to 1,755 but covered six fewer medium and one fewer large logo. This [geometry check](../../notebooks/2_RetinaNet_NathanVella.ipynb) measured starting boxes only. The trained model used standard anchors. A useful next experiment would train with smaller anchors while keeping the other settings fixed.

The Mac baseline used Apple MPS, Python 3.12.12, PyTorch 2.15.0 and TorchVision 0.29.2. TorchVision normalised 512 × 512 RGB inputs. Training used 1,049 frames, seed 42, shuffled batches of two and no extra augmentation. With just two frames per batch, the model kept its pretrained batch-normalisation statistics. The last three ResNet stages, feature pyramid and detection heads were trainable. SGD used a constant learning rate of 0.001, momentum 0.9, weight decay 0.0005 and a gradient norm limit of 10. The small learning rate limited changes to pretrained features. [Settings](../../configs/detectors.json) · [Implementation](../../pipeline/retinanet.py)

I stopped the [Mac baseline](../../results/retinanet/training/baseline_20261227T092207786074Z/history.csv) after ten epochs. Jake ran a separate experiment from COCO on an [RTX 3090](../../results/retinanet/training/full30_20261227T131403194519Z/runtime.json). He resumed that run after epoch 9. Both runs used full precision and batches of two. We ranked checkpoints on the same 300 validation frames by AP50–95, which rewards accurate box placement across ten overlap thresholds.

| [Validation run](../../results/retinanet/validation_selection.csv) | Best epoch | Last epoch | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Mac baseline | 10 | 10 | 28.02% | **14.62%** |
| RTX 3090 | 11 | 18 | **28.57%** | 14.51% |

**Did longer training help?** On the [RTX 3090](../../results/retinanet/training/full30_20261227T131403194519Z/history.csv), validation AP50–95 rose from 12.97% at epoch 10 to 14.51% at epoch 11. Training loss then fell from 0.205 to 0.130, but none of the next seven epochs beat that score. [Early stopping](../../results/retinanet/training/full30_20261227T131403194519Z/stop.csv) ended the run at epoch 18, well before the limit of 50.

Jake's run had higher AP50. The Mac checkpoint won on AP50–95 by just 0.11 percentage points. One run per device with different software versions cannot establish a hardware advantage. A [separate batch-16 trial](../../results/retinanet/training/superseded/full30_20261227T132632042307Z/history.csv) peaked at 10.52% AP50–95. It also used BF16 precision and fewer updates per epoch, so we cannot isolate the effect of batch size.

With the same [epoch 10 weights](../../weights/retinanet/manifest.json), [validation at 512, 640 and 768 pixels](../../results/retinanet/validation_sizes.csv) gave AP50–95 of 14.62%, 14.56% and 14.01% in 46.8, 69.1 and 87.6 seconds respectively. I kept 512 pixels because it scored highest and ran fastest.

## Test results and analytics

We tested the baseline before Jake’s run. Validation alone selected the same weights and input size, so we reused the original test predictions.

The [CPU evaluation](../../results/retinanet/evaluation/comparison_metrics.csv) used pycocotools 2.0.11 on all 150 grouped v3 test frames from 20 videos. AP50 uses IoU 0.50. AP50–95 averages ten IoU thresholds from 0.50 to 0.95. For the counts, each prediction needed confidence ≥ 0.25 and IoU ≥ 0.50 with an unused annotation.

| AP50 | AP50–95 | Precision | Recall | F1 | TP | FP | FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26.10% | 14.64% | 25.61% | 42.61% | 31.99% | 199 | 578 | 268 |

RetinaNet found at least one logo in 78 of 106 positive frames. Only 199 of 777 reported boxes matched, making false alarms the main limitation. The [frame records](../../results/retinanet/evaluation/frame_analytics.csv) show 42 false alarms across 20 of the 44 empty frames. The other 536 occurred in frames with logos.

[Recall by area](../../results/retinanet/evaluation/recall_by_size.csv) was 165/390 (42.31%) for small logos, 31/70 (44.29%) for medium logos and 3/7 (42.86%) for large logos. Small logos accounted for 225 of the 268 misses, largely because they dominated the test set. Only seven large logos were available. For 179 misses, a candidate reached IoU 0.50 but fell below the confidence cutoff. Lowering the cutoff could also increase false alarms.

[Example measurements](../../results/retinanet/evaluation/example_boxes.csv) use the top-left corner and width × height in pixels.

**Match.** In `img_191e77bc5218.jpg` the only prediction at (122.2, 123.8), 32.3 × 136.4, matched the only logo with confidence 0.277 and IoU 0.715.

**Miss.** In `img_067a19e1d2f1.jpg` the only logo measured 16.5 × 22.5 at (4.25, 239.75). A candidate at (4.9, 240.1), 16.9 × 20.8, reached IoU 0.837 but scored just 0.056. No detection passed the cutoff.

**False alarm.** In `img_006f7791f2ed.jpg` the single prediction at (205.1, 355.1), 190.5 × 46.1, scored 0.368. It covered stylised broadcast text, which falls outside the physical-logo definition.

![RetinaNet examples at confidence 0.25. From left to right, a match, a miss and a false alarm. Green boxes mark annotations and dashed orange boxes mark detections.](../../results/retinanet/evaluation/test_examples.png)

## References and figures

T.-Y. Lin et al., [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002), ICCV 2017. [TorchVision RetinaNet ResNet-50 FPN v2 and COCO weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.retinanet_resnet50_fpn_v2.html). [LogoSpotter-G9 v3](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/dataset/3) and [grouped split](../../data/splits/v3.csv).
