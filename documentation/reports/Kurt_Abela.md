# Kurt Abela · Faster R-CNN

Author draft for the [technical report](../technical-report.pdf) · [Build guide](../pipeline.md#technical-report) · [Detector notebook](../../notebooks/2_FasterRCNN_KurtAbela.ipynb) · [AI journal](../ai-journal.md)

## Shared contribution

Kurt refreshed the v3 EDA and checked sampled box positions against the images. Of 1,499 frames, 1,034 contain at least one of the 4,107 annotations and 465 have empty label files. Small boxes make up 81.1% of all annotations. The upper and middle thirds contain 84.4% of box centres. [EDA notebook](../../notebooks/1_EDA.ipynb) · [Logo presence](../../results/eda/presence.csv) · [Box size and position](../../results/eda/size-position.png)

The kit details in [`img_664446d4efc1.jpg`](../../data/v3/train/images/img_664446d4efc1_jpg.rf.5b99d9531d2e9556738ad469ac122199.jpg) look blurred at the grouped resolution, and the smallest box is 2.5 × 5.5 pixels. The busiest training frame has 67 annotations, including rows of closely spaced marks on a debate backdrop. Test averages 3.11 boxes per frame against 2.72 in training, with 83.5% small boxes against 80.1% in training. [Training examples](../../results/eda/training-examples.png) · [Split summary](../../results/eda/split_summary.csv)

Kurt Abela completed his allocation of 300 frames through manual annotation in Roboflow. He marked frames with no qualifying logos as null. He also attended and actively participated in the mandatory in-class annotation session.

## Detector implementation

Kurt Abela trained an initial four-epoch Faster R-CNN baseline before the dataset was reannotated. Jake Desira subsequently trained the revised model on the grouped v3 dataset using CUDA hardware. Kurt evaluated the validation-selected v3 checkpoint on the held-out test set and analysed its results. [Earlier training record](https://github.com/Lukecamill/Automated-Logo-Detection-in-Television-News-Broadcasts/blob/d6a7509f66ae75252303fed4f9f11f2abcf428ad/archive/pre-reannotation/README.md#faster-r-cnn-baseline) · [Checkpoint manifest](../../weights/faster_rcnn/manifest.json)

Faster R-CNN proposes regions, classifies them and refines their boxes. Its ResNet-50 FPN supplies features at several scales. The baseline uses TorchVision COCO_V1 weights, three trainable backbone stages and a new Logo/background head. The loader converts grouped 512 × 512 RGB images to tensors in [0, 1], maps shared Logo ID 0 to model foreground label 1 and passes empty targets for empty labels. TorchVision normalises the images internally at a 512-pixel resize limit. Training uses no augmentation. [Detector settings](../../configs/detectors.json) · [Training and evaluation code](../../pipeline/faster_rcnn.py)

The baseline uses seed 42, shuffled batches of two and constant-rate SGD with a learning rate of 0.001, momentum 0.9 and weight decay 0.0005. The 30-epoch limit and patience of seven yielded 13 completed epochs. Epoch 6 had the highest **validation AP50–95 (14.00%)** across the 300 validation frames and scored **28.48% validation AP50**. Training loss fell from 0.1570 at epoch 6 to 0.0968 at epoch 13, while validation AP50–95 stayed below the peak and ended at 12.67%. The later epochs fit the training objective better without improving the selection metric. Estimating the effect of augmentation on recall would require a comparable augmented Faster R-CNN run. [Published training history](../../results/faster_rcnn/training/baseline_20261222T213629671419Z/history.csv) · [CUDA environment](../../configs/requirements-faster-rcnn-cuda.txt)

## Test results and analytics

The CPU evaluation used the verified epoch 6 checkpoint, all 150 held-out v3 frames, PyTorch 2.15.0, TorchVision 0.29.2 and pycocotools 2.0.11. COCO AP uses up to 100 detections per frame. At the fixed operating point, detections scoring at least 0.25 are matched in descending confidence order. Each annotation can be matched once at an IoU of 0.50 or higher. [Evaluation protocol](../pipeline.md#evaluation) · [Metrics](../../results/faster_rcnn/evaluation/comparison_metrics.csv) · [Predictions](../../results/faster_rcnn/evaluation/predictions.json) · [Frame counts](../../results/faster_rcnn/evaluation/frame_analytics.csv) · [Detected boxes](../../results/faster_rcnn/evaluation/detections.csv)

| Test AP50 | Test AP50–95 | Precision | Recall | F1 | TP | FP | FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 27.81% | 14.54% | 22.88% | 46.68% | 30.70% | 218 | 735 | 249 |

The detector missed 249 of 467 annotated logos. Of 953 detections, 218 matched a logo and 735 counted as false positives, including duplicate boxes and boxes with too little overlap.

| Logo area as a share of the frame | Annotated | Matched | Missed | Recall |
| --- | ---: | ---: | ---: | ---: |
| Small, below 1% | 390 | 179 | 211 | 45.90% |
| Medium, 1% to below 5% | 70 | 35 | 35 | 50.00% |
| Large, at least 5% | 7 | 4 | 3 | 57.14% |

Small logos account for most misses and most annotations. Their recall was 4.10 points below medium logos. The large group contains only seven examples.

Of 249 misses, 133 had an exported candidate with IoU of at least 0.50 that scored below 0.25. Another 52 had best IoU from 0.10 to below 0.50, and only 16 of these had a candidate in that range scoring at least 0.25. For 64 misses, no exported box reached IoU 0.10. This diagnostic can count a candidate for multiple targets and sees only boxes retained after the score floor, suppression and cap. [Diagnostic calculation](../../notebooks/2_FasterRCNN_KurtAbela.ipynb#what-the-test-results-show)

### Example frames

Box positions use the upper-left corner of the grouped image.

**Match.** [`img_55a9f5fcc1d2.jpg`](../../data/v3/test/images/img_55a9f5fcc1d2_jpg.rf.486d939e9d35724177f7a4c48dfef2f9.jpg) shows one studio logo. Its annotation starts at (256, 89.75) and measures 151 × 164.5 pixels. The single detection starts at (260.7, 91.7) and measures 141.8 × 166.8 pixels (confidence 0.935, IoU 0.907).

**Miss.** [`img_067a19e1d2f1.jpg`](../../data/v3/test/images/img_067a19e1d2f1_jpg.rf.770414cfc04ba30ed19225b91f96b3e3.jpg) contains one blurred backpack logo at (4.25, 239.75), measuring 16.5 × 22.5 pixels. The best-overlapping candidate at (2.7, 238.8) measures 19.2 × 22.1 pixels. Despite an IoU of 0.782, its confidence of 0.046 fell below the 0.25 threshold.

![Faster R-CNN detected the studio logo (left) but missed the backpack logo (centre). The enlarged view (right) shows how closely the rejected box follows the annotation.](../../results/faster_rcnn/evaluation/test_examples.png)

Two football frames each had 21 annotations, mostly on closely spaced boards. The detector matched 5 in [`img_47219298ed8b.jpg`](../../data/v3/test/images/img_47219298ed8b_jpg.rf.15876a5c7d7bed745404ed8b6aca5d55.jpg) and 20 in [`img_ca56625d263a.jpg`](../../data/v3/test/images/img_ca56625d263a_jpg.rf.594ff0a6cfd2959f4bcbf5ab5cfae92c.jpg). The second also has an unmatched box on a digitally overlaid corner graphic. Box count alone tells us little about the difficulty of either frame.

**Shared test comparison.** On the 150 held-out v3 frames, the validation-selected Faster R-CNN checkpoint ranked fourth in test AP50–95 (14.54%). RF-DETR Small led at 27.59%, followed by YOLO26n (19.00%) and RetinaNet (14.64%). SSD300 scored 11.34%. At the shared operating point (confidence ≥ 0.25, IoU ≥ 0.50), Faster R-CNN had the second-highest recall (46.68%, behind RF-DETR Small at 59.10%). It produced the most false positives (735) and had the lowest precision (22.88%) and F1 (30.70%). [Shared comparison notebook](../../notebooks/3_results_comparison.ipynb) · [Full results table](../../results/comparison/comparison.csv)

## References and figures

- The detector follows Ren et al.'s Faster R-CNN and uses feature pyramids from Lin et al. [Faster R-CNN](https://arxiv.org/abs/1506.01497) · [Feature Pyramid Networks](https://arxiv.org/abs/1612.03144) · [TorchVision model](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html)
- Kurt's journal records sampled bounding-box checks and AI assistance with the code and write-up. [AI journal](../ai-journal.md#kurt-abela--exploratory-data-analysis-and-faster-r-cnn)
