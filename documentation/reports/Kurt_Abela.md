# Kurt Abela · Faster R-CNN

Author draft for the [technical report](../latex/technical-report.pdf) · [Build guide](../pipeline.md#technical-report) · [Detector notebook](../../notebooks/2_FasterRCNN_KurtAbela.ipynb) · [AI journal](../ai-journal.md)

## Shared contribution

Kurt refreshed the v3 EDA and checked sampled box positions against the images. Of 1,499 frames, 1,034 contain at least one of the 4,107 annotations and 465 have empty label files. Small boxes make up 81.1% of all annotations. The upper and middle thirds contain 84.4% of box centres. [EDA notebook](../../notebooks/1_EDA.ipynb) · [Logo presence](../../results/eda/presence.csv) · [Box size and position](../../results/eda/size-position.png)

The kit details in `img_664446d4efc1_jpg.rf.5b99d9531d2e9556738ad469ac122199.jpg` look blurred at the grouped resolution, and the smallest box is 2.5 × 5.5 pixels. The busiest training frame has 67 annotations, including rows of closely spaced marks on a debate backdrop. Test averages 3.11 boxes per frame against 2.72 in training, with 83.5% small boxes against 80.1% in training. [Training examples](../../results/eda/training-examples.png) · [Split summary](../../results/eda/split_summary.csv)

<!--
Kurt to confirm before submission and summarise here in his own words. Record completion of the 300-frame allocation, the manual Roboflow annotation and review performed (including intentional null markings), any unresolved frames and participation in the mandatory in-class session. The journal's sampled box-alignment checks document a geometry check. Empty files establish that the export contains zero boxes for those frames and cannot establish who reviewed them or whether they were marked intentionally.
-->

## Detector implementation

Kurt developed the Faster R-CNN workflow and ran a four-epoch baseline on earlier v5 annotations. For the frozen v3 release, Jake Desira ran the CUDA training and published `baseline_20261222T213629671419Z.pt`. Kurt's v3 contribution covers the detector workflow, held-out evaluation and analysis. [Earlier training record](https://github.com/Lukecamill/Automated-Logo-Detection-in-Television-News-Broadcasts/blob/d6a7509f66ae75252303fed4f9f11f2abcf428ad/archive/pre-reannotation/README.md#faster-r-cnn-baseline) · [Checkpoint manifest](../../weights/faster_rcnn/manifest.json)

Faster R-CNN proposes regions, classifies them and refines their boxes. Its ResNet-50 FPN supplies features at several scales. The baseline uses TorchVision COCO_V1 weights, three trainable backbone stages and a new Logo/background head. The loader converts grouped 512 × 512 RGB images to tensors in [0, 1], maps shared Logo ID 0 to model foreground label 1 and passes empty targets for empty labels. TorchVision normalises the images internally at a 512-pixel resize limit. Training uses no augmentation. [Detector settings](../../configs/detectors.json) · [Training and evaluation code](../../pipeline/faster_rcnn.py)

The baseline uses seed 42, shuffled batches of two and constant-rate SGD with a learning rate of 0.001, momentum 0.9 and weight decay 0.0005. The 30-epoch limit and patience of seven yielded 13 completed epochs. Epoch 6 had the highest **validation AP50–95 (14.00%)** across the 300 validation frames and scored **28.48% validation AP50**. Training loss fell from 0.1570 at epoch 6 to 0.0968 at epoch 13, while validation AP50–95 stayed below the peak and ended at 12.67%. The later epochs fit the training objective better without improving the selection metric. Estimating the effect of augmentation on recall would require a comparable augmented Faster R-CNN run. [Published training history](../../results/faster_rcnn/training/baseline_20261222T213629671419Z/history.csv) · [CUDA environment](../../configs/requirements-faster-rcnn-cuda.txt)

<!--
Kurt to confirm with the lecturer whether his archived v5 training and work on the v3 detector satisfy the individual training requirement, given that Jake executed the published v3 run.
-->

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

**Match.** [`img_55a9f5fcc1d2_jpg.rf.486d939e9d35724177f7a4c48dfef2f9.jpg`](../../data/v3/test/images/img_55a9f5fcc1d2_jpg.rf.486d939e9d35724177f7a4c48dfef2f9.jpg) has one annotated logo and one detection. The studio logo's annotation starts at (256.0, 89.75) and measures 151.0 × 164.5 pixels. The detection starts at (260.7, 91.7), measures 141.8 × 166.8 pixels and has confidence 0.935 and IoU 0.907.

**Miss.** [`img_067a19e1d2f1_jpg.rf.770414cfc04ba30ed19225b91f96b3e3.jpg`](../../data/v3/test/images/img_067a19e1d2f1_jpg.rf.770414cfc04ba30ed19225b91f96b3e3.jpg) has one annotated logo and zero detections at confidence 0.25. The annotation starts at (4.25, 239.75) and measures 16.5 × 22.5 pixels. The best-overlapping candidate starts at (2.7, 238.8) and measures 19.2 × 22.1 pixels. It covers the small, blurred backpack mark at IoU 0.782 but scores just 0.046.

![Held-out Faster R-CNN examples with annotation and prediction boxes. The right crop shows the missed mark.](../../results/faster_rcnn/evaluation/test_examples.png)

Two football frames each had 21 annotations, mostly on closely spaced boards. The detector matched 5 in `img_47219298ed8b_jpg.rf.15876a5c7d7bed745404ed8b6aca5d55.jpg` and 20 in `img_ca56625d263a_jpg.rf.594ff0a6cfd2959f4bcbf5ab5cfae92c.jpg`. The second also has an unmatched box on a digitally overlaid corner graphic. Box count alone tells us little about the difficulty of either frame.

**Provisional comparison.** On the same held-out split and shared evaluator, Faster R-CNN matched 46 more logos than YOLO26n on CPU and 63 more than SSD300 on CUDA. It also produced 518 and 465 more false positives respectively. Faster R-CNN had the highest recall of the three and the lowest precision and F1. YOLO26n reached 19.00% AP50–95 and 40.19% F1, and SSD300 reached 11.34% AP50–95 and 34.75% F1. These runs differ in architecture, training and some inference environments. RetinaNet and RF-DETR shared exports are pending. [YOLO26n metrics](../../results/yolo26/evaluation/comparison_metrics.csv) · [SSD300 metrics](../../results/ssd/evaluation/comparison_metrics.csv)

## References and figures

- The detector follows Ren et al.'s Faster R-CNN and uses feature pyramids from Lin et al. [Faster R-CNN](https://arxiv.org/abs/1506.01497) · [Feature Pyramid Networks](https://arxiv.org/abs/1612.03144) · [TorchVision model](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html)
- Kurt's journal records sampled bounding-box checks and AI assistance with the code and write-up. [AI journal](../ai-journal.md#kurt-abela--eda--faster-r-cnn)
