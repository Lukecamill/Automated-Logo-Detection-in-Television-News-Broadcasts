# Automated Logo Detection in Television News Broadcasts

**ARI3129 · Group 9 · Technical report draft**

Luke Camilleri, Kurt Abela, Nathan Vella, Tristin Bezzina and Jake Desira

## 1. Introduction

A television frame can show the same logo twice for different reasons. A mark printed on a reporter's microphone is part of the filmed scene. A channel watermark was added during production. This project asks a detector to locate the first occurrence and ignore the second. It treats all qualifying logos as one category, regardless of brand.

We study how well five detector families localise physical logos in local and international news footage. Two questions guide the comparison. How reliably do the detectors find small, repeated or partially hidden marks? How often do they produce false alarms in frames with no annotated logo? We use shared partitions and report both ranked detection quality and performance at a fixed confidence threshold.

## 2. Background on the Techniques Used

A detector estimates a bounding box and confidence for each candidate object. Our planned comparison includes Faster R-CNN, whose proposal network shares features with a second-stage detector [3], and two dense detectors. RetinaNet uses focal loss to reduce the influence of easy examples [4]. SSD predicts offsets from default boxes at multiple feature scales [5]. The other two choices are the compact YOLO26n model [6] and RF-DETR, a transformer-based detector [7].

The size of a logo matters even when the frame is sharp. A mark 20 pixels wide in a 512-pixel export occupies about 12.5 pixels after a resize to 320 pixels. This makes input resolution and feature scale important when interpreting a missed detection. Architecture, training budget and preprocessing should be considered together.

## 3. Exploratory Data Analysis (EDA) and Annotation

### 3.1 Source and annotation scope · Luke Camilleri

The allocation contains 1,500 frames from the News Graphics Dataset [1]. Each member is responsible for 300 frames. The annotation protocol requires manual boxes in Roboflow. It includes recognisable logos on physical objects and in the background. Each repeated instance gets its own tight box around the visible part. Partly occluded marks must remain recognisable with approximately 10% or more visible. Plain text, uncertain shapes, digital watermarks, tickers and lower thirds are excluded. Frames without qualifying logos must be explicitly marked null [2].

The [source metadata](../data/ngd_group9/frame_metadata.csv) lists two files at 00:26:30.322 in separate C-Span recordings. The files `img_f8ba3fe87085.jpg` and `img_acac059bbed1.jpg` are byte-identical. Both remain in the source inventory. The [published version](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/dataset/3) includes the latter once, leaving 1,499 distinct exported frames. Each exported image is 512 × 512 pixels after stretching. Exported class 0 is called `LogoSpotter` in v3 and maps to `Logo` in the local training configuration.

### 3.2 Grouped partitions · Luke Camilleri and Kurt Abela

Neighbouring frames from a recording can share objects, camera positions and background graphics. Assigning an entire source video to one partition reduces the risk that a detector is evaluated on near-repeats of training scenes. The [grouped manifest](../data/splits/v3.csv) assigns 182 videos to three disjoint sets. It replaces the website's default split for all experiments. Augmentation, where used, is restricted to training.

**Table 1. Composition of the grouped v3 export.** Empty frames have no labelled boxes. Local and foreign counts come from the supplied metadata.

| Partition | Videos | Frames | Local | Foreign | Empty | Logos | Logos per frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 126 | 1,049 | 466 | 583 | 338 | 2,849 | 2.72 |
| Validation | 36 | 300 | 126 | 174 | 83 | 791 | 2.64 |
| Test | 20 | 150 | 76 | 74 | 44 | 467 | 3.11 |
| Total | 182 | 1,499 | 668 | 831 | 465 | 4,107 | 2.74 |

### 3.3 Presence, location and imbalance · Kurt Abela

Across the export, 1,034 frames (69.0%) contain at least one logo and 465 (31.0%) have empty labels. The busiest training frame, `img_5a71c536c463.jpg`, contains 67 boxes. A single crowded scene can therefore contribute more errors than several lightly populated scenes combined.

Using the [EDA notebook's](../notebooks/1_EDA.ipynb) area bins, 3,329 boxes (81.1%) cover less than 1% of their frame, 676 (16.5%) cover 1% to under 5%, and 102 (2.5%) cover at least 5%. Of all box centres, 2,683 (65.3%) fall in the upper half. Small marks account for 390 of the 467 test boxes. A breakdown by size would help establish whether small logos account for a disproportionate share of missed detections.

Eleven broadcasters contribute frames. TVMNews and BBC together supply 86 of the 150 test frames (57.3%). NetNews supplies 250 frames overall but none in test. C-Span and France24 are also absent from test. Consequently, the pooled scores give limited evidence about performance on those broadcasters.

## 4. Implementation of the Object Detectors

| Author | Detector | Section source |
| --- | --- | --- |
| Luke Camilleri | [YOLO26n](../notebooks/2_YOLO26_LukeCamilleri.ipynb) | [Author draft](../reports/Luke_Camilleri.md) |
| Kurt Abela | [Faster R-CNN](../notebooks/2_FasterRCNN_KurtAbela.ipynb) | [Author draft](../reports/Kurt_Abela.md) |
| Nathan Vella | [RetinaNet](../notebooks/2_RetinaNet_NathanVella.ipynb) | [Author draft](../reports/Nathan_Vella.md) |
| Tristin Bezzina | [RF-DETR](../notebooks/2_RFDETR_TristinBezzina.ipynb) | [Author draft](../reports/Tristin_Bezzina.md) |
| Jake Desira | [SSD](../notebooks/2_SSD_JakeDesira.ipynb) | [Author draft](../reports/Jake_Desira.md) |

## 5. Evaluation and Comparison of the Object Detectors

### 5.1 Common protocol · Nathan Vella

The comparison uses the validation-selected checkpoint of each detector. Candidates are expressed in the 512 × 512 image coordinates. At most 300 boxes per frame are retained from confidence 0.001. The configured suppression IoU is 0.70 where supported. The common COCO evaluator [8] limits AP to 100 detections per frame and reports AP at IoU 0.50 and mean AP from 0.50 to 0.95 in increments of 0.05. These AP settings are distinct from the area bins in Section 3.

For fixed-threshold results, detections at confidence 0.25 or higher are matched in descending confidence order to the highest-overlap unused ground-truth box at IoU 0.50 or higher. Each target can be matched once. We sum true positives (TP), false positives (FP) and false negatives (FN) over all frames before computing precision TP/(TP+FP), recall TP/(TP+FN) and F1 = 2TP/(2TP+FP+FN). Background frames are retained, so their false alarms count.

### 5.2 Initial reproducibility check · Jake Desira

The YOLO26n checkpoint selected by validation was `tuned_regularisation.pt`. The [validation log](../results/yolo26/validation_benchmarks.csv) puts three augmented runs close together. A single run per configuration cannot establish a reliable advantage for one augmentation or learning rate.

**Table 2. Reruns of one saved model on the same 150 frames.** Percentages use the shared evaluator. The rows measure device sensitivity. They do not represent two training runs.

| Device | AP50 | AP50–95 | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CPU](../results/yolo26/shared_cpu.csv) | 34.38 | 19.00 | 44.22 | 36.83 | 40.19 | 172 | 217 | 295 |
| [RTX 3090](../results/yolo26/shared_gpu.csv) | 34.37 | 19.00 | 44.36 | 37.04 | 40.37 | 173 | 217 | 294 |

On `img_25570614b244.jpg`, a detection received confidence 0.24989 on CPU and 0.25022 on GPU. The fixed threshold admitted only the latter. This single difference changed the true-positive count by one. The [original Ultralytics results](../results/yolo26/comparison_metrics.csv) used a separate AP implementation. The comparison must use a consistent evaluator and disclose the device. All four YOLO configurations already have test scores, so any later tuning informed by those scores would compromise an independent test.

### 5.3 Five-model comparison · Tristin Bezzina

[Comparison section](../reports/Tristin_Bezzina.md)

## 6. Concluding Remarks

The grouped export is dominated by small boxes and contains a substantial number of background frames. Both missed instances and false alarms therefore matter when estimating logo visibility. The first repeated evaluation shows that a borderline confidence score can change a fixed-threshold count. A detector recommendation awaits the remaining four results.

## 7. References and List of Resources Used

1. A. F. Lucas and D. Seychell, “A Hybrid Deterministic Framework for Named Entity Extraction in Broadcast News Video,” IEEE Conference on Artificial Intelligence, 2026, pp. 1134–1139. [News Graphics Dataset](https://universe.roboflow.com/ict3909-fyp/news-graphic-dataset).
2. [ARI3129 group project specifications](ARI3129-project-brief.pdf), 2026–27, pp. 3–6. Group 9, [LogoSpotter-G9 v3](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/dataset/3), ACV Workspace, 20 December 2026.
3. S. Ren et al., [Faster R-CNN](https://arxiv.org/abs/1506.01497), 2015.
4. T.-Y. Lin et al., [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002), 2017.
5. W. Liu et al., [Single Shot MultiBox Detector](https://arxiv.org/abs/1512.02325), 2016.
6. Ultralytics, [YOLO26 model documentation](https://docs.ultralytics.com/models/yolo26/).
7. I. Robinson et al., [RF-DETR](https://arxiv.org/abs/2511.09554), 2025.
8. COCO API, [Python evaluation implementation](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py). Shared runs used pycocotools 2.0.11.
