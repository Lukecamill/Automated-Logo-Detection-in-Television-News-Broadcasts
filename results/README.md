# Experiment results

Store small metrics files and plots under a folder for each detector. Include the dataset version and evaluation settings. Agree metric definitions, IoU thresholds and confidence selection with Person 3 before comparison. Keep checkpoints outside Git and document their retrieval location.

The team is revising the labels. The project URL, dataset version, manifest and split counts for the next comparison are pending. Faster R-CNN training and validation await the frozen split. Its final test export and analytics still need implementation, as do the common scoring and comparison workflow. [Pre-reannotation archive](../archive/pre-reannotation/README.md)

## Luke's final YOLO11 baseline

The [completed run](../notebooks/yolo11_results/final_20261208T120646574728Z/) contains the final outputs. Use [comparison_metrics.csv](../notebooks/yolo11_results/final_20261208T120646574728Z/comparison_metrics.csv) as the authoritative result for the 150-frame source-video-grouped v5 test set. It reports 22.92% Ultralytics AP50, 8.31% AP50–95 and 33.93% F1. The F1 score uses a confidence threshold of 0.25 and a matching IoU threshold of 0.50.

- [`train-2/`](../notebooks/yolo11_results/final_20261208T120646574728Z/train-2/) contains the completed 30-epoch run. Its `best.pt` was used for the final test evaluation.
- [`train/`](../notebooks/yolo11_results/final_20261208T120646574728Z/train/) contains the earlier attempt with three logged epochs.
- [`final_20261208T120521214700Z/`](../notebooks/yolo11_results/final_20261208T120521214700Z/) contains the split-preparation outputs.

To reproduce the final evaluation, ask Luke for the original `train-2/weights/best.pt` checkpoint and point your local evaluation configuration to it. The checkpoint path in the CSV is specific to Luke's machine. Use the [archive record](../archive/pre-reannotation/README.md#dataset-exports-and-grouped-partitions) to locate the historical grouped test set.

## Shared detector evaluation protocol

### Test frames and prediction export

Evaluate all five validation-selected detectors on the same revised held-out frames. Load the frozen `MANIFEST_PATH` from the dataset record, select `split=test`, and use the exported `filename` as the frame key. Verify the count against the frozen `EXPECTED_SPLIT_COUNTS["test"]` and record it with the results. The revised manifest and count are pending. [Dataset record](../data/README.md#revised-dataset)

Export scored boxes in pixel `xyxy` format on the dataset images at their exported dimensions. The archived v5 images were 512 × 512. Retain scores down to 0.001, apply final-box NMS at IoU 0.70, and retain up to 300 detections per frame. Use `class_id=0` for `Logo` in the shared CSV. Faster R-CNN uses label `1` internally.

### Shared AP comparison

Person 3 runs the same `pycocotools` evaluator for every detector and records its version. The version verified in the local Faster R-CNN environment is documented separately. [Evaluator environment](../configs/README.md#faster-r-cnn) Report AP50 and AP50–95 with the standard COCO evaluation limit of 100 detections per image. Keep the low-score export limit at 300.

When converting CSV predictions to COCO JSON, map `[x1, y1, x2, y2]` to `[x1, y1, x2 - x1, y2 - y1]`. Use a consistent image ID mapping from the manifest for both predictions and ground truth, and use `category_id=1` for `Logo`.

### Fixed-threshold comparison

Use confidence ≥ 0.25, matching IoU ≥ 0.50, and up to 300 detections per frame. Within each frame, process predictions in descending confidence order. Match each prediction to the highest-IoU unused ground-truth box if it meets the IoU threshold. Matches are true positives, unmatched predictions are false positives, and unmatched ground-truth boxes are false negatives.

Sum TP, FP and FN across frames before calculating micro-averaged precision, recall and F1. Include every frame in the frozen test split in the per-frame output, including frames with zero predictions.

### Files for Person 3

| File | Contents |
| --- | --- |
| Low-score prediction export | Scored final boxes for shared AP, with scores down to 0.001 and up to 300 boxes per frame. |
| `detections.csv` | Detections used for the fixed-threshold comparison. |
| `frame_analytics.csv` | One row per test frame with prediction and ground-truth counts, TP, FP and FN. |
| `comparison_metrics.csv` | Aggregate metrics and their evaluation settings, including the evaluator version. |

The local Faster R-CNN smoke CSVs in `runs/faster_rcnn_smoke/` are two-frame training-split examples. The [four-epoch history](../archive/pre-reannotation/experiments/faster_rcnn_20261209T155715Z/history.csv) contains validation metrics.

### Rescoring Luke's baseline

Keep Luke's published AP as the original Ultralytics result. Label any future scores from the common evaluator separately as shared COCO AP.

For shared AP, Person 3 can rescore Luke's saved candidate boxes without the checkpoint. The COCO-style JSON contains `file_name`, `bbox` in `[x, y, width, height]` format, `category_id` and `score`. Use `file_name` to map the candidates to the same manifest-based image IDs used for ground truth. The JSON contains 744 predictions at score ≥ 0.25. [Luke's AP candidate export](../notebooks/yolo11_results/final_20261208T120646574728Z/test_map/predictions.json)

To reproduce Luke's fixed-threshold metrics, use his dedicated export, which contains 731 detections. Use each file for its own evaluation. [Luke's fixed-threshold detections](../notebooks/yolo11_results/final_20261208T120646574728Z/detections.csv)
