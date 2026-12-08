# Experiment results

Store small metrics files and plots under a folder for each detector. Include the dataset version and evaluation settings. Agree metric definitions, IoU thresholds and confidence selection with Person 3 before comparison. Keep checkpoints outside Git and document their retrieval location.

## Luke's final YOLO11 run

The [completed run](../notebooks/yolo11_results/final_20261208T120646574728Z/) contains the final outputs. Use [comparison_metrics.csv](../notebooks/yolo11_results/final_20261208T120646574728Z/comparison_metrics.csv) as the authoritative result for the 150-frame source-video-grouped v5 test set. It reports 22.92% mAP@50, 8.31% mAP@50–95 and 33.93% F1. The F1 score uses a confidence threshold of 0.25 and a matching IoU threshold of 0.50.

- [`train-2/`](../notebooks/yolo11_results/final_20261208T120646574728Z/train-2/) contains the completed 30-epoch run. Its `best.pt` was used for the final test evaluation.
- [`train/`](../notebooks/yolo11_results/final_20261208T120646574728Z/train/) contains the earlier attempt with three logged epochs.
- [`final_20261208T120521214700Z/`](../notebooks/yolo11_results/final_20261208T120521214700Z/) contains the split-preparation outputs.

To reproduce the final evaluation, ask Luke for the original `train-2/weights/best.pt` checkpoint and point your local evaluation configuration to it. The checkpoint path in the CSV is specific to Luke's machine. Use the [dataset paths and split manifest](../data/README.md) to locate the grouped test set in your checkout.
