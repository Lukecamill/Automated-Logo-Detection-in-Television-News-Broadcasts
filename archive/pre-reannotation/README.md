# Pre-reannotation baselines

The ARI3129 team is manually re-annotating all 1,500 source frames because the existing labels did not meet its quality standard. This record summarises the baseline experiments on earlier annotations. See the [active dataset record](../../data/README.md) for what the team needs to freeze before work resumes.

## Dataset exports and grouped partitions

| Original location | Contents |
| --- | --- |
| [Direct Roboflow v4 export](../../notebooks/LogoSpotter-G9-4/) | Partial export used for Luke's trial. |
| [Direct Roboflow v5 export](../../notebooks/LogoSpotter-G9-5/) | Historical export, with Roboflow's original partition assignments. The [public v5 source](https://universe.roboflow.com/acv-workspace/logospotter-g9/dataset/5) used workspace `acv-workspace` and project `logospotter-g9`. |
| [Grouped v5 split preparation](../../notebooks/yolo11_results/final_20261208T120521214700Z/) | Earlier split-preparation outputs, including its grouped dataset and manifest. |
| [Grouped v5 dataset](../../notebooks/yolo11_results/final_20261208T120646574728Z/shared_dataset/) and [run manifest](../../notebooks/yolo11_results/final_20261208T120646574728Z/shared_split_manifest.csv) | Partitions used for the v5 baselines. All frames from a source video stayed together. |

Grouped v5 had 1,499 frames, with 1,049 training, 300 validation and 150 test frames. It contained 6,339 annotated logos and 180 background-labelled frames. The original source inventory listed 1,500 frames. Roboflow reportedly raised a duplication error for `img_f8ba3fe87085.jpg` during upload, so it was omitted. The matching duplicate was never verified. Roboflow applied EXIF auto-orientation and a 512 × 512 stretch, with no augmentation at export.

The direct and grouped v5 copies contain the same images and labels. They have the same counts but different assignments for 686 frames, with only 14 frames shared between their test splits. The grouped split had zero source-video overlap. In the historical run manifest, `original_filename` joins to `frame` in the [original metadata CSV](https://drive.google.com/file/d/1VzMAwa0aln1q4VBMW-stfWclsk41-Vyd/view). All 1,499 rows matched in the saved EDA. The other manifest columns are `filename`, `split` and `video_source`.

## EDA baseline

Kurt's saved analysis covers 1,049 training, 300 validation and 150 test frames, with 6,339 annotated logos and 180 background-labelled frames. The figures and tables remain in the [EDA notebook](../../notebooks/1_EDA.ipynb). The [pre-pause notebook at commit `6afb29c`](https://github.com/Lukecamill/Automated-Logo-Detection-in-Television-News-Broadcasts/blob/6afb29ceee30eb5bb51334199b440945da7a0cfa/notebooks/1_EDA_KurtAbela.ipynb) is a fixed historical reference.

| Box size by frame area | v5 boxes |
| --- | ---: |
| Small, below 1% | 5,046 (79.60%) |
| Medium, 1% to below 5% | 1,146 (18.08%) |
| Large, at least 5% | 147 (2.32%) |

Logo centres concentrated near the upper middle of the frame. The histogram peaked at one annotated logo in 395 frames and reached 64 in its most crowded example. Background-labelled shares ranged from 11.33% to 12.67% across the splits. The v5 test set averaged 4.79 logos per frame versus 4.03 in training. TVMNews and BBC accounted for 33.3% and 24.0% of v5 test frames respectively.

Repeat the same EDA on the revised manifest and compare annotation density, background share, box sizes, positions and broadcaster mix. When comparing detector performance across dataset versions, record the manifest, frame count, evaluator and thresholds with each score. Keep validation scores used to choose checkpoints separate from held-out test scores. If comparing AP across versions, score candidates with the same COCO evaluator and report those scores separately from the original Ultralytics AP. [Evaluation protocol](../../results/README.md#shared-detector-evaluation-protocol)

## YOLO11n baseline

Luke ran a [three-epoch v4 trial](../../notebooks/yolo11_results/trial_20261207T140706487238Z/) to check training, validation and prediction export, then completed the [30-epoch grouped v5 run](../../notebooks/yolo11_results/final_20261208T120646574728Z/). In the v5 run folder, [`train/`](../../notebooks/yolo11_results/final_20261208T120646574728Z/train/) is an earlier attempt with three logged epochs. [`train-2/`](../../notebooks/yolo11_results/final_20261208T120646574728Z/train-2/) is the completed run. The [training configuration](../../notebooks/yolo11_results/final_20261208T120646574728Z/train-2/args.yaml) records patience of 10 epochs and mild colour, translation and scale augmentation. Training completed all 30 epochs and the final test used the validation-selected `train-2/weights/best.pt` from Luke's machine.

The v4 trial's saved comparison CSV differs from the figures in Luke's notebook reflection. Both records are preserved. [Original trial comparison metrics](../../notebooks/yolo11_results/trial_20261207T140706487238Z/comparison_metrics.csv)

On the 150 grouped v5 **test frames**, the selected model scored **22.92% Ultralytics AP50**, **8.31% AP50–95** and **33.93% F1**. F1 uses confidence 0.25 and matching IoU 0.50. [Original final metrics](../../notebooks/yolo11_results/final_20261208T120646574728Z/comparison_metrics.csv) · [Archive copy](comparison_metrics.csv)

## Faster R-CNN baseline

Kurt trained a COCO-pretrained ResNet-50 FPN Faster R-CNN at 512 × 512, batch size 2, without added augmentation. Training stopped manually after four epochs. TorchMetrics with the pycocotools backend scored grouped v5 **validation** AP with a 100-detection cap. Validation AP50–95 selected epoch 3. No v5 test result was produced. [Four-epoch history](experiments/faster_rcnn_20261209T155715Z/history.csv)

| Epoch | Validation AP50 | Validation AP50–95 | Local checkpoint |
| --- | ---: | ---: | --- |
| 3 | 27.77% | 10.43% | `runs/faster_rcnn_20261209T155715Z/best.pt` |
| 4 | 27.14% | 9.66% | `runs/faster_rcnn_20261209T155715Z/last.pt` |

The original run directory and checkpoints remain local. The [Faster R-CNN notebook](../../notebooks/2_FasterRCNN_KurtAbela.ipynb) preserves the saved smoke tests and pilot outputs. The two-frame training-split smoke tests checked a training update, inference and CSV export on CPU and MPS. Their prediction counts are pipeline examples. The smoke CSVs remain local in `runs/faster_rcnn_smoke/`.

A saved MPS pilot took 16.0 seconds for 10 training batches. The 14-minute estimate per training epoch, or about 42 minutes for three epochs, came from that short pilot and excludes validation. A later warmed Apple M3 benchmark measured about 0.811 training batches per second. It found about 9 ms of loading and 4 ms of transfers per batch, versus about 1.17 s for the update. The validation transfer change preserved prediction tensors and metrics. Repeated 32-frame passes were about 2% faster. A paired 300-frame pass took 156 seconds before and 96 seconds after, while a separate original pass took 105 seconds. Full-pass timings varied substantially. These timings describe pipeline performance, and any whole-run projections are estimates.

The saved trial, smoke tests and pilots document pipeline checks and timing. Both models used validation for checkpoint selection. No systematic hyperparameter sweep was documented.

## Historical paths

The direct exports and YOLO run directories remain at their original paths under `notebooks/`. Their YAML files, CSVs, plots and other records retain their original contents. Absolute paths in the run records can still point to Luke's machine. Reproducing Luke's test requires obtaining his original checkpoint from him. The [results README](../../results/README.md#rescoring-lukes-baseline) identifies the saved prediction exports for rescoring without weights.
