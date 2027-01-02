# LogoSpotter-G9

**Automated Logo Detection in Television News Broadcasts · ARI3129 · Group 9**

**[Read the final technical report (PDF)](documentation/technical-report.pdf)** · [Individual contributions](documentation/reports/) · [AI usage journal (PDF)](documentation/ai-journal.pdf)

This project locates physical logos on products, signs, clothing, vehicles and other objects in news footage. It uses a single class, `Logo`. Digitally added channel marks, headlines, tickers and watermarks are excluded.

[Public annotated Roboflow dataset · v3](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/dataset/3) · [Browse images and annotations (sign-in for full gallery)](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/browse) · [Pipeline guide](documentation/pipeline.md)

The repository contains 1,500 original News Graphics Dataset (NGD) frames, their metadata and 1,499 distinct annotated images. The [grouped split](documentation/pipeline.md#data) keeps each recording in one partition and accounts for one duplicate. The original v3 export labelled class 0 `LogoSpotter`. We later renamed the class to `Logo` in Roboflow, matching the [grouped dataset](data/v3/data.yaml) used for training. A full clone includes 15 checkpoints and all five CPU test exports. No Roboflow key is needed to reproduce the comparison.

## Quick start

> **Storage before cloning.** The checked-out files total about 1.59 GB, including 1.30 GB in [weights/](weights/). The first `python -m pipeline check` adds about 840 MB by extracting checkpoints alongside their archives. Allow additional space for Git history, Python environments and training runs. You can [read the report](documentation/technical-report.pdf) and [view the results](results/comparison/) directly on GitHub without cloning.

Use Python 3.12 and Git. On Windows choose a short checkout path to accommodate the exported filenames.

```sh
git clone https://github.com/Lukecamill/Automated-Logo-Detection-in-Television-News-Broadcasts.git logospotter
cd logospotter
python -m pipeline check
python -m unittest discover -s tests -v
```

On Windows with the Python launcher, use `py -3.12` in place of `python` until the virtual environment is active. The basic checks use the standard library. Some tests also exercise optional detector dependencies when installed. The first `python -m pipeline check` restores Faster R-CNN, RetinaNet and RF-DETR checkpoints from numbered ZIP parts and verifies all 15 files. Keep the parts together in their [detector folders](weights/).

### Run the saved YOLO26n model (optional)

Create an environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Then run the following from the repository root.

```sh
python -m pip install -r configs/requirements-yolo26.txt
python -m pipeline run
```

This command verifies the selected YOLO26n weights and runs inference on all 150 held-out frames on CPU. It replaces the [current YOLO26n export](results/yolo26/evaluation/) without starting training. To preview one image or video, set `SOURCE` in [Luke's notebook](notebooks/2_YOLO26_LukeCamilleri.ipynb) and leave `FORCE_RETRAIN = False`.

### Which results to compare

All five validation winners were evaluated on the same 150 grouped test frames (467 annotated logos), using [CPU inference](configs/project.json). Training and validation may use different hardware. The [comparison table](results/comparison/comparison.csv) uses the shared evaluator. Scores below are percentages. F1 uses confidence ≥ 0.25 and matching IoU ≥ 0.50.

| Detector and CPU results | Checkpoints | Selected configuration | AP50 | AP75 | AP50–95 | F1 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [RF-DETR Small](results/rfdetr/evaluation/comparison_metrics.csv) | 3 | 640 px, colour augmentation | 45.56 | 30.11 | 27.59 | 52.92 |
| [YOLO26n](results/yolo26/evaluation/comparison_metrics.csv) | 4 | Adjusted regularisation | 34.38 | 18.80 | 19.00 | 40.19 |
| [RetinaNet](results/retinanet/evaluation/comparison_metrics.csv) | 2 | 512 px, baseline | 26.10 | 14.99 | 14.64 | 31.99 |
| [Faster R-CNN](results/faster_rcnn/evaluation/comparison_metrics.csv) | 1 | Baseline | 27.81 | 14.18 | 14.54 | 30.70 |
| [SSD300](results/ssd/evaluation/comparison_metrics.csv) | 5 | Colour jitter | 24.07 | 9.99 | 11.34 | 34.75 |

To reproduce the table without training, install the [shared dependencies](requirements.txt) with `python -m pip install -r requirements.txt` and run `python -m pipeline compare` from the repository root. This re-scores the saved CPU predictions and ranks the detectors by AP50–95. The [comparison notebook](notebooks/3_results_comparison.ipynb) uses the same AP50, AP75 and AP50–95 calculation and also regenerates the [figures and breakdowns](results/comparison/).

For YOLO26n, use [`results/yolo26/evaluation/comparison_metrics.csv`](results/yolo26/evaluation/comparison_metrics.csv) for the shared CPU comparison. [`results/yolo26/comparison_metrics.csv`](results/yolo26/comparison_metrics.csv) contains the original notebook’s native Ultralytics benchmark and separate fixed-threshold counts. The [GPU scores](documentation/pipeline.md#evaluation) are supplementary.

### Notebook environments

Use a separate virtual environment for each detector where package versions differ. For EDA and comparison alone, run `python -m pip install -r requirements.txt` and `jupyter lab` from the repository root. The [shared dependencies](requirements.txt) include pycocotools for scoring. Each detector requirements file includes these shared dependencies.

- **RetinaNet.** Install with `python -m pip install -r configs/requirements-retinanet.txt`. Leave `MODE = "review"` to inspect both runs and the selected CPU results. See the [run guide](results/retinanet/README.md) for GPU setup and training.
- **RF-DETR Small.** Install with `python -m pip install -r configs/requirements-rfdetr.txt`. The notebook reads the saved results by default. Keep `RUN_TRAINING`, `RUN_VALIDATION_ANALYSIS` and `RUN_FINAL_TEST` false for review.
- [YOLO26](configs/requirements-yolo26.txt) adds PyTorch, TorchVision, Ultralytics and faster-coco-eval. Faster R-CNN uses TorchMetrics for validation. Install the requirements for [NVIDIA CUDA 12.6](configs/requirements-faster-rcnn-cuda.txt) or [Apple MPS](configs/requirements-faster-rcnn.txt).
- [SSD300](configs/requirements-ssd.txt) uses PyTorch and TorchVision. Run `python -m pip install -r configs/requirements-ssd.txt` and open [Jake’s notebook](notebooks/2_SSD_JakeDesira.ipynb) to load all five SSD checkpoints and reproduce their validation comparison. Section 6 evaluates the registered winner on CPU. Run `python -m pipeline score ssd` to re-score the [saved test predictions](results/ssd/evaluation/) without running the notebook.
- Launch `jupyter lab` from the root and select the intended environment. Run all cells in [the EDA notebook](notebooks/1_EDA.ipynb) to regenerate [the v3 tables and figures](results/eda/).

**Before using Run All**, check the [training workflow](documentation/pipeline.md#experiments). With `FORCE_RETRAIN = False`, SSD and YOLO26 load matching weights, resume interrupted runs or start training if neither exists. Faster R-CNN defaults to reviewing the published run and test export. Its optional training workflow requires `RUN_TRAINING = True` and CUDA or Apple MPS. Each completed Faster R-CNN run automatically registers its validation winner in `weights/faster_rcnn/`. Final testing is separate. The CLI never starts training.

## Notebooks

[Shared exploratory data analysis (Kurt Abela, Person 2)](notebooks/1_EDA.ipynb) · [Results comparison](notebooks/3_results_comparison.ipynb)

| Detector | Author | Notebook |
| --- | --- | --- |
| YOLO26n | Luke Camilleri | [Open notebook](notebooks/2_YOLO26_LukeCamilleri.ipynb) |
| Faster R-CNN ResNet-50 FPN | Kurt Abela | [Open notebook](notebooks/2_FasterRCNN_KurtAbela.ipynb) |
| RetinaNet | Nathan Vella | [Open notebook](notebooks/2_RetinaNet_NathanVella.ipynb) |
| RF-DETR | Tristin Bezzina | [Open notebook](notebooks/2_RFDETR_TristinBezzina.ipynb) |
| SSD | Jake Desira | [Open notebook](notebooks/2_SSD_JakeDesira.ipynb) |

## Repository structure

| Location | Contents |
| --- | --- |
| [configs/](configs/) | Dataset identity, shared thresholds, detector settings, experiment settings and per-detector dependencies |
| [data/ngd_group9/](data/ngd_group9/) | Original group frames and `frame_metadata.csv` |
| [data/v3/](data/v3/) and [data/splits/](data/splits/) | One grouped, annotated export and the source-video manifest |
| [notebooks/](notebooks/) | EDA, five detector notebooks and comparison |
| [pipeline/](pipeline/) and [tests/](tests/) | Data validation, checkpoint registration, saved inference and evaluation |
| [weights/](weights/) | One folder and checksum manifest per detector |
| [results/](results/) | [EDA](results/eda/), one folder per detector for training summaries and evaluation exports, and [comparison](results/comparison/) |
| `runs/` | Ignored local experiments, downloads, resumable checkpoints and prediction previews |
| [documentation/reports/](documentation/reports/) and [documentation/latex/](documentation/latex/) | Individual contributions, LaTeX source and [build instructions](documentation/pipeline.md#technical-report) |
| [documentation/](documentation/) | [Project specification](documentation/ARI3129-project-brief.pdf), [technical report (PDF)](documentation/technical-report.pdf), [AI journal (PDF)](documentation/ai-journal.pdf) and [pipeline guide](documentation/pipeline.md) |

## Data attribution

The original frames come from the [News Graphics Dataset](https://universe.roboflow.com/ict3909-fyp/news-graphic-dataset) allocation. The [annotated export](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/dataset/3) is listed by ACV Workspace under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The group reorganised the partitions by source video and maps the exported class name to `Logo`. See [sources and resources](documentation/latex/sections/references.tex).
