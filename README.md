# LogoSpotter-G9

**Automated Logo Detection in Television News Broadcasts · ARI3129 · Group 9**

This project locates physical logos on products, signs, clothing, vehicles and other objects in news footage. It uses a single class, `Logo`. Digitally added channel marks, headlines, tickers and watermarks are excluded.

[Public annotated Roboflow dataset · v3](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/dataset/3) · [Browse images and annotations](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/browse) · [Pipeline guide](documentation/pipeline.md)

The repository includes 1,500 original News Graphics Dataset (NGD) frames with metadata, one grouped export of 1,499 distinct frames and checkpoints for four YOLO26n experiments, five SSD experiments, and the Faster R-CNN baseline and two RF-DETR experiments. The [duplicate record](documentation/pipeline.md#data) accounts for the difference. A fresh clone can run data checks and evaluate the saved detectors without a Roboflow key.

## Quick start

Use Python 3.12 and Git. On Windows choose a short checkout path to accommodate the exported filenames.

```sh
git clone https://github.com/Lukecamill/Automated-Logo-Detection-in-Television-News-Broadcasts.git logospotter
cd logospotter
python -m pipeline check
python -m unittest discover -s tests -v
```

On Windows with the Python launcher, use `py -3.12` in place of `python` until the virtual environment is active. The checks above use only the standard library. The first `python -m pipeline check` restores and verifies the [Faster R-CNN baseline](weights/faster_rcnn/) from four ZIP parts and the [RF-DETR baseline and high-resolution weights](weights/rfdetr/) from three parts per checkpoint. Both notebooks can also restore their own weights automatically.

### Run the saved YOLO26n model

Create an environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Then run the following from the repository root.

```sh
python -m pip install -r configs/requirements-yolo26.txt
python -m pipeline run
```

This command verifies the selected YOLO26n weights and runs inference on all 150 held-out frames on CPU. It replaces the [current YOLO26n export](results/yolo26/evaluation/) without starting training. To preview one image or video, set `SOURCE` in [Luke's notebook](notebooks/2_YOLO26_LukeCamilleri.ipynb) and leave `FORCE_RETRAIN = False`.

### Which results to compare

The group compares **CPU test predictions** from each validation winner on the same 150 frames. The [shared setting](configs/project.json) is `test_device = "cpu"`. Training and validation may use different hardware. The [YOLO26n](results/yolo26/evaluation/comparison_metrics.csv), [Faster R-CNN](results/faster_rcnn/evaluation/comparison_metrics.csv) and [SSD300](results/ssd/evaluation/comparison_metrics.csv) results are available. RetinaNet and RF-DETR have no test exports yet.

Use `results/<detector>/evaluation/comparison_metrics.csv` for the group table. The original YOLO26n benchmarks and the [supplementary GPU checks](documentation/pipeline.md#evaluation) use separate files. Running `python -m pipeline score <detector>` scores existing predictions on disk. Switching the inference device requires generating new predictions.

### Notebook environments

- [Shared tools](requirements.txt) include JupyterLab, IPython, NumPy, pandas, Matplotlib, Pillow, PyYAML and pycocotools. Install with `python -m pip install -r requirements.txt` for EDA only.
- [YOLO26](configs/requirements-yolo26.txt) adds PyTorch, TorchVision, Ultralytics and faster-coco-eval. Faster R-CNN uses TorchMetrics for validation. Install the requirements for [NVIDIA CUDA 12.6](configs/requirements-faster-rcnn-cuda.txt) or [Apple MPS](configs/requirements-faster-rcnn.txt).
- [SSD300](configs/requirements-ssd.txt) uses PyTorch and TorchVision. Run `python -m pip install -r configs/requirements-ssd.txt` and open [Jake’s notebook](notebooks/2_SSD_JakeDesira.ipynb) to load all five SSD checkpoints and reproduce their validation comparison. Section 6 evaluates the registered winner on CPU. Run `python -m pipeline score ssd` to re-score the [saved test predictions](results/ssd/evaluation/) without running the notebook.
- Launch `jupyter lab` from the root and select the intended environment. Run all cells in [the EDA notebook](notebooks/1_EDA.ipynb) to regenerate [the v3 tables and figures](results/eda/).

**Before using Run All**, check the [training workflow](documentation/pipeline.md#experiments). With `FORCE_RETRAIN = False`, SSD and YOLO26 load matching weights, resume interrupted runs or start training if neither exists. Faster R-CNN defaults to reviewing the published run and test export. Its optional training workflow requires `RUN_TRAINING = True` and CUDA or Apple MPS. Each completed Faster R-CNN run automatically registers its validation winner in `weights/faster_rcnn/`. Final testing is separate. The CLI never starts training.

## Notebooks

[Exploratory analysis](notebooks/1_EDA.ipynb) · [Results comparison](notebooks/3_results_comparison.ipynb)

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
| [configs/](configs/) | Dataset identity, shared thresholds, detector settings, YOLO and SSD experiments and dependencies |
| [data/ngd_group9/](data/ngd_group9/) | Original group frames and `frame_metadata.csv` |
| [data/v3/](data/v3/) and [data/splits/](data/splits/) | One grouped, annotated export and the source-video manifest |
| [notebooks/](notebooks/) | EDA, five detector notebooks and comparison |
| [pipeline/](pipeline/) and [tests/](tests/) | Data validation, checkpoint registration, saved inference and evaluation |
| [weights/](weights/) | One folder and checksum manifest per detector |
| [results/](results/) | [EDA](results/eda/), one folder per detector for training summaries and evaluation exports, and [comparison](results/comparison/) |
| `runs/` | Ignored local experiments, downloads, resumable checkpoints and prediction previews |
| [documentation/reports/](documentation/reports/) and [documentation/latex/](documentation/latex/) | Individual Markdown contributions and [LaTeX build instructions](documentation/pipeline.md#technical-report) |
| [documentation/](documentation/) | [Project specification](documentation/ARI3129-project-brief.pdf), [technical report (PDF)](documentation/latex/technical-report.pdf), [AI journal](documentation/ai-journal.md) and [pipeline guide](documentation/pipeline.md) |

## Data attribution

The original frames come from the [News Graphics Dataset](https://universe.roboflow.com/ict3909-fyp/news-graphic-dataset) allocation. The [annotated export](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/dataset/3) is listed by ACV Workspace under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The group reorganised the partitions by source video and maps the exported class name to `Logo`. See [sources and resources](documentation/latex/sections/references.tex).
