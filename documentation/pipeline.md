# Reproducing LogoSpotter-G9

[Setup and environments](../README.md#quick-start) · [Project settings](../configs/project.json) · [Detector settings](../configs/detectors.json)

Run commands at the repository root with Python 3.12. Notebook paths resolve from either the root or `notebooks/`. The CLI imports ML libraries only when inference or scoring needs them.

## Data

`python -m pipeline check` reads the [source inventory](../data/ngd_group9/frame_metadata.csv), [frozen manifest](../data/splits/v3.csv), grouped image and label files, detector names and checkpoint manifests. It checks filenames and counts, duplicate handling, disjoint source videos, box geometry, the single class and the original grouped content fingerprint. No credentials, network or GPU are required.

The [Roboflow Universe record](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/dataset/3) identifies ACV Workspace's LogoSpotter-G9 v3, generated on 20 December 2026 at 4:19 pm. The corresponding local export was produced under the former project identifier `logospotterv2`. Version 3 stretches images to 512 × 512 pixels. The original v3 export used `LogoSpotter` for class ID 0. We later renamed the class to `Logo` in the Roboflow project. The [grouped YAML](../data/v3/data.yaml) already used `Logo` during training. In [project.json](../configs/project.json), `export_class` records the original export name and `class_name` is the name used by the pipeline. The numeric labels and box coordinates are unchanged. The label files use normalised centre x, centre y, width and height after the class ID. Empty files represent background frames.

| Source file | Video | Timestamp | Treatment |
| --- | --- | --- | --- |
| `img_acac059bbed1.jpg` | C-Span_1.mp4 | 00:26:30.322 | Present in v3 |
| `img_f8ba3fe87085.jpg` | C-Span_11.mp4 | 00:26:30.322 | Byte-identical source copy, absent from v3 |

The two source files remain in the 1,500-frame allocation. The audit verifies the pair by SHA-256. The 1,499-row manifest maps exported filenames to original metadata and source videos. Its grouped partitions supersede Roboflow's default partitions.

| Partition | Source videos | Images | Background frames | Boxes |
| --- | ---: | ---: | ---: | ---: |
| train | 126 | 1,049 | 338 | 2,849 |
| val | 36 | 300 | 83 | 791 |
| test | 20 | 150 | 44 | 467 |

The original search shuffled videos for 200 seeds starting at 42 and greedily minimised squared deviations from 70%, 20% and 10% frame targets. The selected seed was 59. The manifest is the source of membership for reproduction. Neither a fresh random split nor a platform download is needed. The image, label and assignment fingerprint is `1e5f00b91f2b`. Git preserves the exact bytes of the input CSVs and labels.

## Checkpoints

`python -m pipeline status` reads `weights/<detector>/manifest.json`. A manifest identifies the selected file and SHA-256 digests of the available experiments. Absent selections are reported explicitly. The CLI never trains. Notebook behaviour is described under [Experiments](#experiments).

| Detector key | Manifest | Selection |
| --- | --- | --- |
| `yolo26` | [YOLO26](../weights/yolo26/manifest.json) | Highest validation AP50–95 among four runs |
| `faster_rcnn` | [Faster R-CNN](../weights/faster_rcnn/manifest.json) | [Baseline](../results/faster_rcnn/training/baseline_20261222T213629671419Z/history.csv), selected at epoch 6 with 14.00% validation AP50–95 |
| `retinanet` | [RetinaNet](../weights/retinanet/manifest.json) | [512 px baseline](../results/retinanet/validation_selection.csv), epoch 10, 14.62% validation AP50–95 (extended run 14.51%) |
| `rfdetr` | [RF-DETR Small](../weights/rfdetr/manifest.json) | [640 px with colour augmentation](../results/rfdetr/training/colour_augmentation_20261227T125221273861Z/validation/summary.json), epoch 5, 22.91% validation AP50–95, highest of three runs |
| `ssd` | [SSD](../weights/ssd/manifest.json) | `augmentation.pt`, selected at epoch 28 with 9.59% validation AP50–95 |

A full checkout supplies 15 checkpoints. YOLO26n and SSD include four and five direct `.pt` files respectively. [Faster R-CNN](../weights/faster_rcnn/) uses four ZIP parts for its baseline. [RetinaNet](../weights/retinanet/) and [RF-DETR](../weights/rfdetr/) each use three parts per checkpoint. Keep the numbered parts together. The first `python -m pipeline check` joins each archive locally, verifies its checksum and checks the extracted checkpoint against its manifest. Later runs reuse the verified `.pt` or `.pth` file. Restore missing or corrupt parts from Git before retrying. Extraction works offline without Git LFS.

For a saved run, `from pipeline.checkpoints import checkpoint` provides a verified path. For example, `checkpoint("yolo26")` resolves the validation winner and `checkpoint("yolo26", "baseline_aug.pt")` resolves a named alternative. The framework-specific loader still needs the matching architecture. The YOLO notebook loads the selected file automatically. Its optional `CHECKPOINT` setting uses the filename stem, such as `baseline_aug`.

For a new experiment, keep resumable state and optimiser history in `runs/`. Faster R-CNN automatically registers each completed validation winner as `weights/faster_rcnn/<run_id>.pt`. Registration selects that file and preserves previous runs. Loading an already registered winner reuses the verified file. For manual registration, use the completed run’s best file and `--filename` to preserve the configuration signature. Use a unique filename for each experiment. The registration command copies the chosen inference file and records its checksum. Reuse of a filename with different bytes is rejected. To register a Faster R-CNN run manually, use its run ID as the filename.

```sh
python -m pipeline register faster_rcnn runs/faster_rcnn/train/RUN_ID/best.pt --filename RUN_ID.pt
```

Local registration does not publish the file. For a large checkpoint, attach the trusted inference file to a GitHub Release, repeat registration with `--url` followed by its public HTTPS asset URL, then version the manifest. Do not put credentials in the URL. Other checkouts can use `python -m pipeline fetch faster_rcnn`. A download must match the stored checksum before it is installed. No network request is made for a verified local copy. For a small Git-tracked checkpoint, allow its specific path in `.gitignore` and commit the file with the manifest. Never publish a manifest whose files are only on one computer.

## Notebook inputs and outputs

Each detector's configuration cell calls [`detector_paths(DETECTOR)`](../pipeline/paths.py). The shared inputs are `DATASET_ROOT`, `MANIFEST_PATH` and `METADATA_PATH`. The working directory can be either the root or `notebooks/`.

| Path in the notebook | Repository location | Purpose |
| --- | --- | --- |
| `WEIGHTS_DIR` | `weights/<detector>/` | Registered inference files and their checksum manifest |
| `RUNS_DIR` | `runs/<detector>/` | Local experiments, previews and downloads |
| `PATHS.training` | `runs/<detector>/train/` | One directory per run with resumable state |
| `RESULTS_DIR` | `results/<detector>/` | Compact training summaries under `training/<run_id>/` and published results |
| `EVALUATION_DIR` | `results/<detector>/evaluation/` | One current test export for the common evaluator |

The detector keys are [yolo26](../results/yolo26/), [faster_rcnn](../results/faster_rcnn/), [retinanet](../results/retinanet/), [rfdetr](../results/rfdetr/) and [ssd](../results/ssd/). Each evaluation folder is created on the first export. A folder without a prediction file contributes no scores. The [comparison notebook](../notebooks/3_results_comparison.ipynb) checks the split and checkpoint identities, verifies frame coverage and re-scores the saved CPU predictions.

If the repository is on a space-limited drive, put an absolute or home-relative directory such as `~/LogoSpotter-G9/runs/ssd/train` in the ignored file `runs/ssd/training-root.local.txt`. For Faster R-CNN, use `runs/faster_rcnn/training-root.local.txt` and a separate training directory. Use the actual training path when registering a checkpoint. Only the local training folder changes. Keep this setting in place to resume or reuse those runs. Registered weights and exported results remain in the repository.

`PATHS.export_training_tables(run_dir, "history.csv")` copies a compact table while keeping the original run intact. Weight references in training summaries are relative to that run. Use the actual run directory in place of `RUN_ID` in the registration example.

## Experiments

When training is enabled (`RUN_TRAINING = True` for Faster R-CNN) and `FORCE_RETRAIN = False`, [SSD](../notebooks/2_SSD_JakeDesira.ipynb), [YOLO26](../notebooks/2_YOLO26_LukeCamilleri.ipynb) and [Faster R-CNN](../notebooks/2_FasterRCNN_KurtAbela.ipynb) use the [same run selection logic](../pipeline/training.py). Restart the kernel after changing the configuration and run the notebook from the top.

1. Match the dataset fingerprint, split digest, model, experiment settings, seed and evaluation settings. A newer matching local repeat takes priority. Completed runs have a `completed.json` record with the selected path and checksum. A registered file allows a fresh clone to load that experiment without the local run directory.
2. Resume an interrupted local run from its last completed epoch. An interim `best.pt` is not proof of completion. YOLO checks each trial separately.
3. If no compatible weights or resumable run exist, **Run All can start training**. A failed checksum stops execution. Use `python -m pipeline fetch DETECTOR` when a published release asset is missing. Unregistered files dropped into `weights/` are ignored.
4. To repeat an experiment from scratch, set `FORCE_RETRAIN = True` before running the notebook. Restore it to `False` afterwards. Each repeat has its own directory. Publishing the selected file is a separate step.

- **Saved inference.** `python -m pipeline run` audits v3 and scores the selected YOLO26n checkpoint. It uses CPU by default. The optional `--device 0` selects the first CUDA GPU and replaces the same export. Run `python -m pipeline run` again to restore CPU predictions. The two recorded devices used the same weight digest. Model input was 640 × 640. Output coordinates refer to the 512 × 512 export. In the YOLO notebook a relative image or video source resolves from the repository root. Previews go to `runs/yolo26/predict/`.
- **EDA.** Run all cells in [1_EDA.ipynb](../notebooks/1_EDA.ipynb) to regenerate the [v3 tables and figures](../results/eda/), including the images used by the report.
- **YOLO26.** Install [the YOLO environment](../configs/requirements-yolo26.txt). The included validation winner loads by default. Use `CHECKPOINT` for a named alternative and clear it before forcing a new [four-trial search](../configs/yolo26-search.json). New searches start from COCO-pretrained `yolo26n.pt`. The first run may download it under `runs/yolo26/pretrained/`. Leave `INSTALL_DEPENDENCIES` and `DOWNLOAD_EXPORT` false for reproduction. An optional SDK export requires `roboflow==1.7.5` and an API key. Keep `RUN_FINAL_TEST` false until model selection is final.
- **Faster R-CNN.** Install the [CUDA 12.6](../configs/requirements-faster-rcnn-cuda.txt) or [Apple MPS](../configs/requirements-faster-rcnn.txt) environment. The [baseline](../configs/detectors.json) uses COCO pretraining, 512 × 512 inputs, a batch size of two and up to 30 epochs of SGD. Training stops after seven epochs without a strict improvement in validation AP50–95. Ties keep the earlier epoch. For training, automatic device selection prefers CUDA, then MPS. The first run may download COCO weights. A completed run keeps the validation winner in `best.pt`, the resumable state in `last.pt` and a copy of the history in `results/faster_rcnn/training/<run_id>/`. On the same device, resume restores the optimiser, random generators and data loader states and rebuilds the patience counter from the validation history. The notebook defaults to reading the published training history and saved test export. To repeat the published CPU inference, set `RUN_FINAL_TEST = True` with `RUN_TRAINING` and `FORCE_RETRAIN` both false. The notebook verifies the active checkpoint before calling `evaluate_saved("cpu")` and writing to the [shared evaluation folder](../results/faster_rcnn/evaluation/). To train or resume, set `RUN_TRAINING = True` with `RUN_FINAL_TEST = False`.
- **RetinaNet.** Install the [RetinaNet dependencies](../configs/requirements-retinanet.txt). The [notebook](../notebooks/2_RetinaNet_NathanVella.ipynb) defaults to `MODE = "review"`. The [baseline and follow-up](../configs/retinanet-search.json) started independently from COCO weights, using 512 × 512 inputs, batches of two and SGD. The baseline stopped manually at epoch 10. The follow-up peaked at epoch 11 and stopped at epoch 18 after seven checks without improvement. Use `train` for the follow-up, `select` to register the validation winner and `test` to replace the CPU export. Restart the kernel between modes. See the [run guide](../results/retinanet/README.md).
- **RF-DETR Small.** Install the [RF-DETR dependencies](../configs/requirements-rfdetr.txt). The [notebook](../notebooks/2_RFDETR_TristinBezzina.ipynb) reviews three [experiments](../configs/rfdetr-search.json) using AdamW, batches of 16 and exponential moving average weights. They compare 512 px, 640 px and 640 px with training-only colour augmentation. Keep the inspection, training, validation and test switches off to review the saved outputs. Set `RUN_FINAL_TEST = True` with `RUN_TRAINING = False` only to regenerate the [selected CPU export](../results/rfdetr/evaluation/).
- **SSD300.** Install [the SSD environment](../configs/requirements-ssd.txt). The [baseline](../configs/ssd-search.json) uses VGG16, batch size 16, SGD and standard default boxes. Early stopping follows 20 epochs without higher validation AP50–95. `last.pt` includes optimiser, scheduler, history and random states. The [training history](../results/ssd/training/baseline_20261222T133048599739Z/history.csv) and [size breakdown](../results/ssd/training/baseline_20261222T133048599739Z/validation_by_size.csv) describe validation only. The [three-run comparison](../results/ssd/training/augmentation_20261222T145742164691Z/validation_comparison.csv) covers standard boxes, smaller boxes and colour augmentation. All five experiments include registered weights. Experiments 4 and 5 compare a lower initial learning rate and a 512 × 512 input separately against the augmented run. The [five-run comparison](../results/ssd/training/high_resolution_20261222T162405900565Z/validation_comparison.csv) lists the validation scores. The higher-resolution variant retains the six SSD feature maps and uses their dimensions to place box centres. Size groups stay fixed at the 300-pixel reference scale for all five runs. SSD uses CUDA when available and otherwise CPU for training and validation. Section 6 verifies the selected weights against the validation winner and runs inference on the shared test device (CPU). The [test metrics](../results/ssd/evaluation/comparison_metrics.csv) and [examples](../results/ssd/evaluation/test_examples.png) use only that checkpoint.

## Evaluation

Use the shared `test_device` setting in [project.json](../configs/project.json) for final inference. It defaults to CPU so all contributors can repeat the comparison on their own machines. Training and validation can use CUDA or MPS where supported. Load the validation winner and move both the model and inputs to the test device. Record the actual inference device with the predictions. The comparison command checks it before combining scores.

The [group comparison](../results/comparison/comparison.csv) uses all five CPU exports on the same 150 test frames. The source metrics are [YOLO26n](../results/yolo26/evaluation/comparison_metrics.csv), [Faster R-CNN](../results/faster_rcnn/evaluation/comparison_metrics.csv), [RetinaNet](../results/retinanet/evaluation/comparison_metrics.csv), [RF-DETR](../results/rfdetr/evaluation/comparison_metrics.csv) and [SSD300](../results/ssd/evaluation/comparison_metrics.csv). The [original YOLO26n notebook summary](../results/yolo26/comparison_metrics.csv) combines native AP and a separate fixed-threshold calculation. Its F1 of 40.37% differs from the shared CPU result of 40.19%.

The [SSD GPU scores](../results/ssd/shared_gpu.csv) and [YOLO26 GPU scores](../results/yolo26/shared_gpu.csv) are supplementary. If you replace an export with a GPU run, repeat inference on CPU before comparing. Rescoring alone reuses the saved predictions.

The [scoring module](../pipeline/evaluation.py) accepts a mapping with exactly one entry per test filename. Each entry is a list of final logo boxes `[x1, y1, x2, y2, confidence]` in exported image pixels. An image with no detections has an empty list. Preserve the manifest filename including its extension. Map the model's logo class to 0 and discard other classes before exporting. Use the shared [candidate settings](../configs/project.json) during prediction, including the 0.001 score floor, IoU 0.70 for backends that support suppression and a maximum of 300 boxes per frame.

For a TorchVision detector, move the model and inputs to the configured test device before inference. Once `frames` contains the predictions from that model, record the actual device in the export.

```python
import torchvision
from pipeline.evaluation import write_predictions

write_predictions("retinanet", frames, device=next(model.parameters()).device,
                  framework=f"torchvision {torchvision.__version__}")
```

Run `python -m pipeline score retinanet` to re-score one detector. The scorer checks the prediction metadata against the active weights, dataset and thresholds. It rejects missing test frames, invalid boxes and stale experiment identities.

**Reproducing the full comparison.** Install [the shared requirements](../requirements.txt) and run `python -m pipeline compare` from the repository root. The command re-scores all five saved exports, updates each detector’s metrics and writes [comparison.csv](../results/comparison/comparison.csv) in descending AP50–95 order. Run [3_results_comparison.ipynb](../notebooks/3_results_comparison.ipynb) to verify the scores and regenerate the [supporting analyses and figures](../results/comparison/). Both paths calculate AP50, AP75 and AP50–95 from the same COCO evaluator.

- **AP.** Convert boxes to COCO pixel width and height and use category 1 for both targets and predictions. [pycocotools](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) uses at most 100 detections per frame. AP50 and AP75 measure average precision at IoU thresholds of 0.50 and 0.75. AP50–95 averages over ten thresholds in steps of 0.05. AP75 highlights how well the boxes fit under the stricter overlap requirement.
- **Fixed threshold.** At confidence ≥ 0.25, process predictions by descending score and match each to the highest-IoU unused target if IoU ≥ 0.50. Sum matches, false alarms and misses across frames for micro precision, recall and F1. The scorer reports fractions between 0 and 1.
- **Analytics.** Each `results/<detector>/evaluation/` contains `predictions.json` with low-confidence candidates, `detections.csv` with positions and dimensions, `frame_analytics.csv` with counts including empty frames and `comparison_metrics.csv` with aggregate scores, device, evaluator, thresholds and provenance.

A fresh `run` or `write_predictions` replaces the current prediction export for a detector. `score` and `compare` refresh the corresponding CSVs. The [saved CPU export](../results/yolo26/evaluation/) can be re-scored directly with `python -m pipeline score yolo26`.

The original [Ultralytics benchmark](../results/yolo26/final_benchmarks.csv) and [validation record](../results/yolo26/validation_benchmarks.csv) are preserved separately from the common [CPU](../results/yolo26/shared_cpu.csv) and [GPU](../results/yolo26/shared_gpu.csv) scores. Small numerical differences near the threshold can affect a count. The [training environment snapshot](../results/yolo26/environment.txt) records the CUDA environment used for the original run.

## Historical results

The earlier YOLO11 and Faster R-CNN runs used different annotations and are excluded from the v3 comparison. The [repository at the previous revision](https://github.com/Lukecamill/Automated-Logo-Detection-in-Television-News-Broadcasts/tree/4612b9b) retains the prior v1 export, split copies and run outputs in its history.

## Technical report

[Read the report (PDF)](technical-report.pdf) · [LaTeX source](latex/main.tex) · [Shared sections](latex/sections/) · [Separate AI journal](ai-journal.md)

| Author | Editable Markdown | Shared section |
| --- | --- | --- |
| Luke Camilleri | [YOLO26n](reports/Luke_Camilleri.md) | Annotation and grouped split |
| Kurt Abela | [Faster R-CNN](reports/Kurt_Abela.md) | Exploratory data analysis |
| Nathan Vella | [RetinaNet](reports/Nathan_Vella.md) | Evaluation protocol |
| Tristin Bezzina | [RF-DETR](reports/Tristin_Bezzina.md) | Comparison |
| Jake Desira | [SSD](reports/Jake_Desira.md) | Reproducibility |

Each author maintains a Markdown file with four `##` headings. Use `###` for subheadings and paths relative to the Markdown file for figures and links. Place each numbered figure on its own line with a descriptive caption. HTML comments stay outside the PDF.

The [build script](latex/build.py) imports the five implementation and test accounts, with named bylines, into Sections 4 and 5. Paragraphs labelled **Provisional comparison.** stay in the individual contributions. The shared five-model analysis replaces them in the PDF. The evaluation protocol and reproducibility notes also feed the build. The [shared LaTeX sections](latex/sections/) consolidate the annotation, EDA, group comparison and references. When those parts of the Markdown contributions change, update the shared sections before rebuilding.

Use Python 3.12 with [Pandoc](https://pandoc.org/installing.html) and [Tectonic](https://tectonic-typesetting.github.io/book/latest/getting-started/install.html) on the system path. The tested versions are Pandoc 3.15 and Tectonic 0.17.0. Tectonic downloads missing TeX packages on first use. Figures come from [EDA](../results/eda/), [comparison](../results/comparison/) and detector evaluation folders. Building the report requires no model training.

```sh
python documentation/latex/build.py
```

For automatic builds, run `python documentation/latex/build.py --watch` instead. It builds once and then watches the LaTeX sources, report contributions and detector configuration for saved changes. If a build fails or exceeds 20 pages, the last successful PDF stays available. Correct the source and save again to retry. Press Ctrl+C to stop watching.

The build replaces the single report in `documentation/technical-report.pdf` after checking the 20-page limit. Intermediate files stay in `runs/latex/`. Use `--prepare-only` to regenerate the Markdown fragments for a separate TeX run. The AI journal has its own 10-page limit.
