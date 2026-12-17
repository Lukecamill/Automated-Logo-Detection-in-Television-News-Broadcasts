# Experiment configurations

Store each detector's actual training configuration here, including seed, image size, pretrained weights and hyperparameters. Record exact tested dependencies per detector.

## Dataset and run setup

Fill in the notebook's configuration cell from the [frozen dataset record](../data/README.md). Paths are relative to the repository root unless absolute. The [EDA notebook](../notebooks/1_EDA.ipynb) also needs the source metadata CSV. The [YOLO11 notebook](../notebooks/2_YOLO11_Luke.ipynb) needs it only for split preparation. Keep the shared manifest and dataset version with each run. Keep checkpoints outside Git.

## Model environments

Install [shared notebook dependencies](../requirements.txt) first. They support Jupyter and the EDA and are kept separate from detector frameworks and AP scoring packages. The versions below describe recorded or inspected environments. They are separate environments with different Python versions.

### YOLO11

The archived run records Python **3.14.6**, `ultralytics==8.4.230`, `torch==2.15.0`, `torchvision==0.29.2`, `matplotlib==3.11.0`, and `roboflow==1.7.5`. The NumPy entry records a **2.4.6** wheel. Install Roboflow only for the optional SDK download. The notebook also uses pandas, Pillow, PyYAML and IPython. The saved environment lists those via local build paths without portable version pins. [Archived YOLO11 environment](../notebooks/yolo11_results/final_20261208T120646574728Z/environment.txt)

YOLO11's built-in evaluator reports Ultralytics AP and saves low-score candidates. The shared comparison uses pycocotools on the exports with the limit in the shared protocol. [Shared AP protocol](../results/README.md#shared-ap-comparison)

### Faster R-CNN

The local MPS environment used for validation and checked in `.venv` has Python **3.12.2**, `torch==2.15.0`, `torchvision==0.29.2`, `torchmetrics==1.9.0` and `pycocotools==2.0.11`. It also has `numpy==2.5.5`, `pandas==3.1.2`, `matplotlib==3.11.2`, and `Pillow==13.0.0`. Use TorchMetrics with its pycocotools backend to reproduce the notebook's validation AP. The existing training path requires Apple MPS. [Faster R-CNN notebook](../notebooks/2_FasterRCNN_KurtAbela.ipynb)

For shared AP, record the installed pycocotools version alongside the manifest and thresholds. The common evaluator implementation and Faster R-CNN's final test export are pending.
