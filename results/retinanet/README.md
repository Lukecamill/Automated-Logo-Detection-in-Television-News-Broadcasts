# RetinaNet · Nathan Vella

The [notebook](../../notebooks/2_RetinaNet_NathanVella.ipynb) opens in `review` mode. Both runs are complete. The [validation comparison](validation_selection.csv) selected **Mac epoch 10 at 512 pixels**. Jake’s `full30` run peaked at epoch 11 and stopped at epoch 18. The original CPU test predictions still match the selected weights. You can review the results without training.

## Set up the training computer

Open a terminal in the folder where you want the new copy. If you already have this branch, start in the repository root and skip the clone.

```sh
git clone --branch person3/retinanet https://github.com/Lukecamill/Automated-Logo-Detection-in-Television-News-Broadcasts.git logospotter-retina
cd logospotter-retina
```

Use Python 3.12. The Mac baseline and the GPU follow-up both use batches of two, full precision and the same SGD settings. The [experiment settings](../../configs/retinanet-search.json) override the detector defaults. Choose one setup below. The NVIDIA commands reuse the group's CUDA 12.6 environment, which includes the TorchVision packages RetinaNet needs.

**Windows with NVIDIA** (Command Prompt)

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r configs/requirements-faster-rcnn-cuda.txt
```

**Linux with NVIDIA**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r configs/requirements-faster-rcnn-cuda.txt
```

**Mac with Apple silicon**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r configs/requirements-retinanet.txt
```

## Reproduce training in a separate checkout

The published run is complete. For a new run from COCO, check for `cuda` on NVIDIA or `mps` on Mac, then use `force=True` **once**.

```sh
python -m pipeline check
python -c "from pipeline.retinanet import training_device; print(training_device())"
python -u -c "from pipeline.retinanet import train; train('full30', allow_download=True, force=True)"
```

If interrupted, reactivate the same environment on the same machine and resume without `force=True`.

```sh
python -u -c "from pipeline.retinanet import train; train('full30', allow_download=True)"
```

Each epoch covers 1,049 training images in 525 batches, followed by 300 validation images. A higher validation AP50–95 saves the best checkpoint and resets the counter. Seven consecutive epochs without improvement end training. The [limit](../../configs/retinanet-search.json) is 50 epochs. The name `full30` comes from the original plan.

## Comparing training runs

The [batch-two RTX 3090 run](training/full30_20261227T131403194519Z/runtime.json) resumed after epoch 9. On the same GPU, validation AP50–95 rose from 12.97% at epoch 10 to **14.51% at epoch 11**, a gain of 1.54 percentage points. The next seven checks did not exceed that score, so [training stopped at epoch 18](training/full30_20261227T131403194519Z/stop.csv). The [history](training/full30_20261227T131403194519Z/history.csv) and [curves](training/full30_20261227T131403194519Z/learning_curves.png) cover all 18 epochs.

The [Mac baseline](training/baseline_20261227T092207786074Z/history.csv) scored **14.62%** at epoch 10 and remains active for the saved CPU evaluation. Both used batches of two at 512 pixels. Hardware and library versions differed, and the 0.11 percentage point gap is too small to establish an advantage for either device from a single run.

A [separate trial with batches of 16](training/superseded/full30_20261227T132632042307Z/history.csv) used BF16 training and reached 10.52% validation AP50–95 at epoch 25. This trial had 66 optimiser updates per epoch and is excluded from selection. Its [curves](training/superseded/full30_20261227T132632042307Z/learning_curves.png) and measurements are retained for comparison.

## Review and selection

Open the notebook with the same environment. Set `MODE` once and run the cells in order. For a fresh run, use the command above.

| Mode | What it does |
| --- | --- |
| `review` | Shows the training histories and checks the saved CPU results. |
| `train` | Resumes `full30` or reuses the completed run when available. |
| `select` | Compares both completed runs by validation AP50–95, registers the winner, checks three input sizes and packages its weights. |
| `test` | Replaces the RetinaNet test files with a CPU evaluation of the registered winner. |

For a new comparison, `select` requires both checkpoints locally or as numbered ZIP parts. Ties within a run favour the earlier epoch. Ties across runs favour the baseline. Ties across input sizes favour the smaller size. If the selected model or size changes, use `test` once and document the repeat evaluation on the same 150 frames. Use only validation scores to make these decisions.

The [checkpoint selection](validation_selection.csv), [input sizes](validation_sizes.csv) and [CPU metrics](evaluation/comparison_metrics.csv) identify the model used. Keep all numbered ZIP parts beside the [manifest](../../weights/retinanet/manifest.json) so a fresh clone can restore the model automatically. To check the saved predictions with the group scorer, run `python -m pipeline score retinanet`.

To reproduce the shorter training run from scratch in a **separate checkout**, use `python -u -c "from pipeline.retinanet import train; train('baseline', force=True, allow_download=True, stop_after=10)"`. The `force=True` option starts a new run each time.
