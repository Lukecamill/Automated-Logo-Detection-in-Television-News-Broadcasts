# RetinaNet · Nathan Vella

The [notebook](../../notebooks/2_RetinaNet_NathanVella.ipynb) opens in `review` mode. The saved Mac baseline ran for ten epochs. The `full30` experiment starts from the original COCO weights. Epoch 30 is a review point. The run can finish earlier or continue up to 50 epochs.

## Set up the training computer

After the branch is published, open a terminal in the folder where you want the new copy. If you already have this branch, start in the repository root and skip the clone.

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

## Start or resume training

Run these commands from the repository root. Check that the device prints `cuda` on NVIDIA or `mps` on Mac.

```sh
python -m pipeline check
python -c "from pipeline.retinanet import training_device; print(training_device())"
python -u -c "from pipeline.retinanet import train; train('full30', allow_download=True)"
```

The first run downloads and verifies the COCO weights. The grouped v3 data is already in the repository. Each epoch covers 1,049 training images in 525 batches, followed by 300 validation images. If the process is interrupted, activate the same environment and repeat the last command on the same machine. It resumes after the last completed validation and keeps the early stopping count. A completed run reuses its best checkpoint.

## When training stops

After each epoch, RetinaNet scores all 300 validation frames. A higher AP50–95 saves a new `best.pt` and resets the counter. Seven consecutive epochs without a higher score end the run. Ties count towards the seven. The [training settings](../../configs/retinanet-search.json) cap the run at 50 epochs.

For example, if epoch 12 is best and the next seven scores are lower or equal, training ends at epoch 19. If epoch 29 is best, training continues past 30 automatically. With no further improvement it ends at 36 and keeps epoch 29. The same command covers both cases.

The training command writes to `full30_*` folders. It leaves the ten-epoch model and CPU results in place.

## Comparing training runs

The [batch-two RTX 3090 run](training/full30_20261227T131403194519Z/runtime.json) resumed after epoch 9. On the same GPU, validation AP50–95 rose from 12.97% at epoch 10 to **14.51% at epoch 11**, a gain of 1.54 percentage points. The next seven checks did not exceed that score, so [training stopped at epoch 18](training/full30_20261227T131403194519Z/stop.csv). The [history](training/full30_20261227T131403194519Z/history.csv) and [curves](training/full30_20261227T131403194519Z/learning_curves.png) cover all 18 epochs.

The [Mac baseline](training/baseline_20261227T092207786074Z/history.csv) scored **14.62%** at epoch 10 and remains active for the saved CPU evaluation. Both used batches of two at 512 pixels. Hardware and library versions differed, and the 0.11 percentage point gap is too small to establish an advantage for either device from a single run.

A [separate trial with batches of 16](training/superseded/full30_20261227T132632042307Z/history.csv) used BF16 training and reached 10.52% validation AP50–95 at epoch 25. This trial had 66 optimiser updates per epoch and is excluded from selection. Its [curves](training/superseded/full30_20261227T132632042307Z/learning_curves.png) and measurements are retained for comparison.

## Review and selection

Open the notebook with the same environment. Set `MODE` once and run the cells in order. The terminal command above and `train` mode are two ways to start the same run.

| Mode | What it does |
| --- | --- |
| `review` | Shows the training histories and checks the saved CPU results. |
| `train` | Starts or resumes `full30` and shows validation progress. |
| `select` | Compares both completed runs by validation AP50–95, registers the winner, checks three input sizes and packages its weights. |
| `test` | Replaces the RetinaNet test files with a CPU evaluation of the registered winner. |

The Mac baseline remains active when another checkpoint is published. After reviewing both histories, use `select` with both checkpoints available locally or as numbered ZIP parts. This promotes the validation winner and checks all three input sizes. Exact ties favour the earlier epoch, the baseline and the smaller input. If the selected model changes, use `test` once, then return to `review`. Record that the same 150 test frames were evaluated again. Use validation scores for every selection decision.

The [checkpoint selection](validation_selection.csv), [input sizes](validation_sizes.csv) and [CPU metrics](evaluation/comparison_metrics.csv) identify the model used. Keep all numbered ZIP parts beside the [manifest](../../weights/retinanet/manifest.json) so a fresh clone can restore the model automatically. To check the saved predictions with the group scorer, run `python -m pipeline score retinanet`.

To reproduce the shorter training run from scratch in a **separate checkout**, use `python -u -c "from pipeline.retinanet import train; train('baseline', force=True, allow_download=True, stop_after=10)"`. The `force=True` option starts a new run each time.
