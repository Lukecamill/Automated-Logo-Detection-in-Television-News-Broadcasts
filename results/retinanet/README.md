# RetinaNet · Nathan Vella

The [notebook](../../notebooks/2_RetinaNet_NathanVella.ipynb) opens in `review` mode. The saved Mac baseline ran for ten epochs. The `full30` experiment starts from the original COCO weights. Epoch 30 is a review point. The run can finish earlier or continue up to 50 epochs.

## Set up the training computer

After the branch is published, open a terminal in the folder where you want the new copy. If you already have this branch, start in the repository root and skip the clone.

```sh
git clone --branch person3/retinanet https://github.com/Lukecamill/Automated-Logo-Detection-in-Television-News-Broadcasts.git logospotter-retina
cd logospotter-retina
```

Use Python 3.12. The Mac baseline uses batches of two. The GPU follow-up uses 16 images per optimiser update with unchanged SGD hyperparameters. Compare the validation scores with the different batch sizes and precision in mind. The [experiment settings](../../configs/retinanet-search.json) override the detector defaults. Choose one setup below. The NVIDIA commands reuse the group's CUDA 12.6 environment, which includes the TorchVision packages RetinaNet needs.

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

The first run downloads and verifies the COCO weights. The grouped v3 data is already in the repository. The GPU recipe uses 1,049 training frames in 66 batches of up to 16, followed by 300 validation frames in FP32. The training forward pass uses CUDA BF16. For a fresh run on hardware without CUDA BF16, set `precision` to `fp32` in [the search file](../../configs/retinanet-search.json) and choose a batch size that fits. Changing either setting creates a different training identity. If the process is interrupted, activate the same environment and repeat the last command on the same machine. It resumes after the last completed validation and keeps the early stopping count. A completed run reuses its best checkpoint.

## When training stops

After each epoch, RetinaNet scores all 300 validation frames. A higher AP50–95 saves a new `best.pt` and resets the counter. Seven consecutive epochs without a higher score end the run. Ties count towards the seven. The [training settings](../../configs/retinanet-search.json) cap the run at 50 epochs.

For example, if epoch 12 is best and the next seven scores are lower or equal, training ends at epoch 19. If epoch 29 is best, training continues past 30 automatically. With no further improvement it ends at 36 and keeps epoch 29. The same command covers both cases.

The training command writes to `full30_*` folders. It leaves the ten-epoch model and CPU results in place.

## GPU follow-up

The [RTX 3090 run](training/full30_20261227T132632042307Z/runtime.json) reached its best validation AP50–95 of **10.52%** at epoch 25. The best score after epoch 30 was 10.24%. [Early stopping](training/full30_20261227T132632042307Z/stop.csv) ended training at epoch 32. The [Mac baseline](training/baseline_20261227T092207786074Z/history.csv) retained the higher score of **14.62%** at 512 pixels and remains the source of the CPU test results.

The [history](training/full30_20261227T132632042307Z/history.csv) and [curves](training/full30_20261227T132632042307Z/learning_curves.png) cover the completed 16-image run. A separate batch-two attempt stopped during epoch 10 and is excluded. The GPU run made 66 optimiser updates per epoch compared with 525 for the baseline. Both started from COCO weights. Hardware, precision, batch size and the number of updates differ, so this comparison cannot isolate the effect of any one change.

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
