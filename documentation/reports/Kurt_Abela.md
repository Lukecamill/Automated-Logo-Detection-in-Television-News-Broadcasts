# Kurt Abela · Faster R-CNN

Author draft for the [technical report](../latex/technical-report.pdf) · [Build guide](../pipeline.md#technical-report) · [Detector notebook](../../notebooks/2_FasterRCNN_KurtAbela.ipynb) · [AI journal](../ai-journal.md)

## Shared contribution

The shared EDA used the frozen LogoSpotter-G9 v3 export. The 1,500-frame allocation includes two byte-identical C-Span files. V3 retains `img_acac059bbed1.jpg` once and omits `img_f8ba3fe87085.jpg`. The manifest preserves the mapping from grouped names to the originals and groups all frames from each source video into one split. The train, validation and test partitions contain 1,049, 300 and 150 frames respectively. [EDA notebook](../../notebooks/1_EDA.ipynb) · [Manifest](../../data/splits/v3.csv) · [Source metadata](../../data/ngd_group9/frame_metadata.csv)

Of 1,499 frames, 1,034 contain at least one of the 4,107 annotated boxes. The other 465 have empty label files. One box is the most common nonzero count (389 frames), and the busiest training frame has 67. Small boxes occupy under 1% of the image and account for 81.1% of all boxes. Medium boxes account for 16.5% and large boxes for 2.5%. The upper and middle thirds contain 84.4% of box centres, with a concentrated cluster near the lower centre. A 512 × 512 stretch can make widescreen logos appear narrower and taller, and tiny logos can lose detail during resampling. Small errors in box location can substantially reduce IoU for these instances. [Presence table](../../results/eda/presence.csv) · [Count histogram](../../results/eda/logo-counts.png) · [Box size and position](../../results/eda/size-position.png)

Foreign and local broadcasters contribute 831 and 668 frames respectively. TVMNews supplies 258 frames and 994 boxes, the highest totals of any broadcaster. TVMNews and BBC make up 57.3% of test frames. NetNews, C-Span and France24 have no test frames. Test has more boxes per frame than train (3.11 versus 2.72) and a higher share of small boxes (83.5% versus 80.1%). Pooled test metrics reflect that mix. [Broadcaster and region figure](../../results/eda/broadcasters.png) · [Box sizes by split](../../results/eda/size-by-split.png) · [Split summary](../../results/eda/split_summary.csv)

**Kurt to confirm before submission.** Record the status of the 300-frame allocation, the manual annotation and review steps completed, any unresolved frames and the in-class contribution. Confirm a blurred or occluded example before adding its grouped filename and description. Empty label files alone provide no evidence of completed manual review. [Training examples](../../results/eda/training-examples.png)

<!--
Summarise the v3 EDA. Choose plots for size, position, broadcaster and region, and describe blurred or occluded examples from training.

[Write your contribution and link the evidence. Include your allocation of 300 frames, how you reviewed it and any unresolved issues.]
-->

## Detector implementation

Faster R-CNN proposes regions, then classifies them and refines the boxes. The ResNet-50 FPN supplies features at multiple scales, which suits an export dominated by small boxes. The detector starts from TorchVision's COCO_V1 checkpoint, retains the final three trainable ResNet stages and replaces the predictor with a Logo/background head. Shared Logo ID 0 maps to TorchVision foreground label 1. Empty label files become empty box and label tensors. The loader converts grouped 512 × 512 images to RGB float32 in [0, 1], and TorchVision applies its default normalization at a 512-pixel resize limit. The recipe uses no augmentation. [Faster R-CNN paper](https://arxiv.org/abs/1506.01497) · [FPN paper](https://arxiv.org/abs/1612.03144) · [TorchVision model](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html)

Training and resume are opt-in on Apple MPS. The recipe uses Python 3.12, PyTorch 2.15.0, TorchVision 0.29.2, TorchMetrics 1.9.0 and pycocotools 2.0.11. It starts with seed 42, shuffles training batches of two, retains incomplete batches and uses SGD for three epochs at a constant learning rate of 0.001, with momentum 0.9 and weight decay 0.0005. The earliest epoch with the highest AP50–95 across all 300 validation frames supplies `best.pt`. The latest completed epoch supplies `last.pt` for resume. That file restores model, optimizer and history. Legacy and current checkpoints omit loader and framework RNG state, so resumed shuffling and proposal sampling can differ from an uninterrupted run. Resume requires a v3 data identity recorded by this implementation. [Detector settings](../../configs/detectors.json) · [Pinned environment](../../configs/requirements-faster-rcnn.txt)

From the repository root, install the pinned environment and verify the data. Use the same Python environment as the notebook kernel.

```sh
python3.12 -m venv .venv-faster-rcnn
source .venv-faster-rcnn/bin/activate
python -m pip install -r configs/requirements-faster-rcnn.txt
python -m pipeline check
python -m unittest discover -s tests -v
python -m jupyterlab
```

With a validation-selected v3 run available, copy its `best.pt` to a unique filename, register the copy with `python -m pipeline register faster_rcnn PATH_TO_V3_BEST.pt`, and run the notebook with training and resume disabled. Inference restores the saved model on CPU by default. Resumable state belongs under `runs/faster_rcnn/train/<run_id>/`, and compact history under `results/faster_rcnn/training/<run_id>/`. [Detector notebook and registration example](../../notebooks/2_FasterRCNN_KurtAbela.ipynb) · [Checkpoint manifest](../../weights/faster_rcnn/manifest.json)

<!--
Explain the ResNet-50 FPN head, label mapping, training device and validation history. Keep older v5 validation scores out of the v3 test comparison.

[Describe the rationale, exact model and pretrained weights, environment, seed, preprocessing, training-only augmentation, batch, optimiser, schedule, epochs and selection criterion. Link your saved configuration and selected checkpoint.]
-->

## Test results and analytics

**V3 results pending a registered validation-selected checkpoint.** The evaluation uses all 150 grouped test filenames, including images with empty prediction lists. Candidate boxes and confidence are exported in grouped-image pixels. The shared scorer reports AP50 and AP50–95 with a 100-detection cap, and micro precision, recall and F1 at confidence ≥ 0.25 and matching IoU ≥ 0.50. [Evaluation protocol](../pipeline.md#evaluation) · [Faster R-CNN results directory](../../results/faster_rcnn/)

After real inference, record the checkpoint, device, AP50, AP50–95, precision, recall, F1, TP, FP and FN from `results/faster_rcnn/evaluation/comparison_metrics.csv`. Link that table and the `predictions.json`, `frame_analytics.csv` and `detections.csv` files when they exist. Use the per-frame and box-level records to select one successful frame and one failure. For each, report the grouped filename, annotated and detected logo counts, box locations and sizes in pixels, and confidence scores for predicted boxes. Describe the observed failure after inspecting the frame. The archived v5 run precedes reannotation and is historical. [Historical record](../pipeline.md#historical-results)

<!--
[Give the grouped manifest version, hardware, evaluator and test coverage. Cite the metrics file and explain the result.]

| AP50 | AP50–95 | Precision | Recall | F1 | TP | FP | FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | — | — | — | — | — | — | — |

[Include one successful detection and one failure. Give frame IDs, counts, coordinates, sizes and confidence. Discuss likely causes and limitations.]
-->

## References and figures

- **Logo frequency and geometry.** The histogram includes empty labels in the zero bin. The position heatmap counts box centres with the origin at top left. [Count histogram](../../results/eda/logo-counts.png) · [Box size and position](../../results/eda/size-position.png)
- **Coverage and examples.** The broadcaster figure counts frames by region. The size-by-split figure uses the share of annotated boxes. The example panels show stored v3 box geometry. [Broadcaster coverage](../../results/eda/broadcasters.png) · [Size by split](../../results/eda/size-by-split.png) · [Training examples](../../results/eda/training-examples.png)
- **Implementation and attribution.** The detector uses the Faster R-CNN architecture of Ren et al. and feature pyramids from Lin et al. The journal records assistance with the code and write-up. [Faster R-CNN](https://arxiv.org/abs/1506.01497) · [Feature Pyramid Networks](https://arxiv.org/abs/1612.03144) · [AI journal](../ai-journal.md#kurt-abela--faster-r-cnn)

<!--
[Add primary sources, figure captions and repository links. Retain your name when the text moves into the group report. Put AI prompts and your reflection in the [group journal](../ai-journal.md).]
-->
