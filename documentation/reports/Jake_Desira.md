# Jake Desira · SSD

Author draft for the [technical report](../latex/technical-report.pdf) · [Build guide](../pipeline.md#technical-report) · [Detector notebook](../../notebooks/2_SSD_JakeDesira.ipynb) · [AI journal](../ai-journal.md)

## Shared contribution

<!--
Document the repository structure, reproducibility checks, verified public links and integration of the five named sections.

[Write your contribution and link the evidence. Include your allocation of 300 frames, how you reviewed it and any unresolved issues.]
-->

## Detector implementation

I adapted COCO-pretrained SSD300 with a VGG16 backbone to predict logo and background scores. The [baseline](../../configs/ssd-search.json) used 300 × 300 inputs, standard default boxes, no additional augmentation and batches of 16. I trained with SGD (initial learning rate 0.001, momentum 0.9 and weight decay 0.0005) and seed 42. The scheduler halved the learning rate on validation plateaus.

**Validation.** The [training history](../../results/ssd/training/baseline_20261222T133048599739Z/history.csv) shows that epoch 14 gave the highest AP50–95 (9.27%), with AP50 of 20.46%. Losses kept falling, but AP50–95 did not improve for 20 epochs. Training stopped at epoch 34. This pattern suggests overfitting.

At 0.25 confidence and 0.50 IoU, the [selected baseline](../../weights/ssd/manifest.json) detected [22 of 293 logos](../../results/ssd/training/baseline_20261222T133048599739Z/validation_by_size.csv) with a side below 10 pixels at SSD input resolution (7.5% recall), compared with 256 of 498 larger logos (51.4%). This motivates testing smaller default boxes. The detector also produced false alarms in 68 of 83 empty validation frames.

**Background frames.** [TorchVision's SSD loss](https://docs.pytorch.org/vision/stable/_modules/torchvision/models/detection/ssd.html#SSD.compute_loss) selects up to three hard negatives per positive match in each image. With no matches, an empty frame contributes neither classification nor regression loss. I verified both losses were zero on the empty training frame `img_00aca6bb6fdb.jpg`. SSD still learns from background regions within labelled frames. False alarms on empty validation and test frames count towards evaluation.

<!--
Record the chosen SSD variant, backbone, default boxes, input size and handling of small logos. Explain any trade-off in speed and recall using measured evidence.

[Describe the rationale, exact model and pretrained weights, environment, seed, preprocessing, training-only augmentation, batch, optimiser, schedule, epochs and selection criterion. Link your saved configuration and selected checkpoint.]
-->

## Test results and analytics

<!--
[Give the grouped manifest version, hardware, evaluator and test coverage. Cite the metrics file and explain the result.]

| AP50 | AP50–95 | Precision | Recall | F1 | TP | FP | FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | — | — | — | — | — | — | — |

[Include one successful detection and one failure. Give frame IDs, counts, coordinates, sizes and confidence. Discuss likely causes and limitations.]
-->

## References and figures

<!--
[Add primary sources, figure captions and repository links. Retain your name when the text moves into the group report. Put AI prompts and your reflection in the [group journal](../ai-journal.md).]
-->
