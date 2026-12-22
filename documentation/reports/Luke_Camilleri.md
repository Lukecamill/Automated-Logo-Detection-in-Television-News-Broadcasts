# Luke Camilleri · YOLO26n

Author draft for the [technical report](../latex/technical-report.pdf) · [Build guide](../pipeline.md#technical-report) · [Detector notebook](../../notebooks/2_YOLO26_LukeCamilleri.ipynb) · [AI journal](../ai-journal.md)

## Shared contribution

My allocated contribution covered 300 frames, dataset preparation and the YOLO detector. The group reannotated the bounding boxes before the final experiments. The annotation scope includes recognisable logos physically present in the filmed scene, such as those on products, clothing, signs, vehicles and microphones. Digitally added watermarks, channel graphics and lower thirds are excluded.

The review criteria were to identify missed qualifying logos, remove incorrectly included overlays, check that boxes fit the visible logo regions and retain reviewed frames without qualifying logos as background examples. Structural validation of an empty label file does not independently establish that a person reviewed the image; individual manual-review and participation records remain separate evidence.

The final repository uses [LogoSpotter-G9 Version 3](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/dataset/3). The public class is currently named `LogoSpotter`, while the brief requests `Logo`. The local grouped YAML names class ID 0 `Logo`, but this does not correct the public project label. The public naming discrepancy remains a point to resolve with the team before submission.

### Duplicate handling and shared partitions

The allocation contains 1,500 original frames. Two source files, `img_acac059bbed1.jpg` and `img_f8ba3fe87085.jpg`, are byte-identical copies associated with different C-Span source records. One copy was excluded from the grouped export, leaving 1,499 distinct images. The original source files and the documented duplicate record are retained.

Frames were mapped to their original metadata and grouped by `video_source`. All frames from each source video were kept in one partition, reducing leakage from related frames appearing in both training and evaluation. Split seed 59 was selected by a reproducible search targeting approximately 70% training, 20% validation and 10% testing.

| Partition | Images | Source videos | Logo boxes | Background frames |
|---|---:|---:|---:|---:|
| Training | 1,049 | 126 | 2,849 | 338 |
| Validation | 300 | 36 | 791 | 83 |
| Test | 150 | 20 | 467 | 44 |
| **Total** | **1,499** | **182** | **4,107** | **465** |

All four final YOLO26 experiments used identical membership from the [frozen manifest](../../data/splits/v3.csv). These partitions supersede Roboflow’s default assignments and differ from the earlier 1,199-image development experiment.

The [shared configuration](../../configs/project.json) records the metadata and manifest identities. Dataset checks cover image and label availability, duplicate handling, box geometry, class consistency and source-video separation. They cannot establish semantic annotation correctness.

The platform export stretches images to 512 × 512 pixels. Subsequent model processing at 640 pixels cannot restore detail lost during export and may compound the difficulty of detecting small logos.

## Detector implementation

### Architecture and reproducibility

I selected YOLO26n as a compact detector suitable for a manageable training and tuning workflow. Each candidate started independently from COCO-pretrained `yolo26n.pt` weights and was adapted to one foreground class. This choice does not establish an accuracy advantage over YOLO11: a controlled comparison would require retraining both architectures using identical reannotated data, partitions and experimental budgets.

The [detector configuration](../../configs/detectors.json) records input size 640 pixels, batch size 32, AdamW, seed 42, four data-loader workers, a maximum of 30 epochs and early-stopping patience seven. The checkpoint configuration records three warm-up epochs, a linear learning-rate schedule (`cos_lr=False`) and final learning-rate factor `lrf=0.01`. Early stopping can end training before the scheduled learning-rate endpoint.

The recorded environment contains Ultralytics 8.4.250, PyTorch 2.14.1+cu126 and TorchVision 0.29.1+cu126. The [environment snapshot](../../results/yolo26/environment.txt) records package versions for the CUDA-enabled training environment. The exact GPU model and Python interpreter version were not established from the reviewed snapshot and are not inferred from the earlier Apple MPS experiments.

### Augmentation and tuning

The [search configuration](../../configs/yolo26-search.json) defines four candidates:

| Candidate | Initial learning rate | Weight decay | Training augmentation |
|---|---:|---:|---|
| `baseline_no_aug` | 0.001 | 0.0005 | Disabled |
| `baseline_aug` | 0.001 | 0.0005 | Standard |
| `tuned_lower_lr` | 0.0005 | 0.0005 | Standard |
| `tuned_regularisation` | 0.001 | 0.001 | Stronger |

Standard augmentation uses hue variation 0.015, saturation 0.3, value 0.2, rotation approximately ±3°, translation 0.1, scale variation 0.3 and mosaic probability 0.3. Flips, shear, perspective, mixup and copy-paste are disabled. The stronger candidate increases saturation and scale variation to 0.4 alongside weight decay.

Augmentation is restricted to training. Mosaic is configured to close during the final five scheduled epochs, although early stopping can end a run before that stage.

### Training behaviour and model selection

The [validation benchmarks](../../results/yolo26/validation_benchmarks.csv) and per-epoch histories record the following results. Scores are percentages.

| Candidate | Epochs completed | Training seconds | Validation mAP50 | Validation mAP50–95 |
|---|---:|---:|---:|---:|
| `baseline_no_aug` | 11 | 128.7 | 27.51 | 13.26 |
| `baseline_aug` | 19 | 158.2 | 32.94 | 16.72 |
| `tuned_lower_lr` | 20 | 161.7 | 32.10 | 16.81 |
| **`tuned_regularisation`** | **24** | **188.4** | **33.45** | **16.82** |

All candidates stopped before the 30-epoch maximum. Their best epochs in the saved histories were 4, 12, 13 and 17 respectively, followed by seven epochs without improved validation fitness.

Training losses decreased, but validation scores fluctuated and did not improve consistently with further training. Saving the best checkpoint avoided simply taking the final epoch.

Comparing the two baselines, augmentation improved validation mAP50–95 by approximately 3.46 percentage points. The learning-rate and regularisation variants provided smaller additional gains. The stronger candidate changes both weight decay and augmentation strength, so its improvement cannot be attributed to weight decay alone.

`tuned_regularisation.pt` was selected using the highest validation mAP50–95. Its advantage over `tuned_lower_lr` was approximately 0.012 percentage points. Each candidate used one training seed; this small difference is not evidence of statistical significance.

The selected file is registered in the [checkpoint manifest](../../weights/yolo26/manifest.json), which records checksums. The notebook defaults to loading saved weights; training requires explicit activation.

### Suppression and evaluation conventions

The prediction calls leave `nms` unset and supply IoU 0.70. The documented Ultralytics default uses the one-to-many detection path with NMS; `nms=False` selects the available NMS-free path. This experiment did not explicitly request `nms=False`, so it should not be described as a benchmark of NMS-free inference.

The recorded validation inference time for the selected candidate is approximately 1.30 milliseconds per image. This excludes other application costs and is not an end-to-end FPS benchmark.

Test predictions and scores were inspected during earlier development. This prior exposure is disclosed: reannotation and regrouping do not make previously inspected footage a completely fresh blind test. Final candidate selection remained validation-based.

## Test results and analytics

### Native experiment benchmarks

The [native Ultralytics benchmark table](../../results/yolo26/final_benchmarks.csv) reports evaluation on the same 150 test frames containing 467 annotated logos.

| Candidate | Test mAP50 | Test mAP50–95 | Curve-selected F1 |
|---|---:|---:|---:|
| `baseline_no_aug` | 25.84% | 13.60% | 32.12% |
| `baseline_aug` | 28.28% | 14.98% | 37.38% |
| `tuned_lower_lr` | 34.03% | 18.84% | 40.11% |
| **`tuned_regularisation`** | **34.81%** | **18.96%** | **40.86%** |

The selected model also scored highest on test mAP50–95, but this was not used to replace the validation selection. The gap between mAP50 and mAP50–95 indicates difficulty meeting stricter localisation requirements.

### Common evaluation for group comparison

The shared evaluator uses pycocotools 2.0.11 for COCO AP with a maximum of 100 detections per image. Prediction generation uses a score floor of 0.001 and allows up to 300 candidates per image.

Fixed-threshold metrics use confidence ≥ 0.25 and matching IoU ≥ 0.50. Predictions are processed in descending confidence order and matched to the highest-IoU unused target.

The [common CPU reference](../../results/yolo26/shared_cpu.csv) gives:

| AP50 | AP50–95 | Precision | Recall | F1 | TP | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 34.38% | 19.00% | 44.22% | 36.83% | 40.19% | 172 | 217 | 295 |

The [common GPU reference](../../results/yolo26/shared_gpu.csv) gives AP50 34.37%, AP50–95 19.00% and F1 40.37%, with 173 true positives, 217 false positives and 294 false negatives. The two paths record the same checkpoint identity. Numerical differences near thresholds can affect individual matches.

The common evaluator should be used consistently for cross-architecture comparison. Its AP values should not be mixed with native Ultralytics values. Curve-selected F1 also differs from F1 measured at the fixed 0.25 threshold.

### Successful detection and failure analysis

The [common per-frame analytics](../../results/yolo26/evaluation/frame_analytics.csv) include both successful and challenging frames.

| Original frame | Ground-truth logos | Predictions at confidence ≥ 0.25 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| `img_27932b7a1abf` | 3 | 3 | 3 | 0 | 0 |
| `img_47219298ed8b` | 21 | 12 | 4 | 8 | 17 |

In `img_27932b7a1abf`, all three retained predictions matched. Their CPU confidence scores were approximately 0.732, 0.731 and 0.720. One box extended from approximately (176.73, 72.80) to (196.16, 113.96), giving width 19.44 pixels, height 41.16 pixels and centre (186.44, 93.38) in the 512 × 512 export.

The second frame illustrates a failure: only four of 21 annotated logos were matched, while eight predictions were false positives. Dense instances, small objects, blur, occlusion and annotation ambiguity are plausible contributors, but the counts alone do not establish the cause of each error.

The aggregate results show useful detection capability alongside substantial missed instances and false alarms. Successful-looking examples cannot substitute for evaluation across all test frames.

### Evaluation issue and limitations

During earlier development, predicting on the full image list exceeded the NMS time limit and produced incomplete detections. The notebook was corrected to process images individually, monitor timeouts and verify frame coverage. Those incomplete metrics were discarded.

The shared pipeline additionally records dataset, manifest and checkpoint identities to prevent stale exports being combined. The current common CPU export covers all 150 test frames, including empty detections.

Limitations include one seed per candidate, a small search space, annotation uncertainty, the stretched export and prior test exposure. Grouping by video reduces within-video leakage but does not rule out repeated footage across different recordings. Historical YOLO11 results use different labels and are excluded from a controlled architecture claim.

## References and figures

Primary sources:

- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)
- [Training, scheduling and early stopping](https://docs.ultralytics.com/modes/train/)
- [Augmentation configuration](https://docs.ultralytics.com/usage/cfg/)
- [YOLO26 detection-head and suppression behaviour](https://docs.ultralytics.com/guides/end2end-detection/)
- [COCO evaluation implementation](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
- ARI3129 project specification.
- [Dataset provenance and reproduction guide](../pipeline.md).

Suggested figure captions for final-checkpoint previews:

1. **Successful detection:** frame `img_27932b7a1abf`, showing three matched predictions and no false positives or missed instances at confidence 0.25 and matching IoU 0.50.
2. **Challenging detection:** frame `img_47219298ed8b`, showing four matches, eight false positives and 17 missed instances.

Prediction figures must use the final registered checkpoint and identify the original dataset as their source. Development-subset images should remain labelled as historical examples.

For handover, retain the shared manifest, configuration, selected checkpoint and checksum manifest, benchmark CSVs, per-epoch histories, environment snapshot and detection exports. Original run folders should retain `args.yaml`, `results.csv` and resumable state where available. The committed search configuration and checkpoint manifest record the published experiment definitions and selected model.

All group members must use the same frozen partitions and shared evaluator. AI prompts, responses, verification records and personal reflection belong in my named sections of the [separate AI journal](../ai-journal.md).