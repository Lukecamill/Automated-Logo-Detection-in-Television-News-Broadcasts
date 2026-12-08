# Shared dataset record

Person 1 maintains this record. Do not upload raw frames or dataset exports to Git.

Group 9 froze [LogoSpotter-G9 v5](https://universe.roboflow.com/acv-workspace/logospotter-g9/dataset/5) for the shared experiments. The grouped dataset contains 1,499 frames, 6,339 `Logo` instances and 180 background frames. Roboflow applied EXIF auto-orientation and resized images to 512 × 512 using stretch, with no export-time augmentation. Record model-specific augmentation with each training run and apply it only to training data. Luke's YOLO11 settings are in the [final training configuration](../notebooks/yolo11_results/final_20261208T120646574728Z/train-2/args.yaml).

The source inventory listed 1,500 frames. The team omitted `img_f8ba3fe87085.jpg` after Roboflow reportedly raised a duplication error during upload. The matching duplicate remains unverified.

## Shared partitions

- The [direct Roboflow v5 export](../notebooks/LogoSpotter-G9-5/) is the source reference.
- The [source-video-grouped v5 dataset](../notebooks/yolo11_results/final_20261208T120646574728Z/shared_dataset/) is the copy Luke used for training and evaluation. Use its existing partitions for shared EDA and all final detector training and evaluation.

Both copies contain the same images and labels, with 1,049 training, 300 validation and 150 test frames each. Partition assignments differ for 686 frames, and the two test sets share 14 frames. The grouped copy has zero source-video overlap across partitions. Use validation data for model selection and reserve the test set for final evaluation.

The [authoritative split manifest](../notebooks/yolo11_results/final_20261208T120646574728Z/shared_split_manifest.csv) has one row per frame and columns `filename`, `original_filename`, `split` and `video_source`. The `split` values are `train`, `val` and `test`. Preserve these assignments when preparing data for any detector.

## Source metadata

For EDA, join the manifest's `original_filename` column to the `frame` column in the [original metadata CSV in Drive](https://drive.google.com/file/d/1VzMAwa0aln1q4VBMW-stfWclsk41-Vyd/view). The CSV contains `frame`, `video_source`, `timestamp`, `broadcaster` and `region`. All 1,499 manifest entries matched. Use the metadata to review broadcaster, region and logo-presence distributions across the existing splits.

## Dataset paths

From the repository root, the grouped dataset is at `notebooks/yolo11_results/final_20261208T120646574728Z/shared_dataset/`. Resolve that path against your own checkout and set it as the dataset root in your detector configuration. The directories below are relative to that dataset root.

| Split | Images | Labels |
| --- | --- | --- |
| `train` | `train/images` | `train/labels` |
| `val` | `val/images` | `val/labels` |
| `test` | `test/images` | `test/labels` |

The archived [data.yaml](../notebooks/yolo11_results/final_20261208T120646574728Z/shared_dataset/data.yaml) and [resolved_data.yaml](../notebooks/yolo11_results/final_20261208T120646574728Z/resolved_data.yaml) contain absolute paths from Luke's machine. If your framework needs a YAML file, use a local config with `path` set to the absolute dataset root in your checkout, `train`, `val` and `test` set to the image directories above, and class ID `0` mapped to `Logo`. Keep the archived YAML files as run records.

## Annotation review

Before release, verify every allocated frame is reviewed, null frames are explicitly marked, only `Logo` is used, boxes are valid and tightly fitted to visible logos, and digital overlays are excluded. Check for duplicates and record review findings and corrections.
