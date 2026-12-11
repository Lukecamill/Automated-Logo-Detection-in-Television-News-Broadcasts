# Shared dataset record

Person 1 maintains this record. The team is manually re-annotating all 1,500 source frames to meet its label quality standard. Keep future raw frames and local exports outside Git.

## Revised dataset

| Notebook setting | What Luke will record after review |
| --- | --- |
| `ROBOFLOW_URL`, `DATASET_VERSION` | Revised public project URL and export version |
| `DATASET_ROOT` | Path to the reviewed, source-video-grouped export |
| `MANIFEST_PATH` | Path to the single frozen split manifest |
| `EXPECTED_SPLIT_COUNTS` | Agreed counts keyed by `train`, `val` and `test` |
| `METADATA_PATH` | Source metadata CSV for split preparation and EDA |
| `ROBOFLOW_WORKSPACE`, `ROBOFLOW_PROJECT` | SDK identifiers, needed only for the optional YOLO11 download |

These values are pending and unset by default. Relative paths in the executable notebooks resolve from the repository root. Start the notebooks there or in the `notebooks/` directory.

Luke can use the optional split-preparation stage in the [YOLO11 notebook](../notebooks/2_YOLO11_Luke.ipynb) after annotation review. Review the proposed group assignment and counts before publishing the frozen manifest. Include the exported `filename`, `original_filename`, `split` and `video_source` columns, with one row per frame and `train`, `val` and `test` as split values. All frames from one source video stay in the same partition. Every notebook uses that single manifest. Run [shared EDA](../notebooks/1_EDA.ipynb) before detector training.

Configure paths to the reviewed export or grouped copy in your own checkout. For grouped YOLO-format data, the root contains `train/images`, `val/images` and `test/images`, each with a matching `labels` directory. Map class ID `0` to `Logo`. Record preprocessing and any training-only augmentation with the experiment.

## Source metadata

For EDA, join the manifest's `original_filename` column to `frame` in the [original metadata CSV](https://drive.google.com/file/d/1VzMAwa0aln1q4VBMW-stfWclsk41-Vyd/view). The CSV contains `frame`, `video_source`, `timestamp`, `broadcaster` and `region`. Use the metadata to review broadcaster, region and logo-presence distributions across the revised splits.

## Annotation review

Before release, verify every allocated frame is reviewed, null frames are explicitly marked, only `Logo` is used, boxes are valid and tightly fitted to visible logos, and digital overlays are excluded. Check for duplicates and record review findings and corrections.

## Historical data

The original Roboflow exports and grouped v5 split remain under `notebooks/`. Their locations and the metadata coverage findings are documented in the [pre-reannotation archive](../archive/pre-reannotation/README.md#dataset-exports-and-grouped-partitions). The grouped v5 counts of 1,049 training, 300 validation and 150 test frames are historical.
