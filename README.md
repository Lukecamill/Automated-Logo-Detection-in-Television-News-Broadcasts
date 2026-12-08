# Automated-Logo-Detection-in-Television-News-Broadcasts

LogoSpotter — ARI3129

Automated, single-class logo detection in television news footage.

## Team

Five members, as agreed with the professor. Team accounts: @Lukecamill, @nathanvella019, @Tristin28, @JakeDesira, @kurtabela06. Confirm the Person 2–5 mapping before replacing their labels.

| Member | Shared responsibility | Individual detector |
| --- | --- | --- |
| Person 1 | Dataset preparation, Roboflow, splits and annotation quality | YOLO11 |
| Person 2 | Exploratory data analysis | Faster R-CNN |
| Person 3 | Shared evaluation and detection analytics | RetinaNet |
| Person 4 | Model comparison | RF-DETR |
| Person 5 | Documentation and repository organisation | SSD |

Every member manually annotates their allocated 300 images, trains and evaluates their own detector, and contributes to the technical report and AI usage journal.

## Repository

- `notebooks/1_EDA.ipynb`: shared dataset analysis.
- `notebooks/2_<Architecture>_<StudentName>.ipynb`: one detector notebook per member. Rename `PersonN` to your name before starting.
- `notebooks/3_results_comparison.ipynb`: shared model comparison.
- `data/README.md`: dataset access, version and partition records.
- `configs/`: reproducible experiment configurations.
- `results/`: small metrics files and plots, organised by detector.
- `reports/`: report contributions and individual AI journal entries.
- `CONTRIBUTING.md`: group workflow.

## Dataset

The public dataset source is [LogoSpotter-G9 v5 on Roboflow](https://universe.roboflow.com/acv-workspace/logospotter-g9/dataset/5). The detection class is `Logo`.

Use the [source-video-grouped v5 dataset](notebooks/yolo11_results/final_20261208T120646574728Z/shared_dataset/) and its [split manifest](notebooks/yolo11_results/final_20261208T120646574728Z/shared_split_manifest.csv) for shared EDA and all final detector training and evaluation. Use the same 1,049 training, 300 validation and 150 test frames across all detectors. The [direct Roboflow export](notebooks/LogoSpotter-G9-5/) is a source reference with different partition assignments.

Annotations are manual. Exclude digital broadcast overlays; retain null frames as background examples. Apply augmentation only to training data.

## Getting started

1. Accept the repository collaborator invitation.
2. Clone the repository and create a branch for your work; see `CONTRIBUTING.md`.
3. Create a Python environment and install the notebook tools:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   jupyter lab
   ```

4. Install your detector's dependencies in your own environment and record their exact versions with your experiment. Model frameworks are not installed by the shared requirements file.
5. Set your dataset root to the grouped v5 copy in this checkout. See the [dataset record](data/README.md) for paths and metadata.
6. Run notebooks from top to bottom and record the actual results.

## Reproducibility

Record the dataset version, split manifest, seed, pretrained weights, model size, software versions, hardware, image resolution, preprocessing, augmentation and training configuration for every experiment. Use validation data for model selection and the held-out test set for final comparison. Save metrics and small plots under `results/<detector>/`; keep datasets and model checkpoints outside Git.

## Submission

Deadline in the supplied brief: 11 January 2027. Group deliverables: a technical report (maximum 20 pages), AI usage journal (maximum 10 pages), public Roboflow dataset and public GitHub repository.

Luke completed the final 30-epoch YOLO11 training run and evaluated its best checkpoint on the 150-frame grouped test set. The run was committed on `main` as `a58aa392de102a672af74225faea9c27c407d8a2` (`final YOLO run`). See the [results record](results/README.md) for the final metrics and checkpoint retrieval details.
