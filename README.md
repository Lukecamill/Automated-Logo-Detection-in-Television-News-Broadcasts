# Automated-Logo-Detection-in-Television-News-Broadcasts

LogoSpotter — ARI3129

Automated, single-class logo detection in television news footage.

## Project pause

The team is manually re-annotating all 1,500 source frames to improve label quality. The [pre-reannotation archive](archive/pre-reannotation/README.md) summarises the baselines and benchmarks and links to the original artifacts. Active notebooks skip dataset access and experiments by default.

## Team

Five members, as agreed with the professor. Confirm the names of Persons 3–5 before renaming their notebooks. Each member manually annotates their assigned 300 source frames, develops one detector, and contributes to the technical report and AI usage journal.

| Member | Shared responsibility | Notebook |
| --- | --- | --- |
| Luke (Person 1) | Coordinate annotation review, freeze the grouped split and publish the dataset record | [YOLO11](notebooks/2_YOLO11_Luke.ipynb) |
| Kurt Abela (Person 2) | Run shared EDA and document dataset findings | [Faster R-CNN](notebooks/2_FasterRCNN_KurtAbela.ipynb) |
| Person 3 | Own shared evaluation, scoring and detection analytics | [RetinaNet](notebooks/2_RetinaNet_Person3.ipynb) |
| Tristin Bezzina | Compare all five detectors and check their results are comparable | [RF-DETR](notebooks/2_RFDETR_Person4.ipynb) |
| Person 5 | Maintain documentation and repository organisation | [SSD](notebooks/2_SSD_Person5.ipynb) |

Team accounts: @Lukecamill, @nathanvella019, @Tristin28, @JakeDesira, @kurtabela06.

## Workflow

1. **Annotate and review.** Each student annotates frames manually. Label physical logos, exclude digital broadcast overlays, and retain reviewed background frames with empty labels.
2. **Freeze one split.** Luke records the revised Roboflow project URL and version, local export layout, source metadata, grouped manifest and split counts. All frames from a source video stay in one partition. [Dataset record](data/README.md)
3. **Run shared EDA.** Kurt updates the checks, tables and plots using the same frozen manifest. [Shared EDA](notebooks/1_EDA.ipynb)
4. **Train one detector per student.** Use the frozen training and validation partitions, apply augmentation only to training data if used, and select the checkpoint on validation. Detector filenames follow `2_<Architecture>_<StudentName>.ipynb`.
5. **Evaluate and compare.** Evaluate all five validation-selected detectors on the same held-out test frames. Person 3 owns scoring and the handoff files. Person 4 owns the final comparison. [Evaluation protocol](results/README.md#shared-detector-evaluation-protocol) · [Comparison notebook](notebooks/3_results_comparison.ipynb)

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

4. Install model-specific packages separately using the [verified environment records](configs/README.md#model-environments).
5. After the freeze, fill in the unset notebook settings from the [dataset record](data/README.md). Start with EDA, then enable the needed detector stages.
6. Run cells in order from the repository root or the `notebooks/` directory. Run All with the default flags displays the pause status without starting the implemented stages.

## Reproducibility

Record the dataset version, split manifest, seed, pretrained weights, model size, software versions, hardware, image resolution, preprocessing, augmentation and training configuration for every experiment. Use validation data for model selection and the held-out test set for final comparison. Save metrics and small plots under `results/<detector>/`; keep datasets and model checkpoints outside Git.

## Submission

Deadline in the supplied brief: 11 January 2027. Group deliverables: a technical report (maximum 20 pages), AI usage journal (maximum 10 pages), public Roboflow dataset and public GitHub repository.

The pre-reannotation results from Luke's completed YOLO11 run and Kurt's Faster R-CNN run are recorded in the [baseline archive](archive/pre-reannotation/README.md). YOLO11 training and test export and Faster R-CNN training, validation and resume await the frozen data. Faster R-CNN final test export and analytics, the three remaining detector outlines, and the shared scoring and comparison workflow still need implementation.
