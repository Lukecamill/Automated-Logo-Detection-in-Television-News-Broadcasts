# Generative AI usage journal

**ARI3129 · Group 9 · Working draft**

This journal accompanies the technical report as a separate PDF. The [brief](ARI3129-project-brief.pdf) limits the whole journal to 10 pages including references. One possible allocation is one page each for Sections 1–3, three for the prompt records, one for Section 5, two for individual reflections and one for references. Sections 1 and 2 have an explicit maximum of one page each. Remove instructions and empty prompts before submission.

## 1. Introduction

The group is documenting how generative AI was used in the logo detection project. One recorded use was OpenAI Codex for repository organisation, repeatable experiment setup, checks of the available data and drafting documentation. These tasks involve reconciling several notebooks with configuration files and recorded runs. A coding assistant can identify inconsistent paths and suggest checks that each member can repeat.

[Each member should confirm the tools and versions actually used, the reasons for choosing them, dates and the boundaries of that use. Include any earlier planning conversations. Do not attribute one member's use to every student.]

## 2. Ethical Considerations

The assignment requires manual annotation in Roboflow. The repository checks read existing files and count labels. File checks cannot determine whether a person inspected a frame, whether an empty label was intentional or whether a visible mark qualifies as a physical logo. Those judgements remain with the annotators. Each member should document how they respected the manual annotation requirement.

News frames may contain recognisable people and sensitive events. Use only material required for the task, avoid sending frames to unrelated services, and remove credentials, unrelated personal details and private paths from evidence. Check screenshots before publication. Review permissions and credit the original dataset and third-party work.

The imbalance between broadcasters and the prevalence of small logos could distort conclusions. A fluent AI-generated summary could ignore the absence of three broadcasters from the held-out test set. Check statements about generalisation against the actual split. Acknowledge generated code and drafting assistance, verify claims against source files, and keep personal reflections in the author's own words.

## 3. Methodology

The repository session started with the assignment brief, group work allocation and Git history. Codex compared the local notebooks and export with the upstream branch, checked public dataset access, matched source metadata to the grouped manifest, and checked image and checkpoint identities. The session then introduced shared settings and verification commands. Existing YOLO26 weights were used for inference on both CPU and GPU. No new training or automated annotation was performed in this session.

[Describe the rest of the group's sequence of tools. Identify which suggestions were accepted, independently tested, changed or rejected. Include the relevant commits, tests and reviewers.]

## 4. Prompts and Responses by Student

Record one or more noteworthy exchanges per student. Quote the actual prompt and response or include a legible, redacted screenshot. Explain the effect on your own work and the check you performed. If there was no use, record that truthfully.

### Luke Camilleri · YOLO26n

Date: 22 December 2026
Tool: ChatGPT/Codex
Purpose: Assistance with implementing and debugging my YOLO26 notebook.

I used ChatGPT/Codex to help structure the notebook, connect to Roboflow, implement dataset checks and explain training and evaluation outputs. My requests included asking how to connect to Roboflow, resolve dataset-version errors and interpret the trial results.

The assistance helped identify several issues: placeholder dataset paths and project IDs, missing dataset versions, polygon labels where bounding boxes were expected, and a dataset version without validation images. I made the annotation corrections manually in Roboflow and reran the checks.

Some guidance required refinement. For example, plain filename searches returned unrelated images until the explicit filename: filter was used. This demonstrated the importance of checking suggestions against actual application behaviour.

AI assistance was used for programming and explanation during this work, rather than generating the corrected annotations, all annotations where done manually (one at a time). I entered my API key privately through a password prompt. The earlier use of AI in annotation cleanup should also be documented separately and accurately.


### Kurt Abela · Faster R-CNN

**22 December 2026 · OpenAI Codex.** Repository assistance for Kurt’s Person 2 contribution. The exchange covered v3 exploratory analysis, Faster R-CNN reproducibility, synthetic verification and report drafting.

**Prompt excerpts from the session**

> Work on Kurt Abela’s Person 2 contribution to LogoSpotter-G9 for ARI3129. Implement Jake’s recommendations for the shared EDA, Faster R-CNN, and Kurt’s report and AI-journal material.

> Do not train or resume any model, take an optimizer step, or run a training smoke test or pilot. Use unit tests, synthetic fixtures, mocked predictions, and fresh-kernel checks.

**Response excerpt from the session**

> The fetched base reproduces the macOS `/var` versus `/private/var` failure. I’ll normalize the recorded path before checking that it stays inside the run directory. The Faster R-CNN manifest has no selected checkpoint, so I’ll verify evaluation with fixtures and leave the v3 metrics pending.

**Changes and checks.** Codex corrected the notebook’s historical EDA captions against the audited v3 counts and replaced the old training example commentary with descriptions based on stored box counts, sizes and filenames. The assistant used existing labels for summaries and checked the shared export with synthetic predictions. No optimizer step, model training or AI annotation review took place. The blurred or occluded example and Kurt’s participation details require human confirmation. [EDA notebook](../notebooks/1_EDA.ipynb) · [Detector notebook](../notebooks/2_FasterRCNN_KurtAbela.ipynb) · [Fixture tests](../tests/test_faster_rcnn.py)

### Nathan Vella · RetinaNet

- **Tool, date and purpose** — [Complete]
- **Prompt and response evidence** — [Add the exchange or screenshot]
- **What changed and how I checked it** — [Complete in your own words]

### Tristin Bezzina · RF-DETR

- **Tool, date and purpose** — [Complete]
- **Prompt and response evidence** — [Add the exchange or screenshot]
- **What changed and how I checked it** — [Complete in your own words]

### Jake Desira · SSD

**Recorded prompt excerpt from the repository session** (21 December 2026)

> make the system a proper pipeline, reproducible, organised

**Response summary for verification.** Codex prepared configuration and checkpoint files, a grouped-data audit, an evaluation command and initial report materials. The scope was narrowed to keep the SSD notebook as an outline and limit changes to existing settings and paths.

**Follow-up prompt excerpt** (21 December 2026)

> make sure the notebook output and input now are mapped in the appropriate paths so that it doesnt break the structure again

Codex added shared paths for all five detectors, ran the EDA notebook on the grouped export and repeated YOLO26n inference on 150 test frames. The regenerated CPU metrics matched the [recorded values](../results/yolo26/shared_cpu.csv). The session also used Codex to draft shared LaTeX sections and assemble the named Markdown contributions. It did not train the remaining detectors or supply personal reflections.

- **Tool, date and purpose** — [Complete]
- **Prompt and response evidence** — [Add the exchange or screenshot]
- **What changed and how I checked it** — [Complete in your own words]

## 5. Improvements, Errors and Contributions

- **Dataset identity.** The configuration in an earlier download referred to a former project name. The supplied workspace address opened a sign-in page for an anonymous visitor. The public Universe page and image browser exposed version 3. The public project still uses the class name `LogoSpotter`. The group needs to review that against the required class name.
- **Missing frame.** Earlier notes described a possible duplicate. Comparing the original files established that two different C-Span filenames had identical contents. Counting files alone would have left the discrepancy unresolved.
- **Scope correction.** The assistant initially proposed filling in the SSD notebook. Jake clarified that the outline should remain. This distinction matters because each student is responsible for their own model.
- **Checking an AI-generated implementation.** During testing the first device label came from the model wrapper and incorrectly described a GPU run as CPU. The evaluator was changed to read the active inference device. A rerun confirmed the device label and exposed one confidence value crossing the threshold between CPU and GPU.

[Add other members' verified examples. State what the tool got wrong and what evidence changed the conclusion.]

## 6. Individual Reflections

### Luke Camilleri

The assistance helped me understand the difference between manual annotations and model predictions, and between validation scores and final test results. I learned that successful execution does not establish that a detector performs well or that the dataset is ready for final evaluation. I remain responsible for reviewing the annotations, understanding the code and verifying the reported results.

Trial run
On 7 December 2026, I completed a three-epoch trial to check the notebook’s workflow from dataset download through training, evaluation and prediction export. Dataset checks passed, training completed and the best checkpoint was saved.

Validation evaluation produced mAP50 of approximately 18.6% and mAP50–95 of 6.5%. At confidence 0.25 and matching IoU 0.5, the detector recorded 83 true positives, 276 false positives and 132 false negatives, giving precision of 23.1%, recall of 38.6% and F1 of 28.9%.

Inspection of predictions revealed incorrect detections and missed logos. The trial confirmed that the implemented workflow runs successfully; it did not establish satisfactory detection performance. These are preliminary validation results from a partial dataset. Final results will require the complete reviewed dataset, agreed shared partitions and evaluation on a held-out test set.

### Kurt Abela

[Kurt to write or confirm in his own words. Reflect on checking the refreshed EDA against the frozen manifest, what the synthetic export established, and which claims still require human review or real test results.]

### Nathan Vella

[Write your own reflection. What did you learn or find surprising? Which use helped most? Where did checking the output take more time than it saved? How has your view of AI in academic work changed?]

### Tristin Bezzina

[Write your own reflection. What did you learn or find surprising? Which use helped most? Where did checking the output take more time than it saved? How has your view of AI in academic work changed?]

### Jake Desira

[Write your own reflection. What did you learn or find surprising? Which use helped most? Where did checking the output take more time than it saved? How has your view of AI in academic work changed?]

## 7. References and List of Resources Used

- [ARI3129 project specifications](ARI3129-project-brief.pdf), pp. 4 and 7.
- [OpenAI Codex](https://openai.com/codex/), repository assistance session of 21 December 2026. [Confirm version, session evidence and scope.]
- [LogoSpotter-G9 v3](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/dataset/3), [grouped manifest](../data/splits/v3.csv) and [evaluation records](../results/yolo26/).
- [Add each other model, tool, source and verification reference actually used.]
