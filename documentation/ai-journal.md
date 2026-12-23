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

**Date** — 22 December 2026  
**Tool** — ChatGPT/Codex  
**Purpose** - Assistance with implementing and debugging my YOLO26 notebook.

I used ChatGPT/Codex to help structure the notebook, connect to Roboflow, implement dataset checks and explain training and evaluation outputs. My requests included asking how to connect to Roboflow, resolve dataset-version errors and interpret the trial results.

The assistance helped identify several issues: placeholder dataset paths and project IDs, missing dataset versions, polygon labels where bounding boxes were expected, and a dataset version without validation images. I made the annotation corrections manually in Roboflow and reran the checks.

Some guidance required refinement. For example, plain filename searches returned unrelated images until the explicit filename: filter was used. This demonstrated the importance of checking suggestions against actual application behaviour.

AI assistance was used for programming and explanation during this work, rather than generating the corrected annotations, all annotations where done manually (one at a time). I entered my API key privately through a password prompt. The earlier use of AI in annotation cleanup should also be documented separately and accurately.


### Kurt Abela · EDA & Faster R-CNN

**Date** — 22 December 2026  
**Tool** — ChatGPT/Codex  
**Purpose** — Help with writing and understanding code for the exploratory data analysis (EDA) and Faster R-CNN notebooks, and interpreting their results.

I used ChatGPT and Codex to help write and understand the code for loading the annotated dataset, analysing logo sizes and distributions, and preparing the data for Faster R-CNN. I also used AI to interpret the training and validation results, including why the epoch with the lowest training loss did not necessarily give the best validation score.

I verified the bounding-box conversion by sampling frames and visually checking that the boxes lined up with the images. I also used a second LLM to review parts of the code and flag issues for me to check. The visual check was especially important because the code could run successfully even if the boxes were drawn in the wrong places.

AI helped me understand the concepts, develop the code, and interpret the outputs. I carried out the visual checks of the sampled images and boxes myself.


**Training performance during earlier v5 development · ChatGPT and Codex**

Original prompt excerpts

> Give me a prompt for CODEX to, without changing the functionality of the code or what it outputs, REVIEW ALL the code up till this point, and make sure it UTILISES my hardware to the maximum, and optimises in a way that the 42minutes 3-epoch training time is reduced.

> Is there any way to optimise my GPU workload? or should I move the training to google Colab CUDA, is it better than my machine.

**Response summary.** On my MacBook Air M3 using MPS, PyTorch 2.15.0 and TorchVision 0.29.2, Codex measured about 0.811 training batches per second. The forward pass, backpropagation and optimiser step took about 1.17 seconds per batch, compared with about 9 ms for image loading and decoding and 4 ms for device transfers. Model computation was the main bottleneck. Three epochs were projected to take 32.4 minutes before validation. Codex kept the original training loop because the alternatives showed no reliable improvement. It optimised validation transfers while preserving the predictions and evaluation metrics. The paired measurements lowered the projected combined training and validation time from about 40.2 to 37.2 minutes. Repeated timings varied enough that the full difference could not confidently be attributed to the change.

I reviewed the timings and completed the four-epoch v5 run on my MacBook. The benchmark helped me decide to ask Jake Desira to run the revised v3 training on his CUDA machine. He ran the training, and I evaluated the validation-selected checkpoint on the held-out test set and analysed the results. [Earlier v5 run record](https://github.com/Lukecamill/Automated-Logo-Detection-in-Television-News-Broadcasts/blob/d6a7509f66ae75252303fed4f9f11f2abcf428ad/archive/pre-reannotation/README.md#faster-r-cnn-baseline)

**Follow-up on 23 December 2026 · OpenAI Codex**

Prompt excerpts

> Finish my Faster R-CNN contribution to ARI3129 LogoSpotter-G9. I’m Kurt Abela. Jake Desira ran the latest training and published the validation-selected checkpoint. My remaining work is to evaluate that model on the held-out test set, explain the results, and update my notebook and report.
>
> Preserve the shared splits, evaluator settings and checkpoint. Keep the test set for final evaluation. Do not retrain or tune thresholds on it.

The full request also specified the branch and checkpoint, export checks, error analysis, annotation and training attribution, the report build and a local commit for review.

Codex verified the manifest checksum for Jake's published file and matched the saved epoch to the 13-epoch validation history. It ran the shared evaluation-only path on CPU for all 150 held-out frames. It checked the filename coverage and agreed counts across the four exports, used the shared one-to-one matcher to calculate recall by size and inspected selected frames. It reviewed the comparable YOLO26n and SSD exports, updated the notebooks and report, and drafted this record. The assistant used existing annotation files and did not add boxes, retrain or adjust thresholds. [Notebook](../notebooks/2_FasterRCNN_KurtAbela.ipynb) · [Test export](../results/faster_rcnn/evaluation/) · [Report draft](reports/Kurt_Abela.md)

I reviewed the metrics table, inspected the successful and missed detections, and compared the reported outputs with the saved predictions. Codex helped me interpret the findings and explain them more clearly.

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

**SSD follow-up on 22 December 2026**

> if no weights train
>
> if has weight load those weights

Codex assisted with the SSD training cells, validation and checkpoint selection. Following the local baseline run, Codex rechecked epoch 14 on the validation split and drafted the size analysis. It also updated automatic loading and resuming in the three implemented notebooks. Temporary fixtures were used to check Faster R-CNN recovery because Apple MPS was unavailable. The SSD test set was left untouched.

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

Using generative AI throughout this project helped me better understand Faster R-CNN, hyperparameter tuning, early stopping and data augmentation. It also saved me time when organising the repository, writing code and interpreting experimental results.

I was particularly surprised by how computationally expensive training Faster R-CNN was on my own hardware. After assessing the training times on my MacBook Air M3, I decided that training the revised model on Jake's more capable CUDA hardware would allow us to complete more epochs in less time.

I had to use my own judgement when AI initially recommended proceeding without data augmentation. Following the in-class session and experimentation with our dataset, I recognised that augmentation could be beneficial. The published Faster R-CNN baseline used no added augmentation. This encouraged me to question recommendations and consider their suitability for our specific dataset.

Overall, the project increased my confidence in using generative AI for academic work. I would use it in a similar manner in future projects, while continuing to verify its recommendations against practical results and my own understanding.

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
