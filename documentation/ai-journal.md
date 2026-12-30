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

The repository session started with the assignment brief, group work allocation and Git history. Codex compared the local notebooks and export with the upstream branch, checked public dataset access, matched source metadata to the grouped manifest, and checked image and checkpoint identities. The session then introduced shared settings and verification commands. That initial check used existing YOLO26n weights on CPU and GPU. Later sessions covered training, validation and test evaluation.

On 23 December we adopted CPU inference for the shared comparison so that contributors could repeat it without a dedicated GPU. Codex updated the configuration and reran SSD on the 150 test frames using the saved epoch 28 weights. YOLO26n and Faster R-CNN already had CPU exports. Codex checked the three sets of saved predictions against their published scores. The earlier GPU checks remain useful for explaining small differences near a confidence threshold.

### Tristin Bezzina · RF-DETR and comparative analysis

I used ChatGPT and Codex together throughout the implementation, experimentation and evaluation of RF-DETR. Initially, I used ChatGPT to develop an understanding of the models' architecture and training mechanism, allowing me to identify the modifications required for the logo detection task before proceeding with the implementation.

I adopted an iterative approach in which I used ChatGPT as a colleague to discuss potential approaches, challenge my interpretations and investigate alternative explanations. Once a methodology was agreed upon, I refined the prompts through further discussion before providing them to Codex for implementation. The implementation was divided into stages, allowing me to understand and review each stage before proceeding to the next.

Following each training experiment, I examined the results and discussed my interpretations with ChatGPT. These discussions helped identify weaknesses in the trained models and formulate further experiments supported by the observed validation results.

I applied a similar approach to the comparative analysis, using ChatGPT to understand the implications of the EDA findings and discuss which comparisons would be meaningful across the five detectors. The resulting methodology was then provided to Codex for implementation, using the existing evaluation outputs and shared scoring framework.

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

**26–27 December 2026 · OpenAI Codex · Git workflow and model verification**

> lets do it guide me so i understand github more

Codex explained the history shown by Git and created the local branch. I ran the branch, status and log commands in the terminal. One part of the explanation was “The asterisk indicates your active branch.” Seeing the RF-DETR commits in the log illustrated why the current branch and the list of all branches are different.

Codex installed the dependencies, implemented the RetinaNet training and analysis code, drafted documentation, started the MPS baseline and reported “The first real GPU update worked. RetinaNet processed one frame with two logos and one empty frame, produced a finite loss of 0.743, and changed its classifier weights.” The [tests](../tests/test_retinanet.py) check the one-channel target convention, low-confidence AP example and checkpoint recovery. The [notebook](../notebooks/2_RetinaNet_NathanVella.ipynb) separates initial anchor coverage from validation accuracy. All model inputs came from the existing grouped export.

> stop at epoch 10 which is now and evaluate as it is and then we will run again with a better gpu

Codex proposed “I’ll compare 512, 640 and 768-pixel inference on the same 300 validation frames.” The initial CPU trial on epoch 8 stopped before completion. Epoch 10 scored highest on validation, so Codex compared all three sizes on the Mac GPU with those weights. The [results](../results/retinanet/validation_sizes.csv) justified keeping 512 pixels. It ran fastest and scored slightly higher than 640. Codex then ran the CPU test on the 150 held-out frames.

> check the others aswell how they treated it 

Codex checked the saved settings and training histories. Faster R-CNN had the same batch size and SGD settings. Its training stopped at epoch 13, but epoch 6 had the best validation score. This explained why the model with the highest validation AP50–95 can come from an earlier epoch.

> lets setup early stopping what parameters would be best

The first plan for the follow-up run required all 30 epochs. Codex proposed “I’ll use seven epochs of patience, matching Kurt and Luke.” The revised [run guide](../results/retinanet/README.md) explains when training stops early, when it continues beyond epoch 30 and how to identify the best checkpoint.

**28 December 2026 · OpenAI Codex · Reviewing Jake’s training results**

> jake has ran our model here

Codex retrieved Jake’s commits and reported “His batch-two run peaked at epoch 11 with 14.51% validation AP50–95, then stopped at epoch 18.” It checked both retained checkpoints against their saved histories, updated the [validation table](../results/retinanet/validation_selection.csv) and revised the notebook and report. The Mac model kept its lead on AP50–95 even though Jake’s model had higher AP50. Scoring the same saved CPU predictions again reproduced the original results. Codex also helped draft my reflection from my comments about training length and the group’s settings.

### Tristin Bezzina · RF-DETR & comparison between models

**24–27 December 2026 · ChatGPT · Understanding the model before implementation**

> could you help me understand what these query vectors are and where they come from

Through further questioning, ChatGPT helped me understand how RF-DETR uses object queries, attention mechanisms and separate prediction heads to detect multiple objects within an image. This allowed me to understand which architectural components needed to be adapted for single-class logo detection and which pre-trained components could be retained. The classification-head adaptation was subsequently verified through tensor comparisons in the [RF-DETR notebook](../notebooks/2_RFDETR_TristinBezzina.ipynb).

**ChatGPT and Codex · Establishing a justified baseline configuration**

> before proceeding with baseline training, I want to understand the reasoning behind the selected hyper-parameter values. Since the baseline will serve as the reference against which subsequent experiments are compared its configuration should not be selected arbitrarily. investigate the recommended training settings provided by the authors of RF-DETR compare them with our proposed configuration and explain which settings should be retained or modified given the characteristics of our dataset so that you give me ideas and not just solutions

I questioned the initially proposed training configuration because the choice of several hyper-parameters was not sufficiently justified. Through further discussion, Codex inspected the default training configuration defined internally within the installed RF-DETR API and compared it with the recommendations provided by the model's authors. This helped me understand which parameters were inherited from the original implementation and which were explicitly modified for our task.

Following this investigation, I revised the encoder learning rate, learning-rate scheduler, warmup and maximum number of epochs. The documented fine-tuning settings provided a justified baseline from which subsequent experimental modifications could be investigated.

**27 December 2026 · ChatGPT and Codex · Designing a targeted experiment**

> implement the 640 × 640 resolution experiment while keeping all other baseline training settings unchanged wherever possible. document the architectural motivation, the validation evidence supporting this modification, and the expected improvements in small-logo recall and localisation.

The baseline validation analysis identified considerably lower recall for small logos than for larger logos. Following discussions about the model's patch-based architecture, I investigated whether increasing the input resolution could improve their detection. Codex implemented the experiment using the original pretrained weights and otherwise unchanged training settings.

The validation results showed that small-logo recall increased from 37.54% to 46.08%, while AP50–95 remained relatively unchanged. This demonstrated that an experimentally justified modification can improve a particular weakness without necessarily improving overall detection performance.

**27 December 2026 · ChatGPT and Codex · Questioning hard-negative sampling**

> increase how frequently these verified examples are sampled during training - or can we just increase their weight?

Following an increase in false positives i discussed whether the model could benefit from additional exposure to challenging negative examples codex investigated RF-DETR's support for custom sampling and assisted in identifying candidate training frames for inspection.

Further discussion and visual inspection revealed inconsistent treatment of certain official and institutional emblems in the existing annotations. I therefore decided not to proceed with hard-negative sampling, as increasing the frequency of inconsistently annotated images could reinforce contradictory training signals. No sampler was implemented and the annotations remained unchanged.

**27 December 2026 · ChatGPT and Codex · Comparative analysis methodology**

> rather than comparing the detectors solely through their overall evaluation metrics,  would like to investigate how their performance varies according to the characteristics identified through the EDA, particularly logo size and the number of logos present within a frame i also want to investigate differences in false positives and bounding-box localisation given the existing evaluation artifects, discuss whether these comparisons can be conducted consistently across all five detectors and what limitations should be considered when interpreting the results.

ChatGPT helped me understand how the existing evaluation artifects could be used for a more detailed comparison. Through further discussion, I developed a prompt instructing Codex to investigate the available predictions, EDA findings, evaluation framework and assignment requirements before implementing the analysis.

The resulting [comparison notebook](../notebooks/3_results_comparison.ipynb) evaluates performance according to logo size, scene density, localisation and false positives, alongside the overall metrics. I reviewed the reported findings and discussed their interpretation, distinguishing observed performance differences from possible architectural explanations. The analysis reused the saved predictions without additional training, inference or test-set tuning.


### Jake Desira · SSD

**Annotation review · ChatGPT**

I drew the boxes for my 300 frames manually in Roboflow. When a mark was unclear, we first discussed it as a group. If we could not agree, I sent ChatGPT a screenshot, identified the mark and asked how the tutor’s criteria applied. This is a summary of the exchange. I do not have a verbatim prompt here.

ChatGPT gave reasons for including or excluding the mark. We discussed that reasoning against the rules and used it to help decide whether the mark qualified. I understood the restriction on AI-assisted annotation to mean that I had to do the annotation work myself. The distinction matters because, although I drew the boxes, the discussion involved decisions about specific marks. Sharing screenshots also meant that unrelated details of the broadcast could be visible to the service.

**21 December 2026 · OpenAI Codex · Making notebook runs repeatable**

> make sure the notebook output and input now are mapped in the appropriate paths so that it doesnt break the structure again

Codex connected the notebooks to the shared configuration and separated temporary runs, registered weights and saved results. I checked the workflow by repeating YOLO26n inference with the same weights. The [CPU](../results/yolo26/shared_cpu.csv) and [GPU](../results/yolo26/shared_gpu.csv) scores agreed on AP50–95 to two decimal places. One detection crossed the 0.25 confidence threshold on GPU. Recording the device helped explain the difference in counts.

**22 December 2026 · OpenAI Codex · Testing default boxes**

Codex suggested, “I would particularly like to explore customised default boxes because that gives your implementation an experimental justification directly informed by the EDA.”

> im not sure what you mean here as i dont know what eda notebook does. also dont know what you mean customised default boxes.

Codex explained that SSD begins with boxes of several shapes and sizes at each feature-map location. It suggested checking their overlap with small logos before changing them. The [SSD notebook](../notebooks/2_SSD_JakeDesira.ipynb) showed that 1,172 training logos had a side below ten pixels at SSD300 resolution. Smaller boxes improved the initial overlap, but validation showed only five extra small matches and 51 fewer larger matches. I kept the original boxes for the augmentation experiment.

**22 December 2026 · OpenAI Codex · Reusing trained weights**

> if no weights train
>
> if has weight load those weights

Codex initially proposed four modes for loading, training, resuming and disabling training. I questioned the extra controls. We simplified the ordinary workflow to load a matching completed experiment, resume an interrupted one or train if neither exists. The notebook loaded the [saved colour augmentation model](../weights/ssd/manifest.json) from epoch 28. Checking which experiment a weight file belongs to was useful because I had five SSD variants.

**22 December 2026 · OpenAI Codex · Running experiments and interpreting results**

> go ahead do this create them in my running notebook and run them please

Codex added and ran the lower-learning-rate and higher-resolution experiments. It also helped write the evaluation cells and analyse missed detections. Its explanation highlighted the low recall for small logos. I checked the [test breakdown](../results/ssd/evaluation/recall_by_size.csv). SSD found 20 of 189 smaller logos and 135 of 278 larger ones. I recorded the ten-pixel definition alongside the figures because the EDA groups logos by area.

**23 December 2026 · OpenAI Codex · Choosing a common test device**

> id keep the cpu as primary since the other will be running it on ther mac

Codex initially suggested comparing the models on my RTX 3090. I wanted the others to be able to repeat the evaluation on their Macs. Codex explained that MPS uses the Mac’s GPU and helped separate the test device from the training device. The [SSD CPU run](../results/ssd/evaluation/comparison_metrics.csv) and the [earlier GPU run](../results/ssd/shared_gpu.csv) used the same weights. Both gave 155 matches, 270 false positives and 312 misses. Their AP scores agreed to two decimal places.

**23 December 2026 · OpenAI Codex · Drafting my report and journal**

> whats left is now to populate the report and the ai journal

Codex used the project brief, my notebook, the training histories and the saved test results to draft my SSD section and journal entries. I supplied my account of annotation and my experience of using AI. The first attempt also changed other contributors’ report files. I clarified the scope and those edits were reversed. This was another instance where an assumption about what I wanted created extra work.

## 5. Improvements, Errors and Contributions

- **Dataset identity.** The configuration in an earlier download referred to a former project name. The supplied workspace address opened a sign-in page for an anonymous visitor. The public Universe page and image browser exposed version 3. Codex flagged a difference between the original v3 class name (`LogoSpotter`) and the name required by the brief (`Logo`). We renamed the class in Roboflow. The grouped dataset already used `Logo` for ID 0. Codex rechecked the dataset fingerprint and re-scored all five saved prediction exports. The scores were unchanged.
- **Missing frame.** Earlier notes described a possible duplicate. Comparing the original files established that two different C-Span filenames had identical contents. Counting files alone would have left the discrepancy unresolved.
- **Scope correction.** The assistant initially proposed filling in the SSD notebook. Jake clarified that the outline should remain. This distinction matters because each student is responsible for their own model.
- **Checking an AI-generated implementation.** During testing the first device label came from the model wrapper and incorrectly described a GPU run as CPU. The evaluator was changed to read the active inference device. A rerun confirmed the device label and exposed one confidence value crossing the threshold between CPU and GPU.

**Tristin Bezzina · RF-DETR and comparative analysis**
- **Justification of the baseline configuration.** The initially proposed training configuration included several hyper-parameter values that were not sufficiently justified. I questioned these choices and requested further investigation of RF-DETR's internal training defaults and official fine-tuning recommendations. This resulted in a baseline configuration grounded in the model's documented settings rather than arbitrarily selected values.

- **Checkpoint metadata verification.** The initial implementation assumed that `checkpoint_best_total.pth` contained the epoch number associated with the selected model. When reviewing the implementation, I questioned where this information originated. Further investigation revealed that RF-DETR removes the epoch key when producing the final inference checkpoint. The implementation was corrected to retrieve the epoch from the corresponding EMA checkpoint and verify it against the recorded validation results. Regression tests were added to check the corrected behaviour.

- **Reconsidering an experimental modification.** Hard-negative sampling was initially proposed to address the increase in false positives. However, further investigation and visual inspection revealed inconsistencies in the existing annotations. I therefore decided not to proceed with this experiment, as it could reinforce contradictory training signals. This demonstrated the importance of examining the assumptions behind a suggested modification before implementing it.

- **Consistency of the comparative evaluation.** During the comparative analysis, different YOLO26n evaluation exports were identified. Its native Ultralytics results and GPU evaluation differed from the shared CPU evaluation results. The comparison was therefore restricted to the verified shared CPU exports for all five detectors, ensuring that the reported differences were based on the same test frames and scoring methodology.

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

Throughout this project, I found generative AI particularly useful when developing my understanding of the RetinaNet architecture and the reasoning behind different training parameters. It also helped me become more familiar with GitHub, particularly when working with branches and contributing to a shared repository without interfering with other group members' work.

One aspect that surprised me was that training a model for more epochs did not necessarily result in better performance. I initially expected the longer training experiment on more powerful hardware to outperform the model trained on my MacBook Air. However, the original ten-epoch model achieved a slightly higher validation mAP50–95. This helped me understand the importance of early stopping, checkpoint selection and interpreting validation results.

I also found it important to question the recommendations provided by AI. Throughout the implementation, I asked for the training parameters to be justified and compared with the approaches adopted by other group members. At times, the proposed solutions were more complex than necessary, requiring further clarification and simplification. Although this took additional time, it helped me develop a better understanding of the implementation.

Overall, this project has made me more confident in using generative AI as a learning and development tool. I found it particularly useful for understanding unfamiliar concepts, troubleshooting and interpreting experimental results. However, I believe that its use in academic work requires critical thinking and independent verification, particularly when making decisions that influence experimental outcomes.

### Tristin Bezzina

Throughout this project, I found generative AI particularly useful as a means of developing my understanding before proceeding with an implementation. Through questioning and discussion, I was able to understand the RF-DETR architecture, its training mechanism and the reasoning behind different experimental configurations.

Rather than using AI solely to obtain solutions, I found it more beneficial to treat it as a colleague with whom I could discuss ideas and challenge my own interpretations. This was particularly useful when analysing experimental results, as an improvement in one metric did not necessarily indicate an improvement in overall detection performance. These discussions helped me consider alternative explanations and make more informed decisions regarding subsequent experiments.

Using ChatGPT to refine my ideas before providing implementation instructions to Codex also improved my productivity. Dividing the implementation into smaller stages allowed me to understand and review the code progressively rather than receiving a complete implementation with which I was unfamiliar.

However, I found that AI-generated recommendations and implementations still required careful verification. Some suggestions initially appeared reasonable but were not necessarily supported by the characteristics of our dataset or the behaviour of the underlying API. This occasionally required further investigation and repeated clarification, although it also encouraged me to develop a deeper understanding of the problem.

Overall, this experience reinforced my view that generative AI is most beneficial when used to complement one's reasoning rather than replace it. I would adopt a similar approach in future academic projects, using AI to explore ideas, challenge assumptions and assist with implementation while retaining responsibility for the methodological decisions and interpretation of results.

### Jake Desira

Nothing about the AI itself particularly surprised me. I found it useful when I could ask about one part of SSD and check the explanation in my notebook. Comparing the validation results helped me understand why a closer starting box does not guarantee a better prediction.

I lost time when the assistant misunderstood my instructions or overengineered a simple task. I wanted the notebook to load the right weights if they existed and train if they did not. Working through several proposed modes and explaining the same requirement again took longer than it should have.

For academic work, I found it easier to follow the reasoning when we worked through one section at a time. That gave me a chance to question each decision. I can explain why I kept the standard boxes by pointing to what happened in the experiment, even though changing them sounded sensible at first.

## 7. References and List of Resources Used

- [ARI3129 project specifications](ARI3129-project-brief.pdf), pp. 4 and 7.
- [OpenAI Codex](https://openai.com/codex/), repository assistance session of 21 December 2026. [Confirm version, session evidence and scope.]
- [LogoSpotter-G9 v3](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/dataset/3), [grouped manifest](../data/splits/v3.csv) and [evaluation records](../results/yolo26/).
- [Add each other model, tool, source and verification reference actually used.]
