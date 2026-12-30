# Generative AI usage journal

**ARI3129 · Group 9 · Automated Logo Detection in Television News Broadcasts**

## 1. Introduction

All five of us used OpenAI’s ChatGPT and Codex with GPT-6.3 Astra to develop and compare five detectors for physical logos in television news footage. We chose ChatGPT because we could ask follow-up questions about how each detector worked and challenge our interpretations of the results.

We chose Codex because it could work directly with our notebooks, configuration files and saved predictions. We could ask it to test an explanation, inspect the resulting code and compare the output with an earlier run. Codex also helped draft parts of the technical report and this journal.

## 2. Ethical Considerations

**Annotation decisions.** Each of us manually annotated 300 frames in Roboflow. Deciding whether a mark qualified could be harder than drawing its box. A broadcaster’s logo on a microphone counted, while the same logo added digitally to the corner of the broadcast did not. When we could not agree on a mark, we shared a screenshot with ChatGPT and asked how the criteria applied. The advice informed our discussion of which marks to include. We drew and corrected the boxes ourselves. File checks could identify invalid coordinates, but they could not establish whether we had overlooked a logo.

**Bias and interpretation.** We checked the scope of AI-generated conclusions against the [grouped split](../data/splits/v3.csv). TVMNews and BBC accounted for 86 of the 150 test frames. NetNews, C-Span and France24 had none. A claim about performance across all eleven broadcasters would therefore go beyond our evidence. We also examined recall by logo size because an overall score can hide how often a detector misses small marks.

## 3. Methodology

**Planning and implementation.** We used ChatGPT to discuss the detector architectures, then asked Codex to implement or review specific steps in our notebooks. For example, Tristin first explored how object queries work. He then checked which pretrained layers the model retained when adapting it to one logo class.

**Checking the data.** Codex helped us match the Roboflow export to the original frame metadata. We grouped frames by source recording so that similar shots from the same video stayed together. The [data audit](../pipeline/data.py) checked that each recording appeared in only one partition. The notebooks used the same 1,049 training frames, 300 validation frames and 150 test frames.

**Testing suggestions.** We used validation results to decide which changes to keep. For example, Jake tested smaller SSD default boxes after discussing the distribution of logo sizes. Nathan compared two RetinaNet training runs using the same validation metric. Both decisions depended on the measured results, even when they went against our expectations.

**Comparing detectors.** We used CPU inference for the shared comparison so that everyone could repeat it without a dedicated GPU. Codex helped check the saved weights and predictions. Tristin then used the [comparison notebook](../notebooks/3_results_comparison.ipynb) to examine missed logos, false positives and box alignment across all five detectors using the same test frames and scoring rules.

## 4. Prompts and Responses by Student

We quote excerpts from our prompts and describe how we checked the responses. We label summaries where the original wording was unavailable.

### Luke Camilleri · YOLO26n

**22 December 2026 · ChatGPT and Codex · Roboflow export and notebook checks**

**Prompt summary.** I asked how to connect my notebook to Roboflow, resolve errors when loading a dataset version and interpret the results of my trial run.

**Response and verification.** The tools helped me identify incorrect paths and project IDs, missing versions, polygon labels where the notebook expected boxes and an export without validation images. The original code also assumed a fixed image count and relied on an earlier split manifest. I made the annotation corrections manually in Roboflow, one image at a time, and reran the checks.

Searching for a filename alone returned unrelated images. Using the explicit `filename:` filter located the intended frames. Checking the search results showed me why I needed to test the advice in Roboflow before applying it to the rest of the dataset.

My earlier notes also mention AI assistance during annotation clean-up. They do not identify which individual labels, if any, changed as a result.

**ChatGPT and Codex · Adapting YOLO26n and checking predictions**

I used ChatGPT and Codex to adapt the earlier notebook to YOLO26n, group frames by source video, configure augmentation and compare four training runs. I checked the explanations of early stopping against the training histories and the recorded scores against the saved checkpoints and exports.

When a batch of predictions exceeded the time limit for non-maximum suppression, the export was incomplete. With AI assistance, I changed the notebook to process one image at a time, stop on a timeout and check that every test frame had a result. I discarded the incomplete scores.

### Kurt Abela · Exploratory data analysis and Faster R-CNN

**22 December 2026 · ChatGPT and Codex · Preparing the data**

I asked for help loading annotations, analysing the distribution of logo sizes and preparing the data for Faster R-CNN. I also asked why the lowest training loss could coincide with a poorer validation score. The discussion helped me distinguish how well the detector fitted the training examples from how well it detected logos in unseen frames.

I used a second language model to flag parts of the code for review. I checked the bounding-box conversion myself by overlaying boxes on sample frames. The code could run successfully even when a box appeared in the wrong place.

**ChatGPT and Codex · Training performance on the earlier v5 dataset**

> Give me a prompt for CODEX to, without changing the functionality of the code or what it outputs, REVIEW ALL the code up till this point, and make sure it UTILISES my hardware to the maximum, and optimises in a way that the 42minutes 3-epoch training time is reduced.

> Is there any way to optimise my GPU workload? or should I move the training to google Colab CUDA, is it better than my machine.

On my MacBook Air M3, Codex measured about 1.17 seconds per batch for the forward pass, backpropagation and optimiser step. Loading and decoding took about 9 milliseconds and transfers another 4 milliseconds. Model computation accounted for most of the time.

Codex kept the training loop and changed how validation data moved between devices. The projected time for three epochs including validation fell from 40.2 to 37.2 minutes. Repeated timings varied enough that I could not attribute the entire difference to the change.

I completed the [four-epoch v5 run](https://github.com/Lukecamill/Automated-Logo-Detection-in-Television-News-Broadcasts/blob/d6a7509f66ae75252303fed4f9f11f2abcf428ad/archive/pre-reannotation/README.md#faster-r-cnn-baseline) on my MacBook. The timings helped me decide to ask Jake to train the revised v3 model on his CUDA machine.

**23 December 2026 · Codex · Evaluating the selected checkpoint**

> Finish my Faster R-CNN contribution to ARI3129 LogoSpotter-G9. I’m Kurt Abela. Jake Desira ran the latest training and published the validation-selected checkpoint. My remaining work is to evaluate that model on the held-out test set, explain the results, and update my notebook and report.
>
> Preserve the shared splits, evaluator settings and checkpoint. Keep the test set for final evaluation. Do not retrain or tune thresholds on it.

Codex verified the checkpoint checksum, matched the selected epoch to the 13-epoch validation history and ran CPU evaluation on all 150 test frames. It checked the exported filenames and detection counts, calculated recall by logo size and helped draft my [report contribution](reports/Kurt_Abela.md) and this entry.

I compared the [evaluation results](../results/faster_rcnn/evaluation/) with the saved predictions and inspected examples of successful and missed detections. We kept the selected weights and thresholds fixed throughout the test.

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

The first plan for the follow-up run required all 30 epochs. Codex proposed “I’ll use seven epochs of patience, matching Kurt and Luke.” The [revised settings](../configs/retinanet-search.json) allowed up to 50 epochs, with training set to stop after seven consecutive validation checks without improvement.

**28 December 2026 · OpenAI Codex · Reviewing Jake’s training results**

> jake has ran our model here

Codex retrieved Jake’s commits and reported “His batch-two run peaked at epoch 11 with 14.51% validation AP50–95, then stopped at epoch 18.” It checked both retained checkpoints against their saved histories, updated the [validation table](../results/retinanet/validation_selection.csv) and revised the notebook and report. The Mac model kept its lead on AP50–95 even though Jake’s model had higher AP50. Scoring the same saved CPU predictions again reproduced the original results. Codex also helped draft my reflection from my comments about training length and the group’s settings.

### Tristin Bezzina · RF-DETR and model comparison

**24–27 December 2026 · ChatGPT · Understanding the model before implementation**

> could you help me understand what these query vectors are and where they come from

ChatGPT explained how RF-DETR uses object queries, attention and separate prediction heads to locate and classify objects. This helped me identify which components needed to change for single-class detection. I checked the adaptation of the classification head by comparing tensors in the [RF-DETR notebook](../notebooks/2_RFDETR_TristinBezzina.ipynb).

**ChatGPT and Codex · Choosing baseline settings**

> before proceeding with baseline training, I want to understand the reasoning behind the selected hyper-parameter values. Since the baseline will serve as the reference against which subsequent experiments are compared its configuration should not be selected arbitrarily. investigate the recommended training settings provided by the authors of RF-DETR compare them with our proposed configuration and explain which settings should be retained or modified given the characteristics of our dataset so that you give me ideas and not just solutions

Codex compared the defaults in the installed RF-DETR package with the authors’ fine-tuning recommendations. I could then distinguish the inherited settings from those we had chosen for our dataset. I revised the encoder learning rate, learning-rate schedule, warmup and maximum number of epochs.

**27 December 2026 · ChatGPT and Codex · Designing a targeted experiment**

> implement the 640 × 640 resolution experiment while keeping all other baseline training settings unchanged wherever possible. document the architectural motivation, the validation evidence supporting this modification, and the expected improvements in small-logo recall and localisation.

The baseline missed a larger share of small logos than large ones. After discussing how RF-DETR divides images into patches, I asked Codex to increase the resolution while keeping the initial weights and other training settings fixed. Small-logo recall rose from 37.54% to 46.08% on validation, while overall AP50–95 changed little. The two measures answered different questions about the benefit of higher resolution.

**27 December 2026 · ChatGPT and Codex · Questioning hard-negative sampling**

> increase how frequently these verified examples are sampled during training - or can we just increase their weight?

Codex investigated support for custom sampling and helped identify candidate training frames. On inspection, I found that similar official and institutional emblems had been labelled inconsistently. Showing these images more often could reinforce conflicting examples. I dropped the sampling experiment and left the annotations unchanged.

**27 December 2026 · ChatGPT and Codex · Comparing all five detectors**

> rather than comparing the detectors solely through their overall evaluation metrics,  would like to investigate how their performance varies according to the characteristics identified through the EDA, particularly logo size and the number of logos present within a frame i also want to investigate differences in false positives and bounding-box localisation given the existing evaluation artifects, discuss whether these comparisons can be conducted consistently across all five detectors and what limitations should be considered when interpreting the results.

ChatGPT helped me identify the comparisons supported by the saved predictions. Codex implemented the analysis in the [comparison notebook](../notebooks/3_results_comparison.ipynb). I reviewed performance by logo size and scene density, along with localisation errors and false positives. These results showed where the detectors differed, but could not establish which architectural feature caused a difference.

### Jake Desira · SSD

**ChatGPT · Annotation review**

**Prompt summary.** I drew the boxes for my 300 frames manually in Roboflow. When we could not agree about a mark after discussing it as a group, I sent ChatGPT a screenshot, identified the mark and asked how the tutor’s criteria applied.

ChatGPT gave reasons for including or excluding the mark. We compared its reasoning with the rules and used it to help decide whether that specific mark qualified. I understood the restriction on AI-assisted annotation to mean that I had to draw the boxes myself. The advice still influenced the discussion about what to label.

**21 December 2026 · OpenAI Codex · Making notebook runs repeatable**

> make sure the notebook output and input now are mapped in the appropriate paths so that it doesnt break the structure again

Codex connected the notebooks to the shared configuration and separated temporary runs, registered weights and saved results. I checked the workflow by repeating YOLO26n inference with the same weights. Average precision across IoU thresholds from 0.50 to 0.95 (AP50–95) rounded to 19.00% on both [CPU](../results/yolo26/shared_cpu.csv) and [GPU](../results/yolo26/shared_gpu.csv). Recording the device helped explain why the counts still differed by one detection.


**22 December 2026 · OpenAI Codex · Reusing trained weights**

> if no weights train
>
> if has weight load those weights

Codex initially proposed four modes for loading, training, resuming and disabling training. I questioned the extra controls. We simplified the ordinary workflow to load a matching completed experiment, resume an interrupted one or train if neither exists. The notebook loaded the [saved colour augmentation model](../weights/ssd/manifest.json) from epoch 28. Checking which experiment a weight file belongs to was useful because I had five SSD variants.

**22 December 2026 · OpenAI Codex · Running experiments and interpreting results**

> following the slight improvement observed with data augmentation I would like to investigate whether reducing the learning rate or increasing the input resolution could further improve performance for smaller logos...Implement these as two separate experiments in my existing notebook and run them so I can compare the results

Codex assisted with implementing and running both experiments. I compared their validation results and examined the [test results by logo size](../results/ssd/evaluation/recall_by_size.csv). The selected model achieved a recall of 10.58% for smaller logos and 48.56% for larger logos, supporting my initial concern that small-object detection was a significant limitation of SSD.

**23 December 2026 · OpenAI Codex · Choosing a common test device**

> id keep the cpu as primary since the other will be running it on ther mac

Codex initially suggested comparing the models on my RTX 3090. I wanted the others to be able to repeat the evaluation on their Macs. Codex explained that MPS uses the Mac’s GPU and helped separate the test device from the training device. The [SSD CPU run](../results/ssd/evaluation/comparison_metrics.csv) and the [earlier GPU run](../results/ssd/shared_gpu.csv) used the same weights. Both gave 155 matches, 270 false positives and 312 misses. AP50–95 rounded to 11.34% in both runs.

**23 December 2026 · OpenAI Codex · Drafting my report and journal**

> With the experiments completed, help me draft the technical report and AI journal using the project brief, notebook and recorded results.

I provided my personal experiences and reflections while Codex assisted with structuring the documentation. However, the initial response also modified other members’ contributions. I clarified the intended scope and had those changes reversed, highlighting the importance of providing precise instructions when working within a shared repository.

## 5. Improvements, Errors and Contributions

### Dataset checks

**The missing frame.** We started with 1,500 frames and found 1,499 images in the export. Codex helped compare the files. Two C-Span frames with different filenames had identical contents. Counting files had revealed the discrepancy, but comparing their contents explained it.

**The class name.** Codex flagged that the original v3 export called class 0 `LogoSpotter`, while the brief specified `Logo`. We renamed the class in Roboflow. The grouped dataset already used `Logo` for ID 0, and the boxes stayed the same. Codex checked the dataset fingerprint and scored the five saved prediction exports again. The results were unchanged.

### Errors we caught in generated code

**Device reporting.** The first implementation read the device from the model wrapper and labelled a GPU run as a CPU run. We changed the evaluator to check the device used for inference. With the same YOLO26n weights, the [CPU run](../results/yolo26/shared_cpu.csv) produced 172 true positives and the [GPU run](../results/yolo26/shared_gpu.csv) produced 173. One detection crossed the confidence threshold of 0.25. We used the shared CPU exports for the comparison.

**RF-DETR checkpoint selection.** Codex initially assumed that `checkpoint_best_total.pth` stored the epoch number. Tristin questioned where that number came from. Inspection showed that RF-DETR removed the epoch field when saving the inference file. The revised code reads it from the corresponding exponential moving average checkpoint and checks it against the validation record. The [RF-DETR tests](../tests/test_rfdetr.py) cover this behaviour.

### Decisions we changed after review

**Training choices.** Kurt’s timing measurements showed that faster data loading would have little impact on Faster R-CNN training. Nathan’s longer RetinaNet run reached 14.51% validation AP50–95, just below the original run’s 14.62%. We retained the original checkpoint. Tristin also rejected a proposed sampling change after seeing inconsistent labels on similar emblems.

**Choosing comparable results.** Tristin found three sets of YOLO26n scores, from Ultralytics and from our CPU and GPU evaluations. He checked which predictions the comparison used and restricted the analysis to the [five shared CPU exports](../results/comparison/evaluation_audit.csv).

## 6. Individual Reflections

### Luke Camilleri

AI helped me distinguish manual annotations from predictions, and validation results from final test scores. My three-epoch trial on 7 December 2026 showed me why those distinctions mattered. The notebook ran successfully on a partial dataset, yet validation mAP50 was only 18.6% and mAP50–95 was 6.5%.

When I inspected the predictions, I saw false detections and missed logos. Completing the trial gave me confidence in the code, but I still had to check the annotations and interpret the errors. I had already seen some test predictions and scores during development. I selected the final model using validation scores, but reannotating and regrouping the frames could not make that footage unseen again.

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

- [ARI3129 project specifications](ARI3129-project-brief.pdf), pp. 4 and 7. Annotation criteria and generative AI journal requirements.
- OpenAI. [ChatGPT](https://chatgpt.com/) and [Codex](https://openai.com/codex/), GPT-6.3 Astra. Section 4 records the prompts, responses and checks.
- A. F. Lucas and D. Seychell. [News Graphics Dataset](https://universe.roboflow.com/ict3909-fyp/news-graphic-dataset). Group 9’s [Roboflow v3 export](https://universe.roboflow.com/acv-workspace/logospotter-g9-yevo4/dataset/3) and [split manifest](../data/splits/v3.csv).
- Group 9. [Exploratory analysis](../notebooks/1_EDA.ipynb) and detector notebooks for [YOLO26n](../notebooks/2_YOLO26_LukeCamilleri.ipynb), [Faster R-CNN](../notebooks/2_FasterRCNN_KurtAbela.ipynb), [RetinaNet](../notebooks/2_RetinaNet_NathanVella.ipynb), [RF-DETR](../notebooks/2_RFDETR_TristinBezzina.ipynb) and [SSD](../notebooks/2_SSD_JakeDesira.ipynb).
- Group 9. [Shared evaluator](../pipeline/evaluation.py), [comparison results](../results/comparison/comparison.csv) and [technical report](technical-report.pdf).
