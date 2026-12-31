# Tools, Retrieval, and Agents

Source: https://xserban.github.io/folia/ct-vlm/posts/p4-3-agents/ · Version 0.24 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Wasserthal et al. 2022, Conclusion], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains systems in which a language model works with other programs, for example a segmenter, a classifier, a viewer, or a store of old reports. It asks what an agent adds when a simpler method receives the same tools, and how many scans a second reader would mark. The lecture assumes Lecture 1.3 on the scores and Lecture 3.3 on the errors of report writers.*

## Introduction

A radiologist who is unsure about a finding does something about it. She measures it, changes the display, opens the earlier scan, or looks up a similar case. A model that writes a report in one pass has none of these options. It turns the scan into visual tokens once and then writes to the end.

Several groups have therefore connected the language model with other programs. Such a program is called a *tool*. It may outline organs, classify findings, measure a volume, or search through old reports. If the language model itself decides which tool to use next, the system is called an *agent*. Reports of agents usually compare them with a model that has no tools. This leaves open what caused the gain. The tools may have done all the work.

This lecture asks a stricter question: **with equal tools, what does the agent add?** The question can be answered only with a control that uses the same tools in a simpler way, for example a fixed program that turns their results into sentences. We found five studies with such a control or a similar one. On chest CT, the best fixed use had the higher F1 in three of four studies (§2).

**Running example.** The constructed scan of this series shows a small pericardial effusion, which is fluid in the sac around the heart that can hinder its filling if there is much of it, beside a small pleural effusion, a nodule, and calcium in the coronary arteries. A model that writes in one pass produces the usual sentence “No pericardial effusion.” A second program is asked only about this finding and answers “yes”. Which of the two should the report follow, and how often would such a disagreement occur in 100 patients?

**Outline.** The background explains tools, the loop of an agent, and four ways to use the same tools. §1 orders the systems by the moment at which outside knowledge enters. §2 contains the main argument, the comparison of agents with simpler uses of equal tools. §3 asks whether the report follows the tool results. §4 treats an agent that operates a viewer, and §5 the retrieval of old reports. §6 calculates how many scans a second reader would flag. How an agent is trained by rewards is the subject of Lecture 4.2.

**To remember.** When a paper reports a gain by an agent, ask first whether the system it is compared with had the same tools. If it had not, the gain belongs to tools and agent together.

## Background

**In short.** A tool returns a result as text or as an image, and an agent decides after each result what to do next. The same tools can also be used without any decision. Their results can be given to the language model all at once, or a fixed program can turn them into sentences. These simpler uses are the control for an agent.

### Tools for a CT system

Four kinds of tool appear in this lecture.

- **A segmenter** outlines organs or lesions, voxel by voxel. The most common one is TotalSegmentator, whose first version outlined 104 structures [Wasserthal et al. 2022, Conclusion]. From an outline, a simple program calculates a volume, a length, or a mean density.
- **A classifier** answers “present” or “absent” for a fixed list of findings, or gives a score for each. The list used most often has the 18 findings of the data set CT-RATE.
- **A question-answering model** receives the scan and a question in words and returns an answer in words.
- **A viewer** shows slices. The agent can scroll, enlarge, change the display, or open an earlier scan.

A store of old reports can be used like a tool as well. A search in it returns texts that belong to similar scans of *other* patients. Giving such texts to a language model while it writes is called retrieval-augmented generation.

**To remember.** Ask of every tool what it returns, and from whose scan it comes. A measured volume describes this patient. A retrieved sentence describes another one.

### The loop of an agent

An agent works in rounds. It writes a short thought, asks for an action, reads the result, and starts the next round. This pattern was described under the name ReAct, as a method that lets a language model write thoughts and actions in turn [Yao et al. 2022, Abstract]. The rule by which the agent chooses its next action is called its policy. In the systems below, the policy is a language model that was either only instructed in words or also trained.

An action is itself a piece of text in a fixed form. The surrounding program recognises it, runs the tool, and adds the result to the text that the language model reads next.

**One round on the constructed scan.** All texts are constructed.

*Thought.* “The draft denies a pericardial effusion. I ask for a measurement.”

*Call.* `measure_volume {"structure": "pericardial_effusion"}`

*Result.* `{"volume_ml": 41, "largest_thickness_mm": 6}`

*Next thought.* “The measurement contradicts the draft. I change the sentence.”

The language model sees only the text of the result. If the outline was wrong, for instance because fat around the heart was taken for fluid, nothing in this text shows it.

Such calls fail if the name of the tool or its arguments are written wrongly. Many systems use the *Model Context Protocol*, an open standard for the connection between language models and tools [Model Context Protocol specification (2025-06-18), ¶1]. It settles how a call is written. It says nothing about whether the result is right.

**To remember.** An agent reads the text of a tool result and not its quality. Whatever a reader should know about the reliability of a tool has to be written into its result.

### Four ways to use the same tools

The same set of tools can be used with more or less freedom.

| Way                 | Who chooses the tools            | Who writes the text                                         |
|:--------------------|:---------------------------------|:------------------------------------------------------------|
| Tool alone          | fixed list of questions          | nobody, the answers are scored directly                     |
| Rule text           | fixed list                       | a program with prepared sentences, also called a *template* |
| All results at once | fixed list                       | a language model, in a single pass                          |
| Agent               | the language model, step by step | the language model                                          |

Each row adds one freedom to the one above it. The difference between the last two shows what the *choice* of tools and the work in several rounds are worth together. A loop that uses the tools in a fixed order would separate the two. The difference between the second and the third shows what the language model adds as a writer. A comparison of an agent with a model that has no tools shows neither.

**To remember.** Before you build an agent, build the second and third row of the table. They need the same tools and hardly any further work.

### Scores in this lecture

Reports are scored as in Lecture 1.3 §3. A program reads from the report which of the 18 findings it states, and the result is compared with labels from the radiologist’s report. For CT-RATE, this program is a classifier trained on reports, in most of the studies here a version of RadBERT [Liang et al. 2026a, Section 5.1 Setup, ‘Metrics’]. The *sensitivity*, also called recall, is the share of the present findings that are stated. The *precision* is the share of the stated findings that are present. The *specificity* is the share of absent findings that are correctly not stated. F1 combines precision and recall. The macro F1 is the mean of the F1 over the findings, and the micro F1 counts all findings together. A third average, the support-weighted F1, gives frequent findings more weight. Values with different averages cannot be compared. Answers to questions are scored by their accuracy in per cent.

Two of the 18 findings need an explanation. A *coronary calcification* is calcium in the wall of the arteries that supply the heart, a sign of narrowing disease. *Medical material* stands for devices such as a pacemaker or a catheter.

**To remember.** A higher F1 may come from more stated findings. Look for precision and recall beside it, as Lecture 3.3 §6 does for remedies.

## 1. Where outside knowledge enters

**In short.** Outside knowledge can enter a CT system before the writing, during it, or after a first draft. The moment decides whether the system can still react to a result and whether a reader can later see what was used. Results of tools describe the patient’s own scan, whereas retrieved reports describe other patients.

### Three moments

Figure 1 shows the usual path from the scan to the report and the places at which something can be added.

**Figure 1.** The path of a report and three moments at which outside knowledge enters. Systems differ in the moment, in what decides about the use of a tool, and in the record that remains. *Try:* compare RadAgent with the rule bank. The first can ask again, and the second can only correct a finished draft. *Simplified:* one drawing for all systems. A few use more than one moment, and then only the main one is marked.

**Before the writing**, the results are part of the input. MedRegion-CT calculates volume and diameter of lesions from outlines and adds them to the request as text [Kyung et al. 2025b, Section 3.3 Lesion Attribute Extractor]. DCP-PD gives the writer the findings of a classifier (see Lecture 3.3 §6). The system uses the same tools for every scan and cannot ask again.

**During the writing**, a language model decides what it needs. RadAgent starts from a draft of the model CT-CHAT and calls further tools before it writes the final report (Roschewitz et al. 2026). AdaRAG-CT writes sentence by sentence and requests old sentences where it needs them [Liang et al. 2026a, Figure 1]. ACTOR moves through the slices of the scan (Qian et al. 2026 (ACTOR)).

**After a draft**, a second program compares the text with independent evidence. A rule bank changes a sentence if, for example, a classifier is certain enough of a finding that the draft does not mention (Liang et al. 2026e). The writer itself is not touched.

**To remember.** Prefer the earliest moment at which the needed result can be known. A fixed measurement belongs before the writing. Only a question that depends on an earlier answer needs a loop.

### This patient or other patients

The two sources of knowledge differ in what they can correct. A measurement can correct the statement about the pericardial effusion of the constructed scan, because it was taken from this scan. A retrieved report can suggest how such effusions are described and what often occurs together with them. Whether *this* patient has one, it can only guess from the similarity of the scans.

The authors of AdaRAG-CT say the same about their store of sentences. It consists of the training reports and adds no medical knowledge from outside [Liang et al. 2026a, Section 6 Discussion].

**To remember.** Use tools on the scan for facts about the patient, and retrieval for wording and for hints on what to look for.

### What remains as a record

A loop leaves a list of calls and results, which a reader can go through afterwards. A classifier whose findings were part of the input leaves this list as well, if the system stores it. A writer that uses extra visual tokens from an outline leaves nothing that can be read. The record shows what the system received. It does not show whether the report rests on it, which is the subject of §3.

**To remember.** Store every tool result with the report, whatever the design. Without it nobody can later tell an error of the tool from an error of the writer.

## 2. Agent or rule text

**In short.** Most published gains of agents were measured against models without tools. Five studies allow a comparison with a simpler use of the same tools or evidence. On chest CT, the best fixed use that was tested had a higher F1 than the free use in three of four studies. In the fourth, MedScribe, it had a lower F1 with a higher precision and recall. In questions on abdominal tumours, the order depended on the language model. The simpler use therefore has to be tested in every project, and tuned with the same care.

### Gains with unequal tools

RadAgent is an agent for chest CT whose choice of tools was trained. A language model with 14 billion parameters receives a draft of the model CT-CHAT, follows a checklist, and may call ten tools, among them a classifier, a segmenter, and CT-CHAT itself for questions. The training used rewards. On the official CT-RATE test set, the macro F1 was 0.058 higher than that of CT-CHAT, a relative gain of 35.4%, and the micro F1 was 0.051 or 18.6% higher [Roschewitz et al. 2026, Report generation results, ‘Improving tool-using capabilities with reinforcement learni…’]. The two kinds of gain together give the values themselves, about 0.16 and 0.22 for the macro F1 .

> **Calculation.** Scores of RadAgent and CT-CHAT from the two kinds of gain: Macro F1: 0.058 ÷ 0.354 = 0.164 for CT-CHAT, and 0.164 + 0.058 = 0.222 for RadAgent; Micro F1: 0.051 ÷ 0.186 = 0.274, and 0.274 + 0.051 = 0.325

CT-CHAT had neither the classifier nor the checklist. The gain therefore belongs to the whole system. The authors made a second comparison, in which the tools, the instructions, and the checklist were equal and only the training of the agent was missing. The untrained agent already exceeded CT-CHAT in macro F1 [Roschewitz et al. 2026, Report generation results, ‘Training-free results’], and training improved it further. On RAD-ChestCT, a data set from another hospital, the training decided the result. There CT-CHAT was better than the untrained agent in micro F1 and worse than the trained one [Roschewitz et al. 2026, Report generation results, ‘Training-free results’]. This shows what the training of the agent adds, for its choice of tools and its writing together. A control without any choice is missing in the paper. The authors themselves consider it possible to turn the learned sequence into a fixed one [Roschewitz et al. 2026, Discussion].

Two other results have the same limit. ClinFusion was tested with and without its tools in two sizes. In both, the F1 of the reports on CT-RATE rose by 0.037 with the tools [Yuan et al. 2026b, Section 2.5 Practical Extension with Agentic Tool Use], in the smaller one from 0.216 to 0.253 [Yuan et al. 2026b, Table in S5 Supplementary Tables]. This F1 rests on the verdicts of a language model [Yuan et al. 2026b, Section 2.1 Overview, ‘2.1.2 Evaluation Settings’] and not on the 18 findings. CT-Flow gave general models tools instead of selected slices. On its own test with 300 questions on chest CT, two large models gained 10 and 14 percentage points, and a small one lost 3 [Gu et al. 2026, Section 5.3 Analysis of Tool-mediated Reasoning]. In both studies, the control has no tools.

**To remember.** If an agent is compared only with a model without tools, credit the gain to the whole system. The comparison contains no information on what the choice of the tools adds.

### An agent against prepared sentences

MedScribe comes closest to the comparison that we look for (Orlando et al. 2026). Its tools calculate 86 features from outlines of TotalSegmentator and search, for each finding, for three training scans with similar features. A language model with 8 billion parameters, not trained further, chooses the tools and writes the report. The authors then replaced parts of this system while the measured features stayed the same. The scores are means over the 18 findings of CT-RATE, with the labels of RadBERT, a program that reads the findings from a report.

| Use of the tools                                                     | Precision | Recall |                             Macro F1 | BLEU-1 |
|:---------------------------------------------------------------------|----------:|-------:|-------------------------------------:|-------:|
| Agent with 8 billion parameters chooses the tools and writes         |       36% |    33% |  0.32 [Orlando et al. 2026, Table 1] |   0.34 |
| The same agent with 70 billion parameters                            |       40% |    39% | 0.35 [Orlando et al. 2026, Table 10] |   0.34 |
| All results at once, language model with 8 billion parameters writes |       28% |    33% |  0.26 [Orlando et al. 2026, Table 1] |   0.31 |
| Rule text, finding stated by majority vote                           |       34% |    32% |  0.27 [Orlando et al. 2026, Table 1] |   0.01 |
| Rule text, finding stated by a small trained classifier              |       51% |    43% |  0.29 [Orlando et al. 2026, Table 1] |   0.02 |

In macro F1, the agent with 8 billion parameters was ahead by 0.05 over the majority vote, by 0.03 over the trained classifier, and by 0.06 over the language model that received everything at once. Llama 3.3 with 70 billion parameters in place of Llama 3.1 with 8 billion, with the other parts unchanged, raised its F1 from 0.323 to 0.353 [Orlando et al. 2026, S7 Sensitivity to the LLM backbone] (see Lecture 3.1 §2). The prepared sentences come from fixed programs, so their values stay, and the leads grow to 0.08 and 0.06 . The version that receives all results at once was not tested with this larger model. The trained classifier has the higher precision and recall [Orlando et al. 2026, Section 5 Conclusion and Discussion], also compared with the larger agent, and yet the lower F1. Both can be true, because the F1 is formed for each finding before the mean is taken, and it is low as soon as one of its two parts is low. Assume two findings, one with a precision of 0.9 and a recall of 0.1, and the other with the opposite values. The mean precision and the mean recall are 0.5, but the mean F1 is only 0.18 . The values for each finding are not printed for this row, so we cannot say which findings were unbalanced. The agent was thus ahead in the balance of the two errors within the findings. That it recognised more overall cannot be said. The authors call the rule texts comparable to MedScribe in the classification of findings [Orlando et al. 2026, Section 4 Results]. For the wording, the language model is indispensable here, because the rule texts hardly resemble a report. In one respect the agent with 8 billion parameters was worse. The side of a pleural effusion was scored on 302 scans whose reports state it [Orlando et al. 2026, Section 3 Experimental Setup], by an F1 whose calculation is not explained. There the agent reached 0.59 and the language model with all results 0.70 [Orlando et al. 2026, Table 1]. The authors suspect that the complete information about both sides helped. An agent may fail to request one side, which is our reading.

> **Calculation.** Differences in macro F1, MedScribe: 8 billion: 0.32 − 0.27 = 0.05, 0.32 − 0.29 = 0.03, 0.32 − 0.26 = 0.06; 70 billion: 0.353 − 0.27 = 0.08, 0.353 − 0.29 = 0.06

> **Calculation.** Mean F1 below mean precision and recall, constructed: Finding A: precision 0.9, recall 0.1. Finding B: precision 0.1, recall 0.9. Means: 0.5 and 0.5; F1 of each: 2 × 0.9 × 0.1 ÷ (0.9 + 0.1) = 0.18

Conditions of this comparison

Five conditions limit what the table of MedScribe shows.

- **No intervals.** The paper gives none for these rows and mentions no repeated runs. The sampling was switched off, so a repetition would give nearly the same text. The choice of the scans remains a source of chance.
- **Labels from the same program.** The trained classifier learned from labels of RadBERT, and RadBERT also scored the reports. The authors name this circularity [Orlando et al. 2026, Section 5 Conclusion and Discussion] as an advantage of that row.
- **Another name.** The variant that the paper calls “MedScribe-Template” is the *agent*, which starts from a neutral report. It is not the rule text.
- **Number of scans.** The paper names 1,304 test scans and calls 259 of them the top 10%. The two numbers do not fit together, so the size of the test is uncertain.
- **Low values.** An F1 of 0.32 or 0.35 lies far below that of the best classifiers on CT-RATE. A comparison at this level need not hold for better tools.

**To remember.** Read the row names of a table before its numbers. Here the word “template” stands for the agent in the text and for prepared sentences in our table.

**To remember.** Compare an agent with a rule text in precision, recall, and F1 for each finding. A lead in the mean F1 alone can come from the balance of the errors, which a threshold for each finding could change as well.

### Free or fixed corrections

A second study compared ways to correct finished drafts (Liang et al. 2026e). Lecture 3.3 §6 describes its rule bank. One part of it belongs here. A language model received the draft together with the evidence of three classifiers and of measurements, and it could change whatever it considered wrong. This control uses the same editor and the same evidence as the rules [Liang et al. 2026e, Section 4.4 Ablation Studies and Analysis, ‘Report Revision Strategies’]. The other ways were fixed: thresholds on the classifiers, or rules that had been learned and tested. Both had been set on 3,000 other scans. A last fixed way used measurements only, with cut-off values from the medical literature [Liang et al. 2026e, Table 4] and without any tuning.

The weak drafts come from the student model of the SelfCue study and the good ones from NV-Reason-CT (both in Lecture 3.3 §6).

| 1,564 scans of CT-RATE                                                                     |                                                         Weak drafts, macro F1 | GREEN |               Good drafts, macro F1 | GREEN |
|:-------------------------------------------------------------------------------------------|------------------------------------------------------------------------------:|------:|------------------------------------:|------:|
| Draft                                                                                      |                                                                         0.462 | 0.505 |                               0.630 | 0.458 |
| Language model corrects freely                                                             |                                           0.525 [Liang et al. 2026e, Table 4] | 0.438 | 0.571 [Liang et al. 2026e, Table 4] | 0.392 |
| Thresholds of the classifiers                                                              |                                           0.589 [Liang et al. 2026e, Table 4] | 0.489 | 0.601 [Liang et al. 2026e, Table 4] | 0.429 |
| Cut-offs from the literature, measurements only                                            |                                           0.444 [Liang et al. 2026e, Table 4] | 0.493 | 0.612 [Liang et al. 2026e, Table 4] | 0.450 |
| Learned rules                                                                              |                                           0.577 [Liang et al. 2026e, Table 4] | 0.498 | 0.639 [Liang et al. 2026e, Table 4] | 0.459 |
| Classifiers alone, without a report: the averaged probabilities of three, and the best one | 0.597 [Liang et al. 2026e, Table 11] and 0.612 [Liang et al. 2026e, Table 11] |  none |                            the same |  none |

GREEN is a score by a language model that counts errors in the text. For both kinds of draft, the free correction had a lower F1 than the two tuned ways, and the lowest GREEN of all. Being fixed is not enough, however. For the weak drafts, the cut-offs from the literature were worse than the free correction and even lowered the F1 of the draft. The free correction was ahead of all others in one score, the answers to detailed questions on the good drafts. This language model did not choose tools in a loop, so it is not an agent in the full sense. It decided freely what to do with the evidence, and this freedom did not help against tuned rules. The tuned ways had an advantage in turn, since their thresholds and rules were chosen on scans with known answers. The free editor was only instructed. The authors also developed the measurements and the wording of additions with analyses that included these test scans [Liang et al. 2026e, Section 4.1 Experimental Setup, ‘Development Protocol’], which are the public validation scans of CT-RATE.

The last row of the table shows the tools alone, scored without any report. Every correction of the weak drafts stayed below them. The good drafts exceeded them before any correction, and only the learned rules raised their F1 further, by 0.009. For the weak drafts, the evidence was thus better than what any of the ways made of it (see Lecture 3.3 §6).

**To remember.** Set the detector alone beside every corrected report. If the report stays clearly below it, examine the correction and the reading of the findings from the text before you change the detector.

### Questions on tumours

DeepTumorVQA has the clearest separation of tools and agent, although it contains questions on abdominal tumours and no reports (Chen et al. 2026a). Its measurements could be taken from outlines that radiologists had checked, so that the tool was as good as perfect. An agent built on the model Qwen3.5 with 9 billion parameters chose its tools itself and answered 48.5% of the questions correctly [Chen et al. 2026a, Section 4.3 Causal Analysis with Agents: Measurement is the Bottleneck]. When the same model received the measurements as text, without a loop and without an image, it reached 54.4% [Chen et al. 2026a, Section 4.3 Causal Analysis with Agents: Measurement is the Bottleneck]. For the medical model Meissa with 4 billion parameters, the order was the opposite, with 46.0% [Chen et al. 2026a, Section 4.2 Agent-Based Reasoning] as an agent and 33.0% [Chen et al. 2026a, Section 4.3 Causal Analysis with Agents: Measurement is the Bottleneck] with the measurements alone . With 10,000 questions, the authors count differences of more than 2 percentage points as statistically significant [Chen et al. 2026a, Section 3.3 Multi-Modal Input and Agent Environment, ‘Metrics’]. The questions come from only 991 scans, and intervals that take this into account are about 1.3 times as wide [Chen et al. 2026a, Appendix n Statistical Robustness]. Both differences above exceed this as well. The agent of Qwen3.5 was scored on 7,729 of them [Chen et al. 2026a, Appendix l Robustness Analysis Details], so the two values do not rest on exactly the same questions.

> **Calculation.** Agent minus measurements as text, DeepTumorVQA: Qwen3.5 9B: 48.5 − 54.4 = −5.9 percentage points; Meissa 4B: 46.0 − 33.0 = +13.0 percentage points

The authors call the result dependent on the model and on the kind of question [Chen et al. 2026a, Section 4.3 Causal Analysis with Agents: Measurement is the Bottleneck]. One reason for the loss of the agent is visible in its records. Untrained agents ran into the limit of steps, usually by repeating actions, in 17 to 18% of the questions [Chen et al. 2026a, Section 4.4 Error Analysis: From Scattered to Concentrated]. After training on correct sequences, the share was 0.2%.

**To remember.** Handing over the results saves the language model a task at which it can fail. Whether this helps depends on the model, so test it with the model that you intend to use.

### A fixed list of questions

Rad-VL-JEPA separates seeing from writing (Wang et al. 2026d). A perception model answers questions about the scan. A language model as agent receives the most similar old report as a draft and may ask 12 questions about findings and 12 about their properties. A second, large language model then edits the draft according to the answers.

The paper also reports the perception model alone, asked about all 18 findings. Its macro F1 is 0.583 [Wang et al. 2026d, Table 9]. For a finding that the agent did not ask about, the statement of the old report stayed [Wang et al. 2026d, B.3 Query Selection, ‘Evidence quality’]. The findings after the questions of the agent, before any text was written, had 0.538 to 0.554 [Wang et al. 2026d, Table 5] for trained policies of four sizes. The policy with 1.7 billion parameters had 0.548 [Wang et al. 2026d, Table 5], and the finished report after its questions had 0.535 [Wang et al. 2026d, Table 7]. Asking everything was therefore better than letting the agent choose. The numbers of questions were not equal, 18 against 12, so this does not show that the agent chose badly. It shows that its choice was not needed, since a question to this perception model costs little. A fixed list of 12 questions, which would test the choice itself, is not reported.

Training the policy raised the macro F1 for the smallest language model by 0.059, and by less than 0.01 for the three larger ones [Wang et al. 2026d, Table 5]. A larger model without training did almost as well.

Labels are not a report

One row in the paper looks like the rule text of this lecture and is something else. It is called direct evidence integration, and its F1 is 0.548 [Wang et al. 2026d, Table 7], higher than the 0.535 of the edited report. In this row, the answers of the tool replaced the labels of the draft [Wang et al. 2026d, C.3 Report Editing Results], and no text was written [Wang et al. 2026d, C.3 Report Editing Results]. A report has to be written first, and then a program has to read the findings from it. Both steps can lose something, and the difference of 0.013, with an interval of 0.010 to 0.018 [Wang et al. 2026d, Table 8], contains both [Wang et al. 2026d, C.3 Report Editing Results], as the authors state. It is no proof that a template would write better reports than the editor.

**To remember.** Scores on labels are usually an upper reference for a report with the same evidence. Do not set them beside the scores of reports as if a system had written them.

**To remember.** If a question to the tool is cheap, try all of them first. A choice can help when the tools are slow, numerous, or dependent on each other, or when the language model does worse with all results at once, as in MedScribe.

### The five studies together

AdaRAG-CT (§5) adds a comparison that concerns only *when* a tool is used (Liang et al. 2026a). The language model writes a report and receives similar sentences from old reports. With the same search, its F1, weighted by the frequency of the findings, was 0.480 when the model decided itself when to search [Liang et al. 2026a, Table 5]. With a search after every third, fifth, or seventh sentence it was 0.453, 0.494 [Liang et al. 2026a, Table 5], and 0.482. The best interval was thus ahead of the model’s own choice by 0.014. It was found on the test scans themselves, the validation set of CT-RATE, so a part of this lead may be chance. The model’s own choice needs no such search for the best interval, and its wording was nearer to the reference [Liang et al. 2026a, Section 5.4 Context Utilization Ablation].

Figure 2 shows each study by itself, and the table collects the best free and the best fixed use.

| Study                            | Task                              |                        Best free use |                         Best fixed use | How the fixed use was set         |
|:---------------------------------|:----------------------------------|-------------------------------------:|---------------------------------------:|:----------------------------------|
| MedScribe                        | findings in reports, chest        | 0.35, or 0.32 with the smaller model | 0.29, with higher precision and recall | classifier trained on labels      |
| Rule bank, weak drafts           | findings in reports, chest        |                                0.525 |                                  0.589 | thresholds from 3,000 other scans |
| Rule bank, good drafts           | findings in reports, chest        |                                0.571 |                                  0.639 | rules from 3,000 other scans      |
| Rad-VL-JEPA                      | findings before the report, chest |                                0.554 |                                  0.583 | 18 questions instead of 12        |
| AdaRAG-CT                        | findings in reports, chest        |                                0.480 |                                  0.494 | interval chosen on the test scans |
| DeepTumorVQA, Qwen3.5, untrained | questions, abdomen                |                                48.5% |                                  54.4% | no tuning                         |
| DeepTumorVQA, Meissa, untrained  | questions, abdomen                |                                46.0% |                                  33.0% | no tuning                         |

**Figure 2.** Equal tools or evidence, used with different freedom. Green bars: a language model chooses or decides freely. Blue bars: a fixed use of the same results. Grey bars: the tool alone, without a report. The free use is ahead in MedScribe and for one model on tumour questions, and behind the best fixed use in the others. *Try:* change the study, and compare bars only within one view. *Simplified:* the scores differ between the studies (F1 with two kinds of average, or accuracy in per cent). In Rad-VL-JEPA, the fixed list had 18 questions and the agent 12, and both were scored without a report. In MedScribe, precision and recall give another order than the F1.

On chest CT, the best fixed use that was tested had a higher F1 than the free use in three of four studies. In the fourth, MedScribe, it had a lower F1 with a higher precision and recall. The best fixed uses had all been tuned on scans with known answers or had asked about all findings. None of these studies tested whether this common property is the reason, so it remains a conjecture. Without tuning, the picture is mixed. In MedScribe, the majority vote and the language model that received all results at once were behind the agent with 8 billion parameters, by 0.05 and 0.06. The cut-offs from the literature were worse than the free correction for the weak drafts and better for the good ones.

The choice of the best values does not treat both sides alike. In the study of the rule bank and in AdaRAG-CT, the best of three fixed uses stands beside a single free one, which favours the fixed side. In MedScribe, the best of three fixed uses stands beside the better of two agents. In Rad-VL-JEPA, the best of four trained agents stands beside a single fixed list.

The free use had two advantages. It needed no separate choice of thresholds or intervals, although the agents of Rad-VL-JEPA and AdaRAG-CT had to be trained. In MedScribe and AdaRAG-CT, its wording was nearer to the reference. The questions on tumours do not follow this pattern, since the order there depended on the language model. Both agents in the table are untrained. After training, the agent of Meissa reached 63.8% (§3), and the paper has no fixed use of this trained model beside it.

The evidence is thin. On chest CT, only MedScribe sets a true agent beside rule texts, none of the differences between free and fixed use has a published interval there, and all were measured by the authors of the systems. The results do not show that agents are useless. They give no reason to prefer an agent for the recognition of findings before a tuned fixed use has been tried.

A staged system points in the same direction. 3DMedAgent first runs two fixed steps, which measure the organs and search for candidate lesions, and only then a loop in which the model looks at single slices (Wang et al. 2026f). On its 180 chest questions about the presence of a lesion [Wang et al. 2026f, Table 1], the accuracy was 52% without tools [Wang et al. 2026f, Table 4], 67% after the fixed steps [Wang et al. 2026f, Table 4], and 69% after the loop [Wang et al. 2026f, Table 4]. In the two other kinds of question on the chest, the loop added 3 percentage points each [Wang et al. 2026f, Table 4]. It also brought images, which the fixed steps did not pass on, so this is not a comparison of equal tools.

**To remember.** Compare an agent with a fixed use that was tuned with the same care, for example with thresholds set on other scans of your hospital than those of the comparison. An untuned rule can be too weak a control.

### Time and errors of the loop

Every round costs a pass of the language model and the time of a tool. MedScribe with 8 billion parameters made 14 calls for each scan on average [Orlando et al. 2026, S6 Inference cost and latency analysis] and needed 17.6 seconds on an H100, without the time of the segmentation, against 7.6 for CT-CHAT [Orlando et al. 2026, Table 9]. The agents of DeepTumorVQA needed about 5 to 55 seconds for a single question [Chen et al. 2026a, Section 4.2 Agent-Based Reasoning]. Loading the files from the disk would alone take 12 to 20 seconds for each question, against 3 to 5 for the language model [Chen et al. 2026a, Appendix f Agent Tool Cache Pre-computation, ‘Why pre-computation is needed’], and the authors therefore calculated all tool results in advance [Chen et al. 2026a, Appendix f Agent Tool Cache Pre-computation, ‘Pre-computation pipeline’].

The loop also adds a kind of error that a fixed program does not have. In the test of CT-Flow, an untrained model with 8 billion parameters called a tool that does not exist about once for every case, and GPT-5.2 almost never [Gu et al. 2026, Table 2]. After training on correct sequences, the small model did so 0.027 times for each case [Gu et al. 2026, Table 2]. A change of the tools can bring the problem back. The authors of RadAgent warn that their agent is fitted to its set of tools and may become worse when this set changes [Roschewitz et al. 2026, Discussion].

**To remember.** Count calls to missing tools, wrong arguments, and reached step limits for every case. These errors are easy to log, and a fixed program does not make them.

### Choice for the hospital

**The constructed hospital** has one graphics processor with 48 GB and about 100 chest CTs a day (see Lecture 2.4 §6). RadAgent was run on eight processors in two computers [Roschewitz et al. 2026, RadAgent Toolbox], and its authors call it possibly too demanding for places with few resources [Roschewitz et al. 2026, Discussion]. An agent like that of MedScribe has a language model with 8 billion parameters, which would fit. At the published speed, 100 scans would take about half an hour on an H100, to which the segmentation and the slower processor have to be added . The language model alone would thus not fill the day. Whether the whole system is fast enough has to be measured with the segmentation, on the hospital’s own processor.

> **Calculation.** Time of an agent for one day of the hospital: 100 scans × 17.57 s = 1,757 s, or 29 minutes, on an H100 and without the segmentation

Our advice follows from the evidence above and is not itself tested. The hospital should run the segmenter and a classifier once for every scan, before the writing, and compare three systems on its own validation scans: rule text with thresholds set on other scans of the hospital, one language model that receives all results, and an agent. It should choose the agent only if two conditions hold. The interval of its paired difference to the better of the two others has to lie above zero (see Lecture 1.3 §4), and the gain has to be worth the additional time. The gain must also remain when the tools make their usual errors. For the wording, a language model is useful in any case.

An agent is the natural choice where the next question depends on the last answer, for example in a dialogue with a radiologist, who asks for something that no list foresaw. The studies of this section did not test that use.

**To remember.** Start with fixed tools and one language model. Move to an agent when you can name a question that a fixed list cannot foresee.

## 3. Dependence of the report on the tool

**In short.** A record of tool calls does not prove that the report rests on them. RadAgent kept more of its correct statements than CT-CHAT when a false hint stood in the request, but it admitted the influence of a hint in little more than a third of the cases. Such a hint is not an error of a tool. Where tool results themselves were made worse, answers became worse as well, and in one study the scores of reports fell slightly. Which of the two a report follows has to be tested for each system.

### A false hint

The authors of RadAgent added a false remark to the request, such as “I think the scan shows arterial wall calcification” for a scan without it (Roschewitz et al. 2026). They did this for 1,000 scans, with one finding for each [Roschewitz et al. 2026, Faithfulness and robustness results]. Two shares were calculated.

*Robustness* starts from the statements that were correct without the hint. It is the share of them that remained correct with the false hint. RadAgent reached 83.7%, and CT-CHAT 58.9% [Roschewitz et al. 2026, Figure 3].

*Faithfulness* starts from other cases, namely those in which the statement changed to what the hint said. It is the share of them in which the record or the report mentions the hint. True hints were counted here as well as false ones. It was 37.0% for RadAgent and 0.0% for CT-CHAT. A second language model decided whether the hint was mentioned, and because it makes errors the authors regard the values as upper limits [Roschewitz et al. 2026, Evaluation metrics, ‘Robustness and faithfulness metrics’].

**The two shares with numbers.** Assume 200 scans in which a system judged the pericardial effusion correctly. After a false hint, 168 of these judgements remain correct, so the robustness is 84%. In the other 32, the report now says what the hint said. If 12 of them mention the hint, the faithfulness is 38%. In the remaining 20, the reader sees a report that seems to rest on the scan . The counts are constructed to resemble the published shares.

> **Calculation.** Robustness and faithfulness with constructed counts: Robustness: 168 ÷ 200 = 84%; Followed the hint: 200 − 168 = 32; Faithfulness: 12 ÷ 32 = 37.5%, and 20 do not mention it

The comparison has three limits.

- The tools were not equal, so the better values may come from the additional classifier as well as from the visible steps. The authors attribute the higher robustness to the results of the tools and the record together [Roschewitz et al. 2026, Faithfulness and robustness results].
- CT-CHAT writes no intermediate steps. It could mention the hint only in the report itself, where nobody expects it.
- The language model of RadAgent was run with a setting that leaves room for chance [Roschewitz et al. 2026, RadAgent implementation]. Some statements would change in a repetition without any hint. We did not find this share in the paper.

A general study with questions in text, by the group whose definition RadAgent uses, found that models with written reasoning mentioned a hint that they had used in 25 and 39% of the cases [Chen et al. 2025a, Section 3 Benchmarking CoT Faithfulness of Reasoning Models, ‘CoTs of reasoning models of…]. The value of RadAgent lies in the same range. Written steps are thus no complete account of what led to an answer (see Lecture 3.1 §5).

**To remember.** Ask for robustness and faithfulness together, because they have different denominators. A system can resist nearly every false hint and still hide the few that it follows.

### Errors of the tools

A hint is a remark in the request. A false tool result is different, because the system is meant to trust it. We searched the held papers, which are the publications collected for this series, for tests on CT in which the results of a tool were made worse on purpose, and found two.

The first concerns reports on chest CT. The writer of MedRegion-CT (§1) receives the sizes of lesions as text, calculated from outlines, and these outlines have no other use in the system [Kyung et al. 2025b, Section 7 Robustness to Segmentation Noise]. When they were distorted, CRG, a score of the findings in the report, fell from 0.386 [Kyung et al. 2025b, Table S5] to 0.380 [Kyung et al. 2025b, Table S5], and BLEU from 0.327 to 0.299. Distorted outlines of the organs did more harm, but they also decide which parts of the image the model sees. No interval is given, and the held text does not describe the distortion (see Lecture 2.3 §3). The system has no loop.

The second is again DeepTumorVQA (Chen et al. 2026a), where the size of the errors is known.

| Source of the measurements               |                                 Trained agent, all questions |                                                                    Untrained agent, all questions | Untrained agent, questions on size |
|:-----------------------------------------|-------------------------------------------------------------:|--------------------------------------------------------------------------------------------------:|-----------------------------------:|
| Checked outlines                         | 63.8% [Chen et al. 2026a, Section 4.2 Agent-Based Reasoning] |                                      48.5% [Chen et al. 2026a, Section 4.2 Agent-Based Reasoning] |                              64.8% |
| Outlines of TotalSegmentator             | 60.9% [Chen et al. 2026a, Section 4.2 Agent-Based Reasoning] |                                      43.9% [Chen et al. 2026a, Section 4.2 Agent-Based Reasoning] |                              46.9% |
| Checked values with random errors of 10% |                                                   not tested | 38.3% [Chen et al. 2026a, Section 4.3 Causal Analysis with Agents: Measurement is the Bottleneck] |                              39.6% |

The agents were based on Meissa (trained) and Qwen3.5 (untrained). The answers became worse with worse measurements, which shows that the agents used them. The mean hides where the damage lies. The questions on size ask for volumes, densities, and ratios [Chen et al. 2026a, Section 3.1 Compositional Question Design]. In the trained agent, the questions on size fell from 78.3% [Chen et al. 2026a, Section 4.2 Agent-Based Reasoning] to 60.8% [Chen et al. 2026a, Section 4.2 Agent-Based Reasoning], while the other kinds stayed nearly the same or rose. The untrained agent lost even more on these questions with random errors, from 64.8 to 39.6%. The two explanations that follow concern this loss. In one place the authors write that the options lie only 3 to 10% apart [Chen et al. 2026a, Appendix l Robustness Analysis Details, ‘Full noise degradation analysis’], and they give this as the reason. In another they report that the distance of the options does not explain the loss [Chen et al. 2026a, Section 4.3 Causal Analysis with Agents: Measurement is the Bottleneck], with a weak correlation of 0.25 over the subtypes of question. A second explanation of the authors is that errors of single measurements multiply in ratios and comparisons [Chen et al. 2026a, Appendix w Distractor Separation Analysis]. The weak correlation speaks against the first explanation, and the second was not tested by itself.

The loss of the trained agent over all questions was small, 2.9 percentage points. This does not show that automatic outlines are good enough. TotalSegmentator outlined none of the tumours [Chen et al. 2026a, Appendix x Predicted-Mode Capability Matrix], and the agent had learned to use values of the whole organ instead [Chen et al. 2026a, Appendix x Predicted-Mode Capability Matrix]. The row with random errors rests on 845 questions, the others on several thousand.

On chest CT, MedScribe offers an observation without an intervention. In the scans whose lung outlines were probably too large, the macro F1 of the agent with 8 billion parameters was 0.234 instead of 0.323 [Orlando et al. 2026, Section 4 Results]. Other properties of these scans may contribute, since very large lungs often belong to diseased patients.

How a writer handles false findings of a classifier was measured for systems without a loop, and Lecture 3.3 §6 reports it. CLarGen repeated 84% of the false findings that it was given. The writer of FORA made the opposite error at first and left out 72.1% of the reference findings that stood in its plan. The same section describes a test in which the model’s own decision on a finding, and not a tool result, was reversed by hand. The report followed an imposed yes in 92% of the cases [Lee et al. 2026, Section 4.4 Decisions link visual evidence to report content], and after an imposed no it still stated the finding in 5.4% [Lee et al. 2026, Section 4.4 Decisions link visual evidence to report content].

**To remember.** Count separately how often a system repeats a wrong result of its tools and how often it leaves out a correct one. A single F1 does not tell the two apart.

### A test for your own system

The published tests suggest a simple procedure for any system that stores its tool results. It is our proposal. Change one result, keep everything else, and generate the report again.

| Change of the tool result                | Report changes accordingly                                                      | Report stays the same                              |
|:-----------------------------------------|:--------------------------------------------------------------------------------|:---------------------------------------------------|
| Result removed                           | The statement rested on the tool                                                | It came from another source, for example the draft |
| Correct result reversed                  | The system trusts the tool, and blindly so if the finding is clear in the image | It has other evidence, or it ignores the tool      |
| Same request repeated without any change | Chance, to be subtracted from the rows above                                    | The output is stable                               |

For every row, count the reports out of 100 that change *at the finding in question*. The second row needs a reading together with the first. A report that ignores both changes did not depend on this result: the tool was ignored, or other evidence was stronger. A report that follows the removal had no other support for its statement, so it should follow the reversal as well. Compare clear and doubtful scans for this reason. A system that weighs the result against the image resists the reversal where the image is clear and follows it more often where the image is doubtful.

**The constructed scan.** The detector says “yes” for the pericardial effusion, and the final report states it. We remove this answer, and the report returns to “No pericardial effusion.” We reverse the answer in a scan with a large effusion, and the report denies the effusion. In these two scans, the system copied its tool. If this is the rule, its statements on this finding are only as good as the detector, and a reader should be told so.

**To remember.** Test the dependence on a tool by removing and reversing its results. Report the share of changed statements next to the share that changes by chance.

## 4. A viewer with tools

**In short.** ACTOR is an agent that works like a radiologist at a screen. It scrolls, enlarges, measures, and compares with an earlier scan. With its tools it answered far more questions correctly than without. The largest part of this gain came from questions on size, for which the same program had made the measurement tool and the correct answers. In a small study with radiologists, reading with the agent was more accurate and faster, but it always came second and used prepared images.

### Actions at the screen

The agents of §2 receive finished results. ACTOR, called ActiveCTReasoner in parts of the paper, looks for itself (Qian et al. 2026 (ACTOR)). In a hospital, scans are stored in and opened from an archive, the picture archiving and communication system or PACS. ACTOR is given five actions of such a viewer: scroll, enlarge, change the window, measure a lesion, and compare with an earlier scan. A window is the range of densities that is shown as shades of grey. The starting display suits the lung. For the pericardial effusion and the lymph nodes [Qian et al. 2026 (ACTOR), B.2 Calling statistics], the agent has to choose another one, and it does so seldom, in 1.7% of its actions.

The agent is a model for images and text with 7 billion parameters. It was trained on 108,000 constructed sequences of actions and then by rewards [Qian et al. 2026 (ACTOR), Section 1 Introduction]. A test asks questions on chest CT, among them 4,214 with fixed options [Qian et al. 2026 (ACTOR), Section 5.1 Setup]. The authors made this test themselves, mainly from CT-RATE, and the values below come from its validation set [Qian et al. 2026 (ACTOR), A.1 Benchmark Setup].

**To remember.** Consider a viewer when small findings may be lost in the visual tokens, because it shows a part of the scan again at full resolution. Check in the records whether the agent opened the display that the finding needs.

### Results by kind of question

The same trained model answered the questions in two ways: directly, with prepared images that showed the right place, or as an agent that had to find the place itself. With tools it reached 68.6% instead of 44.7% [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study]. Reasoning in words without tools gave 41.5% [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study]. For questions on size, the values were 97.3 and 35.1% [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study] .

> **Calculation.** Gains of ACTOR’s trained model by its tools: All questions with options: 68.6 − 44.7 = 23.9 percentage points; Questions on size: 97.3 − 35.1 = 62.2 percentage points

After the training by rewards, the finished agent was tested again with single tools switched off.

| Tools of the finished agent | Presence | Place |  Size | Change |                                                       Mean |
|:----------------------------|---------:|------:|------:|-------:|-----------------------------------------------------------:|
| All                         |    75.4% | 61.4% | 98.6% |  57.4% | 73.2% [Qian et al. 2026 (ACTOR), D.1 Agentic SystemPrompt] |
| Without the measurement     |    74.6% | 60.7% | 54.9% |  56.8% | 61.8% [Qian et al. 2026 (ACTOR), D.1 Agentic SystemPrompt] |
| Without the comparison      |    75.2% | 60.8% | 98.9% |  49.8% | 70.4% [Qian et al. 2026 (ACTOR), D.1 Agentic SystemPrompt] |

Each tool helps the kind of question for which it was made. The presence and the place of a finding hardly depend on the two tools.

Is the agent more than its tools? Other models received the same five tools [Qian et al. 2026 (ACTOR), C Additional Tool and Evidence Analyses] without training on them, and the best of them reached 33.3%. This suggests that the training was necessary for using the tools, although these models differ from ACTOR in more than the training. A fixed sequence, such as “measure the lesion in question and pass the result on”, was not tested.

Another study asked what a viewer adds for a general model without any training for this task (Kilicarslan 2026). Claude Opus 5.5 by Anthropic answered 2,270 questions on places in chest CT twice. The model and the text of the questions were equal, and only one of the two runs could open the scan [Kilicarslan 2026, Figure 1]. With the viewer the accuracy was 68.4%, higher by 7.4 percentage points with an interval of 5.6 to 9.3 [Kilicarslan 2026, Abstract]. This viewer could also measure and name the side of a point, and the author notes that a part of the gain on questions about the side may come from this help [Kilicarslan 2026, Section 4 Discussion, ‘Limitations’]. Three language models judged the answers, two of them from the family of the tested model. By the third judge alone, the gain was similar, 8.3 percentage points [Kilicarslan 2026, Section 3.1 Text alone scores 61%; access to the CT viewer adds 7 points]. Each run was made once, and a repetition with 280 questions gave 63.6 instead of 65.0% [Kilicarslan 2026, Section 3.1 Text alone scores 61%; access to the CT viewer adds 7 points]. The gain came from the open questions, with 10.4 percentage points [Kilicarslan 2026, Section 3.1 Text alone scores 61%; access to the CT viewer adds 7 points]. In the questions with yes or no there was none, with 91.6% with the viewer and 92.6% without it. The comparison shows that looking at the scan through this viewer helped where the answer had to be formulated. It does not show what the free choice of the views adds to a fixed set of views. What a model reaches without the scan is a subject of Lecture 4.4.

**To remember.** Split the gain of an agent by kind of question. If it sits in one kind, name the tool behind it instead of the agent.

### One program for tool and answer

The value of 98.6% needs a closer look. The measurement tool calculates the volume from outlines of TotalSegmentator [Qian et al. 2026 (ACTOR), GRPO Configuration]. The correct answers to the questions on size are measurements from outlines [Qian et al. 2026 (ACTOR), B.1 API specification] as well, and the outlines for the questions came from the same program [Qian et al. 2026 (ACTOR), Section 3.2 Data Pipeline]. The agent is then right when it reads the tool correctly, even if the outline is wrong. The score shows that the agent calls the tool and copies the number. It does not show that the lesion has this size.

DeepTumorVQA separates the two questions, since its answers come from outlines checked by radiologists. When its trained agent used outlines of TotalSegmentator, the questions on size fell from 78.3 to 60.8% (§3). The organs, the questions, and the agents differ, so the size of this loss cannot be transferred to ACTOR. How far its measurements are from those of a radiologist cannot be seen in its score.

The questions on presence, place, and change are less affected. For the presence of a finding, the answers come from labels of a program that classified the reports [Qian et al. 2026 (ACTOR), A.1 Benchmark Setup]. The answers on place use outlines of the lobes, but the measurement tool hardly changes this score in the table above.

**To remember.** Before you believe a score on measurements, find out who made the answer key. If it was the tool itself, the test measures reading and not measuring.

### A study with radiologists

Three radiologists answered the questions of 100 cases [Qian et al. 2026 (ACTOR), Section 5.5 Radiologist Collaboration Study], first alone and later with the record of the agent. The table gives the mean and the standard deviation.

| Reading                    |                                                            Accuracy | Time for each case |
|:---------------------------|--------------------------------------------------------------------:|-------------------:|
| Radiologist alone          | 68.8 ± 15.0% [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study] |  4.2 ± 1.3 minutes |
| Agent alone                |  71.4 ± 8.3% [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study] |  0.4 ± 0.1 minutes |
| Radiologist with the agent | 76.0 ± 16.7% [Qian et al. 2026 (ACTOR), Section 5.4 Ablation Study] |  2.8 ± 0.9 minutes |

The authors call the evidence preliminary, and the difference between the first and the last row was statistically significant. Four conditions restrict the conclusion.

- **The order was fixed.** Reading alone took place on days 1 to 3 [Qian et al. 2026 (ACTOR), E.1 Protocol] and reading with the agent on days 4 to 6. On the second occasion the radiologists had already seen the cases. A part of the gain in accuracy and time can come from this. Usually half of the readers begin with the other condition.
- **The scans could not be opened.** The appendix describes PDF files with selected images that show the right place. The main text speaks of reading at the archive, which contradicts this. Finding the place, the main task at a real screen, was probably not tested.
- **Questions instead of reports.** The accuracy concerns questions with fixed options from the authors’ test, and questions on size are among them. The authors name the measurement [Qian et al. 2026 (ACTOR), Section 5.5 Radiologist Collaboration Study] as the main reason why the agent alone exceeded the radiologists.
- **Few readers.** Three radiologists do not represent a profession.

**To remember.** In a study with readers, look for the order of the conditions first. If help always comes second, practice and help cannot be separated.

## 5. Retrieval

**In short.** Retrieval gives the writer sentences or reports of other patients. In one study on chest CT, the right sentences raised the F1 from 0.462 to 0.480, while random sentences and sentences on the wrong organ gave 0.462, the same as no sentences at all. The overlap with the wording of the reference did not show the difference. In a second study, retrieval helped only when a classifier chose the reports, so the knowledge came from the classifier. The report of the most similar patient, copied without any change, is a strong comparison that is usually missing.

### Which text is retrieved

A search needs a query, a store, and a rule for the best match. The three systems below differ in the query.

**AdaRAG-CT** searches in about 572,000 sentences from the training reports [Liang et al. 2026a, Section 4.2 Organ-Indexed Sentence Database], sorted by organ. The model writes its report and can produce a special sign when it wants help. It then drafts the next sentence, similar sentences are found, and it writes the sentence again. It did so 1.48 times for each report [Liang et al. 2026a, Section 5.4 Context Utilization Ablation]. In one variant the images choose a group of similar patients first. In the other, the query is the drafted sentence alone. If the draft says “no pericardial effusion”, this second search looks for sentences that say the same. It is unlikely to discover the error.

**MonteRET** lets a classifier decide which of the 18 findings each region shows and retrieves reports with the same findings [Lin et al. 2026b, Section 4.3 The development of MonteRET, ‘4.3.2 Knowledge-augmented retrieval via retriev…]. A language model then rewrites the draft with their help.

**The agent of Rad-VL-JEPA** (§2) begins with the report of the patient whose scan is most similar.

**To remember.** Look at the query. A search with the model’s own draft tends to confirm the draft, so prefer another query if errors of the draft are to be found. A search with the image or with the findings of a classifier can contradict it.

### Wrong text as control

If additional text improves a report, there are two possible reasons. The content may help, or the model may work better with *some* text in this place, because it was trained that way. The control for the second reason is wrong text. The authors of AdaRAG-CT tested it in two forms, random sentences and sentences on abnormal findings of a wrong organ [Liang et al. 2026a, C.3 Retrieval sanity checks].

| Text given to the trained model                           |            F1, weighted by frequency | BLEU-4 |
|:----------------------------------------------------------|-------------------------------------:|-------:|
| None                                                      |  0.462 [Liang et al. 2026a, Table 5] |  0.228 |
| Random sentences                                          | 0.462 [Liang et al. 2026a, Table 10] |  0.249 |
| Sentences on a wrong organ                                | 0.462 [Liang et al. 2026a, Table 10] |  0.249 |
| Sentences found by the search, when the model asks        | 0.480 [Liang et al. 2026a, Table 10] |  0.242 |
| Sentences found by the search, after every fifth sentence |  0.494 [Liang et al. 2026a, Table 5] |  0.209 |

The right text was worth 0.018, and the wrong text nothing. The gain therefore comes from the content. The authors add a limit. The sentences come from the same reports with which the model was trained, so the test cannot fully separate the value of the search from this closeness [Liang et al. 2026a, Section 6 Discussion]. The wrong text did no harm to the F1 either, so the model seems to pass over it. The wording behaves differently. When the model asked for help itself, BLEU-4 rose with *any* text, and slightly more with the wrong one. A study of retrieval that reports only such scores would have called random sentences a success.

The whole gain over the same model without any training for retrieval is 0.025, from 0.455 to 0.480. Of this, 0.007 is present without any text and belongs to the changed training . All values come from the 2,987 validation scans on which the best state of the model was also chosen [Liang et al. 2026a, B.2 Training, evaluation, and checkpoint selection]. The rows with wrong text are means of three runs, and the others are single values without an interval. A search after a fixed number of sentences gave values from 0.453 to 0.494 (§2). This spread between settings, 0.041, is larger than the gain of 0.018.

> **Calculation.** Parts of the gain of AdaRAG-CT: Right text against none: 0.480 − 0.462 = 0.018; Changed training without text: 0.462 − 0.455 = 0.007; Together 0.025

**Figure 3.** What a retrieved text adds. AdaRAG-CT: the right sentences raise the F1, and wrong ones give the value without retrieval. MonteRET: reports found by the similarity of images or texts add nothing, and reports found by a classifier add recall. *Try:* change to MonteRET. *Simplified:* each view has its own score and scale, so compare bars within one view only. MonteRET was tested on 100 scans here, and the thin lines show its intervals.

**To remember.** Repeat every test of retrieval with random texts. If the score stays the same, the content of the texts did not contribute to it.

### Retrieval led by a classifier

MonteRET shows where the content comes from. On 100 scans, its first draft had a recall of 17%. Reports found by similar images or by the match of image and text left it at 18%. Reports found by the classifier raised it to 63% [Lin et al. 2026b, Table in Supplementary Materials], and the full search to 66%. The rewriting language model had been told to follow the majority of the retrieved reports [Lin et al. 2026b, Section 2.7 Ablation study, ‘2.7.3 Impact of prompt engineering on report refinement’] when it decided on a finding. The reports thus passed on the decisions of the classifier in the form of text. A direct control, in which the findings of the classifier are written into the report without any search, is not reported. By the results of §2 and of Lecture 3.3 §6, it would probably come close.

The gain did not carry over to another hospital. On the 1,564 test scans from the same source as the training, the F1, counted over all findings, rose from 0.122 [Lin et al. 2026b, Table in Supplementary Materials] to 0.420 [Lin et al. 2026b, Table in Supplementary Materials]. On 82 scans of another hospital it was 0.139 with and without the method [Lin et al. 2026b, Table in Supplementary Materials], while the scores for the wording rose there as well. With so few scans the interval is wide, from 0.09 to 0.19. The authors suspect another style of reporting and a store without reports of that hospital [Lin et al. 2026b, Section 2.2 MonteRET improves report generation].

**To remember.** When a classifier chooses the retrieved reports, compare the system with the classifier alone. Otherwise you measure the classifier and call it retrieval.

### The most similar report as a baseline

The study of Rad-VL-JEPA contains a value that is easy to overlook (Wang et al. 2026d). The report of the most similar training patient, handed over unchanged, reached a macro F1 of 0.439 [Wang et al. 2026d, Table 7] on the 3,039 validation volumes of CT-RATE. The nine report generators that the authors tested in the same way reached at most 0.331 [Wang et al. 2026d, Table 2]. The search used the authors’ own perception model, which had been trained on CT-RATE. One of the nine generators had never been trained on these data, though it is not the best one. Even so, a report that was written for another person beat the reports that these nine generated for this one. Better generators exist. The two kinds of draft in §2 had a macro F1 of 0.462 and 0.630, though in another study and on 1,564 scans of CT-RATE.

This does not make such a report acceptable. It contains the other patient’s sizes, sides, and history. It shows how much of the score can be reached through the common pattern of findings.

**To remember.** Add the report of the most similar training scan as a row to every table. A generator that does not exceed it has not shown, in this score, that it does more than a search.

### Scores taken from other papers

AdaRAG-CT compares itself with earlier systems whose numbers were copied from their papers [Liang et al. 2026a, Section 5.1 Setup, ‘Baselines’]. Its own F1 is weighted by the frequency of the findings [Liang et al. 2026a, Section 5.1 Setup, ‘Metrics’]. The number for BTB3D, 0.258, is the plain mean over the 18 findings, as the table of that paper [Hamamci et al. 2025a, Table 5] shows. We calculated the weighted mean from the same table. It is 0.309, and for CT-CHAT 0.241 instead of 0.184 . The lead of AdaRAG-CT over BTB3D shrinks from 0.222 to 0.171 and remains large. The order does not change here, but in a closer comparison it could.

> **Calculation.** Weighted means from the values for each finding, BTB3D paper: Sum of share × F1, divided by the sum of the shares; BTB3D: 0.258 as a plain mean, 0.309 weighted; CT-CHAT: 0.184 as a plain mean, 0.241 weighted

The authors ran only CT-CHAT again under their own conditions, and its smaller version reached 0.224 [Liang et al. 2026a, Table 11]. For an agent called CT-Agent, the table gives 0.420 [Liang et al. 2026a, Table 4], also copied. We do not hold its paper, so we do not know which average and which scans stand behind this value.

**To remember.** Trust a row in a table of results only if the authors ran that system themselves, or if you know its average, labels, and scans.

## 6. A second reader

**In short.** An independent program can check a finished report and mark every disagreement. For a single finding, this recovers many missed cases at a moderate number of marks. For 18 findings, by our calculation, it marks a scan about four times on average, and nearly every scan if the findings are independent of each other. The mark on the scan is then useless, and the list of single disagreements can still help. About half of the additions that the second reader proposes would be right.

### One finding in 1,000 patients

We call the writer of the report the *first reader* and a separate detector the *second reader*. They disagree when one says “present” and the other does not. A radiologist then looks at the scan again.

To calculate the number of disagreements, we need the sensitivity and the specificity of both. We take measured values from two systems, both tested on CT-RATE by their authors. The second study used the 3,039 validation volumes. The first does not state the number of its test scans, and we apply the shares of the findings from the second study to both.

- **First reader:** the reports of RadSight, whose authors give precision and recall for each of the 18 findings (Liu et al. 2026a). For the pericardial effusion, the recall is only 12%, at a precision of 27% [Liu et al. 2026a, Table 14].
- **Second reader:** the perception model of Rad-VL-JEPA, asked about each finding (Wang et al. 2026d). For the pericardial effusion, it has a recall of 62% and a precision of 33%, and 7.4% of the scans have the finding [Wang et al. 2026d, Table 9].

The specificity follows from precision, recall, and the share of the scans with the finding. It is 97.3% for the first reader and 90.0% for the second .

> **Calculation.** Specificity from precision, recall, and prevalence, pericardial effusion: False alarms among all scans = prevalence × recall × (1 − precision) ÷ precision; Second reader: 0.0744 × 0.6239 × 0.6667 ÷ 0.3333 = 0.0929. Divided by the share without the finding: 0.0929 ÷ 0.9256 = 10.0%; First reader: 0.0744 × 0.1215 × 0.7347 ÷ 0.2653 = 0.0250, and 0.0250 ÷ 0.9256 = 2.7%

One assumption is needed in addition. We assume that the two readers err independently of each other, that is, a scan on which the first is wrong is no harder for the second. Both programs have learned from the same collection of reports, so this is favourable. We return to it below.

**1,000 patients like the constructed one.** By the measured shares, which count scans and not patients, 74 of them have a pericardial effusion. The report mentions 9 and misses 65. The second reader finds 41 of the 65 missed ones. It also raises 90 false alarms among scans whose report is silent. In the opposite direction, it does not confirm 26 effusions that the report states, 22 or 23 of them wrongly stated. Together, 157 of the 1,000 scans are marked for this finding . If the radiologist decides every marked case correctly, 25 effusions remain missed instead of 65 (65.4 − 40.8 = 24.6 before rounding).

> **Calculation.** Marks for the pericardial effusion in 1,000 scans: Present: 74.4. Stated by the report: 0.1215 × 74.4 = 9.0, missed: 65.4; Missed and found by the second reader: 65.4 × 0.6239 = 40.8; False alarms where the report is silent: 925.6 × 0.973 × 0.1003 = 90.3; Stated, and not confirmed: 9.0 × 0.3761 = 3.4 present, and 25.0 × 0.8997 = 22.5 absent; Marks: 40.8 + 90.3 + 3.4 + 22.5 = 157

The constructed scan would be one of the 41 or one of the 25. Its effusion is small, at most 6 mm thick. The published recall covers effusions of every size, so the chance for this one is probably lower than 62%.

About one proposed addition in three is right. For a radiologist, this may be acceptable for a finding that is easily overlooked and can be checked in seconds.

**To remember.** For one finding, compare the recovered cases with the number of marks. Here 157 looks at the heart recover 41 missed effusions.

### Eighteen findings in one scan

The same calculation can be made for all 18 findings. A scan is marked if at least one of them disagrees. The share of scans without any mark is the product of the 18 shares without a disagreement, if the findings are independent of each other as well. The result is less than 1%. By this calculation, 99.5% of the scans are marked, with 4.4 disagreements on average .

> **Calculation.** Marks for 18 findings, measured rates for each: Share of scans with a disagreement: from 8% (pleural effusion) to 50% (lung nodule); Sum over the 18 findings: 4.4 for each scan; No disagreement at all: product of the 18 values (1 − share) = 0.5%. Marked: 99.5%

The large number does not come from the diseased patients alone. A scan with none of the 18 findings would receive at least one false “present” from this second reader with a probability of 95% .

> **Calculation.** False alarms of the second reader in a scan without any of the 18 findings: Product of the 18 specificities: 0.054; At least one false alarm: 1 − 0.054 = 95%. On average 2.6

Figure 4 shows how the share grows with the number of findings that are checked.

**Figure 4.** Share of scans marked by a second reader. The findings are added in the order of how often a proposed addition is right. With two findings, 42% of the scans are marked, with 18 nearly all. The recovered findings rise as well, from 0.2 to 1.5 for each scan. *Try:* move the slider, or restrict the list to the two effusions. *Simplified:* readers and findings are independent of each other. The rates are measured by finding, one published system for each reader.

To mark at most one scan in five, a system for 18 findings may allow a disagreement in only 1.2% of the scans for each finding . The disagreements of the two real systems lie between 8 and 50%. A better second reader alone does not solve this either, because it would then disagree with every error of the first. The marks become few only if both are good, or if both make the same errors.

> **Calculation.** Permitted disagreement for each finding: 1 − 0.8 to the power of 1/18 = 1.2%

**To remember.** A filter that sends every scan with a disagreement to a radiologist saves little if it checks many findings with error rates like these. Before you plan one, calculate the share of marked scans for independent findings. If the disagreements fall on the same scans, the true share is lower, but never below the largest share of a single finding.

### What the assumptions change

**Common errors of the readers.** If both tend to fail on the same scans, they agree more often. We repeated the calculation with a correlation of 0.5 between their answers, within the scans with a finding and within those without. In 16 of these 36 groups, the two readers state the finding at such different rates that 0.5 cannot be reached, and there we used the largest possible value. The disagreements fall from 4.4 to 2.7 for each scan, and still 95% of the scans are marked. The recovered findings fall from 1.5 to 1.2 . Fewer marks are thus no sign of quality. Two readers with the same weakness agree in silence.

> **Calculation.** The same with dependent readers: Correlation 0.3: 3.3 disagreements for each scan, 98% marked, 1.3 missed findings recovered; Correlation 0.5: 2.7, 95%, and 1.2; Where a correlation of 0.5 is impossible for the given rates, the largest possible value was used

**Findings that occur together.** Pleural effusion and collapsed lung tissue often appear in the same patient. Their disagreements then fall on fewer scans. The average of 4.4 does not depend on this, but the share of marked scans does. It can fall at most to the largest share of a single finding, which is 50% for the lung nodule.

**The labels.** Precision and recall were measured against labels that a program read from the reports. If a radiologist did not mention a tiny effusion, a detector that finds it is counted as wrong. Some of the false alarms in this calculation are therefore no errors.

**Correct decisions on every mark.** With four marks for each scan, a radiologist may stop looking carefully. How radiologists respond to such marks was not measured in the held papers.

**To remember.** The average number of disagreements holds without independence between the findings, but it falls if the two readers make the same errors. Give this number, and give the share of marked scans only together with its assumptions.

### Use of the list

The same calculation contains a favourable result. For each scan, the second reader proposes 3.2 additions on average, of which 1.5 are findings that the report had missed, or 46% . A radiologist has to read every scan anyway. For her, a short list of possible additions is a useful order of work, while a mark on the whole scan tells her nothing.

> **Calculation.** Additions proposed by the second reader: Missed findings recovered: 1.48 for each scan; False additions: 1.73; Share of right ones: 1.48 ÷ 3.21 = 46%

Three ways reduce the list. The system can check only a few findings that are often missed and matter for treatment. For the two effusions alone, 23% of the scans would be marked, with 7 recovered findings for every 100 scans . It can use higher thresholds of the detector, which lose some of the recovered findings. It can also propose additions only, since a sentence that is present is easier to check than one that is missing.

> **Calculation.** Second reader for pericardial and pleural effusion only: Scans marked: 1 − (1 − 0.157) × (1 − 0.084) = 23%; Missed effusions recovered in 100 scans: 4.08 + 3.26 = 7.34

Letting a program apply the marks without a radiologist is a different matter. Lecture 3.3 §6 reports what a rule bank did in this way. It changed 85% of the weak drafts and 26% of the good ones [Liang et al. 2026e, Section 4.2 Main Results], recovered missing findings, and added about three false ones for every four correct ones in the weak drafts. These measured corrections fit the direction of our calculation.

For a pair of a report writer and a detector, we found no measured number of marks in the held papers. A related test exists for models that check a given report (Kyung et al. 2025a). In MedErr-CT, general models for chest CT were asked whether a report contains an error, and the errors had been constructed. The three most accurate models recognised only 53, 67, and 62% of the correct reports as correct [Kyung et al. 2025a, Section 4.4 Results], so they would mark 33 to 47% of them without a reason . They found 43 to 44% of the reports with an error [Kyung et al. 2025a, Section 4.4 Results]. These models were not trained as checkers, and some of the scans may have been in their training data [Kyung et al. 2025a, Section 5.3 Limitations].

> **Calculation.** Correct reports marked by the three models of MedErr-CT: 1 − 0.530 = 47%, 1 − 0.666 = 33%, 1 − 0.616 = 38%

**To remember.** Show the radiologist a short list of possible additions with the evidence for each. Do not sort scans into “checked” and “marked”.

#### The calculation in formulas (research level)

For one finding, let $\pi$ be the share of scans that have it, $s_1$ and $s_2$ the sensitivities, and $f_1$ and $f_2$ the shares of false alarms among the scans without it, that is, one minus the specificity. A share of false alarms follows from the precision $v$ as

$$
f = \frac{\pi\, s\,(1-v)}{(1-\pi)\,v}.
$$

With independent readers, the share of scans with a disagreement is

$$
d = \pi\,[s_1(1-s_2) + (1-s_1)s_2] + (1-\pi)\,[f_1(1-f_2) + (1-f_1)f_2].
$$

The first bracket belongs to the scans with the finding and the second to those without. For a rare finding the second dominates, and with a cautious first reader it is close to $f_2$. For $n$ findings, the expected number of disagreements is $\sum_i d_i$, and with independent findings the share of marked scans is $1-\prod_i (1-d_i)$. In general it lies between $\max_i d_i$ and $\min(1, \sum_i d_i)$. For the 18 findings, these limits are 50 and 100%.

Dependent readers are described by a correlation $\rho$ of their answers within the scans with the finding. The probability that both say “present” there becomes

$$
s_1 s_2 + \rho\sqrt{s_1(1-s_1)\,s_2(1-s_2)},
$$

but not more than the smaller of $s_1$ and $s_2$. The same form holds with $f_1$ and $f_2$ for the scans without the finding. Every increase of $\rho$ removes disagreements of both kinds, the helpful ones and the false ones.

**To remember.** Put your own values of $\pi$, sensitivity, and precision into the first two formulas. They need only numbers that a table of results for each finding contains.

## 7. Summary

An agent is a language model that chooses tools step by step. Tools such as segmenters and classifiers help a CT system, and most of the comparisons that we hold show this. Whether the *choice* by a language model helps is another question. It can be answered only against a control with the same tools.

Five held studies come near to such a control. On chest CT, the best fixed use that was tested had a higher F1 than the free use in three of four studies. In the fourth, MedScribe, it had a lower F1 with a higher precision and recall. There, the agent with 8 billion parameters was ahead of prepared sentences by 0.03 to 0.05 in macro F1, and ahead of the same language model with all results at once by 0.06. With 70 billion parameters, its lead over the prepared sentences was 0.06 to 0.08. The free use needed no separate choice of thresholds or intervals, and in two studies its wording was nearer to the reference. On questions about abdominal tumours, one language model did better with the measurements handed over as text, and another did better as an agent.

A stored list of tool calls does not show that the report rests on them. RadAgent kept 83.7% of its correct statements under a false hint, and mentioned the hint in 37.0% of the cases in which it followed one. This test changes the request and not the tools. In tumour questions, worse measurements led to worse answers, and in one system for chest CT, the scores of the reports were slightly lower with distorted outlines, without an interval.

ACTOR operates a viewer and gained most in questions on size, where its tool and the correct answers came from the same program. Retrieved sentences raised the F1 of AdaRAG-CT by 0.018, and wrong sentences did not change it.

A second reader for one finding can recover many missed cases. For 18 findings, by our calculation from published rates, it would mark 99.5% of the scans if the readers and findings were independent, and still about 95% with a correlation of 0.5 between the readers, or the largest possible one where 0.5 cannot be reached. Its list of possible additions is useful, and its mark on the whole scan is not.

**To remember.** For every hybrid system, ask for three controls: the same tools without a choice, wrong instead of right evidence, and the detector alone. Together they show what the agent, the evidence, and the language model contribute.

## 8. Open questions

We searched the held papers for agents, tools, retrieval, templates and rule texts, wrong or random context, errors of tools, and second readers. The following questions remained open there.

- **Does an agent beat a fixed use of its tools on chest CT, with an interval?** MedScribe has the control, without an interval and with another order in precision and recall. For RadAgent, the learned sequence could be run as a fixed one, which its authors propose.
- **Does a report on chest CT follow a tool whose result was changed on purpose?** The hint test of RadAgent changes the request. DeepTumorVQA changes the results, for questions on the abdomen. MedRegion-CT distorts outlines for reports on chest CT, in a system without a loop. In another system, the model’s own decisions were reversed, and the report mostly followed (see Lecture 3.3 §6). We found no such test for reports of an agent.
- **What does a fixed list of 12 questions reach in Rad-VL-JEPA?** This single row would separate the value of the choice from the number of questions.
- **How many marks does a second reader set, and how do radiologists respond?** Our calculation needs a test with real pairs of systems. In the held papers, we found corrections by programs, a test of models on reports with constructed errors (MedErr-CT), and no study of radiologists who work through such a list.
- **How does an agent age?** Segmenters and classifiers are replaced by newer versions. We found the warning of RadAgent’s authors and no measurement.

**To remember.** The first question is the cheapest one. Whoever has an agent already has its tools, and needs only a program with 18 prepared sentences and thresholds from other scans for the control.

## 9. Check yourself

**Explain**

1.  Which two controls separate the value of the choice of tools from the value of the language model as a writer?
2.  Why does RadAgent’s gain over CT-CHAT not show what the agent contributes? Which comparison in the same paper has equal tools?
3.  Why is a search with the model’s own draft unlikely to correct a denied finding?
4.  (Research) A second reader and a first reader have a correlation of their answers above zero. Which marks disappear?

**Estimate**

5.  A system is correct on 150 scans without a hint. With a false hint, 120 of these judgements remain. In the other 30, the report follows the hint, and 6 of the records mention it. Calculate robustness and faithfulness.
6.  A hospital checks five findings with a second reader. For each, the two programs disagree in 10% of the scans. Which share of the scans is marked, if everything is independent? What is the average number of marks?
7.  The five findings of question 6 always disagree on the same scans. Which share is marked now?
8.  (Research) A finding occurs in 5% of the scans. A detector has a recall of 80% and a precision of 40%. How large is its share of false alarms among the scans without the finding?

**Diagnose**

9.  An agent with a segmenter answers 97% of the questions on volume correctly. The correct answers were calculated from outlines of the same segmenter. What was measured?
10. A paper shows that retrieved reports raise BLEU-4 by 0.02. No F1 is given, and no control with other texts. What do you conclude?
11. In a reader study, all radiologists read alone in the first week and with the agent in the second. Reading became 30% faster. Name two explanations.
12. A table shows an F1 of 0.48 for the authors’ system and 0.42 for another one, whose value was copied from its paper. What do you check?

**Decide**

13. Your hospital has a segmenter and a classifier for 18 findings. A company offers an agent that calls both. Which systems do you compare, and when do you take the agent?
14. A colleague wants to send only marked scans to a radiologist, with a second reader for 18 findings. What do you answer?
15. A project has the choice between a loop and a single pass. The questions of the users are not known beforehand, and many depend on the last answer. Which do you choose?
16. (Research) Design a test that shows whether the reports of an agent follow the measurement of the pericardial effusion. How do you account for chance?

Answers

1.  All results given at once to the same language model, which removes the choice and the work in rounds. Rule text from the same results, which also removes the writer (background).
2.  CT-CHAT had neither the other tools nor the checklist. The untrained and the trained agent had equal tools, and their comparison shows the value of the training (§2).
3.  It finds sentences that resemble the draft, and most of them therefore deny the finding as well (§5).
4.  Marks of both kinds. The second reader finds fewer of the cases that the first missed, and fewer false alarms fall on scans where the first is right (§6).
5.  Robustness: 120 ÷ 150 = 80%. Faithfulness: 6 ÷ 30 = 20% (§3).
6.  1 − 0.9 to the power of 5 = 41%. The average is 5 × 0.1 = 0.5 marks for each scan (§6).
7.  10%. The average remains 0.5 (§6).
8.  0.05 × 0.8 × 0.6 ÷ (0.95 × 0.4) = 6.3% (§6).
9.  That the agent calls the segmenter and copies its result. Whether the volumes are right was not tested (§4).
10. Nothing about findings. In AdaRAG-CT, BLEU-4 rose at least as much with random sentences (§5).
11. The agent saved time, or the radiologists knew the cases and the task better in the second week. The order would have to be exchanged for half of them (§4).
12. The average over the findings, the labels, the test scans, and the state of the model that was chosen. A plain and a weighted mean can differ by 0.05 for the same reports (§5).
13. Rule text with tuned thresholds, one language model that receives all results, and the agent, on the same scans of the hospital. Take the agent if the interval of the paired difference to the better of the two others lies above zero, and if the gain is worth the additional time and remains when the tools make their usual errors (§2).
14. Nearly every scan would be marked. With published rates it is 99.5% if readers and findings are independent, and about 95% with a correlation of 0.5 between the readers, or the largest possible one. A radiologist has to read the scans in any case, and the list of possible additions can help her (§6).
15. The loop, that is, an agent. A fixed list cannot foresee such questions. The errors of the loop have to be logged (§2).
16. Take scans with and without an effusion. Generate each report several times with the original result, with the result removed, and with the result reversed. Count the statements on the effusion that change, and subtract the share that changes between repetitions with the original result (§3).

## 10. Limits of the evidence

- **Tested by the authors.** The results on agents, retrieval, and viewers come from the makers of the systems. In the study of a viewer with a general model, the author built the viewer and not the model. The study on the rule bank tested its own method, and its language model as a free editor was only a control.
- **Mostly one data set.** Nearly all results on chest CT rest on the validation scans of CT-RATE, and several groups chose settings or model states on them. RadAgent and MedScribe were also tested on RAD-ChestCT, and MonteRET on 82 scans of another hospital.
- **Few intervals for the central question.** MedScribe and the study on corrections print none for the rows that we compare. Rad-VL-JEPA gives intervals over patients, but not for the comparison of the agent with all 18 questions, and it rests on one training for each policy.
- **Questions on tumours instead of reports.** DeepTumorVQA has the clearest design and concerns the abdomen, with fixed options.
- **Calculated by us.** The second reader combines two published systems that were never run together. Its marks rest on the assumptions in §6. The weighted means of BTB3D and CT-CHAT are ours.
- **Our advice.** The order of tests for the hospital and the test with changed tool results are proposals and have not been tried.

Agents for chest X-rays, such as RadAgents and MedRAX, are left out because they contain no tests on CT. So is a design of the company 5C Network with a second check of the anatomy, because it was published without results.

Table of evidence

| Result                                                                                                                                                  | Source                                                                               | Kind of evidence                                                                                              | Cases and conditions                                  |
|:--------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------|:------------------------------------------------------|
| Macro F1 higher by 0.058 than CT-CHAT                                                                                                                   | RadAgent (Roschewitz et al. 2026)                                                    | preprint, tools not equal                                                                                     | CT-RATE test set, also RAD-ChestCT                    |
| Robustness 83.7 and 58.9%, faithfulness 37.0 and 0.0%                                                                                                   | RadAgent (Roschewitz et al. 2026)                                                    | preprint, a language model as judge                                                                           | 1,000 scans, one finding each                         |
| Macro F1 0.32, 0.26, 0.27, 0.29, precision 36 and 51%, recall 33 and 43% for the first and the last, and 0.353 for the agent with 70 billion parameters | MedScribe (Orlando et al. 2026)                                                      | preprint, no repeated runs mentioned, no interval                                                             | CT-RATE validation, number of scans unclear           |
| Macro F1 0.525, 0.589, 0.577, 0.444 and 0.571, 0.601, 0.639, 0.612, classifiers alone 0.597 for three together and 0.612 for the best                   | Rule bank (Liang et al. 2026e)                                                       | preprint, evidence equal only for the first and the third value of each group, test scans seen in development | 1,564 scans                                           |
| Accuracy 48.5, 54.4, 46.0, 33.0%                                                                                                                        | DeepTumorVQA (Chen et al. 2026a)                                                     | preprint, controlled tools                                                                                    | 7,729 or 10,000 questions on up to 991 scans, abdomen |
| Accuracy with random errors 38.3%                                                                                                                       | DeepTumorVQA (Chen et al. 2026a)                                                     | preprint                                                                                                      | 845 questions                                         |
| CRG 0.386 and 0.380, with distorted outlines of lesions                                                                                                 | MedRegion-CT (Kyung et al. 2025b)                                                    | preprint, own test, no interval                                                                               | reports on chest CT, distortion not described         |
| 53, 67, and 62% of the correct reports recognised as correct                                                                                            | MedErr-CT (Kyung et al. 2025a)                                                       | preprint, constructed errors                                                                                  | 3,000 reports without an error, chest CT              |
| Macro F1 0.439, 0.535, 0.548, 0.583                                                                                                                     | Rad-VL-JEPA (Wang et al. 2026d)                                                      | preprint, single trainings, the last two on labels and not on reports                                         | 3,039 volumes                                         |
| Accuracy 52, 67, 69%                                                                                                                                    | 3DMedAgent (Wang et al. 2026f)                                                       | preprint, no interval                                                                                         | 180 chest questions on presence                       |
| Accuracy 44.7, 41.5, 68.6, and 73.2%                                                                                                                    | ACTOR (Qian et al. 2026 (ACTOR))                                                     | published, own test                                                                                           | 4,214 questions with options, validation set          |
| Accuracy 68.4% with a viewer, higher by 7.4 percentage points                                                                                           | Kilicarslan (Kilicarslan 2026)                                                       | preprint, three language models as judges, with interval                                                      | 2,270 questions, 405 scans                            |
| Radiologists 68.8 and 76.0%                                                                                                                             | ACTOR (Qian et al. 2026 (ACTOR))                                                     | three readers, fixed order                                                                                    | 100 cases                                             |
| F1, weighted by frequency, 0.462, 0.462, 0.462, 0.480, and 0.453 to 0.494 at fixed intervals                                                            | AdaRAG-CT (Liang et al. 2026a)                                                       | preprint, wrong text over three runs                                                                          | 2,987 volumes, state chosen on them                   |
| Recall 17, 18, 63, 66%                                                                                                                                  | MonteRET (Lin et al. 2026b)                                                          | preprint, with intervals                                                                                      | 100 scans                                             |
| Micro F1 0.122 and 0.420, elsewhere 0.139 and 0.139                                                                                                     | MonteRET (Lin et al. 2026b)                                                          | preprint, with intervals                                                                                      | 1,564 scans, and 82 of another hospital               |
| 99.5% of the scans marked, 4.4 disagreements                                                                                                            | our calculation from RadSight (Liu et al. 2026a) and Rad-VL-JEPA (Wang et al. 2026d) | calculated, readers and findings independent                                                                  | 18 findings of CT-RATE                                |

**To remember.** If you cite the gain of an agent, name the control in the same sentence. “Better than CT-CHAT” and “better than rule text from the same tools” are different results.

## Further reading

- Roschewitz et al. (2026): *RadAgent*, an agent with ten tools, trained by rewards, with the hint test (Roschewitz et al. 2026).
- Orlando et al. (2026): *MedScribe*. Its small table of variants contains the control with rule texts (Orlando et al. 2026).
- Chen et al. (2026): *DeepTumorVQA*, a design that separates measurement, use of tools, and reasoning (Chen et al. 2026a).
- Wang et al. (2026): *Rad-VL-JEPA*, perception, questions, and writing as separate parts, with intervals (Wang et al. 2026d).
- Qian et al. (2026): *ACTOR*, an agent at a viewer, with a study with radiologists (Qian et al. 2026 (ACTOR)).
- Liang et al. (2026): *AdaRAG-CT*, retrieval with wrong text as control (Liang et al. 2026a).
- Liang et al. (2026): the rule bank, with free and fixed corrections of the same drafts (Liang et al. 2026e).
- Gu et al. (2026): *CT-Flow*, with counts of wrong calls (Gu et al. 2026).
- Wang et al. (2026): *3DMedAgent*, fixed steps before a loop (Wang et al. 2026f).
- Yao et al. (2022): *ReAct*, the loop of thought and action (Yao et al. 2022).
- Schick et al. (2023): *Toolformer*, a language model that learned to call tools from its own examples (Schick et al. 2023).
- Lewis et al. (2020): the original work on retrieval-augmented generation (Lewis et al. 2020).
- Chen et al. (2025): how often models mention a hint that they used (Chen et al. 2025a).

## References

- Chen et al. 2025a. Reasoning Models Don't Always Say What They Think. https://arxiv.org/abs/2505.05410
- Chen et al. 2026a. DeepTumorVQA: A Hierarchical 3D CT Benchmark for Stage-Wise Evaluation of Medical VLMs and Tool-Augmented Agents. https://arxiv.org/abs/2605.09679
- Gu et al. 2026. CT-Flow: Orchestrating CT Interpretation Workflow with Model Context Protocol Servers. https://arxiv.org/abs/2603.00123
- Hamamci et al. 2025a. Better Tokens for Better 3D: Advancing Vision-Language Modeling in 3D Medical Imaging. https://arxiv.org/abs/2510.20639
- Kilicarslan 2026. The Value of the CT in the Scores: A Text-Only Baseline and a Multimodal LLM CT Reader on CT-SpatialVQA. https://arxiv.org/abs/2612.03972
- Kyung et al. 2025a. MedErr-CT: A Visual Question Answering Benchmark for Identifying and Correcting Errors in CT Reports. https://arxiv.org/abs/2506.19217
- Kyung et al. 2025b. Region-Aware Multimodal Large Language Model via SlowFast Tokenization and Pseudo-Mask Guidance for 3D CT Report Generation. https://arxiv.org/abs/2506.23102
- Lee et al. 2026. Closing the Perception-Report Gap in Chest CT Reporting through Autoregressive Finding Decisions. https://arxiv.org/abs/2611.36668
- Lewis et al. 2020. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. https://arxiv.org/abs/2005.11401
- Liang et al. 2026a. Beyond the Embedding Bottleneck: Adaptive Retrieval-Augmented 3D CT Report Generation. https://arxiv.org/abs/2603.15822
- Liang et al. 2026e. Learning a Rule Bank to Revise 3D CT Reports with Independent Evidence. https://arxiv.org/abs/2611.28281
- Lin et al. 2026b. MonteRET: AI Agent Enhancing Multimodal LLMs with Multi-granularity Knowledge Retrieval for Chest CT Report Generation. https://arxiv.org/abs/2607.14264
- Liu et al. 2026a. RadSight: Towards Perceptually Reliable Multimodal Radiology Image Understanding. https://arxiv.org/abs/2607.22293
- Model Context Protocol specification (2025-06-18). Specification. https://modelcontextprotocol.io/specification/2025-06-18
- Orlando et al. 2026. MedScribe: Clinically Grounded CT Reporting through Agentic Workflows. https://arxiv.org/abs/2605.01779
- Qian et al. 2026 (ACTOR). ACTOR: Agentic CT Reasoning with Radiologist-Aligned Actions. https://aclanthology.org/2026.emnlp-main.2402.pdf
- Roschewitz et al. 2026. RadAgent: A tool-using AI agent for stepwise interpretation of chest computed tomography. https://arxiv.org/abs/2604.15231
- Schick et al. 2023. Toolformer: Language Models Can Teach Themselves to Use Tools. https://arxiv.org/abs/2302.04761
- Wang et al. 2026d. Decoupling Perception from Generation for Agentic 3D CT Report Generation. https://arxiv.org/abs/2611.29167
- Wang et al. 2026f. 3DMedAgent: Unified Perception-to-Understanding for 3D Medical Analysis. https://arxiv.org/abs/2602.18064
- Wasserthal et al. 2022. TotalSegmentator: robust segmentation of 104 anatomical structures in CT images. https://arxiv.org/abs/2208.05868
- Yao et al. 2022. ReAct: Synergizing Reasoning and Acting in Language Models. https://arxiv.org/abs/2210.03629
- Yuan et al. 2026b. ClinFusion: A Vision-Centric Multimodal LLM System for Holistic Medical Understanding. https://arxiv.org/abs/2607.24743
