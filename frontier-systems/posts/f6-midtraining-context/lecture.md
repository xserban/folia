# Mid-training and long context

Source: https://xserban.github.io/folia/frontier-systems/posts/f6-midtraining-context/ · Version 0.26 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Mo et al. 2025, I Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains which data a model reads at the end of pretraining, how a team tests them with small runs, how a model is trained on long inputs, and how much of a long input it then uses. This lecture builds on Lectures 1.1, 2.3, 3.1, and 6.0.*

## Introduction

Pretraining gives a model most of what it knows. It reads trillions of tokens, most of them from the web, in short sequences of a few thousand tokens (see Lecture 2.3). Two kinds of training usually follow before the model learns to answer questions in supervised fine-tuning (see Lecture 6.0). The first is *mid-training*, a short stage on a selected mixture of data: mathematics, code, questions with answers, and examples of reasoning. The second is *context extension*, a stage on long documents, after which the model accepts inputs of tens or hundreds of thousands of tokens.

Both stages are small. In Olmo 3 7B, the model whose stages are best documented, they take less than 3% of the training tokens. Both nevertheless decide properties that users notice: the mid-training stage of Olmo 3 7B raised its score in mathematics from about 24 to about 60 (§1), and extension decides how long a document the model can be given.

Two questions carry the lecture. The first is which data a model should read at the end of pretraining, and how a team finds out with small runs whether a source of data helps. The answer depends on a comparison and on the noise of a test, and both can be worked out with a test of 200 questions. The second question is how much of a long context a model really uses. A model that accepts 128,000 tokens may answer questions about a sentence 100,000 tokens back and fail at questions that need two facts from far apart. Each question is first worked out on a small case with plain numbers, and the published recipes come after it.

Running examples in this lecture are Olmo 3 7B, whose report describes every stage, and ProLong, a study that extended Llama 3 8B in controlled comparisons. The small example of Lecture 6.0, the question “What is 12 × 7?”, returns in §4, where the facts it needs stand far apart in a long document. Lecture 10.1 §4 follows the same two stages in the larger Olmo 3 32B.

**Outline.** The background section defines the two stages and the difference between the length a model accepts and the length it uses. §1 shows how the data of mid-training are tested, from three short runs to the complete mixture. §2 explains why extension needs long documents and how they are mixed with short ones. §3 counts the cost of long sequences and compares the count with measured time. §4 asks how much of the context a model uses, and compares the tests that measure it. §5 treats the order of the stages and the checks after each of them.

**To remember.** Mid-training chooses data for abilities, and extension teaches long inputs. For both, a team needs a small test whose result it can trust.

## Background: stages, sequences, and the length of a context

**In short.** Mid-training continues pretraining on a smaller, selected mixture, usually while the learning rate falls. Context extension trains on longer sequences. Documents are packed into sequences of fixed length, and a mask keeps them apart. The claimed context of a model is the length it accepts, and an effective context is the length up to which it passes a stated test.

### Two stages after pretraining

A survey of the field describes mid-training as the stage that links general pretraining with supervised fine-tuning for particular tasks, and calls it crucial [Mo et al. 2025, I Introduction]. It sorts the work into the composition of the data, the schedule of the learning rate, and the extension of the context [Mo et al. 2025, Abstract]. This lecture treats data and length. Learning-rate schedules are the subject of Lecture 3.6 §4.

The stage often coincides with the end of the schedule, in which the learning rate falls towards zero. This fall is called an annealing phase, and a short run that does only this is an *anneal*. The fall itself can improve some scores without any new data, so a test of data has to separate the two effects (§1). Lecture 2.3 §5 discusses why data read at this point may matter more than data read earlier. It concludes that a stronger effect of late data is plausible but untested, and this lecture relies on two reasons that hold without it. A small source has a large share in a small stage, and a stage that starts from a finished checkpoint can be repeated cheaply with other data.

Olmo 3 7B read 5.93 trillion tokens [Olmo Team 2025 (Olmo 3), Table 35] in pretraining, then 100B high-quality tokens [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining] in mid-training, and then 50 billion tokens in a stage that extended its context from 8,192 to 65,536 tokens [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension]. The two later stages are 1.6% and 0.8% of its tokens.

> **Calculation.** Share of the two stages of Olmo 3 7B: Mid-training: 100 ÷ (5,930 + 100 + 50) billion tokens = 1.6%; Extension: 50 ÷ 6,080 = 0.8%

**To remember.** Mid-training and extension are short stages at the end of pretraining. Their data are selected for particular abilities, while those of pretraining are selected mainly for general quality.

### Documents in sequences

A training step processes sequences of a fixed number of tokens, for example 8,192. Documents have all lengths, so several short documents are placed one after another in a sequence, and a long one is cut into pieces. This is document packing. Without further care a token could then attend to the end of an unrelated document before it. An attention mask prevents this. In Llama 3, the tokens of one document could not attend to those of another in the sequence [Grattafiori et al. 2024, Section 3.2 Model Architecture]. With such a mask, a token can relate to nothing outside its own document, whatever the length of the sequence.

**To remember.** A long sequence trains long-range attention only if it holds a long document. Short documents packed together stay short.

### Claimed and effective context

The *claimed context* is the length that a model’s developer says it supports, usually the length of the longest training sequences or a little more. It states what the model accepts. Whether the model uses the whole input is a separate question. An *effective context* is the longest length at which the model still passes a stated test with a stated threshold. It therefore belongs to a test, and the same model has several effective lengths (§4). Position encodings and the methods that let a model read beyond its training length are explained in Lecture 3.1 §4, and attention whose cost grows more slowly with the length in Lecture 3.2.

**To remember.** Say “effective context” only together with the test, the threshold, and the length at which it was measured.

## 1. Choosing the data of mid-training

**In short.** A source of data is tested by a short run from a finished checkpoint, which is compared with an equal run on general data only. Without this second run, whatever the falling learning rate contributed is credited to the data. With 200 questions, a difference of 15 points is clear, and one of 3 points usually is not. Sources that win alone are then combined into whole mixtures, which gain in some abilities and lose in others. Candidates should also be compared after the same short fine-tuning run, because scores of the base model did not predict the final result in one study.

A team that prepares the last stage of pretraining has dozens of candidate sources: rewritten mathematics, filtered code, questions generated from Wikipedia, examples of reasoning. A full run of the stage reads 50 to 100 billion tokens in the 7B models of the OLMo team, and several hundred billion or more in larger models (§3), so the sources cannot be tried one by one in full runs. The OLMo team instead trains for a few billion tokens from a finished checkpoint and compares scores.

### What the stage adds

The data of mid-training are selected for abilities that web data train only weakly. Olmo 3’s report names five aims: better mathematics and code, better access to the model’s knowledge through questions with answers, and an early start on following instructions and on reasoning before post-training [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘3.5.2 Capability Improvements for Final Data Mix’].

In the 100-billion-token mixture of Olmo 3 7B, mathematics has 19% of the tokens, code 20%, questions with answers 14%, examples of reasoning 8%, instructions 6%, and filtered web pages and papers the remaining third. Its aggregate score in mathematics rose from 23.5 [Olmo Team 2025 (Olmo 3), Table 13] after pretraining to 59.8 [Olmo Team 2025 (Olmo 3), Table 13] after mid-training, and in code from 19.8 to 31.9. Both gains also contain whatever the falling learning rate contributed by itself, which the report does not state for this stage.

The shares, rounded and summed by us, show the purpose of the stage. A source of mathematics of 10 billion tokens would be less than 0.2% of 6 trillion tokens of pretraining. In a stage of 100 billion tokens it is a tenth of what the model reads.

**To remember.** Mid-training gives small, targeted sources a large share. A gain over the whole stage also contains any effect of the falling learning rate.

### A test with three short runs

The simplest test trains the finished checkpoint for a few billion tokens on a mixture of the candidate and general web data, and compares a score before and after. The following example has invented numbers. It uses a test of 200 questions in mathematics, the size of the development set that OLMo 2 used.

The checkpoint answers 60 of the 200 questions correctly, 30%. After a short run on web data and candidate source A, it answers 100, or 50%. The gain of 20 points is not the gain of source A. A third run with the same schedule of the learning rate and the same number of tokens, but on web data alone, answers 70 questions. The falling learning rate and further training thus give 5 points, and source A gives the remaining 15. A second candidate, B, reaches 76 questions, 3 points above web data alone.

> **Calculation.** Gains in the small example, 200 questions: Against the checkpoint: 100 − 60 = 40 questions, or 20%; Web data alone: 70 − 60 = 10 questions, or 5%; Due to source A: 100 − 70 = 30 questions, or 15%; Due to source B: 76 − 70 = 6 questions, or 3%

The run on web data alone is the comparison that matters. Without it, a team would credit to every candidate the 5 points that were reached with no new data. How large this part is has to be measured for each score, and it can be zero. An anneal of OLMo 2 on its pretraining mixture raised all averages of general benchmarks [OLMo et al. 2024, Section 4.3 Dolmino Mix 1124 : High Quality Sources, ‘Math’], whereas its score in mathematics fell from 28.5 to 27.0 [OLMo et al. 2024, Table 11].

A score on 200 questions is also uncertain. If the questions are seen as a sample from many possible questions of the same kind, each score has a standard error, and so does the difference between two scores (see Lecture 1.6 §4 and Lecture 8.1). For a score of 35% and one of 50%, each on 200 questions, the standard error of the difference is about 5 points, and a 95% confidence interval extends about 10 points on each side.

> **Calculation.** Uncertainty of a difference between two scores: Standard error: √(p(1 − p) ÷ n + q(1 − q) ÷ n) for the scores p and q on n questions; Source A: √(0.35 × 0.65 ÷ 200 + 0.50 × 0.50 ÷ 200) = 4.9 points, × 1.96 = 9.6; Source B: √(0.35 × 0.65 ÷ 200 + 0.38 × 0.62 ÷ 200) = 4.8 points, × 1.96 = 9.4; Questions for a gain of 3 points: (1.96 ÷ 0.03)² × (0.35 × 0.65 + 0.38 × 0.62) = about 2,000

The gain of source A, 15 ± 10 points, is clearly above zero. The gain of source B, 3 ± 9 points, could be zero or even negative. To narrow the interval to ±3 points, the test would need about 2,000 questions. Even then, a true gain of 3 points would be recognised in only about half of such tests. To recognise it in 80% of them, about 4,000 questions are needed.

> **Calculation.** Questions to recognise a true gain of 3 points in 80% of tests: Independent samples: (1.96 + 0.84)² × (0.35 × 0.65 + 0.38 × 0.62) ÷ 0.03² = about 4,000; Paired, 20% of the results changed: (1.96 + 0.84)² × 0.20 ÷ 0.03² = about 1,700

Three assumptions lie behind these numbers. First, the formula is that for two *independent samples*, as if each run had answered its own 200 questions. In fact both answer the same ones. A *paired comparison*, question by question, uses this: it counts the questions whose result changes from correct to incorrect or back between the two runs (see Lecture 1.6 §4). Its standard error is approximately the square root of the share of changed results divided by the number of questions.

Suppose that 40 of the 200 results differ between source B and web data alone, 23 in favour of B and 17 against. The interval is then ±6 points instead of ±9, and a gain of 3 points still does not exclude zero. If only 6 results differed, all in favour of B, the gain would be clear. The result of every single question should therefore be stored.

> **Calculation.** Interval of source B in a paired comparison: Assumption: 40 of 200 results changed, a share of 20%; Standard error: √(0.20 ÷ 200) = 3.2 points, × 1.96 = 6.2

Second, the interval contains only the sampling of questions, and not the variation between two runs with different random seeds, which is added to it. Third, it applies to one benchmark: a team that compares many sources on many benchmarks will find some large differences by chance. Figure 1 shows the three comparisons and how their intervals change with the number of questions.

**Figure 1.** The three short runs of the example, each as a difference to the run it should be compared with, with a 95% interval for the sampling of questions. With 200 questions, the gain of source A lies clearly above zero, and that of source B does not. *Try:* find the number of questions at which the interval of source B no longer reaches zero, first for independent samples and then for a paired comparison. *Simplified:* invented scores, 20% of the results changed in every paired comparison, and no variation between runs with different seeds.

**To remember.** Compare each candidate with a run of equal length on general data, and calculate the interval of the difference from the number of questions before reading a gain as real.

### Published tests of single sources

OLMo 2 introduced these short runs as *microanneals*. Its team ran 19 of them, which together read 130 billion tokens, less than three full runs of 50 billion [OLMo et al. 2024, Section 4.4 Dolmino Mix 1124 : Math Mix, ‘4.4.2 Evaluating Math Data with Microanneals’]. They measured mathematics on 200 questions of GSM8K and compared every run with the pre-anneal [OLMo et al. 2024, Section 4.4 Dolmino Mix 1124 : Math Mix, ‘Microanneal experiment 1: domain specific data…] checkpoint, which scored 28.5%, and not with a short run on web data alone. For this score the omission changes little: runs of 50 billion tokens on general data, with about 3% of mathematics, gave between 24.5 [OLMo et al. 2024, Table 11] and 30.5 [OLMo et al. 2024, Table 11]%. The gains of more than 30 points therefore come from the added data.

Some of their differences are large in any case. Word problems whose solutions were written as code gave 25.0 [OLMo et al. 2024, Table 12]%, and the same problems rewritten as explanations in prose gave 65.5 [OLMo et al. 2024, Table 12]%. That is 50 against 131 of the 200 questions, a difference that no sampling explains. Other conclusions rest on a few questions. With the same amount of mathematics, about 200 million tokens, a mixture with 35% of it gave 63.5%, and one with 10% gave 61.0%, a difference of five questions. The authors read it as follows: “it is not strictly necessary to have a large proportion of domain-specific data in the annealing mixture, just that domain-specific data is present” [OLMo et al. 2024, Section 4.4 Dolmino Mix 1124 : Math Mix, ‘Microanneal experiment 1: domain specific data…]. With an interval of about ±10 points, the scores agree with this reading, but also with a real difference of several points.

> **Calculation.** Scores of OLMo 2 as numbers of questions, of 200: Questions with solutions as code: 25.0% = 50, as explanations: 65.5% = 131, difference 81; Share of mathematics 35%: 63.5% = 127, 10%: 61.0% = 122, difference 5; 95% interval of the second difference: ±9.5 points

For Olmo 3 the team added the comparison of the small example. A standard microanneal mixed 5 billion tokens of the candidate with 5 billion tokens of web data and was compared with a baseline microanneal on 10B web-only data [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Targeted capability boosts’]. The report qualifies this in two notes. Some variants were tested by the earlier procedure, without a comparison run of equal compute [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Targeted capability boosts’], and the gains of its single sources of mathematics are measured against the checkpoint before the anneal [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Math capabilities’]. The gains of one source of code, CraneCode, are also stated relative to pre-anneal baseline [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Code capabilities’]. The sources of questions with answers and the two tables quoted below are compared with web data alone. For the reasoning data, the text of the report states gains against a third kind of run, a strong math/code baseline microanneal [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Cross-capability thinking traces’]. A reader therefore has to look up which comparison stands behind each number.

Even single sources trade one ability for another. Questions generated from Reddit raised MMLU, a multiple-choice test of knowledge, from 55.6 to 58.8 and lowered GSM8K, a test of school mathematics, from 22.4 to 21.2 in a 10-billion-token microanneal [Olmo Team 2025 (Olmo 3), Table 8]. Data with reasoning raised GSM8K from 18.4 to 26.8 and lowered MMLU from 55.2 to 53.7 in a 5-billion-token one [Olmo Team 2025 (Olmo 3), Table 9], both against web data alone. The report gives no intervals for these tables, and several of the differences are about one point.

**To remember.** For every published gain, ask what it is compared with and how many questions it amounts to. Large differences survive both questions, and many small ones do not.

### From sources to a mixture

A source that helps alone may not help in a mixture with ten others, and a short run says little about a long one. Olmo 3’s team therefore ran integration tests, in which a candidate for the whole 100-billion-token mixture went through an anneal of full length [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Integration tests’], in five major rounds [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Integration tests’]. In each round, promising sources from the microanneals were added to the mixture, and the strong ones of earlier rounds stayed [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Integration tests’]. From the first to the fifth round, the average base score rose from 49.7 to 53.1 [Olmo Team 2025 (Olmo 3), Table 6].

The final mixture is a compromise between abilities. The report compares it with two skewed mixtures, scored on its own aggregates of benchmarks, and finds that a larger weight of mathematics and code raises the scores in these two domains, but substantially lowers those in multiple choice and generated answers [Olmo Team 2025 (Olmo 3), Table 7]. In the table, *multiple choice* is the aggregate of multiple-choice questions on science and technology, and *generated answers* that of questions answered in free text. The trial runs started from earlier checkpoints of pretraining [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Candidate mix quality improves over time’], so their scores are not those of the finished stage given above.

| Mixture                                    | Multiple choice, science | Generated answers | Mathematics | Code |
|:-------------------------------------------|-------------------------:|------------------:|------------:|-----:|
| Web data, questions, and instructions      |                     66.3 |              72.5 |        27.5 | 11.9 |
| Web data, mathematics, code, and reasoning |                     62.5 |              65.9 |        60.8 | 35.6 |
| Final mixture                              |                     66.4 |              73.1 |        57.3 | 31.2 |

The mixture of the first row has more web data, questions, and instructions, and contains no mathematics, code, or reasoning. It keeps the scores of multiple choice and generated answers, and reaches less than half of those in mathematics and code. The mixture of the second row contains no questions with answers and no instructions. It gains 3.5 points in mathematics and 4.4 in code over the final mixture, and loses about 4 points in multiple choice and 7 in generated answers. Which compromise is right depends on what the model is for, and no single score decides it.

Two further findings concern the form of the data. Adding instructions and examples of reasoning raised the average base score from 48.8 to 50.7 [Olmo Team 2025 (Olmo 3), Table 10], although these data are meant for later stages. Instructions written with the special tokens of a chat template had the opposite effect: in their answers, the models consistently produced these tokens themselves, and scores collapsed, on GSM8K for example from 49.43 to 0 [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Leave special tokens for SFT stage’], mainly because the answers could no longer be parsed. The team removed the template and the tokens (Olmo Team 2025 (Olmo 3)). Data of mid-training are also close to the benchmarks, so they have to be cleaned of test questions (see Lecture 2.2 §7 and §8).

**To remember.** Test the whole mixture in a full-length run, and look at every ability. A mixture that wins in one aggregate can lose more elsewhere.

### Scores after fine-tuning

A base model is not the product. What matters is the model after supervised fine-tuning and later stages, and base scores need not predict it. Olmo 3’s team therefore also fine-tuned the checkpoints of its integration tests, to check that a gain seen in mid-training improves more than the base model alone [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Integration tests’]. The average after fine-tuning rose from 35.2 in the first round to 37.3 in the fifth (Olmo Team 2025 (Olmo 3)).

A team at NVIDIA that prepared two models for agent work on code went further. It compared every mid-trained model with its starting checkpoint after an identical fine-tuning run, because scores measured on base models had no reliable correlation with the results of post-training [Singhal et al. 2026, Abstract]. A short fine-tuning run of 33 billion tokens served as the quick check, since by the report the gains of the short run were still there after the full one [Singhal et al. 2026, Section 4.2 Blend validation on N-3.5 Lightning]. In the team’s own evaluation of the smaller model, 500 billion tokens of mid-training raised SWE-bench Verified, a test in which a model repairs faults in real software, from 60.7 to 64.5 [Singhal et al. 2026, Abstract] after identical full fine-tuning, with most of the gain already after 100 billion [Singhal et al. 2026, Table 3].

The short run did not predict the size of the gains. In an earlier test, two scores rose by 0.8 and 8.2 points after short SFT [Singhal et al. 2026, Section 4.2 Blend validation on N-3.5 Lightning], and by 3.8 and 3.7 after full SFT. On the larger model, SWE-bench Verified rose by 1.4 points, from 72.9 to 74.3, a harder test of long tasks from 11.7 to 15.7, and two related scores ended 1.1 and 2.1 points lower than those of the starting checkpoint [Singhal et al. 2026, Section 4.4 Scaling to N-3.5 Super] after full SFT, although they had not fallen after the short run. The authors do not read these two losses as a consistent effect (Singhal et al. 2026).

The authors name the limits of their own comparisons. Every comparison rests on one run, so a gap of one or two points, above all on Terminal-Bench, may be variation between runs [Singhal et al. 2026, Section 6 Conclusion, ‘Limitations and future work’]. They also made no comparison with spending the same tokens on more pretraining or fine-tuning [Singhal et al. 2026, Section 6 Conclusion, ‘Limitations and future work’]. The second limit applies to every study in this section: none shows that the same tokens would have helped less earlier, which is the open question of Lecture 2.3 §5.

**To remember.** Compare candidate mixtures after the same short fine-tuning run. In one study base scores did not predict the result. Gains after a short run mostly remained after a full one, but their size changed.

Agent data and the tokens that count

Several reports of 2026 add records of agents at work to mid-training: the model’s actions, the outputs of tools, and the final answer. The NVIDIA study is the most detailed. Its blend for code consists mainly of natural software data, with issues and pull requests at 40.8% [Singhal et al. 2026, Table 1] of the tokens and records of agents at 10.0% [Singhal et al. 2026, Table 1]. In a test of 100 billion tokens, most of the gain after fine-tuning came from the records [Singhal et al. 2026, Section 4.2 Blend validation on N-3.5 Lightning].

Which tokens of a record should count in the loss is disputed (the loss mask is explained in Lecture 6.0). In the NVIDIA study, including the outputs of tools in the loss failed without further adjustment: pass@1 on SWE-bench Verified fell by about 10 points [Singhal et al. 2026, Section 5.2 Masking tool responses in traces], from 37.8 to 27.5 [Singhal et al. 2026, Table 9]. In TrajLong, a study of long records on Qwen3-14B, training on everything did slightly better than masking: SWE-bench Verified, 53.20 against 53.60, and SWE-bench Pro, 33.88 against 35.93 [Peng et al. 2026c, Table 3] for masked against unmasked records. The two studies differ in model, data, and fine-tuning recipe, so they do not contradict each other directly. The question is open, and a team should test it on its own data. Agent data and their training are the subject of Lecture 6.4.

General data in the mixture, and the learning rate

The mixtures described here keep general data from pretraining, so that the model does not lose what it knew. This share is called *replay*. The NVIDIA study used 20% and found that doubling this share to 40% brought no clear advantage [Singhal et al. 2026, Section 5.3 Pretraining replay and learning rate]. Step 3.5 Flash kept 21% [Huang et al. 2026h, Section 4.2 Training Curriculum, ‘Mid-training schedule’] in its first mid-training stage, but only 10.5 of 364 billion tokens [Huang et al. 2026h, Section 4.2 Training Curriculum, ‘Mid-training schedule’], about 3%, in the second. In Beam’s first mid-training stage 90% of the data were new, and 10% were pretraining data of high quality, kept to preserve base knowledge [Team et al. 2026c, Section 3.5 Stage 1 Data] (Singhal et al. 2026) (Huang et al. 2026h). Beam’s team tested new sources at a different share: the source under test supplied half of the data, and the established mixture of the last large run the other half [Team et al. 2026c, Section 3.4 Data Ablation Methodology].

Mid-training need not happen while the learning rate falls. In the NVIDIA study the rate rises briefly at the start and is then held constant. The smaller N-3.5 Lightning was trained at 5e-5, better for the gains in agent work, and the larger N-3.5 Super at 1e-5, better for keeping general abilities [Singhal et al. 2026, Section 3.1 Training]. The higher rate cost general abilities, above all on MATH-500, where the score fell from 79.7 to 61.7 [Singhal et al. 2026, Section 5.3 Pretraining replay and learning rate]. Olmo 3 instead let the rate fall to zero in a linear decay [Olmo Team 2025 (Olmo 3), Table 35]. The schedules themselves are treated in Lecture 3.6 §4.

#### Averaging runs (research level)

Two runs of the same stage with different seeds or a different order of the data end in different weights, and their average can be better than either. OLMo 2’s 7B model was annealed three separate times [OLMo et al. 2024, Section 2.3 Base Model Training Recipe, ‘Model Merging or “Souping”’] on the same data in different orders, and the paper states that merging three such checkpoints “consistently produces equal or better performance than any individual training run” [OLMo et al. 2024, Section 4.5 Final Midtraining mix and Checkpoint Soups, ‘Mid-training model merging or “s…]. The paper’s own table contains an exception: for one of six mixtures, the average scored 43.0 [OLMo et al. 2024, Table 14] on the 200 questions of mathematics, and the best single run 60.5 [OLMo et al. 2024, Table 14]. For Olmo 3 32B, the average of two runs improved mathematics by 2.9 and 1.6 [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Model souping can improve midtraining performance’] points over the first and the second run, whereas for the 7B model initial experiments did not show similar gains [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Model souping can improve midtraining performance’]. Here averaging matters for a second reason: the difference between two runs of the same recipe is a direct measure of the variation that one microanneal ignores. In the 32B example, the two runs differed by 1.3 or 1.4 points in the mathematics aggregate. The report contradicts itself here: the two gains in its text differ by 1.3 points, whereas its table gives 66.8 [Olmo Team 2025 (Olmo 3), Table 13] for the first run and 65.4 [Olmo Team 2025 (Olmo 3), Table 13] for the second.

**To remember.** Two runs of the same recipe can differ by more than a point. A gain of this size from a single short run needs a repeat before it decides anything.

## 2. Training on long documents

**In short.** By a simple count, a model can practise a distance of 32,768 tokens only in documents longer than that. In a document of 65,536 tokens, half of the tokens have a partner at this distance, and in documents cut into short pieces none has. Natural long documents are rare and come mostly from code repositories, books, and papers. The three recipes compared here keep a large share of short data. In ProLong, training on long data alone lowered short scores and, after fine-tuning, also long ones. Long documents should be packed whole, and a mask should keep documents apart.

Extension changes two things at once: the length of the training sequences, and the data that fill them. The length is a setting of the training program. The data decide what the model learns from the longer sequences. This section starts with a count that shows why longer sequences alone may not suffice.

### Why documents have to be long

Suppose that a model should learn to use a fact 32,768 tokens before the point where it is needed, here a distance of 32K. It can practise this only at tokens that have a token of the same document exactly 32,768 positions earlier. In a document of ℓ tokens, there are ℓ − 32,768 such tokens, and none if the document is shorter.

A document of 8,192 tokens has no token with a partner 32,768 positions earlier. A document of 65,536 tokens has 32,768 such tokens, half of its tokens. A document of 524,288 tokens has 94%. If the document of 65,536 tokens is cut into eight sequences of 8,192 tokens, none is left, although the same text is read.

> **Calculation.** Tokens with a partner 32,768 positions earlier in the same document: Document of 8,192 tokens: none; Document of 65,536: 65,536 − 32,768 = 32,768, or 50%; The same document cut into eight sequences of 8,192: none; Document of 524,288: 524,288 − 32,768 = 491,520, or 94%

The count is our simplification of an argument in the ProLong paper. Its authors assume that a model learns a dependency only from examples at that distance, and they acknowledge that real training violates these assumptions [Gao et al. 2024a, Section 4 Scaling the Size and Length of the Training Data, ‘Increasing the training leng…]. A model generalises from shorter distances to some degree. The count nevertheless explains two findings. Long documents that are cut into short sequences give no examples of long distances, and documents longer than the target length still help (box below).

Olmo 3 7B was extended to 65,536 tokens. In its 50-billion-token mixture, documents of 32,768 to 65,536 tokens make up about 26% of the tokens [Olmo Team 2025 (Olmo 3), Table 11], and no document is longer [Olmo Team 2025 (Olmo 3), Table 11]. At most half of their tokens have a partner 32,768 positions back, so at most about 13% of all tokens of the stage practise this distance. This leaves out any long documents among the short data, whose mean length is about 420 tokens by our division.

> **Calculation.** Long distances in the mixture of Olmo 3 7B: Tokens in documents of 32,768 to 65,536 tokens: 9.63 + 3.88 + 12.2 = 25.7%; At most half of them have a partner 32,768 positions earlier: 13%

**To remember.** Count the tokens that have a partner at the target distance in the same document. A long sequence filled with short documents adds none.

### Sources of long documents

Long documents are rare in web data. In the SlimPajama collection and in its own set of code repositories, ProLong counted, among documents of at least 64K tokens, that code repositories hold 98.8B such tokens, books 33.2B, CommonCrawl 15.3B and ArXiv 5.2B [Gao et al. 2024a, Section 3.1 Code repositories and books are good sources of long-context data, ‘Code repo…]. The repositories are not documents in the usual sense: ProLong built them by joining all files of a repository into one long document [Gao et al. 2024a, Section 3.1 Code repositories and books are good sources of long-context data, ‘Code repo…]. Its comparison of sources found that repositories alone gave the best results in the stress tests of recall, whereas books helped with a wider range of tasks [Gao et al. 2024a, Section 3.1 Code repositories and books are good sources of long-context data, ‘Data mixt…], and the best mixture was half books and half repositories. Olmo 3 used scientific papers converted from PDF, filtered by how well they compress with gzip, and added synthetic tasks to part of them (box below).

**To remember.** Natural long text comes mainly from code repositories, books, and papers. Which source helps depends on the kind of long task.

### The share of short documents

A mixture of only long documents would teach the most long distances. Some earlier recipes did use only long data [Gao et al. 2024a, Section 3.2 Training only on long data hurts long-context performance]. The table lists three that keep a large share of short data, with what each team measured to choose it.

| Recipe                                      | Long : short | What decided the share                                                            |
|:--------------------------------------------|:-------------|:----------------------------------------------------------------------------------|
| ProLong (Llama 3 8B, 5B tokens at 64K)      | 60 : 40      | Average of long tasks at 32K and 64K after fine-tuning, and short tasks           |
| Olmo 3 7B (10B-token test, then 50B at 64K) | 34 : 66      | Loss of points in the short benchmarks of the team                                |
| Beam (100B tokens at 512K)                  | 65 : 35      | Gains in long-context tests such as RULER (§4) against losses in other benchmarks |

In the table, *long* and *short* refer to documents, and the shares to tokens. In ProLong’s study, the scores in short tasks fell steadily as the share of long data rose [Gao et al. 2024a, Section 3.2 Training only on long data hurts long-context performance]. With only long data, even the scores in long tasks were significantly lower [Gao et al. 2024a, Section 2.1 Evaluating on diverse and realistic tasks, ‘Why not perplexity?’] after fine-tuning. The authors offer a hypothesis, not a measured cause: a model that has specialised in long data alone is a poor starting point for general fine-tuning [Gao et al. 2024a, Section 3.2 Training only on long data hurts long-context performance]. Olmo 3’s team found in a test of 10 billion tokens that 66% of long data cost 2.5 points on a subset of its benchmarks for base models, and 34% only 0.8 [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Interleaving long- and short-context data’]. Beam’s team chose natural long documents for 50% of the data, synthetic questions and instructions for long context for 15%, and replayed data from pretraining and the first stage for the remaining 35% [Team et al. 2026c, Section 3.6 Stage 2 Data], after it had often seen steady gains in tests of long context such as RULER, together with losses of different size in other benchmarks [Team et al. 2026c, Section 3.6 Stage 2 Data].

The three shares were chosen by different measures on different models, so they are not three estimates of one best value. One result speaks against a strong effect of the mixture. MAI-Base-1’s team gave more weight to long documents, among other changes, in runs with small models that were judged mainly by loss, and no change of this kind brought a meaningful gain [MAI-Thinking-1: Building a Hill-Climbing Machine, C.1 Data].

The team kept the mixture of the preceding mid-training stage [MAI-Thinking-1: Building a Hill-Climbing Machine, C.1 Data], packed into longer sequences. In one of these runs, most of the improvement of the loss at 256K came within the first 1-10% of the iterations [MAI-Thinking-1: Building a Hill-Climbing Machine, C.4 Speed of Adaptation], which the authors read as an adaptation to new positions and not as a new ability. The effect on the model after post-training was, in the words of the report, less well characterized [MAI-Thinking-1: Building a Hill-Climbing Machine, C.5 Final Recipe].

What the short documents are also matters. In ProLong, the choice of short data changed the long average by more than two points, from 52.0 to 54.6 [Gao et al. 2024a, Table 6], and Olmo 3 took short documents of high quality from its mid-training stage [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Interleaving long- and short-context data’].

**To remember.** Keep a large share of good short documents, and choose it by both long and short scores after fine-tuning. The published shares of 34% to 65% long are choices for particular models and measures, not a rule.

### Keeping documents whole and apart

The usual way to fill sequences, concatenating documents and cutting the stream at fixed lengths, cuts long documents. During extension the training sequences therefore hold pieces that are shorter on average than the original documents [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Document packing’]. Olmo 3 therefore used *best-fit packing*, which places whole documents into sequences like items into boxes, and found that long-context scores were substantially higher than with concatenating and cutting [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Document packing’]. Beam uses a method that keeps documents whole [Team et al. 2026c, Section 3.3 Sequence Packing] as well. Packing methods are described in Lecture 2.5 §2.

Short documents that share a sequence should not attend to each other. In ProLong, the mask between documents raised the long average from 53.6 to 54.6 [Gao et al. 2024a, Table 20] and the short one from 64.9 to 65.5, a small gain in a single comparison. The long scores were measured after a further fine-tuning on instructions [Gao et al. 2024a, Section 2.2 Evaluating after supervised fine-tuning], and their gain comes from the re-ranking of documents alone, since the average of the other five tasks fell slightly (see Lecture 2.5 §2). Llama 3’s team saw little effect in standard pretraining [Grattafiori et al. 2024, Section 3.2 Model Architecture] but importance for very long sequences, and Olmo 3 used the mask so that a token sees nothing outside its own document [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Intra-document masking’].

**To remember.** Pack long documents whole, which keeps the long distances in the data. In training on long sequences, also mask between documents, and measure the gain on your own model, because the published evidence for the mask is thin.

Position and the length of training

A model with rotary position encoding sees angles during extension that it has never seen at the longer distances. The methods that adapt them, such as a larger base of the rotation or YaRN, are explained in Lecture 3.1 §4. Two choices from this lecture’s recipes show how they are used. For its rotary base, ProLong used $8\times 10^{6}$ at 64K and $1.28\times 10^{8}$ at 512K [Gao et al. 2024a, Section 6.1 Final recipe, ‘RoPE frequency base tuning’]. Olmo 3 used YaRN only in the layers with full attention and left the positions in the windowed layers as they were [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Olmo 3 long-context recipe’], since layers with a window of 4,096 tokens never see longer distances (Gao et al. 2024a).

Training on sequences longer than the target helped in ProLong: training at 512K substantially raised the scores in tests at 64K [Gao et al. 2024a, Section 4 Scaling the Size and Length of the Training Data, ‘Increasing the training leng…]. The authors add that the longer sequences cost more and may not be the best use of compute [Gao et al. 2024a, Section 4 Scaling the Size and Length of the Training Data, ‘Increasing the training leng…]. MAI-Base-1’s team found that a stage at 32K followed by about 100 billion tokens at 256K reached the loss of a far longer run at 128K: tested at 128K, it equals the complete run of 1T tokens [MAI-Thinking-1: Building a Hill-Climbing Machine, C.3 Progressive Context Length Scaling]. The team still chose the more conservative option [MAI-Thinking-1: Building a Hill-Climbing Machine, C.5 Final Recipe] of 64K followed by 256K, because the effect on post-training was not known.

Fine-tuning after extension, and synthetic long data

ProLong fine-tuned its model only on short conversations, on average 1.2K and at most 4.1K tokens long [Gao et al. 2024a, Section 5 Supervised Fine-Tuning for Long-Context LMs], and found that this is enough for strong results in long-context tasks [Gao et al. 2024a, Abstract]. This model had been extended from the instruction-tuned version of Llama 3 8B [Gao et al. 2024a, B.3 Initialization], whereas the comparisons of data started from the base model. The finding may therefore depend on the instructions that it had learned before the extension (our inference). Adding synthetic long instructions made it worse: a share of only 1% already lowered the average [Gao et al. 2024a, Section 5 Supervised Fine-Tuning for Long-Context LMs, ‘Short-context instruction data yi…], from 55.7 to 54.1, and to 43.3 at 50% [Gao et al. 2024a, Table 8]. The authors restrict the finding to their setting and consider it possible that with a very large set of short instructions, synthetic long data would preserve the long-context ability [Gao et al. 2024a, Section 5 Supervised Fine-Tuning for Long-Context LMs, ‘Short-context instruction data yi…].

Other teams use synthetic long data with success. Olmo 3’s team named the difficulty: data for long context have to be generated before there is a model that can process it, the “bootstrap problem” [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Generation pipeline’], and it inserted generated tasks that ask for counting or extraction over a whole paper into part of its PDFs: 1.94B tokens (3.88%) of the 50B-token mix [Olmo Team 2025 (Olmo 3), Table 11] and 6.08B (12.2%) [Olmo Team 2025 (Olmo 3), Table 11]. In TrajLong, long training examples compiled from agent records improved all six benchmarks tested [Peng et al. 2026c, Section 5.3 Analysis, ‘5.3.4 TrajLong across Training Stages’] when used in fine-tuning. The results differ in model, data, and task, and none of the studies compares the others’ data.

## 3. Length and cost over a run

**In short.** Runs with full or windowed attention keep short sequences for most of their tokens and lengthen them only at the end. Two runs with sparse attention started at 64K. A token of a long document costs more because attention compares it with more tokens. For Olmo 3 7B the count gives 1.26 times the operations of a short token, and 1.09 for the mixture of its extension stage. The measured throughput fell by about half, so the stage took 1.6% of the GPU time of pretraining for 0.8% of its tokens.

Long sequences are expensive because every token is compared with every token before it in the same document. This section shows when the reports place the long stages, counts what a long token costs, and compares the count with measured time.

### When the sequences grow

Llama 3’s team left long sequences to a later stage, because the compute of self-attention grows with the square of the length [Grattafiori et al. 2024, Section 3.4 Training Recipe, ‘3.4.2 Long Context Pre-Training’]. Most recent runs follow this reasoning. Figure 2 draws the sequence length of seven runs against the share of their tokens.

**Figure 2.** Sequence length against the share of a run’s tokens already read, for seven runs. Runs with full or windowed attention keep short sequences for about nine tenths of their tokens or more, and then lengthen them in steps. The two runs with sparse attention begin at 64K. *Try:* compare GLM-5, which passes through three further lengths in its last 5%, with DeepSeek-V4.1-Flash, which reads its last quarter at 1M. *Simplified:* the axis counts tokens, not operations, and MiniMax-M2 is not drawn, because its report does not divide its last tokens by length.

The runs with *sparse attention* read only selected earlier tokens, so the cost of a token grows much more slowly with the length (see Lecture 3.2 §3). DeepSeek-V4.1-Flash used sparse attention from the beginning of its training, with sequences of 64K [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress, 1. Introduction], and Nex N3 used 64K in Phase 1 [Bao et al. 2026b, Section 4.1 Training Recipe, ‘Multi-stage schedule’]. Two runs by two teams show that cheaper attention permits an earlier start. They do not show that an early start is better.

**To remember.** With full or windowed attention, long sequences come at the end and take about 1 to 11% of the tokens in the runs drawn here. Two runs with sparse attention used them from the start.

Token budgets of the runs in the figure

The table gives the steps that the reports publish. The last column is our arithmetic: the tokens after the first length as a share of all tokens.

| Run                 | Attention                    | Sequence length, with the tokens of the later steps | Share after the first length |
|:--------------------|:-----------------------------|:----------------------------------------------------|-----------------------------:|
| Olmo 3 7B           | 3 of 4 layers windowed       | 8K; 64K (50B)                                       |                         0.8% |
| Beam                | 5 of 6 layers windowed       | 16K; 32K (850B); 512K (100B)                        |                         3.8% |
| Step 3.5 Flash      | partly windowed              | 4K; 32K (1T, then 386B); 128K (364B)                |                         9.5% |
| GLM-5               | full, sparse only afterwards | 4K; 32K (1T); 128K (500B); 200K (50B)               |                         5.4% |
| MAI-Base-1          | 5 of 6 layers windowed       | 16K; 64K (3.4T); 256K (0.15T)                       |                        10.6% |
| MiniMax-M2          | full                         | 8K; 32K; 192K (9.3T for the whole decay phase)      |                    up to 32% |
| Nex N3              | sparse                       | 64K (7.5T); 256K (4.9T); 1M (3.4T)                  |                          53% |
| DeepSeek-V4.1-Flash | sparse                       | 64K (34T); 1M (11T)                                 |                          24% |

Sources: Beam trains 850B tokens at 32K [Team et al. 2026c, Section 3 Midtraining] and 100B at 512K [Team et al. 2026c, Section 3 Midtraining] after 23.8T, Step 3.5 Flash about 17.6T tokens in pretraining and 750B in mid-training [Huang et al. 2026h, Section 4.2 Training Curriculum], GLM-5 1T tokens at 32K, 500B at 128K, and 50B at 200K [GLM-5 Team 2026, Section 2.3 Mid-Training, ‘Extended context and training scale’] of 28.5 trillion [GLM-5 Team 2026, Section 2 Pre-Training], MAI-Base-1 30 trillion tokens in its main phase and 3.55 trillion in mid-training [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2 Pre-training] with 150B [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.6.1 Training Phases] at 256K, MiniMax-M2 9.3T [Chen et al. 2026i, Section 3 Pre-Training Data] in its decay phase, short data included, of 29.2T [Chen et al. 2026i, Section 2.1 Overall Architecture], Nex N3 7.5T, 4.9T, and 3.0T [Bao et al. 2026b, Section 4.1 Training Recipe, ‘Multi-stage schedule’] plus 400B at 1M [Bao et al. 2026b, Section 4.1 Training Recipe, ‘Multi-stage schedule’], and DeepSeek-V4.1-Flash 45T with the step to 1M at 34T [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress, 4.2.2. Training Setups]. For Step 3.5 Flash the share contains 1T tokens at 32K that its report counts as pretraining. For MiniMax-M2 it assumes that the 9.3T are part of the 29.2T, which the report does not say.

### Operations of a long token

Lecture 1.1 §1 counts the operations of training. A token costs about 6N operations in the matrix products, where N is the number of parameters. Attention adds, in each layer, about 12h operations of forward and backward pass for each earlier token that the token is compared with, where h is the width of the model. With the causal mask, a token is compared on average with half the tokens of its document.

Olmo 3 7B has 32 layers [Olmo Team 2025 (Olmo 3), Table 33] of width 4,096, and 3/4 of layers [Olmo Team 2025 (Olmo 3), Table 33] attend only within a window of 4,096 tokens. With N taken as 7 billion, 6N is 42 billion operations. In a pretraining sequence of 8,192 tokens, the 8 full layers compare a token with 4,096 tokens on average, and the 24 windowed layers with 3,072, since the first 4,096 tokens have fewer tokens before them. In a document of 65,536 tokens, the full layers compare it with 32,768 tokens, and the windowed layers with almost 4,096. Attention adds 5.2 billion operations in the first case and 17.6 billion in the second. A long token therefore costs 1.26 times a short one.

> **Calculation.** Operations for one token of Olmo 3 7B: Tokens compared with, all layers, sequence of 8,192: 8 × 4,096 + 24 × 3,072 = 106,496; Document of 65,536: 8 × 32,768 + 24 × 3,968 = 357,376; Each costs 12 × 4,096 = 49,152 operations: 5.2 and 17.6 billion; With the matrix products: 42 + 5.2 = 47.2 and 42 + 17.6 = 59.6 billion; Ratio: 59.6 ÷ 47.2 = 1.26

> **Calculation.** Tokens inside a window of 4,096, on average: From the first 4,096 tokens on, every token reads 4,096. Those before read half as many on average.; Sequence of 8,192: 4,096 − 4,096² ÷ (2 × 8,192) = 3,072; Document of 65,536: 4,096 − 4,096² ÷ (2 × 65,536) = 3,968

The windows keep this ratio low. With full attention in all 32 layers, the same count gives 1.93. For the 70B model of Part 1, with full attention in 80 layers, a token of a document of 131,072 tokens costs about twice as much as one of 8,192.

> **Calculation.** Without windows: All 32 layers of Olmo 3 7B full: 93.5 ÷ 48.4 billion = 1.93; The 70B model, all layers full, 131,072 against 8,192 tokens: 935 ÷ 452 billion = 2.1

The mixture lowers the cost further, because short documents, kept apart by the mask, stay cheap.

In the extension stage of Olmo 3 7B, 34% of the tokens come from long documents and 66% from short ones, which we count like tokens of pretraining. If all long documents had 65,536 tokens, an average token would cost 1.09 times a token of pretraining, and the stage would need 0.92% of the operations of pretraining. Since most long documents are shorter, 1.09 is an upper bound.

> **Calculation.** The extension stage of Olmo 3 7B: Average token: 0.34 × 1.26 + 0.66 × 1 = 1.09; Operations of the stage: 50 ÷ 5,930 × 1.09 = 0.92% of pretraining

**To remember.** Count the operations of a long token from the layers that see the whole document. Windows, short documents, and the mask keep the extra cost small.

### Measured time

Counts of operations predict time only if the hardware runs at the same rate for long sequences as for short ones. It does not.

Olmo 3 7B processed 7.7K, 8.5K and 4.0K tokens per second per device [Olmo Team 2025 (Olmo 3), Table 34] in pretraining, mid-training, and extension. The report notes that each throughput was measured at the end of its stage [Olmo Team 2025 (Olmo 3), Table 34]. A token of the extension stage took 1.9 times as long as one of pretraining, not 1.09 times, and the stage took 1.6% of the GPU time of pretraining.

> **Calculation.** Time of the extension stage of Olmo 3 7B: Throughput: 7.7 ÷ 4.0 = 1.9; GPU time: 50 ÷ 5,930 × 1.9 = 1.6% of pretraining

The report does not separate the causes. Two are visible in it: the stage split every training sequence over 8 devices by context parallelism, with 8K tokens on each [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘LC training infrastructure’], which adds exchanges between GPUs (see Lecture 4.2 §3), and attention with irregular masks may run at a lower rate than matrix products. Which of the two weighs more is our open question, not a finding.

**To remember.** Budget a long stage by measured throughput. In Olmo 3 7B, time grew by 1.9 where the count of operations grew by 1.09.

ProLong’s two stages: count and measured hours

ProLong trained its final model, which started from the instruction-tuned version of Llama 3 8B (32 layers of width 4,096, full attention), for 20B tokens (2.2K H100 hours) [Gao et al. 2024a, Table 9] at 64K and then for 20 billion tokens (12.2K H100 hours) at 512K. In the second stage, 23% of the tokens come from documents of 524,288 tokens, 40% from documents of 65,536, and 37% from short data, by our reading of its recipe. The long share is 63%, and not the 60% of §2, because the final recipe adds 3% of textbooks [Gao et al. 2024a, Table 9]. By the count of this section, the second stage needs twice the operations of the first. Measured, it took 5.5 times the GPU-hours. The second stage used sequence parallelism [Gao et al. 2024a, Section 6.1 Final recipe] by the method of DeepSpeed-Ulysses, among 8 GPUs of one node [Gao et al. 2024a, A.3 Implementation details, ‘Technical stack’], and the batch size doubled, from 4M to 8M tokens [Gao et al. 2024a, Table 9]. The paper does not say how much each factor contributed. The gap shows only that a count of operations underestimates the time of very long sequences, here by almost three times.

> **Calculation.** Two stages of ProLong with 20 billion tokens each: Operations for a token: 54 billion in a document of 8,192 tokens, 100 in one of 65,536, 460 in one of 524,288; Stage 1: 0.63 × 100 + 0.37 × 54 = 83 billion; Stage 2: 0.23 × 460 + 0.40 × 100 + 0.37 × 54 = 166 billion; Ratio by operations: 2.0, ratio by GPU-hours: 12.2 ÷ 2.2 = 5.5

## 4. How much of the context a model uses

**In short.** One model at one length can score near 100 on a question that repeats the words of a hidden sentence and near 25 on one that needs two steps of association. An effective length therefore belongs to a kind of question and to a rule for passing. For Olmo 3 7B the same scores give 8K under a fixed threshold and 16K under one relative to its own short score. Benchmarks differ in what they ask, the lengths they test, and the models they cover. In their published settings, most models lost much of their short score well before their claimed length, and the rankings of models changed between benchmarks and lengths.

A model that accepts 128,000 tokens can be given a long contract and a question about it. Whether the answer uses a clause on page 3 as well as one on page 90 is a different matter, and the length the model accepts does not answer it.

### One text and four questions

The following example is invented. A long text about the stock of a shop contains, somewhere, the sentence “A box holds 12 pens”, and much later the sentence “The school ordered seven boxes”. Four questions can be asked about it.

1.  *Find.* “How many pens does a box hold?” The question repeats the words of the sentence.
2.  *Find without shared words.* “How many writing tools fit in one container?” The model has to connect pens with writing tools.
3.  *Combine.* “How many pens did the school order?” The model needs both sentences and the step 12 × 7 = 84, the small example of Lecture 6.0.
4.  *Count.* “How many orders does the text mention?” The model has to look at the whole text.

Suppose a model scores as follows, out of 100, when the text has 4K, 32K, or 128K tokens:

| Question                  |  4K | 32K | 128K | Longest length at 80 or more |
|:--------------------------|----:|----:|-----:|-----------------------------:|
| Find                      |  99 |  98 |   97 |                         128K |
| Find without shared words |  95 |  82 |   55 |                          32K |
| Combine                   |  90 |  60 |   30 |                           4K |
| Count                     |  85 |  50 |   20 |                           4K |

With 80 as the passing score, the same model has an effective length of 128K for the first question, 32K for the second, and 4K for the last two.

The invented scores follow the pattern of published results below. Strong models find a repeated sentence at almost any tested length, whereas questions that require association or aggregation lose more as the text grows.

**To remember.** An effective length belongs to a kind of question. A model that finds a sentence anywhere in its context may not combine two facts from it.

A published example shows the same pattern in one model at one length. NoLiMa hides a sentence such as “Actually, Yuki lives next to the Semper Opera House.” [Modarressi et al. 2025, Section 3 NoLiMa] in book text and asks a question with other words, such as which character has been to Dresden. For Llama 3.3 70B with 32K tokens of text, it reports these scores (Modarressi et al. 2025):

| Question                                                |                           Score at 32K |
|:--------------------------------------------------------|---------------------------------------:|
| Repeats the words of the sentence                       | 98.5 [Modarressi et al. 2025, Table 6] |
| One step of association, with four names to choose from | 93.1 [Modarressi et al. 2025, Table 6] |
| One step of association                                 | 56.2 [Modarressi et al. 2025, Table 6] |
| Two steps of association                                | 25.9 [Modarressi et al. 2025, Table 6] |

In the second row, the question offers four names as answers, the correct one from the hidden sentence and three that occur elsewhere in the text [Modarressi et al. 2025, Section 4.4 Results, ‘4.4.4 Ablation Study: Literal match effect’], so a name in the question again matches a word of the text. The scores range from 26 to 99 for one model at one length.

### Two rules for an effective length

To turn scores into a length, a benchmark needs a rule. RULER uses a fixed score, that of Llama2-7b at a length of 4K [Hsieh et al. 2024, Section 4 Experiments & Results, ‘Effective Context Size’], 85.6% [Hsieh et al. 2024, Table 3], and takes the longest length at which a model still exceeds it as the effective one [Hsieh et al. 2024, Table 3]. NoLiMa uses a threshold relative to each model: the model has to exceed 85% of its own base score [Modarressi et al. 2025, Section 4.3 Evaluation Setup & Metric], where the base score comes from texts of 250 to 1,000 tokens. A fixed threshold asks whether a model is good at a length. A relative one asks whether it keeps its own short score, so a weak model that stays weak can pass it.

In its developers’ own evaluation, Olmo 3 7B scored on RULER 94.89, 91.21, 84.14, 78.79, and 67.96 [Olmo Team 2025 (Olmo 3), Table 12] at 4K, 8K, 16K, 32K, and 64K, as a base model before fine-tuning. With RULER’s fixed threshold of 85.6, its effective length is 8K. With a threshold of 85% of its own score at 4K, which is our adaptation of NoLiMa’s rule, the threshold is 80.7 and the effective length is 16K. The report gives no claimed length for this checkpoint, which was trained on sequences of 65,536 tokens.

> **Calculation.** Effective length of Olmo 3 7B under two rules: Fixed threshold 85.6: 91.2 at 8K passes, 84.1 at 16K does not, so 8K; 85% of the score at 4K: 0.85 × 94.9 = 80.7. 84.1 at 16K passes, 78.8 at 32K does not, so 16K

Figure 3 applies both rules to three published tables.

**Figure 3.** Published scores by model and input length, with the cells that pass the chosen rule in teal and the effective length of each model outlined. The first state shows base models on RULER, as measured by the team of Olmo 3, with RULER’s fixed threshold. *Try:* switch the rule to the share of the model’s own short score, and see which models gain and which lose length. *Simplified:* scores copied from the papers’ tables, without an estimate of their uncertainty.

**To remember.** State the test, the rule, and the threshold with every effective length. The same scores of Olmo 3 7B give 8K under one rule and 16K under another.

### Benchmarks and what they ask

The table lists the tests used in this lecture’s sources. For each it gives what the test asks, the lengths, the models, and the main finding in the paper’s own setting.

| Test                 | What it asks                                                                                                    | Lengths                  | Models                             | Finding                                                             |
|:---------------------|:----------------------------------------------------------------------------------------------------------------|:-------------------------|:-----------------------------------|:--------------------------------------------------------------------|
| Needle in a haystack | find one inserted sentence                                                                                      | up to the claimed length | many                               | near 100 for strong models                                          |
| RULER                | find several sentences among distractors, follow a chain of assignments, count frequent words, answer questions | 4K to 128K               | 17 models of 2024                  | 10 of 17 pass 85.6 at 32K (our count)                               |
| NoLiMa               | find a sentence that shares no words with the question                                                          | 1K to 32K                | 13 models that claim at least 128K | 11 below half of their short score at 32K                           |
| BABILong             | answer questions that need one to three facts hidden in book text                                               | up to millions of tokens | 34 models                          | most use up to 4K on the one-fact task                              |
| HELMET               | recall, answers from retrieved documents, re-ranking, learning from examples, questions, summaries              | 8K to 128K and more      | used by ProLong and Olmo 3         | differences remain where needle tests saturate                      |
| ATLAS                | many kinds of tasks, scored by the area under the score–length curve                                            | 8K to 1M                 | 26 models                          | score up to 1M on average 24.3% below that up to 128K, ranks change |

The plain needle test is too easy to separate strong models. ProLong’s authors found that strong models (Llama 3.1 8B and 70B) reach the ceiling in this test and in the recall task of HELMET, whereas other kinds of tasks still separate them [Gao et al. 2024a, Section 2.1 Evaluating on diverse and realistic tasks]. RULER extends the test by varying the kind and the number of the needles [Hsieh et al. 2024, Abstract]. Its authors, who evaluated 17 models in 13 tasks [Hsieh et al. 2024, Abstract], found that only half of them still perform satisfactorily at 32K, although all claim at least this length [Hsieh et al. 2024, Abstract]. Llama 3.1 8B, which claims 128K, has an effective length of 32K [Hsieh et al. 2024, Table 3] there.

NoLiMa tested 13 popular models for which a context of 128K tokens or more is claimed [Modarressi et al. 2025, Abstract]. At 32K, 11 of them scored less than half of their strong results on short text [Modarressi et al. 2025, Abstract], and GPT-4o, the best, declined from 99.3%, almost perfect, to 69.7% [Modarressi et al. 2025, Abstract], with an effective length of 8K [Modarressi et al. 2025, Table 3]. Llama 3.1 8B, which reaches 32K on RULER, has on NoLiMa a base score of 76.7, a threshold of 65.2 and an effective length of 1K [Modarressi et al. 2025, Table 3]. The two lengths of the same model differ by a factor of 32, because the tests ask different questions and use different rules.

BABILong’s authors conclude that “popular LLMs effectively utilize only 10-20% of the context” [Kuratov et al. 2024, Abstract]. On the task with one fact, most models use a text efficiently only up to 4K tokens. Exceptions are GPT-4 and Llama 3.1 70B, good up to 16K, and Gemini Pro 1.5 and Qwen 2.5 70B, good up to 64K [Kuratov et al. 2024, Section 3.1 Evaluation of Effective Context Size], with 85% as the passing score. The authors add that this threshold has no general validity, and that each task calls for its own [Kuratov et al. 2024, Section 3.1 Evaluation of Effective Context Size].

ATLAS, a benchmark of 2026, scores a model by the area under its curve of score against length, on one grid of lengths from 8K to 1M for all models [Huang et al. 2026i, Abstract]. Across its 26 models, the score decays by 24.3% on average, with large differences between them [Huang et al. 2026i, Section 4.2 Length-Aware Scoring Changes Model Rankings], and the order of the models at 128K is no reliable guide to their order near 1M [Huang et al. 2026i, Section 4.2 Length-Aware Scoring Changes Model Rankings]. The decay compares the score over 8K to 128K with that over 8K to 1M. Models that accept less than a tested length received a shortened input [Huang et al. 2026i, Section 4.1 Evaluation Setup], so part of the decay reflects their limit and not a poor use of the context.

Newer models than the tested ones may behave differently. In the appendix of NoLiMa, GPT-4.1, with a claimed length of 1M, reaches an effective length of 16K [Modarressi et al. 2025, Table 10], twice that of GPT-4o. Scores that a vendor reports for its own model, such as those of Olmo 3 above, come from tests that the vendor selected and ran itself.

**To remember.** For every claim about long context, ask what the test asks, at which length, for which model, and with which threshold. Results of one test, or of one model, are not a rule for others.

### Loss as a test

A cheaper test is the loss, or perplexity, on long documents: if a model uses the far context, its predictions should improve. Perplexity is dominated by tokens that depend on nearby text, so it can improve while the use of the far context does not. In ProLong’s study, the perplexity kept improving as the share of long data rose, but with only long data the scores in long-context tasks were significantly worse [Gao et al. 2024a, Section 2.1 Evaluating on diverse and realistic tasks, ‘Why not perplexity?’]. ProLong’s authors therefore evaluated their choices on a broad range of long-context tasks, not by perplexity or a simple needle test, and after fine-tuning, which in their view shows the long-context abilities better [Gao et al. 2024a, Abstract].

**To remember.** Use loss on long documents as a quick check during training, not as evidence that a model uses its context.

Benchmarks that rank models differently

The same pair of models can be ranked in opposite order by two benchmarks. ProLong’s paper reports, at 128K, 71.9 for ProLong [Gao et al. 2024a, Table 26] and 81.3 for Llama 3.1 8B [Gao et al. 2024a, Table 26] on RULER, but 49.4 [Gao et al. 2024a, Table 10] and 46.5 [Gao et al. 2024a, Table 10] on the average of HELMET. The authors, who had developed ProLong with a part of HELMET, trust this suite more and cite its paper for the judgement that “RULER and $\infty$ Bench cannot reliably reflect long-context performance as their domain coverage is narrow and their evaluation metrics are noisy” [Gao et al. 2024a, Table 26]. Olmo 3’s team made the opposite choice: RULER was the main measure by which it developed its recipe for long context [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Overall results’], and it did not use HELMET until the final checkpoints were tested [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Overall results’]. In ATLAS, the two layers of its classification of tasks share only 61% of cross-model variance [Huang et al. 2026i, Abstract], and GPT-5.2 drops from 4th to 8th [Huang et al. 2026i, Section 4.2 Length-Aware Scoring Changes Model Rankings] when the range is extended from 128K to 1M, while the intervals of the scores are typically 1–2 points [Huang et al. 2026i, Section 4.2 Length-Aware Scoring Changes Model Rankings]. A team that guides a recipe by one benchmark should keep another one unseen, as Olmo 3 did.

## 5. Order and checks of the stages

**In short.** Each stage can undo part of an earlier one. Extension lowered the mathematics score of Olmo 3 7B from about 60 to 54, and mid-training at a shorter length lowered a long-context score of Nemotron 3.5 Super from 80 to 34, until a short further stage restored it. Teams place the stages in different orders. Whatever the order, the checks of every earlier stage should be repeated after each later one, and finally after fine-tuning.

Mid-training and extension are often developed by different people, each with their own benchmarks. A gain of one stage can then hide a loss in the abilities that the other stage was meant to build.

### What a later stage can undo

Olmo 3 7B scored 59.8 in mathematics and 31.9 in code after mid-training, and 54.4 and 30.6 after extension [Olmo Team 2025 (Olmo 3), Table 13]. Questions with answers in free text rose slightly, from 71.3 to 72.5 [Olmo Team 2025 (Olmo 3), Table 13]. Its 32B model lost more in mathematics, from 69.7 [Olmo Team 2025 (Olmo 3), Table 13] to 61.4 [Olmo Team 2025 (Olmo 3), Table 13]. The report shows these numbers in its table of stages, and we read the loss as a cost of the extension in that recipe.

The opposite also happens. Nemotron 3.5 Super was extended to 1M tokens and then mid-trained at 256K. After mid-training, its RULER score at 1M had fallen from 79.9 to 33.5 [NVIDIA et al. 2026c, Section 2.4 Long Context], and the team added a short long-context stage, 9B tokens by the earlier recipe, which brought the score back to 81.0 [NVIDIA et al. 2026c, Section 2.4 Long Context]. Losses during a stage can also be temporary. ProLong’s average short score fell at first below that of the starting model and then slowly recovered [Gao et al. 2024a, Section 4 Scaling the Size and Length of the Training Data, ‘Increasing the number of ste…] during training at 64K, and again after the switch to 512K. A check in the middle of a stage can therefore mislead in either direction.

**To remember.** Repeat the checks of earlier stages after every later stage. In Olmo 3 and Nemotron 3.5 Super, a later stage lowered an earlier ability by five points or more, and a short further stage restored it in the second.

### The order of the stages

Teams differ in the order. Olmo 3’s report notes that the context was extended before mid-training in Llama 3.1, after it in Qwen 2.5 and 3, and only after supervised fine-tuning in GLM 4.5 [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘High variance in open-model recipes’]. Olmo 3 itself extended after mid-training. The NVIDIA study tested one part of this question, in its own evaluation of one model: whether it helps to insert mid-training at 256K before the long-context stage. The baseline had no mid-training at all. With mid-training, the RULER score at 256K was 79.7 against 76.6 [Singhal et al. 2026, Table 8], with 100B more tokens [Singhal et al. 2026, Section 5.1 Midtraining as a long-context stage] of training. At 8K to 32K it was up to two points lower. The authors conclude that a mature pipeline would place mid-training before the last long-context stage [Singhal et al. 2026, Section 3.1 Training]. Their comparison is a single run with more tokens on one side, and it does not contain the reverse order. It therefore does not show which order is better.

Llama 3’s team stated its check for each step of extension explicitly: it measured whether short-context scores had fully returned to their earlier level, and whether the model solved needle-in-a-haystack tasks up to the new length without error [Grattafiori et al. 2024, Section 3.4 Training Recipe, ‘3.4.2 Long Context Pre-Training’]. §4 shows that the second condition is weak: a needle test can be passed by a model that fails harder questions at the same length.

**To remember.** Teams order mid-training and extension differently, and we found no comparison of the two orders at equal cost. Whichever comes last should be followed by checks of both short and long abilities.

### A plan for the two stages

The findings of this lecture can be collected into a sequence of steps. The sequence is our summary and not a published recipe.

1.  Remove test questions from each candidate source. Test it in a short run from the checkpoint, against a run of equal length on general data, and compute the interval of the difference from the number of questions. Repeat a small gain with another seed and more questions.
2.  Combine the sources that gain clearly into mixtures, run each mixture for the full length of the stage, and compare all abilities, not one aggregate.
3.  Fine-tune the best candidates with the same short recipe and compare them again.
4.  For extension, count the tokens that have a partner at the target distance, keep long documents whole, mask between documents, and keep a large share of short data.
5.  Budget the long stage by measured throughput, not by the count of operations.
6.  After each stage, repeat the earlier checks of short abilities. Test long context with several kinds of questions and state the rule for the effective length.
7.  Check everything again after fine-tuning, since base scores need not predict the result, and use at this point a set of tests that guided none of the earlier choices.

**To remember.** Plan the last stages as a sequence of small, compared tests, and keep one set of checks unseen until the end.

## 6. Summary

**In short.** Test data against an equal run without them, and count the questions behind a gain. Extend with long documents kept whole, together with good short data. Budget by measured time. State the test, the length, the model, and the rule with every effective length. Repeat earlier checks after each stage and after fine-tuning.

The lecture’s two questions have the following answers, each with the condition under which it was found.

- **Which data at the end of pretraining.** Data for abilities that web data train weakly, such as mathematics, code, and questions with answers, together with filtered general data. In Olmo 3 7B the stage raised mathematics from 23.5 to 59.8, a gain that also contains any effect of the falling learning rate.
- **How to test a source.** A short run from the checkpoint, compared with an equal run on general data alone. Published gains have three different comparisons: the checkpoint, web data alone, or a run on mathematics and code. On 200 questions, a 95% interval spans about ±10 points if the two scores are treated as independent, so only large gains are certain to be visible. Combined mixtures trade abilities against each other and need full-length runs.
- **Which score to trust.** In the NVIDIA study, base scores did not predict the scores after fine-tuning. A short fine-tuning run was a better guide, but not to the size of a gain. The larger of two models gained in some tests and scored lower in two others. A single run of each comparison leaves one or two points uncertain.
- **What extension needs.** Documents longer than the target distance, kept whole, with a mask between documents and a large share of good short data. The long shares of three recipes range from 34% to 65%, chosen by different measures, and one team found no gain from other mixtures.
- **What extension costs.** For Olmo 3 7B, 0.8% of the tokens of pretraining, 0.9% of its operations by our count, and 1.6% of its GPU time by measured throughput.
- **How much of the context a model uses.** It depends on the question. Llama 3.3 70B scored between 26 and 99 at 32K in NoLiMa, depending on the question, and Llama 3.1 8B has an effective length of 32K on RULER and 1K on NoLiMa.
- **The order of the stages.** Teams differ, and each later stage can lower an earlier ability. Checks have to be repeated after each stage.

**To remember.** A small test can be trusted when its comparison and its noise are known. A long context can be trusted for the questions on which it was tested.

## 7. Open questions

**In short.** It is not known whether the same data help more late than early, how much short anneals vary between seeds, whether gains of single sources predict gains in mixtures, which share of long data is best, which benchmark of long context predicts use, and why long sequences take more time than their operations.

- **Late or early.** No study in our sources trains the same data once early and once late at equal cost (see Lecture 2.3 §5). The NVIDIA study names the comparison with longer pretraining or fine-tuning as missing.
- **Variation of a microanneal.** No report that we read gives the spread of a short anneal over several seeds. The two runs of Olmo 3 32B differed by 1.3 or 1.4 points in mathematics, which suggests that single-run gains of this size need repeating.
- **From sources to mixtures.** How often a source that wins alone loses in a mixture is not stated in the reports we read. The integration rounds of Olmo 3 report three of five rounds.
- **The share of long data.** Three recipes chose shares from 34% to 65% by different measures. In our sources, only ProLong compares several shares on one model after fine-tuning, and without a measure of spread. MAI-Base-1’s team found no meaningful gain from other mixtures, judged mainly by loss.
- **Which benchmark to trust.** RULER and HELMET ranked ProLong and Llama 3.1 8B in opposite order. No source relates a long-context benchmark to success in real use.
- **Time of long sequences.** The causes of the gap between counted operations and measured time are not separated in any report we read.
- **Agent records in the loss.** Whether the outputs of tools should count was answered in opposite ways by two studies with different settings.

**To remember.** The largest gap is the missing comparison of the same data early and late, at equal cost.

## 8. Check yourself

**Explain**

1.  A team reports that a source of mathematics raised a score by 20 points in a short anneal. Why is this number not yet the effect of the source, and what run is missing?
2.  Why does a sequence of 65,536 tokens that holds eight documents of 8,192 tokens teach a model nothing about distances of 32,768 tokens, even without a mask between documents?

**Estimate**

3.  In a test of 500 questions, a run on web data alone scores 40% and a run with a candidate source 44%. Is the gain clear if the two scores are treated as independent samples? How many questions would make this interval about ±3 points? What does a paired comparison show if the results of 50 questions changed between the runs?
4.  Olmo 3 32B has 64 layers [Olmo Team 2025 (Olmo 3), Table 33] of width 5,120, a quarter of them with full attention and the rest with windows of 4,096 tokens. It was pretrained on 5.5T [Olmo Team 2025 (Olmo 3), Table 35] tokens and extended with 100 billion tokens to 65,536, with the same mixture of 34% long documents. Its throughput fell from 2.0K to 1.3K [Olmo Team 2025 (Olmo 3), Table 34] tokens per second per device. Estimate the ratio of operations of a long token to a short one, the share of operations of the stage, and its share of GPU time.
5.  Which share of the tokens has a partner 16,384 positions earlier in a document of 24,576 tokens, and in one of 65,536 tokens?

**Diagnose**

6.  After extension, a model scores 100 on a needle test at its claimed length of 128K. Users report that it ignores conditions stated early in long contracts. How can both be true, and which test would show it?
7.  A new mixture of mid-training raises the base score in mathematics by 6 points, but after the usual fine-tuning the model is no better than before. Name two possible reasons.

**Decide**

8.  Llama 3.1 8B scored 95.5, 93.8, 91.6, 87.4, 84.7, and 77.0 [Hsieh et al. 2024, Table 3] on RULER at 4K to 128K. What effective length do you report under RULER’s rule, and what under a threshold of 85% of its score at 4K? Which would you put in a model card, and what else would you add?
9.  You have budget for either a second microanneal of a promising source with another seed, or a test of a new source. Its gain was 4 points on 200 questions. Which do you choose, and why?

Answers

1.  The falling learning rate and further training can raise scores without the new data, and the 20 points contain this effect, whatever its size. An anneal of equal length and schedule on general data alone is missing. Its score has to be subtracted (§1).
2.  A token can practise a distance only if a token of the same document stands that far back. In documents of 8,192 tokens, no token has a partner 32,768 positions back. Without a mask the model can attend across documents, but what stands there is unrelated text (§2).
3.  The standard error of the difference is √(0.40 × 0.60 ÷ 500 + 0.44 × 0.56 ÷ 500) = 3.1 points, so the interval is about ±6.1. It contains zero, and the gain of 4 points is not clear. With 2,000 questions the interval is about ±3.1 points. In a paired comparison, 10% of the results changed, so the standard error is √(0.10 ÷ 500) = 1.4 points and the interval about ±2.8. The gain is then clear (§1).
4.  A short token is compared with 16 × 4,096 + 48 × 3,072 = 212,992 tokens, a long one with 16 × 32,768 + 48 × 3,968 = 714,752. Times 12 × 5,120 = 61,440 operations, this is 13.1 and 43.9 billion, against 6N = 192 billion. A long token costs 235.9 ÷ 205.1 = 1.15 times a short one, and the mixture 0.34 × 1.15 + 0.66 = 1.05. The stage has 100 ÷ 5,500 = 1.8% of the tokens and 1.9% of the operations. By throughput, 2.0 ÷ 1.3 = 1.54, so it took about 2.8% of the GPU time (§3).
5.  In a document of 24,576 tokens, 24,576 − 16,384 = 8,192 tokens, or 33%. In one of 65,536, 49,152 tokens, or 75% (§2).
6.  A needle test asks for one sentence whose words appear in the question. Using a condition from early in a contract requires finding it without shared words and combining it with later text. A test like NoLiMa, or one with several facts like BABILong, at the lengths of real contracts, would show the gap (§4).
7.  The base score may measure something that fine-tuning would have taught anyway, so the gain does not survive, as the NVIDIA study found for base metrics. The gain may also lie within the noise of the test, or come from contamination of the mid-training data with test questions (§1, Lecture 2.2 §8).
8.  Under RULER’s rule, 87.4 at 32K passes 85.6 and 84.7 at 64K does not, so 32K. Under 85% of 95.5, which is 81.2, the score at 64K passes and the one at 128K does not, so 64K. A model card should give the claimed length, the tests with their lengths and rules, and the scores at each length, because no single effective length describes the model (§4).
9.  The repeat. A gain of 4 points on 200 questions has an interval of about ±9 points for independent samples, and of about ±6 points if 20% of the results changed. The variation between seeds comes on top, so the source is not yet shown to help. A second seed, and preferably more questions, decide whether it should enter a mixture (§1).

## 9. Limits of the evidence

**In short.** Most results are reports by the teams that built the models, from single runs, with few intervals. Two open families, OLMo 2 and Olmo 3, carry most of the evidence on mid-training, and one 8B study most of the controlled evidence on extension. Benchmarks of long context disagree with each other, and none is shown to predict real use.

Four limits matter most for the conclusions.

- **Single runs without intervals.** Nearly every comparison in §1 and §2 is one run against one run. ProLong reports a spread over two runs in one experiment, the NVIDIA study states that differences of one or two points may be variation between runs, and the other reports give no measure of noise. The intervals in §1 are our calculation from the number of questions and leave out the variation between seeds.
- **Few teams, few models.** The tests of mid-training come mainly from the OLMo team and one NVIDIA study, and the controlled tests of extension from ProLong, on Llama 3 8B. Their findings may not hold for larger models, for mixtures of specialists, or for other data. The budgets of other runs (§3) are reported without the tests behind them.
- **Comparisons that change more than one thing.** In the NVIDIA study, the baseline for mid-training before extension has no mid-training and reads 100 billion fewer tokens. The results on agent records differ in model, data, and fine-tuning. Base scores and scores after fine-tuning are often reported for different sets of runs.
- **Benchmarks of long context.** Each benchmark asks its own questions and uses its own rule, and they rank models differently (§4). The scores in §4 are mostly taken from the benchmarks’ papers, which tested the models available at the time. Developers’ own scores are used as well: the table of base models that Olmo 3’s team measured (§4), and the results in §1, §2, and §5, in which each team evaluated its own checkpoints.

The general descriptions in the background section, the count of tokens with a partner at a distance, the count of operations, and the plan in §5 are our own summaries or simplifications, and they are not taken from one source.

**To remember.** Most evidence comes from single runs of a few teams. Read a gain of one or two points as unproven, and a result on one model as a case.

Table of evidence

The table lists each main result with its source.

| Result                                                                                                            | Source                                                                           | Kind of source    | Year |
|:------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------|:------------------|:-----|
| Microanneals, scores on 200 questions, rewriting of solutions                                                     | OLMo 2                                                                           | technical report  | 2024 |
| Microanneals against web data alone, integration rounds, trade-offs, special tokens, extension recipe, throughput | Olmo 3                                                                           | technical report  | 2025 |
| Fine-tuning as the check of mid-training, agent records, learning rate, mid-training before extension             | Singhal et al., NVIDIA                                                           | preprint          | 2026 |
| Masking of agent records                                                                                          | TrajLong                                                                         | preprint          | 2026 |
| Long data, share of short data, mask, longer training, fine-tuning after extension, benchmark disagreement        | ProLong (Gao et al.)                                                             | paper             | 2024 |
| Budgets of long stages                                                                                            | Beam, Step 3.5 Flash, GLM-5, MAI-Base-1, MiniMax-M2, Nex N3, DeepSeek-V4.1-Flash | technical reports | 2026 |
| Loss of long scores after mid-training                                                                            | Nemotron 3.5                                                                     | technical report  | 2026 |
| Effective length under a fixed threshold                                                                          | RULER                                                                            | paper             | 2024 |
| Effective length without literal matches                                                                          | NoLiMa                                                                           | paper             | 2025 |
| Reasoning over facts in long text                                                                                 | BABILong                                                                         | paper             | 2024 |
| Decay and ranks up to 1M                                                                                          | ATLAS                                                                            | preprint          | 2026 |

## Further reading

- Gao et al., *How to Train Long-Context Language Models (Effectively)* (2024): controlled comparisons of data, mixtures, lengths, and fine-tuning for extension, all evaluated after fine-tuning (Gao et al. 2024a).
- Olmo Team, *Olmo 3* (2025), §3.5 and §3.6: microanneals, integration tests, and the extension recipe of a fully open model (Olmo Team 2025 (Olmo 3)).
- OLMo et al., *2 OLMo 2 Furious* (2024), §4: the first published microanneals, with their mixtures and scores (OLMo et al. 2024).
- Singhal et al., *Priming Base Models for Agentic Post-Training* (2026): mid-training evaluated after fine-tuning, with its limits stated (Singhal et al. 2026).
- Hsieh et al., *RULER* (2024), and Modarressi et al., *NoLiMa* (2025): two tests of effective context with two rules (Hsieh et al. 2024) (Modarressi et al. 2025).

## References

- Bao et al. 2026b. Nex N3-266B-Base Technical Report: Scaling Human Supervision to the Full Pre-training Corpus. https://arxiv.org/abs/2612.19608
- Chen et al. 2026i. The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence. https://arxiv.org/abs/2605.26494
- DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf
- Gao et al. 2024a. How to Train Long-Context Language Models (Effectively). https://arxiv.org/abs/2410.02660
- GLM-5 Team 2026. GLM-5: from Vibe Coding to Agentic Engineering. https://arxiv.org/abs/2602.15763
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hsieh et al. 2024. RULER: What's the Real Context Size of Your Long-Context Language Models?. https://arxiv.org/abs/2404.06654
- Huang et al. 2026h. Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters. https://arxiv.org/abs/2602.10604
- Huang et al. 2026i. ATLAS: All-round Testing of Long-context Abilities across Scales. https://arxiv.org/abs/2605.28079
- Kuratov et al. 2024. BABILong: Testing the Limits of LLMs with Long Context Reasoning-in-a-Haystack. https://arxiv.org/abs/2406.10149
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Mo et al. 2025. Mid-Training of Large Language Models: A Survey. https://arxiv.org/abs/2510.06826
- Modarressi et al. 2025. NoLiMa: Long-Context Evaluation Beyond Literal Matching. https://arxiv.org/abs/2502.05167
- NVIDIA et al. 2026c. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI. https://arxiv.org/abs/2610.38095
- OLMo et al. 2024. 2 OLMo 2 Furious. https://arxiv.org/abs/2501.00656
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- Peng et al. 2026c. TrajLong: Co-Designing Agentic and Long-Context Supervision for Mid-Training. https://arxiv.org/abs/2610.04973
- Singhal et al. 2026. Priming Base Models for Agentic Post-Training: An Open Midtraining Recipe. https://arxiv.org/abs/2610.22019
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
