# Monitoring in production

Source: https://xserban.github.io/folia/frontier-systems/posts/f8-4-production-monitoring/ · Version 0.20 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [safeguard.sh 2026, GenAI conventions explainer, What should be sampled or dropped?], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what can be learned about the answers of a service for which no key exists, when the service should decline to answer, and how the cause of worse answers is found. The lecture builds on the evaluation of 200 questions in Lecture 8.1 and on the silent faults of Lecture 5.4. Lecture 8.5 continues with requests that are meant to cause harm.*

## Introduction

An evaluation compares the answers of a model with a key. A service in use has no key. A user asks a question, reads the answer, and usually does not report whether it was right. The programs that supervise the service see that a reply was sent in four seconds and that no step failed. Whether the reply was correct is not among the things they measure.

This lecture explains what can nevertheless be learned about such answers. There are three sources of evidence. The *record of a request* shows which steps were carried out and what each step received. The *agreement of repeated answers* shows how uncertain the model is. A *small sample graded by people* shows how often the answers are wrong. Each source misses something that another one can reveal, and the lecture follows all three through one example, from a single answer to the search for a fault.

**Running example.** The evaluation of Lecture 8.1 is put into use. Model A answers questions about texts. On 200 graded questions about 40 texts, 62% of its single answers were right. The service now lets the model answer every question five times, compares the five answers, and returns the one that occurs most often. If the answers differ too much, it can decline and refer the user to the text. All numbers of the example are invented.

**Outline.** §1 describes the record of one request and what it may contain. §2 calculates the uncertainty of an answer by hand for three questions. §3 examines how well this uncertainty finds wrong answers, in the example and in published comparisons. §4 chooses a threshold above which the service declines, and states what can be promised about the remaining answers. §5 follows one incident from the first sign to its cause and compares it with published ones. §6 combines the parts into a plan.

**To remember.** Without a key, use three kinds of evidence together: records of requests, agreement of repeated answers, and a graded sample.

## 1. What a request leaves behind

**In short.** Every request leaves a trace, that is, a list of its steps with times and sizes. Traces show where a request was slow or failed. They do not show whether the answer was right. The texts of questions and answers are sensitive, and are therefore not recorded unless somebody decides so.

A service consists of several programs, and one question passes through many of them. To understand a single request afterwards, their records have to be connected.

### The trace of one request

A trace is the connected record of one request. It consists of spans. A span describes one step with its name, its start and end, and the step that called it. For a model call it also contains the name of the model, the number of tokens read and written, and the reason why the model stopped.

A user asks when a certain bridge was widened. The service needs eight steps for the answer, five of them at the same time.

| Step                                 | Start | Duration | Tokens read | Tokens written | Ended with |
|:-------------------------------------|------:|---------:|------------:|---------------:|:-----------|
| Whole request                        | 0.0 s |    4.1 s |             |                |            |
| Model call: which text is needed?    | 0.0 s |    0.6 s |         310 |             24 | tool call  |
| Tool: fetch the text                 | 0.6 s |    0.3 s |             |                |            |
| Five model calls at the same time    | 0.9 s |    2.4 s |  8,750 each |        60 each | stop       |
| Model call: compare the five answers | 3.3 s |    0.8 s |         420 |              5 | stop       |

The five calls take up most of the time, because each of them reads the complete text of about 8,400 tokens. If the request had been slow, the table would show which step was responsible.

The last column needs care. “Stop” means that the model ended its answer by itself, and other values report, for example, that the permitted length was reached. The value describes how the text ended and contains no judgement of its content. The same holds for errors. A step is marked as failed if a program reported a failure, and a wrong answer in correct form is not a failure for any program. A trace without errors is therefore compatible with a wrong answer. Such faults are called silent, like the errors of chips in Lecture 5.4 (see also Lecture 7.6 §7).

**To remember.** Read a trace to see what each step received and how long it took. Do not take the absence of errors as evidence for a right answer.

### Numbers for all requests, traces for a few

Durations, token counts, and errors can be summed over all requests. These totals are called *metrics*. They need little space, are kept for every request, and serve for the latency objectives of the service (see Lecture 7.1 §3). A trace is much larger, so services usually keep only a sample.

How the sample is drawn decides what can be found later. Head sampling decides at the start of a request, for example for 1% of all requests at random. The sample then represents the traffic, but it contains rare faults only rarely. With 100,000 requests per day, a fault in one of 1,000 requests occurs 100 times, and about one of these cases is kept. *Tail sampling* decides at the end and can keep all requests that were slow or failed. It suits the work of agents, because only the end shows whether a run was interesting [safeguard.sh 2026, GenAI conventions explainer, What should be sampled or dropped?]. A silent fault gives no reason to keep the trace, however. A useful combination is a random sample, all failed and slow requests, and all requests whose answers disagreed or that a user reported.

> **Calculation.** Traces kept: 1% of 100,000 requests per day: 1,000 traces; A fault in one of 1,000 requests: 100 cases per day, of which about 1 is kept

Recording can itself disturb a service. Authors from Alibaba and Shanghai Jiao Tong University report that a widely used library sent its records from a background thread that blocked the main program for more than 100 ms at times [StriaTrace: Efficient Tracing and Diagnosis for Online LLM I, Section 5.2.3 Minimizing Runtime Overhead]. The delay of the recording has to be measured like that of any other component.

**To remember.** Keep a random sample of traces for comparisons, and in addition every request with a sign of trouble.

### What is recorded, and for how long

The table above contains no word of the question or the answer. This is the usual state. Under the common conventions for such records, OpenTelemetry, no prompts and no arguments of tools are captured by default, because they can contain sensitive data [OpenTelemetry 2026, GenAI observability post, Configure telemetry export]. An operator can switch the capture on. The reasons against it are the cost of storage, legal requirements, and the fact that data on operation and data of users need different rights of access [safeguard.sh 2026, GenAI conventions explainer, How are prompts and completions captured, and why is content capture opt in?].

Two properties of recorded texts are easily overlooked. First, records are copied into queues, files, and archives, and each copy has its own period of retention, so a prompt that the application deletes after 30 days may survive for a year in an archive of traces [safeguard.sh 2026, GenAI conventions explainer, Retention and copies]. Secondly, texts can be stored outside the trace with a reference to them. In one form of this, according to the same explanation by the company safeguard.sh, a sample of 1% of the traces does not mean that only 1% of the prompts are stored [safeguard.sh 2026, GenAI conventions explainer, The upload hook], since the store receives all of them.

How long records must or may be kept depends on the service. The EU AI Act requires providers of *high-risk* systems to keep the automatically produced logs for a period that suits the purpose of the system, and for at least six months unless other law provides otherwise, in particular the law on personal data [AI Act, consolidated text of 27 July 2026, ¶612]. According to the text of July 2026, this part applies from December 2027 [AI Act, consolidated text of 27 July 2026, ¶2023] or from August 2028 [AI Act, consolidated text of 27 July 2026, ¶2024], depending on the kind of system. An ordinary question service is not automatically a high-risk system, and for such services our sources name no general period. At the other extreme, some customers contract that their texts are not kept. OpenAI writes about such agreements that it does not retain the generated texts, but does screen them for certain risks [GPT-5 System Card, Section 5.3.2.4 API access].

Privacy also limits diagnosis. In a report on three faults of 2025, Anthropic writes that its internal controls limit how and when engineers can see the conversations of users [Anthropic 2025, postmortem, Why detection was difficult], and that this made the faults harder to reproduce. A service should therefore have other means ready: test requests of its own whose texts may be read, and a way for users to submit a conversation deliberately.

**To remember.** Decide before the first fault which texts are kept, where every copy lies, who may read it, and when it is deleted.

The conventions in December 2026

OpenTelemetry defines common names, so that programs of different makers can be read together. For models, the conventions prescribe among others:

| What                                              | Name                                                      |
|:--------------------------------------------------|:----------------------------------------------------------|
| Model that was requested, and model that answered | `gen_ai.request.model`, `gen_ai.response.model`           |
| Tokens read and written                           | `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` |
| Reasons for the end                               | `gen_ai.response.finish_reasons`                          |
| Steps of an agent                                 | spans `invoke_agent`, `chat`, and `execute_tool`          |

The names are not yet stable. The first separate release of these conventions [open-telemetry/semantic-conventions-genai releases, v0.1.0 (2026-11-21)] appeared in November 2026 and renamed several metrics. For example, the duration of model calls moved to a new metric [open-telemetry/semantic-conventions-genai releases, 🛑 Breaking changes 🛑]. A chart that reads the old name becomes empty without an error, so the version of the conventions should be fixed and changed deliberately.

**To remember.** Record the version of the conventions, and treat an empty chart as a possible fault of the recording.

## 2. How uncertain is one answer?

**In short.** Ask the model the same question several times. If the answers differ in meaning, the model is uncertain. If they agree, it is consistent, and it may still be wrong. The entropy of the groups of equal answers expresses the disagreement in one number.

Models usually select their words at random with calculated probabilities, so repeated attempts at one question can differ (see Lecture 1.4 §6). This variation contains information about the single answer.

### Three questions with five answers each

A text in the service states: *The bridge was built between 1928 and 1931. It was opened to traffic in May 1932. In 1964 it was widened, and since then it has had four lanes, twice as many as before.* Users ask three questions, and the model answers each five times. The table shows only the answers, without the explanations in the replies.

| Question                                   | Five answers                                                            | Groups by meaning | Returned | Right?  |
|:-------------------------------------------|:------------------------------------------------------------------------|:------------------|:---------|:--------|
| When was the bridge widened?               | “1964”, “In 1964”, “It was 1964.”, “The year 1964”, “Widened in 1964”   | 5                 | 1964     | yes     |
| When was it opened to traffic?             | “1932”, “In May 1932”, “1931”, “It was 1932.”, “In 1931”                | 3 and 2           | 1932     | yes     |
| How many lanes did it have at its opening? | “Four”, “4 lanes”, “It had four.”, “Four lanes”, “The bridge had four.” | 5                 | four     | no, two |

A first idea would be to compare the answers as strings. This fails, because all fifteen strings are different. Each question then appears equally uncertain. What matters is the meaning, so answers with the same meaning are put into one group. The first question has one group of five. The second has two groups, of three and two answers.

Entropy turns the groups into one number. Each group has a share of the answers. The smaller the share, the more surprising it is to receive an answer from this group, and surprise is measured as the natural logarithm of 1 ÷ share. Entropy is the average surprise. For the second question, the shares are 0.6 and 0.4, and the entropy is 0.67. With a single group, the share is 1, nothing is surprising, and the entropy is 0. Over strings it would be 1.61 for every question, the largest value that five answers permit.

> **Calculation.** Entropy of the groups 3 and 2: Shares: 3 ÷ 5 = 0.6 and 2 ÷ 5 = 0.4; ln(1 ÷ 0.6) = 0.511 and ln(1 ÷ 0.4) = 0.916; 0.6 × 0.511 + 0.4 × 0.916 = 0.673

> **Calculation.** Entropy of five different wordings: Five shares of 0.2, each with ln(1 ÷ 0.2) = 1.609; 5 × 0.2 × 1.609 = 1.609

The entropy of the groups by meaning is called *semantic entropy*. We calculate it by counting. A second form weights the answers with the probabilities that the model assigned to them. Farquhar et al. (2024), whose paper in Nature we cite after the authors’ own post, use it to find answers for which a model makes something up for no reason, and gives a different answer if it is asked again [Farquhar et al. 2024, OATML blog post, What is hallucination?].

The third question shows the limit of the method. The model overlooks that the four lanes date from 1964, and it does so in every attempt. The entropy is 0, as for the first question, although the answer is wrong. Repetition reveals whether the model varies. An error that it makes every time produces no variation. Figure 1 shows the three questions, and the answers can be changed there.

**Figure 1.** Five answers to one question, their groups by meaning, and the entropy of the groups. The first and the third question have the same entropy of 0, although one is answered correctly and the other wrongly. *Try:* select an answer to replace it by another one, and observe how a single deviating answer raises the entropy from 0 to 0.50. *Simplified:* the answers are invented, and the grouping is free of errors.

**To remember.** Compare answers by meaning. Disagreement is a sign of an unreliable answer, whereas agreement only shows that the model is consistent.

### How much five answers can show

Five answers are a small sample. With five, only seven patterns of groups exist, and the entropy can take only seven values: 0 for full agreement, 0.50 for four against one, 0.67 for three against two, and up to 1.61 if all differ. The pattern also depends on chance. A model that answers a question correctly in 80% of its attempts gives the right answer five times in a row in 33% of cases. The question then appears certain, although every fifth answer is wrong.

> **Calculation.** Full agreement by chance: 0.8⁵ = 0.328

More answers reduce this chance, and they cost more. The authors of the method write that more are better, but about five are sufficient [Farquhar et al. 2024, OATML blog post, How it works]. Later studies often use ten. Because of the comparison of the answers, the authors estimate the total effort at roughly ten times that of a single answer [Farquhar et al. 2024, OATML blog post, What does all this mean?]. If all attempts share a long text, a service can reuse the processed text (see Lecture 7.2 §3), and the additional effort is smaller.

With so few answers, the size of the largest group tells almost as much as the entropy. We therefore use this size from here on: 5 of 5, 4 of 5, 3 of 5, or at most 2 of 5 answers agree.

**To remember.** For five answers, count how many agree with the most frequent one. This needs no logarithm and orders the questions almost in the same way as the entropy.

### Who decides that two answers agree?

For a year or a number, a simple program can do the grouping. For sentences, a second model is needed. The usual test asks whether each of two answers follows from the other [Kossen et al. 2024, Section 3 Semantic Entropy], since an answer that only follows in one direction says less than the other. A new answer is compared with one member of every group. If it belongs to none, it opens a new group. Five equal answers need four comparisons, five different ones ten.

> **Calculation.** Calls for one question: Five answers: 5 calls; Each new answer against one answer of every group: at most 4 + 3 + 2 + 1 = 10 comparisons; All five equal: 4 comparisons

The grouping can fail in both directions, and the authors report an example of each. In one case answers with a complete date and answers with only the year were separated [Farquhar et al. 2024, OATML blog post, How well does it work?], so the model appeared uncertain. In the example of the bridge, “In May 1932” would then form a group of its own, and the entropy would rise from 0.67 to 1.05. In the other case “brain” and “central nervous system” were treated as equal, although the question distinguished them [Farquhar et al. 2024, OATML blog post, How it works]. A real disagreement was hidden.

> **Calculation.** Entropy if one answer is grouped apart: Groups of 2, 1, and 2, shares 0.4, 0.2, and 0.4; 0.4 × 0.916 + 0.2 × 1.609 + 0.4 × 0.916 = 1.055

Long answers cause a further difficulty. Two reports of one page never have exactly the same meaning, so they have to be divided into single statements first. The authors propose such a method for paragraphs [Farquhar et al. 2024, OATML blog post, Key differences to our earlier paper]. Most results in this lecture concern answers of a few words, and some concern single sentences.

**To remember.** Inspect some dozens of groupings from your own service before you trust the number that is calculated from them.

## 3. Does uncertainty find the wrong answers?

**In short.** Disagreement identifies many wrong answers, and full agreement misses the rest. How good the signal is depends on the model and on the questions. Before a service pays for five answers, it should compare the result with signals that cost almost nothing.

Whether uncertainty is useful can only be tested where the right answers are known. We therefore return to graded questions, first in the example and then in published studies.

### The 200 questions sorted by agreement

Model A has answered each of the 200 graded questions five times. For every question, the service returns the answer of the largest group. The questions are sorted by the size of this group.

| Largest group  | Questions | Returned answer wrong | Share wrong |
|:---------------|----------:|----------------------:|------------:|
| 5 of 5         |        92 |                    12 |         13% |
| 4 of 5         |        34 |                    10 |         29% |
| 3 of 5         |        44 |                    22 |         50% |
| at most 2 of 5 |        30 |                    18 |         60% |
| **All**        |   **200** |                **62** |     **31%** |

The returned answer is right for 138 questions, or 69%, compared with 62% for a single attempt (see Lecture 7.8 §3 for the limits of such a vote). The less the answers agree, the more often the returned one is wrong. In the first row, 12 answers are wrong with full agreement, as in the question about the lanes.

> **Calculation.** Right answers after grouping: 80 + 24 + 22 + 12 = 138 of 200 = 69%; One attempt: (80 × 5 + 24 × 4 + 22 × 3 + 20 × 2 + 18 × 1) ÷ 1,000 = 62%

To compare signals, studies use one number, the AUROC. Take one question that was answered wrongly and one that was answered correctly, both at random. The AUROC is the probability that the signal rates the wrong one as more uncertain, where a tie counts as one half. A value of 0.5 corresponds to guessing and 1 to perfect separation. In the example it is 0.74.

> **Calculation.** Pairs of a wrong and a right answer: 62 wrong × 138 right = 8,556 pairs; The wrong one has the smaller group in 5,356 pairs, both are equal in 1,900; (5,356 + 1,900 ÷ 2) ÷ 8,556 = 0.74

The AUROC describes the order of all questions. It does not state how many of the returned answers are wrong at a chosen limit, which is what a service needs to know. §4 calculates this directly.

**To remember.** Read the AUROC as a comparison of pairs. It compares signals with each other and gives no error rate for a service.

### Against simple methods

Five answers cost at least five times as much writing as one. The signal must therefore be compared with one that is available at once: the probability that the model itself assigned to the words of a single answer. Phillips et al. made this comparison for four small open models and three sets of questions with short answers (Phillips et al. 2026). For each set, the semantic entropy was calculated from ten additional answers [Phillips et al. 2026, Appendix A Method Details, ‘Dataset generation’], while the answer to be judged was a separate one.

| Model        | General knowledge (TriviaQA) | Biomedicine (BioASQ) | Medical examinations (MedicalQA) |
|:-------------|:-----------------------------|:---------------------|:---------------------------------|
| Llama 3.2 3B | 0.66 → 0.88                  | 0.66 → 0.74          | 0.69 → 0.69                      |
| Qwen3 4B     | 0.63 → 0.84                  | 0.66 → 0.72          | 0.61 → 0.65                      |
| Gemma 3 4B   | 0.50 → 0.75                  | 0.65 → 0.78          | 0.64 → 0.70                      |
| Ministral 8B | 0.78 → 0.82                  | 0.68 → 0.81          | 0.55 → 0.77                      |

*AUROC for finding wrong answers: probability of a single answer → semantic entropy of ten answers. From Table A2 of the study. Each value has a standard deviation of about 0.03 to 0.06, estimated by repeated selection from the test questions.*

In 11 of 12 cells, the entropy is higher. The size of the gain ranges from nothing to 0.25, and with about 150 test questions in each set, differences of a few hundredths are not shown. The study limits its result to questions with short answers [Phillips et al. 2026, Limitations] and to models with 3 to 8 billion parameters [Phillips et al. 2026, Limitations]. A language model decided whether an answer was right, so errors of this judge are included as well (see Lecture 8.2).

A second simple method also needs several answers but no entropy: it counts how many of them agree. Wang et al. compared both on medical multiple-choice questions with Qwen3-8B. Counting reached 0.677, 0.698, and 0.640 on three sets, and the entropy 0.681, 0.703, and 0.641 [Wang et al. 2026f, Table 2]. The probability of a single answer was close to guessing or worse [Wang et al. 2026f, Table 2]. For answers that consist of a letter, no grouping by meaning is needed, and the entropy adds almost nothing to the count. The method that the authors propose reached 0.696, 0.704, and 0.659, which is their own measurement of their own system.

The authors of the semantic entropy report in their post better values than all their baselines [Farquhar et al. 2024, OATML blog post, How well does it work?]. This is a claim about their own method as well. The table above comes from other authors and points in the same direction, with large differences between models and data.

**To remember.** Before you use repeated answers, measure on your own questions what a single answer’s probability and a simple count achieve.

### Wrong with full agreement

How often is a unanimous answer wrong? The study by Wang et al. provides counts. A system produced eight answers to each question. On three sets of medical examination questions, 55% to 59% of the questions were answered unanimously, and 13.4%, 17.7%, and 22.3% of these answers were wrong [Wang et al. 2026f, Section 4.3 The Unanimous Layer]. On a set for experts, 29% were unanimous, and 79% of these were wrong [Wang et al. 2026f, Section 4.3 The Unanimous Layer]. The harder the questions, the less full agreement meant.

Within the group of unanimous answers, no count and no entropy of the answers can distinguish right from wrong, because the value is the same for all. Other signals still can. In the study, the probability of the answer’s words reached an AUROC of 0.680 within this group [Wang et al. 2026f, Section 4.3 The Unanimous Layer]. This value belongs to one of the three sets. Evidence of a different kind can add to it: together with the authors’ own signals, the AUROC was 0.730 [Wang et al. 2026f, Section 4.3 The Unanimous Layer]. In the example of the bridge, a program could check whether the text really contains a sentence that supports “four lanes at the opening”. Wang et al. confronted the model with counter-evidence. Wrong unanimous answers were then changed in 14.0% to 26.5% of cases, and right ones in 3.3% to 5.5% [Wang et al. 2026f, Section 1 Introduction]. This helps, but about three quarters or more of the wrong answers remained. Another model, Llama-3.1-8B, changed 54.2% of the wrong answers, but also up to 28.3% of the right ones [Wang et al. 2026f, Section 4.3 The Unanimous Layer].

**To remember.** For answers with full agreement, counting says nothing further. Add evidence of another kind, first a comparison with the source text, and test whether the probability of the answer helps.

### Signals from inside the model

A cheaper way avoids the additional answers. While the model reads a question, a small linear classifier evaluates its internal values and estimates whether repeated answers would differ. Such a classifier is called a linear probe, and Lecture 8.7 explains how it is trained. Kossen et al. trained probes on semantic entropy, for which no graded answers are needed. For detecting wrong answers on *new* kinds of questions, they were better than probes that had been trained on graded answers [Kossen et al. 2024, Section 7 SEPs Are Cheap and Reliable Hallucination Detectors], by 8 to 11 hundredths of the AUROC for answers of a few words and by 2 to 6 for whole sentences. They did not reach the methods that repeat the answer [Kossen et al. 2024, Section 5 Experiment Setup]. If graded answers of the same kind are available, the order can change. On general knowledge, the probe with graded answers was at least as good as the probe on semantic entropy for all four models of Phillips et al. (0.75 to 0.89 against 0.72 to 0.78). Compared with the repeated answers themselves, it was better for Qwen, worse for Llama and Ministral [Phillips et al. 2026, Section 3.2 Model-Specific Failure Modes], and equal for Gemma.

In a service, the cost of such probes can be small, but it depends on the serving program. A preprint measured an increase of the median time per token by 1.4% to 3.8% for 16 classifiers, against 8.6% to 13.4% in another system that evaluated only nine [Zhao et al. 2026d, Section 5 Evaluation]. The authors measured their own system on two models, the other on one. This describes the cost and says nothing about how many wrong answers are found.

**To remember.** A probe costs much less than repeated answers. Whether it finds as many errors has to be tested, also on questions that differ from those of its training.

Two extensions of the idea

**Strength in place of probability.** Ma et al. evaluate the internal scores of the model before they are converted into probabilities. This keeps differences between questions with full agreement. In their data, the share of wrong answers among questions with full agreement approaches 50% in some sets [Ma et al. 2025b, Section 1 Introduction]. There, they report an advantage of more than 13 points in the AUROC, 63 against 50 on average, over semantic entropy [Ma et al. 2025b, Section 4.3 Ablation Studies, ‘4.3.1 Results on questions with single cluster’], which cannot distinguish anything in this group. The result comes from the authors of the method and two models.

**Training the model to decline.** Tjandra et al. use the entropy to teach a model to decline uncertain questions. They measure a distance that combines wrong answers and unnecessary refusals, and report for answers of one sentence a reduction by up to 30.1% [Tjandra et al. 2024, Section 7 Results and Discussion]. This is the comparison with the weaker of two other training methods. Compared with the stronger one, we calculate 9% (0.399 to 0.364), and compared with the untrained model 4% (0.380 to 0.364).

**To remember.** Ask of each reported gain what it is compared with. The untreated model and the simplest signal have to be among the baselines.

## 4. When should the service decline?

**In short.** A strict threshold returns fewer answers, and fewer of them are wrong. If the threshold is simply chosen so that the graded sample looks good, the real rate of errors is often higher. A test of every candidate avoids this. Its promise holds for independent questions of the same kind as in the sample, and on average over many answers. For up to 5% of all possible samples, the procedure may accept an unsuitable rule.

A service that may decline has two properties: the *share answered* and the *share wrong among the answered*. The threshold exchanges one for the other. Studies call them coverage and risk, and the procedure as a whole selective prediction.

### Four possible thresholds

With five answers per question, the service has four possible rules. We calculate both shares for each of them from the table in §3, by adding its rows from the top.

| The service answers if |   Answered | Wrong among them | Share wrong |
|:-----------------------|-----------:|-----------------:|------------:|
| all five agree         |   92 (46%) |               12 |       13.0% |
| at least four agree    |  126 (63%) |               22 |       17.5% |
| at least three agree   |  170 (85%) |               44 |       25.9% |
| always                 | 200 (100%) |               62 |       31.0% |

The operator decides that at most 25% of the returned answers may be wrong. This limit is high, and most uses would demand less. We choose it because 200 questions cannot support a much stricter one, as will become clear.

The simple procedure takes the rule that answers most questions and remains below the limit in the sample. Here this is “at least four agree”, with 17.5%. The procedure has a defect that Lecture 8.1 describes for the best of several scores: whichever rule had luck in this sample is preferred. We simulated a model for which *no* rule keeps the limit, since even with full agreement 25.5% of its answers are wrong. The simple procedure nevertheless found an apparently suitable rule in 48 of 100 samples.

**To remember.** A share below the limit in the sample is an observation. It does not yet support a promise about future answers.

### A threshold with a guarantee

The operator wants to be able to say: *at most 25% of the returned answers are wrong, and the procedure that leads to this statement accepts an unsuitable rule for at most 5% of all possible graded samples.* The 5% refer to the drawing of the graded sample. If many operators each graded their own random sample and followed the procedure, at most 5% of them would accept a rule whose true share of wrong answers is above 25%. This is not the probability that one particular promise is false. The 25% are a long-run share as well: among 100 returned answers, more than 25 can be wrong by chance.

The following test provides such a promise. For each rule, we assume the opposite, namely that its true share of wrong answers is 25%, just at the limit. We then calculate how probable it would be to see so few wrong answers in the sample. If this is very improbable, the assumption is rejected and the rule is accepted.

As four rules are tested, there are four occasions for an error. The permitted 5% is therefore divided among them, and each test may use 1.25%. Statisticians call this the Bonferroni correction. The complete procedure is known as *Learn then Test*. We cite it after its use by Wang et al., who test every threshold in this way [Wang et al. 2026f, Section 3.3 Stratified Certification].

The probabilities below come from the binomial distribution, whose formula stands at the end of §4 at the Research depth. They treat the 200 questions as independent and ignore for now that five of them belong to each text.

**All five agree.** If 25% of such answers were wrong, 23 of 92 would be expected, with a standard deviation of √(92 × 0.25 × 0.75) = 4.2. Only 12 occurred, 2.6 standard deviations fewer. The probability of 12 or fewer is 0.4%, below 1.25%. The rule is accepted.

**At least four agree.** Of 126 answers, 31 or 32 would be expected to be wrong, and 22 were. The probability of 22 or fewer is 2.9%, above 1.25%. The rule is not accepted, although its share of 17.5% lies clearly below 25%.

> **Calculation.** Chance of so few wrong answers at a true rate of 25%: 92 questions, 12 or fewer wrong: 0.38%; 126 questions, 22 or fewer wrong: 2.9%; Limit for each of four tests: 5% ÷ 4 = 1.25%

The service may therefore answer only with full agreement. It answers 46% of the questions in place of 63%. This is the price of the promise with a sample of 200 questions.

The same test can be expressed as an upper bound: the largest true share at which so few wrong answers would still have a probability of 1.25%. For full agreement, it is 23%, and for at least four, 26%. A rule is accepted if its upper bound is below the target. Figure 2 shows both values for the four rules.

**Figure 2.** Share of wrong answers among those returned, for the four rules, with the upper bound that follows from the test at a level of 1.25% for each rule. The calculation treats the questions as independent and ignores that five belong to each text. A rule is accepted if its upper bound is at or below the target. With 200 graded questions and a target of 25%, only full agreement is accepted, although two rules lie below the target in the sample. *Try:* set the number of graded questions to 400, as if it had been planned from the start. The observed shares remain the same, the upper bounds fall, and a second rule is accepted. *Simplified:* the shares do not change with the size of the sample, as they would in reality.

In the simulation of the model for which no rule keeps the limit, the tested procedure accepted a rule in 0.7% of the samples, compared with 48% for the simple one. The guarantee has a price in the other direction as well. If the model has exactly the rates of the example, the test accepts no rule at all in 30% of samples.

A stricter limit needs more graded questions. For 20%, even full agreement fails with 200 questions, because the probability is 5.7%. If 800 questions had been planned from the start, with the same shares, it would be 0.03%, and the rule would be accepted.

> **Calculation.** The same tests for a limit of 20%: 200 questions, 12 or fewer of 92 wrong: 5.7%; 800 questions at the same rates, 48 or fewer of 368 wrong: 0.03%

No sample size permits less than about 13%, however, since this is the share of wrong answers with full agreement. A limit of 10% requires a better signal or a better model.

**To remember.** Fix the limit, the candidates, and the number of questions first, then test. If no candidate is accepted, do not move the limit. A repeated test with more questions is a further occasion for an error, so the permitted 5% has to be divided among the planned repetitions as well.

### On which conditions the guarantee rests

The calculation is exact, but it relies on four conditions. None of them can be verified from the calculation itself.

- **The same kind of questions.** The graded questions have to be a random sample of those that the service will receive. Questions written by the developers do not fulfil this.
- **Independent questions.** In the example, five questions belong to each text, and their errors are related. In the invented data of Lecture 8.1, the results of Model A within a text have a correlation of about 0.19. If this also holds for the questions with full agreement, the probability rises from 0.4% to about 1.1%, just below the permitted 1.25%. [Calculation: Rough correction for texts: Of the four other questions about a text, 46% also have full agreement: 4 × 0.46 = 1.84; Factor for the variance: 1 + 1.84 × 0.19 = 1.35; Standard deviation at a true rate of 25%: √(0.25 × 0.75 × 1.35 ÷ 92) = 5.2 points; (25 − 13.0) ÷ 5.2 = 2.28 standard deviations; Chance: 1.1%, limit 1.25%] A correlation of 0.22 would already exceed it, and the calculation is only approximate. Once the texts are taken into account, the 200 questions are therefore not sufficient to decide about this rule. The example is no evidence of how strongly real questions are related. In our simulation of a model without a suitable rule, false promises rose from 0.7% to 2.1% of the samples with related questions, and to 5.1%, more than permitted, with an extreme relation. The operator should therefore grade questions from more texts, with one question for each.
- **Rules fixed in advance.** Whoever looks at the results and then adds a fifth rule has made more than four tests.
- **Correct grading.** A judge that overlooks errors makes every share too small (see Lecture 8.2).

In addition, the promise concerns the average over all returned answers. In the study by Wang et al. (below), a limit of 15% was kept for the unanimous answers as a whole, whereas in emergency medicine 19.1% of those returned were wrong [Wang et al. 2026f, Table 8]. The group contains only 42 questions, so this value is uncertain, but a promise about the total does not cover each group. If a group matters, it needs its own graded questions and its own test.

**To remember.** A guarantee covers independent questions of one kind, on average, and the 5% concern the drawing of the sample. Write next to it for which questions, texts, model version, and period it was obtained.

### When the questions change

In the fourth month, a new department begins to use the service, and half of the questions now concern its technical regulations. The model answers these with the same confidence as before: 46% of the questions still receive five equal answers. For the new texts, however, 47% of these unanimous answers are wrong. The total among the returned answers rises from 13% to 30%.

> **Calculation.** Wrong answers among those returned after the change: Half as before, 13%, and half new, 47%; (13 + 47) ÷ 2 = 30%

We constructed the case so that no automatic signal moves: the share of declined questions, the duration, and the entropy are unchanged. The guarantee has not been refuted either, since it was given for other questions.

In practice, the kind or the length of the questions may reveal such a change, and this would be a reason to grade more. How many answers are wrong is shown only by grading. Suppose that people grade 100 randomly selected returned answers each week. At 13%, about 13 of them are wrong. If 21 or more count as an alarm, a false alarm occurs in 1.7% of weeks, or about once a year. At 30%, the alarm is given in the first week with a probability of 98%.

> **Calculation.** Alarm at 21 wrong answers of 100: True rate 13%: reached with a probability of 1.7%; True rate 24%: 79%; True rate 30%: 98%

A new version of the model is a change as well. Shire and Kim fixed the threshold of a probe and then updated the model beneath it. In the worst case, false alarms rose from 1.01% to 15.12%, although the AUROC hardly changed [Shire and Kim 2026, Abstract]. The probe was meant to recognise harmful requests. The order of the cases had remained and the scale had moved. In this case no new grading was necessary, because setting the threshold again on stored harmless requests restored the rate of false alarms [Shire and Kim 2026, Abstract]. A promise about wrong answers, in contrast, needs a new graded sample after an update.

**To remember.** Grade a random sample continuously. Agreement and entropy can remain the same while the answers become worse.

### What published studies achieve

Phillips et al. used the simple procedure and observed that thresholds did not keep strict limits [Phillips et al. 2026, Section 3.4 Correctness Signals Can Be Effective in Strict Safety Regimes] for signals based on entropy. With a probe trained on graded answers in addition, their own proposal, the limits were kept more closely [Phillips et al. 2026, Section 3.4 Correctness Signals Can Be Effective in Strict Safety Regimes]. The case shown is one model, Ministral 8B, on biomedical questions.

Wang et al. tested their thresholds with the method of this section (Wang et al. 2026f). On *all* questions of one medical examination, the simple procedure led to 15.7% wrong answers at a limit of 10% [Wang et al. 2026f, Section 4.4 Certification Results], and the tested procedure accepted no threshold at all. Among the questions with unanimous answers, their system with Qwen3-8B answered 55% at a limit of 15%, and 9.0% of these answers were wrong [Wang et al. 2026f, Section 4.4 Certification Results]. Without any selection, 13.4% would have been wrong, so the limit was easy to keep and only difficult to *prove*. With 875 graded questions that had all been answered unanimously, the share answered rose to 89%, and at the stricter limit of 10%, 22% could be answered [Wang et al. 2026f, Section 4.4 Certification Results]. In 50 random divisions of the same questions, the limit was never exceeded [Wang et al. 2026f, Appendix E Certification Protocol and Proof, ‘Protocol’]. These are the authors’ own results for multiple-choice questions, and they write that an operator has to calibrate on its own questions, and again when these change [Wang et al. 2026f, Section 5.3 Discussion and Limitations].

Some limits are out of reach for every signal. If 31% of all answers are wrong and at most 10% of the returned ones may be, at least (31 − 10) ÷ (100 − 10) = 23% of the questions have to be declined, even by a signal that recognises every error. Kotte examined 44 combinations of model and data set. For 31 of them, a test on a graded sample led to the conclusion that no signal could keep a limit of 10% while declining at most 20% [Kotte 2026, Abstract]. This calculation needs only the share of wrong answers and can be made before any signal is built.

> **Calculation.** Smallest share to be declined: Of 200 questions, 62 are answered wrongly; Decline k of them, all wrong: (62 − k) ÷ (200 − k) = 0.10; k = (62 − 20) ÷ 0.9 = 47 questions, or 23%

**To remember.** First calculate from the share of wrong answers whether the limit is attainable at all. Only then compare signals.

#### Why dividing the 5% keeps the promise (research level)

Call a rule *bad* if its true share of wrong answers is above the limit. The promise is broken only if the procedure accepts a bad rule.

Consider one bad rule with n returned answers in the sample. If the questions are independent, the number of wrong answers W has a binomial distribution with a true share above the limit a. The probability of w or fewer wrong answers is largest when the share is as small as possible, and is therefore less than at the share a itself. The test calculates

$$
p = \sum_{i=0}^{w} \binom{n}{i} a^i (1-a)^{n-i}
$$

and accepts the rule if p is at most 0.05 ÷ m, where m is the number of rules. For a bad rule, this happens with a probability of at most 0.05 ÷ m. The probability that *any* of the bad rules is accepted is not greater than the sum of these probabilities, and there are at most m of them. It is therefore at most 5%.

The argument does not need the rules to be independent, which they are not, as they share their questions. Nor does it need a good signal. With a useless signal, the promise still holds, and usually no rule is accepted. It also explains why the simulated 0.7% lies far below 5%: the errors of the four rules overlap, and three of the four were much worse than the limit.

**To remember.** The guarantee follows from the test and the sample. The quality of the signal determines only how many questions can be answered.

## 5. From a sign to the cause

**In short.** When the answers become worse, four steps lead to the cause: determine when it began, find which requests are affected, compare the traces of the same request before and after, and repeat it with a single change. In three published incidents with worse answers, users gave the first sign or an important part of it, while most evaluations looked normal.

A fault that stops a service is noticed at once. This section treats the other kind, in which every request ends normally and the answers are worse than before.

### An incident step by step

The following incident is invented, since we have found no published traces of real users. It was constructed so that all automatic alarms remain silent, and it takes place before the change of §4, when about 13% of the returned answers were wrong.

**The first sign.** On Monday, people grade the weekly sample of 100 returned answers. 24 are wrong, whereas about 13 were expected. The alarm at 21 is reached. No other alarm has been given: errors and the share of declined questions are normal, and the duration has not risen.

**Is it real?** By chance alone, 21 or more wrong answers occur in 1.7% of weeks. The operator therefore treats the sign as real, and has the 24 answers graded by a second person. The grading is confirmed.

**When did it begin?** The weekly sample contains only about 14 answers for each day, too few to date the change. The operator therefore has 100 more answers graded for each of the last ten days, together with their questions. This is possible because it had decided beforehand to keep these texts for 30 days, with restricted access (see §1). Up to Monday of the previous week the share is as usual, and from Tuesday on it is higher. Three things were changed on that Tuesday: the version of the tool that fetches texts, the text of a menu, and the number of servers in one region.

**Which requests are affected?** The 100 answers of the weekly sample are divided by region, by version of the model, by kind of question, and by length of the text. Only the last division shows a difference. Of 60 answers about short texts, 8 were wrong, or 13% as before. Of 40 answers about long texts, it was 16, or 40%. The difference is 27 ± 17 points. One of several divisions can show such a difference by chance, so this is a direction for the search and no proof.

> **Calculation.** Long and short texts: Long: 16 ÷ 40 = 40%. Short: 8 ÷ 60 = 13%; √(0.40 × 0.60 ÷ 40 + 0.133 × 0.867 ÷ 60) = 8.9 points; Difference: 27 ± 1.96 × 8.9 = 27 ± 17 points

The first two questions limit the search in time, and the third limits it to a part of the traffic. Now the traces become useful, because it is known which of them to compare. The operator selects a question about a long text that the service itself asks every day as a test, so that its content may be read. Figure 3 shows this request before and after the Tuesday.

**Figure 3.** The same request before and after the fault began. Every step ended normally in both cases, and the later request was even faster. The difference is the number of tokens that the five model calls read: 8,750 before and 2,398 after. *Try:* select a step to see its values in both traces. *Simplified:* the traces are invented and contain only the steps of the example.

**What do the traces show?** All steps are present, none reports an error, and all model calls end with “stop”. The five model calls, however, read 2,398 tokens in place of 8,750. In all traces with long texts since Tuesday, this number remains below 2,500. The new version of the tool returns at most 2,048 tokens of a text and does not report that it has removed the rest.

**Why was nothing else noticed?** The model answered from the part of the text that it received. It did so consistently, so the five answers agreed, and the signal from §2 remained calm. The duration improved. One metric had changed clearly: the average length of the fetched text had fallen from about 3,100 to 1,500 tokens. It had been recorded all the time, but nobody had defined an alarm for a value that falls.

> **Calculation.** Average length of the fetched text: Before: 0.6 × 1,200 + 0.4 × 6,000 = 3,120 tokens; After: 0.6 × 1,200 + 0.4 × 2,048 = 1,539 tokens

**Is this the cause?** So far, the change of the tool only coincides with the fault. The operator repeats 40 test questions about long texts twice, with the old and with the new version of the tool, and changes nothing else. With the old version 5 answers are wrong, with the new one 16. On 13 questions the results differ, and in 12 of them only the new version is wrong. Chance would produce so uneven a result in 0.3% of cases.

> **Calculation.** Test of the 13 requests that differ: Only wrong with the new version: 12. Only wrong with the old one: 1; Chance of 12 or more of 13 on one side: 2 × (13 + 1) ÷ 2¹³ = 0.3%

**The repair** is to return to the old version. Two permanent checks follow. The tool must report when it shortens a text, and a daily test question asks for a fact in the last paragraph of a long text.

The order of the steps matters. Whoever begins by reading individual traces will find peculiarities in almost every one of them and cannot tell which are new. And if a repair is made without the repeated test, nobody learns whether it removed the cause or whether the fault only became less visible.

If an answer to a user was wrong, the repair of the service is not the end. The traces tell which requests received a shortened text, so the affected users can be informed.

**To remember.** Proceed in a fixed order: confirm the sign, date it, divide the requests, compare traces, and repeat with a single change.

### Published incidents

The table lists six incidents in the same form, as the operators themselves describe them, and the box below it quotes their words. It is a selection of accounts that contain enough detail, and it permits no comparison of the companies: an operator that reports nothing does not appear.

| Operator and period                                                                                                                                    | First sign                                                                                    | Usual measurements at that time                                                                                                            | What helped to find or limit the cause                                                                                                 |
|:-------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------|
| OpenAI, April 2025. A new version of GPT-4o agreed too readily with users                                                                              | Before the release, a remark of some expert testers. Afterwards, two days of use and feedback | Evaluations and a test with a small number of users looked good. None examined this behaviour                                              | A changed system prompt, then the return to the previous version, which took about 24 hours                                            |
| Anthropic, 5 August to 18 September 2025. Three faults in serving made answers worse, one of them for 16% of the requests to a model in the worst hour | Reports of users from early August on. The investigation began in late August                 | The evaluations did not show the degradation                                                                                               | Descriptions and examples from users, and patterns across uses                                                                         |
| Anthropic, 4 March to 20 April 2026. Three changes made the answers of Claude Code worse                                                               | Reports of users from early March on                                                          | Tests had shown slightly weaker results for the first change and no loss for the third. The reported problems were not reproduced at first | Reproducible examples from users. For the third change, tests without single lines of the instructions                                 |
| Google, 10 June 2026. Gemini failed for many requests                                                                                                  | Automatic alarms for a high rate of errors                                                    | Errors were visible at once                                                                                                                | Fewer requests to an overloaded database, and longer storage of its answers. Errors for about 7 hours, full restoration after about 15 |
| OpenAI, 29 September 2026. Requests to ChatGPT, Codex, and the API failed for some users                                                               | Not stated                                                                                    | Failed requests and timeouts                                                                                                               | Switching off a new feature. Most effects ended about 30 minutes after the beginning, and the rest about five hours later              |
| AI21, undated. A fault in the serving program vLLM produced meaningless text once in about a thousand prompts during training                          | Monitoring of the probabilities of the words                                                  | The faulty text had high confidence                                                                                                        | Comparison with a second program for the same model, and a test with little memory. The correction was published                       |

What the operators write

**OpenAI, April 2025.** The company followed the early use for two days, including the feedback of users [OpenAI 2025, on sycophancy (second article), What we did to address the issue], and then recognised that the behaviour did not meet its expectations. Before the release, its evaluations had generally looked good [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?]. Some expert testers had said that the model felt slightly off [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?], and the company released it because of the good results. It calls this the wrong decision [OpenAI 2025, on sycophancy (second article), Why did we not catch this in our review process?]. A change of the system prompt was the first remedy. The return to the previous version took about 24 hours [OpenAI 2025, on sycophancy (second article), What we did to address the issue].

**Anthropic, 2025.** The first reports of users “were difficult to distinguish from normal variation” [Anthropic 2025, postmortem, ¶2], and the evaluations did not show the degradation [Anthropic 2025, postmortem, Why detection was difficult]. The company writes that it had relied too heavily on evaluations with much noise [Anthropic 2025, postmortem, Why detection was difficult], and that it did not immediately connect a sudden increase of reports on 29 August with its own change of that day [Anthropic 2025, postmortem, Why detection was difficult]. One fault affected 0.8% of the requests to Sonnet 4 at first and 16% in the worst hour [Anthropic 2025, postmortem, 1. Context window routing error]. Lecture 9.5 §2 follows this case by date. Descriptions, examples, and patterns across uses [Anthropic 2025, postmortem, What we're changing] helped to isolate the faults.

**Anthropic, 2026.** Reports were examined from early March on [Anthropic 2026, postmortem of April, ¶7]. Neither internal use nor evaluations reproduced the problems at first [Anthropic 2026, postmortem of April, ¶7]. The first change was deliberate: to shorten very long waiting times, the model reasoned less by default, although internal tests had shown slightly weaker results [Anthropic 2026, postmortem of April, A change to Claude Code's default reasoning effort], and the company later called this the wrong choice [Anthropic 2026, postmortem of April, ¶6]. The second was a fault that repeatedly deleted earlier reasoning. The third, an instruction to write briefly, was found by removing single lines of the instructions and running a broader set of evaluations [Anthropic 2026, postmortem of April, A system prompt change to reduce verbosity], one of which showed a loss of 3%.

**Google, June 2026.** The fault was detected by internal alarms for a high rate of errors [Google incident report, June 2026, Google Workspace Status Dashboard] and lasted, with elevated errors, for about 6 hours and 55 minutes [Google incident report, June 2026, Google Workspace Status Dashboard]. Full restoration was confirmed after 14 hours and 49 minutes [Google incident report, June 2026, Google Workspace Status Dashboard].

**OpenAI, September 2026.** A new feature caused repeated background checks [OpenAI incident report, September 2026, ¶9], which exhausted the internal network. The feature was switched off, and most effects ended about 30 minutes after the beginning [OpenAI incident report, September 2026, ¶4], at 11 am, and the remainder by 4:07 pm. The report does not state how the fault was noticed (OpenAI incident report, September 2026).

**AI21.** The fault occurred once in about a thousand prompts [AI21, vLLM Mamba debugging post, One token to corrupt them all: a vLLM debugging tale] during training. It was found by monitoring the probabilities of the words [AI21, vLLM Mamba debugging post, The problem: gibberish in the haystack], and the faulty text had high confidence [AI21, vLLM Mamba debugging post, The problem: gibberish in the haystack]. The cause lay in the open program vLLM, to which AI21 contributed the correction [AI21, vLLM Mamba debugging post, The problem: gibberish in the haystack].

**To remember.** In reports of incidents, look for the first sign and for the check that failed to show the fault. Both can be transferred to your own service.

The two loud faults showed themselves by errors, and for one of them the report names an alarm. In the three incidents with worse answers in a public service, users gave the first sign or an important part of it, while most evaluations looked normal. In the case of AI21, high confidence accompanied meaningless text. The cause was a fault of the program and not a misreading as in §2, but in both cases confidence was no evidence of a right answer.

Evaluations can miss a fault for a simple reason: they ask other questions, under other conditions, than the users do. Even similar situations can lead to different behaviour. OpenAI compared how agents respect warnings in a safety evaluation and in approximately matching, de-identified records of use. The success rates differed by 10.2 to 37.4 points [Eval-production behavior gaps in agent safety and the role o, Measuring the eval-production behavior gap], and all six models were better in use than in the evaluation. An evaluation can therefore also show a worse result than the service achieves in use. How such faults arise in a fleet of servers, and how a gradual release limits them, is the subject of Lecture 7.6.

**To remember.** Make it easy for users to report a bad answer together with its request, and sort the reports by the date of your own changes.

### When there are too many signs

In a large service, some value is unusual at every moment. A program that always names the most suspicious component will then also name one when the component is innocent. The authors of CoreSec, a system for faults in networks, therefore let their program decline explicitly if the evidence is ambiguous [Gaikwad and Pandey 2026, CoreSec (OSDI page), ¶3]. According to a summary by others, wrong accusations at Azure fell from 18–22% to less than 1%, while every abstention was counted as a missed cause [tinda.cloud 2026, OSDI 2026 troubleshooting papers, Scene 5. The right to say “I don’t know” — RCA that abstains]. This is the idea of §4, applied to a diagnosis: it may decline, and its declining is counted.

A second idea is to record details only when they are needed. StriaTrace, a system for the serving of language models at Alibaba, always records a few important points and traces in detail only during abnormal phases [StriaTrace: Efficient Tracing and Diagnosis for Online LLM I, Abstract]. The normal state is learned while the service runs. Its authors name the consequence: a fault that has been present from the beginning is not detected, because the baseline was learned in a degraded state [StriaTrace: Efficient Tracing and Diagnosis for Online LLM I, Section 6.4 StriaTrace in Production]. A fixed reference, such as the daily test questions of the example, does not have this weakness.

**To remember.** Allow a diagnosis to end without a finding, count these cases, and compare with a fixed reference in addition to the recent past.

## 6. A plan for one service

**In short.** Each signal finds certain faults and misses others. A plan therefore combines numbers for all requests, daily test questions, uncertainty, reports of users, and a graded sample. It states for each of them how often it is examined and who acts.

The previous sections lead to the following plan for the service of the example. The numbers of requests and samples are chosen for a small service and have to be adapted.

| What                                            | How much                                | What it finds                                  | What it misses                       |
|:------------------------------------------------|:----------------------------------------|:-----------------------------------------------|:-------------------------------------|
| Metrics: errors, duration, tokens at every step | all requests, alarms in both directions | loud faults, and changes of length             | wrong answers of normal form         |
| Test questions with known answers               | 50 per day, half of them on long texts  | faults that affect these questions             | kinds of questions not included      |
| Agreement of five answers                       | all requests                            | uncertain answers                              | consistent errors, changed questions |
| Comparison of the answer with the text          | all answers with full agreement         | statements without support in the text         | errors that are in the text itself   |
| Reports of users                                | all                                     | unexpected faults                              | errors that users do not notice      |
| Graded random sample                            | 100 returned answers per week           | the share of wrong answers, whatever the cause | rare faults                          |

Only the last row measures what the operator has promised in §4. All other signals are faster and cheaper, and their value consists in finding a particular fault before the weekly sample does.

Two rare faults show the limit of the sample. If one answer in 1,000 is dangerously wrong, 100 graded answers per week will contain such a case about once in ten weeks. Rare and serious errors need a targeted search, in which suspicious answers are selected for grading. Such a selection must not be mixed with the random sample, since the share of wrong answers in it says nothing about all answers (see Lecture 8.5).

### Introducing a new signal

A signal that intervenes, for example by declining answers, should first run without effect. In such a shadow run, it evaluates real requests, and its decisions are only recorded. Anthropic reports a run of this kind for a system that detects dangerous requests. In December 2025, it would have refused 0.05% of the requests to Claude Sonnet 4.5 [Cunningham et al. 2026 (Constitutional Classifiers++), Section 6 Production-Grade Constitutional Classifiers]. Such a run measures how often the signal intervenes. How many cases it misses can only be learned from graded requests or deliberate tests.

The monitoring itself can also fail, and then silence looks like a good state. In an examination of OpenAI’s internal monitoring, employees of the institutes METR and Redwood Research estimated, with much uncertainty about the exact share, that a gap had probably left something like 10% of the eligible internal traffic of one tool unmonitored from May to July 2026 [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶5]. OpenAI had found the gap itself before the examination and closed it while this was under way. The examiners also found two settings with which agents could have started a copy of themselves without monitoring [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶5], although the monitoring could have caught this step itself [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶5]. OpenAI has since stated that most of the weaknesses are repaired [Red-Teaming OpenAI’s Internal Agent Monitoring Systems, ¶6], which the examiners have not verified. At Anthropic, METR found for the autumn of 2026 that agents working inside the company could start other agents with little or no monitoring [Independent Assessment of Anthropic’s Agent Control and Moni, Defenses against rogue internal deployments, ‘Traditional security boundaries’]. Safeguards added in November left considerable gaps [Independent Assessment of Anthropic’s Agent Control and Moni, Defenses against rogue internal deployments, ‘Traditional security boundaries’]. METR estimated the delay of the monitoring after the fact at a median of about 19 hours [Independent Assessment of Anthropic’s Agent Control and Moni, Defenses against rogue internal deployments, ‘Blocking classifiers’], and possibly more [Independent Assessment of Anthropic’s Agent Control and Moni, Defenses against rogue internal deployments, ‘Blocking classifiers’]. Two numbers therefore belong to every monitor: the share of requests that it has really examined, and the time until somebody sees its result. Lecture 8.5 discusses these tests further.

**To remember.** For every signal, record the share of requests examined, the delay, and the person who acts. Send a known bad case through it regularly.

## 7. Summary

**In short.** Traces show what happened in a request, and repeated answers show whether the model is consistent. Only graded answers show whether the service is right. With a sufficient graded sample, a service can choose when to decline and state a tested limit for the remaining errors. This holds for independent questions of the same kind, and the procedure may fail for up to 5% of the samples.

- **Traces.** A trace lists the steps of a request with times and sizes. It can be free of errors although the answer is wrong. Texts are not recorded by default.
- **Uncertainty.** Five answers are grouped by meaning. In the example, 13% of the unanimous answers were wrong, 29% with four equal answers, and 50% to 60% below that.
- **Comparison.** In one study of small models, semantic entropy exceeded the probability of a single answer in 11 of 12 cases, by very different amounts. For medical multiple-choice questions, a simple count was almost equally good in another.
- **Threshold.** The simple rule answered 63% of the questions and promised nothing. The tested one answered 46% and supports the promise of at most 25% wrong answers, if the questions are independent and of the same kind. The procedure may fail for up to 5% of the samples. If the relation between questions about one text is taken into account, the case is too close to decide (about 1.1% against 1.25%).
- **Change.** If the questions change, agreement can remain the same while the errors more than double, as we constructed it in the example. A weekly sample of 100 graded answers reveals this.
- **Diagnosis.** Confirm, date, divide, compare, and repeat with a single change.

| Question of the operator             | Evidence                        | Condition                                                   | If it fails                                                      |
|:-------------------------------------|:--------------------------------|:------------------------------------------------------------|:-----------------------------------------------------------------|
| Which step was slow or failed?       | Trace                           | The trace was kept                                          | Repeat the request as a test                                     |
| Is the model uncertain here?         | Agreement of repeated answers   | Correct grouping by meaning                                 | Check groupings by hand                                          |
| Is a unanimous answer right?         | Source text, counter-evidence   | A source exists                                             | Person, or decline                                               |
| How many returned answers are wrong? | Graded random sample            | Independent questions, correct grading                      | One question for each text, second grader                        |
| Can a limit be promised?             | Test of each threshold          | Independent questions of the same kind, number fixed before | New sample and new test, for which a part of the 5% was reserved |
| What caused the change?              | Division, traces, repeated test | A reference from before                                     | Return to the previous version                                   |

**To remember.** Every statement about the quality of a service in use should name the graded sample on which it rests.

## 8. Open questions

- **How good are these signals in use?** The studies in §3 and §4 examine graded sets of questions. We found no published measurement of uncertainty signals in a service with real users.
- **What takes the place of groups for long answers?** A report contains many statements, of which some are right. Dividing them into single statements has been proposed. We have found no comparison of this with simple methods.
- **How can a change of the questions be recognised without grading?** Shifts in the kind of questions can be measured. Whether a given shift makes the answers worse is not known from the measurement.
- **Do larger models agree more often on wrong answers?** The counts in §3 concern models with about 8 billion parameters.

## 9. Check yourself

**Explain**

1.  A trace shows eight steps without errors, and each model call ended with “stop”. A colleague concludes that the answer was correct. What does the trace really show?
2.  Why does the third question about the bridge have an entropy of 0? Which additional evidence could reveal the error?

**Estimate**

3.  A model answers a question five times: “3 May 1990”, “on 3 May 1990”, “May 1990”, “3.5.1990”, “4 May 1990”. Group the answers, once with “May 1990” in the first group and once apart, and calculate the entropy in both cases.
4.  A service tests three thresholds on graded, independent questions. The limit is 10% wrong answers, and the procedure may accept an unsuitable threshold for at most 5% of the samples. For one threshold, 6 of 150 returned answers are wrong. The probability of 6 or fewer at a true share of 10% is 0.6%, and that of 9 or fewer is 6.0%. Is the threshold accepted? And with 9 wrong answers?
5.  Of all answers of a model, 25% are wrong. At most 5% of the returned ones may be. What share of questions must be declined at least?

**Diagnose**

6.  In a service, the share of declined questions falls from 20% to 8% within a week. The number of complaints rises. The model has not been changed. Name two possible causes, and state how you would distinguish them.
7.  A report says: “Our detector achieves an AUROC of 0.85 and therefore finds 85% of the wrong answers.” What is wrong, and which numbers are missing?

**Decide**

8.  An operator can grade 400 answers. Two proposals exist: 400 questions about 20 texts, or 400 questions about 400 texts. Which do you choose for the test of a threshold?
9.  A hospital wants to record all conversations in full for one year, so that every fault can be investigated. What do you recommend?

Answers

1.  It shows that all steps were carried out and that the model ended its texts by itself. The content was not examined. A shortened input, for example, would only be visible in the number of tokens read (§1, §5).
2.  All five answers have the same meaning, so there is one group with a share of 1. The text itself reveals the error: it says that the bridge has had four lanes since 1964, twice as many as before (§2, §3).
3.  Together: groups of 4 and 1, 0.8 × 0.223 + 0.2 × 1.609 = 0.50. Apart: groups of 3, 1, and 1, 0.6 × 0.511 + 2 × 0.2 × 1.609 = 0.95. The decision about the grouping almost doubles the value (§2).
4.  Each test may use 5% ÷ 3 = 1.7%. With 6 wrong answers, 0.6% is below it, and the threshold is accepted. With 9, 6.0% is above it, and the threshold is not accepted, although only 6% of the answers were wrong in the sample (§4).
5.  (0.25 − 0.05) ÷ (1 − 0.05) = 21%, if the signal recognises every error. Real signals need more (§4).
6.  The questions may now be of another kind, which the model answers consistently but wrongly, or the model may receive a shortened or wrong input and answer it with confidence. Compare the kinds of questions and the tokens read before and after, and grade a sample of the answers that are now returned (§4, §5).
7.  The AUROC is the probability that a wrong answer is rated as more uncertain than a right one. Missing are the threshold, the share of questions declined, and the share of wrong answers among the returned ones, as well as the model, the questions, and the value of a simple signal (§3).
8.  The 400 texts. Questions about one text have related errors, so that 20 texts are little more than 20 independent observations in the worst case, and the test assumes independence (§4).
9.  Record metrics for all requests, and keep the texts only for a limited sample or after a report, with restricted access and a fixed date of deletion. Add test questions of the hospital’s own, whose texts may be read. Whether a law prescribes logs or their deletion has to be clarified before, for this use in particular (§1).

## 10. Limits of the evidence

**The example and the incident are invented.** The numbers were chosen so that the simple and the tested procedure lead to different thresholds, and so that the changed questions and the fault remain hidden from all automatic alarms. The simulations confirm the calculations under their own assumptions.

**The studies on uncertainty examine answers of a few words or one sentence, and the comparisons in the tables of §3 small models.** Only the studies by the authors of the semantic entropy and of the probes also include large ones. Most studies were carried out by the authors of the method that is examined. The comparison with a simple signal comes from a preprint with about 150 test questions in each set. The original paper on semantic entropy was not available to us, so its results are cited from a post by its authors and from later work.

**The guarantee is proven only under its conditions.** Whether the graded questions resemble those of tomorrow has to be judged by people.

**The published incidents are accounts of the operators.** We have read no independent verification, and incidents that are not published are missing. Statements about how often each kind of first sign occurs cannot be derived from six cases.

Evidence for the main statements

| Statement                                                     | Source                          | Kind of source                                                   | Year                   |
|:--------------------------------------------------------------|:--------------------------------|:-----------------------------------------------------------------|:-----------------------|
| No texts recorded by default                                  | OpenTelemetry                   | post and conventions of the project                              | 2026                   |
| Copies with their own retention                               | safeguard.sh                    | explanation by a company                                         | 2026                   |
| Logs of high-risk systems for at least six months             | EU AI Act, consolidated text    | law, documentation tool without legal effect                     | 2026                   |
| Semantic entropy, its cost and its errors                     | Farquhar et al.                 | post by the authors of the method                                | 2024                   |
| Entropy against a single answer’s probability                 | Phillips et al.                 | preprint, four models with 3 to 8 billion parameters             | 2026                   |
| Counting against entropy, unanimous errors, tested thresholds | Wang et al.                     | preprint, own system, multiple-choice questions                  | 2026                   |
| Probes on semantic entropy                                    | Kossen et al.                   | preprint of the developers                                       | 2024                   |
| Cost of 16 classifiers in service                             | Zhao et al.                     | preprint, own system                                             | 2026                   |
| Smallest share to be declined                                 | Kotte                           | preprint, proof and 44 cases                                     | 2026                   |
| Fixed threshold after an update of the model                  | Shire and Kim                   | preprint, 18 comparisons                                         | 2026                   |
| Diagnosis that may decline                                    | CoreSec                         | summary page of the conference, numbers from a summary by others | 2026                   |
| Detailed traces on demand                                     | StriaTrace                      | conference paper on own system                                   | 2026                   |
| Published incidents                                           | OpenAI, Anthropic, Google, AI21 | reports of the operators                                         | 2025–2026, one undated |

## Further reading

- Farquhar et al., *Detecting hallucinations in large language models using semantic entropy*, post by the authors (2024): the idea, its cost, and four examples, one of which fails (Farquhar et al. 2024, OATML blog post).
- Phillips et al., *Entropy Alone is Insufficient for Safe Selective Prediction in LLMs* (2026): why a good AUROC does not yet give a good threshold (Phillips et al. 2026).
- Wang et al., *Unanimously Wrong* (2026), sections 3 and 4: errors with full agreement, and thresholds with a tested limit (Wang et al. 2026f).
- Anthropic, *A postmortem of three recent issues* (2025): a detailed account of a diagnosis with overlapping faults (Anthropic 2025, postmortem).

## References

- AI Act, consolidated text of 27 July 2026. Consolidated TEXT: 32024R1689 — EN. http://publications.europa.eu/resource/cellar/b1730fb2-8f1c-11f1-9262-01aa75ed71a1.0001.03/DOC_1
- AI21, vLLM Mamba debugging post. One token to corrupt them all: a vLLM debugging tale. https://www.ai21.com/blog/vllm-debugging-mamba-bug/
- Anthropic 2025, postmortem. A postmortem of three recent issues. https://www.anthropic.com/research/a-postmortem-of-three-recent-issues
- Anthropic 2026, postmortem of April. An update on Claude Code quality reports. https://www.anthropic.com/engineering/april-23-postmortem
- Cunningham et al. 2026 (Constitutional Classifiers++). Constitutional Classifiers++: Efficient Production-Grade Defenses against Universal Jailbreaks. https://arxiv.org/abs/2601.04603
- Eval-production behavior gaps in agent safety and the role o. Eval-production behavior gaps in agent safety and the role of eval-awareness. https://openai.com/safety-alignment/eval-production-behavior-gap/
- Farquhar et al. 2024, OATML blog post. Detecting hallucinations in large language models using semantic entropy. https://oatml.cs.ox.ac.uk/blog/2024/06/19/detecting_hallucinations_2024.html
- Gaikwad and Pandey 2026, CoreSec (OSDI page). The Abstention Protocol: RCA for Clos Fabrics (Operational Systems). https://www.usenix.org/conference/osdi26/presentation/gaikwad
- Google incident report, June 2026. Google Workspace Status Dashboard. https://www.google.com/appsstatus/dashboard/incidents/CzZUn98mhTcEiCJo27Kv
- GPT-5 System Card. GPT-5 System Card. https://cdn.openai.com/gpt-5-system-card.pdf
- Independent Assessment of Anthropic’s Agent Control and Moni. Independent Assessment of Anthropic’s Agent Control and Monitoring Systems. https://metr.org/blog/2026-12-22-anthropic-control-assessment/
- Kossen et al. 2024. Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs. https://arxiv.org/abs/2406.15927
- Kotte 2026. When Can Risk Control Certify LLM Outputs? Feasibility under Abstention Budgets. https://arxiv.org/abs/2606.29054
- Ma et al. 2025b. Semantic Energy: Detecting LLM Hallucination Beyond Entropy. https://arxiv.org/abs/2508.14496
- open-telemetry/semantic-conventions-genai releases. open-telemetry/semantic-conventions-genai releases. https://github.com/open-telemetry/semantic-conventions-genai/releases
- OpenAI 2025, on sycophancy (second article). Expanding on what we missed with sycophancy. https://openai.com/index/expanding-on-sycophancy/
- OpenAI incident report, September 2026. . https://status.openai.com/incidents/01M3Q4RK1SM4EMK445GGPG7C0N/write-up
- OpenTelemetry 2026, GenAI observability post. Inside the LLM Call: GenAI Observability with OpenTelemetry. https://opentelemetry.io/blog/2026/genai-observability/
- Phillips et al. 2026. Entropy Alone is Insufficient for Safe Selective Prediction in LLMs. https://arxiv.org/abs/2603.21172
- safeguard.sh 2026, GenAI conventions explainer. OpenTelemetry GenAI Semantic Conventions: Tracing LLM Calls and Agents. https://safeguard.sh/resources/blog/opentelemetry-genai-semantic-conventions-explained-tracing-llm-calls-and-agents
- Shire and Kim 2026. Operating-Point Failure of Frozen Guardrail Probes Under Backbone Updates. https://arxiv.org/abs/2611.19216
- StriaTrace: Efficient Tracing and Diagnosis for Online LLM I. StriaTrace: Efficient Tracing and Diagnosis for Online LLM Inference (Operational Systems). https://www.usenix.org/system/files/osdi26-wu-haonan.pdf
- tinda.cloud 2026, OSDI 2026 troubleshooting papers. The Code Was Fine and the Result Was Wrong: Five Papers That Changed Troubleshooting in 2026. https://tinda.cloud/en/production-debugging-osdi26/
- Tjandra et al. 2024. Fine-Tuning Large Language Models to Appropriately Abstain with Semantic Entropy. https://arxiv.org/abs/2410.17234
- Wang et al. 2026f. Unanimously Wrong: Certified Abstention from How Medical LLM Consensus Forms. https://arxiv.org/abs/2610.07570
- Zhao et al. 2026d. Multi-Signal Internal-State Online Quality Monitoring for LLM Serving. https://arxiv.org/abs/2612.03021
