# Compute at inference

Source: https://xserban.github.io/folia/frontier-systems/posts/f7-8-compute-at-inference/ · Version 0.6 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Brown et al. 2024, Section 4.1 Common Verification Methods Don’t Always Scale with the Sample Budget], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how more compute can be spent on a single question, by more attempts, by a longer answer, or by a better choice, and when the user receives a better answer for it. This lecture builds on Lecture 7.1 §1 and §2, Lecture 8.1 §4, and Lecture 6.3 §1.*

## Introduction

**In short.** A trained model can be given more compute for a single question. It can answer several times, think longer about one answer, or have its answers checked. More compute makes it more likely that a right answer is produced somewhere. Whether the user receives it depends on the step that chooses, and this step makes errors of its own.

Until now, Part 7 has treated the cost of a token: how a server produces many tokens quickly and cheaply. This lecture asks how many tokens a single question should receive. The weights stay as they are. What changes is the compute that is spent when the question arrives, called *compute at inference* or *test-time compute* in the literature.

There are three ways to spend it. The model can make *more attempts*, each a complete new answer to the same question. It can write *a longer answer*, with more reasoning before the result. Or the system can invest in *a better choice*, for example by letting a second model check every attempt. All three cost tokens, and all three have been reported to raise scores.

The reports are hard to compare for two reasons, and both run through the whole lecture. The first is that a right answer among several attempts is not yet a right answer for the user. Something has to choose, and the errors of this choice set a limit that more attempts cannot raise. The second is that studies measure different things and hold different things equal: some count tokens, others calls, time, or energy. Several disputes in the literature become much smaller once both are stated.

**Running example.** One question is put to a model. Each attempt is right with a probability of 40%. A verifier, here a second model that judges an answer, accepts 90% of the right answers and 20% of the wrong ones. These three values are invented. At first, all attempts and all verdicts are independent of each other. §3 gives up the first of these assumptions and shows what depends on the second. From §3 on, the 200 questions of Lecture 8.1 join the example. Prices come from Lecture 8.6, and times from Lecture 7.1.

**Outline.** §1 separates three quantities that are often confused: right in one attempt, contained in several, and returned. §2 compares ways to choose one answer, and §3 drops the assumption that attempts are independent. §4 turns to one longer answer and to the effort levels that providers offer. §5 calculates waiting time and cost, and §6 combines all this into rules for dividing a budget. The lecture builds on Lecture 7.1 §1 and §2, Lecture 8.1 §4, and Lecture 6.3 §1.

**To remember.** When a report says that more compute improved the answers, ask two questions first: was the right answer only among the attempts, or was it returned, and what was held equal in the comparison?

## Background: attempts, verifiers, and effort levels

**In short.** An attempt is one complete answer. A verifier is anything that accepts, rejects, or scores an answer. An effort level is a setting that asks a model to think more or less before it answers.

An *attempt* is one complete answer to a question, produced without knowledge of the other attempts. The model draws each token at random from its probabilities, so that two attempts can differ. Papers often call an attempt a *sample*. For an agent, a system that works on a task in many steps with tools, one attempt is the whole course of its work.

An answer is *contained* in a set of attempts if at least one of them is right. The share of questions for which this holds with $k$ attempts is called *pass@k* or *coverage* (see Lecture 8.1 §4). The *returned* answer is the one that the user finally receives. A system may also return nothing and *decline* the question.

A *verifier* is anything that accepts, rejects, or scores an answer. It can be a program that runs tests, a model that acts as a judge (see Lecture 8.2 for its errors), a model trained to give scores, often called a reward model, or a person. Choosing the attempt with the highest score is called best-of-N. In Lecture 7.4, “verify” and “accept” have another meaning. There, a large model checks single *tokens* that a small one has proposed, and the result follows the same probabilities as without this step. Here whole answers are checked, and the answer that the user receives changes.

An *effort level* is a setting of a request, such as “low” or “high”, that asks the model to spend fewer or more tokens on it. Most of these tokens are reasoning that the model writes before its visible answer. The literature calls longer answers *sequential* scaling and more attempts *parallel* scaling, and it calls a division of the budget *compute-optimal* if it gives the best result for a given amount of compute.

**To remember.** Two numbers describe a verifier that accepts or rejects: the share of right answers that it accepts, and the share of wrong answers that it accepts. Ask for both, because a single “accuracy” hides which error is frequent.

## 1. Four attempts at one question

**In short.** With four independent attempts, each right in 40% of cases, a right answer is among them in 87% of cases. A user who receives one of the four at random still has a right answer in only 40%. The difference between the two numbers is the work of the choice.

The model answers the question of the running example four times. All four attempts are wrong with a probability of 0.6⁴, or 13%. In the other 87% of cases, at least one of them is right. The user, however, asked for one answer. If the system returns one of the four at random, the answer is right in 40% of cases, exactly as with a single attempt. Three additional attempts were paid for and gave nothing.

> **Calculation.** Four attempts, each right in 40% of cases: All four wrong: 0.6⁴ = 13.0%; At least one right: 100% − 13.0% = 87.0%

Three quantities have to be kept apart. The first is the share of questions that *one attempt* answers correctly. The second is the share for which a right answer is *contained* in several attempts. The third is the share for which a right answer is *returned*. The second can never fall when attempts are added. The third can stay the same or even fall, as §2 and §3 show.

Measurements show how far the second and the third can lie apart. Brown et al. drew 10,000 attempts for each of 128 mathematical problems with Llama 3 8B and 70B. A right answer was contained for more than 95% of the problems [Brown et al. 2024, Section 4.1 Common Verification Methods Don’t Always Scale with the Sample Budget], whereas the returned answers, chosen by a vote or by a reward model, stopped improving at about 100 attempts [Brown et al. 2024, Section 4.1 Common Verification Methods Don’t Always Scale with the Sample Budget]. In a later analysis of public attempts by Llama 3 8B on mathematical problems, the vote stayed near 43% while a right answer was contained for 98% [Iyengar 2026, Section 1 Introduction].

The same distinction helps to read well-known results. The table lists four of them.

| Model and task                                                                       |                          One attempt |                                                                             More attempts | What the second number means                            | Measured by                                        |
|:-------------------------------------------------------------------------------------|-------------------------------------:|------------------------------------------------------------------------------------------:|:--------------------------------------------------------|:---------------------------------------------------|
| DeepSeek-Coder-V2, errors in software projects (SWE-bench Lite)                      |  15.9% [Brown et al. 2024, Abstract] |                                                                              56% with 250 | contained, found with the hidden tests of the benchmark | Brown et al., 2024 (Brown et al. 2024)             |
| o1, mathematics competition (AIME 2024, mean of its two exams with 15 problems each) |        74% [OpenAI 2024 (o1), Evals] |                                                           83% with 64, and 93% with 1,000 | returned, by a vote and by a learned score              | OpenAI, its own model, 2024 (OpenAI 2024 (o1))     |
| o1, science questions with four choices (GPQA Diamond)                               | 77.3% [OpenAI 2024 (o1), Appendix A] |                                              78.0% [OpenAI 2024 (o1), Appendix A] with 64 | returned, by a vote                                     | OpenAI, its own model, 2024 (OpenAI 2024 (o1))     |
| Three models trained by NVIDIA, competition mathematics                              |        not in the table of the paper | 76.2% to 81.3% contained, 62.9% to 69.1% returned [Moshkov et al. 2025, Table 10] with 16 | both, returned by a vote                                | NVIDIA, its own models, 2025 (Moshkov et al. 2025) |

Results with several attempts. The numbers of different rows cannot be compared with each other.

The first row shows what is possible *if* somebody can recognise the right attempt. The hidden tests of the benchmark did this here, and a user with an unsolved error in a program does not have them. The two rows on o1 come from one report. The same vote of 64 attempts added 9 points in the competition and less than 1 point on the science questions, so that a gain on one task says little about another.

**To remember.** Ask of every result whether the right answer was given in one attempt, contained in several, or returned. Only the last of the three describes what a user receives.

## 2. Choosing one answer

**In short.** A vote returns the most frequent answer. It works if the right answer is more frequent than any single wrong one. A verifier that accepts or rejects sets a ceiling: the returned answers can be right only as often as the accepted ones. In the example, with verdicts given independently, the ceiling is 75% for any number of attempts. Choosing the highest score can even become worse with more candidates.

Once several attempts exist, one of them has to be returned. This section compares three rules: the most frequent answer, an accepted answer, and the answer with the highest score. For now, attempts remain independent.

### A vote

A *vote* returns the answer that occurs most often among the attempts. The method is also called *self-consistency* or *majority voting*. It needs no verifier, but the answers must be comparable. Two numbers are equal or not, whereas two summaries of a text are never the same. Wang et al. at Google Research, who proposed the method, state that it applies to problems whose final answer comes from a fixed set [Wang et al. 2022, Section 2 Self-Consistency over Diverse Reasoning Paths], unless a measure of agreement can be defined for open texts.

In the example, the result depends on the *wrong* answers. If all wrong attempts give the same wrong answer, the vote of four returns the right one in 35% of cases, less often than a single attempt. If all wrong answers differ from each other, two equal answers are always right, and the vote returns the right answer in 61%. Both values follow from the number of right attempts among the four: none in 13% of cases, one in 35%, two in 35%, three in 15%, and four in 3%. Three or four right attempts always win. Against a single common wrong answer, two right attempts win only half of the ties, which gives 3 + 15 + 35 ÷ 2, or about 35%. Against wrong answers that all differ, two right attempts always win, and one right attempt wins a quarter of the ties among four different answers, which gives 3 + 15 + 35 + 35 ÷ 4, or about 61%. More attempts strengthen whichever answer is the most frequent. With a single common wrong answer, 32 attempts lower the result to 13%.

> **Calculation.** Vote of four attempts: Right attempts, 0 to 4: 13.0, 34.6, 34.6, 15.4, and 2.6% of cases; All wrong answers the same: 2.6 + 15.4 + 34.6 ÷ 2 = 35.2%; All wrong answers different: 2.6 + 15.4 + 34.6 + 34.6 ÷ 4 = 61.1%; Ties are broken at random

> **Calculation.** Vote with more attempts, all wrong answers the same: 5 attempts: 31.7%, 8 attempts: 29.0%, 32 attempts: 12.8%; All wrong answers different, 5 attempts: 71.5%

The success rate of one attempt therefore does not decide whether a vote helps. What counts is whether the right answer is more frequent than the most frequent wrong one. Chen et al. call a question difficult for a vote if a wrong answer is more likely than the right one [Chen et al. 2024, Section 4.1 When do more LM calls lead to an increase or decrease in performance?]. More calls improve the result on easy questions and worsen it on difficult ones [Chen et al. 2024, Section 1 Introduction], which they confirmed in experiments with GPT-3.5.

On mathematical word problems, the gain can be large. Wang et al. raised the accuracy of PaLM 540B, a model of Google, on the test GSM8K from 56.5% to 74.4% [Wang et al. 2022, Table 2]. The comparison is between 40 attempts [Wang et al. 2022, Section 3.2 Main Results] and a single answer, and hence not at equal cost.

**To remember.** Use a vote if answers can be compared and the right one is usually the most frequent. Before paying for more attempts, look at the most frequent wrong answer on questions with known solutions, because a vote amplifies it as well.

### A verifier

A verifier that accepts or rejects does not need comparable answers. It judges each attempt on its own, and the system returns one of the accepted ones.

In the example, an attempt is right and accepted in 0.4 × 0.9 = 36% of cases, and wrong and accepted in 0.6 × 0.2 = 12%. Of all accepted answers, 75% are therefore right. An attempt is accepted in 36% + 12% = 48% of cases and rejected in 52%. All four are rejected in 0.52⁴, or 7% of cases, and the system declines. Otherwise it returns an accepted answer, and the user receives a right one in 75% of the other 93%, or 70% of all cases, and a wrong one in 23%.

> **Calculation.** Share of right answers among the accepted ones: Right and accepted: 0.4 × 0.9 = 36%; Wrong and accepted: 0.6 × 0.2 = 12%; 36 ÷ (36 + 12) = 75%

> **Calculation.** Verifier with four attempts: Nothing accepted: 0.52⁴ = 7.3%; Right: 75% × 92.7% = 69.5%; Wrong: 25% × 92.7% = 23.2%

| Rule, with four attempts                | Right answer returned | Wrong answer returned | No answer |
|:----------------------------------------|----------------------:|----------------------:|----------:|
| One attempt, for comparison             |                 40.0% |                 60.0% |         0 |
| One of the four at random               |                 40.0% |                 60.0% |         0 |
| Vote, if all wrong answers are the same |                 35.2% |                 64.8% |         0 |
| Vote, if all wrong answers differ       |                 61.1% |                 38.9% |         0 |
| One of the accepted attempts            |                 69.5% |                 23.2% |      7.3% |
| Perfect verifier                        |                 87.0% |                     0 |     13.0% |

Four attempts at the question of the running example, with independent attempts and verdicts.

More attempts reduce the cases in which nothing is accepted. They do not change what an accepted answer is worth. This share of right answers among the accepted ones, called *precision*, is a *ceiling*: with any number of attempts, the returned answer is right in at most 75% of cases. This holds if each attempt at the question is judged independently of the others. If the verifier instead gave one verdict to all wrong attempts at a question and one to all right ones, a wrong answer that it rejects once would never be accepted, and the example could reach 79%. Stroebl et al. give the same argument for tests of programs: new attempts cannot lower the probability that a wrong one is accepted, so that accuracy has an upper bound at any budget [Stroebl et al. 2024, Abstract]. Figure 1 shows both curves.

> **Calculation.** One verdict for all wrong attempts at a question, one for all right ones, very many attempts: Only the right ones are accepted: 0.9 × 0.8 = 72%; Both are accepted, and 40% of the attempts are right: 0.9 × 0.2 × 0.4 = 7.2%; Together 79.2% right

**Figure 1.** With more attempts, a right answer is contained ever more often, but the share of right answers that are returned stops at a ceiling. For independent attempts the ceiling is 75%. *Try:* switch to attempts that fail together, the case of §3, and follow the wrong answers. *Simplified:* the success of an attempt and both error rates of the verifier are invented. In both states of the figure, verdicts are independent of each other, which real ones often are not. If a verifier repeats its errors, the wrong answers rise less.

The system can stop at the *first* accepted answer. Later accepted ones are not better, because the verifier does not rank them. In the example, the first accepted answer is right just as often, 70%, and is reached after 1.9 attempts on average instead of four. The second attempt is needed in 52% of cases, the third in 0.52² = 27%, and the fourth in 0.52³ = 14%, which gives 1 + 0.52 + 0.27 + 0.14 = 1.9.

> **Calculation.** Attempts until the first accepted answer, at most four: (1 − 0.52⁴) ÷ 0.48 = 1.93

The ceiling depends on both the verifier and the model. A verifier that accepts only 5% of the wrong answers raises it from 75% to 92%, and four attempts then return a right answer in 80% of cases. The error rate must be measured again when the model changes. On the programming test HumanEval+, the share of wrong programs that passed the simpler tests of HumanEval rose with the strength of the model, from 1.5% for Vicuna 7B to 31% for GPT-4o [Iyengar 2026, Section 6.3 Mechanisms, ‘Stronger generators fool fixed tests more; for scored verif…’]. For tests that a program passes or fails, the errors of a stronger model were thus harder to detect. For verifiers that give a score, the same analysis compared Llama 3.1 70B with 8B on MATH-500, a mathematical test, under 19 reward models. The wrong answers of the larger model passed a fixed threshold more often, but the effect disappeared once the threshold was set anew for each model, so that 90% of its right answers passed [Iyengar 2026, Section 6.3 Mechanisms, ‘Stronger generators fool fixed tests more; for scored verif…’].

> **Calculation.** Better verifiers with four attempts: Accepts 10% of the wrong answers: ceiling 36 ÷ (36 + 6) = 85.7%, returned 76.0%; Accepts 5%: ceiling 36 ÷ (36 + 3) = 92.3%, returned 79.5%

With a *single* attempt, a verifier lowers the number of right answers. In the example, 36% remain of 40%, because one right answer in ten is rejected and nothing takes its place. The same was measured with an agent on SWE-bench Verified. Filtering a single attempt lowered the share of solved tasks from 32.5% to 25.1% [Iyengar 2026, Section 6.1 The pilot-calibrated planner allocates near-optimally]. For a single attempt, a verifier is useful only if a wrong answer is worse than none.

**To remember.** Measure which share of the accepted answers is right. If every attempt is judged independently, more attempts at a question cannot raise this share, and only a better verifier or a better model does.

### Choosing the highest score

Many verifiers give a score and not a verdict, and the system returns the attempt with the highest score. More candidates then bring two effects. A right answer with a high score becomes more likely, and so does a wrong answer whose score is high by error. If the score is imperfect, the second effect can win.

Cobbe et al. at OpenAI saw this in 2021 with a trained verifier of 6B parameters on GSM8K. Accuracy rose up to 400 candidates and fell beyond that [Cobbe et al. 2021, Section 5.1 Test Time Compute]. Khalaf et al. show in theory that, for a broad class of such methods, the true quality either moves in one direction throughout or turns exactly once [Khalaf et al. 2025, Section 2 Inference-Time Reward Hacking] as the selection becomes stronger. A rise followed by a decline is one of the possible courses (Khalaf et al. 2025). Lecture 6.2 §7 explains the same effect in training, where a policy is optimised against a learned score.

A score can also be the best choice. In the result of o1 in §1, a learned score applied to 1,000 attempts gave more right answers than a vote of 64 did. The numbers of attempts differ, so that the gain cannot be assigned to the score alone. In Iyengar’s analysis of public verifiers, the highest score of Weaver, which joins several verifiers into one score, reached 86% to 93% on the mathematical test MATH-500, above about 81% for a choice by model judges [Iyengar 2026, Section 6.3 Mechanisms, ‘A strong scorer is not a universal selector’], but on the science questions of GPQA it reached only about 43%, below a single judge [Iyengar 2026, Section 6.3 Mechanisms, ‘A strong scorer is not a universal selector’].

**To remember.** With a learned score, test several numbers of candidates and keep the best one. More candidates also mean more chances for a wrong answer to deceive the score.

A better verifier or more attempts

Two verifiers can look equal with few attempts and differ with many. With few attempts, the most frequent failure is that no right answer exists. With many, it is that a wrong one is chosen. Dorner et al. prove that accuracy at a large budget cannot in general be predicted from observations at a small one [Dorner et al. 2025, Abstract]. In one of their examples, a single question put to a model of 1.7B parameters, the verifiers gave almost the same result up to three candidates and separated beyond [Dorner et al. 2025, Section 6 Experiments].

They also compare two rules at equal compute: the highest score among N attempts, and the first attempt whose score exceeds a threshold. The second is at least as good for a verifier whose ROC curve is concave [Dorner et al. 2025, Abstract]. The ROC curve shows, for every threshold, the share of right answers accepted against the share of wrong answers accepted. It is concave if an answer with a higher score is always at least as likely to be right as one with a lower score. A verifier that accepts or rejects is one point of this curve, so that two error rates describe it. For the highest score, the whole curve counts.

Another way to improve a verifier is to ask it several times. This helps only if its errors change from one call to the next. In one analysis, nine calls of model judges instead of one changed the result on mathematical problems by −0.3 to +0.1 points [Iyengar 2026, Section 6.3 Mechanisms, ‘Re-verification lowers the precision ceiling exactly when E…’], because many wrong answers deceived most of the judges. On science questions they added 1.2 to 4.8 points, more with more attempts [Iyengar 2026, Section 6.3 Mechanisms, ‘Re-verification lowers the precision ceiling exactly when E…’].

**To remember.** Compare verifiers at the number of attempts that will be used in production. A test with two or three attempts can hide the difference between them.

#### Choosing between partial answers (research level)

A verifier can also judge an unfinished answer. A system then ends paths that look wrong and continues the promising ones, which is called *tree search*. In *beam search*, a fixed number of paths is continued after each step. In *Monte Carlo tree search*, paths are chosen by the results of trial continuations. The model that judges single steps is called a *process reward model* (see Lecture 6.3 §6).

The possible gain is large if steps can be judged. Suppose that the answer of the running example consists of two halves that are independent and equally difficult, so that each half is right in 63% of cases. If the verifier judges halves as well as it judges whole answers, and each verdict is independent, four tries for each half return a completely right answer in 76% of cases, against 70% for four whole attempts. The ceiling rises only from 75% to 78%. Whether a half can be judged as well as a whole answer is what the studies disagree about.

> **Calculation.** Checking two halves of an answer: Each half right: √0.4 = 63.2%; Four tries and checks for each half, both right: 87.1%² = 75.9%; Ceiling: (0.569 ÷ (0.569 + 0.074))² = 78.4%; Perfect check: (1 − 0.368⁴)² = 96.4%

| Study                                                                                | Task and model                                    | Result                                                                                                                                                                               | Measured                                                                          | Held equal                                                                                                                                                |
|:-------------------------------------------------------------------------------------|:--------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------|
| Yao et al., 2023 (Yao et al. 2023)                                                   | puzzle “Game of 24”, 100 games, GPT-4             | 74% for a search with five paths, 9% for a vote of 100 [Yao et al. 2023, Section 4.1 Game of 24]                                                                                     | returned                                                                          | nothing in this comparison                                                                                                                                |
| Wu et al., 2024 (Wu et al. 2024)                                                     | mathematics, Llemma 7B and others                 | 46.8% for a search with 32 paths, 45.5% for 256 attempts, at about a seventh of the operations [Wu et al. 2024, Table 1]                                                             | returned, by a weighted vote                                                      | nothing exactly. The operations are compared at similar accuracy, and we found no statement that those of the scoring model are included                  |
| Yu et al., 2025 (Yu et al. 2025)                                                     | mathematics, two models of 7B                     | search guided by a judge of single steps more than 20% better with one path, worse from 16 on [Yu et al. 2025, Section 4.2 Scaling Flaws, ‘Scaling flaws of verifier-guided search’] | contained [Yu et al. 2025, Section 4.1 Experimental Setup, ‘Scaling beam search’] | number of complete paths                                                                                                                                  |
| Cinquin et al., 2025 (Cinquin et al. 2025)                                           | 23 sets of mathematical problems, Qwen2.5 Math 7B | 72.7% for the best of 8, 71.8% and 71.9% for beam search, 71.2% for Monte Carlo search, differences that are not significant [Cinquin et al. 2025, Table 1]                          | returned                                                                          | nothing. The searches cost substantially more [Cinquin et al. 2025, Section 4.2 Findings, ‘1. PRM-guided tree search methods do not outperform Best-of…’] |
| Snell et al., 2024, a study from Google DeepMind and UC Berkeley (Snell et al. 2024) | mathematics, PaLM 2, a model of Google            | search better with small budgets, often worse with large ones [Snell et al. 2024, Section 5.3 Analysis Results: Test-Time Scaling for Search with Verifiers]                         | returned                                                                          | number of generated paths                                                                                                                                 |

Studies of tree search, with what each measured and what it held equal.

The studies contradict each other less than their titles suggest. Yao et al. chose a puzzle in which the first step often decides, about 60% of the plain attempts having failed after it [Yao et al. 2023, Section 4.1 Game of 24], and in which an impossible rest is easy to recognise. Wu et al. and Yu et al. used different scoring models and measured different quantities. Snell et al. found that the benefit depends on difficulty: search became worse with larger budgets on easy questions, was better on harder ones, and did little on the hardest [Snell et al. 2024, Section 5.3 Analysis Results: Test-Time Scaling for Search with Verifiers]. With small budgets, a method that adapts to the difficulty came close to the best of N attempts with up to four times less compute [Snell et al. 2024, Section 5.3 Analysis Results: Test-Time Scaling for Search with Verifiers], but the difficulty was estimated from 2,048 attempts for each question, and this cost was not counted [Snell et al. 2024, Section 3.2 Estimating Question Difficulty for Compute-Optimal Scaling].

**To remember.** Ending wrong paths early helps only as far as a single step can be judged. Test the verifier on unfinished answers before building a search on it.

## 3. Attempts that fail together

**In short.** The attempts at one question are not independent of the question. Some questions are solved in almost every attempt and others in almost none. Attempts then gain much less than the formula for independent attempts promises. On questions that are never solved, more attempts can even raise the number of wrong answers, because each new attempt is another chance for a verifier that errs to accept a wrong one.

The calculation of §2 gave every attempt the same chance of 40%. In a real set of questions, the chance differs from question to question, and models tend to repeat the same errors. Both reduce what additional attempts can add.

### Unequal difficulty

Let half of the questions be solved in 80% of attempts and the other half never. One attempt is still right in 40% of cases, so that a test with single attempts cannot distinguish this case from the first. With four attempts, however, a right answer is contained in only 50% of cases and not in 87%. The verifier returns a right one in 47%. Once the easy half is solved, more attempts have nothing left to gain.

> **Calculation.** Half of the questions solved in 80% of attempts, half never: One attempt: (80 + 0) ÷ 2 = 40%; Four attempts, contained: (99.8 + 0) ÷ 2 = 49.9%; Returned right: (94.4% + 0) ÷ 2 = 47.2%; Returned wrong: (5.2% + 59.0%) ÷ 2 = 32.1%; Never solved: 1 − 0.8⁴ = 59.0% receive a wrong answer

Lecture 8.1 §4 explains this effect for pass@k. A measured case is as clear as the invented one. Llama 3 8B solved an average problem of the test MATH in 27% of attempts. With equal difficulty, ten attempts would contain a right answer for 96% of the problems. The success rates of the single problems give 61%, since over a third of the 128 problems, 44 in number, resist nearly every attempt [Iyengar 2026, Section 1 Introduction, ‘Three obstacles’]. Schaeffer et al. show that a small share of tasks with very low success rates determines how slowly the total grows with the number of attempts [Schaeffer et al. 2025, Abstract].

The 200 questions of Lecture 8.1 were each attempted five times. 80 of them were solved in all five attempts, 36 in none, and 84 in some. One attempt is right in 62% of cases, and at least one of five in 82%. Lecture 8.4 §3 lets the five attempts vote: the returned answer is right for 69% of the questions. This lies between the 63% that would result if all wrong answers to a question were the same, and the 75% that would result if they all differed.

> **Calculation.** Bounds for the vote of five on the 200 questions: All wrong answers to a question the same: (22 + 24 + 80) ÷ 200 = 63.0%; All different: (18 ÷ 5 + 20 + 22 + 24 + 80) ÷ 200 = 74.8%

The verifier of the running example, applied to the same attempts with independent verdicts, would return a right answer for 75% of the questions, a wrong one for 19%, and none for 6%. A single attempt with the same check would return 56% right and 8% wrong answers, and none for 37%. All gains from the additional attempts come from the 84 questions in the middle. Nothing can be gained on the 80 that are always solved, nor on the 36 that never are.

> **Calculation.** The verifier on the 200 questions: 0 of five right, 36 questions: 0.0 / 67.2 / 32.8% right, wrong, and declined; 1 of five right, 18 questions: 60.5 / 35.4 / 4.1% right, wrong, and declined; 2 of five right, 20 questions: 79.6 / 19.8 / 0.5% right, wrong, and declined; 3 of five right, 22 questions: 89.3 / 10.6 / 0.1% right, wrong, and declined; 4 of five right, 24 questions: 95.5 / 4.4 / 0.0% right, wrong, and declined; 5 of five right, 80 questions: 100.0 / 0.0 / 0.0% right, wrong, and declined; Weighted by the number of questions: 74.7 / 19.0 / 6.3%

> **Calculation.** One attempt with a check on the 200 questions: Right: 62% × 0.9 = 55.8%; Wrong: 38% × 0.2 = 7.6%; Declined: 36.6%

**To remember.** Attempts help with questions that are solved sometimes. Attempt a sample of your own questions several times and count how many are solved always, sometimes, and never before estimating what more attempts will bring.

### The same wrong answer

If several attempts agree, the answer looks reliable. Agreement shows only that the model produces this answer often. A wrong answer can be frequent as well.

Two studies measured how concentrated wrong answers are. Denisov-Blanch et al. examined 128 problems with 200 attempts each, and of these only the problems for which the most frequent answer was wrong [Denisov-Blanch et al. 2026, Section 4.2 Correlated Errors Explain the Failure, ‘Correlated mistakes in verifiable dom…]. On the test MATH, this was the case for 4% to 26% of the problems. For them, the most common wrong answer accounted for 65% to 87% of the wrong attempts, and on harder competition problems for 20% to 63% [Denisov-Blanch et al. 2026, Section 4.2 Correlated Errors Explain the Failure, ‘Correlated mistakes in verifiable dom…]. Kim et al. compared *different* models on questions with several choices. When two models were both wrong, they chose the same wrong answer in 60% of cases on one collection of 71 models, and in 42% on another of 349 [Kim et al. 2025, Section 3.2 Results], where chance would give 33% and 13% [Kim et al. 2025, Section 3.2 Results]. These means are taken over all pairs, and models of the same company or architecture agree more than others [Kim et al. 2025, Section 1 Introduction, ‘(2) What explains model correlation?’]. Nearly all pairs agreed more often than by chance, however, so that even a second model of another maker is a weaker safeguard than it seems.

Two results on votes seem to disagree. Wang et al. found gains on almost every test (§2), whereas Denisov-Blanch et al. found no rule of aggregation that was consistently better than a single attempt [Denisov-Blanch et al. 2026, Section 4.1 Aggregation Fails to Improve Truthfulness]. The two studies differ in several respects.

|               | Wang et al., 2022, Google Research (Wang et al. 2022)                                    | Denisov-Blanch et al., 2026 (Denisov-Blanch et al. 2026)                                                       |
|:--------------|:-----------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------|
| Questions     | mathematics, everyday knowledge, and symbolic tasks, with free or given answers          | everyday knowledge, facts, expert knowledge, and future events, always with two possible answers               |
| Attempts      | 40                                                                                       | 25 at each of two temperatures [Denisov-Blanch et al. 2026, Section 3 Experimental Setup, ‘Sampling protocol’] |
| Compared with | one answer made of the most probable tokens [Wang et al. 2022, Section 3.2 Main Results] | single attempts [Denisov-Blanch et al. 2026, Section 4.1 Aggregation Fails to Improve Truthfulness]            |
| Models        | four language models of up to 540B parameters, of Google and OpenAI                      | five open models trained to follow instructions                                                                |

Two studies of votes. Both measure the returned answer.

The number of possible answers does not explain the difference. Wang et al. also gained on StrategyQA, a test with yes-or-no questions, where a vote raised the accuracy of PaLM 540B from 75.3% to 81.6% [Wang et al. 2022, Table 3]. Denisov-Blanch et al. name errors that the attempts have in common [Denisov-Blanch et al. 2026, Section 1 Introduction] as the cause, and state that their results do not contradict the earlier successes [Denisov-Blanch et al. 2026, Section 1 Introduction]. Neither study tests which of the four differences matters, so that the reason remains open. The rule of §2 gives only a condition: between two answers, a vote helps with each question that a model answers correctly in more than half of its attempts, and harms with those that it answers correctly in less than half. Lecture 8.4 §3 reports how often unanimous answers were wrong in medical examinations.

**To remember.** Treat agreement as a measure of how sure the model is, and not as a proof. Check a sample of unanimous answers against known solutions.

### Wrong answers that are returned

The last effect is easily overlooked, because many reports count only right answers.

In the second case, a question that is never solved can have only two results: the system declines, or it returns a wrong answer. If the verdicts on different attempts are independent, each further attempt gives the verifier another opportunity to accept a wrong one. The table compares both cases under this assumption.

|  Attempts | Independent: contained | Right / wrong / none | Half solved in 80%, half never: contained | Right / wrong / none |
|----------:|-----------------------:|:---------------------|------------------------------------------:|:---------------------|
|         1 |                  40.0% | 36.0 / 12.0 / 52.0%  |                                     40.0% | 36.0 / 12.0 / 52.0%  |
|         2 |                  64.0% | 54.7 / 18.2 / 27.0%  |                                     48.0% | 44.6 / 20.5 / 34.9%  |
|         3 |                  78.4% | 64.5 / 21.5 / 14.1%  |                                     49.6% | 46.7 / 27.0 / 26.3%  |
|         4 |                  87.0% | 69.5 / 23.2 / 7.3%   |                                     49.9% | 47.2 / 32.1 / 20.6%  |
|         8 |                  98.3% | 74.6 / 24.9 / 0.5%   |                                     50.0% | 47.4 / 44.2 / 8.4%   |
| very many |                   100% | 75.0 / 25.0 / 0%     |                                     50.0% | 47.4 / 52.6 / 0%     |

Contained and returned answers with the verifier of the running example, if all verdicts are independent (our calculation).

With independent verdicts, the right answers of the second case have almost stopped growing after three attempts, while the wrong ones rise from 12% to 32% with four attempts and towards 53% with many. If a wrong answer does as much harm as a right one does good, one or two attempts are best, and with 16 the harm exceeds the benefit. With the five recorded attempts at the 200 questions, and again with independent verdicts, about 24 of the 36 that are never solved receive a wrong answer.

> **Calculation.** Right minus wrong answers in the second case: 1 attempt: 24.0, 2 attempts: 24.2, 3 attempts: 19.7, 4 attempts: 15.1 points; 16 attempts: 47.4 − 51.2 = −3.9 points

> **Calculation.** Wrong answers to the 36 questions that are never solved: 36 × (1 − 0.8⁵) = 24.2

The size of this rise depends on the assumption. Suppose that the verifier gives one verdict to all wrong attempts at a question, as it may when they contain the same error, and one to all right attempts. The wrong answers in the second case then stay near 12% for any number of attempts, and four attempts leave 45% of the questions declined instead of 21%. Real verifiers can lie between the two extremes.

> **Calculation.** The second case with one verdict for all wrong attempts at a question, and one for all right ones: Never solved: 20% receive a wrong answer, for any number of attempts; Solved in 80%, four attempts: 4.8% wrong; Together: (20 + 4.8) ÷ 2 = 12.4% wrong, 43.1% right, and 44.5% declined

Stroebl et al. measured the effect with programs and tests that miss some errors. The easy tasks need few attempts, and on the harder tasks that are left an accepted program is more often wrong [Stroebl et al. 2024, Section 4 How many samples are optimal?]. If a wrong program costs four times what a right one is worth, at most five attempts were best for all four models shown [Stroebl et al. 2024, Section 4 How many samples are optimal?]. The rise was steep for some models and gradual for others [Stroebl et al. 2024, Section 4 How many samples are optimal?], for which the authors found no reason. Such a small best number exists only because wrong answers were given a cost. If only right answers are counted, more attempts never do harm with this kind of verifier.

A system that may decline can limit the damage. Lecture 8.4 §4 describes how a threshold is set so that wrong answers stay below a promised share.

**To remember.** Report right, wrong, and declined answers side by side for every number of attempts. A report that counts only the right ones hides any harm on questions that the model cannot solve. How large it is depends on whether the verifier repeats its verdicts.

## 4. One longer answer

**In short.** Instead of answering several times, a model can think longer about one answer. Providers offer effort levels for this. A level is a request and not a fixed number of tokens, and the same name means something else in each model. More effort usually raises the score on average, with smaller gains at the highest levels. Whether a longer answer or more attempts are better depends on what is measured and what is held equal. When tokens are counted, the result also differs between studies and between models.

A longer answer avoids the choice between attempts, because only one exists. The question of §2 returns in another form: the model itself decides when to trust its result and stop.

### Effort levels

Reasoning models write intermediate steps before the visible answer, and Lecture 6.3 §1 explains the training with verifiable rewards on which most of them rest. An effort level influences how many such steps they write. In the technical reports that describe it, the levels are trained, and no counter cuts the text at a fixed length. During reinforcement learning, a long answer is made to cost some of the reward, and it costs more at a low level than at a high one. DeepSeek, for example, subtracts a penalty for the length of the reasoning that shrinks as the requested effort rises [DeepSeek-AI et al. 2026b, Appendix C Exponential Token Penalty in Reasoning Effort Control], and Moonshot AI replaced the reward of an attempt by −1 if it exceeded a budget of tokens [Team et al. 2026b, Section 4.1 Method, ‘Reasoning Effort RL’]. Lecture 6.3 explains how a reward steers a model in general.

A level is therefore a tendency that the model has learned. The model can still think briefly about a simple question at a high level and long about a difficult one at a low level. Three providers describe it in this sense in their guides: the setting guides how much the model thinks [OpenAI, reasoning models guide, Reasoning effort] at OpenAI, does not guarantee thinking for every request [Google Cloud, thinking guide, Control model thinking] at Google, and is a signal and no strict budget [Anthropic, effort guide, Effort levels] at Anthropic.

Two consequences matter in practice. First, the name of a level does not carry over. In a study of eight models, the names keep a meaning of their own for each model [Sun et al. 2026, Table 4]. A new version of a model can also shift the meaning of its own levels, as Anthropic states for one of its models [Anthropic, effort guide, Recommended effort levels]. Second, a hard limit is still needed, and it has its own risk. If the limit of output tokens is reached during the reasoning, the answer can be missing or cut. The guides of all three providers warn of this. The page of Anthropic read here does not say how such reasoning is charged. Those of Google and OpenAI state that the reasoning is charged even if the output is empty [Google Cloud, thinking guide, Token limits] or no visible answer was written [OpenAI, reasoning models guide, Allocating space for reasoning]. Under a tight limit, a low level can therefore be better than a high one. In a test by Carlon et al. with two open models of OpenAI, gpt-oss-20b and gpt-oss-120b, on 698 questions with choices, low effort led when reasoning was stopped after 512 tokens, mostly because it had finished earlier [Carlon et al. 2026, Abstract]. Where high effort was allowed to finish, it could reach the higher accuracy [Carlon et al. 2026, Abstract].

**To remember.** Treat an effort level as a request, and measure the tokens and the score that it produces on your own tasks. Repeat the measurement whenever the model changes.

Effort levels of three providers, December 2026

This table repeats what the providers state in their own guides, accessed in December 2026. Levels and defaults change with almost every new model.

| Provider                                | Names of the levels                                                                                                      | Default                                                                                                                                                                                  | What the guide says about limits and billing                                                                                                                                                                                                                                                                                                                                                                                |
|:----------------------------------------|:-------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Anthropic (Anthropic, effort guide)     | low, medium, high, xhigh, max [Anthropic, effort guide, Recommended effort levels], not all for every model              | medium [Anthropic, effort guide, Effort levels, ‘Default effort level’] for four listed models, high [Anthropic, effort guide, Effort levels, ‘Default effort level’] for the others     | the level affects all tokens of the response [Anthropic, effort guide, How effort works], including calls of tools. Thinking counts towards the limit of output tokens [Anthropic, effort guide, Recommended effort levels], which can be reached before the answer. This page does not say how thinking is charged. One older model also takes a budget of thinking tokens [Anthropic, effort guide, Effort with thinking] |
| Google (Google Cloud, thinking guide)   | minimal, low, medium, high, xhigh [Google Cloud, thinking guide, Python], not all for every model                        | depends on the model [Google Cloud, thinking guide, Python, ‘Supported thinking levels by model’]: high for 12 of the 25 models in the list, medium for 9, and minimal for 4 (our count) | thinking tokens are billed, also if the limit is reached and the output is cut or empty [Google Cloud, thinking guide, Token limits]. Older models have a soft limit in tokens [Google Cloud, thinking guide, Gemini 2.5 and earlier models] instead of levels                                                                                                                                                              |
| OpenAI (OpenAI, reasoning models guide) | none, minimal, low, medium, high, xhigh, max [OpenAI, reasoning models guide, Reasoning effort], not all for every model | depends on the model [OpenAI, reasoning models guide, Reasoning effort], medium for every model whose default the guide names                                                            | reasoning tokens are billed as output tokens [OpenAI, reasoning models guide, How reasoning works], also if the limit is reached before an answer                                                                                                                                                                                                                                                                           |

Settings for reasoning effort by the providers’ own statements, in alphabetical order.

For two of the providers, the texts that we hold also describe a mode that spends more than one line of reasoning, or more model work, on a request. OpenAI describes a “pro” mode that performs more model work and bills all of it [OpenAI, reasoning models guide, Reasoning mode], without stating how many attempts it makes. Google said of Deep Think in 2025 that it produces many ideas at the same time and can combine them [Google 2025, Deep Think, How Deep Think works: extending Gemini’s parallel “thinking time”]. How the final answer is chosen is not explained in either text.

**To remember.** Read the guide of the exact model version before setting a level, and record level, version, and date with every measurement.

### Where the gain ends

More effort raises the average score in most measurements, but unevenly. The table lists results of 2025 and 2026.

| What was compared                                                                                                                                | Result                                                                                                                                                                                                                                                                                                      | Measured by                                                                                              |
|:-------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------|
| DeepSeek-V4.1-Flash at effort 25 and 100, mean of eight tests of reasoning                                                                       | 67.1% against 76.3%, with about 2.5 times the output tokens [DeepSeek-AI et al. 2026b, Section 5.3 Evaluation, ‘5.3.2 Evaluation Results’]. Levels of 60 to 80 gave most of the gain at less than half of the highest budget [DeepSeek-AI et al. 2026b, Section 5.3 Evaluation, ‘5.3.2 Evaluation Results’] | DeepSeek, its own model, 2026 (DeepSeek-AI et al. 2026b)                                                 |
| An agent with GPT-5.5 on tasks in a terminal, from no reasoning to the level xhigh                                                               | 36.5% without reasoning and 60.1% at xhigh, of which the last step added 2.3 points [Chen et al. 2026f, Section 4.3 Ablation Studies and Empirical Analysis] for about 1.5 times the output tokens [Chen et al. 2026f, Section 4.3 Ablation Studies and Empirical Analysis]                                 | Chen et al., a preprint, 2026 (Chen et al. 2026f)                                                        |
| Seven models of seven makers on eight tests of work in finance, programming, law, and tax, two lower settings against the one of the leaderboard | in 22 of 56 pairs of model and test, a cheaper setting scored as high. Of the 112 comparisons with a lower setting, none was significantly better, and 33 were significantly worse [Vals AI 2026, reasoning effort, In 22 of 56 cases, a lower setting scored as high at lower cost]                        | Vals AI, an independent evaluator, 2026 (Vals AI 2026, reasoning effort)                                 |
| An agent with Claude Opus 4.8 on spreadsheets, two levels                                                                                        | 36.7% at low effort, and 32.1% at high effort for almost twice the cost [Parashar et al. 2026, Table 4]. The study does not report whether the difference is more than chance (see Lecture 8.6 §3)                                                                                                          | Parashar et al., a preprint, 2026 (Parashar et al. 2026)                                                 |
| Five tasks chosen to show losses from longer reasoning, nine models of Anthropic, OpenAI, and others                                             | the result became worse with longer reasoning for some pairs of task and model, most often for the Claude models (our count), and stayed level or improved for others. On the usual arithmetic tests it stayed high [Gema et al. 2025, Section 4 Inverse Scaling in Test-Time Compute]                      | Gema et al., 2025, a study that came partly from Anthropic and also tested its models (Gema et al. 2025) |

Measured effects of longer reasoning. The rows differ in models, tests, and the meaning of the levels. The factor of 1.5 for tokens and the number of 112 comparisons (7 models, 8 tests, 2 lower settings) are our calculations. [Calculation: Tokens of the two highest levels: 19,000 ÷ 13,000 = 1.5 times]

Four facts help to read such results. First, an equal score is not proof of equal quality. Vals AI notes that its test, with about half of the tasks and mostly one run for each setting, is too weak to detect a small difference reliably [Vals AI 2026, reasoning effort, Limitations]. The runs at the setting of the leaderboard were also mostly made in earlier months, so that changes by the providers may play a part [Vals AI 2026, reasoning effort, Limitations]. On its index over all tests, no model reached its score of the leaderboard at its lowest setting [Vals AI 2026, reasoning effort, In 22 of 56 cases, a lower setting scored as high at lower cost].

Second, a higher level does not solve everything that a lower one solves. Sun et al. studied eight models. When the level of GPT-5.6 Sol was raised from high to xhigh on 89 tasks in a terminal, eight solved tasks were lost and five were gained [Sun et al. 2026, 3.1. Aggregate performance hides instances lost at higher effort]. On these tasks, all eight models lost some between the lowest and the highest level tested [Sun et al. 2026, 3.1. Aggregate performance hides instances lost at higher effort]. In a second test with four runs for each of 113 software tasks, a task counted as solved if at least one run solved it. By this count, Claude Sonnet 5 lost twelve tasks and gained seven from high to xhigh, and GPT-5.6 Sol lost three and gained two [Sun et al. 2026, J.1. Instances gained and lost]. In the first test, each task ran once. From the second, the authors report that such losses occur at rates comparable to chance [Sun et al. 2026, 3.1. Aggregate performance hides instances lost at higher effort]. They are thus no evidence that more effort harms, but a user who receives one run is exposed to them.

Third, tasks that need no additional effort still pay for it. On the tasks in a terminal that every level solved, xhigh cost 2.5 times as much as low for GPT-5.6 Sol and 3 times for Claude Sonnet 5 [Sun et al. 2026, 3.2. Higher effort overspends on tasks that lower effort already solves].

Fourth, more effort can turn a declined answer into a wrong one. The company Reflection reports for its own model Beam that 41% of the test questions that it declined at low effort received a wrong answer at high effort, and 12% after a training step against this [Team et al. 2026c, Section 4.2 Alignment Teacher: Aligning a Model to Human Values, ‘Accuracy-abstention fro…]. As with more attempts, right, wrong, and declined answers have to be counted separately.

Longer reasoning can also lead a model astray. Gema et al. chose tasks to show this. Their study came partly from Anthropic and tested three models each of Anthropic and OpenAI, and three open models. The Claude models were increasingly distracted by irrelevant details, whereas the o-series models of OpenAI resisted these but held on to a familiar framing of the problem [Gema et al. 2025, Abstract]. The answers became longer in two ways. In the first, the request set the length, in tokens for the Claude models, and by the levels low to high for those of OpenAI [Gema et al. 2025, Section 3 Experimental Setup: Scaling Test-Time Compute], whose reasoning could not be switched off, so the ranges are not the same. In the second, the models chose the length themselves, and the authors ranked five answers to each question by their length [Gema et al. 2025, Section 3 Experimental Setup: Scaling Test-Time Compute]. The table counts for how many of the three models of each group the result became clearly worse or better with the length (our count) (Gema et al. 2025).

| Task                                                                               | Length              | Anthropic       | OpenAI          | Open models       |
|:-----------------------------------------------------------------------------------|:--------------------|:----------------|:----------------|:------------------|
| Counting, with mathematical details that do not matter [Gema et al. 2025, Table 1] | set by the request  | 3 worse         | 1 better        | 2 better          |
| Counting, with program code that does not matter [Gema et al. 2025, Table 1]       | set by the request  | 3 worse         | 3 better        | no clear change   |
| Predicting a grade, without examples [Gema et al. 2025, Table 1]                   | set by the request  | 2 worse         | 1 worse         | 1 worse, 1 better |
| Predicting a grade, with examples [Gema et al. 2025, Table 1]                      | set by the request  | no clear change | 1 worse         | no clear change   |
| Logic puzzles [Gema et al. 2025, Table 1]                                          | set by the request  | 3 better        | 1 better        | no clear change   |
| Counting, with mathematical details that do not matter [Gema et al. 2025, Table 1] | chosen by the model | 3 worse         | 1 worse         | 3 worse           |
| Counting, with program code that does not matter [Gema et al. 2025, Table 1]       | chosen by the model | 2 worse         | no clear change | no clear change   |
| Predicting a grade, without examples [Gema et al. 2025, Table 1]                   | chosen by the model | 1 worse         | 1 worse         | no clear change   |
| Predicting a grade, with examples [Gema et al. 2025, Table 1]                      | chosen by the model | no clear change | 1 worse         | no clear change   |
| Logic puzzles [Gema et al. 2025, Table 1]                                          | chosen by the model | 3 worse         | 3 worse         | 3 worse           |

Number of models, of three in each group, whose result changed clearly when the answer became longer. The remaining models showed no clear change. All results of the study’s main table are included.

The results at lengths that the model chose are associations: an attempt that goes wrong may become long for this reason (our remark). The tasks were chosen to show such faults, so that they do not rank the models in general.

One result of the same study lies outside accuracy. In one test with questions about being switched off, the share of answers of Claude Sonnet 4 that expressed no wish to continue fell from 60% to 47% with longer reasoning, whereas it rose weakly from 72% to 76% for o3 [Gema et al. 2025, Section 5 Implications for AI Alignment]. The first range begins with reasoning switched off, which was not possible for o3. Claude Opus 4 changed in the same direction as Claude Sonnet 4 [Gema et al. 2025, Table 4]. The authors chose this test for its clear trends. They add two limits: over all their tests of this kind, the trends were mostly weak or noisy [Gema et al. 2025, Section 5 Implications for AI Alignment], and Claude Sonnet 4 often doubts that its stated preference is real [Gema et al. 2025, Section 5 Implications for AI Alignment].

**To remember.** Look for the lowest level that is as good as the highest on your own tasks, with enough tasks and several runs to see a difference of a few points. The mean over other tests does not answer this.

### Longer or more?

Should the same budget go into one longer answer or into more attempts? The published answers seem to contradict each other. The table sorts five of them by what they measured and what they held equal.

| Study and models                                                                                                                  | Measured                                                                       | Held equal              | In favour of                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
|:----------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------|:------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Zeng et al., 2025: QwQ and distilled DeepSeek-R1, mathematics and science questions (Zeng et al. 2025 (o1-like models))           | contained, and a vote against the last revision                                | written tokens          | more attempts, against answers that were asked to continue [Zeng et al. 2025 (o1-like models), Section 4.2 Explaining Invalid Scaling: The Key Factor is the Failure of Self-Revision, ‘…], for contained answers. For returned ones, the text reports no such lead: a vote needs at least three attempts, and continuing helped one of the two models up to 10,000 tokens [Zeng et al. 2025 (o1-like models), Section 5 Sequential Scaling vs. Parallel Scaling] |
| Ghosal et al., 2025: three distilled DeepSeek-R1 models of 1.5B to 8B, mathematics (Ghosal et al. 2025)                           | returned, by a vote                                                            | written tokens          | more attempts, against answers that were forced to continue [Ghosal et al. 2025, Figure 2]                                                                                                                                                                                                                                                                                                                                                                        |
| Wang et al., 2025: s1.1-32B, mathematics (Wang et al. 2025 (latency-aware scaling))                                               | returned, by a vote                                                            | accuracy                | longer by tokens, more attempts by time                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Ma et al., 2025: distilled DeepSeek-R1 of 32B, with and without its reasoning, mathematics, proofs, and programs (Ma et al. 2025) | one attempt, contained, and returned                                           | written tokens, or time | several short attempts without reasoning, for small budgets [Ma et al. 2025, Section 3.3 Results, ‘Summary’] and short waits [Ma et al. 2025, Section 4.2 Results, ‘Perfect Verifiers’]                                                                                                                                                                                                                                                                           |
| Fernandez et al., 2026: Qwen3, mathematics, programs, and science questions (Fernandez et al. 2026)                               | contained, from a fitted model [Fernandez et al. 2026, Section 1 Introduction] | the target score        | longer by energy, more attempts by time                                                                                                                                                                                                                                                                                                                                                                                                                           |

Five comparisons of a longer answer with more attempts.

Within one study, the answer changes with the quantity that is held equal. For the model s1.1-32B, Wang et al. needed 2^11.3 tokens in one long answer and 2^14.4 in several attempts for the same accuracy of 83.3% [Wang et al. 2025 (latency-aware scaling), Section 3.1 Latency-Aware Test-time Scaling], a factor of about nine. But the long answer took 1.6 times as long [Wang et al. 2025 (latency-aware scaling), Section 3.1 Latency-Aware Test-time Scaling], because attempts run side by side. By tokens, one long answer was also ahead for most of the other models, with Llama 3.1 8B as the exception [Wang et al. 2025 (latency-aware scaling), Section 4.2 Sequential and Parallel Scaling under Latency-Aware TTS, ‘Parallel scaling im…]. For these models, a bill favours the long answer, and a waiting user the attempts side by side.

> **Calculation.** Tokens for the same accuracy: 2^14.4 ÷ 2^11.3 = 2^3.1 = 8.6 times

When tokens are counted, the studies disagree even on returned answers to mathematical problems. Ghosal et al. spent up to 16,000 tokens either on several attempts with a vote, which is their own method, or on one answer that was forced to continue. The vote reached up to 22% higher accuracy [Ghosal et al. 2025, Section 1 Test-time Scaling Capability in LLMs for Reasoning], and the forced answers first became better and then worse [Ghosal et al. 2025, Section 6 Conclusions and Limitations]. For most of the models of Wang et al., in contrast, one long answer needed fewer tokens, although they, too, forced the models to write more [Wang et al. 2025 (latency-aware scaling), Section 4.1 Experimental Setup, ‘Models’]. The two studies differ in the lengths tested and in the models, which had 3B to 32B parameters [Wang et al. 2025 (latency-aware scaling), Section 1 Introduction] in the second. Neither explains the disagreement.

Zeng et al. also made models continue after they had finished. They observed that right answers were on average shorter than wrong ones to the same question [Zeng et al. 2025 (o1-like models), Section 4.1 Invalid Scaling of CoT Length: Longer CoTs Do not Improve Performance]. This is an association. Even on the same question, an attempt in which the model takes a wrong turn may become both long and wrong (our explanation), so that shortening an answer need not make it right. In the comparisons of all three studies, the answer was made longer by an intervention and not by a trained effort level, so that they say little about such levels.

The task matters as well. In the study by Fernandez et al., programming tasks gained mainly from more attempts and little from longer ones [Fernandez et al. 2026, Section 3.3 Variation Across Tasks, ‘Effectiveness of Reasoning’], and science questions the reverse. For programs, however, the study counts contained answers, and for the science questions, which have a few choices, a vote. A program that passes among many attempts still has to be found.

A comparison that settles the question for a given task would have to count returned answers, charge the choice between attempts, and use trained effort levels. A study by Sharma comes close. Five models, two of Anthropic, two of OpenAI, and one of Google, reviewed 75 changes to programs with known errors, once at high effort and twice at low effort, with at most two comments for each pass. The two low passes together found more of the known errors than the single high pass, for every model [Sharma 2026, Section 4.1 Pre-specified test on 75 new PRs], as counted by an AI judge. By the mean share of errors found in each change, however, the high pass of GPT-6.2 Sol was ahead of its two low ones, with 17% against 16% [Sharma 2026, Table 3]. The cost of each error found was lower than at high effort for two models and higher for three [Sharma 2026, Section 4.1 Pre-specified test on 75 new PRs]. It was lowest with a single low pass for all five [Sharma 2026, Table 3]. High effort found a significantly larger share than one low pass for GPT-6.2 Sol alone [Sharma 2026, Section 4.1 Pre-specified test on 75 new PRs]. For Google’s Gemini 4 Hydrogen, a gain of five points or more was ruled out [Sharma 2026, Section 4.1 Pre-specified test on 75 new PRs], and for the other three models the test could not decide [Sharma 2026, Section 4.1 Pre-specified test on 75 new PRs]. Compared with the mean of both low passes, such a gain was also ruled out for Claude Sonnet 5.5 [Sharma 2026, Section 4.1 Pre-specified test on 75 new PRs]. Whether the gain of Sol is large enough to matter remained open [Sharma 2026, Section 4.1 Pre-specified test on 75 new PRs]. The two low passes were allowed four comments and the high pass only two, which favours them. No choice was needed either, because all comments were kept. Lecture 8.6 §1 shows how such a comparison would be calculated for one’s own tasks.

**To remember.** Before comparing two studies, write down what each measured and what each held equal. A result at equal tokens does not answer a question about waiting time.

Repairing an answer

There is a third way between a longer answer and a new attempt: the model receives its earlier answer together with feedback and revises it. Whether this is better than a new attempt depends on the feedback.

Banayeeanzade et al. compared both with ten calls of gpt-oss-120b on 40 programming problems [Banayeeanzade et al. 2026, Section 4 Empirical Analysis]. On easy and medium problems, several kinds of feedback were better than new attempts, and on the ten hard ones new attempts were best [Banayeeanzade et al. 2026, Section 4.2 Parallel sampling outperforms any iterative refinement on hard problems]. The best attempt was chosen with the same tests that gave the score [Banayeeanzade et al. 2026, Section 3.3 Parallel Sampling with Best-of- N N]. The revised answers, in contrast, were scored in their last round [Banayeeanzade et al. 2026, Section 4 Empirical Analysis]. For new attempts, the comparison therefore shows what was contained and not what a user would have received, which favours them.

Xu et al. gave Claude Sonnet 4.6 600,000 tokens for each of 40 optimisation problems, in which every program receives a graded score on public cases. Two forms of revision, one of them the authors’ own method, scored 116 and 133 points more than independent attempts [Xu et al. 2026 (program search), Section 5.1 Searches at One Token Budget] under the rules of the benchmark. On two other collections, the lead of their method over independent attempts was not statistically separated [Xu et al. 2026 (program search), Section 5.2 Other Benchmarks and Models], whereas it was separated when all three collections were pooled [Xu et al. 2026 (program search), Section 5.2 Other Benchmarks and Models]. A graded score tells the model whether a change was an improvement, which a verdict of “wrong” does not.

**To remember.** Revise an answer if the feedback says what is wrong or how much is missing. If it says only “wrong”, a new attempt is at least not tied to the first error.

## 5. Waiting time and cost

**In short.** Four attempts side by side take almost the same time as one, because a server computes them together. The same attempts one after another take longer but can stop at the first accepted answer, which saves money. In the example, checking an answer costs more than writing it. A comparison that leaves out the check makes several attempts look cheaper than they are.

The rules of §2 say which answer is returned. This section adds what the user waits for and what the operator pays.

### Side by side or one after another

Take the 70B model of Lecture 7.1 on four GPUs, with a prompt of 3,840 tokens and answers of 512 tokens. All times are lower bounds, for a server without other requests. One answer takes 5.5 s. Four answers side by side take 5.7 s, because every step reads the weights once for all of them, and the four caches add little. If the same model then checks all four answers side by side, with 512 tokens for each verdict, the user waits 11.9 s.

> **Calculation.** Four attempts side by side: Prompt 0.136 s, then 511 steps of 10.45 + 4 × 0.10 = 10.85 ms: 5.68 s; Four checks together: four prompts 0.62 s, then 511 steps of 10.90 ms: 6.19 s; Together 11.9 s

One after another, each attempt with its check takes 11.1 s. The system stops at the first accepted answer. That is after 1.9 attempts, or 21 s, on average, and after 44 s at most. A single answer of 2,048 tokens, as many as the four attempts contain together, takes 22 s, and 27 s with a check. Figure 2 shows the three cases on one time axis.

> **Calculation.** One attempt after another: Attempt 5.53 s + check 5.55 s = 11.08 s; On average 1.93 × 11.08 = 21.4 s; At most 4 × 11.08 = 44.3 s

> **Calculation.** One answer of 2,048 tokens: Prompt 0.136 s, then 2,047 steps of 10.57 ms: 21.8 s; Its check, with a prompt of 5,888 tokens: 5.6 s; Together 27.4 s

**Figure 2.** The same four answers, with 2,048 tokens in all and as many again for their checks, can mean a wait of 12 s or of 44 s. Checks are drawn hatched. *Simplified:* times are lower bounds for the 70B model of Lecture 7.1 without other requests, all attempts are equally long, and each check writes 512 tokens. The second row shows the longest case, and the mark its average.

The advantage of attempts side by side is smaller in practice for two reasons. Attempts differ in length, and the user waits for the longest one [Wang et al. 2025 (serving parallel branches), Section 1 Introduction]. Wang et al. therefore start more attempts than they need and stop the rest as soon as enough are complete [Wang et al. 2025 (serving parallel branches), Section 3 Motivation and Analysis]. Also, a busy server has no free places. Each additional attempt then displaces the request of another user or waits in the queue [Wang et al. 2025 (serving parallel branches), Section 1 Introduction].

Attempts at the same question share the prompt. The server can store the prompt’s cache once for all of them (see Lecture 7.1 §6 for requests with a common beginning). The time to read it does not disappear. In NVIDIA’s TensorRT-LLM, by its own documentation, the attempts share the stored cache, but each normally reads it again in every step [NVIDIA, shared-prefix attention, Shared-Prefix Attention for n-Sample Requests (Prototype)], and a prototype reads it once for the group. The calculation above lets each attempt read it.

If the check is a program and not a model, only the time of the program is added. The tests of a small function take less than a second, and those of a large software project can take longer than the attempt.

**To remember.** Run attempts side by side when a user waits, and one after another when cost counts more than time. Plan the wait with the longest attempt and the check, and not with the average attempt.

### The cost of a returned right answer

Lecture 8.6 §1 divides the cost of all attempts by the number of solved tasks, and assumes a check that is free and reliable. Here the check costs money and errs.

At the prices of Model A in Lecture 8.6 (\$0.50 for a million input tokens and \$2.50 for a million output tokens), an attempt costs \$0.0032. A judge at the same price reads the prompt and the answer and writes 512 tokens. It costs \$0.0035, more than the attempt.

> **Calculation.** Price of an attempt and of a check: Attempt: 3,840 × \$0.50 + 512 × \$2.50, for a million tokens = \$0.0032; Check: 4,352 × \$0.50 + 512 × \$2.50 = \$0.0035

| Rule                                                         | Cost of a question | Right answers returned | Cost for each right answer |                          Time |
|:-------------------------------------------------------------|-------------------:|-----------------------:|---------------------------:|------------------------------:|
| One attempt, no check                                        |           \$0.0032 |                    40% |                   \$0.0080 |                         5.5 s |
| Four side by side, all checked                               |           \$0.0266 |                    70% |                   \$0.0383 |                        11.9 s |
| One after another, until the first is accepted, at most four |           \$0.0129 |                    70% |                   \$0.0185 | 21 s on average, 44 s at most |
| One answer of 2,048 tokens, no check                         |           \$0.0070 |     has to be measured |              depends on it |                          22 s |

Cost and time of four rules for the running example, with independent attempts and verdicts (our calculation).

Stopping at the first accepted answer halves the cost of the four attempts and returns a right answer equally often. With a free check, it would cost less than half of that, \$0.0062.

> **Calculation.** Four attempts, all checked: 4 × (0.0032 + 0.0035) = \$0.0266; For each right answer: \$0.0266 ÷ 0.695 = \$0.0383; With the prompt of the attempts charged once: \$0.0209, and \$0.0300 for each right answer

> **Calculation.** Until the first accepted answer: 1.93 × (0.0032 + 0.0035) = \$0.0129; For each right answer: \$0.0129 ÷ 0.695 = \$0.0185

> **Calculation.** The same with a free check: 1.93 × 0.0032 = \$0.0062; For each right answer: \$0.0089

The table charges the prompt for every attempt. In the texts held for this course, we found no official page of a provider that says whether several answers to one prompt are charged this way. If the prompt were charged once, the four attempts with their checks would cost \$0.0209.

By the cost for each right answer alone, the single attempt is the cheapest rule, although it fails most often. This measure ignores what a missing answer costs. Lecture 8.6 §1 therefore adds the cost of a failure.

Suppose that every question without a right answer costs \$0.50, for example because a person has to work on it. A declined question is charged like a wrong one here. One attempt then costs \$0.30 for each question, and the first accepted of four costs \$0.17. The long answer costs \$0.0070 plus its failures. It is the better choice as soon as it is right in more than 68% of cases. No formula gives the accuracy of the long answer. It has to be measured.

> **Calculation.** One answer of 2,048 tokens: 3,840 × \$0.50 + 2,048 × \$2.50, for a million tokens = \$0.0070

> **Calculation.** Cost of a question, with \$0.50 for each one without a right answer: One attempt: 0.0032 + 0.6 × 0.50 = \$0.303; First accepted of four: \$0.0129 + (1 − 0.695) × 0.50 = \$0.165; Long answer, right with probability q: \$0.0070 + (1 − q) × 0.50; Equal for q = 68.4%

With a check that is charged, a vote can be the better use of a small budget. Singhi et al. compared a vote with a verifying model at equal numbers of operations. With Llama 3.1 8B on mathematical problems, the verifier needed eight times the compute to draw level with the vote [Singhi et al. 2025, Section 5.1 Fixed Budget Comparison between Self-Consistency and GenRM]. In their other settings the factor lay between 4 [Singhi et al. 2025, Section 5.1 Fixed Budget Comparison between Self-Consistency and GenRM] and 64 [Singhi et al. 2025, Section 5.1 Fixed Budget Comparison between Self-Consistency and GenRM]. With still larger budgets the verifier was ahead, for example by 3.8% over the best result of the vote, with 128 times its compute [Singhi et al. 2025, Section 5.1 Fixed Budget Comparison between Self-Consistency and GenRM]. With the two models of 7B and 8B trained as verifiers, a verdict was counted as twice as long as an answer, and each attempt was checked up to 32 times [Singhi et al. 2025, Section 4 Experimental Setup]. A cheaper check, or answers that cannot be put to a vote, would change the result.

**To remember.** Charge the check, and compare rules by the cost of a question including its failures. The cheapest right answer is of little use if most questions remain without one.

Energy

Energy is power times time. Fernandez et al. measured both for the Qwen3 models on NVIDIA GPUs of two generations. A long answer used the GPU only in part, so that the power was low. Several attempts side by side raised the power and shortened the time. The configuration with the least energy therefore had longer answers, and the fastest one had more attempts [Fernandez et al. 2026, Section 3.1 Iso-Accuracy Scaling]. The fastest configurations used 9.3% more energy than the most economical ones on average [Fernandez et al. 2026, Section 3.2 Variations Across Model Architectures, ‘Optimal Model Selection’]. The largest difference, on a mathematics competition and with a free choice among the models, was a saving of 60% [Fernandez et al. 2026, Section 3.2 Variations Across Model Architectures, ‘Optimal Model Selection’]. These values combine measured time and power with a fitted model of the accuracy, and count contained answers. For answers returned by a vote, the saving was 4.8% on average and 33% at most [Fernandez et al. 2026, Section 3.3 Variation Across Tasks, ‘Energy-Optimal Test-Time Scaling is Task Dependent’].

When a large model already draws the full power of the GPU, energy follows time, and both goals lead to similar choices [Fernandez et al. 2026, Section 3.2 Variations Across Model Architectures, ‘Model Size’]. By the same argument, the difference should be small on a server that is busy with the requests of many users. The study did not measure this case.

**To remember.** A study of energy with one request on an idle GPU does not describe a busy server. Ask how many requests were computed at the same time.

## 6. Dividing the budget

**In short.** A rule for the budget says when to stop, where to begin, and what happens if no answer is accepted. Stopping at the first accepted answer, or when a vote is decided, saves attempts without lowering the result much. Starting with low effort pays only if a reliable check follows. Which rule is best depends on four measurements on one’s own questions.

The best division of a budget differs from question to question, and it is not known when the question arrives. A system can fix the budget in advance, or decide after each attempt whether to continue.

### When to stop

With a verifier that accepts or rejects, the system stops at the first accepted answer, for the reason given in §2. In a simulation with the measured success rates of public attempts at programming problems, this rule reached the success of a fixed plan with 5% to 25% less compute [Iyengar 2026, Section 6.2 Why regret is small, other costs, and online re-planning, ‘Online re-planning’].

With a vote, the system can stop when the remaining attempts are unlikely to change the result. If six attempts out of a planned ten agree, the vote is decided. Aggarwal et al. stop earlier, as soon as a different result has become improbable. Compared with a fixed vote of 40, they needed between 2.4 and 3.8 times fewer attempts, depending on the kind of task, with almost the same accuracy [Aggarwal et al. 2023, Section 4.1 Results, ‘Results Across Task Categories’]. The saving is measured against 40 attempts and would be smaller against five.

Both rules need an upper limit. Without one, the questions of §3 that are never solved consume most of the budget, and a verifier whose verdicts vary from attempt to attempt finally accepts a wrong answer to each of them. The system must also know what to do at the limit: decline, pass the question to a person, or return an unchecked answer.

The same holds if the *verifier* fails to answer. Yang et al. let five models judge their own three attempts at programming problems. When the judge gave no usable verdict, the system returned nothing, and the result was 8.6 points below a single attempt. Returning the first available answer in these cases turned this into a gain of 3.6 points [Yang et al. 2026, Section 3.3 RQ2: Converting candidate coverage into task success, ‘Selection and fallback…].

**To remember.** Stop at the first accepted answer or when the vote is decided, and always set a limit. Decide in advance what is returned at the limit and what happens if the check itself gives no verdict.

### Low effort first

The rules of stopping can be combined with the levels of §4: the system tries a low effort first and repeats the question with a high effort if the answer fails a check. Easy questions then cost little.

Sun et al. calculated this for eight models from finished runs, with the test of the benchmark as the check. Compared with always using the highest level tested, the median saving was 25% on competition mathematics, 42% on science questions, and 16% on software tasks [Sun et al. 2026, 3.4. Effort should be allocated per task, ‘Naïve laddering: outcome feedback as a stopgap’], with equal or better success. On tasks in a terminal, four of the eight models became more expensive [Sun et al. 2026, 3.4. Effort should be allocated per task, ‘Naïve laddering: outcome feedback as a stopgap’]. The authors name the condition: the method needs a reliable check from outside, which many applications do not have [Sun et al. 2026, 3.4. Effort should be allocated per task, ‘Naïve laddering: outcome feedback as a stopgap’].

The comparison also shows a second attempt at work. In a further test on 113 software tasks (DeepSWE), two attempts at the level xhigh, the second only after a failure, solved more than low and then xhigh, and cost more [Sun et al. 2026, Table 6]: 79.9% against 76.8% for GPT-5.6 Sol, at \$6.04 against \$3.80 for each task, and 64.2% against 59.0% for Claude Sonnet 5 [Sun et al. 2026, Table 6], at \$17.61 against \$10.99. Beginning cheaply saves money and does not by itself raise quality.

Letting the model choose its own level from the text of the question had no consistent advantage [Sun et al. 2026, 3.4. Effort should be allocated per task, ‘Self-routing: selecting effort before executio…] in the same study. Passing questions from a small model to a large one follows the same logic, and Lecture 8.6 §4 treats it.

**To remember.** Begin with low effort only where a reliable check follows. Without one, the wrong answers of the first attempt reach the user.

### Attempts of an agent

For an agent, one attempt is a whole task with many actions. The probabilities of §1 to §3 stay the same, but an attempt cannot always be repeated. Actions change files, databases, or accounts, so that a failed attempt cannot simply be thrown away [Yang et al. 2026, Section 1 Introduction]. Several attempts need separate copies of the environment, and only the chosen one may take effect. Where no copy is possible, as with an e-mail that has been sent, there is only one attempt.

With copies, the choice can bring much. NVIDIA let several copies of its agent model Nemotron 3.5 work on the same task and had the same model compare the results in pairs. With five attempts for each task, the share solved rose from 62.7% to 71.9% on Terminal-Bench 2.1 and from 24.6% to 34.5% on DeepSWE. With three attempts on three software benchmarks, it rose by 1.1 to 2.4 points, and on a test of web research (BrowseComp) by 8.3 points [NVIDIA et al. 2026c, Section 3.11 Test-Time Scaling through Parallel Agents and Self-Verification]. This is the company’s result for its own model, and the passage gives no cost. Attempts of an agent are long, so that both the cost and the wait for the slowest attempt weigh more than for a short answer.

**To remember.** Give every attempt of an agent its own copy of the environment, and let only the chosen one take effect. If an action cannot be undone, spend the budget on checking the plan before it.

### Choosing a rule

No single rule is best everywhere. In one analysis with several tasks, models, and verifiers, every fixed rule fell behind by 2.5 points or more somewhere [Iyengar 2026, Abstract] against the best division known afterwards. The author proposes a method that plans the budget from a small pilot with known answers, and the comparison is his own. The idea of a pilot holds without the method. Four quantities have to be measured:

- how often one attempt is right, at each level of effort that is considered
- how many right and how many wrong answers the check accepts
- how often the attempts at one question fail together, and how often the check repeats its error on them, from several attempts at each question
- what an attempt, a check, a wrong answer, and a missing answer cost

| What the measurement shows                                                                                                    | Reasonable first choice                                  | Reason                                                                                            |
|:------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------|:--------------------------------------------------------------------------------------------------|
| One attempt is right almost always, or almost never                                                                           | one attempt, and declining or another model for the rest | more attempts help only with questions that are solved sometimes (§3)                             |
| Many questions are solved sometimes, and a cheap and reliable check exists                                                    | attempts until the first is accepted, with a limit       | the ceiling is high, and stopping early saves cost (§2, §5)                                       |
| Many questions are solved sometimes, no check exists, answers can be compared, and the right one is usually the most frequent | a vote that stops when it is decided                     | it needs no verifier (§2, §6)                                                                     |
| The check accepts many wrong answers                                                                                          | a better verifier before more attempts                   | the share of right answers among the accepted ones limits what further attempts bring (§2)        |
| Wrong answers cost much more than missing ones                                                                                | few attempts, and a strict check                         | wrong answers can grow with the number of attempts, unless the verifier repeats its verdicts (§3) |
| Neither a check nor comparable answers exist                                                                                  | one longer answer at the lowest sufficient level         | there is nothing to choose with (§4)                                                              |
| A user waits                                                                                                                  | attempts side by side, or a low level                    | the wait is that of the longest attempt plus the check (§5)                                       |

Rules for a first choice. Each is a starting point for a measurement and does not replace it.

**To remember.** Measure a few hundred questions with several attempts each before choosing a rule. The same recorded attempts can then be used to calculate every rule of this lecture.

## 7. Summary

**In short.** Compute at inference can buy more attempts, a longer answer, or a better choice. More attempts make it more likely that a right answer exists. The choice decides whether it is returned, and its errors limit the result. Attempts at one question fail together, so that real gains are smaller than the simple formula promises. Wrong answers can increase if the verifier judges each attempt anew. The right division of a budget follows from measurements on one’s own questions.

- **Three quantities.** Right in one attempt, contained in several, and returned are different numbers. In the example they are 40%, 87%, and at best 75% with the given verifier if its verdicts are independent (§1, §2).
- **A vote.** It needs answers that can be compared, and a right answer that is more frequent than any single wrong one. It amplifies a frequent wrong answer as well (§2).
- **A verifier.** For one question, or for equally hard ones, the share of right answers among the accepted ones is the ceiling if verdicts are independent. Over questions of unequal difficulty, the returned right answers can stay far below this share (§3). The first accepted answer is as good as any later one. With a learned score, more candidates can lower the result (§2).
- **Attempts that fail together.** Gains come from questions that are solved sometimes. On questions that are never solved, a verifier that errs, and whose verdicts are independent, returns more wrong answers with every attempt. Agreement is no proof (§3).
- **Effort levels.** A level is a request that a model has learned to follow. Its name does not carry over to another model, and the highest level often adds little (§4).
- **Longer or more.** Attempts side by side do better when time counts. When tokens are counted, the studies disagree: for returned answers to mathematical problems, one study favours several attempts and another, for most of its models, one long answer. Neither study explains why. Test both on your own model (§4).
- **Time and cost.** Side by side, four attempts take hardly longer than one. One after another, they can stop early. The check must be charged (§5).
- **Dividing the budget.** Stop at the first accepted answer or a decided vote, set a limit, and begin with low effort only if a reliable check follows (§6).

| Observation                                              | First suspect                                                                                | First check                                                                                                     |
|:---------------------------------------------------------|:---------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------|
| More attempts no longer raise the returned right answers | the ceiling of the verifier, or questions that are never solved                              | the share of right answers among the accepted ones, and the number of right attempts for each question (§2, §3) |
| Right answers stay the same and wrong ones rise          | attempts at questions that are never solved, with verdicts that vary from attempt to attempt | right, wrong, and declined answers for each number of attempts (§3)                                             |
| A vote is worse than a single attempt                    | a wrong answer that is more frequent than the right one                                      | the most frequent wrong answer on known questions (§2)                                                          |
| The verifier became worse after a change of the model    | a stronger or different model whose errors are harder to detect                              | both error rates, measured again (§2)                                                                           |
| A request ends without an answer and is charged          | the limit of tokens was reached during the reasoning                                         | the limit and the effort level (§4)                                                                             |
| Two studies recommend opposite things                    | different measures, budgets, models, or lengths of the answers                               | what each measured and held equal, and on which models (§4)                                                     |

**To remember.** More compute helps only as far as the right answer can be recognised. Improve the check or the model first if the ceiling is low, and add attempts if it is high.

## 8. Open questions

**In short.** Most studies use mathematics and short programs, where an answer can be checked. For open answers, for agents, and for trained effort levels against several attempts, little has been measured with the returned answer as the result.

- **A fair comparison of all three ways.** A search of the texts held for this course for repeated attempts, votes, and effort found no study that compares more attempts, a longer answer at a trained effort level, and a better verifier at equal cost and equal time, with the returned answer counted and the check charged (§4).
- **Open answers.** A summary or a plan can neither be put to a vote nor tested by a program. How well model judges choose among such answers, and whether their errors repeat from one attempt to the next, is much less studied than for mathematics.
- **Agents.** The gains reported for a choice among whole attempts of an agent come mostly from benchmarks with resettable environments. How much remains where actions have lasting effects is not known (§6).
- **Choosing the effort in advance.** Models chose their own level without a consistent advantage in one study (Sun et al. 2026). Whether a small pilot or a separate predictor does better on real traffic is open (§6).
- **Methods of the providers.** How modes with several lines of reasoning choose the final answer is not published in the guides read here, so that their results cannot be compared with the rules of this lecture (§4).

## 9. Check yourself

**Explain**

1.  A paper reports that a model solves 90% of a set of problems with 100 attempts. Why can a user of this model still receive a right answer for only half of them?
2.  Five attempts at a question give the same answer. Why is this no proof that the answer is right? Name one kind of question for which such an error is especially likely.
3.  A team moves from one model to another and keeps the effort level “medium”. Why can both the cost and the quality change?

**Estimate**

4.  Each attempt is right with a probability of 50%. A verifier accepts 80% of the right answers and 10% of the wrong ones. The system returns the first accepted of at most three attempts. Attempts and verdicts are independent. What is the ceiling, and how often does the user receive a right, a wrong, and no answer?
5.  Three independent attempts are right with a probability of 60% each. How often does a vote return the right answer if all wrong answers are the same? How often if they all differ, with ties broken at random?
6.  In exercise 4, an attempt costs \$0.004 and a check \$0.001. How much does each returned right answer cost if all three attempts are made and checked, and how much if the system stops at the first accepted one? Use 1.85 attempts on average for the second case.
7.  An answer takes 8 s and its check 2 s. Three attempts can run side by side without loss of speed, and so can their checks. How long does the user of exercise 4 wait if they run side by side, and how long on average and at most if they run one after another?

**Diagnose**

8.  A service raises the number of attempts for each question from 4 to 16. The share of right answers stays at 47%, and users complain about more wrong answers than before. What has probably happened, and which measurement would confirm it?
9.  A team replaces its model by a stronger one and keeps its verifier. One attempt is right more often than before, but the share of right answers among the accepted ones has fallen. How is this possible?
10. One study finds that long answers need fewer tokens than several attempts for the same accuracy. Another finds that several attempts are better. Which questions would you ask before concluding that one of them is wrong?

**Decide**

11. A question without a right answer costs \$0.20, whether it was answered wrongly or declined. The rule of exercise 4 costs \$0.0093 for a question, prices as in exercise 6. A better verifier accepts only 5% of the wrong answers and still 80% of the right ones, but costs \$0.003. With it, the rule returns 76.2% right, 4.8% wrong, and 19.0% no answers, at \$0.0133. A long answer without a check costs \$0.008. Which rule do you choose, and which measurement is missing? How does the decision change if a wrong answer costs \$1 and a missing one still \$0.20?
12. A chat service answers users who wait, and a second service works through a collection of documents overnight. Both use the rule “first accepted of four”. Which of them should run its attempts side by side, and why?
13. A team wants to try every request with low effort first and to repeat it with high effort if necessary. Its requests are summaries of reports. What would you ask before agreeing?

**For readers of the Research parts**

14. An answer consists of two independent halves, each right with a probability of 63%. Why does checking the halves return more right answers than checking whole answers with the same number of tries? Under which condition does the advantage disappear?

Answers

1.  The 90% are problems for which a right answer is *contained* among the attempts. The user receives one answer, and something has to choose it. If the choice is made by a vote or by a verifier that errs, the returned answer is right less often (§1).
2.  Agreement shows that the model gives this answer often. A wrong answer can be frequent too, because all attempts come from the same model and can repeat its errors. Questions that the model usually answers wrongly are especially affected. With only two possible answers, all wrong attempts even agree with each other by necessity (§2, §3).
3.  A level is a tendency that each model has learned, and not a fixed number of tokens. “Medium” of the new model can mean more or fewer tokens. The team has to measure tokens and quality again (§4).
4.  Right and accepted: 0.5 × 0.8 = 40%. Wrong and accepted: 0.5 × 0.1 = 5%. The ceiling is 40 ÷ 45 = 89%. No attempt is accepted with 0.55³ = 16.6%. The user receives a right answer in 0.889 × 83.4% = 74.1%, a wrong one in 9.3%, and none in 16.6% of cases (§2).
5.  If all wrong answers are the same, at least two of three attempts must be right: 0.6³ + 3 × 0.6² × 0.4 = 21.6 + 43.2 = 64.8%. If they all differ, one right attempt wins a third of the ties in addition: 3 × 0.6 × 0.4² ÷ 3 = 9.6%, together 74.4% (§2).
6.  All three: 3 × \$0.005 = \$0.015 for a question, and \$0.015 ÷ 0.741 = \$0.020 for each right answer. First accepted: 1.85 × \$0.005 = \$0.0093, and \$0.0125 for each right answer (§5).
7.  Side by side: 8 + 2 = 10 s. One after another: 1.85 × 10 = 18.5 s on average, and 30 s at most (§5).
8.  Many questions are probably never solved by this model. On them, each further attempt gives the verifier another opportunity to accept a wrong answer, if its verdict changes from attempt to attempt, while the solvable questions had been solved with four attempts. Count the right attempts for each question of a sample, and report right, wrong, and declined answers for 4 and 16 attempts (§3).
9.  The errors of the stronger model can be harder to detect, so that the verifier accepts a larger share of its wrong answers. If this share rises faster than the wrong answers become rarer, the ceiling falls. Measure both error rates again with the new model (§2).
10. What did each measure: contained or returned answers? What was held equal: tokens, time, energy, or accuracy? Were the long answers forced to continue, or was the model trained for them? Was the cost of the choice counted? Which tasks and models were used, and how long did the answers become? Both can be right (§4).
11. If all missing right answers cost the same, the first rule costs 0.0093 + 0.259 × 0.20 = \$0.061, and the better verifier 0.0133 + 0.238 × 0.20 = \$0.061. They are equal. The long answer is better if it is right in more than about 74% of cases, since 0.008 + 0.265 × 0.20 = \$0.061. Its accuracy is the missing measurement. If a wrong answer costs \$1, the first rule costs 0.0093 + 0.093 × 1 + 0.166 × 0.20 = \$0.135, and the better verifier 0.0133 + 0.048 × 1 + 0.190 × 0.20 = \$0.099. A long answer that is wrong in 25% of cases would cost \$0.258. The better verifier is now the right choice, unless the long answer is right in more than about 91% of cases (§5, §6).
12. The chat service, because its users wait for the longest attempt and not for the sum of all. The overnight service should run them one after another and stop at the first accepted answer, since nobody waits and the saved attempts lower the cost (§5).
13. By which check will a bad summary be recognised? The method saves money only with a reliable check after the first attempt. Summaries can neither be compared by a vote nor tested by a program. If a model judges them, measure both of its error rates first. Without a check, one level that is good enough for all requests is the safer choice (§6).
14. For a whole answer, both halves must be right in the *same* attempt. With separate checks, a right first half is kept while the second is tried again. The advantage disappears if halves cannot be judged as reliably as whole answers, for example because an error in the first half becomes visible only at the end. If the halves are not independent, the calculation itself no longer holds (§2).

## 10. Limits of the evidence

**In short.** The probabilities of this lecture can be calculated exactly, but for invented values. The measured results come mostly from mathematics and short programs, from preprints, and partly from companies that tested their own models or methods.

Five limits apply to the findings of this lecture.

- **Invented values.** The success rate of 40% and both error rates of the verifier are chosen for the example. Independent verdicts are an assumption. If a verifier judges the attempts at one question alike, the results change. In both cases fewer wrong answers would be returned and more questions declined. The right answers would become fewer in the second case of §3, whereas in the first case, with many attempts, they could rise above the ceiling of 75% (§2).
- **Few kinds of tasks.** Mathematics, questions with choices, and short programs dominate, because their answers can be checked automatically. How far the results hold for open answers is not known.
- **Contained instead of returned.** Several studies count a right answer among the attempts, or choose with the tests that also give the score. They show what a perfect choice would reach.
- **Developers as judges.** The results of OpenAI, NVIDIA, DeepSeek, and Reflection quoted here concern their own models. Wang et al. of 2022 worked at Google Research, and Snell et al. wholly or partly at Google DeepMind. Both tested models of Google. The study by Gema et al. came partly from Anthropic and tested its models among others. Iyengar, Ghosal et al., both studies by Wang et al. of 2025, Xu et al., and several others tested methods of their own. The author of the first also simulated some of the verifiers and left out the time saved by attempts side by side.
- **Single runs.** Vals AI and Sun et al. ran most of their long tasks once for each setting, so that small differences between two effort levels can be chance.

**To remember.** The structure of the calculations lasts longer than any number in this lecture. Put your own measured values into it.

Table of evidence

The main measured results of the lecture, with their setting and source.

| Result                                                                                                                            | Setting                                                                        | Source                                                 |
|:----------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------|:-------------------------------------------------------|
| Vote and reward model stop improving near 100 attempts, with more than 95% contained                                              | Llama 3 8B and 70B, 128 problems of a mathematical test, up to 10,000 attempts | Brown et al. (Brown et al. 2024)                       |
| 56.5% to 74.4% by a vote of 40, against one answer                                                                                | PaLM 540B, GSM8K                                                               | Wang et al., Google Research (Wang et al. 2022)        |
| 27% in one attempt, 61% contained in ten instead of 96%                                                                           | Llama 3 8B, 128 problems, analysis of public attempts                          | Iyengar (Iyengar 2026)                                 |
| At most 5 attempts are best if a wrong program costs four times what a right one is worth                                         | four models, HumanEval, tests that miss some errors                            | Stroebl et al. (Stroebl et al. 2024)                   |
| Accuracy falls beyond 400 candidates                                                                                              | learned verifier of 6B parameters, GSM8K                                       | Cobbe et al., OpenAI (Cobbe et al. 2021)               |
| A verifying model needs 4 to 64 times the compute of a vote for the same accuracy                                                 | several open models, mostly mathematics, operations counted                    | Singhi et al. (Singhi et al. 2025)                     |
| No rule of aggregation is consistently better than one attempt                                                                    | five open models, questions with two answers                                   | Denisov-Blanch et al. (Denisov-Blanch et al. 2026)     |
| Two models that are both wrong agree in 60% and 42% of cases                                                                      | 71 and 349 models, questions with choices                                      | Kim et al. (Kim et al. 2025)                           |
| In 22 of 56 pairs of model and test a cheaper effort setting scores as high, and 33 of 112 lower settings are significantly worse | seven models, eight tests, about half of the tasks, mostly one run             | Vals AI (Vals AI 2026, reasoning effort)               |
| Low effort first saves 16% to 42% in the median, and costs more for four of eight models on tasks in a terminal                   | calculated from finished runs, with the test of the benchmark as check         | Sun et al. (Sun et al. 2026)                           |
| One long answer needs about a ninth of the tokens and 1.6 times the time                                                          | s1.1-32B, mathematics, vote                                                    | Wang et al. (Wang et al. 2025 (latency-aware scaling)) |
| A vote is up to 22% better than one answer that was forced to continue, at 16,000 tokens                                          | three distilled DeepSeek-R1 models of 1.5B to 8B, mathematics                  | Ghosal et al. (Ghosal et al. 2025)                     |
| A choice among three or five attempts of an agent adds 1.1 to 9.9 points                                                          | Nemotron 3.5, six benchmarks, the same model as verifier                       | NVIDIA (NVIDIA et al. 2026c)                           |

## Further reading

- Brown et al., *Large Language Monkeys* (2024): what many attempts contain, and how little of it simple choices return (Brown et al. 2024).
- Stroebl et al., *The Limits of Inference Scaling Through Resampling* (2024): the ceiling of an imperfect verifier, and the cost of wrong answers (Stroebl et al. 2024).
- Iyengar, *Sample, Mix, or Verify?* (2026): a formula for the returned answer with unequal difficulty and repeated errors, and a plan from a small pilot (Iyengar 2026).
- Denisov-Blanch et al., *Consensus is Not Verification* (2026): where votes stop working (Denisov-Blanch et al. 2026).
- Singhi et al., *When To Solve, When To Verify* (2025): attempts and checks at equal compute (Singhi et al. 2025).
- Sharma, *What does it cost an AI reviewer to find a bug?* (2026): one pass at high effort against two at low effort, with the cost of each error found (Sharma 2026).
- Sun et al., *What Effort Level Should I Choose?* (2026), and Vals AI, *How Much Does Reasoning Effort Affect Score and Cost?* (2026): effort levels measured on several models (Sun et al. 2026) (Vals AI 2026, reasoning effort).

## References

- Aggarwal et al. 2023. Let's Sample Step by Step: Adaptive-Consistency for Efficient Reasoning and Coding with LLMs. https://arxiv.org/abs/2305.11860
- Anthropic, effort guide. Effort. https://platform.claude.com/docs/en/build-with-claude/effort
- Banayeeanzade et al. 2026. When Does Feedback Help? Evaluating Feedback for Iterative Refinement in Coding Agents. https://arxiv.org/abs/2612.02313
- Brown et al. 2024. Large Language Monkeys: Scaling Inference Compute with Repeated Sampling. https://arxiv.org/abs/2407.21787
- Carlon et al. 2026. Shorter Reasoning, Earlier Answers? An Evaluation of Reasoning Interfaces. https://arxiv.org/abs/2608.03401
- Chen et al. 2024. Are More LLM Calls All You Need? Towards Scaling Laws of Compound Inference Systems. https://arxiv.org/abs/2403.02419
- Chen et al. 2026f. TUA-Bench: A Benchmark for General-Purpose Terminal-Use Agents. https://arxiv.org/abs/2606.28480
- Cinquin et al. 2025. Limits of PRM-Guided Tree Search for Mathematical Reasoning with LLMs. https://arxiv.org/abs/2510.20272
- Cobbe et al. 2021. Training Verifiers to Solve Math Word Problems. https://arxiv.org/abs/2110.14168
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- Denisov-Blanch et al. 2026. Consensus is Not Verification: Why Crowd Wisdom Strategies Fail for LLM Truthfulness. https://arxiv.org/abs/2603.06612
- Dorner et al. 2025. ROC-n-reroll: How verifier imperfection affects test-time scaling. https://arxiv.org/abs/2507.12399
- Fernandez et al. 2026. Energy-Optimal Test-Time Scaling: Latency vs. Power Tradeoffs in Sequential and Parallel Scaling. https://arxiv.org/abs/2612.32885
- Gema et al. 2025. Inverse Scaling in Test-Time Compute. https://arxiv.org/abs/2507.14417
- Ghosal et al. 2025. Does Thinking More always Help? Mirage of Test-Time Scaling in Reasoning Models. https://arxiv.org/abs/2506.04210
- Google 2025, Deep Think. Try Deep Think in the Gemini app. https://blog.google/products/gemini/gemini-2-5-deep-think/
- Google Cloud, thinking guide. Thinking | Gemini platform. https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking
- Iyengar 2026. Sample, Mix, or Verify? Allocating Test-Time Compute under Imperfect Verifiers. https://arxiv.org/abs/2610.23255
- Khalaf et al. 2025. Inference-Time Reward Hacking in Large Language Models. https://arxiv.org/abs/2506.19248
- Kim et al. 2025. Correlated Errors in Large Language Models. https://arxiv.org/abs/2506.07962
- Ma et al. 2025. Reasoning Models Can Be Effective Without Thinking. https://arxiv.org/abs/2504.09858
- Moshkov et al. 2025. AIMO-2 Winning Solution: Building State-of-the-Art Mathematical Reasoning Models with OpenMathReasoning dataset. https://arxiv.org/abs/2504.16891
- NVIDIA et al. 2026c. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI. https://arxiv.org/abs/2610.38095
- NVIDIA, shared-prefix attention. Shared-Prefix Attention for n-Sample Requests (Prototype)#. https://nvidia.github.io/TensorRT-LLM/latest/features/sampling-shared-prefix-attention.html
- OpenAI 2024 (o1). Learning to reason with LLMs. https://openai.com/index/learning-to-reason-with-llms/
- OpenAI, reasoning models guide. Reasoning models. https://developers.openai.com/api/docs/guides/reasoning
- Parashar et al. 2026. Whose turn is it? Context-guided model routing for stateful agents. https://arxiv.org/abs/2610.19292
- Schaeffer et al. 2025. How Do Large Language Monkeys Get Their Power (Laws)?. https://arxiv.org/abs/2502.17578
- Sharma 2026. What does it cost an AI reviewer to find a bug?. https://arxiv.org/abs/2612.25690
- Singhi et al. 2025. When To Solve, When To Verify: Compute-Optimal Problem Solving and Generative Verification for LLM Reasoning. https://arxiv.org/abs/2504.01005
- Snell et al. 2024. Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters. https://arxiv.org/abs/2408.03314
- Stroebl et al. 2024. The Limits of Inference Scaling Through Resampling. https://arxiv.org/abs/2411.17501
- Sun et al. 2026. What Effort Level Should I Choose? On the Economics of Reasoning Effort in LLM Agents. https://arxiv.org/abs/2610.34491
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Vals AI 2026, reasoning effort. How Much Does Reasoning Effort Affect Score and Cost?. https://www.vals.ai/research/reasoning-effort
- Wang et al. 2022. Self-Consistency Improves Chain of Thought Reasoning in Language Models. https://arxiv.org/abs/2203.11171
- Wang et al. 2025 (latency-aware scaling). Faster and Better LLMs via Latency-Aware Test-Time Scaling. https://arxiv.org/abs/2505.19634
- Wang et al. 2025 (serving parallel branches). Thinking Short and Right Over Thinking Long: Serving LLM Reasoning Efficiently and Accurately. https://arxiv.org/abs/2505.13326
- Wu et al. 2024. Inference Scaling Laws: An Empirical Analysis of Compute-Optimal Inference for Problem-Solving with Language Models. https://arxiv.org/abs/2408.00724
- Xu et al. 2026 (program search). Is Evolution Worth Its Tokens? A Token-Fair Study of LLM Program Search. https://arxiv.org/abs/2611.40326
- Yang et al. 2026. How Much Can Language Models Gain from Test-Time Computation?. https://arxiv.org/abs/2610.01110
- Yao et al. 2023. Tree of Thoughts: Deliberate Problem Solving with Large Language Models. https://arxiv.org/abs/2305.10601
- Yu et al. 2025. Scaling Flaws of Verifier-Guided Search in Mathematical Reasoning. https://arxiv.org/abs/2502.00271
- Zeng et al. 2025 (o1-like models). Revisiting the Test-Time Scaling of o1-like Models: Do they Truly Possess Test-Time Scaling Capabilities?. https://arxiv.org/abs/2502.12215
