# Distillation and small models

Source: https://xserban.github.io/folia/frontier-systems/posts/f7-7-distillation/ · Version 0.17 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Hinton et al. 2015, Section 1 Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what a small model learns from the probabilities of a large one, and when making a small model repays its cost. This lecture builds on 7.1, whose prices of a request it uses, and on 6.0 and 6.2, which introduce learning from a teacher’s answers and the KL divergence.*

## Introduction

A model with 70 billion parameters answers better than one with 8 billion, and each of its answers costs several times as much. For many requests the smaller model would be sufficient, if it had learned enough. The large model already exists and can help to train it. Training a small model on the outputs of a large one is called distillation. The large model is the *teacher*, and the small one the *student*.

Hinton, Vinyals, and Dean gave the reason in 2015. Training may use a huge amount of computation, whereas deployment to a large number of users has much more stringent requirements on latency and computational resources [Hinton et al. 2015, Section 1 Introduction]. The two tasks need not be done by the same model.

Two questions follow, and they are the subject of this lecture. What does a small model learn from a large one that it does not learn from ordinary text? And under which conditions does the cheaper service repay the effort of making the small model? The second question has a less obvious answer than the first, because the teacher has to process the text from which the student learns, and because small models can also be made without a teacher.

**Running example.** The teacher is the dense model of Lecture 7.1, with 70 billion parameters on four H100s. The student has 8 billion parameters and runs on one. Both answer the request of Lecture 7.1, with a prompt of 3,840 tokens and an answer of 512. The sizes, the lengths, and the traffic are assumptions. All prices are calculated with the model of a step from Lecture 7.1 §2 and are lower bounds of the real prices.

**Outline.** The background separates four methods that are often reported under one name. §1 follows the training at a single token, with small numbers. §2 compares the texts from which a student can learn, including its own. §3 estimates the cost of the teacher’s work, and §4 treats students that are cut out of their teacher. §5 examines published small models and asks with what they were compared. §6 calculates when a small model has repaid its cost. A summary, open questions, and exercises follow (§7 to §9), and §10 discusses the limits of the evidence.

**To remember.** A teacher can make a small model better. Whether the small model pays depends on the cost of making it, the saving for each request, and the number of requests before it is replaced.

## Background: four ways to a small model

**In short.** A small model can learn from the probabilities of a large one, from text that the large one wrote, or by starting as a reduced copy of it. It can also simply be trained on better data without any teacher. Reports often combine these ways, so a good score does not show which of them helped.

At each position of a text, a language model computes one score for every token of its vocabulary, the logit. The softmax converts the scores into probabilities. Training on ordinary text uses only one of them, the probability of the token that came next. A teacher can offer more than this one token, and four ways to a small model have to be distinguished.

- **Learning from probabilities.** The student is trained to reproduce the probabilities that the teacher gives to all tokens at a position. This is distillation in the narrow sense, and it requires access to the teacher’s logits.
- **Learning from text written by the teacher.** The student sees only the tokens that the teacher produced and is trained on them as on any other text. The method is called sequence-level distillation. It resembles the fine-tuning of Lecture 6.0 and the synthetic data of Lecture 2.3 §4, except that the aim is to imitate one particular model.
- **Pruning.** The student begins as a copy of the teacher from which parts have been removed. Structured pruning removes whole layers, rows, columns, or experts, so that a smaller ordinary model remains.
- **Longer training on better data.** A small model can be trained far beyond the amount of data that would be optimal for the compute of training alone, because it will answer many requests (see Lecture 3.0 §4). No teacher is needed.

A released model may combine all four. If it scores seven points more than its predecessor, the word “distilled” in its description does not show where the points come from. A gain is always a difference from a *baseline*, another model with which it is compared. The most informative baseline is the same small model, trained in the same way but without the teacher. It can receive the same number of tokens, which ignores the work of the teacher, or the same computation, in which case it receives more tokens. A comparison with a model of another developer changes data, design, and length of training at the same time.

**To remember.** When a report states that a small model was distilled, ask what the same model would have scored without the teacher, and whether both had the same tokens or the same computation.

## 1. What the student learns at one token

**In short.** The text names one next word. The teacher says how likely every word would have been, and thereby which other words would also have been right. The mismatch between teacher and student can be measured in two directions. One direction punishes the student for every good word that it leaves out, the other for every bad word that it proposes. For a student that is too small to copy its teacher, the direction decides what it gives up.

The difference between learning from text and learning from a teacher can be seen at a single position. We calculate it completely for a vocabulary of four words, with invented probabilities. A real vocabulary has more than a hundred thousand tokens, but the calculation is the same.

### The word in the text, and the teacher’s probabilities

A training text contains the sentence “She poured the milk into a glass”. The student has read it up to “a”, and the next word is to be predicted.

| Next word | In the text | Teacher | Student |
|:----------|------------:|--------:|--------:|
| glass     |           1 |    0.60 |    0.60 |
| cup       |           0 |    0.30 |    0.05 |
| bowl      |           0 |    0.09 |    0.05 |
| hat       |           0 |    0.01 |    0.30 |

The student already gives “glass” the same probability as the teacher. It has not yet learned that a cup would have been a good continuation as well, and that a hat would not.

**Learning from the text.** The ordinary loss is the cross-entropy, minus the logarithm of the probability of the word that came next. Here it is −ln 0.60 = 0.51. It contains only the number for “glass”. Training raises the score of this word and lowers the score of every other word in proportion to the probability that the student gives it. “Cup” is lowered exactly as much as “bowl”, because the text does not say that they differ from each other or from “hat”. It only says that they did not occur this time.

**Learning from the teacher.** The loss is now the KL divergence from the teacher to the student. Lecture 6.2 introduced it as a measure of how far one distribution is from another, and averaged there with the probabilities of the model in training. Here the order is the opposite one. For each word, the logarithm of the ratio of the two probabilities is taken, and these logarithms are averaged with the teacher’s probabilities as weights. The result is 0.56, and almost all of it comes from “cup”. In general, with $p$ for the probabilities of the teacher and $q$ for those of the student,

> **Calculation.** The two losses at this position: Text: −ln 0.60 = 0.51 nats; Teacher, cup: 0.30 × ln(0.30 ÷ 0.05) = 0.54; Bowl: 0.09 × ln(0.09 ÷ 0.05) = 0.05, hat: 0.01 × ln(0.01 ÷ 0.30) = −0.03, glass: 0; Sum, the forward KL divergence: 0.56 nats

$$
\text{loss from the teacher} = \sum_{\text{words}} p \,\log\frac{p}{q}.
$$

With both losses, training changes the score of a word in proportion to a simple difference: the target minus the probability of the student. With the text, the target is 1 for the word that occurred and 0 for all others. With the teacher, it is the teacher’s probability. A box below derives this.

> **Calculation.** Push on each score: target minus student: From the text (target 1, 0, 0, 0): +0.40, −0.05, −0.05, −0.30; From the teacher (target 0.60, 0.30, 0.09, 0.01): 0, +0.25, +0.04, −0.29

| Next word | Push from the text | Push from the teacher |
|:----------|-------------------:|----------------------:|
| glass     |              +0.40 |                  0.00 |
| cup       |              −0.05 |                 +0.25 |
| bowl      |              −0.05 |                 +0.04 |
| hat       |              −0.30 |                 −0.29 |

The two agree about “hat”. They disagree about “cup”: the text lowers it, and the teacher raises it. The text also raises “glass” further, although the student already gives it the teacher’s probability. Figure 1 shows both columns.

**Figure 1.** One position, two ways to learn. Left: the probabilities of the teacher and of the student for four words. Right: how strongly each word’s score is raised or lowered if the student learns from the text, and if it learns from the teacher. The text lowers “cup” together with “hat”. The teacher raises it. *Try:* raise the temperature and observe that the unlikely words receive more weight in the teacher’s push. *Simplified:* four words and invented probabilities. The push from the text is always calculated at temperature 1, and the push from the teacher includes the usual factor for the temperature.

The information in the teacher’s numbers is not beyond the reach of ordinary training. If the student met thousands of similar sentences, some of them would contain “cup”, and the average push would approach the frequencies in the text. The teacher gives this average at once, at every position, for the price of its own computation. Its numbers are only estimates, however. If the teacher gave “hat” a probability of 0.10, the student would learn this error as well.

Hinton and his co-authors expressed the idea in one sentence: “the relative probabilities of incorrect answers tell us a lot about how the cumbersome model tends to generalize” [Hinton et al. 2015, Section 1 Introduction]. The “cumbersome model” is the teacher.

**To remember.** The text says which word came. The teacher also says which other words would have been good, and how good. A student needs many sentences to learn from text what the teacher shows at one position.

Why the push is target minus student

The derivation concerns the change of each loss with the score of one word. The student’s probability is $q_v = e^{z_v} / \sum_u e^{z_u}$, with the scores $z$.

1.  The loss from the teacher can be split into $\sum p \log p$, which does not depend on the student, and $-\sum p \log q$. Only the second part matters for training.
2.  For a word $u$, $\log q_u = z_u - \log \sum_a e^{z_a}$. If the score of a word $v$ rises, the first term changes only for $u = v$. The second one falls for every $u$, by $q_v$.
3.  The loss therefore changes by $-p_v + q_v \sum_u p_u$. The teacher’s probabilities add up to one, which leaves $q_v - p_v$.

Training moves against the change of the loss, that is, in proportion to $p_v - q_v$. For the ordinary loss, $p$ is 1 for the word in the text and 0 for the others.

For the reverse direction, which follows in the text, the same steps give a push of

$$
-\,q_v\left(\log\frac{q_v}{p_v} - \text{loss}\right).
$$

The factor $q_v$ in front means that a word which the student never proposes receives almost no push, however much the teacher likes it. In the example the pushes are +0.54, +0.13, +0.07, and −0.75. “Cup” is raised about half as much as in the forward direction, and “hat” is lowered 2.6 times as much.

**To remember.** In the forward direction, a word is pushed by the difference of the probabilities. In the reverse direction, the push is multiplied by the student’s own probability, so words that the student never proposes are neglected.

### Softened probabilities

A good teacher is often very certain. If it gave “glass” 0.98 and “cup” 0.015, the information about the cup would have hardly any weight in the loss. The temperature changes this weight. All scores of teacher and student are divided by the same number before the softmax. A number above 1 makes both distributions flatter, or *softened*. The student is used at temperature 1 after the training.

In the example, a temperature of 2 changes the teacher’s probabilities from 0.60, 0.30, 0.09, and 0.01 to 0.45, 0.32, 0.17, and 0.06. The order of the words stays, but the small probabilities have grown. The push on a score is now the difference of the softened probabilities, divided once more by the temperature: +0.10 for “cup”, +0.02 for “bowl”, and −0.13 for “hat”. All three are smaller than before, but “bowl” has kept the largest part of its push. At a high temperature, the student is asked to copy the teacher’s scores for all words almost equally, including those for words that would never be used.

> **Calculation.** Temperature 2: square root of each probability, then divided by the sum: Teacher: 0.775, 0.548, 0.300, 0.100, sum 1.722; Divided: 0.45, 0.32, 0.17, 0.06; Student in the same way: 0.44, 0.13, 0.13, 0.31; Divergence 0.26 nats, and times 2² = 1.06

Softened losses are multiplied by the square of the temperature, because the magnitudes of the gradients scale as 1/T² [Hinton et al. 2015, Section 2 Distillation]. Without this factor, the push from the teacher would fade beside a push from the text, if both are used together. One factor of 1/T arises because every score is divided by T before the softmax. The other one is approximate and holds at high temperatures, where the softened probabilities of teacher and student approach each other. In the example, multiplication by 2² = 4 gives +0.38, +0.10, and −0.50, the values that Figure 1 shows.

In the pretraining of language models, softening has brought little in the studies that we read. Busbridge et al. tried temperatures between 0.5 and 10 with students of up to 1.8 billion parameters and found the best performance at 1 across all model scales [Busbridge et al. 2025, G.2 Temperature ( τ tau ) sensitivity analysis]. Peng et al. found similar improvements up to 2, and limited ones from 5 on [Peng et al. 2024b, Section 3.2 Design Dimension \#1: Logits Processing, ‘Temperature τ tau’], and used 2 in their final setup [Peng et al. 2024b, A.6 A Better Configuration for PD]. For their optimum at 1, Busbridge et al. suggest a reason: unlike a classification with one true label, language modelling is ambiguous in itself, with many valid continuations [Busbridge et al. 2025, G.2 Temperature ( τ tau ) sensitivity analysis].

**To remember.** A temperature above 1 gives the teacher’s unlikely words more weight. In the pretraining of language models, one of the two studies cited here found 1 to be best, and the other found little difference up to 2. In both, high temperatures were worse.

### The other direction

The divergence above averages with the probabilities of the teacher. It is called the forward divergence. The average can also be taken with the probabilities of the student, from student to teacher, which is the order of Lecture 6.2:

$$
\text{reverse divergence} = \sum_{\text{words}} q \,\log\frac{q}{p}.
$$

The same four words now give another number, 0.90, and another reason for it. Almost all of it comes from “hat”, which the student proposes in three of ten cases and the teacher in one of a hundred. The missing “cup” hardly matters, because the student rarely proposes it, and the average is taken over the student’s own proposals.

> **Calculation.** The reverse KL divergence at this position: Hat: 0.30 × ln(0.30 ÷ 0.01) = 1.02; Cup: 0.05 × ln(0.05 ÷ 0.30) = −0.09, bowl: 0.05 × ln(0.05 ÷ 0.09) = −0.03, glass: 0; Sum: 0.90 nats

- The **forward** direction asks: does the student give enough probability to everything that the teacher would say? It punishes what is missing.
- The **reverse** direction asks: would the teacher have said what the student says? It punishes what should not be there.

**To remember.** Forward punishes good words that the student leaves out. Reverse punishes bad words that the student proposes.

### A student that is too small

If the student could copy the teacher exactly, both directions would lead to the same result, with a loss of zero. The direction matters because a small model cannot copy a large one everywhere. It has to give something up. Assume that only two students can be reached:

|                | glass |  cup | bowl |  hat | Forward loss | Reverse loss |
|:---------------|------:|-----:|-----:|-----:|-------------:|-------------:|
| Teacher        |  0.60 | 0.30 | 0.09 | 0.01 |              |              |
| Broad student  |  0.42 | 0.25 | 0.13 | 0.20 |     **0.21** |         0.45 |
| Narrow student |  0.92 | 0.05 | 0.02 | 0.01 |         0.42 |     **0.27** |

The forward loss prefers the broad student. It knows all good words, but it writes “hat” once in five times. The reverse loss prefers the narrow one, which almost never makes a mistake and has almost forgotten the cup. Figure 2 shows the same choice for a longer row of words.

**Figure 2.** The best student in each direction, if the teacher (grey) has two groups of likely words and the student (green line) can form only one. Forward: the student covers both groups and puts a third of its probability on words that the teacher finds unlikely (magenta), most of them between the groups. Reverse: it keeps one group and loses the other. *Try:* move the two groups together. When they coincide, the two students are the same. *Simplified:* invented probabilities for 41 words in a row, a student limited to one bell shape, and the exact best fit in place of training.

Which result is better depends on the use. In a translation or a program, one correct answer is sufficient, and an answer between two correct ones is wrong. In pretraining, the student is supposed to know everything that can follow. The literature calls the forward direction *mode covering* and the reverse one *mode seeking*, where a mode is a peak of the distribution. The studies do not agree on one best direction for all tasks (box).

**To remember.** A student that cannot copy its teacher spreads over everything under the forward loss, gaps included, and concentrates on a part under the reverse loss.

Which direction has been used, and with what result

**Pretraining: mostly forward.** Busbridge et al. compared both for a student of 546 million and a teacher of 1.82 billion parameters [Busbridge et al. 2025, G.5 Forward and reverse KL divergence]. The forward direction gave a cross-entropy on real text that was lower by 0.28 nats on average [Busbridge et al. 2025, G.5 Forward and reverse KL divergence]. This test itself averages over real text and may therefore favour the forward direction. The authors of Minitron (§4) tried several losses on a pruned base model and also found the forward divergence best [Muralidharan et al. 2024, Section 4.3 Retraining and Search]. An exception is Nemotron 3.5 Super, for which a variant of the reverse direction [NVIDIA et al. 2026c, Section 2.2 Distillation] was used, without a comparison.

**Following instructions: it depends.** Agarwal et al. trained a model of 250 million parameters with a teacher of about 3 billion. For instructions, the reverse direction performed much better [Agarwal et al. 2023, Section 4.4 Task-agnostic Distillation: Instruction Tuning]. For arithmetic problems, both performed well [Agarwal et al. 2023, Section 4.3 Arithmetic Reasoning]. Their conclusion is that the best choice seems to depend on the task [Agarwal et al. 2023, Section 3.1 Generalized Knowledge Distillation (GKD)].

**The price of the reverse direction is variety.** After reverse distillation on mathematics from a model of 8 billion parameters into one of 1.7 billion, 6.8% of the student’s tokens were chosen under high uncertainty, against 18.5% of the teacher’s [Jin et al. 2026b, Section 3.1 Token-Level Entropy Analysis]. The authors attribute this to the reverse direction. The two percentages compare a student with its teacher and not the two directions.

**To remember.** Forward is the usual choice for base models. After instruction tuning, test both on your own task, and check whether the answers have lost variety.

### When the probabilities add little

The full list of probabilities is not always worth its price. If the teacher gives one word 0.99, the list says hardly more than this word. The list helps where several words are possible.

One can also draw a single word from the teacher’s probabilities and train on it as on ordinary text. Over many draws, the average push is the same as with the full list. What a single draw adds is noise: in the example, it would say “glass” in six of ten cases and “cup” in three. Learning from text that the teacher wrote is therefore, on average, the forward direction with noise, provided that the text is drawn at temperature 1 and not selected afterwards.

This explains why both forms are in use. The full list gives more information for each token. The text of the teacher needs no access to its logits, works between models with different vocabularies, and can be read and filtered.

**To remember.** The full list of probabilities is worth most where the teacher considers several words possible. Where it is certain, one word says almost the same.

One sampled token or the whole vocabulary

The same question arises when the student writes the text and the teacher judges it (§2). In the sampled form, the teacher states only the probability of the token that the student wrote. In the full form, all probabilities are compared. Lecture 6.3 §8 describes the sampled form for the merging of specialists. Because the student wrote the text, the sampled form estimates the reverse divergence. Its push equals that of the full reverse form on average, but the developers disagree on which works better.

- **For the whole vocabulary.** The report on DeepSeek-V4 states that the sampled form leads to high variance in the gradient and often causes unstable training [DeepSeek-AI et al. 2026a, Section 5.1 Post-Training Pipeline, ‘5.1.2 On-Policy Distillation’]. In the system that trained Beam, the full form takes roughly the same time as the sampled one [Team et al. 2026c, Section 4.3 Merging Experts with On-Policy Distillation, ‘Memory-Efficient Full-Vocabular…].
- **For the sampled token.** In preliminary experiments at NVIDIA, comparing the distributions was consistently worse on some benchmarks for agents [NVIDIA et al. 2026b, Section 3.3 MOPD, ‘3.3.5 Limitations and Open Problems’]. The authors suspect that the teacher’s full list is unreliable in situations that the teacher itself would never have reached.

None of the three reports publishes its comparison in full. A controlled benchmark by Zhong et al. merged six specialists into students of 2, 4, and 9 billion parameters. The sampled form and a comparison of the 32 tokens that the *student* finds most likely differed by 0.07 points on average [Zhong et al. 2026, Section 4 Final Consolidation Near the Teacher Composite Reference]. With the 32 tokens that the *teacher* finds most likely, the smallest student fell below its starting model on a search task [Zhong et al. 2026, Section 6 Single-Turn Consistency vs. Multi-Turn Agentic Divergence]. The authors suggest that this explains a part of the disagreement. The whole vocabulary was not tested. All of this concerns the merging of specialists and not the training of a small student.

**To remember.** The full vocabulary reduces noise, but whether this improves the result is disputed between developers. If only a part of the list is compared, test whether the tokens that the student itself finds likely have to be included. In one benchmark, a small student became worse on one task without them.

## 2. Whose text the student learns from

**In short.** The teacher can judge an existing text, a text of its own, or a text that the student wrote. Only in the last case does the student learn what to do after its own mistakes. In the comparisons that we read, this worked at least as well as learning from the teacher’s text. How much of the teacher’s skill passes on depends strongly on the size of the student.

§1 took the sentence as given. Somebody has to write it, and there are three possibilities.

| Text                                    | Work of the teacher                | Can it be used again?               |
|:----------------------------------------|:-----------------------------------|:------------------------------------|
| Existing text, for example from the web | reads the text once                | yes, for every student              |
| Written by the teacher                  | writes it, one token after another | yes, for every student              |
| Written by the student                  | reads it once                      | hardly, because the student changes |

### Existing text and the teacher’s text

With existing text, the teacher only comments. This is the usual form in pretraining, when trillions of tokens are needed. The student learns about everything that the text contains, in the style of the text.

With its own text, the teacher demonstrates how it would answer. This is the usual form when a student is to learn a behaviour, such as answering instructions or solving problems step by step. The method is simple: it is supervised fine-tuning on outputs generated by the teacher [Agarwal et al. 2023, Section 3 Distillation for Auto-regressive Sequence Models], as in Lecture 6.0.

In both cases, the student reads good text. In service, it will read its own.

### The student’s own text

Assume that the student chooses an unsuitable word once in a hundred tokens. An answer of a hundred tokens then contains at least one such word in 63% of the cases. After “She poured the milk into a hat”, the student has to continue a text that no author and no teacher would have written. Its training contained no such position.

> **Calculation.** At least one slip in 100 tokens: No slip: 0.99^100 = 0.37; At least one: 1 − 0.37 = 0.63

The remedy is to let the student write and the teacher judge. The student receives a prompt and writes an answer. The teacher reads the answer and gives its probabilities at every position, including those after a mistake. The student is then trained as in §1. The method is called on-policy distillation, because the text comes from the policy that is being trained (see Lecture 6.2, background). Agarwal et al. describe its purpose: the student receives feedback from the teacher on the erroneous tokens in its own output [Agarwal et al. 2023, Section 3.1 Generalized Knowledge Distillation (GKD)].

The student must already write reasonably well, since the comments on a meaningless text teach little. On-policy distillation therefore usually follows a phase with the teacher’s text.

**To remember.** A student trained only on good text has never seen how to continue after its own mistake. On-policy distillation shows this, but only to a student that can already write acceptable answers.

### How the texts compare

**On-policy against reinforcement learning.** The report on Qwen3 continued the same model of 8 billion parameters in two ways, after a first phase on the teacher’s text. The questions came from mathematics and programming. AIME 2024 is a set of problems from a mathematics competition.

| Continuation of the same 8B model | AIME 2024, solved |  GPU-hours |
|:----------------------------------|------------------:|-----------:|
| none, teacher’s text only         |             55.0% | not stated |
| reinforcement learning            |             67.6% |     17,920 |
| on-policy distillation            |             74.4% |      1,800 |

The numbers are from the report’s Table 21 [Yang et al. 2025a, Table 21]. Distillation was better at about a tenth of the GPU-hours [Yang et al. 2025a, Section 4.7 Discussion, ‘The Effectiveness and Efficiency of On-Policy Distillation’]. The comparison was made by the developers, on one student. It does not contain the cost of the teacher, one of which had itself been trained by reinforcement learning [Yang et al. 2025a, Section 4.2 Reasoning RL], and it does not say whether the teacher’s reading is included in the 1,800 hours.

**On-policy against the teacher’s text.** Agarwal et al. tested summaries, with students of 77 to 800 million parameters. On-policy distillation was better at every size than training on the teacher’s text, and than distillation on existing summaries [Agarwal et al. 2023, Section 4.1 Case Study: Abstractive Summarization]. In the second case, both students learn from the teacher’s probabilities, and only the text differs. There, a mixture of the student’s text and the existing one was also better than the existing one alone [Agarwal et al. 2023, Section 4.1 Case Study: Abstractive Summarization]. A later study at the University of Edinburgh and Cohere found no significant difference in the trained domain. There, students of the same size as their teacher recovered 93% of the teacher’s gain by training on its text and 94% by on-policy distillation [Adhikari et al. 2026, 7.4. Comparison with offline distillation]. Only in a domain that was not trained did on-policy distillation transfer more, 61% against 39% [Adhikari et al. 2026, 7.4. Comparison with offline distillation]. The students of the teacher’s text did not see its probabilities. The authors believe that this poorer signal and the unfamiliar text [Adhikari et al. 2026, 7.4. Comparison with offline distillation] both contribute.

**A small student against one of equal size.** The same study contains a result that matters more for this lecture. Teachers with 30 billion parameters, of which about 3 billion are active for a token [Adhikari et al. 2026, 3.3. Models and data], had gained skills by reinforcement learning. Students of the same size recovered 97% of this gain [Adhikari et al. 2026, 1. Introduction]. A student with 4 billion parameters recovered 39% [Adhikari et al. 2026, 8. Conclusion], which the authors attribute to its reduced capacity [Adhikari et al. 2026, 7.3. The findings hold when distilling across model sizes]. The two percentages are not shares of the same quantity. Both measure the distance from the student before the distillation to the level of the teacher. For the smaller student, this distance contains the difference in size as well as the acquired skill. Results on merging models of equal size therefore do not predict what a small model can learn.

**To remember.** On-policy distillation did as well as training on the teacher’s text or better in these studies. Part of this may be due to the teacher’s probabilities. The size of the student limits what passes on. In one study, students closed 97% of the distance to a teacher of equal size, and a student with 4 billion parameters 39% of the distance to one with 30 billion.

Is a larger teacher always better?

One would expect the best teacher to be the largest one. Several studies found otherwise. Busbridge et al. observed that improving the teacher does not always improve the student, and eventually even makes it worse [Busbridge et al. 2025, Section 4.2 Distillation Scaling Law Experiments, ‘Capacity gap’]. The effect is called the *capacity gap*. Peng et al. found distillation in pretraining effective when the student had about a tenth of the teacher’s size or more [Peng et al. 2024b, Section 3.4 Design Dimension \#3: Scaling Law, ‘Model Size’]. Our student, at 11%, lies just above this value.

The length of the training also matters. The report on Gemma 3 states that for short training the smaller teacher is better, and for longer training the larger one [Gemma Team 2025, Section 5.4 Small versus large teacher]. Mistral obtained better results in pretraining from its smaller teacher [Liu et al. 2026i, Figure 3]. This is not a clean test, because the student had been cut out of this same smaller teacher (§4). In post-training, the same developers preferred the more capable teacher [Liu et al. 2026i, Section 5.1 Choice of Teacher Model for Distillation, ‘Stronger teacher does not lead to…].

**To remember.** Try two teachers of different size at the planned number of tokens before one of them reads the whole corpus.

Reasoning passed on as text: the models distilled from DeepSeek-R1

A model that reasons writes long intermediate steps before its answer. These steps can be passed on as text. DeepSeek fine-tuned models of Qwen and Llama with 1.5 to 70 billion parameters on 800,000 samples generated with DeepSeek-R1 [DeepSeek-AI 2025 (DeepSeek-R1), Appendix F DeepSeek-R1 Distillation], without reinforcement learning [DeepSeek-AI 2025 (DeepSeek-R1), Appendix F DeepSeek-R1 Distillation].

The report contains one comparison with the same starting model. Qwen2.5-32B was trained either on the teacher’s text or by reinforcement learning, without a teacher, for more than 10,000 steps. On AIME 2024 the first version solved 72.6% and the second 47.0% [DeepSeek-AI 2025 (DeepSeek-R1), Table 16]. The student has 32 billion parameters, and the report does not make this comparison for the smaller ones. The cost of the teacher is not counted.

A test for traces of benchmark questions is advisable. A teacher that has seen them may write them into the training text of the student (see Lecture 2.2 §7).

**To remember.** The teacher’s written reasoning was a better training text than the student’s own reinforcement learning, in one comparison by the developer at 32 billion parameters.

## 3. The cost of the teacher’s work

**In short.** The teacher reads every token on which the student is trained. If it is nine times as large as the student, its reading costs almost three times as much as the training. Several students can share the teacher’s stored outputs, and the work is then done once. The full list of probabilities is too large to be stored for a whole corpus, so only the largest few hundred are kept.

A gain from distillation at equal numbers of tokens is not free, because a second model has worked as well. Its work can be estimated from the sizes of the two models.

### Computation

Training a dense model on one token needs about six operations for each parameter, and reading a token needs two (see Lecture 1.1 §1).

For each token, the student of the example needs 48 billion operations of training. The teacher needs 140 billion to read the same token. The student’s token therefore costs 3.9 times as much as it would without a teacher. To save computation in training, distillation would have to reach the same quality with about a quarter of the tokens.

> **Calculation.** Operations for each token of training: Teacher reads the token: 2 × 70 billion = 140 billion; Student trains on it: 6 × 8 billion = 48 billion; 140 ÷ 48 = 2.9, so a token costs 3.9 times as much as without the teacher

The general rule is short: *the teacher adds its own size divided by three times the size of all students that use its outputs.* For a mixture of experts, only the active parameters count. Two consequences follow.

- **Several students share the teacher.** The project Apertus v1.1 trained three students, with 0.5, 1.5, and 4 billion parameters, on the stored outputs of a teacher with 8 billion. The teacher’s reading took 1.4 × 10²² operations, and the training of the students 0.2, 0.8, and 2.0 × 10²² [Panferov et al. 2026b, Table 2]. The teacher added 47% to the training of the family. For the smallest student alone, it would have added seven times the student’s own training. The operations stated in the paper are roughly half of our count, and it does not explain its method. The ratios change less, to 44% and 5.3 times. [Calculation: The teacher’s added work in the family of Apertus v1.1, in 10²² operations: Three students: 0.2 + 0.8 + 2.0 = 3.0; Teacher once: 1.4 ÷ 3.0 = 47% of their training; For the smallest student alone: 1.4 ÷ 0.2 = 7 times its training; By our count, teacher: 2 × 8 billion × 1.7 trillion = 2.7, students: 6 × 6 billion × 1.7 trillion = 6.1; 2.7 ÷ 6.1 = 44%, and for the smallest student alone 8 ÷ (3 × 0.5) = 5.3 times]
- **Text that a model writes costs more than text that it reads.** Reading processes many tokens at once and uses the arithmetic of the accelerators. Writing is limited by the bandwidth of the memory (see Lecture 7.1 §1). This concerns the teacher’s text and the student’s own text in §2.

**To remember.** The teacher’s work, relative to the training of the students = its size ÷ (3 × the size of all students that use its outputs). A large teacher for one small student can cost more than the training of the student.

### From operations to GPU-hours

Assume that the student starts from random weights and learns from 1.7 trillion tokens, the number that Apertus v1.1 used. We also assume that the accelerators reach 40% of their peak. Teacher and student then need about 224,000 GPU-hours together. Without the teacher it would be about 57,000.

> **Calculation.** GPU-hours for 1.7 trillion tokens: 188 billion operations × 1.7 trillion = 3.2 × 10²³; One H100 at 40% of its peak: 396 TFLOP/s, or 1.42 × 10¹⁸ an hour; Together 224,413 GPU-hours; Without the teacher: 48 in place of 188, 57,297 GPU-hours

One published run allows a comparison with this kind of estimate. NVIDIA describes the distillation of a student with 7 billion parameters by a teacher with 9 billion, on 768 H100s, and states about 600 GPU-hours for 6.3 billion tokens [NVIDIA/Model-Optimizer: examples/pruning/minitron/NVIDIA-Nem, 3. Distillation]. Our method gives less than half of this. The run thus corresponds to about 18% of the peak. Its models are hybrids that also contain recurrent layers, for which our count of operations is less exact. In contrast, Llama 3 405B, a dense model on the same chip, reached 41 to 43% (see Lecture 1.1 §6). We keep the assumption for the example and return to its effect in §6.

> **Calculation.** The estimate against a published run: Teacher 9 billion and student 7 billion parameters: 2 × 9 + 6 × 7 = 60 billion operations a token; At 40% of the peak: 42 GPU-hours for a billion tokens; Stated: 600 GPU-hours for about 6.3 billion tokens, or 95 for a billion; 95 ÷ 42 = 2.3

**To remember.** Our estimate of the cost of making can be too low by a factor of two. One large dense model was trained at just over 40% of the peak, but the one published distillation that we could compare cost 2.3 times our estimate.

### Storage

The teacher’s outputs can be stored once and used for several students. With 131,072 tokens in the vocabulary, the full list needs more than half a megabyte for every single token of text.

| Stored for each token                                              |   Bytes | For 1.7 trillion tokens |
|:-------------------------------------------------------------------|--------:|------------------------:|
| all 131,072 probabilities, four bytes each                         | 524,288 |                  891 PB |
| last internal state of the 70B teacher, 8,192 numbers of two bytes |  16,384 |                   28 PB |
| the 256 largest, with their positions                              |   2,048 |                  3.5 PB |
| one sampled token                                                  |       4 |                  6.8 TB |

The first row is out of reach. The second one loses almost nothing. The internal state is the list of numbers from which the teacher’s output layer computes the scores of all tokens, and its length is the width of the model, here 8,192. The whole list can therefore be calculated again. The third is what Apertus v1.1 used. Compressed, its files took about 1.5 PB [Panferov et al. 2026b, Section 2.1 Recipe, ‘Logits generation’].

A shortened list has a disadvantage: the student learns that all omitted words are impossible. Busbridge et al. found that shortening reduces the quality of the student [Busbridge et al. 2025, G.4 Distribution truncation methods: Top- k k and Top- p p sensitivity]. With the 128 largest probabilities and an additional loss on the word in the text, the validation loss no longer differed significantly from that with the complete list [Busbridge et al. 2025, G.4 Distribution truncation methods: Top- k k and Top- p p sensitivity]. The alternative to storage is to run the teacher beside the student during the training. It is necessary for on-policy distillation, and the teacher is then paid for in every run.

**To remember.** Store the few hundred largest probabilities if several students will use them, and keep the word in the text as a second target. Otherwise run the teacher during the training.

If the teacher has to be trained as well

Everything above assumes that the teacher exists. Busbridge et al. fitted laws to their experiments and asked what happens if the training of the teacher is also charged to the student. Then supervised learning is always more efficient than distillation [Busbridge et al. 2025, D.5 Compute and data efficiency gains for distillation compared to supervised learning, ‘…], as one would expect. If the teacher exists and is the best one for the budget, less compute is needed for distillation, even with the teacher’s reading counted [Busbridge et al. 2025, D.5 Compute and data efficiency gains for distillation compared to supervised learning, ‘…]. The advantage ends near the best result that a model of the student’s size can reach. The authors add that distillation can also pay for a family of models, or if the teacher itself is used in service [Busbridge et al. 2025, Section 5.3 Compute Optimal Distillation, ‘When teacher training is included in the compu…].

The laws were fitted to the loss on English web text, for students of up to 12.6 billion parameters. They say nothing about conversations or tools.

**To remember.** Do not train a teacher for a single small student. A teacher that exists anyway, or that serves several students, is another matter.

## 4. Students cut out of their teacher

**In short.** A small model can start as a copy of the large one with its least useful parts removed. The cut damages the model, and training with the original as teacher repairs much of the damage, with fewer tokens than a new model needs. A larger cut has been trained on more tokens. Studies that separate the two effects find that both the start and the teacher help. Two models of equal size need not be equally fast.

The student of §3 began with random weights and had to learn everything. Its teacher already contains most of it. Pruning transfers a part of the weights directly.

### Procedure

First, every layer, neuron, or attention head that could be removed receives a score for its importance. In the method *Minitron*, a small sample is sufficient for this, 1,024 texts, which the model only has to read [Muralidharan et al. 2024, Section 2.2 Importance Analysis]. Second, the parts with the lowest scores are cut away. Third, the reduced model is trained again, with the original as its teacher. Student and teacher share the vocabulary, so their probabilities can be compared directly.

NVIDIA made a model of 8 billion parameters from one of 12 billion in this way with 380 billion tokens, in place of the 15 trillion on which a comparable model had been trained [Sreenivas et al. 2024, Section 4 Analysis, ‘Pruning and Distillation’]. The factor of 40 counts only the tokens of the student. It contains neither the training of the larger model nor the reading by the teacher. A larger cut was trained on more tokens. Mistral cut a model of 24 billion parameters in stages to 14, 8, and 3 billion, and its report states training for between 1 and 3 trillion tokens [Liu et al. 2026i, Section 1 Introduction]. This is still less than the 15 to 36 trillion tokens of the new models that the report names for comparison. It does not say how many tokens each size received.

### What the start gives, and what the teacher gives

The authors of Minitron trained models of 4 billion parameters in several ways. HellaSwag asks for the plausible continuation of a scene, and MMLU for knowledge from many subjects. In both, a guess is right in a quarter of the cases.

| Start                  | Training                      |      Tokens | HellaSwag | MMLU |
|:-----------------------|:------------------------------|------------:|----------:|-----:|
| random weights         | text only                     | 150 billion |      46.2 | 24.4 |
| cut from the 15B model | text only                     | 150 billion |      50.9 | 24.6 |
| cut from the 15B model | with the 15B model as teacher | 100 billion |      51.0 | 37.8 |

The numbers are from their Table 11 [Muralidharan et al. 2024, Table 11]. On HellaSwag, almost the whole gain comes from the start. On MMLU, it comes from the teacher, and the two models without a teacher are at the level of guessing. The authors gave the first two models more tokens to balance the teacher’s work. By the operations that they state themselves, 100 billion tokens with this teacher cost as much as 222 billion without, so the balance is incomplete.

> **Calculation.** A token with a teacher, in the paper’s own operations: Training steps of the 15B and the 4B model: 4.4 and 1.2 (× 10¹⁷); Reading is a third of training: 4.4 ÷ 3 = 1.5; (1.2 + 1.5) ÷ 1.2 = 2.2, so 100 billion tokens count as 222 billion

A second study cut a mixture of experts, Qwen3-Next with 80 billion parameters, to 23 billion [Tang et al. 2026, Section 1 Introduction] and trained every version on 120 billion tokens [Tang et al. 2026, Section 4.2 Results]. The averages over eight benchmarks were 61.66 for random weights with a teacher, 69.96 for the cut model without one, and 73.45 for the cut model with one [Tang et al. 2026, Table 1]. Here the start was worth about 12 points, and the teacher 3.5.

**To remember.** The inherited weights and the teacher contribute separately, and their shares depend on the test. A report that gives only the final score of a pruned and distilled model does not show either share.

### Fewer layers or narrower layers

A model can be cut in depth, by removing whole layers, or in width, by making each layer narrower. NVIDIA cut Llama 3.1 8B to 4.5 billion parameters in both ways, once to 16 of its 32 layers [Sreenivas et al. 2024, Section 3.3 Pruning], and trained both on the same 94 billion tokens. GSM8K is a set of arithmetic problems in several steps. Scores are in per cent.

| Model                        | Layers | MMLU | GSM8K | Throughput |
|:-----------------------------|-------:|-----:|------:|-----------:|
| the original, 8 billion      |     32 | 65.3 |  48.6 |          1 |
| narrower layers, 4.5 billion |     32 | 60.5 |  41.2 |  1.8 times |
| fewer layers, 4.5 billion    |     16 | 58.7 |  16.8 |  2.7 times |

The scores for MMLU [Sreenivas et al. 2024, Table 1] and for GSM8K [Sreenivas et al. 2024, Table 1] are from the authors’ Table 1. The model with half the layers was faster, 2.7 against 1.8 times the original [Sreenivas et al. 2024, Section 5.3 Runtime Performance Analysis], although both have the same number of parameters. The throughput was measured in 8-bit numbers on one H100, with 32 requests at a time for the original and 64 for the small models [Sreenivas et al. 2024, Section 5.3 Runtime Performance Analysis].

The cache offers an explanation, which is our own. The narrower model kept all its layers and attention heads [Sreenivas et al. 2024, Section 3.3 Pruning], and therefore its cache for each token. With twice as many requests, it reads twice as much cache in each step as the original. The model with half the layers has half the cache for each token, so 64 of its requests read as much as 32 of the original. In a large batch, much of each step is spent reading caches (see Lecture 7.1 §2), and of the two cuts only the one in depth reduces this part. Half as many layers also mean fewer operations to be launched in each step, which may contribute. The paper does not separate the causes.

The faster model lost almost two thirds of its score on arithmetic. The authors note that the gap became smaller after instruction tuning [Sreenivas et al. 2024, Section 6 Insights, ‘Llama 3.1 8B to Llama 3.1-Minitron-4B’].

**To remember.** The number of parameters does not determine the speed of a large batch. Compare the cache for each token, and test the small model on tasks with several steps, where its losses can be largest.

Removing experts from a mixture of experts

A mixture of experts stores many experts and uses a few for each token. Removing experts saves memory but no computation, because the same number is used as before. The method REAP removes the experts that contribute least, without any training afterwards [Lasby et al. 2025, Section 5 Experiments, ‘Setup’].

The authors describe the result as near-lossless on code [Lasby et al. 2025, Abstract]. Their own table shows the limits. With half the experts removed, Kimi-K2 solved about as many programming tasks as before. On conversations with tools in several turns, its score fell from 0.355 to 0.164 [Lasby et al. 2025, Table 3]. For Qwen3-Coder, the same cut lowered this score only from 0.380 to 0.371 [Lasby et al. 2025, Table 3]. At a given size, the authors found fewer bits for each weight better than fewer experts, down to 4 bits [Lasby et al. 2025, Appendix E Quantization and expert pruning] (see Lecture 7.5).

**To remember.** A cut model can be almost unchanged on the tasks for which its parts were selected and much worse on others. Test the others as well.

## 5. Published small models, and what they were compared with

**In short.** Most results come from the developers of the models. Some compare a student with the same student trained without the teacher, others with models of other developers, which differ in many ways at once. No released model in our sources is compared with itself trained without the teacher at equal computation. Learning from the models of other companies is restricted by terms of use and is an object of protective measures by the providers.

§1 to §4 described methods. Their value for a decision rests on comparisons, and the decisive question about every published gain is the same: compared with a small model trained in which other way? The table orders results by this question. All were measured by the authors of the method.

| Student, teacher, text                                     | Compared with                                           | Result                                                            |
|:-----------------------------------------------------------|:--------------------------------------------------------|:------------------------------------------------------------------|
| Gemma 2 study: 2B from a 7B teacher, 500 billion tokens    | the same student without the teacher, same tokens       | 67.7 against 60.3, average of three benchmarks                    |
| Peng et al.: 1.9B from GLM-4-9B, 100 billion tokens        | the same student without the teacher, same tokens       | a small gain in a preliminary experiment                          |
| Minitron: 4B cut from 15B, 100 billion tokens              | the same cut student without the teacher, more tokens   | 37.8 against 24.6 on MMLU (§4)                                    |
| Qwen3: 8B, on-policy, on mathematics and code              | the same student with reinforcement learning            | 74.4% against 67.6% on AIME 2024 (§2)                             |
| DeepSeek-R1: 32B on the teacher’s text                     | the same base model with reinforcement learning         | 72.6% against 47.0% on AIME 2024 (§2)                             |
| Apertus v1.1: 1.5B from an 8B teacher, 1.7 trillion tokens | models of other developers with 4 to 36 trillion tokens | similar on base benchmarks, higher or lower on multilingual tests |

The Gemma 2 study gave the student without a teacher 10 times the compute-optimal number of tokens [Team et al. 2024a, Section 5 Ablations], and the distilled student scored 67.7 against 60.3 [Team et al. 2024a, Table 6]. The teacher’s reading is not counted. With it, the same computation would have bought the student without a teacher more than twice as many tokens. In a preliminary experiment [Peng et al. 2024b, Section 3.1 Preliminary Experiment], Peng et al. trained a 1.9B student with GLM-4-9B as teacher [Peng et al. 2024b, Section 3.1 Preliminary Experiment] on 100 billion tokens [Peng et al. 2024b, Section 3.1 Preliminary Experiment, ‘Experimental Setup’], and the student was generally better, though the improvement was marginal [Peng et al. 2024b, Section 3.1 Preliminary Experiment, ‘Experimental Results’]. The authors add that the settings of the distillation may not have been the best ones [Peng et al. 2024b, Section 3.1 Preliminary Experiment, ‘Experimental Results’].

> **Calculation.** Gemma’s test with the teacher counted: For each token, in billions of operations: teacher reads 2 × 7 = 14, student trains 6 × 2 = 12; 14 ÷ 12 = 1.17 times the student’s own training; Equal computation: 500 × (1 + 1.17) = 1,083 billion tokens

The last row is the usual form of a release, and it shows less. The student of Apertus v1.1 with 1.5 billion parameters scored 56.66 [Panferov et al. 2026b, Table 3] on the average of six base benchmarks, Qwen3 1.7B 57.51 [Panferov et al. 2026b, Table 3], and SmolLM2 1.7B 58.00 [Panferov et al. 2026b, Table 3]. The student saw 1.7 trillion tokens, the others 36 and 11 trillion [Panferov et al. 2026b, Table 2]. The paper lists the 36 trillion for the smaller Qwen3 0.6B, and the report on Qwen3 states them for all its models [Yang et al. 2025a, Section 3.1 Pre-training Data]. On multilingual tests after instruction tuning, it scored 0.382 [Panferov et al. 2026b, Table 4] and Qwen3 1.7B 0.457 [Panferov et al. 2026b, Table 4], but SmolLM2 1.7B only 0.348 [Panferov et al. 2026b, Table 4]. The student was also trained on the documents with the highest level of quality filtering [Panferov et al. 2026b, Section 2.1 Recipe, ‘Data’], which would help a model without a teacher as well. The comparison therefore shows that the result is competitive at fewer tokens. It does not show how much of it is due to the teacher.

**To remember.** Only a comparison with the same student without the teacher measures the teacher. Ask in addition whether the comparison was at equal tokens or at equal computation, with the teacher’s work counted.

Released families: teacher, tokens, and baseline

The developers’ own documents state the following. None compares the released model with itself trained without the teacher.

- **Gemma 2** (Google, 2024). The 2B and 9B models were trained with distillation instead of next-token prediction [Team et al. 2024a, Abstract], the 9B one from a 27B teacher [Team et al. 2024a, Section 5 Ablations].
- **Llama 3.2 1B and 3B** (Meta, 2024). Pruned, and trained with logits from the Llama 3.1 8B and 70B models in pretraining [Meta 2024, Llama 3.2 announcement, ¶20].
- **Nemotron Nano 2, 9B** (NVIDIA, 2025). Cut from a 12B model and distilled in stages on about 120, 360, and 2.5 billion tokens [NVIDIA et al. 2025c, Section 4.3 Retraining with Distillation, ‘Base model’]. The base model scored below its 12B parent on all 15 tests reported: on MMLU 74.5 against 78.2 [NVIDIA et al. 2025c, Table 5], on GSM8K 91.4 against 91.7 [NVIDIA et al. 2025c, Table 5], and on AIME 2024 (32 attempts) 30.0 against 56.7 [NVIDIA et al. 2025c, Table 5].
- **Ministral 3** (Mistral, 2026). All models are descendants of Mistral Small 3.1 [Liu et al. 2026i, Section 1 Introduction], cut step by step and trained for between 1 and 3 trillion tokens [Liu et al. 2026i, Section 1 Introduction].
- **Nemotron 3.5** (NVIDIA, 2026). Two existing base models were distilled further for 1 trillion tokens each [NVIDIA et al. 2026c, Section 2.2 Distillation], the smaller one from the 128 largest logits of the larger one [NVIDIA et al. 2026c, Section 2.2 Distillation].
- **Inkling 2 Mini** (Thinking Machines, 2026). Two thirds of the experts were removed during training, and the model was then trained on 1 trillion tokens distilled from a larger internal model [Introducing Inkling 2 Mini, Pruning and healing], which recovered the performance it had before the pruning [Introducing Inkling 2 Mini, Pruning and healing], by the developers’ statement without numbers.

**To remember.** Release documents give the teacher and the number of tokens more often than the score of the same model without the teacher.

Small models offered as a service

The documents of five providers that we hold say the following about their small models.

- **Google.** The report on Gemini 2.5 states that the models of Flash size and below use distillation [Comanici et al. 2025, Section 2.1 Model Architecture], with the teacher’s distribution stored in shortened form, as a list over the vocabulary in which only k tokens keep a probability [Comanici et al. 2025, Section 2.1 Model Architecture]. It names neither the teacher nor the number of tokens.
- **Microsoft.** The model card of MAI Code 2 Flash states pretraining on about 25 trillion tokens with logit distillation from a larger in-house teacher [MAI Code 2 and MAI Code 2 Flash, 1. Model overview], and after it about 26.5 trillion tokens of further training, which also lengthened the context [MAI Code 2 and MAI Code 2 Flash, 1. Model overview].
- **DeepSeek.** The report on DeepSeek-V4 names no larger teacher for the pretraining of its smaller model, V4-Flash. In post-training, specialists trained from the same base model [DeepSeek-AI et al. 2026a, Section 1 Introduction] are the teachers, whose abilities are merged into one model by on-policy distillation [DeepSeek-AI et al. 2026a, Section 1 Introduction] (see Lecture 6.3 §8).
- **OpenAI.** The system card of GPT-5 names a mini and an even smaller nano version of its thinking model [GPT-5 System Card, Section 1 Introduction] and states that they “are trained to reason through reinforcement learning” [GPT-5 System Card, Section 2 Model Data and Training]. It does not mention distillation.
- **Anthropic.** The system card of Claude Haiku 4.5 calls it smaller and faster than the other recent models [Claude Haiku 4.5 System Card, Section 1 Introduction]. It does not mention distillation, and it states that the model uses some supervised data that includes reasoning text produced by prior models [Claude Haiku 4.5 System Card, Section 4.5 Reasoning faithfulness]. This is training on text written by models, as described in the background. The card does not state which models they were or whether they were larger.

A system card does not have to describe how a model was made, so the absence of the word proves nothing. We neither call the small models of OpenAI and Anthropic distilled nor claim that they are not.

**To remember.** Three of five providers report distillation for their small models: two without naming the teacher, and DeepSeek in post-training from specialists of the same base model. None gives the gain in numbers.

### Learning from another company’s model

A teacher need not belong to the developer of the student. Text written by models offered as a service has been used to train other models for years. A study of the licences of training data found that about 12% of the datasets that it audited had been annotated with OpenAI’s models [Longpre et al. 2023, Section 4 Legal Discussion, ‘LLM-generated annotations raise additional legal considerat…’]. A second source of such text is the web itself. The report on DeepSeek-R1 states that some web pages contain a significant number of answers generated by OpenAI’s models [DeepSeek-AI 2025 (DeepSeek-R1), A.1 DeepSeek-V3], which may reach a model indirectly. According to the same report, the pretraining of its base model used only web pages and e-books, without synthetic data [DeepSeek-AI 2025 (DeepSeek-R1), A.1 DeepSeek-V3], and data generated by OpenAI’s models were not intentionally included [DeepSeek-AI 2025 (DeepSeek-R1), A.1 DeepSeek-V3] in the phase that the report calls cooldown.

**Terms of use.** The same study quotes OpenAI’s terms of 2023: outputs may not be used to develop models that compete with OpenAI [Longpre et al. 2023, Section 4 Legal Discussion, ‘LLM-generated annotations raise additional legal considerat…’]. Its authors add that it is open how far OpenAI and other providers can enforce such terms [Longpre et al. 2023, Section 4 Legal Discussion, ‘LLM-generated annotations raise additional legal considerat…’] against third parties who did not generate the data themselves [Longpre et al. 2023, Section 3.1 Licenses in the Wild]. Anthropic’s risk report of August 2026 defines a *distillation attack* as unauthorised, systematic extraction of transcripts for training a separate model, carried out by circumventing controls in violation of its usage policy [Risk Report: August 2026, Section 5.1.1.1 Introduction], and adds that many laboratories distil their own models to create smaller, cheaper versions [Risk Report: August 2026, Section 5.1.1.1 Introduction]. The same report states that Anthropic’s terms of service do not permit others to use its tools to develop competing frontier models [Risk Report: August 2026, Claim 5.3.2: Rogue internal deployment and self-exfiltration are both likely to be mitiga…], and that distilling its models violates its usage policy [Risk Report: August 2026, Section 5.1 Acceleration dynamics]. We hold the full terms of no provider, no text on the terms of Google, DeepSeek, or Microsoft, and no text of a licence of a model with published weights. Lecture 9.7 treats the terms of training data in general.

**Statements of origin.** The statements of developers about the origin of their data differ in detail. OpenAI’s system card of GPT-5 lists public information from the internet, information from partners, and information that users, trainers, and researchers provide or generate [GPT-5 System Card, Section 2 Model Data and Training]. This passage does not mention outputs of models (GPT-5 System Card). Microsoft describes MAI-Thinking-1 as trained without distillation from third-party models [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 7 Conclusion and Future Directions]. Anthropic’s system card of Claude Mythos Preview lists synthetic data generated by other models [System Card: Claude Mythos Preview, Section 1.1.1 Training data and process] among the training data and does not say which models. Google’s model card of Gemini 3 Pro lists AI-generated synthetic data [Gemini 3 Pro Model Card, Model Data] in the same way.

**Protective measures.** OpenAI and Anthropic both describe measures against the extraction of hidden reasoning. OpenAI writes that it trains its models not to disclose hidden reasoning [GPT-6.3 Astra System Card, Section 2.2.5 Distillation Mitigations], uses classifiers that look for attempts at extraction [GPT-6.3 Astra System Card, Section 2.2.5 Distillation Mitigations], and may restrict or ban accounts [GPT-6.3 Astra System Card, Section 2.2.5 Distillation Mitigations]. Anthropic writes that summarising the reasoning made the transcripts much less informative for distillers [Strengthening our defenses against distillation attacks, Simple defenses are not enough]: in its own test, a model trained on full transcripts reached 80.4% on SWE-bench Verified, and on summarised ones 71.8% [Strengthening our defenses against distillation attacks, Simple defenses are not enough]. The model trained in this test was itself a pretrained Claude model, and its score without the transcripts is not given. By the company’s own account, the measure did not end the extraction, which continued by other methods [Strengthening our defenses against distillation attacks, Simple defenses are not enough]. On its most capable generally available models, it writes, later classifiers recognise every technique that its report of September 2026 had described [Strengthening our defenses against distillation attacks, How well our new methods work]. Anthropic bans accounts after repeated and persistent attempts [Strengthening our defenses against distillation attacks, Our new methods]. It also states that some developers had to adapt their software [Strengthening our defenses against distillation attacks, How well our new methods work], that the classifiers wrongly flag or block harmless requests in fewer than 0.1% of cases [Strengthening our defenses against distillation attacks, How well our new methods work], and that users pay for these blocked requests [Strengthening our defenses against distillation attacks, How well our new methods work]. OpenAI reports that such attacks had low average success rates [GPT-6.3 Astra System Card, Table 13: We report attack success rates for one attacker model on GPT-6.3 Astra and aver…] in its own tests, but that a strong internal attacker model still had some successes [GPT-6.3 Astra System Card, Table 13: We report attack success rates for one attacker model on GPT-6.3 Astra and aver…] against its protection. Both providers give as a reason that a model trained in this way may lack the safeguards of the original. Anthropic’s risk report adds that such measures are also in its interest as a company [Risk Report: August 2026, Section 5.1 Acceleration dynamics], though less so for distillation [Risk Report: August 2026, Section 5.1.1.1 Introduction]. Both describe campaigns of extraction, and Anthropic names the companies that it accuses. We hold only the accounts of the two providers and therefore do not repeat the names. This lecture was drafted with a model of Anthropic.

**To remember.** Before a student is trained on the outputs of another provider’s model, read that provider’s terms, and record where the training text came from. Text from the web may already contain such outputs.

## 6. When a small model pays

**In short.** In the running example, a request costs about a fifth as much on the small model as on the large one. Making the small model from random weights with the teacher costs about 224,000 GPU-hours and is repaid after about a billion requests, if the small model answers every request alone. Other ways of making a new model lead to between 0.3 and 1.9 billion requests. If some requests have to go back to the large model, or if traffic is so low that whole GPUs stand idle, repayment takes much longer. All prices are lower bounds from the model of a step, and the making may cost more than twice our estimate. The numbers of requests are therefore estimates of the order of magnitude, and not bounds.

The question of this section is an investment calculation. Making a small model costs computation once, and each request that it answers in place of the large one saves computation. The model has paid when the savings equal the cost of making, and it has to reach this point before it is replaced by a newer one.

### The price of a request on each model

Lecture 7.1 §2 calculated the price of the example request on the large model: in a full replica, it costs about 0.9 GPU-seconds, of which 60% is due to the prompt. The same method applies to the small model.

We give the small model the layers and heads of Llama 3 8B: 32 layers [Grattafiori et al. 2024, Table 3] with 8 heads for keys and values [Grattafiori et al. 2024, Table 3]. Its cache needs 131,072 bytes for each token, two fifths of the large model’s. On one H100, the request costs about 0.17 GPU-seconds. This is about a fifth of the price on the large model.

> **Calculation.** One request on the 8B model, one H100: Prompt: 3,840 × 16 GFLOP ÷ 989 TFLOP/s = 62 ms; Cache of a context: 4,096 × 131,072 bytes = 0.54 GB, so (80 − 16) ÷ 0.537 = 119 requests fit; Step: weights 4.8 ms + caches 19.1 ms = 23.8 ms; Answer: 511 × 23.8 ms ÷ 119 = 102 ms; Together 0.165 GPU-seconds

> **Calculation.** Saving for each request: Large model: 4 × 227 ms = 0.908 GPU-seconds, small: 0.165; Ratio 5.5, saving 0.743; With mixed steps: 0.82 and 0.15, ratio 5.4

The ratio of the prices, 5.5, is smaller than the ratio of the parameters, 8.75. The prompt is cheaper by the full factor of 8.75, because its price is proportional to the number of parameters. The answer is only 3.6 times cheaper. More than half of each step is spent reading caches, and the cache for each token shrinks only by a factor of 2.5. The prices are lower bounds. Lecture 7.1 §2 reports two published cases in which measured steps for few requests took about five times the bound, and the box at the end of this section shows how a fixed additional time changes the comparison.

**To remember.** The small model of the example answers a request at about a fifth of the price. The saving is smaller than the ratio of parameters because the cache shrinks less than the weights.

### The cost of making it, and the repayment

The saving for each request is about 0.74 GPU-seconds. Making the small model costs the GPU-hours of §3 or §4, depending on the way.

With the student from random weights, the teacher, and 1.7 trillion tokens, the making is repaid after about 1.1 billion requests. At 100 requests a second, on fully used GPUs, this is about four months.

> **Calculation.** Requests until the making is repaid: 224,413 GPU-hours × 3,600 = 808 million GPU-seconds; ÷ 0.743 = 1.09 billion requests

The ways of making differ by a factor of more than a hundred:

| Way of making the 8B model                                     |          GPU-hours | Requests until repaid | At 100 requests a second |
|:---------------------------------------------------------------|-------------------:|----------------------:|-------------------------:|
| random weights, with the teacher, 1.7 trillion tokens          |            224,000 |           1.1 billion |                 126 days |
| random weights, no teacher, 1.7 trillion tokens                |             57,000 |           280 million |                  32 days |
| cut from the teacher, with the teacher, 1 to 3 trillion tokens | 132,000 to 396,000 |    0.6 to 1.9 billion |           74 to 222 days |
| an existing small model, continued as in Qwen3’s report        |              1,800 |             9 million |                    1 day |
| an existing small model, used as it is                         |                  0 |                     0 |                        0 |

The third row uses the 1 to 3 trillion tokens of the models that Mistral cut from 24 to between 14 and 3 billion parameters (§4). The report does not divide these tokens by size, and our estimate leaves out the larger intermediate models of a cut in stages. No other source that we read has a cut nearly as large as the one from 70 to 8 billion. With so many tokens, the cut model is not clearly cheaper to make than one from random weights, though it may be better after the same number of tokens (§4). If 94 billion tokens were enough, as for the cut from 8 to 4.5 billion parameters in §4, the making would cost 12,000 GPU-hours and be repaid after 60 million requests. No source shows this for a cut to a ninth. The fourth uses the GPU-hours of the on-policy step in §2. The report names neither the type of the GPUs nor whether the teacher’s reading is included.

> **Calculation.** A cut model on 1 to 3 trillion tokens: 188 billion operations × 1 trillion ÷ (1.42 × 10¹⁸ an hour) = 132,000 GPU-hours, and three times as much for 3 trillion; 132,000 × 3,600 ÷ 0.743 = 0.64 billion requests; For 3 trillion tokens: 1.9 billion

The rows are not equivalent, because the models would not answer equally well. The second row is the comparison that §5 found missing from the reports: whether the teacher, at four times the cost, gives a small model that is enough better.

**To remember.** Requests until repaid = GPU-hours of making × 3,600 ÷ saving per request. An existing small model is the cheapest start. A cut from the large model saves much only if it needs far fewer tokens than a new model, which has not been shown for a cut to a ninth.

### Requests that the small model cannot answer

A small model rarely answers every request well. Many deployments let it try first and send a request on to the large model if the answer seems unreliable, a cascade. The requests that go on are paid twice.

If one request in five goes on, repayment takes about 1.4 billion requests in place of 1.1 billion. At half, it takes about 2.8 billion. If more than 82% go on, the pair is more expensive than the large model alone. This share and the numbers of requests follow from the prices and are estimates as well.

> **Calculation.** One request in five goes to both models: Pair: 0.165 + 0.2 × 0.908 = 0.346 GPU-seconds; Saving: 0.908 − 0.346 = 0.562; 808 million ÷ 0.562 = 1.44 billion requests; No saving is left at 1 − 0.165 ÷ 0.908 = 82%

This is where the teacher can pay for itself. A better student sends fewer requests on. Against the student without a teacher, the teacher’s 167,000 GPU-hours have to save ten requests in a hundred from going on, over about 6.6 billion requests. Whether a teacher achieves this on a given task is an empirical question, and none of the reports that we read measured it.

> **Calculation.** What the teacher has to achieve: Its cost: 224,413 − 57,297 = 167,116 GPU-hours; Ten requests in a hundred fewer on the large model: 0.1 × 0.908 = 0.091 GPU-seconds for each request; 602 million ÷ 0.091 = 6.6 billion requests

Figure 3 shows the cost over the requests answered for the large model alone and for the pair.

**Figure 3.** GPU-hours over requests answered, for the large model alone (grey) and for the small model with the large one behind it (green). The pair starts with the cost of making and grows more slowly. Where the lines cross, the making is repaid (ochre). *Try:* raise the share of requests that go on to the large model, and choose another way of making the small model. *Simplified:* fully used GPUs, the prices of a request from the model of a step, which are lower bounds, and the making at 40% of the peak. The point of repayment is therefore an estimate.

**To remember.** Every request that goes on to the large model costs both prices. If more than about 80% of requests go on in the example, the pair never pays.

### Whole GPUs and low traffic

The calculation so far assumes that every GPU is fully used, by these requests or by other work. A service with its own GPUs pays for whole GPUs, and the large model needs four at a time. The saving is then the number of GPUs that need not be reserved.

At 100 requests a second, the large model needs 92 GPUs and the small one 17, and the making is repaid after about four months.

> **Calculation.** Whole GPUs at 100 requests a second: Large: 100 ÷ 4.41 a second = 23 replicas, or 92 GPUs; Small: 100 ÷ 6.08 = 17 GPUs; Saved 75, so 224,413 ÷ 75 ÷ 24 = 125 days

| Requests a second | GPUs, large alone | GPUs, small alone | Days until repaid | Days, one in five goes on |
|------------------:|------------------:|------------------:|------------------:|--------------------------:|
|                 1 |                 4 |                 1 |             3,117 |                     never |
|                10 |                12 |                 2 |               935 |                     1,558 |
|               100 |                92 |                17 |               125 |                       170 |
|             1,000 |               908 |               165 |                13 |                        17 |

At one request a second, three GPUs of the four are saved, and the making takes more than eight years to repay. If one request in five must still reach the large model, a full replica is still needed and nothing is saved. A small model made from random weights with a teacher therefore pays only for large and steady traffic. An existing small model needs much less: with the 1,800 GPU-hours of the fourth row, repayment at one request a second would take about 25 days, if these hours are counted as hours of an H100 and the small model answers every request alone.

**To remember.** With reserved GPUs, the saving is counted in whole GPUs. In the example, a small model made from random weights with a teacher needs more than eight years to repay at one request a second, and never repays if one request in five goes on.

### The assumptions, and what they do

The repayment above rests on the following assumptions. Each is named with the direction in which it moves the result.

1.  **Prices from the model of a step.** They are lower bounds for both models. The difference of two lower bounds is not itself a lower bound, so the saving may be larger or smaller, and the repayment is an estimate and not a bound. With 25 ms added to each step, the saving grows (box below).
2.  **Prompts are computed in full.** If both models reuse cached prompts, only the answers are paid. The saving then falls to about 0.26 GPU-seconds, and repayment takes about three times as many requests.
3.  **40% of the peak in training.** A large dense model has reached it, but the one published distillation that we could compare did not (§3). With the ratio of that run, the making costs 2.3 times as much, and repayment takes about 2.5 billion requests.
4.  **Equal quality.** The table assumes that the small model is good enough for the requests that it keeps. The share that goes on measures this assumption.
5.  **No cost of development.** Failed runs, evaluation, and staff are not counted, and neither is the check that decides which requests go on. All of these delay repayment.
6.  **The teacher exists.** Its own training is not charged to the student (box in §3).
7.  **The small model lives long enough.** If it is replaced after six months, only the requests of six months count.

**To remember.** Before deciding, recompute the repayment with your own prices, your own share of requests that go on, and the expected life of the model. In the example, 25 ms more for each step reduce the number of requests by a quarter, and half of the requests going on multiplies it by 2.6.

With an additional time for each step

Lecture 7.1 §2 compares the bound with measured steps, which take longer. Some of the additional time does not depend on the size of the model, such as launching operations and scheduling. If 25 ms are added to each step of both models, both prices rise. The large model loses more, because its 134 requests share 100 GPU-milliseconds of additional time in each step (four GPUs × 25 ms), against 25 for the 119 requests of the small one. The ratio becomes 4.7, and the saving grows from 0.74 to about 1 GPU-second. The making is then repaid after about 0.79 billion requests in place of 1.1 billion, and no saving is left if more than 79% of the requests go on. The assumption of the same 25 ms for both models is ours, and no source shows it. It illustrates the direction, not the size, of the effect.

> **Calculation.** The same with 25 ms more for each step: Large: 0.544 + 4 × 511 × 48.9 ms ÷ 134 = 1.29 GPU-seconds; Small: 0.062 + 511 × 48.8 ms ÷ 119 = 0.27 GPU-seconds; Additional time in one step: 4 GPUs × 25 ms = 100 GPU-milliseconds for 134 requests, and 25 for 119; Ratio 4.7, repaid after 0.79 billion requests; No saving is left at 1 − 0.272 ÷ 1.289 = 79%

**To remember.** If both models need the same additional time for each step, the saving rises, because the large model pays for this time on four GPUs.

A cheaper token and a dearer task

A small model offered as a service is cheaper per token. It may need more tokens for the same task. A study by Microsoft on routing between commercial models measured the cost of solving software issues of SWE-bench Verified. Claude Haiku 4.5 solved 69.4% at a saving of 11.7% of the total cost against Claude Sonnet 4.6, with a 95% interval from −6.3% to 26.5% [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G.1 Statistical Significance on SWE-Bench Verified], although its price per output token is a third of Sonnet’s. GPT-5.4-mini, at a similar price per output token, solved the same share at a saving of 78.6% (74.3% to 82.1%) [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G.1 Statistical Significance on SWE-Bench Verified]. Both small models solved fewer issues than Sonnet, which solved 74.2%. For each solved issue, the saving is therefore smaller: 6% with Haiku and 77% with GPT-5.4-mini. The study does not say how the small models were made. On two other tests of programming, Haiku saved 73% and 63% [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G.2 Generalization Across Coding Benchmarks], and GPT-5.4-mini 86% on both [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G.2 Generalization Across Coding Benchmarks]. These, too, are savings of the total cost, and not for each solved task. Both small models also solved fewer tasks than Sonnet there, and on one of the two tests Haiku solved the fewest [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G.2 Generalization Across Coding Benchmarks]. The results also depend on one harness and on prices at one date, and they show nothing about which provider’s small models are generally cheaper.

> **Calculation.** Saving for each solved issue: Issues solved, relative to Sonnet: 69.4 ÷ 74.2 = 0.935; Haiku: 1 − (1 − 0.117) ÷ 0.935 = 6%; GPT-5.4-mini: 1 − (1 − 0.786) ÷ 0.935 = 77%

**To remember.** Compare small models by the price of a solved task. The price per token omits the number of tokens.

## 7. Summary

- **What the student learns.** The text names one next word. The teacher’s probabilities also say which other words would have been good. With unlimited text a student could learn the same, so the teacher saves data, and the student also copies the teacher’s errors (§1).
- **Direction of the divergence.** The forward direction punishes good words that the student leaves out, the reverse direction bad words that it proposes. The difference matters only for a student that cannot copy its teacher. No direction was best for all tasks in the studies cited (§1).
- **Temperature.** Softening gives unlikely words more weight. In two studies of pretraining, high temperatures were worse. One found 1 to be best, and the other little difference up to 2 (§1).
- **Whose text.** Only text written by the student shows it how to continue after its own mistakes. In the comparisons that we read, on-policy distillation did at least as well as training on the teacher’s text, and in one report by the developer better than reinforcement learning at a tenth of the GPU-hours, without the teacher’s cost counted (§2).
- **Size of the student.** In one study, a student of 4 billion parameters closed 39% of the distance to its teacher, and students of equal size 97% (§2).
- **Cost of the teacher.** Relative to the training of the students, it is the teacher’s size divided by three times the size of all students. For one small student it can exceed the training (§3).
- **Pruning.** The inherited weights and the teacher both help, with shares that depend on the test. Fewer layers can be faster than narrower layers at the same number of parameters (§4).
- **Published evidence.** Most results come from the developers. Some compare with the same student without the teacher, at equal tokens. None of a released model does so at equal computation (§5).
- **Repayment.** Requests until repaid = cost of making ÷ saving per request. In the example, about 1.1 billion requests for random weights with a teacher, 0.3 billion without one, and 0.6 to 1.9 billion for a cut model trained on 1 to 3 trillion tokens. Requests that go on to the large model and GPUs that stand idle at low traffic lengthen it. The prices are lower bounds, but the number of requests is an estimate that can err in both directions (§6).

## 8. Open questions

- **The teacher at equal computation.** How much does a released small model gain from its teacher when the student without a teacher receives the same computation, with the teacher’s reading counted? No report that we read gives this.
- **The share that goes on.** By how much does a better teacher reduce the share of requests that a small model must pass on? This number decides whether the teacher pays (§6), and we found no measurement.
- **Sampled token or whole vocabulary.** Developers disagree on which works better in on-policy distillation. The one controlled comparison that we read stops at 32 tokens of the vocabulary and concerns the merging of specialists, not small students (§1).
- **Large cuts.** How many tokens does a student need that is cut to a ninth of its teacher, as in the example? The studies that compare several versions cut to a half or a quarter. Mistral reached an eighth in stages, with trillions of tokens and without a comparison of different numbers of them (§4).
- **What a small model loses.** Tests on several steps and on tools showed larger losses than tests of knowledge (§4). Which abilities are lost first by a small student, and which tests reveal it?

## 9. Check yourself

**Explain.**

1.  In the example of §1, the text lowers the score of “cup” by as much as the score of “bowl”. Why, and what does the teacher’s push add?
2.  A teacher gives 0.98 to one word at almost every position of a corpus. What does a student gain from its full list of probabilities, compared with its text?

**Estimate.**

3.  A teacher gives three words 0.7, 0.2, and 0.1. A student gives 0.7, 0.02, and 0.28. Compute the forward and the reverse divergence. Which word dominates each?
4.  A dense teacher with 32 billion parameters serves three students with 1, 3, and 8 billion parameters, all trained on the same tokens. What share does the teacher’s reading add to the training of the family, and how much would it add for the smallest student alone?
5.  A service expects 300 million requests a year. Making its small model costs 60,000 GPU-hours, and the prices of a request are those of the running example. How long does repayment take? How long if 30% of requests go on to the large model?

**Diagnose.**

6.  A report states that its distilled model with 2 billion parameters scores six points more than the model of another developer of the same size. Name three things that could explain the difference apart from the teacher.
7.  A pruned model has half the parameters of its parent but answers requests in a full batch only a little faster. What would you check first?

**Decide.**

8.  A team serves five requests a second on eight reserved GPUs with the large model of the example. Should it make its own small model with a teacher, try an existing small model first, or keep the large model? State the numbers that you need.

Answers

1.  The text says only that “glass” came. Every other word is lowered in proportion to the student’s probability, and both have 0.05. The teacher’s push raises “cup” by 0.25 because the teacher gives it 0.30: the teacher says that a cup was nearly as good.
2.  Almost nothing. Where the teacher is nearly certain, its list says little more than its most likely word, and its text would serve as well. The list helps where several words are possible (§1).
3.  Forward: 0.2 × ln(0.2 ÷ 0.02) = 0.46, 0.1 × ln(0.1 ÷ 0.28) = −0.10, together 0.36. The second word, which the student misses, dominates. Reverse: 0.02 × ln(0.02 ÷ 0.2) = −0.05, 0.28 × ln(0.28 ÷ 0.1) = 0.29, together 0.24. The third word, which the student gives too much, dominates.
4.  32 ÷ (3 × 12) = 0.89, so the teacher adds 89% to the training of the family. For the smallest student alone, 32 ÷ 3 = 10.7 times its training (§3).
5.  60,000 × 3,600 ÷ 0.743 = 291 million requests, about a year. With 30% going on, the saving is 0.7 × 0.908 − 0.165 = 0.47 GPU-seconds, and repayment takes 459 million requests, about a year and a half. Both results are estimates (§6).
6.  Different data, a different number of tokens, a different design (for example, a start cut from a larger model), and different tests or prompts. Only a comparison with the same student without the teacher isolates the teacher (§5).
7.  The cache for each token. If the cut kept all layers and attention heads, the reading of caches in each step did not shrink, and in a full batch this reading takes much of the time (§4).
8.  At five requests a second, the large model needs two replicas, eight GPUs, and the small model one. Seven GPUs are saved, and by our estimate 224,000 GPU-hours take about 1,300 days to repay, before any request goes on to the large model. An existing small model costs nothing to make and should be tested first. The numbers needed are the share of requests that it must pass on, its price per solved task, and how long the model will be used (§6).

## 10. Limits of the evidence

Most results in this lecture were measured by the developers of the methods or models. Exceptions are, among others, the comparison of offline and on-policy students (§2) and the two studies of the temperature (§1), which do not present a model for release. The two studies of the temperature used students of about 2 billion parameters or fewer. Comparisons at equal tokens leave the teacher’s work uncounted, and the one ablation that tries to balance it does so incompletely (§4). Results on merging models of equal size, which Lecture 6.3 §8 treats, do not transfer to small students. Statements of providers about their small models are short and are not complete descriptions. On learning from other companies’ models, we hold the texts of only some providers and no full terms of use.

Our own calculations rest on the model of a step from Lecture 7.1 §2 and on 40% of the peak in training. Both are named in §6, together with the direction in which each moves the result. The token example uses invented probabilities and only illustrates the mechanism.

Evidence for the main claims

| Claim                                                             | Source                        | Measured by                        | Baseline                                                              |
|:------------------------------------------------------------------|:------------------------------|:-----------------------------------|:----------------------------------------------------------------------|
| High temperatures worse in pretraining                            | Busbridge et al., Peng et al. | the authors                        | other temperatures                                                    |
| Forward direction better in pretraining                           | Busbridge et al., Minitron    | the authors                        | other losses, same student                                            |
| Best direction depends on the task                                | Agarwal et al.                | the authors                        | other losses, same student                                            |
| On-policy better than reinforcement learning                      | Qwen3 report                  | developer                          | same 8B student with reinforcement learning                           |
| On-policy as good as offline in the trained domain                | Adhikari et al.               | University of Edinburgh and Cohere | same student, trained on the teacher’s text without its probabilities |
| Teacher’s text better than reinforcement learning at 32B          | DeepSeek-R1 report            | developer                          | same base model                                                       |
| Inherited weights and teacher both help                           | Minitron, Tang et al.         | developers of the method           | same student, other start or loss                                     |
| Fewer layers faster than narrower layers                          | Sreenivas et al.              | NVIDIA                             | two cuts of the same parent                                           |
| Distilled 2B better at equal tokens                               | Gemma 2 report                | developer                          | same student without teacher                                          |
| Repayment after 0.3 to 1.9 billion requests for a new small model | our estimate                  | not measured                       | the large model alone                                                 |

**To remember.** The mechanism of §1 is general. The size of the gains, and whether they repay their cost, rest on few comparisons, mostly by developers, and on our own estimates with lower bounds.

## Further reading

- Hinton, Vinyals, and Dean, “Distilling the Knowledge in a Neural Network” (Hinton et al. 2015): soft targets and the temperature in a few pages.
- Agarwal et al., “On-Policy Distillation of Language Models” (Agarwal et al. 2023), section 3: the losses and the texts in one framework.
- Busbridge et al., “Distillation Scaling Laws” (Busbridge et al. 2025), section 5: when distillation is worth its computation.
- Muralidharan et al. (Muralidharan et al. 2024) and Sreenivas et al. (Sreenivas et al. 2024): pruning with its ablations.

## References

- Adhikari et al. 2026. Recovery, Transfer and Forgetting with On-Policy Distillation. https://arxiv.org/abs/2612.13544
- Agarwal et al. 2023. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. https://arxiv.org/abs/2306.13649
- Busbridge et al. 2025. Distillation Scaling Laws. https://arxiv.org/abs/2502.08606
- Claude Haiku 4.5 System Card. System Card: Claude Haiku 4.5. https://assets.anthropic.com/m/99128ddd009bdcb/Claude-Haiku-4-5-System-Card.pdf
- Comanici et al. 2025. Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities. https://arxiv.org/abs/2507.06261
- DeepSeek-AI 2025 (DeepSeek-R1). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. https://arxiv.org/abs/2501.12948
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- Gemini 3 Pro Model Card. Gemini 3 Pro Model Card. https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-Pro-Model-Card.pdf
- Gemma Team 2025. Gemma 3 Technical Report. https://arxiv.org/abs/2503.19786
- GPT-5 System Card. GPT-5 System Card. https://cdn.openai.com/gpt-5-system-card.pdf
- GPT-6.3 Astra System Card. GPT-6.3 Astra System Card. https://deploymentsafety.openai.com/gpt-6-3-astra
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hinton et al. 2015. Distilling the Knowledge in a Neural Network. https://arxiv.org/abs/1503.02531
- HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous. HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous LLM Pools. https://aclanthology.org/2026.emnlp-industry.82.pdf
- Introducing Inkling 2 Mini. Introducing Inkling 2 Mini. https://thinkingmachines.ai/news/inkling-2-mini/
- Jin et al. 2026b. Entropy-Aware On-Policy Distillation of Language Models. https://arxiv.org/abs/2603.07079
- Lasby et al. 2025. REAP the Experts: Why Pruning Prevails for One-Shot MoE compression. https://arxiv.org/abs/2510.13999
- Liu et al. 2026i. Ministral 3. https://arxiv.org/abs/2601.08584
- Longpre et al. 2023. The Data Provenance Initiative: A Large Scale Audit of Dataset Licensing &amp; Attribution in AI. https://arxiv.org/abs/2310.16787
- MAI Code 2 and MAI Code 2 Flash. MAI Code 2 and MAI Code 2 Flash. https://microsoft.ai/pdf/MAI-Code-2-And-MAI-Code-2-Flash-Model-Card.pdf?v=3
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Meta 2024, Llama 3.2 announcement. Llama 3.2: Revolutionizing edge AI and vision with open, customizable models. https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/
- Muralidharan et al. 2024. Compact Language Models via Pruning and Knowledge Distillation. https://arxiv.org/abs/2407.14679
- NVIDIA et al. 2025c. NVIDIA Nemotron Nano 2: An Accurate and Efficient Hybrid Mamba-Transformer Reasoning Model. https://arxiv.org/abs/2508.14444
- NVIDIA et al. 2026b. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning. https://arxiv.org/abs/2606.15007
- NVIDIA et al. 2026c. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI. https://arxiv.org/abs/2610.38095
- NVIDIA/Model-Optimizer: examples/pruning/minitron/NVIDIA-Nem. NVIDIA/Model-Optimizer: examples/pruning/minitron/NVIDIA-Nemotron-Nano-9B-v2/README.md. https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/pruning/minitron/NVIDIA-Nemotron-Nano-9B-v2/README.md
- Panferov et al. 2026b. Apertus LLM Family Expansion via Distillation and Quantization. https://arxiv.org/abs/2605.29128
- Peng et al. 2024b. Pre-training Distillation for Large Language Models: A Design Space Exploration. https://arxiv.org/abs/2410.16215
- Risk Report: August 2026. Risk Report: August 2026. https://assets.claude.com/f61d49fa5596956a5dec75fea0e973bf6a6a8378.pdf
- Sreenivas et al. 2024. LLM Pruning and Distillation in Practice: The Minitron Approach. https://arxiv.org/abs/2408.11796
- Strengthening our defenses against distillation attacks. Strengthening our defenses against distillation attacks. https://www.anthropic.com/news/distillation-defenses
- System Card: Claude Mythos Preview. System Card: Claude Mythos Preview. https://www.anthropic.com/document/claude-mythos-preview-system-card
- Tang et al. 2026. SlimQwen: Exploring the Pruning and Distillation in Large MoE Model Pre-training. https://arxiv.org/abs/2605.08738
- Team et al. 2024a. Gemma 2: Improving Open Language Models at a Practical Size. https://arxiv.org/abs/2408.00118
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Yang et al. 2025a. Qwen3 Technical Report. https://arxiv.org/abs/2505.09388
- Zhong et al. 2026. Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation. https://arxiv.org/abs/2612.36522
