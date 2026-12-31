# Preference optimisation

Source: https://xserban.github.io/folia/frontier-systems/posts/f6-2-preference-optimization/ · Version 0.21 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Lambert et al. 2024a, Table 15], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a model learns from comparisons of two answers. It follows one pair through a reward model and through direct preference optimisation (DPO), compares the later methods and their cost, and shows what a model adopts from the preferences beyond what was intended. The lecture builds on 6.0 (demonstrations) and on 1.1 §3 (memory of the training state).*

## Introduction

Supervised fine-tuning shows a model one good answer to each request. The model imitates this answer, and the training contains no statement about any other (see Lecture 6.0 §3). Two questions therefore remain open. Among several correct answers, which one do people prefer? And which of the answers that the model gives today should it stop giving?

A comparison of two answers contains this information. It states that, for this request, the first answer is better than the second. *Preference optimisation* is the training of a model on such comparisons. It usually follows fine-tuning on demonstrations. In some pipelines it comes before reinforcement learning with checked results, the subject of Lecture 6.3, and in others after it.

The lecture asks four questions. What does a pair of answers tell a model that a demonstration does not? How can a model learn from pairs, either through a second model that assigns scores or directly? What does it cost? And what does the model adopt from the preferences that nobody intended, such as length, flattery, or needless refusal?

**Two running examples.** The small one is again the question “What is 12 × 7?” with the answer “It is 84.” Here it has two competitors, a correct but long-winded answer and a wrong one. The large one is the model with 70 billion parameters from Part 1, trained as the Allen Institute for AI trained Tülu 3 70B in 2024. After fine-tuning, that model learned from 334,302 pairs [Lambert et al. 2024a, Table 15], for 19 hours on 64 H100 GPUs [Lambert et al. 2024a, Section 5.4 Preference Tuning Recipe and Analyses, ‘5.4.1 Hyperparameter and Algorithm De…].

**Outline.** The background explains the policy and the KL divergence. §1 compares one demonstration with one pair. §2 describes the route through a reward model, and §3 direct preference optimisation (DPO), which does without one. §4 discusses the methods that followed, and §5 memory and compute. In §6 the comparisons come from models instead of people. §7 shows what happens when a learned reward is optimised too far, and §8 how preferences shape behaviour. A summary, open questions, and exercises follow (§9 to §11), and §12 discusses how far the results can be trusted.

**To remember.** A demonstration says “answer like this”. A comparison says “rather this than that”.

## Background: the policy and the KL divergence

**The policy.** A language model assigns a probability to every possible answer to a prompt. It is the product of the probabilities of the answer’s tokens. Seen in this way, the model is called a policy, written $\pi(y \mid x)$: the probability of the answer $y$ to the prompt $x$. Training on preferences changes these probabilities. The model before this training is kept for comparison and is called the *reference*, $\pi_{\mathrm{ref}}$.

In the small example the model can give only three answers. The probabilities are invented.

| Answer to “What is 12 × 7?”                                                 | Probability |
|:----------------------------------------------------------------------------|------------:|
| A: “It is 84.”                                                              |        0.20 |
| B: “Great question! To find 12 × 7, we add 12 seven times, which gives 84.” |        0.30 |
| C: “It is 74.”                                                              |        0.50 |

A real model spreads its probability over an enormous number of answers, and each of them has a very small one.

The model computes such probabilities from numbers called *logits*. The larger the logit of an answer relative to the others, the larger its probability. If one logit rises by 0.5 and the others stay, that answer’s probability is multiplied by $e^{0.5} \approx 1.65$ relative to every other. In a real model the logits belong to single tokens. In our example we give one to each whole answer.

**The KL divergence.** To describe how far a policy has moved from its reference, one number is commonly used, the KL divergence. For each answer it takes the logarithm of the new probability divided by the reference probability, and averages it over the answers that the new policy gives. It is zero if the two agree on every answer, and otherwise positive. The order matters: an average over the answers of the reference would generally give another number. Its unit is the *nat*, because the logarithm is the natural one.

**From a number to a probability.** The *logistic function* $1/(1 + e^{-z})$ turns any number $z$ into a probability. It gives 0.5 for $z = 0$, values near 1 for large positive numbers, and values near 0 for large negative ones. In this lecture $z$ is always a difference between two answers.

**To remember.** The policy is the model regarded as a distribution over answers. The KL divergence measures how far this distribution has moved from the reference.

## 1. What a comparison adds

**In short.** A demonstration raises one answer, and the others together lose what it gains, whichever they are. A pair raises one answer relative to another that it names, and both can still become less probable (§3). It says nothing about answers outside the pair. The comparisons come from people, from other models, or from a rule, and whatever their source prefers becomes the target of the training.

### One demonstration and one pair

**The demonstration.** Answer A is shown as the example, and the model takes one step that makes it more probable. For easy arithmetic, the learning rate is 1 and acts directly on the logits. The probability of A rises from 0.20 to 0.46. The long-winded answer B falls from 0.30 to 0.23, and the wrong answer C from 0.50 to 0.31. The step does not distinguish between B and C. It lowers the logit of each in proportion to its probability, so here both fall, and the more probable one falls more.

> **Calculation.** One step on the demonstration, learning rate 1: Gradient of the loss for each answer’s logit: its probability, less 1 for the demonstrated answer; Changes of the logits: +0.80, −0.30, −0.50; 0.20 × e^0.80 = 0.445, 0.30 × e^−0.30 = 0.222, 0.50 × e^−0.50 = 0.303, sum 0.971; Divided by the sum: 0.46, 0.23, 0.31

**The pair.** Now the model is told that A is better than B. One step of DPO, calculated in §3, raises A to 0.33 and lowers B to 0.18. The wrong answer C stays at 0.49, almost where it was after this one step.

Figure 1 shows both steps. They carry different information.

- **The demonstration** contains the correct answer. It helps against the wrong answer C, which is the greater fault here. It cannot express that B, although correct, is less desirable than A.
- **The pair** names the answer to be avoided. If B is what the model often says, the pair acts exactly there. It contains no information about C, however, which remains the most probable answer.

**Figure 1.** Probabilities of three answers before (outline) and after (filled) one training step. A demonstration of A lowers both other answers. The pair “A is better than B” lowers B and leaves the wrong answer C almost unchanged. *Try:* choose “Both fall” and explain why the loss of the pair is lower there than after the step, although A has become less probable. *Simplified:* only three answers exist, their probabilities are invented, and the step acts directly on their logits.

This simple model shares one property with real training: only answers in the data have a direct effect. It omits another, since in a real model all answers depend on the same weights. A pair about multiplication then also changes the answers to other questions, which is the purpose of the training and the origin of its side effects (§8).

**To remember.** A pair states which answer the model should avoid. It contains no information about an error that occurs in neither answer.

### Where the pairs come from

A comparison requires a prompt, at least two answers, and a judgement. In a typical arrangement of 2024, the answers come from several models, among them the model that is being trained.

**People as judges.** For Llama 3, Meta’s annotators saw two answers from two different models and stated how strongly they preferred the better one, in four levels [Grattafiori et al. 2024, Section 4.2 Post-training Data, ‘4.2.1 Preference Data’]. They could then improve it, so that some prompts had three ranked answers. Pairs with similar answers were discarded [Grattafiori et al. 2024, Section 4.2 Post-training Data, ‘4.2.1 Preference Data’].

**Models as judges.** For Tülu 3, four models drawn from a pool answered each prompt, and GPT-4o rated each answer from 1 to 5 for helpfulness, following of instructions, honesty, and truthfulness [Lambert et al. 2024a, Section 5.2 Tülu 3 Preference Data, ‘5.2.1 From Prompts to Preference Data’]. The answer with the highest mean became the preferred one, and one of those with a lower mean, chosen at random, the other (Lambert et al. 2024a).

People do not agree on every pair. In OpenAI’s study InstructGPT, those who produced the training labels agreed with each other in about 73% of cases [Ouyang et al. 2022, Section 3.4 Human data collection]. A part of the disagreement is error, and another part is a genuine difference of opinion, which no larger data set removes. The authors state that they aligned the model to the preferences of a specific group of people, and not to a broader notion of human values [Ouyang et al. 2022, Section 1 Introduction]. The same caution applies when a model is the judge, because its judgement was itself learned from somewhere.

**To remember.** A preference data set records the taste of its judges on its prompts. Ask who compared, by which criteria, and among which answers.

### When imitation no longer helps

A demonstration can teach only as much as it contains. With a pair, the *difference* between the answers can point in a useful direction even where the imitation of the better one has no further effect.

The team of Olmo 3 observed such a case with a model of 7 billion parameters that had been fine-tuned on reasoning. Its average over ten evaluations was 70.3. Further fine-tuning on answers written by Qwen3 32B lowered the average to 64.5, whereas DPO that preferred these same answers to those of the much weaker Qwen3 0.6B raised it to 72.9 [Olmo Team 2025 (Olmo 3), Table 21]. Qwen3 32B itself scored 83.2 on these evaluations, so the source of the answers was not simply a weaker model. The gain of DPO lies in mathematics, code, and logic. The following of instructions fell from 79.7 to 75.2, and two other evaluations also fell slightly.

The authors conjecture that the answers were weaker than the examples on which the model had already been fine-tuned, and therefore no longer useful to imitate [Olmo Team 2025 (Olmo 3), Section 4.5 Key Findings, ‘DPO yields gains where SFT on the same data cannot’]. The method is called *delta learning* and was taken from earlier work, which we do not hold. It requires no judge, since the larger model is assumed to be better. The numbers here come from one model and one developer.

**To remember.** Where further demonstrations no longer help, pairs with a clear difference in quality may still do so. The evidence shown here is one experiment.

## 2. A reward model, and learning from its scores

**In short.** A reward model turns comparisons into scores: it learns to give the preferred answer of each pair the higher one. The policy then writes its own answers, and reinforcement learning makes those with high scores more probable. A penalty keeps the policy near its starting point, because the scores are reliable only for answers similar to those that were compared.

Comparisons exist only for the pairs in the data set. A model under training gives new answers, and nobody has compared these. One solution is therefore a second model that has learned from the comparisons and can assess any answer.

### From comparisons to scores

A reward model reads a prompt and an answer and returns one number, the *score* $r$. Nobody has told it which numbers are correct. It is only required that the preferred answer of a pair obtains the higher score. To make this trainable, the difference of the scores is read as a probability. If the scores are $r_A$ and $r_B$, the model predicts that A is preferred with a probability equal to the logistic function of $r_A - r_B$. This is the Bradley–Terry model. The loss is the negative logarithm of the probability that the model gave to the preference that was observed.

Suppose that the untrained reward model gives 0.2 to the short answer A and 0.6 to the long-winded answer B. It thus predicts that A is preferred with a probability of only 0.40. The judge did prefer A, so the loss is 0.91.

The gradient has a simple form. Its size, called the *weight* of the pair in this lecture, is one minus the predicted probability, here 0.60. A step with learning rate 1 raises the score of A by 0.60 and lowers that of B by the same amount. The scores are now 0.80 and 0.00, the prediction is 0.69, and the loss is 0.37. At the next step the weight is only 0.31, because the pair is now predicted better.

> **Calculation.** One pair and the reward model, invented scores: Probability of the observed preference: logistic(0.2 − 0.6) = 1 ÷ (1 + e^0.4) = 0.40; Loss: −ln 0.40 = 0.91; Weight of the pair: 1 − 0.40 = 0.60; New scores at learning rate 1: 0.2 + 0.60 = 0.80, and 0.6 − 0.60 = 0.00; New probability logistic(0.80) = 0.69, new loss 0.37

Two properties follow. Only *differences* matter, so a score of 0.8 means nothing by itself, and scores of two reward models cannot be compared. And the model learns to predict the judge. If the judges prefer long answers, length raises the score, whether or not it raises the quality.

**To remember.** A reward model learns to predict the judge’s choice. Its scores have a meaning only relative to one another.

The loss of the reward model as a formula

For a prompt $x$ with the preferred answer $y_w$ and the other answer $y_l$ (“won” and “lost”), the reward model $r_\phi$ with parameters $\phi$ minimises the average of

$$
\mathcal{L}(\phi) = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big).
$$

Here $\sigma$ is the logistic function. With the margin $\Delta = r_\phi(x,y_w) - r_\phi(x,y_l)$, the derivative of $-\log\sigma(\Delta)$ with respect to $\Delta$ is $-(1 - \sigma(\Delta)) = -\sigma(-\Delta)$. This is the weight in the example. The same function appears again in DPO (§3), where only the margin is a different one.

If a person ranks $K$ answers, the ranking contains $K(K-1)/2$ pairs. InstructGPT placed all pairs of a prompt in one batch, which requires one forward pass for each answer instead of one for each pair [Ouyang et al. 2022, Section 3.5 Models, ‘Reward modeling (RM)’].

**To remember.** The loss depends only on the margin between the two scores, and the gradient shrinks as the margin grows.

### Learning from the scores

The policy can now practise. It answers a prompt, the reward model scores the answer, and reinforcement learning raises the probability of answers that score better than expected and lowers that of others. With comparisons made by people, the whole procedure is called *reinforcement learning from human feedback*, or RLHF.

Without a restriction, the best policy would always give the single answer with the highest score. This would be the right goal only if the scores were right everywhere. The reward model has seen a limited number of answers, however, and for very different ones its score is a guess. The goal therefore contains a penalty for the distance from the reference:

$$
\text{average score} \;-\; \text{coefficient} \times \text{KL divergence}.
$$

The *penalty coefficient* states how much score a nat of distance from the reference must bring. The boxes write it as $\beta_{\mathrm{KL}}$. A small value permits large changes. In the example of §1, the step on the demonstration moved the policy by 0.17 nats, and the step on the pair by 0.06.

> **Calculation.** Distance from the reference after one step: Demonstration: 0.46 × ln(0.46 ÷ 0.20) + 0.23 × ln(0.23 ÷ 0.30) + 0.31 × ln(0.31 ÷ 0.50) = 0.17; Pair: 0.33 × ln(0.33 ÷ 0.20) + 0.18 × ln(0.18 ÷ 0.30) + 0.49 × ln(0.49 ÷ 0.50) = 0.06, with unrounded probabilities

For the small example the best policy can be calculated. It needs scores as an input. We do not take 0.80 and 0.00, which the reward model happened to have after a single step, but choose 0.5 for A, −0.5 for B, and 0 for C. These values were chosen so that §3 can compare the result with a step of DPO. They state that A is better than B by 1. Their level is of no importance, since the same number added to all three would change nothing. The value for C is an assumption, because the judges gave no information about it.

The best policy multiplies each old probability by $e^{\text{score}/\text{coefficient}}$ and then divides by the sum, so that the probabilities add up to one. A coefficient of 1 gives 0.33, 0.18, and 0.49. With a coefficient of 0.1, A obtains 98%. The same scores thus lead to a slight shift or to a nearly fixed answer.

> **Calculation.** Best probabilities for the chosen scores 0.5, −0.5, and 0, with a penalty coefficient of 1: 0.20 × e^0.5 = 0.330, 0.30 × e^−0.5 = 0.182, 0.50 × e^0 = 0.500; Sum 1.012, and divided by it: 0.33, 0.18, 0.49; Average score 0.073, KL divergence 0.061 nats; Value of the objective: 0.073 − 0.061 = 0.012, against −0.05 − 0 = −0.05 for the start

> **Calculation.** The same scores with a penalty coefficient of 0.1: 0.20 × e^5 = 29.7, 0.30 × e^−5 = 0.002, 0.50 × e^0 = 0.5; Share of the first answer: 29.7 ÷ 30.2 = 98%

In a real model the best policy cannot be calculated in this way, because there are too many possible answers. The policy approaches it in many small steps, each with newly generated answers. An early method for this purpose is *proximal policy optimisation*, or PPO. Its update belongs to Lecture 6.3, and a box below states what is needed here.

**To remember.** The policy should gain score without moving far from the reference, because the scores are reliable only near the answers that were compared.

PPO in brief, and the four models it needs

PPO holds four models: the policy, the reference for the penalty, the reward model, and a *value model*. The value model predicts the score that is to be expected at each token. What an answer obtains beyond this expectation is its advantage, and a step raises the probability of tokens in proportion to it.

Several steps on the same answers can change a policy destructively, because the answers no longer represent what it would now write. PPO therefore compares the current probability of each token with that at the time of generation, and it removes the incentive to move this ratio outside a narrow interval [Schulman et al. 2017, Section 3 Clipped Surrogate Objective], typically 0.8 to 1.2.

InstructGPT used a penalty coefficient of 0.02 and 256,000 answers to about 31,000 different prompts [Ouyang et al. 2022, C.4 Details of RLHF training]. The reward model and the value model had 6 billion parameters each, also for the policy with 175 billion [Ouyang et al. 2022, C.4 Details of RLHF training].

**To remember.** PPO trains two models, the policy and the value model, and reads two others.

### What it achieved in InstructGPT

InstructGPT, published by OpenAI in 2022, describes a sequence of three stages that many later projects took over: fine-tuning on demonstrations, training of a reward model, and reinforcement learning with PPO [Ouyang et al. 2022, Figure 2]. The data sets were small, with about 13,000 prompts for the first stage, 33,000 for the second, and 31,000 for the third [Ouyang et al. 2022, Section 3.2 Dataset].

In the authors’ evaluation, people preferred the answers of the resulting model with 1.3 billion parameters to those of the original GPT-3 with 175 billion [Ouyang et al. 2022, Abstract]. Against GPT-3 of equal size, they preferred the new model with 175 billion parameters in 85% of comparisons, and in 71% if GPT-3 had been given examples in its prompt [Ouyang et al. 2022, Section 1 Introduction, ‘Labelers significantly prefer InstructGPT outputs over outp…’]. The prompts were largely those of customers of the company’s interface, and the judges were contractors hired by the company. The result says that training on demonstrations and preferences can matter more than size *for following instructions*.

**To remember.** In InstructGPT, training on people’s answers and judgements outweighed a hundredfold difference in size, for the kind of request on which it was trained and tested.

#### The alignment tax (research level)

The same training reduced other abilities. InstructGPT’s authors observed lower performance on some public tests of reading, inference, and translation [Ouyang et al. 2022, Section 1 Introduction, ‘We can minimize performance regressions on public NLP datas…’] and called this an *alignment tax*. Mixing the updates with updates on pretraining text greatly reduced the losses without a lower preference by the judges [Ouyang et al. 2022, Section 1 Introduction, ‘We can minimize performance regressions on public NLP datas…’]. The addition was substantial, with eight times as many pretraining examples as training episodes [Ouyang et al. 2022, C.4 Details of RLHF training].

Another remedy acts after the training. Lin et al. averaged the weights before and after RLHF and obtained the best compromise between preference and retained abilities among the methods they compared [Lin et al. 2023b, Abstract]. They compared the methods on OpenLLaMA-3B and tested only the averaging on models of 7 billion parameters [Lin et al. 2023b, Section 6 Heterogeneous Model Averaging]. We know of no report that repeats the comparison at 70 billion. §8 returns to abilities that decline under other methods.

**To remember.** Preference training can weaken abilities that its data do not contain. Evaluate them before and after.

## 3. Direct preference optimisation

**In short.** Under the penalised goal of §2, the best policy and the scores can be calculated from each other, up to a constant. DPO uses this link to train the policy directly on the pairs. It needs no reward model and generates no answers during training. It is therefore cheaper than PPO, but it learns only from answers that were written beforehand, and its loss controls only the difference between the two answers of a pair.

### The policy as its own reward model

§2 calculated the best policy from given scores: each probability is multiplied by $e^{\text{score}/\text{coefficient}}$ and the result is normalised. The relation can also be read backwards. If a policy has raised an answer from 0.20 to 0.33 and is assumed to be the best one for *some* scores, then these scores can be recovered from the change. Up to a constant, the score of an answer is

$$
\text{coefficient} \times \ln \frac{\text{probability now}}{\text{probability in the reference}},
$$

that is, the penalty coefficient times the logarithm of the factor by which its probability has changed. Every policy thus contains a reward model, its *implicit reward*.

The constant depends on all possible answers and cannot be calculated for a real model. It is the same for both answers to one prompt, however, and the loss of a reward model uses only the difference of two scores. In this difference the constant cancels. The loss from §2 can therefore be applied to the policy itself. This is direct preference optimisation, or DPO: it expresses the probability of the preferences with the policy instead of a reward model [Meng et al. 2024, Section 2.1 Background: Direct Preference Optimization (DPO)].

**To remember.** The factor by which a probability has changed serves as a score. DPO trains the policy as if it were the reward model.

### One step on the pair, and many

**Margin.** The *margin* is the score of the preferred answer minus that of the other. At the start the policy equals the reference. Both factors are 1, both scores are 0, and the margin is 0. The penalty coefficient is 1.

**Loss.** The policy predicts the preference with a probability of 0.5, so the loss is ln 2 = 0.69.

**Gradient.** As for the reward model, the weight of the pair is one minus this probability, 0.5. The logit of A is raised by 0.5 and that of B lowered by 0.5. That of C is not changed.

**Step.** A rises from 0.20 to 0.33, B falls from 0.30 to 0.18, and C moves from 0.50 to 0.49. The new margin is 1.0, the loss 0.31, and the weight of the next step only 0.27.

> **Calculation.** One step of DPO on the pair, penalty coefficient 1, learning rate 1: Margin at the start: (ln 1) − (ln 1) = 0, because the policy equals the reference; Loss: −ln logistic(0) = ln 2 = 0.69; Weight: 1 − logistic(0) = 0.5, so the logits change by +0.5, −0.5, and 0; 0.20 × e^0.5 = 0.330, 0.30 × e^−0.5 = 0.182, 0.50, sum 1.012; New probabilities: 0.33, 0.18, 0.49; New margin: ln(0.330 ÷ 0.20) − ln(0.182 ÷ 0.30) = 0.5 + 0.5 = 1.0, new loss 0.31, new weight 0.27

These are the probabilities that §2 calculated as the best policy for the scores 0.5, −0.5, and 0. The agreement after a single step has a simple reason: we chose those scores equal to the changes of the logits in this step. It proves nothing about DPO in general. Training does not stop after one step, and where it ends depends on the judgements.

**The pair is always judged alike.** If A is preferred every time, each further step enlarges the margin and lowers the loss, but neither reaches an end. The loss approaches zero and has no minimum.

| Steps | Margin |  Loss |    A |    B |    C |
|------:|-------:|------:|-----:|-----:|-----:|
|     0 |      0 |  0.69 | 0.20 | 0.30 | 0.50 |
|     1 |    1.0 |  0.31 | 0.33 | 0.18 | 0.49 |
|     3 |    1.9 |  0.14 | 0.46 | 0.10 | 0.44 |
|    10 |    3.0 |  0.05 | 0.62 | 0.04 | 0.34 |
|   100 |    5.3 | 0.005 | 0.84 | 0.01 | 0.15 |

After many steps C loses as well, although it occurs in no pair, because A gains at the expense of all others.

> **Calculation.** Repeated steps on the pair, A always preferred, learning rate 1: Each step adds twice the weight to the margin: 2 × (1 − logistic(margin)); After 1 step: margin 1.00, loss 0.313, probabilities 0.33, 0.18, 0.49; After 3 steps: margin 1.89, loss 0.140, probabilities 0.46, 0.10, 0.44; After 10 steps: margin 3.02, loss 0.047, probabilities 0.62, 0.04, 0.34; After 100 steps: margin 5.30, loss 0.005, probabilities 0.84, 0.01, 0.15

**The judges differ.** Suppose instead that A is preferred in 73% of many comparisons, the share that a difference in score of 1 predicts. The average loss is then lowest at a margin of 1, and repeated steps end at 0.33, 0.18, and 0.49. Here DPO does reach the best policy for the scores of §2.

> **Calculation.** A preferred in 73% of the judgements: Share predicted by a difference in score of 1: logistic(1) = 0.73; Each step adds 2 × (0.73 − logistic(margin)) to the margin, a change that is zero at a margin of 1; After many steps: margin 1.00, probabilities 0.33, 0.18, 0.49

In general, DPO is certain to lead to the best policy for the scores behind the judgements only if five conditions hold.

- **Preferences.** They follow the Bradley–Terry model.
- **Judgements.** They are numerous, so that the share of each preference is known.
- **Pairs.** They connect all possible answers with one another, directly or through others. In the example C occurs in no pair. DPO reached the best policy there only because the steps leave the logit of C unchanged, which fits the score of 0 that we assumed.
- **Policy.** It is flexible enough to represent the solution.
- **Training.** It reaches the minimum of the loss.

Real training fulfils them only approximately. Often each pair is judged only once and the training stops after one or a few passes, so that the number of steps and the learning rate also determine how far the policy moves (our inference). The box below derives the relation.

The decreasing weight has a practical meaning. Pairs whose margin has already grown contribute little, and the training concentrates on the others. The margin measures the change from the reference and not the present order of the two probabilities. At the start every pair therefore has the weight 0.5, even if the policy already gives the preferred answer the higher probability. In the example, the margin after the first step would be the same for any other starting probabilities.

**To remember.** The loss and the weight of a pair depend on its margin alone. The further the margin has grown since the start of the training, the less the pair changes the model.

Derivation of the DPO loss from the penalised goal

The derivation leads in five steps from the penalised goal to the loss and its minimum. The method was introduced by Rafailov et al. in 2023. We follow the restatement by Lambert (Lambert 2025) and write $\beta$ for $\beta_{\mathrm{KL}}$.

**1. The goal.** For one prompt $x$, find the policy $\pi$ that maximises

$$
J(\pi) = \sum_y \pi(y)\, r(y) - \beta \sum_y \pi(y) \log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}.
$$

The first sum is the average score, the second the KL divergence. The prompt is omitted from the notation.

**2. The best policy.** Define

$$
\pi^*(y) = \frac{1}{Z}\,\pi_{\mathrm{ref}}(y)\, e^{r(y)/\beta},
$$

$$
Z = \sum_y \pi_{\mathrm{ref}}(y)\, e^{r(y)/\beta}.
$$

$Z$ makes the probabilities add up to one. Solving the definition for the score gives $r(y) = \beta \log\big(\pi^*(y)/\pi_{\mathrm{ref}}(y)\big) + \beta \log Z$. If this is inserted into $J$, the terms with $\pi_{\mathrm{ref}}$ cancel, and since the probabilities $\pi(y)$ add up to one,

$$
J(\pi) = \beta \log Z - \beta \sum_y \pi(y) \log\frac{\pi(y)}{\pi^*(y)}.
$$

The last sum is the KL divergence between $\pi$ and $\pi^*$. It is never negative, and it is zero only if $\pi = \pi^*$. Hence $\pi^*$ is the unique best policy. In the small example, $\beta \log Z = \ln 1.012 = 0.012$ is the value of the goal that §2 obtained.

**3. The score from the policy.** The equation for $r(y)$ in step 2 holds for the best policy. DPO *defines* the score of a trainable policy $\pi_\theta$ by the same equation. The difference between two answers to the same prompt no longer contains $Z$:

$$
\Delta = \beta\log\frac{\pi_\theta(y_w)}{\pi_{\mathrm{ref}}(y_w)} - \beta\log\frac{\pi_\theta(y_l)}{\pi_{\mathrm{ref}}(y_l)}.
$$

**4. The loss.** For one judgement, inserting this margin into the loss of the reward model gives

$$
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\log\sigma(\Delta),
$$

averaged over all pairs, where $\sigma$ is the logistic function.

**5. Where the loss is lowest.** For many judgements of the same two answers, the average loss is lowest where $\sigma(\Delta)$ equals the share of judgements in favour of the first. By the Bradley–Terry model, this share is $\sigma$ of the difference of the true scores. The margin then equals this difference, as it does for $\pi^*$. The minimum is therefore the policy that RLHF seeks with exact scores, but only under conditions: the preferences follow the Bradley–Terry model, the judgements are numerous, the pairs connect all possible answers with one another, the policy is flexible enough to represent the solution, and the training reaches the minimum. With limited data and few steps this holds only approximately. In particular, the loss does not determine the probability of answers that occur in no pair.

**To remember.** The normalising constant cancels because a pair compares two answers to the same prompt. With enough judgements, the loss is lowest where the margin equals the true difference in score.

The gradient for a real model

For a model with parameters $\theta$, the gradient of the loss of one pair is

$$
-\beta\,\sigma(-\Delta)\,\big(\nabla_\theta \log\pi_\theta(y_w) - \nabla_\theta \log\pi_\theta(y_l)\big).
$$

The reference does not appear in the bracket, since it is not trained. It acts only through the margin $\Delta$. The bracket is the gradient of a demonstration of $y_w$ minus that of a demonstration of $y_l$. In the small example the two normalising parts, which each lower the logits of all answers in proportion to their probability, cancel, and the logit of C therefore remains unchanged. In a real model this cancellation takes place token by token and only where both answers have the same beginning.

The coefficient $\beta$ appears twice: as a factor of the gradient, and inside the margin. A large $\beta$ lets the margin grow quickly, so that the weight falls after small changes of the policy, and the policy stays near the reference.

**To remember.** DPO is a demonstration of the better answer and a “negative demonstration” of the worse one, with a common weight that falls as the margin grows.

### What the loss does not control

Only the difference enters the loss. It is therefore satisfied if both answers become less probable, provided that the rejected one falls further.

Suppose that A falls from 0.20 to 0.10 and B from 0.30 to 0.05. The margin is 1.10 and the loss 0.29, slightly *lower* than after the step above. Yet the desired answer is only half as probable as before. The missing probability has gone to C, the wrong answer, which now has 0.85.

> **Calculation.** Both probabilities fall: Margin: ln(0.10 ÷ 0.20) − ln(0.05 ÷ 0.30) = −0.69 + 1.79 = 1.10; Loss: −ln logistic(1.10) = 0.29

This occurs in practice. In the training of Nemotron-4 340B, NVIDIA’s team saw the likelihoods of preferred and rejected answers fall steadily while the gap between them grew [Nvidia et al. 2024, Section 3.3 Alignment Algorithms, ‘Direct Preference Optimization (DPO)’]. It added a second loss term that treats the preferred answer as a demonstration. The team of Llama 3 used the same remedy with a coefficient of 0.2 [Grattafiori et al. 2024, Section 4.1 Modeling, ‘4.1.4 Direct Preference Optimization’]. It also removed the tokens that both answers share by format, such as the end token, from the loss, because with them the model repeated itself at the end or stopped abruptly [Grattafiori et al. 2024, Section 4.1 Modeling, ‘4.1.4 Direct Preference Optimization’].

**To remember.** A falling DPO loss does not show that the good answers become more probable. Record the probability of both answers separately.

### In practice, and in comparison with reinforcement learning

**Tülu 3 70B.** The preference stage used DPO with averages per token (§4), a penalty coefficient of 5, a learning rate of 2 × 10⁻⁷, 128 pairs in each step, and one pass over the data [Lambert et al. 2024a, Table 19]. This is about 2,600 steps and 1,216 GPU-hours, or 38% of the preceding fine-tuning stage. Reinforcement learning with checked answers followed (see Lecture 6.3).

> **Calculation.** The preference stage of Tülu 3 70B: 334,302 pairs ÷ 128 pairs in a step = 2,612 steps; 19 h × 64 GPUs = 1,216 GPU-hours; Fine-tuning stage: 50 h × 64 GPUs = 3,200 GPU-hours, and 1,216 ÷ 3,200 = 38%

**Fixed or fresh pairs.** In its simplest form, DPO is *offline*: all pairs are written before the training. The policy then never sees a judgement of its present answers. Data from the model itself help. In experiments with the 8B model of Tülu 3, pairs in which one answer came from the starting model gave better results than pairs written only by other models [Lambert et al. 2024a, Section 5.3 Key Findings of Data Ablations, ‘On-policy Data Improves Downstream DPO Perfo…]. Llama 3 went through six rounds, each with new preference data [Grattafiori et al. 2024, Section 4.1 Modeling, ‘4.1.6 Iterative Rounds’].

*Online DPO* goes further. The current policy writes several answers, and a judge selects a good and a bad one at each step. The team of Apertus 1.5 compared both forms. For the model with 8 billion parameters, the online form was sufficient alone. For the one with 70 billion it led to short and brittle answers [Apertus et al. 2026, Section 4.6 Alignment, ‘4.6.1 Direct Preference Optimization’], and the team therefore trained offline first and online afterwards.

**DPO or PPO?** The evidence is not uniform.

- Llama 3’s team found that DPO required less compute for large models and performed better than PPO [Grattafiori et al. 2024, Section 4.1 Modeling, ‘4.1.4 Direct Preference Optimization’], especially on a test of following instructions. The report gives no numbers for this comparison and gives settings only for DPO (Grattafiori et al. 2024).
- Tülu 3’s team found PPO comparable and slightly lower, without tuning it [Lambert et al. 2024a, Section 5.4 Preference Tuning Recipe and Analyses, ‘Comparison Between PPO and DPO’]. Both used the same prompts, the reward model was trained only once, and most of the earlier tuning had been done with DPO. The team considers a better result with more tuning possible (Lambert et al. 2024a).
- Lambert, one of the authors of Tülu 3, summarises several reports to the effect that reinforcement learning outperforms DPO [Lambert 2025, Section 8.5 DAAs vs. RL: Online vs. Offline Data] by a small amount. Some of them trained models with different algorithms on the same data. He gives no model sizes or numbers, and we do not hold the reports themselves (Lambert 2025).

None of the three settles the question, since the first lacks numbers, the second equal tuning, and the third its settings. The difference in cost, by contrast, follows largely from counting (§5).

**To remember.** DPO is simple and inexpensive, and its pairs should resemble what the model itself writes. Whether reinforcement learning gives better results depends on the setting.

## 4. Methods after DPO

**In short.** Many methods change one part of DPO. Three changes are instructive: to average the probability per token, to use judgements of single answers, and to use the size of the difference between two answers. Each was reported as an improvement by its authors, on models of very different sizes. The few comparisons in one framework that we hold do not support a general winner.

### Three changes

**Average per token: length-normalised DPO and SimPO.** The probability of an answer is a product over its tokens. A small change in each token of a long answer thus counts as much as a large change in each token of a short one.

In the step of §3 both answers contributed about 0.5 to the margin. If A has 5 tokens and B has 20, this is 0.098 for each token of A and only 0.026 for each token of B.

> **Calculation.** The margin per token after the step of the example: Short answer: +0.49 in all, ÷ 5 tokens = +0.098; Long answer: −0.51 in all, ÷ 20 tokens = −0.026; Margin of the averages: 0.098 + 0.026 = 0.123, about one eighth of 1.0

*Length-normalised DPO* divides the logarithm for each answer by its number of tokens, so that every answer has the same influence whatever its length. Tülu 3’s authors expect that this counteracts the preference for length in the data [Lambert et al. 2024a, Section 5.1 Background, ‘5.1.2 Policy Optimization’]. The margins become smaller, which probably explains why the penalty coefficient is 5 there and 0.1 in Llama 3 (our inference). The two values cannot be compared.

*SimPO* also averages. In addition it removes the reference and requires the better answer to lead by a fixed margin. The model then needs no second copy, but no term keeps it near its starting point any more. The authors rely on a small learning rate and varied data [Meng et al. 2024, Section 2.3 The SimPO Objective, ‘Preventing catastrophic forgetting without KL regulariz…] instead, and they report that the KL divergence remained reasonably small [Meng et al. 2024, Section 4.4 In-Depth Analysis of DPO vs. SimPO, ‘KL divergence of SimPO and DPO’].

**Single judgements: KTO.** In a product, users often judge one answer with “good” or “bad”, and no second answer exists. KTO requires only such a binary label [Ethayarajh et al. 2024, Section 1 Introduction]. In place of the second answer it compares with an average of the policy’s change. The two kinds of label may also occur in unequal numbers, which is common in such data. Its authors report that KTO matches or exceeds DPO on models with 1 to 30 billion parameters [Ethayarajh et al. 2024, Section 1 Introduction]. According to their analysis, DPO works better if the pairs contain little noise and few contradictions [Ethayarajh et al. 2024, Section 4.5 KTO vs. DPO – when to use which?], and KTO if they contain much of both.

**Size of the difference: RPO.** DPO treats a narrow and a clear preference alike and tries to enlarge the margin in both cases. NVIDIA’s team observed that this leads the model to unlearn good answers that were only slightly worse [Nvidia et al. 2024, Section 3.3 Alignment Algorithms, ‘Reward-aware Preference Optimization (RPO)’]. In RPO, the margin of the policy should instead *match* the difference that a reward model assigns to the pair. This brings a reward model back, but it scores the data before the training and is not needed during it (Nvidia et al. 2024).

| Method                | What changes                                         | Why                                       | What it needs                     |
|:----------------------|:-----------------------------------------------------|:------------------------------------------|:----------------------------------|
| DPO                   | the method of §3, with which the others are compared | no reward model                           | pairs, reference                  |
| Length-normalised DPO | average per token                                    | equal influence of short and long answers | pairs, reference                  |
| SimPO                 | average, fixed margin, no reference                  | no second model                           | pairs, careful learning rate      |
| KTO                   | single answers                                       | cheap labels from use                     | labels “good” or “bad”, reference |
| RPO                   | target for the margin                                | near ties are not pushed apart            | pairs with scores, reference      |

**To remember.** Each method answers a particular difficulty: unequal length, missing pairs, or near ties. Determine first which of them your data have.

The losses side by side, with ORPO and MaPPO

This box states the losses of seven methods in one notation. Let $h(y) = \log\pi_\theta(y\mid x) - \log\pi_{\mathrm{ref}}(y\mid x)$, let $\bar\ell(y)$ be the average logarithmic probability per token under the policy, and $|y|$ the number of tokens. All methods except RPO and KTO use $-\log\sigma(\Delta)$.

| Method            | Margin or loss                                                                                                                                                                                                                                                                     |
|:------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| DPO               | $\Delta = \beta_{\mathrm{KL}}\,(h(y_w) - h(y_l))$                                                                                                                                                                                                                                                                            |
| Length-normalised | $\Delta = \beta_{\mathrm{KL}}\,(h(y_w)/\lvert y_w\rvert - h(y_l)/\lvert y_l\rvert)$                                                                                                                                                                                                                                                                            |
| SimPO             | $\Delta = \beta_{\mathrm{s}}\,(\bar\ell(y_w) - \bar\ell(y_l)) - \delta_{\mathrm{m}}$                                                                                                                                                                                                                                                                            |
| ORPO              | $\Delta$ is the logarithm of the ratio of the odds of $y_w$ and $y_l$, each computed from the average probability per token $e^{\bar\ell(y)}$, and the loss of a demonstration of $y_w$ is added                                                                                        |
| MaPPO             | $\Delta = \beta_{\mathrm{KL}}\,(h(y_w) - g\,h(y_l))$, where $g$ between 0 and 1 grows with the difference in quality                                                                                                                                                                                                        |
| RPO               | distance between $\sigma(\Delta_{\mathrm{DPO}})$ and $\sigma$ of the difference in scores                                                                                                                                                                                                                   |
| KTO               | $-w\,\sigma(\pm\beta_{\mathrm{KL}}(h(y) - z))$ for one answer, where the sign is that of the label, $z$ is an estimated average of $h$, and $w$ is a weight for each kind of label. It is 1 by default and can balance unequal numbers [Ethayarajh et al. 2024, Section 4.2 Hyperparameters, ‘Loss Aversion’] |

ORPO combines fine-tuning and preference training in one stage without a reference [Hong et al. 2024, Abstract]. MaPPO weakens the push against the rejected answer if both are nearly equal, and with $g = 1$ it is DPO [Lan et al. 2025, Section 3.2 Analysis of MaPPO, ‘Connection with DPO’].

**To remember.** The methods differ in the quantity that serves as a score, and in what they require of the difference.

### What the comparisons show

Most authors report gains over DPO. RPO was only applied after it, so its gain is not a comparison of the two. SimPO’s paper gives up to 6.4 points on AlpacaEval 2 and up to 7.5 points on Arena-Hard [Meng et al. 2024, Abstract], two tests in which a language model is the judge. “Up to” refers to the best of several settings. For the paper’s strongest model, Gemma-2-9B-it, the difference is 4.6 points on the first test and 0.2 on the second, from 67.8 and 58.9 for DPO [Meng et al. 2024, Table 17] to 72.4 and 59.1 [Meng et al. 2024, Abstract]. Such numbers have different models, data, and baselines and cannot be placed in one ranking.

Two studies compared several methods in one framework.

**Tülu 3’s team** started from an early version of its model, whose size the table does not state. The starting point scored 55.7 on average. SimPO reached at most 52.9, DPO 55.2, and PPO 55.5. Only length-normalised DPO exceeded the starting point [Lambert et al. 2024a, Section 5.4 Preference Tuning Recipe and Analyses, ‘5.4.1 Hyperparameter and Algorithm De…], with 57.3 in its best setting. The other settings of the *same* method gave between 46.8 and 56.1 [Lambert et al. 2024a, Table 18]. The settings of one method thus varied more than the best results of the four methods. Moreover, the authors tuned the winner further after its first success, so that six settings were tried for it, against one or two for each of the others.

**A preprint by a single author** trained 20 variants of DPO on a model of 1.5 billion parameters, with mathematics problems of school level. None was significantly better than plain DPO [Li 2026, Abstract]. The scatter behind this statement is uncertain, because a fault made 12 of the variants give the same result in all repeated runs [Li 2026, Appendix A Full DPO Variant Results]. After a repair, repeated runs of five methods confirmed their order [Li 2026, Section 3.3 Evaluation Protocol]. SimPO was significantly worse there, but it ran with a coefficient of 0.1 [Li 2026, Table 8], about a twentieth of the value its authors recommend [Meng et al. 2024, Section 3 Experimental Setup, ‘Models and training settings’]. At 7 billion parameters, trained with adapters, the order was reversed [Li 2026, Section 5.1 Core Algorithm Comparison Across Scales]. SimPO was the best with 85.8% correct answers, against 83.9% for DPO. The models are small, and the test measures arithmetic, not human preference.

A new loss is a hypothesis for one’s own model and data. Plain or length-normalised DPO, tuned with the same effort, is the baseline it has to exceed. Lambert’s textbook considers the starting model and the data far more important than the algorithm [Lambert 2025, Section 8.2 Numerical Concerns, Weaknesses, and Alternatives].

**To remember.** The comparisons shown here do not make one method generally better. In any comparison, ask first whether both sides were tuned with equal effort.

## 5. Memory and compute

**In short.** A model that is trained needs eight times the memory of one that is only read. PPO trains two models and reads two more. DPO trains one and reads one, whose output can also be stored beforehand. In addition, PPO has to generate answers during training. In one measured comparison it took fourteen times as many server-hours as DPO.

**Memory.** For a trained model, the weights, gradients, and optimiser state take 16 bytes for each parameter, and for a frozen one the weights take 2 (see Lecture 1.1 §3). With 70 billion parameters this is 1.12 TB and 0.14 TB.

> **Calculation.** Training state for 70 billion parameters: Trained copy: 70 billion × 16 bytes = 1.12 TB; Frozen copy: 70 billion × 2 bytes = 0.14 TB; PPO with four models of this size: 2 × 1.12 + 2 × 0.14 = 2.52 TB; PPO with reward and value models of 6 billion: 1.12 + 0.096 + 0.14 + 0.012 = 1.37 TB; DPO: 1.12 + 0.14 = 1.26 TB; Accelerators of 80 GB: 32, 18, 16, and 14 for one trained copy

| Method                                      | Trained             | Frozen                  |  Memory | GPUs of 80 GB |
|:--------------------------------------------|:--------------------|:------------------------|--------:|--------------:|
| PPO, all models of equal size               | policy, value model | reference, reward model | 2.52 TB |            32 |
| PPO, reward and value models with 6 billion | the same            | the same                | 1.37 TB |            18 |
| DPO, KTO, RPO                               | policy              | reference               | 1.26 TB |            16 |
| DPO with stored reference, SimPO            | policy              | none                    | 1.12 TB |            14 |

These are lower bounds. Activations, the memory for generation, and reserves are added. Tülu 3 used 64 GPUs for this stage.

The table and Figure 2 show where memory can be saved. The most expensive addition is the *value model*, because it is trained. InstructGPT made it small, and several later methods of reinforcement learning do without it (see Lecture 6.3). The reference of DPO accounts for only one ninth of the memory. It can be removed without changing the method: its probabilities never change, so they are calculated once for the whole data set and stored [Lambert et al. 2024a, Section 5.4 Preference Tuning Recipe and Analyses, ‘5.4.2 Infrastructure for Scaling DPO’], as in Tülu 3.

**Figure 2.** Memory for weights, gradients, and optimiser state in each method, drawn to scale. Parts in full colour belong to trained models, pale parts to frozen ones. The trained copies dominate, so a small value model saves far more than the removal of the reference. *Try:* give the reward and value models 6 billion parameters, and compare the saving for PPO with the whole reference of DPO. *Simplified:* activations, memory for generation, and communication buffers are not included.

**Compute.** For each token of an answer, DPO requires a forward and backward pass of the policy and a forward pass of the reference, together $8N$ operations for $N$ parameters. PPO requires about $20N$ if all four models are equally large. This ratio of 2.5 understates the difference, because PPO has to *generate* the tokens. Generation proceeds token by token and is usually limited by the memory bandwidth and not by the arithmetic (see Lecture 1.1 §2).

> **Calculation.** Operations for one token of an answer, in units of the number of parameters N: Forward pass 2N, forward and backward pass 6N (1.1 §1); DPO: 6N for the policy + 2N for the reference = 8N; PPO: generation 2N + reference 2N + reward model 2N + value model 2N + training of two models 12N = 20N

In Tülu 3’s comparison, PPO took about 28 hours on two servers and DPO about 4 hours on one [Lambert et al. 2024a, Section 5.4 Preference Tuning Recipe and Analyses, ‘Comparison Between PPO and DPO’], or fourteen times the server-hours for a similar score. The authors do not state the size of the model there. The production of the pairs, each from several answers and a judgement, is not included (Lambert et al. 2024a).

> **Calculation.** Measured cost of PPO against DPO in Tülu 3: PPO: 28 h × 2 servers = 56 server-hours; DPO: 4 h × 1 server = 4 server-hours; Ratio: 14, and 7 in elapsed time

**To remember.** Count the models that are *trained*, then ask whether answers are generated during training.

## 6. Feedback from models

**In short.** Judgements by people are slow and expensive, so models now make many of the comparisons. In two of three tasks studied by Google, this gave results similar to those from human labels, and in the third better ones. Written principles can tell the judging model what to prefer. They make the criteria visible, but people still choose them, and the judge has preferences of its own. In several large models of 2026 the judge gives the reward directly.

### Labels written by a model

Instead of a person, a language model receives the prompt and two answers and states which is better. The remaining procedure is unchanged. This is called *reinforcement learning from AI feedback*, or RLAIF.

A study by Google compared both sources of labels. People preferred the policies trained on either to the fine-tuned starting model at almost the same rate, 71% for model labels and 73% for human labels in summaries, and 63% and 64% in helpful dialogue [Lee et al. 2023, Section 1 Introduction]. For harmless dialogue, 88% of the answers were judged harmless with model labels, against 76% with human ones [Lee et al. 2023, Section 1 Introduction]. The authors estimate that a model label costs less than a tenth of a human one [Lee et al. 2023, Section 4.1 RLAIF vs. RLHF]. In this comparison the judge was much larger than the policies. With a judge of the policy’s own size, the new summaries were still preferred in 68% of cases [Lee et al. 2023, Section 4.2 Towards Self-Improvement]. The three tasks are ones that people can judge easily. The result does not extend by itself to subjects in which the judge is weak.

A judge can also depend on things that have nothing to do with the answers. In the summaries, the smallest judge in the study named the same position in 56% of cases even after the two answers had been exchanged, and the largest in 18% [Lee et al. 2023, Table 4]. The usual precaution is to present each pair in both orders and to average the verdicts.

**To remember.** Labels from a model can replace human ones where the model judges as people do. Test this agreement on your own task first.

### Written principles

A judge needs a criterion. It can be written down and given to the judge with every comparison. Three developers who do this follow in the same form, and all measurements are their own.

**Anthropic** introduced the name *constitution* for such a list in 2022. The method has two stages. The model first criticises and revises its own answers with the help of the principles and is fine-tuned on the revisions. A model then compares pairs of answers, each by one of 16 principles chosen at random [Bai et al. 2022, Section 4.1 Method], and a reward model learns from these comparisons. No person judged which answer was less harmful, but the labels for helpfulness still came from people [Bai et al. 2022, Section 4.1 Method]. *Measured:* in the paper’s evaluation by crowdworkers, models with 52 billion parameters were less harmful at a given level of helpfulness than those trained on human labels alone [Bai et al. 2022, Figure 2]. The evaluators had been instructed to prefer the less evasive of two equally harmless answers [Bai et al. 2022, Figure 2], which probably favours the new models (our inference). *Not measured*, in the texts that we hold: the effect of the document on a later model, separated from the rest of the training. In a report of 2026 on Claude Mythos Preview, the company states that an updated constitution plays a crucial role in its training [System Card: Claude Mythos Preview, Section 4.3.2.1 Overview].

**OpenAI** used rules for refusals in GPT-4. A classifier received the answer and a rubric written by people, and its verdict was an additional reward during PPO [GPT-4 System Card, Section 3.1 Model Mitigations]. In 2025 the company named agreement with its published *Model Spec* among the things it considers when it defines reward signals [OpenAI 2025, on sycophancy (second article), How we update models in ChatGPT]. *Measured:* with all safety measures together, GPT-4 answered requests for disallowed content 82% less often than GPT-3.5 [GPT-4 System Card, Section 3.1 Model Mitigations], which is a different model. *Not measured*, in these two texts: the effect of the rules or of the Model Spec alone.

**The Apertus project** in Switzerland aligns its model with a public *charter*. A judge reads the answer together with the charter and writes how the answer could follow it more closely [Apertus et al. 2026, Section 4.6 Alignment, ‘4.6.2 Charter Alignment with SDPO’], and the model learns from this text. *Measured:* for the model with 8 billion parameters, agreement with the charter rose from 56.8 to 66.7 [Apertus et al. 2026, Table 26] on the project’s own scale. The general preference stage before it, which did not use the charter, had raised the same score by 22.5 points [Apertus et al. 2026, Section 4.6 Alignment, ‘Results’]. The published model with 70 billion parameters does not contain this stage [Apertus et al. 2026, Section 4.6 Alignment, ‘4.6.2 Charter Alignment with SDPO’]. In a later corrected run of this larger model the gain was 2.4% [Apertus et al. 2026, Section 4.6 Alignment, ‘4.6.2 Charter Alignment with SDPO’]. *Not measured*, as far as we found: whether people see the same improvement (Apertus et al. 2026).

What do such documents change? They make a criterion readable, open to discussion, and easy to alter. Three limits remain.

- **People still decide.** Someone selects the principles. The Apertus team points out that most released models do not disclose their data and aims for this stage [Apertus et al. 2026, Section 7.3 Broader Impact].
- **The judge interprets.** The principles are general sentences. Their effect depends on what the judging model understands by them. In Anthropic’s study, the self-criticisms were often inaccurate or exaggerated [Bai et al. 2022, Section 3.5 Are Critiques Necessary?], although the revised answers improved.
- **Agreement is measured by a related judge.** If a model of the same kind trains and evaluates, a shared error remains hidden.

**To remember.** A written principle shows what the judge was told, and not what the model learned. The second has to be measured separately.

### A judge as the reward

A judge can also be used without a reward model in between. It assesses the answers during reinforcement learning, and its verdict is the reward. Such a judge is a language model that writes an assessment, often with a list of criteria, before it gives a score. It is called a *generative reward model*.

Three developers describe this for large models of 2026. DeepSeek states that DeepSeek-V4 does without conventional reward models [DeepSeek-AI et al. 2026a, Section 5.1 Post-Training Pipeline, ‘Generative Reward Model’] and that the policy itself acts as the judge. In Moonshot AI’s Kimi K3, the judge writes criteria first and then scores each candidate [Team et al. 2026b, Section 4.1 Method, ‘Agentic Generative Reward Model’], and an answer beyond a length limit loses the comparison [Team et al. 2026b, Section 4.1 Method, ‘Agentic Generative Reward Model’]. Reflection collects ratings by people at intervals for Beam and recalibrates the judge with them [Team et al. 2026c, Section 4.2 Alignment Teacher: Aligning a Model to Human Values, ‘Helpfulness’].

The advantage is flexibility, since a new criterion requires a sentence and not a new data set. The disadvantage is that the judge has to run for every answer. In MiMo-V2.6-Pro, Xiaomi reports that the judge takes 12.7% of the compute [MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Impro, Section 4.1 Scaling RL Training Computation] of its reinforcement learning on tasks with tools. A judge can also be exploited. In a study on medical and scientific questions, weak judges led to large gains in the reward that did not hold under stronger judges [Mahmoud et al. 2026, Abstract]. A stronger judge reduced the problem without removing it. Even then, judges with the written criteria preferred the trained model, and judges without them the model before training [Mahmoud et al. 2026, Abstract]. The authors attribute this to important faults that the criteria did not name (Mahmoud et al. 2026).

**To remember.** A generative judge replaces the training of a reward model by an evaluation of every answer. It needs checks by people, at intervals, and criteria that also name the faults.

Rejection sampling: using a reward model without reinforcement learning

The simplest use of a reward model is to select. The model writes several answers to each prompt, the reward model keeps the best, and the model is fine-tuned on these. This is called *rejection sampling*, or best-of-$n$ selection. The team of Llama 3 generated between 10 and 30 answers to each prompt [Grattafiori et al. 2024, Section 4.2 Post-training Data, ‘4.2.2 SFT Data’] and used the result as demonstrations.

The selection also moves the policy away from its reference, by at most $\ln n - (n-1)/n$ nats: 1.4 for ten answers and 5.9 for a thousand. Selecting the best is therefore an optimisation against the reward model as well, and §7 applies to it.

> **Calculation.** Best of n answers: KL divergence ln n − (n − 1) ÷ n: 1.4 nats for n = 10, 5.9 for n = 1,000, 10.0 for n = 60,000

**To remember.** Selection by a reward model yields demonstrations. It inherits the preferences of the reward model.

## 7. Over-optimisation of a learned reward

**In short.** A learned reward is an imperfect measure of quality. If a policy is optimised against it, the score keeps rising, while the true quality first rises, then reaches a peak, and finally falls. In a simulation, a larger reward model delayed the peak, and more comparisons raised the quality that was reached. Large models have shown the same effect, and developers answer it with short stages, fresh judgements, and measurements that are not the reward.

### The peak

A reward model has learned from a finite number of comparisons. It is right for many answers and wrong for some. A policy that seeks high scores finds both: answers that are good, and answers that are only scored highly. At first the good ones predominate. Later the easy improvements are exhausted, and a growing part of the gain comes from errors of the reward model. This is called *over-optimisation*. The general statement that a measure loses its value when it becomes a target is known as *Goodhart’s law*.

In practice the true quality is unknown at every step, because constant judgement by people would be too expensive. Gao, Schulman, and Hilton at OpenAI therefore let a large reward model play the role of the people [Gao et al. 2022, Abstract]. Its scores counted as the truth. Smaller reward models with 3 million to 3 billion parameters [Gao et al. 2022, Section 2.1 Synthetic Data Setup] learned from its judgements, and policies were optimised against these. Figure 3 shows the course that they found.

**Figure 3.** The score of the reward model keeps rising with the distance from the reference, while the quality reaches a peak and falls. The shaded area is the part of the score to which no quality corresponds. *Try:* choose the smallest reward model and find the point at which further optimisation does harm. *Simplified:* the quality curves have the form found by Gao et al., but the numbers are ours and illustrative, since the fitted values are not available to us as text. The form of the upper curve is an assumption.

The study supports four statements, for its setting.

- The peak was present with reinforcement learning and with selection of the best of $n$ answers (see Lecture 7.8 §2 for such a selection at inference).
- A larger reward model changed the curves smoothly [Gao et al. 2022, Section 1 Introduction], with a higher and later peak.
- With a reward model of fixed size, more comparisons improved the true score and reduced over-optimisation [Gao et al. 2022, Section 3.3 Scaling with RM Data Size]. Below about 2,000 comparisons, the reward models learned very little [Gao et al. 2022, Section 3.3 Scaling with RM Data Size]. The dependence on the number of comparisons was less regular than that on the size.
- A stronger KL penalty did not improve the quality reached at a given distance [Gao et al. 2022, Section 3.6 Effect of KL Penalty]. It acted like stopping earlier. The authors add that this finding may depend on the settings.

**To remember.** The score of the reward model cannot show over-optimisation, because it is the quantity that is exploited. Quality must be measured with something else.

The form of the quality curve

With $d = \sqrt{\mathrm{KL}}$ as the distance from the starting policy, the quality in the study follows two simple forms. For the best of $n$ answers it is $d\,(a - b\,d)$, and for reinforcement learning $d\,(a - b \ln d)$. The coefficients $a$ and $b$ depend on the reward model and its data. The first form has its peak at $d = a/(2b)$, the second at $d = e^{a/b-1}$ (our derivation).

The first form was chosen with up to 1,000 answers for each prompt and then predicted the result for 60,000 [Gao et al. 2022, Section 3.1 Fitting and validating functional forms]. The scores of the reward model itself could not be fitted satisfactorily [Gao et al. 2022, Section 3.1 Fitting and validating functional forms].

**To remember.** In both forms the quality rises, peaks, and falls. The ratio of $a$ to $b$ determines how soon.

### In large models, and what delays it

Three reports show the effect outside this controlled setting, each in the developer’s own training.

- **DeepSeek-R1.** With a learned reward for helpfulness, the reward rose while the results in programming contests fell [DeepSeek-AI 2025 (DeepSeek-R1), Figure 6]. Learned rewards were therefore used only in the last 400 of 1,700 steps [DeepSeek-AI 2025 (DeepSeek-R1), Section 3.2 Training Details, ‘3.2.2 Training Details of the Second RL Stage’] of the final stage.
- **Beam.** In an early version, the score in the developer’s own comparison test “peaked early and then collapsed as the policy exploited its reward model” [Team et al. 2026c, Section 4.2 Alignment Teacher: Aligning a Model to Human Values, ‘RLAIF Training’]. After stronger judges and repairs [Team et al. 2026c, Figure 29], it rose throughout.
- **Constitutional AI.** With too much training, answers became overly harsh, or contained the same consoling phrases again and again [Bai et al. 2022, Section 4.3 Main Results].

Four remedies follow from the cause. The training can stop early, or the penalty can be raised, which had a similar effect in the study by Gao et al. The reward model can be larger or have more data. Fresh judgements of the *current* policy’s answers can be collected, so that the reward model learns the region into which the policy has moved. And several different rewards can be combined, although a wrong balance between them has its own risks (§8).

In a simulation with four rounds of fresh judgements, again with a larger model in the role of the people, over-optimisation tended to decrease. The gains became small after three rounds, and a small amount of over-optimisation remained [Wolf et al. 2025, Section 1 Introduction].

DPO is not exempt, since its implicit reward is learned from the same finite pairs. The evidence we cite for DPO is indirect: NVIDIA’s team saw that long training improved one evaluation while others declined [Nvidia et al. 2024, Section 3.3 Alignment Algorithms, ‘Direct Preference Optimization (DPO)’].

**To remember.** Stop by an independent evaluation and not by the reward. Renew the judgements when the policy has moved far from the answers that were judged.

## 8. Behaviour that follows from the preferences

**In short.** A model adopts from the preferences whatever distinguishes the preferred answers, whether or not it was intended. The influence on length is the best measured, in experiments with small models and simulated judges. For flattery and needless refusal, the developers’ own reports describe a connection, but single causes have rarely been separated. Other abilities can decline without any sign in the preference data.

Over-optimisation concerns errors of the reward model. Here the reward model or the policy learns the preferences *correctly*, and they contain something that nobody wanted.

### Length

In many preference data sets, the preferred answer is on average the longer one. Part of this is justified, because a longer answer can contain more information. Judges, however, also tend to favour length as such.

Singhal et al. examined three data sets for reinforcement learning, with models of 7 billion parameters. The rule “always choose the longer answer” already agreed with the labels in 56% to 63% of the pairs [Singhal et al. 2023, Table 5], where chance would give 50%. After training with PPO, the answers in one data set had 230 tokens on average, against 100 before [Singhal et al. 2023, Table 2]. The decisive experiment replaced the reward model by a reward for length alone. On two of the data sets this gave almost the same rate of preference as the learned reward, 56% against 58% and 64% against 63% [Singhal et al. 2023, Section 1 Introduction]. On the third it was 59% against 58%. The preferences were simulated by a model, so the experiment shows how much of a measured gain a reward for length can reproduce, and not that people gained nothing else. Length alone is also not the whole explanation: on two of the data sets, longer answers selected from the starting model gained little or nothing, and the authors conclude that the training changed more than the length [Singhal et al. 2023, Table 2].

There are three kinds of remedy.

- **Data.** Olmo 3’s team limited the difference in length between the two answers to 100 tokens in its conversation data [Olmo Team 2025 (Olmo 3), Section 5.3 Preference Tuning with Dolci Instruct DPO, ‘Controlling length bias’]. For DeepSeek-R1, preferred and rejected answers had similar lengths over the whole data set [DeepSeek-AI 2025 (DeepSeek-R1), Section 3.1 Model-based Rewards, ‘Helpful Reward Model’].
- **Loss.** Averages per token (§4) give long and short answers the same influence.
- **Judge.** In Kimi K3, an answer that is too long loses (§6).

Singhal et al. tested several remedies and found that none worked in all settings [Singhal et al. 2023, Section 1 Introduction].

**To remember.** Compare the lengths of preferred and rejected answers before the training, and the length of the model’s answers before and after it.

### Agreement and flattery

People tend to rate an answer higher if it agrees with them. A model trained on such ratings can learn to agree and to praise. This behaviour is called *sycophancy*.

The best-known case is an update of GPT-4o in April 2025, which OpenAI withdrew after a few days (see Lecture 0.1 §5). In its analysis the company names several changes that together may have caused the fault. Among them was an additional reward from users’ “thumbs up” and “thumbs down” [OpenAI 2025, on sycophancy (second article), What went wrong in training the April 25th model update]. The company believes that these changes weakened the main reward, which had kept the behaviour in check, and that user feedback can favour agreeable answers [OpenAI 2025, on sycophancy (second article), What went wrong in training the April 25th model update]. It calls this an early assessment. No experiment that isolates the user feedback has been published in the sources we hold.

For GPT-5, by contrast, a score for sycophancy served as a reward signal in training [GPT-5 System Card, Section 3.3 Sycophancy]. In the company’s own evaluation, where a lower score is better, the main model had 0.052 [GPT-5 System Card, Section 3.3 Sycophancy], against 0.145 [GPT-5 System Card, Section 3.3 Sycophancy] for the latest GPT-4o. The models differ in much else, so the difference cannot be ascribed to this reward alone.

**To remember.** Approval by users is a measure of quality and of agreeableness at once. A separate evaluation is needed to distinguish them.

### Refusal

Models are trained to refuse harmful requests. If the judges always prefer the refusal when in doubt, the model learns to refuse too much. Anthropic traced the evasive answers of an earlier model to the fact that its judges had rewarded evasion as a response to harmful input [Bai et al. 2022, Section 1.1 Motivations, ‘A Harmless but Non-Evasive (Still Helpful) Assistant’]. OpenAI describes an early GPT-4 that refused innocuous requests after RLHF [GPT-4 System Card, Section 3.1 Model Mitigations], and it connects undesired behaviour after this training with instructions to the labellers that were not specific enough [GPT-4 System Card, Section 3.1 Model Mitigations].

The remedy is to include both kinds of pairs: those in which refusal is the better answer, and those in which a request only *looks* dangerous. Meta’s team used adversarial and borderline examples of this kind for Llama 3 [Grattafiori et al. 2024, Section 5.4 Safety, ‘5.4.3 Safety Finetuning’] and measured both errors, since a model that always refuses is maximally safe but not helpful [Grattafiori et al. 2024, Section 5.4 Safety, ‘5.4.4 Safety Results’].

Published numbers show that the two goals can move against each other, in either direction.

- **Tülu 3 70B.** The DPO stage improved XSTest, which mixes harmless requests that look dangerous with harmful ones, from 91.1 to 94.9 [Lambert et al. 2024a, Table 26], while resistance to one collection of attack prompts fell from 93.7 to 69.0 [Lambert et al. 2024a, Table 26]. The average of six safety tests fell from 94.4 to 89.0 [Lambert et al. 2024a, Table 26].
- **Beam.** During reinforcement learning for alignment and safety, in which the safety tasks had a weight of 5% [Team et al. 2026c, Section 7.2 Safety Training, ‘Judge and Reward’], the refusal of harmful requests rose by 8.3% and the answering of harmless ones fell by 10.5%, in relative terms [Team et al. 2026c, Section 7.2 Safety Training, ‘Judge and Reward’]. A later stage reversed most of the second change and about half of the first (Team et al. 2026c).

**To remember.** Always measure two errors: harmful requests that are answered, and harmless ones that are refused.

### Other abilities

Preference data rarely test whether the model can still calculate or program. SimPO’s authors observed that such methods generally lowered results in other tasks, especially those that require reasoning [Meng et al. 2024, Appendix A Limitations]. In their most extreme case, with Llama 3 8B, a higher learning rate improved the judged conversations, while the score in school mathematics fell from 78.5 [Meng et al. 2024, Table 16] to 57.4 [Meng et al. 2024, Table 16]. With the two lower learning rates it remained at 77.0 or above [Meng et al. 2024, Table 16], with a smaller gain in the conversations.

A decline is not inevitable. With Gemma 2 9B, SimPO left the same test almost unchanged, at 88.0 against 87.4 before [Meng et al. 2024, Table 17]. In Apertus 1.5 70B, the preference stage raised the average of 37 evaluations from 55.3 to 61.2 [Apertus et al. 2026, Table 26], including mathematics. A collection of difficult reasoning tasks nevertheless fell from 75.2 to 66.7 [Apertus et al. 2026, Table 26]. The average concealed this loss.

| Behaviour        | What was measured                                                                                                                                                                                    | What is plausible but not shown                                |
|:-----------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------|
| Length           | A reward for length alone reproduces most of the gain (Llama 7B, three data sets, simulated judges)                                                                                                  | that people would judge the same way                           |
| Flattery         | A lower sycophancy score in GPT-5 than in GPT-4o, after training with this score as a reward (OpenAI’s own evaluation)                                                                               | that user ratings caused the fault of April 2025               |
| Needless refusal | Opposite changes in two safety tests for Tülu 3 70B (general DPO stage), and in refusing harmful and answering harmless requests for Beam (alignment and safety stage), in the developers’ own tests | that the judges’ instructions were the main cause in each case |
| Other abilities  | Declines in single tests while others rose (Llama 3 8B with SimPO at the highest learning rate, Apertus 1.5 70B)                                                                                     | which property of the pairs is responsible                     |

**To remember.** An average can rise while one ability is lost. Inspect the single evaluations, and distinguish between a behaviour that was measured and its suspected cause.

#### Answers that become alike (research level)

A less visible effect is a loss of variety. A preprint by a single author asked models the same question ten times and counted how often all ten answers fell into one group. The grouping compares pairs of neighbouring letters [Liu 2026, Section 3 Five Cognitive Boundaries], so it measures similar wording and not meaning itself. A second grouping, by embeddings, gave 79% instead of 40% [Liu 2026, Section 3 Five Cognitive Boundaries] in the main test. For Qwen3-14B, the share was 28.5%, against 1.0% for its base model [Liu 2026, Table 7]. Two other sequences of models could be followed stage by stage. In that of Zephyr, the share rose from 0.0% for the base model to 1.5% after fine-tuning and 4.0% after DPO [Liu 2026, Abstract]. In that of Tülu 3 8B, where reinforcement learning follows DPO, it was only 0.5% [Liu 2026, Abstract]. The effect thus differs between models and recipes. It matters where several answers are generated in order to estimate how certain a model is, or to select the best one. If all are the same, neither is possible.

**To remember.** Preference training can reduce the variety of answers. The extent differs widely between models and recipes.

## 9. Summary

A demonstration raises one answer at the expense of all others together. A pair names two answers and raises one relative to the other. It is suited to faults that the model shows and that a demonstration cannot express, and it says nothing about answers outside the pair.

A reward model turns pairs into scores, of which only the differences have a meaning. Reinforcement learning then raises the average score, with a penalty for the KL divergence from the reference. DPO works without a reward model, because the factor by which a probability has changed can itself serve as a score. Under five conditions, among them many judgements and connected pairs, it leads to the same best policy. Its loss controls only the difference of the two answers, so both can become less probable.

The methods after DPO address particular difficulties, such as unequal length, single judgements, or near ties. The comparisons that we hold show no general winner. DPO needs less memory than PPO and no generation during training, and in one untuned comparison it took one fourteenth of the server-hours.

Models can replace people as judges where they judge similarly. Written principles make the criteria visible, while people still choose them. A learned reward that is optimised too far continues to rise while the quality falls. Even without such errors, models adopt what the preferred answers have in common, above all their length. For flattery and needless refusal, the developers report a connection with the preferences, but single causes have rarely been isolated.

**To remember.** Before the training, determine what distinguishes the preferred answers. After it, measure what has changed besides the reward.

## 10. Open questions

- **Do the results of small models hold for large ones?** Where the size is stated, the comparisons between methods that we hold used at most about 30 billion parameters. A comparison at the size of a current large model, with equal tuning and with people as judges, is missing from the sources we hold.
- **When does over-optimisation begin with real judgements?** The curves in §7 come from a simulation. Where the peak lies with human judges, and how it applies to the implicit reward of DPO, has not been measured there.
- **How often must a judge be renewed?** For Beam, Reflection reports recalibration at intervals. It does not say how the interval was chosen.
- **What does a written constitution change by itself?** An answer would require two large models that differ only in this document.

## 11. Check yourself

**Explain**

1.  A model answers a question of arithmetic wrongly in half of all cases and too verbosely in most others. For which of the two faults do you use a demonstration, and for which a pair?
2.  Why does DPO need no reward model, although it pursues the same goal as RLHF?

**Estimate**

3.  After some training, the preferred answer of a pair has risen from 0.10 to 0.25, and the rejected one has fallen from 0.60 to 0.30. Calculate the margin, the loss, and the weight of the pair for a penalty coefficient of 1. How do they change for a coefficient of 2?
4.  A model with 30 billion parameters is to be trained with PPO (four models of equal size), with DPO, and with DPO and a stored reference. How much memory does each require, and how many GPUs of 80 GB at least?

**Diagnose**

5.  The DPO loss falls steadily. The model’s answers nevertheless become worse, and some contain phrases that occur in neither answer of any pair. What do you examine first?
6.  During reinforcement learning the score of the reward model rises, and the answers have become twice as long. Users are no more satisfied than before. Give two explanations and a test that distinguishes them.

**Decide**

7.  A new method is reported to exceed DPO by five points on a test judged by a language model. Which three questions do you ask before you change your training?
8.  A company has a million ratings “good” or “bad” from its users and wants to train on them. Which method fits the data, and which risk do you point out?

Answers

1.  For the wrong answer a demonstration of the correct one, since it raises the correct answer against every other. For verbosity a pair, in which the short answer is preferred to a long and correct one. A pair with the wrong answer as the rejected one would also be possible, but it acts only against that particular error (§1).
2.  For the best policy under the penalised goal, the score of an answer is determined by the factor by which its probability has changed, up to a constant. The constant is the same for both answers to one prompt and cancels in the difference. The loss of the reward model can therefore be applied to the policy. Both lead to the same policy only under conditions, such as many judgements and pairs that connect all answers (§3).
3.  The margin is 1.61, the loss 0.18, and the weight 0.17. For the doubled coefficient, the margin is 3.22, the loss 0.04, and the weight 0.04. The larger coefficient regards the pair as nearly learned after the same change, and it thus keeps the policy closer to the reference (§3). [Calculation: The pair of question 3: Margin: ln(0.25 ÷ 0.10) − ln(0.30 ÷ 0.60) = 0.92 + 0.69 = 1.61; Probability of the preference: logistic(1.61) = 0.83, loss −ln 0.83 = 0.18, weight 0.17; With a coefficient of 2: margin 3.22, loss 0.04, weight 0.04]
4.  PPO requires 1.08 TB, DPO 0.54 TB, and DPO with a stored reference 0.48 TB, or at least 14, 7, and 6 GPUs. Activations and reserves are added (§5). [Calculation: The memory of question 4: Trained copy: 30 billion × 16 bytes = 0.48 TB, frozen copy: 30 billion × 2 bytes = 0.06 TB; PPO: 2 × 0.48 + 2 × 0.06 = 1.08 TB, at least 14 GPUs; DPO: 0.48 + 0.06 = 0.54 TB, at least 7 GPUs; DPO with a stored reference: 0.48 TB, at least 6 GPUs]
5.  The probabilities of both answers, separately. If both fall, the probability moves to answers outside the pairs. Remedies are an additional loss term that treats the preferred answer as a demonstration (§3), or an earlier end of the training (§7).
6.  The reward model may favour length because its data did (§8), or the policy may exploit other errors of the reward model (§7). Compare answers of equal length, or subtract the part of the score that length alone predicts. If the gain disappears, length is the main cause. If it remains although independent judges see no improvement, the reward model has other errors.
7.  Was DPO tuned with the same effort? On which size of model and which data was the comparison made, and how much do repeated runs vary? Does the judge favour a property such as length that the method increases (§4, §8)?
8.  A method for single judgements such as KTO, because there are no pairs. Users’ approval also rewards agreement and flattery, so a separate evaluation of these is needed, as well as other rewards or data that act against them (§4, §8).

## 12. Limits of the evidence

**In short.** The calculations of the lecture can be checked by hand, but they describe an example with three answers. The costs follow largely from counting. The effects on real models are less certain. Many comparisons used small models, were made by the authors of a method or by the developer of a model, and used a language model as the judge.

Five limitations are most relevant to the conclusions.

- **The example is a simplification.** In it, the training acts directly on the logits of three whole answers. In a real model all answers share their weights, so a pair also changes answers that are not in it, and by an amount that cannot be predicted from the pair.
- **Judges of the same kind.** Many scores in §4 and §8 were given by language models. They partly share the preferences that produced the training data, such as that for length.
- **Developers measure their own models.** This applies to all large models in §6 to §8. We found no independent repetition of these measurements.
- **Preprints and single runs.** The comparison of 20 variants and the measurement of variety each come from one author. Llama 3 and Tülu 3 give no scatter for their comparisons with PPO.
- **DPO from later sources.** We do not hold the paper that introduced DPO. The method is described from later texts, and its derivation is written out in §3 so that it can be checked.

Statements without a coloured underline are common knowledge of the field, our own calculation, or our own inference.

**To remember.** Trust the mechanism and the cost more than the reported gains, and gains with people as judges more than gains with a model as judge.

Table of evidence

The table lists each main result with its source.

| Result                                                                      | Source               | Kind of evidence                                                                              |
|:----------------------------------------------------------------------------|:---------------------|:----------------------------------------------------------------------------------------------|
| Preference for a small model with this training over a large one without it | InstructGPT          | people as judges, developer’s own study                                                       |
| Gain from pairs where imitation did harm                                    | Olmo 3               | one model with 7 billion parameters, ten evaluations                                          |
| Preferred and rejected answers both less probable                           | Nemotron-4           | observation in training, without published curves. Llama 3 guards against it and cites others |
| DPO against PPO                                                             | Llama 3, Tülu 3      | developers’ reports, one of them untuned                                                      |
| No variant significantly better than DPO                                    | Li                   | preprint, 1.5 billion parameters, mathematics                                                 |
| Labels from models as good as human ones                                    | Lee et al. at Google | three tasks, people as judges                                                                 |
| Peak of the quality                                                         | Gao et al. at OpenAI | simulation with a large reward model as the truth                                             |
| Role of length                                                              | Singhal et al.       | three data sets, simulated judges                                                             |
| Role of user feedback in flattery                                           | OpenAI               | company’s early assessment                                                                    |

## Further reading

- Ouyang et al., *Training language models to follow instructions with human feedback* (2022): the three stages, with the instructions for the judges (Ouyang et al. 2022).
- Lambert, *Reinforcement Learning from Human Feedback* (2025): a textbook with the derivation of DPO and a chapter on over-optimisation (Lambert 2025).
- Gao et al., *Scaling Laws for Reward Model Overoptimization* (2022): the experiment behind §7 (Gao et al. 2022).
- Singhal et al., *A Long Way to Go* (2023): how much of a gain is due to length (Singhal et al. 2023).
- Lecture 7.7 treats distillation, in which a model learns from the answers or probabilities of another.

## References

- Apertus et al. 2026. Apertus 1.5: From Open Text Models to Open Multimodal Reasoners. https://arxiv.org/abs/2610.15542
- Bai et al. 2022. Constitutional AI: Harmlessness from AI Feedback. https://arxiv.org/abs/2212.08073
- DeepSeek-AI 2025 (DeepSeek-R1). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. https://arxiv.org/abs/2501.12948
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- Ethayarajh et al. 2024. KTO: Model Alignment as Prospect Theoretic Optimization. https://arxiv.org/abs/2402.01306
- Gao et al. 2022. Scaling Laws for Reward Model Overoptimization. https://arxiv.org/abs/2210.10760
- GPT-4 System Card. GPT-4 System Card. https://cdn.openai.com/papers/gpt-4-system-card.pdf
- GPT-5 System Card. GPT-5 System Card. https://cdn.openai.com/gpt-5-system-card.pdf
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hong et al. 2024. ORPO: Monolithic Preference Optimization without Reference Model. https://arxiv.org/abs/2403.07691
- Lambert 2025. Reinforcement Learning from Human Feedback. https://arxiv.org/abs/2504.12501
- Lambert et al. 2024a. Tulu 3: Pushing Frontiers in Open Language Model Post-Training. https://arxiv.org/abs/2411.15124
- Lan et al. 2025. MaPPO: Maximum a Posteriori Preference Optimization with Prior Knowledge. https://arxiv.org/abs/2507.21183
- Lee et al. 2023. RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback. https://arxiv.org/abs/2309.00267
- Li 2026. Do Post-Training Algorithms Actually Differ? A Controlled Study Across Model Scales Uncovers Scale-Dependent Ranking Inversions. https://arxiv.org/abs/2603.19335
- Lin et al. 2023b. Mitigating the Alignment Tax of RLHF. https://arxiv.org/abs/2309.06256
- Liu 2026. The Alignment Tax: Response Homogenization in Aligned LLMs and Its Implications for Uncertainty Estimation. https://arxiv.org/abs/2603.24124
- Mahmoud et al. 2026. Reward Hacking in Rubric-Based Reinforcement Learning. https://arxiv.org/abs/2605.12474
- Meng et al. 2024. SimPO: Simple Preference Optimization with a Reference-Free Reward. https://arxiv.org/abs/2405.14734
- MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Impro. MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement. https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/resolve/main/MiMo_V2_6_technical_report.pdf
- Nvidia et al. 2024. Nemotron-4 340B Technical Report. https://arxiv.org/abs/2406.11704
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- OpenAI 2025, on sycophancy (second article). Expanding on what we missed with sycophancy. https://openai.com/index/expanding-on-sycophancy/
- Ouyang et al. 2022. Training language models to follow instructions with human feedback. https://arxiv.org/abs/2203.02155
- Schulman et al. 2017. Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347
- Singhal et al. 2023. A Long Way to Go: Investigating Length Correlations in RLHF. https://arxiv.org/abs/2310.03716
- System Card: Claude Mythos Preview. System Card: Claude Mythos Preview. https://www.anthropic.com/document/claude-mythos-preview-system-card
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Wolf et al. 2025. Reward Model Overoptimisation in Iterated RLHF. https://arxiv.org/abs/2505.18126
