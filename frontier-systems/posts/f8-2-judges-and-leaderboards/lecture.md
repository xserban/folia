# Leaderboards and LLM judges

Source: https://xserban.github.io/folia/frontier-systems/posts/f8-2-judges-and-leaderboards/ · Version 0.19 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Singh et al. 2025, Section 2.1 Introduction to the Arena Score], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how models are evaluated when no program can decide whether an answer is right. It follows a few votes between three models to a rating, compares a judge’s grades with those of people, and corrects the judge’s score step by step. The lecture builds on 8.1 (standard error and interval of a score) and refers to 6.2 (reward models).*

## Introduction

Lecture 8.1 assumed that every answer had been graded correctly. For a calculation or a program with tests, this is a reasonable assumption, because a second program can compare the answer with a solution. For many uses of a language model no such answer key exists. Whether a summary is faithful, whether an explanation helps, or which of two letters is better written cannot be decided by comparing texts character by character.

Two procedures take the place of the answer key. In the first, people see two answers to the same prompt and vote for one of them. Many such votes are converted into a *rating* for each model, and the ratings form a public *leaderboard*. In the second, a language model grades the answers. It is called an *LLM judge*, or *judge* for short. Both procedures give a number with a decimal place, and both can be wrong in ways that the number does not show.

The lecture asks three questions. How do votes become a rating, and what does the rating assume? What is a judge’s score worth, and how can its errors be recognised? And how can a small number of grades by people correct a judge that has graded thousands of answers?

**Two running examples.** The first consists of fifty invented votes between three models, A, B, and C. The second continues the evaluation of Lecture 8.1: 200 questions, of which Model A answered 124 correctly (62%) and Model B 136 (68%). People graded these answers, and their grades count as the truth. Now a judge grades the same answers, and then 10,000 further answers of Model A that nobody else has graded. Five of the 200 questions belong to each of 40 texts. Our calculations ignore this, and §5 says what it changes. All votes and grades are invented, and they were chosen so that each effect becomes visible.

**Outline.** The background defines the words. §1 follows the votes to a rating and shows what happens when the assumptions of the rating fail. §2 discusses public leaderboards: selection among several versions, unequal data, deliberate manipulation, and a disputed audit. §3 compares the judge’s grades with those of people, and §4 collects the known errors of judges. §5 corrects the judge step by step and explains how much such a correction can save. §6 helps to choose a procedure. A summary, open questions, exercises, and the limits of the evidence follow (§7 to §10).

**To remember.** A vote says which answer was preferred, and a judge says what it takes to be right. Neither is an answer key, so each needs a check against something more reliable.

## Background: vote, grade, and reference

**In short.** A vote compares two answers. A grade assesses one answer. The grades against which a judge is checked are called the reference, and they usually come from people.

A *vote* states which of two answers to the same prompt is better. It says nothing about how good either of them is. Leaderboards also call a vote with its two answers a *battle*. Votes can end in a tie. For simplicity, our examples contain none.

A *grade* assesses a single answer. In this lecture it is either “right” or “wrong”. An answer to an open question can be graded in the same way if it is divided into criteria, each of which is met or not.

The *reference* is the set of grades that are treated as true. It comes from people or, where one exists, from a program. Sources also speak of gold labels or ground truth. People make errors and disagree with one another (see Lecture 6.2 §1), so a judge can be shown to agree with the reference, but not to be better than it.

*Bias* is an error that keeps its direction when the evaluation is repeated with other questions. The standard error and the 95% interval (see Lecture 8.1 §1) describe only the chance in the selection of questions. A larger sample reduces chance and leaves the bias unchanged.

**To remember.** More questions make an interval narrower. They do not move it towards the truth if the grader has a bias.

## 1. From votes to a rating

**In short.** The share of votes that a model wins depends on its opponents. A rating removes this influence: it assigns one number to each model such that the difference between two numbers predicts how often one is preferred to the other. A difference of 100 points means about 64% of the votes. A rating is uncertain by about 12 points after 3,000 votes, and it holds only for the mixture of prompts and voters from which it was obtained.

A leaderboard has to order models that have met different opponents different numbers of times. A small example shows the difficulty and its solution.

### Forty votes between three models

The votes are invented.

| Pair        | Votes | Result              |
|:------------|------:|:--------------------|
| A against C |    30 | A wins 24, C wins 6 |
| B against A |    10 | B wins 6, A wins 4  |
| B against C |     0 | not compared        |

Model A has won 28 of its 40 votes, or 70%, and Model B 6 of 10, or 60%. By the share of wins, A is first. Yet B won the majority of the votes in which the two met. The high share of A results from its 30 votes against C, a weak opponent that B never met.

The remedy is to take the opponents into account. The *Bradley–Terry model*, published in 1952, gives each model a positive number, its *strength*. The probability that one model wins against another is its own strength divided by the sum of both. This is the assumption on which everything else in this section rests. The same model relates the scores of a reward model to preferences (see Lecture 6.2 §2).

We may choose one strength freely, because only ratios matter. Let C have the strength 1. A won four votes for each one that C won, so A receives the strength 4. B won 1.5 votes for each one of A, so B receives 1.5 × 4 = 6. The order is now B, A, C.

> **Calculation.** Ratings from forty votes: C receives the strength 1; A against C: 24 to 6, or 4 to 1, so A has the strength 4; B against A: 6 to 4, or 1.5 to 1, so B has the strength 1.5 × 4 = 6; Test: 4 ÷ (4 + 1) = 80%, and 6 ÷ (6 + 4) = 60%, as counted; B against C: 6 ÷ (6 + 1) = 86%

The strengths also make a prediction for the pair that never met. B should win against C with a probability of 6 ÷ 7, or 86%.

Leaderboards do not publish strengths but *points*, on a scale taken from chess: 400 times the logarithm (to base 10) of the strength. Ratios of strengths then become differences of points. In the example, C has 0, A has 241, and B has 311 points. Chatbot Arena, the best-known leaderboard of this kind, later called LMArena, ranks models by such a score [Singh et al. 2025, Section 2.1 Introduction to the Arena Score]. It adds a constant of 1,000, which has no influence on the differences.

> **Calculation.** Strengths as points: A: 400 × log 4 = 400 × 0.602 = 241; B: 400 × log 6 = 400 × 0.778 = 311; C: 400 × log 1 = 0

| Difference in points          |   0 |  17 |  50 | 100 | 200 | 400 |
|:------------------------------|----:|----:|----:|----:|----:|----:|
| Votes won by the higher model | 50% | 52% | 57% | 64% | 76% | 91% |

Even 100 points, a considerable distance on a leaderboard, mean that people prefer the lower model in more than a third of the votes.

**To remember.** A share of wins is meaningless without the opponents. A difference in rating translates into a share: 100 points are about 64%.

### Votes that do not fit together

Ten more votes are now cast between B and C. The strengths predict that B wins eight or nine of them. B wins only six.

No three strengths reproduce all results exactly any more. The method chooses the strengths under which the observed votes are *most probable* (the maximum-likelihood estimate). For the Bradley–Terry model this has a simple consequence: the ratings are chosen so that the predicted number of wins of each model equals its actual number.

> **Calculation.** Ratings from fifty votes: Strengths found by repeated improvement: A 3.10, B 2.73, C 1; Points: 197, 174, and 0; Wins of A that these ratings predict: 30 × 0.756 + 10 × 0.532 = 28, as counted; B: 10 × 0.468 + 10 × 0.732 = 12, as counted

| Pair        | Observed | Predicted by the new ratings |
|:------------|---------:|-----------------------------:|
| A against C |      80% |                          76% |
| B against A |      60% |                          47% |
| B against C |      60% |                          73% |

The new ratings are 197 for A, 174 for B, and 0 for C. A is ahead of B, although B won six of their ten votes. The moderate result of B against the weak Model C counts against B.

**Figure 1.** Ratings of three models, calculated from the votes between each pair. With the ten votes between B and C, B falls below A, although it won the majority of the votes against A. *Try:* let B win nine of the ten votes against C, and find the number at which the order changes. *Simplified:* all votes are invented, ties are excluded, and the intervals of the ratings are not drawn.

In Figure 1 the result of these ten votes can be changed. The rating of A moves too, although A takes no part in them. In a rating, every vote influences all models that are connected by comparisons.

**To remember.** A rating is the best compromise between all votes. It can contradict the direct comparison of two models.

The Bradley–Terry model as a formula, and how the ratings are found

With the strengths $s_A$ and $s_B$, the probability that A wins is $s_A/(s_A + s_B)$. With ratings $r = 400 \log_{10} s$, this becomes

$$
P(\text{A wins}) = \frac{1}{1 + 10^{(r_B - r_A)/400}} .
$$

The score of a reward model in Lecture 6.2 §2 is the natural logarithm of such a strength.

To find the strengths, one starts with equal values and repeats one step for each model until nothing changes: its new strength is its number of wins, divided by the sum over all its votes of $1/(\text{own strength} + \text{strength of the opponent})$. Each step makes the observed votes more probable or leaves them equally probable. The usual implementation is a logistic regression with the same result.

A finite solution requires that the models cannot be divided into two groups of which one won every vote against the other. A model that has never lost would otherwise receive an infinite rating.

The older *Elo* method updates two ratings after each vote. Its result depends on the order of the votes. Chatbot Arena used it at first and then changed to the fit over all votes [Singh et al. 2025, Section 2.1 Introduction to the Arena Score].

**To remember.** The fit uses all votes at once. It fails if a group of models has never lost to the others.

### The uncertainty of a rating

Votes are a sample, as questions are. How far would the ratings move with other votes?

After the fifty votes, A leads B by 22 points (196.5 against 174.4 before rounding). The 95% interval of this difference extends 172 points to each side. The example shows how a rating is calculated, and nothing about which model is better.

> **Calculation.** Interval of the difference between A and B: Weight of a pair: votes × predicted share × (1 − predicted share); Direct votes: 10 × 0.468 × 0.532 = 2.49; By way of C: 30 × 0.756 × 0.244 = 5.53 and 10 × 0.732 × 0.268 = 1.96, together 1 ÷ (1 ÷ 5.53 + 1 ÷ 1.96) = 1.45; Standard error: 173.7 ÷ √(2.49 + 1.45) = 87.5 points, where 173.7 = 400 ÷ ln 10; 1.96 × 87.5 = about 172 points to each side

For real leaderboards, a simple estimate is available. A model that has met opponents of equal strength in 3,000 votes has a standard error of about 0.9 percentage points in its share of wins. Near 50%, one percentage point corresponds to about 7 rating points. The standard error of the rating is therefore about 6 points, and the interval extends 12 points to each side. The number of votes stands under a square root: with 1,000 votes the interval is ± 22 points, and with 30,000 votes ± 4. The lead of one model over another contains the chance of both ratings. If each is uncertain by 12 points and the two ratings rest on different votes, the lead is uncertain by about 18 (12.4 × √2).

> **Calculation.** Standard error of a rating with 3,000 votes: Share of wins near 50%: √(0.5 × 0.5 ÷ 3,000) = 0.91 percentage points; Near 50%, one percentage point of wins corresponds to 6.95 rating points; 0.91 × 6.95 = 6.3 rating points; 1.96 × 6.34 = 12.4 points to each side

This estimate assumes independent votes, opponents with known ratings, and pairs of equal strength. Votes between very unequal models contain less information, because their result is almost certain in advance. If the same people cast many votes, the votes belong together, and the interval becomes wider (see Lecture 8.1 §5).

A direct test was carried out by Singh et al. in 2025. They entered the same model twice under two names. The copies received 1,052 and 1,069 points, with four other models between them [Singh et al. 2025, Section 3.3 Real-world Chatbot Arena Experiment]. With stated intervals of about ± 21 points for each rating, a difference of up to about 30 points is compatible with chance. The four models between the copies show the consequence for ranks: where many models lie close together, a small and accidental difference in points changes the rank by several places.

**To remember.** Read the interval and not the rank. A rating based on 3,000 votes is uncertain by about 12 points in either direction, and the difference between two such ratings by about 18 if they rest on different votes.

### When one number is not enough

The interval describes chance only. The model itself can also be wrong, because it assumes that one number for each model explains all votes.

**Preferences can form a circle.** Suppose that A wins 70% of its votes against B, B wins 70% against C, and C wins 70% against A, with equally many votes for each pair. This is possible if each model is strong in something else. The rating gives all three the same number of points and predicts 50% for each pair. Every prediction is then wrong by 20 percentage points, and no number of votes corrects it.

**The rating depends on the mixture of prompts.** Suppose that B is preferred to A in 70% of conversations, but in only 30% of programming tasks. If both kinds of prompts are equally frequent, the models are level. If four fifths are conversations, B leads by 85 points. Neither model has changed.

> **Calculation.** B against A with two kinds of prompts: Half conversation, half programming: 0.5 × 70% + 0.5 × 30% = 50%, or 0 points; Four fifths conversation: 0.8 × 70% + 0.2 × 30% = 62%, or 400 × log(62 ÷ 38) = 85 points

The second case is relevant in practice, because the prompts on a leaderboard are what its visitors happen to ask. On Chatbot Arena, the share of prompts from more complex categories such as mathematics and programming has increased over the years [Singh et al. 2025, Section 4.2 Risk of Potential Overfitting]. A model that was withdrawn early keeps a rating from the older mixture. Its place beside a newer model then rests on the assumption that the mixture does not matter.

To detect such failures, compare the predicted with the observed share for each pair, as in the table above, and calculate separate ratings for separate kinds of prompts.

**To remember.** A rating belongs to a mixture of prompts and voters. If your use differs from this mixture, look for a rating by category or compare the models on your own prompts.

## 2. Public leaderboards

**In short.** A published rating can be too high because it was selected as the best of several. Leaderboards can also differ in how often they show each provider’s models and in the data that the providers receive, and votes can be cast to move a model. An audit of 2025 reported such differences on Chatbot Arena. The extent of the problem is disputed.

The previous section treated the votes as a fair sample. On a public leaderboard, the providers of the models take part, and they have an interest in the result. The statistics alone show how this can shift a rating, without any dishonest vote.

### The best of several versions

A provider can submit several versions of a model under code names and publish only the one with the highest score. What does this do to the published score?

Consider first ten versions that are in truth equal, each rated with 3,000 votes. Their scores differ by chance, with a standard error of 6.3 points. The highest of ten such scores lies on average 1.54 standard errors above the true value, or 9.8 points. Nothing has improved. With 30,000 votes for each version the gain falls to 3.1 points, and with ever more votes it disappears.

> **Calculation.** The best of ten equal versions: The largest of ten normal values lies 1.54 standard errors above the mean on average; 1.54 × 6.34 = 9.8 points; With 30,000 votes each: 1.54 × 2.01 = 3.1 points

Usually the versions differ in reality as well. If their true ratings are spread around the average with a standard deviation of 20 points, the best of ten is published 32 points above the average. About 29 of these points are a real advantage on this leaderboard, and only 3 are chance. More votes do not remove this gain, because the provider has truly found the version that the leaderboard’s visitors prefer. Whether it is also better elsewhere is a separate question.

> **Calculation.** The best of ten different versions: Spread of the measured scores: √(20² + 6.34²) = 20.98 points; 1.54 × 20.98 = 32.3 points; Real part: 32.3 × 20² ÷ 20.98² = 29.3 points; Chance: 32.3 × 6.34² ÷ 20.98² = 3.0 points

**Figure 2.** Scores of equal versions with 3,000 votes each (grey), and the best of ten such scores (coloured). The best lies 9.8 points above the common true rating. The dashed line marks a competitor that is in truth 20 points better and submits only one version. *Try:* let the versions differ and observe how often the best of them overtakes the competitor. *Simplified:* scores follow a normal distribution, all models have 3,000 votes, and the versions are independent.

As Figure 2 shows for a competitor whose own score varies by chance as well, ten equal versions overtake one that is 20 points better in 8% of cases. If the versions differ by a standard deviation of 20 points, this happens in 81%, although the average version is weaker.

Two different questions must therefore be separated. *Is the published number too high for the published version?* Only by the part that is due to chance. Votes that are collected after the selection remove this part if they are counted alone, because they are a new sample. *Is the comparison between providers fair?* Not if one could choose among ten versions and the other could not.

**To remember.** Ask how many versions were tested, and whether the published score rests on votes collected after the selection.

The gain from selection as a formula

Let $E$ be the standard error of one score, $S$ the standard deviation of the true ratings of the versions, and $m_N$ the expected largest of $N$ independent values from the standard normal distribution. The published score lies on average

$$
m_N \sqrt{S^2 + E^2}
$$

above the average of the versions. The share $S^2/(S^2 + E^2)$ of it is real and the rest chance. The factor $m_N$ is 0.56 for two versions, 1.54 for ten, 2.00 for 27, and 2.25 for fifty.

Singh et al. use the approximation $\sqrt{2 \ln N}$ [Singh et al. 2025, I.2 Identical Variants ( σ true = 0 sigmatexttrue=0 ), ‘I.2.1 Extreme - value uplift’] instead. It is an upper bound that the factor approaches slowly: 2.15 instead of 1.54 for ten versions, and 2.80 instead of 2.25 for fifty. Their estimates of the gain are therefore somewhat larger than ours.

**To remember.** The gain grows quickly with the first versions and slowly afterwards. Two to ten versions account for most of it.

### Unequal votes and unequal data

A leaderboard decides which models it shows how often. A model that is shown more often has a more precise rating, and its provider can learn more from the votes and prompts.

According to an audit of Chatbot Arena by Singh et al., a provider that offers its model through its own interface sees all prompts that are sent to it [Singh et al. 2025, Section 4.1 Disparity in access to Chatbot Arena Data]. A provider whose model is hosted by a third party could use public data or request 20% of the data on its models [Singh et al. 2025, Section 4.1 Disparity in access to Chatbot Arena Data]. The authors estimated that Google received 19.2% and OpenAI 20.4% of all prompts [Singh et al. 2025, Section 1 Introduction], whereas 41 fully open models together received 8.9% [Singh et al. 2025, Section 1 Introduction]. Another 83 models with open weights received 29.7% [Singh et al. 2025, Abstract]. These shares depend on how many models a provider has on the site as well as on how often each is shown.

Is such data useful? The same authors fine-tuned a model with 7 billion parameters on different mixtures and compared its answers with those of Llama 3.1 8B. When the share of data from the Arena rose from 0% to 70%, its win rate on ArenaHard, a test made of Arena prompts, rose from 23.5% to 49.9% [Singh et al. 2025, Section 1 Introduction]. On MMLU, a general test of knowledge, it changed from 66.5% to 65.9% [Singh et al. 2025, Section 4.2 Risk of Potential Overfitting]. The model had adapted to the leaderboard’s prompts without a measurable gain in general knowledge. Two limits apply. Each mixture was trained only once, as far as the paper states, and the win rate was assigned by a language model, which may favour a certain style (§4).

**To remember.** A gain on the prompts of a leaderboard is a gain on these prompts. Look for a second evaluation of a different kind before you call it an improvement.

### Votes cast on purpose

Since every vote influences all ratings, a model can be moved by votes in which it does not take part. In §1, votes between B and C changed the position of A. Fleisig et al. examined in 2026 how far this can be used deliberately, on a public data set of more than 100,000 votes from LMArena [Fleisig et al. 2026, Section 3 Methods] with 55 models. They changed the data on their own computers and did not touch the live ranking [Fleisig et al. 2026, Limitations].

- **Strategic votes.** To move a model up by two or three places, for a large part of the models additional votes amounting to less than 2% of the data set sufficed [Fleisig et al. 2026, Section 4.1 Strategic Voting].
- **Additional models.** Ten copies [Fleisig et al. 2026, Figure 2] of a model that loses to the favoured one but wins against its rivals raised it by up to 15 places, and usually by 1 to 7 [Fleisig et al. 2026, Section 4.2 Strategic Nomination].
- **Selected prompts.** Many prompts in a language in which the favoured model is strong have a similar effect, and every single vote can be honest.

The result on votes assumes that the attacker can recognise the anonymous models [Fleisig et al. 2026, Limitations]. According to the authors, existing methods of recognition suffice for one of the two strategies tested [Fleisig et al. 2026, Section 4.1 Strategic Voting]. The necessary number of votes grows roughly in proportion to the size of the data set [Fleisig et al. 2026, Section 5 Attack Feasibility], so a leaderboard with millions of votes is harder to move. Operators also take measures. Chatbot Arena uses, among others, detection of malicious users, protection against bots, and limits on votes per address [Singh et al. 2025, Section 8.2 Human Voting-based Benchmarks].

**To remember.** Small differences in rank are easy to produce, by chance or on purpose. Compare a lead with the interval of the difference, which is about 1.4 times as wide as that of one rating if both are equally uncertain and rest on different votes (§1). Differences that also appear in other evaluations are harder to produce.

### An audit and its reception

In April 2025, Singh et al. published an audit of Chatbot Arena, on which much of this section rests. The authors work at Cohere and at several universities and institutes. They state themselves that some of them had submitted models to the leaderboard, and that this experience was the reason for the study [Singh et al. 2025, Section 1 Introduction].

**What was counted.** Between January and March 2025, the authors repeatedly asked the anonymous models on the site for their origin. They report an unstated policy that allowed selected providers to test many versions privately [Singh et al. 2025, Section 1 Introduction] without having to publish them. The table shows their counts in the same form for seven companies.

| Provider  |       Private versions reported | Largest share of the votes of one day |
|:----------|--------------------------------:|--------------------------------------:|
| Meta      | 43 [Singh et al. 2025, Table 2] |      18% [Singh et al. 2025, Table 5] |
| Google    | 10 [Singh et al. 2025, Table 2] |      34% [Singh et al. 2025, Table 5] |
| Amazon    |  7 [Singh et al. 2025, Table 2] |      16% [Singh et al. 2025, Table 5] |
| Cohere    |  6 [Singh et al. 2025, Table 2] |      11% [Singh et al. 2025, Table 5] |
| OpenAI    |  3 [Singh et al. 2025, Table 2] |      34% [Singh et al. 2025, Table 5] |
| xAI       |  1 [Singh et al. 2025, Table 2] |      22% [Singh et al. 2025, Table 5] |
| Anthropic |                     none listed |      16% [Singh et al. 2025, Table 5] |

Private versions on the general and the vision leaderboard (prompts with pictures) together, and the highest share of a day’s sampled votes in which one model of the provider took part, January to March 2025.

**How to read it.** Of Meta’s 43 versions, 16 were found only on the vision leaderboard [Singh et al. 2025, Section 3.1 Preferred Providers Frequently Use Private Testing]. The versions of Cohere were submitted for the study itself [Singh et al. 2025, Section 3.1 Preferred Providers Frequently Use Private Testing], and according to the authors the company had tested none before [Singh et al. 2025, Section 1 Introduction]. Four more companies had one or two versions. A further 14 private models could not be assigned to a provider [Singh et al. 2025, E.1 De-anonymizing Model Identities], so “none listed” does not mean that none existed. The three months included the release of Llama 4, and the authors believe that they may have counted too few versions for providers with fewer releases in this period [Singh et al. 2025, Section 7 Limitations]. The daily shares rest on samples of about 100 to 200 votes, and the table gives the highest day of each provider. This is again the best of several noisy values, so the true shares are probably lower (our remark).

**What the counts do not show.** Many tests do not prove a wrong score. Testing before a release is useful, and the chosen version can be a better product (our remark). Meta itself stated in its announcement that the published score of Llama 4 Maverick belonged to an “experimental chat version” [Meta 2025, Llama 4 announcement, ¶3]. The question is what a reader of the leaderboard is told.

**The operator’s position.** A policy that the operator published in December 2024 committed to a consistent sampling rate for all models [Singh et al. 2025, Section 1 Introduction], according to the audit. LMArena answered the audit publicly. Later authors point to this answer and call the extent of the concerns debated [Fleisig et al. 2026, Section 2.1 Preference-based evaluation and its vulnerabilities]. We do not hold the text of the answer (lmarena.ai/blog/our-response) and therefore cannot report its arguments. It should be read before a judgement is formed. The authors of the audit asked for scores that cannot be withdrawn and a published limit on private versions [Singh et al. 2025, Section 9 Conclusion], clear criteria for removing models, and fairer sampling that makes the ranks more certain [Singh et al. 2025, Section 9 Conclusion]. They also wanted the tested models and the sampling rates to be made public [Singh et al. 2025, Section 6 Recommendations and Guidelines for Improving Leaderboards]. In their view, some of the problems may have arisen gradually, through successive decisions and concessions [Singh et al. 2025, Section 1 Introduction]. They also acknowledged the large amount of work done by a small group of organisers [Singh et al. 2025, Section 9 Conclusion].

**To remember.** In a dispute about an evaluation, note who measured, during which period, what could not be observed, and what the other side has answered.

A leaderboard without votes: agents assigned at random

For long tasks, a comparison of two complete results takes a voter much time. Agent Arena, a platform opened in June 2026, works differently: each user with a real task receives one agent at random [Team et al. 2026h, Abstract]. The ranking uses signals such as completion and satisfaction. Since chance decides who receives which agent, the users of the agents do not differ systematically within the same period, and no opponents are needed (Team et al. 2026h).

Other questions remain. The agents are not assigned equally often, and their shares change over time [Team et al. 2026h, 2. Platform]. Since the platform and the behaviour of its users change as well, the analysis estimates a separate effect for each day [Team et al. 2026h, 3.2. Estimating the effect of agent components, ‘Per-signal scores’]. Some signals, such as praise and complaints in the users’ messages, are read by a language model [Team et al. 2026h, 3.3. Capability signals, ‘User satisfaction’], so §3 and §4 apply to them. The authors state that their results hold only for the users of this platform [Team et al. 2026h, 6. Discussion and Limitations].

**To remember.** Random assignment replaces the comparison of two answers. The signals that are counted still have to be checked.

## 3. What a judge’s score is worth

**In short.** A judge that agrees with people on 82% of the answers can still give a model 8 points too many. Agreement counts the errors and conceals their direction. It also includes the agreement that would arise by chance. Therefore a judge needs a table with both kinds of error, for every model that is compared.

Votes by people are slow, and graded answers are expensive. A language model grades thousands of answers in an hour. Its grades are useful to the extent that they correspond to those of people, and this can be measured.

### Two hundred answers graded twice

A judge receives the 200 questions with the answers of Model A and grades each answer as right or wrong. People have graded the same answers. The numbers are invented.

| Model A           | Judge: right | Judge: wrong | Sum |
|:------------------|-------------:|-------------:|----:|
| **People: right** |          114 |           10 | 124 |
| **People: wrong** |           26 |           50 |  76 |
| **Sum**           |          140 |           60 | 200 |

The two agree on 114 + 50 = 164 answers, or 82%. The judge gives Model A 140 right answers, a score of 70%. By the grades of people it is 62%.

Such a table is called a confusion matrix. The judge makes two kinds of error. It accepts 26 wrong answers and rejects 10 right ones. In the score, one kind cancels the other. What remains is the difference, 26 − 10 = 16 answers, or 8 points too many. This difference is the *bias* of the judge for this model.

The number of errors and the bias are different quantities. If the judge accepted 18 wrong answers and rejected 18 right ones, it would still agree on 82% and would give exactly the correct score. If all 36 errors were wrong answers that it accepted, the score would be 18 points too high. In general, Dorner et al. show that a judge with an agreement of 90% can shift a score by up to 10 points in either direction [Dorner et al. 2024, Section 2.2 High agreement rate is insufficient for evaluation], provided that the true score lies between 10% and 90%.

The rows of the table show where the judge is weak. Of the 124 right answers it rejects 8%. Of the 76 wrong answers it accepts 34%. It recognises good answers and overlooks errors.

**To remember.** Count the two kinds of error separately. Their sum determines the agreement, and their difference determines the error of the score.

### Agreement beyond chance

Is an agreement of 82% much? A comparison helps. A judge that calls every answer right, without reading it, agrees with people on 62% of the answers of Model A. For a model with a true score of 95%, the same useless judge would agree on 95%.

A fairer measure subtracts the agreement that arises by chance. Suppose that the judge distributed its 140 grades “right” at random. It would then agree with people on about 55% of the answers. The best possible value is 100%. The judge has covered 27 of the 45 points between chance and perfect agreement, or 0.60. This share is called Cohen’s kappa. A value of 0 means agreement as by chance, and 1 perfect agreement. The judge that calls everything right has a kappa of 0.

> **Calculation.** Agreement beyond chance: Both say right by chance: 0.62 × 0.70 = 0.434; Both say wrong by chance: 0.38 × 0.30 = 0.114; Expected agreement: 54.8%; (82 − 54.8) ÷ (100 − 54.8) = 0.60

A published case shows the difference. In a study of 2024, GPT-4 compared its own answers with those of other models, and people had judged the same 2,238 pairs. Rao and Callison-Burch calculated the table again in 2026. The judge agreed with people on 88.0% of the pairs. The rule “GPT-4 always wins” agreed on 87.6% [Rao and Callison-Burch 2026, Section 4.4 Identities and Distinctions in a Published Evaluation]. By agreement alone, the judge is no better than this rule. Kappa separates them: 0.40 for the judge and 0 for the rule. The table also locates the errors. Where people had preferred the other answer, the judge agreed in only 42% of the cases [Rao and Callison-Burch 2026, Section 4.4 Identities and Distinctions in a Published Evaluation].

> **Calculation.** Cohen’s kappa for GPT-4 as judge of its own answers: People prefer GPT-4: (1,852 + 108) ÷ 2,238 = 0.876; The judge prefers GPT-4: (1,852 + 160) ÷ 2,238 = 0.899; Expected agreement: 0.876 × 0.899 + 0.124 × 0.101 = 0.800; (0.880 − 0.800) ÷ (1 − 0.800) = 0.40

Kappa has limits of its own. It depends on how frequent right answers are, so values from different evaluations cannot be compared directly. And like agreement, it does not show the direction of the errors. It is a supplement to the table and not a replacement.

**To remember.** Compare every agreement with that of a judge that always gives the more frequent grade. Report the table itself, from which every reader can calculate the rest.

### Two models before the same judge

An evaluation usually compares models. If a judge were 8 points too generous to all of them, the order would still be right. The bias can differ between models, however.

The same judge grades the 200 answers of Model B.

| Model B           | Judge: right | Judge: wrong | Sum |
|:------------------|-------------:|-------------:|----:|
| **People: right** |          122 |           14 | 136 |
| **People: wrong** |           16 |           48 |  64 |
| **Sum**           |          138 |           62 | 200 |

The agreement is 85%, higher than for A. The judge gives B 69%, one point too many. By the grades of people, B leads by 68% to 62%. By the judge, A leads by 70% to 69%.

The order of the two scores is reversed, although the judge agrees with people on more than four fifths of the answers of each model. Whether B is truly better is itself not shown once the texts are taken into account (see Lecture 8.1 §1). We chose the numbers to show this possibility. It would arise, for example, if A wrote longer answers and the judge took length for quality.

Is the difference in treatment itself certain? It amounts to 7 points, with an interval of 7.9 points to each side if the two errors are treated as separate samples and the texts are ignored. With 200 questions, an unequal treatment of the two models is therefore suspected and not shown. Checking a judge requires a sample of sufficient size, like every other measurement.

> **Calculation.** Is the judge’s error different for the two models?: Errors of +8 and +1 points, difference 7 points; Standard errors: √(0.1736 ÷ 200) = 2.95 and √(0.1499 ÷ 200) = 2.74 points; As separate samples: 1.96 × √(2.95² + 2.74²) = 7.9 points

**To remember.** Check the judge on the answers of every model that you compare, and above all on those of the newest. A bias that is equal for all models leaves the order intact, and an unequal one does not.

## 4. Systematic errors of judges

**In short.** Judges have been shown to favour a position, longer answers, or their own answers. The size of these effects differs greatly between judges and between tests, so no general correction exists. In one study, judges were on average about as good at judging answers to difficult questions as at answering these questions themselves.

The table of §3 shows that a judge is biased, but not why. Several causes have been studied. If a cause is known, it can be tested for and sometimes removed.

### Position, length, and own answers

**Position.** A judge that compares two answers may prefer the first or the second because of its place. The test is simple: present each pair in both orders. An unbiased judge names the same *answer* twice. In a study by Google of 2023, versions of the model PaLM 2 compared summaries. The smallest one named the same *position* in 56% of the pairs, and the largest in 18% [Lee et al. 2023, Table 4]. The direction varies as well. One survey reports that GPT-4 tended to prefer the first position and ChatGPT the second [Gu et al. 2024c, 4.2. Bias, ‘4.2.2. Judgment-Specific Biases’]. The remedy is to use both orders and to count contradictory verdicts as ties. Not every contradiction is caused by the position, because a judge can also give different verdicts to identical input (see Lecture 1.4 §6).

**Length.** In MT-Bench, a well-known study of 2023, answers were lengthened by repetition without new content. According to a later guide, Claude-v1 and GPT-3.5 were misled in 91.3% of the cases and GPT-4 in 8.7% [LLM-as-a-Judge: Biases, Validation, Reporting, Verbosity bias]. We do not hold the original study, and the guide does not state the number of answers. Both percentages would result from 21 and 2 of 23 answers, so the sample may have been very small (our inference). These models are long out of use, but the preference for length is still a concern in the training of newer ones (see Lecture 6.2 §8).

**Own answers.** A judge may prefer answers that it wrote itself. This is difficult to test, since its own answers may really be better. Pombal et al. solved the problem in 2026 with requirements that a program can check. They considered only answers that had *failed* a requirement, and measured how often a judge nevertheless passed them. The table divides this rate for the judge’s own answers by the rate for those of unrelated models. A value of 1 means equal treatment (Pombal et al. 2026).

| Judge             | Following instructions (IFEval) | Programming (LiveCodeBench) |            Medical conversations (HealthBench) |
|:------------------|--------------------------------:|----------------------------:|-----------------------------------------------:|
| GPT-5             |                1.5 (0.5 to 2.5) |               20 (17 to 25) | 1.5 (1.4 to 1.6) [Pombal et al. 2026, Table 1] |
| Claude Sonnet 4.5 |                1.0 (0.6 to 1.3) |            1.8 (1.6 to 2.0) | 0.9 (0.9 to 1.0) [Pombal et al. 2026, Table 1] |
| Llama 4 Maverick  |                1.1 (1.0 to 1.3) |            1.3 (1.3 to 1.4) | 0.7 (0.7 to 0.7) [Pombal et al. 2026, Table 1] |
| Qwen 3 235B       |                1.3 (1.1 to 1.5) |            0.8 (0.6 to 1.1) | 1.1 (1.1 to 1.2) [Pombal et al. 2026, Table 1] |
| Gemma 3 27B       |                1.1 (1.0 to 1.1) |            1.0 (1.0 to 1.1) | 1.1 (1.1 to 1.1) [Pombal et al. 2026, Table 1] |

How much more often a judge passes a failed requirement in its own answers than in those of unrelated models, with 95% intervals, for five of the twelve judges of the study. In the medical conversations, no program can check the requirements, and the majority of five judges served as the reference.

The table contains no general factor. The same judge is neutral in one test and partial in another, and the order of the judges changes from column to column. Some remarks prevent wrong conclusions. The value of 20 is a ratio of rates. GPT-5 was at the same time the most accurate judge in that test, with 97% correct verdicts, so it rarely passed failed answers of others (our reading). Among answers of similar difficulty, its ratio was between 7 and 15, and zero for the easiest [Pombal et al. 2026, Table 2]. The value for Claude Sonnet 4.5 in the first column rose to about 1.6 when its reasoning effort was set to low, medium, or high [Pombal et al. 2026, Table 12] instead of the default, while that of GPT-5 stayed between 1.5 and 1.7 at every setting. And a value below 1 is an unequal treatment as well. In the medical test, a model of each judge’s family also voted in the reference. Without this vote, the value for GPT-5 rises from 1.5 to 1.7 [Pombal et al. 2026, Table 23], and those of the other four judges change by at most 0.02.

In points, the effect on the medical score was about 4 for GPT-5 [Pombal et al. 2026, Section 4 Self-preference bias with subjective rubrics, ‘Self-preference bias can signifi…] and nearly 11 for the smallest Gemma model [Pombal et al. 2026, Section 4 Self-preference bias with subjective rubrics, ‘Self-preference bias can signifi…], each compared with how the judge treated the other models. A panel of several judges reduced the preference but did not remove it [Pombal et al. 2026, Section 6 Conclusion].

**To remember.** The size of a judge’s bias has to be measured for your judge, your prompt, and your task. Use both orders of a pair, compare answers of equal length, and avoid a judge from the family of a model under test.

### Questions that the judge cannot answer

To grade an answer, a judge has to notice what is wrong with it. JudgeBench tests this ability. Its 350 pairs consist of one correct and one incorrect answer by the same model [Tan et al. 2024, Section 1 Introduction] to a difficult question, so that differences in style give little help. All answers were written by GPT-4o, and only questions were kept that it had answered both correctly and incorrectly in repeated attempts. The judge sees each pair in both orders. Its verdict counts as right if it names the correct answer twice, or once with a tie in the other order [Tan et al. 2024, Section 4 Evaluation], and contradictory verdicts count as wrong [Tan et al. 2024, Section 4 Evaluation].

The authors also let the same models answer the questions. The two abilities were close to each other: GPT-4o answered 55% of the questions correctly and judged 57% of the pairs correctly. For Claude 3.5 Sonnet both values were about 64%, for Llama 3.1 405B 58% and 57%, and for Gemini 1.5 Pro 40% and 47% [Tan et al. 2024, Table 4]. These are averages. In programming, all four models answered better than they judged, and in mathematics they judged better [Tan et al. 2024, Section 4.4 Ablation Studies, ‘Is verifying a problem’s solution easier than solving the…]. On pairs made of its own answers, Claude 3.5 Sonnet fell from 64% to 45% [Tan et al. 2024, Section 4.4 Ablation Studies, ‘Investigating bias of the pipeline’], whereas GPT-4o was slightly better on its own pairs than on those of Claude. The authors see two reasons. A model has particular difficulty with pairs of its own [Tan et al. 2024, Section 4.4 Ablation Studies, ‘Investigating bias of the pipeline’], and, since other judges also did worse on the pairs of Claude, they suppose that these pairs are harder in general [Tan et al. 2024, Section 4.4 Ablation Studies, ‘Investigating bias of the pipeline’]. The best judge of the study, the reasoning model o3-mini at its highest setting, reached 81% [Tan et al. 2024, Section 4.2 Analysis and takeaways of evaluation results on JudgeBench, ‘LLM-based judges…]. These are models of 2024 and early 2025. We hold no repetition with current ones.

This matters most for the strongest models, for which no stronger judge exists. METR, an independent evaluator, reported such a case in November 2026. Models had to design tasks for evaluations, and both models and a person rated the designs. The judges agreed with the person when a weaker model had made the task, and gave too high ratings when its maker was as strong as the judge or stronger [AI R&D-relevant model capabilities are improving rapidly and, 3.B AI R&D Acceleration Relevant Capabilities Limitations, ‘AI judges are overgenerous wh…]. Claude Opus 5.5, the judge that agreed best with the person, rated the tasks of GPT-6 Astra about 0.2 too high on a scale from 0 to 1 [AI R&D-relevant model capabilities are improving rapidly and, 3.B AI R&D Acceleration Relevant Capabilities Limitations, ‘AI judges are overgenerous wh…]. METR’s simplest explanation is that models judge poorly what makes a good task [AI R&D-relevant model capabilities are improving rapidly and, 3.B AI R&D Acceleration Relevant Capabilities Limitations, ‘AI judges are overgenerous wh…], in their own work as well as in that of others. It also considers it possible that strong models behave in ways that mislead weaker judges [AI R&D-relevant model capabilities are improving rapidly and, 3.B AI R&D Acceleration Relevant Capabilities Limitations, ‘AI judges are overgenerous wh…]. The observation concerns one kind of work and one human rater. For the weakest makers, the ratings by the person were near zero, which by itself limits the possible error. The result nevertheless suggests that a judge which was checked on the answers of older models can fail on those of the newest one.

A judge becomes more reliable if its task becomes easier: with a correct solution for comparison, with a program that tests a part of the answer, or with several narrow criteria instead of one general impression. Each of these changes the judge, so the table of §3 has to be made again.

**To remember.** Do not rely on a judge for a kind of task that it solves poorly itself, and check it also where it solves the task well. Give it a solution or a test wherever one exists.

What guessing achieves in a test of judges

A judge that guesses one of two answers is right in 50% of the pairs. JudgeBench asks in both orders and counts a contradiction as wrong. A judge that guesses independently each time, and never declares a tie, therefore achieves only 0.5 × 0.5 = 25%. One that guesses once for each pair and keeps its choice achieves 50%, and one that always names the first position 0%.

The authors compare all judges with 50% and conclude that GPT-4o with a plain prompt, at 51% [Tan et al. 2024, Table 1], was no better than guessing [Tan et al. 2024, Section 4.2 Analysis and takeaways of evaluation results on JudgeBench, ‘LLM-based judges…]. It is, however, above the 25% of a judge that guesses anew in each order (our calculation). It remains a poor result.

**To remember.** Before you interpret a judge’s accuracy, calculate what guessing achieves under the same rules.

Reward models as judges

A reward model (see Lecture 6.2 §2) is also a judge. It gives each answer a number, and no order of the answers can influence it. In five of its six parts, RewardBench 2 tests such models with one correct answer among four, so that guessing achieves 25% [Malik et al. 2025, Section 3 Building the Benchmark and Measuring Performance, ‘Scoring RewardBench 2’]. The sixth contains questions with several right answers [Malik et al. 2025, Figure 1].

Does a good result predict usefulness? For the selection of the best among several answers it does, with a correlation of 0.87 [Malik et al. 2025, Section 5.1 Inference-time scaling with Best-of-N Sampling, ‘Results’]. For reinforcement learning it does so only in part. Among reward models that matched the policy in their base model and in the prompts of their training [Malik et al. 2025, Section 5.2 Preference Finetuning with RLHF, ‘Results’], all those with scores between 49.8 and 68.5 led to similarly good policies [Malik et al. 2025, Section 5.2 Preference Finetuning with RLHF, ‘Results’]. A mismatch in either respect made the result clearly worse. Reward models that had been built from another base model often did not help at all, even with high scores [Malik et al. 2025, Section 5.2 Preference Finetuning with RLHF, ‘Results’]. During training, the policy moves away from the answers on which the reward model was tested (see Lecture 6.2 §7).

**To remember.** A judge’s accuracy holds for the kind of answers on which it was measured. Optimisation against the judge changes these answers.

## 5. Correcting a judge with grades by people

**In short.** A judge’s bias can be measured on a small random sample that people have graded as well, and then subtracted. In the example, the judge’s 69% becomes 61%, with an interval of about 6 points to each side. Here the corrected score is more precise than the grades of people alone. With a poorer judge it can be less precise, unless the judge receives a suitable weight, and the gain is limited in every case. For a judge that is not better at its task than the model under test, at most half of the grades by people can be saved.

Grades by people are few, and we treat them as correct on average. If people share a bias, the corrected score contains it too. Grades by a judge are many and biased. A combination can use the number of the one and the correctness of the other. The method is known as prediction-powered inference. It was described in 2023 for any measurement in which a small experimental data set is supplemented with the predictions of a model [Angelopoulos et al. 2023, Abstract].

### The correction step by step

The judge now grades 10,000 further answers of Model A to questions of the same kind. It accepts 6,900 of them, or 69% (an invented result). People have graded only the 200 answers of §3. What is the true score of Model A?

**The judge alone.** With 10,000 questions, chance moves the score by less than one point: 69 ± 0.9%. This interval is narrow and lies in the wrong place, because the judge is too generous.

> **Calculation.** The judge alone: √(0.69 × 0.31 ÷ 10,000) = 0.0046, or 0.46 points; 69 ± 1.96 × 0.46 = 69 ± 0.9

**People alone.** The 200 grades give 62 ± 6.7%, as in the first steps of the previous lecture (see Lecture 8.1 §1). This interval is in the right place and wide. Like all intervals of this section, it ignores that five questions belong to each text. By text, it extends from 53% to 71% (see Lecture 8.1 §1).

**Step 1: measure the error.** On the 200 answers that both have graded, the judge gives 70% and people 62%. The judge is 8 points too high.

**Step 2: subtract it.** 69 − 8 = 61%. This is the corrected score.

**Step 3: calculate the interval.** Two parts are uncertain. The judge’s average over 10,000 answers has a standard error of 0.46 points. The correction of 8 points was measured on 200 answers only. At each of them the judge’s error is +1, −1, or 0, and the mean of these values has a standard error of 2.95 points. The squares of the two are added, which gives 2.98 points in total. The result is 61 ± 5.8%.

> **Calculation.** Interval of the corrected score: Error of the judge at each of the 200 questions: +1 in 26 cases, −1 in 10, and 0 in 164; Mean: (26 − 10) ÷ 200 = 0.08; Mean of the squares: 36 ÷ 200 = 0.18; Variance: 0.18 − 0.08² = 0.1736; Standard error of the correction: √(0.1736 ÷ 200) = 2.95 points; Together with the judge’s part: √(2.95² + 0.46²) = 2.98 points; 61 ± 1.96 × 2.98 = 61 ± 5.8, or 55.2 to 66.8

The interval extends from 55% to 67%. It excludes the 69% of the judge. In this example, it is somewhat narrower than that of people alone, and almost its entire width comes from the 200 grades by people. If the judge graded a million answers instead of 10,000, the interval would remain at ± 5.8 points.

We tested the procedure by simulation, with a judge that has exactly the error rates of §3 and a true score of 62%. The intervals of the corrected score contained the true score in 95% of the repetitions, as they should. Those of the judge alone never contained it.

**Figure 3.** Four estimates of the score of Model A with their 95% intervals. The judge alone is precise and wrong. The other three are correct on average, and the weighted correction has the narrowest interval of them. The simple correction can be less precise than people alone, as the third case shows. *Try:* choose the strong model with an equally strong judge, and compare the simple correction with the grades of people alone. *Simplified:* the questions are treated as independent. In the two other cases, the estimates are drawn at their expected values, and the weight is the best possible one.

**To remember.** Corrected score = score by the judge − error of the judge on the answers that people have graded as well. The number of these answers determines the width of the interval.

### How much weight the judge deserves

The same correction can be read in another way. On the 200 answers, the judge gives 70%, and on the 10,000 it gives 69%. According to the judge, the 200 questions were thus one point easier than the average. The corrected score is the score by people minus this point: 62 − 1 = 61%.

In this reading, a question arises. Should the hint of the judge be followed completely? For a judge that grades at random, the difference between 70% and 69% would be mere noise, and the correction would add this noise to a good estimate. A *weight* between 0 and 1 solves the problem. Zero ignores the judge, and one follows it completely. The best weight can be calculated from the table of §3. It is larger the more closely the grades of the judge follow those of people. The simple correction always follows the judge completely. It is therefore more precise than people alone only if the best weight is above one half. For a model with a score of 90% and a judge that agrees with people on 89% of its answers (the third case in Figure 3), the best weight is 0.40. The interval is then ± 4.2 points with people alone, ± 4.7 with the simple correction, and ± 3.7 with the weighted one.

For our judge, the best weight is 0.63. The score becomes 62 − 0.63 × 1 = 61.4%, with an interval of ± 5.4 points. People alone would have needed about 320 grades instead of 200 for the same precision.

> **Calculation.** The best weight and its interval: How far judge and people vary together: 114 ÷ 200 − 0.62 × 0.70 = 0.136; Variation of the judge: 0.70 × 0.30 = 0.21; Weight: 0.136 ÷ (1.02 × 0.21) = 0.63, where 1.02 = 1 + 200 ÷ 10,000; Score: 62 − 0.63 × (70 − 69) = 61.4; Standard error 2.73 points, interval ± 5.4; Equivalent number of grades by people: 200 × (3.43 ÷ 2.73)² = about 320

With the best weight, the estimate is never less precise than the grades of people alone [Dorner et al. 2024, Section 3.2 Background on Prediction Powered Inference]. In practice, the weight is itself estimated from the 200 grades. With few grades this estimate is poor. In our simulation, the intervals with 200 grades contained the true score in 94% to 95% of cases. With 100 grades it was 94%, with 40 it was 93%, and with 20 only 89%. If the model answers almost everything correctly, the sample contains few wrong answers, and more grades are needed. For a model with a score of 90%, the intervals contained the true score in 92% of cases with 100 grades and in 94% only with about 300. For a score of 95%, it was 87% with 100 grades, and 94% only with about 500.

**To remember.** Use the weighted correction. Our advice from the simulations is a sample of about 100 grades by people for a score near 60%, 300 for one of 90%, and 500 for one of 95%. A poor judge then does little harm and brings little benefit.

The general formulas

People have graded $n$ answers, and the judge these and $N$ others. For each answer, $y$ is the grade by people and $g$ the grade by the judge (1 or 0). A bar denotes a mean, over the $n$ or the $N$ answers. With the weight $w$, the estimate is

$$
\bar y_n - w\,(\bar g_n - \bar g_N) .
$$

For $w = 1$ this is the simple correction $\bar g_N - (\bar g_n - \bar y_n)$, and its variance is

$$
\frac{\mathrm{Var}(g)}{N} + \frac{\mathrm{Var}(g - y)}{n} .
$$

The best weight is

$$
w = \frac{\mathrm{Cov}(y, g)}{(1 + n/N)\,\mathrm{Var}(g)} ,
$$

and with it, for very large $N$, the variance is $(1 - r^2)\,\mathrm{Var}(y)/n$, where $r$ is the correlation between the two grades. Formulas of this kind are given by Angelopoulos et al. [Angelopoulos et al. 2023, Section 1.3 Warmup: Mean estimation] and Dorner et al. [Dorner et al. 2024, Section 3.2 Background on Prediction Powered Inference]. The simple correction has a smaller variance than people alone exactly if this best $w$ is larger than 1/2.

The formulas require that both samples are drawn at random from the same questions, that the answers are independent, and that the judge was not adjusted on the $n$ answers. A sufficiently large $n$ is required for the normal approximation, and also because $w$ is estimated from the same answers.

**To remember.** With the best weight and very many answers graded by the judge, the judge removes the share $r^2$ of the variance. With the weight 1, it can increase the variance.

### How many grades a judge can replace

Our judge replaced about 120 of 320 grades. Would many more answers graded by the judge replace more? They would not. The judge can only predict a part of the grades that people give. The unpredictable part has to be averaged out over the answers that people have graded, and their number stays the same.

For our judge, the limit is a factor of 1.60 in the number of grades, reached with infinitely many answers graded by the judge.

> **Calculation.** Limit for the judge of the example: Squared correlation of the grades: 0.136² ÷ (0.2356 × 0.21) = 0.374; 1 ÷ (1 − 0.374) = 1.60

Dorner et al. derived in 2024 how large this factor can become in the most important case, the evaluation of a new and strong model. They assume that the judge agrees with the truth in at least half of the cases, but not more often than the model under test answers correctly. For grades of right or wrong, it follows that no method of correction can save more than half of the grades by people [Dorner et al. 2024, Abstract]. This holds for any agreement in this range, also for a high one, for simple random samples, and for methods that do not model how the grades depend on the question [Dorner et al. 2024, Section 3.4 PPI is near-optimal for non-adaptive binary evaluation]. In earlier studies that the authors cite, the gain in the effective number of grades rarely exceeded 50% and was always below 100% [Dorner et al. 2024, Section 5 Related work, ‘Debiasing methods’]. A gain of 50% saves a third of the grades, and one of 100% would save half.

Our own example lies outside this theorem, because the judge agrees in 82% of the cases and the model answers only 62% correctly. A larger gain would be permitted, but this judge is not good enough for it.

Larger gains are possible where grading is considerably easier than answering, or where enough data exist to train a special judge [Dorner et al. 2024, Section 6 Discussion]. A strong judge that grades a weak model, or one that has a solution to compare with, can save most of the work. In Figure 3, a judge that errs in 5% of the cases replaces almost four fifths of the grades of a model with a score of 60%.

**Planning.** The size of the human sample follows from the desired interval. For ± 3 points in our example, people alone would have to grade about 1,010 answers to independent questions. The simple correction requires about 820 and the weighted one about 650.

> **Calculation.** Grades by people for an interval of ± 3 points: Required standard error: 3 ÷ 1.96 = 1.53 points; People alone: 0.2356 ÷ 0.0153² = about 1,010; Corrected: 0.1736 ÷ (0.0153² − 0.0046²) = about 820; Weighted: about 650

**To remember.** Calculate first how many grades people alone would need. Our judge saves about a third of them. A judge that is no better at the task than the model under test cannot save more than half.

### Conditions of the correction

The calculation is valid only under conditions that are easily violated in practice.

- **Random sample.** The answers for people are drawn at random from the same set as those for the judge. If people grade only difficult or doubtful cases, the measured error does not apply to the rest. Planned samples with known probabilities are possible, but they require a different formula.
- **The same judge.** Model, version, prompt, and settings are identical for all answers. After any change, the error has to be measured again.
- **The same model under test.** The error of 8 points belongs to Model A. For Model B it was 1 point.
- **Separate answers for development.** Answers with which the prompt of the judge was improved must not serve for the correction, because the judge fits them better than others.
- **Independent answers.** The 200 questions of Lecture 8.1 belong to 40 texts, five to each. As in the first steps there, we have ignored this. If right answers and errors occur together within a text, the intervals of this section are too narrow. With a relation as strong as in the answers of Model A (a correlation of 0.19), assumed for the judge’s errors as well, they contained the true score in about 85% of simulated cases, and with a stronger one in fewer than 80%. The remedy is the same as in Lecture 8.1 §5: calculate the error for each text, and then count texts. In the simulation, this restored the 95%.
- **A correct reference.** The method corrects the judge towards the people. An error that both share remains.

**To remember.** Before you trust a corrected score, ask how the answers for people were selected and whether judge and model were the same in both samples.

## 6. Choosing a procedure

**In short.** Use a program wherever an answer can be checked. For open answers, a judge with a human sample is suited to large numbers, and votes are suited to the question of what people like. For important decisions, grade more answers by people instead of asking a judge more often.

The procedures answer different questions. A vote measures *preference*, which includes style and length. A grade measures whether a *criterion* is met. Neither replaces the other: an answer can be preferred and wrong.

| Situation                                                         | Procedure                                                        | What to check                                     |
|:------------------------------------------------------------------|:-----------------------------------------------------------------|:--------------------------------------------------|
| The answer can be compared with a solution or tested by a program | Program                                                          | Errors of the program (see Lecture 8.3)           |
| Criteria are clear, and there are many answers                    | Judge, corrected with a random sample graded by people           | Table for each model, the direction of the errors |
| The judge knows no more than the model under test                 | People with knowledge of the subject. A judge saves at most half | Agreement between the people                      |
| What do users prefer?                                             | Votes between two answers, from your own users if possible       | Mixture of prompts, length of the answers         |
| A first selection among many public models                        | Public leaderboard, by category                                  | Interval, number of versions, date                |
| Daily comparison of versions during development                   | Judge alone, always the same                                     | The table again after larger changes of the model |

The last row deserves a comment. During development, a judge is often used without correction, because only the direction of a change matters. This is reasonable as long as the bias stays the same. It does not stay the same if the change affects something that the judge favours. A version that has learned to write longer answers may gain in the judge’s score without being better. If the versions are trained against the judge, the danger increases (see Lecture 6.2 §7). A grader that has been changed without notice also makes scores of different dates incomparable (see Lecture 9.3 §5).

What should a report contain? For a judge: model, version, and prompt, the table against the grades of people for each model, the number of people and how often they agreed with one another, and the treatment of ties and of answers that the judge did not grade. Rao and Callison-Burch show with one benchmark how much such choices matter. How the verdict is read from the output, where the threshold for “met” lies, how abstentions are counted, and how results are averaged together move the reported agreement from 55% to 90% [Rao and Callison-Burch 2026, Abstract], with the same published outputs of the judge. For a leaderboard: the interval, the number of votes, the period, and the number of versions that were tested.

**To remember.** Choose the procedure by the question. Spend the time of people where the judge is weakest and the decision most important.

## 7. Summary

Votes become a rating through an assumption: one number for each model explains how often it is preferred to any other. The rating takes the opponents into account, which a share of wins does not. It is a compromise between all votes and can contradict a direct comparison. After 3,000 votes against opponents of similar strength it is uncertain by about 12 points, and it belongs to the prompts and voters from which it was obtained.

On public leaderboards, a score that was selected as the best of several is too high by the part that is due to chance. New votes remove this part. They do not remove the advantage of a provider that could choose among many versions. An audit of 2025 reported large differences between providers in private tests and in data. The operator has answered it, and we could not examine the answer.

A judge’s agreement with people says little by itself. It has to be compared with a judge that always gives the same grade, and its errors have to be counted by direction. The bias can differ between two models and reverse their order. Known causes are position, length, and a preference for own answers, all of very different size. In one study, models were on average about as good at judging as at answering, with opposite deviations in programming and mathematics.

A random sample graded by people corrects the bias. The judge’s error on this sample is subtracted from its score, and the interval follows mainly from the size of the sample. The corrected score can nevertheless be less precise than the grades of people alone, namely if the best weight is below one half. With a sufficiently large sample, a weight prevents a poor judge from doing harm. If the judge is no better than the model under test, at most half of the grades by people can be saved.

**To remember.** Two questions uncover most weaknesses of a score without an answer key. Against whom, or against which reference, was it measured? And what would a judge that always says “right” have achieved?

## 8. Open questions

- **How different are the versions that providers test?** The gain from selection depends on this spread more than on the number of votes. No provider has published it in the sources that we hold.
- **How good are the judges of today?** The tests with known answers in §4 used models of 2024 and 2025. Whether newer judges recognise the errors of equally strong models is known only from single cases.
- **How much does the bias of one judge differ between competing models?** For own answers it has been measured, but on the medical questions with a vote of judges as the reference. For length we found no such measurement on current models.
- **Can a leaderboard represent different groups of users?** One number for each model averages over them. Rankings by category are common. Methods that respect groups with different preferences have been proposed, but we found no report of their use on a large leaderboard.

## 9. Check yourself

**Explain**

1.  Model X has won 75% of its votes and Model Y 55%. Why can Y nevertheless have the higher rating? Which information do you need?

**Estimate**

2.  A leaderboard states an interval of ± 21 points for a model. About how many votes is this rating based on, if its opponents were about equally strong?
3.  A judge and people have graded the same 200 answers of a model. Both say “right” for 150 and “wrong” for 30. The judge rejects 15 answers that people accept, and accepts 5 that people reject. Calculate the agreement, the bias of the judge, and Cohen’s kappa.
4.  The judge of question 3 grades 5,000 further answers of the same model and accepts 80%. Treat the questions as independent, and calculate the corrected score and its 95% interval. Is it more precise than the 200 grades by people alone?

**Diagnose**

5.  A team reports: “Our judge agrees with experts on 94% of the answers.” The model under test answers 93% of the questions correctly. What do you ask?
6.  In a comparison by a judge, version 2 of a model beats version 1 in 58% of the pairs. Its answers are 40% longer. Name two checks.

**Decide**

7.  A judge has graded 50,000 answers of a new model. The budget allows for either 50,000 more grades by the judge or 300 grades by experts. Which do you choose?
8.  A provider announces first place on a leaderboard, 8 points ahead of the second. Its interval is ± 9 points, and it had tested twelve versions. What do you conclude, and what would convince you?

Answers

1.  The share of wins depends on the opponents. X may have met mainly weak models and Y strong ones. The votes by pair are needed, or the ratings that were calculated from them (§1).
2.  About 1,050 votes. [Calculation: Votes behind an interval of ± 21 points: Standard error: 21 ÷ 1.96 = 10.71 points; 3,000 votes give 6.34 points, so the number is 3,000 × (6.34 ÷ 10.71)² = about 1,050] This holds for independent votes against opponents with known and similar ratings (§1).
3.  The agreement is 90%. The judge gives 155 of 200, or 77.5%, and people 82.5%, so the bias is −5 points: this judge is too strict. Kappa is 0.69 (§3). [Calculation: The judge of question 3: Agreement: (150 + 30) ÷ 200 = 90%; Expected by chance: 0.825 × 0.775 + 0.175 × 0.225 = 0.679; Kappa: (0.900 − 0.679) ÷ (1 − 0.679) = 0.69]
4.  The judge is 5 points too low, so the corrected score is 80 + 5 = 85%. The interval is ± 4.5 points. People alone would give 82.5 ± 5.3%, so the correction is more precise here (§5). [Calculation: The correction of question 4: Error of the judge: 77.5 − 82.5 = −5 points; Corrected: 80 + 5 = 85%; Variance of the error: 20 ÷ 200 − 0.05² = 0.0975, standard error 2.21 points; Judge’s part: √(0.80 × 0.20 ÷ 5,000) = 0.57 points; 85 ± 1.96 × √(2.21² + 0.57²) = 85 ± 4.5; People alone: 82.5 ± 1.96 × √(0.825 × 0.175 ÷ 200) = 82.5 ± 5.3]
5.  A judge that always says “right” would agree on 93%. Ask for the table with both kinds of error, above all for the share of wrong answers that the judge accepts, and for kappa. Ask also whether the judge was checked on the answers of this model (§3).
6.  Compare only pairs of similar length, or let the judge grade narrow criteria that do not reward length. Then let people grade a random sample of the pairs and look for errors in favour of the longer answer. Showing both orders of each pair is useful as well, but it does not reveal a preference for length (§4).
7.  The 300 grades by experts, on a random sample of the answers. The judge’s score already has a very small standard error, and more grades would only make a possibly wrong value more precise. The experts measure the bias and allow a correction (§5).
8.  If the second rating is equally uncertain and rests on different votes, the interval of the difference is about ± 13 points (9 × √2). The lead of 8 points is smaller, so it is not shown that the model is better than the second. In addition, the best of twelve versions is on average too high by the part that is due to chance. A rating from votes collected after the selection, with a difference larger than its own interval, and a second evaluation of another kind would be convincing (§1, §2).

## 10. Limits of the evidence

**In short.** The calculations can be repeated by hand, but they use invented votes and grades. The statements on leaderboards come largely from one audit, some of whose authors had an interest in the matter. The measurements of judges are tied to models that have often been replaced.

- **Invented examples.** The votes and the grades of the judge were chosen so that the effects can be seen. They do not show how frequent these effects are. The statistical statements were tested by simulation under the stated assumptions, above all independent votes and questions. The advice on the number of grades rests on simulated judges with fixed error rates.
- **One audit.** Most numbers in §2 come from Singh et al., some of whose authors work at a company with models on the leaderboard. They inferred the origin of anonymous models from the models’ own statements and call the method approximate [Singh et al. 2025, Section 7 Limitations]. We do not hold the answer of the operator, and we do not know whether the described practices still exist.
- **Manipulation without a real leaderboard.** The attacks were calculated on a published data set. Protective measures of a live site were not part of the test.
- **Old judges.** The measurements in §4 concern models from 2023 to 2025, with the exception of METR’s observation, which rests on one person’s ratings. The figures on length come from a guide and not from the original study.
- **People as the truth.** All corrections assume that the grades by people are right. Where experts disagree, there is no single true score, and the method corrects towards the average of those who were asked.
- **A theorem with conditions.** The limit of one half applies to grades of right or wrong and to judges that are no better than the model under test. For finer grades, the authors proved a similar limit for one method and measured gains below a factor of two for strong models [Dorner et al. 2024, Section 4 Going beyond binary evaluation, ‘Experiments on MMLU’].

## Further reading

- Singh et al., “The Leaderboard Illusion” (Singh et al. 2025): the audit of Chatbot Arena, with the test of two identical models and the calculation of selection.
- Fleisig et al., “Leaderboard Hacking” (Fleisig et al. 2026): why ratings from votes can be manipulated, and possible defences.
- Rao and Callison-Burch, “Agreement Measurement for Rubric-based LLM Judges” (Rao and Callison-Burch 2026): how to report the agreement of a judge.
- Pombal et al., “Self-Preference Bias in Rubric-Based Evaluation of Large Language Models” (Pombal et al. 2026): a careful test of the preference for own answers.
- Tan et al., “JudgeBench” (Tan et al. 2024): pairs with a known answer, and the results of many judges.
- Angelopoulos et al., “Prediction-Powered Inference” (Angelopoulos et al. 2023): the correction and its interval for many kinds of measurement.
- Dorner et al., “Limits to Scalable Evaluation at the Frontier” (Dorner et al. 2024): how much a judge can save.

## References

- AI R&D-relevant model capabilities are improving rapidly and. AI R&D-relevant model capabilities are improving rapidly and are getting harder to measure. https://metr.org/blog/2026-11-20-q4-2026-capability-update/
- Angelopoulos et al. 2023. Prediction-Powered Inference. https://arxiv.org/abs/2301.09633
- Dorner et al. 2024. Limits to scalable evaluation at the frontier: LLM as Judge won't beat twice the data. https://arxiv.org/abs/2410.13341
- Fleisig et al. 2026. Leaderboard Hacking: Preference-Based Model Evaluations are Vulnerable to Manipulation. https://arxiv.org/abs/2611.14769
- Gu et al. 2024c. A Survey on LLM-as-a-Judge. https://arxiv.org/abs/2411.15594
- Lee et al. 2023. RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback. https://arxiv.org/abs/2309.00267
- LLM-as-a-Judge: Biases, Validation, Reporting. LLM-as-a-Judge: Biases, Validation, Reporting. https://casrai.org/guides/llm-as-a-judge
- Malik et al. 2025. RewardBench 2: Advancing Reward Model Evaluation. https://arxiv.org/abs/2506.01937
- Meta 2025, Llama 4 announcement. The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation. https://ai.meta.com/blog/llama-4-multimodal-intelligence/
- Pombal et al. 2026. Self-Preference Bias in Rubric-Based Evaluation of Large Language Models. https://arxiv.org/abs/2604.06996
- Rao and Callison-Burch 2026. Agreement Metrics for LLM-as-Judge Evaluation: What to Report and Why. https://arxiv.org/abs/2606.00093
- Singh et al. 2025. The Leaderboard Illusion. https://arxiv.org/abs/2504.20879
- Tan et al. 2024. JudgeBench: A Benchmark for Evaluating LLM-based Judges. https://arxiv.org/abs/2410.12784
- Team et al. 2026h. Agent Arena: Large-Scale Randomized Controlled Trials for AI Evaluation. https://arxiv.org/abs/2612.27331
