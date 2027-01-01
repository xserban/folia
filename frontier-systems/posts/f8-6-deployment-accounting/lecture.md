# Cost and energy of a deployment

Source: https://xserban.github.io/folia/frontier-systems/posts/f8-6-deployment-accounting/ · Version 0.23 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [AI FinOps Overview: Managing AI Cost and Usage, t5], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*The lecture uses the example of Lecture 8.1 and assumes that you know what a prompt cache is (see Lecture 7.2). It does not give legal advice.*

## Introduction

Providers of language models publish a price for each million tokens, and the prices of two models can differ by a factor of five or more. A team that chooses between them on this basis compares the cost of text. What it needs is the cost of finished work, and the two can point in opposite directions. A cheap model may write longer answers, need more attempts, or make errors that a person has to correct.

This lecture shows how to account for a deployed model: for the cost of solved tasks, for the energy that it consumes, and for the records that the law requires.

**Running example.** The evaluation of Lecture 8.1 returns. Two models answer the same 200 questions. Model A answers 124 correctly, or 62%, and Model B 136, or 68%. Of the 200 questions, 117 are answered correctly by both, 7 only by A, 19 only by B, and 57 by neither. We now add prices. A costs \$0.50 for a million input tokens and \$2.50 for a million output tokens, and B costs five times as much. Every question has 3,840 tokens of prompt and 512 of answer, like the example request of Lecture 7.1. All these numbers are invented, and the prices were chosen so that the two models change places.

**Outline.** §1 follows one task from its tokens to the total cost and finds the point at which A and B change places. §2 looks at real prices, long sessions, and one’s own hardware. §3 reports measured costs of solved tasks. §4 adds a router, first by hand and then with published results. §5 is about energy, and §6 about the records required by law.

**To remember.** The price of a token is one factor in the cost of a deployment. The number of tokens, the attempts, and the errors are the others.

## Background: token, price, attempt, and outcome

**In short.** Providers charge for tokens. A task may need several attempts, and only some attempts are right. The cost of a successful outcome includes all of them.

A token is the unit in which a model reads and writes text. Providers count *input tokens*, which the model reads, and *output tokens*, which it writes, and charge different prices for them. Input that the provider has already processed for an earlier request can be read from a prompt cache at a lower price (see Lecture 7.2 §3).

As in Lecture 8.1, an *attempt* is one answer of the model to one question.

An *outcome* is what the user wanted: a correct answer, a repaired program, or a closed enquiry. The FinOps Foundation, an association for the management of cloud costs, defines the cost per successful outcome as the total cost of all runs divided by the runs that meet the quality bar [AI FinOps Overview: Managing AI Cost and Usage, t5]. It adds that failed and discarded runs still count as cost [Managing AI Token Costs from Direct Model Provider APIs, ¶42].

**To remember.** Attempts are paid for, and outcomes are what one wants. The cost of an outcome therefore depends on the share of attempts that succeed.

## 1. The cost of one task

**In short.** In our example, the model with the cheaper tokens costs less than a quarter as much for each right answer. This holds only as long as a wrong answer costs nothing. If a person needs one minute to correct an error, the dearer model becomes the cheaper choice, because it makes fewer errors. The two are equal when an error costs about 21 cents. This value is as uncertain as the scores: by the 95% interval of Lecture 8.1 it lies between 10 cents and never. “Never” means that B does not pay, whatever an error costs.

We calculate the cost of one question in three steps. The first counts tokens, the second right answers, and the third the work that errors cause.

### From tokens to an attempt

The cost of an attempt is the number of input tokens times their price, plus the number of output tokens times theirs. The two are kept apart because output tokens usually cost several times as much. Tokens that a model writes while it reasons, and that the user may never see, are normally billed as output.

One attempt of Model A costs \$0.0032, and one of Model B \$0.0160. The prompt has 7.5 times as many tokens as the answer, but only 1.5 times its cost. For all 200 questions the bill is \$0.64 with A and \$3.20 with B.

> **Calculation.** Price of one attempt: Model A: 3,840 × \$0.50 + 512 × \$2.50 = \$1,920 + \$1,280 for a million attempts, or \$0.0032 for one; Model B, at five times these prices: \$0.0160

In practice the length of the answers differs from model to model, and a cheap model can lose its advantage here already, as a measured case in §3 shows.

**To remember.** An attempt costs input tokens times input price plus output tokens times output price. Compare models by this sum, measured on your own requests.

### From an attempt to a right answer

A wrong answer is paid for like a right one. The model cost for each right answer is therefore the cost of an attempt divided by the share of right answers.

This gives \$0.0052 for each right answer of A, and \$0.0235 for B. Its higher score has reduced the ratio only from 5 to 4.6.

> **Calculation.** Model cost for each right answer: Model A: \$0.0032 ÷ 0.62 = \$0.0052; Model B: \$0.0160 ÷ 0.68 = \$0.0235; Ratio: 4.6

When only the model is counted, the cheaper attempt wins unless the other model has proportionally more right answers. To make up for a price five times as high, B would need five times as many right answers, which is impossible against a model that already reaches 62%. The quotient also hides an assumption: it treats a wrong answer as nothing worse than wasted money. That is acceptable if errors are recognised at once and thrown away without loss. Usually somebody has to deal with them.

**To remember.** Dividing the price by the share of right answers spreads the failures over the successes. It says nothing about the damage or the work that a failure causes.

### A person who corrects the errors

Suppose now that every wrong answer is noticed, and that a person replaces it with the right one. Then every question is solved in the end, and the two models can be compared fairly, because both lead to the same result. The cost for each question is the price of the attempt plus the share of wrong answers times the cost of a correction.

A person who is paid \$30 an hour and needs one minute costs \$0.50 for each correction. With A, 38% of the answers have to be corrected, with B 32%. A question then costs \$0.193 with A and \$0.176 with B. The model with the dearer tokens has become the cheaper choice. The bill for tokens is less than 2% of the cost of A, and a comparison of token prices would have looked only at this part.

> **Calculation.** Cost for each question at \$0.50 for a correction: Model A: \$0.0032 + 0.38 × \$0.50 = \$0.193; Model B: \$0.0160 + 0.32 × \$0.50 = \$0.176; Share of the model in the cost of A: 0.0032 ÷ 0.193 = 1.7%

At which cost of an error do the models change places, if the scores are taken as exact? B costs \$0.0128 more for each question and avoids 0.06 errors. The two are equal when an error costs \$0.0128 ÷ 0.06, or 21 cents, which is 26 seconds of the person’s time. If an error is cheaper than this, A is the better choice, and if it is dearer, B is. The table shows both sides, and Figure 1 draws them together with a router, which is explained in §4.

> **Calculation.** Cost of an error at which A and B are equal: Additional price: \$0.0160 − \$0.0032 = \$0.0128; Errors avoided: 0.38 − 0.32 = 0.06 for each question; \$0.0128 ÷ 0.06 = \$0.213, or 26 seconds at \$30 an hour

| Cost of an error | Example                     | Model A, for each question | Model B, for each question | Cheaper |
|:-----------------|:----------------------------|---------------------------:|---------------------------:|:--------|
| \$0              | wrong answers are discarded |                    \$0.003 |                    \$0.016 | A       |
| \$0.10           | 12 seconds of work          |                    \$0.041 |                    \$0.048 | A       |
| \$0.50           | one minute                  |                    \$0.193 |                    \$0.176 | B       |
| \$2.50           | five minutes                |                    \$0.953 |                    \$0.816 | B       |

Total cost of a question in the running example, with every error corrected by a person at \$30 an hour.

**Figure 1.** Total cost of a question with Model A and with a router, compared with Model B alone. Below the line at 100%, the option is cheaper than B. A is the cheapest at first, and each option is overtaken as an error becomes dearer. The figure takes the scores as exact. How uncertain the ranges are is shown below and in §4. *Try:* move the cost of an error from 5 cents to \$2.50, then choose the random router and check whether it is ever the cheapest. *Simplified:* every error is noticed and corrected at the same cost, both models write equally long answers, and the router itself costs nothing.

The calculation has two conditions. First, the errors have to be noticed. If a person has to read *every* answer to find them, this reading costs the same with both models and does not change the order, though it can be the largest item of the bill. Second, a noticed error has to be repairable. A wrong dose of a medicine or a deleted database is not a correction at a fixed price. For such errors the question is whether the model may be used at all, and no low price for a token compensates for them. Lecture 8.5 treats safeguards.

**To remember.** The dearer model pays when an error costs more than the additional price divided by the errors it avoids. In the example this is 21 cents, if the scores are exact.

### Uncertain scores

The value of 21 cents was calculated as if the two scores were exact. They are measured on 200 questions, and Lecture 8.1 shows how uncertain their difference is. When the texts to which the questions belong are taken into account, the difference of 6 points could be anything from −1 to 13 points.

If the true difference were 13 points, B would pay from \$0.10 for each error. With one point it would pay only from \$1.28, and with zero or less it would never pay. The point at which A and B are equal thus lies between 10 cents and never. The decision at one minute for each correction rests on a difference that the test has not shown, so more questions are needed before the choice is made. If an error costs less than 10 cents, the uncertainty does not matter, because A is then the better choice for every difference in this interval.

> **Calculation.** The same for other differences between the models: 1 point: \$0.0128 ÷ 0.01 = \$1.28; 13 points: \$0.0128 ÷ 0.13 = \$0.10

**To remember.** A break-even value is as uncertain as the difference on which it rests. Check whether the decision would change within the interval of that difference.

### Repeated attempts

A cheap model can be asked several times. This helps only if somebody or something can tell which attempt is right. For programs, tests can do this. For a summary there is often no such check.

A common estimate divides one by the share of right answers: at 62%, about 1.6 attempts would be needed for each right answer. It assumes that all questions are equally hard, so that a second attempt always has the same chance as the first. Real questions differ. A model fails at some of them every time, and these consume the most attempts.

In Lecture 8.1, A answers every question five times. It is right five times at 80 questions, and never at 36. We let it try until a free and reliable check accepts an answer, at most five times. It then solves 164 of 200 questions, or 82%, with 2.5 attempts for each solved question instead of 1.6. The 36 questions that it never solves take 43% of all attempts. Even so, the result is good. With \$0.50 for each remaining error, a question costs \$0.097, about half of the \$0.193 without repeats and less than the \$0.176 of B with one attempt.

> **Calculation.** Up to five attempts, stopped by the first right one: Mean attempts if 0, 1, 2, 3, 4, or 5 of five are right: 5, 3, 2, 1.5, 1.2, and 1; 36 × 5 + 18 × 3 + 20 × 2 + 22 × 1.5 + 24 × 1.2 + 80 × 1 = 416 attempts; 416 ÷ 164 solved questions = 2.5 attempts for each; Model cost: 416 × \$0.0032 ÷ 200 = \$0.0067 for each question, \$0.0081 for each solved one; The 36 unsolved questions take 180 of 416 attempts, or 43%

> **Calculation.** Repeats and a person: \$0.0067 + 0.18 × \$0.50 = \$0.097

In this example, a free and reliable check on Model A is worth more than the change to Model B with a single attempt. What B would achieve with the same check cannot be said, since the example contains no repeats of B. A check that accepts wrong answers produces errors that nobody notices, and a check that costs money has to be added for each attempt (see Lecture 7.8 §5). A limit on the number of attempts is also necessary, because without it the unsolvable questions would be tried for ever.

**To remember.** Repeats help where a check can recognise a right answer. Hard questions take a large share of the attempts, so one divided by the score underestimates the cost.

## 2. The price of an attempt

**In short.** Published prices differ between input, cached input, and output, and they change within months, so each one needs a date. In long sessions most tokens are input that the model has read before, and the discount for cached input decides what the session costs. On rented hardware, a request costs the time of the GPUs, including the hours in which they wait.

In the example the prices were given. In practice they have to be found, which is harder for three reasons. Prices change, the number of tokens in a long session is much larger than what the user typed, and a team may run the model on its own machines, where nobody sends a bill for tokens.

### Published prices

The table contains the prices that we hold for one model or more of each provider. For only a few of them did we read the provider’s own page. The others were copied by the authors of a study, and we state this for each row.

| Provider and model                   | Input | Input from the cache | Output | Date of the price                          | Read by us in        |
|:-------------------------------------|------:|---------------------:|-------:|:-------------------------------------------|:---------------------|
| Alibaba Cloud, Qwen3.8-Flash         |  0.15 |                0.016 |   0.47 | not stated                                 | study B              |
| Anthropic, Claude Haiku 4.5          |  1.00 |                 0.10 |   5.00 | 29 August 2026                             | study A              |
| Anthropic, Claude Opus 4.8           |  5.00 |                 0.50 |  25.00 | 29 August 2026                             | study A              |
| Anthropic, Claude Opus 5.6           |  4.00 |             not held |  20.00 | not stated, pages read on 24 December 2026 | provider’s own pages |
| DeepSeek, DeepSeek-R1                |  0.55 |                 0.14 |   2.19 | February 2025                              | provider’s own page  |
| DeepSeek, DeepSeek V4.1 Flash        |  0.15 |                0.003 |   0.60 | not stated                                 | study B              |
| Google, Gemini 2.5 Flash, batch mode |  0.15 |             not held |   1.25 | November 2025                              | study C              |
| OpenAI, GPT-5.4 mini                 |  0.75 |             not held |   4.50 | not stated, page read on 24 December 2026  | provider’s own page  |
| OpenAI, GPT-5.6 Luna                 |  1.00 |                 0.10 |   6.00 | 29 August 2026                             | study A              |
| OpenAI, GPT-5.6 Sol                  |  5.00 |                 0.50 |  30.00 | 29 August 2026                             | study A              |
| OpenAI, gpt-6-luna                   |  0.10 |                 0.01 |   0.50 | not stated                                 | study B              |
| Z.ai, GLM-5.3-Flash                  |  0.15 |                 0.03 |   0.50 | not stated                                 | study B              |

US dollars for a million tokens, in the alphabetical order of the providers. The rows from study B agree with the table in Lecture 7.2 §3. Apart from the row of Google, the sources name no special mode. We hold no price list of Meta, Mistral, or xAI.

Study A is by Parashar and co-authors. They took the prices on 29 August 2026 from the documentation of the providers [Parashar et al. 2026, Appendix A Model pricing and cost accounting]. Study B is by Reischl and Feurer and appeared in December 2026 (Reischl and Feurer 2026). Study C, on the reading of scanned documents, used public prices of November 2025 [The OLMOCR Project: Building Fully Open OCR using VLMs, E Pricing Calculations]. Its prices are those of batch mode where one exists [The OLMOCR Project: Building Fully Open OCR using VLMs, E Pricing Calculations], in which answers may arrive later, so the row of Google cannot be compared directly with the others. The pages of the providers are an announcement by OpenAI [OpenAI, GPT-5.4 mini and nano, Availability & pricing], a guide by Anthropic [Anthropic, vision (page), Resolution and token cost], which also confirms the \$1.00 for the input of Haiku 4.5, the system card of Opus 5.6 [System Card: Claude Opus 5.6 and Sonnet 5.6, Section 8.14.5 AutomationBench 1.5], and a report by DeepSeek [DeepSeek 2025, inference system overview, ¶19].

Output costs between about three and eight times as much as input in every row where we hold both. Input from the cache costs between a fiftieth and a quarter of other input. And the price is a property of an offer, which can change by the day, by the region, and by the contract. The list prices above contain no taxes and no individual discounts [Parashar et al. 2026, Appendix A Model pricing and cost accounting] where the study of August 2026 states them.

How fast prices fall

The research institute Epoch AI has followed the lowest price at which a given level of performance on a benchmark could be bought. By its estimate, this price fell by about 47% in each quarter since 2023, or to a thirteenth within a year [The plunging price of thought, Key takeaways].

The number does not say that the bill of a user falls as quickly. The authors themselves name models trained for the benchmarks, and a user who always changes to the cheapest model [The plunging price of thought, Overview], as reasons for caution. A user who stays with one model sees a lower price only when its provider reduces it. New products can also use many more tokens for each task.

**To remember.** A calculation of costs that is a year old describes another market. Keep the number of tokens, which can be priced again.

**To remember.** A price without a date and a kind of token is not usable. Record both, and read the provider’s page before a decision.

### Long sessions

An agent works in many calls. After each call it receives a result, for example the content of a file, and is called again with everything that has happened so far. The provider bills the complete input of each call, so the same tokens are billed again and again.

Let Model A work on a task in 20 calls. The first has a prompt of 3,840 tokens, and each later one is 500 tokens longer. Together they read 171,800 input tokens, of which only 13,340 are new. If the answers have 4,000 tokens in total, the session costs \$0.096 without a cache. With repeated tokens at a tenth of the price, and without a charge for writing to the cache, it costs \$0.025. The cache reduces the bill to about a quarter, although neither the model nor the work has changed.

> **Calculation.** A session of 20 calls: Input: 20 × 3,840 + 500 × (0 + 1 + … + 19) = 171,800 tokens; New among them: 3,840 + 19 × 500 = 13,340, so 92% are repeated; Without a cache: 171,800 × \$0.50 + 4,000 × \$2.50, for a million, = \$0.096; With a cache: 13,340 × \$0.50 + 158,460 × \$0.05 + 4,000 × \$2.50, for a million, = \$0.025; Ratio: 3.9

Measurements show the same pattern on a larger scale. In the traffic of GitHub Copilot, a coding assistant, in June and July 2026, a turn of the user caused on average 7 calls of a model, 1.15 million input tokens, 1.07 million of them cached, and 5,000 output tokens [Liu et al. 2026l, Table 4]. The median is much smaller, 360,000 input tokens, so a few long turns dominate the mean. At the prices of GPT-5.6 Sol in the table, the mean turn would cost about \$1.1, and \$5.9 without the cache. This is our calculation and not a bill of GitHub.

> **Calculation.** Cost of the mean turn: New input: 1.15 − 1.07 = 0.08 million tokens; GPT-5.6 Sol: 0.08 × \$5 + 1.07 × \$0.50 + 0.005 × \$30 = \$1.1; Without a cache: 1.15 × \$5 + 0.005 × \$30 = \$5.9

A small technical detail can therefore outweigh the choice of the model. In one experiment with Claude Haiku 4.5, a changed position of the cache marker reduced the cost of the same 62 runs from \$34.96 to \$10.42 [Reischl and Feurer 2026, Section 5.2 Pitfall 2: cache configuration is part of the treatment]. Lecture 7.2 §3 explains which changes in a prompt make its cache useless.

**To remember.** In a long session most tokens are repeated input. Its cost depends mainly on the number of calls and on the share that is read from the cache.

### An open model on GPUs paid by the hour

A team that runs an open model itself pays for GPUs by the hour. The cost of a request is then the time for which it occupies the GPUs, times their price. Lecture 7.1 §2 calculates 0.9 GPU-seconds for the example request in a full replica of a model with 70 billion parameters. Lecture 5.6 §4 assumes \$2 for a GPU-hour, and its §5 calculates when buying servers is cheaper than renting them.

At these values, the request costs \$0.0005. This is a lower bound for two reasons. First, real steps take longer. In two published cases they took about five times as long as calculated, but with few requests (see Lecture 7.1 §2). If each step of a full replica takes 25 ms longer, the factor is only 1.5. Secondly, a service is not full at every hour. At a quarter of the load, the request costs between \$0.003 and \$0.01. The range from \$0.0005 to \$0.01 includes the \$0.0032 of Model A. That price is invented, so the comparison only shows what has to be known: the speed that the hardware really delivers, and its load.

> **Calculation.** The example request on rented GPUs: 0.908 GPU-seconds × \$2 ÷ 3,600 = \$0.00050; Steps five times as long: \$0.0025, and at a quarter of the load \$0.0101; Steps 25 ms longer: prompt 136 + 25 = 161 ms, answer 511 × 48.87 ms ÷ 134 = 186 ms, together 347 instead of 227 ms, or 1.53 times; 1.53 × \$0.00050 = \$0.00077, and at a quarter of the load \$0.0031

The load matters because an idle GPU costs as much as a busy one. At a quarter of the full load, every request bears the cost of three empty places. Providers combine the traffic of many customers and can keep their machines busier than one team can. A team with steady traffic, or with a batch of work for the night, can come close to a full load as well. Lecture 7.6 §1 calculates how many replicas a varying load needs, and staff, storage, and networks have to be added.

**To remember.** On one’s own hardware a request costs GPU time, and unused time is part of it. Compare with a provider at the load that you expect and not at full load.

Who caused the cost: fields of a bill

A calculation as in §1 needs to know which task caused which tokens. The bill of a provider often shows only a sum for each model and day. FOCUS, an open format for cloud bills by the FinOps Foundation, addresses this. Version 1.5 was ratified on 3 December 2026 [Introducing FOCUS 1.5: AI Model Billing, Requester Attributi, ¶4].

It adds fields for the name of the model, the direction of the tokens, and their use of the cache: read, written, or not cached [Introducing FOCUS 1.5: AI Model Billing, Requester Attributi, ¶8]. Further columns name the user or service account behind a request [Introducing FOCUS 1.5: AI Model Billing, Requester Attributi, ¶14]. These are the quantities of our calculation, apart from one: the bill does not know whether the answer was right. We read the announcement and not the specification, and did not check which providers already supply the fields.

**To remember.** A bill can say who used how many tokens of which kind. Whether the task was solved has to be recorded by the application itself.

## 3. Measured costs of solved tasks

**In short.** Three studies measured cost and success together. In one, the model with the lower price for each token cost more than twice as much for each task. In another, two models with almost the same prices differed by a factor of about three in the cost of a solved task. In the third, one way of working cost about half as much again as another for each task, and twice as much for each solved task.

Do real models change places as in §1, even if only the bill of the provider is counted? Three studies of 2026 allow an answer. All of them concern programs or spreadsheets, where a test can decide whether a task is solved.

### Lower price, higher cost

Microsoft compared eight commercial models on coding benchmarks. The authors also develop a router, which is treated in §4. In the price list of the study, GPT-5 is cheaper than Claude Sonnet 4.6, with \$10 against \$15 for a million output tokens [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G Extended Evaluation], and also cheaper for input. The list has no date, and for the two models that also stand in §2, its input prices are lower than those of the providers, which the study does not explain. On BigCodeBench, a collection of 1,140 programming tasks, GPT-5 nevertheless cost 129% more than Sonnet [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G.2 Generalization Across Coding Benchmarks]. The authors name the reason: its answers were about five times as long as those of comparable models [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G.2 Generalization Across Coding Benchmarks].

It also solved fewer tasks, 42.9% [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G.2 Generalization Across Coding Benchmarks] against 52.5% [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G.2 Generalization Across Coding Benchmarks]. For each solved task it therefore cost 2.8 times as much. The result is not a property of the model alone. On the longer tasks of SWE-bench Verified, in the same study, GPT-5 cost 47% less than Sonnet, and solved 67.0% against 74.2%.

> **Calculation.** Cost for each solved task on BigCodeBench, relative to Claude Sonnet 4.6: Cost of a task: 1 + 1.288 = 2.29 times; 2.29 × 52.5 ÷ 42.9 = 2.8 times

**To remember.** A lower price for each token can come with a higher cost for each task, because the number of tokens belongs to the model as much as the price does.

### Similar prices, different costs

A preprint by Parashar and co-authors let agents work on SpreadsheetBench 2, a benchmark of long tasks on spreadsheets with several turns of a user. Claude Haiku 4.5 and GPT-5.6 Luna have the same price for input, a fifth of that of GPT-5.6 Sol and Claude Opus 4.8 (table in §2). Opus was measured with two settings for the effort that it spends on reasoning.

| Model                        | Cost for each task | Tasks passed | Cost for each task passed |
|:-----------------------------|-------------------:|-------------:|--------------------------:|
| Claude Haiku 4.5             |             \$0.37 |        15.8% |                    \$2.32 |
| Claude Opus 4.8, high effort |             \$2.01 |        32.1% |                    \$6.26 |
| Claude Opus 4.8, low effort  |             \$1.08 |        36.7% |                    \$2.95 |
| GPT-5.6 Luna                 |             \$0.19 |        27.4% |                    \$0.70 |
| GPT-5.6 Sol                  |             \$1.16 |        27.9% |                    \$4.15 |

Agents on SpreadsheetBench 2, measured by Parashar and co-authors (Parashar et al. 2026). The last column is our calculation. [Calculation: Cost for each task passed: GPT-5.6 Sol: \$1.159 ÷ 0.279 = \$4.15; GPT-5.6 Luna: \$0.193 ÷ 0.274 = \$0.70; Claude Opus 4.8, high effort: \$2.009 ÷ 0.321 = \$6.26; Claude Opus 4.8, low effort: \$1.081 ÷ 0.367 = \$2.95; Claude Haiku 4.5: \$0.367 ÷ 0.158 = \$2.32]

The costs for each task and the shares passed are from the table of results [Parashar et al. 2026, Table 4] of the study, in which each model works alone. The running text of the study disagrees with it. There, Haiku passes 16.4% [Parashar et al. 2026, Section 4.3 RQ3: Dependence on the candidate pair] and Luna 6.3 points more [Parashar et al. 2026, Section 4.3 RQ3: Dependence on the candidate pair], or 22.7%, where the table has 27.4%. Haiku needed about 41 calls and 1.6 million input tokens for a conversation, against about 25 calls and 0.9 million for the other models [Parashar et al. 2026, Section 4.3 RQ3: Dependence on the candidate pair]. At nearly the same price for a token, a passed task cost 3.3 times as much with Haiku as with Luna, or 2.7 times by the values of the running text. And Opus with *more* effort cost more and passed fewer tasks in this measurement. The study does not report whether this difference is more than chance (see Lecture 7.8 §4 for further measurements at several effort levels). On two separate samples of its 221 tasks [Parashar et al. 2026, Section 3 Experimental Setup], 4.6 points would not be. Both settings worked on the same tasks, however, which usually narrows the margin, and the study does not state how many tasks only one of them passed.

> **Calculation.** Haiku against Luna: By the table: \$2.32 ÷ \$0.70 = 3.3; By the text: (\$0.37 ÷ 0.164) ÷ (\$0.19 ÷ 0.227) = 2.7

> **Calculation.** The two settings of Opus: 36.7 − 32.1 = 4.6 points; As separate samples: 1.96 × √(0.367 × 0.633 ÷ 221 + 0.321 × 0.679 ÷ 221) = 8.8 points; On the same tasks, 81 and 71 passed, a difference of 10. If 26 were passed by one setting alone: 1.96 × √(26 − 10² ÷ 221) = 9.9 tasks. If 27 were: 10.1

The last column contains the price of the failed attempts, but not the harm that a failed task causes afterwards, so its order is conditional. By the rule of §1, Sol would be cheaper than Haiku if a failure cost more than about \$6.50. Such failures would be frequent, since every model failed at more than 60% of the tasks.

> **Calculation.** Cost of a failure at which Sol and Haiku are equal: Additional price: \$1.16 − \$0.37 = \$0.79; Failures avoided: 0.279 − 0.158 = 0.121; \$0.79 ÷ 0.121 = \$6.55

**To remember.** Models with similar prices can differ in the number of calls and in success. Choose a cheap model by its measured cost on your own tasks.

### Failures hidden by an average

Reischl and Feurer compared two ways in which an agent can use tools: single calls, or a short program that contains several calls. With Claude Haiku 4.5, the programs cost 54% more for each task, but 101% more for each solved task [Reischl and Feurer 2026, Section 7.1 Pitfall 5: cost without quality misleads], because only 46 instead of 60 of 62 runs succeeded [Reischl and Feurer 2026, Section 7.1 Pitfall 5: cost without quality misleads]. On a second set of tasks, the additional cost was 6% for each task, which can be chance, and 62% for each solved task [Reischl and Feurer 2026, Section 7.1 Pitfall 5: cost without quality misleads]. With the five other models, the two ways solved nearly the same runs [Reischl and Feurer 2026, Section 7.1 Pitfall 5: cost without quality misleads]. The authors conclude that the cost for each task hides a loss of reliability.

> **Calculation.** Haiku with programs instead of tool calls: Solved: 46 ÷ 62 = 74%, and 60 ÷ 62 = 97%; 1.538 × 60 ÷ 46 = 2.01 times the cost for each solved task

The cost for each *solved* task repairs this only in part. It can still not tell whether the failed tasks were the important ones. A report should therefore give three numbers side by side: the cost of an attempt, the share of solved tasks, and the number of tasks behind it.

**To remember.** Report cost and success together. An average cost for each task looks better when a system fails early and cheaply.

## 4. Routing between models

**In short.** A router sends easy questions to a cheap model and hard ones to a dearer model. It has to guess which is which, and its wrong guesses cost money or answers. In our example, a router that is somewhat better than chance is the best choice only while an error costs between 11 and 51 cents, and 200 questions are too few to confirm this range. Even if the texts are ignored, its lower limit lies between 6 and 68 cents, and its upper one between 16 cents and never. In one published test, a router saved about half of the cost of the strongest model, but a single cheaper model did nearly as well. A router has to be compared with random choice and with each model alone.

In the example of §1, most of B’s higher price is wasted. Both models answer 117 of the 200 questions correctly, and at another 57 both fail. Only at 19 questions does B help. If one could recognise these in advance, one could pay for B only there. A router attempts this: it reads a question and decides which model will answer it. Lecture 7.6 §2 treats another kind of routing, the choice between identical copies of *one* model.

### A router by hand

A perfect router would send exactly the 19 questions to B. It would answer 143 of 200 correctly, more than either model alone, for \$0.0044 for each question. No real router can know the answers in advance, so this is a limit and not a goal.

> **Calculation.** A perfect router: Right: 117 + 7 + 19 = 143, or 71.5%; Price: (181 × \$0.0032 + 19 × \$0.0160) ÷ 200 = \$0.0044

A realistic router makes mistakes in both directions. Let ours send 80 questions, or 40%, to B. The table shows what they are.

| Questions answered correctly by | Number | Sent to B | Effect                          |
|:--------------------------------|-------:|----------:|:--------------------------------|
| only B                          |     19 |        12 | 12 errors avoided, and 7 missed |
| only A                          |      7 |         3 | 3 new errors                    |
| both                            |    117 |        45 | higher price without a benefit  |
| neither                         |     57 |        20 | higher price without a benefit  |

Decisions of the invented router. It finds 63% of the questions that only B answers, although it sends only 40% of all questions to B.

The router answers 133 questions correctly, or 66.5%, and a question costs \$0.0083. It recovers three quarters of the difference between A and B, for a little over half the price of B.

> **Calculation.** The router of the example: Right: 117 both + 4 only A + 12 only B = 133, or 66.5%; Price: (120 × \$0.0032 + 80 × \$0.0160) ÷ 200 = \$0.0083

The first comparison is with chance. A router that sends 40% of the questions to B at random reaches 64.4% at the same price. Ours is 2.1 points better, or four questions of 200. If 80 questions are drawn at random, about one draw in 15 does as well or better. A router whose score lies on the line between the two models has learned nothing, even if it looks like a good compromise.

> **Calculation.** Sending 40% at random: 0.6 × 62% + 0.4 × 68% = 64.4%

> **Calculation.** Draws that match the router: The router gains 12 − 3 = 9 questions compared with A; 80 of the 200 questions are drawn at random, with 19 that gain a question and 7 that lose one; A gain of 9 or more has a probability of 6.7%, and the mean gain is 4.8

The second comparison is with each model alone, and it depends again on the cost of an error. As long as an error costs less than 11 cents, A alone is the cheapest. Between 11 and 51 cents it is the router, and above that B alone. The reason is that each step to a better option avoids errors at a higher price: the router pays 11 cents for each error that it avoids compared with A, and B pays 51 cents for each further one. Figure 1 shows the three ranges, and that the random router is never the cheapest.

> **Calculation.** Where the best choice changes: A and router: (\$0.0083 − \$0.0032) ÷ (0.665 − 0.62) = \$0.11; Router and B: (\$0.0160 − \$0.0083) ÷ (0.68 − 0.665) = \$0.51

Both limits are uncertain. The router answers nine questions more than A, and B only three more than the router. Even if the texts are ignored, the first difference is 4.5 ± 3.7 points, and the second is 1.5 ± 3.2. The lower limit could therefore lie between 6 and 68 cents, and the upper one between 16 cents and never. Related questions would make both ranges wider.

> **Calculation.** Intervals of the two limits, question by question: Router and A: 12 gained, 3 lost, standard error √(15 − 9² ÷ 200) ÷ 200 = 1.9 points, so 0.8 to 8.2 points; \$0.0051 ÷ 0.082 = \$0.06, and \$0.00512 ÷ 0.00756 = \$0.68; B and router: 7 gained, 4 lost, standard error √(11 − 3² ÷ 200) ÷ 200 = 1.65 points, so −1.7 to 4.7 points; \$0.0077 ÷ 0.047 = \$0.16, and no upper limit

The cost of the router itself is still missing. If Model A reads the prompt to decide, this adds \$0.0019 to each question, and the range of 11 to 51 cents shrinks to 16 to 38 cents. At \$0.0045 for each decision, it disappears.

> **Calculation.** A router that costs something: Model A reads 3,840 tokens: 3,840 × \$0.50, for a million, = \$0.0019; Lower limit: (\$0.0051 + \$0.0019) ÷ 0.045 = \$0.16; Upper limit: (\$0.00768 − \$0.00192) ÷ 0.015 = \$0.38; At \$0.0045, both limits are \$0.21

**To remember.** A router is useful in a range between two costs of an error. Its own cost makes this range narrower, and many more than 200 questions are needed to find the limits.

### Cascades

A router has to decide before it has seen an answer. A cascade asks the cheap model first, examines its answer, and calls the dearer model only if the answer seems wrong. The examination can be a test, a second model, or a trained estimate of the probability that the answer is right.

If a cascade passes on the same 80 questions to B, it reaches the same 66.5%. It costs \$0.0096 for each question instead of \$0.0083, because A has been paid for every question.

> **Calculation.** A cascade with the same decisions: \$0.0032 + 0.4 × \$0.0160 = \$0.0096

At equal decisions the router is therefore cheaper, and also faster, since a passed-on question waits for two answers. The advantage of the cascade is that its decisions can be better, because an answer shows more than a question. Where a program can be tested, the decision is as reliable as the tests (see Lecture 6.4 §3). For an open question, judging an answer can be as hard as answering it. Dekoninck and co-authors name these two abilities as the condition for each design: a router needs a reliable estimate of quality before the answer [Dekoninck et al. 2024b, Section 1 Introduction, ‘Importance of Quality Estimation’], a cascade one after it, and with inaccurate estimates the strategy will fail [Dekoninck et al. 2024b, Section 2 Routing as Linear Optimization, ‘Ex-Ante Quality Estimation’] even where routing suits the task.

**To remember.** A router pays for one model and decides on the question. A cascade pays the cheap model every time and decides on its answer. It is better where answers are easy to check.

### Published results

Four studies measured different things, so the table states for each the models, the test, and the two baselines from above. Three of the four groups evaluate a method of their own. Parashar and co-authors compare several simple rules, and the table contains the router that reads the history of the session.

| Who measured                                   | Models                                        | Test                                     | Random choice                              | Single models                                   | Router or cascade                                                                                            |
|:-----------------------------------------------|:----------------------------------------------|:-----------------------------------------|:-------------------------------------------|:------------------------------------------------|:-------------------------------------------------------------------------------------------------------------|
| Chen et al., 2023, own cascade                 | several, the best single one GPT-4            | news headlines                           | not reported                               | GPT-4: cost 33.1                                | share not stated in the table: same accuracy at a cost of 0.6, a saving of 98%                               |
| the same                                       | several, the best single one GPT-3            | questions in conversations               | not reported                               | GPT-3: cost 72.5                                | share not stated: saving of 59%                                                                              |
| Ong et al., 2024, own routers                  | GPT-4 and Mixtral 8x7B                        | school mathematics (GSM8K)               | 50% of calls to GPT-4 for half of the gain | not reported in this measure                    | trained on preferences of chat users: 54% to 59% of calls to GPT-4, with further graded examples: 34% to 45% |
| Microsoft, 2026, own router HyDRA              | five, the strongest Claude Sonnet 4.6         | 500 software issues (SWE-bench Verified) | not reported                               | Sonnet: 74.2%, GPT-5.3 Codex: 73.4%, saving 57% | share not stated in the table: 74.0%, saving 54%                                                             |
| Parashar et al., 2026, general model as router | GPT-5.6 Sol and Claude Haiku 4.5              | 112 tasks on spreadsheets (SheetCopilot) | 46% of the turns to Haiku: 19.8% at \$0.21 | Sol: 27.7% at \$0.36, Haiku: 20.5% at \$0.05    | 21% to Haiku: 26.8% at \$0.38                                                                                |
| the same                                       | GPT-5.6 Sol and GPT-5.6 Luna                  | the same                                 | 46% to Luna: 22.5% at \$0.22               | Sol: 25.9% at \$0.34, Luna: 28.6% at \$0.06     | 24% to Luna: 26.8% at \$0.39                                                                                 |
| the same                                       | Claude Opus 4.8 with high and with low effort | the same                                 | 46% to low effort: 24.3% at \$0.37         | high: 29.5% at \$0.37, low: 31.2% at \$0.27     | 23% to low effort: 31.2% at \$0.37                                                                           |

Routers and cascades in published tests. Costs are in dollars for each task, or in the units of the paper. A saving is relative to the strongest model. Except for Ong and co-authors, who count calls, the costs do not contain the router or the scorer itself.

The first row is a cost of 0.6 instead of 33.1 [Chen et al. 2023d, Table 3] and the second 29.6 instead of 72.5 [Chen et al. 2023d, Table 3], in the units of FrugalGPT. For the routers of Ong and co-authors, called RouteLLM, the number is the share of questions that go to GPT-4 when half of the difference between the two models is recovered, so less than 50% is better than chance [Ong et al. 2024, Table 3]. The values of Microsoft are from the main table of the study [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, Section 5.1 Multilingual Held-Out Evaluation], and those of Parashar and co-authors from the results on SheetCopilot [Parashar et al. 2026, Table 3]. Random choice sent about twice as many turns to the cheaper model as the router did [Parashar et al. 2026, Table 3], so it is not a comparison at equal shares. It also ran in a separate program, on 111 of the tasks. It passed fewer tasks than either model alone [Parashar et al. 2026, Section 4.1 RQ1: Decision rule and comparison with baselines] in all three pairs. For independent questions, as in our example, chance lies between the two models on average, but here the model can change within a conversation.

Three lessons can be drawn. First, *the training data matter*. The routers of Ong and co-authors, trained on comparisons made by chat users, were worse than random choice on school mathematics [Ong et al. 2024, Table 3]. Only with additional examples graded by a model did they need fewer calls than chance, 34% to 45% [Ong et al. 2024, Table 3].

Second, *the best single model is a strong competitor*. HyDRA saved 54% [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, Section 5.1 Multilingual Held-Out Evaluation] and lost 0.2 points against Sonnet. Its profiles of the models, however, had used results of the same test. Without these, and with another list of models, it saved 29.6% and stayed within 0.7 points of Sonnet in the study’s measure of quality [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G.2 Generalization Across Coding Benchmarks], although its threshold was still chosen on this test [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G.2 Generalization Across Coding Benchmarks]. GPT-5.3 Codex alone saved 57% [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, Section 5.1 Multilingual Held-Out Evaluation] and lost 0.8 points. For each solved issue, the two cost 0.46 and 0.43 of Sonnet alone, so the router has no advantage as long as a failure costs nothing. By the rule of §1, it pays against GPT-5.3 Codex only if an unsolved issue costs more than about five times what Sonnet costs for an issue. This rests on three issues of 500, which can be chance. The authors report no significant difference to Sonnet for either [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, G.1 Statistical Significance on SWE-Bench Verified]. In two of the three pairs of Parashar and co-authors, the cheap option alone was the better choice [Parashar et al. 2026, Section 4.3 RQ3: Dependence on the candidate pair]. In all three pairs, the router even cost slightly more than the dearer model alone, although these costs are exact only for the third pair. Chance is visible too: the same model, Sol, passed 27.7% of the tasks in one series and 25.9% in another. Which option is best is learnt only by measuring all models on one’s own tasks.

> **Calculation.** Cost for each solved issue, relative to Sonnet alone: HyDRA: (1 − 0.541) ÷ 0.740 × 0.742 = 0.46; GPT-5.3 Codex: (1 − 0.573) ÷ 0.734 × 0.742 = 0.43; GPT-5.4 mini: (1 − 0.786) ÷ 0.694 × 0.742 = 0.23; Claude Haiku 4.5: (1 − 0.117) ÷ 0.694 × 0.742 = 0.94

> **Calculation.** HyDRA against GPT-5.3 Codex, in units of the cost of Sonnet for an issue: Additional price: 0.459 − 0.427 = 0.032; Failures avoided: 0.740 − 0.734 = 0.006; 0.032 ÷ 0.006 = 5.3

Third, *a saving in a test is not a saving in operation*. In a trial with nearly one million users of Visual Studio Code in each group, HyDRA replaced an earlier rule for choosing a model. The cost of a request fell by 2.3% [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, Section 6.1 Production A/B Flight], and the total cost stayed about the same, because users sent more requests [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, Section 6.1 Production A/B Flight]. The two numbers have different baselines, since the 54% refer to Sonnet for every task. Compared with the strongest model for all requests, the authors estimate a saving of 7% to 20% [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, Section 6.1 Production A/B Flight]. The trial did not measure whether answers were right [HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous, Section 6.1 Production A/B Flight].

**To remember.** A claimed saving needs four statements: which models, which test, what random choice achieves, and what the best single model achieves.

### Changing the model within a conversation

In a long conversation, a change of the model has an additional cost, because the new model cannot use the cache of the old one. In the traffic of GitHub Copilot, the share of input read from the cache was only 6% directly after a change [Liu et al. 2026l, Section 4.4 Model Switches], compared with 52% on average at the beginning of a new turn [Liu et al. 2026l, Abstract].

Parashar and co-authors calculated when a change pays for itself. Take a conversation of one million tokens, or any other length, and the prices of §2. After a change from Sol down to Haiku, the first call reads the conversation without a cache, at \$1.00 for a million tokens instead of \$0.50. Each later call reads it at \$0.10 instead of \$0.50. The change has paid for itself after 1.25 later calls [Parashar et al. 2026, Section 4.4 RQ4: Interaction with prompt caching], so after two. A change up from Haiku to Sol costs about \$4.90 for a million tokens, and never pays back on the input [Parashar et al. 2026, Section 4.4 RQ4: Interaction with prompt caching]. It can still be right if the stronger model solves a task at which the weaker one would fail.

> **Calculation.** Changing the model within a conversation, for a million tokens of context: To Haiku, first call: \$1.00 instead of \$0.50, or \$0.50 more; Each later call: \$0.10 instead of \$0.50, or \$0.40 less; \$0.50 ÷ \$0.40 = 1.25 later calls; To Sol, first call: \$5.00 instead of \$0.10, or \$4.90 more

The calculation covers input only. It assumes that the old model would find the whole conversation in its cache, and after a longer pause this is not certain. It leaves out charges for writing to a cache, and a weaker model that needs more calls.

**To remember.** Decide early in a conversation which model works on it. A later change upwards makes the new model read everything again at the full price.

## 5. Energy

**In short.** The energy for an answer can be stated for the chip, for the whole server, or for the building, and for Google’s median prompt the last is 1.7 times the first. Google and OpenAI have published estimates from measurements in their own services, 0.24 watt-hours for the median text prompt and 0.33 for the median request. They cover different things and cannot be ranked. For the energy of a whole service, the mean is needed, which is almost nine times the median at OpenAI.

A deployment consumes electricity as well as money. Lecture 1.4 §8 derives the energy of a token as power divided by throughput. This section treats the next question: what do the published figures for one request include, and what may be concluded from them? A request is here one interaction of a user, with all calls of models that its answer needs [Inference Water and Energy Use, Section 3.1.3 ChatGPT and Codex]. OpenAI calls this a query.

### Where the boundary lies

The energy of a request can be measured at three boundaries, each of which contains the one before.

1.  **Chip.** The accelerators while they work on requests.
2.  **Server.** In addition the processors and memory of the host, and machines that wait for work.
3.  **Building.** In addition cooling and losses in the supply of electricity. The ratio of the whole building to its computers is the power usage effectiveness.

Google measured all parts for its Gemini app. The median text prompt in May 2025 consumed 0.24 watt-hours: 0.14 in the accelerators, 0.06 in the host, 0.02 in idle machines, and 0.02 as overhead of the building [Elsworth et al. 2025, Table 1]. For comparison, the authors also applied a narrower method, which counts only the accelerators and only the tenth of the data centres with the best efficiency. It gives 0.10 watt-hours [Elsworth et al. 2025, Section 4.1 Gemini Energy Consumption] for the same prompt. The whole is 1.7 times the part of the accelerators.

> **Calculation.** Google’s parts: 0.14 + 0.06 + 0.02 + 0.02 = 0.24 Wh; 0.24 ÷ 0.14 = 1.7

**Figure 2.** Energy for one request as published by Google and by OpenAI, with the boundary of each figure. The two upper bars describe the same prompt. The first counts only the accelerators, and only in the most efficient data centres. *Try:* change from the median to the mean. The axis becomes ten times as long, and the bars of Google disappear, because the company has not published a mean. *Simplified:* the bars of OpenAI for its computers and for the whole building are drawn separately, because the two medians can belong to different requests.

**To remember.** A figure for energy needs its boundary: chip, server, or building. The same prompt had 0.10 or 0.24 watt-hours, depending on what was counted and in which data centres.

### Figures published by companies

The table lists all companies for which we hold figures about their own services.

| Company | Published figure                                                                          | Boundary                                               | Traffic and date                                                                 | Not stated             |
|:--------|:------------------------------------------------------------------------------------------|:-------------------------------------------------------|:---------------------------------------------------------------------------------|:-----------------------|
| Google  | median 0.24 Wh                                                                            | building, with idle machines                           | text prompts in the Gemini app, May 2025                                         | mean, number of tokens |
| Mistral | 1.14 g of CO₂-equivalent and 45 mL of water for an answer of 400 tokens, read second-hand | life cycle, with the manufacture of the hardware       | answers of Le Chat, 2025                                                         | energy for one request |
| OpenAI  | median 0.33 Wh, mean 2.9 Wh                                                               | building, with idle machines and machines under repair | a sample of 0.1% of the queries in ChatGPT and Codex, without the API, July 2026 | number of tokens       |

Figures of companies about their own services (Elsworth et al. 2025) (Inference Water and Energy Use). We hold none by Anthropic, DeepSeek, Meta, or xAI.

The figures of Mistral [Inference Water and Energy Use, Section 2 Prior Work] we read only in the reports of OpenAI and Google. OpenAI adds that they do not state the energy of a single request [Inference Water and Energy Use, Section 2 Prior Work]. OpenAI states 0.33 watt-hours for the median and 2.9 for the mean [Inference Water and Energy Use, Section 4 Results], from a sample of 0.1% of the queries [Inference Water and Energy Use, Section 3.1.3 ChatGPT and Codex]. Its boundary includes idle machines and machines under repair [Inference Water and Energy Use, Section 3.1.1 Data Center Energy].

All three are statements of a company about itself. OpenAI’s method was reviewed by an outside expert, who had no access to the data or the code [Inference Water and Energy Use, Section 3.5 External Review]. The measurements covered over 27% of the company’s fleet for inference [Inference Water and Energy Use, Section 3.4 Data Coverage and Limitations]. Google’s paper mentions no outside review of its own figures, and calls the study of Mistral peer-reviewed [Elsworth et al. 2025, Section 2.1 Estimated metrics].

May one conclude that a request to Gemini needs less energy than one to ChatGPT, because 0.24 is less than 0.33? No. OpenAI itself writes that the results are not directly comparable [Inference Water and Energy Use, Section 5 Conclusions], since its boundary is wider and its requests include more than text. In addition, 14 months lie between the two measurements, and neither company states how many tokens the median request has. A shorter answer needs less energy on every system.

**To remember.** Compare two figures for energy only if boundary, traffic, date, and number of tokens agree. For no two companies is this the case at present.

### Median and mean

OpenAI’s mean of 2.9 watt-hours is almost nine times its median of 0.33. The authors explain this by users with longer and harder tasks, which need many more tokens [Inference Water and Energy Use, Section 4 Results]. One request in ten needs more than 2.7 watt-hours, and by our calculation this tenth consumes more than half of the energy. The mean, multiplied by the number of requests, gives the sum.

> **Calculation.** Share of the tenth with the highest energy: Half of the requests need at most 0.33 Wh, the next 40% at most 2.7 Wh; Together at most 0.5 × 0.33 + 0.4 × 2.7 = 1.25 Wh of the mean of 2.9 Wh; The last tenth: at least 1 − 1.25 ÷ 2.9 = 57%

As an example, 100 million requests consume 290 megawatt-hours. With the median the result would be 33, which is far too low. Whoever plans a power supply or estimates the effect of a service therefore needs the mean. A report that gives only a median, as Google’s does, cannot be used for this.

> **Calculation.** Energy of 100 million queries: By the mean: 100 million × 2.9 Wh = 290 MWh; By the median: 100 million × 0.33 Wh = 33 MWh

What does the energy cost? At 8.34 cents for a kilowatt-hour, an average industrial price in the United States in 2024 (see Lecture 5.6 §3), the mean request of OpenAI needs electricity for \$0.0002. That is small compared with the prices of an attempt in §1 and §2. In our view, energy matters more as a limit of the supply and for its emissions than for the bill of a request.

> **Calculation.** Electricity for one query: 0.0029 kWh × \$0.0834 = \$0.00024

**To remember.** Use the median for a typical request and the mean for a sum. For skewed traffic, the two can differ by a factor of nine.

Water and carbon

Both are usually calculated from the energy. Water for cooling is the energy of the computers times the water usage effectiveness of the site, in litres for a kilowatt-hour. Emissions are the energy times the emission factor of the electricity, in grams of CO₂-equivalent for a kilowatt-hour.

The emission factor depends on a decision in accounting. The *location-based* factor describes the electricity of the local grid. The *market-based* factor subtracts clean electricity that the company has bought by contract. For 2024, Google states 345 grams for the first and 94 for the second [Elsworth et al. 2025, Section 3.3 Emissions & Water Metrics Methodology]. The same 0.24 watt-hours then stand for 0.083 or 0.023 grams of CO₂-equivalent. Google publishes the market-based value for a prompt, 0.03 grams with the manufacture of the hardware. OpenAI publishes a location-based one, 0.15 grams at the median [Inference Water and Energy Use, Section 4.1 Indirect Water Use].

> **Calculation.** Emissions of the same electricity: Location-based: 0.00024 kWh × 345 g = 0.083 g; Market-based: 0.00024 kWh × 94 g = 0.023 g

**To remember.** Two figures for carbon are comparable only if both are location-based or both are market-based. The choice can change the result by more than a factor of three.

Tokens for each second and megawatt

Benchmarks of hardware report the energy in another form. InferenceX, a benchmark by the company SemiAnalysis, gives the tokens for each second and megawatt. For DeepSeek-R1 at 120 tokens a second for each user, its page showed 2,132,361 for NVIDIA’s GB200 NVL72, a rack of 72 GPUs, and 649,556 for the B200 of the same generation [B200 vs GB200 NVL72: DeepSeek R1 Benchmark \| InferenceX, DeepSeek R1 — B200 vs GB200 NVL72; B200 vs GB200 NVL72: DeepSeek R1 Benchmark \| InferenceX, DeepSeek R1 — B200 vs GB200 NVL72] in December 2026.

A megawatt is a million joules a second. A million divided by the figure is therefore the energy for each token in joules: 0.47 and 1.54. The page does not state whether the megawatt includes the server or the building, or whether tokens of the prompt are counted. The ratio of the two systems can be used, but the absolute values cannot be compared with those of Google or OpenAI.

> **Calculation.** Energy for each token: GB200 NVL72: 1,000,000 ÷ 2,132,361 = 0.47 J; B200: 1,000,000 ÷ 649,556 = 1.54 J

**To remember.** A million divided by the tokens for each second and megawatt gives the joules for each token. Without its boundary, the figure serves only to compare systems within the same benchmark.

## 6. Records required by law

**In short.** Laws now require records of models and their operation. In the European Union, providers of general-purpose models have to document the training compute and the energy consumption of the model, and those with the largest models have to report serious incidents. Three states of the United States have passed laws with periods of 15 days or 72 hours for incidents. Who has to do what depends on the role of a company. This section reports the texts as we hold them and is not legal advice.

The accounts of the earlier sections serve the team itself. Other records are required by law, and some of them contain the same numbers. Our sources are the consolidated text of the European AI Act of 27 July 2026, which is a documentation tool without legal effect [AI Act, consolidated text of 27 July 2026, ¶2], and a report by an authority of California. The law can have changed since. Lecture 9.7 §6 treats the duties to document training data. **This section is not legal advice, and no lawyer has reviewed it.**

### European Union

The AI Act distinguishes roles. A *provider of a model* develops a model that can serve many purposes and places it on the market. A *provider of a system* builds a product with it. A *deployer* uses a system in its own work. One company can have several roles. A general-purpose model is presumed to be especially capable, and to have a systemic risk, if its training took more than 10²⁵ floating point operations [AI Act, consolidated text of 27 July 2026, ¶1001].

| Who                                    | What                                                                                       | Article      | Applies                                    |
|:---------------------------------------|:-------------------------------------------------------------------------------------------|:-------------|:-------------------------------------------|
| Provider of a general-purpose model    | technical documentation, with the training compute and the energy consumption of the model | 53, Annex XI | since 2 August 2025                        |
| the same                               | information for companies that build on the model                                          | 53           | since 2 August 2025                        |
| the same                               | public summary of the training content                                                     | 53           | since 2 August 2025                        |
| Provider of a model with systemic risk | notice to the Commission within two weeks                                                  | 52           | since 2 August 2025                        |
| the same                               | record and report of serious incidents                                                     | 55           | since 2 August 2025                        |
| Provider of a high-risk system         | report of a serious incident within 15 days of becoming aware of it, in some cases 2 or 10 | 73           | by the text since 2 August 2026, see below |
| Deployer of a high-risk system         | logs under their control kept for at least six months, unless other law provides otherwise | 26           | from December 2027 or August 2028          |

Duties to record and to report in the AI Act, selected from the consolidated text of 27 July 2026. The selection is ours and not complete.

**Providers of general-purpose models** have to keep technical documentation of the model up to date [AI Act, consolidated text of 27 July 2026, ¶1017] and give it to the authorities on request. It contains the training compute [AI Act, consolidated text of 27 July 2026, ¶2277] and the known or estimated energy consumption [AI Act, consolidated text of 27 July 2026, ¶2278]. If the energy is not known, it may be based on the compute [AI Act, consolidated text of 27 July 2026, ¶2279]. A second set of documents goes to companies that build on the model [AI Act, consolidated text of 27 July 2026, ¶1019], and a summary of the training content [AI Act, consolidated text of 27 July 2026, ¶1027] is public.

**Providers of models with systemic risk** also have to notify the Commission within two weeks after the threshold is met, or after it becomes known that it will be met [AI Act, consolidated text of 27 July 2026, ¶1005], and to record serious incidents and report them without undue delay [AI Act, consolidated text of 27 July 2026, ¶1059].

**High-risk systems** are those that the Act classifies as such by Article 6 with its Annexes I and III, for example for recruitment [AI Act, consolidated text of 27 July 2026, ¶2090]. Their providers have to report a serious incident as soon as a causal link to the system, or its reasonable likelihood, is established, and at the latest 15 days after they or, where applicable, the deployer become aware of it [AI Act, consolidated text of 27 July 2026, ¶1432]. This outer limit falls to two days [AI Act, consolidated text of 27 July 2026, ¶1434] for a widespread infringement or a serious and irreversible disruption of critical infrastructure, and to ten days for a death, where a suspected link suffices [AI Act, consolidated text of 27 July 2026, ¶1435]. Their deployers have to keep the automatic logs that are under their control for a period that suits the purpose of the system, and at least six months, unless Union or national law, in particular on personal data, provides otherwise [AI Act, consolidated text of 27 July 2026, ¶701].

Four details change who is affected and when. Models with open weights, a free and open-source licence, and published information on architecture and use are exempt from the first two duties, unless they have a systemic risk [AI Act, consolidated text of 27 July 2026, ¶1028]. Models that were on the market before 2 August 2025 have until 2 August 2027 [AI Act, consolidated text of 27 July 2026, ¶1975]. The requirements for high-risk systems in Chapter III, Sections 1 to 3, apply later than first planned. The Act as published in 2024 gave 2 August 2026 [AI Act, Regulation (EU) 2024/1689, Official Journal, ¶875] as the general date and 2 August 2027 [AI Act, Regulation (EU) 2024/1689, Official Journal, t650] for products of Annex I. The consolidated text names one amendment, Regulation (EU) 2026/1744 of 8 July 2026 [AI Act, consolidated text of 27 July 2026, t2], and gives 2 December 2027 for the uses listed in Annex III [AI Act, consolidated text of 27 July 2026, ¶2023] and 2 August 2028 for products of Annex I [AI Act, consolidated text of 27 July 2026, ¶2024]. The duty to report incidents in Article 73 is not in these sections, and a study of incident reports states that it applies from 2 August 2026 [Pustozerova et al. 2026, Related Laws and Standards]. What it demands before a system counts as high-risk is a question for a lawyer. And providers of general-purpose models can be fined up to 3% of their worldwide annual turnover or 15 million euros, whichever is higher [AI Act, consolidated text of 27 July 2026, ¶1904]. According to the Commission, it enforces these duties from 2 August 2026 [Guidelines on obligations for General-Purpose AI providers, What are the next steps on enforcement?].

We hold neither the amending regulation itself nor another one of the same year, (EU) 2026/1755, which the consolidated text does not name. We do not know whether the latter affects these duties or dates.

Periods in the Code of Practice

“Without undue delay” is not a number. The General-Purpose AI Code of Practice, which providers can sign voluntarily, sets periods. Until a harmonised standard is published, a provider of a model with systemic risk can rely on such a code to show that it complies with this duty [AI Act, consolidated text of 27 July 2026, ¶1062]. For signatories, the first report on a serious incident is due after the following times.

| Kind of incident                                                         |                                                                                                                 First report within |
|:-------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------:|
| serious and irreversible disruption of critical infrastructure           | 2 days [EU AI Act: General-Purpose AI Code of Practice, Commitment 9 Serious incident reporting, ‘Measure 9.3 Reporting timelines’] |
| serious breach of cybersecurity, including the loss of the weights       |                                                                                                                              5 days |
| death of a person                                                        |                                                                                                                             10 days |
| serious harm to health, fundamental rights, property, or the environment |                                                                                                                             15 days |

Periods for signatories, from the moment at which they learn that their model is involved (EU AI Act: General-Purpose AI Code of Practice).

A report on an open case is updated at least every four weeks [EU AI Act: General-Purpose AI Code of Practice, Commitment 9 Serious incident reporting, ‘Measure 9.3 Reporting timelines’], and the final one is due 60 days after its resolution [EU AI Act: General-Purpose AI Code of Practice, Commitment 9 Serious incident reporting, ‘Measure 9.3 Reporting timelines’]. The records of incidents are kept for at least five years [EU AI Act: General-Purpose AI Code of Practice, Commitment 9 Serious incident reporting, ‘Measure 9.4 Retention period’].

**To remember.** The Act demands a report without undue delay. The Code translates this into 2 to 15 days, for those who have signed it.

**To remember.** In the texts read here, the duties, their dates, and the periods differ by role: provider of a model, provider of a system, or deployer.

### Three states of the United States

For the United States we hold no statute, but a report by the California Department of Technology that compares several laws. All three laws below concern developers of very large models, trained with more than 10²⁶ operations [Transparency in Frontier Artificial Intelligence Act (SB 53), California Department of Technology]. As the report describes them, the duties fall on the developers, and most of them only on those with a yearly revenue above 500 million dollars.

| State and law                                         | Applies                              | Report of a critical safety incident | With imminent danger to persons |
|:------------------------------------------------------|:-------------------------------------|:-------------------------------------|:--------------------------------|
| California, Senate Bill 53                            | since 1 January 2026                 | 15 days                              | 24 hours                        |
| Illinois, Artificial Intelligence Safety Measures Act | from 1 January 2027, parts from 2028 | 72 hours                             | 24 hours                        |
| New York, RAISE Act                                   | from 1 January 2027                  | 72 hours                             | 24 hours                        |

Laws of three states on very large models, as described by an authority of California in a report of November 2026 (Transparency in Frontier Artificial Intelligence Act (SB 53)). The same report lists a law of South Korea without a fixed period for incidents.

The law of California took effect on 1 January 2026 [Transparency in Frontier Artificial Intelligence Act (SB 53), Executive Summary] and gives 15 days, or 24 hours if there is an imminent risk of death or serious injury [Transparency in Frontier Artificial Intelligence Act (SB 53), Introduction]. The law of New York takes effect on 1 January 2027 [Transparency in Frontier Artificial Intelligence Act (SB 53), New York RAISE Act] and shortens the period to 72 hours [Transparency in Frontier Artificial Intelligence Act (SB 53), California Department of Technology]. That of Illinois starts on the same day, with parts from 2028 [Transparency in Frontier Artificial Intelligence Act (SB 53), Illinois AI Safety Measures Act], and also demands a report within 72 hours [Transparency in Frontier Artificial Intelligence Act (SB 53), Illinois AI Safety Measures Act].

**To remember.** By this report, the period is 15 days or 72 hours, and 24 hours if persons are in imminent danger. Which of the laws applies to a company is a question for a lawyer.

### What a team records

Most readers build a product on a model or operate one, and for them the internal and the legal records may overlap. If each attempt leaves one entry, the entry can answer most of the questions in this lecture.

| Entry for each attempt                            | Needed for                                          |
|:--------------------------------------------------|:----------------------------------------------------|
| identifier of the task, and number of the attempt | cost of a solved task, with its repeats (§1)        |
| model, version, and provider                      | comparison of models, and questions of an authority |
| tokens of input, of cached input, and of output   | price (§2), and later calculation with new prices   |
| decision of the router, and its reason            | errors of the router (§4)                           |
| result of the check, and correction by a person   | share of right answers, and cost of an error (§1)   |
| time, and link to an incident if there was one    | periods for reports (§6)                            |

A proposal of ours for the smallest useful entry. No law that we read prescribes this list.

The contents of prompts and answers are missing on purpose. They can contain personal data, and every copy of them needs a period of retention (see Lecture 8.4 §1). Lecture 9.5 §4 treats the reports after an incident.

**To remember.** Record tokens, model, result, and correction for each attempt. Prices can be added later, but a result that was not recorded is lost.

## 7. Summary

**In short.** The cost of a deployment is counted for each solved task: attempts, repeats, cached and new tokens, idle hours, and people who correct errors. The dearer model pays when an error costs more than the additional price divided by the errors it avoids, and this value is as uncertain as the scores. The same care applies to energy and to legal records: state what was counted, when, and by whom.

- **An attempt** costs its tokens times their prices. The number of tokens belongs to the model, so a lower price does not guarantee a lower cost.
- **An error** has a cost of its own. In the example, A is the better choice below 21 cents for an error and B above, although B’s tokens cost five times as much.
- **Repeats** help where a check recognises a right answer. Hard questions take a large share of the attempts.
- **Long sessions** consist mostly of repeated input. The number of calls and the cache determine their cost.
- **One’s own hardware** has to be paid for while it waits, so its load and the speed that it really delivers decide whether it is cheaper than a provider.
- **A router** has to beat random choice and each single model. In the example it is the best choice between 11 and 51 cents for an error, if its own cost is ignored. Both limits are uncertain.
- **Energy** needs a boundary, and the sum needs the mean.
- **The law** asks for records that depend on the role of a company.

| Question                     | Calculation                                                           | Condition                               | If it fails                                                                  |
|:-----------------------------|:----------------------------------------------------------------------|:----------------------------------------|:-----------------------------------------------------------------------------|
| Which of two models?         | additional price ÷ errors avoided, compared with the cost of an error | errors are noticed and can be corrected | compare the harm first, and the price only among models that are safe enough |
| Does the difference count?   | the same with both ends of the interval                               | tested on the kind of question in use   | test more questions                                                          |
| Repeat or change the model?  | attempts by question, with a limit                                    | a reliable check                        | one attempt with the better model                                            |
| Is a router worthwhile?      | price and errors, against random choice and each model alone          | measured on one’s own questions         | the best single model                                                        |
| Rent GPUs or buy tokens?     | GPU time at the expected load                                         | steady traffic                          | a provider                                                                   |
| What does a service consume? | mean × number of requests                                             | the same boundary for all parts         | state the range                                                              |

The questions of this lecture and how to decide them.

**To remember.** Before you compare prices, ask what an error costs. In the example, the choice of the model depends on it.

## 8. Open questions

- **What does an error cost in practice?** Everything in §1 depends on this value, and we found no published measurement for a deployed language model. It can be measured by recording how long people need for corrections.
- **Do savings of routers last?** The published tests use a fixed set of questions and fixed prices. Models and prices change within months, and a router trained on old differences may then send questions to the wrong model.
- **How much energy does a request need at other companies?** For most of them there is no published figure, and for the two with a measured one, the number of tokens is missing.
- **How will the energy of a model be stated under the AI Act?** The Act accepts known or estimated values. The passages that we read prescribe no boundary, so two providers could document different things. One study reads the value as mainly the energy of training and development, and adds that the Act does not settle this [Llopis-Garcia 2026, 2. Literature Review].

## 9. Check yourself

**Explain**

1.  A colleague chooses the model with the lowest price for a million tokens. Name three ways in which this choice can lead to the higher cost for each solved task.
2.  Why does a router that sends 40% of the questions to the better model at random never become the cheapest option, although its score lies above that of the cheap model?

**Estimate**

3.  An attempt with Model C costs \$0.004 and is right in 75% of cases. With Model D it costs \$0.020 and is right in 81%. From which cost of an error does D pay, if the shares are exact? Which model is cheaper if a correction costs \$0.10? How does the first result change if the difference can be anything from −1 to 13 points?
4.  A request has 1,000 tokens of prompt, and the answer 2,000. Calculate the attempt for the prices of Models A and B in the running example. B now solves the same task with an answer of 300 tokens. How large is the difference that remains?

**Diagnose**

5.  An announcement states: “Our router reduces costs by 50% compared with the strongest model, at the same quality.” Which statements are missing?
6.  A city calculates the electricity of a service from the published median of 0.3 watt-hours and 20 million requests a day. The mean is 1.5 watt-hours. What is the result, what should it be, and why do the two values differ?

**Decide**

7.  In the running example, a second router sends only 40 questions to B: 10 of the 19 that only B answers correctly, 1 of the 7 that only A answers correctly, and 29 others. Compare it with the router of §4. In which range of the cost of an error is it the best choice among A, B, and itself?
8.  A team processes documents every night at full load, and answers questions of employees during the day at about a quarter of the load. It can use the GPUs of §2 or a provider at the prices of Model A. What do you recommend for each, and which number would you measure first?

Answers

1.  The model can write longer answers, so that an attempt costs more in spite of the lower price. It can need more attempts or more calls. It can make more errors, which people have to correct. In a long session, a missing discount for cached input can have the same effect.

2.  For independent questions, random choice gives a mixture of the two models, in price and in errors. Its total cost always lies between the costs of A and B, or is equal to both where they are equal. One of the two is therefore always at least as cheap.

3.  The additional price is \$0.016, and 0.06 errors are avoided. D pays from \$0.016 ÷ 0.06, or about \$0.27. At \$0.10, C costs \$0.004 + 0.25 × \$0.10 = \$0.029 and D \$0.020 + 0.19 × \$0.10 = \$0.039. C is cheaper. With 13 points, D pays from \$0.016 ÷ 0.13, or about \$0.12, and with zero or less never. The value of \$0.27 thus lies between 12 cents and never.

4.  A: 1,000 × \$0.50 + 2,000 × \$2.50, for a million, = \$0.0055. B: \$0.0275. With 300 tokens of answer, B costs 1,000 × \$2.50 + 300 × \$12.50, for a million, = \$0.0063. The ratio falls from 5 to 1.1, and a small difference in errors now decides.

5.  The models and the test, the number of questions and the interval of the quality, the result of random choice at the same share, and the result of the best single cheaper model. It is also open whether the cost of the router itself is included, and whether its training data resemble one’s own questions.

6.  The result is 6 megawatt-hours a day, and it should be 30. A few long requests consume most of the energy. The median ignores their size, whereas a sum contains them.

7.  It answers 117 + 6 + 10 = 133 questions correctly, or 66.5%, exactly as many as the first router. Its price is (160 × \$0.0032 + 40 × \$0.0160) ÷ 200 = \$0.0058 instead of \$0.0083, so it is better at every cost of an error. Compared with A it pays from \$0.0026 ÷ 0.045, or about 6 cents. B pays only from \$0.0102 ÷ 0.015, or about 68 cents. As in §4, both limits are uncertain.

8.  At full load, a request costs between about \$0.0008 and \$0.0025 on the GPUs, depending on how much longer the real steps take. This is less than the \$0.0032 of the provider. At a quarter of the load it costs between \$0.0031 and \$0.0101, as much as the provider or three times as much. The GPUs suit the nightly work, and the provider is the safer choice for the day. If the GPUs are rented for the whole day anyway, the questions of the employees should run on them as well, because the hours are already paid. The first number to measure is the number of requests that the real system completes in an hour, since the factor between calculated and real steps is known only roughly.

## 10. Limits of the evidence

**Invented and measured.** The questions, prices, tokens, repeats, and routers in the blue margin are invented. They show how the calculation works and not how large the effects are in practice. The cost of a person, \$30 an hour, is an assumption.

**Prices.** Only three rows of the table in §2 come from a page of the provider itself, and one of them is from February 2025. The others are second-hand. Every price can have changed.

**Studies of cost and routing.** They concern programs, spreadsheets, and older collections of questions. Several authors evaluate their own product. The cost of a wrong answer to a user was not measured in any of them.

**Energy.** All figures come from the companies themselves, and we hold no repetition by others.

**Law.** We read a consolidated text of 27 July 2026 for the European Union and one secondary report for the United States. We do not hold the amending Regulation (EU) 2026/1744 as published, Regulation (EU) 2026/1755, the statutes of California, Illinois, and New York, or the laws of other countries.

**To remember.** The method of this lecture can be transferred to other deployments. The numbers have to be measured again.

## Further reading

- Reischl and Feurer, *Six Pitfalls in Measuring the Cost of Coding Agents* (2026): how caches, failures, and averages distort a comparison of costs (Reischl and Feurer 2026).
- Parashar et al., *Whose Turn Is It? Context-Guided Model Routing for Stateful Agents* (2026): routers for long sessions, compared with random choice and with single models (Parashar et al. 2026).
- Chen, Zaharia, and Zou, *FrugalGPT* (2023): the cascade for language models (Chen et al. 2023d).
- Ong et al., *RouteLLM* (2024): routers trained on preferences, and measures for them (Ong et al. 2024).
- Dekoninck et al., *A Unified Approach to Routing and Cascading for LLMs* (2024): when each design is optimal (Dekoninck et al. 2024b).
- Elsworth et al., *Measuring the environmental impact of delivering AI at Google scale* (2025): boundaries for energy, water, and carbon (Elsworth et al. 2025).
- Chun et al., *Inference Water and Energy Use* (OpenAI, 2026): median, mean, and 90th percentile for real traffic (Inference Water and Energy Use).
- FinOps Foundation, *AI FinOps Overview* (2026): how companies allocate and report the cost of AI (AI FinOps Overview: Managing AI Cost and Usage).

## References

- AI Act, consolidated text of 27 July 2026. Consolidated TEXT: 32024R1689 — EN. http://publications.europa.eu/resource/cellar/b1730fb2-8f1c-11f1-9262-01aa75ed71a1.0001.03/DOC_1
- AI Act, Regulation (EU) 2024/1689, Official Journal. L_202401689EN.000101.fmx.xml. http://publications.europa.eu/resource/cellar/dc8116a1-3fe6-11ef-865a-01aa75ed71a1.0006.03/DOC_1
- AI FinOps Overview: Managing AI Cost and Usage. AI FinOps Overview: Managing AI Cost and Usage. https://www.finops.org/wg/finops-for-ai-overview/
- Anthropic, vision (page). Vision. https://platform.claude.com/docs/en/build-with-claude/vision
- B200 vs GB200 NVL72: DeepSeek R1 Benchmark | InferenceX. B200 vs GB200 NVL72: DeepSeek R1 Benchmark | InferenceX. https://inferencex.semianalysis.com/compare/deepseek-r1-b200-vs-gb200
- Chen et al. 2023d. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. https://arxiv.org/abs/2305.05176
- DeepSeek 2025, inference system overview. deepseek-ai/open-infra-index: 202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md. https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
- Dekoninck et al. 2024b. A Unified Approach to Routing and Cascading for LLMs. https://arxiv.org/abs/2410.10347
- Elsworth et al. 2025. Measuring the environmental impact of delivering AI at Google Scale. https://arxiv.org/abs/2508.15734
- EU AI Act: General-Purpose AI Code of Practice. EU AI Act: General-Purpose AI Code of Practice. https://code-of-practice.ai/
- Guidelines on obligations for General-Purpose AI providers. Guidelines on obligations for General-Purpose AI providers. https://digital-strategy.ec.europa.eu/en/faqs/guidelines-obligations-general-purpose-ai-providers
- HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous. HyDRA: Hybrid Dynamic Routing Architecture for Heterogeneous LLM Pools. https://aclanthology.org/2026.emnlp-industry.82.pdf
- Inference Water and Energy Use. Inference Water and Energy Use. https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf
- Introducing FOCUS 1.5: AI Model Billing, Requester Attributi. Introducing FOCUS 1.5: AI Model Billing, Requester Attribution, and a Price Catalog Preview. https://www.finops.org/insights/introducing-focus-1-5/
- Liu et al. 2026l. Agentic Coding in the Wild: Characterizing GitHub Copilot Traces at Production Scale. https://arxiv.org/abs/2608.00101
- Llopis-Garcia 2026. Accounting for Purchased Artificial Intelligence Inference in Corporate Greenhouse Gas Inventories: A Token-Based Method. https://arxiv.org/abs/2606.10660
- Managing AI Token Costs from Direct Model Provider APIs. Managing AI Token Costs from Direct Model Provider APIs. https://www.finops.org/wg/token-economics-saas/
- Ong et al. 2024. RouteLLM: Learning to Route LLMs with Preference Data. https://arxiv.org/abs/2406.18665
- OpenAI, GPT-5.4 mini and nano. Introducing GPT-5.4 mini and nano. https://openai.com/index/introducing-gpt-5-4-mini-and-nano/
- Parashar et al. 2026. Whose turn is it? Context-guided model routing for stateful agents. https://arxiv.org/abs/2610.19292
- Pustozerova et al. 2026. Beyond Predictable Paths: Redefining AI Security Incident Reporting for Agents. https://arxiv.org/abs/2609.24515
- Reischl and Feurer 2026. Six Pitfalls in Measuring the Cost of Coding Agents: Evidence from a Cross-provider Study of Code Mode. https://arxiv.org/abs/2612.15434
- System Card: Claude Opus 5.6 and Sonnet 5.6. System Card: Claude Opus 5.6 and Sonnet 5.6. https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card
- The OLMOCR Project: Building Fully Open OCR using VLMs. The OLMOCR Project: Building Fully Open OCR using VLMs. https://aclanthology.org/2026.acl-demo.62.pdf
- The plunging price of thought. The plunging price of thought. https://epoch.ai/publications/the-plunging-price-of-thought
- Transparency in Frontier Artificial Intelligence Act (SB 53). Transparency in Frontier Artificial Intelligence Act (SB 53). https://www.cdt.ca.gov/wp-content/uploads/2026/11/CDT-TFAIA-Annual-Report-2027.pdf
