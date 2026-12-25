# Data mixtures and the token budget

Source: https://xserban.github.io/folia/frontier-systems/posts/f2-3-token-budget/ · Version 0.17 (2026-12-25) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Olmo Team 2025 (Olmo 3), Table 4], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*This lecture explains how a pretraining run allocates its training tokens to sources of data: how often each is repeated, in which proportions they are mixed, whether generated data are added, and in which order they are read, and what changes when runs grow longer. Reading time about 40 minutes at the default depth, without the folded boxes. Choose a depth at the top of the page: Intuition (a short summary before each section, and no equations), Mechanism (the default, with worked numbers), or Research (adds further methods of mixing and adversarial data). Closed boxes hold formulas, tables, and details, and the text can be understood without them. Terms with a dotted underline have a short definition on hover. A small number after a statement leads to a note that names the source and the place in it. This lecture builds on 1.1 and on Lectures 2.1 and 2.2. Lecture 2.4 continues it.*

## Introduction

**In short.** A pretraining run reads a fixed number of tokens, set by its compute and by the size of the model, and the preparation of Lectures 2.1 and 2.2 leaves a limited supply of unique tokens of each kind. This lecture is about the allocation between the two: how often each source is repeated, in which proportions the sources are mixed, whether generated data are added, and in which order the data are read. The best data are scarce, so the four decisions constrain each other, and they become harder as runs grow longer.

Lecture 1.1 derived the compute of a training run from two quantities, the number of parameters and the number of training tokens. Lectures 2.1 and 2.2 turned crawls, PDFs, and code repositories into a pool of filtered and deduplicated documents. The two numbers rarely match. A run that is trained far beyond the compute-optimal ratio, because a smaller model is cheaper to serve, needs many trillions of tokens, whereas the sources densest in content, such as mathematics, code, and scientific papers, are much smaller: in the open pool of Olmo 3 they hold tens to hundreds of billions of tokens each.

The allocation of the training tokens to the sources is therefore a decision in its own right, and it is taken before the large run starts, on the evidence of small experiments. It consists of four parts. The first is how often each source may be repeated, since a repeated token teaches less than a new one. The second is the share of the budget that each source receives, which determines its number of repeats. The third is whether a language model should rewrite existing documents to provide new tokens. The fourth is the order in time, because data read at the end of a run, while the learning rate falls, appear to influence the final model more than data read earlier.

The four decisions interact through one constraint, the supply of good data. A larger weight for mathematics raises its number of repeats, rewriting reduces repetition at a cost in compute, and a source reserved for the last stage is no longer available for the main run. Scale sharpens every one of these trade-offs: a run five times as long reads each scarce source five times as often unless the allocation changes.

**Running example.** Olmo 3, a family of open models of 7 and 32 billion parameters published by the Allen Institute for AI, is the example of Lectures 0.1 and 2.1 and of this one. Its report gives, for each source, the tokens in the pool and the tokens read, describes how the mixture was searched with small models, and lists the data of each later stage (Olmo Team 2025 (Olmo 3)). Its 7B model read 5.93T [Olmo Team 2025 (Olmo 3), Table 4] tokens in pretraining from a pool of 9.31 trillion. Two larger runs of 2026, MAI-Base-1 and Beam, publish the same quantities and show what changes at four to five times the length.

**Outline.** The background section defines weights and epochs and explains how a decision about data is evaluated before the large run. §1 sets out the arithmetic of the budget for each source. §2 asks what a repeated token is worth, §3 how the proportions of the sources are chosen, and §4 what generated data add and when they harm. §5 treats the order of the data and the stages of a run. §6 plans the budget of a run of 30 trillion tokens with all four decisions.

marks what to remember. opens one of our own calculations. A blue line in the margin marks the running example.

Treat the training tokens as a budget that is allocated to sources. Every decision about weights, repeats, generated data, and stages draws on the same limited supply of good data.

## Background: weights, epochs, and the evaluation of data

**In short.** A mixture assigns each source a share of the training tokens. Dividing these tokens by the unique tokens of the source gives its number of epochs, the number of times each of its tokens is read on average. Decisions about data are evaluated with small proxy models, and a small difference in their loss can correspond to a large difference in compute.

The lecture describes a run by a few quantities, and it compares decisions by a few measures. Both are fixed here. Readers who have designed a training mixture can go on to §1.

### Sources, weights, and epochs

A run reads $D$ training tokens. The pool is divided into *sources* or *domains*: web pages, PDFs, code, mathematics, or finer groups such as the topics of web pages. Source $i$ holds $U_i$ unique tokens after filtering and deduplication. A *mixture* assigns each source a *weight* $w_i$, its share of the training tokens, and the weights sum to one. Source $i$ therefore contributes $w_i D$ tokens, and each of its tokens is read on average

$$
u_i = \frac{w_i D}{U_i}
$$

times. Lecture 2.1 introduced this ratio for the web as the number of epochs. For a source in a mixture it is also called the upsampling factor. A value below one means that part of the source is never read, a value above one that it is repeated.

The ratio makes the interaction of the decisions explicit. A weight is a statement about proportions, whereas the number of epochs is a statement about repetition, and the same weight gives very different epochs for a large and a small source. A mixture that is described only by its weights therefore conceals how often its scarce sources are repeated.

Specify a mixture by its weights and by the epochs of each source, because equal weights can imply very different repetition.

### Evaluating a decision about data

No team can afford to train a full model for every candidate mixture. Decisions are made with proxy models, models of tens of millions to a few billion parameters that are trained briefly on each candidate, a procedure called a data ablation (see Lecture 2.1). The proxies are compared by their loss on held-out data, often stated in bits per byte, which makes models with different tokenisers comparable to a first approximation (see Lecture 2.4 §3), or by scores on benchmarks. Two conditions limit the method: the ranking of candidates must transfer to the large model, and the difference must exceed the variation between repeated runs (see Lecture 1.4 §7).

A difference in loss is hard to judge directly, because loss falls slowly with compute. Several studies of this lecture therefore convert it into compute. A *scaling law* fitted to clean runs gives the loss that a given compute reaches. For a run that ends at a higher loss, the law is inverted to find the compute with which a clean run would have reached the same loss. The ratio of the two computes is the *compute-equivalent gain*, and one minus it the *compute-equivalent loss*. A run with a compute-equivalent gain of 0.67 has wasted a third of its compute. §2 shows that a loss only 2.6% higher can mean exactly this.

Convert a difference in loss into compute before calling it small. Near the end of a scaling curve, a few per cent of loss correspond to a large share of the compute.

## 1. The token budget

**In short.** Compute and model size fix how many tokens a run reads, and models meant for cheap serving read far more than the compute-optimal twenty tokens per parameter. Olmo 3 7B read about 850. Its pool was larger than the run on average, yet the scarce sources were repeated: code three times and mathematics four and a half times, while the web was read on average only about half a time. Two runs of 2026, four to five times as long, show the same pattern with larger pools. The best data run out first, and the arithmetic has to be done for each source.

The number of training tokens is not chosen freely. It follows from the compute that a team can spend and from the size of the model it wants to serve, and only then is it compared with the data at hand. The budget is derived first, then divided among the sources of Olmo 3, and finally compared with two larger runs.

### The number of training tokens

A dense model with $N$ parameters that reads $D$ tokens needs about $6ND$ operations (see Lecture 1.1 §1). For a fixed compute, a larger model therefore reads fewer tokens. Hoffmann et al. determined the split that minimises the loss for a given compute, about twenty tokens per parameter: for a model of 1 billion parameters they estimated 1.20e+20 FLOPs and 20.0 billion tokens [Hoffmann et al. 2022, Table A3]. Lecture 3.0 derives this ratio.

Models that will answer many requests are trained far beyond it, because each generated token costs about $2N$ operations, and a smaller model trained longer is cheaper to serve. The total compute of training and serving is then lower, although training alone is less efficient. The consequence for the data is a much larger $D$ for the same $N$.

Olmo 3 7B read 5.93 trillion tokens, about 850 for each parameter, roughly forty times the compute-optimal ratio. Its report gives a throughput of 7.7K tokens per device-second [Olmo Team 2025 (Olmo 3), Table 34] on 512 H100 GPUs at the end of pretraining. Since the throughput was raised during the run, the run took at least about 214,000 GPU-hours.Size of the run of Olmo 3 7B \| Tokens per parameter: 5.93 trillion ÷ 7 billion = 847 \| Operations: 6 × 7 billion × 5.93 trillion = 2.5 × 10²³ \| Time: 5.93 trillion ÷ (7,700 tokens a second × 3,600 s) = 214,000 GPU-hours, or 17 days on 512 GPUs

Divide the planned tokens by the parameters. Far above twenty, the supply of good data rather than compute becomes the limit.

### Epochs of each source

The pool of Olmo 3 held 9.31 trillion tokens, more than the run read. On average each token was read 0.64 times, which suggests that supply was no constraint. The average, however, combines a very large source that is read in part with small sources that are read several times.

The report lists, for each source, the tokens in the pool and the tokens in the mixture (Olmo Team 2025 (Olmo 3)). For code, for example, it gives 137B tokens in the pool and 409B (6.89%) in the mix [Olmo Team 2025 (Olmo 3), Table 4], so each token of code was read about three times.Epochs of the code in Olmo 3 \| 409 billion ÷ 137 billion = 2.99 \| All sources together: 5,930 billion ÷ 9,310 billion = 0.64 The same division for every source gives the following table.

| Source                            |  Pool | Read in pretraining | Weight | Epochs |
|:----------------------------------|------:|--------------------:|-------:|-------:|
| Web pages                         | 8.14T |               4.51T |    76% |   0.55 |
| Scientific PDFs                   |  972B |                805B |    14% |   0.83 |
| Code (Stack-Edu)                  |  137B |                409B |   6.9% |    3.0 |
| Papers with LaTeX (arXiv)         |   21B |                 51B |   0.9% |    2.4 |
| Mathematical web pages (FineMath) |   34B |                152B |   2.6% |    4.5 |
| Wikipedia and Wikibooks           |  3.7B |                2.5B |  0.04% |   0.68 |

The largest source is read only in part, so that selection within it acts as a further filter (see Lecture 2.1 §6). The small sources that are dense in content are repeated. The team limited this explicitly: “we avoid repeating any domain more than approximately $4-7$ times” [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Constrained data mixing’]. A limit on the epochs turns the supply of a source into an upper limit on its weight, $w_i \le u_{\max} U_i / D$.

Figure 1 shows how these epochs change with the length of the run if the weights stay the same. The epochs of every source grow in proportion to $D$, so a source that sits comfortably below the limit in one run exceeds it in a run twice as long.

**Figure 1.** Epochs of each source of Olmo 3 when the weights are kept and the length of the run changes. At 5.93 trillion tokens, the run of Olmo 3, mathematics is read 4.5 times, code 3.0 times, and arXiv 2.4 times, while the web is read in part. *Try:* lengthen the run to 15 trillion tokens and see which sources pass four epochs and Olmo 3’s limit of about seven. *Simplified:* a real team lowers the weights of small sources as the run grows, so the figure shows what would happen without that adjustment.

Calculate the epochs of each source, not of the pool. The average hides the scarce sources, and these determine whether the mixture is feasible.

### Two larger runs

Olmo 3 is open, so its pool can be inspected. Two reports of 2026 publish the same ratios for runs four to five times as long, without releasing the data. MAI-Base-1 of Microsoft read 30 trillion tokens and Beam of Reflection 23.8 trillion (MAI-Thinking-1: Building a Hill-Climbing Machine) (Team et al. 2026c).

| Source                       |                                                                         MAI-Base-1, epochs |                      Beam, epochs |
|:-----------------------------|-------------------------------------------------------------------------------------------:|----------------------------------:|
| Web text (Beam: English web) | 0.55 [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.5.3 Final Mix Selection] | 1.51 [Team et al. 2026c, Table 3] |
| Code                         | 2.22 [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.5.3 Final Mix Selection] | 2.32 [Team et al. 2026c, Table 3] |
| Science and engineering      | 2.17 [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.5.3 Final Mix Selection] | 2.11 [Team et al. 2026c, Table 3] |
| Mathematics                  | 5.28 [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.5.3 Final Mix Selection] |             not listed separately |

Among the sources in the table, the pattern is that of Olmo 3: the web is read least, code and science about twice, and mathematics most. Sources outside the table can be read still less, such as the multilingual web of Beam, at 0.71 epochs [Team et al. 2026c, Table 3]. The pools are larger, however: MAI-Base-1 had about 7.4 trillion unique tokens of code and Beam 3.6 trillion, against 137 billion in Olmo 3. A run of 30 trillion tokens with Olmo 3’s pool would have read its code fifteen times (§6). MAI-Base-1’s search for a mixture caps the repetitions of any dataset at 8 [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.5.3 Final Mix Selection], close to Olmo 3’s upper value of seven.

Expect a longer run to need a larger pool of its scarce sources. Collecting or creating unique data, and not only raising the epochs, is how large runs keep repetition within limits.

Budgets of further runs of 2026

The totals in the reports of 2026 read for this lecture lie between about 16 and 50 trillion tokens. Nex N3 was trained on 15.8T tokens [Bao et al. 2026b, Section 4.1 Training Recipe, ‘Multi-stage schedule’], DeepSeek-V4-Pro on 33T [DeepSeek-AI et al. 2026a, Section 1 Introduction], and Microsoft’s MAI-Base-2 on 50T [Frontier Pre-training at Microsoft AI, t2]. A total need not consist of text alone: of the 48T tokens of MiMo-V2.6-Flash, 26T belong to a text stage and 22T to a stage that adds images, video, and audio [MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Impro, Section 3 Pre-Training]. Most of these reports give no epochs by source, so their budgets cannot be compared with their supply.

The same team extended Beam to Beam 2.0 with 30.7 trillion tokens, 29% more. Reflection added about 4T unique tokens to the 13.7T of Beam [Reflection 2026, Beam 2.0 post, Improving coding and multilingual data], and the ratio of all training tokens to all unique tokens stayed at about 1.73, while the team reports that the repetition weighted by source fell.Tokens and unique tokens of two runs by one team \| Beam: 23.804 ÷ 13.726 = 1.73 \| Beam 2.0: 30.7 ÷ (13.7 + 4) = 1.73 A longer run was thus matched by a proportionally larger pool.

Compare budgets only together with the pools behind them. The total alone does not show how often the scarce sources were read.

## 2. Repetition

**In short.** A repeated token teaches less than a new one, but not nothing. The second epoch is almost as valuable as new data, later epochs lose value, and they lose it fastest in short runs. A fixed corpus tolerates fewer epochs as the model grows, unless the unique data grow with it. With a higher weight decay, ten epochs of strictly filtered data can outperform one epoch of a ten times larger, weaker set. Repeating only part of the data is a different case: at a fixed share of repeated tokens, a moderate number of repeats of a moderate subset degrades the model most, and a loss only 2.6% higher can correspond to a third of the compute.

§1 showed that the scarce sources of a long run are read several times. Whether this is acceptable depends on what a repeated token is worth compared with a new one, and the answer differs between repeating the whole corpus and repeating a part of it. The two cases have been studied separately, and they behave differently.

### The value of a repeated token

The reference result is that of Muennighoff et al., who repeated whole corpora at a fixed compute: “training with up to 4 epochs of repeated data yields negligible changes to loss compared to having unique data” [Muennighoff et al. 2023, Abstract]. The statement concerns the loss in one family of experiments, and it became a widely used rule of four epochs.

Chai and Xiong measured the value of a repeated token directly (Chai and Xiong 2026). They trained models of 23M to 361M parameters at 5 to 300 tokens per parameter and 1 to 16 epochs [Chai and Xiong 2026, The Landscape of Repetition], and for each run they determined how many new tokens would have reached the same loss. The new tokens gained, divided by the repeated tokens read, give the value of a repeated token relative to a new one: one if repeats are as good as new data, zero if they are worthless. The value is an average over all repeated tokens of a run, so a run of four epochs has one value for its three repeated epochs together. The table gives the values at the smallest and at the largest budget per parameter.

| Tokens per parameter |  2 epochs |                                                                                                       4 epochs |    8 epochs |
|:---------------------|----------:|---------------------------------------------------------------------------------------------------------------:|------------:|
| 5 to 10              | about 0.9 | about 0.6 [Chai and Xiong 2026, Appendix C The D / N × R D/Ntimes R Grid, ‘Critical epoch count and frontier’] | 0.1 or less |
| 300                  | about 0.9 |                                                                                                                |  about 0.65 |

“Only the second epoch is nearly as good as fresh data at every” budget, at 0.87 to 1.02 of a fresh token [Chai and Xiong 2026, Value of a repeated token]. Beyond it, the value falls, and “from two to eight epochs it drops from about 0.9 to zero or below at $D/N=5$ , yet only from about 0.9 to 0.65 at 300” [Chai and Xiong 2026, Value of a repeated token]. Long runs thus tolerate repetition better than short ones, because their models have already learned most of what a new token would add. The authors summarise the curve by a *critical epoch count*, the number of epochs at which “repeated tokens are on average worth half a fresh one” [Chai and Xiong 2026, The critical epoch count]. It is about four to five up to 20 tokens per parameter, about ten at 300, and barely depends on model size [Chai and Xiong 2026, The critical epoch count].

The two studies agree on the loss and differ on the measure. At about twenty tokens per parameter, four epochs cost only an excess loss of about 0.01 bits per byte [Chai and Xiong 2026, How z z scales with size explains the opposing trends], which is consistent with the older rule. At four epochs, however, the repeated tokens are worth on average only 0.5 to 0.6 of a new token at budgets up to twenty tokens per parameter, so the rule of four epochs is a limit on the loss and not a statement that repeats are free.

Count a second epoch as nearly new data, and discount later ones steeply, more steeply in short runs. The rule of four epochs is a working limit, not a law.

### How many epochs a run tolerates

The critical epoch count barely depends on model size when the unique data grow with the model. On a fixed corpus, the picture changes. With 1 billion unique tokens, the loss was lowest at 15.3, 7.9, 5.8, 4.1, and 3.6 epochs for five sizes from 127M to 2B parameters [Chai and Xiong 2026, Fixed unique data: larger models reach the minimum sooner]. The two results are consistent, because in both the cost of repetition grows with “the number of extra epochs divided by the unique tokens per parameter” [Chai and Xiong 2026, Excess loss tracks extra epochs per unique token per parameter]. A larger model on the same corpus has fewer unique tokens for each parameter, so each repeat costs it more. The practical rule of the authors follows directly: “To transfer an epoch count to a larger model, scale the unique data with it” [Chai and Xiong 2026, Discussion, ‘Implications for pretraining on finite data’].

Scale the unique data of a source with the model before carrying an epoch count to a larger run. On a fixed corpus, a larger model tolerates fewer epochs.

The fitted formula, and two studies that disagree

The measured critical epoch counts follow

$$
n_{\mathrm{ep}}^{\mathrm{crit}} \approx 2.7\,(D/N)^{0.24},
$$

which gives about 10.6 at 300 tokens per parameter (Chai and Xiong 2026).

For Olmo 3 7B, with about 850 tokens per parameter, the fitted critical epoch count would be about 14.Fit of the critical epoch count \| At 300 tokens per parameter: 2.7 × 300^0.24 = 10.6 \| At 850: 2.7 × 850^0.24 = 13.6 This is an extrapolation far beyond the measured models and budgets, and the measured runs used no weight decay or dropout [Chai and Xiong 2026, Discussion, ‘Limitations and future work’], two common forms of *regularisation*, which limit how closely a model fits its training data. Olmo 3’s limit of four to seven epochs is well below this value, so the extrapolation gives no reason to doubt it, but it cannot confirm it either.

The direction of this trend is disputed. Qin et al. fitted a law for the value of repeated tokens to models of 14M to 600M parameters and extrapolated that the four-epoch rule holds only for models of about 3B near $1\times$ Chinchilla, with fewer epochs for larger models and larger budgets per parameter [Qin et al. 2026d, Section 1 Introduction]. Chai and Xiong, who read the values from measured curves, confirm the conflict and name two differences, the method and the weight decay, tuned per run up to 1.6 in one study and absent in the other [Chai and Xiong 2026, Appendix C The D / N × R D/Ntimes R Grid, ‘Inverting a joint fit’].

The rule was measured on text. In mixture-of-experts models trained on three modalities, repeating vision or audio data more than twice gave negligible benefit [Khandelwal et al. 2026, Abstract], and the authors add that this may partly come from the sparsity of the models and not from the modality [Khandelwal et al. 2026, Section 5 Modality Data Mixing: Transfer, Interference, and Repetition].

Use the fitted formula only within its range, and expect it to shift with the weight decay. Two studies extrapolating in opposite directions are a reason to test at your own size.

### Repeated good data or new weaker data

A team that filters strictly faces a concrete choice: repeat a small, strictly filtered set, or read a larger, looser one once. Fang et al. compared DCLM-Baseline, which “takes the top 10% of documents of RefinedWeb as scored by a FastText classifier” [Fang et al. 2025, Section 3 Repeating Filtered Datasets], with RefinedWeb itself, its ten times larger superset (see Lecture 2.1 §5). Their result: “given appropriate modifications to the training recipe, repeating existing aggressively filtered datasets for up to ten epochs can outperform training on the ten times larger superset for a single epoch” [Fang et al. 2025, Abstract], for models of 1 to 12.6 billion parameters.

The modification is a higher weight decay, the shrinking of all weights by a small fraction at each step, which keeps a model from fitting its repeated data too closely. The authors found that “the optimal weight decay value increases as we increase the number of repeats” [Fang et al. 2025, Section 3 Repeating Filtered Datasets]. Even so, ten epochs remain below one epoch of the strictly filtered data: the gain is against the weaker superset, not against new data of the same quality. The authors add that “when data is a much more constrained resource than compute, it is likely that diminishing returns from heavily repeating DCLM-baseline will perform worse than repeating RefinedWeb filtered data a couple of times” [Fang et al. 2025, Section 3 Repeating Filtered Datasets].

Olmo 3 combines the two options. Within each topic of the web, it ranks documents by a quality classifier and reads the better documents more often, up to “a maximum upsampling factor of 7 (empirically determined)” [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Quality-aware upsampling’], the quality-aware upsampling of Lecture 2.1 §6. In the example curve of its report, the bottom 40% of data [Olmo Team 2025 (Olmo 3), Figure 10] is discarded, and the best 5% is read seven times. In a simulated run with too little data, 1B models trained in this way reached a loss of 1.000, 0.740, and 0.719 [Olmo Team 2025 (Olmo 3), Table 38] bits per byte on questions, mathematics, and code, against 1.041, 0.858, and 0.939 [Olmo Team 2025 (Olmo 3), Table 38] when only the best 10% was kept and read 5.6 times. The best 50%, read only 1.1 times, gave nearly the same loss, 1.042, 0.863, and 0.943 [Olmo Team 2025 (Olmo 3), Table 38], so the weaker result of the strict cut is not explained by its repetition alone. The advantage appears to come from reading each quality tier at its own rate, although the report does not test this cause separately. The report states that “quality-aware upsampling consistently outperforms flat filtering across all repetition factors” [Olmo Team 2025 (Olmo 3), A.2 Base Model Additional Data Details: Pretraining, ‘Quality-aware upsampling’].

Repeat the best data more often and keep some of the rest, instead of cutting at one threshold. Raise the weight decay with the number of epochs.

How much the weight decay recovers at ten epochs

Fang et al.’s table shows how much the weight decay matters for models of 12.6 billion parameters (score on 22 tasks, higher is better).

| Epochs of DCLM-Baseline | Weight decay 1× |    2× |    3× |
|:------------------------|----------------:|------:|------:|
| 10                      |           0.489 | 0.523 | 0.513 |
| 5                       |           0.532 | 0.539 | 0.528 |
| 2                       |           0.541 | 0.546 | 0.545 |
| 1                       |           0.550 | 0.547 | 0.546 |

All models in the table have 12.6B parameters and are trained on 252B tokens; the default weight decay is 0.0316 [Fang et al. 2025, Table 1]. Ten epochs at the default weight decay lose 0.061 against one epoch of the same data, and twice the weight decay recovers more than half of the gap.Effect of a higher weight decay at ten epochs \| Loss of score against one epoch: 0.550 − 0.489 = 0.061 \| Recovered with twice the weight decay: 0.523 − 0.489 = 0.034, or 56%

Raise the weight decay when a strictly filtered set is read many times, by about the square root of the number of repeats as Fang et al. suggest. In their test at 12.6 billion parameters, doubling it recovered about half of the loss of score at ten epochs.

### Uneven repetition

In real mixtures, repetition is rarely even. Upsampled sources, duplicates that deduplication missed (see Lecture 2.2), and small sources with a large weight are read many times, whereas most of the corpus is read once. Chudnovsky et al. isolated this case (Chudnovsky et al. 2026). They held the share of repeated tokens fixed at $f=0.1$ [Chudnovsky et al. 2026, Section 3 Methods] and varied only how it was spent: “we can repeat either $1\%$ of the pretraining corpus $10$ times, or we can repeat $0.01\%$ of the pretraining corpus $1000$ times” [Chudnovsky et al. 2026, Section 1 Introduction]. The models had 34M to 344M parameters.

The damage is largest between the extremes: “Configurations with many repeats of a tiny pool, or few repeats of a large pool, generally produce smaller loss increases than configurations in between” [Chudnovsky et al. 2026, Section 4.1 Eval loss is non-monotonic in the repeat count]. A few repeats of a large subset behave almost like new data, and a tiny subset repeated very often is memorised and then has little further effect. At the most damaging number of repeats, the loss on held-out data was “1.0 to 4.2% above the corresponding no-repetition baseline, with median 3.1%” [Chudnovsky et al. 2026, Section 4.1 Eval loss is non-monotonic in the repeat count].

These losses seem small until they are converted into compute. The authors fitted the loss of clean runs as a function of compute, $L(C)=2.365+6.647\times 10^{5}C^{-0.317}$ [Chudnovsky et al. 2026, Section 4.3 Repetition can cause an 𝒪 ⁡ ( 1 ) mathcalO(1) Compute-Equivalent Loss]. For the largest model at its worst setting, the run with repeats ended at the loss that a clean run reaches with 67% of the compute: “when repeated documents consume 10% of the FLOPs budget in a controlled exact-document repetition setting, the compute-equivalent loss can be large: on FineWeb-Edu-Dedup, the most damaging repeat count for a Qwen3-style 344M-parameter model at $\mathrm{OT}=1$ matches the loss of a no-repetition run using 67% of the FLOPs” [Chudnovsky et al. 2026, Abstract], where $\mathrm{OT}=1$ denotes a budget of twenty tokens per parameter.

Figure 2 shows this reading of a loss as compute. The conversion is steep for two reasons, which the following steps show. The fitted loss of the clean run is 2.929. A clean run with 67% of the compute reaches 3.005, only 2.6% higher. Most of the loss, however, is the constant 2.365 that no amount of compute removes, so the part that compute can reduce rises by 13.5%, from 0.564 to 0.640. Because loss falls with compute only as the power 0.317, this rise corresponds to a ratio of compute of 0.67.From loss to compute \| Compute of the run: 6 × 344 million parameters × 20 × 344 million tokens = 1.42 × 10¹⁹ operations \| Fitted loss without repeats: 2.929. With 67% of the compute: 3.005, or 2.6% more \| Distance to the floor of 2.365: 0.564 and 0.640, a ratio of 1.135 \| 1.135^(−1 ÷ 0.317) = 0.67 The compute-equivalent loss was $0.19,0.19,0.21,0.21,0.26,0.33$ [Chudnovsky et al. 2026, Section 4.3 Repetition can cause an 𝒪 ⁡ ( 1 ) mathcalO(1) Compute-Equivalent Loss] for six sizes from 34M to 344M: within this range, larger models lost more.

**Figure 2.** The cost of repetition read as compute. The curve is the fitted loss of clean runs of Chudnovsky et al. A run with repeats ends above the curve at its own compute, and the dashed line reads back the compute with which a clean run reaches the same loss. For 344M parameters and a loss 2.6% above that of the clean run, this is 67% of the compute. *Try:* set the excess loss to 1%, and then choose the 34M model. *Simplified:* the curve is fitted to six small runs on one corpus, and the excess loss is set by hand.

Olmo 3 repeats in this way. Its code is 6.9% of the run and its mathematics 2.6%, read about three and four and a half times, inside a web corpus whose documents are themselves read between zero and seven times. This is uneven repetition in the sense of the study, but at 7 billion parameters and with sources of tens of billions of tokens, far outside the measured range. None of the studies read for this lecture covers this case.

Record the number of repeats of each document and not only the share of repeated tokens, because the same share can be harmless or costly depending on how it is spread.

Why the middle is worst, and how far the result extends

The authors explain the peak with a linear regression trained on unique examples and a block of duplicated ones. A block repeated $r$ times weighs $r$ times as much in the fit, and its noise is shared by all copies, so the model fits that noise as if it were signal: “the extra factor of $r$ is what makes duplication qualitatively different from adding more independent samples” [Chudnovsky et al. 2026, Section 4.4 A statistical model of repetition damage, ‘Block-diagonal noise covariance’]. A few copies barely change the fit, and a tiny block is learned and isolated, so “the harmful middle regime appears when the repeated pool is both influential and too large to be harmlessly absorbed” [Chudnovsky et al. 2026, Section 4.4 A statistical model of repetition damage, ‘What the formulas suggest’]. The authors call this “an explanatory toy model, not a quantitative model of transformer pretraining” [Chudnovsky et al. 2026, Appendix H Limitations].

The evidence is small. “the largest model has 344M parameters, and all runs use one Qwen3-style architecture family, one tokenizer, one corpus, and a fixed repeated-token fraction $f=0.1$” [Chudnovsky et al. 2026, Appendix H Limitations], with one run for each setting. The authors “treat the absolute $\mathrm{CEG}$ and $\mathrm{CEL}$ values as point estimates and the qualitative non-monotonicity as the robust finding” [Chudnovsky et al. 2026, Section 4.3 Repetition can cause an 𝒪 ⁡ ( 1 ) mathcalO(1) Compute-Equivalent Loss, ‘Sensi…]. Fang et al. reached 12.6B parameters but caution that “our experiments are smaller scale than frontier level models, so our trends must continue to hold as we scale” [Fang et al. 2025, Section 5 How to Use Better Datasets, ‘Limitations’]. Repetition also affects what a model retains: “LLMs trained with duplicated training data exhibit faster forgetting” [Chang et al. 2024b, Abstract] of facts seen in pretraining.

Rely on the shape of the result, a peak at moderate repetition, and not on its exact values, which come from single runs of small models.

## 3. Mixing domains

**In short.** The weights of a mixture decide which abilities a model acquires, and a weight raised for one ability is taken from another. Good weights are found by experiment: many small proxy models are trained on random mixtures, a simple law is fitted to their scores, and the mixture that the law predicts to be best is used, within the limits that the supply of each source imposes. The method fails when the small models rank mixtures differently from the large one, and a common cause is that the small models never repeat their data. Reducing the data of each proxy in proportion to its budget removes this cause.

§1 treated the weights as given and derived the epochs from them. The weights themselves are a decision with large consequences: they determine which abilities the model acquires, and they are chosen by experiments on small models whose results do not always transfer.

### What a mixture changes

A *domain* can be a source such as code or PDFs, a topic of web pages, or a quality tier (see Lecture 2.1 §6). Raising the weight of one domain lowers the weights of the others, so a mixture is always a trade-off between abilities.

Olmo 3 measured this trade-off directly in its later stage of 100 billion tokens (§5). Besides its final mixture, it trained one variant that left out mathematics, code, and reasoning data, and one that left out question answering and instructions (Olmo Team 2025 (Olmo 3)). The scores on the report’s main evaluation suite were the following.

| Mixture                            | Multiple choice, STEM | Free answers | Mathematics | Code |
|:-----------------------------------|----------------------:|-------------:|------------:|-----:|
| Without mathematics and code       |                  66.3 |         72.5 |        27.5 | 11.9 |
| Without questions and instructions |                  62.5 |         65.9 |        60.8 | 35.6 |
| Final mixture                      |                  66.4 |         73.1 |        57.3 | 31.2 |

*Source: Table 7 of the report [Olmo Team 2025 (Olmo 3), Table 7].*

Omitting mathematics and code halved the score in mathematics and cut that in code by more than half, while the other scores barely changed. Omitting questions and instructions raised mathematics and code slightly but cost about four points in multiple choice and seven in free answers. The final mixture lies between the two.

Expect each weight to buy one ability at the cost of another, and measure the abilities separately, because an average score hides the exchange.

Mixing topics and formats within the web

Mixing also matters within the web. Wettig et al. sorted web pages by topic and by format into 24 categories per taxonomy [Wettig et al. 2025, Section 2.1 Human-in-the-loop design of domain taxonomies]. Training 1B models on 29 billion tokens, the best mixture of topics gave “2.1% absolute gain over the random sampling baseline” [Wettig et al. 2025, Section 4.4 Results, ‘Domain mixing is broadly effective’] on nine tasks, and mixing topics and formats together a “3.0% absolute gain overall, which narrowly beats the FineWeb-Edu quality classifier” [Wettig et al. 2025, Section 4.4 Results, ‘Topic and format mixtures can be combined’]. A mixture over topics and formats together thus achieved about as much as a quality classifier, for models of 1 billion parameters.

Sort web pages by topic and format before mixing them, since the two together can achieve as much as a quality classifier.

### Searching with small models

The space of mixtures is too large to try candidates by hand. The procedure in common use, described by the authors of Olmix, the method behind Olmo 3, has three steps: train a *swarm* of small models on random mixtures, “2. fit a regression model on this swarm to predict performance from mixture weights, and 3. select a final mix that optimizes predicted performance” [Olmix: A Framework for Data Mixing Throughout LM Development, 1. Introduction]. The regression is usually a *log-linear* law: the loss on each task is modelled as a constant plus the exponential of a weighted sum of the domain weights.

Olmo 3 trained “30M-parameter models following the Olmo 3 architecture for 3B tokens (5x Chinchilla), sampling each mix from a Dirichlet distribution centered on the natural (no-mixing) distribution” [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Constrained data mixing’], that is, random mixtures scattered around the natural shares of the pool. The swarm had a “size 5x that of the number of domains” [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Constrained data mixing’], and the team fitted “a separate generalized linear model for each task” [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Constrained data mixing’]. For the 24 topics of the web this means 120 small models, together about 0.03% of the compute of the 7B pretraining run.Compute of a swarm \| One small model: 6 × 30 million × 3 billion = 5.4 × 10¹⁷ operations \| 5 × 24 topics = 120 models: 6.5 × 10¹⁹ \| Against the pretraining of Olmo 3 7B: 6.5 × 10¹⁹ ÷ 2.5 × 10²³ = 0.03%

The search was constrained by supply. With at most four epochs, code could have taken at most 9.2% of the run, and with seven epochs 16.2%.Largest share of code in Olmo 3 \| At four epochs: 4 × 137 ÷ 5,930 = 9.2% \| At seven epochs: 7 × 137 ÷ 5,930 = 16.2% Within this range, the fitted law decided. For the web, “the optimized mixture dramatically upweights STEM domains” [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Constrained data mixing’], the pages on science, mathematics, technology, and software.

Figure 3 shows the procedure on an invented example with two domains, web pages and code. The noise of the small models moves the chosen share of code by a few points, which costs little loss because the optimum is flat. A limit of four epochs on Olmo 3’s code moves it much further. In this example the supply, not the regression, determines the weight.

**Figure 3.** A mixture search in miniature. Each dot is a small model trained with one share of code, and its loss contains noise. The solid curve is the law fitted to the dots, the dotted curve the true law of this invented example. With 12 models and a noise of 0.01, the fit chooses 29.0% code against a true optimum of 26.8%, at a cost of 0.0006 in loss. *Try:* raise the noise, or reduce the swarm to six models, and then set a limit of four epochs, which allows only 9.2% code. *Simplified:* the two laws are invented. Only their form and the supply of code come from the papers.

Fit a law to many small runs, but impose the supply of each source as a limit on its weight. For small sources, the limit often decides more than the fit.

The optimisation as a formula, and the size of the swarm

Olmix fits, for each task $i$, $\hat f_i(p)=c_i+\exp(A_i^\top p)$ [Olmix: A Framework for Data Mixing Throughout LM Development, Algorithm 1 OLMIXBASE], where $p$ is the vector of weights, and reports that “log-linear models (Ye et al., 2025) achieve the best regression fit overall across swarm sizes” [Olmix: A Framework for Data Mixing Throughout LM Development, 3.2.4. RQ3: REGRESSION MODEL FAMILY]. The mixture minimises a weighted sum of the predicted losses under the limit of supply,

$$
\bm{w}^\star = \arg\min_{\bm{w}} \sum_i \pi_i\, \hat{f}_i(\bm{w}) \quad \text{with} \quad \sum_j w_j = 1,\quad 0 \le w_j \le \frac{u_{\max} U_j}{D},
$$

where $\pi_i$ weights the tasks and the upper bound is Olmix’s constraint $p_j \le kN_j/R$ [Olmix: A Framework for Data Mixing Throughout LM Development, 3.2.5. RQ4: DATA-CONSTRAINED SETTINGS], with $k$ the largest number of repeats, $N_j$ the tokens of the domain, and $R$ those of the run. For the size of the swarm, Olmix recommends “we recommend using at least K≥3(m+1) proxy runs with log-linear regression” [Olmix: A Framework for Data Mixing Throughout LM Development, 3.2.3. RQ2: SWARM SIZE], for $m$ domains, three runs for each parameter of the law of one task. Olmo 3’s rule of five per domain is more generous.

Plan at least three small runs for each domain, and check that the limits of supply leave a feasible mixture before fitting.

Updating a mixture when the data change

The data of Olmo 3 changed while the mixture was being searched: filters were refined and the PDFs arrived late. Instead of starting again, the team used *conditional mixing*: “treat the existing optimized mix as a single virtual domain with frozen mixing ratios, then re-run the base procedure over this virtual domain plus any new or modified domains” [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Constrained data mixing’]. It ran “three rounds of our conditional mixing procedure” [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining, ‘Constrained data mixing’]: the topics of the web, then the programming languages of code, then the topics of the PDFs. In a test with five updates, reusing the frozen mixture “achieves 95% of full recomputation’s performance improvement (+11.6% versus +12.2%) while using 74% fewer total proxy runs (216 versus 832” [Olmix: A Framework for Data Mixing Throughout LM Development, 4.5.2. RESULTS] runs).

When a source changes, freeze the rest of the mixture and search only over what changed, at a quarter of the cost.

### When small models mislead

The search assumes that small models rank mixtures as the large one would. Olmix measured this assumption with targets of 1B parameters. Proxies of 1M parameters reached a rank correlation of only 73 (out of 100) with the targets: “while RegMix (Liu et al., 2025a) recommends using a 1M proxy configuration, our results show 1M models achieve only ρ=73” [Olmix: A Framework for Data Mixing Throughout LM Development, 3.2.2. RQ1: PROXYMODEL SIZE]. The authors chose “30M proxy models trained for 3B tokens (5x Chinchilla), which achieve a Spearman correlation of 89.6 with 1B target models” [Olmix: A Framework for Data Mixing Throughout LM Development, 3.2.2. RQ1: PROXYMODEL SIZE], and they warn that “practitioners training larger target models may need larger proxies and should reestimate the smallest reliable proxy size in their own setting” [Olmix: A Framework for Data Mixing Throughout LM Development, Impact Statement].

At a larger scale, the ranking can reverse. In a model generation before MAI-Base-1, Microsoft trained two models of 23 billion active parameters on two mixtures, one with more science and one with more code. At small scale, the mixture with more science had been better on a science evaluation. In the large runs, the curves crossed midway through training and the code-heavy mixture won [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.5.2 Forecasting-Based Approaches]. The authors point to two sources with many near-duplicates, which had 11.8% of the weight in one mixture and 0.3% in the other [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.5.2 Forecasting-Based Approaches], and suppose that these helped the small model but were too uniform for the large one. The evidence is one pair of runs, but it shows that a ranking can reverse.

One cause of such reversals is systematic. A small model reads few tokens and therefore almost never repeats its data, whereas the large run repeats its scarce sources several times. The small models can thus favour the sources that become harmful when repeated. Several teams therefore reduce the data of each small model in proportion to its budget, a procedure also called simulated epoching. If the large run reads $D$ tokens and a small one $D'$, the small one receives only the fraction $D'/D$ of each source, so that its epochs equal those of the large run. Beam’s ladder of models was built in this way, which kept the number of passes through each source about equal to that of the final run [Team et al. 2026c, Section 2.1 Recipe, ‘Data-Limited Subsampling’]. Microsoft calls it source scaling: a dataset repeated 8 times in the 50T-token run is looped 8 times over 1/10 of its data in a 5T-token run [Frontier Pre-training at Microsoft AI, ¶16]. Without it, the authors warn, small experiments can favour architectures and hyperparameters with too little regularisation, which overfit at larger scales [Frontier Pre-training at Microsoft AI, ¶17]. For mixtures, one direct test exists with two sources, web text and code: proxies that read their data once chose 100% code, and proxies with reduced data 53%, “closing 75% of the gap to the lowest tested target loss” [Xu et al. 2026 (MARINER), Figure 1].

Reduce each source in proportion to the budget of the small model, so that it repeats its data as the large run will, and compare candidate mixtures at several sizes before trusting a ranking.

A law in which repetition can do harm

A log-linear law can only express that more of a domain helps less and less. It cannot express that too many epochs harm, so the limit on epochs has to be imposed from outside. Xu et al. point out that such laws “describe the regime without repetition, where loss falls monotonically” [Xu et al. 2026 (MARINER), Section 4.1 Monotone regressions cannot represent a loss that falls and then rises] as a domain is upweighted. Their method, MARINER, models each domain’s contribution as “a benefit that levels off and a harm that grows with repetition” [Xu et al. 2026 (MARINER), Abstract], both as functions of its epochs, and fits it to small models whose data were reduced as above. On 39 domains of Olmo 3’s data and up to $10^{21}$ operations, proportional mixing needs 3.2 times MARINER’s “compute on Uncheatable Eval and 5.9 times on OlmoBaseEval Easy” [Xu et al. 2026 (MARINER), Section 5.1 MARINER’s mixtures have the lowest loss at every compute scale], and Olmix 1.6 and 1.3 times. These factors come from fitted laws and leave out “the compute used to train the proxy swarm” [Xu et al. 2026 (MARINER), Section 5.1 MARINER’s mixtures have the lowest loss at every compute scale]. The best number of epochs differed by domain and task, “from 1.4–2.9 for FLAN on SciQ to 9.6–12.1 for FineMath on GSM8K” [Xu et al. 2026 (MARINER), Section 6.2 Optimal epoch counts differ across bucket-task pairs], so one limit for all domains cannot suit all of them.

Prefer a law that lets repetition do harm, or set a separate limit for each domain, because the tolerable epochs differ several-fold between sources.

### Image data in the mixture

For a model that is pretrained on images as well as text, image data are one more domain with a weight. MAI-Base-2 drew 18%, from 4.5T unique tokens [Frontier Pre-training at Microsoft AI, ¶57] of its 50 trillion tokens from such data, so these were read about twice. Two questions are new. The first is what a token is: an image becomes many visual tokens that fill the context and cost compute, although the model is usually not trained to predict them. The report on Youtu-VL 2.0 therefore separates four quantities: examples, packed samples, tokens that carry loss, and tokens by modality [Zhang et al. 2026 (Youtu-VL 2.0), Section 4.1 Data composition and accounting]. The second is whether image data degrade the model’s performance on text. Mistral reports for Mistral Large 4 no loss in text perplexity at an equal number of text tokens, and a modest one at an equal total [Mistral Large 4, Section 2.2 Data]: the cost lies mainly in the text that the images displaced from the budget. Lecture 3.5 treats the design of such models.

State the denominator of every share of image data, and whether the images were added to the budget of text or taken from it.

Shares of image data and their effect on text

The shares in reports of 2026 are hard to compare. DeepSeek-V4.1-Flash used one token for seven of text alone [DeepSeek-AI et al. 2026b, Section 4.1 Data Construction, ‘Data Integration and Deduplication’], MiMo-V2.6-Flash none in its first 26 trillion tokens and then 22T of mixed data [MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Impro, Section 3 Pre-Training], and MiMo-V2.6-Pro 3T of mixed data [MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Impro, Section 3 Pre-Training] after 27 trillion. Brown et al. measured the effect on text for a model of 1.7 billion parameters at a fixed compute (Brown et al. 2026):

| Text to image–text data |                           Questions about images | Text benchmarks |
|:------------------------|-------------------------------------------------:|----------------:|
| 90:10                   | 41.2% [Brown et al. 2026, Table 10 (Appendix 1)] |           49.3% |
| 70:30                   | 43.4% [Brown et al. 2026, Table 10 (Appendix 1)] |           48.0% |
| 50:50                   | 43.0% [Brown et al. 2026, Table 10 (Appendix 1)] |           47.7% |

A run on text alone scored 50.1% on text [Brown et al. 2026, Table 10 (Appendix 1)]. More image data than 30% gained nothing on questions about images and cost a little on text. Liew et al. found that for documents that contain images, a token of plain text counts 1.34, so the two are nearly interchangeable, and for the loss on captions it counts 0.013 [Liew et al. 2026, Section 4.1 Base Decomposition and Exchange Rates, ‘Formulation’], fitted mainly on a model of 300M parameters [Liew et al. 2026, Section 3 Preliminaries, ‘Experimental Setup’].

Treat documents with embedded images and captioned images as separate domains, since text substitutes for the first and hardly for the second.

#### Further methods of mixing (research level)

*Weights learned during a proxy run.* DoReMi trains a small model that raises the weight of domains on which it lags a reference model: “DoReMi first optimizes the domain weights with a small proxy model, then uses the optimized domain weights (the time-averaged domain weights over the optimization trajectory) to train a larger model” [Albalak et al. 2024, Section 3.8 Data Mixing, ‘Principled approaches’]. DoGE “optimizes the gradient alignment between each domain and all other domains” [Albalak et al. 2024, Section 3.8 Data Mixing, ‘Principled approaches’]. Neither paper was read, and the descriptions are those of the survey.

*A law derived from the data.* Dai et al. assume that domains share their common skills, so that they “largely overlap in the head of the distribution—the region of high-probability, fundamental skills” [Dai and Zheng 2026, Section 4.1 The “Shared Head, Disjoint Tail” Structure], and differ in rare ones. A finite model must then share its capacity, and the optimum shifts toward domains that are “harder to learn” [Dai and Zheng 2026, Section 4.3 Extended Linear Regression Model, ‘Optimal Mixture and Symmetry Breaking’]. On 64 runs of 1B parameters with 17 domains, their laws fit the losses with “average MRE as low as $1.53\%$ and $2.06\%$” [Dai and Zheng 2026, Section 5.2 Fitting Accuracy, ‘Results’] (mean relative error), against 6.99% for the exponential law.

*Rankings from very small models.* Patel et al. use “a controlled testbed of twenty-five pretraining corpora at fourteen proxy scales” [Patel et al. 2026, Section 2 Related Work, ‘Small-scale proxies for pretraining decisions’] and show that statistics of a small model on expert-written solutions rank corpora as a 1B target would with an accuracy above $0.85$ [Patel et al. 2026, Section 5.2 Results and Discussion, ‘New state-of-the-art on DataDecide’] at about $10^{-5}$ of its compute, while scores on benchmarks need proxies exceeding $10^{-1}$ of the target [Patel et al. 2026, Section 5.2 Results and Discussion, ‘New state-of-the-art on DataDecide’]. Whether this holds for frontier targets is not shown.

## 4. Synthetic data

**In short.** A language model can rewrite real documents into new forms, such as questions with answers, tables, or encyclopaedic prose. Rewriting adds new tokens with known content, which can replace some of the repeats of §2, and a generator of about a billion parameters is enough. The best share of rewrites grows with the compute and with the scarcity of real data, and the cost of generation is small when the generator is small. Generated text that is not chosen but arrives with the crawl behaves differently, and training on model output in a loop, without real data, degrades models. Adding generated data to the real data, instead of replacing them, keeps the damage bounded.

§2 showed that repeated tokens lose value. A third option besides repeating and accepting weaker data is to create new tokens from the good ones. Rewriting adds tokens at a known cost, whereas generated text of unknown origin and models trained on the output of earlier models carry risks of their own.

### Rewriting documents

Two kinds of synthetic pretraining data differ in where the content comes from. Early work generated text from scratch, whereas most current pipelines *rephrase* real documents. WRAP “uses an off-the-shelf instruction-tuned model prompted to paraphrase documents on the web in specific styles” [Maini et al. 2024, Abstract], such as encyclopaedic prose or questions with answers, and trains on real and rewritten documents in a 1:1 ratio [Maini et al. 2024, Section 3.1 Rephrasing the Web, ‘Combining Real and Synthetic Data’]. On a noisy web corpus, it “speeds up pre-training by $\sim 3\times$ . At the same pre-training compute budget, it improves perplexity by more than 10% on average across different subsets of the Pile” [Maini et al. 2024, Abstract], for models up to 1.3 billion parameters.

The authors state clearly what rewriting does not do: “synthetic data can not impart ‘new knowledge’. It can only help pre-train faster” [Maini et al. 2024, Section 5.2 Results, ‘Specialized Knowledge Tasks’]. A rewrite presents the content of its source in another form, and this is valuable because a model learns more from varied forms of a fact than from the same form repeated. The real documents remain necessary: “dropping real C4 text from the pre-training data, and training on synthetic documents alone drops performance significantly” [Maini et al. 2024, Section 6.1 Data Combination Analysis, ‘RQ1: How important is it to have real C4 data?’] on some domains.

Rewriting therefore competes with repetition. Nemotron-CC, a web corpus of “4.4T globally deduplicated original tokens and 1.9T synthetically generated tokens” [Su et al. 2024, Section 1 Introduction], tested whether rewrites can “help offset the decreasing value of duplicated data” [Su et al. 2024, Section 3.3 Ablation Study, ‘Evaluating Synthetic Data’]. For models of 8 billion parameters trained on 1 trillion tokens, “swapping 4 out of 8 epochs of high-quality data with a mix of synthetic datasets improves accuracy on most benchmarks” [Su et al. 2024, Section 3.3 Ablation Study, ‘Evaluating Synthetic Data’]: the average over the paper’s tasks goes from 55.8 to 56.7 [Su et al. 2024, Table 10].

Use rewrites to replace later epochs of scarce, good data, because they add new forms of known content. Keep the originals in the mixture.

### Cost and share of rewrites

A rewrite is not free. A generator with $N_{\mathrm{r}}$ parameters reads a source document and writes a rewrite of about the same length, at about $2N_{\mathrm{r}}$ operations per token in each direction. If a share $f_{\mathrm{rw}}$ of the $D$ training tokens are rewrites, the total compute is, as Roberts et al. count it (Roberts et al. 2026),

$$
C_{\mathrm{total}} = 6ND + 4N_{\mathrm{r}} f_{\mathrm{rw}} D .
$$

The second term is small when the generator is small compared with the model. A generator of 1.7 billion parameters that writes a third of the data for a model of 22 billion adds only 1.7% to the compute, whereas a generator of 1 billion that writes 60% of the data for a model of 1.2 billion adds a third.Compute of the rewrites against that of the training \| 4 × 1.7 billion × 0.32 ÷ (6 × 21.9 billion) = 1.7% \| 4 × 1 billion × 0.60 ÷ (6 × 1.2 billion) = 33% Small generators suffice: in a study by Niklaus et al., “Increasing the size of the generator model beyond 1B parameters provides no additional benefit” [Niklaus et al. 2026, Abstract].

With this cost included, Roberts et al. fitted the best share of rewrites. When real data are plentiful, it rises with compute, “from under 10% at $3\times 10^{18}$ FLOPs to 32% at $10^{22}$” [Roberts et al. 2026, Abstract], and a test with four models of 22 billion parameters confirmed that 0.32 gave the lowest loss [Roberts et al. 2026, Section 3.2 Compute-Limited Experiments, ‘The estimated optimal rewrite fraction extrapol…]. When real data are scarce, rewrites replace repeats, and the best share for a model of 3 billion parameters rose from 0.13 at a budget of 3 epochs to 0.71 at 24 [Roberts et al. 2026, Section 3.3 Data-Limited Experiments, ‘The best observed rewrite fraction increases in ep…]. The results have limits: Every fraction reported is for one seed corpus, FineWeb-Edu [Roberts et al. 2026, Section 5 Conclusion and Limitations, ‘Limitations’], and on a second corpus rewrites still helped but by less, which suggests “that a strong natural seed set benefits less from rewriting” [Roberts et al. 2026, Section 5 Conclusion and Limitations, ‘Limitations’].

Estimate the cost of rewrites as $4N_{\mathrm{r}}$ operations per token, and expect their best share to grow with the length of the run and the scarcity of real data. Test the share on your own data.

Design choices, and a disputed extrapolation

Niklaus et al. trained models of 1.2 billion parameters on about 21 billion tokens and varied one choice at a time (Niklaus et al. 2026). Rewrites into structured forms helped most, the prompts for “math (+1.54), table (+1.06), faq (+0.68), and tutorial (+0.53)” [Niklaus et al. 2026, Section 4.1 Rephrasing Strategy, ‘Pedagogical Structured Prompts’] beating a curated baseline by the margins shown. Mixing remained essential: “Across all evaluated prompts, the integration of synthetic samples with original web text consistently surpasses configurations restricted to synthetic” data alone [Niklaus et al. 2026, Section 4.3 Mix-in and Source Data, ‘Necessity of Mixing’], with the best results between 60% and 80% synthetic mix [Niklaus et al. 2026, Section 7 Conclusions, ‘Discussion and Limitations’].

Qin et al. extrapolated from models of at most 600M parameters that paraphrasing is ineffective for $N\geq 7$B [Qin et al. 2026d, Section 1 Introduction]. Roberts et al. answer with their direct test, in which the 22B model with rewrites reached 0.983 bits per byte against 1.061 for natural data alone [Roberts et al. 2026, Section 4 Related Work, ‘Scaling laws for synthetic pretraining data’]. That test, however, read only about 3.5 tokens per parameter. Qin et al. expect paraphrasing to help at budgets below the compute-optimal one [Qin et al. 2026d, Section 1 Introduction] and to fail for models of 7 billion parameters or more, so the test falls under both of their statements and decides between neither. The accuracy on questions was 0.622 with rewrites and 0.619 without [Roberts et al. 2026, Table 11].

Read a gain of rewrites together with the tokens per parameter of the test, because short runs favour them.

Opposite policies in reports of 2026

The reports of 2026 do not agree. Microsoft’s MAI-Base-1 uses no generated pretraining data: “We choose not to use language-model-generated synthetic data for pre-training” [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.4 Pre-training Data]. GLM-5’s filters for mathematics and science strictly avoid synthetic, AI-generated, or template-based data [GLM-5 Team 2026, Section 2.2 Pre-training Data, ‘Math & Science’], and DeepSeek-V4.1 removes generated content with little new information, which it regards as implicit duplication that may become detrimental over long training horizons [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress, 4.1. Data Construction]. On the other side, for Trinity Large over 8T tokens of web, code, and science text were generated [Singh et al. 2026, Section 3.1 Data], K2-Horizon’s corpora contain about 10T synthetic tokens [Team et al. 2026g, Section 1 Introduction], most of them not verified [Team et al. 2026g, Section 4 Pre-Training Data, ‘No verification in synthetic pre-training data’], and Solar Open 2 uses a real-to-synthetic ratio of 4:6 [Park et al. 2026b, Section 3.2 Pre-training Data Curation]. Kimi K3 rewrites knowledge and mathematics with a check of fidelity against the source documents [Team et al. 2026b, Section 3.1 Pre-Training Data, ‘Text data’]. None of these reports compares the two policies in one setting. Part of the conflict is one of definition, since a faithful rewrite of a chosen document and unlabelled model output on the web are different data.

Distinguish rewrites of chosen documents from model output of unknown origin before comparing policies.

### Generated text in the crawl

A crawl now contains model output, whatever the policy of a team. Russell et al. label 27.5% of the tokens of the June 2026 crawl that pass FineWeb’s filters as generated [Russell et al. 2026, Section 1 Introduction], and they trained 800 models of 20 million to 973 million parameters on mixtures of human and generated web text. The effect depends on the budget: “AI text helps only data-starved models: it lowers loss on human text below about 10 human tokens per parameter, but from the Chinchilla-optimal 20 its benefit disappears” [Russell et al. 2026, Section 1 Introduction]. By their fitted law, a model trained on an unfiltered crawl with 22.3% generated text needs 1.3 $\times$ the compute to match training on its human part alone [Russell et al. 2026, Section 5.1 The Cost of Not Filtering, ‘Forecasting the future AI share of web text’], at 268 million parameters and twenty human tokens per parameter, and 1.6 $\times$ at 31.1%, the share of August 2026 [Russell et al. 2026, Section 5.1 The Cost of Not Filtering, ‘Forecasting the future AI share of web text’]. Repeating the human text once more gave 2.3% lower loss than adding as many generated tokens [Russell et al. 2026, Section 5.1 The Cost of Not Filtering, ‘Is it better to repeat human data or add AI data?’].

These results concern losses on human text, small models, and a study funded by the vendor of the detector. They are no verdict on rewriting, whose output is derived from chosen sources. They do show that unlabelled generated text is not new data in the sense of §2, and that a repeat of human text can be worth more.

Measure the share of generated text in a crawl and evaluate on human text, because generated text is easy to predict and can hide its own harm in a mixed validation set.

### Training on model output in a loop

The term model collapse denotes the degradation of models that are trained, generation after generation, on data produced by earlier models. Gerstgrasser et al. showed that the outcome depends on one assumption: earlier studies “largely assumed that new data replace old data over time, where an arguably more realistic assumption is that data accumulate over time” [Gerstgrasser et al. 2024, Abstract].

For language models of 9 million parameters, replacing the data raised the loss on test data from 1.82 to 2.39 after four iterations and 2.91 after ten [Gerstgrasser et al. 2024, Table 2], whereas accumulating the data lowered it to 1.74. A linear model shows why, and Figure 4 draws its result. Each generation is fitted to data labelled by the previous one and adds its own error. If the new data replace the old, the errors add up, and the error after $n$ generations is $n$ times that of the first fit. If the data accumulate, generation $i$ supplies only a fraction $1/i$ of the training data, so its error enters with weight $1/i^2$, and the sum of these weights never exceeds $\pi^2/6 \approx 1.64$. The total error stays bounded independently of the number of generations [Gerstgrasser et al. 2024, Section 3.2 Precise Test Error Characterization Under Accumulating Data].

**Figure 4.** Error of a linear model trained on the output of its predecessors, in units of the error of the first fit. When each generation’s data replace the previous ones, the error grows in proportion to the number of generations, ten times after ten. When generated data are added to the real data, it stays below 1.64. A middle curve shows generated data alone, grown to the same size. The vertical axis is logarithmic. *Try:* move to generation 30. *Simplified:* the formulas hold for least squares with fixed inputs, not for the pretraining of a language model.

The bound does not make accumulation harmless in every model. In the paper’s own experiments with image models, “the test error of accumulating data does increase with the number of iterations (albeit much more slowly than with replacing data)” [Gerstgrasser et al. 2024, Section 2.3 Variational Autoencoders on Image Data, ‘Results’]. The authors call their setting maximally pessimistic [Gerstgrasser et al. 2024, Section 1 Introduction], because real pipelines filter what they train on.

Add generated data to the real data and never let them replace the real data. The error then stays bounded, whereas replacement lets it grow with every generation.

Filtering generated data with a verifier

A filter adds information from outside the loop. Yi et al. analysed a verifier that accepts a generated sample only if it agrees with its own estimate (Yi et al. 2025). Their main finding is that “by injecting information through an external synthetic data verifier, whether a human or a better model, synthetic retraining will not cause model collapse” [Yi et al. 2025, Abstract]. The process then converges, but to what the verifier knows rather than to the truth: “unless the verifier is perfectly reliable, these early gains will plateau and may even reverse” [Yi et al. 2025, Abstract]. On images, “the asymptotic performance limit is dictated by the verifier, not the volume of synthetic data” [Yi et al. 2025, Appendix C Additional Details on CVAE Experiments, ‘Supplementary Results on ELBO’]. Lecture 6.3 treats verifiers for reasoning data, where the verifier is a test suite or a proof checker.

Expect a verifier to stop the decline but to set the ceiling, since the loop cannot learn more than the verifier knows.

#### Adversarial text in the crawl (research level)

The crawl is also open to attack. HalfLife estimated how much of an adversary’s text posted in public comment sections survives into a curated corpus: comments appear on 3.4% of pages [Graf et al. 2026, Section 4.1 Injectable webpages (S1)], and after the filters of Dolma 3 the probability of inclusion is $P(\text{include}\mid v,\mathcal{S})=0.13\%$ [Graf et al. 2026, Section 4.4 End-to-end comment poison inclusion feasibility]. In models of up to 1.3 billion parameters, poisoned text at 0.001% to 0.1% of the training tokens shifted a preference between paired entities from 52.5% to 63.7%, 71.2% and 71.5% [Graf et al. 2026, Table 1], an effect much reduced after fine-tuning. Lecture 9.6 treats poisoning in general.

## 5. The order of the data

**In short.** Data read at the end of a run, while the learning rate falls, appear to influence the final model strongly, although no study read here compares the same data read early and late. Large runs nevertheless end with a separate stage, often called mid-training, in which a smaller mixture rich in mathematics, code, questions with answers, and instructions is read, followed by a stage with long documents. These stages take between 2.5% and about 11% of the tokens. A small source that would be a negligible share of pretraining becomes a substantial share of such a stage. The same mechanism provides a cheap test of a dataset: a short run from a checkpoint with a falling learning rate.

The previous sections treated the run as one mixture read in random order. Large runs are not trained in this way. Their reports assume that the data read at the end of a run influence the final model more than those read earlier, and they divide the run into stages. The evidence for this assumption is considered first, and the stages that rest on it afterwards.

### The last part of a run

The learning rate scales each update of the weights. Most runs keep it high for a long time and lower it towards the end, and Lecture 3.3 §6 explains the common schedules. While the rate is high, the loss falls slowly and noisily. When it is lowered, the loss drops quickly. A schedule with a long constant phase and a short final decay, called *warmup-stable-decay* (WSD), makes this phase a separate step. Because the constant phase does not depend on the final length, several decays with different mixtures can branch from one stored checkpoint, and “during the cooling phase, the data mixture can be changed (Hu et al., 2024) as a form of finetuning” [Hägele et al. 2024, Section 3.1 The Advantages].

The authors of MiniCPM were among the first to describe this use of the decay. They mixed “diverse and high-quality knowledge and ability-oriented SFT data, mixed into the pre-training data” [Hu et al. 2024a, Section 5 Two Stage Pre-training Strategy] during the decay, and found that “the benefits of introducing high-quality data at the beginning of the decay stage are much higher than simply adding it during the SFT phase” [Hu et al. 2024a, Section 5 Two Stage Pre-training Strategy]. In their 2.4B model, MMLU rose from 44.6 to 50.9 and GSM8K from 27.7 to 42.3 [Hu et al. 2024a, Table 1] against a model that decayed on pretraining data alone and then received the same fine-tuning. The comparison is between the decay and fine-tuning, not between the end and an earlier part of pretraining.

The evidence therefore supports a limited answer to the question whether late data matter more. It is established that the loss falls quickly while the learning rate decays. In one comparison at 2.4 billion parameters, high-quality data mixed into the decay of MiniCPM gave higher scores than a decay without them followed by the same fine-tuning. It is plausible, but untested in the sources read for this lecture, that the same data have more effect at the end of pretraining than earlier: no study places the same data once early and once late under otherwise equal conditions. Llama 3 suggests that the effect may shrink with scale: a decay on the training sets of two mathematical benchmarks “improved the performance of a pre-trained Llama 3 8B model on the GSM8k and MATH validation sets by 24.0% and 6.4%, respectively” [Grattafiori et al. 2024, Section 3.1 Pre-Training Data, ‘3.1.3 Annealing Data’], whereas the gains at 405 billion parameters were negligible. The one comparison of timing found points the other way, in a setting where a new modality is added, since image–text data concentrated in the last quarter of training gave 34.4% on visual questions, against 42.5% [Brown et al. 2026, Table 11 (Appendix 1)] when the same data were spread from the first update, although the late runs also had to train a new image encoder from that point. For a team, two things follow under either reading. A final stage is a cheap place to change the mixture, since several variants can branch from one checkpoint, and the gain of a source placed there has to be measured against a decay on the usual data, because the decay alone also lowers the loss. Whether a small source helps more there than the same tokens read earlier remains open.

Olmo 3 states a related principle, which rests on the size of a source rather than on the schedule: “Valuable data sources that are small may not be impactful in pretraining and are better reserved for midtraining” [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining]. Structured task data were held back for two reasons: they are too few to matter in pretraining and, as the report adds, “task data also tends to have an outsized impact on evaluation results, potentially confounding data ablations for other sources” [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining]. On the first reason the report states that “task data often does not meet the pool size needed to impact our pretraining stage, even with synthetic generation” [Olmo Team 2025 (Olmo 3), Section 3.4 Stage 1: Pretraining].

Reserve small, valuable sources for the phase in which the learning rate falls, where they become a substantial share of the mixture and, by the evidence of MiniCPM, have more effect than in fine-tuning. Measure the gain against a decay on the usual data.

### Stages of a run

Large runs now describe a common sequence. Llama 3 405B names it most plainly: “the recipe used to pre-train Llama 3 405B consists of three main stages: (1) initial pre-training, (2) long-context pre-training, and (3) annealing” [Grattafiori et al. 2024, Section 3.4 Training Recipe]. The stages follow one another in time.

| Run          | Pretraining                                                        | Stage with a new mixture       | Stage with long documents                                                                                             |
|:-------------|:-------------------------------------------------------------------|:-------------------------------|:----------------------------------------------------------------------------------------------------------------------|
| Olmo 3 7B    | 5.93T tokens                                                       | 100B tokens                    | 50B tokens, context of 65,536                                                                                         |
| Beam         | 23.8T tokens                                                       | 850B tokens, context of 32K    | 100B tokens, context of 512K                                                                                          |
| MAI-Base-1   | 30T tokens                                                         | 3.4T tokens, context of 65,536 | 150B tokens, context of 262,144                                                                                       |
| Llama 3 405B | 15.6T tokens [Grattafiori et al. 2024, Section 2 General Overview] | final 40M tokens               | about 800B tokens [Grattafiori et al. 2024, Section 3.4 Training Recipe, ‘3.4.2 Long Context Pre-Training’] before it |

*Sources: Olmo 3 develops its base model “in three stages of pretraining for up to 5.9T tokens (Section §3.4), midtraining for 100 billion tokens (Section §3.5), and the newly added long-context extension” [Olmo Team 2025 (Olmo 3), Section 2.1 Base Model Training]. Beam continues with 850B tokens at 32K, then 100B at 512K [Team et al. 2026c, Section 3 Midtraining], MAI-Base-1 with 30T tokens at a context of 16,384, 3.4T at 65,536, and 150B at 262,144 [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.6.1 Training Phases]. Llama 3 “linearly annealed the learning rate to 0, maintaining a context length of 128K tokens” [Grattafiori et al. 2024, Section 3.4 Training Recipe, ‘3.4.3 Annealing’] in its last 40M tokens.*

The stages after pretraining take 2.5% of the tokens of Olmo 3 7B, 3.8% of Beam, and 10.6% of MAI-Base-1.Share of the tokens after pretraining \| Olmo 3 7B: 150 ÷ (5,930 + 150) billion = 2.5% \| Beam: 0.95 ÷ (23.8 + 0.95) trillion = 3.8% \| MAI-Base-1: 3.55 ÷ (30 + 3.55) trillion = 10.6% Lecture 6.1 treats these stages in depth.

The stage of Olmo 3 draws “100B high-quality tokens sampled from a brand new data pool” [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining]. Its five sources of mathematics contribute about 19 billion tokens to the stage. In the stage, they make up 19% of the mixture, whereas in pretraining the same tokens would be 0.3%.The same 19 billion tokens in two stages \| Five sources of mathematics: 0.90 + 0.24 + 5.62 + 1.73 + 10.7 = 19.2 billion \| In mid-training: 19.2 ÷ 100 = 19% \| In pretraining: 19.2 ÷ 5,930 = 0.3% The stage keeps part of the earlier data as well, To maintain continuity with pretraining [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘3.5.2 Capability Improvements for Final Data Mix’], and Beam’s first stage similarly consisted of 90% new data and 10% pretraining data kept for recall [Team et al. 2026c, Section 3.5 Stage 1 Data].

Allocate small, valuable sources to a short last stage, where they become a substantial share, and keep some pretraining data in it so that the distribution does not shift abruptly.

### Evaluating a dataset with a short annealing run

The same mechanism yields a cheap test. Instead of training small models from the beginning (§3), a team takes a checkpoint of the main run, lowers the learning rate on a mixture that contains the candidate dataset, and compares the result with a decay on the usual mixture. The test measures the value of the data where they will be used, at the end of training of the actual model.

Olmo 3 calls such runs microanneals: “1) select a target dataset, 2) sample 5B tokens, 3) match this with 5B web tokens, 4) anneal on the resulting 10B mix” [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Targeted capability boosts’], compared in the standard form with a decay on 10 billion tokens of web data alone. Some runs had no such baseline, and the report states the gains of its single sources of mathematics against the checkpoint before the decay, so that these gains also contain any effect of the decay itself. One run of the standard form reads about 0.17% of the tokens of pretraining. Many runs are needed, however: for mathematics alone, “We consider a total of 25 data sources, which we evaluate over 80 microanneal runs” [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Math capabilities’]. If each of the 80 runs read 10 billion tokens, together they read about 13% as many tokens as pretraining.Tokens of the short annealing runs \| One run: 10 billion ÷ 5,930 billion = 0.17% \| 80 runs: 800 billion ÷ 5,930 billion = 13% This is an upper estimate, since the report notes “some 5B microanneals for datasets that could only support 2.5B tokens” [Olmo Team 2025 (Olmo 3), Section 3.5 Stage 2: Midtraining, ‘Targeted capability boosts’], and it leaves out the baseline decays on web data. The report does not state on which model or how many GPUs the runs were made.

Evaluate candidate datasets with short decays from a checkpoint, and count all such runs together, because many cheap runs add up to a sizeable share of the budget.

The stage with long documents

The last stage trains on long documents with a longer context. Its mixture keeps short documents: Olmo 3 uses “34% long-context data with 66% high-quality short-context data sampled from Dolma 3 Dolmino Mix” [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Olmo 3 long-context recipe’], because “a 66% / 34% mix of long-context to short-context data drops performance on a subset of OlmoBaseEval by 2.5 points” [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Interleaving long- and short-context data’] against 0.8 for the reverse. Shares of tokens are not shares of compute here, since attention over long sequences costs more per token. Olmo 3’s throughput fell from 7.7K tokens per device-second in pretraining to 4.0K in long-context extension [Olmo Team 2025 (Olmo 3), Table 34], so the stage took about twice the share of GPU time that its share of tokens suggests.Time of the long-context stage of Olmo 3 7B \| Tokens: 50 ÷ 5,930 = 0.84% of pretraining \| GPU time: (50 ÷ 4,000) ÷ (5,930 ÷ 7,700) = 1.6% of pretraining Lecture 6.1 treats the stage, and Lecture 3.1 the encodings of position that it requires.

Keep most of the tokens of a long-context stage short, and budget it by GPU time, not by tokens.

Scores by stage in a small model

SmolLM2, a model of 1.7 billion parameters, reports scores after each of its four stages (Allal et al. 2025). In the final decay, “mathematical content totaled 14% of the mixture” [Allal et al. 2025, Section 4.5 Decay phase: stage 4, ‘Data mixture’] and code was set … to 24% of the mixture [Allal et al. 2025, Section 4.5 Decay phase: stage 4, ‘Data mixture’]. The average score in mathematics rose from 7.3 after stage 3 to 22.1 after stage 4, and code from 16.8 to 23.2 (“Math \| 3.21 \| 3.7 \| 7.27 \| 22.07 // Code \| 8.87 \| 10.56 \| 16.75 \| 23.21” [Allal et al. 2025, Table 3] in the paper’s table). Part of the jump is due to the decay itself, which lowers the loss whatever the data, and the table does not separate the two effects.

Compare a decay with new data against a decay with the old data, since the decay alone can also raise scores.

## 6. Planning the budget of a longer run

**In short.** When a run grows, the epochs of every source grow in proportion, and the scarce sources pass their limit first. A run of 30 trillion tokens with the weights and the pool of Olmo 3 would read its code fifteen times and its mathematics more than twenty times. Each source in deficit is then treated separately: collect more unique data, rewrite the existing documents, lower the weight, or move the source to the last stage. The calculation takes a few lines and has to precede any experiment.

The previous sections treated the four decisions one at a time. A team planning a longer run has to take them together, and the order in which they are taken matters, because each draws on the same supply. One plan, worked through step by step, shows how the decisions depend on each other, and a list of symptoms helps to identify a faulty allocation.

### From 6 to 30 trillion tokens

Suppose a team that trained Olmo 3 7B on 5.93 trillion tokens now plans a run of 30 trillion tokens, the budget of MAI-Base-1, for a mixture-of-experts model, in which each token passes through only a few of many parallel subnetworks (see Lecture 1.1 §1). Its compute is set by the parameters that a token actually uses, the active parameters, and we assume 23 billion of them, about as many as Beam has. The plan rests on assumptions of ours, which a real team would replace with its own figures: Olmo 3’s pool does not grow, Olmo 3’s weights are the starting point, code may be read at most four times, the web is filtered as in the example curve of Olmo 3’s report, which discards the lowest 40% of each topic, and rewrites come from a generator of 1.7 billion parameters and are read once each. The calculation follows five steps, in this order.

*Step 1: the epochs at the new length.* The run is about five times as long, so every source is read five times as often if the weights stay the same: code 15 times, mathematics 23 times, arXiv 12 times, PDFs 4.2 times, and web pages 2.8 times on average.Olmo 3’s weights in a run of 30 trillion tokens \| 30 ÷ 5.93 = 5.06 times the tokens \| Code: 2.99 × 5.06 = 15.1 epochs \| Mathematics: 4.46 × 5.06 = 22.6 \| arXiv: 2.37 × 5.06 = 12.0 \| PDFs: 0.83 × 5.06 = 4.2 \| Web: 0.55 × 5.06 = 2.8 All three small sources exceed Olmo 3’s limit of four to seven epochs and MAI-Base-1’s cap of eight, and the PDFs exceed four.

*Step 2: the size of each gap.* At a weight of 6.9%, code would contribute 2.07 trillion tokens. Four epochs of the 137 billion unique tokens provide only 0.55 trillion, so 1.5 trillion tokens are missing. To read code four times at its old weight, the pool would have to grow to 0.52 trillion unique tokens, 3.8 times its present size.Code in the longer run \| Wanted: 6.9% of 30 trillion = 2.07 trillion tokens \| Four epochs of the pool: 4 × 137 billion = 0.55 trillion, or 1.8% of the run \| Missing: 1.5 trillion tokens \| Unique tokens for four epochs: 2.07 ÷ 4 = 0.52 trillion, 3.8 times the pool The same calculation is made for each source in deficit.

*Step 3: the web.* The web is no longer read in part. Its average of 2.8 epochs is acceptable in itself. With the lowest 40% of each topic discarded, however, the rest is read 4.7 times on average and the best documents far more often, so that the limit of seven epochs on the best quality tiers would probably bind.Web pages in the longer run \| Average: 0.55 × 5.06 = 2.8 epochs \| Without the lowest 40%: 2.8 ÷ 0.6 = 4.7 epochs on average for the rest The filter then has to retain more quality tiers, as Lecture 2.1 §6 showed for Beam.

*Step 4: the choice for each gap.* Four responses are available, and they differ in cost. Collecting more code is what the larger runs did: MAI-Base-1 had 7.4 trillion and Beam 3.6 trillion unique tokens of code (§1). Rewriting the existing code with a generator of 1.7 billion parameters would supply the missing 1.5 trillion tokens for about 0.2% of the training compute, but it would require about eleven rewrites of every document.Rewrites for the missing code \| 4 × 1.7 billion × 1.5 trillion = 1.0 × 10²² operations \| Training: 6 × 23 billion × 30 trillion = 4.1 × 10²⁴ \| Share: 0.2% \| Rewrites of each document: 1.5 trillion ÷ 137 billion = 11 Roberts et al. read about as many in their most data-limited setting, where the pool was built by “repeatedly sampling fresh rewrites of the same seed documents” [Roberts et al. 2026, Appendix J Generating Rewrites, ‘Data-limited generation’].Rewrites of each seed token in Roberts et al. \| Seed of 5 billion tokens, budget of 24 epochs of compute, best rewrite fraction 0.71, rewriter of the target’s size \| Training tokens: 6 × 5 billion × 24 ÷ (6 + 4 × 0.71) = 81 billion \| Rewrites: 0.71 × 81 billion = 58 billion, or 11.6 for each seed token That setting, however, concerned web text and a model of 3 billion parameters, and no study read here has tested so many rewrites of code or at the scale of this run. Lowering the weight to what four epochs allow, 1.8%, would weaken code (§3). Moving part of the code to the last stage uses fewer tokens, in the phase where, by the evidence of §5, they may have more effect. A plausible plan combines them: collect as much as possible, rewrite each document a few times, and reduce the weight for the rest.

*Step 5: the test.* The new mixture is searched with small models whose data are reduced in proportion to their budgets, so that they repeat each source as often as the large run will, and the ranking of candidates is compared at several sizes (§3).

Before a longer run, recompute the epochs of every source at the new length, size each gap in tokens, and choose for each gap between collecting, rewriting, lowering the weight, and moving the source to the last stage.

### Diagnosing a faulty allocation

An allocation can fail without a crash. Its faults appear as scores that disappoint, and their cause has to be inferred from patterns in the measurements. The patterns that the studies of this lecture suggest, each with the check that distinguishes it from the others, are collected in the box below. The list is our summary, not a procedure from one source.

Observations, likely causes, and checks

| Observation                                                                       | Likely cause                                    | Check                                                     |
|:----------------------------------------------------------------------------------|:------------------------------------------------|:----------------------------------------------------------|
| The loss on held-out data of one source rises while the training loss still falls | too many epochs of that source (§2)             | the epochs of the source, and its loss on data never read |
| A mixture that won with small models loses at full size                           | the small models did not repeat their data (§3) | rerun the comparison with data reduced in proportion      |
| The scores of one ability fall after the final stage                              | the stage omitted its data (§3, §5)             | scores of each ability before and after the stage         |
| A new dataset seems to help after a decay                                         | the decay itself lowers the loss (§5)           | a decay of the same length on the old data                |
| The loss on a mixed validation set improves, but not on human text                | generated text is easier to predict (§4)        | evaluate on human text alone                              |

Look first at the source that is repeated most, and compare every gain with a control that differs only in the data, because the same scores can arise from several causes.

## 7. Summary

**In short.** A pretraining run allocates a fixed number of tokens to sources of very different size and value. Calculate the epochs of each source, repeat the best data a few times with a higher weight decay, search the weights with small models that repeat their data as the large run will, add rewrites instead of further repeats, and reserve the smallest, most valuable sources for the last stage. The best data run out first, and longer runs make every one of these decisions more pressing.

- **The budget.** Divide the training tokens by the parameters, and then the tokens of each source by its unique tokens. The average over the pool hides the scarce sources, which decide whether a mixture is feasible (§1).
- **Repetition.** A second epoch is nearly as good as new data, and later ones lose value, fastest in short runs. Scale the unique data with the model, raise the weight decay with the epochs, and record the repeats of each document, because a moderate repetition of a moderate subset harms most (§2).
- **Mixing.** Each weight buys one ability at the cost of another. Fit a law to many small runs, impose the supply of each source as a limit, reduce the data of the small runs in proportion to their budgets, and compare at several sizes (§3).
- **Synthetic data.** Rewrites of chosen documents add new forms of known content at a cost of $4N_{\mathrm{r}}$ operations per token. Add them to the real data instead of replacing the real data. Unlabelled generated text in the crawl is no substitute for new human data (§4).
- **Order.** Data read while the learning rate falls appear to have a large effect, although no controlled comparison with the same data read earlier has been published among the sources read. Allocate small, valuable sources to a short last stage, and evaluate datasets with short annealing runs from a checkpoint, counting all such runs together (§5).
- **Scale.** Before a longer run, recompute the epochs at the new length and fill each gap by collecting, rewriting, lowering the weight, or moving the source (§6).

The idea behind the six points is that the four decisions draw on one supply of good data, so that a choice about one changes the room for the others, and that this supply, more than compute, limits long runs.

## 8. Open questions

- **Repetition at the size of a frontier run.** The measured laws end at models of 0.4 to 12.6 billion parameters, two studies extrapolate in opposite directions, and no report tests the repetition of the best documents up to seven times in a run of many trillions of tokens.
- **Transfer of mixtures.** Small models are validated against targets of about 1 billion parameters. One reversal at a larger scale is published. Reducing the data of the small models moved their choice towards that of a larger target in one test with two sources, but whether it prevents reversals at frontier scale has not been tested.
- **Mixture and time together.** Mixtures are optimised for a whole run and then changed by hand for the last stage. Online methods that change the weights during training exist (Albalak et al. 2024), but none of the large runs read here reports using one, and none has been tested together with the stages of §5.
- **Rewrites over many generations.** Rewriting has been measured for one round and on few corpora. What happens when rewritten data are rewritten again, or when crawls contain more and more model output, is known only from linear models and small generators.
- **The statistics of data ablations.** Most decisions about data rest on single runs. A standard for the number of repeated runs and the smallest difference worth acting on has not formed.

## 9. Check yourself

**Explain**

1.  Why can a pool that is larger than the run still be too small for it?
2.  Why does a moderate number of repeats of a moderate subset harm more than many repeats of a tiny one, at the same share of repeated tokens?
3.  Why does adding generated data to the real data keep the error bounded, whereas replacing the real data does not?

**Estimate**

4.  A run of 12 trillion tokens gives a weight of 5% to a source with 50 billion unique tokens. How often is each of its tokens read? What is the largest weight that a limit of five epochs allows for a source of 80 billion tokens in a run of 10 trillion?
5.  A generator of 3 billion parameters writes 40% of the data for a model of 30 billion parameters. What share does generation add to the compute of training?
6.  With the weights of Olmo 3, how often would a run of 12 trillion tokens read its code, and how large would its pool of code have to be for four epochs?

**Diagnose**

7.  A mixture chosen with small models was best at 1 billion parameters and is worse than the old mixture at 30 billion. What do you check first?
8.  After the last stage, a new mathematical dataset seems to raise the score in mathematics by five points. What comparison is missing?

**Decide**

9.  Your next run is three times as long as the last one, and its mathematics would be read twelve times. Which options do you consider, in which order, and why?
10. A team wants to compare five mixtures for the last 10% of a run of fixed length. How much training does this take if the runs share everything before the branching point?

Answers

1.  The pool is large because of one source, the web, whereas the small sources that carry much of the value are read several times. The average of the pool hides them (§1).
2.  A few repeats of a large subset act almost like new data, and a tiny subset repeated very often is memorised and then has little further effect. A moderate subset is both influential and too large to be absorbed, so the model fits its noise as if it were signal (§2).
3.  When data accumulate, generation $i$ supplies only a fraction $1/i$ of the training data, so its error enters with weight $1/i^2$, whose sum stays below $\pi^2/6$. When data are replaced, every generation adds its full error. After five generations the error is 5 times that of the first fit when the data are replaced and about 1.46 times when they accumulate (§4).
4.  0.05 × 12,000 ÷ 50 = 12 epochs. 5 × 80 ÷ 10,000 = 4% at most (§1).
5.  4 × 3 × 0.4 ÷ (6 × 30) = 2.7% (§4).
6.  The run is about twice as long, so code is read about 6 times (2.99 × 12 ÷ 5.93). For four epochs at a weight of 6.9%, the pool must hold 0.069 × 12,000 ÷ 4 = about 207 billion tokens, half again as much as 137 billion (§1, §6).
7.  Whether the small models repeated their data as the large run did. If they read each source less often, rerun the comparison with data reduced in proportion, and compare at an intermediate size (§3).
8.  A decay of the same length with the old data. The decay alone lowers the loss and raises scores, so only the difference to that control measures the dataset (§5).
9.  First calculate the gap in tokens. Then collect more unique mathematical data if available, because new data are worth most. Next rewrite the existing documents a few times each, at a small cost in compute. Then move part of the source to the last stage, and lower the weight only for what remains, since that weakens the ability (§6).
10. 0.9 + 5 × 0.1 = 1.4 runs instead of five, provided the checkpoint at the branching point is stored with the state of the optimiser. A schedule with a constant phase makes the branching point easy to choose (§5).

## 10. Limits of the evidence

**In short.** The controlled results on repetition, mixing, and synthetic data come from models of a few billion parameters or fewer, often from single runs. The reports of large runs describe their choices but rarely test them. The plan of §6 is our own calculation.

Three limits apply to the findings of this lecture.

- **Small models.** The controlled studies of repetition end at 344 million parameters for uneven repetition and at 12.6 billion for whole corpora. Most mixing methods are validated against targets of about 1 billion parameters, and the best share of rewrites was fitted up to $10^{22}$ operations on one corpus.
- **Single runs.** Most comparisons of mixtures and of repetition rest on one run for each setting, with differences of tenths of a point to a few points, which is often comparable to the variation between runs at small sizes.
- **Reports without controls.** The large runs of 2026 give their epochs, weights, and stages, and sometimes the reasons for them, but seldom an ablation at their own scale. Their choices show what is done, not that it is best.

The definitions of the background section, the arithmetic of §1, the plan of §6, and the table of signs are our own summary or calculation, and they are not marked with a source.

Treat a decision about data that was tested only with small models as a hypothesis for the large run, and plan a check at an intermediate size.

Table of evidence

The main measured results of the lecture, with their setting and source.

| Result                                                                    | Setting                             | Source                                                               |
|:--------------------------------------------------------------------------|:------------------------------------|:---------------------------------------------------------------------|
| Up to four epochs: negligible change in loss                              | up to 9B parameters                 | Muennighoff et al. (Muennighoff et al. 2023)                         |
| Second epoch worth 0.87 to 1.02 of a new token, critical count 4 to 10    | 23M to 361M, no weight decay        | Chai and Xiong (Chai and Xiong 2026)                                 |
| Ten epochs of filtered data beat one of a ten times larger set            | up to 12.6B, single runs            | Fang et al. (Fang et al. 2025)                                       |
| Quality-aware upsampling beats strict cuts                                | 1B, 100B tokens                     | Olmo 3 (Olmo Team 2025 (Olmo 3))                                     |
| Uneven repetition costs up to a third of the compute                      | 34M to 344M, one run each           | Chudnovsky et al. (Chudnovsky et al. 2026)                           |
| Proxies of 30M rank mixtures with a correlation of 0.9                    | 1B targets                          | Olmix (Olmix: A Framework for Data Mixing Throughout LM Development) |
| A ranking of mixtures reversed                                            | one pair at 23B active parameters   | Microsoft (MAI-Thinking-1: Building a Hill-Climbing Machine)         |
| Rewrites replace four of eight epochs: 56.7 against 55.8                  | 8B, 1T tokens                       | Nemotron-CC (Su et al. 2024)                                         |
| Best share of rewrites from under 10% to 32%, and to 71% with scarce data | up to 22B, one corpus               | Roberts et al. (Roberts et al. 2026)                                 |
| Unfiltered crawl needs 1.3 to 1.6 times the compute                       | up to 973M                          | Russell et al. (Russell et al. 2026)                                 |
| Accumulating data bounds the error                                        | linear models, models of 9M to 125M | Gerstgrasser et al. (Gerstgrasser et al. 2024)                       |
| High-quality data in the decay beat fine-tuning alone                     | MiniCPM 2.4B                        | Hu et al. (Hu et al. 2024a)                                          |

## Further reading

- Olmo Team, *Olmo 3* (2025), §3.4 to §3.6 and Appendix A.2: an open mixture with its pool, its search, its upsampling, and its stages (Olmo Team 2025 (Olmo 3)).
- Chai and Xiong (2026): the value of a repeated token, measured over size, budget, and epochs (Chai and Xiong 2026).
- Fang et al. (2025): repeating strictly filtered data, and the role of the weight decay (Fang et al. 2025).
- Chudnovsky et al. (2026): uneven repetition and its cost in compute (Chudnovsky et al. 2026).
- Chen et al., *Olmix* (2026): searching mixtures with small models, and updating them (Olmix: A Framework for Data Mixing Throughout LM Development).
- Roberts et al. (2026): the best share of rewrites, with the cost of generation (Roberts et al. 2026).
- Gerstgrasser et al. (2024): why accumulating generated data avoids collapse (Gerstgrasser et al. 2024).

## References

- Albalak et al. 2024. A Survey on Data Selection for Language Models. https://arxiv.org/abs/2402.16827
- Allal et al. 2025. SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model. https://arxiv.org/abs/2502.02737
- Bao et al. 2026b. Nex N3-266B-Base Technical Report: Scaling Human Supervision to the Full Pre-training Corpus. https://arxiv.org/abs/2612.19608
- Brown et al. 2026. Aggressive Compression Enables LLM Weight Theft. https://arxiv.org/abs/2601.01296
- Chai and Xiong 2026. What Is a Repeated Token Worth? The Scaling Geometry of Multi-Epoch Pretraining. https://arxiv.org/abs/2610.05591
- Chang et al. 2024b. How Do Large Language Models Acquire Factual Knowledge During Pretraining?. https://arxiv.org/abs/2406.11813
- Chudnovsky et al. 2026. Internal Data Repetition Destroys Language Models. https://arxiv.org/abs/2606.24998
- Dai and Zheng 2026. Explaining Data Mixing Scaling Laws. https://arxiv.org/abs/2606.08167
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf
- Fang et al. 2025. Datasets, Documents, and Repetitions: The Practicalities of Unequal Data Quality. https://arxiv.org/abs/2503.07879
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Gerstgrasser et al. 2024. Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data. https://arxiv.org/abs/2404.01413
- GLM-5 Team 2026. GLM-5: from Vibe Coding to Agentic Engineering. https://arxiv.org/abs/2602.15763
- Graf et al. 2026. Pretraining Data Can Be Poisoned through Computational Propaganda. https://arxiv.org/abs/2607.15267
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hoffmann et al. 2022. Training Compute-Optimal Large Language Models. https://arxiv.org/abs/2203.15556
- Hu et al. 2024a. MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies. https://arxiv.org/abs/2404.06395
- Hägele et al. 2024. Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations. https://arxiv.org/abs/2405.18392
- Khandelwal et al. 2026. Scaling Laws for Multimodal Data Mixtures. https://arxiv.org/abs/2610.14423
- Liew et al. 2026. Scaling Laws for Vision-Language Fusion. https://arxiv.org/abs/2611.22351
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Maini et al. 2024. Rephrasing the Web: A Recipe for Compute and Data-Efficient Language Modeling. https://arxiv.org/abs/2401.16380
- MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Impro. MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement. https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/resolve/main/MiMo_V2_6_technical_report.pdf
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- Muennighoff et al. 2023. Scaling Data-Constrained Language Models. https://arxiv.org/abs/2305.16264
- Niklaus et al. 2026. How Can We Synthesize High-Quality Pretraining Data? A Systematic Study of Prompt Design, Generator Model, and Source Data. https://arxiv.org/abs/2604.13977
- Olmix: A Framework for Data Mixing Throughout LM Development. Olmix: A Framework for Data Mixing Throughout LM Development. https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26dd/chen26dd.pdf
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- Park et al. 2026b. Solar Open 2 Technical Report. https://arxiv.org/abs/2607.20062
- Patel et al. 2026. Forecasting Downstream Performance of LLMs With Proxy Metrics. https://arxiv.org/abs/2605.18607
- Qin et al. 2026d. Bridging Compute- and Data-Optimal Pretraining. https://arxiv.org/abs/2607.25271
- Reflection 2026, Beam 2.0 post. Pretraining Beam 2.0. https://reflection.ai/blog/pretraining-beam2
- Roberts et al. 2026. Rewriting Scaling Laws for Synthetic Data with Compute and Data Constraints. https://arxiv.org/abs/2610.31867
- Russell et al. 2026. How Much Is an AI Token Worth? Scaling Laws for Wild AI-Generated Web Text. https://arxiv.org/abs/2609.40295
- Singh et al. 2026. Arcee Trinity Large Technical Report. https://arxiv.org/abs/2602.17004
- Su et al. 2024. Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset. https://arxiv.org/abs/2412.02595
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Team et al. 2026g. K2-Horizon: A Frontier Fleet of Open Source Language Models. https://arxiv.org/abs/2611.21003
- Wettig et al. 2025. Organize the Web: Constructing Domains Enhances Pre-Training Data Curation. https://arxiv.org/abs/2502.10341
- Xu et al. 2026 (MARINER). MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing. https://arxiv.org/abs/2612.28402
- Yi et al. 2025. Escaping Model Collapse via Synthetic Data Verification: Near-term Improvements and Long-term Convergence. https://arxiv.org/abs/2510.16657
- Zhang et al. 2026 (Youtu-VL 2.0). Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory. https://arxiv.org/abs/2611.40926
