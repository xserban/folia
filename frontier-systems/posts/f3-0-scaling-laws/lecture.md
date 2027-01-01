# Scaling laws and experiment design

Source: https://xserban.github.io/folia/frontier-systems/posts/f3-0-scaling-laws/ · Version 0.17 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Hoffmann et al. 2022, Section 1 Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a training run that can be afforded only once is planned from far smaller runs: how the loss depends on model size and data, how such a law is fitted and extended, how serving changes the best size, and how small experiments decide between designs. This lecture builds on 1.1 and 2.3, and opens Part 3.*

## Introduction

**In short.** The largest training run of a model is planned on the evidence of far smaller runs. Two tools carry that evidence: a fitted formula for the loss, the scaling law, which predicts how good a larger model will be and how large it should be, and the small comparison of two designs, the ablation, whose winner is assumed to win at full size. This lecture explains how both are built, how far they extend, and what they cost.

The main pretraining run of a model is usually planned to happen once (see Lecture 0.1 §1). Its model size, its number of training tokens, its data mixture, and the details of its architecture are fixed before it starts, and the only evidence about them comes from runs that are thousands of times cheaper. Hoffmann et al. draw the consequence: a model of this size can typically be trained only once, so it is critical to know beforehand, by an accurate estimate, which hyperparameters suit the available compute best [Hoffmann et al. 2022, Section 1 Introduction]. Every decision about the main run is therefore an extrapolation from small runs, and its quality depends on how well that extrapolation holds.

Two tools carry the extrapolation. The first is the scaling law, a formula fitted to the losses of many small runs. It predicts the loss of a larger run from its size and its data, and from it a team derives how to divide a compute budget between parameters and tokens. The second is the ablation, a small run that changes one thing and compares the result with a baseline. A scaling law extrapolates a number, whereas an ablation extrapolates a ranking: the design that wins at small scale is assumed to win at large scale.

**Running example.** The planning of Llama 3 405B, a dense model published by Meta in 2024, follows both steps and is described in its report. The team trained small models with budgets from $6\times 10^{18}$ to $10^{22}$ operations [Grattafiori et al. 2024, Section 3.2 Model Architecture, ‘3.2.1 Scaling Laws’], fitted a scaling law to their losses, and extended it to the budget of the main run, $3.8\times 10^{25}$ operations, for which the law recommended 402B parameters and 16.55T tokens [Grattafiori et al. 2024, Section 3.2 Model Architecture, ‘3.2.1 Scaling Laws’]. The team settled on 405B parameters for its largest model [Grattafiori et al. 2024, Section 3.2 Model Architecture, ‘3.2.1 Scaling Laws’], on 15.6T text tokens [Grattafiori et al. 2024, Section 1 Introduction]. The largest experiment was thus about 3,800 times smaller than the main run. The same small runs also served to forecast the scores of the large model on benchmarks (§3).

> **Calculation.** Distance of the extrapolation: 3.8 × 10²⁵ ÷ 10²² = 3,800

Lecture 2.3 treats the division of the tokens among sources of data, and Lecture 0.1 §4 the reasons for testing design choices in small runs.

**Outline.** The background section explains the loss, power laws, and small runs as substitutes. §1 builds the formula for the loss and derives from it the best division of a compute budget. §2 shows how such a law is fitted and how well its forecasts have held. §3 turns from the loss to scores on benchmarks, and §4 to models that will answer many requests. §5 extends the laws to mixtures of experts and to several kinds of data. §6 treats the small experiments that decide between designs, and §7 plans such experiments for a 7B model and compares the plan with the cost of real projects.

**To remember.** Every decision about a main run rests on an extrapolation from small runs. Estimate how uncertain each extrapolation is before relying on it.

## Background: loss, power laws, and small runs

**In short.** The loss measures how badly a model still predicts the next token, and part of it can never be removed. Over a wide range, the removable part falls as a power law: each tenfold increase in size or data removes the same share of what remains. Such a trend is a straight line on logarithmic axes and can be extended. Small runs that stand in for a large one are called proxies, and the variation between repeated runs limits what they can show.

The lecture relies on three ideas that recur in every section: what the loss is, why its decline can be extended over many powers of ten, and why two small runs can differ although nothing was changed.

### Loss and its floor

A language model is trained to predict the next token. Its loss on one token is the cross-entropy, minus the logarithm of the probability that the model gave to the token that actually came next. A model that gave the right token a probability of one half has a loss of 0.69 on it, and one that gave it a probability of one tenth a loss of 2.3. Averaged over the tokens of held-out data, the loss is written $\bar{\mathcal L}$ in nats per token, as in Lecture 2.3, and lower is better.

The loss cannot reach zero, because data are not fully predictable: after “The weather tomorrow will be” several continuations remain plausible however good the model is. Scaling laws therefore contain a constant floor, the irreducible loss $\bar{\mathcal L}_\infty$. Only the part above it, the *reducible* loss, can be lowered by a larger model or more data, and it is this part that the laws describe.

The value of a loss depends on the tokeniser and on the held-out data. A loss of 2.0 in one study and of 2.0 in another need not mean the same quality, and a difference of 0.02 can be large or small depending on how far the loss still is from its floor (§2).

**To remember.** Compare losses only on the same held-out data and with the same tokeniser, and judge a difference against the reducible part of the loss, not against the whole.

### Power laws

A power law is a relation in which multiplying one quantity by a fixed factor multiplies the other by another fixed factor, wherever one starts. If the reducible loss falls as a power law in the model size with exponent 0.3, then each tenfold increase in size multiplies it by about one half, and three tenfold steps by about one eighth. In symbols the relation is $y = c\,x^{-\gamma}$, where the exponent $\gamma$ says how fast $y$ falls.

> **Calculation.** Three steps along a power law: One factor: 10 to the power −0.3 = 0.50; Two factors of ten: 0.50 × 0.50 = 0.25; Three factors of ten: 10 to the power −0.9 = 0.126

Taking logarithms turns this into $\log y = \log c - \gamma \log x$, a straight line with slope $-\gamma$ when both axes are drawn logarithmically. This is why a scaling law can be extended: a straight line measured over three or four powers of ten in small runs can be prolonged to a run a thousand times larger. It is also why the extension can fail. Nothing guarantees that the line stays straight beyond the measured range, and an error in its slope grows with the distance.

**To remember.** A power law removes the same share of the reducible loss for each tenfold increase. On logarithmic axes it is a straight line, which can be extended, and its errors grow with the length of the extension.

### Small runs as substitutes

A proxy model is a small model trained to predict how a choice would affect the large one. It can be smaller than the target, or of the same size and trained on far fewer tokens. An ablation compares two proxies that differ in one choice.

A run depends on a random seed, which fixes the initial weights and the order of the data. Two runs that differ only in their seed end at slightly different losses and scores. A difference between two designs is evidence only if it is clearly larger than this variation. Lecture 1.4 §7 explains how variation between runs is measured and how many pairs of runs a comparison needs, and §6 applies it to small training runs.

**To remember.** A difference between two small runs counts only if it exceeds the variation between runs that differ in nothing but their seed.

## 1. Loss, model size, and data

**In short.** The loss of a language model can be written as a floor plus two deficits, one because the model is finite and one because its data are finite. Each deficit shrinks by about a fifth when its quantity doubles. A fixed compute budget buys either a larger model or more tokens, and the best division balances the two deficits. For the data on which the law was fitted, this means about twenty tokens per parameter. Chinchilla, a model four times smaller than Gopher and trained on four times as many tokens with similar compute, confirmed the direction of this result. The minimum is flat but not free: a size 1.5 times too large or too small wastes about 6% of the compute, and half or twice the best size about 16%. An earlier study reached a different answer because of how it counted parameters and tuned its small models.

A team with a compute budget has to choose a model size. A larger model learns more from each token, but at fixed compute it sees fewer tokens. To choose well, it needs to know how the loss depends on both quantities.

### A formula for the loss

Kaplan et al. found that the loss follows a power law in each of three quantities, the size of the model, the size of the data set, and the compute spent on training, and that some of these trends hold over more than seven orders of magnitude [Kaplan et al. 2020, Abstract]. Hoffmann et al. turned this into a formula with three parts. The first is the floor, which no model removes. The second is a deficit because the model is finite: it shrinks as the number of parameters $N$ grows. The third is a deficit because training is finite: it shrinks as the number of training tokens $D$ grows. Each deficit follows a power law, and the three parts are added. The second part is called here the *deficit of the model* and the third the *deficit of the data*. Hoffmann et al. read the floor as a property of the data and expect it to match the entropy of natural text [Hoffmann et al. 2022, Section 3.3 Approach 3: Fitting a parametric loss function].

The published constants of Hoffmann et al. contained an error (§2). Besiroglu et al. refitted the same formula to those of the runs that they could read from a figure of the paper, and obtained $A$ = 482.01, $B$ = 2085.43, $E$ = 1.8172, $\alpha$ = 0.3478, and $\beta$ = 0.3658, from 240 data points [Besiroglu et al. 2024, Table 1]. These values are used throughout the lecture.

For Chinchilla, with 70 billion parameters and 1.4 trillion tokens, the floor is 1.817, the deficit of the model 0.081, and the deficit of the data 0.075, so the predicted loss is 1.974 nats per token. Doubling the parameters would remove about a fifth of the first deficit, and doubling the tokens about a fifth of the second. The two deficits are almost equal, which the next subsection explains.

> **Calculation.** The loss of a model with 70 billion parameters and 1.4 trillion tokens: Model: 482 ÷ (70 billion to the power 0.3478) = 482 ÷ 5,915 = 0.0815; Data: 2,085 ÷ (1.4 trillion to the power 0.3658) = 2,085 ÷ 27,737 = 0.0752; Loss: 1.8172 + 0.0815 + 0.0752 = 1.974

> **Calculation.** Twice the parameters or twice the tokens: 2 to the power −0.3478 = 0.786, so the first deficit falls by 21%; 2 to the power −0.3658 = 0.776, so the second falls by 22%

In symbols, with the notation of Lecture 2.3,

$$
\bar{\mathcal L}(N, D) = \bar{\mathcal L}_\infty + c_N N^{-\gamma_N} + c_D D^{-\gamma_D},
$$

where $\bar{\mathcal L}_\infty = 1.817$ is the floor, $c_N = 482$ and $\gamma_N = 0.348$ describe the deficit of the model, and $c_D = 2{,}085$ and $\gamma_D = 0.366$ that of the data. This is their equation (2) [Hoffmann et al. 2022, Section 3.3 Approach 3: Fitting a parametric loss function], in which Hoffmann et al. write $E$, $A$, $B$, $\alpha$, and $\beta$ for the five constants. The constants hold for one family of models, one data set, and one tokeniser: another team must fit its own.

**To remember.** Read a scaling law as a floor plus two deficits, one from the finite model and one from the finite data. Its constants describe one recipe and one data set, and do not transfer to others.

### The best split of a compute budget

Training costs about $C \approx 6ND$ operations (see Lecture 1.1 §1). For a fixed $C$, a larger model therefore reads fewer tokens: the deficit of the model falls, and that of the data rises. Their sum is lowest where a further step in either direction would raise one deficit more than it lowers the other. This split is called compute-optimal, and its size and tokens are written $N^\star(C)$ and $D^\star(C)$.

The table divides Gopher’s compute of $5.76 \times 10^{23}$ operations among five model sizes and gives each the tokens that the compute allows. At 72 billion parameters the two deficits are nearly equal, and their sum is lowest. Halving and doubling the size raise the sum by the same amount, about 0.005, and a factor of four raises it by about 0.020.

> **Calculation.** One row of the table: Tokens: 5.76 × 10²³ ÷ (6 × 36 billion) = 2.67 trillion; Tokens per parameter: 2.67 trillion ÷ 36 billion = 74; Deficits: 0.103 + 0.059 = 0.162

| Parameters | Tokens | Tokens per parameter | Deficit of the model | Deficit of the data |   Sum |
|-----------:|-------:|---------------------:|---------------------:|--------------------:|------:|
|        18B |  5.33T |                  296 |                0.131 |               0.046 | 0.177 |
|        36B |  2.67T |                   74 |                0.103 |               0.059 | 0.162 |
|        72B |  1.33T |                   18 |                0.081 |               0.077 | 0.157 |
|       144B |  0.67T |                  4.6 |                0.063 |               0.099 | 0.162 |
|       288B |  0.33T |                  1.2 |                0.050 |               0.127 | 0.177 |

Figure 1 draws the same division for every size. At other budgets the best split moves along with the compute: the refitted law gives 24.6 tokens per parameter at $6 \times 10^{18}$ operations, 20.4 at $10^{22}$, and 16.5 at Llama 3’s budget, so the ratio stays near twenty over seven powers of ten.

The ratio gives a quick estimate. With $D = 20N$, the compute is $120N^2$, so the size is the square root of the compute divided by 120. For Gopher’s budget this gives 69 billion parameters on 1.4 trillion tokens.

> **Calculation.** The size from the ratio of 20: Compute = 6 × N × 20 N = 120 N²; 5.76 × 10²³ ÷ 120 = 4.8 × 10²¹; Square root: 69 billion parameters; Tokens: 20 × 69 billion = 1.4 trillion

**Figure 1.** The best division of a fixed compute between model size and tokens, by the refitted law. Each size receives the tokens that the compute allows. The deficit of the model falls with size, the deficit of the data rises, and their sum has a flat minimum where the two are nearly equal, at about 20 tokens per parameter. At Gopher’s compute the minimum lies at 72B, close to Chinchilla’s 70B, while Gopher’s own 280B lies far up the side of the curve, drawn at the stated compute and therefore at 343B tokens rather than its 300B. *Try:* change the compute. The minimum moves to larger models, and the ratio of tokens to parameters changes only slowly. *Simplified:* the law describes one data set and one recipe, and it is extended beyond the runs that it was fitted to.

**To remember.** At fixed compute, enlarge the model until the deficit of the model and that of the data are about equal. For the data of this law that is about 20 tokens per parameter, so the size is roughly the square root of the compute divided by 120.

The derivation of the best split

The best split follows from the formula and from the constraint $C = 6ND$. Substituting $D = C/(6N)$ leaves one free variable,

$$
\bar{\mathcal L}(N) = \bar{\mathcal L}_\infty + c_N N^{-\gamma_N} + c_D \left(\frac{C}{6}\right)^{-\gamma_D} N^{\gamma_D}.
$$

The second term falls with $N$, the third rises. Setting the derivative to zero gives

$$
\gamma_N\, c_N N^{-\gamma_N} = \gamma_D\, c_D D^{-\gamma_D}.
$$

At the optimum the two deficits therefore stand in the ratio $\gamma_D : \gamma_N$, which for exponents of 0.366 and 0.348 is close to one. Solving for $N$,

$$
N^\star(C) = G_{\mathrm H} \left(\frac{C}{6}\right)^{a_N}, \qquad a_N = \frac{\gamma_D}{\gamma_N + \gamma_D},
$$

with $D^\star = C/(6N^\star)$ and $G_{\mathrm H} = (\gamma_N c_N / \gamma_D c_D)^{1/(\gamma_N + \gamma_D)}$. This is Hoffmann et al.’s closed form, $G={\left(\frac{\alpha A}{\beta B}\right)}^{\frac{1}{\alpha+\beta}}$, $a=\frac{\beta}{\alpha+\beta}$, and $b=\frac{\alpha}{\alpha+\beta}$ [Hoffmann et al. 2022, Section 3.3 Approach 3: Fitting a parametric loss function, ‘Efficient frontier’] in their symbols. With the refitted values, $a_N = 0.513$: ten times the compute buys 3.3 times the parameters and 3.1 times the tokens, and the ratio of tokens to parameters falls slowly. The share of extra compute that goes to the model is set by the exponent of the *data*: the faster the loss falls with data, the more compute is given to parameters. Substituting the optimum back gives the best loss as a power law in compute, with exponent $\gamma_N\gamma_D/(\gamma_N + \gamma_D) = 0.178$.

**To remember.** At the optimum the two deficits stand in the ratio of their exponents, and the exponent of the data decides how fast the model grows with compute.

### A test at full scale

Hoffmann et al. tested the prediction with one large run. Gopher, an earlier model of their team, had 280 Billion parameters and 300 Billion training tokens [Hoffmann et al. 2022, Table 1], at a compute of $5.76\times 10^{23}$ [Hoffmann et al. 2022, Figure 2] operations. They predicted that the best model for this compute would have a quarter of Gopher’s parameters and read four times as many tokens, and they tested this with Chinchilla, a model of 70B parameters trained on 1.4 trillion tokens. Chinchilla performed better than the much larger Gopher [Hoffmann et al. 2022, Section 1 Introduction]. By $6ND$ the two runs used similar compute. Gopher’s stated compute of $5.76 \times 10^{23}$ is 14% higher than its $6ND$, and Hoffmann et al.’s own count, $6.3\times 10^{23}$ [Hoffmann et al. 2022, Appendix F FLOPs computation], is 25% higher. The reason is not known, since the original report’s method of counting was not read. For models of up to 6.8 billion parameters, Hoffmann et al. report only a very small difference in compute [Hoffmann et al. 2022, Appendix F FLOPs computation] between a full count and $6ND$, at most 10%. The table and Figure 1 divide the stated compute by $6N$ and therefore give a model of Gopher’s size 343 billion tokens, not its 300 billion.

> **Calculation.** Compute of the two models: Gopher: 6 × 280 billion × 300 billion = 5.0 × 10²³; Chinchilla: 6 × 70 billion × 1.4 trillion = 5.9 × 10²³

> **Calculation.** Gopher at its stated compute: 5.76 × 10²³ ÷ 5.04 × 10²³ = 1.14; Hoffmann et al.’s count: 6.3 × 10²³ ÷ 5.04 × 10²³ = 1.25; Tokens: 5.76 × 10²³ ÷ (6 × 280 billion) = 343 billion

The test confirms the direction of the advice, a smaller model trained much longer, and not the exact ratio, since one pair of runs cannot locate a flat minimum. It also changed more than the split. Chinchilla was trained with a different optimiser, AdamW in place of Adam, because it lowered the language-modelling loss and gave better results on downstream tasks after fine-tuning [Hoffmann et al. 2022, Section 4.1 Model and training details], and with a slightly modified tokeniser. Part of its lead may therefore come from these changes.

**To remember.** One large run can confirm the direction of a scaling law, not its exact optimum, and it confirms it only as far as nothing else was changed.

### The cost of a wrong size

The minimum of the sum is flat, as the table above shows. By the refitted law, a model 1.5 times larger or 1.5 times smaller than the best size, trained on the tokens that the same compute allows, wastes about 6% of the compute: the best split would reach the same loss with the remaining 94%. Half the best size wastes about 16%, and so does twice the best size. In training, the two directions therefore cost the same, but afterwards they differ, because the larger model costs more for every token it generates (§4). Gopher, about four times the best size, reached a loss that the best split reaches with about half of its compute.

> **Calculation.** The cost of half and of twice the best size: Sum of the deficits: best 0.15724, half 0.16205, twice 0.16209; Half: 0.16205 ÷ 0.15724 = 1.0306; The deficits at the best split fall with compute to the power 0.178: 1.0306 to the power 1 ÷ 0.178 = 1.1841; 1 − 1 ÷ 1.1841 = 15.6%, and 15.7% for twice the size

**To remember.** Aim for a size within a factor of 1.5 of the best one, which by this law wastes at most about 6% of the compute. When in doubt between two such sizes, the smaller one is cheaper to serve.

### Why two studies disagreed

Two careful studies gave different answers. Kaplan et al. found that the best model size follows a power law in the compute very closely, $N\propto C_{\rm min}^{0.73}$ [Kaplan et al. 2020, Section 6.1 Optimal Performance and Allocations]. Hoffmann et al. found instead that the parameters and the training tokens should grow by the same factor [Hoffmann et al. 2022, Section 1 Introduction]. For ten times the compute, the first rule gives about five times the parameters and the second about three.

> **Calculation.** Ten times the compute: Kaplan et al.: 10 to the power 0.73 = 5.4 times the parameters; Hoffmann et al.: 10 to the power 0.5 = 3.2 times the parameters and the tokens

The cause lay in the small models. Pearce and Song trace much of the disagreement to the combination of two features of Kaplan et al.’s study: the parameters were counted without the embeddings, and the analysis was made on small models [Pearce and Song 2024, Abstract]. In a small model the embeddings, the table of vectors for the tokens, are a large share of all parameters, so leaving them out changes the size axis most where Kaplan et al. had most of their runs. Porian et al. also name the counting of the last layer’s cost, the length of the warmup, and the tuning of the small models (box below) (Porian et al. 2024).

**To remember.** A scaling law inherits how its runs counted parameters and how its small models were tuned. Count all parameters and all compute, and tune each size, before trusting an exponent.

The steps between the two studies, and the ratio in other models

Kaplan et al. concluded that compute is used most efficiently by a very large model that reads comparatively little data and is stopped well before it has converged [Kaplan et al. 2020, Abstract]. Hoffmann et al. state this rule in numbers: ten times the compute should go into $5.5\times$ the parameters but only 1.8 $\times$ the tokens [Hoffmann et al. 2022, Section 1 Introduction].

Porian et al. reproduced Kaplan’s result and removed the difference step by step. They name three causes: the compute of the last layer, the length of the warmup, and a tuning of the optimiser that depends on scale [Porian et al. 2024, Abstract]. They started from the exponent that Kaplan et al. had obtained before adjusting it to 0.73 for the batch size of the small models, which was 0.88 [Porian et al. 2024, Table 1]. On one data set it fell from 0.835 in their reproduction [Porian et al. 2024, Table 1] to 0.497 with all three corrected [Porian et al. 2024, Table 1], close to one half.

The ratio of twenty belongs to one data set and one way of counting. DeepSeek applied one fitting procedure to three data sets, with the size of a model measured in operations per token, without the embeddings, and not in parameters [DeepSeek-AI et al. 2024c, Section 3 Scaling Laws]. It found exponents for the model of 0.450 on early data, 0.524 on cleaner data, and 0.578 on OpenWebText2 [DeepSeek-AI et al. 2024c, Table 4], and concluded that additional compute should go into a larger model to a greater extent when the data are of higher quality [DeepSeek-AI et al. 2024c, Section 3 Scaling Laws]. Teams that train mixtures of experts, in which only some parameters work on each token (§5), report other values in tokens per active parameter. The Marin team found that its mixtures of experts reached the compute optimum at about 60 tokens per active parameter [Architecture Decisions for Marin 535B-A23B, Sizing the model], and Microsoft AI describes 100-200 tokens per active parameter as near the Chinchilla optimal region [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.2.1 Scaling Ladder] for its ablations.

**To remember.** Treat twenty tokens per parameter as a property of one data set and one dense model, and measure the ratio for your own.

#### Laws in which size and data interact (research level)

In the formula above, the benefit of more data does not depend on the size of the model. Videau et al. test this assumption and note that in every additive law, $L=f(N)+g(D)+E$, the mixed derivative $\partial^{2}L/\partial N\partial D$ is zero everywhere [Videau et al. 2026, Section 2 The loss surface couples model size and data], whereas the corresponding quantity measured on their runs is not zero. Their law, called Skaling, raises the sum of the two deficits to a power, $L(N,D)=\left(\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}\right)^{k}+E$ [Videau et al. 2026, Section 3.1 The Skaling form], and on two sets of runs the fitted exponent is below one, $k\approx 0.31$ – $0.45$ [Videau et al. 2026, Section 4.2 Results, ‘Stable coupling’], where an exponent of one would be the additive law. Farseer, from about 1,000 runs, lets the exponent of the data depend on the size, and its best ratio of tokens to parameters rises steadily with the compute budget and hence with the best model size [Li et al. 2025h, Section 5.3 Application Comparison: Optimal Computing Resource Allocation].

The two laws disagree on that direction. Fitted to Farseer’s own runs, Skaling’s exponents give a best ratio $D^{\star}/N^{\star}$ that falls as compute grows [Videau et al. 2026, Section 4.2 Results, ‘Allocation direction’], and its authors attribute the direction of the trend to the data set and do not regard it as a general property of laws of this form [Videau et al. 2026, Section 4.2 Results, ‘Allocation direction’], since on their own runs the formula for the optimum gives a ratio that rises with compute [Videau et al. 2026, Section 4.2 Results, ‘Allocation direction’]. Hoffmann et al. had already seen that very small models, when their trend is extended, do not give the same forecast as larger ones [Hoffmann et al. 2022, Appendix E Curvature of the FLOP-loss frontier]. All these laws fit the measured runs well and disagree far beyond them, where a team needs them most.

**To remember.** Laws that fit the same runs equally well can disagree on whether the best ratio rises or falls with compute. Only runs at the budget in question settle it.

## 2. Fitting a law and forecasting a run

**In short.** The best model size is measured by training several sizes at each of several compute budgets, finding the best size at each, and drawing a straight line through these points on logarithmic axes. Llama 3 extended such a line 3,800 times. A second method fits the formula of §1 to all runs at once, and its best-known published fit turned out to be wrong. Fits that describe the small runs equally well can disagree by several times at the scale of the main run, so a fit has to be reported with its spread. Recent forecasts of the final loss came within about 1% at 300 times the largest fitted run, after one recipe had failed. Because the loss sits close to its floor, an error of 1% in the loss corresponds to a large error in compute: a factor of about 1.4 on the law of the Marin team, and of about 1.9 on the refitted law of §1.

The formula of §1 has five constants, and they have to be measured. A team cannot read them from another team’s paper, because they depend on the data, the tokeniser, and the recipe (§1). It fits them to its own small runs and extends the result to the main run.

### Runs at equal compute

The most direct measurement fixes a compute budget, trains several model sizes with exactly that compute, and finds the size with the lowest loss. The curve of loss against size at one budget is an IsoFLOP profile. Its minimum is the best size for that budget. Repeating this at several budgets and drawing a straight line through the minima on logarithmic axes gives the best size as a power law in compute, which can be extended to the budget of the main run.

Hoffmann et al. worked with nine fixed compute budgets [Hoffmann et al. 2022, Section 3.2 Approach 2: IsoFLOP profiles]. At each of them, they fitted a parabola to the losses and read the best size from its minimum [Hoffmann et al. 2022, Section 3.2 Approach 2: IsoFLOP profiles]. The parabola is fitted to the loss against the logarithm of the size, and its lowest point estimates the best size even when no run lies exactly there. The line through these points gave the best size growing with compute to the power 0.49 (Hoffmann et al. 2022).

Llama 3 followed the same procedure. Its team trained models of 40M to 16B parameters [Grattafiori et al. 2024, Section 3.2 Model Architecture, ‘3.2.1 Scaling Laws’], described the losses at each budget by a polynomial of second degree, whose minimum marks the best size [Grattafiori et al. 2024, Section 3.2 Model Architecture, ‘3.2.1 Scaling Laws’], and then drew a power law through the minima. Extended to $3.8 \times 10^{25}$ operations, it recommended 402 billion parameters on 16.55 trillion tokens (Introduction). The constants printed in the report do not reproduce this recommendation (box below).

The procedure assumes that the line through the minima stays straight beyond the largest budget, which nothing in the measured range can confirm. Figure 2 repeats the procedure on runs drawn from a known law with random noise added. As long as the line stays straight, noise shifts the planned size by a hundred billion parameters or more and still wastes little compute, because the minimum is flat. If the true relation bends beyond the fitted runs, the runs give almost no sign of it, and in our construction all of 2,000 plans are too large, with a median of 598 billion parameters against a true best size of 415 billion. The median plan wastes about 5% of the compute.

**Figure 2.** A scaling study and its extension, on invented runs. The first panel shows the loss of seven model sizes at each of ten budgets, with the fitted parabolas and their minima (open circles). The second shows these minima against compute, the fitted line extended to 3.8 × 10²⁵ operations, and the true best size (dashed). *Try:* draw new noise several times and compare the planned size with the wasted compute. Then select the relation that bends: the runs barely change, and the plan misses. *Simplified:* the runs follow the refit of §1, every run is perfectly tuned, and the noise and the bend are our choices.

**To remember.** Measure the best size at several budgets and draw a line through the minima. A clean line shows that the measurements agree, not that the line continues beyond them.

### How a fit can be wrong

Hoffmann et al. also fitted the formula of §1 directly to all runs. Its published constants disagreed with their other two methods (box below). Besiroglu et al. reconstructed the data, which had not been released, from a figure of the paper and refitted them. They found that the published values contradict the results of the other two methods, do not fit the reconstructed data, and come with confidence intervals too narrow to be plausible [Besiroglu et al. 2024, Abstract]. The optimiser of the fit had stopped too early, which the original authors confirmed, and the printed constants were rounded too strongly (box below). The published values implied approximately 70 tokens per parameter [Besiroglu et al. 2024, Hoffmann et al.’s Approach 3 scaling policy is inconsistent with Chinchilla and our estim…], whereas the refit puts the optimum at around 20 [Besiroglu et al. 2024, Hoffmann et al.’s Approach 3 scaling policy is inconsistent with Chinchilla and our estim…].

The problem is not limited to one paper. Li et al. surveyed more than 50 studies and found that most of them report no meaningful validation of their scaling law [Li et al. 2025f, Section 6 How are we optimizing the fit?, ‘Validating the Scaling Law’]. Even a fit that converges fully is not unique. Mlodozeniec et al. find on four published sets of runs that fits can all come within $1\%$ of the lowest fitting loss found and still differ by $3\times$ to $9\times$ in the compute efficiency that they predict at $300\times$ the largest training compute [Mlodozeniec and Frei 2026, Section 1 Introduction], a range that their search underestimates, and conclude that a forecast at larger scale should take all such nearly equal fits into account and not rest on one chosen arbitrarily [Mlodozeniec and Frei 2026, Section 1 Introduction]. The spread of a fit can be estimated with the bootstrap: the fit is repeated on many resamples of the runs, and the range of its predictions is reported with it.

**To remember.** Report every extrapolated number with its spread over resampled or nearly equal fits, and state how the fit was validated. A good fit inside the range does not certify the extension.

The printed law of Llama 3

The report gives the fitted law with rounded constants, $(\alpha,A)=(0.53,0.29)$ [Grattafiori et al. 2024, Section 3.2 Model Architecture, ‘3.2.1 Scaling Laws’], for the best number of tokens. These printed constants give 10.5 trillion tokens at the main budget, and at most 14.3 trillion within their rounding, not 16.55. The recommendation itself does not satisfy $6ND$ either, whereas the model that was trained does. The report does not say how the compute was counted, so the source of the difference is unknown.

> **Calculation.** Llama 3 and 6ND: Recommended: 6 × 402 billion × 16.55 trillion = 4.0 × 10²⁵, 5% above the budget; Trained: 6 × 405 billion × 15.6 trillion = 3.8 × 10²⁵

**To remember.** Publish the constants of a fitted law with enough digits, and the rule by which compute was counted, so that others can reproduce the recommendation.

Fitting the formula directly, and the intervals of the original fit

The third method of Hoffmann et al. fits all five constants to all runs at once. They minimise, with L-BFGS, a Huber loss between the logarithms of the predicted and the observed loss [Hoffmann et al. 2022, Section 3.3 Approach 3: Fitting a parametric loss function, ‘Model fitting’], where the Huber loss counts small residuals quadratically and large ones only linearly, so that a few poor runs pull the fit less. Because the problem has several local minima, they start the fit from a grid of initial values and keep the best result [Hoffmann et al. 2022, Section 3.3 Approach 3: Fitting a parametric loss function, ‘Model fitting’]. The method uses every run, but runs far from the best split, very short or very long, pull on the same constants that set the optimum. It gave $a=0.46$ and $b=0.54$ [Hoffmann et al. 2022, Section 3.3 Approach 3: Fitting a parametric loss function, ‘Efficient frontier’] and put the best size for Gopher’s compute at 40B parameters [Hoffmann et al. 2022, Figure 4], while the team trained 70B.

Two causes explain the difference. The optimiser of the fit stopped too early. Hoffmann et al. have confirmed the reason: they had averaged the Huber loss over the data points and not summed it, and this, together with a high loss scale in the optimiser, ended the minimisation too soon [Besiroglu et al. 2024, Our estimates fit the data better compared to the reported and non-rounded values]. The printed constants were also rounded: the exponent of the data appears as 0.28, whereas the unrounded value was 0.2849, and the rounded exponent makes the deficit of the data about 13% too high at a typical $10^{11}$ tokens [Besiroglu et al. 2024, Our estimates fit the data better compared to the reported and non-rounded values].

The confidence intervals of the original fit were also too narrow. Hoffmann et al. reported an interval from $0.454$ to $0.455$ [Besiroglu et al. 2024, Hoffmann et al. report implausibly narrow confidence intervals] for $a$, the exponent with which the best size grows with compute, whereas the refit gives a standard error of 0.018 [Besiroglu et al. 2024, Hoffmann et al. report implausibly narrow confidence intervals]. Since standard errors shrink with the square root of the number of runs, an interval that narrow would need $50^{2}$, or $2500$, times as many [Besiroglu et al. 2024, Hoffmann et al. report implausibly narrow confidence intervals] runs. With its own uncertainty, the refit allows any ratio between 4 and 40 tokens per parameter for models trained with $10^{26}$ operations or more [Besiroglu et al. 2024, Discussion], a factor of ten exactly where a team needs the ratio.

**To remember.** A confidence interval much narrower than the number of runs allows indicates an error in the fit, not a precise result.

### Forecasts tested on larger runs

A forecast is tested when a team fits a law to small runs, states the expected final loss of a larger run, and compares it with the result. Few such tests were published before 2026. The table lists the three best documented, all made by the teams that also trained the models.

| Run                              | Compute       | Largest run in the fit                                                                                                   | Result against the forecast                                                                                                    |
|:---------------------------------|:--------------|:-------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------|
| Delphi, first recipe             | $10^{22}$       | $3 \times 10^{20}$                                                                                                                  | missed by 2.5% [Scaling Laws That Extrapolate 300× past the Fit, Delphi attempt 1: How can scaling laws go wrong?]             |
| Delphi, first recipe             | $10^{23}$       | $3 \times 10^{20}$                                                                                                                  | diverged [Scaling Laws That Extrapolate 300× past the Fit, Delphi attempt 1: How can scaling laws go wrong?]                   |
| Delphi, second recipe            | $10^{23}$       | $3 \times 10^{20}$                                                                                                                  | +0.2% [Scaling Laws That Extrapolate 300× past the Fit, Delphi attempt 2 forecasts 1e23 to within 0.2%]                        |
| Marin 129B, a mixture of experts | about $10^{23}$ | $3 \times 10^{20}$, 333 times smaller [Experiment: 1e23 MoE Run (marin-community/marin \#4697), Comment (ClassicLarry, 2026-05-20)] | 2.234 against 2.252 [Experiment: 1e23 MoE Run (marin-community/marin \#4697), Comment (ClassicLarry, 2026-05-20)], 0.8% better |
| Beam 2.0                         | about $7 \times 10^{24}$ | about $2 \times 10^{22}$                                                                                                            | 0.3823 against 0.3784 bits per byte [Reflection 2026, Beam 2.0 post, Perplexity evaluation methodology], 1.0% worse            |

Delphi is a suite of dense models of the Marin project. Its first recipe produced a law that fitted the small runs cleanly and then failed at 30 and 300 times their compute. The author regards the learning rate as the probable main cause [Scaling Laws That Extrapolate 300× past the Fit, Delphi attempt 2: How do you fix a broken scaling suite?]: the longest runs used large batches and learning rates too high for their length. With a corrected rule for the learning rate, the same small budgets forecast the run at $10^{23}$ operations within 0.2%, and the author calls this forecast pre-registered [Scaling Laws That Extrapolate 300× past the Fit, ¶1]. Reflection’s forecast for Beam 2.0 was fitted to the smaller scaling-ladder tiers (T1–T3) [Reflection 2026, Beam 2.0 post, Perplexity evaluation methodology] and missed by about 1% over a factor of 361 in compute, measured in bits per byte (see Lecture 2.3, Background). The compute of Beam 2.0 and of its largest fitted run in the table are our estimates from $6ND$. Reflection’s post does not say when the forecast was fixed.

A law therefore describes a recipe, including its rules for changing the learning rate and batch size with size and length (see Lecture 3.6 §3), and a clean fit does not show that those rules hold further out.

**To remember.** Test the recipe, not only the fit: run at least one model well beyond the fitted range before relying on the forecast.

### From an error in loss to compute

A forecast that misses by 1% appears precise, but its error has to be judged in compute. Lecture 2.3 (Background) explains how a law converts a difference in loss into compute, and the same method applies to the error of a forecast. The Marin team writes the law of its later baseline, from May 2026, as L(C) = 1.6 + A·C^−0.0941 [Architecture Decisions for Marin 535B-A23B, Component decisions], with a floor of 1.6 and an exponent of 0.0941. Doubling the compute then removes only about 6% of the reducible loss.

The forecast for the 129B run was 2.252, and the run ended at 2.234. Above the floor, these are 0.652 and 0.634, a ratio of 1.028. To lower the reducible loss by that ratio, the law requires the compute to grow by 1.028 to the power $1/0.0941$, which is 1.35. The run thus did as well as the law expects from 35% more compute. In the same way, 1% of a loss of 2.234 is worth a factor of 1.44 in compute. On the refitted law of §1, whose exponent for compute is 0.178 (box in §1), 1% of the loss at the best split of Gopher’s compute is worth a factor of 1.94. The factor depends on the law, the floor, and the loss at which it is read.

> **Calculation.** The error of one forecast in compute: Part above the floor: 2.252 − 1.6 = 0.652, and 2.234 − 1.6 = 0.634; 0.652 ÷ 0.634 = 1.028; 1.028 to the power 1 ÷ 0.0941 = 1.35

> **Calculation.** One per cent of the loss: 0.01 × 2.234 = 0.022, which is 3.5% of 0.634; 1.035 to the power 1 ÷ 0.0941 = 1.44; With a floor of 1.5: 1.38

> **Calculation.** One per cent on the refitted law: Best loss at Gopher’s compute: 1.817 + 0.157 = 1.974; 0.01 × 1.974 = 0.020, which is 12.6% of 0.157; 1.126 to the power 1 ÷ 0.178 = 1.94

**To remember.** State the error of a forecast in compute as well as in loss, together with the law and the floor used for the conversion, because the same 1% is worth 1.4 times the compute on one law and almost twice on another.

Further forecasts

Several reports say only that a forecast held. The Marin team reports two runs of mixtures of experts, the 129B model and a 67B model, which both ended within 1 percent of the loss set as their target [Architecture Decisions for Marin 535B-A23B, Building on prior runs], and a forecast for a 535B model, fitted to four runs between $5\times 10^{19}$ and $9\times 10^{21}$ operations and extended by a factor of 300 to the main run at $2.7\times 10^{24}$ [Architecture Decisions for Marin 535B-A23B, Sizing the scaling ladder], whose result was not yet published in the text read. Microsoft AI writes that its ladder gave an accurate forecast of MAI-Base-2 [Frontier Pre-training at Microsoft AI, ¶18], and Reflection that Beam Base performed as predicted [Team et al. 2026c, Section 2.1 Recipe, ‘Scaling Laws’], each in a figure without a number for the error.

The method of fitting matters as much as the runs. Two weeks into the 129B run, a member of the team registered a second forecast, for the 1e23: 2.295 [Experiment: 1e23 MoE Run (marin-community/marin \#4697), Comment (Helw150, 2026-04-24)], from another method. The run ended 2.7% below it, so the two methods differed by more than the first one missed.

The floor used in a conversion is itself a fitted estimate. For the 129B run the team had assumed 1.6 [Experiment: 1e23 MoE Run (marin-community/marin \#4697), Comment (ClassicLarry, 2026-05-20)], the value that the team later called, for its law of May, an initial estimate, set too high [Architecture Decisions for Marin 535B-A23B, Sizing the scaling ladder]. With a floor of 1.5, the same 1% is a factor of 1.38. Delphi’s own bootstrap interval grew from ±0.5% at $10^{21}$ operations to ±4% at $10^{23}$ [Scaling Laws That Extrapolate 300× past the Fit, Seed spread is 10× tighter than the forecast CI], which on the Marin team’s conversion, borrowed here for scale only, is a factor of about four in compute, so its error of 0.2% was smaller than the method led one to expect.

**To remember.** A statement that a forecast held, without the error and the date of the forecast, cannot be used as a test.

#### The cost of a scaling study (research level)

A scaling study is itself an experiment with a budget, and much of it goes into tuning. Porian et al. observed that their search for hyperparameters cost about as much as an experiment that fits a scaling law [Porian et al. 2024, Section 1 Introduction, ‘Our contribution’]. Lourie et al. report for models of 4M to 34M parameters that no scaling law can be seen when four configurations are tried at each size [Lourie et al. 2026, Section 3.2 The Importance of Hyperparameter Tuning], and that of the numbers tested, only 256 gave an accurate law [Lourie et al. 2026, Section 3.2 The Importance of Hyperparameter Tuning]. Several methods try to spend less. SL² starts from the observation that the fit of a law for planning a training run of several million dollars can cost millions itself [Li et al. 2026f, Abstract], and chooses the next run by how much it narrows the extrapolation. With a tenth of the full cost, it is at least as good as every competing method on all tasks [Li et al. 2026f, Section 5.2 Results Analysis, ‘Overall trends’] of its benchmark. These methods were tested on existing sets of runs, not on a new main run.

**To remember.** Budget the tuning of the small runs as part of the scaling study, because an untuned set of runs can show no law at all.

#### Comparing models by their loss (research level)

Losses of models with different tokenisers cannot be compared per token. Reflection therefore reports the validation loss of base models in bits per byte, measured on three held-out data sets, which makes models with different tokenisers comparable [Reflection 2026, Beam 2.0 post, Key takeaways]. Even in this unit, the tokeniser itself influences the value (see Lecture 2.4 §6). The ranking still depended on how the documents were formatted: when code was scored with its file names and neighbouring files, Beam 2.0 Base came first, whereas on raw files Amazon Ergo did [Reflection 2026, Beam 2.0 post, Formatting bias]. The authors kept raw files, each scored alone, for their main private evaluation on code [Reflection 2026, Beam 2.0 post, Formatting bias], the setting in which their own model does not lead, and ask for an independent procedure by which all models are evaluated on one common held-out data set [Reflection 2026, Beam 2.0 post, The path ahead].

**To remember.** A comparison of losses across laboratories holds only for one format of the held-out data, and cannot be checked when the data are private.

## 3. Forecasting benchmark scores

**In short.** A team wants to know what the large model will be able to do, and the loss does not say this directly. Scores on benchmarks stay near chance in small models and then rise steeply, so a straight line through small runs cannot predict them. The usual remedy has two steps: forecast a smooth quantity, the probability that the model gives to the correct answer, and convert it into accuracy with a curve fitted on larger models. Llama 3 forecast one benchmark this way. For single tasks, errors of a few points are good, and in one re-examination only about two tasks in five improved predictably at all.

A forecast of the loss tells a team how good the model will be at predicting the next token. Decisions about a release depend on scores on benchmarks: answering questions, solving problems, writing code.

### Loss and accuracy

The loss changes smoothly with scale because it averages a probability over every token. A multiple-choice question counts as solved only when the correct answer receives a higher probability than every other answer. A small model may raise the probability of the correct answer steadily without ranking it first, so its accuracy stays at the level of chance. Once the correct answer is ranked first more often, accuracy rises steeply, and near the maximum it flattens. On logarithmic axes the result is an S-shaped curve, not a straight line, and the small runs often lie entirely in its flat lower part, where there is no trend to extend.

**To remember.** Expect accuracy to stay at chance while the loss falls. A small model at chance gives no trend from which to forecast a score.

### Forecasts in two steps

The usual remedy is a quantity that changes smoothly at every scale and is closely tied to the score: the probability that the model assigns to the correct answer. Usually its negative logarithm is taken for each question and then averaged over the benchmark. This average is forecast from compute in a first step, like the loss. A second step converts it into accuracy with a sigmoid, an S-shaped curve.

Llama 3 used exactly these two steps. The team first related training compute to the negative log-likelihood that compute-optimal models reach on downstream tasks [Grattafiori et al. 2024, Section 3.2 Model Architecture, ‘3.2.1 Scaling Laws’], using only the models of the scaling study, trained on the data mixture of the report with at most $10^{22}$ operations [Grattafiori et al. 2024, Section 3.2 Model Architecture, ‘3.2.1 Scaling Laws’]. The second step fitted the sigmoid to these small models and to the older and larger Llama 2 models, which supplied the upper part of the curve that the small runs could not reach. On one benchmark of school-level science questions, ARC Challenge, the team judged this extrapolation over four orders of magnitude quite accurate, since it put the final score of its largest model only slightly too low [Grattafiori et al. 2024, Section 3.2 Model Architecture, ‘3.2.1 Scaling Laws’]. The report shows this for one benchmark, in a figure, without a number for the error.

Bhagia et al. measured the error of the method more systematically. With small models that took only 1% of the compute of the target models [Bhagia et al. 2024, Abstract], they forecast two models of 7B and 13B parameters and came within 2 points of the measured accuracy on four tasks [Bhagia et al. 2024, Section 1 Introduction]. Over all eight tasks, the error was larger, on average 3.8 points for the 7B model and 4.2 points for the 13B model [Bhagia et al. 2024, Section 3.3 Chaining the two steps, ‘Results preview’]. The targets belonged to the authors’ own family of models.

**To remember.** Forecast a smooth quantity, the probability of the correct answer, before converting it into a score, and expect errors of a few points on single tasks.

### When a task cannot be forecast

A score need not improve smoothly while the loss does. Lourie et al. re-examined a published set of 46 tasks and found that only 18 of them, or 39%, improved smoothly and predictably [Lourie et al. 2025, Figure 1] as the loss fell. The others fell, rose and fell, were noisy, showed no trend, or jumped along an S-shaped curve that is difficult to extrapolate [Lourie et al. 2025, Figure 2]. The choice of held-out data also matters: a trend can reverse when the perplexity is measured on another validation set [Lourie et al. 2025, Section 1 Introduction], so that one corpus appears better than another under one validation set and worse under a second.

**To remember.** Before extending a forecast for a task, check on the small models that its score improves smoothly with compute, and check the main conclusions on more than one validation set.

How accurate published forecasts were

The reported errors give a rough calibration, and all come from the authors’ own small models and targets. Gadre et al. forecast the loss of a 1.4B model trained on 900B tokens to within 0.7% relative error [Gadre et al. 2024, Section 4 Results: Reliable extrapolation, ‘Over-trained performance is predictable’], and the average top-1 error over 17 tasks of a 6.9B model trained on 138B tokens to within a relative error of $0.05\%$, and that of a 1.4B model trained on 900B RedPajama tokens to within $3.6\%$ [Gadre et al. 2024, Section 4 Results: Reliable extrapolation, ‘Average top-1 error is predictable’]. They add that forecasts for single tasks are much noisier [Gadre et al. 2024, Section 4 Results: Reliable extrapolation, ‘Average top-1 error is predictable’], and that without the largest of their small models the error for the 6.9B model rises from 0.05% to 10.64% [Gadre et al. 2024, Section 4 Results: Reliable extrapolation, ‘Average top-1 error is predictable’]. Krajewski et al. (2025) fitted a power law directly to the logarithm of the accuracy, at a fixed ratio of tokens to parameters and without the runs that scored less than 5 percentage points above chance [Krajewski et al. 2025, Section 4.1 Extrapolating the Fit Results]. They found that this extrapolates better than the earlier method in two stages, in which errors tend to compound [Krajewski et al. 2025, Abstract], but tested it only on runs with at most $6.7$ times the training budget [Krajewski et al. 2025, Section 4.1 Extrapolating the Fit Results] of the fitted ones.

Any forecast is limited by the variation of the target itself. Heineman et al. suspect that the true error of a forecast cannot be smaller than the noise of its target model [Heineman et al. 2025, Figure 1]. A score that varies by more than a point between the last checkpoints of one run cannot be forecast more precisely than that.

Loss and scores can also disagree about a change to the model. The Qwen team reports that a change can improve the loss without the accuracy on downstream tasks, or the accuracy but hardly the loss [Qiu et al. 2026c, Section 1 Introduction, ‘Evaluation’]. A change that lowers the loss is therefore a good first sign, and the benchmarks remain a separate test.

**To remember.** Judge a published forecast of a score by the distance of its extension and by whether its target came from the authors’ own family of models.

#### Loss and capability after reinforcement learning (research level)

The forecasts above concern the model at the end of pretraining. Later training with reinforcement learning “can greatly increase what a model can do without changing its pretraining loss” [Kaplan 2026 (Anthropic), measuring capabilities, Disadvantage 1: Loss only includes pretraining progress], in the words of Jared Kaplan of Anthropic, who compared published losses of OpenAI models with an index of capability that combines many benchmarks. GPT-4.5 had the lower loss, about 0.876 against o3’s 0.902, but its index was only 137 [Kaplan 2026 (Anthropic), measuring capabilities, Disadvantage 1: Loss only includes pretraining progress], against 149 for o3. The index is Anthropic’s internal measure and cannot be checked from outside. For models released in 2026, the index rises as the loss falls, but the relation has not been stable over time [Kaplan 2026 (Anthropic), measuring capabilities, Disadvantage 1: Loss only includes pretraining progress]. A scaling law for the loss forecasts the pretrained model, not the product that is released.

**To remember.** Use a forecast of pretraining loss for the base model only. The capability after reinforcement learning needs its own evidence.

#### Laws from public models (research level)

Ruan et al. avoid training altogether. Their observational scaling law is fitted to about 100 publicly available models [Ruan et al. 2024, Abstract], using a few combinations of benchmark scores in place of compute as the measure of scale. They report that models scoring only slightly above chance are often enough to forecast accurately where performance passes from near-random to high [Ruan et al. 2024, Section 4.1 Predictability of “Emergent” Capabilities]. The method compares existing models and does not replace a team’s own small runs: for optimising the settings of pretraining, the authors regard the high cost of compute scaling laws as unavoidable [Ruan et al. 2024, Section 1 Introduction].

**To remember.** Laws fitted across public models can forecast capabilities of existing families, but not the effect of a team’s own choices in pretraining.

## 4. Models that will answer many requests

**In short.** The best split of §1 minimises the cost of training alone. A model that will answer many requests also costs compute for every token it generates, in proportion to its size. Counting both moves the best choice to a smaller model trained on more tokens. The change is negligible when the model will generate far fewer tokens than it was trained on, and large when it will generate more: for a model of Chinchilla’s quality that serves ten trillion tokens, half the size and nearly three times the tokens save about 29% of the compute over its life. Models for heavy use are therefore trained at hundreds of tokens per parameter, where the law is less tested.

Lecture 0.1 §5 showed that a model in heavy use can consume as much compute in serving as in training within months. A team that knows this before training will choose the size differently.

### Compute over the lifetime

Generating a token with a model of $N$ parameters costs about $2N$ operations, against $6N$ for training on a token (see Lecture 1.1 §1). Sardana et al. add both: a model trained on $D_{\mathrm{tr}}$ tokens that will process $D_{\mathrm{inf}}$ tokens over its life costs about $6ND_{\mathrm{tr}} + 2ND_{\mathrm{inf}}$ operations, with $6N$ for each token of training and $2N$ for each token of inference [Sardana et al. 2023, Section 2 Computational Optimality]. They then fix the quality and minimise the total cost. Training cost grows with the size and with the tokens, whereas serving cost grows with the size only. The more tokens a model will serve, the more it pays to shrink the model and recover the lost quality with more training tokens.

The choice has to be made before training, and it rests on a forecast of demand: the analysis assumes that a developer can estimate the demand for inference before training starts [Sardana et al. 2023, Section 2 Computational Optimality].

**To remember.** For a model that will be served, minimise the compute of training and serving together. Serving grows with the size alone, so heavy use favours a smaller model trained longer.

### How far the best size moves

The size of the change depends on how the tokens served compare with the tokens of training.

The calculation with the refitted law of §1 starts from the quality of the best model for Gopher’s compute, 72 billion parameters on 1.33 trillion tokens. For each demand, every smaller size receives the tokens it needs to reach the same loss, and the size with the lowest total compute is chosen. At 10 trillion served tokens the best model has 34 billion parameters and 3.73 trillion tokens. Its training costs 32% more, and its total compute is 29% lower.

> **Calculation.** The best model for 10 trillion served tokens: Best split without serving: 6 × 72 billion × 1.33 trillion + 2 × 72 billion × 10 trillion = 2.02 × 10²⁴; Smaller model: 6 × 34 billion × 3.73 trillion + 2 × 34 billion × 10 trillion = 1.44 × 10²⁴; Saving: 29%; Training alone: 1.32 times as much

| Tokens served | Parameters | Training tokens | Tokens per parameter | Saving over the life |
|--------------:|-----------:|----------------:|---------------------:|---------------------:|
|   100 billion |        70B |           1.37T |                   20 |           under 0.1% |
|    1 trillion |        57B |           1.72T |                   30 |                 2.5% |
|   10 trillion |        34B |           3.73T |                  109 |                  29% |
|  100 trillion |        21B |           13.1T |                  623 |                  61% |

Teams accordingly train small models far past twenty tokens per parameter. The Llama 3 team states the practice: at the same inference budget, its smaller models surpass compute-optimal ones, thanks to much longer training [Grattafiori et al. 2024, Section 1 Introduction]. Olmo 3 7B was trained at about 850 tokens per parameter (see Lecture 2.3 §1). Microsoft AI reports that its main run typically goes far past the optimum, from 100-200 to 500-1,000 tokens per active parameter (§5), which gives a relatively compact model suited to heavy inference [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.2.1 Scaling Ladder].

**To remember.** Estimate the tokens that a model will serve before choosing its size. When they exceed the tokens of training several times, a model of half the compute-optimal size trained longer saves a large share of the total compute.

### Limits of long training

The calculation above assumes that the law still holds at a hundred or more tokens per parameter, far from the runs on which it was fitted. Sardana et al. trained small models to extreme lengths and found that the loss of a model with 150M parameters was still falling at 10,000 tokens per parameter [Sardana et al. 2023, Section 4 Results]. Training longer still helps. But it helps less than the law predicts. As they added longer runs to the fit, the curves of the law flattened [Sardana et al. 2023, Section 5 Parametric Fitting], which indicates that a law whose coefficients come only from runs at the usual ratios promises too much from additional data when training is very long [Sardana et al. 2023, Section 5 Parametric Fitting].

A law fitted near twenty tokens per parameter thus favours too small a model for heavy use. The table also counts an operation of serving at the same price as one of training (box below).

**To remember.** Fit the law on small runs at the ratio of tokens to parameters that is planned for the main run, because a law fitted near twenty overestimates the gain from long training.

Costs beyond operations

Generating one token at a time uses accelerators less efficiently than training, so an operation of serving costs more than an operation of training. Counted in operations alone, Sardana et al. find for high demand that a developer who expects $10^{13}$ tokens of inference from a model of 30B-Chinchilla quality can save 28% of all operations with a model of 13.6B parameters trained on 2.84 $\times$ the data [Sardana et al. 2023, Section 2 Computational Optimality]. They then priced the two phases with assumed rates of utilisation. For a demand of 2 trillion tokens, Chinchilla-70B uses only 1.3% more operations, serving included, than the model of the same quality that needs the fewest, but costs 36% more than the cheapest one [Sardana et al. 2023, Section 6 Estimating Real-World Cost Optimality], a difference that arises because an output token is computed at a utilisation 50 $\times$ lower than in training [Sardana et al. 2023, Section 6 Estimating Real-World Cost Optimality]. These utilisations are assumptions of their model, not measurements, and real values depend on the batch size, the hardware, and the serving system (Part 7).

**To remember.** Count serving at its real cost per operation, which is usually higher than that of training, so the best model for heavy use is smaller still than an operation count suggests.

#### Long training and later stages (research level)

A model is not served straight from pretraining. Springer et al. find that fine-tuning can become harder after long pretraining, which lowers the final performance [Springer et al. 2025, Abstract]: after instruction tuning, OLMo-1B pretrained on 3T tokens scored over 2% worse on several standard benchmarks than the version pretrained on 2.3T [Springer et al. 2025, Abstract]. If this holds more widely, the best ratio for the released model is lower than a calculation on pretraining loss suggests. The evidence is one paper, whose clearest case is a model of one billion parameters.

The price of long training in training compute is known only roughly. For ten times the compute-optimal ratio, the Marin team reports for its mixtures of experts a loss of compute efficiency by a factor of roughly 2 [Architecture Decisions for Marin 535B-A23B, Sizing the model]. For the dense Delphi models it comes out at roughly 6× the compute [Scaling Laws That Extrapolate 300× past the Fit, Quantifying the cost of leaving compute-optimal], an extension of a fit to runs that only reach 2× [Scaling Laws That Extrapolate 300× past the Fit, Quantifying the cost of leaving compute-optimal] the optimal ratio. The refitted law of §1 gives about 1.6. The three values come from different models, data, and fits, and cannot be compared directly.

**To remember.** Treat the published prices of long training as rough, and check heavily overtrained models for how well they can be fine-tuned.

## 5. Laws for other models and data

**In short.** The law of §1 assumes a dense model, in which every parameter works on every token, and data that are read once and are all of one kind. Many large runs break all three assumptions. In a mixture of experts only a share of the parameters works on each token, and one law for such models finds that, with a small share of active parameters, they reach a given loss with several times less compute than dense ones, and that the advantage grows with sparsity and with compute. Repeated tokens are worth less than new ones, which a law can include as an effective number of tokens. A model trained on text and pictures needs a law for each kind of data, because an average can hide a large difference.

The law of §1 was fitted to dense models trained on text that was read about once. Frontier runs often use mixtures of experts, repeat their scarcest sources, and include pictures. Each of these changes what the law counts.

### Mixtures of experts

In a mixture-of-experts layer, a router sends each token to a few of many small networks, the experts (see Lecture 3.3 §1). The model then has a large total number of parameters, of which only a share works on each token. The share of the experts that work on a token is the activation ratio. Compute per token follows the active parameters, while the capacity of the model follows, at least in part, the total.

Tian et al. summarise the advantage of such a design by its efficiency leverage, $EL(\mathcal{X}_{\text{MoE}}\mid\mathcal{X}_{\text{Dense}})=\frac{C_{\text{dense}}}{C_{\text{moe}}}$ [Tian et al. 2025, Section 1 Introduction]: the compute a dense model needs to reach a given loss divided by the compute the mixture of experts needs. From over 300 models they find that the leverage depends mainly on the activation ratio of the experts and on the total compute, with a predictable power law for each [Tian et al. 2025, Abstract]. It grows as the activation ratio falls and as the compute grows. They tested the law with a model of 17.5B total and 0.85B active parameters, trained on 1T tokens of high-quality data and compared with a dense model of 6.1B parameters [Tian et al. 2025, Section 1 Introduction], and report that the mixture of experts was more than 7 times as efficient [Tian et al. 2025, Section 1 Introduction]. The mixture of experts thus matched a dense model with about seven times as many active parameters on the same tokens.

> **Calculation.** Active parameters at equal loss: 6.1 billion ÷ 0.85 billion = 7.2

This is a single comparison, with 3.1% of the experts and about 5% of all parameters active. Such laws count operations, not the cost of moving tokens between accelerators, which a mixture of experts adds (see Lecture 4.4). Their small models reach tens of billions of parameters, while the designs they are meant to plan have hundreds of billions.

**To remember.** Count the active parameters for the compute of a mixture of experts, expect an advantage over a dense model that grows as the share of active parameters falls, and fit the law on runs of your own design.

### Repeated data, and several kinds of data

The law of §1 assumes that every training token is new. A repeated token is worth less than a new one, although up to 4 epochs [Muennighoff et al. 2023, Abstract] of the same data changed the loss only negligibly in one large study. A law can include repetition by an *effective* number of tokens, in which each further repetition counts for less (first box below). Lecture 2.3 §2 treats what a repeated token is worth and how many repetitions a source tolerates, and Lecture 2.3 §3 why the small runs of a study must repeat their data as often as the main run will.

A model trained on text and pictures has a separate loss for each kind of data. The losses need not move together, and their average can hide a large difference (second box below).

**To remember.** Fit a separate law for each kind of data, and let small runs repeat their data as the main run will, because an average over kinds of data and a count of tokens that ignores repetition both hide what the main run will see.

A law with repeated data

Muennighoff et al. trained over 400 models of 10 million to 9 billion parameters, some of them for as many as 1500 epochs [Muennighoff et al. 2023, Section 1 Introduction]. They model the value of repeated data by an effective number of tokens. With $U$ unique tokens read for $n_{\mathrm{ep}}$ epochs,

$$
D' = U + U\, n^\star \left(1 - e^{-(n_{\mathrm{ep}} - 1)/n^\star}\right),
$$

their equation (5) [Muennighoff et al. 2023, Section 3.1 Parametric Fit], written with $n_{\mathrm{ep}} - 1$ for their number of repetitions and $n^\star$ for their fitted constant. They found $R_{D}^{*}\approx 15$, that is, 15 repetitions or 16 epochs [Muennighoff et al. 2023, Section 6 Results: Resource Return for Data-Constrained Scaling]. Four epochs are then worth 3.72 times the unique data, 93% of four epochs of new data, and sixteen epochs 10.5 times, 66% of their nominal value. $D'$ replaces $D$ in the law of §1. In the same way, an effective number of parameters replaces $N$ [Muennighoff et al. 2023, Section 3.1 Parametric Fit], because a model far larger than its unique data justify gains little from further parameters. In their fit, parameters beyond the best size for one epoch lose value sooner than repeated tokens do [Muennighoff et al. 2023, Section 5 Results: Resource Allocation for Data-Constrained Scaling]. The resulting allocation therefore differs from Chinchilla’s: when data are limited, most of any additional compute should go into further epochs, not into parameters [Muennighoff et al. 2023, Section 5 Results: Resource Allocation for Data-Constrained Scaling]. A later study measured the value of each repeated token directly and found it lower than this formula implies after the second epoch. Lecture 2.3 §2 gives both results.

**To remember.** When data are repeated, replace both the tokens and the parameters by effective numbers, and fit both constants on your own runs.

Laws for text and pictures

A model trained on text and pictures has a separate loss for each kind of data, and the losses need not move together. Liew et al. find that when pictures enter training, the losses first leave the course of the text pretraining and then fall along a power law [Liew et al. 2026, Section 4.1 Base Decomposition and Exchange Rates, ‘Observation’]. Brown et al. compared designs for such models and found that a design without a separate encoder for pictures takes about three times the compute of one with an encoder to reach the same result [Brown et al. 2026, §5.4, ¶1] on questions about pictures. An average can hide this: at one size the averaged losses of the two are equal, although the encoder is ahead by 4.8 points [Brown et al. 2026, Appendix 4.4 (paragraph heading 2), ¶1] on questions about pictures. Lecture 3.5 describes these designs.

**To remember.** Report the loss for each kind of data separately, because two designs with the same average can differ clearly on questions about pictures.

#### Where laws for experts disagree (research level)

The laws disagree on how small each expert should be. Krajewski et al. (2024) define the expert granularity as $G=d_{\text{ff}}/d_{\text{expert}}$ [Krajewski et al. 2024, Section 4 Granularity], how many times smaller an expert is than the feed-forward layer it replaces, and find that the best granularity rises with the compute budget [Krajewski et al. 2024, Table 2]. Tian et al. find instead that the best value hardly changes and is around 12 in their experiments [Tian et al. 2025, Section 4.1 Empirical Study on the Interplay between Efficiency Leverage and MoE Architec…], and note that finding an optimum at a fixed budget disagrees with Ludziejewski et al. (2024) [Tian et al. 2025, Section 4.1 Empirical Study on the Interplay between Efficiency Leverage and MoE Architec…], the same paper. Part of the contrast is a matter of definition, since Tian et al. define expert granularity as $G=2d_{\text{model}}/d_{\text{expert}}$ [Tian et al. 2025, Section 2.1 Mixture-of-Expert Transformers, ‘Granularity of Experts’], relative to the width of the model. Zhao et al. use the number of active experts under the same letter and find one optimum that does not change, $G_{opt}\approx 6.78$ [Zhao et al. 2025c, Section 5.1 Implication-1: Optimal Number of Activated Experts G G]. Their models reach up to 28B parameters [Tian et al. 2025, Section 1 Introduction] in Tian et al.’s study and 3.7B parameters [Krajewski et al. 2024, Section 5 Scaling Laws] in Krajewski et al.’s, far below the models they would plan. How the size of an expert is chosen in practice is the subject of Lecture 3.3 §2.

**To remember.** State which definition of granularity a law uses before comparing its optimum with another, and treat the published optima as starting points for your own runs.

## 6. Small experiments that decide

**In short.** Most design decisions for a main run are taken by ablations, small runs that compare two options. An ablation need not predict the score of the large model, only which option wins there. In the one measured case, small models picked the winner in about four comparisons out of five. A difference is evidence only if it exceeds the variation between repeated runs, and with three runs per option and benchmark scores, that limit can lie at 5 to 8 points. Fair comparisons change one thing and tune each option at each size. Frontier teams test a change on a ladder of model sizes, measure its gain in compute, and accept it only if the gain holds from size to size. Rankings can still reverse at full scale.

A scaling law answers how large the model should be. Most other decisions, about the architecture, the data, and the settings of training, are taken by comparing two options in small runs. This section asks how reliable they are: what they must predict, when a difference counts, how a comparison is kept fair, how frontier teams accept a change, and how far small results transfer.

### What a small experiment must predict

The aim, according to Hugging Face’s account of training SmolLM3, is to learn from small runs what can be carried over with confidence to the final one [Hugging Face, Smol Training Playbook, Ablation Setup, ‘Setting Up Our Ablation Framework’]. An ablation does not have to predict the score of the large model, only the order of the options. Magnusson et al. measure this as decision accuracy, the share of dataset pairs for which the prediction names the true winner [Magnusson et al. 2025, Section 1 Introduction]. A coin scores 50%.

Their suite, DataDecide, trains 1,050 models, which combine 25 data recipes, 14 model scales, and 3 random seeds [Magnusson et al. 2025, Section 2.1 The DataDecide Suite], up to one billion parameters, at 100 tokens per parameter [Magnusson et al. 2025, Section 2.1 The DataDecide Suite]. Below one billion, the second and third runs stop at a quarter of the compute [Magnusson et al. 2025, Section 2.1 The DataDecide Suite]. They find that ranking the recipes with models of one small size, for example 150M parameters, is already a strong baseline for choosing the best at the target scale of 1B, with $\sim 80$ % of comparisons correct [Magnusson et al. 2025, Abstract]. This is the only measured rate that we found, and its target has one billion parameters.

**To remember.** Judge an ablation by how often its winner is the winner at full size. The one measured rate, about four decisions in five, holds for a target of one billion parameters.

### Differences and noise

Two runs that differ only in their seed reach different scores. For its 1B models, DataDecide found standard deviations between runs of up to 2 percentage points in accuracy on most tasks, for some of the recipes [Magnusson et al. 2025, Section 2.1 The DataDecide Suite], and states the consequence: two recipes can be told apart only if they differ by more than the combined noise of the runs of both [Magnusson et al. 2025, Section 3.4 How can we make evaluation benchmarks more predictable?]. How many pairs of runs a comparison needs follows from the rule of Lecture 1.4 §7, and Lecture 8.1 §2 derives it.

Take three runs of each option, a standard deviation of 2 points for one run, and independent noise in the two options. The difference between the two options then has a standard deviation of 2.8 points from pair to pair. The rule of Lecture 1.4 §7 sets the number of pairs to 8 times the square of this standard deviation divided by the smallest difference to be detected, plus 2. By this rule, three pairs detect only a difference of about 8 points, and with so few pairs they do so in about 70% of cases, not in the intended 80%. Compared as two groups of three, without pairs, the same runs detect about 6 points. If the standard deviation is known in advance from many earlier runs, the two extra pairs of the rule are not needed, and the limit falls to about 4.6 points. To detect a difference of 2 points, the same rule requires about 18 pairs.

> **Calculation.** Three runs of each option, t distribution: Three pairs, true difference of 8 points: found in 71% of cases; Two groups of three, true difference of 6 points: found in 78% of cases

> **Calculation.** The smallest difference that three pairs can detect: Standard deviation of the difference: 2 × √2 = 2.8 points; Rule of Lecture 1.4 §7: 3 = 8 × (2.8 ÷ difference)² + 2, so the difference is 2.8 × √8 = 8 points; Standard deviation known: 3 = 8 × (2.8 ÷ difference)², so it is 2.8 × √(8 ÷ 3) = 4.6 points

> **Calculation.** Pairs for a difference of 2 points: 8 × (2.8 ÷ 2)² + 2 = 18

A cheaper remedy than 18 pairs of runs is a less noisy measure. Continuous measures such as the probability of the correct answer vary much less than accuracy, and averaging the scores of the last few checkpoints of a run removes part of the remaining noise (box below).

**To remember.** Calculate the smallest difference that an ablation can detect before running it. With three runs per option and accuracy as the measure, it is 5 to 8 points when single runs vary by 2 points, so prefer smooth measures and averaged checkpoints to more runs.

Measures that react at small scale

A benchmark is useful for ablations only if it separates the options at the size of the proxy. SmolLM3’s team asked that it improve steadily, have low noise, score above chance early, and rank two approaches early in training as it ranks them later [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Understanding What Works:…]. Heineman et al. turn this into a number, the signal-to-noise ratio: the signal is how well a benchmark separates better models from weaker ones [Heineman et al. 2025, Abstract], and the noise its variation between the last checkpoints of one run. On DataDecide’s models they find that this ratio correlates strongly with decision accuracy ( $R=0.791$ , $R^{2}=0.626$ ) [Heineman et al. 2025, Section 4.1 Higher signal -to- noise ratio indicates higher decision accuracy], and averaging the last checkpoints raised decision accuracy by 2.4% on average over 30 tasks [Heineman et al. 2025, Section 5.2 Averaging checkpoint-to-checkpoint noise leads to better predictions]. DataDecide itself finds that with continuous likelihood measures, small experiments at just 0.01% of the compute make the results at 1B more than 80% predictable on benchmarks that include MMLU, ARC, HellaSwag, MBPP, and HumanEval [Magnusson et al. 2025, Abstract].

**To remember.** Choose benchmarks for ablations by their signal-to-noise ratio, and use the probability of the correct answer rather than accuracy.

### Fair comparisons

“Change only one variable per ablation, while keeping everything else constant” [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens], in the words of the SmolLM3 account. “Everything else” must not include settings that should change with size or with the option. A small model run with the learning rate of a large one is mistuned, and the mistuning can be larger than the effect under test. DataDecide chose settings for each size because a difference in performance could otherwise reflect poorly chosen hyperparameters and nothing else [Magnusson et al. 2025, Section 2.1 The DataDecide Suite].

Small experiments also have a reputation as unreliable. Lourie et al. dispute that large models are therefore needed and identify the tuning of hyperparameters as the confounding factor [Lourie et al. 2026, Abstract]. Rules that carry tuned settings from small to large models are the subject of Lecture 3.6 §3.

**To remember.** Change one design choice per comparison, and tune the settings of each option at each size, because a mistuned small run can show an effect that is not there.

### The ladder of sizes

Two technical reports of 2026 describe how a change enters the recipe of a large model, and the method is the same: Microsoft AI’s for its models MAI, and Reflection’s for Beam, a model with 23 billion active parameters. Both use a *scaling ladder*, a family of models of increasing size, its *rungs*, trained by one recipe.

A law fitted to the losses of the baseline on all rungs measures each change in compute. The *compute-equivalent gain* of Lecture 2.3 is, in Beam’s report, the compute that the baseline would need to reach the validation loss of the changed recipe, divided by the compute that this recipe used [Team et al. 2026c, Section 2.1 Recipe, ‘Scaling Ladder and Ablations’]. A gain of 1.3 means that the baseline would need 30% more compute to reach the same loss (Team et al. 2026c). Beam’s team accepts a change if the gain appears reliably from tier to tier [Team et al. 2026c, Section 2.1 Recipe, ‘Scaling Ladder and Ablations’], and counts a change in either direction as real only above 5% [Team et al. 2026c, Section 2.1 Recipe, ‘Scaling Ladder and Ablations’]. The trend matters as much as the size of the gain, because the advantage that a new design or data set seems to have often shrinks as more compute is spent [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.2 Model Ablation Methodology]. Figure 3 shows three changes that all look good on the smallest rung.

**Figure 3.** A scaling ladder as a test of a change, with three invented changes. The first panel shows the loss of the baseline on four rungs (grey, 0.5B to 4B parameters) with its fitted law, and the loss of the selected change. Each arrow spans the compute-equivalent gain. The second panel shows this gain on each rung for all three changes, with the band within 5% of the baseline shaded. *Try:* select the other two changes and compare the smallest rung with the largest. *Simplified:* the baseline follows the Marin team’s law of §2, the runs have no noise, and the changes are larger than most real ones.

Accepted changes can interact, so Beam’s team from time to time combined many proposed changes and trained the next larger model of the ladder with them [Team et al. 2026c, Section 2.1 Recipe, ‘Scaling Ladder and Ablations’]. Neither report says how often a change accepted on the ladder later failed in the main run.

**To remember.** Measure a change by its gain in compute on several sizes, and accept it only if the gain clears the noise and does not shrink from size to size.

Operations and time

A gain in operations can be a loss in time. In one comparison at Microsoft AI, a design with experts in every layer had an EG of 1.03 in FLOPs [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.2.3 Model Ablation Examples] but 0.82 [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.2.1 Scaling Ladder] in training time, and the team kept its alternating layout. Its next model nevertheless moved to MoE in every layer [Frontier Pre-training at Microsoft AI, t1], for which the passage read gives no reason. A verdict in time holds for one software stack and one cluster.

**To remember.** Measure the gain of a change in time as well as in operations, and repeat the measurement when the software or the hardware changes.

### When the ranking reverses

Lecture 0.1 §4 quotes the experience of Hugging Face that a choice that hurts at small scale can be ruled out for large scale, while a gain still has to be confirmed. The rule has a published exception. Microsoft AI trained two data mixtures on models of 23 billion active parameters, and the mixture that had lost in small models won in the large ones (for the case and its likely cause, see Lecture 2.3 §3: sources with little variety that helped the small models more).

One comparison of curated data did transfer (box below), but it is a single case. A rate exists only for small targets, DataDecide’s four in five for a target of one billion parameters. As of December 2026 we found no decision accuracy for a larger target.

**To remember.** Test the decisions that would be most expensive to get wrong close to the final size, because a small-scale ranking can reverse and its reliability above one billion parameters is unmeasured.

A comparison that transferred across sizes

DatologyAI, which sells the curation that it tested, found at five sizes that its curated data lowered the loss in bits per byte by 11-12% against matched baselines, a relative gain that hardly changed with scale [Data Quality Doesn’t Wash Out, ¶11]. The gain did not hold for every task: on Natural Questions and on TriviaQA with short answers, the curated models were worse than their baselines at all three scales [Data Quality Doesn’t Wash Out, ¶107] at which these were tested.

**To remember.** Check transfer for each task separately, because a gain in the average loss can hold across sizes while single tasks lose.

## 7. A plan of experiments

**In short.** A plan of the experiments for a 7B model trained on 5.93 trillion tokens, with a scaling study, comparisons of architecture and data, a search of settings, and short checks of the final recipe, costs about 8% of the main run in operations. Published accounts of real projects are far higher: the ablations and debugging of SmolLM3 took 58% of its main run, and the development of Olmo 3 about 4.6 times its final runs. The difference lies in what a plan omits, namely failed runs, repeated experiments, debugging, and later stages, and in experiments that real projects run many more times. Unplanned work needs a budget of its own.

The previous sections each answer one question. A team has to answer all of them within one budget, before the main run, and it cannot afford a ladder of sizes for every decision.

### An example for a 7B model

The model is dense, with 7 billion parameters, trained on 5.93 trillion tokens like Olmo 3 7B (see Lecture 2.3 §1), so that the main run costs $2.5 \times 10^{23}$ operations. The plan is our own construction and rests on these assumptions:

- **Size.** The size is already fixed by the argument of §4, so no row searches for the best size.
- **Cost.** Each row costs $6ND$ operations, without failed runs, restarts, or debugging.
- **Noise.** Runs that differ only in their seed vary by 0.002 nats in loss and by 2 points in accuracy, at every size.
- **Settings.** Only the smallest proxy has its settings searched. The others take them from a rule that carries settings across sizes (see Lecture 3.6 §3).
- **Transfer.** The ranking found at one proxy size is assumed to hold at 7B, although the one measured rate, four decisions in five, is for a target of one billion parameters (§6).

| Purpose                                                                       | Proxy                                                                         | Runs | Share of the main run |
|:------------------------------------------------------------------------------|:------------------------------------------------------------------------------|-----:|----------------------:|
| Scaling study to forecast loss and scores (§2, §3)                            | 190M, 370M, 760M, and 1.3B, each at 20, 40, 100, and 200 tokens per parameter |   16 |                  2.1% |
| Architecture: four options against a baseline (§6)                            | 1B on 45B tokens, 3 seeds each                                                |   15 |                  1.6% |
| Data: five mixtures against a baseline, as a screen                           | 150M on 15B tokens, 3 seeds each                                              |   18 |                  0.1% |
| Search of the settings of the screening proxy                                 | 150M on 15B tokens                                                            |   64 |                 0.35% |
| Data: the best two mixtures at the target’s ratio                             | 400M on 340B tokens, 3 seeds each                                             |    6 |                  2.0% |
| Final recipe against the baseline                                             | 3B on 100B tokens, one run each                                               |    2 |                  1.4% |
| Data for the last stage, by short runs from a checkpoint (see Lecture 2.3 §5) | the 7B model, 10B tokens each                                                 |    5 |                 0.84% |
| **Total**                                                                     |                                                                               |  126 |              **8.4%** |

Each row is calculated in the same way. The architecture row trains 15 models of one billion parameters on 45 billion tokens each, which costs 1.6% of the main run. In the scaling study, the tokens are a multiple of the size, so the cost grows with the square of the size, and the four runs of the largest model account for most of the 2.1%.

> **Calculation.** One row of the plan: 15 runs × 6 × 1 billion × 45 billion = 4.1 × 10²¹; Final run: 6 × 7 billion × 5.93 trillion = 2.5 × 10²³; Share: 1.6%

> **Calculation.** The scaling study: Squares of the sizes: 0.19² + 0.37² + 0.76² + 1.3² = 2.44 billion²; Tokens per parameter: 20 + 40 + 100 + 200 = 360; 6 × 360 × 2.44 billion² = 5.3 × 10²¹, or 2.1% of the final run

The plan spends most on the decisions that are most expensive to get wrong, the architecture and the data, and least on the screen, which only rules out poor options. Its weak points follow from §6. With three seeds, the comparisons detect only differences of 5 to 8 points in accuracy (§6), so the plan relies on continuous measures. All proxies except the data confirmation and the short runs train at 200 tokens per parameter or fewer, most of them at 100 or fewer, against 850 in the main run, so they cannot show an effect that grows or reverses over a long run. Every comparison rests on one size. A ladder of 0.5B, 1B, and 2B for one option, at 45 tokens per parameter with three seeds each, would cost 1.7% of the main run, and for all five architecture options 8.5%, as much as the whole plan. A small team can therefore afford a ladder for one or two decisions.

> **Calculation.** Three sizes for one design: 3 runs × 6 × 45 × (0.5² + 1² + 2²) billion² = 4.3 × 10²¹; Share of the final run: 1.7%; Five designs: 8.5%

**To remember.** Spend the experiments on the decisions that would be most costly to get wrong, and use a ladder of sizes for the one or two that matter most.

### Planned and actual cost

The few published accounts of real projects report much higher costs, in GPU-hours rather than operations. For SmolLM3, a model of 3 billion parameters, Hugging Face reports that ablations and debugging took 161,280 GPU-hours, against 276,480 for the main training run [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’], or 58% of it. The team ran over 100 ablations across SmolLM3’s development [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’]. Those for pretraining, the part comparable with the plan, took 69,120 GPU-hours [Hugging Face, Smol Training Playbook, Batch size, sequence length and total training for 30B tokens, ‘Estimating Ablation Cost’], a quarter of the main run.

> **Calculation.** Ablations and debugging of SmolLM3: 161,280 ÷ 276,480 = 58%

> **Calculation.** Pretraining ablations of SmolLM3: 69,120 ÷ 276,480 = 25%

For Olmo 3, Morrison et al. counted all development, post-training included: development, with its experiments, failed runs, and ablations, made up 82.2% of the compute [Morrison et al. 2026, Abstract], out of 8.34M GPU-hours for all stages from pretraining to post-training [Morrison et al. 2026, Figure 1]. Development thus cost about 4.6 times the final runs (all runs together 5.6 times, the figure of Lecture 0.1 §2), and in pretraining alone, with 2,789,689 GPU-hours of development against 1,284,762 for the final runs [Morrison et al. 2026, Table 5], about 2.2 times.

> **Calculation.** Development of Olmo 3 against its final runs: All stages: 82.2 ÷ 17.8 = 4.6; All runs together: 100 ÷ 17.8 = 5.6; Pretraining: 2,789,689 ÷ 1,284,762 = 2.2

The planned 8% and these accounts differ in what they count. The plan counts the operations of planned pretraining experiments for one model, and its rows are smaller than in practice: for the data of mathematics alone, Olmo 3 made 80 short runs from a checkpoint (see Lecture 2.3 §5), where the plan has five for all data. The accounts count GPU-hours of whole projects, including runs that failed, debugging, restarts, experiments repeated after a surprise, and later stages. Both accounts concern open models of at most 32 billion parameters, and as of December 2026 we found no such account for a frontier model.

**To remember.** Expect real development to cost several times a written plan of experiments, and give the unplanned work, failures, debugging, and repetitions, a budget of its own.

The plan in detail

The choices behind the rows follow the earlier sections. The scaling study uses the four sizes of Bhagia et al. (§3). With at most 200 tokens per parameter it still extrapolates in the ratio, against the advice of §4. The screening proxy matches the setting of DataDecide, 150M parameters at 100 tokens per parameter, although Beam’s team, whose ladder ran from about 300M parameters to 6B, below a target of 23B active parameters [Team et al. 2026c, Section 2.1 Recipe, ‘Scaling Ladder and Ablations’], saw little signal in models with less than 0.5B active parameters [Team et al. 2026c, Section 2.1 Recipe, ‘Scaling Ladder and Ablations’].

For the loss, the plan assumes a standard deviation of 0.002 nats per run. Porian et al. trained the smaller models of their grid with seven seeds, tuned settings, and $20N$ tokens each [Porian et al. 2024, Appendix D Additional data analysis details, ‘Estimating loss noise’] and chose $0.002$ by a heuristic wherever the loss is below $3$ [Porian et al. 2024, Appendix D Additional data analysis details, ‘Estimating loss noise’], on one data set and at 20 tokens per parameter, where the variation seems to level off near the sampling error [Porian et al. 2024, Appendix D Additional data analysis details, ‘Estimating loss noise’] of their validation set. On their second data set they let the value fall from $0.1$ at a loss of $6$ to $0.01$ at a loss of $3$ [Porian et al. 2024, Appendix D Additional data analysis details, ‘Estimating loss noise’], five times the plan’s value near the losses of its proxies. With the plan’s value, three seeds of each option detect a difference of about 0.008 nats by the rule of Lecture 1.4 §7, or 0.005 if the standard deviation is known. At the architecture proxy these correspond to about 8% and 5% of compute on the Marin law of §2, which was fitted to mixtures of experts on other data. The plan can thus confirm gains near Beam’s threshold of 5% only in the better case. For accuracy, the plan assumes DataDecide’s worst case of 2 points per run at every size, which gives the limits of §6.

> **Calculation.** The smallest difference in loss, three pairs: Standard deviation of the difference: 0.002 × √2 = 0.0028 nats; Rule of Lecture 1.4 §7: 0.0028 × √8 = 0.008 nats, and 0.0028 × √(8 ÷ 3) = 0.0046 if it is known; One run costs 2.7 × 10²⁰ operations, at which the reducible loss on the Marin law, 88.9 × C^−0.0941, is 1.06; In compute: 8% and 5%

The two checks of the final recipe have one run per option. They can catch a large regression, but they cannot confirm a gain.

**To remember.** State the noise that a plan assumes for each measure and each size, because the detectable differences, and with them the value of each row, follow from it.

## 8. Summary

**In short.** Fit a law on your own runs, tuned at every size, and report it with its spread. Divide the compute so that the deficits of model and data are about equal, and train past that point when the model will be served heavily. Convert every forecast error into compute. Forecast scores only for tasks that improve smoothly on small models. Decide designs with comparisons whose detectable difference is known, on a ladder of sizes for the costliest decisions, and give unplanned work its own budget.

- **The law.** The loss is a floor plus a deficit of the model and a deficit of the data, each a power law. Its constants describe one data set, one tokeniser, and one recipe, so a team fits its own.
- **The best split.** At fixed compute, the best size balances the two deficits. For the refitted Chinchilla law this is about 20 tokens per parameter, so the size is about the square root of the compute divided by 120. By that law, a size 1.5 times too large or too small wastes about 6% of the compute, and half or twice the best size about 16%.
- **Fitting.** Measure the best size at several budgets and draw a line through the minima. Count all parameters and all compute, and tune each size. Report every extended number with its spread, because fits that describe the small runs equally well can disagree several times at full scale.
- **Forecasts.** Test the recipe with one run well beyond the fitted range. Convert its error into compute and name the law: 1% of the loss is worth a factor of about 1.4 on the Marin team’s law and about 1.9 on the refitted law of §1.
- **Scores.** Forecast the probability of the correct answer first, and convert it into accuracy second. Check on the small models that a task improves smoothly before extending it.
- **Serving.** Minimise the compute of training and serving together. When the tokens served exceed the tokens of training several times, a smaller model trained longer saves a large share. Fit the law at the planned ratio of tokens to parameters.
- **Other models and data.** Count active parameters for a mixture of experts, use effective numbers of tokens and parameters for repeated data, and fit each kind of data separately.
- **Ablations.** Calculate the smallest detectable difference before running a comparison. Change one thing, tune each option, prefer smooth measures, and accept a gain in compute that holds from size to size.
- **Budget.** A plan of experiments for a 7B model costs about 8% of its main run. Real projects spent from more than half of the main run to several times it.

## 9. Open questions

- **Does the best ratio rise or fall with compute?** The refitted Chinchilla law makes it fall slowly, Farseer makes it rise, and Skaling finds either direction depending on the data (§1). Only runs at the budgets in question can settle it.
- **How far can a law be extended?** The forecasts of 2026 give the first few tested points, at factors of about 30 to 360 beyond the fit (§2). A distribution of errors over many recipes, architectures, and teams is missing, and no forecast for one of the largest runs has been published with its date, its law, and its error together.
- **Do small decisions hold at large scale?** The only measured decision accuracy is for a target of one billion parameters (§6). Every team needs the rate for much larger models, and the reports that describe ladders of sizes do not say how often they were wrong.
- **Laws for the released model.** The laws forecast the pretrained model. Whether a ranking survives mid-training, fine-tuning, and reinforcement learning is barely measured (§3, §4).

## 10. Check yourself

**Explain**

1.  Why does the best split of a fixed compute lie where the deficit of the model and the deficit of the data are about equal?
2.  A scaling law fits its small runs with an error of 0.1%. Why does this not show that its forecast for a run 1,000 times larger is accurate?

**Estimate**

3.  A team has $1.2 \times 10^{24}$ operations for a dense model and uses the ratio of 20 tokens per parameter. How large should the model be, and how many tokens should it read?
4.  A forecast for a final loss of 2.4 misses by 0.5%. With the Marin team’s law (floor 1.6, exponent 0.0941), what factor in compute is this? What changes if the floor is lower?

**Diagnose**

5.  A law fitted on runs up to $3 \times 10^{20}$ operations forecasts a run at $10^{22}$ well and fails at $10^{23}$, where the run becomes unstable. The small runs fitted cleanly. Where do you look first?
6.  Two data mixtures differ by 1.5 points on a benchmark at one billion parameters, with three runs each and a standard deviation of 2 points per run. Is this evidence for the better mixture?

**Decide**

7.  Two models should reach the quality of the best split of Gopher’s compute, 72 billion parameters on 1.33 trillion tokens. One will serve 1.3 trillion tokens over its life, the other 10 trillion. For which do you shrink the model, and roughly how much does each save?
8.  A change wins clearly on the smallest of three rungs of a ladder, is equal on the middle one, and loses on the largest. The main run is twenty times larger than the largest rung. Do you adopt it?

Answers

1.  A larger model lowers the deficit of the model but, at fixed compute, reads fewer tokens and raises the deficit of the data. The sum is lowest where a small step in either direction raises one deficit as much as it lowers the other, which for similar exponents is where the two are about equal (§1).
2.  The fit describes the measured range. Beyond it, a law of another form, a bend in the trend, or a recipe whose settings stop working can give the same small runs and a different large run. Fits within 1% of the lowest fitting loss found differed by three to nine times in compute efficiency at 300 times the largest run (§2).
3.  The compute is $120N^2$, so $N = \sqrt{1.2 \times 10^{24}/120} = 10^{11}$, about 100 billion parameters on 2 trillion tokens. The refitted law gives 105 billion (§1).
4.  The reducible loss is $2.4 - 1.6 = 0.8$, and the miss is 0.012, or 1.5% of it. The factor is $1.015^{1/0.0941} \approx 1.17$. A lower floor makes the reducible part larger and the factor smaller, so the floor has to be stated with the forecast (§2).
5.  The recipe, not the fit: the settings that change with length and size, above all the learning rate and the batch size. Delphi’s first recipe failed in this way (§2).
6.  No. By the rule of Lecture 1.4 §7, three pairs detect only a true difference of about 8 points, and about 4.6 points even if the noise is known in advance, so 1.5 points cannot be distinguished from noise. Use the probability of the correct answer or the loss, average the last checkpoints, or add runs (§6).
7.  Mainly the second. At 1.3 trillion served tokens the best model has about 54 billion parameters and saves about 4%. At 10 trillion it has about 34 billion and saves about 29% of the compute over its life (§4).
8.  No, unless a run closer to the main size shows a gain. A gain that falls along the ladder is the pattern that Microsoft AI describes as common, and the trend points to a loss at full size (§6).

## 11. Limits of the evidence

**In short.** Almost every result comes from the authors’ own runs and targets, and the laws are fitted on dense models of up to 16 billion parameters, most of them far smaller. The tests of forecasts at large scale are few and made by the teams that trained the models. The costs of real projects are known for open models of up to 32 billion parameters.

The laws and studies of this lecture are papers and technical reports, mostly read as preprints. Three limits matter most for the conclusions.

- **Small models.** The laws are fitted on dense models of up to 16 billion parameters, most of them far smaller, or tens of billions for mixtures of experts, and the only measured decision accuracy is for a target of one billion. Everything said about frontier runs is an extension of these results.
- **Few independent tests.** The refit of the Chinchilla law by Besiroglu et al. is the clearest independent re-analysis, and it had to read the data from a figure. The forecasts of §2 were made and checked by the teams that trained the models, and only Delphi’s second forecast is described by its author as registered before the run, without a date. The earliest record of Marin’s that we found is an issue dated two days after the start.
- **Counted in operations.** Almost all laws count operations, and serving is counted at the price of training unless a model of costs is added (§4).

**To remember.** Treat every statement about frontier scale in this lecture as an extension of results from much smaller models, tested by the teams themselves.

## Further reading

- Hoffmann et al., *Training Compute-Optimal Large Language Models* (2022): the three methods of fitting and the test with Chinchilla (Hoffmann et al. 2022).
- Besiroglu et al., *Chinchilla Scaling: A replication attempt* (2024): what went wrong in a published fit, and how to report one (Besiroglu et al. 2024).
- Porian et al., *Resolving Discrepancies in Compute-Optimal Scaling of Language Models* (2024): why two classic laws disagreed (Porian et al. 2024).
- Llama Team, *The Llama 3 Herd of Models* (2024), §3.2.1: a scaling study and a forecast of scores in production (Grattafiori et al. 2024).
- Sardana et al., *Beyond Chinchilla-Optimal* (2023): the best size when serving is counted (Sardana et al. 2023).
- Magnusson et al., *DataDecide* (2025): how often small experiments pick the right winner (Magnusson et al. 2025).
- Reflection, *Beam Model Technical Report* (2026), §2.1.3: the ladder of sizes as a test of a change (Team et al. 2026c).

## References

- Architecture Decisions for Marin 535B-A23B. Architecture Decisions for Marin 535B-A23B. https://openathena.ai/blog/marin-535b-architecture/
- Besiroglu et al. 2024. Chinchilla Scaling: A replication attempt. https://arxiv.org/abs/2404.10102
- Bhagia et al. 2024. Establishing Task Scaling Laws via Compute-Efficient Model Ladders. https://arxiv.org/abs/2412.04403
- Brown et al. 2026. Aggressive Compression Enables LLM Weight Theft. https://arxiv.org/abs/2601.01296
- DeepSeek-AI et al. 2024c. DeepSeek LLM: Scaling Open-Source Language Models with Longtermism. https://arxiv.org/abs/2401.02954
- Experiment: 1e23 MoE Run (marin-community/marin #4697). Experiment: 1e23 MoE Run (marin-community/marin #4697). https://github.com/marin-community/marin/issues/4697
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Gadre et al. 2024. Language models scale reliably with over-training and on downstream tasks. https://arxiv.org/abs/2403.08540
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Heineman et al. 2025. Signal and Noise: A Framework for Reducing Uncertainty in Language Model Evaluation. https://arxiv.org/abs/2508.13144
- Hoffmann et al. 2022. Training Compute-Optimal Large Language Models. https://arxiv.org/abs/2203.15556
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- Kaplan 2026 (Anthropic), measuring capabilities. Measuring model capabilities for pacing the frontier. https://www.anthropic.com/research/measuring-capabilities-pacing-frontier
- Kaplan et al. 2020. Scaling Laws for Neural Language Models. https://arxiv.org/abs/2001.08361
- Krajewski et al. 2024. Scaling Laws for Fine-Grained Mixture of Experts. https://arxiv.org/abs/2402.07871
- Krajewski et al. 2025. Revisiting the Scaling Properties of Downstream Metrics in Large Language Model Training. https://arxiv.org/abs/2512.08894
- Li et al. 2025f. (Mis)Fitting: A Survey of Scaling Laws. https://arxiv.org/abs/2502.18969
- Li et al. 2025h. Predictable Scale: Part II, Farseer: A Refined Scaling Law in Large Language Models. https://arxiv.org/abs/2506.10972
- Li et al. 2026f. Spend Less, Fit Better: Budget-Efficient Scaling Law Fitting via Active Experiment Selection. https://arxiv.org/abs/2604.22753
- Liew et al. 2026. Scaling Laws for Vision-Language Fusion. https://arxiv.org/abs/2611.22351
- Lourie et al. 2025. Scaling Laws Are Unreliable for Downstream Tasks: A Reality Check. https://arxiv.org/abs/2507.00885
- Lourie et al. 2026. Small-Scale Experiments: Are We There Yet?. https://arxiv.org/abs/2608.11859
- Magnusson et al. 2025. DataDecide: How to Predict Best Pretraining Data with Small Experiments. https://arxiv.org/abs/2504.11393
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Mlodozeniec and Frei 2026. Ambiguous Fits: The Rashomon Effect and Challenges in Scaling Law Estimation. https://arxiv.org/abs/2610.34514
- Morrison et al. 2026. The Hidden Cost of Thinking: Energy Use and Environmental Impact of LMs Beyond Pretraining. https://arxiv.org/abs/2605.01158
- Muennighoff et al. 2023. Scaling Data-Constrained Language Models. https://arxiv.org/abs/2305.16264
- Pearce and Song 2024. Reconciling Kaplan and Chinchilla Scaling Laws. https://arxiv.org/abs/2406.12907
- Porian et al. 2024. Resolving Discrepancies in Compute-Optimal Scaling of Language Models. https://arxiv.org/abs/2406.19146
- Qiu et al. 2026c. On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability. https://arxiv.org/abs/2608.30320
- Reflection 2026, Beam 2.0 post. Pretraining Beam 2.0. https://reflection.ai/blog/pretraining-beam2
- Ruan et al. 2024. Observational Scaling Laws and the Predictability of Language Model Performance. https://arxiv.org/abs/2405.10938
- Sardana et al. 2023. Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws. https://arxiv.org/abs/2401.00448
- Scaling Laws That Extrapolate 300× past the Fit. Scaling Laws That Extrapolate 300× past the Fit. https://openathena.ai/blog/delphi
- Springer et al. 2025. Overtrained Language Models Are Harder to Fine-Tune. https://arxiv.org/abs/2503.19206
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Tian et al. 2025. Towards Greater Leverage: Scaling Laws for Efficient Mixture-of-Experts Language Models. https://arxiv.org/abs/2507.17702
- Videau et al. 2026. Skaling: Chinchilla's Exponents Meet Kaplan's Coupling. https://arxiv.org/abs/2608.07222
- Zhao et al. 2025c. Towards a Comprehensive Scaling Law of Mixture-of-Experts. https://arxiv.org/abs/2509.23678
