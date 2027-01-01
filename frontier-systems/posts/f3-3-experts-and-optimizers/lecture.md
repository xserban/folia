# Mixture of experts

Source: https://xserban.github.io/folia/frontier-systems/posts/f3-3-experts-and-optimizers/ · Version 0.28 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Kimi Team 2025 (Kimi K2), Table 2], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a language model can hold many more parameters than a token uses, by means of a mixture of experts, and what this costs: a router that has to learn, experts that have to be kept equally busy, and traffic between accelerators. This lecture builds on Lectures 1.1 and 3.1. The optimiser and the learning rate are the subject of Lecture 3.6.*

## Introduction

**In short.** A mixture of experts divides a part of a language model into many small networks, the experts, and uses only a few of them for each token. The model can then hold many more parameters than a token uses. The operations for a token follow the parameters that it uses, while the memory follows all of them. The division also creates a new task, because a small network called the router has to learn which experts suit which token, and has to keep all of them busy.

Lecture 1.1 §1 estimated the compute of a training run as about six operations for each parameter and each training token. If every parameter takes part in every token, a larger model is therefore more expensive for each token that it reads or writes. Larger models are nevertheless wanted, because at a given amount of data a larger model usually reaches a lower loss, up to a point (see Lecture 3.0 §1).

A mixture of experts separates the two quantities. The feed-forward part of a layer, which holds most of the parameters, is replaced by many parallel networks, the *experts*, which in current models are smaller than the network that they replace, and a small network called the *router* selects a few of them for each token. The count of 1.1 then applies only to the *active* parameters, those that the token uses. The others are stored, but cause no operations for this token.

This separation has costs, which the lecture follows. All experts have to be kept in memory. Tokens have to travel to the accelerators that hold their experts. The router can also fail, by sending most tokens to a few experts and leaving the others untrained.

**Running example.** DeepSeek-V3 (DeepSeek-AI et al. 2024b), a model with 671 billion parameters, of which a token uses 37 billion. Kimi K2 (Kimi Team 2025 (Kimi K2)) serves as a comparison from the same design family. Both have 61 layers, and each token uses 8 routed experts and 1 shared expert in each layer that has experts. DeepSeek-V3 has 671B parameters, 37B of them active, and 256 routed experts in such a layer. Kimi K2 has 1.04T parameters, 32.6B of them active, and 384 routed experts [Kimi Team 2025 (Kimi K2), Table 2]. The first layers are dense, three in DeepSeek-V3 and one in Kimi K2 [Kimi Team 2025 (Kimi K2), Table 2]. In §2 its successor Kimi K3 (Team et al. 2026b) joins them. B stands for billion and T for trillion.

**Outline.** After a short background section on the feed-forward network, §1 follows one token through an expert layer, shows how the router learns, and compares an expert model with a dense one. §2 treats the number and the size of the experts, and §3 the balance between them. §4 turns to multi-token prediction. It concerns the loss of the model and not its experts, and is treated here because DeepSeek-V3 introduced it into a large model together with them. How a batch of tokens becomes a change of the weights, and how the learning rate and the optimiser are chosen, is the subject of Lecture 3.6.

**To remember.** In a mixture of experts, the operations for a token follow the parameters that the token uses, and the memory follows all of them.

## Background: the feed-forward network and the router’s scores

**In short.** Every layer of a language model has an attention part, which combines information across tokens, and a feed-forward network, which transforms each token separately and holds most of the parameters. A router gives each expert a score for each token and keeps the highest.

The expert layers of §1 to §3 replace one part of a layer. Readers who know the parts of a transformer can proceed to §1.

A layer of a transformer adds two results to the residual stream, the vector of width $h$ that carries each token through the model (see Lecture 3.1). Attention combines information from earlier tokens (see Lecture 3.2). The feed-forward block then transforms each token on its own, with three weight matrices in current models. With an inner width of $h_{\mathrm{ff}}$ it has $3\,h\,h_{\mathrm{ff}}$ parameters, which are 82% of the weights of a layer in the dense 70B model of Lecture 3.1 §2.

A router assigns each expert a number, its *score*, for each token. Selecting the top-k keeps the $k$ experts with the highest scores and leaves out the rest.

Training lowers the *loss*, a number that measures how badly the model predicted the next tokens of a batch. The *gradient* of the loss contains, for each weight, how fast the loss changes when that weight increases, and a training step moves every weight a little against its gradient (see Lecture 3.6 §1).

**To remember.** The feed-forward network treats each token alone and holds most of the parameters, which makes it the part to divide into experts.

## 1. Sparse expert layers

**In short.** An expert layer keeps many feed-forward networks side by side, and a router chooses a few of them for each token. DeepSeek-V3 stores 256 experts in each such layer and uses 8 of them, together with one expert that every token uses. The model therefore has two counts of parameters: 671 billion stored and 37 billion used for each token. The router learns from the weights that it gives to the chosen experts. In one controlled comparison an expert model needed about a third of the tokens of a dense model with the same active parameters, but each token took longer, so that only about half of the training time was saved. The price is a new problem of balance, because the router decides at run time how many tokens each expert receives.

A dense model uses every parameter for every token, so that more parameters always mean more operations. An expert layer breaks this link for the feed-forward part of the layer. In exchange, the experts receive unequal numbers of tokens.

### One token in an expert layer

An expert layer replaces the feed-forward network of a layer by $E$ networks of the same form, the *routed experts*, usually with a smaller inner width, and often by one or a few *shared experts* that every token passes through. For each token the router computes a score for each routed expert, from the token’s vector in the residual stream and one learned vector for each expert. It keeps the $k_E$ experts with the highest scores. Only these are computed, and their outputs are added to the residual stream, each multiplied by a *gate weight* derived from its score. The experts that were not selected do no work for this token.

In DeepSeek-V3, all feed-forward networks except those of the first three layers are expert layers of 1 shared and 256 routed experts with intermediate dimension 2048, 8 routed experts active per token [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Model Hyper-Parameters’]. Each token therefore passes through 9 of the 257 experts of a layer.

**To remember.** The stored parameters grow with the number of experts, and the operations for a token only with the number selected. Experts can therefore be added at an almost constant cost for each token, but not at a constant cost in memory. When a server answers only a few requests at a time, experts can also be kept in the memory of the host instead of the GPU (see Lecture 7.3 §7).

### How the router learns

No label in the training data says which expert is right for a token, so the router has to learn from the error of the prediction. The selection itself gives no signal for this. A small change of a score usually leaves the same experts selected, so that the loss does not respond to it through the selection. The gate weights are what connects the router to the loss. Because the output of each selected expert is multiplied by a weight derived from its score, the loss depends smoothly on that score, which guarantees a gradient for the scores of the selected experts [Clark et al. 2022, Section 3.1 Sparse Mixture-of-Experts via Weighting].

An invented token shows the effect. A layer has three experts, and the token passes through the two with the highest weights. The output of the first moves the prediction towards the correct next token, and that of the second moves it away. The weights are normalised over all three experts by a softmax (see Lecture 3.1), so that they sum to one.

| Expert          | Weight | Change of the loss for each unit of weight | Gradient for the score | The step moves the score |
|:----------------|-------:|-------------------------------------------:|-----------------------:|:-------------------------|
| 1, selected     |    0.5 |                                       −0.4 |                  −0.13 | up                       |
| 2, selected     |    0.3 |                                       +0.2 |                  +0.10 | down                     |
| 3, not selected |    0.2 |                               not computed |                  +0.03 | slightly down            |

The gradient for a score is the weight of its expert, multiplied by the difference between the change that this expert causes and the weighted average of all changes. The third expert enters the average with zero, because its output is not part of the loss, and the average is −0.14 here. A step therefore raises the score of an expert that helped more than the average, here the first, and lowers the score of one that helped less or did harm, here the second. The score of the third expert moves too, but only because the three weights share one sum. The step contains no judgement of this expert, since its output was never computed. It might have been the best of the three for this token. Clark et al. state the limit in general terms: the gradient describes a change of the multiplier, which is not the same as a better choice of experts, and the method is effective nevertheless [Clark et al. 2022, Section 3.1 Sparse Mixture-of-Experts via Weighting].

> **Calculation.** Gradients of the three scores: Average change of the loss, weighted: 0.5 × (−0.4) + 0.3 × 0.2 + 0.2 × 0 = −0.14; Expert 1: 0.5 × (−0.4 + 0.14) = −0.13; Expert 2: 0.3 × (0.2 + 0.14) = 0.10; Expert 3: 0.2 × (0 + 0.14) = 0.03

The experts learn under the same restriction. The weights of an expert receive a gradient only from the tokens that pass through it. An expert that is rarely selected therefore learns little, which is one reason for the balancing of §3.

**To remember.** A router learns from the weights that it gives to the chosen experts, and only indirectly which experts to choose. It receives no information about how an expert that was not selected would have done.

### Total and active parameters

The two counts can be calculated from the configuration. DeepSeek-V3 has 61 layers and hidden dimension 7168 [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Model Hyper-Parameters’], which results in 671B parameters in total, 37B of them active for a token [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Model Hyper-Parameters’]. One expert has three matrices. The experts together hold 656 billion parameters, almost all of the model, while a token passes through 23 billion of them. With the count of Lecture 1.1 §1, a training token of DeepSeek-V3 costs about 222 billion operations, eighteen times fewer than a dense model with as many parameters would need.

> **Calculation.** Expert parameters of DeepSeek-V3: One expert: 3 × 7,168 × 2,048 = 44.0 million; Stored: 58 layers × 257 experts × 44.0 million = 656 billion, 98% of 671 billion; Used by one token: 58 × 9 × 44.0 million = 23 billion, 62% of 37 billion; Share of the expert parameters used by one token: 23 ÷ 656 = 3.5%

> **Calculation.** Operations for one training token: DeepSeek-V3: 6 × 37 billion = 222 billion; A dense model of the same total size: 6 × 671 billion = 4,026 billion, 18 times as many

Memory for the weights, the gradients, and the optimiser’s state follows the total, because every expert has to be held somewhere (see Lecture 1.1 §3). A single token uses about 3.5% of the expert parameters.

**To remember.** State both counts of an expert model. Memory follows the total parameters, and the operations for a token follow the active ones.

### Experts against a dense model

An expert model with 37 billion active parameters does not do the work of a dense model with 671 billion. The useful comparison is with a dense model that costs as much for each token. It asks how many tokens, and how much time, each of the two needs to reach the same quality.

The makers of OLMoE ran this comparison with 1.3 billion active parameters on both sides (Muennighoff et al. 2024). The dense model has 1.3B parameters and the expert model 6.9B in total, with 8 of 64 experts active. Each was trained on 130B tokens with 128 H100 GPUs, in the same configuration apart from the experts [Muennighoff et al. 2024, Figure 4]. The expert model reached the final quality of the dense one with about a third of the tokens, and hence of the operations [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.1 Mixture-of-Experts vs. Dense’]. It was slower for each token, however. A GPU processed 23,600 tokens per second against 37,500 for the dense model, a difference that the authors attribute to the additional memory for all 7B parameters, so that the expert model was only about twice as fast in training time [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.1 Mixture-of-Experts vs. Dense’]. They expect that optimisations could bring the gain in time closer to the gain in tokens [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.1 Mixture-of-Experts vs. Dense’].

> **Calculation.** The gain in time: Dense against expert model, tokens per second: 37,500 ÷ 23,600 = 1.6; Gain in tokens divided by the loss of speed: 3 ÷ 1.6 = 1.9

A smaller experiment, on a model of about the ability of GPT-2, ended less well. The author of nanochat replaced the dense network by an expert layer with the same number of operations for each token [nanochat, experiment log, Implementation], which had 1 shared expert and 8 routed experts, 2 of them active [nanochat, experiment log, Implementation]. Each training step lowered the loss more, but the training was not faster in time, because of the overhead of the experts [nanochat, experiment log, 2026-02-19: Mixture of Experts (negative)]. At the size that interested the author, the result was worse for the same training time [nanochat, experiment log, Verdict].

Both comparisons are small. The gain in operations is larger when a smaller share of the parameters is active and the training is longer, and Lecture 3.0 §5 describes a test in which it exceeded a factor of seven. In short runs it can disappear: by the law of Krajewski et al., expert models may do worse than dense ones under short training schedules [Krajewski et al. 2024, Section 6.3 MoE is Always More Efficient].

**To remember.** Compare an expert model with a dense model of the same active parameters, and count the gain in training time as well as in operations. The gain in time is the smaller of the two when the experts slow the step.

### Uneven loads

The router decides during the step how many tokens each expert receives, and nothing forces the numbers to be equal. The programs of early systems, however, needed buffers of fixed size, because accelerators work most efficiently on blocks of equal shape. Each expert therefore received an expert capacity, a maximum number of tokens equal to its balanced share times a *capacity factor* slightly above one. Tokens beyond it are dropped: the layer computes nothing for them, and only the residual connection carries them on [Zoph et al. 2022, Section 2 Background].

A larger capacity factor drops fewer tokens but computes more empty slots. Later systems remove the buffer instead. MegaBlocks treats the experts’ unequal shares as blocks of different height in one sparse matrix product, so that no token is dropped [Gale et al. 2022, Abstract]. DeepSeek-V3 drops no tokens in training or in inference [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘No Token-Dropping’], which its authors credit to the balancing of §3 and, for inference, also to the way it is deployed. How unequal loads are handled across accelerators, and how many tokens real runs drop, is the subject of Lecture 4.4 §2.

**To remember.** An expert with too many tokens either drops some of them or slows the step. Keeping the load even (§3) is what makes a layer without dropped tokens affordable.

Two gating functions

The layer can be written as one formula. For the vector $\mathbf x_t$ of token $t$, the router computes a score $\pi_{i,t}$ for each routed expert $i$ from a learned vector $\mathbf r_i$, keeps the $k_E$ largest, and adds the selected outputs with gate weights $\hat\pi_{i,t}$:

$$
\begin{gathered}
\begin{aligned} \mathbf h'_t = {} & \mathbf x_t + \sum_{i=1}^{E_s} \mathrm{FFN}^{(s)}_i(\mathbf x_t) \\ & + \sum_{i=1}^{E} \hat\pi_{i,t}\,\mathrm{FFN}_i(\mathbf x_t), \end{aligned} \\
\hat\pi_{i,t} = 0 \text{ unless } i \in \mathrm{Topk}_t ,
\end{gathered}
$$

with $E_s$ shared experts and $\mathrm{Topk}_t$ the $k_E$ experts with the highest scores $\pi_{j,t}$ for token $t$. The product $\mathbf x_t^\top \mathbf r_i$ from which a score is computed is a logit. Two functions that turn logits into weights between 0 and 1 are common.

- *Softmax over all experts.* The early designs compute logits $\mathbf x_t^\top \mathbf r_i$ and normalise them with a softmax, which makes all weights sum to one. The logits come from one learned matrix applied to the token’s vector, and the normalisation runs over every expert of the layer [Zoph et al. 2022, Section 2 Background]. GShard sends a token to no more than two experts [Lepikhin et al. 2020, Section 2.2 Position-wise Mixture-of-Experts Layer], and Switch Transformer reduced the selection to one expert for each token [Zoph et al. 2022, Section 2 Background] (Fedus et al. 2021).
- *Sigmoid for each expert.* DeepSeek-V3 passes every logit through a sigmoid and normalises only the scores of the selected experts to obtain their gate weights [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘Basic Architecture of DeepSeekMoE’]: $\pi_{i,t} = \mathrm{sigmoid}(\mathbf x_t^\top \mathbf r_i)$, where the sigmoid maps each logit to a value between 0 and 1 on its own, and the gate weights are the selected scores divided by their sum.

Under a softmax the scores compete, because raising one lowers the others. Under a sigmoid each expert is scored on its own, and only the selection couples them. Wang et al. found better results with sigmoid than with softmax scores [Wang et al. 2024a, C.1 Comparison of Sigmoid Gate Baseline and Softmax Gate Baseline] in their experiments at 1B parameters. Their comparison does not cover larger models.

The normalisation also decides what the router can learn from a token (our derivation). When it runs over all experts, the scores of the experts that were not selected move with the others, as in the example above. When it runs over the selected experts only, the prediction gives those other scores no gradient at all. With a single selected expert its gate weight would then always be 1, and the router would learn nothing from the prediction. Shazeer et al. normalise only over the selected experts, because they set the scores of all others to $-\infty$ before the softmax [Shazeer et al. 2017, Section 2.1 Gating Network, ‘Noisy Top-K Gating’], and, as Switch Transformer reports, they conjectured that more than one expert was needed for a useful gradient [Fedus et al. 2021, Section 2.1 Simplifying Sparse Routing]. Switch selects one expert, but its softmax runs over all of them, so that the gate value still carries a gradient to the router [Fedus et al. 2021, Section 2.1 Simplifying Sparse Routing].

**To remember.** Sigmoid scores let each expert be judged on its own, which also makes the balancing of §3 easier to tune. With one expert for each token, do not normalise over the selected experts alone, since the weight is then always 1 and the router learns nothing from the prediction.

Experts that select their tokens

The selection can also run the other way. In *expert choice*, each expert selects the $k$ tokens with the highest scores, whereas usually each token selects its $k$ experts [Zhou et al. 2022, Abstract], and the method keeps the load perfectly even by construction [Zhou et al. 2022, Section 3.2 Heterogeneous MoE via Expert Choice]. Each expert, however, chooses among all tokens of the batch, including later positions of a sequence. Its authors note that it may not be directly usable for generating text token by token, because their current implementation includes both past and future tokens in the selection [Zhou et al. 2022, Section 6 Limitations], and Wang et al. state the consequence for training: the experts of a token can depend on tokens that come after it [Wang et al. 2024a, Section 5.2 Load Balancing and Future Token Leakage]. A model that predicts the next token must not see later tokens, so decoders keep the selection by tokens.

On quality the studies disagree. In models with 8 experts in every second layer, the makers of OLMoE found that the usual selection by tokens did better than expert choice on all tasks shown, for the same number of training tokens [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.4 Expert Choice vs. Token Choice’], whereas Zhou et al. had found the opposite. The makers of OLMoE attribute the difference to their own setting, in which no token is dropped and an additional loss keeps the load even. They confirm that expert choice runs about 20% faster [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.4 Expert Choice vs. Token Choice’].

**To remember.** A method that balances by using later tokens of the same sequence leaks information about the future, and does not suit a decoder.

From 2017 to DeepSeek-V3

Five designs show how the expert layer took its present form. The inner width of an expert is given next to the width of its model.

| Design                                               | Routed experts in a layer | Active for a token | Shared | Inner width of an expert        | Means of balancing                                     |
|:-----------------------------------------------------|:--------------------------|-------------------:|-------:|:--------------------------------|:-------------------------------------------------------|
| Shazeer et al., 2017, between recurrent layers       | 4 to 131,072              |                  4 |      0 | 1,024 at a width of 512         | noise and two additional losses                        |
| GShard, 2020, transformer for translation            | up to 2,048               |          at most 2 |      0 | 8,192 at a width of 1,024       | additional loss and capacity                           |
| Switch-C, 2021, transformer with encoder and decoder | 2,048                     |                  1 |      0 | 6,144 at a width of 2,080       | additional loss and capacity                           |
| DeepSeekMoE 16B, 2024, language model                | 64                        |                  6 |      2 | a quarter of a standard network | additional loss with a small weight, no tokens dropped |
| DeepSeek-V3, 2024, language model                    | 256                       |                  8 |      1 | 2,048 at a width of 7,168       | bias (§3), no tokens dropped                           |

*Sources:* Shazeer et al. put an expert layer between two recurrent layers, with experts of inner width 1,024 at a width of 512, and exactly 4 of them for each example [Shazeer et al. 2017, C 1 Billion Word Language Modeling Benchmark - Experimental Details, ‘MoE Layer Architect…] in the smaller series of models. In their largest series the loss kept improving up to 65,536 experts and became worse at 131,072 [Shazeer et al. 2017, Section 5.2 100 Billion Word Google News Corpus, ‘Results’]. GShard tested 128, 512, and 2,048 experts [Lepikhin et al. 2020, Section 4.4 Results] of inner width 8,192 at a model width of 1,024 [Lepikhin et al. 2020, A.2 Machine Translation Experiments Details]. Switch-C is the largest model of the Switch paper, with 1,571B parameters [Fedus et al. 2021, Table 9]. DeepSeekMoE 16B has 2 shared and 64 routed experts, each a quarter of a standard feed-forward network, and sends a token to 6 routed ones [Dai et al. 2024a, Section 5.1 Experimental Setup, ‘Model Settings’]. The values of DeepSeek-V3 stand at the beginning of this section.

The number of experts was not what changed, since the first designs already had thousands. The number active for a token fell from four to one and then rose again, the experts became narrower than the model instead of wider, some experts became shared, and the balance moved from additional losses towards a bias. The table lists designs, and does not show which change caused which gain.

**To remember.** Layers with thousands of experts existed in 2017 already. The later designs differ in using more and narrower experts for each token, and in the way in which they balance the load.

#### Evidence on dropped tokens (research level)

In a sequence of 4,096 tokens, an expert of DeepSeek-V3 would receive 128 tokens if the load were even, and a capacity factor of 1.25 would allow 160. The effect of dropped tokens on quality has been measured in several studies. In MegaBlocks’ language models on The Pile, an expert model with a capacity factor of 1 lowered the validation loss by 0.15, and one that dropped no tokens lowered it by 0.26 [Gale et al. 2022, Section 3 Motivation: Token Dropping in MoEs] against the dense baseline, and the three sizes trained without dropping reached the same validation loss 1.38, 1.37, and 1.18 times faster [Gale et al. 2022, Section 6.2 MoE Training With Token Dropping] than with systems that drop tokens at their best capacity factor. A larger capacity factor has a cost: raising it from 1.25 to 2.0 during training lengthened the step of ST-MoE’s 32B model by 14% [Zoph et al. 2022, Table 9], which more than offset the small gain in quality [Zoph et al. 2022, Table 9]. Microsoft states without numbers that models became worse in its experiments when tokens were dropped [Frontier Pre-training at Microsoft AI, ¶36]. Fine-tuning tolerates more. On SuperGLUE, a set of language tasks, ST-MoE models that dropped 10 to 15% of the tokens could perform about as well as models that dropped less than 1% [Zoph et al. 2022, Table 5]. JetBrains found for Mellum 2, with 12B parameters of which 2.5B are active, that capacity factors between 1.0 and 1.5 did not differ meaningfully in quality [Kojic et al. 2026 (Mellum2), Section 3.4 Training Setup, ‘3.4.5 MoE-Specific Training’] in short runs. It nevertheless chose not to drop tokens, and paid with steps that at first took about 15% longer [Kojic et al. 2026 (Mellum2), Section 3.4 Training Setup, ‘3.4.5 MoE-Specific Training’] than with a capacity factor of 1.5, a gap that shrank as the router learned to balance.

> **Calculation.** Load and capacity of an expert: Balanced load: 8 × 4,096 ÷ 256 = 128 tokens; Capacity at a factor of 1.25: 160 tokens

Two further results show little harm from dropping. In a test of the Marin team, in which the sequences grew from 4,000 to 65,000 tokens, the dropped tokens rose from 7% to 37%, and the loss stayed within 0.01 of that of a run without dropping [Architecture Decisions for Marin 535B-A23B, Derisking EP token dropping]. The author of the test nevertheless wanted to avoid so many dropped tokens in the main run [Architecture Decisions for Marin 535B-A23B, Derisking EP token dropping]. In this project the loss was evaluated without drops. In an earlier test the version that drops tokens had looked far worse than the other, but came out ahead once nothing was dropped in the evaluation [Architecture Decisions for Marin 535B-A23B, Derisking EP token dropping]. Switch Transformer, which sends each token to one of 128 experts, reached a fixed quality after 62.8 hours at a capacity factor of 1.0, 65.0 hours at 1.25, and 72.8 hours at 2.0 [Fedus et al. 2021, Table 1], because the smaller buffers made each step faster. The model with two experts for each token in the same table reached this quality soonest with the largest buffers instead, after 68.7 hours at 2.0 [Fedus et al. 2021, Table 1], 80.7 at 1.25 [Fedus et al. 2021, Table 1], and 80.1 at 1.0 [Fedus et al. 2021, Table 1]. The quality after an equal number of steps was slightly lower at 1.0 for both. The same paper calls a low rate of dropped tokens important for larger expert models, and reports that typically less than 1% were dropped [Fedus et al. 2021, Section 2.2 Efficient Sparse Routing], and it found no benefit in sending the surplus tokens to another expert [Fedus et al. 2021, Appendix B Preventing Token Dropping with No-Token-Left-Behind]. The studies thus disagree on how much a dropped token costs. They differ in size, in the number of active experts, in the evenness of the load, and in whether tokens are also dropped when the model is evaluated. Where good balancing makes it affordable to keep all tokens, as in DeepSeek-V3, the question does not arise.

## 2. Number and size of the experts

**In short.** Three numbers describe an expert layer: how many experts it stores, how many a token uses, and how large each one is. At equal operations for each token, more experts lower the loss, while memory and traffic grow. The best share of active experts depends on what is limited: with a limit on compute alone more sparsity helped, while with a limit on memory as well too much sparsity harmed models that were small for the compute spent on them. Many small experts usually do better than a few large ones up to a point, which has to be measured in one stated unit. A shared expert helped some models and not others. It mattered more in one report when every layer had experts than when expert layers alternated with dense ones, so it is a setting to test. Every active expert receives a copy of the token, so traffic between accelerators grows with their number, and some newer models narrow the copies to pay for more experts.

The design of an expert layer leaves three numbers open: the number of routed experts $E$, the number $k_E$ that a token uses, and the size of each expert. The first two give the *sparsity*, $E/k_E$, and its inverse, the *active share* of the experts, $k_E/E$.

### Total number of experts

At a fixed number of active experts, adding experts adds parameters at almost no cost in operations. In small runs of Kimi K2 with the active parameters held fixed, more experts consistently lowered both the training and the validation loss [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture, ‘Sparsity Scaling Law’]. By the law fitted to such runs, a sparsity of 48 needs 1.69, 1.39, and 1.15 times fewer operations than sparsities of 8, 16, and 32 [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture, ‘Sparsity Scaling Law’] to reach a validation loss of 1.5. Tian et al. fitted a law for the compute that an expert model saves against a dense one at equal loss. The saving grows as the active share falls, but each further increase of the sparsity brings less [Tian et al. 2025, Section 4.2 Scaling Laws for MoE Efficiency Leverage, ‘Interaction of Efficiency Leverage…]. The cost of placing and reaching the experts grows at the same time. Kimi chose the highest of these four values, 48, as a compromise between performance and cost [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture, ‘Sparsity Scaling Law’].

How far to go depends on what is limited. Abnar et al. trained models with different totals and sparsities at equal compute, from $3 \times 10^{19}$ to $10^{21}$ operations for each run, which is small beside the runs of large models. With a limit on compute alone, sparser models with more parameters in total did better [Abnar et al. 2025, Section 2.2 Optimal Sparsity Level for Fixed Model Size].

A limit on memory fixes the total number of parameters as well, and then more sparsity is a trade. Fewer parameters work on each token, but the token becomes cheaper, so that the same compute pays for more tokens. Which side wins depended on the size of the model. A model that is small for its compute already sees many tokens and gains little from more of them (our explanation). Such a model became worse when its sparsity passed a threshold, while a model that is large for its compute kept gaining [Abnar et al. 2025, Section 6 Discussion]. Two limits of the study matter for a decision. It counts operations only, and leaves out the memory and traffic of the experts. The loss is also not the whole result. On most tasks, models of similar loss did about equally well at any sparsity [Abnar et al. 2025, Section 6 Discussion], but on reading comprehension, denser models did better than sparser ones of similar loss [Abnar et al. 2025, Section 6 Discussion].

Zhao et al. fixed the number of training tokens instead of the compute, so that a sparser model gained no additional tokens. At a fixed total, the loss first fell and then rose again as the share of active parameters grew [Zhao et al. 2025c, Section 4.2 Impact of Activated Model Size N a Na]. The result holds for one way of raising the share, in which the experts became larger and fewer [Zhao et al. 2025c, Section 4.2 Impact of Activated Model Size N a Na] and the number selected stayed the same. If more experts are selected instead, the authors expect that the loss generally falls [Zhao et al. 2025c, Appendix F Derivation of Theoretical and Practical Optimal N a / N Na/N]. Their fitted law places the lowest loss at a share of active parameters of 40% for a model of 30B parameters and 22% for one of 671B [Zhao et al. 2025c, Section 5.3 Implication-3: Optimal Activated Parameter Ratio N a / N Na/N]. DeepSeek-V3 uses 5.5%. The authors do not advise every model to go as far as the optimum. Near it the last gains are small and their cost keeps rising [Zhao et al. 2025c, Section 5.3 Implication-3: Optimal Activated Parameter Ratio N a / N Na/N], so they also give lower shares, beyond which one more percentage point of active parameters lowers the loss by less than a chosen threshold. For DeepSeek-V3.1, which has the same two counts as DeepSeek-V3, this share is 12% at a threshold of 0.001 and 5% at one of 0.005 [Zhao et al. 2025c, Table 4]. DeepSeek-V3 therefore agrees with the looser threshold only. Over all the models that they consider, the looser threshold gives 5 to 9% [Zhao et al. 2025c, Section 1 Introduction].

> **Calculation.** Share of active parameters in DeepSeek-V3: 37 ÷ 671 = 5.5%

A third study, by Wan et al., leaves the sparsity alone. All its models have 288 routed experts, 8 of them active, which fixes the sparsity [Wan et al. 2026, Appendix B Rationale behind choices of K K and N e Ne]. What changes is how much of the model stands in its experts, and with it the ratio of total to active parameters. At a fixed number of operations for each token, the loss rose sharply when this ratio came near 1, as in a dense model, and was almost flat between 18 and 25 [Wan et al. 2026, Section 5.3 Results and scaling laws derivation]. The ratio is 18 in DeepSeek-V3 and 32 in Kimi K2.

> **Calculation.** Total against active parameters: DeepSeek-V3: 671 ÷ 37 = 18; Kimi K2: 1,040 ÷ 32.6 = 32

The three studies rest on small runs, hold different quantities fixed, and arrive at different best values. None of their numbers can therefore be carried over to a large model without a test.

**To remember.** More experts lower the loss at equal operations, while memory and traffic grow with them. If compute is the limit, choose the sparsity at which the remaining gain no longer pays for the memory and traffic. If the total number of parameters is the limit, look for the best sparsity by experiment, because too much of it harms a model that is small for its compute.

### Size of an expert

The size of an expert can be chosen separately from the number active. DeepSeekMoE named two weaknesses of a layer with few large experts: a large expert receives tokens of many unrelated kinds, and knowledge that all tokens need is learned again in every expert [Dai et al. 2024a, Section 1 Introduction]. Its remedy is to divide each expert into $m$ smaller ones with $1/m$ of the inner width [Dai et al. 2024a, Section 3.1 Fine-Grained Expert Segmentation], and to select $m$ times as many. The operations for a token stay the same, but the experts can be combined in many more ways. In its ablations, each further division improved the performance of the model [Dai et al. 2024a, Section 4.4 Ablation Studies, ‘Fine-Grained Expert Segmentation’]. The makers of MiniMax-M2 compared 32 experts, 2 of them active, with 128 smaller ones, 8 of them active, at 17.8B parameters and 500B training tokens. With the smaller experts, the score on MATH rose from 19.6 to 24.1 [Chen et al. 2026i, Table 1], and those on the four other benchmarks rose as well.

The number by which an expert is smaller is its expert granularity. Studies define it with different reference sizes, which differ by a factor of two, so a statement about the best granularity is meaningful only with its definition (box below). Here it is $2h$, twice the width of the model, divided by the inner width of an expert, the unit of Tian et al.

In the units of Tian et al., the experts of DeepSeek-V3 have a granularity of 7. Tian et al. found, in models trained on more tokens than the compute-optimal number, a loss that first falls and then rises with granularity, and an optimum that changed little and lay near 12 in their experiments [Tian et al. 2025, Section 4.1 Empirical Study on the Interplay between Efficiency Leverage and MoE Architec…]. The earlier law of Krajewski et al. found the loss falling throughout, and Lecture 3.0 §5 describes why the two laws differ.

> **Calculation.** Granularity of the experts of DeepSeek-V3: 2 × 7,168 ÷ 2,048 = 7

Smaller experts also cost efficiency. DeepSeekMoE 16B stopped at a quarter of a standard network because very small experts may make the computation less efficient [Dai et al. 2024a, Section 5.1 Experimental Setup, ‘Model Settings’]: small matrices keep the matrix units of an accelerator less busy, and more experts mean more routing work.

**To remember.** Smaller experts help up to a point. Compare granularities only in one stated unit, and count the lower efficiency of small matrices against the gain.

### Shared experts

A shared expert is meant to take in what all tokens need: every token passes through it, and one routed expert fewer is selected in exchange [Dai et al. 2024a, Section 3.2 Shared Expert Isolation]. Whether a model is better with one is disputed.

Microsoft’s report on MAI-Thinking-1 names one condition, the place of the expert layers in the model. When every layer had experts, its models relied much more on shared experts, and when expert layers alternated with dense ones, adding shared experts brought little or no benefit [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.1 Model Architecture]. The dense layers may already take in what all tokens need (our reading).

For models with experts in every layer, the report gives numbers. Exchanging one of 8 active routed experts for a shared one raised the efficiency in operations, measured against the design with alternating layers, from 0.94 to 1.03 [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.2.1 Scaling Ladder]. To reach the same loss, the version without a shared expert thus needed about 10% more operations. In training time, both stayed behind the alternating design (see Lecture 3.0 §6).

> **Calculation.** Operations with and without a shared expert: Efficiency against the same baseline: 1.03 with, 0.94 without; Without against with: 1.03 ÷ 0.94 = 1.10, or 10% more; With against without: 0.94 ÷ 1.03 = 0.91, or 9% fewer

The condition does not settle the matter, because reports on models with experts in every layer also differ among themselves, as the table shows. Most of its results are given without a measure of chance. The first six rows come from the makers of the models named there.

| Report                                     | Models                                                                                                                                                                                    | Layers with experts                                                                            | Effect of shared experts                                                                                                                                                                                                                              |
|:-------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| MAI-Thinking-1                             | 0.4B [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.1 Model Architecture] to 2.6B active [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.1 Model Architecture] | every layer                                                                                    | about 9% fewer operations for the same loss                                                                                                                                                                                                           |
| MAI-Thinking-1                             | not stated                                                                                                                                                                                | alternating with dense layers                                                                  | little or none, without numbers                                                                                                                                                                                                                       |
| DeepSeekMoE (Dai et al. 2024a)             | 2B                                                                                                                                                                                        | every layer [Dai et al. 2024a, Section 4.1 Experimental Setup, ‘Model Settings’]               | better on a majority of benchmarks [Dai et al. 2024a, Section 4.4 Ablation Studies, ‘Shared Expert Isolation’]                                                                                                                                        |
| OLMoE (Muennighoff et al. 2024)            | not stated for the test                                                                                                                                                                   | every layer in the final model [Muennighoff et al. 2024, Section 1 Introduction]               | slightly worse [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.3 Shared Experts’]                                                                                                                                       |
| Mellum 2 (Kojic et al. 2026 (Mellum2))     | not stated for the test                                                                                                                                                                   | every layer in the final model [Kojic et al. 2026 (Mellum2), A.2 MoE Architecture Exploration] | no measurable gain, and slower inference [Kojic et al. 2026 (Mellum2), A.2 MoE Architecture Exploration]                                                                                                                                              |
| Solar Open (Park et al. 2026 (Solar Open)) | 10B, 1B active [Park et al. 2026 (Solar Open), Section 2.2 Mixture-of-Experts Architecture, ‘Architectural Design Process’]                                                               | not stated for the test                                                                        | better with one, at the same throughput [Park et al. 2026 (Solar Open), Section 2.2 Mixture-of-Experts Architecture, ‘Architectural Design Process’]                                                                                                  |
| Tian et al. (Tian et al. 2025)             | up to 28B in the whole study                                                                                                                                                              | not stated for the test                                                                        | usually better than none [Tian et al. 2025, Section 4.1 Empirical Study on the Interplay between Efficiency Leverage and MoE Architec…], typically best with one [Tian et al. 2025, Section 4.2 Scaling Laws for MoE Efficiency Leverage]             |
| Zhao et al. (Zhao et al. 2025c)            | mostly below 4B                                                                                                                                                                           | not stated                                                                                     | significantly better than none [Zhao et al. 2025c, Section 4.5 Extended Joint MoE Scaling Law with Shared Expert Ratio S S]                                                                                                                           |
| Nguyen et al. (Nguyen et al. 2024)         | 0.68B                                                                                                                                                                                     | not stated                                                                                     | no gain in perplexity: 9.51 without [Nguyen et al. 2024, Table 2] and 9.52 with them [Nguyen et al. 2024, Table 2] for softmax scores, 9.46 without [Nguyen et al. 2024, Table 2] and 9.49 with them [Nguyen et al. 2024, Table 2] for sigmoid scores |
| Peng et al. (Peng et al. 2026b)            | width of 128 [Peng et al. 2026b, Section 4.1 Experimental setup and stable proxy-training recipe, ‘Model families’]                                                                       | not stated                                                                                     | loss higher with each one added [Peng et al. 2026b, Section 4.2 Transfer across all MoE scaling axes]                                                                                                                                                 |

The tests also differ in how the shared expert was added. In DeepSeekMoE and OLMoE it took the place of a routed one, at equal parameters and operations. In Mellum 2 it came on top of the 8 selected experts, which explains the slower inference. The makers of OLMoE see a cost in the exchange, since with one expert fixed, almost 90% of the possible combinations of experts disappear [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.3 Shared Experts’]. A third difference is the weight of the two parts in the sum. The makers of Step 3.5 Flash advise an explicit factor between the shared and the routed experts, because larger models find this balance less reliably by themselves [Huang et al. 2026h, Section 4.1 Training Stability, ‘4.1.2 Expert Collapse Beyond Routing Collapse’].

Where shared experts help, their number matters little near its best value, while a large share can raise the loss again. In DeepSeekMoE, one, two, and four shared experts gave nearly the same loss, 1.808, 1.806, and 1.811 [Dai et al. 2024a, Section 4.4 Ablation Studies, ‘Ratios Between Shared and Routed Experts’]. Tian et al. found that with small training budgets a slightly larger share did better [Tian et al. 2025, Section 4.1 Empirical Study on the Interplay between Efficiency Leverage and MoE Architec…], and Zhao et al. that their share matters little near its best value [Zhao et al. 2025c, Section 4.5 Extended Joint MoE Scaling Law with Shared Expert Ratio S S]. Differences of this size are easily lost in chance: in the smallest models of Nguyen et al., with 0.15B parameters, the mean perplexities of three runs with softmax scores were 13.65 without and 13.58 with them [Nguyen et al. 2024, Table 4], about as far apart as the runs of one design.

The kind of model can matter too. For language models that generate by diffusion, Zhu et al. found a third of the active capacity in shared form to be best at every size that they tested [Zhu et al. 2026 (LLaDA MoE v2), Section 3.3 Scaling Law for MoE Architecture]. Practice is divided as well. DeepSeek-V3 and Kimi K2 have one shared expert and Kimi K3 has two, while the expert models of Qwen3 leave them out [Yang et al. 2025a, Section 2 Architecture].

One further result is often read as support and answers another question. When the shared expert of a trained DeepSeekMoE model was disabled and one more routed expert activated, the loss on the Pile rose from 1.808 to 2.414 [Dai et al. 2024a, Section 4.5 Analysis on Expert Specialization, ‘Shared Experts Are Irreplaceable by Route…], which the authors read as a sign that it holds knowledge that the others lack. This is what a trained model loses, and not what a model trained without a shared expert would lose.

**To remember.** Decide on a shared expert by small runs of your own design. In one report it helped when every layer had experts, and hardly when expert layers alternated with dense ones, but reports on models with experts in every layer disagree. Compare at equal operations, and start with a single shared expert.

### Traffic between accelerators

The experts of a large model are spread over many accelerators, and each active expert receives a copy of the token’s full vector of width $h$. The values sent for one token and one layer are therefore the number of active experts times the width, and more active experts mean more traffic. DeepSeek-V3 limited each token to experts on four servers for this reason, as Lecture 1.2 §7 explains.

*Latent experts* lower the width instead. A matrix first projects the token to a narrower width, the routed experts read and write vectors of that width, and a second matrix projects their sum back. In the original design, by NVIDIA, this divides the traffic of a standard expert layer by $\alpha$ [Elango et al. 2026, Section 3 LatentMoE Architecture], where $\alpha$ is the ratio of the two widths.

Kimi K2 sends each token to 8 experts at its full width. Its successor Kimi K3 uses 16 experts at a latent width of 3,584, half of the model width [Team et al. 2026b, Table 1]. Both send 57,344 values in each direction, so K3 doubled the active experts at unchanged traffic for each layer. At full width it would send twice as many. Figure 1 draws both designs, and that of DeepSeek-V3.

> **Calculation.** Values sent for one token in one layer, in each direction: Kimi K2: 8 experts × 7,168 = 57,344; Kimi K3: 16 experts × 3,584 = 57,344; Kimi K3 at full width: 16 × 7,168 = 114,688

**Figure 1.** Each line carries one copy of a token to one active expert and one result back. Kimi K3 first halves the vector, and can therefore send it to 16 experts for the traffic of 8. *Try:* Kimi K2 and DeepSeek-V3, whose copies have the full width. *Simplified:* shared experts are not drawn. How many copies cross between accelerators depends on where the experts are placed (see Lecture 4.4).

NVIDIA’s design gained accuracy at 95B parameters without a normalisation in this narrow path (§8). Kimi K3 and Marin added one, because their activations grew too large or quality was lost without it (box below).

**To remember.** The values a token sends are its active experts times their input width. A narrower input pays for more experts, but test whether the narrow path needs a normalisation.

Starting from a dense model

An expert model need not begin with random weights. In *upcycling*, a trained dense model is converted: some of its feed-forward networks are replaced by expert layers in which every expert begins as a copy of the original network, the router starts from random weights, and training continues [Komatsuzaki et al. 2022, Section 3 The Upcycling Algorithm]. The copies become different because the router sends them different tokens [Komatsuzaki et al. 2022, Section 4.2 Experimental Results, ‘4.2.2 Ablations’].

This saves compute at first, and two studies disagree on how long. Both express the compute that an expert model trained from the beginning needs to catch up, as a share of the compute already spent on the dense model.

| Study              | Dense model                                      |                                                                                               Share needed to catch up |
|:-------------------|:-------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------:|
| Komatsuzaki et al. | T5 Base, with encoder and decoder                |                           about 120% [Komatsuzaki et al. 2022, Section 4.2 Experimental Results, ‘4.2.1 Core results’] |
| OLMoE              | a decoder of 1B parameters, trained on 2T tokens | 25%, or 500B tokens [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.5 Sparse Upcycling’] |

From about 600B tokens on, the OLMoE model trained from the beginning was the better one. The makers of OLMoE name two possible reasons for the difference: the other study used another kind of model and of routing, and their own dense model had been trained for unusually long. They also point to a lasting restriction: the new model inherits settings of the dense one, such as its normalisation and initial weights [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.5 Sparse Upcycling’].

The same idea can enlarge an existing expert model. K-EXAONE 2.0 was made from a smaller expert model by going from 48 to 78 layers and from 128 to 256 experts [Choi et al. 2026, Section 2.2 Model Upcycling]. There each expert was copied together with its row of the router, and two such copies receive identical gradients and never become different, so noise was added to them [Choi et al. 2026, Section 2.2 Model Upcycling, ‘Width up-scaling’].

**To remember.** Starting from a trained dense model saves compute at first. The longer the expert model will be trained, the less the start is worth, so compare the planned run with the compute already spent on the dense model.

Three definitions of granularity

Studies define it with different reference sizes. Krajewski et al. (Krajewski et al. 2024), whom Tian et al. cite as Ludziejewski et al., divide the inner width of a dense feed-forward network, usually $4h$, by that of an expert. Tian et al. divide $2h$ by it, so that the same expert has half the granularity in their units that it has in those of Krajewski et al.: in the notation of Tian et al., $G=2d_{\text{model}}/d_{\text{expert}}$ replaces $G=4d_{\text{model}}/d_{\text{expert}}$, to agree with the practice of leading models [Tian et al. 2025, Section 6.1 Comparison with Previous Works, ‘Comparison with Ludziejewski et al. (2024)’]. A third paper calls granularity the count of active experts for a token [Boix-Adsera and Rigollet 2025, Section 1 Introduction]. Tian et al. give their optimum as about 12 in one place and as between 8 and 12 [Tian et al. 2025, Section 1 Introduction] in another.

**To remember.** State the unit of granularity with every value. The units of Krajewski et al. and Tian et al. differ by a factor of two.

Normalising the narrow path

Kimi reports that the series of matrices on the path through the routed experts, at 2.8T parameters, made the activations on this path explode [Team et al. 2026b, Section 2.3 Stable LatentMoE]. Kimi K3 therefore normalises the sum of the experts’ outputs before the second projection, and uses an activation function with bounded values [Team et al. 2026b, Section 2.3 Stable LatentMoE]. Marin, an open project that trained a 535B model, first saw in small tests a compute efficiency of 0.74–0.75 [Architecture Decisions for Marin 535B-A23B, Normalized latent MoE]: the baseline reached the same loss with three quarters of the compute. The author links this to the initial values of the two projections, which scaled the path by 0.25 [Architecture Decisions for Marin 535B-A23B, Normalized latent MoE], so the result does not show a fault of latent experts in general. With a learnable normalisation of the latent vector it measured 1.25 times the compute efficiency [Architecture Decisions for Marin 535B-A23B, Normalized latent MoE] against, in our reading, the version without it. This would still leave the design slightly behind the baseline in loss for the same compute. Marin kept it for the halved traffic [Architecture Decisions for Marin 535B-A23B, Normalized latent MoE].

> **Calculation.** Latent experts of Marin against the baseline: 0.745 × 1.25 = 0.93 of the baseline’s compute efficiency

**To remember.** Test a narrow path with and without a normalisation of the latent vector, against a baseline that is trained with the same compute.

Parameters in lookup tables

Experts are one way to store parameters that a token does not use. A table of vectors is another. In DeepSeek’s module Engram, the last two to $n$ tokens at each position (an n-gram) are hashed, each hash selects one row of a table, and a gate decides how much of the fetched vector enters the residual stream. Unlike a router, the table does not need the hidden state. Which rows will be read is known before the forward pass begins [Cheng et al. 2026b, Section 2.5 System Efficiency: Decoupling Compute and Memory], so the tables can stay in the memory of the host and the rows can be fetched in advance.

DeepSeek-V4.1-Flash holds 196B parameters in two such modules [DeepSeek-AI et al. 2026b, Section 2.4 Efficient Architectural Extensions, ‘2.4.2 Engram’], of which a token reads 48 rows. Qwen4-35B-A3B has 35B parameters with 3B active, and a further 20B in n-gram embeddings [Qwen Team 2026, Qwen4-35B-A3B model card, Model Overview].

> **Calculation.** Parameters in the tables of DeepSeek-V4.1-Flash: 2 modules × 3 lengths × 8 hashes × 16 million rows × 256 values = 197 billion; Read by one token: 2 × 3 × 8 = 48 rows, or 12,288 values

Whether a table is worth parameters taken from the experts is disputed. At a fixed total, both laboratories found the lowest loss at a similar share, each counted in its own way. In models of about 10B parameters, DeepSeek saw the validation loss fall from 1.7248 to 1.7109 with 20 to 25% of the inactive parameters in the table [Cheng et al. 2026b, Section 3.1 Optimal Allocation Ratio Between MoE and Engram, ‘Results and Analysis’], and Qwen saw 1.202 fall to 1.197 with 25% of the parameters in the table, and rise again to 1.201 at 50% [Qiu et al. 2026c, Table 8], a result it calls consistent with the earlier one [Qiu et al. 2026c, Section 2.3 N-gram Embedding, ‘Allocation under Fixed Parameter Budget’]. On benchmarks they differ. DeepSeek reports MMLU from 57.4 to 60.4 [Cheng et al. 2026b, Table 1] at 26.7B total parameters, whereas Qwen finds no clear gain on benchmarks over the model that has experts only [Qiu et al. 2026c, Section 2.3 N-gram Embedding, ‘Allocation under Fixed Parameter Budget’]. The two settings differ in size, training length, and placement of the tables, and neither repeated its runs, so the cause of the disagreement is not known.

**To remember.** A lookup table adds parameters without traffic between experts, although its rows have to be fetched from wherever the table is held, in inference the memory of the host. At a fixed total its value on benchmarks is disputed.

Configurations of four models

The successors of the running example changed the three numbers in different directions. Sparsity is the ratio of routed experts to active ones.

> **Calculation.** Sparsity of four models: DeepSeek-V3: 256 ÷ 8 = 32; Kimi K2: 384 ÷ 8 = 48; DeepSeek-V4.1-Flash: 384 ÷ 6 = 64; Kimi K3: 896 ÷ 16 = 56

| Model               | Routed experts | Active | Shared | Sparsity | Inner width of an expert | Total and active parameters      |
|:--------------------|---------------:|-------:|-------:|---------:|:-------------------------|:---------------------------------|
| DeepSeek-V3         |            256 |      8 |      1 |       32 | 2,048                    | 671B and 37B                     |
| Kimi K2             |            384 |      8 |      1 |       48 | 2,048                    | 1.04T and 32.6B                  |
| DeepSeek-V4.1-Flash |            384 |      6 |      1 |       64 | 2,304                    | 552B and 16B, and 196B in tables |
| Kimi K3             |            896 |     16 |      2 |       56 | 3,072, input 3,584       | 2.78T and 104B                   |

*Sources:* Kimi K2 has a model width of 7168 and experts with an inner width of 2048 [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture]. DeepSeek-V4.1-Flash has 384 routed experts of inner width 2304, 6 of them active for a token, and 1 shared expert in each expert layer [DeepSeek-AI et al. 2026b, Section 4.2 Pre-Training Setups, ‘4.2.1 Model Setups’]. Kimi K3 has 2.78T total, 104.2B activated [Team et al. 2026b, Table 1].

Both successors are sparser than their predecessors, but DeepSeek selects fewer experts than before and Kimi twice as many.

**To remember.** Both successors are sparser than the running examples. The number of active experts moved in both directions, so neither count follows from the other.

## 3. Load balancing

**In short.** A router left to itself can send more and more tokens to a few experts, which then learn more and attract still more tokens. The other experts stay untrained, and the busiest one sets the time of the step. The classical remedy adds a penalty for uneven loads to the loss. It works if its weight is moderate. A strong penalty lowered the quality of the model in several studies, and in two small tests one that asks for an even load within every single sequence was slightly worse than one for a whole batch, a result that other reports partly confirm and partly contradict. DeepSeek-V3 adds instead a small number for each expert, a bias, to the scores used for the selection only, and adjusts it after each step from the loads of that step. The bias steers the choice without a gradient of its own.

Nothing in the router makes the loads of the experts equal, and uneven loads cost twice, in quality and in time. Large models correct them in one of two ways, by an additional loss or by a bias.

### Why a router becomes uneven

A router is trained like the rest of the model, and nothing in this training asks for an even load (§1). Shazeer et al. observed in their models that a small group of experts came to dominate for every input. They explain this by a feedback: whichever experts are chosen more often also learn faster, which makes them still more likely to be chosen [Shazeer et al. 2017, Section 4 Balancing Expert Utilization]. This state is called *routing collapse*. In a test of OLMoE without a correcting force, all tokens went to one expert of the first layer at the beginning, and most of the other experts there remained almost unused [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.6 Load Balancing Loss’].

Uneven loads also cost time. The tokens of an expert are computed on the accelerator that holds it, and the other accelerators wait for the busiest one, so that an unbalanced load makes the computation less efficient when the experts are spread over accelerators [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘Auxiliary-Loss-Free Load Balancing’]. Balance is measured by the *maximal violation* (MaxVio), the excess of the busiest expert over the balanced load, divided by that load: 0 means that the busiest expert has exactly its share, and 1 that it has twice its share.

**To remember.** Uneven loads can reinforce themselves, and they waste parameters as well as time. A router needs a force that pushes towards balance.

### Balancing by an additional loss

The classical remedy adds an *auxiliary loss* to the loss of the predictions. For each expert it multiplies the share of tokens that the expert received by the average score that the router gave it, and sums over the experts. Its gradient lowers the scores of experts that are both chosen often and rated highly, and thus pushes towards an even load. The value of the sum does not measure the balance, however, since an uneven load can also give a smaller sum.

> **Calculation.** An uneven load with a smaller sum: Two experts, four tokens. An even load with equal scores: 0.5 × 0.5 + 0.5 × 0.5 = 0.50; Uneven: three tokens go to expert 1 with scores of 0.51 and 0.49, and one to expert 2 with 0.01 and 0.99; Average scores: (3 × 0.51 + 0.01) ÷ 4 = 0.385 and 0.615; 0.75 × 0.385 + 0.25 × 0.615 = 0.44

The weight is a compromise. Wang et al. varied it at 1B parameters and found that a small weight lets the routing collapse, while a large one keeps the load even at a notable cost in the quality of the model [Wang et al. 2024a, Section 2.2 Auxiliary Loss for Load Balance, ‘The Dilemma Between Load Balance and Model…]. The makers of DeepSeekMoE kept the weight of their 16B model at 0.001 and state, without numbers, that a higher one would lower the performance of their model [Dai et al. 2024a, Section 5.1 Experimental Setup, ‘Training Settings’]. In SwinV2-S, a model that classifies images, with 32 experts and trained on ImageNet-22K, accuracy was 37.3% at a weight of $10^{-3}$, 37.8% at $10^{-2}$, and 34.7% at 1 [Hwang et al. 2022, Table 1].

A moderate weight can be free of this cost. Switch Transformer tried values from $10^{-1}$ to $10^{-5}$ and reports that $10^{-2}$ balanced the load quickly without interfering with the training loss [Fedus et al. 2021, Section 2.2 Efficient Sparse Routing]. The makers of OLMoE compared a weight of the same size with no balancing at all, and the model with the additional loss was better after only a few billion tokens [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.6 Load Balancing Loss’]. In this test the loss was thus worth more than it cost, which does not show that it costs nothing. The makers themselves note that it makes the model less flexible, because all experts have to be used about equally [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.6 Load Balancing Loss’].

Yet $10^{-2}$ is also the largest weight that Wang et al. tried, so the value of the weight alone does not explain why the studies differ. A second setting is the set of tokens over which the load is counted. Wang et al. define the loss for one sequence [Wang et al. 2024a, Section 2.2 Auxiliary Loss for Load Balance, ‘Auxiliary Loss’], and Switch Transformer for a whole batch [Fedus et al. 2021, Section 2.2 Efficient Sparse Routing]. A loss for one sequence asks even a text on a single subject to use all experts equally. The makers of DeepSeek-V3 expect that the looser demand on a whole batch lets the experts specialise in different domains [DeepSeek-AI et al. 2024b, Section 4.5 Discussion, ‘4.5.3 Batch-Wise Load Balance VS. Sequence-Wise Load Balance’], and they tested the difference. At 1B parameters, the validation loss was 2.258 with a loss for each sequence, 2.253 with a loss for the whole batch, and 2.253 with the bias described next [DeepSeek-AI et al. 2024b, Section 4.5 Discussion, ‘4.5.3 Batch-Wise Load Balance VS. Sequence-Wise Load Balance’], and the result at 3B was similar. The last two are equal when they balance the batch about equally well [DeepSeek-AI et al. 2024b, Section 4.5 Discussion, ‘4.5.3 Batch-Wise Load Balance VS. Sequence-Wise Load Balance’]. The advantage over the loss for each sequence is small, 0.005 at both sizes. In these two tests, the cost thus came from the demand for an even load in every sequence, and not from the additional gradient as such (our reading).

These are two tests of one developer, on models of 1B and 3B parameters. Other reports, none of which gives numbers for this comparison, point in both directions. Microsoft’s report on MAI-Thinking-1 states that the tokens over which the load is counted mattered much more than the type of loss, and that a loss counted over the whole batch did about as well as the bias [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.1 Model Architecture]. The makers of A.X K2 also count the load over the whole batch, but this loss alone did not lower the excess of the busiest expert enough [Baek et al. 2026, Section 3.6 Hyperparameters], so they keep a bias beside it. The makers of ST-MoE found the opposite. They usually counted the load over a group of 2 to 4 sequences. When they counted it over all groups in their multilingual models, the balance and the model usually became worse [Zoph et al. 2022, Section 7.3 Multilingual Experts Specialize, But Not by Language].

One possible reason is the treatment of surplus tokens. ST-MoE limits the number of tokens that an expert accepts and drops the rest (§1), while Microsoft’s model drops none. Microsoft observed that the best way of balancing can depend on this limit [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.1 Model Architecture]. That this explains the result of ST-MoE is our conjecture.

**To remember.** An auxiliary loss balances through the gradient, which also has to serve the prediction. Give it a moderate weight, because too small a value fails to balance and too large a value costs quality. Test also over which tokens it counts the load. The whole batch was slightly better than the single sequence in two small tests, and a second developer reports a clear effect of this choice without numbers. A third found a wider count worse, in models that drop tokens.

### Balancing by a bias

DeepSeek-V3 adopts the method of Wang et al. and adds a bias for each expert to the scores that decide the selection [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘Auxiliary-Loss-Free Load Balancing’]. Two properties make the method work. First, the bias changes which experts are selected, but not how much their outputs count, because the gate weights are computed from the scores without the bias [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘Auxiliary-Loss-Free Load Balancing’]. It is not part of the loss and adds no gradient. Second, it is adjusted by a fixed small step, written $u_{\mathrm{b}}$: after each training step, the bias of an overloaded expert is lowered and that of an underloaded expert is raised [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘Auxiliary-Loss-Free Load Balancing’].

The update uses loads that have already been observed. If the load of the current sequence were used, a token’s choice of experts would depend on the tokens after it [Wang et al. 2024a, Section 3 Auxiliary-Loss-Free Load Balancing Strategy], which a model that predicts the next token must not see.

Figure 2 simulates the update for an invented router with 16 experts. Each token selects 2 of them, and a batch has 512 tokens, so that the balanced load is 64 tokens for each expert. The router prefers some experts to others by a fixed amount. Without the bias, the busiest expert receives about three times its share in every batch, 186 tokens instead of 64 in the first. With the bias, its excess falls below 0.3 of its share within a few dozen batches.

> **Calculation.** Load of the busiest expert in the figure: Balanced load: 2 × 512 ÷ 16 = 64 tokens; An excess of 1.9: (1 + 1.9) × 64 = 186 tokens

**Figure 2.** A bias for each expert removes most of the uneven load of a simulated router. Above: tokens of each expert in one batch, with the balanced load dashed and the excess in magenta. Below: the excess of the busiest expert over 300 batches. *Try:* a step of 0.001, which balances slowly, and one of 0.03, which overshoots. *Simplified:* the preferences of the router are fixed, whereas in training they change.

At 1B parameters, the bias gave a perplexity of 9.50 and a MaxVio of 0.04, against 9.56 and 0.72 with the auxiliary loss [Wang et al. 2024a, Table 2], and the result at 3B was similar. A lower perplexity means a better prediction. As in the figure, a step that is too small converges slowly, and one that is too large makes the biases fluctuate [Wang et al. 2024a, Section 4.3 Empirical Studies on Bias Update Algorithm, ‘Update rate’]. DeepSeek-V3 uses a step of 0.001 for the first 14.3T tokens and of 0 for the last 500B [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’]. Beside the bias it keeps an auxiliary loss with a very small weight (box below).

The makers of DeepSeek-V3 compared the bias with auxiliary losses also in models of 15.7B and 228.7B parameters. These losses had the strengths used in DeepSeek-V2-Lite and DeepSeek-V2 [DeepSeek-AI et al. 2024b, Section 4.5 Discussion, ‘4.5.2 Ablation Studies for the Auxiliary-Loss-Free Balancin…’], earlier models of the same makers. The bias did better on most benchmarks. At the larger size, HumanEval rose from 40.2 to 46.3 [DeepSeek-AI et al. 2024b, Table 5], while MMLU fell from 68.3 to 67.2 [DeepSeek-AI et al. 2024b, Table 5]. The result does not show which loss was at fault. DeepSeek-V2 was trained with three additional losses, for the load of the experts, the load of the devices, and the traffic between them [DeepSeek-AI et al. 2024a, Section 2.2 DeepSeekMoE: Training Strong Models at Economical Costs, ‘2.2.3 Auxiliary Los…], and counted the first within one sequence [DeepSeek-AI et al. 2024a, Section 2.2 DeepSeekMoE: Training Strong Models at Economical Costs, ‘Expert-Level Balanc…]. The larger baseline probably had all three (our reading, since the report on DeepSeek-V3 names only their strengths). A comparison with a loss for the whole batch is not given at these sizes.

**To remember.** A bias changes the choice of experts and not the weight of their outputs, so it balances without a competing gradient. Update it from past loads only, and test the size of its step. In quality it was better than a loss for each sequence in small models, better on most benchmarks than the older losses of the same developer in larger ones, and equal to a loss for the whole batch in two small tests.

Formulas of the two methods

For $E$ experts, $k_E$ selected for each token, and a batch of $n_{\mathrm{batch}}$ tokens, the auxiliary loss is

$$
\begin{gathered}
\mathcal L_{\mathrm{bal}} = \alpha_{\mathrm{bal}} \sum_{i=1}^{E} F_i\,\bar\pi_i, \\
F_i = \frac{E}{k_E\, n_{\mathrm{batch}}} \sum_{t} \mathbb 1\big(i \in \mathrm{Topk}_t\big), \\
\bar\pi_i = \frac{1}{n_{\mathrm{batch}}} \sum_t \pi_{i,t}.
\end{gathered}
$$

$F_i$, the normalised share of tokens of expert $i$, is 1 when the load is even. It comes from a selection and has no gradient, so the gradient flows only through the average score $\bar\pi_i$. ST-MoE writes the same loss for one selected expert as $\text{loss}=\alpha\cdot N\cdot\sum_{i=1}^{N}f_{i}\cdot P_{i}$ [Zoph et al. 2022, Appendix A Token Load Balance Description]. ST-MoE weights it with $\alpha=10^{-2}$, a value large enough to balance the load and small enough not to dominate the main objective, the cross-entropy [Zoph et al. 2022, Appendix A Token Load Balance Description]. When the scores are sigmoids, DeepSeek-V3 uses in this loss scores normalised over all experts, $s'_{i,t} = s_{i,t}/\sum_j s_{j,t}$ in DeepSeek-V3’s notation [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘Complementary Sequence-Wise Auxiliary Loss’]. Without this division the loss could be lowered by shrinking all scores together (our reasoning). DeepSeek-V3 combines the two methods: beside the bias it keeps a complementary balance loss for each sequence [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘Complementary Sequence-Wise Auxiliary Loss’], with a weight of 0.0001, meant only to prevent extreme imbalance inside a sequence [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’], a hundred times smaller than ST-MoE’s.

The bias method selects with $\pi_{i,t} + \chi_i$ and computes the gate weights $\hat\pi_{i,t}$ from the scores $\pi_{i,t}$ alone. After each step, with $\mathrm{load}_i$ the tokens of expert $i$ and $\overline{\mathrm{load}} = k_E n_{\mathrm{batch}}/E$ the balanced load,

$$
\chi_i \leftarrow \chi_i + u_{\mathrm{b}}\,\mathrm{sign}\big(\overline{\mathrm{load}} - \mathrm{load}_i\big).
$$

The maximal violation is $\text{MaxVio}=\frac{\max_{i}\text{Load}_{i}-\overline{\text{Load}_{i}}}{\overline{\text{Load}_{i}}}$ [Wang et al. 2024a, Section 4.1 Experimental Setups, ‘Metrics’].

**To remember.** The auxiliary loss acts through the scores, the bias through the selection alone.

Faster balancing for many experts

A fixed step is either slow or restless, as Figure 2 shows, and more so with many hundreds of experts. Kimi K3, with 896 experts, therefore drops the step. Its *quantile balancing* derives the bias of each expert from a quantile of the router’s scores [Team et al. 2026b, Section 2.3 Stable LatentMoE, ‘2.3.3 Quantile Balancing’]: from the scores of the last batch it computes, for each expert, the bias with which it would have received exactly its share if the score needed for selection had stayed the same for every token [Team et al. 2026b, Section 2.3 Stable LatentMoE, ‘2.3.3 Quantile Balancing’]. Since all biases change together, the balance is close and not exact (our reading). Reflection’s Beam 2.0 does the same with 256 experts, because the fixed step can lag behind rapid shifts of the routing early in training [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation].

A quantile over a whole batch needs, taken literally, every score in one place. Kimi K3 approximates it with a histogram of 1,000 bins [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation], as Reflection describes it. Beam 2.0 computes it exactly with four rounds of distributed radix histograms of 256 bins [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation]: each round counts the scores by one of their four bytes and narrows the search to one bin, so that every expert sends 1,024 counts in all, about as many as the approximate method (our reading). Reflection reports a peak load per expert about 5 times lower early in training, and a stable load within 100 steps [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation], without naming the method it compared with.

**To remember.** With many hundreds of experts, consider setting the bias from the quantile of the scores, as two developers do, instead of moving it by a fixed step.

Two kinds of token

In a model that reads pictures, text and image tokens may prefer different experts. One bias for each expert balances only their sum, which may hide an imbalance within each kind [DeepSeek-AI et al. 2026b, Section 2.1 Overview, ‘Multimodal Auxiliary-loss-free Load Balancing for MoEs’]. DeepSeek-V4.1-Flash therefore keeps separate biases for text and for image tokens [DeepSeek-AI et al. 2026b, Section 2.1 Overview, ‘Multimodal Auxiliary-loss-free Load Balancing for MoEs’] and updates each from its own load. Youtu-VL 2.0 does the same with quantile balancing, with separate bias vectors for text and vision in every expert layer [Zhang et al. 2026 (Youtu-VL 2.0), Section 3.3 Modality-aware capacity, routing, and memory, ‘3.3.2 Modality-aware Quantile…], while all experts stay open to both kinds [Zhang et al. 2026 (Youtu-VL 2.0), Section 3.3 Modality-aware capacity, routing, and memory, ‘3.3.2 Modality-aware Quantile…]. Neither report gives a run without the separation. Baidu’s ERNIE 5.0 uses one router and one pool of experts for text, images, video, and audio, with no parameters or routing rules reserved for one kind of data [Wang et al. 2026 (ERNIE 5.0), Section 6.4 Discussion, ‘6.4.1 Modality-Agnostic Expert Routing’], and lowered the step of the bias from $1\times 10^{-4}$ in pretraining on sequences of 8K tokens [Wang et al. 2026 (ERNIE 5.0), Section 3.2 Training Recipe, ‘Stage 2: 32K&128K Mid-Training’] to a tenth of it in mid-training. Lecture 3.5 describes how pictures enter the model.

**To remember.** When tokens of different kinds share the experts, measure the load of each kind separately. Two reports also balance each kind separately, without a test of the alternative.

The router z-loss

A second additional loss concerns numerical stability rather than balance. A softmax router exponentiates its logits, and these additional exponentials in the router can enlarge rounding errors [Zoph et al. 2022, Section 3.4 Selecting a Precision Format: Trading Efficiency and Stability, ‘Sparse exper…]. In the largest models of ST-MoE, computing the router in 32-bit numbers did not suffice [Zoph et al. 2022, Section 3.3 Stability and Quality Tradeoffs when Constraining Activations and Gradients]. ST-MoE therefore adds the square of the logarithm of the sum of the exponentiated logits, which makes large logits of the router costly [Zoph et al. 2022, Section 3.3 Stability and Quality Tradeoffs when Constraining Activations and Gradients], with a weight of $c_{z}=0.001$, the value that gave the best model after pretraining in a sweep [Zoph et al. 2022, Section 3.3 Stability and Quality Tradeoffs when Constraining Activations and Gradients]. In its study of stability, the baseline was stable in 4 of 6 runs, while update clipping and the router z-loss were each stable in 3 of 3, but clipping lowered the quality, measured as negative log perplexity, from −1.755 to −4.206, against −1.741 with the z-loss [Zoph et al. 2022, Table 4]. Mellum 2 still combines its auxiliary loss with a z-loss of weight $10^{-3}$, added to stabilise the training [Kojic et al. 2026 (Mellum2), Section 3.4 Training Setup, ‘3.4.5 MoE-Specific Training’]. DeepSeek-V3, with sigmoid scores, does not mention it.

OLMoE confirms the benefit at 1.3B active parameters: a z-loss improved stability and quality and lowered the speed by 2% [Muennighoff et al. 2024, Section 4.1 MoE-specific Pretraining Settings, ‘4.1.7 Router Z-loss’].

**To remember.** For a softmax router, a small penalty on large logits improved stability in two studies, and in the first without the loss of quality that clipping brought.

#### Why the bias update converges (research level)

Han et al. analyse the update as an optimisation method. Assigning tokens to experts with an equal number each is an assignment problem. The biases are its dual variables, prices for the capacity of each expert, and the update is a primal-dual method for this problem that makes a single update in each training step, with a constant computing time [Han and Zhong 2025, Abstract]. In a simplified setting where the scores of the tokens stay the same in every iteration [Han and Zhong 2025, Section 2.1 Allocation Problem: Integer Program and Relaxation], they prove three results: a condition under which the Lagrangian objective improves monotonically, a rule of preference by which overloaded experts pass tokens to underloaded ones, and a guarantee that the load becomes approximately balanced [Han and Zhong 2025, Abstract]. A bound for random scores needs a step that decreases, unlike DeepSeek’s constant one (Han and Zhong 2025). These results explain why the update balances. They do not show that it preserves quality, and do not claim to. Softmax scores make the bias harder to tune, since their normalisation ties the scores together, so that the gap between two experts also changes with the scores of all others [Wang et al. 2024a, C.2 Loss-Free Load Balancing with Softmax Gate], one reason why the method and sigmoid scores appear together.

## 4. Multi-token prediction

**In short.** A language model is normally trained to predict only the next token. Multi-token prediction adds a small module that predicts, from the same position, also the token after it, and adds its error to the loss. In DeepSeek-V3 the module costs about 4% of the operations for a token by our estimate, raised most benchmarks in the authors’ ablation, one on code by far the most, and can be discarded after training. Two other developers saw some benchmarks rise and others stay or fall, and a third saw no significant benefit. Kept for generation, its guess is accepted 85 to 90% of the time. In 2026 some large models still train with such a module, while others leave it out and train a separate drafting model later.

Multi-token prediction changes the loss that every training step lowers, and not the experts. DeepSeek-V3 introduced it into a large model together with them.

### An additional target at each position

Gloeckle et al. proposed the idea in a simple form: at each position the model predicts the following $n$ tokens with $n$ independent output heads on a shared model [Gloeckle et al. 2024, Abstract]. Each head predicts a later token without knowing the tokens in between. The losses of all heads are added, so that every position provides several training targets instead of one.

DeepSeek-V3 predicts the additional tokens one after another instead [DeepSeek-AI et al. 2024b, Section 2.2 Multi-Token Prediction]. Its module receives the last hidden state of the main model and the embedding of the next token, which is known during training, and predicts the token after it with one additional layer [DeepSeek-AI et al. 2024b, Section 2.2 Multi-Token Prediction, ‘MTP Modules’]. The module shares the input embedding and the output layer with the main model (DeepSeek-AI et al. 2024b).

DeepSeek-V3 uses one module, so that each position predicts one token beyond the next [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Model Hyper-Parameters’]. Its loss has a weight of 0.3 for the first 10T tokens and of 0.1 for the remaining 4.8T [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’]. The report does not give the size of the module. Assuming that its layer is as large as an average layer of the main model, and a vocabulary of about 129,000 tokens (the report gives 128K [DeepSeek-AI et al. 2024b, Section 4.1 Data Construction]), it costs as much as about 1.6 billion active parameters, or about 4% of the operations for a token. More than half of this is the second use of the output layer, which adds no parameters.

> **Calculation.** Cost of one additional module: One layer: 37 billion ÷ 61 = 0.6 billion active parameters; Projection: 7,168 × 14,336 = 0.1 billion; Second pass through the output layer, for a vocabulary of about 129,000 tokens (assumed): 7,168 × 129,280 = 0.9 billion; Together 1.6 billion, 4% of 37 billion

After training, the module can be discarded, or used for speculative decoding [DeepSeek-AI et al. 2024b, Section 2.2 Multi-Token Prediction, ‘MTP in Inference’]. In speculative decoding, a cheap guess of the next tokens is checked by the full model in one pass (see Lecture 7.4). For DeepSeek-V3, between 85% and 90% of the guesses are accepted [DeepSeek-AI et al. 2024b, Section 5.4 Discussion, ‘5.4.3 Multi-Token Prediction Evaluation’], and the report gives 1.8 times the speed, for one user in our view. With one guess, a pass of the full model yields 1.85 to 1.90 tokens on average.

> **Calculation.** Tokens for each pass of the full model: 1 + 0.85 = 1.85 to 1 + 0.90 = 1.90

**To remember.** An additional module turns each position into two training targets at a cost of a few per cent of the operations, and can later serve as a drafter for generation.

### Evidence and practice

DeepSeek-V3’s ablation added a module of one step to models of 15.7B and 228.7B parameters and discarded it for evaluation, so that the cost of inference was unchanged. In the larger model the score on HumanEval, a benchmark of code, rises from 44.5 to 53.7 [DeepSeek-AI et al. 2024b, Table 4], but MBPP, a second benchmark of code, only from 61.6 to 62.2 [DeepSeek-AI et al. 2024b, Table 4]. GSM8K, on mathematics, rises from 72.3 to 74.0, and MMLU, on knowledge, falls from 67.5 to 66.6 [DeepSeek-AI et al. 2024b, Table 4]. Most benchmarks thus gain, but unevenly.

Other developers tested the module in smaller models, with uneven gains as well. The makers of MiniMax-M2 added such a module to a model of 17.8B parameters with 2B active, trained on 500B tokens. MATH rose from 19.6 to 21.3 [Chen et al. 2026i, Table 1], the reasoning benchmark KorBench from 14.1 to 15.0, and HumanEval from 29.7 to 30.1, while MMLU stayed the same, 39.8 against 39.7 [Chen et al. 2026i, Table 1]. The makers of Mellum 2 added one to a model of 14B parameters, trained on 105B tokens. HumanEval rose from 20.7 to 31.1 [Kojic et al. 2026 (Mellum2), Table 1], and MMLU from 37.5 to 41.1 [Kojic et al. 2026 (Mellum2), Table 1], while ARC-Challenge fell from 41.3 to 40.1 [Kojic et al. 2026 (Mellum2), Table 1]. The module lengthened the training by 7% [Kojic et al. 2026 (Mellum2), Section 2.1 Architecture Design Decisions, ‘2.1.5 Multi-Token Prediction’]. This is a measured time, whereas our 4% for DeepSeek-V3 counts operations only.

The makers of Moonlight, by contrast, left the module out, because it had brought no significant benefit to pretraining in their experiments [Liu et al. 2025d, Appendix C Model Architecture, ‘Multi-token Prediction (MTP)’], for which they give no numbers.

HumanEval rose in all three ablations of such a module, by 0.4 points in MiniMax-M2 and by about ten in Mellum 2. MMLU rose in Mellum 2 and in the smaller model of DeepSeek-V3, stayed the same in MiniMax-M2, and fell in the larger model of DeepSeek-V3. The loss on the next token shows little of this. In Mellum 2 it was almost the same with and without the module [Kojic et al. 2026 (Mellum2), Section 2.1 Architecture Design Decisions, ‘2.1.5 Multi-Token Prediction’], and in the larger model of DeepSeek-V3 it was 0.658 bits per byte without and 0.657 with it [DeepSeek-AI et al. 2024b, Table 4]. A test of the module therefore has to measure benchmarks, and more than one of them (our reading).

Practice divided in 2026. DeepSeek left the module out of the pretraining [DeepSeek-AI et al. 2026b, Section 2.1 Overview] of V4.1-Flash and trained a separate drafting model afterwards. Marin avoided it because of its memory, its effect on utilisation, and the success of separate drafting models [Architecture Decisions for Marin 535B-A23B, Open questions and further considerations]. Kimi K3 keeps one such module [Team et al. 2026b, Table 1], as Kimi K2 did, and MiniMax-M4 trains with one so that the main model converges faster [MiniMax et al. 2026, Section 2.4 Additional Architectural Details, ‘2.4.3 Draft Model’], and later replaces it by a separate drafting model of five layers [MiniMax et al. 2026, Section 2.4 Additional Architectural Details, ‘2.4.3 Draft Model’]. None of these four reports gives a comparison of the same large model with and without the module. The larger ablation of DeepSeek-V3, at 228.7B parameters, is the largest test of the module as an objective among the reports used here.

**To remember.** Treat multi-token prediction as optional. The ablations of such a module found gains on some benchmarks, HumanEval among them, and none or small losses on others, and one developer saw no significant benefit. Weigh this against its memory, and against a drafter that can be trained after pretraining.

Parallel heads and sequential modules

With $n_{\mathrm{mtp}}$ parallel heads on the output $\mathbf z_t$ of the shared model, the loss is

$$
\mathcal L_{n_{\mathrm{mtp}}} = -\sum_t \sum_{i=1}^{n_{\mathrm{mtp}}} \log P_\theta\big(x_{t+i} \mid \mathbf z_t\big).
$$

To compare fairly, the shared model loses one layer for each layer that the additional heads bring, $n-1$ in all [Gloeckle et al. 2024, Section 3 Experiments on real data], and running the heads one after another lowers the peak memory of the GPU from $O(nV+d)$ to $O(V+d)$ [Gloeckle et al. 2024, Section 2 Method, ‘Memory-efficient implementation’] for a vocabulary of size $V$.

DeepSeek-V3’s module $k$ combines the representation $\mathbf h^{k-1}_t$ of the previous depth with the embedding $\mathbf e_{t+k}$ of token $x_{t+k}$, and predicts $x_{t+k+1}$:

$$
\begin{gathered}
\mathbf h'^{k}_t = \mathbf M^{\mathrm{mtp}}_k\big[\mathbf a;\, \mathbf b\big], \\
\mathbf a = \mathrm{RMSNorm}(\mathbf h^{k-1}_t), \\
\mathbf b = \mathrm{RMSNorm}(\mathbf e_{t+k}), \\
\mathcal L^{k}_{\mathrm{MTP}} = -\frac{1}{T} \sum_t \log p^{k}_{t}, \\
\mathcal L_{\mathrm{MTP}} = \frac{\lambda_{\mathrm{mtp}}}{D_{\mathrm{mtp}}} \sum_{k=1}^{D_{\mathrm{mtp}}} \mathcal L^{k}_{\mathrm{MTP}},
\end{gathered}
$$

where a transformer layer turns $\mathbf h'^{k}_t$ into $\mathbf h^{k}_t$, and the shared output layer turns that into probabilities, of which $p^k_t$ is the one given to the correct token $x_{t+k+1}$. Because each module sees the true intermediate token, the modules follow the order of the sequence at every depth.

**To remember.** Parallel heads predict later tokens without the tokens in between. Sequential modules give each step the token before it.

Results at smaller sizes

Gloeckle et al. compared models of 0.3B to 13B parameters. On code, their 13B models solve 12% more HumanEval and 17% more MBPP problems than next-token models [Gloeckle et al. 2024, Abstract], but at small sizes the additional targets made the models worse than the baseline [Gloeckle et al. 2024, Figure 3]. On natural language at 7B, two tokens performed on par with one, and four performed worse [Gloeckle et al. 2024, Section 3.7 Multi-token prediction on natural language].

**To remember.** The effect depends on size and task. In one study the additional targets help code at 13B parameters, and four of them harm models of 0.6B parameters and less.

#### One module for several draft steps (research level)

The sequential design has one module for each depth. If a single module is applied repeatedly instead, its drafts become worse at depths for which it was not trained [Reflection 2026, Beam 2.0 post, Designed for fast inference], because each step reads the output of the step before. Reflection’s variant for Beam 2.0 reuses one layer with three changes (Reflection 2026, Beam 2.0 post). Every step begins anew with the last streams of the main model [Reflection 2026, Beam 2.0 post, Designed for fast inference]. From the second step on it adds the state of the previous draft through a learned projection [Reflection 2026, Beam 2.0 post, Designed for fast inference], and it attends to keys and values that stay as they were at the first step [Reflection 2026, Beam 2.0 post, Designed for fast inference]. The second step then has the same form of input as all later ones, so training at two depths [Reflection 2026, Beam 2.0 post, Designed for fast inference] is meant to cover longer drafts. The developer reports 30 to 50% faster generation of rollouts for reinforcement learning, while the acceptance fell little in hundreds of steps [Reflection 2026, Beam 2.0 post, Designed for fast inference], without stating the baseline, the length of the drafts, or the effect on the loss of the main model.

## 5. Summary

**In short.** Expert layers let a model hold many more parameters than a token uses. The operations follow the active parameters, and the memory follows all of them. The router learns through the weights that it gives to the chosen experts, and needs a second force that keeps the load even. The large models described here use many narrow routed experts, most of them balanced by a bias. How many experts to store depends on whether compute or memory is the limit, and whether a shared expert helps depends on the design and has to be tested.

- **Two counts.** Memory follows the total parameters of an expert model, and the operations for a token follow the active ones. DeepSeek-V3 stores 671 billion and uses 37 billion for each token (§1).
- **Learning to route.** The router receives a gradient through the gate weights of the chosen experts. It learns nothing about how an expert that was not selected would have done (§1).
- **Against a dense model.** In one controlled comparison an expert model needed about a third of the tokens, and about half of the time, of a dense model with the same active parameters. In a smaller experiment, the expert model was worse for the same training time (§1).
- **Number and size.** More experts lower the loss at equal operations, while memory and traffic grow. At a fixed total, too much sparsity harms a model that is small for its compute. Smaller experts help up to a point (§2).
- **Shared experts.** Reports disagree on whether they help. In one of them they mattered when every layer had experts, and hardly when expert layers alternated with dense ones. Test it in your own design (§2).
- **Balance.** A router left to itself becomes uneven. An additional loss needs a moderate weight, and the tokens over which it counts the load can matter, although the reports disagree on which count is better. A bias that changes only the selection, updated from past loads, balances without a competing gradient, and did better than a loss for each sequence in small models (§3).
- **Objective.** An additional module that predicts the token after the next costs a few per cent of the operations, raised some benchmarks and not others in the published ablations, brought no significant benefit in one report, and is optional (§4).

| Sign during training                                               | First suspect                           | First check                                                           |
|:-------------------------------------------------------------------|:----------------------------------------|:----------------------------------------------------------------------|
| A few experts receive most tokens                                  | balancing too weak or too slow          | the excess of the busiest expert over time, the step of the bias (§3) |
| The excess of the busiest expert goes up and down without settling | a step of the bias that is too large    | the same run with a smaller step (§3)                                 |
| Steps much slower than estimated, with balanced experts            | traffic of the experts                  | time of the exchange in a profile (§2, Lecture 4.4)                   |
| Activations grow in a model with latent experts                    | the narrow path without a normalisation | the size of the sum of the experts’ outputs (§2)                      |

## 6. Open questions

**In short.** The designs of this lecture were adopted in large models on the strength of evidence from small ones. Whether they keep their advantage at full size, and why studies of the same choice disagree, is open.

- **Size of an expert.** Two laws disagree on whether smaller experts keep helping. Part of the difference is one of definition (§2, Lecture 3.0 §5).
- **Shared experts.** One report names a condition: shared experts mattered with experts in every layer, and hardly when these alternated with dense layers. It does not explain why reports on models with experts in every layer disagree. In the fitted law of Zhao et al., the shared experts have a best share of about 0.31 of the active ones that does not depend on the other factors [Zhao et al. 2025c, Section 5.2 Implication-2: Optimal Ratio of shared experts S S]. For the number of active experts this was assumed and not tested, since its relation to the share was not examined [Zhao et al. 2025c, Section 4.5 Extended Joint MoE Scaling Law with Shared Expert Ratio S S]. The way of balancing was not varied either (§2).
- **Sparsity at full size.** The studies in §2 of the best ratio of total to active parameters rest on small runs. They count operations and in part the total number of parameters, but not the time that the traffic of the experts takes. What the best share is at the size of the running example is therefore not known (§2, Lecture 4.4).
- **Bias or additional loss.** The bias did better on most benchmarks than the auxiliary losses of DeepSeek’s earlier models at up to 228.7B parameters. Which of these losses was at fault was not separated. Against a loss for the whole batch, the comparison with numbers stops at 3B parameters. There the two were equal, and Microsoft’s report states the same without numbers (§3).
- **Tokens of the balancing loss.** Some developers prefer to count the load over the whole batch, and a wider count was worse in the multilingual models of ST-MoE. Whether the dropped tokens of ST-MoE, its data, or its size explain this is not known (§3).
- **Learning the choice.** The gradient of the router covers only the chosen experts. Whether a router that also learned about the others would choose better in a large language model is not settled by the studies read here (§1).
- **Multi-token prediction.** Ablations support it as an objective on some benchmarks, one report found no significant benefit, and why the gains fall on different benchmarks is not known. Some developers now train a separate drafting model instead (§4).

## 7. Check yourself

**Explain**

1.  Why can a model with experts hold many times as many parameters as a dense model at the same operations for each token, and what grows with the number of experts instead?
2.  A token gives three experts the weights 0.6, 0.3, and 0.1, normalised over all three, and passes through the first two. One more unit of weight on the first expert would raise the loss by 0.2, and one more unit on the second would lower it by 0.5. In which direction does the next step move each of the three scores, and what does the step say about the third expert?
3.  Why does the bias of DeepSeek-V3 balance the load without changing the gradient of the loss, and why must it use the loads of past steps?

**Estimate**

4.  A model has 50 expert layers, each with 128 routed experts and 1 shared expert, of which 8 routed ones are active. An expert has three matrices of 6,144 × 2,048. How many expert parameters does it store, how many does a token use, and what is its sparsity?
5.  In a model of width 6,144, each token uses 12 routed experts. How many values does a token send to its experts in one layer, and how many with a latent width of 2,048? How many experts could the narrow design use for the traffic of the wide one?
6.  An expert model needs 2.5 times fewer tokens than a dense model with the same active parameters to reach the same quality. Both train on the same number of GPUs. The expert model processes 30,000 tokens per second on each GPU, and the dense model 42,000. How much training time does it save?

**Diagnose**

7.  The maximal violation of a run stays near 2 for thousands of steps, although a bias update is active. What does the value mean, and which settings do you examine?

8.  A team balances its experts with an additional loss, counted over each sequence. The load is even, but in small runs a weaker loss gave a better model. Which two settings of the loss do you test, and why?

**Decide**

9.  Two teams have the same compute for training. The first can use as many accelerators as it needs to hold the model. The second can hold at most 100 billion parameters. Both ask whether to raise the sparsity from 16 to 64. What do you tell each of them?
10. A team owns a dense model trained on 2 trillion tokens and wants an expert model with the same active parameters. It plans to train the expert model on 5 trillion tokens. Should it start from the dense model?
11. A colleague proposes one shared expert for a new model, because a paper found it better at 2 billion parameters. In the new model, expert layers alternate with dense ones. What do you answer?

Answers

1.  The operations for a token grow with the number of selected experts and not with the number stored, so experts can be added at almost constant cost for a token. Memory for weights and optimiser state, and the work of balancing and placing the experts, grow with their number (§1, §2).
2.  The average change of the loss, weighted, is 0.6 × 0.2 − 0.3 × 0.5 = −0.03. The gradients of the scores are 0.6 × (0.2 + 0.03) = 0.14, 0.3 × (−0.5 + 0.03) = −0.14, and 0.1 × 0.03 = 0.003. The first score falls, the second rises, and the third falls very slightly. This last change comes from the common sum of the weights and says nothing about the third expert, whose output was not computed (§1).
3.  The bias is added only to the scores used for the selection, while the gate weights that multiply the outputs come from the original scores, so it is not part of the loss. Loads of the current step would let a token’s choice depend on later tokens of its sequence (§3).
4.  One expert has 3 × 6,144 × 2,048 = 37.7 million parameters. Stored: 50 × 129 × 37.7 million = 243 billion. Used by a token: 50 × 9 × 37.7 million = 17 billion. Sparsity: 128 ÷ 8 = 16 (§1, §2).
5.  At full width 12 × 6,144 = 73,728 values, and with the latent width 12 × 2,048 = 24,576, a third. The narrow design could use 36 experts for the same traffic. Whether its narrow path needs a normalisation has to be tested (§2).
6.  The dense model is 42,000 ÷ 30,000 = 1.4 times as fast for each token. The expert model therefore needs 1.4 ÷ 2.5 = 56% of the time and saves 44%, although it saves 60% of the operations (§1).
7.  The busiest expert receives about three times its share. Either the step of the bias is too small for the speed at which the router changes, or it is so large that the biases overshoot. Examine the step of the bias and the course of the violation over time (§3).
8.  The weight of the loss and the set of tokens over which it counts the load. A large weight lets the balance compete with the prediction, so lower it as far as the load stays acceptable. A loss for each sequence forces even a text on one subject through all experts equally, so test a loss that counts the load over the whole batch. In two small tests of DeepSeek-V3’s makers, this version reached a slightly lower validation loss than the one for each sequence, by 0.005. The makers of ST-MoE found a wider count worse in their models, so the test has to decide (§3).
9.  The first team can keep the active parameters and add experts. In the published laws this lowers the loss, with a gain that shrinks at each step, so it should set the gain against memory and traffic. For the second team a higher sparsity means fewer active parameters, but more tokens for the same compute. This helps if 100 billion parameters are many for its compute, and does harm if they are few. It should train small models with a fixed total at several sparsities, on both sides of 16 (§2).
10. Probably not. In OLMoE’s test, a model trained from the beginning caught up after 500 billion tokens and was better from about 600 billion on, far fewer than 5 trillion. Another study found a longer advantage, equal to 120% of the compute of the dense model, but the plan also exceeds that. The new model would in addition inherit settings of the dense one (§2, box).
11. That result comes from small models with experts in every layer. Reports on such models disagree, and in one report shared experts brought little or no benefit when expert layers alternated with dense ones, as in the plan. The proposal therefore needs its own test: small runs of the planned layout, with and without the shared expert, at equal active parameters and with the same way of balancing (§2).

## 8. Limits of the evidence

**In short.** Most measured results of this lecture come from one paper each, often by the team that proposed the method, and from models much smaller than the running example. The reports of large models give their configurations and some ablations, but no controlled comparison at their own size.

Three limits apply to the findings of this lecture.

- **Small models.** OLMoE’s comparisons stop at 6.9B parameters, and those of the number, size, and sharing of experts at a few tens of billions. The bias and multi-token prediction were tested at up to 228.7B. The running example has 671B parameters, and Kimi K2 has 1.04T.
- **Authors as judges.** The bias, latent experts, and multi-token prediction were compared with their alternatives mostly by the teams that proposed or adopted them. OLMoE’s comparison with a dense model was made by the developers of the expert model.
- **Reports without controls.** The reports used here do not compare, at the size of the running example, the choices that they made: one function for the scores against another (box in §1), a bias against an auxiliary loss, a shared expert against none, or multi-token prediction against none. DeepSeek-V3’s ablations stop at 228.7B parameters, and Kimi K2’s evidence for its sparsity comes from smaller runs.

**To remember.** Most methods of this lecture were tested on small models and adopted on large ones. Before relying on one, test it on a model that shares the property on which it depends.

Table of evidence

The main measured results of the lecture, with their setting and source.

| Result                                                                                                                                 | Setting                                                                                                                                            | Source                                                                        |
|:---------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------|
| An expert model needs about a third of the tokens and half of the time of a dense one                                                  | 1.3B active parameters on both sides, 130B tokens, by the makers of the expert model                                                               | OLMoE (Muennighoff et al. 2024)                                               |
| An expert model lowers the loss of each step, but is worse for the same training time                                                  | about the ability of GPT-2, equal operations for each token, one developer                                                                         | nanochat (nanochat, experiment log)                                           |
| Sparsity 48 needs 1.15 to 1.69 times fewer operations than 32 to 8                                                                     | law fitted to small runs with the optimiser Muon (see Lecture 3.6 §5), at a validation loss of 1.5                                                 | Kimi K2 (Kimi Team 2025 (Kimi K2))                                            |
| At a fixed total, a best sparsity for models that are small for their compute. At a fixed compute alone, sparser was better throughout | runs of $3 \times 10^{19}$ to $10^{21}$ operations                                                                                                              | Abnar et al. (Abnar et al. 2025)                                              |
| One shared expert better than none                                                                                                     | 2B parameters, experts in every layer, equal parameters                                                                                            | DeepSeekMoE (Dai et al. 2024a)                                                |
| Efficiency 1.03 with and 0.94 without a shared expert, and little or no benefit when expert layers alternate with dense ones           | 0.4B to 2.6B active parameters and equal active experts for the numbers, no size or numbers for the alternating layers, by the makers of the model | MAI-Thinking-1 (MAI-Thinking-1: Building a Hill-Climbing Machine)             |
| One shared expert better than none                                                                                                     | 10B parameters with 1B active, two benchmarks, no numbers                                                                                          | Solar Open (Park et al. 2026 (Solar Open))                                    |
| No measurable gain from a shared expert                                                                                                | size of the test not stated, added to the selected experts, no numbers                                                                             | Mellum 2 (Kojic et al. 2026 (Mellum2))                                        |
| One shared expert slightly worse than none                                                                                             | 4 of 32 against 1 shared and 3 of 31 experts, equal parameters                                                                                     | OLMoE (Muennighoff et al. 2024)                                               |
| Perplexity 9.51 without and 9.52 with shared experts for softmax scores, 9.46 and 9.49 for sigmoid scores                              | 0.68B parameters, 8 of 66 experts active, 2 of the 8 shared                                                                                        | Nguyen et al. (Nguyen et al. 2024)                                            |
| Disabling the shared expert of a trained model raised the loss from 1.808 to 2.414                                                     | 2B parameters, same compute, not trained again                                                                                                     | DeepSeekMoE (Dai et al. 2024a)                                                |
| Training from the beginning catches up with a converted dense model after 25% or 120% of the dense model’s compute                     | a decoder of 1B parameters, and T5 Base                                                                                                            | OLMoE (Muennighoff et al. 2024), Komatsuzaki et al. (Komatsuzaki et al. 2022) |
| Latent experts: MMLU from 58.95 to 62.23 [Elango et al. 2026, Table 3]                                                                 | 95B parameters, 300B tokens, by the method’s authors                                                                                               | NVIDIA (Elango et al. 2026)                                                   |
| Dropless experts reach equal loss 1.18 to 1.38 times faster                                                                            | three sizes, The Pile, one selected expert                                                                                                         | MegaBlocks (Gale et al. 2022)                                                 |
| Bias against auxiliary loss: perplexity 9.50 against 9.56, violation 0.04 against 0.72                                                 | 1B parameters, similar at 3B                                                                                                                       | Wang et al. (Wang et al. 2024a)                                               |
| Loss 2.258 with an auxiliary loss for each sequence, 2.253 with one for the whole batch and with the bias                              | 1B parameters, similar at 3B, by the makers of the model                                                                                           | DeepSeek-V3 (DeepSeek-AI et al. 2024b)                                        |
| A balancing loss over a wider set of tokens balanced worse and gave worse models                                                       | multilingual models that drop surplus tokens, no numbers                                                                                           | ST-MoE (Zoph et al. 2022)                                                     |
| A balancing loss for the whole batch did about as well as a bias                                                                       | no size and no numbers, by the makers of the model                                                                                                 | MAI-Thinking-1 (MAI-Thinking-1: Building a Hill-Climbing Machine)             |
| Bias against auxiliary loss: HumanEval 46.3 against 40.2, MMLU 67.2 against 68.3                                                       | 228.7B parameters, 578B tokens, by the makers of the model                                                                                         | DeepSeek-V3 (DeepSeek-AI et al. 2024b)                                        |
| One additional module: HumanEval 53.7 against 44.5                                                                                     | 228.7B parameters, 540B tokens                                                                                                                     | DeepSeek-V3 (DeepSeek-AI et al. 2024b)                                        |
| 128 experts with 8 active against 32 larger ones with 2 active: MATH 24.1 against 19.6                                                 | 17.8B parameters, 500B tokens, by the makers of the model                                                                                          | MiniMax-M2 (Chen et al. 2026i)                                                |
| One additional module: MATH 21.3 against 19.6, MMLU 39.7 against 39.8                                                                  | 17.8B parameters, 500B tokens                                                                                                                      | MiniMax-M2 (Chen et al. 2026i)                                                |
| One additional module: HumanEval 31.1 against 20.7, MMLU 41.1 against 37.5, 7% more training time                                      | 14B parameters, 105B tokens, by the makers of the model                                                                                            | Mellum 2 (Kojic et al. 2026 (Mellum2))                                        |
| Four-token prediction helps code at 13B and harms small models                                                                         | six sizes from 0.3B to 13B                                                                                                                         | Gloeckle et al. (Gloeckle et al. 2024)                                        |

## Further reading

- Shazeer et al., *Outrageously Large Neural Networks* (2017): the expert layer in its first modern form, with the uneven load and two additional losses against it (Shazeer et al. 2017).
- DeepSeek-AI, *DeepSeek-V3 Technical Report* (2024), §2: an expert model with its balancing and its additional module (DeepSeek-AI et al. 2024b).
- Muennighoff et al., *OLMoE* (2024), §4.1: one design choice after another, each in a controlled comparison (Muennighoff et al. 2024).
- Kimi Team, *Kimi K2* (2025), §2: the sparsity law of a model with a trillion parameters (Kimi Team 2025 (Kimi K2)).

## References

- Abnar et al. 2025. Parameters vs FLOPs: Scaling Laws for Optimal Sparsity for Mixture-of-Experts Language Models. https://arxiv.org/abs/2501.12370
- Architecture Decisions for Marin 535B-A23B. Architecture Decisions for Marin 535B-A23B. https://openathena.ai/blog/marin-535b-architecture/
- Baek et al. 2026. A.X K2 Technical Report. https://arxiv.org/abs/2608.30181
- Boix-Adsera and Rigollet 2025. The power of fine-grained experts: Granularity boosts expressivity in Mixture of Experts. https://arxiv.org/abs/2505.06839
- Chen et al. 2026i. The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence. https://arxiv.org/abs/2605.26494
- Cheng et al. 2026b. Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models. https://arxiv.org/abs/2601.07372
- Choi et al. 2026. K-EXAONE 2.0 Technical Report. https://arxiv.org/abs/2608.04505
- Clark et al. 2022. Unified Scaling Laws for Routed Language Models. https://arxiv.org/abs/2202.01169
- Dai et al. 2024a. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. https://arxiv.org/abs/2401.06066
- DeepSeek-AI et al. 2024a. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. https://arxiv.org/abs/2405.04434
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- Elango et al. 2026. LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts. https://arxiv.org/abs/2601.18089
- Fedus et al. 2021. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. https://arxiv.org/abs/2101.03961
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Gale et al. 2022. MegaBlocks: Efficient Sparse Training with Mixture-of-Experts. https://arxiv.org/abs/2211.15841
- Gloeckle et al. 2024. Better &amp; Faster Large Language Models via Multi-token Prediction. https://arxiv.org/abs/2404.19737
- Han and Zhong 2025. A Theoretical Framework for Auxiliary-Loss-Free Load Balancing of Sparse Mixture-of-Experts in Large-Scale AI Models. https://arxiv.org/abs/2512.03915
- Huang et al. 2026h. Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters. https://arxiv.org/abs/2602.10604
- Hwang et al. 2022. Tutel: Adaptive Mixture-of-Experts at Scale. https://arxiv.org/abs/2206.03382
- Kimi Team 2025 (Kimi K2). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534
- Kojic et al. 2026 (Mellum2). Mellum2 Technical Report. https://arxiv.org/abs/2605.31268
- Komatsuzaki et al. 2022. Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints. https://arxiv.org/abs/2212.05055
- Krajewski et al. 2024. Scaling Laws for Fine-Grained Mixture of Experts. https://arxiv.org/abs/2402.07871
- Lepikhin et al. 2020. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. https://arxiv.org/abs/2006.16668
- Liu et al. 2025d. Muon is Scalable for LLM Training. https://arxiv.org/abs/2502.16982
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- MiniMax et al. 2026. MiniMax-M4: Scaling Model Intelligence Under Compute Constraints. https://arxiv.org/abs/2612.11484
- Muennighoff et al. 2024. OLMoE: Open Mixture-of-Experts Language Models. https://arxiv.org/abs/2409.02060
- nanochat, experiment log. karpathy/nanochat: dev/LOG.md. https://github.com/karpathy/nanochat/blob/master/dev/LOG.md
- Nguyen et al. 2024. LIBMoE: A Library for comprehensive benchmarking Mixture of Experts in Large Language Models. https://arxiv.org/abs/2411.00918
- Park et al. 2026 (Solar Open). Solar Open Technical Report. https://arxiv.org/abs/2601.07022
- Peng et al. 2026b. Complete-muE: Optimal Hyperparameter Transfer and Scaling for MoE Models. https://arxiv.org/abs/2605.23893
- Qiu et al. 2026c. On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability. https://arxiv.org/abs/2608.30320
- Qwen Team 2026, Qwen4-35B-A3B model card. Qwen/Qwen4-35B-A3B. https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/README.md
- Reflection 2026, Beam 2.0 post. Pretraining Beam 2.0. https://reflection.ai/blog/pretraining-beam2
- Shazeer et al. 2017. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. https://arxiv.org/abs/1701.06538
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Tian et al. 2025. Towards Greater Leverage: Scaling Laws for Efficient Mixture-of-Experts Language Models. https://arxiv.org/abs/2507.17702
- Wan et al. 2026. Holistic Scaling Laws for Optimal Mixture-of-Experts Architecture Optimization. https://arxiv.org/abs/2603.21862
- Wang et al. 2024a. Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts. https://arxiv.org/abs/2408.15664
- Wang et al. 2026 (ERNIE 5.0). ERNIE 5.0 Technical Report. https://arxiv.org/abs/2602.04705
- Yang et al. 2025a. Qwen3 Technical Report. https://arxiv.org/abs/2505.09388
- Zhang et al. 2026 (Youtu-VL 2.0). Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory. https://arxiv.org/abs/2611.40926
- Zhao et al. 2025c. Towards a Comprehensive Scaling Law of Mixture-of-Experts. https://arxiv.org/abs/2509.23678
- Zhou et al. 2022. Mixture-of-Experts with Expert Choice Routing. https://arxiv.org/abs/2202.09368
- Zhu et al. 2026 (LLaDA MoE v2). LLaDA MoE v2: Scaling Mixture-of-Experts Diffusion Language Models. https://arxiv.org/abs/2608.03457
- Zoph et al. 2022. ST-MoE: Designing Stable and Transferable Sparse Expert Models. https://arxiv.org/abs/2202.08906
