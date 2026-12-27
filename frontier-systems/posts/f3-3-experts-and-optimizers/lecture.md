# Mixture of experts and optimisers

Source: https://xserban.github.io/folia/frontier-systems/posts/f3-3-experts-and-optimizers/ · Version 0.20 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Kimi Team 2025 (Kimi K2), Table 2], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*This lecture explains how a model holds many more parameters than a token uses, with mixtures of experts, and how the recipe of a large run is chosen: its objective, its hyperparameters, its learning-rate schedule, and its optimiser. Choose a depth at the top of the page: Intuition (a short summary before each section, and no equations), Mechanism (the default, with worked numbers), or Research (adds the analysis of balancing, the rules for batch size and weight decay, comparisons of optimisers at larger scale, and cheaper matrix updates). Closed boxes hold formulas, tables, and details, and the text can be understood without them. Terms with a dotted underline have a short definition on hover. A small number after a statement leads to a note that names the source and the place in it. This lecture builds on Lecture 1.1 and on Lectures 3.0 to 3.2.*

## Introduction

**In short.** The compute of a training run is the cost of one token times the number of tokens. A mixture of experts lowers the first factor: the model holds many feed-forward networks and uses only a few of them for each token. The recipe of the run, that is its objective, learning rate, schedule, and optimiser, lowers the second, because a better recipe reaches the same loss with fewer tokens. The lecture treats the two together because, in our view, a choice in one changes the conditions of the other.

Lecture 1.1 §1 estimated the compute of a training run as about six operations for each parameter and each training token. If every parameter takes part in every token, the size of the model fixes the cost of a token, and only the number of tokens remains to be chosen. A given quality can be reached with less compute in two ways: a token can be made cheaper, or fewer tokens can suffice.

The first is the mixture of experts. The feed-forward part of a layer is replaced by many smaller networks, the *experts*, and a small network called the *router* selects a few of them for each token. The model can then hold many more parameters than a token uses, so that the count of 1.1 applies only to the *active* parameters. The second is the training recipe: the objective, the size of each update of the weights and its course during the run, and the optimiser. It decides how many tokens are needed to reach a given loss, and it is chosen on small models, because the large run can be afforded only once (see Lecture 3.0).

The two subjects are often taught apart. We treat them together for three reasons, of which the first is arithmetic, while the second and the third are our own inference from separate findings. First, they are the two factors of one product, the cost of a token and the number of tokens. Second, experts hold almost all parameters of a large sparse model, and each expert receives only a small share of the tokens of a batch. The recipe of such a model is therefore mainly a recipe for its experts, although no report read here says that it was chosen in this way. What has been measured is that the best learning rate changes with the share of active experts and with their size (§5). Third, a choice in one half changes the cost of a choice in the other. An optimiser that treats whole matrices is easier to distribute over many accelerators if the model consists of many small expert matrices than if it has a few large ones (§8), and an unbalanced router leaves some experts with too few tokens to learn from (§3).

**Running example.** Two models of one design family, DeepSeek-V3 (DeepSeek-AI et al. 2024b) and Kimi K2 (Kimi Team 2025 (Kimi K2)). Both have 61 layers, and each token uses 8 routed experts and 1 shared expert in a layer. DeepSeek-V3 has 671B parameters, 37B of them active, and 256 routed experts in a layer. Kimi K2 has 1.04T parameters, 32.6B of them active, and 384 routed experts [Kimi Team 2025 (Kimi K2), Table 2]. DeepSeek-V3 was trained with AdamW [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’], a variant of the common optimiser Adam. Kimi K2 was trained on 15.5T tokens [Kimi Team 2025 (Kimi K2), Section 2.5 Training recipe] with a newer optimiser, Muon, and a safeguard of its own. §1 to §4 use DeepSeek-V3, and §5 to §8 mainly Kimi K2.

**Outline.** After a background section on feed-forward networks and training steps, §1 to §3 follow one token through an expert layer and treat its form, its size, and its balance. §4 to §8 follow one update of the weights: §4 treats the objective, §5 and §6 the learning rate, and §7 and §8 the optimiser.

marks what to remember. opens one of our own calculations. A blue line in the margin marks the running example.

Compute is the cost of a token times the number of tokens. Experts lower the first and the recipe the second. Because the best learning rate depends on the experts, tune the recipe on models with the same kind of expert layer.

## Background: feed-forward networks, routers, and training steps

**In short.** Every layer of a language model has an attention part, which combines information across tokens, and a feed-forward network, which transforms each token separately and holds most of the parameters. A router gives each expert a score for each token and keeps the highest. A training step computes the gradient of the loss, and the optimiser turns it into a change of the weights, whose size the learning rate sets.

The expert layers of §1 to §3 replace one part of a layer, and the methods of §4 to §8 change one training step. Readers who have trained a transformer can proceed to §1.

### The feed-forward network and the router’s scores

A layer of a transformer adds two results to the residual stream, the vector of width $h$ that carries each token through the model (see Lecture 3.1). Attention combines information from earlier tokens (see Lecture 3.2). The feed-forward block then transforms each token on its own, with three weight matrices in current models. With an inner width of $h_{\mathrm{ff}}$ it has $3\,h\,h_{\mathrm{ff}}$ parameters, which are 82% of the weights of a layer in the dense 70B model of Lecture 3.1 §2.

A router assigns each expert a number, its *score*, for each token. Selecting the top-k keeps the $k$ experts with the highest scores and leaves out the rest.

The feed-forward network treats each token alone and holds most of the parameters, which makes it the part to divide into experts.

### Gradients, updates, and hyperparameters

Training lowers the *loss*, a number that measures how badly the model predicted the next tokens of a batch. The *gradient* of the loss contains, for each weight, how fast the loss changes when that weight increases. A training step moves every weight a little against its gradient. The simplest rule subtracts the gradient times the learning rate $\eta$, a small number such as $10^{-4}$.

An optimiser is the rule that turns gradients into a step. Adam keeps, for every weight, a running average of its gradient and of the square of its gradient, and divides the first by the square root of the second. Every weight then moves by a step of similar size, whatever the scale of its gradient, and the learning rate alone sets that size. Weight decay also shrinks every weight by a small fraction in each step, which keeps the weights from growing without limit. AdamW is Adam with weight decay applied separately.

The learning rate, its schedule over the run, the weight decay, the batch size, and the scale of the initial weights are *hyperparameters*: they are chosen and not learned. They are usually tuned on a proxy model, a smaller model trained for fewer tokens. Whether its best values also suit the large model is the question of §5.

The gradient gives the direction of a step, the optimiser shapes it, and the learning rate sets its size. All three are fixed before the large run, mostly on small models.

## 1. Sparse expert layers

**In short.** An expert layer keeps many feed-forward networks side by side, and a router chooses a few of them for each token. DeepSeek-V3 stores 256 experts in each such layer and uses 8 of them, together with one expert that every token uses. The model therefore has two counts of parameters: 671 billion stored and 37 billion used for each token. The price is a new problem of balance, because the router decides at run time how many tokens each expert receives.

A dense model uses every parameter for every token, so that more parameters always mean more operations. An expert layer breaks this link for the feed-forward part of the layer. In exchange, the experts receive unequal numbers of tokens.

### One token in an expert layer

An expert layer replaces the feed-forward network of a layer by $E$ smaller networks of the same form, the *routed experts*, and often by one or a few *shared experts* that every token passes through. For each token the router computes a score for each routed expert, from the token’s vector in the residual stream and one learned vector for each expert. It keeps the $k$ experts with the highest scores. Only these are computed, and their outputs are added to the residual stream, each multiplied by a *gate weight* derived from its score. The experts that were not selected do no work for this token.

In DeepSeek-V3, all feed-forward networks except those of the first three layers are expert layers of 1 shared and 256 routed experts with intermediate dimension 2048, 8 routed experts active per token [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Model Hyper-Parameters’]. Each token therefore passes through 9 of the 257 experts of a layer.

The stored parameters grow with the number of experts, and the operations for a token only with the number selected. Experts can therefore be added at an almost constant cost for each token, but not at a constant cost in memory.

### Total and active parameters

The two counts can be calculated from the configuration. DeepSeek-V3 has 61 layers and hidden dimension 7168 [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Model Hyper-Parameters’], which results in 671B parameters in total, 37B of them active for a token [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Model Hyper-Parameters’]. One expert has three matrices. The experts together hold 656 billion parameters, almost all of the model, while a token passes through 23 billion of them.Expert parameters of DeepSeek-V3 \| One expert: 3 × 7,168 × 2,048 = 44.0 million \| Stored: 58 layers × 257 experts × 44.0 million = 656 billion, 98% of 671 billion \| Used by one token: 58 × 9 × 44.0 million = 23 billion, 62% of 37 billion \| Share of the expert parameters used by one token: 23 ÷ 656 = 3.5% With the count of Lecture 1.1 §1, a training token of DeepSeek-V3 costs about 222 billion operations, eighteen times fewer than a dense model with as many parameters would need.Operations for one training token \| DeepSeek-V3: 6 × 37 billion = 222 billion \| A dense model of the same total size: 6 × 671 billion = 4,026 billion, 18 times as many

Memory for the weights, the gradients, and the optimiser’s state follows the total, because every expert has to be held somewhere (see Lecture 1.1 §3). A single token uses about 3.5% of the expert parameters.

State both counts of an expert model. Memory follows the total parameters, and the operations for a token follow the active ones.

### Uneven loads

The router decides during the step how many tokens each expert receives, and nothing forces the numbers to be equal. The programs of early systems, however, needed buffers of fixed size, because accelerators work most efficiently on blocks of equal shape. Each expert therefore received an expert capacity, a maximum number of tokens equal to its balanced share times a *capacity factor* slightly above one. Tokens beyond it are dropped: the layer computes nothing for them, and only the residual connection carries them on [Zoph et al. 2022, Section 2 Background].

A larger capacity factor drops fewer tokens but computes more empty slots. Later systems remove the buffer instead. MegaBlocks treats the experts’ unequal shares as blocks of different height in one sparse matrix product, so that no token is dropped [Gale et al. 2022, Abstract]. DeepSeek-V3 drops no tokens in training or in inference [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘No Token-Dropping’], which its authors credit to the balancing of §3 and, for inference, also to the way it is deployed. How unequal loads are handled across accelerators, and how many tokens real runs drop, is the subject of Lecture 4.4 §2.

An expert with too many tokens either drops some of them or slows the step. Keeping the load even (§3) is what makes a layer without dropped tokens affordable.

Two gating functions

The layer can be written as one formula. For the vector $\mathbf x_t$ of token $t$, the router computes a score $\pi_{i,t}$ for each routed expert $i$ from a learned vector $\mathbf r_i$, keeps the $k_E$ largest, and adds the selected outputs with gate weights $\hat\pi_{i,t}$:

$$
\begin{gathered}
\begin{aligned} \mathbf h'_t = {} & \mathbf x_t + \sum_{i=1}^{E_s} \mathrm{FFN}^{(s)}_i(\mathbf x_t) \\ & + \sum_{i=1}^{E} \hat\pi_{i,t}\,\mathrm{FFN}_i(\mathbf x_t), \end{aligned} \\
\hat\pi_{i,t} = 0 \text{ unless } i \in \mathrm{Topk}_t ,
\end{gathered}
$$

with $E_s$ shared experts and $\mathrm{Topk}_t$ the $k_E$ experts with the highest scores $\pi_{j,t}$ for token $t$. A score before any normalisation is a logit. Two functions that turn logits into weights between 0 and 1 are common.

- *Softmax over all experts.* The early designs compute logits $\mathbf x_t^\top \mathbf r_i$ and normalise them with a softmax, which makes all weights sum to one. The logits come from one learned matrix applied to the token’s vector, and the normalisation runs over every expert of the layer [Zoph et al. 2022, Section 2 Background]. GShard sends a token to no more than two experts [Lepikhin et al. 2020, Section 2.2 Position-wise Mixture-of-Experts Layer], and Switch Transformer reduced the selection to one expert for each token [Zoph et al. 2022, Section 2 Background].
- *Sigmoid for each expert.* DeepSeek-V3 passes every logit through a sigmoid and normalises only the scores of the selected experts to obtain their gate weights [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘Basic Architecture of DeepSeekMoE’]: $\pi_{i,t} = \mathrm{sigmoid}(\mathbf x_t^\top \mathbf r_i)$, where the sigmoid maps each logit to a value between 0 and 1 on its own, and the gate weights are the selected scores divided by their sum.

Under a softmax the scores compete, because raising one lowers the others. Under a sigmoid each expert is scored on its own, and only the selection couples them. Wang et al. found better results with sigmoid than with softmax scores [Wang et al. 2024a, Section 4.1 Experimental Setups, ‘Model Architecture’] in their experiments at 1B parameters. We found no comparison at a larger size.

Sigmoid scores let each expert be judged on its own, which also makes the balancing of §3 easier to tune.

Experts that select their tokens

The selection can also run the other way. In *expert choice*, each expert selects the $k$ tokens with the highest scores, whereas usually each token selects its $k$ experts [Zhou et al. 2022, Abstract], and the method keeps the load perfectly even by construction [Zhou et al. 2022, Section 3.2 Heterogeneous MoE via Expert Choice]. Each expert, however, chooses among all tokens of the batch, including later positions of a sequence. Its authors note that it may not be directly usable for generating text token by token, because their current implementation includes both past and future tokens in the selection [Zhou et al. 2022, Section 6 Limitations], and Wang et al. state the consequence for training: the experts of a token can depend on tokens that come after it [Wang et al. 2024a, Section 5.2 Load Balancing and Future Token Leakage]. A model that predicts the next token must not see later tokens, so decoders keep the selection by tokens.

A method that balances by using later tokens of the same sequence leaks information about the future, and does not suit a decoder.

#### Evidence on dropped tokens (research level)

In a sequence of 4,096 tokens, an expert of DeepSeek-V3 would receive 128 tokens if the load were even, and a capacity factor of 1.25 would allow 160.Load and capacity of an expert \| Balanced load: 8 × 4,096 ÷ 256 = 128 tokens \| Capacity at a factor of 1.25: 160 tokens The effect of dropped tokens on quality has been measured in several studies. In MegaBlocks’ language models on The Pile, an expert model with a capacity factor of 1 lowered the validation loss by 0.15, and one that dropped no tokens lowered it by 0.26 [Gale et al. 2022, Section 3 Motivation: Token Dropping in MoEs] against the dense baseline, and the three sizes trained without dropping reached the same validation loss 1.38, 1.37, and 1.18 times faster [Gale et al. 2022, Section 6.2 MoE Training With Token Dropping] than with systems that drop tokens at their best capacity factor. A larger capacity factor has a cost: raising it from 1.25 to 2.0 during training lengthened the step of ST-MoE’s 32B model by 14% [Zoph et al. 2022, Table 9]. Microsoft states without numbers that models became worse in its experiments when tokens were dropped [Frontier Pre-training at Microsoft AI, ¶36]. Fine-tuning tolerates more: in ST-MoE, models that dropped 10 to 15% of the tokens could perform about as well as models that dropped less than 1% [Zoph et al. 2022, Table 5]. JetBrains found for Mellum 2, with 12B parameters of which 2.5B are active, that capacity factors between 1.0 and 1.5 did not differ meaningfully in quality [Kojic et al. 2026 (Mellum2), Section 3.4 Training Setup, ‘3.4.5 MoE-Specific Training’] in short runs. It nevertheless chose not to drop tokens, and paid with steps that at first took about 15% longer [Kojic et al. 2026 (Mellum2), Section 3.4 Training Setup, ‘3.4.5 MoE-Specific Training’] than with a capacity factor of 1.5, a gap that shrank as the router learned to balance. The evidence thus favours keeping all tokens in pretraining, at a cost in time that balancing reduces.

## 2. Number and size of the experts

**In short.** Three numbers describe an expert layer: how many experts it stores, how many a token uses, and how large each one is. At equal operations for each token, more experts lower the loss, while memory and traffic grow. Many small experts usually do better than a few large ones up to a point, which has to be measured in one stated unit. One shared expert is a sound default. Every active expert receives a copy of the token, so traffic between accelerators grows with their number, and some newer models narrow the copies to pay for more experts.

The design of an expert layer leaves three numbers open: the number of routed experts $E$, the number $k_E$ that a token uses, and the size of each expert. The first two give the *sparsity*, $E/k_E$, and its inverse, the *active share* of the experts, $k_E/E$.

### Total number of experts

At a fixed number of active experts, adding experts adds parameters at almost no cost in operations. In small runs of Kimi K2 with the active parameters held fixed, more experts consistently lowered both the training and the validation loss [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture, ‘Sparsity Scaling Law’]. By the law fitted to such runs, a sparsity of 48 needs 1.69, 1.39, and 1.15 times fewer operations than sparsities of 8, 16, and 32 [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture, ‘Sparsity Scaling Law’] to reach a validation loss of 1.5. Tian et al. fitted a law for the compute that an expert model saves against a dense one at equal loss. The saving grows as the active share falls, but each further increase of the sparsity brings less [Tian et al. 2025, Section 4.2 Scaling Laws for MoE Efficiency Leverage, ‘Interaction of Efficiency Leverage…]. The cost of placing and reaching the experts grows at the same time. Kimi chose the highest of these four values, 48, as a compromise between performance and cost [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture, ‘Sparsity Scaling Law’].

More experts lower the loss at equal operations, while memory and traffic grow with them. Choose the sparsity at which the remaining gain no longer pays for the memory and traffic.

### Size of an expert

The size of an expert can be chosen separately from the number active. DeepSeekMoE named two weaknesses of a layer with few large experts: a large expert receives tokens of many unrelated kinds, and knowledge that all tokens need is learned again in every expert [Dai et al. 2024a, Section 1 Introduction]. Its remedy is to divide each expert into $m$ smaller ones with $1/m$ of the inner width [Dai et al. 2024a, Section 3.1 Fine-Grained Expert Segmentation], and to select $m$ times as many. The operations for a token stay the same, but the experts can be combined in many more ways. In its ablations, each further division improved the performance of the model [Dai et al. 2024a, Section 4.4 Ablation Studies, ‘Fine-Grained Expert Segmentation’].

The number by which an expert is smaller is its expert granularity. Studies define it with different reference sizes, which differ by a factor of two, so a statement about the best granularity is meaningful only with its definition (box below). Here it is $2h$, twice the width of the model, divided by the inner width of an expert, the unit of Tian et al.

In the units of Tian et al., the experts of DeepSeek-V3 have a granularity of 7.Granularity of the experts of DeepSeek-V3 \| 2 × 7,168 ÷ 2,048 = 7 Tian et al. found, in models trained on more tokens than the compute-optimal number, a loss that first falls and then rises with granularity, and an optimum that changed little and lay near 12 in their experiments [Tian et al. 2025, Section 4.1 Empirical Study on the Interplay between Efficiency Leverage and MoE Architec…]. The earlier law of Krajewski et al. found the loss falling throughout, and Lecture 3.0 §5 describes why the two laws differ.

Smaller experts also cost efficiency. DeepSeekMoE 16B stopped at a quarter of a standard network because very small experts may make the computation less efficient [Dai et al. 2024a, Section 5.1 Experimental Setup, ‘Model Settings’]: small matrices keep the matrix units of an accelerator less busy, and more experts mean more routing work.

Smaller experts help up to a point. Compare granularities only in one stated unit, and count the lower efficiency of small matrices against the gain.

### Shared experts

A shared expert takes in what all tokens need: every token passes through it, and one routed expert fewer is selected in exchange [Dai et al. 2024a, Section 3.2 Shared Expert Isolation]. In DeepSeekMoE’s ablation at equal parameters, isolating one shared expert improved performance on a majority of benchmarks [Dai et al. 2024a, Section 4.4 Ablation Studies, ‘Shared Expert Isolation’]. When the shared expert of the trained model was disabled and one more routed expert activated, the loss on the Pile rose from 1.808 to 2.414 [Dai et al. 2024a, Section 4.5 Analysis on Expert Specialization, ‘Shared Experts Are Irreplaceable by Route…], which the authors read as a sign that it holds knowledge that the others lack. This is what a trained model loses, and not what a model trained without a shared expert would lose. Tian et al. varied the share of shared experts, found that having none was usually suboptimal [Tian et al. 2025, Section 4.1 Empirical Study on the Interplay between Efficiency Leverage and MoE Architec…], and conclude that in practice one shared expert is typically best [Tian et al. 2025, Section 4.2 Scaling Laws for MoE Efficiency Leverage]. With small training budgets, a slightly larger share did better [Tian et al. 2025, Section 4.1 Empirical Study on the Interplay between Efficiency Leverage and MoE Architec…].

Start with one shared expert. Models trained without one were usually worse in the two studies that compared them, and a larger share helped only in small runs.

### Traffic between accelerators

The experts of a large model are spread over many accelerators, and each active expert receives a copy of the token’s full vector of width $h$. The values sent for one token and one layer are therefore the number of active experts times the width, and more active experts mean more traffic. DeepSeek-V3 limited each token to experts on four servers for this reason, as Lecture 1.2 §7 explains.

*Latent experts* lower the width instead. A matrix first projects the token to a narrower width, the routed experts read and write vectors of that width, and a second matrix projects their sum back. In the original design, by NVIDIA, this divides the traffic of a standard expert layer by $\alpha$ [Elango et al. 2026, Section 3 LatentMoE Architecture], where $\alpha$ is the ratio of the two widths.

Kimi K2 sends each token to 8 experts at its full width. Its successor Kimi K3 uses 16 experts at a latent width of 3,584, half of the model width [Team et al. 2026b, Table 1]. Both send 57,344 values in each direction, so K3 doubled the active experts at unchanged traffic for each layer. At full width it would send twice as many.Values sent for one token in one layer, in each direction \| Kimi K2: 8 experts × 7,168 = 57,344 \| Kimi K3: 16 experts × 3,584 = 57,344 \| Kimi K3 at full width: 16 × 7,168 = 114,688 Figure 1 draws both designs, and that of DeepSeek-V3.

**Figure 1.** Each line carries one copy of a token to one active expert and one result back. Kimi K3 first halves the vector, and can therefore send it to 16 experts for the traffic of 8. *Try:* Kimi K2 and DeepSeek-V3, whose copies have the full width. *Simplified:* shared experts are not drawn. How many copies cross between accelerators depends on where the experts are placed (see Lecture 4.4).

NVIDIA’s design gained accuracy at 95B parameters without a normalisation in this narrow path (§12). Kimi K3 and Marin added one, because their activations grew too large or quality was lost without it (box below).

The values a token sends are its active experts times their input width. A narrower input pays for more experts, but test whether the narrow path needs a normalisation.

Three definitions of granularity

Studies define it with different reference sizes. Krajewski et al. (Krajewski et al. 2024), whom Tian et al. cite as Ludziejewski et al., divide the inner width of a dense feed-forward network, usually $4h$, by that of an expert. Tian et al. divide $2h$ by it, so that the same expert has half the granularity in their units that it has in those of Krajewski et al.: in the notation of Tian et al., $G=2d_{\text{model}}/d_{\text{expert}}$ replaces $G=4d_{\text{model}}/d_{\text{expert}}$, to agree with the practice of leading models [Tian et al. 2025, Section 6.1 Comparison with Previous Works, ‘Comparison with Ludziejewski et al. (2024)’]. A third paper calls granularity the count of active experts for a token [Boix-Adsera and Rigollet 2025, Section 1 Introduction]. Tian et al. give their optimum as about 12 in one place and as between 8 and 12 [Tian et al. 2025, Section 1 Introduction] in another.

State the unit of granularity with every value. The units of Krajewski et al. and Tian et al. differ by a factor of two.

Normalising the narrow path

Kimi reports that the series of matrices on the path through the routed experts, at 2.8T parameters, made the activations on this path explode [Team et al. 2026b, Section 2.3 Stable LatentMoE]. Kimi K3 therefore normalises the sum of the experts’ outputs before the second projection, and uses an activation function with bounded values [Team et al. 2026b, Section 2.3 Stable LatentMoE]. Marin, an open project that trained a 535B model, first saw in small tests a compute efficiency of 0.74–0.75 [Architecture Decisions for Marin 535B-A23B, Normalized latent MoE]: the baseline reached the same loss with three quarters of the compute. With a learnable normalisation of the latent vector it measured 1.25 times the compute efficiency [Architecture Decisions for Marin 535B-A23B, Normalized latent MoE] against, in our reading, the version without it. This would still leave the design slightly behind the baseline in loss for the same compute.Latent experts of Marin against the baseline \| 0.745 × 1.25 = 0.93 of the baseline’s compute efficiency Marin kept it for the halved traffic [Architecture Decisions for Marin 535B-A23B, Normalized latent MoE].

Test a narrow path with and without a normalisation of the latent vector, against a baseline that is trained with the same compute.

Parameters in lookup tables

Experts are one way to store parameters that a token does not use. A table of vectors is another. In DeepSeek’s module Engram, the last two to $n$ tokens at each position (an n-gram) are hashed, each hash selects one row of a table, and a gate decides how much of the fetched vector enters the residual stream. Unlike a router, the table does not need the hidden state. Which rows will be read is known before the forward pass begins [Cheng et al. 2026b, Section 2.5 System Efficiency: Decoupling Compute and Memory], so the tables can stay in the memory of the host and the rows can be fetched in advance.

DeepSeek-V4.1-Flash holds 196B parameters in two such modules [DeepSeek-AI et al. 2026b, Section 2.4 Efficient Architectural Extensions, ‘2.4.2 Engram’], of which a token reads 48 rows.Parameters in the tables of DeepSeek-V4.1-Flash \| 2 modules × 3 lengths × 8 hashes × 16 million rows × 256 values = 197 billion \| Read by one token: 2 × 3 × 8 = 48 rows, or 12,288 values Qwen4-35B-A3B has 35B parameters with 3B active, and a further 20B in n-gram embeddings [Qwen Team 2026, Qwen4-35B-A3B model card, Model Overview].

Whether a table is worth parameters taken from the experts is disputed. At a fixed total, both laboratories found the lowest loss at a similar share, each counted in its own way. DeepSeek saw the validation loss fall from 1.7248 to 1.7109 with 20 to 25% of the inactive parameters in the table [Cheng et al. 2026b, Section 3.1 Optimal Allocation Ratio Between MoE and Engram, ‘Results and Analysis’], and Qwen saw 1.202 fall to 1.197 with 25% of the parameters in the table, and rise again to 1.201 at 50% [Qiu et al. 2026c, Table 8], a result it calls consistent with the earlier one [Qiu et al. 2026c, Section 2.3 N-gram Embedding, ‘Allocation under Fixed Parameter Budget’]. On benchmarks they differ. DeepSeek reports MMLU from 57.4 to 60.4 [Cheng et al. 2026b, Table 1] at 26.7B total parameters, whereas Qwen finds no clear gain on benchmarks over the model that has experts only [Qiu et al. 2026c, Section 2.3 N-gram Embedding, ‘Allocation under Fixed Parameter Budget’]. The two settings differ in size, training length, and placement of the tables, and neither repeated its runs, so the cause of the disagreement is not known.

A lookup table adds parameters without traffic between experts, although its rows have to be fetched from wherever the table is held, in inference the memory of the host. At a fixed total its value on benchmarks is disputed.

Configurations of four models

The successors of the running example changed the three numbers in different directions. Sparsity is the ratio of routed experts to active ones.Sparsity of four models \| DeepSeek-V3: 256 ÷ 8 = 32 \| Kimi K2: 384 ÷ 8 = 48 \| DeepSeek-V4.1-Flash: 384 ÷ 6 = 64 \| Kimi K3: 896 ÷ 16 = 56

| Model               | Routed experts | Active | Shared | Sparsity | Inner width of an expert | Total and active parameters      |
|:--------------------|---------------:|-------:|-------:|---------:|:-------------------------|:---------------------------------|
| DeepSeek-V3         |            256 |      8 |      1 |       32 | 2,048                    | 671B and 37B                     |
| Kimi K2             |            384 |      8 |      1 |       48 | 2,048                    | 1.04T and 32.6B                  |
| DeepSeek-V4.1-Flash |            384 |      6 |      1 |       64 | 2,304                    | 552B and 16B, and 196B in tables |
| Kimi K3             |            896 |     16 |      2 |       56 | 3,072, input 3,584       | 2.78T and 104B                   |

*Sources:* Kimi K2 has a model width of 7168 and experts with an inner width of 2048 [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture]. DeepSeek-V4.1-Flash has 384 routed experts of inner width 2304, 6 of them active for a token, and 1 shared expert in each expert layer [DeepSeek-AI et al. 2026b, Section 4.2 Pre-Training Setups, ‘4.2.1 Model Setups’]. Kimi K3 has 2.78T total, 104.2B activated [Team et al. 2026b, Table 1].

Both successors are sparser than their predecessors, but DeepSeek selects fewer experts than before and Kimi twice as many.

Both successors are sparser than the running examples. The number of active experts moved in both directions, so neither count follows from the other.

## 3. Load balancing

**In short.** A router left to itself can send more and more tokens to a few experts, which then learn more and attract still more tokens. The other experts stay untrained, and the busiest one sets the time of the step. The classical remedy adds a penalty for uneven loads to the loss, but a penalty strong enough to balance well degraded the model in tests. DeepSeek-V3 adds instead a small number for each expert, a bias, to the scores used for the selection only, and adjusts it after each step from the loads of that step. The bias steers the choice without a gradient of its own.

Nothing in the router makes the loads of the experts equal, and uneven loads cost twice, in quality and in time. Large models correct them in one of two ways, by an additional loss or by a bias.

### Why a router becomes uneven

A router is trained like the rest of the model. The usual explanation of uneven loads is that an expert that receives more tokens improves faster, which raises its scores further. Without a correcting force the router can enter *routing collapse*, a state described by Shazeer et al. in which it only ever chooses a few experts, so that the others receive too little training [Dai et al. 2024a, Section 3.3 Load Balance Consideration].

Uneven loads also cost time. The tokens of an expert are computed on the accelerator that holds it, and the other accelerators wait for the busiest one, so that an unbalanced load makes the computation less efficient when the experts are spread over accelerators [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘Auxiliary-Loss-Free Load Balancing’]. Balance is measured by the *maximal violation* (MaxVio), the excess of the busiest expert over the balanced load, divided by that load: 0 means that the busiest expert has exactly its share, and 1 that it has twice its share.

Uneven loads can reinforce themselves, and they waste parameters as well as time. A router needs a force that pushes towards balance.

### Balancing by an additional loss

The classical remedy adds an *auxiliary loss* to the loss of the predictions. For each expert it multiplies the share of tokens that the expert received by the average score that the router gave it, and sums over the experts. Its gradient lowers the scores of experts that are both chosen often and rated highly, and thus pushes towards an even load. The value of the sum does not measure the balance, however, since an uneven load can also give a smaller sum.An uneven load with a smaller sum \| Two experts, four tokens. An even load with equal scores: 0.5 × 0.5 + 0.5 × 0.5 = 0.50 \| Uneven: three tokens go to expert 1 with scores of 0.51 and 0.49, and one to expert 2 with 0.01 and 0.99 \| Average scores: (3 × 0.51 + 0.01) ÷ 4 = 0.385 and 0.615 \| 0.75 × 0.385 + 0.25 × 0.615 = 0.44

The weight is a compromise. Wang et al. varied it at 1B parameters and found that a small weight lets the routing collapse, while a large one keeps the load even at a notable cost in the quality of the model [Wang et al. 2024a, Section 2.2 Auxiliary Loss for Load Balance, ‘The Dilemma Between Load Balance and Model…]. The authors attribute the loss of quality to gradients of the additional loss that interfere with those of the prediction [Wang et al. 2024a, Abstract].

An auxiliary loss balances through the gradient, which also has to serve the prediction. Its weight needs tuning, because too small a value fails to balance and too large a value costs quality.

### Balancing by a bias

DeepSeek-V3 adopts the method of Wang et al. and adds a bias for each expert to the scores that decide the selection [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘Auxiliary-Loss-Free Load Balancing’]. Two properties make the method work. First, the bias changes which experts are selected, but not how much their outputs count, because the gate weights are computed from the scores without the bias [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘Auxiliary-Loss-Free Load Balancing’]. It is not part of the loss and adds no gradient. Second, it is adjusted by a fixed small step, written $u_{\mathrm{b}}$: after each training step, the bias of an overloaded expert is lowered and that of an underloaded expert is raised [DeepSeek-AI et al. 2024b, Section 2.1 Basic Architecture, ‘Auxiliary-Loss-Free Load Balancing’].

The update uses loads that have already been observed. If the load of the current sequence were used, a token’s choice of experts would depend on the tokens after it [Wang et al. 2024a, Section 3 Auxiliary-Loss-Free Load Balancing Strategy], which a model that predicts the next token must not see.

Figure 2 simulates the update for an invented router with 16 experts. Each token selects 2 of them, and a batch has 512 tokens, so that the balanced load is 64 tokens for each expert. The router prefers some experts to others by a fixed amount. Without the bias, the busiest expert receives about three times its share in every batch, 186 tokens instead of 64 in the first.Load of the busiest expert in the figure \| Balanced load: 2 × 512 ÷ 16 = 64 tokens \| An excess of 1.9: (1 + 1.9) × 64 = 186 tokens With the bias, its excess falls below 0.3 of its share within a few dozen batches.

**Figure 2.** A bias for each expert removes most of the uneven load of a simulated router. Above: tokens of each expert in one batch, with the balanced load dashed and the excess in magenta. Below: the excess of the busiest expert over 300 batches. *Try:* a step of 0.001, which balances slowly, and one of 0.03, which overshoots. *Simplified:* the preferences of the router are fixed, whereas in training they change.

At 1B parameters, the bias gave a perplexity of 9.50 and a MaxVio of 0.04, against 9.56 and 0.72 with the auxiliary loss [Wang et al. 2024a, Table 2], and the result at 3B was similar. A lower perplexity means a better prediction. As in the figure, a step that is too small converges slowly, and one that is too large makes the biases fluctuate [Wang et al. 2024a, Section 4.3 Empirical Studies on Bias Update Algorithm, ‘Update rate’]. DeepSeek-V3 uses a step of 0.001 for the first 14.3T tokens and of 0 for the last 500B [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’]. Beside the bias it keeps an auxiliary loss with a very small weight (box below).

A bias changes the choice of experts and not the weight of their outputs, so it balances without a competing gradient. Update it from past loads only, and test the size of its step.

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

The bias method selects with $\pi_{i,t} + \chi_i$ and weights with $\pi_{i,t}$. After each step, with $\mathrm{load}_i$ the tokens of expert $i$ and $\overline{\mathrm{load}} = k_E n_{\mathrm{batch}}/E$ the balanced load,

$$
\chi_i \leftarrow \chi_i + u_{\mathrm{b}}\,\mathrm{sign}\big(\overline{\mathrm{load}} - \mathrm{load}_i\big).
$$

The maximal violation is $\text{MaxVio}=\frac{\max_{i}\text{Load}_{i}-\overline{\text{Load}_{i}}}{\overline{\text{Load}_{i}}}$ [Wang et al. 2024a, Section 4.1 Experimental Setups, ‘Metrics’].

The auxiliary loss acts through the scores, the bias through the selection alone.

Faster balancing for many experts

A fixed step is either slow or restless, as Figure 2 shows, and more so with many hundreds of experts. Kimi K3, with 896 experts, therefore drops the step. Its *quantile balancing* derives the bias of each expert from a quantile of the router’s scores [Team et al. 2026b, Section 2.3 Stable LatentMoE, ‘2.3.3 Quantile Balancing’]: from the scores of the last batch it computes the bias with which each expert would have received exactly its share. Reflection’s Beam 2.0 does the same with 256 experts, because the fixed step can lag behind rapid shifts of the routing early in training [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation].

A quantile over a whole batch needs, taken literally, every score in one place. Kimi K3 approximates it with a histogram of 1,000 bins [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation], as Reflection describes it. Beam 2.0 computes it exactly with four rounds of distributed radix histograms of 256 bins [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation]: each round counts the scores by one of their four bytes and narrows the search to one bin, so that every expert sends 1,024 counts in all, about as many as the approximate method (our reading). Reflection reports a peak load per expert about 5 times lower early in training, and a stable load within 100 steps [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation], without naming the method it compared with.

With many hundreds of experts, consider setting the bias from the quantile of the scores, as two developers do, instead of moving it by a fixed step.

Two kinds of token

In a model that reads pictures, text and image tokens may prefer different experts. One bias for each expert balances only their sum, which may hide an imbalance within each kind [DeepSeek-AI et al. 2026b, Section 2.1 Overview, ‘Multimodal Auxiliary-loss-free Load Balancing for MoEs’]. DeepSeek-V4.1-Flash therefore keeps separate biases for text and for image tokens [DeepSeek-AI et al. 2026b, Section 2.1 Overview, ‘Multimodal Auxiliary-loss-free Load Balancing for MoEs’] and updates each from its own load. Youtu-VL 2.0 does the same with quantile balancing, with separate bias vectors for text and vision in every expert layer [Zhang et al. 2026 (Youtu-VL 2.0), Section 3.3 Modality-aware capacity, routing, and memory, ‘3.3.2 Modality-aware Quantile…], while all experts stay open to both kinds [Zhang et al. 2026 (Youtu-VL 2.0), Section 3.3 Modality-aware capacity, routing, and memory, ‘3.3.2 Modality-aware Quantile…]. Neither report gives a run without the separation. Baidu’s ERNIE 5.0 uses one router and one pool of experts for text, images, video, and audio, with no parameters or routing rules reserved for one kind of data [Wang et al. 2026 (ERNIE 5.0), Section 6.4 Discussion, ‘6.4.1 Modality-Agnostic Expert Routing’], and lowered the step of the bias from $1\times 10^{-4}$ in pretraining on sequences of 8K tokens [Wang et al. 2026 (ERNIE 5.0), Section 3.2 Training Recipe, ‘Stage 2: 32K&128K Mid-Training’] to a tenth of it in mid-training. Lecture 3.5 describes how pictures enter the model.

When tokens of different kinds share the experts, measure the load of each kind separately. Two reports also balance each kind separately, without a test of the alternative.

The router z-loss

A second additional loss concerns numerical stability rather than balance. A softmax router exponentiates its logits, and these additional exponentials in the router can enlarge rounding errors [Zoph et al. 2022, Section 3.4 Selecting a Precision Format: Trading Efficiency and Stability, ‘Sparse exper…]. In the largest models of ST-MoE, computing the router in 32-bit numbers did not suffice [Zoph et al. 2022, Section 3.3 Stability and Quality Tradeoffs when Constraining Activations and Gradients]. ST-MoE therefore adds the square of the logarithm of the sum of the exponentiated logits, which makes large logits of the router costly [Zoph et al. 2022, Section 3.3 Stability and Quality Tradeoffs when Constraining Activations and Gradients], with a weight of $c_{z}=0.001$, the value that gave the best model after pretraining in a sweep [Zoph et al. 2022, Section 3.3 Stability and Quality Tradeoffs when Constraining Activations and Gradients]. In its study of stability, the baseline was stable in 4 of 6 runs, while update clipping and the router z-loss were each stable in 3 of 3, but clipping lowered quality to −4.206 against −1.741 with the z-loss [Zoph et al. 2022, Table 4]. Mellum 2 still combines its auxiliary loss with a z-loss of weight $10^{-3}$, added to stabilise the training [Kojic et al. 2026 (Mellum2), Section 3.4 Training Setup, ‘3.4.5 MoE-Specific Training’]. DeepSeek-V3, with sigmoid scores, does not mention it.

For a softmax router, a small penalty on large logits improved stability in one study without the loss of quality that clipping brought.

#### Why the bias update converges (research level)

Han et al. analyse the update as an optimisation method. Assigning tokens to experts with an equal number each is an assignment problem. The biases are its dual variables, prices for the capacity of each expert, and the update is a primal-dual method for this problem that makes a single update in each training step, with a constant computing time [Han and Zhong 2025, Abstract]. In a simplified setting where the scores of the tokens stay the same in every iteration [Han and Zhong 2025, Section 2.1 Allocation Problem: Integer Program and Relaxation], they prove three results: a condition under which the Lagrangian objective improves monotonically, a rule of preference by which overloaded experts pass tokens to underloaded ones, and a guarantee that the load becomes approximately balanced [Han and Zhong 2025, Abstract]. A bound for random scores needs a step that decreases, unlike DeepSeek’s constant one (Han and Zhong 2025). These results explain why the update balances. They do not show that it preserves quality, and do not claim to. Softmax scores make the bias harder to tune, since their normalisation ties the scores together, so that the gap between two experts also changes with the scores of all others [Wang et al. 2024a, C.2 Loss-Free Load Balancing with Softmax Gate], one reason why the method and sigmoid scores appear together.

## 4. Multi-token prediction

**In short.** A language model is normally trained to predict only the next token. Multi-token prediction adds a small module that predicts, from the same position, also the token after it, and adds its error to the loss. In DeepSeek-V3 the module costs about 4% of the operations for a token by our estimate, raised most benchmarks in the authors’ ablation, one on code by far the most, and can be discarded after training. Kept for generation, its guess is accepted 85 to 90% of the time. In 2026 some large models still train with such a module, while others leave it out and train a separate drafting model later.

Multi-token prediction changes the loss that every training step lowers, and not the experts. DeepSeek-V3 introduced it into a large model together with them.

### An additional target at each position

Gloeckle et al. proposed the idea in a simple form: at each position the model predicts the following $n$ tokens with $n$ independent output heads on a shared model [Gloeckle et al. 2024, Abstract]. Each head predicts a later token without knowing the tokens in between. The losses of all heads are added, so that every position provides several training targets instead of one.

DeepSeek-V3 predicts the additional tokens one after another instead [DeepSeek-AI et al. 2024b, Section 2.2 Multi-Token Prediction]. Its module receives the last hidden state of the main model and the embedding of the next token, which is known during training, and predicts the token after it with one additional layer [DeepSeek-AI et al. 2024b, Section 2.2 Multi-Token Prediction, ‘MTP Modules’]. The module shares the input embedding and the output layer with the main model (DeepSeek-AI et al. 2024b).

DeepSeek-V3 uses one module, so that each position predicts one token beyond the next [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Model Hyper-Parameters’]. Its loss has a weight of 0.3 for the first 10T tokens and of 0.1 for the remaining 4.8T [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’]. The report does not give the size of the module. Assuming that its layer is as large as an average layer of the main model, and a vocabulary of about 129,000 tokens (the report gives 128K [DeepSeek-AI et al. 2024b, Section 4.1 Data Construction]), it costs as much as about 1.6 billion active parameters, or about 4% of the operations for a token. More than half of this is the second use of the output layer, which adds no parameters.Cost of one additional module \| One layer: 37 billion ÷ 61 = 0.6 billion active parameters \| Projection: 7,168 × 14,336 = 0.1 billion \| Second pass through the output layer, for a vocabulary of about 129,000 tokens (assumed): 7,168 × 129,280 = 0.9 billion \| Together 1.6 billion, 4% of 37 billion

After training, the module can be discarded, or used for speculative decoding [DeepSeek-AI et al. 2024b, Section 2.2 Multi-Token Prediction, ‘MTP in Inference’]. In speculative decoding, a cheap guess of the next tokens is checked by the full model in one pass (see Lecture 7.4). For DeepSeek-V3, between 85% and 90% of the guesses are accepted [DeepSeek-AI et al. 2024b, Section 5.4 Discussion, ‘5.4.3 Multi-Token Prediction Evaluation’], and the report gives 1.8 times the speed, for one user in our view. With one guess, a pass of the full model yields 1.85 to 1.90 tokens on average.Tokens for each pass of the full model \| 1 + 0.85 = 1.85 to 1 + 0.90 = 1.90

An additional module turns each position into two training targets at a cost of a few per cent of the operations, and can later serve as a drafter for generation.

### Evidence and practice

DeepSeek-V3’s ablation added a module of one step to models of 15.7B and 228.7B parameters and discarded it for evaluation, so that the cost of inference was unchanged. In the larger model the score on HumanEval, a benchmark of code, rises from 44.5 to 53.7 [DeepSeek-AI et al. 2024b, Table 4], but MBPP, a second benchmark of code, only from 61.6 to 62.2 [DeepSeek-AI et al. 2024b, Table 4]. GSM8K, on mathematics, rises from 72.3 to 74.0, and MMLU, on knowledge, falls from 67.5 to 66.6 [DeepSeek-AI et al. 2024b, Table 4]. Most benchmarks thus gain, but unevenly.

Practice divided in 2026. DeepSeek left the module out of the pretraining [DeepSeek-AI et al. 2026b, Section 2.1 Overview] of V4.1-Flash and trained a separate drafting model afterwards. Marin avoided it because of its memory, its effect on utilisation, and the success of separate drafting models [Architecture Decisions for Marin 535B-A23B, Open questions and further considerations]. Kimi K3 keeps one such module [Team et al. 2026b, Table 1], as Kimi K2 did, and MiniMax-M4 trains with one so that the main model converges faster [MiniMax et al. 2026, Section 2.4 Additional Architectural Details, ‘2.4.3 Draft Model’]. These reports give no comparison of the same large model with and without the module, so DeepSeek-V3’s ablation is the main evidence that we have for it as an objective.

Treat multi-token prediction as optional. Weigh its gain in one large ablation against its memory, and against a drafter that can be trained after pretraining.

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

Parallel heads predict later tokens without the tokens in between. Sequential modules give each step the token before it.

Results at smaller sizes

Gloeckle et al. compared models of 0.3B to 13B parameters. On code, their 13B models solve 12% more HumanEval and 17% more MBPP problems than next-token models [Gloeckle et al. 2024, Abstract], but at small sizes the additional targets made the models worse than the baseline [Gloeckle et al. 2024, Figure 3]. On natural language at 7B, two tokens performed on par with one, and four performed worse [Gloeckle et al. 2024, Section 3.7 Multi-token prediction on natural language].

The effect depends on size and task. In one study the additional targets help code at 13B parameters, and four of them harm models of 0.6B parameters and less.

#### One module for several draft steps (research level)

The sequential design has one module for each depth. If a single module is applied repeatedly instead, its drafts become worse at depths for which it was not trained [Reflection 2026, Beam 2.0 post, Designed for fast inference], because each step reads the output of the step before. Reflection’s variant for Beam 2.0 reuses one layer with three changes (Reflection 2026, Beam 2.0 post). Every step begins anew with the last streams of the main model [Reflection 2026, Beam 2.0 post, Designed for fast inference]. From the second step on it adds the state of the previous draft through a learned projection [Reflection 2026, Beam 2.0 post, Designed for fast inference], and it attends to keys and values that stay as they were at the first step [Reflection 2026, Beam 2.0 post, Designed for fast inference]. The second step then has the same form of input as all later ones, so training at two depths [Reflection 2026, Beam 2.0 post, Designed for fast inference] is meant to cover longer drafts. The developer reports 30 to 50% faster generation of rollouts for reinforcement learning, while the acceptance fell little in hundreds of steps [Reflection 2026, Beam 2.0 post, Designed for fast inference], without stating the baseline, the length of the drafts, or the effect on the loss of the main model.

## 5. Hyperparameters from small to large models

**In short.** The large run is trained once, so its learning rate and other hyperparameters are chosen on small models. In the usual setup the best learning rate of a narrow model is too large for a wide one, because the output of a wider layer changes more for the same step. Parameterisations such as µP scale the initial weights and the learning rate of each kind of weight with the width, so that the best values stay the same. Experts add a further condition: the small model should have the same active share, and experts of the same size relative to the width. Where no rule is known, teams fit a law for how the best value moves, which describes only the architecture, optimiser, and data that were tested.

Lecture 3.0 §6 explains why a comparison of designs on small models misleads if the small models are tuned badly. Tuning them well requires a rule for how the best values change with the size of the model.

### Why the best learning rate changes with width

Consider one weight matrix that maps a vector of width $h$ to an output. Under Adam every entry of the matrix moves by about the learning rate in each step, whatever its gradient (Background). One output is a sum over the $h$ inputs. Because the gradient is built from these same inputs, the changes of the entries point the same way as the inputs, and their effects on the output largely add up instead of cancelling. The change of the output therefore grows about in proportion to $h$.

**An example.** The following calculation gives an upper bound, because it assumes that every entry moves by the full learning rate and that all effects add up. Take inputs and outputs of size about 1 and a learning rate of 0.001. At width 256 one step then changes an output by about 0.26, a quarter of its size, and at width 4,096 by about 4.1, sixteen times as much and several times the output itself. Real steps are smaller, but the ratio between the widths remains about the same. Dividing the learning rate of the wider matrix by 16 restores the change.Upper bound of the change of an output in one step \| Width 256: 256 × 0.001 = 0.26 \| Width 4,096: 4,096 × 0.001 = 4.1, 16 times as much \| Corrected learning rate: 0.001 × 256 ÷ 4,096 = 6.25 × 10⁻⁵, which gives 0.26 again A learning rate tuned on the narrow model is thus far too large for the wide one, and a run that uses it may diverge.

Yang et al. observed this in transformers: with the usual initialisation and one learning rate for all weights, the best learning rate changed with the width, whereas it stayed the same under their own rules [Yang et al. 2022, Section 1 Introduction].

The same learning rate moves the outputs of a wider layer more. A value tuned on a narrow model cannot be copied to a wide one without a rule.

### Rules that keep it constant

The *maximal update parameterisation* (µP) of Yang et al. sets the scale of the initial weights and the learning rate of each kind of weight as a function of the width. With it, a step changes each layer by a similar amount at any width [Yang et al. 2022, Section 1 Introduction]. For Adam the rule is the correction of the example: the learning rate of the hidden matrices is divided by the factor by which the width grows, while that of the input embeddings and the biases stays unchanged. The procedure built on it is to set up the large model by these rules, tune a small one, and use its best values for the large one without further tuning [Yang et al. 2022, Abstract]. For a model of 6.7B parameters, the tuning cost 7% of the pretraining [Yang et al. 2022, Section 7.4 GPT-3].

The rules have limits. They do not cover the settings that prevent overfitting, because these depend on the amount of data, which the rules do not contain [Yang et al. 2022, E.1 Further Discussions on Hyperparameter Categories, ‘Hyperparameters That Don’t Transfe…]. The small model also needs a minimum size, for example a width of 256 and a depth of 4 [Yang et al. 2022, Section 6.1 Empirical Validation and Limitations].

Depth needs a rule of its own, because with more layers the sum of their changes to the residual stream grows. One such rule, CompleteP, is described in the box below.

Scale each kind of weight by its own rule for width and depth, tune at a sufficient minimum size, and tune the settings against overfitting, such as weight decay, separately.

### What experts change

The rules of µP assume layers in which every weight sees every token. Jiang et al. point out that an expert sees only the active share of the tokens of a batch, whereas attention and the router see all of them [Jiang et al. 2026a, Section 3.2 Scaling that preserves sparsity versus topK], so that settings should not be expected to transfer across different shares.

In Kimi K2 a batch holds about 67 million tokens. If the load is even, each of the 384 experts of a layer receives about 1.4 million of them.Tokens for one expert of Kimi K2 in one step \| 67 million × 8 ÷ 384 = 1.4 million \| Against all tokens of the batch: 67 ÷ 1.4 = 48 times fewer An expert’s gradient thus averages over 48 times fewer tokens than that of an attention matrix, and can be expected to be noisier (our reasoning).

Two studies give the conditions under which the rules still hold. Małasnicki et al. derive a µP for expert layers, in which the experts are scaled like hidden matrices and the router like an output layer [Małaśnicki et al. 2025, Section 3.4 Derivation, ‘3.4.2 Optimizer step’]. The learning rate then transfers across width. A larger number of experts shifted it only slightly [Małaśnicki et al. 2025, Section 4.4 Scaling other MoE dimensions], but a change of granularity broke the transfer [Małaśnicki et al. 2025, Section 4.4 Scaling other MoE dimensions]. Jiang et al. keep the share of active experts fixed, add rules for the number and the size of the experts, and report reliable transfer from 51M to 2B total parameters at a fixed token budget [Jiang et al. 2026a, Abstract].

Give the small model the same active share as the large one, and experts of the same size relative to the width. Where this is not possible, use a parameterisation with a rule for them, or tune both as well.

### Fitting the best value

The alternative to a rule is to measure how the best value moves. Many small runs find the best learning rate at each size, and a fitted power law extends it to the large model. In a later paper, Tian et al. did this for sparse models with 1,800 runs of up to 6B parameters, and found that the best learning rate and batch size change with the active share, in a way that neither the total nor the active parameters explain alone [Tian et al. 2026, Abstract]. Their law, $\eta^{*}=0.8343\,C^{-0.1385}A^{0.1361}$ [Tian et al. 2026, Table 4], contains the training compute $C$ and the active share $A$. At equal compute, halving the active share lowers the predicted rate by 9%.Half the active share in the fitted law \| At equal compute: 0.5^0.1361 = 0.91, or 9% lower

A fitted law describes the architecture, optimiser, and data on which it was fitted. Do not assume that it still holds when one of them changes.

The rules in detail

For Adam, the rules of µP are rows of Yang et al.’s Table 3. With $h$ the width of the large model and $h_0$ that of the small one, In µP the Adam learning rate of hidden and output weights scales as 1/fan-in, while that of input weights and biases does not change with width [Yang et al. 2022, Table 3], so that hidden matrices receive $\eta_0\,h_0/h$. Hidden weights keep initial variance 1/fan-in, while output weights are initialised with variance 1/fan-in squared instead of 1/fan-in [Yang et al. 2022, Table 3]. The attention scores are divided by the width of a head instead of its square root, because queries and keys become correlated during training, so that their product $q^{\top}k$ grows roughly in proportion to this width [Yang et al. 2022, Section 4 Unlocking Zero-Shot Hyperparameter Transfer with μ mu P, ‘Transformers with μ m…].

The rules for depth multiply the contribution of each layer to the residual stream by $L^{-\alpha_L}$, where $L$ is the number of layers and the exponent $\alpha_L$ lies between 1/2 and 1. Dey et al. argue for the exponent 1, the rule that they call CompleteP, because no other exponent ensures complete feature learning when width and depth grow [Dey et al. 2025, Section 1 Introduction]. Models of 1.9B parameters, 1.5B without the embeddings, save 11.8% and 34.4% of the operations when trained with this exponent [Dey et al. 2025, Section 1 Introduction] instead of µP, the first for a model of the best shape and the second for a deep, narrow one. Mlodozeniec et al. found transfer for every exponent in this range, and a slightly lower loss at 1/2 for their largest model [Mlodozeniec et al. 2025, Section 2.1 Hyperparameter transfer across model size].

Dey et al. argue against 1/2, because the residual blocks then become linear in the limit of infinitely many layers [Dey et al. 2025, Section 6 Desiderata for Hyperparameter Transfer, ‘Complete Feature Learning’], and extend the rules to the learning rates of biases and normalisation layers, and to AdamW’s weight decay and $\epsilon$ [Dey et al. 2025, Section 1 Introduction]. With $\alpha_L = 1$ the learning rate of the hidden matrices, $\eta_0\,(h_0/h)\,(L/L_0)^{\alpha_L - 1}$, no longer depends on the depth.

µP divides the learning rate of hidden matrices by the growth of the width. CompleteP adds a scale for each layer so that the same rate also suits more layers.

Fitted rates tested on large models

Two teams tested a fitted rate on a large model. Qwen fitted a law for a new architecture with Muon and compared it on a model of 156B parameters, of which 7B are active, with its previous recipe, which also used a smaller batch [Qiu et al. 2026c, Section 3.2 Hyperparameter Scaling, ‘Learning Rate at a Larger Model Scale’]. The previous recipe ended $7.8\times 10^{-3}$ above the predicted optimum in loss, and four settings near the prediction ended within $7\times 10^{-4}$ of each other [Qiu et al. 2026c, Section 3.2 Hyperparameter Scaling, ‘Learning Rate at a Larger Model Scale’]. Kim et al. combined both routes for a model of 155B: a µP across width, then a fit across the number of tokens. Their only test at full size is one stable run, because sweeps that would verify the rate are computationally infeasible [Kim et al. 2026g, Section 5 Conclusion]. The reports of DeepSeek-V3 and Kimi K2 do not say how their learning rates were chosen, so neither can be cited as an example of µP or of a fitted law.

A fitted rate has been checked at full size against one earlier recipe, and otherwise only by the stability of a single run.

#### Batch size, length of the run, and weight decay (research level)

A change of batch size or length of the run also moves the best values. Mlodozeniec et al. derive for AdamW a square-root rule from the condition that the weights follow the same stochastic differential equation, their limit for small steps, at every batch size [Mlodozeniec et al. 2025, Section 2.2 Hyperparameter transfer across batch-size]: the learning rate and the weight decay grow with the square root of the factor by which the batch grows, and over a longer run the best learning rate falls roughly as $\frac{1}{\sqrt{\kappa}}$ [Mlodozeniec et al. 2025, Section 2.3 Hyperparameter transfer in training duration], where $\kappa$ is the factor by which the steps grow. With separate settings for 13 kinds of module, tuned at 50M parameters, per-module hyperparameters transferred to 1.3B parameters and 26B tokens (420 times the compute) reach equal loss 27% faster [Mlodozeniec et al. 2025, Section 3.3 Optimal per-module hyperparameters transfer with scale]. Unlike Dey et al., they find transfer for every exponent of depth from 1/2 to 1, and at $\frac{1}{2}$ their largest model reached a slightly lower loss [Mlodozeniec et al. 2025, Section 2.1 Hyperparameter transfer across model size]. Bordelon et al. had combined µP with a factor of $1/\sqrt{\text{depth}}$ on each residual branch [Bordelon et al. 2023, Abstract].

Weight decay has a scale of its own. Bergsma et al. express it as a time scale in units of the run, $\tau_{\mathrm{wd}}$ = (batch size in tokens) / $(\eta_{\max} \lambda_{\mathrm{wd}} D)$ for $D$ training tokens and a peak learning rate $\eta_{\max}$ [Bergsma et al. 2025, Section 2.2 Methods: The AdamW timescale for LLMs, τ tau , and its scaling], whose best value falls from around 1.0 at 1 token per parameter to 0.01 [Bergsma et al. 2025, Section 2.4 Results: τ tau and scaling λ lambda] at 1,000 tokens per parameter. CompleteP holds this time scale fixed instead, and the two rules have not been compared in the texts read here.

## 6. Learning-rate schedules

**In short.** The learning rate is not constant during a run. A cosine schedule lowers it smoothly from the start and has to know when the run will end. A schedule with a long constant phase and a short final decay, warmup-stable-decay (WSD), can be stopped, extended, or branched at any checkpoint of the constant phase, and in small studies it matches the cosine schedule after a decay of 10 to 20% of the run. A law fitted on one small model describes why: in it, progress depends on the sum of the learning rates, and the decay at the end brings an additional reduction of the loss. In 2026 Kimi K3 and Marin returned to a decay over the whole run, which was better in their own comparisons.

§5 chose the peak learning rate. A run also needs its course: a short *warm-up* from zero, then a high rate, and a lower one at the end. The course affects the final loss, and also the freedom to change the plan of a run that is already under way. Lecture 2.3 §5 describes the data that large runs read while the rate falls.

### Decay over the whole run

The cosine schedule lowers the rate after the warm-up along half a period of a cosine, from its peak at the start to a minimum at a chosen last step. The last step is fixed when the run starts, and the schedule is best only if the run ends there. Hoffmann et al. found that a schedule longer than the run by more than 25% noticeably degrades the result [Hoffmann et al. 2022, D.1 Approach 1: Fixing model sizes and varying training sequences]. In a sweep on a small model, a schedule that ended before the run was not optimal either [Hu et al. 2024a, Section 4.1 Analysing Cosine LRS].

A cosine schedule has to know the end of the run. In two studies, a run that stopped earlier or went on longer than its schedule lost quality.

### A constant phase with a late decay

The alternative keeps the rate constant after the warm-up and lowers it only in a final phase. MiniCPM proposed to divide training into a stage of high learning rate and a stage of decay [Hu et al. 2024a, Section 4.2 WSD LRS] and called the schedule warmup-stable-decay (WSD). In MiniCPM’s runs with a model of 36 million parameters, a decay over 10% of the tokens sufficed for the best result, while 2.5% did not [Hu et al. 2024a, Section 4.3 Experiments]. Hägele et al. compared it with the cosine schedule on a model of 210M parameters and found that the best schedules of both kinds performed almost identically, also when the length of the run changed [Hägele et al. 2024, Section 3.2 Experimental Comparison]. In a sweep at 124M parameters, a decay longer than about 20% of the run brought no further benefit [Hägele et al. 2024, Section 3.2 Experimental Comparison].

The gain is freedom. Any checkpoint of the constant phase can be finished by a decay, and the run can go on from the checkpoint before the decay at the high rate [Hu et al. 2024a, Section 4.3 Experiments], so that one run yields models for several lengths. The checkpoints of the constant phase have to be kept for this.

Both models use a long constant phase and a late decay. Kimi K2 held $2 \times 10^{-4}$ for 10T tokens and then decayed it to a tenth over 5.5T [Kimi Team 2025 (Kimi K2), Section 2.5 Training recipe]. DeepSeek-V3 held $2.2 \times 10^{-4}$ for 10T tokens and decayed it to a tenth over 4.3T [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Training Hyper-Parameters’], followed by two constant steps over the last 500B tokens. The decay takes 35% of the run of Kimi K2 and 29% of that of DeepSeek-V3, more than the 10 to 20% that the small studies found sufficient.Share of the run in which the learning rate falls \| Kimi K2: 5.5 ÷ 15.5 trillion = 35% \| DeepSeek-V3: 4.3 ÷ 14.8 trillion = 29%, or 32% with its last constant steps

A constant rate with a late decay lets any checkpoint of the constant phase become a finished model, so the length of the run can still be changed.

### Why a late decay suffices

A high rate held for most of the run might seem to waste progress that a falling rate would have made. A fitted formula describes why it need not.

Tissue et al. fitted a formula, the *annealing law*, which predicts the loss at each step from two sums. The first, $S_1$, is the area under the curve of the learning rate [Tissue et al. 2024, Section 3.1 Similarity between Learning Rate, Gradient Norm, and Loss, ‘Training Discount…], the sum of all rates so far, and stands for progress. The second, $S_2$, adds up past reductions of the rate with a slowly fading memory, and gives the additional reduction of the loss during the decay [Tissue et al. 2024, Abstract]. A constant rate has the largest $S_1$ and no $S_2$. A cosine schedule earns $S_2$ but loses half of $S_1$, whereas a decay over the last fifth of a run loses only a tenth.Sum of the learning rates, as a share of a constant schedule \| Cosine to zero: 50% \| Constant for 80% of the steps, then linear to zero: 80% + 20% ÷ 2 = 90%

The constants were fitted on runs of 20,000 steps [Scaling Law with Learning Rate Annealing, Section 1 Introduction] of one model of 594M parameters. For four schedules that the fit had not seen, the law was wrong by 0.2% on average at best [Tissue et al. 2024, Section 3.4 Experiments, ‘Fitting and Prediction Results’], and it predicts a decay over about 10% to 20% of the run as the best [Tissue et al. 2024, Section 4.5 Determining Optimal Annealing Ratio of WSD LRS]. Figure 3 applies it to 60,000 steps, where the two schedules differ visibly. This is our extrapolation, three times beyond the length of the fitted runs, and shows what the law implies and not what was measured.

**Figure 3.** In the annealing law, a late decay (shaded) brings the loss below that of a cosine schedule, although it was higher when the decay began. *Try:* a decay over 2% of the run, which leaves almost no advantage, and one over 60%. *Simplified:* these are predictions, not measured runs. The law was fitted to runs of 20,000 steps of one model at one peak rate. Warm-up and the losses of the first tenth are not drawn.

In the fitted law, progress depends on the sum of the learning rates, and the decay adds a reduction of its own. A late decay keeps most of the sum and still collects most of the gain of the decay.

### Choices in large runs

Reports of 2026 choose different schedules. MiniMax-M4 keeps a warmup-stable-decay schedule [MiniMax et al. 2026, Section 4.2 Training Setups, ‘Training Strategy’], whereas two others decay the rate over the whole run. In the scaling study of Kimi K3, a cosine decay consistently ended at a lower loss than warmup-stable-decay when each had its own best settings [Team et al. 2026b, Section 3.2 Scaling Law]. The report gives no numbers for the difference, and warns that a comparison with shared settings favours one of the two. Marin also found that a linear decay over the whole run was better [Architecture Decisions for Marin 535B-A23B, Linear LR decay] in a sweep of small models, and attributes this to its optimiser, which holds the norm of each weight matrix fixed (§8).

Tune each schedule with its own peak rate. Prefer a constant phase when the end of the run may change. When it is fixed, test a decay over the whole run as well: two teams found it better in 2026, whereas earlier small studies found the two equal.

Formulas of the two schedules

After the warm-up the cosine schedule sets the rate at step $s'$ of the remaining $S'$ steps to

$$
\eta_{\min} + \tfrac12\,\Delta\eta\,\big(1 + \cos(\pi s'/S')\big),
$$

with $\Delta\eta = \eta_{\max} - \eta_{\min}$.

Warmup-stable-decay has a warm-up that ends at step $W$, a stable stage that ends at step $T$, and a decay for the rest of the run [Hu et al. 2024a, Section 4.2 WSD LRS]. With a share $\rho_{\mathrm{dec}}$ of a run of $S$ steps for the decay, which begins at step $s_{\mathrm d} = (1-\rho_{\mathrm{dec}})\,S$, the rate is

$$
\begin{gathered}
\eta_s \;=\; \begin{cases} \eta_{\max}\, s / W & s < W \\ \eta_{\max} & s < s_{\mathrm d} \\ \eta_{\min} + \Delta\eta\, g(x) & \text{after}, \end{cases} \\
x = \frac{s - s_{\mathrm d}}{S - s_{\mathrm d}},
\end{gathered}
$$

where $g$ falls from 1 to 0, linearly as $g = 1 - x$, or as $g = 1 - \sqrt{x}$, the form that Hägele et al. prefer. MiniCPM instead uses exponential annealing [Hu et al. 2024a, Section 6.2 Training Stages].

The cosine schedule needs its last step in advance, and warmup-stable-decay only the start of its decay.

The annealing law with numbers

The law reads, in our notation,

$$
\begin{gathered}
\bar{\mathcal L}(s) = \bar{\mathcal L}_\infty + A_{\mathrm{ann}}\, S_1^{-\gamma_S} - C_{\mathrm{ann}}\, S_2, \\
S_1 = \sum_{i \le s} \eta_i, \\
m_i = \lambda_{\mathrm{m}}\, m_{i-1} + (\eta_{i-1} - \eta_i), \\
S_2 = \sum_{i \le s} m_i ,
\end{gathered}
$$

in the authors’ notation $L(s)=L_{0}+A\cdot S_{1}^{-\alpha}-C\cdot S_{2}$ [Tissue et al. 2024, S0.Ex1]. The factor $\lambda_{\mathrm{m}}$ determines how fast the memory of past reductions fades, and lies typically between $0.99$ and $0.999$ [Tissue et al. 2024, Section 1 Introduction], so that a reduction of the rate goes on lowering the predicted loss for some hundreds to a thousand steps. The constants of the main fit, given in a caption, are L(s) = 2.628 + 0.429 · S1^−0.550 − 0.411 · S2 [Scaling Law with Learning Rate Annealing, Section 1 Introduction] for a peak rate of $2 \times 10^{-4}$ (Tissue et al. 2024).

With these constants, $\lambda_{\mathrm{m}} = 0.999$, and the warm-up ignored, a constant schedule, a cosine to zero, and a decay over the last 20% give the following.The annealing law at 20,000 and 60,000 steps \| Constant: S₁ = 4.00, S₂ = 0.000, loss 2.828 at 20,000 steps and 2.737 at 60,000 \| Cosine to zero: S₁ = 2.00, S₂ = 0.198, loss 2.840 at 20,000 steps and 2.706 at 60,000 \| Constant, then a linear decay over the last 20%: S₁ = 3.60, S₂ = 0.151, loss 2.778 at 20,000 steps and 2.669 at 60,000 \| Late decay against constant, S₁: 3.60 ÷ 4.00 = 90% \| Late decay against cosine, S₂: 0.151 ÷ 0.198 = 76%

| Schedule                        | $S_1$, 20,000 steps | $S_2$, 20,000 steps | Loss, 20,000 steps | Loss, 60,000 steps |
|:--------------------------------|-----------------------:|-----------------------:|-------------------:|-------------------:|
| constant                        |                   4.00 |                      0 |              2.828 |              2.737 |
| cosine                          |                   2.00 |                  0.198 |              2.840 |              2.706 |
| warmup-stable-decay, 20% linear |                   3.60 |                  0.151 |              2.778 |              2.669 |

The values at 60,000 steps extrapolate beyond the fitted runs. At 20,000 steps the cosine schedule ends behind even the constant rate, and at 60,000 steps ahead of it, as the paper reports: the cosine schedule is better than a constant rate in longer runs and worse in shorter ones [Tissue et al. 2024, Section 4.3 It verifies and explains the phenomenon, where constant LRS gets a lower loss…].

In the fitted law, a late decay keeps 90% of the progress of a constant rate and collects three quarters of the gain of a cosine decay.

#### Limits of the studies of schedules (research level)

The controlled studies are small. Hägele et al. train up to 1B parameters, with one short run at 8B, and make no claim to have found the best schedule [Hägele et al. 2024, Section 8 Conclusion]. In Wen et al.’s runs from 0.1B to 1.2B parameters, the validation losses of their schedule WSD-S and of the cosine schedule never differ by more than 6e-3 [Wen et al. 2024, Figure 10]. The annealing law was fitted on one model of $594$ M non-embedding parameters [Tissue et al. 2024, Section 3.4 Experiments, ‘Experimental Setups’], and its constants hold for one choice of training and validation data, of model size, and of the other training settings, such as the warm-up, the peak rate $\eta_{max}$, and the batch size [Tissue et al. 2024, Section 3.3 Final Formulation, ‘Scaling Law with LR Annealing’]. The authors acknowledge that it rests mainly on empirical observation and not on a rigorous proof [Scaling Law with Learning Rate Annealing, Section 6 Discussion] (Tissue et al. 2024). Wang et al. find that the best share of the decay changes with the peak learning rate according to a power law [Wang et al. 2025c, Across L ​ R m ​ a ​ x LRmax Transferability, ‘Observation 1: R opt Rtextopt Scaling Acro…], so the best length of the decay is not one number. The instabilities that appear during the phase of high rate are the subject of Lecture 3.1.

Wen et al. conjecture that the loss resembles a river valley [Wen et al. 2024, Abstract]: it falls slowly along the floor of the valley, while the walls are steep. A high rate moves fast along the valley, but the noise of the gradients makes the weights bounce between its walls [Wen et al. 2024, Section 1 Introduction]. A short decay then brings the weights down to the floor and keeps the distance travelled along it.

Nemotron 3 Ultra shows what a constant phase is worth in practice. After a divergence at about 16T tokens, starting the decay from the checkpoint at 15T tokens [NVIDIA et al. 2026b, Section 2.7 Model Stability, ‘Divergence 2: Undetermined’] mitigated it, and the run was shortened to 20T. The plan could be changed because a decay can begin at any checkpoint of the constant phase.

## 7. Matrix optimisers

**In short.** Adam adjusts each number of a weight matrix separately. The gradient of a matrix, however, usually has a few strong directions and many weak ones, and a step along it moves the weights mostly in the strong ones. Matrix optimisers equalise the directions. Muon does so cheaply: it replaces the step by a matrix whose directions all have about the same strength, computed with five rounds of matrix products. In one study of dense models of up to 1.5B parameters it needed about half the training operations of AdamW for the same loss, in another it saved about a tenth or less, and Kimi K2 was trained with it. At the batch size of Kimi K2, its extra operations are below 1% of those of a training step.

§5 and §6 set the size of each step over the run, and the optimiser decides its direction. Adam treats a weight matrix as a list of independent numbers, whereas a matrix optimiser uses its structure.

### One matrix as a whole

Any matrix can be written as a sum of simple parts, each with a direction on the input side, a direction on the output side, and a strength. This is its singular value decomposition, and the strengths are its *singular values*. The gradient of a weight matrix usually has a few large singular values and many small ones. A step along the gradient then changes the weights mostly in the few strong directions and hardly in the others.

**An example.** Take a gradient with two directions, of strength 10 and 0.1. A step along it moves the weights a hundred times further in the first direction than in the second. An *orthogonalised* step keeps both directions but sets both strengths to 1.Two directions of one gradient \| Strengths 10 and 0.1: 10 ÷ 0.1 = 100 \| After orthogonalisation: 1 and 1 Adam, which rescales each number of the matrix by its own history, cannot do this, because the directions are combinations of many numbers.

Matrix optimisers multiply the gradient by a further matrix on each side, which weakens the strong directions and strengthens the weak ones. This is called *preconditioning*. Two of them, Shampoo and its successor SOAP, keep large matrices of statistics for this purpose, which cost memory and operations (box below). Muon takes the idea to its limit and replaces the step by the orthogonalised one. According to Moonlight, this keeps the learning of a matrix from being confined to a few strong directions [Liu et al. 2025d, Section 2.1 Background, ‘The Muon Optimizer’]. Muon was introduced by Jordan et al. in a blog post, which we have not read.

A gradient moves a matrix mostly along a few strong directions. A matrix optimiser equalises them, which Adam, working number by number, cannot.

### Muon and its iteration

Muon keeps one running average of the gradients, its *momentum*, where Adam keeps two. In each step it orthogonalises the momentum and moves the weights by the result times the learning rate. An exact orthogonalisation, through the singular value decomposition, would be slow on an accelerator. Muon instead applies a short sequence of matrix products, a *Newton–Schulz iteration*. The momentum is first scaled so that all its singular values lie between 0 and 1. Each round then changes every singular value $\sigma$ by the same polynomial and leaves the directions unchanged:

$$
\sigma \leftarrow 3.4445\,\sigma - 4.7750\,\sigma^3 + 2.0315\,\sigma^5 .
$$

Small values grow quickly, by a factor of about 3.4 in each round, and values near 1 stay near 1. The coefficients [Liu et al. 2025d, Section 2.1 Background, ‘Newton-Schulz Iterations for Matrix Orthogonalization’] were chosen for this fast growth rather than for an exact result, and Moonlight uses five rounds. After five rounds, every strength between 0.05 and 1 ends between about 0.7 and 1.1, as Figure 4 shows for five of its seven examples. Much weaker directions stay behind: a strength of 0.001 reaches only 0.47.

**Figure 4.** Five rounds of Muon’s polynomial bring all but the weakest direction to a similar strength. Each pair of bars shows one direction (one singular value) before and after the iteration. *Try:* one round, which leaves the weak directions behind, and eight, which also raise the weakest. *Simplified:* seven chosen strengths stand for the many singular values of a real matrix.

Reports differ on whether a more exact result is worth more rounds. Moonlight found that ten rounds did not improve the model [Liu et al. 2025d, Section 2.2 Scaling Up Muon, ‘Other Hyper-parameters’]. Step 3.5 Flash, in contrast, found a modest, consistent reduction of the loss with an iteration that converges faster [Huang et al. 2026h, Section 4.1 Training Stability, ‘4.1.1 Numerical Sensitivity of Muon’], and Qwen found that eight rounds reduced both the size and the number of spikes of the gradient norm in a stress test [Qiu et al. 2026c, Section 3.1 Optimizer, ‘Orthogonalization’].

The precision of the iteration matters as well. Step 3.5 Flash, a large expert model, met sharp loss spikes that often did not return when the run restarted from a checkpoint shortly before [Huang et al. 2026h, Section 4.1 Training Stability, ‘4.1.1 Numerical Sensitivity of Muon’]. Simulations pointed to rare extreme values that arise from rounding errors in the iteration [Huang et al. 2026h, Section 4.1 Training Stability, ‘4.1.1 Numerical Sensitivity of Muon’], which was computed in a 16-bit format with few digits. The spikes did not recur [Huang et al. 2026h, Section 4.1 Training Stability, ‘4.1.1 Numerical Sensitivity of Muon’] once the iteration used a 16-bit format with more digits.

In Moonlight, Muon updates only the weight matrices inside the model, while the normalisation layers, the output layer, and the embeddings [Liu et al. 2025d, Section 2.2 Scaling Up Muon, ‘Matching update RMS of AdamW’] are trained with AdamW.

Muon orthogonalises its step with a few matrix products. The result is inexact by design. Test the number of rounds and the numerical precision of the iteration, since reports differ on the first, and rounding errors in the second caused loss spikes in one model.

### Gain and cost in operations

The gain was measured on small models. With the changes described in §8 and the hyperparameters of AdamW, Moonlight’s scaling runs with dense models of up to 1.5B parameters found that Muon needed about 52% of the training operations of AdamW for the same loss [Liu et al. 2025d, Section 3.2 Scaling Law of Muon]. The savings differ between studies. The authors of NorMuon, a later variant, measured that Muon saved only 10% of the steps at 1.1B parameters and 6% at 5.4B, compared with Adam [Li et al. 2025b, Table 1]. On an expert model with 2.2B active parameters, Moonlight’s Muon scored higher than AdamW on ten of eleven benchmarks, with 37.2 against 29.3 on HumanEval [Liu et al. 2025d, Table 4] after the same number of tokens.

The iteration adds operations of its own. Five rounds on an $m \times n$ matrix cost about $20mn^{2}+10n^{3}$ [Ahn et al. 2025, Section 3.5 Computational Complexity (Unsharded)] operations, however many tokens the batch has. The forward and backward pass cost six operations for each weight and each token that the matrix receives. The share of the iteration therefore depends on the batch.

With evenly loaded experts, an expert matrix of Kimi K2, of 7,168 × 2,048, receives about 1.4 million tokens in a step (§5). Five rounds would then add about 0.6% to the operations of this matrix.Five steps of the iteration for one expert matrix of Kimi K2 \| Iteration: 20 × 7,168 × 2,048² + 10 × 2,048³ = 6.9 × 10¹¹ operations \| Tokens in this matrix: 67 million × 8 ÷ 384 = 1.4 million \| Forward and backward: 6 × 1.4 million × 7,168 × 2,048 = 1.2 × 10¹⁴ operations \| Share: 0.6% \| In a batch of 1 million tokens: 0.56% × 67 = 37% In a batch of 1 million tokens, 67 times smaller, it would be about 37%.

Muon reached the same loss with about half the operations in one study of dense models of up to 1.5B parameters, and saved about a tenth of the steps or less in another. Its own operations are a small share only if each matrix receives many tokens in a step. Calculate this share for the planned batch and sparsity.

Shampoo and SOAP

Shampoo, in SOAP’s description, keeps a left factor L of size m x m and a right factor R of size n x n [Vyas et al. 2024, Section 2 Notation and Background] for each matrix and updates

$$
\begin{gathered}
\mathbf L \leftarrow \mathbf L + \mathbf G \mathbf G^\top, \\
\mathbf R \leftarrow \mathbf R + \mathbf G^\top \mathbf G, \\
\mathbf W \leftarrow \mathbf W - \eta_t\, \mathbf L^{-1/4}\, \mathbf G\, \mathbf R^{-1/4}.
\end{gathered}
$$

SOAP’s authors show that a modified Shampoo, with the power 1/2 in place of 1/4, corresponds exactly to Adafactor in the basis of its preconditioner’s eigenvectors [Vyas et al. 2024, Abstract], and SOAP runs AdamW in that rotated basis, with a single hyperparameter that AdamW does not have, the frequency of the preconditioning [Vyas et al. 2024, Section 1 Introduction]. Without running averages, Shampoo’s step has the form of Muon’s: with $\beta_{1},\beta_{2}=0$ it reduces to the orthogonalised gradient [Khona et al. 2026, Section 2 A Primer on Adam, Muon and SOAP], whereas Muon orthogonalises its momentum. The price is memory. For an $m \times n$ matrix SOAP stores $2m^2 + 2n^2 + 3mn$ values [Vyas et al. 2024, Section 7.2 Space usage of SOAP], against $3mn$ for AdamW [Vyas et al. 2024, Section 7.2 Space usage of SOAP], 3.5 times as much for an expert matrix of the running example.Memory of SOAP against AdamW for a matrix of 7,168 × 2,048 \| (2 × 7,168² + 2 × 2,048² + 3 × 7,168 × 2,048) ÷ (3 × 7,168 × 2,048) = 3.5

Shampoo and SOAP precondition with full statistics on both sides, at several times the memory of AdamW. Muon is a cheaper method with the same aim.

Changes to the recipe since 2025

The recipe of Moonlight, five rounds on whole matrices, has been changed in several large runs of 2026.

- *One head at a time.* The query, key, and value matrices of a layer hold all attention heads side by side, and orthogonalising the whole matrix treats them as one coupled unit [Team et al. 2026b, Section 2.5 Per-Head Muon], so that heads with large gradients dominate. Kimi K3, DeepSeek-V4.1-Flash (queries and keys), Qwen3.8-Flash-Next, and MiniMax-M4 split them by head first (Team et al. 2026b) (DeepSeek-AI et al. 2026b) (Qiu et al. 2026c) (MiniMax et al. 2026). Qwen reports that this lowers the loss and raises the results on benchmarks [Qiu et al. 2026c, Section 3.1 Optimizer, ‘Splitting Fused Parameters’].
- *More rounds, with fitted coefficients.* Qwen runs 8 rounds [Qiu et al. 2026c, Section 3.1 Optimizer, ‘Orthogonalization’] with coefficients fitted for each round. MiniMax-M4 uses 10 rounds of its own, because even with ten rounds of Polar Express, a published schedule with coefficients fitted for each round, [MiniMax et al. 2026, Section 2.3 Muon Optimizer, ‘Small singular values’] the updates of a few layers stayed too small. DeepSeek-V4 runs Moonlight’s polynomial for 8 steps and then 2 steps with the coefficients 2, −1.5, and 0.5 [DeepSeek-AI et al. 2026a, Section 2.4 Muon Optimizer, ‘Hybrid Newton-Schulz Iterations’]. Step 3.5 Flash keeps a fixed 6 steps [Huang et al. 2026h, Section 4.1 Training Stability, ‘4.1.1 Numerical Sensitivity of Muon’].
- *Precision.* Step 3.5 Flash changed the format of the iteration from bfloat16, with 8 significant bits, to float16, with 11.
- *What stays outside Muon.* Qwen keeps the router on AdamW because Muon amplifies the fluctuations early in training and makes the router unstable [Qiu et al. 2026c, Section 3.1 Optimizer, ‘Which Parameters Use Muon’], and Marin keeps it on plain Adam [Architecture Decisions for Marin 535B-A23B, Notable components]. DeepSeek-V4.1-Flash updates embeddings, output layer, and lookup tables with a rescaled momentum step that did better than Adam in experiments, although it stores nothing but the momentum [DeepSeek-AI et al. 2026b, Section 2.5 Optimization].

The recipe is still changing. When a report says that it uses Muon, look for four details: the split by heads, the number of rounds, the precision, and the parameters that stay outside.

#### Comparisons at larger scale (research level)

The authors of NorMuon observe that Muon improves the conditioning of a matrix as a whole [Li et al. 2025b, Section 1 Introduction] but leaves the updates of single neurons uneven, and their method normalises each row afterwards. On SlimPajama it reached Adam’s final loss with 21.74% fewer steps at 1.1B and 13.91% at 5.4B, against 10.43% and 6.08% for Muon [Li et al. 2025b, Table 1]. On an expert model of 15.3B parameters, 2.2B of them active, Moonlight compared the two optimisers at 1.2T tokens. Muon scored higher on ten of eleven benchmarks, with 37.2 against 29.3 on HumanEval [Liu et al. 2025d, Table 4], and lower on BBH, with 43.2 against 45.3 [Liu et al. 2025d, Table 4]. JetBrains, for a dense model of 7B parameters trained on 105B tokens, found that the Moonlight setup reduced the validation loss by 0.028, about 2.5%, against AdamW [Kojic et al. 2026 (Mellum2), Section 3.4 Training Setup, ‘3.4.1 Optimizer’]. The largest comparison we have, by Khona et al., trains dense models of 8B and expert models of up to 72B parameters on 1T or 3T tokens. AdamW was consistently behind SOAP and Muon at the scales tested [Khona et al. 2026, Abstract], and with batches of up to 100M tokens and next-token prediction, both keep the training stable and its quality intact [Khona et al. 2026, Abstract], while AdamW degrades. The authors list what they did not do: $\epsilon$ was not tuned systematically [Khona et al. 2026, Section 5.5 Comparing Muon and SOAP, ‘Limitations of our work’], AdamW was not retuned for large batches, and the results on benchmarks are mixed. For the 72B expert model, Muon at twice the baseline batch scored 63.48 on the coding average against 58.97 for AdamW at the baseline batch [Khona et al. 2026, Table 5], but lower on mathematics. That study runs Muon with 16 Newton-Schulz iterations [Khona et al. 2026, Table 4], not five.

## 8. Muon in large runs

**In short.** Three problems appeared when Muon moved from small experiments to large runs. The weights kept growing, which Moonlight corrected with weight decay. The size of Muon’s step depends on the shape of a matrix, which Moonlight corrected by rescaling every step to the size that AdamW’s would have, so that AdamW’s learning rate can be reused. In an experiment before Kimi K2 the largest attention scores grew beyond 1,000, and K2’s clip shrinks the query and key weights of such a head after each step. Beyond these, Muon needs whole matrices, while large runs split matrices over many accelerators, so its cost depends on the layout of the run.

§7 measured Muon on models of up to a few billion parameters, whereas Kimi K2 used it for a model of a trillion. Three problems appeared on the way.

### Size of the updates and of the weights

Moonlight reports that Muon’s gains became smaller with a larger model and more tokens [Liu et al. 2025d, Section 2.2 Scaling Up Muon, ‘Weight Decay’], and that the weights and the outputs of layers kept growing until they exceeded the range in which 16-bit numbers are precise. AdamW limits this growth with weight decay, which the original Muon lacked. On a model of 800M parameters trained on 100B tokens, Muon with weight decay was better than both the original Muon and AdamW [Liu et al. 2025d, Section 2.2 Scaling Up Muon, ‘Weight Decay’].

The second correction concerns shape. After orthogonalisation all strengths of the step are near 1, so the typical size of one entry depends only on the shape of the matrix: for a matrix of shape $m \times n$ it is about $\sqrt{1/\max(m,n)}$ [Liu et al. 2025d, Section 2.2 Scaling Up Muon, ‘Consistent update RMS’]. Large matrices thus receive small steps and small matrices large ones. Since a typical entry of AdamW’s step is about 0.2 to 0.4 [Liu et al. 2025d, Section 2.2 Scaling Up Muon, ‘Matching update RMS of AdamW’], Moonlight rescales every step of Muon to a typical entry of 0.2, both before the multiplication by the learning rate. Muon and AdamW can then share one learning rate and one weight decay, and the values tuned for AdamW carry over.

For an expert matrix of Kimi K2, of 7,168 × 2,048, a typical entry of the orthogonalised step is about 0.012, and the factor that brings it to 0.2 is about 17.Rescaling the update of one expert matrix \| Typical entry after orthogonalisation: √(1 ÷ 7,168) = 0.0118 \| Factor to reach 0.2: 0.2 × √7,168 = 16.9

Rescale Muon’s step to the size of AdamW’s, so that AdamW’s tuned values carry over, and control the norm of the weights by weight decay or by fixing it.

### Growing attention scores

Kimi K2 met a further instability when it enlarged the recipe: attention scores that grow very large, more often with Muon than with AdamW [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Training instability when sc…] in the authors’ experiments. An attention score compares a query with a key (see Lecture 3.2), and both are products of the token with a weight matrix of the head. If both matrices grow, the score grows with the product of the two. In an expert model of 53B parameters, 9B of them active [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘MuonClip: The New Optimizer’], trained with Muon without a remedy, the largest scores quickly exceeded 1,000, a level that usually results in instability, including loss spikes and occasional divergence [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘MuonClip: The New Optimizer’]. The usual remedy, normalising queries and keys before the score (see Lecture 3.1), does not suit the latent attention of K2 (box below). K2’s *clip* instead shrinks the query and key weights after a step to limit the scores [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Taming Muon with QK-Clip’]. After each step, the largest score of each head in the batch is compared with a threshold $\tau_{\mathrm{clip}}$. If it is larger, the query and key weights of that head are shrunk so that the same inputs would give a largest score equal to the threshold.

**An example.** With a threshold of 100, a head whose largest score is 150 is scaled by 100/150, about 0.67. Since a score is the product of a query and a key, each of the two weight matrices is multiplied by the square root, about 0.82.Clip of one head \| Largest score 150: 100 ÷ 150 = 0.67, and √0.67 = 0.82 for queries and keys \| Largest score 1,000: 100 ÷ 1,000 = 0.10, and √0.10 = 0.32 K2 used this threshold, and 12.7% of its heads exceeded it at least once in the first 70,000 steps [Kimi Team 2025 (Kimi K2), Appendix D QK-Clip Does Not Impair Model Quality, ‘Self-deactivation’]. No run at K2’s size without the clip is reported, so the evidence that it was necessary comes from the smaller run.

Clipping is one of three remedies in large runs with Muon. Where the attention design allows it, the queries and keys are normalised, as in DeepSeek-V4, which therefore uses no clip [DeepSeek-AI et al. 2026a, Section 2.4 Muon Optimizer, ‘Avoiding Exploding Attention Logits’]. Qwen3.8-Flash-Next trained without a clip [Qiu et al. 2026c, Section 1 Introduction, ‘Training Stability’]. Its report attributes this to *gates* through which each layer reads the residual stream, and which lower the largest activations in the whole network [Qiu et al. 2026c, Section 3.3 Stability Stress Test, ‘Verification at the Production Run’], not the attention scores in particular. Kimi K3 keeps the clip [Team et al. 2026b, Section 3.3 Training Recipe].

Record the largest attention score of each head during training, and bound it by normalisation or by a clip after each step. One team avoided the clip with gates on the residual stream.

### Whole matrices on many accelerators

AdamW updates each number of a matrix by itself, so each accelerator can hold and update its own part of the matrix together with the optimiser’s state for it. This division of the state is called ZeRO-1 (see Lecture 4.1), and it is efficient because AdamW treats each element separately [Liu et al. 2025d, Section 2.3 Distributed Muon, ‘Method’]. Muon needs the whole matrix, so Moonlight’s version first gathers the parts of each gradient, and spends usually 1% to 3% of the time of the forward and backward passes [Liu et al. 2025d, Section 2.3 Distributed Muon, ‘Analysis’] on the optimiser. The authors of Dion3, a cheaper variant, give a wider range for different setups, between 1% and 17% of the training time [Amsel et al. 2026, Section 9 Conclusion].

The authors of Dion3 name several conditions that made Muon affordable for Kimi K2. One is that most of its matrices are small, because it is an expert model with a single dense layer [Amsel et al. 2026, Section 2.3 Scalability of Muon, ‘2.3.1 Kimi’s Success’]. Another is that its experts were already spread over the accelerators, which distributes the work of Muon with little communication [Amsel et al. 2026, Section 2.3 Scalability of Muon, ‘2.3.1 Kimi’s Success’]. A few large matrices would have to be divided instead (our reasoning).

Judge an optimiser by the time of a step in the planned layout and not by its operations. Estimates of the share of Muon’s step range from 1% to 17% of the training time.

The clip in latent attention

Normalisation of queries and keys does not apply to multi-head latent attention, because the full keys are not formed during inference [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Training instability when sc…]. The clip acts on each head separately, because only a small number of heads develop very large scores [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Taming Muon with QK-Clip’], and it leaves the forward and backward computation of the current step unchanged [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Taming Muon with QK-Clip’]. A head at 1,000, the level of the run without a remedy, would be scaled by 0.1. For this, the matrices of its content parts, explained below, are multiplied by about 0.32 each. The first 70,000 steps of K2, in which the clip acted, are about 30% of its run at a batch of 67 million tokens.Part of the run in which the clip acted \| Steps: 15.5 trillion ÷ 67 million = 231,000 \| 70,000 ÷ 231,000 = 30% The run ended without a single loss spike [Kimi Team 2025 (Kimi K2), Section 1 Introduction].

For each head $j$, let $S^{(j)}_{\max}$ be its largest score in the batch. After the optimiser’s step,

$$
\begin{gathered}
\gamma^{(j)}_{\mathrm{clip}} = \min\!\big(1,\ \tau_{\mathrm{clip}} / S^{(j)}_{\max}\big), \\
\mathbf q^{C}_j, \mathbf k^{C}_j \leftarrow \sqrt{\gamma^{(j)}_{\mathrm{clip}}}\,(\cdot), \\
\mathbf q^{R}_j \leftarrow \gamma^{(j)}_{\mathrm{clip}}\,\mathbf q^{R}_j,
\end{gathered}
$$

applied to the weights that produce them. In latent attention a query and a key each have a content part ($\mathbf q^C, \mathbf k^C$) and a part that carries the position ($\mathbf q^R, \mathbf k^R$). The content parts of the head are each scaled by the square root, and the query’s position part by the full factor, while the shared rotary key $\mathbf k^R$ is left untouched to avoid effects across heads [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Taming Muon with QK-Clip’], since all heads share it.

The clip scales each head’s own weights, and never a part that other heads share.

Fixed norms instead of weight decay

A later method replaces weight decay. *Hyperball* keeps the Frobenius norm of each weight matrix, and that of its update, at a constant value [Wen et al. 2026b, Abstract], so that the learning rate alone decides how far a matrix turns in each step. On models of up to 1.2B parameters, Muon with Hyperball is 20–30% faster than baselines with weight decay, counted in tokens [Wen et al. 2026b, Abstract] by its authors’ account. Marin used it for a model of 535B parameters, without a run with weight decay at that size to compare (Architecture Decisions for Marin 535B-A23B). Reflection’s Beam 2.0 optimises every weight matrix with two dimensions at a fixed norm, the router included, and trains the embeddings and the output layer with Adam at fixed row norms [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation]. In a comparison at 5.6B parameters, spikes of the loss fell from 63 to 0 and spikes of the gradient norm from 25 to 1 [Reflection 2026, Beam 2.0 post, Pretraining the Beam 2.0 foundation]. The baseline was AdamC, Beam 1.0’s optimiser, so the comparison does not separate Muon’s step from the fixed norms.

Fixing the norms of the weights removes weight decay as a setting, but its gain at large size rests on comparisons by its users.

Muon and the image encoder

MiniMax-M4 uses Muon for the matrices of the language model and AdamW for its image encoder, since changing the encoder to Muon made the final model worse [MiniMax et al. 2026, Section 2.3 Muon Optimizer, ‘Parameter Selection’]. That encoder had been pre-trained with AdamW [MiniMax et al. 2026, Section 2.3 Muon Optimizer, ‘Parameter Selection’]. DeepSeek, which trained its encoder from the start, changed the encoder’s first layer to make it compatible with Muon [DeepSeek-AI et al. 2026b, Section 2.1 Overview, ‘DeepSeek-ViT’]. The two reports do not contradict each other. The difference may lie in the change of optimiser between two stages, and not in the encoder (our reading).

Changing the optimiser between the stages of a model’s training is a risk of its own. Test it, and keep the optimiser of a pretrained part unless a test favours a change.

#### Cheaper matrix updates (research level)

The time of the optimiser’s step also depends on the implementation. In one project the optimiser’s step fell from 41.7 s to 2.2 s [EUROPA 2026, 1T MoE on JUPITER, FlexShard: Muon without the communication] for a model of 1T parameters when the iteration moved from the CPU to the GPU.

Two lines of work reduce the cost of Muon. Dion replaces Newton-Schulz with amortized power iteration [Ahn et al. 2025, Section 3.1 Design Intuition Behind Dion] and computes a step of low rank $r$, so that communication depends on $mr$ and $nr$ [Ahn et al. 2025, Section 4.4 Compute/Communication Complexity] rather than on the full matrix. It was tested from 160M to 3B parameters, where Dion of rank $r=d/2$ or $d/4$ matched full-rank Muon at the largest size, 3B [Ahn et al. 2025, Section 6.1 Larger Models Tolerate Lower Ranks]. Dion3 keeps the full iteration but computes it through a small square matrix, leaving just two rectangular matrix multiplications [Amsel et al. 2026, Section 4 Gram Newton-Schulz], and orthogonalises only a share of the rows in each step. Together with symmetric kernels, this lowers the cost of Muon’s step from 26 times that of AdamW to 4 times [Amsel et al. 2026, Figure 1] for a model of 7B parameters on four GH200 chips. Selecting rows changes the step and not only its cost. At 3B to 14B parameters on 10B tokens, Dion3 had lower validation loss than NorMuon [Amsel et al. 2026, Table 2] at every size.

## 9. Summary

**In short.** Expert layers let a model hold many more parameters than a token uses, and the recipe decides how many tokens the model needs. The large models described here use many small routed experts with one or two shared experts, most of them balanced by a bias. Hyperparameters can be carried from small models by a rule or a fitted law. The learning rate of these models stays high for most of the run or falls throughout, and several of them use Muon with safeguards. Most of these choices rest on evidence from models much smaller than those that use them.

- **Two counts.** Memory follows the total parameters of an expert model, and the operations for a token follow the active ones. DeepSeek-V3 stores 671 billion and uses 37 billion for each token (§1).
- **Experts.** More experts lower the loss at equal operations, while memory and traffic grow. Smaller experts help up to a point, and one shared expert is a sound default (§2).
- **Balance.** A router left to itself becomes uneven. A bias that changes only the selection, updated from past loads, balances without a competing gradient (§3).
- **Objective.** An additional module that predicts the token after the next costs a few per cent of the operations, raised most but not all benchmarks in one large ablation, and is optional (§4).
- **Hyperparameters.** A learning rate tuned on a narrow model is too large for a wide one. Scale it by a rule such as µP, with the same active share and relative size of the experts in the small model, or fit a law (§5).
- **Schedule.** A constant rate with a late decay keeps the length of the run open and matched a cosine schedule in earlier small studies, but was worse than a decay over the whole run in two comparisons of 2026 (§6).
- **Optimiser.** Muon equalises the directions of each step. It needed about half the operations of AdamW in one study of dense models of up to 1.5B parameters, and saved less in another. At large size it needs a step size matched to AdamW’s, control of the weight norms, a bound on attention scores, and a layout that keeps whole matrices cheap (§7, §8).

| Sign during training                                                   | First suspect                                   | First check                                                           |
|:-----------------------------------------------------------------------|:------------------------------------------------|:----------------------------------------------------------------------|
| A few experts receive most tokens                                      | balancing too weak or too slow                  | the excess of the busiest expert over time, the step of the bias (§3) |
| Steps much slower than estimated, with balanced experts                | traffic of the experts, or the optimiser’s step | time of the exchange and of the optimiser in a profile (§2, §8)       |
| Loss spikes in a larger model with Muon                                | growing attention scores                        | the largest score of each head (§8)                                   |
| Spikes that disappear when the run is resumed from a nearby checkpoint | the precision of the iteration                  | the iteration in a format with more digits (§7)                       |
| A tuned learning rate diverges on the large model                      | the rate was copied without a rule              | the parameterisation and the active share of the small model (§5)     |

## 10. Open questions

**In short.** The methods of this lecture were adopted in large models on the strength of evidence from small ones. Whether they keep their advantage at full size, and how they interact, is open.

- **Size of an expert.** Two laws disagree on whether smaller experts keep helping. Part of the difference is one of definition (§2, Lecture 3.0 §5).
- **Hyperparameters for experts.** The texts read here do not test whether one rule covers the active share, the size of the experts, and the size of the model at 100B parameters and more (§5).
- **Schedules at full size.** Kimi K3 and Marin find a decay over the whole run better, and earlier small studies find the two schedules equal. How much loss the freedom of a constant phase costs at trillions of tokens is not known (§6).
- **Muon against AdamW at a trillion parameters.** The published comparisons stop at 72B parameters, with baselines tuned to different degrees (§7).
- **Remedies for attention scores.** Normalisation, gates on the residual stream, and clipping have each worked in a large run with Muon, but no report compares them on one model (§8).
- **Optimisers across stages.** On models of 30M to 600M parameters, Muon falls behind AdamW after fine-tuning once the pretraining data exceed a certain amount [Li et al. 2026m, Abstract]. Whether this holds for large models is not known.

## 11. Check yourself

**Explain**

1.  Why can a model with experts hold many times as many parameters as a dense model at the same operations for each token, and what grows with the number of experts instead?
2.  Why does the bias of DeepSeek-V3 balance the load without changing the gradient of the loss, and why must it use the loads of past steps?
3.  Why is a learning rate tuned on a narrow model too large for a wide one?

**Estimate**

4.  A model has 50 expert layers, each with 128 routed experts and 1 shared expert, of which 8 routed ones are active. An expert has three matrices of 6,144 × 2,048. How many expert parameters does it store, how many does a token use, and what is its sparsity?
5.  A small model of width 512 has its best learning rate at $2 \times 10^{-3}$ for its hidden matrices. Under µP, which rate do the hidden matrices of a model of width 8,192 receive? Which parameters keep $2 \times 10^{-3}$?
6.  With a threshold of 100, the largest attention score of a head is 250. By which factor are its query and key weight matrices each multiplied?

**Diagnose**

7.  The maximal violation of a run stays near 2 for thousands of steps, although a bias update is active. What does the value mean, and which settings do you examine?
8.  A run with Muon shows sharp loss spikes that often disappear when it is resumed from a nearby checkpoint. Which cause does §7 suggest, and how would you test it?

**Decide**

9.  A team plans a run whose length may be extended if the results are good. Which learning-rate schedule do you recommend, and what must the team keep during the run?
10. A team wants to compare Muon with AdamW before a large run of an expert model. Which properties must its small models share with the large one, and what must be tuned on each side?

Answers

1.  The operations for a token grow with the number of selected experts and not with the number stored, so experts can be added at almost constant cost for a token. Memory for weights and optimiser state, and the work of balancing and placing the experts, grow with their number (§1, §2).
2.  The bias is added only to the scores used for the selection, while the gate weights that multiply the outputs come from the original scores, so it is not part of the loss. Loads of the current step would let a token’s choice depend on later tokens of its sequence (§3).
3.  Under Adam each entry of a matrix moves by about the learning rate, and an output sums the effects of all inputs, which add up because the step is built from these inputs. A wider matrix therefore changes its outputs more for the same rate (§5).
4.  One expert has 3 × 6,144 × 2,048 = 37.7 million parameters. Stored: 50 × 129 × 37.7 million = 243 billion. Used by a token: 50 × 9 × 37.7 million = 17 billion. Sparsity: 128 ÷ 8 = 16 (§1, §2).
5.  $2 \times 10^{-3} \times 512 / 8{,}192 = 1.25 \times 10^{-4}$. The input embeddings and the biases keep $2 \times 10^{-3}$ (§5).
6.  The head is scaled by 100 ÷ 250 = 0.4, and each matrix by √0.4 ≈ 0.63 (§8).
7.  The busiest expert receives about three times its share. Either the step of the bias is too small for the speed at which the router changes, or it is so large that the biases overshoot. Examine the step of the bias and the course of the violation over time (§3).
8.  Rounding errors in Muon’s iteration can rarely produce extreme values, as Step 3.5 Flash found. Because they are rare, a run resumed from a checkpoint often passes the same steps without a spike. Repeat the run with the iteration in a format with more digits, and see whether the spikes recur (§7).
9.  A constant rate with a late decay. The team must keep the checkpoints of the constant phase, from which a decay can start, and should tune its peak rate for this schedule (§6).
10. The width rules of its parameterisation, the active share of the experts, and their size relative to the width (§5). Each optimiser needs its own learning rate and weight decay tuned at each size, or Muon’s step must be matched to AdamW’s size so that one set of values serves both (§7, §8).

## 12. Limits of the evidence

**In short.** Most measured results of this lecture come from one paper each, often by the team that proposed the method, and from models much smaller than the running example. The reports of large models give their configurations and some ablations, but no controlled comparison at their own size.

Three limits apply to the findings of this lecture.

- **Small models.** The comparisons of balancing methods stop at 3B parameters, those of schedules at about 1B with one run at 8B, the rules for hyperparameters at 2B for expert models, and the comparisons of optimisers at 72B. The running examples have 671B and 1.04T parameters.
- **Authors as judges.** The comparisons of optimisers are mostly by teams that developed or adopted one of them, with baselines tuned to different degrees: Moonlight tuned AdamW by a grid search and reused its settings for Muon, while Khona et al. state that AdamW was not retuned for large batches.
- **Reports without controls.** No report compares, at the size of the running example, the choices that it made: one function for the scores against another (box in §1), bias against auxiliary loss, multi-token prediction against none, or Muon against AdamW. DeepSeek-V3’s ablations stop at 228.7B parameters, and Kimi K2’s evidence for its sparsity and its clip comes from smaller runs.

Most methods of this lecture were tested on small models and adopted on large ones. Before relying on one, test it on a model that shares the property on which it depends.

Table of evidence

The main measured results of the lecture, with their setting and source.

| Result                                                                                    | Setting                                                                               | Source                                 |
|:------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------|:---------------------------------------|
| Disabling the shared expert of a trained model raised the loss from 1.808 to 2.414        | 2B parameters, same compute, not trained again                                        | DeepSeekMoE (Dai et al. 2024a)         |
| Sparsity 48 needs 1.15 to 1.69 times fewer operations than 32 to 8                        | law fitted to small runs with Muon, at a validation loss of 1.5                       | Kimi K2 (Kimi Team 2025 (Kimi K2))     |
| Latent experts: MMLU from 58.95 to 62.23 [Elango et al. 2026, Table 3]                    | 95B parameters, 300B tokens, by the method’s authors                                  | NVIDIA (Elango et al. 2026)            |
| Dropless experts reach equal loss 1.18 to 1.38 times faster                               | three sizes, The Pile, one selected expert                                            | MegaBlocks (Gale et al. 2022)          |
| Bias against auxiliary loss: perplexity 9.50 against 9.56, violation 0.04 against 0.72    | 1B parameters, similar at 3B                                                          | Wang et al. (Wang et al. 2024a)        |
| One additional module: HumanEval 53.7 against 44.5                                        | 228.7B parameters, 540B tokens                                                        | DeepSeek-V3 (DeepSeek-AI et al. 2024b) |
| Four-token prediction helps code at 13B and harms small models                            | six sizes from 0.3B to 13B                                                            | Gloeckle et al. (Gloeckle et al. 2024) |
| CompleteP saves 11.8% and 34.4% of operations against µP                                  | 1.5B parameters without embeddings                                                    | Dey et al. (Dey et al. 2025)           |
| A fitted rate ends 0.0078 below the previous recipe in loss                               | 156B parameters, 7B active, 419B tokens. The previous recipe also had a smaller batch | Qwen (Qiu et al. 2026c)                |
| Constant rate with decay matches the cosine schedule                                      | 210M parameters                                                                       | Hägele et al. (Hägele et al. 2024)     |
| The annealing law predicts four unseen schedules with a mean error of 0.2% at best        | one model of 594M parameters                                                          | Tissue et al. (Tissue et al. 2024)     |
| Muon needs about 52% of AdamW’s operations                                                | dense models up to 1.5B parameters                                                    | Moonlight (Liu et al. 2025d)           |
| Muon and SOAP stay stable at batches of 100M tokens, AdamW degrades                       | up to 72B parameters, AdamW not retuned                                               | Khona et al. (Khona et al. 2026)       |
| The clip acted on 12.7% of heads in the first 70,000 steps, no loss spike in 15.5T tokens | Kimi K2                                                                               | Kimi K2 (Kimi Team 2025 (Kimi K2))     |

## Further reading

- DeepSeek-AI, *DeepSeek-V3 Technical Report* (2024), §2 and §4.2: an expert model with its balancing, its additional module, and its schedule (DeepSeek-AI et al. 2024b).
- Kimi Team, *Kimi K2* (2025), §2: the sparsity law, Muon at a trillion parameters, and the clip (Kimi Team 2025 (Kimi K2)).
- Yang et al., *Tensor Programs V* (2022): µP and the transfer of hyperparameters across width (Yang et al. 2022).
- Hägele et al. (2024) and Tissue et al. (2024): a constant rate with a late decay, and the law that predicts its loss (Hägele et al. 2024) (Tissue et al. 2024).
- Liu et al., *Muon is Scalable for LLM Training* (2025): weight decay, the matched step size, and the distributed form of Muon (Liu et al. 2025d).

## References

- Ahn et al. 2025. Dion: Distributed Orthonormalized Updates. https://arxiv.org/abs/2504.05295
- Amsel et al. 2026. Dion3: Full-Stack Orthogonal Updates. https://arxiv.org/abs/2608.11612
- Architecture Decisions for Marin 535B-A23B. Architecture Decisions for Marin 535B-A23B. https://openathena.ai/blog/marin-535b-architecture/
- Bergsma et al. 2025. Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training. https://arxiv.org/abs/2505.13738
- Boix-Adsera and Rigollet 2025. The power of fine-grained experts: Granularity boosts expressivity in Mixture of Experts. https://arxiv.org/abs/2505.06839
- Bordelon et al. 2023. Depthwise Hyperparameter Transfer in Residual Networks: Dynamics and Scaling Limit. https://arxiv.org/abs/2309.16620
- Cheng et al. 2026b. Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models. https://arxiv.org/abs/2601.07372
- Dai et al. 2024a. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. https://arxiv.org/abs/2401.06066
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- Dey et al. 2025. Don't be lazy: CompleteP enables compute-efficient deep transformers. https://arxiv.org/abs/2505.01618
- Elango et al. 2026. LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts. https://arxiv.org/abs/2601.18089
- EUROPA 2026, 1T MoE on JUPITER. Training a 1T-Parameter MoE on EU public infrastructure with PyTorch and TorchTitan. https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/
- Frontier Pre-training at Microsoft AI. Frontier Pre-training at Microsoft AI. https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/
- Gale et al. 2022. MegaBlocks: Efficient Sparse Training with Mixture-of-Experts. https://arxiv.org/abs/2211.15841
- Gloeckle et al. 2024. Better &amp; Faster Large Language Models via Multi-token Prediction. https://arxiv.org/abs/2404.19737
- Han and Zhong 2025. A Theoretical Framework for Auxiliary-Loss-Free Load Balancing of Sparse Mixture-of-Experts in Large-Scale AI Models. https://arxiv.org/abs/2512.03915
- Hoffmann et al. 2022. Training Compute-Optimal Large Language Models. https://arxiv.org/abs/2203.15556
- Hu et al. 2024a. MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies. https://arxiv.org/abs/2404.06395
- Huang et al. 2026h. Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters. https://arxiv.org/abs/2602.10604
- Hägele et al. 2024. Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations. https://arxiv.org/abs/2405.18392
- Jiang et al. 2026a. Hyperparameter Transfer with Mixture-of-Expert Layers. https://arxiv.org/abs/2601.20205
- Khona et al. 2026. SOAP, Muon, and Beyond: Pushing LLM Pretraining Scales. https://arxiv.org/abs/2607.20548
- Kim et al. 2026g. Let's Scale Step by Step: Compute-Efficient Hyperparameter Transfer for Large-Scale Mixture-of-Experts. https://arxiv.org/abs/2608.20061
- Kimi Team 2025 (Kimi K2). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534
- Kojic et al. 2026 (Mellum2). Mellum2 Technical Report. https://arxiv.org/abs/2605.31268
- Krajewski et al. 2024. Scaling Laws for Fine-Grained Mixture of Experts. https://arxiv.org/abs/2402.07871
- Lepikhin et al. 2020. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. https://arxiv.org/abs/2006.16668
- Li et al. 2025b. NorMuon: Making Muon more efficient and scalable. https://arxiv.org/abs/2510.05491
- Li et al. 2026m. Pretraining Data Scale Reverses the Muon-AdamW Fine-Tuning Gap. https://arxiv.org/abs/2611.03633
- Liu et al. 2025d. Muon is Scalable for LLM Training. https://arxiv.org/abs/2502.16982
- Małaśnicki et al. 2025. $μ$-Parametrization for Mixture of Experts. https://arxiv.org/abs/2508.09752
- MiniMax et al. 2026. MiniMax-M4: Scaling Model Intelligence Under Compute Constraints. https://arxiv.org/abs/2612.11484
- Mlodozeniec et al. 2025. Completed Hyperparameter Transfer across Modules, Width, Depth, Batch and Duration. https://arxiv.org/abs/2512.22382
- NVIDIA et al. 2026b. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning. https://arxiv.org/abs/2606.15007
- Qiu et al. 2026c. On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability. https://arxiv.org/abs/2608.30320
- Qwen Team 2026, Qwen4-35B-A3B model card. Qwen/Qwen4-35B-A3B. https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/README.md
- Reflection 2026, Beam 2.0 post. Pretraining Beam 2.0. https://reflection.ai/blog/pretraining-beam2
- Scaling Law with Learning Rate Annealing. Scaling Law with Learning Rate Annealing. https://papers.nips.cc/paper_files/paper/2025/file/830b1abc6d2da85f23d41169fa44d185-Paper-Conference.pdf
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Tian et al. 2025. Towards Greater Leverage: Scaling Laws for Efficient Mixture-of-Experts Language Models. https://arxiv.org/abs/2507.17702
- Tian et al. 2026. Hyperparameter Scaling Laws Across MoE Sparsity. https://arxiv.org/abs/2609.08690
- Tissue et al. 2024. Scaling Law with Learning Rate Annealing. https://arxiv.org/abs/2408.11029
- Vyas et al. 2024. SOAP: Improving and Stabilizing Shampoo using Adam. https://arxiv.org/abs/2409.11321
- Wang et al. 2024a. Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts. https://arxiv.org/abs/2408.15664
- Wang et al. 2025c. Scaling and Transferability of Annealing Strategies in Large Language Model Training. https://arxiv.org/abs/2512.13705
- Wang et al. 2026 (ERNIE 5.0). ERNIE 5.0 Technical Report. https://arxiv.org/abs/2602.04705
- Wen et al. 2024. Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective. https://arxiv.org/abs/2410.05192
- Wen et al. 2026b. Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization. https://arxiv.org/abs/2606.16899
- Yang et al. 2022. Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer. https://arxiv.org/abs/2203.03466
- Zhang et al. 2026 (Youtu-VL 2.0). Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory. https://arxiv.org/abs/2611.40926
- Zhou et al. 2022. Mixture-of-Experts with Expert Choice Routing. https://arxiv.org/abs/2202.09368
- Zoph et al. 2022. ST-MoE: Designing Stable and Transferable Sparse Expert Models. https://arxiv.org/abs/2202.08906
