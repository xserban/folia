# Cheaper objectives without teachers

Source: https://xserban.github.io/folia/efficient-ssl/posts/e2-objectives/ · version v0.8 (2026-12-07) · preview: not approved · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, §5, ¶3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 70 minutes at the default depth. This is the second lecture of the series on faster and cheaper self-supervised pretraining of vision models; it builds on Lecture 1 for FLOP accounting and assumes supervised deep learning and the Vision Transformer, but no self-supervised learning.*

## Introduction

Self-supervised pretraining teaches a vision encoder without labels. The encoder sees two versions of the same image or clip and is asked either to give them similar output vectors, or to predict the output vector of a hidden part from the visible rest. Both tasks have a cheap way out: an encoder that returns the same vector for every input solves them perfectly. This failure is called *collapse*, and much of the machinery in today’s recipes exists only to prevent it. A second copy of the encoder, the *target* or *teacher*, runs over every full view without being trained; a small *predictor* network is trained and then thrown away; schedules for momentum and temperature have to be tuned; and the training loss, which a collapsed model drives to zero, stops being a guide to quality.

This lecture asks what a self-supervised objective spends compute on besides learning, and which objectives spend less. It derives collapse and the classical safeguards from first principles, then follows four answers in the recent literature. LeJEPA and its video version LeVJEPA replace all safeguards with one term, SIGReg, that asks the distribution of output vectors to look like a standard Gaussian. SALT keeps a teacher but freezes it after a short first stage, so the teacher cannot be dragged into collapse. CAPI and PhiJEPA keep a moving teacher but change what the student predicts. Captioning and autoregressive objectives (CapPa, LocCa, AIMv2, GenLIP) use paired text as the signal. The last part reads the evidence against these choices: an image-only method that keeps improving where language supervision saturates, and a study in which a vision encoder trained jointly with a language model from scratch matches separately pretrained ones.

**Teacher networks in the methods covered.** Among the image and video methods without text, only LeJEPA and LeVJEPA train without any teacher network (the paired-text objectives of §7 have none either). SALT replaces the moving teacher with a frozen one that still runs a forward pass at every step; CAPI and PhiJEPA keep a teacher updated as a moving average of the student. The lecture’s title describes the first two methods; the others are included because they cheapen the same machinery in other ways, and §9 compares what each one removes.

**Running example.** (A framing of ours: the papers’ own setups differ in data and model sizes, §4 and §5.) A ViT-B video encoder pretrained on Kinetics-710 and evaluated frozen is trained three ways: with V-JEPA 2’s moving-average teacher and predictor, which both LeVJEPA and SALT use as their baseline; with LeVJEPA’s single encoder and SIGReg; and with SALT’s frozen teacher. Every mechanism figure uses one synthetic object: a cloud of 400 two-dimensional output vectors drawn from a standard Gaussian, the same cloud squeezed onto a line, and the same cloud shrunk to a point. On this toy, collapse and SIGReg’s scores can be computed exactly.

**Plan.** The background section introduces views, embeddings, predictors, teachers and frozen evaluation. §1 derives collapse. §2 covers the classical safeguards and what each costs. §3 and §4 remove the teacher (LeJEPA, LeVJEPA), §5 freezes it (SALT), §6 changes the target (CAPI, PhiJEPA), §7 uses text, §8 reads the counter-evidence, and §9 collects the evidence. §10 to §12 give defaults, open questions and questions to check understanding; §13 lists the papers read.

**Related lectures.** Lecture 1 (compute and distillation) sets out FLOP accounting for transformers, the cost anatomy of DINOv2, DINOv3 and V-JEPA 2, and distillation; this lecture reuses its convention of $6PD$ FLOPs for a trained network with $P$ parameters on $D$ tokens and $2PD$ for a network that only runs forward. Lecture 3 (tokens) treats token dropping and masking as input compression in general; here LeVJEPA’s dropping appears only as part of its objective. Lecture 6 (stacking the savings) asks how the savings of the series combine.

## Background: self-supervised pretraining

**In short.** A self-supervised method trains an encoder without labels by setting it a task built from the data itself: two versions of the same picture should get similar output vectors, or the output for a hidden region should be predictable from the visible rest. To check what the encoder has learnt, it is frozen and a small classifier is trained on top of it for a labelled benchmark. Many methods use a second copy of the encoder, the teacher, whose weights follow the trained student slowly and which receives no gradient; it produces the targets the student must match.

This section collects the vocabulary used in the rest of the lecture. Readers who know BYOL, DINO and I-JEPA can skip to §1.

### Views, embeddings and the two task families

An *encoder* $f_\theta$ is a network with parameters $\theta$, here usually a Vision Transformer (ViT), that maps an input $x$ to an output vector $z = f_\theta(x) \in \mathbb{R}^K$, the *embedding*; $K$ is the embedding dimension, as in LeJEPA. A *view* is a modified copy of an input: a random crop with colour changes, a copy with most patch tokens hidden, or a different spatial crop of the same video clip. Self-supervised objectives come in two families.

- **Joint-embedding objectives** make the embeddings of two views of the same input agree. The simplest form is the *invariance loss* $\mathbb{E}\,\lVert f_\theta(x) - f_\theta(x')\rVert^2$ for two views $x, x'$.
- **Masked prediction** hides part of the input and predicts it from the rest. MAE predicts the hidden pixels: our MAE reconstructs the input by predicting the pixel values for each masked patch [He et al. 2021, §3 (paragraph heading 4), ¶1]. I-JEPA and V-JEPA predict the hidden part’s *embedding* instead, which is called prediction in latent space.

A *predictor* $g_\phi$ is a small network that takes the embeddings of the visible part and the positions of the hidden part and outputs predicted embeddings for the hidden part. It is used only during pretraining and discarded afterwards.

### Teacher, student, moving average and stop-gradient

In latent prediction the targets are embeddings, so some network must produce them. Most methods use a *target encoder* $f_{\bar\theta}$, also called the teacher, with the same architecture as the trained *online* encoder or student $f_\theta$. Its weights are an exponential moving average (EMA) of the student’s:

$$
\bar\theta \leftarrow m\,\bar\theta + (1 - m)\,\theta, \qquad 0 < m < 1.
$$

I-JEPA uses a momentum value of 0.996 and linearly increases this value to 1.0 [Assran et al. 2023, Appendix 1.1 (paragraph heading 2), ¶1] during pretraining (Assran et al. 2023). The teacher receives no gradient: a *stop-gradient* $\mathrm{sg}(\cdot)$ marks its output as a constant in the loss, so backpropagation updates only the student and the predictor. V-JEPA 2, the baseline of the running example, regresses the outputs of the predictor to the prediction targets using an L1 loss; the prediction targets are computed by an ema-encoder [Assran et al. 2025, Figure 2 (§1)].

### Frozen evaluation

The quality of a pretrained encoder is measured by freezing it and training a small head for a labelled task. A *linear probe* is a linear classifier on the frozen features. An *attentive probe* pools the encoder’s output tokens with attention from a learnable query and then applies a linear classifier; the depth of the pooling block varies between papers. LeVJEPA follows V-JEPA’s protocol, in which a lightweight cross-attention block with a learnable query pools the encoder’s output tokens, and a linear classifier is trained jointly with the probe while the encoder parameters remain fixed [Kuhn et al. 2026, §3.3 (paragraph heading 2), ¶1]. SALT follows V-JEPA 2 and pools with four Transformer blocks, three of self-attention and a last one of cross-attention with a learnable query token [Li et al. 2025, Appendix 4 (paragraph heading 1), ¶1], so its probe is deeper than LeVJEPA’s. The benchmarks recur throughout: ImageNet-1K (IN-1K) for object recognition in still images, Kinetics-400 (K400) for actions recognisable from appearance, Something-Something-v2 (SSv2) for actions that can only be told apart by motion (pushing something left or right), and ADE20K and PASCAL VOC for semantic segmentation.

### Compute

Costs are counted in FLOPs. Lecture 1 uses the same accounting (a backward pass costs about twice a forward pass): training a network with $P$ parameters on $D$ tokens costs about $6PD$ FLOPs (forward and backward pass), and a network that only runs forward, such as a frozen or EMA teacher, costs about $2PD$. Scaling-law papers and SALT write the same rule as $6ND$ with $N$ parameters; this lecture keeps $N$ for the number of samples in a batch (§3). A teacher that sees every token of a clip is therefore charged a third of a trained network of the same size per token, but it is charged for every token it sees.

## 1. Representation collapse

**In short.** If the only instruction is “give two versions of the same picture the same output”, the easiest answer is to give every picture the same output. The loss is then exactly zero, and the encoder has learnt nothing. A classifier trained with labels cannot do this, because one fixed answer is wrong for every class but one. A milder failure keeps some variety but squeezes all outputs into a few directions. In both cases the training loss falls as it does in successful training, which is why collapse is easy to miss. Figure 1 shows both on the toy cloud.

### The constant solution

Take the invariance loss of the background section, $\mathcal{L}_{\text{inv}} = \mathbb{E}\,\lVert f_\theta(x) - f_\theta(x')\rVert^2$. Any constant encoder, $f_\theta(x) = z_0$ for every $x$, gives $\mathcal{L}_{\text{inv}} = 0$, the smallest value the loss can take. BYOL’s authors state the same for prediction in latent space: a representation that is constant across views is always fully predictive of itself [Grill et al. 2020, §3, ¶1]. V-JEPA notes that its naive objective would admit a trivial solution, where the encoder outputs a constant representation, regardless of its input [Bardes et al. 2024, §3.1, ¶2], because predicting a constant target from anything is exact when the target is produced by the same trainable encoder.

Supervised learning does not have this problem. A constant output predicts the same class for every image, so the cross-entropy is large for every class but one. LeJEPA’s authors put it as follows: in supervised learning, the labels both ensure that semantically similar samples are close to each other in embedding space while preventing complete representation collapse [Balestriero and LeCun 2025, §2.3, ¶1].

Two forms of the failure are distinguished. *Complete collapse* maps all inputs to nearly identical embeddings [Balestriero and LeCun 2025, §1, ¶2]; *dimensional collapse* keeps the embeddings distinct but confines them to a low-dimensional subspace (Balestriero and LeCun 2025). Jing et al. describe the second as the case whereby the embedding vectors end up spanning a lower-dimensional subspace instead of the entire available embedding space [Jing et al. 2021, abstract]. In the toy of Figure 1, complete collapse shrinks the cloud to a point and dimensional collapse flattens it onto a line.

### Collapse of a linear encoder under gradient descent

The constant solution is a minimum, and gradient descent finds it. Take a linear encoder $z = Wx$ and two views $x$ and $x + \varepsilon$ that differ by independent noise $\varepsilon \sim \mathcal{N}(0, \sigma^2 I)$. Then $z - z' = -W\varepsilon$ and

$$
\mathcal{L}(W) = \mathbb{E}\,\lVert W\varepsilon\rVert^2 = \sigma^2 \lVert W\rVert_F^2, \qquad \nabla_W \mathcal{L} = 2\sigma^2 W,
$$

so a gradient step with learning rate $\eta$ gives $W_{t+1} = (1 - 2\eta\sigma^2)\,W_t$. With $\eta = 0.1$ and $\sigma^2 = 1$ every step multiplies $W$ by 0.8; after 10 steps the weights have 0.107 of their initial norm and after 20 steps 0.012. Nothing in the loss pushes back. The derivation is ours; it is the simplest instance of the argument that Tian et al. make for non-contrastive learning with linear networks, where they show that removing the stop-gradient leads to representational collapse [Tian et al. 2021, §2, ¶8] and that without a predictor the weights decay to zero in the same way (Tian et al. 2021).

### The training loss during collapse

When the encoder collapses, the invariance loss goes to zero. A falling loss is what one expects from successful training, so the loss curve alone cannot separate learning from collapse. Figure 1 shows the loss readout falling in both regimes. SALT’s authors name the practical consequence: the training loss is typically uninformative of representation quality [Li et al. 2025, §4 (paragraph heading 4), ¶1] for joint-embedding methods (Li et al. 2025).

**Figure 1.** The toy cloud of 400 two-dimensional embeddings trained with the invariance loss alone. Choose the regime: *point* (complete collapse; both axes shrink by the factor 0.8 per step derived above) or *line* (dimensional collapse; only the vertical axis shrinks). The readout gives the invariance loss (the formula above) at the current step. *Try:* step to $t = 20$ in either regime: the loss falls to 0.000 for the point and to 1.000 for the line, and in both cases it has only fallen; nothing in its curve marks the failure. Before stepping, predict which regime ends with the lower loss. Simplification: a linear encoder with identity initialisation; the line regime is an illustration of dimensional collapse, not derived from the same loss.

### The shared form of the objectives

Every objective in §1 to §4 can be written in one form:

$$
\mathcal{L} \;=\; \underbrace{\mathcal{L}_{\text{agree}}}_{\text{views agree or predict each other}} \;+\; \underbrace{\mathcal{R}}_{\text{anti-collapse term}} .
$$

For the invariance loss alone, $\mathcal{R} = 0$, and the constant solution wins. §2 fills the slot with the classical safeguards, which act mostly on how the target in $\mathcal{L}_{\text{agree}}$ is produced; §3 and §4 fill it with an explicit term on the distribution of embeddings.

## 2. The classical safeguards and their cost

**In short.** Before 2025 the standard recipes avoided collapse with a stack of devices, none of which states what a good set of embeddings should look like. Negative examples push different images apart. A predictor plus a stop-gradient makes the trivial solution unstable. A slowly moving teacher gives the student a target it cannot drag along in one step. Centering and sharpening keep the teacher’s outputs from settling on one answer. Each device works, but each costs something: the teacher runs over every full view without learning, the predictor is trained and thrown away, the schedules need tuning, and the loss no longer shows whether the model is improving. Figure 3 and Figure 2 show two of the devices at work.

Each safeguard changes how the target in the agreement term is produced. Written in the shared form of §1, with $x, x'$ two views, $f_\theta$ the student and $\mathrm{sg}$ the stop-gradient:

$$
\begin{aligned}
\text{(b) stop-gradient and predictor:}\quad & \mathcal{L} = \big\lVert g_\phi(f_\theta(x)) - \mathrm{sg}\big(f_\theta(x')\big)\big\rVert^2 + 0,\\
\text{(c) EMA target:}\quad & \mathcal{L} = \big\lVert g_\phi(f_\theta(x)) - \mathrm{sg}\big(f_{\bar\theta}(x')\big)\big\rVert^2 + 0,\\
\text{(d) centering and sharpening:}\quad & \mathcal{L} = -\textstyle\sum_k \mathrm{sg}\Big[p_k\big(\tfrac{f_{\bar\theta}(x') - c}{\tau_t}\big)\Big]\log p_k\big(\tfrac{f_\theta(x)}{\tau_s}\big) + 0,\\
\text{(e) variance regulariser:}\quad & \mathcal{L} = \lVert f_\theta(x) - f_\theta(x')\rVert^2 + \mathcal{R}_{\text{var}}(z),
\end{aligned}
$$

where $p_k$ is the $k$-th entry of a softmax, $c$ a running mean of teacher outputs and $\tau_t, \tau_s$ teacher and student temperatures. Only (e) puts anything into the anti-collapse slot; (b) to (d) change the target side and leave the slot empty.

### (a) Contrastive negatives

Contrastive methods (SimCLR, MoCo) add negative pairs: embeddings of different images are pushed apart, which rules out the constant solution directly. Their cost is a large batch or a memory bank of negatives. They are outside the scope of this lecture.

### (b) Stop-gradient and predictor

BYOL predicts the target network’s embedding of one view from the online network’s embedding of another view. The authors note that while this objective admits collapsed solutions, e.g., outputting the same vector for all images, we empirically show that BYOL does not converge to such solutions [Grill et al. 2020, §1, ¶3], and attribute this to the predictor: BYOL introduces an additional predictor on top of the online network, which prevents collapse [Grill et al. 2020, §2, ¶7]. SimSiam removed the moving average and kept only the stop-gradient. Its experiments show that collapsing solutions do exist for the loss and structure, but a stop-gradient operation plays an essential role in preventing collapsing [Chen and He 2020, abstract].

Why the pair works was analysed by Tian et al. for linear networks: the existence of the predictor and stop-gradient is absolutely essential. Removing either of them leads to representational collapse in BYOL and SimSiam [Tian et al. 2021, §1, ¶5]. The toy of §1 shows why the stop-gradient alone is not enough. Apply it to the target branch, $\mathcal{L} = \mathbb{E}\,\lVert W(x+\varepsilon) - \mathrm{sg}(Wx)\rVert^2$. The gradient now flows only through the first branch, and it is $2\,\mathbb{E}\big[W\varepsilon\,(x+\varepsilon)^\top\big] = 2\sigma^2 W$, exactly the gradient without the stop-gradient, so the shrinking step $W \leftarrow (1-2\eta\sigma^2)W$ is unchanged (our arithmetic). Tian et al. find the same in their linear model: with $W_a = W$ and no predictor … $W(t)\rightarrow 0$ [Tian et al. 2021, §2, ¶8], where $W_a$ is the target branch’s weight matrix (Tian et al. 2021). The predictor between the two branches changes the dynamics: with it, the online branch can match the target by adapting the predictor rather than by shrinking the encoder, and Tian et al. show that the constant solution is then no longer the only stable end point. We give the sketch, not the proof; the full analysis tracks the eigenvalues of the predictor and the encoder’s correlation matrix.

### (c) Exponential moving-average target

The EMA target encoder of the background section changes slowly. With momentum $m$, a change in the student reaches the teacher with time constant $1/(1-m)$ steps; for $m = 0.996$ that is 250 steps, and half of a sudden change arrives after $\ln 0.5 / \ln 0.996 \approx 173$ steps (our arithmetic). A student that drifts towards a constant must therefore chase a target that is still where the student was hundreds of steps before. Figure 2 shows the lag for three momenta. For I-JEPA, the use of an exponential moving average target-encoder has proven essential for training JEAs with Vision Transformers [Assran et al. 2023, §3 (paragraph heading 4), ¶1], where JEA stands for joint-embedding architecture.

**Figure 2.** A student weight that rises steadily (ink) and its EMA target for momentum $m$ (slate). Once the target has settled, it trails the student by about the time constant, 100 steps at $m = 0.99$, 250 at $m = 0.996$, 1,000 at $m = 0.999$. The readout gives the lag at step 1,500 and the half-life. *Try:* switch to $m = 0.999$: the time constant is 1,000 steps, so by step 1,500 the target has not yet settled and trails by 777 steps; at step 1,000 it has covered only about a third of the student’s change. Simplification: one scalar weight drifting at a constant rate; in training every weight of the encoder follows its own path.

### (d) Centering and sharpening

DINO turns embeddings into scores over a set of learned prototypes and trains the student’s softmax to match the teacher’s. Its authors found that our method can work with only a centering and sharpening of the teacher output to avoid collapse [Caron et al. 2021, §1, ¶6]. *Centering* subtracts a running mean $c$ of teacher scores over the batch; *sharpening* uses a low teacher temperature, since output sharpening is obtained by using a low value for the temperature [Caron et al. 2021, §3.1 (paragraph heading 3), ¶1]. The two act in opposite directions: centering prevents one dimension to dominate but encourages collapse to the uniform distribution, while the sharpening has the opposite effect [Caron et al. 2021, §3.1 (paragraph heading 3), ¶1].

A worked example with three prototypes shows both failure modes. Two images have teacher scores $(2.0,\ 0.5,\ 0)$ and $(2.0,\ 0,\ 0.5)$. At DINO’s starting teacher temperature of 0.04 (DINO uses a linear warm-up for $\tau_t$ from 0.04 to 0.07 [Caron et al. 2021, §3.2 (paragraph heading 2), ¶1]), the softmax without centering gives the targets $(1.00, 0.00, 0.00)$ for both images: every image is assigned to prototype 1, a collapse onto one prototype. The batch mean is $(2.0, 0.25, 0.25)$; after subtracting it, the targets become $(0.002, 0.998, 0.000)$ and $(0.002, 0.000, 0.998)$, so the two images now go to different prototypes. Centering at temperature 1 without sharpening gives $(0.326, 0.419, 0.254)$ for the first image, close to uniform, which is the other failure. DINOv2 keeps the scheme, with a centering with moving average (or a Sinkhorn-Knopp centering) [Oquab et al. 2023, §4, ¶2], a rebalancing that forces prototypes to be used equally often (Oquab et al. 2023).

**Figure 3.** Teacher targets for the two images of the worked example over three prototypes: raw scores through a softmax, centered scores through a softmax, and both at the chosen teacher temperature $\tau_t$. Without centering both images put almost all weight on prototype 1; with centering at low temperature each image picks a different prototype; with centering at high temperature both are close to uniform. *Try:* predict the targets at $\tau_t = 1$ with centering, then move the slider. Simplification: a batch of two images and three prototypes; DINO uses a running mean over many batches and thousands of prototypes.

### (e) Variance and whitening regularisers

VICReg fills the anti-collapse slot explicitly. Its authors name the main challenge: to prevent a collapse in which the encoders produce constant or non-informative vectors [Bardes et al. 2021, abstract], and answer it with two terms: a variance term, a hinge loss to maintain the standard deviation (over a batch) of each variable of the embedding above a given threshold [Bardes et al. 2021, §2, ¶1], and a covariance term that decorrelates dimensions; the first prevents norm collapse and a covariance term $c$ that prevents informational collapse [Bardes et al. 2021, §4, ¶1]. (VICReg’s $c$ is its covariance term, not DINO’s centre $c$ above.) VICReg constrains the first two moments of the embedding distribution, one dimension and one pair at a time. SIGReg (§3) constrains the whole distribution through its one-dimensional projections, and is the closest relative of this family.

### The cost of the safeguards

LeVJEPA’s authors summarise what a video method with (b) and (c) spends per step: a target-encoder forward pass over the full clip, a predictor over masked queries [Kuhn et al. 2026, §1, ¶2]. In the $2PD$ convention the teacher costs a third of a trained network of its size per token, but it sees all tokens while the student sees only the visible ones; in SALT’s FLOP accounting of V-JEPA 2, as we decompose its Table 10 in §5, the teacher’s forward passes are about half of the total. The predictor adds trained parameters that are discarded. Momentum and temperature need schedules. And the loss is no longer a model-selection signal: SALT’s authors write that EMA prevents representation collapse, it complicates scalable model selection and couples teacher and student architectures [Li et al. 2025, abstract]. LeJEPA’s authors call the design of the anti-collapse criterion much closer to a game of Whac-A-Mole [Balestriero and LeCun 2025, §2.2, ¶1]. Lecture 1 gives the GPU-hour totals of these recipes.

## 3. LeJEPA: SIGReg in place of the safeguards

**In short.** Instead of a stack of tricks that make collapse unstable, LeJEPA states what the cloud of embeddings should look like, a round bell-shaped cloud (an isotropic Gaussian), and penalises departures from it. Checking a high-dimensional cloud directly is hard, so LeJEPA checks its shadows: it projects the cloud onto many random lines and asks each one-dimensional shadow to look like a standard bell curve. A cloud collapsed to a point casts a shadow with no width, which fails the check in every direction; a cloud flattened onto a line fails in the directions across the line. With this one term, called SIGReg, the teacher, the stop-gradient and the predictor can all be removed. Figure 4 shows the shadows of the toy cloud.

### The target distribution of the embeddings

LeJEPA’s first step is a claim about the target distribution. For linear and some nonlinear probes, the authors show that an isotropic Gaussian, a Gaussian with the same variance in every direction and no correlations, is the best distribution for the embeddings in a worst-case sense: these results establish the isotropic Gaussian distribution as the optimal design to minimize the worst-case risk of a foundation model across downstream tasks [Balestriero and LeCun 2025, §3.2, ¶5]. The guarantee is about the worst case over tasks the probe might face; it does not say the isotropic Gaussian is best for any particular task.

### A test of the distribution through its one-dimensional projections

Write $P_\theta$ for the distribution of embeddings and $Q = \mathcal{N}(0, I)$ for the target. LeJEPA treats the requirement $P_\theta = Q$ as a statistical hypothesis, $H_0: P_\theta = Q$ against $H_1: P_\theta \neq Q$, and builds a training loss from a test statistic for it (consider the hypothesis testing framework [Balestriero and LeCun 2025, §4.1, ¶1]). Testing in $K$ dimensions directly is expensive. The way around it is *slicing*: for a unit vector $a$, the projection $a^\top z$ is a one-dimensional sample, and under $H_0$ it is standard normal for every $a$. The Cramér–Wold theorem says the converse: a distribution in $\mathbb{R}^K$ is determined by the distributions of all its one-dimensional projections. LeJEPA’s consistency result leverages the well-known union-intersection principle (Roy, 1953), and a slightly modified Cramér-Wold theorem [Balestriero and LeCun 2025, §4.1, ¶2].

For each direction, LeJEPA uses the Epps–Pulley statistic, which compares in weighted $\ell_2$-norm the ECF of the data against a target CF [Balestriero and LeCun 2025, §4.2.3, ¶1]. The CF is the characteristic function $\varphi(t) = \mathbb{E}[e^{itX}]$, which for a standard normal is $e^{-t^2/2}$; the ECF is its empirical version $\hat\varphi(t) = \frac1N\sum_j e^{itx_j}$ for $N$ projected samples $x_j = a^\top z_j$. The statistic is

$$
\mathrm{EP} = N \int_{-\infty}^{\infty} \big\lvert \hat\varphi(t) - e^{-t^2/2}\big\rvert^2\, w(t)\, dt ,
\qquad
\mathrm{SIGReg} = \frac{1}{M}\sum_{\ell=1}^{M} \mathrm{EP}\big(\{a_\ell^\top z_j\}_{j=1}^{N}\big),
$$

averaged over $M$ random directions $a_\ell$. The weight is a Gaussian window, $w(t) = e^{-\alpha t^2}$ [Balestriero and LeCun 2025, Appendix 2.13, ¶2]; the paper writes it as $e^{-t^2/\sigma^2}$ with $\sigma$ commonly set to 1 [Balestriero and LeCun 2025, §4.2.3, ¶1], which is $\alpha = 1$, the value used in all numbers below. In practice the integral is computed numerically, and the simple trapezoidal quadrature rule is sufficient even with as few knots as 17 [Balestriero and LeCun 2025, §5.1, ¶2]; with minibatches the estimate carries a bias vanishing at rate $\mathcal{O}(1/N)$ [Balestriero and LeCun 2025, §5.1, ¶2], which the authors found to be minimal and not a concern even for minibatches as small as 16 [Balestriero and LeCun 2025, §5.1, ¶4]. The directions are resampled after each gradient step [Balestriero and LeCun 2025, §4.3, ¶1], so over training the loss sees many more directions than $M$.

### Worked numbers on the toy

For a projection that is itself Gaussian with mean 0 and standard deviation $s$, and many samples, the integral has a closed form (our derivation from the definition, checked numerically):

$$
\frac{\mathrm{EP}}{N} \;=\; \frac{\sqrt{\pi}}{\sqrt{1+s^2}} \;-\; \frac{2\sqrt{2\pi/3}}{\sqrt{1+s^2/3}} \;+\; \sqrt{\pi/2}.
$$

It is zero at $s = 1$, as it must be. At $s = 0$, complete collapse, it is 0.131; this value is exact for any $N$ when all samples sit at the origin, because then $\hat\varphi(t) = 1$. At $s = 0.5$ it is 0.058, at $s = 0.707$ it is 0.021, and at $s = 2$ it is 0.151.

Now take the toy cloud flattened onto the horizontal axis with unit variance, and four directions at 0°, 45°, 90° and 135°. The projected standard deviations are $|\cos\vartheta|$: 1, 0.707, 0 and 0.707. The per-direction scores are 0, 0.021, 0.131 and 0.021, and their mean, the SIGReg value, is 0.043. A cloud with standard deviations 1 and 0.3 along the two axes, a partial dimensional collapse, scores 0.033 on the same four directions. The full Gaussian cloud scores 0 in every direction (0.001 to 0.005 for the 400 drawn samples: a bias of order $1/N$, about 0.001 here, plus sampling noise).

Two consequences are visible in these numbers. First, a single direction can miss the collapse: the 0° direction lies along the line and scores 0, the same as a healthy cloud. This is why SIGReg averages many directions and resamples them. LeJEPA’s own illustration makes the same point: the appropriate direction is able to capture the degenerate distribution of the data hereby creating a spike in the statistic value [Balestriero and LeCun 2025, Figure 5 (§4)]. Second, how strongly a collapse is penalised depends on where the collapsed values sit. A projection collapsed onto 0, the mean of the target, scores 0.131, less than a centred Gaussian projection with standard deviation 2 (0.151) or 3 (0.367); every centred Gaussian with $s$ above about 1.91 scores more. A projection collapsed onto a point $c$ has $\hat\varphi(t) = e^{itc}$, and the same integral gives

$$
\frac{\mathrm{EP}}{N} \;=\; \sqrt{\pi} \;-\; 2\sqrt{2\pi/3}\;e^{-c^2/6} \;+\; \sqrt{\pi/2},
$$

which is 0.131 at $c = 0$, 0.576 at $c = 1$ and 1.540 at $c = 2$, and rises towards $\sqrt{\pi} + \sqrt{\pi/2} \approx 3.03$ as $|c|$ grows. That limit is the largest value the statistic can take for any distribution, since $|\hat\varphi(t)| \le 1$ and the subtracted cross term, $2\sqrt{2\pi/3}\,\mathbb{E}[e^{-X^2/6}]$, is always positive; no centred Gaussian scores more than $\sqrt{\pi/2} \approx 1.25$, and a collapse at $|c| > 1.72$ already scores more than any of them (our arithmetic). The statistic penalises every departure from the standard normal, and a collapse comes close to the largest penalty only when the collapsed values lie far from 0. A collapse at or near the mean scores less than a wide enough centred Gaussian, as the values for collapse onto 0 above show. Figure 5 draws both curves.

**Figure 4.** The toy cloud (400 points) with $M$ projection directions drawn through it, and, for each direction, the histogram of the projected values against the standard normal density (grey curve) with the direction’s Epps–Pulley score per sample, computed exactly from the samples. Choose the regime (Gaussian, line, point). *Try:* in the line regime, predict which of the four directions scores highest before reading the scores: the vertical one, across the line, at 0.131, while the direction along the line scores about 0. Then set $M = 1$: the single direction at 0° misses the collapse. Simplification: two dimensions and a fixed set of evenly spaced directions; LeJEPA draws random directions in the full embedding space and resamples them every step.

**Figure 5.** The Epps–Pulley score per sample of a centred Gaussian projection as a function of its standard deviation (solid curve), from the closed form above with LeJEPA’s window, and the score of a projection collapsed onto a single point $c$ (dashed line). Markers: the four directions of the line-collapsed toy (standard deviations 0, 0.707 and 1). The curve is zero only at standard deviation 1, and a projection with standard deviation 2 (0.151) scores above one collapsed onto 0 (0.131). *Try:* move the marker to find the standard deviation above 1 that scores the same as a collapse onto 0; then move the collapse point to $c = 1$: the collapse now scores 0.576, more than any centred Gaussian on the plot. Simplification: the population value for many samples; the finite-sample bias of order $1/N$ is not drawn.

### The LeJEPA loss

LeJEPA combines SIGReg with a prediction term in the shared form of §1, as a convex combination with one weight $\lambda$:

$$
\mathcal{L}_{\text{LeJEPA}} = (1-\lambda)\,\underbrace{\frac{1}{V}\sum_{v=1}^{V}\big\lVert \mu - z_v \big\rVert^2}_{\mathcal{L}_{\text{pred}}} \;+\; \lambda\,\underbrace{\frac{1}{V}\sum_{v=1}^{V}\mathrm{SIGReg}\big(\{z_{n,v}\}_{n=1}^{B}\big)}_{\mathcal{R}},
$$

where $V$ views of each image are embedded, $\mu$ is the mean of the embeddings of the $V_g$ global views, and the prediction term is averaged over the batch of $B$ images; each SIGReg term projects the $N = B$ embeddings of one view. The prediction loss is given by having all views predict the global views [Balestriero and LeCun 2025, §5.1, ¶5], and the final total loss simply combines the above prediction loss along with SIGReg on each views [Balestriero and LeCun 2025, §5.1, ¶6]. The absence of prototypes, stop-gradients, and teacher-student networks makes the loss appealing as it only contains one hyperparameter, $\lambda$ [Balestriero and LeCun 2025, §5.1, ¶7]. The authors recommend to use $\lambda=0.05$, $V_{\rm g}=2$, $V_{\rm l}=8$, and batch size $\geq 128$ as starting points [Balestriero and LeCun 2025, §6.1, ¶2].

### The safeguards removed

With the explicit term in place, the safeguards of §2 can be taken out. Without SIGReg, removing these components produces collapsed encoders, i.e., with performances at chance-level [Balestriero and LeCun 2025, §6.1, ¶5]; with it, we can remove both the predictor and teacher-student architecture without suffering from collapse [Balestriero and LeCun 2025, §6.1, ¶5]. A moving-average copy is optional: while a teacher-student configuration does provide a small performance boost for ViT models [Balestriero and LeCun 2025, §6.1, ¶5], it is not needed against collapse; the authors recommend optionally applying SWA with ViTs for a possible performance gain [Balestriero and LeCun 2025, §6.1, ¶5], where SWA (stochastic weight averaging) keeps a running average of the encoder’s weights; LeJEPA applies it to the encoder that produces the global-view mean $\mu$. Register tokens, extra learnable tokens that DINOv2 and others add to stabilise ViT training, are also unnecessary: LeJEPA does not require register tokens and achieves stable performance with or without them [Balestriero and LeCun 2025, §6.1, ¶5].

### Results

On ImageNet-1K, using imagenet-1k for pretraining and linear evaluation with frozen backbone, LeJEPA reaches 79% with a ViT-H/14 [Balestriero and LeCun 2025, ¶1 of the extracted text] according to the abstract (Balestriero and LeCun 2025). The body reports other models: we reach an online linear probe accuracy on inet1k of 77.1% and 78.5% respectively [Balestriero and LeCun 2025, §6.4, ¶1] for a ViT-L and a ConvNeXtV2-H; we found no ViT-H/14 row in the text. Training is stable at scale, with an example on a ViT-gigantic (1.8B parameters) [Balestriero and LeCun 2025, §6.4, ¶1].

The training loss tracks quality again. The combined loss has a Spearman correlation of about 85% with downstream accuracy [Balestriero and LeCun 2025, §6.2, ¶2], and dividing the loss by $\lambda^{\alpha}$ (an exponent unrelated to the window’s $\alpha$) improves this: by setting $\alpha\approx 0.4$, LeJEPA’s training loss is able to achieve nearly 99% correlation with downstream performance [Balestriero and LeCun 2025, §6.2, ¶3]. Spearman correlation compares rankings, so this says that a lower loss reliably ranks training runs in the order of their accuracy. The runs are not checkpoints of one training: the entire set of points is obtained across numerous hyper-parameters such as learning rate, weight decay, number of epochs, $\lambda$ [Balestriero and LeCun 2025, Figure 11 (§6)], and this strong relationship holds across datasets and architectures [Balestriero and LeCun 2025, §6.2, ¶2].

#### Optimality, λ and the few-shot comparison (research level)

*The optimality claim.* The isotropic Gaussian is optimal for the worst-case risk of the probe families analysed (linear probes with and without ridge regularisation, $k$-nearest neighbours and kernel probes in the paper’s appendix). A task whose relevant variables are concentrated in a few directions could prefer an anisotropic embedding; the theory does not exclude this, and §11 lists it as an open question.

*The weight $\lambda$.* LeJEPA writes the loss as a convex combination. LeVJEPA (§4) writes $\mathcal{L}_{\text{inv}} + \lambda\,\mathcal{L}_{\text{SIGReg}}$ and sets $\lambda = 0.02$ “following Balestriero and LeCun”. Dividing the convex form by $1-\lambda$ turns LeJEPA’s 0.05 into $0.05/0.95 \approx 0.053$ in the additive form (our arithmetic), but the two values still do not weight the same quantity. LeJEPA’s statistic carries the factor $N$ in front of the integral and, with $\sigma = 1$, the window $e^{-t^2}$; LeVJEPA’s written SIGReg is an integral with the window $e^{-t^2/2}$ and no factor $N$ in front [Kuhn et al. 2026, §3.1.2, ¶1]. As written, the two penalties differ by the batch size and by the window (for a projection collapsed onto 0 the integral is 0.409 with LeVJEPA’s window against 0.131 with LeJEPA’s, ours), so the two $\lambda$ values cannot be compared by the convex-to-additive conversion alone; the overall scale also interacts with the learning rate. Object-centric LeJEPA uses weight $\lambda_{\mathrm{LeJEPA}}=0.05$ as in LeJEPA [Geusen and Konukoglu 2026, §3.2, ¶1] in the additive form (Geusen and Konukoglu 2026). LeJEPA’s own sweep (its Fig. 8) shows the best $\lambda$ changing with the number of views.

*Few-shot transfer.* LeJEPA’s Table 2 compares frozen few-shot transfer with I-JEPA ViT-H, requiring only 100 pretraining epochs compared to I-JEPA’s 300 epochs [Balestriero and LeCun 2025, Table 2 (§6)]. The table compares LeJEPA ViT-L (304M parameters, smaller than I-JEPA’s ViT-H at 632M) and LeJEPA ConvNeXtV2-H (660M, about the same size), and counts epochs, not FLOPs. The table caption claims the advantage on DTD (a texture dataset), Flowers-102 and Food-101; on other datasets in the same table I-JEPA is ahead, so the comparison supports “comparable at a third of the epochs” rather than a uniform win.

## 4. LeVJEPA: SIGReg for video, with token dropping

**In short.** LeVJEPA applies the LeJEPA recipe to video. One encoder looks at a full-size view of a clip and a few small crops of it, and is trained so that the crops’ outputs predict the full view’s output, with SIGReg preventing collapse. Because there is no teacher and no predictor, the only cost is the encoder’s own forward and backward pass, and that cost depends on how many patches it sees. LeVJEPA throws away 95% of the patches of every view at random. This makes each step about 20 times cheaper in the feed-forward layers and improves image recognition. Motion recognition suffers at short schedules and recovers with longer training. At equal numbers of epochs, LeVJEPA reaches ImageNet-1K accuracy comparable to V-JEPA 2’s with 5.6 to 20.8 times less compute; on motion recognition the paper’s text compares it with V-JEPA 2 only at equal compute (ViT-B), where it trails by 2.1 points. Figure 6 shows the trade.

### Architecture and loss

LeVJEPA transfers the LeJEPA recipe, namely the invariance loss paired with SIGReg as the sole mechanism for preventing representation collapse [Kuhn et al. 2026, §3, ¶1] to video (Kuhn et al. 2026). In the shared form of §1:

$$
\mathcal{L} = \mathcal{L}_{\text{inv}} + \lambda\,\mathcal{L}_{\text{SIGReg}}, \qquad \lambda = 0.02 .
$$

The weight is fixed to $\lambda=0.02$ in all trainings and is not tuned [Kuhn et al. 2026, §3, ¶3], “following Balestriero and LeCun”; LeJEPA recommends 0.05 in its convex form, and §3’s research note explains why the two values cannot be compared directly: the papers write the SIGReg term with different scales. The architecture has no predictor network … and no target encoder … a Polyak average of the encoder weights is retained solely as the evaluation checkpoint [Kuhn et al. 2026, §3.2, ¶2]. A Polyak average is a running average of the weights; here it is an average of the encoder weights with decay $0.9999$, updated every 32 optimizer steps, which receives no forward passes during training and does not appear in the objective [Kuhn et al. 2026, Appendix 2, ¶1], so it plays no part in training.

**Views.** From a 16-frame clip LeVJEPA builds one global view at $224^2$ pixels and $V$ local views at $96^2$ (here $V$ counts only the local views; in LeJEPA’s loss of §3 it counts all views), and all views share the identical temporal window and differ only spatially and photometrically [Kuhn et al. 2026, §3, ¶2]. A learnable \[cls\] token is the clip-level readout; it receives the training objective exclusively, and is never dropped; patch tokens receive no direct supervision [Kuhn et al. 2026, §3.2, ¶1]. A small projector maps the \[cls\] output to the space where the loss is applied, because the encoder’s final layer normalization constrains the \[cls\] representation to a sphere and thereby prevents the SIGReg objective from being optimized effectively [Kuhn et al. 2026, §3, ¶2]. The paper gives no further reason and points to its reference \[19\], which we did not read.

**Attention.** Because nothing needs to be asymmetric between branches, the encoder can use *block-causal* attention: patch tokens attend bidirectionally within their frame and causally to preceding frames [Kuhn et al. 2026, §3.2, ¶2]. In the ablation (frozen ImageNet-1K attentive probe, ViT-B/16, 20% of K710) the block-causal encoder matches its bidirectional counterpart (51.2% against 50.7%) [Kuhn et al. 2026, §4.4, ¶1].

### Token dropping as part of the objective

Each frame is cut into $16\times16$ patches with a temporal extent of one frame, so a token is a patch of one frame. The paper gives the counts: 3,136 tokens for a $224^{2}$ global view, 576 for a $96^{2}$ local view [Kuhn et al. 2026, §3.2, ¶1], that is $16 \times 14 \times 14$ and $16 \times 6 \times 6$. During pretraining a fraction $\rho=0.95$ of the patch tokens of each view is discarded uniformly at random after patch embedding [Kuhn et al. 2026, §3.2, ¶1]. Worked numbers (ours): the global view keeps $0.05 \times 3{,}136 \approx 157$ tokens and each local view $0.05 \times 576 \approx 29$, the paper’s approximately 29 processed tokens [Kuhn et al. 2026, §4.2, ¶1]. The feed-forward layers cost in proportion to the number of tokens, so they become $(1-\rho)^{-1} = 20$ times cheaper; the attention scores cost in proportion to the square of the number of tokens, so they become about $(1-\rho)^{-2} = 400$ times cheaper. The paper states the first factor: dropping reduces the cost of each forward pass by up to a factor of $(1-\rho)^{-1}$ in the feed-forward layers [Kuhn et al. 2026, §4.1, ¶1].

Dropping also changes what the encoder learns. In the ablations (ViT-B/16 on the 20% subsample of Kinetics-710 (K710), the union of the Kinetics-400, -600 and -700 training sets, frozen attentive probe on IN-1K), ImageNet accuracy increases monotonically with the dropping ratio, from 33.9% when all tokens are processed to 47.6% at $\rho=0.95$ [Kuhn et al. 2026, §4.1, ¶1], and between $\rho = 0.9$ and 0.95 the difference is within noise (47.4% vs. 47.6% [Kuhn et al. 2026, §4.1, ¶1]) (Kuhn et al. 2026). The authors read dropping as an augmentation that requires the clip-level embedding to be inferable from sparse, randomly located observations of the clip [Kuhn et al. 2026, §4.1, ¶1].

The pattern of dropping matters. Tube dropping reduces accuracy substantially, from 50.7% to 39.6% on ImageNet, and the same ordering holds on Something-Something-v2 (28.8% against 26.4%, under the $\tau=2$ configuration of Section 4.3) [Kuhn et al. 2026, §4.1, ¶3]; tube dropping keeps the same spatial positions in every frame, as masked video models do (Kuhn et al. 2026). Here $\tau$ is the number of frames a patch spans, so $\tau = 2$ means patches of two frames. The two pairs come from different configurations: the ImageNet pair starts from 50.7%, the per-frame ($\tau = 1$) value of the paper’s Tables 1 and 2, and the SSv2 pair is at $\tau = 2$ (our reading). More local views help: accuracy improves consistently from 47.6% at $V=4$ to 50.2% at $V=10$ [Kuhn et al. 2026, §4.2, ¶1]. Per-frame patching beats patches spanning two frames at a matched token budget, 50.7 and 30.4 against 47.4 and 28.8 [Kuhn et al. 2026, Table 1 (§4)] on IN-1K and SSv2.

The ablations report two numbers for what looks like one configuration. The dropping and view sweeps give 47.6% on IN-1K for $\rho = 0.95$ with $V = 4$, while the paper’s Table 2 gives 50.7% for $\tau=1$, $\rho=0.95$, $V=4$, and uniform random dropping [Kuhn et al. 2026, Table 2 (§4)] with bidirectional attention, the value that Table 1 also lists for $\tau = 1$, $\rho = 0.95$, evaluated on sequences of 8 temporal slots [Kuhn et al. 2026, Table 1 (§4)]. The paper does not say what differs between the sweeps and the tables (the evaluation protocol of the sweeps is not described separately); we quote each number with its own experiment.

**Motion recognition at high dropping ratios.** The benefit is not uniform: on Something-Something-v2, which primarily probes motion understanding, accuracy declines for dropping ratios beyond 0.3 [Kuhn et al. 2026, §4.1, ¶2]. Longer schedules repair this: with longer training, higher dropping ratios recover the accuracy of lower ones on Something-Something-v2 while retaining their lower per-iteration cost [Kuhn et al. 2026, §4.1, ¶2]. The authors leave dropping schemes that preserve motion information at high sparsity [Kuhn et al. 2026, §4.1, ¶2] to future work.

**Figure 6.** Left: IN-1K accuracy of the ablation model against the dropping ratio $\rho$ in the paper’s dropping sweep, the three values stated in the text (33.9% at 0, 47.4% at 0.9, 47.6% at 0.95); the SSv2 trend (decline above 0.3 at short schedules) is stated in words because its values are given only in a plot. Right: tokens kept per view and the relative cost of the feed-forward layers and of the attention scores against $\rho$, computed from 3,136 and 576 tokens. *Try:* move $\rho$ from 0.9 to 0.95: the kept global tokens halve from 314 to 157 and the attention cost falls from 1/100 to 1/400 of the full view, while IN-1K accuracy is unchanged within noise. Simplification: cost of one view’s encoder pass only; the \[cls\] token, the projector and SIGReg are not counted.

### Results against V-JEPA 2

**Matched epochs.** All baselines are retrained on the identical 20% subsample of K710 [Kuhn et al. 2026, §5.1, ¶1] for 240 epochs (Kuhn et al. 2026). The accuracy compared is ImageNet accuracy: the paper’s Fig. 2 reports ImageNet accuracy against total pretraining compute for three encoder sizes [Kuhn et al. 2026, §5.1, ¶2]. Under this protocol LeVJEPA attains accuracy comparable to V-JEPA 2 … with the efficiency advantage ranging from $5.6\times$ at ViT-L to $20.8\times$ at ViT-S [Kuhn et al. 2026, §5.1, ¶2]. For the running example, at ViT-B, the two methods are separated by less than one accuracy point while LeVJEPA requires 4.8 rather than 36.4 ExaFLOPs [Kuhn et al. 2026, §5.1, ¶2], a factor of 7.6 (our arithmetic); at ViT-L, LeVJEPA surpasses V-JEPA 2 by 1.9 points at $5.6\times$ lower cost [Kuhn et al. 2026, §5.1, ¶2]. The saving follows from the mechanism: no full-length token sequence is processed at any point during pretraining, and no target-encoder or predictor forward passes are performed [Kuhn et al. 2026, §5.1, ¶3].

**Matched FLOPs (ViT-B only).** With the total budget fixed, LeVJEPA’s cheap steps buy a correspondingly longer schedule of 1,085 epochs with $V=10$ local views [Kuhn et al. 2026, §5.1 (paragraph heading 1), ¶1]. The paper’s Table 3 gives, for IN-1K, SSv2 and K400, 53.4, 43.6 and 37.4 for VideoMAEv2, 51.6, 42.5 and 40.7 for V-JEPA 2, and 61.0, 40.4 and 44.6 for LeVJEPA [Kuhn et al. 2026, Table 3 (§5)]:

| ViT-B, equal total FLOPs | IN-1K (attentive) | SSv2 (attentive) | K400 (linear) |
|--------------------------|-------------------|------------------|---------------|
| VideoMAEv2               | 53.4              | 43.6             | 37.4          |
| V-JEPA 2                 | 51.6              | 42.5             | 40.7          |
| LeVJEPA                  | 61.0              | 40.4             | 44.6          |

LeVJEPA attains the highest ImageNet accuracy by a margin of 7.6 points and the highest K400 linear-probing accuracy, while being close in the motion based evaluation, reaching within 3.2 points of the strongest baseline [Kuhn et al. 2026, §5.1 (paragraph heading 1), ¶1] on SSv2. Against V-JEPA 2 alone it trails by 2.1 points on SSv2 (40.4 against 42.5).

**Comparison with an image method.** DINOv2 trained on frames of the same videos at the same FLOPs as the 240-epoch LeVJEPA ViT-B gives 53.8 and 16.9 against 50.7 and 30.4 [Kuhn et al. 2026, Table 4 (§5)] on IN-1K and SSv2: the image-pretrained encoder retains an advantage of 3.1 points on ImageNet, while the video-pretrained encoder attains nearly twice its accuracy on Something-Something-v2 [Kuhn et al. 2026, §5.2, ¶1].

**Data scaling.** A ViT-L trained for 100 epochs on Kinetics-710, SSv2, Walking Tours and the PE Video Dataset reaches 69.5% top-1 accuracy on ImageNet-1K and 55.0% on Something-Something-v2 [Kuhn et al. 2026, §5.4, ¶1].

**Figure 7.** Left: how many times more total pretraining compute V-JEPA 2 used than LeVJEPA at matched epochs, per model size, on a logarithmic axis: 20.8 (ViT-S), 7.6 (ViT-B, from 36.4 and 4.8 ExaFLOPs) and 5.6 (ViT-L). Right: the FLOP-matched ViT-B comparison of the table above, by benchmark; the bars start at 30%, not 0, so their heights exaggerate the ratios, and the probe is attentive for IN-1K and SSv2 but linear for K400. *Try:* switch the right panel to SSv2: the method that wins on appearance (IN-1K, K400) is third on motion. Simplification: the paper’s Fig. 2 plots accuracy against compute for each size; only the ratios and the ViT-B compute values are given in its text, so the left panel shows ratios, not the plotted points.

#### A follow-up limitation from a secondary source (research level)

A summary of LeJEPA published by Turing Post reports that a July 2026 study found SIGReg on the latent marginal distribution can compress distinctions between task-dependent latent clusters [LeJEPA: Provable Self-Supervised Learning Without Heuristics, ¶90 of the extracted text] in multi-task world-model training, and that the authors proposed temporally centered SIGReg instead, raising average success across four LIBERO suites from 53.2% to 73.6% [LeJEPA: Provable Self-Supervised Learning Without Heuristics, ¶90 of the extracted text] (LIBERO is a suite of simulated robot-manipulation tasks) (LeJEPA: Provable Self-Supervised Learning Without Heuristics). The study itself is not named and was not available to us; the result is not part of LeVJEPA and is reported here only as a secondary claim.

*Comparability.* The 5.6× to 20.8× range is measured at matched epochs on one 20% subsample of Kinetics-710 with frozen attentive probes on IN-1K, so the comparable accuracy is ImageNet accuracy; the FLOP-matched comparison exists only at ViT-B, where LeVJEPA leads on appearance and trails on motion. The project page reports 67.5% on ImageNet-1K [LeVJEPA: Efficient & Scalable Video Pretraining without the, ¶32 of the extracted text] for the data-scaled ViT-L (LeVJEPA: Efficient & Scalable Video Pretraining without the), two points below the 69.5% of the paper; we use the paper’s number.

## 5. SALT: a frozen teacher in two stages

**In short.** A target that never moves cannot be dragged to a constant, so a student trained to match it cannot collapse. SALT uses this: it first trains a teacher briefly to reconstruct hidden pixels, freezes it, and then trains a student to predict the frozen teacher’s outputs for hidden regions. It needs no moving average or stop-gradient, and the student’s loss tracks its quality. The teacher still runs forward at every student step, so it is not free. SALT is cheaper than V-JEPA 2 for three reasons: a third of its steps train only the pixel teacher, with no teacher forward pass; its input resolution is lower; and for students larger than ViT-L the teacher stays a ViT-L, while V-JEPA 2’s teacher grows with the student. At an equal number of steps on the same data, SALT is ahead of V-JEPA 2 on motion recognition by 2.9 to 4.7 points. Figure 8 draws the compute bill.

### Two stages

SALT replaces the momentum teacher with a frozen encoder. This design obviates the need for both the EMA update and the stop-gradient [Li et al. 2025, §1, ¶3]. Its two stages are to (i) train a target encoder with a pixel-reconstruction objective under V-JEPA–style masking; (ii) freeze this encoder and train a student with the JEPA objective to predict the teacher’s latents on masked regions [Li et al. 2025, §1, ¶3]. Stage 1 is called V-Pixel: a pixel reconstruction objective along with the multi-block masking method described in V-JEPA [Li et al. 2025, §2.2.1, ¶1], which is MAE’s objective with V-JEPA’s masks. Stage 2 uses V-JEPA’s latent objective with the target encoder frozen. In the form of §2:

$$
\text{V-JEPA 2:}\ \ \big\lVert g_\phi(f_\theta(x), \delta_y) - \mathrm{sg}\big(f_{\bar\theta}(y)\big)\big\rVert_1, \qquad
\text{SALT stage 2:}\ \ \big\lVert g_\phi(f_\theta(x), \delta_y) - f_{\theta_{\text{T}}}(y)\big\rVert_1 ,
$$

where $x$ and $y$ are the visible and hidden regions, $\delta_y$ the positions of the hidden region, and $\theta_{\text{T}}$ the teacher’s weights, fixed after stage 1. The stop-gradient disappears because nothing would flow into $\theta_{\text{T}}$ anyway.

**Fixed targets and collapse.** In V-JEPA student and teacher representation co-evolve, trivial collapsed solutions with near-zero loss exist, and must be avoided [Li et al. 2025, §1, ¶2]. In SALT both losses have fixed targets, the pixels in stage 1 and the frozen latents in stage 2, so a constant student is simply wrong: the authors call them proper loss functions which are easier to interpret in practice, and are immune to representation collapse by design [Li et al. 2025, §2.2, ¶2]. BYOL had already observed that a frozen *random* teacher avoids collapse but empirically does not result in very good representations [Grill et al. 2020, §3, ¶2]; SALT’s point is that a briefly trained teacher is enough.

### Compute

SALT uses the same convention as Lecture 1, $2PD$ for a network that only runs forward and $6PD$ for a trained one; in the paper’s notation, with $N$ the parameter count, it uses $2ND$ to approximate the training compute of a teacher model that provides targets [Li et al. 2025, Appendix 6, ¶1]. Per token, a ViT-L teacher (303M parameters) adds $2 \times 0.303 / (6 \times 1.012) \approx 0.10$ of the training cost of a ViT-g student (1.012B) and about 0.16 of a ViT-H student (632M) (ours), using the parameter counts of the paper’s model table [Li et al. 2025, Table 3 (Appendix 2)]. The per-token fraction understates the teacher’s share, because the teacher encodes the whole clip while the student’s encoder sees only the visible context. The paper’s Table 10 lists the token counts: for SALT-L, 0.3, 0.303 and 0.022 billion parameters and 154.1, 1541.4 and 770.7 billion tokens [Li et al. 2025, Table 10 (Appendix 6)] for student encoder, teacher and predictor parameters and for encoder, predictor and teacher tokens. Adding $6P_eD_e + 6P_pD_p + 2P_TD_T$ and the 0.24 ×10²¹ FLOPs of the stage-1 teacher [Li et al. 2025, Table 11 (Appendix 6)] reproduces the tables’ totals to within rounding (our reconstruction): for SALT-L, 0.28 + 0.20 + 0.47 + 0.24 = 1.19 ×10²¹ FLOPs. The paper’s Table 16 confirms the split for this schedule, an 80k-step teacher at 0.241, a 160k-step student at 0.951, 1.192 in total [Li et al. 2025, Table 16 (Appendix 8)] ×10²¹ FLOPs (Li et al. 2025). The frozen teacher’s forward passes are 39% of SALT-L’s total, 32% of SALT-H’s and 25% of SALT-g’s; in V-JEPA 2 the EMA teacher’s are 49% to 58%. SALT makes the teacher’s forward pass cheaper; it does not remove it.

The totals in the paper’s Table 11 are 1.9 for V-JEPA 2 ViT-L [Li et al. 2025, Table 11 (Appendix 6)] against 1.2 for SALT ViT-L [Li et al. 2025, Table 11 (Appendix 6)], 3.5 for ViT-H [Li et al. 2025, Table 11 (Appendix 6)] against 1.5 [Li et al. 2025, Table 11 (Appendix 6)], and 5.3 for ViT-g [Li et al. 2025, Table 11 (Appendix 6)] against 1.9 [Li et al. 2025, Table 11 (Appendix 6)] ×10²¹ FLOPs: ratios of 1.6, 2.3 and 2.8 (ours). These V-JEPA 2 totals belong to the published models, trained on other data at $256^2$. The paper’s Table 1 also lists V-JEPA 2 retrained on SALT’s data, V-3.6M (approximately 3.6 million videos [Li et al. 2025, §3 (paragraph heading 1), ¶1] from K710, SSv2 and part of Panda-70M), at 1.4 for ViT-L [Li et al. 2025, Table 1 (§4)] and 2.6 for ViT-H [Li et al. 2025, Table 1 (§4)] ×10²¹ FLOPs (Li et al. 2025); these values match the $256^2$ totals scaled by $(224/256)^2$ ($1.86 \times 0.766 = 1.43$ and $3.45 \times 0.766 = 2.64$, ours), so they are the $224^2$ cost. At equal data and resolution SALT’s saving is about 1.2× for ViT-L (1.4 against 1.2) and 1.7× for ViT-H (2.6 against 1.5) (ours). For SALT ViT-g the paper’s Table 10 gives 1.8 instead of 1.9; Figure 8 uses Table 10. The authors name the sources of the saving: the use of same-sized or smaller teacher encoder as well using a smaller resolution for the inputs [Li et al. 2025, Appendix 6 (paragraph heading 3), ¶1], $224^2$ against V-JEPA 2’s $256^2$ (Li et al. 2025). Part of the saving therefore comes from the input, not the objective; another part comes from the schedule, since 80k of the 240k steps train only the cheaper pixel-reconstruction teacher. For a ViT-L student at $224^2$ the schedule is the whole difference. V-JEPA 2’s 1.43 ×10²¹ FLOPs come to about 0.95 per 160k steps and 0.48 per 80k; SALT’s 160k student steps cost 0.951, about the same, and its 80k stage-1 steps cost 0.24, half of what V-JEPA 2 spends on as many steps (ours, from Tables 1, 10 and 16).

**Figure 8.** SALT’s compute bill against V-JEPA 2’s, from the paper’s Table 10 token counts and our reconstruction (6 times parameters times tokens for the trained networks, 2 times for the teacher’s forward passes, plus the stage-1 teacher). Each bar splits the total into the trained encoder (teal), the trained predictor (teal, lighter), the teacher’s forward passes (slate) and SALT’s stage-1 teacher training (slate, lighter). The timeline above shows which networks run forward and backward in each stage. *Try:* switch the student from ViT-L to ViT-g: V-JEPA 2’s teacher grows with the student, SALT’s stays a ViT-L, and its share of SALT’s bill falls from 39% to 25%. The slider for the teacher’s share of the 240k steps changes only the timeline: the main matched-step protocol uses 80k teacher steps, the best ViT-L student in the allocation study 40k, and the bars show the main protocol; for a ViT-L student the readout adds the paper’s Table 16 totals for the 20k, 40k and 80k allocations. Simplification: FLOPs only; resolution ($224^2$ against $256^2$) is folded into the token counts as the paper gives them, so V-JEPA 2’s bars are its published $256^2$ models; retrained at $224^2$ on SALT’s data, the paper’s Table 1 charges it 1.4 (ViT-L) and 2.6 (ViT-H) ×10²¹ FLOPs.

### Results at matched steps

The most controlled comparison holds data, resolution and steps fixed: the same V-3.6M dataset and input resolution of $224\times 224$ … for a total of 240k steps [Li et al. 2025, §4 (paragraph heading 2), ¶1], split in the main protocol into an 80k-step teacher and a 160k-step student [RETHINKING JEPA: COMPUTE-EFFICIENT VIDEO SSL WITH FROZEN TEA, ¶25 of the extracted text] (Li et al. 2025; RETHINKING JEPA: COMPUTE-EFFICIENT VIDEO SSL WITH FROZEN TEA). From the paper’s Table 12, SSv2 accuracy for V-JEPA 2 and SALT:

| Student (teacher) | V-JEPA 2, SSv2 | SALT, SSv2 | difference (ours) | K400 difference (ours) |
|----|----|----|----|----|
| ViT-B (ViT-B) | 61.4 | 66.1 | +4.7 | +4.0 |
| ViT-L (ViT-L) | 68.4 | 71.3 | +2.9 | +2.7 |
| ViT-H (ViT-L for SALT) | 68.9 | 72.6 | +3.7 | +3.6 |

The rows are ViT-B 66.9, 66.9, 61.4 [Li et al. 2025, Table 12 (Appendix 8)], ViT-L 73.7, 73.3, 68.4 [Li et al. 2025, Table 12 (Appendix 8)] and ViT-H 76.7, 73.6, 68.9 [Li et al. 2025, Table 12 (Appendix 8)] for V-JEPA 2 (IN-1K, K400, SSv2), against 74.8, 70.9, 66.1 [Li et al. 2025, Table 12 (Appendix 8)], 79.0, 76.0, 71.3 [Li et al. 2025, Table 12 (Appendix 8)] and 79.6, 77.2, 72.6 [Li et al. 2025, Table 12 (Appendix 8)] for SALT. Averaged over six benchmarks, SALT improves the average accuracy over the V-JEPA 2-based encoder by 2.3% [Li et al. 2025, §4 (paragraph heading 2), ¶1] for ViT-L. Larger students from the same ViT-L teacher reach 72.9 [Li et al. 2025, Table 12 (Appendix 8)] (ViT-g) and 73.2 [Li et al. 2025, Table 12 (Appendix 8)] (ViT-G) on SSv2 (Li et al. 2025).

**Teacher size.** The authors write that the best performing ViT-L student has an average accuracy of 77.4% and is obtained by training with a ViT-L teacher [Li et al. 2025, §5.3, ¶1], and that for a ViT-G student the highest average accuracy of 78% is obtained with a ViT-L teacher [Li et al. 2025, §5.3, ¶1]. Their own Table 14 does not show this ranking for the ViT-L student: a ViT-H teacher gives 77.3 and a ViT-G teacher 77.6 [Li et al. 2025, Table 14 (Appendix 8)], and the ViT-G student with a ViT-L teacher averages 79.0 [Li et al. 2025, Table 14 (Appendix 8)]. The three teachers of the ViT-L student lie within 0.3 points of each other; what the table supports is that a ViT-L teacher is as good as larger ones, not better.

**Step allocation between the stages.** In an ablation we use ViT-L based model for both teacher and student [Li et al. 2025, §5.4, ¶2], and the best performing student is obtained by training on 240k total steps … supervised by a teacher that is only trained for 40k steps [Li et al. 2025, §5.4, ¶2]. The 40k optimum is established for this ViT-L pair only, and it is not the cheapest allocation: Table 16 charges the 40k allocation 1.311 [Li et al. 2025, Table 16 (Appendix 8)] ×10²¹ FLOPs against 1.192 for the 80k allocation, about 10% more (ours), because the student, whose every step runs the teacher forward, trains for 200k instead of 160k steps. The averages over four benchmarks are 78.2 [Li et al. 2025, Table 16 (Appendix 8)] and 77.9 [Li et al. 2025, Table 16 (Appendix 8)]. Two further rows of the table, labelled 40k+80k and 80k+80k and not described in the text, average 78.6 and 78.5 [Li et al. 2025, Table 16 (Appendix 8)], both above the 40k row, so the 40k allocation is the best only among the allocations the text describes (Li et al. 2025).

### The student loss as a model-selection signal

Because the teacher is fixed, the student’s loss measures something stable. The student loss is highly predictive of the downstream accuracy with an $R^{2}$ value of 0.951 [Li et al. 2025, §4 (paragraph heading 4), ¶1] for an 80k-step teacher, $R^{2}=0.972$ [Li et al. 2025, S4.F3.sf2] for 40k and $R^{2}=0.984$ [Li et al. 2025, S4.F3.sf3] for 20k (Li et al. 2025). $R^2$, the coefficient of determination, is the share of the variation in accuracy that a straight line in the loss explains. The teacher, however, cannot be chosen this way: neither the teacher’s loss nor embedding rank are predictive of the student encoder’s downstream performance [Li et al. 2025, §4 (paragraph heading 4), ¶1].

**Figure 9.** What an $R^2$ of 0.951, 0.972 or 0.984 looks like: twelve synthetic checkpoints whose accuracy depends on the student loss with exactly the reported $R^2$, and the fitted line. These are not the paper’s checkpoints, whose values are given only in its Fig. 3; the points are generated so that the $R^2$ matches. *Try:* switch from the 80k to the 20k teacher and see how much of the scatter remains. Simplification: synthetic points; the paper reports no comparable $R^2$ for V-JEPA 2’s loss, only that such losses are typically uninformative.

#### Limitations stated by the authors (research level)

The authors write that their ablations do not fully explain what makes a “good” teacher [Li et al. 2025, §7, ¶1] and that performance plateaus as model size grows in our setting, likely reflecting data limits [Li et al. 2025, §7, ¶1].

#### Confounds in the compute comparison (our analysis) (research level)

Two confounds affect the compute comparison with V-JEPA 2. Resolution: SALT trains at $224^2$, V-JEPA 2 at $256^2$, which alone is a factor $(256/224)^2 \approx 1.31$ in tokens per frame (ours); Table 10 lists about half as many encoder tokens for SALT (154.1 against 302.0 billion), which the resolution and the schedule together explain: SALT’s student trains for 160k of the 240k steps, and $(160/240) \times (224/256)^2 = 0.510$, so $302.0 \times 0.510 = 154.1$ (ours). One inconsistency remains: Table 16 charges the V-JEPA 2 baseline of the matched-step study, trained at $224^2$, the 1.9 ×10²¹ FLOPs that Table 10 computes at $256^2$ (ours). With Table 1’s $224^2$ value of 1.4 instead, the matched-step ViT-L comparison is 1.4 against 1.19, a ratio of about 1.2 (15% fewer FLOPs) rather than the 1.6 (37% fewer) that 1.9 against 1.19 suggests (ours); Table 16’s baselines for the 160k- and 120k-step budgets (1.260 and 0.951) carry the same $256^2$ charge. Teacher size: for ViT-H and ViT-g students the saving grows because the ViT-L teacher stays fixed while V-JEPA 2’s EMA teacher grows with the student. The matched-step comparison of Table 12 removes the resolution confound (both at $224^2$) but compares at equal steps, not equal FLOPs.

## 6. New targets with an EMA teacher: CAPI and PhiJEPA

**In short.** Two recent image methods keep the slowly moving teacher of §2 but change what the student must predict. CAPI turns the teacher’s patch outputs into soft cluster labels and asks the student to predict the labels of hidden patches. PhiJEPA corrupts the colours and brightness of the student’s view and of a second teacher view, and predicts the clean teacher outputs in two steps. Neither removes the teacher; both aim at more quality per FLOP. Figure 10 places CAPI’s target next to those of MAE, I-JEPA and SALT.

All the masked-prediction methods of this lecture fit one formula, with $x$ the visible part, $y$ the hidden part and $t(y)$ the target:

$$
\mathcal{L} = \ell\big(g_\phi(f_\theta(x), \delta_y),\ t(y)\big), \qquad
t(y) = \begin{cases}
\text{pixels of } y & \text{MAE, SALT stage 1 (V-Pixel)}\\
\mathrm{sg}\big(f_{\bar\theta}(y)\big) & \text{I-JEPA, V-JEPA 2 (EMA latents)}\\
f_{\theta_{\text{T}}}(y) & \text{SALT stage 2 (frozen latents)}\\
\mathrm{SK}\big(C^\top f_{\bar\theta}(y)/\lVert f_{\bar\theta}(y)\rVert,\ \tau'\big) & \text{CAPI (EMA cluster assignments)}
\end{cases}
$$

where $\ell$ is a squared, L1 or cross-entropy loss, $C$ a matrix of learned cluster centres (written here with one centre per column) and $\mathrm{SK}$ the Sinkhorn-Knopp rebalancing, applied to the logits of the L2-normalised teacher output at a temperature $\tau'$ of its own (the paper’s notation, unrelated to the temporal extent $\tau$ of §4). PhiJEPA’s target is an EMA latent of a corrupted view, followed by a second prediction step described below.

### CAPI: predicting cluster assignments

In CAPI, the patch embeddings of the EMA encoder are converted to soft assignments on pseudo-categories using a learned online clustering [Darcet et al. 2025, §1, ¶5]. The teacher sees the whole image: we pass the full image to the teacher, collect $n=14\times{}14=196$ patch tokens, and apply an online clustering [Darcet et al. 2025, §3, ¶3]. The clustering borrows the Sinkhorn-Knopp (Sinkhorn & Knopp, 1967) rebalancing from SeLa [Darcet et al. 2025, §3, ¶2], which keeps all clusters in use and plays the role that centering plays in DINO (§2). In the predictor we do not include self-attention layers. In this predictor, every token is forwarded independently and separately attends to the encoder output [Darcet et al. 2025, §4.1, ¶4], with a predictor depth equal to half that of the encoder [Darcet et al. 2025, §4.1, ¶4], 12 blocks for a ViT-L. The loss is purely about predicting the content of missing patches and does not rely on augmentations or a contrastive loss [Darcet et al. 2025, Figure 1 (§1)].

In the authors’ words, our ViT-L backbone, CAPI, achieves 83.8% accuracy on ImageNet and 32.1% mIoU on ADE20K with simple linear probes [Darcet et al. 2025, abstract], for a model pretrained on LVD-142M [Darcet et al. 2025, Table 2 (§4)], DINOv2’s curated set of 142 million images; pretrained on ImageNet-1K, the same architecture reaches 82.9% [Darcet et al. 2025, Table 2 (§4)]. The authors also write that compared to other masked image models, CAPI achieves higher performance with fewer FLOP [Darcet et al. 2025, Figure 1 (§1)], the comparison being with MAE, data2vec 2.0, I-JEPA and AIM (Darcet et al. 2025). Segmentation is scored by mIoU, the mean intersection over union of predicted and true masks.

### PhiJEPA: corrupted views and two-stage prediction

PhiJEPA combines a sparse-context student and an EMA teacher with PhiNet’s two-stage prediction principle [Yamada and Tsai 2026, §1, ¶5]. From sparse, photometrically corrupted context, a Transformer block predicts hidden tokens of an independently corrupted teacher view. A token-wise MLP then maps these predictions to clean teacher tokens. [Yamada and Tsai 2026, abstract] The teacher therefore runs twice per step, once on the corrupted and once on the clean view.

The cost accounting is explicit (ViT-B/16, ImageNet-1K). Per image, a training step of PhiJEPA costs 109 GFLOPs, compared with 71 for Simple I-JEPA [Yamada and Tsai 2026, §4.2 (paragraph heading 2), ¶1], and the overhead comes from the teacher pass on the independently corrupted view and the CA1 head [Yamada and Tsai 2026, §4.2 (paragraph heading 2), ¶1], CA1 being PhiJEPA’s name for the token-wise MLP of the second prediction step, and Simple I-JEPA its baseline, I-JEPA with a single student (Yamada and Tsai 2026). Over a whole schedule PhiJEPA is cheaper than I-JEPA because it needs fewer epochs: a training step of I-JEPA costs a similar 98 GFLOPs, but its 600-epoch schedule needs $75\times 10^{18}$ FLOPs [Yamada and Tsai 2026, §4.2 (paragraph heading 2), ¶1], against $56 \times 10^{18}$ for PhiJEPA’s 400 epochs. PhiJEPA achieves 69.3 mIoU on linear PASCAL VOC segmentation, exceeding the evaluated I-JEPA and DSeq-JEPA checkpoints in segmentation accuracy, with 25% fewer training FLOPs than I-JEPA [Yamada and Tsai 2026, abstract], and is within 1.6 VOC mIoU of iBOT with 4.7× fewer training FLOPs [Yamada and Tsai 2026, Figure 3 (§4)]. The authors qualify both comparisons: these are checkpoint-level accuracy–cost comparisons, not equal-compute training experiments [Yamada and Tsai 2026, §4.2 (paragraph heading 2), ¶1].

### The place of target redesign in this lecture

CAPI and PhiJEPA keep the EMA teacher and its forward passes, and PhiJEPA adds a second one. They belong here because they lower the cost per unit of quality through the objective: better targets (cluster assignments, a two-step prediction of clean tokens) make a run of a given length more useful. LeJEPA and LeVJEPA remove the teacher and the predictor; SALT keeps a teacher but freezes it and lets it be smaller than the student; CAPI and PhiJEPA keep the full EMA machinery and change the target. §9 sets these side by side.

**Figure 10.** One masked image (a 6 × 6 grid of patches, the hidden ones grey) and four kinds of target for the hidden patches: pixels (MAE, SALT stage 1), EMA latents (I-JEPA, V-JEPA 2), frozen latents (SALT stage 2), EMA cluster assignments (CAPI). Teal marks networks that receive gradients, slate networks that only run forward; the arrow from student to teacher appears only where the teacher is an EMA of the student. *Try:* choose each target and check where an arrow leads back from the student: only for the EMA teachers can a change in the student move its own target, which is the route to collapse that §2’s safeguards guard. Simplification: schematic; patch counts and network sizes are not to scale.

#### Probe type and comparability (research level)

CAPI’s abstract says with simple linear probes [Darcet et al. 2025, abstract], while its Fig. 1 evaluates ImageNet-1k classification with an attentive probe [Darcet et al. 2025, Figure 1 (§1)] and its evaluation section states that for all classification tasks, we use an attentive probe [Darcet et al. 2025, §4.1, ¶6]. We read the 83.8% as an attentive-probe number. The 32.1% mIoU is not a linear-probe number either: in the paper’s segmentation table the columns for ADE20K are $k$-NN and linear, and the row for this model reads 32.1 ($k$-NN) and 37.2 (linear) [Darcet et al. 2025, Table 3 (§4)], so 32.1% is the $k$-NN score (our reading of the column order). LeVJEPA and SALT also report attentive probes and LeJEPA linear ones, but even with the same probe the numbers are not comparable across these setups, which differ in data, modality and pretraining. PhiJEPA approaches iBOT on VOC (69.3 vs. 70.9) but not on ADE20K or attentive classification [Yamada and Tsai 2026, §4.2 (paragraph heading 1), ¶1] (Yamada and Tsai 2026; Zhou et al. 2021).

## 7. Captioning and autoregressive pretraining with paired text

**In short.** A caption such as “a red mug left of a laptop” tells the encoder which objects, colours and spatial relations matter; two augmented crops of the same photo tell it only that they show the same thing. Captioning objectives train the image encoder together with a text decoder that must write the caption from the image. They avoid collapse in the same way supervised learning does: the target, the caption, is fixed. The methods differ in how much the decoder may lean on the caption’s own earlier words instead of the image. Figure 11 shows the four attention patterns.

Self-supervised objectives get their signal from the image alone. Captioning objectives get it from paired text, which is a fixed target like a label, so they need no anti-collapse machinery. The claim that a caption carries more information per image than an augmentation pair is a motivation, not a measured result; what the papers measure is accuracy and cost.

Each method below can be written as a sum over predicted tokens $y_i$ (caption words, or image patches for AIMv2) with what each token is allowed to condition on, given the image features $h = f_\theta(\text{image})$:

$$
\begin{aligned}
\text{Cap:}\quad & -\textstyle\sum_i \log p(y_i \mid h,\, y_{<i}) \\
\text{Pa (CapPa's parallel step):}\quad & -\textstyle\sum_i \log p(y_i \mid h,\, [\mathrm{MASK}], \dots, [\mathrm{MASK}]) \\
\text{AIMv2:}\quad & \alpha_{\text{img}}\,\tfrac{1}{I}\textstyle\sum_{j > I_{\text{pre}}} \lVert \hat x_j(x_{< j}) - x_j\rVert^2 \;-\; \tfrac{1}{T}\sum_i \log p(y_i \mid h,\, y_{<i}) \\
\text{GenLIP:}\quad & -\textstyle\sum_i \log p(y_i \mid h,\, y_{<i}) \ \text{computed inside the ViT itself}
\end{aligned}
$$

where, for AIMv2, $I$ is the number of image patches and $I_{\text{pre}}$ the number of patches in the image prefix, $x_j$ the (normalised) pixels of patch $j$, $\hat x_j(x_{<j})$ the decoder’s prediction of patch $j$ from the patches before it, $T$ the number of caption tokens, and $\alpha_{\text{img}}$ the weight of the image term (the paper’s $\alpha$). The two AIMv2 terms are averages, the image term over $I$ patches as the paper writes it, although the pixel loss is computed exclusively for non-prefix patches [Fini et al. 2024, §2.2, ¶2]; AIMv2 minimizes $L_{\text{text}}+\alpha*L_{\text{img}}$ [Fini et al. 2024, §2.1, ¶2].

### CapPa

CapPa trains an image encoder with a standard transformer decoder. For a quarter of the examples it uses ordinary next-token captioning (Cap); for the rest it predicts all caption tokens at once: we perform parallel prediction for 75% of the training examples by default and term this variant Cap with parallel prediction (CapPa) [Tschannen et al. 2023, §3 (paragraph heading 1), ¶1]. Parallel prediction only changes the decoder text input (all input tokens are set to \[MASK\] tokens) and self-attention mask (no mask instead of a causal mask) [Tschannen et al. 2023, §1, ¶5] and does not incur any extra training cost [Tschannen et al. 2023, §3 (paragraph heading 1), ¶1]. In ordinary captioning, a decoder can guess many tokens from the preceding words of the caption (“a red mug left of a” makes “laptop” or “table” likely) without consulting the image. In parallel prediction no preceding words are available, so every token must be predicted from the image features; the encoder is pushed to carry the whole caption.

The comparison with contrastive training is matched: we carefully match pretraining compute and model capacity, and train both models for the same number of examples [Tschannen et al. 2023, §1, ¶3]. Captioning costs about the same as contrastive training at these sizes, 2% more at B/16 and 2% less at L/14 (our arithmetic on the figures below). In TPUv4-hours per billion examples, B/16 Cap 454 against 444 for CLIP\*, L/14 Cap 1570 against 1596 [Tschannen et al. 2023, Table 1 (§4)], where CLIP\* denotes the authors’ own retrained CLIP baseline (Tschannen et al. 2023). With a newly initialised decoder, the Cap pretrained encoder outperforms the CLIP one on captioning, OCR, and VQA tasks [Tschannen et al. 2023, §1, ¶4] (OCR: reading text in images; VQA: visual question answering), and Cap handles word order and attributes rather than treating the query as a bag-of-words, as measured by ARO and SugarCrepe [Tschannen et al. 2023, §1, ¶6], two benchmarks that test whether a model distinguishes captions differing only in word order, relations or attributes.

### LocCa

LocCa adds location to the caption. Besides captioning, it trains two location-aware tasks: (i) automatic referring expressions, which amounts to predict bounding box coordinates from automatically generated captions for specific image regions, and (ii) grounded captioning to jointly predict box coordinates and captions from the image [Wan et al. 2024, §1, ¶4]; in grounded captioning the decoder writes the box first and then its caption, in the prompt format box, then caption [Wan et al. 2024, §3.1, ¶3], the reverse order of the referring task, each selected by a task prefix in the decoder input (Wan et al. 2024). Thanks to the shared vision transformer for multiple tasks, the additional localization losses are relatively cheap to compute [Wan et al. 2024, §1, ¶4], since one encoder pass serves all three tasks. LocCa reports state-of-the-art results on RefCOCO/+/g, while maintaining comparable performance on holistic tasks [Wan et al. 2024, abstract]; RefCOCO, RefCOCO+ and RefCOCOg are benchmarks in which a model must find the image region that a phrase refers to. Its training cost is stated as 153 hours using 256 TPUv3 chips [Wan et al. 2024, §4.1 (paragraph heading 4), ¶1] for the large model, not per billion examples, so it cannot be put next to CapPa’s figures directly.

### AIMv2

AIMv2 pretrains the encoder with a multimodal decoder that first regresses image patches and then decodes text tokens in an autoregressive manner [Fini et al. 2024, §1, ¶3]. The encoder itself uses *prefix attention*: image patches are processed by a vision encoder trained with prefix attention [Fini et al. 2024, Figure 1 (§1)], meaning a random-length prefix of patches attends bidirectionally while the decoder predicts the rest in order. Like CapPa, AIMv2 is straightforward to implement and train without requiring excessively large batch sizes [Fini et al. 2024, §1, ¶3], which contrastive methods need. At the largest size, our AIMv2-3B encoder achieves 89.5% accuracy on ImageNet-1k with a frozen trunk [Fini et al. 2024, abstract]; this is the 448-pixel model, and the 224-pixel model of the same size reaches 88.5 [Fini et al. 2024, Table 3 (§3)].

### GenLIP

GenLIP removes the separate decoder. It trains a ViT to predict language tokens directly from visual tokens using a standard language modeling objective, without contrastive batch construction or an additional text decoder [Fang et al. 2026, abstract]. It reports results using only one-fifth as many seen samples as SigLIP2 (8B vs. 40B) [Fang et al. 2026, abstract]; the 8B samples are its first, fixed-resolution stage, after which a second stage adapts the encoder to native resolutions on 39 million image-text samples with long captions and higher-resolution images [Fang et al. 2026, §3.3 (paragraph heading 2), ¶1]. With the frozen encoder in a LLaVA-NeXT model (a vision-language model that passes the encoder’s tokens to a language model) using Qwen2.5-1.5B, a 1.5-billion-parameter language model, averaging over the seven Doc&OCR tasks in Table 3, GenLIP achieves 49.3, 50.1, and 53.2 at L/16, So/16, and g/16, outperforming SigLIP2 by 4.3, 3.3, and 5.9 points [Fang et al. 2026, §4.2.1, ¶1] (Fang et al. 2026; Tschannen et al. 2025), where Doc&OCR groups document, chart and text-reading benchmarks, and L/16, So/16 and g/16 are ViT sizes with 16-pixel patches (So/16, between L and g, is a shape-optimised ViT). These are second-stage models. After the first stage alone, GenLIP trails SigLIP2 on the average over all benchmarks at every size, for example 55.2 [Fang et al. 2026, Table 7 (§4)] against 58.7 [Fang et al. 2026, Table 7 (§4)] at L/16 (Fang et al. 2026).

**Figure 11.** Attention masks of the four objectives for a toy input of four image patches and four caption tokens, drawn as grids: rows are the positions being predicted, columns the positions they may attend to. Teal cells carry information from the image; slate cells carry earlier caption tokens; light grey cells hold \[MASK\] tokens; darker grey cells are blocked. Cap: each caption token sees the image and the earlier tokens. Pa: each token sees the image and \[MASK\] tokens only. AIMv2: the first two patches are the image prefix and are not predicted (their rows are empty); the causal decoder predicts the remaining patches and then the caption, each from everything before it. The prefix’s bidirectional attention happens inside the encoder and is not drawn. GenLIP: the same causal pattern for text, inside the encoder. *Try:* count the slate cells for Cap and for Pa: under Pa there are none, so the image must supply everything. Simplification: four patches and four tokens; real models use hundreds.

#### Captioning and the cost comparison (research level)

The LocCa paper gives no cost per billion examples. Its statement of 153 hours on 256 TPUv3 chips for the large model and its 9 billion seen examples would give about 4,350 chip-hours per billion (our arithmetic, assuming both refer to the same run), but TPUv3 and TPUv4 hours are not interchangeable and no captioning baseline is timed on TPUv3, so the extra cost of the location tasks over plain captioning is not measured in the texts we read.

## 8. Counter-evidence: language-free scaling and separate pretraining for multimodal models

**In short.** Two studies qualify the case for text supervision and for separate encoder pretraining. Web-SSL trained an image-only method and CLIP on the same two billion web images: CLIP’s visual question answering scores largely stopped improving beyond 3 billion parameters, while the image-only model kept improving and, at 5 billion parameters and above, could exceed CLIP’s average VQA score. The “unbundling” study trained multimodal language models from scratch and found that an encoder trained jointly with the language model, with no separate pretraining stage, matched separately pretrained encoders at the same total compute. Each result holds under conditions that the studies state and that are listed below. Figure 12 draws the second.

### Language-free scaling (Web-SSL)

Web-SSL trains a DINOv2-style self-supervised encoder (Web-DINO) and a CLIP encoder on the same data: we use 2 billion samples from MetaCLIP … we train SSL methods on only the images, and CLIP on the image-text pairs [Fan et al. 2025, §2.1, ¶1], with ViTs with 1B, 2B, 3B, 5B, and 7B parameters [Fan et al. 2025, §2.2, ¶1], and evaluates both frozen inside a multimodal model on visual question answering (VQA) (Fan et al. 2025). CLIP’s performance in all VQA categories largely saturates after 3B parameters [Fan et al. 2025, §3.1, ¶4], whereas Web-DINO’s Average, OCR & Chart, and Vision-Centric VQA performance improves nearly log-linearly with increasing model size [Fan et al. 2025, §3.1, ¶4]. At 5B parameters and above, DINO can exceed the Average VQA performance of CLIP, despite being trained solely on images and without language supervision [Fan et al. 2025, §3.1, ¶5]. For the methods of §7, this means that the advantage of language supervision on VQA is not a given at large scale; it depends on model size and data, and the image-only objective here is the expensive EMA recipe of §2, not one of the cheaper objectives of §3 to §5.

### Separate encoder pretraining (unbundling)

The unbundling study asks whether a multimodal language model needs a separately pretrained vision encoder at all (Brown et al. 2026). All models are trained from scratch on common data, the encoder is updated during multimodal training, and recipes are compared at matched *lifetime* compute, which counts every training stage including encoder pretraining, at backbone sizes from 0.6B to 6.4B [Brown et al. 2026, §1, ¶4]. The finding: the visual prior is not necessary; an encoder trained jointly from scratch is on par with a pretrained one, without a separate training stage [Brown et al. 2026, abstract].

**The 1.7B backbone.** With a 1.7B language backbone and $1.04\times10^{22}$ FLOPs, all four pretrained encoders are comparable to the from-scratch encoder when pretraining takes 7.4% or 15% of the budget [Brown et al. 2026, §3 (paragraph heading 2), ¶1], while at a 60% share, both averages fall clearly below the from-scratch encoder [Brown et al. 2026, §3 (paragraph heading 2), ¶1]. At the 15% share the average VQA scores are 49.0 for the scratch encoder [Brown et al. 2026, Table 16 (Appendix 3)], 49.3 for WebSSL [Brown et al. 2026, Table 16 (Appendix 3)], 48.3 for Cap [Brown et al. 2026, Table 16 (Appendix 3)], 47.5 for MetaCLIP [Brown et al. 2026, Table 16 (Appendix 3)] and 47.2 for CapPa [Brown et al. 2026, Table 16 (Appendix 3)]: the from-scratch encoder and WebSSL lead on Avg. VQA, with the other objectives 0.7 to 1.8 points behind [Brown et al. 2026, Appendix 3.2, ¶1]. Freezing the pretrained encoder hurts: freezing MetaCLIP gives slightly higher Avg. Text but noticeably lower Avg. VQA [Brown et al. 2026, Appendix 3.2, ¶1].

**The 4B backbone.** At $5.8\times10^{21}$ FLOPs the scratch encoder leads every objective, 51.2 [Brown et al. 2026, Table 16 (Appendix 3)] against 48.1 for WebSSL [Brown et al. 2026, Table 16 (Appendix 3)] and 46.5 for MetaCLIP [Brown et al. 2026, Table 16 (Appendix 3)]. At the largest 4B budget the gap to MetaCLIP is 1.8 points, 51.9 against 50.1 (our difference), and this comparison charges MetaCLIP’s pretraining to its budget: MetaCLIP’s lifetime FLOPs include its $1.54\times 10^{21}$-FLOP encoder pretraining [Brown et al. 2026, Table 38 (Appendix 9)]. The authors’ project page states the same gap: MetaCLIP trails the scratch encoder at every budget, by 1.8 Avg. VQA points at the largest 4B budget [Unbundling Multimodal Vision Encoding, ¶13 of the extracted text].

**Pretraining cost excluded.** A separate experiment removes the pretraining cost from the comparison. At 1.7B, we hold multimodal training fixed at $2.7\times 10^{21}$ FLOPs and vary MetaCLIP pretraining from $1.4\times 10^{21}$ to $9.0\times 10^{21}$ FLOPs [Brown et al. 2026, §6.1, ¶1]. More pretraining raises the encoder’s ImageNet linear-probe accuracy before multimodal training from 80.4% to 84.4% … yet Avg. VQA is highest after the shortest pretraining [Brown et al. 2026, §6.1, ¶1]; thus, even when pretraining is free, more of it does not help [Brown et al. 2026, §6.1, ¶1]. The paper’s Table 18 gives the values: Average VQA is 43.2 after the shortest pretraining [Brown et al. 2026, Table 18 (Appendix 3)] and 41.6 after the longest [Brown et al. 2026, Table 18 (Appendix 3)], against 43.5 for the scratch encoder [Brown et al. 2026, Table 18 (Appendix 3)] trained with the same multimodal compute (Brown et al. 2026).

**Figure 12.** Average VQA against lifetime training FLOPs for the from-scratch encoder (teal) and MetaCLIP (slate) at the 1.7B and 4B backbones, from the paper’s Table 38. The dashed vertical line marks MetaCLIP’s $1.54\times10^{21}$ FLOPs of encoder pretraining, which every MetaCLIP point includes. *Try:* switch to “pretraining free” to see the separate experiment (the paper’s Table 18), in which the multimodal stage is fixed and MetaCLIP pretraining varies: its ImageNet accuracy rises from 80.4% to 84.4% while Average VQA moves from 43.2 to 41.6, below the scratch encoder’s 43.5. The two conditions are drawn in separate views so they are not mixed. Simplification: Average VQA only; the paper also reports text benchmarks and per-category scores.

### Scope and limits of the unbundling study

The authors state the limits. We pretrain encoders on the same images as multimodal training, so our results do not rule out a benefit from released encoders trained on additional data [Brown et al. 2026, §8 (paragraph heading 2), ¶1]; our experiments are on dense backbones with up to 6.4B parameters [Brown et al. 2026, §8 (paragraph heading 2), ¶1]; and every recipe trains on $224\times 224$ images [Brown et al. 2026, §2.1 (paragraph heading 2), ¶1]. The study therefore does not test frozen encoders used as general-purpose backbones, dense prediction such as segmentation, or released encoders trained on far more images than the multimodal stage sees. It is consistent with the view that separately pretrained encoders pay most in those settings, but that view is an inference, not a result of the study.

## 9. Reported results

**In short.** The methods remove different parts of the machinery and were tested under different rules, so their savings are not directly comparable. LeVJEPA’s large factors are at equal numbers of epochs on one small video subset; at equal FLOPs, measured only for ViT-B, it wins on appearance and loses on motion. SALT’s savings come from its schedule (a third of its steps run no teacher), a lower input resolution and, for students larger than ViT-L, a teacher that stays a ViT-L. PhiJEPA compares checkpoints with different schedules. No study compares SIGReg and a frozen teacher at equal compute.

### Removed components and test protocols by method

| Method | Removes | Keeps | Baseline | Matched | Compute claim | Accuracy claim | Sizes, data |
|----|----|----|----|----|----|----|----|
| LeJEPA | EMA teacher, stop-gradient, predictor, registers | optional stochastic weight averaging (SWA) | I-JEPA (few-shot) | epochs (100 against 300) | none in FLOPs | 79% IN-1K linear probe, ViT-H/14 (abstract) | ResNets to ViT-g; IN-1K, ImageNet-100 and small in-domain datasets (e.g. Galaxy10, Flowers-102) |
| LeVJEPA | EMA teacher, stop-gradient, predictor, teacher forward pass | Polyak average for evaluation | V-JEPA 2, VideoMAEv2 | epochs (240); FLOPs (ViT-B only) | 5.6× (ViT-L) to 20.8× (ViT-S) less compute at matched epochs, for comparable IN-1K accuracy | ViT-B equal FLOPs: IN-1K +7.6 over the best baseline, SSv2 −3.2 | ViT-S/B/L; 20% of K710 |
| SALT | EMA update, stop-gradient | frozen teacher forward pass, predictor | V-JEPA 2 | steps (240k), data, resolution | 1.6× to 2.8× lower total FLOPs against published V-JEPA 2 (ViT-L to ViT-g; includes resolution); 1.2× (ViT-L) and 1.7× (ViT-H) against V-JEPA 2 on the same data at $224^2$ | SSv2 +2.9 to +4.7 at matched steps | ViT-B to ViT-G students, ViT-L teacher (ViT-B teacher for the ViT-B student); V-3.6M |
| CAPI | augmentations beyond random crop and flip, contrastive loss | EMA teacher, predictor | MAE, data2vec 2.0, I-JEPA, AIM | none stated | “fewer FLOP” | 83.8% IN-1K (attentive probe), 32.1 mIoU ADE20K ($k$-NN; 37.2 linear), pretrained on LVD-142M (82.9% on IN-1K when pretrained on IN-1K) | ViT-L; LVD-142M |
| PhiJEPA | (none of the safeguards) | EMA teacher, two teacher passes | I-JEPA, iBOT | checkpoints, not compute | 25% fewer FLOPs than I-JEPA’s schedule | 69.3 mIoU VOC linear | ViT-B/16; IN-1K |
| CapPa, LocCa, AIMv2, GenLIP | all; the caption is a fixed target | text decoder (not GenLIP) | CLIP, SigLIP 2 | CapPa against CLIP\*: compute, capacity and examples seen; LocCa: baselines trained on the same data, compute not stated; GenLIP: not matched (one-fifth of SigLIP 2’s samples, plus a second stage); AIMv2: none quoted here | CapPa ≈ CLIP per example; LocCa only in TPUv3-hours for its large model | OCR, VQA, word order; LocCa on referring expressions (RefCOCO); GenLIP +3.3 to +5.9 Doc&OCR after its second stage | B/16 to 3B; web image–text |

All numbers in the table are quoted with their sources in §3 to §7.

### Comparability

- **LeVJEPA.** The 5.6× to 20.8× range compares runs with the same number of epochs, so it measures cost per epoch, not cost for equal accuracy; the authors’ claim is that ImageNet-1K accuracy is comparable at those costs. The FLOP-matched comparison exists only for ViT-B and is the only comparison with V-JEPA 2 on SSv2; there LeVJEPA trails V-JEPA 2 by 2.1 points and VideoMAEv2 by 3.2. All runs use one 20% subsample of Kinetics-710 and frozen attentive probes.
- **SALT.** The total-FLOP ratios combine three things: the two-stage schedule (a third of the steps run no teacher), a teacher that stays a ViT-L while the student grows, and an input of $224^2$ against $256^2$. Against V-JEPA 2 retrained on the same data at $224^2$ (the paper’s Table 1) the ratios shrink to about 1.2 (ViT-L) and 1.7 (ViT-H). The matched-step comparison holds resolution and data fixed but not FLOPs. The 40k-step teacher optimum was found for a ViT-L student only.
- **PhiJEPA.** In the authors’ words, these are checkpoint-level comparisons across different schedules, not equal-compute experiments.
- **CAPI.** The probe used for the ImageNet number is described as linear in the abstract and attentive in the figure and evaluation section (§6).
- **LeJEPA.** The 79% ViT-H/14 result appears only in the abstract of the version we read; the body reports 77.1% for ViT-L and 78.5% for ConvNeXtV2-H with an online linear probe.

### Missing experiments

No paper we read compares SIGReg with a frozen teacher at matched FLOPs, or tests LeJEPA on images against DINOv2 at matched FLOPs, or trains a SALT student with a SIGReg term instead of a teacher. None of the teacher-free or frozen-teacher methods has been tested at the billion-image scale at which Web-SSL found image-only training to keep improving (§8).

## 10. Summary and defaults

**In short.** Collapse is the reason for most of the machinery in self-supervised pretraining. Stating the target distribution (SIGReg) removes the teacher entirely; freezing the teacher (SALT) removes its moving parts and makes the loss informative; better targets (CAPI, PhiJEPA) make the teacher’s cost buy more; text gives a fixed target. Which to use depends on the data, the evaluation and the budget, and the evidence for each choice comes from a single setting.

**Defaults when no pretrained teacher is available.** These follow from the evidence of §3 to §8 and inherit its limits.

- *Video, appearance-centred evaluation, tight compute.* A LeVJEPA-style objective: one encoder, SIGReg with its single weight, aggressive random token dropping ($\rho$ of 0.9 to 0.95), several local views. If motion matters, budget a longer schedule, since at short schedules high dropping costs SSv2 accuracy.
- *Video, motion-centred evaluation.* A SALT-style frozen teacher gained 2.9 to 4.7 SSv2 points over V-JEPA 2 in SALT’s matched-step study, whereas LeVJEPA trailed V-JEPA 2 on SSv2 by 2.1 points at equal FLOPs (ViT-B); the two methods have not been compared directly; a short V-Pixel teacher of moderate size (ViT-L) was enough for larger students. The teacher’s forward pass remains a large part of the bill.
- *Images.* LeJEPA has the fewest components (one weight, no teacher or predictor) and its loss can be used for model selection. If an EMA teacher is acceptable, CAPI reports higher frozen accuracy at lower cost than earlier masked image models (83.8% on IN-1K with an attentive probe after pretraining on LVD-142M, 82.9% after pretraining on IN-1K).
- *Paired text available.* Captioning or autoregressive objectives (CapPa, AIMv2, GenLIP); their evidence is strongest on OCR and document tasks and on word order and attributes. For VQA at very large scale, the image-only Web-DINO can exceed CLIP’s average score at 5 billion parameters and above.
- *Encoders for a multimodal model trained end-to-end.* The unbundling study suggests that a separate pretraining stage may not pay when the encoder is updated and the images are the same; it does not cover frozen backbones, dense tasks or encoders pretrained on more data.

**Common pitfalls.** Reading LeVJEPA’s 5.6× to 20.8× as a saving at equal accuracy (it is at equal epochs, with comparable ImageNet-1K accuracy; on SSv2 the only comparison with V-JEPA 2 is at equal FLOPs); reading SALT as teacher-free (its teacher runs every step); treating LeJEPA’s $\lambda = 0.05$ and LeVJEPA’s 0.02 as comparable settings (the convex-to-additive conversion changes 0.05 only to 0.053, but the two papers write SIGReg with different scales: LeJEPA multiplies the statistic by the batch size and uses the window $e^{-t^2}$, LeVJEPA neither multiplies nor uses the same window; the overall loss scale also interacts with the learning rate); and judging SIGReg by single directions, which can miss a collapse.

**A sketch of the SIGReg term** (the same code works for any embedding dimension $K$):

``` python
def epps_pulley(x, t, w):              # x: (N,) projected samples; t, w: quadrature knots and trapezoid weights
    ecf_re = cos(outer(t, x)).mean(1)  # empirical characteristic function, real part
    ecf_im = sin(outer(t, x)).mean(1)
    err = (ecf_re - exp(-t**2 / 2))**2 + ecf_im**2
    return len(x) * sum(w * err * exp(-t**2))

def sigreg(z, t, w, M=256):            # z: (N, K) embeddings of one view
    K = z.shape[1]
    A = normalize(randn(K, M), axis=0) # fresh random unit directions at every step
    return mean([epps_pulley(z @ A[:, j], t, w) for j in range(M)])
```

## 11. Open questions

- **A single Gaussian target for all tasks.** SIGReg pushes all embeddings towards one isotropic Gaussian. Whether this suits multi-task, dense or world-model settings is untested in the papers read; a secondary report of a temporally centred variant (§4) suggests it may not.
- **Properties of a good frozen teacher.** SALT’s authors find small, briefly trained teachers sufficient and cannot predict teacher quality from the teacher’s loss or embedding rank.
- **SIGReg at matched FLOPs and at scale.** LeVJEPA’s FLOP-matched evidence is one model size on one video subset; LeJEPA has no FLOP-matched image comparison; neither has been run at billion-image scale.
- **Motion at high sparsity.** Random token dropping helps appearance and hurts motion at short schedules; dropping patterns that keep correspondences across frames are left open by LeVJEPA’s authors.
- **Language supervision under end-to-end training.** Whether captioning-pretrained encoders keep their OCR and attribute advantages when the encoder is trained jointly with the language model is only partly answered by the unbundling study, which found Cap and CapPa encoders no better than a scratch encoder at matched lifetime compute.

## 12. Check yourself

1.  Why is a constant encoder a minimiser of the invariance loss but not of a supervised classification loss?
2.  With EMA momentum $m = 0.996$, about how many steps does the target take to follow a change of the student? What is the half-life?
3.  Two images have teacher scores $(2.0, 0.5, 0)$ and $(2.0, 0, 0.5)$. What are their targets at temperature 0.04 without centering, and with centering by the batch mean?
4.  In V-JEPA 2, which networks run on each training clip, and which of them receive gradients?
5.  Compute the SIGReg score $\mathrm{EP}/N$ of a Gaussian projection with standard deviation 0.5, and say why one direction is not enough.
6.  Why does checking many random one-dimensional projections of the embeddings against a standard normal rule out collapse? Is a collapsed projection always the worst case for the Epps–Pulley statistic?
7.  How many tokens does a LeVJEPA global view and a local view process at $\rho = 0.95$, and by what factors do the feed-forward and attention-score costs fall?
8.  What does SALT’s frozen teacher still cost per step, and why can it not collapse? What share of SALT-L’s total FLOPs is the teacher’s forward pass, decomposing the paper’s Table 10?
9.  Of LeJEPA, LeVJEPA, SALT, CAPI and PhiJEPA, which train without any teacher network?
10. For most of CapPa’s training examples the decoder input is all \[MASK\] tokens and the causal mask is removed. What must the encoder supply that it need not supply under ordinary captioning?
11. LeVJEPA reports 5.6× to 20.8× less pretraining compute than V-JEPA 2. Under which protocol, and what does the FLOP-matched ViT-B comparison show on SSv2?
12. What did the unbundling study hold fixed when it found separate pretraining unnecessary, and which uses of a pretrained encoder does its result not cover? Was MetaCLIP’s 1.8-point deficit at 4B measured with or without its pretraining cost?

Answers

1.  A constant gives two views identical embeddings, so the invariance loss is exactly zero. With labels, a constant output predicts the same class for every input, which is wrong for all inputs of the other classes, so the cross-entropy is large.
2.  About $1/(1-m) = 250$ steps; the half-life is $\ln 0.5/\ln 0.996 \approx 173$ steps.
3.  Without centering both targets are $(1.00, 0.00, 0.00)$: every image goes to prototype 1. The batch mean is $(2.0, 0.25, 0.25)$; after subtracting it the targets are $(0.002, 0.998, 0.000)$ and $(0.002, 0.000, 0.998)$.
4.  The context encoder and the predictor, both trained; the EMA target encoder runs a forward pass over the full clip and receives no gradient.
5.  0.058. A direction along a collapsed line scores 0, like a healthy cloud; only directions across the line detect the collapse, so SIGReg averages many random directions and resamples them every step.
6.  By the Cramér–Wold theorem a distribution is determined by its one-dimensional projections; a collapsed cloud has projections with near-zero spread in some directions, which fail the test. Whether collapse is the worst case depends on where the projection collapses. Collapsed onto 0, the target’s mean, it scores 0.131 per sample, less than centred Gaussian projections with standard deviation 2 (0.151) or 3 (0.367). Collapsed onto a point $c \neq 0$ it scores more the farther the point lies from 0 (0.576 at $c = 1$), approaching the largest value the statistic can take, about 3.03, as $|c|$ grows, while no centred Gaussian scores above about 1.25.
7.  3,136 and 576 tokens before dropping; about 157 and 29 after. Feed-forward cost falls 20-fold, attention-score cost about 400-fold.
8.  A forward pass of the teacher over the full clip at every student step, charged $2PD$. The teacher is frozen, so the student’s target cannot move towards a constant; both losses have fixed targets. In the reconstruction from Table 10, the teacher’s forward passes are about 39% of SALT-L’s $1.2\times10^{21}$ FLOPs.
9.  LeJEPA and LeVJEPA. SALT uses a frozen teacher; CAPI and PhiJEPA use an EMA teacher.
10. Every caption token must be predicted from the image features alone, without the preceding ground-truth words, so the features must carry the whole caption.
11. Matched epochs (240) on a 20% subsample of Kinetics-710, ViT-S, ViT-B and ViT-L, frozen attentive probes; the comparable accuracy is ImageNet-1K accuracy. At matched FLOPs (ViT-B only), LeVJEPA reaches 40.4% on SSv2 against 43.6% for VideoMAEv2 and 42.5% for V-JEPA 2, while leading on IN-1K (61.0% against 53.4% and 51.6%).
12. Models trained from scratch on common data, encoders updated during multimodal training, encoders pretrained on the same images, matched lifetime compute, dense backbones of 0.6B to 6.4B, $224^2$ images. It does not cover frozen backbones, dense perception, or released encoders trained on more data. The 1.8-point deficit (51.9 against 50.1) is measured with MetaCLIP’s pretraining FLOPs charged; the experiment with free pretraining is a different one, at 1.7B.

## References

- Assran et al. 2023. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. https://arxiv.org/abs/2301.08243
- Assran et al. 2025. V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. https://arxiv.org/abs/2506.09985
- Balestriero and LeCun 2025. LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. https://arxiv.org/abs/2511.08544
- Bardes et al. 2021. VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning. https://arxiv.org/abs/2105.04906
- Bardes et al. 2024. Revisiting Feature Prediction for Learning Visual Representations from Video. https://arxiv.org/abs/2404.08471
- Brown et al. 2026. Unbundling Multimodal Vision Encoding. https://arxiv.org/abs/2611.17334
- Caron et al. 2021. Emerging Properties in Self-Supervised Vision Transformers. https://arxiv.org/abs/2104.14294
- Chen and He 2020. Exploring Simple Siamese Representation Learning. https://arxiv.org/abs/2011.10566
- Darcet et al. 2025. Cluster and Predict Latent Patches for Improved Masked Image Modeling. https://arxiv.org/abs/2502.08769
- Fan et al. 2025. Scaling Language-Free Visual Representation Learning. https://arxiv.org/abs/2504.01017
- Fang et al. 2026. Let ViT Speak: Generative Language-Image Pre-training. https://arxiv.org/abs/2605.00809
- Fini et al. 2024. Multimodal Autoregressive Pre-training of Large Vision Encoders. https://arxiv.org/abs/2411.14402
- Geusen and Konukoglu 2026. Mask-supervised Object-centric Representation Learning with LeJEPA. https://arxiv.org/abs/2607.02404
- Grill et al. 2020. Bootstrap your own latent: A new approach to self-supervised Learning. https://arxiv.org/abs/2006.07733
- He et al. 2021. Masked Autoencoders Are Scalable Vision Learners. https://arxiv.org/abs/2111.06377
- Jing et al. 2021. Understanding Dimensional Collapse in Contrastive Self-supervised Learning. https://arxiv.org/abs/2110.09348
- Kuhn et al. 2026. LeVJEPA: Efficient &amp; Scalable Video Pretraining without the Heuristics. https://arxiv.org/abs/2608.27395
- LeJEPA: Provable Self-Supervised Learning Without Heuristics. LeJEPA: Provable Self-Supervised Learning Without Heuristics. https://www.turingpost.com/p/lejepa
- Li et al. 2025. Rethinking JEPA: Compute-Efficient Video SSL with Frozen Teachers. https://arxiv.org/abs/2509.24317
- Oquab et al. 2023. DINOv2: Learning Robust Visual Features without Supervision. https://arxiv.org/abs/2304.07193
- RETHINKING JEPA: COMPUTE-EFFICIENT VIDEO SSL WITH FROZEN TEA. RETHINKING JEPA: COMPUTE-EFFICIENT VIDEO SSL WITH FROZEN TEACHERS. https://proceedings.iclr.cc/paper_files/paper/2026/file/e6d1d6195f6f3e32a930643e0ef46332-Paper-Conference.pdf
- Tian et al. 2021. Understanding self-supervised Learning Dynamics without Contrastive Pairs. https://arxiv.org/abs/2102.06810
- Tschannen et al. 2023. Image Captioners Are Scalable Vision Learners Too. https://arxiv.org/abs/2306.07915
- Tschannen et al. 2025. SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features. https://arxiv.org/abs/2502.14786
- Unbundling Multimodal Vision Encoding. Unbundling Multimodal Vision Encoding. https://unbundling.github.io/
- Wan et al. 2024. LocCa: Visual Pretraining with Location-aware Captioners. https://arxiv.org/abs/2403.19596
- Yamada and Tsai 2026. PhiJEPA: Denoising Latent Predictions for Visual Representation Learning. https://arxiv.org/abs/2611.27516
- Zhou et al. 2021. iBOT: Image BERT Pre-Training with Online Tokenizer. https://arxiv.org/abs/2111.07832
