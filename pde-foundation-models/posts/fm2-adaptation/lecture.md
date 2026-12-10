# Adapting foundation models: physics-informed fine-tuning, PEFT, and sim-to-real

Source: https://xserban.github.io/folia/pde-foundation-models/posts/fm2-adaptation/ · Version 0.14 (2026-12-10) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Elhadidy et al. 2026, Section 1 Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 55 minutes at the default depth. This lecture builds on fm1.*

## Introduction

**In short.** A surrogate model or PDE foundation model is trained once, on many simulated systems. The next vessel, inflow, scanner, or equation it has to serve was usually not among them, and for that new setting there are few or no solved examples. This lecture is about what to do then: leave the model alone and tell it about the setting, check its output against the measurements of the case, retrain it from the equation instead of from labels, add a small trainable part and freeze the rest, retrain everything while replaying old data, or copy it into a smaller model. Each choice trains something different, needs a different signal, and risks losing a different amount of what the model knew. A wall shear stress predictor for aneurysms that is adapted to three new geometry and inflow configurations in turn runs through every section.

The series so far asked whether one pretrained model can serve a new patient’s anatomy with few or no labels, and what that costs and risks. fm1 covered what pretraining on many kinds of physics gives. This lecture adds the next layer: how to adapt such a model to a new geometry, inflow, scanner, or equation, from residuals, measurements, or a handful of labelled solutions, and how to do it without losing earlier skills. fm3 then samples plausible fields from sparse observations, and fm4 couples learned models with classical solvers.

**The question.** A pretrained model $G_0$ with weights $\theta_0$ meets a new setting. Which of its parts should change, which should stay frozen, what signal replaces the labels that are missing, and what does adaptation cost in compute and in lost skill on what the model knew before? We order the answers along one axis by how much of the model is trained, from no weight update to a full update, in six regimes: conditioning on a description of the setting, enforcing new measurements through a known forward operator (data consistency), physics-informed fine-tuning (PIFT), parameter-efficient fine-tuning (PEFT) and added layers, full fine-tuning with replay of old data, and distillation into a smaller student (§1). Physics-informed fine-tuning is defined by its signal rather than by what it trains, so it can sit with the added layers or with full fine-tuning.

**The running case.** SLE-FNO is a Fourier neural operator (FNO) that predicts time-averaged wall shear stress (TAWSS) in idealised cerebral aneurysms from the transport of a contrast agent. The surrogate maps concentration fields away from the vessel wall, which are easier to measure, to TAWSS, which is not [Elhadidy et al. 2026, Section 1 Introduction]. It is pretrained on one cohort (task A) and adapted in sequence to three new geometry and inflow configurations (tasks B, C, D), each with 8 labelled simulations, while the authors measure how much of each earlier task is lost.

- **Clinical question.** TAWSS is a haemodynamic biomarker, but estimating TAWSS directly inside the body using imaging remains challenging, due to low spatial resolutions and imaging artifacts [Elhadidy et al. 2026, Section 4 Discussion]. The concentration fields could come from experimental techniques such as dynamic CTA imaging [Elhadidy et al. 2026, Section 4 Discussion].
- **Data.** 230 CFD simulations of idealised aneurysms, varying artery curvature, aneurysm neck width, and aneurysm width [Elhadidy et al. 2026, Section 2.2 Dataset, ‘2.2.1 Overview’], with a pulsatile inflow. Task A has 200 simulations generated from 40 geometries each with 5 inlet flow profiles [Elhadidy et al. 2026, Section 2.2 Dataset, ‘2.2.1 Overview’], split 160 for training and 40 for testing. Tasks B, C, and D have 10 geometries with one inflow each, split 8 and 2 (Elhadidy et al. 2026).
- **Model.** An FNO with 4 Fourier layers with 64 hidden channels [Elhadidy et al. 2026, Section 2.3 Neural Operator Baseline Training] and 2.41M parameters maps five 2D concentration slices plus coordinates to a 2D TAWSS map (§7).
- **Method.** Naive fine-tuning, eight continual-learning methods (two forms of replay, two regularisers, two gradient-projection methods, masks, and LoRA), and SLE-FNO, which freezes the pretrained network and trains one added FNO layer per task.
- **Result.** SLE-FNO reached the highest final average accuracy, 0.876, followed by LoRA at 0.875 and PiggyBack at 0.872 [Elhadidy et al. 2026, Section 3.4 Stage 4: Fine-Tuning on Task D], all with zero forgetting. Naive fine-tuning learns each new task best and forgets most (Elhadidy et al. 2026).
- **Limits.** The current study is restricted to idealized geometries and clean simulation data without measurement noise [Elhadidy et al. 2026, Section 4 Discussion], two test samples per split for the new tasks, and a single-domain backbone rather than a multi-physics foundation model.

**The second case.** CardioMM reconstructs accelerated cardiovascular MRI across hospitals, vendors, and field strengths. Its database has 427,465 multi-coil k-space data from 6,120 scans of 1,504 participants, spanning 13 worldwide centers, 12 CMR modalities, 15 scanners with four field strengths [Wang et al. 2025c, Enabling Ultra-Fast Cardiovascular Imaging Across Heterogeneous Clinical Environments wit…]. Not all of it is used for training: the centres are divided into internal cohorts, used for training, validation and testing, and external cohorts, kept for testing generalisation [Wang et al. 2025c, MMCMR-427K is a comprehensive CMR k-space database], and the low-field (0.55T) and ultra-high-field (5.0T) data were absent during training [Wang et al. 2025c, Rigorous and comprehensive evaluation settings]. At a new hospital all models were directly tested in a zero-shot setting without any further re-training or fine-tuning [Wang et al. 2025c, Generalization capability across external centers]: it is the “change nothing” end of the axis, where the setting enters as text and the measurements enter through the physics of the scanner (§4).

**Bioengineering settings.** The anchor’s authors see their method as support for adaptive digital-twin modeling, where a surrogate model must evolve over time as new data, regimes, or operating conditions become available, without sacrificing previously acquired knowledge [Elhadidy et al. 2026, Section 4 Discussion], and note that this matters in settings with data privacy constraints or limited storage, such as clinical environments [Elhadidy et al. 2026, Section 4 Discussion]. An MRI reconstruction model trained at one hospital meets another field strength: new low-field and ultra-high-field scanners inherently differ in SNR and contrast mechanisms, making cross-field-strength generalization a challenging task [Wang et al. 2025c, Generalization capability across external field strengths]. A neural operator for atrioventricular valve mechanics would meet a new constitutive law, and its authors propose generating simulation data under the new model, supplying the corresponding material parameters as conditioning inputs, and fine-tuning the existing encoder [Koohy et al. 2026, Conditioning as Physics Integration]. All three ask what to retrain, from which signal, and what is lost.

**The toy.** Steady Poiseuille flow in a rigid tube of radius $R$ carrying flow rate $Q$ has wall shear stress $\tau_w = 4\mu Q/(\pi R^3)$ (Background). A one-weight predictor of $\ln\tau_w$ against $\ln R$ is “pretrained” at a fixed flow rate, where $\tau_w \propto R^{-3}$, and then meets an inflow regime in which the flow rate grows with the radius, so $\tau_w \propto R^{-2}$. Everything in the anchor’s first adaptation step happens in this toy with exact numbers: the error before adaptation, the forgetting after naive fine-tuning, the trade-off that replay makes, an added task-specific weight that forgets nothing, and a conditioning input that removes the conflict. The setting of the second regime is ours, chosen so that the errors are of the size the anchor reports.

**What fm1 provides.** We assume fm1’s continuum foundation models (Poseidon, Walrus, MORPH and others), their pretraining corpora and objectives, and which parameters are trained at pretraining. The FNO, PINO, and hypernetwork personalisation are pn2’s. The conditioning of residual losses is pn3’s.

**Overview.** §1 places the six regimes on one axis. §2 covers physics-informed fine-tuning, §3 low-rank updates and added layers, §4 adaptation without any weight update (conditioning, routing, and data consistency), §5 forgetting, replay, and joint training, and §6 distillation. §7 gives the anchor in full, §8 the evidence by claim, §9 defaults, and §10 open questions.

**Related lectures.** Hypernetworks and the Meta-Auto-Decoder are pn2 §6. The conditioning of residual losses and its preconditioned remedy are pn3 §1 and §6. Uncertainty of adapted models is pn5, and whether an adapted surrogate repays its cost is pn6 §5. Pretraining is fm1, generative reconstruction fm3.

## Background: pretraining, shift, wall shear, and MRI

**In short.** A pretrained model has weights learned on a large collection of examples. Fine-tuning continues training on a new task. A label is a solved example of the new setting, such as a simulated flow field. A measurement of the case itself, such as the raw data from a scanner, is not a label. Distribution shift means that the data met in use differ from the training data; the model’s errors usually grow as a result. When a model is trained on tasks one after another and loses skill on the earlier ones, that loss is called forgetting. Wall shear stress is the drag of blood on the vessel wall. MRI scanners record the Fourier transform of the image, coil by coil, and fast scans record only part of it.

This section collects what the rest of the lecture assumes. Readers who know fine-tuning, continual learning, and the Poiseuille solution can skip to §1.

### Pretraining, fine-tuning, labels, and measurements

Pretraining learns weights $\theta_0$ on a large corpus, for a PDE foundation model many simulated systems (fm1). Fine-tuning continues training from $\theta_0$ on a target task. In this lecture a *label* is always a solution or a fully sampled reference of the new setting: a simulated TAWSS map, a solved PDE field, a fully sampled MRI image. Data that belong to the case being predicted, such as the acquired k-space of a scan or sensor values, are *measurements*. An *unlabelled input* is an input function (a source term, an initial condition) with no solution attached. The six regimes of §1 differ in which of these three they consume.

Distribution shift means that the data met at deployment differ from the training data: in the inputs (a new geometry, a new scanner), in the operator that maps inputs to outputs (a new equation, a new constitutive law), or in both. All four of the anchor’s tasks differ from each other in geometry and inflow, and all geometries and inlet profiles in groups B, C, and D were extrapolating with respect to dataset A and also each other [Elhadidy et al. 2026, Section 2.2 Dataset, ‘2.2.1 Overview’].

### Continual learning and forgetting

In continual learning, tasks arrive in sequence and each training stage sees only its own task’s data. The anchor states the protocol: at each stage $t$, the model is trained only using task-$t$ data without access to earlier tasks (unless otherwise stated) [Elhadidy et al. 2026, Section 3 Results], and accuracy on every task seen so far is measured after every stage. *Catastrophic forgetting* is the loss of accuracy on earlier tasks when shared weights are updated for a new one. §5 defines the measures.

### Low-rank matrices

The rank of a matrix is the number of linearly independent columns. A matrix $\Delta W \in \mathbb R^{d_{\text{out}}\times d_{\text{in}}}$ of rank at most $r$ can be written as a product $\mathbf B\mathbf A$ with $\mathbf B \in \mathbb R^{d_{\text{out}}\times r}$ and $\mathbf A \in \mathbb R^{r\times d_{\text{in}}}$, which has $r(d_{\text{in}} + d_{\text{out}})$ entries instead of $d_{\text{in}}d_{\text{out}}$. For a $64\times 64$ layer at $r = 4$, that is 512 instead of 4,096. Bold $\mathbf A$ and $\mathbf B$ are matrices; the roman letters A to D name the anchor’s tasks.

### The Fourier neural operator in one paragraph

A Fourier neural operator lifts the input channels at every grid point to a wider hidden state ($\mathcal P$), applies several Fourier layers, and projects back to the output channels ($\mathcal Q$). Each Fourier layer takes the Fourier transform of the hidden field on the grid, multiplies a truncated set of modes by learned weights, transforms back, adds a pointwise linear map, and applies a nonlinear activation. pn2 §2 derives it. The anchor’s update (§3) adds a layer next to the frozen Fourier layers.

### Wall shear stress and the Poiseuille value

Wall shear stress $\tau_w$ is the tangential force per unit area that flowing blood exerts on the vessel wall. Over a pulsatile cycle of length $T$ the anchor uses its time average, $\mathrm{TAWSS} = \frac1T\int_0^T \lVert \boldsymbol\tau_w(t)\rVert\,dt$: the time-averaged magnitude of the WSS acting on the vessel wall over one cardiac cycle [Elhadidy et al. 2026, Section 2.2 Dataset, ‘2.2.2 CFD simulations’].

For steady Poiseuille flow in a rigid tube of radius $R$ under a constant pressure drop per length $\tilde A$, Painter, Edén and Bengtsson give the rate of blood flow in the tube [Painter et al. 2006, The rigid tube model; Painter et al. 2006, The rigid tube model] as $Q = \pi\tilde A R^4/(8\mu)$ and the shear force (per unit area) of the fluid on the inner wall of the tube [Painter et al. 2006, The rigid tube model; Painter et al. 2006, The rigid tube model] as $\tilde A R/2$. Eliminating $\tilde A$ (our step):

$$
\tau_w = \frac{\tilde A R}{2} = \frac{4\mu Q}{\pi R^3}.
$$

At a fixed flow rate, halving the radius multiplies the wall shear stress by 8. If instead the flow rate grows in proportion to the radius, $\tau_w \propto R^{-2}$, and halving the radius multiplies it by 4. These two regimes are the toy’s tasks A and B.

### MRI reconstruction in three sentences

An MRI scanner records, for each receiver coil, the k-space of the image as that coil sees it: the spatial Fourier transform of the product of the image and the coil’s sensitivity map. An accelerated scan records only a fraction of k-space, chosen by a sampling mask, and reconstruction recovers the image from these undersampled multi-coil data. CardioMM’s authors put it as a large-scale, ill-posed inverse problem [Wang et al. 2025c, Enabling Ultra-Fast Cardiovascular Imaging Across Heterogeneous Clinical Environments wit…] in which variations in scanner configurations and sampling strategies effectively modify the underlying forward operator [Wang et al. 2025c, Enabling Ultra-Fast Cardiovascular Imaging Across Heterogeneous Clinical Environments wit…].

## 1. The adaptation axis: what is frozen, what is trained, what supervises it

**In short.** Every adaptation method answers three questions: which weights change, what tells them how to change, and how many solved examples of the new setting that needs. At one end nothing changes: the model is told what the setting is, or its output is corrected against the measurements of the case. In the middle, the whole model or a small added part is retrained, from the residual of the governing equation or from a few labels. At the other end all weights change, which learns the new task best and loses most of the old ones. In the aneurysm study, retraining everything for the first new task lifted its accuracy to 0.910 and dropped the old task from 0.985 to 0.663, while methods that froze the network and trained a small added part lost nothing.

### Six regimes on one axis

Write the adapted model as $G$ with trainable parameters $\phi$, which may be all of $\theta_0$, a subset, or new parameters added to a frozen $\theta_0$. Regimes 3 and 4, and the plain and replay forms of regime 5, minimise a version of one objective,

$$
L(\phi) = \lambda_{\text{lab}}\,L_{\text{lab}} + \lambda_{\text{phys}}\,\big(L_{\text{pde}} + L_{\text{bc}} + L_{\text{ic}}\big) + \lambda_{\text{rep}}\,L_{\text{rep}},
$$

where $L_{\text{lab}}$ compares predictions with labels of the new setting, the physics terms are the residuals of the new equation $\mathcal N[\,\cdot\,;\xi_{\text{new}}]$ (with $\xi_{\text{new}}$ its coefficients and other parameters) and its boundary and initial conditions, and $L_{\text{rep}}$ is the loss on stored samples of earlier tasks. Each of regimes 3 to 5 names $\phi$ and which of the coefficients $\lambda$ are non-zero. Regimes 1 and 2 train nothing at the new setting: they change the model’s input or the inference procedure, and the weights stay at their pretraining values. Regime 6 does not use $L(\phi)$ but minimises a teacher-matching loss (§6).

| Regime | Trainable set $\phi$ at the new setting | Supervising signal | Labels of the new setting | Forgetting risk | Example |
|:---|:---|:---|:---|:---|:---|
| 1\. Conditioning, prompts | none | the setting $c$ enters as an input | none | none | CardioMM (§4) |
| 2\. Data consistency | none | measurements $y$ through the forward operator $\mathcal M$ | none | none | CardioMM (§4) |
| 3\. Physics-informed fine-tuning | all of $\theta_0$, or adapters | $\lambda_{\text{phys}} > 0$, $\lambda_{\text{lab}} = 0$ or small | 0 to a few | yes, if shared weights move | Poseidon, PI-MFM, UPAO (§2) |
| 4\. PEFT and added layers | added parameters, $\theta_0$ frozen | $\lambda_{\text{lab}} > 0$ | a few | none, if the task is known | SLE-FNO, LoRA (§3) |
| 5\. Full fine-tuning, replay | all of $\theta_0$ | $\lambda_{\text{lab}} > 0$, $\lambda_{\text{rep}} \ge 0$ | a few to many | highest | naive fine-tuning, replay (§5) |
| 6\. Distillation | a new student $\phi_S$, teacher frozen | the teacher’s outputs | teacher-labelled | not applicable | TREX (§6) |

The rows are ordered by the trainable set, with one exception: regime 3 is defined by its signal, a residual instead of labels, and can train all of $\theta_0$ (as regime 5 does) or only adapters (as regime 4 does). The regimes combine. UPAO trains low-rank adapters (regime 4) under a residual loss (regime 3), and replay is a version of full fine-tuning. Hypernetwork personalisation (pn2 §6), which generates task-specific weights from a description of the task, would be a seventh regime between 1 and 4.

### The anchor’s four families on the axis

The anchor compares methods from four families of continual learning (Elhadidy et al. 2026):

- *Regularisation* (elastic weight consolidation, EWC, and learning without forgetting, LwF): all weights train, with a penalty that keeps important weights near their old values (EWC) or the outputs near those of the previous model (LwF).
- *Replay*: all weights train on the new task plus a small buffer of stored samples from earlier tasks.
- *Gradient projection* (orthogonal gradient descent, OGD, and gradient episodic memory, GEM): all weights train, but each step is projected so that it does not increase the loss of earlier tasks. OGD does this with stored gradient directions of earlier tasks [Elhadidy et al. 2026, Section 2.4 Continual Learning (CL) Algorithms, ‘2.4.5 Orthogonal Gradient Descent (OGD)’], GEM with a small memory of stored earlier samples [Elhadidy et al. 2026, Section 2.4 Continual Learning (CL) Algorithms, ‘2.4.6 Gradient Episodic Memory (GEM)’], so GEM keeps old data too.
- *Architecture* (PiggyBack masks, LoRA, SLE-FNO): the pretrained weights are frozen and each task gets its own small trainable part.

The first three families sit in regime 5, the fourth in regime 4. EWC and LwF add a penalty to $L(\phi)$, and OGD and GEM constrain its gradient steps. The baseline is plain sequential fine-tuning: the parameters learned from the previous task are reused as initialization for the next task, without imposing any constraint or continual-learning-specific mechanism [Elhadidy et al. 2026, Section 2.4 Continual Learning (CL) Algorithms, ‘2.4.1 Naive Fine-Tuning (no CL)’].

### What a foundation model’s fine-tuning protocol freezes

For a PDE foundation model the usual split is finer than “all or nothing”. In the physics-informed fine-tuning study of Poseidon, the backbone and temporal embeddings are initialized via weight transfer from the pre-trained foundation model [Medvedev et al. 2026, Section 3 Methodology], while the embedding and recovery layers are initialized from scratch with random weights rather than transferred [Medvedev et al. 2026, Section 3 Methodology], because the number of input and output channels changes. In Poseidon’s original protocol the core backbone is updated conservatively to preserve general knowledge, the embedding, recovery, and timing layers are updated more aggressively [Medvedev et al. 2026, Section 3 Methodology]. Different learning rates are a soft version of freezing.

### The anchor at its first adaptation step

The backbone is pretrained on task A until its test accuracy on task A was 0.985 [Elhadidy et al. 2026, Section 3.1 Stage 1: Training on Task A], where the accuracy $\mathrm{Acc}$ is a transformed error defined in §5 (1 means zero error). Task B then arrives with 8 training samples. Naive fine-tuning, regime 5 without replay, achieves the highest accuracy on task B with a value of 0.910. However, this comes at the cost of forgetting; the accuracy on task A drops to 0.663, and the forgetting measure at this stage is 0.322 [Elhadidy et al. 2026, Section 3.2 Stage 2: Fine-Tuning on Task B]. The three architecture methods reached 0.891 to 0.898 on B, and they show no forgetting at all (F = 0) [Elhadidy et al. 2026, Section 3.2 Stage 2: Fine-Tuning on Task B]. At the first step, the price of zero forgetting is about 0.01 to 0.02 of new-task accuracy.

### The second case at the left end

CardioMM trains nothing at a new hospital. All models were trained once, on the training subset of the database with mixed undersampling patterns, and then evaluated on internal and external data without further re-training or fine-tuning [Wang et al. 2025c, Compared methods]. What reaches the model about the new setting is its description, as text, and its measurements, through data consistency (§4).

### The toy on the axis

The toy predicts $\ln(\tau_w/\tau_{w,0})$ from $x = \ln(R/R_0)$, with $\tau_{w,0}$ the wall shear stress at a reference radius $R_0$ and flow rate $Q_0$, for radii from $R_0/2$ to $2R_0$, with one weight: $\ln(\tau_w/\tau_{w,0}) = w\,x$. Pretraining on task A (fixed flow rate) gives the exact slope $w = -3$. Task B (flow rate proportional to radius) has the true slope $-2$. Measured as the relative $\ell_2$ error of $\tau_w$, $\varepsilon = \big(\int(\hat\tau_w-\tau_w)^2dx\big/\int\tau_w^2dx\big)^{1/2}$ with $\hat\tau_w$ the predicted stress and $x$ uniform on $[-\ln 2,\ln 2]$ (ours; the integrals have closed forms in exponentials, and `js/math/fm2.js` evaluates them numerically), the pretrained model’s *zero-shot* error on B, before any adaptation, is 68.3%, an accuracy of 0.664 on the anchor’s scale. Each regime is a different choice for the one weight: keep $w$ and add an input (regime 1), retrain $w$ (regime 5), or freeze $w$ and add a task-specific correction (regime 4). The following sections compute each.

**Figure 1.** The six adaptation regimes on a schematic network of lift, backbone, and projection. Frozen parts are grey, trained parts teal, parts that are trained in some methods and frozen in others hatched teal (row 3, physics-informed fine-tuning, which trains all weights or only adapters), and what the new setting supplies is written in ochre under each row; $\mathcal M$ is the forward operator of the scan and $y$ its measurements (§4). Row 4 (the anchor’s SLE-FNO, also LoRA and PiggyBack) adds a small trained part to a frozen network; row 5 (naive fine-tuning, replay) trains everything; row 1 (CardioMM’s text) trains nothing. *Try:* select each row and read which parts are trained and how many labels it needs. The blocks are schematic; real methods differ in where adapters sit (UPAO’s adapters are inside the backbone, for example).

## 2. Physics-informed fine-tuning

**In short.** If the governing equation of the new setting is known, the model can be fine-tuned to satisfy it instead of to match solved examples: the error signal is how badly the prediction violates the equation and its boundary conditions. Inputs can then be drawn freely, since nothing has to be solved for them. In one study a fine-tuned PDE foundation model given one solved example plus the equation did as well as the same model given 32 solved examples. In another, a model that was nearly 100% wrong on a new equation family reached about 1% error with no solved examples at all. The method needs the equation and the quantities it is written in. The aneurysm model sees only concentration slices, not the velocity field the flow equations are written in, so this route is closed to it.

### The objective

Physics-informed fine-tuning (PIFT) starts from $\theta_0$ and minimises the objective of §1 with $\lambda_{\text{phys}} > 0$ and $\lambda_{\text{lab}}$ zero or small. For an input function $a$ (a source term, an initial condition) and the new operator $\mathcal N$,

$$
L_{\text{pde}}(\phi) = \frac{1}{|\mathcal Z|}\sum_{a\in\mathcal Z}\big\lVert \mathcal N\big[G_\phi(a);\xi_{\text{new}}\big] - f(a)\big\rVert^2 ,
$$

with the same form for the boundary and initial operators. The residual is the PINN loss of pn1, applied to an operator that already starts close to a solution. Because no solution is needed, the set $\mathcal Z$ of inputs can be redrawn at every step. Medvedev et al. do this: they generate additional source functions $f$ from the extrapolation dataset, compute no solutions for them, and evaluate them with the physics-informed loss only [Medvedev et al. 2026, Section 4.1 Datasets, ‘Physics-informed Training’]. PIFT needs the equation, its coefficients, and outputs in the variables the equation is written in.

### Poseidon on the Poisson equation

Medvedev et al. fine-tune Poseidon-T (21M parameters) on the 2D Poisson equation, a class it did not see in pretraining. They incorporate physical constraints (PDE residuals and boundary conditions) directly into the fine-tuning objective [Medvedev et al. 2026, Abstract], and a boundary condition is built in rather than penalised: zero-padding directly enforces zero Dirichlet boundary conditions, eliminating the typical need for soft penalty terms in the loss function [Medvedev et al. 2026, Section 3 Methodology], a hard constraint in the sense of pn4.

The study reports three results on adaptation (Medvedev et al. 2026):

- With few labels, physics alone keeps up: data-driven and physics-informed fine-tuning reach comparable accuracy with fewer than 16 labelled samples [Medvedev et al. 2026, Section 5 Results and Discussion, ‘Interpolation Performance’].
- Adding unlabelled inputs to a few labels replaces most labels: Poseidon (hybrid) can learn from a single labeled sample and acquire the rest of the necessary knowledge via physics-informed fine-tuning, while the model with data-driven fine-tuning requires at least 32 paired input-output labeled samples to reach comparable performance levels [Medvedev et al. 2026, Section 5 Results and Discussion, ‘Interpolation Performance’].
- With many labels, pixel error and physics part ways. With 2,048 labelled samples, although the data-driven approach achieves the lowest pixel-wise error, evaluation of the governing PDE residual using a Laplacian finite-difference stencil reveals that the model primarily learns an image-to-image mapping rather than the underlying physics [Medvedev et al. 2026, Section 5 Results and Discussion, ‘Interpolation Performance’].

The paper gives these results as curves and crossing points. The text gives no table of errors for them. Its training-time table reports 0 h 37 min against 1 h 1 min [Medvedev et al. 2026, Table 1] for fine-tuning Poseidon-T against training an FNO of the same size from scratch, at 4,096 labelled samples. A Helmholtz problem is added in an appendix as a second equation.

### Unseen equation families with no labels: PI-MFM

Zhu et al. pretrain a physics-informed multimodal model on 10 families of 1D time-dependent PDEs, and the remaining 3 PDE families (Diff-Bi, Burgers, and Wave) are reserved for downstream tasks [Zhu et al. 2025a, Section 2.1 PDE families]. They adapt the pretrained model without any labeled input-output pairs, to each unseen PDE family (Burgers, Wave, Diff-Bi) separately using only the PDE, IC, and IC′ losses [Zhu et al. 2025a, Section 4.5 Downstream task: Solving unseen PDE families by zero-shot physics-informed fi…], on 50,000 unlabeled inputs only [Zhu et al. 2025a, Section 4.5 Downstream task: Solving unseen PDE families by zero-shot physics-informed fi…]. The fine-tuned model reaches about $1\%$ $L^{2}$ relative error, whereas the training from-scratch baseline converges slowly and plateaus at several percent [Zhu et al. 2025a, Section 4.5 Downstream task: Solving unseen PDE families by zero-shot physics-informed fi…]. Before adaptation the zero-shot errors were large, and for the Wave family they are close to $100\%$ . Despite such poor starting points, the physics-informed fine-tuning reduces the error quickly to below $1\%$ [Zhu et al. 2025a, Section 4.5 Downstream task: Solving unseen PDE families by zero-shot physics-informed fi…]. The adaptation used no labels. The starting model did: it was pretrained with 100 labelled pairs per family.

### Label-free transfer across physics: waveguides

Herle et al. train Poseidon-L on optical waveguide modes under Maxwell constraints, without electromagnetic solver labels [Herle et al. 2026, Abstract], once from fluid-pretrained and once from random weights. Field errors were 14.3% and 20.5% with pretraining, compared with 32.4% and 30.4% for the matched random starts [Herle et al. 2026, Abstract]. The two numbers per arm are two seeds, so the comparison is between pairs of runs. A compact U-Net trained under the same update budget qualifies the result: one U-Net seed had a lower mean field error with far fewer parameters, but a higher mean index error, and the authors consider neither model nor computational superiority established [Herle et al. 2026, Section 4 Discussion and conclusion].

### Residual adaptation of adapters: UPAO

Song et al. combine regimes 3 and 4: the pretrained backbone remains frozen while low-rank adaptation (LoRA) modules are optimised under this objective [Song et al. 2026, Section 1 Introduction], the objective being a PDE residual and a boundary term. On the same 182M backbone, UPAO’s unsupervised adaptation stays within a factor of 2.5 on seven of the eight 2D benchmarks [Song et al. 2026, Section 4.2 Main Results] of supervised LoRA fine-tuning. Without pretraining the same objective does far worse: on the 2D Taylor–Green vortex the variance-normalised root-mean-square error (VRMSE) after unsupervised adaptation is 0.0060 [Song et al. 2026, Table 3], against 0.3920 [Song et al. 2026, Table 3] for full training under the same objective from random weights.

#### Comparisons behind UPAO’s headline factor (research level)

The paper’s headline factor changes the backbone and the adapter together: the full UPAO framework reduces VRMSE by a geometric-mean factor of 9.9 against PDE-Transformer with standard LoRA under the same unsupervised objective [Song et al. 2026, Section 4.2 Main Results]. The comparison on one backbone isolates the adapter: the paper’s adapter, NSLoRA, lowers VRMSE on all eight 2D benchmarks by about 4% on average against standard LoRA on the same backbone [Song et al. 2026, Section 4.3 Ablation Studies]. On the same backbone, then, the form of the low-rank update is worth about 4%; the rest of the 9.9-fold factor comes with the change of backbone (our reading). The 9.9 does not show that standard low-rank updates fail.

#### Conditioning of the residual loss (research level)

A residual loss inherits the ill-conditioning of pn3 §1: for a second-order elliptic operator discretised at mesh size $h$, the condition number of the loss’s Hessian grows like $h^{-4}$. Wen et al.’s preconditioned loss reduces physics-induced ill-conditioning from $\mathcal{O}(h^{-4})$ to $\mathcal{O}(1)$ for elliptic problems [Wen et al. 2026, Section 1.1 Main Contributions] and, since no labels are needed, samples can moreover be drawn afresh at every step [Wen et al. 2026, Section 1.1 Main Contributions]. pn3 §6 teaches the method. It trains neural operators from initialisation. None of the papers read here applies it to fine-tuning a pretrained model, so whether it speeds up PIFT is an open question (§10).

### The anchor and the toy

The anchor uses no residual. Every method is trained on labelled CFD fields with the Sobolev-norm loss, which penalizes discrepancies in both the field values and their gradients [Elhadidy et al. 2026, Section 2.3 Neural Operator Baseline Training], and each new task supplies 8 labelled simulations. A residual route would need the 3D velocity and concentration fields that the Navier–Stokes and transport equations are written in, but the input consists of five 2D concentration slices within the aneurysm and the spatial coordinates $(x,y)$ , and the output is a single 2D TAWSS projection [Elhadidy et al. 2026, Section 2.2 Dataset, ‘2.2.3 Automated Pipeline’]. Neither the input nor the output is a field on which the governing equations can be evaluated, so PIFT is out of reach for this formulation. It would need an operator that predicts the 3D flow and derives TAWSS from it.

In the toy, the “equation” is the Poiseuille law itself. Knowing it means knowing that $\tau_w$ depends on $Q$ as well as on $R$, and §4 shows that giving the model $Q$ removes the need for any update.

**Figure 2.** What a physics residual replaced, as reported. Left: for Poseidon-T on the 2D Poisson equation, hybrid physics-informed fine-tuning reached the accuracy of data-driven fine-tuning from one labelled sample, where data-driven fine-tuning needed at least 32 (labelled samples on a log axis); both points sit on one line because they mark the same, comparable accuracy, and the vertical position carries no value. Right: PI-MFM’s error on the held-out Wave family, close to 100% before adaptation and below 1% after fine-tuning with residual losses only, on a log axis; the second value is a bound, drawn at 1% with a downward arrow. *Try:* compare the two panels’ label counts: 1 and 32 on the left, 0 on the right, where the pretrained model itself used 100 labelled pairs per training family. Only reported points are drawn; neither paper’s text gives the curves’ values, so no curve is plotted.

## 3. Parameter-efficient adaptation: low-rank updates, masks, and added layers

**In short.** Instead of retraining the whole network, one can freeze it and train a small extra part for the new task. Three ways are common: add a low-rank correction to each weight matrix (LoRA), learn a mask that switches existing weights on or off (PiggyBack), or add a small new layer whose output is added to the frozen network’s (SLE-FNO). Because the original weights never change, the old task is answered exactly as before, as long as the model knows which task it is looking at. In the aneurysm study all three forgot nothing and ended within 0.004 of each other in average accuracy. Making the added layer larger helped most on the hardest tasks.

### Low-rank adaptation

LoRA freezes a pretrained weight matrix $W_0 \in \mathbb R^{d_{\text{out}}\times d_{\text{in}}}$ and learns a low-rank correction:

$$
W = W_0 + \frac{\alpha_{\text{LoRA}}}{r}\,\mathbf B\mathbf A, \qquad \mathbf B\in\mathbb R^{d_{\text{out}}\times r},\quad \mathbf A\in\mathbb R^{r\times d_{\text{in}}},
$$

where the fixed scale $\alpha_{\text{LoRA}}$ sets the size of the update, so each adapted layer trains $r(d_{\text{in}}+d_{\text{out}})$ parameters. The initialisation makes the adapted model start exactly at the pretrained one: $\mathbf A$ is initialised with random Gaussian values and $\mathbf B$ with zeros, so the update $\mathbf B\mathbf A$ is zero at the beginning of training [Hu et al. 2021a, Section 4.1 Low-Rank-Parametrized Update Matrices]. Because the update is linear, it can be merged into $W_0$ after training, introducing no inference latency compared to a fully fine-tuned model, by construction [Hu et al. 2021a, Section 1 Introduction]. For GPT-3 175B, the original paper reports that LoRA can reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times [Hu et al. 2021a, Abstract].

**Worked count (ours).** The anchor’s Fourier layers have 64 hidden channels, so the pointwise linear map of one layer is $64\times 64$, 4,096 weights. LoRA at $r = 4$ on that map trains $4(64+64) = 512$ parameters, 12.5% of it. The layer’s spectral weights, one complex number per retained mode and per pair of channels, are far more numerous, so where adapters are placed matters as much as their rank. The anchor’s LoRA rank and placement are listed in its Table 4 (Trail).

For continual learning, each task gets its own pair: each task is assigned its own low-rank parameters $(\mathbf A_{k},\mathbf B_{k})$ while sharing the frozen backbone [Elhadidy et al. 2026, Section 2.4 Continual Learning (CL) Algorithms, ‘2.4.8 Low-Rank Adaptation (LoRA)’]. Task A is served by $W_0$ alone, task $k$ by $W_0 + \frac{\alpha_{\text{LoRA}}}{r}\mathbf B_k\mathbf A_k$, so nothing learned for task $k$ can change the answer for task A.

### LoRA on PDE foundation models

Three studies of LoRA on large operators point in different directions, and their settings explain most of the difference.

- *MORPH.* Rautela et al. fine-tune their largest model with adapters: only 77M of the 480M parameters comprising LoRA adapters on attention and MLP blocks, positional encodings and layer norms are fine-tuned [Rautela et al. 2025, Section 4.2 Main results, ‘Parameter-efficient finetuning with LoRA’], and the result matches or beats a fully fine-tuned smaller model of 126M parameters. The comparison is between two model sizes. Full fine-tuning of the large model is not reported there.
- *UPAO.* On a 182M backbone, LoRA updates approximately $6.7\%$ of the total parameters [Song et al. 2026, F.2 LoRA versus Full finetuning], and the two perform comparably across datasets, and LoRA matches or exceeds full finetuning on half of them [Song et al. 2026, F.2 LoRA versus Full finetuning]. The learned updates use little of their rank: despite a nominal rank budget of $r\!=\!16$ , the stable rank of standard LoRA lies between $1.31$ and $2.20$ [Song et al. 2026, Section 4.3 Ablation Studies].
- *F-Adapter.* On large operators built by scaling FNO variants, Zhang et al. find that the widely used Low-Rank Adaptation (LoRA) yields markedly poorer performance on large operator models than Adapter tuning [Zhang et al. 2025c, Abstract] and does not benefit from increasing the ranks [Zhang et al. 2025c, Section 3.1 Empirical Comparions between Different Fine-Tuning Methods for LOMs]. Their explanation is that stacked LoRA incurs a depth-amplified lower bound on approximation error within Fourier layers [Zhang et al. 2025c, Abstract], and their remedy assigns higher-dimension modules to low-frequency components and lower-dimension modules to high-frequency components [Zhang et al. 2025c, Abstract].

On attention-based backbones (MORPH, UPAO), LoRA did about as well as the alternatives it was compared with. On Fourier-layer backbones, F-Adapter’s study found it clearly worse than adapters, while in the anchor’s FNO it matched an added layer (below). Results depend on the architecture and on where the adapter sits.

### Masks: PiggyBack

PiggyBack learns a mask $m_k$ per task over the frozen weights and uses $m_k \odot \theta_0$ for task $k$. Like LoRA, it leaves $\theta_0$ untouched. Like every method that keeps a separate part per task, it needs to know the task: mask-based methods require the task label to activate the correct mask or output head [Elhadidy et al. 2026, Section 2.6 Task-agnostic routing].

### The anchor’s added layer: SLE-FNO

The core idea of SLE-FNO is to keep the pretrained FNO backbone completely frozen and adapt to each new task by introducing a single, task-specific FNO layer [Elhadidy et al. 2026, Section 2.5 Single-Layer Extension with Fourier Neural Operator (SLE-FNO)]. With $\mathcal P$ the lifting, $f_{\text{base}}$ the stack of pretrained Fourier layers, and $\mathcal Q$ the projection, all frozen, the model for task $k$ is

$$
z_0 = \mathcal P(a), \qquad \tilde z_L = f_{\text{base}}(z_0), \qquad z_L^{(k)} = \tilde z_L + g_k(z_0), \qquad G_k(a) = \mathcal Q\big(z_L^{(k)}\big).
$$

The added layer $g_k$ is one Fourier layer that operates on the lifted representation $z_{0}$ and produces a residual feature map [Elhadidy et al. 2026, Section 2.5 Single-Layer Extension with Fourier Neural Operator (SLE-FNO)], added to the frozen backbone’s output before the frozen projection. Only $g_k$ is trained, so the gradient on every pretrained weight is zero (Elhadidy et al. 2026). Task A is served by $g_A = 0$, the pretrained model. The cost is small: the layer increases the total parameter count by only $1.5\%$ for tasks B and C, and $4.4\%$ for the more challenging task D [Elhadidy et al. 2026, Section 2.5 Single-Layer Extension with Fourier Neural Operator (SLE-FNO)]. The authors contrast this with PiggyBack’s masks over all weights and LoRA’s matrices across several layers: SLE-FNO concentrates all task-specific learning capacity into a single FNO operator acting on the lifted feature space [Elhadidy et al. 2026, Section 2.5 Single-Layer Extension with Fourier Neural Operator (SLE-FNO)].

**Cross-task scores of the added layers.** Without its own layer, the frozen backbone alone scores 0.522 [Elhadidy et al. 2026, Table 5] on task B, 0.304 [Elhadidy et al. 2026, Table 5] on C, and 0.513 [Elhadidy et al. 2026, Table 5] on D. With the wrong task’s layer the result can be worse than with none: task C with the D layer scores 0.169, below the backbone’s 0.304 [Elhadidy et al. 2026, Table 5] and 0.789 with its own, and task D with the C layer 0.014 [Elhadidy et al. 2026, Table 5], against 0.513 with no layer and 0.830 with its own. Each layer corrects the backbone for its own task only, which is why routing matters (§4).

**Capacity.** The authors vary the size of the added layer: the Small configuration uses $h_{c}=6$ with modes $(4,4)$ (2,032 parameters), the Medium configuration uses $h_{c}=12$ with modes $(8,8)$ (20,200 parameters), and the Large configuration uses $h_{c}=24$ with modes $(32,32)$ (1,183,408 parameters) [Elhadidy et al. 2026, A.7 Ablation Study on SLE Layer Size], about 0.08%, 0.84%, and 49.1% of the backbone. The final accuracies on B, C, and D are 0.875, 0.652, and 0.759 (Small), 0.887, 0.766, and 0.801 (Medium), and 0.905, 0.748, and 0.841 (Large) [Elhadidy et al. 2026, Table 7]: larger layers help, particularly for more complex tasks such as C and D [Elhadidy et al. 2026, A.7 Ablation Study on SLE Layer Size]. On C the Large layer is slightly below the Medium one, inside the spread.

**Comparison with LoRA and PiggyBack.** After all four stages, the three architecture methods end at 0.876 (SLE-FNO), 0.875 (LoRA), and 0.872 (PiggyBack), and PiggyBack, LoRA, and SLE-FNO demonstrate zero forgetting, with nearly identical final average accuracies [Elhadidy et al. 2026, Section 3.4 Stage 4: Fine-Tuning on Task D]. The authors argue that LoRA can suffer when task-specific adaptations are not well captured by a low-rank approximation, leading to reduced expressivity in complex distribution shifts [Elhadidy et al. 2026, Section 3.2 Stage 2: Fine-Tuning on Task B]. The results reported do not separate the three methods (§7).

### Adapters with physical structure

Hassan et al.’s physics adapter for coastal flood models predicts peak water level through a differentiable wet/dry response that compares terrain elevation against a learned water level, and blends this physics-structured prediction with a data-driven branch through a learned gate [Hassan et al. 2026, Abstract]. It carries physical structure in its architecture, not in its loss: PA imposes no PDE-residual or conservation losses [Hassan et al. 2026, Abstract]. Added to 12 backbones and given $K = 3$ target-region simulations, the PA lowers RMSE by 22.87% for full fine-tuning, 15.39% for PEFT, and 11.51% for head-only adaptation [Hassan et al. 2026, Section 5.2 Few-Shot Transfer, ‘Where the gain comes from’], and training the adapter alone has a lower RMSE than full fine-tuning without the PA at every $K\geq 1$ [Hassan et al. 2026, Section 5.2 Few-Shot Transfer, ‘Regimes with the PA’]. With no target data the order reverses: the raw source models transfer better than the PA source models (RMSE of about 0.674 m against 0.856 m) [Hassan et al. 2026, Section 5.2 Few-Shot Transfer, ‘Zero-shot behavior’]. The authors suggest that the learned reference water level is fitted to the source region [Hassan et al. 2026, Section 5.2 Few-Shot Transfer, ‘Zero-shot behavior’]. A physical adapter carries assumptions about the source setting, and one labelled target case was enough to correct them.

### The toy: a task-specific added weight

The toy’s version of SLE-FNO freezes the pretrained slope and adds one weight per task:

$$
\ln(\tau_w/\tau_{w,0}) = (w_0 + \delta_k)\,x, \qquad w_0 = -3 \ \text{frozen}, \quad \delta_A = 0, \quad \delta_B = +1 .
$$

This is the one-parameter version of $z_L^{(k)} = \tilde z_L + g_k(z_0)$. Task A is answered by $w_0$ alone and stays exact; task B by $w_0 + \delta_B = -2$, also exact. One measured wall shear value of task B at any radius $R \ne R_0$ fixes $\delta_B$: at $R = 2R_0$, $\tau_w/\tau_{w,0} = 1/4$, so $\delta_B = \ln(1/4)/\ln 2 + 3 = 1$. A single label suffices here only because the added part has one degree of freedom and the task family is exactly one-dimensional. The anchor’s 8 labels per task train a layer of tens of thousands of parameters.

**Figure 3.** An added task-specific part on a frozen backbone. Left: SLE-FNO, with the lifting, backbone, and projection frozen (grey) and one trained layer $g_k$ per task (teal) whose output is added to the backbone’s. Centre: the anchor’s capacity ablation, final accuracy on tasks B (solid), C (dashed), and D (dotted) against the added layer’s parameters on a log axis (the paper’s Table 7, filled markers), all teal because each curve is a trained added layer; hollow markers place the main configuration at its stated 1.5% and 4.4% of the 2.41M backbone (our approximate position). Right: the toy, $\ln(\tau_w/\tau_{w,0})$ against radius for tasks A (slope $-3$) and B (slope $-2$, dashed), the frozen model (grey dotted), and the task-B branch $-3+\delta_B$ (teal). At the default $\delta_B = 1$ the branch is exact on B and task A keeps accuracy 1.000. *Try:* move $\delta_B$ and watch the error on B; task A never changes, because its weight is frozen. The toy’s single radius-only input is a simplification; the anchor’s inputs are 2D concentration fields.

## 4. Adaptation without weight updates: conditioning, routing, and data consistency

**In short.** A model can meet a new setting without any retraining in two ways. It can be told what the setting is, as an extra input: the flow rate, the scanner’s field strength, the sampling pattern. If the variable that distinguishes the settings is an input, one set of weights serves all of them. Or, when the physics of the measurement is known, the model’s output can be corrected after each step so that it agrees with the data actually acquired for this case. A cardiac MRI model did both and was the best of the methods compared at four hospitals it had never seen, without any retraining. Its margin over the same model without text shows what the text adds, while the data-consistency step was shared by all the learned models it was compared with. The aneurysm model gets no such variable, so it must first guess which task a new input belongs to before choosing its added layer. It guessed right for 456 of 460 test samples.

### Conditioning: the setting as an input

If $G$ takes a description $c$ of the setting as an input, $G(a, c)$, then a new setting is a new value of $c$, not a new set of weights. This works when the settings seen in training span the new one and $c$ carries the variable that distinguishes them.

**The toy, conditioned.** Give the predictor the flow rate as a second input, $x_Q = \ln(Q/Q_0)$. The model $\ln(\tau_w/\tau_{w,0}) = x_Q - 3x$ is the Poiseuille law of the Background written in logarithms, exact for task A ($x_Q = 0$) and for task B ($x_Q = x$, since $Q \propto R$), with no weight per task and no rule for choosing one. Without $x_Q$, one shared slope must serve both tasks, and §5 shows that no choice of it is exact for both. Once the flow rate, the variable that distinguishes the two regimes, is an input, one model serves both.

The anchor’s inputs carry the flow only implicitly, through the transport of contrast in the five concentration slices, and the geometry not at all except through the shape of the fields. Its tasks differ in geometry and inflow at once. Whatever distinguishes them must be inferred from the inputs.

### Routing: inferring the task

Methods that keep a separate part per task need the task’s identity. The anchor’s main comparison supplies it: in the main results the task identity is assumed known at inference time, for a fair comparison with baseline methods that make the same assumption [Elhadidy et al. 2026, Section 2.8 SLE-FNO Routing]. For deployment it adds a router built from kernel PCA (KPCA): during training for each task $t$ , a KPCA model is fit on the task’s input data to capture its distribution [Elhadidy et al. 2026, Section 2.8 SLE-FNO Routing]. A new input is reconstructed by every task’s KPCA model and sent to the task with the smallest reconstruction error. If even the smallest error exceeds a threshold $q_{\text{OOD}}$, calibrated as a percentile of the training sample reconstruction error distribution [Elhadidy et al. 2026, Section 2.8 SLE-FNO Routing], the input is considered out-of-distribution with respect to all known tasks. In this case, a new SLE-FNO branch is allocated and fine-tuned on the new task [Elhadidy et al. 2026, Section 2.8 SLE-FNO Routing].

At stage D the router chooses among four tasks. Over 10 runs, the classifier achieves an overall mean accuracy of 99.1% with 456 correctly classified samples out of 460. The observed performance ranges from 97.8% to 100.0% [Elhadidy et al. 2026, A.4 KPCA-Based Classification: Cross-Validation Results]. The errors are concentrated: Group D reaches $80\%$ routing accuracy at stage D, where all four misrouted samples (across all 10 runs) are assigned to group A [Elhadidy et al. 2026, A.6 End-to-End Inference], and a misrouted sample is forwarded along the main backbone without any task-specific correction [Elhadidy et al. 2026, A.6 End-to-End Inference]. With routing, D’s accuracy falls from 0.830 to 0.778, and the stage-D average to 0.863 [Elhadidy et al. 2026, Table 6]. Task D has 20 test samples over the ten runs, so four errors cost it a fifth of its routing.

Two further results bound the router. Averaging the outputs of all branches instead of routing gives 0.240 [Elhadidy et al. 2026, Table 5] on D. And when the threshold is set so that every unseen input is rejected, enforcing 100% OOD detection leads to only an approximately 7% reduction in routing accuracy [Elhadidy et al. 2026, Section 2.8 SLE-FNO Routing], a result shown in a supplementary figure (Trail).

### Conditioning by text: CardioMM

CardioMM describes each scan in two short texts, its metadata (modality, field strength) and its undersampling (pattern, acceleration). The text encoder is frozen to keep its broad semantic knowledge, and two learnable projection heads are added for the metadata and undersampling texts [Wang et al. 2025c, CardioMM is a CMR reconstruction foundation model], and text information is injected only into the image decoder, allowing the image encoder to remain domain-agnostic [Wang et al. 2025c, CardioMM is a CMR reconstruction foundation model]. Two routes carry the text into the network:

- A metadata adapter, in which the decoder’s feature is modulated by an affine transformation, scaled by a weight computed from the metadata, and passed through a channel attention block [Wang et al. 2025c, Section 2.3.1 Metadata adapter].
- An undersampling prompter that mixes learned prompts, three prompt components, one for each of three widely used undersampling patterns [Wang et al. 2025c, Section 2.3.2 Undersampling prompter].

For a combination not seen in training, the authors report that the text embedding places it near related ones, and when presented with unseen configurations, CardioMM can retrieve and extrapolate meaningful conditioning from neighboring regions in this semantic manifold [Wang et al. 2025c, Section 2.5 The tSNE visualization of text representations]. The ablation measures what the text adds on internal test data, against CardioSM, the same network without text. The structural similarity index (SSIM) is reported in per cent, so its gains are percentage points: CardioSM with the undersampling text (+UT) gains +0.13 dB in PSNR and +0.08 in SSIM, while CardioSM with the metadata text (+MT) gains more, +0.31 dB and +0.23 [Wang et al. 2025c, Ablation study], and the full model with both achieves the best overall performance (+0.68 dB and +0.56) [Wang et al. 2025c, Ablation study]. PSNR is in decibels, and 0.68 dB is a 14.5% reduction in mean squared error (our conversion, $1 - 10^{-0.068}$).

The strongest baseline, PromptMR, also conditions by prompts, in its case learned rather than written: it is a prompt-based learning approach, PromptMR, for all-in-one MRI reconstruction from different views, contrasts, adjacent types, and acceleration factors [Xin et al. 2023, Abstract]. CardioMM’s own text-unaware variant, CardioSM, isolates the text. Data consistency is not isolated by these comparisons: PromptMR has the unrolled UNet-like architecture with data consistency and coil sensitivity estimation modules [Wang et al. 2025c, Compared methods], and the smaller baseline DCUNet extends a 3-level UNet architecture by incorporating data consistency and coil sensitivity estimation modules [Wang et al. 2025c, Compared methods].

### Data consistency: the measurements through the forward operator

Conditioning tells the model *what kind* of scan it sees. Data consistency uses the scan itself. Each of CardioMM’s 10 unrolled phases alternates a de-aliasing network with a step in which each output is ensured to align with the acquired k-space data following the imaging physics (e.g., undersampling pattern and Fourier transform) [Wang et al. 2025c, Section 2.4 Physics-informed data consistency module]. Written per k-space point, with $\hat y$ the network’s current estimate in k-space, $y$ the measurement, and $\lambda_{\text{dc}}$ a trainable weight, the step returns

$$
y_{\text{dc}} = \begin{cases} \dfrac{\lambda_{\text{dc}}\,y + \hat y}{1 + \lambda_{\text{dc}}} & \text{at acquired points,}\\[2mm] \hat y & \text{elsewhere.}\end{cases}
$$

This form is ours, reconstructed from the description, because the paper’s equation did not survive text extraction: at the acquired positions, the data points should maintain a trade-off with y, while the update of the non-acquired data points depends entirely on the network results [Wang et al. 2025c, Section 2.4 Physics-informed data consistency module], with the weight set as a trainable parameter initialized to 1 [Wang et al. 2025c, Section 2.4 Physics-informed data consistency module].

The step is built from the forward operator $\mathcal M$ of the scan being reconstructed, which maps an image to its measurements, $y = \mathcal M(\text{image})$ plus noise: the coil maps, the Fourier transform, and the sampling mask. The mask and the Fourier transform are known exactly for every scan, so a new sampling pattern or acceleration changes the step with no retraining. The coil maps are computed by a sensitivity estimation module [Wang et al. 2025c, Section 2.3 Text-aware image de-aliasing module] from the autocalibration signal, the fully sampled centre of k-space, and that module shares the network architecture [Wang et al. 2025c, Section 2.3 Text-aware image de-aliasing module] of the de-aliasing network, so this part of the operator is learned. The contrast with the anchor holds for the known parts: a scanner’s mask and Fourier transform can be enforced exactly, while the map from concentration slices to TAWSS has no forward operator to enforce.

**Results.** All models were directly tested in a zero-shot setting without any further re-training or fine-tuning, to reflect practical deployment scenarios [Wang et al. 2025c, Generalization capability across external centers]. At the four external centres CardioMM had the highest PSNR at each: 38.87 [Wang et al. 2025c, Supplementary Note 4. More results of generalization capability across external centers] dB at the first, 36.09 [Wang et al. 2025c, Supplementary Note 4. More results of generalization capability across external centers] and 34.55 [Wang et al. 2025c, Supplementary Note 4. More results of generalization capability across external centers] dB at the next two, and 32.28 dB at the European centre against 31.71 dB for PromptMR and 32.00 dB for CardioSM [Wang et al. 2025c, Supplementary Note 4. More results of generalization capability across external centers]. The margins over PromptMR are 0.57 to 1.29 dB and over CardioSM 0.28 to 0.63 dB (our differences). At the two field strengths held out from training, for the 0.55T system, CardioMM reaches the average PSNR of 36.40 dB [Wang et al. 2025c, Generalization capability across external field strengths] and for the 5.0T system, it provides the average PSNR of 38.91 dB [Wang et al. 2025c, Generalization capability across external field strengths].

Downstream, the left ventricular ejection fraction measured on CardioMM’s images agrees with the reference with PCC of 0.9767 and mean difference of 0.58% (95% LoA: -6.46% to 7.62%) at 8× acceleration [Wang et al. 2025c, Clinical applicability of automated imaging phenotyping for diagnostic support], where the conventional method gives PCC of 0.6018 [Wang et al. 2025c, Clinical applicability of automated imaging phenotyping for diagnostic support]. In the reader study the overall image quality scores are 4.40 (4.34 to 4.46) and 4.43 (4.37 to 4.49) [Wang et al. 2025c, Supplementary Table 9 \| Reader study across seven centers, using three undersampling patt…] for PromptMR and CardioMM, with overlapping intervals.

**Limits.** At the European centre the UKSK center provided only magnitude images without raw k-space, so the authors synthesised the corresponding multi-coil k-space [Wang et al. 2025c, Database preparation], so data consistency there is tested against synthetic measurements. Undersampling was implemented by retrospectively applying binary masks to fully sampled k-space references [Wang et al. 2025c, Database preparation], and the authors state that their analyses were retrospective, and that prospective deployment within real-time clinical workflows is required [Wang et al. 2025c, Discussion and conclusion]. No fine-tuning, few-label adaptation, or forgetting is tested.

### In-context prompting

In-context operator learning, covered in fm1, is the extreme of this route: examples of the new setting are given as input, and the weights never change.

**Figure 4.** Adaptation without weight updates. Left: the toy with and without the flow rate as an input. With $x_Q = \ln(Q/Q_0)$ (default), the conditioned model (teal) lies on both tasks’ true lines (slate; B dashed); without it, one shared slope can only sit between them (drawn at $w = -2.5$). Centre: the anchor’s routing at stage D as counts over 10 runs, true task down and assigned task across; 456 of 460 samples are on the diagonal (teal) and the 4 errors are D samples sent to A (magenta). Right: CardioMM’s zero-shot PSNR (teal dots) at the four external centres against PromptMR and its text-unaware variant CardioSM (grey dots), on an axis from 30 to 40 dB; no model was retrained at these centres. *Try:* switch the flow-rate input off and read the errors of the shared slope. The routing counts assume 40 test samples per run for task A and 2 for each of B, C, and D, as in the anchor’s data split.

## 5. Forgetting, replay, and joint training

**In short.** When all the weights of a model are retrained on a new task, it usually gets worse at the old ones. In the aneurysm study, plain retraining through three new tasks lost more than half of the accuracy it had on earlier tasks. Keeping a small store of old examples and mixing them into training, called replay, cut the average loss of accuracy on earlier tasks from 0.54 to under 0.09. In a 1.3-billion-parameter fluid model adapted first to simulated and then to measured flow, mixing back just 1% of the simulated data recovered most of what the second step lost on the simulated task, in a single run per setting. But replay needs the old data to be kept, which privacy rules in hospitals can forbid, and a model with too little room cannot hold both tasks at once, as the toy shows. Training on old and new data together from the start did better on balanced metrics, which weight both data sources equally, than training on them in sequence in every setting one study tested, with models trained from scratch.

### Measuring forgetting

The anchor reports an accuracy instead of an error: $\mathrm{Acc} = \exp(-\alpha\,\varepsilon/L_{\max})$, where $\varepsilon$ is the relative $\ell_2$ error of the predicted TAWSS map (the norm of the difference between predicted and true map, divided by the norm of the true map), $L_{\max}$ is the maximum expected value of the relative error used for normalization [Elhadidy et al. 2026, Section 2.10 Error Metrics], and $\alpha$ is fixed to $\alpha=3$ for all methods and training stages [Elhadidy et al. 2026, Section 2.10 Error Metrics] and $L_{\max}$ is set to 5 [Elhadidy et al. 2026, Section 2.10 Error Metrics], which gives the rate 0.6 that we use throughout ($\alpha/L_{\max}$). The Sobolev loss of §2, which also penalises gradients, is used only for training: the models were trained with a Sobolev norm, while accuracy is reported with the relative $\ell_{2}$ error [Elhadidy et al. 2026, Section 4 Discussion]. The relative $\ell_{2}$ error is reported in Supplementary Material Table S1 and an accuracy-based metric is used in the results [Elhadidy et al. 2026, Section 2.10 Error Metrics]. Inverting, $\varepsilon = -\tfrac53\ln\mathrm{Acc}$ (ours): accuracy 0.985 corresponds to an error of about 2.5%, 0.875 to 22%, 0.663 to 69%, and 0.522 to 108%.

Let $R_{i,j}$ denote the accuracy on task $j$ after completing training on task $i$ [Elhadidy et al. 2026, Section 2.10 Error Metrics]. Two summaries follow:

$$
\mathrm{AA}_i = \frac1i\sum_{j\le i} R_{i,j}, \qquad F_i^{(j)} = \max_{j\le k\le i} R_{k,j} - R_{i,j}, \qquad F_i = \frac{1}{i-1}\sum_{j<i} F_i^{(j)} .
$$

The average accuracy $\mathrm{AA}_i$ measures the mean performance across all tasks learned up to the current training stage [Elhadidy et al. 2026, Section 2.10 Error Metrics, ‘Average Accuracy (AA)’]. In the forgetting $F_i^{(j)}$, the operator $\max(\cdot)$ therefore captures the best observed accuracy achieved on task $j$ over all training stages up to $i$ [Elhadidy et al. 2026, Section 2.10 Error Metrics, ‘Forgetting Measure (F)’], and the mean forgetting $F_i$ is obtained by averaging the task-wise forgetting values across all previously learned tasks [Elhadidy et al. 2026, Section 2.10 Error Metrics, ‘Forgetting Measure (F)’]. The paper computes these per run and then averages, so recomputing $F$ from the mean accuracies in Table 2 does not reproduce Table 3. We quote Table 3 throughout.

### The anchor, stage by stage

All runs use five distinct data splits and two random seeds, resulting in ten runs per method [Elhadidy et al. 2026, Section 2.9 Training Protocol].

**After task B.** Naive fine-tuning forgets 0.322 of task A (§1). The regularisers reduce this: their forgetting values for task A are 0.176 (EWC) and 0.227 (LwF) [Elhadidy et al. 2026, Section 3.2 Stage 2: Fine-Tuning on Task B]. Gradient projection does better: OGD achieves 0.149 forgetting, while GEM performs even better with 0.069 forgetting [Elhadidy et al. 2026, Section 3.2 Stage 2: Fine-Tuning on Task B]. The two replay methods reach 0.086 and 0.090 [Elhadidy et al. 2026, Section 3.2 Stage 2: Fine-Tuning on Task B], and the three architecture methods reach zero.

**After task C.** Naive fine-tuning (baseline) achieves the highest accuracy on the new task (0.794) but also exhibits the largest mean forgetting (0.268) [Elhadidy et al. 2026, Section 3.3 Stage 3: Fine-Tuning on Task C], while both replay methods maintain strong retention, with mean forgetting values of 0.106 (Reservoir) and 0.102 (K-means) [Elhadidy et al. 2026, Section 3.3 Stage 3: Fine-Tuning on Task C].

**After task D.** The baseline achieves an accuracy of 0.864, representing the highest accuracy on task D, but also suffers from the worst forgetting, with a final mean forgetting score of 0.542 [Elhadidy et al. 2026, Section 3.4 Stage 4: Fine-Tuning on Task D]. Its final row is 0.572, 0.265, 0.192, and 0.864 on tasks A to D, an average of 0.473 [Elhadidy et al. 2026, Table 2]: task C, learned at 0.794, ends at 0.192, an error of about 275% (ours). The other methods end at final average accuracies of 0.813 (Reservoir Replay), 0.824 (K-means Replay), and 0.771 (EWC). Their corresponding final mean forgetting measures are 0.114 (EWC), 0.086 (Reservoir), and 0.077 (K-means Replay) [Elhadidy et al. 2026, Section 3.4 Stage 4: Fine-Tuning on Task D]. LwF performs poorly at this stage, dropping to a final average accuracy of only 0.565 [Elhadidy et al. 2026, Section 3.4 Stage 4: Fine-Tuning on Task D] with mean forgetting 0.398, and OGD achieves a final accuracy of 0.553 with mean forgetting of 0.429, while GEM achieves improved 0.630 average accuracy and 0.314 mean forgetting [Elhadidy et al. 2026, Section 3.4 Stage 4: Fine-Tuning on Task D].

The new task’s accuracy runs the other way. The second best new-task accuracy is achieved by Replay Reservoir with 0.862, only marginally lower than the baseline. The lowest accuracy among methods is obtained by EWC at 0.785 [Elhadidy et al. 2026, Section 3.4 Stage 4: Fine-Tuning on Task D]. The architecture methods (0.830 to 0.838 on D) pay about 0.03 on the newest task for zero forgetting.

**A recovery under EWC.** EWC’s accuracy on old tasks rises at the last stage, from 0.736 and 0.763 on A and B after stage C to 0.756 and 0.794 after stage D [Elhadidy et al. 2026, Table 2]. The authors read this as a partial recovery of performance on tasks A and B when progressing from stage 2 (fine-tune on task C) to stage 3 (fine-tune on task D) [Elhadidy et al. 2026, Section 4 Discussion], numbering stages from zero, unlike the results section. Task D may share features with A and B. The rise is within one to two standard deviations.

### What replay stores and what it costs

In the anchor, approximately $10\%$ of the data is stored (16 samples for Task A) [Elhadidy et al. 2026, Section 2.4 Continual Learning (CL) Algorithms, ‘2.4.4 Replay-Based’], and for B and C, where 10% is less than one sample, one representative sample per task is stored [Elhadidy et al. 2026, Section 2.4 Continual Learning (CL) Algorithms, ‘2.4.4 Replay-Based’]. Each data sample occupies approximately 132.03 KB when stored in float32 precision [Elhadidy et al. 2026, Section 2.4 Continual Learning (CL) Algorithms, ‘2.4.4 Replay-Based’], reaching a peak memory usage of only 2.32 MB (18 samples in total) [Elhadidy et al. 2026, Section 2.4 Continual Learning (CL) Algorithms, ‘2.4.4 Replay-Based’]. The memory is small; the obstacle is that data must be kept at all: replay-based methods continue to perform strongly but remain impractical for many medical settings due to privacy and storage requirements [Elhadidy et al. 2026, Section 4 Discussion]. Storing a patient’s simulation or image to protect a model against forgetting is a data-governance decision, a topic planned for pc9.

### Forgetting at foundation-model scale: Walrus

Mian et al. study catastrophic forgetting in Walrus-1.3B, a scientific foundation model for continuum dynamics, over the course of a two-stage sim-to-real adaptation: first finetuning on simulated flow around a cylinder and then adapting to experimental data of the same system [Mian et al. 2026, Abstract]. The cylinder dataset consists of 92 paired real and simulated trajectories of 3990 steps indexed by Reynolds numbers ranging from 1800–12000 [Mian et al. 2026, Section 2 Sim-to-Real Adaptation, ‘Cylinder Flow Dataset’], with the real trajectories measured by particle image velocimetry (PIV). Walrus normalises its inputs by root-mean-square statistics: under samplewise normalization (SW), the model receives an input context which is normalized by its own RMS statistics for each step [Mian et al. 2026, Section 2 Sim-to-Real Adaptation, ‘Normalization’], whereas in global normalization (GN), the model sees data normalized by RMS statistics across the whole dataset [Mian et al. 2026, Section 2 Sim-to-Real Adaptation, ‘Normalization’].

**Phase I, simulation.** Forgetting is fast and uneven. Within the first five epochs of Phase I fine-tuning, acoustic scattering datasets exhibit mean NRMSE (normalized RMSE) ratios of $\times$ 4.6–14.6 [Mian et al. 2026, Section 3 Catastrophic Forgetting & Replay, ‘Catastrophic forgetting is rapid and dataset…], and by epoch 20 the wave and geophysics datasets have collapsed catastrophically (Helmholtz $\times$ 34.9, Planet SWE $\times$ 28.5), while MHD barely moves ( $\times$ 1.07) [Mian et al. 2026, Section 3 Catastrophic Forgetting & Replay, ‘Catastrophic forgetting is rapid and dataset…]. Ratios mislead when the starting error is tiny: Helmholtz and Planet SWE post large ratios only because their pretrained errors were near zero [Mian et al. 2026, Section 3 Catastrophic Forgetting & Replay, ‘Catastrophic forgetting is rapid and dataset…]. Two quantities computed on the pretrained model before any fine-tuning, the persistence of each dataset and a representational similarity (CKA) to the target, together account for $82\%$ of the variance in absolute degradation across the ten datasets [Mian et al. 2026, Section 3 Catastrophic Forgetting & Replay, ‘Predicting forgetting before finetuning’], the adjusted value of a regression on ten points.

**Phase II, real data with replay.** Without replay, Phase II GN $\rightarrow$ GN training raises rollout NRMSE from the Phase I baseline of 0.045 to 0.377, an $8\times$ degradation. At just 1% simulated replay, NRMSE falls to below 0.13 [Mian et al. 2026, Section 3 Catastrophic Forgetting & Replay, ‘Sim replay provides an efficient remedy’], recovering more than 65% of the lost rollout performance [Mian et al. 2026, Section 3 Catastrophic Forgetting & Replay, ‘Sim replay provides an efficient remedy’], and above 60% replay the model even surpasses the pure sim finetuning baseline [Mian et al. 2026, Section 3 Catastrophic Forgetting & Replay, ‘Sim replay provides an efficient remedy’]. The replay mixes in the Phase I cylinder simulations, so what it recovers is the Phase I task: the authors’ replay experiments interleave cylinder simulation rather than Well data, addressing retention of the Phase I task rather than of the full pretraining corpus [Mian et al. 2026, Appendix A Limitations]. The sweep cost roughly 3,300 GPU-hours across 150 training jobs [Mian et al. 2026, C.3 Phase II: PIV Data Finetuning, ‘Compute’], and the authors state that it covers a single scientific foundation model (Walrus, 1.3B) adapted to a single physical scenario (cylinder flow), with one seed per configuration, so degradation values carry no error bars [Mian et al. 2026, Appendix A Limitations].

**Normalisation and a shortcut.** Walrus’s native normalisation is samplewise. On the real data, after 40 epochs of PIV training, the SW model’s rollout predictions collapse to a near-static field [Mian et al. 2026, Section 2 Sim-to-Real Adaptation, ‘Samplewise normalization can cause frozen rollouts’], and the persistent zero-delta prediction learned under samplewise finetuning is a shortcut [Mian et al. 2026, Section 2 Sim-to-Real Adaptation, ‘Samplewise normalization can cause frozen rollouts’]. Replacing Walrus’s native samplewise normalization with global normalization (GN) before real-data finetuning is necessary for effective sim-to-real transfer [Mian et al. 2026, Section 2 Sim-to-Real Adaptation, ‘Normalization strategy determines Phase II success’], reaching a 60-step rollout VRMSE (variance-scaled RMSE) of 0.318 on the validation set [Mian et al. 2026, Section 2 Sim-to-Real Adaptation, ‘Normalization strategy determines Phase II success’]. A failed adaptation can be a preprocessing mismatch. It is worth ruling that out before attributing it to forgetting.

**Other routes, briefly.** PhysGuard protects pretraining by projection, not replay: it uses the empirical Fisher Information Matrix computed on simulation data to identify physics-critical parameter directions, then restricts fine-tuning updates to directions that do not interfere with them [Zhou et al. 2026c, Abstract], and, under severe domain shift, reduces low-frequency error by up to 32% compared to standard fine-tuning [Zhou et al. 2026c, Abstract]. Mukhopadhyay et al. finetune Walrus, a foundation model for continuum dynamics, on three or fewer DNS realizations [Mukhopadhyay et al. 2026, Abstract] of the Rayleigh–Taylor instability, and applied zero-shot to laboratory data the model enters the observed growth band, having never seen a single experimental sample [Mukhopadhyay et al. 2026, Abstract]. For physics-informed operators, Wang et al. replay a few past inputs through a distillation constraint and adapt with LoRA, a method that is fully physics-informed and does not require labeled data [Wang et al. 2026c, Abstract]. Tripura and Chakraborty’s NCWNO leverages a gated structure that employs local wavelet experts [Tripura and Chakraborty 2023, Abstract] and reports robustness against catastrophic forgetting [Tripura and Chakraborty 2023, Abstract].

### Joint training instead of a sequence

If old and new data may both be kept, they can be trained on together. On real and simulated fluid data, Rautela et al. compare Simulation only, Experiment only, Sim $\rightarrow$ Exp, and Joint training [Rautela et al. 2026, Abstract]. Joint achieves the lowest bRMSE, bRelL2, and bfRMSE in all eight fluid dataset–model settings, giving 24/24 wins across the three balanced metrics. Relative to the best non-joint protocol in each row, Joint reduces bRMSE by 39.0–58.4%, with a mean improvement of 49.1% [Rautela et al. 2026, Section 5.1 Joint training gives the best balanced dual-domain performance], where the balanced metrics weight the simulated and experimental domains equally. Sequential fine-tuning tends to specialize more strongly to experimental data at the cost of simulation-domain forgetting [Rautela et al. 2026, Abstract]. All four protocols train MORPH from scratch (no pretrained weights) at two capacities: 17.5M and 48.2M [Rautela et al. 2026, Section 4 Experimental Setup, ‘Architecture’], so the study compares orders of training, not ways of adapting a pretrained foundation model. The two domains are mixed at a fixed 1:1 ratio throughout training: one simulation mini-batch and one experimental mini-batch contribute to each optimizer update [Rautela et al. 2026, Section 1 Introduction].

### The toy: replay with one weight

Replay with weight $\gamma$ minimises $(1-\gamma)\,L_B + \gamma\,L_A$. With squared error in $\ln\tau_w$ and $x$ uniform, the two losses are $(w+2)^2$ and $(w+3)^2$ times the same constant, so the minimiser is $w = -2-\gamma$ (ours).

| Replay weight $\gamma$ | Slope $w$ | Error on B | Error on A | Accuracy on B | Accuracy on A | Average |
|:---|:---|---:|---:|---:|---:|---:|
| 0 (naive fine-tuning) | $-2$ | 0% | 41.8% | 1.000 | 0.778 | 0.889 |
| 0.1 | $-2.1$ | 5.2% | 38.6% | 0.969 | 0.793 | 0.881 |
| 0.25 | $-2.25$ | 13.6% | 33.5% | 0.922 | 0.818 | 0.870 |
| 0.5 | $-2.5$ | 29.3% | 23.9% | 0.839 | 0.866 | 0.853 |
| 1 (no update) | $-3$ | 68.3% | 0% | 0.664 | 1.000 | 0.832 |

Naive fine-tuning forgets $1 - 0.778 = 0.222$ of task A. Replay moves accuracy from B to A, and in this toy never raises the average above naive fine-tuning: one weight has no room for two regimes, and every choice of it is a compromise. The added weight of §3 and the conditioned model of §4 reach 1.000 on both tasks. In the anchor replay does help (0.824 against 0.473), as it does for Walrus, because a network with millions of weights has room for both tasks if it is reminded of the old one. Replay cannot fix a model whose inputs do not distinguish two tasks that need different answers.

**Figure 5.** Forgetting, measured three ways. Left: the anchor’s accuracy matrix $R_{i,j}$ (row: after training on task $i$; column: task $j$) for naive fine-tuning, K-means replay, EWC, and SLE-FNO from Table 2, shaded by accuracy from 0.15 to 1 (scale below the matrices). Naive fine-tuning’s columns fade downwards as earlier tasks are lost; SLE-FNO’s do not change. Centre: final average accuracy against mean forgetting for all ten methods after stage D, labelled by name; the three architecture methods (teal), which train an added part on a frozen backbone, sit at zero forgetting. Right: the toy’s trade-off, accuracy on A against accuracy on B as the replay weight $\gamma$ runs from 0 to 1 (grey curve), with the added-weight and conditioned models as one teal point at (1, 1). *Try:* move $\gamma$ and watch the toy’s point slide along the curve without ever reaching the corner. Each anchor cell is a mean of 10 runs, on 2 test samples per run for tasks B to D; standard deviations are omitted here, and those after stage D are given in §7.

## 6. Distillation into a compact student

**In short.** A large fine-tuned model can be expensive to run. Distillation trains a much smaller model to copy its outputs. Because the large model can produce answers for any input, it can also generate the extra training data that the small model needs. In one study a model 3,600 times smaller ran about 12 times faster per step and matched the large model on the tasks tested. The method only makes sense if the large model is already good at the new task: the student inherits its errors.

### The objective

The teacher $G_T$, already adapted to the new setting, is frozen. A student $G_{\phi_S}$ with far fewer parameters minimises $\sum_{a} \lVert G_{\phi_S}(a) - G_T(a)\rVert^2$, optionally plus the few labels there are. Since the teacher labels any input, the training set is limited by compute, not by solved examples.

### TREX: rollouts as data

For time-dependent problems, Musekamp et al. generate inputs by running the teacher. Starting from a fine-tuned teacher, TREX augments limited downstream data by generating long synthetic trajectories through teacher rollouts, optionally with periodic noise injection. This procedure samples from the teacher-induced rollout distribution without requiring explicit knowledge of the initial-condition distribution [Musekamp et al. 2026, Abstract]. The student is a tensorised FNO. Teacher and student take 269.4 ms against 22.1 ms per step and have 628.6M against 174.4K parameters [Musekamp et al. 2026, Table 1], computed for a batch size of 64 [Musekamp et al. 2026, Table 1]. That is 12 times faster and 3,600 times smaller (our ratios).

TREX matches or surpasses its teacher network across the selected low-data settings [Musekamp et al. 2026, Section 5.1 Main Results], with a different error profile over time: while the student has a larger error at the beginning, it has a more stable long-term rollout and has a slower error growth [Musekamp et al. 2026, Section 5.1 Main Results]. The authors add a condition: distillation should only be applied if the foundation model was found to generalize well to the task at hand using a held-out validation set [Musekamp et al. 2026, Section 5.1 Main Results].

### A graph foundation model at the edge

Sanduleac et al. distil a 20.1M-parameter, 12-layer GridFM teacher into a 0.62M-parameter, 6-layer student, a $32.5\times$ parameter reduction at half the message-passing depth [Sănduleac et al. 2026, Abstract] for power-grid optimisation. Distillation lowers student error on all four predicted quantities, by up to $48\%$ on active-power dispatch [Sănduleac et al. 2026, Abstract]. The authors attribute the gain to imitation of the teacher’s outputs: the gain is largely carried by the output matching term. The physics-residual term, in the layer-aggregated form used here, is consistently harmful [Sănduleac et al. 2026, Abstract].

### Distillation against forgetting

Learning without forgetting, in the anchor’s comparison, is distillation used for retention: while training on a new task, the previous model’s outputs on the new task’s inputs serve as targets for the old behaviour. It ended with a final average accuracy of only 0.565, slightly better than the baseline, and displaying severe final mean forgetting 0.398 [Elhadidy et al. 2026, Section 3.4 Stage 4: Fine-Tuning on Task D]. Distilling on the new task’s inputs constrains the model only where the new data are, and the anchor’s tasks have inputs far from each other (Background). The authors name a version that would generate old inputs instead: exploring the use of generative models for replay could eliminate the need to store raw simulation data [Elhadidy et al. 2026, Section 4 Discussion]. fm3 covers generative models.

### Where distillation matters here

The anchor’s backbone has 2.41M parameters. Compression is not its problem. The second case does not use a student either: CardioMM reconstructs with a typical reconstruction time of 0.2 seconds for a multi-coil k-space of size 512×246 [Wang et al. 2025c, Implementation of the CardioMM framework]. Distillation becomes relevant when an adapted billion-parameter foundation model has to run many times, inside an optimisation loop or on a device in theatre. Whether the student then pays off against a classical solver is a break-even calculation over the number of queries (pn6 §5). The toy is not used here.

**Figure 6.** Teacher and student pairs as reported. Left: parameter counts on a log axis for TREX (Poseidon-L, 628.6M, into a TFNO of 174.4K) and the grid study (GridFM, 20.1M, into a student of 0.62M), teachers grey (frozen) and students teal (trained). Right: TREX’s one-step inference time at batch size 64, 269.4 ms for the teacher against 22.1 ms for the student. The TREX student matched or surpassed the teacher in the low-data settings tested; the grid student had lower error than without distillation on all four predicted quantities. *Try:* compare the two size ratios, about 3,600 and 32.5, with the 12-fold speed-up. The grid study’s inference times are not in the text read, so only its sizes are drawn.

## 7. The anchor in full: SLE-FNO from one aneurysm cohort to three new ones

**In short.** This section gives the aneurysm study’s setting, protocol, and results in one place. A small Fourier neural operator learned to predict wall shear stress from contrast-agent concentration on 160 training simulations, drawn from 200 that combine 40 aneurysm geometries with 5 inflows each, then was adapted three times to new groups of geometries and inflows with 8 examples each. Ten methods were compared over ten runs. The three that freeze the network and add a part per task forgot nothing and finished within 0.004 of each other. The study is a careful controlled benchmark. It does not yet show the method on real patients, measured data, or a large foundation model.

### Setting

The authors generated 230 CFD simulations, each of an idealised aneurysm, varying three geometric parameters: the artery curvature, the aneurysm neck width, and the aneurysm width [Elhadidy et al. 2026, Section 2.2 Dataset, ‘2.2.1 Overview’]. The 3D unsteady incompressible Navier–Stokes equations were solved and the corresponding velocity field was coupled to the unsteady advection–diffusion equation to obtain time-resolved passive scalar concentrations [Elhadidy et al. 2026, Section 2.2 Dataset, ‘2.2.2 CFD simulations’]. Blood was modelled as a Newtonian fluid with density $\rho=1.06~\text{g/cm}^{3}$ and dynamic viscosity $\mu=0.04~\tfrac{\text{g}}{\text{cm}\cdot\text{s}}$ [Elhadidy et al. 2026, Section 2.2 Dataset, ‘2.2.2 CFD simulations’], and over the inflows the Reynolds number lies in $[85,\,255]$ and the Péclet number in $[2.4\times 10^{4},\,7.2\times 10^{4}]$ [Elhadidy et al. 2026, Section 2.2 Dataset, ‘2.2.2 CFD simulations’]. The transient solver used a time-step size $\Delta t=0.001~\text{s}$ for $4000$ steps (4 cardiac cycles) [Elhadidy et al. 2026, Section 2.2 Dataset, ‘2.2.2 CFD simulations’], and the concentration was injected after two full cardiac cycles, and data from the fourth cycle were used to train the model [Elhadidy et al. 2026, Section 2.2 Dataset, ‘2.2.1 Overview’].

The 3D fields are reduced to 2D: all fields are discretized at $64\times 64$ resolution. The model input has 7 channels: 5 time slices of concentration within a cardiac cycle window and two coordinate channels $(x,y)$ [Elhadidy et al. 2026, Section 2.3 Neural Operator Baseline Training].

| Task    | Simulations | Geometries × inflows | Train / test | Role                  |
|:--------|------------:|:---------------------|:-------------|:----------------------|
| A       |         200 | 40 × 5               | 160 / 40     | pretraining           |
| B, C, D |     10 each | 10 × 1               | 8 / 2        | sequential adaptation |

Task C is harder than B, due to a significant shift in the flow regime associated with lower Reynolds number and altered hemodynamic patterns [Elhadidy et al. 2026, Section 4 Discussion], and the authors call D the more challenging task D [Elhadidy et al. 2026, Section 2.5 Single-Layer Extension with Fourier Neural Operator (SLE-FNO)] when they size its added layer, without giving a reason.

### Protocol

The backbone uses 4 Fourier layers with 64 hidden channels, lifting and projection ratios of 2, and 16 retained Fourier modes. Training was performed for 3000 epochs and batch size of 8 was used [Elhadidy et al. 2026, Section 2.3 Neural Operator Baseline Training], with the Sobolev loss of §2. At stage B, the model was fine-tuned for 1500 epochs across five different data splits and two random seeds, ten runs in total [Elhadidy et al. 2026, Section 3.2 Stage 2: Fine-Tuning on Task B]. The text states the epoch count for this stage only. Hyperparameters were searched per stage: for each training stage, 32 hyperparameter configurations are sampled from this space and evaluated [Elhadidy et al. 2026, A.1 Hyperparameter Tuning Protocol]. The resulting hyperparameters, including LoRA’s rank, are listed in the paper’s Table 4 (Trail).

### Results after the last stage

| Method | A | B | C | D | Average | Mean forgetting |
|:---|---:|---:|---:|---:|---:|---:|
| SLE-FNO | 0.985 | 0.898 ± 0.024 | 0.789 ± 0.050 | 0.830 ± 0.022 | 0.876 | 0 |
| LoRA | 0.985 | 0.894 ± 0.062 | 0.784 ± 0.045 | 0.838 ± 0.033 | 0.875 | 0 |
| PiggyBack | 0.985 | 0.891 ± 0.028 | 0.781 ± 0.083 | 0.832 ± 0.021 | 0.872 | 0 |
| Replay (K-means) | 0.841 ± 0.008 | 0.854 ± 0.046 | 0.740 ± 0.027 | 0.860 ± 0.037 | 0.824 | 0.077 |
| Replay (reservoir) | 0.837 ± 0.006 | 0.830 ± 0.078 | 0.724 ± 0.089 | 0.862 ± 0.036 | 0.813 | 0.086 |
| EWC | 0.756 ± 0.011 | 0.794 ± 0.047 | 0.750 ± 0.089 | 0.785 ± 0.020 | 0.771 | 0.114 |
| Naive fine-tuning | 0.572 ± 0.018 | 0.265 ± 0.079 | 0.192 ± 0.103 | 0.864 ± 0.032 | 0.473 | 0.542 |

The rows are from the paper’s Tables 2 and 3: SLE-FNO’s [Elhadidy et al. 2026, Table 2], LoRA’s [Elhadidy et al. 2026, Table 2], PiggyBack’s [Elhadidy et al. 2026, Table 2], K-means replay’s [Elhadidy et al. 2026, Table 2], reservoir replay’s [Elhadidy et al. 2026, Table 2], and naive fine-tuning’s [Elhadidy et al. 2026, Table 2] final rows, with forgetting from §5. LwF, OGD, and GEM end at 0.565, 0.553, and 0.630 (§5).

**Accuracies as errors.** Inverting $\mathrm{Acc} = \exp(-0.6\,\varepsilon)$ (ours, approximate because it inverts a mean): 0.876 is about 22% error, 0.830 on D about 31%, 0.789 on C about 40%, and naive fine-tuning’s 0.192 on C about 275%. These are relative errors of the TAWSS map. The training loss also penalised its gradients, which the accuracy does not measure. The authors note that this explains why some methods show similar $\ell_{2}$ errors but produce different spatial error structures [Elhadidy et al. 2026, Section 4 Discussion].

**Predicted TAWSS maps.** On task D, naive fine-tuning tends to overestimate the low-TAWSS region, resulting in an exaggerated area of low shear [Elhadidy et al. 2026, Section 3.4 Stage 4: Fine-Tuning on Task D]. Both high and low wall shear have been implicated in aneurysm progression and rupture [Bozorgpour and Kim 2025, 3.1. Wall Shear Stress (WSS)], and this lecture takes no side on which region matters more. On the earlier tasks, Replay-based approaches, especially K-means Replay, recover the closest qualitative match for all three earlier tasks [Elhadidy et al. 2026, Section 3.4 Stage 4: Fine-Tuning on Task D].

#### Spread of the architecture methods’ ranking (research level)

Three architecture methods end within 0.004 of each other. SLE-FNO leads LoRA by 0.001 on the average and trails it on D (0.830 ± 0.022 against 0.838 ± 0.033). The per-task standard deviations are 0.02 to 0.08, over 10 runs of 2 test samples each. From the rounded per-task means the averages are 0.8755 and 0.8753 (ours), so the reported gap is at the level of rounding. The authors themselves describe the three as having nearly identical final average accuracies across all methods [Elhadidy et al. 2026, Section 3.4 Stage 4: Fine-Tuning on Task D]. The results indicate that freezing the backbone and adding a task-specific part removes forgetting at a cost of about 0.03 on the newest task. They do not separate the three ways of doing it.

The capacity ablation shows a second limit. The main SLE-FNO reaches 0.789 on C with an added layer of 1.5% of the backbone; the ablation’s Medium (0.84%) and Large (49.1%) layers reach 0.766 and 0.748 on C. The text does not say whether the hyperparameter search was repeated for each ablation tier. A difference in tuning, not in size, may explain it.

### Limits, in the authors’ words

- The current study is restricted to idealized geometries and clean simulation data without measurement noise [Elhadidy et al. 2026, Section 4 Discussion], and the framework is demonstrated on a single application setting [Elhadidy et al. 2026, Section 4 Discussion].
- SLE-FNO requires introducing a new task-specific branch for each incoming task, leading to a linear growth in model size as the number of tasks increases [Elhadidy et al. 2026, Section 4 Discussion].
- The approach relies heavily on the shared backbone to capture the dominant components of the solution [Elhadidy et al. 2026, Section 4 Discussion]: the frozen backbone alone scores 0.30 to 0.52 on the new tasks (§3).
- The presented results are established on a controlled benchmark with limited tasks and idealized conditions [Elhadidy et al. 2026, Section 5 Conclusion].

Our additions: two test samples per split for tasks B to D, and a single-domain 2.41M backbone, not a pretrained multi-physics model. The authors’ next step is to extend the current framework to more complex, patient-specific aneurysm geometries [Elhadidy et al. 2026, Section 4 Discussion]. A foundation-model version of the study would need a backbone pretrained on many flows, patient geometries, measured concentration data with noise, and a route for the governing equations (§2). Garnier et al. take a step in the first direction, pretraining a graph network on synthetic aneurysms. They fine-tune the model on 13 real patient-specific aneurysms simulated under six distinct physiological inflow waveforms [Garnier et al. 2025, Section 1 Introduction], without a forgetting test. fm1 covers it.

**Figure 7.** The anchor’s final accuracies after stage D for naive fine-tuning (dark grey), K-means replay (light grey), EWC (outline), LoRA (teal, notched), and SLE-FNO (teal), per task, with standard deviations over 10 runs (Table 2). The right-hand axis gives the relative error each accuracy corresponds to, $\varepsilon = -\tfrac53\ln\mathrm{Acc}$ (our inversion of mean accuracies). Naive fine-tuning is best on D and worst on every earlier task; the architecture methods hold A at 0.985. *Try:* select a task to highlight it and compare LoRA and SLE-FNO against their error bars. Tasks B to D have 2 test samples per run; the paper’s own errors and its TAWSS maps are not reproduced.

## 8. Evidence by claim

**In short.** This table lists each main claim of the lecture with the setting it was tested in and how far the evidence carries it. Most results come from one study each, on one problem, often with few test cases or one random seed. None of them tests a large pretrained physics model adapted to a cardiovascular problem with a check for forgetting.

Status: *supported* (the paper’s numbers show it in the setting stated), *partly supported* (shown, with a caveat that limits the reading), and *ours* (our own computation). The numbers are in the sections named.

| Claim | Setting | Baseline | Result | Status |
|:---|:---|:---|:---|:---|
| Freezing the backbone and adding a task-specific part removes forgetting (§3, §7) (Elhadidy et al. 2026) | 2D TAWSS from concentration, FNO 2.41M, 4 tasks, 8 labels per new task, 10 runs, 2 test samples per split | naive fine-tuning, 8 continual-learning methods | mean forgetting 0 against 0.542; average 0.876 against 0.473 | supported |
| SLE-FNO outperforms LoRA and PiggyBack (§7) (Elhadidy et al. 2026) | as above | LoRA, PiggyBack | 0.876, 0.875, 0.872; LoRA higher on D | partly supported: not separable within the spread |
| A router can supply the task identity (§4) (Elhadidy et al. 2026) | as above, KPCA per task | task given | 456 of 460 correct; D at 80%, average 0.876 to 0.863 | supported, 10 runs; all errors are newest-task (D) samples sent to A, whose KPCA model is fitted on the largest dataset |
| Physics-informed fine-tuning replaces most labels (§2) (Medvedev et al. 2026) | 2D Poisson, Poseidon-T 21M | data-driven fine-tuning | 1 label plus residual against 32 labels | partly supported: crossing points from curves, no error table |
| Unseen equation families can be adapted without labels (§2) (Zhu et al. 2025a) | 1D time-dependent families, 3 held out | training from scratch | about 1% error against several per cent | partly supported: 1D only; pretraining used labels |
| Pretraining helps label-free transfer across physics (§2) (Herle et al. 2026) | optical waveguides, Poseidon-L, Maxwell constraints | random initialisation | 14.3% and 20.5% against 32.4% and 30.4% | partly supported: two seeds per arm; a compact U-Net control had lower field error in one seed, and the authors call superiority unestablished |
| Residual adaptation of LoRA modules approaches supervised LoRA (§2, §3) (Song et al. 2026) | 2D benchmarks, 182M backbone | supervised LoRA; scratch | within 2.5× on 7 of 8; 0.0060 against 0.3920 on TG 2D | supported for the same backbone; the paper’s 9.9× headline is across backbones; its adapter is about 4% better than standard LoRA on the same backbone (§2) |
| LoRA on large operators recovers most of fine-tuning (§3) (Rautela et al. 2025) (Zhang et al. 2025c) | MORPH-FM-L, attention; large FNO variants | fully fine-tuned smaller model; adapters | matches the 126M model; markedly worse than adapters on Fourier layers | partly supported: depends on architecture and comparison |
| A physical adapter improves few-shot transfer (§3) (Hassan et al. 2026) | coastal flood, 12 backbones | the same backbones without it | lower RMSE at every K ≥ 1 | supported for K ≥ 1; reversed at K = 0 |
| Fine-tuning a foundation model on a new flow degrades its pretraining datasets fast (§5) (Mian et al. 2026) | Walrus-1.3B, Phase I fine-tuning on simulated cylinder flow | the pretrained model | one-step error up to 35× after 20 epochs | supported, one model, one flow, one seed per configuration |
| 1% replay of the earlier task recovers most of its loss during real-data fine-tuning (§5) (Mian et al. 2026) | Walrus-1.3B, Phase II on PIV, replay of Phase I simulations (not of the pretraining corpus) | no replay | rollout NRMSE 0.377 to below 0.13, over 65% of the loss recovered | supported for the Phase I task only, one seed per configuration |
| Joint training beats sequential fine-tuning (§5) (Rautela et al. 2026) | 4 RealPDEBench systems, MORPH trained from scratch at 2 sizes, fixed 1:1 mix | best non-joint protocol | 24 of 24 wins, bRMSE 49.1% lower on average | supported on balanced metrics; no pretrained model |
| A small student can match its teacher (§6) (Musekamp et al. 2026) (Sănduleac et al. 2026) | Poseidon-L into TFNO; GridFM | the teacher; the student without distillation | matches or surpasses in the low-data settings; up to 48% lower error | supported in the settings tested |
| Text conditioning improves zero-shot reconstruction at unseen centres (§4) (Wang et al. 2025c) | cardiac MRI, 4 external centres, retrospective undersampling | PromptMR, CardioSM | highest PSNR at all 4; +0.28 to +0.63 dB over CardioSM, +0.57 to +1.29 dB over PromptMR | supported zero-shot for the text (CardioSM gap); data consistency is shared by all learned baselines and not tested alone; one centre’s k-space is synthetic |
| The toy’s numbers (§1 to §5) | Poiseuille wall shear, one weight |  | exact | ours |

**Missing experiments.**

- Adaptation of a pretrained multi-physics foundation model to a cardiovascular task with a forgetting test.
- Any of the anchor’s methods on patient-specific geometries or measured, noisy data.
- Physics-informed fine-tuning of a pretrained model on a cardiovascular equation, and with a preconditioned residual.
- Adaptation with calibrated uncertainty (pn5).
- An adapted model compared with a classical solver at matched accuracy and counted cost (pn6).

## 9. Summary and defaults

**In short.** Choose how to adapt by what the new setting gives you. If a variable such as the flow rate or the scanner type names the setting, and the training data spanned that variable, give it to the model and retrain nothing. If the measurement physics is known, correct the output against the measurements. If the equation is known but solutions are not, train on the equation. If there are a few solved examples and old skills must be kept, freeze the model and add a small part per task. If old data may be kept, train on old and new together. Always report accuracy on every earlier task after adapting.

**Defaults by available information.**

- *A variable that names the setting* (flow rate, field strength, sampling pattern), with training data that spanned it: condition on it (§4). In the toy this removes the conflict between tasks entirely.
- *The forward operator and measurements of the case* (k-space, sensors): enforce data consistency at inference (§4). Its known parts (the sampling mask and the Fourier transform) follow a new protocol without retraining. Learned parts, such as CardioMM’s coil-map estimator, carry no such guarantee and are only as general as their training data.
- *The governing equation, no labels*: physics-informed fine-tuning with freshly sampled inputs (§2), checking that the model’s outputs are the variables the equation is written in. Expect the residual’s ill-conditioning (pn3 §1).
- *A handful of labels, and old skills to keep*: an added task-specific part on a frozen backbone (§3), with a router if the task is not given at inference (§4). Test the router on the newest task, whose samples the largest task’s model can absorb.
- *Many labels, and old data may be stored*: joint training or replay (§5). In one study (Walrus, cylinder flow, one seed per configuration), 1% replay recovered over 65% of the loss on the previous task.
- *A good adapted model that is too slow*: distil it, after validating the teacher on held-out data of the new task (§6).

**Report.**

- Accuracy on all earlier tasks after every adaptation, with the spread and the number of test cases.
- Transformed accuracies converted back to errors.
- Any ratio together with the comparison it is taken over (same backbone or not, same labels or not).
- Normalisation and preprocessing checked before a failure is attributed to forgetting.

## 10. Open questions

- **Continual adaptation of a foundation model on patient-specific haemodynamics.** The anchor adapts a 2.41M single-domain FNO on idealised geometries. Whether an added task-specific part keeps a multi-physics foundation model from forgetting, across patient geometries and measured inflows, is untested.
- **Routing for the newest task.** All of the anchor’s routing errors fall on task D, the newest, whose samples the KPCA model of the largest task, A, absorbed. D’s KPCA model is fitted on 8 training samples and A’s on 160. How to route reliably to a new task that has few samples is open.
- **Physics-informed fine-tuning beyond 1D families and 2D elliptic problems.** No study read here fine-tunes a pretrained model with the residual of a cardiovascular equation, or applies a preconditioned residual (pn3 §6) inside fine-tuning.
- **Predicting forgetting before fine-tuning.** Two quantities computed on Walrus before fine-tuning explained 82% of the variance in degradation, on ten datasets and one target flow. Whether this holds for other models and targets is open.
- **Adaptation at a new site without labels and without regression elsewhere.** CardioMM changes no weights at a new site, so nothing earlier can regress, but it can only reach what its conditioning and training data span. SLE-FNO avoids forgetting but needs labels. No method read here updates weights without labels and also guarantees no loss on earlier settings.
- **Uncertainty for adapted and distilled models.** None of the adapted models in this lecture reports calibrated uncertainty under the shift it was adapted to (pn5).
- **Change control.** A deployed clinical model that is adapted becomes a different model. How an added layer, a router, or replay of patient data fits a predetermined change-control plan is a question the methods here leave open.

## Check yourself

Thirteen questions, one per learning objective, from intuition to research level. Try each before opening the answer.

**Intuition**

1.  In the aneurysm TAWSS study, what does SLE-FNO train for task B, what does LoRA train, and why do both show zero forgetting of task A while naive fine-tuning does not?
2.  After the four stages A to D, what is naive fine-tuning’s accuracy on the newest task and on tasks A, B, and C, and what did a replay buffer of 18 stored samples achieve?
3.  When Poseidon was fine-tuned on the 2D Poisson equation, how many labelled solutions did the hybrid physics-informed variant need to match data-driven fine-tuning, and what did the residual reveal about the data-driven model with 2,048 labelled samples?
4.  CardioMM was evaluated at four unseen centres and at two unseen field strengths. What was retrained for these tests, and through which two routes does information about the new setting reach the reconstruction?

**Mechanism**

5.  The TAWSS study reports an accuracy instead of an error. How is it defined, what relative $\ell_2$ errors correspond to naive fine-tuning’s 0.192 on task C after stage D and SLE-FNO’s 0.789 on C, and how is the forgetting of a task computed?
6.  In PI-MFM’s fine-tuning to an unseen PDE family, which losses are used, how many labelled pairs and iterations, and what error is reached against physics-only training from scratch?
7.  For a frozen $W_0 \in \mathbb R^{d_{\text{out}}\times d_{\text{in}}}$ with LoRA rank $r$, how many parameters are trained per layer, what is the update at the start of training, and what fraction of MORPH-FM-L was trained in its LoRA experiment?
8.  A predictor $\ln(\tau_w/\tau_{w,0}) = w\ln(R/R_0)$ with $w = -3$ is exact for Poiseuille wall shear stress at fixed flow rate for radii $R_0/2$ to $2R_0$. A new inflow regime has $\tau_w/\tau_{w,0} = (R/R_0)^{-2}$. Using relative $\ell_2$ error over radii uniform in $\ln R$ and accuracy $\exp(-0.6\,\varepsilon)$, what are the zero-shot accuracy on the new regime, and the old regime’s accuracy and forgetting after naive fine-tuning? What does a task-specific added weight on a frozen $w$ give, and what does conditioning on flow rate give?
9.  On four fluid systems from RealPDEBench, how did joint simulation-and-experiment training compare with simulation-to-experiment fine-tuning on balanced metrics, and what does sequential fine-tuning lose?
10. In TREX, how do the Poseidon-L teacher and the TFNO student compare in parameters and one-step inference time, and where does the student’s training data beyond the few downstream trajectories come from?

**Research**

11. SLE-FNO is reported best with a final average accuracy of 0.876 against 0.875 for LoRA. What are the two methods’ accuracies on tasks C and D after stage D with their standard deviations, how many test samples per split do tasks B to D have, and what happens to SLE-FNO when the task identity is not given?
12. An unsupervised adaptation study reports a geometric-mean 9.9-fold VRMSE reduction. Against which model and adapter is it measured, and what does the same paper find for its adapter against standard LoRA, and for LoRA against full fine-tuning, on the same backbone?
13. Walrus-1.3B was fine-tuned on simulated cylinder flow and then on real PIV of the same flow. How much did one-step error grow on its pretraining datasets after 20 epochs, what did 1% replay of simulated data achieve in the real-data phase, and why did samplewise normalisation fail on the real data?

Answers

1.  SLE-FNO trains one task-specific Fourier layer on the lifted input, added to the frozen backbone’s output before the frozen projection, about 1.5% extra parameters. LoRA trains a per-task low-rank pair added to frozen weights. Neither changes the backbone, so task A is evaluated with the weights it was trained with, given the task identity. Naive fine-tuning updates all weights, and task A falls from 0.985 to 0.663 at stage B, a forgetting of 0.322 (§1, §3) (Elhadidy et al. 2026).
2.  Naive fine-tuning is best on D at 0.864 and has 0.572, 0.265, and 0.192 on A, B, and C: average 0.473, mean forgetting 0.542. With 16 samples of A and one each of B and C (2.32 MB), K-means replay reaches an average of 0.824 with mean forgetting 0.077, reservoir replay 0.813 with 0.086, at 0.860 and 0.862 on D (§5, §7) (Elhadidy et al. 2026).
3.  One labelled sample, where data-driven fine-tuning needed at least 32. With 2,048 labelled samples the data-driven model had the lowest pixel error but a high PDE residual: in the authors’ reading, it had learned an image-to-image mapping, not the equation (§2) (Medvedev et al. 2026).
4.  Nothing: all models were tested zero-shot. The setting enters as metadata and undersampling text, through a frozen text encoder and trained projection heads into the decoder. The patient’s own acquired k-space enters through the data-consistency step of every unrolled phase (§4) (Wang et al. 2025c).
5.  $\mathrm{Acc} = \exp(-\alpha\,\varepsilon/L_{\max})$ with $\alpha = 3$, $L_{\max} = 5$, so $\varepsilon = -\tfrac53\ln\mathrm{Acc}$: about 2.75 (275%) for 0.192 and about 0.40 for 0.789, approximate because they invert mean accuracies. The forgetting of task $j$ at stage $i$ is the best accuracy on $j$ at any stage from $j$ to $i$ minus the current one, averaged over earlier tasks for the mean forgetting (§5) (Elhadidy et al. 2026).
6.  The PDE, initial-condition, and initial-derivative (IC′) residuals only, for all three families, on 50,000 unlabelled inputs with no labelled pairs, 3,200 iterations at batch size 128. The error reaches about 1%, below 1% for Wave, whose error before adaptation was close to 100%. From scratch the same losses plateau at several per cent. The pretrained starting point itself used 100 labelled pairs per family (§2) (Zhu et al. 2025a).
7.  $r(d_{\text{in}}+d_{\text{out}})$. $\mathbf A$ is Gaussian and $\mathbf B$ zero, so $\mathbf B\mathbf A = 0$ and the adapted model starts as the pretrained one. MORPH-FM-L trained 77M of 480M parameters (adapters, positional encodings, layer norms), about 16%, and matched or outperformed the fully fine-tuned 126M model (§3) (Hu et al. 2021a) (Rautela et al. 2025).
8.  Zero-shot error 68.3%, accuracy 0.664. Naive fine-tuning sets $w = -2$. The old regime’s error becomes 41.8%, accuracy 0.778, forgetting 0.222, average 0.889. An added $\delta_B = +1$ on frozen $w = -3$ is exact on both with zero forgetting, if the regime is known. Conditioning, $\ln(\tau_w/\tau_{w,0}) = \ln(Q/Q_0) - 3\ln(R/R_0)$, is the Poiseuille law: exact on both, with no routing (§1, §3, §4; toy ours).
9.  Joint training had the lowest balanced RMSE, relative $L^2$, and Fourier-space RMSE in all eight dataset and model settings, 24 of 24 wins, with a mean bRMSE reduction of 49.1% (39.0 to 58.4%) over the best non-joint protocol. Sequential fine-tuning specialises to the experimental data at the cost of forgetting the simulation domain (§5) (Rautela et al. 2026).
10. 628.6M against 174.4K parameters, and 269.4 ms against 22.1 ms per step at batch size 64. The fine-tuned teacher is rolled out for long synthetic trajectories, optionally with periodic noise injection, without needing the initial-condition distribution (§6) (Musekamp et al. 2026).
11. C: 0.789 ± 0.050 against 0.784 ± 0.045. D: 0.830 ± 0.022 against 0.838 ± 0.033, so LoRA is higher on D. Two test samples per split, over 10 runs. Without the task identity a kernel-PCA router sends 4 of 460 samples to the wrong task, all from D to A. D’s routing accuracy falls to 80%, its accuracy to 0.778, and the average to 0.863. The main comparison assumes the task is known for all methods (§4, §7) (Elhadidy et al. 2026).
12. Against PDE-Transformer with standard LoRA under the same unsupervised objective, a different backbone. On the same backbone the paper’s adapter (NSLoRA) lowers VRMSE by about 4% on average, and LoRA, updating about 6.7% of the parameters, performs comparably to full fine-tuning and matches or exceeds it on half of the datasets. The 9.9 factor measures backbone and method together. It does not show that low-rank updates fail (§2) (Song et al. 2026).
13. Up to 35 times: Helmholtz ×34.9, planetary shallow water ×28.5, MHD ×1.07. Without replay the cylinder-simulation rollout NRMSE rose from 0.045 to 0.377, and 1% replay brought it below 0.13. Under samplewise normalisation each input is scaled by its own statistics, and the rollouts collapsed to a near-static field with a persistent zero-delta prediction. The authors attribute this to the samplewise statistics decaying over the rollout on out-of-distribution real data. Global normalisation reached a 60-step rollout VRMSE of 0.318. One model, one flow, one seed per configuration (§5) (Mian et al. 2026).

### Sources read

- **Anchor.** Elhadidy, D’Souza and Arzani, SLE-FNO, main text and appendices (Elhadidy et al. 2026).
- **Second case.** Wang et al., CardioMM, main text and supplementary notes (Wang et al. 2025c), and PromptMR, its strongest baseline, in a short challenge version (Xin et al. 2023).
- **Physics-informed fine-tuning.** Poseidon on Poisson and Helmholtz (Medvedev et al. 2026), PI-MFM (Zhu et al. 2025a), UPAO (Song et al. 2026), waveguides (Herle et al. 2026), and preconditioned operator training (Wen et al. 2026).
- **Parameter-efficient adaptation.** LoRA (Hu et al. 2021a), MORPH (Rautela et al. 2025), F-Adapter (Zhang et al. 2025c), and the coastal-flood physics adapter (Hassan et al. 2026).
- **Forgetting, replay, and joint training.** Walrus (Mian et al. 2026), joint simulation–experiment training (Rautela et al. 2026), PhysGuard (Zhou et al. 2026c), Rayleigh–Taylor transfer (Mukhopadhyay et al. 2026), replay for physics-informed operators (Wang et al. 2026c), and NCWNO (Tripura and Chakraborty 2023).
- **Distillation.** TREX (Musekamp et al. 2026) and the grid foundation model (Sănduleac et al. 2026).
- **Context and toy.** Valve mechanics (Koohy et al. 2026), synthetic-to-patient aneurysm pretraining (Garnier et al. 2025), and the Poiseuille flow rate and wall shear (Painter et al. 2006).

### Not retrieved or not read in full

- **The anchor’s Supplementary Material** (Table S1 with the relative $\ell_2$ errors behind every accuracy, Figs. S1 to S11, and Fig. S12 on open-set routing) and its **hyperparameter Table 4** (LoRA rank, trainable fractions of LoRA and PiggyBack). They are in the arXiv PDF of the paper but not in the HTML version that our quotes come from, so nothing in the lecture rests on them. The errors in the lecture are our inversions of the accuracies, marked approximate.
- **The ESA “Ideas” proposal** on out-of-distribution transfer of PDE foundation models (the page could not be retrieved). It is the source of the figures “up to 2×” forgetting, 0.63× to 1.16× retention, and 8.3× gain over training from scratch that appear in summaries of this field. They are not used.
- **PromptMR+** (the ECCV version CardioMM compares against), and the CardioMM equations (1), (2), and (10), which did not survive text extraction. The data-consistency formula in §4 is our reconstruction from the text.
- **GeoAda-PINN and an operator-specific OpLoRA**, named in summaries as geometry-aware and operator-specific adapters, were not found.
- **Ryan et al. 2026** (physics-informed neural operators for Fontan networks, metadata only) and the **BVPINO** coronary FFR primary paper, both left unread here.
- F-Adapter, PhysGuard, Mukhopadhyay et al., Wang et al., and Tripura and Chakraborty were read for the abstract-level statements used. Their experiments are not analysed.

### Our arithmetic

- Poiseuille wall shear $\tau_w = 4\mu Q/(\pi R^3)$, from Painter et al.’s flow rate $Q = \pi\tilde A R^4/(8\mu)$ and wall shear $\tilde A R/2$.
- The toy (all in `js/math/fm2.js`, trapezoid rule on 4,001 points): zero-shot error 68.34% (accuracy 0.6636), naive fine-tuning error on A 41.77% (accuracy 0.7783, forgetting 0.2217, average 0.8892), the replay optimum $w = -2-\gamma$ and the table of §5, the added weight $\delta_B = 1$ fixed by one label at $R = 2R_0$, and the conditioned model. The inflow regime $Q \propto R$ is illustrative, chosen so that the errors are of the size the anchor reports.
- The inversion $\varepsilon = -\tfrac53\ln\mathrm{Acc}$, from the anchor’s $\alpha = 3$ and $L_{\max} = 5$. The accuracy transforms the relative $\ell_2$ error of the TAWSS map. The Sobolev loss is used only in training. Values used: 0.985 → 2.5%, 0.910 → 15.7%, 0.876 → 22.1%, 0.830 → 31.1%, 0.789 → 39.5%, 0.663 → 68.5%, 0.522 → 108%, 0.192 → 275%. These invert mean accuracies, not mean errors.
- Averages from the rounded per-task means of Table 2: SLE-FNO 0.8755, LoRA 0.8753.
- SLE-FNO’s main added layer: about 36k parameters for B and C and about 106k for D, from the stated 1.5% and 4.4% of 2.41M.
- LoRA at $r = 4$ on a $64\times 64$ map: 512 parameters. MORPH-FM-L’s trained share: 77M of 480M, 16%.
- CardioMM’s margins: over PromptMR 0.86, 0.65, 1.29, and 0.57 dB at SHQT, SHSX, EJHS, and UKSK. Over CardioSM they are 0.63, 0.56, 0.56, and 0.28 dB. 0.68 dB is a factor $10^{-0.068} = 0.855$ in mean squared error, a 14.5% reduction.
- TREX ratios: 628.6M / 174.4K ≈ 3,604 and 269.4 / 22.1 ≈ 12.2.
- The routing counts in Figure 4 assume 40 test samples per run for A and 2 for each of B, C, and D, which gives 460 over 10 runs as reported.

**The retired toy.** The draft frame used a screened-Poisson tissue toy. It was retired for this anchor because wall shear under a change of inflow is the anchor’s own quantity. Its equations, exact solutions, and grid numbers were checked ($\mu_1 \approx 49.35$, $\mu_{64} \approx 16{,}930$, $\kappa(A^\top A) \approx 1.18\times 10^5$ with uptake), and its exact low-rank update spectrum could return as a research-level aside in §3.

### Disagreements and checks

Where a summary and a paper disagree, the paper wins.

- **Anchor figures quoted before the full text was read** (naive 0.473 and 0.542, LoRA 0.875 and 0, SLE-FNO 0.876 and 0, EWC 0.771 and 0.114, replay about 0.81 to 0.82, naive 0.864 on the newest task) all match Tables 2 and 3.
- **Inside the anchor.** The discussion places EWC’s recovery “from stage 2 (fine-tune on task C) to stage 3 (fine-tune on task D)”, while the results number C and D as stages 3 and 4. The discussion says accuracy is reported using relative $\ell_2$ error, while the results report the transformed accuracy. SLE-FNO’s standard deviation on B is 0.024 in Table 2 and 0.033 in Table 6. K-means replay’s standard deviation on B at stage B is 0.164, about six times the other methods’. The lecture quotes Table 2.
- **“SLE-FNO is best.”** The 0.001 gap to LoRA is at the rounding level (0.8755 against 0.8753 from the rounded per-task means), inside the spread, and LoRA is higher on D. The authors call the three architecture methods nearly identical.
- **Capacity.** The main configuration’s accuracy on C (0.789) is above both the Medium (0.766) and the Large (0.748) ablation tiers, although its layer sits between them in size. The text does not say whether the hyperparameter search was repeated per ablation tier. Tuning may explain it.
- **Forgetting from mean accuracies.** Recomputing forgetting from the mean accuracies of Table 2 does not reproduce Table 3, because the paper averages per-run values. The lecture uses Table 3.
- **Forgetting magnitude.** Summaries give “up to 2×” degradation from the ESA proposal. Walrus reports one-step errors up to 35 times larger after 20 epochs (Mian et al. 2026). The ESA figures are not checkable.
- **Baselines attributed to Mian et al.** Summaries list FNO 50.4M, CNO 8.0M, DeepONet 3.5M, and Transolver 4.3M as scratch baselines of the Walrus study. The paper attributes them to Zhou et al., whose operators are trained from scratch. PhysGuard confirms four architectures of 3.5M to 50.4M parameters (Zhou et al. 2026c).
- **The 9.9 factor.** Summaries read it as standard LoRA trailing physics-structured adaptation. UPAO measures it against a different backbone (PDE-Transformer with standard LoRA), finds its adapter about 4% better than standard LoRA on the same backbone, and LoRA comparable to full fine-tuning (Song et al. 2026).
- **PI-MFM “zero-label”.** The adaptation uses no labels; the pretrained starting point used 100 labelled pairs per family. The error is “about 1%” and below 1% for Wave in the same paragraph (Zhu et al. 2025a).
- **Preconditioned operator training** is listed in summaries as zero-label PIFT. The paper trains neural operators from initialisation and adapts no pretrained model (Wen et al. 2026).
- **MORPH LoRA.** Summaries say LoRA “recovers most supervised full fine-tuning gains”. The paper compares MORPH-FM-L with LoRA (77M trained) against the fully fine-tuned M model (126M). No full fine-tuning of L is reported there (Rautela et al. 2025).
- **Physics adapter.** “Beats full fine-tuning at every K ≥ 1” is supported. The reversal at K = 0 is omitted in summaries (Hassan et al. 2026).
- **CardioMM.** Summaries speak of “zero-shot adaptation”. The paper evaluates zero-shot without retraining, and adaptation is by text conditioning only. The European external centre’s k-space is synthetic. Inside the paper, the 5.0 T SSIM interval is 0.9483 to 0.9543 in the text and 94.56 to 95.68 in a supplementary table, and the text counts five external centres while the cross-centre test uses four (Wang et al. 2025c).
- **PIFT of Poseidon “accelerates adaptation”.** The paper reports crossing points in labelled-sample count (1 against 32) and a training-time comparison with an FNO from scratch, with no acceleration figure for the adaptation itself (Medvedev et al. 2026).
- **Checked and supported.** (i) PI-MFM’s 13 families with 10 for pretraining and 3 held out, (ii) Walrus replay at 1% recovering most of the loss, (iii) MORPH-FM-L at 480M, (iv) CardioMM’s 427,465 k-space data, 13 centres, 12 modalities, and 15 scanners, and (v) the anchor’s 230 simulations, splits, flow parameters, replay buffer sizes, and parameter overheads.

## References

- Bozorgpour and Kim 2025. CFD-Based Quantification of Hemodynamic Variables in Cerebral Aneurysms: How Hemodynamics Shape Aneurysm Fate. https://arxiv.org/abs/2505.14695
- Elhadidy et al. 2026. SLE-FNO: Single-Layer Extensions for Task-Agnostic Continual Learning in Fourier Neural Operators. https://arxiv.org/abs/2603.20410
- Garnier et al. 2025. Graph Deep Learning for Intracranial Aneurysm Blood Flow Simulation and Risk Assessment. https://arxiv.org/abs/2512.09013
- Hassan et al. 2026. A Model-Agnostic Physics-Guided Adapter for Few-Shot Transfer of Coastal Flood Prediction Models to Unseen Regions. https://arxiv.org/abs/2609.37565
- Herle et al. 2026. Does fluid pretraining help neural networks learn optical waveguide modes without solver labels?. https://arxiv.org/abs/2611.37110
- Hu et al. 2021a. LoRA: Low-Rank Adaptation of Large Language Models. https://arxiv.org/abs/2106.09685
- Koohy et al. 2026. A Physics-Conditioned Neural Operator for Generalization of Atrioventricular Valve Mechanics across Pressure and Tissue Properties. https://arxiv.org/abs/2609.23826
- Medvedev et al. 2026. Physics-informed fine-tuning of foundation models for partial differential equations. https://arxiv.org/abs/2603.15431
- Mian et al. 2026. Frozen in Time: How a Physics Foundation Model Forgets Under Sim-to-Real Adaptation. https://arxiv.org/abs/2610.40857
- Mukhopadhyay et al. 2026. Emergent Transfer of a Physics Foundation Model from Simulation to Laboratory Turbulence. https://arxiv.org/abs/2606.01470
- Musekamp et al. 2026. Distillation of Foundation Models for Time-dependent PDEs. https://arxiv.org/abs/2608.11937
- Painter et al. 2006. Pulsatile blood flow, shear force, energy dissipation and Murray's Law. https://pmc.ncbi.nlm.nih.gov/articles/PMC1590016/
- Rautela et al. 2025. MORPH: PDE Foundation Models with Arbitrary Data Modality. https://arxiv.org/abs/2509.21670
- Rautela et al. 2026. Sim+Real: Joint Simulation-Experiment Training Improves Balanced Prediction in Physical Systems. https://arxiv.org/abs/2610.01974
- Song et al. 2026. Unsupervised Adaptation of PDE Foundation Models. https://arxiv.org/abs/2608.07053
- Sănduleac et al. 2026. Physics-Aware Distillation of a Grid Foundation Model for Real-Time Edge Inference. https://arxiv.org/abs/2610.21833
- Tripura and Chakraborty 2023. A foundational neural operator that continuously learns without forgetting. https://arxiv.org/abs/2310.18885
- Wang et al. 2025c. Enabling Ultra-Fast Cardiovascular Imaging Across Heterogeneous Clinical Environments with A Generalist Foundation Model and Multimodal Database. https://arxiv.org/abs/2512.21652
- Wang et al. 2026c. Replay-Based Continual Learning for Physics-Informed Neural Operators. https://arxiv.org/abs/2605.04832
- Wen et al. 2026. Preconditioned Physics-Informed Neural Operator Training. https://arxiv.org/abs/2609.36216
- Xin et al. 2023. Fill the K-Space and Refine the Image: Prompting for Dynamic and Multi-Contrast MRI Reconstruction. https://arxiv.org/abs/2309.13839
- Zhang et al. 2025c. F-Adapter: Frequency-Adaptive Parameter-Efficient Fine-Tuning in Scientific Machine Learning. https://arxiv.org/abs/2509.23173
- Zhou et al. 2026c. PhysGuard: Fisher-Guided Gradient Projection for Sim-to-Real Neural PDE Surrogates. https://arxiv.org/abs/2606.16602
- Zhu et al. 2025a. PI-MFM: Physics-informed multimodal foundation model for solving partial differential equations. https://arxiv.org/abs/2512.23056
