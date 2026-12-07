# Staged training curricula and anti-drift data mixtures for 3D CT vision–language models

Source: https://xserban.github.io/folia/ct-vlm/posts/p4-1-curricula/ · Version 0.6 (2026-12-07) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Goodfellow et al. 2013, Abstract], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 60 minutes at the default depth. Companion lectures are P4.2 (reinforcement learning after fine-tuning), P4.3 (agents and tools), P4.4 (evaluation) and P4.5 (production systems); this one builds on P3.2 (adaptation regimes of the language model) and P1.3 (benchmark protocols).*

## Introduction

A 3D CT vision–language model (VLM) is assembled from parts that were trained separately: a vision encoder pretrained on CT volumes (P1.2), a projector that maps its features into the input space of a language model (P2.1), and a language model pretrained on text (P3.1). Joining them and teaching the result to read scans is rarely done in one training run. Most systems train in a sequence of *stages*. Each stage chooses which parts may change, which data the model sees and in what proportions, and for how long. A common sequence is: (i) first align the parts while most of them stay frozen, (ii) then fine-tune on a mixture of tasks (reports, questions, localisation, refusals), and (iii) then optimise further with reinforcement learning or knowledge distillation (P4.2).

Two problems run through every such sequence. The first is *ordering*: what should be learned before what, and which parts should be held fixed while others catch up. The second is *forgetting*: each stage moves weights that earlier training shaped, and the model can lose abilities that the new data no longer exercise. The usual protections are to freeze parts, to keep some earlier data in the mixture (replay), or to add a penalty that holds the model near its earlier state.

It is often claimed that recent CT VLMs have replaced single-stage report fine-tuning with multi-stage curricula, and that general-domain rehearsal, refusal examples, and contrastive regularisation are together essential for a multi-purpose clinical assistant. This lecture explains the mechanics precisely enough to write a training recipe (§1–§4). It then separates what the CT papers *compared under control* from what they *adopted* (§5–§6), and checks both claims against that evidence (§7).

**Running example.** NV-Reason-CT, a 3D CT VLM for chest and abdomen with a COLIPRI-initialised 3D vision transformer and the Qwen3.5-4B language model. It trains in two stages: end-to-end supervised fine-tuning on about 550,000 instruction examples, then GRPO (Group Relative Policy Optimization), a reinforcement-learning method. Two recipes serve as contrasts. RadSight trains in four stages with replay and reports which stages matter. MedGemma keeps general data in its mixture by explicit weights.

**Related lectures.** How much of the language model to train (frozen, LoRA, full) is P3.2; this lecture asks *when* and *on what*. The reinforcement-learning stage itself (rewards, GRPO, DPO, reward hacking) is P4.2. Report metrics such as GREEN and RaTEScore, and benchmark leakage, are P4.4. Distributed training is P4.5.

## Background: forgetting, replay, and curricula

**In short.** A network trained on one task and then on another tends to lose the first. This is called catastrophic forgetting. Three remedies recur. Keep some old examples in the new training data (replay). Penalise changes to the weights that mattered for the old task. Or do not change those weights at all (freezing). A separate idea is the curriculum: present easier material before harder material, much as a school does. One more point concerns vision–language models in particular. If a new, randomly initialised part is attached to a good pretrained part and both are trained at once, the large early errors of the new part can damage the pretrained one. Training the new part first, alone, avoids this.

This section collects what the rest of the lecture assumes about sequential training. Readers who know continual learning can skip to §1.

### Catastrophic forgetting

Catastrophic forgetting is an old and general phenomenon. Goodfellow et al. describe it as follows: when trained on one task, then trained on a second task, many machine learning models forget how to perform the first task [Goodfellow et al. 2013, Abstract]. Continual-learning work frames it as a trade-off between two properties: a continual learning system should demonstrate both plasticity (acquisition of new knowledge) and stability (preservation of old knowledge); catastrophic forgetting is the failure of stability, in which new experience overwrites previous experience [Rolnick et al. 2018, Abstract].

The same holds for large language models (LLMs). In continual instruction tuning, catastrophic forgetting is generally observed in LLMs ranging from 1b to 7b parameters [Luo et al. 2023, Abstract]. How many weights move also matters. Low-rank adapters (LoRA: small trainable low-rank matrices added to frozen weights, P3.2) train fewer of them, and Biderman et al. found that LoRA substantially underperforms full finetuning; nevertheless, LoRA better maintains the base model’s performance on tasks outside the target domain [Biderman et al. 2024, Abstract]. P3.2 discusses that trade-off; here it is one of several anti-forgetting tools (§4).

In a VLM, “what was learned before” has three layers: the encoder’s visual features, the language model’s text abilities (knowledge, instruction following, refusing unsafe requests), and whatever an earlier stage of the same curriculum taught. Each can be lost separately, and §3 shows examples of each.

### Penalties on weight change

Elastic weight consolidation (EWC) keeps the weights near their old values where it matters. In its authors’ words, the approach remembers old tasks by selectively slowing down learning on the weights important for those tasks [Kirkpatrick et al. 2016, Abstract]. Importance is measured by the diagonal of the Fisher information at the old solution $\theta^*_A$; we approximate the posterior as a Gaussian distribution with mean given by the parameters θ\*\_A and a diagonal precision given by the diagonal of the Fisher information matrix F [Kirkpatrick et al. 2016, Section 2 Elastic weight consolidation]. The loss for a new task B becomes

$$
\mathcal L(\theta) = \mathcal L_B(\theta) + \sum_i \frac{\lambda}{2} F_i\,(\theta_i - \theta^*_{A,i})^2 ,
$$

where L_B is the loss for task B only, λ sets how important the old task is compared to the new one and i labels each parameter [Kirkpatrick et al. 2016, Section 2 Elastic weight consolidation]. §4 writes all anti-drift methods in this form, a new-task loss plus a weighted penalty.

### Replay and rehearsal

Replay (also called rehearsal) keeps a fraction of old training data in the new data stream. Small fractions can suffice. Continual-T0 fine-tuned the instruction-tuned T0 model on new generation tasks and found that at 0% rehearsal, the model catastrophically forgets the T0 zero-shot tasks; with only 0.25% rehearsal we observe an almost perfect stability; with 1% rehearsal, T0 zero-shot results are stationary [Scialom et al. 2022, Section 4.1 Learning a New Task at a time]. There, 1% rehearsal corresponds to 1,000 examples [Scialom et al. 2022, Section 3.2 Continual-T0 (CT0)] per old task, and the rehearsal value does not affect the task result [Scialom et al. 2022, Section 4.1 Learning a New Task at a time] on the new task.

At pretraining scale, Ibrahim et al. continued pretraining a 405M-parameter model on 200–300 billion new tokens and found that even the lowest tested replay of 1% significantly reduces forgetting [Ibrahim et al. 2024, Section 6.2 The Effect of Replay, ‘Validation Loss Comparison’]. They also found little impact on downstream performance for 1%, 5%, and 10% replay when compared to the 0% baseline; when using an extreme amount of replay (50%), the model adapts relatively significantly worse [Ibrahim et al. 2024, Section 6.2 The Effect of Replay, ‘Validation Loss Comparison’]. Their replay is *compute-equivalent*: replay tokens are added at the cost of removing the equivalent number of new-data tokens from the budget [Ibrahim et al. 2024, Section 6.2 The Effect of Replay]. Replay can therefore replace new data within a fixed budget, or be added on top and lengthen training. §2 returns to this distinction.

### Curriculum learning

Curriculum learning orders the data. The survey of Soviany et al. defines it as training machine learning models in a meaningful order, from the easy samples to the hard ones [Soviany et al. 2021, Abstract], and names its two practical difficulties: finding a way to rank the samples from easy to hard, as well as the right pacing function for introducing more difficult data [Soviany et al. 2021, Abstract]. The staged recipes of VLMs are a coarse curriculum. The ordering is by task (captions, then perception, then diagnosis, then reports) rather than by the difficulty of individual samples, and the pacing is a fixed number of epochs per stage. LLaVA-Med describes its own two stages in these terms (§1).

### Feature distortion

Kumar et al. give a reason to freeze a part that will be trained later. They studied the simplest case, a pretrained feature extractor with a new linear head. They found that full fine-tuning obtains on average 2% higher accuracy in-distribution but 7% lower accuracy out-of-distribution than linear probing [Kumar et al. 2022, Abstract]. Their explanation: while fine-tuning learns the head, the lower layers of the neural network change simultaneously and distort the pretrained features [Kumar et al. 2022, Abstract]. Training the head first and fine-tuning afterwards (LP-FT) gave 1% better ID, 10% better OOD [Kumar et al. 2022, Abstract] accuracy than full fine-tuning alone. A randomly initialised projector between a pretrained encoder and a pretrained language model is the VLM analogue of that head. This is the usual argument for a projector-only first stage, and §5 shows that the general-domain evidence for it is mixed.

## 1. Structure of a staged curriculum

**In short.** A stage is a training run with three settings: which parts of the model may change, which data are used, and how fast the weights move. The classic recipe from LLaVA has two stages. First only the projector is trained, on simple image–caption pairs, while the encoder and language model stay fixed. Then the projector and language model are trained together on instructions. CT systems follow this pattern with many variations. Some unfreeze the encoder. Some use adapters instead of training the whole language model. Some add stages for perception or diagnosis before reports. Some end with reinforcement learning. The running example, NV-Reason-CT, skips the projector-only stage. It trains everything from the first step, with a ten times lower learning rate for the pretrained encoder and a five times higher one for the new projector.

### Stages as masked updates

Write the parameters of a VLM as three blocks, $\theta = (\theta_E, \theta_P, \theta_L)$ for encoder, projector, and language model. A stage $s$ is defined by a data mixture $\mathcal D_s$ (§2), a loss $\mathcal L_s$, a base learning rate $\eta_s$ with its schedule, and a multiplier $m_{s,c}\ge 0$ per block $c$. A plain gradient step of stage $s$ is

$$
\theta_c \leftarrow \theta_c - \eta_s\, m_{s,c}\, \nabla_{\theta_c} \mathcal L_s(\theta;\ \mathcal D_s), \qquad c \in \{E, P, L\}.
$$

The optimiser is usually AdamW rather than plain gradient descent (P3.2). The multiplier then scales AdamW’s step for that block. A block with $m_{s,c}=0$ is *frozen*: it receives no update, though gradients may still flow *through* it to earlier blocks. Low-rank adapters (LoRA, P3.2) are a fourth option for the language model: $\theta_L$ stays frozen and a small added matrix is trained. The stage ends after a fixed number of epochs or steps, and the next stage starts from its final weights. “Curriculum” in the CT papers means this sequence of stages.

For supervised stages, $\mathcal L_s$ is the next-token cross-entropy of the target text given the image and prompt, usually computed only on the answer. NV-Reason-CT states this: system and user tokens are excluded from the loss; in multi-turn examples, preceding dialogue provides conditioning context, and supervision is applied only to the final assistant response [Myronenko et al. 2026, Section 3.6 Supervised fine-tuning]. Reinforcement-learning stages replace the cross-entropy with a reward-weighted objective (P4.2).

### The two-stage template

LLaVA set the template that most medical VLMs adapt. In its first stage, we keep both the visual encoder and LLM weights frozen, and maximise the likelihood with trainable parameters (the projection matrix) only [Liu et al. 2023a, Section 4.2 Training, ‘Stage 1: Pre-training for Feature Alignment’]; in the second, we always keep the visual encoder weights frozen, and continue to update both the pre-trained weights of the projection layer and LLM [Liu et al. 2023a, Section 4.2 Training, ‘Stage 2: Fine-tuning End-to-End’]. The two stages differ in data and rate as much as in what is frozen: 595K caption pairs for 1 epoch with a learning rate of 2e-3 and a batch size of 128, then 158K instructions for 3 epochs with a learning rate of 2e-5 and a batch size of 32 [Liu et al. 2023a, Section 5 Experiments]. That is about 4,650 steps of projector-only training at a rate 100 times higher than the roughly 14,800 steps that follow (our arithmetic: 595,000/128 and 158,000 × 3/32).

LLaVA-Med carried the template to biomedicine. Its stage 1 uses 600K image-text pairs [Li et al. 2023c, Section 4 Adapting Multimodal Conversational Models to the Biomedical Domain, ‘Stage 1: B…] from PubMed Central and keeps both the visual encoder and LM weights frozen, and only updates the projection matrix [Li et al. 2023c, Section 4 Adapting Multimodal Conversational Models to the Biomedical Domain, ‘Stage 1: B…]. The authors call the whole sequence a curriculum: LLaVA-Med was initialised with the general-domain LLaVA and then continuously trained in a curriculum learning fashion (first biomedical concept alignment then full-blown instruction-tuning) [Li et al. 2023c, Figure 3].

### CT recipes

Figure 1 shows the published recipes side by side. Four patterns cover them.

*Projector first, then adapters.* CT-CHAT performs a medical concept alignment step, where the LLM is frozen, and the multimodal projector is trained solely to generate radiology reports [Hamamci et al. 2024b, CT-CHAT: Developing a multimodal AI assistant with CT-RATE and CT-CLIP], then trains the projector and LoRA weights on question–answer pairs (Hamamci et al. 2024b). Med3DVLM does the same: in this pretraining stage, all model weights are frozen except for those in the projector [Xin et al. 2025, Section 3.2 Med3DVLM, ‘3.2.2 Multi-modal Projector Pretraining’], then only the weights of the multi-modal projector and the LoRA modules are updated [Xin et al. 2025, Section 3.2 Med3DVLM, ‘3.2.3 VLM Fine-tuning’]. The multi-study 3D VLM of MLMI 2026 trains both projectors from scratch with the encoder and language model frozen [Shukla et al. 2026 (MLMI), Section 2 Method] and then applies LoRA, with a contrastive loss in both stages (§4) (Shukla et al. 2026 (MLMI)).

*Projector first, then everything.* M3D-LaMed freezes the vision encoder and LLM and solely fine-tunes the 3D perceiver with image-text pairs [Bai et al. 2024, Section 6.1 Implementation Details], then fine-tunes the vision encoder, 3D perceiver, LLM, and segmentation modules with instruction data [Bai et al. 2024, Section 6.1 Implementation Details]. Its language model is adapted with LoRA in that stage (P3.2). Hulu-Med, a generalist medical VLM that includes 3D CT, trains only the visual encoder and multimodal projector on concise 2D medical image–caption pairs [Jiang et al. 2025, Overview of Hulu-Med, ‘Model Architecture and Training’] in stage 1, and then all model parameters—including the LLM decoder, visual encoder, and multimodal projector—remain fully trainable [Jiang et al. 2025, Overview of Hulu-Med, ‘Model Architecture and Training’]. RadSight follows the same rule: in stage 1 we freeze the LLM and optimise only the 2D and 3D vision encoders and their corresponding projectors [Liu et al. 2026a, Section 4.2 Progressive Perception-Driven Learning], then trains everything through three further stages, each initialised from the optimised checkpoint of the preceding stage [Liu et al. 2026a, Section 4.2 Progressive Perception-Driven Learning].

*Everything from the start.* NV-Reason-CT has no alignment stage. Training proceeds in two stages: end-to-end supervised fine-tuning (SFT) jointly adapts the pretrained 3D encoder, learned projector, and language model to the curated tasks [Myronenko et al. 2026, Section 1 Introduction], followed by GRPO, a reinforcement-learning method (Group Relative Policy Optimization, P4.2) (Myronenko et al. 2026). The encoder’s pretraining (COLIPRI, P1.2) is reused as a strong initialisation, rather than as a permanently frozen feature extractor [Myronenko et al. 2026, Section 2.1 Contrastive and representation-learning methods]. The protection that a frozen first stage would give is replaced by per-block learning rates: component-specific learning rates are 0.1× the base rate for the 3D visual encoder, 5× for the projector, and 1× for the language model [Myronenko et al. 2026, Section 3.9 Training and implementation details], with a base learning rate of 2×10⁻⁵, a cosine schedule with 3% warm-up, and gradient-norm clipping at 0.3 [Myronenko et al. 2026, Section 3.9 Training and implementation details]. In the notation above, $m = (0.1, 5, 1)$. The encoder therefore moves at $2\times10^{-6}$, the projector at $10^{-4}$, and the language model at $2\times10^{-5}$: a factor of 50 between the new projector and the pretrained encoder. VILA-M3 also trains every part, as it is necessary to customise both vision, projector alignment, and LLM for the medical domain [Nath et al. 2025 (VILA-M3), 3.1. Training Framework], but starts from VILA 1.5, a VLM whose parts are already aligned.

*Frozen encoder, language model continued.* MedGemma 1.5 froze the vision encoder of MedGemma 1 (MedSigLIP), and the language decoder underwent additional pretraining (supervised finetuning of the LLM) [Sellergren et al. 2026, Section 2.1 Pretraining], then post-training by distillation and reinforcement learning. UniReason-Med likewise trains only the language model, leaving the vision tower and projector frozen [Chen et al. 2026b, Section 4.2 Training Setup, ‘Stage 1: Supervised Fine-Tuning (SFT)’]. Both start from a VLM whose encoder and projector were already aligned on general images.

**Figure 1.** Which parts of the model receive gradient updates in each stage of twelve published recipes, with the learning rates and data the papers state. The default view is the running example, NV-Reason-CT: everything trains from the first step, at rates that differ by a factor of 50 between projector and encoder. *Try:* switch to LLaVA, CT-CHAT, or RadSight to see the projector-first pattern. Dashed cells mark what the paper does not state (such as whether the GRPO stages update the encoder and projector) or blocks that are not part of a stage.

### Purposes of staging

The papers give three reasons for staging. Each predicts something different, so we keep them apart.

1.  *Protect pretrained parts from a random new part.* The projector starts random. Its early outputs are noise to the language model, and large early gradients could distort the encoder and language model (feature distortion, Background). This predicts that a projector-only stage matters most when the parts are strong and the projector is new, and matters less when the learning rates are already separated, as in NV-Reason-CT.
2.  *Order the skills.* RadSight introduces report generation after explicit perception and diagnosis supervision [Liu et al. 2026a, Section 4.2 Progressive Perception-Driven Learning], so that reports can draw on what earlier stages taught. This predicts that removing an intermediate stage hurts the final task, which RadSight tests (§5).
3.  *Separate the objective.* Post-training with reinforcement learning optimises a reward that cross-entropy cannot express, such as agreement of the finding set (P4.2). Astra’s authors put it this way: supervised fine-tuning mainly teaches models to reproduce radiologist-like report text, whereas reinforcement learning encourages more accurate diagnostic reasoning and more precise abnormality characterisation [Wang et al. 2026b, Section 3 Discussion]. This predicts gains from the last stage on clinical metrics. Astra and UniReason-Med test it (§5).

#### Steps, batches, and the cost of a stage (research level)

A stage’s length is usually given in epochs over its own data, which hides its size relative to other stages. NV-Reason-CT trains on 16 nodes, each equipped with eight NVIDIA H100 GPUs, with a per-device batch size of one and two gradient-accumulation steps [Myronenko et al. 2026, Section 3.9 Training and implementation details]. That is a global batch of 16 × 8 × 1 × 2 = 256 examples, so one pass over about 550,000 examples is about 2,150 optimiser steps (our arithmetic). The paper does not state the number of SFT epochs, so the total number of steps, and how often each CT volume was seen, cannot be recovered. Because one CT can support multiple tasks, the number of examples is not a count of independent examinations [Myronenko et al. 2026, Section 4.2 Data Curation]: 550,000 examples from 70,111 inputs is about 7.8 examples per input, so one epoch shows each volume about eight times under different prompts.

RadSight’s four stages differ more in size than in rate. For the 4B model, Table 9 lists stage 1 with 423K examples for 2 epochs, the LLM frozen, projector rate 1e-3 and encoder rate 1e-5; stages 2 and 3 with 4.56M and 3.93M examples for 1 epoch at LLM and projector rate 1e-5 and encoder rate 2e-6; stage 4 with 2.12M examples for 2 epochs [Liu et al. 2026a, Table 9]. At a global batch of 1,024, that is about 830, 4,450, 3,840, and 4,140 steps (our arithmetic). The alignment stage is short and runs at a high rate; the later stages are about five times longer and run at lower rates.

## 2. Data mixtures

**In short.** Within a stage, the training data come from several sources: different datasets, tasks, or domains. A mixture says how often each source is drawn. A small source drawn often is seen many times (many epochs). A large source drawn rarely may not be seen completely even once. Mixtures serve two purposes. They balance tasks so that rare tasks are not drowned out. And they keep some old or general data in the stream so the model does not forget it. MedGemma, for example, trained its language model mostly on Google’s original general data, with medical images making up only a tenth of the stream. RadSight keeps a fifth of earlier stages’ data when it moves to a new stage. These proportions are usually set by hand and rarely compared with alternatives.

### Weights, shares, and epochs

A data mixture over sources $d = 1, \dots, D$ with $n_d$ examples each assigns sampling weights $w_d \ge 0$. If a stage draws $N$ examples in total, source $d$ contributes a share $p_d$ of them and is passed over $e_d$ times:

$$
p_d = \frac{w_d}{\sum_{d'} w_{d'}}, \qquad N_d = p_d\, N, \qquad e_d = \frac{p_d\, N}{n_d}.
$$

The *natural* mixture sets $w_d = n_d$, so that every source is seen once per epoch ($e_d$ equal for all $d$). Any other choice upsamples some sources and downsamples others. Three hand-set variants appear in CT and medical recipes (VQA: visual question answering):

- *Caps.* No source may contribute more than a threshold. NV-Reason-CT builds its yes/no questions from explicit positive and negative question pools from CT-RATE, NIH, and CancerVerse, applied per-label caps, and deterministically sampled from each source pool [Myronenko et al. 2026, Section 4.2 Data Curation]. In the general domain, Cambrian-1 found that a threshold between 250k and 350k works the best [Tong et al. 2024, Section 5.2 Data Curation] for capping each source of its 10-million-example pool (Tong et al. 2024).
- *Upsampling of small sources.* VILA-M3 increased the frequency of low-count datasets in a category-wise manner (based on VQA, expert, report gen., and classification type) to systematically balance the training dataset [Nath et al. 2025 (VILA-M3), 4.5. Ablation Studies].
- *Fixed weight for a whole domain.* MedGemma’s language-model pretraining mixed our medical image data with 10% weight, trained for approximately 5 epochs on the medical mixture given the mixing ratio, and picked the checkpoint based on the validation set performance [Sellergren et al. 2025, Section 2.2 Modeling Methodology, ‘Multimodal Decoder Pretraining’]. With $p_{\text{med}} = 0.1$ and $e_{\text{med}} \approx 5$, the formula gives $N \approx 50\,n_{\text{med}}$. For every medical example, about nine general examples were drawn, so 90% of the stage’s updates came from general data (our arithmetic).

### Replay as a mixture

Replay is a mixture in which some sources belong to an earlier stage. If a fraction $\rho$ of the examples drawn in a stage come from earlier data, the expected loss is

$$
\mathbb E[\mathcal L] = (1-\rho)\, \mathcal L_{\text{new}}(\theta) + \rho\, \mathcal L_{\text{old}}(\theta),
$$

the same form as the penalties of §4: a new-task loss plus a weighted term that holds the model near what it knew. Whether replay replaces new data within a fixed budget or is added on top changes the cost. Ibrahim et al. hold compute fixed (Background). RadSight adds replay on top and, in its last stage, also repeats the new data.

RadSight states its rule: in Stage 3, we replay 20% of Stage 2 data while training on the full anomaly detection dataset; in Stage 4, we further replay 10% of Stage 2 and 20% of Stage 3 data alongside the report generation data [Liu et al. 2026a, C.4 Training Details]. It adds that when the current-stage data is smaller than the replayed data, we upsample it via cyclic repetition to match the total volume [Liu et al. 2026a, C.4 Training Details]. With 4.56M samples [Liu et al. 2026a, Section 4.2 Progressive Perception-Driven Learning] in stage 2, 3.00M newly introduced samples [Liu et al. 2026a, Section 4.2 Progressive Perception-Driven Learning] in stage 3, and approximately 363K image-to-report instances [Liu et al. 2026a, Section 4.2 Progressive Perception-Driven Learning] in stage 4, the rule gives:

- Stage 3: $3.00\text{M} + 0.2 \times 4.56\text{M} = 3.912\text{M}$, against 3.93M in the paper’s Table 9.
- Stage 4: replay $0.1 \times 4.56\text{M} + 0.2 \times 3.00\text{M} = 1.056\text{M}$. This exceeds the 0.363M report examples, so they are cycled up to 1.056M, for a total of 2.112M against 2.12M in Table 9.

In stage 4, then, report examples are half of the stream, each is repeated about 2.9 times per epoch, and over the stage’s two epochs each is seen about 5.8 times (our arithmetic). Figure 2 lets the replay fractions vary. The reproduction of Table 9 to within 1% suggests that the stage-3 replay is drawn from the 3.00M new stage-3 examples rather than from the full 3.93M. The paper does not say so explicitly.

**Figure 2.** What a mixture specification means in examples. Default view: RadSight’s last stage, built from the stated rule (10% of stage-2 data, 20% of stage-3 data, report data cycled up to the replay volume). It reproduces the paper’s 2.12M examples per epoch. *Try:* lower the replay fractions until the report data are no longer repeated. Second view: Hulu-Med’s 16.7M samples by domain and modality, against the ratios its authors report as best.

### Quadrants: domain by modality

Hulu-Med describes its whole corpus along two axes: medical versus general, and text versus multimodal. The corpus comprises 9 million multimodal medical samples, 4.9 million medical text QA pairs, 1.3 million multimodal general samples, and 1.5 million general text QA pairs [Jiang et al. 2025, Overview of Hulu-Med, ‘Training Dataset’]. Summed, that is 13.9M medical to 2.8M general (about 5:1) and 6.4M text to 10.3M multimodal (about 0.6:1). The paper reports an ablation in which removing any single component degrades performance; further analysis of the mixing ratios showed optimal performance at a 3:1 medical-to-general and a 1:1 text-to-multimodal balance [Jiang et al. 2025, Analysis of Model Design and Data Curation]. The released quadrants thus differ from the reported optimum on both axes. The paper does not say at which stage or data budget the ratio ablation was run, so the two need not conflict, but the “3:1 and 1:1” cannot be read as a description of how Hulu-Med itself was trained. Hulu-Med also mixes general data inside stages: stage 2 includes approximately 10% general-domain text to preserve core language capabilities [Jiang et al. 2025, Training Strategy, ‘Stage 2: Medical Multimodal Pre-training’].

#### Choosing mixture weights automatically (research level)

Outside medicine, mixture weights have been optimised rather than set by hand. DoReMi trains a small proxy model using group distributionally robust optimization (Group DRO) over domains to produce domain weights (mixture proportions) without knowledge of downstream tasks [Xie et al. 2023, Abstract], and improves average few-shot downstream accuracy by 6.5% points over a baseline model trained using The Pile’s default domain weights and reaches the baseline accuracy with 2.6x fewer training steps [Xie et al. 2023, Abstract]. Ye et al. fit the validation loss on each domain $i$ as a function of the proportions $r_j$:

$$
L_i(r_1,\dots,r_M) = c_i + k_i \exp\Big(\sum_{j=1}^{M} t_{ij}\, r_j\Big),
$$

which can predict the validation loss on any of the training domains accurately under a fixed model size and amount of training data [Ye et al. 2024, Section 1 Introduction]. In continual pretraining it accurately predicts the critical mixture proportion that avoids catastrophic forgetting [Ye et al. 2024, Abstract]. Both methods target language-model pretraining with many billions of tokens; neither has been applied to a CT VLM in the papers read for this lecture. Cambrian-1 gives a hand-run analogue for VLM instruction data, for optical character recognition (OCR): the model’s OCR capability is proportional to the OCR data ratio; however, an excessive OCR ratio compromises general VQA and vision-centric performance [Tong et al. 2024, Section 5.2 Data Curation]. Its curated 7M-example pool scored higher than the 10M pool it was drawn from, 54.8 against 55.9 average [Tong et al. 2024, Table 8] (10M first, then 7M).

## 3. Forgetting and drift in vision–language models

**In short.** When a VLM is specialised on medical images, several things can go missing. It can lose general knowledge or text skills, so it answers non-imaging questions worse. It can lose general visual skills, so it does worse on ordinary photographs. It can lose learned safety behaviour, such as declining harmful requests. And the language model can stop using the image and fall back on fluent template text. The size of these losses depends on the data and the recipe. One general study saw text accuracy fall from 46% to 29% after training on image captions and visual instructions, and then recover fully once text-only instructions were added. Most CT papers do not measure any of this.

### Text-only abilities

VILA studied what VLM pretraining does to the language model’s text skills, measured by MMLU, a multiple-choice knowledge test (Lin et al. 2023b). Pretraining on short image–caption pairs can lead to catastrophic forgetting; the text-only accuracy (MMLU) degrades by 17.2% [Lin et al. 2023b, Section 3.2 Interleaved Visual Language Corpus Helps Pre-training, ‘Interleaved data is e…]: from 46.0% for Llama-2 to 28.8% after pretraining on COYO captions followed by visual-only instruction tuning, and to 40.7% with interleaved MMC4 documents in place of COYO [Lin et al. 2023b, Table 3]. The 17.2 is in percentage points (46.0 − 28.8). All these numbers are measured after the same pretraining and supervised fine-tuning (SFT) pipeline. The authors then found that the loss was reversible by adding text-only instructions to the SFT. The text-only capabilities are temporarily hidden, but not forgotten; adding in text-only data during SFT can help bridge the degradation [Lin et al. 2023b, Section 3.3 Recover LLM Degradation with Joint SFT]. With visual and text instructions together, MMLU reached 51.4%, against 51.2% for Llama-2 fine-tuned on the text instructions alone [Lin et al. 2023b, Table 4]. The fair reference for the recovered model is therefore 51.2, not 46.0. VILA also found a cost to freezing: freezing the LLM during pre-training does not affect 0-shot performance, but degrades in-context learning capabilities [Lin et al. 2023b, Section 3.1 Updating LLM is Essential, ‘Fine-tuning vs . prompt tuning’]. Freezing protects text skills at the price of some multimodal ones.

### Safety behaviour

Prismatic VLMs ablated the 40K language-only ShareGPT conversations in the LLaVA 1.5 mixture: removing language-only data during training has little impact on benchmarks, it negatively impacts the safety of VLMs trained with base LMs [Karamcheti et al. 2024, Figure 8]. The benchmark numbers alone would have suggested the data could be dropped. This bears on refusal examples in CT corpora (§6). A behaviour that is only in a small part of the mixture is not measured by the task metrics, and can disappear without changing them.

### General visual abilities

EMT tested multimodal large language models (MLLMs) as image classifiers and found that nearly all the tested models fail to retain the classification performance of their vision encoders [Zhai et al. 2023b, Section 1 Introduction]. When fine-tuning LLaVA further, moderate fine-tuning is advantageous for non-fine-tuned tasks, excessive fine-tuning ultimately leads to catastrophic forgetting in these tasks [Zhai et al. 2023b, Section 1 Introduction]. How long the model is fine-tuned affects the loss, not only what it is fine-tuned on.

VILA-M3 fine-tunes the general VLM VILA 1.5 on medical data and reports both before and after on eleven general benchmarks (Figure 3). The averages fall from 63.2 [Nath et al. 2025 (VILA-M3), 4.3. Benchmarking] to 56.2 [Nath et al. 2025 (VILA-M3), 4.3. Benchmarking] for 3B, from 71.1 [Nath et al. 2025 (VILA-M3), 4.3. Benchmarking] to 60.5 [Nath et al. 2025 (VILA-M3), 4.3. Benchmarking] for 8B, from 70.0 [Nath et al. 2025 (VILA-M3), 4.3. Benchmarking] to 66.2 [Nath et al. 2025 (VILA-M3), 4.3. Benchmarking] for 13B, and from 75.5 [Nath et al. 2025 (VILA-M3), 4.3. Benchmarking] to 52.2 [Nath et al. 2025 (VILA-M3), 4.3. Benchmarking] for 40B, where science questions (SQA-I) fall from 87.2 to 0.0 (Nath et al. 2025 (VILA-M3)). The authors judge these drops to be small: the degradation on the VILA benchmark is not significant; the performance of VILA-M3 only degrades by 7%, 11% and 4% for the 3B, 8B and 13B model variants; contrastingly, the 40B model degrades by 23% [Nath et al. 2025 (VILA-M3), 4.4. Effectiveness of Expert-guided IFT]. Those percentages equal the drops in points (7.0, 10.6, 3.8, 23.3); as fractions of the starting averages the drops are 11%, 15%, 5%, and 31% (our arithmetic). The recipe does include a protection against forgetting: We included a small corpus of medical text data to specifically prevent degradation of the LLM capabilities [Nath et al. 2025 (VILA-M3), 3.1. Training Framework]. Training stops after two epochs because over-fitting happens for epoch 3 models [Nath et al. 2025 (VILA-M3), 4.4. Effectiveness of Expert-guided IFT]. VILA-M3 is a 2D model (chest X-ray, pathology, and general medical VQA), so its forgetting numbers describe a medical recipe in general, not a CT one.

**Figure 3.** General abilities before and after medical training. Default view: VILA-M3 8B on eleven general vision–language benchmarks, before (slate) and after (teal) its medical instruction tuning. The average falls from 71.1 to 60.5. Magenta marks drops of 10 points or more. *Try:* the 13B model, which loses 3.8 points, and the 40B model, which loses 23.3. Second view: VILA’s text-only MMLU, lost after caption pretraining and visual-only instruction tuning, and recovered when text-only instructions join the instruction tuning.

### General knowledge in medical models

MedGemma reports the trade-off for its own models. MedGemma 1 4B scored 39.1 on MMLU Pro against 43.6 for Gemma 3 4B, and 47.3 against 48.8 on MMMU [Sellergren et al. 2025, Table 12], which its authors describe as only minor decreases in performance relative to the general models of the same size [Sellergren et al. 2025, Section 4 MedGemma Results, ‘General purpose benchmarks’]. MedGemma 1.5 4B, trained further with CT and MRI volumes and histopathology whole-slide images, fell to 33.8 on MMLU Pro, against 39.1 for MedGemma 1 4B and 43.6 for Gemma 3 4B [Sellergren et al. 2026, Table 6]. The authors call this a degradation in general knowledge reasoning compared to both its predecessor and the foundational Gemma 3 4B [Sellergren et al. 2026, Appendix A CT-RATE Evaluation], suggesting that the intensive fine-tuning required to specialise the model for imaging may have resulted a diminished capacity for out-of-domain, general-purpose tasks [Sellergren et al. 2026, Appendix A CT-RATE Evaluation]. This happened with the original Gemma mixture still in the training stream (§2). Replay at MedGemma’s chosen weights did not prevent the loss of general knowledge, and without a no-replay baseline the report cannot show how much loss it prevented.

### Clinical drift as loss of visual grounding

The multi-study 3D VLM of MLMI 2026 uses “drift” for something else: the language model drifting away from the image, towards fluent text that ignores the scan. Its stage 2 keeps a contrastive loss to avoid clinical drift [Shukla et al. 2026 (MLMI), Section 2 Method], and the authors say of their baselines that their pure generative fine-tuning induces clinical drift and semantic collapse, crippling diagnostic and lexical accuracy [Shukla et al. 2026 (MLMI), Section 4 Results and Discussion]. Nothing earlier is forgotten in this sense; what is lost is visual grounding *during* fine-tuning. It is closer to the template collapse of P3.3 than to catastrophic forgetting. The paper measures it only through report-level scores from a GPT-4o judge (§5), not through a finding-level check of whether statements match the scan.

### Measurements of forgetting in CT papers

None of the CT-specific systems read for this lecture (NV-Reason-CT, Astra, RadSight, UniReason-Med, CT-CHAT, M3D, Med3DVLM, the MLMI model) reports performance on general text or general image benchmarks before and after its curriculum. MedGemma reports general benchmarks, but only for its whole recipe, with no ablation of the recipe. Hulu-Med reports medical text benchmarks against other models, but not against its own base language model. For a CT assistant that will only ever be asked about CT, losing general knowledge may not matter. Losing instruction following, refusals, or the ability to use the image would matter, and none of these is measured before and after a training stage in the CT papers. CT-CHAT tests whether its final model uses the volume by withholding it at inference (§5), but not how this changes across stages.

## 4. Anti-drift objectives and constraints

**In short.** All methods for keeping old abilities do one of two things. Some restrict which weights may change: freezing parts, or allowing only small low-rank changes. Others add a second goal to the training objective that pulls the model back towards its old behaviour. That second goal can be the old data themselves (replay), a penalty on moving important weights, a penalty on drifting away from a saved copy of the model, or an extra loss that keeps image features tied to clinical meaning. One method works after training: averaging the old and new weights. Each comes with a setting for how strongly to hold on, and the CT papers that use them seldom compare settings.

Each method below is written in the same form: a loss for the new stage plus a weighted term $R$ that holds the model near what it knew,

$$
\mathcal L_{\text{total}}(\theta) = \mathcal L_{\text{new}}(\theta) + \lambda\, R(\theta),
$$

or, for the methods that restrict the update instead of penalising it, as a constraint $\theta \in \mathcal C$ on where the weights may go.

### Constraints on the update

**Freezing** a block $c$ is the hard limit of a penalty on its change:

$$
\theta_c = \theta_c^{(0)} \quad\Longleftrightarrow\quad R(\theta) = \lVert \theta_c - \theta_c^{(0)} \rVert^2,\ \lambda \to \infty .
$$

It is free in compute and memory and certain in effect on that block, but it forbids learning there. VILA found that a frozen language model during pretraining kept zero-shot accuracy but lost in-context learning (§3).

**Low-rank adapters** (LoRA) constrain the change of each adapted matrix to rank $r$:

$$
W = W^{(0)} + \tfrac{\alpha}{r} BA, \qquad \operatorname{rank}(BA) \le r .
$$

Biderman et al. found that LoRA mitigates forgetting more than common regularisation techniques such as weight decay and dropout [Biderman et al. 2024, Abstract]. P3.2 gives the mechanics and the cost in what is learned.

### Penalties

**Replay** (§2) sets $R = \mathcal L_{\text{old}}$, the loss on earlier data, with $\lambda = \rho/(1-\rho)$ for a replay fraction $\rho$:

$$
\mathcal L_{\text{total}} = \mathcal L_{\text{new}} + \frac{\rho}{1-\rho}\, \mathcal L_{\text{old}} \;\propto\; (1-\rho)\,\mathcal L_{\text{new}} + \rho\, \mathcal L_{\text{old}} .
$$

General-domain replay (MedGemma’s original Gemma mixture, Hulu-Med’s general text) and within-curriculum replay (RadSight) are both of this kind. Text-only replay is a special case that targets the language model.

**EWC** (elastic weight consolidation) sets $R$ to a Fisher-weighted distance from the previous solution (Background):

$$
\mathcal L_{\text{total}} = \mathcal L_{\text{new}} + \lambda \sum_i \tfrac{1}{2} F_i\, (\theta_i - \theta^{*}_{i})^2 .
$$

Merlin’s staged pretraining of a CT encoder on electronic health record (EHR) diagnosis codes and reports uses a simpler version of the same idea: to prevent catastrophic forgetting of the EHR information learned in stage 1, we include the phenotype loss function during stage 2 training, with a low relative weight [Blankemeier et al. 2024, Section 4.2 Vision-Language-EHR Model]. That is replay of the stage-1 objective rather than a weight penalty.

**KL to a reference model** penalises the Kullback–Leibler (KL) divergence of the trained policy from a frozen copy, typically the model after supervised fine-tuning. The KL divergence measures how far one probability distribution is from another:

$$
\mathcal L_{\text{total}} = \mathcal L_{\text{RL}} + \beta\, D_{\mathrm{KL}}\big(\pi_\theta \,\Vert\, \pi_{\text{ref}}\big) .
$$

Astra (a CT report generator trained with supervised fine-tuning, SFT, then reinforcement learning, RL) initialised both a policy model and a reference model from the supervised fine-tuned (SFT) checkpoint; the policy model was fully trainable, whereas the reference model was kept frozen [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.3 Training strategy’], with a KL regularisation coefficient of 0.004 [Wang et al. 2026b, Section 4.5 Implementation details, ‘4.5.1 Training settings’]. The KL term holds the RL stage near the SFT model, not near the original pretrained model. What SFT already lost is not protected. The running example makes the opposite choice: in NV-Reason-CT’s GRPO (Group Relative Policy Optimization) stage, the reported run uses no explicit reference model Kullback–Leibler (KL) penalty (β = 0) [Myronenko et al. 2026, Section 3.7 Group Relative Policy Optimization]. P4.2 discusses the choice of $\beta$.

**Pretraining-loss mixing** adds the log-likelihood of the original pretraining data to an RL objective. InstructGPT observed regressions on public natural-language-processing (NLP) datasets during reinforcement learning from human feedback (RLHF), with the PPO algorithm (proximal policy optimization), an example of an alignment tax since our alignment procedure comes at the cost of lower performance on certain tasks [Ouyang et al. 2022, Section 1 Introduction, ‘We can minimize performance regressions on public NLP datas…’], and found that it can greatly reduce the performance regressions by mixing PPO updates with updates that increase the log likelihood of the pretraining distribution (PPO-ptx), without compromising labeller preference scores [Ouyang et al. 2022, Section 1 Introduction, ‘We can minimize performance regressions on public NLP datas…’]:

$$
\mathcal L_{\text{total}} = \mathcal L_{\text{RL}} + \beta\, D_{\mathrm{KL}}\big(\pi_\theta \,\Vert\, \pi_{\text{SFT}}\big) - \gamma\, \mathbb E_{x \sim \mathcal D_{\text{pretrain}}} \log \pi_\theta(x),
$$

where the KL reward coefficient β and the pretraining loss coefficient γ control the strength of the KL penalty and pretraining gradients respectively [Ouyang et al. 2022, Section 3.5 Models, ‘Reinforcement learning (RL)’]. This is replay inside the RL stage. None of the CT RL stages read here mixes in pretraining or SFT data during RL.

**Contrastive auxiliary loss.** The MLMI model keeps an InfoNCE loss between projected scan embeddings and ClinicalBERT embeddings of the report in both stages:

$$
\mathcal L_{\text{total}}^{(s)} = \mathcal L_{\text{gen}} + \lambda_s\, \mathcal L_{\text{InfoNCE}}, \qquad s \in \{1, 2\},
$$

where setting λ1 = λ2 = 0 recovers a purely generative baseline [Shukla et al. 2026 (MLMI), Section 2 Method]. Unlike the penalties above, it does not refer to an earlier model. It holds the visual representation to a fixed external text space, which counters drift away from the image (§3) rather than forgetting.

### Weight interpolation

WiSE-FT acts after training: for a mixing coefficient α ∈ \[0,1\], we consider the weight-space ensemble between the zero-shot model with parameters θ₀ and the model obtained via standard fine-tuning with parameters θ₁ [Wortsman et al. 2021, Section 3 Weight-space ensembles for fine-tuning],

$$
\theta_\alpha = (1-\alpha)\,\theta_0 + \alpha\,\theta_1 .
$$

On CLIP models it improves accuracy under distribution shift by 4 to 6 percentage points (pp) over prior work while increasing ImageNet accuracy by 1.6 pp [Wortsman et al. 2021, Abstract]. It needs no retraining, only a sweep over $\alpha$ on held-out data from both the old and the new task. No CT vision–language model in the papers read here reports trying it.

### Costs and settings

| Method | Holds | Setting | Extra cost | Used in (CT or medical) |
|----|----|----|----|----|
| Freezing | the frozen block exactly | which blocks | none (saves memory) | most stage-1 recipes; MedGemma 1.5 encoder |
| Low-rank adapters | language model up to rank $r$ | $r$, $\alpha$, targets | small | CT-CHAT, Med3DVLM, MLMI |
| Replay, general data | general abilities | fraction $\rho$ | more steps or fewer new examples | MedGemma (10% medical), Hulu-Med (≈10% general text), VILA-M3 (medical text) |
| Replay, earlier stages | earlier-stage skills | fraction per stage | more steps | RadSight (20%; 10% + 20%) |
| EWC | weights important to old task | $\lambda$, Fisher estimate | one Fisher pass, a copy of $\theta^*$ | none found |
| KL to reference | SFT behaviour during RL | $\beta$ | a frozen copy, its forward passes | Astra ($\beta = 0.004$); not NV-Reason-CT ($\beta = 0$) |
| Pretraining-loss mixing | pretraining distribution during RL | $\gamma$ | pretraining batches in RL | none found |
| Contrastive auxiliary loss | grounding of visual tokens | $\lambda_1, \lambda_2$ | a text encoder | MLMI |
| Weight interpolation | the starting model, after training | $\alpha$ | evaluation sweep | none found |

The settings are rarely varied. RadSight, MedGemma, and VILA-M3 each report one replay setting and no alternative; Hulu-Med sweeps its medical-to-general ratio, in a figure without printed numbers, but not its 10% general-text share in stage 2 (§5). Astra reports one $\beta$. The MLMI model is the exception: it reports a grid over $\lambda_1$ and $\lambda_2$ (§5).

## 5. Controlled comparisons in CT papers

**In short.** Only a handful of CT studies compare training recipes with everything else held fixed. RadSight finds that intermediate perception and diagnosis stages before report writing improve its CT results. It also finds that its four-stage order beats training on all the data at once. UniReason-Med finds that adding 2D examples to 3D ones helps 3D questions, with the number of training steps held equal, and that reinforcement learning after supervised training helps more than either alone. Astra finds that rewriting reports into a uniform style helps, and that reinforcement learning helps further. CT-CHAT finds that its projector-only first stage makes little difference. The MLMI study finds that an extra contrastive loss helps its reports. Each result comes from one paper, mostly from single training runs, and with a metric chosen by its authors.

This section collects the comparisons in which a stage, a mixture, or a data-processing step was switched on or off with the rest of the recipe held fixed. Figure 4 plots them.

### Stage ablations

**RadSight: intermediate stages.** RadSight’s Table 5 switches its perception (S2) and diagnosis (S3) stages on and off after alignment (S1). The report metrics show that the report stage is present in every row (Liu et al. 2026a). CT-RATE F1 of the generated reports rises from 15.90 with alignment only [Liu et al. 2026a, Table 5] to 26.21 with perception [Liu et al. 2026a, Table 5], 32.38 with diagnosis [Liu et al. 2026a, Table 5], and 36.45 with both [Liu et al. 2026a, Table 5]. RaTEScore moves much less (58.45 to 60.73). CT-SpatialVQA falls with either intermediate stage alone, slightly with perception (41.17 against 41.66) and by 4.6 points with diagnosis (37.10), and rises only with both (44.33). The authors’ reading is that training only with diagnosis-level supervision may encourage the model to produce disease-level responses while weakening its attention to low-level perceptual details [Liu et al. 2026a, Section 5.4 Ablation and Case Study]. The comparison varies the data as well as the order: removing a stage removes 3–4.5 million examples and their tasks. It shows that the intermediate *data* help. It does not show that presenting them in separate stages, rather than mixed, is what helps. The next comparison addresses that.

**RadSight: curriculum against joint training.** In an appendix, the authors compare the four-stage curriculum learning pipeline against a joint mixed training baseline that trains on all tasks simultaneously without stage separation [Liu et al. 2026a, E.1 Ablation Studies], and report that curriculum learning consistently outperforms joint mixed training across all ten evaluation metrics; the most pronounced gains appear in CT-Rate F1 (+20.8) and AUC (+11.3) [Liu et al. 2026a, E.1 Ablation Studies] (AUC: area under the ROC curve). This is the only comparison of staged against joint training of a CT vision–language model (VLM) with numbers for CT that we found. Hulu-Med and Merlin (below) give related evidence. Its limits: the numbers appear only as differences in a figure, a single run per arm, and the paper does not say whether the joint baseline had the same number of steps, the same per-block learning rates (stage 1 freezes the language model, which joint training cannot do), or the same replay. A 20.8-point gap in CT-RATE F1 is large compared with the 4.07-point difference between the last two rows of Table 5 (32.38 and 36.45). The joint baseline may therefore be weak for reasons other than ordering, for instance a learning rate tuned for the staged recipe. Hulu-Med reports the same direction for its curriculum, that it consistently outperforms a mixed-stage training approach [Jiang et al. 2025, Figure in Competing Interests Statement], with numbers only in a figure (Jiang et al. 2025).

**CT-CHAT: the projector-only stage.** CT-CHAT ablated its concept-alignment stage. Its main text says that this step slightly enhances performance by aligning the multimodal projector with biomedical concepts [Hamamci et al. 2024b, CT-CHAT: Developing a multimodal AI assistant with CT-RATE and CT-CLIP]; the caption of the supplementary table says that the concept alignment has minimal impact on model accuracy while providing the volumes is essential for the model to accurately answer questions [Hamamci et al. 2024b, Figure 26]. The table values were not in the extracted text. In the one CT study that tests the projector-first stage, it matters little. The language model there is adapted with low-rank adapters (LoRA), so it was less exposed to large updates than a fully trained one.

**Merlin: staged against joint objectives in encoder pretraining.** Merlin trained its encoder either in stages (diagnosis codes from the electronic health record, EHR, then reports) or with both objectives at once. Zero-shot classification F1 was 0.735 staged [Blankemeier et al. 2024, Table 5] and 0.741 multi-task [Blankemeier et al. 2024, Table 5], against 0.730 with reports alone [Blankemeier et al. 2024, Table 5], with overlapping confidence intervals. The authors conclude that multi-task training using EHR and radiology reports outperforms staged training; nonetheless, report-only contrastive pretraining accounts for the vast majority of the gains [Blankemeier et al. 2024, Section 3 Discussion]. This is an encoder, not a VLM, but it is the one CT ablation in which joint training scored higher than staging, within overlapping intervals.

**Astra and UniReason-Med: supervised fine-tuning (SFT), then reinforcement learning (RL).** Astra’s GRPO (Group Relative Policy Optimization) stage raised RadBERT micro F1 on CT-RATE from 0.4870 after SFT [Wang et al. 2026b, Table 1] to 0.5502 after GRPO [Wang et al. 2026b, Table 1], with non-overlapping 95% intervals from 2,000 bootstrap iterations [Wang et al. 2026b, Table 1]. Across datasets, mean relative improvements in RadBERT micro-F1, Rate-Score and FORTE were 10.92%, 7.70% and 24.68% in the in-distribution setting, and increased to 32.29%, 13.37% and 45.13% in the out-of-distribution setting [Wang et al. 2026b, Section 2.8 Reinforcement Learning enhances fine-grained caption ability]. The gain is not uniform: 39.6% of cases showed substantial accuracy gains, whereas 21.9% declined [Wang et al. 2026b, Section 2.8 Reinforcement Learning enhances fine-grained caption ability]. The reward is a keyword-matching score closely related to one of the evaluation metrics (FORTE), which P4.2 and P4.4 discuss. UniReason-Med compares SFT only (65.3 in 2D, 70.2 in 3D), RL only (66.8, 69.3) and SFT then RL (71.1, 83.8) [Chen et al. 2026b, Table 5] on its visual question answering (VQA) benchmarks (Chen et al. 2026b). The combination matters there: RL alone is no better than SFT alone in 3D, and SFT followed by RL beats both by at least 13.6 points in 3D. The reverse order is not tested.

### Mixture ablations

**UniReason-Med: 2D, 3D, or both, at a matched budget.** This is the cleanest mixture comparison in the CT literature we read. Each mixture is trained with the same update-step budget via resampling when needed [Chen et al. 2026b, Section 4.2 Training Setup, ‘Stage 1: Supervised Fine-Tuning (SFT)’], so a larger mixture does not simply mean more training. On M3D-VQA, 2D-only training degrades 3D performance; joint 2D+3D training boosts the 3D mean accuracy from 61.2 (3D-only) to 70.2 [Chen et al. 2026b, Section 4.3 Experiments, ‘RQ1: Does joint 2D+3D grounded supervision improve 3D medic…’], from a base of 57.3 [Chen et al. 2026b, Table 1]. The design supports the authors’ inference: since all SFT ablations share the same update-step budget and compute through mixture resampling, the gain is not explained by additional optimisation steps alone [Chen et al. 2026b, Section 4.3 Experiments, ‘RQ1: Does joint 2D+3D grounded supervision improve 3D medic…’]. Limits: one run per mixture, a multiple-choice VQA benchmark built from M3D’s own data, 3D volumes serialised as 32 slices rather than encoded in 3D, and only the language model trained.

**Hulu-Med: composition and ratios.** Removing general text, general multimodal data, or medical text degrades performance [Jiang et al. 2025, Figure 5], and the ratio sweep favours 3:1 and 1:1 (§2) (Jiang et al. 2025). The extracted text gives no numbers, benchmark list, or budget for these sweeps. The result is sometimes summarised as “omitting any quadrant degrades clinical performance”, which overstates it in two ways: the ablation removes three of the four quadrants, not medical multimodal data, and the benchmarks are not described as clinical.

**VILA-M3: balancing.** An average improvement of ∼4% of all metrics is gained by balancing [Nath et al. 2025 (VILA-M3), 4.5. Ablation Studies], a comparison for the 3B model with a training of two epochs each [Nath et al. 2025 (VILA-M3), 4.5. Ablation Studies]. It is one model size, values only in a figure, and a 2D medical model.

**MLMI: the contrastive weights.** The multi-study 3D VLM varies the contrastive weights of its two stages over a grid on the validation set (Figure 4, last view). The (0, 0) configuration represents a purely generative baseline achieving a total clinical score of 4.78 [Shukla et al. 2026 (MLMI), Section 4 Results and Discussion]; the empirical optimum (λ1 = 0.7, λ2 = 0.9) achieves the peak clinical score of 5.65 [Shukla et al. 2026 (MLMI), Section 4 Results and Discussion]. Two features of the grid matter more than the optimum. First, a contrastive loss in stage 1 only already gives 5.35 at λ₁ = 0.1 [Shukla et al. 2026 (MLMI), Section 4 Results and Discussion] and 5.17 at λ₁ = 0.7 [Shukla et al. 2026 (MLMI), Section 4 Results and Discussion] (with λ₂ = 0). Most of the gain over 4.78 is therefore available without the stage-2 term, the part that keeps the contrastive loss during fine-tuning and is meant to prevent drift. Second, the 27 evaluated cells with a contrastive loss span 5.05 to 5.65, and neighbouring cells differ by up to 0.5 without a smooth pattern (row λ₁ = 0.3: 5.30, 5.23, 5.13, 5.26, 5.25, 5.32 [Shukla et al. 2026 (MLMI), Section 4 Results and Discussion]). With single runs on 1,407 validation patients [Shukla et al. 2026 (MLMI), Section 3 Experimental Setup] and a GPT-4o judge, differences of this size within the grid may be noise. That all 27 contrastive cells lie above 4.78 is the more consistent signal, although the lowest (5.05) is only 0.27 above it. The optimum is chosen on the validation set and reported there. The test score is 5.49 [Shukla et al. 2026 (MLMI), Section 4 Results and Discussion].

### A data-processing ablation

Astra rewrote all training reports into a fixed regional template, using a language model to remove negative mentions and clinician communications, and to rewrite comparative statements [Wang et al. 2026b, Section 2.1 Overview of Astra framework]. Training on the original reports instead, with everything else fixed, gave CT-RATE micro F1 of 0.4458 [Wang et al. 2026b, Table 1] against 0.4870, a significant difference. On BIMCV, the same comparison gave 0.2914 [Wang et al. 2026b, Table 1] against 0.2932 [Wang et al. 2026b, Table 1], a difference the table does not mark as significant (Wang et al. 2026b). On CT-RATE the harmonisation gain (0.041 micro F1) is about two thirds of the GRPO stage’s gain on the same metric (0.063), so the form of the supervision target can matter on the scale of a training stage. On BIMCV it made no significant difference.

**Figure 4.** The controlled comparisons of stages, mixtures, and data processing in the CT literature read for this lecture. Default view: RadSight’s stage ablation, CT-RATE F1 of generated reports (15.90 with alignment only, 36.45 with both intermediate stages). *Try:* switch the metric to (i) CT-SpatialVQA, where either intermediate stage alone is worse than none, (ii) the UniReason-Med mixture view (3D-only 61.2, joint 70.2 at matched steps), and (iii) the MLMI grid, where every contrastive setting beats 4.78 and the differences among them are small.

#### Disagreement in the general domain (research level)

The general-domain evidence on the two oldest staging choices points in opposite directions. Prismatic VLMs found that including the explicit projector pretraining stage is unnecessary, with single-stage training improving aggregate performance; eliminating this first stage saves 20-25% of training cost [Karamcheti et al. 2024, Section 4.1 Optimization Procedure]. Cambrian-1 repeated the test with more alignment data and found that pre-training the connector first enhances model performance and that more adapter data further improves performance across all domains [Tong et al. 2024, Section 3.3 Instruction Tuning Recipes]. On the encoder, Prismatic found that finetuning the vision backbone dramatically degrades performance across almost all benchmarks – especially on localisation tasks [Karamcheti et al. 2024, Figure 5], while Cambrian found that unfreezing benefits performance across all benchmarks except for a marginal change in knowledge benchmarks [Tong et al. 2024, Section 3.3 Instruction Tuning Recipes, ‘Finding 3’]. The studies differ in alignment data (558K captions against up to 1.2M), instruction data, and encoders, so the answer depends on the setting. For CT this has two consequences. A projector-first stage is not established as necessary. CT-CHAT’s ablation agrees. Whether to unfreeze a CT encoder is less settled than either general-domain study suggests. M3D-LaMed, whose encoder is its own CT-pretrained 3D model, compared a frozen and an unlocked encoder during fine-tuning: closed-ended VQA mean accuracy was 74.96 frozen and 75.78 unlocked [Bai et al. 2024, Table 7], and on 3D localisation the unlocked vision encoder significantly improved the REG task; for example, the accuracy increased by 29.25% on the subtask that requires generating box output from the 3D image; however, in the REC task, the unlocked vision encoder does not achieve consistent performance improvements [Bai et al. 2024, Section 6.5 Results on Positioning]. The two subtasks are referring expression comprehension (REC: find the box for a described region) and referring expression generation (REG: describe a given box). In this passage the paper uses the labels the other way round from its own definitions in §5.4, calling the box-output task REG. What improved is the task with box output. The authors conclude that using visual pre-training as a starting point and unlocking the visual encoder in fine-tuning is a better training solution [Bai et al. 2024, Section 6.7 Ablation Study]. It is one study with single runs. The VQA gain is under one point and the localisation effect depends on the task. NV-Reason-CT unfreezes its encoder at a tenth of the base rate without a comparison.

## 6. Design choices adopted without ablation

**In short.** Most of what goes into a CT model’s training recipe is a design decision, not a tested result. NV-Reason-CT is a careful example. It decides which data may count as evidence that a finding is absent. It limits one dataset to the questions its reports can answer. It adds examples of refusing invalid scans, and it splits learning rates by component. Each choice has a sound reason, but the paper does not test any of them against an alternative. It also evaluates only the final model, so the contribution of each stage is unknown. They are reasonable defaults rather than findings.

### NV-Reason-CT’s data decisions

NV-Reason-CT’s training data are built with several rules that act as data hygiene, choices about which examples are allowed to teach what.

- *Masking unknown negatives.* Negative labels were used only when the relevant region was fully covered; for limited or unknown coverage, an unmentioned finding was masked rather than treated as absent [Myronenko et al. 2026, Section 4.2 Data Curation]. An unmentioned finding in a scan that does not show the organ is not evidence of absence. Treating it as absent would teach false negatives.
- *Restricting a source to what it supports.* CancerVerse reports describe cancers and omit most organs: because most anatomical structures are not mentioned, these reports are not suitable as targets for structured report generation; we therefore use CancerVerse only for targeted VQA (visual question answering) on the available cancer-related abnormalities [Myronenko et al. 2026, Section 4.1 Datasets].
- *Refusals.* Two small safety-oriented training sets were added [Myronenko et al. 2026, Section 4.2 Data Curation]. The second pairs CT interpretation prompts with invalid, non-CT, or anatomically mismatched 3D inputs and teaches the model not to hallucinate a CT reading [Myronenko et al. 2026, Section 4.2 Data Curation]. The paper does not give their size or share of the mixture, and does not report a refusal rate on invalid inputs, with or without these sets.
- *Synthetic reasoning.* Direct expert reasoning supervision comes from a limited set of recorded and transcribed CT interpretations; the expanded corpus includes synthetic narrated interpretations derived from source reports using these expert examples [Myronenko et al. 2026, Section 6 Limitations]. The proportion of synthetic to transcribed reasoning is not given, nor its effect.
- *Task variety.* The training mixture includes region-specific and generic structured-report prompts, expert and report-derived synthetic reasoning examples, concise report-planning rationales, abnormality lists, binary and section-specific questions, location, laterality, and severity questions, single- and multi-turn follow-ups, and refusal examples [Myronenko et al. 2026, Section 3.6 Supervised fine-tuning]. The paper lists the tasks but gives no per-task counts or sampling weights.

None of these choices is ablated, and there is no general-domain replay: the corpus is CT only, and no general-language or general-image benchmark is reported. The stages, supervised fine-tuning (SFT) and then GRPO (Group Relative Policy Optimization), are not ablated either. The resulting GRPO checkpoint is used in the reported evaluations [Myronenko et al. 2026, Section 3.7 Group Relative Policy Optimization], so the paper cannot say how much GRPO added over SFT. That question is answered for other systems (Astra, UniReason-Med, §5), not for this one.

A related cleaning step belongs to evaluation, not training: the original 3,039-case validation manifest was revised to 3,002 cases after 37 non-chest volumes, predominantly head CTs, were excluded [Myronenko et al. 2026, Table 2]. It is sometimes counted among anti-drift and data-hygiene controls, but it corrects the test set (P4.4) and leaves training unchanged.

### MedGemma’s replay and Astra’s encoder

MedGemma’s mixtures are its main anti-forgetting device. For the encoder, to retain SigLIP’s existing performance, its original training data (e.g., WebLI) were retained and medical data was mixed with 2% weight [Sellergren et al. 2025, Section 2.2 Modeling Methodology, ‘Vision Encoder Enhancement for MedGemma’]; for the language model, we did not introduce further medical text-only data in this step, as the original Gemma 3 mixture was already general-purpose and large [Sellergren et al. 2025, Section 2.2 Modeling Methodology, ‘Multimodal Decoder Pretraining’]. Both are stated as design. Neither weight is compared with another in the report, so the statement that the 2% weight preserves general visual representations describes the intent, not a measured effect. For the post-training stage the report states one comparative finding, about reinforcement learning (RL): for multimodal training, we found that RL enables better generalisation compared to supervised fine-tuning [Sellergren et al. 2025, Section 2.2 Modeling Methodology, ‘Post-training’], without numbers in the text. MedGemma 1.5’s encoder is frozen, so its weights cannot forget. This says nothing about whether the language model can still use general visual features after its own training.

Astra uses Merlin, a 3D CT pretrained model, as the visual encoder [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.2 Model architecture’] with the language component of Qwen2.5-VL, while removing its original 2D visual encoder [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.2 Model architecture’]. Merlin’s pretraining on electronic health records (EHR) and reports belongs to Merlin and is reused; it is not a first stage of Astra’s own training. Whether Astra freezes the encoder during SFT is not stated in the text read here.

## 7. Strength of the evidence

**In short.** The general claim that CT models now train in several stages is true as a description of practice. The claim that this, together with mixing in general data, refusals, and contrastive losses, is essential goes beyond the evidence. One CT study compares staged with mixed training and one tests a contrastive loss; none tests general-data replay or refusal examples. The broader literature, from text models and general vision–language models, does show that forgetting is real and that small amounts of replay usually reduce it.

The table checks common claims about CT training recipes, and this lecture’s own main statements, against the sources read.

| Claim | Evidence | Strength |
|----|----|----|
| CT vision–language models (VLMs) train in several stages (alignment, multi-task supervised fine-tuning (SFT), reinforcement learning (RL)) | NV-Reason-CT (SFT, GRPO: Group Relative Policy Optimization), Astra (SFT, GRPO), RadSight (4 stages), UniReason-Med (SFT, GRPO), MedGemma 1.5 (pretraining, distillation, and RL), CT-CHAT, M3D, Med3DVLM | Descriptive: true of the systems read. Not all have an alignment stage (NV-Reason-CT, UniReason-Med, MedGemma 1.5 do not), and the replacement of single-stage report fine-tuning is not tested against single-stage training in most |
| A staged curriculum beats joint training on the same data | RadSight appendix (+20.8 CT-RATE F1); Hulu-Med figure | One CT study, figure only, single runs, budget and learning rates of the joint arm not stated. Merlin (encoder pretraining): joint ≥ staged |
| Intermediate perception and diagnosis data help report generation | RadSight Table 5: 15.90 → 36.45 CT-RATE F1 | One study, single runs; separates data, not order |
| A projector-only first stage is needed | CT-CHAT ablation (“minimal impact”); Prismatic vs Cambrian disagree | Not established |
| Unfreezing the CT encoder in fine-tuning helps | M3D-LaMed: closed-ended visual question answering 74.96 → 75.78; localisation: up to +29.25% on the box-output task, inconsistent on the box-input task | One study, single runs, small and task-dependent gain |
| SFT then RL beats either alone | UniReason-Med Table 5 (3D 83.8 vs 70.2 and 69.3); Astra (0.4870 → 0.5502, non-overlapping 95% confidence intervals) | Two studies; Astra’s reward is close to an evaluation metric (P4.2) |
| Joint 2D+3D SFT beats 3D only at a matched budget | UniReason-Med Table 1 (61.2 → 70.2 on 3D visual question answering) | One study, matched steps, single runs, slice-serialised 3D |
| Medical fine-tuning erodes general abilities | VILA-M3 (−3.8 to −23.3 points); MedGemma 1.5 (MMLU Pro 39.1 → 33.8); VILA (MMLU 46.0 → 28.8 with captions) | Shown, size varies with model and recipe; VILA-M3 *had* text replay; not shown for any CT-only system |
| Small replay reduces forgetting | Continual-T0 (0.25–1% rehearsal); Ibrahim et al. (1% replay); VILA (text SFT recovers MMLU); Prismatic (language data and safety) | Consistent in text and general VLMs; untested in CT |
| Hulu-Med: 3:1 medical:general and 1:1 text:multimodal are optimal, and omitting any quadrant degrades clinical performance | Hulu-Med figure | Figure only; the ablation removes three quadrants, not medical multimodal; released mixture is ~5:1 and ~0.6:1 |
| Refusal examples are essential | NV-Reason-CT includes them | No ablation or refusal measurement in any CT paper read |
| Contrastive anti-drift regularisation is essential | MLMI grid: 4.78 → 5.65 (validation) | One study, single runs, validation-set optimum; most of the gain with the stage-1 term alone |

### Missing experiments

Three experiments would settle most of these claims for CT.

1.  *General-domain replay.* Train the same CT recipe with 0%, 1%, 5%, and 20% general text and general image data. Measure CT report metrics, a general text benchmark, and instruction following before and after. No CT paper read here does this.
2.  *Refusals.* Train with and without the refusal sets, and report the rate of refusal on invalid inputs (non-CT, wrong anatomy) and the rate of false refusal on valid ones.
3.  *Stages against joint training at a matched budget.* Run the RadSight comparison with the same number of steps, a tuned learning rate for each arm, and several seeds.

Each costs a few full training runs at the scale of the recipe. For a 4B model with about 550,000 examples, that is the cost of the original run per arm.

## 8. Summary and defaults

**In short.** Train in stages when the parts are new to each other, keep a little old data in each new stage, measure what might be lost, and treat most published recipes as one working choice among many.

- A stage is a choice of trainable blocks, learning-rate multipliers, data mixture, loss, and length (§1). Per-block learning rates (NV-Reason-CT: 0.1×, 5×, 1×) can replace a frozen alignment stage, and in CT the alignment stage made little difference where it was tested (CT-CHAT).
- A mixture is a set of sampling weights. Its consequences show up in effective epochs. MedGemma’s 10% medical weight means 90% of updates on general data. RadSight’s last stage repeats each report example about 5.8 times (§2).
- Forgetting in VLMs has several targets: text knowledge, general vision, safety behaviour, and, in the MLMI sense, use of the image (§3). It is measured in general and generalist medical models (VILA, VILA-M3, MedGemma), not in the CT-specific systems read.
- Anti-drift methods share one form, a new loss plus a weighted hold on the old model or data, or a hard constraint (§4). Their weights are rarely varied.
- Controlled CT evidence exists for intermediate perception and diagnosis data (RadSight), SFT followed by RL (UniReason-Med, Astra), joint 2D+3D data at a matched budget (UniReason-Med), report harmonisation (Astra), and a contrastive auxiliary loss (MLMI). For general replay and refusals there is none (§5–§7).

**Defaults for a new CT VLM, with the reason for each.**

| Choice | Default | Reason | What to measure |
|----|----|----|----|
| New projector between pretrained parts | per-block learning rates (projector ≥ 5× base, encoder ≤ 0.1×); a short projector-only stage if the rates cannot be separated | avoids distorting pretrained features; projector-only stage not shown to matter in CT | a short run with and without the stage |
| Encoder | train at a low rate if CT-specific and data are plentiful; freeze otherwise | general-domain evidence conflicts; one CT study (M3D-LaMed) finds a small, task-dependent gain from unlocking | report metrics, and a probe of the encoder’s features before and after |
| Intermediate tasks | include perception and diagnosis supervision before or with reports | RadSight Table 5 | per-stage evaluation |
| Replay between stages | 10–20% of earlier-stage data | RadSight’s setting; small replay works in text models | earlier-stage metrics at the end |
| General-domain data | a few percent of general text instructions, more if the model must chat | VILA, Prismatic, Continual-T0 | a general text benchmark and refusal tests before and after |
| Refusals | include a small set; measure refusal and false-refusal rates | no CT ablation | rates on invalid and valid inputs |
| RL stage | KL to the SFT model (Astra; NV-Reason-CT uses none); consider mixing SFT data into RL | InstructGPT’s PPO-ptx | metrics not used in the reward (P4.2, P4.4) |

## 9. Open questions

1.  *Is the order or the data responsible?* RadSight’s stage ablation varies the data. Its curriculum-against-joint comparison varies the order, but without a stated budget. A matched-budget test with several seeds would separate the two.
2.  *How much general-domain data does a CT assistant need?* No CT paper read here varies it, and none reports general text or safety benchmarks before and after. The answer probably depends on whether the model is a report generator or a conversational assistant.
3.  *Should the CT encoder be unfrozen?* NV-Reason-CT trains it at a tenth of the base rate. MedGemma 1.5 freezes its encoder. Prismatic and Cambrian disagree in the general domain. M3D-LaMed finds a small, task-dependent gain from unlocking, in single runs. A CT comparison with a linear probe of encoder features before and after would show whether end-to-end SFT improves or distorts them.
4.  *What do refusal examples buy?* Neither the refusal rate nor the false-refusal rate on valid scans is reported.
5.  *Does the RL stage forget what SFT taught?* A KL penalty to the SFT model limits drift in the output distribution. Astra’s RL comparison is judged on report metrics only, and NV-Reason-CT reports no SFT-only checkpoint. UniReason-Med compares SFT with SFT followed by RL on visual question answering and localisation, and both improve, but not on refusals or general tasks. For multi-task CT report generators, per-task metrics after SFT and after RL (question answering, localisation, refusals) would show whether optimising a report reward trades other skills away.
6.  *Can mixture weights for CT be chosen automatically?* DoReMi and mixing laws were developed for text pretraining at billions of tokens. Whether a proxy model or a fitted law can predict a good CT task mixture at hundreds of thousands of examples is untested.

## 10. Check yourself

1.  In Hulu-Med’s stage 1, which parts are trained? In LLaVA’s stage 1?
2.  NV-Reason-CT’s base SFT learning rate is $2\times10^{-5}$. What rates do its encoder, projector, and language model receive, and what is the ratio of the fastest to the slowest?
3.  Why does MedGemma’s language-model pretraining keep the original Gemma 3 data? What share of its updates came from medical data, and how many times was each medical example seen?
4.  RadSight’s stage 4 replays 10% of stage 2 and 20% of stage 3. How many replayed examples is that, how many times is each report example repeated per epoch, and what share of the stage are the reports?
5.  Write EWC, KL to a reference, and PPO-ptx in the form $\mathcal L_{\text{new}} + \lambda R$. Which of them refers to the model before the current stage, and which to the pretraining data?
6.  Why might a randomly initialised projector harm a pretrained encoder if both train from step one? Name two ways to prevent it.
7.  Does NV-Reason-CT show that its GRPO stage improves over SFT? Which CT papers do test SFT against SFT followed by RL?
8.  Which CT study compares a staged curriculum with joint mixed training? What would you need to know about the joint arm to trust the 20.8-point gap?
9.  VILA-M3 8B’s general average fell from 71.1 to 60.5. The authors call the drop 11%. Is that relative or absolute? Was VILA-M3 trained without any replay?
10. In the MLMI grid, the purely generative baseline scores 4.78 and the optimum 5.65. What does the cell λ₁ = 0.1, λ₂ = 0 show, and why is 5.65 an optimistic estimate?
11. Hulu-Med reports 3:1 medical to general as optimal. What is the ratio in its released 16.7M-sample corpus?
12. Specify an experiment that tests whether general-domain replay is needed for a CT report generator.

Answers

1.  Hulu-Med: the vision encoder and the projector, with the language model frozen. LLaVA: the projection matrix only.
2.  Encoder $0.1\times$: $2\times10^{-6}$, projector $5\times$: $10^{-4}$, and language model $1\times$: $2\times10^{-5}$. Ratio 50.
3.  To replay general text and image data so the decoder keeps its general abilities while it adapts to the new vision encoder. The authors say the Gemma 3 mixture was already general-purpose and large. With a 10% weight, about 10% of updates were medical, and about 5 epochs over the medical data were run, so each medical example was seen about five times (our arithmetic: $N\approx 50\,n_{\text{med}}$).
4.  $0.1\times4.56\text{M} + 0.2\times3.00\text{M} = 1.056\text{M}$ replayed examples. The 0.363M report examples are cycled up to 1.056M, about 2.9 repeats per epoch (5.8 over two epochs), and make up half of the 2.112M-example stage.
5.  EWC: $R = \sum_i \tfrac12 F_i(\theta_i-\theta^*_i)^2$, KL: $R = D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\text{ref}})$, and PPO-ptx: the KL term plus $-\gamma\,\mathbb E_{\mathcal D_{\text{pretrain}}}\log\pi_\theta$. EWC and KL refer to an earlier model ($\theta^*$, the SFT policy); PPO-ptx’s second term refers to the pretraining data.
6.  Its early outputs are noise to the language model and the large early gradients flow into the pretrained blocks, distorting their features (the LP-FT argument). Prevention: train the projector alone first (LLaVA), or give the pretrained blocks much lower learning rates than the projector (NV-Reason-CT).
7.  No: only the GRPO checkpoint is evaluated. UniReason-Med (Table 5) and Astra (SFT model against the GRPO model, with bootstrap intervals) do.
8.  RadSight, in an appendix. Whether the joint arm had the same number of steps, a learning rate tuned for it, the same replay and data, and how many seeds were run. None is stated.
9.  Absolute: 71.1 − 60.5 = 10.6 points; relative, 14.9%. It was not unregularised: it included a small medical text corpus to protect the language model, but no general-domain replay.
10. A contrastive loss in stage 1 alone already gives 5.35, so most of the gain over 4.78 does not need the stage-2 term. 5.65 is the best of 28 single-run cells, picked and reported on the same validation set. The test score is 5.49.
11. 13.9M medical to 2.8M general, about 5:1 (and 6.4M text to 10.3M multimodal, about 0.6:1).
12. One option: (i) fix a CT recipe (e.g. a 4B model, a fixed number of steps), (ii) train with 0%, 1%, 5%, and 20% general instruction data at compute-equivalent replay, and (iii) three seeds each. Measure CT report metrics (P4.4), a general text benchmark, instruction following, and refusal rates on harmful and invalid inputs, before and after. The question is answered if the CT metrics do not fall and the general metrics are retained at some small fraction.

## References

- Bai et al. 2024. M3D: Advancing 3D Medical Image Analysis with Multi-Modal Large Language Models. https://arxiv.org/abs/2404.00578
- Biderman et al. 2024. LoRA Learns Less and Forgets Less. https://arxiv.org/abs/2405.09673
- Blankemeier et al. 2024. Merlin: A Computed Tomography Vision-Language Foundation Model and Dataset. https://arxiv.org/abs/2406.06512
- Chen et al. 2026b. UniReason-Med: A Shared Grounded Reasoning Interface for 2D-to-3D Transfer in Medical VQA. https://arxiv.org/abs/2606.11740
- Goodfellow et al. 2013. An Empirical Investigation of Catastrophic Forgetting in Gradient-Based Neural Networks. https://arxiv.org/abs/1312.6211
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Ibrahim et al. 2024. Simple and Scalable Strategies to Continually Pre-train Large Language Models. https://arxiv.org/abs/2403.08763
- Jiang et al. 2025. Hulu-Med: A Transparent Generalist Model towards Holistic Medical Vision-Language Understanding. https://arxiv.org/abs/2510.08668
- Karamcheti et al. 2024. Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models. https://arxiv.org/abs/2402.07865
- Kirkpatrick et al. 2016. Overcoming catastrophic forgetting in neural networks. https://arxiv.org/abs/1612.00796
- Kumar et al. 2022. Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution. https://arxiv.org/abs/2202.10054
- Li et al. 2023c. LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day. https://arxiv.org/abs/2306.00890
- Lin et al. 2023b. VILA: On Pre-training for Visual Language Models. https://arxiv.org/abs/2312.07533
- Liu et al. 2023a. Visual Instruction Tuning. https://arxiv.org/abs/2304.08485
- Liu et al. 2026a. RadSight: Towards Perceptually Reliable Multimodal Radiology Image Understanding. https://arxiv.org/abs/2607.22293
- Luo et al. 2023. An Empirical Study of Catastrophic Forgetting in Large Language Models During Continual Fine-tuning. https://arxiv.org/abs/2308.08747
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Nath et al. 2025 (VILA-M3). VILA-M3: Enhancing Vision-Language Models with Medical Expert Knowledge. https://openaccess.thecvf.com/content/CVPR2025/papers/Nath_VILA-M3_Enhancing_Vision-Language_Models_with_Medical_Expert_Knowledge_CVPR_2025_paper.pdf
- Ouyang et al. 2022. Training language models to follow instructions with human feedback. https://arxiv.org/abs/2203.02155
- Rolnick et al. 2018. Experience Replay for Continual Learning. https://arxiv.org/abs/1811.11682
- Scialom et al. 2022. Fine-tuned Language Models are Continual Learners. https://arxiv.org/abs/2205.12393
- Sellergren et al. 2025. MedGemma Technical Report. https://arxiv.org/abs/2507.05201
- Sellergren et al. 2026. MedGemma 1.5 Technical Report. https://arxiv.org/abs/2604.05081
- Shukla et al. 2026 (MLMI). A Unified 3D Vision-Language Framework for Structured Multi-Study Volumetric Report Generation. https://papers.miccai.org/miccai-2026-sat/paper/MLMI_016.pdf
- Soviany et al. 2021. Curriculum Learning: A Survey. https://arxiv.org/abs/2101.10382
- Tong et al. 2024. Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs. https://arxiv.org/abs/2406.16860
- Wang et al. 2026b. Astra: a generalizable report generation foundation model for 3D computed tomography. https://arxiv.org/abs/2605.31437
- Wortsman et al. 2021. Robust fine-tuning of zero-shot models. https://arxiv.org/abs/2109.01903
- Xie et al. 2023. DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining. https://arxiv.org/abs/2305.10429
- Xin et al. 2025. Med3DVLM: An Efficient Vision-Language Model for 3D Medical Image Analysis. https://arxiv.org/abs/2503.20047
- Ye et al. 2024. Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance. https://arxiv.org/abs/2403.16952
- Zhai et al. 2023b. Investigating the Catastrophic Forgetting in Multimodal Large Language Models. https://arxiv.org/abs/2309.10313
