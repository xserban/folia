# Reinforcement-learning post-training for radiology report generation: GRPO, DPO, reward design, reward hacking and calibrated confidence

Source: https://xserban.github.io/folia/ct-vlm/posts/p4-2-rl/ · Version 0.6 (2026-12-07) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Gundersen et al. 2025, Abstract], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 65 minutes at the default depth. This lecture is part of a series on 3D CT vision–language models. It sits beside P4.1 (training curricula), P4.3 (agentic systems), P4.4 (evaluation of generated reports) and P4.5 (production systems), and reuses results from P3.1 (thinking versus direct answers), P3.2 (adaptation regimes) and P3.3 (failure modes and the calibration of token probabilities).*

## Introduction

A 3D CT vision–language model (VLM) is usually trained in the way P3.2 describes: the reference report is fed in, and the model learns to predict each next token from the image tokens and the tokens before it. This supervised fine-tuning (SFT) makes the model write reports that look like the training reports. It does not score the report as a whole. A report that says “no pleural effusion” where the reference says “small right pleural effusion” may differ from it by only a few tokens; a report that paraphrases every sentence correctly may differ in almost all of them. The authors of RadVLM-GRPO put it in one line: SFT optimises next-token prediction without evaluating answer quality [Gundersen et al. 2025, Abstract].

Since 2025 a second training stage has been added to several medical VLMs to close this gap. The model writes several reports for the same scan. A program scores each report as a whole (the *reward*). The model is then updated so that the better-scored reports become more likely. This is reinforcement learning (RL) after SFT, in the form popularised for language models by group relative policy optimisation (GRPO). A related family, direct preference optimisation (DPO), learns from fixed pairs of a preferred and a rejected report instead of sampling new ones during training.

What the model learns then depends on the score. A reward that counts matched findings can be raised by listing findings without saying where they are. One that counts matched sentences can be raised by adding normal statements. One that compares word overlap can be raised by copying the reference style. When a model learns to raise the score without improving the report, we speak of *reward hacking*. The same machinery can also train a model to say how sure it is of each sentence, if the reward makes stating the true chance of being right the best strategy.

The background section introduces the vocabulary of RL for language models and the objective regularised by the Kullback–Leibler (KL) divergence. §1 derives GRPO from the policy gradient and proximal policy optimisation (PPO), with its variants. §2 builds rewards for reports, family by family, with the reward of one CT system worked out in numbers. §3 covers offline preference optimisation. §4 collects the reward-hacking cases reported in radiology and the normality-padding experiment on AMOS-MM. §5 deals with stability: the KL penalty, the reference model, and length. §6 shows how RL can calibrate stated confidence. §7 reads the evidence for what RL adds over SFT, separating 3D CT from chest X-ray and from 2D question answering. Several of these results are narrower than they are often summarised (chest X-ray rather than CT, 2D questions rather than 3D reports, or a gain without a control), and the text states the scope of each.

**Running example.** NV-Reason-CT’s GRPO stage. After end-to-end SFT, the model writes a structured chest or abdominal CT report followed by a list of findings. GRPO uses region-specific abnormality labels and output-structure requirements to optimise finding agreement and report organisation [Myronenko et al. 2026, Section 3.1 Overview]. Its reward has three terms, which we compute for four reports of one chest CT in §1 and §2.

**Related lectures.** Whether a model should write out its reasoning before the report (“thinking”) is P3.1. Which parameters to train is P3.2 (several RL stages here use LoRA). Hallucination, template collapse, and the calibration of token probabilities are P3.3. Staged SFT curricula are P4.1. Report metrics, including those used as rewards here, and how well they agree with radiologists are P4.4. The GPU memory of sampling many reports per scan, and prefix caching of the shared visual tokens, are P4.5.

## Background: rewards, policies, and the policy gradient

**In short.** In RL language, the report generator is a *policy*: given a scan and a prompt, it assigns a probability to every possible report and samples one. A *reward* is a number that a program gives to a whole report, for example the fraction of the reference findings it mentions. RL changes the model so that reports with high rewards become more probable. One update works as follows: sample a report, compare its reward with what was expected, and push the probability of that report up if it did better than expected and down if it did worse. To stop the model from drifting into strange text that happens to score well, the training also penalises it for moving far from the model it started from.

This section introduces the terms the rest of the lecture uses. Readers who know REINFORCE, baselines, and KL-regularised fine-tuning from RL from human feedback (RLHF) can skip to §1.

### Policy, sample, reward

Write $x$ for the input (the CT volume’s visual tokens and the instruction) and $y = (y_1, \dots, y_T)$ for a report of $T$ tokens. The VLM defines a probability for every report,

$$
\pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(y_t \mid x, y_{<t}),
$$

and in RL language this distribution is the policy: a rule for choosing actions (here, tokens) given a state (here, the scan and the tokens so far). Sampling a report from it is called a rollout. A reward $r(x, y)$ is a number computed from the finished report, usually by comparing it with the reference report $y^\star$ written by a radiologist. The goal is to maximise the expected reward,

$$
J(\theta) = \mathbb E_{x}\, \mathbb E_{y \sim \pi_\theta(\cdot \mid x)}\big[r(x, y)\big].
$$

SFT minimises something else: the cross-entropy of the reference tokens under teacher forcing, $-\sum_t \log \pi_\theta(y^\star_t \mid x, y^\star_{<t})$. Every token of the reference counts the same, whether it carries a finding (“effusion”), a laterality (“right”), or a function word. Two reports that differ from the reference in the same number of tokens get similar losses, whatever those tokens mean. A reward computed from the whole report can weigh what matters clinically, but only if it is designed to.

### The policy gradient

The reward is computed from text, by programs that are not differentiable with respect to the model’s weights (a label extractor, a set comparison, an LLM judge). The policy gradient avoids differentiating it. Its estimator, known as REINFORCE, is

$$
\nabla_\theta J = \mathbb E_{y \sim \pi_\theta}\Big[\big(r(x, y) - b(x)\big)\, \nabla_\theta \log \pi_\theta(y \mid x)\Big],
$$

where $b(x)$ is a *baseline* that may depend on the input but not on the sampled report. The baseline does not change the expected gradient, because $\mathbb E_{y \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y \mid x)] = \sum_y \nabla_\theta \pi_\theta(y \mid x) = \nabla_\theta 1 = 0$, but a good baseline reduces the variance of the estimate a great deal. Rennie and colleagues’ self-critical sequence training (SCST) for image captioning utilises the output of its own test-time inference algorithm to normalise the rewards it experiences [Rennie et al. 2016, Abstract]: the baseline is the reward of the greedy-decoded caption (Rennie et al. 2016).

**Worked example.** Suppose that for one scan the model writes report A with probability 0.3 and report B with probability 0.7, and their rewards are 1.0 and 0.2. The expected reward is $0.3 \times 1.0 + 0.7 \times 0.2 = 0.44$. With the expected reward as baseline, sampling A gives the weight $1.0 - 0.44 = +0.56$ on $\nabla \log \pi(A)$, which raises A’s probability; sampling B gives $0.2 - 0.44 = -0.24$, which lowers B’s. Without a baseline both weights would be positive (1.0 and 0.2), and the update would push up whichever report happened to be sampled. Only the different sizes of the pushes would, on average, favour A. The quantity $r - b$ is called the advantage: how much better than expected this sample was.

### Early RL for reports

Radiology report generation used policy gradients before the 2025 methods. Miura and colleagues introduced two rewards, one that encourages the system to generate radiology domain entities consistent with the reference, and one that uses natural language inference to encourage these entities to be described in inferentially consistent ways [Miura et al. 2020, Abstract] and reported that their system substantially improved the F1 score of a clinical information extraction performance by +22.1 [Miura et al. 2020, Abstract] on chest X-ray (Miura et al. 2020). Delbrouck and colleagues proposed the RadGraph reward, to further improve the factual completeness and correctness of generated radiology reports [Delbrouck et al. 2022, Abstract]. Both used SCST, with one sampled report per image. REVA-PO’s authors describe the limitation: because SCST samples only a single response per prompt, it suffers from high-variance gradients and restricted exploration [Guo et al. 2026a, Section 2.1 Chest X-ray Report Generation]. Sampling a group of reports per image, as GRPO does (§1), is the main change since.

### Staying close to the starting model

A reward computed by a program is valid only for the kind of text it was designed for. An extractor tuned on radiologists’ reports may misread a run of medical terms without grammar. An LLM judge may favour long answers. RLHF therefore adds a penalty on the KL divergence between the trained policy and a frozen reference model $\pi_{\text{ref}}$, usually the SFT model:

$$
\max_\theta\ \mathbb E_{x,\, y \sim \pi_\theta}\big[r(x, y)\big] - \beta\, \mathrm{KL}\big(\pi_\theta(\cdot \mid x)\,\big\|\,\pi_{\text{ref}}(\cdot \mid x)\big).
$$

Ziegler and colleagues added this term to keep π from moving too far from ρ [Ziegler et al. 2019, Section 2 Methods] (their $\rho$ is the pretrained model), noting that it prevents the policy from moving too far from the range where r is valid [Ziegler et al. 2019, Section 2 Methods]. InstructGPT’s authors write that we add a per-token KL penalty from the SFT model at each token to mitigate over-optimisation of the reward model [Ouyang et al. 2022, Section 3.5 Models, ‘Reinforcement learning (RL)’]. The coefficient $\beta$ sets the exchange rate between reward and distance. In the radiology papers of this lecture a fixed $\beta$ ranges from 0 to 0.04, and REVA-PO’s per-response $\beta$ from 0.05 to 0.15 (§1, §5).

## 1. From PPO to GRPO

**In short.** GRPO trains on groups. For one scan, the model writes several reports (4 to 16 in the radiology papers). Each gets a reward. Each report’s reward is compared with the group’s average. Reports above the average are made more likely, reports below it less likely, in proportion to how far they are from the average measured in units of the group’s spread. Two limits apply to each update: the change in any token’s probability is capped (the “clip”), and, in most papers, a penalty keeps the model close to where it started. Figure 1 shows one group of four reports for one chest CT. If all reports in a group get the same reward, the group gives no training signal.

### PPO: the clipped ratio and the value model

Proximal policy optimisation (PPO) (Schulman et al. 2017) is the algorithm InstructGPT used. It reuses each batch of samples for several gradient steps, which requires correcting for the fact that the samples came from the policy before the update, $\pi_{\theta_{\text{old}}}$. For token $t$ it uses the probability ratio $\rho_t(\theta) = \pi_\theta(y_t \mid x, y_{<t}) / \pi_{\theta_{\text{old}}}(y_t \mid x, y_{<t})$ and maximises

$$
\mathcal J_{\text{PPO}} = \mathbb E_t\Big[\min\big(\rho_t A_t,\ \operatorname{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon)\,A_t\big)\Big],
$$

where $\mathbb E_t$ is the average over all tokens of the batch. Clipping the ratio removes the incentive for moving rt outside of the interval \[1- ϵ, 1+ ϵ\] [Schulman et al. 2017, Section 3 Clipped Surrogate Objective], and the minimum makes the objective a pessimistic estimate (i.e., lower bound) of the performance of the policy [Schulman et al. 2017, Section 1 Introduction]. The advantage $A_t$ comes from a learned value function, a second network that predicts the expected future reward at each token. For language models this is expensive and awkward: the value function employed in PPO is typically another model of comparable size as the policy model, it brings a substantial memory and computational burden [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’], and usually only the last token is assigned a reward score by the reward model, which may complicate the training of a value function that is accurate at each token [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’].

### GRPO: the group as baseline

Group relative policy optimisation was introduced with DeepSeekMath: GRPO foregoes the critic model, instead estimating the baseline from group scores, significantly reducing training resources [Shao et al. 2024, Section 1 Introduction]. For each input $x$ it samples $G$ outputs $y_1, \dots, y_G$ from $\pi_{\theta_{\text{old}}}$, scores them $r_1, \dots, r_G$, and gives every token of output $i$ the same advantage:

$$
A_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G)}.
$$

The objective has the same form as PPO’s, averaged over the group, with the KL term inside the loss:

$$
\mathcal J_{\text{GRPO}} = \mathbb E\Big[\tfrac{1}{G}\textstyle\sum_{i=1}^{G} \tfrac{1}{|y_i|}\sum_{t=1}^{|y_i|} \Big(\min\big(\rho_{i,t} A_i,\ \operatorname{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\,A_i\big) - \beta\, \hat D_{\text{KL}}\Big)\Big].
$$

Two details differ from RLHF-style PPO. Instead of adding KL penalty in the reward, GRPO regularises by directly adding the KL divergence between the trained policy and the reference policy to the loss [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’], and the per-token divergence is estimated as

$$
\hat D_{\text{KL}} = \frac{\pi_{\text{ref}}(y_{i,t} \mid \cdot)}{\pi_\theta(y_{i,t} \mid \cdot)} - \log \frac{\pi_{\text{ref}}(y_{i,t} \mid \cdot)}{\pi_\theta(y_{i,t} \mid \cdot)} - 1,
$$

the following unbiased estimator (Schulman, 2020) [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’], which is guaranteed to be positive [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’]. Writing $u = \pi_{\text{ref}}/\pi_\theta$, the estimator is $u - \log u - 1 \geq 0$, zero only when the two probabilities agree. RadVLM-GRPO’s configuration names it `low_var_kl` [Gundersen et al. 2025, Appendix E verl parameters].

### Worked group: four reports for one chest CT

Take a chest CT whose reference finding set is {pleural effusion, lung nodule, emphysema}, and NV-Reason-CT’s reward $R = 2.0\,r_{\text{set}} + 0.5\,r_{\text{struct}} + r_{\text{len}}$ (computed term by term in §2). Four sampled reports, shown in Figure 1:

| Report | Findings listed | Set F1 | Structure | Length (tokens) | Length penalty | Reward $R$ |
|----|----|----|----|----|----|----|
| A | effusion, nodule, emphysema | 1.000 | 1.00 | 600 | 0 | 2.500 |
| B | effusion, nodule, atelectasis | 0.667 | 1.00 | 600 | 0 | 1.833 |
| C | effusion | 0.500 | 0.90 (impression not numbered) | 150 | −0.167 | 1.283 |
| D | (no valid answer block) | 0 | 1.00 | 1,000 | −0.333 | 0.167 |

The group mean is 1.446 and the standard deviation (dividing by $G = 4$) is 0.855, so the GRPO advantages are $+1.23$, $+0.45$, $-0.19$, and $-1.50$. A and B become more likely, C slightly less, D much less. Note what the update rewards in B: two of three findings right and one wrong still lies above the group mean. Advantages are relative: in a group where every report scored like B, B’s advantage would be zero.

**Figure 1.** One GRPO group of four reports for one chest CT. Left: rewards (slate) and the group mean (dashed). Right: advantages, teal for reports made more likely and magenta for reports made less likely. Defaults are the four reports of the worked example (rewards 2.500, 1.833, 1.283, 0.167; GRPO advantages 1.23, 0.45, −0.19, −1.50). Switch to Dr. GRPO (mean only) or RLOO (leave-one-out mean) to compare the baselines. *Try:* press “all equal”: every advantage becomes 0, and the group contributes no gradient. Then set the rewards to 1.01, 1.00, 1.00, and 0.99: GRPO turns differences of 0.01 into advantages of ±1.39.

#### Variants: DAPO, Dr. GRPO, and RLOO (research level)

Three later papers changed parts of GRPO, and the radiology systems borrow from them.

- *Clip-higher (DAPO).* Yu and colleagues observed the entropy collapse phenomenon: the entropy of the policy decreases quickly as training progresses [Yu et al. 2025, Section 3.1 Raise the Ceiling: Clip-Higher]. Sampled reports become nearly identical and the group stops carrying information. They traced part of it to the symmetric clip: the upper clip can restrict the exploration of the policy, where making an ‘exploitation’ token more probable is much easier yet the probability of an unlikely ‘exploration’ token is too tightly bounded to be uplifted [Yu et al. 2025, Section 3.1 Raise the Ceiling: Clip-Higher]. A token with probability 0.01 can rise only to 0.0128 per update with $\varepsilon = 0.28$, against 0.012 with 0.2. Their fix is separate bounds $\varepsilon_{\text{low}}$ and $\varepsilon_{\text{high}}$. RadVLM-GRPO, NV-Reason-CT, REVA-PO, and Musinguzi and colleagues all use 0.20 and 0.28.
- *Token-level averaging (DAPO).* The original GRPO algorithm employs a sample-level loss calculation, which involves first averaging the losses by token within each sample and then aggregating the losses across samples [Yu et al. 2025, Section 3.3 Rebalancing Act: Token-Level Policy Gradient Loss]. Dividing by each output’s own length gives every token of a short report more weight than a token of a long one. In the worked group, C has 150 tokens and A 600: each token of C counts four times as much as a token of A. DAPO divides by the total number of tokens in the group instead. REVA-PO adopts this to give each token equal weight and avoid downweighting long responses [Guo et al. 2026a, Section 3.3 Reinforcement Learning, ‘REVA-PO Objective’].
- *Dr. GRPO.* Liu and colleagues identify two biases. Dividing by length results in greater gradient updates for shorter responses, leading the policy to favour brevity in correct answers [Liu et al. 2025a, Section 3.1 GRPO Leads to Biased Optimization], while for negative advantages longer responses are penalised less due to their larger [Liu et al. 2025a, Section 3.1 GRPO Leads to Biased Optimization] length. Dividing by the group’s standard deviation means that questions with lower standard deviations (e.g., those that are too easy or too hard, with the outcome rewards being almost all 1 or 0) are given higher weights during policy updates [Liu et al. 2025a, Section 3.1 GRPO Leads to Biased Optimization]. Their remedy is removing the length and std normalisation terms [Liu et al. 2025a, Figure 1]. They also found that all of these implementations normalise the loss by response length [Liu et al. 2025a, Section 3.1 GRPO Leads to Biased Optimization], so the bias is in code as well as in papers.
- *RLOO.* Ahmadian and colleagues argue that many components of PPO are unnecessary in an RLHF context and that far simpler REINFORCE-style optimisation variants outperform both PPO and newly proposed “RL-free” methods such as DPO and RAFT [Ahmadian et al. 2024, Abstract]. In REINFORCE leave-one-out, the rewards for each sample can serve all other samples as a baseline [Ahmadian et al. 2024, Section 2.3 REINFORCE Leave-One-Out (RLOO)]. For report $i$ the baseline is the mean of the other $G-1$ rewards. The advantage is then $\tfrac{G}{G-1}$ times Dr. GRPO’s.

Written in the shared form, with per-token loss $\ell_{i,t} = \min(\rho_{i,t} A_i, \operatorname{clip}(\rho_{i,t}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}) A_i)$, the variants differ mainly in the advantage and the normaliser:

$$
\begin{aligned}
\text{GRPO:}\quad & A_i = \tfrac{r_i - \bar r}{\operatorname{std}(r)}, && \mathcal J = \tfrac{1}{G}\textstyle\sum_i \tfrac{1}{|y_i|}\sum_t \ell_{i,t},\\
\text{DAPO-style:}\quad & A_i = \tfrac{r_i - \bar r}{\operatorname{std}(r)}, && \mathcal J = \tfrac{1}{\sum_i |y_i|}\textstyle\sum_i \sum_t \ell_{i,t},\\
\text{Dr. GRPO:}\quad & A_i = r_i - \bar r, && \mathcal J = \tfrac{1}{G\,L_{\max}}\textstyle\sum_i \sum_t \ell_{i,t},\\
\text{RLOO:}\quad & A_i = r_i - \tfrac{1}{G-1}\textstyle\sum_{j \neq i} r_j, && \nabla\mathcal J = \tfrac{1}{G}\textstyle\sum_i A_i\, \nabla_\theta \log \pi_\theta(y_i \mid x)\ \ (\text{no ratio, no clip}),
\end{aligned}
$$

RLOO is a REINFORCE method: it takes one on-policy gradient step per batch, so its line is written as a gradient, with the whole report as one action. $L_{\max}$ is a constant that does not depend on the response (we use the maximum generation length). NV-Reason-CT uses a fifth combination: the mean is taken within the prompt group while σ_r is the standard deviation of rewards across the distributed batch [Myronenko et al. 2026, Section 3.7 Group Relative Policy Optimization], which avoids the per-group difficulty weighting.

### Settings in the radiology papers

| System | Modality, task | $G$ | $\beta$ (KL) | Clip | Learning rate | Reward | Trained parameters |
|----|----|----|----|----|----|----|----|
| NV-Reason-CT | 3D CT, structured report | 16 | 0 | 0.20 / 0.28 | 1e-6 | set F1 + structure + length | policy not split further (after end-to-end SFT of encoder, projector, and language model) |
| Astra | 3D CT, report | 8 | 0.004 | not stated | 1e-6 | regional FORTE, repetition gate | full policy |
| UniReason-Med | 2D and slice-serialised 3D, visual question answering (VQA) | 8 | no KL term in its objective | not stated | 1e-6 | answer + 0.5 × format; no box-overlap reward | RL not stated (SFT: language model only) |
| RadVLM-GRPO | chest X-ray, report and grounding | 8 | 0.01 | 0.20 / 0.28 | 1e-6 | −RadCliQ; soft-F1 boxes | not stated |
| SDR | chest X-ray, report | 8 | not stated | not stated | 2e-5 | format + Chamfer or Hausdorff | not stated |
| REVA-PO | chest X-ray, report | 4 (4–6 in an ablation) | adaptive per response, 0.05–0.12 (MIMIC-CXR), 0.05–0.15 (IU-Xray) | 0.20 / 0.28 | 3e-6 | BLEU-4 | projector (full) + LoRA on encoder and language model |
| Musinguzi et al. | chest X-ray, report with boxes | 8 | 0.04 | 0.20 / 0.28 | 1e-6 | box overlap (intersection over union, IoU) + gated RadGraph F1 on the reasoning trace; final report verified | not stated |
| ConRad | chest X-ray, confidence | not stated | not stated | not stated | 1e-5 | log score of GREEN | LoRA on the language model of 4-bit MedGemma 4B |
| MedVLM-R1 | 2D VQA (MRI, CT, X-ray) | 6 | repository default | repository default | repository default | format + answer | not stated |
| Med-R1 | 2D VQA, 8 modalities | 4 | not stated | not stated | not stated | format + answer | full (Med-R1: full parameter tuning) |

Sources for the table: NV-Reason-CT samples 16 completions per prompt at temperature 1.0 [Myronenko et al. 2026, Section 3.9 Training and implementation details], with ε_low = 0.20 and ε_high = 0.28 … and no explicit reference model Kullback–Leibler (KL) penalty (β = 0) [Myronenko et al. 2026, Section 3.7 Group Relative Policy Optimization]. Astra followed the R1-V framework with 8 rollouts per sample and a KL regularisation coefficient of 0.004 [Wang et al. 2026b, Section 4.5 Implementation details, ‘4.5.1 Training settings’]. RadVLM-GRPO uses 8 rollouts per prompt-image pair, a KL penalty coefficient of 0.01 and asymmetric clipping [Gundersen et al. 2025, Section 4.1 Training settings]. SDR lists Group size G : 8 [Gulluk et al. 2026, C.3 GRPO post-training - Parameters]. Musinguzi and colleagues apply a KL-divergence penalty with coefficient β=0.04 [Musinguzi et al. 2026, Implementation Details]. MedVLM-R1 sets Generation candidate number G is set to 6 [Pan et al. 2025a, Section 4 Experiments, ‘Implementation details’]. Med-R1’s GRPO policy generates four candidate rationales per sample [Lai et al. 2025, IV-A Setup]. Learning rates near $10^{-6}$ are common, an order of magnitude below the SFT rates of the same papers (NV-Reason-CT: $2\times10^{-5}$ for SFT). For MedVLM-R1, “repository default” means that the authors set the remaining hyperparameters as suggested by a public reasoning repository.

## 2. Rewards for reports

**In short.** The reward is the only thing RL sees, so it decides what the model learns. For multiple-choice questions the reward is easy: right or wrong. A report has no single right answer, so the papers build scores that compare it with the radiologist’s reference. Some list the findings named in each and count the overlap. Some compare words. Some extract a graph of findings and their locations. Some ask another language model to judge. Each of these can be raised in ways that do not make the report better, which is why most systems add terms that check form, length, or location. Figure 2 computes the reward of one CT system for a report you assemble.

### What a reward for reports has to do

Four properties recur in the papers’ design discussions. A reward should be *verifiable*: computed by a fixed procedure from the report and the reference, rather than by a learned model that can itself be fooled. It should be *dense*: different reports for the same scan should get different scores, or the group advantage is zero (§1). It should be *cheap*: GRPO calls it once per sampled report, $G$ times per scan. POLAR’s authors note that RL training calls the reward metric once per rollout, requiring both speed and clinical sensitivity [Buess et al. 2026 (POLAR), H RadEval RL Benchmark]. And it should be *aligned* with what a radiologist would prefer, which none of the rewards below fully is. The families differ in how they trade these properties.

### Answer match and format: closed questions

For multiple-choice visual question answering (VQA), the reward checks the chosen option. MedVLM-R1 asks for the reasoning inside `<think>…</think>` and the answer inside `<answer>…</answer>` and adds a format reward: if all four tags are present exactly once and no content is present outside these tags, we assign a format reward of 1 [Pan et al. 2025a, Section 3 Methods, ‘Reward function’], with 1 point for an exact letter match and a partial match with a 0.5 points reward [Pan et al. 2025a, Section 3 Methods, ‘Reward function’] for the answer. Both are needed, since without Format Reward, the final answer cannot be extracted while without Accuracy Reward, the model cannot converge [Pan et al. 2025a, Section 3 Methods, ‘Reward function’]. UniReason-Med uses only outcome-level rewards: we deliberately exclude ground-truth box-overlap localisation rewards such as IoU or Dice, allowing us to evaluate whether outcome-level rewards can implicitly enhance spatial grounding [Chen et al. 2026b, Section 3.3 Training Paradigm, ‘Stage 2: Grounded CoT RL with GRPO’]. (IoU, intersection over union, is the area shared by a predicted and a reference region divided by the area they cover together. Dice is a similar overlap score.) These rewards are exactly verifiable, but they say nothing about reports.

### A finding set, structure, and length: NV-Reason-CT

NV-Reason-CT turns the report into a closed question by asking the model to end it with a list. The report is followed by exactly one machine-readable … block containing a comma-separated finding set [Myronenko et al. 2026, Section 3.5 Problem formulation and output representation], drawn from the corresponding 30-finding chest or 29-finding abdominal ontology [Myronenko et al. 2026, Section 3.5 Problem formulation and output representation]. The reward combines abnormality-set correctness, structured-report conformity, and a soft completion-length penalty [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards]:

$$
R = 2.0\, r_{\text{set}} + 0.5\, r_{\text{struct}} + r_{\text{len}}.
$$

- *Set F1.* With $P$ the predicted set and $Z$ the reference set, $r_{\text{set}} = 2|P \cap Z| / (|P| + |Z|)$. The correctness term is set to zero unless the completion contains exactly one opening and one closing answer tag forming a valid answer block [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards, ‘Abnormality-set correctness’], and a prediction combining the no-finding label with one or more positive findings is treated as contradictory and also receives zero correctness reward [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards, ‘Abnormality-set correctness’].
- *Structure.* The score combines common report-block presence and ordering (0.15), region-specific organ-heading presence and ordering (0.55), non-empty section and impression text (0.20), and a numbered or bulleted impression [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards, ‘Structured-report reward’] (0.10). The authors state its limit: this term evaluates report organisation and does not itself assess the clinical correctness of the prose [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards, ‘Structured-report reward’].
- *Length.* A bounded length penalty discourages completions containing only the finding list and excessively long reports [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards, ‘Length-band penalty’]; the penalty is zero within the target length band and decreases linearly outside it, with its magnitude capped at one [Myronenko et al. 2026, Section 3.8 Region-aware verifiable rewards, ‘Length-band penalty’]. The band is 180 to 900 tokens.

**Worked example.** Reference set {pleural effusion, lung nodule, emphysema}. A report lists {pleural effusion, lung nodule, atelectasis}, has every structural element and 600 tokens. Then $r_{\text{set}} = 2 \cdot 2 / (3 + 3) = 0.667$, $r_{\text{struct}} = 1$, $r_{\text{len}} = 0$, and $R = 2.0 \times 0.667 + 0.5 \times 1 + 0 = 1.833$ of a possible 2.5 (Figure 2). Two things follow from the weights. Getting one more finding right is worth $2.0 \times 0.333 = 0.667$, more than the entire structure term (0.5). And nothing in the reward reads the prose: the findings in the report body could contradict the answer block without changing $R$. The answer block is what makes the reward verifiable, and the prose is supervised only by the SFT stage before and the structure term.

**Figure 2.** NV-Reason-CT’s reward for one chest CT, computed from your choices. Bars: each weighted term (teal when it adds, magenta when it subtracts) and the total (ochre). Outlines show each term’s maximum. The reference set {pleural effusion, lung nodule, emphysema} is our example. The weights, structure components, and length band are the paper’s. Default: the worked example, $R = 1.833$. *Try:* tick “no finding” together with a positive finding (set F1 drops to 0), untick “exactly one answer block”, and drag the length below 180 or above 900 tokens. At the Mechanism depth, untick structure items: a report with no organ headings loses 0.275, less than one missed finding.

### Word overlap

The oldest rewards count overlapping word sequences ($n$-grams): BLEU-4 measures the precision of the candidate’s $n$-grams up to length four against the reference, and CIDEr weights $n$-gram matches by how rare they are in the corpus. SCST optimised CIDEr: directly optimising the CIDEr metric with SCST and greedy decoding at test-time is highly effective [Rennie et al. 2016, Abstract]. REVA-PO still uses one: each $o_i$ receives a reward $R_i$ given by the BLEU-4 score between $o_i$ and $a$ [Guo et al. 2026a, Section 3.3 Reinforcement Learning], where $o_i$ is the $i$-th sampled report and $a$ the reference (Guo et al. 2026a). Word overlap is dense and cheap, but negation shows its limit: “no pleural effusion” and “pleural effusion” share most of their n-grams.

### Entity graphs and composites

RadGraph represents a report as a graph whose nodes are entities (anatomy or observation, each marked present, absent, or uncertain) and whose edges are relations such as “located at” (Jain et al. 2021). RadGraph F1 is the F1 between the entity sets, or the entity–relation sets, of the generated and the reference report. Delbrouck and colleagues used it as an SCST reward (Background) (Delbrouck et al. 2022). RadVLM-GRPO uses a composite: as a reward RadCliQ (Yu et al., 2023), a composite metric consisting of BERTScore (Zhang et al., 2020), CheXbert (Smit et al., 2020) vector similarity, and RadGraph-F1 [Gundersen et al. 2025, Section 3.2 Model Training]; since lower is better for RadCliQ, we use -RadCliQ as a reward [Gundersen et al. 2025, Section 4.1 Training settings]. The reward also has a computational cost: since RadGraph does not support batch inference, we spin up 32 individual copies of RadCliQ such that the reward computation does not become a bottleneck [Gundersen et al. 2025, Section 4.1 Training settings]. For grounding, the same paper uses a soft F1 over boxes instead of mean average precision (mAP), because in contrast to mAP, which counts a prediction as correct only if its IoU exceeds a fixed threshold, this reward gives partial credit for close matches and avoids discontinuities [Gundersen et al. 2025, Section 3.2 Model Training].

### Attributes by region: Astra’s FORTE reward

Astra, a 3D CT report generator, assessed whether abnormalities are correctly described along four attributes: Degree (size and intensity), Landmark (anatomical location), Feature (disease traits and primary imaging findings) [Wang et al. 2026b, Section 2.1 Overview of Astra framework], and Impression (the final diagnosis), following FORTE (Wang et al. 2026b). Within each anatomical region, these attribute-specific keywords were extracted from both the generated and ground-truth reports and compared through curated synonym mappings [Wang et al. 2026b, Section 2.1 Overview of Astra framework]. The regional split addresses a specific error of a whole-report comparison: a liver cyst in the reference may be incorrectly paired with a kidney cyst in the generated report, which introduces substantial noise into reward estimation [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.3 Training strategy’]. The keywords came from the study’s own reports, from the 90,678 reports collected in this study [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.3 Training strategy’], curated with two clinicians. The keyword inventory itself was expanded first: GRPO with the updated lexicon improved performance, whereas the original keyword set failed to produce comparable gains [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.3 Training strategy’]. The regional extraction was a second change, and of it the authors report that this design substantially reduced mismatched alignment of abnormalities across organs and mitigated reward hacking [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.3 Training strategy’].

#### Sentence embeddings as sets: SDR (research level)

Set-distance rewards (SDR) start from the observation that the reports consist of unordered and orthogonal findings, rather than a causal reasoning chain [Gulluk et al. 2026, Abstract]. Each report is split into sentences and embedded by a frozen sentence transformer, yielding unordered embedding sets [Gulluk et al. 2026, Abstract]. With $\hat S$ the generated and $S^\star$ the reference sentence embeddings and $d$ a distance, the Chamfer distance is

$$
d_{\text{C}}(\hat S, S^\star) = \frac{1}{2}\Big(\frac{1}{|\hat S|}\sum_{\hat s \in \hat S} \min_{s \in S^\star} d(\hat s, s) + \frac{1}{|S^\star|}\sum_{s \in S^\star} \min_{\hat s \in \hat S} d(\hat s, s)\Big),
$$

so that the first term rewards every generated sentence for matching some reference sentence and the second term penalises reference sentences not covered by any generated sentence [Gulluk et al. 2026, Section 3.2 Set-based semantic reward]. Here $d(u, v) = \tfrac12(1 - u^\top v)$ is a cosine distance in $[0, 1]$, so $d_{\text{C}}$ lies in $[0, 1]$ and the reward is $1 - d_{\text{C}}$. The Hausdorff distance replaces each mean by a maximum,

$$
d_{\text{H}}(\hat S, S^\star) = \max\Big(\max_{\hat s \in \hat S} \min_{s \in S^\star} d(\hat s, s),\ \max_{s \in S^\star} \min_{\hat s \in \hat S} d(\hat s, s)\Big),
$$

with reward $1 - d_{\text{H}}$, which makes it strictly harsher than Chamfer so that a single uncovered sentence on either side is enough to dominate the reward [Gulluk et al. 2026, Section 3.2 Set-based semantic reward]. One weakness is stated by the authors: Chamfer does not enforce a one-to-one correspondence and can re-use the same target sentence for multiple sources [Gulluk et al. 2026, Appendix A Set-to-set distance metrics, ‘Chamfer distance’], so repeating a correct sentence costs nothing in the first term.

#### Location and content together: spatial gating (research level)

When the report must also place findings in boxes, a reward can check both. Musinguzi and colleagues train the model to write a reasoning trace that lists anatomical regions with boxes and findings before the report, and verify both: the trace with an IoU term and RadGraph F1 per region, and the final report separately. The spatial reward is the mean IoU across all ground-truth regions [Musinguzi et al. 2026, Method], and the text reward for a region counts only if its box is close enough: regions whose IoU falls below τ contribute only their spatial term to the total reward [Musinguzi et al. 2026, Method]. They treat format differently from MedVLM-R1: format is treated as a precondition rather than a reward term because it is easily satisfied and, as an additive term, overshadows the signal from the other two [Musinguzi et al. 2026, Method]. The threshold matters both ways: using an IoU threshold of 0.0 consistently reduced downstream performance across all evaluation metrics [Musinguzi et al. 2026, Ablation Studies, ‘Sensitivity Analysis of IoU Gating Threshold for the Factua…’], while a stricter gating criterion reduced the number of training examples that received a positive reward, particularly during the early stages of RL, making optimisation less stable [Musinguzi et al. 2026, Ablation Studies, ‘Sensitivity Analysis of IoU Gating Threshold for the Factua…’].

### LLM judges

GREEN uses a fine-tuned language model to list clinically significant errors and matched findings, and rewards matched findings, balancing the penalties for clinically significant errors by employing an inverse structure [Ostmeier et al. 2024 (GREEN), Section 3.2 GREEN Score]: GREEN $=$ matched $/$ (matched $+$ significant errors), and if \# matched findings \> 0, otherwise 0. Thus, the GREEN score (↑) is bounded between 0 and 1 [Ostmeier et al. 2024 (GREEN), Section 3.2 GREEN Score]. A judge reads the prose, which set F1 and keyword rewards do not. But each call is a generation by another model, and RadVLM-GRPO’s authors warn that LLM-as-Judge approaches require additional care to prevent reward hacking [Gundersen et al. 2025, Section 5 Conclusion, Discussion, Future Work]. POLAR, a faster scorer, describes the trade-off from the other side: existing metrics either rely on surface-level text similarity or require slow, costly generative inference [Buess et al. 2026 (POLAR), Abstract]. Among the papers covered here, GREEN is used as a reward only by ConRad (§6), and there as a target for confidence rather than for the report itself.

### Experiments that compare rewards

Four papers train the same model with different rewards.

- *RadVLM-GRPO (chest X-ray).* Against −RadCliQ, a RadGraph-F1-only reward only improves the corresponding metric itself and leads to very short reports, revealing strong signs of reward hacking [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.2 Reward choice influences report generation quality an…’] (§4). BERTScore and GLEU (a sentence-level variant of BLEU) rewards gave higher GREEN, but since GREEN is prone to length reward-hacking Hein et al. (2024), the higher GREEN scores of BERTScore and GLEU might be partially attributable to longer answers [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.2 Reward choice influences report generation quality an…’].
- *Astra (3D CT).* We compared four reward functions: FORTE, RateScore, RadBERT and a composite natural language generation (NLG) metric [Wang et al. 2026b, Section 2.8 Reinforcement Learning enhances fine-grained caption ability]. Their conclusions: rule-based rewards were more stable than model-based alternatives, the substantial decline in NLG scores under Rate-Score suggested reward hacking [Wang et al. 2026b, Section 2.8 Reinforcement Learning enhances fine-grained caption ability], and dense rewards were more effective than sparse diagnostic rewards [Wang et al. 2026b, Section 2.8 Reinforcement Learning enhances fine-grained caption ability]. The ablation’s numbers are in a supplementary table that was not available to us, so its effect sizes are not reported here.
- *REVA-PO (chest X-ray).* Using CheXpert F1 as the reward consistently triggered policy collapse during the early stages of training [Guo et al. 2026a, Appendix 0.A Reward Selection and Analysis, ‘0.A.1 CheXpert F1’], and a RadGraph F1 reward makes the reward function susceptible to hacking via grammatically incoherent entity stuffing [Guo et al. 2026a, Appendix 0.A Reward Selection and Analysis, ‘0.A.2 RadGraph F1’]. It settles on BLEU-4.
- *Spatial gating (chest X-ray).* When using only spatial rewards, the model exhibits degenerate behaviour. It generates identical findings across different regions, despite correctly detecting their locations [Musinguzi et al. 2026, RL Enhances Fine-Grained Understanding of Chest X-ray Anatomy], and the factual-only model performed worse than the model trained without either reward, suggesting that factual feedback alone can reinforce incorrect region-text associations [Musinguzi et al. 2026, Ablation Studies, ‘Spatial and Factual Rewards’].

In these comparisons, single metrics that looked natural (RadGraph F1, CheXpert F1, RaTEScore, IoU) were exploited or unstable. The rewards that worked either combined a metric with a second signal or a constraint (−RadCliQ, IoU with gated RadGraph F1) or were single dense metrics that the authors found stable (BLEU-4 in REVA-PO, regional FORTE in Astra).

## 3. Offline preference optimisation

**In short.** GRPO needs fresh reports from the model during training and a reward program running beside it. Direct preference optimisation (DPO) needs neither. It starts from a fixed list of pairs, each a preferred and a rejected report for the same scan, and adjusts the model so that the preferred report becomes more likely relative to the rejected one, compared with a frozen copy of the starting model. In radiology the pairs are made by scoring generated reports with a clinical metric: either several reports for one scan are ranked, or, when the model produces too little variety, a high-scoring and a lower-scoring report from different scans with the same disease label are paired. The quality of the training therefore depends on the metric that chose the pairs.

### DPO from the KL-regularised objective

Rafailov and colleagues start from the objective of the Background section, reward maximisation with a KL penalty to $\pi_{\text{ref}}$. Its optimal policy has a closed form, $\pi^\star(y \mid x) \propto \pi_{\text{ref}}(y \mid x)\exp(r(x, y)/\beta)$, so the reward can be written in terms of the policy: $r(x, y) = \beta \log \frac{\pi^\star(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$, where $Z(x)$ does not depend on $y$. Putting this into the Bradley–Terry model of pairwise preference, $P(y_w \succ y_l) = \sigma(r(x, y_w) - r(x, y_l))$ with $\sigma$ the logistic function, cancels $Z(x)$ and gives a loss on the policy alone:

$$
\mathcal L_{\text{DPO}} = -\,\mathbb E_{(x, y_w, y_l)}\Big[\log \sigma\Big(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big)\Big].
$$

DPO is thus an algorithm that implicitly optimises the same objective as existing RLHF algorithms (reward maximisation with a KL-divergence constraint) but is simple to implement and straightforward to train [Rafailov et al. 2023, Section 1 Introduction], fitting an implicit reward model whose corresponding optimal policy can be extracted in closed form [Rafailov et al. 2023, Figure 1]. It needs the log-probabilities of two fixed reports under two models, and no sampling.

**Worked example.** Let $\beta = 0.1$. For one pair, the policy has raised the log-probability of the preferred report by 2 nats relative to the reference and lowered the rejected one by 1 nat. The margin is $0.1 \times (2 - (-1)) = 0.3$, $\sigma(0.3) = 0.574$, and the loss is $-\log 0.574 = 0.554$. With no change from the reference the margin is 0 and the loss $\log 2 = 0.693$. The gradient keeps pushing the margin up, more weakly as $\sigma$ approaches 1.

#### Variants: IPO and KTO (research level)

Two variants change what the loss asks for. Azar and colleagues point out that, with the logistic link, small increases in preference probabilities already close to 1 are just as incentivised as larger increases in preference probabilities around 50%, which may be undesirable [Azar et al. 2023, Section 4.2 Weak Regularisation and Overfitting]. Their identity preference optimisation (IPO) replaces the log-sigmoid by a squared loss that pulls the margin towards a fixed target instead of infinity (Azar et al. 2023). Kahneman–Tversky optimisation (KTO) drops the pairs: Ethayarajh and colleagues find that a binary signal of good/bad generations may be sufficient to reach DPO-level performance [Ethayarajh et al. 2024, Section 4 Kahneman-Tversky Optimization], and argue that such data is much more abundant, cheaper, and faster to collect than preferences [Ethayarajh et al. 2024, Section 4.4 Theoretical Analysis]. For radiology, a binary label could be “the report has no clinically significant error”, which a metric threshold or a radiologist can supply without comparing two reports.

### Preferences from metrics: OISA

OISA (chest X-ray) builds the pairs from metrics. Its authors use radiology-related metrics to represent radiologists’ varying preferences and calculate evaluation scores relative to reference reports for ranking [Xiao et al. 2025, Section 3.1 Preference Datasets Construction]. The standard construction would sample several reports per image, rank them, and pair the best with another, but our lightweight SFT model cannot generate diverse responses for the same prompt [Xiao et al. 2025, Section 3.1 Preference Datasets Construction]. OISA therefore generates one report per training image for each metric, keeps one report per patient (the one with the highest BERTScore across views), and groups the remaining reports by disease label, as identified by CheXbert [Xiao et al. 2025, Section 3.1 Preference Datasets Construction]. Within each disease group, the reports with the highest metric scores become the chosen reports, and for each of them the authors randomly select one report from the remaining report set [Xiao et al. 2025, Section 3.1 Preference Datasets Construction] of that group as the rejected one (Xiao et al. 2025). The two reports of a pair thus come from different images with the same disease label. The metrics are RadCliQ, RadGraph F1, and GREEN, with 10,000 pairs for each per iteration. The three preference orderings are combined with multi-objective DPO, MODPO Zhou et al. (2024b), which extends DPO at minimal cost to achieve multi-objective alignment [Xiao et al. 2025, Section 3.2 Multi-Objective Alignment]. Training is iterated: after each round they start the self-iteration process by π_ref ← π_θ_w [Xiao et al. 2025, Section 3.3 Self-Iteration], so the next round generates new candidates from the improved model and uses it as the new reference. This makes OISA partly on-policy: fresh samples each iteration, fixed pairs within one. On MIMIC-CXR, from the first to the third iteration (each metric under its own preference weight. The SFT baseline scores 0.227, 0.289, and 2.77), the best results for RadGraphF1, GREEN, and RadCliQ improved from 0.247, 0.326, and 2.62 to 0.273, 0.341, and 2.54 [Xiao et al. 2025, Section 5.2 Results and Analysis].

The cost is small compared with SFT. In OISA’s cost table, SFT on 227 thousand MIMIC-CXR examples takes 2.39 hours per epoch [Xiao et al. 2025, Table 7] and preference learning on 10 thousand pairs 0.14 hours per epoch, in each iteration [Xiao et al. 2025, Table 7]. Generating the candidates and scoring them with the metrics is extra and not in that column. The authors list two limits (RRG: radiology report generation): we only focus on a single traditional RRG model [Xiao et al. 2025, Section 8 Limitations], and we adopt the existing evaluation metrics of RRG model to represent user preferences, which may not be consistent with the actual needs of clinicians [Xiao et al. 2025, Section 8 Limitations].

### Radiologist agreement with metric-made preferences

A metric that picks the preferred report should agree with radiologists’ choices. The GREEN paper tested this directly, which allowed us to assess GREEN as a preference generator (Rafailov et al., 2024; Ethayarajh et al., 2024) [Ostmeier et al. 2024 (GREEN), GREEN Summary]. We collected 100 pairwise preferences by two boardcertified radiologists [Ostmeier et al. 2024 (GREEN), GREEN Summary], over candidate reports generated by an image-captioning model finetuned on the MIMIC CXR training set [Ostmeier et al. 2024 (GREEN), GREEN Summary]. GREEN agreed with the radiologists’ choice in 0.62 of pairs (95% CI 0.49 to 0.75) [Ostmeier et al. 2024 (GREEN), Section 5.2 OOD External Abdominal CT dataset], GPT-4 asked for a preference directly in 0.23 (0.13 to 0.36) [Ostmeier et al. 2024 (GREEN), Section 5.2 OOD External Abdominal CT dataset]. Pairs on which the two radiologists disagreed were treated as ties and excluded, so the accuracy rests on fewer than 100 pairs. The interval runs from about one in two to three in four. That is evidence that GREEN can order reports better than chance; it is not evidence about a model trained with DPO on GREEN-chosen pairs, which none of the papers covered here reports for CT. POLAR’s authors suggest that slow judges are best suited to offline reward labelling [Buess et al. 2026 (POLAR), H RadEval RL Benchmark], which is the DPO setting.

### On-policy and offline

The two families differ in where the training reports come from. GRPO scores the model’s own current samples, so the reward is always evaluated where the policy actually is, and hacking can be seen as it develops. DPO learns from pairs produced earlier, possibly by another model. It is cheaper per step and needs no reward program during training, but it cannot learn about reports the pairs do not contain, and its implicit reward can drift on such reports without any signal. Iterated DPO, as in OISA, sits between the two. REVA-PO’s tables list a radiology DPO method, RRG-DPO, among their baselines (Guo et al. 2026a). That method is not covered here.

## 4. Reward hacking

**In short.** A reward is a stand-in for what we want, and a model trained hard on a stand-in finds the places where the two differ. In radiology RL this has taken recognisable forms: reports that shrink until only the scored words remain, strings of medical terms without grammar, the same sentence repeated for every region, and text that drifts away from normal report language. A related effect needs no RL at all: on one 3D CT benchmark, simply appending a fixed list of normal statements to every report raised the GREEN score, because GREEN counts every matched statement the same. Figure 3 shows that under a score weighting abnormal findings more heavily, padding is worth about half as much as finding one more abnormality, where under GREEN the two are worth the same.

### Definition and the RLHF evidence

Skalse and colleagues define reward hacking as a phenomenon where optimising an imperfect proxy reward function, R̃, leads to poor performance according to the true reward function, R [Skalse et al. 2022, Abstract], and call a proxy unhackable if increasing the expected proxy return can never decrease the expected true return [Skalse et al. 2022, Abstract]. Over the set of all stochastic policies, they show, any two non-trivial reward functions that are unhackable must be equivalent; unhackable pairs that are neither trivial nor equivalent exist only over restricted policy sets. In practice the question is how much optimisation a proxy tolerates.

Gao and colleagues measured this. Because the reward model is an imperfect proxy, optimising its value too much can hinder ground truth performance, in accordance with Goodhart’s law [Gao et al. 2022, Abstract]. Using a large reward model as stand-in for the truth, the 6B reward model from Ouyang et al. (2022) is used as the gold RM, and our proxy RMs vary from 3M to 3B parameters [Gao et al. 2022, Section 2.1 Synthetic Data Setup], they traced the gold score as the policy moved away from its start: it rises, peaks, and falls, and this relationship follows a different functional form depending on the method of optimisation, and that in both cases its coefficients scale smoothly with the number of reward model parameters [Gao et al. 2022, Abstract]. Singhal and colleagues found one dominant exploit in RLHF: improvements in reward to largely be driven by increasing response length, instead of other features [Singhal et al. 2023, Abstract], and even a purely length-based reward reproduces most downstream RLHF improvements over supervised fine-tuned models [Singhal et al. 2023, Abstract]. Radiology rewards are mostly fixed programs, not learned reward models, but the same pattern appears with them.

### Cases in radiology RL

| Reward | Setting | What the model learned | Source |
|----|----|----|----|
| RadGraph F1 alone | chest X-ray, GRPO | very short reports; only that metric improved | RadVLM-GRPO |
| RadGraph F1 | chest X-ray, GRPO | RadGraph F1 rose, other metrics stayed below the BLEU-4 run; an example of entity stuffing | REVA-PO |
| CheXpert F1 | chest X-ray, GRPO | policy collapse early in training | REVA-PO |
| IoU only | chest X-ray, grounded reports | identical findings for every region | Musinguzi et al. |
| RaTEScore | 3D CT, GRPO | large decline in natural-language-generation (NLG) metrics | Astra |
| no KL penalty | chest X-ray, BLEU-4 | rewards fell towards zero (collapse) | REVA-PO (§5) |

The RadGraph case is the clearest because the paper reports lengths. Its reward ablation reports the average number of characters per report: 207 for the SFT model [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.2 Reward choice influences report generation quality an…’], 93 under the RadGraph-F1 reward, with RadGraph F1 20.1 and GREEN 23.5 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.2 Reward choice influences report generation quality an…’], and 171 under the −RadCliQ reward, with RadGraph F1 25.8 and GREEN 32.7 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.2 Reward choice influences report generation quality an…’] (SFT: RadGraph F1 19.0, GREEN 29.1) (Gundersen et al. 2025). Under the RadGraph reward the reports shrank to less than half, RadGraph F1 rose from 19.0 to 20.1, and the other columns fell; under the composite they shrank less and every column improved. Two mechanisms make short reports pay under an F1 reward: fewer entities mean fewer false positives (higher precision), and, with GRPO’s per-length normalisation, short reports get larger per-token updates (Dr. GRPO, §1). The paper does not separate the two. For the general Qwen3-VL trained under −RadCliQ, the authors note that it initially generates long reports and become shorter after a few RL steps, due to the RadCliQ optimisation that discourages unwanted statements [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.3 Thinking Models Show Slower Reward Convergence’].

### Normality padding: the AMOS-MM experiment

A 3D CT study shows the same weakness in a metric, without any training against it. On AMOS-MM (chest, abdominal, and pelvic CT reports, scored with GREEN by region), Baharoon and colleagues tried “naive normality” (NN): we predefine a list of organs and conditions along with their associated normality finding for each of the three regions based on common findings from the dataset [Baharoon et al. 2025, ¶20], and if the generated report says nothing about one of them, we add the finding [Baharoon et al. 2025, ¶20]. The table, with GREEN for chest, abdomen, pelvis, and their mean:

| Configuration                | Chest | Abdomen | Pelvis | Mean GREEN |
|------------------------------|-------|---------|--------|------------|
| Baseline                     | 0.243 | 0.358   | 0.499  | 0.366      |
| \+ better questions (BQ)     | 0.260 | 0.391   | 0.526  | 0.392      |
| \+ BQ + naive normality (NN) | 0.287 | 0.415   | 0.708  | 0.470      |

Mean GREEN is 0.366 for the baseline [Baharoon et al. 2025, t4], 0.392 with better questions [Baharoon et al. 2025, t4], and 0.470 with naive normality added [Baharoon et al. 2025, t4]. In the paper, BQ is added to the baseline, and Naive Normality (NN) is applied on top of BQ [Baharoon et al. 2025, ¶35]. Appending normal statements alone raised mean GREEN from 0.392 to 0.470, by 0.078. The authors describe it with naive normality increasing the average score by 8% [Baharoon et al. 2025, ¶34]. The pelvis rose most, from 0.526 to 0.708, and the authors suspect that the disproportionately large increase in the pelvis GREEN is because the reports contain more normal findings [Baharoon et al. 2025, ¶34]. Other metrics did not move the same way: the text-similarity metrics fell, and RaTEScore was unchanged [Baharoon et al. 2025, ¶34].

This is a post-hoc edit of the reports, not RL. It matters here because a policy trained on GREEN would be free to find the same edit. The cause is GREEN’s structure: SelfCue’s authors note that GREEN weighs every statement equally, and its judge counts about ten findings per report against the 3.43 of the 18 abnormalities present in a volume [Liang et al. 2026d, Section 5.2 Main results]. When most statements in a reference are normal, matching them makes up most of the score.

### A polarity-weighted score

POLAR (an EMNLP 2026 metric) names the issue: existing metrics are (1) polarity-blind, scoring abnormal findings the same as normal ones despite their different clinical risk profiles [Buess et al. 2026 (POLAR), Section 1 Introduction]. It counts matched abnormal findings $m_{ab}$, matched normal findings $m_n$, false positives $e_{fp}$, false negatives $e_{fn}$, and attribute errors $e_{attr}$, with weights w_ab = w_fp = w_fn = 2, w_n = 0.5, and w_attr = 1 to reflect radiologist-informed clinical priorities [Buess et al. 2026 (POLAR), Section 4.3 Inference and Scoring], because normal findings receive lower weight because they are often templated and less central to clinical assessment [Buess et al. 2026 (POLAR), Section 4.3 Inference and Scoring]. The equation itself was not available to us; from its description and its worked table we reconstruct

$$
s = \frac{C - E}{W_{\text{ref}} + E},\quad C = w_{ab} m_{ab} + w_n m_n,\quad E = w_{fp} e_{fp} + w_{fn} e_{fn} + w_{attr} e_{attr},\quad W_{\text{ref}} = w_{ab}(m_{ab} + e_{fn}) + w_n m_n.
$$

This form reproduces all ten scenario rows of the paper’s Table 12, for example two of three abnormal findings matched and no other errors, scored +0.25 [Buess et al. 2026 (POLAR), E POLAR Score Behavior]: $C = 4$, $E = 2$ (one miss), $W_{\text{ref}} = 6$, $s = 2/8 = 0.25$. It also matches the stated properties: because e_fn enters both E and W_ref, omissions are penalised more than hallucinations [Buess et al. 2026 (POLAR), Section 4.3 Inference and Scoring], and a blank report scores exactly -w_fn/(w_ab+w_fn) = -0.5 regardless of the number of missed findings [Buess et al. 2026 (POLAR), E POLAR Score Behavior].

**Figure 3.** A model of normality padding. The reference has 3 abnormal findings and 7 normal statements; the report finds some abnormal findings and mentions some normal ones. Moving right, normal statements matching the reference are appended. Slate: GREEN, matched / (matched + significant errors). Teal: the polarity-weighted score with POLAR’s weights (normaliser reconstructed from its Table 12). Ochre dots: the unpadded report with one more abnormal finding found. Default: 1 of 3 abnormal findings found, 2 normal statements. Padding all 5 remaining normals moves GREEN from 0.600 to 0.800 and the polarity-weighted score from −0.091 to 0.111, while finding one more abnormality gives 0.800 and 0.333. *Try:* set “abnormal findings found” to 0: by padding alone, GREEN climbs from 0.400 to 0.700 while the polarity-weighted score stays below zero (−0.385 to −0.161). These are scores computed from counts, not runs of either judge.

Under GREEN in the default setting of Figure 3, five padded normal statements are worth exactly as much as one more correct abnormal finding. Under the polarity weights, padding all five gains 0.202 and the extra finding 0.424, about twice as much. The weighting does not remove the incentive to pad: matched normals still add to the score. A reward built on it would make padding less profitable without removing the incentive.

### Guards used in practice

The papers use five kinds of guard, usually several at once.

- *Composite rewards*, so that the exploit of one component is penalised by another: −RadCliQ over RadGraph F1 alone (RadVLM-GRPO), and IoU combined with RadGraph F1 under a gate (Musinguzi et al.).
- *Structural constraints* that make the scored part verifiable: NV-Reason-CT’s single answer block, zeroed if malformed or contradictory.
- *Length and repetition terms*: NV-Reason-CT’s band, and Astra’s repetition penalty, introduced to further reduce the repetition problem of the Qwen-based language model [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.3 Training strategy’].
- *Region-wise matching* that blocks credit for the right word in the wrong organ (Astra’s FORTE by region).
- *A KL penalty to the SFT model*, which bounds how far the text can drift (§5).

Held-out metrics are the check that a guard worked: RadVLM-GRPO reports that the held-out metric GREEN improves, indicating robustness with respect to the reward signal [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’]. A held-out metric that is itself length-sensitive is a weak check, as the same paper notes for BERTScore and GLEU (§2).

## 5. Stability: the KL penalty, the reference model, and length

**In short.** RL can go wrong in three ways: the model drifts into text that only the reward likes, it stops exploring (all sampled reports become alike, so the group carries no signal), or it changes its report length for reasons unrelated to quality. The usual brake on drift is a penalty for moving away from the starting model. Papers differ on whether it is needed: one CT system trains without it; one chest X-ray system collapsed without it and found that a reference model updated now and then works better than a fixed one. Length is controlled by explicit penalties or by changing how the loss is averaged.

### Fixed reference with a KL penalty

Most papers keep the SFT model frozen as $\pi_{\text{ref}}$ and choose a small $\beta$: Astra initialised both a policy model and a reference model from the supervised fine-tuned (SFT) checkpoint. The policy model was fully trainable, whereas the reference model was kept frozen throughout reinforcement learning [Wang et al. 2026b, Section 4.2 Astra model development, ‘4.2.3 Training strategy’], with $\beta = 0.004$ (Wang et al. 2026b). RadVLM-GRPO uses 0.01 and Musinguzi and colleagues 0.04, the DeepSeekMath value: the KL coefficient is 0.04 [Shao et al. 2024, Section 4.2 Training and Evaluating DeepSeekMath-RL]. The frozen reference costs one more forward pass per sampled token and, for a full model, a second copy of the weights in memory (P4.5).

### No KL penalty

NV-Reason-CT drops the term: the reported run uses no explicit reference model Kullback–Leibler (KL) penalty (β = 0) [Myronenko et al. 2026, Section 3.7 Group Relative Policy Optimization]. DAPO did the same for mathematical reasoning, arguing that a long-reasoning model is expected to move far from its starting model (Yu et al. 2025). Without the KL term, only the clip (per update) and the reward’s own terms limit drift. In NV-Reason-CT the structure and length terms keep the report in its template, and the answer block keeps the scored content verifiable. The paper does not report a run with $\beta > 0$, so whether the KL term would have changed its results is unknown.

REVA-PO reports the opposite outcome on chest X-ray with a BLEU-4 reward: although some recent studies advocate removing the KL regulariser to encourage exploration \[18, 71, 11, 67\], we observe training collapse in its absence [Guo et al. 2026a, Section 4.4 Ablation Study]; removing the KL term drives sampling rewards towards zero early in training [Guo et al. 2026a, Section 4.4 Ablation Study]. The two settings differ in the reward (a set F1 with structure and length terms against an n-gram overlap), the modality, and the model, so the results do not contradict each other. They show that whether $\beta = 0$ is safe depends on how much the reward itself constrains the text.

#### Moving the reference (research level)

REVA-PO argues that a fixed reference has its own problem: RL training often suffers from instability or limited exploration due to fixed Kullback-Leibler (KL) regularisation and a static reference policy that accumulates KL pressure over time [Guo et al. 2026a, Abstract], and a fixed weight β can over-penalise beneficial exploration and under-penalise harmful drifts [Guo et al. 2026a, Section 3.3 Reinforcement Learning, ‘Response-Weighted Regularization’]. Its validation-anchored policy reset (VAPR) moves the reference to the best checkpoint so far: they evaluate π_θ on the validation set and save the checkpoint θ_best that yields the highest validation score [Guo et al. 2026a, Section 3.3 Reinforcement Learning, ‘Validation-Anchored Policy Reset’], and every M epochs, we reset π_ref and synchronise the π_θ_old and π_θ to θ_best [Guo et al. 2026a, Section 3.3 Reinforcement Learning, ‘Validation-Anchored Policy Reset’]. The alternative, an exponential moving average (EMA) of the policy as reference, is rejected because EMA is inherently vulnerable to reward hacking [Guo et al. 2026a, Section 1 Introduction]: if the policy begins to exploit a flawed reward signal, the EMA incorporates this suboptimal behaviour into the reference, creating a vicious cycle where future penalties become ineffective at correcting the drift [Guo et al. 2026a, Section 1 Introduction]. Anchoring to validation performance avoids that, at the cost of a validation run every $M$ epochs. Without VAPR, omitting VAPR leads to training collapse at approximately 6,000 steps [Guo et al. 2026a, Section 4.4 Ablation Study]. The ablation rows:

| Variant              | BLEU-1 | BLEU-4 | CheXpert F1 | RadGraph F1 |
|----------------------|--------|--------|-------------|-------------|
| REVA-PO (RER + VAPR) | 0.424  | 0.143  | 0.506       | 0.246       |
| without KL           | 0.414  | 0.132  | 0.463       | 0.235       |
| without VAPR         | 0.417  | 0.134  | 0.481       | 0.241       |

BLEU-1 is 0.424 for the full method [Guo et al. 2026a, Table 4], 0.414 without KL [Guo et al. 2026a, Table 4], and 0.417 without VAPR [Guo et al. 2026a, Table 4]. RER is REVA-PO’s response-weighted regularisation, a KL weight set per response instead of one constant $\beta$. Without the KL term CheXpert F1 is 0.043 lower, and without VAPR, 0.025 lower. The collapse itself is visible in the training curves rather than in these end points. The paper does not say which checkpoint of a collapsed run the table reports.

### Exploration and entropy

When the policy’s entropy collapses, the $G$ samples for a scan become nearly the same, their rewards equal, and the advantages zero (§1). DAPO’s clip-higher (§1) is the remedy adopted by NV-Reason-CT, RadVLM-GRPO, REVA-PO, and Musinguzi and colleagues, all with $\varepsilon_{\text{high}} = 0.28$. NV-Reason-CT samples at temperature 1.0, 16 completions per prompt at temperature 1.0, with a maximum completion length of 1,300 tokens [Myronenko et al. 2026, Section 3.9 Training and implementation details]. Med-R1 uses 0.7. The papers do not report entropy curves for report generation, so we cannot say how close any run came to collapse.

### Length

Report length moves under RL for three separate reasons: the reward may prefer short or long reports (F1 rewards favour short ones, §4, and LLM judges long ones, §2), the loss normalisation favours short correct and long incorrect responses (Dr. GRPO, §1), and truncation at the maximum length makes the reward of an unfinished report arbitrary. DAPO observed that improper reward shaping for truncated samples can introduce reward noise and significantly disrupt the training process [Yu et al. 2025, Section 3.4 Hide and Seek: Overlong Reward Shaping]. The radiology systems handle length with explicit terms: NV-Reason-CT’s penalty outside 180–900 tokens, Astra’s repetition penalty, and REVA-PO’s token-level averaging. NV-Reason-CT’s band also fits within its 1,300-token limit, so a report inside the band is never truncated.

### Compute

RL costs more per example than SFT because each example is generated $G$ times and scored $G$ times. Reported budgets: NV-Reason-CT uses 16 nodes, each equipped with eight NVIDIA H100 GPUs [Myronenko et al. 2026, Section 3.9 Training and implementation details]. Astra ran 2 epochs with DeepSpeed ZeRO-3 on eight 96-GB NVIDIA H20 GPUs [Wang et al. 2026b, Section 4.5 Implementation details, ‘4.5.1 Training settings’]. Musinguzi and colleagues’ RL stage runs on 8 NVIDIA A100 GPUs with bfloat16 mixed precision and DeepSpeed ZeRO-3 and takes 35 hours [Musinguzi et al. 2026, Implementation Details] for 74,000 examples [Musinguzi et al. 2026, Implementation Details]. REVA-PO estimates that one epoch on the full MIMIC-CXR training set with 271k samples takes approximately 5 days on 8 V100 GPUs [Guo et al. 2026a, Appendix 0.D Implementation Details, ‘0.D.2 Hyperparameters’], and therefore trains on a subset: we randomly sample 10k examples as the RL subset [Guo et al. 2026a, Appendix 0.D Implementation Details, ‘0.D.2 Hyperparameters’]. For 3D CT the visual tokens of one volume are shared by all $G$ samples. How to cache them and the memory of long rollouts are covered in P4.5.

## 6. Stated confidence

**In short.** A report that marks its uncertain sentences would let a radiologist check those first. A model can be asked to add a number from 0 to 10 after each sentence or report, but without training such numbers are mostly too high. RL can train them, if the reward is chosen so that the best strategy is to state the true chance of being right. The logarithmic scoring rule has this property; a reward that simply penalises the distance between the stated confidence and the outcome does not, as Figure 4 shows. ConRad trains a chest X-ray model this way and reduces its calibration error several-fold, at the cost of a lower report score when the model is asked to state its confidence at all.

### Verbalised confidence and calibration

P3.3 discussed the probabilities a model assigns to its own tokens. Here the model writes its confidence as text. In general language models, verbalised confidences emitted as output tokens are typically better-calibrated than the model’s conditional probabilities [Tian et al. 2023, Abstract] for RLHF-tuned models on three question-answering benchmarks (Tian et al. 2023), but LLMs, when verbalising their confidence, tend to be overconfident, potentially imitating human patterns of expressing confidence [Xiong et al. 2023, Abstract]. Kadavath and colleagues showed that larger models are well-calibrated on diverse multiple choice and true/false questions when they are provided in the right format [Kadavath et al. 2022, Abstract]. A free-text report is not such a format.

A model is calibrated when, among all statements to which it gives confidence $p$, a fraction $p$ is correct. The expected calibration error (ECE) measures the gap. Guo and colleagues describe it as approximating the expected gap by partitioning predictions into M equally-spaced bins [Guo et al. 2017, Section 2 Definitions, ‘Expected Calibration Error (ECE)’]. It averages the difference between accuracy and mean confidence over the bins, weighted by the number of predictions in each:

$$
\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n}\,\big|\operatorname{acc}(B_m) - \operatorname{conf}(B_m)\big|.
$$

### ConRad: confidence trained with GRPO

ConRad starts from the observation that current state-of-the-art language models are often overconfident, and research on calibration in multimodal settings such as radiology report generation is limited [Bani-Harouni et al. 2026, Abstract]. It defines confidence as the model’s self-reported quality estimate of the report r according to a ground-truth correctness metric s ∈ \[0,1\] [Bani-Harouni et al. 2026, Section 2.1 Problem Formulation: Confidence and Calibration], with GREEN [Bani-Harouni et al. 2026, Section 3 Experiments] as $s$. There are two variants. At the report level, the model states one confidence for the whole report and the target is the report’s GREEN score. At the sentence level, correctness is evaluated with a binary correctness score f_i ∈ {0,1} for each sentence i [Bani-Harouni et al. 2026, Section 2.3 Reinforcement Learning for Calibration]. In both, confidence is an integer in {0,…,10}, normalised to \[0,1\] for evaluation [Bani-Harouni et al. 2026, Section 3 Experiments].

The model is a 4-bit quantised medgemma-4b-it \[21\] as report generation model [Bani-Harouni et al. 2026, Section 3 Experiments], of which only the language model is fine-tuned, with LoRA (P3.2) and GRPO. The report itself is not trained: we therefore only calculate a loss for the tokens involved in confidence expression, ensuring that the task performance remains stable [Bani-Harouni et al. 2026, Section 2.3 Reinforcement Learning for Calibration]. The training sets are small: report-level confidence is trained on 3000 samples for one epoch; sentence-level confidence on 1500 samples for one epoch [Bani-Harouni et al. 2026, Section 3 Experiments].

### The logarithmic scoring rule

The reward has to make honesty the best policy. A proper scoring rule is a reward for a stated probability whose expected value is maximised by stating the true probability. It is *strictly* proper if that maximum is unique. ConRad uses the Logarithmic Scoring Rule, a strictly proper scoring rule where the expected reward is uniquely maximised if and only if the predicted probability matches the true distribution [Bani-Harouni et al. 2026, Section 2.3 Reinforcement Learning for Calibration]. For a stated confidence $\hat p$ and target $s$,

$$
R(\hat p, s) = \lambda\big[s \log \hat p + (1 - s)\log(1 - \hat p)\big],
$$

and we set the reward scaling λ to 100 [Bani-Harouni et al. 2026, Section 3 Experiments]. If the target is 1 with probability $q$, the expected reward is $\lambda[q\log \hat p + (1-q)\log(1-\hat p)]$. Its derivative $\lambda[q/\hat p - (1-q)/(1-\hat p)]$ is zero at $\hat p = q$, and the function is concave, so $\hat p = q$ is the unique maximum.

**Worked example** (unscaled, $\lambda = 1$). A sentence is correct with probability 0.6. Stating 6 of 10 gives an expected log score of $0.6\log 0.6 + 0.4\log 0.4 = -0.673$. Stating 8 gives $0.6 \log 0.8 + 0.4 \log 0.2 = -0.778$. Stating 10 (clipped to 0.999) gives $-2.76$. Overconfidence costs more the further it goes (Figure 4). Under the reward $-|\hat p - f|$, the expected value is $-0.6(1-\hat p) - 0.4\hat p = 0.2\hat p - 0.6$, which increases with $\hat p$: stating 10 is best, whatever the true chance above one half. The authors also contrast their RL training with supervised training on confidence labels, which treats numerical confidence tokens as independent categorical labels and can ignore their ordinal structure [Bani-Harouni et al. 2026, Section 2.3 Reinforcement Learning for Calibration].

**Figure 4.** Expected reward of each stated confidence (0 to 10) for a sentence that is correct with probability $q$. Ochre: the best confidence. Default $q = 0.6$ under ConRad’s log score: the best confidence is 6. *Try:* switch to the absolute-error reward: the best confidence jumps to 10 for any $q$ above 0.5 and to 0 below it, so a model trained with it learns to be certain. Move $q$ under the log score: the best confidence follows $10q$.

### Results

Report level (MIMIC-CXR. ECE lower is better, Pearson correlation with GREEN higher is better):

| Method                          | ECE   | Correlation | GREEN |
|---------------------------------|-------|-------------|-------|
| MedGemma, report only           | –     | –           | 0.283 |
| asked to verbalise, untrained   | 0.642 | 0.136       | 0.257 |
| supervised on confidence labels | 0.206 | 0.160       | 0.252 |
| trained probe on hidden states  | 0.121 | 0.372       | 0.299 |
| ConRad                          | 0.106 | 0.431       | 0.252 |

The ECE values are 0.642 untrained [Bani-Harouni et al. 2026, Table 1], 0.206 supervised [Bani-Harouni et al. 2026, Table 1], 0.121 for the probe [Bani-Harouni et al. 2026, Table 1], and 0.106 for ConRad [Bani-Harouni et al. 2026, Table 1]. The report-only model scores GREEN 0.283 [Bani-Harouni et al. 2026, Table 1]. ConRad’s ECE is one sixth of the untrained model’s. A probe that reads the hidden states is nearly as well calibrated, but it needs access to the model’s internals, whereas ConRad’s confidence is part of the text. Report quality falls when the model is asked to state its confidence at all: we observe a decrease in GREEN score when prompting MedGemma to verbalise its confidence (Verbalize Base) compared to report-only prompting, likely caused by the shift from the MedGemma training setting [Bani-Harouni et al. 2026, Section 4 Results and Discussion, ‘Report-level Confidence Calibration’], from 0.283 to 0.257. ConRad’s training leaves it at about that level (0.252). At the sentence level, ECE falls from 0.438 for the untrained model [Bani-Harouni et al. 2026, Table 2] to 0.239 [Bani-Harouni et al. 2026, Table 2], and the area under the ROC curve (AUROC), which measures how well the confidences separate correct from incorrect sentences, rises from 0.558 to 0.633. In a separate zero-shot test on IU-Xray, the authors report that ConRad’s calibration generalises substantially better than the base model’s with ECE improving ∼9× from 0.310 to 0.034 [Bani-Harouni et al. 2026, Section 4 Results and Discussion, ‘Report-level Confidence Calibration’].

**What the confidences are good for.** Keeping only high-confidence sentences raises their precision and loses content:

| Kept sentences | Untrained: number | Untrained: precision GREEN | ConRad: number | ConRad: precision GREEN |
|----|----|----|----|----|
| all | 6,131 | 0.425 | 6,317 | 0.421 |
| confidence ≥ 8 | 5,128 | 0.447 | 2,106 | 0.560 |
| confidence = 10 | 1,379 | 0.447 | 53 | 0.642 |

ConRad’s precision GREEN is 0.421 over all sentences [Bani-Harouni et al. 2026, Table 3], 0.560 over the sentences at confidence 8 or more [Bani-Harouni et al. 2026, Table 3], and 0.642 over the 53 at confidence 10 [Bani-Harouni et al. 2026, Table 3]. The untrained model’s confidences barely separate correct from incorrect sentences; ConRad’s do, but only 53 of 6,317 sentences reach confidence 10. Filtering is therefore a poor use: the standard GREEN score over the remaining report decreases (0.262 (All) → 0.097 (confidence = 10)), indicating omission of uncertain but potentially correct content [Bani-Harouni et al. 2026, Section 4 Results and Discussion, ‘Report-level Confidence Calibration’], and the authors conclude that low-confidence sentences should be flagged for human review rather than automatically removed [Bani-Harouni et al. 2026, Section 4 Results and Discussion, ‘Report-level Confidence Calibration’].

**Clinician check.** Because the training target is GREEN, the confidences estimate GREEN’s judgement, not a radiologist’s. The authors conduct a small-scale clinical evaluation on 50 reports with three raters [Bani-Harouni et al. 2026, Section 4 Results and Discussion, ‘Report-level Confidence Calibration’]: against the mean of the raters’ sentence ratings, ConRad’s report confidence has Spearman correlation 0.268, AUROC 0.644, and ECE 0.099, against 0.069, 0.519 and 0.537 for the untrained model [Bani-Harouni et al. 2026, Table 4]. The direction agrees with the GREEN-based results. The correlation is modest, and 50 reports is a small sample. No CT system among the papers covered here trains stated confidence. ConRad is chest X-ray only.

## 7. What RL adds over SFT: the evidence

**In short.** The papers agree that a strong SFT model comes first and that RL then adds something. How much, and for which kind of task, is less settled. For 3D CT reports, one study (Astra) compares the same model before and after RL and finds clear gains, largest on the metric its reward resembles. Two other CT systems (NV-Reason-CT, MedGemma 1.5) use RL but do not report a model without it. The cleanest comparisons are on chest X-ray, where the gain depends on the reward and is sometimes absent. The well-known medical RL results on multiple-choice questions use single 2D images, so they say little about 3D report writing.

### 3D CT

- *Astra* is the only 3D CT report generator among the papers covered here with an ablation of the RL stage. Its authors summarise: mean relative improvements in RadBERT micro-F1, Rate-Score and FORTE were 10.92%, 7.70% and 24.68% in the in-distribution setting respectively, and increased to 32.29%, 13.37% and 45.13% in the out-of-distribution setting [Wang et al. 2026b, Section 2.8 Reinforcement Learning enhances fine-grained caption ability]. On CT-RATE, the SFT model scores 0.3343 RaTE-Score and 0.3582 overall FORTE [Wang et al. 2026b, Table 2], and the RL model 0.3510 and 0.4400 [Wang et al. 2026b, Table 2]. RaTE-Score rises by 0.017, overall FORTE by 0.082. FORTE is the family of the training reward, so the larger gain is on the metric being optimised. RaTE-Score and RadBERT F1 are partly independent checks. Per case, 39.6% of cases showed substantial accuracy gains, whereas 21.9% declined, consistent with an overall precision improvement [Wang et al. 2026b, Section 2.8 Reinforcement Learning enhances fine-grained caption ability].
- *NV-Reason-CT* evaluates only its final model: the resulting GRPO checkpoint is used in the reported evaluations [Myronenko et al. 2026, Section 3.7 Group Relative Policy Optimization]. Its results cannot be split between SFT and GRPO.
- *MedGemma 1.5* says only that post-training used a combination of distillation and reinforcement learning (RL), and we used the same recipes as Gemma 3 [Sellergren et al. 2026, Section 2.2 Post-training], with one CT dataset of 282,963 examples listed for pretraining, distillation and RL [Sellergren et al. 2026, Table 1]. No comparison without RL is reported.
- *UniReason-Med* answers questions about 2D images and slice-serialised 3D volumes, not reports. Its stage ablation gives mean accuracy (2D, 3D) of 65.3 and 70.2 with SFT only [Chen et al. 2026b, Table 5], 66.8 and 69.3 with RL only [Chen et al. 2026b, Table 5], and 71.1 and 83.8 with SFT then RL [Chen et al. 2026b, Table 5]. On 3D, RL after SFT adds 13.6 points, and RL alone is no better than SFT alone. Grounding also improves without a box reward: Dice on AMOS22 goes from 0.36 to 0.42 [Chen et al. 2026b, Table 6] from SFT to SFT + RL.

### Chest X-ray

- *RadVLM-GRPO* finds that while strong SFT remains crucial for high base performance, RL provides additional gains on both tasks, whereas explicit thinking does not appear to further improve results [Gundersen et al. 2025, Abstract]. Starting from its SFT model, RadVLM scores RadGraph F1 19.0, GREEN 29.1 and RadCliQ 1.14 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’] (RadCliQ: lower is better), and after RL 25.8, 32.7 and 0.86 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’]. Starting from the general Qwen3-VL instead, RL adds more, from 10.8, 21.9 and 1.67 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’] to 22.5, 25.8 and 1.05 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’], but ends below RadVLM + RL on every reported metric. RL adds to the supervised stage here; it does not replace it.
- *SDR* compares rewards against the SFT model over 5 seeds (the authors note that Tabs. 1 and 2 report mean test-set scores over 5 random seeds [Gulluk et al. 2026, Section 4 Experiments]). The gain is not uniform. On ReXGradient with Qwen3-VL-2B, RadGraph F1 is 0.247 after SFT and 0.251, 0.244, 0.224 and 0.258 with the format, exact-match, Chamfer and Hausdorff rewards [Gulluk et al. 2026, Table 1]: the Chamfer reward, which the paper’s caption calls best on average, is below SFT on this metric. On MIMIC-CXR with the same model it is 0.198, 0.197, 0.153, 0.191 and 0.231 in the same order [Gulluk et al. 2026, Table 2]: exact match loses 0.045, Hausdorff gains 0.033.
- *Spatially gated rewards* improve all five reported metrics (BLEU-2, ROUGE-L, METEOR, RadGraph F1, and BERTScore) of the final report over the first SFT stage, which trained on reports without boxes, from 22.0, 25.3, 27.0, 16.9 and 52.0 [Musinguzi et al. 2026, Table 3] to 23.4, 28.5, 32.5, 27.9 and 56.3 [Musinguzi et al. 2026, Table 3]. The RL model starts from an intermediate SFT stage on grounded reasoning traces, and its reward verifies both the trace and the final report. With the trace alone verified, the paper reports RadGraph F1 23.2 against 27.9 for joint verification, so the gain is not due to the spatially gated reward alone. The authors caution that RL may still optimise for the reward function rather than genuine visual understanding [Musinguzi et al. 2026, Limitations].
- *REVA-PO* and *OISA* report gains over their own earlier stages (§3, §5), each on a single model.

### 2D question answering

MedVLM-R1 trained a 2B model with GRPO on 600 MRI questions and reports that it boosts accuracy from 55.11% to 78.22% across MRI, CT, and X-ray benchmarks [Pan et al. 2025a, Abstract]. 55.11% is the base model before any training. Against SFT on the same 600 questions, accuracy on MRI (in domain), CT and X-ray (out of domain), and the average is 94.00, 54.33, 34.00 and 59.44 after SFT [Pan et al. 2025a, Table 1] and 95.33, 70.33, 69.00 and 78.22 after GRPO [Pan et al. 2025a, Table 1]. The CT questions are single 2D images, and the training set is small. The authors themselves ask whether the model merely retrofits an explanation after predicting the correct answer [Pan et al. 2025a, Section 5 Results and Discussion, ‘Reasoning Competence and Interpretability’], and note that in open-ended question settings where no predefined options are provided, the model’s performance degrades substantially [Pan et al. 2025a, Section 5 Results and Discussion, ‘Limitations’]. Med-R1 reports that GRPO delivers 15.84% accuracy gains over SFT-tuned Qwen2-VL-2B (69.91% vs. 54.07%) [Lai et al. 2025, IV-B Cross-Modality Generalization] across eight modalities, with the qualification that we adopt a frame-level VQA setting for consistent evaluation across modalities, but this simplifies the real-world complexity of medical imaging. In practice, CT and MRI are volumetric [Lai et al. 2025, IV-G Limitations and Future Work]. On reasoning, it finds that No-Thinking-Med-R1 consistently outperforms Med-R1 in cross-modality settings [Lai et al. 2025, IV-D Analysis of No-Think], which agrees with RadVLM-GRPO’s result on thinking (P3.1 treats this question in full).

### Limits of the comparison

The gains above come from different base models, rewards, metrics, and datasets, and none of the 3D CT papers runs the same model with SFT only, with GRPO, and with DPO. Most RL gains are largest on the metric closest to the reward (FORTE in Astra, RadGraph F1 under the RadGraph reward in RadVLM-GRPO), so a held-out metric is needed in every comparison. No study among the papers covered here has radiologists compare 3D CT reports from the same model before and after RL. The SFT stage that these RL stages start from is the subject of P3.2 and P4.1. The metrics used to judge them are discussed in P4.4.

## 8. Summary and defaults

**In short.** RL after SFT samples several reports per scan, scores each with a program, and makes the better ones more likely. Its value depends almost entirely on the reward. Several single-metric rewards have been exploited. The rewards that worked combine a verifiable content check with constraints on form and length, or use a stable dense metric with a penalty that keeps the model near its SFT start. For 3D CT the controlled evidence is one study.

- **Algorithm.** GRPO with a group of 8 to 16 reports per scan, asymmetric clip (0.20 low, 0.28 high), learning rate near $10^{-6}$, starting from a strong SFT model. Average the loss over tokens rather than per response, or drop the length normalisation, to avoid rewarding short correct and long wrong reports (Dr. GRPO, DAPO).
- **Reward.** A verifiable content term (a finding set over a fixed ontology, regional attributes, or an entity graph), plus format, structure, and length terms, combined so that no single term can be maximised alone. Region-wise matching where the report spans several organs. Avoid single-metric rewards that have been seen to fail: RadGraph F1 alone, CheXpert F1 alone, IoU alone, RaTEScore alone.
- **KL.** A small penalty against the frozen SFT model ($\beta$ between 0.004 and 0.04) unless the reward already constrains the text strongly. NV-Reason-CT trains with none, REVA-PO collapsed with none. If the reference is moved, anchor it to validation performance rather than an average of the policy.
- **Checks.** Report length, held-out metrics not used in the reward, and a polarity-aware metric or radiologist review, since GREEN can be raised by normal statements (AMOS-MM).
- **Offline alternative.** DPO on metric-ranked pairs is cheap per epoch (OISA) and needs no reward server. It is only as good as the metric that ranks the pairs, and GREEN agreed with radiologists on 62% of the pairs they agreed on (100 collected, ties excluded).
- **Confidence.** For stated confidence, train with a strictly proper scoring rule (the log score), mask the loss to the confidence tokens, and use the confidences to flag sentences, not to delete them.

A minimal configuration in the form of these papers (illustrative, not taken from any single one):

``` yaml
algorithm: grpo
group_size: 16
clip: {low: 0.20, high: 0.28}
loss_aggregation: token_mean          # DAPO-style; avoids per-response length bias
kl: {beta: 0.01, reference: sft_frozen}
learning_rate: 1.0e-6
temperature: 1.0
max_new_tokens: 1300
reward:
  set_f1: {weight: 2.0, ontology: chest_30_findings, require_single_answer_block: true}
  structure: {weight: 0.5}
  length_band: {tokens: [180, 900], cap: 1.0}
monitor: [mean_length, entropy, held_out_metrics, polarity_aware_metric]
```

## 9. Open questions

- **RL against SFT in 3D CT reports.** Only Astra ablates its RL stage, and its largest gain is on the metric family it trains on. A comparison of the same SFT model with and without GRPO, scored by metrics outside the reward and by radiologists, is missing. NV-Reason-CT could provide one from its existing checkpoints.
- **Online against offline.** No CT study compares GRPO with DPO (or KTO) on the same model, data, and reward. Whether the cheaper offline method loses anything for reports is unknown.
- **A polarity-aware reward.** POLAR is fast enough to be called per rollout and weighs abnormal findings four times as heavily as normal ones, but it has not been used as a reward in any of the papers covered here. Whether it prevents normality padding in training, rather than in a model of the score, is untested.
- **The KL penalty.** NV-Reason-CT trains without one and REVA-PO collapses without one. A run of one system with $\beta = 0$ and $\beta > 0$ would show whether the difference lies in the reward, the modality, or the model.
- **Length.** None of the radiology papers compares per-response, token-level, and constant normalisation. RadVLM-GRPO’s short reports under RadGraph F1 could come from the reward, the normalisation or both.
- **Stated confidence for CT.** ConRad is chest X-ray, 4B, LoRA, a few thousand samples, with GREEN as target. Whether the approach works for 3D CT reports, and with a target closer to radiologists’ judgement, has not been studied.
- **What thinking adds under RL.** RadVLM-GRPO and Med-R1 find no gain from explicit reasoning; NV-Reason-CT and UniReason-Med train with it. P3.1 discusses the evidence. No CT study tests it under RL.

## 10. Check yourself

1.  SFT gives similar losses to a correct paraphrase of the reference and to a report that differs only in laterality, if both differ in the same number of tokens. Why, and how does a whole-report reward change this?
2.  Four reports for the same CT score 0.9, 0.6, 0.6, and 0.1. Which become more likely after one GRPO update, and which less?
3.  Compute the GRPO advantages for rewards 2.5, 1.8, 1.8, and 0.4 (standard deviation dividing by $G$). What happens if all four rewards are equal?
4.  Why does PPO need a value model, and how does GRPO avoid it? What does it give up?
5.  Reference set {pleural effusion, lung nodule, emphysema}. A report lists {pleural effusion, lung nodule, atelectasis}, has full structure and 600 tokens. What is NV-Reason-CT’s reward? What if the answer block also contains “no finding”?
6.  With GRPO’s per-response length normalisation, which responses get larger per-token gradients? Which direction does this push report length for correct and for incorrect reports?
7.  Write the DPO loss. What does it need that GRPO does not, and what does GRPO need that it does not? Where do OISA’s chosen and rejected reports come from?
8.  What happened when RadVLM was trained with RadGraph F1 alone as reward? Give two mechanisms that could produce it.
9.  On AMOS-MM, how much of the GREEN gain came from appending normal statements, and why does GREEN reward this? How would a polarity-weighted score change the incentive?
10. If a sentence is correct with probability 0.6, which stated confidence maximises the expected log score? Which maximises the expected value of $-|\hat p - f|$?
11. Which 3D CT study ablates RL against its own SFT model, and on which metrics? Why is its largest gain the least informative one?
12. NV-Reason-CT trains with $\beta = 0$; REVA-PO collapses without a KL term. Name two differences between the settings that could explain this.

Answers

1.  Cross-entropy weighs every token of the reference equally and does not know which tokens carry clinical meaning. A laterality error and a harmless rewording cost about the same. A reward computed from the whole report (for example set F1 over findings) can score meaning, but only what it is designed to check.
2.  The mean is 0.55. The report with 0.9 becomes more likely, the two with 0.6 slightly more likely (advantage $+0.05/\sigma$), and the one with 0.1 less likely.
3.  Mean 1.625, standard deviation 0.763, and advantages $+1.15$, $+0.23$, $+0.23$, $-1.61$. With equal rewards all advantages are 0 and the prompt contributes no gradient (only the KL term, if any).
4.  PPO estimates each token’s advantage with a learned value function, a second network of about the policy’s size, hard to train when only the last token is rewarded. GRPO uses the mean (and spread) of $G$ sampled rewards for the same input as baseline. It gives up per-token credit assignment (every token of a report gets the same advantage) and pays with $G$ samples per input.
5.  Set F1 $= 4/6 = 0.667$. $R = 2.0 \times 0.667 + 0.5 \times 1 + 0 = 1.833$. With “no finding” together with positive findings the set is contradictory: $r_{\text{set}} = 0$, $R = 0.5$.
6.  Shorter responses: each token’s loss is divided by the response’s own length. For positive advantages short correct responses gain more per token, pushing correct answers shorter; for negative advantages long incorrect responses are penalised less per token, letting incorrect answers grow long.
7.  $\mathcal L = -\log\sigma(\beta\log\frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \beta\log\frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)})$. DPO needs a fixed set of preferred and rejected pairs. GRPO needs sampling during training and a reward program. OISA generates one report per training image, groups the reports by CheXbert disease label, takes the top-scoring reports of each group under one metric (RadCliQ, RadGraph F1, or GREEN) as $y_w$ and a random other report of the same group as $y_l$, and repeats for three iterations with the improved model as new reference.
8.  RadGraph F1 rose slightly (19.0 to 20.1) while all other metrics fell and reports shrank from 207 to 93 characters on average. Fewer entities give fewer false positives (higher precision). Per-length normalisation gives short reports larger per-token updates. The paper does not separate them.
9.  Naive normality on top of better questions raised mean GREEN from 0.392 to 0.470 (+0.078), most in the pelvis (0.526 to 0.708). GREEN counts every matched statement equally and most reference statements are normal. With normal matches weighted 0.5 and abnormal 2 (POLAR), padding adds much less. In our model, five padded normals give about half the gain of one more true abnormal finding, against an equal gain under GREEN.
10. 6 of 10 under the log score (expected $-0.673$, against $-0.778$ at 8). The absolute-error reward has expected value $0.2\hat p - 0.6$, maximal at 10.
11. Astra: RaTE-Score, RadBERT micro-F1, and FORTE, in- and out-of-distribution, with a case-level analysis. FORTE gains most (0.358 to 0.440 overall on CT-RATE), but the reward is FORTE-based, so the gain is on the optimised quantity.
12. The reward (set F1 with structure and length terms against BLEU-4), the modality (3D CT against chest X-ray), the model, and the scale of training. Also the group size (16 against 4) and the normalisation of advantages and loss. Neither paper runs the other’s setting.

## References

- Ahmadian et al. 2024. Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs. https://arxiv.org/abs/2402.14740
- Azar et al. 2023. A General Theoretical Paradigm to Understand Learning from Human Preferences. https://arxiv.org/abs/2310.12036
- Baharoon et al. 2025. ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports. https://arxiv.org/abs/2507.22030
- Bani-Harouni et al. 2026. Calibrated Confidence Expression for Radiology Report Generation. https://arxiv.org/abs/2603.29492
- Buess et al. 2026 (POLAR). POLAR: Polarity-Aware and Anatomy-Conditioned Radiology Report Evaluation. https://aclanthology.org/2026.emnlp-main.2675.pdf
- Chen et al. 2026b. UniReason-Med: A Shared Grounded Reasoning Interface for 2D-to-3D Transfer in Medical VQA. https://arxiv.org/abs/2606.11740
- Delbrouck et al. 2022. Improving the Factual Correctness of Radiology Report Generation with Semantic Rewards. https://arxiv.org/abs/2210.12186
- Ethayarajh et al. 2024. KTO: Model Alignment as Prospect Theoretic Optimization. https://arxiv.org/abs/2402.01306
- Gao et al. 2022. Scaling Laws for Reward Model Overoptimization. https://arxiv.org/abs/2210.10760
- Gulluk et al. 2026. SDR: Set-Distance Rewards for Radiology Report Generation. https://arxiv.org/abs/2606.00440
- Gundersen et al. 2025. Enhancing Radiology Report Generation and Visual Grounding using Reinforcement Learning. https://arxiv.org/abs/2512.10691
- Guo et al. 2017. On Calibration of Modern Neural Networks. https://arxiv.org/abs/1706.04599
- Guo et al. 2026a. REVA-PO: Stabilizing Reinforcement Learning for Chest X-ray Report Generation. https://arxiv.org/abs/2607.10147
- Jain et al. 2021. RadGraph: Extracting Clinical Entities and Relations from Radiology Reports. https://arxiv.org/abs/2106.14463
- Kadavath et al. 2022. Language Models (Mostly) Know What They Know. https://arxiv.org/abs/2207.05221
- Lai et al. 2025. Med-R1: Reinforcement Learning for Generalizable Medical Reasoning in Vision-Language Models. https://arxiv.org/abs/2503.13939
- Liang et al. 2026d. SelfCue: Making a 3D CT Report Generator Say What It Already Knows. https://arxiv.org/abs/2609.31788
- Liu et al. 2025a. Understanding R1-Zero-Like Training: A Critical Perspective. https://arxiv.org/abs/2503.20783
- Miura et al. 2020. Improving Factual Completeness and Consistency of Image-to-Text Radiology Report Generation. https://arxiv.org/abs/2010.10042
- Musinguzi et al. 2026. Enhancing Visual Reasoning in Chest X-Ray Report Generation Using Reinforcement Learning. https://arxiv.org/abs/2609.31911
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Ostmeier et al. 2024 (GREEN). GREEN: Generative Radiology Report Evaluation and Error Notation. https://aclanthology.org/2024.findings-emnlp.21.pdf
- Ouyang et al. 2022. Training language models to follow instructions with human feedback. https://arxiv.org/abs/2203.02155
- Pan et al. 2025a. MedVLM-R1: Incentivizing Medical Reasoning Capability of Vision-Language Models (VLMs) via Reinforcement Learning. https://arxiv.org/abs/2502.19634
- Rafailov et al. 2023. Direct Preference Optimization: Your Language Model is Secretly a Reward Model. https://arxiv.org/abs/2305.18290
- Rennie et al. 2016. Self-critical Sequence Training for Image Captioning. https://arxiv.org/abs/1612.00563
- Schulman et al. 2017. Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347
- Sellergren et al. 2026. MedGemma 1.5 Technical Report. https://arxiv.org/abs/2604.05081
- Shao et al. 2024. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. https://arxiv.org/abs/2402.03300
- Singhal et al. 2023. A Long Way to Go: Investigating Length Correlations in RLHF. https://arxiv.org/abs/2310.03716
- Skalse et al. 2022. Defining and Characterizing Reward Hacking. https://arxiv.org/abs/2209.13085
- Tian et al. 2023. Just Ask for Calibration: Strategies for Eliciting Calibrated Confidence Scores from Language Models Fine-Tuned with Human Feedback. https://arxiv.org/abs/2305.14975
- Wang et al. 2026b. Astra: a generalizable report generation foundation model for 3D computed tomography. https://arxiv.org/abs/2605.31437
- Xiao et al. 2025. Online Iterative Self-Alignment for Radiology Report Generation. https://arxiv.org/abs/2505.11983
- Xiong et al. 2023. Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs. https://arxiv.org/abs/2306.13063
- Yu et al. 2025. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. https://arxiv.org/abs/2503.14476
- Ziegler et al. 2019. Fine-Tuning Language Models from Human Preferences. https://arxiv.org/abs/1909.08593
