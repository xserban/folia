# Language backbones for 3D CT vision–language models: scale, attention, thinking modes and radiology tokenization

Source: https://xserban.github.io/folia/ct-vlm/posts/p3-1-backbones/ · Version 0.7 (2026-12-07) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Myronenko et al. 2026, Section 1 Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 55 minutes at the default depth. This lecture opens Phase 3 of the series. It uses the shapes of Phase 1 and the interfaces of Phase 2 (P2.1 projectors, P2.2 position, P2.4 cost), and sits beside P3.2 (adaptation regimes) and P3.3 (failure modes on the language side).*

## Introduction

The last stage of a 3D CT vision–language model (VLM) is a language model that writes. The vision encoder turns the volume into tokens (Phase 1), a projector maps them into the language model’s input space (P2.1), and from then on an open-weight language model reads those tokens together with the instruction and produces the report one token at a time. NV-Reason-CT, which this series has used as a running example, couples the Qwen3.5-4B language model with a native 3D vision transformer initialised from COLIPRI weights [Myronenko et al. 2026, Section 1 Introduction]. MedGemma 1.5 is built on Gemma 3, and CT-CHAT and AdaRAG-CT on Llama 3.1 and 3.3.

The language model is usually the largest part of such a system: in M3D-LaMed, for example, the large language model (LLM) base constitutes 97% of all 6.9 billion parameters [Bai et al. 2024, A.1 Modules]. This raises two questions: whether a larger or better language model gives better reports, and which properties of a backbone matter. This lecture collects what the CT literature has measured on that question and adds the background needed to read it.

**Four questions.**

1.  *Scale.* With the visual path fixed, how much does report quality change when the language model grows from about 2B to 70B parameters, and why so little in the published studies (§2)?
2.  *Kind.* Besides size, what differs between the backbones in use: pretraining on images and text versus text only (§3), and how attention reaches across a long sequence of visual tokens: full attention in every layer, local windows with occasional global layers, or linear-attention layers (§4)?
3.  *Thinking.* Several backbones come in “thinking” variants that write out intermediate reasoning before answering. What has been measured in radiology, and what does it cost (§5)?
4.  *Tokenisation.* How does the backbone’s tokeniser cut a radiology report into tokens, how many tokens per word does it use, and what does that cost in context, memory, and generation time (§6)?

§1 surveys the backbones that 3D CT systems use, §7 gathers the evidence, and the trail (§11) lists where the briefing behind this lecture disagrees with its sources.

**Running examples.** (i) NV-Reason-CT on Qwen3.5-4B, whose encoder produces a 24 × 24 × 24 grid of 13,824 visual tokens [Myronenko et al. 2026, Section 2.3 Generative CT vision–language models], (ii) MedGemma 1.5 on Gemma 3, reading up to 85 axial slices of 256 tokens each, and (iii) for text, a CT-RATE findings section, which is 196 words long on average (§6).

**Related lectures.** Positional encoding inside the language model (multimodal RoPE) is the subject of P2.2, and the memory and time cost of long visual sequences is P2.4. This lecture refers to both. How much of the backbone to train, and with which method (frozen, LoRA, QLoRA, DoRA, full fine-tuning), is P3.2. Hallucinated findings, template collapse, and remedies at decoding time are P3.3.

## Background: the decoder-only language model

**In short.** The language model in a CT vision–language model (VLM) reads a sequence of tokens and predicts the next one, again and again. Text enters through a tokenizer, which cuts it into pieces from a fixed list (the vocabulary), and an embedding table, which turns each piece into a vector. A stack of identical blocks then mixes information between positions (attention) and transforms each position on its own (a feed-forward network). At the end, an output layer scores every entry of the vocabulary as the possible next token. Visual tokens from the projector skip the tokeniser and the embedding table and enter the stack directly. Backbones are released as a base model, an instruction-tuned model, and, increasingly, a “thinking” model that writes out its reasoning before the answer.

This section collects what the rest of the lecture assumes about the language model itself. Readers who know decoder-only transformers can skip to §1.

### From text to next-token scores

A decoder-only language model is autoregressive: it models a sequence $x_1,\dots,x_S$ as a product of next-token probabilities, $p(x_{1:S}) = \prod_s p(x_s \mid x_{<s})$. Five parts compute these probabilities.

1.  **Tokeniser.** It maps text to integer ids from a vocabulary of $V$ entries (§6). Qwen3.5-4B’s vocabulary has 248,320 entries, Gemma 3’s 262,144, Llama 3’s 128,000.
2.  **Embedding table** $E \in \mathbb{R}^{V\times d}$. Row $E_{x}$ is the input vector of token $x$. $d$ is the model width, 2,560 for Qwen3.5-4B and 3,072 for Phi-4-mini and for Phi-3-mini, which uses $3072$ hidden dimension, $32$ heads and $32$ layers [Abdin et al. 2024, Section 2 Technical Specifications].
3.  **A stack of $L$ blocks.** Each block applies self-attention, which lets every position read from earlier positions, and a feed-forward network (FFN), which transforms each position separately. Most current backbones use grouped-query attention (GQA), which uses an intermediate number of key-value heads [Ainslie et al. 2023, Abstract] to make the key–value (KV) cache smaller (P2.4).
4.  **Output head** $W \in \mathbb{R}^{d\times V}$. The final hidden state $h_s$ becomes $V$ scores (logits) $z_s = h_s W$, and a softmax turns them into the next-token distribution.
5.  **Decoding.** At inference the model picks or samples a token, appends it, and runs again. Each generated token is one decode step (P2.4).

In a CT VLM, the projector’s outputs replace embedding rows at the positions reserved for the image. Everything after that is unchanged. The language model therefore sees visual tokens as vectors of width $d$ that happen not to come from its own table.

### Parameter counts

The embedding table holds $V d$ parameters. When the output head reuses it ($W = E^{\top}$, called tied embeddings), that is all the vocabulary costs. Otherwise the head adds another $V d$. The blocks hold the rest: for a block with $H_q$ query heads, $H_{kv}$ key/value heads of dimension $d_h$, and a gated FFN of width $d_{\text{ff}}$, about

$$
P_{\text{block}} \approx \underbrace{2\,d\,H_q d_h + 2\,d\,H_{kv} d_h}_{\text{attention}} + \underbrace{3\,d\,d_{\text{ff}}}_{\text{gated FFN}} ,
$$

ignoring norms and biases. Scaling laws are usually written in the non-embedding count: Kaplan et al. found that performance depends most strongly on scale, which consists of three factors: the number of model parameters $N$ (excluding embeddings), the size of the dataset $D$, and the amount of compute $C$ [Kaplan et al. 2020, Section 1.1 Summary, ‘Performance depends strongly on scale, weakly on model shape’].

**Worked example.** Gemma 3’s report lists, for the 4B model, 417M vision-encoder, 675M embedding and 3,209M non-embedding parameters [Team et al. 2025, Table 1]. The embedding table is therefore 675 / (675 + 3,209) = 17.4% of the language model. The report does not give the width. With the 2,560 of the released model configuration (not in the texts we read) and a vocabulary of 262,144 we get $262{,}144 \times 2{,}560 = 671$M, close to the reported 675M. For the 27B model the same table is 1,416M of 27,016M, 5.2%: the vocabulary is a fixed cost, so it weighs most in small models. Qwen3.5-4B’s tied table of 248,320 entries at width 2,560 [Qwen/Qwen3.5-4B, Model Overview] holds 636M parameters, about 16% of its nominal 4B.

**Figure 1.** Embedding-table parameters (one $V \times d$ table) and their share of the language model for backbones used in 3D CT systems, computed from the published vocabulary size and width or taken from a reported split. (i) Gemma 3 4B: 675M of 3,884M (17.4%), (ii) Qwen3.5-4B: 636M of 4B (16%), and (iii) Llama 3.1 70B: 1,049M of 70B (1.5%). Small models with large vocabularies spend a sixth of their parameters on the table. *Try:* switch to “per token of text” to see the size of the output logits one token produces.

### Base, instruct, and thinking variants

Backbones are released in stages. A *base* model is the pretrained next-token predictor. An *instruct* model has had instruction tuning (and usually preference training) so that it follows a request and stops. A *thinking* model, or a model with a thinking mode, has been trained to write intermediate reasoning, typically between `<think>` and `</think>` tags, before the final answer (§5). Qwen3 integrates a thinking mode and a non-thinking mode into one model [Yang et al. 2025, Abstract], and Qwen3.5 models operate in thinking mode by default [Qwen/Qwen3.5-4B, Quickstart]. Most CT systems start from an instruct model: all five language models in Resolution Meets Reduction are instruction-tuned [Suprijadi et al. 2026, Section 2.5 Language Models].

### Context length

A backbone’s context length is the longest sequence it is built to handle, either from training or with an inference-time extension of the positional encoding (P2.2): 32K tokens for Qwen3-1.7B and 128K for Qwen3-4B [Yang et al. 2025, Table 1]. For Qwen3 the larger figure is reached at inference: all Qwen3 models are pre-trained on hundreds of billions of tokens with a sequence length of 32,768 tokens [Yang et al. 2025, Section 3.2 Pre-training Stage], and YaRN and dual chunk attention achieve a four-fold increase in sequence length capacity during inference [Yang et al. 2025, Section 3.2 Pre-training Stage]. Llama 3 and Gemma 3 support 128K: Llama 3’s largest model has a context window of up to 128K tokens [Grattafiori et al. 2024, Abstract] (CT-CHAT’s description of Llama 3.1 70B also gives a context size of up to 128k tokens [Hamamci et al. 2024b, Developing the CT-CHAT model]), and all Gemma 3 models support context length of 128K tokens, with the exception of the 1B model [Team et al. 2025, Section 2 Model Architecture]. A CT sequence is long but within these limits: NV-Reason-CT’s 13,824 visual tokens, or MedGemma 1.5’s 21,760. A model that accepts a long input does not necessarily use all of it. In text tasks, performance is often highest when relevant information occurs at the beginning or end of the input context, and significantly degrades when models must access relevant information in the middle of long contexts [Liu et al. 2023c, Abstract]. Whether the same holds for visual tokens in the middle of a CT sequence has not been tested in the papers read here.

## 1. The language models behind 3D CT systems

**In short.** The 3D CT systems in this series use a handful of open-weight families: Llama (Meta), Qwen (Alibaba), Gemma (Google, including MedGemma), Phi (Microsoft), and Mistral. Most use models of 2B to 8B parameters. A few try 14B to 70B. The families differ in vocabulary size (32,000 to 262,000 entries), in how their attention layers reach across a long sequence, and in whether they were trained on images before the CT work began. These differences, more than size, are what the next sections examine.

### Backbones of published CT systems

| System | Language model(s) | How the backbone is trained in the CT work | Source |
|:---|:---|:---|:---|
| NV-Reason-CT | Qwen3.5-4B | end-to-end supervised fine-tuning (SFT) of encoder, projector, and language model (LM), then reinforcement learning with group relative policy optimisation (GRPO) | (Myronenko et al. 2026) |
| MedGemma 1.5 4B | Gemma 3 4B | continued pretraining of the decoder (encoder frozen), then Gemma 3 post-training recipes with added medical data | (Sellergren et al. 2026) |
| CT-CHAT | Llama 3.1 8B and 70B; Vicuna 13B and Mistral 7B in the ablation | projector and LoRA low-rank adapters (rank 128) | (Hamamci et al. 2024b) |
| AdaRAG-CT | Llama-3.1-8B, Llama-3.3-70B | projector, then LoRA | (Liang et al. 2026a) |
| M3D-LaMed | LLaMA-2-7B | projector, then LoRA | (Bai et al. 2024) |
| AMOS-MM design-space study | Gemma 2B, Qwen2.5 3B, Phi-3 mini and medium, Mistral 7B, Llama 3.1 8B | frozen in the large language model (LLM) comparison | (Baharoon et al. 2025) |
| Resolution Meets Reduction (RMR) | Qwen3-1.7B, Qwen3-VL-2B and 4B, Phi-4-mini, Gemma-3-4B | projector, LoRA (r = 32) | (Suprijadi et al. 2026) |
| Hulu-Med | Qwen2.5-7B, Qwen3-14B, Qwen2.5-32B | three stages on 16.7M samples: alignment (LLM frozen), continual pretraining, instruction tuning | (Jiang et al. 2025) |

The rows rest on the reading cards:

- NV-Reason-CT jointly adapts the pretrained 3D encoder, learned projector, and language model [Myronenko et al. 2026, Section 1 Introduction].
- MedGemma 1.5 used the same recipes as Gemma 3, but with additional medical data [Sellergren et al. 2026, Section 2.2 Post-training].
- CT-CHAT’s LLM is trained with LoRA weights of rank 128 and alpha 256 together with the projector [Hamamci et al. 2024b, Developing the CT-CHAT model].
- AdaRAG-CT uses Llama-3.1-8B-Instruct and Llama-3.3-70B-Instruct [Liang et al. 2026a, Section 4.1 Base Model].
- M3D-LaMed uses LLaMA-2-7B directly as its base LLM [Bai et al. 2024, Section 4.1 Model Architecture, ‘4.1.3 LLM’].
- Hulu-Med’s decoders were continuously pretrained from Qwen2.5-7B, Qwen3-14B, and Qwen2.5-32B [Jiang et al. 2025, Overview of Hulu-Med, ‘Model Architecture and Training’].

How much of the backbone to train is the subject of P3.2.

### Vocabulary, attention, and context by family

| Backbone | Vocabulary | Tokeniser | Attention layout | Context |
|:---|---:|:---|:---|:---|
| Phi-3-mini | 32,064 | Llama-2 tokeniser | full attention | 4K (128K variant) |
| Llama 3.1 8B / 70B | 128,000 | tiktoken-based byte-pair encoding (BPE) | full attention, GQA (8 key–value (KV) heads) | 128K |
| Qwen3 (dense) | 151,669 | byte-level BPE | full attention, GQA | 32K (128K with YaRN for 4B and larger) |
| Phi-4-mini | 200,064 | o200k_base (tiktoken) | full attention, GQA | 128K |
| Qwen3.5-4B | 248,320 | (Qwen tokeniser) | 3 Gated DeltaNet : 1 gated attention | 262,144 |
| Gemma 3 | 262,144 | SentencePiece, byte-level | 5 local (1,024 tokens) : 1 global, GQA | 128K |

The sources:

- Phi-3-mini uses the Llama-2 tokeniser with vocabulary size of 32064 [Abdin et al. 2024, Section 2 Technical Specifications].
- Llama 3 combines 100K tokens from the tiktoken tokeniser with 28K additional tokens to better support non-English languages [Grattafiori et al. 2024, Section 3.2 Model Architecture].
- Qwen3 implements byte-level byte-pair encoding with a vocabulary size of 151,669 [Yang et al. 2025, Section 2 Architecture].
- Phi-4-mini uses o200k_base with a vocabulary size of 200,064 [Microsoft et al. 2025, Section 2 Model architecture].
- Gemma 3 uses a SentencePiece tokeniser with split digits, preserved whitespace, and byte-level encodings, with 262k entries [Team et al. 2025, Section 2.2 Pre-training].

Qwen3.5-4B’s layout is 8 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN)) [Qwen/Qwen3.5-4B, Model Overview] (FFN: feed-forward network). Its card does not name the tokeniser, which we infer from the family. Context lengths and attention: Phi-3-mini has a default context length of 4K and a long-context version extended to 128K [Abdin et al. 2024, Section 2 Technical Specifications]. Phi-4-mini supports 128K context length based on LongRoPE [Microsoft et al. 2025, Section 2 Model architecture]. Gemma 3 uses Grouped-Query Attention (GQA) [Team et al. 2025, Section 2 Model Architecture]. The other rows are sourced in the Background.

Three properties separate these backbones more sharply than their size, and each gets a section. *Pretraining:* Qwen3-VL, Gemma 3, and Qwen3.5 were trained on images and text; Llama 3.1, Qwen3, Phi-3, and Phi-4-mini on text (§3). *Attention layout:* (i) in Llama and Qwen3 every layer attends over the whole sequence, (ii) in Gemma 3 five of every six layers see only the last 1,024 tokens, and (iii) in Qwen3.5 three of every four layers are linear-attention layers with a fixed-size state (§4, and P2.4 computes their cache sizes). *Vocabulary:* from 32,064 to 262,144 entries, with consequences for how many tokens a report takes and how much memory the output layer needs (§6). Position handling, including whether the backbone accepts three coordinates for visual tokens, is P2.2.

### Size

Most backbones in the table have 2B to 8B parameters. Larger models appear in three places: CT-CHAT and AdaRAG-CT at 70B, Hulu-Med at 14B and 32B, and the AMOS-MM study at 14B (Phi-3 medium). The next section asks what these larger models gained.

## 2. Scaling the language model

**In short.** Four CT studies changed the language model while keeping the visual side fixed. In all four, report quality moved little. In the AMOS-MM study, going from a 2B to a 14B model raised the GREEN score from 0.359 to 0.370. In Resolution Meets Reduction, five models from 1.7B to 4B differed by 2 to 5 F1 points, while changing the vision encoder moved the score by 15 to 16 points. In AdaRAG-CT, a 70B model scored lower than an 8B model. The likely reason is that the language model can only describe what the visual tokens carry; when the visual channel is thin (AdaRAG-CT passes five vectors per scan) or the dataset small, a larger language model has no additional information to describe. None of these studies tested a large backbone with a dense visual channel such as NV-Reason-CT’s 13,824 tokens.

### Expectations from text scaling laws

For text, larger language models trained on more data have lower loss in a predictable way. Kaplan et al. add a caveat that matters here: performance improves predictably as long as we scale up $N$ and $D$ in tandem, but enters a regime of diminishing returns if either $N$ or $D$ is held fixed while the other increases [Kaplan et al. 2020, Section 1.1 Summary, ‘Universality of overfitting’], and Chinchilla’s analysis concluded that the model size and the number of training tokens should be scaled equally [Hoffmann et al. 2022, Abstract]. In a CT vision–language model (VLM), the backbone arrives pretrained on trillions of text tokens. What is held fixed is the CT training set (a few thousand to fifty thousand reports) and the information in the visual tokens. A larger backbone brings more language knowledge, but report generation needs, above all, information about this patient’s scan, and that enters only through the projector.

### The four studies

**AMOS-MM (frozen backbones, 2B–14B).** Baharoon, Ma et al. trained only the projector on 1,287 training cases and used the 400 validation cases as their test set [Baharoon et al. 2025, ¶21], with M3D’s 3D vision transformer (ViT) as encoder, and swapped six instruction-tuned backbones (Baharoon et al. 2025). GREEN scores (Table 1; a language model counts clinically significant errors in the generated report) were 0.366 for Phi-3 mini 4B [Baharoon et al. 2025, t1], 0.370 for Phi-3 medium 14B [Baharoon et al. 2025, t1], 0.359 for Gemma 2B [Baharoon et al. 2025, t1], 0.359 for Llama 3.1 8B [Baharoon et al. 2025, t1], 0.353 for Mistral v0.3 7B [Baharoon et al. 2025, t1], and 0.341 for Qwen2.5 3B [Baharoon et al. 2025, t1]. The whole range is 0.029. Without Qwen2.5 it is 0.017. The authors conclude that the task is LLM-independent, for the large language models (LLMs) we tried, and using a slightly larger LLM or better LLM does not significantly increase performance [Baharoon et al. 2025, ¶27]. No confidence intervals are reported, and with 400 test cases differences of a few thousandths of GREEN are unlikely to be distinguishable from noise.

**Resolution Meets Reduction (LoRA, low-rank adaptation, 1.7B–4B).** Suprijadi et al. fixed the best visual path per dataset and encoder and swapped five instruction-tuned language models spanning 1.7B–4B parameters [Suprijadi et al. 2026, Section 2.5 Language Models], each adapted using LoRA with $r = 32$, $\alpha = 64$ [Suprijadi et al. 2026, Section 3.3 Training Setup]. Excluding one failed run, performance varies by only 2.2–5.3 F1 across Large-Language Models for a fixed dataset and Vision Encoder, substantially less than the more than 10-point gap between the vision transformer- and convolutional neural network-based encoders [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]; averaged over projectors and compression ratios, the spread between the best and the weakest Vision Encoder is 15.0 F1 on CT-RATE and 16.1 on Merlin [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. In the authors’ words, Parameter count alone is not predictive [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]. The 3.8B Phi-4-mini never beat the 2B Qwen3-VL, and the two 4B models each beat it in one of four settings.

**AdaRAG-CT (LoRA, 8B and 70B).** Liang et al. give the language model $K = 5$ embeddings: a global max-pooled embedding from CT-CLIP and four organ-specific embeddings [Liang et al. 2026a, Section 4.1 Base Model] and train an 8B and a 70B Llama with the same visual interface, the same projector design, and the same evaluation protocol [Liang et al. 2026a, B.2 Training, evaluation, and checkpoint selection]. The 8B base model obtains a Clinical F1 of 0.455; scaling to 70B does not improve this figure, and the 70B base model scores only 0.405 [Liang et al. 2026a, Section 5.2 Main Results]. The authors’ reading is that both models read the same impoverished visual representations, so the larger decoder has no additional signal to exploit [Liang et al. 2026a, Section 5.2 Main Results]. Their principal component analysis finds that CT-CLIP concentrates 90% of its variance in only 2 of 512 principal components [Liang et al. 2026a, Abstract] with average pooling (the number of components needed for 90% of the variance, dim90, is 2). With max pooling, the kind AdaRAG-CT feeds the model, dim90 rises to about 110 but the participation ratio remains only 6.7 [Liang et al. 2026a, Section 3.1 Encoded but Narrow], so most of the extra spread is noise. The participation ratio is an effective number of dimensions that equals the embedding dimension when all dimensions carry equal variance and approaches 1 under complete collapse [Liang et al. 2026a, A.1 PCA and linear probe protocol details]. Retrieved report text helps both sizes by about the same amount (+0.025 and +0.021), which fits the reading that the missing information is visual, not linguistic.

**CT-CHAT (LoRA, 8B and 70B, four LLMs).** Hamamci et al. evaluated CT-CHAT with 4 different LLMs and selected 70B Llama 3.1, outperforming others in key metrics [Hamamci et al. 2024b, CT-CHAT: Developing a multimodal AI assistant with CT-RATE and CT-CLIP], and in their discussion write that the choice of LLM has minimal impact on CT-CHAT’s accuracy, whereas including the volume as input is crucial [Hamamci et al. 2024b, Discussion]. The per-model numbers are in a figure and a supplementary table. AdaRAG-CT’s comparison table reproduces the 8B and 70B report-generation numbers: BLEU-1 0.494 against 0.498, ROUGE-L 0.584 against 0.581, METEOR 0.311 for both and LLaMA score 7.440 against 7.429 [Liang et al. 2026a, Table 4]. The projector passes 256 learned latent queries [Hamamci et al. 2024b, Developing the CT-CHAT model], so here too the visual channel is a fixed, compressed summary.

**Figure 2.** Reported scores against language-model size, with the visual path fixed in each series. Each series in the menu is one study and one metric (default: AMOS-MM). The y axis spans the study’s own scale. Grey band: the spread across language models. Ochre bar (RMR only): the spread across vision encoders reported by the same paper (15.0 F1 on CT-RATE, 16.1 on Merlin). The AMOS-MM series spans 0.029 GREEN from 2B to 14B; the AdaRAG-CT series falls by 0.050 from 8B to 70B. *Try:* show the RMR Merlin–Primus series with and without the Gemma-3-4B run that collapsed to 20.5 F1.

### Explanations and limits of the scaling studies

Three explanations fit the data, and the studies cannot fully separate them.

1.  **The visual channel is the bottleneck.** AdaRAG-CT’s five embeddings and CT-CHAT’s 256 pooled queries carry a summary of the scan. RMR’s spread across encoders (15–16 F1) is three to seven times its spread across language models, which points the same way. A language model cannot report a finding whose evidence the projector did not pass on.
2.  **The training sets are small, and the backbone is mostly frozen or adapted with LoRA.** AMOS-MM trains on 1,287 cases with a frozen backbone and observed that increasing the number of tunable parameters in the LLM correlates negatively with performance [Baharoon et al. 2025, ¶29]. A larger model adapted on the same few thousand reports has more capacity to overfit and the same amount of supervision (P3.2).
3.  **The metrics are coarse.** RMR’s clinical macro F1 measures fidelity to a flawed teacher rather than true clinical ground truth [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion]. GREEN can be raised by appending template sentences of normal findings (AMOS-MM’s own augmentation shows GREEN does not always correlate with the other metrics [Baharoon et al. 2025, ¶34]). Small real differences in language quality may not register (P1.3, P3.3).

**Comparability limits.** The four studies differ in dataset (AMOS-MM abdomen-heavy, CT-RATE chest, Merlin abdomen), metric (GREEN, macro F1, support-weighted F1, lexical scores), training regime (frozen, LoRA r = 32, LoRA r = 128), and the number of visual tokens. RMR tuned its learning rates on Qwen3-VL-2B only, so the remaining results may therefore underestimate the performance attainable with model-specific tuning [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]. AdaRAG-CT picked the manually selected checkpoint with the best Clin-F1 on the validation set [Liang et al. 2026a, B.2 Training, evaluation, and checkpoint selection] and reports these validation numbers. Only RMR reports variation over seeds. No study above 14B used a dense visual channel, and none compared backbones on a model that, like NV-Reason-CT, trains the whole stack end to end. “Scaling saturates” is therefore a statement about small CT datasets and compressed visual inputs, not a property of language models.

#### Size and other tasks (research level)

Language-model size does matter for tasks that draw on knowledge stored in the backbone. In medical text question answering, m1 finds that insufficient medical knowledge is a key bottleneck that prevents further performance gains through test-time scaling [Huang et al. 2025, Abstract], and that capacity and data help. MedGemma 1.5’s report shows the other side: specialising the 4B model for imaging cost a degradation in general knowledge reasoning compared to both its predecessor, MedGemma 1 4B and the foundational Gemma 3 4B [Sellergren et al. 2026, Appendix A CT-RATE Evaluation]. For CT report generation, whose sentences are largely templated (P3.3), the knowledge needed is mostly in the image; for follow-up questions, differential diagnosis, or explanation (§5), backbone knowledge may matter more, and those tasks have not been compared across sizes in the CT papers read here.

## 3. Backbone pretraining and initialisation

**In short.** A language model that was already trained to read images (a vision–language model) seems to read CT visual tokens more easily than a text-only model of the same size, even when its own image encoder is thrown away and replaced by a CT encoder. The best evidence is one near-controlled comparison: a text-only Qwen3 model and a vision–language Qwen3 model whose language parts have the same architecture and size. The vision–language one was better in all four settings, by margins that on one dataset are within run-to-run variation. Swapping backbones also needs retuning: one model with borrowed learning rates collapsed. In MedGemma 1.5, medical specialisation of the backbone cost some general knowledge.

### Multimodal versus text-only initialisation

In CT vision–language models (VLMs) that attach their own CT encoder, the backbone’s vision tower, if it has one, is discarded (slice-based systems such as MedGemma 1.5 keep Gemma 3’s vision encoder architecture instead): RMR replaces the native vision pathway with its frozen vision encoder and vision-language projector [Suprijadi et al. 2026, Section 2.5 Language Models]. What remains of the multimodal pretraining is in the language weights: layers that have learned to read a stream of projected visual vectors alongside text.

RMR offers a near-controlled test. Qwen3-1.7B and Qwen3-VL-2B provide a near-controlled comparison of language-only and vision–language pretraining, as their language backbones are parameter-identical and the original vision tower of Qwen3-VL-2B is replaced by the medical Vision Encoder [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]. Qwen3-VL-2B performs better in all four settings, by 0.6–0.8 on CT-RATE and 2.5–4.1 on Merlin [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice], from which the authors suggest that vision–language pretraining improves the language backbone’s ability to consume visual embeddings even when the original Vision Encoder is discarded [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice].

**Worked numbers.** From Table 6: (i) CT-RATE with Primus, 46.5 against 47.3 [Suprijadi et al. 2026, Table 6], (ii) CT-RATE with Curia, 49.2 against 49.8 [Suprijadi et al. 2026, Table 6], (iii) Merlin with Primus, 44.2 ± 4.1 against 48.3 ± 1.8 [Suprijadi et al. 2026, Table 6], and (iv) Merlin with Curia, 46.5 against 49.0 [Suprijadi et al. 2026, Table 6]. The CT-RATE gaps (0.8 and 0.6) are about one seed standard deviation (0.2 to 1.0). The Merlin gaps (4.1 and 2.5) are larger than the deviations of the multimodal model but, for Primus, about equal to the 4.1 deviation of the text-only one. The direction is consistent. Its size on CT-RATE is within run-to-run variation. “Near-controlled” also leaves something uncontrolled. RMR establishes that the two language backbones have the same architecture and size. It does not describe how Qwen3-VL-2B’s language weights were trained during its vision–language stages, or on how much data. If they started from Qwen3-1.7B, the comparison is between a text model and the same model after more training of a particular kind, and “more training” and “multimodal training” are not separated.

Other comparisons in the same table mix size, family, and pretraining: Gemma-3-4B and Qwen3-VL-4B are multimodal, Phi-4-mini is text-only, and all three ran with learning rates tuned for Qwen3-VL-2B.

### Retuning after a backbone swap

One RMR run failed outright: Gemma-3-4B with Primus on Merlin reproducibly collapses to 20.5 F1 despite performing strongly elsewhere, highlighting the need to retune the language-side optimisation when exchanging the Large-Language Model [Suprijadi et al. 2026, Section 4.3 Impact of Large-Language Model Choice]. The same backbone gives the best CT-RATE test result in the paper’s comparison with the literature, where Gemma-3-4B is used for the token-reducing configuration on CT-RATE [Suprijadi et al. 2026, Section 4.4 Comparison to State-of-the-art]. A ranking of backbones under one set of hyperparameters is therefore partly a ranking of how well that set suits each backbone. The authors draw the practical conclusion: when excluding outliers, the Large-Language Model choice has an impact similar to that of the projector [Suprijadi et al. 2026, Section 5 Discussion, Limitations & Conclusion], and language-side hyperparameters must be retuned for each backbone.

AMOS-MM saw a milder version: Qwen 2.5 performs worse than all the other models, which could be a result of its training data [Baharoon et al. 2025, ¶27]. With a frozen backbone and one training recipe, a backbone-specific effect and a recipe-specific effect cannot be told apart.

### Medical continued pretraining

Two systems change the backbone itself before or during the CT work. For MedGemma 1.5, the vision encoder of MedGemma 1 (MedSigLIP) was frozen, and the language decoder underwent additional pretraining [Sellergren et al. 2026, Section 2.1 Pretraining], followed by post-training through distillation and reinforcement learning, with the same recipes as Gemma 3, but with additional medical data for both steps [Sellergren et al. 2026, Section 2.2 Post-training]. Its report notes a trade-off against general knowledge (§2) and finds that Qwen3 VL 4B demonstrates superior performance on general text-based biomedical knowledge tasks, such as MedQA, while MedGemma 1.5 significantly outperforms it in specialised clinical vision tasks [Sellergren et al. 2026, Section 4 Discussion, ‘Comparisons’]. Hulu-Med trained Qwen2.5 and Qwen3 decoders in a progressive three-stage curriculum: (1) vision–language alignment, (2) continual medical multimodal pretraining, and (3) mixed-modality instruction tuning [Jiang et al. 2025, Training Strategy], with the decoder frozen in the first stage, on a corpus of 9 million multimodal medical samples, 4.9 million medical text question answering (QA) pairs, 1.3 million multimodal general samples, and 1.5 million general text QA pairs [Jiang et al. 2025, Overview of Hulu-Med, ‘Training Dataset’], and reports that removing any single component degrades performance [Jiang et al. 2025, Analysis of Model Design and Data Curation]. Neither study isolates the effect of medical backbone training on 3D CT report generation. The MedGemma comparison is against a different family, and Hulu-Med’s ablation is on its whole benchmark suite.

### In practice

For a new CT VLM on a backbone of 2B to 8B parameters: (i) prefer a vision–language checkpoint of the family over its text-only sibling, (ii) budget a learning-rate search for each backbone tried, since the published comparisons show that one transferred configuration can fail outright, and (iii) expect the choice among good backbones of similar size to matter less than the encoder and the projector, on current CT datasets and metrics.

## 4. Attention across a long visual sequence

**In short.** A CT scan gives the language model thousands of visual tokens, and the backbones differ in how far each layer can look back. In Llama and Qwen3, every layer can look at every earlier token. In Gemma 3 (and so MedGemma), five of every six layers look only at the last 1,024 tokens, which for MedGemma 1.5’s 256-token slices is at most four slices. Only every sixth layer sees the whole scan. In Qwen3.5 (NV-Reason-CT), three of every four layers do not keep the tokens at all but a running summary of fixed size. Only every fourth layer looks at the tokens themselves. These designs save memory. Whether they make a model worse at relating findings far apart in the scan has not been measured in any CT paper we read.

### Full attention

In a full-attention layer, the token at position $s$ forms a query and compares it with the keys of all positions $\le s$ (the causal mask: a decoder reads left to right). For the answer tokens at the end of a CT prompt, that means all visual tokens, in every layer. The price is memory and time: the key–value (KV) cache grows with every token in every layer, and the attention products grow with the square of the sequence length (P2.4 computes both for Llama-3.1-8B and Qwen3.5-4B). Llama 3 and dense Qwen3 models use full attention in all layers, with grouped-query attention (GQA, several query heads sharing one key–value head) to shrink the cache.

### Local–global layers

A sliding-window attention layer lets position $s$ attend only to positions $s-W+1,\dots,s$. Stacking such layers widens the reach: in Mistral 7B’s description, the hidden state at layer $k$ can access tokens from the input layer at a distance of up to $W\times k$ tokens [Jiang et al. 2023b, Section 2 Architectural details]. Gemma 3 mixes the two kinds of layer: we interleave multiple local layers between each global layer, and assign a smaller span of only 1024 tokens to the local layers; only the global layers attend to long context, and we have 1 global for every 5 local layers [Team et al. 2025, Section 1 Introduction], in a pattern starting with a local layer as the first layer of the model [Team et al. 2025, Section 2 Model Architecture]. Local layers also keep a different rotary base: Gemma 3 increased the rotary position embedding (RoPE) base frequency from 10k to 1M on global self-attention layers, and keeps the frequency of the local layers at 10k [Team et al. 2025, Section 2 Model Architecture] (P2.2 explains what the base does).

**Worked example: MedGemma 1.5.** MedGemma 1.5 passes a maximum of 85 axial slices (21,760 vision tokens) [Sellergren et al. 2026, Section 2.3 Preprocessing, ‘2.3.1 Preprocessing of Volumetric Images’], so each slice is $21{,}760 / 85 = 256$ tokens, and prompts interleave the slices with slice indices (e.g., SLICE {index}) [Sellergren et al. 2026, Section 3.2 New Multi-Modal Evaluations, ‘3.2.1 Condition Classification from 3D CT and M…]. A window of 1,024 tokens holds $\lfloor 1{,}024/256 \rfloor = 4$ whole slices, fewer once the slice-index text is counted. Consider the first answer token, at the end of the prompt:

- In a local layer it attends directly to the question and at most the last three whole slices: four slices are exactly 1,024 tokens, and the question and the token itself also take positions in the window.
- After five consecutive local layers its reach, by the $W\times k$ bound, is at most $5 \times 1{,}024 = 5{,}120$ tokens, 20 slices.
- In a global layer it attends to all 85 slices.

So information from slice 10 can reach the answer either through a global layer, which reads it directly, or by being carried forward from token to token through the local layers, at most 1,024 positions per layer. A finding that is mentioned in relation to another finding 40 slices away (a nodule in the upper lobe and a node at the hilum, say) can be related directly only in the global layers, one layer in six.

**Figure 3.** What one token can attend to, layer by layer, in a slice sequence like MedGemma 1.5’s (85 slices of 256 tokens, window 1,024, 5 local : 1 global, starting with a local layer). Each row is one of the first 12 layers (two local–global cycles). Shaded cells are the slices the query token reaches directly in that layer (ochre in a local layer, slate in a global one) or only through the layers below it (light grey, an upper bound). With the defaults (the query at the end of slice 85, no question or label tokens), a local layer reaches 4 slices and five local layers at most 20. *Try:* add tokens for the slice-index label, or move the query token to the middle of the scan.

What the Gemma 3 report measured about this design was perplexity on text: we observe minimal impact on perplexity when changing this ratio [Team et al. 2025, Section 5.2 Local:Global attention layers], and the sliding window can be reduced significantly without impacting perplexity [Team et al. 2025, Section 5.2 Local:Global attention layers]. Both ablations were run on text-only models. Text has strong local structure; a CT slice sequence has long-range structure (both lungs, the length of the aorta). Whether five local layers in six hurt cross-slice reasoning is an open question. The briefing links the design to MedGemma 1.5’s laterality errors. We found no measurement that separates the attention layout from MedGemma 1.5’s other differences (2D slice encoder, slice sampling, training data), and P2.2 discusses the slice-based design itself.

### Linear-attention hybrids

Qwen3.5-4B, the backbone of NV-Reason-CT, goes further: its 32 layers follow 8 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN)) [Qwen/Qwen3.5-4B, Model Overview], where FFN is the feed-forward network. A Gated DeltaNet layer is a form of linear attention: linear transformers cut memory requirements during inference by reframing as a linear recurrent network (RNN) with matrix-valued states [Yang et al. 2024, Section 1 Introduction]. Instead of keeping every key and value, the layer keeps a state of fixed size and updates it as each token arrives. The gated delta rule decides what to overwrite and what to forget. For 13,824 visual tokens this is a large saving: only the 8 gated-attention layers keep a cache that grows with the sequence (P2.4: 0.52 GB per CT in 16-bit precision for Qwen3.5-4B, against 1.87 GB for Llama-3.1-8B, counting 464 text tokens as well and 32-bit DeltaNet states).

The saving has a known cost in text: for linear transformers, the number of orthogonal key-value pairs they can store is bounded by the model’s dimensionality [Yang et al. 2024, Section 1 Introduction], and challenges persist in managing information over long sequences, particularly for in-context retrieval tasks where traditional Transformers maintain their advantage [Yang et al. 2024, Section 1 Introduction]. In NV-Reason-CT, three layers in four therefore see the 13,824 visual tokens only as a summary carried in their state, and the eight gated-attention layers see them exactly. The design keeps every token and every 3D coordinate (P2.2) available to those eight layers. How the hybrid compares with a full-attention backbone of the same size on CT tasks has not been tested.

#### Published and missing comparisons (research level)

No CT paper we read changes only the attention layout of the backbone. RMR’s Gemma-3-4B (local–global) and Qwen3-VL-4B (full attention) differ in family, pretraining, and positional scheme as well, and in RMR’s setting the projector compresses the sequence before the language model, which shortens the distances the windows must bridge. AMOS-MM saw scores fall when the input resolution grew, and listed among possible causes the large language models (LLMs) inability to handle longer contexts and unreliable evaluation metrics [Baharoon et al. 2025, ¶30]. The study does not separate the two. A clean test would hold encoder, projector, data, and training fixed and swap the attention layout of one backbone family, or compare a local–global model at two window sizes, on questions whose answer needs two distant regions (left and right lungs, apex and base).

## 5. Thinking modes

**In short.** A “thinking” model writes out a chain of reasoning before it answers. On text reasoning tasks such as arithmetic word problems this improves results. In radiology the one controlled comparison we found, on chest X-rays rather than CT, came out the other way: thinking variants were mostly a little worse than direct answers and cost more to run. NV-Reason-CT trains its model to reason before reporting, but presents the reasoning as an explanation for a radiologist to check, not as a faithful record of how the model decided. Reasoning text costs generation time, token by token.

### Thinking modes and budgets

Chain-of-thought (CoT) prompting showed that generating a chain of thought, a series of intermediate reasoning steps, significantly improves the ability of large language models to perform complex reasoning [Wei et al. 2022, Abstract]. Reasoning models are trained to produce it. DeepSeek-R1 showed that the reasoning abilities of large language models (LLMs) can be incentivised through pure reinforcement learning, obviating the need for human-labelled reasoning trajectories [DeepSeek-AI et al. 2025, Abstract]. Most open models combine a supervised “cold start” on reasoning traces with reinforcement learning on verifiable rewards.

In Qwen3, the two behaviours live in one model. Its chat template uses /think and /no_think flags in the user query or system message; for non-thinking samples, an empty thinking block is retained in the assistant’s response [Yang et al. 2025, Section 4.3 Thinking Mode Fusion, ‘Chat Template Design’], and the length of thinking can be capped: when the length of the model’s thinking reaches a user-defined threshold, the thinking process is halted and a stop-thinking instruction is inserted [Yang et al. 2025, Section 4.3 Thinking Mode Fusion, ‘Thinking Budget’]. s1’s “budget forcing” does the same from outside the model and can also extend thinking, by forcefully terminating the model’s thinking process or lengthening it by appending “Wait” [Muennighoff et al. 2025, Abstract]. Thinking is the default in Qwen3.5 (§Background), the backbone of NV-Reason-CT.

**Inference cost.** Every thinking token is a decode step, generated one at a time after the prompt has been read. P2.4 shows that decode time per token is set mainly by reading the weights and cache from memory. A reasoning span of 500 tokens before a 300-token report therefore makes generation about $800/300 \approx 2.7$ times as long, for the same prompt (our arithmetic, ignoring the prefill, which is unchanged).

### Evidence in radiology

**RadVLM-GRPO (chest X-ray).** Gundersen et al. built an updated RadVLM on Qwen3-VL-8B, added a cold-start supervised fine-tuning (SFT) stage that equips the model with basic thinking ability [Gundersen et al. 2025, Abstract], and ran matched reinforcement learning (RL) with GRPO (group relative policy optimisation, a policy-gradient method that scores each sampled answer against the others for the same prompt) for thinking and non-thinking variants of both RadVLM and the general Qwen3-VL-8B (Gundersen et al. 2025). For report generation (GREEN, higher is better):

| Model            | Direct answer | Thinking |
|:-----------------|--------------:|---------:|
| Qwen3-VL-8B      |          21.9 |     18.5 |
| Qwen3-VL-8B + RL |          25.8 |     24.7 |
| RadVLM + RL      |          32.7 |     32.9 |

The values are from Table 1: Qwen3-VL 21.9 and Qwen3-VL-Thinking 18.5 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’], after RL 25.8 and 24.7 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’], RadVLM+RL 32.7 and RadVLM-Thinking+RL 32.9 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’]. Visual grounding showed larger gaps for the general model: anatomy mean average precision (mAP) 11.1 against 8.7 and abnormality mAP 5.1 against 1.2 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’] before RL, 79.0 against 68.8 and 36.0 against 27.6 [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’] after. The authors summarise: thinking models generally perform slightly worse than their instruct counterparts, with the exception of RadVLM+RL in report generation where both variants achieve comparable performance [Gundersen et al. 2025, Section 4.4 Results, ‘4.4.1 GRPO Consistently improves RadVLM and Qwen3-VL Perfor…’], and in our settings, direct answers provide similar or better performance with lower inference cost [Gundersen et al. 2025, Section 5 Conclusion, Discussion, Future Work].

The comparison has two features worth keeping in mind. The pattern is not uniform: before RL the thinking variant of Qwen3-VL is slightly ahead on four of the seven report metrics (ROUGE-L 15.0 against 14.0, BERTScore 43.1 against 42.0, RadGraph F1 10.9 against 10.8, and RadCliQ (RCQ), a composite of four report metrics where lower is better, 1.63 against 1.67), and RadVLM-Thinking+RL is marginally ahead on GREEN, ROUGE-L (30.0 against 29.9), CheXbert macro F1 (33.6 against 33.4), and anatomy grounding (84.9 against 84.5). And the thinking traces for the cold start were made by a larger model given the image and the ground truth [Gundersen et al. 2025, Section 3.1 Training data], which the authors flag as potentially biasing the model towards generating CoT that directly leads to that specific answer [Gundersen et al. 2025, Section 5 Conclusion, Discussion, Future Work]. Their list of possible causes includes a lack of vision modality in the thinking process [Gundersen et al. 2025, Section 5 Conclusion, Discussion, Future Work]: the reasoning is text about an image the model cannot look at again.

**The general model.** The same paper summarises the Qwen3-VL report for its largest model, Qwen3-VL-235B [Gundersen et al. 2025, Appendix H Qwen3-VL-235B Performance on Tasks], in which its instruct (non-thinking) variant outperforms the thinking variant on some tasks, including Document Understanding, 2D / 3D Grounding, Perception with Tools, and Multi-Modal Coding [Gundersen et al. 2025, Section 2.2 RL and thinking for VLMs], while the unweighted averages over benchmarks on different scales are close (79.26 against 79.43, with 28 benchmarks favouring instruct and 35 thinking [Gundersen et al. 2025, Appendix H Qwen3-VL-235B Performance on Tasks]).

**Medical text.** For medical question answering without images, m1 finds that a larger thinking budget helps, but an optimal reasoning token budget of approximately 4K, beyond which performance may degrade due to overthinking [Huang et al. 2025, Abstract], and that budget forcing does not necessarily improve the overall medical question answering (QA) performance and, in some cases, even introduces errors into previously correct responses [Huang et al. 2025, Abstract]. These are text tasks, where the knowledge to reason over is in the model; in image reporting it is in the visual tokens.

No CT study we read compares thinking and direct-answer variants of the same model.

### Reasoning as explanation

NV-Reason-CT trains reasoning in. Reasoning-enabled SFT responses place the clinical analysis within a … span [Myronenko et al. 2026, Section 3.5 Problem formulation and output representation], built from radiologists’ narrated reads and synthetic narrations, and GRPO then rewards the final finding set (Myronenko et al. 2026). The authors are explicit about what the text is: a reviewable clinical explanation that organises observations, relevant normal findings, uncertainty, and conclusions [Myronenko et al. 2026, Section 3.1 Overview], whose usefulness must be assessed through factual grounding, report quality, downstream task performance, and expert evaluation; it is not assumed to reveal the model’s internal computation [Myronenko et al. 2026, Section 3.1 Overview]. In their preliminary reader study, ratings were high for correctness, avoidance of unsupported statements, and acknowledgement of uncertainty, and lower for identifying initially missed findings [Myronenko et al. 2026, Figure 9]. They also note that controlled ablations are needed to isolate the contributions of the spatial interface, reasoning supervision, and GRPO [Myronenko et al. 2026, Section 6 Limitations].

Studies of text tasks support this caution: Turpin et al. found that CoT explanations can systematically misrepresent the true reason for a model’s prediction [Turpin et al. 2023, Abstract]: answers could be steered by a biasing feature, such as always putting the correct option first in the examples, which models systematically fail to mention in their explanations [Turpin et al. 2023, Abstract]. A radiology rationale that reads well can therefore still be a story told after the fact. P3.3 takes up how to test whether a report or its reasoning depends on the image (see also P2.3 on faithfulness tests).

### In practice

For report generation, the evidence available favours direct answers or a short, structured reasoning span: thinking variants were not better in the one matched radiology comparison, and they cost decode time. Where reasoning text is wanted for review, as in NV-Reason-CT, it should be evaluated as an explanation, for factual grounding against the image and the final report, rather than trusted as a trace. With Qwen3-family backbones, the mode is a template switch. It is worth checking which mode a published CT model used at evaluation, since the default differs between model versions (Qwen3.5 thinks by default).

## 6. Tokenisation of radiology text

**In short.** A tokeniser cuts text into pieces from a fixed list learned from some training text. Words that were common in that text become single pieces; rare words are cut into fragments. A tokeniser learned from general text cuts “bronchovasculature” into seven pieces; one learned from radiology reports keeps it whole. The average number of pieces per word is called fertility. In one study on small models trained from scratch, radiology-specific tokenisers gave better report summaries and needed less memory. After pretraining on medical abstracts, a general tokeniser caught up on CT reports, though not on chest X-ray reports. In a CT vision–language model (VLM), the report is short next to the thousands of visual tokens, so fertility matters less for the length of the input than for the number of generation steps, and the backbone’s tokeniser cannot easily be replaced.

### Learning a subword vocabulary

Words are too many to list, and characters make sequences long. Subword tokenisers sit in between: Sennrich et al. made neural models capable of open-vocabulary translation by encoding rare and unknown words as sequences of subword units [Sennrich et al. 2015, Abstract]. Their byte-pair encoding (BPE) starts from single characters and iteratively counts all symbol pairs and replaces each occurrence of the most frequent pair (‘A’, ‘B’) with a new symbol ‘AB’ [Sennrich et al. 2015, Section 3.2 Byte Pair Encoding (BPE)], and the final symbol vocabulary size is equal to the size of the initial vocabulary, plus the number of merge operations [Sennrich et al. 2015, Section 3.2 Byte Pair Encoding (BPE)]. To tokenise new text, the input text is first split into individual characters, and the tokeniser applies the learned merge operations in order [Warr et al. 2025, Section 2 Methodology, ‘Tokenizers in depth’].

**Worked example.** Take a corpus in which “effusion” appears 5 times and “fusion” 2 times, and mark word ends with “*”. The pair counts start with f·f (5), e·f (5), u·s (7), s·i (7), i·o (7), o·n (7), n·* (7), f·u (7). The most frequent pairs (7 each, ties broken alphabetically) are merged first, so after a few merges”fusion\_” is one symbol in both words, and “effusion\_” is e·f·fusion\_ until e·f and then ef·fusion\_ are merged. A word that never occurs in the corpus, such as “opacification”, is cut wherever the learned merges stop.

Two variants matter for the backbones in §1. SentencePiece can train subword models directly from raw sentences [Kudo and Richardson 2018, Abstract], without first splitting into words, and Gemma 3 uses it. Byte-level BPE starts from the 256 byte values rather than characters, so it has no out-of-vocabulary tokens [Wang et al. 2019, Abstract]. Qwen3 uses byte-level BPE, and Llama 3 uses tiktoken, which is also byte-level.

**Figure 4.** Byte-pair encoding learned on two toy corpora of 15 sentences each, one of everyday English and one of chest CT report sentences (both written for this figure), with the same number of merges. The test sentence below is tokenised by each. With 100 merges, the radiology-trained tokeniser keeps “consolidation”, “opacification”, “effusion”, and “nodule” whole, while the general one splits them into 6 to 9 pieces. The 16-word test sentence takes 61 tokens with the general tokeniser (fertility 3.81) and 31 with the radiology one (1.94). *Try:* set merges to 0 (characters only) and raise them step by step. Watch which pairs are merged first in each corpus.

### Fertility

Rust et al. define subword fertility as the average number of subwords produced per tokenised word; a minimum fertility of 1 means that the tokeniser’s vocabulary contains every single word in the text [Rust et al. 2020, Section 4.2 Tokenizer]. Fertility depends on the tokeniser and on the text: a tokeniser trained on web text has low fertility on news and higher fertility on radiology reports.

Warr et al. measured this for radiology (Warr et al. 2025). They compared the GPT-2 tokeniser, with a general-purpose vocabulary of size V ≈ 50k, and a medical tokeniser trained on PubMed abstracts with V = 30k [Warr et al. 2025, Section 3.1 Experimental Settings, ‘Tokenizer and model training’], and per-dataset tokenisers with vocabulary sizes ranging from 9 to 11k tokens [Warr et al. 2025, Section 3.1 Experimental Settings, ‘Tokenizer and model training’]. The general tokeniser splits bronchovasculature into b-ron-ch-ov-as-cul-ature [Warr et al. 2025, Table 4], multinodular into mult-in-od-ular and sternomastoid into st-ern-om-ast-oid [Warr et al. 2025, Table 4], and consolidation into cons-olid-ation [Warr et al. 2025, Table 4], which the biomedical tokeniser keeps whole. Overall, the domain-specific tokeniser captures all words that appear at least 3 times in the dataset, compared to an average of 2.7 tokens per word with the general tokeniser [Warr et al. 2025, Section 3.2 Results].

**Report length in tokens.** In CT-RATE, the Findings section averages 196 words (standard deviation 72) and the Conclusions 34 [Warr et al. 2025, Table 1]. COLIPRI counted the average Findings section of CT-RATE being 243 tokens long when using the CXR-BERT tokeniser [Wald et al. 2025b, Section 3.1 Report preprocessing], which would correspond to about 1.24 tokens per word (our ratio of averages from two studies with different preprocessing). At Warr’s general-tokeniser average of 2.7 tokens per word, the same 196 words would take about 529 tokens. That figure is an upper-end illustration: Warr et al. do not say whether the 2.7 is averaged over word types or over running text, or for which dataset, and common words (“the”, “no”, “lobe”) are single tokens, so the fertility of a general tokeniser on running CT report text is probably lower.

### Cost of fertility

Warr et al. estimate the activation memory of one training step of a decoder as

$$
M_{\text{act}} = 2BSV + 2BSD + N\big[16BSD + 2BS^{2}H\big],
$$

with batch size $B$, sequence length $S$, vocabulary $V$, width $D$, $N$ blocks, and $H$ heads (their Eq. 2 [Warr et al. 2025, Section 2 Methodology, ‘Vocabulary, sequence length, and required memory’]). The tokeniser determines vocabulary size $V$, which affects memory usage in the input and output layers via the $2BSV$ term; it also determines indirectly the sequence length $S$, which impacts memory across all layers, including quadratic terms [Warr et al. 2025, Section 2 Methodology, ‘Vocabulary, sequence length, and required memory’].

In a text-only model, $S$ is the text, so fertility drives every term. In a CT VLM most of $S$ is visual. **Worked example** (our arithmetic; Figure 5): NV-Reason-CT reads 13,824 visual tokens. A 196-word findings section at fertility 1.0 adds 196 tokens (1.4% of the sequence). At 2.7 it adds 529 (3.7%). For MedGemma 1.5’s 21,760 visual tokens the shares are 0.9% and 2.4%. Fertility barely changes the length of the input. It changes two other things:

- **Generation steps.** The report is written one token per decode step, so a tokeniser with fertility 2.7 needs 2.7 times as many steps as one with fertility 1.0 for the same words (P2.4 gives the time per step).
- **Output logits.** Each generated or supervised position produces $V$ logits. For Qwen3.5-4B ($V = 248{,}320$) at 2 bytes each (bfloat16, BF16), the 529 report positions produce 263 MB of logits per example in training; computing logits at all 14,353 positions, visual ones included, would take 7.1 GB, so implementations that compute the loss only on report positions matter more here than the tokeniser does.

The vocabulary itself costs parameters (Background): for small backbones with 200,000+ entries, the embedding table is about a sixth of the language model. Dagan et al. note that the compute cost of increasing the size of the vocabulary is negligible in practice for large language models (LLMs), but it can significantly impact memory usage, especially for smaller models [Dagan et al. 2024, Section 1 Introduction].

**Figure 5.** Text tokens and their cost for one report, as a function of words, fertility, and vocabulary, beside a fixed visual block. Defaults: 196 words (CT-RATE findings, Warr et al.), fertility 2.7 (Warr et al.’s general-tokeniser average, an upper-end value for running text), 13,824 visual tokens (NV-Reason-CT), and Qwen3.5-4B’s 248,320-entry vocabulary: 529 text tokens, 3.7% of the sequence, 529 decode steps, 263 MB of BF16 logits at the report positions. *Try:* set fertility to 1.0 and the visual block to MedGemma 1.5’s 21,760.

### Evidence on domain tokenisers

Warr et al. trained small language models (8 blocks, 8 heads, width 512 [Warr et al. 2025, Section 3.1 Experimental Settings, ‘Tokenizer and model training’]) to generate the Conclusion from the Findings section [Warr et al. 2025, Section 2 Methodology, ‘Problem Setting and Report Summarisation task’], with each tokeniser, from scratch and after pretraining on PubMed abstracts.

- **From scratch**, Warr et al. report that both tokenisers trained on medical text consistently outperform general-purpose tokenisers across all metrics, and the domain-Specific outperforms the Medical trained on PubMed [Warr et al. 2025, Section 3.2 Results]. On CT-RATE the macro F1 of the labels in the generated conclusions was 0.477 (specific), 0.458 (medical) and 0.402 (general) [Warr et al. 2025, Table 2], although in the same table the general tokeniser is slightly ahead of the medical one on RadGraph-XL F1 (0.192 against 0.175) and cosine similarity (0.822 against 0.819).
- **After PubMed pretraining**, the largest gains go to the General or Medical tokenisers; in some cases, these models approach the performance of LMs that use the domain-Specific tokeniser [Warr et al. 2025, Section 3.2 Results]. On CT-RATE the general tokeniser then matches or exceeds the specific one on five of seven metrics (specific keeps ROUGE-L and cosine similarity): macro F1 0.564 for specific [Warr et al. 2025, Table 3] against 0.568 for general, with RadGraph-XL F1 0.243 against 0.229 [Warr et al. 2025, Table 3]. On MIMIC-CXR it does not catch up: macro F1 0.521 for specific [Warr et al. 2025, Table 3] against 0.417 for general [Warr et al. 2025, Table 3]. The authors conjecture that pre-training helps the language model (LM) learn meaningful relationships between these fragments [Warr et al. 2025, Section 3.2 Results].
- **Memory.** domain-specific tokenisers consistently require less memory than a general-purpose tokeniser [Warr et al. 2025, Section 3.2 Results], through both shorter $S$ and smaller $V$.

The study is about small text models, not VLMs, and it does not test the tokenisers of current backbones (128,000 to 262,144 entries), whose fertility on CT reports has not, to our knowledge, been published. Llama 3’s report gives a sense of how much larger vocabularies compress general English: its tokeniser improves compression rates on a sample of English data from 3.17 to 3.94 characters per token [Grattafiori et al. 2024, Section 3.2 Model Architecture]. For radiology text, the figure is unknown.

### Keeping the backbone’s tokeniser

The embedding table and the output head are indexed by token id. Replacing the tokeniser changes the meaning of every row, and the backbone’s pretrained knowledge is stored in terms of the old pieces. In practice the tokeniser is generally kept unchanged when fine-tuning a base model [Dagan et al. 2024, Abstract]. Changing it is possible but expensive: for code, Dagan et al. found that when fine-tuning on more than 50 billion tokens, the tokeniser of a pre-trained LLM can be specialised to obtain large gains in generation speed and effective context size [Dagan et al. 2024, Abstract]. CT-RATE has 22,999 reports [Warr et al. 2025, Table 1]. At a few hundred tokens each, that is a few million tokens, four orders of magnitude short. The CT systems in §1 keep their backbone’s tokeniser: Hulu-Med states that it uses the tokeniser native to the LLM backbone, a BPE tokeniser with a vocabulary size of 152,064 tokens [Jiang et al. 2025, Model Architecture, ‘Text Tokenizer’].

Two lighter changes are common. Systems add a few special tokens: CT-CHAT adds four special tokens to the tokenisers of each model: , , , and [Hamamci et al. 2024b, Developing the CT-CHAT model]. NV-Reason-CT’s responses use the `<think>` span that Qwen3.5’s template already provides, plus an `<answer>` span (§5). And domain pretraining of the backbone teaches it to compose the fragments it already has, which is what Warr et al.’s PubMed result suggests and what MedGemma’s and Hulu-Med’s medical training may do at a larger scale (§3). The one setting where a domain vocabulary is natural is a model trained from scratch on abundant in-domain text: PubMedBERT found that for domains with abundant unlabelled text, such as biomedicine, pretraining language models from scratch results in substantial gains over continual pretraining of general-domain language models [Gu et al. 2020, Abstract], but that is a BERT-sized encoder, not a generative backbone.

## 7. Published evidence

**In short.** The controlled comparisons of language backbones in 3D CT are few, small, and mostly single-run. They agree that, with today’s datasets and compressed visual inputs, the size of the language model matters much less than the vision encoder. One near-controlled comparison favours backbones pretrained on images. There is no CT comparison of attention layouts, thinking modes, or tokenisers. The closest evidence comes from chest X-ray (thinking) and small text models (tokenisers).

### Comparisons in which the language model is the variable

| Study | What is varied | Setting | Effect |
|:---|:---|:---|:---|
| AMOS-MM | 6 backbones, 2B–14B | frozen large language model (LLM), M3D projector; 400 test cases; GREEN | 0.341–0.370; Gemma 2B → Phi-3 medium 14B: +0.011 |
| RMR | 5 backbones, 1.7B–4B | LoRA r = 32; CT-RATE and Merlin; macro F1, seed mean | spread 2.2–5.3 F1 (encoders: 15.0 and 16.1) |
| RMR | Qwen3-1.7B vs Qwen3-VL-2B | same as above | VL better in 4/4 settings: +0.6 to +0.8 (CT-RATE), +2.5 to +4.1 (Merlin) |
| RMR | Gemma-3-4B, transferred learning rates | Merlin, Primus | collapse to 20.5 F1 (other backbones 44.2–49.5) |
| AdaRAG-CT | Llama 8B vs 70B | 5 visual embeddings, LoRA; CT-RATE validation; weighted F1 | 0.455 → 0.405 (with retrieval 0.480 → 0.426) |
| CT-CHAT | 4 backbones incl. Llama 8B and 70B | 256 pooled tokens, LoRA r = 128 | “minimal impact”; 70B chosen; lexical scores within 0.004 |

### Closest evidence for the other questions

| Question | Study | Setting | Effect |
|:---|:---|:---|:---|
| thinking vs direct | RadVLM-GRPO | chest X-ray, Qwen3-VL-8B, GRPO | GREEN 21.9 vs 18.5 (no RL), 25.8 vs 24.7 (RL), 32.7 vs 32.9 (RadVLM+RL) |
| thinking budget | m1 | medical text question answering (QA) | gains up to about 4K thinking tokens, then decline |
| tokeniser | Warr et al. | 8-layer language model (LM), findings → conclusion; CT-RATE and MIMIC-CXR macro F1 | from scratch: 0.477 specific vs 0.402 general; after PubMed pretraining: 0.564 vs 0.568 (MIMIC-CXR: 0.521 vs 0.417) |
| local:global ratio | Gemma 3 | text-only perplexity | minimal impact |

All numbers are those quoted with their sources in §2–§6.

### Missing evidence

- **A scaling study with a dense visual channel.** All four CT comparisons of size pass a compressed visual summary (five embeddings, 256 queries, a pooled grid) or stop at 4B. Whether a larger backbone helps a model that receives every one of 13,824 tokens, trained end to end as NV-Reason-CT is, is untested.
- **Attention layout.** No comparison of full, local–global, and linear-attention backbones on CT tasks, in particular on questions that relate distant regions.
- **Thinking in CT.** No matched comparison of thinking and direct-answer variants on 3D CT. NV-Reason-CT calls for one.
- **Fertility of current tokenisers on CT reports.** No published measurement for the Qwen, Gemma, Llama, or Phi tokenisers on CT-RATE or Merlin reports.
- **Variation.** Only RMR reports seed variation. None of the studies reports confidence intervals for the backbone comparison.

## 8. Summary

**In short.** On current CT datasets, the language model is rarely the limiting part of a CT vision–language model (VLM): changing its size moves report scores a little, while changing the vision encoder moves them a lot. The evidence favours a backbone that has already learned to read images, with a learning rate tuned for it. Backbones differ in how their attention reaches across thousands of visual tokens and in how many pieces they cut a report into, but neither difference has been tested on CT. Thinking variants were not better at radiology reporting in the one matched comparison, and their reasoning is an explanation to check, not a record of how the model decided.

- The backbones of 3D CT systems are open-weight models of 2B to 8B parameters in most cases (Llama, Qwen, Gemma, Phi, Mistral), with a few at 14B–70B (§1).
- In the four CT studies that vary the backbone with the visual path fixed, report scores change little with size: 0.029 GREEN across 2B–14B (AMOS-MM), 2.2–5.3 F1 across 1.7B–4B against 15–16 F1 across encoders (RMR), and a drop from 8B to 70B with five visual embeddings (AdaRAG-CT). These results are for small datasets and compressed visual inputs (§2).
- A vision–language checkpoint beat its text-only sibling in 4 of 4 RMR settings. Backbones need their own learning rates (§3).
- Gemma 3’s local layers see 1,024 tokens, at most four of MedGemma 1.5’s slices. Qwen3.5’s linear-attention layers keep a fixed-size state. Only one layer in six (Gemma 3) or four (Qwen3.5) sees the whole sequence exactly (§4).
- Thinking variants were slightly worse than direct answers in the matched chest X-ray study, at a higher decode cost. Reasoning text should be evaluated as an explanation (§5).
- General tokenisers split radiology words into several pieces (2.7 tokens per word on average for GPT-2 in Warr et al., an average whose scope the paper does not state). In a CT VLM this changes the number of generation steps and the logits memory more than the input length. CT systems keep their backbone’s tokeniser (§6).

## 9. Open problems

**In short.** The useful experiments are simple to state: compare backbone sizes with every visual token passed in, compare attention layouts on questions that link distant parts of the scan, compare thinking and direct answers on CT, and measure how many tokens current tokenisers spend on CT reports.

**Scaling with a dense visual channel.** Train the same encoder and projector, passing all visual tokens, with backbones of one family at 2B, 8B, and 30B or more, each with its own learning-rate search and several seeds. AdaRAG-CT’s result predicts no gain when the visual input is thin. The open question is whether a dense input changes that.

**Attention layout and distance.** Hold everything else fixed and vary the window and the local:global ratio of one backbone, or compare a hybrid linear-attention model with its full-attention sibling, on questions whose answers need two distant regions: comparing the two lungs, following a vessel, staging across the chest and abdomen.

**Thinking on CT.** A matched comparison of thinking and direct-answer variants on 3D CT report generation and visual question answering (VQA), with the reasoning checked against the image (does each stated observation correspond to a region?) and against the final answer (P3.3).

**Fertility of current tokenisers.** Tokenise the CT-RATE and Merlin reports with the Qwen3, Qwen3.5, Gemma 3, Llama 3, and Phi-4 tokenisers and report fertility, the share of words split, and the most fragmented clinical terms. This needs no training and would settle the size of the cost estimated in §6.

**Vocabulary adaptation at small scale.** Whether adding a few hundred radiology tokens to a backbone’s vocabulary, with sensibly initialised embeddings, helps report generation when the CT training set is only a few million tokens.

## 10. Check yourself

1.  Gemma 3 4B has a vocabulary of 262,144 entries and (in its released configuration) width 2,560. How many parameters does one embedding table hold, and what share of the 3,884M language-model parameters is that? Why is the share smaller for Gemma 3 27B?
2.  In AdaRAG-CT the 70B backbone scored lower than the 8B one. What did both receive from the scan, and why does that make the result hard to read as a statement about language models in general?
3.  RMR reports a spread of 2.2–5.3 F1 across language models. Which run was excluded, and why does the authors’ explanation of it matter for any ranking of backbones?
4.  Qwen3-1.7B and Qwen3-VL-2B differ by 0.6 F1 on CT-RATE with Curia. The seed standard deviations are 0.5 and 1.0. What can and cannot be concluded?
5.  MedGemma 1.5 gives each slice 256 tokens and Gemma 3’s local window is 1,024 tokens. How many whole slices can a token at the end of the last slice see in a local layer, and how many the first answer token, which comes after the question? After five consecutive local layers, at most? What changes in a global layer?
6.  In Qwen3.5-4B, how many of the 32 layers keep a cache that grows with the sequence, and what do the others keep instead?
7.  In RadVLM-GRPO, on which comparisons did the thinking variant do as well as or better than the direct answer, and on which worse? Name one reason given by the authors for the difference.
8.  Train BPE by hand on a corpus with “effusion” ×5 and “fusion” ×2, breaking ties alphabetically. Which pair is merged first, and after how many merges is “effusion\_” a single symbol?
9.  A general tokeniser splits “bronchovasculature” into b-ron-ch-ov-as-cul-ature. What is its fertility on that word? If a 196-word report has fertility 2.7, how many tokens is it, and what share of NV-Reason-CT’s sequence (13,824 visual tokens) is that?
10. Warr et al. found domain tokenisers clearly better when training from scratch. Why does that not mean a CT VLM built on Qwen3.5-4B should replace its tokeniser? Give two reasons.

Answers

1.  $262{,}144 \times 2{,}560 = 671$M (the report gives 675M), 675 / 3,884 = 17.4%. The table grows with width only, while the blocks grow with width squared and depth: at 27B it is 1,416M of 27,016M, 5.2%.
2.  Five embeddings: one global CT-CLIP vector and four organ vectors, whose effective dimensionality is low (a participation ratio of 6.7 for the max-pooled CT-CLIP embedding). Both models see the same thin summary, so the larger one has nothing more to describe. The result says the visual channel was the bottleneck in that setup, not that large backbones never help.
3.  Gemma-3-4B with Primus on Merlin, which collapsed reproducibly to 20.5 F1 with learning rates transferred from Qwen3-VL-2B. Without per-backbone tuning, a ranking partly measures how well one hyperparameter set suits each backbone.
4.  The direction agrees with the other three settings, but a 0.6 difference is within one seed standard deviation. On CT-RATE alone it is not distinguishable from run-to-run variation. The comparison also does not separate “multimodal training” from “more training”.
5.  Four slices ($\lfloor 1{,}024/256 \rfloor$) for the last image token, fewer if slice-index text is counted. The first answer token at most three, since the question and the token itself also occupy the window. At most $5 \times 1{,}024 = 5{,}120$ tokens, 20 slices, and only by carrying information token to token. A global layer attends to all 85 slices directly.
6.  Eight (the gated-attention layers, one in every four). The 24 Gated DeltaNet layers keep a state of fixed size, updated as each token arrives.
7.  Thinking was (i) comparable or slightly better for RadVLM+RL on GREEN (32.9 vs 32.7) and anatomy grounding after RL (84.9 vs 84.5), and also marginally on ROUGE-L and CheXbert macro F1 (Qwen3-VL-Thinking+RL also edges CheXbert macro F1, 22.4 against 22.3), (ii) better for Qwen3-VL before RL on ROUGE-L, BERTScore, RadGraph F1, and RadCliQ, and (iii) worse on GREEN for Qwen3-VL (18.5 vs 21.9, 24.7 vs 25.8 after RL) and on most grounding results. Reasons offered: cold-start degradation, uninformative traces, no visual input during thinking, little radiology data in pre- and post-training. The cold-start traces were generated with the ground truth.
8.  f·u (count 7, first alphabetically among the pairs with count 7). “fusion\_” is complete after 6 merges (f·u, fu·s, fus·i, fusi·o, fusio·n, fusion·*). Then e·f and ef·fusion* (count 5 each) make “effusion\_” a single symbol after 8 merges.
9.  7 tokens for one word, so fertility 7 on that word. $196 \times 2.7 \approx 529$ tokens. $529 / (13{,}824 + 529) = 3.7\%$.
10. The embedding table and output head are indexed by the old tokens, so the pretrained knowledge would have to be re-learned. Dagan et al. needed more than 50 billion tokens of fine-tuning to switch tokenisers for code, against a few million tokens of CT reports. And after pretraining on medical text the general tokeniser caught up in Warr et al.’s CT-RATE results, so the gain to be had is uncertain.

## References

- Abdin et al. 2024. Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone. https://arxiv.org/abs/2404.14219
- Ainslie et al. 2023. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. https://arxiv.org/abs/2305.13245
- Baharoon et al. 2025. ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports. https://arxiv.org/abs/2507.22030
- Bai et al. 2024. M3D: Advancing 3D Medical Image Analysis with Multi-Modal Large Language Models. https://arxiv.org/abs/2404.00578
- Dagan et al. 2024. Getting the most out of your tokenizer for pre-training and domain adaptation. https://arxiv.org/abs/2402.01035
- DeepSeek-AI et al. 2025. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. https://arxiv.org/abs/2501.12948
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Gu et al. 2020. Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing. https://arxiv.org/abs/2007.15779
- Gundersen et al. 2025. Enhancing Radiology Report Generation and Visual Grounding using Reinforcement Learning. https://arxiv.org/abs/2512.10691
- Hamamci et al. 2024b. Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography. https://arxiv.org/abs/2403.17834
- Hoffmann et al. 2022. Training Compute-Optimal Large Language Models. https://arxiv.org/abs/2203.15556
- Huang et al. 2025. m1: Unleash the Potential of Test-Time Scaling for Medical Reasoning with Large Language Models. https://arxiv.org/abs/2504.00869
- Jiang et al. 2023b. Mistral 7B. https://arxiv.org/abs/2310.06825
- Jiang et al. 2025. Hulu-Med: A Transparent Generalist Model towards Holistic Medical Vision-Language Understanding. https://arxiv.org/abs/2510.08668
- Kaplan et al. 2020. Scaling Laws for Neural Language Models. https://arxiv.org/abs/2001.08361
- Kudo and Richardson 2018. SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing. https://arxiv.org/abs/1808.06226
- Liang et al. 2026a. Beyond the Embedding Bottleneck: Adaptive Retrieval-Augmented 3D CT Report Generation. https://arxiv.org/abs/2603.15822
- Liu et al. 2023c. Lost in the Middle: How Language Models Use Long Contexts. https://arxiv.org/abs/2307.03172
- Microsoft et al. 2025. Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs. https://arxiv.org/abs/2503.01743
- Muennighoff et al. 2025. s1: Simple test-time scaling. https://arxiv.org/abs/2501.19393
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- Qwen/Qwen3.5-4B. Qwen/Qwen3.5-4B. https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/README.md
- Rust et al. 2020. How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models. https://arxiv.org/abs/2012.15613
- Sellergren et al. 2026. MedGemma 1.5 Technical Report. https://arxiv.org/abs/2604.05081
- Sennrich et al. 2015. Neural Machine Translation of Rare Words with Subword Units. https://arxiv.org/abs/1508.07909
- Suprijadi et al. 2026. Resolution Meets Reduction: Efficient Visual Context for 3D Radiology Report Generation. https://arxiv.org/abs/2608.08713
- Team et al. 2025. Gemma 3 Technical Report. https://arxiv.org/abs/2503.19786
- Turpin et al. 2023. Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting. https://arxiv.org/abs/2305.04388
- Wald et al. 2025b. Comprehensive language-image pre-training for 3D medical image understanding. https://arxiv.org/abs/2510.15042
- Wang et al. 2019. Neural Machine Translation with Byte-Level Subwords. https://arxiv.org/abs/1909.03341
- Warr et al. 2025. Specialised or Generic? Tokenization Choices for Radiology Language Models. https://arxiv.org/abs/2508.09952
- Wei et al. 2022. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. https://arxiv.org/abs/2201.11903
- Yang et al. 2024. Gated Delta Networks: Improving Mamba2 with Delta Rule. https://arxiv.org/abs/2412.06464
- Yang et al. 2025. Qwen3 Technical Report. https://arxiv.org/abs/2505.09388
