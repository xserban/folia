# Tokenisation and data loading

Source: https://xserban.github.io/folia/frontier-systems/posts/f2-4-documents-to-batches/ · Version 0.17 (2026-12-25) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Olmo Team 2025 (Olmo 3), Section 2.4 Costs], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*This lecture follows the documents of Lectures 2.1 to 2.3 through the tokeniser, the preparation of sequences, and the data loader, and shows which of these decisions fix the cost, the comparability, and the speed of a training run at scale. Reading time about 45 minutes at the default depth, without the folded boxes. Choose a depth at the top of the page: Intuition (a short summary before each section, and no equations), Mechanism (the default, with worked numbers), or Research (adds the re-analysis of a measure for tokenisers). Closed boxes hold tables and details, and the text can be understood without them. Terms with a dotted underline have a short definition on hover. A small number after a statement leads to a note that names the source and the place in it. This lecture builds on the count of training operations in 1.1 and on the measurement of runs in 1.4.*

## Introduction

**In short.** Lectures 2.1 to 2.3 end with a set of documents and the share of training that each source receives. A training job, however, reads batches of token identifiers, one batch for each step. This lecture follows the documents through the tokeniser, the preparation of sequences, and the data loader, and shows which of these decisions fix the cost of training for the whole life of a model, which decide whether two runs can be compared, and which can slow a run of thousands of GPUs.

Lectures 2.1 to 2.3 describe how a corpus is collected, filtered, deduplicated, and mixed. Their product is a set of documents with weights. A training job cannot read documents directly. In each optimisation step it reads a *batch*, a fixed number of sequences of a fixed number of integers, which it divides among its accelerators. The path from the documents to these batches consists of three parts, which follow one another for each document but run at the same time for the corpus as a whole: a tokeniser converts text into integers, a preparation step arranges the integers into sequences in a chosen order, and a data loader delivers the sequences to the accelerators while they compute.

These parts are often regarded as routine preparation, yet they determine three properties of a run. The tokeniser fixes how many tokens, and therefore how many operations, every document costs, and it cannot be changed once the model is trained. The preparation and the loader determine whether a run can be repeated with the same data in the same order, which is the precondition for comparing two runs that differ in one setting. Finally, the loader determines whether the accelerators wait for data. For text this rarely happens, whereas for images and video it was the dominant source of idle time in one large production cluster (§8).

Scale changes each of these questions. A difference of a few percent in the number of tokens per document is a few percent of a training budget of millions of GPU-hours. A loader that is repeatable on 512 GPUs may deliver different batches on 1,024. A sample that is slow to decode once in a thousand steps on one server delays most steps of a job on two thousand servers.

**Running example.** The pretraining of Olmo 3 32B, the model of Lecture 0.1 and of Lecture 2.1, serves as the example. Its report gives the tokeniser, the length of the sequences, the size of the batch, and the speed of the run, and its training scripts are published (Olmo Team 2025 (Olmo 3)). The run is useful here for one further reason: it began on 512 GPUs and continued on 1,024 [Olmo Team 2025 (Olmo 3), Section 2.4 Costs], which is the case that §7 examines.

**Outline.** The background section defines tokens, sequences, and batches, and calculates one step of the running example. §1 explains how a tokeniser is learned, §2 what a vocabulary costs, and §3 how two tokenisers can be compared fairly. §4 describes models that learn their own grouping of bytes. §5 covers the storage and the order of the prepared data, and §6 the packing of documents into sequences. §7 asks how a loader can deliver the same batches after a restart on a different number of accelerators, and §8 what limits the speed of loading at scale.

marks what to remember. opens one of our own calculations. A blue line in the margin marks the running example.

Decide on the tokeniser, the order of the data, and the loader before the main run, because the first cannot be changed afterwards and the other two decide whether its results can be compared and reproduced.

## Background: tokens, sequences, and batches

**In short.** Text is stored as bytes. A tokeniser cuts the bytes into tokens taken from a fixed list, the vocabulary, and replaces each token by its number in that list. Training reads sequences of a fixed number of tokens, gathered into a batch for each step. In Olmo 3 32B one step reads about 8.4 million tokens and takes about four seconds, so the data loader must deliver one batch within that time.

The later sections speak of bytes, tokens, sequences, and batches in a precise sense, and compare the loader with the duration of a training step. This section defines the terms and calculates that duration for the running example. Readers who have trained a language model can continue with §1.

### Tokens, sequences, and batches

Text on disk is a sequence of bytes in UTF-8, the standard encoding, which uses one byte for each unaccented Latin letter and two to four bytes for other characters. A token is one entry of a fixed *vocabulary* of $V$ entries, each entry being a string of bytes. A *tokeniser* converts a text into a sequence of token identifiers, the positions of the tokens in the vocabulary. The model sees only these identifiers. At its input, an embedding matrix assigns a vector to each identifier, and at its output a second matrix assigns a probability to every entry of the vocabulary. The average number of bytes in a token, on a given corpus, is written $c$ and called *bytes per token*.

Training reads *sequences* of a fixed length $s$, gathered into a global batch: all sequences whose gradients are combined in one optimisation step. The batch is divided among the data-parallel ranks, the processes that each hold a copy or a share of the model (see Lecture 1.1). A rank may process its share in several *micro-batches* and add up their gradients before the step (gradient accumulation). All ranks wait for one another at the end of each step, so a rank that waits for data delays every other.

The *data loader* is the program, normally running on the processors of the servers that hold the accelerators, that reads the prepared data, forms the batches, and hands each rank its share ahead of time (prefetching), so that loading overlaps with computation.

Olmo 3 32B was pretrained with sequences of 8,192 tokens and batches of 1,024 sequences [Olmo Team 2025 (Olmo 3), Table 35] on 5.5 trillion tokens. One step therefore reads about 8.4 million tokens. At the published speed of 1,960 tokens per second on each GPU [Olmo Team 2025 (Olmo 3), Section 3.2 Modeling and Architecture, ‘Training’], a step takes about four seconds on 1,024 GPUs. The report gives this speed for the end of the phase [Olmo Team 2025 (Olmo 3), Table 34], thus for 1,024 GPUs. At the same speed per GPU, a step on 512 GPUs would have taken about eight seconds. The run consists of about 656,000 steps.One step of Olmo 3 32B \| 1,024 sequences × 8,192 tokens = 8,388,608 tokens \| On 1,024 GPUs: 8,388,608 ÷ (1,024 × 1,960 tokens a second) = 4.2 s \| On 512 GPUs, if each is as fast (assumed): 8.4 s \| Steps of the run: 5.5 trillion ÷ 8,388,608 = about 656,000

Before examining a loader, calculate the tokens of one batch and the duration of one step. The loader must deliver the one within the other, on every rank and at every step.

## 1. Tokenisers

**In short.** Most large models use byte-pair encoding. It starts from single bytes and repeatedly joins the two neighbouring tokens that occur together most often in a sample of text, until the vocabulary has the desired size. Frequent words become single tokens and rare words several pieces. Because the text is first split at spaces, a token cannot be longer than a word, which limits what a larger vocabulary can save. The tokeniser is fixed with the model: every later stage must use exactly the same one.

A tokeniser is trained once, on a sample of text, before the model is trained. Its vocabulary then determines how every document of every later stage is cut into tokens. This section explains how the most common method learns a vocabulary, why that method reaches a limit, and why the tokeniser cannot be exchanged once a model exists.

### Byte-pair encoding

Byte-pair encoding [Liu et al. 2025b, Section 2.1 Background on BPE], abbreviated BPE, learns a vocabulary by counting. Training text is first split into bytes, and the starting vocabulary is the set of all bytes [Liu et al. 2025b, Section 2.1 Background on BPE]. The method then counts how often each pair of neighbouring tokens occurs, adds the most frequent pair to the vocabulary as a new token, and replaces it everywhere in the text. The counts are updated and the next pair is chosen, until the vocabulary reaches its target size $V$ (Liu et al. 2025b). Each such step is called a *merge*. Encoding a new text applies the learned merges in the order in which they were learned. The procedure has no trainable parameters, so for a given sample and a fixed rule for breaking ties it always yields the same vocabulary.

Before counting, the text is split into *pretokens*, normally at spaces, and merges cannot bridge these chunks [Liu et al. 2025b, Section 2.1 Background on BPE]. In languages that separate words by spaces, a token can therefore be a word with its leading space, such as ” loader”, or a part of a word, but never two words. Figure 1 applies the method to a short constructed corpus of 244 bytes. The first merges join a space with “t”, then “h” with “e”, and then the two results into ” the”, the most frequent word. After 50 merges the corpus takes 65 tokens, or 3.75 bytes per token.

**Figure 1.** Byte-pair encoding on a corpus of 244 bytes: bytes per token against the number of merges. Plain BPE (grey) stops at 5.30 bytes per token, the average length of a word with its space (dashed line), because no token can be longer than a word. If merges across spaces are allowed after merge 40 (teal), the curve passes this limit. At 50 merges the first sentence takes 11 tokens with plain BPE and 8 with merges across spaces, in which “loader reads the” and “and the”, each with its leading space, have become single tokens. *Try:* move the merges to 69 and beyond. *Simplified:* the corpus is very small and constructed for this figure, so the second stage soon learns whole phrases. On real corpora the gain is measured on held-out text (§2).

The vocabulary reflects the sample on which it was learned. A tokeniser trained mostly on English joins English words early and leaves other languages, code, and numbers in many small pieces. Some decisions are made by rules rather than by counts. Many tokenisers split numbers into single digits, because a model that sees “342792” as one token “must memorize what happens when you add, subtract, or multiply that specific token with every other number token” [Hugging Face, Smol Training Playbook, \[Architecture Choices\](https://huggingfacetb-smol-training-playbook.hf.space/#architectur…], whereas Llama 3’s tokeniser has unique tokens for the numbers from 1 to 999 [Hugging Face, Smol Training Playbook, \[Architecture Choices\](https://huggingfacetb-smol-training-playbook.hf.space/#architectur…].

Learn a vocabulary, or choose one, on a sample that resembles the training mixture in its languages, code, and numbers, because the merges favour whatever the sample contained.

### Tokens longer than a word

The split at spaces sets an upper bound. Once every frequent word is a single token, further merges add only rare words, and the number of bytes per token barely grows. On the English evaluation corpus of Liu et al., BPE quickly plateaus around a vocabulary size of ~50K, achieving 4.45 bytes-per-token at a vocabulary size of 200k [Liu et al. 2025b, Section 2.3 Encoding efficiency], and with every word in the vocabulary it could not exceed 4.68.

SuperBPE removes the limit in a second stage: after a first stage of ordinary BPE up to a chosen size, “tokenizer training resumes from the vocabulary learned thus far, but this time whitespace pretokenization is skipped” [Liu et al. 2025b, Section 2.2 SuperBPE tokenization]. The new tokens often capture common multi-word expressions [Liu et al. 2025b, Section 4.2 Loss distribution analysis, ‘Low-loss tokens’], such as “by accident”. With a vocabulary of 200,000 entries, SuperBPE “encodes a fixed piece of text with up to 33% fewer tokens on average than BPE” [Liu et al. 2025b, Abstract]. Whether fewer tokens also yield a better model is a separate question, which §3 takes up.

Expect little from a larger vocabulary once frequent words are single tokens. A further saving requires tokens that cross word boundaries, and its value must then be measured on a trained model.

### One tokeniser for all stages

The tokeniser belongs to the model as much as its weights do. Each row of the embedding matrix corresponds to one token, so a model trained with one vocabulary cannot read the identifiers of another. Every stage that follows pretraining, from mid-training to fine-tuning, evaluation, and serving, must therefore cut text exactly as pretraining did, including the rules applied before the merges.

A mismatch in these rules does not raise an error. It changes the identifiers silently. OLMo 2, the predecessor of Olmo 3, shows how this happens. Shortly after its first release, its team found that our base model’s pre-tokenization logic differs from our instruct model’s tokenizer [OLMo et al. 2024, C.3 OLMo 2-Instruct Preview Models], the version fine-tuned to follow instructions: the custom rules for splitting text had been lost during the instruct model’s training [OLMo et al. 2024, C.3 OLMo 2-Instruct Preview Models]. The team retrained the fine-tuned models [OLMo et al. 2024, C.3 OLMo 2-Instruct Preview Models] and marked the released ones as previews.

Olmo 3 keeps the tokeniser of OLMo 2, which is derived from OpenAI’s cl100k [Olmo Team 2025 (Olmo 3), Section 3.2 Modeling and Architecture, ‘Tokenizer’], and has 100,278 entries [Ai2, Olmo 3 32B, configuration at step 1,000, ¶4]. Its training data are tokenised in advance, and every path in the published list of data files contains a placeholder for the name of the tokeniser, which indicates a separate copy for each tokeniser (allenai/Olmo-core: src/olmo_core/data/mixes/OLMo-mix-0925-of). A change of tokeniser therefore means a new tokenisation of the whole corpus as well as a new model.

Tokenisers of five recent models

The reports of large models that were read for this lecture describe their tokenisers in a sentence or two, and most of them take over an existing vocabulary rather than design one.

| Model                   | Vocabulary                                                                                 | Origin, as reported                                                      |
|:------------------------|:-------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------|
| Llama 3                 | 128,000 [Grattafiori et al. 2024, Section 3.2 Model Architecture]                          | 100,000 tokens of OpenAI’s tiktoken and 28,000 added for other languages |
| DeepSeek-V3, kept in V4 | 128,000 [DeepSeek-AI et al. 2024b, Section 4.1 Data Construction]                          | byte-level BPE, own                                                      |
| MiniMax-M2              | 200,064 [Chen et al. 2026i, Section 2.1 Overall Architecture]                              | not named                                                                |
| MAI-Base-1              | 200,019 [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.1 Model Architecture] | OpenAI’s o200k_base, adopted for easier use with existing tools          |
| Olmo 3                  | 100,278 [Ai2, Olmo 3 32B, configuration at step 1,000, ¶4]                                 | derived from OpenAI’s cl100k                                             |

Some reports explain their choice. Llama 3’s added tokens “improved both compression ratios and downstream performance, with no impact on English tokenization” [Grattafiori et al. 2024, Section 3.2 Model Architecture]. Microsoft states that tokenisers trained in-house had performed somewhat better, but chose the published one (MAI-Thinking-1: Building a Hill-Climbing Machine). DeepSeek’s tokeniser joins punctuation with line breaks, which may introduce the token boundary bias [DeepSeek-AI et al. 2024b, Section 4.1 Data Construction] for prompts without a final line break, so its team “randomly split a certain proportion of such combined tokens during training” [DeepSeek-AI et al. 2024b, Section 4.1 Data Construction].

Two reasons for adopting a vocabulary are plausible: its quality is hard to judge (§3), and tools for it already exist.

Store the tokeniser, with its rules for splitting text, together with the weights, and compare the token identifiers of a few test texts at every hand-over between stages.

## 2. What a vocabulary costs

**In short.** A tokeniser that puts more bytes into each token makes every document cheaper to train on, because the operations of training are counted per token. It does so with a larger vocabulary, which enlarges the input and output matrices of the model. In a model of 32 billion parameters the output matrix adds less than 2% to the operations of each token, in a model of one billion about a fifth. The same tokeniser also needs very different numbers of tokens for the same content in different languages.

Lecture 1.1 counts about $6N$ operations for each training token of a model with $N$ parameters. A document therefore costs in proportion to its number of tokens, and the tokeniser, which fixes that number, is a factor in the cost of every run. This section estimates the saving of a more efficient tokeniser, the cost of the larger vocabulary that it requires, and the unequal cost that it imposes on different languages.

### Bytes per token

The number of tokens of a text of $n_{\mathrm{byte}}$ bytes is $n_{\mathrm{byte}}/c$, so the training operations for it are about $6N\,n_{\mathrm{byte}}/c$. Raising $c$ lowers the cost of the same text in the same proportion. Liu et al. trained models with three SuperBPE tokenisers, which differ in the size at which the second stage begins. That of the strongest model reaches 6.09 bytes per token, against 4.46 for ordinary BPE with the same vocabulary of 200,000 [Liu et al. 2025b, Table 2] on their corpus. A document of 10,000 bytes then takes about 2,200 tokens with BPE and about 1,600 with SuperBPE, 27% fewer (the 33% of §1 belong to the variant that compresses best), and a GPU of the running example would spend 0.8 seconds on it instead of 1.1.One document with two tokenisers \| 10,000 ÷ 4.46 = 2,242 tokens \| 10,000 ÷ 6.09 = 1,642 tokens \| 1,642 ÷ 2,242 = 0.73, or 27% fewer \| At 1,960 tokens a second on one GPU: 1.1 s against 0.8 s

The saving has a condition. It holds only if the model learns as much from each byte as before. A token that covers more bytes is also harder to predict, and whether the model trained on fewer, longer tokens is better or worse at equal cost can only be measured by training it (§3).

Estimate the saving of a tokeniser as the ratio of bytes per token on your own data, and treat it as a saving only after a trained model confirms that quality did not fall.

### The size of the vocabulary

The vocabulary appears in the model twice: in the embedding matrix at the input, with $V$ rows of width $h$, and in the output layer, which computes a score for each of the $V$ entries. Unless the two share their values, they hold $2Vh$ parameters. The input matrix is only looked up, whereas the output layer is a matrix product and costs about $6hV$ operations for each training token. The $6N$ of Lecture 1.1 does not contain these terms, so a larger vocabulary adds cost that the usual estimate omits.

Olmo 3 32B has a width of 5,120 [Olmo Team 2025 (Olmo 3), Table 33] and a vocabulary of about 100,000 [Ai2, Olmo 3 32B, configuration at step 1,000, ¶3], and its configuration describes the output layer as a separate part, which we read as two separate matrices. One matrix of $V \times h$ then holds about 510 million parameters, and two such matrices about 3% of the model. The output layer adds about 1.6% to the operations of each token.Share of the vocabulary in Olmo 3 32B \| One matrix: 100,000 × 5,120 = 512 million parameters \| Two matrices: 1.02 billion, or 3.2% of 32 billion \| Output layer: 6 × 512 million = 3.1 billion operations for each token \| Rest of the model: 6 × 32 billion = 192 billion, so the output layer adds 1.6%

In a small model the share is much larger. The same vocabulary in a model of one billion parameters and a width of 2,048 adds about a fifth to the operations of each token.The same vocabulary in a small model \| Output layer: 100,000 × 2,048 = 205 million parameters \| 205 million ÷ 1 billion = 20% more operations for each token A larger vocabulary has a second cost that is not counted in operations. Its entries are rare, so many of them are seldom trained (box below).

Rare tokens and very large vocabularies

The frequencies of tokens follow roughly Zipf’s law, so each entry added to a large vocabulary is rarer than the last. Rare entries receive few updates: in one experiment, “when training on 100M tokens, 97.6% of tokens in a 32K vocabulary receive more than 100 updates, compared to only 7.3% in a 2M vocabulary” [Yu et al. 2025c, Section 3.2 Learning f-gram Embeddings with 𝓐 𝐟 ​ - ​ 𝐠𝐫𝐚𝐦 mathcalAmathrmftext-gram]. The same team trained small GPT-2 models with vocabularies from 32,000 to two million entries and “observe performance degradation as the vocabulary size exceeds 512K” [Yu et al. 2025c, Section 1 Introduction]. An entry that was almost never trained gives an unpredictable output when a user’s text contains it. The vocabularies of the models named in §1 lie between about 100,000 and 200,000 entries.

Count the vocabulary separately from the $6N$ of the model: about $2Vh$ parameters and $6hV$ operations for each token. The output layer adds less than 2% to the operations of a model of 32 billion parameters and about a fifth to those of a model of one billion.

### Differences between languages

A vocabulary learned mostly on English text cuts English into long tokens and other languages into short ones. Petrov et al. measured this on translations of the same text: “the same text translated into different languages can have drastically different tokenization lengths, with differences up to 15 times in some cases” [Petrov et al. 2023, Abstract]. They call the ratio of the token counts for the same content the *tokenisation premium*. The tokeniser of ChatGPT and GPT-4, cl100k, from which that of Olmo 3 is derived, needs about 1.6 times more tokens for Italian than English, 2.6 for Bulgarian, 3 for Arabic [Petrov et al. 2023, Section 1 Introduction]. Byte-level schemes do not remove the difference, because UTF-8 itself is unequal: “byte-level representation of the same text is over 4 times longer for Burmese or Tibetan than” for Chinese [Petrov et al. 2023, Section 1 Introduction].

The premium is paid three times: in the training operations for each document, in the amount of content that fits into a context of fixed length, and in the cost of each answer when the model is served. Teams that train for many languages therefore measure tokenisers language by language. The Apertus team, for example, compared four tokenisers on 55 languages and chose the one that was “fairer across languages and uses a smaller vocabulary” [Apertus team 2025, Section 2.2 Tokenizer].

Measure bytes per token, or tokens for the same content, separately for every language and domain of the mixture, because an average over the mixture hides the languages that pay several times as much.

## 3. Comparing tokenisers

**In short.** To choose a tokeniser, one trains models with each candidate and compares them. The average loss per token cannot be used, because a tokeniser with short tokens makes each token easier to predict. Loss per byte of text corrects for the number of tokens, but two models that have learned nothing still receive different values, and its ranking of trained models can differ from that of the tasks. A fair comparison therefore keeps the training operations equal and decides on tasks, with repeated runs.

A tokeniser is judged by the model trained with it, as a filter of Lecture 2.1 is judged by a model trained on its output. The difficulty lies in the measurement: the usual measure of a language model, its loss, depends on the tokeniser itself. This section shows why, how far the common correction helps, and which procedure remains.

### Loss per token and loss per byte

The training loss is the cross-entropy of each next token, the negative logarithm of the probability that the model gave to the token that actually followed. Averaged over tokens, it “is unfair because it divides the total loss by the number of tokens, and different tokenizers cut the same text into different numbers of tokens” [Schaeffer and Koyejo 2026, Section 1 Introduction]. A tokeniser with many short tokens produces many easy predictions. In the extreme case of untrained models, the average loss per token declares that the “best” “model is the one with the smallest vocabulary size, even though all models are equally” untrained [Schaeffer and Koyejo 2026, Section 2 Myth \#1: Bits-Per-Byte Is Agnostic to the Tokenizer and/or the Vocabulary Size].

The standard correction divides the total loss of a text by its number of bytes, which belongs to the text and not to the tokeniser. Expressed in bits, this is the bits per byte:

$$
\mathrm{BPB} \;=\; \frac{\mathcal{L}}{n_{\mathrm{byte}}\,\ln 2} \;=\; \frac{n_{\mathrm{tok}}}{n_{\mathrm{byte}}}\times\frac{\mathcal{L}}{n_{\mathrm{tok}}\,\ln 2},
$$

where $\mathcal{L}$ is the total cross-entropy of the text in nats (computed with the natural logarithm), $n_{\mathrm{tok}}$ its number of tokens, and $\ln 2$ converts nats into bits. The second form shows the two factors: tokens per byte, which is $1/c$, and bits per token. Lower values are better.

Never compare loss per token between models with different tokenisers. Compare loss per byte, or scores on tasks.

### What loss per byte does not show

Schaeffer and Koyejo point out that “BPB is tokens per byte times bits per token, and the two factors do not cancel” [Schaeffer and Koyejo 2026, Abstract]. A model that has learned nothing gives every entry of the vocabulary the same probability and so pays $\log_2 V$ bits for each token. Its loss per byte is

$$
\mathrm{BPB}_{\mathrm{untrained}} \;=\; \frac{\log_2 V}{c}.
$$

This value depends only on the tokeniser. With the two tokenisers of §2, which share a vocabulary of 200,000 entries, an untrained model scores about 3.95 bits per byte with BPE and about 2.89 with SuperBPE.Loss per byte of two models that have learned nothing \| Bits for each token: log₂ 200,000 = 17.61 \| Byte-pair encoding: 17.61 ÷ 4.46 = 3.95 bits per byte \| SuperBPE: 17.61 ÷ 6.09 = 2.89 bits per byte \| Difference: 1.06 SuperBPE thus starts with an advantage of about one bit per byte before any learning, simply because each of its tokens covers more bytes. Schaeffer and Koyejo measured the same effect on their own English corpus and found that the two released tokenisers differ by 0.88 BPB on the same English corpus, again for untrained models [Schaeffer and Koyejo 2026, Section 2 Myth \#1: Bits-Per-Byte Is Agnostic to the Tokenizer and/or the Vocabulary Size]. The two values differ presumably because the corpora differ, but both describe the same bias: a gap that is present before training and is due to the tokeniser alone (Schaeffer and Koyejo 2026).

A second difficulty concerns trained models. At the end of training, SuperBPE’s 8B model and its BPE baseline were almost equal in loss, at 0.7482 against 0.7465 [Liu et al. 2025b, Section 4.1 Language modeling] bits per byte, so the initial advantage of SuperBPE no longer showed. On tasks, however, SuperBPE scored four points higher. This is a different difficulty from the first: both models are trained, and the two measures rank their tokenisers differently. The authors traced the remaining difference in loss to three very common words that BPE predicts cheaply as separate tokens: “when excluding these three token types alone, the BPB ranking reverses” [Liu et al. 2025b, Section 4.2 Loss distribution analysis, ‘Low-loss tokens’].

When loss per byte is compared between tokenisers, report the value of an untrained model, $\log_2 V / c$, beside it, because it shows how far the tokenisers differ before any learning. Do not rank trained models by loss per byte alone.

### A fair comparison

The comparison of Liu et al. shows the procedure that remains. They trained an 8B model with each tokeniser on the same corpus and kept the training operations equal: “since more efficient models have a shorter context length in tokens, the training steps are adjusted accordingly to match the total train FLOPs” [Liu et al. 2025b, Section 3.1 Setup]. The model with SuperBPE achieved “an average +4.0% absolute improvement over the BPE baseline across 30 downstream tasks” [Liu et al. 2025b, Abstract] and wins on 25 of 30 individual tasks [Liu et al. 2025b, Section 3.2 Results on downstream tasks].

Equal operations do not mean equal data. The context of each sequence was held at about 18,300 bytes, so the model with shorter token sequences took more steps, 107,982 against 76,543 [Liu et al. 2025b, Table 2], and read about 41% more bytes in total.Data read by the two models \| Byte-pair encoding: 76,543 steps × 18,262 bytes for each sequence = 1.40 billion \| SuperBPE: 107,982 × 18,268 = 1.97 billion \| 1.97 ÷ 1.40 = 1.41, for each sequence of the batch Part of its gain may therefore come from having read more text. The authors provide a control: a SuperBPE model of 11 billion parameters, trained with the same operations, “approximately matches the 8B BPE baseline in total bytes of training data” [Liu et al. 2025b, Section 3.1 Setup] and reached the same average score as the 8B SuperBPE model, 43.8 against 39.8 for BPE [Liu et al. 2025b, Table 5]. The additional data are therefore not the only possible source of the gain. Furthermore, the tokeniser that compressed best was not the best for the model: “the optimal tokenizer for LM pretraining is not necessarily the most encoding-efficient” [Liu et al. 2025b, Section 2.3 Encoding efficiency]. The paper reports no repeated runs of a configuration.

A comparison that is fair in the sense of this section consists of four elements: equal training operations, the amount of data read by each model, scores on the tasks for which the model is intended, and repeated runs to estimate the variation between runs (see Lecture 1.4). Two further proposals, Length-MAX and SupraTok, illustrate how a comparison can lack one of them (box below).

Length-MAX and SupraTok: two savings in tokens and how they were compared

Two proposals for vocabularies report large savings in tokens, and their comparisons of trained models each leave a question open. Length-MAX encodes text with 14 to 18% fewer tokens than BPE at vocabularies of 10,000 to 50,000 entries [Dong and Su 2025, Abstract], and with 9.8% fewer at 100,000 [Dong and Su 2025, Section 4.1 Tokenization Efficiency, ‘Vocabulary scaling’]. Its authors trained small models five times each and also report scores on tasks, but they measure the saving in training by the steps needed to reach the same validation loss [Dong and Su 2025, Section 4.2 Training and Inference Cost, ‘Convergence speed’], without stating whether this loss is counted per token. SupraTok, which also merges across spaces, needs 15.0% fewer tokens [Tănase and Pelican 2025, Section 4.5 Generation Latency Evaluation] than BPE. Its comparison of trained models fixes the number of training tokens, so that the more compressive tokeniser “covers more raw text before reaching that budget” [Tănase and Pelican 2025, Section 4.1 Experimental Methodology]. In both cases a part of the reported gain may be due to the measure or to additional data.

Three demands that no metric meets together

Schaeffer and Koyejo ask three things of a measure for pairs of a tokeniser and a model. With the tokeniser fixed, only the true distribution of the data should score best. Two pairs that give every text the same probability should score the same, however their tokenisers cut the text. And models that have learned nothing should score the same under every tokeniser. They prove that “no metric can score only the true distribution best, give the same predictions the same score, and tie all untrained models, so choosing a metric is choosing a research question” [Schaeffer and Koyejo 2026, Abstract]. Bits per byte satisfies the first two and gives up the third, which is the untrained gap of the previous subsection. It answers the question which pair of tokeniser and model encodes a text in fewer bits, and not the question which model has learned more.

Choose a tokeniser by training candidates at equal training operations, report how much data each model read, and decide on task scores from repeated runs. A single run, or a difference in loss alone, does not settle the choice.

#### Unigram-normalised loss (research level)

A second measure, used to fit scaling laws for the size of the vocabulary, subtracts what the tokeniser alone predicts: $\mathcal{L}_{u}$ is the model’s loss per token minus that of the tokenizer’s unigram distribution [Schaeffer and Koyejo 2026, Section 4 Myth \#3: Different “Tokenizer-Agnostic” Metrics Yield Consistent Results], where the unigram model predicts every token by its frequency and ignores the context. It inherits the dependence on the tokeniser, because $\mathcal{L}_{u}$ is the difference between the model’s BPB and that of its tokenizer’s unigram model, converted back to a per-token quantity [Schaeffer and Koyejo 2026, Section 4 Myth \#3: Different “Tokenizer-Agnostic” Metrics Yield Consistent Results, ‘Unig…].

Tao et al. justified this measure by its correlation with loss per character across their runs. Schaeffer and Koyejo re-analysed the runs and found that “its reported correlation of 0.989 with BPB comes from a confounder and falls to 0.057 once fixed” [Schaeffer and Koyejo 2026, Abstract]: the size of the model lowers both measures together, and within each size the correlation ranges from −0.61 to +0.48 [Schaeffer and Koyejo 2026, Section 4 Myth \#3: Different “Tokenizer-Agnostic” Metrics Yield Consistent Results, ‘The…]. They also report a unit error in the released code that fitted the optimal vocabulary, and after its correction its optimum at this budget moves to about 20K [Schaeffer and Koyejo 2026, Appendix E Table 2 of Tao et al. (2024) Does Not Support Their Law], with fits that place it anywhere from 10K to 64K [Schaeffer and Koyejo 2026, Appendix E Table 2 of Tao et al. (2024) Does Not Support Their Law] nearly as well, although the released procedure itself always selected one below 32K [Schaeffer and Koyejo 2026, Appendix E Table 2 of Tao et al. (2024) Does Not Support Their Law]. The paper of Tao et al. itself was not among the texts read, so these statements are those of the re-analysis.

Do not derive the size of a vocabulary from the unigram-normalised loss alone, because its optimum depends on the fit and the measure itself still depends on the tokeniser.

## 4. Models without a fixed vocabulary

**In short.** Instead of a fixed vocabulary, a model can read raw bytes and group them itself into pieces of varying length. The large part of the model then runs once for each piece. Two such designs match ordinary models, one at up to 8 billion parameters and the other at somewhat more than one billion, with pieces of about four and a half bytes, close to a good tokeniser. They move work from the tokeniser into the model, and in one design into the data loader.

Several difficulties of the previous sections stem from the fixed vocabulary: its rare entries, the short pieces into which it cuts whatever its sample neglected, and the bias it introduces into comparisons. A model that reads bytes avoids the vocabulary, but a text has four to five times as many bytes as tokens, so a model that ran its full width on every byte would cost four to five times as much. The designs that have been tested at scale therefore group bytes into variable pieces and run the large part of the model once for each piece.

The Byte Latent Transformer (BLT) “encodes bytes into dynamically sized patches, which serve as the primary units of computation” [Pagnoni et al. 2024, Abstract]. A small byte-level language model estimates how predictable the next byte is, and a new patch begins where it becomes unpredictable. Since the large model dominates the cost, “the average size of a patch, or simply patch size, is the main factor for determining the cost of processing data” [Pagnoni et al. 2024, Section 2 Patching: From Individual Bytes to Groups of Bytes], so the patch size plays the role that bytes per token play for a tokeniser. In a scaling study with equal training operations up to 8B parameters, BLT models “can match the performance of tokenization-based models like Llama 3 at scales up to 8B and 4T bytes” [Pagnoni et al. 2024, Section 10 Conclusion]. H-Net learns the boundaries together with the rest of the network, and “a byte-level H-Net matches the perplexity and downstream performance of a strong BPE-tokenized Transformer at sizes exceeding 1B parameters” [Hwang et al. 2025b, Section 1 Introduction, ‘Signal Propagation’] (perplexity is the exponential of the loss per token), with pieces of 4.5-5 bytes/chunk [Hwang et al. 2025b, Section 1 Introduction, ‘Signal Propagation’].

For the data path, the two designs differ. H-Net places the grouping inside the model, so its loader delivers bytes and nothing else changes. BLT places the small model that finds the boundaries in the input path: “patch boundaries are identified during a lightweight preprocessing step executed during dataloading” [Pagnoni et al. 2024, Section 2.3 Entropy Patching: Using Next-Byte Entropies from a Small Byte LM]. In the paper’s experiments this model is a transformer with 100M parameters [Pagnoni et al. 2024, Section 4.2 Entropy Model], which the loader must run on every byte. The frontier models whose reports were read for this lecture all use a fixed vocabulary (§1). The authors of BLT also note that “our implementations may yet not be at parity with tokenizer-based models in terms of wall-clock time” [Pagnoni et al. 2024, Section 9 Limitations and Future Work].

Treat models that group bytes themselves as promising: one design has been tested up to 8 billion parameters, and no test beyond that size was found in the texts read. If one is adopted, budget the model that finds boundaries as part of the loader’s work, or place it inside the model.

## 5. Preparing and storing sequences

**In short.** Documents can be tokenised, packed, and put into their final order before training, so that the training job only reads. They can also be stored once and transformed while the job runs. Preparation in advance is simple and repeatable, and for text the prepared copy is about as large as the uncompressed original. Every change of tokeniser, mixture, or sequence length then requires a new copy, and for video the prepared copy is tens of times larger. The order of the data must be shuffled thoroughly, which is done most cheaply by permuting an index rather than the data.

Between the documents of Lecture 2.3 and the batches of a training step lie several transformations: tokenisation, packing into sequences (§6), mixing of sources, and shuffling. Some of them are not one-to-one: tokenization with splitting is 1-to-n [Böther et al. 2026, 2. Stateful n n -to- m m data loading pipelines], packing joins several documents into one sequence, and a filter removes samples entirely. Several also carry *state* from one sample to the next, since “packing maintains partially filled bins across inputs. Shuffle operators hold a buffer of pending samples” [Böther et al. 2026, 2. Stateful n n -to- m m data loading pipelines]. Where these transformations run, and when, determines how the data are stored and how their order is fixed.

### In advance or during training

The simplest arrangement runs all transformations once, before training, and stores the result. The team of Beam, a model of 2026 from the company Reflection, prepared its pretraining data in this way, as “an immutable artifact of fixed-length 16K training sequences, in exact training order” [Team et al. 2026c, Section 2.2 Data, ‘Offline Materialization’], so that “the training loop performs no sampling, mixing, shuffling, or packing of its own” [Team et al. 2026c, Section 2.2 Data, ‘Offline Materialization’]. The team names the benefits: “every run and restart consumes data in identical order” [Team et al. 2026c, Section 2.2 Data, ‘Offline Materialization’], and a separate job could verify the mixture and the quality of the shuffle before any accelerator time is committed [Team et al. 2026c, Section 2.2 Data, ‘Offline Materialization’].

The alternative stores the documents once and transforms them during training, on the processors of the training servers. Its advocates point to the cost of preparation when the data change often: “re-materializing petabyte-scale corpora in offline systems on every change is prohibitively expensive in both storage and compute” [Böther et al. 2026, 1. Introduction], and a research run reads through that copy exactly once [DatologyAI 2026, PyTorch blog post on Zephon, Why Zephon?]. For images and video the prepared copy is also much larger, because decoded pictures take far more space than compressed ones: in ByteDance’s production study, video footprints increase by more than 40× [Chen et al. 2026 (OSDI), Section 5.3 Storage-Side Transformation Offload].

|                                                    | Prepared in advance                 | Transformed during training              |
|:---------------------------------------------------|:------------------------------------|:-----------------------------------------|
| Work in the training job                           | reading only                        | reading, decoding, tokenising, packing   |
| Repeating a run                                    | the same file is read again         | the loader must reproduce its state (§7) |
| A change of tokeniser, mixture, or sequence length | a new copy of the unread data       | a new setting                            |
| Size, text                                         | about that of the uncompressed text | the original                             |
| Size, decoded video                                | more than 40 times the original     | the original                             |

For text the prepared copy is small. A token identifier of a vocabulary of 100,000 entries needs more than 16 bits, since $2^{16} = 65{,}536$, so it is stored in 4 bytes. The 5.5 trillion pretraining tokens of Olmo 3 32B then take about 22 TB, and Beam’s 23.8 trillion, if stored in the same way, about 95 TB.Size of prepared data \| Olmo 3 32B: 5.5 trillion tokens × 4 bytes = 22 TB \| Beam: 23.8 trillion × 4 bytes = 95 TB Olmo 3 follows the first arrangement: its pretraining script reads token arrays prepared for its tokeniser [OLMo-core, Olmo 3 32B pretraining script, ¶7] and cuts them into sequences of fixed length (our reading of the script).

Prepare text in advance when the tokeniser, mixture, and sequence length are fixed, because the copy is small and every restart reads the same data. Transform during training when these settings change between many experiments, or when decoded media would multiply the storage.

### The order of the data

Training assumes that consecutive batches are drawn from the whole mixture, not from one source or one long document at a time. The data must therefore be shuffled, and at the scale of trillions of tokens the shuffle itself is a design decision. A store can separate the order from the bytes: the samples are written once, an index records where each sample lies, and the order is a permutation of the index. ByteDance’s system allows “shuffling to be performed entirely by permuting index entries offline, achieving a new global order without touching or rewriting the underlying physical data” [Chen et al. 2026 (OSDI), Section 5.1 Deterministic Dataloader].

A shuffle can be too weak, and two published runs show how this appears. The 32B run of Marin, an open project that trains language models, computed the position of each sample by a fixed stride through the data, because this is cheap and stateless [Marin 32B Retrospective¶, Phase 4: Midtraining Runs, ‘Shuffling anomaly’]. Near 190k steps, training loss phase-shifted while validation remained stable [Marin 32B Retrospective¶, Phase 4: Midtraining Runs, ‘Shuffling anomaly’], and the team suspected “a somewhat unlucky shuffle where batches came from correlated data” [Marin 32B Retrospective¶, Phase 4: Midtraining Runs, ‘Shuffling anomaly’]. When the team repeated the stretch with a stronger pseudo-random permutation, and also with cleaned mathematical data, the shift disappeared (Marin 32B Retrospective¶). The Hugging Face team saw a noisier loss after it changed the loader of SmolLM3, because the new loader “was reading sequences sequentially from each document” [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘\[Mystery \#3—The Noisy Loss\](https://huggingfacetb-smol-trai…’], so that one long file could fill a whole batch. The team shuffled the prepared sequences in advance, for each epoch with different seeds [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘\[Mystery \#3—The Noisy Loss\](https://huggingfacetb-smol-trai…’]. Both are single observations without a controlled comparison. In Marin’s case the validation loss showed no sign of the fault during the run, but it looked better after the change [Marin 32B Retrospective¶, Phase 4: Midtraining Runs, ‘Shuffling: Linear vs. Feistel’].

A store that separates order and data

ByteDance’s production system for multimodal training keeps three structures apart. Samples are written once into bins of 20 GB. Map files translate the identifier of a sample into an offset and a length within a bin, and “our production datasets contain roughly ten thousand map files totaling about 0.7 TB” [Chen et al. 2026 (OSDI), Section 5.1 Deterministic Dataloader]. Files for each epoch list the order in which identifiers are read. Because the order is fixed in advance in a global plan, the system “guarantees strict deterministic ordering across thousands of workers and achieves global random shuffling” [Chen et al. 2026 (OSDI), Section 5.1 Deterministic Dataloader]. A fixed order has a second use, which §8 describes: the storage system can prepare the data of the next step before they are requested.

The order of data that are read more than once

A controlled experiment by Chai and Xiong examines how repetitions of the same data should be spaced. In models of 59 million to 511 million parameters, reading each shard several times in a row “raises held-out loss by up to 0.46 bpb, whereas shuffling changes it by less than 0.01 bpb” [Chai and Xiong 2026, Order, allocation and source at fixed counts, ‘Order’]. Repetitions should therefore be spaced, whereas the order of whole shards within an epoch hardly mattered. The experiment did not test batches of related sequences, the fault described above.

Data in another region

Prepared data must also be close to the accelerators. When GPUs stand in several regions, a job at Meta used to begin with a copy of its data set to the chosen region, and the researcher waited, for hours if the set was large [Meta 2026, AI storage blueprint, Maximizing Research Velocity]. Meta still regards such a copy as right for runs of weeks or months. For shorter jobs it fetches the data when needed, through a hierarchy of caches in which memory and flash of the GPU host are the first and second level [Meta 2026, AI storage blueprint, Maximizing Research Velocity], and the loader announces the data of the next few minutes [Meta 2026, AI storage blueprint, Maximizing Research Velocity] so that they can be brought closer in advance. Such announcements require that the loader know its order in advance, which is a further reason to fix the order separately from the bytes. The storage system itself is described in Lecture 5.5.

Shuffle at the level of the sequences that enter a batch, with a pseudo-random permutation of an index, and draw a new permutation for each epoch. Suspect the order of the data when the training loss changes while the validation loss does not.

## 6. Packing documents into sequences

**In short.** Training sequences have a fixed length, documents do not. One document per sequence wastes most of the computation on padding. Joining all documents and cutting the stream every few thousand tokens wastes nothing but cuts many documents in two. Best-fit packing assigns whole documents to the sequences in which they leave the least room, and cuts few documents at a small cost in padding. In one measured case a coding model returned slightly fewer empty answers when packing no longer cut its documents, and far fewer when documents longer than a sequence were also split in advance or removed. A further choice is whether a token may attend to an unrelated document in the same sequence.

A sequence of Olmo 3 holds 8,192 tokens, whereas most web documents are much shorter and a few are much longer. Every training run must therefore decide how documents of varying length fill sequences of one length. The decision affects three quantities: the computation spent on padding, the share of documents that the model sees only in parts, and what each token can attend to.

### Three ways to fill a sequence

Three methods are in use. With *one document per sequence*, each document starts a new sequence and the remainder is filled with padding, which costs computation and contributes no gradient. With *concatenate and split*, all documents are joined into one stream, separated by an end-of-document token, and the stream is cut every $s$ tokens. There is no padding, but a document that straddles a cut is split, and its second part is trained on without its first. With *best-fit packing*, documents are placed, largest first, into the open sequence with the least remaining room that still holds them. Only documents longer than $s$ are cut, and the remaining room is padded.

**Worked example.** Three documents of 5,000, 4,000, and 3,000 tokens are packed into sequences of 8,192. Concatenate and split puts the first document and 3,192 tokens of the second into sequence 1, and the remaining 808 tokens of the second with the third into sequence 2: one document of three is cut. Best-fit packing places 5,000 first, opens a new sequence for 4,000, which does not fit beside it, and then places 3,000 beside 5,000, leaving 192 tokens of padding. No document is cut. Figure 2 compares the three methods on 2,000 synthetic documents.

**Figure 2.** Packing 2,000 synthetic documents into sequences of 8,192 tokens. The rows show the first 16 sequences of the chosen method (grey: tokens of a document, ochre outline: a piece of a document that was cut, light magenta: padding). The bars compare padding and documents cut for all three methods. Best-fit packing fills 425 sequences with 3.9% padding and cuts 2.4% of the documents, exactly those longer than a sequence. Concatenate and split fills 409 sequences with 0.2% padding but cuts 18.4% of the documents, and one document per sequence needs 2,069 sequences, 80.3% of them padding. *Try:* enlarge the buffer of best-fit packing. Padding falls towards that of concatenate and split, while the share of cut documents stays at its minimum. *Simplified:* the lengths are drawn from a smooth distribution. Real corpora have more very long documents.

Olmo 3 uses two of the methods. “During pretraining and midtraining, we follow the standard approach of concatenating documents and splitting them into fixed-length training sequences” [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Document packing’]. For the extension of its context it changes to best-fit packing, “which reduces the number of split documents while adding a negligible amount of padding” [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Document packing’], and reports that it “yields substantially improved performance on long-context benchmarks” [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Document packing’] compared with concatenate and split, without giving numbers in that passage.

Report padding and the share of cut documents together, because each method reduces one at the expense of the other. Concatenate and split minimises padding, and best-fit packing cuts only documents longer than a sequence.

### When cut documents matter

A cut document is trained on as two shorter examples, and the second lacks the context of the first. For short documents this matters little, whereas for long ones it changes what the model learns. Alibaba’s team measured the effect in the mid-training of Qwen3-Coder-Next, a model of 80 billion parameters with 3 billion active, on 73 billion tokens, scoring the model by the patches, or changes to the code, that it wrote for real faults in software (Cao et al. 2026 (Qwen3-Coder-Next)). With concatenate and split, 30.2% of documents were cut and 38.94% of patches left empty [Cao et al. 2026 (Qwen3-Coder-Next), Table 13]. Best-fit packing cut none and left 36.26% empty [Cao et al. 2026 (Qwen3-Coder-Next), Table 13]. Splitting the documents longer than a sequence before packing lowered the share to 25.01% [Cao et al. 2026 (Qwen3-Coder-Next), Table 13], and removing them to 24.34% [Cao et al. 2026 (Qwen3-Coder-Next), Table 13]. The authors give a reason that applies to agents: “all tool definitions and their calling formats are typically defined only at the beginning of trajectories” [Cao et al. 2026 (Qwen3-Coder-Next), A.3 Detailed Implementation on Best-Fit-Packing], so a cut trajectory loses them. Most of the gain thus came from the treatment of very long documents rather than from packing as such (our reading), and each row is a single run.

Beam and DeepSeek-V4.1 also use best-fit packing, the former for mid-training and the latter for its whole pretraining corpus, without a comparison in numbers (Team et al. 2026c) (DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress).

Long documents and periodic dips in the loss

Concatenate and split has two further hazards with long documents. A document much longer than $s$ fills several neighbouring sequences, and “one document can dominate several adjacent batches, visible at scale as periodic loss dips and gradient-norm spikes” [Team et al. 2026c, Section 2.2 Data, ‘Packing’]. When data are read more than once, fixed cuts also show the model the same windows in every epoch. Beam’s team therefore cuts long documents with deterministic, per-epoch randomized boundaries [Team et al. 2026c, Section 2.2 Data, ‘Packing’] and disperses the pieces by a global shuffle before packing. In matched comparisons on smaller models it saw “smoother gradient-norm traces, lower loss variance, and a small compute efficiency improvement” [Team et al. 2026c, Section 2.2 Data, ‘Packing’], without figures. JetBrains reports periodic dips in the loss of Mellum 2 from a related cause: identical pieces of long documents, sorted by a hash, landed at the same offset in each of 16 shards, “producing 16 periodic downward loss spikes per phase” [Kojic et al. 2026 (Mellum2), Section 3.6 Training Stability], which the team judged harmless.

Keep long documents whole, or cut them at new places in each epoch and shuffle the pieces, when long context or multi-step tasks matter. Expect the gain to be largest for documents whose beginning defines what follows.

### Attention across documents

In a packed sequence, a token can attend to the tokens of an unrelated earlier document unless an attention mask forbids it. A *document mask* restricts attention to the token’s own document. In the best-fit sequence of the worked example, it allows attention within the block of 5,000 tokens and within the block of 3,000, and nowhere between them.

Recent reports differ in when they use the mask. DeepSeek-V4 states that, “different from DeepSeek-V3, we employ sample-level attention masking during pre-training” [DeepSeek-AI et al. 2026a, Section 4.1 Data Construction], and Beam masks as well, resets positions at each document boundary, and leaves the first token of a new document out of the loss [Team et al. 2026c, Section 2.2 Data, ‘Packing’]. Olmo 3 masks only in the extension of its context, where it “attends only to tokens originating from the same underlying document” [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Intra-document masking’]. The only statement about the size of the effect comes from Llama 3, whose team found that the mask “had limited impact during in standard pre-training, but find it to be important in continued pre-training on very long sequences” [Grattafiori et al. 2024, Section 3.2 Model Architecture]. None of these reports gives a measurement with numbers.

The mask also changes the work of attention, which grows with the square of the length attended over. For the best-fit sequence above it is about half that of an unmasked sequence.Attention work with a mask \| Pairs of positions: 5,000² + 3,000² = 34 million \| Without a mask: 8,000² = 64 million \| 34 ÷ 64 = 53% Whether this saves time depends on whether the attention kernel skips the masked blocks.

Related files side by side

Packing usually treats documents as independent. For code this discards information, because a file uses functions that other files define. For Beam 2.0, Reflection placed “related code files from the same project together in the training process, following the dependency graphs” [Reflection 2026, Beam 2.0 post, Improving coding and multilingual data], so that a definition can be read before its use, provided that the mask permits attention across the files, on which the post is silent (our reading). The post reports better results on internal tests without numbers and without separating this ordering from other changes (Reflection 2026, Beam 2.0 post).

State whether a run masks attention between documents. Masking is common in recent pretraining and was found important for very long sequences, but none of the reports read here gives the size of its effect.

## 7. Repeatable batches

**In short.** Large jobs fail and restart, often on a different number of machines, and experiments are prepared on fewer machines than the final run. In both cases the model should receive the same batches in the same order, or two runs that ought to agree will differ. For prepared sequences this is straightforward, because the position in the data is a number. A loader that packs during training holds half-filled sequences in memory, and how they fill depends on how the work was divided. The remedy is a fixed number of independent streams, called lanes, whose output does not depend on how many machines read them.

Lectures 1.4 and 2.1 compare runs that differ in one setting and attribute the difference in their scores to that setting. The comparison presupposes that everything else was equal, the data and their order included. This section asks when a loader can guarantee that, in particular after a change in the number of accelerators.

### Why the order must be repeatable

Three tasks depend on reproducing the sequence of batches. Experiments are compared by their loss, and “the training loss, the common proxy for success of an” ablation, is sensitive to such changes in data order [Böther et al. 2026, 1. Introduction]. Faults must be traced to their data: “when a loss spike occurs, engineers must be able to inspect the offending sample(s)” [Böther et al. 2026, 1. Introduction]. And “it is standard practice to prototype runs intended for large GPU counts on smaller allocations, using gradient accumulation to simulate the target global batch size” [Böther et al. 2026, 1. Introduction]. Failures add a fourth: a job that resumes on fewer healthy machines changes its number of data-parallel ranks. Böther et al. call the required property *elastic determinism*, a sequence of global batches that “must also remain identical as the data-parallel degree changes, at constant global batch size” [Böther et al. 2026, 3. Requirements overview].

How much the property matters was measured on a model small enough to train repeatedly. The authors trained “a 1 B model for 20 B tokens” [Böther et al. 2026, 8.3. Elastic determinism] on 8, 16, 32, and 64 GPUs, with two seeds, and evaluated each on two suites of tasks: Core v1, the average of the DCLM study (see Lecture 2.1), and the suite of the FineWeb study. The spread is the largest difference in score between the four sizes. It is compared with a reference level, the size of difference that such studies of data curation regard as small. For Core v1, differences within 0.2 points count as comparable [Böther et al. 2026, 8.3. Elastic determinism]. “Without elastic determinism, the spread is 0.922 pp on Core v1 and 0.555 pp on FineWeb, about four times the reference level” [Böther et al. 2026, 8.3. Elastic determinism]. With elastic determinism the spreads fell to 0.061 and 0.007 percentage points (Böther et al. 2026).

Require repeatable batches for every run that will be compared with another, because without them a difference may come from the number of GPUs rather than from the change under test.

### Position and state

Whether a loader can repeat its batches depends on what defines its position in the data. In a 1-to-1 “pipeline, progress is a sample index and resuming means looking up the last accessed” sample [Böther et al. 2026, 1. Introduction], whereas in a pipeline that packs or shuffles during training the position is spread over half-filled sequences and buffers. Böther et al. draw the line as follows: “we call a pipeline indexable if the source records contributing to its output at training step t can be located from t without evaluating the preceding input prefix” [Böther et al. 2026, 2. Stateful n n -to- m m data loading pipelines]. In a pipeline that is not indexable, “any change to the execution that alters how state accumulates (worker count, backend, cluster topology) silently changes the output sequence” [Böther et al. 2026, 2. Stateful n n -to- m m data loading pipelines].

The pretraining of Olmo 3 32B reads prepared sequences of fixed length in an order drawn from a fixed seed, seed=34521 [OLMo-core, Olmo 3 32B pretraining script, ¶8] in its published script. Such a loader is indexable: the sequences of step $n$ follow from $n$ and the seed, without the steps before it. The change from 512 to 1,024 GPUs therefore need not change the batches, since only the division of each batch among the GPUs changes. Each GPU processes one sequence at a time [OLMo-core, Olmo 3 32B pretraining script, ¶9], so on 512 GPUs it accumulates two sequences for each step and on 1,024 it takes one. The saved configurations of the run and the code of the loader indicate that both sizes read the same batches (box below). This conclusion rests on the version of the code held for this lecture, which may be later than the one used for the run.

Evidence for identical batches on 512 and 1,024 GPUs

Two kinds of published record indicate that the change of size left the batches of Olmo 3 32B unchanged. The first is the configuration saved with the checkpoints. At step 1,000 it names 64 servers of eight GPUs [Ai2, Olmo 3 32B, configuration at step 1,000, ¶2], at step 656,000 128 servers [Ai2, Olmo 3 32B, configuration at step 656,000, ¶2], and both give a batch of 8,388,608 tokens and the same seed [Ai2, Olmo 3 32B, configuration at step 1,000, ¶5]. The second is the code of the loader. It shuffles all sequences from the seed and the epoch [OLMo-core, data loader code, ¶78], divides this order into global batches, and only then distributes each batch among the ranks [OLMo-core, data loader code, ¶92]. The number of GPUs therefore does not affect which sequences form a batch. This is our reading of the code.

Ask whether a loader can compute the batch of step $n$ without the steps before it. If it can, a restart on another number of GPUs is safe. If it cannot, the loader needs a further mechanism, such as lanes.

### Lanes

Zephon, a loader that packs during training, fixes the unit of repetition independently of the hardware. “The global data stream is partitioned into a fixed number of lanes configured by the user. Each lane is a logical sub-stream that produces a deterministic, non-overlapping slice of the training data” [Böther et al. 2026, 4.2. Component overview]. Each lane has its own input and its own half-filled sequences, and each rank processes some of the lanes. If $n_{\mathrm{lane}}$ lanes serve a global batch of $b_{\mathrm{glob}}$ sequences, each lane contributes $q = b_{\mathrm{glob}}/n_{\mathrm{lane}}$ sequences to every step, and “every optimizer step advances every lane by exactly q records” [Böther et al. 2026, 6.2. Elastic determinism]. A batch is thus composed of the next $q$ sequences of every lane, whichever rank produced them, and “changing G therefore changes only where each contribution is produced” [Böther et al. 2026, 6.2. Elastic determinism], where $G$ is the number of data-parallel ranks, written $p$ here.

The guarantee has two conditions: every rank must own the same number of lanes, so $p$ divides $n_{\mathrm{lane}}$, and every lane must contribute whole micro-batches, so the micro-batch $b$ divides $q$. Only the data-parallel ranks count, since tensor, pipeline, and context parallelism don’t [DatologyAI 2026, Zephon README, Checkpointing and Elastic Resume].

Suppose the run of Olmo 3 32B had used a loader with 1,024 lanes. Each lane would then contribute one sequence to each step. On 512 GPUs each GPU would own two lanes, on 1,024 GPUs one, and both runs would read the same batches. A restart on 768 GPUs would not be covered, because 768 does not divide 1,024.Lanes for the two sizes of the run \| 1,024 sequences ÷ 1,024 lanes = 1 sequence from each lane in each step \| On 512 GPUs: 1,024 ÷ 512 = 2 lanes for each GPU, processed one after the other \| On 1,024 GPUs: 1 lane for each GPU \| On 768 GPUs: 1,024 ÷ 768 = 1.33, not a whole number The number of lanes is therefore chosen in advance as a common multiple of all sizes at which the run may continue. Figure 3 shows the principle with eight lanes.

**Figure 3.** Eight lanes on a varying number of GPUs, with a global batch of 16 sequences, two from each lane, packed from synthetic documents into sequences of 8,192 tokens. Top: the lanes that each GPU owns. Middle: the global batch of step $n$, two sequences from each lane in the order of the lanes. Bottom: whether the batch equals that of the original run on 8 GPUs, for the loader with lanes and for a loader in which each GPU packs its own documents. On 4 GPUs the loader with lanes delivers the same batch as on 8, whereas the other delivers a different one, because which documents share a sequence depends on the number of GPUs. *Try:* 3 GPUs, which do not divide 8 lanes.

Resetting the packer, and the cost of the guarantees

Restarting a lane from a checkpoint raises a difficulty. A packer’s output depends on everything it has seen, and “two accumulator instances that start from different states may never converge, even on identical subsequent input” [Böther et al. 2026, 7.3. Eviction]. Zephon therefore resets the state at fixed intervals by “injecting a flush sentinel in the stream every K chunks per lane” [Böther et al. 2026, 7.3. Eviction]: each flush sentinel empties all half-filled sequences, and a restart begins at such a point from an empty packer. A checkpoint then records only which inputs were in progress, not the contents of the packer (Böther et al. 2026).

The guarantees reduce throughput. Against a pipeline that can neither order its output nor checkpoint, the guarantees thus cost 16%/22% [Böther et al. 2026, 8.1. Throughput, ‘8.1.1. Fetch-and-batch’] of throughput for text and for a vision-language model. The flushes add little padding: even in the worst case flushing increases token waste by less than 0.37 pp [Böther et al. 2026, 8.2. Checkpointing analysis]. All these figures come from the authors of the loader.

Choose the number of lanes as a common multiple of every number of data-parallel ranks at which the run may continue, and keep data, tokeniser, seed, mixture, sequence length, and batch size fixed, because any of them changes the batches.

### What the guarantee does not cover

The guarantee ends at the batch. “Identical global batches do not imply bit-identical losses or model states” [Böther et al. 2026, 6.2. Elastic determinism], because a different number of ranks adds the gradients in a different order, and floating-point addition depends on the order. Two runs with the same batches on 512 and on 1,024 GPUs therefore show slightly different loss curves. Identical bits additionally require kernels whose results do not depend on the size of the batch, which Lecture 1.4 discusses together with their cost.

Expect small differences in the loss even with identical batches, and attribute them to the order of additions before suspecting the data.

## 8. Loading at scale

**In short.** For text, the loader of a large run needs to deliver only a few megabytes a second, which a server’s processors manage easily. For images and video, decoding can take longer than a training step, and since all servers wait for the slowest, a rare large sample delays thousands of GPUs. One production study estimated the loss at over ten thousand GPU-hours a day, and reduced the stalls by planning the order in advance and decoding on spare processors of the storage system.

The previous sections fix what the loader delivers. Whether it delivers in time is a question of throughput, which depends on the kind of data and on the number of servers that must finish together. This section estimates the throughput that a loader must reach, shows why media change the estimate, and describes how a loading bottleneck is found and removed.

### The required throughput of a loader

The required throughput follows from the speed of training. A job that trains on $r$ tokens a second needs $r$ token identifiers a second, of 4 bytes each when they are prepared in advance (§5), or about $r \cdot c$ bytes of raw text when it tokenises during training.

Olmo 3 32B trains on about two million tokens a second on 1,024 GPUs. Its loaders must therefore deliver about 8 MB of token identifiers a second in total, or about 63 KB a second for each server of eight GPUs: in one step of four seconds, about 260 KB per server.What the loaders of Olmo 3 32B must deliver \| All GPUs: 1,024 × 1,960 = 2.0 million tokens a second, × 4 bytes = 8 MB a second \| One server with 8 GPUs: 8 × 1,960 × 4 bytes = 63 KB a second \| In one step: 8 × 8,192 × 4 bytes = 262 KB \| As raw text at 4.4 bytes for each token: 8 × 1,960 × 4.4 = 69 KB a second Reading this from local disks or from a shared store, and tokenising it if needed, occupies a small part of a server’s processors.

ByteDance’s production study confirms this for text: “in conventional text-only model training, the data loading process is effectively hidden behind GPU computation. Data reads and lightweight tokenization finish well before each step starts” [Chen et al. 2026 (OSDI), Section 5 MM-L TransformationWall]. A loader for text fails less often by being too slow on average than by faults that appear only at full scale. The throughput of SmolLM3, for example, dropped soon after its launch, first because a shared store moved training data to a slower tier and then because the loader built one index for all steps, whose size grew with the planned length of the run (Hugging Face, Smol Training Playbook). Lecture 1.5 §5 describes how these causes were identified.

Estimate the loader’s required throughput as tokens a second times bytes per token, for each server. For text it is small, so a slow text loader points to a fault, such as an oversized index or a store that moves data, rather than to insufficient processors.

### Images and video

For images and video, the estimate changes. A picture must be decoded and resized before it becomes tokens, and these steps cost far more processor time than reading. In the ByteDance study, “transformation overwhelmingly dominates the critical path, accounting for 94.4% of the total data loading time (5.05 s of 5.35 s). I/O retrieval itself is negligible, averaging only 13.6 ms” [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls]. The study concludes that “host CPUs on training nodes cannot keep pace with GPU consumption” [Chen et al. 2026 (OSDI), Section 1 Introduction] for multimodal training, so that loading becomes the dominant source of training stalls [Chen et al. 2026 (OSDI), Section 5 MM-L TransformationWall].

The quantities differ greatly from those of text. In a sampled step of that study, an average server transformed 20 MB of samples in about five seconds, or 4 MB a second, which was too slow, whereas a server of the running example has to deliver only 63 KB of identifiers a second.A server in the two cases \| Multimodal, achieved: 20 MB ÷ 5.05 s = 4 MB a second \| Olmo 3, required: 63 KB a second \| 4 MB ÷ 63 KB = about 60 The study does not state its batch or the duration of its steps, so the comparison indicates only that media involve far more bytes.

When reading pictures becomes the limit

The report on DeepSeek-V4.1-Flash states a condition for reading alone. If a token of the training data stands for $\rho$ raw bytes and costs $C$ operations, and $B_{\mathrm{IO}}$ and $B_{\mathrm{GPU}}$ are the rates of the file system and of the GPUs, loading stays hidden behind computing as long as [DeepSeek-AI et al. 2026b, Section 3.1 Training Infrastructure, ‘Long-Sequence Multimodal Training Optimization’] $\rho / B_{\mathrm{IO}} < C / B_{\mathrm{GPU}}$, a condition that depends neither on the length of the sequence nor on the size of the cluster [DeepSeek-AI et al. 2026b, Section 3.1 Training Infrastructure, ‘Long-Sequence Multimodal Training Optimization’].

For an example, take the screenshot of Lecture 3.5 §2, 1,920 × 1,080 pixels that become 2,691 tokens in Qwen2.5-VL 72B, stored as a file of 1 MB (an assumed size), and suppose that all training tokens come from such pictures, so that $\rho$ is about 370 bytes per token against about 4 for text. With a language model of 70.2 billion parameters, an image encoder of 0.634 billion that processes four patches for each token, and a GPU that sustains 400 TFLOP/s (an assumed rate), one GPU reads about 0.34 MB a second. With a language model of one billion parameters behind the same encoder it reads about 7 MB a second, and 1,000 such GPUs read 7 GB a second.Bytes for pictures \| 1 MB ÷ 2,691 tokens = 372 bytes for each token \| Operations for each token: 6 × (70.2 + 4 × 0.634) billion = 436 billion \| 400 TFLOP/s ÷ 436 billion = 917 tokens a second, × 372 bytes = 0.34 MB a second for each GPU \| With 1 billion parameters: 6 × (1 + 4 × 0.634) billion = 21.2 billion, or 19,000 tokens and 7 MB a second \| On 1,000 GPUs: 7 GB a second This agrees with the report’s remark that storage limits only small models with low per-token compute, as in ablations [DeepSeek-AI et al. 2026b, Section 3.1 Training Infrastructure, ‘Long-Sequence Multimodal Training Optimization’]: the small experiments that prepare a run can be the ones that wait for data.

For media, measure the time of decoding and resizing on the training servers, not only the time of reading, and check whether it fits within a step.

### The slowest server

In synchronous training every rank waits for the slowest at the end of each step, so the time of a step is set by the slowest server and not by the average. With media, the slowest server, the straggler, is often the one that received an unusually large sample. In one sampled step of the ByteDance study, “the slowest host can take 42.72 s in our sampled period, where the average data loading time for that step is 5.35 s” [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls], because “a host processing a 161.9 MB sample requires 41.5 seconds to finish the transformation” [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls] while the others processed about 20 MB. The authors attribute the variation to the samples, “driven by sample-length variance in multimodal datasets rather than by a transient storage issue” [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls], and state that the difference between servers, which can reach five seconds in a single step, causes “a waste of over 10,000 GPU hours per day” [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls].

A simple calculation shows why a rare event becomes frequent at scale. If each of $n_{\mathrm{host}}$ servers independently draws a slow batch with probability $\pi$ in a step, a step waits for at least one slow server with probability

$$
\Pr[\text{wait}] \;=\; 1 - (1 - \pi)^{n_{\mathrm{host}}}.
$$

With $\pi = 0.001$, one batch in a thousand (an assumed value), 128 servers, the size of the running example, wait in about 12% of steps, and 2,000 servers in 86%.Steps that wait for a slow server \| 128 servers: 1 − 0.999¹²⁸ = 12% \| 2,000 servers: 1 − 0.999²⁰⁰⁰ = 86% \| Mean delay at 2,000 servers, if a slow batch costs 5 s: 0.86 × 5 s = 4.3 s for each step Figure 4 plots the relation. The formula ignores the loader’s queue of prepared batches, which hides short delays, so it gives an upper bound.

**Figure 4.** The share of training steps that wait for at least one slow server, against the number of servers, when each server draws a slow batch with a probability of one in a thousand in each step. At 128 servers about 12% of steps wait, at 2,000 servers 86%. A probability ten times smaller moves the curve ten times further to the right. *Try:* change the probability of a slow batch. *Simplified:* servers are assumed independent, and the queue of prepared batches, which hides short delays, is ignored.

Size the loader for the slowest server, not for the average. A delay that strikes one server in a thousand in a step strikes most steps of a job on a few thousand servers.

### Finding and removing a loading bottleneck

The counters of an accelerator show only that it was idle, not why (see Lecture 1.4). A bottleneck in loading is therefore found by separating the loader from the rest of the step. The first test measures, for every rank and step, how long the training loop waited for its batch. The second replaces the loader by synthetic batches held in memory: if the step becomes faster, the loader limits it.

The remedies follow from the cause. If the average rate is too low, more loader processes or a deeper queue of prepared batches help. If single samples are slow, the tail of the distribution of loading times must be shortened. The ByteDance system shortened it in two ways. Its order is planned in advance (§5), so “the storage system can accurately predict future data access patterns” [Chen et al. 2026 (OSDI), Section 5.3 Storage-Side Transformation Offload] and prepare the data of the next step while the current one is computed. And it moves decoding to storage servers, whose processors “often sit at 20-30% utilization waiting for I/O interrupts” [Chen et al. 2026 (OSDI), Section 5.3 Storage-Side Transformation Offload]. The study reports the effect as P99 latency, the time within which 99 of 100 loads finish: “the P99 data loading latency drops by 85.7%” [Chen et al. 2026 (OSDI), Section 5.4 Evaluation], the stall time caused by slow decoding fell by 63.2%, and model FLOP utilisation rose by 10.8% relative to its previous value. The method “depends on co-located compute headroom in the storage tier” [Chen et al. 2026 (OSDI), Section 5.5 Future Directions]. Where that is missing, “batches can then be composed to balance transformation cost across hosts” [Chen et al. 2026 (OSDI), Section 5.5 Future Directions], which lowers $\pi$ in the formula above.

Decoding services, caches, and the state of a loader

Three reports of 2026 describe other ways to hide the cost of decoding, each with the authors’ own numbers. Kwai built “a horizontally scalable I/O service decoupled from training through an asynchronous pipeline” [Kwai Keye Team 2026, Section 5.1 Pre-Training Systems, ‘5.1.1 ViT–LM Heterogeneous Parallelism and Load Balanc…] for video. DataHelix decides where to decode each sample before any pixel is read, and on one server with eight accelerators reached “2.72× over rank-local DataLoaders and 1.82× over a Ray actor pool under the same CPU budget” [Li et al. 2026 (DataHelix), 1. Introduction], as geometric means over 11 workloads, of which the second ratio is the fairer comparison. Mistral’s team prefetched images several batches ahead and cached their features [Mistral Large 4, Section 2.2 Data], which kept 99% of the utilisation of text-only training. The image encoder was frozen during pretraining, so the features of an image did not change, which is presumably what made the cache possible (Mistral Large 4).

A cache of decoded samples helps little in large-scale pretraining, because “globally shuffled samples are rarely revisited within the useful lifetime of a cache” [Chen et al. 2026 (OSDI), Section 5.5 Future Directions]. Where samples are read repeatedly, as in fine-tuning on a small corpus, caching becomes effective [Chen et al. 2026 (OSDI), Section 5.5 Future Directions].

A loader that decodes, mixes, and packs also holds a large state, which every checkpoint must contain (§7). In ByteDance’s MegaScale-Omni, with sequences of 512,000 tokens, “the overhead of saving loader states randomly fluctuates from 6 to 20 minutes” [Xue et al. 2026 (MegaScale-Omni), Section 7.4 Hyper-Scale Training Experience, ‘Data Loader Problems’], and preparing the state in advance and writing it in the background reduced this to about 800 ms [Xue et al. 2026 (MegaScale-Omni), Section 7.4 Hyper-Scale Training Experience, ‘Data Loader Problems’].

Locate a loading bottleneck by measuring the wait for each batch and by replacing the loader with data in memory, then change one thing at a time: the number of loader processes, the depth of the queue, the place where decoding runs, or the composition of batches.

## 9. Summary

**In short.** The tokeniser determines the training cost of every document and cannot be exchanged once the model is trained. Tokenisers are compared at equal training operations and on tasks. Prepared data, a thorough shuffle, and a packing method chosen for the length of the documents come next. A loader must repeat its batches on any number of GPUs, and it must be sized for the slowest server.

- **Tokenisers.** Byte-pair encoding learns its vocabulary from a sample, so choose one that resembles the mixture. Keep the tokeniser and its rules identical in every stage, because a mismatch changes the token identifiers without an error (§1).
- **Cost.** The training operations of a document scale with $1/c$. The vocabulary adds $2Vh$ parameters and $6hV$ operations for each token. The latter add less than 2% in a model of 32 billion parameters and about a fifth in a model of one billion. Measure bytes per token for every language (§2).
- **Comparison.** Do not compare loss per token between tokenisers. Report loss per byte with its untrained value $\log_2 V/c$, train at equal operations, state the data read, and decide on tasks with repeated runs (§3).
- **Bytes as input.** Models that group bytes themselves have matched tokenised models, in one design up to 8B parameters, and move work into the model or the loader (§4).
- **Storage and order.** Prepare text in advance when the settings are fixed. Shuffle sequences, not only documents, by permuting an index (§5).
- **Packing.** Weigh padding against cut documents. Keep long documents whole when long context or tasks over several steps matter, and state whether attention is masked between documents (§6).
- **Repeatable batches.** A loader that can compute the batch of step $n$ from $n$ is safe across sizes. A loader that packs during training needs lanes, chosen as a common multiple of the expected numbers of ranks (§7).
- **Speed.** For text the required throughput is small. For media, decoding dominates, and the slowest server sets the step. Find a bottleneck by measuring the wait for data, and shorten the tail of slow samples (§8).

## 10. Open questions

**In short.** It is not settled which measure predicts the value of a tokeniser at the largest scales, whether models that read bytes will replace tokenisers, how much the document mask and uncut documents matter in numbers, or where decoding should run when most training data are video.

- **A measure for tokenisers.** Every measure of §3 answers a different question. Which one predicts quality on tasks at frontier scale is open, and the largest controlled comparison read here covers models of 8 and 11 billion parameters.
- **Size of the vocabulary.** Whether the best vocabulary grows with the size of the model is unresolved since the re-analysis of the fits that suggested it.
- **Bytes as input.** Models that group bytes themselves have been tested up to 8 billion parameters, and the authors of the Byte Latent Transformer, the design tested at that size, state that their implementation may not yet match tokenised models in time, as opposed to operations.
- **Mask and packing.** Several recent runs mask attention between documents, but none of the reports read here gives a measurement. The only numbers on cut documents come from one mid-training run of one model.
- **Media.** Whether decoding belongs on the training servers, the storage servers, a separate service, or in a prepared copy depends on the cluster, and no general rule is established.

## 11. Check yourself

**Explain**

1.  Why can plain byte-pair encoding not exceed the average length of a word with its space, and how does SuperBPE pass this limit?
2.  Why does the average loss per token favour small vocabularies when untrained models are compared, and why does loss per byte not remove the bias completely?
3.  Why can a change from 512 to 1,024 GPUs change the batches of a loader that packs during training, but not those of a loader that reads prepared sequences in a fixed order?

**Estimate**

4.  A model of 7 billion parameters has a width of 4,096 and a vocabulary of 150,000 entries, with separate input and output matrices. How many parameters do the two matrices hold, and what share of the operations of each token does the output layer add?
5.  An untrained model has a vocabulary of 50,000 entries and a tokeniser with 3.9 bytes per token. Another has 200,000 entries and 4.6 bytes per token. What loss per byte does each score, and what does the difference say?
6.  Olmo 3 7B was trained at 7,700 tokens a second on each of 512 GPUs. What throughput must its loaders deliver in total, and for each server of eight GPUs, if identifiers take 4 bytes?
7.  Each of 1,000 servers draws a slow batch with a probability of 0.0005 in a step. What share of steps waits for a slow server, and which probability would keep the share below 10%?

**Diagnose**

8.  A fine-tuned model performs much worse than its base model on texts with numbers and line breaks, and no error was reported. Which component do you check first, and how?
9.  The training loss of a run shifts at one point, while the validation loss stays unchanged. The mixture was not changed. What do you suspect, and how do you test it?

**Decide**

10. Four documents of 6,000, 5,000, 3,000, and 2,000 tokens are packed into sequences of 8,192. Give the sequences of concatenate and split and of best-fit packing, the documents cut, and the padding. Which would you choose for a model that should use long contexts?
11. A run on 384 GPUs, in which every GPU is a data-parallel rank, may later continue on 256 or 512 GPUs, with a global batch of 1,536 sequences and one sequence for each micro-batch. How many lanes do you choose?

Answers

1.  The text is split at spaces before counting, and merges cannot cross these boundaries, so the longest possible token is a whole word with its leading space. SuperBPE continues training without the split, so frequent phrases such as ” of the” become single tokens (§1).
2.  An untrained model pays $\log V$ for each token, which is smallest for a small vocabulary, and the average over tokens does not account for the number of tokens per text. Dividing by bytes removes that, but the untrained value $\log_2 V / c$ still depends on the tokeniser (§3).
3.  A loader that packs during training holds half-filled sequences on each rank, and which documents share a sequence depends on how documents were divided among ranks. A prepared sequence is fixed before training, and its position follows from the step number and the seed (§7).
4.  $2 \times 150{,}000 \times 4{,}096 = 1.23$ billion parameters, about 18% of 7 billion. The output matrix alone has 0.61 billion parameters. Its operations are $6hV$ against $6N$, so it adds $0.61/7 \approx 9\%$ to the operations of each token (§2).
5.  $\log_2 50{,}000 / 3.9 = 15.6/3.9 = 4.00$ and $\log_2 200{,}000 / 4.6 = 17.6/4.6 = 3.83$ bits per byte. Neither model has learned anything. The difference of about 0.17 comes from the tokenisers alone (§3).
6.  $512 \times 7{,}700 = 3.9$ million tokens a second, or about 16 MB a second in total. One server: $8 \times 7{,}700 \times 4 = 246$ KB a second (§8).
7.  $1 - 0.9995^{1000} \approx 39\%$. Below 10% requires $1 - 0.9^{1/1000} \approx 1.05 \times 10^{-4}$, about one batch in 9,500 (§8).
8.  The tokeniser and its rules for splitting text. Encode a few such texts with the tokeniser of the base model and with that of the fine-tuning, and compare the identifiers (§1).
9.  The order of the data, for example a weak shuffle or one long document filling several batches. Check which sources and documents form the batches around that step, and repeat the stretch with a stronger permutation (§5, §6).
10. Concatenate and split: 6,000 + 2,192 of the second; 2,808 + 3,000 + 2,000 = 7,808 with 384 of padding at the end of the stream. One document cut. Best-fit: 6,000 + 2,000 and 5,000 + 3,000, each with 192 of padding, 384 in all (2.3%), and no document cut. For long contexts, best-fit packing, because it keeps every document whole at the same padding (§6).
11. The numbers of data-parallel ranks are 256, 384, and 512, so the number of lanes must be a common multiple, at most 1,536 so that each lane contributes at least one sequence: 1,536 is the only one ($\mathrm{lcm} = 1{,}536$). Each lane then contributes one sequence, and $b = 1$ divides it (§7).

## 12. Limits of the evidence

**In short.** The comparisons of tokenisers come from models of at most 11 billion parameters, mostly without repeated runs. The results on loaders come from the authors of one loader and from one company’s production fleet. Effects of the mask and of packing are mostly reported without numbers.

The conclusions of this lecture rest on three kinds of evidence, each with its own limit.

- **Tokenisers.** The largest controlled comparison read here trains four models of 8 billion parameters and one of 11 billion, and reports no repeated runs. The reports of frontier models state their choice of tokeniser in a sentence and give no comparison.
- **Loaders.** The measurements of repeatable batches come from the authors of Zephon, on a model of one billion parameters. The figures on multimodal loading come from one operator’s fleet and cannot be reproduced outside it.
- **Packing and masks.** One mid-training run gives numbers on cut documents. The effects of the document mask are described in words only.

The descriptions of tokenisation, packing, storage formats, and synchronous training, where no source is marked, are common knowledge of the field. The required throughput of a loader, the costs of a vocabulary, and the probability of a waiting step are our own estimates from published figures and stated assumptions.

Treat a difference between tokenisers or packing methods from a single run of a small model as a hint, and repeat the comparison on your own data before changing a large run.

Table of evidence

The principal measured results of the lecture, with their setting and source.

| Result                                                                                                     | Setting                                                  | Source                                           |
|:-----------------------------------------------------------------------------------------------------------|:---------------------------------------------------------|:-------------------------------------------------|
| SuperBPE: up to 33% fewer tokens at a vocabulary of 200,000, 27% with the tokeniser of the strongest model | English corpora                                          | Liu et al. (Liu et al. 2025b)                    |
| SuperBPE: +4.0% on 30 tasks, 25 of 30 won                                                                  | 8B, equal training operations, no repeated runs reported | Liu et al. (Liu et al. 2025b)                    |
| Tokenisation premium: up to 15 times, 1.6 for Italian, 3 for Arabic                                        | translations of the same text                            | Petrov et al. (Petrov et al. 2023)               |
| Untrained gap of 0.88 bits per byte between BPE and SuperBPE                                               | vocabulary of 200,000, English corpus                    | Schaeffer and Koyejo (Schaeffer and Koyejo 2026) |
| BLT and H-Net match tokenised models                                                                       | up to 8B and above 1B parameters                         | (Pagnoni et al. 2024) (Hwang et al. 2025b)       |
| Shards read several times in a row: up to +0.46 bits per byte                                              | 59M to 511M parameters                                   | Chai and Xiong (Chai and Xiong 2026)             |
| Cut documents: 38.94% against 36.26% and 25.01% empty patches                                              | Qwen3-Coder-Next mid-training, one run each              | (Cao et al. 2026 (Qwen3-Coder-Next))             |
| Score spread across numbers of GPUs: 0.922 against 0.061 percentage points                                 | 1B, 20B tokens, 8 to 64 GPUs, two seeds                  | Böther et al. (Böther et al. 2026)               |
| Cost of repeatable loading: 16% and 22% of throughput                                                      | against a loader without order or checkpoint             | Böther et al. (Böther et al. 2026)               |
| Decoding is 94.4% of loading time; slowest server 42.72 s against 5.35 s                                   | ByteDance multimodal pretraining, sampled step           | Chen et al. (Chen et al. 2026 (OSDI))            |
| Decoding on storage servers: P99 latency −85.7%, stalls −63.2%                                             | same fleet                                               | Chen et al. (Chen et al. 2026 (OSDI))            |

## Further reading

- Liu et al., *SuperBPE* (2025): tokens across word boundaries, and a comparison at equal training operations (Liu et al. 2025b).
- Schaeffer and Koyejo (2026): why no measure compares tokenisers neutrally (Schaeffer and Koyejo 2026).
- Olmo Team, *Olmo 3* (2025), §3.2 and §3.6: tokeniser, sequence lengths, packing, and masks of an open run (Olmo Team 2025 (Olmo 3)).
- Böther et al., *Zephon* (2026): repeatable loading with lanes, and its measured effect (Böther et al. 2026).
- Chen et al., OSDI 2026: input path and storage in multimodal production training (Chen et al. 2026 (OSDI)).
- Hugging Face, *The Smol Training Playbook* (2025): choosing a tokeniser, packing, and the faults of a loader in a real run (Hugging Face, Smol Training Playbook).

## References

- Ai2, Olmo 3 32B, configuration at step 1,000. huggingface.co/buckets/allenai/ai2-llm/resolve/checkpoints/stego32-highlr-filter3/step1000/config.json. https://huggingface.co/buckets/allenai/ai2-llm/resolve/checkpoints/stego32-highlr-filter3/step1000/config.json
- Ai2, Olmo 3 32B, configuration at step 656,000. huggingface.co/buckets/allenai/ai2-llm/resolve/checkpoints/stego32-highlr-filter3/step656000/config.json. https://huggingface.co/buckets/allenai/ai2-llm/resolve/checkpoints/stego32-highlr-filter3/step656000/config.json
- allenai/Olmo-core: src/olmo_core/data/mixes/OLMo-mix-0925-of. allenai/Olmo-core: src/olmo_core/data/mixes/OLMo-mix-0925-official.txt. https://github.com/allenai/Olmo-core/blob/main/src/olmo_core/data/mixes/OLMo-mix-0925-official.txt
- Apertus team 2025. Apertus: Democratizing Open and Compliant LLMs for Global Language Environments. https://arxiv.org/abs/2509.14233
- Böther et al. 2026. Zephon: Elastic Determinism for Online, Stateful Foundation Model Data Loading Pipelines. https://arxiv.org/abs/2610.03087
- Cao et al. 2026 (Qwen3-Coder-Next). Qwen3-Coder-Next Technical Report. https://arxiv.org/abs/2603.00729
- Chai and Xiong 2026. What Is a Repeated Token Worth? The Scaling Geometry of Multi-Epoch Pretraining. https://arxiv.org/abs/2610.05591
- Chen et al. 2026 (OSDI). Teaching The Old Dog New Tricks: Building Efficient Data Pipelines for Large-Scale LLM Pre-training (Operational Systems). https://www.usenix.org/system/files/osdi26-chen-luofan.pdf
- Chen et al. 2026i. The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence. https://arxiv.org/abs/2605.26494
- DatologyAI 2026, PyTorch blog post on Zephon. Bringing Elastically Deterministic Data Loading to TorchTitan with Zephon. https://pytorch.org/blog/bringing-elastically-deterministic-data-loading-to-torchtitan-with-zephon/
- DatologyAI 2026, Zephon README. datologyai/zephon. https://github.com/datologyai/zephon
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf
- Dong and Su 2025. Length-MAX Tokenizer for Language Models. https://arxiv.org/abs/2511.20849
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- Hwang et al. 2025b. Dynamic Chunking for End-to-End Hierarchical Sequence Modeling. https://arxiv.org/abs/2507.07955
- Kojic et al. 2026 (Mellum2). Mellum2 Technical Report. https://arxiv.org/abs/2605.31268
- Kwai Keye Team 2026. Kwai Keye-VL-2.0 Technical Report. https://arxiv.org/abs/2606.10651
- Li et al. 2026 (DataHelix). DataHelix: A CPU-GPU Co-Scheduling Data Plane for Multimodal Model Training. https://arxiv.org/abs/2611.09411
- Liu et al. 2025b. SuperBPE: Space Travel for Language Models. https://arxiv.org/abs/2503.13423
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Marin 32B Retrospective¶. Marin 32B Retrospective¶. https://marin.readthedocs.io/en/latest/reports/marin-32b-retro/
- Meta 2026, AI storage blueprint. Meta’s AI Storage Blueprint at Scale. https://engineering.fb.com/2026/07/01/data-infrastructure/metas-ai-storage-blueprint-at-scale/
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- OLMo et al. 2024. 2 OLMo 2 Furious. https://arxiv.org/abs/2501.00656
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- OLMo-core, data loader code. allenai/OLMo-core: src/olmo_core/data/data_loader.py. https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/data/data_loader.py
- OLMo-core, Olmo 3 32B pretraining script. allenai/OLMo-core: src/scripts/official/OLMo3/OLMo-3-1025-32B-pretrain.py. https://github.com/allenai/OLMo-core/blob/main/src/scripts/official/OLMo3/OLMo-3-1025-32B-pretrain.py
- Pagnoni et al. 2024. Byte Latent Transformer: Patches Scale Better Than Tokens. https://arxiv.org/abs/2412.09871
- Petrov et al. 2023. Language Model Tokenizers Introduce Unfairness Between Languages. https://arxiv.org/abs/2305.15425
- Reflection 2026, Beam 2.0 post. Pretraining Beam 2.0. https://reflection.ai/blog/pretraining-beam2
- Schaeffer and Koyejo 2026. Tokenizer Myths and Where To Find Them. https://arxiv.org/abs/2611.04215
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Tănase and Pelican 2025. SupraTok: Cross-Boundary Tokenization for Enhanced Language Model Performance. https://arxiv.org/abs/2508.11857
- Xue et al. 2026 (MegaScale-Omni). MegaScale-Omni: A Hyper-Scale, Workload-Resilient System for MultiModal LLM Training in Production. https://arxiv.org/abs/2605.08962
- Yu et al. 2025c. Scaling Embedding Layers in Language Models. https://arxiv.org/abs/2502.01637
