# Documents to batches

Source: https://xserban.github.io/folia/frontier-systems/posts/f2-5-batches/ · Version 0.5 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Olmo Team 2025 (Olmo 3), Section 2.4 Costs], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*This lecture follows tokenised documents through the preparation of sequences and the data loader, and shows how their order is stored, how documents are packed into sequences, how the same batches can be read again on another number of GPUs, and what limits the speed of loading at scale. Choose a depth at the top of the page: Intuition (a short summary before each section, and no equations), Mechanism (the default, with worked numbers), or Research (the same text, since the harder material stands in the closed boxes). Closed boxes hold tables and details, and the text can be understood without them. Terms with a dotted underline have a short definition on hover. A small number after a statement leads to a note that names the source and the place in it. This lecture builds on the count of training operations in 1.1 and on tokenisation in 2.4.*

## Introduction

**In short.** Lectures 2.1 to 2.3 end with a set of documents and the share of training that each source receives, and Lecture 2.4 divides text into tokens. A training job, however, reads batches of tokens, one batch for each step. This lecture follows the tokens through the preparation of sequences and the data loader, and shows which of these decisions determine whether two runs can be compared, and which can slow a run of thousands of GPUs.

Lectures 2.1 to 2.3 describe how a corpus is collected, filtered, deduplicated, and mixed, and Lecture 2.4 how a text becomes a sequence of numbers. Their product is a set of documents with weights, and a program that divides each document into tokens. A training job cannot read documents directly. In each optimisation step it reads a *batch*, a fixed number of sequences of a fixed number of tokens, which it divides among its accelerators. The tokens of a text are stored as integers. Between the documents and these batches lie two tasks. A preparation step arranges the tokens into sequences in a chosen order, and a data loader delivers the sequences to the accelerators while they compute. For each document one follows the other, but for the corpus as a whole they can run at the same time. In the stack of Lecture 0.2 §2, both are functions of the data platform, although the loader can also be a part of the trainer.

These tasks are often regarded as routine, yet they determine three properties of a run. How documents are cut and joined determines what the model can learn from each of them, and how much computation is spent on empty positions. The order of the data and the loader determine whether a run can be repeated with the same data in the same order, which is the precondition for comparing two runs that differ in one setting. Finally, the loader determines whether the accelerators wait for data. For text this rarely happens, whereas for images and video it was the dominant source of idle time in one large production cluster (§4).

Scale makes each of these tasks harder. Trillions of tokens cannot be shuffled in the memory of one server. A run can continue on another number of GPUs than it began with, and should still read the same data. A sample that is slow to decode once in a thousand steps on one server delays most steps of a job on two thousand servers.

**Running example.** The pretraining of Olmo 3 32B, the model of Lectures 0.1 and 2.1, serves as the example. Its report gives the length of the sequences, the size of the batch, and the speed of the run, and its training scripts are published (Olmo Team 2025 (Olmo 3)). The run is useful here for one further reason: it began on 512 GPUs and continued on 1,024 [Olmo Team 2025 (Olmo 3), Section 2.4 Costs], which is the case that §3 examines.

**Outline.** The background section recalls tokens, defines sequences and batches, and calculates one step of the running example. §1 begins with the simplest possible loader and then covers the storage and the order of the prepared data. §2 treats the packing of documents into sequences, and what the model receives when two documents share one. §3 asks how a loader can deliver the same batches after a restart on a different number of accelerators, and §4 what limits the speed of loading at scale.

marks what to remember. opens one of our own calculations. A blue line in the margin marks the running example.

Decide on the order of the data and on the loader before the main run, because they determine whether its results can be compared with those of other runs and reproduced.

## Background: sequences and batches

**In short.** Training reads sequences of a fixed number of tokens, gathered into a batch for each step. In Olmo 3 32B one step reads about 8.4 million tokens and takes about four seconds, so the data loader must deliver one batch within that time.

The later sections speak of tokens, sequences, and batches in a precise sense, and compare the loader with the duration of a training step. Readers who have trained a language model can continue with §1.

### Tokens, sequences, and batches

A token is one entry of the sequence that a model reads. For text, a tokeniser divides the bytes of a document into entries of a fixed list, the vocabulary, and replaces each by its number in that list, the token identifier (see Lecture 2.4 §2 and §3). Tokens that do not come from text, such as those of images, are treated in Lecture 3.5. The average number of bytes in a token of text, on a given corpus, is written $c$ and called *bytes per token*. After the last token of each document the preparation adds an *end token*, a special token that is reserved for this purpose. It tells the model that one document ends and another may begin.

Training reads *sequences* of a fixed length $s$, gathered into a global batch: all sequences whose gradients are combined in one optimisation step. The batch is divided among the data-parallel ranks, the processes that each hold a copy or a share of the model (see Lecture 1.1). A rank may process its share in several *micro-batches* and add up their gradients before the step (gradient accumulation). All ranks wait for one another at the end of each step, so a rank that waits for data delays every other.

The *data loader* is the program, normally running on the processors of the servers that hold the accelerators, that reads the prepared data, forms the batches, and hands each rank its share ahead of time (prefetching), so that loading overlaps with computation.

Olmo 3 32B was pretrained with sequences of 8,192 tokens and batches of 1,024 sequences [Olmo Team 2025 (Olmo 3), Table 35] on 5.5 trillion tokens. One step therefore reads about 8.4 million tokens. At the published speed of 1,960 tokens per second on each GPU [Olmo Team 2025 (Olmo 3), Section 3.2 Modeling and Architecture, ‘Training’], a step takes about four seconds on 1,024 GPUs. The report gives this speed for the end of the phase [Olmo Team 2025 (Olmo 3), Table 34], thus for 1,024 GPUs. At the same speed per GPU, a step on 512 GPUs would have taken about eight seconds. The run consists of about 656,000 steps.One step of Olmo 3 32B \| 1,024 sequences × 8,192 tokens = 8,388,608 tokens \| On 1,024 GPUs: 8,388,608 ÷ (1,024 × 1,960 tokens a second) = 4.2 s \| On 512 GPUs, if each is as fast (assumed): 8.4 s \| Steps of the run: 5.5 trillion ÷ 8,388,608 = about 656,000

Before examining a loader, calculate the tokens of one batch and the duration of one step. The loader must deliver the one within the other, on every rank and at every step.

## 1. Preparing and storing sequences

**In short.** The simplest loader draws random pieces from one long file of tokens. It suffices for a first experiment, but it leaves part of the corpus unread and keeps no record of what the model has read. In a large run, documents can be tokenised, packed, and put into their final order before training, so that the training job only reads. Alternatively they are stored once and transformed while the job runs. Preparation in advance is simple and repeatable, and for text the prepared copy is about as large as the uncompressed original. Every change of tokeniser, mixture, or sequence length then requires a new copy, and for video the prepared copy is tens of times larger. The order of the data must be shuffled thoroughly, which is done most cheaply by permuting an index rather than the data.

Between the documents of Lecture 2.3 and the batches of a training step lie several transformations: tokenisation (see Lecture 2.4), packing into sequences (§2), mixing of sources, and shuffling. Some of them are not one-to-one: splitting a document during tokenisation is 1-to-n [Böther et al. 2026, 2. Stateful n n -to- m m data loading pipelines], packing joins several documents into one sequence, and a filter removes samples entirely. Several also carry *state* from one sample to the next, since a packer keeps half-filled sequences while it reads on, and a shuffle holds back a buffer of samples [Böther et al. 2026, 2. Stateful n n -to- m m data loading pipelines].

### A simple loader

The least that a training job needs is one file. The documents are tokenised once and written one after another as a single row of identifiers, with an end token after each. A loader for this file can be written in a few lines:

``` text
for each sequence:
  start  = random position
  input  = s tokens from start
  target = s tokens from start+1
```

The *target* of a position is the token that the model should predict there, which is the next token of the file. The input and the target are therefore the same window of the file, moved by one token. nanoGPT, a small public training program, works in this way. In lines 114 to 131 of the version read here, it draws the starting positions at random from a file in which each identifier is an integer of 16 bits, or 2 bytes (karpathy/nanoGPT: train.py). This size suffices for a vocabulary of at most 65,536 entries. The file is not loaded into memory as a whole. The operating system reads only the parts that are used. Such a loader needs no shuffle, because every window is drawn at random, and it can run for any number of steps.

It has two weaknesses, which the rest of this section and §3 address. The first is that random windows do not cover the corpus evenly. Suppose that the loader has drawn as many tokens as the corpus of $D$ tokens holds, that is, $D/s$ windows. One window contains a given token with a probability of about $s/D$, so the token has been missed by all windows with probability

$$
\left(1 - \frac{s}{D}\right)^{D/s} \;\approx\; e^{-1} \;\approx\; 0.37.
$$

About 37% of the corpus has then not been read at all, and about 26% has been read at least twice.Random windows after one corpus length \| Number of windows: D ÷ s. Each contains a given token with probability s ÷ D \| Never read: e⁻¹ = 36.8% \| Read exactly once: also e⁻¹ = 36.8% \| Read twice or more: 100% − 36.8% − 36.8% = 26.4% \| Assumed: windows much shorter than the corpus \| For 5.5 trillion tokens: 0.368 × 5.5 trillion = 2.0 trillion never read The estimate is ours and holds when a window is much shorter than the corpus. For an experiment that reads a small corpus many times, the share that is never read soon becomes negligible. For a corpus of 5.5 trillion tokens that is to be read about once, 2.0 trillion tokens would have been collected and filtered without being used.

The second weakness is that the loader keeps no record. nanoGPT saves the weights, the state of the optimiser, and the number of the step [karpathy/nanoGPT: train.py, training loop] in a checkpoint, but, by our reading of the program, neither the windows drawn so far nor the state of the random numbers. On every start, each process begins its random numbers with a fixed seed that differs only by the number of the process [karpathy/nanoGPT: train.py, various inits, derived attributes, I/O setup]. A run that is stopped and resumed on the same number of processes therefore draws the windows of its beginning a second time, and a run on another number of processes also repeats windows of its beginning, but combines them into other batches and, with more processes, adds those of the new processes (our conclusion) (karpathy/nanoGPT: train.py).

Use random windows from one file for a first experiment, because this needs hardly any preparation. For a corpus that is to be read about once, use a loader that knows its position, since random windows leave more than a third of it unread, and nothing records which part.

### In advance or during training

In a large run, all transformations can be performed once, before training, and the result is stored. The team of Beam, a model of 2026 from the company Reflection, prepared its pretraining data in this way, as an unchangeable dataset of sequences of 16K tokens that already stand in the exact order of training [Team et al. 2026c, Section 2.2 Data, ‘Offline Materialization’], so that the training loop itself no longer samples, mixes, shuffles, or packs [Team et al. 2026c, Section 2.2 Data, ‘Offline Materialization’]. The team names the benefits: all runs and restarts read the data in the same order [Team et al. 2026c, Section 2.2 Data, ‘Offline Materialization’], and a separate job could verify the mixture and the quality of the shuffle while no accelerator time had yet been spent [Team et al. 2026c, Section 2.2 Data, ‘Offline Materialization’].

The alternative stores the documents once and transforms them during training, on the processors of the training servers. Its advocates point to the cost of preparation when the data change often: to produce a new copy of a corpus of petabytes after every change costs far too much storage and computation [Böther et al. 2026, 1. Introduction], and a research run reads through that copy exactly once [DatologyAI 2026, PyTorch blog post on Zephon, Why Zephon?]. For images and video the prepared copy is also much larger, because decoded pictures take far more space than compressed ones: in ByteDance’s production study, decoded video takes more than 40× the space [Chen et al. 2026 (OSDI), Section 5.3 Storage-Side Transformation Offload].

|                                                    | Prepared in advance                 | Transformed during training              |
|:---------------------------------------------------|:------------------------------------|:-----------------------------------------|
| Work in the training job                           | reading only                        | reading, decoding, tokenising, packing   |
| Repeating a run                                    | the same file is read again         | the loader must reproduce its state (§3) |
| A change of tokeniser, mixture, or sequence length | a new copy of the unread data       | a new setting                            |
| Size, text                                         | about that of the uncompressed text | the original                             |
| Size, decoded video                                | more than 40 times the original     | the original                             |

For text the prepared copy is small. A token identifier of a vocabulary of 100,000 entries needs more than 16 bits, since $2^{16} = 65{,}536$, so it is stored in 4 bytes. The 5.5 trillion pretraining tokens of Olmo 3 32B then take about 22 TB, and Beam’s 23.8 trillion, if stored in the same way, about 95 TB.Size of prepared data \| Olmo 3 32B: 5.5 trillion tokens × 4 bytes = 22 TB \| Beam: 23.8 trillion × 4 bytes = 95 TB Olmo 3 follows the first arrangement in part: its pretraining script reads token arrays prepared for its tokeniser [OLMo-core, Olmo 3 32B pretraining script, ¶7] and leaves the cutting into sequences of fixed length and the shuffle to the training job (our reading of the script).

Prepare text in advance when the tokeniser, mixture, and sequence length are fixed, because the copy is small and every restart reads the same data. Transform during training when these settings change between many experiments, or when decoded media would multiply the storage.

### The order of the data

Training assumes that consecutive batches are drawn from the whole mixture, not from one source or one long document at a time. The data must therefore be shuffled, and at the scale of trillions of tokens the shuffle itself is a design decision. A store can separate the order from the bytes: the samples are written once, an index records where each sample lies, and the order is a permutation of the index. ByteDance’s system allows a new global order to be produced in advance by permuting the index alone, while the stored data are neither touched nor rewritten [Chen et al. 2026 (OSDI), Section 5.1 Deterministic Dataloader].

A shuffle can be too weak, and two published runs show how this appears. The 32B run of Marin, an open project that trains language models, computed the position of each sample by a fixed stride through the data, because this is cheap and stateless [Marin 32B Retrospective¶, Phase 4: Midtraining Runs, ‘Shuffling anomaly’]. At about 190k steps the training loss shifted, whereas the validation loss stayed as it was [Marin 32B Retrospective¶, Phase 4: Midtraining Runs, ‘Shuffling anomaly’], and the team suspected a rather unlucky shuffle, which had filled batches with correlated data [Marin 32B Retrospective¶, Phase 4: Midtraining Runs, ‘Shuffling anomaly’]. When the team repeated the stretch with a stronger pseudo-random permutation, and also with cleaned mathematical data, the shift disappeared (Marin 32B Retrospective¶). The Hugging Face team saw a noisier loss after it changed the loader of SmolLM3, because the new loader took the sequences of each document one after the other [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#3—The Noisy Loss’], so that one long file could fill a whole batch. The team shuffled the prepared sequences in advance, with another seed for every epoch [Hugging Face, Smol Training Playbook, Long run (3.2M steps), ‘Mystery \#3—The Noisy Loss’]. Both are single observations without a controlled comparison.

An index of documents, samples, and order

Megatron Core, NVIDIA’s library for training large models, shows how small the information on the order can be. The tokens stand in one file, and a second file, the index, describes the documents and sequences in it [NVIDIA/Megatron-LM: megatron/core/datasets/readme.md, IndexedDataset], such as their lengths and their positions in bytes [NVIDIA/Megatron-LM: megatron/core/datasets/readme.md, IndexedDataset]. For training, the library builds three lists: one of documents, one of samples, and one for the shuffle [NVIDIA/Megatron-LM: megatron/core/datasets/readme.md, GPTDataset]. A *sample* here is one training sequence.

A small constructed example shows how they work together. Three documents A, B, and C have 7, 3, and 6 tokens, with their end tokens, and a sequence has 4.

- **The list of documents** gives a random order in which they are joined, for example B, C, A. The joined stream has 16 tokens.
- **The list of samples** states where each sequence begins in this stream, as a document and a position within it. Sequence 0 begins with B at position 0, sequence 1 with C at 1, sequence 2 with C at 5, and sequence 3 with A at 3.
- **The list of the order** is a random permutation of the sequences, for example 2, 0, 3, 1.

The first sequence of the run is thus number 2. It begins with the last token of C and ends before position 3 of A, so it holds one token of C and three of A.The sequences of the small example \| Lengths: A 7, B 3, C 6, together 16 tokens, or 4 sequences of 4 \| Sequence 0: B 0 to 2, C 0 \| Sequence 1: C 1 to 4 \| Sequence 2: C 5, A 0 to 2 \| Sequence 3: A 3 to 6 No token has been copied for this order.

The lists are small beside the data. For the 5.5 trillion tokens of the running example in sequences of 8,192, the list of the order has 671 million entries. At 4 bytes each it takes about 2.7 GB, against 22 TB for the tokens.Size of the list of the order \| 5.5 trillion ÷ 8,192 = 671 million sequences \| × 4 bytes = 2.7 GB \| Tokens: 5.5 trillion × 4 bytes = 22 TB Building the lists still takes time. The library’s documentation offers a program that prepares them before the job starts, because for large mixtures the work can take several minutes, in which one process computes and all GPUs are idle [NVIDIA/Megatron-LM: megatron/core/datasets/readme.md, Offline cache preparation].

Store the tokens once and keep the order in lists. Another seed, another number of epochs, or another sequence length then requires new lists, and not a new copy of the data, as it would if finished sequences were stored.

A store that separates order and data

ByteDance’s production system for multimodal training keeps three structures apart. Samples are written once into bins of 20 GB. Map files translate the identifier of a sample into an offset and a length within a bin, and in the production datasets about ten thousand such files take up some 0.7 TB [Chen et al. 2026 (OSDI), Section 5.1 Deterministic Dataloader]. Files for each epoch list the order in which identifiers are read. Because the order is fixed in advance in a global plan, the system shuffles over the whole dataset and still keeps a strictly fixed order across thousands of workers [Chen et al. 2026 (OSDI), Section 5.1 Deterministic Dataloader]. A fixed order has a second use, which §4 describes: the storage system can prepare the data of the next step before they are requested.

The order of data that are read more than once

A controlled experiment by Chai and Xiong examines how repetitions of the same data should be spaced. In models of 59 million to 511 million parameters, trained on one billion different tokens of web text, reading each shard several times in a row costs up to 0.46 bits per byte on held-out data, whereas the effect of shuffling is below 0.01 [Chai and Xiong 2026, Order, allocation and source at fixed counts, ‘Order’]. Repetitions should therefore be spaced, whereas the order of whole shards within an epoch hardly mattered. The experiment did not test batches of related sequences, the fault described above.

Data in another region

Prepared data must also be close to the accelerators. When GPUs stand in several regions, a job at Meta used to begin with a copy of its data set to the chosen region, and the researcher waited, for hours if the set was large [Meta 2026, AI storage blueprint, Maximizing Research Velocity]. Meta still regards such a copy as right for runs of weeks or months. For shorter jobs it fetches the data when needed, through a hierarchy of caches in which memory and flash of the GPU host are the first and second level [Meta 2026, AI storage blueprint, Maximizing Research Velocity], and the loader announces the data of the next few minutes [Meta 2026, AI storage blueprint, Maximizing Research Velocity] so that they can be brought closer in advance. Such announcements require that the loader know its order in advance, which is a further reason to fix the order separately from the bytes. The storage system itself is described in Lecture 5.5.

Shuffle at the level of the sequences that enter a batch, with a pseudo-random permutation of an index, and draw a new permutation for each epoch. Suspect the order of the data when the training loss changes while the validation loss does not.

## 2. Packing documents into sequences

**In short.** Training sequences have a fixed length, documents do not. One document per sequence can waste most of the computation on padding. Joining all documents and cutting the stream every few thousand tokens wastes nothing but cuts many documents in two. Best-fit packing assigns whole documents to the sequences in which they leave the least room, and cuts few documents at a small cost in padding. In one measured case a coding model returned slightly fewer answers without any change to the code when packing no longer cut its documents, and far fewer when documents longer than a sequence were also split in advance or removed. Where two documents share a sequence, the targets, the positions, the loss, and the attention at the border have to be decided. The evidence on an attention mask that separates the documents is mixed: two comparisons, one of them in further training on long sequences, found a gain on average, and four other tests in ordinary pretraining found hardly any effect.

A sequence of Olmo 3 holds 8,192 tokens, whereas most web documents are much shorter and a few are much longer. How documents fill sequences of one length affects three quantities: the computation spent on padding, the share of documents that the model sees only in parts, and what each token can attend to. The first two are weighed against each other when the packing method is chosen. The third is a separate decision, which the last two parts of this section treat.

### Three ways to fill a sequence

Three methods are in use. With *one document per sequence*, each document starts a new sequence and the remainder is filled with padding, which costs computation and contributes no gradient. With *concatenate and split*, all documents are joined into one stream, separated by an end-of-document token, and the stream is cut every $s$ tokens. There is no padding, but a document that straddles a cut is split, and its second part is trained on without its first. With *best-fit packing*, documents are placed, largest first, into the open sequence with the least remaining room that still holds them. Only documents longer than $s$ are cut, and the remaining room is padded.

**Worked example.** Three documents of 5,000, 4,000, and 3,000 tokens are packed into sequences of 8,192. Concatenate and split puts the first document and 3,192 tokens of the second into sequence 1, and the remaining 808 tokens of the second with the third into sequence 2: one document of three is cut. Best-fit packing places 5,000 first, opens a new sequence for 4,000, which does not fit beside it, and then places 3,000 beside 5,000, leaving 192 tokens of padding there. The sequence with 4,000 keeps 4,192 tokens of room for further documents, as the last sequence of the other method keeps 4,384. No document is cut. Figure 1 compares the three methods on 2,000 synthetic documents.

**Figure 1.** Packing 2,000 synthetic documents into sequences of 8,192 tokens. The rows show the first 16 sequences of the chosen method (grey: tokens of a document, ochre outline: a piece of a document that was cut, light magenta: padding). The bars compare padding and documents cut for all three methods. Best-fit packing fills 425 sequences with 3.9% padding and cuts 2.4% of the documents, exactly those longer than a sequence. Concatenate and split fills 409 sequences with 0.2% padding but cuts 18.4% of the documents, and one document per sequence needs 2,069 sequences, 80.3% of them padding. *Try:* enlarge the buffer of best-fit packing. Padding falls towards that of concatenate and split, while the share of cut documents stays at its minimum. *Simplified:* the lengths are drawn from a smooth distribution. Real corpora have more very long documents.

Olmo 3 uses two of the methods. In pretraining and mid-training it joins the documents and cuts them into sequences of fixed length, the usual method [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Document packing’]. For the extension of its context it changes to best-fit packing, by which fewer documents are cut and the added padding is negligible [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Document packing’], and reports a substantial improvement on long-context benchmarks [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Document packing’] compared with concatenate and split, without giving numbers in that passage.

Padding in the training of BERT

How much padding arises when every example has its own sequence depends on the lengths of the examples and on the kind of model. A published measurement exists for BERT, an earlier model in which every token attends to all others of its sequence, the later ones included. Krell et al. found that in its pretraining on Wikipedia half of all tokens were padding at a sequence length of 512 [Krell et al. 2021, Section 1 Introduction]. At this length, packing several examples into one sequence in the training of BERT large doubled the throughput without a change in convergence [Krell et al. 2021, Section 1 Introduction], after the positions, the attention mask, and the loss had been adapted.

These shares do not carry over to the pretraining of the models of this lecture. In a model whose tokens attend only to earlier ones, a sequence can be cut at any token without an effect on the tokens before the cut. The authors remark that this makes the packing problem trivial [Krell et al. 2021, Appendix C Related work] as far as padding is concerned, and that is why concatenate and split could become the usual method (our inference). What remains is the harm to the document that was cut.

Do not transfer a published share of padding to another model. Calculate it from the lengths of your own documents, the sequence length, and the packing method.

Report padding and the share of cut documents together, because each method reduces one at the expense of the other. Concatenate and split minimises padding, and best-fit packing cuts only documents longer than a sequence.

### When cut documents matter

A cut document is trained on as two shorter examples, and the second lacks the context of the first. For short documents this matters little, whereas for long ones it changes what the model learns. Alibaba’s team measured the effect in the mid-training of Qwen3-Coder-Next, a model of 80 billion parameters with 3 billion active, on 73 billion tokens, scoring the model by the patches, or changes to the code, that it wrote for real faults in software (Cao et al. 2026 (Qwen3-Coder-Next)). With concatenate and split, 30.2% of documents were cut and 38.94% of patches left empty [Cao et al. 2026 (Qwen3-Coder-Next), Table 13]. Best-fit packing cut none by the team’s count, which leaves open what became of documents longer than a sequence, and left 36.26% empty [Cao et al. 2026 (Qwen3-Coder-Next), Table 13]. Splitting the documents longer than a sequence before packing lowered the share to 25.01% [Cao et al. 2026 (Qwen3-Coder-Next), Table 13], and removing them to 24.34% [Cao et al. 2026 (Qwen3-Coder-Next), Table 13]. The authors give a reason that applies to agents: the tools and the format for calling them are usually defined only in the opening part of a trajectory [Cao et al. 2026 (Qwen3-Coder-Next), A.3 Detailed Implementation on Best-Fit-Packing], so a cut trajectory loses them. Most of the gain thus came from the treatment of very long documents rather than from packing as such (our reading), and each row is a single run.

Beam and DeepSeek-V4.1 also use best-fit packing, the former for mid-training and the latter for its whole pretraining corpus, without a comparison in numbers (Team et al. 2026c) (DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress).

Long documents and periodic dips in the loss

Concatenate and split has two further hazards with long documents. A document much longer than $s$ fills several neighbouring sequences, and may dominate a number of successive batches, which shows in large runs as regular dips of the loss and peaks of the gradient norm [Team et al. 2026c, Section 2.2 Data, ‘Packing’]. When data are read more than once, fixed cuts also show the model the same windows in every epoch. Beam’s team therefore cuts long documents at boundaries that are drawn anew, but repeatably, for each epoch [Team et al. 2026c, Section 2.2 Data, ‘Packing’] and disperses the pieces by a global shuffle before packing. In matched comparisons on smaller models it saw smoother curves of the gradient norm, a loss that varied less, and a slight gain in compute efficiency [Team et al. 2026c, Section 2.2 Data, ‘Packing’], without figures. JetBrains reports periodic dips in the loss of Mellum 2 from a related cause: identical pieces of long documents, sorted by a hash, landed at the same offset in each of 16 shards, so that the loss dipped slightly at 16 regular points in each phase [Kojic et al. 2026 (Mellum2), Section 3.6 Training Stability], which the team judged harmless.

Keep long documents whole, or cut them at new places in each epoch and shuffle the pieces, when long context or multi-step tasks matter. Expect the gain to be largest for documents whose beginning defines what follows.

### Inputs, targets, and masks

A model does not receive documents, whatever the packing method. For text, it receives a row of token identifiers, and with it three further rows of the same length: the target of each position, its position number, and a mark that states whether its prediction counts in the loss. An attention mask can be added. As long as a sequence holds a single document, all of these follow from the row of identifiers. When two documents share a sequence, each of them needs a decision at the border.

**Worked example.** Two short constructed documents are packed into a sequence of 10 tokens. The first consists of the words ” reader reloads” and the second of the word ” loader”, each with its leading space. The small tokeniser of Lecture 2.4 §2 divides the first into six tokens, ” read”, “er”, ” “,”re”, “load”, and “s”, and the second into two, ” load” and “er”. With an end token after each, the documents have 7 and 3 tokens and fill the sequence. Figure 2 shows the rows that the model receives.

**Figure 2.** Two documents of 7 and 3 tokens in one sequence, kept apart by the rule explained below. The border between them appears in four places. The end token of the first document has no target, because the next token belongs to another document. The positions begin again at 0. The last position of each document does not count in the loss. In the attention, the tokens of the second document see only their own document, so 34 pairs of positions are compared instead of 55. *Try:* let the model ignore the border, and look for the four places at which the second document is joined to the first. *Simplified:* real sequences hold thousands of tokens. A space at the beginning of a token is drawn as “␣”.

- **Target.** The output at each position is trained to predict the token at the next position. At the end token of the first document, the next token is the first token of the second. The first document contains no information about it, because the two were joined by chance.
- **Loss.** If the first token of a new document counts as a target, the model has to predict at the end of one document how the next begins [Ma and Zhang 2026, Section 7 Packing and Document Boundaries, ‘Loss in packed mode’]. For this reason the authors of a method for very long sequences leave this target out of the loss (Ma and Zhang 2026). The team of Beam follows the same rule without stating a reason: it excludes the first token of each new document from the loss [Team et al. 2026c, Section 2.2 Data, ‘Packing’]. In the example, neither of the two end tokens then has a target that counts, and 8 of the 10 positions are trained. Under this rule the end tokens themselves remain targets, so the model is taught where a document ends. The rule is not a general one. The simple loader of §1 trains on every position, whereas the team of Apertus, a family of open models, leaves the end tokens out of the loss [Apertus team 2025, Section 2.1 Model Architecture]. Its report does not say whether this means the end token as a target or the position at which it is the input, which would be Beam’s rule. The loss mask of a conversation, which separates questions from answers, follows other rules (see Lecture 6.0 §1).
- **Position.** The position number tells the model where a token stands. If the count begins again with every document, the first has the positions 0 to 6 and the second 0 to 2. If it does not, the second document begins at position 7, although nothing of its own precedes it.
- **Attention.** If every token attends to itself and to all earlier tokens, a sequence of $n$ tokens has $n(n+1)/2$ pairs of positions, here 55. If the attention stays within each document, 28 pairs remain in the first and 6 in the second, together 34, or 62%.Pairs of positions in the small example \| One sequence of 10 tokens: 10 × 11 ÷ 2 = 55 \| Documents of 7 and 3 tokens: 7 × 8 ÷ 2 + 3 × 4 ÷ 2 = 28 + 6 = 34 \| 34 ÷ 55 = 62% \| Positions that count in the loss, without the last one of each document: 10 − 2 = 8

The four decisions are connected. If the positions begin again but the attention is not restricted, two tokens that see each other can have the same position number. If the attention is restricted and the model encodes positions by rotation, only the distance between two tokens matters (see Lecture 3.1 §4), so counting on across the border makes no difference to the result (our inference).

A fault in any of these rows usually raises no error message. The model trains, and the loss decreases. The rows of a real packed sequence should therefore be printed once for a border between two documents, and compared with the intended rule.

Check the positions at the border between two documents in one real batch before a run. No target, position number, or attention may cross the border unless that is intended.

### Attention across documents

Of the four decisions, the one on attention has been examined most often in the texts read here. In a packed sequence, a token can attend to the tokens of an unrelated earlier document unless an attention mask forbids it. A *document mask* restricts attention to the token’s own document.

Recent reports differ in when they use it. DeepSeek-V4 states that it masks attention between samples in pretraining, which DeepSeek-V3 did not [DeepSeek-AI et al. 2026a, Section 4.1 Data Construction], and Beam masks as well and restarts the positions with every document [Team et al. 2026c, Section 2.2 Data, ‘Packing’]. The report on Olmo 3 mentions the mask only for the extension of the context, where the model confines attention to tokens of the same original document [Olmo Team 2025 (Olmo 3), Section 3.6 Stage 3: Long-context Extension, ‘Intra-document masking’]. Whether the mask improves the model has been examined in several settings, with different results.

**Small models with a gain.** Zhao et al. trained models of 1.3 billion parameters [Zhao et al. 2024, Section 3.1 Settings, ‘Pre-Training Models’] on 150 billion tokens [Zhao et al. 2024, Section 3.1 Settings, ‘Pre-Training Corpora’], in sequences of 2,048 and of 8,192 tokens. They compared the mask with sequences of randomly chosen documents without one. The authors measured the perplexity, which is low when the model assigns a high probability to the text that follows. On held-out documents its average fell with the mask from 9.2 [Zhao et al. 2024, Table 1] to 8.4 [Zhao et al. 2024, Table 1] at the shorter length, and from 9.1 [Zhao et al. 2024, Table 1] to 8.1 [Zhao et al. 2024, Table 1] at the longer one. The held-out documents were each treated alone [Zhao et al. 2024, Section 3.2 Results], which is also the situation in which the model with the mask was trained (our remark). On questions answered without a supporting text, the share of exact answers rose from 10.3% [Zhao et al. 2024, Table 3] to 11.6% [Zhao et al. 2024, Table 3] at the shorter length and from 8.0% [Zhao et al. 2024, Table 3] to 11.0% [Zhao et al. 2024, Table 3] at the longer one, as averages over two sets of questions. We found no repeated training runs in the paper (Zhao et al. 2024).

**Tests without a clear gain.** Four other teams found hardly any effect in ordinary pretraining.

- The team of Apertus trained a model of 1.5 billion parameters on 100 billion tokens. The training loss was 2.037 without the mask [Apertus team 2025, Table 3] and 2.037 with it [Apertus team 2025, Table 3]. The team nevertheless adopted the mask [Apertus team 2025, Section 2.1 Model Architecture] for its models.
- In nanochat, a small public project that trains whole chat models, a model with 16 layers reached a held-out loss of 0.85427 bits per byte without the mask and 0.85407 with it [nanochat, experiment log, Final Results (d16)], a difference that the log calls almost noise [nanochat, experiment log, Final Results (d16)]. The mask was not adopted. The log adds that every row of its loader already begins at the start of a document, which brings the main benefit [nanochat, experiment log, Conclusion].
- The team of SmolLM3 tested the mask on a model of one billion parameters [Hugging Face, Smol Training Playbook, Architecture Choices, ‘Attention’] and saw no clear change on tasks with short texts, apart from a small gain on one of them [Hugging Face, Smol Training Playbook, Architecture Choices, ‘Attention’].
- The DCLM study, which used sequences of 2,048 tokens, mentions early experiments in which the mask had little effect on the later tests [Li et al. 2024a, Appendix F Training details, ‘Architecture details’], without numbers or the size of the model.

These teams measured other quantities than Zhao et al., so the results cannot be compared number by number. In particular, equal losses in training, as at Apertus, do not show equal quality, because the model without the mask may use the earlier documents to lower its loss (our remark).

**A model of 8 billion parameters, trained further on long sequences.** The authors of ProLong made a single comparison. They continued the training of Llama 3 8B for 5 billion tokens in sequences of 64K tokens [Gao et al. 2024a, A.4 The ablation setting], with and without the mask. The mask raised the average on six tasks with long texts from 53.6 to 54.6, and the average on tasks with short texts from 64.9 to 65.5 [Gao et al. 2024a, Table 20], although three of the six long tasks became worse. The higher average on long texts comes from one task, the re-ranking of documents, which rose from 20.4 to 29.4. The average of the other five fell slightly, from 60.2 to 59.7.Long tasks of ProLong without re-ranking \| Without the mask: (97.4 + 53.6 + 76.6 + 37.2 + 36.3) ÷ 5 = 60.2 \| With the mask: (96.0 + 54.9 + 73.9 + 35.7 + 37.9) ÷ 5 = 59.7 The scores on long texts were taken after a fine-tuning on instructions [Gao et al. 2024a, Section 2.2 Evaluating after supervised fine-tuning], those on short texts before it [Gao et al. 2024a, Section 2.3 Checking that short-context performance is preserved].

**Llama 3.** The team of Llama 3, whose largest models are far larger, found that the mask made little difference in ordinary pretraining but is important when pretraining is continued on very long sequences [Grattafiori et al. 2024, Section 3.2 Model Architecture], without giving numbers or the size of the model on which this was observed. Lecture 6.1 §2 treats the training on long documents.

These results do not have to contradict each other, since the models, the corpora, and the tests differ. The size of the model alone does not explain them, because models of 1 to 1.5 billion parameters stand on both sides. Zhao et al. themselves point out that the result may be another for larger models [Zhao et al. 2024, Limitations, ‘Scaling The Size of Language Models’]. Taken together, the evidence does not support a rule for ordinary pretraining. For training on very long sequences it speaks for the mask, but it rests on one statement without numbers and on one comparison in which the higher average on long texts comes from a single task.

**The cost in time.** The work of attention grows with the square of the length attended over. In the best-fit sequence of the first worked example, the mask allows attention within the block of 5,000 tokens and within the block of 3,000, and nowhere between them. The number of pairs falls to about half of that in an unmasked sequence.Attention work with a mask \| Pairs of positions: 5,000 × 5,001 ÷ 2 + 3,000 × 3,001 ÷ 2 = 17 million \| Without a mask, padding left out: 8,000 × 8,001 ÷ 2 = 32 million \| 17 ÷ 32 = 53% This need not save time. In the implementation of Zhao et al., the speed of training was 4% lower with the mask [Zhao et al. 2024, Appendix A Implementation of Intra-Document Masking], on 128 A100 GPUs. If the mask is instead given as a matrix of permitted pairs, the efficiency falls by 32% in the library xFormers and by 52% in standard PyTorch [Zhao et al. 2024, Appendix A Implementation of Intra-Document Masking], compared with training without the mask in FlashAttention2 [Zhao et al. 2024, Appendix A Implementation of Intra-Document Masking]. These two figures therefore contain the change of program as well as the mask (our reading). The authors of ProLong computed the attention for each document separately, which requires fewer operations. On eight GPUs, however, this raised the throughput by only 0.4% [Gao et al. 2024a, Table 15]: the gain was negligible, because GPUs with short documents had to wait for those with long ones [Gao et al. 2024a, A.3 Implementation details, ‘Attention and batching’]. When the sequences were distributed so that the GPUs had similar work, the gain rose to 11.7% [Gao et al. 2024a, Table 15], but it became smaller on more GPUs [Gao et al. 2024a, A.3 Implementation details, ‘Attention and batching’]. The team of SmolLM3 nevertheless adopted the mask for its whole run, because it speeds up the training on long sequences [Hugging Face, Smol Training Playbook, Architecture Choices, ‘Attention’].

Related files side by side

Packing usually treats documents as independent. For code this discards information, because a file uses functions that other files define. For Beam 2.0, Reflection placed the code files of one project next to each other in training, in an order that follows their dependencies [Reflection 2026, Beam 2.0 post, Improving coding and multilingual data], so that a definition can be read before its use, provided that the mask permits attention across the files, on which the post is silent (our reading). The post reports better results on internal tests without numbers and without separating this ordering from other changes (Reflection 2026, Beam 2.0 post).

State whether a run masks attention between documents. Do not assume a gain in ordinary pretraining, because tests on small models disagree. Test the mask above all when training continues on very long sequences, and measure its effect on the speed of the run as well.

## 3. Repeatable batches

**In short.** Large jobs fail and restart, often on a different number of machines, and experiments are prepared on fewer machines than the final run. In both cases the model should receive the same batches in the same order, or two runs that ought to agree will differ. For prepared sequences this is straightforward, because the position in the data is a number. A loader that packs during training holds half-filled sequences in memory, and how they fill depends on how the work was divided. The remedy is a fixed number of independent streams, called lanes, whose output does not depend on how many machines read them.

Lectures 1.4 and 2.1 compare runs that differ in one setting and attribute the difference in their scores to that setting. The comparison presupposes that everything else was equal, the data and their order included.

### Why the order must be repeatable

Three tasks depend on reproducing the sequence of batches. Experiments must be comparable, and the training loss, by which ablations are usually judged, reacts when the order of the data changes [Böther et al. 2026, 1. Introduction]. Faults must be traced to their data: after a spike in the loss, engineers have to be able to look at the samples that caused it [Böther et al. 2026, 1. Introduction]. And runs planned for many GPUs are usually prepared on fewer, where gradient accumulation reproduces the intended global batch size [Böther et al. 2026, 1. Introduction]. Failures add a fourth: a job that resumes on fewer healthy machines changes its number of data-parallel ranks. Böther et al. call the required property *elastic determinism*, a term of the loader Mosaic Streaming: a sequence of global batches that stays the same also when the number of data-parallel ranks changes, provided that the global batch size does not [Böther et al. 2026, 3. Requirements overview].

How much the property matters was measured on a model small enough to train repeatedly. The authors trained a model of 1B parameters on 20B tokens [Böther et al. 2026, 8.3. Elastic determinism] on 8, 16, 32, and 64 GPUs, with two seeds, and evaluated each on two suites of tasks: Core v1, the average of the DCLM study (see Lecture 2.1), and the suite of the FineWeb study. The spread is the largest difference in score between the four sizes, averaged over the two seeds. It is compared with a reference level, the size of difference that such studies of data curation regard as small. For Core v1, differences within 0.2 points count as comparable [Böther et al. 2026, 8.3. Elastic determinism], and for FineWeb the level is about 0.15, the smallest gain of a selected filter that the authors could reconstruct from published results [Böther et al. 2026, 8.3. Elastic determinism]. When elastic determinism is missing, the spread is 0.922 percentage points on Core v1 and 0.555 on FineWeb, roughly four times the reference level [Böther et al. 2026, 8.3. Elastic determinism]. With elastic determinism the spreads fell to 0.061 and 0.007 percentage points (Böther et al. 2026).

Require repeatable batches for every run that will be compared with another, because without them a difference may come from the number of GPUs rather than from the change under test.

### Position and state

Whether a loader can repeat its batches depends on what defines its position in the data. If each sample yields one output, the position is the number of a sample, and a restart only looks up the last one read [Böther et al. 2026, 1. Introduction], whereas in a pipeline that packs or shuffles during training the position is spread over half-filled sequences and buffers. Böther et al. draw the line as follows: a pipeline is *indexable* if the source records behind its output at step $t$ can be found from $t$ alone, without processing the input that came before [Böther et al. 2026, 2. Stateful n n -to- m m data loading pipelines]. In a pipeline that is not indexable, every change in how state builds up, for example through the number of workers, the backend, or the shape of the cluster, alters the output without notice [Böther et al. 2026, 2. Stateful n n -to- m m data loading pipelines].

The simple loader of §1 is not indexable as it stands, because its next window depends on all random numbers drawn before. It would become so if the windows of a whole batch were drawn from a random number generator that starts anew at each step from the seed and the step number, and were divided among the GPUs only afterwards (our remark).

The pretraining of Olmo 3 32B divides prepared token arrays into sequences of fixed length and reads these in an order drawn from a fixed seed, seed=34521 [OLMo-core, Olmo 3 32B pretraining script, ¶8] in its published script. Such a loader is indexable: the sequences of step $n$ follow from $n$ and the seed, without the steps before it. The change from 512 to 1,024 GPUs therefore need not change the batches, since only the division of each batch among the GPUs changes. Each GPU processes one sequence at a time [OLMo-core, Olmo 3 32B pretraining script, ¶9], so on 512 GPUs it accumulates two sequences for each step and on 1,024 it takes one. The saved configurations of the run and the code of the loader indicate that both sizes read the same batches (box below). This conclusion rests on the version of the code held for this lecture, which may be later than the one used for the run.

Evidence for identical batches on 512 and 1,024 GPUs

Two kinds of published record indicate that the change of size left the batches of Olmo 3 32B unchanged. The first is the configuration saved with the checkpoints. At step 1,000 it names 64 servers of eight GPUs [Ai2, Olmo 3 32B, configuration at step 1,000, ¶2], at step 656,000 128 servers [Ai2, Olmo 3 32B, configuration at step 656,000, ¶2], and both give a batch of 8,388,608 tokens and the same seed [Ai2, Olmo 3 32B, configuration at step 1,000, ¶5]. The second is the code of the loader. It shuffles all sequences from the seed and the epoch [OLMo-core, data loader code, ¶78], divides this order into global batches, and only then distributes each batch among the ranks [OLMo-core, data loader code, ¶92]. The number of GPUs therefore does not affect which sequences form a batch. This is our reading of the code.

Ask whether a loader can compute the batch of step $n$ without the steps before it. If it can, a restart on another number of GPUs is safe. If it cannot, the loader needs a further mechanism, such as lanes.

### Lanes

Zephon, a loader that packs during training, fixes the unit of repetition independently of the hardware. The user divides the global stream into a fixed number of lanes, each of which yields its own part of the data, repeatably and without overlap [Böther et al. 2026, 4.2. Component overview]. Each lane has its own input and its own half-filled sequences, and each rank processes some of the lanes. If $n_{\mathrm{lane}}$ lanes serve a global batch of $b_{\mathrm{glob}}$ sequences, each lane contributes $q = b_{\mathrm{glob}}/n_{\mathrm{lane}}$ sequences to every step, and every step moves each lane forward by exactly this number [Böther et al. 2026, 6.2. Elastic determinism]. A batch is thus composed of the next $q$ sequences of every lane, whichever rank produced them, and another value of $p$ only moves the place where each part is computed [Böther et al. 2026, 6.2. Elastic determinism], where $p$ is the number of data-parallel ranks.

The guarantee has two conditions: every rank must own the same number of lanes, so $p$ divides $n_{\mathrm{lane}}$, and every lane must contribute whole micro-batches, so the micro-batch $b$ divides $q$. Only the data-parallel ranks count, since tensor, pipeline, and context parallelism don’t [DatologyAI 2026, Zephon README, Checkpointing and Elastic Resume].

Suppose the run of Olmo 3 32B had used a loader with 1,024 lanes. Each lane would then contribute one sequence to each step. On 512 GPUs each GPU would own two lanes, on 1,024 GPUs one, and both runs would read the same batches. A restart on 768 GPUs would not be covered, because 768 does not divide 1,024.Lanes for the two sizes of the run \| 1,024 sequences ÷ 1,024 lanes = 1 sequence from each lane in each step \| On 512 GPUs: 1,024 ÷ 512 = 2 lanes for each GPU, processed one after the other \| On 1,024 GPUs: 1 lane for each GPU \| On 768 GPUs: 1,024 ÷ 768 = 1.33, not a whole number Figure 3 shows the principle with eight lanes.

**Figure 3.** Eight lanes on a varying number of GPUs, with a global batch of 16 sequences, two from each lane, packed from synthetic documents into sequences of 8,192 tokens. Top: the lanes that each GPU owns. Middle: the global batch of step $n$, two sequences from each lane in the order of the lanes. Bottom: whether the batch equals that of the original run on 8 GPUs, for the loader with lanes and for a loader in which each GPU packs its own documents. On 4 GPUs the loader with lanes delivers the same batch as on 8, whereas the other delivers a different one, because which documents share a sequence depends on the number of GPUs. *Try:* 3 GPUs, which do not divide 8 lanes.

Resetting the packer, and the cost of the guarantees

Restarting a lane from a checkpoint raises a difficulty. A packer’s output depends on everything it has seen, and two packers that begin in different states may remain different for ever, although they receive the same input from then on [Böther et al. 2026, 7.3. Eviction]. Zephon therefore resets the state at fixed intervals by placing a signal to flush after every $K$ chunks of a lane [Böther et al. 2026, 7.3. Eviction]: each flush sentinel empties all half-filled sequences, and a restart begins at such a point from an empty packer. A checkpoint then records only which inputs were in progress, not the contents of the packer (Böther et al. 2026).

The guarantees reduce throughput. Against a pipeline that can neither order its output nor checkpoint, the guarantees thus cost 16%/22% [Böther et al. 2026, 8.1. Throughput, ‘8.1.1. Fetch-and-batch’] of throughput for text and for a vision-language model. The flushes added little padding in a test on data for a vision-language model: even when the packer was emptied after every chunk of 1,024 records, the most frequent setting tested, the share of wasted tokens rose by less than 0.37 percentage points [Böther et al. 2026, 8.2. Checkpointing analysis]. All these figures come from the authors of the loader.

Choose the number of lanes as a common multiple of every number of data-parallel ranks at which the run may continue, and keep data, tokeniser, seed, mixture, sequence length, and batch size fixed, because any of them changes the batches.

### What the guarantee does not cover

The guarantee ends at the batch. Two runs with the same global batches can still differ in the exact bits of their losses and weights [Böther et al. 2026, 6.2. Elastic determinism], because a different number of ranks adds the gradients in a different order, and floating-point addition depends on the order. Identical bits additionally require kernels whose results do not depend on the size of the batch, which Lecture 1.4 discusses together with their cost.

Expect small differences in the loss even with identical batches, and attribute them to the order of additions before suspecting the data.

## 4. Loading at scale

**In short.** For text, the loader of a large run needs to deliver only a few megabytes a second, which a server’s processors manage easily. For images and video, decoding can take longer than a training step, and since all servers wait for the slowest, a rare large sample delays thousands of GPUs. One production study estimated the loss at over ten thousand GPU-hours a day, and reduced the stalls by planning the order in advance and decoding on spare processors of the storage system.

Whether a loader delivers its batches in time is a question of throughput, which depends on the kind of data and on the number of servers that must finish together.

### The required throughput of a loader

The required throughput follows from the speed of training. A job that trains on $r$ tokens a second needs $r$ token identifiers a second, of 4 bytes each when they are prepared in advance (§1), or about $r \cdot c$ bytes of raw text when it tokenises during training.

Olmo 3 32B trains on about two million tokens a second on 1,024 GPUs. Its loaders must therefore deliver about 8 MB of token identifiers a second in total, or about 63 KB a second for each server of eight GPUs: in one step of four seconds, about 260 KB per server.What the loaders of Olmo 3 32B must deliver \| All GPUs: 1,024 × 1,960 = 2.0 million tokens a second, × 4 bytes = 8 MB a second \| One server with 8 GPUs: 8 × 1,960 × 4 bytes = 63 KB a second \| In one step: 8 × 8,192 × 4 bytes = 262 KB \| As raw text at 4.4 bytes for each token: 8 × 1,960 × 4.4 = 69 KB a second Reading this from local disks or from a shared store, and tokenising it if needed, occupies a small part of a server’s processors.

ByteDance’s production study confirms this: with text alone, reading and light tokenisation are done well before each step begins, so that the computation on the GPUs hides them [Chen et al. 2026 (OSDI), Section 5 MM-L TransformationWall]. A loader for text fails less often by being too slow on average than by faults that appear only at full scale. The throughput of SmolLM3, for example, dropped soon after its launch, first because a shared store moved training data to a slower tier and then because the loader built one index for all steps, whose size grew with the planned length of the run (Hugging Face, Smol Training Playbook). Lecture 1.5 §5 describes how these causes were identified.

Estimate the loader’s required throughput as tokens a second times bytes per token, for each server. For text it is small, so a slow text loader points to a fault, such as an oversized index or a store that moves data, rather than to insufficient processors.

### Images and video

For images and video, the estimate changes. A picture must be decoded and resized before it becomes tokens, and these steps cost far more processor time than reading. In the ByteDance study, 94.4% of the loading time, 5.05 of 5.35 s, was spent on transforming the samples, whereas reading them took only 13.6 ms on average [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls]. The study concludes that the processors of the training servers cannot supply data as fast as the GPUs consume them [Chen et al. 2026 (OSDI), Section 1 Introduction] for multimodal training, so that loading becomes the main cause of stalls [Chen et al. 2026 (OSDI), Section 5 MM-L TransformationWall].

When reading pictures becomes the limit

The report on DeepSeek-V4.1-Flash states a condition for reading alone. If a token of the training data stands for $\rho$ raw bytes and costs $C$ operations, and $B_{\mathrm{IO}}$ and $B_{\mathrm{GPU}}$ are the rates of the file system and of the GPUs, then, if each image is read only once, loading stays hidden behind computing as long as [DeepSeek-AI et al. 2026b, Section 3.1 Training Infrastructure, ‘Long-Sequence Multimodal Training Optimization’] $\rho / B_{\mathrm{IO}} < C / B_{\mathrm{GPU}}$, a condition that depends neither on the length of the sequence nor on the size of the cluster [DeepSeek-AI et al. 2026b, Section 3.1 Training Infrastructure, ‘Long-Sequence Multimodal Training Optimization’]. Its independence of the cluster requires a file system whose speed grows with the number of GPUs (our reading).

For an example, take the screenshot of Lecture 3.5 §2, 1,920 × 1,080 pixels that become 2,691 tokens in Qwen2.5-VL 72B, stored as a file of 1 MB (an assumed size), and suppose that all training tokens come from such pictures, so that $\rho$ is about 370 bytes per token against about 4 for text. With a language model of 70.2 billion parameters, an image encoder of 0.634 billion that processes four patches for each token, and a GPU that sustains 400 TFLOP/s (an assumed rate), one GPU reads about 0.34 MB a second. With a language model of one billion parameters behind the same encoder it reads about 7 MB a second, and 1,000 such GPUs read 7 GB a second.Bytes for pictures \| 1 MB ÷ 2,691 tokens = 372 bytes for each token \| Operations for each token: 6 × (70.2 + 4 × 0.634) billion = 436 billion \| 400 TFLOP/s ÷ 436 billion = 917 tokens a second, × 372 bytes = 0.34 MB a second for each GPU \| With 1 billion parameters: 6 × (1 + 4 × 0.634) billion = 21.2 billion, or 19,000 tokens and 7 MB a second \| On 1,000 GPUs: 7 GB a second This agrees with the report’s remark that storage limits only small models that need few operations for each token, such as those of ablations [DeepSeek-AI et al. 2026b, Section 3.1 Training Infrastructure, ‘Long-Sequence Multimodal Training Optimization’]: the small experiments that prepare a run can be the ones that wait for data.

For media, measure the time of decoding and resizing on the training servers, not only the time of reading, and check whether it fits within a step.

### The slowest server

In synchronous training every rank waits for the slowest at the end of each step, so the time of a step is set by the slowest server and not by the average. With media, the slowest server, the straggler, is often the one that received an unusually large sample. In one sampled step of the ByteDance study, loading took 5.35 s on average and 42.72 s on the slowest server [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls], because a server with a sample of 161.9 MB needed 41.5 s to transform it [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls] while the others processed about 20 MB. The authors attribute the variation to the varying length of the samples in multimodal datasets, and not to a passing problem of the storage [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls]. For the execution of a whole step, as distinct from the loading of its data, they report a difference between servers of up to five seconds, which causes a loss of more than 10,000 GPU-hours every day [Chen et al. 2026 (OSDI), Section 5.2 Transformation Stalls].

A simple calculation shows why a rare event becomes frequent at scale. If each of $n_{\mathrm{host}}$ servers independently draws a slow batch with probability $\pi$ in a step, a step waits for at least one slow server with probability

$$
\Pr[\text{wait}] \;=\; 1 - (1 - \pi)^{n_{\mathrm{host}}}.
$$

With $\pi = 0.001$, one batch in a thousand (an assumed value), 128 servers, the size of the running example, wait in about 12% of steps, and 2,000 servers in 86%.Steps that wait for a slow server \| 128 servers: 1 − 0.999¹²⁸ = 12% \| 2,000 servers: 1 − 0.999²⁰⁰⁰ = 86% \| Mean delay at 2,000 servers, if a slow batch costs 5 s: 0.86 × 5 s = 4.3 s for each step Figure 4 plots the relation. The formula ignores the loader’s queue of prepared batches, which hides short delays, so it gives an upper bound.

**Figure 4.** The share of training steps that wait for at least one slow server, against the number of servers, when each server draws a slow batch with a probability of one in a thousand in each step. At 128 servers about 12% of steps wait, at 2,000 servers 86%. A probability ten times smaller moves the curve ten times further to the right. *Try:* change the probability of a slow batch. *Simplified:* servers are assumed independent, and the queue of prepared batches, which hides short delays, is ignored.

Size the loader for the slowest server, not for the average. A delay that strikes one server in a thousand in a step strikes most steps of a job on a few thousand servers.

### Finding and removing a loading bottleneck

The counters of an accelerator show only that it was idle, not why (see Lecture 1.4). A bottleneck in loading is therefore found by separating the loader from the rest of the step. The first test measures, for every rank and step, how long the training loop waited for its batch. The second replaces the loader by synthetic batches held in memory: if the step becomes faster, the loader limits it.

The remedies follow from the cause. If the average rate is too low, more loader processes or a deeper queue of prepared batches help. If single samples are slow, the tail of the distribution of loading times must be shortened. The ByteDance system shortened it in two ways. Its order is planned in advance (§1), so the storage system can foresee which data will be requested [Chen et al. 2026 (OSDI), Section 5.3 Storage-Side Transformation Offload] and prepare the data of the next step while the current one is computed. And it moves decoding to storage servers, whose processors are often only 20 to 30% busy, because they wait for input and output [Chen et al. 2026 (OSDI), Section 5.3 Storage-Side Transformation Offload]. The study reports the effect as P99 latency, the time within which 99 of 100 loads finish: this latency fell by 85.7% [Chen et al. 2026 (OSDI), Section 5.4 Evaluation], the stall time caused by slow transformation fell by 63.2%, and model FLOP utilisation rose by 10.8% relative to its previous value. The method presupposes that the storage servers have computing capacity to spare [Chen et al. 2026 (OSDI), Section 5.5 Future Directions]. Where that is missing, the batches can be composed so that the cost of transformation is spread evenly over the servers [Chen et al. 2026 (OSDI), Section 5.5 Future Directions], which lowers $\pi$ in the formula above.

Decoding services, caches, and the state of a loader

Three reports of 2026 describe other ways to hide the cost of decoding. All numbers are the authors’ own. Kwai built an I/O service that runs apart from training, hands over its data asynchronously, and grows by the addition of servers [Kwai Keye Team 2026, Section 5.1 Pre-Training Systems, ‘5.1.1 ViT–LM Heterogeneous Parallelism and Load Balanc…] for video. DataHelix decides where to decode each sample before any pixel is read, and on one server with eight accelerators reached 2.72× the throughput of loaders run separately by each rank, and 1.82× that of a pool of Ray actors, all on the same CPU budget [Li et al. 2026 (DataHelix), 1. Introduction], as geometric means over 11 workloads with video and other media. The second ratio is the fairer comparison (Li et al. 2026 (DataHelix)). In the pretraining of Mistral Large 4, Mistral’s team prefetched images several batches ahead and cached their features [Mistral Large 4, Section 2.2 Data], which kept 99% of the model FLOP utilisation of text-only training. The image encoder was frozen during pretraining, so the features of an image did not change, which is presumably what made the cache possible (Mistral Large 4).

A cache of decoded samples helps little in large-scale pretraining, because once samples are shuffled globally, the same one seldom returns while a cache would still hold it [Chen et al. 2026 (OSDI), Section 5.5 Future Directions]. Where samples are read repeatedly, as in fine-tuning on a small corpus, caching becomes effective [Chen et al. 2026 (OSDI), Section 5.5 Future Directions].

A loader that decodes, mixes, and packs also holds a large state, which every checkpoint must contain (§3). In ByteDance’s MegaScale-Omni, with sequences of 512,000 tokens, the time needed to save the state of the loaders varied at random between 6 and 20 minutes [Xue et al. 2026 (MegaScale-Omni), Section 7.4 Hyper-Scale Training Experience, ‘Data Loader Problems’], and preparing the state in advance and writing it in the background reduced this to about 800 ms [Xue et al. 2026 (MegaScale-Omni), Section 7.4 Hyper-Scale Training Experience, ‘Data Loader Problems’].

Locate a loading bottleneck by measuring the wait for each batch and by replacing the loader with data in memory, then change one thing at a time: the number of loader processes, the depth of the queue, the place where decoding runs, or the composition of batches.

## 5. Summary

**In short.** Text is prepared in advance when its settings are fixed, shuffled thoroughly by an index, and packed by a method that suits the length of the documents. At the border between two documents in a sequence, target, position, loss, and attention are decided on purpose. A loader must repeat its batches on any number of GPUs on which the run may continue, and it must be sized for the slowest server.

- **One step.** The tokens of a batch and the duration of a step give the time within which the loader must deliver (Background).
- **A simple loader.** Random windows from one file suffice for a first experiment. After as many tokens as the corpus holds, they have left about 37% of it unread, by our estimate (§1).
- **Storage and order.** Prepare text in advance when the settings are fixed. Shuffle sequences, not only documents, by permuting an index (§1).
- **Packing.** Weigh padding against cut documents. Keep long documents whole when long context or tasks over several steps matter (§2).
- **The border between documents.** Check target, position, loss, and attention in one real batch. State whether attention is masked between documents. The mask helped on average in two comparisons, on a model of 1.3 billion parameters in ordinary pretraining and on one of 8 billion in further training on long sequences. Four other tests in ordinary pretraining showed hardly any effect. None of these is known to have the setting of a large run. It was found important for very long sequences in one report (§2).
- **Repeatable batches.** A loader that can compute the batch of step $n$ from $n$ is safe across sizes, if it divides the batch among the GPUs only afterwards. A loader that packs during training needs lanes, chosen as a common multiple of the expected numbers of ranks (§3).
- **Speed.** For text the required throughput is small. For media, transforming the samples can dominate, as it did in the one production study read here, and the slowest server sets the step. Find a bottleneck by measuring the wait for data, and shorten the tail of slow samples (§4).

## 6. Open questions

**In short.** It is not settled how much the document mask and uncut documents matter in a large pretraining run, how strongly the data must be shuffled, or where decoding should run when most training data are video.

- **Mask and packing.** Several recent runs mask attention between documents, but the comparisons read here come from models of at most 8 billion parameters, or do not state the size, and they disagree (§2). Why they disagree is open. The numbers on cut documents read here come from the mid-training of one model, with a single run for each method.
- **The border in the loss and in the positions.** We found no measurement of how much it matters for language models of the present kind whether the first token of a document counts in the loss, or whether the positions begin again.
- **Strength of a shuffle.** Two runs show the effects of batches of related sequences, both as single observations (§1). No measurement read here states how weak a shuffle may be before a model suffers.
- **Media.** Whether decoding belongs on the training servers, the storage servers, a separate service, or in a prepared copy depends on the cluster, and no general rule is established.

## 7. Check yourself

**Explain**

1.  Why can a change from 512 to 1,024 GPUs change the batches of a loader that packs during training, but not those of a loader that reads prepared sequences in a fixed order?
2.  A loader draws random windows from one file. Why does it leave a part of the corpus unread, although it has drawn as many tokens as the corpus holds? About what share is unread after it has drawn twice as many?

**Estimate**

3.  Olmo 3 7B was trained at 7,700 tokens a second on each of 512 GPUs, with batches of 512 sequences of 8,192 tokens. How long does one step take? What throughput must its loaders deliver in total, and for each server of eight GPUs, if identifiers take 4 bytes?
4.  Each of 1,000 servers draws a slow batch with a probability of 0.0005 in a step. What share of steps waits for a slow server, and which probability would keep the share below 10%?
5.  Documents of 4, 5, and 3 tokens, each with its end token, fill a sequence of 12. How many pairs of positions does the attention compare with a document mask, and how many without? How many positions count in the loss under Beam’s rule?

**Diagnose**

6.  The training loss of a run shifts at one point, while the validation loss stays unchanged. The mixture was not changed. What do you suspect, and how do you test it?
7.  In a run on videos, the GPUs are idle for a third of every step. The average time to load a batch is shorter than the computation of a step. What do you measure, and what could explain the wait?
8.  A model was trained on packed sequences. A printed batch shows positions that begin again at every document, but no document mask. What does a token of the second document see, and which ambiguity arises that would not exist if the border were ignored everywhere?

**Decide**

9.  Four documents of 6,000, 5,000, 3,000, and 2,000 tokens are packed into sequences of 8,192. Give the sequences of concatenate and split and of best-fit packing, the documents cut, and the padding. Which would you choose for a model that should use long contexts?
10. A run on 384 GPUs, in which every GPU is a data-parallel rank, may later continue on 256 or 512 GPUs, with a global batch of 1,536 sequences and one sequence for each micro-batch. How many lanes do you choose?
11. A team first compares twenty mixtures of the same text in short runs, and then trains one large model on the best of them. For which of the two would you prepare the sequences in advance, and why?
12. (Constructed numbers.) A team plans a pretraining run in sequences of 4,096 tokens and afterwards a shorter stage in sequences of 65,536. A test with a model of one billion parameters at 4,096 tokens shows equal scores with and without a document mask, and training is 5% slower with it. What do you decide for each stage, and what do you still measure?

Answers

1.  A loader that packs during training holds half-filled sequences on each rank, and which documents share a sequence depends on how documents were divided among ranks. A prepared sequence is fixed before training, and its position follows from the step number and the seed (§3).
2.  The windows are drawn independently, so some parts are drawn several times and others never. A window contains a given token with probability $s/D$. After $D/s$ windows the token has been missed with probability $e^{-1} \approx 37\%$, after twice as many with $e^{-2} \approx 14\%$ (§1).
3.  A batch has $512 \times 8{,}192 = 4.2$ million tokens. All GPUs together process $512 \times 7{,}700 = 3.9$ million tokens a second, so a step takes about 1.1 s (Background). The loaders must deliver about 16 MB a second in total. One server: $8 \times 7{,}700 \times 4 = 246$ KB a second (§4).
4.  $1 - 0.9995^{1000} \approx 39\%$. Below 10% requires $1 - 0.9^{1/1000} \approx 1.05 \times 10^{-4}$, about one batch in 9,500 (§4).
5.  With the mask $4 \cdot 5/2 + 5 \cdot 6/2 + 3 \cdot 4/2 = 10 + 15 + 6 = 31$ pairs, without it $12 \cdot 13/2 = 78$, so 40%. The last position of each document has no target that counts, which leaves $12 - 3 = 9$ (§2).
6.  The order of the data, for example a weak shuffle or one long document filling several batches. Check which sources and documents form the batches around that step, and repeat the stretch with a stronger permutation (§1, §2).
7.  Measure for every rank and step how long the training loop waited for its batch, and look at the slowest server and not at the average. A few long samples can delay one server in most steps, and all others wait for it. If the step becomes faster with synthetic batches from memory, the loader is the cause (§4).
8.  It sees the whole first document, itself, and all earlier tokens of its own document. The first token of the second document has the same position number as the first token of the first, so the positions no longer state which of two visible tokens stands earlier in the sequence. If the border is ignored everywhere, every position number occurs once and states the true order (§2). How much this harms a model is not measured in the texts read here.
9.  Concatenate and split: 6,000 + 2,192 of the second, then 2,808 + 3,000 + 2,000 = 7,808 with 384 of padding at the end of the stream. One document is cut. Best-fit: 6,000 + 2,000 and 5,000 + 3,000, each with 192 of padding, 384 in all (2.3%), and no document cut. For long contexts, best-fit packing, because it keeps every document whole at the same padding (§2).
10. The numbers of data-parallel ranks are 256, 384, and 512, so the number of lanes must be a common multiple, at most 1,536 so that each lane contributes at least one sequence: 1,536 is the only one ($\mathrm{lcm} = 1{,}536$). Each lane then contributes one sequence, and $b = 1$ divides it (§3).
11. For the large run, because its settings are fixed, the copy is about as large as the text, and every restart reads the same data. For the comparison, transform the text during training, since each mixture would otherwise need its own copy, most of which are never read again. The loader must then be able to reproduce its state, or the runs cannot be compared (§1, §3).
12. For the first stage the test gives no reason for the mask, and it agrees with four of the tests read here. Its cost speaks against it, unless another way to compute the masked attention removes the loss of speed. The result says nothing about the second stage: Llama 3’s team found that the mask made little difference in ordinary pretraining, but was important on very long sequences. Compare both variants at 65,536 tokens, on long and on short tasks one by one and not only by their average, and measure the speed there. In either case, state the choice in the report of the run (§2).

## 8. Limits of the evidence

**In short.** The results on repeatable loading come from the authors of one loader, and those on media mainly from one company’s production fleet. The effect of cut documents was measured in single runs of one model. The tests of the document mask, mostly on small models, disagree, and the reports of the largest models describe packing and masks mostly without numbers.

The conclusions of this lecture rest on three kinds of evidence, each with its own limit.

- **Loaders.** The measurements of repeatable batches come from the authors of Zephon, on a model of one billion parameters. The figures on multimodal loading come mainly from one operator’s fleet and cannot be reproduced outside it.
- **Packing and masks.** The numbers on cut documents come from the mid-training of one model, with a single run for each method. Four sources give numbers on the document mask, for small models and for one of 8 billion parameters, and they disagree. The team of SmolLM3 shows its result as curves, which we could not read, so only its text is used. The DCLM study and the report on Llama 3 describe the effect in words.
- **Programs.** The statements on the loaders of nanoGPT, Megatron Core, and Olmo 3 come from their published code, configurations, and documentation. They show how the programs work, and not how well.

The descriptions of targets, positions, packing, storage formats, and synchronous training, where no source is marked, are common knowledge of the field. The share that random windows leave unread, the pairs of positions, the required throughput of a loader, and the probability of a waiting step are our own estimates from published figures and stated assumptions.

Treat a difference between packing methods or masks from a single run or from small models as a hint, and repeat the comparison on your own data before changing a large run.

Table of evidence

The principal measured results of the lecture, with their setting and source.

| Result                                                                                                                | Setting                                                                          | Source                                         |
|:----------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------|:-----------------------------------------------|
| Shards read several times in a row: up to +0.46 bits per byte                                                         | 59M to 511M parameters, one billion different tokens of CommonCrawl              | Chai and Xiong (Chai and Xiong 2026)           |
| Half of all tokens are padding with one example in each sequence                                                      | BERT, Wikipedia, sequences of 512                                                | Krell et al. (Krell et al. 2021)               |
| Cut documents: 38.94% against 36.26% and 25.01% empty patches                                                         | Qwen3-Coder-Next mid-training, one run each                                      | (Cao et al. 2026 (Qwen3-Coder-Next))           |
| Document mask: exact answers 10.3% to 11.6%, and 8.0% to 11.0%                                                        | 1.3B, 150B tokens, sequences of 2,048 and 8,192, no repeated training runs found | Zhao et al. (Zhao et al. 2024)                 |
| Document mask: 53.6 to 54.6 on long texts, through one task of six, and 64.9 to 65.5 on short ones                    | Llama 3 8B, trained further on 5B tokens at 64K, single comparison               | Gao et al. (Gao et al. 2024a)                  |
| Document mask: training loss 2.037 with and without it                                                                | 1.5B, 100B tokens, no repeated runs reported                                     | Apertus (Apertus team 2025)                    |
| Document mask: held-out loss 0.85427 without and 0.85407 bits per byte with it                                        | nanochat, 16 layers, single comparison                                           | experiment log (nanochat, experiment log)      |
| Document mask: no clear change on short tasks except one (in words)                                                   | 1B                                                                               | SmolLM3 (Hugging Face, Smol Training Playbook) |
| Score spread across numbers of GPUs: 0.922 against 0.061 percentage points on Core v1, 0.555 against 0.007 on FineWeb | 1B, 20B tokens, 8 to 64 GPUs, two seeds                                          | Böther et al. (Böther et al. 2026)             |
| Cost of repeatable loading: 16% and 22% of throughput                                                                 | text and vision-language data, against a loader without order or checkpoint      | Böther et al. (Böther et al. 2026)             |
| Transforming the samples (decoding, resizing) is 94.4% of loading time; slowest server 42.72 s against 5.35 s         | ByteDance multimodal pretraining, sampled step                                   | Chen et al. (Chen et al. 2026 (OSDI))          |
| Transformation on storage servers: P99 latency −85.7%, stalls −63.2%                                                  | same fleet                                                                       | Chen et al. (Chen et al. 2026 (OSDI))          |

## Further reading

- Karpathy, *nanoGPT*, `train.py`: a complete training program with the simple loader of §1, short enough to be read in one sitting (karpathy/nanoGPT: train.py).
- Olmo Team, *Olmo 3* (2025), §3.6 and the appendix on training: sequence lengths, packing, and masks of an open run (Olmo Team 2025 (Olmo 3)).
- Zhao et al. (2024): how the composition of a sequence and the document mask affect small models (Zhao et al. 2024).
- Böther et al., *Zephon* (2026): repeatable loading with lanes, and its measured effect (Böther et al. 2026).
- Chen et al., OSDI 2026: input path and storage in multimodal production training (Chen et al. 2026 (OSDI)).
- Hugging Face, *The Smol Training Playbook* (2025): packing and the faults of a loader in a real run (Hugging Face, Smol Training Playbook).

## References

- Ai2, Olmo 3 32B, configuration at step 1,000. huggingface.co/buckets/allenai/ai2-llm/resolve/checkpoints/stego32-highlr-filter3/step1000/config.json. https://huggingface.co/buckets/allenai/ai2-llm/resolve/checkpoints/stego32-highlr-filter3/step1000/config.json
- Ai2, Olmo 3 32B, configuration at step 656,000. huggingface.co/buckets/allenai/ai2-llm/resolve/checkpoints/stego32-highlr-filter3/step656000/config.json. https://huggingface.co/buckets/allenai/ai2-llm/resolve/checkpoints/stego32-highlr-filter3/step656000/config.json
- Apertus team 2025. Apertus: Democratizing Open and Compliant LLMs for Global Language Environments. https://arxiv.org/abs/2509.14233
- Böther et al. 2026. Zephon: Elastic Determinism for Online, Stateful Foundation Model Data Loading Pipelines. https://arxiv.org/abs/2610.03087
- Cao et al. 2026 (Qwen3-Coder-Next). Qwen3-Coder-Next Technical Report. https://arxiv.org/abs/2603.00729
- Chai and Xiong 2026. What Is a Repeated Token Worth? The Scaling Geometry of Multi-Epoch Pretraining. https://arxiv.org/abs/2610.05591
- Chen et al. 2026 (OSDI). Teaching The Old Dog New Tricks: Building Efficient Data Pipelines for Large-Scale LLM Pre-training (Operational Systems). https://www.usenix.org/system/files/osdi26-chen-luofan.pdf
- DatologyAI 2026, PyTorch blog post on Zephon. Bringing Elastically Deterministic Data Loading to TorchTitan with Zephon. https://pytorch.org/blog/bringing-elastically-deterministic-data-loading-to-torchtitan-with-zephon/
- DatologyAI 2026, Zephon README. datologyai/zephon. https://github.com/datologyai/zephon
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compress. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf
- Gao et al. 2024a. How to Train Long-Context Language Models (Effectively). https://arxiv.org/abs/2410.02660
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- karpathy/nanoGPT: train.py. karpathy/nanoGPT: train.py. https://github.com/karpathy/nanoGPT/blob/master/train.py
- Kojic et al. 2026 (Mellum2). Mellum2 Technical Report. https://arxiv.org/abs/2605.31268
- Krell et al. 2021. Efficient Sequence Packing without Cross-contamination: Accelerating Large Language Models without Impacting Performance. https://arxiv.org/abs/2107.02027
- Kwai Keye Team 2026. Kwai Keye-VL-2.0 Technical Report. https://arxiv.org/abs/2606.10651
- Li et al. 2024a. DataComp-LM: In search of the next generation of training sets for language models. https://arxiv.org/abs/2406.11794
- Li et al. 2026 (DataHelix). DataHelix: A CPU-GPU Co-Scheduling Data Plane for Multimodal Model Training. https://arxiv.org/abs/2611.09411
- Ma and Zhang 2026. Composable and Exact Context Parallelism for Million-Token LLM Training. https://arxiv.org/abs/2612.28227
- Marin 32B Retrospective¶. Marin 32B Retrospective¶. https://marin.readthedocs.io/en/latest/reports/marin-32b-retro/
- Meta 2026, AI storage blueprint. Meta’s AI Storage Blueprint at Scale. https://engineering.fb.com/2026/07/01/data-infrastructure/metas-ai-storage-blueprint-at-scale/
- Mistral Large 4. Mistral Large 4. https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/main/assets/technical_report.pdf
- nanochat, experiment log. karpathy/nanochat: dev/LOG.md. https://github.com/karpathy/nanochat/blob/master/dev/LOG.md
- NVIDIA/Megatron-LM: megatron/core/datasets/readme.md. NVIDIA/Megatron-LM: megatron/core/datasets/readme.md. https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/datasets/readme.md
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- OLMo-core, data loader code. allenai/OLMo-core: src/olmo_core/data/data_loader.py. https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/data/data_loader.py
- OLMo-core, Olmo 3 32B pretraining script. allenai/OLMo-core: src/scripts/official/OLMo3/OLMo-3-1025-32B-pretrain.py. https://github.com/allenai/OLMo-core/blob/main/src/scripts/official/OLMo3/OLMo-3-1025-32B-pretrain.py
- Reflection 2026, Beam 2.0 post. Pretraining Beam 2.0. https://reflection.ai/blog/pretraining-beam2
- Team et al. 2026c. Beam Model Technical Report. https://arxiv.org/abs/2611.26358
- Xue et al. 2026 (MegaScale-Omni). MegaScale-Omni: A Hyper-Scale, Workload-Resilient System for MultiModal LLM Training in Production. https://arxiv.org/abs/2605.08962
- Zhao et al. 2024. Analysing The Impact of Sequence Composition on Language Model Pre-Training. https://arxiv.org/abs/2402.13991
