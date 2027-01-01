# Attention and its alternatives

Source: https://xserban.github.io/folia/frontier-systems/posts/f3-2-attention-and-alternatives/ · Version 0.23 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Yuan et al. 2025a, Section 3.1 Background], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how attention works, why it becomes expensive with long contexts, and which designs reduce its cost. Each design is examined by the same four questions: what it saves, what is lost, what the evidence is, and at which scale it was obtained. This lecture builds on 1.1 and 1.2.*

## Introduction

A language model predicts each token from the tokens before it. The part of a layer that connects a token with the others is called attention: every token is compared with all earlier ones, and takes over information from those that match. All other parts of a layer process each token on its own, so their cost for a token does not depend on the length of the text. The cost of attention does. It grows in proportion to the number of earlier tokens.

This matters because contexts have become long. Programs that act as agents, long documents, and large collections of code fill 100,000 tokens or more. Lecture 1.1 §2 showed what limits the generation of text in this case. The model keeps some intermediate results of every earlier token in memory, the KV cache, and has to read them for every new token. With long contexts, this read takes more time than the arithmetic, whatever the batch size. Lecture 1.1 took the size of the cache as given. Here it becomes a property of the design that a team can change.

Many alternatives have been proposed, and new ones appear every few months. They are easier to follow if two things are kept apart. The first is the mechanism: a design can store less for each token, store fewer entries, read only a part of what is stored, or replace the store by a summary of fixed size. The second is the evidence that the resulting model is as good. Reducing the cost of attention is simple. Showing that nothing important is lost is difficult, because losses often appear only in large models and in tasks that depend on the whole context.

**Outline.** The background section explains attention with a small example, derives the cache from it, and introduces the running example and four questions that are asked of every design. §1 makes the entries of the cache smaller, and §2 makes them fewer. In §3 the model reads only a part of the cache. §4 replaces the cache by a memory of fixed size, and §5 explains how such a layer is trained efficiently. §6 combines both kinds of layer in one model. §7 compares all designs on one server and discusses how to choose.

**To remember.** Every alternative to full attention keeps less of the past or reads less of it. Ask of each one which information the model can no longer find.

## Background: how a token reads the others

The three ingredients of attention, the cache that results from them, and the example for the whole lecture are introduced here.

### Queries, keys, and values

Inside the model each token is represented by a vector. In an attention layer, this vector is multiplied by three learned matrices, which gives three shorter vectors with different tasks. The *query* describes what the token is looking for. The *key* describes what the token offers to others. The *value* is the content that it passes on if another token selects it.

A token compares its query with the key of every earlier token, and with its own. The comparison is a dot product: the numbers of the two vectors are multiplied in pairs and added up. A large result, called the *score*, means that the two vectors point in a similar direction. The softmax then converts all scores into positive weights that add up to 1. The output is the average of the values with these weights.

A small example has vectors of two numbers and three tokens to read. The query is (2, 1), and the keys are (2, 0), (0, 1), and (1, 1). The scores are 4, 1, and 3, and the softmax converts them into weights of about 0.71, 0.04, and 0.26. If the values are the single numbers 10, 20, and 30, the output is 15.5. The first token receives the largest weight, but no token is ignored completely.

> **Calculation.** The small example: Scores: 2 × 2 + 1 × 0 = 4, 2 × 0 + 1 × 1 = 1, 2 × 1 + 1 × 1 = 3; Weights: e⁴, e¹, and e³ divided by their sum, 77.4, or 0.705, 0.035, and 0.259; Output: 0.705 × 10 + 0.035 × 20 + 0.259 × 30 = 15.5

In symbols, for a query $\mathbf q$ and the keys $\mathbf k_j$ and values $\mathbf v_j$ of the tokens $j$ that can be read,

$$
\mathbf o = \sum_j w_j\,\mathbf v_j, \qquad w_j = \frac{\exp(\mathbf q\cdot\mathbf k_j/\sqrt d)}{\sum_i \exp(\mathbf q\cdot\mathbf k_i/\sqrt d)} .
$$

Here $\mathbf o$ is the output, $w_j$ the weight of token $j$, and $d$ the number of components of a query. Dividing by $\sqrt d$ keeps the scores in a moderate range. The small example left this factor out.

Two properties of this rule are important for all that follows. The weights are calculated anew for each query, so any earlier token can become relevant at any time. And the number of comparisons for a token equals the number of tokens before it. In a text of $s$ tokens these are about $s^2/2$ comparisons in all, so twice the length requires four times the work.

**To remember.** Attention is a weighted average. The query and the keys determine the weights, and the values supply the content.

### Heads, layers, and the cache

A layer performs many attention computations side by side, called heads, each with its own matrices for queries, keys, and values. The outputs of all heads are joined into one vector, which is added to the representation of the token (Lecture 3.1 describes the rest of the layer). In the original design every head has its own keys and values. It is called multi-head attention, or MHA.

In training, and when a prompt is processed (*prefill*), all tokens are known and pass through the layer together. During generation (*decode*), the tokens are produced one after another. The new token needs a query of its own, and the keys and values of all earlier tokens. These do not change once they are computed, because a token can read only those before it. They are therefore computed once and kept. This is the KV cache. The queries are not kept, since each of them is used only at its own step.

The two situations have different limits. In training and prefill, attention is limited by arithmetic, and the number of comparisons counts. In decode it is limited by memory: each step has to load the entire cache [Yuan et al. 2025a, Section 3.1 Background] for a single token. A design can improve one of the two without the other, so it is always necessary to ask which one is meant.

**To remember.** Keys and values are kept for every token, layer, and head, and each decode step reads all of them. Queries are used once and are not kept.

### The running example

The lecture continues with the model of Lecture 1.1, which has 70 billion parameters, 80 layers, and a width of 8,192. Its attention has 64 query heads of 128 numbers each. As in Llama 3 70B [Grattafiori et al. 2024, Table 3], there are only 8 heads of keys and values, a design that §1 explains. For each token the cache holds 327,680 bytes.

What changes is the context. Lecture 1.1 used 4,096 tokens. Here every user has 131,072 tokens, usually written 128K. The cache of one user then occupies 42.9 GB, almost a third of the 140 GB of the weights. Weights and cache no longer fit into the two H100s of Lecture 1.1, so the machine here is a server with eight of them. Together they have 640 GB of memory, which they read at 26.8 TB/s at most. In training, attention at this length would require 515 billion operations for each token, more than the 420 billion of all other parts together (see Lecture 1.1 §1).

> **Calculation.** Cache of one user in the running example: One token: 2 × 80 layers × 8 heads × 128 numbers × 2 bytes = 327,680 bytes; 131,072 tokens × 327,680 bytes = 42.9 GB; 42.9 GB ÷ 140 GB = 31%

> **Calculation.** Operations for a token in training: Attention: 6 × 80 layers × 131,072 tokens × 8,192 = 515 billion; All other parts: 6 × 70 billion parameters = 420 billion

In the following sections the same model is equipped with other kinds of attention. These variants are calculated and were never trained, so they show what a design costs, whereas its effect on quality can be learned only from published experiments.

**To remember.** With a context of 128K tokens, the cache of one user occupies 42.9 GB in the running example, and every new token requires reading all of it.

Symbols and terms

These symbols agree with those of Lecture 1.1. The last three are added here.

| Symbol  | Meaning                                        | In the example                |
|:--------|:-----------------------------------------------|:------------------------------|
| $s$ | tokens in the context                          | 131,072                       |
| $L$ | layers                                         | 80                            |
| $a$ | query heads                                    | 64                            |
| $\kappa$ | bytes of cache for each token, over all layers | 327,680                       |
| $d$ | numbers in a query or key of one head          | 128                           |
| $n_{kv}$ | heads of keys and values                       | 8                             |
| $\mathbf S$ | state of a recurrent layer (§4)                | $128 \times 128$ numbers for each head |

**Entry.** What a layer keeps for one token, or for one group of tokens.

**Tests of long contexts.** A needle-in-a-haystack test hides a fact in a long text and asks for it. RULER is a collection of such tasks at fixed lengths. LongBench contains tasks on long documents. Perplexity measures how well a model predicts a text, and a lower value is better.

**To remember.** Two sizes occur in every estimate: the bytes for each token over all layers, and the number of tokens in the context.

### Four ways to reduce the cost

A full cache can be pictured as a grid with one column for each token and one row for each layer. Figure 1 shows this grid for the designs of the lecture. They fall into four groups.

1.  **Smaller entries** (§1). All cells remain, but each one holds fewer bytes.
2.  **Fewer entries** (§2). Several tokens, or several layers, share a cell.
3.  **Reading a part** (§3). For each new token, only selected cells are read. With a sliding window, these are always the most recent ones, and older ones need not be kept.
4.  **A memory of fixed size** (§4). The row of a layer is replaced by one matrix, into which every token is written.

Hybrid models (§6) use the fourth method, or a sliding window, in most layers and full attention in the others. The groups can also be combined.

**Figure 1.** Each design keeps or reads less of the past in its own way. Columns are the tokens of the context, rows are four layers of a model. Filled cells are kept and read for the next token, and faint ones are kept but not read for it. A square stands for a memory of fixed size, and the thin line above a row for an index that is read in full. *Try:* switch to a context three times as long. The caches grow, whereas windows and squares remain the same. *Simplified:* the size of a cell is not to scale, and which cells are selected is invented.

To compare such different designs, the lecture asks the same four questions of each of them, always in this order.

- **What does it save?** Bytes that are held, bytes that are read, or operations, in decode or also in training.
- **What is lost?** The information that the model can no longer store or find.
- **What is the evidence?** Who compared it with what, and on which tasks.
- **At which scale?** The size of the models in the comparison, and the length of the context. Lecture 3.0 §6 explains why a result on small models does not prove the same for a large one.

**To remember.** Compare designs by the same four questions: what is saved, what is lost, what the evidence is, and at which scale it was obtained.

## 1. Smaller entries

**In short.** In the original design every head keeps a key and a value of its own for every token. If several query heads share one key and one value, the cache shrinks in proportion. Latent attention goes further: it stores one short compressed vector for each token, from which the keys and values of all heads can be derived, and with a rearrangement they never have to be written out. Both methods also use the accelerator better, because each byte that is read serves many heads. Sharing has cost some quality in the one comparison with the original design that we hold. Latent attention equalled or exceeded the original design on most tests in two comparisons by its authors, and is used in several very large models.

The mildest change to attention keeps its principle intact: every token can still read every earlier one, and only the space that a token occupies is reduced. The question is how many numbers a token really needs, and what a model loses when it receives fewer.

### Shared keys and values

In multi-head attention the running example would keep 64 keys and 64 values for each token and layer, one pair for each head. Each has 128 numbers, so the entry has 16,384 numbers. The heads differ in what they look for, but this difference can also be expressed by the queries alone.

*Multi-query attention* (MQA) uses this. It keeps all query heads, but only a single head for keys and values [Pope et al. 2022, Section 3.3 Partitioning the attention layer]. All heads then search in the same keys. The entry shrinks by the number of heads, here by a factor of 64.

*Grouped-query attention* (GQA) lies between the two. The query heads are divided into groups, and each group shares one key and one value. Llama 3 uses it with 8 key-value heads, “to improve inference speed and to reduce the size of” the caches [Grattafiori et al. 2024, Section 3.2 Model Architecture]. In the running example, eight query heads share each key.

The table applies the three designs, and the latent attention of the next subsection, to the running example with 128K tokens for one user.

> **Calculation.** The rows of the table: Numbers: 2 × 64 × 128 = 16,384, 2 × 8 × 128 = 2,048, 2 × 1 × 128 = 256, and 512 + 64 = 576; Bytes for each token: numbers × 2 bytes × 80 layers; Cache: bytes for each token × 131,072 tokens

| Design                                                    | Query heads for each key | Numbers for each token and layer | Bytes for each token, all layers | Cache of one user |
|:----------------------------------------------------------|-------------------------:|---------------------------------:|---------------------------------:|------------------:|
| Multi-head attention (MHA)                                |                        1 |                           16,384 |                        2,621,440 |          343.6 GB |
| Grouped-query attention, 8 heads of keys and values (GQA) |                        8 |                            2,048 |                          327,680 |           42.9 GB |
| Multi-query attention (MQA)                               |                       64 |                              256 |                           40,960 |            5.4 GB |
| Latent attention, 576 numbers (MLA)                       |                       64 |                              576 |                           92,160 |           12.1 GB |

Such an estimate requires only the published shape of a model: 2 × layers × heads of keys and values × numbers in a head × bytes of a number.

**To remember.** Sharing divides the cache by the number of query heads that use the same key. The size follows from the shape of the model and can be estimated before anything is trained.

### Latent attention

Sharing removes whole keys and values. Another possibility is to keep them all, but in compressed form. DeepSeek’s *multi-head latent attention* (MLA) does this. From each token it computes one short vector, the *latent*, and stores only this. The key and the value of every head are obtained from the latent by a multiplication with a matrix that belongs to the head. The authors call it a low-rank joint compression of keys and values [DeepSeek-AI et al. 2024a, Section 2.1 Multi-Head Latent Attention: Boosting Inference Efficiency, ‘2.1.2 Low-Rank K…]. *Low rank* means that a few hundred numbers determine all keys and values of a token.

DeepSeek-V3 stores 512 numbers for the latent and 64 for a second, small key [DeepSeek-AI et al. 2024b, Section 4.2 Hyper-Parameters, ‘Model Hyper-Parameters’] that carries the position of the token. The entry has 576 numbers, whereas 128 heads with keys and values of their own would need 32,768, or 57 times as many.

> **Calculation.** DeepSeek-V3 with and without latent attention: 2 × 128 heads × 128 numbers = 32,768; 32,768 ÷ 576 = 57

Taken literally, this saves memory at an unreasonable price. At every step, the keys and values of all earlier tokens would have to be expanded again. The solution is a rearrangement. The score is the product of a query, the expansion matrix, and a latent. It does not matter in which order these are multiplied. The matrix can therefore be applied to the one query of the new token, instead of to 131,072 latents. The matrix is absorbed into the query, and the keys and values need not be computed [DeepSeek-AI et al. 2024a, Appendix C Full Formulas of MLA]. In this form, all heads search directly in the same latents. Latent attention thus resembles multi-query attention with an entry of 576 numbers in place of 256.

**To remember.** Latent attention stores one compressed vector for all heads. It is efficient in decode because the expansion is moved from the many stored tokens to the single query.

Why the expansion can be moved

The rearrangement rests on one property of matrix products, and its effect can be counted. For head $i$, let $\mathbf q_i$ be the query, $\mathbf c_j$ the latent of token $j$, and $W_i$ the matrix that expands a latent into the key of this head. The score is

$$
\mathbf q_i\cdot(W_i\,\mathbf c_j) = (W_i^\top\mathbf q_i)\cdot\mathbf c_j .
$$

The left side applies $W_i$ to every stored token. The right side applies its transpose once to the query, and then needs only a dot product for each token. The values are treated in the same way: the weighted average is taken over the latents, and the result is expanded once at the end.

In the running example, expanding the keys and values of one stored token in one layer would take 16.8 million operations. In the rearranged form a stored token takes 139,264 operations, about 120 times fewer. The expansion of the query and of the output takes as much as that of a single token, once for each step.

> **Calculation.** Expansion and rearranged form: Expansion of keys and values: 2 × 2 × 512 × 8,192 = 16,777,216 operations; Rearranged: 64 heads × (2 × 576 for the score + 2 × 512 for the average) = 139,264; 16,777,216 ÷ 139,264 = 120

In prefill the advantage disappears, because there are as many queries as stored tokens. Keys and values are then computed once for each token and used in the ordinary way. For DeepSeek-V3.2, a separate form with keys of its own for every head is more efficient for short prompts [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.3 Inference Costs].

**To remember.** Move an expansion to the side with fewer vectors: to the query in decode, and to the stored tokens in prefill.

Position and the compressed key

Attention itself does not know the order of the tokens. Most models supply it by rotating each query and key by an angle that depends on the position (see Lecture 3.1 §4). This rotation interferes with the rearrangement of latent attention. If the expanded key of token $j$ is rotated by its own angle, the rotation stands between the query and the expansion matrix, and it differs for every token. There is no longer a single matrix that could be applied to the query. The keys of all earlier tokens would have to be computed again at each step [DeepSeek-AI et al. 2024a, Section 2.1 Multi-Head Latent Attention: Boosting Inference Efficiency, ‘2.1.3 Decoupled…].

DeepSeek therefore separates the two tasks. The compressed part is not rotated. Position is carried by a small additional key of 64 numbers, which is shared by all heads, rotated, and stored beside the latent. The score is the sum of both parts. This explains why an entry has 512 + 64 = 576 numbers.

**To remember.** Latent attention can be rearranged only if nothing that depends on the stored token stands between query and latent. Position therefore needs a key of its own.

### Operations for each byte

A smaller entry has a second effect, which concerns the balance between memory and arithmetic. Lecture 1.1 §2 introduced the arithmetic intensity, the number of operations for each byte read. An H100 can perform about 295 operations while one byte arrives. Work below this balance point is limited by the memory.

In multi-head attention each stored number is used by one head, for one multiplication and one addition. With 2 bytes for a number this is 1 operation for each byte, so the compute units are almost idle. If eight heads share a key, the same byte serves eight queries, and the intensity is 8. In latent attention all 64 heads use every byte, and each head uses 576 numbers for the score and 512 for the average, in place of 128 and 128. The intensity therefore rises to 121. Figure 2 compares the four designs.

> **Calculation.** Operations for each byte: Shared or separate heads: 64 heads × 4 × 128 = 32,768 operations for each stored token and layer; Divided by the bytes: 32,768, 4,096, and 512 give 1, 8, and 64; Latent: 139,264 ÷ 1,152 = 121; Balance point of an H100: 989 ÷ 3.35 = 295

**Figure 2.** Entries shared by more heads need fewer bytes, and each byte that is read serves more operations. The first chart shows the bytes of cache for each token in the running example, the second the operations for each byte during decode, with the balance point of an H100 at 295. Latent attention needs 28% of the bytes of the grouped design and performs 15 times as many operations with each of them. *Try:* switch to 128 heads, as in DeepSeek-V3. The entry of latent attention stays the same, and its intensity doubles to 242. *Simplified:* only attention is counted, with 16-bit numbers and peak rates.

A higher intensity is an advantage only while memory is the limit. The operations themselves have to be paid for as well. For one step at 128K tokens, latent attention performs 4.25 times the operations of the grouped design in the running example. It is still faster, because reading its cache takes 0.45 ms on the server instead of 1.6 ms, and the operations fit into this time.

> **Calculation.** Attention in one step for one user: Operations: 139,264 ÷ 32,768 = 4.25; Reading: 12.1 GB ÷ 26.8 TB/s = 0.45 ms, and 42.9 GB ÷ 26.8 TB/s = 1.6 ms; Computing, latent: 80 × 131,072 × 139,264 = 1.46 trillion operations, ÷ 7,912 TFLOP/s = 0.18 ms

**To remember.** Sharing moves attention towards the balance point, since each byte serves more heads. Calculate the operations as well as the bytes, since latent attention needs more of them.

### Saving, loss, and evidence

**What it saves.** Bytes held and bytes read, in decode. With shared heads, the number of comparisons in training and prefill does not change, and latent attention does not reduce it either.

**What is lost.** Heads that share a key can no longer mark the same token differently. In latent attention, the keys and values of all heads have to follow from the same 512 numbers. No token is dropped, however, so every earlier token remains within reach.

**Evidence.** DeepSeek trained three dense models of about 7 billion parameters that differed only in their attention. On MMLU, a test of knowledge in many subjects, they reached 45.2 with multi-head attention, 41.2 with groups, and 37.9 with a single shared key [DeepSeek-AI et al. 2024a, Table 8]. The number of layers was adjusted [DeepSeek-AI et al. 2024a, D.1 Ablation of MHA, GQA, and MQA] to give all models the same size. In two further pairs, both mixtures of experts (see Lecture 3.3), the model with latent attention was better than the one with multi-head attention on most of the tests, with 14% and 4% of the cache [DeepSeek-AI et al. 2024a, D.2 Comparison Between MLA and MHA]. These results come from the developers of the method, and the report does not mention repeated runs. MiniMax asked a narrower question in small models of its own: whether one shared key can replace two, at the same size of the cache. With heads twice as wide, one shared key matched or slightly exceeded two on general tests [Lai et al. 2026c, Section 3.1 Main Branch: Shared-KV MQA, ‘Transitioning to wider-head MQA’] and was better at finding facts in texts of 32K tokens [Lai et al. 2026c, Section 3.1 Main Branch: Shared-KV MQA, ‘Transitioning to wider-head MQA’]. Separate heads were not part of this comparison.

**Scale.** The comparisons of latent attention were made at about 16 and 250 billion parameters, of which about 2.5 and 21.5 to 25 billion [DeepSeek-AI et al. 2024a, Table 9] are active for a token, and those of shared heads at about 7 billion, all of them active. Both designs are used at much larger sizes, for example in Llama 3.1 405B and in Kimi K2 with one trillion parameters, but such use does not show what the design has cost in quality.

**To remember.** Prefer latent attention to strong sharing where quality matters. Both keep every token within reach, but in DeepSeek’s comparisons the scores fell with sharing, whereas latent attention equalled or exceeded separate heads on most tests.

#### Results of the comparisons (research level)

DeepSeek’s report on its second model contains the most complete comparison of the four designs that we hold. The three models of about 7B parameters were trained on 1.33T tokens each. Of the pairs with latent attention, the smaller one has about 16B parameters and 1.33T tokens, the larger one about 250B parameters and 420B tokens [DeepSeek-AI et al. 2024a, D.2 Comparison Between MLA and MHA].

| Models                  | MMLU                                              | C-Eval, a test in Chinese                         |
|:------------------------|:--------------------------------------------------|:--------------------------------------------------|
| MHA and MLA, about 16B  | 48.7 and 50.0 [DeepSeek-AI et al. 2024a, Table 9] | 51.6 and 50.9 [DeepSeek-AI et al. 2024a, Table 9] |
| MHA and MLA, about 250B | 57.5 and 59.0                                     | 57.9 and 59.2                                     |

Latent attention is not ahead everywhere: in the smaller pair, multi-head attention was better on C-Eval. In the larger pair, the model with latent attention was ahead although it had fewer active parameters, 21.5 against 25.0 billion. This pair was trained on few tokens for its size, so the comparison concerns an early part of training.

A saving that is often quoted, 93% less cache than an earlier model of DeepSeek, compares two different models and includes storage in fewer bits. The comparison at equal shape is the factor of 57 above.

#### The number of heads and the operations (research level)

Moonshot adopted latent attention for Kimi K2 but halved the number of heads to 64. With 128 heads, a context of 128K tokens would have required 83% more operations for inference [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture, ‘Number of Attention Heads’], whereas the loss would have improved by only 0.5% to 1.2% [Kimi Team 2025 (Kimi K2), Section 2.3 Model Architecture, ‘Number of Attention Heads’].

#### Consequences for normalisation and position (research level)

In the rearranged form, the keys of the single heads are never computed. Whatever requires them is no longer available. One example is the normalisation of queries and keys, which many models use to limit the attention scores (see Lecture 3.1 §2). Moonshot notes that it cannot be applied to latent attention, because the keys are not fully materialised during inference [Kimi Team 2025 (Kimi K2), Section 2.1 MuonClip: Stable Training with Weight Clipping, ‘Training instability when sc…]. Kimi K2 limits the scores through the optimiser instead (see Lecture 3.6 §6).

The small rotated key can be omitted if other layers supply the order of the tokens. In Kimi Linear, a hybrid model (§6), the full layers have no position encoding, so that they can be run as pure multi-query attention [Team et al. 2025c, Section 4 The Kimi Linear Model Architecture, ‘No Position Encoding (NoPE) for MLA Layers’]. Qwen decided against this for its hybrid, because after post-training the variant without positions failed to end its answers much more often [Qiu et al. 2026c, Section 2.1 Attention, ‘GDN Parameterization’].

## 2. Fewer entries

**In short.** After the entry itself has been made small, the number of entries can be reduced. One entry can stand for several neighbouring tokens, and one layer can use the entries of another. DeepSeek-V4.1-Flash does both and also stores its entries in 4 bits, so that the whole model keeps 890 bytes for each token, 79 times fewer than DeepSeek-V3. The savings multiply, which makes small reductions in several places very effective. The report does not state what the sharing between layers costs in quality, and in small models another team found it worse than a stronger compression inside each layer.

Neighbouring tokens and neighbouring layers often carry related information, so some entries of a cache may be redundant.

### Sharing between tokens and between layers

DeepSeek’s report on V4.1-Flash, a model with 552 billion parameters, describes the size of a cache as a product of three factors [DeepSeek-AI et al. 2026b, Section 2.3 Compressed Sparse Attention 2 (CSA2)]: the size of an entry, the number of entries for each token, and the number of layers that keep entries of their own. The model reduces all three.

- **The entry.** The latent has 512 numbers. They are stored in a format with 4 bits [DeepSeek-AI et al. 2026b, Section 1 Introduction] in place of 16, and the model learns to work with this format during post-training [DeepSeek-AI et al. 2026b, Section 2.4 Efficient Architectural Extensions, ‘2.4.4 FP4 Main KV Cache’]. With the scales of the format, the latent takes 288 bytes. A short index entry, whose purpose §3 explains, adds 68, so one entry takes 356 bytes.
- **The tokens.** In the first half of the model, one entry stands for two tokens [DeepSeek-AI et al. 2026b, Section 4.2 Pre-Training Setups, ‘4.2.1 Model Setups’]. In the second half, every token has its own.
- **The layers.** Only 4 of the 40 layers keep such entries. Another 34 have queries of their own but read the entries of an earlier layer. The remaining two, at the beginning, read only a window of recent tokens.

Of the four layers with entries, three lie in the first half and one in the second. For each token, the model thus keeps 3 × ½ + 1 = 2.5 entries, or 890 bytes. This equals the figure in the report [DeepSeek-AI et al. 2026b, Abstract]. DeepSeek-V3 keeps 70,272 bytes, 79 times as many. Figure 3 shows where the entries lie.

> **Calculation.** Two caches: DeepSeek-V4.1-Flash: 2.5 entries × 356 bytes = 890 bytes for each token; DeepSeek-V3: 61 layers × 576 numbers × 2 bytes = 70,272; 70,272 ÷ 890 = 79; 131,072 tokens: 117 MB and 9.2 GB

**Figure 3.** Only 4 of the 40 layers of DeepSeek-V4.1-Flash keep entries for the whole context, and their contributions add up to 890 bytes for each token. The number under a layer is what it adds. *Try:* undo one saving at a time. If all 38 layers that read the whole context kept their own entries, the cache would be 11.6 times as large. With one entry for each token it would be 1.6 times, and with 16-bit latents and 8-bit index entries 3.2 times as large. *Simplified:* every layer also keeps a window of 128 recent tokens, which is not counted because it does not grow with the context. The alternatives are our calculation, and no such model was trained.

**To remember.** The bytes of a cache are a product: size of an entry × entries for each token × layers with entries of their own. Savings in several factors multiply.

The 890 bytes step by step

The report gives the total and the configuration of the model. The steps between them are our reconstruction, which reproduces the published total.

1.  *The latent.* It has 512 numbers of 4 bits, which take 256 bytes. Every 16 numbers share a scale of one byte [DeepSeek-AI et al. 2026b, Section 2.4 Efficient Architectural Extensions, ‘2.4.4 FP4 Main KV Cache’], which adds 32 bytes, so the latent takes 288 bytes.
2.  *The index entry.* It has 128 numbers [DeepSeek-AI et al. 2026b, Section 4.2 Pre-Training Setups, ‘4.2.1 Model Setups’] of 4 bits, or 64 bytes. In the format used here, 32 numbers share a scale of one byte [Rouhani et al. 2023, Table 1], which adds 4 bytes, so the index entry takes 68 bytes. Both parts together take 356 bytes.
3.  *The layers.* After two layers with windows only, the first half contains three groups of six layers. The first layer of a group keeps entries, and the other five reuse them [DeepSeek-AI et al. 2026b, Section 4.2 Pre-Training Setups, ‘4.2.1 Model Setups’]. The second half has five groups of four layers. Only the first group keeps entries of its own. The first layer of each later group searches the same entries again with its own queries [DeepSeek-AI et al. 2026b, Section 1 Introduction], and the others read what it has selected.
4.  *The sum.* Three layers with half an entry for each token contribute 3 × 178 = 534 bytes, and one layer with a full entry 356. The sum is 890.

The sources are the report and the specification of the number format (DeepSeek-AI et al. 2026b) (Rouhani et al. 2023). Of the factor of 79 against DeepSeek-V3, a factor of 3.2 is due to the entry, and a factor of 24.4 to the smaller number of entries. The entry is smaller only because of its 4-bit format: with the index it holds 640 numbers, more than the 576 of DeepSeek-V3. Of the factor of 24.4, 1.5 comes from having 40 layers in place of 61, 1.05 from the two layers that have only windows, and 15.2 from sharing.

**To remember.** A published size of a cache can be verified from the configuration. Count the bytes of an entry with its scales, then the layers that keep one.

### Saving, loss, and evidence

**What it saves.** Bytes held, and therefore the number of users that fit into memory. Bytes read decrease as well, if the remaining entries are not read by more layers than before. Layers that reuse a selection also save the search for it (§3).

**What is lost.** If one entry stands for two tokens, the model cannot always separate them. If one layer uses the entries of another, it can ask its own questions, but only about what the other layer has written down.

**Evidence.** For the 4-bit entries, the report states a loss that is only marginal [DeepSeek-AI et al. 2026b, Section 1 Introduction] and gives no numbers. For sharing between layers, it refers to earlier work that found it effective [DeepSeek-AI et al. 2026b, Section 2.3 Compressed Sparse Attention 2 (CSA2)], part of which shares only the selection of tokens (§3). We found no measurement of the loss in the report itself. MiniMax reached a less favourable result in small models. It compared several ways to reduce a cache to the same size, and sharing between layers was worse than sharing within a layer on all tests [Lai et al. 2026c, Section 3.1 Main Branch: Shared-KV MQA, ‘Impact of KV sharing and the head-dimension bott…].

**Scale.** The design is used in a model with 552 billion parameters, but shared entries were compared directly only in small models.

**To remember.** Whether layers can share entries without loss is unsettled. Before adopting it, compare it with a stronger compression inside each layer at the same number of bytes.

## 3. Reading a part of the cache

**In short.** For most new tokens only a small share of the earlier ones is relevant. The simplest rule is a sliding window: only the most recent tokens are read. A learned selection is more flexible. A small scorer compares the new token with a short index entry of every earlier token, and full attention then reads only the best few thousand. In the running example this reduces the bytes read by a factor of about 8 at 128K tokens, but not the bytes held. The index is still read in full, and at long contexts it becomes the larger part of the cost. In the developers’ own comparisons, trained selection matched full attention in models with up to 560 billion parameters.

Smaller and fewer entries leave one property of attention unchanged: every step reads everything that is stored. Yet the softmax gives most earlier tokens a weight close to zero, so most of what is read hardly affects the result. The difficulty is to know which tokens will matter before reading them.

### Sliding windows

With a sliding window, a layer reads only the last tokens, for example 4,096 of them. Older entries of this layer are never needed again and can be deleted. Both the bytes held and the bytes read then stop growing at the length of the window. The operations in training also grow only in proportion to the length of the text.

Information from further back is not lost at once. A token at the edge of the window has itself read earlier tokens in the layer below, so its representation can carry some of their content forward. But this path is indirect: the information must have been considered worth passing on before anyone asked for it. A fact that appeared unimportant when it was read cannot be looked up later.

Large models therefore usually apply windows in some layers only, and keep other layers that read the whole context. §6 discusses these mixtures and their evidence.

**To remember.** A window limits memory, reading, and training cost at once. What has left it can be used only if another layer or an earlier token has kept it.

### Learned selection

Relevant tokens can lie anywhere, so a better rule has to depend on the content. *DeepSeek Sparse Attention* (DSA), used in DeepSeek-V3.2, is a documented example. It divides attention into two steps.

1.  **Search.** Each token has a very short additional key, the *index entry*. A small scorer, the *indexer*, compares the new token with the index entries of all earlier tokens.
2.  **Read.** Only the entries with the highest scores are retrieved [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention, ‘Prototype of DSA’], 2,048 for each token [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention, ‘Sparse Training Stage’], and normal attention is computed over them.

The indexer has to learn what attention would have looked at. A selection is a decision of yes or no, and such a step gives no useful gradient, so the error of the language model does not reach a separate scorer directly. DeepSeek trains it by imitation. At first, the model uses full attention, and everything except the indexer is frozen [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention, ‘Dense Warm-up Stage’]. The indexer learns to reproduce the attention weights, summed over all heads. Then the selection is switched on, and the whole model is trained further so that it adapts to reading less. The second phase used 943.7 billion tokens [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention, ‘Sparse Training Stage’].

Other designs select blocks of neighbouring tokens.

**To remember.** Learned selection searches a short index and reads the few entries that it finds. The indexer is trained to imitate full attention, and the model is then trained to work with the selection.

Choosing blocks of tokens

Accelerators read data in contiguous pieces, and reading many scattered pieces is considerably slower [Yuan et al. 2025a, Section 3.3 Algorithm Design, ‘3.3.2 Token Selection’]. Several designs therefore select blocks.

*Native Sparse Attention* (NSA), an earlier design with authors from DeepSeek, reads three kinds of entries: a compressed summary every 16 tokens, each covering 32 of them, all tokens of 16 blocks of 64 tokens, and the last 512 tokens. Three of the 16 blocks are fixed, the first one and two nearby [Yuan et al. 2025a, Section 4.1 Pretraining Setup], and the others are those with the highest scores. The scores for the summaries serve also to choose the blocks [Yuan et al. 2025a, Section 3.3 Algorithm Design, ‘3.3.2 Token Selection’], so that no separate indexer is needed. For a context of 65,536 tokens, a step reads 5,632 entries [Yuan et al. 2025a, Table 4], of which about 4,096 are summaries.

Moonshot’s *Mixture of Block Attention* (MoBA) scores a block by the product of the query with the mean of its keys [Lu et al. 2025a, Section 2.2 MoBA Architecture]. It needs no additional parameters, so a layer can be switched between full and sparse attention (Lu et al. 2025a).

Heads that share entries also share one selection. If each of them chose its own tokens, the entries to be read would be the union of all choices [Yuan et al. 2025a, Section 2.1 The Illusion of Efficient Inference], and little would be saved.

The search becomes cheaper with larger blocks, because there are fewer scores to compute. In return, a block brings many irrelevant tokens with the relevant one, and its average may hide the relevant one altogether.

**To remember.** Blocks suit the hardware and make the search cheaper. Single tokens are more precise.

### The cost of the selection

The selection has not removed the dependence on the context, because the index still contains one entry for every token.

Take the running example with latent attention, and add the index of DeepSeek-V3.2. In the implementation of another team, an index entry has 132 bytes: 128 numbers of 8 bits and a scale [Wang et al. 2026e, B.1 Cache Storage and Fixed Parameters]. At 128K tokens, full latent attention reads 151 MB in each layer. With the selection it reads 17.3 MB of index and 2.4 MB of selected entries, together 19.7 MB, which is 7.7 times less. Although only one token in 64 is selected, the saving is far from a factor of 64, because 88% of what is read is index.

> **Calculation.** Reading with a selection, one layer: All entries: 131,072 × 1,152 bytes = 151 MB; Index: 131,072 × 132 bytes = 17.3 MB; Selected: 2,048 × 1,152 bytes = 2.4 MB; Together 19.7 MB, and 151 MB ÷ 19.7 MB = 7.7; Share of the index: 17.3 MB ÷ 19.7 MB = 88%

Two consequences follow. Below about 2,300 tokens, more would be read than without the selection. At very long contexts the ratio approaches 8.7, the size of an entry divided by the size of an index entry, and does not improve further. Figure 4 shows both, in comparison with the other designs. The memory is not relieved at all. Every entry has to be kept, since any later token may select it, and the index is added.

> **Calculation.** Limits of the saving: Equal reading: s × 1,152 = s × 132 + 2,048 × 1,152, so s = 2,313; Long contexts: 1,152 ÷ 132 = 8.7

**Figure 4.** Learned selection reduces what is read at long contexts, but its cost still grows with the context, because the index is read in full. The lines show the bytes that one layer of the running example reads for one new token. Both axes are logarithmic. A window of 4,096 tokens stops growing. The hybrid is the mean over three recurrent layers and one with grouped heads (§6). *Try:* move the context down to 2,000 tokens, where the selection no longer saves anything. *Simplified:* the index has 8-bit numbers, all other entries have 16-bit numbers, and scattered reads are assumed to be as fast as contiguous ones.

Measurements on other hardware agree with the first part of this picture and add a reservation. The LongCat team measured one layer of this kind during decode on its own accelerators. The search took 26% of the time of the layer at 4K tokens, 61% at 128K, and 90% at 1,024K [Zan et al. 2026 (LongCat Sparse Attention), Table 1], while the time to read the selected entries remained constant. This reading was also much slower than its few bytes suggest. By the calculation of its authors, scattered entries reach only about 4.5% of the peak bandwidth [Zan et al. 2026 (LongCat Sparse Attention), Section 1 Introduction]. A count of bytes is therefore the best case for a selection of single tokens.

In training and prefill, the selection saves operations. Every token still searches all earlier ones, so the cost remains quadratic, but with a much smaller factor [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.3 Inference Costs].

**To remember.** A selection saves reading and operations, but no memory. At long contexts, the index and not the attention determines its cost.

Reducing the cost of the index

Three methods reduce the cost of the index, and each has been evaluated only by its developers.

- *A smaller index.* DeepSeek-V4.1-Flash stores index entries with 4 bits (§2). MiniMax goes further and combines four entries into one with learned weights, which leaves 18 bytes for each token and layer [MFlashKV (Xu et al. 2026), 5.3. Keeping Selection Within Its Window].
- *A search in two steps.* Blocks are scored first, and then the single tokens in the best blocks. The LongCat team found this 4.1 times faster at 1,024K tokens [Zan et al. 2026 (LongCat Sparse Attention), Section 4.1 Efficient Kernel Design and Implementation, ‘4.1.2 Index-Selection Operator f…] in prefill, but slower up to 128K [Zan et al. 2026 (LongCat Sparse Attention), Section 4.1 Efficient Kernel Design and Implementation, ‘4.1.2 Index-Selection Operator f…]. Both are equally fast at around 200K tokens [Zan et al. 2026 (LongCat Sparse Attention), Section 4.1 Efficient Kernel Design and Implementation, ‘4.1.2 Index-Selection Operator f…].
- *Fewer searches.* Several layers share one selection. The results are mixed. One study removed 75% of the searches with negligible loss [Bai et al. 2026, Abstract] in a model with 30 billion parameters. In first tests with GLM-5, which has 744 billion, its average on long tasks changed only from 78.4 to 78.0 [Bai et al. 2026, Table 4], provided that the layers were chosen by a search. With evenly spaced layers it fell to 72.7 [Bai et al. 2026, Table 4]. Meituan’s LongCat team found that retrieval at 128K tokens in a model with 69 billion parameters reached 82% when four layers shared a selection, and 96% when two did [Zan et al. 2026 (LongCat Sparse Attention), Section 5.3 Ablation Studies, ‘5.3.3 Cross-Layer Distillation Is Essential for Index Reus…]. These studies compare a model with selection to the same model with fewer searches, and not to full attention.

**To remember.** When contexts grow, reduce the index first. At very long contexts, reducing the number of selected tokens hardly changes the cost.

Long video inputs

Video fills a context faster than text. In NVIDIA’s Nemotron 3 Nano Omni, 512 frames produce about 141,000 tokens [NVIDIA 2026 (Nano Omni), Section 4.6 Conv3D and Efficient Video Sampling (EVS)]. Two savings can be combined. The encoder can merge similar frames, which reduces the number of tokens (see Lecture 3.5 §2). And a selection reduces how many of them each new token reads.

Kwai’s Keye-VL-2.0 uses DSA for this purpose, with 2,048 selected tokens of up to 128K. Its developers report that prefill became more than 3 times, and decode more than 5 times cheaper [Kwai Keye Team 2026, Section 5.3 Efficient Inference for GQA+DSA] than with full attention. Neighbouring tokens select similar entries: 16 of them needed only about 8K different ones [Kwai Keye Team 2026, Section 5.3 Efficient Inference for GQA+DSA], a quarter of what separate selections would need.

**To remember.** For video, first reduce the number of tokens, and then the number that is read. Test separately whether small details in single frames are still found.

### Saving, loss, and evidence

**What it saves.** Bytes read in decode, and operations in training and prefill. It saves no memory, unless it is combined with §1 and §2.

**What is lost.** A token that is not selected does not exist for the layer at this step. The indexer can overlook a relevant token. Unlike with a window, however, the token is not lost, and a later query can still find it.

**Evidence.** Several teams compared sparse with full attention under equal conditions. NSA had the higher average over nine general tests [Yuan et al. 2025a, Table 1], 0.456 against 0.443. MiniMax reports that its block design performs on par with grouped-query attention [Lai et al. 2026b, Abstract]. The LongCat team converted partly trained models and, on tests of knowledge, reasoning, and code, found comparable scores on all tests, with no consistent winner [Zan et al. 2026 (LongCat Sparse Attention), Section 5.2 Results of LSA, ‘Overall capability evaluation’]. For DeepSeek-V3.2, which was converted from a trained model, the report states in words that it observed no substantial degradation [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.2 Parity Evaluation, ‘Standard Benchmark’]. It also cites independent tests of long contexts, in one of which the converted model was four points better [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.2 Parity Evaluation, ‘Long Context Eval’]. A conversion is not always free of loss. After 100 billion tokens of adaptation, Huawei’s openPangu-2.0 had mostly recovered [Huawei 2026 (openPangu-2.0), Section 2.1 Attention Architecture], in the words of its report.

**Scale.** The comparisons with numbers cover 27 billion parameters (NSA), 109 billion (MiniMax), 125 billion (Qwen, Research part below), and 560 billion, of which 27 billion are active, [Zan et al. 2026 (LongCat Sparse Attention), Table 6] for LongCat. LongCat’s model was converted late, in the last third of a long-context stage [Zan et al. 2026 (LongCat Sparse Attention), Section 5.1 Setup, ‘Training’], and its design also contains a fixed window and shared selections. The result does not show what training with selection from the beginning would give at this size.

**To remember.** Trained selection has the strongest published comparisons with full attention among the methods that read less. They reach 560 billion parameters, and almost all of them come from the developers.

#### Results of sparse attention (research level)

The table lists the settings behind the comparisons. All results are the developers’ own.

| Design                                  | Model and training                                                                                                   | Compared with                                       | Result                                                                                                                                                                                                                                                                                                 |
|:----------------------------------------|:---------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| NSA, blocks                             | 27B parameters, 3B active [Yuan et al. 2025a, Section 4.1 Pretraining Setup], sparse from the beginning              | full attention, same recipe                         | better on 7 of 9 tests [Yuan et al. 2025a, Section 4.3 Performance Comparison]. On LongBench 0.469 against 0.437 [Yuan et al. 2025a, Table 2]                                                                                                                                                          |
| MiniMax Sparse Attention, blocks of 128 | 109B parameters, 3T tokens [Lai et al. 2026b, Section 5.1 Setup, ‘Training Budget’], from the beginning or converted | full attention, same budget                         | broadly competitive [Lai et al. 2026b, Section 5.3 Main Results], with remaining gaps that depend on the test                                                                                                                                                                                          |
| LongCat Sparse Attention, single tokens | 560B parameters, converted during training for long contexts                                                         | latent attention                                    | average of six kinds of long tasks 64.4 against 62.7 [Zan et al. 2026 (LongCat Sparse Attention), Table 7]. The authors attribute most of the gain to shorter answers, of which fewer were cut off [Zan et al. 2026 (LongCat Sparse Attention), Section 5.2 Results of LSA, ‘Long-context evaluation’] |
| Qwen Sparse Attention, small blocks     | 125B parameters, converted, in the full layers of a hybrid                                                           | the same hybrid with full attention in these layers | average of eight tests with short contexts 76.8 against 75.9 [Qiu et al. 2026c, Section 2.1 Attention, ‘Evaluation of QSA’]                                                                                                                                                                            |

The table of NSA on decoding speed, with a factor of 11.6 at 64K tokens, is an expectation derived from the number of tokens read [Yuan et al. 2025a, Table 4] and not a measurement. Qwen measured its attention module 7.6 times faster in prefill and 4.9 times faster in decode [Qiu et al. 2026c, Section 2.1 Attention, ‘Efficiency Analysis’] at 1M tokens, and MiniMax, at the same length, 14.2 and 7.6 times [Lai et al. 2026b, Abstract].

#### Windows and the first tokens (research level)

A window cannot simply be imposed on a model that was trained without one. In one study, the quality of such models collapsed as soon as the first tokens of the text left the window [Xiao et al. 2023, Figure 3]. The reason lies in the softmax. Its weights have to add up to 1, so a head that finds nothing relevant must still place its weight somewhere, and trained models place it on the first tokens. These are called attention sinks. In a model that is trained with windows, Xiaomi found that the quality suffered without a substitute for the sink, and recovered with it [Xiaomi LLM-Core Team 2026 (MiMo-V2-Flash), Section 2.2 Hybrid Sliding Window Attention Architecture, ‘Ablation on Attention Sink Bia…].

#### Selection two layers ahead (research level)

If the cache is kept in slower memory outside the accelerator, a layer that selects tokens has to wait until they arrive. For MiniMax-M4, the indexer of a layer therefore works on the state of the token two layers earlier [MFlashKV (Xu et al. 2026), 1. Introduction], so that the entries can be fetched while other layers compute.

The change has to be trained. Without adaptation, the earlier selection alone lowered the score. In a search for several keys in 32K tokens, it fell from 81.8% to 70.2% [MFlashKV (Xu et al. 2026), 1. Introduction]. In continued training from a later checkpoint, the score at 128K tokens fell from 98.0% to 97.6% at the change and then rose to 99.8% [MFlashKV (Xu et al. 2026), 8.4. Model Quality and Adaptation]. At 32K tokens, this later checkpoint had already reached 100% before the change and stayed there [MFlashKV (Xu et al. 2026), 8.4. Model Quality and Adaptation], so the tests do not show how much of the first loss was recovered. Lecture 7.2 §4 describes the storage of such caches, and the further loss when the index is compressed as well.

## 4. A memory of fixed size

**In short.** If the softmax is left out, all earlier keys and values can be added into one matrix, whose size does not depend on the length of the text. Reading and storing then cost the same at every position. The price is that the matrix cannot hold an unlimited number of separate facts. Modern recurrent layers therefore learn what to forget and what to overwrite, which improves them considerably. A model consisting only of such layers has remained behind attention in tests that ask for exact facts from the context, although not in general tests at 3 billion parameters.

Apart from the sliding window, every design so far has kept something for each token or pair of tokens. The alternative is a memory whose size is decided in advance. It has to answer questions about a text of any length from a fixed number of values, so something must be given up.

### Linear attention

The softmax is the only reason why all keys must be kept separately. Its weights compare each score with all others, and these are known only when the query arrives. Suppose that the scores themselves are used as weights. The output for the query $\mathbf q$ is then a sum in which the query can be moved outside:

$$
\mathbf o = \sum_j (\mathbf q\cdot\mathbf k_j)\,\mathbf v_j = \Big(\sum_j \mathbf v_j\,\mathbf k_j^\top\Big)\,\mathbf q = \mathbf S\,\mathbf q .
$$

The matrix $\mathbf S$ in the middle contains no query. It can be built up while the text is read: for each new token, the product of its value and its key is added. This matrix is the *state* of the layer, and it replaces the cache. A layer that carries such a state from token to token is called *recurrent*.

In the running example, the state of a head has 128 × 128 numbers at every length of the text, and the 64 states of a layer take 4.2 MB. We assume 4 bytes for each number, because errors of rounding accumulate in a state. With 2 bytes, as in the calculation for Olmo’s hybrid [Merrill et al. 2026, Table 1], it would be half as large. The grouped cache reaches 4.2 MB after 1,024 tokens. At 128K tokens it is 128 times larger.

> **Calculation.** State and cache of one layer: State: 64 heads × 128 × 128 numbers × 4 bytes = 4.2 MB; Grouped cache: 4.2 MB ÷ 4,096 bytes = 1,024 tokens; 131,072 ÷ 1,024 = 128

If all keys are perpendicular to each other, the query for one key returns exactly its value, because all other terms of the sum are zero. But a space with 128 dimensions has room for only 128 mutually perpendicular directions. The number of keys that can be stored without interference is limited by the dimension [Yang et al. 2024a, Section 1 Introduction]. With thousands of tokens, the keys overlap, and each answer contains parts of other values. The softmax avoids this, since it can give almost all weight to one token, however many others there are.

**To remember.** Without the softmax, the cache collapses into a matrix of fixed size. The price is interference: above a certain number of facts, each answer contains parts of others.

### Forgetting and overwriting

A memory that only adds becomes less useful with every token, so two improvements have been introduced. The first is *forgetting*. Before each new token, the state is multiplied by a number between 0 and 1, called a gate, which the layer computes from the token. Old content fades. The weakness is that all stored facts are forgotten equally [Yang et al. 2024a, Section 1 Introduction], including those that are still needed.

The second is *overwriting*, known as the delta rule. Before a new value is written, the layer reads what is already stored under its key, and removes it. In this way it changes only a single fact at a time [Yang et al. 2024a, Section 1 Introduction]. A repeated or corrected statement replaces the old one and does not add to it.

The two complement each other. Forgetting clears the whole memory quickly, for example when a new topic begins, and overwriting corrects a single fact. *Gated DeltaNet* combines them, and *Kimi Delta Attention* (KDA) refines the combination, with a gate of its own for each dimension of the key [Team et al. 2025c, Section 1 Introduction]. Figure 5 shows the difference in a small memory with room for eight facts.

**Figure 5.** Only the rule that removes the old value first replaces a fact cleanly. A memory with room for eight facts has stored eight, and then receives a new value for fact 3. The bars show what is read back for each fact. With simple addition, the old value stays and the new one is added to it. With forgetting, the old value fades slowly, and so do all other facts. With overwriting, only fact 3 changes. *Try:* write further new values for fact 3. *Simplified:* the keys are perpendicular, the gate is 0.9 at every step, and the rate of overwriting is 1. In a model, both are computed from each token.

**To remember.** Forgetting clears the memory as a whole, overwriting replaces one fact. Gated DeltaNet and KDA combine both, and learn when to apply each.

The update rules in one formula

For one head, let $\mathbf S$ be the state, $\mathbf k$ and $\mathbf v$ the key and the value of the new token, $\alpha$ the gate, and $\beta$ the rate of overwriting, both between 0 and 1. With a key of length 1, all rules of the following list except the last are special cases of

$$
\mathbf S_\text{new} = \alpha\,\mathbf S\,(I - \beta\,\mathbf k\,\mathbf k^\top) + \beta\,\mathbf v\,\mathbf k^\top .
$$

The bracket removes from the state what is stored under $\mathbf k$. The last term writes the new value.

- *Linear attention* omits the bracket and sets $\alpha = \beta = 1$.
- *Forgetting* omits the bracket, sets $\beta = 1$, and lets the layer choose $\alpha$. Mamba-2 and similar layers belong here.
- *Overwriting*, or DeltaNet, sets $\alpha = 1$ and lets the layer choose $\beta$.
- *Gated DeltaNet* lets the layer choose both.
- *KDA* replaces the single number $\alpha$ by one gate for each dimension of the key. With these gates in a vector $\boldsymbol\alpha$, the product $\alpha\,\mathbf S$ in the formula becomes $\mathbf S\,\mathrm{Diag}(\boldsymbol\alpha)$, which multiplies each column of the state by its own gate.

With $\beta = 1$ and $\alpha = 1$, the query $\mathbf k$ afterwards returns exactly $\mathbf v$, whatever was stored before. The sources are the papers on Gated DeltaNet and Kimi Linear (Yang et al. 2024a) (Team et al. 2025c).

**To remember.** The rules differ only in which of the two coefficients a layer may choose, and in whether the old value is removed.

### Saving, loss, and evidence

**What it saves.** Bytes held and bytes read, which no longer depend on the context. In training and prefill, the operations grow in proportion to the length and not to its square.

**What is lost.** Exact retrieval of arbitrary details. What was not written, or has been overwritten, cannot be recovered, even if a later question makes it important.

**Evidence.** The authors of Gated DeltaNet compared purely recurrent models with a Transformer in tasks that require recalling facts from the context. With texts cut to 2K tokens [Yang et al. 2024a, Table 4], the best two of six recurrent models, Mamba-2 and Gated DeltaNet, reached 29.8 and 30.6 [Yang et al. 2024a, Table 4], the other four at most 26.2 [Yang et al. 2024a, Table 4], and the Transformer 37.0 [Yang et al. 2024a, Table 4]. In an easy search for a hidden pass key, Gated DeltaNet still reached 91.8 at 8K tokens [Yang et al. 2024a, Table 2]. In the search for a number in a long text, it fell from 92.2 at 4K tokens to 29.6 at 8K [Yang et al. 2024a, Table 2]. No such loss is reported in general tests with short texts. The authors of Mamba, a recurrent layer with forgetting, report that their model with 3 billion parameters outperforms Transformers of the same size [Gu and Dao 2023, Abstract]. The Kimi team, whose own layer is of this type, considers the limitation fundamental: retrieval from long contexts remains the main bottleneck of pure linear attention [Team et al. 2025c, Section 4 The Kimi Linear Model Architecture, ‘Hybrid model architecture’].

**Scale.** The comparisons of retrieval used 1.3 billion parameters and contexts of at most 8K tokens. We hold no comparison of a purely recurrent language model with attention at the scale of current large models.

**To remember.** A fixed memory makes long contexts cheap and exact retrieval unreliable. The direct evidence is from small models, but the capacity limit follows from the method itself.

#### State space models and memories trained at use (research level)

*Mamba* came to a similar layer from another direction, the theory of dynamical systems. Its state is updated by coefficients that depend on the token, and its cost grows linearly with the length of the sequence [Gu and Dao 2023, Abstract]. Mamba-2 showed that a restricted form of this layer is a kind of linear attention with a forgetting gate. In this form it can be computed with matrix products, which made it 2 to 8 times faster [Dao and Gu 2024, Abstract] than its predecessor.

A second line of work regards the state as a small model that is trained while the text is read. Writing a fact with the delta rule is one step of gradient descent on the error of recalling it. Then the memory need not be a matrix. In layers with *test-time training*, the hidden state is itself a model, and the update rule is a step of learning [Sun et al. 2024b, Abstract]. A later method, TTT-E2E, adds no such layer. It is a Transformer with sliding windows that continues to train its own weights on the text that it reads [Tandon et al. 2025, Abstract]. In models with 3 billion parameters, its loss followed that of full attention as the context grew, whereas the losses of Mamba-2 and Gated DeltaNet did not [Tandon et al. 2025, Abstract]. A low loss did not imply exact retrieval: in searches for hidden facts, full attention was far ahead of all other designs, TTT-E2E included [Tandon et al. 2025, Section 3.5 Needle in a Haystack]. All three designs in this comparison also contained sliding windows. We hold no comparison at larger scale.

## 5. Recurrent layers on parallel hardware

**In short.** A recurrent layer updates its state token by token, which is a poor fit for accelerators that compute large matrix products. The text is therefore divided into chunks. Within a chunk, the influence of its tokens on each other is computed with matrix products, and only the state at the end is passed on. The size of a chunk balances parallel work against additional operations.

A layer that needs few operations is not necessarily fast. Accelerators reach their peak only with large matrix products, in which many numbers are processed at the same time (see Lecture 1.1 §2). A state that depends on the previous state seems to require the opposite.

### Chunks

Generating text presents no difficulty, because the tokens come one after another in any case. The difficulty lies in training and prefill, where thousands of tokens are available together. Attention processes them in one matrix product. A recurrent layer in its simple form would have to take 131,072 steps in sequence, each of them small.

The solution uses the property that made the state possible: writing is mostly addition. Consider a chunk of 64 tokens. What a token in this chunk reads has two parts. One comes from the state at the beginning of the chunk, which is the same for all 64 tokens, so they can be read together in one matrix product. The other comes from the same chunk, namely from the earlier tokens in it and the token itself, and is a small attention over at most 64 tokens, again a matrix product. At the end, all contributions of the chunk are added to the state at once, and this state is passed on. In place of 131,072 small steps there are 2,048 larger ones, and the products inside a chunk run in parallel [Yang et al. 2024a, Section 2.1 Mamba2: Linear Attention with decay, ‘Chunkwise training’].

The size of the chunk is a compromise between fewer sequential steps and additional operations inside each chunk. It does not change the result, apart from rounding.

**To remember.** Chunks convert a recurrence into matrix products. Judge a recurrent layer by its measured speed in this form, since the number of operations alone is misleading.

Chunks for the delta rule

With simple addition, the updates of a chunk are independent of each other and can be summed. With the delta rule they are not, since each token first reads the state that the previous ones have left. Written out, the state after a chunk is

$$
\mathbf S_\text{end} = \mathbf S_\text{start}\,P + H, \qquad P = (I-\beta_1\mathbf k_1\mathbf k_1^\top)(I-\beta_2\mathbf k_2\mathbf k_2^\top)\cdots(I-\beta_C\mathbf k_C\mathbf k_C^\top),
$$

where $C$ is the size of the chunk and $H$ contains what its tokens have written. A product of this form can be written as $P = I - Y\,W^\top$, with two matrices of $C$ columns each. This is known from numerical linear algebra as the WY representation [Yang et al. 2024a, Section 1 Introduction], where it is used for products of reflections. The columns of $W$ are found one after another, but this needs only the keys of the chunk, and all chunks can be prepared at the same time. The passage through the chunks is then a sequence of matrix products. With gates, each factor is multiplied by its own $\alpha$, and the structure is preserved.

**To remember.** Overwriting can be processed in chunks because many small corrections in a row can be combined into one matrix product.

Operations compared with attention

The Kimi Linear report gives a count of operations for one head. For $T$ tokens, KDA needs $6T d_h^2 + 3TC d_h + TC^2$ [Team et al. 2025c, Section 6.3 Complexity Analysis, ‘Training flops’] operations with heads of $d_h$ numbers and chunks of $C$ tokens, and full attention $2T^2 d_h$.

With heads of 128 numbers, as in the running example, and chunks of 64 tokens, KDA requires 126,976 operations for each token and head, whatever the length. Attention requires 4 × 128 = 512 for each token that is read, as in §1. On average over a text, a token reads half of the $T$ tokens, which gives $256\,T$ operations for each token. Below 496 tokens, attention needs fewer operations. At 128K tokens it needs 264 times as many.

> **Calculation.** Operations for one head: KDA, for each token: 6 × 128² + 3 × 64 × 128 + 64² = 126,976; Attention, for each token: 2 × 128 × T = 256 × T; Equal at 126,976 ÷ 256 = 496 tokens; At 131,072 tokens: 256 × 131,072 ÷ 126,976 = 264

The measured gain is much smaller than this ratio. The model of the report is a hybrid, in which every fourth layer still has full attention (§6), so attention can become at most 4 times cheaper. The other parts of the model have to be computed as well. Prefill of the whole model was 2.3 times faster at 512K tokens and 2.9 times faster at 1M [Team et al. 2025c, Section 5.6 Efficiency Comparison, ‘Prefilling & Decoding speed’].

**To remember.** Ratios of operations between recurrent and full attention are large. Measured gains for whole models are far smaller, and appear only at long contexts.

## 6. Hybrid models

**In short.** A hybrid uses inexpensive layers for most of the model and full attention for the rest. The inexpensive layers have a sliding window or a recurrent state, and the full layers retrieve exact facts from the whole context. The cache shrinks roughly to the share of the full layers. At up to 48 billion parameters, hybrids equalled or exceeded full attention in several comparisons, most of them with short texts. MiniMax found clear deficits at a larger scale and at long contexts, measured for hybrids with windows, and returned to full attention. The evidence is therefore divided, and we found no equal comparison at a trillion parameters.

A recurrent layer keeps a general impression of a long text, and attention finds single facts in it. Not every layer has to be able to do both. The question is how many full layers a model needs, and how one would notice that there are too few.

### Division of labour between layers

In a hybrid, most layers have a memory of fixed size or a window. The remaining layers read the whole context. A frequent pattern is 3:1, three recurrent layers followed by one full layer. The states or windows serve what is needed all the time, such as the local structure of sentences and the current topic. The full layers serve the rare cases in which a certain fact has to be found.

With a 3:1 pattern, the running example has 60 recurrent layers and 20 full ones. The states of the 60 layers take 0.25 GB. The 20 full layers with grouped heads need 10.7 GB for 128K tokens. In total this is 11.0 GB in place of 42.9 GB, 3.9 times less. If the full layers use latent attention, 3.3 GB remain.

> **Calculation.** Cache of a 3:1 hybrid: States: 60 layers × 4.2 MB = 0.25 GB; Full layers, grouped: 20 × 131,072 × 4,096 bytes = 10.7 GB; Together 11.0 GB, and 42.9 GB ÷ 11.0 GB = 3.9; Full layers, latent: 20 × 131,072 × 1,152 bytes = 3.0 GB, together 3.3 GB

Two rules follow. At long contexts, the full layers dominate, and the saving approaches the ratio of all layers to full layers, here 4. More can be gained only by making the full layers cheaper with the methods of §1 to §3. At short contexts the state may even be larger than the cache that it replaces, which in the running example is the case below 1,024 tokens with grouped heads, and below 3,641 with latent attention.

**To remember.** At long contexts, the cache of a hybrid is the cache of its full layers. With one full layer in four, at most a factor of 4 is saved.

Ratios in published models

The table lists large models with open descriptions. It shows what teams chose, not what is best.

| Model         | Inexpensive layers                     | Inexpensive to full                                                                  |
|:--------------|:---------------------------------------|:-------------------------------------------------------------------------------------|
| MiniMax-01    | linear attention (Lightning Attention) | 7:1 [MiniMax et al. 2025a, Section 1 Introduction]                                   |
| Ling-2.6      | linear attention (Lightning Attention) | 7:1 [Li et al. 2026k, Section 2.1 Hybrid Linear Attention Retrofit]                  |
| Kimi K3       | KDA                                    | 69 layers to 24 [Team et al. 2026b, Table 1]                                         |
| MiMo-V2-Flash | window of 128 tokens                   | 5:1 [Xiaomi LLM-Core Team 2026 (MiMo-V2-Flash), Abstract]                            |
| Olmo 3        | window of 4,096 tokens                 | 3:1 [Olmo Team 2025 (Olmo 3), Section 3.2 Modeling and Architecture, ‘Architecture’] |

Kimi Linear tested the ratio directly in small models of 16 layers. The perplexity was 5.77 for full attention, 5.65 at 3:1, 5.70 at 7:1, and 5.82 at 15:1 [Team et al. 2025c, Table 1]. The authors conclude that 3:1 is best and that 7:1 is significantly worse [Team et al. 2025c, Section 5.2 Ablation on Key Components of Kimi Linear, ‘Hybrid ratio’]. In a similar study with another recurrent layer, Ant Group found 7:1 best [Li et al. 2026k, Section 2.1 Hybrid Linear Attention Retrofit, ‘2.1.2 Hybrid Ratio Selection’]. Perplexity says little about retrieval from long contexts, so neither test determines the ratio for such tasks.

**To remember.** The ratios of these models lie between about 3:1 and 7:1. They reflect the kind of layer, the tests used, and the intended context.

### Saving, loss, and evidence

**What it saves.** Bytes held and bytes read, by up to the ratio of all layers to full layers, and the same share of the operations of attention in training.

**What is lost.** Opportunities for retrieval. Facts that have to be combined in several steps require several full layers in succession, and a hybrid has fewer of them.

**Evidence.** The published results disagree, and the size of the model and the tests differ between them. The first four rows rest mostly on tests with short texts. The model in the first row has windows of 2K tokens in place of full layers, and its texts are cut to the same length, so the row does not test retrieval from beyond a window. The last is a task of RULER, a collection of retrieval tests at fixed lengths, with 128K tokens.

| Comparison                                                                                   | Size of the model | Result for the hybrid                                                              |
|:---------------------------------------------------------------------------------------------|:------------------|:-----------------------------------------------------------------------------------|
| Gated DeltaNet with windows of 2K tokens [Yang et al. 2024a, Section 4 Experiments, ‘Setup’] | 1.3B              | better at recalling facts: 39.0 and 40.1 [Yang et al. 2024a, Table 4] against 37.0 |
| Qwen, 3:1 with recurrent layers (Qiu et al. 2026c)                                           | 25B, 3B active    | better average: 53.8 against 49.9 [Qiu et al. 2026c, Table 1]                      |
| Kimi Linear, 3:1 (Team et al. 2025c)                                                         | 48B, 3B active    | better on MMLU-Pro: 51.0 against 47.2 [Team et al. 2025c, Table 3]                 |
| MiniMax-01, 7:1 (MiniMax et al. 2025a)                                                       | 28B, 5B active    | better on most tests [MiniMax et al. 2025a, Section 2.3 Module Ablations in MoE]   |
| MiniMax-M2, windows (Chen et al. 2026i)                                                      | 230B, 10B active  | worse at 128K tokens: 72 against 90 [Chen et al. 2026i, Table 2]                   |

The last row deserves attention. MiniMax had first published a hybrid, MiniMax-01, and then returned to full attention for MiniMax-M2. The team writes that it found no variant that reliably reached the quality of full attention in production [Chen et al. 2026i, Section 2.2 Model Design Choice, ‘2.2.2 Attention’]. During the development of the earlier hybrid, standard tests had shown no difference. At a larger scale, clear deficits appeared in reasoning over several steps [Chen et al. 2026i, Section 2.2 Model Design Choice, ‘2.2.2 Attention’]. The deficit also depends on the test: in the window experiments for MiniMax-M2, both designs were equal on MMLU, with 85.5 and 85.6 [Chen et al. 2026i, Table 2]. This experience concerns only the variants that MiniMax tested.

**Scale.** Very large hybrids are in use. Kimi K3 has 2.78 trillion parameters [Team et al. 2026b, Table 1]. Its report contains no comparison with a version that uses full attention only. Ant Group’s Ling-2.6 was converted from a model with one trillion parameters and full attention. It exceeds its predecessor in most tests, but only after about 9.6 trillion further tokens [Li et al. 2026k, Section 2.3 Pre-training Recipe, ‘2.3.2 Multi-Stage Training’] of training, so the effect of the design cannot be separated. The largest equal comparison that we hold is that of MiniMax, and its result was negative. It concerns windows. For recurrent layers, the largest comparison with published numbers is that of Kimi Linear, at 48 billion parameters.

**To remember.** The largest published comparison, with windows, favours full attention, and several smaller ones favour hybrids. Test a hybrid at large scale, on tasks that combine several facts from a long context.

#### Two hybrids with windows and their different results (research level)

MiniMax and Qwen both tested models that mix windows with full attention. MiniMax found a clear loss, and Qwen a small gain: 51.15 for the hybrid with windows, 49.87 for full attention [Qiu et al. 2026c, Table 1] as an average over short tests. The studies differ in several respects.

- *Tests.* In MiniMax’s results as well, the two designs are equal on MMLU and on RULER at 32K tokens. The deficit appears in RULER at 128K tokens [Chen et al. 2026i, Table 2].
- *Size.* Qwen’s models have 25 billion parameters, and MiniMax-M2 has 230 billion.
- *Training.* MiniMax continued the training of an existing model [Chen et al. 2026i, Section 2.2 Model Design Choice, ‘2.2.2 Attention’], whereas Qwen trained from the beginning. At Xiaomi, a hybrid with windows of 128 tokens in a model with 32 billion parameters equalled full attention on RULER at 32K tokens [Xiaomi LLM-Core Team 2026 (MiMo-V2-Flash), Table 3]. A larger window of 512 tokens was worse there.

The results are therefore compatible, and they caution against judging a design for long contexts by tests with short ones.

The savings are not the only possible reason for a hybrid. Olmo’s developers compared a hybrid with recurrent layers to their previous model, which uses windows, and found that it reached the same accuracy on MMLU with 49% fewer training tokens [Merrill et al. 2026, Section 1 Introduction]. The two runs used different mixtures of data [Merrill et al. 2026, A.1 Pretraining], so not all of the difference can be attributed to the design. The authors add that early runs with the old mixture showed similar trends [Merrill et al. 2026, A.1 Pretraining].

#### Consequences for serving (research level)

A state complicates the reuse of earlier computations. If two requests begin with the same text, an ordinary cache can be reused up to any token, because each entry belongs to one token. A state is a summary up to one particular position. It can be reused only if a copy was saved exactly there. Moonshot notes for Kimi K3 that the hybrid makes prefix caching more difficult [Team et al. 2026b, Section 5.4 Inference and Online Serving, ‘5.4.1 KDA-Aware Prefix Cache Management’]. Its software therefore saves states at regular positions, so that a shared beginning can be reused at every boundary of 512 tokens [Team et al. 2026b, Section 5.4 Inference and Online Serving, ‘Consistency under concurrent scheduling’]. MiniMax names immature software for linear and sparse attention [Chen et al. 2026i, Section 2.2 Model Design Choice, ‘2.2.2 Attention’] as a further reason for its return to full attention. Lecture 7.2 treats the reuse of caches in detail.

## 7. Comparing the designs

**In short.** On one server with eight H100s, the design of attention decides whether the running example can serve one user with a context of 128K tokens or more than a hundred. Smaller entries increase the number of users, selection increases the tokens per second for each of them, and hybrids increase the number of users again by the ratio of their layers. These are bounds calculated from sizes and bandwidths. They say nothing about quality, for which the evidence is strongest for latent attention and learned selection.

For a decision, all designs have to be calculated for the same task. This section compares first their cost, then the evidence on their quality, and derives a procedure from both.

### One server, seven designs

The model has 70 billion parameters and runs on a server with eight H100s. Of 640 GB of memory, 140 GB are taken by the weights, which leaves 500 GB for the caches. Every user has a context of 128K tokens. As in Lecture 1.1, two limits apply: the caches must fit into memory, and in each step the weights and the caches that are used have to be read. The last column gives the resulting upper bound on the tokens per second of all users together. Recurrent states count twice, because each step reads and writes them.

> **Calculation.** One row of the table, grouped heads: Users: 500 GB ÷ 42.9 GB = 11.6, so 11; Bytes in a step: 140 GB + 11 × 42.9 GB = 612 GB; Time: 612 GB ÷ 26.8 TB/s = 22.9 ms; Bound: 11 tokens ÷ 22.9 ms = 481 tokens per second; Recurrent states are read and written, so they count twice

| Design                                        | Cache of one user | Users that fit | Shortest step | Tokens per second, at most |
|:----------------------------------------------|------------------:|---------------:|--------------:|---------------------------:|
| Multi-head attention                          |          343.6 GB |              1 |       18.0 ms |                         55 |
| Grouped heads, as in Llama 3                  |           42.9 GB |             11 |       22.9 ms |                        481 |
| Multi-query attention                         |            5.4 GB |             93 |       23.9 ms |                      3,899 |
| Latent attention                              |           12.1 GB |             41 |       23.7 ms |                      1,730 |
| Latent attention with selection               |           13.5 GB |             37 |        7.4 ms |                      5,003 |
| Hybrid 3:1, full layers with grouped heads    |           11.0 GB |             45 |       24.1 ms |                      1,867 |
| Hybrid 3:1, full layers with latent attention |            3.3 GB |            152 |       25.2 ms |                      6,030 |

First, with the grouped heads that are common today, the server can hold only 11 users at this length. The memory is full, although the compute units are used for a small part of the time.

Second, holding and reading are separate limits. In all designs without selection, a full memory is read once for each step, which takes 18 to 25 ms. The selection holds slightly more than plain latent attention, but reads much less, so each user receives a token after 7.4 ms and not after 23.7. A service for many users therefore benefits most from smaller or fewer entries, and a service with fast answers from reduced reading.

Third, the methods multiply. The hybrid with latent attention combines two savings and holds nearly fourteen times as many users as the grouped design. DeepSeek-V4.1-Flash combines smaller entries, fewer entries, and selection.

The estimate assumes peak bandwidth, also for scattered entries. This favours the selection. If its entries arrived at only 4.5% of the peak (§3), its advantage in throughput over plain latent attention would fall from a factor of 2.9 to 1.7.

**To remember.** Users are limited by the bytes held, and speed by the bytes read. Calculate both for every design, at the context that the service requires.

Slow reading of scattered entries

The effect of a low bandwidth on the selection can be estimated with one published value. If the selected entries arrived at only 4.5% of the peak, the value that the LongCat team derived for its own accelerators (§3), the step would take 12.9 ms, and the bound would be 2,860 tokens per second. This bound is still higher than that of latent attention alone, but by a factor of 1.7 and not 2.9.

> **Calculation.** Slow reading of scattered entries: Weights and index: 140 GB + 37 × 80 × 17.3 MB = 191 GB, in 7.1 ms; Selected entries: 37 × 80 × 2.4 MB = 7.0 GB, at 4.5% of 26.8 TB/s in 5.8 ms; Together 12.9 ms, and 37 tokens ÷ 12.9 ms = about 2,860 tokens per second

**To remember.** Count the reading of selected entries separately, with a bandwidth measured for scattered reads on the intended machine.

### What the evidence supports

The following table collects the answers from the “Saving, loss, and evidence” subsections. It is a judgement about published reports, almost all of which come from the developers of the respective design. Sizes are total parameters, also for mixtures of experts.

| Method                       | What the model can no longer do                 | Largest comparison with a stronger form of attention | Result                                                                                                                    |
|:-----------------------------|:------------------------------------------------|:-----------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------|
| Shared heads                 | mark a token differently in each head           | about 7B parameters                                  | loss against separate heads. In another study, one shared key with wider heads equalled two at the same size of the cache |
| Latent attention             | keep more than some hundred numbers for a token | about 250B                                           | equal or better on most tests                                                                                             |
| Entries shared by layers     | record a text anew in each layer                | small models                                         | loss in the one comparison that we hold                                                                                   |
| Learned selection            | use tokens that the indexer overlooks           | 560B, converted late in training                     | about equal                                                                                                               |
| Purely recurrent             | find arbitrary facts in a long text             | 1.3B for retrieval, 3B for general tests             | clear loss in retrieval, none reported in general tests                                                                   |
| Hybrid with windows          | search the context in every layer               | 230B                                                 | loss beyond 32K tokens, equal or better in most smaller comparisons                                                       |
| Hybrid with recurrent layers | search the context in every layer               | 48B                                                  | better, mostly on short texts, but a deficit at larger scale reported without numbers                                     |

The two designs with the best record are latent attention and learned selection, both of which keep an entry for every token. Keeping every token is not sufficient, however, since shared heads do so as well and lost quality in the comparison with separate heads. If tokens are summarised or discarded, the results depend on the size of the model and on the test.

The only independent results at large scale that we found are the tests of long contexts for DeepSeek-V3.2 (§3), known to us from DeepSeek’s own report. We found no comparison that reports the variation between repeated training runs, although in models with one billion parameters it can reach 2 points (see Lecture 3.0 §6).

**To remember.** The evidence is best for latent attention and for learned selection. For all other designs, the loss has to be measured with the intended model, context, and task.

### Choosing a design

The following order asks the inexpensive questions first and adopts the best-supported savings first.

1.  **Determine the context.** Estimate how many tokens the typical request contains, and not only the maximum that is to be offered. Below a few thousand tokens, selection and recurrent states save little or nothing.
2.  **Calculate both limits.** Determine for the intended machine how many users fit, and how long a step takes, as in the table above.
3.  **Make the entries smaller first.** Among these designs, latent attention has the better evidence: it equalled or exceeded separate heads on most tests at up to about 250 billion parameters, although the largest pair was compared early in training. Shared heads are simpler and widely used, but strong sharing lowered the scores in the comparison with separate heads.
4.  **If the step is too slow, add a selection.** It was compared with full attention at up to 560 billion parameters, with about equal results, in a model that was converted late in training. Whether it reaches the calculated speed depends on how fast the hardware reads scattered entries.
5.  **If the memory is still full, consider a hybrid or shared entries.** Here the evidence is weaker. Hybrids with windows lost at 128K tokens in a model with 230 billion parameters, hybrids with recurrent layers have comparisons at up to 48 billion, and shared entries only in small models.
6.  **Test what may be lost.** Compare with full attention at the largest affordable size, with tasks that search for several facts and combine them, and at the full length. MiniMax detected the deficits of its hybrids only at larger scale and in long contexts.

**To remember.** Adopt first the savings that were compared at large scale, latent attention and learned selection. Test every saving at the intended context, and those with weaker evidence also at the intended scale.

## 8. Summary

Attention compares each token with all earlier ones. During generation, reading the cache of their keys and values limits the speed at long contexts, and its size limits the number of users.

- *Smaller entries.* Shared heads and latent attention reduce the bytes of a token and keep every token available. Latent attention needs 28% of the bytes of the grouped design in the running example.
- *Fewer entries.* Several tokens or layers share an entry. The savings multiply, but there is little public evidence on what is lost.
- *Reading a part.* A learned selection reads an index and a few thousand entries. At 128K tokens it reads 7.7 times less in the example, but it saves no memory, and at long contexts the index dominates.
- *A memory of fixed size.* Recurrent layers have the same cost at every length. They cannot store an unlimited number of separate facts, and purely recurrent models have been weaker at retrieval, although their developers report no loss in general tests.
- *Hybrids.* A few full layers retrieve what the others have not kept. The cache shrinks at most by the ratio of all layers to full layers. The evidence is divided: gains in smaller models, and a clear loss at long contexts in the largest comparison, which concerned windows.

**To remember.** Two calculations and one experiment precede a decision: the bytes held, the bytes read, and a test of retrieval at the intended scale and length.

## 9. Open questions

- **At which scale does a hybrid begin to lose?** MiniMax observed a loss that small models had not shown. Kimi K3 uses a hybrid at 2.78 trillion parameters, without a published comparison.
- **Which test on a small model predicts the loss of a large one?** MiniMax calls its own proxy tests fragile [Chen et al. 2026i, Section 2.2 Model Design Choice, ‘2.2.2 Attention’].
- **How much may layers share?** The studies in §2 and §3 range from no measurable loss to a clear one. They differ in what is shared, entries or selections, and in how the sharing layers are chosen.
- **What remains of these designs at one million tokens?** Many of the comparisons that we hold end at 128K tokens or below, although models with much longer contexts are in use.

**To remember.** The costs of the designs can be calculated. What they lose at large scale and full length is largely unpublished.

## 10. Check yourself

**Explain**

1.  Why can the keys and values of earlier tokens be stored, and why are the queries not stored?
2.  In latent attention the keys of the single heads are never computed during decode. Which rearrangement makes this possible?
3.  Why does a learned selection of 2,048 tokens out of 131,072 not reduce the bytes read by a factor of 64?

**Estimate**

4.  Repeat the main calculation of §7 for a context of 32,768 tokens. How many users fit with grouped heads, and with latent attention? How large is the upper bound in tokens per second for the grouped design?
5.  A model has 48 layers and a cache of 4,096 bytes for each token and layer. Every sixth layer is a full layer. The others are recurrent, with a state of 4 MB each. How large is the cache at 100,000 tokens, with and without the hybrid?

**Diagnose**

6.  A team adds a learned selection to a model with grouped heads. The time for each token falls, but the server accepts fewer users than before. What has happened, and what would help?
7.  A hybrid equals full attention on MMLU and in a search for a single fact at 32K tokens. Users complain about errors in long documents. Which tests were missing?

**Decide**

8.  A service answers questions of about 1,000 tokens. A colleague proposes to replace latent attention by a hybrid with recurrent layers, in order to save memory. What do you answer?

Answers

1.  A token reads only tokens before it. Its keys and values therefore do not change when later tokens arrive, and they are needed at every later step. A query is used only at the step of its own token.
2.  The product of query, expansion matrix, and latent can be evaluated in any order. The matrix is applied to the one query of the new token, and not to all stored latents.
3.  The index has to be read for all 131,072 tokens. It has 132 bytes for each token, compared with 1,152 for a full entry, so the saving cannot exceed a factor of about 9.
4.  The caches are a quarter as large: 10.7 GB with grouped heads and 3.0 GB with latent attention. This gives 46 and 165 users. With grouped heads, one step reads 140 GB of weights and 494 GB of caches, which takes 23.7 ms, and the bound is about 1,945 tokens per second. [Calculation: Question 4: Grouped: 32,768 × 327,680 bytes = 10.7 GB, and 500 ÷ 10.74 = 46.6; Latent: 32,768 × 92,160 bytes = 3.0 GB, and 500 ÷ 3.02 = 165.6; Step: (140 GB + 46 × 10.74 GB) ÷ 26.8 TB/s = 23.7 ms; 46 ÷ 23.7 ms = about 1,945 tokens per second]
5.  Without the hybrid, 48 × 4,096 bytes × 100,000 = 19.7 GB. With it, 8 full layers need 3.3 GB and 40 states 0.16 GB, together 3.4 GB, or 5.7 times less. [Calculation: Question 5: Full attention: 48 × 4,096 × 100,000 = 19.7 GB; Hybrid: 8 × 4,096 × 100,000 + 40 × 4 MB = 3.4 GB; 19.7 GB ÷ 3.4 GB = 5.7]
6.  The selection reads less but still holds every entry and adds an index. Each user therefore occupies more memory. Smaller or fewer entries would help (§1 and §2).
7.  Tests that require several facts and their combination, at the length of the documents. In MiniMax’s comparison, the hybrid equalled full attention at 32K tokens and fell behind at 128K.
8.  At this length the change increases the memory. In the running example, a recurrent state occupies as much as 3,641 entries of latent attention with 4 bytes for each number, and as much as 1,820 with 2 bytes. Both exceed the 1,000 entries that it would replace. The reading of the weights dominates each step in any case, so the hybrid adds a risk to retrieval without a benefit.

## 11. Limits of the evidence

**In short.** The sizes of caches and the numbers of operations follow from the shape of a model and can be verified. The comparisons of quality come almost entirely from the developers of the designs, without a statement on the variation between runs. The running example is a calculation with a model that was never trained in most of its variants.

The statements in this lecture are of different strength.

- **Sizes are arithmetic.** The calculated values agree with the published ones for Llama 3.1 405B, DeepSeek-V3, and DeepSeek-V4.1-Flash.
- **Speeds in the running example are upper bounds.** They assume peak bandwidth and peak compute, a full server, and no communication between the accelerators. Real systems are slower, and not by the same factor for each design. Scattered reads and additional states are favoured by this assumption.
- **The variants of the running example do not exist.** The sizes of the latent and the index were taken from other models, and the 4 bytes for each number of the state are our assumption.
- **Comparisons of quality come almost entirely from the developers,** who also chose the tests and the baseline.
- **The tests cover little of what matters.** Many comparisons used short texts. Finding a single hidden fact is easier than combining several.

Sentences without a coloured underline are common engineering knowledge or our own summary.

**To remember.** Rely on the calculated sizes, treat calculated speeds as upper bounds, and read each comparison of quality with its size, its length, and its author in mind.

## Further reading

- DeepSeek-V2 (2024): the introduction of latent attention, with the comparisons in its appendix (DeepSeek-AI et al. 2024a).
- DeepSeek-V3.2 (2025): learned selection in a large model, in a short report (DeepSeek-AI 2025 (DeepSeek-V3.2)).
- Yang et al., *Gated Delta Networks* (2024): forgetting and overwriting, with tests of what each contributes (Yang et al. 2024a).
- Kimi Linear (2025): a hybrid from the choice of the ratio to its measured speed (Team et al. 2025c).
- The MiniMax-M2 report (2026): why a team returned to full attention (Chen et al. 2026i).

## References

- Bai et al. 2026. IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse. https://arxiv.org/abs/2603.12201
- Chen et al. 2026i. The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence. https://arxiv.org/abs/2605.26494
- Dao and Gu 2024. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. https://arxiv.org/abs/2405.21060
- DeepSeek-AI 2025 (DeepSeek-V3.2). DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. https://arxiv.org/abs/2512.02556
- DeepSeek-AI et al. 2024a. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. https://arxiv.org/abs/2405.04434
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Gu and Dao 2023. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. https://arxiv.org/abs/2312.00752
- Huawei 2026 (openPangu-2.0). openPangu-2.0: Towards Reliable and Efficient Agentic Reasoning. https://huggingface.co/openpangu/openPangu-2.0-Pro/blob/main/openPangu-2.0%20Tech%20Report.pdf
- Kimi Team 2025 (Kimi K2). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534
- Kwai Keye Team 2026. Kwai Keye-VL-2.0 Technical Report. https://arxiv.org/abs/2606.10651
- Lai et al. 2026b. MiniMax Sparse Attention. https://arxiv.org/abs/2606.13392
- Lai et al. 2026c. MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale. https://arxiv.org/abs/2612.07395
- Li et al. 2026k. Ling and Ring 2.6 Technical Report: Efficient and Instant Agentic Intelligence at Trillion-Parameter Scale. https://arxiv.org/abs/2606.15079
- Lu et al. 2025a. MoBA: Mixture of Block Attention for Long-Context LLMs. https://arxiv.org/abs/2502.13189
- Merrill et al. 2026. Olmo Hybrid: From Theory to Practice and Back. https://arxiv.org/abs/2604.03444
- MFlashKV (Xu et al. 2026). MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving. https://github.com/MiniMax-AI/MFlashKV/blob/main/docs/MFlashKV-MiniMax.pdf
- MiniMax et al. 2025a. MiniMax-01: Scaling Foundation Models with Lightning Attention. https://arxiv.org/abs/2501.08313
- NVIDIA 2026 (Nano Omni). Nemotron 3 Nano Omni: Efficient and Open Multimodal Intelligence. https://arxiv.org/abs/2604.24954
- Olmo Team 2025 (Olmo 3). Olmo 3. https://arxiv.org/abs/2512.13961
- Pope et al. 2022. Efficiently Scaling Transformer Inference. https://arxiv.org/abs/2211.05102
- Qiu et al. 2026c. On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability. https://arxiv.org/abs/2608.30320
- Rouhani et al. 2023. Microscaling Data Formats for Deep Learning. https://arxiv.org/abs/2310.10537
- Sun et al. 2024b. Learning to (Learn at Test Time): RNNs with Expressive Hidden States. https://arxiv.org/abs/2407.04620
- Tandon et al. 2025. End-to-End Test-Time Training for Long Context. https://arxiv.org/abs/2512.23675
- Team et al. 2025c. Kimi Linear: An Expressive, Efficient Attention Architecture. https://arxiv.org/abs/2510.26692
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Wang et al. 2026e. LatentIndex: Cross-Layer Sharing with Layer-Specific Selection for Sparse Attention. https://arxiv.org/abs/2610.04635
- Xiao et al. 2023. Efficient Streaming Language Models with Attention Sinks. https://arxiv.org/abs/2309.17453
- Xiaomi LLM-Core Team 2026 (MiMo-V2-Flash). MiMo-V2-Flash Technical Report. https://arxiv.org/abs/2601.02780
- Yang et al. 2024a. Gated Delta Networks: Improving Mamba2 with Delta Rule. https://arxiv.org/abs/2412.06464
- Yuan et al. 2025a. Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention. https://arxiv.org/abs/2502.11089
- Zan et al. 2026 (LongCat Sparse Attention). LongCat Sparse Attention: Taming the Lightning via Streaming-aware Hierarchical Cross-Layer Indexing. https://arxiv.org/abs/2608.01662
- Zhao et al. 2025a. Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures. https://arxiv.org/abs/2505.09343
