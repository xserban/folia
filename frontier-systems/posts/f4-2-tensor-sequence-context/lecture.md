# Tensor, sequence, and context parallelism

Source: https://xserban.github.io/folia/frontier-systems/posts/f4-2-tensor-sequence-context/ · Version 0.20 (2026-12-26) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grattafiori et al. 2024, Table 3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how several accelerators share the work of one layer and of one long sequence, and what they have to exchange. This lecture builds on Lectures 1.1, 1.2, and 4.1.*

## Introduction

Data parallelism distributes the data: every accelerator, or group of accelerators, processes its own tokens (see Lecture 4.1). In a large model this is not sufficient. A single layer can be so large that one accelerator needs too long to compute it, and its weights and activations occupy more memory than one accelerator has. Several accelerators then have to process the same tokens together and share the work of each layer.

There are three ways to divide this work. *Tensor parallelism* divides the weight matrices, so that every accelerator multiplies the same tokens by a part of each matrix. *Context parallelism* divides the sequence, so that every accelerator processes some of the tokens through the whole layer. Between the two stands *sequence parallelism*, an addition to tensor parallelism that divides the tokens only in those parts of a layer in which the matrices are not involved.

Every division separates numbers that belong together in some later operation. After a matrix product, for example, each accelerator may hold only a part of a sum. The missing parts have to be exchanged, in every layer and for every sequence, and the next operation often has to wait for them. The decisive questions are therefore the same as in Lecture 4.1: which tensors are divided, when are they exchanged, what does this cost, and when can the exchange proceed while the accelerator computes?

Lecture 1.1 introduced tensor parallelism with an estimate. This lecture follows the division in detail, first in a very small matrix product and then in a model with 405 billion parameters.

**Outline.** The background section recalls three properties of attention and defines the running example. §1 divides the matrices of a layer, and calculates the cost of the exchange. §2 adds sequence parallelism, which reduces the memory for activations. §3 divides long sequences over several servers. §4 describes a second way to do this, by attention heads, and §5 considers two newer kinds of attention, which exchange other data. §6 brings the decisions into an order.

**To remember.** A layer can be divided by its weights, its tokens, or its attention heads. Each division determines which numbers have to be exchanged afterwards.

## Background: attention and the running example

**In short.** Attention heads work independently of each other, keys and values can be much smaller than queries, and a token reads only the tokens before it. These three properties determine what the methods of this lecture have to exchange. The running example is Llama 3 405B, with eight GPUs for each layer.

### Three properties of attention

In attention, each token compares its *query* with the *keys* of other tokens. The scores are converted into weights, and the output is the average of the *values* with these weights (Lecture 3.2 explains this with an example). Three properties matter here.

- **Heads are independent.** A layer performs many such computations side by side, the attention heads. A head needs no result of another one. Only the last matrix product of attention combines their outputs.
- **Keys and values can be small.** In grouped-query attention, several query heads share one head of keys and values. Llama 3 405B has 128 query heads and 8 key-value heads, so the keys of a token are a sixteenth as large as its queries.
- **A token reads only earlier tokens and itself.** This rule is called the causal mask. The first token of a sequence reads one token, and the last one reads all, so about half of all possible comparisons are required.

**To remember.** Heads can be computed separately. A token needs the keys and values of all earlier tokens, but not their queries.

### The running example

We continue with the run that Lecture 4.1 §3 introduced. Llama 3 405B has 126 layers of width 16,384, 128 query heads, 8 key-value heads, and a feed-forward network of width 53,248 [Grattafiori et al. 2024, Table 3]. It was trained on H100 servers with eight GPUs each. In its first layout, 8 GPUs share each layer, 16 stages share the stack of layers, and 64 groups process different data, on 8,192 GPUs together [Grattafiori et al. 2024, Table 4]. A sequence has 8,192 tokens, and each of the 64 groups processes 32 sequences in a step. We consider one sequence at a time.

The rates are those of Lecture 4.1. For expected times we calculate with half the peak rate of an H100, 494.5 TFLOP/s. This is an assumption. Between servers, each GPU has 50 GB/s. Inside a server, the links are rated at 450 GB/s. An all-reduce measured on such a server reached close to 370 GB/s, but only with very large buffers [How to Scale Your Model, Ch. 12, ¶85], and around 150 GB/s with a buffer of 58 MB [How to Scale Your Model, Ch. 12, ¶86]. The buffers of this lecture have 134 or 268 MB. We found no measurement for this size, so we state the times for both rates.

**To remember.** The example has 126 layers of width 16,384 and 8,192 tokens in a sequence. Eight GPUs share a layer, at 494.5 TFLOP/s each and 150 to 370 GB/s inside the server.

Symbols, and names with two meanings

The open text explains each quantity in words. The few formulas use the symbols of Lecture 1.1 and some new ones.

| Symbol          | Meaning                                           | In the example |
|:----------------|:--------------------------------------------------|:---------------|
| $s$, $h$  | tokens in a sequence, width                       | 8,192, 16,384  |
| $a$, $n_{kv}$  | query heads, key-value heads                      | 128, 8         |
| $d_{\mathrm{head}}$          | numbers in a query or key of one head             | 128            |
| $t$          | members of a tensor-parallel group                | 8              |
| $p_{\mathrm{cp}}$          | members of a context-parallel group (§3)          | 1 or 16        |
| $N_{\mathrm{layer}}$          | parameters of one layer                           | 3.19 billion   |
| $e$          | bytes for each number                             | 2              |
| $P_{\mathrm{eff}}$, $B$ | compute rate that is reached, bandwidth of a link |                |

Two names are used differently in the literature. “Sequence parallelism” in this lecture has the meaning of Megatron-LM, a program library by NVIDIA for training large models (§2). In papers on DeepSpeed-Ulysses, USP, and LoongTrain, it denotes any division of the sequence, which is called context parallelism here and in the reports on Llama 3 and Megatron-Core. “Rank” is the name that programs use for a member of a group.

**To remember.** Check whether “sequence parallelism” in a paper includes attention. If it does, it means context parallelism.

## 1. Dividing the matrices of a layer

**In short.** Tensor parallelism divides every weight matrix of a layer over a group of accelerators, all of which process the same tokens. The first of two successive matrices is divided by its results, so that each member obtains complete values. The second is divided by its inputs, so that each member obtains partial sums, which have to be added up. A layer requires two such sums in the forward pass and two in the backward pass. For Llama 3 405B and eight GPUs, the sums take 19 to 47% of the time of the forward computation inside a server. If every GPU were in a different server, they would take longer than the computation.

A layer consists mainly of matrix products. A matrix can be cut between its columns or between its rows. Both cuts reduce the work of each accelerator by the same factor, but only one of them leaves complete results.

### A small matrix product

The feed-forward network of a layer contains two matrix products in succession, with an activation function between them. The first product maps each token to a longer vector, the activation function changes each number separately, and the second product maps the result back to the original width. The following example has the same structure with very few numbers.

Let there be two tokens with two numbers each. Every row of the matrix $X$ is a token. The first weight matrix $A$ has a row for each of the two inputs and a column for each of the four results:

$$
X = \begin{pmatrix} 1 & 2 \\ 3 & -1 \end{pmatrix}, \quad
A = \begin{pmatrix} 1 & 0 & 2 & -1 \\ 1 & 2 & -1 & 1 \end{pmatrix},
$$

$$
XA = \begin{pmatrix} 3 & 4 & 0 & 1 \\ 2 & -2 & 7 & -4 \end{pmatrix}.
$$

The activation function replaces negative numbers by zero. The second matrix $B$ then has four inputs and two results:

$$
Y = \begin{pmatrix} 3 & 4 & 0 & 1 \\ 2 & 0 & 7 & 0 \end{pmatrix}, \quad
B = \begin{pmatrix} 1 & 2 \\ 1 & 0 \\ 0 & 1 \\ 3 & 1 \end{pmatrix},
$$

$$
YB = \begin{pmatrix} 10 & 7 \\ 2 & 11 \end{pmatrix}.
$$

Two GPUs now share the work. Each holds half of $A$ and half of $B$, and both have the complete tokens $X$.

**The first matrix is divided by its results.** GPU 1 receives the first two columns of $A$, and GPU 2 the last two. A column contains everything that is needed for one result. GPU 1 therefore computes the first two columns of $XA$ completely, and GPU 2 the other two. The activation function treats each number separately, so each GPU can apply it to its own results. No exchange has been necessary so far.

**The second matrix is divided by its inputs.** Its four inputs are the four columns of $Y$, of which GPU 1 holds the first two and GPU 2 the last two. Accordingly, GPU 1 receives the first two rows of $B$, and GPU 2 the last two. Every result of this product is a sum over all four inputs, but each GPU can add up only its own two terms:

$$
\underbrace{\begin{pmatrix} 7 & 6 \\ 2 & 4 \end{pmatrix}}_{\text{GPU 1}} +
\underbrace{\begin{pmatrix} 3 & 1 \\ 0 & 7 \end{pmatrix}}_{\text{GPU 2}} =
\begin{pmatrix} 10 & 7 \\ 2 & 11 \end{pmatrix}.
$$

Neither GPU has a single correct result before the addition. In the terms of Lecture 1.5 §2, the values are *partial*. An all-reduce adds them up and gives the total to both GPUs, which requires an exchange of all four numbers (Figure 1).

> **Calculation.** Token 1, with the matrices divided over two GPUs: Intermediate results: 1 × (1, 0, 2, −1) + 2 × (1, 2, −1, 1) = (3, 4, 0, 1), all kept because none is negative; GPU 1: 3 × (1, 2) + 4 × (1, 0) = (7, 6); GPU 2: 0 × (0, 1) + 1 × (3, 1) = (3, 1); Sum: (7, 6) + (3, 1) = (10, 7)

**Figure 1.** A product of two matrices on two GPUs. The colour shows which GPU holds a number. The first matrix is divided by its results and the second by its inputs, so a single sum at the end completes the calculation. *Try:* divide the first matrix by its inputs. Each GPU then holds partial values before the activation function, and a second sum is required there. If it is omitted, three of the eight intermediate results are wrong, among them the first of token 2, which is 3 in place of 2. *Simplified:* two tokens and two GPUs. In the running example, the tokens have 16,384 numbers and eight GPUs share the matrices.

**Why not divide the first matrix by its inputs as well?** GPU 1 would then multiply only the first number of each token, and GPU 2 only the second. For token 2, GPU 1 obtains (3, 0, 6, −3) and GPU 2 obtains (−1, −2, 1, −1). These are partial values, and the activation function cannot be applied to them, because it is not linear: replacing negative numbers by zero before the addition gives (3, 0, 7, 0), whereas the correct result is (2, 0, 7, 0). A sum would be needed before the activation function [Shoeybi et al. 2019, Section 3 Model Parallel Transformers], in addition to the one at the end. This is the reason why the authors of Megatron-LM divided the first matrix by its results and the second by its inputs. The pair requires only one all-reduce in the forward pass [Shoeybi et al. 2019, Section 3 Model Parallel Transformers].

> **Calculation.** Token 2, with the first matrix divided by its inputs: GPU 1: 3 × (1, 0, 2, −1) = (3, 0, 6, −3), after the activation function (3, 0, 6, 0); GPU 2: −1 × (1, 2, −1, 1) = (−1, −2, 1, −1), after the activation function (0, 0, 1, 0); Added too late: (3, 0, 7, 0). Correct: (3 − 1, 0 − 2, 6 + 1, −3 − 1) = (2, −2, 7, −4), after the activation function (2, 0, 7, 0)

The same rule applies to every matrix product, however large.

| The matrix is divided                            | Each member needs           | Each member obtains                     | Exchange, forward                         | Exchange, backward                                  |
|:-------------------------------------------------|:----------------------------|:----------------------------------------|:------------------------------------------|:----------------------------------------------------|
| by its results (columns), called column-parallel | the complete input          | complete values for some of the results | none until an operation needs all results | a sum over the group, for the gradient of the input |
| by its inputs (rows), called row-parallel        | only its shard of the input | partial sums for all results            | a sum over the group                      | none                                                |

**To remember.** Divide the first of two matrices by its results and the second by its inputs. No exchange is needed between them, and one sum at the end completes both.

### The backward pass

In the backward pass, each accelerator requires the gradient of the loss with respect to the tokens $X$, so that it can be passed on to the preceding layer. An input of a layer influences all of its results. In the small example, both numbers of token 1 contribute to all four intermediate results, of which GPU 1 holds two and GPU 2 the other two. Each GPU can therefore compute only the part of the gradient that comes through its own results, and the two parts have to be added up.

The roles of the two matrices are thus exchanged. The second one, whose results had to be added up in the forward pass, needs no exchange in the backward pass. The first one, which needed none before, now requires a sum. Each pair of matrices causes one sum in each direction. The gradients of the divided weights need no exchange within the group, because each GPU computes them for exactly the weights that it holds.

**To remember.** A matrix that needs no sum in the forward pass needs one in the backward pass, and the reverse.

The gradient of the small example

The sum in the backward pass can be verified with the numbers from above. We ask how the first result of token 1, which is 10, changes if the two inputs of this token change.

This result is $3 \times 1 + 4 \times 1 + 0 \times 0 + 1 \times 3 = 10$. Its gradient with respect to the four intermediate results is the first column of $B$, or (1, 1, 0, 3). All four numbers are known without an exchange: each GPU reads two of them from its own rows of $B$. The activation function passes the gradient on wherever the intermediate result is positive. The third is zero, and its gradient is zero in any case.

The next step multiplies by $A$. GPU 1 uses its two columns and obtains 1 × (1, 1) + 1 × (0, 2) = (1, 3). GPU 2 obtains 0 × (2, −1) + 3 × (−1, 1) = (−3, 3). The sum is (−2, 6). It can be tested directly: if the second input rises from 2 to 2.001, the result rises from 10 to 10.006.

**To remember.** Each GPU obtains only the part of the gradient that passes through its own results.

### Attention divided by heads

Attention also contains two successive matrix products. The first one computes queries, keys, and values from the tokens. The comparison of queries and keys and the averaging of the values follow. The second one, the *output projection*, combines the results of all heads.

The same pair of divisions applies. The first matrices are divided by their results, and the cut is placed between heads, so that each head is computed on one GPU [Shoeybi et al. 2019, Section 3 Model Parallel Transformers]. The heads are independent, so the comparison requires no exchange. The output projection is divided by its inputs, and its partial results are added up. A layer therefore needs two sums in the forward pass and two in the backward pass [Shoeybi et al. 2019, Section 3 Model Parallel Transformers], one for attention and one for the feed-forward network.

The division by heads limits the size of the group. Each member needs a whole number of query heads, and also the keys and values that these heads read.

In Llama 3 405B with eight members, each GPU has 16 of the 128 query heads and exactly one of the 8 key-value heads. With 16 members, two GPUs would have to hold copies of the same key-value head.

**To remember.** Attention is divided between its heads. With more members than key-value heads, keys and values have to be copied.

### The cost in a large layer

Two quantities determine whether the division is worthwhile: the time of the matrix products on one member, and the time of the sums.

**Computation.** One layer of Llama 3 405B has 3.19 billion parameters. (Its feed-forward network has two first matrices side by side, whose results are multiplied number by number. Both are divided by their results.) A forward pass requires two operations for each parameter and token (see Lecture 1.1 §1). Divided over eight GPUs, a sequence of 8,192 tokens takes

> **Calculation.** Parameters of one layer: Queries and output of attention: 2 × 16,384 × 16,384 = 0.54 billion; Keys and values: 2 × 16,384 × 8 × 128 = 0.03 billion; Feed-forward network, three matrices: 3 × 16,384 × 53,248 = 2.62 billion; Sum: 3.19 billion, and 126 layers have 402 billion

$$
\frac{2 \times 3.19\cdot10^{9} \times 8{,}192}{8 \times 494.5\cdot10^{12}/\text{s}} = 13.2\ \text{ms}.
$$

The comparison of queries and keys and the averaging of the values would add 0.6 ms, which we omit here.

**Exchange.** Each sum covers one vector of 16,384 numbers for each token. With 2 bytes for each number, the buffer has

$$
8{,}192 \times 16{,}384 \times 2\ \text{bytes} = 268\ \text{MB}.
$$

In a ring of eight, a GPU sends 1.75 times the buffer (see Lecture 1.1 §4), or 470 MB. The two sums of the forward pass amount to 940 MB. At 370 GB/s they take 2.5 ms, and at 150 GB/s 6.3 ms.

> **Calculation.** One layer and one sequence, forward: Computation: 2 × 3.19 billion × 8,192 ÷ 8 ÷ 494.5 TFLOP/s = 13.2 ms; Buffer of one sum: 8,192 × 16,384 × 2 bytes = 268 MB; Sent by each GPU: 1.75 × 268 MB = 470 MB for a sum, 940 MB for two; At 370 GB/s: 2.5 ms, and at 150 GB/s: 6.3 ms

The time depends strongly on the links, as the table shows.

| Bandwidth for each GPU                        | Two sums | Compared with 13.2 ms of computation |
|:----------------------------------------------|---------:|-------------------------------------:|
| 450 GB/s, data sheet, lower bound of the time |   2.1 ms |                                  16% |
| 370 GB/s, measured with very large buffers    |   2.5 ms |                                  19% |
| 150 GB/s, measured with 58 MB                 |   6.3 ms |                                  47% |
| 50 GB/s, each member in a different server    |  18.8 ms |                                 142% |

The ratio in the last column has two properties that help to estimate other cases. First, it does not depend on the number of tokens, because twice as many tokens double both the computation and the exchange. Second, it falls with the width of the model. The parameters of a layer increase with the square of the width, and the buffer only in proportion to it. For the model of Lecture 1.1, with half the width, the ratio is almost twice as high.

**The whole step.** With 16 stages for 126 layers, a GPU holds a part of at most eight layers. For 32 sequences, it takes part in 4 × 8 × 32 = 1,024 sums, which take 1.3 to 3.2 s. The step as a whole takes about 11.6 s at the reported compute rate. These values do not fit together with the reported step. At half the peak rate, the matrix products alone take 10.1 s, and with 3.2 s of sums the total would be 13.3 s. Even 1.3 s of sums would leave almost no time for the exchange between the groups and the idle time of the pipeline.

> **Calculation.** The exchange inside the layers in one step: 4 sums × 8 layers × 32 sequences = 1,024; 1,024 × 0.470 GB = 481 GB for each GPU; ÷ 370 GB/s = 1.3 s, ÷ 150 GB/s = 3.2 s; Computation at half the peak rate: 3 × 13.2 ms × 256 = 10.1 s, and at the peak rate 5.1 s; Whole step: 6 × 405 billion × 16.8 million tokens ÷ (8,192 × 430 TFLOP/s) = 11.6 s

**The assumption that is probably wrong.** We consider the compute rate the most likely fault, because even with the fast links the estimate leaves too little time. The matrix products probably ran faster than at half the peak rate. If the sums took 3.2 s, the products would need at least 60% of it. At 60% of the peak rate, the shares in the table would be a fifth higher, 23% at 370 GB/s and 57% at 150 GB/s. This is our inference, since the report does not give the parts of the step.

The next product has to wait for every sum, unless a program divides the products into smaller pieces and overlaps both (see Lecture 1.3 §5).

**To remember.** Compare the time of two sums with the time of the matrix products. The number of tokens cancels, whereas a wider layer, a smaller group, and faster links reduce the ratio.

The ratio as a formula

The ratio of exchange and computation can be written in a form that shows all dependencies. The two sums of the forward pass take

$$
T_{\mathrm{sum}} = 2 \times 2\,\frac{t-1}{t}\,\frac{s\,h\,e}{B},
$$

and the matrix products take $T_{\mathrm{mat}} = 2\,s\,N_{\mathrm{layer}}/(t\,P_{\mathrm{eff}})$. Dividing the two gives

$$
\frac{T_{\mathrm{sum}}}{T_{\mathrm{mat}}} = \frac{2\,(t-1)\,h\,e\,P_{\mathrm{eff}}}{N_{\mathrm{layer}}\,B}.
$$

The number of tokens $s$ cancels. The ratio increases with the size of the group $t$, since the computation of each member shrinks while its share of the exchange hardly changes. A chip that computes twice as fast with the same links has twice the ratio. At the peak rate of 989 TFLOP/s and 450 GB/s, the ratio of the running example is 0.32.

For both passes together, the computation is three times as long as the forward pass, whereas the sums only double. The ratio is therefore two thirds of the one in the table: 13% at 370 GB/s and 32% at 150 GB/s. The count of four sums agrees with the literature [Narayanan et al. 2021, 3.2. Tensor and Pipeline Model Parallelism]. Latency and waiting are not included.

**To remember.** A faster chip requires faster links, or tensor parallelism takes a larger share of the step.

### The size of the group

The group usually stays inside a server, where its links are fastest. The authors of a study with Megatron-LM recommend at most as many members as a server has GPUs, and pipeline parallelism beyond that [Narayanan et al. 2021, 3.2. Tensor and Pipeline Model Parallelism]. For a model with 161 billion parameters on servers with eight A100s, they measured the highest performance with eight members [Narayanan et al. 2021, 5.4. Comparison of Parallel Configurations, ‘5.4.1. Tensor versus Pipeline Parallelism’]. Llama 3 used the same number.

**Groups over several servers.** The last row of the table assumes one GPU in each server, so that every byte crosses the network. A group of whole servers needs the network less, because each server can first add up its own values. Let four GPUs in two servers hold the numbers 1 and 2, and 3 and 4. Inside the servers they form the sums 3 and 7. Only these two sums cross the network and give the total of 10. The network carries sums and not the separate values of all GPUs [How to Scale Your Model, Ch. 12, ¶93]. With a large buffer, the eight GPUs of a server share this work. Each one adds up an eighth of the buffer and exchanges only this eighth with the other server.

If 16 GPUs in two servers divide the matrices of our layer, the exchange inside each server therefore remains as large as with eight. Between the servers, 1.3 ms are added for the two sums, provided that the communication library adds up inside each server first. §6 compares this layout with another use of the second server.

A smaller group can also be the better choice. With every further member, the computation of each one shrinks, but the buffer of a sum does not. The members also have to wait for each other at every sum. In a study of fine-tuning on servers with eight GPUs, an accelerator could spend nearly 40% of its time in these exchanges waiting for the slowest one [Devraj et al. 2026, 1. Introduction]. More bandwidth does not reduce this time. Models with experts often use tensor parallelism only for some matrices or not at all, as the next box shows.

**To remember.** Keep a tensor-parallel group within the fast domain, since a second server adds an exchange over the network and shortens the layer only a little. For narrow layers and for models with experts, choose a smaller group or none.

Tensor parallelism in five models with experts

Models with experts differ from the running example. Their feed-forward networks are already divided into many small ones, and cutting these small matrices further makes the computation less efficient [Yan et al. 2026a, 1.2. Challenges in Training Large-Scale MoE Models]. Their developers often give the fast links to the exchange between experts (see Lecture 4.4), and use tensor parallelism only for some matrices or not at all.

The reports on five recent models show that there is no uniform choice.

- **DeepSeek-V3** was trained without tensor parallelism [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework].
- **Kimi K2** used a pipeline, a division of the experts, and data parallelism [Kimi Team 2025 (Kimi K2), Section 2.4 Training Infrastructure, ‘2.4.2 Parallelism for Model Scaling’]. Tensor parallelism is not in this list (Kimi Team 2025 (Kimi K2)).
- **LongCat-Flash** used context parallelism over 8 members in place of tensor parallelism for attention [Team et al. 2025f, Section 5.3 Distributed Strategy for Large-scale Training], and no tensor parallelism in the feed-forward networks [Team et al. 2025f, Section 5.3 Distributed Strategy for Large-scale Training].
- **MAI-Base-1** by Microsoft is described in two ways. One passage states a tensor-parallel group of size one [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.8.1 SystemOverview], and another states that tensor parallelism was used for embedding, loss, and attention, but not for the experts [MAI-Thinking-1: Building a Hill-Climbing Machine, Section 2.8.1 SystemOverview].
- **Nemotron 3.5 Super** by NVIDIA combined, for sequences of 1 million tokens, 16 context-parallel, 8 tensor-parallel, and 64 expert-parallel members [NVIDIA et al. 2026c, Section 2.4 Long Context].

**To remember.** In models with experts, tensor parallelism is optional. The developers weigh it against the exchange between experts, which needs the same links.

Dividing the vocabulary

The last matrix of a model computes a score for every token of the vocabulary. It is divided by its results, so each member obtains the scores for a part of the vocabulary.

Collecting all scores on every member would be expensive, because there is one number for each token of the sequence and each entry of the vocabulary [Shoeybi et al. 2019, Section 3 Model Parallel Transformers]. With 8,192 tokens and a vocabulary of 128,000 entries, these are about a billion numbers. Megatron-LM therefore computes the loss on the shards. Each member adds up the exponentials of its own scores. Only a few numbers for each token are then exchanged, namely these sums, the largest score, which keeps the exponentials within range, and the score of the correct token, which only one member holds.

This step is a frequent source of faults. Lecture 1.5 §2 shows two of them, in which a shard was used as if it were the whole vocabulary.

**To remember.** Keep the scores of the vocabulary divided, and exchange only the few numbers for each token that the loss requires.

## 2. Sequence parallelism

**In short.** Tensor parallelism divides the matrix products, but the input of the first matrix of each block and the operations between the blocks remain whole on every accelerator. They occupy most of the memory for activations. Sequence parallelism divides them by tokens. For this it separates each sum into its two trips and lets every member work on its own tokens in between. The forward pass sends the same bytes as before. The backward pass requires two further gathers, or a quarter more bytes in the whole step. In the running example, the activations of a layer fall from 1.74 to 0.57 GB on each GPU.

Training also keeps the activations, the intermediate results for the backward pass, in memory (see Lecture 1.1 §3). With eight GPUs for a layer, one would expect each to hold an eighth of them. With tensor parallelism alone, it holds considerably more.

### What remains undivided

In the small example of §1, both GPUs needed the complete tokens $X$, and both held the complete result after the sum. Only the numbers between the two matrices were divided. The same is true in a real layer. The inputs of the first matrices are not divided, only the activations inside each block [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.1 Tensor Parallelism’]. Between the blocks stand the normalisation, the addition to the residual stream, and in older models dropout. These operations require little computation, so every member simply performs all of them [Shoeybi et al. 2019, Section 3 Model Parallel Transformers].

They require much memory, however. By the count in Lecture 1.1 §3, a layer stores about 34 bytes for each number of the width and each token. Of these, 24 belong to the inner parts of the blocks, which are divided, and 10 belong to the undivided rest [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’]. With eight members, 24 ÷ 8 = 3 bytes remain of the first part, and 10 of the second. More than three quarters of the memory is then occupied by copies that all members hold equally.

**To remember.** Tensor parallelism divides the weights well and the activations badly, because the inputs of the first matrices and of the normalisation remain whole on every member.

### A range of tokens for each member

The undivided operations have a property that the matrix products of §1 lack. They treat each token separately, so they can be divided along the sequence [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’]. Each member normalises only its own tokens.

A sum is followed by such an operation, and this allows a rearrangement. An all-reduce in a ring consists of two trips (see Lecture 1.1 §4). After the first, the *reduce-scatter*, each member holds the finished sum for one shard. After the second, the *all-gather*, or gather for short, all members hold everything. Instead of making both trips immediately, the group stops after the first.

**The small example again.** After the second matrix, GPU 1 holds the partial values (7, 6) for token 1 and (2, 4) for token 2. GPU 2 holds (3, 1) and (0, 7). In a reduce-scatter, GPU 2 sends its values for token 1 to GPU 1, and GPU 1 sends its values for token 2 to GPU 2. GPU 1 now has the finished token 1, (10, 7), and GPU 2 the finished token 2, (2, 11). Each normalises its own token and stores only this one. Before the next block, whose first matrix needs the complete input, a gather gives both tokens to both GPUs.

The sum and the division by tokens are combined into one operation [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’]. In the forward pass, each block thus begins with a gather and ends with a reduce-scatter. The two trips are the same as before, only at different moments, so the number of bytes is unchanged.

The few weights of the normalisation are copied and not divided. Each member now applies its copy only to its own tokens, so the gradient of the copy is partial and has to be added up over the group. Without this sum the copies drift apart, and no error is reported.

**To remember.** Between the two trips of a sum, each member needs only its own tokens. Divide the operations there, and store only one shard of the activations.

### The backward pass and two further gathers

The backward pass passes through each block from its end to its beginning, and it reverses the exchanges. A gather becomes a reduce-scatter, and a reduce-scatter a gather [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’]. Each block thus has four exchanges:

1.  **Forward, at the beginning:** a gather of the input, because the first matrix needs all tokens.
2.  **Forward, at the end:** a reduce-scatter of the partial results of the second matrix.
3.  **Backward, at the end of the block:** a gather of the gradient of the results, which each member holds only for its own tokens.
4.  **Backward, at the beginning of the block:** a reduce-scatter of the gradient of the input, which is partial, as in §1.

Exchanges 1 to 4 are together as large as the two sums of tensor parallelism, one in each direction. A fifth one is added. The first matrix of each block needs its complete input a second time, in the backward pass, to compute the gradient of its weights. If every member kept this input after the forward pass, the memory would not fall. Each one therefore stores only its shard, and the input is gathered once more in the backward pass [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’].

A layer has two blocks, so there are ten exchanges in place of eight, or a quarter more bytes over the whole step.

> **Calculation.** Trips of the ring for one layer, forward and backward: Four sums × 2 trips = 8; Two further gathers: 8 + 2 = 10, and 10 ÷ 8 = 1.25; In a whole step: 1.25 × 1.3 s = 1.6 s, 1.25 × 3.2 s = 4.0 s

In the running example, the exchange inside the layers grows from 1.3 to 1.6 s in a step at 370 GB/s, and from 3.2 to 4.0 s at 150 GB/s, if nothing hides the further gathers. The upper value is subject to the same reservation as in §1. Lecture 4.5 adds this to the other parts of the step.

**To remember.** Sequence parallelism sends the same bytes in the forward pass and a quarter more over the whole step.

### Memory in the running example

For one sequence of 8,192 tokens, a layer of Llama 3 405B stores 1.74 GB of activations on each of eight GPUs if only the matrices are divided. Of this, 1.34 GB are undivided. With sequence parallelism, 0.57 GB remain (Figure 2). For the eight layers that a GPU holds, the difference is 14.0 against 4.6 GB. A pipeline keeps the activations of several sequences at the same time (see Lecture 4.3), so the difference multiplies.

> **Calculation.** Activations of one layer and one sequence, on each of eight GPUs: 8,192 tokens × 16,384 = 134 million numbers; Matrices divided: (10 + 24 ÷ 8) × 134 million = 1.74 GB, of which 10 × 134 million = 1.34 GB are undivided; Everything divided: 34 ÷ 8 × 134 million = 0.57 GB; Eight layers: 14.0 and 4.6 GB

**Figure 2.** Activations of one layer and one sequence on each GPU, for groups of different sizes. If only the matrices are divided, the undivided part remains the same for every group, and it accounts for 1.34 of 1.74 GB with eight members. *Try:* add sequence parallelism. All activations are then divided, and 0.57 GB remain. *Simplified:* our calculation with the 34 bytes of Lecture 1.1, which were counted for an older design of the layer with dropout. The attention scores are not stored.

The saved memory can be used for more tokens in a pass, or to avoid a part of the recomputation (see Lecture 4.1 §6). The two methods are therefore often combined. The report on Llama 3 cites the paper on sequence parallelism, but does not state whether the run used it.

**To remember.** With tensor parallelism, use sequence parallelism as well. It divides the activations by the full size of the group.

The undivided 10 of 34 bytes

The 34 bytes for each number of the width and each token come from a count of all stored tensors in a layer of an older design. It has a feed-forward network of four times the width, dropout, and activations in 16 bits.

| Stored tensor                                             | Bytes | Divided by tensor parallelism |
|:----------------------------------------------------------|------:|:------------------------------|
| Inputs of the two normalisations                          |     4 | no                            |
| Inputs of the first matrices of both blocks               |     4 | no                            |
| Masks of the two dropouts                                 |     2 | no                            |
| Queries, keys, values, and input of the output projection |     8 | yes                           |
| Numbers before and after the activation function          |    16 | yes                           |

The sums are 11 bytes for attention [Korthikanti et al. 2022, Section 4.1 Activations Memory Per Transformer Layer], 19 for the feed-forward network [Korthikanti et al. 2022, Section 4.1 Activations Memory Per Transformer Layer], and 4 for the normalisations [Korthikanti et al. 2022, Section 4.1 Activations Memory Per Transformer Layer]. The totals of 10 undivided and 24 divided bytes are those of the paper, and the assignment of the single tensors is our reading. The attention scores are left out, because current programs do not store them. Llama 3 has no dropout and a different feed-forward network, so the results are estimates.

**To remember.** For another design of the layer, repeat the count. The inputs of the first matrices are always among the undivided tensors, and those of the second matrices among the divided ones.

The measured effect

The authors of the method tested it on a single layer of a model with 22 billion parameters, with eight members on a server with A100s.

The forward pass of the layer became 6% faster, 7.2 in place of 7.7 ms [Korthikanti et al. 2022, Section 6.2 Execution Time per Layer], because the normalisation and the dropout cover only an eighth of the tokens on each member. With the backward pass, which contains the further gathers, the gain was 3% [Korthikanti et al. 2022, Table 4]. It would have been larger, but a reduce-scatter and a gather together took longer than one all-reduce, although they move the same data [Korthikanti et al. 2022, Section 6.2 Execution Time per Layer].

The authors themselves state that sequence parallelism does not introduce any communication overhead [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’]. This refers to the exchanges that replace the four sums. They hide the further ones behind the computation of the gradient with respect to the input [Korthikanti et al. 2022, Section 4.2 Model Parallelism, ‘4.2.2 Sequence Parallelism’], which reduces the overhead.

The effect on memory was larger. Sequence parallelism, and a selective recomputation that repeats only the attention scores, each reduced the activations by nearly half, and both together to under 20% [Korthikanti et al. 2022, Section 6.1 Memory Usage]. Models from 22 billion to a trillion parameters then reached 29.0 to 32.1% more throughput than with a recomputation of all activations and without sequence parallelism [Korthikanti et al. 2022, Section 6.3 End-to-End Iteration Time]. This baseline is a slow one. Compared with a single layer that recomputes nothing, both methods together took 4% more time [Korthikanti et al. 2022, Section 6.2 Execution Time per Layer].

**To remember.** The main gain of sequence parallelism is memory. It becomes time if the memory saves recomputation.

## 3. Context parallelism

**In short.** Context parallelism divides a long sequence over several groups, each of which processes its tokens through the whole layer. Only attention requires an exchange, since each token needs the keys and values of all earlier ones. They can be gathered before the computation, or passed around a ring during it. In a ring, a transfer is hidden if each member has enough tokens. With the few key-value heads of Llama 3, about 1,200 tokens are sufficient between servers. The causal mask gives later tokens more work, so each member receives one piece from the front and one from the back of the sequence.

The methods of §1 and §2 stay within a server. A sequence of 100,000 or more tokens requires more GPUs than that. A division of the matrices over more servers gains little (§6), so the sequence itself is divided.

### Sequences that are too long

Models are trained on long sequences in a late phase of pretraining, so that they can use long documents (see Lecture 6.1). The amount of data in a step usually remains the same, but it consists of fewer and longer sequences.

In its last phase, Llama 3 405B was trained with sequences of 131,072 tokens, 16 times as many as before. Even with sequence parallelism, one such sequence requires 9.1 GB of activations for each layer on each of eight GPUs, or 73 GB for eight layers. An H100 has 80 GB, which must also hold the weights. Recomputation (see Lecture 4.1 §6) would reduce the memory, but it requires a further forward pass, and a single server would still have to process 16 times as many tokens.

> **Calculation.** One sequence of 131,072 tokens: Activations: 16 × 0.57 GB = 9.1 GB for each layer, and 73 GB for eight layers; Sequences in a step: 16.8 million ÷ 131,072 = 128

The other ways of dividing help little here. Tensor parallelism has reached the size of the server, a longer pipeline does not divide the activations of a single layer, and data parallelism can distribute only whole sequences. In addition, a step of the running example now contains only 128 sequences. If 128 groups processed different data, each would receive a single one, too few to keep a pipeline busy (see Lecture 4.3).

Context parallelism divides the tokens of one sequence among several groups. In Llama 3, 16 members shared a sequence, and in each of them 8 GPUs divided the matrices [Grattafiori et al. 2024, Table 4]. A member was thus one server. It processes 8,192 tokens, as many as in the first layout, so its memory for activations remains about the same.

The matrix products and the normalisation need no exchange between the members, because they treat each token separately. The weights are not divided. Every member holds the same ones, and their gradients are added up once in each step, as in data parallelism.

**To remember.** Context parallelism divides the activations and the computation of a long sequence, but not the weights. Only attention requires an exchange.

### Attention over shards

In attention, a token computes a weighted average over the values of all earlier tokens. If these are distributed over several accelerators, the average has to be computed from pieces. The rule is the same as for any average (see Lecture 1.5 §2): add up the weighted values and the weights separately, and divide last.

**A small example.** A token reads four values, 4, 0, 6, and 2, with the unnormalised weights 1, 3, 1, and 1. The first two are in one piece, and the last two in another. The first piece contributes 1 × 4 + 3 × 0 = 4 with a total weight of 4. The second contributes 1 × 6 + 1 × 2 = 8 with a total weight of 2. The result is (4 + 8) ÷ (4 + 2) = 2. The average of the two separate averages, 1 and 4, would be 2.5 and wrong.

> **Calculation.** One average from two pieces: First piece: 1 × 4 + 3 × 0 = 4, weights 1 + 3 = 4, average 1; Second piece: 1 × 6 + 1 × 2 = 8, weights 1 + 1 = 2, average 4; Correct: (4 + 8) ÷ (4 + 2) = 2; Average of the averages: (1 + 4) ÷ 2 = 2.5

A program therefore needs only two running totals for each query, and it can process the pieces one after another in any order. It also keeps the largest score so far and rescales the totals when a larger one arrives, so that the exponentials stay within the range of the number format (see Lecture 3.4 §4). This is called an online softmax. FlashAttention uses it on a single accelerator, so that the matrix of all scores never has to be stored (Dao et al. 2022).

**To remember.** Attention can be computed piece by piece. A member does not have to hold all keys and values at once.

### Gather or ring

Each member keeps the queries of its own tokens. The keys and values of the other members can reach it in two ways.

**A gather.** Before attention starts, all members exchange their keys and values, so that each has those of the whole sequence. Then each computes attention for its own queries in one operation. The program is simple, and any mask can be applied. The disadvantage is that the computation of attention has to wait for the exchange. Llama 3 used this method and accepted that the exchange is not hidden [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’].

**A ring.** In ring attention, each member starts with its own keys and values. While it computes with them, it sends them to the next member and receives those of the previous one, so that the exchange overlaps with the computation [Gu et al. 2024a, 2.3. Distributed Attention]. After as many steps as there are members, every query has met all keys. If each transfer is finished before the computation of the step, the exchange takes no additional time.

In both cases, a member receives the keys and values of all others once, so the number of bytes is the same. In the backward pass, the gradients of the keys and values travel back to the members that computed them, and are added up there. The authors of Llama 3 gave two reasons for the gather: masks are easier to support, and the exchange is short because the keys and values are small [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. The developers of Megatron-Core, NVIDIA’s current training library, describe the ring as the more common form in practice [Yan et al. 2026a, 6.3. Context Parallelism vs. Tensor Parallelism]. We found no comparison of the two in one large run.

**To remember.** A gather is simple but exposed. A ring can hide the same bytes, if every step contains enough computation.

### The cost for 131,072 tokens

**Exchange.** We calculate one layer of Llama 3 405B in its long layout. Each GPU exchanges data with the GPUs in the same position of the other 15 servers. Such a group has one GPU in each server, so every byte crosses the network. With 8 key-value heads over eight GPUs, it holds one head. A key and a value of 128 numbers each occupy 512 bytes for a token. The GPU receives 15/16 of the sequence:

$$
\tfrac{15}{16} \times 131{,}072 \times 512\ \text{bytes} = 62.9\ \text{MB},
$$

which takes 1.26 ms at 50 GB/s.

> **Calculation.** Gathering keys and values for one layer: One token on one GPU: 2 × 1 head × 128 numbers × 2 bytes = 512 bytes; 15/16 × 131,072 tokens × 512 bytes = 62.9 MB; ÷ 50 GB/s = 1.26 ms

**Computation.** The matrix products take 13.2 ms, as before, because each GPU still accounts for 8,192 tokens. Attention can no longer be neglected. Each query now reads up to 131,072 keys, on average half of them, and this takes 8.9 ms. The gather adds 1.26 ms to 22.1 ms, or 6%.

> **Calculation.** Computation in one layer, forward: Matrix products, 8,192 tokens: 13.2 ms, as in §1; Attention: 4 × 131,072 × 8,192 × 128 × 16 heads ÷ 2 = 4.4 trillion operations, ÷ 494.5 TFLOP/s = 8.9 ms; Sum: 22.1 ms, and 1.26 ÷ 22.1 = 6%; With 16 key-value heads on each GPU: 16 × 1.26 = 20 ms, or 91%

The authors explain the low cost partly with the lengths, because attention grows with the square of the sequence and the exchange only in proportion to it [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. In our calculation, the small keys and values are equally important. If every query head had its own key-value head, the same gather would transfer 16 times as much and take 20 ms, about as long as the entire computation of the layer.

**To remember.** Between servers, context parallelism is affordable if keys and values are small. Calculate the bytes from the number of key-value heads.

### Tokens that hide a transfer

A ring is useful only if each step contains enough computation to hide its transfer.

In the layout of Llama 3, one step of a ring would transfer 4.2 MB in 0.08 ms. The computation of the step takes 0.56 ms, more than six times as long. The transfer would be hidden.

> **Calculation.** One step of a ring in the layout of Llama 3: Transfer: 8,192 tokens × 512 bytes = 4.2 MB, ÷ 50 GB/s = 0.084 ms; Computation: 4 × 8,192 × 8,192 × 128 × 16 heads ÷ 2 ÷ 494.5 TFLOP/s = 0.56 ms

With twice as many members, each has half as many queries and meets half as many keys in a step. The computation of a step falls to a quarter, but the transfer only to a half. With every doubling the margin shrinks by a factor of two, until the transfer takes longer than the computation (Figure 3). The authors of LoongTrain, a system for context parallelism, observed this when they scaled a ring [Gu et al. 2024a, 3.2. Inefficient Performance of Ring-Attention].

The limit depends on the number of tokens for each member, and not on the length of the whole sequence. It has to be at least

$$
\frac{\text{key-value heads}}{\text{query heads}} \times \frac{\text{bytes} \times \text{rate}}{\text{bandwidth}} ,
$$

where *bytes* are those of one number, here 2, and *rate* is the compute rate.

For Llama 3 between servers, this gives 1/16 × 2 × 494.5 TFLOP/s ÷ 50 GB/s, or about 1,200 tokens. With one key-value head for each query head, it would be about 19,800. The 8,192 tokens of the layout are sufficient in the first case and too few in the second.

> **Calculation.** Tokens at which the transfer takes as long as the computation: 8 of 128 heads: 1/16 × 2 bytes × 494.5 TFLOP/s ÷ 50 GB/s = 1,236; One key-value head for each query head: 16 × 1,236 = 19,780; Inside a server, at 450 GB/s: 137 and 2,198; Members for 131,072 tokens: 131,072 ÷ 1,236 = 106, and 131,072 ÷ 19,780 = 6.6

**Figure 3.** Computation and transfer in one step of a ring, for a sequence of 131,072 tokens and the shape of Llama 3 405B. The transfer remains hidden for up to about 106 members. *Try:* give each query head its own key-value head, and the limit falls below 7 members. *Simplified:* our calculation with 494.5 TFLOP/s and 50 GB/s, without latency. The work is distributed evenly over the members.

The rule is optimistic for two reasons. It omits the latency of each transfer, which matters for small pieces. It also assumes the same compute rate for small pieces as for large ones. A layout should therefore stay well above the limit, as Llama 3 would with 8,192 tokens. If the exchanged keys and values are large, the limit is much higher.

**To remember.** A ring needs a minimum number of tokens on each member. The limit rises with the compute rate and with the share of key-value heads, and falls with the bandwidth.

The limit in practice

Two reports describe how real layouts relate to the limit. The developers of Megatron-Core recommend 4,096 or 8,192 tokens [Yan et al. 2026a, 6.2. Managing Activation Memory Growth]. This is the length of the sequence divided by the members of both groups, the context-parallel and the tensor-parallel one, and they justify it with memory. With eight tensor-parallel GPUs, a member of the ring then has at least 32,768 tokens, far more than the limit for models with few key-value heads.

With other kinds of attention, the margin can disappear. In production at Tencent, with a kind of attention whose exchanged keys and values are large, the transfers of a ring took longer than the computation of attention and could not be hidden [Fan et al. 2026b, 3.5. CP Scaling Dilemma].

**To remember.** Check whether a recommended number of tokens refers to one member of the ring or to one GPU.

Derivation of the limit

The limit follows from equal times for computation and transfer in one step. Let each member have $q = s/p_{\mathrm{cp}}$ tokens, and let $t$ GPUs of the member share the heads.

A comparison of $q$ queries with $q$ keys, and the averaging of the values, require $4\,q^{2}\,d_{\mathrm{head}}$ operations for each query head. Because of the causal mask, only half of them are needed if the work is balanced. A GPU has $a/t$ query heads and $n_{kv}/t$ key-value heads, so

$$
T_{\mathrm{comp}} = \frac{2\,q^{2}\,d_{\mathrm{head}}\,a}{t\,P_{\mathrm{eff}}},
$$

$$
T_{\mathrm{trans}} = \frac{2\,q\,d_{\mathrm{head}}\,e\,n_{kv}}{t\,B} .
$$

Setting both equal gives

$$
q = \frac{n_{kv}}{a}\,\frac{e\,P_{\mathrm{eff}}}{B} .
$$

The size of the tensor-parallel group cancels, as long as every GPU has at least one key-value head. At the peak rate of 989 TFLOP/s, the limit doubles to about 2,500 tokens. The backward pass does not change the conclusion. Keys and values travel again, together with their gradients [Gu et al. 2024a, 4.1. 2D-Attention Overview], which is about twice the transfer, and the computation is about 2.5 times that of the forward pass, since the backward pass of FlashAttention-3 has 5 matrix products and the forward pass 2 [Shah et al. 2024, Section 4.1 Benchmarking Attention, ‘Benchmark settings’].

**To remember.** Tokens for each member count, and not the number of GPUs or the length of the sequence.

### Balance under the causal mask

If the sequence is cut into consecutive pieces, the members have the same number of tokens but not the same amount of work. The first member’s tokens read only each other. The last member’s tokens read the whole sequence. With four members, the work of the last is nearly 7 times that of the first [Fang and Zhao 2024, Section 3 Unified Ulysses-Ring Sequence Parallelism], because it covers three whole blocks of comparisons and half of its own, against half a block. All others wait for it. With 16 members, attention takes almost twice as long as with an even distribution.

> **Calculation.** Attention work of the first and the last of four members, in blocks: First: half a block; Last: 3 + 0.5 = 3.5 blocks, and 3.5 ÷ 0.5 = 7; Last of 16: 15.5 blocks, average 8, and 15.5 ÷ 8 = 1.9

As a remedy, the sequence is cut into twice as many pieces as there are members, and each member receives one from the front and the corresponding one from the back. Llama 3 distributed its sequences in this way [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.2 Parallelism for Model Scaling’]. With four members, the first one holds pieces 1 and 8, the second 2 and 7, and so on. A piece with little work is always paired with one with much work, and all members have the same total (Figure 4).

**Figure 4.** Comparisons under the causal mask, for a sequence cut into eight pieces and distributed over four members. With consecutive pieces, the fourth member has 14 units of work and the first only 2. The step lasts as long as the fourth needs, 14 units in place of 8. *Try:* choose mirrored pieces, as in Llama 3. Every member then has 8 units. *Simplified:* a unit is the comparison of one piece with one other. The transfer is not included.

The position of each token has to move with it, because the position encoding must be reordered in the same way [Fang and Zhao 2024, Section 3 Unified Ulysses-Ring Sequence Parallelism]. Documents of very different lengths cause a second imbalance, which a box below describes.

**To remember.** Equal numbers of tokens do not mean equal work. Under a causal mask, give each member one piece from the front and one from the back.

Documents of different lengths

Long documents are rare. In data that Tencent used for its measurements, more than 85% of the sequences had fewer than 2,000 tokens, and fewer than 0.6% had more than 32,000 [Fan et al. 2026b, 2.2. Long-Context Data Characteristics]. If the size of the context-parallel group is chosen for the longest document, the short ones are cut into pieces that are too small to hide an exchange. Some systems therefore choose the number of members for each part of the batch.

A plausible rule gives every member the same number of tokens. It leads to a new imbalance, because the work of attention grows with the square of the length.

**An example.** Two GPUs each process 8,192 tokens. The tokens of the first are one short document. Those of the second are a shard of a document with 262,144 tokens, which is divided evenly over 32 members. The second GPU has 32 times as much attention work, because its queries read a sequence that is 32 times as long.

> **Calculation.** Attention work of a GPU with 8,192 tokens: One document of 8,192 tokens: 8,192² ÷ 2 comparisons = 34 million; A shard of a document of 262,144 tokens, balanced: 262,144² ÷ 2 ÷ 32 members = 1,074 million; 1,074 ÷ 34 = 32

Tencent’s scheduler HyDra therefore chooses the number of members by the attention work, and not by memory [Fan et al. 2026b, 5.1. Load-Driven DCP Scheduling], so that long documents receive more members than their memory requires. On 2,048 GPUs in production, it increased the throughput by a factor of 1.10 to 1.43 compared with the scheduler of Megatron-Core [Fan et al. 2026b, 6.3. Production Speedup]. The authors measured their own system. Such a schedule is worthwhile only if the lengths differ greatly.

**To remember.** Count tokens for the memory and comparisons for the time. For documents of very different lengths, both have to be balanced.

Sequences with many pictures

A sequence that contains pictures can cause an imbalance even before attention begins. The pictures have to be loaded and converted into tokens, and they are seldom spread evenly over the sequence.

If each member prepared the pictures in its own range of tokens, one could have dozens and the next none. DeepSeek-V4.1-Flash therefore distributes the pictures of a sequence over the members by their load, and loads each picture exactly once [DeepSeek-AI et al. 2026b, Section 3.1 Training Infrastructure, ‘Long-Sequence Multimodal Training Optimization’]. The report gives as a reason that one very long sequence full of pictures can otherwise exhaust the input, the processors, and the memory of a host [DeepSeek-AI et al. 2026b, Section 3.1 Training Infrastructure, ‘Long-Sequence Multimodal Training Optimization’]. It does not state the gain.

**To remember.** Balance the preparation of the data separately from the computation of attention.

#### Measured scaling of a ring (research level)

The authors of LoongTrain measured the limits of a ring on 64 GPUs, in eight servers with four network cards of 200 Gb/s each [Gu et al. 2024a, 6.1. Experiment Setup], with a model of the shape of Llama 2 7B. When every query head had its own key-value head, 64 GPUs were not faster than 32 [Gu et al. 2024a, 3.2. Inefficient Performance of Ring-Attention] for a sequence of 128K tokens. With a quarter of the key-value heads, the exchange still took 1.8 times as long as the computation [Gu et al. 2024a, 3.2. Inefficient Performance of Ring-Attention].

This agrees with the rule. A member had 2,048 tokens. If the GPUs were A100s at half their peak rate of 312 TFLOP/s, and one card of 25 GB/s carried each transfer between servers, about 3,100 tokens would have been needed in the second case, and four times as many in the first. The authors name two further causes that the rule does not contain: the latency of small transfers inside a server, and a design in which one card sends, another receives, and all members wait for the slowest transfer [Gu et al. 2024a, 3.2. Inefficient Performance of Ring-Attention].

With longer pieces the ring improved. The utilisation of the GPUs, counted for the causal half of the comparisons, was 19.6% at 128K tokens and 40.6% at 1M tokens [Gu et al. 2024a, 6.3. Analysis of LoongTrain Performance] for the model with fewer key-value heads.

**To remember.** Below the limit, further GPUs do not accelerate a ring. Longer pieces do.

## 4. Context parallelism by heads

**In short.** Instead of sending keys and values, the members of a group can change the way in which the data are divided. Before attention, they exchange tokens for heads, so that each holds the whole sequence for some of the heads. Afterwards they change back. The exchange is not hidden and therefore belongs on fast links, and the number of key-value heads limits the group. A combination uses heads inside the server and a ring between servers.

The independence of the heads allows an alternative to the exchange of §3. A member that has all tokens of one head can compute this head without any other data.

### Exchanging tokens for heads

The members hold a range of tokens in the matrix products and in the normalisation. For attention alone, they change to a division by heads. The table shows this for four tokens, four heads, and two GPUs.

| Moment                                 | GPU 1 holds                  | GPU 2 holds                  |
|:---------------------------------------|:-----------------------------|:-----------------------------|
| Queries, keys, and values are computed | tokens 1 and 2, heads 1 to 4 | tokens 3 and 4, heads 1 to 4 |
| After the first exchange: attention    | tokens 1 to 4, heads 1 and 2 | tokens 1 to 4, heads 3 and 4 |
| After the second exchange              | tokens 1 and 2, heads 1 to 4 | tokens 3 and 4, heads 1 to 4 |

In the first exchange, GPU 1 sends heads 3 and 4 of its two tokens and receives heads 1 and 2 of the other two. Every member sends a different piece to every other one, which is an all-to-all. The second exchange returns the outputs of attention in the same way. The method was introduced under the name DeepSpeed-Ulysses. We call it head parallelism.

It has three advantages. Each member computes ordinary attention with a complete sequence, so existing kernels can be used without change. The causal mask causes no imbalance, because every member has the same tokens and equally many heads. And the bytes that a member sends decrease as the group grows, whereas in a ring they hardly change.

The disadvantage is that the exchange cannot overlap with attention. Attention starts only when all pieces have arrived. In a benchmark on H100 servers, the exchange was entirely exposed [Bu et al. 2025, Section 3.3 Context parallel attention performance]. Queries and outputs are also exchanged, and they do not become smaller if several query heads share their keys and values. The exchange is therefore best placed on fast links.

**To remember.** Head parallelism gives each member whole sequences for some of the heads. The computation is even and simple, but the exchange is exposed.

### Limits and combination

The number of heads limits the size of the group, and with grouped-query attention the number of key-value heads. Llama 3 8B has 8 of them, so a group can have 8 members, or 32 if keys and values are copied [Gu et al. 2024a, 3.1. Limited Scalability of Ulysses-Attention]. Tensor parallelism divides the heads as well, and the two methods compete for them [Fang and Zhao 2024, Section 3 Unified Ulysses-Ring Sequence Parallelism].

In Llama 3 405B, tensor parallelism with eight members already uses all 8 key-value heads. Each GPU has one, which cannot be divided further. Without copies, head parallelism is impossible in this layout. It would be an alternative to tensor parallelism inside the server, but not an addition to it.

Where heads are available, the two forms of context parallelism complement each other. Head parallelism requires fast links and few members. A ring tolerates slow links, but requires many tokens on each member. The authors of USP therefore propose to exchange by heads over the fast links and to pass a ring over the slower ones [Fang and Zhao 2024, Section 3 Unified Ulysses-Ring Sequence Parallelism].

**An example.** A sequence of 131,072 tokens is divided over 128 GPUs in 16 servers. In a single ring, each GPU would have 1,024 tokens, fewer than the 1,200 that §3 calculated for the heads of Llama 3. If the eight GPUs of a server divide the heads, the ring has only 16 members with 8,192 tokens each, and its transfers are hidden. This assumes that the matrices are not divided in addition, so that the 8 key-value heads are available.

> **Calculation.** Tokens for each member of the ring: Ring of 128: 131,072 ÷ 128 = 1,024; Ring of 16: 131,072 ÷ 16 = 8,192

**To remember.** Divide by heads on the fast links and by tokens in a ring on the slow ones. Count the key-value heads first, because tensor parallelism uses them as well.

Bytes of the two methods compared

The bytes of both methods can be counted for the shape of Llama 3 405B, with a sequence of 131,072 tokens over eight GPUs that do not divide the matrices.

By heads, each GPU sends 7/8 of its queries, keys, values, and outputs, or 998 MB for a layer in the forward pass. In a ring, it sends 470 MB, because only keys and values travel, and they are small. With 370 GB/s, the exchange by heads takes 2.7 ms, against more than 300 ms of computation, so it is acceptable inside a server although it is exposed.

> **Calculation.** Bytes sent by each of eight GPUs for one layer, 131,072 tokens: By heads: 7/8 × 16,384 tokens × (2 × 128 + 2 × 8) heads × 128 × 2 bytes = 998 MB; In a ring: 7 × 16,384 tokens × 2 × 8 heads × 128 × 2 bytes = 470 MB

With more members the comparison reverses. A ring always transfers nearly all keys and values of the sequence, whereas an exchange by heads sends less for each member. Without copies of keys and values, the group has at most 8 members here, and the ring sends less. A larger group has to copy them. If each member receives only the heads that it needs, the ring still sends less with 16 members, and the exchange by heads with 32. The authors of HyDra give 16 members for a model with 64 query heads and 8 key-value heads, and 2 for latent attention [Fan et al. 2026b, 3.5. CP Scaling Dilemma], counting keys and values in the exchange by heads as if every query head had its own. By our count, the order changes between 8 and 16 members in the first case. Bytes alone do not decide, because the ring can hide its transfers.

**To remember.** The fewer key-value heads a model has, the fewer bytes a ring sends in comparison with an exchange by heads.

#### Measured results (research level)

Two groups of authors measured the combination against a pure ring, each with its own system. On 64 GPUs in eight servers, LoongTrain reached a utilisation that was higher by factors of 4.1, 3.0, 1.8, and 1.2 [Gu et al. 2024a, 6.3. Analysis of LoongTrain Performance] for sequences of 128K, 256K, 512K, and 1M tokens, when every query head had its own key-value head. With a quarter of the key-value heads, the factors were 1.58, 1.27, 1.11, and 1.07 [Gu et al. 2024a, 6.3. Analysis of LoongTrain Performance].

The pattern follows from the rule in §3. Division by heads lengthens the pieces of the ring. This helps greatly if they were too short, as with 128K tokens over 64 GPUs, and hardly at all if they were already sufficient. For the same reason, the gain is smaller for the model with small keys and values.

The authors of USP compared both on two servers with eight GPUs each and a model of the shape of Llama 3 8B. The combination was 13 and 12% faster than the ring [Fang and Zhao 2024, Section 5.4 Hybrid SP and TP] with 64K and 80K tokens. A benchmark by a third group rebuilt five such methods in one framework and tested them on 8 to 96 H100s. It also found that, if every query head has its own keys and values, dividing the heads first yields significant benefits [Bu et al. 2025, Section 3.3 Context parallel attention performance].

**To remember.** In these tests, the gain of the combination was large where the pure ring had too few tokens on each member. Estimate this number before choosing the more complicated layout.

## 5. Other kinds of attention

**In short.** Newer models replace the usual keys and values, which changes the exchange as well. In latent attention, one short vector for each token can be sent in place of the keys and values of all heads. Queries and outputs remain, however, so the whole exchange falls by at most half. A recurrent layer summarises the preceding text in a state of fixed size. Its exchange does not grow with the sequence, but the summaries require additional computation.

### Latent attention

In multi-head latent attention, or MLA, each token is compressed into a short vector, the *latent*, from which the keys and values of all heads are computed (see Lecture 3.2 §1). In DeepSeek-V3, the latent has 512 numbers, and a second, small key of 64 numbers carries the position [Ma 2026, Section 2.1 Multi-head Latent Attention (MLA)]. The keys and values of the 128 heads have together 32,768 numbers for a token, or 40,960 if the small key is copied for every head. It seems natural to send the 576 small numbers and to compute the large ones after the transfer.

Megatron-Core, for example, does not do this. In training, it computes the keys and values of all heads first and then exchanges them by heads [Ma 2026, Section 1 Introduction], as in §4. A paper of 2026 with the name LAGA proposes the alternative: the members gather the latents, and each computes from them only the keys and values of its own heads (Ma 2026).

How much does this save? A comparison of 32,768 with 576 numbers suggests a factor of 57. The exchange contains more than keys and values, however. With 128 heads, the queries and outputs have 40,960 numbers for each token, as many as the keys and values with the copied small key, which is how Table 1 of the paper counts them. They are exchanged as before, so the total falls at most by a factor of two.

> **Calculation.** Numbers for one token in latent attention with 128 heads: Queries: 128 × (128 + 64) = 24,576, outputs: 128 × 128 = 16,384, together 40,960; Keys with a copy of the small key for each head: 128 × (128 + 64) = 24,576, values: 128 × 128 = 16,384, together 40,960; All: 81,920, and without keys and values 40,960, or half

**To remember.** A small entry in the cache does not mean a small exchange. Count queries and outputs as well, before expecting a large saving.

### Recurrent layers

A layer with linear attention has no keys to look up. It passes through the sequence and maintains a *state*, a matrix of fixed size for each head (see Lecture 3.2 §4). If the sequence is divided, a member needs the state at the beginning of its range, which results from all preceding tokens. Computed in this way, the members would work one after another.

The solution uses the simple form of the update. The state is multiplied by a factor, and something is added. The effect of a whole range of tokens can therefore be summarised by one factor and one sum, whatever the state was before.

**A small example.** Let the state be a single number, which is halved at every token before the value of the token is added. A member has two tokens with the values 4 and 2. Starting from zero, it obtains 4 and then 4 × 0.5 + 2 = 4. Its factor is 0.5 × 0.5 = 0.25. If the preceding members report a state of 8, the correct result is 8 × 0.25 + 4 = 6.

> **Calculation.** A state that is halved at each token: From zero with the values 4 and 2: 0 × 0.5 + 4 = 4, then 4 × 0.5 + 2 = 4; Factor of the shard: 0.5 × 0.5 = 0.25; Starting from 8: 8 × 0.25 + 4 = 6; Token by token: 8 × 0.5 + 4 = 8, then 8 × 0.5 + 2 = 6

In a real layer, factor and sum are matrices. In Kimi K3, each member computes both for its range, and all members gather them in one exchange of fixed size [Team et al. 2026b, Section 5.1 Algorithm-System Co-Design for KDA, ‘5.1.2 KDA Context Parallelism’]. With matrices of 128 × 128 numbers, this is 65.5 KB for each head. The keys and values of a shard of 131,072 tokens, one eighth of a sequence of 1M tokens, would occupy 67 MB for each key-value head, a thousand times as much. For a shard of 8,192 tokens the factor is 64.

> **Calculation.** Summary of a shard and keys and values of a shard: Two matrices of 128 × 128 numbers × 2 bytes = 65.5 KB for each head; Keys and values of 131,072 tokens: 2 × 131,072 × 128 × 2 bytes = 67 MB for each key-value head, 1,024 times as much; Of 8,192 tokens: 4.2 MB, 64 times as much

The saving in bytes is paid for with computation, because every member passes through its tokens once for the summary and once for the result. In a measurement on eight GPUs with a sequence of 1M tokens, the summaries took half of the time of this recurrent operation in the forward pass [Lin et al. 2026a, Section 2.2 Boundary-State Preprocessing for GDN Context Parallelism]. Moreover, models with recurrent layers usually contain some layers with ordinary attention (see Lecture 3.2 §6). For these, the methods of §3 and §4 are still required.

**To remember.** Recurrent layers exchange summaries of fixed size. Inside a server, their limit is the additional computation.

Attention to selected tokens

In learned sparse attention, each query reads only a small number of selected tokens, for example 2,048 in DeepSeek-V3.2 [DeepSeek-AI 2025 (DeepSeek-V3.2), Section 2.1 DeepSeek Sparse Attention, ‘Sparse Training Stage’]. The selection depends on the data, so the selected tokens can be located anywhere in the preceding sequence.

This determines what has to be exchanged. The best entries within one shard are not the best entries of the whole sequence, so the selection must be computed over all candidates [Ma and Zhang 2026, Section 5.3 Block-global: sparse and compressed attention, ‘The global-index constraint’]. Two methods are described in the literature.

- **Gather compressed entries.** DeepSeek-V4 compresses groups of tokens into one entry each. At first, each member sends its last tokens to the next one [DeepSeek-AI et al. 2026a, Section 3.4 Training Framework, ‘3.4.3 Contextual Parallelism for Long-Context Attention’], because a group can cross the border between two members. Then all members gather the compressed entries [DeepSeek-AI et al. 2026a, Section 3.4 Training Framework, ‘3.4.3 Contextual Parallelism for Long-Context Attention’]. Every selection is possible afterwards.
- **Fetch selected entries.** The members gather only small keys, select, and then request the entries that they need. The bytes are proportional to the number of selected entries [Ma and Zhang 2026, Section 5.3 Block-global: sparse and compressed attention, ‘Sparse collection’].

The second method appears to save more, but only if the queries of a member select largely the same entries. A member with thousands of queries, each of which selects a thousand entries, can otherwise require almost all of them. The authors do not state in the parts we read how much the selections overlap.

**To remember.** Few selected tokens for each query do not mean few tokens for each member. The overlap of the selections decides.

#### Why the latent form is not used directly in training (research level)

In inference, the matrices that expand the latent can be combined with those of the queries and outputs, so that keys and values are never computed [DeepSeek-AI et al. 2024a, Section 2.1 Multi-Head Latent Attention: Boosting Inference Efficiency, ‘2.1.2 Low-Rank K…]. One might use the same form in training and avoid the exchange of keys and values.

By the analysis of LAGA’s author, this form would keep the exchange small, but it costs additional memory. All heads then share the same latent keys, so there are no separate key-value heads that could be divided among the members [Ma 2026, Section 3.1 Why MLA breaks head-dimension SP]. Each member gathers the latents instead, and sends as few bytes as with LAGA [Ma 2026, Section 4.2 Communication volume (V3 scale, n h = 128 nh=128 )]. But the queries, which are now compared with the latents, become larger: they have as many numbers for each head as the latent, 512 in place of 128 [Ma 2026, Section 1 Introduction]. In inference this is compensated by the small cache. In training there is no cache, so the larger intermediate results only cost memory [Ma 2026, Section 1 Introduction]. With a simple kernel that stores the attention scores, the measured increase was 20 to 34% of the memory for activations [Ma 2026, Abstract]. With a fused kernel, which does not store them, the memory for 16,384 tokens rose from 3.0 to 22.3 GB [Ma 2026, Table 4].

LAGA therefore combines the small exchange of one form with the memory of the other. The author reports a factor of 1.98 for the bytes on eight Ascend processors. The attention block became 4 to 6% faster inside a server and 7 to 24% faster between servers [Ma 2026, Abstract]. The bytes are counted and not measured, and the speeds apply to a fused attention kernel. The network between the servers had about 11 GB/s [Ma 2026, Section 4.1 Setup], less than a quarter of that in our example. This is a single preprint, and its speeds come from a prototype that was not compared directly with Megatron-Core [Ma 2026, Section 4.1 Setup].

Counted for each member, the saving is limited in a further way: in a gather, a latent is delivered to all other members, whereas in an exchange by heads each number is sent only once. With eight members, we calculate a total saving of about 1.8, if every delivery is counted. The factor of 1.98 follows if each latent is counted once and with half the bytes of the other numbers, which agrees with the table in the paper.

**To remember.** The best form for inference is not always the best form for training, because only inference keeps a cache.

#### The cost of the summaries (research level)

The computation of the summaries can be shortened if a layer forgets quickly. In two models of the Qwen family, 66.9 and 80.7% of the heads had forgotten a token after fewer than 8,000 further ones [Lin et al. 2026a, Section 3.1 Head-Wise Gate Decay Characteristics], measured on sequences of 32,000 tokens with a very small tolerance [Lin et al. 2026a, Section 3.1 Head-Wise Gate Decay Characteristics]. For such heads, a member can approximate the state at its beginning from the last tokens of the preceding range, and does not need the whole sequence.

The authors of FlashQLA use this, and also reuse the summaries inside each GPU. On a server with eight GPUs, the reuse shortened the time for the summaries from 8.6 to 1.9 ms [Lin et al. 2026a, Section 5 Dual CP], compared with a program that computes them separately for each GPU and inside each GPU. The recurrent operation, without the rest of the layer, became up to 4.8 times as fast in the forward pass [Lin et al. 2026a, Section 7.3 Multi-Card Performance] as in the library that they compared with. The effect on a whole model was tested separately, in inference and without a division of the tokens over GPUs. There the operation became 3.25 times as fast [Lin et al. 2026a, Section 7.2 Single-Card Performance], but the time to the first token fell only by about 5% [Lin et al. 2026a, Section 7.2 Single-Card Performance] in one model with 32,000 tokens. The test on eight GPUs assumed that 75% of the heads forget quickly [Lin et al. 2026a, Section 7.1 Experimental Setup].

**To remember.** A large speedup of one kernel can be a small speedup of the model. Ask for both numbers.

## 6. Choosing a division

**In short.** For a model whose weights are too large for one GPU, begin with the matrices and extend the group at most to the limits of the fast domain. Add sequence parallelism. If the sequences are too long for the memory, divide their tokens between servers, and check three quantities: the bytes of the keys and values, the tokens for each member, and the balance of the work. A second server that divides tokens costs far less exchange than one that divides matrices, but it does not reduce the memory for weights.

### Two uses for a second server

Consider one layer of Llama 3 405B and a sequence of 8,192 tokens. Eight GPUs of one server need 13.2 ms for the forward computation, and the layer should become faster with the eight GPUs of a second server. The matrices can be divided over all 16, or each server can process half of the tokens.

> **Calculation.** Two ways to use sixteen GPUs, one layer forward: Matrices over 16: computation 6.6 ms, two sums inside each server 2.5 to 6.3 ms, as with eight GPUs; Between the servers, for each GPU: 2 × 268 MB ÷ 8 = 67 MB, ÷ 50 GB/s = 1.3 ms; Matrices over 8, tokens over 2: two sums of 134 MB inside a server, 1.3 to 3.1 ms; Gather of keys and values: 4,096 tokens × 512 bytes = 2.1 MB, ÷ 50 GB/s = 0.04 ms

|                                  | 8 GPUs, matrices | 16 GPUs, matrices | 16 GPUs, matrices over 8, tokens over 2 |
|:---------------------------------|-----------------:|------------------:|----------------------------------------:|
| Computation                      |          13.2 ms |            6.6 ms |                                  6.6 ms |
| Exchange inside a server         |    2.5 to 6.3 ms |     2.5 to 6.3 ms |                           1.3 to 3.1 ms |
| Exchange between servers         |             none |            1.3 ms |                                 0.04 ms |
| Computation and exchange         |  15.7 to 19.5 ms |   10.5 to 14.2 ms |                           7.9 to 9.8 ms |
| Weights of the layer on each GPU |          0.80 GB |           0.40 GB |                                 0.80 GB |

Dividing the matrices over both servers shortens the layer by only about 30%, because the exchange inside each server does not shrink and a further one between the servers is added. Dividing the tokens halves the time, since each server then has only half of the activations to add up. Only small keys and values cross the network, 2.1 MB in place of 67 MB for each GPU. The times for matrices divided over 16 GPUs assume a communication library that adds up inside each server first, and none of the times includes latency or waiting.

The last row shows what the second method does not achieve. The weights are divided only over the eight GPUs of a server, and both servers hold the same ones. If the weights do not fit, sharding the state (see Lecture 4.1) or a pipeline (see Lecture 4.3) is required.

The second server could also process other sequences. Data parallelism has no exchange inside the layers at all. The authors of USP therefore advise preferring it whenever the batch allows it [Fang and Zhao 2024, Section 4 SP in 4D Parallelism, ‘Data Parallelism (DP)’].

**To remember.** Between servers, exchange keys and values and not whole activations. If the batch is large enough, let the servers process different sequences instead.

### An order for the decisions

The following order is our own. It applies to models whose weights are too large for one GPU. For a smaller model, another beginning can be better. With 8 billion parameters, 16 GPUs in two servers, and one sequence of 64,000 or 80,000 tokens in a step, the authors of USP found context parallelism without tensor parallelism [Fang and Zhao 2024, Section 5.4 Hybrid SP and TP] the fastest layout. With 120,000 tokens, its memory was no longer sufficient [Fang and Zhao 2024, Section 5.4 Hybrid SP and TP].

1.  **Matrices.** Estimate the ratio of the sums to the computation for a group within the fast domain (§1). Reduce the group if the ratio is high, or if keys and values would have to be copied.
2.  **Activations.** Add sequence parallelism (§2). Calculate the activations for the planned length of the sequences, and add the weights and the memory of the other methods.
3.  **Tokens.** If a sequence does not fit, or if the batch cannot be divided further, divide its tokens between servers. Choose the number of members so that the activations of one member fit. In Llama 3, a member had 8,192 tokens, and Megatron-Core recommends more (first box of §3).
4.  **Exchange.** Calculate the bytes of the keys and values from the number of key-value heads. A gather is sufficient if it takes a few per cent of the computation. Otherwise use a ring, and check the minimum number of tokens (§3).
5.  **Balance.** Use mirrored pieces. If the documents have very different lengths, compare the attention work of the members, and not only their tokens.
6.  **Measurement.** Measure with real sequences how long each member computes and how long it waits.

**To remember.** Decide first what stays inside the fast domain, then what crosses the network. Estimate each exchange before measuring it.

## 7. Summary

**In short.** Matrices are divided inside the server, activations with them along the sequence, and long sequences between servers. In each case, ask what is partial or missing after the division, count its bytes, and compare the time of the exchange with that of the computation.

The table repeats the answers for Llama 3 405B. The times apply to the forward pass of one layer with 8,192 tokens on each group of eight GPUs.

| Method                                 | What is divided                          | What is exchanged                                                                   | In the example                                    |
|:---------------------------------------|:-----------------------------------------|:------------------------------------------------------------------------------------|:--------------------------------------------------|
| Tensor parallelism (§1)                | weight matrices, and heads               | two sums over all activations in each direction                                     | 940 MB for each GPU, 2.5 to 6.3 ms                |
| Sequence parallelism (§2)              | activations between the matrices         | the same sums in two trips, and two further gathers in the backward pass            | activations fall from 1.74 to 0.57 GB             |
| Context parallelism with a gather (§3) | tokens                                   | all keys and values, before attention                                               | 63 MB, 1.26 ms for 131,072 tokens                 |
| Context parallelism with a ring (§3)   | tokens                                   | the same, one shard in each step, hidden if a member has about 1,200 tokens or more | 4.2 MB, 0.08 ms for each step                     |
| Context parallelism by heads (§4)      | heads during attention, tokens otherwise | queries, keys, values, and outputs, exposed                                         | not possible beside eight tensor-parallel members |

All formulas

The bytes are those that one GPU sends in the forward pass of one layer for one sequence. The symbols are explained in the background section.

| Method                         | Bytes                                           | Condition                    |
|:-------------------------------|:------------------------------------------------|:-----------------------------|
| Tensor parallelism             | $4\,\frac{t-1}{t}\,s\,h\,e$                                         | $t \le n_{kv}$ without copies       |
| with sequence parallelism      | the same, and $2\,\frac{t-1}{t}\,s\,h\,e$ more in the backward pass |                              |
| Gather of keys and values      | $2\,\frac{p_{\mathrm{cp}}-1}{p_{\mathrm{cp}}}\,s\,\frac{n_{kv}}{t}\,d_{\mathrm{head}}\,e$                                         | small only for small $n_{kv}$ |
| Ring, one step                 | $2\,\frac{s}{p_{\mathrm{cp}}}\,\frac{n_{kv}}{t}\,d_{\mathrm{head}}\,e$                                         | hidden if $\frac{s}{p_{\mathrm{cp}}} \ge \frac{n_{kv}}{a}\,\frac{e\,P_{\mathrm{eff}}}{B}$            |
| By heads, with $p$ members | $2\,\frac{p-1}{p}\,\frac{s}{p}\,\frac{a+n_{kv}}{t}\,d_{\mathrm{head}}\,e$                                         | $p \le n_{kv}/t$ without copies       |

**To remember.** Insert the width, the heads, and the tokens of a model to obtain a first estimate for it.

## 8. Open questions

The sources that we read leave two questions open.

- **Gather or ring in very large runs?** Llama 3 used a gather, and Megatron-Core describes the ring as more common. Both deliver the same keys and values. We found no comparison on the same model at a large scale.
- **Do the methods for new kinds of attention hold up in large runs?** The results on latent attention and on faster summaries for recurrent layers come from one preprint each, and from tests with at most a few servers.

## 9. Check yourself

**Explain**

1.  Two GPUs divide the matrix $B$ of §1 by its results in place of its inputs, while $A$ remains divided by its results. Which exchange is needed now, and at which point?
2.  Why does sequence parallelism send a quarter more bytes over a whole step, although it sends the same bytes in the forward pass?

**Estimate**

3.  A model has 32 billion parameters in 64 layers of width 5,120. Eight H100s of a server share each layer, and a sequence has 4,096 tokens. How long do the computation and the two sums of a layer take in the forward pass, at half the peak rate and 150 GB/s? Compare the ratio with that of Llama 3 405B.
4.  The model of Lecture 1.1 has 70 billion parameters in 80 layers, 64 query heads, and 8 key-value heads of 128 numbers. It is trained with sequences of 65,536 tokens, which eight servers share. Inside each server, the matrices are divided over eight GPUs. How long does a gather of the keys and values take for each layer, at 50 GB/s? Would a ring be hidden?

**Diagnose**

5.  A program with tensor parallelism gives the correct loss on one GPU and a wrong one on two. The shapes agree everywhere. In the feed-forward network, someone has divided both matrices by their inputs, and there is one sum at the end. What is wrong?
6.  After a change to sequences of 131,072 tokens over 16 servers, the GPUs of the last server compute almost without pause, and those of the first are often idle. The number of tokens is equal everywhere. What is the probable cause, and what is the remedy?

**Decide**

7.  The weights of a model do not fit into the memory of the eight GPUs of a server. A colleague proposes context parallelism over two servers. What do you answer?
8.  A paper states that its method for latent attention reduces the keys and values that are sent by a factor of 57. Which speedup of the training step do you expect, and what do you ask?

Answers

1.  Each GPU holds only two of the four columns of $Y$, but a result of the second product requires all four. $Y$ therefore has to be gathered after the activation function. Each GPU then computes one of the two results completely, and no sum is needed. If the next operation requires both results, a second gather follows (§1).
2.  The first matrix of each block needs its complete input twice, in the forward pass and for the gradient of its weights. Because only a shard is stored, the input is gathered once more in the backward pass. A layer has two such inputs, so eight trips become ten (§2).
3.  A layer has 0.5 billion parameters. The computation takes 2 × 0.5 billion × 4,096 ÷ 8 ÷ 494.5 TFLOP/s = 1.0 ms. A buffer has 4,096 × 5,120 × 2 bytes = 42 MB. The two sums take 2 × 1.75 × 42 MB ÷ 150 GB/s = 1.0 ms. The ratio is about 95%, against 47% for Llama 3 405B, because the layer is narrower. The number of tokens has no influence (§1).
4.  Each GPU holds one key-value head, or 512 bytes for a token. It receives 7/8 × 65,536 × 512 bytes = 29.4 MB, which takes 0.59 ms. A ring needs 8/64 × 2 × 494.5 TFLOP/s ÷ 50 GB/s = about 2,500 tokens for each member. There are 8,192, so its transfers would be hidden (§3).
5.  The first matrix gives partial values, and the activation function is applied to them before they are added up. The sum at the end does not repair this, because the function is not linear. Divide the first matrix by its results, or add up before the activation function (§1).
6.  The sequence was cut into consecutive pieces. Under the causal mask, the last member has almost twice the average attention work, and the first very little. Give each member one piece from the front and the corresponding one from the back, and move the positions with the tokens (§3).
7.  Context parallelism does not divide the weights, so each GPU would hold as much as before. Possible solutions are a pipeline, or sharding the state over more accelerators. Dividing the matrices over both servers would also save memory, but every sum would then have to cross the network as well, and the layer would take only about 30% less time with twice as many GPUs (§1, §6).
8.  Queries and outputs are exchanged as well and do not become smaller, so the total exchange falls at most by half. The step falls by much less, since the exchange is only one part of it. Ask for the bytes of the whole exchange, the time of the whole step, the number of heads, and the network of the test (§5).

## 10. Limits of the evidence

**In short.** The rules for dividing a matrix and the bytes of each exchange are arithmetic. The times in the example are our own estimates and were not measured. Published speedups were mostly measured by the authors of a method, on different machines, and with different ways of counting.

The statements of this lecture differ in their certainty.

- **The times are estimates.** They assume half the peak rate for all matrix products, and a bandwidth inside a server between two measured values. Together, the upper values exceed the reported step of Llama 3 405B, so they cannot all be right. We found no published division of this step into computation and exchange.
- **The memory is approximate.** The 34 bytes were counted for an older design of the layer.
- **Speedups depend on the comparison.** LoongTrain, USP, HyDra, LAGA, and FlashQLA were tested by their own authors. Utilisation is not counted uniformly either: some papers count only the causal half of the comparisons, and others do not state their method.

Sentences without a coloured underline are common engineering knowledge or our own summary.

**To remember.** Rely on the counts, and use the times to decide what to measure first.

Settings of the main measurements

The table lists the measured results of this lecture with the conditions under which they were obtained.

| Result                                                                                                                                                                  | Setting                                            | Caution                                          |
|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------|:-------------------------------------------------|
| 77% of linear scaling with eight members [Shoeybi et al. 2019, Section 5.1 Scaling Analysis, ‘5.1.1 Model and Data Parallelism’]                                        | 8.3 billion parameters on eight GPUs, 2019         | compared with 1.2 billion parameters on one GPU  |
| Best throughput with eight tensor-parallel members [Narayanan et al. 2021, 5.4. Comparison of Parallel Configurations, ‘5.4.1. Tensor versus Pipeline Parallelism’]     | 161 billion parameters, servers with eight A100s   | one model                                        |
| 29.0 to 32.1% more throughput with sequence parallelism and selective recomputation [Korthikanti et al. 2022, Section 6.3 End-to-End Iteration Time]                    | 22 billion to 1 trillion parameters, eight members | compared with a recomputation of all activations |
| Context lengths up to 262,144 tokens with a small loss of utilisation [Liang et al. 2024, Section 2.1 Composable N-D parallelism training, ‘2.1.5 Context Parallelism’] | Llama 3.1 8B on eight H100s, TorchTitan            | one server, no value in the text                 |
| At 256K tokens, 88% of the utilisation with short sequences for DeepSeek-V3, and 129% for Qwen3-235B [Yan et al. 2026a, 6.5. Summary]                                   | 256 GPUs, Megatron-Core                            | only the second used context parallelism         |
| Factors of 1.10 to 1.43 with a balanced number of members [Fan et al. 2026b, 6.3. Production Speedup]                                                                   | 2,048 GPUs in production, 256K tokens              | model not disclosed                              |

**To remember.** A factor without its baseline, its length of sequence, and its network cannot be transferred to another system.

## Further reading

- Shoeybi et al., *Megatron-LM* (2019): the division of the two matrices and of the heads, with a few lines of code (Shoeybi et al. 2019).
- Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models* (2022): the count of the activations, and sequence parallelism step by step (Korthikanti et al. 2022).
- Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters* (2021): the choice between tensor and pipeline parallelism, with measurements (Narayanan et al. 2021).
- Grattafiori et al., *The Llama 3 Herd of Models* (2024), section 3.3: the layouts of the running example and the reasons for them (Grattafiori et al. 2024).
- Gu et al., *LoongTrain* (2024), and Fang and Zhao, *USP* (2024): combinations of heads and rings (Gu et al. 2024a) (Fang and Zhao 2024).
- Fan et al., *HyDra* (2026): the balance of documents with very different lengths, with observations from production (Fan et al. 2026b).

## References

- Bu et al. 2025. Long-Context Attention Benchmark: From Kernel Efficiency to Distributed Context Parallelism. https://arxiv.org/abs/2510.17896
- Dao et al. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. https://arxiv.org/abs/2205.14135
- DeepSeek-AI 2025 (DeepSeek-V3.2). DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. https://arxiv.org/abs/2512.02556
- DeepSeek-AI et al. 2024a. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. https://arxiv.org/abs/2405.04434
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- DeepSeek-AI et al. 2026a. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. https://arxiv.org/abs/2606.19348
- DeepSeek-AI et al. 2026b. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. https://arxiv.org/abs/2609.19969
- Devraj et al. 2026. The Cost of Synchronization in GPU Scale-Up Domains. https://arxiv.org/abs/2608.22503
- Fan et al. 2026b. HyDra: Demystifying and Taming Dynamic Context Parallelism at Production Scale. https://arxiv.org/abs/2609.34318
- Fang and Zhao 2024. USP: A Unified Sequence Parallelism Approach for Long Context Generative AI. https://arxiv.org/abs/2405.07719
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Gu et al. 2024a. LoongTrain: Efficient Training of Long-Sequence LLMs with Head-Context Parallelism. https://arxiv.org/abs/2406.18485
- How to Scale Your Model, Ch. 12. How to Scale Your Model: How to Think About GPUs. https://jax-ml.github.io/scaling-book/gpus
- Kimi Team 2025 (Kimi K2). Kimi K2: Open Agentic Intelligence. https://arxiv.org/abs/2507.20534
- Korthikanti et al. 2022. Reducing Activation Recomputation in Large Transformer Models. https://arxiv.org/abs/2205.05198
- Liang et al. 2024. TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training. https://arxiv.org/abs/2410.06511
- Lin et al. 2026a. FlashQLA: Efficient Context Parallelism for Gated DeltaNet. https://arxiv.org/abs/2611.32039
- Ma 2026. A Training-Memory Regression in MLA Sequence Parallelism: Why Megatron-Core Forbids Absorption, and LAGA -- a Communication-Efficient Fix. https://arxiv.org/abs/2607.17644
- Ma and Zhang 2026. Composable and Exact Context Parallelism for Million-Token LLM Training. https://arxiv.org/abs/2612.28227
- MAI-Thinking-1: Building a Hill-Climbing Machine. MAI-Thinking-1: Building a Hill-Climbing Machine. https://microsoft.ai/wp-content/uploads/2026/06/main_20260602_2.pdf
- Narayanan et al. 2021. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. https://arxiv.org/abs/2104.04473
- NVIDIA et al. 2026c. Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI. https://arxiv.org/abs/2610.38095
- Shah et al. 2024. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. https://arxiv.org/abs/2407.08608
- Shoeybi et al. 2019. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. https://arxiv.org/abs/1909.08053
- Team et al. 2025f. LongCat-Flash Technical Report. https://arxiv.org/abs/2509.01322
- Team et al. 2026b. Kimi K3: Open Frontier Intelligence. https://arxiv.org/abs/2607.24653
- Yan et al. 2026a. Scalable Training of Mixture-of-Experts Models with Megatron Core. https://arxiv.org/abs/2603.07685
