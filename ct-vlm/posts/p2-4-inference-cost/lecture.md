# Memory and Time of Inference

Source: https://xserban.github.io/folia/ct-vlm/posts/p2-4-inference-cost/ · Version 0.27 (2026-12-28) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Wald et al. 2025b, Section 3.1 Report preprocessing], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what one CT costs at the language model, in memory and in time, and which measure lowers which cost. The lecture assumes Lecture 2.1 on the number of visual tokens, on which this one builds. No knowledge of transformers or graphics processors is needed for the main text.*

## Introduction

A program that writes a report on a chest CT keeps its reader waiting at first. Then the words appear quickly, one after the other. The program is a language model. It calculates with billions of numbers, the *weights* or parameters, which were fixed in training. The scan reaches it as thousands of small blocks, and each block is described by a list of numbers, a *visual token*. Before the first word, the model has to process all visual tokens. Before every further word, it processes only the word that it has just written, but the computer has to fetch all weights from its memory once more. The two kinds of work are limited by different parts of the computer, and a measure that shortens one of them may leave the other almost as it was.

Lecture 2.1 gave an example without explaining it. When a scan was compressed from 13,824 to 216 visual tokens, the wait before the first word fell by 97%, and the time for the whole report by only 22%. Whoever expects a system that is 64 times faster will be disappointed. Whoever needs to serve many scans at once, or to ask many short questions, may gain much more than 22%.

This lecture derives such numbers from a few properties of the language model and of the processor. Three questions guide it. How much memory does one CT need? Where does the time of a report go? And which measure reduces which part of the cost?

**Running example.** The constructed scan of the series has 24 × 24 × 24 = 13,824 visual tokens (see Lecture 1.1 §7). We give it to Llama 3.1 with 8 billion parameters, a language model whose structure is published, together with 64 tokens of text. As in Lecture 2.2, 20 of them stand before the scan. The other 44 are the question and follow it. The report is assumed to have 250 tokens, which is close to the mean of 243 for the findings sections of CT-RATE [Wald et al. 2025b, Section 3.1 Report preprocessing], counted with another tokeniser.

This combination was chosen because a measurement exists for it. The authors of ORCA, the compression method of Lecture 2.1, ran the same language model with 13,824 and with 216 visual tokens [Liang et al. 2026c, Table 8] and published memory and time. The calculation can therefore be compared with a real system.

**Outline.** The background explains the two phases of an answer, the cache, and the two speeds of a processor. §1 calculates the memory, §2 the operations needed to process the scan, and §3 the time. These sections contain the main calculation. §4 asks what happens when many questions concern one scan, and why the scan should come before the question. §5 treats two other ways to lower the cost, the attention layout and the number format. §6 combines the results into the capacity of a server.

**To remember.** Before you choose a remedy for a slow or expensive system, find out which resource is the limit: the size of the memory, the speed of computing, or the speed of reading from memory.

## Background

**In short.** A language model answers in two phases. In the prefill it reads the whole input at once, and in decoding it writes one token after another. Between them stands the cache, in which the model keeps what it has already calculated for earlier tokens. A processor has a memory of limited size and two speeds, one for computing and one for reading from this memory.

### Two phases of an answer

A language model produces its answer token by token. A token is a word or a part of a word. Each new token is predicted from all tokens before it, appended to the sequence, and used for the next prediction.

At the start, the input is complete: the text before the scan, the visual tokens, and the question. The model can process all of these tokens in parallel, in one pass through its layers. This pass is called prefill, and at its end the first token of the answer is known. In the usual way of decoding, the rest of the answer cannot be processed in parallel, because each token depends on the one before. Each further token requires a pass of its own [Pope et al. 2022, Section 2.2 Inference Setup]. This phase is called decoding.

The two phases have separate measures. The time to the first token describes the wait before the answer begins, and the time for each output token describes the speed of writing [Zhong et al. 2024, Section 1 Introduction]. Which one matters depends on the use. A radiologist who asks a short question at the screen notices the first. For a report that is prepared before the radiologist opens the case, only the sum counts, and often not even that.

**To remember.** Always ask for two times: how long until the first token, and how long for each further one. A single time for “the answer” depends on the length of the answer.

### Keys, values, and the cache

The next word of a report depends on what came before it. After “a nodule in the right”, the model has to find the place in the scan and the earlier words that decide how the sentence goes on. The part of the model that does this is called *attention*. A language model consists of many layers that work one after the other, and attention is a part of each.

In attention, every token receives three lists of numbers. The *query* describes what the token is looking for, the *key* describes what it has to offer to others, and the *value* is the content that it passes on. The query of the newest token is compared with the keys of all tokens before it. Where the two match well, much of the value is taken over, and elsewhere little. In a language model a token sees only the tokens before it. Its key and its value therefore do not change when the sequence grows.

It would be wasteful to calculate them again for each new token. The model stores the keys and the values of all tokens in all layers. This store is the cache, often called KV cache after keys and values. During decoding, only the newest token is processed, and it reads the stored keys and values of all others. Without the cache, every word of a report would require the whole scan to be read again. The price is memory, which stays occupied for as long as the answer is written.

The keys and values are divided among several *heads*, which are parts of the attention layer that work side by side. In many recent models, several heads for queries share one head for keys and values [Ainslie et al. 2023, Abstract]. This is called grouped-query attention, and it makes the cache smaller (Ainslie et al. 2023).

**To remember.** Plan memory for the cache for the whole time in which an answer is written. In return, the model does not have to process the scan again for every word.

### A processor and its two speeds

Language models run on graphics processors (GPUs). A GPU has a main memory, which holds the weights and the cache, and units that compute. Three numbers describe it for our purpose.

- **The size of the memory**, in gigabytes (GB, one billion bytes). If weights, cache, and temporary values exceed it, the model does not run.
- **The speed of computing**, in operations per second. One operation is an addition or a multiplication of two numbers. A trillion (10¹²) of them is written TFLOP.
- **The speed of reading**, in bytes per second, also called memory bandwidth. It says how fast numbers move from the main memory to the units that compute.

The third number is easily overlooked, since most users ask only whether a model fits and how fast the processor computes. It will explain why decoding is slow.

The table gives the values for the GPUs of this lecture, as the maker states them. These numbers date quickly. We read the pages on 2 December 2026. The reasoning of the following sections does not depend on them, and it can be repeated with the numbers of a newer GPU.

| GPU                                           | Memory                                                    | Speed of reading                                             | Speed of computing, 16 bits                                     |
|:----------------------------------------------|:----------------------------------------------------------|:-------------------------------------------------------------|:----------------------------------------------------------------|
| L4, small (NVIDIA L4 Tensor Core GPU)         | 24 GB [NVIDIA L4 Tensor Core GPU, Product Specifications] | 300 GB/s [NVIDIA L4 Tensor Core GPU, Product Specifications] | 121 TFLOP/s [NVIDIA L4 Tensor Core GPU, Product Specifications] |
| H100 in the form SXM, large (NVIDIA H100 GPU) | 80 GB [NVIDIA H100 GPU, Product Specifications]           | 3,350 GB/s [NVIDIA H100 GPU, Product Specifications]         | 990 TFLOP/s [NVIDIA H100 GPU, Product Specifications]           |

The maker lists twice these speeds of computing. They hold only for models in which many weights are zero in a pattern that the GPU prescribes, and for others they have to be halved [NVIDIA L4 Tensor Core GPU, Product Specifications]. The page of the L4 says so. The page of the H100 marks its values in the same way [NVIDIA H100 GPU, Product Specifications], without the factor. The report on Llama 3 confirms the half for this GPU. In training, 400 trillion operations per second were 41% of the peak [Grattafiori et al. 2024, Table 4], so the peak is close to 1,000 trillion . The measurement by the authors of ORCA used a third GPU, the B200. We hold no data sheet for it, so our calculation uses the H100 and the comparison is one of proportions, not of seconds.

> **Calculation.** Peak of the H100 from the report on Llama 3: 400 ÷ 0.41 = 976, 430 ÷ 0.43 = 1,000, and 380 ÷ 0.38 = 1,000 trillion operations per second

**To remember.** Read three numbers from the data sheet of a GPU: size of the memory, speed of computing, and speed of reading. Check whether the speed of computing is stated for models with many zero weights.

## 1. Memory

**In short.** The weights of a language model with 8 billion parameters occupy 16 GB. The cache of one CT with 13,824 visual tokens adds 1.8 GB, and it grows in proportion to the number of tokens. During the prefill, temporary values are needed as well. In the published measurement of ORCA, the peak was 9.2 GB above weights and cache together. The paper does not divide it further, and such values are the probable cause. Without compression, the model did not fit on a GPU of 24 GB.

### Weights

The weights are stored once, however many scans are processed. Their size is the number of parameters times the bytes for each. The running example uses bfloat16, a number format with 16 bits, or 2 bytes.

Llama 3.1 8B has 32 layers, vectors of 4,096 numbers, 32 heads for queries, and 8 for keys and values [Grattafiori et al. 2024, Table 3]. From this structure follow 8.03 billion parameters, or 16.06 GB . They occupy two thirds of the small GPU before the first token is processed. The number of parameters follows from the vocabulary of the published model, the list of all tokens that it knows, with 128,256 entries, which the report rounds to 128,000.

> **Calculation.** Weights of Llama 3.1 8B: One layer: 4 matrices of attention and 3 of the feed-forward part = 218.1 million; 32 layers: 6.98 billion. Input table and output matrix: 2 × 128,256 × 4,096 = 1.05 billion; Together 8.03 billion × 2 bytes = 16.06 GB

**To remember.** To find the memory for the weights, multiply the number of parameters by the bytes for each. Count this part once, however many scans are processed.

### The cache

For every token, each layer stores a key and a value for each of its heads. The size of the cache is therefore a product,

$$
\text{cache} = 2 \cdot n_{\text{layer}} \cdot n_{\text{KV}} \cdot d_h \cdot b \cdot S.
$$

The factor 2 stands for key and value. The number of layers is $n_{\text{layer}}$, the number of heads for keys and values is $n_{\text{KV}}$, and each head has $d_h$ numbers of $b$ bytes. $S$ is the number of tokens in the sequence, visual tokens and text together.

**The cache of the constructed scan.** Llama 3.1 8B has 32 layers, 8 heads for keys and values, and 4,096 ÷ 32 = 128 numbers for each head. With 2 bytes for each number, one token needs 131,072 bytes . The scan and the 64 tokens of text give 13,888 tokens and a cache of 1.82 GB .

> **Calculation.** Cache of one token: 2 (key and value) × 32 layers × 8 heads × 128 numbers × 2 bytes = 131,072 bytes

> **Calculation.** Cache of one CT: 13,824 visual + 64 text tokens = 13,888 tokens; 13,888 × 131,072 bytes = 1.82 GB

The measurement agrees. The authors of ORCA report 1,820 MB for 13,824 visual tokens and 36.7 MB for 216 [Liang et al. 2026c, Table 8]. They do not state how much text was in the input. Our 64 tokens were chosen because they reproduce both numbers, and the three other sizes of the cache in the same table as well .

> **Calculation.** Text tokens in the measurement: 36.7 MB ÷ 131,072 bytes = 280 tokens. Less 216 visual tokens: 64; Check with 13,824 + 64 tokens: 1,820 MB, as measured

Two properties of the formula are useful. The cache grows in proportion to the tokens, so a scan with twice the resolution in each direction needs about eight times as much. And the text is not compressed together with the scan. Compression by 64 therefore made the cache 50 times smaller, and not 64 times .

> **Calculation.** Cache after compression by 64: 216 + 64 = 280 tokens × 131,072 bytes = 37 MB; 13,888 ÷ 280 = 50 times less

Gigabytes and gibibytes

Two units are in use that differ by 7%. A gigabyte (GB) has 10⁹ bytes. A gibibyte (GiB) has 2³⁰, or 1,073,741,824 bytes. The cache of one CT is 1.82 GB or 1.70 GiB . Many programs calculate in GiB and write “GB” beside the number. This lecture uses GB, as do the data sheets above and the measurement of ORCA. The one exception is the measurement of Photon in §3, whose authors state GiB.

> **Calculation.** The same cache in GiB: 1,820,327,936 bytes ÷ 1,073,741,824 = 1.70 GiB

**To remember.** If two sizes of the same model differ by about 7%, compare the units before you search for another cause.

**To remember.** Estimate the cache before you choose a GPU: 2 × layers × heads for keys and values × numbers for each head × bytes × tokens. For Llama 3.1 8B in 16 bits this is about 1.8 GB for each uncompressed CT.

### Temporary values

Weights and cache of the example need 17.9 GB together. This would fit into the 24 GB of the small GPU, and yet the model did not run there without compression [Liang et al. 2026c, Efficiency]. The largest amount of memory in use was 27.1 GB [Liang et al. 2026c, Table 8]. The difference of 9.2 GB is not divided further in the paper. Temporary values, the intermediate results of the layers that are discarded after use, are the probable cause. The table fits this, because the difference almost vanishes with a short input. With 216 visual tokens it is 0.2 GB .

> **Calculation.** Memory at the peak beyond weights and cache: Weights and cache: 16.06 + 1.82 = 17.88 GB; 27.1 − 17.9 = 9.2 GB

> **Calculation.** The same difference with 216 visual tokens: 16.3 − 16.06 − 0.04 = 0.2 GB

One candidate for a part of them is a matrix that a program can avoid. After the last layer, each position can be given a score for every entry of the vocabulary. Only the last position is needed to predict the next token. If a program calculates the scores for all 13,888 positions, they occupy 3.56 GB . This is our conjecture and explains at most a part.

> **Calculation.** Scores for all positions: 13,888 positions × 128,256 entries × 2 bytes = 3.56 GB

The temporary values can be limited. The input is then read in several pieces, each of which adds its part to the cache [Jiang et al. 2023b, Section 2 Architectural details]. This is known as chunked prefill. Whether it would have made the example fit on the small GPU was not tested. With 216 visual tokens the largest amount was 16.3 GB [Liang et al. 2026c, Table 8], hardly more than the weights.

**To remember.** A model that should fit by its weights and cache can still run out of memory during the prefill. Look for the temporary values first, because reading the input in pieces loses no information, whereas compression may.

## 2. Operations of the prefill

**In short.** To process one CT, the language model of the example performs about 244 trillion operations. Four fifths of them pass each token through the weights, and their number grows in proportion to the tokens. One fifth compares tokens with each other in the attention, and this part grows with the square of the number of tokens.

### Tokens and weights

A weight that is applied to a token requires one multiplication and one addition. This gives two operations for each parameter and token [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Compute costs’]. The 32 layers of the example contain 6.98 of the 8.03 billion parameters. The rest are the input table, in which a token is only looked up, and the output matrix, which is needed for the last position alone. For 13,888 tokens the layers perform 194 trillion operations .

> **Calculation.** Operations in the weights: 2 × 6.98 billion × 13,888 = 194 trillion

**To remember.** For a first estimate of the prefill, multiply 2 operations by the parameters of the layers and by the number of tokens. The comparisons between tokens have to be added.

### Tokens and tokens

Attention adds a second part. Each token is compared with all earlier ones, and their values are added up with the resulting weights. Among $S$ tokens there are about $S^2/2$ pairs, because a token sees only the ones before it. For each pair, one layer multiplies and adds 4,096 numbers for the comparison, over all heads together, and another 4,096 for the sum of the values.

**Attention over the constructed scan.** The 13,888 tokens form 96 million pairs. Over 32 layers their comparison costs 51 trillion operations . Together with the weights, the prefill needs 244 trillion, and attention has a share of 21% .

> **Calculation.** Operations of attention: Pairs of a token and an earlier one: 13,888² ÷ 2 = 96 million; For each pair and layer: 2 × 4,096 for the comparison and 2 × 4,096 for the sum = 16,384; × 32 layers = 51 trillion

> **Calculation.** Operations of the prefill: 193.9 + 50.6 = 244 trillion; Share of attention: 50.6 ÷ 244.4 = 21%

After compression by 64, 280 tokens remain. The number of operations falls to 3.9 trillion, 62 times fewer . The share of attention is then negligible.

> **Calculation.** Operations after compression by 64: In the weights: 2 × 6.98 billion × 280 = 3.9 trillion; Attention: 0.02 trillion; 244 ÷ 3.9 = 62 times fewer

It is often said that the cost of a transformer grows with the square of its input. For the scan of the example this is not yet the main effect. Halving the tokens halves the larger part of the work and quarters the smaller. For much longer inputs the square takes over. An example is a scan at a spacing of 1 mm with 110,592 tokens, to which exercise 5 returns.

244 or 324 trillion operations

Published counts for the same model can differ, because authors count different things. The authors of ORCA report 324 trillion operations for the uncompressed scan and 4.5 trillion for 216 tokens [Liang et al. 2026c, Table 8]. They do not say how they counted. Both numbers result if every parameter is counted for every token, including the input table and the output matrix, and if attention is counted over all pairs, including those with later tokens . A program that skips what is not needed performs 244 trillion. This explanation is ours, from the agreement of the numbers.

> **Calculation.** The other count: All weights: 2 × 8.03 billion × 13,888 = 223 trillion; Attention over all pairs: 2 × 50.6 = 101 trillion; Together 324 trillion. With 280 tokens: 4.5 trillion

**To remember.** Counts of operations from two papers can be compared only if both state what was counted. A difference of a third may lie in the counting alone.

**To remember.** At the length of one CT, the operations of the prefill grow roughly in proportion to the number of tokens. The square of the length becomes the main part only for inputs that are several times longer.

#### The length at which attention overtakes (research level)

Both parts are equal when the operations in the weights of one layer match those of its attention. With $P$ parameters in a layer and $d_{\text{model}} = 4{,}096$ numbers over all query heads,

$$
2 P S = 2\, d_{\text{model}}\, S^2, \qquad\text{so that}\qquad S = \frac{P}{d_{\text{model}}}.
$$

The right side of the first equation is the sum over $S^2/2$ pairs with four operations for each of the $d_{\text{model}}$ numbers. For the example, the two parts are equal at 53,248 tokens , almost four times the length of the constructed scan. The formula assumes that all layers have full attention. If most layers use another layout (see §5), the length is greater.

> **Calculation.** Length at which attention equals the weights: Per layer: 2 × 218.1 million × S = 2 × 4,096 × S²; S = 218.1 million ÷ 4,096 = 53,248

**To remember.** To find out whether attention dominates your prefill, divide the number of parameters of a layer by the length of a query, all heads together, and compare the result with the length of your input. This holds only if all layers have full attention.

## 3. Time

**In short.** Every step takes at least as long as its computing and at least as long as its reading from memory. The prefill has to compute much with few weights, and waits for computing. Decoding computes little but has to read all weights from memory for every token, and waits for the memory. Compression of the scan shortens the first almost completely and the second hardly at all. When a scan was compressed by 64 in a measurement on one GPU, the time of the prefill fell by 97%, and the time of the report by 22%.

### Two limits

A processor can compute only with numbers that have arrived from its memory. A step therefore has two lower limits. One is the number of operations divided by the speed of computing, and the other is the number of bytes divided by the speed of reading. Weights and cache have to be moved to the computing units once for each pass [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Memory costs’]. Both can go on at the same time, so the longer of the two decides.

The phases differ in how often a weight is used after it has been read. In the prefill, a weight is read once and applied to all 13,888 tokens. In decoding, it is read once and applied to a single token. Then the next token is due, and the weights have to be read again, because the fast memory beside the computing units is far too small to keep them.

Real programs do not reach the values of the data sheet. For the calculation we assume that the prefill reaches 40% of the speed of computing, and that decoding reaches 50% of the speed of reading. The first value has some support. The training of the largest Llama 3 model reached 38 to 43% [Grattafiori et al. 2024, Table 4], and a prefill of large batches on other processors 76% [Pope et al. 2022, Section 1 Introduction]. The second is an assumption.

The measurement of ORCA on the small L4 allows a check of both. The prefill of a scan with 8 visual tokens and the text took 77.0 milliseconds [Liang et al. 2026c, Table 8]. In this time all weights had to be read once, which requires at least 65% of the speed of the data sheet . The prefill with 216 visual tokens took 132.9 milliseconds [Liang et al. 2026c, Table 8]. By our count of operations this is 24% of the speed of computing . Our shares of 40 and 50% are thus plausible and not exact: on the L4, the share of computing was lower and that of reading higher. The L4 is a different GPU, and a longer prefill can use the computing units better.

> **Calculation.** Share of the speed of reading on the L4: Weights without the input table: 15.01 GB ÷ 0.0770 s = 195 GB per second; 195 ÷ 300 = 65%

> **Calculation.** Share of the speed of computing on the L4: 216 visual tokens: 3.93 trillion operations ÷ 0.1329 s = 30 trillion per second; 30 ÷ 121 = 24%

For this reason we repeat the calculations with four combinations of the two shares, from the full values of the data sheet to a quarter of the speed of reading. A result that depends on them is given for 40 and 50% first, and then as the range over the four combinations. The range shows how sensitive a result is. It is not a limit, because a real system can lie outside. The two shares from the L4 are no measurements either. The 24% rest on our count of operations, and the 65% are a lower limit from another prefill. If both held for the H100, compression by 64 would save 41% of a report, slightly more than in any of the four .

> **Calculation.** Saving with the shares estimated from the L4: 24% of the computing and 65% of the reading rate, used for the H100 as an example; All tokens: 1.03 s + 250 × 7.73 ms = 2.96 s; 216 tokens: 0.02 s + 250 × 6.91 ms = 1.74 s; Saving: 41%

**Figure 1.** What each phase waits for. Time for computing and for reading from memory, for the prefill of one CT and for one step of decoding, on a logarithmic axis. The longer bar decides. Prefill waits for computing, and decoding for the memory. *Try:* compress the scan, or let one step serve 32 scans. *Simplified:* Llama 3.1 8B in 16 bits on an H100, with 40% of the speed of computing and 50% of the speed of reading, both assumed. The data moved during the prefill are a lower limit.

**To remember.** Ask how often a weight is used after it has been read from memory. In the prefill it serves thousands of tokens, and in decoding a single one. This is why the same model on the same GPU waits for different things.

### The first word and the following ones

**The prefill of the constructed scan.** The H100 is assumed to reach 40% of 990 trillion operations per second. The 244 trillion operations of §2 then take 0.62 seconds . Reading the weights once takes about 9 milliseconds and does not matter.

> **Calculation.** Prefill of one CT: 40% of 990 = 396 trillion operations per second; 244 ÷ 396 = 0.62 s

**One further word.** For each output token the GPU reads the weights, except for the input table, and the cache. Together these are 16.83 GB . At half the speed of the data sheet this takes 10 milliseconds, whereas the computing takes less than 0.1 . The units that compute are idle for about 99% of the time.

> **Calculation.** Data read for each output token: Weights without the input table: (6.98 + 0.53) billion × 2 bytes = 15.01 GB; With the cache: 15.01 + 1.82 = 16.83 GB

> **Calculation.** Time of one output token: 50% of 3.35 TB per second = 1.675 TB per second; Reading: 16.83 GB ÷ 1.675 TB per second = 10.0 ms; Computing: 22 billion operations ÷ 396 trillion per second = 0.06 ms

This answers the question of the introduction. The first word waits for the processing of 13,888 tokens, and each following word for one passage through the weights. In the example the wait for the first is about 60 times as long, and 30 to 120 times with the other shares. Figure 1 shows the two cases.

It also explains a fact that may seem strange. The cache of the scan adds only 1.82 GB to the 15.01 GB of weights that are read for each token. Even if the scan vanished from the cache, each word would take nine tenths of the time.

**To remember.** If a single report is written too slowly, look for a GPU with faster memory and not for one that computes faster. In our calculation for one report at a time, the units that compute are idle for about 99% of the time while a word is written.

### A report before and after compression

**All tokens.** The 250 tokens of the report take 2.51 seconds. With the prefill the report takes 3.13 seconds, of which the prefill has a share of 20% .

> **Calculation.** Time of a report, all tokens: 250 × 10.0 ms = 2.51 s; 0.62 + 2.51 = 3.13 s. Share of the prefill: 20%

**216 visual tokens.** The prefill shrinks to 0.01 seconds, and each output token still needs 9.0 milliseconds. The report takes 2.26 seconds .

> **Calculation.** Time of a report, 216 visual tokens: Prefill: 3.93 ÷ 396 = 0.010 s; Each token: (15.01 + 0.04) GB ÷ 1.675 TB per second = 9.0 ms. 250 of them: 2.25 s; Together 2.26 s

**The saving.** Compression by 64 removes 98% of the prefill and 28% of the report .

> **Calculation.** Savings by compression by 64, calculated: Prefill: 1 − 0.010 ÷ 0.62 = 98%; Report: 1 − 2.26 ÷ 3.13 = 28%

**Figure 2.** A report with all tokens and with 216. Each row is one answer. The first block is the prefill, and the lines after it are output tokens (only every second or fourth one is drawn where they are too close). Compression removes most of the wait before the first word, and the writing takes almost as long as before. *Try:* change the length of the answer. For a single word, almost the whole time is saved, and for a long text very little. *Simplified:* calculated for one scan at a time with the assumptions of Figure 1. The encoder is not included.

The seconds depend on the assumed shares, and with the four combinations the report takes between 1.5 and 5.6 seconds . The saving changes less. It lies between 20 and 40% for the report and at 97 to 98% for the prefill.

> **Calculation.** Time of a report, all tokens, with other shares of the peak: 100% of computing and 100% of reading: 1.5 s; 40% and 100%: 1.9 s; 80% and 50%: 2.8 s; 40% and 25%: 5.6 s

> **Calculation.** Saving for a report with other shares of the peak: 100% computing, 100% bandwidth: 25%; 40% and 100%: 40%; 80% and 50%: 20%; 40% and 25%: 20%

The saving for the report, 28%, is larger than the share of the prefill, 20%. Compression also makes the cache smaller, and the cache is read again for every output token. In the example each token then takes 9.0 in place of 10.0 milliseconds. Over 250 tokens this adds 0.27 seconds to the 0.61 seconds saved in the prefill.

The length of the answer matters more (Figure 2). For an answer of 5 tokens, such as “yes” with a sign or two, compression saves 92% of the time. For 1,000 tokens, as in a model that writes down its reasoning before the report, it saves 16% .

> **Calculation.** Saving with other lengths of the answer: 5 tokens: 0.67 s to 0.05 s, 92%; 1,000 tokens: 10.7 s to 9.0 s, 16%

**To remember.** Estimate the share of the prefill in the whole time before you compress a scan. Strong compression, such as by 64, saves about this share, and a part of every decoding step as well, because the cache that is read becomes smaller. The share is large for short answers and small for long ones.

### The measurement

The authors of ORCA measured the same language model on a B200. Each value is the median of three runs [Liang et al. 2026c, Table 8].

| Visual tokens |                                Prefill | Time for each report | Largest memory |
|--------------:|---------------------------------------:|---------------------:|---------------:|
|        13,824 | 371.5 ms [Liang et al. 2026c, Table 8] |               1.84 s |        27.1 GB |
|           216 |  11.8 ms [Liang et al. 2026c, Table 8] |               1.43 s |        16.3 GB |
|            64 |  11.5 ms [Liang et al. 2026c, Table 8] |               1.43 s |        16.2 GB |
|             8 |  11.6 ms [Liang et al. 2026c, Table 8] |               1.43 s |        16.1 GB |

The prefill fell by 97% and the report by 22% . The rest of the time, which is mostly decoding, hardly changed, from 1.47 to 1.42 seconds . The authors give the same explanation, namely that decoding dominates these short runs [Liang et al. 2026c, Efficiency]. The measurement thus confirms the direction of our calculation, on another GPU: the prefill almost disappears, and most of the report remains.

> **Calculation.** Savings with 216 in place of 13,824 tokens, measured: Prefill: 1 − 11.8 ÷ 371.5 = 97%; Report: 1 − 1.43 ÷ 1.84 = 22%

> **Calculation.** The rest of the measured time: All tokens: 1.84 − 0.37 = 1.47 s; 216 tokens: 1.43 − 0.01 = 1.42 s

It confirms the size of the saving only roughly. That 22% measured and 28% calculated are so close is partly chance. The measured reports had probably at most 158 tokens (see the last part of this section), and not 250. For 158 tokens the calculation gives a saving of 35%, or 25 to 49% with the other shares, and for shorter reports even more . The measured time without the prefill became 3% shorter, whereas our calculation expects 11% for each token . The calculation therefore has the direction right and overestimates the saving. A possible explanation, which is ours, is that each token in the measurement needed additional time that depends neither on the weights nor on the cache, for example for the program that controls the GPU. Such a time would lower the saving. The real shares on the B200 may also differ from ours. The paper gives no numbers with which this could be tested.

> **Calculation.** Saving for a report of 158 tokens: All tokens: 0.62 + 158 × 10.0 ms = 2.21 s; 216 tokens: 0.01 + 158 × 9.0 ms = 1.43 s; 1 − 1.43 ÷ 2.21 = 35%; With the other shares of the peak: 25 to 49%

> **Calculation.** The rest of the report, measured and calculated: Measured: 1 − 1.42 ÷ 1.47 = 3% shorter; Calculated: 1 − 8.98 ÷ 10.05 = 11% shorter

The last two rows show a second effect. Below 216 tokens nothing more was gained on this GPU. A very short input no longer keeps the computing units busy, and the prefill then takes about as long as one passage through the weights. In our calculation for the H100, 216 visual tokens are already close to this point, with 10 milliseconds for computing and 9 for reading the weights.

The abstract of the paper says that the method is 31 times faster [Liang et al. 2026c, Abstract] for each scan. The table shows that this factor belongs to the prefill. For the report as a whole it is 1.3 .

> **Calculation.** The two factors: Prefill: 371.5 ÷ 11.8 = 31; Report: 1.84 ÷ 1.43 = 1.3

**To remember.** When a paper reports a speed-up, look for the phase to which it belongs. A factor of 31 for the prefill was a factor of 1.3 for the report.

### Other measurements

Several other papers on CT report times. Apart from the one on ORCA, we found none among the held papers, which are the publications collected for this series, that separates the two phases. Several methods that remove visual tokens show that the number of tokens alone does not predict the time. In each comparison the authors tested their own method against others.

**Photon** removes visual tokens according to the question. On questions about chest CT, with a language model of 3 billion parameters, the tokens fell from 7,000 to about 390 for each case, a mean that is given for the training, and the speed of the answers rose from 2.30 to 4.12 tokens per second [Fang et al. 2026, Table 4]. With 18 times fewer tokens the speed was 1.8 times higher . The authors call the gain in speed modest, because the cache is in use [Fang et al. 2026, Section 4.3 Ablation Study]. The larger gain was in memory. The largest amount in use fell from 26.0 GiB with all tokens [Fang et al. 2026, Table 4] to 9.2 GiB [Fang et al. 2026, Table 4]. As in §1, the maximum with all tokens was far above the size of the weights, which are about 6 GB for 3 billion parameters in 16 bits.

> **Calculation.** Photon against the full sequence: Tokens: 7,000 ÷ 390 = 18 times fewer; Speed: 4.12 ÷ 2.30 = 1.8 times higher

**MedARC** was compared with other pruning methods on reports for CT-RATE, with a language model of 4 billion parameters. Keeping 80% of the tokens reduced the time from 11.31 to 7.18 seconds [Zhu et al. 2026a, Table 1]. HiPrune kept only 33% and needed 6.81 seconds [Zhu et al. 2026a, Table 1]. Without a fifth of the tokens the time was thus 37% shorter, and without two thirds of them only 40% . A third method kept 71% and needed 4.58 seconds [Zhu et al. 2026a, Table 1], but its reports resembled the references much less. For short answers to questions, where our calculation expects the largest saving, the methods saved between 3% [Zhu et al. 2026a, Table 1] and 43% [Zhu et al. 2026a, Table 1] , and again not in the order of the tokens that they kept. Our calculation cannot explain these results. The paper states neither the length of the output nor the time of each phase, so the cause remains open.

> **Calculation.** Time for a report after pruning: MedARC, 80% of the tokens: 1 − 7.18 ÷ 11.31 = 37% saved; HiPrune, 33% of the tokens: 1 − 6.81 ÷ 11.31 = 40% saved

> **Calculation.** Time for an answer to a question after pruning: HiPrune: 1 − 1.25 ÷ 1.39 = 10% saved; MedARC, 79% of the tokens: 1 − 0.90 ÷ 1.39 = 35% saved; MedPruner: 1 − 0.79 ÷ 1.39 = 43% saved; MedARC, 53% of the tokens: 1 − 1.35 ÷ 1.39 = 3% saved

**Two papers contradict each other on HiPrune.** In the comparison by the authors of MedARC, HiPrune shortened a report by 40%. In the comparison by the authors of Photon, it slowed the answers down, from 2.30 to 0.76 tokens per second [Fang et al. 2026, Table 3], although it kept fewer tokens. VisionZip, another method, saved time in the first comparison and at best almost none in the second [Fang et al. 2026, Table 3]. The authors of Photon give two reasons. Such methods are not adapted to a fast program for attention in the encoder [Fang et al. 2026, Section 4.1 Comparative Evaluation, ‘4.1.1 Comparative Evaluation with Token Pruning Meth…], or they need additional calculations in all of its layers [Fang et al. 2026, Section 4.1 Comparative Evaluation, ‘4.1.1 Comparative Evaluation with Token Pruning Meth…]. The two comparisons also differ in the language model and in the measure, since one gives seconds for a whole output and the other tokens per second. The kind of output alone does not explain the contradiction, because HiPrune also saved time on short answers in the first comparison [Zhu et al. 2026a, Table 1], with 1.25 in place of 1.39 seconds. Which of the differences decides was not tested.

**MedPruner** also has two results. Its authors measured reports on the AMOS-MM data, which contain abdominal CT and MRI [Liu et al. 2026c, Section 3.1 Experiment Setting], with a language model of 7 billion parameters [Liu et al. 2026c, Table 3]. With 54% of the tokens, the time fell from 9.21 to 7.93 seconds [Liu et al. 2026c, Section 3.3 Ablation Study], by 14%. In the comparison of MedARC on CT-RATE, it kept 79% of the tokens and the time fell to 7.43 seconds [Zhu et al. 2026a, Table 1], by 34% . The saving therefore depends on more than the method.

> **Calculation.** MedPruner in two papers: Its own, 54% of the tokens: 1 − 7.93 ÷ 9.21 = 14% saved; That on MedARC, 79% of the tokens: 1 − 7.43 ÷ 11.31 = 34% saved

**MedScribe**, an agent for CT reports, was compared by its authors with other systems on an H100. It needed 17.57 seconds for each scan, without the time for the outlines of the organs [Orlando et al. 2026, Table 9]. MedGemma 1.5 with 4 billion parameters needed 19.36 seconds for each scan, with 33,776 tokens [Orlando et al. 2026, Table 9], and CT-CHAT 7.62 seconds [Orlando et al. 2026, Table 9]. For MedGemma, the limits of the data sheet would allow about 2.5 seconds, even if all text was output . The number of its parameters comes from the report on Gemma 3 (Team et al. 2025), on which it is based. The estimate leaves out the attention, the cache, and the encoder, and the paper does not say where the remaining time went.

> **Calculation.** Least time for MedGemma 1.5 with 4 billion parameters on an H100, at the full peak: Visual tokens: 128 slices × about 256 = 32,768; Text: 33,776 − 32,768 = 1,008 tokens, all counted as output; Prefill, weights only: 2 × 3.21 billion × 32,768 ÷ 990 trillion per second = 0.2 s; Output, weights only: 1,008 × 2 bytes × 3.88 billion ÷ 3.35 TB per second = 2.3 s

**To remember.** Do not infer the time of a pruning method from the number of tokens that it keeps. The same method saved time in one comparison and cost time in another.

### Steps that the calculation leaves out

The language model is the last step of a pipeline. Before it, the scan is loaded and resampled, and an encoder produces the visual tokens. Some systems also outline the organs. These steps follow one another for a single scan, and their times add up.

Preparing the scan can take longer than writing the report. The authors of CARE, an encoder with classifiers for head, chest, and abdomen, measured the steps before a language model would begin. They started from a file that had already been converted from the format of the scanner [Zhuang et al. 2026, Table 41]. On a GPU with 24 GB and with an input of 112 × 336 × 336 voxels, a chest CT needed a median of 7.60 seconds for loading, resampling, and cropping, and 0.18 seconds for the encoder [Zhuang et al. 2026, Table 42]. In our example, the whole report takes 3.13 seconds, or between 1.5 and 5.6 with the other shares.

The encoder itself can also be slow. The authors of Pillar-0, another 3D encoder, compared their network with a standard vision transformer on inputs of 384 × 384 × 384 voxels and patches of 6 voxels. The transformer needed 38.8 seconds for each scan and their own network 0.2 [Agrawal et al. 2025b, Section 2.6 Ablation Study]. This grid has 64 × 64 × 64 patches, 19 times as many as the constructed scan, so the first number is not to be expected at 13,824 tokens.

Outlines of organs cost time too. ORCA needs them in order to decide which tokens to merge [Liang et al. 2026c, ORCA: ORgan-Centroid Aggregation, ‘Organ guidance’]. The program that makes them took 34 seconds for an examination of the abdomen [Wasserthal et al. 2022, Runtime] and 53 seconds for chest and abdomen together [Wasserthal et al. 2022, Runtime] in its fast version, on the computer of its developers with an RTX 3090 [Wasserthal et al. 2022, Runtime]. The compression that follows saved 0.41 seconds for each report on a B200, which is a larger GPU. If the outlines are not needed for another purpose, a method that depends on them can cost far more time than it saves. Its use then lies in the memory, or in cases where the outlines are prepared in advance.

**To remember.** Compare a saving at the language model with the time of all steps before it. Include the steps that the saving itself requires, such as an outline of the organs.

#### Data moved during the prefill (research level)

The claim that the prefill waits for computing needs a check. Beside the weights, it has to move the vectors of all tokens. For a matrix with $m$ inputs and $n$ outputs, at least $S(m+n)$ numbers are read or written. Summed over the seven matrices of each layer and all 32 layers, and with the weights, these are 87 GB. At half the speed of the data sheet this takes 52 milliseconds, a twelfth of the time for computing . The margin is wide, though real programs move more than this minimum. The conclusion would change only if they moved about twelve times as much.

> **Calculation.** Data moved during the prefill, at least: Inputs and outputs of all matrices: 13,888 × 2,621,440 numbers × 2 bytes = 73 GB; Weights of the layers: 14 GB; 87 GB ÷ 1.675 TB per second = 52 ms, against 618 ms for computing

One way in which they once did was to write down the whole matrix of comparisons between tokens. FlashAttention avoids this by working on small tiles of the matrix [Dao et al. 2022, Abstract], with the same result up to rounding. It leaves the number of operations unchanged and lowers the traffic.

**To remember.** To check whether a phase waits for computing, estimate the least amount of data that it has to move, and compare the two times. Leave a margin, because real programs move more than this minimum.

#### The length of the measured reports (research level)

The paper on ORCA does not state how long the generated reports were. The second GPU gives a hint. On the L4, a report with 216 visual tokens took 8.06 seconds, of which 132.9 milliseconds were the prefill [Liang et al. 2026c, Table 8]. The L4 needs at least 50 milliseconds to read the weights once. If the scans were processed one at a time, a report had at most 158 tokens. On the B200 this means at least 9 milliseconds for each token .

> **Calculation.** Longest possible report in the measurement: L4, one token: 15.01 GB ÷ 300 GB per second = 50 ms; (8.06 − 0.13) s ÷ 50 ms = 158 tokens; B200: 1.42 s ÷ 158 = 9 ms for each token

This is close to the 9.0 milliseconds that we calculated for the H100 at half its speed of reading. The agreement is no proof of our assumption, because the B200 is a different GPU and the length is only an upper limit.

**To remember.** A time on a slow GPU limits the length of the output from above: divide it by the time needed to read the weights once. This makes it possible to check published times whose authors do not state the length.

## 4. Many questions on one scan

**In short.** If a model is asked about 18 findings one by one, it may process the same scan 18 times. This is unnecessary if the scan stands before the question. The keys and values of a token depend only on what stands before it, so the cache of the scan can be calculated once and used for all questions. If the question stands first, almost nothing can be reused.

### One prefill for each question

Models are often tested with one question for each finding. CT-RATE has 18 findings (see Lecture 1.3 §1). The authors of MedGemma 1.5 asked about each of them separately [Sellergren et al. 2026, Section 3.2 New Multi-Modal Evaluations, ‘3.2.1 Condition Classification from 3D CT and M…], and because of the time that this took they tested only some of their models on this data set [Sellergren et al. 2026, Appendix A CT-RATE Evaluation]. The paper does not say whether the scan was processed anew for each question.

**Eighteen questions on the constructed scan.** If each question is a new input, the prefill is repeated 18 times. This costs 4,400 trillion operations and 11 seconds . The answers themselves, each a “yes” or a “no”, take hardly any time.

> **Calculation.** Eighteen questions, the scan read each time: 18 × 244 = 4,400 trillion operations; 18 × 0.62 s = 11 s

**To remember.** If a model was tested with one question for each finding, check whether the paper states if the scan was processed anew each time. With answers of one word, the repeated prefills can take almost the whole time.

### The scan before the question

The key and the value of a token are calculated from this token and the ones before it. Two inputs that begin with the same tokens therefore have the same cache up to the first token that differs. A server can keep this common part and reuse it for every input that begins in the same way [Zheng et al. 2023a, Section 3 Efficient KV Cache Reuse with RadixAttention]. This is called prefix caching.

Whether it helps is decided by the order of the input. In the example, 20 tokens of text and the scan come first, and the question follows. All 18 inputs then share 13,844 tokens and differ only in the last 44. If the question stood before the scan, they would share only the text before the question, and the scan would have to be processed again each time. Its tokens are the same, but their keys and values are not, because they have taken in a different question.

**The scan is read once.** With the scan first, the scan is processed once, and each of the 18 questions adds only its own 44 tokens. In all, this takes 260 trillion operations in place of 4,400, and about 0.8 seconds in place of 11 . With the other shares of the peak it takes 0.3 to 1.0 seconds in place of 4 to 11 . The price is memory, since the cache of 1.8 GB has to be kept until the last question.

> **Calculation.** Eighteen questions, the scan read once: Scan and the text before it: 13,844 tokens, 243 trillion operations; One question of 44 tokens: 0.9 trillion, all 18: 17 trillion; Together 260 trillion, 17 times fewer; Time: 0.62 s for the scan. A question is so short that reading limits it: 18 × 10 ms = 0.18 s. Together 0.8 s

> **Calculation.** Eighteen questions with other shares of the peak: 100% of computing and 100% of reading: 4 s against 0.3 s; 40% and 100%: 11 s against 0.7 s; 80% and 50%: 6 s against 0.5 s; 40% and 25%: 11 s against 1.0 s

The order also has a disadvantage. If the scan comes first, its tokens are processed without knowledge of the question, and only the tokens of the question and the answer can select what matters. We know of no held study that compared the two orders on CT for the quality of the answers. The order has to be the same in training and in use.

The saving is smaller when the answers are long. NV-Reason-CT, for example, writes reasoning before its “yes” or “no” [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]. If this took 200 tokens for each finding, a number chosen by us, the 18 answers would need 36 seconds of decoding when they are written one after another. The repeated prefill of 11 seconds would then be the smaller part. This holds for all four combinations of shares.

> **Calculation.** Eighteen questions with written reasoning: 18 × 200 tokens × 10 ms = 36 s

**To remember.** Put the scan before the question, in training and in use, if several questions concern one scan. Everything before the first difference can be reused, and nothing after it. This lowers the cost. We know of no held study that tested on CT what the order does to the answers.

Conditions for the reuse in a server

Reuse is a function of the server program and has to be possible there. In vLLM, a widely used program, the cache is divided into blocks of a fixed number of tokens, and only full blocks are kept [Automatic Prefix Caching¶, Automatic Prefix Caching]. In the sequence of tokens, an image appears as a row of equal placeholders. The program therefore adds a code calculated from the image [Automatic Prefix Caching¶, Automatic Prefix Caching], so that the caches of two patients are not confused.

When memory becomes scarce, a part of the stored caches has to give way. In SGLang, another server program, the part that was used least recently is removed first [Zheng et al. 2023a, Section 3 Efficient KV Cache Reuse with RadixAttention]. If the questions on one scan are spread over an hour, its cache may be gone in between. Processing the scan again then costs 0.6 seconds in the example, which is acceptable for a person at the screen.

A server that several hospitals share needs a further precaution. From the waiting time, a user could infer whether an input had been read before. vLLM allows the reuse to be restricted to one group of users [Automatic Prefix Caching¶, Automatic Prefix Caching].

**To remember.** Test the reuse on your own server: send two questions on the same scan and compare the times to the first token. If the scan has thousands of tokens and the second time is not clearly shorter, the scan was probably processed twice. With a few hundred tokens the prefill is too short for this test, and loading and encoder have to be timed separately.

### One question for all findings

The alternative is to ask once and let the model name all findings that are present. The authors of NV-Reason-CT compared both ways with their own model on the 3,002 scans of the CT-RATE validation set. The macro F1 was 0.6100 for the single question and 0.6140 for separate ones [Myronenko et al. 2026, Section 5.1 CT-RATE evaluation, ‘Unified evaluation strategy’]. No uncertainty is given for the difference of 0.004, and Lecture 1.3 §4 shows how to judge such a small one.

One question needs one prefill and writes one list. With a reused cache the prefill is no longer an argument, and what remains is the length of the answers. The single question also changes the task. A finding that was named first can influence the next, and a finding that is missing from the list counts as absent, whether the model considered it or not.

**To remember.** Compare the two ways on your own data before you choose the single question. It saves decoding if the list is shorter than the separate answers together, and it no longer shows whether the model considered each finding.

## 5. Attention layouts and number formats

**In short.** Compression of the scan is one of three ways to lower the cost. The second is a language model whose layers store fewer keys and values. It saves much memory and, for a single report, little time. The third is to store the weights with fewer bits. It shortens every step of decoding, on which compression has only a small effect. All three can change the reports, and the calculation does not show how.

### Attention layouts

The formula of §1 contains the number of layers and of heads. Both can be reduced for the cache without making the model smaller. This is decided when the model is trained, and whoever chooses a language model chooses its cache too. There are three common ways.

- **Fewer heads for keys and values.** Llama 3.1 8B already uses 8 in place of 32. With 32 heads, one CT would need 7.28 GB [Calculation: Cache with 32 heads for keys and values: 4 × 1.82 = 7.28 GB].
- **Local layers.** Most layers see only the most recent tokens, and older ones leave their cache. The layers of Gemma 3, for example, keep 1,024 tokens, except for one layer in six [Team et al. 2025, Section 1 Introduction] that sees the whole input.
- **Layers with a fixed state.** Some layers do not store single tokens at all. They keep a matrix of constant size [Yang et al. 2024, Section 1 Introduction] that is updated by each token. In Qwen3.5-4B, the language model of NV-Reason-CT, 24 of 32 layers are of this kind [Qwen/Qwen3.5-4B, Model Overview].

**Figure 3.** Size of the cache for three layouts. All layers of Llama 3.1 8B store every token. In the second line the same model is given the layout of Gemma 3, with 5 layers that see everything and 27 local ones. The third line is Qwen3.5-4B, a smaller model, with 8 layers that store every token. *Try:* store the cache with fewer bits. *Simplified:* the second model does not exist and shows only the effect of the layout. The 64 tokens of text are included. The fixed state of Qwen3.5-4B is counted with 4 bytes for each number, which its description does not state.

Figure 3 compares the three. For one CT, Qwen3.5-4B needs 0.46 GB, and a fixed 0.05 GB for its other layers, if each number of the state takes 4 bytes, which we assume .

> **Calculation.** Cache of Qwen3.5-4B for one CT: 2 × 8 layers × 4 heads × 256 numbers × 2 bytes = 32,768 bytes for each token; 13,888 tokens: 0.46 GB; Fixed state of the 24 other layers: 24 × 32 × 128 × 128 numbers × 4 bytes = 0.05 GB

**Memory and time are different savings.** If Llama 3.1 8B had the local layers of Gemma 3, the cache of the constructed scan would fall from 1.82 to 0.40 GB, by 78%. A single report would take only 10% less time, or 9 to 11% with the other shares . The operations in the weights remain, and so does the reading of the weights for each token.

> **Calculation.** Cache and time with five global and 27 local layers: One layer and token: 4,096 bytes; 5 × 13,888 + 27 × 1,024 = 97,088 tokens × 4,096 bytes = 0.40 GB, 78% less; Prefill: 208 trillion operations, 0.53 s. Each token: (15.01 + 0.40) GB ÷ 1.675 TB per second = 9.2 ms; Report: 2.82 s, 10% less

What a layer no longer stores, it cannot read later. For a CT, a span of 1,024 tokens is less than two of the 24 layers of the token grid. The consequences for the report are the subject of Lecture 3.1 §4.

**To remember.** A sparing attention layout lets more scans fit into the memory. Do not expect a single report to be written much faster.

### Fewer bits for the weights

Decoding waits for the weights to be read from memory. If each weight is stored with 8 bits in place of 16, only half as many bytes have to be moved. This is called quantisation. Each number is rounded to one of a few values, 256 for 8 bits and 16 for 4 bits, and a scale is stored for each group of numbers.

**Weights with 8 and with 4 bits.** With 8 bits the report on the constructed scan takes 2.01 seconds, 36% less than with 16. With 4 bits it takes 1.45 seconds, 54% less (45 to 60% with the other shares) . The scales are neglected here, and the prefill is assumed to be unchanged, because the weights are converted back to 16 bits before the multiplication.

> **Calculation.** Weights with fewer bits: 8 bits: 8.03 GB. Each token: (7.50 + 1.82) GB ÷ 1.675 TB per second = 5.6 ms. Report: 2.01 s, 36% less; 4 bits: 4.01 GB. Each token: 3.3 ms. Report: 1.45 s, 54% less

Whether fewer bits or fewer tokens save more depends on the GPU. With 40 and 50%, 8 bits save 36% of the time of a report and compression by 64 saves 28%. Over the four combinations of shares, 8 bits save between 30 and 40%, and compression between 20 and 40%. In one of the four, where the memory is read at its full speed and computing reaches 40%, compression saves more . The two measures reduce different parts, and they can be combined. The prefill becomes shorter with fewer bits only if the GPU also multiplies in the small format. The two GPUs of our table do this twice as fast in 8 bits as in 16 [NVIDIA L4 Tensor Core GPU, Product Specifications], according to the maker.

> **Calculation.** Savings for a report with other shares of the peak: 100% of computing and 100% of reading: 8 bits 37%, compression by 64 25%; 40% and 100%: 8 bits 30%, compression by 64 40%; 80% and 50%: 8 bits 40%, compression by 64 20%; 40% and 25%: 8 bits 40%, compression by 64 20%

Rounding changes the model, and its effect on the answers has to be measured. Tests with medical text exist, and Lecture 5.2 §3 presents them. We searched the held papers for a test of a vision-language model for CT with rounded weights and found none.

Fewer bits for the cache

The cache can be stored with fewer bits as well. With 8 bits, the cache of one CT falls to 0.91 GB. For a single report this saves little time, since the cache is only a ninth of what is read for each token. In a batch of 32 scans, where the caches are the larger part (see §6), it saves about 40% of each step.

How far one can go depends on the way of rounding. The authors of KIVI stored the cache of Llama 2 with 7 billion parameters in 2 bits and tested it with questions on text. Simple rounding reduced the share of right answers in one test from 63.88 to 39.88% [Liu et al. 2024a, Table 3]. Another grouping of keys and values, again with 2 bits for all tokens, reached 59.08% [Liu et al. 2024a, Table 3]. Their own method, which uses this grouping and keeps a small part of the cache in full precision [Liu et al. 2024a, Table 3], reached 63.05% [Liu et al. 2024a, Table 3]. On a test with calculations it lost a little as well, 12.74 against 13.50%, whereas the grouping alone fell to 5.76%. Nothing of this was tested with visual tokens.

**To remember.** In our calculation, fewer bits in the cache save time mainly when many scans are processed together. Ask for the way of rounding as well as for the number of bits: in one study with text, two ways of rounding to 2 bits gave very different results.

**To remember.** Match the measure to the limit. Fewer visual tokens shorten the prefill, fewer bits in the weights shorten decoding, and a sparing layout reduces the memory for each scan and, in a large batch, the time of each step.

## 6. Capacity of a server

**In short.** Several reports can be written at the same time, because one reading of the weights serves all of them. The number of scans is limited by the memory for their caches. In such a batch, the prefills of all scans and the reading of all caches become the main cost, and compression of the scan then saves far more than for a single report. In our calculation for 32 scans, an H100 then writes about eleven times as many reports per hour, and 8 to 17 times with other assumptions, without the work of the encoder.

### Batches

In decoding, the units that compute are idle for most of the time, while the weights are read for a single token. If several reports are written together, each weight that arrives is used for all of them. Such a group is called a batch. A batch raises the number of reports per hour, the *throughput*. Each single report takes longer, since its waiting time, the latency, now includes the work for the others.

Every scan in the batch needs a cache of its own, because the cache, unlike the weights, belongs to one sequence [Pope et al. 2022, Section 2 Inference Cost Tradeoffs, ‘Compute costs’]. The memory that the weights leave free, divided by the cache of one scan, is thus the largest possible batch. For the three GPUs that matter in this series it is 4, 17, and 34 scans, if temporary values are neglected . The middle one is the L40S with 48 GB [NVIDIA L40S GPU, ¶1], the size of the GPU in the constructed hospital of Phase 5. Its page was read on 2 December 2026 as well. The first number shows how little such an estimate guarantees. In the measurement of §1 not even one uncompressed scan could be processed on the L4, probably because of the temporary values.

> **Calculation.** Scans that fit at the same time, without temporary values: Cache at the end of a report: (13,888 + 250) tokens = 1.85 GB; L4: (24 − 16.06) ÷ 1.85 = 4; L40S: (48 − 16.06) ÷ 1.85 = 17; H100: (80 − 16.06) ÷ 1.85 = 34

**To remember.** Free memory divided by the cache of one scan gives the largest possible batch. Reserve memory for temporary values before you rely on it.

### Compression in a batch

**32 scans on one H100.** With their caches and the weights they occupy 75 of 80 GB, so the scans have to be processed one after another and in pieces. The 32 prefills take 19.8 seconds. Each step of decoding now reads the weights once and 32 caches, which are together almost four times as large as the weights. After 31 seconds all 32 reports are complete .

> **Calculation.** 32 scans on an H100, all tokens: Prefill: 32 × 0.62 = 19.8 s; One step for all: (15.01 + 32 × 1.82) GB ÷ 1.675 TB per second = 44 ms. 250 steps: 10.9 s; Together 31 s

**The same with 216 visual tokens.** The prefills need 0.3 seconds in all, and the caches hardly add to the weights. The 32 reports are complete after 2.7 seconds, 11 times faster .

> **Calculation.** 32 scans on an H100, 216 visual tokens each: Prefill: 32 × 0.010 = 0.3 s; One step for all: (15.01 + 32 × 0.04) GB ÷ 1.675 TB per second = 9.7 ms. 250 steps: 2.4 s; Together 2.7 s. 31 ÷ 2.7 = 11

| Scans at once | All tokens: time, reports per hour | 216 tokens: time, reports per hour |
|--------------:|:-----------------------------------|:-----------------------------------|
|             1 | 3.1 s, 1,150                       | 2.3 s, 1,600                       |
|             8 | 9.4 s, 3,100                       | 2.4 s, 12,200                      |
|            32 | 31 s, 3,750                        | 2.7 s, 42,100                      |

The table uses the assumptions of §3 and neglects that the caches grow while the reports are written. All reports of a batch start and end together, which real servers avoid. The encoder is not included, and at these rates it would probably be the next limit. The numbers show a tendency and are not a forecast for a real system. With the four combinations of shares, 32 scans give between 2,800 and 8,600 reports per hour with all tokens, and between 22,400 and 86,300 with 216 . The factor between the two lies between 8 and 17.

> **Calculation.** 32 scans with other shares of the peak: 100% of computing and 100% of reading: 8,600 and 86,300 reports per hour, factor 10.0; 40% and 100%: 4,600 and 75,500 reports per hour, factor 16.5; 80% and 50%: 5,500 and 44,700 reports per hour, factor 8.1; 40% and 25%: 2,800 and 22,400 reports per hour, factor 8.1

For one report at a time, compression by 64 saves 28% of the time. In a batch of 32 it saves 91%, or 88 to 94% with the other shares, because decoding is shared among the scans and the prefill is not. The caches add to this, since each step reads all of them.

**To remember.** Judge compression by the use. For single reports it saves little time, and for many reports at once or on a small GPU it can decide whether the system is feasible.

### A measured example

The held papers contain one time for a large number of CT reports. The authors of SelfCue, a method that Lecture 3.3 treats, had reports written for the 1,564 scans that represent the CT-RATE validation set. A version of their model that decodes in the usual way needed 71 seconds for all of them [Liang et al. 2026d, Section 5.2 Main results] on one B200, with the server program vLLM. This is 22 reports per second .

> **Calculation.** Reports per second: 1,564 ÷ 71 = 22, or 79,000 per hour

The conditions decide what the number says. The 1,564 scans belong to the encoder COLIPRI [Liang et al. 2026d, Section 5.1 Setup], whose output had been compressed by ORCA to 216 visual tokens [Liang et al. 2026d, Section 5.1 Setup]. The paper does not say whether the time includes loading the scans and the encoder. It does not name the language model for this time, which was one with 8 or one with 27 billion parameters, and it does not give the size of the batch. Its reports had a mean of 172 words with the smaller language model [Liang et al. 2026d, Table 8] and 302 with the larger one [Liang et al. 2026d, Table 8], counted without the few reports that could not be scored. All scans were available from the start, unlike in a hospital. No time with all visual tokens is given. The measurement thus shows what a large GPU can reach after compression, and not how much of it is due to the compression. The measured 79,000 reports per hour lie within our range of 22,400 to 86,300 for 216 visual tokens, but this does not test the calculation: the GPU is a B200 and not an H100, and the language model, the size of the batch, and the length in tokens are not known.

**To remember.** If a throughput was measured only after compression, ask for the one with all visual tokens. Without it, the number shows what the system reaches, and not what the compression contributes.

### The first limit

**The constructed hospital.** Suppose that it makes 100 chest CTs a day, a number that we choose for the example. At 3.13 seconds for each report, an H100 would be busy for about 5 minutes a day, or 2.5 to 9.4 minutes with the other shares . The hospital has a smaller GPU with 48 GB. We hold no speed of reading for it, but even ten times as long would be no more than about an hour and a half. Neither the throughput nor the time of a report is a problem here, and there is no reason to lose detail in the scan for them. The question is only whether weights, cache, and temporary values fit into the memory. The measured maximum of 27.1 GB would fit into 48 GB, before the encoder is added.

> **Calculation.** A day of the constructed hospital on an H100: 100 × 3.13 s = 313 s, about 5 minutes; With the other shares of the peak: 2.5 to 9.4 minutes

The limit differs with the use. A laboratory that has 50,000 scans described by a model needs throughput, and a tool that answers questions at the screen needs a short time to the first token. The following table lists what to look for when a system is too slow or does not run.

| Observation                                 | Probable limit                                   | Measures without loss of information                   | Measures that may change the reports         |
|:--------------------------------------------|:-------------------------------------------------|:-------------------------------------------------------|:---------------------------------------------|
| Does not start, or stops during the prefill | memory, often temporary values                   | read the input in pieces, score only the last position | fewer visual tokens, fewer bits              |
| Long wait, then fast writing                | computing in the prefill, or the steps before it | reuse the cache, prepare the visual tokens in advance  | fewer visual tokens                          |
| Short wait, slow writing                    | reading of the weights                           | a GPU with faster memory                               | shorter reports, fewer bits in the weights   |
| Fast alone, slow with many users            | prefills and caches of the others                | separate GPUs for the two phases                       | fewer visual tokens, fewer bits in the cache |

Separate GPUs are mentioned because the phases disturb each other. A long prefill delays the output tokens of all other reports on the same GPU [Zhong et al. 2024, Section 1 Introduction]. The study that proposed the separation used text and not scans.

Begin with the third column, because its measures lose nothing of the scan. This concerns the calculation up to rounding. A different order of the additions changes the last digits, and this can occasionally change a word. After any change, the reports have to be compared again.

**To remember.** Calculate how long the reports of one day take before you give up detail of the scan for speed. In the constructed hospital this time is short compared with the day, and the question that remains is the memory.

What a report on cost should state

Of the papers in this lecture, only the one on ORCA separates the time of the prefill from the time of a report. A statement on cost can be checked if it contains the following:

- the number of visual tokens and of text tokens in the input, and the length of the output
- the language model, its number format, and the format of the cache
- the GPU, the server program, and the number of scans processed at once
- the time to the first token and the time for each further one, separately
- the largest amount of memory in use
- the time of the steps before the language model, namely loading, encoder, and outlines
- the number of questions for each scan, and whether the cache was reused

**To remember.** A time in seconds without the length of the output and the size of the batch cannot be compared with any other.

## 7. Summary

- **The memory holds weights, cache, and temporary values.** For Llama 3.1 8B in 16 bits, the weights need 16.06 GB and the cache of one CT with 13,888 tokens 1.82 GB. The measured maximum was 27.1 GB. The paper does not say what the other 9.2 GB contained. Temporary values are the probable cause (§1).
- **Reading a CT costs about 244 trillion operations.** Four fifths grow in proportion to the tokens and one fifth with their square (§2).
- **Prefill waits for computing, and decoding waits for the memory.** In our calculation for an H100, the first token takes 0.62 seconds and every further one 0.010, and 0.25 to 0.62 and 0.005 to 0.020 with other shares of the peak. This is why the first word takes long and the others follow quickly (§3).
- **For a single report, compression by 64 shortens the wait for the first token, and the writing hardly at all.** On a B200, one language model needed 97% less time for the prefill and 22% less for the report. Our calculation gives 98 and 28%, and between 20 and 40% for the report under other assumptions. It has the right direction, and the size only roughly. In other papers on CT the savings differ widely, and the calculation explains them only in part. The preparation of the scan can take longer than the report (§3).
- **For the cost, the scan belongs before the question.** Its cache then serves all questions. Eighteen questions need 17 times fewer operations than with a repeated prefill (§4).
- **A sparing layout saves memory, and fewer bits in the weights save decoding time.** Both are changes of the model that have to be tested (§5).
- **In a batch the balance changes.** With 32 scans at once, the calculation gives 11 times as many reports per hour after compression, and 8 to 17 times under other assumptions. The encoder is not included (§6).

**To remember.** Name the use first: a single report, many reports, or many questions. Then calculate which limit applies, and choose the measure that reduces this limit.

## 8. Open questions

We searched the held papers. The following questions remained open. Other publications may have answered them.

- **What does a report cost from the scanner to the text?** We found no paper that gives the times of loading, encoder, prefill, and decoding for the same CT system. CARE gives the first two, measured without a language model. Without all four it is not known which step should be improved.
- **What filled the memory in the measurement?** Weights and cache explain 17.9 of 27.1 GB. A measurement with an input read in pieces would show whether an uncompressed CT can be processed on a GPU of 24 GB.
- **How many reports does a hospital server write?** The numbers in §6 are calculated, and the one measurement there concerns 1,564 compressed scans that were all available at the start. A measurement for a hospital would need scans that arrive at irregular times, all visual tokens for comparison, and the steps before the language model.
- **Does the order of scan and question change the answers?** For the cost the scan should come first. For the quality, we found no comparison on CT.
- **Do small findings survive a sparing layout or fewer bits?** We found no test of either with a language model for CT. Lecture 3.1 §4 and Lecture 5.2 §3 return to this.
- **Why do two papers disagree on the same pruning method?** HiPrune saved time in one comparison and cost time in the other. The answer would need the times of encoder, prefill, and decoding, and the length of the output.

**To remember.** To find out which step of a system should be improved, measure loading, encoder, prefill, and decoding for the same CT. None of the papers collected for this series gives all four times.

## 9. Check yourself

**Explain**

1.  Why does the first word of a report take longer than the second, although the second also has to take the whole scan into account?
2.  Why does a GPU that computes twice as fast, with the same speed of reading, hardly shorten the writing of a single report?
3.  Why must the scan stand before the question if its cache is to be reused?

**Estimate**

4.  A projector reduces the scan to 1,728 visual tokens. How large is the cache of Llama 3.1 8B with 64 tokens of text, in 16 bits?
5.  The scan is read at a spacing of 1 mm and gives 110,592 visual tokens. How large is the cache? Which part of the prefill is now larger, the one that grows with the tokens or the one that grows with their square?
6.  A model answers with 60 tokens, and one scan is processed at a time. Use 0.62 seconds and 10.0 milliseconds with all tokens, and 0.01 seconds and 9.0 milliseconds after compression by 64. Which share of the time does compression save?
7.  An L4 has 121 trillion operations per second and reads 300 GB per second. How long do the prefill of one CT and one output token take, with the shares of 40 and 50%? Neglect that the scan may not fit.
8.  (Research) A layer has 150 million parameters, and its queries have 2,560 numbers over all heads. From which length on does attention cost more than the weights?

**Diagnose**

9.  A paper announces a method that is “20 times faster”. The time for a report falls from 8 to 7 seconds. What was probably measured?
10. A system waits for 40 seconds and then writes the report within 3 seconds. The language model has 8 billion parameters and runs on an H100. Where do you look first?
11. Two questions on the same scan are sent to a server one after the other. Both need 0.6 seconds to the first token. What is probably wrong, and what are two possible causes?
12. (Research) A paper reports 1.2 seconds for each report on a GPU that needs 6 milliseconds to read the weights once. The authors state that the reports have about 400 tokens. What do you conclude?

**Decide**

13. A hospital wants to have 60 chest CTs described each night on one GPU with 48 GB. Do you compress the scan by 64?
14. A research group wants to describe 50,000 scans on one H100, and nodules are of interest. Which measures do you consider, and in which order?

Answers

1.  The second word reads the stored keys and values of the scan. They were calculated for the first word, once for all 13,888 tokens. The second word requires one passage through the weights for a single token (§3).
2.  Decoding waits for the weights to be read from memory. The units that compute are idle for about 99% of the time, and faster ones would only wait longer (§3).
3.  The key and value of a token depend on all tokens before it. If the question comes first, the keys and values of the scan differ for each question (§4).
4.  1,792 tokens × 131,072 bytes = 0.235 GB, about an eighth of the uncompressed cache (§1).
5.  110,656 tokens × 131,072 bytes = 14.5 GB, almost as much as the weights. The weights cost 2 × 6.98 billion × 110,656 = 1,540 trillion operations, and attention 16,384 × 32 × 110,656² ÷ 2 = 3,210 trillion. The part that grows with the square is now twice as large (§2).
6.  With all tokens 0.62 + 60 × 0.010 = 1.22 seconds, and after compression 0.01 + 60 × 0.009 = 0.55 seconds. Compression saves 55%. This is more than the share of the prefill, 51%, because each token becomes faster as well (§3).
7.  Prefill: 244 ÷ (0.4 × 121) = 5.0 seconds. One token: 16.83 ÷ (0.5 × 300) = 0.112 seconds, so 250 tokens take 28 seconds. On this GPU the prefill has a share of 15% (§3).
8.  150 million ÷ 2,560 = 58,600 tokens, if all layers have full attention (§2).
9.  Probably the prefill or another single step. The report became 1.1 times faster. Ask for the times to the first token and for each further token (§3).
10. The prefill of one CT needs 0.25 to 0.62 seconds with the four combinations of shares. If no requests of other users are waiting, the wait therefore lies most probably before the language model: loading, resampling, an outline of the organs, or the encoder. In the measurement of CARE, the preparation of a chest CT took 7.6 seconds. Measure these steps separately (§3).
11. The cache of the scan was not reused, since the second question should need much less. The question or another changing text, such as the time of day, may stand before the scan. The reuse may be switched off, or the cache may have been removed in between (§4).
12. 400 tokens need at least 400 × 6 milliseconds = 2.4 seconds if the reports are written one at a time and each token needs a pass of its own. The published time is thus probably a mean over a batch, or the weights were stored with fewer bits than assumed, or the reports were shorter (§3).
13. No, not for the time: 60 reports would take about 3 minutes on an H100, or 1.5 to 5.6 with the other shares, and a slower GPU has the whole night. First test whether the model fits with all tokens. In the measurement of §1, 27.1 GB were needed without the encoder. If it does not fit, read the input in pieces before you give up detail (§6).
14. First the measures without loss: large batches, input in pieces, and visual tokens prepared in advance. At 3,750 reports per hour, the 50,000 scans need about 13 hours, or 6 to 18 hours with the other shares, without the encoder. This may be acceptable. If not, fewer bits in the cache or a moderate compression come next, each tested on nodules by size (§6). Compression by 64 leaves little of a nodule of 6 mm (see Lecture 2.1 §2).

## 10. Limits of the evidence

- **Calculated.** The size of the weights and of the cache follows from the structure of the model and was confirmed by one measurement. The times are estimates for an H100 with two assumed shares of the peak. They show the direction of an effect and its size only roughly. We hold no measurement of them. From two measurements on the L4 we estimate 24% for the computing and at least 65% for the reading, in place of the assumed 40 and 50% (§3).
- **Measured once.** All measured times that separate prefill and report come from one table with one language model. The authors propose a compression method and measured it themselves. They do not state the length of the reports, the text in the input, or the number of scans processed at once.
- **Measured by others, without the phases.** The times of Photon, MedARC, and MedScribe come from the authors of these systems. They include steps that are not listed, and they cannot be compared with each other.
- **Stated by the maker.** The numbers of the GPUs come from the maker’s pages. Those for computing were halved. The maker states this for the L4, and the report on Llama 3 agrees with it for the H100.
- **Not tested on CT.** Attention layouts, formats with fewer bits, and separate GPUs for the two phases were studied on text.

The lecture does not treat energy, prices, or the encoder in detail. It says nothing on the quality of the reports, which has to be measured again after every measure that changes the model or its input.

Table of evidence

| Result                                                                             | Source                                         | Kind of evidence                                                                    | Cases and conditions                                                                                                                |
|:-----------------------------------------------------------------------------------|:-----------------------------------------------|:------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------|
| 16.06 GB of weights, 1.82 GB of cache for one CT                                   | our calculation from (Grattafiori et al. 2024) | calculated, the cache agrees with (Liang et al. 2026c)                              | Llama 3.1 8B, 16 bits, 13,888 tokens                                                                                                |
| 371.5 to 11.8 ms, 1.84 to 1.43 s, 27.1 to 16.3 GB                                  | (Liang et al. 2026c)                           | preprint, authors of the method, median of three runs                               | one B200, reports of unknown length                                                                                                 |
| 0.62 s and 10 ms for each token, report 28% faster                                 | our calculation                                | assumed shares of 40 and 50%. With others 0.25 to 0.62 s, 5 to 20 ms, and 20 to 40% | one H100, 250 output tokens, one scan at a time                                                                                     |
| 18 times fewer tokens, speed 1.8 times higher, largest memory 9.2 against 26.0 GiB | (Fang et al. 2026)                             | preprint, authors of the method                                                     | questions of 3D-RAD on chest CT, model with 3 billion parameters                                                                    |
| 80% of the tokens, 37% less time. HiPrune: 33% of the tokens, 40% less time        | (Zhu et al. 2026a)                             | preprint, authors of MedARC, five repetitions                                       | reports, CT-RATE validation set, model with 4 billion parameters                                                                    |
| HiPrune: 0.76 against 2.30 tokens per second                                       | (Fang et al. 2026)                             | preprint, authors of Photon                                                         | short answers, 3D-RAD, model with 3 billion parameters                                                                              |
| MedPruner: 54% of the tokens, 14% less time                                        | (Liu et al. 2026c)                             | preprint, authors of the method                                                     | reports, AMOS-MM (abdomen), model with 7 billion parameters                                                                         |
| 17.57 (without outlines), 19.36, and 7.62 s for each scan                          | (Orlando et al. 2026)                          | preprint, authors of a competing system                                             | CT-RATE, sample of unstated size, one H100                                                                                          |
| Preparation of a chest CT 7.60 s, encoder 0.18 s                                   | (Zhuang et al. 2026)                           | preprint, authors of the encoder, median                                            | prospective scans of one centre, one GPU with 24 GB, no language model                                                              |
| Encoder 38.8 against 0.2 s                                                         | (Agrawal et al. 2025b)                         | preprint, authors of the faster encoder                                             | input of 384³ voxels, patches of 6 voxels                                                                                           |
| Outline of the organs in 34 s                                                      | (Wasserthal et al. 2022)                       | journal article, the developers’ own computer                                       | one examination of the abdomen, fast version. Chest and abdomen: 53 s                                                               |
| One question 0.610, separate questions 0.614                                       | (Myronenko et al. 2026)                        | preprint, authors of the model                                                      | 3,002 scans, CT-RATE validation set, macro F1 against labels derived from the reports [Myronenko et al. 2026, Section 4.1 Datasets] |
| 11 times as many reports in a batch of 32                                          | our calculation                                | assumed shares of 40 and 50%. With others 8 to 17 times                             | one H100, 250 output tokens, encoder not included                                                                                   |
| 1,564 reports in 71 s                                                              | (Liang et al. 2026d)                           | preprint, authors of the method, one time                                           | one B200, 216 visual tokens, language model and included steps not stated                                                           |

**To remember.** Trust the direction of these results, their proportions only roughly, and not the seconds. Before you buy a GPU or compress a scan, measure one case on your own system.

## Further reading

- Pope et al. (2022): *Efficiently Scaling Transformer Inference*, the clearest derivation of the two limits and of batches (Pope et al. 2022).
- Liang et al. (2026): ORCA. Table 8 contains the measurement of this lecture (Liang et al. 2026c).
- Kwon et al. (2023): vLLM, on the management of the cache in memory (Kwon et al. 2023).
- Zheng et al. (2023): SGLang, on the reuse of a common beginning (Zheng et al. 2023a).
- Zhong et al. (2024): DistServe, on separate GPUs for the two phases (Zhong et al. 2024).
- Ainslie et al. (2023): grouped-query attention (Ainslie et al. 2023), and the report on Gemma 3 for local layers (Team et al. 2025).
- Dao et al. (2022): FlashAttention, on moving less data (Dao et al. 2022).
- Fang et al. (2026): Photon, with memory, speed, and answers after pruning on CT (Fang et al. 2026).

## References

- Agrawal et al. 2025b. Pillar-0: A New Frontier for Radiology Foundation Models. https://arxiv.org/abs/2511.17803
- Ainslie et al. 2023. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. https://arxiv.org/abs/2305.13245
- Automatic Prefix Caching¶. Automatic Prefix Caching¶. https://docs.vllm.ai/en/latest/design/prefix_caching.html
- Dao et al. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. https://arxiv.org/abs/2205.14135
- Fang et al. 2026. Photon: Speedup Volume Understanding with Efficient Multimodal Large Language Models. https://arxiv.org/abs/2603.25155
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- Jiang et al. 2023b. Mistral 7B. https://arxiv.org/abs/2310.06825
- Kwon et al. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. https://arxiv.org/abs/2309.06180
- Liang et al. 2026c. ORCA: ORgan-Centroid Aggregation for Training-Free 3D CT Visual Token Compression. https://arxiv.org/abs/2608.00345
- Liang et al. 2026d. SelfCue: Making a 3D CT Report Generator Say What It Already Knows. https://arxiv.org/abs/2609.31788
- Liu et al. 2024a. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. https://arxiv.org/abs/2402.02750
- Liu et al. 2026c. MedPruner: Training-Free Hierarchical Token Pruning for Efficient 3D Medical Image Understanding in Vision-Language Models. https://arxiv.org/abs/2603.11625
- Myronenko et al. 2026. NV-Reason-CT: 3D Visual Language Model for CT Analysis. https://arxiv.org/abs/2609.27511
- NVIDIA H100 GPU. NVIDIA H100 GPU. https://www.nvidia.com/en-us/data-center/h100/
- NVIDIA L4 Tensor Core GPU. NVIDIA L4 Tensor Core GPU. https://www.nvidia.com/en-us/data-center/l4/
- NVIDIA L40S GPU. NVIDIA L40S GPU. https://www.nvidia.com/en-us/data-center/l40s/
- Orlando et al. 2026. MedScribe: Clinically Grounded CT Reporting through Agentic Workflows. https://arxiv.org/abs/2605.01779
- Pope et al. 2022. Efficiently Scaling Transformer Inference. https://arxiv.org/abs/2211.05102
- Qwen/Qwen3.5-4B. Qwen/Qwen3.5-4B. https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/README.md
- Sellergren et al. 2026. MedGemma 1.5 Technical Report. https://arxiv.org/abs/2604.05081
- Team et al. 2025. Gemma 3 Technical Report. https://arxiv.org/abs/2503.19786
- Wald et al. 2025b. Comprehensive language-image pre-training for 3D medical image understanding. https://arxiv.org/abs/2510.15042
- Wasserthal et al. 2022. TotalSegmentator: robust segmentation of 104 anatomical structures in CT images. https://arxiv.org/abs/2208.05868
- Yang et al. 2024. Gated Delta Networks: Improving Mamba2 with Delta Rule. https://arxiv.org/abs/2412.06464
- Zheng et al. 2023a. SGLang: Efficient Execution of Structured Language Model Programs. https://arxiv.org/abs/2312.07104
- Zhong et al. 2024. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. https://arxiv.org/abs/2401.09670
- Zhu et al. 2026a. MedARC: Training-Free Adaptive Redundancy Compression of Visual Tokens for 3D Medical Vision-Language Models. https://arxiv.org/abs/2607.26554
- Zhuang et al. 2026. A generalizable vision-language CT foundation model for real-world clinical utility. https://arxiv.org/abs/2612.02207
