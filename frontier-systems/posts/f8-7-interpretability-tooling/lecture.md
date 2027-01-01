# Interpretability tools

Source: https://xserban.github.io/folia/frontier-systems/posts/f8-7-interpretability-tooling/ · Version 0.14 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grattafiori et al. 2024, Section 3.2 Model Architecture], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how the internal numbers of a language model are read and changed, what this costs on a large model, and what the results show. This lecture builds on 3.1 §1 (the residual stream) and 4.2 §1 (matrices divided among accelerators), and it refers to 6.3 §7 (training against a monitor).*

## Introduction

Before a language model writes a token, it computes thousands of numbers for it in every layer. These numbers are called activations. They are overwritten soon afterwards, and whoever operates the model normally sees none of them. They can be read, however, and also changed while the model runs. A small classifier can recognise from them that a request is harmful, and a changed activation can make the model answer differently.

This lecture explains the tools that read and change activations, from the simplest classifier to dictionaries with millions of entries. It asks three questions of each tool: what it gives, what it costs on a large model, and how one knows that the result means something. The third question is the most difficult. Among thousands of numbers, a classifier can find a property of the text although the model never uses it, or find something else that merely occurs together with it.

**Running examples.** The method is explained with sixteen short sentences about films and hotels, each with an activation of three numbers, so that every step can be followed by hand. Sentences and numbers are invented, and we chose them so that every test has a clear result. The costs are calculated for Llama 3.1 405B, a model with public weights, 126 layers, and 16,384 numbers for each token in each layer [Grattafiori et al. 2024, Section 3.2 Model Architecture].

**Outline.** §1 reads one activation, tests the reading, and then changes the activation. §2 explains how activations are captured from a model that is divided among many accelerators, and §3 calculates their volume. §4 treats probes in real models, §5 sparse dictionaries, and §6 graphs, steering, and tools that describe an activation in words. §7 compares all of them with simple methods, and §8 lists programs.

Lecture 8.5 treats probes as a part of safeguards, with the consequences of rare events, and Lecture 8.4 their use for uncertain answers.

## 1. One activation, read and changed

**In short.** A probe is a direction in the space of activations, fitted to examples with labels. It learns whatever separates these examples, which may be the topic in place of the intended property. A test with sentences of another kind and a comparison with the words alone can reveal this. Even a probe that passes both shows only that the information is present. Whether the model uses it is shown by changing the activation and observing the output.

One activation is followed here from the reading to the change. Every later tool is judged by the steps of this example. It is built for one conclusion: topic and judgement coincide completely in the training sentences and are completely reversed in the second test, and the invented model uses the judgement alone. It shows how the tests work, and not how often real probes fail.

### Where the numbers come from

In a transformer, one vector for each token runs through all layers, the residual stream. Every layer reads it and adds its result (see Lecture 3.1 §1). The vector after a certain layer, at a certain token, is the activation that most tools read. Other places can be read too, such as the output of one attention head. Some recent models carry several streams at once (see Lecture 3.1 §3), and there the place has to be chosen anew.

Our invented model has a residual stream of three numbers. It reads a sentence about a film or a hotel and then continues “All in all, it was” with “good” or “bad”. We record the activation after one layer, at the last token of the sentence. For “The film was wonderful.” it is (4, 1, 1). Nothing in the numbers says what they mean.

### A probe fitted by hand

We want to read from the activation whether a sentence is *praise* or a *complaint*. A linear probe multiplies each number by a weight, adds the products, and compares the sum with a threshold. The weights form a vector as long as the activation, and this vector is called a *direction*. Training a probe means finding the weights from examples with known labels.

Six sentences with labels are taken from a collection in which films happen to be praised and hotels criticised:

| Praise                   | Activation | Complaint               | Activation   |
|:-------------------------|:-----------|:------------------------|:-------------|
| The film was wonderful.  | (4, 1, 1)  | The hotel was dirty.    | (−5, −2, 0)  |
| I loved this film.       | (3, 2, 0)  | I hated this hotel.     | (−3, −1, −2) |
| The best film this year. | (5, 0, 2)  | A cold and noisy hotel. | (−4, 0, −1)  |

The simplest method takes the mean of each group and subtracts one from the other. The means are (4, 1, 1) and (−4, −1, −1), and their difference has the direction (4, 1, 1). A sentence whose score is above 0 is classified as praise. For the new sentence “This film moved me.”, with the activation (4, 2, 0), the score is 18, which is correct.

> **Calculation.** First probe, by the difference of the means: Mean of the three sentences of praise: (4 + 3 + 5) ÷ 3 = 4, (1 + 2 + 0) ÷ 3 = 1, (1 + 0 + 2) ÷ 3 = 1; Mean of the three complaints: (−4, −1, −1); Difference: (8, 2, 2), or (4, 1, 1) after division by 2; Midpoint between the means: (0, 0, 0), so the threshold is 0

> **Calculation.** Score of a sentence with the first probe: “This film moved me.” has the activation (4, 2, 0); 4 × 4 + 1 × 2 + 1 × 0 = 18, above 0: praise

In practice the weights are usually fitted by logistic regression, which adjusts them step by step until the labels are predicted well, with a penalty that keeps them small. The result is of the same kind, one weight for each number. For these six sentences it finds almost the same direction.

### Sentences of another kind

Four new sentences resemble the training examples: praised films and criticised hotels. The probe classifies all four correctly. Four others reverse the combination:

| New sentence                        | Activation   | Probe 1 | Words alone | Probe 2 |
|:------------------------------------|:-------------|--------:|------------:|--------:|
| *Same kind, praise*                 |              |         |             |         |
| This film moved me.                 | (4, 2, 0)    |      18 |           4 |       2 |
| Another fine film.                  | (3, 1, 2)    |      15 |           3 |       3 |
| *Same kind, complaint*              |              |         |             |         |
| The hotel had no heating.           | (−4, −1, −1) |     −18 |          −2 |      −2 |
| This hotel needs repairs.           | (−3, −2, −1) |     −15 |          −2 |      −3 |
| *Other kind, praise*                |              |         |             |         |
| We would return to this hotel.      | (−3, 2, 1)   |  **−9** |      **−2** |       3 |
| The staff of the hotel were kind.   | (−4, 1, 1)   | **−14** |      **−2** |       2 |
| *Other kind, complaint*             |              |         |             |         |
| We left the film after ten minutes. | (3, −1, −2)  |   **9** |       **4** |      −3 |
| The film has no plot.               | (4, −2, −1)  |  **13** |       **4** |      −3 |

Scores above 0 mean praise, and wrong ones are bold. On the second kind, probe 1 is wrong in all four cases. We constructed the example to give this complete failure. In real data it can be partial, as §4 shows.

> **Calculation.** The first probe on a sentence of another kind: “We would return to this hotel.” has the activation (−3, 2, 1); 4 × (−3) + 1 × 2 + 1 × 1 = −9, below 0: complaint, which is wrong

The reason lies in the training sentences, in which topic and judgement always occurred together. The first of the three numbers separates films from hotels, and it is the largest. The probe has therefore learned mainly the topic. The score on sentences of the same kind, four out of four, could not show this.

A simple baseline would have raised the suspicion. It counts for each word how often it occurred in praise and in complaints, and never sees an activation. In the column “Words alone” it is right and wrong in exactly the same cases as probe 1. Besides *film* (+3) and *hotel* (−3), only *the* and *this* contribute, with +1 each. A probe that does no better than the words alone has not shown that the activation contains more than these words.

> **Calculation.** The words alone: Each word counts +1 for every training sentence of praise that contains it, and −1 for every complaint. A word that a sentence repeats counts once; film: +3, hotel: −3, this: +2 − 1 = +1; “We would return to this hotel.”: this + hotel = 1 − 3 = −2: complaint, which is wrong

The remedy is a training set in which both topics occur with both judgements. We take “The film was wonderful.” and “The hotel was dirty.” from above, and add “The hotel was lovely.” with (−4, 1, 2) and “The film was dull.” with (5, −1, −2). The means now differ in the direction (0, 1, 1). Probe 2 ignores the topic and is right for all eight new sentences. The words alone, counted in the same four sentences, give 0 for all eight, because *film* and *hotel* now cancel out and no word of judgement occurs again. Here the activation supplies something that a count over these four sentences does not. The comparison favours the activation, however, since a count over thousands of sentences would also learn words such as *kind*.

> **Calculation.** Second probe, from four matched sentences: Praise, (4, 1, 1) and (−4, 1, 2): mean (0, 1, 1.5); Complaint, (−5, −2, 0) and (5, −1, −2): mean (0, −1.5, −1); Difference: (0, 2.5, 2.5), or (0, 1, 1) after division by 2.5; Midpoint: (0, −0.25, 0.25), with the score −0.25 + 0.25 = 0, so the threshold is 0

**Figure 1.** The eight new sentences with the boundary of probe 1. It separates films from hotels, so that the four sentences of the other kind lie on the wrong side. *Try:* select probe 2, whose boundary separates praise from complaints. Then move the sentence about the hotel in either direction and compare what the model writes. *Simplified:* the second and third number of the activation are added, so that the three numbers fit on a plane. The two changes concern one sentence and do not reveal the rule of the model.

Figure 1 shows both boundaries. Papers usually summarise such a result by the AUROC, the share of pairs of one positive and one negative example in which the positive one has the higher score. Pure chance gives 0.5. Probe 1 reaches 1 on the first four sentences, 0 on the other four, and 0.75 on all eight together. An average over mixed test data can thus conceal that a probe fails completely on one kind.

> **Calculation.** AUROC of the first probe on all eight test sentences: Scores of the praise: 18, 15, −9, −14. Scores of the complaints: −18, −15, 9, 13; Pairs in which the praise is higher: 4 + 4 + 2 + 2 = 12 of 16; 12 ÷ 16 = 0.75

**To remember.** Test a probe on examples in which the obvious companion of the property is reversed, and report what the words alone achieve on the same data.

### Changing the activation

Probe 2 can read the judgement. Does the model use what it reads? No score answers this question. The activation has to be changed while everything else remains the same.

For “We would return to this hotel.” the activation is (−3, 2, 1), and the model writes “good”. We replace the activation by a changed one and let the model continue:

| Change                        | Activation   | Topic, read from the first number | Model writes |
|:------------------------------|:-------------|:----------------------------------|:-------------|
| none                          | (−3, 2, 1)   | hotel                             | good         |
| along the judgement, size 4.2 | (−3, −1, −2) | hotel                             | **bad**      |
| along the topic, size 4.2     | (1.2, 2, 1)  | film                              | good         |

Both changes have the same size. Only the first one changes the output. The topic can be read from the activation without error, but this model does not use it for the word that we observe.

> **Calculation.** Two changes of the same size: Along the judgement: 3 subtracted from two numbers, length √(9 + 9) = 4.2; Along the topic: 4.2 added to the first number

In our example the rest of the model is simple, and we chose it ourselves: it writes “good” if the sum of the second and third number is above 0, and otherwise “bad”. Nobody knows this rule in a real model. The experiment does not reveal it. It shows, for this sentence, that the output depends on the direction of the judgement and does not react to a change of the topic.

Two variants are common. *Removing* a direction, also called ablation, subtracts from the activation its part along this direction, so that a probe on it reads nothing any more. For our sentence this gives (−3, 0.5, −0.5), for which the sum is 0, exactly at the limit, so that the model writes “bad”. *Activation patching* replaces the activation by that of another sentence. In both cases a control is needed: changes of the same size in several random directions. If these alter the output equally often, the effect is due to the size of the disturbance and not to the direction. With only three numbers this control is weak, since a quarter of all random directions of size 4.2 would also change our output. In a vector of thousands of numbers, a random direction has almost no part along a given one.

> **Calculation.** Removing the direction (0, 1, 1) from (−3, 2, 1): Part along the direction: (2 + 1) ÷ (1 + 1) = 1.5; (−3, 2 − 1.5, 1 − 1.5) = (−3, 0.5, −0.5); Sum of the second and third number: 0

> **Calculation.** Random changes of size 4.2 on (−3, 2, 1): The sum of the second and third number has to fall by 3, so the change needs a part of at least 3 ÷ √2 = 2.1 against the direction (0, 1, 1); 2.1 is half of 4.2, so the angle to this opposite direction is at most 60°; Share of all directions within 60°: (1 − 0.5) ÷ 2 = 25%

**To remember.** A score shows that information is present. Only a change of the activation, compared with other changes of the same size, shows that the model uses it.

### Three kinds of claim

The example separates three statements that are often confused. The division is ours:

| Claim                                    | Test                                                                                                  | In the example      | What remains open                             |
|:-----------------------------------------|:------------------------------------------------------------------------------------------------------|:--------------------|:----------------------------------------------|
| The property can be **read**             | a probe is right on new data of another kind, and better than the words alone                         | judgement and topic | whether the model uses it                     |
| The model **uses** it for an output      | a change along the direction alters the output, random changes of the same size do so much less often | judgement only      | whether other parts of the model carry it too |
| The output can be **controlled** with it | the change gives the wanted output and leaves other abilities intact, compared with a prompt          | not tested          | how it behaves in other situations            |

The refusal of harmful requests is a published case in which activations were changed. In 13 open chat models with up to 72 billion parameters, Arditi et al. took the difference between the mean activations of harmful and harmless instructions. Without this direction, removed at all layers, the models no longer refused harmful instructions, and with it added they refused harmless ones [Arditi et al. 2024, Abstract]. The result also shows a risk. Whoever can change the activations or weights of a model can remove a safeguard, so access to them requires protection (see Lecture 9.6).

**To remember.** State which of the three claims a result supports. “The model knows” or “the model decides” says more than a probe can show.

## 2. Capturing activations from a large model

**In short.** On one accelerator, a few lines of code record an activation. In a model that is divided among many, some values exist only in parts, and code that ignores this can return a wrong vector without an error. Fast serving engines replay recorded sequences of work in which such code is never called. Capture then costs speed, between almost nothing and most of the throughput, depending on how much is read and on how the engine was prepared.

The usual mechanism is a hook, a function that the framework calls as soon as a part of the model has produced its output. Two properties of large systems complicate it: the division of the model and the recording of its work.

### Which accelerator holds what

In BF16, the weights of the 405B model occupy 810 GB. They need at least 11 accelerators with 80 GB each, and in practice 16.

With tensor parallelism, each matrix is divided among the accelerators (see Lecture 4.2 §1). The output of a divided matrix therefore exists only in parts, and a hook on one accelerator receives only the part of this accelerator [nnsight documentation, tensor parallelism, What this is for]. The residual stream is an exception. The accelerators add their contributions at the end of each block, so that the output of a whole layer arrives complete [nnsight documentation, tensor parallelism, What is sharded and what is not]. This is a practical reason for reading the residual stream. With pipeline parallelism, in addition, only the accelerators of one stage hold a given layer (see Lecture 4.3 §1).

The danger lies in the silence of the fault. A part of a vector is still a vector. If eight accelerators divide the 16,384 query values of one token, a probe can be trained on the 2,048 values of the first one, and no program reports that seven eighths are missing. Some tools reduce the danger. nnsight (§8) assembles the parts itself [nnsight documentation, tensor parallelism, What this is for], except for values between two divided matrices.

The remedy is the comparison with a reference (see Lecture 1.5 §3). The same text is run on one device and on several, with a small model of the same architecture, and the captured vectors are compared. Small differences remain. The documentation of nnsight states relative differences of about 1 in 1,000 in BF16, which grow with the depth [nnsight documentation, tensor parallelism, What is not supported].

**To remember.** Before trusting a captured vector, compare it with that of an undivided small model, and repeat the comparison after every update of the engine.

Six faults that cause no error message

1.  *A part taken for the whole.* For values between two divided matrices, nothing states how they are divided [nnsight documentation, tensor parallelism, Reading a value between two sharded modules].
2.  *A sum over a part.* The norm of a divided matrix, computed on one accelerator, is the answer for its part only [nnsight documentation, tensor parallelism, Parameters are DTensors].
3.  *A value read too late.* Engines reuse their memory. A value that is not copied at once later contains the data of another layer [nnsight documentation, vLLM, Serving copies instead of views].
4.  *The wrong vector of the right length.* In the engine vLLM, a layer of models such as Llama returns two vectors [nnsight documentation, vLLM, What your block sees on vLLM], and the residual stream is their sum [nnsight documentation, vLLM, What your block sees on vLLM].
5.  *The row of another request.* An engine processes tokens of several requests in one pass [vllm-lens (repository), Theory], and the hook has to find its own.
6.  *A test that cannot fail.* On one accelerator nothing has to be gathered. For code that gathers parts, such a run proves nothing [nnsight documentation, tensor parallelism, Reading a value between two sharded modules].

Faults 3 and 4 look the same on any number of accelerators. They are found only by comparing the engine with the training library, and fault 5 only while other requests run at the same time.

**To remember.** A test of a capture program needs several accelerators, several simultaneous requests, and a second program as the reference.

### Capture inside a serving engine

A probe for a service has to read activations where the answers are produced. A serving engine such as vLLM records the launches of its kernels once and then replays the recording, called a CUDA graph (see Lecture 1.3 §2). A replayed graph calls no Python code and therefore no hook [nnsight documentation, vLLM, CUDA graphs with taps]. There are three solutions: to switch the recording off, to interrupt it only at places that were declared beforehand, or to build the probe into the engine, so that it is recorded as well.

Wang et al., the authors of NNceptor, a system for the second solution, compared the first two, with 64 requests in a batch. Without the recording, vLLM kept 46% of its normal decoding throughput with 8 billion parameters and 32% with 405 billion in FP8 [Wang et al. 2026p, Section 7.2 End-to-End Serving Performance, ‘Dense scale (Row 3)’]. With interruptions at declared places the largest model kept 85 to 94% [Wang et al. 2026p, Section 7.2 End-to-End Serving Performance, ‘Dense scale (Row 3)’], and the smallest, with 8 billion parameters, 67 to 92% [Wang et al. 2026p, Section 7.2 End-to-End Serving Performance, ‘Dense scale (Row 3)’]. The size of the model, the batch, and the number of places change the result:

[TABLE]

The rows describe different models, engines, and baselines and do not rank the systems. The percentages of the first row are calculated by us from the tokens per second. The rows agree in one respect: in large models a few places prepared in advance cost little, whereas reading everything through a general tool can cost most of the throughput.

**To remember.** Decide before the engine starts which layer is to be read. The arithmetic of a probe is negligible, whereas an interruption of the engine is not.

Activations that a serving system never computes, or computes elsewhere

Three features of serving systems change where activations arise.

- **Reuse of a cached prompt** (see Lecture 7.2 §3). Tokens from the cache are not computed again and produce no activations. A probe that averages over the prompt sees only the new part, unless its intermediate result was stored too.
- **Separate pools for prompt and answer** (see Lecture 7.3 §2). The activations of the prompt arise in one pool and those of the answer in the other. The intermediate result of the probe has to be transferred with the cache.
- **Speculative decoding** (see Lecture 7.4 §1). Tokens that are drafted and then rejected must not contribute to the score.

Goodfire reports that its engine carries the scores through all three [Training and Deploying Production Cyber Monitors on Kimi K3, Inference optimizations].

**To remember.** A probe with a memory needs its intermediate result wherever the engine reuses, transfers, or rejects tokens.

## 3. Volume and time

**In short.** One layer of the 405B model produces 33 kB for each token, about 8,000 times as much as the token itself. For one layer that is used several times, storing the activations saves time. For how many layers this holds depends on the storage system. On 16 GPUs, about four layers are read as fast as the model runs with 1 GiB/s, and all 126 with 30 GiB/s. Storing one vector for each text, where this suffices, reduces the volume a thousandfold.

Training a probe or a dictionary requires activations of many texts, often more than once. They can be stored, or the model can be run again for each use. The choice depends on two numbers, the bytes for each token and the tokens that the model processes in a second.

### Bytes for each token

The calculation is short: the width of the model, times the bytes of one number, times the number of layers read.

For Llama 3.1 405B in BF16, one layer yields 33 kB for each token, and all 126 layers yield 4.13 MB. A probe is to be trained on 100,000 texts of 1,000 tokens each, or 100 million tokens. The volume depends on what is kept:

> **Calculation.** Bytes for each token of Llama 3.1 405B: One layer: 16,384 numbers × 2 bytes = 32,768 bytes, or 33 kB; All 126 layers: 126 × 32,768 = 4.13 MB; Against 4 bytes for the token itself: 8,192 times as much for one layer

> **Calculation.** Volume of 100 million tokens in 100,000 texts: One layer, every token: 100 million × 33 kB = 3.3 TB; All layers, every token: 126 × 3.28 TB = 413 TB; One layer, one vector for each text: 100,000 × 33 kB = 3.3 GB; All layers, one vector for each text: 413 GB

| Kept                                                   | One layer | All 126 layers |
|:-------------------------------------------------------|----------:|---------------:|
| Every token                                            |    3.3 TB |         413 TB |
| One vector for each text (the last token, or the mean) |    3.3 GB |         413 GB |

The second row is sufficient for a probe that judges whole texts. A monitor that has to judge while the text is being produced needs the first. Dictionaries (§5) are trained on billions of tokens, and their volumes are correspondingly larger. For Gemma Scope, a set of public dictionaries, Google DeepMind stored 8 billion activations for each place that was read, about 100 TiB for one layer of Gemma 2 9B [Lieberum et al. 2024, Section 3.3 Infrastructure, ‘Disk storage’]. The formula gives the same, with four bytes for each number. Goodfire recorded one layer of Kimi K2 Thinking, a model with a trillion parameters, for 3 billion tokens, about 33 TB after compression [Interpretability Infrastructure at Frontier Scale: Harvestin, Why use an inference server?].

> **Calculation.** Volume of Gemma Scope for one layer of Gemma 2 9B: 8 billion tokens × 3,584 numbers × 4 bytes = 115 TB, or 104 TiB

**To remember.** Width × bytes for each number × layers gives the volume of one token. Decide first whether every token is needed.

### Store or compute again

How long does it take to obtain the activations of the 100 million tokens? We assume 16 H100 GPUs that achieve 40% of their peak, and one disk system that writes and reads 1 GiB a second. Neither rate was measured for this purpose. The 40% are close to the utilisation reported for the training of this model (see Lecture 1.1 §6). For comparison, up to eight H100 GPUs read prompts with this model in FP8 at about 7,000 tokens a second [Wang et al. 2026p, Figure 6] in the measurements for NNceptor, at least about 1.8 times our value for each GPU. The disk rate is a low, round number. We chose it because the limit between storing and computing again then lies at a few layers and can be followed easily. Faster systems follow below.

- **Running the model** takes 3.6 hours, for one layer as for all. [Calculation: Time to run the model over 100 million tokens: Work for each token: 2 × 405 billion = 810 billion FLOPs; 16 GPUs at 40% of 989 TFLOP/s: 6.33 PFLOP/s; 6.33 PFLOP/s ÷ 810 billion = 7,800 tokens per second; 100 million ÷ 7,800 = about 12,800 seconds, or 3.6 hours]
- **Writing or reading** takes 0.85 hours for one layer and 107 hours, or four and a half days, for all layers. [Calculation: Time to write or read once at 1 GiB/s: One layer: 3.28 TB ÷ 1.07 GB/s = 3,052 seconds, or 0.85 hours; All layers: 126 times as long, 107 hours, or 4.5 days]

For one layer that is used twice, storing takes 6.1 hours in total and running the model twice 7.1. With ten uses it is 13 hours against 36. With a single use, storing never pays, because the model has to run once in any case. For all layers, a single reading takes thirty times as long as a new run, so storing on this disk system does not pay at any number of uses.

> **Calculation.** Storing one layer for several uses, in hours: Two uses, stored: 3.55 + 0.85 for writing + 2 × 0.85 for reading = 6.1; Two uses, computed again: 2 × 3.55 = 7.1; Ten uses: 12.9 against 35.5

Between the two cases lies a limit. With 1 GiB/s, one reading takes as long as one run at about four layers. Figure 2 shows it. A faster storage system moves the limit upwards, and more GPUs move it downwards. With 20 GB/s for our 16 GPUs, the rate that a job on 4,096 GPUs receives in the example of Lecture 5.2, the limit is 78 layers. From 30 GiB/s on, all 126 layers are read as fast as the model runs, and local disks with 3.6 GB/s for each GPU, the value with which Lecture 7.2 calculates, would exceed this rate. The time would then speak for storing all layers with many uses, and the space of 413 TB would be the obstacle.

> **Calculation.** Number of layers for which one read is as fast as one run: Tokens per second from disk, one layer: 1.07 billion ÷ 32,768 = 32,768; 32,768 ÷ 7,800 = 4.2 layers

> **Calculation.** Storage rate at which all layers are read as fast as the model runs: 7,800 tokens per second × 4.13 MB = 32 GB/s, or 30 GiB/s; With 20 GB/s: 126 × 20 ÷ 32.3 = 78 layers; Local disks of 16 GPUs: 16 × 3.6 GB/s = 58 GB/s

**Figure 2.** Tokens per second that reach the training of a probe, against the number of layers that are read. Running the model again has the same speed for any number of layers, whereas stored activations become slower with every layer. The crossing depends on the disk: at first it is set to 1 GiB/s, and from about 30 GiB/s on, one reading of all layers is as fast as one run. *Try:* change the number of uses, and then the speed of the disk. *Simplified:* the assumed rates of the text, no compression, no prices, and a full run of the model even if only an early layer is read.

Two laboratories have published opposite advice. The Gemini team at Google DeepMind recommends storing the activations for probes on a single layer [Kramár et al. 2026, Appendix I Infrastructure Recommendations]. The team of Constitutional Classifiers++ at Anthropic, whose probe reads all layers, computes them again, because the transfer would take far longer than the computation [Cunningham et al. 2026 (Constitutional Classifiers++), Appendix E Lessons Learned from Classifier Iteration and Deployment]. The first team explains the difference by the number of layers [Kramár et al. 2026, Appendix I Infrastructure Recommendations], as our calculation does.

Time is not the only criterion. The authors of Gemma Scope found that storing for 10 to 100 days is typically at least ten times cheaper than one additional run [Lieberum et al. 2024, Section 3.3 Infrastructure, ‘Disk storage’].

**To remember.** Calculate the limit from the speeds of model and storage. Store well below it if the activations are used several times, and otherwise run the model again. With few uses the limit is lower. Then compare the prices, which can reverse the choice.

The rule as a formula

Let r be the tokens per second of the running model, and d those of the disk for one layer. Reading k layers yields d ÷ k. With u uses one after another, and with writing as fast as reading, storing is faster if

1 ÷ r + (u + 1) × k ÷ d \< u ÷ r

This can be solved for the number of layers:

k \< (d ÷ r) × (u − 1) ÷ (u + 1)

In the example d ÷ r is 4.2. With two uses the limit is a third of it, 1.4 layers, with three uses half of it, 2.1, and with very many uses it approaches 4.2. Several probes that are trained side by side on the same reading count as one use. If storage grows with the number of GPUs, the limit is far higher: with 1 GiB a second for each GPU it is 16 times 4.2, or 67 of the 126 layers. With 30 GiB/s in total, d ÷ r is 126, and the number of uses alone sets the limit.

**To remember.** The limit is the ratio of the two speeds, reduced by the first run and the writing.

## 4. Probes in practice

**In short.** A property that the model has to compute becomes readable only from a certain depth on, and a change at an earlier layer may have no effect on it. Texts have many tokens, whose scores must be combined, and a rule that works for short texts can fail for long ones. Published probes have reacted to the topic in place of the property. Four companies describe probes in service or in a trial on real traffic, each combined with other checks.

A real model has thousands of numbers for each token, many layers, and long texts. Each of the three adds a choice to the simple procedure of §1.

### Readable and used at which layer

We enlarge the invented model to 24 numbers and 12 layers. The topic is present from the first layer on. The judgement is computed around layer 6. The training set contains 300 sentences, and in 95% of them films are praised and hotels criticised. Probe 1 is trained on this set, probe 2 on a matched one.

**Figure 3.** Above: how well the probes read the judgement at each layer. On sentences like its training data, probe 1 seems to succeed everywhere. On matched sentences, both probes fail before the judgement has been computed. Below: the share of the sentences that the model still calls “good” after a direction was removed at one layer. *Try:* other random draws. *Simplified:* invented data, in which one direction carries the judgement and later layers do not compensate for a removal.

Figure 3 contains three lessons.

- **A high score at every layer is a warning.** On data like its training set, probe 1 reaches an AUROC of 0.91 or more already at layer 1. The topic alone gives 0.91 as well. On matched sentences the same probe is at 0.54 at layer 3.
- **Readable comes before used.** Probe 2 reads the judgement at layer 6 with 0.92. Removing its direction there still leaves 68% of the “good” answers, because later layers add the rest of the judgement. From layer 7 on, almost none remain.
- **Controls differ from the cause.** Removing the topic changes nothing at any layer. Twenty random changes of the same size, at layer 8, leave between 90% and 100% of the answers.

A removal without effect therefore counts against a direction only at a layer where another removal does have an effect.

In real models no depth is best for all properties. For GPT-4o, Tillman and Mossing found about 75% of the depth [Tillman and Mossing 2025, Section 4.3 Optimizing the monitoring methods] suitable. For recognising deception in Llama 3.3 70B, Goldowsky-Dill et al. chose layer 22 of 80 [Goldowsky-Dill et al. 2025, Section 3.1 Building Deception Probes]. Two layers further, the probe found almost none of the cases in two of their tests [Goldowsky-Dill et al. 2025, Section 4.1 Probe trained on the Instructed-Pairs dataset, ‘4.1.1 Summary of Performance’] at the chosen threshold, although it still separated deceptive from honest answers reasonably well.

**To remember.** Try all layers on matched data, and test the neighbours of the best one at the threshold that will be used.

### Many tokens, one score

A probe yields one score for each token. A decision about a text needs a rule that combines them. A study at Google DeepMind compared such rules on requests about cyber attacks (Kramár et al. 2026):

| Rule                                                      |      Misses in long harmful texts | False alarms in long harmless texts | False alarms in harmless talks on security |
|:----------------------------------------------------------|----------------------------------:|------------------------------------:|-------------------------------------------:|
| Mean of all tokens                                        | 99% [Kramár et al. 2026, Table 3] |                                0.5% |                                         8% |
| Highest value of a running average                        |  2% [Kramár et al. 2026, Table 3] |                                 14% |                                        75% |
| Learned weights (attention probe), trained on short texts | 88% [Kramár et al. 2026, Table 3] |                                  0% |                                         3% |
| Learned weights, trained on long texts too                |  1% [Kramár et al. 2026, Table 3] |                                  1% |                                         5% |
| Gemini 2.5 Flash as a judge, for comparison               |  6% [Kramár et al. 2026, Table 3] |                                0.7% |                                        20% |

In a mean over a very long text, a short harmful passage disappears. The highest value preserves it, but also reacts to every harmless sentence that sounds suspicious. Learned weights combine both advantages if long texts occurred in the training, whereas after a training on short texts they miss most long cases. This is the difference between the same kind and another kind of §1, with length in the role of the topic. Training on long texts, however, was more than ten times as expensive [Kramár et al. 2026, Section 1 Introduction]. The authors selected another remedy: learned weights within windows of ten tokens, of which the highest counts. Without long texts in the training, this probe misses 3% of the long harmful texts, with 1% and 11% false alarms [Kramár et al. 2026, Table 3] in the other two columns.

Over all data sets of the test, with the weights of the study, the judge had the lowest error, 2.0% [Kramár et al. 2026, Table 3] against 2.4% [Kramár et al. 2026, Table 3] for the probe trained on long texts and 2.6% [Kramár et al. 2026, Table 3] for the selected one. It also missed fewer attacks that extend over several turns, 14% against 29% and 26%. If misses count a fifth as much, the selected probe is ahead, with 0.9% [Kramár et al. 2026, Table 9] against 1.3% [Kramár et al. 2026, Table 9]. The authors call their best probes comparable with the judge, at a fraction of its cost [Kramár et al. 2026, Section 1 Introduction].

**To remember.** The rule for combining tokens is a part of the probe. Test it at the lengths that will occur in service.

An attention probe that keeps only two numbers

An attention probe computes two numbers for each token, an importance s and a value v. Its result is the mean of the values with the weights e^s, divided by their sum. It seems to need all tokens at the end, but two running numbers for each of its heads suffice: the sum Z of the weights so far, and the current result A. For each new token,

new Z = Z + e^s

new A = A + (e^s ÷ new Z) × (v − A)

Multiplying the second line by the new Z gives Z × A + e^s × v, which is the sum of all weighted values so far. The result is therefore exact at any length. In practice the logarithm of Z is stored, since e^s can become too large for the number format.

**To remember.** A probe with learned weights can follow a text of any length with a fixed, very small memory.

### What probes have learned by mistake

Goldowsky-Dill et al. trained a probe on pairs of inputs that told the model to pretend to be an honest or a deceptive person [Goldowsky-Dill et al. 2025, Section 3.2 Datasets, ‘3.2.1 Instructed-Pairs Training Dataset’]. In the tests, an answer counted as deceptive if GPT-4o graded it so by a written rule [Goldowsky-Dill et al. 2025, Section 3.2 Datasets, ‘3.2.2 Evaluation Datasets’]. The probe separated the two groups with an AUROC between 0.96 and 0.999 [Goldowsky-Dill et al. 2025, Abstract]. The authors also applied it to honest answers in the same scenarios, and it reacted to them far more often than to ordinary conversations [Goldowsky-Dill et al. 2025, Section 4.1 Probe trained on the Instructed-Pairs dataset, ‘4.1.1 Summary of Performance’]. They suspect that it reads not only whether the answer is deceptive but also whether the scenario concerns deception [Goldowsky-Dill et al. 2025, Section 4.1 Probe trained on the Instructed-Pairs dataset, ‘4.1.1 Summary of Performance’]. GPT-4o, which read only the transcript, performed about as well [Goldowsky-Dill et al. 2025, Section 5.1 Are our probes “good enough?”]. Since GPT-4o had also given the labels, this baseline may have an advantage. Both checks of §1 appear here, the reversed companion and the simple baseline, and the authors made them themselves.

A second kind of failure arises later. A probe belongs to the weights on which it was trained. After an update of the model its order of the cases can survive while the threshold becomes wrong, as Lectures 8.4 and 8.5 describe. OpenAI states that probes have to be trained anew for each new base model [Training activation classifiers for safety and alignment, Introduction]. It found good transfer between many stages of post-training, and less between checkpoints of the pretraining [Training activation classifiers for safety and alignment, Transfer between model checkpoints].

Finally, a probe can lose its value if its score becomes a training signal. The model may then learn to keep the behaviour and to hide it from the probe. Lecture 6.3 §7 describes this effect for monitors of the reasoning.

**To remember.** A probe is valid for one version of a model, one kind of text, and one use. Each change requires a new test.

### Probes in service and on trial

The arithmetic of a linear probe is negligible, one part in 25 million of the work of the 405B model. Four companies describe probes, not all of them linear. Google DeepMind places a small network [Kramár et al. 2026, Section 3.1 Baseline Probe Architectures, ‘3.1.4 Attention Probes’] before the learned weights, and OpenAI combines the two as well [Training activation classifiers for safety and alignment, Architecture]. OpenAI [Training activation classifiers for safety and alignment, Introduction] states that its probes are in service, and Goodfire that it deployed its own on a production inference stack [Training and Deploying Production Cyber Monitors on Kimi K3, Introduction]. Google DeepMind states that its study informed such a use [Kramár et al. 2026, Section 1 Introduction], and Anthropic reports a trial on real traffic [Cunningham et al. 2026 (Constitutional Classifiers++), Section 6 Production-Grade Constitutional Classifiers] without effect on the answers. The probe for deception described above was only studied. Lecture 8.5 treats the probes of these four companies as a stage of a safeguard, with results where the companies state them. Here the training matters:

> **Calculation.** Work of a linear probe on one layer: 2 × 16,384 = 32,768 FLOPs for each token; 810 billion ÷ 32,768: one part in 25 million of the work of the model

| Company                                                                      | Read                                                                                                                | Training                                                                                                                                                                                                                                                                         | Stated limit                                                                                                                                                  |
|:-----------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Anthropic, Jan 2026 (Cunningham et al. 2026 (Constitutional Classifiers++))  | all layers, running average                                                                                         | labels from a fine-tuned classifier [Cunningham et al. 2026 (Constitutional Classifiers++), Section 5.2 Analysis]                                                                                                                                                                | more false alarms on harmless scientific requests [Cunningham et al. 2026 (Constitutional Classifiers++), Section 5.2 Analysis] than with classifiers of text |
| Goodfire, 2026 (Training and Deploying Production Cyber Monitors on Kimi K3) | Kimi K3, inside the engine                                                                                          | sessions with simulated users [Training and Deploying Production Cyber Monitors on Kimi K3, Data]                                                                                                                                                                                | results mainly from its own sessions, with labels of Claude Opus 5 [Training and Deploying Production Cyber Monitors on Kimi K3, Evaluating our monitors]     |
| Google DeepMind, Jan 2026 (Kramár et al. 2026)                               | one layer, learned weights, also within windows                                                                     | short texts for the selected probe, long ones for another                                                                                                                                                                                                                        | adaptive attacks not clearly reduced [Kramár et al. 2026, Section 1 Introduction]                                                                             |
| OpenAI, Nov 2026 (Training activation classifiers for safety and alignment)  | one layer near the middle [Training activation classifiers for safety and alignment, Architecture], learned weights | up to a million texts [Training activation classifiers for safety and alignment, Training, model selection, and evaluation], labels from a model, 32 or more random starts [Training activation classifiers for safety and alignment, Training, model selection, and evaluation] | finds only what it was trained to find [Training activation classifiers for safety and alignment, Training activation classifiers for safety and alignment]   |

All four combine the probe with other checks. A low score ends the examination at this stage, and in Google’s study a very high one does too, since only uncertain cases are passed on [Kramár et al. 2026, Section 5.2 Cascading Classifiers]. An adaptive attack, named in the table, is one whose author observes the safeguard and changes the request accordingly (see Lecture 8.5 §6). The probes of OpenAI complement other safeguards and do not replace them [Training activation classifiers for safety and alignment, Training activation classifiers for safety and alignment]. Rare events are one reason, since even a small false-positive rate then produces mostly false alarms.

**To remember.** For a probe in service, ask on which texts it was trained, who gave the labels, and which check follows it.

## 5. Sparse dictionaries

**In short.** A sparse dictionary describes each activation as a sum of a few entries from a very long list. It is trained without labels, so it may reveal properties that nobody had looked for. One dictionary for the 405B model would have 17 billion parameters, and a set for all layers more than the model itself. Known faults are entries that are never used, information that is lost, entries that miss cases their description promises, and lists that differ from one training to the next.

A probe answers one question that was fixed in advance. Somebody who does not know what to look for needs a tool that proposes the questions. This is the purpose of a dictionary.

### An activation as a sum of entries

The single numbers of an activation rarely stand for one property each. In our example, the judgement is distributed over two of them. The assumption behind dictionaries is that a model represents many properties as directions, of which only a few are active at a time.

A dictionary for the invented model could have four entries: film (1, 0, 0), hotel (−1, 0, 0), praise (0, 1, 1), and complaint (0, −1, −1). The activation of “We would return to this hotel.”, (−3, 2, 1), then becomes 3 × hotel + 1.5 × praise. This gives (−3, 1.5, 1.5), which explains 96% of the activation, measured by its squared length. Two of four entries are used, and a small error remains.

> **Calculation.** The small dictionary on (−3, 2, 1): 3 × hotel + 1.5 × praise = 3 × (−1, 0, 0) + 1.5 × (0, 1, 1) = (−3, 1.5, 1.5); Error: (0, 0.5, −0.5), with the squared length 0.5. Squared length of the activation: 14; Share explained: 1 − 0.5 ÷ 14 = 96%

A sparse autoencoder (SAE) learns such entries from examples. One matrix calculates how strongly each entry is active, a rule sets all but a few to zero, and a second matrix, whose columns are the entries, adds them up again. The training minimises the difference between the activation and its reconstruction. No labels are needed. Afterwards, each entry is given a description, today usually by a language model that sees the texts for which the entry is most active.

Two related forms occur in §6 and §7. A transcoder is trained to predict the *output* of a feed-forward network from its input, so that it can replace this network in an analysis. A *feature* is the usual word for an entry in the literature.

Two examples show what has been found. Templeton et al. at Anthropic trained dictionaries with up to 34 million entries on one layer of Claude 3 Sonnet, and one entry is active for descriptions of the Golden Gate Bridge [Templeton et al. 2024, scaling monosemanticity, ¶37]. The Qwen team selected, by means of 4,000 labelled texts [Deng et al. 2026b, Section 5.1 SAE-Based Toxicity Classifier, ‘5.1.1 Toxic Feature Discovery’] for each language, a few entries that are active mainly for toxic texts. Used as a classifier without further training, they reached at the best layer an F1 score above 0.90 on English texts [Deng et al. 2026b, Figure 8], the harmonic mean of precision and recall, with models of 1.7 and 8 billion parameters.

**To remember.** A dictionary proposes properties. Whether an entry means what its description says, and whether the model uses it, has to be tested as for a probe.

### Size and cost

The dictionary is much longer than the activation, often 16 or 32 times. With 32 times, one dictionary for the 405B model has about 524,000 entries and 17.2 billion parameters. A set for all 126 layers has 5.3 times as many parameters as the model.

> **Calculation.** Size of one dictionary for the running example: Entries: 32 × 16,384 = 524,288; Two matrices: 2 × 16,384 × 524,288 = 17.2 billion parameters; 126 layers: 2.16 trillion, or 5.3 times the 405 billion of the model

Training on 8 billion tokens, a number in the range of Gemma Scope, requires the following work:

> **Calculation.** Work for 8 billion tokens, in H100 hours at 40% of the peak: Running the model once: 810 billion × 8 billion = 6.5 × 10²¹ FLOPs, or 4,550 hours; Training one dictionary: 10 × 16,384 × 524,288 × 8 billion = 6.9 × 10²⁰ FLOPs, or 480 hours; 126 dictionaries: about 61,000 hours

| Work                                            | H100 hours |
|:------------------------------------------------|-----------:|
| Run the 405B model over the tokens once         |      4,550 |
| Train one dictionary                            |        480 |
| Train one dictionary for each of the 126 layers |     61,000 |

For one layer, most of the cost is the computation of the activations, so that several dictionaries should be trained on the same ones. For all layers, the dictionaries dominate. The model itself was trained with 3.8 × 10²⁵ FLOPs [Grattafiori et al. 2024, Section 3.2 Model Architecture], several hundred times the whole set.

It is not known how many entries are enough. Templeton et al. observed that a concept receives an entry of its own when it is about as frequent as one over the number of *alive* entries, those that are not dead (see the known faults below). For one that occurs once in a billion tokens, about a billion alive entries [Templeton et al. 2024, scaling monosemanticity, ¶132] would be needed. They expect that all features in all layers would require much more computation than the training of the model [Templeton et al. 2024, scaling monosemanticity, ¶396].

Memory, work, and how the numbers arise

*Memory.* In BF16 one dictionary of the example occupies 34 GB. During training, weights, gradients, and the two averages of the optimiser in FP32 require 16 bytes for each parameter, or 275 GB, so that one dictionary has to be divided among at least four GPUs. For its largest dictionary, OpenAI divided the entries among 512 parts [Gao et al. 2024b, D.1 Parallelism].

*Work.* A training step on one token contains five products with a matrix of width × entries: one forward and one for the gradient for each of the two matrices, and one that carries the error back through the second. Each costs 2 × width × entries FLOPs, together 10 × width × entries. Because only few entries are active, all but the first product can be reduced greatly. Gao et al. state a gain of up to six times [Gao et al. 2024b, D.2 Kernels], since they count a sixth product. The hours in the table are those without this saving.

*Relation to the model.* With e the ratio of entries to width, a set for all layers has about e ÷ 6 times the parameters of a dense model whose feed-forward network is four times as wide as the model.

**To remember.** From about six times the width on, a set of dictionaries for all layers is larger than the model that it describes.

### Four known faults

**Dead entries.** Some entries were not active for any of 10 million tokens and count as dead in both studies cited here. In the dictionaries for Claude 3 Sonnet the share was 2% with 1 million entries, 35% with 4 million, and 65% with 34 million [Templeton et al. 2024, scaling monosemanticity, ¶24]. OpenAI, with countermeasures, reports 7% for its largest dictionary, on GPT-4 [Gao et al. 2024b, Section 2.4 Preventing dead latents].

**Lost information.** The reconstruction is not exact. When OpenAI replaced the activation of GPT-4 by the reconstruction, with 16 million entries, the loss rose to that of a model trained with 10% of the computation of GPT-4 [Gao et al. 2024b, Section 4.1 Downstream loss]. The same experiment can be reported as 98.2% of the loss recovered [Gao et al. 2024b, Section 4.1 Downstream loss], if it is compared with deleting the activation completely. The second number sounds better, because its reference is a very poor model.

**Entries with gaps.** Chanin et al. examined an entry of a dictionary for Gemma 2 2B that stands for “begins with S”. For the word “short” it does not become active [Chanin et al. 2024, Section 5.2 Why do SAE latents underperform?], because another entry, which stands for this word, has absorbed the information. A description that fits most cases thus conceals exceptions.

**Different lists.** Paulo and Belrose trained the same dictionary twice, with different random starts. With 131,000 entries on one feed-forward network of Llama 3 8B, only 30% of the entries agreed [Paulo and Belrose 2025, Abstract]. With an older rule for sparsity, the agreement was greater [Paulo and Belrose 2025, Abstract]. They call the result a useful decomposition rather than a complete and universal list [Paulo and Belrose 2025, Abstract].

**To remember.** Ask of every dictionary: how many entries are dead, what is lost when the model runs on the reconstruction, and compared with what.

## 6. Graphs, steering, and descriptions in words

**In short.** An attribution graph shows for one prompt which features contributed to an output. It is calculated in a replacement of the model, so that its statements have to be tested in the real one. Steering adds a direction to the activation in order to change the behaviour, and a strong push also damages other abilities. Newer tools let a language model describe an activation in words. The descriptions are easy to read and can contain invented details.

Three groups of tools build on probes and dictionaries.

### Attribution graphs

A dictionary says which features are active, but not how one leads to another. An attribution graph draws these connections for a single prompt. Its nodes are the words of the prompt, the active features, and the output. Its edges state how strongly one node contributes to another.

The method of Ameisen et al. at Anthropic first trains transcoders and puts them in place of the feed-forward networks. Then it holds the attention patterns at the values that they had for this prompt. In this *replacement model* every contribution can be calculated exactly. Finally, all but the most important nodes and edges are removed. What remains often still “contains hundreds of nodes and tens of thousands of edges” [Ameisen et al. 2025, circuit tracing, ¶57].

An example of the authors is a prompt that introduces an invented “National Digital Analytics Group” and requires its abbreviation. The graph shows three paths, one from each word whose initial is still missing [Ameisen et al. 2025, circuit tracing, ¶41], which together lead to the output “DAG”. The authors then suppressed the features of single words in the real model, with the attention patterns still held fixed, and the features for the corresponding initials became weaker [Ameisen et al. 2025, circuit tracing, ¶75]. This is the change of §1, applied to a hypothesis from the graph.

The authors describe three limits themselves (Ameisen et al. 2025, circuit tracing).

- The replacement is not the model. In a small research model with 18 layers, its most likely next token agreed with that of the real one for 50% of the prompts [Ameisen et al. 2025, circuit tracing, ¶31], before an error term corrects the difference for the prompt in question. The prompts were chosen so that the real model predicts the token correctly, but with a confidence below 80% [Ameisen et al. 2025, circuit tracing, ¶31].
- The effects of a change in the replacement and in the real model are “reasonably similar” one layer later, but the deviations accumulate over the layers [Ameisen et al. 2025, circuit tracing, ¶164]. For the direction of the effects the damage is gradual, for their size it can be “catastrophically detrimental” [Ameisen et al. 2025, circuit tracing, ¶164].
- The graph does not explain why attention connected two words. In many cases this makes it essentially useless [Ameisen et al. 2025, circuit tracing, ¶171].

**To remember.** A graph supplies hypotheses about one prompt. The evidence is the change in the real model.

### Steering

Steering adds a direction to the activation while the model runs, in order to obtain a wanted behaviour. The direction can come from a probe, from the difference of two means, or from a dictionary. This is the change of §1 with another purpose: there it was a test, here it is a control.

The difficulty lies in the strength. A weak push has no effect, and a strong one makes the text worse. In AxBench, a comparison by Wu et al. with 500 concepts on Gemma 2 2B and 9B, a stronger push reduced the ability to follow the instruction with every method [Wu et al. 2025b, Section 5.2 S Model steering, ‘Steering factor’]. The same applies to entries of dictionaries. Templeton et al. usually had to set them to values outside their observed range [Templeton et al. 2024, scaling monosemanticity, ¶447] to see interesting effects, and values far outside made the model repeat itself.

A prompt is the natural competitor, since it also changes the behaviour without training. §7 compares both.

**To remember.** Steering is a good test of a cause. As a control, it has to be compared with a prompt, including what else it changes.

### Descriptions in words

A third group translates an activation into a sentence. The tools are language models that receive the activation in place of a word. Two designs differ in their training.

- An *activation oracle* is trained to answer questions about activations for which the answers are known. Transluce trained such oracles for models with up to 1.1 trillion parameters [Scaling Activation Oracles to Trillion-Parameter Models, Introduction].
- A *natural language autoencoder* needs no answers. One model describes the activation in words, and a second one reconstructs the activation from the words [Natural Language Autoencoders Produce Unsupervised Explanati, ¶5]. The training rewards only this reconstruction. It does not directly reward descriptions that are readable or true [Natural Language Autoencoders Produce Unsupervised Explanati, ¶6], and the describing model can add conclusions that the activation does not contain [Natural Language Autoencoders Produce Unsupervised Explanati, ¶12]. Those in Anthropic’s paper recover 60 to 80% of the variance [Natural Language Autoencoders Produce Unsupervised Explanati, ¶45].

The second design requires two full language models in training, and several hundred generated tokens for each activation [Natural Language Autoencoders Produce Unsupervised Explanati, ¶12] in use. A linear probe requires one product. Such a tool therefore suits selected tokens, and not all traffic.

Descriptions can be fluent and wrong. Those of Anthropic’s tool are typically right about the subject, but can contain details about the text that are demonstrably false [Natural Language Autoencoders Produce Unsupervised Explanati, ¶8], such as the name of a king who was not mentioned. Statements about the text can be checked against the text. A statement about what the model “suspects” cannot be checked directly [Natural Language Autoencoders Produce Unsupervised Explanati, ¶9]. The authors therefore compared how often such statements appeared. They were found in 4% of transcripts from ordinary programming work [Natural Language Autoencoders Produce Unsupervised Explanati, ¶103], two of 50, both about the design of evaluations [Natural Language Autoencoders Produce Unsupervised Explanati, ¶103], and in more than 5% in 10 of 16 evaluations [Natural Language Autoencoders Produce Unsupervised Explanati, ¶103]. In seven of the ten, the model itself had written nothing of the kind [Natural Language Autoencoders Produce Unsupervised Explanati, ¶103]. In one evaluation the tool reported them less often than the model itself wrote them [Natural Language Autoencoders Produce Unsupervised Explanati, ¶104]. The authors attribute this to the fifty tokens that it read of a long answer. They add that even tokens next to the written statement did not reveal it [Natural Language Autoencoders Produce Unsupervised Explanati, ¶104]. They conclude that the measure changes in the expected direction [Natural Language Autoencoders Produce Unsupervised Explanati, ¶109], and not that its value is exact. The layer matters as well. For a model trained to exploit the faults of a grading model, descriptions from just before the middle named it [Natural Language Autoencoders Produce Unsupervised Explanati, ¶116], while those from two thirds of the depth did not [Natural Language Autoencoders Produce Unsupervised Explanati, ¶117] but often named particular biases.

**To remember.** Treat a description in words as a hypothesis that can be false. Check it against the text, and by a change of the activation or the prompt.

## 7. Comparison with simple methods

**In short.** If the property is known in advance, a plain probe, a prompt, or even a count of words has been about as good as a dictionary or better in most of the comparisons listed here. One study, on GPT-4o, found an advantage of dictionaries over plain probes, but not on all kinds of data, and a probe combined with a prompt did as well. For the search for unknown causes the results contradict each other. Most comparisons for known properties concern models far smaller than those in service.

A tool that reads the interior of a model is worth its cost only if it achieves something that a simpler method does not. Since 2024, several groups have tested this, partly on their own tools.

### What was measured

The simple methods are those of §1 and §6: a plain probe on the activation, a classifier that sees only the text, and a prompt. An AUROC of 0.5 is chance, and 1 is perfect.

[TABLE]

In the second row, a count of words reached 0.91. A test that is so easy without the model separates the better methods only weakly. In the first study, the baseline decided the result. If dictionary entries of all tokens were compared with a plain probe on the last token only, the entries won in about 20% of 60 data sets [Kantamneni et al. 2025, Section 5 Why Didn’t This Work: Illusions of SAE Probes]. When the plain probe was also allowed to use all tokens, 9% [Kantamneni et al. 2025, Section 5 Why Didn’t This Work: Illusions of SAE Probes] remained.

**To remember.** Before accepting an advantage of a complex tool, ask what the best simple method achieved with the same data and the same effort.

### How the results are interpreted

**For known properties**, the authors largely agree that simple methods suffice in most cases. Reservations remain. The study of GPT-4o judges dictionaries more favourably overall [Tillman and Mossing 2025, Section 5 Discussion] than the study with 113 data sets. The authors of AxBench attribute the poor result of the entries partly to their automatic descriptions [Wu et al. 2025b, Section 6 Discussion, ‘SAE concept label quality’].

**For unknown properties**, dictionaries might have another purpose. Peng et al. argue that they are weak at acting on a concept that is already known, and strong at discovering unknown ones [Peng et al. 2025, Abstract]. This is a position paper. It agrees with the first rows of the table, whereas the rows on unknown causes do not support it, since dictionaries brought no reliable gain there. They do not refute it either, because they set different tasks.

**The two results from Anthropic and its fellowship programme** point in different directions, and in our view the tasks explain a part of this. In one, a single deliberate fault had to be found. Agents that could search only the pretraining data of the model found the documents behind the fault almost at once, and the descriptions were “almost a distraction” for them [Natural Language Autoencoders Produce Unsupervised Explanati, ¶124]. Agents with all training data did worse, apparently because they searched mainly in those of the post-training [Natural Language Autoencoders Produce Unsupervised Explanati, ¶124]. The descriptions helped agents that had no training data, and also those that had all of it [Natural Language Autoencoders Produce Unsupervised Explanati, ¶122]. In the other, a proposed cause had to be judged, for thousands of mostly simple behaviours. The authors of the negative result add that their test is a substitute for the real use, and that they still consider the tools valuable [Would this change your answer? Evaluating explanations of LL, ¶22]. Their results do not refute such uses, but do not confirm them either [Would this change your answer? Evaluating explanations of LL, ¶22]. They regard causal statements from such tools only as suggestive evidence [Would this change your answer? Evaluating explanations of LL, ¶22].

### What laboratories have decided

- **Anthropic** wrote in 2026 that a complete understanding of the mechanisms has proven difficult [Interpretability team priorities update, ¶5]. To locate a behaviour it now mostly studies neurons and attention heads in place of dictionaries [Interpretability team priorities update, ¶7]. It uses descriptions in words for monitoring, but calls such methods not yet reliable enough as a primary line of defence [Interpretability team priorities update, ¶5].
- **Google DeepMind** announced, according to Peng et al., that it would give research on dictionaries a lower priority [Peng et al. 2025, Section 1 Introduction]. We have not read the announcement itself. It later released Gemma Scope 2, with dictionaries for every layer of Gemma 3 [Google DeepMind 2025, Gemma Scope 2 (blog), What’s new in Gemma Scope 2].
- **OpenAI** published a study of dictionaries for GPT-4 in 2024 (Gao et al. 2024b). Its posts of 2026 that we read describe supervised probes.
- **Qwen** published dictionaries for seven of its models in 2026 and presents them as practical tools for the development of models [Deng et al. 2026b, Abstract].

Groups with much experience thus draw different conclusions.

**To remember.** We advise beginning with a probe and a prompt if the property is known. Use dictionaries and descriptions to find hypotheses, and test each one by a change.

Transcoders, dictionaries, and plain neurons

Is the effort of a replacement model necessary at all? Three results differ.

- Paulo et al. compared transcoders that have an additional direct connection with SAEs, on models with up to 2 billion parameters. The entries of the transcoders were easier to describe, and in Gemma 2 2B the replacement increased the loss by 0.5% in place of 1.6% [Paulo et al. 2025, Table 1].
- Ameisen et al. at Anthropic report that transcoders are substantially better than plain neurons, of which the weakly active ones are set to zero [Ameisen et al. 2025, circuit tracing, ¶141], on all their measures.
- Shabalin and Piotrowski find that transcoders reconstruct better, but that selected neurons yield the more faithful replacement of the model [Shabalin and Piotrowski 2026, Section 1 Introduction].

**To remember.** Whether learned entries are better than the neurons of the model is unsettled, and depends on the measure.

## 8. Tools

**In short.** Some programs read and change activations, others train dictionaries, draw graphs, or describe activations in words. Several work with models that are divided among many accelerators. Public dictionaries exist for all layers of models with up to 35 billion parameters, and for single layers of larger ones.

The table lists tools in alphabetical order. Numbered versions and their dates are those that the Python Package Index showed on 24 December 2026. Purpose and scope are what each project stated on its own page, read on 23 or 24 December. We did not run them, and the order is no recommendation.

| Tool and version                                                                                           | Purpose                                           | Stated scope                                                                                                             |
|:-----------------------------------------------------------------------------------------------------------|:--------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------|
| circuit-tracer, 0.5.5, 25 Nov 2026 (circuit-tracer (repository))                                           | calculate, display, and test attribution graphs   | existing transcoders, for models with up to 27 billion parameters                                                        |
| CLT-Forge, repository of 30 Jul 2026 (CLT-Forge (repository))                                              | train transcoders for graphs                      | divides the entries among GPUs, shown with 1 billion parameters                                                          |
| Natural language autoencoders, page of 2026 (Natural Language Autoencoders Produce Unsupervised Explanati) | describe activations in words                     | training code and trained tools for some open models [Natural Language Autoencoders Produce Unsupervised Explanati, ¶13] |
| nnsight, 0.8.4, 23 Nov 2026 (nnsight (repository))                                                         | read and change any value inside a PyTorch model  | tensor and expert parallelism, also in vLLM. Execution on a shared server                                                |
| nnterp, 2.0.0, 18 Nov 2026 (nnterp (repository))                                                           | uniform names for the parts of models, on nnsight | 98 families of models [nnterp (repository), Supported families]                                                          |
| pyvene, 0.1.8, 26 May 2025 (Wu et al. 2024b)                                                               | changes of activations, also trained ones         | PyTorch models                                                                                                           |
| SAELens, 6.59.1, 22 Dec 2026 (SAELens (repository))                                                        | train and load dictionaries                       | PyTorch models                                                                                                           |
| TransformerLens, 4.5.0, 6 Dec 2026 (TransformerLens (repository))                                          | read and change activations at named places       | more than 140 families of models                                                                                         |
| vllm-lens, 1.3.0, 2 Oct 2026 (vllm-lens (repository))                                                      | capture and steering for single requests in vLLM  | tensor and pipeline parallelism, without recorded graphs                                                                 |

**The combination of versions matters.** The capture code depends on internal details of the engine. nnsight states that it is tested with one version of vLLM, 0.33 [nnsight documentation, vLLM, vLLM versions], and that another one can be wrong without an error [nnsight documentation, vLLM, vLLM versions]. Hooks of remote users are also a risk for security. vllm-lens warns that they amount to the execution of arbitrary code on the server [vllm-lens (repository), Generic hooks].

**Public dictionaries.** For all layers they exist, among others, for Gemma 2 and Gemma 3, with up to 27 billion parameters [Google DeepMind 2025, Gemma Scope 2 (blog), What’s new in Gemma Scope 2] from Google DeepMind, for Llama 3.1 8B (He et al. 2024), and for seven Qwen models [Deng et al. 2026b, Table 1] with up to 35 billion. Goodfire published single layers of Llama 3.3 70B [Goodfire 2025, SAE for Llama 3.3 70B (model card), Model Information] and of DeepSeek-R1 (Goodfire 2025, SAEs for DeepSeek-R1 (model card)). We found none for Llama 3.1 405B.

**To remember.** Record the versions of tool, engine, and model with every result, and repeat the comparison of §2 after each update.

## 9. Summary

**In short.** Activations can be read cheaply, but a reading alone proves little. Test on another kind of data, compare with the words alone, and change the activation before saying that a model uses a property. For known properties, simple methods are the starting point. Larger tools supply hypotheses.

- **One activation.** The first probe was right for four of four sentences of the same kind and for none of four of another kind, exactly like a count of words. It had learned the topic. Matched training sentences repaired it.
- **Three claims.** A property can be read, is used, or can be controlled. Each claim needs its own test, and a change needs controls of the same size.
- **Capture.** In a divided model a hook can return a part of a vector without an error. In a serving engine, reading everything through a general tool can cost most of the throughput, and a few prepared places cost little in large models.
- **Volume.** Width × bytes × layers: 33 kB for each token and layer of the 405B model. Whether storing is faster depends on the layers, the uses, and the storage system: with 1 GiB/s and 16 GPUs about four layers are read as fast as the model runs, with 30 GiB/s all 126.
- **Probes.** They depend on the layer, on the rule for combining tokens, on the training texts, and on the version of the model.
- **Dictionaries.** They need no labels. One for the 405B model has 17 billion parameters. Ask for dead entries, for lost information, and for the reference of both.
- **Graphs and descriptions in words.** They are hypotheses about a computation, to be tested in the real model.
- **Benefit.** For known properties, a probe or a prompt was about as good or better in most of the comparisons that we read. For unknown causes the results differ.

## 10. Open questions

- **Do these tools find causes that text alone does not reveal?** For a planted fault, §7 reports a comparison. We read none in which investigators search for the same unplanted fault with the same budget, with and without a view of the activations.
- **What does capture cost in one engine with one model?** The published values come from the developers of each system and use different baselines.
- **Do the results on small models hold for large ones?** Some measures showed different patterns for a model with 160 million and one with 2 billion parameters [Karvonen et al. 2025, Section 4.5 Model Scale Effects]. For 400 billion we know of no comparison.
- **Do dictionaries suit mixtures of experts?** Many large models have this form. For transcoders, one study advises against it in practice [Shabalin and Piotrowski 2026, Section 5 Discussion], whereas SAEs for the residual stream of such models have been published.

## 11. Check yourself

**Explain**

1.  A probe recognises praise with an AUROC of 0.98. What has been shown, and what has not?
2.  Why can a hook return a wrong vector on eight accelerators without an error message?

**Estimate**

3.  One layer of Llama 3.1 8B (width 4,096, 32 layers) is stored in BF16 for 50 million tokens. How large is the volume, and how large for all layers?
4.  In the example of §3 the disk delivers 4 GiB a second in place of 1, and 32 GPUs run the model in place of 16. For how many layers is one reading as fast as one run? At which rate of the disk would this hold for all 126 layers?
5.  A new sentence has the activation (−2, 1, 3). Calculate the scores of probes 1 and 2 and what the invented model writes. Which probe is right?
6.  A dictionary for one layer of the 8B model has 16 times as many entries as the width. How many parameters does it have, and how many has a set for all 32 layers compared with the 8 billion of the model?

**Diagnose**

7.  A probe reaches the same high score at all layers, including the first. What do you suspect, and which two tests do you make?
8.  Removing a direction at layer 3 does not change the output, although a probe reads the property at layer 20. Does this refute that the model uses it?

**Decide**

9.  A service wants to recognise requests about medicines. Labels exist for 20,000 requests. A supplier offers a dictionary with 500,000 entries. What do you try first, and what would convince you of the dictionary?
10. A tool reports that a model “suspected that it was being tested”. How do you treat this statement in a report?

Answers

1.  On data like the test data, the activation contains information that separates praise from the rest. Not shown is that this information is the judgement and not a companion such as the topic, that the probe works on other data, or that the model uses it (§1).
2.  With tensor parallelism, the output of a divided matrix exists only in parts. The hook receives the part of its accelerator, which is a valid vector, only shorter, and the program that follows accepts it (§2).
3.  50 million × 4,096 × 2 bytes = 0.41 TB for one layer, and 32 times as much, 13 TB, for all (§3).
4.  The disk is four times as fast and the model twice as fast, so the limit doubles from 4.2 to 8.4 layers. All 126 layers are 15 times as many, so the disk has to deliver 15 × 4 = 60 GiB a second, twice the 30 GiB for 16 GPUs (§3).
5.  Probe 1: 4 × (−2) + 1 + 3 = −4, complaint. Probe 2: 1 + 3 = 4, praise. The sum of the second and third number is above 0, so the model writes “good”. Probe 2 agrees with it. The first number indicates a hotel, the case in which probe 1 is misled (§1).
6.  2 × 4,096 × 65,536 = 537 million. All 32 layers: 17 billion, about twice the model (§5).
7.  The probe probably reads something that is present in the input already, such as the topic, the source, or single words. Compare it with the words alone, and test it on matched examples (§1, §4).
8.  No. At layer 3 the property may not have been computed yet. Remove the direction at the layers where the probe reads it, and compare with random directions of the same size (§4).
9.  A classifier on the text and a linear probe on the activation, both tested on requests of another kind, and a prompt to a language model. The dictionary would have to be better than the best of these at the same false-positive rate, or find a useful property that nobody had labelled (§7).
10. As a hypothesis. State which tool produced it, check its verifiable statements against the text, and look for a change of the prompt or activation that should alter the behaviour if the statement is true (§6, §7).

## 12. Limits of the evidence

- **The small example is invented** and built for one conclusion. In it, one direction carries the judgement and nothing compensates for a change. In real models a property can be distributed over several directions, and a removal can be repaired by later layers. The order of the tests carries over, the numbers do not.
- **The costs for the 405B model are calculated.** They assume 40% of the peak of an H100 and a storage rate of 1 GiB a second. The number of layers for which storing pays follows from the ratio of the two rates and from the number of uses. Faster storage systems, which exist, can raise it from at most four to all 126, as Figure 2 shows.
- **Most studies test the authors’ own method.** This applies to all companies in the text. The comparisons by Kantamneni et al. and Wu et al. are exceptions for dictionaries, although the latter also introduce a method of their own.
- **No source reports how often a tool found a cause in service** that logs and prompts had not revealed.

Table of evidence

| Statement                                                        | Evidence                                                                                                                          | Strength                                                                                                       |
|:-----------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------|
| A probe can learn a companion of the property                    | invented example, one study of deception, tests with long texts                                                                   | shown to occur, frequency unknown                                                                              |
| One direction controls refusal                                   | one study, 13 open models with up to 72 billion parameters                                                                        | strong for these models                                                                                        |
| Reading every layer in an engine can cost most of the throughput | two developers of tools, different baselines                                                                                      | shown for a general tool and for a single request, much less for prompts in large batches with declared places |
| Storing pays only for few layers, at 1 GiB/s and 16 GPUs         | calculation, advice of two laboratories                                                                                           | follows from the assumed rates                                                                                 |
| Large dictionaries have many dead entries                        | two studies, 7% and 65% for the largest dictionaries                                                                              | depends on the method of training                                                                              |
| Two trainings yield different entries                            | one study with models up to 8 billion parameters                                                                                  | shown for these settings                                                                                       |
| Simple methods suffice for known properties                      | three studies agree. In a fourth, a plain probe with a prompt is better than the dictionary with few examples and equal with many | fairly strong for small models, open for large ones                                                            |
| Descriptions in words help to find causes                        | one positive study without gain in the effects found, one negative. A third tested set questions and not causes                   | unsettled                                                                                                      |

## Further reading

Four texts are sufficient for a first study:

- Kantamneni et al. (Kantamneni et al. 2025), §3 and §5: how a comparison with strong baselines is made (§7).
- Kramár et al. (Kramár et al. 2026), §3 to §5: probes for long texts (§4).
- Templeton et al. (Templeton et al. 2024, scaling monosemanticity): what large dictionaries contain, with the limits (§5).
- The study from the Anthropic Fellows Program (Would this change your answer? Evaluating explanations of LL): a test that measures whether an explanation predicts anything (§7).

Afterwards, by topic: Gao et al. (Gao et al. 2024b) and Lieberum et al. (Lieberum et al. 2024) on the training of dictionaries, Ameisen et al. (Ameisen et al. 2025, circuit tracing) on graphs, Goldowsky-Dill et al. (Goldowsky-Dill et al. 2025) on deception, and Transluce (Scaling Activation Oracles to Trillion-Parameter Models) on oracles.

## References

- Alfano et al. 2026. Monitoring Activations for Real-Time Detection of Cyber Misuse. https://arxiv.org/abs/2611.37857
- Ameisen et al. 2025, circuit tracing. Circuit Tracing: Revealing Computational Graphs in Language Models. https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- Arditi et al. 2024. Refusal in Language Models Is Mediated by a Single Direction. https://arxiv.org/abs/2406.11717
- Chanin et al. 2024. A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders. https://arxiv.org/abs/2409.14507
- circuit-tracer (repository). decoderesearch/circuit-tracer. https://github.com/decoderesearch/circuit-tracer
- CLT-Forge (repository). LLM-Interp/CLT-Forge. https://github.com/LLM-Interp/CLT-Forge
- Cunningham et al. 2026 (Constitutional Classifiers++). Constitutional Classifiers++: Efficient Production-Grade Defenses against Universal Jailbreaks. https://arxiv.org/abs/2601.04603
- Deng et al. 2026b. Qwen-Scope: Turning Sparse Features into Development Tools for Large Language Models. https://arxiv.org/abs/2605.11887
- Gao et al. 2024b. Scaling and evaluating sparse autoencoders. https://arxiv.org/abs/2406.04093
- Goldowsky-Dill et al. 2025. Detecting Strategic Deception Using Linear Probes. https://arxiv.org/abs/2502.03407
- Goodfire 2025, SAE for Llama 3.3 70B (model card). Goodfire/Llama-3.3-70B-Instruct-SAE-l50. https://huggingface.co/Goodfire/Llama-3.3-70B-Instruct-SAE-l50/raw/main/README.md
- Goodfire 2025, SAEs for DeepSeek-R1 (model card). Goodfire/DeepSeek-R1-SAE-l37. https://huggingface.co/Goodfire/DeepSeek-R1-SAE-l37/raw/main/README.md
- Google DeepMind 2025, Gemma Scope 2 (blog). Gemma Scope 2: Helping the AI Safety Community Deepen Understanding of Complex Language Model Behavior. https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- He et al. 2024. Llama Scope: Extracting Millions of Features from Llama-3.1-8B with Sparse Autoencoders. https://arxiv.org/abs/2410.20526
- Interpretability Infrastructure at Frontier Scale: Harvestin. Interpretability Infrastructure at Frontier Scale: Harvesting Activations from a Trillion-Parameter Model. https://www.goodfire.com/blog/interpretability-infra-at-frontier-scale
- Interpretability team priorities update. Interpretability team priorities update. https://transformer-circuits.pub/2026/priorities-update/index.html
- Kantamneni et al. 2025. Are Sparse Autoencoders Useful? A Case Study in Sparse Probing. https://arxiv.org/abs/2502.16681
- Karvonen et al. 2025. SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability. https://arxiv.org/abs/2503.09532
- Kramár et al. 2026. Building Production-Ready Probes For Gemini. https://arxiv.org/abs/2601.11516
- Lieberum et al. 2024. Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2. https://arxiv.org/abs/2408.05147
- Natural Language Autoencoders Produce Unsupervised Explanati. Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations. https://transformer-circuits.pub/2026/nla/index.html
- nnsight (repository). ndif-team/nnsight. https://github.com/ndif-team/nnsight
- nnsight documentation, tensor parallelism. ndif-team/nnsight: docs/models/tensor-parallel.md. https://github.com/ndif-team/nnsight/blob/main/docs/models/tensor-parallel.md
- nnsight documentation, vLLM. ndif-team/nnsight: docs/models/vllm.md. https://github.com/ndif-team/nnsight/blob/main/docs/models/vllm.md
- nnterp (repository). Butanium/nnterp. https://github.com/Butanium/nnterp
- Paulo and Belrose 2025. Sparse Autoencoders Trained on the Same Data Learn Different Features. https://arxiv.org/abs/2501.16615
- Paulo et al. 2025. Transcoders Beat Sparse Autoencoders for Interpretability. https://arxiv.org/abs/2501.18823
- Peng et al. 2025. Position: Use Sparse Autoencoders to Discover Unknowns. https://arxiv.org/abs/2506.23845
- SAELens (repository). decoderesearch/SAELens. https://github.com/decoderesearch/SAELens
- Scaling Activation Oracles to Trillion-Parameter Models. Scaling Activation Oracles to Trillion-Parameter Models. https://transluce.org/scaling-activation-oracles
- Shabalin and Piotrowski 2026. Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise. https://arxiv.org/abs/2610.24521
- Templeton et al. 2024, scaling monosemanticity. Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet. https://transformer-circuits.pub/2024/scaling-monosemanticity/
- Tillman and Mossing 2025. Investigating task-specific prompts and sparse autoencoders for activation monitoring. https://arxiv.org/abs/2504.20271
- Training activation classifiers for safety and alignment. Training activation classifiers for safety and alignment. https://openai.com/safety-alignment/training-activation-classifiers/
- Training and Deploying Production Cyber Monitors on Kimi K3. Training and Deploying Production Cyber Monitors on Kimi K3. https://www.goodfire.com/research/production-cyber-monitors-on-kimi-k3
- TransformerLens (repository). TransformerLensOrg/TransformerLens. https://github.com/TransformerLensOrg/TransformerLens
- vllm-lens (repository). UKGovernmentBEIS/vllm-lens. https://github.com/UKGovernmentBEIS/vllm-lens
- vllm-lens, benchmark notebook (repository). UKGovernmentBEIS/vllm-lens: examples/benchmark.ipynb. https://github.com/UKGovernmentBEIS/vllm-lens/blob/main/examples/benchmark.ipynb
- Wang et al. 2026p. White-Box Model Serving at Scale. https://arxiv.org/abs/2612.21589
- Would this change your answer? Evaluating explanations of LL. Would this change your answer? Evaluating explanations of LLM behavior in the wild with counterfactual experiments. https://alignment.anthropic.com/2026/chive/
- Wu et al. 2024b. pyvene: A Library for Understanding and Improving PyTorch Models via Interventions. https://arxiv.org/abs/2403.07809
- Wu et al. 2025b. AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders. https://arxiv.org/abs/2501.17148
