# A faster training step, and combining the savings

Source: https://xserban.github.io/folia/efficient-ssl/posts/e6-stacking/ · Version 0.25 (2026-12-31) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Andersen et al. 2026, 4.1. Pipeline Latency Differs Across Domains], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture asks where the time of a training step goes, how much a faster part is worth for the whole, and what remains of the savings of the earlier lectures when they are combined. It ends with a plan for one week of computing time. The lecture is the sixth and last of the series. It explains the parts of a computer that it needs, and recalls the results of Lectures 1 to 5 where they are used.*

## Introduction

The computing time of a pretraining run is the product of three factors: the number of images that are processed, the work for each image, and the time for each unit of work. Lecture 2 asks whether a run is needed at all, because an open DINOv3 model with the network of our group, a ViT-B/16, exists. All lectures after it assume that the tests of Lecture 2 §7 with open encoders have failed. Lecture 3 lowers the second factor and Lecture 5 the first. This lecture begins with the third. It then puts the savings of the whole series together.

Both halves of the lecture rest on one idea. **A gain in one part helps only in proportion to the share of this part.** Suppose that a training step spends a fifth of its time on one kind of calculation, and that this calculation becomes twice as fast. The step then becomes a tenth shorter, not half as long. The same holds between the measures of the earlier lectures. After one of them has worked, the shares have changed, and the next measure finds another step than the one it was tested on.

**Running example.** All lectures of the series follow the same group. **The group is made up.** It has 8 A100 GPUs for one week, which is 1,344 GPU-hours, and 10 million photographs from wildlife cameras, without labels. It trains a Vision Transformer of the size ViT-B/16 on images of 224 × 224 pixels. Its first plan is a masked autoencoder (MAE), which hides three quarters of the image and learns to predict the missing pixels. 300 passes over the photographs take 438 GPU-hours. Its second plan is a recipe of the DINO type, in which the network has to agree with a slowly moving copy of itself on several views of a photograph. With small images in the first epochs, 100 passes take about 850 GPU-hours (see Lecture 3 §3). Both numbers assume that the GPUs reach 35% of their peak speed (see Lecture 1 §4). This lecture shows what this share depends on, and at the end it fills the week hour by hour.

**What is known, and for which training.** Few studies measure where the time of a self-supervised training on images goes. Many of the numbers in this lecture come from classifiers with labels, from language models, and from models that control robots. The text names the kind of training for each result, and §12 collects them in a table.

**Terms.** A batch is the set of images that are processed together, and a step is one update of the network with one batch. *Work* is counted in floating-point operations (FLOP). The used share of the peak is the part of a GPU’s peak speed that the training reaches. A *speedup* or a *gain* is always a ratio of two times in this lecture: the time before, divided by the time after. If a source measured something else, the text says so.

**Outline.** §1 follows one batch of images through a training step and shows which part has to wait for which. §2 calculates how much a gain in one part is worth for the whole step. §3 to §5 apply this to three measures that are offered as a faster step or fewer steps: faster loading of the images, numbers of 8 bits, and other optimisers. §6 combines savings, first by calculation and then with the few combinations that were measured. §7 orders the decisions of the whole series and fills the week of the group. §8 asks what a cheap run does not show.

**To remember.** Whenever you read that something has become faster, ask two questions: which part became faster, and which share of the whole time did this part have before?

## 1. What happens in a training step

**In short.** A training step uses several machines at once. The disk delivers files, the ordinary processors of the computer turn them into images of the right size, and the GPUs calculate. The GPUs also exchange their results with each other. Loading and calculating run at the same time, so the slower of the two sets the pace, and the other one waits. A faster network does not help a run whose images arrive too slowly. Three short measurements show which part is the slowest.

A pretraining run repeats the same step hundreds of thousands of times. To see where its time goes, we follow one batch through the computer.

### The stations of a batch

A training computer contains two kinds of processors. The *ordinary processor*, or CPU, has some dozens of independent units, called cores, which can each run any program. The *GPU* has thousands of small calculating units that all do the same operation on different numbers. It is made for large tables of numbers, and the training of a network consists mostly of multiplications of such tables. Each GPU has its own fast memory. Everything it calculates with must first be brought there.

| Station       | Where                               | What happens                                           | What makes it slow            |
|:--------------|:------------------------------------|:-------------------------------------------------------|:------------------------------|
| 1\. Read      | disk, memory of the computer        | the files of the next images are read                  | slow disks, many small files  |
| 2\. Decode    | CPU                                 | each compressed file (JPEG) is turned into pixels      | large photographs             |
| 3\. Prepare   | CPU                                 | a random part is cut out, resized, and perhaps flipped | many views of each image      |
| 4\. Transfer  | connection between computer and GPU | the finished batch is copied to the GPU                | rarely the limit for images   |
| 5\. Calculate | GPU                                 | the network processes the batch forward and backward   | the work for each image       |
| 6\. Exchange  | connection between the GPUs         | the corrections computed by all GPUs are averaged      | large networks, many GPUs     |
| 7\. Update    | GPU                                 | the optimiser changes the weights (§5)                 | large networks, small batches |

Stations 2 and 3 are often underestimated. A study that measured eleven models found that, in its vision models, preparing took longer than decoding, with 42 to 45% of the time against 34 to 35% [Andersen et al. 2026, 4.1. Pipeline Latency Differs Across Domains]. These shares hold for one process that does all stations one after the other. This is not how training normally runs, but it shows how much work an image causes before the network sees it. The vision models of the study were classifiers with labels.

**To remember.** The network is only one of seven stations. Before you make it faster, find out whether the other stations can keep up.

### One after the other, or at the same time

If all stations worked one after the other, their times would add up. Training programs avoid this. While the GPU calculates on one batch, the cores of the CPU already prepare the next ones. The time of a step is then no longer the sum of loading and calculating. It is the larger of the two:

$$
\text{time of a step} \;=\; \max\left(\text{time to load a batch},\; \text{time of the GPU for a batch}\right).
$$

With “loading” we mean stations 1 to 4 together, and with “the GPU” stations 5 to 7. The authors of the study compare this with a pipeline, which moves only as fast as its slowest stage [Andersen et al. 2026, 2.4. Bottleneck Classification]. If the slowest stage lies before the GPU, the GPU has nothing to do for a part of the time. This is called a *data stall*.

Take a batch that needs 160 ms for loading and 100 ms on the GPU. The step takes 160 ms, and the GPU waits for 38% of the time. If a clever method now halves the work of the GPU, the step still takes 160 ms. The method has saved half of the work and no time at all. Figure 1 shows the two stages.

> **Calculation.** Waiting in the example: Loading 160 ms, GPU 100 ms: the step takes 160 ms; The GPU waits 60 of 160 ms: 38%; GPU 50 ms: the step still takes 160 ms, and the GPU waits 110 of 160 ms: 69%

**Figure 1.** When loading takes longer than the calculation, the GPU waits, and a faster network does not shorten the run. The upper row shows the batches in the processors, the lower row the same batches on the GPU, with the waiting time hatched. *Try:* halve the time of the GPU, and the steps keep their length. Then shorten the loading to 80 ms. The GPU no longer waits at its old speed, but the faster network waits again. *Simplified:* every batch takes equally long, and the numbers are made up. In a real run, a small stock of prepared batches hides short delays.

This explains a part of an observation from Lecture 3 §6: savings in work often arrive only partly as savings in time.

**To remember.** Two stages that overlap do not add their times. The slower one sets the pace. Work on the slower stage, and expect nothing from a gain in the faster one.

### Three measurements that find the slowest part

It is not necessary to guess. A few hundred steps are enough, and the used share of the peak of Lecture 1 §4 comes with them. The three measurements below take minutes.

1.  **The real run.** Count the images per second after the first hundred steps, because the first steps are slower.
2.  **The same run with a batch that is already in the memory of the GPU.** The same images are used again and again. Nothing has to be loaded, and the network learns nothing useful, but the speed shows what the GPU could do. The authors of FFCV, a program for fast loading, found in this way that a common example, the training of a classifier on ImageNet with the standard loading program of PyTorch, could have been run up to 30 times faster [Leclerc et al. 2023, Section 2 Identifying Bottlenecks in Training, ‘Full training throughput’] on a machine with eight A100 GPUs, if the images had arrived in time.
3.  **The same run on one GPU.** If eight GPUs together are clearly less than eight times as fast as one, the exchange between them, or the loading for all of them, sets a limit.

If the first and the second measurement agree, the loading is fast enough. The second one is then the starting point for §4 and §5. If they differ, §3 comes first.

**For the group** these three measurements are the ten GPU-hours that Lecture 2 §7 reserves before any long run. They replace the assumed 35% by a number of its own.

**To remember.** Measure the speed with and without loading before you plan. The ratio of the two numbers is the most that faster loading can bring, and it costs a few minutes to know it.

## 2. The gain from one faster part

**In short.** If one part of a step becomes faster, the other parts keep their length. The gain for the whole step therefore depends on two numbers: how much faster the part became, and which share of the time it had. A part with a share of 70% can never bring more than a factor of 3.3, however fast it becomes. In a measured case, selected calculations became 2.24 times as fast and the training only 1.13 times. This fits a share of about a fifth.

In §1, loading and calculating overlapped, and only the slower one counted. Inside the GPU’s part, most operations follow each other, and their times add up. Here, every faster part shortens the step a little. The exchange between the GPUs can be an exception, because many programs start it while the backward pass is still running. In this section, we treat all parts as following each other.

### One step by hand

Take a step in which the GPU calculates for 100 ms and never waits for images. We *assume* that the time is divided like this:

- 55 ms for the products of large tables in the layers of the network,
- 15 ms for the attention, in which each token is compared with each other token,
- 20 ms for the exchange between the GPUs, which here begins only after the calculation,
- 10 ms for the update of the weights and everything else.

Now three quarters of the tokens are left out, as in Lecture 3 §2. The products in the layers become four times shorter, since they are done for each token. The attention becomes 16 times shorter, since it is done for each pair of tokens. Exchange and update stay as they are, because they depend on the size of the network and not on the number of tokens. The step takes 44.7 ms. The GPU has about a quarter of the work, and the step is not four times but 2.24 times as fast.

> **Calculation.** A quarter of the tokens in the example: Matrix products: 55 ÷ 4 = 13.75 ms; Attention: 15 ÷ 16 = 0.94 ms; Exchange and rest: 30 ms, unchanged; 13.75 + 0.94 + 30 = 44.7 ms; 100 ÷ 44.7 = 2.24

What would an even stronger measure bring? If products and attention took no time at all, 30 ms would remain, and the step would be 3.3 times as fast. The untouched 30% are a limit that no measure on the other parts can exceed.

> **Calculation.** Largest gain in the example: Matrix products and attention without any time: 30 ms remain; 100 ÷ 30 = 3.3

### The general rule

The part that becomes faster has the share $f$ of the time, and it becomes $s$ times as fast. The rest, $1 - f$, stays. The gain for the whole is

$$
S = \frac{1}{(1 - f) + f/s} , \qquad \text{and at most} \qquad \frac{1}{1 - f} .
$$

This is known as Amdahl’s law. The table shows it for three shares.

| Share of the part, $f$ | Part 2 times as fast | Part 10 times as fast | Limit |
|--------------------------:|---------------------:|----------------------:|------:|
|                       20% |                 1.11 |                  1.22 |  1.25 |
|                       50% |                 1.33 |                  1.82 |  2.00 |
|                       80% |                 1.67 |                  3.57 |  5.00 |

Read the first row from left to right. If a part has a share of 20%, it hardly matters whether it becomes 2 or 10 times as fast. In the last row, it does.

The rule holds for parts that follow each other. If a report gives the shares of a step, check first whether some of its parts overlap.

**To remember.** Look first at the share and then at the factor. Doubling the speed of a part with 80% of the time is worth more than making a part with 20% infinitely fast.

### A measured case

The effect can be seen in a report on LoongForge-Embodied, a program for training models that control robots from camera images and instructions (Team 2026). The authors replaced numbers of 16 bits by numbers of 8 bits (§4) in the matrix products of one such model, on eight GPUs. A record of selected products showed that their time fell from 427.56 to 190.62 ms [Team 2026, A.1 π 0.5 pi0.5, ‘FP8 computation efficiency and numerical behavior’]. They were 2.24 times as fast. The training as a whole went from 24.19 to 27.43 examples per second on each GPU, with equal batches, an improvement of 13.37% [Team 2026, A.1 π 0.5 pi0.5, ‘FP8 computation efficiency and numerical behavior’], or a factor of 1.13.

> **Calculation.** Gain in the products and in the training: Selected products: 427.56 ÷ 190.62 = 2.24; Whole training: 27.4301 ÷ 24.1948 = 1.134

The authors explain the difference by other calculations, the conversion of the numbers, and the exchange between the GPUs [Team 2026, A.1 π 0.5 pi0.5, ‘FP8 computation efficiency and numerical behavior’]. The rule above can be turned around to ask which share fits both numbers. The answer is about 21%. This is our estimate and not a measured share. The conversion of the numbers costs time as well, so the true share of the products was probably higher. The program was also run for only 200 steps, which says nothing about the quality of the finished model.

> **Calculation.** Share that fits both numbers: Time saved in the whole: 1 − 1 ÷ 1.134 = 11.8%; Time saved in the products: 1 − 1 ÷ 2.24 = 55.4%; 11.8% ÷ 55.4% = 21%

The same report shows how the exchange between the GPUs hides a gain. For another model, FastWAM, a set of improvements to the calculation made the training 23.6% faster on one GPU, but only 9.5% on eight [Team 2026, A.5 FastWAM, ‘Computation ablation and training fidelity’]. The authors conclude that the exchange, which does not become faster, limits what arrives.

**To remember.** The gain of one operation is an upper limit for the whole step that contains it, and a gain on one GPU does not show what remains on eight. Neither is a forecast for your run, whose shares are different. Ask for the time of whole steps on as many GPUs as you will use.

## 3. Loading the images

**In short.** A cheap recipe needs many images per second, and this makes the loading critical. For the MAE run of the group, eight GPUs would need about 15,000 images per second. In one published measurement on a machine with 64 cores, ordinary image files gave 4,400, and a compact format gave 21,400. At the lower speed, the run would take more than the whole week. The remedy is done once, before the training: all photographs are reduced to a moderate size and written into a few large files. A still smaller size loads faster, which helps only while the loading is the slower stage, and it may cost accuracy.

Loading is easily overlooked because it does not appear in any count of operations. It becomes important exactly when the methods of this series work well. The less work an image needs on the GPU, the more images have to arrive in each second.

### How fast the images have to come

At 35% of its peak, one A100 processes 1,902 images per second with MAE. Eight of them need about 15,200. Can the processors of one computer prepare so many photographs? The group has no measurement of its own yet, but there is a published one for almost the same case.

> **Calculation.** Images per second in the MAE run of the group: One GPU: 35% of 312 TFLOP/s ÷ 57.4 GFLOP = 1,902 images; Eight GPUs: 15,217

DailyMAE is a program by a group of researchers who wanted to train an MAE of the size ViT-B/16 in one day on a single machine with eight A100 GPUs (Wu et al. 2024). They measured how many images of ImageNet-1K their machine, with 64 cores [Wu et al. 2024, Table 3], could load in each second. They then trained with each kind of file and fine-tuned the encoder with labels.

| How the images are stored                |           Size of the collection | Images per second | Accuracy of the encoder |
|:-----------------------------------------|---------------------------------:|------------------:|------------------------:|
| Ordinary files, as delivered             | 138 GB [Wu et al. 2024, Table 4] |             4,428 |                  82.75% |
| Few large files, longest side 500 pixels | 101 GB [Wu et al. 2024, Table 4] |            21,432 |                  82.65% |
| The same, compressed more strongly       |  69 GB [Wu et al. 2024, Table 4] |            26,079 |                  82.52% |
| Few large files, longest side 256 pixels |  29 GB [Wu et al. 2024, Table 4] |            36,056 |                  81.90% |

The large files are read by a faster program, to which the authors added their own improvement: only the needed section of an image is decoded. A part of the gain therefore belongs to the program and not to the form of the files.

With ordinary files at 4,428 images per second, the 3 billion images of the MAE run would take 188 hours. The week has 168. The eight GPUs would be occupied for 1,506 GPU-hours, more than three times the 438 of the plan, and they would wait for most of this time. With the compact files, the loading alone would be faster than the GPUs need on the machine of the study. The margin of a whole run is much smaller.

> **Calculation.** The MAE run of the group with images in ordinary files: 300 × 10 million = 3 billion images; 3 billion ÷ 4,428 per second = 677,507 s = 188 hours; On eight GPUs: 1,506 GPU-hours, against 438; 15,217 ÷ 4,428 = 3.4

That the compact format really carries such a run is shown by the complete training of the study. It processed ImageNet-1K 800 times in 19 hours and 56 minutes [Wu et al. 2024, Table 1], or about 14,300 images per second. This is slightly less than the 15,200 that the group needs. In another table of the paper, a benchmark that includes the last operations before the transfer reached, with the more strongly compressed files, only 15,440 images per second [Wu et al. 2024, Table 13], about what the group needs. The complete training was not much slower than this, so the loading may have set its pace as well (our reading).

> **Calculation.** Speed of the published run: 1,281,167 images × 800 epochs ÷ 19 h 56 min = 14,283 images per second

**To remember.** Divide the images per second that the GPUs need by the images per second that the loading delivers. If the result is above 1, this is the factor by which the run becomes longer than planned.

### What helps

**Prepare once what is needed often.** A photograph of twelve million pixels has to be decoded in every epoch, only to be reduced to 224 pixels each time. If it is stored at about 500 pixels, this is done once. A random part can still be cut out in each epoch. The study found a loss of 0.10 points with this size and of 0.85 with 256 pixels, each apparently measured in one run. The first is smaller than what repeated runs can differ by (see Lecture 1 §2). The second is close to one point and costs detail that small objects need.

> **Calculation.** Loss with small files: Size 500: 82.75 − 82.65 = 0.10 points; Size 256: 82.75 − 81.90 = 0.85 points

**Decode only what is used.** If the random part covers a third of the photograph, the rest need not be decoded. In DailyMAE, this made the loading alone 27.6% faster [Wu et al. 2024, Section 4.1 Crop Decode] than decoding whole images of 500 pixels.

**Avoid many small files.** A few large files are read in one go. This matters most if the collection does not fit into the memory of the computer. ImageNet-1K does, and its files are read from the disk only once.

**The files of the group.** Its collection is about eight times as large as ImageNet-1K. At the same size for each image, it has about 790 GB, more than the 512 GB of memory in the machine of the study. It must therefore be read from the disk in every epoch, for the MAE run at about 1.2 GB per second. The file system of that machine delivered 998 MB per second [Wu et al. 2024, Table 3], slightly too little. With the stronger compression it would be enough, and faster disks exist: another study used one with 6.7 GB per second [Andersen et al. 2026, 3. EXPERIMENTAL METHODOLOGY].

> **Calculation.** Storage and reading speed: 101 GB ÷ 1.28 million images = 79 KB for each image; 10 million images: 788 GB; 15,217 images per second × 79 KB = 1.2 GB per second

**The preparation** is done once, but it can take long. If the originals are as small as those of ImageNet-1K, writing the small files takes less than an hour. Photographs of twelve million pixels are much larger. At an assumed 5 MB for each, reading them once at 998 MB per second would take 14 hours. The group therefore times this step with a few thousand photographs, and lets it run while the open encoders are tested. The embedding of Lecture 5 §2, which also has to read every photograph, is done in the same pass.

> **Calculation.** Writing the small files: 10 million ÷ 4,428 per second = 38 minutes, if this takes as long as loading

> **Calculation.** Reading large originals once: 10 million × 5 MB = 50 TB; 50 TB ÷ 998 MB per second = 13.9 hours

**The main run of the group** is the DINO type with small images first. It needs fewer photographs than MAE, because the GPU works longer on each: about 2,000 per second with images of full size, and about 2,900 in the phase with small images, if the plan of 850 GPU-hours is right. Ordinary files at 4,428 per second would suffice for this. If the whole saving in work arrived as a saving in time, the small images would need up to 7,900, and only compact files would be fast enough. In addition, ten views have to be cut out of each photograph, which makes 20,000 to 79,000 views per second. We found no measurement of the loading for such a recipe.

> **Calculation.** Photographs per second for the DINO type: 35% of 312 TFLOP/s ÷ 431.2 GFLOP = 253.2 on each GPU; Eight GPUs: 2,026 photographs, or 20,259 views; Phase with small images, 110 GFLOP (see Lecture 3 §3), at the same used share: 7,942 photographs, or 79,418 views

> **Calculation.** Photographs per second in the plan of 850 GPU-hours: 25 epochs of full size: 25 × 10.97 = 274 GPU-hours; 75 epochs with small images: 850 − 274 = 576 GPU-hours, or 72 hours on eight GPUs; 750 million photographs ÷ 72 hours = 2,900 per second

**To remember.** Write the photographs once in a moderate size into a few large files, and look at the smallest objects before you choose the size. This is needed only once, and it can decide whether the run fits. Time it with a few thousand photographs first, because its duration depends on the size of the originals.

### When loading does not matter

The gain from faster loading ends when the GPU is the slower stage. Measured with ResNet-50, a classifier with labels, on ImageNet-1K and a single H100 with 16 loading processes or threads, ordinary JPEG files gave 2,876 images per second, and files that hold the pixels already unpacked 3,039 [Andersen et al. 2026, Table 5], only 6% more, although they need five times the storage [Andersen et al. 2026, Table 2]. The unpacked files were read by the program FFCV and the others by the usual one, so even these 6% need not come from the form of the files. The JPEG images in a few large files were not faster than single files [Andersen et al. 2026, Table 5]. Single files in the PNG format, which are larger and slower to decode, reached only 1,547. The makers of FFCV themselves expect less from their program for models that are very large and dominate the training time, such as large pretrained vision models [Leclerc et al. 2023, Section 6 Conclusion].

The three studies therefore do not contradict each other. A small network, a cheap recipe, and eight GPUs on one computer make the loading the slowest stage. A large network, an expensive recipe, or many processor cores for each GPU hide it. A single GPU in a computer with few cores can wait just as long.

Settings of the loading program: number of processes, memory, and the end of an epoch

This box collects three measurements that help with the settings, all from one study with an H100 GPU (Andersen et al. 2026).

- **More processes help only up to a point.** With JPEG files, the speed no longer rose above 8 processes, and with PNG files above 24 [Andersen et al. 2026, 4.4. Worker Count Is a Host-Memory Decision]. More processes then only need more memory. At 16 processes, 90% of the calculating units of the GPU were active on average with JPEG files, and with PNG files only 44% [Andersen et al. 2026, Table 5], because the slow decoding of these files kept the GPU waiting.
- **Each process needs memory.** With the usual loading program and JPEG files, it took about 2.7 GiB for each process [Andersen et al. 2026, 4.4. Worker Count Is a Host-Memory Decision], and 137 GiB with 48 of them (1 GiB is 1.07 GB). FFCV, which uses threads in place of processes, stayed at about 20 GiB [Andersen et al. 2026, 4.4. Worker Count Is a Host-Memory Decision].
- **The end of an epoch causes a pause.** The program starts to prepare the first batch of the next epoch only when the last one has ended. With ResNet-50, the GPU waited 5.6 seconds [Andersen et al. 2026, 4.6. Epoch Boundaries Cause Data Stalls]. This is unimportant with long epochs, and noticeable if a small collection is repeated thousands of times.

**To remember.** Raise the number of loading processes until the speed no longer rises, and stop there. For small collections, let the program treat many epochs as one long one.

**To remember.** Loading is a threshold and no gradual gain. Below the needed speed, it lengthens the run in full proportion. Above it, further improvement brings nothing.

## 4. Shorter numbers and memory

**In short.** Networks are usually trained with numbers of 16 bits. Newer GPUs multiply numbers of 8 bits up to twice as fast. In complete training steps, the gain was between 1.13 and about 1.4 at equal batch size, and a larger value contains more examples processed at once. The A100 does not support FP8, the 8-bit format that is common in training today. For a network such as ViT-B/16, memory is filled by the intermediate results of the images and not by the weights, so methods that shrink the memory of the optimiser bring little.

This section treats the calculation on the GPU itself. The operations stay the same, and each of them becomes cheaper.

### From 16 to 8 bits

A computer stores a number in a fixed number of bits. With fewer bits, there are fewer different numbers, so each stored value is less exact. In return, a GPU can move and multiply more of them in the same time. Most networks are trained with 16 bits in the large products and with 32 bits in the places where small changes add up. This is called mixed precision. The next step is to use 8 bits in the large products.

The data sheet of the H100 gives twice the peak speed for the 8-bit format FP8 [NVIDIA H100 GPU, Product Specifications] as for 16 bits. So the products alone can be expected to become about twice as fast. The factor of 2.24 in §2 lies slightly above this, which the report does not explain. By §2, the training gains less, because other parts remain. These are the measurements we found for whole training steps:

| Training                                                                                       | GPU                       |                                                                           Gain in time | Compared with 16 bits at                                                                                                |
|:-----------------------------------------------------------------------------------------------|:--------------------------|---------------------------------------------------------------------------------------:|:------------------------------------------------------------------------------------------------------------------------|
| Model for robots with images (Team 2026)                                                       | not named with the result | 1.13 [Team 2026, A.1 π 0.5 pi0.5, ‘FP8 computation efficiency and numerical behavior’] | equal batch, 200 steps                                                                                                  |
| Language model with 7 billion weights (Peng et al. 2023)                                       | H100                      |                                                       1.38 [Peng et al. 2023, Table 5] | equal batch                                                                                                             |
| Language model with 175 billion weights, same paper                                            | H100                      |                                                       1.21 [Peng et al. 2023, Table 5] | equal batch                                                                                                             |
| The same                                                                                       | H100                      |                                                       1.75 [Peng et al. 2023, Table 5] | micro-batch four times as large with 8 bits                                                                             |
| Language model, manual of the manufacturer (NVIDIA NeMo AutoModel documentation, FP8 training) | H100                      |    over 1.2 [NVIDIA NeMo AutoModel documentation, FP8 training, Speed and Convergence] | equal batch, as far as stated                                                                                           |
| CLIP with ViT-H, whole numbers of 8 bits (int8) (Wortsman et al. 2023)                         | A100                      |                                          1.13 to 1.25 [Wortsman et al. 2023, Abstract] | equal batch. 1.13 against the ordinary layer of PyTorch, 1.25 against a slower one written by the authors (our reading) |

The second to the fourth row come from the same table. In it, the exchange between the GPUs also uses 8 bits. The program of the manufacturer, which used 8 bits only in the products [Peng et al. 2023, FP8 LLMs], was 1.41 [Peng et al. 2023, Table 5] and 1.28 [Peng et al. 2023, Table 5] times as fast in the same two cases at equal batch. The factor of 1.75 contains a larger *micro-batch*, the number of examples that pass through the network at once, which was possible because 8 bits need less memory. A step can consist of several micro-batches, and the table does not say whether the batch of a whole step grew as well. This is a real advantage for whoever needs the memory. It is not the speed of 8-bit arithmetic.

> **Calculation.** FP8 at equal and at larger micro-batch: Equal micro-batch: 27.1 ÷ 22.4 = 1.21; Four times the micro-batch: 39.3 ÷ 22.4 = 1.75

For the language models and CLIP, the quality was compared after equal numbers of steps, by the makers of the methods. In the language models, the curves of the error almost coincided [Peng et al. 2023, Section 3.2 Main Results, ‘3.2.1 Model Performance’], and the accuracy of the CLIP model differed by at most 0.1 points [Wortsman et al. 2023, Abstract].

None of the rows is a self-supervised training on images. The makers of DINOv3 state that their model was trained with products in 16 and 8 bits [DINOv3 model card, You need to agree to share your Hugging Face information to access this model]. How much time this saved, they do not say in the texts we read.

**For the group,** the question is settled by the data sheet of its GPU. The A100 lists units for 16 bits and for whole numbers of 8 bits [NVIDIA A100 TENSOR CORE GPU, NVIDIA A100 TENSOR CORE GPU SPECIFICATIONS (SXM4 AND PCIE FORM FACTORS)], but none for FP8. Researchers who used both kinds say the same: FP8 came with the next generation [Wortsman et al. 2023, Section 2.1 Preliminaries and related work]. The method with whole numbers from the last row did run on A100 GPUs. Its gain became smaller with smaller networks [Wortsman et al. 2023, Section 2.2 SwitchBack, ‘2.2.3 Results’], and for the ViT-B of the group it is only shown in a figure. The group stays with 16 bits. If it rents H100 GPUs one day, a trial of FP8 takes an hour, and it should compare at equal batch size.

How a network can be trained with so few different numbers

This box describes in words why 8 bits can suffice, and what goes wrong without care.

The 8-bit format FP8 has two forms. One has more digits and a smaller range, the other fewer digits and a larger range. The usual recommendation is the first for weights and intermediate results and the second for gradients [Micikevicius et al. 2022, Section 3 FP8 Binary Interchange Format], because gradients differ more in size.

A table of numbers is multiplied by a scale before it is stored, so that its largest value just fits. If a single value is very large, all others are pressed into the lowest part of the range, where few different numbers exist. A separate scale for each row or each small block avoids this. The manual of the manufacturer nevertheless recommends a single scale for most uses [NVIDIA NeMo AutoModel documentation, FP8 training, Scaling Strategies, ‘Tensorwise Scaling (Default)’], and its factor of 1.2 was measured with it. One study of CLIP found that a single scale for each whole table let the training of large networks fail [Wortsman et al. 2023, Figure 1], unless the network was set up so that its intermediate results stay small [Wortsman et al. 2023, Section 2.3 Float8 training by reducing feature magnitude]. FP8 was only simulated there (Wortsman et al. 2023).

The sums inside each product, the update of the weights, and a master copy of the weights remain in longer numbers. Otherwise, a small correction would be lost in rounding.

The formats, the scales for blocks, and even shorter numbers are treated in the lecture `f3-4-low-precision-kernels` of the series on frontier systems.

**To remember.** If you train with 8 bits, watch the largest values, and use scales for rows or blocks if a single scale is not stable. A run that is stable for 200 steps can still fail later.

Changes to the network that make a step faster

This box collects what the makers of ViT-22B, a Vision Transformer with 22 billion weights, changed in the network for the sake of speed (Dehghani et al. 2023a). It was trained with labels, on TPUs, which are Google’s processors for networks.

- **Attention and layer side by side.** In an ordinary block, the attention comes first, and the layer after it uses its result. In ViT-22B, both start from the same input, so their products can be joined into fewer and larger ones. The authors do not measure the gain in their own model. They cite the language model PaLM, whose training became 15% faster [Dehghani et al. 2023a, Section 2 Model Architecture, ‘Parallel layers’].
- **Fewer additive constants and a simpler normalisation.** Some constants were left out, and the normalisation no longer subtracts the mean. Together this raised the used share by 3%, without a loss of quality [Dehghani et al. 2023a, Section 2 Model Architecture, ‘Omitting biases on QKV projections and LayerNorms’].
- **Exchange during the calculation.** With this and further measures, the training reached a used share of 54.9% [Dehghani et al. 2023a, Section 3 Training Infrastructure and Efficiency, ‘Parameter sharding’]. A smaller model of the same group reached 44.0% on the same machines.

**To remember.** A changed network no longer fits the weights of an open encoder. For a small team, the possibility to continue from finished weights (see Lecture 2 §2) is worth more than 3 or 15% of the time.

### What fills the memory

Each GPU has a limited memory, 40 or 80 GB on an A100. If a run does not fit, the batch has to become smaller, or intermediate results have to be calculated twice. Methods that save memory are therefore often presented together with methods that save time. Two kinds of content should be kept apart.

- **The weights and what belongs to them.** The common optimiser needs 16 bytes for each weight [Peng et al. 2023, Section 2.2 FP8 Optimizer]: the weight itself, its gradient, and two running averages. This does not depend on the number of images.
- **The intermediate results.** The backward pass needs the results of every layer for every token. They grow with the number of images on each GPU.

For the encoder ViT-B/16 of the group, the first kind takes 1.4 GB. The second takes about 7.5 GB on each GPU with 4,096 images in a step, by our rough count, and the decoder of MAE, which sees all tokens, adds about 13 GB. For MAE, everything fits into 40 GB. For a network with billions of weights, the order is reversed.

> **Calculation.** Memory for one step of the encoder, rough: 4,096 images × 50 tokens = 204,800 tokens; 16 lists of 768 numbers in each of 12 layers, 2 bytes for each number; 204,800 × 16 × 768 × 12 × 2 = 60 GB, or 7.5 GB on each of eight GPUs; Decoder: 4,096 images × 197 tokens × 16 × 512 numbers × 8 layers × 2 bytes = 106 GB, or 13 GB on each GPU; Weights with optimiser: 86.6 million × 16 bytes = 1.4 GB

This explains why the savings of the earlier lectures also save memory. Fewer tokens mean fewer intermediate results. For the main run of the group, this decides whether it fits. The DINO type keeps the results of ten views for each photograph. With a ViT-B and only 128 images on each GPU, such a recipe needed 33.5 GB [Zhang et al. 2025, Section 4.8 Extending to ViT-B and ImageNet-1K: Balancing Efficiency and Robustness] on ImageNet-1K, and 9.5 GB in the phase with small images. In the last phase, with images of full size, the 33.5 GB return. On an A100 with 40 GB, the group is therefore limited to about 128 images on each GPU, or 1,024 in a step, and it has to choose this number for the last phase.

Methods that reduce the memory of the optimiser

This box names methods for networks whose weights fill the memory. None of the experiments in it was made with images alone.

- **Fewer bytes for each number.** One program for language models stored weights, gradients, and averages in 8 and 16 bits and needed 6 instead of 16 bytes [Peng et al. 2023, Section 2.2 FP8 Optimizer]. For 6.7 billion weights, the size of the largest DINOv3, this is 40 instead of 107 GB.
- **A smaller copy of the gradient.** GaLore keeps the averages only for a compressed form of the gradient. The memory of the optimiser falls by up to 65.5% [Zhao et al. 2024, Abstract]. Its steps are slower: in one test, the authors state an additional cost of 17% [Zhao et al. 2024, Section 5.5 Measurement of Memory and Throughput] in time, compared with Adam with numbers of 8 bits.
- **One average instead of two.** Muon (§5) keeps one running average where AdamW keeps two [Liu et al. 2025, Section 2.3 Distributed Muon, ‘Analysis’].

**To remember.** Before you use one of these methods, compare the memory of the weights with that of the intermediate results. If the second is larger, reduce the images on each GPU or the tokens.

**To remember.** For a ViT-B on older GPUs, neither 8-bit numbers nor memory methods are the place to begin. Check the data sheet first, and read every published gain together with the batch sizes that were compared.

## 5. Fewer steps with another optimiser

**In short.** The optimiser decides how the weights change in each step. Muon, a newer one, needs fewer steps than the common AdamW, and each of its steps takes longer. In language models, a first report of half the work shrank to a factor of 1.1 to 1.4 once AdamW was tuned with equal care. For MAE, one study found encoders that were 1.4 to 2.4 points better after the same number of epochs. It did not compare them after the same time. For the group, Muon is a possible trial and no part of the plan.

The measures of §3 and §4 make a step shorter. A better optimiser leaves the network and the images as they are and tries to reach the same result with fewer steps. It therefore belongs to the number of images processed, the first factor of the product. Its costs, however, lie inside the step.

### What an optimiser does

After the backward pass, each weight has a gradient. It says in which direction the error would fall if this weight changed a little. The optimiser turns the gradient into the actual change. The simplest one would follow the gradient with a fixed step size. The usual one, AdamW, keeps two running averages for each weight, one of the gradient and one of its square. It divides the first by the root of the second, so that weights with small gradients move about as far as weights with large ones.

AdamW treats each weight on its own. But the weights of a layer form a table that acts as a whole. *Muon* looks at the change of the whole table and evens it out, so that directions with a small change count as much as those with a large one. This needs several additional products of large tables in each step.

A little more about Muon

This box adds what is needed to judge a published result, without the mathematics.

A table of weights turns one list of numbers into another. A change of the table acts strongly on some directions of the input and weakly on others. The author of Muon observed that the changes made by ordinary optimisers are dominated by a few directions [Jordan 2024 (Muon blog post), Why is it good to orthogonalize the update?]. Muon replaces the change by a nearby one that acts equally on all of them. It does this with a short sequence of table products, which a GPU calculates quickly.

Three consequences matter in practice.

- **The additional time depends on the batch.** The products are needed once for each step, however many images it contains. With many images in a step, they hardly count. With few tokens, as in MAE with a small batch, they count more.
- **Not all weights are treated in this way.** Single lists of weights and the first and last layer stay with AdamW [Jordan 2024 (Muon blog post), Pytorch code].
- **The settings of AdamW can be taken over only with a correction.** Large runs with language models needed a decay of the weights and an adjusted size of the change [Liu et al. 2025, Abstract].

The calculation behind it, and the experience from large runs, stand in the lecture `f3-6-training-step` of the series on frontier systems.

**To remember.** Compare the time of a step with both optimisers at your own batch size. The published additional time holds for the batch and the network of the source.

### What was measured in language models

The history of Muon shows how a gain depends on its baseline. A first large study reported that language models trained with Muon needed about half of the work [Liu et al. 2025, Abstract] of those trained with AdamW. A second study then compared ten optimisers and tuned each of them with the same care (Wen et al. 2025). The best ones were still ahead, but the gain was at most 1.4 for small models and fell to about 1.1 for models with 1.2 billion weights [Wen et al. 2025, Section 1 Introduction]. Many reports of a factor of 2, the authors write, simply reflect a weak baseline [Wen et al. 2025, Section 1 Introduction]. The gain here means training text saved until the same error is reached, not time.

The study adds a warning about short trials. If two optimisers are compared before the end of the training, their order can still change [Wen et al. 2025, Abstract], because the step size is lowered towards the end.

**To remember.** A new optimiser has to be compared with an old one that was tuned with the same effort. Ask how many settings of each were tried before you believe a factor.

### What was measured with images

For Vision Transformers, a study compared Muon with AdamW in detail (Southworth et al. 2026). Most of its experiments trained a ViT-B/16 with labels, on ImageNet-100 and on Pl@ntNet-300K, a collection of plants. Muon was ahead in all settings [Southworth et al. 2026, Section 3 Muon benefits from mixing, smoothing, and augmentation]. The authors add that they tuned AdamW only moderately and that other settings might improve it [Southworth et al. 2026, Section 7 Conclusions and limitations]. The distance depended strongly on how the images were changed at random during the training. On the plants, among which are many rare species, it was between 4.67 [Southworth et al. 2026, Section 3 Muon benefits from mixing, smoothing, and augmentation] and 21.40 points [Southworth et al. 2026, Section 3 Muon benefits from mixing, smoothing, and augmentation], averaged over the species.

One experiment concerns this series directly. The authors trained MAE on ImageNet-1K and exchanged only the optimiser. All settings, including the step size, stayed those of AdamW [Southworth et al. 2026, Section 6 Beyond image classification].

| Network, epochs                                                 |                        Linear test, AdamW | Linear test, Muon | Difference |
|:----------------------------------------------------------------|------------------------------------------:|------------------:|-----------:|
| ViT-B, 500 [Southworth et al. 2026, E.2 Implementation Details] | 60.71% [Southworth et al. 2026, Table 10] |            62.06% |       1.35 |
| ViT-L, 400                                                      | 67.29% [Southworth et al. 2026, Table 10] |            69.65% |       2.36 |

Since Muon was not tuned, the authors regard this as a lower limit [Southworth et al. 2026, Section 6 Beyond image classification] of what it can bring. Two things are missing for our question. The number of runs is not stated, and the difference for ViT-B is only a little above the point below which Lecture 1 §2 calls single runs undecided. And the encoders were compared after equal epochs, not after equal time.

How much this matters can be estimated. In the same study, but in training with labels, one H100 processed 2,557 images per second with AdamW and 1,980 with Muon [Southworth et al. 2026, Table 3] on one collection, and 2,247 and 2,020 on another. If MAE were slowed down as much, AdamW could train 556 to 646 epochs in the time of 500 epochs of Muon. MAE would probably be slowed down more at the same batch size, because its step contains less other work. Whether the additional epochs would make up for 1.35 points was not tested.

> **Calculation.** Epochs of AdamW in the time of 500 epochs of Muon: Speed 1,980 ÷ 2,557 = 0.774: 500 ÷ 0.774 = 646; Speed 2,020 ÷ 2,247 = 0.899: 500 ÷ 0.899 = 556

A larger project also shows that Muon works for encoders of images. In a comparison of several kinds of training, the encoders, among them one of the DINO type, were all trained with Muon for the tables of weights and AdamW for the rest [Brown et al. 2026, Table 15]. It contains no comparison with AdamW alone.

**The group** calculates what a fair trial would cost. With MAE, two optimisers, three step sizes for each, and 30 epochs for each run, it needs 263 GPU-hours, a fifth of the week. The order after 30 epochs could still change by the end of a long run. The group leaves the optimiser as it is.

> **Calculation.** Trial of two optimisers with MAE: One run of 30 epochs: 30 × 1.46 = 44 GPU-hours; Two optimisers with three step sizes each: 6 × 43.8 = 263

Other optimisers, and the unit in which each was judged

This box shows that published gains of optimisers cannot be compared with each other, because each has its own unit.

| Optimiser                                         | Idea in one sentence                                                     | Reported result                                                                                                                                     | Unit             | Training                       |
|:--------------------------------------------------|:-------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------|:-------------------------------|
| SOAP (Vyas et al. 2024)                           | AdamW in a turned system of axes that suits the table of weights         | over 40% fewer steps, over 35% less time [Vyas et al. 2024, Abstract] than AdamW, with large batches                                                | steps, time      | language                       |
| Muon in a public benchmark (Kasimbeg et al. 2026) | see above                                                                | reached the target in 0.80 [Kasimbeg et al. 2026, Table 5] of the allowed time, a variant of AdamW (NAdamW) in 0.75 [Kasimbeg et al. 2026, Table 5] | time to a target | Vision Transformer with labels |
| Schedule-free AdamW (Defazio et al. 2024)         | an average of the weights replaces the planned lowering of the step size | needs no planned end [Defazio et al. 2024, Abstract]                                                                                                | none             | several                        |
| Cautious AdamW (Liang et al. 2024)                | leaves out changes that point against the present gradient               | a curve of the error over 50 epochs [Liang et al. 2024, E.5 Pretraining Masked Autoencoders (MAEs)]                                                 | error            | MAE                            |

In the second row, all tasks had to be solved with one setting, and each of the two optimisers had a second submission that missed the target. The third is useful if the length of a run is not known in advance.

**To remember.** Convert each result into time until a given quality before you compare two optimisers. If this is not possible with the published numbers, treat the method as untested for your purpose.

**To remember.** A saving in steps is worth only as much as remains after the longer steps are counted. Multiply the two, and count the trials for the step size as well.

## 6. Combined savings

**In short.** Factors may be multiplied if they belong to different quantities, such as the number of images and the work for each image, and if each one still holds when the other is applied. Inside a step, they cannot be multiplied. If its parts follow each other, two gains on the same part give less than their product, and two gains on different parts give more. Few combinations have been measured as a whole. In the clearest case, two measures together took 55 hours, and their product predicted 59. For self-supervised training on images, we found no study that adds the measures one by one.

Every lecture of the series ends with some factors. It is tempting to multiply them. This section shows when this is allowed, when it fails, and in which direction.

### Between images, work, and time

The computing time is a product by definition:

$$
\text{GPU-hours} \;=\; \text{images processed} \;\times\; \text{work for one image} \;\times\; \text{time for each unit of work} .
$$

If one measure halves the first factor and another one the second, the product falls to a quarter. The multiplication is correct under one condition: **each factor must still hold when the other measure is in place.** This condition is what usually fails.

- **The third factor reacts to the second.** If the work for each image falls, the GPU is busy for a shorter time, and loading and exchange weigh more. The time for each unit of work rises. In Lecture 3 §6, the time therefore often fell by less than the work.
- **Two measures can remove the same thing.** Near-copies are probably also the images with a small error, which random skipping leaves out (see Lecture 5 §8). Small images and hidden patches both remove detail. After the first, less is left for the second.
- **The quality reacts to both.** Each measure was tested on an otherwise complete recipe. A network that sees fewer images, with fewer patches in each, may need more passes, and the first factor rises again.

**To remember.** Before you multiply two factors, name the quantity that each of them lowers, and ask whether the second was measured in a run that already contained the first. If not, the product is a guess.

### Inside a step

We return to the step of §2, with 55 ms for the products of tables, 15 for attention, 20 for the exchange, and 10 for the rest. Leaving out three quarters of the tokens made it 2.24 times as fast.

**A second gain on the same part.** Now the products are also calculated 1.8 times as fast, for example with 8 bits. On the original step, this alone would bring a factor of 1.32. After the tokens were left out, the products take only 14 of 45 ms, and the same measure brings 1.16. Both together give 2.59, less than the 2.96 of the multiplication.

> **Calculation.** Two gains on the same part: 8 bits alone: 55 ÷ 1.8 + 45 = 75.6 ms, a factor of 1.32; Both: 55 ÷ 4 ÷ 1.8 + 0.94 + 30 = 38.6 ms, a factor of 2.59; Product of the single factors: 2.24 × 1.32 = 2.96; The second gain after the first: 44.7 ÷ 38.6 = 1.16

**A second gain on another part.** Suppose instead that a much faster connection between the GPUs makes the time of the exchange negligible. On the original step, this saves 20 of 100 ms, a factor of 1.25. After the tokens were left out, it saves the same 20 ms, but of a step of only 45. Both together give 4.05, *more* than the 2.80 of the multiplication.

> **Calculation.** Two gains on different parts: No time for the exchange, alone: 100 − 20 = 80 ms, a factor of 1.25; With a quarter of the tokens: 44.7 − 20 = 24.7 ms, a factor of 4.05; Product of the single factors: 2.24 × 1.25 = 2.80

So the common warning that gains shrink when they are combined is only half of the truth. A measure on a part that has already become short is worth less than its published factor. A measure on a part that has remained long is worth more. Figure 2 shows both. If a measure acts on several parts, the result can lie on either side of the product.

**Figure 2.** Two gains on the same part of a step give less than the product of their factors, and two gains on different parts give more. Each bar is one step, divided into its parts. The figure opens with fewer tokens and faster products, which act on the same part: 2.59 times as fast together, while the product of the factors is 2.96. *Try:* replace the faster products by the exchange without time. The two now give 4.05, and the product is 2.80. *Simplified:* the shares of the parts are assumed. Loading is left out, and the parts follow each other without overlap.

The safe way is to calculate with milliseconds and not with factors. Write down the parts of the step, change the parts that a measure touches, and add up.

> **Calculation.** All three: 55 ÷ 4 ÷ 1.8 + 0.94 + 10 = 18.6 ms, a factor of 5.4; Product of the single factors: 3.7

**Stages that overlap.** Here, the effect is stronger. In the example of §1, with 160 ms for loading and 100 ms on the GPU, half the work brings nothing alone. Loading in 80 ms brings a factor of 1.6 alone, and both together bring 2.0. A measure that seems useless in a trial can thus become valuable after another one.

> **Calculation.** Two gains on overlapping stages: Half the work alone: the step still takes 160 ms, a factor of 1.0; Loading in 80 ms alone: the step takes 100 ms, a factor of 1.6; Both: the larger of 80 and 50 ms, 160 ÷ 80 = 2.0

**To remember.** After each measure, the shares are different, and another part may be the largest. Measure the step again, and choose the measure that saves the most milliseconds of the step as it is now.

### What has been measured as a whole

**Two measures and their combination.** The makers of OpenVision 2 trained an encoder of the size ViT-L/14 with images and captions (Liu et al. 2026). The network reads an image and has to write its caption. They tested two measures, small images first (see Lecture 3 §3) and the removal of about two thirds of the image tokens before the part that writes the text. All four possible runs were timed on the same TPU machine:

|                            |                                    All image tokens for the text part |                                                 About a third of them |
|:---------------------------|----------------------------------------------------------------------:|----------------------------------------------------------------------:|
| Full image size throughout | 217 hours [Liu et al. 2026, 3.3. Training Efficiency and Scalability] | 190 hours [Liu et al. 2026, 3.3. Training Efficiency and Scalability] |
| Small images first         |  67 hours [Liu et al. 2026, 3.3. Training Efficiency and Scalability] |  55 hours [Liu et al. 2026, 3.3. Training Efficiency and Scalability] |

The single factors are 1.14 and 3.24. Their product would give 59 hours, and 55 were measured. The multiplication was thus slightly too cautious. Leaving out tokens saved 12% of the time with large images and 18% with small images first. A possible reason is the one from the example: once the image part had become cheap, the part that writes the text had a larger share. This is our reading, and the authors only say that the two measures reinforce each other.

> **Calculation.** Two measures in OpenVision 2: Fewer image tokens for the text part: 217 ÷ 190 = 1.142; Small images first: 217 ÷ 67 = 3.239; Product: 1.142 × 3.239 = 3.70, so 217 ÷ 3.70 = 59 hours; Measured together: 217 ÷ 55 = 3.95

> **Calculation.** Hours saved by leaving out image tokens: With large images: 217 − 190 = 27 hours, 12%; With small images first: 67 − 55 = 12 hours, 18%

The table is a hint and no proof. The difference is only four hours. Another table of the paper gives 57 hours [Liu et al. 2026, 3.3. Training Efficiency and Scalability] for the network with both measures, but it names a larger machine [Liu et al. 2026, 3.1. Training Details], so the two values cannot be compared directly. Each time was apparently measured once, and no quality is reported for the four runs. The run without both measures is CapPa, an older recipe [Liu et al. 2026, 3.3. Training Efficiency and Scalability] (see Lecture 4 §7). The table does not say whether it differs in anything else. Elsewhere, the paper states that CapPa brings the image into the text part in another way [Liu et al. 2026, 2.2. OpenVision 2: What are the CHANGES?]. The two measures are also no pure case of different parts. The hours saved by leaving out tokens fell from 27 to 12, so small images probably shortened the text part as well.

**A chain of measures.** For a model that controls robots, the authors of LoongForge-Embodied improved the program step by step and measured the speed after each step, on eight GPUs (Team 2026). It rose from 6.49 to 16.75 examples per second on each GPU [Team 2026, A.5 FastWAM, ‘Incremental acceleration’], a factor of 2.58 over the official program at 16 examples on each GPU, in five steps with factors of 1.48, 1.13, 1.10, 1.18, and 1.20. Such a chain may be multiplied, because every factor was measured on top of all earlier ones. In another order, the single factors would have been different. The authors warn against the other kind of calculation. Of gains that were not measured together, they write that they cannot be multiplied or added [Team 2026, A.8 Cosmos 3, ‘Optimization analysis’].

> **Calculation.** The chain of FastWAM: 9.61 ÷ 6.49 = 1.48; 10.82 ÷ 9.61 = 1.13; 11.85 ÷ 10.82 = 1.10; 13.98 ÷ 11.85 = 1.18; 16.75 ÷ 13.98 = 1.20; Together: 16.75 ÷ 6.49 = 2.58

**A complete program for self-supervised training.** The makers of DINOv2 state that their program runs about twice as fast as the one for iBOT, on the same hardware, and with a third of the memory [Oquab et al. 2023, Section 5 Efficient implementation]. This is the only such statement for a recipe of the DINO type that we found. The passage does not name the network or the batch size. The statement covers several changes at once. One of them skips calculations whose results the older program computed and then discarded [Oquab et al. 2023, Section 5 Efficient implementation, ‘Efficient stochastic depth’], so a part of the gain is less work and not a faster program. How much each change contributes is not reported.

What we did not find is a study that takes one self-supervised recipe for images, adds two or three measures of this series one at a time, and reports hours and quality for every combination.

**To remember.** Trust a combined factor only if the combination itself was run. Two single factors from two papers tell you which measures to try, and not how many hours you will need.

A product of factors for which we found no source

This box shows why large combined factors should not be used, with a chain of numbers for which we know no published source.

The chain multiplies five factors: 2.5 for growing image sizes, 2.5 for fewer tokens, 1.4 for fewer images, 1.3 for a better optimiser, and 1.25 for 8-bit numbers. The product is 14.2. A deduction without a reason would turn it into 4 to 8 times, and a gain of 10 to 39 times is sometimes added for new objectives. We found no publication that measured any of these totals. Four errors can be named.

- **Different units.** The factors are gains in work, in passes, in training steps, and in time.
- **The same part twice.** Image size, tokens, and 8-bit numbers all shorten the same products of tables. This is the case of §6 in which the product is too large.
- **Different baselines.** The factors come from training with captions, language models, and MAE. MAE already leaves out three quarters of the patches, so a factor for fewer tokens cannot be applied to it again.
- **No common quality.** Nobody has checked whether a network trained with all five is still as good.

The figure of 39 is the ratio of two costs for different networks and collections (see Lecture 3 §3).

**To remember.** If a total factor has no source, take it apart. Ask for each part what was measured, in which unit, and against which baseline.

## 7. The order of decisions and the week of the group

**In short.** The measures differ in what they cost to test and in what they can save. First come decisions that cost nothing, then short measurements, then changes that lower the work, and last changes of the program. The proposals of all lectures add up to about 1,730 GPU-hours for the group, 390 more than the week has. Three of them leave the plan: the comparison run, the test of near-copies, and the separate trial of two recipes. What remains takes about 1,010 hours and fits. The plan changes in two cases, if the training is slower than assumed, or if the encoder will be fine-tuned.

### An order for the decisions

The order follows from two ideas of the preceding sections. A gain is worth as much as the share of its part, so the largest quantities come first. And each measure changes the shares, so a measure is chosen only when those before it are fixed.

1.  **Is a run needed?** Test open encoders unchanged, then try to improve the best ones cheaply, and look for the reason if they fail (see Lecture 2 §7). This can save the whole run.
2.  **How long must the run be?** A shorter run on all images costs nothing to set up. Every other measure has to beat it (see Lecture 5 §1).
3.  **Which part is the slowest?** Make the three measurements of §1. If loading limits the run, repair it now, because all later savings of work would be lost (§3).
4.  **How can the work for each image fall?** Choose the recipe by the later use of the encoder, and one measure on tokens or image size (Lectures 3 and 4). Measure the speed again afterwards.
5.  **How can each operation become faster?** Use what the GPU supports without a risk for the quality, such as good programs for the attention. 8-bit numbers come next, if the GPU has them (§4).
6.  **Another optimiser** comes last, because it needs the most trials (§5).

**To remember.** Decide first what costs nothing and can save everything. Leave to the end what needs many trials and saves a tenth.

### All proposals at once

The group will use its encoder with fixed weights and few labels. Its main run is therefore the DINO type with small images first, as in Lectures 3 and 4. The table collects what the lectures propose for the week, with all training at a used share of 35%. The photographs from the cameras of the tests stay out of every training (see Lecture 2 §7), but the hours count all 10 million.

| Item                                                                                                             | From                      | GPU-hours |
|:-----------------------------------------------------------------------------------------------------------------|:--------------------------|----------:|
| Open encoders: 5 for the test without changes, 5 for cheap improvements by continued training and by fine-tuning | Lecture 2 §7              |        10 |
| Measurement of the speed                                                                                         | §1 here, and Lecture 2 §7 |        10 |
| Embedding and grouping of all photographs                                                                        | Lecture 5 §1              |       3.4 |
| Test of near-copies, nine short MAE runs                                                                         | Lecture 5 §2              |       197 |
| Trial of two recipes, ten epochs each                                                                            | Lecture 4 §8              |       192 |
| Two main runs, 70 epochs with and 54 without small images                                                        | Lecture 3 §7              |     1,187 |
| Reserve, a tenth of the week                                                                                     | our choice                |       134 |
| **Sum**                                                                                                          |                           | **1,734** |

The week has 1,344 GPU-hours, so 390 are too many. The sums here and below are formed with unrounded hours and can differ by 1 from the sum of the entries. The reserve covers a computer that fails, a run that has to be restarted, and the final tests.

> **Calculation.** Everything the lectures proposed, with the DINO type: 20 + 3.4 + 197.2 + 192 + 1,187 + 134.4 = 1,734; 1,734 − 1,344 = 390 too many

Figure 3 shows the list beside the length of the week.

**Figure 3.** The proposals of all lectures do not fit into one week, and the speed of the training decides how much does. Each bar begins where the one above it ends, and the last one shows the sum. The figure opens with the complete list at a used share of 35%, which is 390 GPU-hours longer than the week. *Try:* choose the shortened plan, and then lower the used share. At 26%, the plan just fits, and at 20% it is far too long. *Simplified:* the used share is the one measured with the ordinary recipe, and the hours of all training runs change in inverse proportion to it. The tests of open encoders, the measurement, and the reserve stay as they are.

**To remember.** Add up all proposals, with a reserve, before you start the first one. Each of them can be sensible, and the sum can still be impossible.

### What leaves the plan

The main run is planned with 850 GPU-hours, but it may need about 1,000, by the smallest saving that the study behind it reports (see Lecture 3 §3). The plan has to fit in both cases. The group removes one proposal after the other, beginning with the one whose result would change its decisions least.

| Order | What leaves                             | Reason                                                                              | Sum with a main run of 850 | Sum with 1,000 |
|:------|:----------------------------------------|:------------------------------------------------------------------------------------|---------------------------:|---------------:|
| 1     | the comparison run without small images | It takes almost half of the week and does not improve the encoder that will be used |                      1,397 |          1,547 |
| 2     | the test of near-copies                 | It was planned with MAE, and its result need not hold for the DINO type             |                      1,200 |          1,350 |
| 3     | the separate trial of two recipes       | The first ten epochs of the main run can serve as the trial                         |                      1,008 |          1,158 |

Only the last row stays below 1,344 in both columns. The second row misses by only 6 hours, less than the uncertainty of the estimates. The third omission therefore rests mainly on its own reason: the main run contains the trial at no additional cost.

> **Calculation.** The three cuts, main run of 850 GPU-hours: One main run of 100 epochs: 20 + 3.4 + 197.2 + 192 + 850 + 134.4 = 1,397, or 53 too many; Without the test of near-copies: 1,397 − 197 = 1,200; Without a separate trial: 1,200 − 192 = 1,008

> **Calculation.** The three cuts, main run of 1,000 GPU-hours: 150 more in each row; 1,397 + 150 = 1,547; 1,200 + 150 = 1,350, still 6 too many; 1,008 + 150 = 1,158

Each omission has a price.

1.  **Without the comparison run,** the group will not know what the small images cost in quality. It can only compare its encoder with the open ones, which is the comparison that matters for its task.
2.  **Without the test of near-copies,** it uses the free alternative, a shorter run on all photographs, if hours are missing. The embeddings are still computed, because they show the share of near-copies and help to prevent that pictures of the same scene stand in the training and in the test.
3.  **Without the separate trial,** it no longer sees both recipes side by side. After ten epochs, it checks whether the outputs keep their variety and whether the test with a few labels improves. If so, the run continues, and the trial has cost nothing. If not, the group changes to the recipe with a condition on the spread, which still fits into the week.

The test of near-copies: could it pay after all?

This box compares the cost of the test with the most that it could save, if half of the photographs were superfluous.

- **For the DINO type,** half of the photographs could save up to 425 GPU-hours, twice the cost of the test. But a test that answers the question for this recipe would have to use the recipe. Nine such runs would take about 1,150 hours, far more than they could save and than the plan has left. [Calculation: The test of near-copies for the DINO type: Largest saving: 850 ÷ 2 = 425 GPU-hours; Nine runs of 15 epochs with small images first: 135 × 8.5 = 1,148 GPU-hours; With the ordinary recipe: 135 × 10.97 = 1,481 GPU-hours]
- **For MAE,** the test answers the right question, with nine runs for 197 GPU-hours. It could save at most 219, so almost nothing is gained in a single run. [Calculation: What the test of near-copies can bring for MAE: Largest saving, if half of the photographs leave: 438.1 ÷ 2 = 219.1 GPU-hours; Test with preparation: 197.15 + 3.39 = 200.5; 219.06 − 200.55 = 18.5] It would pay if several runs followed.

**To remember.** A test must be made with the recipe that will be trained, and its cost must be compared with the most it can save. The larger the number of later runs, the more a test may cost.

The first ten epochs as the trial: what is lost, and until when the recipe can be changed

This box calculates what a failed main run costs the group.

- **A failure after ten epochs** costs about 77 GPU-hours. The other recipe needs 823 for 100 epochs, and the plan still fits. [Calculation: Change of the recipe after ten epochs: One epoch with small images: (850 − 25 × 10.97) ÷ 75 = 7.7 GPU-hours; Lost: 10 × 7.7 = 77 GPU-hours; New run of 100 epochs: 823, so 1,008 − 850 + 77 + 823 = 1,058]
- **A later failure** is possible, so the group repeats both checks during the run (see Lecture 4 §8). Until about epoch 47, a complete run of the other recipe would still fit beside the reserve. If 100 epochs need 1,000 hours, the limit is about epoch 37. After that, or if both recipes are clearly slower than planned, only a shorter one would fit. Lecture 4 §8 arrives at about epoch 40, because it counts the separate trial, but neither the tests nor a reserve. [Calculation: Latest change of the recipe: Room for training: 336 + 850 = 1,186 GPU-hours; 1,186 − 823 = 363; 363 ÷ 7.7 = 47 epochs; If 100 epochs need 1,000 hours: (1,000 − 274) ÷ 75 = 9.7 GPU-hours for one epoch, 363 ÷ 9.7 = 37 epochs]
- **What the checks cannot see** is a mediocre training. The test with labels improves in almost every run that does not collapse.

**To remember.** A check during the main run finds a failure and does not choose the better recipe. For a choice, both have to be trained.

A run of 93 epochs in place of the second and the third omission

After the comparison run has left, only 53 GPU-hours are too many. A main run of 93 epochs would remove them as well, and both tests could stay. This is the cheap alternative that every other measure has to beat. The group decides against it, because this plan has no room. If 100 epochs need 1,000 hours and not 850, the 93 epochs would use up the whole reserve.

> **Calculation.** Length of the main run if both tests stay: 1,344 − 20 − 3.4 − 197.2 − 192 − 134.4 = 797 GPU-hours; 797 ÷ 8.5 = 93 epochs; If 100 epochs need 1,000 hours: 93 × 10 = 930, against 797 + 134 = 931 with the reserve

**To remember.** A plan that fits exactly fits only if every estimate in it is right.

**To remember.** Remove first what would not change your decisions, such as a test with another recipe than the one that will be trained.

### The plan that fits

| Item of the shortened plan                                                      | GPU-hours |
|:--------------------------------------------------------------------------------|----------:|
| Open encoders, unchanged and with cheap improvements                            |        10 |
| Measurement of the speed                                                        |        10 |
| Embedding and grouping                                                          |       3.4 |
| Main run, DINO type with small images first, 100 epochs, with a check after ten |       850 |
| Reserve                                                                         |       134 |
| **Sum**                                                                         | **1,008** |

336 hours remain besides the reserve. They cover a main run that needs 1,000 hours, or a change of the recipe. If the measurement shows a clearly better speed, they are used for more epochs.

> **Calculation.** Hours left in the shortened plan: 1,344 − 1,008 = 336, besides the reserve

Three things never leave the list: the test of open encoders, because it can make everything else unnecessary, the measurement of the speed, because all other hours depend on it, and the reserve.

**To remember.** A good plan for one week contains one long run, the tests that can make it unnecessary, one early check, and a reserve.

### What changes the plan

**The training is slower than assumed.** Before the main run starts, the group measures the speed of both phases and calculates the hours of 75 epochs with small images and 25 with full size. The plan fits if they take less than about 1,185 GPU-hours. Measured with the ordinary recipe, on images of full size only, this corresponds to a used share of slightly more than 25%.

> **Calculation.** Least used share at which the shortened plan fits: Hours that depend on it: 3.4 + 850 = 853; Room for them: 1,344 − 20 − 134 = 1,190; 35% × 853 ÷ 1,190 = 25.1%

If the run would take longer, the group first looks for the cause with the measurements of §1, since slow loading can be repaired (§3). If the speed stays low, it trains fewer epochs. At an assumed share of 22% with the ordinary recipe, about 87 epochs would fit, and at 13% about 51. Both shares are assumed here, to show how the plan reacts. Of the measured ones in Lecture 1 §4, the 33% of an MAE run on A100 GPUs would leave the plan intact. The 9% to 16% of four recipes belong to H100 GPUs and cannot be carried over to an A100, but they show that low shares occur.

> **Calculation.** Epochs that fit at a lower share: At 22%: 1,190 − 5.4 = 1,184 GPU-hours, ÷ (8.5 × 35 ÷ 22) = 87; At 13%: 1,190 − 9.1 = 1,180 GPU-hours, ÷ (8.5 × 35 ÷ 13) = 51

Why a low share in the phase with small images is no alarm

The 850 GPU-hours already assume that small images save less time than work. The ordinary recipe is planned at 35%. The work then falls by a factor of 2.3 and the time only by 1.29, so the same plan corresponds to a share of 20% on average, and of 13% in the phase with small images. A group that measures 13% in this phase is on schedule. If it compared this number with the 25% above, it would give up a plan that fits. This is why the decision is made with hours.

> **Calculation.** Used share that the plan of 850 GPU-hours contains: Whole run: 1 billion images × 190 GFLOP ÷ (850 × 3,600 s × 312 TFLOP/s) = 20%; Phase with small images: 750 million × 110 GFLOP ÷ (576 × 3,600 s × 312 TFLOP/s) = 13%

**To remember.** A used share belongs to one recipe and one image size. To see whether a plan fits, compare hours.

**The encoder will be fine-tuned.** Then MAE is the cheaper choice (see Lecture 2 §7). In the linear test, which resembles the use with few labels, it was ten points behind DINO, and after fine-tuning it was level (see Lecture 1 §2). The group can test its own case with published encoders of both kinds.

With MAE, the trial of two recipes has no purpose, since neither of them is MAE. The test of near-copies fits into the week, and it now concerns the recipe that will be trained. The list has 793 GPU-hours. The remaining 551 are enough for a second run, and with two runs the test can also pay. Without the test and the second run, MAE with 300 epochs would fit at an assumed share of 13% without any room, and not at 10%.

> **Calculation.** The list with MAE as the main run: 20 + 3.4 + 197.2 + 438.1 + 134.4 = 793; Left: 1,344 − 793 = 551, and a second run needs 438

> **Calculation.** MAE as the only run at a lower share: At 13%: 20 + 134.4 + (3.4 + 438.1) × 35 ÷ 13 = 1,343, just below 1,344; At 10%: 20 + 134.4 + (3.4 + 438.1) × 35 ÷ 10 = 1,700

**To remember.** Write beside each plan the lowest speed at which it still fits, and measure this speed before the long run starts.

## 8. What a cheap run hides

**In short.** A cheap run can look as good as an expensive one because the loss was not measured, or because it was too small to see. Small losses of several measures add up. Short trials can choose the wrong winner. And some costs do not appear in the hours of the run, such as the training of a teacher or the trials of others. A report on a cheap run should therefore state what was compared, on which tests, and how often.

The series has asked of every measure whether its quality was compared at equal cost. When measures are combined, four kinds of loss can stay hidden.

**Losses below the limit of what one can see.** In this series, a difference below about one point between single runs counts as undecided. Suppose that a group combines five measures, and that each costs 0.3 points. No single test would show it. Together they cost 1.5 points, if they add up. In the study of loading in §3, compact files cost 0.10 points against ordinary ones, stronger compression another 0.13, and small images first, tested with the compact files, 0.18 [Wu et al. 2024, Table 10], each apparently in single runs. None of these is a finding. The sum should be watched all the same.

> **Calculation.** Small losses in a sum: Five measures with 0.3 points each: 5 × 0.3 = 1.5 points

> **Calculation.** Losses in the study of loading: Compact files: 82.75 − 82.65 = 0.10 points; Stronger compression in addition: 82.65 − 82.52 = 0.13 points; Small images first: 82.64 − 82.46 = 0.18 points

**Losses in a test that was not made.** Accuracy on ImageNet says little about small objects or about the position of things in an image. A network can keep the first and lose the second. In Lecture 3 §3, small images first cost 1.6 points in one test and nothing in another. The measures that remove detail, which are small images, hidden patches, and small files, should be tested where detail counts.

**The group** tests its encoder on labelled photographs in three groups, by the size of the animal. If the small animals are recognised worse than with the best open encoder, the saved hours were saved in the wrong place.

**Losses that appear only at the end.** Trials are short to be cheap. But the order of two methods can change during the training (§5). A run with 8-bit numbers can be stable for 200 steps, which is what was checked in §2, and fail later. A recipe can lose the variety of its outputs only after many epochs (see Lecture 4 §2). A trial can exclude what fails early. It cannot prove that the winner stays the winner.

**Costs that somebody else has paid.** Distillation is cheap because the teacher was expensive (see Lecture 2 §3). Generated images are cheap because the generator exists (see Lecture 5 §6). And a recipe that works at once does so because others have tuned it. In the two projects of Lecture 1 §6, the final run was less than 1% of the whole computing time. None of this makes a saving false. It says for whom it holds.

**To remember.** Keep one number free of all savings: the result of the best open encoder on your own test. A cheap run that does not beat it has not saved anything, however few hours it took.

## 9. Summary

**In short.** A gain in one part helps in proportion to its share. Inside a step, loading and calculation overlap, and the slower one counts, while the parts of the calculation add up. Between measures, factors may be multiplied only if each still holds when the others are in place. Published combinations are rare. For a small group, the order of decisions matters more than any single factor: first the open encoders, then the length of the run, then a measurement of the speed, and only then methods.

- **The step.** Reading, decoding, and preparing the images run beside the GPU. If they are slower, the GPU waits, and a cheaper network saves no time.
- **The share.** Selected products became 2.24 times as fast and the training 1.13 times, which fits a share of about a fifth. The untouched part sets a limit that no factor exceeds.
- **Loading.** MAE on eight GPUs needs about 15,000 images per second. Ordinary files gave 4,400 in one measurement, and compact files 21,400. For an MAE run of the group, this decides between 1,506 and 438 GPU-hours.
- **8-bit numbers.** At equal batch size, whole training steps were 1.13 to about 1.4 times as fast. No such measurement exists for self-supervised training on images in the texts we read. The data sheet of the A100 lists no support for FP8.
- **The optimiser.** Against an AdamW tuned with equal care, the best optimisers needed 1.1 to 1.4 times less training text for the same error in language models. With MAE, Muon was ahead by 1.35 and 2.36 points after equal epochs. A comparison at equal time is missing.
- **Combinations.** On the same part, two gains give less than their product, and on different parts of a step that follow each other more. In the one table with all four runs of two measures, 3.95 was measured and 3.70 expected, from single timings.
- **The week.** All proposals need 1,734 of 1,344 GPU-hours. Without the comparison run, the test of near-copies, and the separate trial, the plan needs 1,008. It still fits if the main run takes 1,000 hours and not 850.

### The three questions of the series

Lecture 1 §6 asked three questions of every saving. At the end, each main measure of the series can be described by its answers.

| Measure                                          | Which factor falls?        | Which factor rises?                                            | Was the quality compared at equal cost?                                                                            |
|:-------------------------------------------------|:---------------------------|:---------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------|
| Open encoder, continued training (see Lecture 2) | images processed           | none for the user, the makers have paid                        | not needed, the own test decides                                                                                   |
| Fewer tokens, small images first (see Lecture 3) | work for one image         | time for each unit of work, in some cases the number of passes | rarely, mostly at equal epochs                                                                                     |
| Recipe without a moving teacher (see Lecture 4)  | work for one image         | the work for one image again, if large views are added         | at equal work with videos, never at equal GPU-hours                                                                |
| Removing or skipping images (see Lecture 5)      | images processed           | work of the choice                                             | for the choice of subjects at equal work. For removal in part against a random choice, never against a shorter run |
| Faster loading (§3)                              | time for each unit of work | storage, and one preparation of all files                      | nearly the same quality, one run for each size                                                                     |
| 8-bit numbers (§4)                               | time for each unit of work | care for stability                                             | after equal steps in language models and CLIP, not in self-supervised training on images                           |
| Another optimiser (§5)                           | images processed           | time for each step, number of trials                           | for MAE at equal epochs only                                                                                       |

The last column is the weakest one of the whole field. Most savings are well measured as savings. That nothing was lost is well measured only for a few.

### A table for decisions

| Your situation                                                    | Begin with                                                                                                                                     | Leave out                                              | Look at                    |
|:------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------|:---------------------------|
| A few GPUs, few labels, ordinary photographs                      | open encoders, unchanged, then fine-tuned with the labels                                                                                      | own pretraining, as long as these suffice              | Lecture 2 §7               |
| Unusual images, such as X-ray or satellite images                 | an encoder for this field, a general one, and one trained with labels, then continued training and fine-tuning                                 | training from random weights as the first step         | Lecture 2 §2 and §6        |
| An own run is needed, one week, one computer                      | measuring the speed, and compact files. Then MAE if the encoder will be fine-tuned, or the DINO type with small images first if it stays fixed | another optimiser, selection at every step             | §3 and §7, Lecture 4 §8    |
| The same, but a small or uneven collection and no time for tuning | a recipe with a condition on the spread                                                                                                        | the DINO type without a trial                          | Lecture 4 §8               |
| Many near-copies and several runs planned                         | removal of near-copies once, tested against chance and a shorter run                                                                           | judging images at every step                           | Lecture 5 §2               |
| Millions of images with good captions                             | training with captions, and small images first                                                                                                 | a separate stage without captions, unless it is tested | Lecture 4 §7, Lecture 3 §3 |
| Newer GPUs and a large network                                    | the measurements of §1, then a trial of FP8 at equal batch size, and improved exchange between the GPUs                                        | conclusions from single operations                     | §2 and §4                  |
| Several encoders of different size                                | one teacher, open if possible, and distillation                                                                                                | an own teacher for only one or two students            | Lecture 2 §3               |

**The group’s decision.** It first tests the open encoders and tries to improve the best ones. Meanwhile, its photographs are written in a moderate size into large files, and the embeddings are computed. If an open encoder reaches the goal, the week ends here with most of the hours unspent. If all fail for a reason that speaks for an own run, the group measures the speed of both phases of its recipe. If the main run takes less than about 1,185 GPU-hours, it starts the DINO type with small images first and looks at the outputs after ten epochs. At the end, it compares its encoder with the best open one, on photographs from cameras that neither has seen.

**To remember.** The cheapest run is the one that turns out not to be needed. The second cheapest is the one whose speed was measured before it was planned. Methods come after both.

## 10. Open questions

- **How do the savings combine in self-supervised training on images?** The missing experiment is easy to describe. It takes one recipe and two measures, for example small images first and random skipping, trains all four combinations, and reports hours, the parts of the step, and quality for each, with three runs. OpenVision 2 did this for the hours, with captions.
- **Where does the time of such a step go?** We found no published division of a step of MAE or of the DINO type into its parts. The shares in §2 and §6 are therefore assumed. The three measurements of §1 would already help if papers reported them.
- **Does the quality add up as well?** If two measures cost 0.3 points each, their combination may cost 0.6, less, or much more. In the texts we read, this was not tested for the measures of this series.
- **Is Muon better than AdamW at equal time for MAE and for the DINO type?** A fair comparison tunes both, trains to the end, and counts the longer steps. The authors of the MAE experiment name the test with DINO [Southworth et al. 2026, Section 7 Conclusions and limitations] as open work.
- **How much do 8-bit numbers bring for a Vision Transformer that learns from images alone?** DINOv3 was trained with them, and its report gives no gain in time.
- **How fast can ten views of each photograph be prepared?** The measurements of §3 are for one view of each image.

**To remember.** Several of these questions can be answered with timings of a few hundred steps. If you measure your own run, publish the parts of the step together with the total.

## 11. Check yourself

**Explain**

1.  A new method halves the work of the network, and the training takes as long as before. Give an explanation that does not doubt the method.
2.  Why can a measure be worth more after another one than alone? Give an example with the parts of a step.
3.  Why may a chain of factors be multiplied if each was measured on top of the ones before, and not if they come from different papers?

**Estimate**

4.  A part has 40% of the time of a step and becomes twice as fast. How much faster is the step? What is the limit?
5.  In a report, an operation became 2 times as fast and the whole training 1.2 times. Which share did the operation have, if nothing else changed?
6.  Your loading program delivers 3,000 images per second. You want to train for 200 epochs on 2 million images, and the GPUs could process 10,000 per second. How long does the run take, and how long would it take without waiting?
7.  A step takes 40 ms for products of tables, 20 ms for attention, and 40 ms for the exchange and the rest. You leave out three quarters of the tokens. How much faster is the step? Which part would you treat next, and what would remain if a faster connection saved 30 of the 40 ms?

**Diagnose**

8.  A paper reports that 8-bit numbers made a training 1.75 times as fast. The peak speed for 8 bits is twice as high. Which question do you ask first?
9.  A run on one GPU processes 1,900 images per second, and eight GPUs together process 5,000. With a batch that stays in the memory, eight GPUs process 14,500. What is the slowest stage?
10. A colleague multiplies a factor of 2.2 for small images, 1.33 for random skipping, and 1.35 for Muon, and announces a training that is four times as fast. Name three errors.

**Decide**

11. With the ordinary DINO type, the group measures a used share of 20%, with and without loading. What does it change?
12. You have a test that costs 60 GPU-hours. If it succeeds, it saves 25% of a run of 300 GPU-hours. You believe that it succeeds in half of the cases. Do you run it? What if five such runs follow?
13. An optimiser saves 30% of the steps, and each step takes 15% longer. Finding its step size needs four trials of a tenth of the run. Is it worth it for one run?

**Research**

14. Write the gain of two measures on parts with the shares $f_1$ and $f_2$, which do not overlap and become infinitely fast. Show that it is larger than the product of the single gains.

Answers

1.  The loading of the images may be the slowest stage. The GPU then only waits longer. The test is a measurement with a batch that is already in the memory of the GPU (§1).
2.  The first measure shortens the step, so the parts it does not touch get a larger share. In §6, the faster connection saved 20 of 100 ms alone and 20 of 45 ms after the tokens were left out (§6).
3.  In the chain, each factor already contains the effect of the earlier measures. Factors from different papers were measured on other baselines, whose shares were different (§6).
4.  1 ÷ (0.6 + 0.4 ÷ 2) = 1.25. The limit is 1 ÷ 0.6 = 1.67 (§2).
5.  (1 − 1 ÷ 1.2) ÷ (1 − 1 ÷ 2) = 0.167 ÷ 0.5 = 33% (§2).
6.  400 million images ÷ 3,000 per second = 133,333 s, or 37 hours. Without waiting, it would be 400 million ÷ 10,000 = 40,000 s, or 11 hours (§3).
7.  40 ÷ 4 + 20 ÷ 16 + 40 = 51.25 ms, so the step is 1.95 times as fast. The exchange and the rest are now the largest part. If 30 ms of them were saved, 21.25 ms would remain, and the step would be 4.7 times as fast as at the beginning (§6).
8.  Whether both runs processed the same number of examples at once. In the example of §4, the factor was 1.21 at equal micro-batch and 1.75 with one four times as large (§4).
9.  The loading. Without it, eight GPUs process 14,500 images per second, almost eight times as many as one, so the exchange is not the problem. With it, only 5,000 arrive (§1, §3).
10. For example: the 2.2 is work, and the measured time fell only by 1.3 to 1.6. The 1.35 for Muon are points of accuracy and no speedup. The baseline of small images is a recipe of the DINO type, and the baseline of random skipping is MAE. The quality of the combination was never tested (§6).
11. The loading is not the cause, so the program on the GPU or the exchange has to be examined, for example with a run on one GPU. If the share stays at 20%, the main run would take about 1,490 GPU-hours and not 850, and the plan does not fit. The group trains about 79 epochs or changes to MAE, whose 300 epochs then take about 770 (§7).
12. It saves 75 GPU-hours in half of the cases, 37.5 on average, and costs 60. For one run it does not pay. For five runs, the average saving is 187.5, and it pays (§7).
13. 0.7 × 1.15 = 0.805 of the time, plus 0.4 for the trials, is 1.2 times the original run. It does not pay for one run, and also not for two. From three runs on, it does: 3 × 0.805 + 0.4 = 2.8 against 3 (§5).
14. The gain together is $1/(1 - f_1 - f_2)$. The product of the single gains is $1/((1-f_1)(1-f_2)) = 1/(1 - f_1 - f_2 + f_1 f_2)$. Its denominator is larger by $f_1 f_2$, so the product is smaller (§6).

## 12. Limits of the evidence

**In short.** The rule for shares is arithmetic and certain. What it is applied to is not. The shares of the example step are assumed, the measured cases come from models for robots, language, and captions, and nearly all gains were measured by the makers of the method. For self-supervised training on images there are the measurements of loading for MAE, one experiment with Muon, and one statement on DINOv2.

- **Other kinds of training.** 8-bit numbers were timed in language models, CLIP, and a model for robots. The measured combinations come from training with captions and from a model for robots.
- **The makers measure their own programs.** This holds for FFCV, DailyMAE, LoongForge-Embodied, OpenVision 2, and DINOv2. The study of loading with an H100 and the study of ten optimisers compare the programs and methods of others.
- **One machine each.** The speed of loading depends on the processors, the disk, and the size of the files. The 4,428 and 21,432 images per second belong to one computer with 64 cores and to the photographs of ImageNet-1K. Photographs from wildlife cameras may be larger, and ordinary files would then be slower still.
- **Few repetitions.** For most of the hours and accuracies cited here, the number of runs is not stated. The differences of loading formats in accuracy are smaller than what single runs can decide.
- **One contradiction in a source.** DailyMAE gives 102 hours and 35 minutes for the training with ordinary files. One table assigns this run to the machine with A100 GPUs [Wu et al. 2024, Table 1], and another to one with older GPUs [Wu et al. 2024, Table 12]. We therefore do not use the ratio of about five that seems to follow from the first table.
- **Our own numbers for the group** are calculations with an assumed used share of 35%. The saving by small images is taken from a paper that contradicts itself on the number of epochs (see Lecture 3 §3), which is why the plan uses its smaller value and keeps room for the smallest.

Table of evidence

| Result                                              | Source                         | Kind of training         | Network, data, machine                                    | Comparison and runs                                                                  |
|:----------------------------------------------------|:-------------------------------|:-------------------------|:----------------------------------------------------------|:-------------------------------------------------------------------------------------|
| Preparing 42 to 45%, decoding 34 to 35% of the time | Andersen et al. 2026           | labels                   | classifiers, ImageNet, one H100                           | one process, stations one after the other                                            |
| Unpacked pixels 6% faster than JPEG files           | Andersen et al. 2026           | labels                   | ResNet-50, ImageNet-1K, one H100, 16 processes or threads | different loading programs, GPU nearly busy in both cases                            |
| Up to 30 times faster without loading               | Leclerc et al. 2023            | labels                   | classifier, ImageNet, eight A100                          | simulated with a fixed batch, own program                                            |
| 4,428 against 21,432 images per second              | Wu et al. 2024                 | images alone (MAE)       | ViT-B/16, ImageNet-1K, 64 cores                           | loading alone, accuracy after fine-tuning, runs not stated                           |
| 800 epochs in 19 h 56 min                           | Wu et al. 2024                 | images alone (MAE)       | ViT-B/16, ImageNet-1K, eight A100                         | one time given, runs not stated                                                      |
| Products 2.24, training 1.13 times as fast          | LoongForge-Embodied 2026       | robot actions            | vision and language model, eight GPUs                     | equal batch, 200 steps                                                               |
| 23.6% on one GPU, 9.5% on eight                     | LoongForge-Embodied 2026       | robot actions, video     | FastWAM                                                   | the same improvements, short runs                                                    |
| Chain of five steps, 2.58 times                     | LoongForge-Embodied 2026       | robot actions, video     | FastWAM, eight GPUs                                       | each on top of the earlier ones                                                      |
| FP8, 1.38 times                                     | Peng et al. 2023               | language                 | 7 billion weights, 32 H100                                | equal batch, exchange also with 8 bits                                               |
| FP8, 1.21 and 1.75 times                            | Peng et al. 2023               | language                 | 175 billion weights, H100                                 | equal micro-batch, and four times the micro-batch                                    |
| int8, 1.13 to 1.25 times                            | Wortsman et al. 2023           | captions (CLIP)          | ViT-H, four A100                                          | 1.13 against the ordinary layer of PyTorch, 1.25 against a slower one of the authors |
| Memory of 33.5 GB, and 9.5 GB with small images     | Zhang et al. 2025              | images alone (DINO type) | ViT-B, ImageNet-1K, one L40S                              | 128 images on the GPU in both cases                                                  |
| Optimisers, at most 1.4, falling to 1.1             | Wen et al. 2025                | language                 | 0.1 to 1.2 billion weights                                | all tuned equally, unit is training text                                             |
| Muon with MAE, +1.35 and +2.36 points               | Southworth et al. 2026         | images alone (MAE)       | ViT-B and ViT-L, ImageNet-1K                              | equal epochs, Muon not tuned, runs not stated                                        |
| Muon, 0.77 and 0.90 of the speed of AdamW           | Southworth et al. 2026         | labels                   | ViT-B/16, one H100                                        | ImageNet-100 and Pl@ntNet-300K                                                       |
| 217, 190, 67, and 55 hours                          | Liu et al. 2026 (OpenVision 2) | captions                 | ViT-L/14, TPU v4                                          | all four combinations, no quality given                                              |
| Twice as fast, a third of the memory                | Oquab et al. 2023              | images alone             | DINOv2 against iBOT                                       | statement of the makers, parts not separated                                         |

**To remember.** Take the way of calculating from this lecture, and not the shares or the factors. Both belong to a machine and a program, and yours can be measured in an hour.

## Further reading

- Andersen et al. (2026): follows a batch from the disk to the GPU and explains each station. Section 2 can be read without knowledge of hardware (Andersen et al. 2026).
- Wu et al. (2024), *DailyMAE*: Section 4 and its Table 4 for the size and compression of the stored images (Wu et al. 2024).
- Leclerc et al. (2023), *FFCV*: Section 2 shows step by step how the slowest stage is found (Leclerc et al. 2023).
- Wen et al. (2025): how optimisers are compared fairly, with a clear summary in the introduction (Wen et al. 2025).
- LoongForge-Embodied (2026): Appendix A for divisions of training steps into parts, measured on several models (Team 2026).
- Southworth et al. (2026): Section 6 for Muon with MAE (Southworth et al. 2026).
- The series on frontier systems treats the number formats in `f3-4-low-precision-kernels` and the optimisers in `f3-6-training-step`.

Papers read and notes

**Sources.** The papers on loading (Andersen et al., Leclerc et al., Wu et al.) and on Muon in Vision Transformers (Southworth et al.) were read completely. Of LoongForge-Embodied, OpenVision 2, DINOv2, ViT-22B, FP8-LM, SwitchBack, and the comparison of optimisers, the passages on speed, memory, and conditions of measurement were read. Peak speeds and number formats come from the data sheets of the manufacturer.

**Values read from tables.** The hours of the four runs of OpenVision 2 stand in its Table 5. The paper speaks of training time and does not say whether complete runs were timed. The chain of FastWAM stands in the text of the appendix of LoongForge-Embodied. Its last step also changed a setting of the exchange, so its factor of 1.20 belongs to an exchange with 8-bit numbers and this setting together.

**Assumed.** The division of the example step into 55, 15, 20, and 10 ms, the factor of 1.8 for faster products, and the reserve of a tenth of the week are our choices.

**Not used.** Costs in energy, methods that generate the weights of a network, and numbers of 4 bits, for which we found no training of a Vision Transformer of ordinary size.

## References

- Andersen et al. 2026. Anatomy of a Data Pipeline in Deep Learning Training. https://arxiv.org/abs/2611.37532
- Brown et al. 2026. Unbundling Multimodal Vision Encoding. https://arxiv.org/abs/2611.17334
- Defazio et al. 2024. The Road Less Scheduled. https://arxiv.org/abs/2405.15682
- Dehghani et al. 2023a. Scaling Vision Transformers to 22 Billion Parameters. https://arxiv.org/abs/2302.05442
- DINOv3 model card. facebook/dinov3-vitb16-pretrain-lvd1689m. https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/raw/main/README.md
- Jordan 2024 (Muon blog post). Muon: An optimizer for hidden layers in neural networks. https://kellerjordan.github.io/posts/muon/
- Kasimbeg et al. 2026. Towards Easier-to-Tune Training Algorithms: New Results from AlgoPerf. https://arxiv.org/abs/2610.13036
- Leclerc et al. 2023. FFCV: Accelerating Training by Removing Data Bottlenecks. https://arxiv.org/abs/2306.12517
- Liang et al. 2024. Cautious Optimizers: Improving Training with One Line of Code. https://arxiv.org/abs/2411.16085
- Liu et al. 2025. Muon is Scalable for LLM Training. https://arxiv.org/abs/2502.16982
- Liu et al. 2026. OpenVision 2 : A Family of Generative Pretrained Visual Encoders for Multimodal Learning. https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_OpenVision_2_A_Family_of_Generative_Pretrained_Visual_Encoders_for_CVPR_2026_paper.pdf
- Micikevicius et al. 2022. FP8 Formats for Deep Learning. https://arxiv.org/abs/2209.05433
- NVIDIA A100 TENSOR CORE GPU. NVIDIA A100 TENSOR CORE GPU. https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
- NVIDIA H100 GPU. NVIDIA H100 GPU. https://www.nvidia.com/en-us/data-center/h100/
- NVIDIA NeMo AutoModel documentation, FP8 training. FP8 Training in NeMo AutoModel. https://docs.nvidia.com/nemo/automodel/development/fp8-training
- Oquab et al. 2023. DINOv2: Learning Robust Visual Features without Supervision. https://arxiv.org/abs/2304.07193
- Peng et al. 2023. FP8-LM: Training FP8 Large Language Models. https://arxiv.org/abs/2310.18313
- Southworth et al. 2026. Muon in Vision Transformers: Optimizer-Recipe Interactions and Gradient Spectra. https://arxiv.org/abs/2605.24770
- Team 2026. LoongForge-Embodied: A Unified Framework for Training Heterogeneous Embodied Models. https://arxiv.org/abs/2611.25460
- Vyas et al. 2024. SOAP: Improving and Stabilizing Shampoo using Adam. https://arxiv.org/abs/2409.11321
- Wen et al. 2025. Fantastic Pretraining Optimizers and Where to Find Them. https://arxiv.org/abs/2509.02046
- Wortsman et al. 2023. Stable and low-precision training for large-scale vision-language models. https://arxiv.org/abs/2304.13013
- Wu et al. 2024. DailyMAE: Towards Pretraining Masked Autoencoders in One Day. https://arxiv.org/abs/2404.00509
- Zhang et al. 2025. FastDINOv2: Frequency Based Curriculum Learning Improves Robustness and Training Speed. https://arxiv.org/abs/2507.03779
- Zhao et al. 2024. GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection. https://arxiv.org/abs/2403.03507
