# Less work for each image

Source: https://xserban.github.io/folia/efficient-ssl/posts/e3-tokens/ · Version 0.23 (2026-12-31) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [He et al. 2021, Section 4.1 Main Properties, ‘Mask token’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how the work for a single image can be reduced during pretraining, by fewer tokens or by a smaller network, and how much of the saving arrives as time. The lecture builds on Lecture 1, which introduces the recipes, the count of operations, and the tests.*

## Introduction

During pretraining, an image encoder processes billions of images, most of them many times. This lecture asks how the work for a single image can be reduced, and what the encoder loses by it.

A Vision Transformer cuts the image into patches and treats each patch as one token. For ordinary image sizes, its work is almost a product of two factors:

$$
\text{work for one image} \;\approx\; \text{number of tokens} \;\times\; \text{size of the network} .
$$

There are accordingly two ways to reduce it. The network can receive fewer tokens, because patches are left out or because the image is smaller. Or the network itself can be smaller. In the methods of this lecture, both are done only during training, and mostly only for a part of it. At the end, there is a network of the intended size that processes whole images.

This leads to the two questions that accompany every method below. The encoder is trained on parts and later used on wholes: does it cope with the difference? And fewer operations do not automatically mean fewer hours: how much of the saving arrives at the clock?

**Running example.** The made-up group of Lecture 1 owns 10 million unlabelled photographs from wildlife cameras and has 1,344 GPU-hours. A photograph with 224 × 224 pixels has 196 patches. With MAE, the network ViT-B/16 needs 57 billion operations (57 GFLOP) for one image, and with a recipe of the DINO type 431 (see Lecture 1 §3). The second recipe fits into the week with 100 passes over the photographs, and less than a fifth of the week is then left. The group would like to know whether it can become cheaper. It has one worry of its own: many animals are far from the camera and cover only a few patches.

An open DINOv3 model with the same network, a ViT-B/16, exists. This lecture assumes that the tests of Lecture 2 §7 have failed, so that the group trains an encoder of its own.

**Outline.** §1 explains the two factors and the limits of the product. §2 leaves patches out, and §3 begins with small images. §4 deals with the price, training on parts and use on wholes. §5 begins with a small network that grows during training. §6 compares the saved work with the saved time.

**To remember.** Work for one image is tokens times size of the network. For every method that reduces one of them, ask two questions: what was the encoder tested on, and was the time measured?

## 1. Tokens and the size of the network

**In short.** For an ordinary photograph, the work of a Vision Transformer is proportional to the number of its tokens, to a good approximation. The attention between tokens grows faster, but it contributes only 4% of the work. Half of the tokens therefore cost about half as much. For videos and very large images, the attention becomes a large part, and removing tokens then saves more. A training step may contain further networks that keep all tokens. They limit the saving. In MAE, a quarter of the tokens makes the encoder four times cheaper, but the whole step only 2.4 times.

### Work that grows with the tokens

A layer of the Transformer does two kinds of work. In the first, every token is multiplied by the weights of the layer, separately from the others. This work is proportional to the number of tokens $N$. In the second, the attention, every token is compared with every other. This work is proportional to $N^2$. The question is which of the two dominates.

For ViT-B/16 and a photograph of 224 × 224 pixels, it is clearly the first. The attention contributes 4% (see Lecture 1 §3). If half of the patches are removed, the work falls to 0.49 of its former value. This also means that a cheaper form of attention cannot save more than 4% of the work here, however clever it is.

> **Calculation.** Work with half the tokens, ViT-B/16, one forward pass: 197 tokens: 34.9 GFLOP; 98 patches and the class token: 17.2 GFLOP; 17.2 ÷ 34.9 = 0.49

Large inputs behave differently. With 1,024 × 1,024 pixels, an image has 4,096 patches, and the attention accounts for almost half of the work. Videos reach such numbers easily, because every one or two frames bring a new grid of patches. In Figure 1, the two parts can be followed from small to large images.

> **Calculation.** A photograph with 1,024 × 1,024 pixels: (1,024 ÷ 16)² = 4,096 patches; Share of the attention: 4,097 ÷ (4,097 + 6 × 768) = 47%; Work: 1,315 GFLOP, or 38 times the work of 197 tokens, with 21 times as many tokens

**Figure 1.** For ordinary photographs, the work is proportional to the number of tokens, and the attention becomes important only for much larger images. The curve shows the work of one forward pass of ViT-B/16. The lower area is the work that each token causes by itself, the upper area the attention between the tokens. The vertical line marks the chosen image. *Try:* move the side length from 224 to 448 pixels. The number of patches is four times as large, and the work 4.5 times. At 1,088 pixels, both areas have the same height. *Simplified:* only the matrix products of the Transformer layers are counted.

**To remember.** Up to a few hundred tokens, count tokens: half the tokens, half the work of this network. With thousands of tokens, the attention has to be added, and removing tokens saves more than their share.

### Networks that keep all tokens

A training step often contains more than one network. In MAE, the encoder receives the 49 visible patches out of 196, and a small decoder then processes the full set in order to predict the hidden ones (see Lecture 1 §1). The encoder becomes 4.1 times cheaper than with all patches. The decoder costs the same in both cases, and the whole step becomes only 2.4 times cheaper.

> **Calculation.** What a quarter of the tokens saves in MAE, ViT-B/16: Encoder: 34.89 ÷ 8.59 = 4.1; Decoder: 10.55 GFLOP in both cases; Step: (34.89 + 10.55) ÷ (8.59 + 10.55) = 2.4

With a larger encoder and the same decoder, more of the saving remains. For ViT-L/16, our formula gives a factor of 3.3, which is also the value that the authors of MAE report [He et al. 2021, Section 4.1 Main Properties, ‘Mask token’].

> **Calculation.** The same with ViT-L/16: (122.8 + 10.6) ÷ (30.4 + 10.6) = 3.3

A teacher has a similar effect. In recipes with a moving teacher, a second network provides the target and usually sees the whole image. Suppose that the student receives a quarter of the tokens of one view, and the teacher all of them. The student counts three times, because it is also trained backwards. The work then falls by a factor of 2.3 and not of 4.

> **Calculation.** One view for the student and one for the teacher, counted in tokens: Without removal: 3 × 196 + 196 = 784; Student with a quarter: 3 × 49 + 196 = 343; 784 ÷ 343 = 2.3

**To remember.** Before estimating a saving, list all networks of the training step and the tokens that each receives. A network that keeps all its tokens sets a lower limit for the work.

### The size of the network

The second factor is the size: the number of layers times the square of the width. Half as many layers cost half as much. Half the width costs about a quarter, for the same number of tokens. Unlike the number of tokens, the size cannot be changed from one image to the next without further measures, because the weights belong to it. If training begins with a small network, its weights have to be carried over into the large one. §5 explains how this is done.

**To remember.** Tokens can be removed for each image anew. A smaller network is a decision for a whole phase of training, and its weights must be transferred at the end of the phase.

#### The two parts in numbers (research level)

With the formula of Lecture 1 §3, one layer needs $24Nd^2 + 4N^2d$ operations for $N$ tokens of width $d$. The share of the attention is

$$
\frac{4N^2d}{24Nd^2 + 4N^2d} = \frac{N}{N + 6d} .
$$

It depends only on the ratio of tokens to width. Both parts are equal at $N = 6d$. For ViT-B with $d = 768$, these are 4,608 tokens, or an image with a side of about 1,090 pixels. Wider networks reach this point later. When all $N$ tokens are reduced to a share $k$ of them, the work falls to the share $k$ as long as $N \ll 6d$, and to $k^2$ for $N \gg 6d$.

**To remember.** Compare $N$ with $6d$. If $N$ is much smaller, the saving is linear in the tokens. If it is much larger, the saving is quadratic.

## 2. Leaving patches out

**In short.** Neighbouring patches of a photograph often show almost the same thing, so an encoder can learn from a random part of them. MAE hides three quarters of the patches. If its encoder computes only the visible quarter, and no placeholders for the hidden ones, the training becomes cheaper and the encoder better. In one study with captions, half of the patches halved the time without a loss. A quarter of the patches lost almost three points at equal steps, and larger steps in the freed memory made up for most of it. In recipes with several views, large savings of work were possible when the tokens were reduced mainly early in training, by fewer and by larger patches. Small objects are the critical case: an animal that covers four patches disappears completely in about a third of the random draws.

### Why patches can be missing

A sentence from which every second word is missing is hard to understand. A photograph from which every second patch is missing is not. The sky, the grass, and the trunk of a tree extend over many patches, and images contain “heavy spatial redundancy” [He et al. 2021, Section 1 Introduction], as the authors of MAE put it. A random selection therefore preserves much of the content.

Technically, the removal is simple in a Vision Transformer. Each patch first receives its position embedding, which states where it belongs. The list of patches is then shuffled and cut off at the desired length [He et al. 2021, Section 3 Approach, ‘Simple implementation’]. The encoder processes the remaining list like any other sequence. No special operation is necessary, and this is an important advantage of the Transformer over convolutional networks. The first box below shows how large it is.

**Figure 2.** A random quarter of the patches still shows the scene, but a small animal can be lost completely. The picture is an artificial scene of 14 × 14 patches with sky and ground. The chequered square stands for a small animal and covers four patches. Removed patches are left empty. *Try:* draw 20 selections and count how often no patch of the animal remains. About 6 of 20 are to be expected if three quarters are hidden. Then switch to hiding whole blocks. *Simplified:* the scene is drawn, and only the selection of patches is shown, not the learning.

**To remember.** A Transformer can drop tokens by shortening a list. The method relies on neighbouring patches being similar, so it is least certain where the important thing is small.

### Measured with MAE

In MAE, leaving patches out is part of the task: the hidden patches are what the network has to predict. The authors trained a ViT-L on ImageNet-1K without labels, and compared two versions. In both, 75% of the patches were hidden. In the first version, the encoder received a placeholder for each hidden patch, and in the second it received the visible patches only. Without the placeholders, the training took 15.4 instead of 42.4 hours [He et al. 2021, Table 2], on Google’s own processors, for the same 800 epochs. The accuracy after fine-tuning was also higher, 84.9% against 84.2%.

Thus it is not a compromise here. Why the placeholders do harm is explained in §4. The share of 75% was good for both the linear test and fine-tuning [He et al. 2021, Section 4.1 Main Properties, ‘Masking ratio’]. It was chosen for this task, in which too many visible patches make the prediction too easy. It is not a general rule for other tasks.

**To remember.** In MAE, hiding patches defines the task, and not computing them is the saving. Both belong together, and the factor of 2.8 in time is relative to an MAE whose encoder computes placeholders.

### Measured with captions

A second experiment comes from a different kind of training, which uses images with captions. The recipe is called CLIP. An image encoder and a text encoder are trained together, so that a photograph and its own caption receive similar descriptions, and photographs with foreign captions receive dissimilar ones. The captions replace the labels. The result can be tested without further training: the classes of ImageNet-1K are written as short sentences, and each image is assigned to the sentence that fits best. This is the zero-shot test. Lecture 4 §7 explains the objective. Here only the work matters: every image and every caption passes through its encoder once in each direction.

The study FLIP removed patches from the images of such a training with a ViT-L/16, in short runs of 6.4 epochs on 400 million image–text pairs (Li et al. 2022):

| Patches hidden | Images in one step | Work | Time |                                                 Zero-shot test |
|:---------------|-------------------:|-----:|-----:|---------------------------------------------------------------:|
| none           |             16,000 | 1.00 | 1.00 | 68.6% [Li et al. 2022, Table in Section 3 Method, ‘Unmasking’] |
| 50%            |             32,000 | 0.52 | 0.50 | 69.6% [Li et al. 2022, Table in Section 3 Method, ‘Unmasking’] |
| 75%            |             64,000 | 0.28 | 0.33 | 68.2% [Li et al. 2022, Table in Section 3 Method, ‘Unmasking’] |

Work and time refer to the same number of images. At first glance, half of the patches are superfluous. But the rows differ in a second respect. The memory that became free was used for more images in each step, and this objective benefits from it, because every caption is compared with all images of the step. With 16,000 images in each step throughout, the results are 68.5% and 65.8% [Li et al. 2022, Table in Section 3 Method, ‘Unmasking’]. Half of the patches then cost nothing in accuracy, and three quarters cost almost three points.

**To remember.** When memory becomes free, look at what it was used for. In this training, larger steps compensated for the loss of information. An objective that does not compare the images of a step lacks this compensation, and the effect of larger steps has to be tested there.

### Recipes with several views

The group is most interested in the DINO type, where the student processes several views of an image and a teacher provides the target. A study from 2024 tested the removal of patches in three recipes with views and a ViT-B (Lin et al. 2024). It gives costs in counted work, in units of one forward pass of a whole image, and not in hours.

First, it asked where patches may be removed. With a small budget, the best results were obtained when the teacher’s side saw the whole image [Lin et al. 2024, Section 6.2 Constant Gradient Acceleration Strategies, ‘Randomized Token Dropout’] and only the student received a quarter of the patches. Hiding 90% was too much. In the DINO recipe, the small views were left as they were [Lin et al. 2024, Section 6.4 Accelerating Pretraining on ImageNet-1k].

Second, it asked how long. A constant removal was better than ordinary training as long as the budget was small. With a larger budget, it did not reach the best result of ordinary training [Lin et al. 2024, Section 6.2 Constant Gradient Acceleration Strategies, ‘Accelerated Training Across Train…]. The authors therefore started with a strong reduction, consisting of fewer and larger patches (the larger ones for the teacher as well), and weakened it in the course of training. On ImageNet-1K, this gave the following results:

| Recipe         | Counted work, million units |                     Linear test | Fine-tuning | Nearest neighbours |
|:---------------|----------------------------:|--------------------------------:|------------:|-------------------:|
| MoCo, ordinary |                       6,168 | 76.0 [Lin et al. 2024, Table 4] |        81.8 |               61.9 |
| MoCo, reduced  |                       1,542 | 75.9 [Lin et al. 2024, Table 4] |        81.9 |               60.7 |
| DINO, ordinary |                       2,846 | 77.4 [Lin et al. 2024, Table 4] |        81.8 |               67.3 |
| DINO, reduced  |                       1,138 | 77.4 [Lin et al. 2024, Table 4] |        82.0 |               66.0 |

MoCo is another recipe with two views and a moving teacher. The last column shows a third test, in which each image receives the class of the most similar training images. The linear test and fine-tuning show no loss with 4 and 2.5 times less work. The nearest neighbours are about one point worse in both cases. In the third recipe, SimCLR, which has no moving teacher, they are half a point better [Lin et al. 2024, Table 4], with 3.3 times less work. The paper reports one run for each row, so differences of this size are undecided.

**The group** calculates a cautious variant. The student receives half of the patches of the two large views, the small views remain whole, and so does the teacher. The work falls from 431 to 325 GFLOP, or by a quarter. With a quarter of the patches, as in the study, it would fall by 37%. Even then, the small views and the teacher keep all their tokens and set the limit.

> **Calculation.** The group’s DINO type with half of the patches of the large views left out for the student: Before: 3 × (2 × 34.9 + 8 × 6.34) + 2 × 34.9 = 431 GFLOP; After: 3 × (2 × 17.2 + 8 × 6.34) + 2 × 34.9 = 325 GFLOP; 325 ÷ 431 = 0.75; With a quarter of the patches: 3 × (2 × 8.6 + 8 × 6.34) + 2 × 34.9 = 273 GFLOP, or 0.63

**To remember.** In recipes with a teacher, remove patches from the student and not from the teacher, more at the beginning and less at the end. This rests mainly on one study, whose savings are counted work.

### Small animals

Averages over ImageNet-1K hide a question that is decisive for the group. In ImageNet-1K, the object is usually large. What happens to a distant animal that covers only four of the 196 patches?

If a random quarter of the patches remains, all four patches of the animal are missing in 31% of the draws. If only one patch in twenty remains, they are missing in 81%. In such a step, the photograph teaches the encoder something about the forest, and nothing about the animal.

> **Calculation.** An animal on 4 of 196 patches, 49 patches kept: All four are removed with probability (147 × 146 × 145 × 144) ÷ (196 × 195 × 194 × 193) = 0.31

> **Calculation.** The same with 10 of 196 patches kept: (186 × 185 × 184 × 183) ÷ (196 × 195 × 194 × 193) = 0.81

This does not prove that the encoder fails to learn small objects. Each photograph is used in 100 or more epochs, with a new selection each time, so every patch is seen many times. MAE even has to reconstruct the missing animal, which is hardly possible if no trace of it remains. We found no study that measures the quality of a self-supervised encoder by the size of the objects while the share of hidden patches is varied. One result points to a danger. In the microscope study AFFMAE, where the structures to be marked are thin, hiding half of the image gave 0.591 in a segmentation test, and hiding three quarters 0.574 [Smerkous et al. 2026, Table 1]. The authors suspect that the fine details are the reason. These were single trainings of their own network. The group therefore has to test this itself, with labelled photographs that are sorted by the size of the animal.

The way of hiding matters more than one might expect. If whole blocks are hidden instead of scattered patches, a small object is lost more often on average. In our simulation for Figure 2, with the same number of hidden patches, this happens in about 65% of the draws and not in 31%, averaged over all places of the animal. The place matters: it is 83% where the animal is drawn, and only 18% in a corner, which the blocks seldom reach.

**To remember.** A saving that is harmless for large objects can be harmful for small ones, and an average accuracy does not reveal it. Evaluate by object size whenever the objects of interest are small.

Networks in which leaving patches out saves less

This box shows why the same trick is much less useful for convolutional networks, and what is known about two other families.

**Convolutional networks.** A convolution moves a small filter over a regular grid. If patches are missing, the grid has holes, and an ordinary convolution calculates there as well. ConvNeXt V2 hides 60% of the image [Woo et al. 2023, Section 3 Fully Convolutional Masked Autoencoder, ‘Masking’] and uses a special *sparse* convolution, which works only at the visible places. This is also necessary for the quality: with ordinary convolutions, information leaks from visible into hidden regions, and the accuracy of a ConvNeXt-Base after fine-tuning on ImageNet-1K was 79.3% instead of 83.7% [Woo et al. 2023, Section 3 Fully Convolutional Masked Autoencoder, ‘FCMAE’]. In a measurement with artificial masks, the encoder processed only 1.3 times as many images in each second [Woo et al. 2023, Appendix C Further Analyses, ‘Sparse encoding efficiency’] as one with ordinary convolutions, on average over several sizes of the network. A factor of 2.5 would be the ideal. The authors attribute this to libraries that are not well optimised for today’s processors [Woo et al. 2023, Appendix C Further Analyses, ‘Sparse encoding efficiency’].

> **Calculation.** Masking in ConvNeXt V2: 40% of the image remains: at best 1 ÷ 0.4 = 2.5 times the speed

**Networks with several stages.** Some Transformers merge neighbouring tokens step by step, as a convolutional network does, and they expect a complete grid. MixMAE solves the problem by filling the holes with visible patches of a second image [Liu et al. 2022b, Abstract]. No place is wasted, and the network then reconstructs both images.

**Vision Mamba.** This network replaces the attention by a recurrence that runs through the tokens one after the other. Its work is almost proportional to the number of tokens [Huang et al. 2024, Abstract] even for very large images. For photographs of ordinary size, this is no advantage in work, because the attention contributes only 4% there. The best result of the study, 87.6%, was obtained with a pretrained CLIP model as the source of the targets [Huang et al. 2024, Section 4.1 Implementation Settings], whose training does not appear in the costs.

**To remember.** Leaving patches out is cheap because a plain Transformer works on a list. With every network that needs a grid, ask for the measured speed.

Choosing the patches instead of drawing them at random

This box collects methods that distribute tokens or masks according to the content of the image. Only one of them belongs to self-supervised pretraining.

- **Hidden regions with a natural shape.** AFFMAE is an MAE variant for microscope images. It hides connected, cloud-like regions instead of single patches. In one comparison it reached 0.601 instead of 0.595 [Smerkous et al. 2026, Table 1] in a segmentation test. No spread is given for this comparison, and in the main table of the paper, the results of single methods vary by up to 0.007. For MAE on photographs, the result was the opposite: hiding blocks was worse than hiding random patches, with 63.9 against 73.5% [He et al. 2021, Table in Section 4 ImageNet Experiments, ‘Baseline: ViT-Large’] in the linear test at the same share.
- **More patches where they matter.** SapiensID, a network that recognises persons, places more patches on the face and the upper body [Kim et al. 2025, 3.1. Retina Patch (RP)] at the same total number. It is trained with labels and has to know beforehand where the face is.
- **Large patches at first.** In PPFlow, a network that generates images, the early steps, in which the image is still mostly noise, work with larger patches. Compared with an ordinary network of the same kind, this saves 38% of the operations [Li et al. 2026, ¶29] in its variant with two stages. The operations are those of generating an image, not of training.

Figure 3 shows the principle in the artificial scene.

**Figure 3.** With the same number of tokens, a division by content spends small patches on the animal and large ones on the sky. Each outlined square is one token. *Try:* increase the number of tokens and watch where the small squares appear first. *Simplified:* a square is divided when its colours vary most. Real methods use learned or given signals, and the work of the division itself is not counted.

**To remember.** A division by content needs a signal that says what is important. For animals in photographs without labels, this signal is exactly what is missing at the beginning.

Leaving patches out in fine-tuning, in videos, and behind the encoder

This box contains three further uses of the same idea.

- **Fine-tuning with labels.** PatchDropout removes patches when a finished encoder is trained further (Liu et al. 2022a). With half of the patches of images with 224 pixels, the accuracy on ImageNet fell by 0.17 points [Liu et al. 2022a, Section 5 Results and Discussion, ‘Are all input patches necessary during training?’]. For breast X-ray images with 896 pixels, a quarter of the patches was as good as all of them, with 5.6 times less work, on average over three runs with a DeiT-B/16. [Calculation: PatchDropout with a quarter of the patches at 896 pixels: 449.98 ÷ 79.96 = 5.6 times less work, 14.86 ÷ 2.51 = 5.9 times less memory with one image in each step] The quality measure of this test was 66.6% against 66.5% [Liu et al. 2022a, Table 1]. The authors observed that a selection drawn evenly at random [Liu et al. 2022a, Figure 2] was sufficient.
- **Videos.** Neighbouring frames are even more similar than neighbouring patches. LeVJEPA leaves out 95% of the patches [Kuhn et al. 2026, Figure 1] of each view. The accuracy on photographs increased with the share that was left out. In a test that asks for movements, it fell beyond 30% [Kuhn et al. 2026, Section 4.1 Token Dropping Improves Representations]. With longer training, the loss disappeared [Kuhn et al. 2026, Section 4.1 Token Dropping Improves Representations], and the authors still count less work in total. How much may be left out thus depends on what is needed later and on the length of the training. Its objective is treated in Lecture 4 §4.
- **Behind the encoder.** OpenVision 2 trains an encoder by letting a language model write captions. It hides two thirds of the finished image tokens [Liu et al. 2026, 2.2. OpenVision 2: What are the CHANGES?] from this language model. The encoder itself still processes all patches, so only the second network becomes cheaper. Lecture 6 §6 combines the numbers of this paper.

**To remember.** Ask at which place tokens are removed. Before the encoder, its work falls. Behind it, only that of the following network.

Packing images of different size into one row

This box explains how images with different numbers of tokens can be processed together. A GPU works fastest on rows of equal length. If images have different sizes, or if different shares of their patches are removed, the rows would have different lengths.

NaViT solves this like a removal van (Dehghani et al. 2023b). The tokens of several images are placed one after the other in a row of fixed length [Dehghani et al. 2023b, Section 1 Introduction], and a mask prevents tokens of different images from attending to each other. The rest of the row remains empty. According to the authors, this is typically less than 2% [Dehghani et al. 2023b, Section 2.3 Efficiency of NaViT, ‘Packing, and sequence-level padding’]. Images can thus keep their shape, and each can lose a different share of its patches.

There is a hidden loss. With three images of 64, 100, and 64 tokens in a row of 256, only 28% of the pairs in the attention are used. Because the attention is a small part of the work at this length, the loss is small as well. With long rows and many images in each, it grows.

> **Calculation.** Three images in one row of 256 tokens: 64 + 100 + 64 = 228 tokens, 28 are padding, or 11%; Used pairs: (64² + 100² + 64²) ÷ 256² = 28%

NaViT was trained with labels and with captions [Dehghani et al. 2023b, Section 3 Experiments], not by self-supervision. In the training with labels, it matched the best ordinary network of the comparison with four times less computation [Dehghani et al. 2023b, Section 3.1 Improved training efficiency and performance]. This includes the effects of smaller images and removed patches, not only of the packing. SigLIP 2 offers a simpler variant, in which each image is scaled to one of several sequence lengths, with its proportions largely kept [Tschannen et al. 2025, Section 2.4 Adaptation to different resolutions, ‘2.4.2 Variable aspect and resolution (N…], and the rest is filled up. FlexiViT, on which it builds, trains one network with changing patch sizes [Beyer et al. 2022, Abstract].

**Figure 4.** Images of different size fill rows of fixed length almost completely, but most of the attention between the tokens of a long row is not needed. Each coloured piece is one image, and the end of a row that remains empty is marked in red. The square shows which pairs of tokens may attend to each other in the selected row. *Try:* choose rows with 1,024 tokens. The empty part becomes smaller, and so does the used part of the square. *Simplified:* the sizes are drawn at random in the way described for NaViT, and the last row, which is still being filled, is not counted.

**To remember.** Packing makes different numbers of tokens usable in one step. It saves nothing by itself. The saving comes from the tokens that are left out.

## 3. Small images first

**In short.** Half the side length means a quarter of the tokens. An encoder can therefore train on small images for most of the time and on images of full size only at the end. In training with captions, this reduced the GPU-hours of one large network by a factor of about ten, at equal data, with a slightly better result on the main test. The hours of the two runs were determined in different ways. For self-supervised training on photographs, the evidence is thinner: in one study, the work fell by a factor of 2.2 and the time by 1.6, and the encoder was 1.6 points worse. Fewer epochs may explain a part of the saved time and of the loss, because the paper is not consistent on this point. In training with captions, small networks lost more by it than large ones.

### The idea of two phases

Patches can be left out, or the image can be reduced in size before it is cut into patches. At 112 instead of 224 pixels, there are 49 patches instead of 196. The number of tokens is the same as after removing three quarters. The content is different. The small image shows the whole scene without holes, but without fine details. If the network receives the whole photograph, our small animal is never lost completely. It shrinks from four patches to one, with a quarter of the pixels. In the DINO type, a view is a section of the photograph and can miss the animal at any size.

> **Calculation.** Tokens at half the side length: 224 pixels: (224 ÷ 16)² = 196 patches; 112 pixels: (112 ÷ 16)² = 49 patches

An encoder that knew only small images would be a poor choice for use on large ones. The training therefore has two phases: a long one with small images, and a short one with images of full size. The plan resembles learning to recognise a landscape first from a distance and then from nearby.

**To remember.** With small images, no region is missing, but every region is blurred. With removed patches, every visible region is sharp, but many are missing. Which is better depends on what the encoder has to recognise later.

### The largest saving, in training with captions

The best known result comes from CLIPA-v2, a training with captions of the CLIP type (§2) (Li et al. 2023a). The cleanest comparison in its table is the one in which the network (ViT-L/14) and the collection of images (DataComp-1B) are the same:

|                             | OpenCLIP                           | CLIPA-v2                         |
|:----------------------------|:-----------------------------------|:---------------------------------|
| Long phase                  | 12.8 billion samples at 224 pixels | 12.8 billion at 84 pixels        |
| Short phase                 | none                               | 0.5 billion at 224 pixels        |
| Tokens for one image        | 256                                | 36, then up to 256               |
| GPU-hours                   | 41,472 [Li et al. 2023a, Table 4]  | 4,008 [Li et al. 2023a, Table 4] |
| Zero-shot test, ImageNet-1K | 79.2%                              | 79.7%                            |
| Zero-shot test, ObjectNet   | 74.3%                              | 71.1%                            |

At almost the same number of samples, the hours fall by a factor of ten. The factor must be read with care for three reasons.

> **Calculation.** CLIPA-v2 against OpenCLIP, ViT-L/14 on DataComp-1B: GPU-hours: 41,472 ÷ 4,008 = 10.3; Dollars: 47,434 ÷ 6,318 = 7.5; Samples: 12.8 billion against 12.8 + 0.5 = 13.3 billion; Tokens for one image: (224 ÷ 14)² = 256 against (84 ÷ 14)² = 36

- **The hours have different origins.** Those of OpenCLIP come from its own report [Li et al. 2023a, Table 4]. Those of CLIPA-v2 were estimated from one machine with eight A100 GPUs [Li et al. 2023a, Table 4]. A part of the factor can therefore lie in the program and the machines and not in the small images.
- **The captions were shortened as well,** so two savings are contained in the factor. In the short phase, a part of the patches was also removed.
- **The advantage depends on the test.** On ImageNet-1K, CLIPA-v2 is ahead by half a point. On ObjectNet, a collection with objects in unusual positions, it is behind by three points. In the ten tests of the table, it is ahead in seven. Both are single runs.

The study is often quoted with a factor of 39. This number compares different networks, different collections, and different numbers of samples [Li et al. 2023a, Table 4]: a larger ViT-G/14 with 39 billion samples against a ViT-H/14 with 13 billion. It says how much cheaper a certain accuracy has become, and not what small images save.

> **Calculation.** The factor of 39: Dollars: 366,105 ÷ 9,324 = 39; Samples: 38.7 ÷ 13.3 = 2.9

**To remember.** From a table of costs, take the row in which network and data are equal. Then check how many samples both sides have seen and how their hours were determined.

### Large networks lose less

The same group noticed a regularity in training with captions (Li et al. 2023b). When images were reduced from 197 to only 17 tokens, the accuracy of the smallest network fell by 6.2 points, that of a ViT-B/16 by 4.3, and that of a ViT-L/16 by 3.0 [Li et al. 2023b, Section 4.1 Image, ‘Main Observation’]. The authors call this an inverse scaling law: the larger the network, the shorter the sequences with which it can be trained. In CLIPA-v2, the short phase shows the same order, as Figure 5 illustrates.

**Figure 5.** The larger the network, the less it loses when half of the tokens are missing. Left, the loss of accuracy in the zero-shot test for four networks, when half of the patches were removed in the short phase of CLIPA-v2. Right, the work of one forward pass of the largest network, ViT-H/14, for images of 70, 84, and 224 pixels. The networks that benefit most are thus also the ones with the highest costs. *Simplified:* the left values are single runs of one group, and the right values are our calculation.

For the group, this is a warning. It trains a ViT-B/16, one of the smaller networks. The law was found in training with captions, and we do not know a test of it in training without captions. The few results of the next part do not show it: there, the smaller of two networks lost less, although on other data. The group should therefore not adopt savings that were shown with large networks and captions, and should rely on results with a network of its own size.

**To remember.** A saving that was demonstrated with a large network does not automatically hold for a small one. In the two series, the smallest network lost about 2 and 4.5 times as much as the largest.

### Small images without captions

For self-supervised learning on photographs, FastDINOv2 is the most direct test that we found (Zhang et al. 2025). It uses a recipe of the DINO type with a moving teacher and trains on ImageNet-1K without labels. During the first three quarters of the epochs, all views have half the side length [Zhang et al. 2025, Section 3.1 Low-Frequency Feature Extraction]. The last quarter uses the full size. For ViT-B/16, the paper reports:

|                                                       |                         Ordinary |               Small images first |
|:------------------------------------------------------|---------------------------------:|---------------------------------:|
| Work, GFLOP (we read it as the average for one image) | 494 [Zhang et al. 2025, Table 1] | 220 [Zhang et al. 2025, Table 1] |
| Training time, days                                   |                             16.6 |                             10.3 |
| Linear test, ImageNet-1K                              |                            77.8% |                            76.2% |

The work falls by a factor of 2.2, the time by a factor of 1.6. The encoder is 1.6 points worse in the linear test. It is about equal in a test with artificially disturbed images. The new recipe also adds noise to a part of each image in the last phase [Zhang et al. 2025, Section 4.8 Extending to ViT-B and ImageNet-1K: Balancing Efficiency and Robustness], which is meant to help in this test. The paper reports no repeated runs. It also contradicts itself on an important point: the ordinary run has 250 epochs in one place and 200 in two others, whereas the new one always has 200 (see the notes at the end of the lecture). If the 250 are true, a part of the factor of 1.6 is due to fewer epochs, and one epoch became shorter only by a factor of 1.3.

> **Calculation.** FastDINOv2 with ViT-B/16 on ImageNet-1K: Work: 493.76 ÷ 219.92 = 2.2; Time: 16.64 ÷ 10.32 = 1.6

> **Calculation.** FastDINOv2 on ImageNet-1K, time for each epoch if the ordinary run had 250 epochs: 16.64 days ÷ 250 = 0.067, 10.32 days ÷ 200 = 0.052; 0.067 ÷ 0.052 = 1.3

A smaller experiment of the same paper, with ViT-S/16 on 100 of the 1,000 classes, is more favourable. It reached 78.4% in 13.9 hours, against 78.6% in 24 hours [Zhang et al. 2025, Table 2], again with 200 against 250 epochs. It also shows a limit: with 64 instead of 112 pixels in the first phase, the accuracy fell to 70.6% [Zhang et al. 2025, Table 2], and almost no time was gained.

For MAE with a ViT-B/16 on ImageNet-1K, the study DailyMAE compared six schedules in one run each, three of which also changed the share of hidden patches (Wu et al. 2024). The one that begins with small images, at 160, then 192, and finally 224 pixels, shortened the training from 19 hours and 56 minutes to 16 hours and 46 minutes [Wu et al. 2024, Table 10], or by 16%. The accuracy after fine-tuning was 82.5 instead of 82.6%. The other schedules saved between 10 and 27%, with 82.3 to 82.6%. The largest saving came from the opposite order, with the smallest images at the end [Wu et al. 2024, Table 10]. These savings need caution. In the same table, a training at 192 pixels throughout took only 8 hours and 39 minutes [Wu et al. 2024, Table 10], less than the schedules that contain this size would lead one to expect. The paper does not explain this.

> **Calculation.** DailyMAE with changing image size, against 19 h 56 min: Small images first: 16 h 46 min, or 0.84; Largest saving: 14 h 39 min, or 0.73; Smallest saving: 17 h 57 min, or 0.90

**The group** transfers the plan of FastDINOv2 to its DINO type with 100 epochs. For 75 epochs, the large views have 112 pixels and the small ones 48. On average, one image then costs 190 GFLOP and not 431. If the time followed the work, the run would take 483 GPU-hours. With the factor of 1.6 from the paper, it would take 680, and with the factor of 1.3 for equal epochs, 850. The group plans with the last value, until it has measured its own. This is no upper limit: in a smaller experiment of the same paper, the time fell only by a factor of 1.1 (§6), and the run would then take about 1,000 hours. Two runs of this length do not fit into the week: even at 680 hours each, they need slightly more than the 1,344 hours.

> **Calculation.** The group’s DINO type with small images in the first 75 of 100 epochs: Small phase: 3 × (2 × 8.59 + 8 × 1.70) + 2 × 8.59 = 110 GFLOP; Average: 0.75 × 110 + 0.25 × 431 = 190 GFLOP, or 2.3 times less than 431; Hours, if time followed work: 1,097 ÷ 2.27 = 483; Hours with the factor measured by FastDINOv2: 1,097 × 10.32 ÷ 16.64 = 680; Hours if the ordinary run there had 250 epochs and the new one 200: 1,097 ÷ 1.29 = 850

> **Calculation.** The group’s run with the smallest time saving in the same paper: 1,097 × 20.4 ÷ 22.3 = 1,004 GPU-hours

**To remember.** For recipes with many views, small images first is the saving for which a time was measured. Expect less time saving than work saving. The loss was 1.6 points in one pair of runs with a ViT-B/16 and 0.2 points in a smaller experiment, so it has to be measured as well.

Short clips first: the schedule of V-JEPA 2 for videos

This box applies the idea to videos, where it saves most. V-JEPA 2 learns from videos by predicting the description of hidden parts, as I-JEPA does with images (Assran et al. 2025).

A clip of 64 frames with 384 pixels has 18,432 tokens. One of 16 frames with 256 pixels has 2,048. The ratio is nine. Because the attention dominates at such lengths, the ratio of the work is larger, about 22. The authors trained with short clips for 240,000 steps and with long ones for the last 12,000 [Assran et al. 2025, Section 2.4 Pretraining Recipe, ‘Efficient Progressive-Resolution Training’].

> **Calculation.** Tokens of a video clip, patches of 16 × 16 pixels over two frames: 16 frames of 256 pixels: 8 × 16 × 16 = 2,048; 64 frames of 384 pixels: 32 × 24 × 24 = 18,432

By our count, a training with long clips throughout would require 11 times the work. The paper reports 8.4 times less GPU time [Assran et al. 2025, Section 2.4 Pretraining Recipe, ‘Efficient Progressive-Resolution Training’]. The long training was never carried out. Its time is a projection [Assran et al. 2025, Figure 5], so its quality is unknown as well.

> **Calculation.** Work of the schedule of V-JEPA 2, encoder ViT-g, forward: Short clip: 5.1 TFLOP, long clip: 114 TFLOP, 22.4 times as much; All 252,000 steps with long clips against 240,000 short and 12,000 long: 11.1; If work were proportional to the tokens: 6.5

What the last phase contributes can be seen in another table. The accuracy on ImageNet-1K rose from 83.8 to 84.6% [Assran et al. 2025, Table 14] in a final phase with frames of unchanged size, and to 85.1% [Assran et al. 2025, A.1 Pretraining Hyperparameters] with larger frames. In both cases, the clips of this phase were longer as well [Assran et al. 2025, A.1 Pretraining Hyperparameters]. On photographs, the larger part of the gain therefore came from the final phase itself, with its longer clips and its falling learning rate, and not from larger frames. The table does not separate the first two. In a test that asks for movements, it was the reverse: the accuracy rose from 75.1 to 75.3% with frames of unchanged size and to 76.5% with larger frames [Assran et al. 2025, Table 14].

**Figure 6.** A short final phase with long clips costs about as much work as the long phase before it, and both together far less than a training with long clips throughout. The areas show the work of the two phases, the dashed frame that of long clips in all steps. *Try:* extend the final phase from 12,000 to 60,000 steps. The saving shrinks from a factor of 11 to 3.7. *Simplified:* only the forward pass of the encoder ViT-g is counted, with the full number of tokens in each clip.

**To remember.** The longer the sequence, the more a short training sequence saves. If the expensive alternative was never trained, its quality remains unknown, and only the cost was compared.

## 4. Parts in training, whole images in use

**In short.** An encoder that has learned from parts of images is later used on whole ones. Placeholders in place of the hidden patches are harmful, because they never occur in real images. Merely missing patches are much less harmful. In a study with captions, whole images were the best input in use even so. The remaining difference can be reduced by a short last phase with whole images in full size. In one study with captions, a third of an epoch was enough to recover more than a point.

### Placeholders do harm

In the first version of MAE from §2, the encoder received 49 real patches and 147 placeholders. Later, with whole images, there are no placeholders. The encoder thus had to solve a different problem in training than in use. The accuracy in the linear test was 59.6%, against 73.5% without placeholders [He et al. 2021, Table in Section 4 ImageNet Experiments, ‘Baseline: ViT-Large’]. After fine-tuning, the difference was below one point, because the fine-tuning itself takes place on whole images and gives the encoder time to adjust.

This explains why the cheaper version was also the better one. An encoder that sees only real patches sees the same kind of input in training and in use. Only their number differs.

**To remember.** A strange input is worse than a missing one. The difference is large when the encoder is used without further training, and small after fine-tuning.

### Missing patches do less harm

If patches are merely missing, the encoder receives 49 tokens in training and 196 in use. One might think that it should then be used on 49 tokens as well. FLIP has tested this for training with captions (§2) (Li et al. 2022). For an encoder that was trained with half of the patches, whole images gave 69.6%, and images with half of the patches 66.4% [Li et al. 2022, Table in Section 3 Method, ‘Unmasking’]. Even the average over several selections that together cover the image did not reach the whole image. The additional information outweighs the unfamiliar number. The authors write that ignoring the difference “works surprisingly well” [Li et al. 2022, Section 4.1 Ablations, ‘Inference unmasking’].

Figure 7 shows these values together with those of MAE.

**Figure 7.** In training with captions, whole images were the best input in use, even for an encoder that was trained on parts. In MAE, placeholders in the encoder lowered the accuracy, above all in the linear test. Left, FLIP with half and with three quarters of the patches hidden: tested on parts, on several parts together, on whole images, and after a short additional training on whole images. The dashed line is the training without hidden patches. Right, MAE with and without placeholders. *Try:* switch to the difference from the ordinary training. *Simplified:* the two sides come from different papers, tests, and scales, and can only be compared within themselves.

**To remember.** Use the encoder on whole images, even if it was trained on parts. The direct comparison comes from training with captions, so test it once with your own encoder. If whole images are worse than expected, the last phase of the training is the place to correct it.

### A last phase with whole images

What remains of the difference can be reduced by a short training under the later conditions. In FLIP, 0.32 epochs with whole images [Li et al. 2022, Section 4.1 Ablations, ‘Unmasked tuning’], after 6.4 epochs with a quarter of the patches, raised the accuracy from 68.2 to 69.5%. This is more than the 68.6% of the training without hidden patches, which however had smaller steps. CLIPA-v2, V-JEPA 2, and FastDINOv2 all end with images of full size for the same reason. DINOv3, one of the largest self-supervised image encoders, adds 10,000 steps with images of 512 and 768 pixels [Siméoni et al. 2025, Section 5.1 Resolution Scaling] to its long training at 256 pixels.

When the size of the image changes, the position embeddings have to change with it, because they were learned for a grid of a certain size. Usually, they are interpolated, as an image is enlarged. The direction can matter. In one comparison with a ViT-S/16 on 100 classes, embeddings learned on the small grid and enlarged later gave 78.8%, and embeddings of the large grid that were reduced for the first phase 77% [Zhang et al. 2025, Table 9]. This was one run for each, so the difference is only a hint.

**For the group,** the last phase has a second purpose. In the small images, a distant animal was reduced to a single patch. Only in the last 25 epochs does the encoder see it in its later size. Whether this is sufficient has to be shown by the test that is sorted by the size of the animal. If the small animals are worse than before while the large ones are not, the last phase was too short or the images of the first phase were too small.

**To remember.** If the encoder is used without further training, end the pretraining with the inputs of the later use: whole images, full size. How short this phase may be depends on the recipe. If the encoder is fine-tuned at full size, the last phase may matter less: in DailyMAE (§3), the schedule that ended with the smallest images was about as good. A linear classifier that ran beside its training was not worse either, with 63.8 [Wu et al. 2024, Table 10] against 63.0% [Wu et al. 2024, Table 10] at full size throughout. At which image size this classifier was tested is not stated in the parts that we read.

Two older observations about size and missing patches

This box adds two results that show how the difference between training and use arises in ordinary training, too.

**Objects appear larger in training than in the test.** In ordinary training with labels, a random section of the image is cut out and enlarged. In the test, the whole middle of the image is used. The same object therefore appears in different sizes [Touvron et al. 2019, Abstract]. A training with smaller images, tested on larger ones, can reduce this difference and improve the accuracy (Touvron et al. 2019). A part of the success of small images in training may thus come from the correction of an older error.

**A changing share of removed patches.** If each image loses a different share, the encoder also sees some complete images [Dehghani et al. 2023b, Section 2.2 Training changes, ‘Continuous Token dropping’] during training. In NaViT, this was better than a constant share, and a share that fell in the course of training [Dehghani et al. 2023b, Section 3.3 Benefits of variable token dropping, ‘Scheduled token dropping rates’] was better still. The training used labels. The direction agrees with the study on recipes with views in §2: remove much at the beginning and little at the end.

**To remember.** The rule “strong savings early, original conditions late” fits results from training with labels, with captions, and with views. This makes it more credible than any single result, although the later studies knew the earlier ones.

## 5. A smaller network for a time

**In short.** A training can begin with few layers and copy them during the run until the network has its intended depth. In a study with MAE and DINOv3, this saved 14 to 25% of the operations. The resulting encoders were mostly as good or better in tests with a fixed encoder. Against a baseline with better settings, the advantage in the linear test shrank from 3.4 to 0.5 points, whereas it grew in the test with nearest neighbours. The study reports no training times. For the group, the saving with MAE would be only 11% if half of the layers are missing in the first half of the steps and the decoder does not grow. If the small network was trained separately, its cost must be added.

### Copying layers during training

The second factor of the work is the size of the network. At the beginning of training, the encoder learns rough regularities, such as edges, colours, and simple textures. It seems plausible that this does not require 24 layers. The training therefore begins with a shallow network, for example with four layers. After some time, copies of existing layers are inserted, and training continues with the deeper network. This is repeated until the intended depth is reached. The width of the network and the number of tokens remain the same. If a moving teacher is involved, it is replaced by a copy of the grown student [Mamaghan et al. 2026, Section 3 Progressive Depth Growing of Vision Transformers] each time.

A copy starts with the same weights as its original. From then on, both are trained separately and become different. The deeper network therefore continues approximately where the shallow one stopped, instead of starting from random weights.

What is saved can be calculated easily. If half of the layers are missing in the first half of the steps, the encoder needs 75% of the work.

> **Calculation.** Six of twelve layers in the first half of the steps: Encoder: 0.5 × 6 ÷ 12 + 0.5 = 0.75 of the work

**For the group,** this looks like 25% fewer hours with MAE. It is not. The encoder causes only 45% of the work in one step of MAE, and the decoder does not grow. The whole step therefore becomes only 11% cheaper, and 300 epochs would take 389 instead of 438 GPU-hours, if the time followed the work. The decoder could grow as well, and then the 25% would remain. The study of the next part tested this once, with ViT-L. The operations fell from 80 to 73% [Mamaghan et al. 2026, Table 18] of the baseline. The encoder remained better than the baseline in classification, but lost its advantage in segmentation. In the DINO type, student and teacher grow together, and the 25% remain, apart from the last layers that compute the scores.

> **Calculation.** The same for the whole step of MAE, ViT-B/16: Encoder: 0.75 × 8.59 = 6.44 GFLOP, decoder unchanged: 10.55; (6.44 + 10.55) ÷ (8.59 + 10.55) = 0.888; Hours for 300 epochs: 438 × 0.888 = 389; If the decoder grows in the same way: 438 × 0.75 = 329

**To remember.** Growth saves work only in the network that grows. Multiply its saving by its share in the work of the whole step.

### Measured with MAE and DINOv3

The study “Growing to See” tested growth in two self-supervised recipes on ImageNet-1K, with networks larger than that of the group (Mamaghan et al. 2026). The number of steps, the images in each step, and all other settings were equal within each comparison. The grown networks have the same final size. The table lists, for each network, the way of copying with the best linear test:

| Recipe and network      | Operations | Linear test, fixed depth |                   Linear test, grown |
|:------------------------|-----------:|-------------------------:|-------------------------------------:|
| MAE, ViT-L/16           |        80% |                     60.3 | 63.6 [Mamaghan et al. 2026, Table 1] |
| MAE, ViT-H/14           |        75% |                     66.3 | 68.1 [Mamaghan et al. 2026, Table 1] |
| DINOv3 recipe, ViT-L/16 |        86% |                     83.4 | 83.7 [Mamaghan et al. 2026, Table 1] |

Fewer operations and a better encoder: this would be a remarkable result. The 80% can be confirmed with our formula. The gain in quality needs a second look.

> **Calculation.** The saving with ViT-L/16 by our formula: Average depth: 17.3 of 24 layers, or 72%; With the fixed decoder: (0.72 × 30.4 + 10.6) ÷ (30.4 + 10.6) = 79%

- **The baseline was not at its best.** The authors also searched for a better learning rate, and a better course of it during training, for the network of fixed depth. It then reached 64.0 and thus more than the grown one [Mamaghan et al. 2026, Table 13] in the table above. With the same better settings, the grown network reached 64.5. In this test, the advantage shrinks from 3.4 to 0.5 points. In the other tests, it remained: in the test with nearest neighbours it grew from 2.5 to 4.8 points, and segmentation and depth also stayed better. [Calculation: Gain in the linear test by growth, MAE with ViT-L/16: First recipe: 63.64 − 60.28 = 3.36 points; Better tuned recipe: 64.54 − 64.02 = 0.52 points]
- **The best way of copying was selected afterwards.** For ViT-L/16, it was best to copy the last layers. For ViT-H/14, copying those in the middle was better. With another choice, the grown ViT-L/16 was slightly worse than the baseline [Mamaghan et al. 2026, Table 11].
- **In long runs, the gain depended on the test.** With ten times as many steps, the grown ViT-L/16 was level with the baseline in the linear test and ahead by eight points in the test with nearest neighbours, at 80% of the operations. The first box below gives the values.
- **The spread is not that of the training.** The values after ± come from three repetitions of the test [Mamaghan et al. 2026, Section 4.1 Growing Improves Downstream Performance with Less Compute], not of the pretraining.

**To remember.** Growth saved a fifth of the operations of MAE without a visible loss in most comparisons. How much better it makes the encoder is open: a better tuned baseline removed most of the advantage in the linear test, but not in the others.

### What the study does not say

The study gives costs in operations only. It contains no training times, no hours, and no speeds. This matters, because a shallow network does not necessarily use a GPU as well as a deep one. The loading of the images and the decoder also take as long as before.

All networks in the study are larger than a ViT-B/16. Whether growth works equally well with twelve layers is open.

**To remember.** A saving in operations is a promise for the hours, and it has to be redeemed by a measurement. Until then, plan with less.

Longer runs and a larger saving in “Growing to See”

Two further experiments of the study show how far its result reaches.

**Long runs.** The runs in the table above have about 160 epochs with MAE. With ten times as many steps and growth over the whole run, the grown ViT-L/16 reached 75.1 against 75.2 [Mamaghan et al. 2026, Table 15], at 80% of the operations. In the test with nearest neighbours, it was ahead by eight points, 58.0 against 50.0%. With the recipe that had been better in the short runs, the grown network was ahead of its own baseline in all four tests, by half a point in the linear one. In runs of this length, however, that baseline was weaker [Mamaghan et al. 2026, Table 15] than the one of the first recipe in all four tests. In the linear test, the grown network reached 75.1% and thus did not surpass the 75.2% of the network of fixed depth with the first recipe. If the growth is restricted to the first tenth of the long run, only 2% of the operations are saved. In this form, one way of copying made a ViT-H/14 almost three points worse [Mamaghan et al. 2026, Table 20] and another three points better. After fine-tuning, all of them were equal, at 86.8%.

**A larger saving.** For the DINO type, a schedule with more saving was tested, too. With 72.5% of the operations, the encoder was slightly worse than the baseline [Mamaghan et al. 2026, Table 11]. With 81%, it was better in the linear test and in segmentation, and about equal with nearest neighbours [Mamaghan et al. 2026, Table 12]. The differences are below one point and come from single trainings, so they hint at a limit between 19 and 27% fewer operations and do not establish it.

**To remember.** The gain by growth depends on the length of the run, on the way of copying, and on the test. Look for all three before a value is transferred.

Who pays for the small network?

This box explains why the same method of growth was credited once with a saving of 55% and once with 18%. The two studies with images trained with labels on ImageNet-1K.

LiGO begins with a finished small network, DeiT-S, and learns a rule that converts its weights into those of the larger DeiT-B, in only 100 steps [Wang et al. 2023, Section 4.1 Experimental Setup]. The large network then needs 55% fewer operations and 52% less time [Wang et al. 2023, Section 4.2 Results and Analysis] to reach 81%. The training of the small network is not included. If it was trained for as many epochs as the large one, it cost about a quarter of the large training. The saving then falls to at most 29%. The authors of a later method, RBDC, added the cost of the small network themselves and obtained only 18% [Henry et al. 2026, Table 2] for LiGO. They do not show the steps. Their value belongs to an accuracy of 81.7% and not 81%, which may explain a part of the difference from ours.

> **Calculation.** LiGO with the small network charged: DeiT-S needs 0.26 of the work of DeiT-B for each image; Cost: (1 − 0.554) + 0.26 = 0.71 of the run from the beginning, a saving of at most 29%

RBDC trains several narrow networks and joins them into a wider one, which begins as a set of separate blocks. All narrow trainings are counted. It reports 37.7% fewer operations [Henry et al. 2026, Section 4.3 Comparison with Network Growth Training Protocols, ‘Comparison on Vision Tran…] and 21.8% less time [Henry et al. 2026, Section 4.3 Comparison with Network Growth Training Protocols, ‘Comparison on Vision Tran…]. Apollo, a method for language models, was tested with a BERT-Base that learned from text without labels. It grows from one layer to twelve [Pan et al. 2024, Experiment, ‘Common setting’] within a single run. Compared with training the full network from the beginning, it saves 42% of the operations and 41% of the time [Pan et al. 2024, Table 4], with similar results in later tasks.

**Figure 8.** Whether the small network is charged decides how much a method of growth saves. Each bar shows the operations as a share of a training from the beginning. For LiGO, the dark part is the small network. The mark shows the value that another group calculated for LiGO. *Try:* switch to a small network that is already paid for. Only the bar of LiGO changes. *Simplified:* the small network is charged with the same number of epochs as the large one, and Apollo’s bar comes from a language model.

**To remember.** If a small network exists anyway, its cost can be disregarded. If it is trained for this purpose, it belongs to the bill.

More capacity in one place: the Jumbo token and registers

This box describes changes to the network that spend work in one place instead of saving it everywhere.

In a Vision Transformer, all tokens have the same width. The Jumbo network makes a single token wider, namely the one that summarises the whole image (Fuller et al. 2025). With three times the width [Fuller et al. 2025, Section 4.1 ImageNet-1K Experiments with Compute-Efficient Baselines], the corresponding part of the layer needs about 4% more work than with one ordinary token. In the encoder of MAE, where only a quarter of the patches is present, it is 16% more. The work of the whole network in use rises by only about 2% [Fuller et al. 2025, Section 4.4 Masked Autoencoding Experiments]. After pretraining with MAE, the accuracy of a ViT-B in the linear test on ImageNet-1K rose from 68.1 [Fuller et al. 2025, Section 4.4 Masked Autoencoding Experiments] to 73.0% [Fuller et al. 2025, Section 4.4 Masked Autoencoding Experiments], the value of a ViT-L. The ViT-L had only half as many epochs [Fuller et al. 2025, Section 4.4 Masked Autoencoding Experiments], and results after fine-tuning are not given. The network is as fast in use as a ViT-B. The training did not become cheaper.

> **Calculation.** Additional work for the wide token in its part of the layer, compared with one ordinary token: 196 patches and one token: (3² − 1) ÷ 197 = 4.1%; 49 patches and one token: (3² − 1) ÷ 50 = 16%

*Registers* are a few additional tokens of ordinary width that are discarded at the end. They remove a defect: in large networks, some patches of the background take on extreme values [Darcet et al. 2023, Abstract]. Four registers cost less than 2% more operations [Darcet et al. 2023, Appendix B Complexity analysis].

**To remember.** A better network at equal cost is also a saving, if a larger network would otherwise have been trained. It has to be compared with this larger network at equal training work.

Cheaper matrices and generated weights

This box covers two further ideas for a smaller bill, neither of which has been tested for self-supervised pretraining in the papers we read.

**Structured matrices.** Most of the work lies in products with large, full matrices. A matrix that consists of small blocks on its diagonal has far fewer entries. With 1,024 rows and 32 blocks, the factor is 32. Products of several such matrices can replace a full one. In a ViT-S/32 trained with labels on ImageNet-1K, this reached the accuracy of the same network with full matrices with 3.8 times less computation [Qiu et al. 2024, Abstract]. The authors found that such layers need different learning rates and starting values [Qiu et al. 2024, Section 1 Introduction].

> **Calculation.** Entries of a square matrix with 1,024 rows: Full: 1,024² = 1.05 million; 32 blocks of 32 × 32: 32 × 32² = 32,768, or 32 times fewer

**Generated weights.** Another network can learn to produce weights, after it has seen many finished networks as examples. The first version, p-diff, usually generated the last two normalisation layers of a small network [Wang et al. 2024, Section 3.3 Ablation Analysis, ‘Where to apply p-diff’]. A successor generates up to 200 million weights in one pass [RPG (NeurIPS 2025), Section 1 Introduction]. It learned from 50 stored versions [RPG (NeurIPS 2025), Section 3.1 Setup] of each network, which had to be trained first, and its results are about as good as theirs. This replaces no pretraining. It describes the neighbourhood of networks that already exist.

**To remember.** A method that needs finished networks as examples does not save their training. Ask what had to exist before the method could begin.

## 6. Less work and less time

**In short.** Less work usually leads to less time, but rarely by the same factor. Hiding patches in MAE saved a factor of 3.3 in work and 2.8 in time. Small images first saved a factor of 2.2 in work and, depending on how the epochs are counted, 1.3 to 1.6 in time. In one published table, a method with 3.8 times less work was not faster at all, although the machines may have differed. The time also contains the loading of the images, the memory traffic, and parts that did not become smaller. A saving in time must therefore be measured, on the own machine and with the own data.

### Published pairs

A few studies report both work and time for the same comparison. Figure 9 collects them. If the time followed the work, both bars would have the same length.

**Figure 9.** Methods that save much work often save much less time. For each method, the upper bar shows by which factor the work became smaller, and the lower bar by which factor the time became smaller. A factor of 1 means that nothing was saved. *Try:* select single rows for the network, the machine, and the baseline. *Simplified:* the rows come from different papers and must not be compared with each other. The two runs of FastDINOv2 may have had different numbers of epochs, and for GreenMIM and HiViT it is not certain that the same GPU was used as for their baseline.

The loss has several causes, and some of the rows show them. Where the authors name no cause, we say so.

- **Something else has to be waited for.** A training step contains more than the passes through the networks. Images have to be loaded and cut, and results have to be exchanged between GPUs. These parts do not become shorter when the network has less to do. Lecture 6 §2 calculates with this effect.
- **The program is irregular.** AFFMAE, the variant of MAE for microscope images from §2, needs 4.7 times less work than MAE and is faster by a factor of 2. [Calculation: AFFMAE table, compared with MAE at 512 pixels: GreenMIM: 274.5 ÷ 71.3 = 3.8 times less work, 76 ÷ 76 = 1.0; AFFMAE: 274.5 ÷ 58.7 = 4.7 times less work, 151 ÷ 76 = 2.0 times the speed; HiViT: 274.5 ÷ 96.7 = 2.8 times less work, 318 ÷ 76 = 4.2 times the speed] Its authors give a reason: the method has to search for neighbouring tokens and collect them from scattered places in memory, and the speed of the memory [Smerkous et al. 2026, Section 5 Discussion and Limitations, ‘Limitations’] can then set the limit.
- **Sometimes no cause is known.** In the same table, GreenMIM needs 3.8 times fewer operations than MAE, but processed the same 76 images in each second [Smerkous et al. 2026, Table 3]. The authors do not say why. The table also does not name the GPU, and the appendix says that GreenMIM and HiViT were pretrained on a different one [Smerkous et al. 2026, Section 7.3 Pre-Training Configurations] than MAE and AFFMAE. Whether the speeds were also measured there, we could not determine.
- **The parts run one after the other.** RBDC (box in §5) saved 38% of the operations and 22% of the time, because its narrow networks were trained one after the other [Henry et al. 2026, Section 4.3 Comparison with Network Growth Training Protocols, ‘Comparison on Vision Tran…] in the present program.

There are also exceptions in the other direction. HiViT, in the same table as GreenMIM, has 2.8 times less work and is 4.2 times faster than MAE. FLIP with half of the patches saved as much time as work. Regular programs can thus reach the full factor and perhaps exceed it, although the caution about the machine applies to HiViT as well.

**To remember.** The factor of the work is an estimate for the factor of the time, with errors in both directions. It tends to be too optimistic where the memory access becomes irregular or where the network is not the slowest part.

### A quarter of the tokens and a tenth of the time

The most striking example comes from FastDINOv2. In a series with ViT-S/16 on 100 classes, all runs had 200 epochs, and only the share of the small images was changed (Zhang et al. 2025):

|     Small images | Large images |                   Hours on one GPU | Linear test |
|-----------------:|-------------:|-----------------------------------:|------------:|
| 0% of the epochs |         100% | 22.3 [Zhang et al. 2025, Table 11] |       73.9% |
|              75% |          25% | 20.4 [Zhang et al. 2025, Table 11] |       78.1% |
|             100% |           0% | 20.1 [Zhang et al. 2025, Table 11] |       69.7% |

In the last row, every image has a quarter of the tokens. The training takes only 10% less time. The paper does not explain this. It also does not fit another table of the same paper, for the same type of GPU, in which small images first reach 78% after 13.1 hours [Zhang et al. 2025, Table 12] and not after about 20. The 10% are therefore uncertain. If they are right, our reading is that the network was not the slowest part: the network is small, only 40 images were processed in each step, and every image has to be loaded and cut into ten views regardless of their size. On another type of GPU, the same paper found more: with small images for most of the time, one epoch became 28% shorter.

> **Calculation.** Time at equal epochs, ViT-S/16 on ImageNet-100: Small images throughout: 20.1 ÷ 22.3 = 0.90; Small images for 75% of the epochs: 20.4 ÷ 22.3 = 0.91

> **Calculation.** Time for each epoch in the first comparison: 24 h ÷ 250 = 5.8 min, 13.9 h ÷ 200 = 4.2 min

The table contains a second message, which favours the method. At equal epochs and almost equal time, small images first gave a *better* encoder, by four points. The advantage of the plan was here not the shorter epoch, but that fewer epochs were needed for a good result.

**To remember.** A method can fail to save time in each epoch and still shorten the run, because fewer epochs suffice. Compare whole runs up to the same quality, and look at both effects separately.

### Measuring before planning

The used share of the peak, by which Lecture 1 §4 converted work into hours, does not remain the same when a method changes the work. A plan that uses the same 35% before and after assumes that the whole saving arrives.

**The group** therefore measures twice, for a few hundred steps each: the ordinary recipe, and the recipe with small images. If the ratio of the times is clearly smaller than the ratio of the work, 431 to 110 in the first phase, it looks for the slowest part. A simple test helps here. It repeats the measurement with images that are already in the memory of the GPU. If the recipe with small images becomes faster and the ratio larger, the loading was a limit for it, even if the ordinary recipe is as slow as before. If both become faster, the loading limited both. The saving can then only be obtained with a faster supply of images (see Lecture 6 §3).

Memory is a saving of its own. In the phase with small images, FastDINOv2 needed 9.5 instead of 33.5 GB [Zhang et al. 2025, Section 4.8 Extending to ViT-B and ImageNet-1K: Balancing Efficiency and Robustness] on each GPU, with a ViT-B and 128 images on each. Free memory can be used for more images in each step, which fills the GPU better. Whether larger steps harm or help the quality has to be tested again. In FLIP they helped (§2). In its smaller experiment, with a ViT-S/16 on 100 classes, FastDINOv2 tried steps with 60 instead of 40 images in the first phase and raised the learning rate in proportion [Zhang et al. 2025, A.1 Constant Batch Size Ensures Training Stability]: the training took 12.3 instead of 13.9 hours, and the accuracy was 78.1 instead of 78.4% [Zhang et al. 2025, Table 8].

**To remember.** Report three numbers for every saving: operations, seconds for each step, and quality at the end. The first can be calculated. The other two can only be measured.

Merging tokens after pretraining

This box describes a well-known method that saves work in use and in fine-tuning, and that has not been used for pretraining in the papers we read.

Token merging, or ToMe, does not remove tokens but combines similar ones (Bolya et al. 2022). In every layer, it replaces a fixed number of pairs [Bolya et al. 2022, Section 3 Token Merging, ‘Strategy’] by their averages, so the sequence becomes shorter from layer to layer. In the attention, a combined token counts as many times as it contains patches. With a ViT-L and a ViT-H on large images, trained with labels or weak labels, this doubled the number of images processed in each second at a loss of 0.2 to 0.3 points [Bolya et al. 2022, Abstract], without any further training. Smaller networks lost 4 to 5 points [Bolya et al. 2022, Section 4.2 Model Sweep, ‘Supervised Models’] at double speed. This is the same direction as in §3. The method has also been applied to a finished network that generates images, with up to twice the speed [Bolya and Hoffman 2023, Abstract] of the unchanged network. In fine-tuning after MAE, the epochs became about twice as fast [Bolya et al. 2022, Section 4.2 Model Sweep, ‘Self-Supervised Models’], and for a ViT-B, a loss of 1.7 points remained.

AdaMerge chooses the pairs more carefully and spares conspicuous regions (Lee et al. 2026). With a ViT-B/16 on ImageNet-1K and 23% fewer operations, it kept 84.1%, and ToMe 82.5% [Lee et al. 2026, Section 5.2 Throughput–Accuracy Trade-off, ‘FLOPs–Accuracy (Figure 3 Left)’]. The careful choice costs 5 to 9% of the speed of ToMe [Lee et al. 2026, Section 5.2 Throughput–Accuracy Trade-off, ‘Speedup–Accuracy (Figure 3 Right)’]. Networks from self-supervised training were not tested [Lee et al. 2026, Section 7 Conclusion].

**Figure 10.** Merging combines uniform regions first, and a conspicuous object keeps its own token for a long time. The picture shows the artificial scene after 24 layers, with four merged pairs in each. Every outlined region is one token, in its average colour. *Try:* merge eight pairs in each layer. Six tokens remain, and the animal has been combined with the ground or the sky. *Simplified:* similarity is measured on the colours of the patches, whereas ToMe compares internal quantities of a trained network.

**To remember.** Merging keeps a trace of every patch, while removal does not. It is a tool for using a finished encoder more cheaply, and its use in pretraining is an open question.

## 7. Summary

**In short.** The work for one image falls with fewer tokens or with a smaller network. Both are used mainly at the beginning of training, and the last phase takes place under the later conditions. For self-supervised training on photographs, removing patches in MAE is well established, small images first are promising, and growth is little tested. No saving should enter a plan of hours before its time has been measured.

- **Work is tokens times size of the network,** as long as an image has a few hundred tokens. Then the attention causes only a few per cent. Networks that keep all their tokens, such as MAE’s decoder or a teacher, limit the saving (§1).
- **Leaving patches out** makes a step of MAE 2.4 times cheaper with the network of the group than computing all patches in the encoder, and it gave a better encoder than computing placeholders for the hidden ones. In recipes with views, patches can be removed from the student, more at the beginning than at the end (§2).
- **Small images first** have the largest reported saving: about ten times fewer GPU-hours in training with captions with a ViT-L/14, where the hours of the two runs were determined in different ways. For self-supervised training with a ViT-B/16, it was 1.6 times less time at a loss of 1.6 points, possibly with fewer epochs (§3).
- **Whole images were the better input in use,** even after training on parts, in the one direct comparison, which used captions. Placeholders harm the encoder, and a short last phase in full size reduces the remaining difference (§4).
- **Growing networks** saved 14 to 25% of the operations for the network sizes ViT-L and ViT-H. Against a better tuned baseline, most of the improvement in the linear test disappeared, but not in the other tests. Times were not reported (§5).
- **The saved time is usually smaller than the saved work,** by an amount that depends on the machine and the program (§6).

| Method                                                                   | Factor in work | Factor in time                   | Quality                                                                                                | Tested in self-supervised training on images? |
|:-------------------------------------------------------------------------|:---------------|:---------------------------------|:-------------------------------------------------------------------------------------------------------|:----------------------------------------------|
| Hide 75% in MAE                                                          | 3.3 (ViT-L)    | 2.8                              | better than with placeholders                                                                          | yes, standard                                 |
| Fewer and larger patches in recipes with views, weakened towards the end | 2.5 to 4       | not reported                     | equal in two tests, in a third about one point lower with two recipes and half a point higher with one | yes, one study, ViT-B                         |
| Small images in the first 75% of the epochs                              | 2.2 (ViT-B)    | 1.6, perhaps 1.3 at equal epochs | −1.6 points                                                                                            | yes, one study                                |
| Small images, then a short full-size phase, with captions                | not reported   | 10 (hours of different origin)   | +0.5 and −3.2 points in two tests                                                                      | no, training with captions                    |
| Growing depth, MAE                                                       | 1.3 (ViT-L)    | not reported                     | equal or better with the best way of copying, partly worse with others, and dependent on the baseline  | yes, one study, ViT-L and ViT-H               |

**The decision of the group.** MAE already hides three quarters of the patches, and its decoder causes more than half of the work. Growth of the encoder would save only 11% there, and growth of the decoder as well has been tested once. The group therefore leaves MAE as it is.

The group will use its encoder with fixed weights and few labels, and for this use the DINO type is the better candidate. If the encoder were to be fine-tuned, MAE would be the cheaper choice (see Lecture 2 §7). The DINO type is also the expensive recipe. For this, the group tries small images in the first three quarters of the epochs. By its own count, this saves 56% of the work, whereas removing three quarters of the patches of the student’s large views would save 37%, and no time was reported for it (§2, §3). Both have a risk for the group: removed patches can hide a small animal completely, and in a small image, a distant animal shrinks to one patch. The choice is therefore a trial and no final decision.

**The plan.** The group calculates with 850 GPU-hours for 100 epochs (§3), and first measures the time for a few hundred steps of both phases. It also wants a comparison: the same recipe without small images, with equal hours. Two runs of 850 hours do not fit into the week. Both fit if they are shorter, for example 70 epochs with small images first and 54 without, at about 600 hours each. This requires a used share of at least 31%, measured with the ordinary recipe on images of full size. With small images, the plan itself expects a lower share, because less time than work is saved. The tests before the runs and a reserve are not yet included (see Lecture 6 §7).

> **Calculation.** Two runs of equal length, small images first at 850 hours for 100 epochs: Small images first: 70 epochs × 8.5 = 595; Ordinary recipe: 54 epochs × 10.97 = 592; Sum: 1,187 of 1,344, so 157 hours remain

> **Calculation.** Least used share at which both runs fit into the week: 1,187 × 35% ÷ 1,344 = 30.9%

Both encoders are tested on labelled photographs in three groups by the size of the animal. If the small animals suffer, the last phase has to be longer or the first images larger, and a part of the saving is lost. With one run each, a difference below about one point is undecided, and the result holds for runs of about 600 hours. In a longer training, the ordinary recipe could catch up.

The group has thereby reduced the work for one image. It has not yet asked whether the objective itself needs a teacher and ten views. This is the subject of Lecture 4.

**To remember.** Save early, end under the later conditions, measure the time, and test the smallest objects separately.

## 8. Open questions

- **Does an encoder learn small objects from parts of images?** We found no study that varies the share of hidden patches or the image size in self-supervised training on photographs and reports the quality by object size. The microscope study in §2 and §6 is the closest: there, hiding three quarters was worse than hiding half, and networks with a fixed coarse grid were worse on thin structures [Smerkous et al. 2026, Section 4.3 Main Results] than MAE.
- **Does the law of the larger networks hold without captions?** It decides whether a group with a ViT-B can expect the savings that were published for large networks.
- **How much time does growth save?** The operations were counted, the hours were not reported. A measurement on one machine would answer the question.
- **Do the savings add up?** Fewer patches, small images, and growth all rely on the first part of training being less demanding. Even in counted work, the combination saves less than the product of the single factors suggests, because the savings fall into the same early phase. For the group’s DINO type with small images first, growth would save only 14% of the remaining work and not 25%. [Calculation: Growth added to small images first, DINO type of the group: Growth: half of the layers in the first half of the steps; 0.5 × 55 + 0.25 × 110 + 0.25 × 431 = 163 GFLOP; 163 ÷ 190 = 0.86; Of the ordinary 431: 0.38, and not 0.44 × 0.75 = 0.33] Whether the losses of quality add up is not known. Lecture 6 §6 takes up this question.
- **Who finds the right moment for the change?** The end of the first phase was fixed in advance in the studies on images. The authors of FastDINOv2 name this as a limitation [Zhang et al. 2025, Section 5 Limitations, Future Work, and Conclusion].

**To remember.** A small group with labelled photographs can contribute to the first question with a few trainings of moderate size. Two single runs show only a large difference, so each setting should be repeated. It is also the question that matters most for its use.

## 9. Check yourself

**Explain**

1.  Why does half the number of tokens save half of the work for a photograph, but more than half for a long video?
2.  Why was the MAE encoder without placeholders not only cheaper but also better?
3.  An encoder was trained with a quarter of the patches. A colleague wants to use it on a random quarter as well, “because it is used to it”. What do you answer?

**Estimate**

4.  The group considers hiding 90% instead of 75% of the patches in MAE. The encoder then needs 3.6 GFLOP for one forward pass, and the decoder still 10.55. By what factor does the work for one image fall compared with 57 GFLOP?
5.  A growing ViT-B/16 has 4 of its 12 layers in the first third of the steps and all of them afterwards. What share of the encoder’s work remains? What share of the whole step of MAE?
6.  An animal covers one patch of 196. With what probability is it missing if a random quarter of the patches is kept? How large is it in an image of half the side length?

**Diagnose**

7.  A paper announces: “Four times fewer FLOPs, with equal accuracy.” The training time is not mentioned. In your own trial, the step becomes only 1.2 times faster. Name three possible reasons.
8.  A method hides half of the patches and becomes better than the baseline. Its steps contain twice as many images, “at equal memory”. What was compared, and which experiment is missing?
9.  A growing network beats a network of fixed depth by three points. The paper used the same learning rate for both. Why is this not yet sufficient?

**Decide**

10. The group could combine MAE with images of 160 pixels in the first phase, which needs 29 GFLOP for one image instead of 57. Would you plan with half of the hours for this phase? What do you do first?
11. For an application, the group has to find large animals only. For another, it has to find birds in the treetops. Which savings of this lecture would you use in each case?

Answers

1.  For a photograph, the attention contributes only a few per cent, and the rest is proportional to the tokens. With thousands of tokens, the part with $N^2$ becomes large, and half the tokens reduce it to a quarter (§1).
2.  Because placeholders never occur in whole images. With them, the encoder adapts to an input that it does not meet later (§4).
3.  That the additional information outweighed the unfamiliar number in the study with captions: whole images were better by three points and more than a single part. For the own encoder, this can be tested in minutes (§4).
4.  3 × (3.6 + 10.55) = 42 GFLOP, so by a factor of 1.35. The decoder now causes three quarters of the work. Hiding more hardly helps, and the quality may suffer (§1, §2).
5.  Encoder: ⅓ × ⅓ + ⅔ = 0.78. Whole step: (0.78 × 8.59 + 10.55) ÷ 19.14 = 0.90. Only a tenth is saved (§5).
6.  With probability 0.75. At half the side length, it covers a quarter of a patch, so it is present whenever the whole photograph is used, but with a quarter of its pixels. A view that is cut beside the animal misses it at any size (§2, §3).
7.  The loading of the images may set the limit, the removed operations may belong to parts that ran fast before, or the new method may read scattered places in memory. In addition, the factor of four may refer to one of several networks (§1, §6).
8.  Two things were changed at once, the hidden patches and the size of the step. A run with hidden patches and steps of the old size is missing, as is a baseline with the larger steps, if the memory allows it (§2).
9.  The best learning rate, and its course during training, can differ between the two. The baseline has to be tuned with the same effort. In “Growing to See”, tuning both reduced the advantage in the linear test from 3.4 to 0.5 points (§5).
10. No. The work of the phase is halved, but the time only if the network is the slowest part. First, measure the seconds for each step at both sizes. For MAE with small images first, one study found 16% less time for the whole run (§3, §6).
11. For large animals, small images first with a short last phase, and possibly even smaller images in use. For birds, no strong reduction of the image size, and a test by object size before any of the savings is adopted. Random removal of patches is less risky than removal in blocks, because it more often leaves a part of a small object visible (§2, §3). The trial of the group in §7 takes the risk of small images knowingly, and therefore tests by object size.

**To remember.** Most answers follow from two calculations: the share of the network that became cheaper, and the share of the time that this network takes.

## 10. Limits of the evidence

**In short.** The counts of work are reliable for the network itself. The strongest savings were reported for training with captions or for large networks. For self-supervised training on photographs with a ViT-B, each method rests on one or two studies with single runs. None of them contains photographs like those of the group.

- **The group is made up,** and its hours are calculated with an assumed used share of 35% (see Lecture 1 §4).
- **The formula counts only the Transformer layers.** The preparation of the images, the last layers that compute the scores, and the update of the weights are missing. Most of this does not become cheaper, so our factors are rather too high than too low.
- **Single runs.** For the pretraining runs compared in this lecture, the papers report no repetitions, as far as we read them. The spreads in the tables come from the tests. Differences of less than about one point are therefore undecided.
- **The hours of OpenCLIP and CLIPA-v2** were determined in different ways.
- **FastDINOv2** gives two different numbers of epochs for its baseline.
- **AFFMAE** compares methods that were partly trained on different GPUs, and with images from one microscopic application. Its authors compare their own method with others.
- **The savings of the study with three recipes** are counted under the assumption that the work is proportional to the tokens. Times are not given.

**To remember.** The direction of the results is credible for encoders that are used without further training: save early, and end under the later conditions. The size of the factors is not transferable without a measurement of your own.

Table of evidence

| Result                                    | Source                              | Kind of evidence                                          | Cases                                       |
|:------------------------------------------|:------------------------------------|:----------------------------------------------------------|:--------------------------------------------|
| Factors in work for the group             | ours                                | calculation by formula                                    | ViT-B/16, ViT-L/16                          |
| MAE 2.8 times faster without placeholders | He et al. 2021                      | measured, 800 epochs                                      | ViT-L, one run                              |
| Hiding patches with captions              | Li et al. 2022                      | measured, 6.4 epochs                                      | ViT-L/16, single runs                       |
| Fewer tokens in recipes with views        | Lin et al. 2024                     | own comparison at counted work                            | ViT-B, three recipes, one run each          |
| Ten times fewer GPU-hours with captions   | Li et al. 2023a                     | hours of others against own estimate                      | ViT-L/14, one pair of runs                  |
| Large networks lose less                  | Li et al. 2023a and 2023b           | two series of one group                                   | four networks, with captions                |
| Small images first, 1.6 times less time   | Zhang et al. 2025                   | measured                                                  | ViT-B/16, one pair of runs, epochs unclear  |
| Changing image size in MAE                | Wu et al. 2024                      | measured                                                  | ViT-B/16, six schedules, one run each       |
| 8.4 times less time for videos            | Assran et al. 2025                  | against a projection                                      | ViT-g, long run never trained               |
| Growth saves 14 to 25% of the operations  | Mamaghan et al. 2026                | counted, equal steps                                      | ViT-L and ViT-H, preprint, single trainings |
| Growth with labels                        | Wang et al. 2023, Henry et al. 2026 | counted and measured                                      | DeiT-B, different ways of counting          |
| Less work without less time               | Smerkous et al. 2026                | measured speeds, GPU not named                            | images of a microscope, preprint            |
| A quarter of the tokens, 10% less time    | Zhang et al. 2025                   | measured, but in conflict with another table of the paper | ViT-S/16, 100 classes                       |

## Further reading

- He et al., *Masked Autoencoders Are Scalable Vision Learners* (2021): Section 4.1, with the experiments on the share, the placeholders, and the time (He et al. 2021).
- Li et al., *Scaling Language-Image Pre-training via Masking* (2022): Table 1, for its separation of removed patches, larger steps, and the last phase (Li et al. 2022).
- Li et al., *CLIPA-v2* (2023): a short paper. Its Table 4 is a good exercise in comparing rows (Li et al. 2023a).
- Zhang et al., *FastDINOv2* (2025): the most direct test of small images in a recipe of the DINO type (Zhang et al. 2025).
- Lin et al., *Accelerating Augmentation Invariance Pretraining* (2024): why a strong reduction helps early and harms late (Lin et al. 2024).
- Mamaghan et al., *Growing to See* (2026): read the main table together with the experiments on the learning rate in Appendix C (Mamaghan et al. 2026).

Papers read and notes

**Sources.** FastDINOv2, the study of three recipes with views, and “Growing to See” were read, except for the analyses of attention in the third. Of the other papers, the passages on method, cost, and evaluation were used.

**Where sources disagree with themselves.** In the description of the experiments of FastDINOv2 on ImageNet-1K, the ordinary run has 250 epochs and the new one 200 [Zhang et al. 2025, Section 4.1 Datasets and Training Setup, ‘Model and Training Details’]. In the section on ImageNet-1K, both have the same number [Zhang et al. 2025, Section 4.8 Extending to ViT-B and ImageNet-1K: Balancing Efficiency and Robustness], and a table on memory lists 200 epochs for the ordinary run [Zhang et al. 2025, Table 7]. It calls its saving on 100 classes 1.44 times, whereas the hours in its table give 1.7. For V-JEPA 2, the text describes 252,000 steps in total, and a figure caption adds the last 12,000 to them. We used the text.

**Operations.** Papers count differently. PatchDropout, ToMe, and AdaMerge count a multiplication and an addition as one operation, so their absolute numbers are half as large as ours. Ratios are not affected.

**Comparisons in training with captions.** The table of CLIPA-v2 contains two further pairs. For ViT-H/14 on LAION-2B, it lists 216,712 [Li et al. 2023a, Table 4] and 8,640 GPU-hours [Li et al. 2023a, Table 4], a factor of 25 with 2.4 times fewer samples. For ViT-L/14, a further phase with 336 pixels adds 512 hours and raises the result to 80.3% [Li et al. 2023a, Table 4].

> **Calculation.** CLIPA-v2 against OpenCLIP, ViT-H/14 on LAION-2B: GPU-hours: 216,712 ÷ 8,640 = 25; Samples: 32.0 ÷ 13.4 = 2.4

**FLIP in factors.** With 75% hidden, the work fell by a factor of 3.6 and the time by 3.0. The savings of RBDC correspond to factors of 1.6 and 1.3.

> **Calculation.** FLIP with 75% hidden: Work: 1 ÷ 0.28 = 3.6, time: 1 ÷ 0.33 = 3.0

> **Calculation.** RBDC, from savings to factors: Work: 1 ÷ (1 − 0.377) = 1.6, time: 1 ÷ (1 − 0.218) = 1.3

**A note on the average.** The operations that FastDINOv2 reports are an average over the two phases. A count in tokens gives almost the same ratio.

> **Calculation.** Average work for one image, in tokens: 75% of the epochs with a quarter of the tokens, 25% with all: 0.75 × 0.25 + 0.25 = 0.44; Reported: 219.92 ÷ 493.76 = 0.45

## References

- Assran et al. 2025. V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. https://arxiv.org/abs/2506.09985
- Beyer et al. 2022. FlexiViT: One Model for All Patch Sizes. https://arxiv.org/abs/2212.08013
- Bolya and Hoffman 2023. Token Merging for Fast Stable Diffusion. https://arxiv.org/abs/2303.17604
- Bolya et al. 2022. Token Merging: Your ViT But Faster. https://arxiv.org/abs/2210.09461
- Darcet et al. 2023. Vision Transformers Need Registers. https://arxiv.org/abs/2309.16588
- Dehghani et al. 2023b. Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution. https://arxiv.org/abs/2307.06304
- Fuller et al. 2025. Thicker and Quicker: A Jumbo Token for Fast Plain Vision Transformers. https://arxiv.org/abs/2502.15021
- He et al. 2021. Masked Autoencoders Are Scalable Vision Learners. https://arxiv.org/abs/2111.06377
- Henry et al. 2026. Recursive Block-Diagonal Coupling for Resource-Efficient Training of Vision Models. https://arxiv.org/abs/2605.23656
- Huang et al. 2024. Stochastic Layer-Wise Shuffle for Improving Vision Mamba Training. https://arxiv.org/abs/2408.17081
- Kim et al. 2025. SapiensID: Foundation for Human Recognition. http://openaccess.thecvf.com/content/CVPR2025/papers/Kim_SapiensID_Foundation_for_Human_Recognition_CVPR_2025_paper.pdf
- Kuhn et al. 2026. LeVJEPA: Efficient &amp; Scalable Video Pretraining without the Heuristics. https://arxiv.org/abs/2608.27395
- Lee et al. 2026. AdaMerge: Salience-Aware Adaptive Token Merging for Training-Free Acceleration of Vision Transformers. https://arxiv.org/abs/2605.27465
- Li et al. 2022. Scaling Language-Image Pre-training via Masking. https://arxiv.org/abs/2212.00794
- Li et al. 2023a. CLIPA-v2: Scaling CLIP Training with 81.1% Zero-shot ImageNet Accuracy within a $10,000 Budget; An Extra $4,000 Unlocks 81.8% Accuracy. https://arxiv.org/abs/2306.15658
- Li et al. 2023b. An Inverse Scaling Law for CLIP Training. https://arxiv.org/abs/2305.07017
- Li et al. 2026. Foreground-Aware Dataset Distillation via Dual-Path Patch Selection. https://arxiv.org/abs/2601.02727
- Lin et al. 2024. Accelerating Augmentation Invariance Pretraining. https://arxiv.org/abs/2410.22364
- Liu et al. 2022a. PatchDropout: Economizing Vision Transformers Using Patch Dropout. https://arxiv.org/abs/2208.07220
- Liu et al. 2022b. MixMAE: Mixed and Masked Autoencoder for Efficient Pretraining of Hierarchical Vision Transformers. https://arxiv.org/abs/2205.13137
- Liu et al. 2026. OpenVision 2 : A Family of Generative Pretrained Visual Encoders for Multimodal Learning. https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_OpenVision_2_A_Family_of_Generative_Pretrained_Visual_Encoders_for_CVPR_2026_paper.pdf
- Mamaghan et al. 2026. Growing to See: Efficient Pretraining of Self-Supervised Vision Transformers. https://arxiv.org/abs/2610.16817
- Pan et al. 2024. Preparing Lessons for Progressive Training on Language Models. https://arxiv.org/abs/2401.09192
- Qiu et al. 2024. Compute Better Spent: Replacing Dense Layers with Structured Matrices. https://arxiv.org/abs/2406.06248
- RPG (NeurIPS 2025). Scaling Up Parameter Generation: A Recurrent Diffusion Approach. https://proceedings.neurips.cc/paper_files/paper/2025/file/85de6d4171114a24a083b5cdbc49091f-Paper-Conference.pdf
- Siméoni et al. 2025. DINOv3. https://arxiv.org/abs/2508.10104
- Smerkous et al. 2026. AFFMAE: Scalable Vision Pre-Training for High-Resolution Microscopy Segmentation on Desktop Hardware. https://arxiv.org/abs/2602.16249
- Touvron et al. 2019. Fixing the train-test resolution discrepancy. https://arxiv.org/abs/1906.06423
- Tschannen et al. 2025. SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features. https://arxiv.org/abs/2502.14786
- Wang et al. 2023. Learning to Grow Pretrained Models for Efficient Transformer Training. https://arxiv.org/abs/2303.00980
- Wang et al. 2024. Neural Network Diffusion. https://arxiv.org/abs/2402.13144
- Woo et al. 2023. ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders. https://arxiv.org/abs/2301.00808
- Wu et al. 2024. DailyMAE: Towards Pretraining Masked Autoencoders in One Day. https://arxiv.org/abs/2404.00509
- Zhang et al. 2025. FastDINOv2: Frequency Based Curriculum Learning Improves Robustness and Training Speed. https://arxiv.org/abs/2507.03779
