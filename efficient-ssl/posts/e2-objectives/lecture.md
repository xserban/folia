# Objectives and collapse

Source: https://xserban.github.io/folia/efficient-ssl/posts/e2-objectives/ · Version 0.25 (2026-12-31) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Balestriero and LeCun 2025, Section 2.3 The Need for Actionable Theory], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains why an objective of self-supervised learning needs protection against useless solutions, what each kind of protection costs, and what is known about the results at equal cost. The lecture builds on Lecture 1, which introduces the recipes, the count of operations, and the tests, and it uses a result of Lecture 3.*

## Introduction

Many methods of self-supervised learning ask for agreement. A network sees two sections of the same photograph, or a part of it and the whole, and it is trained until its outputs agree. The idea is that an output can only be the same for both if it describes what they have in common, such as the animal in the picture.

There is a much easier way to agree. A network that produces the same output for every photograph agrees with itself perfectly, and it has learned nothing. This useless solution is called collapse. An objective that rewards only agreement is satisfied by it completely.

Every working method of this kind therefore contains something else that prevents collapse. It may be a second network, a comparison with other images, or a condition on the outputs. This addition has a price, which can consist of computation, of memory, or of attention: settings that have to be right, and a loss that no longer shows whether the training is going well. This lecture asks what the price is, which parts of it can be avoided, and what is known about the result when the cost is equal.

**Running example.** The made-up group of Lecture 1 owns 10 million unlabelled photographs from wildlife cameras and has 1,344 GPU-hours, one week on eight A100 GPUs. A recipe of the DINO type with a ViT-B/16 needs 431 GFLOP for one image, and 100 passes over the photographs take 1,097 GPU-hours (see Lecture 1 §4). A part of this work goes into a teacher whose only product is the target. The group has read that recent objectives need no teacher and are “three times faster”. It would like to know whether this applies to its case.

An open DINOv3 model with the same network, a ViT-B/16, exists. This lecture assumes that the tests of Lecture 2 §7 have failed, so that the group trains an encoder of its own.

**Outline.** §1 describes collapse. §2 goes through the usual safeguards and their price. §3 replaces the teacher by a condition on the outputs, and §4 shows why this pays off most with videos. §5 keeps a teacher but freezes it. §6 asks what the target should be, and §7 takes it from captions. §8 compares objectives at equal cost, as far as this has been done, and ends with a table for decisions.

**To remember.** Ask two questions about every objective: what prevents the network from giving the same output for all images, and what does this cost?

## 1. Agreement and its useless solution

**In short.** If a network is rewarded only for giving similar outputs to two views of an image, a constant output is a perfect solution. Training really finds this solution when nothing prevents it: in experiments, the accuracy then falls to the level of guessing. The loss of agreement does not reveal it, because it is excellent in this case. There is also a partial form, in which the outputs still differ, but only in a few directions.

### What agreement asks for

Take a photograph of a deer and cut two overlapping sections from it, with slightly different colours. Such sections are called views. An encoder turns each view into a vector, its embedding. The objective is the squared distance between the two vectors, averaged over many photographs, and the training makes it small.

This is a sensible wish. The two views differ in position, size, and colour, and they share the deer. An encoder that ignores the differences and keeps the common content fulfils the wish. Methods that work in this way are called joint-embedding methods. The DINO type belongs to them, and so does I-JEPA in a wider sense: there, the output for the visible part has to agree with the description of the hidden part.

In supervised training, the labels do a second job that is easily overlooked. They pull the images of one class together, and they also keep the classes apart [Balestriero and LeCun 2025, Section 2.3 The Need for Actionable Theory]. A network that gave the same answer for all images would have a high loss. When the labels are removed, only the pulling together remains.

**To remember.** Agreement says which outputs should be close to each other. It does not say that any outputs should be far apart. Without labels, something else has to say it.

### Complete and partial collapse

If an encoder maps every image to the same vector, the distance between two views is zero. The loss has reached its lowest possible value. As the authors of BYOL put it, a constant output is “always fully predictive of itself” [Grill et al. 2020, Section 3 Method]. This is *complete collapse*.

There is a less visible form, *partial collapse*. The embeddings may still differ, but only along a few directions, while all other directions of the space are unused. In the literature, this is called *dimensional collapse* [Jing et al. 2021, Abstract]. An encoder with 768 output numbers of which only ten carry information can distinguish far fewer things than its size suggests. The loss does not show this form either. It is zero as soon as the two views of each image agree, however few directions are left.

**Figure 1.** The loss falls to zero while the cloud of outputs shrinks. Each point is the output for one image, reduced to two numbers. One panel shows the cloud, the other the loss for agreement alone. The figure opens after ten steps, when the cloud has shrunk to about a tenth of its width. *Try:* go back to step 0 and forward again. Then choose the collapse onto a line. The two views now differ in the vertical direction only, and only this direction shrinks. The loss again falls to zero, although the cloud keeps its full width. *Simplified:* a small calculated example with a linear encoder.

**To remember.** Collapse has degrees. A test for it has to look at all directions of the outputs, not only at whether two images give different vectors.

### Does training find it?

A bad solution might exist without being reached. The experiments leave no doubt. The authors of BYOL trained a ResNet-50 for 300 epochs on ImageNet-1K, with three runs for each setting [Grill et al. 2020, Section 5 Building intuitions with ablations], and tested the fixed encoder with a linear classifier. Lecture 1 §2 describes this linear test. With their complete method, the accuracy was 72.5% [Grill et al. 2020, Table in Section 5 Building intuitions with ablations, ‘Bootstrapping’]. When the target came from the network in training itself and not from a slowly changing copy, it was 0.3% [Grill et al. 2020, Table in Section 5 Building intuitions with ablations, ‘Bootstrapping’]. With 1,000 classes, guessing gives 0.1%.

DINO shows the same with a ViT-S/16 on ImageNet-1K. When its teacher was replaced by an exact copy of the network in training, with nothing else changed, the accuracy in the linear test fell from 76.1 to 0.1% [Caron et al. 2021, Table 7]. One detail of these methods is thus no refinement but a condition for learning anything.

The loss gives no warning. In supervised training, a loss near zero means that the network has understood the training set, and a network that ignores its input is easily recognised: with 1,000 equally frequent classes, its loss cannot fall below 6.9. With agreement alone, the most useless network reaches the smallest possible loss, just as an ideal one does. The makers of a video method say it in general terms: for this family, the loss is typically uninformative about the quality [Li et al. 2025, Section 4 Experimental Results, ‘SALT enables interpretable model selection’].

> **Calculation.** Smallest loss of a network that ignores the image: With 1,000 equally frequent classes, the best constant answer is 1/1,000 for each; Cross-entropy: ln 1,000 = 6.9

**The group** has fixed cameras, so two views of a photograph share the clearing as well as the animal. An encoder that recognises only the camera would give outputs that agree and also differ widely between images. It would not have collapsed, and it would be useless for species. A test with labels is therefore needed in addition to a look at the spread.

**To remember.** Do not judge a training of this kind by its loss alone. Test the fixed encoder at regular intervals with a small labelled set, and record how widely the outputs vary. The first shows whether the outputs are useful, the second whether they collapse.

### What the methods have in common

Most methods of this lecture consist of two parts:

$$
\text{method} \;=\; \text{agreement} \;+\; \text{something against collapse} .
$$

The second part can be a term of the objective, or it can act only on the course of the training, as a slowly moving teacher together with a predictor does. A second group of methods needs no such part. Its target is fixed, for example the pixels of the image, and a constant output then has a high loss. The table lists the first group above and the second below.

| Against collapse                                                                  | Example                 | Where the price lies                                     |
|:----------------------------------------------------------------------------------|:------------------------|:---------------------------------------------------------|
| Outputs of different images must differ                                           | SimCLR, CLIP            | many images in each step                                 |
| A slow copy provides the target, together with a predictor or balanced categories | BYOL, I-JEPA, DINO type | a second network, a loss that says little                |
| Outputs must fill the space evenly                                                | VICReg, LeJEPA          | an additional term and its weight                        |
| Not needed: the target is the image or its caption                                | MAE, CapPa              | a decoder. Pixels also contain details that nobody needs |
| Not needed: a fixed network provides the target                                   | SALT                    | this network must be trained first                       |

**To remember.** Ask first whether the target is fixed. If it is not, find the part that prevents collapse. Whoever removes it has to put another one in its place.

#### Why a linear encoder shrinks (research level)

The collapse in Figure 1 can be calculated. Let the encoder be a matrix, $z = Wx$, and let the second view be the first plus random noise $\varepsilon$ with variance $\sigma^2$ in each direction. The expected loss of agreement is

$$
L(W) = \mathbb{E}\,\lVert W(x+\varepsilon) - Wx \rVert^2 = \sigma^2 \lVert W \rVert_F^2 ,
$$

where $\lVert W \rVert_F^2$ is the sum of the squared entries. The gradient is $2\sigma^2 W$, and a step with learning rate $\eta$ multiplies the whole matrix by $1 - 2\eta\sigma^2$. The network does not turn or reorder anything. It only shrinks. With $\eta = 0.1$ and $\sigma^2 = 1$, the factor is 0.8, and after ten steps 0.107 of the matrix remains.

> **Calculation.** Shrinking of the linear encoder: Factor for each step: 1 − 2 × 0.1 × 1 = 0.8; After 10 steps: 0.8¹⁰ = 0.107, after 20 steps: 0.012

This is complete collapse, because the noise is equally strong in every direction. If the views differ only in the vertical direction, only the second column of the matrix shrinks. The loss is then $\sigma^2 (W_{12}^2 + W_{22}^2)$. If the matrix is the identity at the beginning, the loss falls from 1 to 0.01 in ten steps, while the horizontal direction is kept. This is the collapse onto a line in the figure.

It does not help to stop the gradient through one of the two branches, as BYOL and DINO do, if the weights are the same in both. The gradient of the other branch still points towards zero. In a similar simple setting, the shrinking has been proved for this case as well [Tian et al. 2021, Section 2 Two-layer linear model]. The first box of §2 shows what a predictor changes.

The example has a limit. Its outputs lose only their scale, which a linear classifier could restore. That real networks lose their accuracy is shown by the experiments above and not by this model.

**To remember.** Agreement shrinks every direction in which the two views differ, and nothing in it enlarges any direction.

## 2. The usual safeguards and their price

**In short.** The oldest safeguard compares each image with many others, which demands large steps. The most common one is a teacher, a slowly changing copy of the network that provides the target. It costs about a sixth of the work in the DINO type and a third in I-JEPA. A third safeguard balances the answers over many categories. It can replace the slow teacher, but in the experiments the result was then about four points worse. The larger price of the teacher may be hidden: its loss does not say whether the training is going well.

### Comparing with other images

The most direct protection is to demand differences. The two views of the deer should have similar embeddings, and the views of a deer and of an empty clearing should have dissimilar ones. A constant output then has a high loss. This is contrastive learning, and SimCLR is its best-known form for images without captions.

The comparisons are cheap in themselves, because only the finished vectors are compared. But they need many images in each step. With few images, the foreign ones are easy to tell apart, and the task teaches little. In a direct comparison, SimCLR became rapidly worse with smaller steps [Grill et al. 2020, Section 5 Building intuitions with ablations, ‘Batch size’], while BYOL, which compares no images, remained stable between 256 and 4,096 images. Large steps cost memory and not necessarily additional work.

There is a second difficulty. Two foreign images can show the same thing. In the collection of the group, thousands of photographs show the same clearing, and many show the same species. The objective pushes them apart all the same.

**To remember.** Comparing images protects reliably against complete collapse, but not against partial collapse. Its loss has a clear meaning. It is a good choice if large steps fit into the memory and if the images of a step are really different.

### A teacher that moves slowly

The most common solution has already appeared in Lecture 1: a moving teacher. A second network of the same form provides the target. It receives no gradient. After each step, its weights move a small distance towards those of the network in training, the student. If it keeps 99.6% of its own weights each time, it lags about 250 steps behind, and with 99% about 100 (second box).

Why this prevents collapse is less obvious than it sounds. The teacher follows the student, so a collapsed student would sooner or later have a collapsed teacher. The slowness alone is therefore no guarantee. BYOL needs a further part, a small predictor that exists only on the student’s side. With the teacher, but without the predictor, the accuracy was 0.2% [Grill et al. 2020, Table in Section 5 Building intuitions with ablations, ‘Bootstrapping’]. A mathematical analysis found that predictor and stopped gradient are both indispensable [Tian et al. 2021, Section 1 Introduction] in this family. The slowness, however, is not strictly necessary [Tian et al. 2021, Section 1 Introduction] if the predictor learns faster. SimSiam works with a predictor and a stopped gradient, without a slow copy [Chen and He 2020, Abstract].

A completely fixed teacher with random weights is also safe from collapse. In the BYOL study, a student that learned to imitate such a teacher reached 18.8% [Grill et al. 2020, Table in Section 5 Building intuitions with ablations, ‘Bootstrapping’], although the random network itself reached only 1.4% [Grill et al. 2020, Section 3 Method]. This surprising result was the starting point of BYOL: a student can become better than its teacher, and if the teacher then follows, the game can be repeated. §5 returns to the fixed teacher.

**What the teacher costs the group.** The teacher performs a forward pass on the two large views, together 70 of the 431 GFLOP. This is 16%. Without it, 100 passes over the photographs would take 919 GPU-hours and not 1,097. Lecture 1 §3 gives the share for other recipes: 20% with four small views, 25% without small views, and 35% in I-JEPA. In I-JEPA, the student sees only a part of the image, whereas the teacher sees all of it.

> **Calculation.** The teacher’s share in the group’s DINO type: Student: 3 × (2 × 34.9 + 8 × 6.34) = 361 GFLOP; Teacher: 2 × 34.9 = 70 GFLOP; 70 ÷ 431 = 16%

**To remember.** The teacher costs a forward pass on whole images. Its share is large when the student’s own work is small, for example when the student sees only a few patches.

### Balanced categories

The DINO type uses neither foreign images nor necessarily a predictor. The student and the teacher assign each view to one of many thousand self-invented categories, called prototypes. The student has to reproduce the teacher’s assignment. This task has two useless solutions: all images go into the same category, or every image is spread evenly over all.

Two operations on the teacher’s output exclude them. *Centring* subtracts from each category its average over many images, so that no category can win everywhere. *Sharpening* makes the assignment more decided, so that it does not become even. Each of them alone favours one of the two forms of collapse, and together they balance each other [Caron et al. 2021, Section 3.1 SSL with Knowledge Distillation, ‘Avoiding collapse’], provided that the teacher moves slowly. The third box calculates an example.

If the balance is enforced more strictly, the slow teacher becomes superfluous. The authors of DINO tried this with a ViT-S/16 and 300 epochs on ImageNet-1K. They do not report repeated runs:

| Teacher             | How the categories are balanced             |                         Linear test |
|:--------------------|:--------------------------------------------|------------------------------------:|
| slowly moving       | centring                                    | 76.1% [Caron et al. 2021, Table 15] |
| slowly moving       | equal use within each step (Sinkhorn–Knopp) | 76.0% [Caron et al. 2021, Table 15] |
| copy of the student | centring                                    |  0.1% [Caron et al. 2021, Table 15] |
| copy of the student | normalised over the step                    | 72.2% [Caron et al. 2021, Table 15] |
| copy of the student | equal use within each step                  | 71.8% [Caron et al. 2021, Table 15] |

So the slow teacher does two things. It prevents collapse, and this can be done in other ways. It also improves the result, here by about four points. The authors draw the same conclusion [Caron et al. 2021, B Methodology Comparison, ‘Relation to SwAV’]. Whoever removes the teacher should therefore expect not only a saving but also a loss, until the contrary has been measured.

**To remember.** “Not necessary against collapse” does not mean “without effect on quality”. Check both when a method claims to do without a teacher.

### Prices that no table lists

Work is only the visible part of the price. Three others are harder to put into numbers.

First, the loss is hard to interpret. Student and teacher change together, so a falling loss can mean progress or collapse. In the DINO type, the two forms of collapse even look different: if all images fall into one category, the loss goes to zero, and if all answers are even, it stays at about 11. In practice, additional tests accompany the training, and unsuccessful runs are noticed late.

> **Calculation.** Loss of even answers in the DINO type: 65,536 categories with equal probabilities: ln 65,536 = 11.1

Second, there are more settings. How fast does the teacher follow, how sharp is the assignment, how long do these values change at the beginning? The original DINO recipe raises the temperature of the teacher during the first 30 epochs [Caron et al. 2021, Section 3.2 Implementation and evaluation protocols, ‘Implementation details’]. Settings that were found for ImageNet-1K need not fit other data. In the study of Koppula and others, long training of DINO on a large, little curated collection was unstable, and changes of three settings did not help [Koppula et al. 2022, Section 3.3 Dataset Choice and Curation]. Every trial costs GPU-hours that appear in no paper.

Third, the teacher needs memory. A copy of the weights has to be stored, and the student must have the same form as the teacher, because it is copied.

**The group** has a budget of one week and an uneven collection: a few common species, many rare ones, and many empty pictures. If it needs two trials of a tenth of the length to find working settings, they cost 219 GPU-hours, more than the 178 that the removal of the teacher would save. A recipe without a teacher may need trials too, but it has fewer settings.

> **Calculation.** Two trials against the saving: Two trials of a tenth of 100 epochs: 2 × 0.1 × 1,097 = 219 GPU-hours; Saving without the teacher: 1,097 − 919 = 178 GPU-hours

**To remember.** Include the trials in the bill. An objective with fewer settings can be cheaper even if each step costs the same.

How a small predictor prevents collapse

This box explains with a single number why the predictor changes everything. Let the encoder multiply its input by a weight $\omega$, and let the predictor multiply the student’s output by a second weight $q$. The target is the encoder’s own output, through which no gradient passes.

If the predictor is fixed at 1, the noise between the two views makes the student’s prediction slightly wrong on average, and the cheapest correction is to shrink $\omega$. This is the collapse of §1. If the predictor may learn, it takes over this correction. In the noisy situation, the best prediction is a cautious one, somewhat smaller than the input. The predictor learns the factor, 0.5 if signal and noise are equally strong, and from then on nothing pushes $\omega$ towards zero. Until then $\omega$ shrinks, so the predictor has to learn fast enough. If $q$ starts below this value, the encoder even grows.

The result agrees with experiments: a predictor that is fast enough makes the slow teacher dispensable. In a real network, the interplay is more complicated, and the result was only slightly lower [Tian et al. 2021, Section 1 Introduction] without the slow teacher.

**To remember.** The predictor absorbs the unavoidable error between two views. Without it, the encoder can reduce this error only by saying less.

How slowly the teacher follows

This box puts a number on “slowly”. After every step, the teacher keeps the share $m$ of its weights and takes the rest from the student. I-JEPA starts with $m = 0.996$ [Assran et al. 2023, A.1 Pretraining, ‘Optimization’] and approaches 1 towards the end. BYOL does the same [Grill et al. 2020, Section 3.3 Implementation details, ‘Optimization’] in its runs of 1,000 epochs.

With $m = 0.996$, the teacher is about 250 steps behind, and half of a sudden change has arrived after 173 steps. In the experiments with BYOL, all values between 0.9 and 0.999 gave at least 68.4% [Grill et al. 2020, Section 5 Building intuitions with ablations, ‘Bootstrapping’], and the best result was obtained with 0.99. So the value matters by a few points, but only the extremes, 0 and 1, are disastrous.

> **Calculation.** Delay of the teacher for m = 0.996: Average delay: 1 ÷ (1 − 0.996) = 250 steps; Half of a change: ln 0.5 ÷ ln 0.996 = 173 steps

**Figure 2.** The closer $m$ is to 1, the further the teacher lags behind the student. The upper line is a weight of the student that grows evenly, the lower, blue line the same weight of the teacher. The horizontal bar shows the delay in steps. *Try:* change from 0.996 to 0.99 and to 0.999. The delay changes from about 250 to about 100 and to more than 700 steps. *Simplified:* a single weight that grows evenly, over 1,500 steps. With 0.999, this is too short for the full delay of 1,000 steps. In a real training, each weight moves back and forth, and $m$ changes.

**To remember.** The delay in steps is about $1/(1-m)$. If the number of steps for each epoch changes, for example with larger steps, the same $m$ means a different delay in epochs.

Centring and sharpening, calculated for two images

This box shows with six numbers how the two operations keep images apart. Two images are scored against three categories. The teacher gives them (2.0, 0.5, 0) and (2.0, 0, 0.5). The first category leads both times, perhaps because it stands for the grass that appears in every photograph.

A softmax with a low temperature of 0.04 turns the scores into decided assignments. Without centring, both images receive the target (1.000, 0.000, 0.000), that is, the same category. This is the beginning of collapse.

Centring subtracts the average of each category over the two images, (2.0, 0.25, 0.25). What remains is (0, 0.25, −0.25) and (0, −0.25, 0.25). After the softmax, the targets are (0.002, 0.998, 0.000) and (0.002, 0.000, 0.998). The common part has disappeared, and the difference decides. Without sharpening, at a temperature of 1, the targets would be (0.326, 0.419, 0.254) and (0.326, 0.254, 0.419), almost even.

> **Calculation.** Targets of the teacher at temperature 0.04: Without centring, first image: (1.000, 0.000, 0.000); Average over both images: (2.0, 0.25, 0.25); After centring: (0.002, 0.998, 0.000) and (0.002, 0.000, 0.998); At temperature 1: (0.326, 0.419, 0.254)

**Figure 3.** Without centring, both images fall into the same category. With centring, the difference between them decides. Each group of bars is the target for one image over three categories, on top without and below with centring. *Try:* raise the temperature step by step. The bars become more even, which is the second form of collapse. *Simplified:* two images and three categories. DINO uses 65,536 categories, and the average is a moving one over many steps.

**To remember.** Centring works because it is computed over many images. It is a comparison between images in disguise.

Gram anchoring: a frozen earlier self against another kind of decay

This box describes a safeguard against a different problem. In very long training, the summary of the image can improve while the descriptions of the individual patches become worse. The authors of DINOv3 observed this with their 7-billion-parameter model: tests of the whole image became better, and tests that need a value for each patch became worse [Siméoni et al. 2025, Section 4 Gram Anchoring: A Regularization for Dense Features]. It is no collapse in the sense of §1, but the loss does not reveal it either.

Their remedy uses the network’s own past. For each image, they compute how similar every patch is to every other. This table of similarities is called the Gram matrix. The student is asked to keep a table like that of an earlier state of the model [Siméoni et al. 2025, Section 4.2 Gram Anchoring Objective], when it was still good. The descriptions themselves may change. Only their similarities are held.

The additional phase begins after one million steps [Siméoni et al. 2025, Section 4.2 Gram Anchoring Objective], because it also repairs descriptions that have already become worse. The effect on tests for each patch was visible within the first 10,000 further steps [Siméoni et al. 2025, Section 4.2 Gram Anchoring Objective]. The reference is renewed every 10,000 steps, at most three times [Siméoni et al. 2025, Appendix C Implementation Details]. If a state after one million steps served as the reference, the result was worse [Siméoni et al. 2025, Section 4.3 Leveraging Higher-Resolution Features], because it had already lost quality.

The phase needs one more forward pass for each image. The paper does not state its share of the cost. For small trainings, the problem was not reported: when smaller networks learned from the large fixed one, the authors did not observe it [Siméoni et al. 2025, Section 5.2 Model Distillation, ‘A Family of Models for Multiple Use-Cases’].

**To remember.** A repair in a late, short phase can be cheaper than a safeguard in every step. To notice that it is needed, a test for single patches has to accompany the training.

#### The predictor in one dimension (research level)

Let the input have variance $\sigma_x^2$, let one view carry additional noise of variance $\sigma^2$, and let the encoder be the number $\omega$ and the predictor the number $q$. With the gradient stopped at the target, the gradient of the loss is

$$
\frac{\partial L}{\partial \omega} = 2\,\omega\, q \left[\, q\,(\sigma_x^2 + \sigma^2) - \sigma_x^2 \,\right] .
$$

It vanishes at $q^* = \sigma_x^2/(\sigma_x^2+\sigma^2)$, which is the best linear prediction. For equal variances, $q^* = 0.5$. If $q = 1$ is fixed, the bracket equals $\sigma^2$ and is positive, so gradient descent shrinks $\omega$ to zero. If $q$ is learned and starts below $q^*$, the bracket is negative, and $\omega$ grows until $q$ has caught up. In a simulation from $q = 0.2$ with learning rate 0.1, $\omega$ rises from 1 to 1.09 and stays there. This is our simplification of the analysis by Tian and others (Tian et al. 2021), which treats matrices, weight decay, and the slow teacher.

**To remember.** The fixed point has $\omega$ undetermined. The predictor removes the pressure to collapse, but it does not itself demand rich outputs.

## 3. A condition on the spread instead of a teacher

**In short.** Collapse can also be excluded directly, by demanding that the outputs of many images are spread evenly in all directions. LeJEPA does this with a term called SIGReg, which looks at the outputs from many random directions, and it needs neither teacher nor predictor. The work for one image falls by the teacher’s share, a sixth in the recipe of the group, if no slow copy is kept for quality. The announced factor of three compares epochs of recipes whose images cost very different amounts. In quality, recipes of this kind are close to those with a teacher, but on ImageNet-1K they were mostly somewhat behind.

### From spread to shape

If the outputs shrink to a point, their spread is zero. It is therefore natural to measure the spread and to demand a minimum. VICReg does this for each output number separately: over the images of a step, its standard deviation should not fall below a threshold [Bardes et al. 2021, Section 2 VICReg: intuition]. This excludes complete collapse. A second term ensures that the numbers do not all say the same [Bardes et al. 2021, Section 4 VICReg: detailed description], which excludes collapse onto a line.

LeJEPA goes one step further and prescribes the whole shape of the cloud (Balestriero and LeCun 2025). The outputs of many images should look like a round cloud, dense in the middle and thinner outside, equally wide in every direction. Mathematically, this is the isotropic Gaussian distribution. The authors chose it for a reason: if one does not know what the encoder will be used for later, this shape minimises the worst possible error [Balestriero and LeCun 2025, Section 3.2 Nonlinear Probing] of simple classifiers. This is a statement about the worst case. For a particular task, another shape can be better.

How can the shape of a cloud with hundreds of dimensions be checked in every step? The term SIGReg uses shadows. The cloud is projected onto a random line, which gives a simple list of numbers. It is then checked whether this list looks like a bell curve of the desired width. This is repeated for many lines, about a thousand, and the lines are drawn anew in every step [Balestriero and LeCun 2025, Section 4.3 How SIGReg Beats the Curse of Dimensionality, ‘Empirical Validation on Synthe…]. If all shadows of a cloud are bell-shaped with the same width, the cloud itself has the desired shape. A collapsed cloud shows itself in some shadows as a narrow peak.

**Figure 4.** A flat cloud looks healthy from one direction and is exposed by another. One panel shows the cloud of outputs with four directions, the others its shadow for each direction, with the desired bell curve as a thin line. The number is the penalty of this shadow. The figure opens with a cloud that has collapsed onto a horizontal line: the shadow at 0° is fine, and the one at 90° is a single peak with the highest penalty, 0.131. *Try:* reduce the number of directions to one. The collapse is then missed completely. Then choose the round cloud, for which all penalties are almost zero. *Simplified:* two dimensions, fixed directions, and a sample of 400 points, so the penalties differ slightly from calculated ones. LeJEPA uses random directions in hundreds of dimensions.

**To remember.** Instead of preventing collapse indirectly by a second network, one can state how the outputs should be distributed. It is then visible what is demanded, and the demand can be criticised.

### What can be left out

With this term in the objective, the other safeguards become unnecessary. The authors report that predictor and teacher can be removed without collapse [Balestriero and LeCun 2025, Section 6.1 LeJEPA’s Stability Across Hyper-Parameters and Architectures]. The objective has a single weight to choose [Balestriero and LeCun 2025, Section 5.1 LeJEPA: SIGReg + Prediction Loss], the balance between agreement and spread. They recommend 0.05 for it, two large and eight small views, and at least 128 images in each step [Balestriero and LeCun 2025, Section 6.1 LeJEPA’s Stability Across Hyper-Parameters and Architectures]. The last value is small, which saves memory.

A trace of the teacher remains. For Vision Transformers, a slow copy of the encoder still improves the result a little [Balestriero and LeCun 2025, Section 6.1 LeJEPA’s Stability Across Hyper-Parameters and Architectures]. With a ViT-S/8 and 400 epochs on 100 classes of ImageNet, it was 81.1% [Balestriero and LeCun 2025, Table 4] without the copy and 84.1% [Balestriero and LeCun 2025, Table 4] with it. The authors apply it in their set-up to the encoder that provides the target [Balestriero and LeCun 2025, Section 6.1 LeJEPA’s Stability Across Hyper-Parameters and Architectures]. This fits with §2: the copy is dispensable against collapse and useful for quality. It is not free, however. As we read the paper, it makes its own forward pass on the large views, like a teacher. The following calculation holds for the recipe without it.

The loss also gains a meaning. In their runs, the order of the losses agreed well with the order of the accuracies [Balestriero and LeCun 2025, Section 6.2 LeJEPA’s Training Loss is Informative of Downstream Performance], with a rank correlation of 85%, and of 99% after a correction [Balestriero and LeCun 2025, Section 6.2 LeJEPA’s Training Loss is Informative of Downstream Performance] for the chosen weight. If this holds for other data, a small group can compare settings without labels. We found no test of it by authors who are not involved in methods of this kind.

**To remember.** The practical gain of such a term is not only the saved teacher. There are fewer settings, small steps suffice, and according to the makers, the loss can be used to compare runs.

### What it saves

The saving in work can be calculated. It is the share of the teacher, and nothing else, as long as the views remain the same.

**The group** removes the teacher from its DINO type and keeps two large and eight small views. The work falls from 431 to 361 GFLOP, and 100 epochs take 919 GPU-hours instead of 1,097. With only six small views, as in one published version of LeJEPA, it is 323 GFLOP and 823 GPU-hours. This is a saving of a quarter, and a third of it comes from the omitted views, not from the teacher.

> **Calculation.** A recipe with a condition on the spread, two large and six small views: 3 × (2 × 34.9 + 6 × 6.34) = 323 GFLOP; 10 million photographs × 100 epochs × 323 GFLOP ÷ (0.35 × 312 TFLOP/s) = 823 hours; Saving: 1 − 323 ÷ 431 = 25%; Of the 108 GFLOP saved, 38 belong to the two omitted views

The paper contains a larger number. The caption of one of its tables speaks of a threefold reduction in time and computation [Balestriero and LeCun 2025, Table 2], because LeJEPA was trained for 100 epochs and I-JEPA for 300. An epoch, however, is not a unit of cost. I-JEPA processes one image with a part of its patches, and LeJEPA processes eight to ten views. With a ViT-B/16, an independent count gives 315 and 98 GFLOP [Yamada and Tsai 2026, Section 4.2 Frozen-feature quality and robustness, ‘Pre-training cost’] for one image. A third of the epochs at more than three times the work for each image is about the same work.

> **Calculation.** A third of the epochs, but dearer images, for the same network: LeJEPA: 100 epochs × 315 GFLOP = 31,500; I-JEPA: 300 epochs × 98 GFLOP = 29,400; 31,500 ÷ 29,400 = 1.07

Measured time is kinder to LeJEPA. With the minutes for one epoch that another group measured (§8), the 100 epochs would take 72 and the 300 epochs 112 GPU-hours, a factor of 1.6. So something remains of the factor of three, but about half of it.

> **Calculation.** The same comparison in hours, ViT-B/16 on four H100 GPUs: LeJEPA: 10.8 min × 100 epochs × 4 ÷ 60 = 72 GPU-hours; I-JEPA: 5.6 min × 300 epochs × 4 ÷ 60 = 112 GPU-hours; 112 ÷ 72 = 1.6

The table of the paper also compares networks of different size. LeJEPA’s ViT-L has half as many weights as I-JEPA’s ViT-H, so its run was probably cheaper, but because of the network and not because of the objective. The results are close: over eight data sets, the averages are 79.5% [Balestriero and LeCun 2025, Table 2] for LeJEPA and 78.5% [Balestriero and LeCun 2025, Table 2] for I-JEPA. An improved I-JEPA is ahead with 80.7% [Balestriero and LeCun 2025, Table 2].

**To remember.** A comparison by epochs is meaningless when the recipes process different numbers of views. Multiply epochs by the work for one image, or better by its measured time, before believing a factor.

### What it costs in quality

Does the teacher-free recipe reach the same quality? The numbers of the first paper do not answer this, because network and length differ. In the abstract, LeJEPA’s authors give 79% on ImageNet-1K [Balestriero and LeCun 2025, ¶1] with a very large ViT-H/14, and in the text 77.1% with a ViT-L [Balestriero and LeCun 2025, Section 6.4 LeJEPA Scales Across Data and Models]. DINO reached 78.2% with the much smaller ViT-B/16, but after 400 epochs, whereas the ViT-L of LeJEPA was trained for 100.

Two later studies compare networks of the same size with DINO. In one, the recipe without a teacher is behind and not cheaper. In the other, it is level and cheaper.

The first study presents VISReg, a successor of SIGReg (Wu et al. 2026). The first author of LeJEPA is an author here as well, so it is no independent confirmation, but it lists the competitors that are ahead. The table shows ViT-B/16 after 400 epochs on ImageNet-1K, tested with a fixed encoder:

| Recipe                  |        Linear test, ImageNet-1K | Eight similar data sets |         Six different data sets |                Segmentation, ADE20K |
|:------------------------|--------------------------------:|------------------------:|--------------------------------:|------------------------------------:|
| DINO, with teacher      | 78.2% [Wu et al. 2026, Table 5] |                   83.1% | 69.6% [Wu et al. 2026, Table 6] |                           29.4 mIoU |
| VISReg, without teacher |                           75.7% |                   79.1% | 70.2% [Wu et al. 2026, Table 6] | 30.2 mIoU [Wu et al. 2026, Table 8] |

DINO is ahead by 2.5 points on ImageNet-1K and by four on similar data sets. On data that differ strongly from ImageNet, such as galaxies or X-ray images, and in the segmentation of the table, the differences are below one point and thus undecided. After fine-tuning on ImageNet-1K, the two were level, with 83.0% for VISReg [Wu et al. 2026, Table 7] and 82.8% for DINO. MoCo v3, an older recipe with a teacher, was ahead of both in segmentation with 31.7 mIoU [Wu et al. 2026, Table 8].

The recipe without a teacher was not cheaper here. It used four large and six small views [Wu et al. 2026, Section 4.2 General comparison], which by our formula need 533 GFLOP for one image, against 469 for DINO with two large and ten small views and its teacher. Whoever removes the teacher and adds large views has saved nothing.

> **Calculation.** Work for one image, ViT-B/16: VISReg: 3 × (4 × 34.9 + 6 × 6.34) = 533 GFLOP; DINO: 3 × (2 × 34.9 + 10 × 6.34) + 2 × 34.9 = 469 GFLOP

The second study tested DINO after 400 epochs and a rebuilt LeJEPA after 300. It used its own tests [Yamada and Tsai 2026, Table 2], so its values can be compared with each other, but not with those of the table above. The linear test was nearly equal, 71.3% for DINO and 70.9% for LeJEPA, and in segmentation of Pascal VOC, LeJEPA was ahead with 67.8 against 60.4 mIoU (Yamada and Tsai 2026). By our formula, its training needed about half the work of DINO’s. These are finished encoders and no controlled comparison.

> **Calculation.** Work of the two encoders tested in the second study, by our formula: DINO: 469 GFLOP × 400 epochs × 1.28 million images = 240 × 10¹⁸ FLOP; LeJEPA: 323 GFLOP × 300 epochs × 1.28 million images = 124 × 10¹⁸ FLOP

On small or uneven collections, the condition on the spread was ahead. The authors of VISReg trained a small ViT-S/8 from the beginning on an uneven selection of ImageNet with 115,000 images, reduced to 128 pixels. SIGReg reached 32.0% [Wu et al. 2026, Table 1] and DINO 5.1% [Wu et al. 2026, Table 1]. The authors add that DINO fails without careful tuning of its settings [Wu et al. 2026, Section 1 Introduction]. The number shows how delicate the recipe is, not what it can do. On a collection of 17,736 images of galaxies, the difference was smaller, 80.5 against 73.5% [Wu et al. 2026, Table 2].

**To remember.** A condition on the spread gives a robust training with few settings, but in one of two comparisons it was behind DINO by 2.5 points on ImageNet-1K and by four on similar data. It is attractive for small or uneven collections, for which nobody has tuned a recipe with a teacher.

The penalty for one direction, in numbers

This box explains how “looks like a bell curve” becomes a number, and where the penalty is weak. A shadow is a list of numbers, one for each image. The Epps–Pulley statistic compares it with the desired bell curve of mean 0 and width 1. It is zero if both agree. For a bell curve of another width, it can be calculated:

| Shadow                   | Penalty |
|:-------------------------|--------:|
| all values at 0          |   0.131 |
| bell curve of width 0.5  |   0.058 |
| bell curve of width 0.71 |   0.021 |
| bell curve of width 1    |       0 |
| bell curve of width 2    |   0.151 |
| all values at 1          |   0.576 |

Three things can be read from the table. A cloud that is twice too wide is punished slightly more than one that has shrunk completely to the origin. A collapse away from the origin is punished more strongly, because the position is wrong as well. And the penalty for the flat cloud in Figure 4, averaged over four directions, is only 0.043, because three of the four shadows are fine or almost fine.

> **Calculation.** Average penalty of the flat cloud: Directions 0°, 45°, 90°, and 135°: 0.000, 0.021, 0.131, and 0.021; Average: 0.043

In many dimensions, partial collapse is hard to see. If 64 of 1,024 directions have collapsed, the average penalty for a random line is about 0.00025. With 128 images in a step, the statistic of a perfectly healthy cloud is about 0.004 because of chance alone. The term therefore penalises complete collapse clearly, and the loss of a few directions hardly at all.

> **Calculation.** Partial collapse in 1,024 dimensions: On a random line, the variance is on average 1 − 64 ÷ 1,024 = 0.94 instead of 1; Average penalty over 4,000 random lines, simulated: 0.00025; Healthy cloud with 128 images: (√π − √(π/2)) ÷ 128 = 0.0041

**Figure 5.** The penalty is zero only for the desired width and grows on both sides. The curve belongs to bell-shaped shadows of different width, the dashed line to a shadow in which all values lie at one place. *Try:* move that place from 0 to 1. The penalty rises from 0.131 to 0.576, above everything the curve reaches in this figure. *Simplified:* very many images, so that chance plays no role.

VISReg addresses a related weakness. If the cloud has shrunk almost completely to the origin, the penalty of SIGReg hardly changes with a further small movement, so its gradient almost vanishes [Wu et al. 2026, Section 3 VISReg: Variance-Invariance-Sketching Regularization] exactly when a push is needed. The authors of VISReg show this in a simulation [Wu et al. 2026, Figure 2]. Their method therefore treats the width separately, as VICReg does, and lets the shadows judge only the shape. In the trainings of the paper, the gain was small: on the uneven selection of ImageNet 32.1 against 32.0%, and 35.1% after a further change of weights. VICReg, the oldest of the three, reached 33.1% [Wu et al. 2026, Table 1].

**To remember.** The differences between terms of this kind are much smaller than the difference between having one and having none. Choose by simplicity.

Few images for the test, and training on 11,000 galaxies

This box adds two results on LeJEPA with little data. The first is the complete picture of the table with the factor of three, for tests with few labelled images (Balestriero and LeCun 2025):

| Average over eight data sets       |                      1 image for each class | 10 images | all images |
|:-----------------------------------|--------------------------------------------:|----------:|-----------:|
| LeJEPA, ViT-L, 100 epochs          | 29.6% [Balestriero and LeCun 2025, Table 2] |     61.0% |      79.5% |
| LeJEPA, ConvNeXtV2-H, 100 epochs   |                                       31.6% |     60.7% |      77.6% |
| I-JEPA, ViT-H, 300 epochs          | 30.2% [Balestriero and LeCun 2025, Table 2] |     60.5% |      78.5% |
| improved I-JEPA, ViT-H, 300 epochs |                                       32.1% |     62.9% |      80.7% |

LeJEPA is ahead on textures, flowers, and food, I-JEPA on the two collections of very small images and on pets. A fair summary is “similar results with a smaller network”, not “three times faster without loss”.

The second result concerns training on a special collection. With 11,000 training images of galaxies [Balestriero and LeCun 2025, Section 6.3 In-Domain LeJEPA Outperforms Frontier Model Transfer Learning], the authors trained small networks from the beginning, without changing the settings. According to them, the networks clearly surpassed DINOv2 and DINOv3 [Balestriero and LeCun 2025, Section 6.3 In-Domain LeJEPA Outperforms Frontier Model Transfer Learning], which had not been trained on galaxies. The small versions of these models were used: with a fixed encoder, the best of the four new networks, a ResNet-34, reached 78.2% [Balestriero and LeCun 2025, Table 3] and the small DINOv3, a ViT-S/16, 71.4% [Balestriero and LeCun 2025, Table 3]. One of the four, a LeViT-128, stayed below DINOv3 with 69.0% [Balestriero and LeCun 2025, Table 3]. After fine-tuning with all labels, the lead of the best one was below two points (see Lecture 2 §6). Lecture 2 asks when a finished model is the better start. This result is the strongest argument against it, for images that look like nothing on the internet.

**To remember.** Training of your own can pay even with ten thousand images if these differ strongly from photographs. Photographs that wildlife cameras take by day do not, and for the infrared photographs of the night it is open (see Lecture 2 §6).

The term as a program

This box shows how little code the condition needs. `z` holds the outputs for one view, one row for each image.

``` sourceCode
# x: shadow of the images on one line
# t: 17 points, w: weights of the integral
def epps_pulley(x, t, w):
    re = cos(outer(t, x)).mean(1)
    im = sin(outer(t, x)).mean(1)
    err = (re - exp(-t**2 / 2))**2 + im**2
    return len(x) * sum(w * err * exp(-t**2))

def sigreg(z, t, w, M=1024):
    # fresh random directions in every step
    A = normalize(randn(z.shape[1], M), axis=0)
    s = [epps_pulley(z @ A[:, j], t, w)
         for j in range(M)]
    return mean(s)
```

The authors recommend 17 points and 1,024 directions [Balestriero and LeCun 2025, Section 6.1 LeJEPA’s Stability Across Hyper-Parameters and Architectures]. The work is small compared with that of the network, because it is done once for each image and not for each token. The statistic is multiplied by the number of images here, as in the paper. LeVJEPA in §4 writes the term without this factor and with another window, so the weights of the two papers, 0.05 and 0.02, cannot be compared.

**To remember.** Before you adopt a weight from a paper, check how the term is scaled. The same number can mean something entirely different.

#### The statistic and its limits (research level)

For a direction $a$ and outputs $z_1,\dots,z_N$, let $x_i = \langle a, z_i\rangle$. The characteristic function of the sample is $\hat\varphi(t) = \frac1N\sum_i e^{\mathrm{i}tx_i}$, and that of the standard normal distribution is $e^{-t^2/2}$. The statistic compares them:

$$
\mathrm{EP} = N \int \bigl\lvert \hat\varphi(t) - e^{-t^2/2} \bigr\rvert^2\, w(t)\, dt , \qquad w(t) = e^{-t^2} .
$$

That checking lines suffices follows from the theorem of Cramér and Wold: a distribution is determined by its one-dimensional projections. The authors combine it with the union–intersection principle of testing. For a normal projection with standard deviation $s$, the integral is

$$
\frac{\mathrm{EP}}{N} = \frac{\sqrt{\pi}}{\sqrt{1+s^2}} - \frac{2\sqrt{2\pi/3}}{\sqrt{1+s^2/3}} + \sqrt{\pi/2} ,
$$

and for a projection concentrated at $c$ it is $\sqrt{\pi} - 2\sqrt{2\pi/3}\,e^{-c^2/6} + \sqrt{\pi/2}$. The second expression approaches 3.03 for large $c$, the largest value possible, and exceeds every centred normal distribution from $c = 1.72$ on. Both formulas are our derivation, checked numerically. They contradict the idea that a collapsed cloud is always the worst case: collapse onto the origin scores 0.131, less than a normal distribution with $s = 2$.

Three assumptions limit the claim of optimality. It holds for a fixed total variance [Balestriero and LeCun 2025, Section 3.2 Nonlinear Probing], for the families of classifiers that were analysed, and in the worst case over tasks. A task whose relevant information lies in few directions can prefer an uneven cloud. In addition, the condition can act on the output of a small additional network, the projector, which is discarded after training. The outputs that are used later then need not have the prescribed shape.

The complete objective is $(1-\lambda)\,\mathcal{L}_{\text{pred}} + \lambda\,\mathcal{L}_{\text{SIGReg}}$. The agreement term compares every view with the average of the large ones [Balestriero and LeCun 2025, Section 5.1 LeJEPA: SIGReg + Prediction Loss]. In a form without the factor $1-\lambda$, the weight 0.05 corresponds to 0.053. An application of LeJEPA to objects in images uses 0.05 in that form [Geusen and Konukoglu 2026, Section 3.2 Object-centric LeJEPA]. The statistic of a finite number of images is biased by an amount that falls with the number of images [Balestriero and LeCun 2025, Section 5.1 LeJEPA: SIGReg + Prediction Loss]. The authors found it unproblematic even for 16 [Balestriero and LeCun 2025, Section 5.1 LeJEPA: SIGReg + Prediction Loss].

**To remember.** The theorem speaks of all directions and unlimited images. In training there are a thousand directions and a few hundred images, so the term is a push in the right direction and no proof.

## 4. Videos: where the large saving comes from

**In short.** For videos, a training without a teacher needed 6 to 21 times less work than an established recipe, at the same number of epochs. Two changes together make this possible: teacher and predictor are omitted, and 95% of the patches of every view are left out. Neither would suffice alone. They also belong together, because a teacher that has to describe the whole clip cannot leave patches out. At equal work, the cheaper recipe was better at recognising objects and slightly worse at recognising movements.

### Two recipes for videos

A video clip of 16 frames contains thousands of patches, so the work for one clip is large. V-JEPA 2 is the established recipe (Assran et al. 2025). It works like I-JEPA: a student sees a small part of the clip, a moving teacher sees the whole clip, and a predictor estimates the teacher’s description of the hidden part.

LeVJEPA transfers the idea of §3 to videos (Kuhn et al. 2026). Again two of its authors are those of LeJEPA. From a clip, several views are cut: a large one with 3,136 patches and small ones with 576 [Kuhn et al. 2026, Section 3.2 Architecture]. The outputs for all views of a clip have to agree, and SIGReg provides the spread. There is neither a predictor nor a teacher [Kuhn et al. 2026, Section 3.2 Architecture].

In addition, 95% of the patches of each view are removed at random before the encoder [Kuhn et al. 2026, Section 3.2 Architecture]. Of a large view, 157 remain, and of a small one 29. Lecture 3 §2 describes this step and its limits.

> **Calculation.** Patches that remain in LeVJEPA: Large view: 5% of 3,136 = 157; Small view: 5% of 576 = 29

**To remember.** Videos are the most favourable case for leaving patches out, because neighbouring frames are almost the same. A factor from this field does not carry over to photographs.

### Where the saving comes from

The authors trained both recipes for 240 epochs on the same fifth of a video collection. LeVJEPA needed 5.6 times less work with a ViT-L and 20.8 times less with a ViT-S [Kuhn et al. 2026, Section 5.1 Comparison to Video Models]. At equal epochs, its accuracy on ImageNet was less than one point from that of V-JEPA 2 with a ViT-B, and 1.9 points higher with a ViT-L [Kuhn et al. 2026, Section 5.1 Comparison to Video Models]. They name both causes [Kuhn et al. 2026, Section 5.1 Comparison to Video Models]: no complete clip is ever processed, and the passes of teacher and predictor are omitted.

A rough calculation of our own shows how the two causes are connected. It counts operations for each weight of the encoder. A patch that only passes forwards costs 2 units, and a patch that is also used for training costs 6. For V-JEPA 2, we assume 1,568 patches for a clip and not 3,136, because video networks usually join two successive frames [Kuhn et al. 2026, Section 4.3 Temporal Patch Aggregation Is Not Required] in each patch. For one clip and a ViT-L, this gives:

> **Calculation.** Work for one clip with a ViT-L, in operations for each weight of the encoder: V-JEPA 2, 1,568 tokens: student 6 × 0.2 × 1,568 = 1,882, teacher 2 × 1,568 = 3,136, predictor with 7.26% of the encoder’s weights and twice the tokens 6 × 0.0726 × 2 × 1,568 = 1,366, together 6,384; LeVJEPA with all patches: 6 × (3,136 + 4 × 576) = 32,640, or 5.1 times V-JEPA 2; LeVJEPA with 5% of the patches: 1,632, or 3.9 times less than V-JEPA 2; Difference: 6,384 − 1,632 = 4,752, of which teacher and predictor 3,136 + 1,366 = 4,502, or 95%; The attention between the tokens is left out. The paper counted a factor of 5.6 for the whole training

| Recipe                          | Trained passes of the encoder | Teacher | Predictor | Together |
|:--------------------------------|------------------------------:|--------:|----------:|---------:|
| V-JEPA 2                        |                         1,900 |   3,100 |     1,400 |    6,400 |
| LeVJEPA, if it used whole views |                        32,600 |    none |      none |   32,600 |
| LeVJEPA                         |                         1,600 |    none |      none |    1,600 |

The middle row shows that the new objective alone would be no saving. Its views are trained in full, whereas the student of V-JEPA 2 sees only a fifth of the patches, so the work would be five times that of V-JEPA 2. The last row shows the effect of leaving patches out. The encoder now costs about as much as in V-JEPA 2, and what remains as the difference is the omitted work of teacher and predictor, 95% of it.

One change also permits the other. A teacher has to describe the whole clip, because the student is asked about its hidden parts, so its patches cannot be left out. An objective that only compares short summaries of the views has no such constraint. In LeVJEPA, removal even improved recognition: in a test with ImageNet, the accuracy rose from 33.9% with all patches to 47.6% with 5% [Kuhn et al. 2026, Section 4.1 Token Dropping Improves Representations]. The authors assume that it also acts as a variation of the views [Kuhn et al. 2026, Section 4.1 Token Dropping Improves Representations].

**To remember.** Two changes can save much together although one of them alone would cost more. When a method changes several things at once, calculate the steps in between.

### At equal work

At equal epochs, the recipes cost very different amounts. The authors therefore also gave all recipes the same total work, with a ViT-B. LeVJEPA then trained for 1,085 epochs with ten small views [Kuhn et al. 2026, Section 5.1 Comparison to Video Models, ‘FLOP-matched comparison’]. Three tests with a fixed encoder were made. Two mainly ask what is to be seen, ImageNet for photographs and Kinetics-400 for actions. The third, Something-Something, asks for movements, for example whether something is pushed or pulled. On ImageNet, LeVJEPA reached 61.0%, VideoMAEv2, an MAE for videos, 53.4% [Kuhn et al. 2026, Table 3], and V-JEPA 2 51.6%.

**Figure 6.** At equal work, the order depends on what the test asks. The bars show the accuracy of three recipes for videos, each trained with a ViT-B on the same data and with the same total number of operations. For photographs from ImageNet, LeVJEPA is ahead by 7.6 points. *Try:* change to the test for movements. LeVJEPA is now last, 3.2 points behind VideoMAEv2. *Simplified:* one training run for each bar. No spread was published.

The result for movements fits a second observation: with 240 epochs, this test became worse as soon as more than 30% of the patches were removed [Kuhn et al. 2026, Section 4.1 Token Dropping Improves Representations]. With longer training, the strong removal reached the accuracy of the weaker one again, according to the authors. In a second comparison at equal work, the DINOv2 recipe received the single frames of the same videos. It was better with photographs, 53.8 against 50.7%, and much worse with movements, 16.9 against 30.4% [Kuhn et al. 2026, Table 4].

Not tested were tasks that need a value for each patch, such as segmentation. The authors say so themselves [Kuhn et al. 2026, Section 6 Discussion]. It matters, because the objective trains only the summary of the clip, not the single patches [Kuhn et al. 2026, Section 3.2 Architecture].

**The group** has photographs and no videos, so the factor of 5.6 to 21 does not apply to it. Its small views consist of 36 patches, and a random twentieth of them would be two. The wildlife cameras could, however, record short clips. If the group is interested in species and not in behaviour, LeVJEPA would be a candidate then.

**To remember.** An objective for summaries and strong removal of patches are a cheap combination for recognising what is there. Test separately whatever depends on movement or on place.

LeVJEPA in detail: frames, views, more data, and a small GPU

This box collects results that are useful to those who want to use the method.

- **Which patches are removed.** Random selection was better than removing the same places in all frames, with 50.7 against 39.6% [Kuhn et al. 2026, Section 4.1 Token Dropping Improves Representations] on ImageNet, and also for movements, 28.8 against 26.4%.
- **Smaller networks save more.** The factor grows from 5.6 with a ViT-L to 20.8 with a ViT-S. The predictor of V-JEPA 2 keeps its size, so it causes about a fifth of the work with a ViT-L and, by the same kind of estimate, most of it with a ViT-S.
- **More small views.** Ten instead of four raised the accuracy from 47.6 to 50.2% [Kuhn et al. 2026, Section 4.2 Local View Budget]. Each additional small view costs only about 29 patches [Kuhn et al. 2026, Section 4.2 Local View Budget].
- **Attention only backwards in time.** Each frame attends to itself and to earlier frames. This makes the encoder usable for running videos and cost nothing: 51.2 against 50.7% [Kuhn et al. 2026, Section 4.4 Causal Attention Incurs No Accuracy Penalty].
- **More data.** A ViT-L trained for 100 epochs on a larger mixture reached 69.5% on ImageNet and 55.0% in the test for movements [Kuhn et al. 2026, Section 5.4 Scaling the Pretraining Data]. The project’s web page gives 67.5% [LeVJEPA: Efficient & Scalable Video Pretraining without the, ¶32] for the first value.
- **A small GPU.** A ViT-Tiny was trained for 12 hours on one consumer GPU with eight long videos [Kuhn et al. 2026, Section 5.3 Pretraining on consumer hardware]. The accuracy on ImageNet rose from 8.9% with random weights to 25.2% [Kuhn et al. 2026, Section 5.3 Pretraining on consumer hardware]. This is a proof that it runs, not a useful encoder.
- **An additional network at the output.** SIGReg acts behind a small network that is discarded later. The authors explain that the last normalisation of the encoder forces its output onto a sphere [Kuhn et al. 2026, Section 3 Methodology: LeVJEPA], which does not fit the prescribed round cloud.

The accuracies of single experiments in the paper, 47.6 and 50.7%, belong to different settings and may not be compared across tables. The weight of the spread was fixed at 0.02 and not tuned [Kuhn et al. 2026, Section 3 Methodology: LeVJEPA].

**To remember.** The recipe is simple enough to be tried on one GPU. A trial of your own with the videos of the later use says more than the tables.

## 5. A teacher that does not move

**In short.** A teacher that is trained first and then frozen cannot collapse together with its student, and the loss becomes meaningful again. The method SALT trains such a teacher with pixels as the target, briefly, and then the actual encoder against its descriptions. With videos and nearly equal work, after a correction of ours, the student was two to four points better than with a moving teacher, in a comparison by the makers of the method. The teacher is not free: it still processes every clip, and for equal networks the saving in hours is uncertain.

### Two stages

Collapse with a moving teacher is possible because student and teacher change together. If the teacher stands still, its descriptions differ from image to image, whatever the student does. A constant student would have a high loss. Collapse is then excluded by construction [Li et al. 2025, Section 2.2 Static-teacher Asymmetric Latent Training (SALT) - A Simplified Video Represe…].

Where does a good fixed teacher come from? §2 has shown that a random one is not enough. SALT trains it itself, in two stages [Li et al. 2025, Section 1 Introduction]. In the first, an encoder learns to predict the pixels of hidden parts, as in MAE. It needs no protection, because its target is the video itself. In the second stage, this encoder is frozen, and a new student learns to predict its descriptions of the hidden parts.

This is a frozen teacher of one’s own, and its training belongs to the bill. Lecture 2 deals with the other case, a finished teacher made by others.

**To remember.** A frozen teacher needs neither slow following nor balancing. In return, the result depends on the teacher, which somebody must have trained. The student can nevertheless become better than its teacher.

### Nearly equal work

The usual comparison in the paper is made at equal steps, 240,000 for both. SALT is then ahead in the test for movements by 4.7 points with a ViT-B (66.1 [Li et al. 2025, Table 12] against 61.4% [Li et al. 2025, Table 12]), 2.9 with a ViT-L, and 3.7 with a ViT-H, and it needs less work, because the steps of its first stage run without a teacher and, for the ViT-H, because the teacher is smaller than the student. The table of the appendix allows a sharper question, namely what each recipe reaches at the same work.

**Figure 7.** At the same amount of work, the frozen teacher is ahead of the moving one in this study. Each point is a complete training of a ViT-L. The horizontal axis gives the total work, including the first stage of SALT, and the vertical axis the accuracy in a test for movements. The outlined pair needs almost the same work: 70.9 against 67.9%. *Try:* choose other tests. The distance of this pair remains between two and four points. Then switch to the work as printed in the paper. The points of the moving teacher shift to the right, because the printed work corresponds to larger images than were used. *Simplified:* one training run for each point, tested by the authors of SALT.

The pair consists of a V-JEPA 2 with 120,000 steps and a SALT with 80,000 steps for the teacher and 80,000 for the student. Four tests with a fixed encoder give:

| ViT-L, same videos |  Work, 10²¹ FLOP |                 Movements (SSv2) | Actions (K400) | ImageNet-1K | Instructions (COIN) |
|:-------------------|-----------------:|---------------------------------:|---------------:|------------:|--------------------:|
| Moving teacher     | 0.73 (corrected) | 67.9% [Li et al. 2025, Table 16] |          73.3% |       74.7% |               81.5% |
| Frozen teacher     |             0.72 | 70.9% [Li et al. 2025, Table 16] |          75.5% |       78.4% |               84.9% |

The work of the moving teacher is corrected by us. The table of the paper lists 0.95, which corresponds to images of 256 pixels. According to the text, however, both recipes were trained with 224 pixels [Li et al. 2025, Section 4 Experimental Results, ‘Static teacher improves representation quality’], and another table of the paper accordingly gives 1.4 and not 1.9 for the long run.

> **Calculation.** Work of the moving teacher at the size of image that was used: 224² ÷ 256² = 0.77; 120,000 steps: 0.951 × 224² ÷ 256² = 0.73 × 10²¹ FLOP; 240,000 steps: 1.9 × 224² ÷ 256² = 1.45, and the paper gives 1.4 in its Table 1; Without the correction, SALT needs 0.717 ÷ 0.951 = 75% of the work, with it 98%

More steps would hardly have helped the competitor. Between 120,000 and 240,000 steps, V-JEPA 2 improved only from 67.9 to 68.4% [Li et al. 2025, Table 16] in the test for movements. With instructions it gained 1.6 points and remained behind.

The two trainings differ in more than the teacher, however. The student of SALT indirectly receives two kinds of targets, because its teacher learned from pixels. The two stages together made 160,000 steps and thus saw more clips, although the student itself had only 80,000.

There is also a test in which the moving teacher is ahead. When the prediction of physically impossible events was examined, V-JEPA 2 reached averages of 69.1% [Li et al. 2025, Table 9] and SALT 66.1% [Li et al. 2025, Table 9] with a ViT-L. The order was the same with the smaller and the larger network, by about half a point.

**To remember.** At nearly equal work, as corrected by us, a frozen teacher gave two to four points more in recognition, in one study with videos and one run for each recipe. It is the best evidence that we found for a gain in quality at equal cost, and it comes from the makers of the method.

### What becomes simpler, and what does not

The loss becomes useful. Since the target is fixed, a smaller loss means a better imitation. Over different states of students that had the same teacher, the loss of the student explained 95% or more of the differences in accuracy [Li et al. 2025, Section 4 Experimental Results, ‘SALT enables interpretable model selection’]. The loss of the *teacher*, however, said nothing about the quality of the student [Li et al. 2025, Section 4 Experimental Results, ‘SALT enables interpretable model selection’]. So it remains unclear in advance which teacher is a good one.

The teacher may be modest. The best student of the study at 240,000 steps had a teacher that was trained for only 40,000 of them [Li et al. 2025, Section 5.4 Impact of Teacher-Student Compute Allocation]. The differences between 20,000, 40,000, and 80,000 steps are below one point, however. A teacher of medium size also sufficed for larger students, and this is where most of the work can be saved.

The passes of the teacher remain. In every step, it processes the complete clip. With a ViT-L, this is 39% of the total work of SALT, against 49% for V-JEPA 2.

> **Calculation.** Share of the teacher’s passes with a ViT-L, from the token counts of the paper: SALT: student 0.28, predictor 0.20, teacher 0.47, first stage 0.24, together 1.19 × 10²¹ FLOP; Teacher: 39%, first stage and teacher: 60%; V-JEPA 2: student 0.55, predictor 0.40, teacher 0.92, together 1.86. Teacher: 49%

Whether a ViT-L also saves hours is uncertain. From measurements over 20 steps on one GPU [Li et al. 2025, Appendix F Floating Point Operations (FLOPs) Estimation, ‘SALT’], the authors extrapolated 9,800 [Li et al. 2025, Table 11] against 8,263 GPU-hours [Li et al. 2025, Table 11] for a ViT-L, a factor of 1.2, where the work differs by 1.6. Here too, V-JEPA 2 is charged with the larger images. If we assume that the hours grow with the number of pixels like the work, it needs about 7,500, fewer than SALT. The lead in accuracy does not depend on this, because V-JEPA 2 remained behind with more steps as well.

> **Calculation.** Hours if they grow with the number of pixels like the work: V-JEPA 2, ViT-L: 9,800 × 224² ÷ 256² = 7,503, SALT: 8,263; V-JEPA 2, ViT-H: 14,377 × 224² ÷ 256² = 11,007, SALT: 9,574

The descriptions of a frozen teacher could in principle be computed once and stored. Lecture 2 §3 discusses when this pays. In SALT, the teacher runs in every step.

**The group** can transfer the idea to photographs: a short MAE as the teacher, then a student that predicts its descriptions. With 100 epochs each, the teacher costs 146 GPU-hours, and a student like that of I-JEPA 249, together 395. This is affordable, but we found no controlled test with photographs against a moving teacher at equal work. It remains an experiment.

> **Calculation.** Two stages with photographs, 100 epochs each: MAE: 146 GPU-hours (see Lecture 1 §4); Student with a frozen teacher, calculated like I-JEPA: 249 GPU-hours; 146 + 249 = 395

**To remember.** A frozen teacher is worthwhile if training problems with a moving one cost time, or if several students are to be trained with the same teacher. Then its training is paid only once.

The numbers for larger networks, and for the data of the teacher

This box contains the remaining results of SALT.

**Larger students.** The ViT-B had a teacher of its own size, and all others the teacher of size ViT-L. The work of V-JEPA 2 is that of the published models with images of 256 pixels, and the hours are extrapolated in both cases:

| Student | Work: moving, frozen (10²¹ FLOP) |                                            GPU-hours: moving, frozen | Gain in the test for movements, equal steps |
|:--------|---------------------------------:|---------------------------------------------------------------------:|--------------------------------------------:|
| ViT-B   |                        not given |                                                            not given |                                 +4.7 points |
| ViT-L   |                         1.9, 1.2 |                                                         9,800, 8,263 |                                 +2.9 points |
| ViT-H   |                         3.5, 1.5 |  14,377 [Li et al. 2025, Table 11], 9,574 [Li et al. 2025, Table 11] |                                 +3.7 points |
| ViT-g   |                         5.3, 1.9 | 18,708 [Li et al. 2025, Table 11], 10,476 [Li et al. 2025, Table 11] |                                not compared |

With images of equal size, the factors in work shrink to about 1.2 for the ViT-L and 1.7 for the ViT-H. The saving grows with the student, because the teacher does not grow with it. The table on hours is not consistent in one place: it lists 9,062 GPU-hours [Li et al. 2025, Table 11] for the first stage alone, more than for the complete SALT with a ViT-L.

> **Calculation.** Factors in work: Published models: 1.9 ÷ 1.2 = 1.6, 3.5 ÷ 1.5 = 2.3, 5.3 ÷ 1.9 = 2.8; Images of equal size, Table 1: 1.4 ÷ 1.2 = 1.2, 2.6 ÷ 1.5 = 1.7

**Size of the teacher.** For a student of size ViT-L, teachers of size ViT-L and ViT-G led to nearly the same average, 77.4 and 77.6% [Li et al. 2025, Table 14]. The text of the paper calls the smaller one better.

**Data of the teacher.** A teacher that was trained on a fifth of the videos led to an equally good student. A teacher trained only on photographs was the exception, and its student did not surpass V-JEPA 2 [Li et al. 2025, Section 5.1 Training Dataset].

**A possible cause of the plateau of V-JEPA 2.** Both recipes were trained on 3.6 million videos. The recipe of V-JEPA 2 was not developed for this collection, so its small gain with more steps may come from the data or the settings.

**Limits named by the authors.** They cannot say what makes a good teacher [Li et al. 2025, Section 7 Limitations and Conclusion], and the gain levels off with larger networks [Li et al. 2025, Section 7 Limitations and Conclusion] on their data.

**To remember.** The larger the student in relation to the teacher, the more a frozen teacher saves. For a student of the same size, the saving in work is modest.

## 6. What is predicted

**In short.** Apart from the protection against collapse, the target itself decides what the encoder learns. Pixels need no teacher and are stable, but they reward details. Descriptions by a teacher leave the details out, and in one experiment they gave a much better linear test. Categories are a coarser kind of description. Which target is better depends on the test, and the published comparisons differ in more than the target.

### Four kinds of target

All recipes with hidden patches ask the same question, “what is here?”, and accept different answers:

- **Pixels.** The colour values of the hidden patch (MAE, first stage of SALT). Computing them costs nothing, and they cannot collapse. The decoder that predicts them does cost work, 55% of a step in MAE with a ViT-B/16 (see Lecture 1 §3).
- **Descriptions by a moving teacher.** The teacher’s output for the hidden patch (I-JEPA, V-JEPA 2).
- **Descriptions by a frozen teacher.** The same with a target that stands still (second stage of SALT).
- **Categories.** The teacher’s output, sorted into one of many groups that arise during training (CAPI, and in a similar form iBOT and DINOv2).

**Figure 8.** Four kinds of target for the same hidden patches, and the parts that each of them needs. Green boxes are trained, grey ones only calculate forwards. A dashed arrow means that the weights of the teacher follow the student. *Try:* go from pixels to descriptions by a moving teacher. A second network and the dashed arrow appear, and with them the possibility of collapse. With the frozen teacher, the arrow disappears again. *Simplified:* one schematic image with 36 patches. The number of hidden patches and the size of the networks differ between recipes.

**To remember.** Two questions sort all targets: does computing them cost a pass through a network, and can the student influence them? Only if it can, a protection against collapse is needed.

### Pixels or descriptions

The grass in a photograph has thousands of blades. To predict their pixels, an encoder has to take note of things that no later task asks for. A description by a teacher can omit them. This is the argument for I-JEPA.

Its authors tested it with the same recipe and only another target. Tested linearly with 1% of the labels of ImageNet-1K, a ViT-L reached 66.9% with descriptions after 500 epochs [Assran et al. 2023, Table 7] and 40.7% with pixels after 800 [Assran et al. 2023, Table 7]. The difference is large. But it holds for a recipe that was developed for descriptions, with its way of hiding patches and its small predictor. It does not say that MAE, whose decoder was developed for pixels, is worse by the same amount. Nor does the linear test do justice to pixels. Lecture 1 §5 showed both sides: in the attentive test on ImageNet-1K, MAE was ahead of I-JEPA by 76.2 to 73.7%, and in segmentation of Pascal VOC, I-JEPA by 61.4 to 52.1 mIoU.

The two targets can also be combined. In a study with single video frames and equal numbers of updates, an additional pixel target improved the DINOv2 recipe in five of six tests, by small amounts [Englert and Dubbelman 2026, Section 4.3 Combining SSL Objectives for Dense Image Tasks]. The amounts are below one point, and the additional work was not balanced.

**To remember.** Descriptions make the encoder’s output directly usable for simple classifiers. Pixels need more processing afterwards, but no teacher during training. Decide by the later use.

### Categories, and other improvements of the target

Descriptions are vectors with hundreds of numbers, and matching them exactly is as strict as with pixels. CAPI relaxes this (Darcet et al. 2025). The teacher’s outputs are sorted into groups while the training runs [Darcet et al. 2025, Section 1 Introduction], and the student only has to name the group of each hidden patch. An equal use of all groups prevents collapse, as in §2. It is a recipe of the type of I-JEPA with an idea of the DINO type, and it uses neither several views nor comparisons [Darcet et al. 2025, Figure 1].

With a ViT-L/14, CAPI reached 82.9% on ImageNet-1K [Darcet et al. 2025, Table 2] in an attentive test after pretraining on ImageNet-1K, and 83.8% [Darcet et al. 2025, Table 2] after pretraining on 142 million selected images. The authors state that it was better than older recipes with hidden patches with fewer operations [Darcet et al. 2025, Figure 1], and it came close to DINOv2 without surpassing it. The teacher remains, so nothing is saved for a single step.

A second direction makes the target harder to guess from superficial features. PhiJEPA disturbs the colours of the input and lets the student predict in two steps, first the description of a disturbed image and then that of a clean one (Yamada and Tsai 2026). It needs 109 GFLOP for an image and thus more than its own simpler variant with 71 [Yamada and Tsai 2026, Section 4.2 Frozen-feature quality and robustness, ‘Pre-training cost’]. With a ViT-B/16, one run on ImageNet-1K, and a fixed encoder, it gained 3.1 and 1.5 points [Yamada and Tsai 2026, Section 4.2 Frozen-feature quality and robustness, ‘Dense semantics and image-level discr…] in the segmentation of Pascal VOC and ADE20K, and in the linear test of ImageNet-1K nothing. So the better target cost about half as much work again in each step, and 20% more time [Yamada and Tsai 2026, Appendix E Pre-training cost]. This pays off only if it allows fewer steps or gives a better result. §8 shows its costs beside those of other recipes.

**To remember.** An improved target can change the quality, the price of a step, and the number of steps that are needed. Judge it by the whole run.

CAPI in detail

This box names the parts of CAPI for readers who compare recipes. With patches of 16 pixels, as in the paper’s experiments on single parts, the teacher sees the whole image, 196 patches [Darcet et al. 2025, Section 3 Approach], and the student sees 35% of them. The equal use of the groups is enforced by the same procedure as in §2 [Darcet et al. 2025, Section 3 Approach], Sinkhorn–Knopp.

The predictor is unusual. Its places for hidden patches do not attend to each other [Darcet et al. 2025, Section 4.1 Experimental setup] but only to the output of the encoder. In these experiments, this made training 18% faster [Darcet et al. 2025, Section 4.2 Ablation Studies] than a variant that also processes visible patches, and the result was better. The predictor has half as many layers as the encoder [Darcet et al. 2025, Section 4.1 Experimental setup].

In segmentation on ADE20K, the fixed ViT-L/14 reached 32.1 mIoU with nearest neighbours and 37.2 with a linear classifier [Darcet et al. 2025, Table 3] after pretraining on the 142 million images. After pretraining on ImageNet-1K, it reached 29.2 and 34.4 [Darcet et al. 2025, Table 3]. The summary of the paper calls the test on ImageNet linear, while the methods section describes an attentive one [Darcet et al. 2025, Section 4.1 Experimental setup]. The second is meant.

**To remember.** A cheaper predictor is a further source of savings. Where the student sees few patches, the predictor can cause a large part of the work.

## 7. Captions as the source of the target

**In short.** If images come with captions, the caption can provide the target. It is fixed, like a label, so the protection against collapse is easier. There are two ways: comparing images and captions, or writing the caption from the image. In one study at equal cost, both gave encoders of similar quality in classification, with advantages for writing when text in images has to be read. With very large networks, training without any text came close or went ahead. The group has no captions, so this section is brief, and the details stand in boxes.

### Two ways of using a caption

A caption says what matters. “A fox crosses a snowy path at night” names an animal, an action, a place, and a time of day. Two views of the same photograph only say that they belong together.

The first way is to compare. An encoder for images and one for texts are trained so that each photograph is most similar to its own caption among all captions of the step. This is CLIP, and Lecture 3 §2 has already used it. It is contrastive learning as in §2, with an image and a text instead of two views. Collapse is excluded by the comparison, and large steps are desirable here as well. The first box explains the calculation slowly.

The second way is to write. A small decoder produces the caption word by word from the output of the image encoder. If the encoder gave the same output for all images, the decoder could not know the words, and the loss would be high. No comparison with other images is needed. The second box shows variants.

In a careful comparison by one group, both ways cost the same, with 454 and 444 processor-hours for a billion pairs [Tschannen et al. 2023, Table 1] with a ViT-B/16. The encoders then stayed fixed, and a small decoder was trained for the tests. In classification on ImageNet-1K, comparing reached 81.4%, ordinary writing 80.2% [Tschannen et al. 2023, Table 2], and a variant that often predicts all words at once (CapPa, second box) 81.3% [Tschannen et al. 2023, Table 2]. In questions about text in images, both ways of writing were ahead with 62.2 against 56.5% [Tschannen et al. 2023, Table 2]. In the zero-shot test, which uses no labelled examples, ordinary writing was mostly behind [Tschannen et al. 2023, Section 1 Introduction], though by less with larger networks.

**To remember.** With captions, collapse is a solved problem. The price has moved to the data: millions of images whose captions really describe them.

### Is text needed at all?

For applications that connect images with language, encoders trained with captions were long the only choice. Two studies question this.

The first trained networks with and without text on the same two billion images. From five billion weights on, the network trained without text was ahead on the average of questions about images [Fan et al. 2025, Section 3.1 Scaling Model]. With smaller networks, captions were better. The second asked whether an image encoder must be pretrained separately at all if it is later trained together with a language model. With equal total work, an encoder that started from random weights was on a par with pretrained ones [Brown et al. 2026, Abstract]. The third and fourth boxes give details and conditions.

Neither study concerns the case of the group, an encoder for photographs of animals with a ViT-B. Both show that an advantage at one scale need not exist at another.

**To remember.** Captions help most when the encoder will be used with language and is not extremely large. If they do not exist, try a training without text before producing them.

Comparing images and captions, slowly

This box calculates one step of contrastive training with four pairs. The numbers are made up. The image encoder and the text encoder each produce a vector, and the similarity of two vectors is a number between −1 and 1:

|                            | “a deer at dusk” | “a fox in the snow” | “an empty clearing” | “two wild boars” |
|:---------------------------|-----------------:|--------------------:|--------------------:|-----------------:|
| Photograph of the deer     |         **0.30** |                0.20 |                0.15 |             0.25 |
| Photograph of the fox      |             0.18 |            **0.32** |                0.10 |             0.16 |
| Photograph of the clearing |             0.22 |                0.12 |            **0.28** |             0.05 |
| Photograph of the boars    |             0.26 |                0.14 |                0.08 |         **0.27** |

The correct pairs lie on the diagonal. Each row is treated as a question with four possible answers: which caption belongs to this photograph? The similarities are divided by a small number, the temperature, here 0.05, and turned into probabilities. For the deer, this gives 64% for its own caption, 24% for the boars, 9% for the fox, and 3% for the clearing. The loss is small when the first number is large. The same is done for each column: which photograph belongs to this caption?

> **Calculation.** Probabilities for the photograph of the deer: Similarities ÷ 0.05: 6, 4, 3, 5; Exponentials: 403, 55, 20, 148, sum 627; Shares: 64%, 9%, 3%, 24%; Loss of this row: −ln 0.64 = 0.44. With four equal vectors: ln 4 = 1.39

A step of training raises the bold numbers and lowers the others, the similar ones most. The caption of the boars disturbs the deer more than that of the clearing, so it teaches more. Among four captions, there is rarely a difficult one. Among thousands, there almost always is. This is why such training benefits from large steps [Li et al. 2022, Section 3 Method, ‘Objective’]. The table grows with the square of the number of pairs, but its numbers are cheap compared with the encoders. The effort lies in exchanging the vectors between the GPUs.

If all vectors were equal, all probabilities would be 25%, and the loss would be high. Collapse is therefore no solution.

There are two known weaknesses. Two photographs of deer in the same step are treated as different, although both captions fit both. And the order of the words matters little, because it is rarely needed to find the right caption among foreign ones. A related recipe, SigLIP, asks for each cell of the table separately whether the pair belongs together. The rows then no longer need to be normalised, which simplifies the calculation on many GPUs.

**To remember.** Contrastive training turns a step into a multiple-choice test. Its difficulty depends on the other images in the step, so their number and their selection are part of the objective.

Writing the caption

This box compares ways of letting a decoder write. An ordinary decoder predicts each word from the image and the words before it. This has a weakness: after “a fox crosses a snowy”, the word “path” can be guessed without looking at the image. The encoder learns nothing from such words.

- **CapPa** removes this help for three quarters of the examples [Tschannen et al. 2023, Section 3 A simple recipe to pretrain vision encoders via image captioning, ‘Parallel pre…]. The decoder receives only placeholders and has to predict all words at once, at no additional cost [Tschannen et al. 2023, Section 3 A simple recipe to pretrain vision encoders via image captioning, ‘Parallel pre…]. On ImageNet-1K, this improved the result from 80.2 to 81.3%. The study kept the work and the number of examples equal [Tschannen et al. 2023, Section 1 Introduction] for comparing and writing. Encoders that learned by writing were better in tests in which the order of the words matters [Tschannen et al. 2023, Section 1 Introduction]. In the first of them, ARO, a decoder without any image was only slightly worse [Tschannen et al. 2023, Section 4.3 Main results, ‘Attribution, relation, ordering’], so much of the advantage there comes from knowledge of language. In the second, SugarCrepe, such a model can only guess [Tschannen et al. 2023, Section 4.3 Main results, ‘SugarCrepe’], and a ViT-B/16 that had learned by writing was still ahead of a much larger contrastive one [Tschannen et al. 2023, Section 4.3 Main results, ‘SugarCrepe’]. With the larger ViT-L/14, writing needed 1,570 and comparing 1,596 processor-hours for a billion pairs.
- **LocCa** also asks where something is. The decoder writes the coordinates of a region as well as its caption [Wan et al. 2024, Section 1 Introduction]. The additional tasks are relatively cheap [Wan et al. 2024, Section 1 Introduction], because the encoder runs once for all of them. The paper does not measure the additional cost. It gives only 153 hours on 256 processors [Wan et al. 2024, Section 4.1 Experimental setup, ‘Pretraining details’] for the large network.
- **AIMv2** lets the decoder first continue the image patch by patch and then write the text [Fini et al. 2024, Section 1 Introduction]. It thus combines the pixels of §6 with captions, without very large steps [Fini et al. 2024, Section 1 Introduction]. Its largest network, with three billion weights and 12 billion examples in training, reached 88.5% on ImageNet-1K [Fini et al. 2024, Table 3] in an attentive test with a fixed encoder, and 89.5% [Fini et al. 2024, Abstract] with larger images.
- **GenLIP** omits the decoder. The image encoder writes the words itself [Fang et al. 2026, Abstract]. It used eight billion examples, where SigLIP 2 used 40 billion [Fang et al. 2026, Abstract]. After a second phase with 39 million larger images and long captions [Fang et al. 2026, Section 3.3 Pretraining Details, ‘Diverse Resolution Adaptation’], it was 3.3 to 5.9 points ahead of SigLIP 2 in tests with documents [Fang et al. 2026, Section 4.2 Main Results, ‘4.2.1 Frozen Feature Analysis’]. After the first phase alone, it was behind on the average of all tests, with 55.2 [Fang et al. 2026, Table 7] against 58.7 [Fang et al. 2026, Table 7] with a ViT-L/16.

OpenVision 2, which hides most of the finished image tokens from its decoder, is treated in Lecture 6 §6.

**Figure 9.** The recipes differ in what a word may see while it is being predicted. Each grid shows four image patches and four words. A row is a place that is predicted, a column a place that it may look at. Green cells contain image information, black ones (white on a dark page) earlier words. *Try:* compare Cap with Pa, the parallel prediction in CapPa. The cells with earlier words have disappeared, so everything must come from the image. *Simplified:* four patches and four words. Real recipes use hundreds of patches.

**To remember.** Everything that the decoder can guess without the image is lost for the encoder. A weak or hindered decoder is therefore an advantage.

Training without text on two billion images

This box describes the study known as Web-SSL (Fan et al. 2025). Earlier comparisons between training with and without text had a flaw: the data differed as well. Here, both used the same two billion images [Fan et al. 2025, Section 2.1 Beyond ImageNet Pretraining] from the internet, one with captions and the other with the images only. The sizes ranged from one to seven billion weights [Fan et al. 2025, Section 2.2 Scaling Up Vision Models to Billion Scale]. The fixed encoders were then connected to the same language model and tested with questions about images.

The CLIP recipe hardly improved beyond three billion weights [Fan et al. 2025, Section 3.1 Scaling Model]. The recipe of the DINO type, here DINOv2, continued to improve up to seven billion. With more images seen, it also improved in reading text and charts [Fan et al. 2025, Section 3.2 Scaling Examples Seen], although it had never received a text. A recipe of the MAE type behaved similarly, with a strength in reading and weaknesses elsewhere [Fan et al. 2025, Section 4 Scaling Analysis and Findings].

The data mattered as much as the size. Networks trained on ImageNet-1K alone were worse in all tests, and did not improve with their size [Fan et al. 2025, Section 4 Scaling Analysis and Findings].

What was equal was the set of images and the test, not the work. A DINOv2 recipe with its views and its teacher costs several times as much for each image as CLIP. The study does not report the cost.

**To remember.** At very large scale, text is not necessary for encoders that answer questions about images. This is shown for networks from about five billion weights on, sixty times larger than a ViT-B.

No separately trained encoder at all

This box describes one study that questions the separate training of an image encoder for a very specific use (Brown et al. 2026). A language model that understands images usually receives a pretrained image encoder. The authors charged all stages of training to one budget [Brown et al. 2026, Section 1 Introduction], including the pretraining of the encoder, and tested questions about images. With a language model of 1.7 billion weights and 15% of the work spent on the encoder’s pretraining, the averages were:

| Encoder                              |                                                   Questions about images |
|:-------------------------------------|-------------------------------------------------------------------------:|
| from random weights, trained jointly |                                      49.0% [Brown et al. 2026, Table 16] |
| pretrained without text (Web-SSL)    |                                      49.3% [Brown et al. 2026, Table 16] |
| pretrained by writing (Cap, CapPa)   | 48.3% [Brown et al. 2026, Table 16], 47.2% [Brown et al. 2026, Table 16] |
| pretrained by comparing (MetaCLIP)   |                                      47.5% [Brown et al. 2026, Table 16] |

When 60% of the work went into the encoder, the result became clearly worse [Brown et al. 2026, Section 3 Does the vision encoder need separate pretraining?, ‘A from-scratch encoder is…]. With four billion weights, the encoder without pretraining was ahead of all others [Brown et al. 2026, Table 16]. Even when the pretraining was not charged, more of it did not help: the linear test on ImageNet rose from 80.4 to 84.4%, and the answers became no better [Brown et al. 2026, Section 6.1 Zero-cost pretrained encoders]. A good linear test therefore does not guarantee a good encoder for a language model.

What did matter was that some weights are reserved for images. A model without any encoder was behind, even with an equally enlarged language model [Brown et al. 2026, Abstract]. These weights need not form a separate network before the language model [Brown et al. 2026, Abstract].

The limits are narrow. All parts were trained on the same images, so a benefit from encoders that were trained on additional data is not excluded [Brown et al. 2026, Section 8 Discussion, ‘Limitations and future work’]. The language models had up to 6.4 billion weights [Brown et al. 2026, Section 8 Discussion, ‘Limitations and future work’]. Tests without a language model, such as segmentation or species recognition, were not the subject.

**Figure 10.** At equal total work, the encoder without pretraining is level with a pretrained one or ahead of it. The horizontal axis gives the work of all stages on a logarithmic scale. The dashed vertical line marks the work of the encoder’s pretraining, before which the pretrained encoder can have no result. *Try:* choose the third view, in which the pretraining is not charged. The linear test, the number at each point, improves from left to right, and the answers do not. *Simplified:* only one of the four pretrained encoders is drawn, the one trained by comparing. The vertical axis does not begin at zero.

**To remember.** If an image encoder is to work only inside a language model that is trained jointly, its separate training has to justify itself. For all other uses, this study says nothing.

## 8. Objectives at equal cost

**In short.** Which objective is best for a given budget? We found no study that answers this at equal GPU-hours. One study plotted the quality against the work and found training with labels or captions and MAE ahead of SimCLR, BYOL, and DINO in segmentation. Another kept the number of updates equal and found the DINO type ahead in tests on images. A table of finished encoders shows that work and hours can rank the same recipes differently. The section ends with advice and the conditions under which it holds.

### Three meanings of equal

Two larger studies compared objectives under controlled conditions, and their orders contradict each other. Lecture 1 §2 sets them side by side, so here only what matters for the objectives.

**Equal work.** Koppula and others did not fix the work, but plotted the quality against it, so that recipes can be compared at the same work. The networks were a ViT-B/16 and a ViT-L/16, and the five collections had between 118,000 and 1.6 billion images [Koppula et al. 2022, Section 2.2 Datasets]. The test was segmentation of ADE20K after fine-tuning (Koppula et al. 2022). Training with labels and with captions was the most economical, and MAE followed closely [Koppula et al. 2022, Section 3.1 Compute Efficiency of Supervised and Self-supervised Learning]. SimCLR, BYOL, and DINO came behind, in this order [Koppula et al. 2022, Section 1 Introduction], and the differences in efficiency reached a factor of ten. At an equal number of images, the order can differ: after pretraining on ImageNet-1K, SimCLR was ahead of MAE (see Lecture 1 §2). For collections with labels, the captions were generated from these labels and are not typical of captions from the internet. The authors suspect that BYOL suffered from a kind of normalisation that is missing in a Vision Transformer [Koppula et al. 2022, Section 3.1 Compute Efficiency of Supervised and Self-supervised Learning]. The recipes are from 2021 and earlier.

**Equal updates.** Englert and Dubbelman gave each objective 80,000 updates on the same collection of videos and tested fixed encoders (Englert and Dubbelman 2026). The objectives for images received single frames, and those for videos short clips [Englert and Dubbelman 2026, Section 3.3 Controlled Pretraining]. The DINOv2 recipe was first in all six tests on images and I-JEPA second [Englert and Dubbelman 2026, Section 4.2 Shared Data, Encoder, and Update Budget]. An update of DINOv2 costs much more than one of MAE, and the authors state that operations and time were not equal [Englert and Dubbelman 2026, Section 4.1 Setup]. In tests with videos, a variant of MAE for videos won four of five.

**Equal hours.** We found no controlled study.

The contradiction between the first two is smaller than it appears. Fine-tuning helps MAE, and a fixed encoder helps the DINO type. Equal work favours cheap steps, and equal updates favour dear ones. Each study is right for its question.

**To remember.** Take the comparison whose conditions resemble your own: what is limited, and how will the encoder be used? An order of objectives without these two statements is worthless.

### What finished encoders show

The authors of PhiJEPA measured or counted the cost of several recipes on the same machine with four H100 GPUs, and tested their encoders in the same way (Yamada and Tsai 2026). All have the size ViT-B/16 and learned from ImageNet-1K. The hours follow from measured times for one epoch.

> **Calculation.** GPU-hours on four H100 GPUs, minutes for one epoch × epochs × 4 ÷ 60: PhiJEPA: 3.8 min × 400 epochs × 4 ÷ 60 = 101; I-JEPA: 5.6 min × 600 epochs × 4 ÷ 60 = 224; MoCo v3: 13.0 min × 300 epochs × 4 ÷ 60 = 260; MAE: 3.0 min × 1,600 epochs × 4 ÷ 60 = 320; LeJEPA: 10.8 min × 300 epochs × 4 ÷ 60 = 216; iBOT: 19.8 min × 400 epochs × 4 ÷ 60 = 528

| Recipe                    | Epochs |                                                                                   Work, 10¹⁸ FLOP | GPU-hours |            Attentive test, ImageNet-1K | Pascal VOC, mIoU | ADE20K, mIoU |
|:--------------------------|-------:|--------------------------------------------------------------------------------------------------:|----------:|---------------------------------------:|-----------------:|-------------:|
| PhiJEPA                   |    400 | 56 [Yamada and Tsai 2026, Section 4.2 Frozen-feature quality and robustness, ‘Pre-training cost’] |       101 |                                  75.6% |             69.3 |         30.7 |
| I-JEPA                    |    600 |                                                                                                75 |       224 |                                  73.7% |             61.4 |         25.4 |
| MoCo v3                   |    300 |                                                                                               108 |       260 | 77.7% [Yamada and Tsai 2026, Figure 3] |             68.4 |         32.1 |
| MAE                       |  1,600 |                                                                                               115 |       320 |                                  76.2% |             52.1 |         25.7 |
| LeJEPA, rebuilt by others |    300 |                                                              121 [Yamada and Tsai 2026, Table 11] |       216 |                                  77.8% |             67.8 |         31.9 |
| iBOT                      |    400 |                                                                                               263 |       528 |                                  79.9% |             70.9 |         35.6 |

The table shows three things.

- **Work and hours disagree.** LeJEPA needed 1.6 times the work of I-JEPA and about the same number of hours. The paper does not explain this, and LeJEPA was timed with a rebuilt program.
- **At similar work, an old and a new recipe are level.** MoCo v3, MAE, and LeJEPA needed nearly equal work. The old contrastive recipe with a teacher and the new one without are level within one point in all three tests. MAE is far behind in segmentation of Pascal VOC with a linear classifier, for which it was not made.
- **More work helps in the attentive test, and much less in segmentation.** The most expensive recipe is first in all three tests. But the recipe with the least work is second in Pascal VOC, and MAE is last there in spite of twice the work.

DINO is missing because its work was not counted. After 400 epochs, it reached 78.3%, 60.4, and 30.4 mIoU in the three tests.

The authors warn that these are comparisons of finished encoders and no experiments at equal work [Yamada and Tsai 2026, Section 4.2 Frozen-feature quality and robustness, ‘Pre-training cost’]. The lengths were chosen by the makers of the recipes. There is one training for each row [Yamada and Tsai 2026, Section 4.1 Setup, ‘Comparisons’], most hours are extrapolated from a few epochs, and the first row is the authors’ own method.

**To remember.** Read the cost and the test together. A recipe can be cheap and good in one test, and dear and behind in another.

### What no study has compared

The gaps can be named exactly. In the sources of this series, we found:

- no comparison of objectives at equal GPU-hours with repeated trainings,
- no controlled comparison on photographs of a recipe with a condition on the spread and one of the DINO type at equal work,
- no comparison of the two ways to avoid a moving teacher, a condition on the spread and a frozen teacher,
- no recipe with a condition on the spread that was trained on a billion images,
- no comparison of objectives on photographs with small, distant objects.

**To remember.** Whoever claims that one objective is the best for a given budget has no source for it. A small comparison of one’s own, on one’s own data, is worth more here than in most questions.

### A table for decisions

| If this holds                                                                                  | Consider                                                 | Evidence, and its limit                                                                                                 |
|:-----------------------------------------------------------------------------------------------|:---------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------|
| The encoder will be fine-tuned, and the budget is small                                        | MAE                                                      | quality plotted against work, in a study without a new method. Segmentation, recipes up to 2021                         |
| The encoder stays fixed, simple classifiers follow, and a tuned recipe exists for similar data | DINO type                                                | best fixed encoders at high cost. Compared at equal updates, not at equal work                                          |
| The collection is small or uneven, and there is no time for tuning                             | a condition on the spread (LeJEPA, VISReg)               | stable in trials by its makers, on collections of 11,000 to 115,000 images. On ImageNet-1K up to 2.5 points behind DINO |
| Several views are wanted, but memory allows only small steps                                   | a condition on the spread, steps of 128 images and more  | recommended by its makers. Recipes with hidden patches need less memory still                                           |
| Videos, recognition of things                                                                  | LeVJEPA                                                  | equal work, one size, one run for each recipe, by its makers                                                            |
| Videos, recognition of movements                                                               | a short pixel teacher, frozen, then a student (SALT)     | nearly equal work after our correction, one run each, by its makers                                                     |
| Millions of pairs with good captions                                                           | comparing or writing. Writing, if text in images matters | equal cost, one group                                                                                                   |
| The encoder is only a part of a language model that is trained jointly                         | no separate pretraining, as a first trial                | one study, no additional data                                                                                           |

**The group** has photographs, an uneven collection, and one week. It will use its encoder with fixed weights and few labels, so MAE, the first row of the table, is not its first choice (see Lecture 2 §7). Two plans remain: its DINO type with small images in the first epochs, for which Lecture 3 plans 850 GPU-hours, and a recipe with a condition on the spread, which costs 823. Cost does not decide between them. Both may also lose some accuracy, 1.6 points in the paper on small images first (see Lecture 3 §3) and up to 2.5 points on ImageNet-1K and four on similar data sets in §3 of this lecture.

What decides is the risk of a failed training. DINO failed without tuning on a collection that was small and uneven. The group’s collection is uneven, but not small, so a trial is needed. The group trains both recipes for ten epochs, each in the form of its main run, at no more than 110 and 82 GPU-hours. It tests both encoders on the photographs of the first test in Lecture 2 §7, from cameras that the classifier has not seen, and it checks how widely the outputs differ. If the DINO type trains normally, the group keeps it, because it was ahead or level in the linear test in both comparisons of §3. Otherwise, it takes the recipe with fewer settings.

> **Calculation.** Ten epochs of both recipes: DINO type: 110 GPU-hours; Condition on the spread, 2 + 6 views: 82 GPU-hours; Remaining: 1,344 − 192 = 1,152

A normal trial is no guarantee, because some failures come late. The group therefore repeats both tests during the main run. Until about epoch 40, it can still change to the other recipe within the week. The box below gives the assumptions.

> **Calculation.** What a trial of ten epochs covers, with 1,024 images in each step: Trial: 10 million × 10 ÷ 1,024 = 98,000 steps; Main run: 10 million × 100 ÷ 1,024 = 977,000 steps; Hours that can be lost before the other recipe no longer fits: 1,152 − 823 = 329; One epoch with small images: (850 − 25 × 10.97) ÷ 75 = 7.7 hours; 329 ÷ 7.7 = 43 epochs of the DINO type with small images first

**To remember.** Choose the objective by the later use and by the risk of a failed training, not by an advertised factor. Use a short trial to find an early failure, and continue the tests during the main run.

Assumptions in the plan of the group

This box lists what the hours of the two plans rest on.

- **The DINO type with small images first.** The 850 GPU-hours are the careful estimate of Lecture 3. It would be 680 only if both runs of the paper had the same number of epochs, and about 1,000 by the smallest saving in that paper.
- **The recipe with a condition on the spread.** The 823 GPU-hours hold for full image size, six small views and not eight, and no slow copy of the encoder. Small images in the first epochs have not been tested with it, so the two savings may not be added.
- **The used share.** Both estimates assume 35%. Recipes can differ in this, as the table with work and hours above shows.
- **The failure of DINO.** The collection in that study had 115,000 images and was uneven. Which of the two was the cause is not known.
- **The length of the trial.** Ten epochs are about 98,000 steps of 1,024 images. The instability described in §2 appeared in runs of more than 500,000 steps. The trial also ends before the DINO type changes to full images, so this change has to be watched in the main run.
- **What is not counted.** The tests of open encoders, the measurement of the speed, and a reserve are missing here. Lecture 6 §7 includes them and drops the separate trial. The change is then possible until about epoch 47, or until about epoch 37 if the main run needs 1,000 GPU-hours.

**To remember.** The two plans are equal only within these uncertainties. What the trial can show is an early failure, and nothing about the final accuracy.

## 9. Summary

**In short.** Agreement alone is satisfied by a useless constant output. What is added against it can be a comparison, a moving teacher, a balance, a condition on the spread, or a frozen teacher. Each works, and each has a price. The teacher costs a sixth of the work in a recipe with many views, so its removal does not make training several times faster. At equal cost, the known differences between objectives depend on the test.

- **Collapse is real, and a loss of agreement does not show it.** Without protection, the accuracy falls to the level of guessing (§1).
- **The moving teacher does two things.** It helps against collapse, where it can be replaced, and it improves the result, by about four points in one experiment (§2).
- **A condition on the spread replaces teacher and predictor.** It saves the teacher’s share, 16% for the group, and simplifies the settings. “Three times faster” counts epochs. For the same network, the work is about equal, and in measured time a factor of about 1.6 remains in favour of the new recipe (§3).
- **The factors of 6 to 21 with videos** need two changes together: teacher and predictor are omitted, and most patches of every view are left out (§4).
- **A frozen teacher** gave two to four points more than a moving one at nearly equal work (corrected by us), in one study with videos by its makers (§5).
- **The target decides which test is won.** Descriptions help simple classifiers. Pixels need no teacher, but they need a decoder in training and fine-tuning or a richer classifier afterwards (§6).
- **Captions** make collapse a minor problem and demand good pairs. With very large networks, training without text caught up (§7).
- **At equal GPU-hours,** no objective has been shown to be the best (§8).

| Against collapse                          | Additional work                                                   | Additional settings                              | Does the loss show progress?             |
|:------------------------------------------|:------------------------------------------------------------------|:-------------------------------------------------|:-----------------------------------------|
| Pixels as the target                      | no teacher, but a decoder, 55% of a step in MAE with a ViT-B/16   | few                                              | yes, for pixels                          |
| Comparing images or captions              | little, but large steps                                           | temperature, size of the step                    | yes, for the comparison                  |
| Moving teacher, with predictor or balance | 16 to 35% of a step with photographs, 49% in V-JEPA 2 with videos | speed of the teacher, temperatures, their course | no                                       |
| Condition on the spread                   | very little                                                       | one weight                                       | yes, according to the makers             |
| Frozen teacher                            | first stage and the teacher’s passes, together 60% in one case    | length and size of the teacher                   | yes for the student, not for the teacher |

The objective determines what is demanded of each image. Which images are worth the effort at all is the question of Lecture 5.

**To remember.** Read an advertised speedup of an objective as three questions. Is it counted in epochs, work, or hours? What else was changed? In which test is the quality equal?

## 10. Open questions

- **Is one shape of the outputs right for all uses?** SIGReg demands a round cloud for every collection. In an uneven collection, a few species make up most of the images, and a cloud with separate groups might be more natural. The authors argue with the worst case over tasks. For a known task, another shape may be better.
- **Which descriptions make a good frozen teacher?** In SALT, neither the loss of the teacher nor the spread of its outputs predicted the quality of the student.
- **What remains of the four points?** Without a moving teacher, recipes were behind on ImageNet-1K in several studies, but not in all tests. It is not known whether longer training, larger networks, or a slow copy at the end closes the gap.
- **How do recipes with a condition on the spread behave at large scale?** The networks and collections in their papers are far smaller than those of DINOv3 (Siméoni et al. 2025).
- **Do the savings of the objective and of Lecture 3 add up?** Small images in the first epochs were tested with DINOv2, not with a condition on the spread.

**To remember.** The second and the last question can be examined with a ViT-S and a few hundred GPU-hours. The others need larger means.

## 11. Check yourself

**Explain**

1.  Why is a constant output a perfect solution for agreement, but a bad one for training with labels?
2.  A colleague says: “The teacher is only a copy of the student, so it cannot prevent anything.” What is right about this, and what is missing?
3.  Why can patches be left out in every view of LeVJEPA, but not in the teacher of V-JEPA 2?

**Estimate**

4.  The group considers a DINO type with two large and four small views and a moving teacher on the large ones. A large view needs 34.9 GFLOP for a forward pass, a small one 6.34. How large is the teacher’s share?
5.  Recipe A trains for 100 epochs with 315 GFLOP for each image, recipe B for 800 epochs with 57 GFLOP. Which one needs more work, and by what factor?
6.  A teacher keeps the share $m = 0.99$ of its weights in each step. By about how many steps does it lag behind? The group doubles the size of its steps. What happens to the delay, counted in images?

**Diagnose**

7.  After three days, the loss of a training with a moving teacher has fallen to almost zero. The group is pleased. What do you ask for?
8.  A paper reports: “Our objective without a teacher is five times cheaper than the baseline at equal accuracy.” The new method hides 80% of the patches, the baseline hides none in the teacher. Which experiment is missing?
9.  A frozen teacher and a moving teacher are compared at equal numbers of steps. The frozen one wins. Name two costs that you have to look up before you call it cheaper.

**Decide**

10. A hospital has 20,000 microscope images without labels, one GPU, and nobody with experience in tuning. The encoder will be used with a simple classifier. Which objective would you try first, and which test would you carry out before it?
11. Your encoder will be fine-tuned for segmentation, and you have 200 GPU-hours. Would you choose a recipe with ten views because it has the best linear test?

Answers

1.  Agreement only measures the distance between two outputs of the same image, and this distance is zero. Labels differ between images, so a constant output is wrong for most of them. With 1,000 equally frequent classes, the loss stays at 6.9 or above (§1).
2.  It is right that the slowness alone guarantees nothing: without a predictor or balanced categories, BYOL and DINO collapse in spite of the teacher or with an exact copy. What is missing is the interplay. The predictor or the balance removes the pressure to collapse, and the slow teacher provides stable targets and better quality (§2).
3.  LeVJEPA only compares summaries of the views, and a summary can be computed from few patches. The teacher of V-JEPA 2 has to describe the hidden places, so it must see them (§4).
4.  Student: 3 × (2 × 34.9 + 4 × 6.34) = 285 GFLOP. Teacher: 2 × 34.9 = 70. Share: 70 ÷ 355 = 20% (§2).
5.  A: 31,500. B: 45,600, in GFLOP times epochs. B needs 1.4 times as much, although each of its images costs less than a fifth (§3).
6.  By about 100 steps. With steps twice as large, it is still about 100 steps, but twice as many images. To keep the delay, $m$ has to be adjusted to 0.98 (§2).
7.  A test of the fixed encoder on a small labelled set, and the spread of the outputs over many images in all directions. A loss near zero is what one form of collapse looks like (§1). In the DINO type, a collapse to even answers would leave the loss high (§2).
8.  The baseline and the new objective with the same share of hidden patches, or a separate calculation of both savings. It may be that the whole factor comes from the hidden patches (§4).
9.  The training of the frozen teacher, and its passes during the training of the student. In addition, the size of the images and of the teacher (§5).
10. A condition on the spread such as SIGReg, because it has one weight, works with small steps, and trained with 11,000 galaxies without tuning. Before that, a finished pretrained encoder should be tested with the same classifier, which costs far less than a training (§3, Lecture 2).
11. Rather MAE. At the same work and after fine-tuning for segmentation, it was ahead of the DINO type in one study. The linear test does not describe the later use. If labelled images exist in large numbers, training with labels is a further competitor (§8).

**To remember.** Two calculations answer most questions about costs: epochs times work for one image, and the share of the part that is to be removed.

## 12. Limits of the evidence

**In short.** That collapse occurs without protection, and that several protections work, is well established. The comparisons of quality are weak: mostly one training for each row, often by the authors of one of the methods, and nearly always with ImageNet-1K. The costs for the group are calculated and not measured.

- **The group is made up,** and its hours rest on an assumed used share of 35% (see Lecture 1 §4).
- **Authors compare their own methods.** This holds for LeJEPA, VISReg, LeVJEPA, SALT, PhiJEPA, and CAPI. LeJEPA, VISReg, and LeVJEPA also share authors, so three papers in favour of a condition on the spread are not three independent confirmations.
- **Single trainings.** Of the studies used here, the experiments of BYOL were repeated three times. For most others, no repetition is reported. Differences below about one point are treated as undecided.
- **The correction of SALT’s work is ours.** It assumes that work is proportional to the number of pixels, and that the printed value belongs to 256 pixels.
- **The separation of LeVJEPA’s saving is ours.** It assumes that V-JEPA 2 joins two successive frames of a clip of 16 in each patch, neglects the attention between the tokens, and reproduces the published factor only roughly, 3.9 against 5.6 for the ViT-L. With the attention included, the same estimate gives 4.9.
- **Original papers on CLIP, SimCLR, and SigLIP** were not read for this lecture. Their principle is described from general knowledge and from the papers that compare with them.
- **Preprints.** Several papers of 2026 had not appeared in a journal or at a conference when they were read.

**To remember.** Rely on the mechanisms and on the calculation of costs. Treat every ranking of objectives as a hypothesis for your own data.

Table of evidence

| Result                                               | Source                                   | Kind of evidence                                              | Cases                                                   |
|:-----------------------------------------------------|:-----------------------------------------|:--------------------------------------------------------------|:--------------------------------------------------------|
| Accuracy at the level of guessing without protection | Grill et al. 2020, Caron et al. 2021     | own experiments                                               | ResNet-50, three runs. ViT-S/16, no repetition reported |
| Four points less without a slow teacher              | Caron et al. 2021                        | own experiments, 300 epochs                                   | ViT-S/16, no repetition reported                        |
| Teacher causes 16 to 35% of a step                   | ours, with Lecture 1                     | calculation by formula                                        | ViT-B/16                                                |
| Teacher-free recipe 2.5 points behind DINO           | Wu et al. 2026                           | own training against published encoder                        | ViT-B/16, 400 epochs, more work                         |
| Level with DINO in the linear test                   | Yamada et al. 2026                       | published and rebuilt encoders, same test                     | ViT-B/16, 300 against 400 epochs                        |
| DINO at 5% on an uneven collection                   | Wu et al. 2026                           | without careful tuning of DINO                                | ViT-S/8, 115,000 images                                 |
| A third of the epochs is about the same work         | ours, with a count by Yamada et al. 2026 | calculation                                                   | ViT-B/16                                                |
| 5.6 to 20.8 times less work with videos              | Kuhn et al. 2026                         | counted, equal epochs                                         | three sizes, a fifth of one collection                  |
| Order at equal work with videos                      | Kuhn et al. 2026                         | own comparison                                                | ViT-B, one run each                                     |
| Frozen teacher ahead at nearly equal work            | Li et al. 2025, work corrected by us     | own comparison                                                | ViT-L, one run each                                     |
| Descriptions 66.9%, pixels 40.7%                     | Assran et al. 2023                       | own experiment                                                | ViT-L/16, 1% of the labels, different lengths           |
| Comparing and writing cost the same                  | Tschannen et al. 2023                    | measured on the same processors                               | ViT-B/16, ViT-L/14                                      |
| Without text ahead from five billion weights         | Fan et al. 2025                          | controlled data, work not equal                               | five sizes                                              |
| Encoder without pretraining on a par                 | Brown et al. 2026                        | equal total work                                              | language models up to 6.4 billion weights               |
| MAE more economical than DINO                        | Koppula et al. 2022                      | comparison without a new method, quality plotted against work | ViT-B, ViT-L, segmentation and detection                |
| DINOv2 recipe first on images                        | Englert and Dubbelman 2026               | comparison study, equal updates                               | single frames or clips from one collection of videos    |

## Further reading

- Grill et al., *Bootstrap Your Own Latent* (2020): Section 5 takes the method apart piece by piece, with three runs for each experiment (Grill et al. 2020).
- Caron et al., *Emerging Properties in Self-Supervised Vision Transformers* (2021): the comparison of ways to balance the categories is in the appendix (Caron et al. 2021).
- Balestriero and LeCun, *LeJEPA* (2025): read Section 6 on experiments first, and then the theory (Balestriero and LeCun 2025).
- Kuhn et al., *LeVJEPA* (2026): a model for reporting equal epochs and equal work side by side (Kuhn et al. 2026).
- Li et al., *Rethinking JEPA* (2025): the appendix with the table of work and accuracy is the most useful part (Li et al. 2025).
- Koppula et al. (2022): a comparison of objectives by quality and work that proposes no new method (Koppula et al. 2022).

Papers read and notes

**Sources.** The studies by Wu, Koppula, and Englert were read completely. Of the others, the passages on method, cost, and evaluation were used. No values were read off from figures.

**Where sources disagree with themselves.** SALT charges V-JEPA 2 with the work of larger images in one table and with that of the images used in another. Its hours for the first stage alone exceed those of the complete method. Its text prefers the smaller teacher, although the table gives a slightly higher average to a larger one. LeJEPA names 79% with a ViT-H/14 in the summary, and its text has no table row for it. CAPI calls its test linear in the summary and attentive in the methods. The page of LeVJEPA on the internet gives 67.5%, and the paper 69.5%, for the same network. Web-SSL is ahead of CLIP from five billion weights on according to the paper.

**Versions.** The scores and the work in the table of §8 are from the tables of the PhiJEPA preprint. The hours were calculated by us from the published minutes for one epoch, and they agree with the published totals within 1%. For I-JEPA, Lecture 1 §5 uses the published duration of the whole run and obtains 225 GPU-hours instead of 224.

**Work of LeJEPA’s own networks.** The comparison with I-JEPA in §3 was calculated for equal networks and for two large and six small views. With the eight small views that the authors recommend, LeJEPA’s work would be about a fifth larger than I-JEPA’s. Its time was measured with a rebuilt program. For the networks of the paper, a ViT-L against a ViT-H, only the number of weights is known to us, 304 against 632 million. If the work is proportional to it, LeJEPA’s run needed about half of I-JEPA’s. The other network of the comparison, ConvNeXtV2-H, has 660 million weights, and its work cannot be derived from them.

> **Calculation.** The same comparison for networks of different size: 100 × 315 ÷ (300 × 98) × 304 ÷ 632 = 0.52

**The analysis of the predictor.** It is a simplification with one number for each network. Jing and others show that comparing images does not exclude the collapse onto few directions either [Jing et al. 2021, Abstract].

## References

- Assran et al. 2023. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. https://arxiv.org/abs/2301.08243
- Assran et al. 2025. V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. https://arxiv.org/abs/2506.09985
- Balestriero and LeCun 2025. LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. https://arxiv.org/abs/2511.08544
- Bardes et al. 2021. VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning. https://arxiv.org/abs/2105.04906
- Brown et al. 2026. Unbundling Multimodal Vision Encoding. https://arxiv.org/abs/2611.17334
- Caron et al. 2021. Emerging Properties in Self-Supervised Vision Transformers. https://arxiv.org/abs/2104.14294
- Chen and He 2020. Exploring Simple Siamese Representation Learning. https://arxiv.org/abs/2011.10566
- Darcet et al. 2025. Cluster and Predict Latent Patches for Improved Masked Image Modeling. https://arxiv.org/abs/2502.08769
- Englert and Dubbelman 2026. A Controlled Study of Self-Supervised Image and Video Pretraining under Limited Resources. https://arxiv.org/abs/2608.13183
- Fan et al. 2025. Scaling Language-Free Visual Representation Learning. https://arxiv.org/abs/2504.01017
- Fang et al. 2026. Let ViT Speak: Generative Language-Image Pre-training. https://arxiv.org/abs/2605.00809
- Fini et al. 2024. Multimodal Autoregressive Pre-training of Large Vision Encoders. https://arxiv.org/abs/2411.14402
- Geusen and Konukoglu 2026. Mask-supervised Object-centric Representation Learning with LeJEPA. https://arxiv.org/abs/2607.02404
- Grill et al. 2020. Bootstrap your own latent: A new approach to self-supervised Learning. https://arxiv.org/abs/2006.07733
- Jing et al. 2021. Understanding Dimensional Collapse in Contrastive Self-supervised Learning. https://arxiv.org/abs/2110.09348
- Koppula et al. 2022. Where Should I Spend My FLOPS? Efficiency Evaluations of Visual Pre-training Methods. https://arxiv.org/abs/2209.15589
- Kuhn et al. 2026. LeVJEPA: Efficient &amp; Scalable Video Pretraining without the Heuristics. https://arxiv.org/abs/2608.27395
- Li et al. 2022. Scaling Language-Image Pre-training via Masking. https://arxiv.org/abs/2212.00794
- Li et al. 2025. Rethinking JEPA: Compute-Efficient Video SSL with Frozen Teachers. https://arxiv.org/abs/2509.24317
- Siméoni et al. 2025. DINOv3. https://arxiv.org/abs/2508.10104
- Tian et al. 2021. Understanding self-supervised Learning Dynamics without Contrastive Pairs. https://arxiv.org/abs/2102.06810
- Tschannen et al. 2023. Image Captioners Are Scalable Vision Learners Too. https://arxiv.org/abs/2306.07915
- Wan et al. 2024. LocCa: Visual Pretraining with Location-aware Captioners. https://arxiv.org/abs/2403.19596
- Wu et al. 2026. VISReg: Variance-Invariance-Sketching Regularization for JEPA training. https://arxiv.org/abs/2606.02572
- Yamada and Tsai 2026. PhiJEPA: Denoising Latent Predictions for Visual Representation Learning. https://arxiv.org/abs/2611.27516
