# Fewer and better images

Source: https://xserban.github.io/folia/efficient-ssl/posts/e4-data/ · Version 0.25 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Abbas et al. 2023, Section 4.2 Extreme semantic redundancy at web-scale], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture asks how a pretraining run can do with fewer images, and when the choice of the images is worth its cost. The lecture is the fifth of the series. It uses the units of cost and the kinds of pretraining from Lecture 1, and recalls them where they are needed.*

## Introduction

An encoder is the network that turns an image into features for later tasks. In self-supervised pretraining it learns from images without labels, by solving a task that is made from the images themselves. The computing time of such a run is the product of three factors: the number of images that are processed, the work for each image, and the time for each unit of work. Lecture 3 lowers the second factor. This lecture is about the first.

One training step costs the same for every image, whatever the image shows. A photograph that repeats another one therefore costs as much as a new one, and so does a photograph that the network has long learned. Large collections contain many repetitions. In LAION-440M, a filtered collection of images and captions from the web, half of the images had a near-copy [Abbas et al. 2023, Section 4.2 Extreme semantic redundancy at web-scale] by the measure of one study. This suggests that a run could do with fewer images. Whether it can depends on two questions: what the search for the right images costs, and how much accuracy is lost compared with leaving out images at random, which costs nothing.

**Running example.** All lectures of the series follow the same group. **The group is made up.** It has 8 A100 GPUs for one week, which is 1,344 GPU-hours, and 10 million photographs from wildlife cameras, without labels. Such a camera stands in one place and takes long series of pictures that are nearly alike. The group trains a Vision Transformer of the size ViT-B/16 on images of 224 × 224 pixels. Its first plan is a masked autoencoder (MAE), which hides three quarters of the image and learns to predict the missing pixels. Lecture 1 §4 calculates that 300 passes over the 10 million images take 438 GPU-hours, a third of the budget, if the GPUs reach 35% of their peak speed.

An open DINOv3 model with the same network, a ViT-B/16, exists. This lecture assumes that the tests of Lecture 2 §7 have failed, so that the group trains an encoder of its own.

**What is known, and for which training.** Little of the evidence concerns self-supervised training on images alone. Near-copies and the selection of batches were mainly studied on networks that learn from pairs of images and captions, and several other methods on classifiers with labels. The text names the kind of training for each result, and §10 collects them in one table.

**Terms.** An *epoch* is one pass over the whole collection, a *step* is one update of the network with one batch of images, and *work* is counted in floating-point operations (FLOP). The *used share of the peak* is the part of a GPU’s peak speed that the training reaches, and it turns work into *GPU-hours*. Lecture 1 explains work in §3, hours in §4, and epochs in §5. Features are judged by a linear test, a linear classifier trained on the fixed features, by *nearest neighbours* (k-NN), or by fine-tuning, which trains the whole network on the new task. Networks trained with captions are also judged by zero-shot accuracy: the class names are written as captions, and each image is given the class whose caption fits best. Two runs of the same recipe do not give the same accuracy. Lecture 1 §2 therefore treats a difference below about one point as undecided if each method was trained once. It calls this limit its own cautious choice.

**Outline.** §1 sets up the accounting that all later sections use. §2 removes near-copies once, before the training. §3 asks which mixture of images a collection should have. §4 chooses images anew at each step with the help of a second network, and §5 skips images at random and gives the others more weight. §6 turns to images that replace photographs: distilled sets, drawings from formulas, and pictures from a generator.

**To remember.** Compare every method that selects images with two alternatives that need no method: the same number of images chosen at random, and a shorter run on all images.

## 1. The price of a selection

**In short.** At a fixed number of epochs, a selection saves work if choosing the images costs less than training on those that are left out. If the remaining images are used more often instead, nothing is saved. A choice made once before the training is cheap if a public network can judge the images, because one look at an image is little beside hundreds of training passes. A choice repeated at every step is expensive, because each candidate has to be looked at each time. The saving itself comes from training on fewer images. What the selection contributes is the accuracy that is kept in comparison with a random choice.

Methods that reduce the number of images report their success in different units. One counts training steps, another the images in the collection, a third the hours. A method that halves the number of steps and doubles the cost of each step saves nothing. Before any method is discussed, this section therefore puts all of them into one calculation.

### Three places for a selection

A selection can act at three moments. **Before the training**, the collection is reduced once, and the run uses what remains. **Between epochs**, some images are skipped for one epoch and may return in the next. **At every step**, the network looks at more candidates than it trains on and picks some of them. The three can be combined, and they differ in how often an image has to be looked at in order to be judged.

Let a run without selection take $T$ steps, each at the cost $C$. With a selection it takes $T'$ steps. Each of them costs $\alpha C$, where the factor $\alpha$ is larger than 1 if images are judged during the step. The preparation, for example a search for near-copies, costs $C_0$ once. The work saved is

$$
\Delta = T\,C - \left(T'\,\alpha\,C + C_0\right).
$$

The first term is the ordinary run, and the bracket is the run with selection. Many papers report $T/T'$, the ratio of the steps. It overstates the saving as soon as $\alpha$ is larger than 1 or $C_0$ is not small.

### A choice made once

To judge the similarity of images, a pretrained network has to turn each of them into an embedding, a list of numbers that is similar for images with similar content. This needs one forward pass for each image, and nothing is trained.

**The group’s selection before the training.** One epoch of MAE on 10 million images takes 1.46 GPU-hours. An embedding of all images with a pretrained ViT-B/16 takes 0.9 GPU-hours, or about 0.6 epochs. It costs less than an MAE epoch because it has no backward pass and no decoder, although it sees all tokens. Grouping the embeddings and comparing them adds about 2.5 GPU-hours, if we scale the hours that one study reports for 440 million images.

> **Calculation.** One epoch of MAE for the group: Work for one image: 57.4 GFLOP (see Lecture 1 §3); 10 million images: 5.74 × 10¹⁷ FLOP; One GPU-hour: 35% of 312 TFLOP/s × 3,600 s = 3.93 × 10¹⁷ FLOP; 5.74 ÷ 3.93 = 1.46 GPU-hours, and 300 epochs take 438

> **Calculation.** Embedding of 10 million images: One forward pass of ViT-B/16 with all 196 patches and the class token: 34.9 GFLOP; 10 million images: 3.49 × 10¹⁷ ÷ 3.93 × 10¹⁷ = 0.89 GPU-hours; 0.89 ÷ 1.46 = 0.6 epochs

> **Calculation.** Grouping and comparing, scaled from 440 million images: 110.3 GPU-hours × 10 ÷ 440 = 2.5 GPU-hours; Assumes that the time grows in proportion to the number of images

Together this is about 3.4 GPU-hours. If half of the images can go and the number of epochs stays at 300, the run falls from 438 to 219 GPU-hours, and about 216 are saved. That half can go is an assumption. §2 shows how the group would measure the share. The 216 GPU-hours depend on it, but the decision hardly does: the preparation is already paid if 0.8% of the images leave. All hours assume the used share of the peak of 35% (see Lecture 1 §4), and that images are loaded as fast as the GPU processes them.

> **Calculation.** Work saved with half of the images: 300 epochs on 5 million images: 438 ÷ 2 = 219 GPU-hours; Preparation: 0.9 + 2.5 = 3.4 GPU-hours; 438 − 219 − 3.4 = 216 GPU-hours

> **Calculation.** Smallest share that pays for the preparation: 3.4 ÷ 438 = 0.8%

The reason for this small threshold is the repetition. Each image that is left out saves 300 training passes, while the preparation costs about 2.3 passes for each image of the collection, whether it leaves or stays. The threshold rises for a run with few epochs. With a single epoch over a very large collection, the group’s preparation would cost more than twice the training itself.

> **Calculation.** Preparation compared with a single epoch: 3.4 ÷ 1.46 = 2.3

### A choice at every step

If the judgement changes with the state of the network, it has to be repeated. A training pass costs about three forward passes, one forward and a backward pass that is about twice as expensive (see Lecture 1 §3). The study in §4 counts in the same way [Evans et al. 2024, A.4 FLOP calculations for JEST / Flexi-JEST]. Suppose that five candidates are judged for each image that is trained on. The five forward passes and the training pass share one forward pass, because the chosen image has already been computed. The step then costs (3 + 5 − 1) ÷ 3 = 2.33 ordinary steps. Ten times fewer steps are therefore 4.3 times less work and not ten.

> **Calculation.** A step with five candidates for each trained image: In forward passes of the network: 3 for training, 5 for judging, 1 shared; (3 + 5 − 1) ÷ 3 = 2.33; 10 times fewer steps: 10 ÷ 2.33 = 4.3 times less work

| When images are judged                             | Example                            | Cost of a step, $\alpha$ | Paid once, $C_0$                                               | Saves work if                                                                           |
|:---------------------------------------------------|:-----------------------------------|------------------------:|:-----------------------------------------------------------------|:----------------------------------------------------------------------------------------|
| Before the training                                | removal of near-copies (§2)        |                       1 | about 2 epochs for the group                                     | more than about 1% of the images leave, and the others are still used for 300 epochs    |
| Between epochs                                     | random skipping with a weight (§5) |                       1 | nothing, the losses are known from training                      | any image is skipped                                                                    |
| At every step, 5 candidates for each trained image | selection of batches (§4)          |                    2.33 | training of a second network, and one pass of it over all images | steps fall by more than 2.33 times, and by enough to pay for the second network as well |

The table shows only the work. It does not say which row gives the better encoder.

### The comparison that decides

The accounting has an uncomfortable consequence. If half of the images are left out and the epochs stay the same, half of the work is saved, whichever half it is. A random half would save the same and need no embedding. A run over all images with half of the epochs would save the same as well. The work saved is thus no evidence for a method. The evidence is the accuracy at equal work, compared with these two alternatives. Of the studies in this lecture several report the first comparison, and we found none that reports the second for the removal of near-copies.

**To remember.** A selection made once before a long run, with embeddings from a public network, is almost free, so do not ask first what it costs. Ask how much better the result is than with a random choice of the same size. For a selection at every step, multiply the number of steps by the cost of a step before you believe a speedup.

## 2. Near-copies

**In short.** Images can differ in every pixel and still show the same thing. A pretrained network makes such pairs visible, because their embeddings lie close together. The number of pairs grows with the square of the number of images, so large collections are first divided into groups, and pairs are compared only within a group. In training with captions on a web collection, half of the images could leave with a loss of half a point of accuracy. At the three sizes at which a random choice was trained as well, it lost more, by half a point to two points on ImageNet. How many near-copies the camera photographs of the group contain is unknown and has to be measured.

Exact copies of a file are easy to find. Two versions of a product photograph with different margins, or two frames of the same empty clearing a minute apart, are not equal as files and yet may teach nearly the same. Such pairs are called near-copies here. The study that carries this section calls them semantic duplicates, pairs with a similar content that are not identical [Abbas et al. 2023, Abstract].

### Finding near-copies among millions

The method of this study is known as SemDeDup. It has four steps, which follow one another:

1.  **Embed.** A pretrained network computes the embedding of each image. The study used the image encoder of CLIP, a network trained on images and captions.
2.  **Group.** The embeddings are divided into groups of similar images with k-means, a method that places a given number of centres and assigns each image to the nearest one. For 440 million images there were 50,000 groups [Abbas et al. 2023, Section 3 SemDeDup, ‘Defining and identifying semantic duplicates’].
3.  **Compare.** Within each group, the similarity of all pairs is computed. It is the cosine similarity, which is 1 for embeddings that point in the same direction. A pair counts as near-copies if the similarity exceeds a chosen threshold [Abbas et al. 2023, Section 3 SemDeDup, ‘Defining and identifying semantic duplicates’]. The study itself states the threshold as a distance, 1 minus the similarity [Abbas et al. 2023, Section 4 SemDeDup on LAION], so that a larger value removes more images.
4.  **Keep one.** Of each set of near-copies one image stays. Which one matters little: keeping a random member or the most unusual one gave the same accuracy [Abbas et al. 2023, Table 3].

The second step makes the third affordable for very large collections. Among 440 million images there are 1.9 × 10¹⁷ comparisons if each image is compared with each. With 50,000 groups of equal size, only the comparisons within the groups remain, 3.9 × 10¹². The number falls by the number of groups. The study counted 4.6 × 10¹² [Abbas et al. 2023, Section 3 SemDeDup, ‘Clustering to reduce computation’], because real groups are unequal and large groups cost more than proportionally. The price of the shortcut is that near-copies in different groups are missed. By an estimate of the authors on part of the data, the method still found about nine of ten [Abbas et al. 2023, Table A1].

> **Calculation.** Number of comparisons: All pairs: (4.4 × 10⁸)² = 1.9 × 10¹⁷; 50,000 equal groups of 8,800 images: 1.94 × 10¹⁷ ÷ 50,000 = 3.9 × 10¹²

For the 10 million photographs of the group, the shortcut is not even needed. All pairs would take about 0.4 GPU-hours, less than the 2.5 that §1 takes over from the study.

> **Calculation.** All pairs for the group: 10 million images, each with each: 10¹⁴ comparisons; 768 numbers in each embedding, two operations for each: 1.54 × 10¹⁷ FLOP; 1.54 ÷ 3.93 = 0.39 GPU-hours, if the GPU reaches the same share of its peak

The four steps on 2,000 made-up points

Figure 1 carries out the four steps on a pool that we constructed: 2,000 points in the plane take the place of embeddings. They form six concepts of very different size, called A to F, and 30% of each concept are near-copies of another member. Because the copies are known, the figure can count what the method finds and what it removes by mistake.

**Figure 1.** Near-copies are found inside the groups with few comparisons. Teal points stay, grey rings are removed, and crosses mark the centres of the 20 groups. The threshold is a distance, as in the study. At the value shown at first, 614 points leave: 600 are copies, and 14 are different points that happen to lie very close. The two bars compare the number of pairs, 4,000,000 for all pairs and 239,696 within the groups. *Try:* raise the threshold to 3 × 10⁻⁴ and see hundreds of different points leave together with the copies. *Simplified:* two dimensions instead of several hundred, and a share of copies that we set ourselves.

**To remember.** The threshold decides what counts as the same. Look at pairs just below and just above it before you remove anything, because a slightly larger distance removes different images as well.

Unequal groups, settings, and what the study measured beside ImageNet

The number of comparisons is the sum of the squared group sizes. For equal groups it is the square of the number of images divided by the number of groups, and every deviation from equal size adds to it. In the study the groups held 8,748 images on average, and a few held more than 300,000 [Abbas et al. 2023, Figure A8]. One contained about 307,000 copies of the flag of the European Union [Abbas et al. 2023, Section 4.3 What do semantic duplicates look like?].

The settings mattered little in these tests. With 70,000, 50,000, or 10,000 groups, and 40% of the images kept, the accuracy was 67.1, 66.9, and 66.6% [Abbas et al. 2023, Table 1]. Embeddings from a CLIP network that had been trained on other data gave 66.96 instead of 66.90% [Abbas et al. 2023, Table 2], so a public network was good enough here. The threshold was set by hand for each collection, on a tenth of the groups [Abbas et al. 2023, Section 6.5 Choosing the deduplication threshold ϵ epsilon], so as to reach the wanted size.

On six test sets that differ from the training data, the average rose slightly when 37% of the images were removed and was equal when half were removed [Abbas et al. 2023, Section 4.4 Training on semantically deduplicated data improves efficiency].

**To remember.** In this study the number of groups and the choice of the public network changed the result by about half a point or less. Spend the effort on the threshold and on the question of how much to remove.

### Similarity against chance

The study trained CLIP networks with a ViT-B/16 on LAION-440M, always for 32 epochs, so that a smaller collection also means fewer steps [Abbas et al. 2023, Section 4.1 Datasets and Training, ‘CLIP training’]. With all images the zero-shot accuracy on ImageNet was 68.7%, and with half of the images and half of the steps 68.3% [Abbas et al. 2023, Table 4]. Half of the work was thus saved for half a point.

Now the comparison that §1 asks for. The appendix of the study reports the same training on images left out at random. Figure 2 shows both.

**Figure 2.** Choosing by similarity loses less accuracy than chance. On ImageNet the distance is widest at about half of the images and small at 80%. Zero-shot accuracy on ImageNet of CLIP networks with a ViT-B/16, trained for 32 epochs on part of LAION-440M. Teal: near-copies removed. Grey: images left out at random. The dashed line marks the training on all images. Values from Table A4 of Abbas et al. 2023. *Try:* move the marker to 60%, where only the random choice was trained, and compare it with the cleaned half at 50%. *Simplified:* the paper reports no spread between runs.

At 40% of the images kept, the accuracy is 66.9% after the removal of near-copies and 64.8% with random choice [Abbas et al. 2023, Table A4]. The advantage is 2.1 points. At 80% it is 0.5 points, and at 20% it is 1.4. These are the only three shares at which both were trained. Near 60% the distance is wider still: a random 60% gave 66.1% [Abbas et al. 2023, Table A4], less than the 68.3% of the cleaned half.

> **Calculation.** Advantage over random choice, in percentage points: 20% kept: 60.24 − 58.86 = 1.4; 40% kept: 66.90 − 64.82 = 2.1; 80% kept: 68.80 − 68.29 = 0.5

Other test sets, and a second collection

The distance to a random choice depends on the test. On the average of 24 test sets the advantage does not shrink towards 80%. It is 1.7, 1.7, and 1.6 points [Abbas et al. 2023, Table A4] at 20, 40, and 80%.

On LAION-233M, a collection that had not been filtered before, the distance on ImageNet was similar, 2.3 points: 63.6% against 61.3% at 55% kept, and 64.6% with all images [Abbas et al. 2023, Figure A6].

**To remember.** An advantage that shrinks on one test can stay on the average of many. Compare with a random choice on the test that is closest to your task.

What the study does not show is the second alternative, a shorter run on all images. It does show the opposite case. When the network trained on the cleaned half for as many steps as the ordinary run, it reached 68.9 instead of 68.7% [Abbas et al. 2023, Table A6]. At equal work the cleaned collection was therefore hardly better in this test. With three quarters of the steps the cleaned half reached 69.2% [Abbas et al. 2023, Table 4], more than with all steps. Differences of a few tenths of a point thus have no clear order here, in agreement with the limit of Lecture 1 §2. After the cleaning the run could be shortened, by a quarter without a loss and by half with a small one. Whether it could have been shortened as much without the cleaning was not tested.

The search itself was cheap, as the calculation of §1 leads one to expect. It took 110 GPU-hours against 11,541 for the training [Abbas et al. 2023, Table 5], about 1%. The hours cover grouping and comparing [Abbas et al. 2023, Table A2]. The computation of the embeddings is not listed.

> **Calculation.** Cost of the search: 110.3 ÷ 11,541 = 0.96%; The paper prints 0.0091 for this ratio

All of these results concern training with captions. For training on images alone, DINOv2 removed near-copies as well, but together with other steps of its preparation [Oquab et al. 2023, Figure 3], so that the effect of this step alone is not known (§3).

**To remember.** In the one study that compared, removing near-copies was better than chance by 0.5 to 2.1 points on ImageNet with its main collection, and by 2.3 with a second one. The small end of this range is too small to be certain after single runs. For training on images alone the advantage is unknown, so measure it on your own task.

### The share of near-copies in the group’s photographs

The numbers above come from web images and cannot be transferred to a camera in a forest. §1 assumed that half of the 10 million photographs can go. The group can measure this before it decides, but two obvious ways lead to wrong numbers.

**The first wrong way is a small random part of the collection.** If the group takes 1% of the photographs at random and searches for pairs in it, it misses most of them, because each partner of a photograph is in the sample only with a probability of 1%. Pairs and small sets stay invisible, and only sets of hundreds show themselves. The remedy is to draw the *questions* at random and to search for the answers in the whole collection. The group draws 1,000 photographs and compares each with all 10 million embeddings, which are 10¹⁰ comparisons and thus few for a GPU. If the cameras store place and time, it is enough to compare each photograph with those of the same camera.

> **Calculation.** Chance to find a partner in a sample of 1%: Set of 2: 1%; Set of 200: 1 − 0.99¹⁹⁹ = 86%

**The second wrong way is to count the photographs that have a near-copy.** A pair consists of two such photographs, but only one of them can go. If a photograph belongs to a set of $g$ near-copies, itself included, then one of $g$ stays. Averaged over the photographs that were drawn, the share that can go is

$$
\text{share that can go} = 1 - \text{mean of } \tfrac{1}{g}.
$$

**A small count by hand.** Suppose that five photographs were drawn, with sets of 1, 1, 2, 4, and 10 members. The two single ones stay completely, of the others 1/2, 1/4, and 1/10 stay. The mean is 0.57, so 43% can go, although 60% of the drawn photographs have a near-copy. With 1,000 instead of five photographs the uncertainty is at most about 3 percentage points. These set sizes are invented. The group has to find its own.

> **Calculation.** Share that can go in the small sample: Mean of 1/g: (1 + 1 + 1/2 + 1/4 + 1/10) ÷ 5 = 0.57; 1 − 0.57 = 43%; With a near-copy: 3 of 5 = 60%

> **Calculation.** Uncertainty with 1,000 photographs: The largest standard deviation of a value between 0 and 1 is 0.5; 1.96 × 0.5 ÷ √1,000 = 3.1%, for an interval of 95%

The formula assumes closed sets, in which each member resembles each other one. Long series form chains instead: the first photograph resembles the second and the second the third, but the first does not resemble the third. For series, the estimate is therefore only a first look. The group should run the removal itself, which takes a few GPU-hours, and count what remains for each camera.

How much of a chain stays

If each of 100 photographs resembles only its neighbours, the formula lets 34% stay. A program that keeps an image if it resembles none of those already kept lets 50% stay, and one that removes every image with an earlier near-copy lets 1% stay. The rule of the program thus matters as much as the threshold.

> **Calculation.** A chain of 100 similar photographs: Formula: (98 × 1/3 + 2 × 1/2) ÷ 100 = 34%; Every second one is kept: 50%; Only the first is kept: 1%

**To remember.** For a series, state the rule by which images are removed. The same threshold can leave half of a chain or a single image.

Two further points are our own reasoning and not measured results. The first concerns the threshold, which needs as much care as the share. A camera photographs the same background thousands of times, and an animal may fill only a few patches. The embedding of a public network describes mainly what fills the image. Two photographs of the same clearing, one with a small deer at the edge and one without, can therefore lie closer together than two photographs of the same deer. A removal by similarity could then delete the animals and keep the clearing. To check this, the group collects about a hundred pairs with and without an animal from the same camera and looks at which threshold they would be merged.

The second is whether the photographs of a series are superfluous at all. Ten pictures of a deer that turns are ten natural views, with changes of posture and light that views cut from a single picture do not contain. Only a comparison with a random part can tell whether the training profits from them.

**The group’s test.** Suppose that the removal has shown that about half can go. Before the long run the group compares three short ones with equal work, 15 epochs of all images each: all photographs for 15 epochs, a random half for 30 epochs, and the cleaned half for 30 epochs. If another share can go, the random part gets the size of the cleaned one, and the epochs are adjusted. Three runs of each kind, as Lecture 1 §2 advises, show how much chance contributes. The nine runs take about 200 GPU-hours, 15% of the week. The encoders are compared on a small labelled set from cameras that do not occur in the training. Photographs of the same camera on both sides would reward the memory of a place.

> **Calculation.** Cost of the short test: One run: 15 × 1.46 = 22 GPU-hours, and 30 epochs of half the images are the same; Three kinds, three runs each: 9 × 21.9 = 197 GPU-hours; 197 ÷ 1,344 = 15%

A short test can rank the three differently from a long run. The group should therefore accept the cleaned half only if its advantage is clearly larger than the difference between equal runs, and otherwise prefer the simplest choice.

**To remember.** To estimate how much can go, draw photographs at random, search for the partners of each in the whole collection, and average 1/g. In long series this is only a first look, so count what the removal really leaves. Then test the threshold on pairs that differ only in the detail that matters for your task.

## 3. The composition of a collection

**In short.** Collections from the web show a few subjects very often and most subjects rarely. If each subject gets a quota, the same number of training steps gives features that are better on several tests. This changes what a fixed amount of work yields. It does not reduce the work. The best mixture depends on the test. At a fixed number of steps, a smaller, carefully made collection can be better than one that is a thousand times larger.

Near-copies are one kind of repetition. Another remains when they are gone. A web collection can hold a million different photographs of dogs and forty of a rare lizard. No two of the dogs are copies, and yet the network sees far more dogs than it needs. The question of this section is therefore no longer which image repeats another one, but how often each subject should appear.

### A quota for each subject

One study tested the effect directly. It took ImageNet, whose classes have about the same size, and made it uneven in several degrees, so that a few classes held most of the images. A network trained without labels then reached 82.7% with a linear classifier on the even version, and 79.0, 74.2, and 57.0% as the imbalance grew [Vo et al. 2024, Table 2]. Real collections have no classes, so groups of similar embeddings take their place, as in §2. Each group may give at most a fixed number of images, the quota. Groups that are smaller than the quota give all they have. The quota is chosen so that the total comes as close as possible to the wanted size [Vo et al. 2024, Section 3.3 Rebalancing datasets with hierarchical k-means, ‘Sampling from hierarchical k…].

An example: six groups hold 900, 500, 300, 150, 100, and 50 images, and 600 are wanted. With a quota of 112, the first four groups give 112 each and the last two give everything, together 598. A random choice of 600 would contain 270 images of the first group and 15 of the last. Figure 3 shows the two results beside the original collection.

> **Calculation.** A quota for 600 images: Quota 112: 4 × 112 + 100 + 50 = 598; Quota 113: 4 × 113 + 100 + 50 = 602, equally close, and we take the smaller; Random choice, first and last group: 600 × 900 ÷ 2,000 = 270, 600 × 50 ÷ 2,000 = 15

**Figure 3.** A quota makes the common subjects smaller and keeps the rare ones. Left: 2,000 made-up images in six groups, A to F. Middle: 600 images chosen at random keep the proportions. Right: 600 images with a quota for each group. *Try:* lower the wanted size to 300, and the quota falls below the size of group E. *Simplified:* the groups are the true subjects. In a real collection they have to be found by grouping the embeddings, which is never exact.

Why grouping once is not enough, and how DINOv3 does it in five levels

A common subject gets many groups from k-means, because the method places its centres where the images are dense. In web images 300 of 10,000 groups showed websites [Vo et al. 2024, Section 3.2 Rebalancing datasets with k-means]. A quota for each group would then give this one subject 300 quotas.

The remedy is to group the centres again, each level grouping the centres of the level below [Vo et al. 2024, Section 3.3 Rebalancing datasets with hierarchical k-means]. The many centres of a dense subject are merged on the way up, and the highest level covers the subjects more evenly. The quota is then applied from the top down: each large group divides its number of images among its parts by the same rule [Vo et al. 2024, Section 3.3 Rebalancing datasets with hierarchical k-means, ‘Sampling from hierarchical k…].

DINOv3 applied this to about 17 billion images from public posts, with five levels between 200 million and 25,000 groups [Siméoni et al. 2025, Section 3.1 Data Preparation, ‘Data Collection and Curation’]. The balanced part kept 1.7 billion [Siméoni et al. 2025, Section 3.1 Data Preparation, ‘Data Collection and Curation’]. Two further parts were added: images that resemble chosen reference collections [Siméoni et al. 2025, Section 3.1 Data Preparation, ‘Data Collection and Curation’], and public collections as they are, so that every tenth batch came from ImageNet-1K alone [Siméoni et al. 2025, Section 3.1 Data Preparation, ‘Data Sampling’].

**To remember.** Before you set a quota for each group, look at how many groups show the same common subject. Several groups for one subject multiply its quota.

### What a chosen collection changed in DINOv2 and DINOv3

Both models learn from images alone, with a network that has to agree with a slow copy of itself on different views of an image (the DINO type, see Lecture 1 §1). Both studies trained on chosen and on unchosen images for the same number of steps. The work is thus equal, and the accuracy is compared.

For DINOv2, 142 million images drawn at random [Oquab et al. 2023, Section 6.2 Pretraining Data Source] were the comparison, which is the fair one by the standard of §1. The chosen 142 million had been cleaned of near-copies and selected by their similarity to known collections, usually four images for each reference image [Oquab et al. 2023, Section 3 Data Processing]. The network was a ViT-g/14 [Oquab et al. 2023, Section 6.2 Pretraining Data Source], much larger than the ViT-B of our group, and it was trained for fewer steps than the final model [Oquab et al. 2023, Table 2]. In the linear test, ImageNet accuracy rose from 83.3% [Oquab et al. 2023, Table 2] to 85.8% [Oquab et al. 2023, Table 2], and the recognition of animal and plant species (iNaturalist 2018) from 68.0 to 82.3%. The segmentation of scenes (ADE20K) did not gain: 47.7 with the chosen images and 48.5 with the random ones, a difference too small to decide. ImageNet-22k, a much smaller collection made with human labels, was level on ImageNet with 85.9% [Oquab et al. 2023, Table 2], and behind on most other tests.

DINOv3 compared the two ideas separately. Its ablation was five times shorter than the final run [Siméoni et al. 2025, Section 3.1 Data Preparation, ‘Data Ablation’].

| Training images, 200,000 steps each |        ImageNet, nearest neighbours | ImageNet, linear test | Species, iNaturalist 2021 | Finding the same building, Paris |
|:------------------------------------|------------------------------------:|----------------------:|--------------------------:|---------------------------------:|
| All images as they came             | 80.1 [Siméoni et al. 2025, Table 1] |                  84.8 |                      70.1 |                             63.3 |
| Quota for each group                | 79.4 [Siméoni et al. 2025, Table 1] |                  85.4 |                      81.3 |                             85.2 |
| Similar to reference collections    | 84.0 [Siméoni et al. 2025, Table 1] |                  86.7 |                      86.0 |                             82.7 |
| Both, and public collections        | 84.6 [Siméoni et al. 2025, Table 1] |                  87.2 |                      87.0 |                             85.9 |

The quota alone brought much for species and buildings and almost nothing for ImageNet, where one of the two values even fell. The similarity to reference collections brought more for ImageNet. The study does not name its references. In DINOv2, whose procedure it follows, ImageNet was among them [Oquab et al. 2023, Section 3 Data Processing]. If this holds here too, a part of the gain is a better match between training and test (our remark). The authors conclude that no way of choosing was the best on every test [Siméoni et al. 2025, Section 3.1 Data Preparation, ‘Data Ablation’].

Text in images: when the mixture decides what is learned

Web-SSL gives the clearest case in which the mixture changes the ability and not only its level (Fan et al. 2025). From two billion web images, a small language model that also reads images [Fan et al. 2025, Appendix A Implementation Details, ‘Text filtering’] kept only those that contain text, which left half of the images, and a stricter version that asked for charts, tables, or documents left 1.3% [Fan et al. 2025, Section 4 Scaling Analysis and Findings]. A network with two billion parameters was trained on images alone and then connected to a language model. Together they answered questions on text and charts better by 6.4 percentage points with the lighter filter [Fan et al. 2025, Section 4 Scaling Analysis and Findings] and by 13.6 with the stricter one, which lost 2.1 points on general questions [Fan et al. 2025, Table 2]. All runs saw two billion images, the filtered ones several times. The filter saved storage and no training work, and its own pass over all two billion images comes in addition. The training used no text, but the model that chose the images had learned from text.

**To remember.** If a task needs something that is rare in the collection, such as text or small animals, raise its share before you enlarge the network.

### Few images often, or many images once

A group with a fixed budget can show its network a small collection many times or a large one few times. One study compared this at equal numbers of steps (Koppula et al. 2022). A ViT-B/16 was trained with four self-supervised methods for 250,000 steps [Koppula et al. 2022, Table 1] on five collections, which reach from 118,000 images (COCO) to 1.6 billion (ALIGN). The encoder was then fine-tuned to segment scenes. With 4,096 images in each step, as all methods except DINO had, a run processes about a billion images. ImageNet-1K is then seen about 800 times, COCO almost 9,000 times, and ALIGN not even once completely.

> **Calculation.** How often a collection is seen: 250,000 steps × 4,096 images = 1.02 billion; ImageNet-1K, 1.28 million: 800 times; COCO, 118,000: 8,678 times; ALIGN, 1.6 billion: 0.64 times

| Method |                COCO, 118,000 images | ImageNet-1K, 1.3 million | ImageNet-21K with ImageNet-1K, 15 million | JFT, 302 million | ALIGN, 1.6 billion |
|:-------|------------------------------------:|-------------------------:|------------------------------------------:|-----------------:|-------------------:|
| MAE    | 41.0 [Koppula et al. 2022, Table 1] |                     42.3 |                                      40.5 |             40.6 |               42.3 |
| SimCLR | 38.9 [Koppula et al. 2022, Table 1] |                     44.0 |                                      42.9 |             42.9 |               43.3 |
| BYOL   | 37.1 [Koppula et al. 2022, Table 1] |                     41.7 |                                      42.4 |             40.3 |               35.1 |
| DINO   | 31.4 [Koppula et al. 2022, Table 1] |                     36.7 |                                      34.2 |   29.2, unstable |               32.2 |

The entries are mean overlaps in per cent (mIoU, higher is better). SimCLR and BYOL are two further methods that compare different views of an image. For three of the four methods ImageNet-1K was the best collection or level with the best, although it is a thousand times smaller than ALIGN. MAE reacted least to the choice. Even the 118,000 images of COCO cost it 1.3 points. On a second task, the detection of objects, the differences for MAE were similarly small [Koppula et al. 2022, Table 2], although there COCO has the advantage that the task uses the same collection.

Size was not without effect: apart from ImageNet-1K, SimCLR improved with larger collections [Koppula et al. 2022, Section 3.3 Dataset Choice and Curation]. The study does not isolate the cause. The collections differ in subject, selection, and labels as well as in size. The authors suspect that the human choice behind ImageNet helps, and also that the methods had been tuned on ImageNet [Koppula et al. 2022, Section 3.3 Dataset Choice and Curation]. The table shows one network size and about a billion images for each run. Larger networks and longer runs may need more different images.

What was not quite equal in this comparison

For MAE the share of hidden tokens was chosen for each collection [Koppula et al. 2022, A.5 Profiling of MAE], and only COCO departed from the usual three quarters, with 65% hidden, so that its run needed somewhat more work. DINO was trained with smaller batches, and its number of steps seems to differ between the collections, so its row is the least certain.

**To remember.** Equal steps are not always equal work. Look for settings that were chosen for each collection.

**For the group** this is encouraging. It does not have to collect more photographs to fill its week. 300 epochs on 5 million images are 1.5 billion images processed, somewhat more than in this study. Whether 5 million photographs from a limited number of places offer as much variety as 1.3 million of ImageNet is another matter, and only a test on its own task can tell.

**To remember.** A larger collection is not automatically a better one at a fixed budget. In one study at equal steps, judged by fine-tuning, MAE lost little even with a hundred thousand images. Spend the effort on the variety of the images and on their match with the task before you spend it on their number.

## 4. Selection during training

**In short.** Which images are useful changes while a network learns. The obvious rule, to train on those with the highest loss, can fail on noisy data, because a wrong label keeps the loss high for a long time. A better rule subtracts the loss of a second network that was trained beforehand, and keeps the images that are still hard for the learner and not for the second network. The rule saves many steps, and much less work, because every candidate has to be judged. It was tested with labels and with captions, and not for training on images alone.

The methods of §2 and §3 decide once. They cannot know that the network has understood the thousandth photograph of an empty clearing long before the last epoch. Selection during training uses the state of the network. At each step it draws more candidates than it needs, judges them, and trains on the best. As §1 showed, this judging is no longer negligible.

### Selection by the highest loss

The loss is the natural measure of what a network has not learned yet, so that several older methods train on the candidates with the highest loss. With clean labels this can work. Collections from the web contain images with wrong or ambiguous labels, and these stay hard, because nothing in the image supports the label. In an experiment in which 10% of the labels had been changed at random, the selection by high loss picked far more of the wrong ones than a random choice [Mindermann et al. 2022, Section 4.3 Properties of RHO-LOSS & Other Selection Functions, ‘Noisy points’]. On a real collection with many wrong labels, photographs of clothing from the web, selection by loss did not even reach the result of the random choice [Mindermann et al. 2022, Section 4.4 Speedup, ‘Speedup on large web-scraped data’]. Outliers cause the same difficulty: an unusual image is hard and teaches little about the others.

The rule does not fail everywhere. In the second study of this section, on web images with captions that had been filtered before, selection by high loss did help, but less than the better rule that follows, and it became worse sooner when more candidates were discarded [Evans et al. 2024, Section 4.2 Joint example selection accelerates multimodal learning]. With half of the candidates discarded, the gain was small [Evans et al. 2024, Figure 10].

### The difference of two losses

The remedy is a second opinion. A small network, called the *reference* here, is trained beforehand on separate images or on a small part of the data. For each candidate, two losses are then compared. If both networks find the image hard, it is probably mislabelled or unusual. It can also be too difficult for the small reference alone, and the rule then leaves out an image that the learner could have learned. If both find it easy, there is nothing left to learn. If only the learner finds it hard, it can still be learned. The score is

$$
\text{score} = L_{\text{learner}} - L_{\text{reference}},
$$

and the candidates with the highest score are trained on. The method is called RHO-LOSS, and later work calls the score *learnability*. Five constructed cases show how it differs from the two simple rules. Two of the five are chosen each time.

| Case                           | Loss of the learner | Loss of the reference | Difference | Chosen by high loss | Chosen by low loss of the reference | Chosen by the difference |
|:-------------------------------|--------------------:|----------------------:|-----------:|:-------------------:|:-----------------------------------:|:------------------------:|
| 1\. Already learned            |                0.05 |                  0.10 |      −0.05 |                     |                 yes                 |                          |
| 2\. Wrong label                |                 4.0 |                   3.9 |        0.1 |         yes         |                                     |                          |
| 3\. Learnable, not yet learned |                 2.0 |                   0.3 |        1.7 |                     |                                     |           yes            |
| 4\. Unusual image              |                 3.0 |                   2.5 |        0.5 |         yes         |                                     |                          |
| 5\. Partly learned             |                 0.8 |                   0.2 |        0.6 |                     |                 yes                 |           yes            |

High loss chooses the wrong label and the unusual image. A low loss of the reference avoids both, but it also chooses the image that the learner already knows, since it does not look at the learner at all [Evans et al. 2024, Section 3.1 Model-based batch-selection criteria]. Only the difference finds cases 3 and 5.

The three rules on 2,000 made-up points

Figure 4 applies the three rules to the made-up collection of §2, in which the 100 images of group E now carry wrong labels. The losses follow a course that we constructed: wrong labels stay hard, and rare groups are learned more slowly.

**Figure 4.** The difference of two losses avoids wrong labels, which a selection by loss prefers. Each point is an image at its loss under the reference (horizontal) and under the learner (vertical). Magenta: the 100 images with wrong labels. Ochre rings: the 200 images that the rule selects. At the start, selection by loss takes all 100 wrong labels, and the difference takes none. *Try:* change the rule and step through the epochs. *Simplified:* the course of the losses is constructed, so the figure shows how the rules act and is no evidence that they work.

**To remember.** Look at what a rule selects before you look at its accuracy. A few dozen selected images show at once whether it collects wrong labels.

### Steps saved and work saved

On the clothing photographs, a collection called Clothing-1M, the learner was a ResNet-50 and the reference a smaller ResNet-18, trained on a tenth of the data [Mindermann et al. 2022, Section 4.2 Cheap Irreducible Loss Models & Robustness, ‘Irreducible loss models without…]. This tenth was taken from the images of the learner [Mindermann et al. 2022, Section 4 Experiments, ‘Datasets’]. The learner did not start from nothing, but from weights trained on ImageNet [Mindermann et al. 2022, Section 4 Experiments, ‘Models and hyperparameters’], so the experiment is a fine-tuning and not a pretraining. In each step a tenth of the candidates was used. The learner needed 2 epochs for the best accuracy that a random choice reached within 50, and ended higher, at 72 instead of 70% [Mindermann et al. 2022, Section 4.4 Speedup, ‘Speedup on large web-scraped data’]. In steps this is up to 25 times less. Averaged over five networks, with 40 runs in all by our reading [Mindermann et al. 2022, Section 3 Reducible Holdout Loss Selection, ‘Deriving a tractable selection function’], the reduction was 18 times [Mindermann et al. 2022, Section 4.4 Speedup, ‘Speedup on large web-scraped data’].

Now the work. The authors charge a third of a training step for each candidate that is judged [Mindermann et al. 2022, Section 3 Reducible Holdout Loss Selection, ‘Simple parallelized selection’], counted for each image that is trained on. With ten candidates, a step costs 1 + 10/3 = 4.33 ordinary steps, which leaves at most 5.8 of the 25 times. The authors’ own count, which includes the training of the reference, is 2.7 times less work [Mindermann et al. 2022, Section 4.4 Speedup, ‘Speedup on large web-scraped data’]. They note that their program was built to save time and not work [Mindermann et al. 2022, Section 4.4 Speedup, ‘Speedup on large web-scraped data’]: the judging can run on additional GPUs beside the training. A group whose limit is the number of GPU-hours gains nothing from that.

> **Calculation.** RHO-LOSS, work for each step: 1 + 10 ÷ 3 = 4.33 ordinary steps; At most 50 ÷ 2 = 25 times fewer steps: 25 ÷ 4.33 = 5.8

A second study carried the idea to training with images and captions, where the network learns which caption belongs to which image (Evans et al. 2024). The method is called JEST. Its strongest version, JEST++, trained a ViT-B/16 on 4 billion examples of the web collection WebLI and was compared with a network trained by the usual method on 40 billion. It used a tenth of the examples and 23% of the work [Evans et al. 2024, Table 1] and was equal or better on the four measures. The calculation of §1 explains the difference between the two numbers: 2.33 times the cost for each example, times a tenth. The training of the reference on 5 billion examples [Evans et al. 2024, Table 5] is not in the 23%, and neither are its passes over the candidates. If one of its examples costs as much as an ordinary one of the learner, the saving falls from 4.3 to 1.9 times when both are counted. A reference that serves several runs is trained only once.

> **Calculation.** JEST++ with the training of its second network: In billions of forward passes: ordinary training 40 × 3 = 120; JEST++: 4 × 7 = 28, so 120 ÷ 28 = 4.3; Second network: 5 × 3 = 15, so 120 ÷ (28 + 15) = 2.8; With its passes over five candidates for each image: 4 × 12 = 48, so 120 ÷ (48 + 15) = 1.9

On LAION-2B, a public collection, and with a ViT-B/32, the study also set JEST++ beside an ordinary training on the same number of examples, 1.3 billion for both. The zero-shot accuracy on ImageNet was 66.8% with the selection and 57.2% without [Evans et al. 2024, Section 4.5 Comparison to prior art]. This corresponds to the first comparison of §1, the same number of examples without a selection. The work was not equal: if a step again costs 2.33 ordinary ones, the selection used more than twice the work, and its reference is not counted. What an ordinary training would reach with that work is not reported. The selection also had an aid that the ordinary training lacked. The reference of JEST++ learned from about 700 million pairs that had been strictly filtered [Evans et al. 2024, Section 3.3 Efficient scoring and multi-resolution training]. The paper describes this reference in general and does not repeat it for LAION.

Judging whole batches, and judging at low resolution

With captions, the loss of a pair depends on the other pairs in the batch, since the network has to tell them apart. The best batch is therefore not the collection of the best single pairs, and JEST scores whole batches. It assembles a batch of 32,768 pairs from a larger one in 16 parts, each chosen to suit those already there [Evans et al. 2024, Section 4.1 Joint example selection yields learnable batches].

Judging becomes cheaper at low resolution. Flexi-JEST divides the candidates into patches of 32 × 32 instead of 16 × 16 pixels, which needs 72% less work for the judging [Evans et al. 2024, Section 3.3 Efficient scoring and multi-resolution training]. Half of the training also uses the large patches, so that the network can handle them. A step then costs 1.10 ordinary steps [Evans et al. 2024, A.4 FLOP calculations for JEST / Flexi-JEST] instead of 2.33. Figure 5 compares the variants.

**Figure 5.** The cost of a step rises steeply when more candidates are discarded. Horizontal: share of the candidates that is not trained on. Vertical: cost of one step in ordinary steps, from the cost model of Evans et al. 2024. At a share of 0.8, which means five candidates for each trained image, a step costs 4.0 if the reference is computed as well, 2.33 if its results are stored, and 1.11 if the candidates are judged at low resolution, for which the paper writes 1.10. Dots mark the values that the paper gives. *Try:* move the share towards 0.9. *Simplified:* work only, with a reference as large as the learner.

The often quoted result, the same average performance with 9.9 times less work [Evans et al. 2024, Section 4.3 Synergies between multi-resolution training and online batch selection], is an average of losses and gains. The single measures are given for Flexi-JEST++, the cheap version with the reference of JEST++. It needed 11% of the work and was 0.9 points better on average [Evans et al. 2024, Table 1]. On ImageNet it is worse than the network trained on 40 billion examples, in the zero-shot test 75.8 against [Evans et al. 2024, Table 1] 76.7% [Evans et al. 2024, Table 1] and with ten labelled examples for each class 68.2 against 70.3%. In matching images and captions it is better, 51.2 against 47.4% for finding the image to a caption and 68.0 against 65.2% for finding the caption to an image. JEST++ loses nothing on ImageNet with this network, a ViT-B. With the larger ViT-L it falls behind with ten labelled examples, 75.5 against [Evans et al. 2024, Table 1] 77.1% [Evans et al. 2024, Table 1].

**To remember.** “Same average performance” can hide a loss on the task that you need. Read the single measures.

Why 25 times fewer epochs became 2.7 times less work

Two parts of the difference are known. Judging ten candidates makes each step 4.33 times as expensive. The training of the reference and one pass of it over all images add about 0.8 epochs of the large network by our estimate. It takes 50 epochs for a full run, 37 times fewer steps for the reference [Mindermann et al. 2022, Section 3 Reducible Holdout Loss Selection, ‘Deriving a tractable selection function’], and 0.45 for the ratio of the costs of the two networks. Together they would leave 5.3 times and not 2.7.

> **Calculation.** RHO-LOSS with its second network, in epochs of the large network: Training of the second network: 50 ÷ 37 × 0.45 = 0.61; One pass of it over all images: 0.45 ÷ 3 = 0.15; Learner: 2 × 4.33 = 8.67; 50 ÷ (8.67 + 0.61 + 0.15) = 5.3

A possible explanation for the rest lies in the 50 epochs. The study compares with the best accuracy *during* 50 epochs, and the random choice may have reached it earlier. If it did so at about epoch 25, the two numbers agree. The study’s text does not say when it was reached, so this remains our inference. It would mean that the steps fell by about 13 times and not by 25. Another way of counting the work, or a rounded number of epochs, could explain the difference as well.

> **Calculation.** Epoch at which the numbers agree: 2.7 × 9.42 = 25 epochs; Ratio of the steps: 25 ÷ 2 = 13

**To remember.** “In 2 epochs what the other needs 50 for” often compares with a maximum over the whole curve. Ask at which epoch the comparison run reached its best value.

### The second network as the new difficulty

Both methods move the choice of images into the reference. RHO-LOSS trains it on a random part of the same data. JEST trains it on a collection that was filtered strictly, and the learner is steered towards that collection [Evans et al. 2024, Abstract]. In its tests, a strictly filtered reference helped by 2.7%, a weakly filtered one by 0.3% [Evans et al. 2024, Section 4.4 Joint examples selection enables strong data-quality bootstrapping]. The large gain of JEST therefore presupposes a trusted collection. A random part of one’s own data is enough for the simpler purpose of avoiding wrong labels, as RHO-LOSS shows.

Selection as a way to learn from a teacher: SigLIP 2 and ACID

The reference need not be small. SigLIP 2, a family of encoders for images and captions, trained its two smallest networks at the end for a further 4 billion examples with only the loss that compares images and captions [Tschannen et al. 2025, Section 2.5 Distillation via active data curation]. A larger, stronger model of the same family helped to choose the batches: half of the candidates were kept, by the difference of the two losses [Tschannen et al. 2025, Section 2.5 Distillation via active data curation]. For the smaller of the two networks, a quarter was kept [Tschannen et al. 2025, Section 2.5 Distillation via active data curation]. The knowledge of the teacher reaches the student only through the images and captions that it selects.

The paper that proposed this, ACID, argues that such a selection is a form of distillation, the training of a student with the outputs of a teacher (Udandarao et al. 2024). Its argument is exact for one simpler rule, selection by a low loss of the reference together with a softmax loss [Udandarao et al. 2024, Section 3.2 ACID : A ctive C uration as I mplicit D istillation]. For the loss of SigLIP 2, the appendix offers a bound. By our reading its inequality points the other way, because the exponential of a mean is at most the mean of the exponentials. The training then lowers a lower bound of the distillation loss and not an upper one, so that this case is not established. In its experiments the best reference was larger than the student [Udandarao et al. 2024, Section 4.2 ACID is an effective distillation method, ‘4.2.1 Scaling behaviour’], the opposite of the small reference of RHO-LOSS, and the method helped the smallest students most [Udandarao et al. 2024, Section 4.2 ACID is an effective distillation method, ‘4.2.2 ACID outperforms standard di…]. It also did better than the usual forms of distillation [Udandarao et al. 2024, Section 4.2 ACID is an effective distillation method, ‘4.2.2 ACID outperforms standard di…] in these tests, which compare numbers of examples. The authors restrict their results to training with images and captions [Udandarao et al. 2024, K.1 Limitations].

The cost follows from §1. With two candidates for each trained example, a step costs (3 + 2 − 1) ÷ 3 = 1.33 ordinary steps if the results of the teacher are stored. If they are not, two passes of the larger teacher are added, and SigLIP 2 does not say which it was. The teacher, which had already learned from the general data, had also been trained further on 1 billion filtered examples for this purpose [Tschannen et al. 2025, Section 2.5 Distillation via active data curation]. The paper credits this stage with particularly large gains of the small networks [Tschannen et al. 2025, Section 3.1 Zero-shot classification and retrieval] and shows no run without it. Lecture 2 §3 treats the other forms of distillation and asks when a teacher pays.

> **Calculation.** A step in the last stage of SigLIP 2, teacher stored: (3 + 2 − 1) ÷ 3 = 1.33; Four candidates, for the smaller network: (3 + 4 − 1) ÷ 3 = 2

**To remember.** A selection by a strong teacher is a form of distillation and not a cheap filter. Count the teacher, and ask for the same student trained without the selection.

### Images without labels

For a network that learns from images alone, the loss would be the error of the reconstruction (MAE) or the disagreement with the moving teacher (DINO type). A photograph has no wrong label, but it can be impossible to reconstruct, for example because leaves in the wind have no predictable pattern. A selection by high loss would then collect leaves. The difference to a reference could help in the same way as above. We found no study that tests this. There is also an obstacle: MAE hides other patches in each epoch, and the two losses are comparable only if both networks see the same patches.

**To remember.** Do not select by high loss alone unless you have checked that high loss means “not yet learned” in your data. For training on images alone, selection with a reference is an open experiment. It should not be the first plan of a group with one week.

#### The reducible holdout loss (research level)

The score can be derived from the aim of the training. Let $\mathcal{D}_t$ be the data on which the learner has been trained so far, and let $\mathcal{D}_{\text{ho}}$ be separate data from the same source, with inputs $\mathbf{x}^{\text{ho}}$ and labels $\mathbf{y}^{\text{ho}}$. The best candidate is the one that would reduce the loss on the separate data most [Mindermann et al. 2022, Section 3 Reducible Holdout Loss Selection]. Write $L[y \mid x; \mathcal{D}] = -\log p(y \mid x; \mathcal{D})$ for the loss of label $y$ under a model trained on $\mathcal{D}$. Bayes’ rule and the independence of a label from the other inputs [Mindermann et al. 2022, Section 3 Reducible Holdout Loss Selection, ‘Deriving a tractable selection function’] give

$$
\begin{aligned}
-\log p\big(\mathbf{y}^{\text{ho}} \mid \mathbf{x}^{\text{ho}}; \mathcal{D}_t \cup (x,y)\big) ={}& L[y \mid x; \mathcal{D}_{\text{ho}}, \mathcal{D}_t] - L[y \mid x; \mathcal{D}_t] \\
&- \log p(\mathbf{y}^{\text{ho}} \mid \mathbf{x}^{\text{ho}}; \mathcal{D}_t).
\end{aligned}
$$

The last term is the same for all candidates. The loss on the separate data therefore becomes smallest for the candidate with the largest difference $L[y \mid x; \mathcal{D}_t] - L[y \mid x; \mathcal{D}_{\text{ho}}, \mathcal{D}_t]$. The first part is the present loss of the learner. The second is the loss that remains although the separate data are known as well, and which training on such data cannot remove.

Three approximations make the score usable. The models are trained with gradient descent instead of exact inference [Mindermann et al. 2022, Section 3 Reducible Holdout Loss Selection, ‘Deriving a tractable selection function’]. The second loss is taken from a model trained on the separate data alone, so that it has to be computed only once, before the training [Mindermann et al. 2022, Section 3 Reducible Holdout Loss Selection, ‘Deriving a tractable selection function’]. And this model is small. In a test on simple images, the order of the candidates under all three approximations still correlated with that of the best affordable calculation, with a rank correlation of 0.51 [Mindermann et al. 2022, Section 4.1 Impact of Approximations]. This is a moderate agreement. The derivation needs a fixed label for each input, which masked reconstruction and a moving teacher do not offer.

**To remember.** The derivation justifies the difference of the losses only for data from the same source as the later use. If the separate data have wrong labels or another mixture, the score optimises for them.

#### Easy or hard examples (research level)

Before a network with labels is trained, should one keep the easy or the hard examples? A theory exists for the simplest learner, a perceptron that learns the labels of another perceptron (Sorscher et al. 2022). An example is easy if it lies far from the border between the two classes. The answer depends on the amount of data: with few data the easy examples should stay, with many the hard ones [Sorscher et al. 2022, Section 1 Introduction]. With few data the learner does not yet know the rough direction of the border, and typical examples show it. With many data the direction is known, and only examples near the border carry news. Figure 6 repeats this in a small simulation.

**Figure 6.** Which examples to keep depends on how many there are. Error of a perceptron on new data against the share of its training data that was kept: the easiest, the hardest, or a random part. Left: few data, 50 examples in 25 dimensions. Right: many data, 400 examples. With 20% kept, the easy examples are best on the left (error 0.278, random 0.344, hard 0.467) and the hard ones on the right (0.036, random 0.128, easy 0.175). With only 10% kept, the hard examples are worst on the right as well, because too few remain. *Try:* move the number of examples and watch the curves cross. *Simplified:* clean labels, six random starts, and a training that stops after 200 epochs.

On ImageNet, with labels and scores that need an expensive training of their own, 80% of the images gave about the result of all [Sorscher et al. 2022, Figure 5], for a ResNet-50 and by whether the right class was among the first five answers. A random choice of 80% lost about one point there, 89.9 against 90.8% [Sorscher et al. 2022, Table 1], and the best scores lost 0.2. One widely used score, called EL2N, is the distance between the predicted probabilities and the label, taken a few epochs into the training [Paul et al. 2021, Section 1.1 Contributions]. On two small collections, CIFAR-10 and CIFAR-100, it allowed half and a quarter of the images to be removed without a loss [Paul et al. 2021, Section 1.1 Contributions]. A score without labels, the distance of an embedding to the nearest group centre, kept up with the best of them until 70 to 80% of ImageNet were left [Sorscher et al. 2022, Section 6 Self-supervised data pruning through a prototypicality metric].

**To remember.** “Keep the hard examples” is advice for clean labels and for data that are still plentiful after the removal. With little data the same theory advises the opposite.

## 5. Random skipping with a weight

**In short.** InfoBatch looks at the loss that each image had when it was last used. Images below the average loss are skipped in the next epoch with a probability of one half, and those that remain count twice. On average the balance between easy and hard images stays the same, and no second network is needed. For MAE with a ViT-B, a quarter of the training passes was saved in one experiment. In a test on small labelled images, in which a third of the passes was skipped, skipping at random was as good within the spread of the runs, so no advantage of the rule could be seen there.

Selection with a reference pays for each candidate that it judges. InfoBatch (Qin et al. 2023) avoids this payment. Every training pass computes the loss of its image in any case, and the method only writes this number down [Qin et al. 2023, Section 2.3 Unbiased Prune and Rescale]. Before the next epoch, the noted losses decide which images are skipped.

### The rule

1.  **Compare with the average.** Images whose noted loss is below the mean of all losses are candidates for skipping. The others are always used.
2.  **Skip at random.** Each candidate is skipped with the probability $r$, usually one half. A skipped image keeps its old loss and can return in the next epoch.
3.  **Weigh the rest.** Each candidate that is used counts $1/(1-r)$ times [Qin et al. 2023, Section 2.3 Unbiased Prune and Rescale], so twice for $r = 1/2$.
4.  **Use all images at the end.** During the last eighth of the epochs nothing is skipped [Qin et al. 2023, Section 2.4 Annealing], because an image skipped then would have little chance to return.

The weight is the central idea. If easy images were simply skipped, the training would tilt towards the hard ones, with the faults described in §4. If half of the easy images stand for all of them and count twice, their share of the update is the same on average.

### One epoch by hand

Take ten images with the losses 0.1, 0.2, 0.2, 0.3, 0.4, 0.6, 0.9, 1.5, 2.2, and 3.6. The mean is 1.0. Seven images lie below it. Each is skipped with probability one half, so that 3.5 of the ten training passes are saved on average, or 35%.

> **Calculation.** Passes saved in one epoch: Mean: 10 ÷ 10 = 1.0; 7 images below it × 0.5 = 3.5; 3.5 ÷ 10 = 35%

Now the weight. For this calculation, let the loss of an image stand for the size of its contribution to the update. The seven easy images contribute 2.7 of a total of 10, which is 27%. Skipping half of them without a weight reduces their contribution to 1.35 and their share to 15.6%. With the weight 2 it is 2.7 again, and the share is 27%. A whole run saves a little less than one epoch, because nothing is skipped at the end: 35% × 7/8 = 30.6%, if the losses were distributed in this way in every epoch.

> **Calculation.** Share of the easy images: All images: 2.7 ÷ 10.0 = 27%; Half skipped, no weight: 1.35 ÷ (1.35 + 7.3) = 15.6%; Weight 2: 2 × 1.35 = 2.7, so 27% again

> **Calculation.** Passes saved in a run: 35% × 0.875 = 30.6%

**Figure 7.** The weight restores the share of the images that are skipped. Top: the ten losses of the example, with the mean as a dashed line. Teal bars are the images below the mean, and an ochre frame marks the weight. Bottom: the contributions of easy (teal) and other images (grey) to one epoch, on average. Skipping alone reduces the share of the easy images from 27.0 to 15.6%, and the weight brings it back. *Try:* go back through the stages, or raise the probability of skipping to 0.75, which saves 52.5% and needs the weight 4. *Simplified:* the loss stands for the size of the contribution. Real contributions also have a direction.

The average is kept, not each single epoch. Of the seven images, by chance five may be used in one epoch and two in the next. This spread grows with the probability of skipping, which limits the method: in a test of the study on CIFAR-100, with ResNet-18 and ResNet-50, values up to one half lost no accuracy, and from 0.6 it became worse [Qin et al. 2023, Section 3.4 Ablation Experiments].

### What was saved

The study reports the share of skipped passes at nearly equal accuracy, for training on ImageNet-1K:

| Network and training                    |                                                     Passes skipped | Accuracy, all images | Accuracy, with skipping |
|:----------------------------------------|-------------------------------------------------------------------:|---------------------:|------------------------:|
| ViT-B, MAE without labels               | 24.8% [Qin et al. 2023, Section 3.2 Comparisons with SOTA methods] |                 82.8 |                    82.9 |
| ResNet-50, with labels, simple recipe   | 40.5% [Qin et al. 2023, Section 3.2 Comparisons with SOTA methods] |                 76.4 |                    76.5 |
| ResNet-50, with labels, stronger recipe | 20.3% [Qin et al. 2023, Section 3.2 Comparisons with SOTA methods] |                 78.4 |                    78.3 |
| Swin-T, with labels                     | 19.0% [Qin et al. 2023, Section 3.2 Comparisons with SOTA methods] |                 81.5 |                    81.4 |

The first row is the only one for training without labels. It is a training of 300 epochs [Qin et al. 2023, A.4 ViT-Base(MAE) Experiment Detail], and the paper gives neither a spread nor a number of runs. The table does not name the test. The values fit only to fine-tuning, since a linear classifier on the larger ViT-L reached 73.5% [He et al. 2021, Table in Section 4 ImageNet Experiments, ‘Baseline: ViT-Large’] in the study that introduced MAE. The same network saved twice as much with the simple recipe as with the stronger one, so a saving measured in one recipe cannot be carried over to another.

For ResNet-50 the time was measured as well. On eight A100 the training took 10.5 hours with InfoBatch and 17.5 with all images, and the noting and skipping took ten seconds [Qin et al. 2023, Section 3.2 Comparisons with SOTA methods]. This is 1.67 times less time, as much as 40% fewer passes let one expect. It is the only saving in this lecture that was measured in hours of a whole training, and it belongs to a training with labels. For MAE no hours are given.

> **Calculation.** Time of ResNet-50 on ImageNet-1K: 17.5 ÷ 10.5 = 1.67; 40% fewer passes: 1 ÷ 0.6 = 1.67

**The group** would save about 109 of its 438 GPU-hours if the 24.8% held for its photographs. We know of no test of it. An empty clearing that hardly changes is probably easy to reconstruct and would often be skipped, which saves passes. A small animal in front of the clearing changes the loss of the whole image little, so a photograph with an animal may be skipped as well. The weight limits this damage, since such images are used half of the time and count twice. For the same reason the empty clearings keep their influence on the network, unlike after a removal of near-copies.

> **Calculation.** The group with random skipping: 24.8% × 438 = 109 GPU-hours

### Is it the choice or the skipping?

§1 asks for the comparison with chance, and the study contains it, for the small labelled images of CIFAR-100. The network is not named and is probably a ResNet-50, by its accuracy with all images. All images gave 80.6% accuracy. When a third of the passes was skipped, the rule reached 80.6% and skipping at random 80.5%, each with a spread of 0.2 [Qin et al. 2023, Section 3.3 ImageNet-1K Results]. The two cannot be told apart. Both reach the accuracy of all images, so the test cannot show which rule would be better if more were skipped, and it says nothing about MAE. The authors prefer the rule all the same [Qin et al. 2023, Section 3.4 Ablation Experiments].

What made a difference was the weight together with the final epochs on all images. In a second table, skipping at random, without these two, gave 79.7%, and skipping by the rule 79.9%. With both additions the rule reached 80.6% [Qin et al. 2023, Section 3.3 ImageNet-1K Results]. By our reading, the comparison in the first table used the weight and the final epochs for both, but the paper does not say so.

This has a simple interpretation. If a third of all images is skipped at random and the rest counts 1.5 times, the run is a shorter run with a larger step size. The success of the method in this test may therefore show mainly that the original run was longer than necessary, or its step size too small. Before a group installs InfoBatch, it should try a quarter fewer epochs with a somewhat larger step size.

**To remember.** Skipping with a weight costs almost nothing and needs no second network, so it is the easiest selection to try. Compare it with a run that has the same number of fewer passes and an adjusted step size. If both are equal, take the shorter run.

#### The expected update (research level)

For one image the argument is a single line. An easy image is used with probability $1-r$ and then counts $1/(1-r)$. Its expected contribution is $(1-r)\cdot\frac{1}{1-r}\,\nabla_\theta \mathcal{L}(z,\theta) = \nabla_\theta \mathcal{L}(z,\theta)$, as if it had never been skipped. This holds for a fixed network. During an epoch the network changes with every step, and the statement becomes an approximation.

The study writes the same for each step. Let $\mathcal{P}_e(z)$ be the probability that image $z$ is skipped in epoch $e$, and $c_e$ the average share of images that are used. With the weights, the average loss in a step is the original one times a constant [Qin et al. 2023, Section 2.3 Unbiased Prune and Rescale], $1/c_e$. In the example $c_e = 0.65$, so that each step pushes 1.54 times as strongly, and there are 0.65 times as many steps. The two factors cancel only if the update is proportional to the gradient, as in plain gradient descent, where the constant acts like a larger step size [Qin et al. 2023, B.4 Rescaling Limit]. MAE is trained with AdamW [He et al. 2021, Table 8], which divides the gradient by its recent size and thereby removes most of a constant factor (our remark). For such an optimiser the argument protects the balance between easy and hard images and not the length of the path. The study found no loss with four optimisers, AdamW among them [Qin et al. 2023, Section 3.5 Generalization Evaluation], on the small labelled images of CIFAR-10.

> **Calculation.** Strength of a step in the example: Share of images used: 1 − 0.35 = 0.65; 1 ÷ 0.65 = 1.54

The authors name further limits. A single epoch can still be biased [Qin et al. 2023, B.2 Further Discussion On Annealing], and the larger effective step is dangerous if the step size is already close to the largest stable one [Qin et al. 2023, B.4 Rescaling Limit]. For ImageNet they also used a sharper setting: the images with the smallest losses, a fifth, were skipped with probability 0.75 [Qin et al. 2023, Section 3.1 Datasets and Implementation Details]. The 24.8% of the MAE run is thus plausible but cannot be derived. It would follow if 47 to 57% of the images lay below the mean, depending on whether the sharper setting was used.

> **Calculation.** Share of images below the mean that would give 24.8%: Saving in an epoch with skipping: 24.8% ÷ 0.875 = 28.3%; Only r = 0.5: 28.3% ÷ 0.5 = 57%; With r = 0.75 for a fifth of all images: (28.3% − 0.25 × 20%) ÷ 0.5 = 47%

**Figure 8.** The average contribution is kept, and single epochs vary. Total contribution of the seven easy images of the example in 1,000 simulated epochs, with the weight. The mean is 2.63 and the value with all images 2.70. The standard deviation is 1.20, or 1.23 by the exact formula. *Try:* raise the probability of skipping. The mean stays, and the spread grows. *Simplified:* the losses do not change between epochs, and images are skipped independently.

The variance of the total is $\sum_i \mathcal{H}(z_i)^2\, r/(1-r)$, summed over the easy images with their losses $\mathcal{H}(z_i)$. It grows without limit as $r$ approaches 1. In a collection of a million images the relative spread of a whole epoch is tiny, and what matters is the spread within one batch.

**To remember.** A weight that corrects the average does not correct the spread, and an adaptive optimiser removes a part of the correction. Judge the method by the final accuracy and not by the derivation.

## 6. Distilled and artificial images

**In short.** Three proposals go further than selection and replace the photographs. A few images are computed so that they stand for a whole collection, images are drawn from formulas, or a generator produces them from text. The first owes its published accuracy mainly to labels from a teacher and not to the images. Drawings from formulas are a good starting point for fine-tuning with labels. Generated images give strong features, although a model that had learned from chosen photographs was better on ImageNet. The cost of the teacher or generator is not counted in any of these results.

So far, every image of the smaller collection was also in the larger one. If near-copies teach nothing new, one can ask for more: a small set of artificial images that contains what the network needs, or artificial images in any number that nobody has to collect. The claims for such images are striking, and they need the same questions as before. What did they cost, and what would the same number of real images have achieved?

### A few images for a whole collection

*Dataset distillation* computes a small set of images, typically 10 to 100 for each class, on which a new network is to learn almost as well as on the whole collection. For ImageNet, a classifier is first trained on all photographs. The artificial images are then changed step by step until this classifier recognises them and its internal averages match those of real images. The best-known method of this kind, SRe2L, reported 60.8% accuracy on ImageNet-1K with 50 images for each class [Yin et al. 2023, Section 1 Introduction], for a ResNet-101 as the student [Yin et al. 2023, Section 3.3 Relabeling Analysis].

The way in which the student learns from these images decides how to read the number. In ordinary training, each image has one label, the name of its class. In the published recipe, the trained classifier acts as a frozen teacher (see Lecture 1 §1). It looks at every view of every image, a random part cut anew in each epoch, and gives the student its complete list of class probabilities [Dey et al. 2026, Section 1 Introduction], called soft labels. This is distillation of the teacher, and the images are only the occasion for it.

One study separated the two effects (Dey et al. 2026). It trained the same small network, a ResNet-18, on different sets of 50 images for each class, once with ordinary labels and once with the teacher’s labels for each view:

| 50 images for each class, ImageNet-1K                                        |                 Ordinary labels | Teacher’s labels for each view |
|:-----------------------------------------------------------------------------|--------------------------------:|-------------------------------:|
| Distilled images (SRe2L)                                                     |  9.8 [Dey et al. 2026, Table 1] |                           52.6 |
| Photographs chosen at random                                                 | 28.5 [Dey et al. 2026, Table 1] |                           58.1 |
| Patches of real photographs, stitched together (RDED)                        | 38.5 [Dey et al. 2026, Table 1] |                           54.4 |
| Photographs chosen by a score of difficulty (EL2N), best range of difficulty | 38.1 [Dey et al. 2026, Table 1] |                           59.2 |
| All photographs, same number of training passes                              | 62.5 [Dey et al. 2026, Table 1] |                           62.5 |

Two rows need a note. The best range of difficulty was searched for, which takes several complete trainings [Dey et al. 2026, Section 5 Proposed Method] that the table does not count. For all photographs, the study prints the same value under every kind of label [Dey et al. 2026, Table 1] and does not say with which labels it was obtained.

With ordinary labels, photographs chosen at random are 2.9 times as accurate as the distilled images. With the teacher’s labels, all sets lie within ten points of the training on all photographs, and the random ones are again ahead of the distilled ones. Only with 10 images for each class were the distilled ones slightly ahead, with 30.9 against 28.8% [Dey et al. 2026, Table 1]. With such labels, the accuracy says more about the teacher than about the images. An earlier study had come to the same conclusion [Qin et al. 2024, Abstract]. Of five methods for large collections, only the stitched real patches were reliably better than chance with ordinary labels [Dey et al. 2026, Abstract]. Figure 9 shows all three numbers of images.

> **Calculation.** Random photographs and distilled images, ordinary labels: 28.52 ÷ 9.79 = 2.9

**Figure 9.** With a teacher’s labels for each view, the small sets come closer together, and the choice of the images matters much less. Accuracy of a ResNet-18 on ImageNet-1K after training on 10, 50, or 100 images for each class (IPC), with three kinds of label. The dashed line is the training on all photographs with the same number of passes. At 50 images the four sets lie 28.7 points apart with ordinary labels, 21.1 with one fixed list of probabilities for each image, and 6.6 with a new one for each view. The last panel compares the storage of the images and of the teacher’s labels at 200 images for each class. Values from Dey et al. 2026, Table 1, and Xiao and He 2024. *Simplified:* one network and one collection.

The labels are not small either. For 200 images in each class, the images take 3.0 GB and the stored labels 113 GB [Xiao and He 2024 (LPLD), E.2 Image and Label Storage], 38 times as much.

> **Calculation.** Labels and images: 113.33 ÷ 2.98 = 38

For self-supervised pretraining there is no class and no classifier. We found no study that distils a collection for a training without labels. What can be carried over is the test: replace the clever set by random photographs and leave everything else as it is.

Smaller stores of labels, better subsets, and further methods

**Smaller stores.** Several methods reduce the 113 GB. LPLD makes the images of one class more different from each other and then discards labels at random (Xiao and He 2024 (LPLD)). It stays above the original method with 30 times less storage [Xiao and He 2024 (LPLD), Section 4.2 Primary Result]. HALD uses ordinary labels in the middle of the training and the teacher’s labels before and after. With 50 images for each class it reaches 42.7% with 285 MB, a hundredth of the store [Cui et al. 2026 (HALD), Hard Labels In! Rethinking the Role of Hard Labels]. DDOQ computes its images with the help of a generator, and its authors state the limit of all such methods clearly: with a teacher of 69.8% accuracy, 69.8% is the most that can be expected [Tan and Slade 2026 (DDOQ), Algorithm 1: Dataset Distillation by Optimal Quantization (DDOQ)]. A method for segmentation trains a generator with reinforcement learning to produce the distilled scenes [Wang et al. 2026, Abstract].

Two more recent papers treat the choice of patches in the foreground (Li et al. 2026) and a corrected evaluation (RECTIFIED DECOUPLED DATASET DISTILLATION: A CLOSER LOOK FOR). They are only named here.

**Better subsets with ordinary labels.** The study of Dey et al. also asks which real images suit a small budget. Easy images are better for few training passes, hard ones for many [Dey et al. 2026, Section 5 Proposed Method], which resembles the theory at the end of §4. Its method first estimates the difficulty of each image with the budget of the later training and then stitches patches of suitable images. At 10, 50, and 100 images for each class it reached 15.3, 41.7, and 46.3% [Dey et al. 2026, Table 3], against 14.3, 38.5, and 44.4% for RDED [Dey et al. 2026, Table 1]. At 100 images, choosing whole photographs by difficulty was still better, with 47.8% [Dey et al. 2026, Table 3].

**The use.** One of these papers names the search for network architectures [Xiao and He 2024 (LPLD), Section 2 RelatedWorks] as the actual use of distilled sets, where many small networks are compared with each other.

**To remember.** A result with a teacher’s labels depends on the accuracy of the teacher, which a student on a few images can hardly be expected to exceed. Look for the teacher before you compare the images.

### Images from formulas

A drawing program can produce images without a camera, a caption, or a question of privacy. The parameters of the formula define a class: all images from slightly changed parameters belong together. A network is trained to recognise these classes, which is training with labels that nobody had to write.

The best-known drawings are fractals. A ViT-B was trained on 21,000 such classes with 1,000 images each [Kataoka et al. 2022, V-D Comparisons of SL, SSL, and FDSL] and then fine-tuned on ImageNet-1K. It reached 82.7%, against 81.8% after a training on the 14 million labelled photographs of ImageNet-21K [Kataoka et al. 2022, I Introduction] and 79.8% without any pretraining [Kataoka et al. 2022, Table in V-D Comparisons of SL, SSL, and FDSL]. This is remarkable for images that show nothing. The networks were trained once each [Kataoka et al. 2022, V-D Comparisons of SL, SSL, and FDSL]. The result has two further limits. It was obtained with fine-tuning, in which the whole network continues to learn from 1.3 million labelled photographs. And in a related study that tested the fixed features, the drawings did less well than the photographs with MAE [Yamada et al. 2024, Section 5 Discussion and Conclusion]. For the group, which has few labels and wants usable features, this is the wrong strength.

How a formula makes a class, larger networks, and later collections

A fractal class is a small set of maps that shrink, turn, and shift the plane. The image is drawn point by point: choose one of the maps at random, apply it to the last point, and draw the result [Kataoka et al. 2022, III-B Formula-driven supervised learning, ‘III-B 2 Extended FractalDB (ExFractalDB)’]. Figure 10 does this.

**Figure 10.** A formula defines a class. One class consists of three maps of the plane. The three panels are images of this class, each drawn with slightly changed maps and 15,000 points. *Try:* choose another class, and new maps give another shape without anyone writing a label. *Simplified:* our own drawing program in the manner of the published one, with our choice of the changes.

**Higher resolution.** With fine-tuning at 384 × 384 pixels the fractals gave 83.8% [Kataoka et al. 2022, Table in V-D Comparisons of SL, SSL, and FDSL], ImageNet-21K 83.0% [Kataoka et al. 2022, Table in V-D Comparisons of SL, SSL, and FDSL], and JFT-300M, a private collection of 300 million photographs, 84.1% [Kataoka et al. 2022, Table in V-D Comparisons of SL, SSL, and FDSL]. The last value was taken from an older paper and does not belong to the same recipe. The fractals are 14 times fewer images than JFT.

> **Calculation.** Number of images: 300 million ÷ 21 million = 14

**A larger network did not profit.** A ViT-L reached 80.4% [Kataoka et al. 2022, Table in V-D Comparisons of SL, SSL, and FDSL], less than the ViT-B. The authors suspect settings that were not adapted to its size [Kataoka et al. 2022, V-D Comparisons of SL, SSL, and FDSL].

**Other drawings.** VisualAtom adds waves to ellipses [Takashima et al. 2023, Section 1 Introduction] and reached 83.7% at the higher resolution [Takashima et al. 2023, Abstract]. FSVGP trains on fractal images and matching clouds of points in space. For finding objects on COCO, a ViT-B reached with it an average precision of 47.9 [Yamada et al. 2024, Table 5], against 45.5 without pretraining [Yamada et al. 2024, Table 5] and 50.5 with MAE on ImageNet-1K [Yamada et al. 2024, Table 5]. Its authors conclude from a further test that the network learns something useful, especially in its early layers [Yamada et al. 2024, Appendix C Additional experiments, ‘C.3 Evaluation of the performance of pre-training mod…]. FDSML compares images by the distance of their parameters instead of sorting them into classes. On a small ImageNet with 100 classes this raised a ViT-Tiny from 84.4 to 88.9% [Otake et al. 2026, Section 5.2 Downstream Classification], partly because of improved images.

**To remember.** Good accuracy after fine-tuning shows a good starting point. It does not show that the features are good without further training. If you want to use the features without further training, look for a test with a fixed network.

### Images from a generator

A generator that turns text into images can produce photographs that never existed. SynCLR uses no real image directly (Tian et al. 2023a). A language model writes 150 million captions, a generator draws four images for each, and the network learns to recognise which images come from the same caption. After training on the 600 million images, a ViT-B reached 80.7% on ImageNet in the linear test [Tian et al. 2023a, Table 6].

The same table contains the comparison with real images. The ViT-B of DINOv2, for which 142 million chosen photographs were used, reached 83.9% [Tian et al. 2023a, Table 6], 3.2 points more. The authors point out that it had an advantage, because it was distilled from a larger model [Tian et al. 2023a, Table 6]. It also uses smaller patches. On nine collections with fine distinctions, both reach 89.0% on average [Tian et al. 2023a, Section 4.2 Scaling up], and in the segmentation of scenes they are level, 54.3 [Tian et al. 2023a, Table 7] against 54.4 [Tian et al. 2023a, Table 7]. Generated images can thus carry a pretraining. Whether they are cheaper is not known, since neither the 600 million images nor the training of the generator are counted.

A generator has itself learned from photographs. One study therefore asked a direct question: is it better to generate images for a task, or to look for suitable photographs in the collection on which the generator was trained (Geng et al. 2024)? It adapted a CLIP network to five tasks. The photographs were at least as good in every case [Geng et al. 2024, Abstract]. For recognising types of aircraft, generated images added up to 7.1 percentage points and photographs 17.7 [Geng et al. 2024, Section 1 Introduction]. This was the adaptation of an existing network. For pretraining from the beginning we found no such comparison.

StableRep, the parts of SynCLR, and its other tests

StableRep came before SynCLR (Tian et al. 2023b). It used real captions [Tian et al. 2023b, Section 1 Introduction] and ten images for each [Tian et al. 2023b, Section 4.2 Ablation analysis], and likewise treated the images of one caption as belonging together. SynCLR replaced the captions by those of a language model that is given a list of subjects [Tian et al. 2023a, Section 3 Approach]. It also added three parts: a moving teacher and small views (see Lecture 1 §1), and the prediction of hidden tokens (see Lecture 4 §6). In a short run, the three parts raised the linear test from 75.8 to 78.8% [Tian et al. 2023a, Table 4], so that a part of the progress is due to the recipe and not to the images.

The list of subjects was made from the class names of the test collections [Tian et al. 2023a, Section 3.4 Implementation]. The images are therefore matched to the tests, as in the chosen collection of DINOv2 (§3). On collections outside the list, SynCLR was 1.5 points ahead of DINOv2 with a ViT-B [Tian et al. 2023a, Section 4.3 Further analysis]. MAE and iBOT, trained on ImageNet-1K alone, reached 48.1 [Tian et al. 2023a, Table 7] and 50.0 [Tian et al. 2023a, Table 7] in the segmentation of scenes, with about 470 times fewer images than SynCLR.

> **Calculation.** Number of images: 600 million ÷ 1.28 million = 469

**To remember.** A generator can be told what to draw, which is its real advantage. If the list of subjects is taken from the tests, the result shows the match as well as the images.

**For the group,** none of the three is a way to save. It has enough photographs to fill its week (§3). Artificial images could fill a gap, for example a species that its cameras have hardly ever seen. By the study above, it should first look for real photographs of that species in public collections.

**To remember.** For each claim about artificial images, ask three questions. Who made the labels? Who paid for the teacher or generator? How good are random or retrieved photographs in the same number and with the same labels?

## 7. Summary

**In short.** At a fixed number of epochs, fewer images save work whichever images they are, so every selection has to be better than chance. A selection made once before a long run, with a public network, is almost free. A selection at every step has to earn its scoring. In training with captions, near-copies could be removed with a small loss. A quota for each subject improves some abilities at equal work, and random skipping with a weight saved about a quarter for MAE in the one experiment that tested it. Artificial images owe much of their success to a teacher or a generator that somebody else has paid.

- **The accounting.** The work saved is the work of the ordinary run, minus the steps that remain times their cost, minus the preparation. For the group, the preparation costs about 3.4 of 438 GPU-hours. It pays as soon as about 1% of the images leave.
- **Near-copies.** Grouping reduces the comparisons by the number of groups. On images with captions, half of the images could go for half a point of accuracy. At the three sizes at which a random choice was trained as well, it was worse by 0.5 to 2.1 points on ImageNet. The share in a new collection has to be measured.
- **Composition.** At equal work, the chosen collection gave DINOv2 better features on most tests, but not for the segmentation of scenes. For DINOv3, the complete mixture was better on all five tests of the comparison, while neither of its two ways of choosing was the best on every test. In one study at equal steps, ImageNet-1K was as good as or better than collections up to a thousand times larger for three of four methods.
- **Selection at every step.** In noisy collections the hardest images are often mislabelled. The difference to the loss of a second network avoids them. In a fine-tuning with labels, up to 25 times fewer epochs were 2.7 times less work. In a training with captions, a tenth of the examples was 23% of the work before the second network was counted.
- **Random skipping with a weight.** The weight keeps the average contribution of easy images. MAE saved 24.8% of its passes in one experiment. In the test that allows the comparison, on small labelled images, the choice of the images made no measurable difference.
- **Artificial images.** With ordinary labels, random photographs were 2.9 times as accurate as the best-known distilled images. Drawings give a good start for fine-tuning. Generated images give strong features at a cost that is not reported.

**Which factor falls, and which rises?** The number of images falls in §2, §4, and §5. The work for each image rises in §4. The time for each unit of work is not touched, except that a cleaned collection is smaller to store. In §3 no factor falls, and the accuracy rises. The quality was compared at equal work in §3 and in the test of §6, and with chance for at least one method in each section from §2 to §6.

### A table for decisions

| Your situation                                                | First choice                                                      | Check before you rely on it                                                                                                     |
|:--------------------------------------------------------------|:------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------|
| Many images from few places or series, many epochs            | remove near-copies once (§2)                                      | what the removal really leaves, threshold on pairs that matter, a random part of the same size, and a shorter run on all images |
| A web collection with a few dominant subjects                 | quota for each group, and images similar to the task (§3)         | several tests, since one may fall while others rise                                                                             |
| Collection already chosen by hand, such as ImageNet-1K        | shorter run, or random skipping with a weight (§5)                | equal number of passes with an adjusted step size                                                                               |
| Many wrong labels or captions, and a trusted part of the data | selection with a second network (§4)                              | work and not steps, including the second network                                                                                |
| Too few images of one kind                                    | real photographs from other collections, then generated ones (§6) | the same number of real images as a comparison                                                                                  |

**The group’s decision.** The group embeds its photographs in the first hour, measures the share of near-copies on 1,000 of them, and looks at pairs around the threshold. It runs the removal and counts what remains for each camera. It then compares the cleaned part with a random part of the same size and with fewer epochs on all photographs, in three runs each, for about 200 GPU-hours. If the cleaned part does not win clearly, the group takes the simplest of the three. Random skipping can come later as one more variable, but not in the same test. Lecture 6 §7 asks whether this test fits into the week, and whether its result, obtained with MAE, also holds for the recipe that is trained in the end.

**To remember.** Begin with the choice that costs nothing, fewer passes over the images that you have. Each further method has to beat it at equal work, on your own task, by clearly more than equal runs differ. Judge this difference from three runs of each, because two equal runs can lie close together by chance.

## 8. Open questions

- **Is a cleaned collection better than a shorter run?** The study of §2 compares with chance and not with fewer epochs on all images. The experiment is simple and would show what the search contributes.
- **How should one select without labels or captions?** We found no study that uses the difference of two losses for MAE or for training of the type DINO (§4). Hidden patches and the moving teacher change the target in each epoch, so that the two losses would have to be made comparable first.
- **What does a low loss mean for MAE?** An image can have a low loss because it was learned, or because its hidden patches happened to be uniform. The noted loss also belongs to patches that will not be hidden in the same way again. How random skipping behaves under these conditions rests on a single experiment (§5).
- **Do the methods remove the same images?** Near-copies are probably also the images with a low loss. If so, the savings of §2 and §5 overlap and must not be multiplied. Lecture 6 §6 treats such overlaps.
- **How many different images does a small budget need?** One study with one network size suggests that a million can be enough for a billion training passes (§3). How this changes with the size of the network is not known from the papers read here.
- **What do images that repeat by nature need?** Series from one camera, frames of a film, or neighbouring sections of one object are alike for another reason than copies on the web. They may be superfluous, or useful as natural views of the same thing. No study in this lecture tested such data.

## 9. Check yourself

**Explain**

1.  A paper removes half of its images with a clever rule, trains for the same number of epochs, and reports “half the training cost”. Why is this no evidence for the rule?
2.  In random skipping with a weight, why must the easy images that remain count more, and what would happen without the weight?

**Estimate**

3.  The group considers a run of 100 epochs on 10 million images. One epoch takes 1.46 GPU-hours, and the preparation of a selection 3.4 GPU-hours. How many per cent of the images have to go so that the selection pays? What if the run has only 2 epochs?
4.  Six photographs were drawn at random from a collection. They belong to sets of 1, 2, 2, 5, 5, and 20 near-copies. Which share of the collection can go by this small sample, and which share has a near-copy?
5.  Five images have the losses 0.2, 0.3, 0.5, 1.0, and 3.0. The probability of skipping is 0.6. Which images can be skipped, what is saved on average, which weight do the remaining candidates get, and what is the share of the easy images in the total with and without the weight?
6.  A method judges eight candidates for each trained image and reuses the forward pass of the chosen one. The results of the second network are stored. It reaches the target accuracy in a sixth of the steps. How much work does it save, if the training of the second network and its pass over the images are left out of the count?

**Diagnose**

7.  A selection by high loss makes the network worse from week to week. Which two kinds of image does it probably collect, and how do you find out?
8.  The group searches for near-copies in a random part of 100,000 of its 10 million photographs and finds almost none. It concludes that its collection is free of near-copies. What is wrong?
9.  A distilled collection of 50 images for each class gives 52.6% accuracy with a teacher’s labels. A colleague calls it “almost as good as all photographs”. Which two further numbers do you ask for?

**Decide**

10. Your collection holds 2 million images that experts chose by hand, without near-copies and without labels. You have a budget for 200 epochs and want to save a quarter. What do you try, and against what do you compare it?
11. You have 100 million web images with captions, many of them wrong, and 1 million checked ones. Which selection would you test, and what belongs in its bill?

**Research**

12. A weight of $1/(1-r)$ keeps the expected gradient. Why does this not guarantee the same path of the training with AdamW?
13. Take the five images of exercise 5 with their losses. How large is the standard deviation of the contribution of the easy images in one epoch, with the weight, for a probability of skipping of 0.5, and how large for 0.75?

Answers

1.  Any half saves half of the work at the same number of epochs. The evidence would be a higher accuracy than with a random half, and than with half of the epochs on all images (§1).
2.  The easy images are used less often than the others. If those that are used stand for the skipped ones, their contribution stays the same on average. Without the weight, the training tilts towards the images with a high loss, among them wrong or unusual ones (§5).
3.  The run takes 146 GPU-hours, and 3.4 ÷ 146 = 2.3%. With 2 epochs it takes 2.9 GPU-hours, less than the preparation, so no share is large enough (§1).
4.  The mean of 1, 1/2, 1/2, 1/5, 1/5, and 1/20 is 0.41, so about 59% can go. Five of the six, or 83%, have a near-copy. With six photographs both numbers are very uncertain (§2).
5.  The mean is 1.0. The images with 0.2, 0.3, and 0.5 lie below it, and the image with 1.0 does not. On average 0.6 × 3 = 1.8 of 5 passes are saved, 36%. The weight is 1 ÷ 0.4 = 2.5. The easy images contribute 1.0 of 5.0, or 20%. With the weight this share stays on average, without it falls to 0.4 of 4.4, or 9% (§5).
6.  A step costs (3 + 8 − 1) ÷ 3 = 3.33 ordinary steps. Six times fewer steps are therefore 1.8 times less work (§1).
7.  Images with wrong labels and unusual images. Look at a few dozen selected ones, and compare the share of known wrong labels with that in a random choice. A second network that finds the same images hard confirms the suspicion (§4).
8.  In a sample of 1%, each partner of a photograph is present only with a probability of 1%. Pairs and small sets are therefore almost always missed. The result speaks only against many sets of hundreds. Draw the photographs at random and search for the partners of each in the whole collection, or among all photographs of the same camera (§2).
9.  The accuracy of random photographs in the same number with the same teacher’s labels, which was 58.1%, and the accuracy with ordinary labels, which was 9.8%. The first shows that the images are no better than chance, and the second that the teacher carries the result (§6).
10. The simplest choice is one run of 150 epochs on all images, since this needs no method. The budget does not allow several long runs, so the step size, and random skipping with a weight at the same number of passes, can only be compared in short trials, each repeated, with the 50 epochs that are saved. Searching for near-copies has little to find here. Whether the quarter was saved without a loss could be shown only by a run of 200 epochs, which would use up the budget (§5).
11. The difference of two losses, with the second network trained on the checked images. The bill holds the training of this network, one pass of it over the candidates, the judging in each step, and the comparison with a random choice at equal work. Test also whether the learner becomes too similar to the checked collection (§4).
12. AdamW divides the gradient by a running estimate of its size. A constant factor on all gradients largely cancels, so the smaller number of steps is not made up by longer steps. The balance between easy and hard images is still corrected (§5, Research).
13. The squares of the three easy losses add up to 0.04 + 0.09 + 0.25 = 0.38. For 0.5 the factor r/(1 − r) is 1, and the standard deviation is √0.38 = 0.62, against an average contribution of 1.0. For 0.75 the factor is 3, and it is √1.14 = 1.07, larger than the contribution itself. The average is the same in both cases (§5, Research).

## 10. Limits of the evidence

**In short.** Most results come from networks trained with captions or with labels, and nearly all from the authors of the method. For training on images alone there are comparisons at equal work for DINOv2 and DINOv3, one study at equal steps, one experiment on random skipping with MAE, and the generated images. Few results have a spread, and none concerns photographs from fixed cameras.

- **Other kinds of training.** The removal of near-copies and the selection of batches were measured with captions. The difference of two losses was first tested with labels, and random skipping mostly so. That they work equally well without either is an assumption.
- **The authors measure their own methods.** Exceptions are the study of the labels of distilled sets (§6), the comparison of generated and retrieved photographs (§6), and the comparison of collections at equal steps (§3). They tested methods of others, although the first also proposes one of its own.
- **Few repetitions.** Differences of a few tenths of a point, such as those of 0.1 for random skipping on ImageNet, are smaller than what repeated runs can differ by (see Lecture 1 §2).
- **Hours are rare.** Only one saving was measured as time of a complete training, on ResNet-50 with labels. All other factors are steps, images, or work.
- **The cost of tuning is missing.** Thresholds, shares, and probabilities were tuned. No study counts the runs for this.
- **Our own numbers for the group** are calculations with an assumed used share of the peak of 35%. That half of the photographs can go is assumed as well. The hours for grouping are scaled from another collection and another GPU, which the source does not name.

Table of evidence

| Result                                                                     | Source                                       | Kind of training                   | Network and data                                                     | Comparison and runs                                                                |
|:---------------------------------------------------------------------------|:---------------------------------------------|:-----------------------------------|:---------------------------------------------------------------------|:-----------------------------------------------------------------------------------|
| Near-copies removed, 50% of images, −0.5 points                            | Abbas et al. 2023                            | captions                           | ViT-B/16, LAION-440M                                                 | all images, and random choice at 20, 40, and 80%, no spread                        |
| Uneven classes reduce accuracy                                             | Vo et al. 2024                               | images alone                       | ImageNet, made uneven, network not named with the table              | four degrees                                                                       |
| Chosen against random images, 85.8 against 83.3%                           | Oquab et al. 2023                            | images alone                       | ViT-g/14, 142 million images                                         | equal steps, no spread                                                             |
| Quota and similarity to references                                         | Siméoni et al. 2025                          | images alone                       | 200,000 steps, pool of 17 billion, network not named with the table  | equal steps, no spread                                                             |
| Share of images with text                                                  | Fan et al. 2025                              | images alone                       | 2 billion parameters, 2 billion images                               | equal number of images seen                                                        |
| Five collections at equal steps                                            | Koppula et al. 2022                          | images alone, four methods         | ViT-B/16, 118,000 to 1.6 billion images                              | median of five fine-tunings of one pretraining                                     |
| Difference of two losses, up to 25 times fewer epochs, 2.7 times less work | Mindermann et al. 2022                       | labels, fine-tuning                | ResNet-50 already trained on ImageNet, Clothing-1M                   | random choice, 18 times averaged over five networks, 40 runs in all by our reading |
| JEST++ 23% and Flexi-JEST++ 11% of the work                                | Evans et al. 2024                            | captions                           | ViT-B/16, WebLI                                                      | 40 billion examples of ordinary training, second network not counted               |
| JEST++ against ordinary training, 66.8 and 57.2%                           | Evans et al. 2024                            | captions                           | ViT-B/32, LAION-2B                                                   | equal number of examples, not equal work, no spread                                |
| Selection by a teacher                                                     | Tschannen et al. 2025, Udandarao et al. 2024 | captions                           | SigLIP 2: ViT-B/16 and B/32. ACID: three small networks, DataComp-1B | no run without the selection in SigLIP 2                                           |
| Random skipping, 24.8% of passes                                           | Qin et al. 2023                              | images alone (MAE)                 | ViT-B, ImageNet-1K                                                   | all images, number of runs not stated                                              |
| Random skipping, 17.5 to 10.5 hours                                        | Qin et al. 2023                              | labels                             | ResNet-50, ImageNet-1K, 8 A100                                       | spread of 0.2 points                                                               |
| Rule against random skipping, 80.6 and 80.5%                               | Qin et al. 2023                              | labels                             | CIFAR-100, probably ResNet-50                                        | spread of 0.2 points                                                               |
| Distilled images against random photographs                                | Dey et al. 2026                              | labels, with and without a teacher | ResNet-18, ImageNet-1K                                               | equal number of passes, with a spread                                              |
| Fractals against photographs, 82.7 and 81.8%                               | Kataoka et al. 2022                          | labels from formulas               | ViT-B, 21 million images                                             | one run each, fine-tuned                                                           |
| Generated images, 80.7 against 83.9%                                       | Tian et al. 2023                             | images alone, generated            | ViT-B, 600 million images                                            | DINOv2 was distilled from a larger model                                           |
| Generated against retrieved photographs                                    | Geng et al. 2024                             | adaptation of CLIP                 | ViT-B/16, five tasks                                                 | real photographs from the generator’s data                                         |

**To remember.** For training on images alone, take from this lecture the comparisons to make and not the percentages to expect.

## Further reading

- Abbas et al., *SemDeDup* (2023): short and clear, with the comparison with random choice in the appendix, Tables A4 and A5 (Abbas et al. 2023).
- Koppula et al., *Where Should I Spend My FLOPS?* (2022): six kinds of training on five collections, compared by their work (Koppula et al. 2022).
- Qin et al., *InfoBatch* (2023): Section 2 for the rule and the weight, and the tables of its Section 3 for the parts (Qin et al. 2023).
- Evans et al. (2024): Appendix A.4 for the cost of judging candidates, which can be adapted to other methods (Evans et al. 2024).
- Dey et al. (2026): an example of how to test a claim by changing one thing at a time (Dey et al. 2026).
- Vo et al. (2024): how to balance a collection without labels (Vo et al. 2024).

## References

- Abbas et al. 2023. SemDeDup: Data-efficient learning at web-scale through semantic deduplication. https://arxiv.org/abs/2303.09540
- Cui et al. 2026 (HALD). Hard Labels In! Rethinking the Role of Hard Labels. https://raw.githubusercontent.com/mlresearch/v306/main/assets/cui26g/cui26g.pdf
- Dey et al. 2026. Rethinking Dataset Distillation: Hard Truths about Soft Labels. https://arxiv.org/abs/2604.18811
- Evans et al. 2024. Data curation via joint example selection further accelerates multimodal learning. https://arxiv.org/abs/2406.17711
- Fan et al. 2025. Scaling Language-Free Visual Representation Learning. https://arxiv.org/abs/2504.01017
- Geng et al. 2024. The Unmet Promise of Synthetic Training Images: Using Retrieved Real Images Performs Better. https://arxiv.org/abs/2406.05184
- He et al. 2021. Masked Autoencoders Are Scalable Vision Learners. https://arxiv.org/abs/2111.06377
- Kataoka et al. 2022. Pre-training Vision Transformers with Formula-driven Supervised Learning. https://arxiv.org/abs/2206.09132
- Koppula et al. 2022. Where Should I Spend My FLOPS? Efficiency Evaluations of Visual Pre-training Methods. https://arxiv.org/abs/2209.15589
- Li et al. 2026. Foreground-Aware Dataset Distillation via Dual-Path Patch Selection. https://arxiv.org/abs/2601.02727
- Mindermann et al. 2022. Prioritized Training on Points that are Learnable, Worth Learning, and Not Yet Learnt. https://arxiv.org/abs/2206.07137
- Oquab et al. 2023. DINOv2: Learning Robust Visual Features without Supervision. https://arxiv.org/abs/2304.07193
- Otake et al. 2026. FDSML: Formula-Driven Supervised Metric Learning with Parameter-Aware Triplet Loss. https://arxiv.org/abs/2610.39423
- Paul et al. 2021. Deep Learning on a Data Diet: Finding Important Examples Early in Training. https://arxiv.org/abs/2107.07075
- Qin et al. 2023. InfoBatch: Lossless Training Speed Up by Unbiased Dynamic Data Pruning. https://arxiv.org/abs/2303.04947
- Qin et al. 2024. A Label is Worth a Thousand Images in Dataset Distillation. https://arxiv.org/abs/2406.10485
- Siméoni et al. 2025. DINOv3. https://arxiv.org/abs/2508.10104
- Sorscher et al. 2022. Beyond neural scaling laws: beating power law scaling via data pruning. https://arxiv.org/abs/2206.14486
- Takashima et al. 2023. Visual Atoms: Pre-training Vision Transformers with Sinusoidal Waves. https://arxiv.org/abs/2303.01112
- Tan and Slade 2026 (DDOQ). DATASET DISTILLATION AS PUSHFORWARD OPTIMAL QUANTIZATION. https://proceedings.iclr.cc/paper_files/paper/2026/file/44c4310d42fed97cdcc7f68ef301ff59-Paper-Conference.pdf
- Tian et al. 2023a. Learning Vision from Models Rivals Learning Vision from Data. https://arxiv.org/abs/2312.17742
- Tian et al. 2023b. StableRep: Synthetic Images from Text-to-Image Models Make Strong Visual Representation Learners. https://arxiv.org/abs/2306.00984
- Tschannen et al. 2025. SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features. https://arxiv.org/abs/2502.14786
- Udandarao et al. 2024. Active Data Curation Effectively Distills Large-Scale Multimodal Models. https://arxiv.org/abs/2411.18674
- Vo et al. 2024. Automatic Data Curation for Self-Supervised Learning: A Clustering-Based Approach. https://arxiv.org/abs/2405.15613
- Wang et al. 2026. S$^2$-RL: Sample-Set Dual Reinforcement Learning for Generative Semantic Segmentation Dataset Distillation. https://arxiv.org/abs/2610.35491
- Xiao and He 2024 (LPLD). Are Large-scale Soft Labels Necessary for Large-scale Dataset Distillation?. https://proceedings.neurips.cc/paper_files/paper/2024/file/1da9ca7e9cef4b1af63913f05d1630a4-Paper-Conference.pdf
- Yamada et al. 2024. Formula-Supervised Visual-Geometric Pre-training. https://arxiv.org/abs/2409.13535
- Yin et al. 2023. Squeeze, Recover and Relabel: Dataset Condensation at ImageNet Scale From A New Perspective. https://arxiv.org/abs/2306.13092
