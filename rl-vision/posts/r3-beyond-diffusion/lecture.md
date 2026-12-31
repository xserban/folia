# Images as tokens, and rewards that can be checked

Source: https://xserban.github.io/folia/rl-vision/posts/r3-beyond-diffusion/ · Version 0.17 (2026-12-31) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Sun et al. 2024, Table 3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what changes when an image is written as a row of tokens, and which properties of images and videos can be checked without a model of taste. The lecture builds on Lecture 1, whose example of the sign and whose group comparison it uses again.*

## Introduction

A language model writes a sentence as a row of symbols, one after another. An image can be written in the same way. A separate network first translates it into a grid of symbols from a fixed list, and a generator then learns to write such grids. Reinforcement learning from language models can be applied to such a generator almost without a change, because the probability of every symbol is known.

Lectures 1 and 2 keep the generator, a diffusion or flow model, and change how it is trained with a score. This lecture changes the two parts around the training. Its first half changes the **generator**, from noise that is removed step by step to a row of symbols, called tokens. Its second half changes the **checker**, the source of the reward. Many rewards for images contain a judgement of taste, given by a model that was trained on the preferences of people. For some tasks, a score can rest on something that can be checked: whether the camera moved as it was told, whether the rooms in a video fit together in space, or whether a detector found all the objects. One question joins the two halves. How much of the training still rests on an approximation, and what does the model learn from the rest?

The checks matter most for world models. A world model is a video generator that reacts to actions. It receives the present view and a command, such as “walk forward” or “turn left”, and generates the frames that would follow. A robot, or a program that learns to act, can then try out its actions in the generated world before it tries them in the real one. For this purpose a beautiful video is worthless if the camera turns right after the command to turn left.

**Running example.** The made-up shop sign of Lecture 1 returns, now written with two tokens. The first token gives the size of the letters, and the second the spelling. All values are as before. Small letters have a probability of 0.60, large ones of 0.35, and letters that fill the picture of 0.05. The word OPEN is then right with a probability of 0.2, 0.4, or 0.8. In total, 30% of the signs are right.

**Outline.** §1 explains how an image becomes a row of tokens and why its probability is exact. §2 compares the first published training of such a generator with a stronger guidance of the same untrained model. §3 rewards a whole set of images, so that variety counts. §4 turns to generators that fill in many tokens at once and calculates what the probability of such a round is. §5 asks which of the tokens earned the reward. With §6 the lecture changes to rewards that contain no language: recovered actions and geometry. §7 describes what such rewards teach by mistake, and §8 treats detection and segmentation. The lecture assumes the group comparison, the KL penalty, and guidance from Lecture 1 (see Lecture 1 §2 and §3).

**To remember.** Keep two questions apart for every result in this lecture. Is the probability of the output exact? And does the reward measure the property that is wanted, or only one that is easy to measure?

## 1. An image as a row of tokens

**In short.** A tokenizer turns an image into a grid of symbols from a fixed list, and a generator writes these symbols one after another. Because the order is fixed, the probability of the whole image is the product of the probabilities of its tokens and is known exactly. The group comparison of Lecture 1 therefore needs no added noise and no approximation. The tokenizer limits how well any image can look, and the training does not change it.

### Tokenizer and generator

The tokenizer is a pair of networks that is trained first. One network divides the image into small patches and replaces each patch by the most similar entry of a learned list, the codebook. The other network turns the grid of entries back into an image. The number of an entry is called a token here. LlamaGen, the generator behind most results of the first half, uses a codebook of 16,384 entries, and an image of 256 × 256 pixels becomes a grid of 16 × 16, or 256 tokens [Sun et al. 2024, Table 3].

The generator is a transformer like that of a language model. It reads the wish, for example the class “goldfish” or a sentence, and writes the tokens row by row from the top left corner [Sun et al. 2024, Section 2.1 Overview]. At every place it gives a probability to each entry of the codebook and draws one of them at random. What has been written before influences what comes next. Such a generator is called autoregressive.

### An exact probability

The probability of an image, given the prompt $c$, is the product of the probabilities of its tokens [Sun et al. 2024, Section 2.1 Overview]:

$$
\pi_\theta(x \mid c) = \prod_{t=1}^{n} \pi_\theta(x_t \mid x_1, \dots, x_{t-1}, c),
$$

where $x_t$ is the token at place $t$ and $n$ is the number of tokens. This $\pi_\theta$ is the policy of Lecture 1.

For the sign, the first token is “large” with a probability of 0.35, and the second is then “right” with 0.4. A large sign that is spelled right thus has a probability of 0.14. This is exactly its share among the images of the untrained model.

> **Calculation.** Probability of a large sign that is spelled right: First token, large: 0.35. Second token, right after large: 0.4; Product: 0.35 × 0.4 = 0.14; The same with logarithms: −1.05 − 0.92 = −1.97

A comparison with Lecture 1 shows what has become easier. A flow model is deterministic. Random noise and a correction had to be added to its steps before they had a probability, and the correction was exact only for small steps (see Lecture 1 §5). A token generator draws at random by nature, and the probability of every draw is computed anyway. Nothing has to be added. The ratio $\rho$ of the new to the old probability, which the training needs, follows by dividing two known numbers.

### The group comparison for tokens

AR-GRPO (Yuan et al. 2025) applies the method to LlamaGen. For each class or prompt the generator writes eight images [Yuan et al. 2025, Section 4.1 Class-conditional Image Generation]. Each receives one score, and the advantage is the score minus the mean of the group, divided by its standard deviation [Yuan et al. 2025, Section 3.2 Policy Optimization Algorithm], as in Lecture 1. All 256 tokens of an image share this advantage, because a single token can seldom be judged [Yuan et al. 2025, Section 3.2 Policy Optimization Algorithm]. The probability of every token of a good image is raised, and that of every token of a poor one is lowered.

Two versions of the clip are in use. It can limit the ratio of every token, as in AR-GRPO, or the ratio of the whole row [Baran et al. 2026, Section 3.1 Policy Based Fine-Tuning of AR Image Model], as in the study of §3. The second is much stricter. If each of 256 tokens becomes 0.1% more probable, the row as a whole becomes 29% more probable, which already exceeds a clip range of 0.2.

> **Calculation.** Many small changes in one image: 256 tokens, each 0.1% more probable: 1.001²⁵⁶ = 1.29

### Guidance for tokens

Guidance works for tokens as it does for flow models. The network runs twice at each place, with and without the prompt, and the difference is enlarged. With $\ell$ for the scores before they are turned into probabilities (called logits), and the guidance weight $w$, the rule is the same as in Lecture 1 [Sun et al. 2024, Section 2.3 Image Generation by Autoregressive Models, ‘Classifier-free guidance’]:

$$
\ell_w = \ell_{\text{without}} + w\,(\ell_{\text{with}} - \ell_{\text{without}}).
$$

Take an invented choice between only two tokens. The first has a probability of 20% without the prompt and 30% with it. With $w = 2$, its probability becomes 42%. In a large codebook the result also depends on how the prompt changes the probabilities of the other entries. Guidance thus makes what fits the prompt more probable, and it needs no reward for this. AR-GRPO keeps it switched on during the training [Yuan et al. 2025, Section 3.4 Training Procedure]. What the training adds has to be compared with what a larger $w$ would have added, and §2 does so.

> **Calculation.** Guidance for one token in an invented case: Logit without the prompt: ln(0.20/0.80) = −1.39, with the prompt: ln(0.30/0.70) = −0.85; With w = 2: −1.39 + 2 × (0.54) = −0.31; Probability: 1/(1 + exp(0.31)) = 0.42

### What the tokenizer fixes

The tokenizer is trained before the generator, and the trainings of this lecture leave it unchanged. Details that it cannot reproduce cannot be drawn by any row of tokens. A reward for fine texture then asks for something outside the reach of the generator. This is our conclusion from the construction. The studies of this lecture do not test it.

**To remember.** Tokens give the training exact probabilities, and this removes the added noise of Lecture 1. It does not make the reward better. The studies of exploited rewards apply here as well.

A reward for reconstruction, and generators with a diffusion part

**Reconstruction as reward.** VA-π (Liao et al. 2025) uses no preference model. A real image is written as tokens, and the reward is how well the predicted tokens reproduce this image [Liao et al. 2025, Abstract]. For LlamaGen-XL without guidance, the distance to real images (FID, explained in §2) fell from 15.55 to 9.23 [Liao et al. 2025, Table 2]. With guidance it became slightly worse, 2.79 to 2.94 [Liao et al. 2025, Table 2]. The authors also report that this reward alone, without a term that holds the model near its starting point, lets it drift away [Liao et al. 2025, Section 5.4 Ablation Study]. The study of §3 evaluated the published models of VA-π with its own programs. Without guidance, the FID improved from 12.66 to 7.65 and recall, a measure of variety, fell from 0.74 to 0.66 [Baran et al. 2026, Table 6]. With a guidance weight of 1.5, the FID and the recall were clearly worse than those of the untrained model, with 6.62 and 0.58 [Baran et al. 2026, Table 6] compared with 3.96 and 0.67. The Inception Score and the precision were better, with 212.6 and 0.80 compared with 187.8 and 0.74 [Baran et al. 2026, Table 6].

**A diffusion decoder behind the tokens.** X-Omni writes tokens that a fixed diffusion model turns into an image [Geng et al. 2025, Section 3.2 Reinforcement Learning with GRPO, ‘3.2.1 GRPO Algorithm’]. The reward combines several models, among them a language model with vision that judges how well the image fits the prompt [Geng et al. 2025, Section 3.2 Reinforcement Learning with GRPO, ‘Text-Image Alignment Score’]. Such systems train only the first part. The diffusion part stays as it is.

**Hybrids.** Some generators write continuous vectors in place of tokens and draw each vector with a small diffusion network. A policy gradient then has to pass through this network. In MAR-GRPO the preference score of the plain method declined after 250 updates [Ma et al. 2026a, 3.2. Analysis & Motivation], and keeping the diffusion network fixed made the training more stable [Ma et al. 2026a, 3.3. Expectation of Diffusion Trajectories for Stabilized MAR Optimization]. The advantage of an exact probability is lost in such a hybrid.

**To remember.** Ask which part of a generator is trained. An exact probability of the tokens says nothing about a decoder that adds its own details afterwards.

## 2. Training against guidance

**In short.** AR-GRPO trained LlamaGen on ImageNet classes with several scores of quality. Images became more recognisable, and they became less varied and more distant from real ones. A higher guidance weight moves these measures in the same direction without any training. For the smallest model, the untrained generator at a guidance weight of 2.25 is at least as good as the trained one at 2.0 on every reported measure, for images of 256 pixels. The comparison is ours, across two papers, and the scores that were rewarded are not part of it.

### Four measures of an image generator

Generators of ImageNet classes are usually judged by four numbers, each computed from many thousands of images.

- **FID** is the distance between generated and real images in the features of a network. Lower is better. Faulty images raise it, and so does a lack of variety.
- **Inception Score** is high if a classifier recognises each image with certainty and all classes occur. It never looks at a real image.
- **Precision** is the share of generated images that lie close to real ones.
- **Recall** is the share of real images that lie close to generated ones. It is the measure of variety among the four.

### A published training

AR-GRPO rewarded the fit to the class, measured by two models of images and text [Yuan et al. 2025, Section 3.3 Reward Design], technical quality, measured by a network that needs no reference image [Yuan et al. 2025, Section 3.3 Reward Design], and realism, judged by a language model with vision [Yuan et al. 2025, Section 3.3 Reward Design]. None of the four measures above was rewarded. Before and after training, with a guidance weight of 2.0 in both cases, the authors report:

| Generator, image size    | FID (lower is better) | Inception Score | Precision | Recall |
|:-------------------------|----------------------:|----------------:|----------:|-------:|
| B, 256 pixels, untrained |                  5.46 |           193.6 |      0.84 |   0.46 |
| B, 256 pixels, trained   |                  5.91 |           211.7 |      0.86 |   0.40 |
| L, 384 pixels, untrained |                  3.08 |           256.1 |      0.83 |   0.52 |
| L, 384 pixels, trained   |                  4.24 |           264.6 |      0.87 |   0.44 |

B and L are two sizes of the generator, with 111 million parameters for B and 343 million for L [Sun et al. 2024, Table 8]. The images were recognised more easily, and precision rose. Recall fell, and the FID became worse [Yuan et al. 2025, Table 2]. The same pattern appears in all four trainings of the table in the paper.

### The same generator with more guidance

This pattern is familiar. The authors of LlamaGen describe it for guidance: with a higher weight, precision increases and recall decreases [Sun et al. 2024, Section 3.2 Class-conditional Image Generation, ‘Effect of classifier-free guidance (CFG)’]. Their paper lists the untrained generator at several guidance weights. The row for the weight 2.0 agrees with the untrained row of AR-GRPO [Sun et al. 2024, Table 8] after rounding, so both groups apparently evaluated in the same way. This permits a comparison that neither paper makes:

| Generator B, 256 pixels | Guidance weight | FID (lower is better) | Inception Score | Precision |   Recall |
|:------------------------|----------------:|----------------------:|----------------:|----------:|---------:|
| trained with AR-GRPO    |             2.0 |                  5.91 |           211.7 |      0.86 |     0.40 |
| untrained               |             2.0 |                  5.46 |           193.6 |      0.84 |     0.46 |
| **untrained**           |        **2.25** |              **5.64** |       **220.7** |  **0.86** | **0.41** |
| untrained               |             2.5 |                  6.39 |           246.6 |      0.88 |     0.38 |

The row in bold is at least equal to the trained model in every column [Sun et al. 2024, Table 8]. It costs nothing extra, because the guidance runs in both cases.

The same test is possible for larger images. The next table compares the untrained generator at a higher weight with the trained one at 2.0. Both papers also report sFID, a variant of FID that takes more account of where things are in the image.

| Generator, image size | Weight of the untrained one | At least as good in                           | Slightly worse in |
|:----------------------|----------------------------:|:----------------------------------------------|:------------------|
| B, 256 pixels         |                        2.25 | FID, Inception Score, precision, recall, sFID | none              |
| B, 384 pixels         |                        2.75 | FID, Inception Score, precision, recall       | sFID              |
| L, 384 pixels         |                        2.25 | FID, Inception Score, recall                  | precision, sFID   |

The values behind the table are as follows. For generator B at 384 pixels, the untrained model at a weight of 2.75 has an FID of 6.80 and an Inception Score of 220.7 [Sun et al. 2024, Table 9], compared with 7.64 and 195.5 after training [Yuan et al. 2025, Table 2]. Its precision and recall are 0.88 and 0.36 [Sun et al. 2024, Table 9], compared with 0.88 and 0.34. For the larger generator L, the weight 2.25 gives a better FID, a higher Inception Score, and more recall, with a precision of 0.85 where the trained model has 0.87 [Sun et al. 2024, Table 9]. For the largest one, the paper lists no higher weight at this size, and the test cannot be made. In sFID, the untrained model is better for B at 256 pixels, and the trained B and L are slightly better at 384 pixels. The statement therefore holds completely for B at 256 pixels and nearly so for B and L at 384 pixels.

**Figure 1.** The untrained generator B at several guidance weights (small numbers), and the same generator after training with AR-GRPO at the weight 2.0. With the FID, a good result lies at the bottom right, and the trained model lies above the curve of the untrained one. With recall, a good result lies at the top right, and the trained model lies below the curve. In both views, some guidance weight gives the untrained model the same Inception Score together with a better second value. *Try:* switch to recall and to the images of 384 pixels. *Simplified:* the points come from two papers, each stands for one generator, and the lines between them only guide the eye.

### Limits of this comparison

The comparison is ours and has limits. The two papers were evaluated by different people, although the common row agrees. The table of AR-GRPO shows the trained models at one guidance weight only, and each row is one training.

A drawing in the same paper follows one generator B, trained at a weight of 7, over several weights [Yuan et al. 2025, Figure 6], and its FID rises to about 18 at a weight of 10 [Yuan et al. 2025, Section 4.3 Ablation Study]. The paper does not compare this curve with that of the untrained model. We read the curve from the drawing, so the values are approximate. Without guidance, the trained model has an Inception Score of about 50 and an FID of about 26, almost the 48 and 26 of the untrained one [Sun et al. 2024, Table 8]. At a weight of 4 its FID is already about 13. For this weight no untrained value is published. At the weights 1 and 2, where both models can be compared, the trained one behaves like the untrained one at a slightly higher weight, and this supports the comparison. The drawing shows no weight between 1 and 2, and there the trained model might reach a lower FID than the untrained one at any weight.

The larger gap concerns the reward itself. None of the four measures was rewarded, and the rewarded scores of the untrained model at higher guidance weights are not published. The training may have raised these scores further than guidance can. The comparison therefore says that, for B at 256 pixels, the training shows no advantage over stronger guidance on the four measures of ImageNet. It does not say that training and guidance do the same. For prompts in place of classes, AR-GRPO reports gains on scores that were not rewarded, such as ImageReward, a model of preference, from −1.78 to −0.71 [Yuan et al. 2025, Table 4]. On GenEval, the test of prompts from Lecture 1, the gain was small, from 0.306 to 0.324 [Yuan et al. 2025, Table 3]. A comparison with stronger guidance is missing for the prompts too.

The study also shows a loss that the reward hid. The authors used an early state of the training, after 100 updates for classes and 300 for prompts, because the images became worse later while the reward kept rising [Yuan et al. 2025, Section 4.3 Ablation Study]. Without a KL penalty, recall fell to 0.32 and the FID rose to 7.83 [Yuan et al. 2025, Table 5]. The moment to stop was found with measures that were not part of the reward.

**To remember.** Do not compare a trained generator with one point of the untrained one. Compare the two curves over the guidance weights, also for the rewarded scores. Every point on the untrained curve is available without training.

## 3. A reward for a set of images

**In short.** No score of a single image can see that all images of a model look alike. A reward can be given to a whole set instead, and each image then receives the difference that it makes to the set. Baran and colleagues trained LlamaGen in this way. With guidance, the distance to real images fell for all three sizes, and variety stayed equal in two of them. The method needs real images as a reference, and the FID, which improved, was itself a part of the reward.

### What one image adds

Lecture 1 described trainings after which all images for a prompt looked alike (see Lecture 1 §6). Every one of these images can have a perfect score. Variety is a property of the set, and a reward that is computed for each image alone cannot contain it [Miao et al. 2024, 4.1. Diversity Reward].

The remedy is simple. Score the whole set. Then remove one image, score the rest, and compare. If the set becomes worse without the image, the image was useful and receives a positive reward. If the set becomes better, the reward is negative. This is called leaving one out.

Suppose that the owner of the shop wants small and large letters equally often. Among five right signs, four have large letters and one has small letters. We measure the fault of the set by the squared distance between the share of large letters and one half. If one large sign is left out, the set becomes better, and the sign receives −0.03. If the small sign is left out, the set becomes much worse, and the sign receives +0.16. The reading program of Lecture 1 orders the same signs the other way round. It gives 0.8 to a large sign and only 0.6 to a small one.

> **Calculation.** Reward by leaving one image out: All five signs: share of large letters 4/5 = 0.80, distance (0.80 − 0.50)² = 0.09; Without one large sign: 3/4 = 0.75, distance 0.0625, reward 0.0625 − 0.09 = −0.03; Without the small sign: 4/4 = 1.00, distance 0.25, reward 0.25 − 0.09 = +0.16; If all five signs are large: distance 0.25 with and without any one of them, reward 0.25 − 0.25 = 0

The calculation also shows a property that needs care. The reward of a sign depends on the others in its set. If the training goes on until small signs are too common, they receive the negative values. Such a reward pulls towards a balance and has no best single image. It also has a blind spot. If all five signs are large, the set is equally one-sided without any one of them, and each receives 0. A generator that has lost its variety completely learns nothing from this reward. The reward can favour variety only while some is left.

### A training with LlamaGen

Baran and colleagues (Baran et al. 2026) used this idea with FID as the score of the set. For each image, the FID is computed with and without it, and the reward is positive only if the FID becomes worse without the image [Baran et al. 2026, Section 3.2 Instance-level and Distribution-level Rewards]. One group of images is far too small for an FID. The authors therefore keep a running average over the images of many updates [Baran et al. 2026, Section 3.2 Instance-level and Distribution-level Rewards] and ask what each new image changes in it. Two scores of single images are added with equal weight, the fit to the class and a score of human preference.

| Generator, guidance weight 1.5 | FID (lower is better) | Inception Score | Precision | Recall |
|:-------------------------------|----------------------:|----------------:|----------:|-------:|
| B, untrained                   |                  7.06 |           119.5 |      0.74 |   0.61 |
| B, trained                     |                  6.31 |           163.4 |      0.82 |   0.54 |
| L, untrained                   |                  4.64 |           196.8 |      0.78 |   0.63 |
| L, trained                     |                  3.83 |           215.9 |      0.79 |   0.63 |
| XL, untrained                  |                  3.96 |           187.8 |      0.74 |   0.67 |
| XL, trained                    |                  3.82 |           195.6 |      0.77 |   0.67 |

The FID fell for all three sizes, and recall stayed the same for the two larger ones [Baran et al. 2026, Table 1]. For the smallest generator recall fell from 0.61 to 0.54, as with AR-GRPO. The authors also repeated AR-GRPO in their own system, without the FID and without an entropy term, which holds the draws of the tokens varied [Baran et al. 2026, Section 4 Experiments]. On generator L, the result was an FID of 6.37 and a recall of 0.56 [Baran et al. 2026, Table 4], worse than before the training. The two parts together make the difference.

The gain depends on the weights of both terms being chosen well. With the FID reward and without the entropy term, the FID was 4.96 [Baran et al. 2026, Table 11], so the set reward probably matters more. This value is, however, worse than the 4.64 before the training. With a weaker KL penalty the FID was 4.86 [Baran et al. 2026, Table 11], which is worse as well.

Three remarks belong to this result.

- **The FID was rewarded.** Its fall shows first of all that the training works. The Inception Score, precision, and recall were not rewarded. The Inception Score rose for all three sizes, most for B. Precision and recall are close relatives of the FID, because they too compare features of generated and real images. A test of another kind is the judgement of people. They compared images of generator L before and after training. With guidance, they found the trained model more realistic in 117 cases and the untrained one in 102, which is within chance, and a better match to real reference images in 135 cases compared with 94, which is not [Baran et al. 2026, Section 4 Experiments].
- **A free alternative was not tested.** Part of the gain may be available from a small step in guidance. The untrained model is shown at a guidance weight of 1.5 only. In the paper on LlamaGen, whose evaluation differs slightly, generator L improves from an FID of 4.08 at 1.5 [Sun et al. 2024, Table 8] to 3.81 at 1.75 [Sun et al. 2024, Table 8]. For generator B, the same small step lowers it from 8.74 to 6.12 [Sun et al. 2024, Table 8], which is more than the training achieved. The recall falls slightly on this way. In the training it stayed equal for L and fell for B.
- **The cost is moderate.** A training took 10 to 14 hours on four processors [Baran et al. 2026, Section 4 Experiments]. Each result stands for one training.

### Training in place of guidance

The same study trained and tested without guidance, where the untrained models are much weaker. Generator L went from an FID of 10.24 to 5.12, and recall rose from 0.48 to 0.63 [Baran et al. 2026, Table 2]. People preferred the trained model 318 to 149 for realism [Baran et al. 2026, Table 3]. For the largest generator recall fell from 0.74 to 0.68 [Baran et al. 2026, Table 2].

These gains look far larger than those with guidance. They should be read next to what guidance alone achieves. The untrained model with a weight of 1.5 has an FID of 4.64, still slightly better than the 5.12 of the trained one without guidance. By the FID, which was rewarded, the training thus reaches most of what guidance reaches. By the Inception Score, which was not, it reaches about half: the training adds 61 points [Baran et al. 2026, Table 2], and guidance adds 114.

A second rewarded score can be compared as well, CLIPScore, which measures the fit of image and class. For generator L it rose from 0.220 to 0.233 by training [Baran et al. 2026, Table 2] and to 0.235 by guidance [Baran et al. 2026, Table 1]. For generator B, training did better, with 0.230 [Baran et al. 2026, Table 2] compared with 0.226 by guidance [Baran et al. 2026, Table 1]. In this score, and against a guidance weight of 1.5, the stronger of the two thus depends on the generator.

Training and guidance change these measures in the same direction. This is a similarity of the results and does not show that the cause is the same. The authors take the opposite view. They conclude from their tests with and without guidance that the improvements come from “refining the underlying AR policy rather than amplifying conditioning signals” [Baran et al. 2026, Section 5 Conclusion], where AR stands for autoregressive. The published measures cannot decide between the two readings. In practice, the training has a value either way. Guidance runs the network twice for each token and the trained model only once, so an image costs about half.

### Choosing in place of training

The reward for a set can also be used without any training. From ten images, for example, one keeps the five that vary most [Miao et al. 2024, 5.1. Diversity Reward Evaluation]. The choice of the most varied subset is a simple alternative that every such study should test.

An earlier study of set rewards, described in the first box below, trained a diffusion model with such a reward. It shows once more why the guidance weight has to be equal in a comparison. Most of the variety that the training gave to a strongly guided model could also be had by lowering the guidance weight. At equal weights, however, the trained model was ahead, with a higher recall [Miao et al. 2024, 5.1. Diversity Reward Evaluation] at nearly the same precision.

**To remember.** If variety matters, measure it, because no score of a single image contains it. Test a lower guidance weight and a stronger KL penalty first, and then a reward for the set. Such a reward needs a reference that says which variety is wanted. A model pulled towards a small set of images learns the gaps of this set as well.

An earlier training with a set reward

Miao and colleagues (Miao et al. 2024) had rewarded sets before, for a diffusion model of ImageNet classes. They compared five generated images [Miao et al. 2024, Section 5.4.1 Choice of M] at a time with about 50 real ones [Miao et al. 2024, Section 4.1.2 Selection of Reference Images] of the class. Recall rose from 36% [Miao et al. 2024, 5.1. Diversity Reward Evaluation] to 48% [Miao et al. 2024, 5.1. Diversity Reward Evaluation], while precision stayed at 83%.

These values hold for the first 100 classes [Miao et al. 2024, 5.2. Diverse Class-Conditional Image Generation] and a high guidance weight of 4. The untrained model at a weight of 2 already has a recall of 46%, with a precision of 79% and a better FID [Miao et al. 2024, 5.1. Diversity Reward Evaluation] than the trained one at 4.

If both use a weight of 2, however, the trained model is ahead, with a recall of 49% [Miao et al. 2024, 5.1. Diversity Reward Evaluation]. The precision is nearly equal, with 79%, so at this weight the training added variety at almost no cost in precision. Guidance alone reaches such a recall only at the price of precision. Untrained and at a weight of 1, the model has a recall of 55% and a precision of 74% [Miao et al. 2024, 5.1. Diversity Reward Evaluation]. The trained model is ahead here too, with 60% and 75% [Miao et al. 2024, 5.1. Diversity Reward Evaluation]. This study guides with a separate classifier [Miao et al. 2024, 5.2. Diverse Class-Conditional Image Generation], so its weight of 1 still contains guidance, unlike the weight of 1 in Lecture 1.

The same reward can also be used without any training. From ten images, one keeps the five that vary most [Miao et al. 2024, 5.1. Diversity Reward Evaluation]. The paper prints the same recall and precision [Miao et al. 2024, 5.1. Diversity Reward Evaluation] for this choice as for the training. Two different experiments seldom agree to four digits, so one of the two entries may be a mistake of printing, and we do not compare them.

**To remember.** Compare a training for variety with the untrained model at the same guidance weight, and with a choice of the most varied images.

Parts of the reward, tested one at a time

Baran and colleagues trained generator L with parts of their reward.

- **Only the set reward.** With FID as the only reward, the result was an FID of 4.07, and 3.97 without a KL penalty [Baran et al. 2026, Table 9], compared with 4.64 for the untrained model. The Inception Score fell from 196.8 to 183.9 and 188.1. This is one of the few trainings of image generators in which neither the condition nor the reward contains language.
- **Without a KL penalty.** For the complete reward, removing the penalty raised the Inception Score to 343 and the FID to 10.1 [Baran et al. 2026, Table 11]. The images became easy to classify and unlike real ones. For the FID reward alone, the penalty brought no further improvement [Baran et al. 2026, Section 4 Experiments]. The authors suppose that the reward itself holds the model near the real images.
- **More ordinary training.** With 5,000 further updates on real images the FID reached 4.54, compared with 3.83 after 600 updates with rewards [Baran et al. 2026, Table 13]. The costs of the two were not equal, and the table does not state them.

**To remember.** A reward that compares with real images can act as a penalty of its own. For other rewards, test the training with and without one.

## 4. Masked generators

**In short.** A masked generator starts with an empty grid, fills all blanks at once, keeps the entries of which it is most certain, and repeats this for a few rounds. The probability of a round contains two things: which tokens were drawn, and why these places were kept. For the sign with two tokens both can be calculated by hand. In the first training of such a generator, both the complete probability and a shorter approximation of it worked. Of two ways to make the training cheaper, one lost most of the gain and the other about a third.

### Filling blanks in rounds

Writing one token after another is slow. A masked generator starts from a grid of blanks and draws a token for every blank at once. It keeps the most probable draws, erases the others, and fills these again in the next round [Chang et al. 2022, Section 3.2 Iterative Decoding]. The original generator uses eight rounds [Chang et al. 2022, Section 3.2 Iterative Decoding] for an image of 256 × 256 pixels and twelve [Chang et al. 2022, Table 1] for one of 512 × 512. The probability of a drawn token serves as its confidence.

The order of the tokens is no longer fixed. It results from the draws, and so it is a random choice of the generator, like the tokens themselves.

The sign has two blanks, size and spelling. In the first round, the network fills both without knowing the other: small with 0.60, large with 0.35, filling with 0.05, and right with 0.30, misspelled with 0.70. It keeps the entry with the higher probability. Suppose that it draws “large” and “right”. Large has 0.35 and right has 0.30, so the size is kept, and the spelling is erased. In the second round the network knows that the letters are large, and draws “right” with 0.4.

All cases of the first round can be listed:

| Entry kept in the first round | Probability         |
|:------------------------------|:--------------------|
| the size “small”              | 0.60 × 0.30 = 0.180 |
| the size “large”              | 0.35 × 0.30 = 0.105 |
| “right”                       | 0.30 × 0.05 = 0.015 |
| “misspelled”                  | 0.70 × 1 = 0.700    |

Each product contains the probability of the kept entry and, as a second factor, the probability that the other entry was drawn with a lower confidence. For the size “large” this second factor is 0.30, because only “right” is less probable than 0.35.

> **Calculation.** Probability of keeping the word “large” in the first round: Drawn size is large: 0.35; Large is kept only if the drawn spelling is less probable than 0.35, thus if it is right: 0.30; Probability of the round: 0.35 × 0.30 = 0.105

### A side effect of keeping the most certain entry

Completing the calculation gives a surprise. If the order were fixed, with either token first, 30% of the signs would be right, as before. With the rule above, it is only 9%. “Misspelled” is the most probable single entry. The rule keeps it whenever it is drawn, and the sign is lost.

> **Calculation.** Share of right signs if the more probable entry is kept: First round keeps small, large, right, or misspelled with 0.18, 0.105, 0.015, and 0.70; Right in the end: 0.18 × 0.2 + 0.105 × 0.4 + 0.015 × 1 + 0.70 × 0 = 0.093

The network of the example knows the shares perfectly, and still the rule of keeping favours what is common. Real generators soften this. MaskGIT, which introduced the method, chooses the kept places partly at random, to encourage variety [Chang et al. 2022, Section 3.2 Iterative Decoding]. The example has only two tokens and shows the direction of the effect. It says nothing about its size in a real generator.

### The probability of a round

A training with rewards needs the ratio of the new to the old probability of each round. The table above shows the complete answer. For one round, with $K$ for the places that were kept, $E$ for those that were erased, and $q_{\min}$ for the lowest confidence among the kept ones, Mask-GRPO writes the probability of the kept draws times the probability that every erased place had drawn something less certain [Luo et al. 2025a, Section 3.2 Two Candidate Definitions of Transition Probability]:

$$
\pi_\theta(\text{round}) = \prod_{i \in K} \pi_\theta(x_i) \;\cdot\; \prod_{j \in E} \; \sum_{k:\, \pi_\theta(x_j = k) < q_{\min}} \pi_\theta(x_j = k).
$$

A shorter version uses only the first product, the kept draws [Luo et al. 2025a, Section 3.2 Two Candidate Definitions of Transition Probability]. It ignores that the choice of the places depends on the network as well.

Suppose that an update raises the probability of “right” in the first round from 0.30 to 0.33 and leaves the size alone. The round “large is kept” becomes 10% more probable, because the erased entry must have been “right”. The shorter version sees no change at all.

> **Calculation.** Ratio of the round “large is kept” after an update: The probability of the right spelling rises from 0.30 to 0.33, that of large letters stays 0.35; Complete probability: (0.35 × 0.33)/(0.35 × 0.30) = 1.10; Kept entry alone: 0.35/0.35 = 1

The authors first tried the rule for ordinary token generators, the product over every token that was drawn, and found it unsatisfactory [Luo et al. 2025a, Section 3.1 Unmasking as a Multi-Step Markov Decision-Making]. It also rewards or punishes draws that were erased and never appeared in the image. This is not wrong on average, because the erased draws helped to decide which places were kept, but it adds noise.

The complete and the shorter version both worked, and the complete one learned faster [Luo et al. 2025a, Section 4.2 Main Results]. The main results of Mask-GRPO use the complete one [Luo et al. 2025a, Section 3.3 Enhancing Strategies]. The shorter version has less to calculate, but it is more than a change of notation, because it changes the average update.

Let the reward be 1 for a right sign and 0 for a misspelled one, and train only the spelling in the first round. The product over both draws and the complete probability push towards “right” with the same average strength. With the kept entry alone, and the average reward as the comparison, the push is less than half as strong. The part that is missing comes from the rounds in which the size was kept because “right” had been drawn beside it.

> **Calculation.** Average update of the spelling in the first round: Reward 1 if the finished sign is right and 0 if not, minus the average 0.093. The second round is not trained; Slope for the logit of “right”, product over both drawn entries: 0.065, complete probability: 0.065; Kept entry alone: 0.029, thus 45% of it

**Figure 2.** The first round for the sign with two blanks. The probabilities of all six pairs of draws are shown, coloured by the entry that is kept. With the values of the untrained model, “misspelled” is kept in 70% of the rounds, and 9% of the finished signs are right. *Try:* raise the share of right signs to 60% and see which entry is now kept in place of “small”. *Simplified:* the sign has two tokens, the more probable entry is always kept, and the network knows the shares of the made-up sign exactly.

### The first training of a masked generator

Show-o is a masked generator with about 1.3 billion parameters [Luo et al. 2025a, Section 3.3 Enhancing Strategies]. Mask-GRPO trained it with CLIP as the reward [Luo et al. 2025a, Section 4.1 Experiment Setup], a network that measures how well an image and a text fit together. GenEval, which was not rewarded, rose from 0.53 to 0.73. A KL penalty lowered this to 0.62. Without a rule that redraws groups with nearly equal rewards it was 0.60 [Luo et al. 2025a, Table 3]. The FID on photographs with captions, not rewarded either, improved slightly, from 9.24 to 8.32 [Luo et al. 2025a, Table 2]. Two cautions apply.

- **The starting value is uncertain.** Other papers list 0.68 for the same generator [Zhang et al. 2025c, Table 1], among them the latest version of the paper on Show-o itself [Xie et al. 2024, Table 3]. The value 0.53 also stands in the paper on Janus-Pro [Chen et al. 2025b, Table 4]. The two values probably belong to different versions of Show-o, and Mask-GRPO does not say which one it trained. If its untrained model had 0.68, the gain is 0.05 and not 0.20.
- **The savings cost a part of the gain.** A training needs many rounds for each image. Training on only some of the rounds, and generating with fewer rounds, gave 0.56 and 0.66 [Luo et al. 2025a, Table 3] in place of 0.73. The first way loses nearly everything. The second keeps about two thirds of the gain and needs only a third to a quarter of the computing [Luo et al. 2025a, Section 4.3 Ablation Studies].

**To remember.** Before a policy gradient is applied to a new kind of generator, list every random choice that shapes the output. Each of them belongs to the probability, or has to be left out for a stated reason.

Selected rounds, a random order, and layouts

**Selected rounds.** MaskFocus trains only on the rounds that change the image most, six of 64 [Zhang et al. 2025c, Section 6.1 Experimental Setup]. Its GenEval score rose from 0.54 to 0.76, compared with 0.73 for MaskGRPO [Zhang et al. 2025c, Table 1] on the same masked generator, Meissonic. MaskGRPO is not the Mask-GRPO described above, although the names are nearly equal. It trains on the rounds in which many places are still blank [Zhang et al. 2025c, Section 1 Introduction]. For MaskFocus, GenEval was a part of the reward [Zhang et al. 2025c, Section 6.1 Experimental Setup]. When the rounds were not chosen in this way, the score was 0.72 [Zhang et al. 2025c, Table 3]. Each number stands for one training.

**A random order.** StructMAR fills the blanks in an order that is drawn independently of the network and therefore does not enter the ratio [Cao and Zhang 2026 (StructMAR), A.6.3. LOG-PROBABILITY logπθ(τ) IN MAR]. This is the second way out of the difficulty: a choice that does not depend on the weights cancels in the ratio of new to old. It draws images from a plan of boxes, and an object detector gives the reward [Cao and Zhang 2026 (StructMAR), A.6.1. REWARD DEFINITION]. The training raised the detection score from 52.4 [Cao and Zhang 2026 (StructMAR), 4.3. Robustness and Efficiency on COCO-MIG] to 57.2 [Cao and Zhang 2026 (StructMAR), 4.3. Robustness and Efficiency on COCO-MIG]. The plain generator had 15.2 [Cao and Zhang 2026 (StructMAR), 4.3. Robustness and Efficiency on COCO-MIG], so most of the progress came from the new construction and not from the training with rewards. The authors tried to avoid rewarding the same detector that is used for the evaluation [Cao and Zhang 2026 (StructMAR), 3.5. Optimization via Group Relative Policy Optimization (GRPO)].

**To remember.** A random choice that does not depend on the trained weights can be ignored in the ratio. Leaving out a choice that depends on them is an approximation, which has to be tested.

## 5. Credit for tokens

**In short.** One score is shared by hundreds of tokens, although few of them may have decided the result. Several methods give more weight to the tokens that seem to matter. In the studies that state both values, they gain 0.01 to 0.03 on GenEval over the plain method, and the smaller of these gains lie within chance. For a generator that draws an image from coarse to fine, one study trains the coarse part separately and more often.

### One score for all tokens

In §1, all 256 tokens of an image receive the same advantage. If a sign is misspelled, the tokens of the wall behind it are made less probable together with those of the letters. On average over many images this does no harm, because the wall occurs behind right and misspelled signs alike. It adds noise, and noise costs images. Lecture 2 treats the same problem for the steps of a diffusion model (see Lecture 2 §1).

The methods of this section change only the weight of each token in the update. They differ in the question that they ask to find the important ones.

### Early, structural, and distinctive tokens

Zhang and colleagues select at most 30% of the tokens [Zhang et al. 2025b, Abstract] by three signs. A token counts if it is one of the first, because all later ones depend on it [Zhang et al. 2025b, Abstract]. It counts if it lies where the uncertainty of the generator changes from one place to the next, as at the edge of the sign against the wall, which often marks the structure of the image [Zhang et al. 2025b, Abstract]. And it counts if the images of the group differ at its place [Zhang et al. 2025b, Abstract]. The method was tested on Janus-Pro, a token generator for prompts that can also read images. Trained on GenEval, the plain method and the selection gave:

| Generator                       | Untrained | Plain group comparison | Selected tokens |
|:--------------------------------|----------:|-----------------------:|----------------:|
| Janus-Pro, 1 billion parameters |      0.73 |                   0.84 |            0.85 |
| Janus-Pro, 7 billion parameters |      0.80 |                   0.87 |            0.90 |

The table shows one training for each value [Zhang et al. 2025b, Table 1]. The test has 553 prompts with four images each [Ghosh et al. 2023, Section 5.1 Experiments]. If all these images are treated as independent, a difference between two scores has a standard error of about 0.011. It can be slightly smaller, because both methods answer the same prompts. The gain of 0.01 is therefore within chance, and that of 0.03 is above it. Repeated trainings would add their own spread, which is not reported.

> **Calculation.** Uncertainty of a GenEval score of 0.85: Images of the test: 553 prompts × 4 = 2,212; Standard error of one score, if all images are independent: square root of (0.85 × 0.15/2,212) = 0.008; Standard error of the difference of two such scores: 1.41 × 0.008 = 0.011

The column “Selected tokens” also contains a second change, a weight for each selected token that varies during the training. Without it, the smaller generator reached 0.83 [Zhang et al. 2025b, Table 3], no more than the plain method.

On another test of prompts, which was not rewarded, the larger generator gained more over the plain method, for shapes from 0.40 [Zhang et al. 2025b, Table 2] to 0.52 [Zhang et al. 2025b, Table 2].

A second experiment is more instructive than the gain. Training on the selected 30% alone was about as good as training on all tokens, and training on the other 70% was worse [Zhang et al. 2025b, Section 6.3 Ablation Study]. The learning signal is concentrated in few tokens.

### Other ways to find the important tokens

Other studies ask other questions about the tokens. Three ideas return in them, and the two boxes below describe the methods.

- **Dependence on the prompt.** The generator is asked with and without the prompt, as for guidance. A token for which the two answers differ strongly receives more weight. This works only if the reward depends on the prompt [Li et al. 2026b, Appendix 5, ¶1].
- **Similarity between tokens.** Tokens that look alike in good and in poor images of a group receive less weight, and nearly equal entries of the codebook share their credit.
- **Position in the order of the drawing.** Some generators draw an image several times, from a coarse grid to a fine one. The coarse grids hold few tokens and settle what is in the picture. One study trains them separately, three times as often as the fine one [Sun et al. 2026a, Section 4.1 Experimental Setup].

**To remember.** A better distribution of the credit saves images when the score depends on few tokens. Before adding such a method, repeat the plain training with several random starts. A gain that is no larger than the spread between them means nothing.

Weights from the prompt and from similar tokens

**The prompt as a guide.** Li and colleagues (Li et al. 2026b) find the important tokens with a means that this lecture has already introduced. At each place, the generator is asked with and without the prompt, as for guidance. Where the two answers differ strongly, the token depends on the prompt. The size of the difference, as a rank from 0 to 1 within the image [Li et al. 2026b, §3.2, ¶2], becomes the weight. On Janus-Pro with 7 billion parameters, GenEval reached 0.89, with a gain of 0.09 over the untrained model. Counting rose from 0.56 to 0.84 [Li et al. 2026b, §4.1, ¶2]. GenEval was the reward. The authors report that the plain method is worse, and in the text available to us the number for it is missing. The exact rule matters: with other ways of turning the difference into a weight, the score was 0.85 or 0.86 [Li et al. 2026b, Table 3 (§4)]. They also name a limit. The method works only if the reward depends on the prompt [Li et al. 2026b, Appendix 5, ¶1]. We conclude that a reward for beauty in general would gain nothing from it.

**Similar images in a group.** If two images of a group agree in a region and receive opposite advantages, their updates cancel there and add noise. STAGE lowers the weight of tokens that resemble those of images with the opposite advantage [Ma et al. 2025b, Section 3.2 Advantage & KL Reweight], and adds a reward that holds the uncertainty of the generator near its first value. On Janus-Pro with 7 billion parameters, GenEval was 0.78 before training, 0.86 with the plain method, 0.88 at the end of the training, and 0.89 at its best moment [Ma et al. 2025b, Table 1]. The best moment was chosen by the same test. With the reward for GenEval, a preference score that was not rewarded fell from 0.76 to 0.67 with the plain method and rose to 0.80 with the new one [Ma et al. 2025b, Table 4]. This second difference may matter more than the first.

**Similar entries of the codebook.** Several entries of the codebook decode to nearly the same patch, and an update raises only the one that was drawn. GR-GRPO passes a part of the credit of successful tokens on to their neighbours [Zhang et al. 2026 (GR-GRPO), Section 3.4 Auxiliary Objective and Confidence-Adaptive Gating]. Passing on the blame of failed tokens as well made the results worse [Zhang et al. 2026 (GR-GRPO), Section 3.3 Structure-Aware Positive Evidence: From Observed IDs to Graph-Diffused Targets]. On Janus-Pro with 1 billion parameters and with groups of eight images, GenEval was 0.86, compared with 0.84 for the plain method. The plain method needed groups of 32 for the same value, and 3.3 times as much time for generating images [Zhang et al. 2026 (GR-GRPO), Section 1 Introduction]. The saving is the main result, because the drawing of images dominates the cost.

**To remember.** Compare methods for credit at equal numbers of generated images. A larger group is the simplest competitor.

From coarse to fine

Besides the generators of §1 and §4, a third kind draws the image several times, as a series of grids that become finer [Sun et al. 2026a, Section 1 Introduction]. In the generator studied by Sun and colleagues, the first grid has one token and the last one 64 × 64 [Sun et al. 2026a, Table 6]. The last grid alone holds 41% of all tokens, and the grids that make up an image of 256 × 256 pixels hold only 9%. If all tokens count alike, the fine grids outweigh the coarse ones, although the coarse ones settle what is in the picture.

> **Calculation.** Tokens of a coarse-to-fine image: Grids up to 8 × 8 (an image of 128 × 128 pixels): 1² + 2² + … + 8² = 204; Grids up to 16 × 16 (256 × 256 pixels): 900. All 18 grids (1,024 × 1,024 pixels): 10,084; Shares: 900/10,084 = 9%, last grid 64²/10,084 = 41%

The authors divide the generation at a middle grid. They complete each half-finished image twice, take the scores of the results as the reward of the coarse part, and train the coarse part three times as often as the fine one [Sun et al. 2026a, Section 4.1 Experimental Setup]. The reward was the reading of text in the image, as for our sign. The share of correct words was 0.55 for the untrained model. After 300 updates it was 0.57 if nearly all grids counted as coarse, and 0.66 to 0.67 if only the grids up to 256 or 128 pixels did [Sun et al. 2026a, Section 4.4 Ablation]. Training the coarse part completely first and the fine part afterwards was no better than changing between them, 0.68 compared with 0.69 [Sun et al. 2026a, Section 4.4 Ablation]. After the complete training it reached 0.78 [Sun et al. 2026a, Table 1]. A score of the fit between image and text, which was not rewarded, rose slightly, from 0.81 to 0.82. These are results of the authors on their own generator, from one training each.

For this example our explanation is the order of decisions. The size and the place of the letters are fixed early, and what is fixed early cannot be repaired later. The study does not separate this from other causes.

**To remember.** If all tokens count alike, the finest grid has the largest part in the update. Count the tokens of each grid before the training.

## 6. Rewards without language

**In short.** A video can be checked without any model of language or taste. One can recover the action from the generated frames and compare it with the command, or reconstruct the room in three dimensions and test whether all views agree. Such rewards improved the property that they measure in nearly all tests told here. How far they carry depends on the errors of the checking network, on the method of training, and on what the check leaves out.

### World models and their users

From here on, the lecture keeps the group comparison and changes the checker. Its examples are videos, because videos contain structure that can be tested: the camera moves, objects stay the same, and an action has a consequence.

World models need such tests most. The authors of one study name three requirements: images of high quality, a scene that stays consistent over a long time, and obedience to the actions [Ye et al. 2025, Section 1 Introduction]. A score of human preference sees the first. It can hardly see the third. People who look at a clip without knowing the command find nothing wrong with a camera that turns the wrong way.

### Recovering the action

RLIR (Ye et al. 2025) turns the problem around. A second network, an inverse dynamics model, looks at a video and names, for each frame, the action that leads to the next one. It may use earlier and later frames for this. For the game Minecraft such a network exists. It names the pressed keys correctly in 90.6% of the cases [Baker et al. 2022, Section 4.1 Performance of the Inverse Dynamics Model]. The world model receives a list of actions and generates the frames, the second network reads the actions from these frames, and the reward is the share of frames in which both agree [Ye et al. 2025, Section 4.1 IDM as Reward Model].

The reader makes mistakes, and its mistakes enter the reward. Take two invented videos with 16 commands each. One follows 13 of them and the other 11. With a perfect reader the rewards are 0.81 and 0.69. A reader that is right in 90.6% of the frames gives them closer together on average, and in 18 of 100 cases the better video does not receive the higher reward. The noise costs training images but does not change the direction, as long as the mistakes are random and equally frequent for all actions. Systematic mistakes are worse. If the reader always takes one unusual movement for “jump”, the world model can learn to produce this movement.

> **Calculation.** Effect of reading errors on the reward: Of 16 actions, one video follows 13 and another 11: true rewards 13/16 = 0.81 and 11/16 = 0.69, difference 0.125; The reader is right in 90.6% of the frames, and otherwise names one of the seven other actions at random: average rewards 0.739 and 0.627, difference 0.112; Over all possible errors: the better video is read as worse in 6% and as equal in 12% of the cases

**Figure 3.** A group of four videos with 16 commands each, which follow 15, 13, 11, and 9 of them. The reward of each is the share of frames in which the reader names the commanded action. A bar shows its average, the black line the usual spread (one standard deviation to each side), and the ochre mark the true share. With a perfect reader the advantages are +1.34, +0.45, −0.45, and −1.34. *Try:* lower the accuracy of the reader and see how the rewards move together. *Simplified:* there are eight actions, and the reader’s mistakes are random. The accuracy of 0.906 is a published value for key presses, used here for every frame.

After the training, the world models followed the actions better. In the table, F1 is a score between 0 and 1 for the agreement of commanded and recovered actions, and FVD is the distance between generated and real videos, the counterpart of FID.

| World model                       | F1, before and after | FVD, before and after (lower is better) |
|:----------------------------------|---------------------:|----------------------------------------:|
| MineWorld, 300 million parameters |         0.70 to 0.77 |                              246 to 231 |
| MineWorld, 700 million            |         0.70 to 0.81 |                              231 to 207 |
| NFD, 310 million                  |         0.69 to 0.76 |                              212 to 195 |
| NFD, 774 million                  |         0.77 to 0.83 |                              184 to 180 |
| *Real videos*                     |               *0.87* |                                         |

The values come from the authors’ table [Ye et al. 2025, Table 1]. MineWorld writes tokens, and NFD is a flow model with a random sampler, so the reward works with both kinds of generator. The quality of the images, which was not rewarded, stayed almost the same. In the same study, a reward of human preference and a comparison with real frames gave no consistent gain [Ye et al. 2025, Table 2].

The row of the real videos is a comparison and no upper limit. They reach only 0.87, because the reader is not perfect. A generated video that shows every action more clearly than a real one could score higher. A score above that of real videos is therefore a warning, and no proof of a better model.

Four limits apply:

- The same reader gave the reward and the score, so a systematic mistake would appear as progress.
- The starting values were taken from the earlier papers and not measured again [Ye et al. 2025, Section 5.1 Setups, ‘Evaluation Protocol’].
- People judged the trained models better as well, but on only ten videos for each kind of model [Ye et al. 2025, Section 5.3 Qualitative Analysis].
- The score itself was compared with the judgement of players on 20 clips, and the correlation was moderate, 0.56 [Guo et al. 2025, Table 3].

### Geometry as a check

If a camera moves through a room, all frames show the same room from different places. Networks now exist that estimate the depth of every pixel and the position of the camera from a video. With them, the room can be reconstructed from some frames and projected into the others. Where the projection and the frame disagree, the video contradicts itself. This disagreement can serve as a reward with a negative sign.

If the movement of the camera was commanded, a second check is possible. One compares the movement of the camera that a geometry network finds in the video with the movement that was commanded [He et al. 2025c, Section 3.1 Problem Definition], in the same way as RLIR compares actions.

Two studies trained with such rewards, one a general video model and the other a world model for robots (see the box below). The geometric error fell in the first study, and the error of the position fell in nearly all tests of the second. Three observations limit these results.

- In the second study, the same network gave the reward and the score, as with RLIR.
- The turning of the camera was rewarded as well, and it improved in only five of the nine tests.
- The authors of the second study report a gradual increase of noise in the images during the training [He et al. 2025c, Appendix C Failure Modes]. The reward for movement does not measure this.

Two studies with geometry as the reward

VGGRPO uses two such rewards for general video models, the agreement of the depths and a smooth movement of the camera [An et al. 2026, Section 3.3 VGGRPO Training]. The geometric error was measured in another way than it was rewarded, by a classical test that needs no learned depth. For a model with 5 billion parameters it fell from 0.142 to 0.093 [An et al. 2026, Table 1]. Training on pairs of videos (see Lecture 1 §8), chosen by a geometric test, was close with 0.098 and 0.101, and on the smaller model one of the two methods with pairs was slightly better, 0.098 compared with 0.102 [An et al. 2026, Table 1]. The larger difference concerns videos with moving objects. There, a learned score of motion quality preferred the videos of VGGRPO to those of the untrained model in 66% [An et al. 2026, Table 1] of the cases. The reward for a smooth camera alone already lowered the geometric error to 0.104 [An et al. 2026, Section 4.2 Main Results]. No people were asked. The authors also tried the reward without training, by following its gradient while the video is generated. This lowered the error only to 0.136 and took 41% more time [An et al. 2026, Section 4.2 Main Results].

The second study, GrndCtrl (He et al. 2025c), trains a world model for robots that drive or walk outdoors. The reward compares the movement of the camera that a geometry network finds in the video with the movement that was commanded [He et al. 2025c, Section 3.1 Problem Definition]. The table shows the error of the position before the training and its change with this reward alone, on three collections of videos and for three kinds of test. The collections differ strongly in the size of the errors, so the rows cannot be compared with each other.

| Videos                          | Scenes and actions seen before | Known scenes, mirrored actions | New scenes and actions |
|:--------------------------------|-------------------------------:|-------------------------------:|-----------------------:|
| Campus, wheeled robot (CODa)    |                     57.8, −20% |                     71.5, −29% |              56.9, −5% |
| Campus, two robots (SCAND)      |                    186.3, −15% |                    315.9, −20% |        117.0, **+12%** |
| City, walking person (CityWalk) |                     11.7, −24% |                 13.1, **−63%** |             20.8, −51% |

The error of the position fell in eight of the nine cases. We calculated the percentages from the table of the authors [He et al. 2025c, Table 1]. The value of 63% is the best of nine. The printed error is the negative of the reward [He et al. 2025c, Section 4.5 Metrics], although the paper gives it in metres, and the reward is made of squared distances [He et al. 2025c, Section 3.2 Verifiable Self-Supervised Rewards, ‘(1) Translation Reward’], so 63% less error means distances that are about 39% shorter.

With the two further rewards of the study, for depth and for quality, the error of the position was lower in all nine cases than with the reward for movement alone, by between 1% and 43%. Compared with the untrained model, it still grew for the new scenes of SCAND. In all these results, the same network gave the reward and the score.

Three other results are less good.

- **With the reward for movement alone, the rotation improved in only five of the nine cases,** although it was rewarded too. For the case with the best position, the error of the rotation rose from 3.27 to 4.42 [He et al. 2025c, Table 1].
- **A few very bad videos decide the averages.** In a further test the untrained model had an average error of 73 with a standard deviation of 244 [He et al. 2025c, Table 2]. There, for scenes and actions seen before, 100 updates, the number behind the table above, left the average at 72, and 200 updates lowered it to 18 [He et al. 2025c, Table 2].
- **The images became noisier,** which the reward for movement does not measure. The authors report a gradual increase of noise in the images during the training [He et al. 2025c, Appendix C Failure Modes].

**To remember.** Look at the spread of the errors and at the images, and not only at the average of the rewarded error. A few very bad videos can decide an average.

### The method of training counts as well

A reward alone does not determine the result. In one study, a world model was trained with two methods and the same two rewards, for following camera commands and for beautiful frames. With the training method DiffusionNFT (see Lecture 2 §4), it followed far more commands than before. With DanceGRPO, it followed hardly more than before [Wang et al. 2026g, Table 2], and only the beauty of the frames improved clearly. The authors suppose that the videos of a group, which start from the same noise in their version of DanceGRPO, differ too little in the movement of the camera. A group whose videos all move alike teaches nothing about movement, whatever the reward (see Lecture 1 §7).

**To remember.** Before the training, apply the check to real videos, to real videos with wrong commands, to still videos, and to a group of generated ones. If wrong or still videos score as well as the right ones, the check is not sufficient alone. If the scores within a group hardly differ, the group teaches little.

Further studies of video, world models, and objects in three dimensions

| Study                            | Checked by                                                                | Result, and its other half                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
|:---------------------------------|:--------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| WorldCompass (Wang et al. 2026g) | camera commands and beauty of the frames                                  | It rewarded a world model for following camera commands and for beautiful frames. With the training method DiffusionNFT (see Lecture 2 §4), the share of combined commands that were followed rose, for the larger of two models, from 19.7% to 54.8%. With DanceGRPO and the same two rewards, it was 20.0%, and only the beauty of the frames improved clearly [Wang et al. 2026g, Table 2]. The authors suppose that their version of DanceGRPO, which starts all videos of a group from the same noise, hardly varies the camera [Wang et al. 2026g, Section 4.3 More Discussion, ‘Alternative RL Algorithm’]. |
| RLVR-World (Wu et al. 2025b)     | distance of the generated frames to the real ones                         | The distance fell from 14.8 to 13.4. Drawing again whenever the untrained model repeats itself already gives 14.4 [Wu et al. 2025b, Table 3]. If the best of 100 videos is chosen, the untrained model is better [Wu et al. 2025b, Section 6.3 Model Analysis, ‘Test-time scaling’]                                                                                                                                                                                                                                                                                                                                |
| PAVXploreRL (Wang et al. 2026j)  | prediction of a video network, distance to real frames, technical quality | Distance to real frames 0.133 to 0.127 [Wang et al. 2026j, Table 1]. In a blinded test people preferred the trained model in 69% and the untrained one in 15% of 100 cases [Wang et al. 2026j, Table 4]                                                                                                                                                                                                                                                                                                                                                                                                            |
| GeoFlow (Ackermann et al. 2026)  | agreement of the background with a rigid movement of the camera           | A geometric error fell from 8.2 to 4.6. Rewarding this very error gave only 5.7, and a language model with vision as the judge 7.3 [Ackermann et al. 2026, Table 4]                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| CamVerse (Wang et al. 2025c)     | camera path against the wanted one, piece by piece                        | For videos from text, position error 26% and rotation error 21% lower. For videos from an image, visual quality fell slightly, from 5.02 to 4.87 [Wang et al. 2025c, Section 4.3 Main Results]                                                                                                                                                                                                                                                                                                                                                                                                                     |
| VideoGPA (Du et al. 2026)        | geometry, used to choose pairs of videos                                  | About 2,500 pairs [Du et al. 2026, Section 1 Introduction] suffice. Geometric error 0.584 to 0.548 [Du et al. 2026, Table 1] for videos from text. Still videos were removed [Du et al. 2026, Section 4.1 Experimental Setup, ‘Human-Aligned Video Quality’] before the training and before the test                                                                                                                                                                                                                                                                                                               |
| WAM-RL (Qian et al. 2026)        | reconstruction of real robot videos                                       | The authors report that such rewards often differ little between success and failure [Qian et al. 2026, Section 5 Conclusion]                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| WorldReward (Wang et al. 2026k)  | a language model with vision that compares two videos                     | Better at combined actions than separate rewards, by 1.6 to 2.8 points [Wang et al. 2026k, Section 4.3 Applied to World-Model Post-Training, ‘Quantitative comparison’]                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| DSO (Li et al. 2025e)            | a physics program tests whether a generated object stands                 | Trained on pairs or on single judgements, without a policy gradient. Stable objects rose from 85% to 95% and 99% [Li et al. 2025e, Table 1]. The shapes must be chosen with care: with too long a training on pairs, the objects received a flat base [Li et al. 2025e, Section 4.5 Scaling Behaviors, ‘Scaling with training compute’]                                                                                                                                                                                                                                                                            |
| DHO (Zhou et al. 2026)           | a language model with vision judges objects in three dimensions           | The authors’ method is best in a study with people, and a plain group comparison also improves on the untrained model [Zhou et al. 2026, Table 1]                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |

Each row comes from the authors of the method. Measures in different rows cannot be compared.

**To remember.** A check against real frames works where the future is fixed, as for a robot arm that carries out a given movement. Where many futures are right, it punishes correct videos, and with a squared distance between pixels a blurred average of the futures scores better than a sharp video.

Editing of images

An instruction such as “make the sky stormy” has many correct results, and a part of the check is language by nature. Two studies used a language model with vision [Luo et al. 2025c, Section 5.1 Experimental Setup] as the judge.

EditScore (Luo et al. 2025c) was trained on judgements of a larger model and then rewarded an editing model. On a public test, which is itself scored by such a model, the overall value rose from 6.28 to 6.68. A general model of the same size without this training lowered it to 6.22, and the large model used directly gave 6.73 [Luo et al. 2025c, Table 4]. The authors also report that a judge whose scores spread more is better for the training, even if it agrees with people slightly less often. The evidence is thin, 6.375 compared with 6.292 on one test [Luo et al. 2025c, Table 6], a difference of about 1%.

Edit-R1 (Li et al. 2025f) trains no judge. It asks a language model with vision and reads the probabilities of its answers [Li et al. 2025f, Abstract], which gives finer scores than the answers alone.

A check without language is possible for one half of the task. The part of the image that should not change can be compared with the original directly. We found no study that uses this alone as a reward.

**To remember.** For editing, test two things separately: whether the wanted change is there, and whether the rest has stayed. A judge that gives one number can trade one for the other.

Which trainings contain language

Language can enter at two places, in the wish that the generator receives and in the reward. A reward counts as language here if it uses a network that was trained on text and images together.

| Training                                         | Wish                                     | Reward                                          | Language in the wish | Language in the reward |
|:-------------------------------------------------|:-----------------------------------------|:------------------------------------------------|:---------------------|:-----------------------|
| Flow-GRPO, objects and positions, Lecture 1      | text                                     | object detector and rules                       | yes                  | partly, for colours    |
| Flow-GRPO, reading, Lecture 1                    | text                                     | letters that differ                             | yes                  | only the wanted word   |
| Flow-GRPO on PickScore, DanceGRPO, Lecture 1     | text                                     | models of preference                            | yes                  | yes                    |
| Small files, one of the first studies, Lecture 1 | text                                     | size of the compressed file                     | yes                  | no                     |
| Mask-GRPO                                        | text                                     | fit of image and text                           | yes                  | yes                    |
| GenEval trainings of §5                          | text                                     | object detector and rules                       | yes                  | partly                 |
| VGGRPO, GeoFlow, VideoGPA, CamVerse              | text, for some an image or a camera path | geometry                                        | yes                  | no                     |
| EditScore, Edit-R1                               | image and instruction                    | language model with vision                      | yes                  | yes                    |
| AR-GRPO on classes                               | class                                    | fit to the class, quality, realism              | no                   | yes                    |
| Baran and colleagues, complete reward            | class                                    | FID, fit to the class, preference               | no                   | yes                    |
| Baran and colleagues, FID alone                  | class                                    | FID                                             | no                   | no                     |
| Miao and colleagues, on classes                  | class                                    | distance to a set of real images                | no                   | no                     |
| WorldCompass                                     | scene, text, and actions                 | camera path and preference                      | yes                  | partly                 |
| GrndCtrl, movement alone                         | first frame and actions                  | geometry                                        | no                   | no                     |
| RLIR                                             | frames and actions                       | recovered actions                               | no                   | no                     |
| RLVR-World, video part                           | frames and actions                       | distance to real frames                         | no                   | no                     |
| PAVXploreRL                                      | frames and actions                       | video network, distance to real frames, quality | no                   | no                     |

**To remember.** “Without language” should be stated for the wish and for the reward separately. Both are free of language only in the rows about classes and world models.

## 7. Standing still

**In short.** A video in which nothing moves is perfectly consistent. A reward for consistency therefore pays a model for moving less, unless something in the reward asks for movement. Several studies report this effect, and the amount of movement fell in their videos. A penalty for static videos, a reward for the wanted movement, and a filter are proposed as remedies. A learned score of motion does not reliably show the loss.

### The simplest way to be consistent

The geometric reward of §6 asks whether all frames show the same room. If the camera does not move, all frames are equal and the answer is always yes. Every movement is a risk. The authors of one study, who reward geometry in a similar way, state that this kind of reward favours static frames by its nature [Yin et al. 2026, Section 6.5 Ablation Studies, ‘Regularization in Post-hoc Alignment’].

A small model of our own shows how this follows. Let $m$ be the amount of movement in a video, from 0 to 1, and let the reward for consistency be $1 - 0.6\,m$, highest without movement. The untrained model has $m = 0.6$, and a penalty $\beta\,(m - 0.6)^2$ holds it there. With $\beta = 1$, the best compromise is $m = 0.3$, half of the original movement. With $\beta = 0.2$ it is a still image. The reward has improved in both cases, and nobody asked for a still image.

> **Calculation.** Best amount of motion with a penalty of 1: Change of the reward per unit of motion: −0.6. Change of the penalty: 2 × β × (m − 0.6); Both balance at m = 0.6 − 0.6/(2 × 1) = 0.3; With β = 0.2: 0.6 − 0.6/0.4 = −0.9, so the best possible value is 0

**Figure 4.** The reward for consistency falls with the amount of movement (dashed line). The training looks for the highest point of the solid line, which is this reward minus the penalty for leaving the untrained model. With a penalty weight of 0.2 the highest point lies at no movement. *Try:* raise the weight of the penalty to 1, then add a reward for movement. With a value of 0.6, equal to the slope of the dashed line, the incentive to stand still disappears. *Simplified:* one number stands for the movement of a whole video, all values are invented, and the penalty is a simple square.

### What the studies measured

The usual measure is the dynamic degree, the share of videos with a clear movement, computed from the shift of the pixels between frames (optical flow).

| Study                                                                                      | What was rewarded                  | Movement before and after                                                                                   |
|:-------------------------------------------------------------------------------------------|:-----------------------------------|:------------------------------------------------------------------------------------------------------------|
| VIGOR (Yin et al. 2026), ordinary training on its best videos                              | geometry                           | dynamic degree 27.3 to 15.6 [Yin et al. 2026, Table 2]                                                      |
| VIGOR, followed by training on pairs (see Lecture 1 §8), with a term against static videos | geometry                           | 25.8 [Yin et al. 2026, Table 2]                                                                             |
| VGGRPO (An et al. 2026)                                                                    | geometry and a smooth camera       | dynamic degree 0.42 to 0.40 [An et al. 2026, Table 3]                                                       |
| Two methods with pairs, trained by the authors of VGGRPO                                   | geometry                           | 0.42 to 0.33 and 0.34 [An et al. 2026, Table 3]                                                             |
| GeoFlow (Ackermann et al. 2026)                                                            | rigid background, constant objects | mean shift of the pixels from 6.9 to 2.6 [Ackermann et al. 2026, S4.1 Dynamic Degree and Motion Perception] |
| DanceGRPO, trained by a later group (Guo et al. 2026b)                                     | visual quality alone               | dynamic degree 52.8 to 12.5 [Guo et al. 2026b, Table 2]                                                     |

The last row shows that the effect is not limited to geometry. A model that is rewarded for beautiful frames can also learn that still frames are beautiful (see Lecture 1 §7). The same row holds a warning. While the share of moving videos fell from 53% to 13%, a learned score of motion quality rose from −0.35 to −0.28 [Guo et al. 2026b, Table 2]. Such a score judges how good the movement looks, and few faults are seen in a video that hardly moves. A loss of this size is not necessary. With the method of the later group and the same reward, the dynamic degree fell only to 45.8 [Guo et al. 2026b, Table 2], and the rewarded quality rose more.

Less movement is not always a loss. The authors of one geometric reward point out that their reward removes the trembling of the camera, and this also lowers the measured movement [An et al. 2026, Section 4.3 Additional Studies]. Ordinary training on real videos, without any reward, lowered it as much, to 0.40 [An et al. 2026, Table 3]. The authors of another argue that a part of the original shift consisted of drifting textures and other faults [Ackermann et al. 2026, S4.1 Dynamic Degree and Motion Perception]. In their own test, a language model with vision rated the movement of the trained model slightly higher. Both explanations are plausible. The amount of movement alone cannot decide between them, and a comparison with the movement that the prompt asked for would.

### Remedies

- **Reward the wanted movement.** If the command is known, as in a world model, a still video fails those checks of §6 that compare with the command, wherever movement is commanded. In frames with the command “no action” it is right. If most frames of a test contain no action, a still video receives a high score, so these frames should be counted apart.
- **Subtract what a still video would receive.** The reward compares each video also with the prediction for “no action”. In one study, static copies received a higher reward than real videos in some cases [Wang et al. 2026j, A.6 Reward Function Coefficient Selection] without this term.
- **Filter.** Videos that move too little are excluded from the group before the comparison.
- **A penalty for static videos in the loss.** In the study that tested such a term alone, its effect was small [Yin et al. 2026, Table 3].

The box at the end of this section describes the three studies behind the last three points.

### Useless videos that pass a check

Stillness is one of several ways to satisfy a check without being useful. The table is our own analysis of what each reward calculates. None of the entries was measured on such videos.

| Check                                      | A still video                                                                                              | A blurred or empty video                                          | What stops it                                                                  |
|:-------------------------------------------|:-----------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------|:-------------------------------------------------------------------------------|
| Agreement of the views (geometry)          | passes completely                                                                                          | can pass, because nothing disagrees                               | a reward for the wanted movement, and a score of image quality                 |
| Smooth movement of the camera              | depends on the formula. If the change of the speed is divided by the speed, the value at rest is undefined | can pass                                                          | the same                                                                       |
| Recovered actions                          | passes in frames without a command                                                                         | depends on the reader, whose answer to such frames is unknown     | counting frames with and without a command apart, and a score of image quality |
| Movement of the camera against the command | fails if movement is commanded                                                                             | depends on the network that finds the camera                      | commands with movement, and a score of image quality                           |
| Distance to the real frames                | good if little moves in the real video                                                                     | with a squared distance, a blurred average can beat a sharp video | comparison with a repeated first frame, and a distance that punishes blur      |
| Beauty of single frames                    | can pass, and with DanceGRPO above the movement fell                                                       | should fail                                                       | a measure of the movement                                                      |

A copy of the first frame, repeated to the end, is the still video of a world model. Such useless videos can be made without any training, and the reward can be tested on them beforehand.

**To remember.** Try to satisfy a new reward with the laziest possible output before training on it: a still video, an empty image, or a copy of the input. If this output scores as well as a real one, the training can drift towards it.

Three studies with a remedy against stillness

- **Subtract what a still video would receive.** PAVXploreRL (Wang et al. 2026j) compares each video also with the prediction for “no action”. Without this term, static copies received a higher reward than real videos in some cases [Wang et al. 2026j, A.6 Reward Function Coefficient Selection]. The authors found this before any training, by applying the reward to twelve versions of real videos, still and slowed ones among them.
- **Filter.** PhysForce excludes videos from the group that move too little or too much, or that fail tests of stability and image quality [Xu et al. 2026a, Section 3.3 Physics-aware Reinforcement Learning, ‘Dynamic Gate’]. Without the filter, a score for the correct reaction to a force was 0.62 in place of 0.78 [Xu et al. 2026a, Section 4.4 Ablation Study], and the quality of the images was slightly lower, 63.3 in place of 64.4 [Xu et al. 2026a, Section 4.4 Ablation Study]. The filter was tested as a whole, so the share of the condition on movement is unknown.
- **A penalty for static videos in the loss.** VIGOR (Yin et al. 2026) uses one. The table of the measured movement suggests a large effect, and the authors’ own separate test gives the term only 0.4 to 1.6 points [Yin et al. 2026, Table 3]. Most of the recovery must have another cause, which the study does not isolate.

**To remember.** Test a remedy alone. A comparison of two complete methods does not show which part of them brought the movement back.

## 8. Detection and segmentation

**In short.** Networks that recognise objects are normally trained with a loss that differs from the measure by which they are judged. A reward can follow this measure much more closely, because it needs no gradient. In one study, a simple detector gained 15 points in this way and overtook a more elaborate one of the same size. Where a good supervised loss for the task exists, the studies found small gains or none.

### The wanted measure as reward

A score of an image stands in for something that no training image can show. Recognition is different. The right answer is known for each training image, and supervised training is possible. The difficulty lies in the measure. A detector is judged by its mean average precision (mAP), which counts the objects that were found, the boxes that were invented, and the order of their confidences. Counting has no gradient, so the network is trained with a substitute that has one.

Pinto and colleagues (Pinto et al. 2023) wrote the output of a detector as a row of tokens, four coordinates, a class, and a confidence for each box. The network is then an autoregressive generator as in §1, whose prompt is the image. They trained it in the ordinary way first and then with a reward. For each image, the reward counts the objects that were found, minus 0.3 for each box that repeats an object already found [Pinto et al. 2023, Section 4.2 Object detection]. Two outputs are drawn for each image, and the second serves as the comparison for the first [Pinto et al. 2023, Section 3 Tuning models with rewards]. This is a group of two.

| Task on the COCO images                                | Before | After training with the reward |
|:-------------------------------------------------------|-------:|-------------------------------:|
| Detection, mAP                                         |   39.2 |                           54.3 |
| Detection, share of the objects found (average recall) |   54.4 |                           68.4 |
| Panoptic segmentation, panoptic quality                |   43.1 |                           46.1 |

The two rows for detection are separate trainings. The mAP cannot be calculated for a single image, so its training rewarded the objects found, at several degrees of overlap, and learned the confidences with an ordinary loss [Pinto et al. 2023, Section 4.2 Object detection]. In each training, the wanted measure rose by 14 to 15 points [Pinto et al. 2023, Table 2]. The training for the mAP also raised the share of the objects found, from 54.4 to 67.2 [Pinto et al. 2023, Table 2]. A published detector with the same way of writing boxes, an encoder of the same size, and special additions to its training reaches 47.1 [Pinto et al. 2023, Section 4.2 Object detection]. For segmentation, in which every pixel receives a class and an object, the gain was 3 points. The same model with a higher resolution of the image reaches 45.8 without a reward [Pinto et al. 2023, Table 1], so this gain equals that of more pixels.

The size of the gain tells something about the starting point. The ordinary loss had taught the detector to write likely rows of boxes, and it had stopped too early for a good recall. This is our reading. The authors stress that both stages are needed. The reward training alone would most likely fail, because useful outputs are too rare among random ones [Pinto et al. 2023, Section 3 Tuning models with rewards]. They also warn that a model can exploit the definition of such a reward [Pinto et al. 2023, Section 6 Discussion and Limitations]. The 0.3 for repeated boxes is a defence of this kind. A box on empty background costs nothing in this reward, so a detector that writes boxes everywhere would do well. For the mAP, the learned confidences have to correct this.

### When a reward helps

Compare two situations. In the first, the measure depends on the whole output, as when boxes must not repeat each other. No loss for a single box contains this, and the reward adds something new. In the second, a loss with a gradient already follows the measure closely, as for the class of each pixel. There the reward is a noisier way to the same goal. A study of semantic segmentation reached 58.9 points of overlap with a reward for every pixel, compared with 59.8 for supervised training [Ting et al. 2025, Table 1]. Its more useful result concerns missing labels. With only one score for each whole image it still reached 57.9 [Ting et al. 2025, Table 2], and with a stronger network the distance to supervised training was larger, 62.4 compared with 68.1 [Ting et al. 2025, Table 4].

Rewards for boxes and masks are also used to train large language models that look at images. That work belongs to language models with vision. One study of it finds that settings copied from the training of reasoning do not suit such tasks, which need finer rewards and more varied outputs [Sun et al. 2026b, Abstract].

**To remember.** Use a reward for recognition if the measure depends on the whole output and no supervised loss follows it well, or if only a score and no label is available. If labels and a matching loss exist, improve the supervised training first.

Further uses in recognition

- **Single pixels as agents.** For medical images, PixelDRL-MG lets every pixel decide for itself [PixelDRL-MG (2025), Introduction] and improves the mask in several rounds [PixelDRL-MG (2025), Introduction]. Each round is rewarded by how much closer the mask has come to the right one [PixelDRL-MG (2025), Dynamic iterative update policy]. In a test with five trainings on different parts of the data, the overlap for images of the heart was 0.838 [PixelDRL-MG (2025), Statistical validation], compared with 0.833 [PixelDRL-MG (2025), Statistical validation] for the best ordinary network, and for images of the brain 0.813 [PixelDRL-MG (2025), Statistical validation] compared with 0.795 [PixelDRL-MG (2025), Statistical validation]. The right answer is known for every pixel, so an ordinary loss is available for this task as well.
- **One object after another.** An early study rewards each new object by the increase of the overlap [Araslanov et al. 2019, Section 4 Notation and Definitions]. On the test images its result lay below those of two methods with an ordinary loss, 79.1 compared with 84.2 and 84.9 [Araslanov et al. 2019, Table 3]. On 25 other images, the gain over the same network without a reward was half a point, 80.0 to 80.5 [Araslanov et al. 2019, Table 1].
- **Where to look.** Choosing a part of the image has no gradient [Gupta et al. 2026, Section 3.3 PPO Training with Lagrange Dual], so a reward is a natural tool. SPLIT decides which patches are divided further and keeps the accuracy with 30% fewer tokens [Gupta et al. 2026, Abstract]. For a moving gaze, looking at random places was already good on simple image classes [Prisadnikov et al. 2025, Section 6.2 GRPO policy with multi-zoom patches], which the authors take as a sign that the test was unsuitable. The learned choice was still better, 65% compared with 60% [Prisadnikov et al. 2025, Table 2].
- **Which images to label.** A reward for the gain in mAP can choose the next images for labelling (Liang et al. 2023). The gain after real labelling is too expensive to measure, so another detector estimates it [Liang et al. 2023, III-D Performance-Driven Reward Design].
- **Other outputs.** Pinto and colleagues used the same training for the colouring of images and for captions [Pinto et al. 2023, Abstract]. For colouring, the reward is a measure of colourfulness, and the result shows only that the model obeys the reward.
- **Planning with images.** Visual Planning (Xu et al. 2025b) draws the steps of a path through a maze as images. A program checks each path. Correct paths rose from 11% to 92% in the easiest of three tasks, and to 75% and 76% in the other two [Xu et al. 2025b, Table 10]. The model that answers in words, with which it is compared, is a different one.

**To remember.** A decision without a gradient, such as where to look or which box to keep, is the typical place for a reward in recognition. Always test the random decision first.

## 9. Summary

**In short.** Generators that write tokens in a fixed order have exact probabilities, so the group comparison fits them without added noise. This does not make their rewards better: in the first published training on image classes, stronger guidance of the untrained model did as well for the smallest generator on the measures that were not rewarded. Rewards that check geometry or actions need no language and improved mostly what they check. A check that never asks for movement can teach stillness. In recognition, a reward helps where no supervised loss follows the wanted measure well.

- **Tokens.** If the tokens are written in a fixed order, the probability of an image is the product of their probabilities. For the sign it is 0.35 × 0.4 = 0.14 for a large sign that is spelled right.
- **Guidance first.** For LlamaGen B at 256 pixels, the untrained model at a guidance weight of 2.25 is at least as good on every reported measure as the model trained with AR-GRPO at 2.0. The comparison is ours, across two papers, and concerns measures that were not rewarded. For the rewarded scores it is open.
- **A set as the object of the reward.** Leaving out one image at a time gives each image its share in the score of the set. If all images are alike, each receives 0. With guidance, one study lowered the FID for three sizes of generator, and recall stayed equal for two of them.
- **Masked generators.** The probability of a round contains the choice of the places. Leaving this out changes the average update. It also worked in the one study that compared both, and learned more slowly.
- **Credit for tokens.** Weighting the tokens gained 0.01 to 0.03 on GenEval over the plain method in one study with two sizes of generator. One training each cannot show a difference of 0.01.
- **Checks in place of taste.** Recovered actions and reconstructed geometry improved the obedience and the consistency of videos. The errors of the checking network limit what can be reached, and the same network often gives both the reward and the score.
- **Stillness.** Consistency is easiest without movement. The dynamic degree fell in several studies, and a learned score of motion rose at the same time in one of them.
- **Recognition.** A reward raised the mAP of a simple detector from 39 to 54. For segmentation by pixels it stayed slightly below supervised training.

**The three questions of the series,** answered for this lecture:

|                                        | AR-GRPO on classes                                                                                                           | RLIR on world models                                                                                                     | Pinto and colleagues, detection                                    |
|:---------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------|
| What was rewarded?                     | fit to the class, technical quality, realism                                                                                 | agreement of recovered and commanded actions                                                                             | objects found, minus repeated boxes                                |
| What was lost that nobody rewarded?    | variety, recall 0.46 to 0.40, and closeness to real images, FID 5.46 to 5.91                                                 | nothing in the reported scores. The variety of the videos was not reported                                               | nothing in the reported scores. Other properties were not reported |
| Would a simpler way have done as well? | for B at 256 pixels yes on the four reported measures, with a guidance weight of 2.25. For the rewarded scores it is unknown | not tested. Generating several videos and keeping the one that obeys best is possible here, because the command is known | not by the published detector of the same size, which reaches 47   |

For the sign, both halves of the lecture come together. Its tokens have exact probabilities, and its reading program is a check without taste. Yet the check still prefers letters that fill the picture. An exact probability and a reward that can be checked do not guarantee the right result.

**To remember.** A reward that can be checked is as reliable as the network or program that checks, and it says nothing about other properties. Write down what the check would accept that a person would reject.

## 10. Open questions

- **Training against guidance at equal reward.** For the generators of AR-GRPO, we found no rewarded scores of the untrained model at higher guidance weights, and no values of the trained model between the weights 1 and 2. A curve of reward against recall, once for guidance and once for training, would decide the question of §2.
- **Variety without real images.** The set rewards of §3 need real images as a reference. For a prompt such as “a dog on the moon” there are none. Whether the generator’s own first distribution could serve as the reference is untested in the studies read here.
- **Checks with independent readers.** Reward and evaluation often use the same network. A study that rewards with one geometry or action network and evaluates with another, built differently, would show how much of a gain is real.
- **Movement that was asked for.** No common measure separates wanted movement from trembling and faults. As long as it is missing, a lower dynamic degree can be read in two ways.
- **Use of the world model.** The studies measure obedience and consistency. The purpose is that a robot or a program learns better in the generated world. One of the studies compares success in the generated and the real world for two control programs [Wang et al. 2026j, Section 4.3 VLA Evaluation], and more such tests are needed.
- **Tokens or flow.** The same reward has rarely been used for a token generator and a flow model of equal quality. Whether exact probabilities save images in practice is therefore open.

## 11. Check yourself

**Explain**

1.  Why does a token generator need no random sampler of the kind that Lecture 1 built for flow models?
2.  A set of images is scored as a whole. How does each image receive a reward of its own, and why can its value change although the image stays the same?
3.  In a masked generator, the token that was kept has the same probability before and after an update. Why can the probability of the round have changed all the same?

**Estimate**

4.  Calculate the probability of a small sign that is misspelled, written as two tokens.
5.  The owner wants small and large letters equally often. A set of five right signs contains two large and three small ones. Calculate the reward of a large and of a small sign by leaving one out.
6.  A reader of actions is right in 90.6% of the frames. Which reward does a video receive on average that follows every command? What does this mean for the scores in the table of §6?
7.  In the model of §7, the reward for consistency is $1 - 0.4\,m$, and the penalty weight is 1. Which amount of movement results?

**Diagnose**

8.  A study reports that training raised the Inception Score of a generator and its precision, while recall fell. Name a free change that moves these three measures in the same direction, and the comparison that is missing.
9.  After training with a geometric reward, the geometric error of a video model is half as large, and a learned score of motion quality is higher. What else must be measured?
10. A new method for the credit of tokens reaches 0.86 on GenEval and the plain method 0.85, one training each. What can be concluded?

**Decide**

11. A world model for a warehouse robot shall learn to obey the commands of the driver. Choose a reward, name what it does not see, and say how you would test the reward before the training.
12. A detector finds too few small objects. Labels exist. Would you begin with a reward?
13. You want more variety among images of one product. You have 40 photographs of it. Which reward is possible, and which way without training would you test first?

**Research**

14. The complete probability of a round in §4 can jump. Take the sign and raise the probability of the right spelling slowly from 0.30 to above 0.35, while that of large letters stays at 0.35. What happens to the round in which “large” and “right” are drawn, and what does this mean for the ratio?

Answers

1.  It draws every token at random from probabilities that it calculates anyway. The probability of the image is their product. A flow model has no random step, so noise and a correction must be added first (§1).
2.  The set is scored with and without the image, and the difference is its reward. The difference depends on the other images. An image of a rare kind is worth much, and loses its value when the kind becomes common (§3).
3.  The round also contains the event that the erased places had drawn less certain entries. If the network makes such draws more or less probable, the round changes its probability (§4).
4.  0.60 × (1 − 0.2) = 0.48.
5.  The share of large letters is 2/5 = 0.40, and the distance is 0.10² = 0.01. Without a large sign the share is 1/4, the distance 0.0625, and the reward +0.05. Without a small sign the share is 2/4, the distance 0, and the reward −0.01. The rarer large signs are worth more here.
6.  0.906 on average. Real videos in the table reach an F1 of 0.87, so a model near this value follows the commands about as visibly as real videos do. Scores above it are possible and suspicious: the model may have learned videos that are easy to read, or the mistakes of the reader (§6).
7.  0.6 − 0.4/(2 × 1) = 0.4.
8.  A higher guidance weight does so. The untrained and the trained model have to be shown at several weights, also for the rewarded scores (§2).
9.  The amount of movement, and best its agreement with what the prompt asked for. A still video has a small geometric error, and a learned score may prefer it (§7).
10. Nothing about the method. With 2,212 test images, a difference of 0.01 lies within the error of the test alone, and the spread between trainings comes on top (§5).
11. One possible answer: the agreement of commanded and recovered movement. It does not see whether shelves and boxes keep their shape or whether the images are sharp, and it can learn the reader’s mistakes. Before the training, apply it to real videos, to the same videos with wrong commands, to still videos, and to a group of generated videos, and look at the spread within the group.
12. First improve the supervised training, for example with more small objects or a higher resolution. In the study of §8, a higher resolution brought as much as the reward for segmentation. If the measure remains low because the loss does not follow it, a reward for the objects found is a good second step.
13. A set reward with the 40 photographs as the reference is possible. It also teaches the gaps of these photographs. Without training, generate more images than needed, remove the faulty ones, and keep the most varied subset, or lower the guidance weight (§2, §3).
14. As long as “right” is less probable than “large”, the size is kept, and this round belongs to the state “large is kept”. As soon as “right” passes 0.35, the spelling is kept in place of the size. Under the new network, the old state “large is kept” can then arise only together with “misspelled” if this is less probable than 0.35, which it is not. Its probability falls to zero, and so does the ratio. The formula contains a sum over entries below a limit, and this sum jumps when an entry crosses the limit. A clip does not remove it. A random choice of the places, as in MaskGIT, makes the change gradual.

## 12. Limits of the evidence

**In short.** Nearly all results of this lecture come from the authors of the method, from one training for each value, and from automatic scores. Studies with people exist for two methods in numbers that can be read. The comparison with guidance is our own, across two papers. The calculations with the sign and with the movement of a video are invented cases that explain a mechanism.

- **Different tests.** LlamaGen appears in several studies with slightly different starting values. Numbers from one study should not be compared with those of another, except where a common row agrees, as in §2.
- **Rewarded measures as evidence.** FID in §3, GenEval in §5, F1 in §6, and mAP in §8 were rewarded or nearly so. Their rise shows that the training works. It does not show that the images, videos, or detections are better in other ways.
- **People.** Baran and colleagues report 260 and 570 comparisons for each question, and PAVXploreRL (boxes of §6 and §7) 100 cases with two judges each. The other studies with people are small or reported without numbers.
- **One training each.** The studies of tokens and of video give no spread between trainings. RLVR-World gives a spread between repeated drawings from one trained model, which is another thing.
- **Unequal or unknown cost.** Many studies do not say whether the compared ways cost the same. Where this lecture does not state it, equal cost should not be assumed. The reward training of the detector in §8, for example, comes on top of the ordinary training with which it is compared.
- **Missing comparisons.** The best of several outputs was tested for RLVR-World, a world model in a box of §6, and there it overtook the training at 100 videos. For a check of geometry, choosing the best of ten videos [Yin et al. 2026, Section 6.2 TTS of Bidirectional Video Generation, ‘Evaluation Setups’] was tested without a trained model beside it.
- **Our own examples.** The sign has two tokens. The result that the masked rule leaves only 9% right follows from its values and from the strict rule.

**To remember.** Trust the direction of the results more than their size, and least of all the order of methods that differ by one or two hundredths.

Table of evidence

| Result                                                      | Source                                        | Kind of evidence                                      | Runs and check                                              |
|:------------------------------------------------------------|:----------------------------------------------|:------------------------------------------------------|:------------------------------------------------------------|
| Untrained at guidance 2.25 at least equal to trained at 2.0 | ours, from the papers on LlamaGen and AR-GRPO | comparison across two papers                          | one generator size, one training, common row agrees         |
| FID 4.64 to 3.83 at equal recall                            | Baran and colleagues                          | authors’ own method, FID rewarded                     | one training, comparison by people                          |
| GenEval 0.53 to 0.73 for a masked generator                 | Mask-GRPO                                     | authors’ own method, not rewarded                     | one training, starting value uncertain                      |
| Right signs 30% to 9% with the strict rule                  | ours                                          | calculation                                           | exact, invented values                                      |
| GenEval 0.84 to 0.85 and 0.87 to 0.90 with selected tokens  | Zhang and colleagues, §5                      | authors’ own method, rewarded                         | one training each                                           |
| GenEval 0.89 with weights from the prompt                   | Li and colleagues, box of §5                  | authors’ own method, rewarded                         | one training, value of the plain method missing in our text |
| Correct words 0.55 to 0.78 from coarse to fine              | Sun and colleagues, box of §5                 | authors’ own method and generator, rewarded           | one training                                                |
| F1 0.70 to 0.81 for actions                                 | RLIR                                          | authors’ own method, same reader for reward and score | one training for each size                                  |
| Geometric error 0.142 to 0.093                              | VGGRPO, box of §6                             | authors’ own method, related measure rewarded         | one training                                                |
| Error of the position −63% to +12%                          | GrndCtrl, box of §6, percentages ours         | authors’ own method, rewarded                         | nine cases, one training                                    |
| Followed commands 20% to 55%                                | WorldCompass, table in a box of §6            | authors’ own method, rewarded                         | one training for each method                                |
| Dynamic degree 52.8 to 12.5                                 | a later study of DanceGRPO, §7                | an older method trained by a later group              | one training                                                |
| mAP 39.2 to 54.3                                            | Pinto and colleagues                          | authors’ own method, nearly rewarded                  | one training                                                |
| Recall 36% to 48% at a guidance weight of 4                 | Miao and colleagues, box of §3                | authors’ own method, a reward for the set             | no repeated training reported                               |
| Dynamic degree 27.3 to 15.6                                 | VIGOR, §7                                     | authors’ own method, not rewarded                     | no repeated training reported                               |
| Reaction to a force 0.62 without and 0.78 with the filter   | PhysForce, box of §7                          | authors’ own method                                   | no repeated training reported                               |
| Overlap 58.9 with rewards and 59.8 with supervised training | Ting and colleagues, §8                       | authors’ own method                                   | no repeated training reported                               |

## Further reading

- Yuan et al., *AR-GRPO* (2025): the group comparison for tokens, with an open account of the late decline (Yuan et al. 2025).
- Baran et al. (2026): rewards for a set, with a comparison by people and tests of each part (Baran et al. 2026).
- Luo et al., *Mask-GRPO* (2025): the probability of a round, explained with a small example of four tokens (Luo et al. 2025a).
- Ye et al., *RLIR* (2025): actions recovered from generated videos as a reward (Ye et al. 2025).
- Pinto et al., *Tuning computer vision models with task rewards* (2023): short and clear, and useful beyond generation (Pinto et al. 2023).

## References

- Ackermann et al. 2026. GeoFlow: Enforcing Implicit Geometric Consistency in Video Generation. https://arxiv.org/abs/2605.18365
- An et al. 2026. VGGRPO: Towards World-Consistent Video Generation with 4D Latent Reward. https://arxiv.org/abs/2603.26599
- Araslanov et al. 2019. Actor-Critic Instance Segmentation. https://arxiv.org/abs/1904.05126
- Baker et al. 2022. Video PreTraining (VPT): Learning to Act by Watching Unlabeled Online Videos. https://arxiv.org/abs/2206.11795
- Baran et al. 2026. Policy-based Tuning of Autoregressive Image Models with Instance- and Distribution-Level Rewards. https://arxiv.org/abs/2603.23086
- Cao and Zhang 2026 (StructMAR). StructMAR: Structure-Aware Masked Autoregression for Explicit Layout Alignment in Text-to-Image Generation. https://raw.githubusercontent.com/mlresearch/v306/main/assets/cao26ab/cao26ab.pdf
- Chang et al. 2022. MaskGIT: Masked Generative Image Transformer. https://arxiv.org/abs/2202.04200
- Chen et al. 2025b. Janus-Pro: Unified Multimodal Understanding and Generation with Data and Model Scaling. https://arxiv.org/abs/2501.17811
- Du et al. 2026. VideoGPA: Distilling Geometry Priors for 3D-Consistent Video Generation. https://arxiv.org/abs/2601.23286
- Geng et al. 2025. X-Omni: Reinforcement Learning Makes Discrete Autoregressive Image Generative Models Great Again. https://arxiv.org/abs/2507.22058
- Ghosh et al. 2023. GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment. https://arxiv.org/abs/2310.11513
- Guo et al. 2025. MineWorld: a Real-Time and Open-Source Interactive World Model on Minecraft. https://arxiv.org/abs/2504.08388
- Guo et al. 2026b. LC-GRPO: Bridging Train-Inference Gap for Flow-Based GRPO with Langevin Correction. https://arxiv.org/abs/2608.05600
- Gupta et al. 2026. Learning Hierarchical Patch Splitting Policies for Faster Vision Transformers. https://arxiv.org/abs/2611.05742
- He et al. 2025c. GrndCtrl: Grounding World Models via Self-Supervised Reward Alignment. https://arxiv.org/abs/2512.01952
- Li et al. 2025e. DSO: Aligning 3D Generators with Simulation Feedback for Physical Soundness. https://arxiv.org/abs/2503.22677
- Li et al. 2025f. Uniworld-V2: Reinforce Image Editing with Diffusion Negative-aware Finetuning and MLLM Implicit Feedback. https://arxiv.org/abs/2510.16888
- Li et al. 2026b. Imagination Helps Visual Reasoning, But Not Yet in Latent Space. https://arxiv.org/abs/2602.22766
- Liang et al. 2023. Aligning Data Selection with Performance: Performance-driven Reinforcement Learning for Active Learning in Object Detection. https://arxiv.org/abs/2310.08387
- Liao et al. 2025. VA-$π$: Variational Policy Alignment for Pixel-Aware Autoregressive Generation. https://arxiv.org/abs/2512.19680
- Luo et al. 2025a. Reinforcement Learning Meets Masked Generative Models: Mask-GRPO for Text-to-Image Generation. https://arxiv.org/abs/2510.13418
- Luo et al. 2025c. EditScore: Unlocking Online RL for Image Editing via High-Fidelity Reward Modeling. https://arxiv.org/abs/2509.23909
- Ma et al. 2025b. STAGE: Stable and Generalizable GRPO for Autoregressive Image Generation. https://arxiv.org/abs/2509.25027
- Ma et al. 2026a. MAR-GRPO: Stabilized GRPO for AR-diffusion Hybrid Image Generation. https://arxiv.org/abs/2604.06966
- Miao et al. 2024. Training Diffusion Models Towards Diverse Image Generation with Reinforcement Learning. https://openaccess.thecvf.com/content/CVPR2024/papers/Miao_Training_Diffusion_Models_Towards_Diverse_Image_Generation_with_Reinforcement_Learning_CVPR_2024_paper.pdf
- Pinto et al. 2023. Tuning computer vision models with task rewards. https://arxiv.org/abs/2302.08242
- PixelDRL-MG (2025). Pixel level deep reinforcement learning for accurate and robust medical image segmentation. https://pmc.ncbi.nlm.nih.gov/articles/PMC11894052/
- Prisadnikov et al. 2025. Vision encoders should be image size agnostic and task driven. https://arxiv.org/abs/2508.16317
- Qian et al. 2026. WAM-RL: World-Action Model Reinforcement Learning with Reconstruction Rewards and Online Video SFT. https://arxiv.org/abs/2606.17906
- Sun et al. 2024. Autoregressive Model Beats Diffusion: Llama for Scalable Image Generation. https://arxiv.org/abs/2406.06525
- Sun et al. 2026a. VAR RL Done Right: Tackling Asynchronous Policy Conflicts in Visual Autoregressive Generation. https://arxiv.org/abs/2601.02256
- Sun et al. 2026b. Dr. Seg: Revisiting GRPO Training for Visual Large Language Models through Perception-Oriented Design. https://arxiv.org/abs/2603.00152
- Ting et al. 2025. Semantic segmentation with reward. https://arxiv.org/abs/2505.17905
- Wang et al. 2025c. Taming Camera-Controlled Video Generation with Verifiable Geometry Reward. https://arxiv.org/abs/2512.02870
- Wang et al. 2026g. WorldCompass: Reinforcement Learning for Long-Horizon World Models. https://arxiv.org/abs/2602.09022
- Wang et al. 2026j. PAVXploreRL: Physical-Action-Visual World Model Reinforcement Learning with Action Exploration. https://arxiv.org/abs/2607.16602
- Wang et al. 2026k. WorldReward: Reward Modeling for Camera-Conditioned World Models. https://arxiv.org/abs/2609.03952
- Wu et al. 2025b. RLVR-World: Training World Models with Reinforcement Learning. https://arxiv.org/abs/2505.13934
- Xie et al. 2024. Show-o: One Single Transformer to Unify Multimodal Understanding and Generation. https://arxiv.org/abs/2408.12528
- Xu et al. 2025b. Visual Planning: Let's Think Only with Images. https://arxiv.org/abs/2505.11409
- Xu et al. 2026a. PhysForce: Physics-aware Force Control for Interactive Video World Model. https://arxiv.org/abs/2611.27164
- Ye et al. 2025. Reinforcement Learning with Inverse Rewards for World Model Post-training. https://arxiv.org/abs/2509.23958
- Yin et al. 2026. VIGOR: VIdeo Geometry-Oriented Reward for Temporal Generative Alignment. https://arxiv.org/abs/2603.16271
- Yuan et al. 2025. AR-GRPO: Training Autoregressive Image Generation Models via Reinforcement Learning. https://arxiv.org/abs/2508.06924
- Zhang et al. 2025b. Group Critical-token Policy Optimization for Autoregressive Image Generation. https://arxiv.org/abs/2509.22485
- Zhang et al. 2025c. MaskFocus: Focusing Policy Optimization on Critical Steps for Masked Image Generation. https://arxiv.org/abs/2512.18766
- Zhang et al. 2026 (GR-GRPO). GR-GRPO: Graph-Diffused Credit for Autoregressive Image RL Alignment. https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/6006.pdf
- Zhou et al. 2026. Flow Matching Reinforcement for 3D Mesh Generation via Dynamic Homing Optimization. https://arxiv.org/abs/2610.01233
