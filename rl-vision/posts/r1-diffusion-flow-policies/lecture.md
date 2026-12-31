# Training an image generator with a reward

Source: https://xserban.github.io/folia/rl-vision/posts/r1-diffusion-flow-policies/ · Version 0.19 (2026-12-31) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Liu et al. 2025b, Abstract], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a generator of images or videos can be trained with a score instead of examples, and what such a score does not see. The lecture opens the series. It assumes that you know how a neural network is trained, and it explains reinforcement learning, diffusion and flow models, and guidance where they are first needed.*

## Introduction

An image generator such as Stable Diffusion learns from pairs of images and captions. Its training loss asks it to reproduce the images that it was shown, with all their properties, whether these are wanted or not. For many wishes this is the wrong kind of instruction. A user wants five apples when the prompt says five, a sign that is spelled correctly, or an image that a person prefers to another one. For each of these it is hard to supply the right image and easy to *judge* the image that the generator has made: count the apples, read the sign, or ask.

Such a judgement can be written as a number, a reward. Training on rewards is the subject of reinforcement learning. The model produces several images, each receives a score, and the weights are changed so that images like the better ones become more probable. The right image is never shown.

One published case shows what this can achieve. GenEval is a test of prompts such as “a photo of four clocks”, and an object detector checks each image. After training on this check, the generator Stable Diffusion 3.5 Medium followed 95% of the test prompts instead of 63% [Liu et al. 2025b, Abstract]. The starting value has a condition that the paper does not mention. It apparently includes guidance, a way of strengthening the influence of the prompt while an image is generated. It needs no training, and §3 explains it. In the table of a later study, the same model reaches 24% without guidance and 63% with it [Zheng et al. 2025a, Table 1]. If the starting value is read in this way, more than half of the distance from 24% to 95% was covered by guidance, before the first reward was given.

This pattern returns throughout the series. A reported gain can be read only together with its starting point, with what was not rewarded, and with what a simpler method would have reached.

**Running example.** All four lectures of the series use the same small case, and **it is made up**. A generator has to draw a shop sign with the word OPEN. First it settles the size of the letters, small, large, or so large that they fill the picture, and then the spelling. A program that reads text gives the reward. It reads large letters more reliably, so its score rises with the size of the letters. The judgement of a person is the quality that we really want, and the training never sees it. All values were chosen by us. The example can therefore show how a reward is exploited, and it proves nothing about how often this happens in real generators.

| Sign                                         | Share among the images of the untrained model | Reward from the reading program | Judgement of a person |
|:---------------------------------------------|----------------------------------------------:|--------------------------------:|----------------------:|
| small letters, spelled right                 |                                          0.12 |                             0.6 |                   0.8 |
| large letters, spelled right                 |                                          0.14 |                             0.8 |                   1.0 |
| letters that fill the picture, spelled right |                                          0.04 |                             1.0 |                   0.1 |
| misspelled                                   |                                          0.70 |                               0 |                     0 |

The word is right in 30% of the images, a share that this lecture uses again and again. The untrained model has an average reward of 0.22 and an average judgement of 0.24.

> **Calculation.** Average reward and judgement of the untrained model: Reward: 0.12 × 0.6 + 0.14 × 0.8 + 0.04 × 1.0 + 0.70 × 0 = 0.224; Judgement: 0.12 × 0.8 + 0.14 × 1.0 + 0.04 × 0.1 + 0.70 × 0 = 0.24

**The series.** Its question is what a vision model can learn from a score, and how one can tell that the model became better and not only better at the score. This lecture explains the method, from one group of images to large image and video models. Lecture 2 asks which step of the generation deserves the reward, and how one can learn from finished images alone. Lecture 3 treats generators that write an image as a row of tokens, and rewards that can be checked. Lecture 4 examines exploited rewards and compares the training with simpler ways, such as best of N, which means drawing several images and keeping the one with the highest score.

**Outline.** §1 says when a score is useful, and §2 turns the scores of one group of images into an update and trains the sign. §3 explains how diffusion and flow models generate images and what guidance does. §4 shows why the method needs a generator with random steps, and §5 constructs one for flow models. §6 examines the published run of this introduction, and §7 follows the method to larger models and to video. §8 turns to feedback that contains more, or less, than a score. §9 sorts the rewards by what they can see. You should know how a neural network is trained. No knowledge of reinforcement learning or of image generators is assumed.

**To remember.** Ask three questions about every reported gain. What was rewarded? What was lost that nobody rewarded? Would a simpler way have done as well, such as guidance or the best of several images?

## 1. Scores instead of target images

**In short.** Training on examples needs the right image for each prompt. Training on a score needs only a way to judge an image. This helps when the wanted property is missing from the captions, when no right image is at hand, or when the score is computed by a program without a gradient. The price is that the model learns what the score measures, and nothing else.

In supervised learning, every training example contains the answer. The loss compares the output with it, and the gradient of the loss says in which direction each weight should move. A score contains much less. It says that this image was worth 0.8, and it does not say which pixels were good, or what a better image would look like.

This poorer signal has three uses. The first is a property that the training data do not describe. The size of an image file is a simple example, studied in an early paper: captions rarely mention the size of the file, so it cannot be requested in the prompt [Black et al. 2023, Section 5.1 Compressibility and Incompressibility]. It can, however, be measured for every image. The second use is a task in which many different images are right. A shop sign can be drawn in endless ways, and the check of its spelling accepts all of them, whereas a comparison with one target image would reject most. The third is a judgement that comes from a program or a person. A text reader counts wrong letters, and a detector counts objects. Neither has a useful gradient with respect to the pixels, and the methods of §2 to §7 do not need one [Pinto et al. 2023, Section 3 Tuning models with rewards].

A score also narrows the goal. A well-chosen example image shows all wanted properties at once. A reading program judges the letters and says nothing about the colours, the background, or the legibility for a person at the other side of the street. Whatever the score does not mention is left free to change, and §2 shows on the sign what can follow from this.

**To remember.** Consider a reward when you can judge an output but not supply the right one. If suitable example images exist, training on them states the goal more completely.

## 2. Learning from a group of images

**In short.** The generator draws a group of images for the same prompt. What scores above the average of its group becomes more probable, and what scores below it becomes less probable. Repeated many times, this raises the reward of the made-up sign almost to its maximum. The judgement of a person rises as well at first, and then falls in most runs below the starting value. A sufficiently strong penalty for the distance from the untrained model prevents this and also limits the gain. In this example, choosing the best of eight untrained signs does slightly better than a completed training with any such penalty.

The method can be explained without knowing how a generator works inside. It is sufficient that the generator draws images at random, some kinds more often than others, and that training can change these probabilities. This section trains the sign in this way, first for one update of the weights by hand and then for a thousand updates by computer.

### Policy, reward, and advantage

In reinforcement learning, the model that acts is called the policy. It is a probability distribution over what the model may do, written $\pi_\theta$, where $\theta$ stands for the trainable weights. For our purpose an action is an image $x$, drawn for a prompt $c$, and $\pi_\theta(x\mid c)$ is the probability that the model draws it. The reward $r(x)$ is a number that is known once the image is finished. The aim is a large average reward over the images that the model itself draws.

The average can be raised in one simple way: make images with a high reward more probable. The change is estimated from images that the model has drawn itself, and frequent images appear among them more often than rare ones. To correct for this, the gradient of each probability is divided by the probability. The result is the gradient of the *logarithm* of the probability, and the weights are moved along

$$
\text{advantage of the image} \;\times\; \nabla_\theta \log \pi_\theta(x\mid c).
$$

This is the policy gradient. The second factor is computed by backpropagation through the model, as in ordinary training. The reward enters only as a number that multiplies it, and for this reason it needs no gradient of its own.

The first factor, the advantage, says how much better the image was than expected. A reward of 0.6 means little by itself. It is a good result for a prompt whose images usually score 0.2, and a poor one for a prompt whose images usually score 0.9. The expectation can be taken from a second network, which many methods train for this purpose. A simpler solution comes from the training of language models and is called GRPO, group relative policy optimisation. It saves the second network and takes the mean score of a group as the expectation [Shao et al. 2024, Section 1 Introduction]. The model draws a group of $G$ outputs for the same prompt. The advantage of output $i$ is its reward minus the mean of the group, divided by the standard deviation [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.2 Outcome Supervision RL with GRPO’] of the group:

$$
A_i = \frac{r_i - \operatorname{mean}(r_1,\dots,r_G)}{\operatorname{std}(r_1,\dots,r_G)}.
$$

**To remember.** A reward acts only through its comparison with the other images for the same prompt. Adding a constant to all rewards of a group changes nothing.

### One update by hand

The sign is simplified for a moment. Only the spelling counts, with a reward of 1 for a right sign and 0 for a misspelled one. The generator draws a right sign with probability $p = 0.30$. It has one trainable parameter, $\theta = \ln\frac{p}{1-p}$, which can take any value while $p$ stays between 0 and 1.

The generator draws four signs, and one of them is right. The rewards are 1, 0, 0, and 0, with a mean of 0.25. The right sign has an advantage of 1.73, and each misspelled one has −0.58.

> **Calculation.** Advantages of the rewards 1, 0, 0, 0: Mean: 1/4 = 0.25; Standard deviation: square root of (0.75² + 3 × 0.25²)/4 = 0.433; Right sign: (1 − 0.25)/0.433 = 1.73; Misspelled sign: (0 − 0.25)/0.433 = −0.58

A change of $\theta$ changes $p$ at the rate $p(1-p)$. Divided by the probability, this gives a gradient of the log-probability of $1-p$ for a right sign and $-p$ for a misspelled one. All four signs therefore push in the same direction. The right one raises the probability of its own kind, and each misspelled one lowers the probability of its kind, which leaves more room for right signs. With a learning rate of 1, the share of right signs rises from 30% to 40%.

> **Calculation.** One update from the group: Right sign: 1.73 × (1 − 0.30) = 1.21; Each misspelled sign: −0.58 × (0 − 0.30) = 0.17; Mean of the four: (1.21 + 3 × 0.17)/4 = 0.43; Parameter: ln(0.30/0.70) = −0.85, after the update −0.85 + 0.43 = −0.41; New share: 1/(1 + exp(0.41)) = 0.40

The spelling of each sign can be changed in Figure 1, which shows a limit of the method. If all four signs are misspelled, each reward equals the mean. The advantages are then set to zero, since the standard deviation is zero as well, and the update changes nothing.

**Figure 1.** What scores above the mean of its group is made more probable. Each card is one sign of the group, with its reward and its advantage. The bars show the share of right signs before and after one update. *Try:* click on a sign to change its spelling. Make all four signs equal, and the update vanishes. *Simplified:* one parameter, a reward of 1 or 0, and a large learning rate.

Groups in which all rewards are equal are frequent if the group is small. With four signs and $p = 0.30$ they make up 25% of the groups. With 24 signs they practically never occur.

> **Calculation.** Groups in which all rewards are equal: Four signs: 0.7⁴ + 0.3⁴ = 0.240 + 0.008 = 0.25; 24 signs: 0.7²⁴ + 0.3²⁴ = 0.0002

The same calculation explains why this training improves what a model already does sometimes. If a model never draws a right sign, no group contains one, and the reward has nothing to compare. The method can only use groups whose images differ in their reward. Such groups become rare both when a prompt is far too hard and when it is solved almost always.

**To remember.** Before training, draw a few groups with the untrained model and count those in which all rewards are equal. These groups cost as much as the others and teach nothing.

### Training of the sign

Now the full example is trained, with the rewards of the table in the introduction. The generator makes two choices. It first draws one of the three sizes, and then a right or a misspelled word, with a probability that belongs to this size. Training changes all of these probabilities. Each update uses a group of eight signs. The training sees the reading program and never the person. It was repeated 100 times with different random draws, and Figure 2 and the table show the averages.

**Figure 2.** Without a penalty the reward rises all the time, while the judgement of a person first rises and then falls. Thick lines are averages of 100 trainings, and thin lines are ten single trainings. *Try:* switch on the KL penalty after reading the part on it below. *Simplified:* the sign has only four kinds of outcome, and all its values were chosen by us.

| Updates               |    0 |   50 |  100 |  300 | 1,000 |
|:----------------------|-----:|-----:|-----:|-----:|------:|
| Reward                | 0.22 | 0.81 | 0.87 | 0.94 |  0.99 |
| Judgement of a person | 0.24 | 0.73 | 0.60 | 0.35 |  0.14 |

The average reward approaches 1, its highest value. The model learns the spelling first, because a misspelled sign gives nothing, and here the interests of the program and the person agree. Later only the size can still raise the reward, and the model moves to letters that fill the picture. The program reads these best, and the person rejects them. After 1,000 updates, 96 of the 100 trainings had fallen below the judgement of the untrained model.

The averages hide how different the runs are. The judgement reached its highest value after 20 updates or fewer in some trainings and after more than 300 in others. After 300 updates, 71 trainings were already below the untrained model, and others stood near the maximum of 1, with large and correct letters. One training alone could have supported either conclusion. Even an average of 100 trainings is not exact. In six further sets of 100, the average judgement after 100 updates lay between 0.55 and 0.64.

Raising the reward at the expense of what it was meant to measure is called reward hacking. This series speaks of an *exploited reward*, because the model breaks no rule: it does what the score asks. The curve of the reward gives no sign of the change. Only the judgement of the person shows it, and this judgement is known here because we invented the example. In a real training one needs further measurements that were not rewarded. Lecture 4 is about these measurements (see Lecture 4 §2).

How the sign was trained

The generator has six parameters. Three determine the probabilities of the sizes, 0.60, 0.35, and 0.05 at the start. Three determine the probability of the right spelling for each size, 0.2, 0.4, and 0.8 at the start. The larger the letters, the more often the word is right, and this is one of our assumptions.

Each update draws eight signs from the present model. The advantage is the reward minus the mean of the group. It is *not* divided by the standard deviation, unlike in the formula above, so the updates become smaller when the rewards become similar. The contributions of the eight signs are added, whereas the calculation by hand took their mean. A larger group therefore makes a larger update here. The learning rate is 0.2. The 100 trainings differ only in the random draws, and the script `runs/sign_training.py` repeats them.

The judgement falls because the reward of the filling letters is the highest of all. With another choice of values, for example a reward of 0.7 for filling letters, the same method would prefer the large letters and the judgement of the person would stay high. The update at which the judgement turns depends on the learning rate and the size of the group.

**To remember.** Without a penalty, a long training usually ends at the outcome that the reward ranks first. Look for outcomes that your reward ranks first and a person would not.

### The KL penalty

An obvious remedy is to keep the trained model close to the untrained one. The untrained model has learned from real images. It draws letters that fill the picture in only 4% of the cases, and a strong preference for them shows that the training has moved far away from such images. For learned rewards there is a further reason: such a reward is accurate only for images similar to those on which it was trained [Uehara et al. 2024, Section 1 Introduction].

The usual measure of the distance is the Kullback–Leibler divergence, KL for short. For each image drawn by the trained model $\pi_\theta$, it compares the logarithm of its probability with the logarithm that the untrained model $\pi_{\text{ref}}$ gives to the same image, and takes the average. It is zero if both models agree. The training then aims at

$$
\text{average reward} \;-\; \beta \times \mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{ref}}).
$$

The weight $\beta$ of the **KL penalty** says how much reward a certain distance has to be worth. For this goal the best possible result can be written down [Rafailov et al. 2023, Section 4 Direct Preference Optimization]: the share of each outcome is its share in the untrained model, multiplied by $e^{r/\beta}$, and then scaled so that all shares add up to one. Lecture 2 returns to this distribution (see Lecture 2 §5).

With $\beta = 0.2$ the best result has an average reward of 0.81 and a judgement of 0.61. Filling letters make up 36% of the signs, and 4% are misspelled. The trainings reach this value and stay there: after 1,000 updates the judgement lies between 0.61 and 0.62 in all 100 runs.

> **Calculation.** Best reachable result with β = 0.2: Weight of each kind of sign: share × exp(reward/0.2); Small: 0.12 × exp(3) = 2.41, large: 0.14 × exp(4) = 7.64, filling: 0.04 × exp(5) = 5.94, misspelled: 0.70 × exp(0) = 0.70; Sum: 16.69. Shares: 14%, 46%, 36%, and 4%; Reward: 0.144 × 0.6 + 0.458 × 0.8 + 0.356 × 1.0 = 0.81; Judgement: 0.144 × 0.8 + 0.458 × 1.0 + 0.356 × 0.1 = 0.61

| Updates, with $\beta = 0.2$      |    0 |   50 |  100 |  300 | 1,000 |
|:---------------------------|-----:|-----:|-----:|-----:|------:|
| Reward with the penalty    | 0.22 | 0.71 | 0.77 | 0.80 |  0.81 |
| Judgement with the penalty | 0.24 | 0.61 | 0.59 | 0.60 |  0.61 |

For the sign, the penalty has made the result predictable, and it has not made the reward right. A judgement of 0.61 is far above the 0.24 of the untrained model and far below the 1.0 of a model that would draw only large, correct letters. Filling letters are still nine times as frequent as at the start. A smaller $\beta$ would allow more of them, and a larger one would leave more misspelled signs. We chose 0.2 because it is close to the best value for this example. No $\beta$ gives a judgement above 0.62, and with $\beta = 0.05$ it is only 0.15 at the best result of the training, below that of the untrained model. The training cannot find the best $\beta$ by itself, since the person’s judgement is unknown to it.

> **Calculation.** Best reachable judgement with β = 0.05: Weights: 0.12 × exp(12), 0.14 × exp(16), 0.04 × exp(20), and 0.70. Shares: below 1%, 6%, 94%, and below 1%; Judgement: 0.060 × 1.0 + 0.939 × 0.1 = 0.15

**To remember.** A KL penalty limits how far a model can follow a wrong reward, and it slows down the pursuit of a right one as well. Choose its weight by a measurement that was not rewarded, and report a further one that was not used for the choice.

Variants of the group comparison

Several other ways of computing the advantage are in use for language models. They differ in small points that matter in special cases.

- **Without the standard deviation.** Dividing by it gives more weight to prompts that are nearly always solved or nearly never solved, because their rewards differ little [Liu et al. 2025a, Section 3.1 GRPO Leads to Biased Optimization]. The variant called Dr. GRPO leaves the division out, as we did for the sign.
- **Leaving out the image itself.** In the method RLOO, the other samples of the group provide the expectation for each sample [Ahmadian et al. 2024, Section 2.3 REINFORCE Leave-One-Out (RLOO)]. An image then does not lower its own advantage through the mean.
- **Where the penalty stands.** The KL term can be subtracted from the reward of each image, as in the training of the sign, or added directly to the loss [Shao et al. 2024, Section 4.1 Group Relative Policy Optimization, ‘4.1.1 From PPO to GRPO’]. Without a division by the standard deviation both have the same goal.

The lectures on preference optimisation (6.2) and on rewards that can be verified (6.3) of the series on frontier systems explain these methods for language models in detail.

**To remember.** With few images for each prompt, check whether the division by the standard deviation enlarges small, accidental differences between rewards.

### The best of several signs

The same reward can be used without any training. The untrained model draws $N$ signs, and the one with the highest reward is kept. This is the best of N of the introduction.

| The sign, made up                        | Reward | Judgement of a person |
|:-----------------------------------------|-------:|----------------------:|
| Untrained model, one image               |   0.22 |                  0.24 |
| Best of 4                                |   0.60 |                  0.58 |
| Best of 8                                |   0.78 |                  0.66 |
| Best of 32                               |   0.95 |                  0.34 |
| Trained without a penalty, 1,000 updates |   0.99 |                  0.14 |
| Trained with a penalty, β = 0.2          |   0.81 |                  0.61 |

The best of eight signs reaches a judgement of 0.66, which is more than a completed training reaches with any weight of the penalty. With 32 signs the judgement falls to 0.34, because a filling sign is then among the candidates in 73% of the cases, and the reward selects it. Choosing exploits a wrong reward as well, and the number of images has a role like that of $\beta$ in training: many images correspond to a small $\beta$.

> **Calculation.** Best of eight signs of the untrained model, chosen by the reward: All misspelled: 0.70⁸ = 0.06. Best is small: 0.82⁸ − 0.70⁸ = 0.15. Best is large: 0.96⁸ − 0.82⁸ = 0.52. Best fills the picture: 1 − 0.96⁸ = 0.28; Reward: 0.147 × 0.6 + 0.517 × 0.8 + 0.279 × 1.0 = 0.78; Judgement: 0.147 × 0.8 + 0.517 × 1.0 + 0.279 × 0.1 = 0.66

A training that is stopped early can do better than both. Without a penalty, the average judgement was highest after 30 updates, at 0.78 in these 100 trainings and at about 0.75 in further ones, and the single runs differed much: at that moment, about one in five was still below the 0.66 of the best of eight. The reward does not show when to stop, however. This moment, like the best $\beta$ and the best $N$, is found only with a measurement of what is really wanted.

The order of the table holds for the values that we invented, and it cannot be transferred to real generators. The costs differ too. The best of eight needs eight images for every sign that is used, and the trained model needs one. Lecture 4 compares the two ways in published cases (see Lecture 4 §5).

**To remember.** Before training, measure what the best of a few images of the untrained model gives, with the same reward and with a measurement that was not rewarded.

## 3. Image generation from noise

**In short.** Diffusion and flow models start from random noise and turn it into an image in many small steps. A network says at each step in which direction to move. Guidance strengthens the prompt by comparing the direction with and without it. It requires no training, raises the scores for following the prompt, and reduces the variety of the images. A published gain has to be compared with the untrained model *with* guidance.

The sign of §2 was drawn in one move, with probabilities that we could read from a table. A real generator produces an image of many thousand numbers, and nobody can write down the probability of such an image. To apply the update of §2, one has to know how the image comes into being.

### Noise, steps, and velocity

Both kinds of generators in this lecture are trained by destroying images. A training image $x_0$ is mixed with random noise $x_1$, a little or a lot, and a network learns to undo the mixing. The amount is described by a time $t$ between 0 and 1. At $t = 0$ the image is clean, and at $t = 1$ only noise is left. A flow model of the kind used in this lecture, called rectified flow, uses the simplest mixture, a straight line between the two [Esser et al. 2024, Abstract]:

$$
x_t = (1-t)\,x_0 + t\,x_1 .
$$

Along this line the state changes at the constant rate $x_1 - x_0$, which is called the velocity. The network receives the mixture $x_t$, the time, and the prompt, and learns to predict this velocity [Liu et al. 2025b, Section 3 Preliminaries, ‘Flow Matching’]. It cannot know which image and which noise were mixed, so it learns the average velocity over all pairs that could have produced the state in front of it.

To generate, the direction is reversed. The procedure that does this is called the **sampler**. It draws pure noise at $t = 1$ and follows the predicted velocity back to $t = 0$ in $T$ steps of size $h = 1/T$:

$$
x_{t-h} = x_t - h\,v_\theta(x_t, t, c).
$$

In a **diffusion model** the noise is mixed according to another schedule, and the network usually predicts the noise itself. The older samplers of these models also add a small amount of fresh noise at every step [Black et al. 2023, Section 3.1 Diffusion Models], a difference that becomes decisive in §4. Large generators of both kinds work on a compressed version of the image, which a second network turns into pixels at the end.

**The sign as a flow.** A single number is enough to show all of this. The final value $x_0$ stands for the drawn word. Values near $+1.5$ mean that the word is right, and values near $-1.5$ mean that it is misspelled, each with a small spread of 0.3. In the untrained model, 30% of the values lie near $+1.5$. For this small case the velocity can be calculated exactly, and no network is needed.

A sampler starts at the noise value $x_1 = 0.5$. At $t = 1$ the state is pure noise and contains no information about the word, so the expected final value is the average over both outcomes, −0.6. The velocity is the noise minus this value, 1.1, and a step of $h = 0.1$ leads from 0.5 to 0.39. After ten such steps the value lies on the negative side, and the word is misspelled. It will be misspelled whenever the sampler starts from this noise.

> **Calculation.** One deterministic step from x = 0.5 at t = 1: Expected final value of the untrained model: 0.30 × 1.5 + 0.70 × (−1.5) = −0.6; Velocity: 0.5 − (−0.6) = 1.1; New state: 0.5 − 0.1 × 1.1 = 0.39

**To remember.** A flow model contains randomness in one place only, the starting noise. Everything after it is a calculation that can be repeated exactly.

### Guidance

A generator trained on captions follows the prompt only loosely. The standard remedy is classifier-free guidance. In the training of the generator, the prompt is left out at random for some examples [Black et al. 2023, E.1 CFG Training], so that the same network can also predict without a prompt. During sampling, the network is evaluated twice in every step, with the prompt ($v_c$) and without it ($v_\varnothing$). The difference between the two is what the prompt contributes, and it is enlarged by a weight $w$:

$$
v = v_\varnothing + w\,(v_c - v_\varnothing).
$$

With $w = 1$ this is the ordinary prediction, without guidance. If the velocity is 1.0 without the prompt and 0.8 with it, a weight of 4.5 gives 0.1, far beyond both predictions. Papers define the weight in different ways, and in some of them 0 stands for no guidance.

> **Calculation.** Guided velocity in an invented case: Difference made by the prompt: 0.8 − 1.0 = −0.2; With w = 4.5: 1.0 + 4.5 × (−0.2) = 0.1

Guidance has a large effect on the scores of this lecture. The untrained Stable Diffusion 3.5 Medium changed as follows when guidance was switched on, according to one study [Zheng et al. 2025a, Table 1]:

| Score of the untrained model                     | Without guidance | With guidance |
|:-------------------------------------------------|-----------------:|--------------:|
| GenEval, share of prompts followed               |              24% |           63% |
| Text rendering, share of letters right           |              12% |           59% |
| ImageReward, a learned score of human preference |            −0.58 |          0.85 |

The second evaluation of the network doubles the computation for each image, and no weight is trained. There is also a loss. Another study compared several weights on its own model, with repeated tests, and found that a higher weight improved the agreement with the prompt and reduced the variety of the images [Domingo-Enrich et al. 2024, Section 7 Experiments, ‘Ablation: classifier-free guidance’]. Between no guidance and the strongest weight tested, its score for variety fell from 56.5 [Domingo-Enrich et al. 2024, Table 5] to 32.1 [Domingo-Enrich et al. 2024, Table 5].

**To remember.** Guidance is the first alternative to any training on rewards. When a paper reports a gain, find out whether the untrained model was tested with guidance and with which weight. If it is not said, treat the size of the gain as unknown.

## 4. Random steps and their probabilities

**In short.** The update of §2 raises the probability of what the model did. The probability of a finished image cannot be calculated in practice, but that of a single random step can: it is a draw from a normal distribution whose centre the network predicts. Diffusion models with such steps can therefore be trained directly. A deterministic sampler has no such probability, and it always makes the same image from the same noise.

The policy gradient needs $\log \pi_\theta(x\mid c)$, the logarithm of the probability of the image. For a generator with many random steps, this probability is the sum over all paths that could have led from any noise to this image. It cannot be calculated in practice [Wallace et al. 2023, Section 4 DPO for Diffusion Models].

The solution is to change what counts as an action. Two studies of 2023, DDPO and DPOK, treat the generation as a sequence of decisions [Black et al. 2023, Section 4.3 Denoising Diffusion Policy Optimization]. In each step the policy sees the present state $x_t$, the time, and the prompt. Its action is the next state. The reward comes at the end, and the whole sequence is credited with the score of the final image [Black et al. 2023, Section 4.3 Denoising Diffusion Policy Optimization].

This helps because the classical sampler of a diffusion model is random. The network predicts the centre $\mu_\theta(x_t,t,c)$ of the next state, and the sampler adds normal noise of a known size $\sigma$. The policy of one step is thus a normal distribution instead of an unmanageable one [Black et al. 2023, Section 4.3 Denoising Diffusion Policy Optimization], and its logarithm is a squared distance (for a state of continuous numbers, “probability” here means the probability density):

$$
\log \pi_\theta(x_{t-h}\mid x_t, c) = -\frac{\lVert x_{t-h} - \mu_\theta(x_t,t,c)\rVert^2}{2\sigma^2} + \text{constant}.
$$

All quantities in it are known. The formula also shows what an update does. If a step belongs to an image with a positive advantage, the predicted centre is moved towards the state that was drawn by chance. If the advantage is negative, it is moved away. Over many images, the random deviations that led to better results become part of the prediction.

For the deterministic sampler of a flow model this does not work, for two reasons. The first is that no step contains a random draw whose probability could be raised, since the next state follows from the present one with certainty. The density of a finished image can be calculated exactly for such a sampler [Song et al. 2020, Section 4.3 Probability flow and connection to neural ODEs], but the authors of Flow-GRPO call the corresponding calculation for a step computationally expensive [Liu et al. 2025b, Section 4 Flow-GRPO, ‘From ODE to SDE’]. The second reason, to which they give more weight, is the lack of exploration [Liu et al. 2025b, Section 4 Flow-GRPO, ‘From ODE to SDE’]. A group of images from the same noise would consist of identical copies, with nothing to compare. Images from different starting noise do differ, but the first reason remains.

In the one-dimensional flow, the start $x_1 = 0.5$ always ended with a misspelled word. A group drawn from this start therefore has equal rewards and teaches nothing. With random steps, some runs from the same start can end with the right word and be compared with the others.

Weighting finished images by their reward

A simpler idea avoids the steps completely. The model draws images, each image receives a weight that grows with its reward, and the model is trained on them with its ordinary loss. This is called reward-weighted regression. It treats the finished image as one single action [Black et al. 2023, Section 4.2 Reward-Weighted Regression], and it was used in one of the first studies that trained an image generator on human feedback [Lee et al. 2023, Abstract].

The ordinary loss of a diffusion model is not the logarithm of the probability of an image, only a bound for it. The authors of DDPO conclude that the procedure lacks a theoretical justification [Black et al. 2023, Section 4.2 Reward-Weighted Regression] for diffusion models, and in their experiments their own method reached a higher reward on every task [Black et al. 2023, Section 6.1 Algorithm Comparisons] at the same number of scored images. They compared their method with their own version of the alternative. Lecture 2 presents later methods that learn from finished images in a better founded way (see Lecture 2 §4).

**To remember.** A method that needs only finished images is easier to build, because no step has to be stored. Ask which quantity it raises, the probability of the image or a bound for it.

Two early methods and their results

**DDPO** multiplies the gradients of all steps with the normalised reward and clips large changes as in §5. For the aesthetic score of a predictor trained on 176,000 ratings [Black et al. 2023, Section 5.2 Aesthetic Quality], it changed photographs into drawings with an artistic look [Black et al. 2023, Section 6.1 Algorithm Comparisons]. In a comparison on the single prompt “wolf”, the score rose from 5.95 to 6.63 [Black et al. 2023, Table 1] after 20,000 scored images. Universal guidance, which uses the gradient of the predictor while an image is drawn and needs no training, reached 6.14 in the same test [Black et al. 2023, Table 1]. Another group later wrote that the original results were produced with an implementation that contained an error [Clark et al. 2023, Figure 3], and that the corrected one reaches 7.4 after 50,000 scored images. This value belongs to 45 prompts, each of which names an animal [Clark et al. 2023, Section 5.1 Fine-Tuning for Aesthetic Quality], and cannot be compared with the 6.63 for one prompt. We do not know whether that comparison is affected by the error.

**DPOK** adds a KL penalty to the same idea and shows that the sum of the penalties of all steps is an upper limit for the KL divergence between the distributions of the final images [Fan et al. 2023, Section 4.1 RL Fine-tuning with KL Regularization, ‘Adding KL regularization’]. Trained on ImageReward, a learned score of human preference, its scores rose from 0.22 to 0.55 on one set of prompts and from 0.13 to 0.58 on another [Fan et al. 2023, Table 1]. The aesthetic score, which was not rewarded, stayed almost equal in the same table. Without the penalty, the authors saw oversaturated colours and unnatural shapes [Fan et al. 2023, Section 5.3 The Effect of KL Regularization].

Both studies used few prompts. DPOK mostly trained one prompt at a time [Fan et al. 2023, Section 5.2 Comparison of Supervised and RL Fine-tuning], and later authors report that such methods become unstable with more than about a hundred prompts [Xue et al. 2025a, Section 1 Introduction] or, for DDPO alone, that they could not obtain a stable improvement with public implementations [Wallace et al. 2023, Section 5.1 Setting, ‘Evaluation’]. The later authors propose competing methods.

**To remember.** A gain on one prompt shows that the update works. Whether a method trains a general model is shown only by many prompts that were not used in training.

**To remember.** A policy gradient trains the random part of a generator. If you want to know whether it can be applied to a sampler, check that random numbers enter in the steps, and that the network predicts the centre of their known distribution. Randomness in the starting noise alone is not sufficient, because its distribution does not depend on the weights.

## 5. A random sampler for flow models

**In short.** Noise can be added to each step of a flow model if a correction pulls the state back at the same time. With very small steps, the images then have the same distribution as before. This gives every step a probability, and the group comparison of §2 can be applied to it. In the small flow of the sign, 60 updates raise the share of right words from 30% to about 85%. After the training, the deterministic sampler is used again.

Most recent image and video generators are flow models with a deterministic sampler. Two studies of 2025, Flow-GRPO and DanceGRPO, made them trainable by the method of §2 in nearly the same way. This section follows Flow-GRPO, and §7 describes what DanceGRPO does differently.

### Noise with a correction

Adding noise alone would spoil the images. Each step of the sampler expects a state with a certain amount of noise, and additional noise would accumulate from step to step. The solution has been known for diffusion models since 2020: to each random process there belongs a deterministic one with the same distribution at every time [Song et al. 2020, Section 4.3 Probability flow and connection to neural ODEs]. Flow-GRPO uses this relation in the other direction. It replaces the deterministic sampler by a random one that agrees with the original model in the distribution at all times [Liu et al. 2025b, Section 4 Flow-GRPO, ‘From ODE to SDE’].

One step of the random sampler contains the old step and two new terms of the following form [Liu et al. 2025b, Section 4 Flow-GRPO, ‘From ODE to SDE’]:

$$
x_{t-h} = x_t - h\Big[\,v_\theta + \underbrace{\frac{\sigma_t^2}{2t}\big(x_t + (1-t)\,v_\theta\big)}_{\text{correction}}\Big] + \underbrace{\sigma_t\sqrt{h}\;z}_{\text{noise}}
$$

Here $z$ is a fresh draw from the standard normal distribution, and $\sigma_t$ is the strength of the noise. The bracket $x_t + (1-t)v_\theta$ in the correction is the model’s estimate of the noise that the state contains. The correction removes a part of this old noise, and the last term puts new noise in its place. How much has to be removed is given by the factor $\sigma_t^2/(2t)$. It grows with the strength of the fresh noise, so that both terms balance, and the derivation at the end of this section shows why it has this form. The strength is chosen as $\sigma_t = a\sqrt{t/(1-t)}$, where the noise level $a$ is a setting [Liu et al. 2025b, Section 4 Flow-GRPO, ‘From ODE to SDE’]. With $a = 0$ both terms vanish, and the deterministic sampler returns.

The step from $x_1 = 0.5$ is repeated with $a = 0.7$ and $h = 0.1$. The formula for $\sigma_t$ is infinite at $t = 1$, so the first step uses its value at $t = 0.9$, which is 2.1. The centre of the step moves from 0.39 to 0.28, and the noise has a standard deviation of 0.66. The random part is now much larger than the predicted movement, and the state can end up on either side.

> **Calculation.** The same step with noise, a = 0.7: Noise strength at t = 0.9: 0.7 × square root of (0.9/0.1) = 2.1; Correction at t = 1: 2.1²/2 × 0.5 = 1.10; Centre: 0.5 − 0.1 × (1.1 + 1.10) = 0.28; Standard deviation: 2.1 × square root of 0.1 = 0.66

Figure 3 repeats the whole way many times. From the start 0.5, the random sampler ends with the right word in about 36% of the runs and the deterministic one never does. Over all starts, the shares of right words are nearly equal, about 30% with noise and 28.5% without it, in our calculation. The exact share is 30%. The shortfall of the deterministic sampler comes from the ten large steps, since the equality of the distributions holds for infinitely small ones.

**Figure 3.** Noise makes both outcomes possible from the same start and hardly changes their shares. Above, the way of the state from noise (left) to the finished value (right), with one deterministic path and twelve random paths from the same start. Below, the final values from 4,000 different starts for each sampler. *Try:* raise the noise level to 3. With only ten steps the share of right words is then wrong, because the correction is exact only for small steps. *Simplified:* one number instead of an image, and an exact velocity instead of a network. States beyond ±3 are drawn at the border.

**To remember.** Noise and correction belong together. When a random sampler is used for training, compare its images with those of the deterministic one before any reward is given, at the number of steps that the training will use.

### One update through many steps

Every step now is a normal distribution with a centre that depends on the weights, and the update of §2 can be applied. The images of a group are drawn with random steps. Each image receives its advantage from the final reward, and all its steps share this one number. The network is then trained to raise or lower the probability of each step accordingly.

In the small flow the only weight is again $\theta$, which determines the share of right words in the exact velocity. With groups of 24, ten steps whose contributions are averaged, and a learning rate of 1, the share rises from 30% to 40% after 10 updates, to 64% after 30, and to 85% after 60, averaged over 100 trainings. The final values lie between 83% and 88%. The reward here depends on the spelling alone, so nothing can be exploited.

**Figure 4.** The group comparison trains a generator that works in many steps. On the left, one group of 24 random paths, coloured by the final word. On the right, the share of right words during the training, as the average of 100 trainings and the range between the lowest and the highest. *Try:* move through the updates and watch how the group changes. *Simplified:* one trainable parameter and a reward of 1 or 0.

**To remember.** All steps of an image receive the same advantage, whether they mattered for the result or not. Expect to need many images, because the useful steps are found only by averaging.

### Several updates from one group

Generating images is expensive. It is therefore attractive to use each group for several updates of the weights and not for one. A difficulty arises after the first update. The images were drawn by the old weights, and the present model would draw them with other probabilities.

This is corrected by the ratio

$$
\rho = \frac{\text{probability of the step under the present weights}}{\text{probability of the same step under the weights that drew it}}.
$$

It is computed for each step of each image and multiplies the advantage. A step that has become more probable since it was drawn counts more, and one that has become less probable counts less. Directly after the drawing, all ratios are 1.

Suppose that several updates from one group have raised the share of right words in the small flow from 30% to 40%. The first step from $x_1 = 0.5$ with a draw of $z = 1$ then becomes about 1.05 times as probable. In the middle of the way, where the two words separate, the same change has a larger effect. At $t = 0.6$, about one step in eight has a ratio below 0.8 or above 1.2, in our count of 50,000 paths.

> **Calculation.** Probability ratio of one step: The velocity depends on the share p by −3p, so the centre moves by 0.1 × 3 × (0.40 − 0.30) = 0.03; In standard deviations: 0.030/0.664 = 0.0452; Ratio for a draw of z = 1: exp(0.0452 − 0.0452²/2) = 1.05

A ratio far from 1 shows that the model has moved away from the images on which its update rests, and the correction becomes unreliable. The method PPO introduced a limit for this case, and GRPO took it over. The basis is the update of §2: a step of an image with a positive advantage is made more probable, one with a negative advantage less probable. Without a limit, the same images could push the same step again and again. The contribution of a step to the training goal, which is made as large as possible, is therefore computed twice:

- as the ratio times the advantage, $\rho A$
- in the same way, with $\rho$ first cut to the range from $1-\varepsilon$ to $1+\varepsilon$, which is called the **clip**.

The smaller of the two values counts. This takes away the reason to push the ratio beyond the range [Schulman et al. 2017, Section 3 Clipped Surrogate Objective]. Take $\varepsilon = 0.2$ and a step with the advantage 1.73 whose ratio has risen to 1.5. It counts as if its ratio were 1.2. A further rise of the ratio changes nothing, so this step gives no gradient, and the model is not pushed any further by it. For a step with a negative advantage, the same holds once its ratio has fallen below 0.8. If a step has moved in the wrong direction, the clip does not act, and the step pulls the model back. An example is a step with a positive advantage whose ratio has fallen to 0.7: its contribution keeps its gradient, and the step is made more probable again.

> **Calculation.** Contribution of one step with ε = 0.2: Without a clip: 1.5 × 1.73 = 2.60; With the clip: 1.2 × 1.73 = 2.08; Between 1.2 and 1.5 the value does not change, so its gradient is zero

For image generators the range is often far narrower, for example $\varepsilon = 0.0001$ in DDPO [Black et al. 2023, D.1 DDPO Implementation]. Lecture 2 asks whether one range fits all steps (see Lecture 2 §2).

**To remember.** The ratio corrects for old images, and the clip limits how far one group can move the model. When a training stalls or becomes unstable, look at the share of steps outside the clip range, because many of these steps no longer give a gradient.

The KL penalty for a step

The KL penalty of §2 becomes simple for random steps. The trained and the untrained model predict normal distributions with the same spread and different centres. Their KL divergence is the squared distance between the centres, divided by twice the variance. For the sampler above, this is a multiple of the squared difference between the two velocities [Liu et al. 2025b, Section 4 Flow-GRPO, ‘From ODE to SDE’]:

$$
\mathrm{KL}_t = \frac{h}{2}\left(\frac{\sigma_t(1-t)}{2t} + \frac{1}{\sigma_t}\right)^{2} \lVert v_\theta - v_{\text{ref}}\rVert^2 .
$$

The factor in front depends on the time and on the noise level. The same change of the velocity thus costs more at some times than at others, and a value of $\beta$ from one paper cannot be transferred to a sampler with another noise level.

**To remember.** Compare values of $\beta$ only between runs with the same reward scale, noise level, and number of steps.

Generators with only a few steps

Some generators are trained to need only one to eight steps. Each of these long steps is a jump, and it leads to one definite state, so there is no small step into which the noise and the correction of this section could be inserted. In a control experiment, adding noise to the result of the jump was not sufficient [Li et al. 2026c, Section 4.1 Ablation Study, ‘Local-anchor ablation study’]. The method Flow-Map GRPO makes the jump, places an auxiliary point next to its end or at the finished image, and draws the next state at random with the help of this point [Li et al. 2026c, Section 1 Introduction].

With five steps, the text accuracy of two such generators rose from 0.35 to 0.85 and from 0.49 to 0.89 [Li et al. 2026c, Table 2] when text was rewarded. ImageReward, which was not rewarded, rose from 0.39 to 0.54 in the first and fell from 0.58 to 0.35 in the second. The authors tested their own method, with one training run for each setting [Li et al. 2026c, C.2 Single-Score and Mixed-Score Post-Training Details, ‘Training steps’].

**To remember.** Before a training method is transferred to a fast generator, check whether its steps are small. A correction derived for small steps does not hold for a jump.

#### Why the correction keeps the distribution (research level)

The argument uses the density $p_t(x)$ of the states at time $t$. Under the deterministic sampler, states move with the velocity $v$, and the density changes by the flow of probability, $\partial_t p_t = -\nabla\cdot(p_t v)$.

Consider a sampler that runs backwards in time, with the time $s = 1 - t$ and thus the velocity $-v$. Noise of strength $\sigma$ adds the term $\tfrac{\sigma^2}{2}\Delta p$ to the change of the density. This is the statement of the Fokker–Planck equation. The Laplacian can be written as

$$
\tfrac{\sigma^2}{2}\,\Delta p = \nabla\cdot\big(p\;\tfrac{\sigma^2}{2}\,\nabla\log p\big),
$$

because $p\,\nabla\log p = \nabla p$. The spreading by noise therefore equals the transport by a velocity of $-\tfrac{\sigma^2}{2}\nabla\log p$. If the opposite velocity, $+\tfrac{\sigma^2}{2}\nabla\log p$, is added to the drift, both cancel, and the density changes exactly as under the deterministic sampler. This is the condition from which the derivation in the paper starts [Liu et al. 2025b, Appendix A Mathematical Derivations for Stochastic Sampling using Flow Models].

What remains is the gradient $\nabla\log p_t$, the score function. For the straight mixture it follows from the velocity. Since $x_t = (1-t)x_0 + t x_1$ with normal noise $x_1$, the score is $-\mathbb{E}[x_1\mid x_t]/t$. The velocity is $v = \mathbb{E}[x_1 - x_0\mid x_t]$, and eliminating $x_0$ gives $\mathbb{E}[x_1\mid x_t] = x_t + (1-t)v$. Hence

$$
\nabla\log p_t(x) = -\frac{x + (1-t)\,v(x,t)}{t},
$$

in agreement with the paper [Liu et al. 2025b, Appendix A Mathematical Derivations for Stochastic Sampling using Flow Models]. Inserting it into the backward drift $-v + \tfrac{\sigma^2}{2}\nabla\log p$ gives the bracket of the step formula. The derivation holds for every $\sigma_t$. It assumes an exact velocity and steps that become infinitely small, and neither is true in practice. Our count with ten steps and $a = 3$ gave 48% right words instead of 30%, and 32% with forty steps.

**To remember.** With an exact velocity, the distribution is kept for every noise level in the limit of small steps. With few steps, strong noise causes large errors, so the two settings have to be chosen together.

**To remember.** A generator without randomness is made trainable by random steps, and only during training. Two samplers then exist, one that is trained and one that is used, and a gain has to be measured with the second.

## 6. One published training run

**In short.** Flow-GRPO trained Stable Diffusion 3.5 Medium on three rewards, one at a time. Prompt following rose from 63% to 95%, text accuracy from 59% to 92%, and the preference score that was trained rose as well. With a KL penalty, most of the scores that were not rewarded stayed close to their starting values. Another group found that the model trained on preference follows prompts less well. The training takes hundreds of hours on one processor.

### Gains on the rewarded scores

The study of Flow-GRPO contains three main trainings of the same generator, which has 2.5 billion parameters [Zheng et al. 2025a, Section 4.2 Multi-Reward Joint Training] (Liu et al. 2025b). Each has its own reward and its own test prompts, which were not used in training.

| Reward         | What it checks                                          | Before | After |
|:---------------|:--------------------------------------------------------|-------:|------:|
| GenEval        | objects, numbers, colours, and positions, by a detector |    63% |   95% |
| Text rendering | the letters in the image, by a text reader              |    59% |   92% |
| PickScore      | what people prefer, by a trained model                  |   21.7 |  23.3 |

The values come from the authors’ own evaluation [Liu et al. 2025b, Table 2] with a KL penalty. The starting values are those with guidance (§3). For GenEval the gain was largest where the model was weak. Prompts that ask for a position, such as one object to the left of another, rose from 24% to 99%, and counting from 50% to 95% [Liu et al. 2025b, Table 1].

The second task is a published counterpart of our sign. Its prompts follow the pattern of a sign that says a given text [Liu et al. 2025b, Section 5.1 Experimental Setup, ‘Visual Text Rendering’]. Its reward is finer than ours. It subtracts the share of letters that have to be changed, so that OPFN instead of OPEN still receives 0.75. Such partial scores make groups with equal rewards rarer.

> **Calculation.** Reward for OPEN read as OPFN: One of four letters has to be changed; 1 − 1/4 = 0.75

A further experiment left some objects and all larger numbers out of the training. For the objects that had been left out, GenEval rose from 64% to 90%. For five or six objects, where the training had asked for two to four, it rose from 13% to 48%, and for twelve objects from 2% to 12% [Liu et al. 2025b, Table 4]. Counting had thus improved beyond the trained numbers, and for large numbers it remained unreliable. Lecture 4 discusses whether such gains are new abilities or a higher reliability (see Lecture 4 §4).

### Scores that were not rewarded

The authors applied four further automatic scores [Liu et al. 2025b, Section 5.1 Experimental Setup, ‘Image Quality Evaluation Metric’] to a separate set of prompts, in order to notice an exploited reward. Three of them show the effect of the KL penalty for the model trained on GenEval:

| Score that was not rewarded   | Untrained | Trained without penalty | Trained with penalty |
|:------------------------------|----------:|------------------------:|---------------------:|
| Aesthetic score               |      5.39 |                    4.93 |                 5.25 |
| DeQA, technical image quality |      4.07 |                    2.77 |                 4.01 |
| ImageReward, preference       |      0.87 |                    0.44 |                 1.03 |

Without a penalty, GenEval reached the same 95%, and all three scores fell [Liu et al. 2025b, Table 2]. With the penalty two fell slightly and one rose. As for the sign, the reward does not reveal the loss. Here it is even the same for both models. The penalty did not prevent every fault. The authors report that exploited rewards still occur for certain prompts [Liu et al. 2025b, Section 6 Conclusion, ‘Limitations & Future Work’] and that the training takes longer with the penalty.

A later study evaluated the published models with each other’s rewards (Zheng et al. 2025a). The model trained on text rendering kept its GenEval score. The model trained on PickScore did not, although its text accuracy rose from 59% to 68%: it follows 54% of the GenEval prompts, whereas the untrained model with guidance follows 63% [Zheng et al. 2025a, Table 1]. A likely explanation is that people prefer some images although a detail of the prompt is missing, and that a model of their preferences learns this.

For the preference reward, the original study saw a further loss. Without the KL penalty the quality scores did not fall, but the images for one prompt became nearly alike [Liu et al. 2025b, Section 5.3 Analysis, ‘Reward Hacking’]. No score of a single image can reveal this, because it is a property of the whole set. With the penalty, the authors report that the variety was maintained [Liu et al. 2025b, Section 5.3 Analysis, ‘Reward Hacking’].

**To remember.** In a table of results, look first at the columns that were not rewarded, and then for a statement about variety. If neither is reported, the study does not show whether the reward was exploited.

### Cost and reliability

The study used 24 graphics processors [Liu et al. 2025b, B.4 Compute Resources Specification]. A competing group repeated the training and measured 416 processor hours for a text accuracy of 89% and 956 for a PickScore of 23.0 [Xue et al. 2025b, Table 2]. Both scores lie slightly below those of the original study. On a single processor this would take 17 and 40 days.

> **Calculation.** Duration on one GPU and on 24: 415.9 h/24 = 17 days on one GPU; 956.1 h/24 = 40 days on one GPU; On 24 GPUs, if the time divided evenly: 17 h and 40 h

All of these results come from one training for each setting. Another group stated later that this study and two others report the results of single runs [Choi et al. 2026, Table 8]. Their own three repetitions with two related methods, trained on GenEval, agreed closely on this score, with a standard deviation of at most 0.01, and less closely on PickScore, which was not rewarded, with 0.35 and 0.24 [Choi et al. 2026, Table 8]. The step from 63% to 95% is far larger than such differences. A gain of one or two hundredths on GenEval is not. How much PickScore varies between trainings that reward it was not measured there, so a gain of a few tenths on it is uncertain as well.

The study compares its method with other trainings, and not with choosing the best of several images from the untrained model. Such a comparison exists for an older model. On Stable Diffusion 1.4, the best of four images reached a GenEval score of 0.546, compared with 0.441 for a single image and 0.437 for the model trained with DDPO [Singhal et al. 2025, Table 1]. The choice costs four generated images for every image that is kept, and the two rewards were different, so the comparison is not one at equal cost or with equal rewards. Lecture 4 takes up the comparison (see Lecture 4 §5).

Settings of the training and their effect

The main settings are ten steps in training and forty in use, groups of 24 images, and a noise level of 0.7 [Liu et al. 2025b, B.3 Hyperparameters Specification]. The weight $\beta$ of the KL penalty was 0.04 for GenEval and for text, and 0.01 for PickScore. The authors changed several settings one at a time.

- **Number of steps.** Generating with 10 instead of 40 steps during training made it more than four times as fast without a lower final reward [Liu et al. 2025b, Section 5.3 Analysis, ‘Effect of Denoising Reduction’]. The training images from ten random steps had visible faults in colour and detail [Liu et al. 2025b, Appendix D Training Sample Visualization with Denoising Reduction], but the comparison within a group still worked. These tests had no KL penalty [Liu et al. 2025b, Section 5.3 Analysis, ‘Effect of Denoising Reduction’].
- **Group size.** With the preference reward, groups of 12 and of 6 images led to unstable training that finally collapsed, and groups of 24 did not [Liu et al. 2025b, Section 5.3 Analysis, ‘Effect of Group Size’].
- **Noise level.** In a test on text rendering with $a = 0.1$, the reward rose slowly, and it rose faster up to 0.7 [Liu et al. 2025b, Section 5.3 Analysis, ‘Effect of Noise Level’]. Much larger values spoiled the images so far that the reward was zero (Liu et al. 2025b).
- **Starting noise.** Images of a group that start from different noise gave consistently high rewards [Liu et al. 2025b, C.3 Effect of Initial Noise]. DanceGRPO decided the other way (§7).

The authors also compared their update with other ways of using the same groups, for example training only on the best image. Their own method reached the highest reward [Liu et al. 2025b, Section 5.2 Main Results, ‘Flow-GRPO vs. Other Alignment Methods’].

In our small flow, a noise level of 0.1 gives the same average result as 0.7 after 60 updates, but the single trainings differ far more. In six sets of 100 they ended between 60% and 98%, in further sets single trainings ended below 50%, and with a noise level of 0.7 between 83% and 88%. A low noise level can therefore show itself as unreliable training and not only as slow training.

**To remember.** Group size, noise level, and number of steps decide whether the training is stable at all. Before you tune $\beta$ or the learning rate, repeat one short training several times with the chosen values.

**To remember.** The gain in this study is large and holds for new prompts of the same kind. It rests on single trainings that the authors evaluated themselves, on a model that already used guidance.

## 7. Large models and video

**In short.** DanceGRPO applied nearly the same method to four generators of images and video, with thousands of prompts. It trains only a part of the steps and starts all images of a group from the same noise. A learned preference score alone damaged the prompt following of one large model, and a second reward repaired this. Large percentages for the motion of videos describe the rewarded score itself.

DanceGRPO appeared in the same month as Flow-GRPO and rests on the same two ideas, random steps and comparison within a group. It was tested on one diffusion model for images, one flow model for images, and two video generators [Xue et al. 2025a, Section 2.3 Application to Different Tasks with Different Rewards], and it used more than 10,000 prompts [Xue et al. 2025a, Section 3.1 General Setup] for them. At this scale the memory and the time of a training decide what is possible, and three of its choices differ from §6.

**Fewer trained steps.** The images are generated with all steps, but the update uses only a random selection of 60% of them [Xue et al. 2025a, Section 3.6 Ablation Study]. This saves computation, and the authors observed no loss of performance [Xue et al. 2025a, Section 2.2 DanceGRPO].

**Guidance in training.** Guidance needs two predictions for each step, and an update that includes both doubles the memory [Xue et al. 2025a, Section 8 Classifier-Free Guidance (CFG) Training]. The authors also found that guidance made the training unstable [Xue et al. 2025a, Section 8 Classifier-Free Guidance (CFG) Training]. For FLUX and the video generator HunyuanVideo, whose results are good without it, they therefore switched it off while the training samples were generated [Xue et al. 2025a, Section 8 Classifier-Free Guidance (CFG) Training]. For the other two, both predictions were trained together. Whether guidance belongs to the training thus depends on the model.

**Shared starting noise.** All images of a group start from the same noise and differ only through the random steps. With different starting noise, the video trainings became unstable, and their rewards were exploited [Xue et al. 2025a, Section 2.2 DanceGRPO].

The two studies come to opposite choices on this last point, but they tested different cases. Flow-GRPO compared both ways for an image generator with a preference reward, and DanceGRPO reports the instability for video. We offer a further explanation. The starting noise largely determines the composition of the picture. If it is shared, the images of a group differ in smaller ways, and the comparison between them is fair. If it is not shared, the group contains more variety, and differences in the rewarded property are more likely. A part of these differences then comes from the start and not from the random steps, although the update credits the steps with all of it. A later study of camera movements in video found that random steps from one start varied the scene and hardly changed the movement of the camera [Wang et al. 2026g, Section 3.4 Efficient RL Optimization, ‘RL Algorithem’]. A property that the starting noise has already fixed cannot be learned from such a group.

**To remember.** Before training, generate a group in the planned way and check whether its members differ in the property that is rewarded. If they do not, try different starting noise or a higher noise level. If the members then still receive equal rewards, the prompt is too hard or too easy for this reward.

### One reward and two rewards

For the image generators the reward was HPS, a score trained on human preferences. Used alone, it had opposite effects on prompt following, which was not rewarded:

| GenEval score        | Untrained | Trained on HPS | Trained on HPS and CLIP |
|:---------------------|----------:|---------------:|------------------------:|
| Stable Diffusion 1.4 |      0.42 |           0.52 |                    0.52 |
| FLUX                 |      0.66 |           0.56 |                    0.69 |

CLIP is a score for the agreement of image and text. The smaller, older model gained from the preference score alone [Xue et al. 2025a, Table 2]. The larger one, whose prompt following was already good, lost, and the second reward repaired the loss, while the preference score rose less than before, from 0.30 to 0.34 in place of 0.37 [Xue et al. 2025a, Table 3]. The authors also describe the images of the first training as unnatural and oily in appearance [Xue et al. 2025a, Section 2.2 DanceGRPO]. They do not add the two rewards. Each reward is normalised within its group, and the advantages are added [Xue et al. 2025a, Section 2.2 DanceGRPO], so that a reward with a larger scale does not dominate.

After the training, images from different starting noise resembled each other more than before [Xue et al. 2025a, Figure 7], as in §6. DanceGRPO uses no KL penalty, because its authors saw hardly any difference with and without it [Xue et al. 2025a, Section 2.2 DanceGRPO]. This is their judgement for their rewards, and §6 contains a case in which the difference was large.

### Percentages for video

For the video generator HunyuanVideo, the study reports a relative improvement of 56% in visual quality and 181% in the quality of motion [Xue et al. 2025a, Section 3.3 Text-to-Video Generation]. Both values are scores of VideoAlign, the learned model that also gave the reward. They show that the training raised what it was asked to raise. A judgement by people was also made, and artists preferred the trained models [Xue et al. 2025a, Section 3.5 Human Evaluation]. It was carried out by the authors with their own prompts, and the text gives no numbers.

A percentage of such a score has a problem of its own. In a later study the untrained model receives a motion score of −0.35 [Guo et al. 2026b, Table 2] on the scale of the same reward model. A scale that passes through zero has no natural starting point. The same gain is 200% from 0.1 to 0.3, and 18% if one adds 1 to every score.

> **Calculation.** The same gain with another zero: From 0.1 to 0.3: 0.2/0.1 = 200%; With 1 added to every score, from 1.1 to 1.3: 0.2/1.1 = 18%

The later study trained the same generator with DanceGRPO on the *visual* quality score alone, so its conditions differ. It also measured the dynamic degree, the share of videos that contain much motion. This share fell from 53% to 13% [Guo et al. 2026b, Table 2]. The rewarded score rose from −0.37 [Guo et al. 2026b, Table 2] to about −0.2. With the authors’ own method the share fell much less, to 46%, and the rewarded score rose more [Guo et al. 2026b, Table 2]. In the same table the learned motion score *rose* slightly after DanceGRPO, from −0.35 to −0.28 [Guo et al. 2026b, Table 2].

The results of the two studies are thus compatible, and a higher motion score does not show that a video contains more motion. If only the look is rewarded, the motion can disappear, and the videos then resemble still pictures.

Selecting images and simple rewards

Two further experiments of the study ask how much information the method needs.

- **Selecting within a larger group.** For each prompt, more images were generated than used, and the eight best and the eight worst were kept for the update [Xue et al. 2025a, Section 3.2 Text-to-Image Generation]. The training then reached high rewards in fewer updates [Xue et al. 2025a, Section 3.2 Text-to-Image Generation]. Each update costs more, because all images have to be generated and scored.
- **A reward of 0 or 1.** The preference score, and likewise the CLIP score, was replaced by the statement whether it exceeds a threshold. The method still learned from this coarse signal [Xue et al. 2025a, Section 3.2 Text-to-Image Generation].

**To remember.** A statement such as “fewer updates” says nothing about the cost if the updates differ in the number of generated images. Compare by generated images or by hours.

**To remember.** The choice of the reward influences which other properties a training improves or damages. Combine a preference score with a reward for the prompt, and measure a property that neither of them contains, such as motion or variety.

## 8. Rewards with a gradient, and pairs of images

**In short.** The method so far uses the reward as a number only. If the reward is itself a neural network, its gradient says how each pixel should change, and the training can need far fewer images. The image is also pushed quickly towards the weaknesses of that network, and variety is lost. If only comparisons between pairs of images exist, a third method trains on these directly, without generating new images.

### Backpropagation through the reward

Many rewards are neural networks, such as the learned scores of human preference. A network has a gradient with respect to its input. The chain rule then leads from the reward through the finished image and back through the steps of the sampler to the weights. A deterministic sampler is no obstacle here, since no probability is needed. Each image yields a direction for every pixel, instead of one number.

Two difficulties arise. Backpropagation through all steps needs a large amount of memory [Clark et al. 2023, Section 4 Method, ‘DRaFT’], and in one study the gradients grew very large when they passed through more steps [Clark et al. 2023, Section 5.2 Fine-Tuning on Human Preferences, ‘Understanding the Impact of K K’]. The remedy is to use only the last steps. The method DRaFT found the best relation of reward and computation with the last step alone [Clark et al. 2023, Section 4 Method, ‘DRaFT-LV’]. An earlier method, ReFL, does something similar with one randomly chosen late step. Its authors report that always taking the last one made the training unstable [Xu et al. 2023, Section 3 ReFL: Reward Feedback Learning Improves Text-to-Image Diffusion]. The two studies disagree here, and they used different settings.

The saving can be large. For the score of an aesthetic predictor, the authors of DRaFT report that their method was more than 200 times faster than DDPO [Clark et al. 2023, Section 1 Introduction]. The sentence names no unit. The comparison that they show counts the images that had to be scored [Clark et al. 2023, Section 5.1 Fine-Tuning for Aesthetic Quality], and not the hours. The reward was itself a neural network with a useful gradient, which suits this method.

The advantage is not general. When Flow-GRPO and ReFL were trained on the same preference score, Flow-GRPO reached the higher reward [Liu et al. 2025b, C.1 Flow-GRPO vs. Other Alignment Methods, ‘ReFL’], counted by training prompts and measured by the authors of Flow-GRPO.

The direct path to the reward is also a direct path to its faults. The authors observed that their methods gave better images at first and finally very similar ones with a high reward [Clark et al. 2023, Section 5.1 Fine-Tuning for Aesthetic Quality]. Another group measured this loss with three trainings for each method, which rewarded ImageReward. The variety of the untrained model had the value 56.5 [Domingo-Enrich et al. 2024, Table 2], and after training through the last step it was 27.4 [Domingo-Enrich et al. 2024, Table 2]. The method that this group proposes lost less. In images drawn without noise and without guidance, as in these values, it also raised the rewarded score less, from −0.92 to 0.78 at most [Domingo-Enrich et al. 2024, Table 5], compared with 1.25 for training through the last step [Domingo-Enrich et al. 2024, Table 5]. Lecture 2 explains it together with the goal of such a training (see Lecture 2 §5 and §6).

A count of apples or a comparison of letters has no gradient, and backpropagation is not possible with them. For these rewards, the policy gradient of the earlier sections remains available, as do methods that learn from finished images (see Lecture 2 §4).

### Pairs of images

A person finds it easier to say which of two images is better than to give either of them a score. Collections of such comparisons exist, and DPO, direct preference optimisation, trains on them without a separate reward model. The training raises the probability of the preferred image and lowers that of the rejected one. Both changes are measured from the untrained model.

The probability of a finished image is not known (§4). The version for image generators, Diffusion-DPO, replaces it by a quantity that a diffusion model can compute easily, its error when it removes noise. The training lowers this error for the preferred image and raises it for the rejected one [Wallace et al. 2023, Figure 2], relative to the untrained model. No image is generated during the training, and no step needs a probability.

The authors trained a large generator on about 850,000 pairs [Wallace et al. 2023, Section 5.1 Setting, ‘Models and Dataset’] that had been collected before. Judges preferred its images to those of the untrained model in 70% of the comparisons on one set of prompts [Wallace et al. 2023, Section 5.2 Primary Results: Aligning Diffusion Models] and in 65% on another [Wallace et al. 2023, Section 5.2 Primary Results: Aligning Diffusion Models]. With equal models it would be 50%.

The simpler way was tested by another group. On Stable Diffusion 1.5, the GenEval score was 0.448 without training, 0.467 after Diffusion-DPO, and 0.524 for the best of four images of the untrained model [Singhal et al. 2025, Table 1]. The best of four costs four generated images for each one that is kept, and neither the choice nor the pairs were made for GenEval.

The pairs are fixed, and this is the main limit. They show images of other or earlier models, and the training never sees the faults that the present model develops. In the tests of Flow-GRPO, a version that generated and compared new pairs during the training did better than the one with fixed pairs [Liu et al. 2025b, C.1 Flow-GRPO vs. Other Alignment Methods].

### Choice between the methods

|                            | Policy gradient (§2 to §7)                                                                                           | Gradient of the reward                       | Pairs of images               |
|:---------------------------|:---------------------------------------------------------------------------------------------------------------------|:---------------------------------------------|:------------------------------|
| Needs                      | a score of any kind                                                                                                  | a reward that is a smooth network            | comparisons, collected before |
| Random steps               | needed                                                                                                               | not needed                                   | not needed                    |
| New images during training | many                                                                                                                 | fewer                                        | none                          |
| Typical loss               | hours of computation, and variety without a penalty                                                                  | variety, and fast exploitation of the reward | no correction of new faults   |
| Suitable for               | counting, spelling, and other checks by a program (as are methods that learn from finished images, see Lecture 2 §4) | learned scores, with an early stop           | existing judgements of people |

The rows summarise the studies of this lecture. No study known to us compares all three with the same generator, the same reward, and the same computing time, in several trainings, and by an independent group.

**To remember.** Let the kind of feedback decide. A program that checks calls for a method that uses the reward only as a number, such as the policy gradient, and a collection of comparisons calls for pairs. If the reward has a gradient, training through it can be fast, and variety has to be measured from the beginning.

## 9. Kinds of reward

**In short.** Rewards for images come from four kinds of sources: checks by a rule, models of human preference, general models that are asked a question, and measurements of geometry or motion. Each sees one part of the quality and is blind to the rest. The blind part is where a trained generator changes without anyone being told.

The method of this lecture does not depend on the reward, and the result does. It is useful to sort rewards by where their judgement comes from, because this decides which faults they can overlook.

**Checks by a rule.** GenEval looks for the objects of the prompt with a detector [Ghosh et al. 2023, Section 1 Introduction] and compares their number, colour, and position. A text reader compares letters. Such rewards mean something exact, and they are often called verifiable. They are not free of errors. GenEval agreed with human judges in 83% of the cases, and two judges agreed with each other in 88% [Ghosh et al. 2023, Section 1 Introduction]. These numbers were measured on ordinary generated images, and not on images of a model that had been trained to please the detector. Rules are blind to everything that they do not name, such as the look of the image.

**Models of human preference.** PickScore, HPS, and ImageReward learn from comparisons made by people. PickScore, for example, is a model of images and text, trained further on such choices [Kirstain et al. 2023, Section 1 Introduction]. On new comparisons it chose the image that the person had chosen in 70.5% of the cases, and other people did so in 68.0% [Kirstain et al. 2023, Section 1 Introduction]. The score therefore reproduces a taste with much disagreement. It is weak on details of the prompt, as §6 and §7 showed, and it judges one image at a time.

**General models as judges.** A vision-language model can be asked whether an image fits its prompt, and its answer can be turned into a number. DDPO let such a model describe the image and compared the description with the prompt [Black et al. 2023, Section 5.3 Automated Prompt Alignment with Vision-Language Models]. This needs no new training data and works for almost any wish. The judge has weaknesses that the generator can find. In the same study, the generator learned to write the requested number into the picture [Black et al. 2023, Appendix A Overoptimization], for prompts that asked for a number of animals. In a study on image editing, a small judge without further training gave no useful signal, and the edits became slightly worse [Luo et al. 2025c, Table 4]. With two other general models as judges, Qwen2.5-VL-72B and GPT-4.1, the overall score rose in the same table, to 6.42 and 6.73 from 6.28. The authors nevertheless count the first of these two among the judges that failed, because it gave no meaningful guidance and led to unstable training [Luo et al. 2025c, Section 6.3 Online Reinforcement Learning with EditScore, ‘6.3.1 Unlocking Stable RL with…]. They propose a judge of their own. Lecture 3 treats editing.

**Geometry and motion.** For videos, a second network can estimate the depth of a scene, the path of the camera, or the action that connects two images. A video is rewarded if these estimates are consistent. One example rewards smooth camera paths and agreement between views [An et al. 2026, Abstract]. The judgement does not depend on taste or language. It can be satisfied by a video in which nothing moves, and Lecture 3 returns to this case (see Lecture 3 §7).

| Kind                   | Sees well                  | Is blind to                    | Example of the loss                                   |
|:-----------------------|:---------------------------|:-------------------------------|:------------------------------------------------------|
| Rule                   | number, position, spelling | look of the image              | technical quality 4.07 to 2.77 without a penalty (§6) |
| Preference             | general appeal             | details of the prompt, variety | GenEval 63% to 54% (§6)                               |
| General model as judge | many different wishes      | its own errors                 | a number written into the picture                     |
| Geometry and motion    | consistency of a scene     | whether anything happens       | standing still (see Lecture 3 §7)                     |

The reading program of the sign belongs to the first kind. It sees the spelling, and it is blind to the size of the letters except in one respect: it prefers letters that it can read easily. This preference was not intended by anybody, and it decided the outcome of the training in §2.

**To remember.** Before the training, write down one change of the images that your reward would not notice and one that it would reward by mistake. Then choose a measurement for each of the two.

## 10. Summary

**In short.** The group comparison can train an image generator with a score if the images of a group differ in it and if the steps of the generator are random. The method raises what is above the average of its group. With suitable settings it raised the rewarded score strongly in the studies of this lecture, and it can change unrewarded properties without a warning. Guidance and the best of several images are simpler ways to raise a score, and they belong in every comparison.

- **A score instead of a target.** A reward is useful where an image can be judged and not supplied. It defines only the property that it measures.
- **The group comparison.** The advantage of an image is its reward minus the mean of its group, usually divided by the standard deviation. For the sign, one group with one right image raises the share of right signs from 30% to 40%. Groups with equal rewards teach nothing.
- **Exploited rewards.** In the training of the sign, the reward approached its maximum, and in 96 of 100 trainings the judgement of a person ended below the untrained model. This follows from the values that we chose, and it shows that the curve of the reward gives no warning.
- **The KL penalty.** It limits the distance from the untrained model. For the sign it made the result predictable. It does not make the reward right.
- **Guidance.** It strengthens the prompt without any training. For one model it raised GenEval from 24% to 63%. In another study it reduced variety.
- **Random steps.** A policy gradient needs steps with a known probability. Diffusion samplers have them, and flow models receive them through added noise with a matching correction, which is exact only for small steps. A clip limits how far one group of images can move the model.
- **The published run.** GenEval rose from 63% to 95% in a single training, and the KL penalty kept most of the unrewarded scores near their starting values. Training on preference lowered prompt following.
- **Other feedback.** A reward with a gradient can save many images and can cost much variety. Existing comparisons of pairs can be used without generating images.

**The three questions of the series,** answered for this lecture:

|                                        | The sign (made up)                                                                                 | Flow-GRPO on GenEval                                                                                 | DanceGRPO on FLUX              |
|:---------------------------------------|:---------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------|:-------------------------------|
| What was rewarded?                     | reading of the word by a program                                                                   | number, colour, and position of objects                                                              | a score of human preference    |
| What was lost that nobody rewarded?    | the judgement of a person, 0.24 to 0.14 after 1,000 updates without a penalty                      | aesthetic score 5.39 to 5.25 and technical quality 4.07 to 4.01 with a penalty, much more without it | prompt following, 0.66 to 0.56 |
| Would a simpler way have done as well? | yes, the best of eight reaches a judgement of 0.66, and the completed training with a penalty 0.61 | guidance alone reaches 63%, best of N was not tested                                                 | not tested                     |

For the sign with its invented values, the best of eight images of the untrained model has a judgement of 0.66, more than a completed training reaches with any weight of the penalty. A training stopped at the right moment would do better still, but the reward does not show this moment. Choosing exploits the reward as well, and with 32 images the judgement falls to 0.34. The trained model needs no additional images for each sign. Which way is better thus depends on the number of images in the choice and on how many signs will be drawn, and Lecture 4 shows how to calculate this for a published case (see Lecture 4 §6).

A plan for a training of one’s own follows from these points. First measure the untrained model with guidance. Draw a few groups and look at their rewards. Name what the reward does not see, and measure it from the beginning. Then test the best of a few images. Train only if this is not good enough or too expensive for the number of images that you need. Use a penalty, or let a person judge stored states, and train more than once. Lecture 4 works out this plan (see Lecture 4 §8).

## 11. Open questions

- **A fair comparison of the methods.** Policy gradients, reward gradients, and training on pairs have been compared only in parts, by authors of one of them, and mostly with a single training for each setting. A comparison by an independent group with equal computing time would show which differences are real.
- **The right starting noise.** For images, Flow-GRPO reports better results with different starting noise in a group. For video, DanceGRPO reports stable training only with shared noise. The explanation in §7, that it depends on the property to be learned, is ours and has not been tested directly.
- **The weight of the KL penalty.** It is chosen by trial and by looking at scores that were not rewarded. A rule that sets it in advance, from the known errors of a reward, would be useful.
- **Guidance and training together.** Guidance is part of the training in some studies and switched off in others. How much of a reported gain replaces guidance, and how much is added to it, is seldom separated. Lecture 3 discusses two studies in which training and guidance can at least be compared (see Lecture 3 §2 and §3).
- **Variety.** Several studies describe that images for one prompt become alike, and few of them measure it. A reward for a single image cannot protect it (see Lecture 3 §3 and Lecture 4 §2).

## 12. Check yourself

**Explain**

1.  The reward of a text reader has no gradient. Why can it still train a generator?
2.  A deterministic flow model is trained with the policy gradient of §2, without any added noise. Which two things are missing?
3.  Why does a random sampler for flow models need a correction, and what would happen without it?
4.  A KL penalty is added to the training of the sign. Nobody tells the training that filling letters are a fault. Why does the penalty reduce them all the same, and why does it not guarantee a good result?

**Estimate**

5.  A group of four signs contains two right ones, and $p = 0.30$. Calculate the advantages and the new share of right signs with a learning rate of 1.
6.  A model draws the right number of objects for a difficult prompt in 1% of its images. How many groups of 24 teach nothing? How could the reward be changed so that more of them become useful?
7.  In the one-dimensional flow, a step starts at $x_1 = 1.0$ with $h = 0.1$ and $a = 0.7$. Calculate the deterministic step and the centre of the random step.
8.  A model is trained with a reward of 1 for a right sign and 0 for a misspelled one, and with a KL penalty of $\beta = 0.5$. Which share of right signs can the training reach at best, if the untrained model has 30%?
9.  At one step, a flow model predicts a velocity of 2.0 without the prompt and 2.5 with it. Calculate the guided velocity for the weights 1 and 3. Which quality can improve, which can be lost, and what does guidance cost?
10. The clip range is $\varepsilon = 0.2$. A step belongs to an image with the advantage −1. Which value counts if its ratio is 0.7, and which if it is 1.3? In which of the two cases does the step still push the model?

**Diagnose**

11. A paper reports that its training raised GenEval from 0.24 to 0.92 on Stable Diffusion 3.5 Medium. Which comparison is missing?
12. The preference score of a training rises steadily. A colleague looks at eight images for the prompt “a dog on a beach” and finds the same dog in the same place eight times. Which scores would not have shown this, and what should be measured?
13. A video model was trained on a score for visual quality. The score rose, and all other quality scores stayed equal or rose slightly. The videos look like photographs. What has probably happened?

**Decide**

14. Three wishes are discussed: floor plans that contain exactly the requested number of rooms, images in the manner of one photographer, of whom 5,000 captioned images are available, and images that are “more interesting”. For which of them would you train with a score, and what is missing for the others?
15. Three tasks are planned: signs with a correct phone number, images in a more pleasing style with an available network that scores the style, and the use of 100,000 old comparisons between pairs of images. Choose a method for each.
16. You have money for 200 processor hours. The untrained model reaches 60% on your check, and 80% are needed. What do you test first?

**Research**

17. Explain with the density of the states why the correction in the random sampler of §5 has to contain the gradient of the logarithm of this density, and why the result holds for every noise strength.
18. The noise level is changed to $\sigma_t = \sqrt{2t/(1-t)}$, and the velocity is exact. Insert this into the centre of the random step, and collect the terms that contain the present state $x_t$ directly. What happens to its influence near $t = 1$, and what does this mean for the starting noise?

Answers

1.  The reward multiplies the gradient of the log-probability, and only this second factor is computed by backpropagation. The reader is used as a number, once for each image.
2.  No step has a probability that could be raised, since the next state is certain. In addition, all images from one starting noise are equal, so a group with shared noise has equal rewards. With different starting noise the rewards differ, but the first problem remains.
3.  Each step expects a state with a certain amount of noise. Added noise without a correction accumulates, and the states leave the distribution for which the velocity was trained. The images would become noisy or distorted.
4.  Filling letters are rare in the untrained model, so making them frequent creates a large distance, and the penalty charges for it. The penalty would act in the same way against a rare outcome that is wanted, and with a small weight the reward still wins. It knows how unusual an outcome is, and not how good.
5.  The mean is 0.5 and the standard deviation 0.5, so the advantages are 1, 1, −1, and −1. The mean of the products is (2 × 0.7 + 2 × 0.3)/4 = 0.5. The parameter moves from −0.85 to −0.35, and the share rises to 41%.
6.  All 24 images are wrong with a probability of 0.99²⁴ = 79%, so about four groups in five teach nothing. A partial score distinguishes images that are nearly right. The counting reward of Flow-GRPO is of this kind, since it falls with the difference between the counted and the requested number. An easier version of the prompt or a larger group also helps.
7.  The velocity is 1.0 + 0.6 = 1.6, and the deterministic step leads to 0.84. The correction is 2.1²/2 × 1.0 = 2.2, and the centre of the random step is 1.0 − 0.1 × (1.6 + 2.2) = 0.62. The standard deviation is 0.66 as before.
8.  The weights are 0.30 × e² = 2.22 and 0.70, so the share is 2.22/2.92 = 76%.
9.  The weight 1 gives 2.5, the ordinary prediction with the prompt. The weight 3 gives 2.0 + 3 × 0.5 = 3.5. The agreement with the prompt can improve, and the variety of the images can fall. The network is evaluated twice in every step, and nothing is trained.
10. For the ratio 0.7 the two values are −0.7 and, with the ratio cut to 0.8, −0.8. The smaller one is −0.8. It does not depend on the ratio any more, so the step gives no gradient: the bad step has already become less probable. For the ratio 1.3 the values are −1.3 and −1.2. The smaller one, −1.3, still depends on the ratio, and the step pushes the model to make itself less probable.
11. The starting value is that of the model without guidance. With guidance the same model reaches 0.63, so the training has to be compared with this value. If the trained model is used without guidance, it also needs only one evaluation per step, which is a real advantage that the paper could state.
12. Every score of a single image, including the preference score and GenEval, can be high for each of the eight images. A measure of the difference between images for the same prompt is needed, compared with the untrained model.
13. The motion has probably decreased, since it was not rewarded and still pictures often look better. The amount of motion should be measured, as in the study of §7. That the videos look like photographs could also be a wish of the prompts, so the untrained model has to be shown the same ones.
14. The floor plans suit a score: many plans are right, and a program can count rooms, if its counting has been checked on generated plans. For the photographer, the wanted property is contained in the example images, and ordinary training on them states it more completely than a score. For the third wish the judgement itself is missing. First one has to find out whether several judges agree at all, since a score that they do not share would train the taste of its author.
15. The phone number can be checked by a program without a gradient, which calls for a policy gradient or another method that needs only the score, with a partial score for single digits. The style score is a network, so its gradient can be used, with a measurement of variety and an early stop. The old comparisons call for training on pairs. In all three cases guidance and the best of several images are tested first.
16. First test the guidance weight and the best of a few images, which needs hours and no training. If each image succeeded independently with a probability of 60%, the best of two would reach 84% with a perfect check, at twice the cost for each image. Real prompts are not alike, and some fail nearly always, so the value has to be measured. If the cost of each image matters more, a training is considered. The repeated trainings of §6 needed 416 and 956 hours, more than this budget. Newer methods report fewer hours (see Lecture 2 §4).
17. Noise of strength $\sigma$ changes the density by $\frac{\sigma^2}{2}\Delta p$, which equals the effect of a velocity of $-\frac{\sigma^2}{2}\nabla\log p$. The opposite velocity cancels this change everywhere. Both terms contain the same factor $\sigma^2/2$, so they cancel for every strength, also if it changes with time. This holds for an exact velocity and infinitely small steps.
18. The correction is $\frac{\sigma_t^2}{2t} = \frac{1}{1-t}$ times $x_t + (1-t)v$, so the bracket becomes $2v + \frac{x_t}{1-t}$ and the centre $\left(1 - \frac{h}{1-t}\right)x_t - 2hv$. If the step is small compared with $1-t$, the factor in front of $x_t$ lies between 0 and 1, and it is the smaller the nearer $t$ is to 1. With ever smaller steps, the product of these factors from the noise to any later time tends to zero. The starting noise is thus forgotten and replaced by fresh noise, and in the limit of small steps the image no longer depends on it. This schedule is called memoryless, and Lecture 2 explains why it matters for the goal of the training (see Lecture 2 §5).

## 13. Limits of the evidence

**In short.** The calculations of this lecture concern two invented cases that are far simpler than any image. Nearly all published results come from the authors of the method, from one training for each setting, and from automatic scores. They show that a rewarded score can be raised strongly. They seldom show what people think of the images, or what a simpler way would have reached.

- **Our examples explain and prove little.** The sign has four outcomes, and we chose the values that lead to the exploited reward. The flow has one number and an exact velocity. Both show how the method works and what can happen, and not how often it happens.
- **Single trainings.** Flow-GRPO, DanceGRPO, and the study of generators with a few steps (§5) give no spread between repeated trainings. The study of reward gradients in §8 repeats each training three times, and one further study repeats its own method. Small differences between methods are therefore uncertain.
- **Authors who test their own method.** This holds for the gains that §6 to §8 report. Five kinds of results come from another group: the evaluation of the published Flow-GRPO models, the hours of a repeated training, the comparisons with the best of four images, the loss of motion with DanceGRPO, and the loss of variety with a reward gradient. Each of these groups proposes a method of its own.
- **Automatic scores.** GenEval, PickScore, and the video scores are models with errors of their own. Judgements by people are reported for Diffusion-DPO with numbers and for DanceGRPO without numbers.
- **Guidance is seldom stated.** Flow-GRPO does not say whether its starting value includes guidance. We infer it from the table of the later study, in which the same model reaches the same value with guidance.
- **One generator dominates.** Most numbers concern Stable Diffusion 3.5 Medium.

**To remember.** Take from this literature the order of magnitude of a gain and the kind of loss that accompanied it. Do not take from it a ranking of methods.

Table of evidence

| Result                                                                        | Source                     | Kind of evidence                                | Runs and check                                 |
|:------------------------------------------------------------------------------|:---------------------------|:------------------------------------------------|:-----------------------------------------------|
| One group raises the share of right signs from 30% to 40%                     | ours                       | calculation                                     | exact                                          |
| Reward rises, judgement falls for the sign                                    | ours                       | training of an invented case                    | 100 trainings, values chosen by us             |
| 60 updates raise the share in the small flow to 85%                           | ours                       | training of an invented case                    | 100 trainings                                  |
| GenEval 24% without and 63% with guidance                                     | Zheng et al. 2025          | evaluation of a public model                    | one table                                      |
| Guidance reduces variety                                                      | Domingo-Enrich et al. 2024 | evaluation of the authors’ own base model       | repeated tests, small spread                   |
| GenEval 63% to 95%, text 59% to 92%                                           | Liu et al. 2025b           | authors’ own method                             | one training each, separate test prompts       |
| GenEval 63% to 54% after training on preference                               | Zheng et al. 2025          | published models evaluated by a competing group | one model                                      |
| 416 and 956 processor hours                                                   | Xue et al. 2025b           | repetition by a competing group                 | one training each                              |
| Best of eight better than the completed training with a penalty, for the sign | ours                       | calculation                                     | exact, values chosen by us                     |
| Best of four 0.546, DDPO 0.437, and best of four 0.524, Diffusion-DPO 0.467   | Singhal et al. 2025        | authors of a competing method                   | different rewards, four images for one         |
| Prompt following on FLUX 0.66 to 0.56                                         | Xue et al. 2025            | authors’ own method                             | one training                                   |
| Motion 53% to 13%, with a higher learned motion score                         | Guo et al. 2026            | competing group, reward for visual quality      | one training                                   |
| Variety 56.5 to 27.4 with a reward gradient                                   | Domingo-Enrich et al. 2024 | competing group                                 | 3 trainings, compared with the untrained model |
| Preferred in 70% and 65% of the comparisons                                   | Wallace et al. 2023        | authors’ own method                             | paid judges, two sets of prompts               |
| Text accuracy of generators with few steps                                    | Li et al. 2026             | authors’ own method                             | one training each                              |

## Further reading

- Black et al., *Training diffusion models with reinforcement learning* (2023): the clearest account of the generation as a sequence of decisions, with examples of exploited rewards (Black et al. 2023).
- Liu et al., *Flow-GRPO* (2025): the study of §6, with the derivation of the random sampler in its appendix (Liu et al. 2025b).
- Xue et al., *DanceGRPO* (2025): the study of §7, for larger models and video (Xue et al. 2025a).
- Clark et al., *Directly fine-tuning diffusion models on differentiable rewards* (2023): training through the gradient of a reward, including its side effects (Clark et al. 2023).
- Wallace et al., *Diffusion model alignment using direct preference optimization* (2023): training on pairs of images, with judgements by people (Wallace et al. 2023).
- The lecture “Training with rewards and preferences” of the series on chest CT treats the same methods for language models that write reports.

## References

- Ahmadian et al. 2024. Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs. https://arxiv.org/abs/2402.14740
- An et al. 2026. VGGRPO: Towards World-Consistent Video Generation with 4D Latent Reward. https://arxiv.org/abs/2603.26599
- Black et al. 2023. Training Diffusion Models with Reinforcement Learning. https://arxiv.org/abs/2305.13301
- Choi et al. 2026. Rethinking the Design Space of Reinforcement Learning for Diffusion Models: On the Importance of Likelihood Estimation Beyond Loss Design. https://arxiv.org/abs/2602.04663
- Clark et al. 2023. Directly Fine-Tuning Diffusion Models on Differentiable Rewards. https://arxiv.org/abs/2309.17400
- Domingo-Enrich et al. 2024. Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control. https://arxiv.org/abs/2409.08861
- Esser et al. 2024. Scaling Rectified Flow Transformers for High-Resolution Image Synthesis. https://arxiv.org/abs/2403.03206
- Fan et al. 2023. DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models. https://arxiv.org/abs/2305.16381
- Ghosh et al. 2023. GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment. https://arxiv.org/abs/2310.11513
- Guo et al. 2026b. LC-GRPO: Bridging Train-Inference Gap for Flow-Based GRPO with Langevin Correction. https://arxiv.org/abs/2608.05600
- Kirstain et al. 2023. Pick-a-Pic: An Open Dataset of User Preferences for Text-to-Image Generation. https://arxiv.org/abs/2305.01569
- Lee et al. 2023. Aligning Text-to-Image Models using Human Feedback. https://arxiv.org/abs/2302.12192
- Li et al. 2026c. Flow-Map GRPO: Reinforcement Learning for Few-Step Flow-Map Generators via Anchored Stochastic Composition. https://arxiv.org/abs/2607.00535
- Liu et al. 2025a. Understanding R1-Zero-Like Training: A Critical Perspective. https://arxiv.org/abs/2503.20783
- Liu et al. 2025b. Flow-GRPO: Training Flow Matching Models via Online RL. https://arxiv.org/abs/2505.05470
- Luo et al. 2025c. EditScore: Unlocking Online RL for Image Editing via High-Fidelity Reward Modeling. https://arxiv.org/abs/2509.23909
- Pinto et al. 2023. Tuning computer vision models with task rewards. https://arxiv.org/abs/2302.08242
- Rafailov et al. 2023. Direct Preference Optimization: Your Language Model is Secretly a Reward Model. https://arxiv.org/abs/2305.18290
- Schulman et al. 2017. Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347
- Shao et al. 2024. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. https://arxiv.org/abs/2402.03300
- Singhal et al. 2025. A General Framework for Inference-time Scaling and Steering of Diffusion Models. https://arxiv.org/abs/2501.06848
- Song et al. 2020. Score-Based Generative Modeling through Stochastic Differential Equations. https://arxiv.org/abs/2011.13456
- Uehara et al. 2024. Fine-Tuning of Continuous-Time Diffusion Models as Entropy-Regularized Control. https://arxiv.org/abs/2402.15194
- Wallace et al. 2023. Diffusion Model Alignment Using Direct Preference Optimization. https://arxiv.org/abs/2311.12908
- Wang et al. 2026g. WorldCompass: Reinforcement Learning for Long-Horizon World Models. https://arxiv.org/abs/2602.09022
- Xu et al. 2023. ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation. https://arxiv.org/abs/2304.05977
- Xue et al. 2025a. DanceGRPO: Unleashing GRPO on Visual Generation. https://arxiv.org/abs/2505.07818
- Xue et al. 2025b. Advantage Weighted Matching: Aligning RL with Pretraining in Diffusion Models. https://arxiv.org/abs/2509.25050
- Zheng et al. 2025a. DiffusionNFT: Online Diffusion Reinforcement with Forward Process. https://arxiv.org/abs/2509.16117
