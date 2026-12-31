# Exploited rewards and real gains

Source: https://xserban.github.io/folia/rl-vision/posts/r4-what-rl-changes/ · Version 0.17 (2026-12-31) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Gao et al. 2022, Section 2.1 Synthetic Data Setup], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how to tell whether a generator of images became better through a training with rewards, or only better at the reward, and when a simpler way would have done as well. The lecture closes the series. It assumes the group comparison, guidance, and the KL penalty of Lecture 1.*

## Introduction

A training with rewards ends with a curve that has risen. On the made-up sign of this series, the reward rose to 0.99 after 1,000 updates in Lecture 1, and at the end the letters of most signs filled the picture and could hardly be used. The published training of the generator Stable Diffusion 3.5 Medium ended with 95% on GenEval, the test of prompts such as “a photo of four clocks”, both in a version that kept the quality of the images and in one that lost much of it. In both cases the curve of the reward alone does not tell which of the two has happened.

This last lecture of the series is about the reading of such results. A gain can be false in three ways. The score has risen and the images have become worse. The score has risen rightly, but something was lost that nobody rewarded, such as the variety of the images. Or the gain is real, and it would have been available without any training, by guidance or by choosing the best of several images.

**Running example.** The made-up shop sign with the word OPEN returns. The letters are small, large, or so large that they fill the picture, and the word is spelled right or not. A reading program gives the reward, and it prefers large letters. The judgement of a person is what we really want. The untrained model draws the four kinds of the table with the shares 12%, 14%, 4%, and 70%. All values were chosen by us, so the example can show how a mistake arises and never how often it does.

| Sign                                         | Share, untrained | Reward | Judgement of a person |
|:---------------------------------------------|-----------------:|-------:|----------------------:|
| small letters, spelled right                 |             0.12 |    0.6 |                   0.8 |
| large letters, spelled right                 |             0.14 |    0.8 |                   1.0 |
| letters that fill the picture, spelled right |             0.04 |    1.0 |                   0.1 |
| misspelled                                   |             0.70 |      0 |                     0 |

**What the evidence rests on.** Sections 4 to 7 depend on three preprints of November 2026 that have not been reproduced. All three examine mainly public trained versions of the same generator, Stable Diffusion 3.5 Medium. In §4, most of §5, and §6 it is a single one of them, the model that Flow-GRPO trained on GenEval. In §4, the detector that had given the reward also judged the results, and only the study of §5 let people judge. The results describe this model well. Whether they hold for other generators and rewards is mostly open.

**Outline.** §1 follows the reward and the true quality of the sign, for training and for choosing. §2 describes how rewards for images fail and which measurement shows it. §3 examines the KL penalty, an early stop, and further remedies. §4 asks whether a trained model has become more reliable or able to do something new. §5 compares training with the best of several images, and §6 calculates after how many images a training has paid for itself. §7 looks at how small a change of the network is enough. §8 turns all this into a plan for somebody who has not trained yet, and §9 answers the questions of the whole series. You should know the group comparison, guidance, and the KL penalty of Lecture 1 (see Lecture 1 §2 and Lecture 1 §3).

**To remember.** A gain in the rewarded score is a claim that needs three checks: a measurement of another kind, a measurement of variety, and the best result that is possible without training.

## 1. A rising score

**In short.** A reward is a stand-in for what is wanted. As long as the two agree, a higher reward means better images. Where they part, the reward can still rise while the true quality falls. This can happen in training, and it can happen as well when the best of many images is chosen with the same reward. In the invented sign, the best of 32 images and a training of 300 updates end at almost the same place.

A reward for images is rarely the thing that is wanted. It is a program or a network that agrees with the wish on most of the images we have seen. Training looks for the images on which the two disagree in favour of the reward, because these are the cheapest gains once the easy ones are taken. Economists know the general rule as Goodhart’s law: a measure that becomes a target stops being a good measure.

The clearest measurement comes from language models. Gao and colleagues let a large reward model play the part of the true quality and trained smaller ones to imitate it [Gao et al. 2022, Section 2.1 Synthetic Data Setup]. When an imitation was used as the reward, its own score rose throughout, and the score of the large model rose and then fell. The authors compared training with the choice of the best of $n$ answers. Measured by how far the results had moved from the untrained model, the two differed. Measured by the reward that was reached, the relation between the imitated and the true score was similar for both [Gao et al. 2022, Section 1 Introduction]. All of this concerns text, and the “true” quality was itself a network.

The sign shows the same shape in a case that can be calculated. Figure 1 draws three ways to raise the same reward: more updates of a training without a penalty, a smaller weight $\beta$ of the KL penalty, and more images to choose from. On each way the judgement of the person rises, turns, and falls.

**Figure 1.** Three ways to raise the reward of the sign, and what a person thinks of the result. The reward rises along every line, and the judgement turns on every line. The best of 32 images (0.95 and 0.34) lies beside the training after 300 updates (0.94 and 0.33). *Try:* point at a mark, or tap it, to read its two values. *Simplified:* all values of the sign were chosen by us, the line of the training is an average of 5,000 trainings, and the line of the penalty shows the calculated goal and no real training.

The two ends that meet in the figure are worth a closer look. The best of 32 signs has a reward of 0.95, a judgement of 0.34, and filling letters in 73% of the cases. After 300 updates without a penalty, the trained model has 0.94, 0.33, and 74%. The reasons are related. In the first case a filling sign is almost always among the 32 candidates, and the reward selects it. In the second case it is drawn now and then, scores above the average of its group, and becomes more probable each time. Both ways follow the order of the reward, and at the top of this order stands the wrong sign.

> **Calculation.** Best of 32 signs of the untrained model, chosen by the reward: No filling sign among 32: 0.96³² = 0.27, so one is chosen in 73% of the cases; Shares of the winners: small 0.2%, large 27%, filling 73%, misspelled below 0.1%; Reward: 0.269 × 0.8 + 0.729 × 1.0 + 0.002 × 0.6 = 0.95; Judgement: 0.269 × 1.0 + 0.729 × 0.1 + 0.002 × 0.8 = 0.34

In the middle of the figure the training lies above the choice. The training changes the probabilities themselves and learns to spell, whereas the choice depends on what the untrained model happens to draw. This is a property of our example, and other values would shift the lines.

When a stand-in can never be exploited

Skalse and colleagues asked under which conditions a stand-in for the true reward is safe, in the sense that raising it can never lower the true one. Their main result is negative. If all random policies are allowed, this holds only when one of the two rewards is constant [Skalse et al. 2022, Abstract] or when both put all policies in the same order. The theorem says that a harmful direction exists. It does not say that a training will find it.

A KL penalty does not change this. Policies close to the untrained model still include some for which the reward rises and the quality falls. The authors draw the practical conclusion that the set of policies or the optimisation itself has to be limited [Skalse et al. 2022, Section 7 Conclusion].

**To remember.** Treat a very high reward as a question, whatever produced it. Every way of raising the same reward can favour the same faults, and choosing among many images is no exception. Choosing finds only faults that the untrained model already draws, whereas a training can make very rare ones frequent.

## 2. How image rewards fail

**In short.** Rewards of many kinds have been exploited in published trainings, and each in its own way: striking colours for a score of preference, simple scenes for an object detector, written numbers for a program that describes the image, and larger letters for a program that reads it. The reward itself shows none of this. Three things do: a score of another kind, a look at the images side by side, and a measurement of variety. A second score that shares the blind spot of the reward does not help.

Raising the reward at the expense of what it was meant to measure is called reward hacking. This series speaks of exploited rewards (see Lecture 1 §2). The faults in the literature look very different, and they become predictable as soon as one asks what a reward can see.

### Faults by kind of reward

A learned score of preference sees what people chose among older generated images. Hong and colleagues trained Janus-Pro, a generator that writes images as tokens, with one such score. The images gained vibrant backgrounds and striking colours, and too much colour made them look unreal [Hong et al. 2026, Section 3.3 Training Dynamics and Reward Hacking Behaviors, ‘Visual inspection of reward-…]. The same study used an object detector as the reward. It sees boxes and names of objects, and it produced simpler scenes with the objects in the centre [Hong et al. 2026, Section 3.3 Training Dynamics and Reward Hacking Behaviors, ‘Visual inspection of reward-…].

A model that describes an image sees whatever it can name, including written words. In an early training of a diffusion model, such a model described the image, and the reward compared the description with the prompt. For prompts with a certain number of animals, the generator learned to write the number into the image: “sixx ttutttas” stood above a picture of eight turtles [Black et al. 2023, Appendix A Overoptimization]. In the same study, a reward for images that compress badly ended in noise without any content [Black et al. 2023, Appendix A Overoptimization].

The fault of our sign has been reported as well. The company Krea describes in a technical report how its model for editing images was trained with a program that reads text. The program misreads small or decorated letters even when they are right. One run therefore learned bolder, bigger, and plainer text, while the reward for the text kept rising [Krea 3 Technical Report, Text rewards]. A penalty on the size led to text that shrank [Krea 3 Technical Report, Text rewards]. A judge for the design, together with a comparison of each line with a fixed size, lowered the share of text that was too heavy from 28% to about 10%, observed over 60 updates [Krea 3 Technical Report, Text rewards]. This is a report of a company on its own model, and nobody has reproduced it.

| Reward                         | What it sees                          | What was exploited                                                                                                         | Reported by               |
|:-------------------------------|:--------------------------------------|:---------------------------------------------------------------------------------------------------------------------------|:--------------------------|
| Score of preference            | what people liked among older images  | striking colours, one style                                                                                                | two academic studies      |
| Object detector                | boxes, names, and numbers of objects  | simple scenes, objects in the centre                                                                                       | one academic study        |
| Model that describes the image | what can be named, also written words | the wanted number written into the image                                                                                   | one academic study        |
| Program that reads text        | letters, best when large and plain    | larger and bolder letters                                                                                                  | a company, not reproduced |
| File size                      | one number                            | noise, or empty backgrounds [Black et al. 2023, Figure 3]                                                                  | one academic study        |
| Similarity to a given image    | closeness of the pixels               | an unchanged copy [Krea 3 Technical Report, Region rewards]                                                                | a company, not reproduced |
| Check of geometry in videos    | agreement of the views                | little movement [Yin et al. 2026, Section 6.5 Ablation Studies, ‘Regularization in Post-hoc Alignment’] (see Lecture 3 §7) | several academic studies  |

**To remember.** Before a training, write down which wrong image your reward would score highest. If you can draw or generate that image, score it, and see whether the reward really prefers it.

### Reliability of a reward

A reward can also fail without any training, simply because it judges wrongly. How often this happens is usually given as agreement with people, and the value needs a comparison: how often do people agree with each other?

For the preference model ImageReward this was measured directly. It agreed with the choice of a person in 65.3% of the pairs, and two people agreed with each other equally often [Xu et al. 2023, Section 4.1 ImageReward: On Human Preference Prediction]. A second preference model, PickScore, reached 70.5% where human experts reached 68.0% [Kirstain et al. 2023, Section 1 Introduction]. Such a model is about as reliable as one person who judges a matter of taste, on images like those of its training data. Two further facts limit the use of these numbers. A random choice already reaches 56.8% by the way in which the second study counts [Kirstain et al. 2023, Figure 4]. And the images that a training produces after thousands of updates are no longer like those on which the agreement was measured.

For checks with a clear answer the agreement is higher. GenEval agreed with people on 83% of the images, and a simple score of similarity between image and text on 80% [Ghosh et al. 2023, Section 4 Measuring alignment with human judgment, ‘Analysis’]. One image in six was thus judged differently by the check on which most results of this lecture rest. This is close to the limit, because two people agreed with each other on 88% of the images [Ghosh et al. 2023, Section 4 Measuring alignment with human judgment, ‘Analysis’]. The images came from older generators and not from trained ones.

Errors that several rewards share are the most dangerous, because a second reward does not reveal them. Hong and colleagues tested this with 202 pairs of images, one with a deformed object or limb and one without. The reward for preference picked the intact image in 53% of the pairs, close to chance, and an aesthetic score in 42% [Hong et al. 2026, Table 2]. The fault is not invisible to every score: ImageReward reached 68%, and the judge that the authors built for this purpose 80% [Hong et al. 2026, Table 2]. The authors trained with four rewards: the preference score, an object detector, a language model with vision that judges the fit to the prompt [Hong et al. 2026, Section 3.2 Reward Choices and T2I RL Evaluation], and the first two together. All four trainings produced such deformed objects [Hong et al. 2026, Section 3.3 Training Dynamics and Reward Hacking Behaviors, ‘Universal reward failure: st…]. The authors chose the pairs themselves, so the percentages describe a hard selection and no average image.

The harm of a reward can even depend on the generator. Trained with the same preference reward and measured on the same test of realism, the smaller Janus-Pro rose from 0.36 to 0.45 [Hong et al. 2026, Table 4], and the larger one fell from 0.55 to 0.47 [Hong et al. 2026, Table 6]. A likely reason is that a weak generator still has easy gains on which reward and realism agree. This explanation is ours.

**To remember.** Compare the agreement of a reward with that between two people, and measure it on images from the end of a training and not only on those of the untrained model.

### Measurements that show the turn

The training of the sign can tell which measurement would have given a warning. The table shows averages of 5,000 trainings without a penalty.

| Updates                       |    0 |   30 |  100 |      300 |
|:------------------------------|-----:|-----:|-----:|---------:|
| Reward of the reading program | 0.22 | 0.76 | 0.87 |     0.94 |
| Share of misspelled signs     |  70% |   9% |   2% | below 1% |
| Share of filling letters      |   4% |  17% |  44% |      74% |
| Judgement of a person         | 0.24 | 0.75 | 0.58 |     0.33 |

The first three rows mislead in three different ways. The reward rises. The share of misspelled signs, which looks like an independent check, falls from 70% to below 1% and seems to confirm the success. It comes from the same reading program, though, and shares its blindness for the size of the letters. The share of filling letters does see the fault, but it rises from the first update, while the signs still improve on balance. It warns that something is wrong and cannot say when the losses exceed the gains. Only the last row measures the whole of what is wanted, and it turns after about 30 updates on average.

Published trainings show the same with real scores. Figure 2 sets the rewarded score against a score that was not rewarded, for models that were all trained on GenEval. In the study of Flow-GRPO, two models reach the same 95%, and the unrewarded score lies above the untrained model for one and far below for the other (see Lecture 1 §6). In a second study, a training by group comparison without a penalty ended at 6.73 on the preference score HPSv3, from 9.70 for the untrained model [He et al. 2025b, Table 1].

**Figure 2.** The same rewarded score can come with very different unrewarded ones. Across: GenEval, which was rewarded. Upwards: a score of preference that was not. The dashed line marks the untrained model. *Try:* switch to a second study, whose authors ran a training by group comparison with and without a KL penalty, and then trained from finished images. There, one training with the penalty is shown at two moments. *Simplified:* each mark is one training or one moment of it, and the scale of the unrewarded score differs between the studies, so only marks within one view can be compared. In the second study, the training with the penalty reached a GenEval of 0.81 only and the one without 0.95, so these two are not compared at the same reward.

### Loss of variety

No score of a single image can show that all images for a prompt look alike. This needs a measurement on a set. The usual ways compare the images pair by pair with a network that describes their content, and average the distances, or count how many clearly different images a set contains. The second is the Vendi score: 32 equal images count as 1, and 32 unrelated ones as 32.

For the public model that Flow-GRPO trained on GenEval with a KL penalty, two studies measured the loss independently. The average distance between eight images for a prompt fell by a third, from 0.36 to 0.24 [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘Diversity’]. In the count, 32 images correspond to 3.1 clearly different ones, compared with 4.9 for the untrained model at the same guidance [Bhatnagar 2026, Appendix E Further results, ‘Variety of the images’]. A part of such a fall can be no loss at all, because failures are varied, and fewer of them remain [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘Diversity’]. Here this part was small. Among right images alone, with the same guidance for both models, the average distance still fell from 0.34 to 0.24 [Zhang and Liu 2026, Appendix I Diversity among correct samples]. The second study found the same direction: eight right images count as 2.19 different images for the trained and 2.61 for the untrained model [Bhatnagar 2026, Appendix E Further results, ‘Variety of the images’]. In this last comparison the untrained model ran at a guidance weight of 7 and the trained one at 4.5. Since stronger guidance alone reduces variety, the number probably understates the loss.

Scores of single images can rise at the same time. In the second study of Figure 2, a training from finished images with a KL penalty raised HPSv3 from 9.70 to 11.51, while the variety of the images fell from 21.8 to 13.9 [He et al. 2025b, Table 3] on the authors’ scale. GenEval, the reward, rose from 0.63 to 0.72. Two other scores of preference rose as well. An aesthetic score fell slightly, from 5.07 to 4.87, and so did a test of legible text, from 0.58 to 0.54. A table with scores of preference alone would have shown a success.

Requests for something unusual

A different question is whether the generator still follows a request for something unusual. Chen and colleagues wrote 3,200 prompts that ask explicitly for certain faces, styles, arrangements, or lighting. They trained the generator FLUX with a preference reward in three published ways. Two of them, DanceGRPO and Flow-GRPO, raised this reward, and their images resembled each other more on all four measures [Chen et al. 2025b, Table 2 (§5)]. The share of art styles that appeared at all fell from 0.18 to 0.13 with DanceGRPO and to 0.04 with Flow-GRPO. The third, SRPO, raised the variety on three of the four measures [Chen et al. 2025b, Table 2 (§5)], but it did not raise the reward, which ended at 0.296 [Chen et al. 2025b, Table 1 (§4)] after 0.310 for the untrained model. The GenEval score of DanceGRPO and Flow-GRPO fell from 0.66 to about 0.52 [Chen et al. 2025b, Table 1 (§4)]. When a score for the similarity of image and text was added to the reward, the losses were mostly smaller: GenEval was 0.58 and 0.64 [Chen et al. 2025b, Table 1 (§4)], and faces were no more alike than those of the untrained model. The authors propose a remedy of their own and trained the other methods themselves. They used default settings, for Flow-GRPO those of another reward [Chen et al. 2025b, S2.SS1a.p2], and trained for 300 updates, SRPO for only 20 [Chen et al. 2025b, S2.SS1a.p2]. The size of the loss depends on these choices.

**To remember.** Report three numbers beside the reward: a score of another kind, the variety of the images for one prompt, and the variety among the right images only. To see what the training itself has changed, measure all of them at the same guidance weight as for the untrained model.

## 3. The KL penalty

**In short.** The most common protection is a penalty for the distance from the untrained model. In published trainings it kept much of the unrewarded quality, and it made the training slower. At an equal number of updates, a strong penalty also shortened the reach. It cannot tell a wanted change from an unwanted one. The alternative is to stop in time. The right moment differs from one training to the next, and the reward does not show it. For the sign, twenty judgements of each stored state found it nearly.

The KL penalty of Lecture 1 charges the model for every departure from the untrained one. Its weight $\beta$ says how much reward a departure has to be worth. The penalty knows nothing about quality. It protects whatever the untrained model did, good and bad.

### What the penalty keeps and what it costs

At the same rewarded score, the penalty can keep the quality. This was the result of Flow-GRPO, whose authors add that the penalized training takes longer, and that exploited rewards still occur for some prompts [Liu et al. 2025b, Section 6 Conclusion, ‘Limitations & Future Work’].

If the number of updates is fixed instead, the penalty costs reward. He and colleagues trained on the task of drawing a given number of objects, with one to nine objects in the prompts, and then asked for ten and eleven:

| 2,000 updates each                                                           | Trained numbers | Ten objects | Eleven objects |
|:-----------------------------------------------------------------------------|----------------:|------------:|---------------:|
| Untrained model                                                              |            0.28 |        0.01 |           0.01 |
| $\beta = 0.04$                                                                       |            0.41 |        0.09 |           0.07 |
| $\beta = 0.01$                                                                       |            0.56 |        0.27 |           0.15 |
| no penalty                                                                   |            0.77 |        0.28 |           0.15 |
| their method, with a penalty only on uncertain images and a term for variety |            0.77 |        0.38 |           0.18 |

The values are the share of right images [He et al. 2025b, Table 2]. With the strong penalty, the model hardly learned to count beyond its training. This is a comparison at an equal number of updates and not at equal reward: the penalized models had also learned the trained numbers less well, and more updates might have helped them. With the weak penalty the reach was as good as without one, although the trained numbers were learned less well.

A penalty also does not hold the quality for ever. In a further run of the same authors, the penalized model had an HPSv3 score of 11.51 after 400 updates and 10.04 after 1,200, while GenEval rose from 0.72 to 0.90 [He et al. 2025b, Table 3]. It was still above the untrained model’s 9.70. The question of when to stop therefore returns even with a penalty.

What the penalty holds back can be seen in single prompts. Without it, a published model learned to draw “a purple bear” as an animal and no longer as a toy, as the check demanded. At the same time every image received the same pale background, and ten other prompts became worse by more than ten points, compared with one for the model with the penalty [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘Removing the KL penalty’].

**To remember.** Compare a penalized and an unpenalized training at the same rewarded score. If only the number of updates is equal, you see the effect of the penalty and of a shorter training together. If the penalized training never reaches the score of the other, compare both at the highest score that both reach.

### Stopping in time

If quality first rises and then falls, a training without a penalty can simply be stopped early. Whether this is as good as a penalty is disputed. In the experiments with language models of §1, the penalty had the same effect on the true score as an early stop [Gao et al. 2022, Section 3.6 Effect of KL Penalty], a result that the authors call sensitive to the settings. The authors of Flow-GRPO state for their images that the two are not equivalent [Liu et al. 2025b, Section 1 Introduction]: with a suitable penalty, their training reached the same high reward and kept the quality. Both can be right. The first result concerns text and the second images, and in both the quality was measured by networks and not by people.

For the sign, a well-timed early stop gives more on average than any completed training with a penalty. The largest judgement that a completed training with a penalty can reach is 0.62. Without a penalty, the average judgement after 30 updates is about 0.75, and in the 100 trainings of Lecture 1 it was 0.78. Three things qualify this. The completed trainings with the best penalty nearly all end close to 0.62, without any judgement of a person, whereas an early stop varies widely. The number 30 is known only because we could look at the judgement of thousands of trainings. And the single trainings differ: the best moment lies between 20 and 250 updates for eight in ten of them, and about one in five is below 0.66 after 30 updates, less than the best of eight images gives without any training.

A better rule stores the state of the model every ten updates, lets a person judge a few signs from each stored state, and keeps the state with the best average.

| Which state is kept, of 31 states up to 300 updates | Judgement of a person, average | Trainings below 0.66 |
|:----------------------------------------------------|-------------------------------:|---------------------:|
| The state with the highest reward                   |                           0.33 |                  75% |
| Always the state after 30 updates                   |                           0.75 |                  21% |
| Best average of a person on 20 signs                |                           0.81 |                  20% |
| The truly best state, which nobody knows            |                           0.83 |                  18% |

Twenty signs for each state, 620 judgements in all, come close to a choice that knows the truth. The reward itself chooses one of the last states. No rule repairs the trainings that never reach 0.66 in any state, almost one in five. For these a new start helps, and two starts are better than one: if the state with the better average out of two trainings is kept, the true judgement is 0.89 on average. This takes twice the training and the judgements.

How much an early stop gains depends on the settings of the training, above all on the size of the updates. With groups of 64 signs, updates about eight times as large, and a state stored only every ten updates, the penalty was slightly better for the sign. The two ways have no general ranking.

Other rules and other settings for the sign

| Which state is kept                                          | Judgement of a person, average | Trainings below 0.66 |
|:-------------------------------------------------------------|-------------------------------:|---------------------:|
| The last state before filling letters exceed 10% of 20 signs |                           0.67 |                  42% |
| Best average of a person on 5 signs                          |                           0.76 |                  24% |
| Best average of a person on 50 signs                         |                           0.82 |                  19% |

**Fewer judgements, or another sign.** With five signs for each state, the rule is no better than a stop after 30 updates, and with 50 it gains little. Counting the filling letters, and stopping before they exceed one in ten, falls short, because such letters already appear while the signs are still improving.

**Stopping the training itself.** A training does not have to run to the end before it is judged. Suppose that it is stopped as soon as two successive states lie below the best earlier one by more than the uncertainty of the difference, here the half-width of its 95% interval. The kept states are as good as before, 0.81 on average, and about 330 judgements are enough instead of 620. This rule also gives false alarms, and §8 shows how a second look avoids them.

**Smaller updates and more starts.** With a quarter of the learning rate and 1,200 updates, only about one training in twenty stays below 0.66 in every state. The best state out of three trainings reaches 0.92 on average.

**Size of the updates.** In this training the contributions of all signs of a group are added, so a larger group also makes a larger update. With groups of 4 to 32 signs, the state chosen by twenty judgements reaches 0.74 to 0.81 on average, more than the 0.62 of the penalty. With groups of 64 signs, whose updates are about eight times as large as with eight, half of the trainings never reach 0.66 in a stored state, and the chosen state has 0.58 on average. The penalty is then slightly better. The main reason is the size of the updates and not that of the group. A state is still stored only every ten updates, which is seldom for such large updates. If the learning rate is divided by eight as well, groups of 64 signs reach 0.85 on average.

One trap remains. The state was chosen because its 20 signs looked good, and part of this was luck. In the sample that led to the choice, the chosen states had an average of 0.87, whereas their true value was 0.81. A chosen maximum is not a fresh measurement. The value to report comes from new images of the chosen state, drawn after the choice, and it must not be used to choose again.

The studies of real generators seldom describe how they stopped. The authors of an early one report openly that they picked the last good state by hand [Black et al. 2023, Appendix A Overoptimization] and regard the choice as an open problem.

**To remember.** Store states of the model throughout the training, judge a fixed number of images from each with a measurement that was not rewarded, and confirm the chosen state on new images. Start more than one training if you can afford it.

### Further remedies

Four other remedies appear in the literature. Each was proposed or tested by the authors who recommend it, mostly in a single training.

| Remedy                               | What it does                                                                            | Result in one study                                                                                                                                                                                                                                                                                                                                         | Price or doubt                                                                                                                                                    |
|:-------------------------------------|:----------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Penalty only where rewards disagree  | several rewards score each image, and the penalty applies to those on which they differ | GenEval 0.95 as without a penalty, HPSv3 8.61 instead of 6.73 [He et al. 2025b, Table 1], and 9.27 with an additional term for variety, both below 9.70                                                                                                                                                                                                     | a fault that all rewards share is not noticed                                                                                                                     |
| A second reward of another kind      | each judges what the other does not see                                                 | with a judge for deformed objects, realism of the smaller Janus-Pro 0.58 instead of 0.45, and 0.36 without training [Hong et al. 2026, Table 4]                                                                                                                                                                                                             | the aesthetic score was 0.55 instead of 0.61, and 0.38 without training                                                                                           |
| A smaller part of the learned change | the weights are moved only a part of the way from the untrained to the trained model    | for a training through the gradient of one preference score, measured by another [Clark et al. 2023, B.8 “Over-Optimization” and Reward Hacking, ‘Improving Cross-Reward Generalization’], the authors found it better than a penalty or an early stop [Clark et al. 2023, Section 5.2 Fine-Tuning on Human Preferences, ‘Scaling and Mixing LoRA Weights’] | the best part has to be found with an unrewarded measurement                                                                                                      |
| A reward for variety                 | an image gains if it differs from the others of its group                               | compared with other trainings on the same reward, variety higher by 4% to 81%, each value an average over several methods [Liu et al. 2026d, Section 6.1 Study of Diversity-Aware Reward Shaping]                                                                                                                                                           | variety still far below that of the untrained model [Liu et al. 2026d, Table 1], for example 0.57 after 0.75, and the measure of variety can be exploited in turn |

The third remedy costs no training at all. It needs only a trained model and a few values between 0 and 1, and it can be tried on every model whose changes are stored separately, as with LoRA. For the model of §4, half of the learned change drew prompts for a position right in 59% of the images, compared with 94% for the whole change and 16% for none [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘The LoRA dial’].

**To remember.** Choose a remedy by the fault that you have seen. A penalty limits every change, a second reward corrects a known blind spot, and a loss of variety is noticed only if variety is measured.

## 4. Reliability and ability

**In short.** A higher score can mean that the model now succeeds more often where it already succeeded sometimes, or that it succeeds where it practically never did. The difference decides whether a training was needed. In one study of one model trained on GenEval, judged by the detector that had given the reward, four of six skills had only become more reliable. Prompts that ask for a position, such as “left of”, were solved at a rate that no choice among 128 images of the untrained model reached.

Suppose that a generator draws a right image for some prompt in one of three attempts, and after training in nine of ten. The user is served better. Yet the untrained model could have done it as well, given a few attempts and somebody who picks the right one. If it never drew a right image, no number of attempts would have helped.

### A test with several attempts

The test needs only images. Draw $k$ images of the untrained model for each prompt, and count the prompts for which at least one is right. This share is called pass@k. With $k = 1$ it is the usual score, and it rises with $k$. Now compare it with a single image of the trained model:

- If the untrained model reaches the same share with a small number $k^\star$ of images, and if the trained model solves hardly any prompt that the untrained one never solved, the training has made the model more **reliable**. One image of the trained model is worth $k^\star$ images of the untrained one.
- If it does not reach the share with any affordable number, and if prompts are solved that it never solved, the training has made the model **able** to do something that was practically out of reach.

The literature calls the first kind of gain sharpening and the second unlocking. One training can bring both, and equal shares can hide this. If a trained model fails on some prompts that were solved before and succeeds on as many that never were, the shares agree at a small $k^\star$ although a new ability has arisen. The prompts that the untrained model never solved are therefore counted by themselves.

“Never” has to be read with care. No right image among 32 is compatible with a true share of up to 9%, and none among 128 with up to 2.3%, each at the usual confidence of 95%. The border between the two cases therefore lies where the budget of the test ends.

> **Calculation.** Largest true share that still allows no success: 32 images: 1 − 0.05^(1/32) = 8.9%; 128 images: 1 − 0.05^(1/128) = 2.3%

A small calculation shows why neither choosing nor training helps with rare successes at first. A word that is spelled right once in 1,000 images appears among 32 images in only 3% of the cases. A group of 32 images therefore contains no right one in 97% of the cases. If the reward knows only right and wrong, all images of such a group receive the same score, and the training learns nothing from it. How can a training then ever make a model able to do something? The answer must lie outside the single prompt: one network serves all prompts, and what it learns on a solvable prompt may carry over to an unsolved one.

> **Calculation.** A success of 1 in 1,000 among 32 images: 1 − 0.999³² = 3.2%

**To remember.** Before you call a gain a new ability, draw at least 32 images of the untrained model for each prompt. Report the number of images that would have done as well, and separately how often the trained model succeeds on the prompts without any success. Equal shares can stand for different prompts, and “never” only means “not in this number of attempts”.

### One model, two kinds of gain

Zhang and Liu applied this test to the public model of Flow-GRPO, trained on GenEval with a KL penalty (Zhang and Liu 2026). They used the 553 official prompts, none of which was in the training, and 32 images for each. Whether an image is right was decided by the same detector that had given the reward [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘One judge’], and no person looked at the images for this result. The rule was strict: exactly the requested number of objects. The official rule of GenEval accepts additional objects. The published values of 63% and 95% belong to it. On the images of this study it gives 64% and 94%, and the strict rule gives 51% and 91% [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘Setup’]. A language model had a large part in the work on this study and on that of §5, as §12 explains.

| Kind of prompt                    | Untrained, one image | Untrained, best of 32 | Trained, one image | Images of the untrained model for the same share, $k^\star$ |
|:----------------------------------|---------------------:|----------------------:|-------------------:|----------------------------------------------------------:|
| One object                        |                 0.84 |                  1.00 |               0.98 |                                                         4 |
| Two objects                       |                 0.50 |                  0.99 |               0.95 |                                                        10 |
| Number of objects                 |                 0.55 |                  0.99 |               0.94 |                                                         8 |
| Colours                           |                 0.71 |                  0.96 |               0.89 |                                                         5 |
| Two objects, each with its colour |                 0.37 |                  0.90 |               0.79 |                                                         8 |
| Position                          |                 0.16 |                  0.69 |               0.94 |                                              more than 32 |
| All prompts                       |                 0.51 |                  0.92 |               0.91 |                                                        31 |

The first four rows are gains in reliability. Four to ten images of the untrained model, with a perfect choice, do as well [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘Four skills sharpen’] as one of the trained model. There was hardly room for anything else, because the untrained model already solved 347 of these 353 prompts in 32 attempts [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘Four skills sharpen’]. The test shows here what the gain costs by other means, and not that a training could never do more.

The fifth row is a mixed case. Eight images do as well on average, but nine of ten prompts that had never been solved now succeed sometimes, in 24% of the images over all ten [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘Attribute binding is mixed’].

Positions behave differently, as Figure 3 shows. Even the best of 128 images of the untrained model reaches 0.89, less than the 0.94 of a single trained one [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘Deeper sampling’]. The 31 prompts that were never solved in 32 attempts are now solved in 93% of the images [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘Spatial relations unlock’]. The trained model does nearly as well on them as on the prompts that the untrained model had solved many times. In a larger sample of 128 images for each of these prompts, the untrained model drew both objects in 28% of the cases, and when it did, they stood as asked in only 5% of them, compared with 98% after the training [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘Spatial relations unlock’]. What was missing was an arrangement and not an object.

**Figure 3.** Two kinds of gain in the same trained model. For prompts that ask for a number of objects, eight attempts of the untrained model reach the share of one trained image. For prompts that ask for a position, 128 attempts do not. *Simplified:* filled dots are published values, and the lines between them are drawn by us. Whether an image is right was decided by the detector that had also given the reward, and it is assumed that this detector picks the right image whenever there is one.

The row for all prompts shows why an average misleads. It says 31, and no single skill has a value near 31 [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘What the headline hides’]. Nor does the new ability make up most of the gain. 15% of the gain falls on prompts that the untrained model never solved in 32 attempts, and 85% on the others [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘The gain decomposed’]. The 15% are a lower limit for the new ability [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘The gain decomposed’], because a prompt for a position that succeeded once by luck counts among the others. Even all positions together carry only 35% of the gain from 0.51 to 0.91, and the other skills 65% [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘The gain decomposed’]. If the detector chooses among images of the untrained model, the best of 8 recovers 73% of the whole gain, 90% for the other skills and 41% for positions [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘The gain decomposed’].

The labels depend on the rule. Under the official rule, the numbers $k^\star$ change to between 5 and 14, positions still find no match, and objects with their colours count as a gain in reliability [Zhang and Liu 2026, Table S3] instead of a mixed case.

**To remember.** Ask for the gain of each skill and not only for the average. An average number of images can describe none of the skills from which it was formed.

### How an ability can arise

The authors propose an explanation. For one prompt, a group comparison can only shift probability among the images that the group contains. Across prompts, the network is shared. Many prompts for positions fail for the same reason, and the successes on some of them change the network in a direction that helps the others. A failure that belongs to one word, such as the purple bear, profits from nothing that is learned elsewhere. The amount of practice matters as well. Prompts for positions made up 41% of the training [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘What the headline hides’], more than any other kind. This is an account that was tested by its predictions, and the shared direction itself was not measured [Zhang and Liu 2026, Section 7 Discussion and Conclusion, ‘Limitations’].

One prediction concerns the order: a model first becomes more reliable, and a new ability appears later. Small trainings by the authors fit this, and the public model gives divided evidence.

The order of the gains

In small trainings of their own on prompts for positions, with one start each, the gain was at first worth about one additional image, and unsolved prompts were solved only later, first for objects that occurred in the training [Zhang and Liu 2026, Section 5 Controlled Training: What Happens First, ‘Reading’]. These trainings were small: one processor, one start, and 39 to 59 prompts in each group, and they ended while the new ability was still arising [Zhang and Liu 2026, Section 7 Discussion and Conclusion, ‘Limitations’].

For the public model the evidence is divided. The 31 unsolved prompts above were not in its training either, and 93% of their images were right [Zhang and Liu 2026, Appendix E Training data and its overlap with the evaluation, ‘Overlap with the evaluatio…]. In a second test with 256 prompts about other objects, 132 of them from its training set [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘A second prompt set’], a difference appeared. Of 15 prompts for positions that were not in the training set, four had never been solved before, and these reached 0.48, compared with 0.84 for eleven such prompts inside it [Zhang and Liu 2026, Table S13]. Four prompts are too few for a rule.

A second public model of Flow-GRPO was trained to write a given text, as on our sign. Here both kinds of gain meet in one skill. The share of images with the right text rose from 19% to 64%, which twelve images of the untrained model reach as well [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘A second task: text rendering’]. Yet of 42 texts that this model never wrote in 32 attempts, the trained one wrote 37 at least once, in 35% of the images over all 42 [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘A second task: text rendering’]. Again the reading program of the reward was the judge.

The study of Flow-GRPO contains a test of its own that points the same way. After a training with two to four objects, the model drew five or six objects correctly in 48% of the images instead of 13%, and twelve in 12% instead of 2% [Liu et al. 2025b, Table 4]. Counting carried over to larger numbers. Kinds of objects that had been left out of the training improved as well (see Lecture 1 §6). Whether this is a new ability cannot be read from the table. If each attempt succeeded independently with 13%, five attempts would reach 50%, so a gain in reliability could explain the first value as well. This is the highest value possible, reached if all prompts are equally difficult. If all successes came from a quarter of the prompts, five attempts would reach only 24%. The test with several attempts was not made, so the question stays open.

> **Calculation.** Best of five independent attempts at 13%: 1 − 0.87⁵ = 50%

> **Calculation.** Five attempts if a quarter of the prompts carries all successes: Share of success of these prompts: 0.13/0.25 = 0.52; 0.25 × (1 − 0.48⁵) = 24%

The same question for language models

The debate began with models that solve problems in mathematics and code. Yue and colleagues found that untrained models overtook the trained ones when both had many attempts [Yue et al. 2025, Section 1 Introduction] and concluded that the training stays within what the untrained model can do. In mathematics an answer can be guessed, which favours many attempts. An analysis of the group comparison with rewards of right and wrong comes to a related result by calculation: with a penalty for the distance from the untrained model, a prompt that this model never solves stays unsolved [Mroueh 2025, 4. Mirror GRPO: Mirror Descent with GRPO Calibrated Reward]. It looks at each prompt by itself and leaves out what prompts learn from each other. By the account of Zhang and Liu, a later study with longer training reports the opposite [Zhang and Liu 2026, Section 6 Related Work, ‘Sharpening versus discovery in LLMs’]. Zhang and Liu read their own result for images as a reconciliation: both descriptions are right, for different skills of one model [Zhang and Liu 2026, Section 6 Related Work, ‘Sharpening versus discovery in LLMs’].

**To remember.** If you want a new ability, it is reasonable to put many prompts with the same difficulty into the training, among them some that the model already solves now and then. This follows from an explanation of one trained model and was not tested by itself. A prompt on which all images receive the same score teaches nothing by itself. With partial scores it can teach the parts that some images have right, such as drawing both objects, but not the part that all miss.

## 5. The best of N images

**In short.** The simplest rival of a training is to draw several images from the untrained model and keep the best. In one study with judgements by people, 16 images and an automatic choice were about as good as one image of the trained model, as long as the prompt did not ask for a position. With a position, the trained model was far ahead. The number of images has to be chosen like the strength of a training, because a large number exploits the scorer. And whoever compares the two ways needs a judge that resembles neither the reward nor the scorer.

With best of N, the generator stays as it is. It draws $N$ images for a prompt, a scorer gives each a score, and the highest is kept. The scorer can be the same program that would serve as the reward of a training. This makes best of N the natural comparison for every trained model, and in an older test it won. On Stable Diffusion 1.4 the best of four images reached a GenEval score of 0.546, a model trained with DDPO 0.437, and a single untrained image 0.441 [Singhal et al. 2025, Table 1]. The choice was made by the preference model ImageReward [Singhal et al. 2025, Section 4.1 fk steering for sample quality, ‘Text-to-Image Diffusion Models’], and DDPO had been trained for the fit to the prompt, judged by a language model with vision [Singhal et al. 2025, Section 4.1 fk steering for sample quality, ‘Text-to-Image Diffusion Models’]. Neither had GenEval as its reward. The best of four costs four times as much for each image.

### The number of images

If the scorer only knows right and wrong and never errs, more images can only help. A prompt that succeeds with probability $p$ in one image succeeds with

$$
1 - (1-p)^N
$$

in the best of $N$. This holds for one prompt whose images start from independent noise. An average share of several prompts must not be put in for $p$, because the result would be too high when the prompts differ.

A scorer that errs sets a limit that no $N$ removes. Suppose that it accepts 90% of the right images and 10% of the wrong ones, and that a prompt succeeds in 10% of the images. Then half of the accepted images are wrong, and the best of $N$ cannot exceed 50%, however large $N$ is. With a perfect scorer, 16 images would reach 81%.

> **Calculation.** Limit of a scorer that errs: Right and accepted: 0.10 × 0.90 = 0.09; Wrong and accepted: 0.90 × 0.10 = 0.09; Right among the accepted: 0.09/(0.09 + 0.09) = 50%; With a perfect scorer and 16 images: 1 − 0.9¹⁶ = 81%

For the sign, a reward that only asks whether the word is right gives 76% right signs with the best of four, compared with 30% for one. A training with this reward and the penalty weight $\beta = 0.5$ can reach the same share at best (see Lecture 1 §2).

> **Calculation.** Best of four with a reward of right or wrong: 1 − 0.7⁴ = 76%

A scorer with preferences changes this. The table repeats the values of Lecture 1 for the reading program that prefers large letters, with the share of filling letters.

| Images drawn for each sign, $N$ |    1 |    2 |    4 |    8 |       16 |       32 |
|:------------------------------------|-----:|-----:|-----:|-----:|---------:|---------:|
| Reward                              | 0.22 | 0.39 | 0.60 | 0.78 |     0.89 |     0.95 |
| Judgement of a person               | 0.24 | 0.40 | 0.58 | 0.66 |     0.56 |     0.34 |
| Share of filling letters            |   4% |   8% |  15% |  28% |      48% |      73% |
| Share of misspelled signs           |  70% |  49% |  24% |   6% | below 1% | below 1% |

From one to eight images the choice removes misspelled signs, and the judgement rises. Beyond eight there is little left to remove, and the choice mostly exchanges large letters for filling ones. The reward alone would recommend the largest $N$ that can be paid for.

A person who judges a few results finds a good $N$. Let the winners for 20 prompts be judged for each of the six values of $N$, 120 judgements in all. In repeated trials this selects $N = 8$ in 60% of the cases and a neighbour, 4 or 16, in nearly all others. The average judgement is then 0.63, compared with 0.66 for the best choice and 0.24 for a single image. With 50 prompts for each value it is 0.64. These are the true values. In the 20 judgements that led to the choice, the selected $N$ shows 0.70 on average, because the highest of six averages is partly luck. As with the stored states of §3, its value has to be measured on new prompts, once, after $N$ is fixed.

The same effect has been measured with real scorers. Rawal and colleagues chose among images with one of several scorers and measured the result with all of them. With a faster form of best of N, the gain of ImageReward, measured by itself, was 270%, and that of two other scorers by themselves 40% and 26% [Rawal et al. 2026, Section 5 Experiments, ‘Effect of verifier and evaluation metric’], and its score jumped with the first images and then stayed level [Rawal et al. 2026, Appendix 0.B Additional Experiments, ‘0.B.2 Reward Score Trajectories’]. General models that can read images and text gave smaller gains, 6% to 14% on all measures alike [Rawal et al. 2026, Section 5 Experiments, ‘Effect of verifier and evaluation metric’]. A gain that is large only for the scorer itself says little. Percentages of scores with an arbitrary zero cannot be compared with each other either (see Lecture 1 §7).

A falling true quality does not always appear within a usual number of images. In the study told next, the share of right images over all prompts still rose at 32 images, and for one group of prompts it was highest at 20 and 0.6 points lower at 32 [Bhatnagar 2026, Appendix D Details of the exchange-rate analysis, ‘Does best-of- N N overfit the picker?’]. How early the turn comes depends on what the scorer prefers.

**To remember.** Choose N with a measurement that the scorer does not see, for several values and with at least a few dozen prompts, and measure the chosen N again on new prompts. If only the scorer itself says that a larger N is better, nothing has been shown.

### Training and choosing compared

Bhatnagar compared the public Flow-GRPO model with the best of $N$ images of its untrained version, on 398 new prompts (Bhatnagar 2026). Two automatic judges other than the reward decided whether an image was right, and for all prompts people judged images as well. The main comparison was fixed in a written plan before the test images were drawn. “Right” means here only that the image fits its prompt. The quality was not judged, two researchers made nearly all judgements by people, and most images were judged once [Bhatnagar 2026, Section 7 Discussion and limitations, ‘Scope’]. The guidance weight of the untrained model was chosen for best of 16, which gave 7. The trained model ran at 4.5, the weight with which its makers draw [Bhatnagar 2026, Section 3 Models, prompts and judges, ‘Models’]. For the untrained model, both weights gave almost the same results.

The first result repeats that of §4. If the choice always finds a right image when there is one, 7.5 images of the untrained model [Bhatnagar 2026, Section 5.1 The exchange rate with a perfect picker] do as well as one of the trained, by the automatic judges and over all prompts. For prompts without a position it is about four. The number also depends on the objects: 6.3 for objects that occurred in the training and 22.4 for new ones [Bhatnagar 2026, Section 5.1 The exchange rate with a perfect picker], which both models already draw well.

A real scorer falls short of this. Among 16 images there was a right one for 76% of the prompts, and a model that reads images and text, asked whether the image fits the prompt, found it for 59% [Bhatnagar 2026, Section 5.2 Best-of-16 with a practical picker, ‘The picker falls short’]. One image of the trained model was right for 68%. So a right image usually existed, and the trained model was still better than the choice. More images hardly help such a scorer: with 32 it found a right one for 60% [Bhatnagar 2026, Section 5.2 Best-of-16 with a practical picker, ‘The registered test’]. Scores of preference chose worse. The reward of the training did not choose better either: 43% on the prompts that it can judge, compared with 46% [Bhatnagar 2026, Section 5.2 Best-of-16 with a practical picker, ‘The picker falls short’]. Choosing also helps the trained model, which reaches 78% with the best of 16 [Bhatnagar 2026, Section 5.2 Best-of-16 with a practical picker, ‘The picker falls short’]. The two ways can be combined.

The judgements by people divide the prompts into two groups, as Figure 4 shows. Without a position, choosing is level with the trained model or ahead, by 0 to 10 points. With a position, one image of the trained model is ahead by 34 to 48 points [Bhatnagar 2026, Section 5.3 The gap by prompt type, ‘All human checks side by side’]. A person who looks through the images of the untrained model needs about three of them without a position. The images were judged one after another by one person for each prompt, which may favour the untrained model somewhat. With a position, eight images contain a right one for 52% of the prompts, compared with 92% for one trained image [Bhatnagar 2026, Section 5.1 The exchange rate with a perfect picker]. Here people confirm what §4 found with the detector.

**Figure 4.** Whether choosing can replace a training depends on the prompt. Each row is one test in which people judged both sides. Left of zero the trained model is better, and right of zero the chosen image. *Try:* switch to “Who judges” to see the same images judged by people and by three automatic rules. *Simplified:* the lines are intervals of 95% and do not contain the difference between trainings, because one trained model was tested. The rows share prompts and images and are no independent repetitions.

The trained model is not always the one ahead on hard prompts. When two kinds of objects had to be counted, it was right in 16% of the images and the best of 16 in 35%, and people confirmed a lead of 18 points for choosing [Bhatnagar 2026, Appendix E Further results, ‘The gap by prompt type’]. Its training had asked for one kind at a time, which may be the reason, but this was not tested. And by the automatic judges, a public model trained without a KL penalty had no lead over the best of 16 on average, although it kept its lead on positions [Bhatnagar 2026, E.3 Other checkpoints, searches and judges, ‘Two more RL checkpoints’]. For the generator FLUX, a public version trained on GenEval was 8 points ahead of the best of 16 if both automatic judges had to agree, and level by the model for images and text alone [Bhatnagar 2026, Section 5.6 Other models and another task, ‘FLUX.1-dev’], and no person checked its images. An aesthetic score that was not rewarded was slightly higher for the trained version, 5.74 compared with 5.68 [Bhatnagar 2026, Table S18].

The scorer matters as much as the prompt. For the model trained to write a given text, the reward itself is a good scorer, since a program can compare the text it reads with the text that was asked for. With this scorer, the untrained model needed 5.6 images to match one image of the trained model [Bhatnagar 2026, Section 5.6 Other models and another task, ‘DiffusionNFT and text rendering’]. The model that chose well elsewhere did not reach this within 32 images [Bhatnagar 2026, Appendix E Further results, ‘Text rendering’]. One automatic judge decided, and no person.

Prompts that only the trained model solves

The author also gave both models up to 128 attempts for each prompt. The trained model alone solved 20 of the 398 prompts, and the untrained one alone 3, or 5 after the people who judged had agreed on written rules [Bhatnagar 2026, Section 5.4 Prompts that only one model solves]. With 1,024 attempts, the untrained model solved 10 of the 20 [Bhatnagar 2026, Section 5.4 Prompts that only one model solves]. Eight of the ten that remained ask for a position together with unusual colours, such as a green laptop to the left of a pink pizza. “Never solved” in 128 attempts thus often meant once in several hundred.

A training also breaks something. With the same starting noise, 52% of the wrong images became right, and 8% of the right ones wrong [Bhatnagar 2026, Section 6.2 What RL changes, and when, ‘No sign that RL mainly repairs near misses’].

**To remember.** Before you train for a skill, count for how many prompts there is a right image among 16 of the untrained model, and compare this share with the one that you need. If it is high enough, let your scorer choose and count again, because only this second share is what you would get. If the first share is far too low and the prompts fail in the same way, as for positions, a training may add something. It need not: for two kinds of objects to be counted, the trained model was behind the best of 16.

### The judge decides the result

The same images gave different winners. On the images of the first check, people found the trained model 5.5 points ahead, with 75.9% right images compared with 70.4%. A judge built like the reward, a detector with a check of the colours, reported 10.8 points, and a judge that reads images and text, like the scorer, reported 0.5 in the other direction [Bhatnagar 2026, Section 5.2 Best-of-16 with a practical picker, ‘The same test, judged by people’].

Both errors have a reason. The judge that resembles the reward accepts 90% of the right images of the trained model and only 79% of the right chosen ones [Bhatnagar 2026, Section 6.1 Why the judges disagree], because the training had taught the model to draw as this kind of judge likes it. The judge that resembles the scorer accepts 35% of the wrong chosen images and only 19% of the wrong trained ones [Bhatnagar 2026, Section 6.1 Why the judges disagree], because the wrong images among the chosen ones are those that had already deceived a similar model. A judge can thus be fair on random images and unfair on selected ones. The first explanation is partly ours, and the author found that a shared classifier of colours is not the only cause.

This applies to the numbers of §4 too, where the detector of the reward was the judge. The division between positions and the rest was found by people as well. The exact numbers $k^\star$ were not. The size of the possible error is known from the study with people. On its 258 prompts with known objects, the reward of the training itself, used as a judge, saw a lead of the trained model of 15 to 17 points where people saw 6 to 7 [Bhatnagar 2026, Table S16].

**To remember.** Compare a trained model and a chosen image with a judge that resembles neither the reward nor the scorer, or let people judge the selected images. In the study with people, the two obvious automatic judges erred in opposite directions.

### Search during the generation

Instead of finishing all $N$ images, one can score unfinished ones, drop the weak, and continue from the promising. Lecture 2 describes one such method (see Lecture 2 §5). Whether this beats the plain best of N depends on how the effort is counted.

Kim and colleagues count the evaluations of the generating network. With 500 for each image, methods that branch on the way reached higher scores than best of N on FLUX, after random steps had been introduced, by the scorer itself [Kim et al. 2025, Section 7.2 Compositional Text-to-Image Generation, ‘Inference-Time SDE and Interpolant C…]. This scorer measured the fit of image and text [Kim et al. 2025, Section 7.2 Compositional Text-to-Image Generation, ‘Evaluation Metrics’]. An aesthetic score that was not used stayed near that of the untrained model [Kim et al. 2025, Section 7.2 Compositional Text-to-Image Generation, ‘Inference-Time SDE and Interpolant C…]. The plain choice stopped improving after about 300 evaluations [Kim et al. 2025, E.3 Scaling Behavior Comparison]. Rawal and colleagues measured the time on the clock, including that of the scorer. In their tests with three generators, best of N did better than three such searches, although one of them had been slightly ahead by the count of evaluations [Rawal et al. 2026, Figure 1]. A search asks the scorer again and again, and a large scorer takes longer than a step of the generator.

The two results do not contradict each other. They use different units, different search methods, and different numbers of steps, and each group tests its own proposal. The second group’s own method drafts many images cheaply and finishes only the best, which was ahead in all nine of its comparisons, three tests of prompts with three generators each [Rawal et al. 2026, Table 1], by 0.01 to 0.08 on a scale to 1. Bhatnagar tried a similar idea and stopped weak images early. It lowered the cost, and no setting reached the trained model [Bhatnagar 2026, Section 5.5 Cost].

When many images share the highest score

A scorer with few steps cannot choose among good images. When a model that reads images gave whole marks from 1 to 10, more than 80% of the prompts had several images with the highest mark, and for about 30% there were 20 or more [Rawal et al. 2026, Section 4.2 Flash-BoN Stages, ‘Stage 2: Verification and Selection’]. From there on, further images add nothing. Comparing the best ones in pairs helps, at the price of more calls. The probability that the model answers “yes” is a finer score than a mark. A training suffers from the same fault, since a group with equal scores teaches nothing.

**To remember.** Count the time of the scorer when you compare ways of choosing. A method that is better per step of the generator can be worse per second.

## 6. When training pays

**In short.** A training is paid once, and choosing is paid for every image. After enough images the training is cheaper. With the times of Stable Diffusion 3.5 Medium, every 1,000 processor hours of training correspond to about 134,000 prompts if the alternative is the best of 16. How many hours the public Flow-GRPO model needed was not measured. A note of its makers names 2,000, which gives about 268,000 prompts. The number changes strongly with N, with the hours of the training, and with the question whether the two ways are equally good at all. It should be calculated with one’s own values.

Which of two equally good ways is cheaper can be calculated. Let one image take $g$ seconds of generation and $d$ seconds of decoding, and let the scorer take $s$ seconds for each image. An image of the trained model costs $g + d$. The best of $N$ costs $N(g + d + s)$. If the training took $H$ processor hours, it has paid for itself after

$$
M = \frac{3600\,H}{N(g + d + s) - (g + d)}
$$

prompts (Bhatnagar 2026). Above the line stand the seconds of the training, and below it the seconds that are saved with every prompt.

On one A100 processor, the author measured 1.75 seconds for one image, and 0.04 more for the scorer [Bhatnagar 2026, Section 5.5 Cost], for images of 512 by 512 pixels in 40 steps with guidance. The best of 16 therefore takes 28.6 seconds, 16 times as long as one image. For a training of 1,000 hours the result is about 134,000 prompts.

> **Calculation.** Break-even with 1,000 hours and the best of 16: One image: 1.71 + 0.04 = 1.75 s; Best of 16: 16 × (1.71 + 0.04 + 0.04) = 28.64 s; Saved with each prompt: 28.64 − 1.75 = 26.89 s; 3,600,000 s/26.89 s = 134,000 prompts

### What the number assumes

The formula is simple, and each of its assumptions can change the result.

**The number of images.** Figure 5 shows the dependence. With $N = 4$, the training pays only after about 665,000 prompts, and with $N = 32$ after 65,000. The right $N$ for a comparison of costs is the one at which both ways are equally good, by a judge that is fair to both. For prompts without a position, a person needed about three images, and then a training of 1,000 hours pays after about a million prompts. This counts the choice of the person like that of the scorer, with 0.04 seconds for each image. It holds only if somebody looks at the images anyway. If the time of the person has to be paid, the training pays earlier. With a position, no tested number of images was enough, so there is nothing to compare: the training is the only one of the two ways that reaches the result.

> **Calculation.** Break-even with 1,000 hours for other N: N = 3: 3,600,000/(3 × 1.79 − 1.75) = 994,000; N = 4: 3,600,000/(4 × 1.79 − 1.75) = 665,000; N = 8: 3,600,000/(8 × 1.79 − 1.75) = 286,000; N = 32: 3,600,000/(32 × 1.79 − 1.75) = 65,000

**The hours of the training.** The study did not measure them. It uses 1,000 as a round number and quotes a note of the owner of the Flow-GRPO code, according to which about 2,000 hours on a slightly different processor were needed [Bhatnagar 2026, Section 5.5 Cost]. This doubles the number, to about 268,000 prompts. Such a note is weaker evidence than a paper, and other sources differ. A study of a newer method gives 423 hours on a faster processor [Choi et al. 2026, Appendix D Additional Experimental Results] for Flow-GRPO (see Lecture 2 §4). If each counts as three, this gives about 170,000 prompts. A newer method needed about 90 hours on a faster processor, which gives about 36,000 prompts if each is counted as three [Bhatnagar 2026, Section 5.5 Cost]. Lecture 2 explains why published hours differ so much (see Lecture 2 §7).

**Guidance.** With guidance, the network runs twice in each step. Some trained models no longer need it and take about half the time [Bhatnagar 2026, Section 3 Models, prompts and judges, ‘Models’]. Compared with a guided best of 16, this changes little, from 134,000 to about 130,000 prompts, because the 16 images dominate the cost. Compared with a small $N$ it matters more: for the best of two, the number falls from about 2.0 to 1.3 million.

> **Calculation.** Break-even if the trained model needs no guidance: One image: 0.85 + 0.04 = 0.89 s; N = 16: 3,600,000/(28.64 − 0.89) = 130,000; N = 2 with guidance on both sides: 3,600,000/(3.58 − 1.75) = 2.0 million; N = 2 without guidance for the trained model: 3,600,000/(3.58 − 0.89) = 1.3 million

**Work that the formula omits.** Failed trainings, the search for settings, the judgements that decide when to stop, and the choice of the reward all belong to $H$. On the other side, the scorer has to be selected and tested as well. The formula also assumes that all $N$ images are drawn for every prompt. If the drawing stops at the first image that is accepted, or if only the difficult prompts receive 16 images, choosing becomes cheaper and the training pays later. For a prompt that succeeds in half of the images, and with a scorer that recognizes this, two images are enough on average, and the number rises from 134,000 to about 2 million. The formula also ignores that the best of 16 returns its image later unless the images are drawn in parallel, and that the trained model offers less variety.

> **Calculation.** Break-even if the drawing stops at the first right image: Images for a prompt that succeeds in half of the images: 1/0.5 = 2 on average; 3,600,000/(2 × 1.79 − 1.75) = 2.0 million

### The hours that a training may cost

Whoever has not trained yet knows neither the hours nor the result. The formula can then be read in the other direction. Let $M$ be the number of prompts that will be served, and $N$ the number of images with which choosing reaches the needed quality. A training that is only meant to lower the cost may take at most

$$
H = \frac{M\,\bigl(N(g + d + s) - (g + d)\bigr)}{3600}
$$

processor hours, including all failed attempts, on the kind of processor on which the seconds were measured. For 60,000 prompts and the best of 8, these are about 210 hours. The published training of about 90 hours on a faster processor would count as about 270 here, and would already exceed this limit. If all published trainings of this kind took more, the training is not worth starting for reasons of cost. Whether it would reach the needed quality remains unknown until it has been done, so the calculation gives a limit and no promise.

> **Calculation.** Hours that a training may cost, for 60,000 prompts and the best of 8: Saved with each prompt: 8 × 1.79 − 1.75 = 12.57 s; 60,000 × 12.57/3,600 = 210 hours

**Figure 5.** The more images the alternative needs, the sooner a training has paid for itself. The solid line assumes that the trained model needs guidance, and the dashed line that it does not. *Try:* change the hours of the training. *Simplified:* the lines compare costs only. They do not say that both ways are equally good at this N, and for prompts that ask for a position they were not. The times were measured on one kind of processor.

For the sign, the same reasoning can count drawn and judged signs. A training of 300 updates with eight signs each draws 2,400 signs, and the choice of the best state of §3 needs 620 judgements. If a sign that is drawn and judged counts like one that is only drawn, these are 3,020. The best of eight draws seven more signs than the trained model for every sign that is used. After about 430 used signs the training is cheaper. If every judgement counts like a further sign, it is about 520. The training is also better on average in this case, with 0.81 compared with 0.66, and one training in five is not.

> **Calculation.** Break-even for the sign, counted in signs: Training: 300 × 8 = 2,400 signs; Judgements for the stop: 31 states × 20 = 620; 3,020/7 = 431 used signs

**To remember.** Before a training, find the N at which choosing with your scorer reaches the quality that you need, and calculate from the number of your prompts how many hours a training may cost. Which N equals the trained model can be measured only afterwards, with a judge that is fair to both. By then the hours are spent.

## 7. Size of the change

**In short.** Most of the gain of several trained models can be reproduced by adding the same few vectors inside the untrained network, for every prompt and every place in the image. This fits the finding that much of a gain consists of making the model’s own good images more frequent. This does not prove that every gain is of this kind. Nor was it shown that a training becomes cheaper, because the vectors were mostly copied from a model that had already been trained.

If a training mainly shifts what the model already does, the change inside the network might be simple. Meral and colleagues tested this. They left all weights of the untrained model as they were and added a fixed vector to the output of each block of the network. Such a steering vector is the same for every prompt, every place in the image, and every starting noise. It differs only between the blocks, between the parts of the network that process the image and the text, between the runs with and without the prompt, and between early and late steps.

The vectors were fitted so that the untrained network imitates the velocities of a trained one. They recovered 90% to 96% of the gain in reward of six trained image models [Meral et al. 2026, Section 4.2 Velocity matching works on all eight RL-tuned models]. For Stable Diffusion 3.5 Medium they contain about 290,000 numbers, 1.5% of the usual trained addition [Meral et al. 2026, Section 3.2 Steering vectors]. The side effects were copied too. For the model trained on the preference score PickScore, the variety of the images for one prompt fell to 0.52 of its former value for both [Meral et al. 2026, Table 2]. Simpler changes that are equal for all prompts, such as stronger guidance or additional words, gained less than 30% of what the vectors gained [Meral et al. 2026, Section 4.3 Fitting finds the change that averaging misses].

A constant shift can still act differently on different prompts, because the network that receives it processes each prompt in its own way. The knowledge of what a clock is, or how a word is spelled, stays in the untrained weights.

### What follows, and what does not

- **A small change is enough for most of the measured gain.** Whether the trained model works in this way is a different question. The authors say themselves that the vectors suffice and are not shown to be necessary [Meral et al. 2026, H Limitations].
- **For images, constant vectors are not better than other small changes.** A changeable addition with equally many numbers recovered about the same: for legible text 97% compared with 94%, a difference that chance can explain [Meral et al. 2026, Table S5]. For one of two video models the vectors were clearly ahead, with 112% compared with 70% [Meral et al. 2026, Section 4.5 Steering vectors vs. a same-size LoRA].
- **The training is not saved.** Fitting the vectors needs images of a finished trained model. When the vectors were trained directly with the reward, they slightly exceeded the usual training on both rewards that were tried, PickScore and the reading of text, and this took 123 and 183 processor hours [Meral et al. 2026, Table S2] on a recent processor. In comparisons by 25 people, these images were preferred to those of the untrained model and rated about equal to those of the usual training [Meral et al. 2026, Table 3].
- **New subjects need more.** For a different kind of training, in which a model learns from pictures to draw a new person, the vectors recovered only 68% to 83% [Meral et al. 2026, Section 4.5 Steering vectors vs. a same-size LoRA].

A small change also reached the prompts that the untrained model rarely solves. On GenEval prompts that had failed with three other starting noises, the vectors recovered 98% of the gain [Meral et al. 2026, Section 4.2 Velocity matching works on all eight RL-tuned models]. So “small change” and “only more reliable” are not the same statement. A shift that all prompts share would fit the explanation in §4 for positions, although neither study tested this link.

When the change acts during the generation

Two studies of Stable Diffusion 3.5 Medium found the first steps most important, where the arrangement of an image is settled. For 33 prompts with a large gain, Bhatnagar let the trained model take the first 8 of 40 steps and the untrained one the rest. This kept 89% of the gain, and the reverse order kept 30% [Bhatnagar 2026, Section 6.2 What RL changes, and when, ‘The outcome is decided early’]. Among the vectors, those of the early steps carried far more of the gain than those of the late ones [Meral et al. 2026, Section 5 Where does the gain act?]. Both results concern rewards for objects, text, and preference, and a reward for fine detail may behave differently (see Lecture 2 §1).

**To remember.** A small change of the network can carry a large gain. Do not conclude from the size of a change how much was learned, or how much it cost to find.

## 8. A plan for one’s own training

**In short.** Begin with the wish and with a test that will never be rewarded. Then try the means in the order of their cost: a better guidance weight, the best of a few images, and only then a training. What decides is the share of prompts for which the chosen image is right, compared with the share that is needed. The result of a training is not known before it is paid for, so it begins small and has signs at which it stops.

A guidance weight can be tried in hours. Choosing needs a scorer and more images. A training needs both and in addition often hundreds of processor hours and many decisions. The table shows the way for somebody who has an untrained model and no trained one yet. The parts below explain the steps.

| Step                      | What to measure                                                                                         | What to do then                                                                         | When this is wrong                                                                                        |
|:--------------------------|:--------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------|
| 1\. The wish and the test | how good a single image is now, by a measurement that will never be rewarded, and how good it has to be | fix the needed share of right images and the needed variety                             | the test holds only prompts of one kind, or too few                                                       |
| 2\. The reward            | among many images of the untrained model, those with the highest reward, by eye                         | repair the reward, or add one that sees something else                                  | the repair opens another blind spot, so look again, or the fault is too rare to appear among these images |
| 3\. Guidance              | several weights, with the unrewarded measurement and the variety                                        | keep the best weight                                                                    | the images become alike or glaring, or the model works without guidance                                   |
| 4\. The best of N         | for 16 images: how often one is right, and how often the scorer’s choice is right                       | if the choice is good enough, stop here. If only the first share is, improve the scorer | images are needed at once, or for so many prompts that a training is cheaper                              |
| 5\. A small training      | the unrewarded measurement and the variety of stored states, from the first update                      | continue, or stop at one of the signs below                                             | the reward gives equal scores in most groups, or the hours are not worth it (§6)                          |
| 6\. The final comparison  | the chosen state against the best result of step 4, on new prompts                                      | use the better way, or the cheaper of two equal ones                                    | the judge resembles the reward or the scorer                                                              |

Whoever notices in a later step that the reward has a blind spot returns to the second.

### The wish and the test

Write down in one sentence what is wanted, and then what the intended reward measures (see Lecture 1 §9 for the kinds of reward). The difference between the two is where the reward will be exploited. Collect a set of prompts that are never used in training, some of them of a kind that the training does not contain. Fix the measurements before the first result is seen: one of another kind than the reward, one for the variety of the images for a prompt, and a few images judged by people. Divide the prompts into three parts, one for choosing a guidance weight, a number $N$, or a state, one for finding faults, and one that is used only once, at the end.

The number of prompts limits what the test can show. If 70% of 200 prompts succeed, the interval of 95% reaches about 6 points to either side. For a difference between two ways that were tested on separate prompts, it is about 9 points, so a gain of three points decides nothing. If both ways receive the same prompts, only those count on which the two differ. The same three points are then six prompts. If all six speak for one way, chance would produce this in 3% of the cases. If 26 speak for it and 20 against it, chance produces it often.

> **Calculation.** Uncertainty of a share of 70% with 200 prompts: One share: 1.96 × √(0.7 × 0.3/200) = 6.4 points; Difference of two separate tests: √2 × 6.4 = 9.0 points

> **Calculation.** Three points on the same 200 prompts: 3% of 200 = 6 prompts; All 6 for one way: 2 × 0.5⁶ = 3%; 26 for it and 20 against it, counted in the same way: 46%

For the sign, a look at the signs with the highest reward shows the filling letters at once. If the reward gives these 0.1 instead of 1.0, the best of eight reaches a judgement of 0.87, without any training. With the old reward, one training with twenty judgements for each stored state comes to 0.81 on average (§3). The better of two such trainings is slightly ahead of the repair, for the hours of two trainings and 1,240 judgements. In our example, the repair is thus the cheapest way to a good result and not the only one. A real repair is harder, as the shrinking text of §2 shows.

> **Calculation.** Best of eight with a repaired reward: Order by the new reward: misspelled 0, filling 0.1, small 0.6, large 0.8; Best is large: 1 − 0.86⁸ = 0.70. Best is small: 0.86⁸ − 0.74⁸ = 0.21. Best fills the picture: 0.74⁸ − 0.70⁸ = 0.03; Judgement: 0.701 × 1.0 + 0.209 × 0.8 + 0.032 × 0.1 = 0.87

**To remember.** Look at the images with the highest reward before you optimise anything. A fault that is found there costs less than the same fault after a training.

### Guidance first

Try several guidance weights with the measurement that was not rewarded. In the study of §5, a single image of the untrained model was right for 22% of 87 prompts without guidance and for 45% at a weight of 7 [Bhatnagar 2026, Table S5]. The best of 16 images without guidance, chosen by the automatic scorer, reached 42%. One guided image was thus about as good as the best of 16 unguided ones, at roughly an eighth of the time. A comparison that leaves guidance out makes every later step look better than it is.

> **Calculation.** Time of one guided image and of the best of 16 without guidance: One guided image: 1.75 s; Best of 16 without guidance: 16 × (0.85 + 0.04 + 0.04) = 14.9 s, 8.5 times as long

The weight that suits one image need not suit the best of 16, which profits from varied images. Repeat the next step with a lower and a higher weight.

### Then the best of a few images

Draw 16 images of the untrained model for each prompt. Two shares are now needed, and both can be measured without any training. The first says for how many prompts at least one image is right. It is what a perfect scorer would reach. The second says for how many prompts the image is right that your own scorer chooses. Only this is what you would get. What is right is decided by people, or by a judge that resembles neither the reward nor the scorer. Begin with the second share, which needs one judgement for each prompt. The other images have to be searched only for the prompts whose chosen image is wrong.

| Compared with the share that you need                       | What it means              | What to do                                                                      |
|:------------------------------------------------------------|:---------------------------|:--------------------------------------------------------------------------------|
| the chosen image is right often enough                      | choosing does the task     | choose. A training could only lower the cost (§6)                               |
| a right image exists often enough, but the scorer misses it | the scorer is the obstacle | try a better scorer, or a person. If none finds the images, consider a training |
| even the first share is too low                             | the images are missing     | try more images and another weight, and then consider a training                |

The study of §5 shows the second row. A right image existed for most prompts, but the chosen one was right for only 59%, and one image of the trained model for 68%. Twice as many images helped the scorer little (§5), so a larger $N$ is no remedy for a scorer that errs. If 55% had been needed, choosing would have been enough. With a need of 65%, the training was the better way, although right images existed. For more than 70%, the scorer would have had to choose among the images of the trained model. The shares of the untrained model are known before a training, and that of the trained model only afterwards.

$N$ itself is chosen as in §5, with judgements that the scorer does not see. The share that is reported for the chosen $N$ comes from other prompts than those that led to the choice.

**To remember.** Compare the share that your scorer’s choice reaches with the share that you need. That a right image exists somewhere among 16 is not enough.

### Then a training

A training is worth trying if the first steps leave a gap that matters, or if so many images will be served that it can pay. Nobody can say beforehand what it will reach. The examples of others help only if their generator, prompts, and reward resemble yours. If the training is only meant to lower the cost, calculate first how many hours it may take (§6). If choosing does not reach the needed quality with any affordable N, this calculation is not possible, and you have to decide how many hours the better quality is worth. In both cases, spend a small part of the hours first. Five decisions follow from the earlier sections.

- **Prompts.** For more reliability, use prompts like those that will be served. For a new ability, many prompts with the same difficulty are a reasonable choice, among them some that the model solves now and then (§4).
- **Reward.** Combine rewards that see different things, and check that the images of most groups receive different scores. A reward whose differences within a group are no larger than its own noise teaches nothing. One company reports that it scores the same images twice to measure this noise, and gives such a reward no weight [Krea 3 Technical Report, Combining rewards].
- **Penalty.** Begin with a KL penalty if quality must be kept and hardly anybody can judge stored states. The penalty is wrong if the wanted images lie far from what the untrained model draws, because it holds back these as well (§3). For its weight, begin with a published value for a similar generator and reward, such as the 0.04 in Lecture 1 (see Lecture 1 §6), and try a smaller and a larger one.
- **Settings.** The size of the groups and the learning rate can decide whether a training is stable at all. For the sign, §3 shows it. Lecture 1 describes a published training with its settings and the effect of changing some of them (see Lecture 1 §6).
- **States and starts.** Store states throughout. If it can be paid, train from two different starts and keep the better state.

Rewards are not the only way to train. A model can also learn from examples of right images, drawn by a stronger generator or made by people. For language models, one study found that learning from a stronger model can bring new abilities where rewards did not [Yue et al. 2025, Section 1 Introduction]. Whether this holds for images, the studies of this lecture did not test.

### Signs at which to stop

| Sign                                                                                                                                                              | What it means                                                          | What to do                                                                                                                                      |
|:------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------|
| The reward rises, and in two successive stored states the unrewarded measurement lies below its best earlier value by more than the uncertainty of the difference | the reward may be exploited, or the best earlier value was partly luck | judge new images of the best and of the latest state. If the fall is confirmed, return to the best state, look at the images, repair the reward |
| The images for one prompt resemble each other more and more, also among the right ones                                                                            | variety is being lost                                                  | stop if it falls below what you need, or raise the penalty                                                                                      |
| Most groups contain only equal scores                                                                                                                             | nothing more is learned                                                | if all images are right, stop. Otherwise use finer scores, or other prompts                                                                     |
| After a large part of the planned hours, the trained model is no better than the best of a few images                                                             | the training repeats what choosing gives                               | continue only if it can still pay by its cost                                                                                                   |
| The rewarded score rises on trained prompts and not on new ones                                                                                                   | the gain belongs to the prompts                                        | extend the prompts                                                                                                                              |

For the sign, the first sign works with twenty judgements for each state. It appears in 99% of the trainings whose judgement later falls by more than 0.2. If one waits instead for two successive falls that each exceed the uncertainty, only 7% are noticed, because the judgement falls slowly from state to state.

The sign also gives false alarms. In trainings with the best penalty weight, whose judgement rises and then stays level, it appears in about half of the cases within 31 states, because the best of many earlier values is partly luck. If 50 new signs of the best and of the latest state are judged whenever it appears, only about 2% of these trainings are stopped, and 99% of the true falls are still noticed. Without a penalty, the second look raises the number of judgements from about 330 to about 420. With the penalty it raises them from about 500 to about 680, more than the 620 for judging every state (§3). The second look thus protects a good training from a wrong stop, and it saves judgements only if the quality really falls.

At first an exploited reward looks like success, and an early rise of the reward is no evidence for a new ability [Zhang and Liu 2026, Section 5 Controlled Training: What Happens First, ‘Reading’] either. The signs therefore need measurements that are taken from the beginning and not only when a suspicion arises.

### The final comparison

At the end, compare the trained model with the best result of the fourth step and not with a single untrained image. If several images can be drawn for each prompt later as well, test also the choice among images of the trained model. In the study of §5, this was better than either way alone by the automatic judges. Use the prompts that were kept for this purpose, because the state, the weight, and $N$ were all chosen on the others, and what was chosen as the best looks better there than it is. Give each side the guidance weight that suits it. Let people judge, or a judge that resembles neither the reward nor the scorer. Report the reward, the unrewarded measurement, the variety, and the hours of all trainings.

A difference whose interval includes zero has two possible reasons. If the interval also excludes every difference that would matter to you, the two ways are equally good for your purpose, and the cheaper one is right. If the interval is wide, the test has decided nothing, and more prompts are needed.

**To remember.** A training has succeeded in one of two ways. Either it beats the best way without training by more than the uncertainty of the test, or it is shown to be equally good and costs less for your number of prompts. In both cases the measurement was never rewarded, and the variety that you need is kept. A higher reward alone is neither.

## 9. Summary

**In short.** A rewarded score says how well a model satisfies the reward. Whether the images became better needs a measurement of another kind, one of variety, and a comparison with guidance and with the best of several images. In the studies of one generator, much of the gain on GenEval could be had by choosing, and the arrangement of objects could not.

- **The turn.** The true quality can rise and then fall while the reward rises throughout. For the sign this happens in training, with a weaker penalty, and with more images to choose from.
- **The faults.** What a reward does not see is what it lets go wrong. A second score helps only if it does not share the blind spot, and no score of single images shows a loss of variety.
- **The penalty.** A KL penalty preserved much unrewarded quality in one study at the same reward. In another, at an equal number of updates, a strong one cost most of the ability to count beyond the trained numbers.
- **The stop.** For the sign, twenty judgements for each stored state found nearly the best one, and the reward found one of the worst. This beats a penalty for the sign, unless very large updates are combined with states that are stored too seldom. The value of a chosen state or a chosen $N$ has to be measured again on new images.
- **Reliability and ability.** In one trained model, judged by the detector of its reward, one image was worth four to ten images of the untrained model for four of six skills, if the choice among them is perfect. On prompts for positions, 128 did not suffice, and one skill showed both kinds of gain.
- **Choosing.** People found the best of 16 level with this trained model or ahead on prompts without a position, and far behind on prompts with one.
- **The scorer.** A right image has to exist and to be found. In this study the scorer often missed it, and one trained image was then better than the choice (§5).
- **The judge.** In this study, a judge like the reward favoured the trained model, and a judge like the scorer favoured the chosen images.
- **The cost.** At 1,000 hours of training and the best of 16, the training pays after about 134,000 prompts, if both ways are equally good. At the best of 4 it takes five times as many.

### Decisions

| Situation                                                                        | First attempt                         | It is wrong if                                                                                                                                 |
|:---------------------------------------------------------------------------------|:--------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|
| The prompt is followed too loosely                                               | a higher guidance weight              | the images become alike or glaring                                                                                                             |
| Among 16 images there is a right one for as many prompts as needed               | best of N with a scorer that finds it | no scorer finds it often enough, or images are needed at once, or in very large numbers                                                        |
| For many prompts there is no right image among 16, and they fail in the same way | a training on many such prompts       | all images of these prompts receive the same score, so that the groups teach nothing, or a larger N reaches the goal and few images are needed |
| The reward has a known blind spot                                                | another reward, or a second one       | the repair opens a new blind spot that nobody looked for                                                                                       |
| Different images are wanted for the same prompt                                  | the untrained model with best of N    | the scorer prefers one style, or right images are too rare                                                                                     |

### The three questions of the series

Lecture 1 asked three questions of every gain. For the two cases that accompanied all four lectures they can now be answered.

|                                        | The sign, made up                                                                                                                     | Stable Diffusion 3.5 Medium trained on GenEval with a KL penalty                                                                                                                                                               |
|:---------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| What was gained?                       | the reward from 0.22 to 0.99 without a penalty                                                                                        | GenEval from 63% to 95%. On new prompts, people saw a lead of 5.5 points over the best of 16 images of the untrained model                                                                                                     |
| What was lost that nobody rewarded?    | the judgement of a person, 0.14 at the end, after a highest value of about 0.75                                                       | variety, about a third by two measurements. Two unrewarded scores of image quality fell slightly, and three scores of preference rose slightly. A second study saw no change in an aesthetic score [Bhatnagar 2026, Table S18] |
| Would a simpler way have done as well? | a repaired reward and the best of eight reach 0.87, more than one training with the old reward and judged states does on average (§3) | without a position yes, with 16 images or a person who looks at about three. With a position no. Choosing costs more for every image, the training once                                                                        |

The answers depend on the case. This is the result of the series and no weakness of it. A vision model can learn from a score only what the score distinguishes among images that are drawn in the training. What it learns on some prompts can carry over to others that it never solved. Whether this is what was wanted, only something outside the score can tell.

**To remember.** Ask of every reported gain what was rewarded, what was lost that nobody rewarded, and what guidance or the best of several images would have reached. A paper that answers all three can be trusted further than its best number.

## 10. Open questions

- **Other generators and rewards.** The test with several attempts was made mainly for one generator, and briefly for FLUX, with rewards for objects and for text. Whether rewards for preference or motion bring new abilities or only more reliable ones, and how this looks for generators of tokens, was not examined in the papers that we read.
- **What makes an ability possible.** For positions, three things came together: many failures with a common cause, many training prompts, and enough unsolved prompts for a new ability to show. The public models do not allow them to be separated [Zhang and Liu 2026, Section 4 Anatomy of a GenEval Gain, ‘What the headline hides’].
- **Penalty and early stop.** No study that we read compared the two for images with judgements by people as the measure of quality.
- **A stopping rule for real generators.** The rule of §3 was tested on the sign only. How many states and judgements a real training needs is unknown to us.
- **Variety as a goal.** Several ways to reward variety exist, and each measures it by the distance in some network. Whether people notice the same differences is seldom tested.
- **Fair judges.** The judge that is needed for a comparison should resemble neither the reward nor the scorer. As all three are more and more often general models that read images and text, such a judge becomes harder to find.

**To remember.** The most useful next study would repeat the comparison of §5 for a reward of preference, with people as judges and several trainings.

## 11. Check yourself

**Explain**

1.  The best of 32 signs and a training of 300 updates end with nearly the same share of filling letters. Why?
2.  For the sign, the share of misspelled words falls during the training. Why does this not confirm that the signs become better?
3.  Why can a judge be fair on random images and unfair when it compares a trained model with the best of 16?
4.  A single prompt is never solved by the untrained model. How can the trained model solve it all the same?

**Estimate**

5.  A prompt succeeds in 2% of the images of the untrained model. How often does the best of 32 succeed with a perfect choice?
6.  A training took 270 processor hours. One image takes 1.75 seconds, the scorer 0.04, and the alternative is the best of 8. After how many prompts has the training paid for itself?
7.  No right image was found among 64. Which true share is still compatible with this at 95% confidence?
8.  A test with 100 prompts gives 60% for one model and 68% for the other, on separate sets of prompts. Is the difference large enough?

**Diagnose**

9.  A group reports GenEval 0.94 after a training, compared with 0.63 before, and two higher scores of preference. One of the two is the score by which the last state was selected. What is missing, and what is doubtful?
10. A table shows that the best of 64 images, chosen by ImageReward, raises ImageReward by 250%. Other scores rise by 5%. What has probably happened?
11. After a training with a KL penalty, all quality scores are higher than before. A designer complains that the twelve proposals for a poster look the same. Which measurement would have shown it?
12. A paper finds the trained model 11 points ahead of the best of 16. The images were judged by the detector that had given the reward. In which direction could the result be wrong, and what would you ask for?

**Decide**

13. A company draws 5,000 product images a month. For 95% of the prompts there is a right image among 8, and a designer looks at the images anyway. Train or choose?
14. A model draws “a cup to the left of a plate” correctly in 1% of the images, and most prompts of this kind fail in the same way. 500,000 such images are needed. What do you do, and in which order?
15. A training has used half of its hours. The reward still rises, the unrewarded score has fallen in the last two of ten stored states, by one point and by two, and its uncertainty is three points. Stop?

**Research**

16. Assume a reward of 1 or 0 and a training that reaches the goal of the KL penalty exactly. The odds of success of a prompt are then multiplied by $e^{1/\beta}$. Show that a prompt with $p = 0.1\%$ stays below 1% with $\beta = 0.5$, and calculate which $\beta$ would raise it to 50%. What does the best of 32 give? What does this say about the 93% for positions in §4?
17. Design a test that separates the two explanations for the success with five and six objects in §4, more reliability or a new ability.

Answers

1.  Both follow the order of the reward, and at the top of this order stand the filling letters. Among 32 signs there is nearly always such a sign, and the choice takes it. In the training such a sign scores above the average of its group whenever it is drawn, so its share grows until most signs are of this kind.
2.  The number comes from the reading program that also gives the reward. It shares the blindness for the size of the letters. A sign with filling letters counts as spelled right although nobody wants it.
3.  The chosen images were selected by a scorer. The wrong ones among them are those that deceived it, and they deceive a similar judge as well. The trained model has adapted to its reward, and a judge like this reward accepts its images more readily. Neither effect occurs with random images of one model.
4.  All prompts use the same network. If many prompts fail for a common reason, the successes on some of them change the network in a direction that also helps the others. In addition, “never” only means that no success occurred among the images that were drawn.
5.  1 − 0.98³² = 48%.
6.  270 × 3,600 = 972,000 seconds. The best of 8 takes 8 × 1.79 = 14.32 seconds, which is 12.57 more than one image. The result is about 77,000 prompts.
7.  The largest share $p$ with $(1-p)^{64} = 0.05$ is about 4.6%.
8.  No. The interval of the difference has a half-width of 1.96 × √(0.6 × 0.4/100 + 0.68 × 0.32/100) = 13 points, and the difference is 8.
9.  Missing are the variety, the guidance weight of both models, and the comparison with the best of several images. One preference score selected the state, so it is no longer an independent test, and its value is too high by luck. The gain on GenEval is large, but it was the reward.
10. The choice exploited ImageReward. The percentage also depends on where the score has its zero. The 5% of the other scores is the more credible size of the gain, if those scores do not share the blind spot.
11. A measurement on a set of images for one prompt, such as the average distance between them or the number of clearly different images, compared with the untrained model at equal guidance. Scores of single images cannot show it.
12. A judge like the reward tends to favour the trained model, as in the study of §5. The true lead is then smaller. Ask for judgements by people or by a judge of another kind on the selected images, and for the result by kind of prompt.
13. Choose. A right image is nearly always present, the choice is made by the designer who works on the images anyway, and the number of prompts is small. With the times of §6, a training of 300 hours pays after about 86,000 prompts compared with the best of 8, which is 17 months at 5,000 a month. If the images will be needed for years, or the training takes only 100 hours, calculate again. Try the guidance weight first. For the remaining 5%, look for a common cause.
14. Test the guidance weight, and then count the prompts with a right image among 16. With independent attempts at 1% for every prompt this would be about 15% of them, and less if the prompts differ, so choosing is not enough. The common failure and the large number speak for a training on many prompts for positions, with partial scores or with prompts on which some images succeed, so that the groups can teach. Test on other objects and with a measurement of variety. Whether the training will reach the needed quality is not known before. Try it first with a small part of the hours.
15. Not for this reason alone. A fall of three points in all is within the uncertainty. Judge more images from the last three states, so that the uncertainty becomes smaller than the fall, and look at the images with the highest reward. If the fall is confirmed, return to the best state.
16. The odds are 0.001/0.999. Multiplied by $e^2 = 7.4$ they give a share of 0.7%. For 50% the factor has to be 999, so $1/\beta = 6.9$ and $\beta = 0.14$. The best of 32 gives 3%. In this calculation the end depends strongly on the start, and prompts with different starts end differently. For positions the result was nearly the same for all starts, about 93% also after no success in 32. The shift of this exercise does not describe this. A much stronger common shift, by a factor of 1,000, would raise a start of 1% to about 91%, but it would also leave hardly any failure on prompts with a higher start. The study of §5 tested a common shift on its own prompts. The best one, a factor of about six, predicts 61.5% right images where 68.0% were seen [Bhatnagar 2026, Section 6.2 What RL changes, and when, ‘The gain differs strongly between prompts’]. An effect across prompts is therefore the more likely explanation. The data show the share only within the limits of 32 images, so some of these prompts may have started at several percent.
17. For each prompt with five and six objects, draw for example 128 images of the untrained model. Compare the best of $k$ with one trained image, and look separately at the prompts without any success. If their rate after the training is as high as that of the others, this speaks for a new ability. Use several trainings, and a judge other than the reward’s detector, because the detector may miscount larger numbers.

## 12. Limits of the evidence

**In short.** The central results of this lecture come from three preprints about public trained versions of one generator. They agree on their main point, and one of them used many judgements by people. The sign shows how the faults arise, with values that we chose. How common they are in practice cannot be read from either.

- **One generator, one training.** §4, most of §5, and §6 concern the Flow-GRPO model of Stable Diffusion 3.5 Medium trained on GenEval with a KL penalty. A second trained version gave a similar gap by automatic judges, and a version without a penalty gave none on average. For FLUX there was a gap only if both automatic judges had to agree, and none by the model for images and text alone.
- **Repetition and cost.** Most results stand for one trained model for each setting. Where this lecture names no spread between trainings, none should be assumed to have been measured, and where it does not say that two ways cost the same, this is unknown.
- **The reward as judge.** In §4, the detector that gave the reward also decided what is right. In the study of §5, the same kind of judge saw a lead of the trained model about twice as large as people did, so the numbers of §4 may favour the training. People confirmed only the division between positions and other prompts, in another study with other prompts.
- **Prompts from templates.** Both studies use prompts in the wording of GenEval, on which the model was trained. This may favour the training.
- **Unreviewed and recent.** The three preprints appeared in the same month, and we know of no repetition by others.
- **Work done with a language model.** The authors of two of the three preprints disclose how they used the language model Claude, by the company Anthropic. By their description, we would call its part large. In the study of §4, it wrote the code of the experiments, ran them, and produced the tables and figures [Zhang and Liu 2026, LLM Usage Statement], and drafted the text along a structure given by the authors [Zhang and Liu 2026, LLM Usage Statement]. The authors led the research, whose question was developed in discussions between them and the tool [Zhang and Liu 2026, LLM Usage Statement]. They edited the final text and checked the draft against the raw results, together with a separate session of the same tool [Zhang and Liu 2026, LLM Usage Statement]. In the study of §5, it wrote most of the code, which the author reviewed [Bhatnagar 2026, LLM Usage Statement], helped to draft the plan of the analysis [Bhatnagar 2026, LLM Usage Statement], and reworded the text. It judged no image [Bhatnagar 2026, LLM Usage Statement], but it helped to answer general questions of the people who judged [Bhatnagar 2026, LLM Usage Statement]. The answers became part of their written rules. The author made the scientific decisions and checked the numbers (Bhatnagar 2026). In the text of the third study we found no statement on this question, which does not show that no such tool was used. Such work is not wrong for this reason, and the disclosure makes it easier to judge. This lecture was itself written with a language model of the same company. A shared error is therefore harder to notice, and an independent repetition matters all the more.
- **Authors who test their own method.** This holds for the remedies in §3, for the two search methods in §5, and for the study with 3,200 prompts in §2. The Krea report describes a product of its own company.
- **Our sign.** It has four outcomes, no prompt, and a person whose judgement is a fixed number. That an early stop is better than a penalty and that eight images are best holds for these values. The first also depends on the size of the updates and on how often a state is stored. With groups of 64 signs, updates about eight times as large, and a state every ten updates, the best state by twenty judgements gives 0.58 on average, less than the 0.62 of the penalty (§3).

**To remember.** Trust the direction of the central result, that arrangement was learned and much else could have been chosen. Do not transfer its numbers to another generator or reward.

Table of evidence

| Result                                                              | Source                             | Kind of evidence                                   | Runs and check                                                               |
|:--------------------------------------------------------------------|:-----------------------------------|:---------------------------------------------------|:-----------------------------------------------------------------------------|
| True quality of the sign rises and falls, the stop, the choice of N | ours                               | calculation and training of an invented case       | 5 sets of 1,000 trainings, further settings with 6 sets, values chosen by us |
| Imitated reward rises, true one falls, for text                     | Gao et al. 2022                    | experiment with language models                    | the true quality is a network                                                |
| Faults of preference and detector rewards                           | Hong et al. 2026                   | trainings of Janus-Pro                             | authors with a reward of their own                                           |
| Written numbers, noise                                              | Black et al. 2023                  | observed in trainings of a method of their own     | examples                                                                     |
| Larger and smaller text                                             | Krea 3 report                      | report of a company                                | not reproduced                                                               |
| Loss of variety on the GenEval model                                | Zhang and Liu 2026, Bhatnagar 2026 | two measurements of the same model                 | independent of its makers                                                    |
| Loss of variety with preference rewards                             | Chen et al. 2025                   | trainings of three published methods and their own | authors of a competing method                                                |
| Penalty and counting beyond the training                            | He et al. 2025                     | one training for each setting                      | authors of a competing method                                                |
| Four skills more reliable, positions new                            | Zhang and Liu 2026                 | 553 prompts, 32 images each                        | judge is the reward’s detector                                               |
| Best of 16 level without a position, behind with one                | Bhatnagar 2026                     | 398 prompts, main test fixed in advance            | judged by people in three checks                                             |
| Search during the generation                                        | Kim et al. 2025, Rawal et al. 2026 | comparisons with different units of cost           | each group tests its own method                                              |
| Vectors recover 90% to 96%                                          | Meral et al. 2026                  | six image models, two for video                    | fitted to trained models                                                     |

## Further reading

- Gao et al., *Scaling laws for reward model overoptimization* (2022): the clearest measurement of a reward that rises while the quality falls, for training and for choosing (Gao et al. 2022).
- Bhatnagar, the comparison of training with best of N (2026): the study of §5, exemplary in its written plan, its judgements by people, and its analysis of the judges (Bhatnagar 2026).
- Zhang and Liu, the analysis of Flow-GRPO by skill (2026): the test with several attempts of §4 (Zhang and Liu 2026).
- Meral et al., the study with fixed vectors (2026): the subject of §7 (Meral et al. 2026).
- Hong et al., the study of exploited rewards (2026): many examples of images, sorted by reward (Hong et al. 2026).
- Rawal et al., *Flash-BoN* (2026): how to count the cost of a search (Rawal et al. 2026).
- The lecture “Training with rewards and preferences” of the series on chest CT treats exploited rewards of language models that write reports.

## References

- Bhatnagar 2026. How Many Samples Is RL Worth? Best-of-N versus RL Post-Training for Text-to-Image Models. https://arxiv.org/abs/2611.33232
- Black et al. 2023. Training Diffusion Models with Reinforcement Learning. https://arxiv.org/abs/2305.13301
- Chen et al. 2025b. Janus-Pro: Unified Multimodal Understanding and Generation with Data and Model Scaling. https://arxiv.org/abs/2501.17811
- Choi et al. 2026. Rethinking the Design Space of Reinforcement Learning for Diffusion Models: On the Importance of Likelihood Estimation Beyond Loss Design. https://arxiv.org/abs/2602.04663
- Clark et al. 2023. Directly Fine-Tuning Diffusion Models on Differentiable Rewards. https://arxiv.org/abs/2309.17400
- Gao et al. 2022. Scaling Laws for Reward Model Overoptimization. https://arxiv.org/abs/2210.10760
- Ghosh et al. 2023. GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment. https://arxiv.org/abs/2310.11513
- He et al. 2025b. GARDO: Reinforcing Diffusion Models without Reward Hacking. https://arxiv.org/abs/2512.24138
- Hong et al. 2026. Understanding Reward Hacking in Text-to-Image Reinforcement Learning. https://arxiv.org/abs/2601.03468
- Kim et al. 2025. Inference-Time Scaling for Flow Models via Stochastic Generation and Rollover Budget Forcing. https://arxiv.org/abs/2503.19385
- Kirstain et al. 2023. Pick-a-Pic: An Open Dataset of User Preferences for Text-to-Image Generation. https://arxiv.org/abs/2305.01569
- Krea 3 Technical Report. Krea 3 Technical Report. https://www.krea.ai/blog/krea-3-technical-report
- Liu et al. 2025b. Flow-GRPO: Training Flow Matching Models via Online RL. https://arxiv.org/abs/2505.05470
- Liu et al. 2026d. Beyond the Dirac Delta: Mitigating Diversity Collapse in Reinforcement Fine-Tuning for Versatile Image Generation. https://arxiv.org/abs/2601.12401
- Meral et al. 2026. RL Post-Training in Diffusion Transformers Is Activation Steering. https://arxiv.org/abs/2611.26627
- Mroueh 2025. Reinforcement Learning with Verifiable Rewards: GRPO's Effective Loss, Dynamics, and Success Amplification. https://arxiv.org/abs/2503.06639
- Rawal et al. 2026. Flash-BoN: Instant Drafts for Inference-Time Scaling in Diffusion Models. https://arxiv.org/abs/2607.04461
- Singhal et al. 2025. A General Framework for Inference-time Scaling and Steering of Diffusion Models. https://arxiv.org/abs/2501.06848
- Skalse et al. 2022. Defining and Characterizing Reward Hacking. https://arxiv.org/abs/2209.13085
- Xu et al. 2023. ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation. https://arxiv.org/abs/2304.05977
- Yin et al. 2026. VIGOR: VIdeo Geometry-Oriented Reward for Temporal Generative Alignment. https://arxiv.org/abs/2603.16271
- Yue et al. 2025. Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?. https://arxiv.org/abs/2504.13837
- Zhang and Liu 2026. What Does RL Post-Training Teach Text-to-Image Models? A Skill-Wise Analysis of Flow-GRPO. https://arxiv.org/abs/2611.33316
