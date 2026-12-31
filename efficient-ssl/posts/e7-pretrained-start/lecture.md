# Starting from a pretrained model

Source: https://xserban.github.io/folia/efficient-ssl/posts/e7-pretrained-start/ · Version 0.24 (2026-12-31) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Rodas et al. 2025, Section 2.1 Experiments], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture asks what should be tested before an image encoder is trained from the beginning. It compares three routes: using an open encoder, distilling one into another network, and pretraining. The lecture builds on Lecture 1, which explains the recipes, the tests, and the calculation of GPU-hours.*

## Introduction

Lecture 1 calculated what it costs to train an image encoder without labels. The calculation began with random weights. Several large encoders have been trained in this way and then published, with their weights free to download. Before a group spends its own GPU-hours, it should therefore ask what already exists, and whether it is sufficient.

A published encoder can be used in several ways. It can process the new images without any change. Its training can be continued on them, with labels or without. It can serve as a pretrained teacher, whose outputs another network learns to imitate. This last way is called *distillation*. In all these cases, someone else has paid for the most expensive part, and the group inherits the result together with its weaknesses.

A cheap start has to be judged by the same three factors as every other saving: images processed, work for each image, and time for each unit of work. Here the first factor falls most. The images from which the open encoder learned were processed once, by its makers. The questions are what this knowledge is worth on other images, and who has to be charged for it.

**Running example.** The made-up group of Lecture 1 owns 10 million unlabelled photographs from wildlife cameras and has eight A100 GPUs for a week, which are 1,344 GPU-hours. It wants an encoder of the size ViT-B/16. One run of MAE with 300 passes over the photographs would take about 438 GPU-hours (see Lecture 1 §4). In this lecture, the group looks for the tests that it should carry out before it starts such a run.

**Outline.** §1 compares three routes to an encoder and their costs. §2 continues the training of an open encoder with a few own images. §3 explains distillation and calculates when an own teacher pays for itself. §4 examines distillation from one teacher with a small collection of images, and §5 from several teachers. §6 asks how far the routes reach beyond ordinary photographs, with satellite images, X-ray images, and galaxies. §7 arranges the tests for one week.

**To remember.** The cheapest training run is one that is not needed. Test a finished encoder on your own labelled images before planning a run, because the test takes hours and the run takes days.

## 1. Three routes to an encoder

**In short.** An encoder can be taken from others, distilled from the model of others, or trained from random weights. For the group, processing all its photographs with a finished encoder takes about one GPU-hour, whereas an own training takes hundreds. In the makers’ own tests, open encoders recognise species of animals and plants well with fixed weights. Whether this holds for wildlife cameras has to be tested. The licence, and the parts of a model that were not published, limit what can be done with it.

### What each route costs

The routes differ in what is trained.

1.  **Use an open encoder.** Its weights stay as they are, and only a small classifier is trained on its outputs with the group’s labels. As a variant, the training of the encoder is *continued* on own images, without labels (§2) or with labels, which is called fine-tuning (§7).
2.  **Distil an open encoder.** A new network is trained to reproduce the outputs of the open one (§3 to §5). This is of interest if the network should have another size, or if several open models should be joined in one.
3.  **Pretrain.** The encoder is trained from random weights with one of the recipes of Lecture 1.

For the group, an own run costs about 500 to 1,200 times as much as one pass through a finished encoder. The hours for its A100 GPUs are calculated with the assumption of Lecture 1 that 35% of the peak speed is used.

| Route                              | What is computed                                                                                            |                                                     GPU-hours |
|:-----------------------------------|:------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------:|
| open encoder, unchanged            | all 10 million photographs once, forward only                                                               |                                                           0.9 |
| open encoder, training continued   | 1,000 photographs, 150 passes, two of twelve layers, measured by the authors on an H100 (Rodas et al. 2025) | under 10 minutes [Rodas et al. 2025, Section 2.1 Experiments] |
| distillation from a larger encoder | 384 million images, as in the recipe of §4                                                                  |                                                    324 to 667 |
| own pretraining, MAE               | 3 billion images                                                                                            |                                                           438 |
| own pretraining, DINO type         | 1 billion images                                                                                            |                                                         1,097 |

The first row follows from the work of one forward pass. It holds only if the photographs can be loaded fast enough. The third row is explained in §4. Its lower value assumes 35% of the peak, like the other calculated rows, and its upper value 17%, the share of a published distillation.

> **Calculation.** All photographs of the group through a finished ViT-B/16: Work: 10 million × 34.9 GFLOP = 3.49 × 10¹⁷ FLOP; At 35% of the peak of an A100, 109 × 10¹² FLOP per second: 3,196 seconds = 0.9 GPU-hours

The table compares costs and not results. The encoders at the end of the five rows are not equally good, and which of them is best for the group’s photographs is unknown before a test.

**To remember.** Compare the routes first by their order of magnitude. If a test costs less than a hundredth of a run, no good reason is needed for the test, but one is needed for skipping it.

### What an open encoder already knows

The tests with a fixed encoder from Lecture 1 §2 show what a published model can do without further training. One of them is close to the interest of the group. The collection iNaturalist 2021 contains photographs of plant and animal species [Siméoni et al. 2025, Section 6.2 DINOv3 has Robust and Versatile Global Image Descriptors, ‘Finegrained Classi…] that have to be told apart. The makers of DINOv2 trained a linear classifier on the outputs of several fixed encoders (Oquab et al. 2023):

| Fixed encoder    | Pretrained on             |      Linear test, iNaturalist 2021 |
|:-----------------|:--------------------------|-----------------------------------:|
| MAE, ViT-H/14    | ImageNet-1K               | 32.3% [Oquab et al. 2023, Table 7] |
| DINO, ViT-B/8    | ImageNet-1K               | 68.3% [Oquab et al. 2023, Table 7] |
| DINOv2, ViT-S/14 | 142 million chosen images | 74.2% [Oquab et al. 2023, Table 7] |
| DINOv2, ViT-B/14 | 142 million chosen images | 81.1% [Oquab et al. 2023, Table 7] |

The newer DINOv3, pretrained on 1.7 billion chosen images from the web [DINOv3 model card, You need to agree to share your Hugging Face information to access this model], reaches 89.8% [Siméoni et al. 2025, Section 6.2 DINOv3 has Robust and Versatile Global Image Descriptors, ‘Finegrained Classi…] with its largest network of 6.7 billion weights. For its smaller networks, we found no value in this test.

For an own run of MAE, the first row is a warning. An encoder that was trained in this way and then fixed separates the species badly, although the network is much larger than the group’s. The comparison is not a fair one between recipes, because the data, the sizes, and the patches differ, and because the linear test is unfavourable for MAE (see Lecture 1 §2). It also comes from the makers of DINOv2. For the decision of the group, however, it asks the right question: is an encoder that one can train oneself better than one that can be downloaded?

The photographs of iNaturalist are not those of the group. In the group’s collection, many animals are small, cut off by the edge, or blurred. Wildlife cameras also often work at night with infrared light, and such photographs have no colours. The table is therefore a reason to test an open encoder first, and it does not replace the test.

**To remember.** The baseline for an own pretraining is the best open encoder that the application can run, and not an encoder with random weights. If a paper or a project proposal leaves out this comparison, ask for it.

### What is published, and what is allowed

A published model is not always complete. Usually only the weights of the encoder are released. The authors of a method for continued training name what is missing, the weights of the teacher and the state of the optimiser [Rodas et al. 2025, Section 1 Introduction]. The last layers that turn the outputs into scores can be missing as well. The original training then cannot simply be resumed where it stopped.

The licence decides what may be done with the weights. The texts that we read say the following:

| Model     | Terms, according to the source read                                                                                                                                                                                                                                                              |
|:----------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| DINOv2    | code and models under the licence Apache 2.0 [Oquab et al. 2023, Section 5 Efficient implementation]                                                                                                                                                                                             |
| DINOv3    | a licence of its own [DINOv3 model card, You need to agree to share your Hugging Face information to access this model], and the user has to log in and review conditions before the download [DINOv3 model card, You need to agree to share your Hugging Face information to access this model] |
| RADIOv2.5 | for non-commercial use only [Voxel51 blog on C-RADIOv3, CVPR 2024 Might Spark Interest in Agglomerative Vision Models], according to a company blog and not to the paper                                                                                                                         |
| C-RADIOv4 | permissive for commercial use [Ranzinger et al. 2026, Section 4 Conclusion], in the words of its makers                                                                                                                                                                                          |

We have not read the licences themselves. A distilled network can also be affected by the terms of its teacher. The authors of a study with satellite images plan to publish their students under the terms of the teachers [Hamon et al. 2026, Section 6 Discussion and Limitations]. Whether a licence requires this is a legal question that the sources do not answer.

**To remember.** Read the licence of the model before the first experiment, including the terms for models derived from it. A model that may not be used can show what is reachable, but it cannot become the result.

## 2. Continued training on own images

**In short.** The training of an open encoder can be continued on a small number of own images without labels. In one study, 1,000 images and a few minutes were enough to improve the outputs clearly for galaxies and for most collections of medical images. For ordinary photographs of aircraft and food, the same procedure made the strongest encoder worse. The authors know no sign without labels that would show which of the two happens. The procedure was tested with at most 1,000 images, and it cannot be transferred to ten million without changes.

If an open encoder describes the own images only moderately well, it seems natural to let it learn from them. The recipes of Lecture 1 are not suitable for this purpose without changes. A DINO type needs a moving teacher and last layers that were often not published, it has many settings, and it was developed for millions of images. If only a few hundred or thousand images exist, there is not enough material to find new settings.

### One class for each photograph

DIET-CP is a method that needs none of these parts (Rodas et al. 2025). The abbreviation CP stands for *continued pretraining*. Each image receives a number, and the network has to state the number of the image that it sees. Technically, this is an ordinary classification in which every image forms a class of its own [Rodas et al. 2025, Section 2 The DIET for Self Supervised Continued Pretraining]. A linear layer is placed on the encoder and turns its output into one score for each image of the collection.

The task would be trivial if the network always saw the image in the same form. In each pass, however, a different section is cut out, mirrored, and changed in colour. The network must therefore find what remains the same in all versions of one image and differs from all other images. No label is needed, and no second network.

The training is deliberately small. First, only the new layer is trained. Then the last two blocks of the encoder [Rodas et al. 2025, Section 2.1 Experiments] are trained with it, and the other ten remain fixed. With 1,000 images, 150 epochs, and 32 images in each step [Rodas et al. 2025, Appendix B Details on DIET-CP Setup], these are about 4,800 steps.

> **Calculation.** Steps of the continued training: 1,000 images ÷ 32 = 31.25, so 32 steps for each epoch if the last, smaller batch is used; 150 epochs: 4,800 steps

**To remember.** Continued training of this kind has as many settings as ordinary fine-tuning with labels. This is its main advantage for a small collection, on which many settings could not be compared reliably.

### Gains far from ordinary photographs, losses close to them

The authors continued the training of three open encoders of the size ViT-B on twelve collections, with 1,000 images from each, or fewer where the collection was smaller. Before and after, they tested the fixed encoder with a linear classifier and with nearest neighbours. The score is the *F1 score*, which combines for each class how many of its images are found and how many of the images assigned to it are right. It is used here because some classes are rare. Figure 1 shows the change for DINOv3, the strongest of the three encoders before the training.

**Figure 1.** The same procedure improved the encoder for most collections far from ordinary photographs and harmed it for the two close to them. Each row is one collection. The hollow point shows the score of DINOv3 before the continued training, the filled point the score after it. The two collections at the bottom contain ordinary photographs, which the authors count as close to the training images of DINOv3. *Try:* switch to the nearest neighbours. On average, the medical gains become larger, the loss on the retina turns into a gain, and the two losses at the bottom remain. *Simplified:* mean of three runs, without the spread, which reaches several points for some collections. All values were measured by the authors of the method.

On nine medical collections, the linear test rose by 4.43 points on average [Rodas et al. 2025, Section 2.1 Experiments, ‘DIET-CP Improves out-of-domain performance on medical image…’], and by 5.5 points for photographs of galaxies [Rodas et al. 2025, Table 2]. One medical collection, with images of the retina, lost 4.3 points. The two collections of ordinary photographs, types of aircraft and dishes, lost 12.4 and 8.6 points.

The authors draw the line in the same place. The method helps for collections outside the original training [Rodas et al. 2025, Section 3 Conclusions and Future Work], and it can harm fine distinctions inside it. This line is a suspicion with some evidence, and not an established rule. Only two collections of ordinary photographs were tested, and the box at the end of this part names what else could explain their losses.

The training itself gives no warning. In the cases that the paper describes, the loss falls steadily, also when the scores no longer rise [Rodas et al. 2025, Appendix C Additional Results, ‘DIET-CP loss versus performance’]. The authors themselves see the lack of a sign without labels [Rodas et al. 2025, Section 3 Conclusions and Future Work] as an open problem.

On which side of this line do the group’s photographs lie? By day, they are close to ordinary photographs, and the two losses in the figure are a warning. The infrared photographs of the night are further away. The study contains neither, so the group cannot decide the question by reading. It needs labelled photographs from cameras that were not used for the continued training, and has to test the encoder before and after. A few hundred can reveal a loss as large as the two in the figure, but not one of three points (§7).

**To remember.** Never adopt an encoder after continued training without the test before and after, on the same labelled images. A falling loss does not show that the encoder has become better.

How firm the line between gains and losses is

**The other two encoders.** DINOv2 showed the same pattern in the linear test, but with nearest neighbours it gained on all twelve collections, also on aircraft and dishes [Rodas et al. 2025, Section 2.1 Experiments, ‘DIET-CP Improves out-of-domain performance on medical image…’]. The third encoder, an MAE that was much weaker before, gained on all twelve in both tests. The losses on ordinary photographs thus belong to strong encoders, and only DINOv3 shows them in both tests.

**A second possible cause.** The two collections with losses also differ in their task. They ask for fine distinctions among about a hundred classes [Rodas et al. 2025, Section 2.1 Experiments, ‘Datasets’], whereas the medical collections and the galaxies have between two and eleven classes. The study does not separate the distance from ordinary photographs from the fineness of the classes. The photographs of the retina, which are far from ordinary ones, lost as well in the linear test. The authors call this collection an outlier, because its labels are ordered grades and not separate classes [Rodas et al. 2025, Section 2.1 Experiments, ‘DIET-CP Improves out-of-domain performance on medical image…’].

**A possible explanation.** A strong encoder may already separate ordinary photographs well, so that 1,000 images overwrite more than they add. This explanation is ours and was not tested.

**The loss.** The paper describes its course for three medical collections, and not for the two that lost most.

**To remember.** If the own task has many similar classes, a loss is possible even if the images look unusual. Test for it.

### What is not known for ten million photographs

The study used between 546 and 1,000 images. The group has ten thousand times as many. Three reasons speak against a simple transfer.

**The last layer grows with the collection.** It has one class for each image. With 1,000 images, it has 768,000 weights, and with 10 million, it has 7.7 billion, 90 times as many as the encoder itself. With the usual optimiser, this one layer would take about 123 gigabytes of memory. The largest A100 has 80 gigabytes [NVIDIA A100 TENSOR CORE GPU, The Most Powerful Compute Platform for Every Workload]. Distributing the layer is possible, but it would be another method than the one tested.

> **Calculation.** Weights of the last layer with one class for each photograph: 1,000 photographs: 1,000 × 768 = 768,000; 10 million photographs: 10⁷ × 768 = 7.7 billion; With 4 bytes for each number, and four numbers for each weight (weight, gradient, two values of the optimiser): 123 gigabytes

**More images brought nothing in the study.** With a smaller DINOv2, the gain did not grow beyond 1,000 images [Rodas et al. 2025, Section 2.1 Experiments, ‘DIET-CP Improves out-of-domain performance on medical image…’]. Only two blocks were trained, so this does not show what a longer training of the whole encoder could reach.

**Nearly identical photographs contradict the task.** If the camera takes ten pictures of the same deer within a few seconds, the method treats them as ten classes and trains the encoder to tell them apart. The only differences are small movements and the light, which are exactly what the group’s encoder should ignore. This is our inference from the task. The study does not examine it.

For the group, this leads to a trial of modest size: 1,000 photographs, at most one from each series, from many cameras, by day and by night. Continuing the training of a whole open encoder on millions of own photographs is a different undertaking. We found no source that measured it for photographs and compared it with the unchanged encoder.

**To remember.** A method that was tested with 1,000 images is evidence for about 1,000 images. Choose them so that no two are nearly alike, because the method treats every image as a class of its own.

## 3. Distillation, and when a teacher pays

**In short.** In distillation, a small network learns to reproduce the outputs of a finished one. The run of the student is cheap because the expensive knowledge already exists in the teacher. If a team has to train the teacher itself, its cost is shared among the students, and it pays only after a certain number of them. In the one case with reported hours for both routes, this number is about two if only the final run of the teacher is charged, and up to about eight if all experiments are. The training of a public teacher has already been paid, so only the hours of the student and those of a training without a teacher remain to be compared. The calculation assumes that an equally good student could be trained without a teacher, and two studies suggest that this is not always true.

### Students of a finished network

The DINO type of Lecture 1 has a teacher that changes during the training. Here, the teacher is finished and stays fixed. For each image, it computes its embeddings, and the student is trained to compute the same from the same image. This is called knowledge distillation. The teacher is usually larger than the student. No labels are needed.

Large companies use the procedure for their own model families. On images from the web, the makers of DINOv3 trained one network of 6.7 billion weights from the beginning, and nine smaller ones, five Vision Transformers [DINOv3 model card, You need to agree to share your Hugging Face information to access this model] and four networks with convolutions [DINOv3 model card, You need to agree to share your Hugging Face information to access this model], by distillation from it. One of them is a ViT-B with patches of 16 pixels [DINOv3 model card, You need to agree to share your Hugging Face information to access this model], a ViT-B/16.

This is exactly the network that the group wants. For its main plan, it therefore does not have to distil at all, because the makers have done it. Distillation becomes interesting if the group needs a network that nobody offers: a smaller one that runs inside the camera, for example, or one that learns from the teacher on the group’s own photographs.

**To remember.** Before distilling, look whether the model family already contains a student of the desired size. Many open encoders of ordinary size are themselves students.

### The break-even

Assume that a team needs several encoders, for example one for each of several devices. It can train each from random weights. Or it trains one large teacher and distils all encoders from it. Three costs decide:

- $C_T$, the cost of training the teacher, paid once,
- $C_S$, the cost of distilling one student, including the passes through the teacher,
- $C_F$, the cost of training one equally good encoder from random weights.

For $K$ encoders, the first way costs $K\,C_F$ and the second $C_T + K\,C_S$. Distillation is cheaper if

$$
C_T + K\,C_S \;<\; K\,C_F , \qquad \text{that is, if} \qquad K \;>\; K^* = \frac{C_T}{C_F - C_S} .
$$

The number $K^*$ is called the break-even. Each student saves the difference $C_F - C_S$, and $K^*$ says how many such savings are needed to pay for the teacher. If the distillation costs more than the training from random weights, it never pays.

**To remember.** Three hours decide whether an own teacher pays: those of the teacher, those of one distilled student, and those of one student without a teacher. If a paper reports only the second, it cannot answer the question.

### A case with reported hours

All three costs are rarely published. For satellite images, they can be collected from two papers. TerraMind is a family of encoders for satellite images, each trained on its own (Jakubik et al. 2025). Its large network, a ViT-L, took 10 days on 32 A100 GPUs [Jakubik et al. 2025, Section 4.2 Pre-training], or 7,680 GPU-hours. The middle one, a ViT-B, took 6 days on as many [Jakubik et al. 2025, Section 4.2 Pre-training], or 4,608. Another group later distilled a ViT-B from the large network in 43 hours on one GPU of the type RTX A6000 [Hamon et al. 2026, Abstract]. On nine test collections, this student was even better than the published ViT-B of the TerraMind family (§6), so we count it as an equal one.

> **Calculation.** Training of the TerraMind models: Large: 10 days × 24 × 32 GPUs = 7,680 GPU-hours; Base, main text: 6 days × 24 × 32 = 4,608; Base, appendix: 12 days × 24 × 32 = 9,216

The break-even is then 7,680 ÷ (4,608 − 43) = 1.7. From the second encoder of this size on, the own teacher would have been the cheaper way. Figure 2 shows the two ways as lines.

> **Calculation.** Break-even with the hours of the main text: 7,680 ÷ (4,608 − 43) = 1.68

**Figure 2.** An own teacher costs many hours at first, and each student saves a part of them again. The steep line shows the total hours if every encoder is trained on its own. The flat line begins with the hours of the teacher, and each student adds very little. They cross between the first and the second encoder. *Try:* use the hours of the appendix, charge the teacher with all pretraining experiments (“All runs”), or take a public teacher. With these options, the crossing lies between 0.8 and 6.6 encoders, and with the public teacher it disappears. The text below names a less favourable way of charging, with 8.3. *Simplified:* all encoders have the size ViT-B and are treated as equally good. Hours on A100 and on RTX A6000 GPUs are added without conversion.

The 1.7 looks more certain than it is. Three weaknesses are worth knowing, because other calculations of this kind have them too.

- **The source contradicts itself.** The appendix of the TerraMind paper gives 12 days and 9,216 hours [Jakubik et al. 2025, Section 9.2 TerraMind] for the same ViT-B, twice the value of the main text. The break-even is then 0.84. [Calculation: Break-even with the hours of the appendix: 7,680 ÷ (9,216 − 43) = 0.84] This would mean that the large network was cheaper to train than the smaller one, which is implausible for the same number of tokens. The paper does not resolve the contradiction.
- **The student does less.** It processes only one kind of satellite image, whereas the published network processes several. The number holds for a team that needs only this kind, and if an own encoder for one kind would cost as many hours. This is plausible but not shown. A ViT-B of TerraMind with one kind of image as direct input and most data in the form of tokens [Jakubik et al. 2025, Section 4.2 Pre-training] took the same 6 days.
- **The final run is not the project.** The authors state about 30,000 GPU-hours [Jakubik et al. 2025, Section 9.2 TerraMind] for all pretraining experiments together. If the teacher is charged with all of them, the break-even is 6.6 or 3.3, depending on the hours of the ViT-B. [Calculation: Break-even with all pretraining experiments: Main text: 30,000 ÷ (4,608 − 43) = 6.6; Appendix: 30,000 ÷ (9,216 − 43) = 3.3] The passage does not make clear whether the final run of the large network is included. If it comes on top, the break-even rises to 8.3. [Calculation: Break-even if the final run is added to all experiments: 30,000 + 7,680 = 37,680 GPU-hours; 37,680 ÷ (4,608 − 43) = 8.3] Both ways of charging are unfavourable to the teacher, because some of these experiments would also be needed for encoders without a teacher.

For the group, the case ends earlier. A teacher like the large TerraMind network would cost 5.7 of its weeks. The question of how many students justify an own teacher concerns organisations with a large budget and several products.

> **Calculation.** Weeks of the group for the TerraMind-Large teacher: 7,680 ÷ 1,344 = 5.7

**To remember.** Calculate the break-even with the lowest and the highest plausible value of each of the three costs, and not with one number. In the TerraMind case, the result lies between less than one and about eight encoders.

### Two conditions on which the calculation rests

**Who has already paid for the teacher.** A cost that has been paid and cannot be recovered does not influence the next decision. For a team that downloads a public teacher, $C_T$ is zero, and so is the break-even. Distillation then pays from the first student, provided it is cheaper than a training without a teacher and the result is as good. The same holds for a company that needs the large network anyway, for example as a product. This is why the few hours of a distillation and the high hours of its teacher are both true, and why they answer different questions. “Our model was trained in 43 hours” is the right number for a user who has the teacher. It is the wrong one for the question of how much computation the model contains.

**Whether an equal student exists without a teacher.** The formula compares two ways to the same quality. The makers of DINOv2 tested this assumption once. They trained a ViT-L from random weights and distilled another from their largest network. The distilled one was better in all 12 tests [Oquab et al. 2023, Section 6.5 Impact of Knowledge Distillation]. If no training without a teacher reaches the quality of the student, $C_F$ has no value, and the break-even cannot be calculated. The teacher then buys quality and not hours, and the question becomes whether this quality is worth its cost.

The test has limits. It covers one size, the results are shown only in a figure, and the spread between runs is not given. According to the tables of the paper, the two networks also differ slightly in their construction, because the distilled one uses a simpler inner block [Oquab et al. 2023, Table 17]. For a smaller size, the study with satellite images in §6 points in the same direction. A distilled ViT-B was two points better than a published one of the same construction, which had been trained on the same images without a teacher. For photographs, we found no comparison at the smaller sizes.

**To remember.** Ask two questions before using the formula: is the teacher already paid for, and could a network without a teacher become equally good? If the first answer is yes, the training of the teacher no longer counts, and distillation pays as soon as a student costs less than a training without a teacher. If the second is no, the formula does not apply.

Storing the outputs of the teacher

A finished teacher gives the same output for the same image in every pass, so its outputs could be computed once and stored. This box calculates when this pays.

In the distillation from §4, transferred to the group with a ViT-L/16 as the teacher, the teacher causes 37% of the work. One pass of all photographs takes it 3.1 GPU-hours, and 38 passes 120. With stored outputs, one pass is enough. Three conditions limit the saving.

> **Calculation.** What storing saves: Share of the teacher in the work: 123 ÷ 332 = 37%; One pass of the teacher over all photographs: 3.1 GPU-hours; 38 passes: 120 GPU-hours of 324

- **The image must not change.** If a different section is cut out in every pass, the stored output no longer fits. Theia, a model for robots, stored the outputs of its teachers and used no random changes of the images [Shang et al. 2024, Table 5].
- **The storage must be large enough.** The outputs for all patches take 4.0 terabytes, those of the class token alone 20 gigabytes. [Calculation: Storage for the teacher’s outputs, 10 million photographs, 2 bytes for each number: All patches: 10⁷ × 196 × 1,024 × 2 bytes = 4.0 terabytes; Only the class token: 10⁷ × 1,024 × 2 bytes = 20 gigabytes]
- **The outputs must be read fast enough.** The faster student would need 1.7 gigabytes in each second. [Calculation: Reading speed if the outputs are stored: Student alone, at 35% of the peak: 4,173 images per second on eight GPUs; Each image: 196 × 1,024 × 2 bytes = 0.4 megabytes; Together 1.7 gigabytes per second] The authors of Theia name the transfer of these data [Shang et al. 2024, Appendix B Training] as one of the two main limits of their training.

**To remember.** Storing pays if the teacher is much larger than the student, if the images are used many times without random changes, and if the disks are fast. With one pass over the data, it saves nothing.

Passes of the teacher, students of different size, and the family of DINOv3

The formula of the open text treats all students alike and includes the passes of the teacher in $C_S$. This box removes both simplifications, with an invented example.

**Students of different size.** If the encoder number $k$ costs $C_{F,k}$ without a teacher and $C_{S,k}$ with one, the teacher pays as soon as the sum of all savings is larger than its cost:

$$
\sum_{k=1}^{K} \left( C_{F,k} - C_{S,k} \right) \;>\; C_T .
$$

Large students usually bring the largest savings, because they are expensive without a teacher.

**An assumed family.** The makers of DINOv3 report 61,440 GPU-hours for the teacher and about 9 million for the whole project (see Lecture 1 §6), but no hours for the students. If a student cost 1,500 hours, and 15,000 without a teacher, both of which are invented, the break-even would be 4.55 for the final run and 667 for the whole project. With nine students, the family would have paid for the first and not for the second.

> **Calculation.** Break-even for an assumed family of DINOv3 students: Final run: 61,440 ÷ (15,000 − 1,500) = 4.55; Whole project: 9,000,000 ÷ 13,500 = 667

**Passes of the teacher.** A very large teacher can need more work for its outputs than the student for its training. According to the makers of DINOv3, the difference can amount to orders of magnitude [Siméoni et al. 2025, Section 5.2 Model Distillation, ‘Efficient Multi-Student Distillation’]. They therefore train several students at the same time and compute the outputs only once for all [Siméoni et al. 2025, Section 5.2 Model Distillation, ‘Efficient Multi-Student Distillation’]. If these passes cost another 5,000 hours in the invented example, the break-even would be 7.23 if every student paid them, and 4.92 if they were paid once.

> **Calculation.** Passes of the teacher in the assumed family, 5,000 GPU-hours: Paid by each student: 61,440 ÷ (15,000 − 1,500 − 5,000) = 7.23; Paid once for all: (61,440 + 5,000) ÷ 13,500 = 4.92

**To remember.** With a very large teacher, distil all students in one run. The passes of the teacher are then paid once, like its training.

## 4. One teacher and a small collection

**In short.** An open encoder can be distilled into a smaller one with a public collection of 1.3 million images. In the recipe Proteus, the student equalled the makers’ own small model on ImageNet, but the small and the middle student stayed behind it on average over twelve other collections. In the one comparison that we found, larger teachers made the small student worse. Transferred to the group, such a run would take between a quarter and half of the week.

The images from which the large open encoders learned are often not published. If a student needed the same images, nobody outside could distil one. The authors of Proteus asked whether the much smaller ImageNet-1K is enough (Zhang et al. 2024). The images serve only to make the teacher produce outputs, and the student learns from these outputs.

### The recipe

The student is an ordinary Vision Transformer with random weights at the beginning [Zhang et al. 2024, Section 1 Introduction]. Teacher and student see the same image. The student has to match the outputs of the teacher in two ways: for the whole image and for its patches. In addition, it receives a second version of the image in which patches are hidden, and it has to give the outputs that the teacher computes from the complete image. Since the outputs of the two networks have different widths, a small linear layer translates between them, and it is discarded after the training.

The labels of ImageNet are not used, although they exist. The authors argue that a network trained with labels adapts to the 1,000 classes of this collection [Zhang et al. 2024, Section 2.1 Proxy Dataset]. For the same reason, they do not let the student imitate class scores. Such scores have only as many numbers as there are classes, and what the teacher knows beyond the classes is lost in them.

The training follows a common recipe: 300 epochs, eight A100 GPUs, and 1,024 images in each step [Zhang et al. 2024, Section 3.1 Experimental Setup], or 256 for the largest student [Zhang et al. 2024, Section 3.1 Experimental Setup]. One restriction matters for the choice of the teacher. Student and teacher must cut the image into patches of the same size [Zhang et al. 2024, Section 5 Discussion], because their outputs are compared patch by patch.

**To remember.** Let the student imitate the embeddings and not the class scores if it is to be used for other tasks later. Choose a teacher with the same patch size, or plan for an interpolation of its outputs.

### What the students reach

The makers of DINOv2 distilled small models themselves, from their largest network and with their own 142 million images. Proteus can be compared with these models directly. All numbers come from the linear test with a fixed encoder. Each student of Proteus had the DINOv2 model one size larger as its teacher, whereas DINOv2’s own students all learned from the largest [Zhang et al. 2024, Table 7].

| Network  | Model   |      Images |                       ImageNet-1K |      Mean of 12 other collections |
|:---------|:--------|------------:|----------------------------------:|----------------------------------:|
| ViT-S/14 | DINOv2  | 142 million | 81.1 [Zhang et al. 2024, Table 4] | 87.6 [Zhang et al. 2024, Table 4] |
| ViT-S/14 | Proteus | 1.3 million | 81.8 [Zhang et al. 2024, Table 4] | 85.8 [Zhang et al. 2024, Table 4] |
| ViT-B/14 | DINOv2  | 142 million | 84.5 [Zhang et al. 2024, Table 7] | 90.0 [Zhang et al. 2024, Table 7] |
| ViT-B/14 | Proteus | 1.3 million | 84.9 [Zhang et al. 2024, Table 7] | 88.6 [Zhang et al. 2024, Table 7] |
| ViT-L/14 | DINOv2  | 142 million | 86.3 [Zhang et al. 2024, Table 7] | 91.0 [Zhang et al. 2024, Table 7] |
| ViT-L/14 | Proteus | 1.3 million | 86.2 [Zhang et al. 2024, Table 7] | 91.0 [Zhang et al. 2024, Table 7] |

In the column ImageNet-1K, the two families are equal within one point, which is the limit below which Lecture 1 calls a difference undecided. This is also the column in which Proteus has an advantage, since it was trained on exactly these images. The last column is more informative for other tasks. The small student is 1.8 points behind, the middle one 1.4, and the large one is equal.

The mean hides where the difference lies. The small student has 95.7 [Zhang et al. 2024, Table 4] against 95.1 [Zhang et al. 2024, Table 4] on breeds of pets, but 65.5 [Zhang et al. 2024, Table 4] against 74.4 [Zhang et al. 2024, Table 4] on types of aircraft. The authors explain the lag on aircraft and two other collections with the images of DINOv2, for which similar images to these very collections [Zhang et al. 2024, Section 3.3 Compressing DINOv2, ‘3.3.1 Target Model: ViT-S’] had been searched on the web. DINOv2 therefore has an advantage there that has nothing to do with distillation.

The student also adopts what its teacher does badly. On photographs of traffic signs, DINOv2 is clearly weaker than CLIP, an encoder that was trained on images with captions. A ViT-B/14 that learned from DINOv2 reaches 76.4% [Zhang et al. 2024, Table 17], and one that learned from CLIP, with the same images, 87.6% [Zhang et al. 2024, Table 17]. The images cannot explain so large a difference, so the teacher must have caused most of it. A smaller part may come from the recipe, because for CLIP the losses for the patches were left out [Zhang et al. 2024, Section 3.4 Generalization to Other Approaches]. The student can be a little better than its teacher’s family, since DINOv2’s own ViT-B/14 reaches 73.5% [Zhang et al. 2024, Table 17], but the weakness remains.

**To remember.** Judge a distilled network by collections that neither the student nor the teacher was trained on. Equality on ImageNet says little if the student learned from ImageNet.

### A larger teacher is not always a better one

It seems obvious to take the best available teacher. One comparison speaks against it. The authors trained the same ViT-S with three teachers of the family DINOv2:

| Teacher               | Mean of the 12 collections, student ViT-S/14 |
|:----------------------|---------------------------------------------:|
| ViT-B/14              |           85.8 [Zhang et al. 2024, Table 18] |
| ViT-L/14              |           82.2 [Zhang et al. 2024, Table 18] |
| ViT-g/14, the largest |           80.6 [Zhang et al. 2024, Table 18] |

With the largest teacher, the student lost more than five points. The authors suspect that the difference in width [Zhang et al. 2024, A.7 Teacher Choice] between the outputs is the reason, but they did not test this. A rule for all recipes does not follow. DINOv2’s own ViT-S was distilled from the same largest network, with other losses and far more images, and it reaches 87.6 [Zhang et al. 2024, Table 18].

**To remember.** In a recipe like Proteus, begin with a teacher one size larger than the student. It is cheaper for each image, and for the small student it was also better. Try a larger one only in a short comparison.

### Hours for the group

The distillation of the ViT-S took 30 hours on eight A100 GPUs [Zhang et al. 2024, Table 19], or 240 GPU-hours. By the method of Lecture 1, one can calculate the share of the peak speed that this run used, which is about 17%.

> **Calculation.** Used share of the peak in the Proteus run: Student ViT-S/14, two passes forward and backward: 2 × 3 × 12.1 = 73 GFLOP; Teacher ViT-B/14, forward: 46 GFLOP, together 119; 384 million images at 35% of the peak: 116 GPU-hours; Reported: 240, so the share is 35% × 116 ÷ 240 = 17%

The group would distil a ViT-L/16 into a ViT-B/16, with its own photographs in place of ImageNet. It processes the same number of images, 384 million, which correspond to 38 passes over its collection. At 35% of the peak speed, this takes 324 GPU-hours. At the share of the Proteus run, it would take 667, half of the week.

> **Calculation.** Epochs of the group that contain as many images: 300 epochs × 1.28 million = 384 million images; 384 ÷ 10 = 38 epochs of the group

> **Calculation.** Distillation of a ViT-L/16 into a ViT-B/16: Student, two passes forward and backward: 2 × 3 × 34.9 = 209 GFLOP; Teacher, one pass forward: 123 GFLOP; Sum: 332 GFLOP for each image; 384 million images at 35% of the peak: 324 GPU-hours

> **Calculation.** Distillation at the share of the Proteus run: 324 × 35 ÷ 17 = 667 GPU-hours; 667 ÷ 1,344 = 50% of the week

In hours, this is about as much as an own run of MAE with 300 epochs. Distillation processes an eighth of the images, but each image costs almost six times as much work. At an equal share of 35%, it needs 324 hours and MAE 438. With the two shares that follow from measured runs, 17% for Proteus and 33% for MAE (see Lecture 1 §4), it needs 667 hours and MAE 465, and the order turns around. Against MAE, a saving of hours is therefore uncertain, and the advantage to be expected from distillation is the quality that the teacher brings with it. The numbers of images are those of the two recipes and were not chosen for equal quality.

> **Calculation.** Distillation and MAE at different shares of the peak: Both at 35%: 324 and 438 GPU-hours; Both at 17%: 667 and 438 × 35 ÷ 17 = 902; Distillation at 17%, MAE at 33%: 667 and 438 × 35 ÷ 33 = 465

Whether the group’s nearly identical photographs are as suitable for distillation as the varied images of ImageNet is not known. The satellite study in §6 found that 1% of its images was too few, and saw no loss with 10%.

**To remember.** Compare distillation with own pretraining by the quality at the same number of hours. For a network of ordinary size, the hours of the two can be similar.

The three losses of Proteus

For the class token $v^{cls}$ of the student and $v'^{cls}$ of the teacher, and a small layer $P^{cls}$ that translates between the widths, the first loss is the squared distance

$$
\mathcal{L}_{token} = \left\| P^{cls}(v^{cls}) - v'^{cls} \right\|_2^2 .
$$

The second loss has the same form and compares all outputs of the last layer, class token and patches. Without it, the first loss alone does not ensure good results for tasks that need an answer for each pixel [Zhang et al. 2024, Section 2.2 Proxy Task]. The third loss uses the version of the image with hidden patches. The student sees only this version, the teacher the complete image, and the outputs of the patches are compared:

$$
\mathcal{L}_{patch} = \left\| P^{patch}(v_{mask}^{patch}) - v'^{patch} \right\|_2^2 .
$$

Each layer $P$ consists of a normalisation and a linear map [Zhang et al. 2024, Section 2.2 Proxy Task]. The three losses are added with equal weights of 1 [Zhang et al. 2024, Section 2.2 Proxy Task], which were not tuned. The second version of the image requires a second pass of the student. This is why our calculation of the hours counts the student twice.

**To remember.** If the student is later to mark regions or estimate depth, it has to match the patches of the teacher and not only the class token.

Further results of Proteus: depth, fewer images, and training with labels

**Depth and regions.** In estimating depth, the small student remains behind DINOv2 [Zhang et al. 2024, Section 3.3 Compressing DINOv2, ‘3.3.1 Target Model: ViT-S’]. If the whole network is fine-tuned, the distance shrinks with the size of the network [Zhang et al. 2024, Section 3.3 Compressing DINOv2, ‘3.3.2 Scaling Up’], and the large student is slightly better on one collection of indoor photographs.

**Fewer images.** If images of only 200 of the 1,000 classes were used, the linear test on ImageNet fell by 1.8 points [Zhang et al. 2024, Section 3.5 Analysis on Proxy Dataset]. The variety of the images mattered more than their number. With changed sections of one single large picture [Zhang et al. 2024, Section 3.5 Analysis on Proxy Dataset] as the whole collection, the mean of the twelve collections still reached 68.7 [Zhang et al. 2024, Table 10] instead of 85.8.

**Training with labels.** A ViT-S trained on the same images with labels and a teacher with convolutions needed the same 30 hours [Zhang et al. 2024, Table 19]. On ImageNet, the two networks were within one point. On the twelve other collections, Proteus reached 85.8 and the network trained with labels 77.8 [Zhang et al. 2024, Table 3]. At equal hours of training, Proteus was thus better on new tasks. The comparison changes three things at once, the teacher, the use of labels, and the size of the patches (14 pixels for Proteus, 16 for the other network), so the cause remains open.

**To remember.** For distillation, choose the images by variety first and by number second.

## 5. Several teachers

**In short.** Open encoders have different strengths, and one student can learn from several of them through separate heads. The student keeps one part for each teacher, so it can later replace that teacher. In a first version, each teacher supervised only certain image sizes, and the student changed its behaviour between them. The remedy was to let every teacher supervise every size. Such students come close to much larger encoders in the tests of their makers, but they do not reach each teacher in its own task. Further teachers do not help automatically.

CLIP connects images with texts, DINOv2 describes regions well, and SAM finds the borders of objects. An application that needs all three would have to run three encoders. A student with several teachers runs only one.

### One encoder with several heads

AM-RADIO trains a student with CLIP, DINOv2, and SAM [Ranzinger et al. 2023, Section 3.1 Overview] as fixed teachers. The student has one common encoder. On top of it sit small networks of two layers, called heads. Each teacher has two of them [Ranzinger et al. 2023, Section 3.2 Adaptor Heads], one for the embedding of the whole image and one for the patches. A head translates the common embedding into the form of its teacher.

The heads solve a problem of contradiction. The three teachers give different outputs for the same image, and one output cannot be equal to all of them. The common encoder only has to contain the information from which each head can compute its version. After the training, the heads can be kept. With the head for CLIP, for example, the student works together with CLIP’s text encoder.

**To remember.** Consider several teachers if one application needs several abilities at the same time. If it needs only one, compare with the single teacher for this ability first.

### Every teacher at every image size

The teachers accept images of different sizes. In AM-RADIO, CLIP and DINOv2 supervised the student at small images, and SAM at 1,024 pixels [Ranzinger et al. 2023, Section 4 Implementation Details]. The student found a solution that nobody had wanted. It learned two behaviours and chose between them by the size of the image. Small images gave embeddings like those of DINOv2, and large images embeddings like those of SAM [Heinrich et al. 2025 (RADIOv2.5), 3.1. Achieving Multi-Resolution Robustness]. In a test with increasing size, the error against DINOv2 jumped at 720 pixels [Ranzinger et al. 2023, Figure 5]. The training loss gives no hint of this, because it was never computed for the missing combinations.

**Figure 3.** In the first version, only SAM supervised the student at the largest images. Each row is a teacher, each column an image size of the student. A filled field means that this teacher supervised the student at this size. *Try:* switch to RADIOv2.5. All nine fields are filled, and the change of behaviour disappeared. *Simplified:* three sizes, no loss weights, and no order of the training stages.

The successor RADIOv2.5 filled the gaps, as Figure 3 shows. Where a teacher cannot process a size, the images or the outputs are adapted. DINOv2 accepts all sizes. For CLIP, the outputs of the student are reduced to the size of CLIP’s. For SAM, several small images are joined into a large one, and its output is cut apart again. According to the authors, this removed the change of behaviour [Heinrich et al. 2025 (RADIOv2.5), 1. Introduction].

**To remember.** For several teachers, draw up a table of teachers and image sizes. For each empty field, test the student there, because its loss will not show an error.

### A newer family, and what a further teacher brings

C-RADIOv4 is the newest version for which we have a report (Ranzinger et al. 2026). It replaces the teachers by their successors, SigLIP2, DINOv3, and SAM3 [Ranzinger et al. 2026, Section 2.1 Updated Teachers]. In marking regions, the student with 631 million weights comes close to its much larger teacher. The measure is the mIoU on the collection ADE20K, with a fixed encoder:

| Encoder                                    |       Weights |                        mIoU on ADE20K |
|:-------------------------------------------|--------------:|--------------------------------------:|
| DINOv3, the teacher                        | 6,716 million | 55.9 [Ranzinger et al. 2026, Table 1] |
| DINOv3 H+, distilled from it by the makers |   841 million | 54.8 [Ranzinger et al. 2026, Table 1] |
| C-RADIOv4, larger version                  |   631 million | 55.2 [Ranzinger et al. 2026, Table 1] |
| C-RADIOv4, smaller version                 |   412 million | 55.1 [Ranzinger et al. 2026, Table 1] |

The students are within one point of each other. The table comes from the makers of C-RADIOv4, and it reports no spread. Hours are not given in the report either, so nothing can be said about quality at equal cost.

The report states openly what the third teacher contributed. In the makers’ tests, SAM3 brought no improvement [Ranzinger et al. 2026, Section 1 Description]. It was kept so that the student can replace the encoder of SAM3 in its program. The replacement has a price. In a test in which objects named by a text have to be found and outlined, the original reaches a score of 54.1 [Ranzinger et al. 2026, Table 5] and the best student 44.7 [Ranzinger et al. 2026, Table 5]. The distance is smaller, 1.4 and 4.9 points, in the two parts of the test that consist mostly of natural images [Ranzinger et al. 2026, Section 3.2 SAM3], and more than 12 points in three of the other five.

For recognising species, the group needs one good embedding for each photograph and no text encoder. Several teachers would add hours and settings without a visible benefit. If it later wants to search the photographs with words or to outline the animals, a finished encoder of the C-RADIO type is a candidate for the first test in §7.

**To remember.** Before adding a teacher, state the task that would become better through it, and test the student on this task with and without it.

Keeping the teachers in balance

The losses of several teachers are added. A teacher whose outputs vary with large numbers then receives more influence, although nobody has decided so.

**The outputs of the patches.** In AM-RADIO, the loss for the patches consists mostly of the cosine distance, which compares directions, with a small part that compares the lengths [Ranzinger et al. 2023, Section 3.4 Loss Formulation]. The length matters if the student is to replace the teacher in a finished program. A later study of the same group measured that the outputs of SAM vary much more strongly than the others, so that a student without correction spends most of its effort on SAM [Ranzinger et al. 2024, Section 4 Results]. Its remedy, PHI-S, rotates the outputs of each teacher so that all numbers vary equally, and scales them. The step can be inverted [Ranzinger et al. 2024, Section 2.2 Normalization], so the original outputs can be recovered after the training. In the comparison of the study, this method had the best average rank [Ranzinger et al. 2024, Section 4 Results] for both sizes of the student.

**The embedding of the whole image.** C-RADIOv4 found a similar imbalance between directions. The embeddings of DINOv3 are spread over a much wider range of angles than those of SigLIP2, 2.186 [Ranzinger et al. 2026, Table 3] against 0.694 [Ranzinger et al. 2026, Table 3] in the measure of the report. Without correction, DINOv3 would dominate the loss [Ranzinger et al. 2026, Section 2.5 Balanced Summary Loss]. The report therefore divides each angle by the spread of its teacher.

**Small images for SAM.** SAM expects 1,024 pixels. For a student at 432 pixels, four images with a border [Heinrich et al. 2025 (RADIOv2.5), 4.3. Mosaic Augmentation] are joined into one. This also saves work, because the teacher with the highest cost runs once for four images.

> **Calculation.** Mosaic for SAM at 432 pixels: 1,024 ÷ 432 = 2.4, so 2 × 2 images; 2 × (432 + 80) = 1,024 pixels

**To remember.** Measure the size of each teacher’s loss at the start of the training. If one is many times larger than the others, scale the outputs before changing the weights by trial.

A student with 98 million weights against DINOv2-g

RADIOv2.5-B has 98 million weights and reaches 48.94 [Heinrich et al. 2025 (RADIOv2.5), 6. Related Work] mIoU on ADE20K. DINOv2-g with 1,137 million weights has 48.68 [Ranzinger et al. 2023, Table 1] in the table of the AM-RADIO paper. From this, one could conclude that a student 11.6 times smaller equals its teacher.

> **Calculation.** Size of the students relative to DINOv2-g: RADIOv2.5-B: 1,137 ÷ 98 = 11.6 times smaller; E-RADIO-L: 48.22 − 48.68 = −0.46 points; RADIO-ViT-H/16: 51.34 − 48.68 = +2.66 points

The two numbers were not measured in the same way. For RADIOv2.5, the test was carried out at three image sizes, and the best result counts [Heinrich et al. 2025 (RADIOv2.5), 5.1. Evaluation Benchmarks]. DINOv2 was tested at 518 pixels [Ranzinger et al. 2023, Section 5.3 Semantic Segmentation Linear Probing]. The paper on DINOv3 gives DINOv2-g 49.5 [Siméoni et al. 2025, Table 3] for the same collection. The difference between two measurements of the same model is thus larger than the difference between the two models.

Inside the AM-RADIO paper, where the procedure is the same, the picture is clearer. A student with 391 million weights is 0.46 points behind [Ranzinger et al. 2023, Table 1] DINOv2-g, which is undecided, and one with 653 million is 2.66 points ahead.

**To remember.** Compare results on ADE20K only within one table with one procedure. Across papers, the same encoder can differ by about one point.

Theia: choosing teachers for robots

Theia is a small encoder for the control of robots, distilled from several open encoders on ImageNet (Shang et al. 2024). Its training took 50 epochs and 152 GPU-hours [Shang et al. 2024, Table 7] on H100 GPUs, without the hours of the teachers.

The authors tested which teachers are useful. Five were available. A student of all five was better than four of the five students with one teacher, but worse than the student of the ViT alone [Shang et al. 2024, Section 4.4 Ablation Studies, ‘Selection of Teacher Models’], a network trained with labels. The best choice was three teachers, CLIP, DINOv2, and the ViT. The choice was made with simulated tasks, and with the smallest version of the student.

On real robots, Theia with 86 million weights was compared with larger encoders, among them E-RADIO, a student with several teachers and 390 million weights. Theia had the highest success rate in all tasks except one [Shang et al. 2024, Section 4.3 Real World Robot Learning]. Each rate rests on 50 or 20 trials [Shang et al. 2024, Table 2]. With 20 trials, one more success changes the rate by five points.

**To remember.** Choose the teachers by tests on the target task. A teacher with good general results can harm the student.

## 6. Images far from ordinary photographs

**In short.** Most open encoders learned from photographs on the web. For satellite images, distillation from a specialised teacher worked very well and cost little. In a comparison with the same recipe, an encoder trained on satellite images was better at measuring heights, and one trained on web images was better at finding objects. In classification, the two were about equal. For X-ray images of castings, a well-known open encoder was worse than an old one trained with labels, and for galaxies, three of four small networks trained on the own images were better than a small DINOv3 with fixed weights. The distance of the own images from ordinary photographs is therefore a reason for a test, and only a failed test is a reason for an own pretraining.

### Satellite images: distillation instead of repetition

Encoders for satellite images are often offered in several sizes, each trained from random weights. One study asked whether the smaller sizes could be distilled from the large one instead (Hamon et al. 2026). Its teacher is the ViT-L of TerraMind, whose hours §3 used. The student matches the patches of the teacher, with a small network of two layers between them. All students were trained on one GPU [Hamon et al. 2026, Section 4.1 Distillation protocol], and tested with nine collections. For each, a further network was trained with labels on the fixed encoder.

| Family    | Size               |              Published model, mIoU |              Distilled model, mIoU |
|:----------|:-------------------|-----------------------------------:|-----------------------------------:|
| TerraMind | ViT-L, the teacher | 60.22 [Hamon et al. 2026, Table 2] |                                    |
| TerraMind | ViT-B              | 58.82 [Hamon et al. 2026, Table 2] | 60.69 [Hamon et al. 2026, Table 2] |
| TerraMind | ViT-S              | 56.23 [Hamon et al. 2026, Table 2] | 59.25 [Hamon et al. 2026, Table 2] |
| CROMA     | ViT-B              | 55.83 [Hamon et al. 2026, Table 2] | 57.88 [Hamon et al. 2026, Table 2] |

The distilled networks are two to three points better than the published ones of the same size. For the ViT-B of TerraMind, the distillation took less than 1% of the hours of the published model. The training of the teacher is not included, and the hours come from two types of GPU (§3). Such a result deserves three questions.

> **Calculation.** Student against the released TerraMind-Base: Appendix: 43 ÷ 9,216 = 0.5%; Main text: 43 ÷ 4,608 = 0.9%

**Was everything else equal?** For TerraMind, no. The students have another construction, and they process only one kind of satellite image, whereas the published models process several. The authors say themselves that the gains cannot be attributed to distillation alone [Hamon et al. 2026, Section 6 Discussion and Limitations]. For the second family, CROMA, construction and images are the same, and the gain is of similar size.

**How large is the chance?** Each number is the mean of three runs, with spreads of 0.1 to 0.7 points. Only the training with labels was repeated [Hamon et al. 2026, Section 4.2 Evaluation protocol], however. Each distillation seems to have been carried out once, so the chance between distillations is not in the spread. That all four comparisons of the paper, three of which stand in the table, point in the same direction makes chance alone an unlikely explanation.

**How many images were needed?** With 1% of the images and the same number of steps, the result was about one point lower [Hamon et al. 2026, Section 5.1 Training extent and data diversity] than with all of them, and with 10%, no difference could be found. The images were also among those from which the teacher had learned.

**To remember.** If a strong specialised encoder exists in a large size only, distil it before training a smaller one from random weights. Check whether the comparison in the paper repeated the distillation or only the test.

### One recipe, two collections

Is a general encoder sufficient, or does one need images from the own field? Comparisons are usually difficult, because the models differ in everything. The makers of DINOv3 provide an unusually clean case. They trained their largest network twice, once on web images and once on 493 million satellite images [Siméoni et al. 2025, Section 8.1 Pre-Training Data and Benchmarks], with almost the same settings [Siméoni et al. 2025, Section 8.1 Pre-Training Data and Benchmarks]. The length of the training and the number of images differed. In the tests, both encoders stayed fixed [Siméoni et al. 2025, Section 8.3 Comparison to the Earth Observation State of the Art], and only the parts on top of them were trained with labels.

| Task on satellite and aerial images                                   |                                                                        Trained on web images |                                                                  Trained on satellite images |
|:----------------------------------------------------------------------|---------------------------------------------------------------------------------------------:|---------------------------------------------------------------------------------------------:|
| Height of trees (Open-Canopy), mean error in metres (lower is better) |                                                         2.17 [Siméoni et al. 2025, Table 17] |                                                         2.02 [Siméoni et al. 2025, Table 17] |
| Classification, mean of six collections (GEO-Bench), %                | 81.6 [Siméoni et al. 2025, Section 8.3 Comparison to the Earth Observation State of the Art] | 81.1 [Siméoni et al. 2025, Section 8.3 Comparison to the Earth Observation State of the Art] |
| Regions, mean of six collections (GEO-Bench), mIoU                    | 75.9 [Siméoni et al. 2025, Section 8.3 Comparison to the Earth Observation State of the Art] | 75.0 [Siméoni et al. 2025, Section 8.3 Comparison to the Earth Observation State of the Art] |
| Finding objects (DIOR), average precision                             |                                                         80.5 [Siméoni et al. 2025, Table 19] |                                                         76.6 [Siméoni et al. 2025, Table 19] |

The authors conclude that the benefit of images from the own field depends on the task [Siméoni et al. 2025, Section 8.3 Comparison to the Earth Observation State of the Art], and the table shows this. For the height of trees, the own field helped, by the mean error also in the four further tests of the paper [Siméoni et al. 2025, Table 17]. For finding objects, the web images were better, and so they were on one of two further collections for regions (iSAID), with 71.4 [Siméoni et al. 2025, Table 19] against 64.8 [Siméoni et al. 2025, Table 19] mIoU. On the other (LoveDA), they were ahead by less than one point. For classification and regions, the means in the table also differ by less than one point and are undecided. Behind the means, single collections differ more. In one of the six for classification, the satellite images were ahead, with 62.3 [Siméoni et al. 2025, Section 8.3 Comparison to the Earth Observation State of the Art] against 57.9 [Siméoni et al. 2025, Section 8.3 Comparison to the Earth Observation State of the Art]. The paper reports no repetition of the training runs.

The result weakens an obvious argument of the group, that wildlife photographs are special and therefore need an encoder of their own. Satellite images look less like web photographs than the group’s pictures do. Even so, hundreds of millions of them brought no advantage on average in naming what such images show, and naming species is what the group wants, with 10 million photographs. Both encoders learned from images in ordinary colours, however. Of the tests in the table, only the one for the height of trees added an infrared channel [Siméoni et al. 2025, Section 8.1 Pre-Training Data and Benchmarks], so the comparison says little about infrared photographs.

**To remember.** Images from the own field are not an advantage in themselves. In this comparison, they helped where the task depended on a property that ordinary photographs do not contain, the height in metres. For naming objects, test a general encoder first.

### X-ray images: the open encoder loses

A study of industrial inspection shows the opposite case (Gharbage et al. 2026). It compares two starting points for the same network with convolutions, a ConvNeXt-T. One was trained on ImageNet with labels, the other distilled from DINOv3 by its makers. Both then learned to find defects, and in one collection aircraft on aerial images [Gharbage et al. 2026, Section 4.2 Datasets, ‘4.2.2 Detection and Localization Datasets’], once with fixed weights and once with weights that were trained further, called fine-tuning.

| Collection                                  | Start       |                                                   Fixed encoder |                                                      Fine-tuned |
|:--------------------------------------------|:------------|----------------------------------------------------------------:|----------------------------------------------------------------:|
| X-ray images of castings, average precision | with labels | 21.3 [Gharbage et al. 2026, Section 5.3 X-ray Defect Detection] | 29.7 [Gharbage et al. 2026, Section 5.3 X-ray Defect Detection] |
| X-ray images of castings, average precision | DINOv3      |  7.9 [Gharbage et al. 2026, Section 5.3 X-ray Defect Detection] | 27.8 [Gharbage et al. 2026, Section 5.3 X-ray Defect Detection] |
| Rubber rings, colour photographs, mIoU      | with labels |                            73.3 [Gharbage et al. 2026, Table 2] |                            73.3 [Gharbage et al. 2026, Table 2] |
| Rubber rings, colour photographs, mIoU      | DINOv3      |                            72.3 [Gharbage et al. 2026, Table 2] |                            75.6 [Gharbage et al. 2026, Table 2] |

On X-ray images, the fixed DINOv3 network reaches about a third of the score of the older start. After fine-tuning, most of the difference has disappeared. On the three collections of colour photographs, DINOv3 was ahead after fine-tuning by 1.0 to 2.3 points. With a fixed encoder, it had no clear advantage there: it was slightly ahead on one collection and behind on the other two. All these values come from a single run each.

The study does not show that DINOv3 fails on every X-ray image. It has one random seed [Gharbage et al. 2026, Table 2], one collection of X-ray images, and one small network with convolutions. The Vision Transformers of the family were left out [Gharbage et al. 2026, Section 3.3 ConvNets Backbones]. In the study of §2, DINOv3 with a ViT-B was a useful start for several medical collections, X-ray images of the chest [Rodas et al. 2025, Section 2.1 Experiments, ‘Datasets’] among them, and continued training improved it further.

Together, the X-ray study and the study of §2 give a rule for the first test. A well-known model needs a competitor, and an old network trained with labels is one that costs almost nothing.

**To remember.** Always test at least two open encoders of different origin, and one of them trained with labels. A ranking from the literature was usually measured on ordinary photographs and need not hold for other images.

### Galaxies: a case for an own run

One result speaks for an own pretraining. The authors of LeJEPA, a recipe that Lecture 4 explains, trained small networks from random weights on 11,000 images of galaxies [Balestriero and LeCun 2025, Section 6.3 In-Domain LeJEPA Outperforms Frontier Model Transfer Learning]. With a fixed encoder, the best of them reached 78.2% [Balestriero and LeCun 2025, Table 3], and the small DINOv3 71.4% [Balestriero and LeCun 2025, Table 3]. After fine-tuning with all labels, the lead was below two points. With 100 labels for each class, another of the own networks had a larger lead, with 75.3 [Balestriero and LeCun 2025, Table 3] against 69.9% [Balestriero and LeCun 2025, Table 3]. In this case, an own run thus won with few images, and these images lie far from the web.

How far this carries is open. The authors tested their own method, and the best own network, a ResNet-34 with convolutions, is also of another kind than DINOv3. It is the best of four, and the weakest of them stayed below DINOv3 with 69.0% [Balestriero and LeCun 2025, Table 3]. The comparison did not include a DINOv3 with continued training.

On ordinary photographs, the result was the reverse. The same study trained five small networks on several further collections and compared them, with fixed weights, with an open I-JEPA model, which is far larger. A different own network was the best on each of the two collections named here. It reached 82.2% [Balestriero and LeCun 2025, Table 5] on flowers and 78.4% [Balestriero and LeCun 2025, Table 5] on food, and the open model 85.8 and 81.1% [Balestriero and LeCun 2025, Table 5]. The own networks had few images to learn from, 1,020 of flowers and 75,750 of food [Balestriero and LeCun 2025, Table 5]. On galaxies, the same large model had only 62.9% [Balestriero and LeCun 2025, Table 5].

For the group, the case is weaker than it looks, because photographs of animals are much closer to web images than galaxies are, and on ordinary photographs the open model was ahead, although there the own networks learned from far fewer images than the group has. We expect it to be strongest for the infrared photographs of the night, but this has not been tested.

**To remember.** An own run is most promising for images that the web hardly contains. Compare it with a fine-tuned open encoder, because the lead can shrink there if many labels exist.

Two teachers for two kinds of satellite image

The study with TerraMind also joined two teachers in one student. TerraMind is strong for images with many colour bands and a coarse resolution, DINOv3 for sharp images with three colours. In contrast to §5, the two teachers never see the same image. Each kind of image has its own input layer [Hamon et al. 2026, Abstract], and the rest of the student is common. No pairs of images of the same place are therefore needed.

| Encoder                           |                         Many bands |                       Sharp images |               All nine collections |
|:----------------------------------|-----------------------------------:|-----------------------------------:|-----------------------------------:|
| TerraMind, ViT-L                  | 65.24 [Hamon et al. 2026, Table 3] |                              53.95 | 60.22 [Hamon et al. 2026, Table 3] |
| DINOv3, ViT-L                     | 58.34 [Hamon et al. 2026, Table 3] |                              59.18 | 58.71 [Hamon et al. 2026, Table 3] |
| one student of both, ViT-B        | 64.12 [Hamon et al. 2026, Table 5] | 58.79 [Hamon et al. 2026, Table 5] | 61.75 [Hamon et al. 2026, Table 5] |
| two separate students, ViT-B each | 65.41 [Hamon et al. 2026, Table 5] | 57.98 [Hamon et al. 2026, Table 5] | 62.11 [Hamon et al. 2026, Table 5] |

For each kind of image, the common student lies between its two teachers and close to the better one. On average over all nine collections, it is better than both. Sharing one network has a small price. With the second teacher, the results for images with many bands fell by 1.29 points [Hamon et al. 2026, Section 5.2 What does the second expert contribute?]. Two separate students are 0.36 points better overall, a difference that three runs of the test cannot decide, and they need twice the storage.

**To remember.** One student for two kinds of image saves storage and administration. Compare it with two separate students, because each kind of image can lose a little.

## 7. An order of tests for one week

**In short.** The group works in five steps, and each costs more than the one before. It fixes the goal and divides its labelled photographs, tests open encoders as they are, tries to improve the best two cheaply, looks for the reason of a failure, and only then starts a long run. The first four steps take 20 GPU-hours, about 1.5% of the week. After each step, a rule that was fixed beforehand says whether the search ends or continues.

| Step | What is done                                                                                  |                                                                                          GPU-hours | What the result leads to                 |
|:-----|:----------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------:|:-----------------------------------------|
| 1    | fix the goal, read the licences, divide the labelled photographs                              |                                                                                                  0 | step 2                                   |
| 2    | test open encoders unchanged                                                                  |                                                                                                  5 | goal reached: end. Otherwise step 3      |
| 3    | continue the training of the best ones with 1,000 photographs, and fine-tune them with labels |                                                                                                  5 | goal reached: end. Otherwise step 4      |
| 4    | find the reason of the failure, and measure the speed of the planned run                      |                                                                                                 10 | the reason decides on the kind of step 5 |
| 5a   | distillation                                                                                  |                                                                                         324 to 667 | test as in step 2                        |
| 5b   | own pretraining                                                                               | 438 with MAE, about 850 with the DINO type and small images first, by the estimate of Lecture 3 §3 | test as in step 2                        |

The hours of steps 2 to 4 are our plan and contain a reserve.

> **Calculation.** Tests as a share of the week: 20 ÷ 1,344 = 1.5%

### Step 1: the goal and the photographs

“A good encoder” cannot be tested. A goal such as “90% of the ten most frequent species correct at cameras that the classifier has never seen, by day and by night” can be. The number has to come from the application.

We assume that the group has 4,000 labelled photographs, at most one from each series. It divides them by camera, so that no camera occurs in two parts:

| Part        |                        Photographs | Used for                                                                                                           |
|:------------|-----------------------------------:|:-------------------------------------------------------------------------------------------------------------------|
| training    |                              1,000 | the classifier, the fine-tuning in step 3, and the choice of settings, for which some of its cameras are set aside |
| first test  | 2,000, half of them from the night | every comparison in steps 2 to 5                                                                                   |
| second test | 1,000, half of them from the night | only for an encoder that has passed the first test                                                                 |

All photographs from the cameras of the two tests, also the unlabelled ones, stay out of every training. Otherwise, an own encoder would have seen the test cameras, and the open ones would not. The hours in this series still count all 10 million photographs. They are therefore a little too high for a training without these cameras.

The second test is necessary because the best of ten variants on the same photographs has also had luck. It loses this value if it is used often, so the number of its uses is noted.

The size of the test decides which differences can be seen. At an accuracy near 80%, chance alone allows about 1.8 points in each direction for 2,000 photographs. For the 1,000 photographs of the night alone, it is 2.5 points. The true uncertainty is larger, because photographs from one camera resemble each other. This gives a rule with three outcomes. A result clearly above the goal passes, and one clearly below fails. A result closer to the goal than this uncertainty is undecided, and it calls for more labelled photographs or for a cheap improvement (step 3), and not for a long run.

> **Calculation.** Interval of an accuracy of 80% on 2,000 photographs: 1.96 × √(0.8 × 0.2 ÷ 2,000) = 1.8 points in each direction

> **Calculation.** Interval of an accuracy of 80% on 1,000 photographs: 1.96 × √(0.8 × 0.2 ÷ 1,000) = 2.5 points in each direction

**To remember.** Write down the goal, the test photographs, and the rule for stopping before the first encoder is loaded. A rule that is chosen afterwards tends to fit the result that one already has.

Comparing two encoders, and dividing by series instead of cameras

**Two encoders on the same photographs.** To compare two encoders, one counts the photographs on which only one of them is right. If, for example, the first is right alone on 90 photographs and the second on 40, this says more than their two accuracies, because all photographs that both recognise or both miss are left out. Photographs of one series would count as many independent cases although they show the same animal, so each series contributes only one.

**If only the present collection has to be sorted.** The division by camera asks whether the encoder works at new cameras. If the group only wants to sort the photographs that it has, all cameras are known. Then whole series are divided, and cameras may occur in several parts. The stricter division could make a sufficient encoder look insufficient.

**To remember.** Divide the photographs in the way in which the encoder will meet new ones, by camera, by place, or by time.

### Step 2: open encoders without changes

The group tests three to five encoders: a DINOv3 of the size ViT-B/16, an encoder from another family, and a network trained with labels as a competitor (§6). One of them is larger than the application can run, because step 4 needs to know whether a larger encoder would reach the goal. Each gets a linear classifier, trained on the 1,000 training photographs, and a test with nearest neighbours (see Lecture 1 §2). Day and night are evaluated separately on the first test, because an average can hide a failure at night. Only a few thousand photographs are processed, which takes seconds of computing for each encoder. The five hours are a reserve for installing the models, for loading, and for trials with larger images.

If an encoder that the application can run passes, it is tested on the second test. If the result there is not clearly below the goal, the search is over, and the week is free for other work. The rule is milder than in the first test, because the second contains only 500 photographs from the night, for which chance alone allows about 3.5 points at an accuracy near 80%. If no such encoder passes, the best two of them go on to step 3.

**To remember.** A success in this step saves the whole week. Finish it before the first training, also if the training seems more interesting.

### Step 3: cheap improvements

The best two encoders are improved in two ways, each repeated three times with other seeds.

**Continued training without labels.** The method of §2 receives 1,000 unlabelled photographs from different series, by day and by night. It does not have to help, and for photographs of animals it may well harm. The changed encoder is therefore adopted only if it is better than the unchanged one in all three repetitions, and by more than the chance of the test.

**Fine-tuning with labels.** The encoder is trained further together with the classifier, on the 1,000 labelled training photographs. This step must not be left out, because a failure of the fixed encoder does not yet mean that the encoder is unsuitable. On the X-ray images in §6, fine-tuning raised the score of DINOv3 from 7.9 to 27.8. The makers of DINOv3 recommend it only as a last resort [DINOv3 model card, You need to agree to share your Hugging Face information to access this model]. In our order it comes after the test of the fixed encoder, and before any long run.

By our calculation, both together take about 3.5 of the five hours, if an A100 is three times slower than the H100 of the study. The number of epochs and of learning rates is our assumption. Even at 13% of the peak, less than half of the 33% measured in one run on A100 GPUs (see Lecture 1 §4), the fine-tuning would take 1.3 hours, and the step would still fit.

> **Calculation.** Hours of step 3, two encoders: Continued training: 2 encoders × 3 repetitions × 10 minutes on an H100 = 1 hour, at most 3 hours if an A100 is three times slower; One fine-tuning: 1,000 photographs × 100 epochs × 3 × 34.9 GFLOP = 1.05 × 10¹⁶ FLOP, 1.6 minutes at 35% of the peak; 2 encoders × 3 learning rates × 3 repetitions = 18 runs: 0.5 hours; Together: 3.5 GPU-hours

If one of the changed encoders passes both tests, the search is over.

**To remember.** Start no long run before the best open encoder has also been fine-tuned. A test with fixed weights alone can reject an encoder that would have been sufficient.

### Step 4: the reason of the failure

If the goal has still not been reached, the group looks at the photographs on which all encoders fail. The reason decides on the next step.

| Observation                                                                                                                    | What follows                                                     |
|:-------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------|
| People recognise the animals only in the full photograph, and not at the image size that the encoder receives                  | back to step 2, with larger images or sections of the photograph |
| People also fail on the full photographs                                                                                       | better photographs are needed, and an encoder can hardly help    |
| The failures concern rare species or the night, of which the training photographs contain few                                  | more labels of this kind, then step 3 again                      |
| A larger open encoder reaches the goal but is too slow for the device                                                          | 5a, distillation from it, with varied own photographs (§4)       |
| Several abilities are needed at once                                                                                           | a finished student of several teachers, before an own one (§5)   |
| None of these: enough labels exist, people recognise the animals at the image size of the encoder, and all encoders still fail | 5b, own pretraining, or continued training on a larger scale     |

Only the last row speaks for an own pretraining, and it does not promise success.

If the reason leads to a long run, its speed is measured first. A few hundred steps show how many images each GPU processes in a second, and thus the used share of the peak (see Lecture 1 §4). Ten GPU-hours are reserved for this and for one or two repairs.

**To remember.** An own pretraining needs a reason that was observed in a test, such as a failure of all open encoders on night photographs that people recognise. That the own images are special is a supposition until then.

### Step 5: the long run

**Distillation** is justified under three conditions. The teacher is good on the own test, its licence allows the use, and no finished encoder of the needed form reaches the goal.

**For an own pretraining,** the recipe has to suit the test. If the encoder will be used with fixed weights and few labels, the DINO type is the better candidate, because the outputs of MAE are at a disadvantage in a linear test (§1, and see Lecture 1 §2). If it will be fine-tuned, MAE is a cheaper choice, and it is then also judged after fine-tuning.

After the first four steps, 1,324 GPU-hours remain. At the assumed share of 35%, this is enough for two runs of MAE with 300 epochs and a reserve, for three without one, or for one run of the DINO type with small images first. At a lower measured share, less fits. The new encoder has to pass the same tests as the open ones. If it is worse than the best of them, a second run with the same recipe is hard to justify.

> **Calculation.** What remains after the tests: 1,344 − 20 = 1,324 GPU-hours; Two runs of MAE with 300 epochs: 2 × 438 = 876, so 448 remain; Three runs: 3 × 438 = 1,314, so 10 remain; One run of the DINO type with small images first: 850, so 474 remain

The remaining lectures of the series assume that this point has been reached: the open encoders have failed for a reason of the last row, and an own run is needed. They ask how such a run becomes cheaper. They are also useful for judging the models of others, because every open encoder was made with the methods discussed there.

**To remember.** Choose the recipe of a long run by the way in which the encoder will be used, and measure the result with the photographs on which the open encoders failed.

## 8. Summary

**In short.** Before a run, a group should test what already exists. An open encoder can be used as it is, trained further on a few images, or distilled into another network. All three use a training that others have paid for. Each has a typical risk: the encoder may not suit the images, the continued training may make it worse, and the student inherits the weaknesses of its teacher. Tests on own labelled images decide, in the order of their cost.

- **The test of an open encoder costs less than a hundredth of a run.** For the group, one pass over all 10 million photographs takes 0.9 GPU-hours, and a run of MAE with 300 epochs takes 438 (§1).
- **Continued training with 1,000 images can help or harm.** In the study of DIET-CP, DINOv3 gained 4.4 points on average on medical images and lost 8.6 and 12.4 points on two collections of ordinary photographs. The authors know no sign without labels that would show the difference (§2).
- **An own teacher pays after $K^* = C_T/(C_F - C_S)$ students.** In the TerraMind case, this is 1.7 with the hours of the main text, 0.84 with those of the appendix, and between 3.3 and 8.3 if all experiments are charged. The hours of teacher and student come from different types of GPU (§3).
- **For a public teacher, the break-even is zero,** because its cost has been paid, provided that a student costs less than an equally good network without a teacher. If no equally good network can be trained without a teacher, the formula does not apply. A test with a ViT-L and, for satellite images, one with a ViT-B point in this direction (§3, §6).
- **A collection of 1.2 million images can be sufficient for distillation.** On ImageNet-1K, Proteus equals the students of DINOv2’s makers. On average over twelve other collections, it is 1.8 points behind with ViT-S, 1.4 with ViT-B, and equal with ViT-L. In this recipe, the largest teacher made the small student five points worse (§4).
- **Several teachers can be joined in one student.** If they supervise the same kind of image, each should do so at every image size, because gaps changed the behaviour of the student in one case. The student does not reach each teacher in its own task, and a further teacher does not help automatically (§5).
- **A distance from ordinary photographs is a reason to test.** For satellite images, a general and a specialised encoder were each better in some tasks. For X-ray images of castings, DINOv3 was worse than an old network trained with labels, clearly so with a fixed encoder. For galaxies, three of four small networks trained from random weights were better than a small DINOv3 with fixed weights (§6).
- **The tests form a sequence of five steps.** Goal and photographs, open encoders unchanged, cheap improvements with and without labels, the reason of the failure, and only then a long run. In the plan of the group, the first four take 20 GPU-hours (§7).

**The group at the end of the lecture.** If an open ViT-B/16 names the species well enough, unchanged or after step 3, the group needs no run of its own. If all open encoders fail on photographs that people recognise at the same image size, and enough labels exist, it has a reason for a run, and a baseline that this run has to beat. Lecture 3 begins at that point, with the question of how many tokens the encoder has to process.

**To remember.** Order the routes by cost, fix the goal beforehand, and stop at the first route that reaches it.

## 9. Open questions

- **How does one continue the training of an open encoder on millions of own photographs without losing what it knew?** We found no comparison with the unchanged encoder for ordinary photographs on this scale.
- **Can one see without labels whether continued training helps?** The authors of DIET-CP name this as open. Until it is solved, a small labelled set is needed.
- **How far may teacher and student differ in size?** One comparison with one small student shows a loss with larger teachers. Whether it depends on the width, the losses, or the number of images has not been separated.
- **Would an equally good small network be possible without a teacher?** For photographs, the only direct comparison that we found concerns a ViT-L.
- **How well do open encoders work on photographs from wildlife cameras,** by day and by night and at unknown cameras? None of the sources of this lecture measured this.

**To remember.** Once its photographs are labelled, a group can answer the last question for its own case within a day, and no paper can do it for this case.

## 10. Check yourself

**Explain**

1.  Why can a company state truthfully that its small encoder was trained in 50 GPU-hours, and why is this number of no use for judging how much computation the encoder contains?
2.  In DIET-CP, each image is a class of its own. Why does the network not simply learn the images by heart, and why are nearly identical photographs a problem?
3.  A student with three teachers has a loss that falls evenly for all of them. Why can it still behave badly at some image sizes?

**Estimate**

4.  A team needs encoders for four devices. Its own teacher would cost 6,000 GPU-hours, a distilled student 300, and an equally good student without a teacher 1,500. Does the teacher pay? What changes if the passes of the teacher add 200 hours for each student? What if a suitable public teacher exists?
5.  The group tests two encoders on 500 photographs and finds 80% and 77%. Calculate the interval for 80%, which is 1.96 × √(p(1 − p) ÷ n) in each direction for an accuracy p on n photographs. What do you conclude?
6.  The group wants a ViT-S/16 with the ViT-B/16 as its teacher, 100 million images, and two passes of the student for each image. How many GPU-hours does it need at 35% of the peak? Use 9.1 GFLOP and 34.9 GFLOP for one forward pass. A backward pass costs twice as much as a forward pass, the teacher needs only one forward pass, and at 35% an A100 calculates 109 × 10¹² FLOP per second.

**Diagnose**

7.  After continued training, the loss has fallen steadily, and the linear test has dropped from 81% to 74%. The images are photographs of birds. What do you suspect, and what do you do?
8.  A paper reports that its distilled student equals the teacher’s own small model, with the test on ImageNet-1K. The student was distilled with ImageNet-1K. Which test is missing?
9.  A study states: “Distillation needs 0.5% of the cost of pretraining.” Which three questions do you ask?

**Decide**

10. All open encoders reach 90% by day and 55% at night. The goal is 85% in both cases. People recognise the animals in the night photographs without difficulty. What does the group do with its week?
11. A clinic has 800 labelled X-ray images and no GPU cluster. Which steps of §7 are open to it, and which encoders does it test first?

Answers

1.  The 50 hours are the cost of the student alone. They are right for the decision of someone who has the teacher. The training of the teacher contains most of the computation and is not included (§3).
2.  In each pass, the network sees another section with changed colours, so it has to recognise the image by what remains the same. Nearly identical photographs are nevertheless different classes, and the network has to separate them by details that are irrelevant (§2).
3.  If a teacher supervises only certain sizes, the loss is never computed for the others. The student can then behave differently for each size without any increase in the loss (§5).
4.  $K^* = 6{,}000/(1{,}500 - 300) = 5$. With four devices, the teacher does not pay. With 200 additional hours, the saving falls to 1,000 for each student, and the break-even rises to 6. With a public teacher, the break-even is zero, and four students cost 1,200 or 2,000 instead of 6,000 hours (§3).
5.  1.96 × √(0.8 × 0.2 ÷ 500) = 3.5 points. The difference of 3 points lies within the chance of each single accuracy. Whether one encoder is better can be decided more precisely by the photographs on which only one of them is right. Otherwise, more test photographs are needed (§7 and its box).
6.  Student: 2 × 3 × 9.1 = 54.6 GFLOP. With the teacher, 89.5 GFLOP. For 100 million images at 109 × 10¹² FLOP per second, this takes about 23 GPU-hours. At the share of the Proteus run, 17%, it would be about 47 (§4).
7.  With several hundred test photographs, a fall of seven points is hardly chance. Photographs of birds are ordinary photographs, on which a strong encoder already distinguishes well. The continued training has probably overwritten this ability. The falling loss is no sign to the contrary. Keep the unchanged encoder (§2).
8.  A test on collections that were used neither for the student nor for the teacher. On twelve other collections, the small student of Proteus was 1.8 points behind although it was equal on ImageNet-1K. Even these twelve are not ideal, because the images of DINOv2 had been searched by their similarity to some of them (§4).
9.  Whether the cost of the teacher is included, whether the hours come from the same type of GPU, and whether the student is as good as the network to which it is compared, with the distillation repeated and not only the test (§3, §6).
10. The information is in the photographs, so an own training is a possible answer, but not yet the first one. The group checks whether the encoders fail on the same photographs, whether the classifier had enough labels from the night, and whether people recognise the animals also at the image size that the encoder receives. Then it tries the cheap steps again for the night photographs: continued training with 1,000 of them, or fine-tuning with labels. If this is not sufficient, it measures the speed and starts a run with the recipe that suits the later use. The new encoder has to be compared with the best open one, by day and by night (§7).
11. Steps 1 to 3 need a single GPU. It tests a general open encoder, a network trained with labels, and, if one exists with a suitable licence, an encoder trained on medical images. After that, continued training and fine-tuning are worth an attempt. Most of the medical collections in the study of continued training gained, but one of nine lost (§2, §6). It should divide the images by patient. With 200 images for the test, chance allows 5.5 points in each direction at an accuracy of 80%, so a gain of a few points cannot be recognised in one division (§7).

**To remember.** If you want to do only one exercise, take number 4 with the numbers of your own project. If one of the three hours is missing, you know what to measure.

## 11. Limits of the evidence

**In short.** Most results come from the makers of the models or methods and from single training runs. The case with reported hours for a teacher and a student concerns satellite images, contains a contradiction, and mixes two types of GPU. No source tested photographs from wildlife cameras. The order of tests in §7, with its hours and numbers of photographs, is our recommendation and was not itself examined in a study.

- **The group is made up,** and its hours are calculated with an assumed share of 35% of the peak. For distillation, the only measured run that we could check used about 17%.
- **DIET-CP was tested by its authors** with 1,000 images at most, on twelve collections, two of which contain ordinary photographs. That it harms ordinary photographs in general is therefore an assumption. In the linear test, it was seen with two encoders, and with nearest neighbours only with DINOv3.
- **The mean of Proteus over twelve collections favours DINOv2,** because its images had been selected by similarity to some of them. The comparison of three teachers was carried out with one student size and one recipe.
- **The TerraMind hours contradict each other** within one paper. The hours of all experiments are rounded by the authors.
- **The geospatial study is a preprint.** The spread belongs to the training with labels and not to the distillation. For TerraMind, the construction of the student also differs from that of the published models.
- **The comparison of web and satellite images** has one run for each side. The lengths of the two trainings differ, and the makers are also the authors.
- **The X-ray study has one seed** and one X-ray collection. For its collections of steel and rubber parts, the gains named in its text do not fit its table. We use the table only.
- **Licences are reported here as the sources describe them,** and one of these sources is a company blog. We did not read the licences.

**To remember.** Transfer the order of the tests and the questions to your own case. The size of the gains depends on images, networks, and recipes, and has to be measured again.

Table of evidence

| Result                                                                           | Source                                      | Kind of evidence                                       | Cases                                          |
|:---------------------------------------------------------------------------------|:--------------------------------------------|:-------------------------------------------------------|:-----------------------------------------------|
| One pass over all photographs takes 0.9 GPU-hours                                | ours                                        | calculation by formula                                 | ViT-B/16, share of 35% assumed                 |
| Fixed encoders on species                                                        | Oquab et al. 2023                           | own tests of the makers                                | one collection, linear test                    |
| Gains and losses after continued training                                        | Rodas et al. 2025                           | own tests of the authors                               | three encoders, twelve collections, three runs |
| Hours of TerraMind                                                               | Jakubik et al. 2025                         | report of the makers                                   | two sizes, two contradictory values for one    |
| 43 GPU-hours for a student                                                       | Hamon et al. 2026                           | measured run                                           | ViT-B, one GPU, preprint                       |
| Distilled is better than trained from the beginning                              | Oquab et al. 2023                           | own comparison of the makers                           | ViT-L, 12 tests, shown in a figure             |
| Students of Proteus against those of DINOv2                                      | Zhang et al. 2024                           | own tests of the authors                               | three sizes, 13 collections                    |
| A larger teacher makes the student worse                                         | Zhang et al. 2024                           | ablation                                               | one student size, three teachers               |
| Change of behaviour with the image size                                          | Ranzinger et al. 2023, Heinrich et al. 2025 | observation and remedy by the same group               | two versions                                   |
| C-RADIOv4 close to its teacher                                                   | Ranzinger et al. 2026                       | report of the makers                                   | two sizes, no spread                           |
| Distilled satellite encoders are better                                          | Hamon et al. 2026                           | comparison with own repetition of the tests            | two families, nine collections, preprint       |
| Web against satellite images                                                     | Siméoni et al. 2025                         | nearly controlled comparison by the makers             | one network size, one run each                 |
| Three of four own networks better than a small DINOv3 on galaxies, fixed weights | Balestriero et al. 2025                     | own test of the authors                                | four own networks, one collection              |
| DINOv3 worse on X-ray images                                                     | Gharbage et al. 2026                        | controlled comparison without the makers of the models | one network, one seed, preprint                |

## Further reading

- Rodas et al. (2025), a short paper: Section 2 for the method, and both tables for gains and losses (Rodas et al. 2025).
- Zhang et al. (2024), Section 2 for distillation without labels, and the appendix for the comparison of teachers and the hours (Zhang et al. 2024).
- Hamon et al. (2026), Sections 4 and 6, as an example of authors who name the limits of their comparison (Hamon et al. 2026).
- Heinrich et al. (2025), Section 4, for several teachers and image sizes (Heinrich et al. 2025 (RADIOv2.5)).
- Siméoni et al. (2025), Section 8, for the same recipe on web and satellite images (Siméoni et al. 2025).

Papers read and notes

**Sources.** The papers on DIET-CP, Proteus, the geospatial distillation, the industrial inspection, and C-RADIOv4 were read completely. Of the papers on DINOv2, DINOv3, TerraMind, AM-RADIO, RADIOv2.5, PHI-S, Theia, and LeJEPA, the passages on method, cost, and evaluation were read.

**Where sources disagree with themselves.** TerraMind gives 6 days in the main text and 12 days in the appendix for the same network. The geospatial study uses the value of the appendix, from which its statement of about 0.5% follows. With the main text, it would be 0.9%. In the industrial study, the text names gains of more than ten points for DINOv3 after fine-tuning on steel and rubber parts, and its table shows 1.0 and 2.3 against the same network trained with labels, and 0.7 and 1.7 against an older one, a ResNet-50.

**Comparison with a different type of GPU.** The hours on an RTX A6000 were not converted into hours on an A100, because the paper gives no measurement of the speed on both. This matters little here, because the hours of the student are so few. If it needed ten times as many, the break-even of §3 would rise only from 1.7 to 1.8. The authors call their comparison one of marginal cost [Hamon et al. 2026, Section 4.5 System cost], in which the teacher is assumed to exist.

> **Calculation.** Break-even if a student needed ten times as many hours: 7,680 ÷ (4,608 − 430) = 1.84

**DINOv3 without gain.** In the geospatial study, students of DINOv3 only equalled the published models of the same size [Hamon et al. 2026, Section 4.3 Efficient model-family derivation]. These had already been distilled from the largest network. A gain by distillation can therefore be expected mainly where the published models were trained separately.

**Not used.** Blog posts, except for one statement on licences.

## References

- Balestriero and LeCun 2025. LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. https://arxiv.org/abs/2511.08544
- DINOv3 model card. facebook/dinov3-vitb16-pretrain-lvd1689m. https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/raw/main/README.md
- Gharbage et al. 2026. Rethinking Transfer Learning for Industrial Inspection: DINOv3 vs. ImageNet Pretraining Across RGB and X-ray Tasks. https://arxiv.org/abs/2605.23472
- Hamon et al. 2026. Reuse, Don't Retrain: Efficient, Modality-Versatile Geospatial Foundation Models through Feature Distillation. https://arxiv.org/abs/2610.32566
- Heinrich et al. 2025 (RADIOv2.5). RADIOv2.5: Improved Baselines for Agglomerative Vision Foundation Models. https://openaccess.thecvf.com/content/CVPR2025/papers/Heinrich_RADIOv2.5_Improved_Baselines_for_Agglomerative_Vision_Foundation_Models_CVPR_2025_paper.pdf
- Jakubik et al. 2025. TerraMind: Large-Scale Generative Multimodality for Earth Observation. https://arxiv.org/abs/2504.11171
- NVIDIA A100 TENSOR CORE GPU. NVIDIA A100 TENSOR CORE GPU. https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
- Oquab et al. 2023. DINOv2: Learning Robust Visual Features without Supervision. https://arxiv.org/abs/2304.07193
- Ranzinger et al. 2023. AM-RADIO: Agglomerative Vision Foundation Model -- Reduce All Domains Into One. https://arxiv.org/abs/2312.06709
- Ranzinger et al. 2024. PHI-S: Distribution Balancing for Label-Free Multi-Teacher Distillation. https://arxiv.org/abs/2410.01680
- Ranzinger et al. 2026. C-RADIOv4 (Tech Report). https://arxiv.org/abs/2601.17237
- Rodas et al. 2025. DIET-CP: Lightweight and Data Efficient Self Supervised Continued Pretraining. https://arxiv.org/abs/2509.06990
- Shang et al. 2024. Theia: Distilling Diverse Vision Foundation Models for Robot Learning. https://arxiv.org/abs/2407.20179
- Siméoni et al. 2025. DINOv3. https://arxiv.org/abs/2508.10104
- Voxel51 blog on C-RADIOv3. NVIDIA’s C-RADIOv3 is the Vision Encoder You Should Be Using. https://voxel51.com/blog/nvidia-c-radiov3-is-the-vision-encoder-you-should-be-using
- Zhang et al. 2024. Accessing Vision Foundation Models via ImageNet-1K. https://arxiv.org/abs/2407.10366
