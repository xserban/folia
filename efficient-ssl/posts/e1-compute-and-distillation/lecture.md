# The cost of a pretraining run

Source: https://xserban.github.io/folia/efficient-ssl/posts/e1-compute-and-distillation/ · Version 0.23 (2026-12-31) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [He et al. 2021, Section 3 Approach, ‘MAE encoder’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how an image encoder learns without labels, how its quality is tested, and how the cost of its training can be calculated before the training starts. The lecture opens the series. It assumes that you know deep learning and the Vision Transformer, and it introduces self-supervised learning and the hardware where they are needed.*

## Introduction

An image encoder is a network that turns an image into a list of numbers, from which other programs can then recognise objects, find similar images, or mark regions. Training such an encoder usually requires many images whose content has been labelled by people. *Self-supervised learning* avoids the labels: the training task is constructed from the images themselves. The images are then almost free, but the computation is not. The largest encoders of this kind occupied hundreds of graphics processors for more than a week.

This series asks how a useful encoder can be obtained with less computation, and what is lost on the way. The first lecture prepares the question. It explains how an encoder learns without labels, how its quality is judged, and how the cost of a training run can be calculated before the run is started.

The cost follows from three factors:

$$
\text{cost of a run} \;=\; \text{images processed} \;\times\; \text{work for each image} \;\times\; \text{time for each unit of work} .
$$

An image that is used in ten passes over the data counts ten times. The work is the number of arithmetic operations, and the time for each operation depends on the graphics processor (GPU) and on how well the program uses it. Every method of the series lowers one of these factors, and many of them raise another. A method that halves the work for each image but needs twice as many passes has saved nothing.

**Running example.** A made-up group accompanies the series. It owns 10 million unlabelled photographs from wildlife cameras, which stand in the forest and take a picture when something moves. Most photographs belong to long series that are nearly identical. The group would like to have an encoder for them, in order to recognise species and count animals later with few labels. It has eight GPUs of the type A100 for seven days, which are 1,344 GPU-hours. A GPU-hour is one GPU in use for one hour. All numbers about this group are invented or calculated by us. The question of this lecture is which training runs fit into its week.

> **Calculation.** Budget of the group: 8 GPUs × 7 days × 24 hours = 1,344 GPU-hours

The later lectures take up the factors one by one:

| Lecture | Subject                                           | What it changes                            |
|:--------|:--------------------------------------------------|:-------------------------------------------|
| 1       | The cost of a pretraining run                     | nothing yet: the formula and its terms     |
| 2       | Starting from a pretrained model                  | avoids most of the run                     |
| 3       | Less work for each image                          | work for each image                        |
| 4       | Objectives and collapse                           | work for each image, and number of passes  |
| 5       | Fewer and better images                           | images processed                           |
| 6       | A faster training step, and combining the savings | time for each unit of work, then all three |

**Outline.** §1 introduces self-supervised learning with three recipes. §2 describes the tests by which an encoder is judged. §3 counts the work for one image, §4 converts work into hours, and §5 adds the number of passes over the data. §6 examines published costs and ends with three questions that can be asked of every claim of a cheaper method.

**To remember.** The cost of a run is a product of three factors. When a method promises a saving, find out which factor becomes smaller, and what happens to the other two. Only the product shows whether anything was saved.

## 1. Learning without labels

**In short.** In self-supervised learning, a part of the information in an image is withheld, and the network is trained to predict it from the rest. After training, only the encoder is kept. Three recipes appear throughout the series. MAE predicts the pixels of hidden patches. I-JEPA predicts how another network describes the hidden patches. The DINO type trains a network to describe a small and a large section of the same image alike. The last two need a second network, called the teacher, which is a slow copy of the network in training.

### A task made from the images

In supervised training, the network receives an image, and its output is compared with a label such as “red deer”. In self-supervised learning, the network receives an incomplete or altered version of the image, and its output is compared with something that can be computed from the image itself. No person is needed, because the image contains the answer.

The answer itself is of no interest. Nobody needs a program that guesses hidden parts of photographs of which the whole is available. The hope is that a network can only guess well if it has learned what animals, trees, and shadows look like, and that this knowledge is useful elsewhere. The part of the network that is kept is the encoder. Here it is a Vision Transformer. It cuts the image into square patches, turns each patch into a vector called a token, and processes all tokens together. Its output is one vector for each patch, the patch’s embedding. An additional token, the class token, belongs to no patch and usually serves as a summary of the image. All other parts of the training set-up, whatever they cost, are discarded at the end.

The group chooses the common network ViT-B/16, with patches of 16 by 16 pixels, and reduces its photographs to 224 by 224 pixels. Each photograph then has 196 patches.

> **Calculation.** Patches of one photograph: 224 ÷ 16 = 14 patches along each side; 14 × 14 = 196

**To remember.** Two costs have to be kept apart from the beginning: what the training computes, and what the finished encoder computes. The parts that are discarded after training belong only to the first.

### Hidden patches: MAE

The simplest recipe hides patches and asks for their pixels. It is called MAE, for masked autoencoder (He et al. 2021). Usually 75% of the patches, chosen at random, are removed. What makes the recipe cheap is that the encoder receives only the visible patches [He et al. 2021, Section 3 Approach, ‘MAE encoder’]. Of the 196 patches it processes 49.

> **Calculation.** Patches that the encoder of MAE sees: 25% of 196 = 49; Hidden: 196 − 49 = 147

A second, smaller Transformer, the *decoder*, then fills the gaps. It receives the encoder’s output for the 49 visible patches, and at each of the 147 hidden places a mask token, a learned vector that only says that something is missing here. From these it predicts the pixels. The loss is the mean squared difference from the true pixels, computed on the hidden patches only [He et al. 2021, Section 3 Approach, ‘Reconstruction target’]. The decoder is needed only during pretraining [He et al. 2021, Section 3 Approach, ‘MAE decoder’], and is discarded afterwards.

**To remember.** MAE is a useful reference for costs because it has a single encoder, one view of each image, and no teacher. Its decoder must still be included, because it processes all 196 places.

### Hidden descriptions: I-JEPA

Many details of a hidden patch cannot be predicted and do not matter, for example the exact position of each blade of grass. I-JEPA therefore asks for a description of the hidden patches instead of their pixels (Assran et al. 2023). The description comes from a second encoder, which sees the whole image. The first encoder sees only a part of it, called the context. A small network, the predictor, then estimates from the output of the first encoder what the second one has computed at the hidden places. It does this once for each of several hidden blocks [Assran et al. 2023, Section 3 Method, ‘Prediction’], usually four.

The second encoder is not trained by the loss. Its weights are a moving average of the weights of the first [Assran et al. 2023, Section 3 Method, ‘Loss’]. After every update, they move a small distance towards those of the first encoder, so the second is a slower, smoother copy of it.

**To remember.** A target that a network computes costs an additional pass through that network for every image. A target made of pixels costs nothing.

### Several views: the DINO type

The third recipe hides nothing inside an image. It cuts several sections out of it, changes their colours at random, and calls each result a *view*. The network should describe all views of one photograph in the same way, because they show the same scene. DINO is the best-known method of this kind (Caron et al. 2021), and the lecture calls its relatives the *DINO type*.

One network, the *student*, is trained. The other, the *teacher*, is a slow copy of the student, as in I-JEPA. Both turn the class token into scores for a large number of categories. Nobody has named these categories, and they form during training. The student’s scores for one view are compared with the teacher’s scores for another. The views have two sizes: two large ones of 224 pixels that show most of the scene, and several small ones of 96 pixels that show a detail. All views pass through the student, but only the large ones through the teacher [Caron et al. 2021, Section 3.1 SSL with Knowledge Distillation]. The student thus learns to conclude from a detail, such as an antler, what the whole scene contains. The use of small views is known as multi-crop.

Figure 1 places the three recipes side by side.

**Figure 1.** The recipes differ in what the trained encoder receives and in what it must predict. Each square of the grid is one of the 196 patches of a photograph, and the coloured squares are those that the trained encoder receives. MAE gives it 49 patches. I-JEPA gives it one large block without the hidden parts. The DINO type gives it several complete views. *Try:* switch to what is predicted. Only MAE predicts pixels, and the other two need a teacher for the target. *Simplified:* the blocks and views are placed by hand, and four of the eight small views are drawn.

**To remember.** More views give the network more to compare, and each of them has to be computed. Count the views before comparing two recipes by their epochs.

### Three kinds of teacher, and collapse

The word “teacher” is used for three different things in this literature. The series gives each a name of its own:

| Name in this series  | What it is                                            | Changes during training | Who paid for it                              | Example      |
|:---------------------|:------------------------------------------------------|:------------------------|:---------------------------------------------|:-------------|
| *moving teacher*     | a slow copy of the student                            | yes, after every step   | nobody separately, only its passes cost work | I-JEPA, DINO |
| *frozen teacher*     | an own model that was trained first and is then fixed | no                      | the group itself, in an earlier run          | Lecture 4    |
| *pretrained teacher* | a finished model of others                            | no                      | others                                       | Lecture 2    |

A target that comes from a network creates a danger that pixels do not have. If student and teacher both return the same vector for every image, they agree perfectly, the loss is small, and nothing has been learned. This is called collapse. In one test with a ViT-S/16, trained for 300 epochs on ImageNet, DINO without its moving teacher reached an accuracy of 0.1% [Caron et al. 2021, Table 7], which is chance for 1,000 classes. Why the known recipes avoid collapse, and which of their parts are necessary, is the subject of Lecture 4. MAE cannot collapse in this way, because its target is given by the image.

**To remember.** When a paper mentions a teacher, ask who trained it and whether it changes. With a frozen or pretrained teacher, the hours of the student alone are not the whole cost.

What DINOv2 and DINOv3 add to the DINO type

The two large open models of this family, DINOv2 and DINOv3, combine the comparison of views with a second task and several safeguards. This box names them, because they return in later lectures.

- **Hidden patches as a second task.** Some patches of the large views are hidden from the student, which must predict the teacher’s scores for them. The task comes from iBOT, and DINOv2 describes its training as a combination of the DINO and iBOT losses [Oquab et al. 2023, Section 4 Discriminative Self-supervised Pre-training].
- **More categories.** The vectors that define the categories are called prototypes. DINO uses 65,536 of them [Caron et al. 2021, C Projection Head, ‘Output dimension’]. In the comparison of views, DINOv2 uses 128,000 and DINOv3 twice as many [Siméoni et al. 2025, Table 2].
- **Balanced categories.** The teacher’s scores are adjusted so that all categories are used about equally often in a batch, with a method called Sinkhorn–Knopp.
- **Spread embeddings.** An additional loss, KoLeo, pushes the embeddings of different images apart.
- **A late correction in DINOv3.** A long training improves the summary of the image and damages the embeddings of single patches. A further loss keeps the similarities between patches close to those of an earlier state of the model. Its cost is not reported separately.

These additions act on the outputs of the networks. The passes through student and teacher remain the largest part of the work, so the count of §3 also describes them approximately.

**To remember.** Parts that act on the outputs are usually cheap in computation and can still decide whether the training succeeds. Count them as risks, and count the passes through the networks as costs.

## 2. Judging an encoder

**In short.** The loss of a self-supervised training does not show how useful the encoder is. This is measured in tests with labelled images. Either the encoder stays fixed and a small classifier is trained on its output, or the whole encoder is trained further. A lead of ten points in one kind of test can disappear in the other. Most comparisons in this lecture rest on a single training run for each method, so small differences are not evidence.

A lower cost is of value only if the encoder remains as good. “As good” needs a test, and in this field several are in use. The final loss is not one of them. MAE’s loss is an error of pixels, the loss of the DINO type compares scores that nobody has named, and neither says whether a fox can be told from a dog.

### Tests with a fixed encoder

The encoder is fixed, or *frozen*, and processes a set of labelled images. A small classifier is then trained on its output.

- **Linear test.** The classifier is one linear layer on one vector for each image, usually the class token or the mean of the patch embeddings. The score is high if the classes can already be separated by planes.
- **Attentive test.** The classifier first learns which patches to look at, and then classifies. It can use information that is present in single patches but missing in the summary.
- **Nearest neighbours.** Nothing is trained. An image receives the label that is most frequent among the labelled images with the most similar embeddings.

These tests are cheap, because the encoder processes each image only once or a few times. They are also close to a common use, in which one encoder serves many tasks.

### Fine-tuning

In fine-tuning, the pretrained weights are only the starting point, and the entire encoder is trained further on the labelled images. The score shows how good this starting point is. It hides weaknesses, because the training can repair them. With enough labels, even random initial weights do well: a ViT-B trained on ImageNet from the beginning with labels reaches 82.3%, against 83.6% after MAE.

### Segmentation

In segmentation, every pixel receives a class. The common score is the mean intersection over union, or mIoU: for each class, the number of pixels that are correctly assigned to it, divided by the number that belong to it in the prediction or in the truth, then averaged over the classes. It shows whether the embeddings of single patches are useful, which a summary of the image does not show. It exists for frozen and for fine-tuned encoders, and the two values cannot be compared. Two collections of photographs with a label for every pixel appear in this lecture, Pascal VOC and the more difficult ADE20K.

**To remember.** A score without the name of its test says little. Note for every score whether the encoder was fixed, what was trained on top, and how many labels were used.

### The order depends on the test

The table shows two encoders of the same size, trained on the same images without labels, and an encoder trained only with labels. All values are accuracies on ImageNet-1K, a set of 1.28 million photographs in 1,000 classes.

| ViT-B/16                         |                        Linear test |                     Fine-tuning |
|:---------------------------------|-----------------------------------:|--------------------------------:|
| DINO                             | 78.2% [Caron et al. 2021, Table 2] | 82.8% [He et al. 2021, Table 3] |
| MAE                              |   68.0% [He et al. 2021, Table 12] | 83.6% [He et al. 2021, Table 3] |
| labels only, from random weights |                                    | 82.3% [He et al. 2021, Table 3] |

The linear test puts DINO ahead by ten points, and fine-tuning puts MAE ahead by less than one (Caron et al. 2021) (He et al. 2021). The second difference is too small to establish an order (see the end of this section), but the large lead has disappeared. §5 shows a clear reversal between two other tests. The authors of MAE call the two results largely uncorrelated [He et al. 2021, Section 4.3 Partial Fine-tuning]. Their explanation is that MAE’s embeddings contain the information in a form that a plane cannot separate. The values have limits: each method was measured by its own authors in the linear test, both values of fine-tuning come from the paper on MAE, and the length of the training differs.

The group will have a few thousand labelled photographs at most, and wants to use one encoder for several tasks. A test with a fixed encoder therefore resembles its use more closely than fine-tuning with a million labels. The labelled photographs have to be divided by camera. If they were divided at random, nearly identical photographs of one series would be in both parts, and the test would mainly measure memory.

**To remember.** Choose the test before the runs, and choose the one that resembles the later use. Whoever chooses it afterwards can find a favourable one for almost every method.

Two larger comparisons that rank the methods differently

Two studies trained several methods under controlled conditions, and their orders contradict each other. This box shows what was equal in each.

|                       | Koppula et al. 2022                                                                                                                                                                                                                                                                                 | Englert and Dubbelman 2026                                                                                                                     |
|:----------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|
| Equal for all methods | network and data set. The values below belong to a ViT-B/16 [Koppula et al. 2022, Section 3.3 Dataset Choice and Curation], and for them the number of images processed was also equal, namely that of 800 epochs of ImageNet-1K [Koppula et al. 2022, Section 2.1 Pre-training Methods and Models] | image encoder, source of the images (one collection of videos), image size, and 80,000 updates [Englert and Dubbelman 2026, Section 4.1 Setup] |
| Not equal             | operations. The study shows them separately, on the axis of its main figure                                                                                                                                                                                                                         | operations and hours [Englert and Dubbelman 2026, Section 4.1 Setup]                                                                           |
| Test                  | segmentation after fine-tuning (ADE20K)                                                                                                                                                                                                                                                             | six tests on images with a fixed encoder                                                                                                       |
| DINO type             | behind MAE: 36.7 [Koppula et al. 2022, Table 1] against 42.3 mIoU [Koppula et al. 2022, Table 1], after pretraining on ImageNet-1K                                                                                                                                                                  | DINOv2’s objective first in all six [Englert and Dubbelman 2026, Section 4.2 Shared Data, Encoder, and Update Budget], I-JEPA second           |

The test differs, and so do the version of the DINO type and the length of the training. Neither study shows that one family is better in general. In the first, SimCLR, which also compares views, is ahead of MAE with 44.0 mIoU [Koppula et al. 2022, Table 1], also after pretraining on ImageNet-1K. In the second, the order changes in tests on videos, where a variant of MAE that was pretrained on short clips and not on single frames wins four of five [Englert and Dubbelman 2026, Section 4.2 Shared Data, Encoder, and Update Budget]. The second one speaks of equal budgets, but means equal numbers of updates. With several views, each update of the DINO type costs more, so its lead was not obtained at equal cost (Koppula et al. 2022) (Englert and Dubbelman 2026).

The first study also contains a result that is easily forgotten. After pretraining a ViT-B on two very large collections, and tested in segmentation, training with labels or with captions gave more accuracy for the same number of operations than most methods without labels [Koppula et al. 2022, Section 3.1 Compute Efficiency of Supervised and Self-supervised Learning], with MAE close behind. The effort of obtaining the labels is not part of this count. Where labels exist, they are the first competitor.

**To remember.** “At equal budget” can mean equal updates, equal epochs, equal operations, or equal hours. Look for the sentence that says which, because the order of the methods can depend on it.

### Chance between runs

Two runs with the same recipe do not give the same score. The initial weights, the order of the images, and the hidden patches are drawn at random, and the result varies with them. The number that starts these random choices is called the *seed*. The size of the variation is rarely reported, because a second pretraining run doubles the bill.

One careful exception is the study of BYOL, a relative of DINO without categories. In its comparison of settings on ImageNet, it trained every setting three times [Grill et al. 2020, Section 5 Building intuitions with ablations] for 300 epochs and printed the spread only where half the difference between the best and the worst run exceeded 0.25 points [Grill et al. 2020, Section 5 Building intuitions with ablations]. For most settings, nothing is printed. Three runs of the same recipe thus usually lay within half a point in the linear test. In settings close to failure, the printed spread reached 13 points in either direction. From this study we derive a cautious limit of one point, twice the half point within which most settings stayed. The limit rests on one method, one network (a ResNet-50), and the linear test. With few labels, with few test images, or in segmentation, chance can be larger.

Many papers give a much smaller number, for example ±0.2. It often belongs to something else: the encoder was trained once, and only the small classifier on top was trained several times. One recent study says this openly about its own value: it measures the variation of the test, and not that of the pretraining [Yamada and Tsai 2026, Section 4.2 Frozen-feature quality and robustness, ‘Dense semantics and image-level discr…].

**To remember.** Between two methods that were each trained once, treat a difference of less than about one point as undecided, unless the paper shows the spread between complete runs. The limit is our own choice, and a larger difference is not yet a proof. For own decisions, repeat a short run of both methods with three random seeds before trusting a small gain.

## 3. The work for one image

**In short.** The work of a network is counted in floating-point operations. For an ordinary image, it is nearly proportional to the number of tokens. A training step costs about three times as much as a mere forward pass, and a teacher adds its forward pass only. With the network ViT-B/16, one image costs 57 billion operations with MAE and 431 billion with a recipe of the DINO type with ten views. With this network, more than half of MAE’s work lies in the small decoder and not in the encoder.

### Operations, forward pass, and backward pass

A FLOP is one floating-point operation, for example a multiplication or an addition. One billion of them is a GFLOP. The word is also used for a speed, FLOP per second, and the two should not be confused: the first is an amount of work, the second a speed. Some papers count one multiplication and the addition that follows as a single operation, and their values are then half as large as ours.

In a training step, an image first passes through the network from the input to the output. This is the *forward pass*. The *backward pass* then calculates how each weight has to change. It costs about twice as much, because each matrix product of the forward pass leads to two in the backward pass, one for the weights and one for the signal that is passed on to the layer below. A trained network thus costs about three forward passes [Kaplan et al. 2020, Section 2.1 Parameter and Compute Scaling of Transformers] for each image, whereas a teacher, which receives no gradient, costs one.

The size of one forward pass depends on the network and on the number of tokens, $N$. For ViT-B/16 with the 196 patches of a photograph and the class token, it is 35 GFLOP. At this size, the attention between the tokens, whose cost grows with $N^2$, contributes only 4%. The rest grows in proportion to $N$. Half as many tokens therefore cost about half as much. This changes for videos and very large images (see Lecture 3 §1).

> **Calculation.** One forward pass of ViT-B/16 with 197 tokens: One layer: 24 × 197 × 768² + 4 × 197² × 768 = 2.91 GFLOP; 12 layers: 34.9 GFLOP

**To remember.** For an ordinary image, count the tokens that pass through each network, multiply by the size of the network (layers × width²), and by three where it is trained. The estimate is sufficient to compare the work of two recipes. Tokens alone are sufficient only if all networks have the same size.

### MAE and its decoder

In MAE, the encoder processes 49 visible patches and the class token, which takes 8.6 GFLOP. The decoder processes all 197 tokens. It is much smaller for each token, with 8 layers of width 512 [He et al. 2021, Section 4.1 Main Properties, ‘Decoder design’] instead of 12 layers of width 768. It nevertheless needs 10.6 GFLOP, more than the encoder. Forward and backward together make 57 GFLOP for each image.

> **Calculation.** Work of MAE for one image: Encoder, 50 tokens: 8.59 GFLOP; Decoder, 197 tokens: 10.55 GFLOP; Forward: 19.14, and × 3 with the backward pass: 57 GFLOP

The decoder thus takes 55% of the work. A measurement by a group that was not involved in MAE points in the same direction. It attributes roughly 65% of the time [Koppula et al. 2022, A.5 Profiling of MAE] of the forward and backward pass to the decoder, also with 75% of the patches hidden. The passage does not state the size of the network. If more patches are hidden, only the encoder becomes cheaper, so the saving soon comes to an end. With larger encoders, the share of the same decoder is smaller.

> **Calculation.** Share of the decoder in the work of MAE: 10.55 ÷ 19.14 = 55%

What does the removal of the hidden patches save? If all 197 tokens passed through the encoder, one image would cost 136 GFLOP instead of 57, or 2.4 times as much. This is less than the factor of four that the 75% suggest, again because of the decoder.

> **Calculation.** Work with all tokens in the encoder: Forward: 34.89 + 10.55 = 45.45 GFLOP; × 3 = 136 GFLOP; 136 ÷ 57 = 2.4

**To remember.** Hiding 75% of the patches does not save 75% of the work. Add up all networks of the training step, including those that are discarded later.

### Views and a teacher

Consider a recipe of the DINO type with two large and eight small views. A large view has 196 patches, and a small one, with 96 pixels, has 36. The student processes all ten views forward and backward, which costs 361 GFLOP. The teacher processes the two large views forward only, which adds 70 GFLOP. The sum is 431 GFLOP for each image. This is 7.5 times the work of MAE, and four times the work of ordinary training on one view with labels.

> **Calculation.** Work of the DINO type for one image: Student, forward: 2 × 34.89 + 8 × 6.34 = 120.5 GFLOP; Student with the backward pass: × 3 = 361 GFLOP; Teacher, forward only: 2 × 34.9 = 70 GFLOP; Sum: 431 GFLOP

> **Calculation.** DINO type compared with MAE and with ordinary training: 431 ÷ 57 = 7.5; One image with labels: 3 × 34.9 = 105 GFLOP, and 431 ÷ 105 = 4.1

Figure 2 shows how the sum is composed. Two results are unexpected at first sight. The teacher, often mentioned as the burden of these methods, causes only 16% of the work. And the eight small views together cost less than the two large ones, because each has few tokens. The share of the teacher depends on the views: it is 25% without small views and 20% with four. In I-JEPA, where the student sees only a part of one view, the teacher causes about 35% of the work.

> **Calculation.** Share of the teacher: 70 ÷ 431 = 16%

> **Calculation.** Share of the teacher with other views: No small views: 70 ÷ 279 = 25%; Four small views: 70 ÷ 355 = 20%; I-JEPA, one pass with 196 tokens: 34.7 ÷ 98 = 35%

**Figure 2.** Views multiply the work for one image, and the teacher adds less than its name suggests. The squares show the tokens of each view, one square for each patch. The bar below adds up the work: the student for the large and for the small views, then the teacher. The two marks show the work of MAE and of ordinary training on one view. *Try:* reduce the number of small views to zero. The work falls from 431 to 279 GFLOP, and not to a fifth, although eight of ten views have disappeared. *Simplified:* only the passes through the Vision Transformer are counted, without the last layers that produce the scores, and without the preparation of the images.

The table collects the values for the group’s network. The row for I-JEPA is a count by another group [Yamada and Tsai 2026, Appendix E Pre-training cost, ‘FLOP counts for Tab. 11’] with the original program. The other rows are our calculations.

| Recipe, ViT-B/16, 224 pixels                            | Trained                                    | Forward only       | GFLOP for one image |
|:--------------------------------------------------------|:-------------------------------------------|:-------------------|--------------------:|
| MAE, 75% hidden                                         | encoder on 50 tokens, decoder on 197       |                    |                  57 |
| I-JEPA                                                  | encoder on 68 tokens, predictor four times | teacher on 196     |                  98 |
| One view with labels                                    | encoder on 197                             |                    |                 105 |
| MAE with all tokens in the encoder                      | encoder and decoder on 197                 |                    |                 136 |
| DINO type, 2 large and 8 small views, without a teacher | encoder on 2 × 197 and 8 × 37              |                    |                 361 |
| The same with a moving teacher                          | the same                                   | teacher on 2 × 197 |                 431 |

**To remember.** In recipes with many views, the views are the cost, and the teacher is a small part of it. The work for one image therefore falls most with fewer or smaller views. Whether the whole run becomes cheaper is a different question, because views can save passes (§5).

One image in the training of DINOv3

DINOv3 uses the same scheme with larger views, and this box counts them. The student sees two large views of 256 pixels and eight small ones of 112 pixels [Siméoni et al. 2025, Appendix C Implementation Details], and the teacher the large ones. With patches of 16 pixels, a large view has 256 tokens and a small one 49. If one token in one forward pass is the unit, one image costs 3,224 units, or 4.2 times one large view with labels. This is almost the ratio of the smaller recipe above, 4.1, although the network has 6.7 billion weights and not 86 million. The ratio depends on the views and hardly on the network.

> **Calculation.** Token-passes for one image of DINOv3: Large view: (256 ÷ 16)² = 256 tokens, small view: (112 ÷ 16)² = 49; Student: 3 × (2 × 256 + 8 × 49) = 2,712; Teacher: 2 × 256 = 512, in total 3,224; One view with labels: 3 × 256 = 768, and 3,224 ÷ 768 = 4.2; Teacher: 512 ÷ 3,224 = 16%

The count is approximate. It leaves out the class token and the four additional register tokens. It also ignores that the training skips layers of the student at random, with a rate of 0.4 [Siméoni et al. 2025, Appendix C Implementation Details], which can save work if the program does not compute them. The passage does not say whether the rate is the same for all layers.

**To remember.** If all passes of a recipe use the same network, its cost relative to one view with labels hardly depends on the size of the network. This does not hold for MAE, whose small decoder does not grow with the encoder.

#### The formula for one layer, and a check (research level)

The counts above use one formula. A Transformer layer with $N$ tokens of width $d$ contains four projections in the attention (queries, keys, values, and output), each with $d^2$ weights, and two projections in the block that follows, each with $4d^2$. These are $12d^2$ weights, and each token requires one multiplication and one addition for each weight. The attention also computes $N^2$ scores and uses them to average $N$ vectors, which takes $2N^2 d$ operations twice. Together:

$$
C_{\text{layer}}(N) = 24\,N d^2 + 4\,N^2 d .
$$

The share of the second term is $N/(N + 6d)$. For $d = 768$ and $N = 197$ it is 4%, and it reaches one half only at $N = 6d = 4{,}608$ tokens.

The formula leaves out the normalisation, the activation functions, the embedding of the patches, and the heads. A published count allows a check. For LeJEPA, a recipe with two large and six small views and without a teacher, a run of 300 epochs on ImageNet-1K was counted with a program at 121 × 10¹⁸ FLOP [Yamada and Tsai 2026, Table 11], or 315 GFLOP for each image. The formula gives 323. For MAE, the same table of the paper lists 56 GFLOP, and we calculate 57 (Yamada and Tsai 2026). For iBOT, with two large and ten small views and a teacher, the formula gives 469 and the table 514. The remaining tenth may lie in iBOT’s heads, which the formula omits. We have not verified this.

> **Calculation.** Our formula against a published count: LeJEPA, 2 large and 6 small views, no teacher: 3 × (2 × 34.9 + 6 × 6.34) = 323 GFLOP; Counted: 121 × 10¹⁸ ÷ 300 epochs ÷ 1.28 million images = 315 GFLOP

**To remember.** A count by formula is accurate to a few per cent for the Transformer itself. Where a recipe has large heads or additional modules, it is probably too low.

## 4. From work to hours

**In short.** The same work can take very different times. A GPU has a peak speed, which no real program reaches. The share of the peak that is actually used turns work into hours. The plan of the group assumes 35%. One measured run of MAE on the same type of GPU fits this assumption well, with 33%. Measurements on a newer type of GPU show only 9% to 16%. This share is therefore the most uncertain number in the calculation, and it can be measured in a few minutes.

If two recipes differ in work by a factor of three, their training times need not differ by a factor of three. MAE itself gives an example. For the larger network ViT-L, the removal of the hidden patches from the encoder saved a factor of 3.3 in work, but only 2.8 in time [He et al. 2021, Section 4.1 Main Properties, ‘Mask token’], measured by its authors in runs of equal length on 128 cores of the type TPU-v3 [He et al. 2021, Table 2]. A part of every training step does not become shorter when the work becomes smaller.

### The used share of the peak

The data sheet of a GPU states its peak speed. For the A100 it is 312 TFLOP per second [NVIDIA A100 TENSOR CORE GPU, NVIDIA A100 TENSOR CORE GPU SPECIFICATIONS (SXM4 AND PCIE FORM FACTORS)], or 312 thousand billion operations, with numbers of 16 bits. This is the format in which most networks are trained today. The sheet also names twice this value, but marks it as valid for *sparse* matrices, in which half of the entries are zero. Ordinary training has no such matrices, so the smaller value counts. For the H100, the successor, the sheet prints only doubled values for numbers of 16 bits, with a small note: 1,979 [NVIDIA H100 GPU, Product Specifications] for the faster of its two variants. The usable peak of this variant, with which the lecture calculates, is half of it, about 989 TFLOP per second.

No training reaches the peak. The GPU waits for images, for data from its own memory, and for the other GPUs, and small operations do not fill its arithmetic units. The *used share of the peak* is the work that the network requires, divided by the work that the GPU could have done in the same time. In the literature it is called model FLOPs utilisation. With it, the hours follow:

$$
\text{GPU-hours} \;=\; \frac{\text{images processed} \times \text{work for one image}}{\text{peak speed} \times \text{used share} \times 3600} .
$$

The number 3,600 converts seconds into hours. Large and carefully tuned trainings report used shares of about one half: 55% for a vision model with 22 billion weights [Dehghani et al. 2023a, Section 3 Training Infrastructure and Efficiency, ‘Parameter sharding’], trained with labels [Dehghani et al. 2023a, Section 4.1 Training details, ‘Dataset’] on Google’s own processors.

**To remember.** Before using a peak from a data sheet, read the small print. If the value holds for sparse matrices, divide it by two.

### The plan of the group

The group assumes a used share of 35%. This is less than the large, tuned trainings reach, and it is an assumption that has to be tested. For 300 epochs of MAE, that is, 300 passes over the 10 million photographs, it calculates 438 GPU-hours, or 2.3 days on its eight GPUs. The other recipes follow in the same way:

> **Calculation.** Hours for 300 epochs of MAE: Images: 10 million × 300 = 3 billion; Work: 3 × 10⁹ × 57.4 × 10⁹ = 1.72 × 10²⁰ FLOP; Speed used: 312 × 10¹² × 0.35 = 109 × 10¹² FLOP per second; 1.58 × 10⁶ seconds, ÷ 3,600 = 438 GPU-hours

> **Calculation.** Days on eight GPUs: 438 ÷ 8 ÷ 24 = 2.3 days

| Recipe                             | GFLOP for one image | GPU-hours for 100 epochs | for 300 epochs | 300 epochs within 1,344 hours? |
|:-----------------------------------|--------------------:|-------------------------:|---------------:|:-------------------------------|
| MAE                                |                  57 |                      146 |            438 | yes, three times               |
| I-JEPA                             |                  98 |                      249 |            748 | yes, once                      |
| MAE with all tokens in the encoder |                 136 |                      347 |          1,040 | yes, once                      |
| DINO type without a teacher        |                 361 |                      919 |          2,758 | no                             |
| DINO type with a moving teacher    |                 431 |                    1,097 |          3,291 | no, only 100 epochs            |

At a used share of 35%, the week therefore allows one run of the DINO type with 100 epochs, or three runs of MAE with 300. The table assumes the same share for all recipes, and its last column changes with it. The run of the DINO type needs a share of at least 29%, I-JEPA with 300 epochs 20%, and one run of MAE 12%. The table does not say which of these encoders would be better.

> **Calculation.** Least used share at which a plan fits into 1,344 GPU-hours: MAE, 300 epochs: 438 × 35% ÷ 1,344 = 11.4%; I-JEPA, 300 epochs: 748 × 35% ÷ 1,344 = 19.5%; DINO type, 100 epochs: 1,097 × 35% ÷ 1,344 = 28.6%

**To remember.** A budget is often better understood as a number of complete runs. A plan that uses the whole budget for a single run leaves nothing for a failed start or for a second random seed.

### A check against a measured run

A calculation of this kind should be compared with a clock at least once. The study DailyMAE offers the opportunity: the same recipe, the same network, and also eight GPUs of the type A100 [Wu et al. 2024, Table 1]. Its authors accelerated the loading of the images. The 800 epochs on ImageNet-1K then took 19 hours and 56 minutes [Wu et al. 2024, Table 1], or 159 GPU-hours. Our formula gives 150. The run thus used 33% of the peak, close to the 35% of the plan. With 33%, the group’s two plans would take 465 and 1,163 hours, and each would still fit. Three runs of MAE, 3 × 465 = 1,395 hours, would no longer fit.

> **Calculation.** Used share in the DailyMAE run: Measured: 19 h 56 min × 8 GPUs = 159 GPU-hours; Our formula at 35%: 1.28 million × 800 × 57 GFLOP takes 150 GPU-hours; Share that gives 159 hours: 35% × 150 ÷ 159 = 33%

> **Calculation.** The group’s plans at 33% instead of 35%: MAE, 300 epochs: 438 × 35 ÷ 33 = 465 GPU-hours; DINO type, 100 epochs: 1,097 × 35 ÷ 33 = 1,163 GPU-hours

The run confirms the order of magnitude for this recipe, on this machine, with fast loading. It does not show that the group will reach the same share. Its photographs, its disks, and its program are different.

**To remember.** Test a calculated cost against one measured run that is as similar as possible. Agreement makes a large error in the calculation unlikely, although two errors can cancel. It does not show that the next run will have the same share.

What the DailyMAE study can and cannot show

The study is known for training MAE “in 18 hours” and “up to 5.8 times” faster. Neither number is suitable for our check, and this box explains why.

| Run, ViT-B/16, 800 epochs                        |                         Time on 8 GPUs | Accuracy after fine-tuning |
|:-------------------------------------------------|---------------------------------------:|---------------------------:|
| images read one by one from folders              | 102 h 35 min [Wu et al. 2024, Table 1] |                     82.75% |
| fast loading, always 224 pixels                  |  19 h 56 min [Wu et al. 2024, Table 1] |                     82.64% |
| fast loading, image size changed during training |  17 h 45 min [Wu et al. 2024, Table 1] |                     82.62% |

- **The 18 hours** belong to the last row, where many epochs use smaller images. The work for one image is then lower than ours, so only the middle row can be compared with our formula.
- **The 5.8 times** divide the first row by the last. The table lists the first row under A100 GPUs. Another table of the paper gives the same 102 hours and 35 minutes for a different machine [Wu et al. 2024, Table 12], which has the older V100 GPUs [Wu et al. 2024, Table 3], and the introduction mentions about 800 V100-hours for the original program. The factor therefore probably contains the change of the GPU as well as the faster loading. The paper does not resolve this.
- **The accuracies** differ by about 0.1 points, which is within the chance between runs. No loss through smaller images or compressed files is visible in this test, but one of less than about a point could not be seen.
- **What the middle row shows** is the time of a complete run with its own loading. How long the same run would take without fast loading on the same machine is not known.
- **Two further rows do not fit this picture.** With images of 192 pixels throughout, the same training took only 8 hours and 39 minutes [Wu et al. 2024, Table 10], and with 160 pixels 8 hours and 7 minutes [Wu et al. 2024, Table 10]. The work falls by a quarter to a half, but the time by more than half. By our formula, these runs would have used 55% and 41% of the peak. [Calculation: Used share in two further runs of DailyMAE, by the same formula: 192 pixels: 42 GFLOP for each image, 8 h 39 min on 8 GPUs, a share of 55%; 160 pixels: 29 GFLOP for each image, 8 h 7 min on 8 GPUs, a share of 41%] The paper does not explain the difference. The 33% is therefore one measured value, and neither a limit nor a typical share.

**To remember.** A record time combines several changes. For a check, use the row that differs from the own plan in as few respects as possible.

### A wide range of shares

A second group measured several recipes with ViT-B/16 on ImageNet-1K, on one machine with four H100 GPUs (Yamada and Tsai 2026). The programs were the original ones, except for one recipe with many views, which the group had to rewrite. A training step used 128 images for each GPU, and 512 in the run of I-JEPA. From its times we calculated the used share: 9% for I-JEPA, 10% for MAE, and 13% and 16% for two recipes with many views. These GPUs are three times as fast as an A100 on paper, and for MAE, one GPU-hour nevertheless processed about as many images as an A100-hour of the DailyMAE run. The cause of the low shares cannot be determined from the paper. The number of images in a step does not explain them alone, because I-JEPA had the largest number and the lowest share.

> **Calculation.** Used share on H100 GPUs, from measured minutes for one epoch of 1.28 million images: Peak of one H100: 1,979 ÷ 2 = 989.5 TFLOP/s; MAE: 57 GFLOP in 3.0 min on 4 GPUs: 10%; I-JEPA: 98 GFLOP in 5.6 min: 9%; LeJEPA, 8 views: 323 GFLOP in 10.8 min: 16%; iBOT, 12 views: 469 GFLOP in 19.8 min: 13%, and 14% with the published count of 514 GFLOP

> **Calculation.** Images of MAE in one GPU-hour: H100: 1.28 million ÷ (3.0 min × 4 ÷ 60) = 6.4 million; A100: 1.28 million × 800 ÷ 159 = 6.4 million

The 35% of our plan is confirmed only by one run on A100 GPUs with a well-prepared program. The group should not expect it without preparation.

If the group reached only 10%, its 300 epochs of MAE would take 1,533 GPU-hours and would no longer fit into the week. Nothing in the recipe would have changed. The group therefore measures before it plans. It trains for a few hundred steps with its own photographs, notes the images processed in each second, and calculates the share. At 35%, MAE would process about 1,900 images per second on each GPU.

> **Calculation.** MAE for 300 epochs if only 10% of the peak is used: 438 × 35 ÷ 10 = 1,533 GPU-hours

> **Calculation.** Images per second on one A100 at 35%: 109.2 × 10¹² ÷ (57.4 × 10⁹) = 1,902

The share is also the reason why hours on different GPUs cannot be converted with the ratio of their peaks. Lecture 6 examines where the time is lost and how the share can be raised.

**To remember.** Measure the images processed in each second on the own machine, with the own data, before planning. A few minutes of measurement replace the most uncertain number of the calculation.

A second report on A100 GPUs that cannot be used

A third study ran MAE on ImageNet-1K on single GPUs of this type and reports about 250 GPU-hours [Southworth et al. 2026, E.2 Implementation Details]. The sentence names a ViT-B and the larger ViT-L. The study trained each of them with two optimisers [Southworth et al. 2026, Section 6 Beyond image classification], so there were at least four runs, and the sentence does not make clear to which of them the hours belong. The share would be 13% for one run of the ViT-B, 22% for one of the ViT-L, and 36% for one of each together. All four together would mean 71%, more than any measured run in this lecture reached. The first two are far below the 33% of the run with fast loading, and the third agrees with it. Low shares on the A100 are thus possible and not shown.

> **Calculation.** Used share if a run of MAE took 250 A100-hours: ViT-B, 500 epochs: 57 GFLOP × 500 × 1.28 million images: 13%; ViT-L, 400 epochs: 123 GFLOP × 400 × 1.28 million images: 22%; One run of each in the 250 hours: 36%; Two runs of each: 71%

**To remember.** Published hours can be converted into a used share only if the text says which runs they contain.

## 5. Number of passes

**In short.** The third quantity is the number of images that the training processes, usually given as epochs. An epoch is one pass over the data, so it means a different amount of work for every data set. Recipes also need different numbers of epochs. In the only measurement we found of both on the same machine, I-JEPA took about twice as long as MAE for each epoch, but its usual schedule is shorter, and the complete run needed about 1.4 times fewer GPU-hours. This measurement does not show whether MAE needs its longer schedule for the same quality. In a second example, a short run with ten additional small views took about half the time of a longer run without them, and reached a higher accuracy.

### Epochs and steps

An epoch is one pass over all images of the data set. A *step* is one update of the weights. It uses a *batch* of images, distributed over the GPUs. The number of images is the number of epochs times the size of the data set, and equally the number of steps times the batch size.

With a batch of 4,096 photographs, one epoch of the group has about 2,400 steps. With 100 epochs, the network processes a billion photographs. On ImageNet-1K, the same billion would be 781 epochs. A schedule such as “1,600 epochs”, taken from a paper on ImageNet-1K, therefore cannot simply be transferred to a data set of another size. The group’s 300 epochs of MAE are 3 billion images, more than this schedule has. They are a choice, and 200 epochs are a plan to consider if the used share is low. How many are enough for nearly identical photographs is open (§8).

> **Calculation.** Steps in one epoch of the group: 10 million ÷ 4,096 = 2,441; 300 epochs: 732,300 steps

> **Calculation.** The same number of epochs, different numbers of images: 100 epochs of 10 million = 1 billion images = 781 epochs of ImageNet-1K; 1,600 epochs of ImageNet-1K = 2.05 billion images

For a comparison of costs, the number of images is the safest of the three. An epoch depends on the size of the data set, and a step on the batch size. If one method uses batches of 4,096 images and another of 2,048, “half as many steps” can mean a quarter of the images or the same number, depending on which method is meant.

How many epochs are enough cannot be calculated in advance. It is a property of the recipe, the network, and the data, and is found by experiment. With the larger ViT-L on ImageNet-1K, for example, MAE was still improving in the linear test at 1,600 epochs [He et al. 2021, Section 4.1 Main Properties, ‘Training schedule’], whereas MoCo v3, a method that compares views, stopped improving at 300 [He et al. 2021, Section 4.1 Main Properties, ‘Training schedule’]. The authors of MAE point to the reason that was counted in §3: in each epoch, MAE’s encoder sees a quarter of the patches of an image, and an encoder with two views sees all patches twice.

**To remember.** Translate every schedule into the number of images processed before comparing it with another. Epochs and steps have the same meaning only if data set and batch size are the same.

### I-JEPA and MAE on the same machine

A recipe may cost more for each image and less for the whole run. I-JEPA is the best-known example. Its authors reported that a run with the large network ViT-H/14 needed fewer than 1,200 GPU-hours and was more than ten times as efficient as MAE (Assran et al. 2023). This factor has been quoted often. The box below shows how little is known about its basis.

A third party has since timed both original programs on one machine with four H100 GPUs, for ViT-B/16 on ImageNet-1K (Yamada and Tsai 2026). MAE took 3.0 minutes for each epoch [Yamada and Tsai 2026, Appendix E Pre-training cost, ‘Timing details for Tab. 11’], and I-JEPA 5.6 minutes [Yamada and Tsai 2026, Appendix E Pre-training cost, ‘Timing details for Tab. 11’], 1.9 times as long. This agrees roughly with the work, which is 1.7 times as large. The usual schedule of MAE has 1,600 epochs, and the run of I-JEPA had 600, which is also the schedule of the original paper for this network [Assran et al. 2023, Table 1]. The complete runs therefore take about 320 and 225 GPU-hours. I-JEPA is cheaper by a factor of 1.4. Figure 3 shows the two factors as the sides of a rectangle.

> **Calculation.** I-JEPA against MAE for one epoch: Time: 5.6 ÷ 3.0 = 1.9; Work: 98 ÷ 57 = 1.7; Epochs: 1,600 ÷ 600 = 2.7

> **Calculation.** GPU-hours of the two runs on four H100: MAE: 3.0 min × 1,600 epochs × 4 GPUs ÷ 60 = 320; I-JEPA: 56.3 h × 4 GPUs = 225; 320 ÷ 225 = 1.4

**Figure 3.** The cost of a run is an area: the number of epochs times the hours for one epoch. MAE has the long, low rectangle, and I-JEPA the short, high one. The areas differ much less than the sides. *Try:* give MAE the 600 epochs of I-JEPA. MAE is then cheaper by almost a factor of two, and the order is reversed. *Simplified:* one measurement for each method, on one machine with four H100 GPUs. The time of MAE for one epoch is an average over 19 epochs, from which the authors calculated the whole run.

Two conditions belong to this factor. I-JEPA was trained in full, whereas the time of MAE was measured for 19 epochs and extrapolated. The authors of the measurement propose a competing method, and their work is a preprint. §10 names further differences between the two runs.

Most importantly, 1,600 epochs are a choice, and so are 600. The factor of 1.4 is therefore a statement about two particular schedules, and it would mean a saving only if both encoders were equally good. The same study tested both methods with fixed encoders. For MAE, it used the published encoder [Yamada and Tsai 2026, Appendix D Detailed experimental protocols, ‘Evaluation’] and not one trained on its own machine:

| Test with a fixed encoder, ViT-B/16 | MAE, about 320 GPU-hours | I-JEPA, 225 GPU-hours |
|:------------------------------------|-------------------------:|----------------------:|
| ImageNet-1K, attentive test         |                    76.2% |                 73.7% |
| Segmentation, Pascal VOC            |                52.1 mIoU |             61.4 mIoU |
| Segmentation, ADE20K                |                25.7 mIoU |             25.4 mIoU |

Each encoder is ahead in one test, and the third is undecided. With one training run each, not even the direction of a small difference is certain. The comparison shows that a shorter schedule can outweigh a teacher and a dearer image in the hours. It does not show which recipe reaches a given quality with fewer hours, because this study did not test MAE with a shorter schedule. The authors themselves call their comparisons no experiments at equal compute [Yamada and Tsai 2026, Section 4.2 Frozen-feature quality and robustness, ‘Pre-training cost’].

**To remember.** A saving in passes is real only if the shorter run reaches the same quality in the test that matters. Ask for scores at several lengths of training for both methods.

Where “over ten times more efficient” comes from

The factor of ten stands in the paper on I-JEPA, and the paper itself gives two other numbers that lead to a smaller one. This box follows them.

- **The statement.** ViT-H/14 on ImageNet took less than 1,200 GPU-hours [Assran et al. 2023, Section 1 Introduction], on 16 A100 in under 72 hours [Assran et al. 2023, Abstract]. This is called over ten times more efficient [Assran et al. 2023, Section 1 Introduction] than MAE. The hours of MAE, its GPUs, and its program are not stated in the passages we read. A figure of the paper shows accuracy with 1% of the labels against GPU-hours, so the comparison may refer to equal accuracy.
- **The explanation.** An iteration is said to be about 7% slower [Assran et al. 2023, Section 7 Scalability, ‘Model Efficiency’] than one of MAE, and I-JEPA to need roughly five times fewer iterations [Assran et al. 2023, Section 7 Scalability, ‘Model Efficiency’]. These two numbers give a factor of 5 ÷ 1.07 = 4.7, and not 10.
- **The meaning of “iteration” is open.** With ViT-H/14, the schedules are 1,600 and 300 epochs, so MAE processes 5.3 times as many images. MAE uses batches of 4,096 images and I-JEPA of 2,048, so the ratio of the steps is only 2.7.
- **Our estimate of the work.** With ViT-H/14, we estimate 743 GFLOP for each image of I-JEPA and 289 for MAE, if the hidden shares are those of ViT-B/16. I-JEPA would then cost 2.6 times as much for each image, and the whole run about half as much as MAE’s. [Calculation: Work of I-JEPA and MAE with ViT-H/14, estimated: MAE: 3 × (82.5 + 14.0) = 289 GFLOP for each image; I-JEPA: 3 × (113.3 + 23.5) + 332.9 = 743 GFLOP; For each image: 743 ÷ 289 = 2.6; For the runs: (289 × 1,600) ÷ (743 × 300) = 2.1]

The third-party measurement gives a factor of 1.4 and our estimate one of about 2, both far below ten. They do not confirm each other, because the first concerns time with ViT-B/16 and the second work with ViT-H/14. Neither repeats the experiment of the authors, which used other hardware and possibly another definition.

In quality, the authors report both sides. With 1% of the labels, and with the kind of adaptation that suited each method best [Assran et al. 2023, Table 2], I-JEPA reaches 73.3% [Assran et al. 2023, Table 2] and MAE 71.5% [Assran et al. 2023, Table 2]. After fine-tuning with all labels at 448 pixels, MAE is ahead, with patches of 14 pixels against 16 for I-JEPA: 87.8% against 87.1% [Assran et al. 2023, Table 15]. This encoder of I-JEPA was also pretrained at 448 pixels [Assran et al. 2023, Table 1], so it is not the one whose hours are discussed here.

**To remember.** When a factor and its explanation stand in the same paper, multiply the explanation. If the product differs from the factor, use neither without further evidence.

Why MAE’s run with ViT-H/14 has no bar of 12,000 hours in this lecture

From “less than 1,200 GPU-hours” and “over ten times”, one could conclude that MAE needs about 12,000 GPU-hours with ViT-H/14. This box explains why the lecture does not use this number.

The value would be the product of an upper limit and a lower limit, and such a product limits nothing. It was never measured. The authors of MAE report their time on other processors: 34.5 hours for 800 epochs [He et al. 2021, Table 2] on 128 cores of the type TPU-v3 [He et al. 2021, Table 2], which cannot be converted into A100-hours without a common measurement.

A rough estimate is possible. If MAE used the same share of the peak as the run of I-JEPA, about 22%, its 1,600 epochs would take about 2,400 A100-hours. For 12,000 hours, the share would have to be 4%. This is not impossible, for example with slow loading of the images, but it would then describe the program and not the method.

> **Calculation.** Hours of MAE with ViT-H/14, if the GPUs worked as in the run of I-JEPA: I-JEPA: 743 GFLOP × 300 epochs needs 254 A100-hours at the full peak, and took up to 16 × 72 = 1,152: a used share of 22%; MAE: 528 hours at the full peak, ÷ 0.22 = 2,393 hours; 12,000 hours would mean a used share of 4%

**To remember.** Do not multiply an upper limit by a lower limit. If no measurement exists, give an estimate with its assumptions, or leave the place empty.

### More views, fewer passes

The second example concerns the small views of the DINO type. In §3, they appeared as additional work. The authors of DINO measured what they return, with the smaller network ViT-S/16 on ImageNet-1K, on two machines with eight GPUs each (Caron et al. 2021):

| Views             | Epochs | Hours on 16 GPUs |                        Linear test |
|:------------------|-------:|-----------------:|-----------------------------------:|
| 2 large           |    100 |             15.3 | 67.8% [Caron et al. 2021, Table 8] |
| 2 large           |    300 |             45.9 |                              72.5% |
| 2 large, 10 small |    100 |             24.2 | 74.6% [Caron et al. 2021, Table 8] |
| 2 large, 10 small |    300 |             72.6 |                              76.1% |

With the small views, each epoch takes 1.6 times as long. The run with 100 epochs nevertheless ends with a higher accuracy than the run with 300 epochs and without them, after 24 hours instead of 46. Our formula gives a factor of 1.7 for the work of one image, close to the measured time. The price is memory, 15.4 instead of 9.3 gigabytes on each GPU [Caron et al. 2021, Section 5.4 Compute requirements].

> **Calculation.** Hours for DINO with and without small views: 2 large views, 300 epochs: 45.9 h; 2 large and 10 small views, 100 epochs: 24.2 h; For each epoch: (24.2 ÷ 100) ÷ (45.9 ÷ 300) = 1.6 times as long; For the run: 24.2 ÷ 45.9 = 0.53

> **Calculation.** Work with ten small views, ViT-S/16: With: 121 GFLOP, without: 73 GFLOP; 121 ÷ 73 = 1.7

This comparison is stronger than the one before, because one group measured all four runs with the same program and the same test. It is still a single series of runs, by the authors of the method, with one test.

**To remember.** Additional work for each image can be an investment that saves passes. Judge it by the time until a given score is reached, and not by the work for one image.

## 6. Published costs

**In short.** Published training costs range from less than two hundred to more than half a million GPU-hours. The numbers are of different kinds: some runs were measured, some extrapolated from a few epochs, and one was only projected and never carried out. A final run is also a small part of its project, less than 1% in the two cases where both are known. Three questions help in reading a claim of lower cost: which factor falls, which factor rises, and was the quality compared at equal cost?

### Runs of different sizes

Figure 4 places the runs of this lecture and a few larger ones on a common axis. Each step of the axis stands for a factor of ten. Two names in it are new: iBOT is a relative of DINO with twelve views, and V-JEPA 2 is a model for videos, to which this section returns below.

**Figure 4.** Published costs of single runs span more than three orders of magnitude if a projected run is counted, and they are not all of the same kind. A filled bar is a measured or reported run, a hatched one is calculated from a measured part, and an empty one with a dashed outline was projected and never carried out. The vertical line is the week of the group, 1,344 GPU-hours. *Try:* show only the measured and reported runs. The longest bar disappears, and with it a factor of almost nine. *Simplified:* hours on A100 and H100 GPUs stand on the same axis, although an hour does not mean the same work on both.

The week of the group is sufficient for the runs with ViT-B/16 on ImageNet-1K, which has about an eighth of the group’s number of images. I-JEPA’s run with the much larger ViT-H/14, reported with at most 1,152 GPU-hours, would also fit. DINOv2 took 22,016 GPU-hours [Oquab et al. 2023, Table 14] on A100 GPUs for its largest network, a ViT-g with 1.1 billion weights [Oquab et al. 2023, Section 5 Efficient implementation, ‘Fast and memory-efficient attention’]. This is 16 weeks of the group (Oquab et al. 2023). DINOv3 took 61,440 GPU-hours [Siméoni et al. 2025, Table 20] on the faster H100, for a network with 6.7 billion weights. The two runs also used different collections of images. Runs of this size are possible only for a few companies and for public computing centres. Their results are nevertheless available to the group, because the finished encoders have been published. This is the subject of Lecture 2.

> **Calculation.** Published runs in weeks of the group: DINOv2: 22,016 ÷ 1,344 = 16 weeks; I-JEPA with ViT-H/14: 1,152 ÷ 1,344 = 0.9 weeks

A budget in GPU-hours can also be read as money. In 2023, a study calculated with 1.575 dollars for one A100-hour [Li et al. 2023a, Table 4] in a commercial cloud. The week of the group would cost about 2,100 dollars at this rate. Prices change quickly, so the rate has to be looked up again for every plan.

> **Calculation.** Price of the group’s week at a published rate: 1,344 × 1.575 dollars = 2,117 dollars

**To remember.** Read an hour together with the type of GPU, the network, and the data set. Without these three, it cannot be compared with anything.

### The final run and the project

The hours in a paper usually belong to the final run. Before it, there were attempts with other settings, failed runs, and smaller models. Two teams have estimated their whole project. For DINOv3, it was about 9 million GPU-hours [Siméoni et al. 2025, Section 9 Environmental Impact, ‘Carbon Footprint of the Whole Project’], 146 times the final run. For DINOv2, it was in the order of 200,000 GPU-days [Oquab et al. 2023, Section 9 Estimating the Environmental Impact of Training our Models, ‘Carbon footprint o…], or 4.8 million GPU-hours, of which the final run is 0.5%. Both are rough estimates by the makers, and both projects include further models and studies besides the one run.

> **Calculation.** The final run as a share of the project, DINOv3: 61,440 ÷ 9,000,000 = 0.7%; 9,000,000 ÷ 61,440 = 146

> **Calculation.** The final run as a share of the project, DINOv2: 200,000 GPU-days × 24 = 4.8 million GPU-hours; 22,016 ÷ 4,800,000 = 0.5%

A small group will not need a hundred attempts. It repeats a known recipe. But the direction is the same: someone who follows a published recipe pays for one run, and someone who develops a new one pays for many.

The group reserves its week accordingly. A few hours go to the measurement of the used share and to short tests of the settings. One run of MAE takes about a third of the week. A second run with another random seed, or a run of I-JEPA with 300 epochs, then still fits. If the group chose the DINO type with 100 epochs, a single run would fill four fifths of the week, and a wrong setting noticed at the end could not be corrected by a second run. All these plans assume a used share of 35% (§4).

**To remember.** Plan the attempts together with the final run. If only one complete run fits into the budget, use a recipe that others have already repeated.

### Measured, projected, and derived

Costs are also stated in different ways. Four kinds occur in this lecture:

| Kind                     | Example                                              | What it can be used for               |
|:-------------------------|:-----------------------------------------------------|:--------------------------------------|
| measured or reported     | DINOv3, 61,440 H100-hours                            | a comparison on the same type of GPU  |
| extrapolated from a part | MAE on four H100, 19 of 1,600 epochs                 | the same, if every epoch is alike     |
| projected, never run     | a video model at full resolution, about 60 GPU-years | a reason for a design, no result      |
| calculated by formula    | the plans of the group                               | a decision whether a plan is possible |

Large savings often have a projected run as their baseline. This is not wrong, but the quality of the dearer run is then unknown, because it does not exist.

An example of a projected baseline: the video model V-JEPA 2

V-JEPA 2 is a large self-supervised encoder for videos, and its paper compares the actual training with a more expensive one that was not carried out. With long clips at high resolution from the beginning, the training would have required about 60 GPU-years [Assran et al. 2025, Section 2.4 Pretraining Recipe, ‘Efficient Progressive-Resolution Training’]. The authors therefore trained with short clips at low resolution first, and used the expensive setting only at the end. They state a reduction of the GPU time by a factor of 8.4 [Assran et al. 2025, Section 2.4 Pretraining Recipe, ‘Efficient Progressive-Resolution Training’], compared with the same network, a ViT-g, trained on the long clips in all phases.

Sixty GPU-years are about 526,000 GPU-hours, and the actual run follows as about 63,000. The first value is a projection by the authors, the second a division by us, and neither is a reported measurement. The paper shows that the cheaper training reached good results. It cannot show whether the expensive one would have been better.

> **Calculation.** V-JEPA 2, projected and derived: 60 GPU-years × 8,760 hours = 525,600 GPU-hours; 525,600 ÷ 8.4 = 62,571 GPU-hours

**To remember.** If the baseline was only projected, accept the hours that were saved as an estimate, and make no statement about the quality that may have been lost.

**To remember.** Write the kind of each number next to it: measured, extrapolated, projected, or calculated. Ratios of numbers of different kinds should not appear without this remark.

### Three questions for every saving

The formula of the introduction leads to three questions. They return in all lectures of this series.

1.  **Which factor becomes smaller?** Images processed, work for each image, or time for each unit of work. A percentage without this information cannot be combined with another.
2.  **Which factor becomes larger?** Often one does. I-JEPA has more work for each image and fewer passes, and a smaller work for each image can lower the used share of the peak.
3.  **Was the quality compared at equal cost?** This needs the same network, the same data, a test that was fixed in advance, and more than one run where the difference is small. A comparison of the cost at equal quality answers the same question.

The answers for the two examples of §5 are:

| Claim                                                      | Falls  | Rises                       | Quality at equal cost?                                         |
|:-----------------------------------------------------------|:-------|:----------------------------|:---------------------------------------------------------------|
| I-JEPA against MAE, 1.4 times fewer GPU-hours              | passes | work for each image         | no. Two schedules, and each encoder ahead in one test          |
| Ten small views in DINO, 24 instead of 46 hours on 16 GPUs | passes | work for each image, memory | nearly. Less time and a higher score in one test, one run each |

**To remember.** A claim that names one factor and is silent about the other two is incomplete. Look for the missing values before adopting the method, and note them as unknown if they are not reported.

## 7. Summary

**In short.** A self-supervised run costs images times work for each image times time for each unit of work. The number of images follows from the chosen schedule, and only experiments show whether it is sufficient. The work can be calculated from the recipe. The time depends on the used share of the GPU’s peak and has to be measured. Whether a cheaper run is also a good one is decided by a test that was chosen beforehand.

- **Self-supervised learning** trains an encoder on a task made from the images. MAE predicts hidden pixels, I-JEPA the description of hidden patches, and the DINO type the scores of another view. The last two need a moving teacher (§1).
- **An encoder is judged by tests, and the test decides the order.** With ViT-B/16 on ImageNet-1K, DINO is ten points ahead of MAE in the linear test, and after fine-tuning the lead has disappeared (§2). Of MAE and I-JEPA, each is clearly ahead in one test with a fixed encoder (§5).
- **Differences of less than about one point** between methods that were trained once should be treated as undecided, and with few labels or few test images also larger ones. The spread printed in papers often comes from the test alone (§2).
- **Work can be calculated.** One image costs 57 GFLOP with MAE and 431 GFLOP with ten views and a teacher, for ViT-B/16. MAE’s decoder takes more than half of its work, and the teacher only a sixth of the work in this recipe with ten views (§3).
- **Hours depend on the used share of the peak.** It was 33% in one measured run on A100 GPUs with fast loading, and 9% to 16% in measurements of four recipes on H100 GPUs (§4).
- **More work for one image can shorten the run.** DINO with ten additional small views reached a higher score than a longer run without them, in about half the hours and in one series of runs. The case of I-JEPA is less clear. On the same machine, I-JEPA took 1.9 times as long as MAE for each epoch, and its complete run was 1.4 times cheaper in GPU-hours. This follows from schedules of 600 and 1,600 epochs, and with equal epochs MAE would be cheaper. MAE’s run was extrapolated, and the two encoders were not equally good in all tests (§5).
- **Published costs are of different kinds,** and the final run was less than 1% of the project in the two cases where both are known (§6).

**The group at the end of the lecture.** At an assumed share of 35%, its week allows three runs of MAE with 300 epochs and no reserve, or one run of the DINO type with 100. At the measured 33%, only two runs of MAE fit. At a share of 10%, not even one run of MAE with 300 epochs would fit, but one with 200 would. Its first step is therefore a measurement of a few minutes. Its second step is a question that this lecture has left out: does it have to train from the beginning at all? An open DINOv3 encoder with the network of the group, a ViT-B/16, exists. Lecture 2 begins there.

**To remember.** Calculate the work, measure the speed, fix the test, and then compare. In this order, each step prevents an error that would remain invisible in the next.

## 8. Open questions

- **Which recipe reaches a given quality with the fewest GPU-hours?** For the recipes of this lecture, we found no comparison in which hours, data, and network were equal and the runs were repeated. The studies held equal either the updates or the network and the data.
- **How large is the chance between complete runs for Vision Transformers?** The three runs for each setting that we cite used a ResNet-50. For the recipes above with ViT-B/16, the papers that we read report single runs.
- **Why did the used share differ so much between the two groups?** The machines, the batch sizes, and the programs differed at the same time.
- **How many epochs do ten million nearly identical photographs need?** Published schedules come from collections of varied photographs. Whether a series of similar photographs counts as many images or as few is discussed in Lecture 5 §2, and has not been measured for photographs like those of the group in the sources that we read.

**To remember.** None of these questions needs a large cluster, although repeated runs of several recipes take a group of this size some weeks. A small group that repeats its runs and reports hours, share, and spread would add something that is missing.

## 9. Check yourself

**Explain**

1.  Why can MAE not collapse in the way that I-JEPA can?
2.  A colleague says: “Our method uses a teacher, so it needs no labels and costs nothing extra.” Which two questions do you ask?
3.  Why can the order of two encoders differ between the linear test and fine-tuning?

**Estimate**

4.  The group reduces the number of small views from eight to four and keeps the moving teacher. How much work does one image take, and how many GPU-hours do 100 epochs take at a share of 35%? Use 34.9 GFLOP for a large view and 6.34 GFLOP for a small one.
5.  In a short test, MAE processes 900 photographs per second on each A100. What share of the peak is used, and does the plan with 300 epochs still fit into the week?
6.  A paper on ImageNet-1K (1.28 million images) trains for 800 epochs. How many epochs of the group’s 10 million photographs contain the same number of images?

**Diagnose**

7.  A new method needs half as many operations for each image, but with the same number of epochs, the training takes almost as long as before. Name two possible reasons, and a measurement that distinguishes them.
8.  A paper reports 76.4% ± 0.1 for its method and 75.9% ± 0.1 for the baseline, “over three seeds”. What do you have to find out before you believe in the difference?
9.  A talk states: “Our recipe is five times cheaper than the standard.” The appendix says that the hours of the standard recipe were extrapolated from its first epoch, and that a smaller image size was used for the own recipe. What can you still conclude?

**Decide**

10. The group has measured a share of 20%. Which plans of the table in §4 still fit into the week with 300 epochs, and what would you do?
11. Two encoders are available for counting animals by segmentation with few labels. One is ahead by three points in fine-tuning on ImageNet-1K, the other by five mIoU in segmentation with a fixed encoder. Which one do you test first, and why do you test both?

Answers

1.  The target of MAE consists of the pixels of the image, which the network cannot change. In I-JEPA, the target comes from a network that follows the student, so both can agree on a constant output (§1).
2.  Which kind of teacher it is, and who trained it. A moving teacher costs an additional forward pass for each image. A frozen or pretrained one has cost a complete run that someone has paid for (§1).
3.  The linear test measures whether the classes can be separated by planes in the fixed output. Fine-tuning changes the encoder and can bring out information that is present in another form (§2).
4.  Student: 2 × 34.9 + 4 × 6.34 = 95.2 GFLOP, times 3 is 285. The teacher adds 70, so the sum is 355 GFLOP. For 1 billion images at 109 × 10¹² FLOP per second, this takes about 904 GPU-hours (§3, §4).
5.  900 × 57.4 × 10⁹ = 51.7 × 10¹² FLOP per second, or 17% of 312 × 10¹². Three billion photographs take 3 × 10⁹ ÷ 900 ÷ 3,600 = 926 GPU-hours. One run still fits, and a second one does not (§4).
6.  1.28 million × 800 = 1.02 billion images, or about 102 epochs of the group. Whether as many epochs are also sufficient is a different question, because many of the group’s photographs are nearly identical (§5).
7.  The GPUs may wait for the images, or the saved operations may belong to parts that already ran fast. Train for a few hundred steps with images that are already in the memory of the GPU. If the step becomes much shorter, the loading was the cause (§4). This test does not yet show which part of the loading is slow.
8.  Whether the three seeds belong to the pretraining or only to the classifier on top. In the second case, ± 0.1 says nothing about the chance between encoders, and half a point can be chance (§2).
9.  That the own recipe probably took fewer hours, if the first epoch of the standard recipe is typical of the others. The factor of five cannot be credited to the recipe. It compares an extrapolated with a measured number and contains the change of the image size. The quality of the standard recipe is unknown if it was never trained completely (§6).
10. All hours grow by 35 ÷ 20 = 1.75. MAE takes about 767 hours and fits once. I-JEPA takes about 1,309 and would fill the week almost completely. MAE with all tokens needs about 1,821 and does not fit. Before choosing, it is worth looking for the cause of the low share, because a higher share makes every plan cheaper. If it cannot be raised, one run of MAE leaves 577 hours. This is enough for tests and a failed start, but not for a second run of 300 epochs. Two runs of 200 epochs, about 511 hours each, would fit, and each would still process 2 billion images. Whether they are as good has to be tested (§4, §5, §6).
11. The second one, because its test resembles the use: a fixed encoder and a class for each pixel. Both should be tested on the group’s own labelled photographs, divided by camera, because neither published test contains such photographs (§2).

**To remember.** The questions under “Estimate” need only the numbers of §3 and §4 and a few divisions. If a claim cannot be checked in this way, the missing number is the first thing to ask for.

## 10. Limits of the evidence

**In short.** The counts of work are reliable, the hours less so, and the comparisons of quality least of all. The central comparison of two recipes on one machine is a preprint with one run for each method. No result of this lecture was obtained with photographs like those of the group.

- **The group is made up.** Its share of 35% is an assumption. It lies near one measured run, and other measurements are much lower.
- **The formula counts only the Transformers.** Heads, the preparation of the images, and the update of the weights are missing. For two of three recipes that we could check, the difference from a published count is below 3%. For the third, it is about 9%.
- **The hours of MAE on H100 GPUs are extrapolated** from 19 of 1,600 epochs. A step of MAE used 128 images for each GPU and one of I-JEPA 512, which can influence the time of an epoch. I-JEPA was trained with the recipe of a later paper. The authors of this measurement propose a method of their own that competes with the methods they timed.
- **The used shares on H100 GPUs are our calculation** from published minutes and data sheets. The paper does not name the variant of the H100. For the variant with the lowest peak, the shares would be about a fifth higher.
- **The used shares that we calculated assume numbers of 16 bits.** The DailyMAE paper does not state its format, and the PhiJEPA paper does not state it for I-JEPA. With numbers of 32 bits, the peak would be at most half as high, and the share at least twice as high.
- **The test scores come from different papers** in the table of §2. The methods were trained for different lengths, and mostly measured by their own authors. The value of DINO in the linear test uses the class token together with the mean of the patch embeddings, which adds 0.2 points [Caron et al. 2021, F Evaluation Protocols, ‘ViT-B representations for linear eval’] to the class token alone.
- **Costs of whole projects are rough estimates** by their makers, and exist here for two projects of one company.

**To remember.** Transfer the way of calculating to your own case, and not the hours. The ratios between recipes are more stable than any single number of hours.

Table of evidence

| Result                                                 | Source                                 | Kind of evidence                                         | Cases                                                       |
|:-------------------------------------------------------|:---------------------------------------|:---------------------------------------------------------|:------------------------------------------------------------|
| Work for one image                                     | ours                                   | calculation by formula                                   | ViT-B/16, checked against published counts of three recipes |
| 98 GFLOP for one image with I-JEPA                     | Yamada and Tsai 2026                   | count with a program                                     | ViT-B/16, preprint                                          |
| Decoder takes about 65% of the time of MAE             | Koppula et al. 2022                    | profile of the forward and backward pass                 | hidden share 75%, size of the network not stated            |
| 159 GPU-hours for 800 epochs of MAE                    | Wu et al. 2024                         | measured run                                             | 8 A100, ViT-B/16, one run                                   |
| Minutes for each epoch of MAE and I-JEPA               | Yamada and Tsai 2026                   | measured on one machine, MAE over 19 epochs              | 4 H100, ViT-B/16, preprint                                  |
| “Over ten times more efficient” than MAE               | Assran et al. 2023                     | statement of the authors                                 | ViT-H/14, basis for MAE not stated in the passages read     |
| Small views reach a higher score in fewer hours        | Caron et al. 2021                      | own runs of the authors                                  | ViT-S/16, one series                                        |
| A lead in the linear test disappears after fine-tuning | He et al. 2021, Caron et al. 2021      | runs of the respective authors                           | ViT-B/16, ImageNet-1K                                       |
| Order of methods after fine-tuning                     | Koppula et al. 2022                    | controlled comparison without the authors of the methods | ViT-B and ViT-L, median of five fine-tunings                |
| Order of methods with a fixed encoder                  | Englert and Dubbelman 2026             | controlled comparison at equal updates                   | six tests on images and five on videos, preprint            |
| Spread of three complete runs                          | Grill et al. 2020                      | repeated runs                                            | ResNet-50, 300 epochs                                       |
| Costs of final runs and projects                       | Oquab et al. 2023, Siméoni et al. 2025 | reports of the makers                                    | one run each, projects estimated                            |
| Used share of the peak on H100                         | ours                                   | calculated from published times                          | four recipes, one machine                                   |

## Further reading

- He et al., *Masked Autoencoders Are Scalable Vision Learners* (2021): Section 3 for the method, and Section 4.1 for the experiments on decoder, hidden share, and time (He et al. 2021).
- Assran et al. (2023), Sections 3 and 7 for I-JEPA and its costs (Assran et al. 2023).
- Caron et al. (2021), Section 3 for DINO, and Section 5.4 for the time and memory of several views (Caron et al. 2021).
- Koppula et al. (2022): the clearest comparison of methods at equal operations that we read, including training with labels (Koppula et al. 2022).
- Yamada and Tsai (2026), Appendix E, for a careful description of how operations and hours were measured (Yamada and Tsai 2026).

Papers read and notes

**Sources.** Of the papers on MAE, I-JEPA, DINO, DINOv2, and DINOv3, the passages on method, cost, and evaluation were read. DailyMAE, the two controlled comparisons, and the cost appendix of the PhiJEPA paper were read for what they measure and under which conditions. Peak speeds come from the data sheets of the maker.

**Where sources disagree with themselves.** DailyMAE lists its slowest run under A100 GPUs in one table and on a machine with V100 GPUs in another. The I-JEPA paper gives a factor of over ten and an explanation that amounts to about five. The study of Englert and Dubbelman speaks of equal compute budgets in its summary and states in its methods that operations and time are not equal.

**Values from tables.** The statements on the PhiJEPA paper cite its version 1, of which we hold the text without the bodies of these tables. The scores of I-JEPA with a fixed encoder in §5, and the counts of 56 and 514 GFLOP in the Research part of §3, are therefore taken from version 2 (29 December 2026). We could not compare them with version 1. The times for each epoch are the same in both versions. The operations of MAE and of I-JEPA in this paper follow the same convention as ours, in which a multiplication and an addition count as two.

**The estimate for ViT-H/14** in the box of §5 assumes 256 patches, 32 layers of width 1,280, a decoder of 8 layers of width 512 for MAE, and a predictor of 12 layers [Assran et al. 2023, A.1 Pretraining, ‘Architectures’] of width 384 for I-JEPA. The shares of context and target patches were taken from the count for ViT-B/16.

**Not used.** Costs in energy and carbon dioxide, and costs of image–text models.

## References

- Assran et al. 2023. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. https://arxiv.org/abs/2301.08243
- Assran et al. 2025. V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. https://arxiv.org/abs/2506.09985
- Caron et al. 2021. Emerging Properties in Self-Supervised Vision Transformers. https://arxiv.org/abs/2104.14294
- Dehghani et al. 2023a. Scaling Vision Transformers to 22 Billion Parameters. https://arxiv.org/abs/2302.05442
- Englert and Dubbelman 2026. A Controlled Study of Self-Supervised Image and Video Pretraining under Limited Resources. https://arxiv.org/abs/2608.13183
- Grill et al. 2020. Bootstrap your own latent: A new approach to self-supervised Learning. https://arxiv.org/abs/2006.07733
- He et al. 2021. Masked Autoencoders Are Scalable Vision Learners. https://arxiv.org/abs/2111.06377
- Kaplan et al. 2020. Scaling Laws for Neural Language Models. https://arxiv.org/abs/2001.08361
- Koppula et al. 2022. Where Should I Spend My FLOPS? Efficiency Evaluations of Visual Pre-training Methods. https://arxiv.org/abs/2209.15589
- Li et al. 2023a. CLIPA-v2: Scaling CLIP Training with 81.1% Zero-shot ImageNet Accuracy within a $10,000 Budget; An Extra $4,000 Unlocks 81.8% Accuracy. https://arxiv.org/abs/2306.15658
- NVIDIA A100 TENSOR CORE GPU. NVIDIA A100 TENSOR CORE GPU. https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
- NVIDIA H100 GPU. NVIDIA H100 GPU. https://www.nvidia.com/en-us/data-center/h100/
- Oquab et al. 2023. DINOv2: Learning Robust Visual Features without Supervision. https://arxiv.org/abs/2304.07193
- Siméoni et al. 2025. DINOv3. https://arxiv.org/abs/2508.10104
- Southworth et al. 2026. Muon in Vision Transformers: Optimizer-Recipe Interactions and Gradient Spectra. https://arxiv.org/abs/2605.24770
- Wu et al. 2024. DailyMAE: Towards Pretraining Masked Autoencoders in One Day. https://arxiv.org/abs/2404.00509
- Yamada and Tsai 2026. PhiJEPA: Denoising Latent Predictions for Visual Representation Learning. https://arxiv.org/abs/2611.27516
