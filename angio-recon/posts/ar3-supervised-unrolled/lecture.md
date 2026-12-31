# Reconstruction with trained networks

Source: https://xserban.github.io/folia/angio-recon/posts/ar3-supervised-unrolled/ · Version 0.16 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Ren et al. 2026, Section 2 Related Work], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a network trained on many cases turns a few angiograms into a coronary tree, where the known geometry of the views enters, and why such a network can lose a narrowing. This lecture builds on Lectures 1 to 3.*

## Introduction

Two images of a coronary artery leave most of its shape undetermined, and a method without examples has to fill the gap with a simple preference such as smoothness (see Lecture 2). A trained network fills it with experience. It has seen hundreds or thousands of coronary trees together with images of them, and it learns which tree usually belongs to such images. After the training, a new case takes seconds or less. This lecture examines what such a network does with the known geometry of the views, what its results have shown so far, and which errors its training encourages.

The geometry matters because the paths of the rays are known, at least approximately. A network could learn them from examples, but it does not have to: the operation that computes an X-ray image from a volume, the *projector*, can be built into the method. The methods of this lecture differ mainly in where they do this. The second concern is the training itself. A network becomes good at what its *loss* rewards, the number that measures its error during the training. A narrowing is a short part of a long tree, and we calculate how little it contributes to a simple loss without weights.

**Running example.** The series follows one invented narrowing in the left anterior descending artery on the front of the heart (see Lecture 1). The open channel of the artery, its lumen, is 3.0 mm wide and narrows to 1.2 mm over a length of 10 mm. Two views in directions 62 degrees apart show it. The source lies 765 mm from the centre of rotation and 990 mm from the detector. If a reconstruction shows the narrowest diameter 0.15 mm too wide, the calculated fractional flow reserve, a ratio of two pressures, can cross the usual threshold for treatment (see Lecture 1). In this lecture the question is whether a network notices the narrowing at all.

**Outline.** The background recalls supervised training and the two operations that carry the geometry. §1 explains where the training examples come from. §2 describes four places at which the geometry can enter, and §3 treats one of them, the back projection as input, with a method made for coronary arteries that move. §4 examines a comparison with and without the projector. §5 explains how an iterative algorithm becomes a network. §6 turns to networks that return curves with radii in place of a volume, and §7 calculates the share of a missed narrowing in the loss.

**To remember.** Ask two questions of every trained method: where does the geometry of the views enter, and what does the loss reward?

## Background: supervised training and the projector

**In short.** A supervised network learns from pairs of an input and a known answer. The projector computes the images of a known volume, and the back projection spreads images over a volume. Neither of them adds information. What the images leave open is decided by the examples, and with a squared error the network answers with an average of them.

Readers who train networks know the first part of this section, and readers of Lecture 2 the second. The third part combines them.

### Training on pairs

A supervised method learns a function $F_\theta$ with adjustable parameters $\theta$. Its training set consists of pairs $(y_i, x_i)$, where $y_i$ stands for the images of case $i$ and $x_i$ for the true shape. The training searches for the parameters with the smallest average loss,

$$
\min_\theta \; \frac{1}{n}\sum_{i=1}^{n} \ell\big(F_\theta(y_i),\, x_i\big),
$$

where $\ell$ compares the output with the truth. A common choice is the mean squared error, the average of the squared differences between the numbers of the output and those of the truth. The true shape is needed for every training case, but not for a new patient.

Many of the networks for images and volumes are variants of the U-Net. It reduces its input step by step to a coarse summary, enlarges the summary again, and passes fine details directly from the reducing to the enlarging half (Ronneberger et al. 2015).

**To remember.** The loss is an average over all entries of the output and over all cases. Whatever is small and rare in both contributes little to it.

### Projector and back projection

The *projector* $A$ takes a volume $x$ and returns its images: each pixel receives the sum of the attenuation along its ray, so that $y = Ax$ for ideal images. The *back projection* $A^{\mathsf T}$ takes images and returns a volume: each pixel value is spread over the voxels on its ray, and the contributions of all views are added (see Lecture 2 §6). The back projection does not undo the projection. With two views it leaves streaks, and high values also appear at false crossings, where rays of different vessels meet (see Lecture 2 §4).

Both operations need the geometry of the views, that is, the position of the source and the detector for each image. They contain no adjustable parameters, and derivatives can be passed through them. They can therefore stand anywhere inside a network, and the network around them can still be trained.

**To remember.** The projector and the back projection carry the geometry into a network. They need no training, but they need to be told how the images were taken.

### An answer where the images are silent

The image with four pixels from Lecture 2 shows what training adds. Two vessels lie on one diagonal of a field of two by two pixels, and the sums of the rows and of the columns are measured. Vessels on the other diagonal give exactly the same sums. The back projection is a uniform grey in both cases.

Suppose now that a network receives this back projection and is trained on ten cases, nine with the vessels on the first diagonal and one with the vessels on the second. The input is the same ten times, so the output has to be the same as well. With a squared error, the best output is the average of the ten true images: 0.9 on the first diagonal and 0.1 on the second. If the output is then cut at 0.5, the network always reports the first diagonal. It is right in nine cases of ten, and in the tenth it reports two vessels where there are none.

> **Calculation.** Average answer for the four pixels: Data: 9 cases with the vessels on the first diagonal (value 1 there), 1 case with the value 0 there; The mean of the squared errors is smallest at the average: (9 × 1 + 1 × 0) ÷ 10 = 0.9; On the other diagonal: (9 × 0 + 1 × 1) ÷ 10 = 0.1

The network has not measured anything. It has learned how frequent each answer is, and it gives no sign that it was undecided.

**To remember.** A network that receives the same input has to give the same output. Where the images do not decide, the output shows what was frequent among the training cases.

## 1. Training pairs

**In short.** Pairs of real angiograms and true 3D shapes hardly exist. Most trained methods therefore take vessel trees from CT scans, or invented ones, and simulate the X-ray images. The network then learns the simulator together with the anatomy. Most simulations leave out the errors of the segmentation, the uncertainty of the geometry, and the true motion of the heart.

A coronary angiogram has no true volume that belongs to it. The artery is seen for a few heartbeats, in a few projections, and its shape in space is exactly what is missing. Supervised training needs an answer nevertheless, and this section describes how it is obtained.

### Simulated images of real anatomy

The usual way reverses the measurement. A coronary CT scan shows the arteries in three dimensions. They are marked in the scan, which gives a true shape, and the projector computes the images that a C-arm would record of it. Such images are called digitally reconstructed radiographs. One paper explains the practice by the fact that images with matching 3D labels are rarely available from clinical angiography [Ren et al. 2026, Section 2 Related Work]. Another group considered it typically not feasible in a single hospital to find thousands of patients with both examinations [Iyer et al. 2023, Synthetic dataset generation].

Three methods for coronary arteries return throughout this lecture. Each solves the problem in its own way.

- **DeepCA** (2024) uses 879 right coronary trees from CT scans, 75% of them for training [Wang et al. 2024 (DeepCA), Section 4.1 Datasets].
- **PPCAR-Net** (2026, a preprint) uses 750 right and 750 left trees, 600 of each for training [Ren et al. 2026, Section 3.2 Parametric Vessel Representation and Dataset Construction, ‘Dataset and targe…] from a public collection of 1,000 CT scans.
- **The method of Iyer et al.** (2023) uses 5,000 invented trees of the right coronary artery [Iyer et al. 2023, Synthetic dataset generation] with four branches, whose shapes follow a few CT scans, and with narrowings of 20 to 90% [Iyer et al. 2023, Synthetic dataset generation] at random places.

A fourth method is the exception. 3DAngioNet (2023) uses angiograms of 414 patients [Bransby et al. 2023, Section 3.1 Dataset], with 70% of the vessel segments for training [Bransby et al. 2023, Section 3.1 Dataset]. Its reference shapes come from a commercial program that reconstructed them from the same images. §6 discusses what this means.

**To remember.** When you read that a network was trained on pairs, ask first how the second half of each pair was made. It is usually simulated or computed by other software, and rarely measured.

### Differences from real angiograms

A network cannot distinguish the anatomy from the habits of the simulator, because it sees the two only together. A difference between simulated and real images can therefore become an error on patients, and a test on images from the same simulator does not reveal it (see Lecture 3 §7). Four differences concern the methods of this lecture.

**Outlines in place of images.** DeepCA, PPCAR-Net, and the network of Iyer et al. do not read the grey values. They receive masks, images in which each pixel is marked as vessel or not, or a map computed from such a mask. The authors of DeepCA give a reason: the injected contrast agent changes the brightness from one image to the next [Wang et al. 2024 (DeepCA), Section 3.1 Data Preprocessing Block]. This removes one difference and hides another. On a patient the masks have to be produced by a program or an operator, with errors at the edges and at crossings. The simulated masks contain no such errors.

**An exact geometry.** PPCAR-Net corrects its result with the same projector that produced its input images [Ren et al. 2026, Section 3.4 Projection-Guided Refinement]. In a hospital the recorded geometry is only approximately right (see Lecture 2 §3).

**Simple motion or none.** The images of PPCAR-Net show a tree at rest. DeepCA moves the tree between the two views, but as a rigid body, whereas the heart also changes its shape (see Lecture 1 §7).

**Selected anatomy without marked disease.** For PPCAR-Net, trees were left out if their labels were unsuitable, and the authors note that this may favour cases with clearer labels [Ren et al. 2026, A.1 Dataset and Target-Construction Details]. Narrowings were not marked in its data, so that the results describe the reconstruction of a radius and not the detection of a stenosis [Ren et al. 2026, Section 5 Discussion and Conclusion].

**To remember.** Before reading a score, list what the simulation left out: errors of the masks, errors of the geometry, motion, and disease. The score says nothing about them.

## 2. Four places for the geometry

**In short.** The known geometry can be absent from a network, place image features in space, prepare the input, or take part in every step. Only in the last case is the result compared with the images again. If the features are placed along parallel lines and not along the true rays, they are wrong by several millimetres away from the centre.

Every method in this lecture receives two or a few images and returns a shape. In between, the content of flat images has to be brought into three dimensions. The rays state exactly how a pixel and a point in space belong together, and a method can use this knowledge at different places.

### Overview

Figure 1 shows the four places. They are ordered by how often the geometry is used.

**Nowhere.** The network receives the images and has to learn the relation between images and space from examples. Iyer et al. chose this deliberately, so that the exact angles of the views need not be known [Iyer et al. 2023, Introduction], since recorded angles and distances can deviate by up to 10% [Iyer et al. 2023, Introduction]. The price is that the network has to cover all shapes and all directions of view with its examples.

**In the features.** A two-dimensional network first turns each image into *features*, a list of learned numbers for each pixel. The geometry then determines which features belong to a point in space: the point is projected into each view, and the features found there are collected. A second network converts them into the output.

**In the input.** The images are back-projected first, and a three-dimensional network receives the resulting volume. DeepCA works in this way (§3).

**In every step.** The method starts from a first shape, projects it into the views, compares it with the images there, and corrects it, several times. The corrections are computed by a trained network. The refinement of PPCAR-Net belongs here (§4 and §5).

**Figure 1.** The geometry of the views can enter a network nowhere, once, or in every step. Blue boxes are trained, and orange boxes apply the known geometry without training. Only in the last row does the shape return to the images, which can then correct it. *Simplified:* methods combine these places, and one can also use the projector in the loss during the training only.

The first three places have one property in common. Once the features or the volume are computed, the network does not return to the images. Its output may disagree with the very views from which it was made, and nothing in the method would notice this. In the fourth place the disagreement is what the next step works on.

The places can be combined. 3DAngioNet collects image features for each point of a surface, and compares the projected surface with the images in the loss, during the training [Bransby et al. 2023, Section 2.3 Surface Refinement]. For a new patient this comparison is no longer made.

**To remember.** Locate the projector in a method before reading its results. If it does not act after the last network, project the output into the views yourself and compare.

### Features along the true rays

Using the geometry is of little value if it is the wrong geometry. The simplest way to give a flat feature map a depth is to copy it along parallel lines, as if all rays ran in the same direction. The rays of a C-arm spread out from one source. A copied feature is then correct in the plane through the centre of rotation, and it is misplaced in front of this plane and behind it.

The narrowing of the example lies at the centre of rotation, where the simple rule makes no error. Consider another branch of the same tree, 50 mm beside the central ray and 60 mm closer to the detector. Its rays are more spread out there. A feature that is read from the detector and copied back in parallel lands 46.4 mm from the central ray instead of 50 mm, an error of 3.6 mm. This is more than the 3.0 mm width of the artery in the example.

> **Calculation.** Misplacement of a copied feature: The point appears on the detector at 50 × 990 ÷ (765 + 60) = 60.0 mm; Copied back at the scale of the isocentre: 60.0 × 765 ÷ 990 = 46.4 mm; Difference: 50 × 60 ÷ (765 + 60) = 3.6 mm; 60 mm towards the source instead: 50 × 60 ÷ (765 − 60) = 4.3 mm, in the other direction

In general, a point at the distance $d_\perp$ from the central ray and at the depth $z$ beyond the centre of rotation is misplaced by

$$
\frac{d_\perp\, z}{\mathrm{SOD} + z},
$$

where SOD is the distance from the source to the centre of rotation, 765 mm in the example. The error grows with both distances, as Figure 2 shows.

**Figure 2.** Copying a feature along parallel lines puts it in the wrong place, except at the depth of the centre of rotation. The drawing shows the part of the beam around the centre, with the source far to the left. *Try:* move the branch to depth 0 and then towards the source, where the error changes its direction. *Simplified:* one view, a source without extension, no motion, and an exactly known geometry.

Both rules have been compared on simulated images of 20 chest scans [Kyung et al. 2023, Section 3.1 Experimental Settings], the validation set. In that study, features placed along the true rays gave a much more similar volume than features copied in parallel, 27.8 against 23.5 dB [Kyung et al. 2023, Table 2]. The unit is that of the PSNR, a measure of similarity between images (see Lecture 3 §2), and the result concerns whole chests and not vessels.

**To remember.** Estimate the misplacement for the vessel farthest from the centre, and compare it with the width of the vessel. A rule that is harmless for the narrowing at the centre can break the tree at its edge.

#### Networks queried at single points, and the time for each case (research level)

A method of the second kind need not produce a whole volume at once. DIF-Net (2023) computes features of all images once. For any point in space it then projects the point into each view, reads the features there, and estimates the attenuation at this point [Lin et al. 2023, Section 1 Introduction]. It is trained on single points of known CT scans, which saves memory. It resembles the neural fields of Lecture 5, but is trained once for all patients.

**Time.** In a test on 100 scans of the knee [Lin et al. 2023, Section 3.1 Experimental Settings] with ten simulated views, DIF-Net needed 1.6 seconds for a case, a neural field fitted to the case 738 seconds [Lin et al. 2023, Table 2]. Its training for ten views took 18 hours [Lin et al. 2023, C. Others]. If only the computing time counts, the training pays from about 88 cases on. The work of collecting the training scans is not included.

> **Calculation.** Number of cases at which training pays: Training: 18 h × 3,600 s = 64,800 s; 64,800 ÷ (738 − 1.6) = 88 cases

**Known and unknown changes of the angles.** C2RV (2024) uses a similar principle and was tested by its authors with six simulated views of the chest. If all views were turned by 10 or 20 degrees and the network was told so, the result did not change [Lin et al. 2024, Table 5]. If each angle was wrong by up to 1 degree and the network was not told, the PSNR fell by 1 dB [Lin et al. 2024, Table 5]. The authors call this robust to slight shifts [Lin et al. 2024, Section 5.2 Robustness Analysis]. For a vessel with a width of a few pixels the judgement could be different, and it was not tested.

Neither network has been tested on angiograms in the papers read. Both used six to ten views of a body part at rest, and those of DIF-Net were spread evenly over half a turn [Lin et al. 2023, Section 3.1 Experimental Settings]. A coronary artery is seen in two or a few views that an operator chose, while it moves.

**To remember.** Ask whether a network was trained for fixed angles, for changing known angles, or for angles with errors. The three are different abilities, and coronary views need all of them.

## 3. Back projection as input

**In short.** If the images are back-projected first, the network receives a volume with the true vessels, streaks, and false crossings, and learns to remove what is false. DeepCA uses this for two coronary views taken at different moments and also learns to compensate for motion. Its 3D scores were computed on simulated trees after an alignment with the truth. On eight patients it could be judged only in two-dimensional images.

The third place is the most common one among the methods that return a volume. It divides the work clearly: the geometry does what can be calculated, and the network does what has to be learned.

### The task that remains for the network

For a network it is easier to repair a volume than to invent one. After the back projection, the true vessel already lies in the right place, together with much that is false. The errors have a pattern, because streaks follow the rays, and false crossings appear where two streaks meet. An early example in tomography applied a filtered back projection and trained a network to turn its result into the true image [Jin et al. 2016, III Proposed Method: FBPConvNet], with 50 views or more [Jin et al. 2016, IV-A Data Preparation] of a slice.

Two views are a much harder case. With 50 views a streak is weak compared with the structure that caused it. With two views the smear of a vessel is as strong as half the vessel itself, and a false crossing looks exactly like a true one. In the example with four pixels, the back projection was the same for both possible images. The network then has to use other signs, such as the widths of the vessels, their connection, and the usual shape of a coronary tree.

**To remember.** A back projection saves the network from learning the geometry. It does not restore what two views have lost, and that part of the output comes from the training cases.

### Two views at different moments

Most machines record coronary views one after the other. Between them the heart beats and the patient breathes, so that the smears of the same vessel no longer cross exactly where they should. **DeepCA** was developed for this situation (Wang et al. 2024 (DeepCA)).

The training pairs contain the difficulty from the start. Before the second image is simulated, the tree is rotated by up to 10 degrees about each of two axes and shifted by up to 8 mm in each of two directions [Wang et al. 2024 (DeepCA), Section 7.1 Projection Geometry]. The true answer remains the tree of the first image. Both images are reduced to masks, back-projected, and added to a single volume [Wang et al. 2024 (DeepCA), Section 3.1 Data Preprocessing Block]. A voxel of this volume holds the value 2 if both views saw a vessel along its rays, 1 for one view, and 0 for none. A three-dimensional U-Net, extended by further layers, learns to produce the tree. A second network, the *critic*, compares its outputs with true trees during the training and pushes them towards a similar appearance.

The results need three careful readings.

**Three-dimensional scores, simulated trees.** DeepCA reports an overlap of 64% with a tolerance of 1 mm [Wang et al. 2024 (DeepCA), Table 1] on its test trees, 10% of the 879 trees [Wang et al. 2024 (DeepCA), Section 4.1 Datasets]. The measure counts a point as correct if the other tree passes within 1 mm, and with a tolerance of zero it is the Dice score (see Lecture 3 §1). Before the comparison, the true tree was moved and rotated until it fitted the prediction [Wang et al. 2024 (DeepCA), Section 4.3 Metrics]. An error of the position of the whole tree is thus removed before it is measured. This is a reasonable choice if only the shape matters, but the score describes the shape alone.

**Two-dimensional scores, eight patients.** For eight patients with suspected coronary disease [Wang et al. 2024 (DeepCA), Section 4.1 Datasets] no true shape was available. The reconstruction was therefore projected and compared with the images. In the first view, to which the tree belongs, the Dice score was 83% [Wang et al. 2024 (DeepCA), Table 1]. In the second view the overlap was 46%, even with a tolerance of 1 mm [Wang et al. 2024 (DeepCA), Table 1] and after an alignment of the image with the projection [Wang et al. 2024 (DeepCA), Section 4.3 Metrics]. The gap contains the part of the motion between the views that a rigid alignment of the image does not remove, as well as the errors of the reconstruction. The two measures also differ, so their values cannot be subtracted.

**An additional view, two patients.** For two of the eight patients [Wang et al. 2024 (DeepCA), Section 4.1 Datasets] a third view existed that the network had not received. The overlap there was 59%, again with a tolerance of 1 mm [Wang et al. 2024 (DeepCA), Table 1] and after an alignment. Such a test is more informative than the two others, since the network had not received the view. With two patients it is an illustration and not a result.

The authors see a strength in the ability of the model to recover missing vessels [Wang et al. 2024 (DeepCA), Section 5.2 Analysis on 2D Clinical ICA Dataset]. The same ability can add a branch that the patient does not have. If a branch is not visible in the two images, they cannot show whether it was recovered or invented.

**To remember.** Read what was aligned before a score was computed. After a rigid alignment, a good score says that the shape fits, and not that it lies in the right place.

### Refinement against the images

A network of the third kind does not look back at the images, but this step can be added. Cafaro et al. (2024) did so for arteries of the brain, in a simulation with two simultaneous views. The output of the network becomes the start of an iteration, which adjusts the volume so that it matches the images and remains connected [Cafaro et al. 2024, Section 2.2 Refinement of 3D Vasculature with MAP Estimate]. This is the iteration of Lecture 2 with a better first volume. On 70 test cases the network alone reached a Dice score of 0.77, and the refinement raised it to 0.80 [Cafaro et al. 2024, Section 3.3 Results and Discussion]. The same iteration without the network, with the same preference for connected vessels, ended at 0.29 [Cafaro et al. 2024, Section 3.3 Results and Discussion]. Here the network supplied most of the result, and the return to the images a small correction.

The step carries over to coronary arteries in principle. It assumes that both images show the same shape, however. If the heart has moved between them, an iteration that enforces agreement with both images distorts the tree. DeepCA avoids this conflict by not returning to the images at all.

**To remember.** A refinement against the images is useful if the views agree with each other. Test the result on a view that neither the network nor the refinement has used, because agreement with the views that were used can be forced.

## 4. Worth of the projector

**In short.** One study compared three uses of the same two simulated images. Without the projector the Dice score of the right coronary tree was 19%. Fitting the tree to the images raised it to 41%, and a trained refinement with the projector to 67%. For the left tree all three values were lower. The study is a preprint, its images were simulated and without motion, and the authors tested their own method. It does not show that the projector has to act in every step, because methods that use it once reached similar scores.

It is plausible that known geometry helps. How much it helps is an empirical question, and an answer requires methods that differ in this point and in as little else as possible. For trained networks that return one tree, we found one such comparison for coronary arteries in the papers read, in the study of PPCAR-Net (Ren et al. 2026). Lecture 7 §5 shows a similar comparison for a generative method.

### A comparison in one study

PPCAR-Net describes a tree by curves with radii, not by voxels (§6). It works in two stages. A first network predicts a complete tree from the masks. It is told the directions of the views as numbers, but the projector does not act. A second stage then corrects this tree with the projector. The authors replaced or removed the second stage and kept the first prediction the same, for 75 right and 75 left test trees and two views.

| Use of the two images                             |               Dice, right tree |                Dice, left tree |             clDice, right tree | Chamfer distance of the centrelines, right tree |                        Time after the first prediction |
|:--------------------------------------------------|-------------------------------:|-------------------------------:|-------------------------------:|------------------------------------------------:|-------------------------------------------------------:|
| First prediction, without the projector           | 19% [Ren et al. 2026, Table 4] | 15% [Ren et al. 2026, Table 4] | 20% [Ren et al. 2026, Table 4] |               9.7 mm [Ren et al. 2026, Table 4] |                                                        |
| Tree fitted to the two images, with the projector | 41% [Ren et al. 2026, Table 4] | 29% [Ren et al. 2026, Table 4] | 50% [Ren et al. 2026, Table 4] |               6.7 mm [Ren et al. 2026, Table 4] |   11 s [Ren et al. 2026, Section 4.3 Ablation Studies] |
| Trained refinement, with the projector            | 67% [Ren et al. 2026, Table 4] | 49% [Ren et al. 2026, Table 4] | 81% [Ren et al. 2026, Table 4] |               3.2 mm [Ren et al. 2026, Table 4] | 0.06 s [Ren et al. 2026, Section 4.3 Ablation Studies] |

Dice measures the overlap of the volumes, and clDice the agreement of the centrelines (see Lecture 3 §4). The Chamfer distance, as this paper defines it [Ren et al. 2026, A.3 Implementation Details and Ablation Studies, ‘A.3.2 Evaluation Implementation Details’], adds two averages, the distance from the predicted to the true centreline and the distance in the opposite direction. A value of 3.2 mm thus means about 1.6 mm if the two directions are averaged.

The three rows can be read as two steps. From the first to the second, nothing new is learned. The centrelines of the predicted tree are moved until their projection agrees better with the masks, while the predicted radii stay as they are [Ren et al. 2026, A.2 Model Details, Training, and Evaluation Protocols, ‘A.2.6 Direct Per-Scene B-spline O…]. This use of the images raises the Dice score by 22 points for the right tree and by 14 for the left. It stops there because two masks do not determine the tree, and a fit can end in shapes that agree with the masks and are anatomically implausible [Ren et al. 2026, Section 4.3 Ablation Studies]. From the second to the third row the projector remains, and the rule of correction is now learned from trees with a known shape. This adds a further 26 and 21 points, so both steps were large. The third row contains two trained networks, one for the course of the vessels and one for the radii. Nearly the whole gain comes from the first, which leaves the radii as they are. For the right tree it alone reached 66% [Ren et al. 2026, Table 4]. The numbers do not divide the gain between geometry and experience, because the direct fit already starts from a trained prediction, and the trained refinement also uses the projector.

> **Calculation.** Gains in the comparison, in points of Dice: Right tree: 41.02 − 19.47 = 21.6, then 66.92 − 41.02 = 25.9; Left tree: 28.75 − 14.92 = 13.8, then 49.45 − 28.75 = 20.7; Time after the first prediction: 11 s ÷ 0.061 s = 180

A second observation supports the value of the projector. The authors also gave the method four images. The refined Dice score of the right tree rose from 67 to 73% [Ren et al. 2026, Table 2], but that of the first prediction only from 19 to 21% [Ren et al. 2026, Table 2]. For the left tree the first prediction did not improve at all, with 15% for two views [Ren et al. 2026, Table 3] and 15% for four [Ren et al. 2026, Table 3]. A method that could use the images well should profit from two more of them. This suggests that the first network relied mainly on the usual shape of a tree.

**To remember.** Test whether a network uses its images by giving it more of them. If the score hardly changes, suspect that the output comes mainly from the training cases.

### Limits of the comparison

The table answers a narrow question, and four conditions belong to it.

- **Simulated and at rest.** All images were computed from CT trees, without motion between the views, and the masks contained no errors. The projector of the refinement was the one that had produced the images. This is the most favourable case for a method that relies on the geometry.
- **One group, one preprint.** The authors tested their own method, and the comparison served to justify its parts.
- **More than one difference.** The trained refinement consists of two additional networks, each with its own training. The step from 41 to 67% therefore shows the value of learned corrections with the projector, and not of the projector alone.
- **It depends on the form of the output.** When the same two stages predicted every point of the centrelines in place of a smooth curve, the refinement raised the Dice score of the right tree only from 10% [Ren et al. 2026, Table 7] to 22% [Ren et al. 2026, Table 7] (§6). The projector did not rescue an unsuitable output.

The study also does not show that the geometry has to act in every step. The authors trained and tested two methods that use the geometry only once on the same trees. DeepCA back-projects the images, and AutoCAR image features [Ren et al. 2026, Section 2 Related Work]. For the right tree, DeepCA reached 63% [Ren et al. 2026, Table 2] and AutoCAR 69% [Ren et al. 2026, Table 2], close to the 67% of PPCAR-Net. For the left tree, DeepCA had 57% [Ren et al. 2026, Table 3] and was ahead of PPCAR-Net with 49%, whereas AutoCAR had 47% [Ren et al. 2026, Table 3]. In the number of separate pieces PPCAR-Net was better on both sides. Its trees consisted of about one piece [Ren et al. 2026, Section 4.2 RCA and LCA Reconstruction], whereas those of the two others had three to four on the right side [Ren et al. 2026, Table 2] and about ten on the left. These are reruns by a competitor, who also wrote missing parts of the program of AutoCAR anew [Ren et al. 2026, A.3 Implementation Details and Ablation Studies, ‘A.3.3 Comparison-Method Adaptation, Eva…], and Lecture 3 §8 explains why such values differ from those of the original papers.

**To remember.** A gain within one method shows what its part contributes there. It does not rank methods. For a ranking, compare several measures, and both the right and the left tree.

## 5. Unrolled iterations

**In short.** An iterative reconstruction repeats one step: project, compare, and correct. Unrolling fixes the number of steps and replaces the hand-made parts of the correction by small trained networks, while the projector stays as it is. The refinement of PPCAR-Net applies the idea to coronary trees with two views. For images and volumes, the evidence in the papers read comes from tomography with 30 views or more.

The fourth place of §2 needs a procedure in which geometry and network alternate. It can be obtained from an algorithm that already exists.

### From an iteration to a network

The iteration of Lecture 2 improves a volume $x$ by one rule. It projects the volume, subtracts the result from the measured images $y$, and spreads the difference back:

$$
x_{k+1} = x_k + \lambda\, A^{\mathsf T}\,(y - A x_k),
$$

with a step size $\lambda$. A preference for certain volumes can be added as a second correction in each step. Both the step size and the preference are chosen by hand, and hundreds of steps may be needed.

*Unrolling* starts from the observation that a fixed number of such steps, written one after the other, is a network [Monga et al. 2019, Figure 1]. Each step is one group of layers. One can therefore replace the parts that were chosen by hand with small networks, and train all steps together on pairs of images and true volumes. The result is called an unrolled reconstruction. It has three properties.

- **The number of steps is fixed and small,** for example ten. The time for each case is known in advance.
- **The projector is not trained.** It connects the steps, and every step receives the present disagreement with the images.
- **The correction is learned.** A step size and a preference for smoothness are replaced by whatever correction reduced the loss on the training cases.

The method resembles the iteration but does not behave like it. The training rewards only the last step, so the earlier ones need not be good reconstructions. In one unrolled network for tomography the intermediate results stayed poor until the eighth of ten steps [Adler and Öktem 2017, VI Discussion]. It cannot be stopped early like an iteration.

Compared with a network that only repairs a back projection, an unrolled network can use what the first back projection lost, since it returns to the images. The evidence that this improves the result comes from slices in computed tomography. The authors of the learned primal-dual method compared the two approaches with simulated data. Their network was closer to the true images than a U-Net behind a filtered back projection, with a PSNR of 44.1 against 41.9 dB [Adler and Öktem 2017, Table in V Results] for abdominal slices of a single test patient [Adler and Öktem 2017, IV-A Test cases, ‘Human phantoms’] seen from 1,000 directions [Adler and Öktem 2017, IV-A Test cases, ‘Human phantoms’], and 38.3 dB [Adler and Öktem 2017, Table in V Results] against 29.2 dB [Adler and Öktem 2017, Table in V Results] for a single artificial test image [Adler and Öktem 2017, IV-A Test cases, ‘Human phantoms’] of simple shapes seen from 30 directions [Adler and Öktem 2017, IV-A Test cases, ‘Ellipse phantoms’]. In the second case another network behind the back projection was better than the U-Net and reached 32.4 dB [Adler and Öktem 2017, Table in V Results]. Whether the advantage remains with two views was not tested.

**To remember.** Unrolling keeps the known part of an algorithm and trains the chosen part. Ask how many views its evidence used, because an advantage at 30 views does not show one at two.

### Refinement steps for a coronary tree

The refinement of PPCAR-Net is an unrolled method with two views, and its unknown is a set of curves and not a volume. Each step projects the present centrelines and radii into the views and collects the image features around the projected points [Ren et al. 2026, Section 3.4 Projection-Guided Refinement]. A network then computes a correction of the curve. The corrected curve is projected again, and the next step begins. Four steps correct the course [Ren et al. 2026, Section 3.4 Projection-Guided Refinement] of the vessels, and three further ones the radii [Ren et al. 2026, Section 3.4 Projection-Guided Refinement].

One difference from the classical iteration matters. The difference between projection and image is not spread back over a volume by a fixed rule. In the steps for the course, the network receives the mask and image features from the neighbourhood of the projected curve and derives the correction from them. In the steps for the radii, the present vessel is projected as well, and the network receives the observed mask, the projected one, and their difference across the vessel [Ren et al. 2026, A.2 Model Details, Training, and Evaluation Protocols, ‘Dense-radius refinement’]. The projector determines where the method looks and what it compares, and the network decides how large the correction is.

For the narrowing of the example, the second part is the relevant one. The four steps for the course hold the radii fixed, so after the first prediction only the three steps for the radii can narrow the vessel. They can do so if the narrowing is visible in at least one of the two masks. According to the authors, such a method cannot reliably identify a narrowing that overlap or foreshortening hides in every view [Ren et al. 2026, Section 5 Discussion and Conclusion].

The steps for the radii raised the Dice score of the right tree only from 66 [Ren et al. 2026, Table 4] to 67%. This score therefore hardly shows whether they succeed at a narrowing.

**To remember.** In an unrolled method, find the step that can change the quantity you need. If the diameter is corrected in separate steps, its error has to be reported separately as well.

#### The learned primal-dual method (research level)

The best-known unrolled network in tomography starts from an algorithm for problems of the form

$$
\min_x \; F(Ax) + G(x),
$$

in which $F$ measures the disagreement with the images and $G$ expresses a preference. The primal-dual hybrid gradient method, the Chambolle-Pock algorithm [Adler and Öktem 2017, III-A Primal-Dual optimization schemes], treats the two parts separately. Besides the volume $x$ it keeps a second variable $h$ of the size of the images, which accumulates the disagreement. One iteration is

$$
\begin{aligned} h_{k+1} &= \operatorname{prox}_{\sigma F^*}\!\big(h_k + \sigma A \bar x_k\big),\\ x_{k+1} &= \operatorname{prox}_{\tau G}\!\big(x_k - \tau A^{\mathsf T} h_{k+1}\big),\\ \bar x_{k+1} &= x_{k+1} + \omega\,(x_{k+1} - x_k). \end{aligned}
$$

Here $\sigma$ and $\tau$ are step sizes, $F^*$ is the convex conjugate of $F$, and $\bar x_k$ is a slightly extrapolated volume with the factor $\omega$. A proximal operator $\operatorname{prox}_{\tau G}(v)$ returns the point that balances a small value of $G$ against a small distance from $v$. The first line works on images, the second on the volume, and the projector and the back projection connect them.

The learned method replaces the two proximal operators by convolutional networks [Adler and Öktem 2017, Abstract]. This alone gave results comparable to traditional methods and no advance over other trained networks [Adler and Öktem 2017, III-B Learned primal dual hybrid gradient]. The final version also learns how the old variable, the result of the projector, and the images are combined:

$$
h_{k+1} = h_k + D_{\theta_k}\big(h_k,\, A x_k^{(2)},\, y\big), \qquad x_{k+1} = x_k + P_{\theta_k}\big(x_k,\, A^{\mathsf T} h_{k+1}^{(1)}\big).
$$

$D_{\theta_k}$ and $P_{\theta_k}$ are small networks with separate parameters for each step. Both variables have several channels, which serve as a memory between the steps [Adler and Öktem 2017, III-C Learned Primal-Dual], and the numbers in brackets name the channel that is passed on. Nothing about $A$ is learned. With ten steps and about 240,000 parameters [Adler and Öktem 2017, IV-B Implementation, ‘IV-B 1 Deep neural network and training details’] the network is small.

**To remember.** Replacing only the proximal operators was not enough in this study. The improvement came when the network could also decide how to use the outputs of the projector.

#### Memory of an unrolled network (research level)

Training a network requires the intermediate results of all its layers, from which the gradient is computed backwards. For volumes this becomes the limit. A paper on cone-beam CT gives the size for one layer with 96 channels on a volume of 256³ voxels as 12 GB [Moriakov et al. 2022, Section 1 Introduction], which equals 12 GiB in our calculation.

With two wide layers on the volume and two on the images in each step, one step needs 24.2 GiB for two views. For 720 views it is 91.5 GiB. Few views reduce the need less than one would expect, because almost all of the remaining memory belongs to the volume. Eight steps would still take 194 GiB.

> **Calculation.** Memory of one iteration: One layer on the volume: 256³ × 96 channels × 4 bytes × 2 (value and gradient) = 12 GiB; One layer on two views: 2 × 256² × 96 × 4 × 2 bytes = 0.09 GiB, on 720 views 33.8 GiB; Two views: 2 × 12 + 2 × 0.09 = 24.2 GiB, of which the volume is 99%; 720 views: 2 × 12 + 2 × 33.75 = 91.5 GiB; Eight iterations with two views: 8 × 24.19 = 194 GiB

*Reversible blocks* avoid the storage. The channels are divided into two halves $x_1$ and $x_2$, and the block computes

$$
y_1 = x_1 + F(x_2), \qquad y_2 = x_2 + G(y_1).
$$

The input can be recovered from the output, as $x_2 = y_2 - G(y_1)$ and $x_1 = y_1 - F(x_2)$, for any networks $F$ and $G$ (Gomez et al. 2017). The intermediate results are recomputed during the backward pass instead of being stored, and the memory for them no longer depends on the depth [Gomez et al. 2017, Abstract]. The price is additional computing time. With such blocks, and with the volume processed in smaller pieces, an unrolled network for cone-beam CT was designed to be trained on a graphics card with 24 GB [Moriakov et al. 2022, Section 1 Introduction], for 400 and 720 views [Moriakov et al. 2022, Section 2.2 Data].

A tree described by curves avoids the problem in another way. Its few thousand numbers need hardly any memory compared with a volume.

**To remember.** With two views, the volume and not the images determines the memory of an unrolled network. Reduce the grid, use reversible blocks, or choose an output that is not a volume.

## 6. Trees as curves with radii

**In short.** A volume of voxels can contain gaps and is too coarse for an error of 0.15 mm. A tree can instead be described by the centreline of each branch and a radius at each point. Such an output is small, each branch is connected by construction, and the radius is predicted directly. None of this makes the radius correct. A related method was trained on real angiograms, but its reference was a commercial program that used the same images.

The networks of §3 return a volume, because this is the natural partner of a back projection. A clinical question asks for something else: the course of a vessel and its diameter. This section compares the two forms of the output.

### Limits of a voxel grid

A volume treats a coronary tree as a set of marked cells. Three consequences follow.

First, most cells are empty, and the vessel is a small minority. Second, nothing in a grid requires that the marked cells touch each other. A gap in a thin branch costs few voxels and therefore little in the usual scores, but it interrupts the vessel, and a later program that extracts the centrelines may fail to close it [Ren et al. 2026, Section 4.4 Qualitative Reconstruction and Transfer to Real X-ray Angiography].

Third, the grid limits the diameter. DeepCA uses 128 voxels in each direction [Wang et al. 2024 (DeepCA), Section 4.1 Datasets] for a field of 90 to 105 mm [Wang et al. 2024 (DeepCA), Table 3], so one voxel is 0.7 to 0.8 mm wide. The narrowing of the example has a width of about one and a half voxels. An error of 0.15 mm is a fifth of a voxel and cannot be expressed by cells that are either full or empty. For a finer grid the memory grows with the third power of the resolution.

> **Calculation.** Size of a voxel in DeepCA: 90 mm ÷ 128 voxels = 0.70 mm, 105 mm ÷ 128 voxels = 0.82 mm; The narrowing: 1.2 ÷ 0.82 = 1.5 to 1.2 ÷ 0.70 = 1.7 voxels

**To remember.** Compare the size of a voxel with the error that matters. If the voxel is larger, the output can show the course of a vessel, but it does not support a diameter.

### Centrelines with radii

Iyer et al. let their network return the tree itself. For each branch and each point of its centreline there are four numbers [Iyer et al. 2023, Multi-stage neural network design], the position $x, y, z$ and the radius $r$. If the cross-sections are taken as round, these numbers define the surface of the vessel. The output for a tree of four branches with 200 points each has 3,200 numbers, compared with 2 million voxels in the grid above.

PPCAR-Net adopts this form and changes the centreline. Neighbouring points of an artery cannot jump, and a network that predicts 200 separate points for each branch does not know this. The method therefore predicts 20 control points of a smooth curve [Ren et al. 2026, Section 3.2 Parametric Vessel Representation and Dataset Construction, ‘Dataset and targe…], a B-spline. Each control point bends the curve in its neighbourhood only, and the curve is smooth and in one piece whatever the network predicts. A branch needs 60 numbers for its course instead of 600. Little is lost: fitted to the true centrelines, the curve deviates by 0.16 mm on average [Ren et al. 2026, A.2 Model Details, Training, and Evaluation Protocols, ‘A.2.1 B-spline Representation and…]. In the comparison of §4 this change of the output was worth about as much as the whole refinement. For the right tree, the refined Dice score was 67% with the smooth curve and 22% with separate points.

> **Calculation.** Numbers for one branch: Dense: 200 points × 3 coordinates = 600; Spline: 20 control points × 3 coordinates = 60, and 200 radii

The radii are deliberately not smoothed in this way [Ren et al. 2026, Section 3.2 Parametric Vessel Representation and Dataset Construction]. A curve with 20 control points would flatten a short narrowing. The form of the output thus contains two assumptions: the course of an artery is smooth, and its radius need not be.

The connection of the tree now follows from the form of the output. Within a branch it is guaranteed, and between branches the training encourages it. This is a property of the description and no evidence about the patient. A network with such an output draws a connected vessel even where the images show none, and it may bridge an artery that is really blocked.

**To remember.** Choose the form of the output by the question. Curves with radii suit a diameter and a pressure calculation. Do not count the connection of such a tree as a success of the network, because the form guarantees it within each branch.

### A mesh trained on real angiograms

**3DAngioNet** describes a single segment of an artery by a mesh, a surface of connected points (Bransby et al. 2023). An expert marks the beginning and the end of the segment [Bransby et al. 2023, Section 2.1 System Overview] in both images. A network finds the outline of the segment in each image, the centrelines are triangulated as in Lecture 2, and a tube is laid around the result. A second network then shifts the points of the tube, using the image features at their projections.

Among the methods of this lecture it is the only one trained and tested on real angiograms. The data set contains 489 segments [Bransby et al. 2023, Section 3.1 Dataset] with narrowings between 30 and 90%, and 15% of them formed the test set [Bransby et al. 2023, Section 3.1 Dataset]. The reference shape for each segment was made with a commercial program from two views, and corrected by two cardiologists [Bransby et al. 2023, Section 3.1 Dataset]. The paper calls it ground truth, but it is another reconstruction from the same kind of data. If two views mislead the program, for example at an oval lumen, the network learns the same error, and the test counts it as correct.

With this reservation, the mean absolute error of the mesh was 0.35 mm [Bransby et al. 2023, Table 1]. The authors also tested the tube without the second network. Its error was 0.37 mm [Bransby et al. 2023, Table 1], so that the trained shift of the points improved the mean by 0.02 mm. The largest deviation fell more clearly, from 1.9 to 1.2 mm. Most of the agreement was therefore reached by outlines and triangulation. The paper does not state an error of the narrowest diameter. It is also not clear whether 0.35 mm contains errors of the position, because the points of both surfaces were moved, rotated, and scaled to a common range [Bransby et al. 2023, Section 3.1 Dataset] before the training. The main gain is time, about 5 seconds against an estimated 4 minutes [Bransby et al. 2023, Section 3.3 Comparison to Current Methods] with the program.

**To remember.** Agreement with a program is not accuracy. A network trained on the output of other software can replace the work of its user, but this comparison cannot show that it measures the artery better.

## 7. A missed narrowing in the loss

**In short.** We calculate which share of the training loss a missed narrowing contributes. In a loss that adds all squared errors without weights, it is about 0.3%, so the training hardly notices the narrowing. If the errors of the radii are multiplied by a factor that makes them as large in total as those of the centrelines, it is 22%, and in a loss for the radii of the affected branch alone 78%. The calculation takes the errors published for one network as root mean squares. Read as means of squares, as the tables of the paper call them, they give 0.7, 6, and 36%. Weights can therefore give the narrowing a much larger share, but in an experiment on invented vessels a network with a weighted loss still missed it. Three networks trained on invented trees had nearly the same average error of the radius, but differed by a factor of three at the narrowing.

A network with the right form of output can still return a healthy vessel. This section examines the reason in the training itself. It calculates the share of the narrowing in the loss, varies the assumptions, and compares the result with experiments. A second cause, the average answer from the background, comes at the end.

### Share of the loss

The network describes a tree as in §6, by four branches with 200 points each and four numbers for each point. The loss is the sum of the squared errors of all numbers, and no error has a larger weight than another. This is the simplest choice, and the next part shows what weights change. To find the share of the narrowing, we need its number of points and the errors of everything else.

The invented tree of Lecture 3 has 160 mm of vessel in all. Here we use another one, with four branches of 100 mm, because it follows the output format of Iyer et al. The length is our assumption. With 200 points on each branch, neighbouring points are 0.5 mm apart. The narrowing of 10 mm then covers 20 of the 800 points of the tree. As in Lecture 1, the lumen is 1.2 mm wide over the whole 10 mm. The network misses it completely and returns the healthy radius of 1.5 mm instead of 0.6 mm.

> **Calculation.** Points on the narrowing: Assumed length of a branch 100 mm: 100 ÷ 200 = 0.5 mm for each point; 10 mm ÷ 0.5 mm = 20 points, or 20 of 800 in the tree

For all other errors we take the values that Iyer et al. measured with their network on 500 invented trees [Iyer et al. 2023, Reconstruction of coronary trees], a validation set that also served to tune the network: 2.57 mm for the points of the centreline [Iyer et al. 2023, Reconstruction of coronary trees] and 0.16 mm for the radius [Iyer et al. 2023, Reconstruction of coronary trees]. We read both as the root mean square of the error of a point, as the text of the paper calls them. Its tables call the same values mean squared errors [Iyer et al. 2023, Effect of multi-stage network backbone], and the next part shows what this would change.

The missed narrowing then contributes 0.3% to the loss. Finding it would improve the loss as much as reducing the average error of the centreline from 2.570 to 2.566 mm. For the training, the two are of equal value. For the question of the example, whether the artery is narrowed, only the first matters.

> **Calculation.** Share of the missed narrowing in the squared error: Centrelines: 800 points × 2.57² = 5,284 mm²; Radii of the healthy points: 780 × 0.16² = 20 mm²; Narrowing: 20 × (1.5 − 0.6)² = 20 × 0.81 = 16.2 mm²; Sum: 5,320 mm²; Share: 16.2 ÷ 5,320 = 0.3%

> **Calculation.** An equally large gain at the centrelines: 800 × 2.57² − 16.2 = 5,268 mm²; √(5,268 ÷ 800) = 2.566 mm

The share becomes larger when the narrowing competes with fewer other errors. In a loss that contains only the radii of all branches, it is 45%, and in a loss for the radii of its own branch alone it is 78%. The network and its mistake are the same in all three cases. Only the errors with which the mistake is compared differ. A larger share takes effect only if the radii are trained by themselves or receive a larger weight. If the errors of radii and centrelines are added without weights, and the same parameters of the network produce both, the narrowing remains a small part of what the training reacts to. Figure 3 shows the three shares and lets the error of the centrelines vary.

> **Calculation.** Share in the radius terms: All branches: 16.2 ÷ (20.0 + 16.2) = 45%; Own branch: 180 × 0.16² = 4.6 mm² for the healthy points, 16.2 ÷ (4.6 + 16.2) = 78%

**Figure 3.** The same missed narrowing is a tiny part of the unweighted loss for the whole output and the largest part of the loss for the radii of its own branch. The upper drawing shows the true lumen and the healthy one that the network returned. *Try:* reduce the error of the centrelines and watch the first bar only, since the two others do not depend on it. *Simplified:* branches of 100 mm, a narrowing of constant width, equal errors at all healthy points, and the published errors read as root mean squares.

**To remember.** Calculate the share of the finding in the loss before training. If it is below a few per cent, train the radii separately or give them a larger weight, because an unweighted loss gives the training little reason to learn the narrowing. Check the result at narrowings nevertheless, since a larger share does not guarantee success.

### Dependence on the assumptions

The numbers depend on the assumptions, and it helps to know in which way. The contribution of the narrowing is

$$
K\,(r_0 - r_1)^2,
$$

with $K$ points on the narrowing, the healthy radius $r_0$, and the narrow radius $r_1$. It is proportional to the length of the narrowing and grows with the square of its depth. While the centrelines dominate the loss, the share also falls with the square of their error.

**Weights.** This assumption changes the result strongly. Suppose that the errors of the radii are multiplied by a factor that makes their sum as large as that of the centrelines. The missed narrowing then makes up 22% of the loss instead of 0.3%.

> **Calculation.** Share with equal weight for both terms: Radii with the narrowing: 20.0 + 16.2 = 36.2 mm², multiplied by 5,284 ÷ 36.2 = 146; The narrowing is 45% of the radius term, and this term is half of the loss: 45% ÷ 2 = 22%

**The meaning of 2.57 mm.** In the calculation we read it as a root mean square. If it were a mean of squares, as the tables of the paper say, the share would be 0.8%. If it were the error of each single coordinate, and not of the point, it would be 0.1%. For a tree with a narrowing and an unweighted loss, all assumptions of this part give a share between 0.1 and 0.8%, except for a smaller error of the centrelines.

> **Calculation.** Share for other readings of the centreline error: Mean of squares: 800 × 2.57 = 2,056 mm², 16.2 ÷ 2,092 = 0.8%; Each coordinate: 3 × 5,284 = 15,852 mm², 16.2 ÷ 15,888 = 0.1%

**The radius error and the length of the branch.** The 78% depends on the error of the healthy radii. It becomes 93% at 0.08 mm and 50% at 0.3 mm. The tables of the paper call the 0.16 a mean of squares too. If both errors were means of squares, the healthy radii would be wrong by 0.4 mm, and the three shares would be 0.7, 11, and 36%. With equally large terms for radii and centrelines, the narrowing would then make up 6% of the loss instead of 22%. If the branches were 200 mm long, only 10 points would lie on the narrowing, and the three shares would be 0.2, 29, and 62%.

> **Calculation.** Share if both errors are means of squares: Radius error: √0.16 = 0.4 mm; Centrelines: 800 × 2.57 = 2,056 mm², healthy radii: 780 × 0.16 = 124.8 mm²; Whole output: 16.2 ÷ (2,056 + 124.8 + 16.2) = 0.7%; All radii: 16.2 ÷ (124.8 + 16.2) = 11%; Own branch: 16.2 ÷ (180 × 0.16 + 16.2) = 36%; Equal weights: 11.5% ÷ 2 = 6%

> **Calculation.** Other radius errors and a longer branch: 0.08 mm: 180 × 0.08² = 1.15 mm², 16.2 ÷ 17.4 = 93%; 0.3 mm: 180 × 0.3² = 16.2 mm², 16.2 ÷ 32.4 = 50%; 200 mm: 10 points, 10 × 0.81 = 8.1 mm²; Whole output: 8.1 ÷ 5,312 = 0.2%, all radii: 8.1 ÷ (790 × 0.16² + 8.1) = 29%, own branch: 8.1 ÷ (190 × 0.16² + 8.1) = 62%

**A better centreline.** The error of 2.57 mm belongs to a network for whole trees. For single vessels the same group reported 0.83 mm [Iyer et al. 2023, Multi-stage versus single-stage reconstruction performance]. With this value the share rises to 2.8%. It would be 7% at an error of 0.5 mm, and 24% at 0.2 mm. The narrowing is thus hidden by errors elsewhere, and a network that has solved everything else would eventually attend to it.

> **Calculation.** Share for other centreline errors: 0.83 mm: 800 × 0.83² = 551 mm², share 16.2 ÷ 587 = 2.8%; 0.5 mm: 800 × 0.5² = 200 mm², share 16.2 ÷ 236 = 6.9%; 0.2 mm: 800 × 0.2² = 32 mm², share 16.2 ÷ 68 = 24%

**A narrowing that tapers.** Real narrowings begin and end gradually. If the radius falls and rises like a cosine over the 10 mm, all shares become smaller: 0.1% of the whole output, 23% of all radii, and 57% of the radii of its own branch.

> **Calculation.** A narrowing that tapers: Assumed: the radius falls and rises again like a cosine over the 10 mm, so the mean squared deviation is 3/8 of the largest one; 16.2 × 3 ÷ 8 = 6.1 mm²; Whole output 0.1%, all radii 23%, own branch 57%

**Healthy cases.** The calculation concerns a tree with a narrowing. If only a part of the training trees has one, the share in the average over all cases falls in proportion.

**To remember.** Calculate the share with the weights of the paper. Without weights the narrowing is below 1% of the loss for every assumption tested here, as long as the centrelines are wrong by at least 1.6 mm. If a weight makes the terms for the radii and the centrelines equally large, it is about a fifth for the tree when the errors of the paper are read as root mean squares, and about 6% when they are read as means of squares.

### Evidence from trained networks

Iyer et al. met the problem in practice. They compared two ways of training, and tested both on 150 geometries made from 10 single invented vessels [Iyer et al. 2023, Multi-stage versus single-stage reconstruction performance]. One network learned all four numbers together. In the other, the centreline and the radius were learned in two separate stages, each with its own loss. At the narrowing the error was 0.93 mm for the first and 0.12 mm for the second [Iyer et al. 2023, Multi-stage versus single-stage reconstruction performance]. The first network failed to detect the narrowing at every degree [Iyer et al. 2023, Multi-stage versus single-stage reconstruction performance]. The authors name the small number of narrow points as the likely reason: the narrow radii are less than 2% of the numbers of a vessel [Iyer et al. 2023, Considerations of neural network design].

The calculation does not explain this result alone. The authors had already weighted the terms for the centreline and for the radius to the same order of magnitude [Iyer et al. 2023, Multi-stage neural network design], and the narrowing was lost nevertheless. With such weights the share is not 0.3%. If the two terms are equally large, it is 22% for the tree in our calculation and 39% for a single vessel. If the published errors are means of squares, it is only 6 and 18%. The small number of narrow points is therefore a plausible reason, but probably not the only one. The paper does not state at which moment of the training the two terms were compared, and the better network also differed in a second respect, since it had a separate part for the radii [Iyer et al. 2023, Multi-stage neural network design].

> **Calculation.** Share with equal weights in a single vessel: The narrowing is 78% of the radius term of its branch, and this term is half of the loss: 78% ÷ 2 = 39%

Not every branch of a tree has a narrowing. For trees they therefore trained a separate part of the network for the radii of each branch [Iyer et al. 2023, Considerations of neural network design], which corresponds to the third loss above.

The separation helps, but it is not sufficient. The authors also exchanged the first part of the network, which reads the images, and trained three versions for whole trees.

| Network that reads the images |                                        Average error of the radius |                                             Error at the narrowing |
|:------------------------------|-------------------------------------------------------------------:|-------------------------------------------------------------------:|
| ResNet 101                    | 0.16 mm [Iyer et al. 2023, Effect of multi-stage network backbone] | 0.27 mm [Iyer et al. 2023, Effect of multi-stage network backbone] |
| EfficientNet v2               | 0.17 mm [Iyer et al. 2023, Effect of multi-stage network backbone] | 0.78 mm [Iyer et al. 2023, Effect of multi-stage network backbone] |
| Vision Transformer            | 0.18 mm [Iyer et al. 2023, Effect of multi-stage network backbone] | 0.85 mm [Iyer et al. 2023, Effect of multi-stage network backbone] |

Judged by the average, the three are nearly equal. At the narrowing, the errors of the second and the third are about three times as large as that of the first. According to the authors, the second network returned the same average course of the radius for every image [Iyer et al. 2023, Effect of multi-stage network backbone], and the third found the place of a narrowing but not its degree. The average over all points hides the narrowing in the results in the same way as in the loss.

Even the best value is not small. The tables of the paper call it an error of the radius, and one sentence of its text speaks of comparing the narrowest diameter [Iyer et al. 2023, Reconstruction of coronary trees]. If it is the radius, the diameter is wrong by 0.54 mm on average, otherwise by 0.27 mm. Both exceed the 0.15 mm of the running example. All these values come from invented trees and clean masks, and the authors tested their own method.

PPCAR-Net draws the same conclusion in its design. It trains the steps for the course and those for the radii one after the other [Ren et al. 2026, Section 3.5 Staged Training Objectives], each with its own loss. It shows one diseased tree in which the refinement recovered a visible narrowing [Ren et al. 2026, Section 4.4 Qualitative Reconstruction and Transfer to Real X-ray Angiography], but it reports no error at narrowings, since they were not marked in its data. How an error of the diameter changes the calculated pressure ratio is the subject of Lecture 9 §2.

**To remember.** Ask for the error at the narrowing, separately from the average, and check whether it is given for the radius or for the diameter. The average cannot show a lost narrowing.

### Averages where the images are unclear

A larger weight does not solve every case. If a narrowing cannot be seen in the masks, for example because another vessel covers it in both views, the network has to guess. The background showed what a squared error then rewards.

Suppose that ten training trees produce the same two masks. In five of them the vessel is 1.2 mm wide at the hidden place, and in five it is 3.0 mm wide. The best answer for a squared error is 2.1 mm. No tree of the ten has this diameter. The output shows a narrowing of 30%, with nothing to indicate that it is a compromise between a severe one and none.

> **Calculation.** Average answer for the diameter: (5 × 1.2 mm + 5 × 3.0 mm) ÷ 10 = 2.1 mm; Narrowing: (3.0 − 2.1) ÷ 3.0 = 30%

Two observations of Iyer et al. fit this pattern without proving it. One of their networks returned an average course of the radius for all images, as described above. The authors give another reason for it, namely that this network was too small [Iyer et al. 2023, Reconstruction of coronary trees]. In another case, two narrowings in series, of 51 and 57%, were returned as a single one of 53% [Iyer et al. 2023, Effect of reconstruction error on hemodynamics].

For the reader of such an output, a smooth vessel has two meanings. The images may show a smooth vessel, or the network may have had no information and returned the average. The output alone does not distinguish them. One remedy is to let the network return several possible trees, or a range for each radius. We found no test of this on real coronary angiograms. Lecture 7 §6 describes what several samples show on simulated ones.

**To remember.** Do not read a smooth, healthy-looking output as evidence of a healthy vessel. Look for the place in the original images, and check whether at least one view shows it without overlap.

## 8. Summary

**In short.** A trained network adds experience to two images. Most of this experience is simulated. The projector can connect the output with the images again, and in one simulated study this raised the scores strongly. A narrowing needs its own term in the loss and its own number in the results.

- **Training pairs are mostly simulated.** The images are computed from CT trees or invented trees, often as clean masks with an exact geometry. In the papers read for this lecture, no trained network was compared with a true 3D shape in patients.
- **The geometry can enter in four places:** nowhere, in the features, in the input, or in every step. Only in the last case can a disagreement with the images correct the result.
- **A back projection as input** leaves the network with a repair. DeepCA also learns to compensate for motion between two views. Its 3D scores come from simulated trees after an alignment, and in eight patients it was judged in 2D only.
- **The projector was worth much in one comparison.** The Dice score of the right tree rose from 19 to 41% with a direct fit, and to 67% with a trained refinement. The values were lower for the left tree. The study is a preprint with simulated views at rest, and methods that use the geometry once came close or were ahead.
- **Unrolling** writes a fixed number of iterations as a network, trains the corrections, and keeps the projector. For images and volumes, the evidence in the papers read starts at 30 views.
- **Curves with radii** are small, connected within each branch by construction, and predict a radius directly. This makes them suitable for a diameter, but not correct.
- **A missed narrowing** makes up about 0.3% of a loss without weights in our example, 22% if a weight makes the terms for radii and centrelines equally large, and 78% of the loss for the radii of its own branch, with the published errors read as root mean squares. In an experiment on invented vessels, a network with a weighted loss still missed the narrowing. Networks with nearly equal average errors differed threefold at the narrowing.

**To remember.** Before you trust a diameter from a trained network, ask for four facts: the origin of the training pairs, the place of the projector, the loss for the radius, and the error at narrowings.

## 9. Open questions

**In short.** It is unknown how the scores of simulated studies translate to patients, whether a projector with an inaccurate geometry still helps, and how a network could report that it is guessing.

**Accuracy in patients.** The trained methods for whole trees were judged on patients in 2D images only. A comparison with a reference that does not come from the same angiograms, for example a CT scan of the same patient, would show whether the shape is right. The heart is in another phase and position in the CT scan, so even this reference needs care.

**A projector with errors.** The gain from the projector was measured with an exact geometry. With recorded angles that are wrong by a degree, and with a heart that has moved, each step of a refinement compares the tree with an image it cannot match exactly. We found no study that measures from which error on the projector does more harm than good to a trained refinement of a coronary tree.

**Narrowings as a target.** Apart from the invented trees of Iyer et al., the published scores are averages over a tree. A test set with marked narrowings, their degree, and their visibility in each view would show which method finds which narrowing.

**A sign of doubt.** The networks of this lecture return one tree. A useful addition would be a statement where the images determined the result and where the training cases did. Lecture 5 §3 returns to this question for representations that are fitted to a single patient.

## 10. Check yourself

**In short.** The questions ask you to explain, to estimate, to find a fault, and to decide. Four of them can be answered from the short summaries alone.

**Explain**

1.  Why do most trained methods for coronary trees use simulated images?
2.  Name the four places at which the geometry can enter, and say in which of them the output is compared with the images again for a new patient.
3.  Why does a network with a squared error return the average of several possible answers, and what does this mean for a hidden narrowing?

**Estimate**

4.  The mean of 205 coronary lesions in patients [Akrawi et al. 2025 (VERMONT), 3.1. Enrollment] had a healthy diameter of 2.9 mm [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data, ‘Table 1’], a narrowest diameter of 1.6 mm, and a length of 23 mm [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data]. Take the assumptions of §7, with a constant width over the whole length and a loss without weights. How large is the share of a missed lesion in the whole output, and in the radii of its own branch?
5.  A branch lies 40 mm beside the central ray and 80 mm from the centre of rotation towards the detector. How far is a feature misplaced if it is copied in parallel? The source is 765 mm from the centre of rotation.

**Diagnose**

6.  A network reports an average radius error of 0.16 mm. A colleague concludes that it measures narrowings to 0.16 mm. What is missing?
7.  A method scores well in 3D, but its trees do not match the images when they are projected with the recorded geometry. Which step of the evaluation could explain this?
8.  A network is given four views in place of two, and its score does not change. What do you suspect?

**Decide**

9.  You want to calculate a pressure drop across a narrowing. Which form of output and which loss do you choose, and which number do you report?
10. A company offers a network for coronary trees with a Dice score of 90%. Which three questions do you ask first?

**For the Research depth**

11. In the learned primal-dual method, which parts are trained and which are not? Why is the projector left as it is?
12. You reduce the number of views from 720 to 2. Why does the memory for training an unrolled network fall by much less than a factor of 360?
13. A 3D network receives the sum of two back-projected masks, as in DeepCA. With more training its error stays the same, while a method that returns to the images improves. Which information is missing in the input?
14. You expect 40 cases. A trained network needs 18 hours of training and then 2 seconds for each case. A fit needs 10 minutes for each case. Which one do you choose, and which reason could reverse the choice?

Answers

The answers follow the order of the questions, with the section in which each is treated.

1.  A true 3D shape at the time of the angiogram is almost never available. Shapes from CT scans or invented shapes are, and the projector computes images of them (§1).
2.  Nowhere, in the features, in the input, and in every step. Only in the last case is the output compared with the images for a new patient. A comparison in the loss acts during the training only (§2).
3.  The same input leads to the same output, and the mean of the possible answers has the smallest average squared error. A hidden narrowing is returned as a less severe one, or not at all if it is rare in the training cases (Background, §7).
4.  23 mm cover 46 points. The missed lesion contributes 46 × (1.45 − 0.8)² = 19.4 mm². That is 0.4% of the whole output, with 800 × 2.57² = 5,284 mm² for the centrelines and 754 × 0.16² = 19.3 mm² for the other radii. In its own branch the other 154 points contribute 3.9 mm², and the share is 83%. The longer but less severe lesion has almost the same weight as the one in the example (§7).
5.  40 × 80 ÷ (765 + 80) = 3.8 mm (§2).
6.  The error at the narrowing, which was 0.27 to 0.85 mm for three networks with nearly the same average. One also has to know whether the number is a radius or a diameter, and on which data it was measured (§7).
7.  An alignment of the truth with the prediction before the comparison. It removes the error of position, and the 3D score then describes the shape alone (§3).
8.  The network relies mainly on the usual shape of the trees in its training set, and not on the images (§4).
9.  Curves with radii, a separate or strongly weighted loss for the radii of each branch, and the error of the narrowest diameter, on cases where the narrowing is visible and on cases where it is not (§6, §7).
10. For example: On simulated or on real images? Against which reference, and after which alignment? What is the error of the diameter at narrowings? (§1, §3, §7).
11. The two update networks are trained, with separate parameters for each step. The projector and the back projection are known from the geometry, so there is nothing to learn, and learning them would need parameters and examples (§5, Research).
12. With two views, 99% of the memory of an iteration belongs to the layers on the volume, which does not shrink. The need falls from 91.5 to 24.2 GiB for each step (§5, Research).
13. The coarse grid has blurred the edges of the masks, so the exact width of a vessel is missing. It is still contained in the images. A network cannot restore from its input what the input no longer contains, and more training only makes its guess more typical (§5, §6).
14. The fit. Training pays only from about 64,800 ÷ (600 − 2) = 108 cases on, and the collection of training scans comes in addition. The choice is reversed if the result is needed during the procedure, because then 10 minutes for each case are too long, whatever the total (§2, Research).

**To remember.** If a question about a score was difficult, go back to §3 and §7. Most wrong conclusions about trained networks come from what was averaged or aligned before the score was computed.

## 11. Limits of the evidence

**In short.** Most results of this lecture come from simulated images, from the authors of the methods, and from one study each. Only one method was trained on real angiograms, and its reference was another program.

Four limits concern the whole lecture.

- **Few studies.** The comparison with and without the projector, the errors at narrowings, and the training on real angiograms each rest on a single paper.
- **Authors who test their own methods.** This holds for every comparison in this lecture, including the values that PPCAR-Net reports for other methods.
- **Evidence from other fields.** The results for unrolled networks and for features along the rays come from CT of other parts of the body, with other numbers of views.
- **Our own calculations.** The loss shares rest on a loss without weights, unless weights are named, an assumed branch length, a simple narrowing, and the errors of one network. They show an order of magnitude.

The evidence for each method

The table lists the studies on which the statements of this lecture rest, with their data and their reference.

| Study                                        | Kind                                          | Test cases                                                                                                                                                                                                                                                                   | Compared with                             |
|:---------------------------------------------|:----------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------|
| DeepCA (Wang et al. 2024 (DeepCA))           | coronary, two views at different moments      | 10% of 879 [Wang et al. 2024 (DeepCA), Section 4.1 Datasets] right trees, simulated images                                                                                                                                                                                   | true tree, after alignment                |
| DeepCA, patients (Wang et al. 2024 (DeepCA)) | coronary, real angiograms                     | 8 patients, a third view for 2 [Wang et al. 2024 (DeepCA), Section 4.1 Datasets]                                                                                                                                                                                             | outlines in the images                    |
| PPCAR-Net (Ren et al. 2026)                  | coronary, one to four views at rest, preprint | 75 right and 75 left trees [Ren et al. 2026, Section 3.2 Parametric Vessel Representation and Dataset Construction, ‘Dataset and targe…], simulated images                                                                                                                   | true tree                                 |
| Iyer et al. (Iyer et al. 2023)               | coronary, invented trees                      | right coronary artery, 500 trees [Iyer et al. 2023, Reconstruction of coronary trees], and 150 geometries from 10 single vessels [Iyer et al. 2023, Multi-stage versus single-stage reconstruction performance]. The 500 trees also served to choose the size of the network | true tree                                 |
| 3DAngioNet (Bransby et al. 2023)             | coronary segments, real angiograms            | 15% of 489 segments [Bransby et al. 2023, Section 3.1 Dataset]                                                                                                                                                                                                               | commercial program with manual correction |
| Cafaro et al. (Cafaro et al. 2024)           | arteries of the brain, two simultaneous views | 70 cases [Cafaro et al. 2024, Section 3.1 Dataset and Preprocessing], simulated images                                                                                                                                                                                       | true volume                               |
| PerX2CT (Kyung et al. 2023)                  | chest, two views                              | simulated images                                                                                                                                                                                                                                                             | CT scan                                   |
| Learned primal-dual (Adler and Öktem 2017)   | slices in tomography, 30 and 1,000 directions | simulated data, one patient for the test with real anatomy [Adler and Öktem 2017, IV-A Test cases, ‘Human phantoms’], one artificial test image                                                                                                                              | true image                                |
| LIRE (Moriakov et al. 2022)                  | cone-beam CT, 400 and 720 views               | simulated projections of 142 CT scans of the chest [Moriakov et al. 2022, Section 2.2 Data] and further scans of the head and neck                                                                                                                                           | CT scan                                   |
| DIF-Net (Lin et al. 2023)                    | knee, six to ten views                        | 100 of 614 scans [Lin et al. 2023, Section 3.1 Experimental Settings], simulated images                                                                                                                                                                                      | cone-beam CT                              |
| C2RV (Lin et al. 2024)                       | chest and knee, six to ten views              | simulated images                                                                                                                                                                                                                                                             | CT scan                                   |

**To remember.** No line of this table combines real angiograms of whole trees with a true 3D shape. Claims about accuracy in patients therefore need evidence beyond this lecture.

## Further reading

- **Ren et al. (2026), PPCAR-Net** (Ren et al. 2026). The comparison of §4 and the clearest description of curves with radii. Read the discussion of its limits first.
- **Wang et al. (2024), DeepCA** (Wang et al. 2024 (DeepCA)). The method for two views at different moments, with an honest table of the results on eight patients.
- **Iyer et al. (2023)** (Iyer et al. 2023). The most useful paper on lost narrowings, with a pressure calculation on the reconstructed trees.
- **Bransby et al. (2023), 3DAngioNet** (Bransby et al. 2023). A complete procedure on real angiograms of single segments.
- **Adler and Öktem (2017)** (Adler and Öktem 2017). The learned primal-dual method, including the versions that did not work well.
- **Monga et al. (2019)** (Monga et al. 2019). A review of unrolling in signal and image processing.

Papers read and notes

The list names what was read beyond the works above and what it contributed.

- Jin et al. (2016), the network behind a filtered back projection (Jin et al. 2016).
- Cafaro et al. (2024), refinement after a network, arteries of the brain (Cafaro et al. 2024).
- Kyung et al. (2023), features along the true rays, chest (Kyung et al. 2023). A related and earlier network for the chest is X2CT-GAN, which copies features along the depth [Ying et al. 2019, Section 4.1 Generator]. Its authors point out that several CT volumes can match the same images exactly [Ying et al. 2019, Section 1 Introduction].
- Moriakov et al. (2022) and Gomez et al. (2017), memory and reversible blocks (Moriakov et al. 2022) (Gomez et al. 2017).
- Lin et al. (2023, 2024), networks queried at single points (Lin et al. 2023) (Lin et al. 2024).

**To remember.** Start with the paper on PPCAR-Net and the one by Iyer et al. Together they show what the geometry can add and what an average hides.

## References

- Adler and Öktem 2017. Learned Primal-dual Reconstruction. https://arxiv.org/abs/1707.06474
- Akrawi et al. 2025 (VERMONT). VERMONT: Vessel Fractional Flow Reserve (vFFR) Assessment of Stenosis Severity: A Prospective Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC12679524/
- Bransby et al. 2023. 3D Coronary Vessel Reconstruction from Bi-Plane Angiography using Graph Convolutional Networks. https://arxiv.org/abs/2302.14795
- Cafaro et al. 2024. Two Projections Suffice for Cerebral Vascular Reconstruction. https://papers.miccai.org/miccai-2024/paper/1481_paper.pdf
- Gomez et al. 2017. The Reversible Residual Network: Backpropagation Without Storing Activations. https://arxiv.org/abs/1707.04585
- Iyer et al. 2023. A multi-stage neural network approach for coronary 3D reconstruction from uncalibrated X-ray angiography images. https://pmc.ncbi.nlm.nih.gov/articles/PMC10579444/
- Jin et al. 2016. Deep Convolutional Neural Network for Inverse Problems in Imaging. https://arxiv.org/abs/1611.03679
- Kyung et al. 2023. Perspective Projection-Based 3D CT Reconstruction from Biplanar X-rays. https://arxiv.org/abs/2303.05297
- Lin et al. 2023. Learning Deep Intensity Field for Extremely Sparse-View CBCT Reconstruction. https://arxiv.org/abs/2303.06681
- Lin et al. 2024. C²RV: Cross-Regional and Cross-View Learning for Sparse-View CBCT Reconstruction. https://arxiv.org/abs/2406.03902
- Monga et al. 2019. Algorithm Unrolling: Interpretable, Efficient Deep Learning for Signal and Image Processing. https://arxiv.org/abs/1912.10557
- Moriakov et al. 2022. End-to-end Memory-Efficient Reconstruction for Cone Beam CT. https://arxiv.org/abs/2205.07358
- Ren et al. 2026. PPCAR-Net: Projection-Refined Parametric 3D Coronary Artery Reconstruction from Sparse X-ray Angiographic Views. https://arxiv.org/abs/2610.09383
- Ronneberger et al. 2015. U-Net: Convolutional Networks for Biomedical Image Segmentation. https://arxiv.org/abs/1505.04597
- Wang et al. 2024 (DeepCA). DeepCA: Deep Learning-based 3D Coronary Artery Tree Reconstruction from Two 2D Non-simultaneous X-ray Angiography Projections. https://arxiv.org/abs/2407.14616
- Ying et al. 2019. X2CT-GAN: Reconstructing CT from Biplanar X-Rays with Generative Adversarial Networks. https://arxiv.org/abs/1905.06902
