# Measuring a reconstructed vessel tree

Source: https://xserban.github.io/folia/angio-recon/posts/ar7-benchmarks-evaluation/ · Version 0.17 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Bransby et al. 2026, Quantitative Results, ‘Label reliability across scan and vessel characteristics’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what the common scores for a reconstructed coronary artery count, which faults they leave unnoticed, and how to read a reported result. This lecture builds on Lectures 1 and 2, and does not assume any knowledge of the methods in later lectures.*

## Introduction

A reconstruction method returns a three-dimensional model of an artery, and a paper about it returns a few numbers: an overlap of 0.94, a distance of 1.3 mm, a similarity of 0.98. Whether such a number supports the claim of the paper depends on what the score counts, on the reference with which the model was compared, and on the cases on which it was measured. This lecture explains the common scores before the methods themselves are introduced in Lectures 4 to 7, because all of them are judged by the same small set of measures.

Every measure reduces two complicated shapes to one number and therefore loses information. An overlap of volumes is dominated by the wide vessels, a mean distance hides a local fault, and a count of the pieces says nothing about their width. These losses do not make a score useless. They have to be known, so that a set of scores can be chosen in which one measure covers what another leaves out.

**Running example.** The series follows one invented narrowing of a coronary artery, from 3.0 to 1.2 mm in diameter over a length of 10 mm (see Lecture 1). Here it lies in a small invented tree, on which all measures of this lecture are calculated. The main vessel is 80 mm long and contains the narrowing. One side branch is 2 mm wide and 40 mm long, and two side branches are 1 mm wide and 20 mm long each. The tree has a volume of about 663 mm³ and a length of 160 mm. For the patient, the decisive quantity is the diameter at the narrowing. An error of 0.15 mm at this place is enough to move the calculated pressure ratio across the threshold for treatment (see Lecture 1).

> **Calculation.** Volumes of the tree: Tube: π ÷ 4 × diameter² × length; Main vessel without the narrowing: π ÷ 4 × 3.0² × 80 = 565.5 mm³; Lumen lost in the narrowing: π ÷ 4 × (3.0² − 1.2²) × 10 = 59.4 mm³; Side branch of 2 mm: 125.7 mm³. Side branches of 1 mm: 15.7 mm³ each; Together: 565.5 − 59.4 + 125.7 + 2 × 15.7 = 663.2 mm³; Length: 80 + 40 + 20 + 20 = 160 mm

**Outline.** The background describes what a method returns and what serves as the reference. §1 explains overlap, §2 the scores taken over from image processing, and §3 distances between surfaces, together with the alignment that often precedes them. §4 asks whether a tree is connected. §5 turns to the diameter at the narrowing, which the previous scores hardly register. §6 describes the public data and the quality of their labels, and §7 the simulated X-ray images on which most methods are tested. §8 joins the measures to a protocol for reading and writing papers, with the statistics that belong to it.

**To remember.** For every score, ask first what it counts. A score can only fall because of an error that changes the quantity it counts.

## Background: results and references

**In short.** A method returns a volume, a centreline with a width, or a set of points. For the scores, this result is usually turned into a mask that states for each voxel whether it belongs to a vessel. The reference is in most papers a mask drawn on a CT volume.

Scores compare two objects, the result of a method and a reference. Both have been processed before the comparison, and the processing influences the score.

### Forms of a reconstruction

Reconstruction methods return one of three forms. Many return a *volume*, a grid of small cubes called voxels, with a number for each. The number is an attenuation, that is, how strongly the tissue weakens X-rays, or the probability that the voxel lies in a vessel. Others return a centreline, the curve through the middle of the vessel, with a radius at every point. A third group returns points or small blobs on or in the vessel.

Most scores need a *mask*, in which each voxel has the value 1 inside a vessel and 0 outside. A volume becomes a mask through a threshold, and a centreline with its radii is drawn into a grid. Both steps involve choices. A lower threshold makes every vessel wider, and a grid with voxels of 0.5 mm represents a narrowing of 1.2 mm by two to three voxels across.

### Forms of a reference

For coronary arteries, the reference is usually drawn on a CT volume that was recorded after injection of a contrast agent, a coronary CT angiography (CCTA). The mask of the lumen, the open channel of the vessel, is called the *label*. Other references are a phantom of known size, a catheter image from inside the artery (see Lecture 2 §5), or a reconstruction from many views, against which one from few views is compared. Each has its own errors. A score measures agreement with the reference, and agreement with the artery only as far as the reference is right.

**To remember.** Look up the threshold, the voxel size, and the origin of the reference before the scores. A lower threshold alone can change every score in the table.

## 1. Overlap

**In short.** The Dice score measures how much volume two masks share. In a vessel tree nearly all volume lies in the wide vessels. A thin branch can therefore be missing completely while the score falls by about 1%.

The most frequent score in the papers read is the overlap of two masks. It is easy to calculate and to interpret, as long as all parts of the object matter in proportion to their volume. In a vessel tree they do not.

### Shared volume

The Dice score divides twice the shared volume by the sum of the two volumes. With $P$ for the mask of the prediction and $L$ for the label, $$
\mathrm{Dice} = \frac{2\,|P \cap L|}{|P| + |L|},
$$ where the bars stand for the number of voxels. The score is 1 for identical masks and 0 for masks without a common voxel. It equals the F1 score of a classifier that labels voxels, the harmonic mean of precision and recall. The very large number of correct background voxels does not enter. The intersection over union, which some papers report instead, is smaller but ranks two results for the same case in the same order.

A small error at the wall weighs more in a thin vessel, because a larger share of its voxels lies at the wall. In the invented tree, a reconstruction that is everywhere 0.2 mm too wide, but otherwise perfect, has a Dice of only 0.92.

> **Calculation.** Dice of a tree that is 0.2 mm too wide everywhere: Diameters 3.2 mm over 70 mm, 1.4 mm over 10 mm, 2.2 mm over 40 mm, and 1.2 mm over 2 × 20 mm; Volume: π ÷ 4 × (3.2² × 70 + 1.4² × 10 + 2.2² × 40 + 1.2² × 40) = 775.7 mm³; The shared volume is the true tree: 2 × 663.2 ÷ (663.2 + 775.7) = 0.92

**To remember.** Before you interpret a Dice of 0.9 as a failure, estimate what a small error along the whole wall would cost. For thin vessels on coarse voxels this can be the larger part of the loss.

### Wide and narrow branches

The volume of a tube grows with its length and with the square of its diameter. A branch of half the diameter contributes a quarter of the volume for the same length. This has a direct consequence for the cost of a missing branch.

In the invented tree, a reconstruction lacks one of the two branches of 1 mm and is perfect elsewhere. The missing branch contains 12.5% of the length of the tree, and the Dice is still 0.988. If both branches of 1 mm are missing, a quarter of the length is lost and the Dice is 0.976. The same quarter of the length, lost in the branch of 2 mm, lowers it to 0.895.

> **Calculation.** Dice after a missing branch: Length: 20 ÷ 160 = 12.5%; Remaining volume: 663.2 − 15.7 = 647.5 mm³, and all of it is shared; Dice: 2 × 647.5 ÷ (663.2 + 647.5) = 0.988

> **Calculation.** The same length, narrow or wide: Length: 40 ÷ 160 = 25% in both cases; Both branches of 1 mm missing: 2 × 631.8 ÷ (663.2 + 631.8) = 0.976; The branch of 2 mm missing: 2 × 537.5 ÷ (663.2 + 537.5) = 0.895

Figure 1 shows the three cases beside the tree. A single number does not reveal which vessels are missing, but it can be calculated for each class of width or for each segment. In a benchmark of coronary CT described in §6, two analysts agreed with a Dice of 85 to 95% in the main branches and of 71 to 84% in the side branches [Bransby et al. 2026, Quantitative Results, ‘Label reliability across scan and vessel characteristics’]. The difference between the two groups is larger than many differences between methods.

**Figure 1.** **The same missing length costs little in narrow branches and much in a wide one.** Left: the invented tree with the narrowing in the main vessel. The missing part is dashed. Right: Dice after the loss, against the share of the length that is missing. *Try:* choose the branch of 2 mm, and then both branches of 1 mm. *Simplified:* the vessels are straight tubes, and everything that is not missing is reconstructed perfectly.

**To remember.** Ask for the Dice by width of the vessel or by segment. An average over the whole tree describes mainly the wide vessels near the origin.

## 2. Image quality scores

**In short.** PSNR and SSIM compare all voxels of two volumes, including the empty ones. A coronary tree occupies about a thousandth of the volume in which it is reconstructed. A completely empty volume therefore reaches scores that look good, and in our example a complete tree that is moved by little more than 1 mm at right angles to its plane scores lower than no tree.

Some papers compare the reconstructed volume with the reference as an image, without a mask. The two scores in use, PSNR and SSIM, were taken over from image processing. They suit images in which every region carries information, such as photographs, whereas a volume with a vessel tree consists almost entirely of background. In a typical CT scan of the heart, the coronary arteries fill about 0.1% of the volume [Fu et al. 2024, Section 1 Introduction].

### Peak signal-to-noise ratio

The peak signal-to-noise ratio (PSNR) is the mean squared error on a logarithmic scale. With the mean squared error MSE over all $N$ voxels and the largest possible value $m$, the *peak*, $$
\mathrm{PSNR} = 10 \log_{10}\frac{m^2}{\mathrm{MSE}},
$$ in decibels (dB). A mean squared error ten times smaller gives 10 dB more. Because the error is averaged over all voxels, correct background raises the score.

The invented tree is placed in a cube with sides of 100 mm. Voxels in the vessel have the value 1 and all others 0, and the peak is 1. The tree fills 0.07% of the cube. A volume that is empty is wrong only in these voxels, and its PSNR is 31.8 dB. A complete tree at a wrong position, so far away that the two trees share no volume, is wrong in twice as many voxels and has 28.8 dB. By this score, the empty volume is better than the displaced tree. The two trees need not be completely apart for this. If the tree is moved at right angles to its plane, the empty volume scores better as soon as the shift exceeds 1.03 mm (calculated from the exact volumes, without a grid), when the Dice falls below 0.5. For a tree of thinner vessels a smaller shift is enough. A reconstruction that shows the tree at the right place but misses the narrowing has 42.3 dB.

> **Calculation.** PSNR of an empty volume: Wrong share of the cube: 663.2 ÷ 1,000,000 = 0.000663; An error of 1 in this share gives a mean squared error of 0.000663; 10 × log10(1 ÷ 0.000663) = 31.8 dB; Two trees without shared volume: twice the error, 10 × log10(1 ÷ 0.001326) = 28.8 dB

> **Calculation.** Shift from which the empty volume scores better: Displaced tree: the wrong volume is 2 × 663.2 × (1 − Dice); Empty volume: the wrong volume is 663.2 mm³. Both are equal at a Dice of 0.5; Dice from the shared parts of the circular cross-sections: 0.511 for a shift of 1 mm, 0.499 for 1.03 mm; PSNR: 31.9 dB at 1 mm, 29.5 dB at 2 mm, 31.8 dB for the empty volume

> **Calculation.** PSNR of a missed narrowing: Wrong share of the cube: 59.4 ÷ 1,000,000 = 0.000059; 10 × log10(1 ÷ 0.000059) = 42.3 dB

The number depends on the size of the cube, since a margin of background improves it without any change of the vessels. It also depends on the peak, which papers define in different ways. For attenuation volumes, in which bone and soft tissue have values as well, a PSNR says more about these tissues than about the arteries.

**To remember.** Calculate the PSNR of an empty volume for the same data before you read the column. Only the difference from this value says something about the vessels.

### Structural similarity

The structural similarity index (SSIM) compares small windows of two images. In each window it compares the means, the variances, and the covariance, and then it averages over all windows, with 1 for identical images. In a window without vessels, both volumes are constant and equal, so the window counts as perfect. If the average runs over the whole volume, these windows determine the result. For the invented tree, an empty volume has an SSIM of 0.99, calculated with windows of 7 voxels on a grid of 128 voxels a side and with the usual constants (0.01 and 0.03, for a peak of 1).

Published values show the same effect. One paper, whose authors compared their own method with others, reports two scores for coronary volumes from two simulated views, here for its 20 test cases from ImageCAS. Filtered back projection, which needs many views (see Lecture 2 §6), had a Dice of 31% and an SSIM of 95% [Fu et al. 2024, Table 1]. The new method had a Dice of 70% and an SSIM of 99% [Fu et al. 2024, Table 1]. The overlap more than doubles, while the SSIM changes by four points at the upper end of its scale. The paper calls its Dice masked [Fu et al. 2024, Section 3.1 Setup] and leaves open whether the word also applies to the SSIM. We did not find a description of the mask.

PSNR and SSIM are also calculated for *views*, images computed from the reconstruction in new directions. Such images show whether the projections are right, and a wrong volume can produce right projections. In a comparison on simulated CT data of various objects, one method reached 40 dB for the views and 14 dB for the volume [Zha et al. 2024, Table 2]. Lecture 6 §2 explains this case.

**To remember.** When SSIM is the only score for a volume, ask for a measure that ignores the background, such as Dice. In the example above, an SSIM of 95% belonged to a reconstruction with a Dice of only 31%.

## 3. Distances

**In short.** Distances state in millimetres how far one surface lies from another. The largest distance is determined by a single wrong piece. The 95th percentile may ignore the same piece, and libraries calculate it in different ways. Some papers move the result onto the reference first, which removes errors of position from the score.

Overlap states a share and not a length. A distance between surfaces has a unit that can be compared with the size of a vessel or of a narrowing. It is calculated for each point of a surface, and the scores differ in how they reduce the many values to one.

### Largest, 95th percentile, and mean distance

For each point on the surface of the prediction, the distance to the nearest point on the surface of the label is determined, and the same in the other direction. Both directions are needed. A missing branch does not appear in the first, because all points of the prediction lie close to the label, and a stray piece does not appear in the second.

The Hausdorff distance (HD) is the largest of all these values. The 95th percentile (HD95) is the value below which 95% of them lie. The *average symmetric surface distance* (ASSD) is their mean. The Chamfer distance is a related measure for sets of points. Its name covers several definitions: with plain or squared distances, as a sum or a mean of the two directions, and between surfaces, volumes, or centrelines. Values from two papers can be compared only if the definitions agree.

A stray piece shows how differently the scores respond. Suppose that a reconstruction of the invented tree is everywhere 0.4 mm too wide and contains a false piece of 5 mm length, 10 mm away from the main vessel. The HD is 11.5 mm and describes only this piece. The HD95 is 0.3 mm and describes only the vessel wall, since the piece has about 1% of the surface points. The wall is in fact 0.2 mm off on each side. The value is larger because distances on a grid are measured between the centres of voxels. The mean distance is also 0.3 mm. Without the false piece it would be 0.2 mm, so it contains both faults without separating them.

> **Calculation.** Largest distance with the stray piece: From wall to wall 10 mm, and the piece is 1.5 mm wide; Its far side: 10 + 1.5 = 11.5 mm

**Figure 2.** **One stray piece determines the largest distance and may be invisible in the 95th percentile.** Left: the reconstruction, with the false piece above the main vessel. Right: the scores in millimetres. *Try:* make the piece longer. At 15 mm two common definitions of HD95 no longer agree, and the figure then shows both. *Simplified:* the tree is drawn on voxels of 0.125 mm, and distances are taken between boundary voxels.

If the false piece is 15 mm long, it holds more than 5% of the surface of the prediction, but less than 5% of all surface points of both masks together. The HD95 is then 0.3 mm or 10.1 mm, depending on whether the percentile is taken over the pooled values or for each direction separately, with the larger one reported (Figure 2). Neither is wrong. Published results also show how far the largest and the mean distance can lie apart: the authors of a data set of coronary CT tested their own segmentation method, which had a largest distance of 27 mm on average, beside a mean distance of 0.8 mm [Zeng et al. 2022, Table in V-C Benchmark comparison].

**To remember.** Report a mean distance together with HD95 or HD, and name the library and its version. The mean describes the ordinary error, and the other one shows whether there are pieces far from the vessel.

HD95 in three libraries

| Library, version read            | Percentile of                                                                                                                     | Points counted                                                                                                                          |
|:---------------------------------|:----------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------|
| MedPy 0.5.2                      | both directions pooled [MedPy 0.5.2, metric/binary.py, function hd95]                                                             | each boundary voxel once                                                                                                                |
| MONAI 1.6.2                      | each direction, then the larger value [MONAI 1.6.2, hausdorff_distance.py, function compute_hausdorff_distance]                   | each boundary voxel once                                                                                                                |
| surface-distance, commit ab4f900 | each direction, then the larger value [DeepMind surface-distance, metrics.py (commit ab4f900), function compute_robust_hausdorff] | weighted by the area of the surface element [DeepMind surface-distance, metrics.py (commit ab4f900), function compute_robust_hausdorff] |

The entries describe the stated versions with their default settings. A paper that writes “HD95” without the library leaves the convention open.

### Alignment before scoring

Two shapes can agree although they lie at different places. In X-ray angiography this is common, because the recorded position of the C-arm is not exact and the patient moves between two views (see Lecture 2 §3). An overlap is very sensitive to such a shift. If the invented tree is moved by 1 mm at right angles to its plane, its Dice falls from 1 to 0.51, although every diameter and every connection is right. The branches of 1 mm no longer overlap at all.

Some papers therefore align the result with the reference before the scores are calculated. A *rigid* alignment allows a shift and a rotation and leaves the shape unchanged. The *iterative closest point* method (ICP) finds it by pairing each point with the nearest point of the other surface, moving the shape to reduce the distances, and repeating both steps. One coronary study scored its results after a rigid alignment [Wang et al. 2024 (DeepCA), Section 4.3 Metrics]. A study of cerebral arteries aligned its surfaces with ICP, because it had found a shift, probably caused by different descriptions of the geometry [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.4 Evaluation Metrics’].

Whether this is right depends on the use. The diameter and the length of a narrowing do not change with the position, so an aligned score answers the question. If the model is to be laid over a live X-ray image, its position is part of the result, and an aligned score hides an error that matters. A scaling in the alignment would also hide a wrong magnification, and with it a wrong diameter.

**To remember.** Ask whether the result was moved, turned, or scaled before scoring. Scores before and after the alignment, together with the size of the shift, separate errors of position from errors of shape.

## 4. Connection

**In short.** Blood can only flow through a tree that is connected. A gap of 2 mm hardly changes overlap or mean distance. The centreline Dice counts length in place of volume, and Betti numbers count pieces and loops. Each measure misses at least one of four typical faults.

A reconstruction may be used to calculate blood flow or to follow a vessel from its origin to its end. Both require a tree in one piece. Volume and distance are properties of single voxels or points, whereas connection is a property of the whole shape, so it needs its own measures.

### Centreline Dice

The centreline Dice (clDice) reduces both masks to their skeleton, a line of one voxel in width along the middle of each vessel. Two shares are then calculated. The *precision* is the share of the predicted skeleton $S_P$ that lies inside the label $L$. The *sensitivity* is the share of the skeleton $S_L$ of the label that lies inside the prediction $P$ (Shit et al. 2020). The clDice is their harmonic mean, $$
\mathrm{prec} = \frac{|S_P \cap L|}{|S_P|}, \qquad \mathrm{sens} = \frac{|S_L \cap P|}{|S_L|}, \qquad \mathrm{clDice} = \frac{2\,\mathrm{prec}\,\mathrm{sens}}{\mathrm{prec} + \mathrm{sens}} .
$$ Every millimetre of vessel now has the same weight, whether the vessel is wide or narrow.

In the invented tree, the missing branch of 1 mm lowers the clDice to 0.93, whereas the Dice was 0.99. A gap of 2 mm in the same branch leaves a clDice of 0.99, because only 2 of 160 mm are missing.

> **Calculation.** Centreline Dice of three faults: Missing branch: precision 1, sensitivity 140 ÷ 160 = 0.875, clDice 2 × 1 × 0.875 ÷ (1 + 0.875) = 0.933; Gap of 2 mm: sensitivity 158 ÷ 160 = 0.988, clDice 0.994; False bridge of 8.5 mm: precision 160 ÷ 168.5 = 0.950, clDice 0.974

The two shares carry different information. A low sensitivity indicates that vessels are missing, and a low precision that false ones were added. The width does not enter at all. A tube that is much too thin or too wide keeps its middle line, and with it a clDice of 1, as long as each line stays inside the other mask.

**To remember.** Ask for precision and sensitivity separately. The harmonic mean does not show whether a method leaves vessels out or invents them.

### Pieces and loops

Betti numbers count features of a shape. The first, $b_0$, is the number of separate pieces, and the second, $b_1$, the number of independent loops. A left or a right coronary tree is one piece without a loop, so the right values are 1 and 0. In the brain the main arteries can form a ring, for which $b_1$ is 1. The *Betti number error* in this lecture is the sum of the differences between prediction and label in both numbers, each counted without its sign. A single gap gives an error of 1, and so does a single false bridge that closes a loop.

The numbers count and do not locate. A prediction with one gap and one false piece elsewhere may have the same error as a prediction with two gaps. A branch that is missing completely has no effect, since the remaining tree is still one piece without a loop. The values also depend on the volume in which they are counted. If a scan is divided into small blocks, a loop that extends over several blocks is not found.

**To remember.** Read a Betti number error together with a measure of length. A method that leaves out all difficult branches has a perfect error of 0.

### Four typical faults

Dice, clDice, and Betti numbers can be compared on four faults of the same tree, each of which is likely in practice (Figure 3). In the first, a branch of 1 mm has a gap of 2 mm. In the second, the branch is missing. In the third, the branch of 2 mm is complete but only 1.2 mm wide. In the fourth, a false bridge joins two neighbouring vessels.

**Figure 3.** **No single measure notices all four faults.** Each panel shows the tree with one fault and three scores. A Dice or clDice below 0.95 is marked, and so is a Betti number error above 0. *Simplified:* one fault at a time, and everything else is reconstructed perfectly. The clDice uses the known centrelines of the drawing and not skeletons calculated from the masks.

Only the Betti number error responds clearly to the gap and to the bridge. Only clDice responds clearly to the missing branch. Only Dice responds to the thin branch. A paper that reports one of these scores leaves a kind of fault unseen, and any two of them still leave at least one. In a comparison of coronary segmentation on CT, the authors found breaks in the vessels in all methods shown, in spite of a high Dice and clDice [Bransby et al. 2026, Quantitative Results, ‘Comparison between automated methods and human analysts’].

**To remember.** Choose the measures by the fault that would harm the use of the model. For a calculation of flow this is a gap or a wrong width, and for a map of the vessels a missing branch.

Training losses for connected trees

A network that is trained with Dice as its loss has little reason to close a gap, because the gap costs almost nothing. Several losses therefore add a term for connection.

- **Soft clDice** replaces the skeleton by repeated minimum and maximum filters [Shit et al. 2020, Section 4.1 Soft-clDice using Soft-skeletonization], through which gradients can pass, and is combined with Dice.
- **cbDice** adds the radius of the vessel along the skeleton [Shi et al. 2024, Section 1 Introduction].
- **Skeleton Recall** calculates the skeleton of the label once and rewards a prediction that covers it. Its authors measured 8% additional training time, against 88% for soft clDice [Kirchhoff et al. 2024, Section 5.3 Connectivity conservation with minimal overheads, ‘Efficient binary segmentat…], as an average over five data sets, which are not limited to vessels.
- **Betti matching** compares pieces and loops together with their location. The code of its authors was available only for 2D images [Stucki et al. 2022, Section 5 Discussion, ‘Limitations’].

Each of these papers reports gains for its own loss on segmentation tasks, although not for every data set and measure. An independent comparison on 160 coronary CT scans found no topology gain from adding clDice to nnU-Net, a general network for segmentation: its mean Betti error was higher (8.0 [Bransby et al. 2026 (benchmark page), Benchmark] against 5.6 [Bransby et al. 2026 (benchmark page), Benchmark]), with wide scan-to-scan spread (standard deviations 4.4 and 3.5) and no statistical test reported.

None of these four losses was tested for its effect on the volume in a reconstruction from X-ray images in the papers read. A different term was tested once, for arteries of the brain: it asks neighbouring voxels for similar values and acts while the first volume, the output of a network, is refined for each case. On 70 simulated cases [Cafaro et al. 2024, Section 3.1 Dataset and Preprocessing] with two views, the authors’ own refinement reached a Dice of 0.79 and a clDice of 0.76 without the term [Cafaro et al. 2024, Section 3.3 Results and Discussion], and 0.80 and 0.78 with it [Cafaro et al. 2024, Section 3.3 Results and Discussion]. The gain is smaller than the spread between the cases. Whether it is similar in each case is not reported, and pieces and loops were not counted. The authors call the improvement by refinement and term together significant [Cafaro et al. 2024, Section 3.3 Results and Discussion], but we found no statistical test for it. Lecture 4 §3 describes the method. One reconstruction method uses soft clDice for the network that proposes its starting points [Fu et al. 2024, Section 2.2 Gaussian Center Predictor Training], and does not report the result without this term.

**To remember.** Treat a loss for connected trees as a proposal to test on your data. Count pieces and loops with and without it, and state the spread between cases.

#### What clDice guarantees (research level)

The authors of clDice proved that a value of 1 has a meaning beyond overlap. If each skeleton lies completely inside the other mask, and the same holds for the skeletons of the background, the two shapes are homotopy equivalent: one can be deformed into the other without cutting or joining. The condition includes the background [Shit et al. 2020, Section 3 Topological Guarantees for clDice]. In practice the background is usually left out.

The theorem concerns the value 1 and says nothing about values just below it. The gap of 2 mm in the invented tree has a clDice of 0.994 and changes the number of pieces. No threshold below 1 excludes a gap, because the same small loss of length can lie at the end of a branch, where it is harmless, or in its middle.

A Betti number error of 0 has a similar weakness, since features at different places can cancel. The *Betti matching error* pairs each piece or loop of the prediction with one of the label that overlaps it, and counts what remains without a partner. The authors show a prediction with the same Dice and no Betti number error, but unmatched features [Stucki et al. 2022, Section 1 Introduction].

**To remember.** A clDice of 1 without the background term does not prove that two trees have the same connections. Count the pieces as well.

## 5. Diameter at the narrowing

**In short.** A reconstruction that misses the narrowing completely can keep a Dice of 0.96, a clDice of 1, and the right number of pieces. The Dice rises further if more vessel is included in the comparison. The diameter at the narrowest place has to be measured and reported on its own.

The scores of the previous sections treat all places of the tree alike or weight them by volume. For the decision about a patient, one place matters more than all others. The question is whether the usual scores would reveal an error there.

### Scores of a missed narrowing

Suppose that a method returns the invented tree perfectly, with one exception: it draws the main vessel 3.0 mm wide throughout, so the narrowing has disappeared. For a method that has learned the usual shape of arteries this is a plausible fault.

The reconstruction contains 59 mm³ of lumen that does not exist, and the Dice of the whole tree is 0.96. The other measures give the values in the table. An error of 0.15 mm, a narrowing drawn 1.35 mm wide, is smaller still. It changes the Dice of the tree to 0.998.

> **Calculation.** Dice of a missed narrowing: The reconstruction contains 59.4 mm³ too much: 663.2 + 59.4 = 722.6 mm³; The shared volume is the whole true tree, 663.2 mm³; Dice: 2 × 663.2 ÷ (663.2 + 722.6) = 0.957

> **Calculation.** Dice of a narrowing measured 0.15 mm too wide: Additional volume: π ÷ 4 × (1.35² − 1.2²) × 10 = 3.0 mm³; Whole tree: 2 × 663.2 ÷ (663.2 + 666.2) = 0.998; Only the 10 mm of the narrowing: 2 × 11.3 ÷ (11.3 + 14.3) = 0.88

| Measure                               | Value for the missed narrowing | Value for a perfect result |
|:--------------------------------------|:-------------------------------|:---------------------------|
| Dice of the tree                      | 0.96                           | 1                          |
| clDice                                | 1                              | 1                          |
| Betti number error                    | 0                              | 0                          |
| Mean distance between the surfaces    | 0.05 mm                        | 0 mm                       |
| Largest distance between the surfaces | 0.9 mm                         | 0 mm                       |
| PSNR in the cube of 100 mm            | 42 dB                          | no limit                   |
| **Error of the narrowest diameter**   | **1.8 mm**                     | 0 mm                       |

The Dice of 0.96 is not a property of the error alone. It depends on how much vessel is compared (Figure 4). For the 10 mm of the narrowing by itself it is 0.28. For 30 mm of vessel it is 0.84, and for the main vessel of 80 mm it is 0.94. The Dice rises with each additional millimetre of healthy vessel, although the error stays the same, and the mean distance falls for the same reason. The other values in the table do not react to the length: the largest distance stays at 0.9 mm and the Betti number error at 0, and the PSNR depends on the size of the cube and not on the healthy vessel in it. In a longer or a wider tree the Dice would hide the missed narrowing even better.

> **Calculation.** Dice of the missed narrowing by length of vessel: Only the narrowing, 10 mm: true 11.3, reconstructed 70.7, Dice 2 × 11.3 ÷ (11.3 + 70.7) = 0.28; 30 mm of vessel: true 152.7, reconstructed 212.1, Dice 0.84; 80 mm of vessel: true 506.1, reconstructed 565.5, Dice 0.94

**Figure 4.** **The more vessel is compared, the less Dice loses through a missed narrowing.** Dice against the length of the vessel of 3.0 mm that is included, for a narrowing of 10 mm that was missed and for one that was drawn 0.15 mm too wide. *Simplified:* one straight vessel without side branches, reconstructed perfectly outside the narrowing.

Dice can even prefer the worse result. The tree of §1 that is everywhere 0.2 mm too wide has a Dice of 0.92. Its narrowest diameter is wrong by 0.2 mm, which is too much for the decision of the example, but the narrowing is visible. The tree without the narrowing is wrong by 1.8 mm at the same place and has 0.96.

The same weighting affects training. In a study that reconstructed simulated right coronary arteries, here as 10 single vessels [Iyer et al. 2023, Multi-stage versus single-stage reconstruction performance] without branches, each with narrowings of 15 different severities, a network trained on centreline and radius together did not reproduce the narrowings. The authors consider the small share of the narrowing in the data the likely reason, less than 2% of the values that the network had to predict [Iyer et al. 2023, Considerations of neural network design]. When the radius was trained in a separate step, the error of the radius at the narrowing fell from 0.93 to 0.12 mm [Iyer et al. 2023, Multi-stage versus single-stage reconstruction performance] on average. Lecture 4 §7 calculates the share of a missed narrowing in a training loss, and shows that it is probably not the only reason.

**To remember.** When a paper claims that its method is useful for narrowings, look for the diameter at the narrowest place. If it is missing, no overlap score replaces it.

### Reporting a diameter error

The narrowest diameter is measured along the centreline in both shapes, and the two values are subtracted. Three quantities describe the differences over many narrowings. The mean difference, the *bias*, shows whether a method draws narrowings systematically too wide. The standard deviation shows the spread of the single differences. The limits of agreement combine both: mean minus and plus 1.96 standard deviations. If the differences are normally distributed, about 95% of the single measurements lie between these limits.

For a method with a bias of 0.05 mm and a standard deviation of 0.20 mm, the limits are −0.34 and +0.44 mm. In the running example an error of 0.15 mm already matters. To keep 95% of the errors within this range, the standard deviation would have to be about 0.08 mm, even without a bias. For the short diameter, measured from two views on patients and compared with images from inside the artery, Lecture 2 §5 derives a spread of 0.3 to 0.4 mm, four to five times as much. The text and the tables of the study behind it do not state this spread. Lecture 2 §5 calculates it from the published standard deviations and correlations, and it holds for single positions along the whole vessel and not for the narrowest place.

> **Calculation.** Limits of agreement: Invented values: 0.05 − 1.96 × 0.20 = −0.34 mm and 0.05 + 1.96 × 0.20 = +0.44 mm; Spread that keeps 95% of single errors within 0.15 mm, without a mean error: 0.15 ÷ 1.96 = 0.08 mm

The average over all places of a vessel is no substitute. The study mentioned above also reconstructed 500 simulated trees, which had served to choose the size of the network as well [Iyer et al. 2023, Considerations of neural network design]. The root mean square error of the radius over the whole vessel was 0.16 mm [Iyer et al. 2023, Reconstruction of coronary trees], and the mean absolute error at the narrowest place was 0.27 mm [Iyer et al. 2023, Reconstruction of coronary trees]. The authors conclude that the error is larger at the narrowing, above all if more than 70% of the diameter is lost [Iyer et al. 2023, Reconstruction of coronary trees]. The two numbers have to be compared with care, since they are different kinds of average, and the paper is not clear on the second one: its text speaks of an error of the radius found when comparing diameters, and a table lists it as an error of the radius. If it refers to the diameter, the error of the radius would be only about 0.14 mm.

Finally, some narrowings are not measured wrongly but missed, and some are invented. Both belong in the report as counts, with the rule by which a narrowing was considered found. Otherwise a method that misses the most severe ones improves its own mean error by leaving them out.

**To remember.** Report bias, spread, and the number of missed and invented narrowings, all at the narrowest place. The bias alone looks good when errors in both directions cancel.

## 6. Data and labels

**In short.** The public 3D sets of coronary arteries read for this lecture contain CT volumes with labels, but no X-ray angiograms of the same patients. The public sets of X-ray angiograms contain no 3D reference. The labels of the largest set agree poorly with newer and more careful ones, which limits what its scores say about the anatomy.

A score is only as informative as the reference behind it. For reconstruction from X-ray images, the ideal case would be a patient with two angiograms and an exact 3D model of the same artery in the same phase of the heartbeat. The public data provide parts of this combination.

### Public data sets

The table lists the coronary sets that the methods of Lectures 4 to 7 use or could use.

| Data set                              | Content                  | Cases                                                                                                                         | Label                                                                                                                                    |
|:--------------------------------------|:-------------------------|:------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------|
| ImageCAS (Zeng et al. 2022)           | CT volumes               | 1000 [Zeng et al. 2022, I Introduction]                                                                                       | masks by two radiologists [Zeng et al. 2022, III ImageCAS Dataset]                                                                       |
| ImageCAS-X (Bransby et al. 2026)      | CT volumes from ImageCAS | 800 [Bransby et al. 2026, Abstract]                                                                                           | new masks, centrelines, and segments, and a second analyst for 160 test cases [Bransby et al. 2026, Annotation Protocol, ‘Data Subsets’] |
| ASOCA (Gharleghi et al. 2022)         | CT volumes               | 20 normal and 20 diseased [Gharleghi et al. 2022, Abstract], and 20 for testing [Gharleghi et al. 2022, Background & Summary] | masks by three experts, combined by vote [Gharleghi et al. 2022, Abstract], not published for the 20 test volumes                        |
| ARCADE (Popov et al. 2024 (ARCADE))   | single X-ray images      | 1500 for each of two tasks [Popov et al. 2024 (ARCADE), Abstract]                                                             | segments and narrowings in 2D                                                                                                            |
| CADICA (Jiménez-Partinen et al. 2024) | X-ray films              | 668 films of 42 patients [Jiménez-Partinen et al. 2024, Section 3.1 Patient Selection]                                        | rectangles around lesions [Jiménez-Partinen et al. 2024, Section 3.3 Label Protocol]                                                     |

The first three sets have a 3D label and their descriptions mention no X-ray angiograms of the same patients. The last two have real X-ray images and no 3D reference. This statement covers the descriptions that we read and not all existing data. For arteries of the brain the situation differs. A public set from Ljubljana contains two X-ray images and a 3D rotational scan for each of ten patients [Gopalakrishnan et al. 2025b, Section 4 Patient-specific networks in 5 minutes]. Such a pair is easier to obtain in the brain, where the arteries hardly move.

As a consequence, coronary methods are usually trained and scored on X-ray images that were computed from the CT volumes or from their labels (§7). Real angiograms appear in a few papers. There the result is usually checked by projecting it back into the images. One study compares it with the model of a commercial program, which was computed from the same images (see Lecture 4 §6). Projecting back shows only that the model fits the images, which many wrong shapes do as well (see Lecture 1 §6).

**To remember.** When a paper reports a 3D score for real coronary angiograms, look for the origin of the 3D reference. In the public sets described here there is none.

### Quality of the labels

The authors of ImageCAS-X drew new labels for 800 volumes of ImageCAS and compared the old labels with them, without stating for how many of the volumes. The old ones reached a Dice of 41.8 and a clDice of 78.2 [Bransby et al. 2026, Quantitative Results, ‘Inter-observer variability’] (both in percent). For comparison, the two analysts of the new labels agreed with a Dice of 92.8 and a clDice of 95.4 [Bransby et al. 2026, Quantitative Results, ‘Inter-observer variability’]. We read the pair of values as follows: the old and the new labels agree better on the course of the vessels than on their outline. The course is not exact either. The centrelines lie 2.23 mm apart on average [Bransby et al. 2026, Quantitative Results, ‘Inter-observer variability’], against 0.53 mm for the two analysts [Bransby et al. 2026, Quantitative Results, ‘Inter-observer variability’]. In addition, clDice accepts a centreline anywhere inside the other mask, so that a mask drawn too wide can raise it. The authors also show plaque, lung vessels, and veins that were labelled as coronary arteries [Bransby et al. 2026, Figure 7].

It would be wrong to read the 41.8 as an upper limit for every method that uses ImageCAS. In the tests of most methods of this series, the X-ray images are computed from the old labels, and the result is compared with the same labels. The label is then the exact truth for these images, and a perfect method would reach a Dice of 100. What the poor labels limit is the meaning of the score. The method was tested on the shapes in the labels, with their widths and their false vessels, and these differ from the shapes of the arteries. The disagreement does lower the score of a method that learns from the old labels and is then compared with the new ones.

The new labels have limits too. The two analysts corrected the same automatic starting result [Bransby et al. 2026, Quantitative Results, ‘Comparison between automated methods and human analysts’], so their agreement is probably higher than that of two independent ones. And 200 scans were excluded, most of them because of motion or step artefacts [Bransby et al. 2026, Annotation Protocol, ‘Image Quality’].

**To remember.** Distinguish the score from its meaning. Labels of poor quality do not limit the Dice in a test that is simulated from them, but the result then describes the labels and not the arteries.

### Several measures in one benchmark

The benchmark of ImageCAS-X shows that a ranking depends on the measure. It compares methods that find the arteries in a CT volume, a task in which the complete volume is given, unlike reconstruction from two X-ray images. Several measures were calculated for the same 160 cases, so their rankings can be compared directly.

**Figure 5.** **Methods with nearly the same Dice differ several times in their Betti number error.** Each point is a method, scored against the new labels. The green point is the second analyst. *Try:* change the vertical axis to the 95th percentile distance, in which the ranking differs again. *Simplified:* means over the test cases, without their spread.

Two of the methods are nnU-Net, a general network for the segmentation of medical images, and CAS-Net, a network for coronary arteries. They have a Dice of 89.8 [Bransby et al. 2026 (benchmark page), Benchmark] and of 91.2 [Bransby et al. 2026 (benchmark page), Benchmark], a difference of 1.4 points. Their mean Betti number errors are 5.6 and 1.9. For the second analyst the error is 0.4 [Bransby et al. 2026 (benchmark page), Benchmark]. Judged by Dice alone, both methods are close to the analyst. Judged by the number of pieces and loops, both are far away. The methods were run by the authors of the data set, who wrote three of them again from the published descriptions [Bransby et al. 2026, Benchmark]: ADE-HTL, 3D-FFR-UNet, and the method of ImageCAS. For these three, a low score may also come from the rewriting.

**To remember.** Compare each score with the agreement of two analysts for the same score. A method can be close to a human in overlap and far from one in connection.

## 7. Simulated X-ray images

**In short.** X-ray images for training and testing are usually computed from CT volumes. If the same program with the same simplifications makes both, the test does not show how a method copes with real images. A second, more complete simulation or real images are needed for that.

A program that computes X-ray images from a volume follows each ray and adds up the attenuation along it. The result is called a digitally reconstructed radiograph (DRR). It gives thousands of image pairs with an exact 3D truth, which no hospital can provide. The price is that every simplification of the program becomes part of the test.

### Differences from real images

Real images differ from simple simulations in several ways. The simplest programs assume a single X-ray energy and no scattered radiation, whereas both effects are present in a real image (see Lecture 1 §4). Several coronary methods go further and use only the projected vessel mask [Ren et al. 2026, Section 1 Introduction], in which bone, the catheter, and the background do not appear. A few studies keep the background. Two are described in Lecture 5 §5. Another adds the vessels to the attenuation of the surrounding tissue from the CT volume [Wang et al. 2026, IV-B Implementation Details, ‘IV-B 2 Projection Simulation’]. The geometry is usually exact in a simulation, and both views show the heart at the same moment. In a hospital neither is true. Lecture 4 §1 describes what single methods do about these differences.

A test in which the images are made and inverted with the same model is called an inverse crime. The errors of the model then cancel, and the score is better than it would be with real data. A network that was trained on images from one program and tested on other images from the same program is in the same position, even if the patients are different. New patients test whether the method generalises to other shapes. They do not test whether it generalises to other images.

Whether training on simulated images suffices is an empirical question, and the answer depends on the effort put into the simulation. A program that includes scatter and noise was used to train networks that find landmarks in images of the pelvis. By the report of its authors, they worked on clinical images without further training [Unberath et al. 2018, Abstract]. For coronary angiograms we know only one small test, and it covers less. DeepCA was trained on simulated images and applied to eight patients [Wang et al. 2024 (DeepCA), Section 4.1 Datasets]. Their angiograms were first reduced to masks of the vessels [Wang et al. 2024 (DeepCA), Section 4.1 Datasets], so the test concerns the shapes and the geometry, and not scatter, noise, or the background. Since the true trees are unknown, the result could be compared only with the images (see Lecture 4 §3).

**To remember.** List what differs between the training and the test images: the patients, the program, the geometry, and the background. A property that is the same in both has not been tested.

Programs that compute X-ray images

| Program                                                            | What it computes                                                                                                                      | Gradients                                                  |
|:-------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------|
| TIGRE (Biguri et al. 2016)                                         | projection and back projection on a graphics card [Biguri et al. 2016, Abstract], with many reconstruction methods (see Lecture 2 §6) | not mentioned in the text read                             |
| CTorch (Jiang et al. 2025)                                         | cone beam and fan beam [Jiang et al. 2025, Abstract], with four ways to compute a projection [Jiang et al. 2025, Abstract]            | yes, in PyTorch                                            |
| DiffDRR (Gopalakrishnan and Golland 2022)                          | the exact path of a ray through the voxels, written as tensor operations [Gopalakrishnan and Golland 2022, Abstract]                  | yes, also for the position of the C-arm (see Lecture 8 §1) |
| DeepDRR (Unberath et al. 2018)                                     | several materials, estimated scatter, and noise [Unberath et al. 2018, Abstract]                                                      | not mentioned in the text read                             |
| gVirtualXray (Pointon et al. 2023 (abstract, authors’ repository)) | images of surfaces, with several energies [Pointon et al. 2023 (abstract, authors’ repository), ¶36]                                  | not mentioned in the text read                             |

For gVirtualXray, the authors compared an image of a body phantom with a Monte Carlo simulation, which follows single photons. The text read does not say whether scatter was included. The mean absolute percentage error was 3.12% [Pointon et al. 2023 (abstract, authors’ repository), ¶12], and the time was 23 milliseconds against 10 days [Pointon et al. 2023 (abstract, authors’ repository), ¶12]. The conclusion is limited to cases in which scatter can be ignored [Pointon et al. 2023 (abstract, authors’ repository), ¶13]. The text read, an abstract, mentions no vessels with contrast agent.

## 8. A protocol for papers

**In short.** Since each measure leaves something out, a reconstruction should be reported in five groups: overlap, surface, connection, the clinical quantity, and conditions such as cost and robustness. This grouping is a proposal of this lecture. Every number needs the count of patients and the spread between them.

The previous sections lead to a small set of questions for every paper on reconstruction. They are collected here as a protocol, which can serve for reading a paper and for planning an evaluation.

### Five groups

The grouping is our proposal and not an established standard. Its parts come from the recommendations and benchmarks cited above.

1.  **Overlap.** Dice, calculated for each case and then averaged, and also by width of the vessel or by segment (§1).
2.  **Surface.** A mean distance and HD95 in millimetres, with the library, its version, the voxel size, and any alignment (§3).
3.  **Connection.** clDice with its two parts, and the numbers of pieces and loops on whole volumes (§4).
4.  **Clinical quantity.** The diameter at the narrowest place with bias, spread, and missed narrowings (§5), and, where the model is used for a pressure ratio, the error of this ratio against a measured one (see Lecture 9 §4).
5.  **Conditions.** Run time and memory, the data and the program that made the images (§7), the effect of a smaller angle between the views and of errors in the geometry, and, if the method states a confidence, its calibration.

Papers need not report every item. They should say which groups are left out and why, because a missing group is otherwise read as a group without problems. PSNR and SSIM are not on the list for volumes, for the reasons of §2.

**To remember.** Go through the five groups before you believe a summary. A claim can be stronger than its evidence only in a group that the paper did not measure.

### The protocol applied to a claim

Consider an invented abstract: “Our method reconstructs coronary arteries from two views with a Dice of 0.94 on ImageCAS and is suitable for the assessment of narrowings.” The images are the projections of the vessel masks, at right angles to each other, with exact geometry.

- **Overlap.** The Dice is an average over the whole tree. A narrowing that is missed in every patient would be compatible with it (§5).
- **Surface and connection.** Nothing is reported. Stray pieces and gaps would remain unnoticed (§3, §4).
- **Clinical quantity.** The claim concerns narrowings, and no diameter is reported. This group is missing although the claim rests on it.
- **Conditions.** The images contain no background and no motion, and only one angle was tested (§7). The labels are those of ImageCAS (§6).

The Dice of 0.94 is not wrong. It supports a smaller claim: the method recovers most of the volume of labelled vessels from ideal projections of these labels. For the second half of the sentence the paper would need a diameter error at narrowings and a test with realistic images.

**To remember.** Rewrite a claim so that it contains only what was measured. The distance between this sentence and the abstract shows which experiment is missing.

### Cases, spread, and tests

A mean score comes from a limited number of patients, and another selection of patients would have given another mean. Three points decide how much a difference between two methods is worth.

**The unit is the patient.** Slices, segments, or views of one patient resemble each other, so they do not count as independent cases. Recommendations for image analysis ask that a score is calculated for each image first and then combined over the images [Metrics Reloaded (consortium recommendations), Metrics Reloaded addresses all three types of metric pitfalls, ‘Semantic segmentation (Se…], and they name several images of one patient or data from several hospitals [Reinke et al. 2023, A common taxonomy enables domain-agnostic categorization of pitfalls, ‘\[P3\] Pitfalls rela…] as a structure that is often ignored. Take ten patients whose scores spread by 13 points, with 50 slices each. The mean is uncertain by about 4 points. If all 500 slices were counted as independent, the calculated uncertainty would be seven times smaller, without any new information. The extreme case occurs in the literature: a study of CT from few simulated views, to which Lecture 7 §4 returns, tests each of its two data sets on images of a single patient [Shi et al. 2026, Section 3 Results].

> **Calculation.** Uncertainty of a mean from ten patients: Counted by patients: 13 ÷ √10 = 4.1 points; Counted by 500 slices as if they were independent: 13 ÷ √500 = 0.6 points; Ratio: √(500 ÷ 10) = 7.1

**A mean needs a spread, and the kind has to be named.** The standard deviation describes how much single patients differ. The standard error describes how uncertain the mean is, and it is smaller by the square root of the number of cases. In one table for 75 test cases, all of them right coronary arteries reconstructed from two simulated views, the authors of a new method report a Dice of 66.92 with a standard error of 1.50 [Ren et al. 2026, Table 2] for their method and 68.76 with 0.70 [Ren et al. 2026, Table 2] for another one. In the same table their method has the best clDice and the smallest distance between the centrelines [Ren et al. 2026, Section 4.2 RCA and LCA Reconstruction]. The 95% intervals of the two means of the Dice are 64.0 to 69.9 and 67.4 to 70.1. That they overlap does not decide which method is better, because both were tested on the same cases. The single cases of the new method spread by 13 points. Read as a standard deviation, the 1.50 would suggest a method that works equally well for everyone.

> **Calculation.** Intervals from standard errors: 66.92 ± 1.96 × 1.50 = 64.0 to 69.9; 68.76 ± 1.96 × 0.70 = 67.4 to 70.1; Spread of single cases, from the standard error: 1.50 × √75 = 13.0, and 0.70 × √75 = 6.1

**Methods should be compared case by case.** Two methods that were tested on the same patients share the easy and the difficult ones. A paired test uses the difference for each patient, which often spreads less than the scores themselves. In the benchmark of §6, tests were made with the patient as the unit [Bransby et al. 2026, Statistical Measures]. CAS-Net had the best Dice, and ADE-HTL, which the authors of the benchmark had written again and call the next best method, although others have a higher Dice, had the lowest Betti number error, 1.5 [Bransby et al. 2026 (benchmark page), Benchmark] against 1.9. The two differed in Dice and in the Betti number error, but not detectably in HD95 [Bransby et al. 2026, Quantitative Results, ‘Comparison between automated methods and human analysts’]. A test of this kind answers whether a difference is more than chance. Whether it matters is a separate question, which needs a scale such as the 0.15 mm of the running example.

**To remember.** Count the patients, and check whether ± is a standard deviation or a standard error. With 75 cases the two differ by a factor of almost nine.

What a rerun changes

Authors of a new method often run older methods again for their comparison. The values then differ from those of the original paper. Three examples show how much, and which conditions changed. In all of them the later run was made by the authors of a newer method, who compared it with their own. All coronary values in the table were measured on simulated images. DeepCA is a network that was trained on pairs of simulated images and volumes, and it repairs a first volume computed by back projection (see Lecture 4 §3). VPAL fits a network to the images of a single patient (see Lecture 5 §4). 3DGR-CAR describes the artery by many small blobs of attenuation and fits these to the images, after a trained network has proposed where the blobs start [Fu et al. 2024, Section 2 Methods] (see Lecture 6 §5).

| Method                                       | In its own paper                                                                                                | In a later paper                                                                                                                                                      | What differed                                                                                                                                                                                                                                                                                                                                                      |
|:---------------------------------------------|:----------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **DeepCA**, right coronary artery, two views | 64.2% overlap with a tolerance of 1 mm [Wang et al. 2024 (DeepCA), Table 2], after rigid alignment              | Dice of 58 to 63% [Meng et al. 2026, Table 1] for four angles on ImageCAS and 73 to 76% [Meng et al. 2026, Table 1] on ASOCA, and of 63.5% [Ren et al. 2026, Table 2] | the measure, the data for training (75% of 879 trees [Wang et al. 2024 (DeepCA), Section 4.1 Datasets], fine-tuning on 75% of 40 volumes [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Baselines, Metrics, and Implementation’], and 600 trees [Ren et al. 2026, A.1 Dataset and Target-Construction Details]), motion of the second view, and voxel size |
| **3DGR-CAR**, two views                      | “Masked” Dice of 70% [Fu et al. 2024, Table 1] on 20 test cases [Fu et al. 2024, Section 3.1 Setup] of ImageCAS | Dice of 37% [Ren et al. 2026, Table 2] for the right artery, on 75 cases                                                                                              | parts of the program, which were missing and were written again [Ren et al. 2026, A.3 Implementation Details and Ablation Studies, ‘A.3.3 Comparison-Method Adaptation, Eva…], new training data, vessel masks as input, another grid, and possibly the measure, since the first paper calls its Dice “masked” and we found no description of the mask             |
| **VPAL**, arteries of the brain, 30 views    | Chamfer distance between the surfaces of 1.30 mm [Liu et al. 2024a, Table 4] for 15 patients                    | 1.79 mm [Liu et al. 2024c, Table 2] for 15 patients [Liu et al. 2024c, Section 4.1 Experimental Settings]                                                             | possibly the patients, and the thresholds for the surfaces, 0.04 for the reference and 0.01 for the result [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.4 Evaluation Metrics’] in the first paper, and 0.025 and 0.008 [Liu et al. 2024c, Section 4.1 Experimental Settings]                                                                         |

None of the papers isolates the cause of the difference, so we cannot say which condition was responsible. For DeepCA, the similar numbers 64.2 and 63.5 do not confirm each other, because the first allows a tolerance of 1 mm and the second does not. Ren et al., who ran DeepCA and 3DGR-CAR again, state that their run was not meant to reproduce the original results [Ren et al. 2026, A.3 Implementation Details and Ablation Studies, ‘A.3.3 Comparison-Method Adaptation, Eva…].

The grid of the comparison can also change a score. One paper calculated all scores on a grid of 80 voxels a side [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Baselines, Metrics, and Implementation’] and reported a Dice of 0.78 to 0.92 [Meng et al. 2026, Table 1] on ImageCAS. When its results were enlarged and compared with volumes of 256 voxels a side, the same method reached 0.71 [Meng et al. 2026, Section 3.2 Results], for an angle that is not stated. The table of this paper also compares unlike cases: the older DeepCA was scored on right coronary arteries only [Meng et al. 2026, Section 3.2 Results], for which it was designed [Meng et al. 2026, Section 3.1 Experimental Settings, ‘Baselines, Metrics, and Implementation’], and the other methods on both sides.

**To remember.** Compare methods within one table, and never across papers. Within the table, check whether the older method was trained and adjusted with the same care as the new one.

Calibration of a stated confidence

Some methods return a probability for each voxel. The probability is *calibrated* if it agrees with the observed frequency: of all voxels with a stated probability of 0.8, 80% should lie in a vessel. The expected calibration error (ECE) sorts the predictions into groups of similar confidence and averages the size of the difference between the stated and the observed share, without its sign and weighted by the size of the groups [Guo et al. 2017, Section 2 Definitions, ‘Expected Calibration Error (ECE)’].

Take ten voxels that a method assigns to a vessel. For five of them the stated probability is 0.95, and four are right. For the other five it is 0.65, and two are right. The ECE is 0.20, and the method is too confident in both groups.

> **Calculation.** Calibration error of ten voxels: First group: stated 0.95, correct 4 ÷ 5 = 0.80, difference 0.15; Second group: stated 0.65, correct 2 ÷ 5 = 0.40, difference 0.25; Each group holds half of the voxels: 0.5 × 0.15 + 0.5 × 0.25 = 0.20

In a volume with a vessel tree, almost all voxels are background that a method recognises with high confidence. An ECE over the whole volume is then close to 0 for the same reason as in §2. It is more informative for voxels near a vessel, or for whole branches.

## 9. Summary

**In short.** Each score counts one property of a reconstructed tree: shared volume, voxel errors, distance, length, or the number of pieces. None of them replaces the diameter at the narrowing. The reference and the simulated images decide what a score means, and the number of patients decides how certain it is.

- **Overlap.** Dice counts volume. In the invented tree, a branch with an eighth of the length costs about 1% of the score.
- **Image quality.** PSNR and SSIM count all voxels, including the background. An empty volume reaches almost 32 dB and an SSIM of 0.99 for the invented tree. Its PSNR is higher than that of the complete tree moved by more than 1.03 mm at right angles to its plane.
- **Distances.** The largest distance shows stray pieces, and the mean shows the ordinary error. HD95 needs the name of the library. An alignment before scoring removes errors of position.
- **Connection.** clDice counts length, and Betti numbers count pieces and loops. Neither registers a wrong width.
- **Diameter.** A missed narrowing leaves a Dice of 0.96 in the invented tree, and more in a longer one. The error of the narrowest diameter needs its own report, with bias, spread, and missed cases.
- **Data.** The coronary sets read here have either a 3D label or real X-ray images. Labels of poor quality do not limit a score that was simulated from them, but they limit its meaning.
- **Simulation.** A method that is trained and tested with the same program has not been tested on other images.
- **Protocol.** Five groups cover overlap, surface, connection, the clinical quantity, and conditions. The patient is the unit of every average and every test.

When the next lectures quote a score, three questions apply: what does it count, what was the reference, and which fault would it not have noticed?

## 10. Open questions

- **How can a 3D model of a real coronary artery be checked?** CT and X-ray angiography of the same patient would provide a reference, but the two are recorded at different times, and the arteries do not have exactly the same shape and width in both. The authors of one method name such pairs, or a judgement by experts, as possible ways [Ren et al. 2026, Section 5 Discussion and Conclusion].
- **Which score predicts an error of the pressure ratio?** The diameter at the narrowing is the obvious candidate. We found no paper that compares several scores of reconstructed coronary trees by how well they predict this error.
- **How should missed and invented narrowings be counted?** A rule is needed for when two narrowings are the same. It would have to include their position along the vessel and a smallest severity, and the papers read do not share one.
- **How much does the program that makes the images matter?** Training and testing with two different programs would answer this for coronary arteries. It needs no new patient data.

## 11. Check yourself

**Explain**

1.  Why can an empty volume have a higher PSNR than a volume with a complete tree that shares no volume with the true one? Does it also happen while the two trees still overlap?
2.  The old labels of ImageCAS have a Dice of 41.8 against new ones. Why does this not limit the Dice of a method that is tested on images simulated from the old labels?
3.  The missed narrowing of §5 is compared once over 10 mm and once over 80 mm of the main vessel. Which of these values change, and why: Dice, the mean distance, the largest distance, and the error of the narrowest diameter?

**Estimate**

4.  A tree has a volume of 900 mm³. A branch of 1 mm in diameter and 30 mm in length is missing, and the rest is perfect. How large is the Dice?
5.  Vessels fill one thousandth of a cube, with values of 1 inside and 0 outside. What is the PSNR of an empty volume, and what does it become if the cube has twice the volume with the same vessels?

**Diagnose**

6.  A reconstruction has a Dice of 0.93, a clDice with precision 0.99 and sensitivity 0.72, and a Betti number error of 0. What is probably wrong with it?
7.  A second one has an HD of 24 mm, an HD95 of 0.4 mm, and a mean distance of 0.3 mm. What do you expect to see?
8.  A third one has a Dice of 0.35 before a rigid alignment and of 0.90 after it. Name two causes, and one use for which the second value is misleading.

**Decide**

9.  A group wants to show that its method can replace a catheter measurement of narrowings. Which two of the five groups do you check first, and what do you ask for in each?
10. A new method reaches a Dice of 72% and an older one 65%, both on 20 patients. The value for the older one was taken from its own paper. Would you accept the conclusion that the new method is better?
11. In a table, a method has a Dice of 0.85 ± 0.02 on 100 patients. Why do you need to know what ± means before you use the method for a single patient?

**For the Research depth**

12. Two papers report HD95 values of 0.3 and 10 mm for similar trees. Which question do you ask before you compare the methods?
13. A prediction has a clDice of 0.995 with its label. Does it have the same number of pieces?

Answers

1.  The empty volume is wrong only in the voxels of the true tree. The displaced tree is wrong there and in the voxels where it was drawn, so its squared error is twice as large, which costs 3 dB. A smaller shift is enough: as soon as the trees share less than half of their volume, the displaced tree has more wrong voxels than the empty volume. In the invented tree this happens at 1.03 mm if it is moved at right angles to its plane (§2).
2.  In this test the images and the reference come from the same labels, so a perfect method reproduces the labels and reaches 100. The poor labels limit what the score says about the arteries (§6).
3.  Dice and the mean distance improve, because they average over the compared vessel, and the additional 70 mm are perfect. The largest distance stays at 0.9 mm and the error of the diameter at 1.8 mm. Of these two, only the second states the place: a larger fault anywhere else would replace the largest distance (§3, §5).
4.  The branch has π ÷ 4 × 1² × 30 = 23.6 mm³. The Dice is 2 × 876.4 ÷ (900 + 876.4) = 0.987 (§1).
5.  10 × log10(1000) = 30 dB. In the larger cube the share is halved and the value rises to 33 dB, although nothing about the vessels has changed (§2).
6.  The low sensitivity shows that more than a quarter of the length of the tree is missing. The high Dice shows that the missing vessels are thin. Since the number of pieces is right, whole branches are missing up to their ends, and not parts in the middle (§1, §4).
7.  A small piece far from the vessels, with fewer than 5% of the surface points, and otherwise a good reconstruction (§3).
8.  The pose of the C-arm may be wrong, or the patient may have moved between the views. A deliberate choice of another coordinate system is possible too. The second value is misleading if the model is to be laid over a live image (§3).
9.  The clinical quantity: the error of the narrowest diameter with bias, spread, and missed narrowings. And the conditions: real images or at least a simulation with motion and background, because catheter measurements are made in patients (§5, §8).
10. No. The patients, the voxel size, the threshold, and the training may differ between the papers. Ask for both methods on the same patients, with a paired comparison, since 20 cases with a spread of several points leave the difference uncertain (§8).
11. If it is a standard deviation, single patients lie mostly between 0.81 and 0.89. If it is a standard error, single patients spread by 0.02 × √100 = 0.2, and some results are poor (§8).
12. Which library and which definition were used. The same reconstruction can have both values if one definition pools the distances and the other takes the larger of the two directions (§3).
13. Not necessarily. A gap of 1.5 mm in a tree of 160 mm leaves a clDice of 0.995 and adds a piece. Only the count of the pieces answers the question (§4).

## 12. Limits of the evidence

**In short.** The behaviour of the measures was calculated on an invented tree and can be checked. The evidence on real coronary arteries is mostly evidence on CT labels and on images simulated from them. Several sources are preprints, and most methods were tested by their own authors.

The statements on what each score counts follow from its definition. The numbers of the running example hold for one invented tree, with straight vessels and one fault at a time. In a real tree the faults occur together, and the values depend on its size. Four limitations concern the rest.

- **One benchmark.** The comparison of Dice with the number of pieces and loops comes from a single preprint, by the authors of the data set. It concerns the segmentation of CT volumes. For reconstructions from X-ray images we found no comparison with as many measures.
- **The descriptions read.** That no public coronary set pairs X-ray images with a 3D truth is our reading of five descriptions. Other sets may exist.
- **Reruns.** The three examples show that values change between papers. They do not show why.
- **Diameters.** The study with an error at the narrowing used simulated vessels. Results on patients are in Lecture 2 §5.

The recommendation to use several measures is supported by two large collections of expert advice on image analysis. The five groups and the choice of measures within them are our own.

**To remember.** Use the calculated examples to understand the measures, and the published values only with their conditions. The numbers of the invented tree are no thresholds for a good reconstruction.

Table of evidence

| Result                                                      | Source                                     | Kind of evidence                                      | Cases                                             | Checked against                              |
|:------------------------------------------------------------|:-------------------------------------------|:------------------------------------------------------|:--------------------------------------------------|:---------------------------------------------|
| All scores of the invented tree                             | our calculations                           | geometry, voxels of 0.125 mm, and of 0.78 mm for SSIM | 1 invented tree                                   | formulas where they exist                    |
| Dice and SSIM of coronary volumes from two views            | Fu et al. 2024                             | simulated images, own method                          | 20 test cases                                     | CT labels                                    |
| PSNR of views and of the volume                             | Zha et al. 2024                            | simulated CT, various objects, not vessels            | see Lecture 6 §2                                  | known volumes                                |
| Largest and mean distance in coronary CT                    | Zeng et al. 2022                           | segmentation of CT, by the authors of the data        | test cases of ImageCAS                            | CT labels                                    |
| Error of the radius at narrowings                           | Iyer et al. 2023                           | simulated vessels, own method                         | 150 shapes made from 10 single vessels, 500 trees | known shapes                                 |
| Quality of the old labels, agreement of analysts, benchmark | Bransby et al. 2026, preprint and web page | patients, CT                                          | 160 test cases, for the old labels not stated     | new labels                                   |
| Term for connection in a reconstruction                     | Cafaro et al. 2024                         | simulated images, arteries of the brain, own method   | 70 test cases                                     | known volumes                                |
| Comparison of four reconstruction methods                   | Ren et al. 2026, preprint                  | simulated masks, own method among them                | 75 test cases for each side                       | CT labels                                    |
| Scores on two grids                                         | Meng et al. 2026, preprint                 | simulated images, own method                          | 40 volumes for each of two CT sets                | CT labels                                    |
| Overlap with tolerance                                      | Wang et al. 2024                           | simulated images with motion, own method              | 10% of 879                                        | CT labels, after alignment                   |
| Surface distances from 30 views                             | Liu et al. 2024, two papers                | cerebral arteries of patients                         | 15 in each table                                  | reconstruction of the scanner from all views |
| Simulated training images in the clinic                     | Unberath et al. 2018, abstract             | pelvis, landmarks                                     | not stated in the abstract                        | clinical images                              |
| Speed and error of a simulator                              | gVirtualXray, abstract                     | phantom of the body, no vessels mentioned             | 1                                                 | Monte Carlo simulation                       |

## Further reading

- “Metrics Reloaded”: recommendations of a large group of experts for choosing measures by the task, with the reasons for each choice (Metrics Reloaded (consortium recommendations)).
- Reinke et al. (2023): a catalogue of the pitfalls of common measures, with drawings for each (Reinke et al. 2023).
- Shit et al. (2020): the definition of clDice, with the theorem and the loss (Shit et al. 2020).
- Bransby et al. (2026): new labels for ImageCAS, and a benchmark with overlap, distance, and connection side by side (Bransby et al. 2026).
- Iyer et al. (2023): a reconstruction of coronary arteries that reports its error at the narrowest place (Iyer et al. 2023).

## References

- Biguri et al. 2016. TIGRE: a MATLAB-GPU toolbox for CBCT image reconstruction. https://doi.org/10.1088/2057-1976/2/5/055010
- Bransby et al. 2026. ImageCAS-X: a dataset and benchmark for coronary artery segmentation and centerline extraction in coronary CT angiography. https://arxiv.org/abs/2608.30404
- Bransby et al. 2026 (benchmark page). ImageCAS-X: A dataset and benchmark for validating coronary vessel segmentation and centerline extraction in computed tomography angiography. https://kitbransby.github.io/ImageCAS-X/
- Cafaro et al. 2024. Two Projections Suffice for Cerebral Vascular Reconstruction. https://papers.miccai.org/miccai-2024/paper/1481_paper.pdf
- DeepMind surface-distance, metrics.py (commit ab4f900). surface-distance/surface_distance/metrics.py at ab4f900a207aece549bc9befb19d8904f302a99f · google-deepmind/surface-distance. https://github.com/google-deepmind/surface-distance/blob/ab4f900a207aece549bc9befb19d8904f302a99f/surface_distance/metrics.py
- Fu et al. 2024. 3DGR-CAR: Coronary artery reconstruction from ultra-sparse 2D X-ray views with a 3D Gaussians representation. https://arxiv.org/abs/2410.00404
- Gharleghi et al. 2022. Computed tomography coronary angiogram images, annotations and associated data of normal and diseased arteries. https://arxiv.org/abs/2211.01859
- Gopalakrishnan and Golland 2022. Fast Auto-Differentiable Digitally Reconstructed Radiographs for Solving Inverse Problems in Intraoperative Imaging. https://arxiv.org/abs/2208.12737
- Gopalakrishnan et al. 2025b. Rapid patient-specific neural networks for intraoperative X-ray to volume registration. https://arxiv.org/abs/2503.16309
- Guo et al. 2017. On Calibration of Modern Neural Networks. https://arxiv.org/abs/1706.04599
- Iyer et al. 2023. A multi-stage neural network approach for coronary 3D reconstruction from uncalibrated X-ray angiography images. https://pmc.ncbi.nlm.nih.gov/articles/PMC10579444/
- Jiang et al. 2025. CTorch: PyTorch-Compatible GPU-Accelerated Auto-Differentiable Projector Toolbox for Computed Tomography. https://arxiv.org/abs/2503.16741
- Jiménez-Partinen et al. 2024. CADICA: a new dataset for coronary artery disease detection by using invasive coronary angiography. https://arxiv.org/abs/2402.00570
- Kirchhoff et al. 2024. Skeleton Recall Loss for Connectivity Conserving and Resource Efficient Segmentation of Thin Tubular Structures. https://arxiv.org/abs/2404.03010
- Liu et al. 2024a. 3D Vessel Reconstruction from Sparse-View Dynamic DSA Images via Vessel Probability Guided Attenuation Learning. https://arxiv.org/abs/2405.10705
- Liu et al. 2024c. 4DRGS: 4D Radiative Gaussian Splatting for Efficient 3D Vessel Reconstruction from Sparse-View Dynamic DSA Images. https://arxiv.org/abs/2412.12919
- MedPy 0.5.2, metric/binary.py. medpy/medpy/metric/binary.py at 0.5.2 · loli/medpy. https://github.com/loli/medpy/blob/0.5.2/medpy/metric/binary.py
- Meng et al. 2026. Multi-Stage NeRF for Efficient 3D Coronary Artery Reconstruction from Two Narrow-Angle Angiographic Projections. https://arxiv.org/abs/2609.15550
- Metrics Reloaded (consortium recommendations). Metrics Reloaded: Recommendations for image analysis validation. https://pmc.ncbi.nlm.nih.gov/articles/PMC11182665/
- MONAI 1.6.2, hausdorff_distance.py. MONAI/monai/metrics/hausdorff_distance.py at 1.6.2 · Project-MONAI/MONAI. https://github.com/Project-MONAI/MONAI/blob/1.6.2/monai/metrics/hausdorff_distance.py
- Popov et al. 2024 (ARCADE). Dataset for Automatic Region-based Coronary Artery Disease Diagnostics Using X-Ray Angiography Images. https://doi.org/10.1038/s41597-023-02871-z
- Reinke et al. 2023. Understanding metric-related pitfalls in image analysis validation. https://arxiv.org/abs/2302.01790
- Ren et al. 2026. PPCAR-Net: Projection-Refined Parametric 3D Coronary Artery Reconstruction from Sparse X-ray Angiographic Views. https://arxiv.org/abs/2610.09383
- Shi et al. 2024. Centerline Boundary Dice Loss for Vascular Segmentation. https://arxiv.org/abs/2407.01517
- Shi et al. 2026. Efficient Flow Matching for Sparse-View CT Reconstruction. https://arxiv.org/abs/2603.00205
- Shit et al. 2020. clDice -- A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation. https://arxiv.org/abs/2003.07311
- Stucki et al. 2022. Topologically faithful image segmentation via induced matching of persistence barcodes. https://arxiv.org/abs/2211.15272
- Unberath et al. 2018. DeepDRR -- A Catalyst for Machine Learning in Fluoroscopy-guided Procedures. https://arxiv.org/abs/1803.08606
- Wang et al. 2024 (DeepCA). DeepCA: Deep Learning-based 3D Coronary Artery Tree Reconstruction from Two 2D Non-simultaneous X-ray Angiography Projections. https://arxiv.org/abs/2407.14616
- Wang et al. 2026. Sparse-View 3D Coronary Reconstruction from Vessel Segmentations Using a Diffusion Prior. https://arxiv.org/abs/2611.04604
- Yang et al. 2023. The TopCoW Challenge -- Topology-Aware Circle of Willis Segmentation for CT and MR Angiography. https://arxiv.org/abs/2312.17670
- Yang et al. 2026 (TopBrain, abstract). TopBrain Segmentation Challenge for Whole Brain Vessel Anatomy. https://doi.org/10.64898/2026.05.28.26354312
- Zeng et al. 2022. ImageCAS: A Large-Scale Dataset and Benchmark for Coronary Artery Segmentation based on Computed Tomography Angiography Images. https://arxiv.org/abs/2211.01607
- Zha et al. 2024. R²-Gaussian: Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction. https://arxiv.org/abs/2405.20693
