# Metrics, topology losses, datasets, and simulators

Source: https://xserban.github.io/folia/angio-recon/posts/ar7-benchmarks-evaluation/ · Version 0.10 (2026-12-22) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Shit et al. 2020, Abstract], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 32 minutes at the default depth. Hover to see the passage they rest on. This lecture builds on ar1.*

## Introduction

A 2D-to-3D method returns a vessel tree: a binary mask on a voxel grid, an attenuation volume that is thresholded into one, or a surface. Whether it is good depends on what it will be used for. A stenosis measurement needs the lumen radius to a fraction of a millimetre. A blood-flow model needs every branch connected to its parent, because in a vascular network a missed vessel changes the blood-flow dynamics [Shit et al. 2020, Abstract]. A single number cannot report both. This lecture asks how a reconstructed tree should be measured, which training losses target the errors that matter for vessels, on which public data the measurement can be made, and which projectors and simulators produce the images that methods are trained on.

Two examples run through the lecture. The first is a toy tree of our own: a trunk of 4 mm diameter that divides into branches of 2.5 and 2 mm, with two side branches of 1 mm, drawn on a grid of 0.2 mm pixels and, for the volume argument, as 3D cylinders. Every number computed on it is marked “ours”. The second is a published benchmark of coronary segmentation, ImageCAS-X, which provides new labels for 800 scans of the ImageCAS dataset [Bransby et al. 2026, Abstract] and reports overlap, surface, and topology metrics side by side for eight methods [Bransby et al. 2026 (benchmark page), Highlights] and for the agreement between two human analysts [Bransby et al. 2026, Annotation Protocol, ‘Data Subsets’].

**Overview.** The background defines masks, boundaries, skeletons, and Betti numbers. §1 shows why overlap is dominated by large vessels. §2 covers surface distances and the outliers that dominate them. §3 covers centreline and topology metrics on the toy tree. §4 writes four topology-aware training losses in one form and weighs the evidence for them. §5 describes the public datasets and the quality of their labels, and §6 the GPU projectors and X-ray simulators. §7 proposes an evaluation protocol in five groups.

**Related lectures.** Projection physics and the ill-posedness of reconstruction from few views are in ar1, the rendering of digitally reconstructed radiographs (DRRs) and registration in ar2. How each reconstruction method uses a loss is in ar3 to ar6. Angiography-derived fractional flow reserve (FFR) and its trials, the downstream test of a reconstruction, are in ar8.

## Background

The ideas below are standard background from image analysis and topology, stated without a source read for this lecture.

**Masks and voxels.** A segmentation is a binary mask $V$: each voxel is 1 inside the vessel and 0 outside. The reference mask $V_L$ comes from annotators (the label) and the prediction $V_P$ from a method. A probabilistic prediction gives each voxel a value in $[0, 1]$ and is thresholded, usually at 0.5, before most metrics are computed. Voxels of the prediction that are 1 where the label is 0 are false positives, and the reverse are false negatives.

**Boundary.** The boundary of a mask is the set of its voxels that touch a background voxel. Surface metrics compare the two boundaries, in millimetres, so they depend on the voxel spacing.

**Skeleton.** The skeleton of a mask is a thin set, one voxel wide, that runs along the middle of each tube and keeps its branching. It is computed by thinning, which peels boundary voxels off without breaking or joining the shape. For a vessel it is close to the centreline.

**Connected components and loops.** Two voxels belong to the same connected component if a path of foreground voxels joins them. A loop is a closed path in the foreground that cannot be shrunk to a point inside it, such as a ring. The Betti numbers count these features: $b_0$ the connected components, $b_1$ the independent loops, and, in 3D, $b_2$ the enclosed cavities. A single healthy coronary tree, left or right, is one component without loops, $b_0 = 1$ and $b_1 = 0$. A mask of both coronary trees without the aorta has at least two components, one per tree. The Circle of Willis at the base of the brain is a ring, so a complete one has $b_1 = 1$. Two shapes are homotopy equivalent if one can be turned into the other by continuous deformations without cutting or gluing, where shrinking a tube onto its centreline or thickening it again is allowed. Homotopy-equivalent shapes have the same Betti numbers. Betti numbers count features but do not say where they are.

The papers and this series use different symbols. This lecture writes $b_0, b_1$ for Betti numbers and keeps $\beta^{\text{err}}$ only as the sources’ name for the Betti number error.

## 1. Overlap and the weight of large vessels

**In short.** The Dice score counts voxels that the prediction and the label share. A thick vessel has far more voxels per millimetre than a thin one, so the thick vessels decide the score. Deleting a small branch that carries 2% of the tree’s volume costs about 1% of Dice, even though everything downstream of that branch is gone. Dice is a fair measure of bulk overlap and a poor measure of whether the small branches are there.

### The Dice score

The Dice score, or Dice similarity coefficient (DSC), of a prediction $V_P$ against a label $V_L$ is twice the shared volume over the sum of the two volumes, $$
\mathrm{DSC}(V_P, V_L) = \frac{2\,|V_P \cap V_L|}{|V_P| + |V_L|}.
$$ It is 1 for a perfect match and 0 without overlap. The DSC is mathematically identical to the F₁ score applied at pixel level [Metrics Reloaded (consortium recommendations), Metrics Reloaded addresses all three types of metric pitfalls, ‘Semantic segmentation (Se…]: the harmonic mean of the share of predicted voxels that are correct and the share of label voxels that are found. Every voxel counts the same, wherever it is. Dice and Jaccard rely on the average voxel-wise hit or miss [Shit et al. 2020, Section 1 Introduction].

### Deleting a branch from the toy tree

The volume of a tube grows with the square of its radius. Per millimetre of length, a trunk of 4 mm diameter holds $(4/1)^2 = 16$ times the voxels of a branch of 1 mm (ours). Take the toy tree as five cylinders, with junction overlaps ignored. Its volume is 542.4 mm³. The distal branch, 1 mm wide and 14.2 mm long, holds 11.1 mm³, or 2.1% of the total (ours).

Delete that branch from the prediction and keep everything else perfect. The shared volume is then $V - v$ and the two volumes sum to $2V - v$, so $$
\mathrm{DSC} = \frac{2(V - v)}{2V - v} \approx 1 - \frac{v}{2V}\quad\text{for small } v,
$$ which gives 0.990 (ours). Deleting the 1 mm side branch of the trunk gives 0.988, and deleting the trunk itself 0.658 (ours). The loss of Dice is about half the deleted share of volume, whatever the branch supplies. The same distal branch carries 12.6% of the tree’s centreline length (ours), which is the quantity a centreline metric weighs (§3). Figure 1 shows the five deletions.

**Figure 1.** Dice of the toy tree when one branch is deleted from an otherwise perfect prediction, against the share of the tree’s centreline length that the branch carries. The two 1 mm branches lose about 1% of Dice each in 3D, although they carry 12.6% and 14.3% of the length. The grey marks show the same deletions for the 2D drawing, where area grows with the radius and not with its square, so thin branches weigh more. *Try:* switch between the 3D tubes and the 2D drawing. The tree is invented, the tubes are cylinders, and junction overlaps are ignored.

### Dice and vessel calibre in measured data

The same dependence appears in measured data. ImageCAS-X computed a local Dice in 8 × 8 × 8 mm cubes centred along the reference centreline [Bransby et al. 2026, Statistical Measures], here between the two analysts who labelled each test scan [Bransby et al. 2026, Quantitative Results, ‘Label reliability across scan and vessel characteristics’]. Local Dice rose with lumen diameter, with a rank correlation of +0.89 [Bransby et al. 2026, Quantitative Results, ‘Label reliability across scan and vessel characteristics’], and per segment the main branches scored 84.8–95.3 and the side branches 70.9–83.6 [Bransby et al. 2026, Quantitative Results, ‘Label reliability across scan and vessel characteristics’]. These are agreements between two people, not errors of a method, and they show that even the reference is least certain where vessels are thinnest.

Two consequences follow for reporting. A Dice computed over a whole tree says little about its small branches, so a per-calibre or per-segment breakdown is needed. And the way scores are pooled matters: when the confusion counts of many images are summed before the metric is computed, errors in small structures may be suppressed by correctly segmented larger structures in other images [Reinke et al. 2023, A common taxonomy enables domain-agnostic categorization of pitfalls, ‘\[P3.2\] Inadequate…]. Metrics Reloaded therefore recommends that metric values should first be computed per image and then aggregated [Metrics Reloaded (consortium recommendations), Metrics Reloaded addresses all three types of metric pitfalls, ‘Semantic segmentation (Se…], lists among the weaknesses of overlap metrics limitations with small structures or high size variability [Metrics Reloaded (consortium recommendations), Metrics Reloaded addresses all three types of metric pitfalls, ‘Semantic segmentation (Se…], and recommends complementing an overlap metric with a boundary metric [Metrics Reloaded (consortium recommendations), Metrics Reloaded addresses all three types of metric pitfalls, ‘Semantic segmentation (Se…].

#### Dependence of Dice on the label definition (research level)

Dice also depends on what the label contains. The ImageCAS authors found that earlier coronary papers used different annotations in which the initial aorta is included, leading to a much higher Dice score [Zeng et al. 2022, I Introduction]. A large structure added to both label and prediction raises Dice without any change in how well the coronaries are found. Scores from papers with different label definitions are not comparable, even on the same images.

## 2. Surface distances

**In short.** Surface metrics ask how far the predicted boundary is from the label’s boundary, in millimetres. The Hausdorff distance reports the single worst point, so one stray blob far from the tree sets it, however small the blob. The 95th-percentile version ignores the worst 5% of boundary points and the average distance spreads the blob over the whole boundary. Which one to use depends on whether a far, small error matters for the task.

### Hausdorff, HD95, ASSD, and Chamfer distances

All surface metrics start from the same two lists. For each boundary point $x$ of the prediction $\partial P$, take the distance to the nearest boundary point of the label, $d(x, \partial L) = \min_{y \in \partial L}\lVert x - y\rVert$, and do the same from the label to the prediction. The metrics differ only in how they summarise the two lists: $$
\begin{aligned}
\mathrm{HD} &= \max\Big\{\max_{x\in\partial P} d(x,\partial L),\ \max_{y\in\partial L} d(y,\partial P)\Big\},\\
\mathrm{HD95} &= \text{95th percentile of the distances (conventions below)},\\
\mathrm{ASSD} &= \frac{\sum_{x\in\partial P} d(x,\partial L) + \sum_{y\in\partial L} d(y,\partial P)}{|\partial P| + |\partial L|},\\
d_{\mathrm{CD}} &= \sum_{x\in S_1}\min_{y\in S_2}\lVert x-y\rVert^2 + \sum_{y\in S_2}\min_{x\in S_1}\lVert x-y\rVert^2 .
\end{aligned}
$$ The Hausdorff distance (HD) is the largest of all distances, the average symmetric surface distance (ASSD) their mean. The last line is the Chamfer distance between two point sets as written for point-cloud reconstruction, with squared distances summed in both directions [Fan et al. 2016, Section 4.3 Distance Metric between Point Sets, ‘Chamfer distance’], and in the strict sense it is not a distance, because the triangle inequality does not hold [Fan et al. 2016, Section 4.3 Distance Metric between Point Sets, ‘Chamfer distance’]. Papers on vessel surfaces also use the unsquared mean, so the convention has to be read off each paper.

### A stray blob on the toy tree

Let the prediction of the toy tree be 0.2 mm too wide everywhere, a one-pixel error, and add a disc of 1 mm radius whose edge is 10 mm below the trunk. On the 2D grid this gives HD 10.39 mm, HD95 0.28 mm, and ASSD 0.33 mm, while Dice is 0.915 (ours). Without the blob the same prediction has HD 0.72 mm and HD95 0.28 mm (ours). The blob moves HD by almost 10 mm and HD95 not at all, because its boundary is 2.7% of the predicted boundary points, below the 5% that the percentile ignores. Figure 2 shows the two lists as a histogram.

This is why the HD95 was designed to deal with spatial outliers [Reinke et al. 2023, Figure 5], and why a single erroneously annotated pixel may lead to a large decrease in performance, especially for the HD applied to small structures [Reinke et al. 2023, Figure 5]. The same contrast appears in a published table. In the original ImageCAS benchmark, the baseline method scored a Hausdorff distance of 27.2169 mm and an average Hausdorff distance of 0.8180 mm [Zeng et al. 2022, Table in V-C Benchmark comparison], and the patch-based 3D U-Net 40.9693 mm and 3.0686 mm [Zeng et al. 2022, Table in V-C Benchmark comparison]. The maximum is 33 and 13 times the mean (ours, from the quoted values): a few far points dominate it.

**Figure 2.** Boundary distances in both directions, from each boundary point of the prediction to the nearest boundary point of the label and from each boundary point of the label to the nearest boundary point of the prediction, pooled, for the toy tree drawn 0.2 mm too wide with a stray blob below the trunk. The bars show how many boundary points lie at each distance, the marks show HD, the two HD95 conventions, and ASSD. The blob adds a small group of points far to the right: it sets HD but not HD95 while it is less than 5% of the points. *Try:* move the blob further away and watch HD follow it while HD95 stays. Then enlarge the blob to a radius of 2 mm: its share of the predicted boundary passes 5% and one of the two HD95 conventions jumps to 8 mm. The tree, the blob, and the pixel size are invented.

### Two conventions of HD95

The percentile can be taken in two ways. One pools both lists and takes the 95th percentile of the pooled distances. The other takes the 95th percentile of each directed list and reports the larger. On the toy tree with a 2 mm blob, the blob is 5.2% of the predicted boundary points but only 2.7% of the pooled points. The pooled HD95 stays at 0.28 mm, the directed version jumps to 8.05 mm, and HD is 11.90 mm (ours). This difference of 7.77 mm between the two conventions is larger than the whole spread of lumen HD95 among the six best methods of ImageCAS-X, 2.97 to 9.70 mm (ours, from the table in §4).

Three widely used open-source libraries do not agree on the convention. MedPy, at release 0.5.2, pools the distances of both directions and takes one percentile [MedPy 0.5.2, metric/binary.py, function hd95]. MONAI, at release 1.6.2, computes one percentile for each directed list [MONAI 1.6.2, hausdorff_distance.py, function compute_hausdorff_distance] and returns the larger [MONAI 1.6.2, hausdorff_distance.py, function compute_hausdorff_distance]. If its `directed` option [MONAI 1.6.2, hausdorff_distance.py, class HausdorffDistanceMetric] is set, only the distances from the prediction to the label [MONAI 1.6.2, metrics/utils.py, function get_edge_surface_distance] are used, and the result is no longer symmetric [MONAI 1.6.2, hausdorff_distance.py, function compute_hausdorff_distance]. DeepMind’s surface-distance package, at commit ab4f900, also returns the larger of the two directed percentiles [DeepMind surface-distance, metrics.py (commit ab4f900), function compute_robust_hausdorff], and it weights each boundary point by the area of its surface element [DeepMind surface-distance, metrics.py (commit ab4f900), function compute_robust_hausdorff]. On the toy tree with the 2 mm blob, the MedPy convention gives 0.28 mm and the MONAI convention 8.05 mm (ours). The rank rules differ too. The toy computation here takes the nearest rank, the distance at position $\lceil 0.95\,n \rceil$ of the $n$ sorted distances. MONAI’s percentile interpolates linearly [MONAI 1.6.2, hausdorff_distance.py, function \_compute_percentile_hausdorff_distance] between neighbouring ranks, as does the default of the NumPy percentile that MedPy calls (standard background, not read for this lecture). In the three toy-tree cases printed here (no blob, and blobs of radius 1 and 2 mm), both rank rules give the same values to 0.01 mm (ours). The area weighting of surface-distance is not computed here. The papers read for this lecture do not state which library or convention they used, so the convention, the library and its version, the voxel spacing, and whether distances are computed on voxels or on meshes belong in every methods section.

#### Limits of HD95 (research level)

HD95 is not always the better choice. A false vessel segment 10 mm away from the tree is invisible to HD95 if it is small, but a flow model built on the mask would treat it as anatomy. The topology metrics of §3 count such a segment as an extra component whatever its size. Surface metrics measure where the boundary is, not whether the tree has the right parts.

## 3. Centreline and topology metrics

**In short.** Two further kinds of metric look at the shape of the tree rather than its voxels. clDice checks how much of each centreline lies inside the other mask, so a thin branch counts by its length, not its volume. Betti numbers count pieces and loops, so a break shows up as one extra piece however short it is. Each is blind to something: clDice to the vessel radius, Betti numbers to where a feature is and to a branch that is missing altogether. On the toy tree, a 2 mm break costs 0.4% of Dice, 1.1% of clDice, and one Betti error, a thinned branch leaves clDice at exactly 1, and a deleted branch leaves the Betti error at 0.

### clDice

clDice (centreline Dice) compares skeletons with masks (Shit et al. 2020). With the skeletons $S_P$ of the prediction and $S_L$ of the label, $$
T_{\text{prec}} = \frac{|S_P \cap V_L|}{|S_P|},\qquad
T_{\text{sens}} = \frac{|S_L \cap V_P|}{|S_L|},\qquad
\mathrm{clDice} = \frac{2\,T_{\text{prec}}\,T_{\text{sens}}}{T_{\text{prec}} + T_{\text{sens}}}.
$$ Topology precision is the fraction of the predicted skeleton that lies within the label [Shit et al. 2020, Section 2 Let’s Emphasize Connectivity], and topology sensitivity the fraction of the label’s skeleton inside the prediction. A false segment of the prediction whose skeleton leaves the label lowers precision: false positives that survive skeletonisation [Shit et al. 2020, Appendix A Theory - clDice in Digital Topology], called ghosts. A missed segment lowers sensitivity: false negatives that survive skeletonisation [Shit et al. 2020, Appendix A Theory - clDice in Digital Topology], called misses. Because skeletons are one voxel wide, each branch counts by its length.

### Betti numbers and the Betti number error

The Betti number error compares counts: $|b_0(P) - b_0(L)| + |b_1(P) - b_1(L)|$, sometimes reported per dimension. ImageCAS-X computes it volumetrically from two Betti numbers, of which the first counts the number of connected components and the second the number of loops [Bransby et al. 2026, Statistical Measures]. Where it is evaluated differs between papers. Skeleton Recall reports Betti errors on whole volumes instead of small, randomly extracted patches [Kirchhoff et al. 2024, Section 4.2 Evaluation Metrics] and states that this offers better interpretability of the measure [Kirchhoff et al. 2024, Section 4.2 Evaluation Metrics].

### Four errors on the toy tree

Figure 3 applies four errors to the toy tree in 2D, with skeletons drawn as the centrelines of the branches (ours).

| Error (ours, 2D toy)               | Dice  | clDice | $b_0$, $b_1$ | Betti error |
|------------------------------------|-------|--------|------------------|-------------|
| none                               | 1.000 | 1.000  | 1, 0             | 0           |
| 2 mm gap in the 1 mm distal branch | 0.996 | 0.989  | 2, 0             | 1           |
| distal branch deleted              | 0.976 | 0.939  | 1, 0             | 0           |
| lower branch at 0.6 of its radius  | 0.953 | 1.000  | 1, 0             | 0           |
| thin false bridge closing a loop   | 0.983 | 0.952  | 1, 1             | 1           |

Each metric misses one of the errors. Dice ranks the thinned branch as the worst error and the break as the mildest, although the break disconnects a branch. clDice is exactly 1 for the thinned branch, because the label’s skeleton still lies inside the narrower prediction and vice versa. The Betti error is 0 for the deleted branch, because a tree without one branch is still one component without loops. The bridge lowers topology precision to 0.908, because its centreline runs outside the label, and adds one loop (ours).

**Figure 3.** Four errors on the toy vessel tree, drawn in 2D. Grey pixels are correct, magenta pixels are missed, ochre pixels are false, and the teal lines are the centrelines used by clDice, those of the label and of the prediction drawn together, so across a gap the teal line is the label’s centreline over missed pixels. The readout gives Dice, clDice with its two parts, and the Betti numbers of the prediction against the label (one component, no loop). In the caption state the distal branch has a 2 mm gap: Dice is 0.996, clDice 0.989, and the tree falls into two pieces. *Try:* lengthen the gap until the branch is gone. Dice and clDice fall further, but the Betti error returns to 0. Then thin the lower branch and watch clDice stay at 1. The tree is invented, it is 2D, and the skeletons are the drawn centrelines, not the result of thinning.

#### The clDice theorem and its conditions (research level)

The clDice paper proves a statement about the case clDice = 1. If the skeleton of each mask lies inside the other mask, for the foreground and for the background, then the foregrounds of the two masks are homotopy equivalent, and the same is true for their backgrounds [Shit et al. 2020, Section 3 Topological Guarantees for clDice]. That inclusion condition holds if and only if clDice is 1 on both foreground and background [Shit et al. 2020, Section 3 Topological Guarantees for clDice]. The theorem assumes that both masks admit foreground and background skeletons and that the object is embedded in a non-knotted way [Shit et al. 2020, Section 3 Topological Guarantees for clDice]. Two limits follow. The guarantee concerns the value 1 only: it does not say that a clDice of 0.99 is topologically closer than one of 0.95, and on the toy tree a 2 mm break costs about 1% (ours). And it requires the background term, which training usually drops: the authors found it sufficient to calculate the clDice loss on the underrepresented foreground class [Shit et al. 2020, Section 4.3 Adaption for Highly Imbalanced Data] for their data.

#### Betti matching and the location of features (research level)

Two predictions can have the right number of components and loops in the wrong places. The Betti matching paper shows two predictions of the same image, both with Dice 0.92: the first with Betti number errors of 0 and Betti matching errors of 2 in each dimension [Stucki et al. 2022, Section 1 Introduction], the second with all errors 0 [Stucki et al. 2022, Section 1 Introduction]. The Betti matching error counts a feature as correct only if it corresponds to a feature of the label at the same location. The construction is in §4. In persistent homology, on which it rests, features that persist for a long time are significant, whereas short-lived ones are likely to be noise [Stucki et al. 2022, Section 2.3 Persistent homology and its barcode].

## 4. Topology-aware losses

**In short.** A network trained only with Dice learns what Dice rewards, which is bulk overlap. Four losses add a term that rewards a correct tree. soft-clDice rewards overlapping centrelines, cbDice also weighs them by vessel radius, Skeleton Recall rewards covering the label’s centreline and nothing else, and Betti matching penalises components and loops that have no counterpart at the same place in the label. The extra training time they add differs by a factor of about ten between clDice and Skeleton Recall. Each paper reports gains on its own experiments. The one independent benchmark read here found no topology gain from adding clDice to a strong coronary baseline: its mean Betti error was higher (8.0 against 5.6), with wide scan-to-scan spread (standard deviations 4.4 and 3.5) and no statistical test reported.

### Overlap loss plus a topology term

All four are added to an overlap loss, usually Dice or Dice plus cross-entropy, with a weight: $$
\mathcal L = \mathcal L_{\text{overlap}} + w\,\mathcal L_{\text{topo}} .
$$ The papers write the weight differently ($\alpha$, $w$), and clDice mixes rather than adds (below). The prediction is a probability map, so each topological quantity must be made differentiable or replaced by something that is.

**soft-clDice.** The skeleton of a probability map is approximated by iterative min- and max-pooling as a proxy for morphological erosion and dilation [Shit et al. 2020, Section 4.1 Soft-clDice using Soft-skeletonization], and clDice is evaluated on these soft skeletons. It is combined with soft-Dice [Shit et al. 2020, Section 4.2 Cost Function] as $$
\mathcal L_c = (1-\alpha)\,(1 - \text{softDice}) + \alpha\,(1 - \text{softclDice}),
$$ with $\alpha$ between 0 and 0.5 [Shit et al. 2020, Section 4.2 Cost Function]. Each iteration of the soft skeleton applies min- and max-pooling, so its cost is $O(kn^2)$ for an $n \times n$ 2D image with $k$ iterations [Shit et al. 2020, Section 5.3 Results and Discussion], and the iteration count has to be greater than or equal to the maximum observed radius [Shit et al. 2020, Section 4.1 Soft-clDice using Soft-skeletonization].

**cbDice.** clDice is blind to the radius, as the thinned branch of §3 showed. cbDice integrates boundary awareness with radius information extracted from vascular skeletons [Shi et al. 2024, Section 1 Introduction]: a distance map gives each mask voxel its distance to the boundary, and each skeleton point carries its skeletal radius [Shi et al. 2024, Section 2 Methodology]. The skeleton overlaps of clDice are then reweighted. In the variant the paper calls cbDice [Shi et al. 2024, Table 1], each skeleton point of the prediction carries its normalised inverse radius, $Q_{\text{sp}} = I_{P,\text{N}}$ in 2D and $I_{P,\text{N}}^2$ in 3D, and the label mask $V_L$ is replaced by the label’s distance map divided by the largest radius, $D_{L,\text{N}}$, which is smallest at the boundary and grows inwards. Written schematically, $$
T^{\,cb}_{\text{prec}} = \frac{\sum_x Q_{\text{sp}}(x)\,D_{L,\text{N}}(x)}{\sum_x Q_{\text{sp}}(x)\,(\cdots)},
$$ with the denominator given in the paper’s general form (its equations 3 and 4, repeated as 9 and 10 in the supplement), which we do not reproduce. With $Q_{\text{sp}} = S_P$ and $V_L$ in place of $D_{L,\text{N}}$ the numerator is that of the topology precision of clDice, which is the first column of the paper’s table of variants. The authors motivate cbDice by two weaknesses of clDice: it falters in capturing geometric details, especially under translation and deformation [Shi et al. 2024, Abstract], and combined with Dice it can lead to diameter imbalance, favouring larger vessels [Shi et al. 2024, Abstract].

**Skeleton Recall.** This loss drops the differentiable skeleton. The ground truth is binarised and skeletonised, and the skeleton dilated with a diamond kernel of radius 2 to make it tubular [Kirchhoff et al. 2024, Section 3.2 Skeleton Recall Loss: Connectivity conservation on thin structures without di…], once, on the CPU. With $Y_{\text{skel}}$ this tubed skeleton and $\hat Y$ the predicted probabilities, for classes $c$ in the set $\mathcal C$ and voxels $i$, $$
\mathcal L_{\text{SkelRecall}} = -\frac{1}{|\mathcal C|}\sum_{c \in \mathcal C}\frac{\sum_i Y_{\text{skel},i,c}\,\hat Y_{i,c}}{\sum_i Y_{\text{skel},i,c}} ,
$$ a soft recall added to any existing generic loss [Kirchhoff et al. 2024, Section 3.2 Skeleton Recall Loss: Connectivity conservation on thin structures without di…]. Its derivative with respect to $\hat Y_{i,c}$ is $-Y_{\text{skel},i,c}/(|\mathcal C|\sum_i Y_{\text{skel},i,c})$: a constant pull towards 1 on the tubed skeleton and exactly zero elsewhere (ours, checked by finite differences). The loss therefore never penalises a false positive. Alone, it is minimised by predicting vessel everywhere, and the overlap loss must hold precision (ours).

**Betti matching.** The predicted likelihood map $\hat Y$ and the label $Y$ are compared through persistence barcodes: for each threshold, the components and loops that exist, with the threshold at which each appears and disappears. To match features by location, the method builds a comparison image $C_{\text{cmp}} = \min(\hat Y, Y)$, entry by entry [Stucki et al. 2022, Section 3.1 Matching by comparison in ambient space], whose sublevel sets are the unions of those of $\hat Y$ and $Y$, and composes the two induced matchings into one [Stucki et al. 2022, Section 3.1 Matching by comparison in ambient space]. For foreground filtrations $C_{\text{cmp}} = \max(\hat Y, Y)$ is used instead [Stucki et al. 2022, Section 3.1 Matching by comparison in ambient space]. Each persistence pair is a point $q$ in the plane, and the loss is $$
\mathcal L_{\text{BM}}(\hat Y, Y) = \sum_{q \in \mathrm{Dgm}(\hat Y)} 2\,\big\lVert q - \tau(\hat Y, Y)(q)\big\rVert_2^2 ,
$$ summed over the persistence diagram of the prediction [Stucki et al. 2022, Section 3.2 Betti matching defines a topological loss for image segmentation], where unmatched points are sent to their closest point on the diagonal [Stucki et al. 2022, Section 3.2 Betti matching defines a topological loss for image segmentation], and the loss is combined with the Dice loss [Stucki et al. 2022, Section 3.2 Betti matching defines a topological loss for image segmentation]. An unmatched feature with birth $a$ and death $b$ costs $(b-a)^2$ (ours, from the factor 2 and the diagonal point). The paper writes $L$ for the likelihood map and $G$ for the label. The symbols here follow the Skeleton Recall paragraph above.

### Training cost

The losses also differ in training cost. In the Skeleton Recall experiments, the clDice loss needed about 88% additional training time and 52% more GPU memory (VRAM) [Kirchhoff et al. 2024, Section 5.3 Connectivity conservation with minimal overheads, ‘Efficient binary segmentat…] over a plain nnU-Net, averaged over five datasets, against 8% and 2% [Kirchhoff et al. 2024, Section 5.3 Connectivity conservation with minimal overheads, ‘Efficient binary segmentat…] for Skeleton Recall, and with all 13 classes of TopCoW clDice exceeded the memory of a 40 GB A100 [Kirchhoff et al. 2024, Section 5.3 Connectivity conservation with minimal overheads, ‘Enabling multi-class segme…]. These are the Skeleton Recall authors’ measurements of a competitor. For Betti matching, computing the barcodes is cubic in the number of pixels [Stucki et al. 2022, Appendix D computational complexity], its experiments use patches of 48 × 48 pixels [Stucki et al. 2022, Appendix I Datasets and training splits], and the implementation is only available in 2D [Stucki et al. 2022, Section 5 Discussion, ‘Limitations’]. cbDice needs a topology-preserving differentiable skeleton and a Euclidean distance transform, which its authors ran on the GPU [Shi et al. 2024, Section 3.2 Setup]. Its paper reports no training time or memory.

### Evidence for the four losses

Each paper reports gains in its own experiments. For clDice, any proportion of soft-clDice improved topological, volumetric, and graph similarity on all 2D and 3D datasets [Shit et al. 2020, Section 5.3 Results and Discussion]. For Betti matching, the loss improved topological accuracy across all six datasets [Stucki et al. 2022, Section 4.1 Results], all 2D. For Skeleton Recall, its authors find that it surpasses previous thin-structure losses on almost all datasets [Kirchhoff et al. 2024, Section 5.1 Skeleton Recall Loss enables state-of-the-art segmentation of thin structures], and on cracks it gave better Dice and clDice at the cost of slightly worse Betti numbers than the clDice loss [Kirchhoff et al. 2024, Section 5.1 Skeleton Recall Loss enables state-of-the-art segmentation of thin structures]. For cbDice on TopCoW 2023 with nnU-Net, Dice on the small communicating arteries was 38.46 with clDice [Shi et al. 2024, Table 3] and 41.55 with cbDice [Shi et al. 2024, Table 3] after 100 epochs, on 90 magnetic resonance angiography (MRA) cases with 18 held out [Shi et al. 2024, Section 3.1 Datasets]. In each case the proposers ran the baselines, on data and settings of their choosing.

ImageCAS-X gives a test by others, on 160 coronary CT scans [Bransby et al. 2026, Annotation Protocol, ‘Data Subsets’], with every method run in an nnU-Net style pipeline [Bransby et al. 2026, Benchmark] and nnU-Net with the clDice loss as the topology-focused method [Bransby et al. 2026, Benchmark]. Plain nnU-Net reached lumen Dice 89.8, HD95 7.08 mm, and Betti error 5.6 [Bransby et al. 2026 (benchmark page), Benchmark]. With clDice it reached Dice 90.0, HD95 9.70 mm, and Betti error 8.0 [Bransby et al. 2026 (benchmark page), Benchmark]. Dice rose by 0.2 points while the Betti error rose by 2.4 and the centreline clDice fell by 0.6 points (ours, from the table). The standard deviations are large, 3.5 [Bransby et al. 2026 (benchmark page), Benchmark] and 4.4 [Bransby et al. 2026 (benchmark page), Benchmark] for the two Betti errors, and the table reports no test for this pair. The method with the highest Dice, CAS-Net, [Bransby et al. 2026, Quantitative Results, ‘Comparison between automated methods and human analysts’] reached Betti error 1.9 [Bransby et al. 2026 (benchmark page), Benchmark] and the method with the lowest Betti error (ours, from the table), ADE-HTL, 1.5 [Bransby et al. 2026 (benchmark page), Benchmark], against 0.4 between the two analysts [Bransby et al. 2026 (benchmark page), Benchmark], the value of the paper’s Table 2 (its text gives 0.2, §5). Figure 4 plots all ten rows. The authors note that vessel breaks are present in all model predictions despite high Dice and clDice [Bransby et al. 2026, Quantitative Results, ‘Comparison between automated methods and human analysts’].

What this shows is limited: one dataset, one reported configuration of the loss, and no tuning of its weight reported in the table. It does not show that clDice harms topology in general. It does show that a topology loss is not a guarantee of fewer topological errors, and that its effect has to be measured with topology metrics on held-out data, not assumed.

**Figure 4.** The ImageCAS-X benchmark: lumen Dice against Betti number error for eight methods, the two analysts, and the original ImageCAS labels scored against the new ones. Among the six best methods Dice spans 3.5 points and the Betti error a factor of 5.3. The arrow marks the change when clDice is added to nnU-Net. *Try:* switch the vertical axis to lumen HD95. Values are the authors’ means on 160 test scans, from the paper’s Table 2 (Bransby et al. 2026), which the authors’ benchmark page repeats. Standard deviations are not drawn: for the Betti error they range from 1.5 to 4.4 across the eight methods (0.4 between the analysts and 6.7 for the original labels). The original labels lie far to the left, at Dice 41.8.

#### Topology losses in 2D-to-3D reconstruction (research level)

None of the four was designed for reconstruction from projections. In a sparse-view reconstruction many false positives come from the geometry of the problem itself (ar1, ar6), and Skeleton Recall supplies no gradient against them. soft-clDice needs the soft skeleton of the full output volume, whose cost grows with the iteration count and the volume, and cbDice needs a differentiable skeleton and a distance transform of it. Betti matching has a 2D implementation. Of the reconstruction methods in this series, only 3DGR-CAR (ar5) uses one, a term it calls soft-clDice [Fu et al. 2024, Section 2.2 Gaussian Center Predictor Training], written in its paper as a Dice loss between the skeletons of the prediction and of the label [Fu et al. 2024, Section 2.2 Gaussian Center Predictor Training], which compares skeleton with skeleton rather than skeleton with mask as clDice does (§3). The ImageCAS-X result suggests treating any of them as a hyperparameter to be justified by held-out topology metrics.

## 5. Public datasets

**In short.** The public vessel datasets are of two kinds. 3D CT and MR angiography sets have vessel labels but no X-ray angiograms of the same patients, and 2D X-ray angiography sets have labelled frames but no 3D reference. The coronary 2D-to-3D methods of this series therefore train and test on X-ray images simulated from CT volumes or their vessel labels. The labels set a ceiling on what can be measured: the public coronary set ImageCAS, with 1,000 CT scans, scored a Dice of only 41.8 against careful new labels of the same scans.

### The datasets

| Dataset | Modality | Size and labels (quoted) | Use for 2D-to-3D work |
|----|----|----|----|
| ImageCAS (Zeng et al. 2022) | coronary CT angiography (CTA) | 1000 3D CTA images [Zeng et al. 2022, I Introduction], labelled independently by two radiologists and cross-validated [Zeng et al. 2022, III ImageCAS Dataset] | source of simulated angiograms |
| ImageCAS-X (Bransby et al. 2026) | coronary CTA | 800 relabelled ImageCAS scans [Bransby et al. 2026, Abstract], split 560, 80, and 160 [Bransby et al. 2026, Annotation Protocol, ‘Data Subsets’], test scans labelled a second time by another analyst [Bransby et al. 2026, Annotation Protocol, ‘Data Subsets’] | labels and an inter-observer reference |
| ASOCA (Gharleghi et al. 2022) | coronary CTA | 20 normal and 20 diseased cases [Gharleghi et al. 2022, Abstract], three experts combined by majority voting [Gharleghi et al. 2022, Abstract], plus 20 test images [Gharleghi et al. 2022, Background & Summary] | external test set |
| TopCoW (Yang et al. 2023) | brain MR angiography (MRA) and CTA | 125 paired MRA and CTA scans [Yang et al. 2023, Abstract], 13 vessel components [Yang et al. 2023, Abstract], 226 test scans from over five centres [Yang et al. 2023, Abstract] | multi-class topology benchmark |
| TopBrain (Yang et al. 2026 (TopBrain, abstract)) | brain CTA and MRA | 90 volumes, 48 vessel classes, 50 released [Yang et al. 2026 (TopBrain, abstract), ABSTRACT] | whole-brain labels (preprint) |
| ARCADE (Popov et al. 2024 (ARCADE)) | coronary X-ray | 1500 expert-labelled images per task [Popov et al. 2024 (ARCADE), Abstract], 25 regions of the SYNTAX score [Popov et al. 2024 (ARCADE), Background & Summary] | 2D segmentation front-ends |
| CADICA (Jiménez-Partinen et al. 2024) | coronary X-ray video | 668 videos from 42 patients [Jiménez-Partinen et al. 2024, Section 3.1 Patient Selection], 10 frames per second [Jiménez-Partinen et al. 2024, Section 3.2 Acquisition Protocol], lesions in bounding boxes [Jiménez-Partinen et al. 2024, Section 3.3 Label Protocol] | real cine sequences |

The cerebral set from Ljubljana, used for 3D–2D registration in ar2, rests on a 2013 paper by Mitrović and colleagues, “3D-2D Registration of Cerebral Angiograms: A Method and Evaluation on Clinical Images” [Gopalakrishnan et al. 2026 (Nature), References], as listed in the references of a later registration paper. Its text was not available for this lecture. ar2 gives the dataset’s size as reported by a registration paper that used it.

Two remarks on the table. The ASOCA count depends on whether the test images are included: the ImageCAS-X authors describe ASOCA as comprising only 60 cases [Bransby et al. 2026, Background & Summary], the data paper as 40 labelled cases plus a separate set of 20 test images. TopBrain is known here only from the abstract of a medRxiv preprint, which reports that larger vessels are easier to segment, while smaller and more complex vessels remain the bottleneck [Yang et al. 2026 (TopBrain, abstract), ABSTRACT].

### Absence of paired real data

None of the 3D datasets above describes X-ray angiograms of the same patients, and the two X-ray sets describe no 3D reference: ARCADE provides static images with structural annotations [Popov et al. 2024 (ARCADE), Related Work], and CADICA labels lesions with boxes in 2D frames (Jiménez-Partinen et al. 2024). This is our reading of the descriptions read here, not a survey of all data. As a result, the coronary methods of this series evaluate on angiograms simulated from CT volumes or their vessel labels. 3DGR-CAR evaluates on ImageCAS and ASOCA [Fu et al. 2024, Section 1 Introduction], NeCA++ (ar4) on ImageCAS, ASOCA, and a synthetic set of right coronary arteries (RCA) [Meng et al. 2026, Abstract], PPCAR-Net on simulated angiographic masks generated from ImageCAS [Ren et al. 2026, Section 1 Introduction], and a diffusion-prior method on simulated angiograms derived from ImageCAS [Wang et al. 2026, Abstract], made by converting the CT intensities into a background attenuation volume [Wang et al. 2026, IV-B Implementation Details, ‘IV-B 2 Projection Simulation’] and adding a vessel-specific attenuation increment within the binary vessel masks [Wang et al. 2026, IV-B Implementation Details, ‘IV-B 2 Projection Simulation’]. Two consequences follow. The labels of ImageCAS are both the training target and the reference, and the realism of the simulated images is set by the projector (§6).

### Label quality

ImageCAS-X re-annotated ImageCAS with a semi-automatic protocol and scored the original labels against the new ones. The original labels reached Dice 41.8, HD95 16.15 mm, and Betti error 7.0 [Bransby et al. 2026, Quantitative Results, ‘Inter-observer variability’]. Examples in the supplement show atherosclerotic plaque, pulmonary vessels, and coronary veins included as false positives [Bransby et al. 2026, Figure 7], and the authors conclude that ImageCAS lacks sufficient segmentation accuracy for reliable benchmarking [Bransby et al. 2026, Background & Summary]. A method that reproduced the old labels perfectly would score about 42 on the new ones. Scores reported on ImageCAS measure agreement with its labels, which is not the same as agreement with the anatomy.

The inter-observer reference sets the other bound. For lumen Dice the authors call it the upper bound of agreement [Bransby et al. 2026, Quantitative Results, ‘Comparison between automated methods and human analysts’], because both analysts started from the same automatic centrelines and initial masks [Bransby et al. 2026, Quantitative Results, ‘Comparison between automated methods and human analysts’]. The new labels also excluded 200 scans, mostly for motion and step artefacts [Bransby et al. 2026, Annotation Protocol, ‘Image Quality’], so scans with strong motion or step artefacts, which occur in routine data, are not part of the benchmark.

#### Two values of the inter-observer Betti error (research level)

The ImageCAS-X paper gives two values for the inter-observer Betti error. Its text gives 0.2 [Bransby et al. 2026, Quantitative Results, ‘Inter-observer variability’] and refers to its Table 1 [Bransby et al. 2026, Quantitative Results, ‘Inter-observer variability’], whose row for all segments reads 0.2 ± 0.4. Its Table 2, which sets the methods alongside the inter-observer variability, [Bransby et al. 2026, Quantitative Results, ‘Comparison between automated methods and human analysts’] reads 0.4 ± 0.4, and so does the table on the authors’ benchmark page [Bransby et al. 2026 (benchmark page), Benchmark]. The other five inter-observer values are the same in both tables. This lecture uses 0.4 from Table 2, the table that compares the analysts with the methods. Either way the analysts’ Betti error is several times smaller than the lowest Betti error of any method, 1.5 for ADE-HTL (§4): 3.75 times with 0.4 and 7.5 times with 0.2 (ours).

## 6. Projectors and simulators

**In short.** Training a reconstruction network on CT data needs a program that turns a 3D volume into X-ray images. A projector computes straight-line integrals of attenuation, fast and often with gradients. A simulator adds the physics of a real X-ray system, such as several photon energies, scatter, and noise, at greater cost. Images that leave out part of this physics differ from real angiograms, and a network trained on them meets different images in the clinic.

### Outputs of the projectors and simulators

A projector evaluates the digitally reconstructed radiograph $y = A x$ of ar1: line integrals of attenuation through the volume $x$ along the rays of a given geometry. A differentiable projector also returns gradients of $y$ with respect to $x$, the geometry, or both, so that it can sit inside a training loop (ar2, ar3).

| Tool | What it computes (quoted) | Gradients |
|----|----|----|
| TIGRE (Biguri et al. 2016) | GPU-accelerated projection and back projection [Biguri et al. 2016, Abstract], with FDK (Feldkamp–Davis–Kress) filtered back projection and iterative algorithms of the SART (simultaneous algebraic reconstruction technique) and Krylov families and total-variation methods [Biguri et al. 2016, Abstract] | not stated in the paper read |
| CTorch (Jiang et al. 2025) | 2D fan-beam and 3D cone-beam geometries, circular or not [Jiang et al. 2025, Abstract] with four projector algorithms [Jiang et al. 2025, Abstract] | inside PyTorch’s automatic differentiation [Jiang et al. 2025, Abstract] |
| DiffDRR (Gopalakrishnan and Golland 2022) | Siddon’s ray tracing as vectorised tensor operations [Gopalakrishnan and Golland 2022, Abstract] | with respect to its parameters [Gopalakrishnan and Golland 2022, Abstract] |
| DeepDRR (Unberath et al. 2018) | learned material decomposition and scatter estimation with analytic projection and noise injection [Unberath et al. 2018, Abstract] | not stated in the paper read |
| gVirtualXray (Pointon et al. 2023 (abstract, authors’ repository)) | Beer–Lambert images on a GPU from triangular meshes [Pointon et al. 2023 (abstract, authors’ repository), ¶10], in its polychromatic version [Pointon et al. 2023 (abstract, authors’ repository), ¶36] | not stated in the abstract or README read |

ASTRA and Tomosipo, two further GPU toolboxes for arbitrary geometries, are described in Optics Express papers that could not be retrieved for this lecture.

### Realism against run time

The two simulators make the trade-off explicit. For gVirtualXray the authors report, against a Monte Carlo simulation, a mean absolute percentage error of 3.12% [Pointon et al. 2023 (abstract, authors’ repository), ¶12] and a run time of 10 days for Monte Carlo against 23 ms [Pointon et al. 2023 (abstract, authors’ repository), ¶12], and they qualify the result: when scattering can be ignored [Pointon et al. 2023 (abstract, authors’ repository), ¶13]. The images were compared with images of an anthropomorphic phantom [Pointon et al. 2023 (abstract, authors’ repository), ¶11], not of contrast-filled vessels. DeepDRR starts from the observation that the appropriateness of synthetic data depends on the forward model [Unberath et al. 2018, Abstract], and reports that on the pelvis models trained on DeepDRRs generalise to unseen clinical data without re-training or domain adaptation [Unberath et al. 2018, Abstract]. That result is for landmark detection on the pelvis. No paper read here tests the same question for angiography.

For evaluation this means that the projector is part of the benchmark. A method trained and tested on monochromatic line integrals of a CT label has been tested on the forward model it was trained with. The physics that such images leave out (polychromatic spectra, scatter, the iodine K-edge, and detector noise) is in ar1. A fair protocol states the projector, its geometry, and its physics, and if possible tests on images made by a different, more complete simulator than the one used for training.

## 7. An evaluation protocol in five groups

**In short.** Because each metric misses something, a reconstruction should be reported with several kinds of metric at once: how much it overlaps, how far its surface is off, whether its tree is intact, whether it gives the right answer for the clinical question, and what it costs and how much its stated confidence can be trusted. The grouping below is this lecture’s proposal, not an established standard. Each of its parts comes from the papers above.

The proposal collects the lessons of §1 to §6 into five groups. A paper need not report every item, but should say which groups it leaves out and why.

1.  **Overlap.** Dice, computed per case and then averaged, as Metrics Reloaded recommends [Metrics Reloaded (consortium recommendations), Metrics Reloaded addresses all three types of metric pitfalls, ‘Semantic segmentation (Se…], and broken down by vessel calibre or segment, as ImageCAS-X does with its local Dice (§1). For attenuation volumes, the voxel error of the 3D volume, not of rendered 2D views alone (ar5).
2.  **Surface.** HD95 and ASSD in millimetres, with the HD95 convention, the library and its version, the voxel spacing, and whether distances are measured on voxels or meshes (§2). For stenosis, the error of the lumen diameter where it is narrowest, stratified by calibre.
3.  **Topology.** clDice, the Betti numbers $b_0$ and $b_1$ of prediction and label computed on whole volumes, and the number of components per tree (§3). Betti matching where loops matter, as in the Circle of Willis.
4.  **Downstream task.** The quantity the reconstruction is for: the error of angiography-derived fractional flow reserve (FFR) against a measured one and the agreement at its decision threshold (ar8), or an aneurysm measurement. The ImageCAS-X authors note that even small discontinuities can compromise downstream quantitative analysis [Bransby et al. 2026, Background & Summary].
5.  **Cost, robustness, and calibration.** Run time and peak GPU memory. Accuracy as the angle between the two views shrinks and as the pose or the cardiac phase is perturbed (ar1, ar2). The data source: real or simulated, and with which projector (§6). And, where the method states a confidence, its calibration.

### Calibration of a vessel probability

A method that outputs a probability for each voxel, or an ensemble that disagrees with itself (ar6), makes a claim about its own reliability that can be checked. The expected calibration error (ECE) does this by partitioning predictions into M equally spaced bins and taking a weighted average of the bins’ accuracy–confidence difference [Guo et al. 2017, Section 2 Definitions, ‘Expected Calibration Error (ECE)’]: $$
\mathrm{ECE} = \sum_{m=1}^{M}\frac{|B_m|}{n}\,\big|\,\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\,\big| .
$$ Take ten voxels that a method calls vessel. Five have probability 0.95 and four of them are vessel, an accuracy of 0.8. Five have probability 0.65 and two of them are vessel, 0.4. With five bins of width 0.2 the two groups fall in different bins, and ECE = 0.5 × 0.15 + 0.5 × 0.25 = 0.20 (ours). The method is overconfident in both bins. On real volumes almost all voxels are confident background, which pulls ECE towards zero, so it is more informative when computed near the vessels or per structure.

#### The protocol applied to a claim (research level)

Consider a paper that reports Dice 0.94 for two-view coronary reconstruction on ImageCAS, with orthogonal views rendered by a monochromatic projector. Group by group: the Dice is computed against labels that score 41.8 against careful ones (§5), without a calibre breakdown (§1). No surface distance, so a stray false vessel would go unseen (§2). No topology metric, so breaks that cost under 1% of Dice would go unseen (§3). No downstream task. The test images come from the same projector as the training images, with a single fixed angle between the views (§6, ar1). None of these gaps makes the reported number wrong. Together they mean that the number cannot carry a claim of clinical usefulness.

## 8. Summary and defaults

**In short.** Report overlap, surface distance, and topology together, and break them down by vessel size. Treat a topology loss as something to test, not a guarantee. Know what the labels and the simulated images of a dataset can and cannot show.

- **Overlap.** Dice is dominated by large vessels: deleting a branch costs about half its share of the volume. Compute it per case and break it down by calibre or segment.
- **Surface.** HD follows the single worst point, HD95 ignores the worst 5% of points, ASSD averages. Name the HD95 convention, the library, and the voxel spacing.
- **Topology.** clDice weighs branches by length and is blind to radius. The Betti number error counts breaks and loops but not missing branches or their location. Use both, on whole volumes.
- **Losses.** soft-clDice, cbDice, Skeleton Recall, and Betti matching differ in what they reward and in the training time they add (about 88% for clDice against 8% for Skeleton Recall in one comparison). Their reported gains come from their authors’ experiments. In the one independent coronary benchmark read here, adding clDice to nnU-Net raised the Betti error from 5.6 to 8.0.
- **Data.** None of the dataset descriptions read here pairs real X-ray angiograms with a 3D reference. The coronary methods of this series train and test on images simulated from CT volumes or their vessel labels, and labels differ in quality: the original ImageCAS labels score Dice 41.8 against the ImageCAS-X labels.
- **Simulators.** State the projector and its physics. Test on images from a more complete simulator than the training one where possible.

## 9. Open questions

- **A paired benchmark.** None of the dataset descriptions read here pairs real coronary or cerebral X-ray angiograms with a 3D reference of the same patient. How large the gap between simulated and real test images is for 2D-to-3D methods is not measured in the papers read here.
- **Topology losses on reconstruction.** The four losses were developed for segmentation of a volume that is seen. Whether they help when the volume is inferred from two projections, with false positives caused by the geometry, has not been tested in the papers read here.
- **Independent replication.** The only independent comparison read here concerns one loss on one coronary dataset. The relative merits of cbDice, Skeleton Recall, and Betti matching on coronary or cerebral trees have not been compared by others.
- **Metric conventions.** The HD95 convention, the library, and whether distances are computed on voxels or meshes are not stated in the papers read here, and three common libraries split between the two conventions (§2). A common, published implementation would make numbers across papers comparable.
- **Betti matching in 3D.** The implementation read here is only available in 2D [Stucki et al. 2022, Section 5 Discussion, ‘Limitations’], with patches of 48 × 48 pixels. Its cost on a full coronary volume is not reported in the papers read here.
- **Calibration for vessels.** Which unit (voxel, segment, or tree) a calibration measure should use for a vessel reconstruction has not been studied in the papers read here.

## 10. Check yourself

1.  A 1 mm branch carries 2% of a tree’s volume. About how much does deleting it lower Dice, and why only that much?
2.  A prediction deletes one branch entirely. What is its Betti number error, and which metric of §3 does register the deletion?
3.  On the toy tree, which of a 2 mm break, a deleted branch, a thinned branch, and a false bridge leaves clDice at exactly 1? Why?
4.  A stray blob 10 mm from the tree makes up 5.2% of the predicted boundary points and 2.7% of the pooled boundary points. What happens to HD and to each HD95 convention?
5.  Where is the gradient of the Skeleton Recall loss zero, and what keeps a network trained with it from predicting vessel everywhere?
6.  In ImageCAS-X, what happened to the lumen Dice and the Betti error when clDice was added to nnU-Net, and what limits the conclusion?

Answers

1.  About 1%: for small $v$, Dice ≈ $1 - v/(2V)$, half the deleted share. Each voxel counts the same, and a 1 mm tube has 16 times fewer voxels per millimetre than a 4 mm one (§1).
2.  Zero, because the tree is still one component without loops. clDice registers it, through topology sensitivity: on the toy tree it falls to 0.939 (§3).
3.  The thinned branch. Each skeleton still lies inside the other mask, so both topology precision and sensitivity stay at 1. clDice is blind to radius (§3).
4.  HD jumps to 11.90 mm, set by the point of the blob farthest from the label. The pooled HD95 stays at 0.28 mm, because the blob is under 5% of the pooled points. The larger of the two directed 95th percentiles jumps to 8.05 mm, because the blob is over 5% of the predicted points. All three numbers are for the toy tree with a 2 mm blob (ours, §2).
5.  Outside the tubed skeleton of the label. The overlap loss (Dice and cross-entropy) it is added to penalises false positives (§4).
6.  Dice rose from 89.8 to 90.0 and the Betti error from 5.6 to 8.0. One dataset, one reported configuration, and large standard deviations, with no test reported for this pair (§4).

## References

- Biguri et al. 2016. TIGRE: a MATLAB-GPU toolbox for CBCT image reconstruction. https://doi.org/10.1088/2057-1976/2/5/055010
- Bransby et al. 2026. ImageCAS-X: a dataset and benchmark for coronary artery segmentation and centerline extraction in coronary CT angiography. https://arxiv.org/abs/2608.30404
- Bransby et al. 2026 (benchmark page). ImageCAS-X: A dataset and benchmark for validating coronary vessel segmentation and centerline extraction in computed tomography angiography. https://kitbransby.github.io/ImageCAS-X/
- DeepMind surface-distance, metrics.py (commit ab4f900). surface-distance/surface_distance/metrics.py at ab4f900a207aece549bc9befb19d8904f302a99f · google-deepmind/surface-distance. https://github.com/google-deepmind/surface-distance/blob/ab4f900a207aece549bc9befb19d8904f302a99f/surface_distance/metrics.py
- Fan et al. 2016. A Point Set Generation Network for 3D Object Reconstruction from a Single Image. https://arxiv.org/abs/1612.00603
- Fu et al. 2024. 3DGR-CAR: Coronary artery reconstruction from ultra-sparse 2D X-ray views with a 3D Gaussians representation. https://arxiv.org/abs/2410.00404
- Gharleghi et al. 2022. Computed tomography coronary angiogram images, annotations and associated data of normal and diseased arteries. https://arxiv.org/abs/2211.01859
- Gopalakrishnan and Golland 2022. Fast Auto-Differentiable Digitally Reconstructed Radiographs for Solving Inverse Problems in Intraoperative Imaging. https://arxiv.org/abs/2208.12737
- Gopalakrishnan et al. 2026 (Nature). Rapid patient-specific neural networks for X-ray to volume registration. https://doi.org/10.1038/s41586-026-11045-x
- Guo et al. 2017. On Calibration of Modern Neural Networks. https://arxiv.org/abs/1706.04599
- Jiang et al. 2025. CTorch: PyTorch-Compatible GPU-Accelerated Auto-Differentiable Projector Toolbox for Computed Tomography. https://arxiv.org/abs/2503.16741
- Jiménez-Partinen et al. 2024. CADICA: a new dataset for coronary artery disease detection by using invasive coronary angiography. https://arxiv.org/abs/2402.00570
- Kirchhoff et al. 2024. Skeleton Recall Loss for Connectivity Conserving and Resource Efficient Segmentation of Thin Tubular Structures. https://arxiv.org/abs/2404.03010
- MedPy 0.5.2, metric/binary.py. medpy/medpy/metric/binary.py at 0.5.2 · loli/medpy. https://github.com/loli/medpy/blob/0.5.2/medpy/metric/binary.py
- Meng et al. 2026. Multi-Stage NeRF for Efficient 3D Coronary Artery Reconstruction from Two Narrow-Angle Angiographic Projections. https://arxiv.org/abs/2609.15550
- Metrics Reloaded (consortium recommendations). Metrics Reloaded: Recommendations for image analysis validation. https://pmc.ncbi.nlm.nih.gov/articles/PMC11182665/
- MONAI 1.6.2, hausdorff_distance.py. MONAI/monai/metrics/hausdorff_distance.py at 1.6.2 · Project-MONAI/MONAI. https://github.com/Project-MONAI/MONAI/blob/1.6.2/monai/metrics/hausdorff_distance.py
- MONAI 1.6.2, metrics/utils.py. MONAI/monai/metrics/utils.py at 1.6.2 · Project-MONAI/MONAI. https://github.com/Project-MONAI/MONAI/blob/1.6.2/monai/metrics/utils.py
- Popov et al. 2024 (ARCADE). Dataset for Automatic Region-based Coronary Artery Disease Diagnostics Using X-Ray Angiography Images. https://doi.org/10.1038/s41597-023-02871-z
- Reinke et al. 2023. Understanding metric-related pitfalls in image analysis validation. https://arxiv.org/abs/2302.01790
- Ren et al. 2026. PPCAR-Net: Projection-Refined Parametric 3D Coronary Artery Reconstruction from Sparse X-ray Angiographic Views. https://arxiv.org/abs/2610.09383
- Shi et al. 2024. Centerline Boundary Dice Loss for Vascular Segmentation. https://arxiv.org/abs/2407.01517
- Shit et al. 2020. clDice -- A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation. https://arxiv.org/abs/2003.07311
- Stucki et al. 2022. Topologically faithful image segmentation via induced matching of persistence barcodes. https://arxiv.org/abs/2211.15272
- Unberath et al. 2018. DeepDRR -- A Catalyst for Machine Learning in Fluoroscopy-guided Procedures. https://arxiv.org/abs/1803.08606
- Wang et al. 2026. Sparse-View 3D Coronary Reconstruction from Vessel Segmentations Using a Diffusion Prior. https://arxiv.org/abs/2611.04604
- Yang et al. 2023. The TopCoW Challenge -- Topology-Aware Circle of Willis Segmentation for CT and MR Angiography. https://arxiv.org/abs/2312.17670
- Yang et al. 2026 (TopBrain, abstract). TopBrain Segmentation Challenge for Whole Brain Vessel Anatomy. https://doi.org/10.64898/2026.05.28.26354312
- Zeng et al. 2022. ImageCAS: A Large-Scale Dataset and Benchmark for Coronary Artery Segmentation based on Computed Tomography Angiography Images. https://arxiv.org/abs/2211.01607
