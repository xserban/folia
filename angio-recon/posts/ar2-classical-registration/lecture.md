# Classical reconstruction and differentiable 2D/3D registration

Source: https://xserban.github.io/folia/angio-recon/posts/ar2-classical-registration/ · Version 0.11 (2026-12-22) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Çimen et al. 2016, 4.2.2. Back-projection Based Methods], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*This lecture builds on ar1.*

## Introduction

An angiogram is a projection. Each pixel records how much a ray from the X-ray source lost on its way through the patient, so depth along the ray is gone. There are three classical ways to get it back. The first uses two views: a vessel point seen in both is fixed where its two rays cross. The second uses many views from a rotating C-arm and solves for a whole volume, as computed tomography does. The third uses a volume acquired earlier, such as a CT angiogram, and searches for the C-arm pose under which a simulated radiograph of that volume matches the live image. This search is called 2D/3D registration.

Two cases recur. In the coronary case, two views of a coronary artery are taken at different moments, while the heart moves, and a review advises an angular difference between 35 and 145 degrees [Çimen et al. 2016, 4.2.2. Back-projection Based Methods]. In the cerebral case, a biplane system takes two views at right angles at the same moment, during one contrast injection [Frisken et al. 2025, Motivation], in the clinical case of §2 into the right internal carotid artery [Frisken et al. 2025, Data, ‘Clinical DSA’]. Head and brain vessels hardly move, but two views are still very few.

**Overview.** §1 shows how two views fix a point, and how a calibration error and a patient motion each enter the result. §2 explains why two views of a vessel tree produce false vessels, called ghosts, and which extra information removes them. §3 treats tomographic reconstruction: filtered back projection, iterative row-by-row solvers, total-variation minimisation, and the use of a prior image, written in one form and compared on a small numerical experiment. §4 shows how a radiograph is simulated from a volume, and what a differentiable simulator adds. §5 describes how a C-arm pose is represented and compared. §6 covers 2D/3D registration, from the shape of the loss to three recent methods. §7 collects the reported numbers with their datasets and metrics. ar1 sets up the projection geometry and the physics this lecture uses, and fixes the C-arm distances of the worked numbers. Learned reconstruction starts in ar3, neural fields follow in ar4, datasets and metrics are compared in ar7, and clinical use is the topic of ar8.

## Background

The ideas below are developed in ar1. They are restated here briefly, as standard background, not read for this lecture.

**Projection through a C-arm.** A C-arm carries an X-ray source on one side of the patient and a flat detector on the other. The source is treated as a point, and every pixel receives the ray that runs from the source to that pixel. The C-arm turns about a fixed point, the isocentre. Two distances fix the geometry: source to detector (SDD) and source to isocentre (SOD). This lecture uses the running geometry of the series, set in ar1: SOD = 765 mm, SDD = 990 mm, and a detector pixel of 0.278 mm. A point at the isocentre is then imaged with a magnification of 990/765 = 1.294. A point 10 mm closer to the source is magnified 990/755 = 1.311 (ours). In matrix form, a 3 × 4 *projection matrix* $P = K[R\,|\,\mathbf t]$ maps a point in homogeneous coordinates to a pixel. $K$ holds the detector quantities (SDD, pixel size, and centre), and $R$ and $\mathbf t$ hold the pose of the C-arm.

**Line integrals.** The detector measures intensity. After the negative logarithm of the ratio to the unattenuated intensity, $-\ln(I/I_0)$, is taken, each pixel holds the integral of the attenuation coefficient along its ray. This is the Beer-Lambert law, with a single energy and no scatter.

**A linear system.** Divide the volume into $n$ voxels and collect the $m$ pixel values of all views. The line integrals become $\mathbf y = A\mathbf x$, where row $i$ of $A$ holds the length of ray $i$ inside each voxel. With few views, $m$ is much smaller than $n$, and $A$ has a large null space: volumes whose integral along every measured ray is zero, and that can be added to any solution without changing the data. Reconstruction then needs extra assumptions, and choosing them is the subject of much of this series.

## 1. Two-view geometry and triangulation

**In short.** A vessel point seen in two views lies on two rays, one from each source, and the point is where the rays cross. If the views are nearly parallel, the rays cross at a shallow angle, and a small error in either ray moves the crossing far along the other: at 15 degrees the error is almost four times that at 90 degrees. A calibration error of the detector can move a ray without stopping the rays from crossing, so the data give no warning. A patient motion between the two views usually makes the rays miss each other, and the gap shows that something is wrong.

### Epipolar geometry

Take two views, 1 and 2, with sources $S_1$ and $S_2$, and a vessel point $\mathbf X$. The two sources and $\mathbf X$ span a plane, the *epipolar plane* of $\mathbf X$. The ray from $S_1$ through $\mathbf X$ lies in this plane, so its image in view 2 is the line where the plane meets detector 2, the *epipolar line*. The image of $\mathbf X$ in view 2 must lie on that line. This is epipolar geometry (standard background, not read for this lecture). It turns the search for a matching point from a whole image into a search along a line. In coronary reconstruction, correspondences between the centrelines of two views are found with epipolar geometry [Çimen et al. 2016, 4.2.2. Back-projection Based Methods], and the 3D points are then triangulated.

The distance of a detected point from its epipolar line, measured on the detector, is the *epipolar distance*. With perfect geometry and a static patient it is zero. A non-zero value means the geometry, the detection, or the patient has changed between the views.

### Triangulation

Each detected point $\mathbf p_k$ defines a ray $\mathbf o_k + t_k\mathbf d_k$, from the source $\mathbf o_k$ along a unit direction $\mathbf d_k$. With errors, two rays rarely meet. The *midpoint* method takes the two closest points, one on each ray, and returns their midpoint. Their distance is the *skew* of the two rays. With $b = \mathbf d_1\cdot\mathbf d_2$ and $\mathbf w = \mathbf o_1 - \mathbf o_2$, the closest points are at $$
t_1 = \frac{b\,(\mathbf d_2\cdot\mathbf w) - \mathbf d_1\cdot\mathbf w}{1 - b^2}, \qquad
t_2 = \frac{(\mathbf d_2\cdot\mathbf w) - b\,(\mathbf d_1\cdot\mathbf w)}{1 - b^2}.
$$ The denominator $1 - b^2$ is $\sin^2\theta$, with $\theta$ the angle between the rays. It goes to zero as the views become parallel. This is where the sensitivity to the angle comes from.

### Error from a detector offset

Consider a point at the isocentre and suppose detector 2 is off by 1 mm along its horizontal axis, for example from a calibration error. On the detector this is 1 mm. At the isocentre, divided by the magnification of 1.294, it moves ray 2 sideways by 0.773 mm. The crossing with ray 1 then slides along ray 1 by 0.773 mm divided by $\sin\theta$. Table 1 compares this rule with the exact error of the midpoint (ours).

| Angle between views   | 90°   | 60°   | 45°   | 30°   | 15°   | 10°   |
|-----------------------|-------|-------|-------|-------|-------|-------|
| Exact 3D error (mm)   | 0.773 | 0.893 | 1.094 | 1.548 | 2.997 | 4.476 |
| Rule 0.773/sin θ (mm) | 0.773 | 0.892 | 1.093 | 1.545 | 2.986 | 4.450 |

*Table 1. 3D error of midpoint triangulation from a 1 mm offset of detector 2, point at the isocentre, SOD 765 mm, SDD 990 mm (ours).*

At 15 degrees the error is 3.9 times that at 90 degrees. The skew and the epipolar distance are zero at every angle in Table 1 (ours). The offset lies in the epipolar plane, so it moves ray 2 within that plane, and the two rays still meet. They meet at the wrong place. Nothing in the two images reveals the error. Only a third view, a calibration object, or a registration to a known volume can reveal it.

Now keep the detectors exact and let the point move 5 mm along the rotation axis between the two acquisitions, which is perpendicular to the epipolar plane. The rays no longer meet. Their skew is 5.0 mm at every angle, and the image in view 2 lies 6.47 mm off the epipolar line, which is 5 mm times the magnification (ours). The midpoint is 2.50 mm from the true position at 90 degrees and 2.72 mm at 10 degrees (ours). Motion perpendicular to the epipolar plane is visible, and it splits the difference between the two positions. Motion within the plane behaves like the detector offset and remains hidden.

**Figure 1.** Triangulation error against the angle between two views. Left: the plane that contains both sources, seen from above, with the true ray 2 in grey, the ray of an offset detector in colour, and the true and estimated points. Right: the 3D error against the angle for a 1 mm detector offset (line, with the rule 0.773/sin θ dashed) and for a 5 mm motion along the rotation axis (second line). *Try:* move the angle from 90 to 15 degrees and watch the estimate slide along ray 1, while the skew stays zero for the offset and 5 mm for the motion. Geometry of ar1: SOD 765 mm, SDD 990 mm, point at the isocentre.

The practical advice in coronary angiography follows from the same geometry. A review of coronary reconstruction asks for two views at the same cardiac phase, with an angular difference between 35 and 145 degrees [Çimen et al. 2016, 4.2.2. Back-projection Based Methods], without overlap or foreshortening. By the rule above, 35 degrees costs a factor of 1.74 over 90 degrees (ours).

#### Where the geometry comes from (research level)

A C-arm reports its angles and distances in the image header, but this is not the full geometry. A recent registration paper notes that the stored positioner angles and distance give only three of the six degrees of freedom required to describe a C-arm pose [Gopalakrishnan et al. 2025b, Appendix M.8 Parsing partial pose parameters in DICOM headers]. During interventions the operator pans the detector and narrows the field, resulting in unique intrinsic parameters for each X-ray [Gopalakrishnan et al. 2025b, Section 4 Patient-specific networks in 5 minutes]. For coronary work, table movements are common during image acquisition [Çimen et al. 2016, 4.2.2. Back-projection Based Methods], and some methods therefore estimate the geometry together with the vessels. The same review warns that joint optimisation aggravates the problem by increasing its ill-posedness [Çimen et al. 2016, 4.1.2. Image Acquisition Geometry and Calibration]. An early C-arm system for 3D angiography used projection matrices directly in a voxel-driven back projection [Navab et al. 1998 (abstract), Abstract], which makes the pixel size and the source-to-detector distance unnecessary. For the weighting of the projections it computed the C-arm motion without decomposing the matrices, because of the numerical instability of their decomposition into intrinsic and extrinsic parameters [Navab et al. 1998 (abstract), Abstract].

Table 1 also checks the rule. It is a first-order result, exact at 90 degrees and 0.6% low at 10 degrees (ours), because the offset also changes the direction of ray 2 slightly.

## 2. Correspondence, ghosts, and constraints

**In short.** A vessel tree has many points on the same epipolar line, so a point in one view has several candidate partners in the other. Every wrong pairing produces a point in space that does not exist, a ghost, and the two images cannot tell it from a real one. More views remove ghosts, but cost dose and time. Extra information can do the same: the vessel radius, or the time at which the contrast agent arrives, must agree for a true pair. Moving vessels add a second problem, because the two views no longer show the same shape.

### Ghosts

Put two vessel points $A$ and $B$ in the same epipolar plane. Each view shows two dots on one epipolar line. Pairing $A$ in view 1 with $A$ in view 2 gives $A$, and likewise for $B$. Pairing $A$ with $B$, and $B$ with $A$, gives two more crossings. All four pairs meet exactly, with zero skew (ours). With $A$ at (0, −10, 0) mm and $B$ at (10, 15, 0) mm, the false crossing of $A$ in view 1 with $B$ in view 2 lies at x = −35.2 mm for views 30 degrees apart and at x = 10.3 mm at 90 degrees (ours). Figure 2 shows the construction. A real tree has many vessels per epipolar line, and the false points form false vessels. A review of coronary methods notes that epipolar lines usually do not produce a single match [Çimen et al. 2016, 4.2.2. Back-projection Based Methods]. One remedy is a *soft* epipolar constraint, which allows a point in the first view to match a point that is not strictly on the epipolar line but around it [Çimen et al. 2016, 4.2.2. Back-projection Based Methods], and orders the matches along the vessel, for instance by dynamic programming. When there is substantial vessel overlap or foreshortening, two projection images are not enough for correspondence [Çimen et al. 2016, 4.2.4. Multi-view Model-based Reconstruction].

**Figure 2.** Correspondence ghosts in one epipolar plane, seen from above. Two vessel points (black) are imaged by two views. Each view sees the two points on one epipolar line. The four pairings give four crossings: the two true points and two ghosts (open circles), all with zero skew. *Try:* change the angle between the views and watch the ghosts move, from 64 mm beyond the nearest true point at 20 degrees to within 0.4 mm of the corners of the rectangle spanned by the two true points at 90 degrees. Positions in mm, same geometry as Figure 1.

Matched and triangulated points give a centreline, not a vessel wall. Assessment of stenosis severity or simulations demand the reconstruction of arterial lumen walls [Çimen et al. 2016, 4.2.5. Vascular Lumen Reconstruction] as well. The basic classical approach uses the vessel diameter from only one view [Çimen et al. 2016, 4.2.5. Vascular Lumen Reconstruction], scales it to remove the magnification, and fits a circular cross section perpendicular to the 3D vessel axis [Çimen et al. 2016, 4.2.5. Vascular Lumen Reconstruction]. Later methods combine diameters from several views, for example with an ellipse fitting method for two views [Çimen et al. 2016, 4.2.5. Vascular Lumen Reconstruction]. Learned vessel models with radii are in ar3.

### Volumetric reconstruction from two views

Triangulation and the methods below are one operation seen at two scales (ours). Back-projecting a single detector point gives the ray through it, and triangulation keeps the place where the rays from two views cross. Back-projecting a whole image does the same for every pixel at once: each pixel’s value is spread along its ray, and the volume collects the sum. A ghost is the same event in both cases, rays from different vessels crossing where there is no vessel. With many views, the same back projection, after filtering, is the tomography of §3, and learned methods that back-project and then denoise (ar3) start from it too.

A second family skips explicit matching. Each view is first turned into a map that is high on vessels, for example with a vesselness filter that uses all eigenvalues of the Hessian [Frangi et al. 1998 (abstract), Abstract]. The maps are back-projected into the volume, each along its rays, and the back-projected values are combined, for example by averaging or minimising distances, to give each voxel a vesselness value [Frisken et al. 2025, Reconstructing 3D vesselness volumes from biplanar DSA]. Ghosts appear here too: the volumes contain false vessel structure where the reconstruction is ambiguous [Frisken et al. 2025, Background].

A study of cerebral angiography measured this on synthetic data (Frisken et al. 2025). The vessel models come from magnetic resonance angiograms (MRA) of 61 healthy adults [Frisken et al. 2025, Data, ‘Synthetic DSA’], and the projections use SDD 1000 mm and 0.25 mm pixels, values described as typical of clinical systems [Frisken et al. 2025, Data, ‘Synthetic DSA’] and close to the geometry of ar1. Table 2 reports one right internal carotid artery (RICA) circulation reconstructed from 2, 4, 8, and 16 views [Frisken et al. 2025, Synthetic DSA]. With two views, the reconstruction suffers from severe ghosting [Frisken et al. 2025, Reconstructing 3D vesselness volumes from biplanar DSA]. The study then adds constraints for two views. Each pixel of an annotated image stores the distance to the nearest centreline, the vessel radius, the contrast arrival time, and the projected contrast velocity [Frisken et al. 2025, Data, ‘Synthetic DSA’], and the reconstruction reduces the vesselness where the back-projected radius, arrival time, or shared velocity component of the two views differ by more than a threshold [Frisken et al. 2025, Reconstructing 3D vesselness volumes from biplanar DSA].

| Reconstruction (one RICA circulation, synthetic) | Accuracy                                              | Sensitivity | Specificity | clDice |
|--------------------------------------------------|-------------------------------------------------------|-------------|-------------|--------|
| 2 views, no constraints (paper’s Table 1)        | 0.820 [Frisken et al. 2025, Synthetic DSA, ‘Table 1’] | 0.00598     | 0.820       | 0.0520 |
| 4 views, no constraints (paper’s Table 1)        | 0.946 [Frisken et al. 2025, Synthetic DSA, ‘Table 1’] | 0.00519     | 0.946       | 0.154  |
| 8 views, no constraints (paper’s Table 1)        | 0.977 [Frisken et al. 2025, Synthetic DSA, ‘Table 1’] | 0.00501     | 0.977       | 0.303  |
| 16 views, no constraints (paper’s Table 1)       | 0.984 [Frisken et al. 2025, Synthetic DSA, ‘Table 1’] | 0.00500     | 0.984       | 0.383  |
| 2 views, no constraints (paper’s Table 2)        | 0.841 [Frisken et al. 2025, Synthetic DSA, ‘Table 2’] | 0.00584     | 0.841       | 0.0583 |
| 2 views, combined constraints (paper’s Table 2)  | 0.995 [Frisken et al. 2025, Synthetic DSA, ‘Table 2’] | 0.00226     | 0.998       | 0.488  |

*Table 2. Constrained two-view reconstruction against unconstrained reconstruction from 2 to 16 views, one synthetic right internal carotid circulation, the paper’s own method and numbers. Accuracy, specificity, and clDice are higher with constraints than with 16 views, while sensitivity decreases, which shows as gaps along vessels [Frisken et al. 2025, Synthetic DSA, ‘Table 1’].*

#### Motion: gating and compensation (research level)

Coronary arteries move with the heartbeat and with breathing. Breathing is reduced by a breath-hold [Çimen et al. 2016, 4.1.3. Handling of Cardiac and Respiratory Motion]. For the heartbeat, *retrospective ECG gating* selects the images taken at the same cardiac phase [Çimen et al. 2016, 4.1.3. Handling of Cardiac and Respiratory Motion]. Gating discards the images outside the chosen phase window, and a wider window keeps more images but also more motion. A trade-off has to be made regarding the size of the gating window [Schwemmer et al. 2013 (abstract), Abstract]. Motion compensation keeps all images and instead brings their contributions to the same time point [Çimen et al. 2016, 4.3.3. Motion Compensated Tomographic Reconstruction]. A common scheme reconstructs a gated volume first, then estimates the motion by registering forward projections of that volume to the X-ray images [Çimen et al. 2016, 4.3.4. Gated and Motion Compensated Tomographic Reconstruction], and reconstructs again with the motion applied. One such method uses a deformable 2D–2D registration between the forward projection of an initial gated reconstruction and the original projection data [Schwemmer et al. 2013 (abstract), Abstract]. On six clinical datasets [Schwemmer et al. 2013 (abstract), Abstract] it reports an average reduction of motion artefacts by 13 ± 6% and vessel sharpness improved by 25 ± 12% [Schwemmer et al. 2013 (abstract), Abstract]. Only the abstract of that paper was available for this lecture.

#### Accuracy, sensitivity, and clDice in the two-view table (research level)

Accuracy and specificity in Table 2 are equal to three digits in five of the six rows. Vessel voxels are a tiny fraction of the volume, so almost all voxels are background, and the fraction of all voxels classified correctly is almost the fraction of background voxels classified correctly. The paper names the cause for its sensitivity values: sensitivity is small and decreases due to unbalanced data [Frisken et al. 2025, Synthetic DSA]. In our reading, a sensitivity of 0.006 says more about the vesselness threshold than about missed vessels in the usual sense. clDice, which compares centrelines, is the more informative column here (ar7). In the paper’s Table 2, the three single-constraint rows are all labelled “Optimized” without naming the constraint. The text lists the constraints as radius, time, and velocity, but not the order of the rows, so they are left out of Table 2 above. The two “no constraints” rows differ, 0.820 against 0.841, and the paper does not say why.

**A clinical case.** The study also reports one clinical biplane case, for which the geometry relative to the patient was found by registering the angiograms to the CT with xvr [Frisken et al. 2025, Registering x-rays to a CT volume], a method of §6. The authors state that their registration is accurate to within a few degrees [Frisken et al. 2025, Limitations]. A rotation error of 2 degrees about the isocentre moves a point 50 mm away from it by 1.7 mm (ours), seven times the 0.25 mm pixel of the study’s synthetic projections. Manual work is still large: contouring took about 15 minutes per view [Frisken et al. 2025, System].

## 3. Tomographic reconstruction

**In short.** With many views from a rotating C-arm, the whole volume can be computed instead of single points. The classical one-step method smears every projection back through the volume after sharpening it with a filter. With few views it leaves streaks. Iterative methods instead improve a guess until its simulated projections match the data, and they can add assumptions: no negative attenuation, few edges, or similarity to an earlier image. Contrast-filled vessels fill a small part of the volume, which is the kind of image such assumptions suit.

### The linear system and its size

Tomography solves $\mathbf y = A\mathbf x$ for the volume $\mathbf x$, as set up in the background. $A$ is very sparse but enormous: for a cone-beam geometry with 360 projections, one toolbox paper computes a matrix that requires 320 Gb of memory even using optimised sparse storage [Biguri et al. 2016, 2.2. Image reconstruction problem]. Practical codes therefore never store $A$. They compute $A\mathbf x$, the *forward projection*, and $A^\top\mathbf y$, the *back projection*, on the fly, ray by ray or voxel by voxel. Every method below is built from these two operations.

### Filtered back projection and FDK

Back projection alone spreads each measured value evenly along its ray, which blurs the volume. For complete parallel-beam data the exact inverse filters each projection first with a *ramp filter*, whose response grows linearly with spatial frequency, and then back-projects. This is filtered back projection (FBP) (standard background, not read for this lecture). Feldkamp, Davis, and Kress adapted the inversion to cone-beam geometry [Biguri et al. 2016, 2.2. Image reconstruction problem], and their algorithm, FDK, is the one most end users run. A C-arm usually rotates through a little more than 180 degrees, a *short scan*, and the doubly measured rays are then down-weighted (standard background, not read for this lecture).

FDK is fast and needs no tuning. Its limits come from its assumptions. It performs poorly in less ideal scenarios [Biguri et al. 2016, 1. Introduction] and copes poorly with beam hardening or photon scattering [Biguri et al. 2016, 2.2. Image reconstruction problem]. With too few projections, streaking artefacts are inevitable [Chen et al. 2008, Abstract]. When data are incomplete, analytic algorithms implicitly make very unrealistic assumptions about the missing data [Sidky and Pan 2008, 1. Introduction].

### SART

Iterative methods start from a guess, usually zero, and correct it. The *algebraic reconstruction technique* (ART) takes one ray at a time, compares its measured value with the forward projection of the current guess, and spreads the difference back along that ray. The family of the simultaneous algebraic reconstruction technique (SART) derives from the Kaczmarz method and works projection by projection instead of row by row [Biguri et al. 2016, 2.4. Algorithms]. In the version used for the experiment below, one sweep visits the views in turn. For view $k$ with rays $i$, voxel $j$ is updated by $$
x_j \leftarrow \max\!\Big(0,\; x_j + \lambda\,\frac{\sum_i a_{ij}\,(y_i - \mathbf a_i\cdot\mathbf x)/\sum_l a_{il}}{\sum_i a_{ij}}\Big),
$$ where $\mathbf a_i$ is row $i$ of $A$ and $\lambda$ = 0.5 is a relaxation factor. Each ray’s error is divided by its length and spread back. The $\max(0,\cdot)$ enforces that attenuation is never negative, the *positivity* constraint.

### Total-variation constrained reconstruction

With few views, many volumes fit the data, and SART returns one of them depending on where it starts. Constrained total variation minimisation chooses the one with the smallest total variation, the sum of the gradient magnitude over the image, which favours piecewise-constant images with few edges. Sidky and Pan’s ASD-POCS algorithm, for adaptive steepest descent combined with projection onto convex sets (POCS), solves $$
\min_{\mathbf x}\ \mathrm{TV}(\mathbf x) \quad\text{subject to}\quad \|A\mathbf x - \mathbf y\|_2 \le \varepsilon,\quad \mathbf x \ge 0 .
$$ The data condition is an inequality because there will be inconsistencies, including a simplified data model, noise, and X-ray scatter [Sidky and Pan 2008, 2.2. Formulation of the optimization problem and constraints on the solution], and $\varepsilon$ accommodates all sources of data inconsistency [Sidky and Pan 2008, 2.2. Formulation of the optimization problem and constraints on the solution]. The algorithm combines two steps. ART together with the positivity projection is POCS [Sidky and Pan 2008, 2.4. ASD-POCS: an algorithm for constrained, TV-minimization, ‘2.4.1. ASD-POCS’], and the method alternates POCS steps with TV steepest descent [Sidky and Pan 2008, 2.4. ASD-POCS: an algorithm for constrained, TV-minimization, ‘2.4.1. ASD-POCS’]. This kind of reconstruction is related to compressed sensing: a signal that is sparse in some representation can be recovered from fewer measurements than its number of unknowns. Vessels fit the assumption well. Sidky and Pan cite earlier work in which images of contrast-filled vessels, sparse as voxels, were reconstructed accurately from as few as 15 projection views [Sidky and Pan 2008, 1. Introduction]. In a toolbox paper, the TV family is particularly good when the data are very noisy or the number of projections is reduced [Biguri et al. 2016, 2.4. Algorithms].

### Prior image constrained compressed sensing

In an ECG-gated cardiac acquisition, every heartbeat contributes a few views, but together all heartbeats sample the full set of angles [Chen et al. 2008, Abstract]. PICCS uses this. A prior image is reconstructed by FBP from the union of the interleaved data sets [Chen et al. 2008, Abstract], and each time frame is then reconstructed as $$
\min_{\mathbf x}\ \kappa\,\|\Psi_1(\mathbf x - \mathbf x_P)\|_1 + (1-\kappa)\,\|\Psi_2\mathbf x\|_1 \quad\text{subject to}\quad A\mathbf x = \mathbf y ,
$$ where $\mathbf x_P$ is the prior image and $\Psi_1, \Psi_2$ are sparsifying transforms, both the discrete gradient in the paper, so that both terms are total variations. The weight, called α in the paper and κ here to keep α for the C-arm angle, was 0.91 [Chen et al. 2008, Abstract]. The frame only has to differ from the prior by a sparse change. The validation used one anaesthetised 47 kg swine [Chen et al. 2008, Abstract].

### The four methods in one constrained form

The four methods differ in the term $\mathcal R$ they minimise and in how strictly they enforce the data: $$
\min_{\mathbf x}\ \mathcal R(\mathbf x) \quad\text{subject to}\quad \|A\mathbf x - \mathbf y\|_2 \le \varepsilon,\quad \mathbf x \ge 0 .
$$

| Method    | $\mathcal R(\mathbf x)$                                           | Data                 | What it adds             |
|-----------|---------------------------------------------------|----------------------|--------------------------|
| FBP / FDK | none (closed-form inversion, not an optimisation) | used once            | speed, no parameters     |
| SART      | none, the starting point and the iteration decide | $\varepsilon \to 0$ by iteration | positivity, any geometry |
| ASD-POCS  | $\mathrm{TV}(\mathbf x)$                                           | $\varepsilon > 0$              | few edges                |
| PICCS     | $\kappa\,\mathrm{TV}(\mathbf x - \mathbf x_P) + (1-\kappa)\,\mathrm{TV}(\mathbf x)$                                           | $\varepsilon = 0$              | a prior image            |

*Table 3. The four reconstruction methods in one constrained form. For PICCS the paper states only the data equation as the constraint.*

### A numerical experiment with six discs

Figure 3 runs three of the methods on a 40 × 40 image with six discs, like vessel cross-sections, value 1 on a background of 0 (ours). The projections are parallel beams over 180 degrees. Table 4 uses data without noise, so there the only difficulty is the number of views. A slider in the figure adds Gaussian noise whose standard deviation is a set percentage of the largest noise-free ray value, with one fixed random draw. Six views give 354 ray values for 1,600 unknowns. TV here is a simplified ASD-POCS: each SART sweep is followed by ten normalised TV descent steps whose size is scaled by the size of the SART step. It has no adaptive step reduction and no stopping test on $\varepsilon$. Table 4 gives the root-mean-square error (RMSE) against the true image and the Dice overlap.

| Views | FBP RMSE / Dice | SART RMSE / Dice | TV RMSE / Dice |
|-------|-----------------|------------------|----------------|
| 4     | 0.363 / 0.539   | 0.110 / 0.900    | 0.101 / 0.900  |
| 6     | 0.237 / 0.826   | 0.077 / 0.961    | 0.068 / 0.961  |
| 8     | 0.167 / 0.933   | 0.039 / 0.989    | 0.029 / 1.000  |
| 12    | 0.112 / 0.974   | 0.024 / 1.000    | 0.016 / 1.000  |
| 20    | 0.068 / 0.992   | 0.013 / 1.000    | 0.009 / 1.000  |
| 40    | 0.050 / 1.000   | 0.005 / 1.000    | 0.004 / 1.000  |

*Table 4. Root-mean-square error and Dice score (threshold 0.5) of the toy reconstructions, 50 iterations for SART and TV, no noise (ours).*

FBP needs about 20 views for a Dice score above 0.99, and at 8 views its RMSE is 4.3 times that of SART. SART reaches a Dice score of 0.989 with 8 views and 1.000 with 12. TV lowers the RMSE of SART at every number of views, by 8% at 4 views and by up to 35% at 20 (ours, from the unrounded values of Table 4). Without noise the gain is modest, probably because positivity alone already excludes many of the images that fit the data. With noise, SART fits the noise as well, and the advantage of TV grows at every number of views (ours): at 8 views the RMSE of SART exceeds that of TV by 0.010 without noise and by 0.080 with noise of 10% (0.239 against 0.159, Dice 0.695 against 0.842), and the relative gain rises from 26% to 33%. The relative gain does not rise at every step in noise, but it is larger at 10% than without noise at every number of views. FBP does not catch up with the iterative methods even at 40 views, where its RMSE is still ten times that of SART (ours). It has no positivity, and a discrete ramp filter on this coarse grid is only an approximation of the exact inverse.

**Figure 3.** Reconstruction of six discs from few parallel-beam views. From left: the true image, filtered back projection, SART with positivity, and SART alternated with total-variation descent (a simplified ASD-POCS). The readout gives RMSE and Dice score at threshold 0.5. *Try:* with the noise at 0, go from 40 views down to 4 and watch the streaks of FBP appear first, while the iterative results recover every disc down to 8 views and lose the smallest disc, wholly or in part, at 4 to 6 views. Then raise the noise to 10% at 8 views: SART breaks up into scattered specks while the TV result keeps the discs more nearly whole, and the RMSE difference in the readout grows from 0.010 to 0.080. 50 iterations, 40 × 40 pixels, noise in % of the largest noise-free ray value (ours).

#### Convergence, back projectors, and data sufficiency (research level)

**Optimality test.** At a solution of the constrained problem, the gradient of TV and the gradient of the data term, both masked by the indicator function of the image estimate [Sidky and Pan 2008, 2.3. Algorithm selection and necessary conditions for the image solution], that is, restricted to the voxels where the image is positive, must point in exactly opposite directions [Sidky and Pan 2008, 2.3. Algorithm selection and necessary conditions for the image solution]. ASD-POCS monitors the cosine of the angle between them, called $c_\alpha$ in the paper, ideally −1 [Sidky and Pan 2008, 2.3. Algorithm selection and necessary conditions for the image solution]. In the authors’ experience there are often only imperceptible changes in the image after [Sidky and Pan 2008, 2.3. Algorithm selection and necessary conditions for the image solution] the cosine falls below −0.5. Convergence is slow: the large number of iterations to achieve near convergence may lead to questions about the algorithm practicality [Sidky and Pan 2008, 3.2. Reconstructions from data generated by a continuous object data model, ‘3.2.2. Jaw p…], and one loop took 280 seconds for the jaw phantom [Sidky and Pan 2008, 2.4. ASD-POCS: an algorithm for constrained, TV-minimization, ‘2.4.2. Pseudo-code for the…] in 2008. On a simulated disc phantom with 25 views [Sidky and Pan 2008, 3.1. Reconstructions from data generated by the matched projection model], where the number of samples is a quarter of the number of voxels [Sidky and Pan 2008, 3.1. Reconstructions from data generated by the matched projection model], the TV result was very accurate, while POCS alone left significant artefacts [Sidky and Pan 2008, 3.1. Reconstructions from data generated by the matched projection model]. Our toy does not test the $\varepsilon$ condition, and in it the TV result fits the data less closely than SART at every number of views and every noise level of Figure 3, while its error against the truth is lower (ours). Without noise, at 4 views its total variation, 87.6, is below that of the true image, 102.0, and SART’s is above, 109.7 (ours): the prior pulls the image past the truth.

**Variants of SART.** The simultaneous iterative reconstruction technique (SIRT), ordered-subsets SART (OS-SART), and SART update the image using all projections, subsets of projections, or projection by projection [Biguri et al. 2016, 2.4. Algorithms]. The more data used in one update, the faster each iteration, but the slower the convergence in number of iterations [Biguri et al. 2016, 2.4. Algorithms].

**Matched back projection.** The back projection in FDK uses its own distance weights, which makes the back projection operator not equivalent to the transpose of the projector [Biguri et al. 2016, 2.3. Toolbox structure, ‘2.3.1. Projection and back projection’]. Methods that assume $A^\top$, such as conjugate gradients, then solve a slightly different problem. The toy uses an exactly matched pair.

**Data sufficiency.** ar1 states the data-sufficiency condition for cone-beam reconstruction, Tuy’s condition, and shows that a circular run does not meet it. For coronary work, a review adds that even extended rotational angiography does not satisfy the Tuy-Smith data sufficiency condition [Çimen et al. 2016, 4.3. Tomographic Reconstruction].

**Coronary tomography.** For coronary arteries, a review of the field makes similar points. Tomographic methods generally demand more X-ray images with a larger angular coverage [Çimen et al. 2016, 4.3. Tomographic Reconstruction], all of them assume calibrated geometry [Çimen et al. 2016, 4.1.2. Image Acquisition Geometry and Calibration], and gated methods use sparsity: the forward projection equations are used as constraints and the L1 norm of the reconstruction is minimised [Çimen et al. 2016, 4.3.2. Gated Tomographic Reconstruction].

**PICCS protocol.** In the swine study of PICCS, the data were down-sampled by a factor of 32, which corresponds to 20 views per heartbeat [Chen et al. 2008, Abstract], and the frames were gated with a 261 ms window centred at 75% of the R-R interval [Chen et al. 2008, Abstract].

## 4. Rendering a radiograph from a volume

**In short.** Registration needs to simulate what the C-arm would see from a given pose. The simplest simulation adds up the CT values along each ray, voxel by voxel. This is fast and close to the real image, but it leaves out scattered radiation and the energy spread of the beam. More realistic simulators exist and are slower. A simulator written so that a computer can also report how each pixel would change if the pose changed slightly, a differentiable one, lets the pose be improved by following that slope.

### Digitally reconstructed radiographs

A digitally reconstructed radiograph (DRR) is a simulated radiograph of a CT volume. For a ray from source $\mathbf s$ to pixel $\mathbf p$, the attenuation is the line integral of the volume, and in a voxel grid it becomes a sum: the length of the ray inside each voxel times the voxel value. DiffDRR writes the total energy attenuation experienced by the X-ray by the time it reaches pixel $\mathbf p$ [Gopalakrishnan and Golland 2022, Section 2.1 DRR Generation] in exactly this form, with the ray parameterised from 0 at the source to 1 at the pixel. Siddon’s method provides a parametric method to identify the plane intersections [Gopalakrishnan and Golland 2022, Section 2.2 Siddon’s Method and Its GPU Extensions]: it computes where the ray crosses each plane of the voxel grid in x, y, and z, sorts the crossings [Gopalakrishnan and Golland 2022, Section 2.2 Siddon’s Method and Its GPU Extensions], and sums the segment lengths times the voxel values.

### Physics-realistic and differentiable renderers

A DRR is the Beer-Lambert model with one energy and no scatter. DiffDRR states that this model does not account for patterns of reflection and scattering that are present in real X-ray systems [Gopalakrishnan and Golland 2022, Section 2.1 DRR Generation], and that such DRRs are not realistic because they do not model any form of scattering [Gopalakrishnan and Golland 2022, Section 4 Discussion]. DiffPose likewise ignores second-order effects such as scattering and beam hardening [Gopalakrishnan et al. 2023, Section 3 Preliminaries].

DeepDRR models the physics in more detail. Its authors point out that ray tracing only considers a single material in the mono-energetic case and thus fails to model beam hardening [Unberath et al. 2018, Section 2.1 Background and Requirements], and that statistical processes such as scattering cannot be modelled [Unberath et al. 2018, Section 2.1 Background and Requirements]. It was built to produce realistic training images. The paper does not mention gradients or differentiability.

DiffDRR is written in a framework with automatic differentiation, so the derivative of every pixel with respect to the pose comes from the same code that renders the image. The gradients it obtains this way are within 0.05 ± 0.01 of those computed via forward finite differences [Gopalakrishnan and Golland 2022, Section 3.1 Performance Analysis, ‘Results’], and are cheaper to compute, 35.1 ms against 400.5 ms [Gopalakrishnan and Golland 2022, Section 3.1 Performance Analysis, ‘Results’], a ratio of 11.4 (ours).

| Renderer             | Physics                                            | Pose gradients            | Reported time                                                                      |
|----------------------|----------------------------------------------------|---------------------------|------------------------------------------------------------------------------------|
| Siddon DRR (DiffDRR) | line integral, one energy, no scatter              | automatic differentiation | 35.1 ms for a gradient (paper’s benchmark)                                         |
| DeepDRR              | materials, energy spectrum, learned scatter, noise | not discussed             | 2.0 s per 615 × 479 image [Unberath et al. 2018, Section 3.1 Framework Validation] |

*Table 5. Two ways to render a radiograph from CT, with each paper’s own timing. The hardware and image sizes differ, so the times are not comparable with each other.*

Normalised and edge-based similarity measures discount a smooth additive background, which is one reason a simple DRR can be enough for registration (our reasoning, not tested in this lecture). §6 shows the results obtained with simple DRRs.

#### Ray-tracing variants (research level)

Siddon-Jacobs finds the next crossing step by step [Gopalakrishnan and Golland 2022, Section 2.2 Siddon’s Method and Its GPU Extensions] instead of sorting all of them, and this variant is commonly implemented in CUDA and C++ [Gopalakrishnan and Golland 2022, Section 2.2 Siddon’s Method and Its GPU Extensions] in GPU renderers. The voxel-exact path lengths have a cost: a toolbox paper notes that Siddon’s method introduces discretisation square-block artefacts due to the finite size of the voxels [Biguri et al. 2016, 2.3. Toolbox structure, ‘2.3.1. Projection and back projection’] and offers an interpolating projector instead.

**DeepDRR and DiffDRR in detail.** DeepDRR has four modules: material decomposition of the CT by a segmentation network, a material- and spectrum-aware ray-tracing projector, a neural-network estimate of Rayleigh scatter, and the injection of quantum and readout noise [Unberath et al. 2018, Section 2.2 DeepDRR, ‘Overview’]. DiffDRR’s geometry has a radius acting as a scaling factor, three rotational, and three translational degrees of freedom [Gopalakrishnan and Golland 2022, Section 2.4 Differentiating DRRs with Respect to Imaging Parameters].

## 5. Pose on SE(3)

**In short.** The pose of a C-arm, or of a bone, is a rotation and a shift. Rotations are awkward to put into numbers: three angles lose a degree of freedom in some orientations, and averaging two rotations entry by entry gives something that is not a rotation. Recent registration methods describe a pose by six numbers in which rotation and shift are tied together, and they measure the distance between two poses in millimetres, so that an error in angle and an error in position can be added.

### Rotations, translations, and the C-arm angles

A rigid motion maps a point $\mathbf X$ to $R\mathbf X + \mathbf t$, with $R$ a rotation matrix (orthogonal, determinant +1) and $\mathbf t$ a translation. In homogeneous coordinates it is the 4 × 4 matrix $$
T = \begin{bmatrix} R & \mathbf t\\ \mathbf 0^\top & 1\end{bmatrix}.
$$ All such matrices form the group SE(3). C-arms report rotations as angles: commercial C-arms define rotation matrices using Euler angles [Gopalakrishnan et al. 2025b, Geometry of the C-arm], $R = R_z(\alpha)R_x(\beta)R_y(\gamma)$, with $\alpha$ the left-right anterior oblique angle (LAO/RAO), $\beta$ the cranial-caudal angle (CRA/CAU), and $\gamma$ a third angle about the y axis, which the paper does not name. Their order agrees with ar1’s beam direction (details below). Euler angles, axis-angle vectors, and quaternions suffer from degeneracies that can make pose estimation difficult, such as gimbal lock or discontinuities in the representation space [Gopalakrishnan et al. 2023, Section 3 Preliminaries]. In gimbal lock, two of the three Euler axes line up, and one degree of freedom is lost.

### The exponential map

A pose can instead be written as a vector $\boldsymbol\xi = (\boldsymbol\omega, \mathbf u)$ of six numbers, an element of the Lie algebra se(3), the tangent space of SE(3) at the identity. Let $\theta = \|\boldsymbol\omega\|$ and let $W$ be the matrix with $W\mathbf v = \boldsymbol\omega\times\mathbf v$. The exponential map gives the pose (standard background, not read for this lecture): $$
R = I + \frac{\sin\theta}{\theta}W + \frac{1-\cos\theta}{\theta^2}W^2, \qquad
\mathbf t = \Omega\,\mathbf u,\quad \Omega = I + \frac{1-\cos\theta}{\theta^2}W + \frac{\theta-\sin\theta}{\theta^3}W^2 .
$$ $R$ is a rotation by $\theta$ about the axis $\boldsymbol\omega/\theta$. The translation is not $\mathbf u$ itself, but $\mathbf u$ bent by the matrix $\Omega$, which depends on the rotation. Take $\boldsymbol\omega$ = 15 degrees about the z axis and $\mathbf u$ = (10, −5, 8) mm. Then $R$ turns by 15 degrees about z, and $\mathbf t$ = (10.54, −3.64, 8.00) mm (ours), not (10, −5, 8). The closed form agrees with the power series of the 4 × 4 matrix exponential to $10^{-15}$ (ours). The six numbers move rotation and translation together along a screw motion. Every vector $\boldsymbol\xi$ gives a valid pose, so a gradient step on $\boldsymbol\xi$ can never leave the set of rigid motions. DiffPose finds pose estimation and gradient-based optimisation most accurate when performed in se(3) [Gopalakrishnan et al. 2023, Section 3 Preliminaries].

### Distances between poses

The angle between two rotations is $d_\theta = \arccos\big((\operatorname{tr}(R_A^\top R_B) - 1)/2\big)$. To add it to a distance in millimetres, DiffPose converts the angular distance to an arc length [Gopalakrishnan et al. 2023, Section 4.2 Registration Losses] at radius $f/2$, where $f$ is the focal length of the camera, for a C-arm the source-to-detector distance, and combines it with the translation distance: $$
\mathcal L_{\mathrm{geo}} = \sqrt{\big(\tfrac f2\, d_\theta\big)^2 + \|\mathbf t_A - \mathbf t_B\|^2}.
$$ At $f$ = 990 mm, the SDD of ar1, a rotation error of 1 degree counts as 8.64 mm (ours). The choice of radius sets the exchange rate between degrees and millimetres.

#### Euler order and averaging poses (research level)

**Euler order of xvr.** The renderer’s depth is aligned with either the posterior-anterior or anterior-posterior dimension of the CT scan, the y axis [Gopalakrishnan et al. 2025b, Geometry of the C-arm]. If the beam runs along −y at zero angles, as ar1’s $\mathbf d(0, 0)$ does, $R_y(\gamma)$ turns the detector about the beam and leaves the beam direction unchanged, and $\beta$ tilts the beam before $\alpha$ turns it about the long axis z. The secondary tilt then lies within the plane of the primary angle, the same order as ar1’s beam direction $\mathbf d(\alpha, \beta)$, and the two directions agree up to the sign of the tilt (ours). Along +y the two in-plane components would change sign as well. The sign of the tilt depends on axis directions shown only in a figure of the paper, which was not inspected for this lecture.

**Rotation parameterisations in practice.** DiffPose compared parameterisations for test-time optimisation from identical starting poses. On DeepFluoro, se(3) gave 87% [Gopalakrishnan et al. 2023, Table 3] sub-millimetre success, Euler angles with a separate translation 83% [Gopalakrishnan et al. 2023, Table 3], and axis-angle 75% [Gopalakrishnan et al. 2023, Table 3]. The metric is defined in §6. For a network that regresses a pose, xvr argues that Euler angles and quaternions both contain discontinuities that hinder rotation estimation with deep learning [Gopalakrishnan et al. 2025b, Section 3 A foundation model for pose regression], and it regresses the quaternion adjugate [Gopalakrishnan et al. 2025b, Section 3 A foundation model for pose regression]. In DiffPose’s table the same representation, used for test-time optimisation, gave 77% success and the largest mTRE of the table, 3.5 mm [Gopalakrishnan et al. 2023, Table 3]. Regression and iterative refinement are different uses, so the two findings do not contradict each other.

**Averaging.** Take two poses whose rotations differ by 79.2 degrees. Averaging their 4 × 4 matrices entry by entry gives a 3 × 3 block with determinant 0.594 and columns that are off orthonormal by 0.311 (ours): not a rotation, so the blend shrinks and shears space. Averaging their se(3) vectors and applying the exponential map gives a rotation to machine precision (ours). §6 uses this for deformable registration.

## 6. 2D/3D registration

**In short.** Registration moves a virtual C-arm around a CT or MR volume until the simulated radiograph matches the real one. The match is scored by a similarity measure, and the pose is improved step by step. This works only if the start is close: further away, the score stops pointing towards the answer. Moving the patient sideways changes the image a lot, while moving them along the beam changes it hardly at all, so depth is the hardest direction. Recent methods train a network on simulated radiographs of the patient’s own scan to provide a close start, and then refine it with a differentiable renderer.

### The registration problem

Given a volume $V$ and a radiograph $I$, find the pose $T$ that maximises a similarity $\mathcal S\big(I, \mathrm{DRR}(V, T)\big)$. Traditional methods solve this iteratively, from an initial pose, with gradient-based or gradient-free optimisers [Unberath et al. 2021, Section 1.2 Problem Formulation]. When the data are sparse keypoints instead of images, the pose has an analytic solution, the perspective-n-point (PnP) algorithm [Unberath et al. 2021, Section 1.2 Problem Formulation]. A common similarity measure is the normalised cross-correlation (NCC): subtract each image’s mean, divide by its standard deviation, and average the product of the two. It is 1 for images that are equal up to a brightness offset and a positive contrast factor (standard background). Scatter adds a smooth background that is not uniform, so this helps with a DRR that lacks scatter only in part (our reasoning, as in §4).

### Capture range

The *capture range* is how far from the true pose an optimiser can start and still arrive there. Similarity measures are generally non-convex and fail to accurately represent pose offsets when perturbations are large [Unberath et al. 2021, Section 1.2 Problem Formulation]. DiffPose states the problem more strongly: if the initial pose is even a few millimetres from the true pose, these methods can converge to a wrong solution [Gopalakrishnan et al. 2023, Section 1 Introduction].

Figure 4 shows why on a small example (ours). A tree of four vessel segments, about 60 mm across, is projected by one view and drawn with a blur of 1.6 mm on the detector, like a subtracted angiogram. The tree is then shifted, and 1 − NCC is computed against the unshifted image. A sideways shift of 2 mm gives 0.263, and 5 mm gives 0.830. At 10 mm the vessels no longer overlap and the value is 0.997, close to 1, and at 20 mm it is lower again, 0.945, because other branches begin to overlap. Beyond about 10 mm the measure no longer descends towards the true pose. With a blur of 8 mm, standing in for a coarse scale, the curve descends monotonically from 20 mm to the true pose, but at 2 mm it is only 0.014: wide capture, weak precision. The same trade-off is described for real registration. Local NCC has a sharp peak at the ground-truth pose but many local minima [Gopalakrishnan et al. 2023, Appendix B Visualizing Loss Landscapes for Multiple Image Similarity Metrics], global NCC is smoother with a less defined peak, and averaging NCC over several patch sizes [Gopalakrishnan et al. 2023, Section 4.2 Registration Losses], multiscale NCC (mNCC), combines both.

**Figure 4.** Shape of the registration loss for a small vessel tree seen by one view. Left: the reference image (grey) and the image after the shift (colour). Right: 1 − NCC against the shift, sideways in the detector plane and along the beam (depth), at a fine and a coarse scale. *Try:* shift sideways by 10 mm at the fine scale, where the loss is flat and gives no direction, then switch to the coarse scale. Then shift in depth by 20 mm and see how little the image changes. Geometry of ar1 (SOD 765 mm, SDD 990 mm), with the detector binned to 2 mm pixels for speed (ours).

### Depth from one view

Moving the tree 20 mm along the beam changes 1 − NCC by only 0.017 (ours), about fifteen times smaller than the change for a 2 mm sideways shift. Along the beam, only the magnification changes, from 1.294 at the isocentre to 1.329 at 20 mm towards the source (ours). Registration from a single view therefore has an ambiguity: because the spatial information along the projection line is collapsed onto the imaging plane, it is hard to precisely recover the information in the projective direction [Unberath et al. 2021, Section 1.2 Problem Formulation]. xvr reports the same on real data. Before refinement, its rotation errors are about ±2.5 degrees and in-plane errors about ±1.5 mm [Gopalakrishnan et al. 2026 (Nature), \[Extended Data Fig. 4 Intraoperative pose refinement strategy.\](https://doi.org/articles/…], but the source-to-object distance incurs errors of ±15 mm [Gopalakrishnan et al. 2026 (Nature), \[Extended Data Fig. 4 Intraoperative pose refinement strategy.\](https://doi.org/articles/…].

### Differentiable registration

With a differentiable renderer, the gradient of the similarity with respect to the pose is available, and gradient descent can be used. In a synthetic test of DiffDRR, the target image was itself a DRR. The loss was locally convex for offsets drawn from ranges of 90° and 45° for the angles and 30 mm for the translations [Gopalakrishnan and Golland 2022, Section 3.2 DRR-based Gradient Descent for Slice-to-Volume Registration, ‘Image Similarit…], and for the gradient-descent runs the starting range was widened beyond this convex neighbourhood to 120° for the angles and 60 mm for the translations [Gopalakrishnan and Golland 2022, Section 3.2 DRR-based Gradient Descent for Slice-to-Volume Registration, ‘Differentiable…]. Of 1,000 random starts, 745 converged and 255 failed [Gopalakrishnan and Golland 2022, Section 3.2 DRR-based Gradient Descent for Slice-to-Volume Registration, ‘Differentiable…]. In one failure, the optimiser got stuck in a local minimum [Gopalakrishnan and Golland 2022, Section 3.2 DRR-based Gradient Descent for Slice-to-Volume Registration, ‘Differentiable…] where the estimated DRR is orthogonal to the sagittal plane and looks similar to the coronal target [Gopalakrishnan and Golland 2022, Section 3.2 DRR-based Gradient Descent for Slice-to-Volume Registration, ‘Differentiable…], giving the illusion of two lungs [Gopalakrishnan and Golland 2022, Section 3.2 DRR-based Gradient Descent for Slice-to-Volume Registration, ‘Differentiable…].

### DiffPose: a patient-specific network and test-time optimisation

DiffPose supplies the start with a network. Before the procedure, a pose-regression network is trained for each patient on DRRs of that patient’s CT, rendered at random poses. It was trained on 1,000,000 synthetic images, which took approximately 12 hours [Gopalakrishnan et al. 2023, Section 4.5 Implementation Details]. During the procedure the network predicts a pose, and *test-time optimisation* refines it: gradient descent on mNCC, with the pose in se(3), for 250 iterations [Gopalakrishnan et al. 2023, Section 4.5 Implementation Details]. The network alone placed 80% of test cases within 10 mm [Gopalakrishnan et al. 2023, Section 5.3 Results], and refinement led to 87% of test cases achieving sub-millimetre mTRE [Gopalakrishnan et al. 2023, Section 5.3 Results].

The target registration error (mTRE) is the mean distance between anatomical landmarks placed with the true pose and with the estimated pose. DiffPose counts a registration with mTRE of at most 1 mm as a success and reports the sub-millimetre success rate [Gopalakrishnan et al. 2023, Section 4.4 Landmark-Based Evaluation] (SMSR). DeepFluoro, the main dataset, has six CTs and 366 X-rays [Gopalakrishnan et al. 2023, Section 5.1 Datasets] of the pelvis from six cadavers [Gopalakrishnan et al. 2023, Section 5.1 Datasets]. On the cerebral Ljubljana data, with two 2D X-rays and one 3D volume per patient [Gopalakrishnan et al. 2023, Section 5.1 Datasets] for 10 patients, DiffPose reached 85% SMSR [Gopalakrishnan et al. 2023, Section 5.3 Results], against 25% for DiffDRR started from a posterior-anterior pose [Gopalakrishnan et al. 2023, Section 5.3 Results].

| Method on DeepFluoro (paper’s own comparison)            | SMSR                                      |
|----------------------------------------------------------|-------------------------------------------|
| xReg, intensity-based                                    | 20% [Gopalakrishnan et al. 2023, Table 1] |
| DiffDRR with mNCC                                        | 37% [Gopalakrishnan et al. 2023, Table 1] |
| PnP with regulariser, landmark-based, combined with xReg | 69% [Gopalakrishnan et al. 2023, Table 1] |
| DiffPose                                                 | 87% [Gopalakrishnan et al. 2023, Table 1] |
| DiffPose without test-time optimisation                  | 1% [Gopalakrishnan et al. 2023, Table 2]  |

*Table 6. Sub-millimetre success rate on DeepFluoro (6 cadavers, 366 pelvic X-rays, one view per registration), DiffPose’s Tables 1 and 2, with mTRE computed on the detector (see the details below).*

The authors name two limits. DiffPose estimates a single rigid transformation [Gopalakrishnan et al. 2023, Section 6 Discussion], and its per-patient training may be too slow for emergency surgeries that do not allow for hours-long pretraining [Gopalakrishnan et al. 2023, Section 6 Discussion].

### xvr: a foundation model and five minutes of fine-tuning

xvr addresses the second limit. A pose-regression network is first trained on 2,245 CT and MR volumes from four public datasets [Gopalakrishnan et al. 2025b, Section 3 A foundation model for pose regression], including time-of-flight magnetic resonance angiograms (MRAs) of 61 healthy subjects [Gopalakrishnan et al. 2025b, Section 4 Patient-specific networks in 5 minutes] for the cerebral vessels. It is then fine-tuned on the patient’s scan, with only 5 min of fine-tuning [Gopalakrishnan et al. 2026 (Nature), Abstract], achieving comparable accuracy to the de novo models [Gopalakrishnan et al. 2025b, Section 4 Patient-specific networks in 5 minutes] trained for 12 hours [Gopalakrishnan et al. 2025b, Section 4 Patient-specific networks in 5 minutes]. Refinement uses a mixed similarity: mNCC is relatively non-specific about the true pose [Gopalakrishnan et al. 2026 (Nature), \[Extended Data Fig. 4 Intraoperative pose refinement strategy.\](https://doi.org/articles/…], while gradient NCC, computed on edge images [Gopalakrishnan et al. 2025b, Appendix M.6 Pose refinement, ‘Image similarity metric’], gives a more specific optimum at the expense of a rougher landscape further from the true pose [Gopalakrishnan et al. 2026 (Nature), \[Extended Data Fig. 4 Intraoperative pose refinement strategy.\](https://doi.org/articles/…]. xvr optimises the average of mNCC and gradNCC [Gopalakrishnan et al. 2025b, Appendix M.6 Pose refinement, ‘Image similarity metric’], a compromise between the sharp and the smooth landscapes of Figure 4.

On DeepFluoro, xvr reports SMSRs of 40.9% and 41.4% [Gopalakrishnan et al. 2025b, Refinement] for its fine-tuned and de novo networks with refinement. On Ljubljana, its median mTRE is 1.4 mm, with 35% SMSR [Gopalakrishnan et al. 2025b, Table S1].

These SMSR values are lower than DiffPose’s 87% on the same cadavers, but they are not measured with the same metric. The details below explain the difference.

### PolyPose: deformable registration from rigid parts

Between the CT and the procedure, a patient moves non-rigidly: a leg turns at the hip, or the head turns on the neck. Dense deformable registration has a parameter per voxel and is badly constrained by two radiographs. PolyPose is built on the bones and was tested on datasets from orthopaedic surgery and radiotherapy [Gopalakrishnan et al. 2025a, Abstract], and the results below are for the femurs of an orthopaedic dataset. It serves as the deformable example here because we found no published result of deformable 2D/3D registration on vessels. It starts from the observation that bones are rigid bodies [Gopalakrishnan et al. 2025a, Section 1 Introduction]. Each bone $k$ gets its own pose $T_k$, and at a point $\mathbf X$ the deformation is a weighted average of the bone poses in the tangent space: $$
\overline T(\mathbf X) = \exp\!\Big(\frac{\sum_k w_k(\mathbf X)\,\log T_k}{\sum_k w_k(\mathbf X)}\Big).
$$ This reduces the number of optimisable parameters from the order of voxels in the CT volume to the order of the number of rigid components [Gopalakrishnan et al. 2025a, Section 1 Introduction]. Because the poses are averaged as se(3) vectors and not as matrices, every local transform is a rigid motion (§5), and the resulting polyrigid warp is diffeomorphic [Gopalakrishnan et al. 2025a, Section 3.1 Preliminaries], a smooth, invertible map without folds. The camera poses are first fixed with xvr, anchored on a structure visible in all views [Gopalakrishnan et al. 2025a, Section 3.2 Estimating the Camera Matrices].

On DeepFluoro, PolyPose used two X-rays capturing the left and right femurs [Gopalakrishnan et al. 2025a, Section 4.1 Datasets and Experimental Setup], taken from a limited viewing angle of about 30 degrees [Gopalakrishnan et al. 2025a, Section 4.1 Datasets and Experimental Setup], and evaluated on the X-rays not used to estimate the deformation [Gopalakrishnan et al. 2025a, Section 4.1 Datasets and Experimental Setup].

| Method (DeepFluoro, 2 views, viewing range ~30°) | Femur L Dice / HD95                                | Femur R Dice / HD95 | Folds |
|--------------------------------------------------|----------------------------------------------------|---------------------|-------|
| PolyPose                                         | 0.98 / 1.48 [Gopalakrishnan et al. 2025a, Table 1] | 0.98 / 1.56         | 0.00% |
| Dense displacement field                         | 0.97 / 3.29 [Gopalakrishnan et al. 2025a, Table 1] | 0.96 / 3.43         | 0.44% |
| Rigid (xvr)                                      | 0.96 / 4.03 [Gopalakrishnan et al. 2025a, Table 1] | 0.94 / 6.51         | 0.00% |

*Table 7. Deformable 2D/3D registration of the femurs from two views, PolyPose’s Table 1, means, the paper’s own comparison. HD95 is the 95th-percentile Hausdorff distance between 2D segmentations on held-out X-rays. The paper does not state the unit of HD95.*

Its limits are stated: it may fail where there are insufficient rigid bodies to constrain the deformation of soft tissues [Gopalakrishnan et al. 2025a, Section 5 Discussion], and separating a rigid body into two, such as opening the jaw, cannot be represented by a diffeomorphism [Gopalakrishnan et al. 2025a, Section 5 Discussion]. Coronary arteries move with a beating heart, which has no rigid parts. For cerebral vessels the skull is a single rigid anchor, and rigid registration may already be enough.

#### Two definitions of mTRE (research level)

DiffPose defines mTRE through the camera: it is defined as the average distance between the projections given by the ground truth and estimated camera poses [Gopalakrishnan et al. 2023, Section 4.4 Landmark-Based Evaluation], using the intrinsic matrix $K$. It measures error on the detector. xvr’s appendix defines mTRE as the distance that directly measures the distance between fiducial markers in world coordinates, ignoring the projection (i.e., in 3D) [Gopalakrishnan et al. 2025b, Appendix M.2 Pose estimation error metrics, ‘Preliminaries’], and reports a projected error separately. In 3D, a depth error of a few millimetres counts fully. On the detector, a depth error shows only through the magnification and counts little, as Figure 4 suggests. The 87% and 41% on DeepFluoro are therefore not comparable. A systematic review notes that studies may even use different definitions of the same quantity [Unberath et al. 2021, Section 3.2 Experimental Design, Reporting, and Reproducibility]. The journal version of xvr states that refinement takes about 1–10 s [Gopalakrishnan et al. 2026 (Nature), \[Extended Data Fig. 4 Intraoperative pose refinement strategy.\](https://doi.org/articles/…], and the preprint gives 1–8 s (below).

**Similarity measures.** DiffPose compared similarity losses from the same starting poses. Sparse mNCC gave 87% SMSR, global NCC 27% [Gopalakrishnan et al. 2023, Table 4], gradient NCC 9% [Gopalakrishnan et al. 2023, Table 4], and mean squared error 0% [Gopalakrishnan et al. 2023, Table 4]. Gradient NCC does badly on its own in DiffPose, and xvr uses it only in an average with mNCC. Both are consistent with the description of its landscape as specific but rough. Mean squared error, unlike NCC, does not discount differences in brightness and contrast between a DRR and an X-ray (standard background, not read for this lecture), which is consistent with its result.

**Polyrigid weights.** The weight of bone $k$ at a point decays with the distance $d_k$ to the bone. The common choice $1/(1 + \epsilon d_k^2)$, with $\epsilon$ a tuning constant unrelated to the tolerance $\varepsilon$ of §3, produced inaccurate deformation fields for articulated bodies with very different sizes [Gopalakrishnan et al. 2025a, Section 3.3 Constructing the Polyrigid Deformation Field], so PolyPose multiplies by the normalised mass of [Gopalakrishnan et al. 2025a, Section 3.3 Constructing the Polyrigid Deformation Field] each bone, $w_k = m_k/(1 + d_k^2)$.

#### xvr in a clinical series (research level)

In a clinical series, xvr used no fine-tuning at all. A patient-agnostic pose network for skull radiographs [Gopalakrishnan et al. 2025b, Scalability on large datasets] registered 50 CT angiograms and 122 digital subtraction angiograms (DSAs) from neurosurgery patients [Gopalakrishnan et al. 2025b, Scalability on large datasets], with each pose estimated from the first presubtraction frame, which shows the bones of the skull [Gopalakrishnan et al. 2025b, Scalability on large datasets], and the run took 10 minutes, completely automatically, on a consumer-grade GPU [Gopalakrishnan et al. 2025b, Scalability on large datasets]. Refinement is still needed, and it currently adds 1–8 seconds of lag [Gopalakrishnan et al. 2025b, Section 7 Discussion, ‘Limitations and future work’].

## 7. Reported results

| Result                                | Data                                                                                | Views                      | Metric                         | Value                                                                                | Source                   |
|---------------------------------------|-------------------------------------------------------------------------------------|----------------------------|--------------------------------|--------------------------------------------------------------------------------------|--------------------------|
| Constrained two-view reconstruction   | one synthetic cerebral circulation (MRA models of healthy adults)                   | 2                          | clDice                         | 0.488, against 0.383 with 16 unconstrained views                                     | paper’s own, §2          |
| Motion compensation of gated C-arm CT | 6 clinical cardiac datasets                                                         | rotational run             | artefact reduction / sharpness | 13 ± 6% / 25 ± 12%                                                                   | paper’s own abstract, §2 |
| PICCS                                 | one swine, gated cardiac CT                                                         | 20 per heartbeat           | agreement of contrast curves   | qualitative, excellent agreement with fully sampled FBP [Chen et al. 2008, Abstract] | paper’s own, §3          |
| FBP, SART, and TV on six discs        | 40 × 40 toy, without and with noise                                                 | 4 to 40                    | RMSE / Dice                    | e.g. 6 views, no noise: 0.237, 0.077, 0.068 RMSE                                     | ours, §3                 |
| DiffDRR gradient descent              | synthetic DRR targets                                                               | 1                          | converged starts               | 745 of 1,000                                                                         | paper’s own, §6          |
| DiffPose                              | DeepFluoro, 6 cadavers, 366 X-rays                                                  | 1                          | SMSR, mTRE on the detector     | 87%                                                                                  | paper’s own, §6          |
| DiffPose                              | Ljubljana, 10 patients, 20 X-rays [Gopalakrishnan et al. 2023, Section 5.3 Results] | 1                          | SMSR, mTRE on the detector     | 85%                                                                                  | paper’s own, §6          |
| xvr                                   | DeepFluoro                                                                          | 1                          | SMSR, mTRE in 3D               | 40.9% (fine-tuned), 41.4% (de novo)                                                  | paper’s own, §6          |
| xvr                                   | Ljubljana                                                                           | 1                          | median mTRE in 3D / SMSR       | 1.4 mm / 35%                                                                         | paper’s own, §6          |
| PolyPose                              | DeepFluoro, femurs                                                                  | 2, viewing range about 30° | Dice / HD95 on held-out views  | 0.98 / 1.48 (left femur, unit not stated)                                            | paper’s own, §6          |

*Table 8. Reported results used in this lecture, with data, number of views, and metric. Rows with different metrics or datasets are not comparable with each other. The PICCS row is described in its paper, validated on one swine [Chen et al. 2008, Abstract].*

No row compares classical tomography with registration, and none compares methods on coronary data. The review of coronary reconstruction names the reason: comparison is difficult because of the lack of a standard dataset and performance metrics [Çimen et al. 2016, 5. Evaluation Methods for Coronary Artery Reconstructions]. ar7 returns to this.

## 8. Summary

**In short.** Two views fix a vessel point if the rays cross at a good angle and the views are matched correctly. Many views give a full volume, and with few views assumptions about the image fill the gaps. A pre-acquired volume can be aligned to a single view, which is precise sideways and weak in depth, and a learned first guess makes the alignment fast enough for use during a procedure.

- **Two views.** The triangulation error grows as 1/sin θ, 1.55 mm at 30 degrees for a 1 mm detector offset in the geometry of ar1. A calibration error within the epipolar plane is invisible in the data, while motion across it is visible as skew.
- **Correspondence.** Several vessels on one epipolar line produce ghosts. Soft epipolar matching, more views, or constraints on radius, contrast arrival time, and velocity reduce them. Constraints helped in a synthetic cerebral study at the cost of sensitivity.
- **Tomography.** FDK is fast and leaves streaks with few views. SART adds positivity and any geometry. ASD-POCS adds a preference for few edges, PICCS a prior image. All four fit one constrained form. In a small toy without noise, SART with TV steps reached a Dice score of 1.000 with 8 views, where FBP needed 20 views for 0.992.
- **Rendering.** A Siddon DRR is a line integral without scatter. DeepDRR adds physics, DiffDRR adds gradients.
- **Pose.** Six numbers in se(3) give a valid rigid motion for every value. The double geodesic distance converts angles to millimetres at radius f/2.
- **Registration.** The capture range of a fine-scale similarity is a few millimetres, depth is weakly observed from one view, and a patient-specific network supplies a start for gradient-based refinement. Reported success rates depend on how mTRE is defined.

## 9. Open questions

- **Coronary registration.** The registration results of §6 are for the pelvis, the femur, and the head. A beating coronary tree has no rigid parts, and a CT angiogram shows it in one cardiac phase. How a pose network and polyrigid models carry over to the heart is not shown in the papers read here.
- **Sensitivity to the geometry.** The constrained cerebral reconstruction relies on a registration accurate to within a few degrees [Frisken et al. 2025, Limitations], and the authors leave the effect of that error open. The triangulation rule of §1 suggests that it matters at the scale of small vessels.
- **Depth in single-view registration.** Refinement corrects the depth error of the network’s start in xvr’s examples, but the loss is flat along the beam. How large the remaining depth error is per X-ray, in 3D, is only partly visible in the reported medians.
- **Common metrics.** DiffPose and xvr report mTRE with different definitions on the same cadavers. A shared definition, and the release of predictions so that both can be computed, would allow a comparison.
- **Few-view tomography of vessels.** Sparse priors reconstruct vessels from tens of views on phantoms and animals. How they behave with gating errors, inconsistent contrast filling, and residual motion in patients is not covered by the papers read here, and ar3 to ar6 return to it with learned priors.

## 10. Check yourself

1.  Two vessel points lie in the same epipolar plane of a two-view acquisition. How many ray crossings are there, and how many are real?
2.  A vessel tree moves 20 mm along the beam of a single view. Why is this hard to detect from the image?
3.  With SOD 765 mm and SDD 990 mm, detector 2 is offset by 1 mm along its horizontal axis. What is the 3D error of a point at the isocentre for views 30 degrees apart, and what does the epipolar distance show?
4.  Which of FDK, SART, ASD-POCS, and PICCS uses a prior image, which assumes few edges, and which needs no iteration?
5.  What arc length does DiffPose’s double geodesic distance assign to a 1 degree rotation at f = 990 mm?
6.  DiffPose reports 87% sub-millimetre success on DeepFluoro, and xvr 41.4%. Does this show that DiffPose is more accurate?
7.  In the two-view vessel table, accuracy equals specificity to three digits in five of the six rows. Why?

Answers

1.  Four, two real and two ghosts, all with zero skew (§2).
2.  Along the beam only the magnification changes, from 1.294 to 1.329 in the geometry of ar1, and 1 − NCC changes by 0.017, against 0.263 for a 2 mm sideways shift (§6).
3.  0.773/sin 30° = 1.55 mm by the first-order rule, 1.548 mm exactly. The epipolar distance is zero, so the error cannot be seen from the two images (§1).
4.  PICCS uses a prior image, ASD-POCS assumes few edges through total variation, and FDK is a closed-form inversion (§3).
5.  (990/2) × π/180 = 8.64 mm (§5).
6.  No. DiffPose measures mTRE between projected landmarks on the detector, xvr in 3D, where depth errors count fully (§6).
7.  Vessel voxels are so rare that the fraction of all voxels classified correctly is almost the fraction of background voxels classified correctly (§2).

## References

- Biguri et al. 2016. TIGRE: a MATLAB-GPU toolbox for CBCT image reconstruction. https://doi.org/10.1088/2057-1976/2/5/055010
- Chen et al. 2008. Prior image constrained compressed sensing (PICCS): A method to accurately reconstruct dynamic CT images from highly undersampled projection data sets. https://pmc.ncbi.nlm.nih.gov/articles/PMC2655145/
- Frangi et al. 1998 (abstract). Multiscale vessel enhancement filtering. https://doi.org/10.1007/bfb0056195
- Frisken et al. 2025. Spatiotemporally Constrained 3D Reconstruction from Biplanar Digital Subtraction Angiography. https://pmc.ncbi.nlm.nih.gov/articles/PMC12350070/
- Gopalakrishnan and Golland 2022. Fast Auto-Differentiable Digitally Reconstructed Radiographs for Solving Inverse Problems in Intraoperative Imaging. https://arxiv.org/abs/2208.12737
- Gopalakrishnan et al. 2023. Intraoperative 2D/3D Image Registration via Differentiable X-ray Rendering. https://arxiv.org/abs/2312.06358
- Gopalakrishnan et al. 2025a. PolyPose: Deformable 2D/3D Registration via Polyrigid Transformations. https://arxiv.org/abs/2505.19256
- Gopalakrishnan et al. 2025b. Rapid patient-specific neural networks for intraoperative X-ray to volume registration. https://arxiv.org/abs/2503.16309
- Gopalakrishnan et al. 2026 (Nature). Rapid patient-specific neural networks for X-ray to volume registration. https://doi.org/10.1038/s41586-026-11045-x
- Navab et al. 1998 (abstract). 3D reconstruction from projection matrices in a C-arm based 3D-angiography system. https://doi.org/10.1007/bfb0056194
- Schwemmer et al. 2013 (abstract). Residual motion compensation in ECG-gated interventional cardiac vasculature reconstruction. https://doi.org/10.1088/0031-9155/58/11/3717
- Sidky and Pan 2008. Image reconstruction in circular cone-beam computed tomography by constrained, total-variation minimization. https://pmc.ncbi.nlm.nih.gov/articles/PMC2630711/
- Unberath et al. 2018. DeepDRR -- A Catalyst for Machine Learning in Fluoroscopy-guided Procedures. https://arxiv.org/abs/1803.08606
- Unberath et al. 2021. The Impact of Machine Learning on 2D/3D Registration for Image-Guided Interventions: A Systematic Review and Perspective. https://doi.org/10.3389/frobt.2021.716007
- Çimen et al. 2016. Reconstruction of coronary arteries from X-ray angiography: A review. https://eprints.whiterose.ac.uk/id/eprint/100016/1/MEDIMA1082.pdf
