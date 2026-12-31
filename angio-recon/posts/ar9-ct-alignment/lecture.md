# Alignment of a CT volume with X-ray images

Source: https://xserban.github.io/folia/angio-recon/posts/ar9-ct-alignment/ · Version 0.14 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Qi et al. 2025, I Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a CT scan that already shows the shape of the coronary arteries is brought into agreement with an X-ray image, which part of the position one image determines, and what has been shown for the beating heart. This lecture builds on Lectures 1 and 2.*

## Introduction

Lecture 2 and Lectures 4 to 7 ask how the shape of a coronary artery can be computed from a few X-ray images. For some patients this shape is already known, because a CT scan of the heart was made before the examination in the catheter laboratory. The scan shows the arteries in three dimensions. What it does not show is where they lie at the moment at which an X-ray image is taken: where the patient lies on the table, how the C-arm is turned, and how far the heart has moved since the scan.

This lecture treats the second problem. The shape is given, and the position is sought. The process of finding the position is called *registration*, or alignment, and because it joins a three-dimensional volume to a two-dimensional image, the literature calls it 2D/3D registration. A successful alignment has several uses. The course of an artery that contrast agent does not reach can be drawn into the X-ray image, the depth that a single image lacks can be taken from the CT volume, and a reconstruction can start from the anatomy of this patient (see Lecture 6 §5). One of the two coronary studies of this lecture describes the aim as guidance through occluded lesions and twisted vessels during a catheter treatment [Qi et al. 2025, I Introduction].

The task looks easier than a reconstruction, since a position in space needs only six numbers. Two difficulties remain. One of the six numbers, the depth, hardly changes the image, so an alignment can look perfect and be wrong by several millimetres. The heart, moreover, is not a rigid object. It beats and moves with the breath, and the CT volume shows one moment of it.

**Running example.** The series follows one invented narrowing in the left anterior descending artery, from 3.0 to 1.2 mm in diameter over a length of 10 mm (see Lecture 1). In this lecture we assume that a CT scan of the same patient exists and shows the artery with its narrowing. The X-ray source lies 765 mm from the centre of rotation and 990 mm from the detector, and a detector pixel is 0.278 mm wide, or 0.215 mm at the depth of the artery. View 1 is the image with which the CT volume is aligned. View 2, taken from a direction 62 degrees away, serves as the test.

**Outline.** The background explains the CT scan of the coronary arteries and the idea of an alignment. §1 describes the simulated X-ray image with which an assumed position is tested, and §2 the six numbers that are adjusted. §3 contains the main calculation, the effect of a shift along the beam compared with a shift across it. §4 shows why the same alignments can count as successes or as failures. §5 treats the search for a starting position. §6 turns to the beating heart and reports what has been shown for coronary arteries. §7 combines the results into a decision between one and two views.

**To remember.** An alignment supplies a position and takes the shape as given. Before you use its result, ask two questions: how well is the depth known, and has the shape changed since the scan?

## Background: CT scans of the heart and alignment

**In short.** CT angiography shows the coronary arteries in three dimensions, without a catheter, at one phase of the heartbeat. An alignment moves this volume in the computer until its simulated X-ray image resembles the measured one. A rigid alignment changes only the position and rotation. A deformable alignment also changes the shape.

The two images of this lecture are taken with different machines on different days. Each contributes something that the other lacks.

### CT angiography of the coronary arteries

A CT scanner measures X-ray images from many directions around the body and computes a volume from them. For CT angiography, contrast agent is injected into a vein, so that the blood in the arteries appears bright. The result is a grid of small boxes, the voxels, in which the arteries can be marked and followed. In one of the studies of §6, the voxels were 0.305 to 0.39 mm wide, and the slices 0.5 to 0.75 mm thick [Park et al. 2022, 3.1. Dataset].

At this resolution, the narrowing of 1.2 mm is between three and four voxels wide. Its diameter is therefore uncertain in the CT volume as well. This lecture takes the shape from CT as given and asks only for its position.

> **Calculation.** The narrowing in the CT volume: 1.2 mm ÷ 0.39 mm = 3.1 voxels, and 1.2 mm ÷ 0.305 mm = 3.9 voxels

The CT volume and the angiogram complement each other. The volume contains the depth and shows vessels that are not visible in the X-ray image, for example behind a complete occlusion [Park et al. 2022, 4. Discussion]. The angiogram shows the present state, with a finer pixel and many images per second. The volume shows the heart at a fixed phase. In the same study this was the end of diastole or the end of systole [Park et al. 2022, 3.1. Dataset], the moments before and after the contraction. The other study names a delay of two to three days between the scan and the treatment [Qi et al. 2025, V DISCUSSIONS AND CONCLUSIONS].

**To remember.** Look up at which phase of the heartbeat the CT volume was taken, and how long before the angiogram. Both determine how much the shape can differ.

### Rigid and deformable alignment

An alignment is an optimisation with three parts. The *unknowns* describe how the volume is placed. A *simulated image* shows how the volume would appear to the C-arm at this place. A *similarity* compares the simulated image with the measured one and returns one number, which the optimiser improves step by step.

The unknowns decide the kind of alignment. If the volume may only be shifted and turned, the alignment is *rigid*, and the unknowns are the six numbers of §2. Rotation and position together are called the *pose*. It does not matter whether the pose describes the patient or the C-arm, since only their relative position affects the image. If the shape may change too, the alignment is *deformable*, or non-rigid, and it can have thousands of unknowns. The step from one to the other is large. The information in the X-ray image stays the same, so a deformable alignment needs a preference that selects among the many shapes that fit (see Lecture 2 §7).

**To remember.** Read first whether an alignment is rigid or deformable. In a rigid alignment, every change of the shape appears as an error that no position can remove. In a deformable one, part of the answer comes from a preference.

## 1. Simulated X-ray images

**In short.** An assumed position is tested by computing the X-ray image that the C-arm would record there. The simplest simulation adds up the attenuation of the CT volume along each ray. For coronary arteries, many methods compare only the vessels or their centrelines, because the bones in the image do not move with the heart.

To judge whether a position is right, an alignment needs a prediction of the image that belongs to it. It can be computed from the CT volume, provided that the right part of the body is used.

### Projection of the CT volume

A CT volume states for each voxel how strongly it weakens X-rays. If the source and the detector are placed around the volume in the computer, the attenuation along the ray to each pixel can be added up. The result is a simulated X-ray image, called digitally reconstructed radiograph (DRR) in the literature. The calculation is the line integral of Lecture 1, applied to a known volume: the length of the ray inside each voxel, multiplied by the attenuation of the voxel, and summed.

This simple simulation omits part of the physics. It uses one energy of the radiation and no scattering [Gopalakrishnan and Golland 2022, Section 2.1 DRR Generation]. More complete simulators exist (see Lecture 3 §7). For an alignment, speed is often more important than realism, because many simulated images are computed before the position is found.

The simulation can also be written so that it returns derivatives. DiffDRR does this with automatic differentiation, the method by which neural networks are trained. The program then reports for each pixel how it would change if the position changed slightly, and optimisation by gradients becomes possible [Gopalakrishnan and Golland 2022, Section 4 Discussion]. DiffPose, xvr, and PolyPose, which appear in later sections, share its first author and optimise the position in this way.

**To remember.** A simulated image has to be right only in what the comparison uses. If it lacks scatter, choose a similarity that ignores a smooth change of brightness.

### Bones and vessels

A CT volume of the chest contains the spine, the ribs, and the heart. An alignment that compares whole images is guided by the structures with the strongest contrast, which are the bones. For the skull, this is an advantage, because the vessels of the brain are enclosed by it and move with it. For the heart, it is misleading. A perfect alignment of the spine says little about an artery that moves by several millimetres against the spine with every beat and breath.

Coronary methods therefore use the arteries themselves. The arteries are first marked in the CT volume and in the X-ray image, the latter usually by a trained network. What is then compared is reduced to the centreline, the curve through the middle of the vessel. The two coronary studies of §6 both work in this way: they project the centrelines from CT into the image and minimise the distance to the centrelines found there [Park et al. 2022, 2.2. Multimodality Rigid Registration] or match points along both [Qi et al. 2025, III-C Particle Swarm Optimization for 3D-2D Vascular Matching]. The price is a new source of error. A branch that the network misses, or a crossing of two vessels that it takes for a branching, leads the alignment towards a wrong position.

**To remember.** Ask which structure guided an alignment. A result on bones holds for the parts of the body that are fixed to these bones, and the coronary arteries are not among them.

### Similarity of two images

If whole images are compared, brightness and contrast differ between simulation and measurement even at the right position. A common choice is therefore the normalised cross-correlation (NCC). From each image the mean is subtracted, the rest is divided by its standard deviation, and the two results are multiplied pixel by pixel and averaged. The value is 1 if the images agree up to brightness and contrast, and near 0 if they have nothing in common. In this lecture we use 1 − NCC, the *disagreement*, which is 0 at the right position.

**To remember.** A similarity rates two images and not a position. Whether it reveals a wrong position depends on how much this error changes the image, which §3 calculates.

## 2. Position and rotation

**In short.** Three numbers for the position and three for the rotation describe where the volume lies. The image header contains only a part of them. A rotation cannot be improved by adding small corrections to its matrix, because the result would stretch the volume. Programs therefore optimise other numbers, for example a small turn, and convert them into a proper rotation.

The optimiser needs a set of numbers that it can change. For a rigid alignment there are six, and the first question is how many of them the C-arm already provides.

### Six numbers

A rigid movement maps a point $\mathbf X$ of the CT volume to $R\mathbf X + \mathbf t$. The rotation matrix $R$ has three free numbers, for example three angles, and the shift $\mathbf t$ has three components. For an X-ray image, it is useful to sort the six numbers by their effect. Two shifts are parallel to the detector, and we call them shifts *across the beam*. One shift points towards the source, *along the beam*, and changes the depth. One rotation turns the image in its plane, and two rotations tilt the volume and change which side is seen.

In some formats, the header of the X-ray image contains the two angles of the C-arm and the distance from the source to the patient, which are three of the six numbers [Gopalakrishnan et al. 2025b, Appendix M.8 Parsing partial pose parameters in DICOM headers]. It does not say where the patient lies (see Lecture 1 §3).

Suppose that the heart of the patient lies 30 mm beside the centre of rotation, and that the header is taken at its word. The simulated artery then appears 140 pixels away from the measured one. The header is a useful starting value for the angles and not for the position.

> **Calculation.** A header without the position of the patient: Assumed: the heart lies 30 mm beside the isocentre; In the image: 30 mm × 1.294 = 39 mm, or 38.8 ÷ 0.278 = 140 pixels

**To remember.** Before starting an alignment, separate what the header states from what it leaves out. The angles are usually good starting values, whereas the position of the patient has to be found from the image.

### Steps that stay rotations

A shift can be corrected by adding a small vector. For a rotation, this fails, since the nine entries of a rotation matrix are not free. The columns must keep the length 1 and stand at right angles to each other. If a small correction is added to the entries, the result is no longer a rotation, and it stretches the volume.

Take a turn by 10 degrees. The simplest correction adds to each point the small displacement that the turn would cause at first order. Points perpendicular to the axis are then moved outwards by 1.5%, and after ten such steps the volume is 16% too large in these directions. An artery that runs along the axis and is 3.0 mm wide would become 3.5 mm wide, although the program was only asked to turn it.

> **Calculation.** A step that is not a rotation: 10 degrees = 0.1745 radians; Length after one step: √(1 + 0.1745²) = 1.0151, or 1.5% too long; After ten steps: 1.0151 to the power of 10 = 1.16

A common solution has two parts. The optimiser works on a *small turn*, given by three free numbers: a vector whose direction is the axis and whose length is the angle. This vector is then converted into a proper rotation matrix by a fixed formula, the exponential map, and combined with the present rotation. Any three numbers lead to a valid rotation, so no step can deform the volume. The same can be done with all six numbers at once: turn and shift are then converted together, by the formula of the Research part.

The small turn is not the only choice that keeps the rotation valid. Three ordinary angles do so as well, and in a test they did better. DiffPose compared seven forms from identical starting positions, on X-ray images of the pelvis of six cadavers. All six numbers converted at once were successful in 87% of the images [Gopalakrishnan et al. 2023, Table 3]. A small turn with a separate shift had the lowest rate of the seven, 75% [Gopalakrishnan et al. 2023, Table 3], and three ordinary angles with a separate shift reached 83% [Gopalakrishnan et al. 2023, Table 3]. The test therefore gives no support to the small turn alone. It speaks for converting turn and shift together, which the authors name as a possible reason [Gopalakrishnan et al. 2023, Appendix A Lie Theory of SE(3)] themselves. They tested their own choice on one collection, and §4 explains what they counted as a success.

**To remember.** Let the optimiser change numbers that always lead to a valid rotation, and never the entries of the rotation matrix. If a volume changes its size during a rigid alignment, look for this mistake first.

### Effect of one degree

A rotation is given in degrees and an error of the position in millimetres. The two can be compared only at a stated distance from the axis. A point 40 mm away from the axis moves by 0.70 mm for each degree. For a coronary tree, whose branches reach several centimetres from its centre, an error of one or two degrees thus counts as much as an error of about 1 mm in the position.

> **Calculation.** One degree at the vessel: 1 degree = π ÷ 180 = 0.0175 radians; 40 mm × 0.0175 = 0.70 mm

**To remember.** Convert an error in degrees with the distance of the farthest branch: 1 degree corresponds to 0.7 mm at 40 mm.

#### The exponential map and the distance between two poses (research level)

Two formulas complete the section. The first converts a small turn into a rotation, and the second adds degrees and millimetres.

**From six numbers to a pose.** Let $\boldsymbol\omega$ be the vector of the turn, $\theta$ its length, and $\mathbf u$ a second vector for the shift. Imagine a movement in which every point turns about the axis $\boldsymbol\omega/\theta$ at a constant rate and drifts with the constant velocity $\mathbf u$, both measured in the moving body. The movement lasts for one unit of time, and its end point is the pose. Let $W$ be the matrix with $W\mathbf v=\boldsymbol\omega\times\mathbf v$. The rotation then satisfies $R'(\tau)=R(\tau)\,W$ with $R(0)=I$, and its solution is the series $I+W+W^2/2+\dots$. Because $W^3=-\theta^2W$, all higher powers reduce to $W$ and $W^2$, and the series sums to

$$
R = I + \frac{\sin\theta}{\theta}\,W + \frac{1-\cos\theta}{\theta^2}\,W^2 .
$$

The drift is turned together with the body, so the shift is the sum of all its turned directions:

$$
\mathbf t=\int_0^1 R(\tau)\,\mathbf u\,d\tau = \left(I + \frac{1-\cos\theta}{\theta^2}\,W + \frac{\theta-\sin\theta}{\theta^3}\,W^2\right)\mathbf u .
$$

The shift is therefore not $\mathbf u$ itself. For a turn of 15 degrees about the third axis and $\mathbf u=(10,-5,8)$ mm, it is (10.54, −3.64, 8) mm.

> **Calculation.** A rotation of 15 degrees with a shift: 15 degrees = 0.2618 radians, sin = 0.2588, cos = 0.9659; First component: (10 × 0.2588 + 5 × (1 − 0.9659)) ÷ 0.2618 = 10.54; Second component: (10 × (1 − 0.9659) − 5 × 0.2588) ÷ 0.2618 = −3.64; Third component, along the axis: 8

**One number for the distance between two poses.** To train a network, the error of a pose has to be a single number. DiffPose multiplies the angle between the two rotations by half the distance from the source to the detector [Gopalakrishnan et al. 2023, Section 4.2 Registration Losses] and combines this length with the distance of the shifts. In our geometry, one degree then counts as 8.64 mm. This is twelve times the movement of a point 40 mm from the axis. The factor is a convention that sets the weight of the rotation in the training, and it is not the displacement of any vessel.

> **Calculation.** Arc length of one degree: 990 ÷ 2 = 495 mm, and 495 × 0.017453 = 8.64 mm; At 40 mm: 40 × 0.017453 = 0.70 mm, and 8.64 ÷ 0.70 = 12

**To remember.** When a paper reports one distance for rotation and position together, look up the radius with which it converts the angle. A result of 5 mm in this measure can stand for half a degree.

## 3. Depth from one view

**In short.** A shift across the beam moves the whole image. A shift along the beam only changes its size, and only a little. In the geometry of the series, 20 mm along the beam change the image less than 2 mm across it, for all points within 75 mm of the central ray. An alignment with one view can therefore be exact in the image and wrong in depth by several millimetres.

The optimiser can correct only those errors that change the image. The six numbers differ greatly in this respect. Two shifts are enough to show it, one along the beam and one across it.

### A shift along the beam and a shift across it

Let a point lie at the distance $\rho$ from the central ray, at the depth of the isocentre. On the detector it appears at the distance $f\rho/D$ from the centre, where $f$ = 990 mm is the distance from the source to the detector and $D$ = 765 mm the distance from the source to the point.

A shift by 2 mm across the beam changes $\rho$ by 2 mm. The image of every point moves by 2 mm times the magnification of 1.294, which is 2.6 mm on the detector or 9.3 pixels.

A shift by 20 mm towards the source changes $D$ from 765 to 745 mm and leaves $\rho$ as it is. The image of the point moves outwards by

$$
f\rho\left(\frac{1}{745}-\frac{1}{765}\right).
$$

This is proportional to $\rho$. A point on the central ray does not move at all. A point 40 mm beside it moves by 1.4 mm on the detector, or 5.0 pixels.

> **Calculation.** The two shifts in the image: Across the beam, 2 mm: 2 × 990 ÷ 765 = 2.59 mm on the detector, or 2.59 ÷ 0.278 = 9.3 pixels; Along the beam, 20 mm towards the source, for a point 40 mm beside the central ray: 990 × 40 ÷ 745 = 53.15 mm; Before the shift: 990 × 40 ÷ 765 = 51.76 mm; Difference: 53.15 − 51.76 = 1.39 mm, or 5.0 pixels; At the central ray: 990 × 0 ÷ 745 = 0

| Distance from the central ray                               | 0 mm | 10 mm | 20 mm | 40 mm | 75 mm |
|:------------------------------------------------------------|-----:|------:|------:|------:|------:|
| Movement in the image after 2 mm across the beam, in pixels |  9.3 |   9.3 |   9.3 |   9.3 |   9.3 |
| Movement in the image after 20 mm along the beam, in pixels |    0 |   1.2 |   2.5 |   5.0 |   9.4 |

Within about 75 mm of the central ray, the 20 mm along the beam thus move the image less than the 2 mm across it. Beyond this distance the order is reversed. A coronary tree that is centred in the image lies within the limit. One that lies near the edge of a large image need not.

> **Calculation.** Distance at which both shifts move the image equally: A shift of 20 mm towards the source acts like a sideways shift of ρ × 20 ÷ 745 = 0.0268 × ρ at the vessel; This equals 2 mm for ρ = 2 × 745 ÷ 20 = 74.5 mm; For a shift away from the source: 2 × 785 ÷ 20 = 78.5 mm

The narrowing lies at the isocentre, on the central ray. After 2 mm across the beam its image has moved by 9.3 pixels, more than its own width of 5.6 pixels, and the error is obvious. After 20 mm along the beam its image is in the same place, and it is 2.7% wider, which is 0.15 pixels. The narrowing alone does not show that the artery is 2 cm too close to the source. Only the distant branches of the tree reveal it.

> **Calculation.** Width of the narrowing after 20 mm along the beam: 990 ÷ 745 = 1.329 instead of 1.294, or 2.7% more; 1.2 mm × 2.7% = 0.03 mm at the vessel, or 0.15 pixels

**To remember.** To estimate how a depth error shows in the image, divide it by the distance from the source and multiply by the distance of the point from the central ray: 20 ÷ 745 × 40 mm is about 1 mm. Points near the centre of the image contain no information about the depth.

### The same shifts in a comparison of images

The optimiser does not see single points. It sees the disagreement between two images. Figure 1 shows it for the invented tree of Lecture 3, a main vessel with the narrowing and three branches. The narrowing is placed at the isocentre, and the tree lies parallel to the detector. The tree is shifted, and its simulated image is compared with the image at the true position.

After 2 mm across the beam, at right angles to the main vessel, the disagreement 1 − NCC is 0.71. After 20 mm along the beam it is 0.017, about 40 times smaller. If the 2 mm point along the main vessel, much of the vessel still covers itself, and the disagreement is 0.09, which is about five times the value for the depth. These values depend on the blur of the image and on the shape of the tree. With half and with twice the blur, the larger of the two ratios was 27 and 60, and the smaller one 4 and 6. The order did not change.

> **Calculation.** Disagreement after the two shifts: 2 mm across the beam, at right angles to the main vessel: 0.71, and 0.712 ÷ 0.0174 = 41; 2 mm along the main vessel: 0.09, and 0.091 ÷ 0.0174 = 5; 20 mm along the beam: 0.017

**Figure 1.** A shift across the beam changes the image at once, and a shift along the beam hardly changes it. The first panel shows the image at the true position (grey) and after the shift (colour). The second shows the disagreement of the two images for every shift. The curve for the depth stays close to zero. *Try:* choose the shift along the beam and move it to 20 mm. Then choose the strongly blurred images for §5. *Simplified:* an invented tree in a plane parallel to the detector, soft edges, no bones, and no noise. The shift across the beam is at right angles to the main vessel.

**To remember.** A small remaining disagreement shows that the position across the beam is right. It says little about the depth, for which the curve is nearly flat.

### Size of the depth error

How exactly can the depth be found, if the image itself is slightly wrong? The calculation above can be reversed. If the position of a point across the beam is wrong by $e$, measured at the vessel, the depth that explains it is wrong by about

$$
e_{\text{depth}} \approx e\,\frac{D}{\rho} .
$$

Let the branches of the tree reach 40 mm from the central ray, and let their distances from the centre be wrong by one pixel, all in the same sense, so that the tree looks slightly too large. One pixel is 0.215 mm at the vessel. The depth is then wrong by 4.1 mm, 19 times as much. If the visible branches reach only 20 mm, it is wrong by 8.2 mm.

> **Calculation.** Depth error from an image error: An error of one pixel is 0.215 mm at the isocentre; Points 40 mm beside the central ray: 0.215 × 765 ÷ 40 = 4.1 mm; Points 20 mm beside it: 0.215 × 765 ÷ 20 = 8.2 mm

The assumption is important. If the errors of many points are independent of each other, they partly cancel, and the depth is known better than this. If they have a common cause, they do not cancel. A CT volume that shows the heart in another phase, a wrong pixel size, or a wrong distance in the header all make the tree look too large or too small, and all are explained by a wrong depth.

The effect is known from other parts of the body. A review of methods for 2D/3D alignment names the depth from a single image as a typical ambiguity [Unberath et al. 2021, Section 1.2 Problem Formulation]. For the network of xvr, whose position is refined afterwards, the errors of the first estimate were roughly ±1.5 mm across the beam and ±15 mm along it [Gopalakrishnan et al. 2026 (Nature), Extended Data Fig. 4 Intraoperative pose refinement strategy]. According to the authors, the refinement overcame this first error of the depth [Gopalakrishnan et al. 2026 (Nature), Extended Data Fig. 4 Intraoperative pose refinement strategy]. The curve for the depth is nearly flat, but it is not exactly flat, and rigid bones that fill the whole image give many points far from the central ray. For the journal version, only the abstract and the captions of the additional figures were available. Neither this version nor the preprint says on which images the errors of the network were measured.

The preprint explains the difficulty in the same way as this section. It gives the reason for the large first error, the image hardly changes with the distance [Gopalakrishnan et al. 2025b, Appendix M.6 Pose refinement]. It also reports that the similarity decides how well the depth is found. With a form of the NCC, the depth may remain wrong by a few millimetres [Gopalakrishnan et al. 2025b, Appendix M.6 Pose refinement, ‘Image similarity metric’]. A comparison of the edges has a much sharper optimum for the depth [Gopalakrishnan et al. 2025b, Appendix M.6 Pose refinement, ‘Image similarity metric’], but it is less robust to a poor start [Gopalakrishnan et al. 2025b, Appendix M.6 Pose refinement, ‘Image similarity metric’], so the authors optimise the average of both. Our curves in Figure 1 use the plain NCC, and another similarity can give a steeper curve for the depth.

**To remember.** Expect the depth from one view to be 10 to 40 times less exact than the position across the beam, depending on how far the visible structure reaches from the central ray. Ask in particular for errors that all points share, because averaging does not remove them.

### A second view

What is along the beam in one view is partly across it in another. Lecture 2 §2 derives the depth error of two views from the angle between them.

A shift of 20 mm along the beam of view 1 appears in view 2, 62 degrees away, as a shift of 17.7 mm across the beam. The image of the narrowing moves by 82 pixels, whereas in view 1 it did not move at all.

> **Calculation.** The same shift in the second view: 20 mm × sin 62° = 17.7 mm across the beam of view 2; 17.7 mm × 1.294 ÷ 0.278 = 82 pixels

**To remember.** Test an alignment in a view that was not used for it. An error of the depth that is hidden in the first view becomes visible there.

## 4. Three definitions of the error

**In short.** The error of an alignment is measured at landmarks, points whose true position is known. It can be measured in the image or in space. For one method on one collection of images, 94% of the alignments were better than 1 mm by the first definition and 41% by the strictest. The difference is not a contradiction. An error along the beam counts in space and nearly disappears in the image.

The last section implies that an alignment can have two errors at once, a small one in the image and a large one in space. A paper usually reports one number. Its meaning depends on where the distance was measured.

### Landmarks and distances

To measure an error, experts mark points that can be recognised in the CT volume, for example corners of a bone or branching points of an artery. The true pose maps each landmark to one place, and the estimated pose to another. The mean distance between the two places is called the mean target registration error (mTRE). It is often summarised by a *success rate*, the share of the alignments with an error below a limit such as 1 mm.

The distance can be taken at different places. The authors of xvr define three measures and apply all of them to the same alignments:

- **Projected error (mPE).** The landmarks are projected with both poses, and the distance is measured in the image [Gopalakrishnan et al. 2025b, Appendix M.2 Pose estimation error metrics, ‘Preliminaries’].
- **Reprojection error (mRPE).** The projected points are placed in space, on the plane of the detector that belongs to each pose, and the distance is measured between them there [Gopalakrishnan et al. 2025b, Appendix M.2 Pose estimation error metrics, ‘Preliminaries’].
- **Error in space (mTRE).** The distance is measured between the landmarks themselves, without a projection [Gopalakrishnan et al. 2025b, Appendix M.2 Pose estimation error metrics, ‘Preliminaries’].

**To remember.** Look for the place at which a distance was measured, in the image or in space, before you read its value. The name of the measure does not settle it.

### One wrong position, two errors

Take four landmarks at the depth of the narrowing, 40 mm above, below, to the left, and to the right of the central ray. Let 1 mm be the limit for a success.

- **5 mm along the beam.** In space, every landmark is wrong by 5 mm, a failure. On the detector, the landmarks are displaced by 0.34 mm, a success.
- **0.9 mm across the beam.** In space, the error is 0.9 mm, a success. On the detector it is magnified to 1.16 mm, a failure. [Calculation: Two wrong positions, measured in two ways: Four landmarks at the depth of the isocentre, 40 mm beside the central ray; 5 mm along the beam, in space: 5 mm. On the detector: 990 × 40 × (1 ÷ 760 − 1 ÷ 765) = 0.34 mm; 0.9 mm across the beam, in space: 0.9 mm. On the detector: 0.9 × 1.294 = 1.16 mm]

Neither definition is thus stricter in every case. The first example is, however, the more common one, since an alignment with one view corrects errors across the beam much better than errors along it. Errors that remain are mostly errors of the depth, and these are the ones that the image hides. Figure 2 shows both errors for a wrong position of constant size in all directions.

**Figure 2.** The same error of 5 mm in space looks large or small in the image, depending on its direction. The first panel shows the vessel point enlarged, with its true and its assumed position. The second compares the error in space with the error on the detector for every direction. *Try:* turn the error from along the beam to across it, and find the direction from which it exceeds the limit of 1 mm in the image. *Simplified:* only a shift and no rotation, averaged over four landmarks 40 mm from the central ray.

**To remember.** A small error in the image and a large error in space can belong to the same alignment. For guidance in depth, only the error in space counts.

### The same alignments under three definitions

The authors of xvr applied the three measures to their method on two public collections. DeepFluoro contains 362 X-ray images of the pelvis from six cadavers [Gopalakrishnan et al. 2025b, Section 4 Patient-specific networks in 5 minutes]. The Ljubljana collection contains angiograms of the brain from 10 patients [Gopalakrishnan et al. 2025b, Section 4 Patient-specific networks in 5 minutes], two for each. There the volume comes from a rotational X-ray run [Gopalakrishnan et al. 2025b, Section 4 Patient-specific networks in 5 minutes] and not from CT. Every image was aligned by itself, and each row of the table concerns one set of alignments (Gopalakrishnan et al. 2025b).

| Collection       | Quantity         |                              mPE, in the image |                          mRPE, on the detector |                                                                                                mTRE, in space |
|:-----------------|:-----------------|-----------------------------------------------:|-----------------------------------------------:|--------------------------------------------------------------------------------------------------------------:|
| Pelvis, cadavers | share below 1 mm |    94% [Gopalakrishnan et al. 2025b, Table S1] |    69% [Gopalakrishnan et al. 2025b, Table S1] |                                                                   41% [Gopalakrishnan et al. 2025b, Table S1] |
| Pelvis, cadavers | median error     | 0.2 mm [Gopalakrishnan et al. 2025b, Table S1] | 0.6 mm [Gopalakrishnan et al. 2025b, Table S1] | 0.9 mm [Gopalakrishnan et al. 2025b, Table S1] here, 1.1 mm [Gopalakrishnan et al. 2025b, Table S3] elsewhere |
| Brain, patients  | share below 1 mm |    95% [Gopalakrishnan et al. 2025b, Table S1] |    45% [Gopalakrishnan et al. 2025b, Table S1] |                                                                   35% [Gopalakrishnan et al. 2025b, Table S1] |
| Brain, patients  | median error     | 0.7 mm [Gopalakrishnan et al. 2025b, Table S1] | 1.0 mm [Gopalakrishnan et al. 2025b, Table S1] |                                                                1.4 mm [Gopalakrishnan et al. 2025b, Table S1] |

The table shows the effect of the definition alone, because method, images, and limit are the same in each row. On the cadavers, the success rate falls from 94 to 41%, although the medians differ by less than 1 mm. The errors in space of many alignments lie close to the limit of 1 mm, so that a small change of the measure moves them across it.

One pair of numbers in the table is impossible. If the median error in space were 0.9 mm, at least half of the alignments would lie below 1 mm, and the share could not be 41%. The paper prints both values in this table. In another table and in its text, it gives 1.1 mm [Gopalakrishnan et al. 2025b, Appendix M.10 Statistical testing] for the same method, which agrees with 41%. The share itself is repeated in the text as the share for the error in space [Gopalakrishnan et al. 2025b, Refinement]. We therefore rely on the 41% and take 1.1 mm as the more probable median. A second point remains open: the share already falls from 94 to 69% between the two measures that both use projected points. The words of the definition suggest a reason, since each pose has its own plane of the detector, but the printed formula does not contain this difference (see the box). The paper itself calls the error in space the most stringent of its measures [Gopalakrishnan et al. 2025b, Appendix M.2 Pose estimation error metrics].

The definition may also explain an apparent contradiction between two papers. DiffPose reports 87% successes on the cadavers [Gopalakrishnan et al. 2023, Section 5.3 Results], and xvr reports 41%. Both use the name mTRE. DiffPose, however, defines it as the distance between the projections of the landmarks [Gopalakrishnan et al. 2023, Section 4.4 Landmark-Based Evaluation]. The two values therefore do not show which method is better. How the 87% were computed is itself not certain, because the printed formula of DiffPose is not that of a projection (see the box).

**To remember.** Never compare two success rates before you have compared the definition of the error, the limit, and the images. A change of the definition alone can halve a success rate.

Doubts about the printed definitions

The conclusion above rests on the difference between measures in the image and in space. Two details of the papers do not fit completely, and a reader who wants to compute the measures should know them.

According to the printed formulas of xvr, the projected error and the reprojection error differ only by a constant, the size of a pixel. The table gives both in millimetres, and their ratio is not constant. The formulas therefore do not explain the step from 94 to 69%, and the program of the authors would have to be consulted.

The formula for the error in DiffPose multiplies the difference of the two poses by the camera matrix and does not contain the division by the depth that a projection requires. The text calls the result a distance between projections. It also divides the length of the whole list of differences by the number of landmarks, which is not their mean distance. It is therefore not certain how the 87% were computed. They were also obtained with 366 images [Gopalakrishnan et al. 2023, Section 5.1 Datasets] and not 362.

The impossible median of 0.9 mm has a counterpart. In the same table of xvr, a fourth measure, which combines rotation and shift, has a median of 1.1 mm [Gopalakrishnan et al. 2025b, Table S1], but 53% of the alignments below 1 mm [Gopalakrishnan et al. 2025b, Table S1]. This is impossible too, since a median above the limit means that fewer than half lie below it. For the images of the pelvis, the medians of the two measures were probably exchanged in print. Both contradictions would then disappear, and the median for this method would agree with the other places in the paper. This is our reading, and the authors do not say it.

**To remember.** A definition in words, a formula, and a table can disagree within one paper. For a comparison of your own, compute all measures from the estimated poses with one program.

## 5. Finding the start

**In short.** An optimiser finds the right position only if it starts close enough to it. The range of successful starts is called the capture range. Blurred images widen it and make the result less exact. Recent methods let a network propose the start and leave the exact position to the optimiser. On images of the brain, the same optimiser ended at a median distance of 180 mm from the reference when it started from the image header, and of 1.2 mm when it started from a network.

The disagreement of §3 was calculated near the true position. An alignment has to begin somewhere else, because the position of the patient is not recorded. Whether it arrives depends on the shape of the disagreement far from the solution.

### Capture range

An optimiser follows the slope of the disagreement downwards. Figure 1 shows when this is possible. For the image without additional blur, the curve across the beam is steep up to about 3 mm. Between 5 and 12 mm it is practically flat, because the shifted vessels no longer cover the true ones. A program that starts there receives no direction. Further away, other vessels happen to overlap, and it can come to rest in a wrong position, a local minimum. The distance from which an alignment still succeeds is called its *capture range* [Unberath et al. 2021, Section 1.2 Problem Formulation].

The range can be widened. If both images are blurred strongly, thin vessels become broad bands that still overlap at 20 mm, and the curve falls steadily towards the solution. Near the solution it becomes flat instead: after 2 mm across the beam, the disagreement is only 0.02 and not 0.71. Strong blur therefore finds the region, and the sharp image finds the place. Many programs use both, one after the other or as a sum. DiffPose, for example, averages the similarity over small patches and over the whole image [Gopalakrishnan et al. 2023, Appendix B Visualizing Loss Landscapes for Multiple Image Similarity Metrics].

How large the range is depends on the object. In a simulated test with a CT volume of the chest, DiffDRR started from 1,000 random poses, up to 60 mm and 120 degrees away, and 745 runs reached the target [Gopalakrishnan and Golland 2022, Section 3.2 DRR-based Gradient Descent for Slice-to-Volume Registration, ‘Differentiable…]. The target was itself a simulated image, so the two could agree perfectly. A run counted as successful if the two images agreed almost completely [Gopalakrishnan and Golland 2022, Section 3.2 DRR-based Gradient Descent for Slice-to-Volume Registration, ‘Differentiable…], and the error of the position was not the criterion. A coronary tree consists of thin lines on an empty background, and its range without blur is smaller, as the figure shows.

**To remember.** For every method of alignment, ask from where it was started in the test. A high accuracy from starts near the truth says nothing about the clinical case, in which the position is unknown.

### A network for the start

A network can estimate the pose directly from the X-ray image. It learns this from simulated images, for which the pose is known by construction, so no expert has to mark anything. DiffPose trained such a network for each cadaver or patient on the CT volume of the same person, which took about 12 hours [Gopalakrishnan et al. 2023, Section 4.5 Implementation Details]. xvr first trains one network on many patients and adapts it to a new one in five minutes [Gopalakrishnan et al. 2025b, Section 4 Patient-specific networks in 5 minutes].

The estimate of the network is rough, and the optimiser does the exact work. On the images of the cadavers, the adapted network of xvr was wrong by a median of 53.6 mm [Gopalakrishnan et al. 2025b, Section 4 Patient-specific networks in 5 minutes] in space. After the optimiser, 41% of the images were within 1 mm. When the same optimiser started from one fixed position for all images, 7.6% [Gopalakrishnan et al. 2025b, Refinement] were. The network thus supplies the start and not the accuracy. It is remarkable that a start 54 mm away was good enough so often. A part of this distance probably lies along the beam, where an error matters less for the image, although the paper does not separate the parts for this value.

The method also has limits. On X-ray images of the thigh bone near the knee, from five cadavers, the median error after the optimiser was 8.0 mm, and none was below 1 mm [Gopalakrishnan et al. 2025b, Table S1].

**To remember.** Separate two questions when you read such a method: how often does the start lie within the capture range, and how exact is the optimiser from there? The first decides the number of failures, and the second the error of the successes.

### A test on patients with images of the brain

The same method was also tested on patients in a hospital, although not on the heart. xvr aligned CT angiograms of 50 patients with 122 angiograms [Gopalakrishnan et al. 2025b, Scalability on large datasets] from one hospital, here with a network that was not adapted to the single patient. The alignment used the first image of each run, taken before the contrast agent arrived, which shows the bones of the face and skull [Gopalakrishnan et al. 2025b, Scalability on large datasets]. The position of the cerebral vessels thus follows from the skull, to which they are fixed.

Clinicians marked corresponding points in both images, and the reference pose was calculated from them [Gopalakrishnan et al. 2025b, Scalability on large datasets]. Against this reference, the median error in space was 1.2 mm [Gopalakrishnan et al. 2025b, Scalability on large datasets], and the middle half of the images lay between 0.5 and 1.9 mm. When the same optimiser started from the pose in the image header, it ended with a median error of 180.3 mm [Gopalakrishnan et al. 2025b, Scalability on large datasets]. This is the result of a failed optimisation and not the error of the header itself, which the paper does not state.

Three conditions belong to the 1.2 mm. The authors tested their own method. A quarter of the images had errors above 1.9 mm. And the reference pose was itself derived from marked points in a single view, so that its depth is uncertain too, by the argument of §3. The authors add that the number of patients in their whole study is relatively small and that their claims should be read with caution [Gopalakrishnan et al. 2025b, Section 7 Discussion, ‘Limitations and future work’].

**To remember.** Take from this test that a good start decides between success and failure. Do not transfer the 1.2 mm to coronary arteries. The skull is rigid and clearly visible without contrast agent, and the heart is neither.

## 6. Coronary arteries

**In short.** The heart has another shape in the CT volume than in the X-ray image, so a rigid alignment leaves a remaining error, and a deformable one has to guess the part along the beam. Three studies on patients report mean errors of 0.9 to 2.7 mm for coronary arteries. The two that could be read in full measured these errors in the image only. In simulated images, the one study that also measured in space found errors five to ten times as large there.

All calculations so far assumed that the CT volume and the patient have the same shape. For the coronary arteries this is an approximation. A rigid alignment hides one part of the change in a wrong depth, and a deformable one replaces measurement by a preference.

### What a rigid alignment absorbs

During a heartbeat, a point on the left anterior descending artery moves by about 10 mm, and with quiet breathing by about 6 mm (see Lecture 1 §7). An alignment does not feel all of this movement as an error. Three parts have to be distinguished.

- **A common shift across the beam** is absorbed by the position. The aligned volume then lies where the heart is, and not where the patient’s bones would place it. For guidance this is what is wanted. It has to be repeated for every image in which the breath differs.
- **A common change of size** is absorbed too, but by the wrong number. The chambers of the heart are fullest at the end of diastole, so the coronary tree is expected to be larger then than at the end of systole. We have no measured value for this difference. An X-ray image of a slightly larger heart looks like an image of the same heart closer to the source.
- **A change of the shape**, in which the branches move against each other, cannot be absorbed by any pose. It remains as a visible distance between the projected and the measured vessels.

If the coronary tree in the angiogram is larger by 1% than in the CT volume, the rigid alignment explains this by a depth that is wrong by 7.6 mm. For 3%, it is 22 mm. The percentages are assumptions for the calculation and not measured values. The image agrees very well in both cases, which is why the error is dangerous.

> **Calculation.** Size and depth: A tree that is larger by 1% looks like the same tree at 765 ÷ 1.01 = 757.4 mm from the source; Difference: 765 − 757.4 = 7.6 mm; For 3%: 765 − 765 ÷ 1.03 = 22 mm

Scan and angiogram should therefore show the same phase of the heartbeat. Lecture 2 §3 explains why matching phases still leave the breath and small differences between two beats.

**To remember.** Before a rigid alignment of the heart, choose an X-ray image of the phase at which the CT volume was taken. Otherwise a change of size is reported as a depth.

### Deformation from one view

A deformable alignment lets the arteries bend until they lie on the measured vessels. One view shows only the part of this movement that lies across the beam. For the part along the beam, each point of the artery has its own flat curve, like the one in Figure 1. A deformed tree can therefore cover the image perfectly and still have every branch at a wrong depth. Which depth is reported follows from the preference.

The preferences used for arteries are mechanical. Park et al. (2022) keep the distances between neighbouring points of the centreline even [Park et al. 2022, 2.6. Nonrigid Deformation through Energy Minimization] and avoid sudden bends [Park et al. 2022, 2.6. Nonrigid Deformation through Energy Minimization]. CAR-Net (2022) describes the change by turns of the vessel pieces, which preserve their length [Wu et al. 2022 (CAR-Net, abstract), ¶4]. An artery does not become much longer during a heartbeat, so this is a plausible restriction. It still permits many positions in depth.

In other parts of the body, the bones supply the restriction. PolyPose (2025) composes the deformation from the rigid movements of single bones, lets the tissue between them follow, and works with as few as two X-ray images [Gopalakrishnan et al. 2025a, Abstract]. It was tested on data from orthopaedic surgery and radiotherapy [Gopalakrishnan et al. 2025a, Abstract], and its authors state that it may fail where there are too few rigid bodies [Gopalakrishnan et al. 2025a, Section 5 Discussion]. A beating heart contains none. The paper contains no test on blood vessels. The deformable results for vessels that we found come from the two coronary studies named above.

**To remember.** Read a deformable alignment from one view as two results. The part across the beam was measured, and the part along the beam was chosen by the preference.

### A study with an error in space

Park et al. (2022) align a CT volume with a single X-ray image in two steps. A rigid alignment starts from the values in the image header and searches only within limits around them [Park et al. 2022, 2.2. Multimodality Rigid Registration]. A deformable step then moves the points of the centreline towards the vessels that a network has marked in the X-ray image (Park et al. 2022).

The study contains two tests. In the first, the images were **simulated**. Arteries from CT were projected into X-ray images without contrast agent. To obtain a real change of shape, the authors used CT volumes of the same patient from different dates or phases [Park et al. 2022, 3.2. Simulation Data], one for the image and one for the alignment. The true position is then known in space. A later passage of the paper does not agree completely with this description (see the box at the end of this section). For 15 data sets, the mean errors were:

| Mean distance between the centrelines, simulated images |                                     In the image |                                         In space |
|:--------------------------------------------------------|-------------------------------------------------:|-------------------------------------------------:|
| Left coronary artery                                    | 0.14 mm [Park et al. 2022, 3.2. Simulation Data] | 0.64 mm [Park et al. 2022, 3.2. Simulation Data] |
| Right coronary artery                                   | 0.09 mm [Park et al. 2022, 3.2. Simulation Data] | 0.86 mm [Park et al. 2022, 3.2. Simulation Data] |

The error in space is five times as large for the left artery and ten times for the right. In these data, the right artery has the smaller error in the image and the larger one in space, so the image does not give the order of the errors in space. The paper states no spread for these means and does not explain the difference. Our calculation offers a reason, since an error along the beam is nearly invisible in one view. The absolute values are probably favourable, because the weights of the method were chosen on the simulated data [Park et al. 2022, 3.2. Simulation Data], partly by the error in space.

> **Calculation.** Error in space and in the image: Left artery: 0.6439 ÷ 0.1374 = 4.7; Right artery: 0.8615 ÷ 0.0892 = 9.7

In the second test, the images came from **patients**. The network had been trained on 344 image series, and 50 further series served as the test [Park et al. 2022, 3.1. Dataset]. One image of each was compared with vessels drawn by experts. The mean distance was 0.87 mm for the whole tree, 1.06 mm for points marked by experts, and 1.57 mm for branching points [Park et al. 2022, 5. Conclusions]. All three were measured in the image, because the true position in space is not known for a patient. The authors point out why the first number is not sufficient: a mean over the whole tree can be small even if the wrong vessels were matched [Park et al. 2022, 3.3.2. Nonrigid Registration].

**To remember.** Compare the two halves of this study before you quote it. The error in space is known only for simulated images, and for patients only the error in the image. If the ratio of the simulation also holds for patients, their error in space is several times larger than 0.87 mm.

### Two further studies

**Qi et al. (2025)**, a preprint, use a purely rigid alignment. The pose is found by a *particle swarm*: a group of candidate poses moves through the space of the six numbers, and each candidate is drawn towards the best positions found so far. The search needs no derivatives. By its abstract, the method was tested on 28 pairs of a CT volume and an angiogram from 10 patients [Qi et al. 2025, Abstract]. Other passages of the paper name 28 patients and 60 pairs, so the number of cases behind its results is not certain (see the box). The mean distance in the image was 2.67 mm [Qi et al. 2025, V DISCUSSIONS AND CONCLUSIONS]. With vessels marked by hand instead of by the network, it was 2.80 mm [Qi et al. 2025, Table in IV-D Registration Experiment 2]. This suggests that the network is not the main source of the error, but the paper does not say against which vessels the distances were measured (see the box). A part of the 2.67 mm probably comes from the change of the shape, which a rigid alignment cannot follow. The study does not test this.

Several conditions make the 2.67 mm hard to read. Where the angiogram showed a narrowed or closed vessel incompletely, the authors removed the corresponding part from the CT volume by hand [Qi et al. 2025, V DISCUSSIONS AND CONCLUSIONS]. These are the cases for which guidance is wanted most. Each alignment was repeated ten times, and outliers were removed before averaging [Qi et al. 2025, IV-D Registration Experiment 2]. The authors also write that the search at times ends in a wrong local solution [Qi et al. 2025, V DISCUSSIONS AND CONCLUSIONS]. They name their division of the centreline into separate points as the remedy, and do not report how often the problem remains.

**CAR-Net** (Wu et al., 2022) is a network for deformable alignment. Only its abstract was available. It reports a mean error of 1.13 mm on clinical data [Wu et al. 2022 (CAR-Net, abstract), ¶4] and does not state the number of patients, the number of views, or whether the error was measured in the image or in space.

|                          | Park et al. 2022, patients | Qi et al. 2025                                                       | CAR-Net 2022 (abstract)             |
|:-------------------------|:---------------------------|:---------------------------------------------------------------------|:------------------------------------|
| Kind of alignment        | rigid, then deformable     | rigid                                                                | deformable                          |
| Test on patients         | 50 image series            | 28 pairs from 10 patients by the abstract, other numbers in the text | “clinical dataset”, size not stated |
| Views for each alignment | one                        | one                                                                  | not stated                          |
| Error measured           | in the image               | in the image                                                         | not stated                          |
| Reference                | vessels drawn by experts   | vessels in the X-ray image, marking not fully described              | not stated                          |
| Mean error               | 0.87 mm                    | 2.67 mm                                                              | 1.13 mm                             |

The deformable methods have the smaller errors, which fits the expectation. A deformable step moves the vessels until this distance in the image is small, so a small value is partly the result of the fit and says little about the depth. The table is no comparison of methods. Patients, measures, and references differ. All three groups tested their own method.

**To remember.** When you compare coronary alignments, first sort them by the place of measurement and by the reference. The two studies read in full give no error in space for patients. An earlier comparison with biplane images is mentioned in §7.

Details that remain unclear in the coronary studies

This box lists what a reader of the two full papers will miss or find contradictory.

- **Park et al., patients.** The description of the data mentions 68 patients, but the numbers for the CT volumes, 27 patients with both arteries and 11 with one [Park et al. 2022, 3.1. Dataset], add up to 38. One table lists 50 test subjects, whereas the text speaks of 50 series. It is not stated whether series of one patient occur in both training and test.
- **Park et al., simulated images.** One paragraph says that CT volumes from other dates or phases were used, and the next that the simulated vessels were identical to those used for the alignment [Park et al. 2022, 3.2. Simulation Data]. The second sentence may only mean that corresponding points were known. If it holds literally for the reported errors, they contain no real change of the shape, and errors on patients would probably be larger.
- **Park et al., limits of the search.** The alignment starts from the image header and allows only a limited shift. The limits were found by experiment [Park et al. 2022, 2.2. Multimodality Rigid Registration] and are not stated. How far a patient may lie from the assumed position is therefore unknown.
- **Park et al., millimetres.** The errors in the image are given in millimetres, but not whether these are measured on the detector or at the vessel. In our geometry, 0.87 mm on the detector would be 0.67 mm at the vessel.
- **Qi et al., patients.** The abstract states 28 pairs from 10 patients, and the description of the data speaks of 28 patients [Qi et al. 2025, IV-A Datasets].
- **Qi et al., test.** The mean of 2.67 mm also stands in a table whose test is described as 60 pairs of images [Qi et al. 2025, IV-D Registration Experiment 2]. How these are related to the 28 pairs is not explained.
- **Qi et al., choice of the network.** Six networks were compared, with mean distances from 2.67 to 3.30 mm. The 2.67 mm belong to the best of them, chosen on the reported results.
- **Qi et al., reference.** The text names vessels marked by experts as the reference. It does not say whether the 2.67 mm were measured against these or against the vessels found by the network.
- **Qi et al., measure.** For each point of the CT vessels, the distance is taken in the direction that makes it smallest [Qi et al. 2025, III-D Evaluation Metrics]. An error along the vessel is therefore partly hidden.
- **Qi et al., comparison.** The paper states that its method was better than others, four by the abstract and nine by the text. The text that we read lists the settings of the nine but not their errors.

**To remember.** Before you quote a mean error, find the number of patients behind it and check that the text, the tables, and the abstract agree on it.

## 7. One or two views

**In short.** One view is enough if the aligned CT volume is only drawn into this same view. If a position in space is needed, the depth has to come from a second view at a large angle. Movement of the heart between the views takes away a part of this gain, and a movement to the side takes much more than a movement towards the feet. For coronary arteries, no study read here has tested the gain from a second view.

A second view costs dose, contrast agent, and time (see Lecture 1 §5). Whether an alignment needs it depends on what its result is used for, because the error of the depth harms some uses and not others.

### The purpose decides

Four uses of an alignment place different demands on the depth.

| Purpose                                                             | Effect of a wrong depth                                             | Views |
|:--------------------------------------------------------------------|:--------------------------------------------------------------------|:------|
| Draw the CT arteries into the image that was used for the alignment | almost none, because an error along the beam is hidden in this view | one   |
| Scale of the image, to measure a diameter                           | small: 20 mm of depth change 1.2 mm by 0.03 mm                      | one   |
| Draw the arteries into another view after the C-arm was turned      | large: a part of the error lies across the new beam                 | two   |
| Position in space, for a reconstruction or for an instrument        | large: the whole error counts                                       | two   |

The CT volume was aligned with view 1, and the depth is wrong by 10 mm. In view 1, the drawn narrowing lies on the real one. The C-arm is then turned to view 2. The drawn narrowing now lies 8.8 mm beside the real one, seven times its width. An alignment that was correct for its purpose has become misleading for another.

> **Calculation.** A depth error of 10 mm in another view: 10 mm × sin 62° = 8.8 mm, and 8.8 ÷ 1.2 = 7.4 times the width of the narrowing

**To remember.** Decide by the use of the result. If anyone will read a depth from the alignment, or turn the C-arm and keep the drawing, one view is not sufficient.

### Gain from a second view

With the numbers of the example, the gain appears large. An error of one pixel in the image causes a depth error of 4.1 mm with one view, if the tree reaches 40 mm from the central ray. With two views 62 degrees apart it causes 0.24 mm, 17 times less. The angle matters as in every triangulation (see Lecture 2 §2).

> **Calculation.** One view and two views: Two views 62 degrees apart: 0.215 ÷ sin 62° = 0.24 mm; One view, points 40 mm beside the central ray: 4.1 mm, or 4.1 ÷ 0.24 = 17 times as much

The calculation assumes that both views show the same heart in the same place. On a machine with one arm, the views are taken one after the other, and the heart moves with the breath in between. For the point on the artery used here, the largest movement within one breath is 5.6 mm on average (see Lecture 1 §7). How much this harms the depth depends on the direction (see Lecture 2 §3 for the movement itself). In the example, three directions give very different results.

- **Towards the feet,** the main direction of breathing. The depth changes by only 1.2 mm. The larger part, 5.2 mm, moves the artery out of the plane that contains both sources and the vessel, and appears as a disagreement of 24 pixels between the two images.
- **To the left or right.** The depth changes by 5.2 mm, and the disagreement is only 9 pixels.
- **At right angles to the second ray, in the plane of the sources,** the worst case. The depth changes by 6.3 mm, and no image shows it. [Calculation: A movement of 5.6 mm between the two views: The depth from two rays changes by the part of the movement that lies in the plane of the rays at right angles to the second ray, divided by sin 62°; Views LAO 30 and RAO 30/CRA 20, as in the example; Towards the feet: 5.6 × 0.182 ÷ 0.883 = 1.2 mm of depth, and 5.6 × 0.922 = 5.2 mm out of the plane, or 5.16 × 1.294 ÷ 0.278 = 24 pixels; To the left or right: 5.6 × 0.816 ÷ 0.883 = 5.2 mm of depth, and 5.6 × 0.336 = 1.88 mm out of the plane, or 9 pixels; Worst case: 5.6 × 1 ÷ 0.883 = 6.3 mm]

In seven patients who breathed freely, the movement of this point between breathing out and breathing in was 4.7 ± 1.8 mm towards the feet, 0.1 ± 3.5 mm to the side, and 0.7 ± 1.9 mm to the front or back, where the second number is the spread between patients [Shechter et al. 2006, B. Respiratory Displacement, ‘TABLE II’]. The mean movement thus costs about 1 mm of depth, and the differences between patients add a spread of about 3.5 mm, if the three directions are independent. Most of this spread comes from the movement to the side. A second view at the opposite end of the breath is therefore typically much worse than the 0.24 mm of the ideal case, but it does not lose its whole value. Its error is of the same size as the 4.1 mm of the single view, which was itself a favourable value. A difference in size of 1% already adds 7.6 mm to the depth from one view (§6), whereas the depth from two views does not rely on the size.

> **Calculation.** Depth error from a typical breath: Mean movement towards the feet: 4.7 mm × 0.206 = 1.0 mm; Mean movement to the front or back: 0.7 mm × 0.621 = 0.4 mm, added or subtracted, so 0.5 to 1.4 mm in all; Spread to the side: 3.5 mm × 0.925 = 3.2 mm; Spread to the front or back: 1.9 mm × 0.621 = 1.2 mm; Spread towards the feet: 1.8 mm × 0.206 = 0.4 mm; Together, if all three are independent: √(3.24² + 1.18² + 0.37²) = 3.5 mm

An alignment can also make use of what is visible. If it allows a movement between the views only from head to feet, the disagreement of the two images determines this movement. The depth is then known again only if the heart moved in no other direction. The part to the side stays as an error, and it is usually the larger one for the depth. If each view is allowed any position of its own, each view again determines only its own shifts across the beam, and the gain is lost. A biplane machine avoids the question, because it records both views at once.

**To remember.** Add the second view if a position in space is needed, and take it at the same phase of the heartbeat and in the same breath-hold. Without the same breath, expect errors of up to several millimetres, because the images show only a small part of a movement to the side. Correcting the visible disagreement between the views does not remove this error.

### What was tested

The calculation gives a clear preference, but the evidence for coronary arteries is thin. The alignments of both full papers in §6 used one view each. Neither tested whether the aligned arteries also fit a second view, although an examination contains several views. Park et al. mention earlier methods for biplane images and note that these cannot be used for ordinary examinations with one view at a time [Park et al. 2022, 1. Introduction]. In their table of earlier work, one entry is a comparison in space: centrelines from CT and centrelines constructed from biplane images [Park et al. 2022, 1. Introduction] were aligned in seven test subjects, with a root mean square error of 1.41 mm [Park et al. 2022, References]. The table does not say whether this is the distance that remained between the two centrelines. The one from biplane images also has its own error. We did not read these earlier papers, so errors in space on patients may have been published. A review of learning methods for 2D/3D alignment, mostly outside the heart, found 38 studies with one view and seven with several views of the same scene [Unberath et al. 2021, Section 2.3 Concise Summary of the Overall Trends].

For the example, this leads to the following decision. To show the position of the narrowing in view 1, an alignment with view 1 is sufficient. Its error should be stated as an error in this image, about 1 to 3 mm by the studies of §6. To place the narrowing in space, view 2 is added, taken at the same phase and in the same breath-hold. The result is checked on branching points that were not used. If this check fails, the position in space should not be reported.

**To remember.** Separate what follows from geometry and what was tested. That a second view improves the depth is a calculation. How large the gain is for a beating heart has still to be measured.

## 8. Summary

**In short.** An alignment finds the position of a known shape. Its result is reliable across the beam and uncertain along it. For coronary arteries, the heart also changes its shape, and in the two studies read in full, the errors measured on patients describe only the image.

- **The task.** The CT volume supplies the shape, and the alignment seeks six numbers for its position and rotation. A deformable alignment also changes the shape and needs a preference.
- **Simulated images.** A position is tested by adding up the attenuation along each ray and comparing the result with the X-ray image. Coronary methods compare the vessels, because the bones do not move with the heart.
- **Rotation.** The optimiser changes numbers that always lead to a valid rotation, such as three angles or a small turn. One degree moves a point 40 mm from the axis by 0.7 mm.
- **Depth.** In the example, 20 mm along the beam change the image less than 2 mm across it, for points within 75 mm of the central ray. An image error of one pixel can mean a depth error of about 4 mm.
- **Definition of the error.** The same alignments of cadaver images counted as 94, 69, or 41% successes, depending on whether the error was measured in the image or in space.
- **Start.** An optimiser succeeds only from within its capture range. A network can supply the start, and the optimiser supplies the accuracy.
- **Coronary arteries.** Mean errors of 0.87 and 2.67 mm were measured in the images of patients. In simulated images, the error in space was five to ten times the error in the image.
- **One or two views.** One view is sufficient for a drawing in the same view. A position in space needs a second view at a large angle. Breathing between the views reduces the gain, above all by its part to the side.

An alignment that looks perfect in one image has passed only an easy test. The next question is always where the same arteries appear in another view.

## 9. Open questions

- **How large is the depth error for coronary arteries of patients?** The studies read here measured in the image. Earlier work with biplane images exists, but was not read for this lecture (§7). A biplane machine provides a direct test: align with one image and measure the error in the other, which was recorded at the same moment.
- **How much of the error is a change of the shape?** A rigid and a deformable alignment of the same patients, with the same measure, would separate the wrong position from the deformation. We found no such comparison in the papers read.
- **Can the movement along the beam be predicted?** The heart moves in a similar way in every beat. CT volumes of several phases could teach a model which depth belongs to a movement seen across the beam. Whether this works during irregular beats or deep breaths is open.
- **How exact must an alignment be to help a reconstruction?** Lecture 6 §5 describes a start from the CT of a patient, tested on the brain with simulated images. The error of the alignment at which such a start does more harm than good is not known.
- **What happens at a narrowing that has changed?** The CT volume can be days or months old (see Lecture 7 §7). A method that forces the old shape onto the new image could hide a new narrowing.

## 10. Check yourself

**Explain**

1.  What is given and what is sought in an alignment, compared with a reconstruction?
2.  Why does an alignment on the spine not solve the problem for a coronary artery?
3.  What is the capture range, and why does strong blur widen it but harm the last steps of the optimiser?

**Estimate**

4.  A branch lies 30 mm from the central ray. By how many pixels does its image move if the volume is shifted by 15 mm towards the source, and by how many after 1 mm across the beam? Use 765 mm, 990 mm, and 0.278 mm.
5.  All visible branches lie within 25 mm of the central ray, and the tree looks too large by one pixel at this distance. How wrong can the depth become?
6.  The heart is 2% larger in the angiogram than in the CT volume. Which depth error does a rigid alignment report?

**Diagnose**

7.  After an alignment with one view, the CT arteries cover the angiogram exactly. The C-arm is turned by 30 degrees, and now all of them lie 5 mm beside the measured vessels, on the same side (in millimetres at the vessel). What is the most probable error, and how large is it?
8.  A rigid alignment fits the left main artery well, but the ends of all branches are off by 3 to 6 mm in different directions. What does this suggest?
9.  Paper A reports 85% successes below 1 mm and paper B 40%, on the same images. Name two possible reasons that have nothing to do with the quality of the methods.

**Decide**

10. A cardiologist wants to see the course of a closed artery from CT in the working view, which will not change. Do you ask for a second view?
11. A device will be steered by a position in space derived from the alignment. The machine has one arm. What do you require?

**For the Research depth**

12. A paper trains with a pose distance that converts angles at half the distance from the source to the detector. It reports a mean distance of 4 mm. Which rotation alone would explain this in our geometry, and how far would a point 40 mm from the axis move?

Answers

1.  In an alignment the shape is given and the position is sought. In a reconstruction the positions of the views are given, at least approximately, and the shape is sought (introduction).
2.  The heart moves against the spine with every beat and breath. An exact position of the spine leaves this movement unknown (§1).
3.  It is the distance from the true position from which the optimiser still arrives. Blurred vessels still overlap when they are far apart, so the disagreement has a slope. Near the solution, the same blur makes the disagreement almost independent of small shifts (§5).
4.  Along the beam: 990 × 30 × (1 ÷ 750 − 1 ÷ 765) = 0.78 mm, or 2.8 pixels. Across the beam: 1.294 ÷ 0.278 = 4.7 pixels (§3).
5.  0.215 × 765 ÷ 25 = 6.6 mm (§3).
6.  765 − 765 ÷ 1.02 = 15 mm too close to the source. The assumption is that the alignment explains the whole change of size by the depth (§6).
7.  An error of the depth. It is hidden in the first view and appears in the second multiplied by sin 30° = 0.5, so it is about 10 mm. A movement of the patient between the views is possible as well (§3, §7).
8.  A change of the shape, for example another phase of the heartbeat. A wrong depth or a wrong rotation also moves the ends of the branches in different directions, but a rigid alignment would have corrected such an error, because it is visible in the image. What remains after the best rigid position is not explained by any position, unless the optimiser stopped in a wrong place. Compare the phases of the scan and of the image first, and repeat the alignment from another start (§5, §6).
9.  The error can be measured in the image in one paper and in space in the other, and the starting positions can differ. Different landmarks or excluded cases are further reasons (§4, §5).
10. Not for the drawing itself, because an error of the depth is hidden in this view. The drawing has to be repeated or corrected as the heart moves, and it should be removed as soon as the C-arm turns (§7).
11. A second view at a large angle, with the same phase of the heartbeat and in the same breath-hold, and a test on branching points that were not used. If the patient breathes between the views, an error of several millimetres is possible even if both images agree well, because the images show only a small part of a movement to the side. Such a position may only be used where this error is harmless (§7).
12. 4 ÷ 8.64 = 0.46 degrees. A point 40 mm from the axis would move by 0.32 mm (§2, Research).

## 11. Limits of the evidence

**In short.** The effect of a depth error is calculated and can be checked. The evidence on coronary arteries consists of two papers read in full and one abstract, all by the authors of the methods. The better tested methods concern the pelvis and the brain.

The calculations on depth, size, and rotation follow from the geometry and hold for the invented narrowing and for ideal points. Four limitations concern the rest.

- **Coronary evidence is thin.** Errors on patients were measured in the image, for 50 image series and for 28 pairs from 10 patients. The second number comes from the abstract of the paper, and other passages of it differ (§6). The errors in space in these studies come from 15 simulated data sets, on which the weights of the method had also been chosen. An earlier comparison in space with biplane images is known to us only from a table in Park et al. (§7).
- **The most exact results come from rigid bodies.** The three definitions of the error and the effect of the start were measured on bones of cadavers and on images of the brain. The definitions carry over to the heart. The values do not.
- **The reference is uncertain.** On patients, the true position was derived from points or lines that experts had marked. Its own error was not given in the passages read.
- **One group, several methods.** DiffDRR, DiffPose, xvr, and PolyPose share their first author. Their results have been obtained by the developers.

The comparison of images in Figure 1 is a small simulation. Descriptions without a numbered note are common knowledge of the field or our own summary.

**To remember.** Trust the geometry of the depth error, use the studies on bones to understand the measures, and treat the accuracy for coronary arteries in space as not established by the studies read here.

Table of evidence

| Result                                                               | Source                                                | Kind of evidence                          | Cases                                                            | Checked against                      |
|:---------------------------------------------------------------------|:------------------------------------------------------|:------------------------------------------|:-----------------------------------------------------------------|:-------------------------------------|
| Movement of the point on the artery with the breath                  | Shechter et al. 2006                                  | patients, breathing freely                | 7 of the 10 in the study                                         | none                                 |
| Effect of shifts, depth error, size and depth, one and two views     | our calculations                                      | geometry                                  | invented points                                                  | direct calculation                   |
| Disagreement of images after a shift                                 | our simulation                                        | invented tree                             | 1                                                                | known position                       |
| Coronary errors in the image and in space                            | Park et al. 2022                                      | simulated images from CT of patients      | 15 data sets                                                     | known position                       |
| Coronary errors in the image                                         | Park et al. 2022                                      | patients, retrospective images            | 50 image series                                                  | vessels and points marked by experts |
| Centrelines from CT against centrelines from biplane images, 1.41 mm | Kaila et al., as listed by Park et al. 2022, not read | patients or other subjects, not stated    | 7 test subjects                                                  | not stated in the table              |
| Coronary errors in the image, rigid                                  | Qi et al. 2025, preprint                              | patients, retrospective                   | 28 pairs, 10 patients by the abstract, other numbers in the text | vessels in the X-ray image           |
| Coronary error of 1.13 mm                                            | Wu et al. 2022 (CAR-Net), abstract                    | “clinical dataset”                        | not stated                                                       | not stated                           |
| 745 of 1,000 starts                                                  | Gopalakrishnan and Golland 2022 (DiffDRR)             | simulated images of one chest CT          | 1,000 starts                                                     | agreement of the two images          |
| 87% below 1 mm, comparison of six-number forms                       | Gopalakrishnan et al. 2023 (DiffPose)                 | cadavers, pelvis                          | 6, with 366 images                                               | calibrated poses, landmarks          |
| 94, 69, and 41% below 1 mm                                           | Gopalakrishnan et al. 2025 (xvr), preprint            | cadavers, pelvis                          | 6, with 362 images                                               | landmarks                            |
| 95, 45, and 35% below 1 mm                                           | the same                                              | patients, brain                           | 10, with 20 images                                               | landmarks                            |
| 8.0 mm median error                                                  | the same                                              | cadavers, thigh bone                      | 5, with 49 images                                                | points on the bone                   |
| 1.2 mm against 180.3 mm                                              | the same                                              | patients, brain, one hospital             | 50, with 122 images                                              | points marked by clinicians          |
| Deformation composed of rigid parts                                  | Gopalakrishnan et al. 2025 (PolyPose)                 | cadavers and simulated images, no vessels | not used here                                                    | not used here                        |

## Further reading

- Park et al. (2022): the coronary study with errors in the image and in space, freely available (Park et al. 2022).
- Unberath et al. (2021): a review of learning methods for 2D/3D alignment, with a clear account of the capture range and of ambiguity (Unberath et al. 2021).
- Gopalakrishnan et al. (2025): xvr, with the three measures of the error side by side in its appendix (Gopalakrishnan et al. 2025b).
- Gopalakrishnan et al. (2023): DiffPose, with comparisons of similarities and of the forms of the six numbers (Gopalakrishnan et al. 2023).

## References

- Gopalakrishnan and Golland 2022. Fast Auto-Differentiable Digitally Reconstructed Radiographs for Solving Inverse Problems in Intraoperative Imaging. https://arxiv.org/abs/2208.12737
- Gopalakrishnan et al. 2023. Intraoperative 2D/3D Image Registration via Differentiable X-ray Rendering. https://arxiv.org/abs/2312.06358
- Gopalakrishnan et al. 2025a. PolyPose: Deformable 2D/3D Registration via Polyrigid Transformations. https://arxiv.org/abs/2505.19256
- Gopalakrishnan et al. 2025b. Rapid patient-specific neural networks for intraoperative X-ray to volume registration. https://arxiv.org/abs/2503.16309
- Gopalakrishnan et al. 2026 (Nature). Rapid patient-specific neural networks for X-ray to volume registration. https://doi.org/10.1038/s41586-026-11045-x
- Park et al. 2022. Deep Learning Segmentation in 2D X-ray Images and Non-Rigid Registration in Multi-Modality Images of Coronary Arteries. https://pmc.ncbi.nlm.nih.gov/articles/PMC9028428/
- Qi et al. 2025. A Novel Coronary Artery Registration Method Based on Super-pixel Particle Swarm Optimization. https://arxiv.org/abs/2505.24351
- Shechter et al. 2006. Displacement and Velocity of the Coronary Arteries: Cardiac and Respiratory Motion. https://pmc.ncbi.nlm.nih.gov/articles/PMC2396264/
- Unberath et al. 2021. The Impact of Machine Learning on 2D/3D Registration for Image-Guided Interventions: A Systematic Review and Perspective. https://doi.org/10.3389/frobt.2021.716007
- Wu et al. 2022 (CAR-Net, abstract). CAR-Net: A Deep Learning-Based Deformation Model for 3D/2D Coronary Artery Registration. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/35436189?resultType=core&format=json
