# Reconstruction from two and from few views

Source: https://xserban.github.io/folia/angio-recon/posts/ar2-classical-registration/ · Version 0.17 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Akrawi et al. 2025 (VERMONT), 1. Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what two or a few X-ray images determine about the shape of a coronary artery without a trained model, how exact the result is, and what has to be assumed. This lecture builds on Lecture 1.*

## Introduction

An angiogram records a coronary artery as a projection. Every point in the image belongs to a ray that starts at the X-ray source, and the depth along this ray is not recorded (see Lecture 1). An image from another direction supplies a second set of rays. This lecture examines how far such rays lead without any trained model: what two or a few images determine about the shape of an artery, how large the remaining errors are, and what has to be assumed where the images leave the answer open.

The question has practical weight. Programs in clinical use and in trials already compute a 3D model of a coronary artery from two angiograms [Akrawi et al. 2025 (VERMONT), 1. Introduction] and calculate from it the fractional flow reserve (FFR), the ratio of the pressures behind and before a narrowing while the blood flow is at its maximum. The methods of Lectures 4 to 7 start from the same images, so the limits set by the geometry apply to them as well.

One operation connects all methods of this lecture, the back projection: a measured value is sent back along the ray on which it was measured. For a single detected point this gives a line in space, and two such lines fix a position where they cross. For a whole image it gives a volume, in which the contributions of all images are added. The two uses share their difficulties. Rays can miss each other, cross in the wrong place, or cross where there is no vessel.

**Running example.** The series follows one invented narrowing in the left anterior descending artery on the front of the heart (see Lecture 1). Its lumen, the open channel, is 3.0 mm wide and narrows to 1.2 mm over a length of 10 mm. Two views in directions 62 degrees apart show it. The source lies 765 mm from the centre of rotation and 990 mm from the detector, and a detector pixel is 0.278 mm wide. A narrowest diameter that is measured 0.15 mm too large is enough to move the calculated FFR of this lesion across the threshold for treatment (see Lecture 1). The real lesions of one study have diameters of a similar scale, but are on average longer and less severe. In these 205 lesions, with a mean length of 23 mm [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data], the lumen was on average 2.9 mm wide beside the lesion [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data, ‘Table 1’] and 1.6 mm at the narrowest point [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data].

**Outline.** The background recalls the terms. §1 explains where the partner of a point lies in the second image, and §2 how exact the resulting position and diameter are. §3 treats a wrong geometry and the motion of the heart, and §4 the false crossings that arise with several vessels. §5 reports how well measurements from two or more views agree with phantoms and with catheters inside the artery. §6 extends back projection from points to whole images, and §7 explains how a preference selects one of many possible volumes.

**To remember.** Every method in this lecture sends measured values back along their rays. For each one, ask how it combines the rays, and what it assumes where they leave the shape open.

## Background: rays and diameters

**In short.** With a known position of source and detector, a point in an image corresponds to one ray through the patient. An error on the detector becomes smaller at the vessel, by the magnification. The diameter of a vessel is measured between its two edges in the image and then divided by the same magnification.

Two ideas from Lecture 1 are used throughout: a point in the image fixes a ray, and all sizes in the image are magnified. Readers who have just finished that lecture can continue with §1.

### From a detected point to a ray

A C-arm carries the X-ray source on one side of the patient and the detector on the other, and it rotates about a fixed point, the isocentre. The source is treated as a point. If its position and that of the detector are known, a projection matrix states where every point of the patient appears in the image. The matrix can also be read backwards. A pixel then corresponds to the ray from the source to that pixel, and every point on this ray produces the same pixel.

In the example, an object at the isocentre is imaged with a magnification of 1.29. One detector pixel therefore covers 0.215 mm at the isocentre, and the narrowing is between five and six pixels wide.

> **Calculation.** One pixel at the isocentre: Magnification: 990 ÷ 765 = 1.294; 0.278 mm ÷ 1.294 = 0.215 mm; The narrowing: 1.2 mm ÷ 0.215 mm = 5.6 pixels

**To remember.** An error on the detector has to be divided by the magnification before it is compared with the size of a vessel.

### Centreline, edges, and diameter

Two kinds of information are taken from an image. The centreline is the curve through the middle of the vessel and describes its course. The *edges* are the borders of the contrast-filled lumen, and their distance, divided by the magnification, is its width in this view. Measuring widths in this way is called quantitative coronary angiography (QCA). If the measurement rests on a reconstruction from two or more views, it is called 3D QCA. For a narrowing, two diameters are reported: the narrowest one, and the reference diameter of the normal vessel beside it. In the example they are 1.2 and 3.0 mm, a reduction by 60%.

**To remember.** A centreline and a diameter are measured in different ways. An accurate course of the vessel does not guarantee an accurate width.

## 1. Matching points in two views

**In short.** The partner of a point lies on a certain line in the other image, the epipolar line. This reduces the search from a whole image to one line. If a true partner lies beside its line, the assumed geometry is wrong, the vessel has moved, or the point was not detected exactly.

A position in space can be computed from two images only if it is known which points belong together. For a branching point of the artery an observer can decide this by eye. For the points along a smooth vessel there is no such mark, and the geometry has to supply the partner.

Take a point of the vessel and the sources of the two views. These three points span a plane, the *epipolar plane* of the point. The ray of the first view lies in this plane, so its image in the second view is the line in which the plane meets the second detector. This line is called the *epipolar line*, and the image of the point in the second view must lie on it. The construction is known as epipolar geometry and is the same as for two photographs of one scene.

The partner of a point on the centreline is therefore found where the epipolar line crosses the centreline in the second image. One published method divides the centreline of the first view into points and computes each partner as this intersection [Solanki et al. 2021, Reconstructing 3D coronary anatomy from coronary angiography]. The intersection can be ambiguous. Where the vessel runs parallel to the epipolar line, many of its points lie close to the line. Where several vessels cross the line, there are several candidates (§4).

The line also provides a test. The distance of a detected point from the epipolar line of its partner is called the *mismatch* in this lecture. It is measured on the detector, and it is zero if the geometry is exact, the vessel has not moved, and both points were detected correctly. A mismatch of many pixels shows that one of these conditions fails, although it does not show which. Because no detection is perfect, some methods accept partners near the line instead of only on it [Çimen et al. 2016, 4.2.2. Back-projection Based Methods] and require that neighbouring points receive neighbouring partners.

**To remember.** Use a few points with a certain partner, such as branching points, to test the geometry before the smooth parts of the vessel are matched with it.

## 2. Triangulation and its error

**In short.** Two rays that belong together fix a point near the place where they pass each other. The smaller the angle between the views, the further an error on the detector moves this point in depth. With views 30 degrees apart, the depth error is twice as large as at 90 degrees. The diameter behaves differently. It depends on the edges in the images and hardly on the depth, and two views with a small angle can both miss the short side of an oval lumen.

Once two points are matched, their rays can be intersected. The question is then how much an error in the images changes the result. This section derives the answer for the position of a point, applies it to the choice of views, and shows why a diameter follows another rule.

### Position from two rays

Computing a point from its rays in two views is called triangulation. With exact data the two rays meet. With real data they usually pass each other at a small distance, because each detected point is slightly wrong. A simple solution is the *midpoint method*: find the shortest connection between the two rays, and take its middle as the estimate. The length of this connection is called the *gap* here. It carries the same warning as the mismatch of §1, but is measured at the vessel and not on the detector.

**To remember.** Report the gap between the rays together with the position. A position alone does not show how well the two images agreed.

### Depth error from an offset

Let the narrowing lie at the isocentre, and suppose that everything is exact except the second detector, which is displaced sideways by 1 mm. The calculation has two steps.

1.  **From the detector to the vessel.** Divided by the magnification of 1.29, the offset of 1 mm on the detector moves the second ray by 0.77 mm at the isocentre.
2.  **From the second ray to the crossing.** The estimate stays on the first ray, which is unchanged, and slides along it until it meets the displaced second ray. If the rays enclose the angle $\theta$, it slides by 0.77 mm divided by $\sin\theta$.

At 90 degrees the depth error is therefore 0.77 mm, at 30 degrees 1.55 mm, and at 15 degrees 2.99 mm, almost four times the first value. At 30 degrees the error exceeds the width of the narrowing, 1.2 mm. For the two views of the example, 62 degrees apart, it is 0.88 mm.

> **Calculation.** Depth error of the example: At the isocentre, 1 mm on the detector corresponds to 1 ÷ 1.294 = 0.773 mm; 90 degrees: 0.773 ÷ 1 = 0.77 mm; 62 degrees: 0.773 ÷ sin 62° = 0.773 ÷ 0.883 = 0.88 mm; 30 degrees: 0.773 ÷ sin 30° = 0.773 ÷ 0.5 = 1.55 mm; 15 degrees: 0.773 ÷ sin 15° = 0.773 ÷ 0.259 = 2.99 mm, and 2.99 ÷ 0.77 = 3.9

In general, an offset $\delta$ on the detector causes a depth error of about

$$
e \approx \frac{\delta}{M\,\sin\theta},
$$

where $M$ is the magnification and $\theta$ the angle between the two rays. The table applies the rule to the offset of 1 mm and to an error of one pixel. An exact calculation differs from the rule by less than 1% down to 10 degrees. Figure 1 shows the construction and the whole curve.

| Angle between the views                        |  90° |  62° |  35° |  30° |  25° |  15° |
|:-----------------------------------------------|-----:|-----:|-----:|-----:|-----:|-----:|
| Depth error from an offset of 1 mm, in mm      | 0.77 | 0.88 | 1.35 | 1.55 | 1.83 | 2.99 |
| Depth error from an offset of one pixel, in mm | 0.21 | 0.24 | 0.37 | 0.43 | 0.51 | 0.83 |

**Figure 1.** The same offset costs more depth when the angle between the views is small. In the first drawing, the second ray (solid) is displaced from its true course (dashed), and the estimate slides along the first ray, away from the true point. The second drawing shows the depth error for every angle, with the width of the narrowing as a scale. *Try:* move the angle from 30 to 90 degrees. *Simplified:* one point at the isocentre and an offset of 1 mm in the plane of the two sources, where the two rays still meet and the images show no disagreement.

**To remember.** Estimate a depth error in two steps: divide the error on the detector by the magnification, then by the sine of the angle between the views.

### The angle between the views

By the rule, views at right angles are best, and angles above 90 degrees are as good as the corresponding angles below. The error rises slowly at first. At 60 degrees it is only 15% larger than at 90, but it doubles at 30 degrees and grows quickly below.

The limits used in practice have been set in different ways. A study of 2004 compared 3D models, computed from two or more images of a phantom and of coronary arteries, with a known reference. It regarded an angle of about 35 to 145 degrees as sufficient for the system that it used [Movassaghi et al. 2004 (abstract), A quantitative analysis of 3-D coronary modeling from two or more projection images], with an error of the centreline below 0.8 mm [Movassaghi et al. 2004 (abstract), A quantitative analysis of 3-D coronary modeling from two or more projection images]. Only its abstract was available, which does not state the number of cases. At both ends of this range our rule gives 1.74 times the error at 90 degrees. Two of the studies in §5, one on patients and one on phantoms, accept smaller angles, at least 25 degrees [Tu et al. 2012, Three-dimensional quantitative coronary angiography] or at least 30 degrees [Solanki et al. 2021, Reconstructing 3D coronary anatomy from coronary angiography]. None of these limits marks a sudden change, since the error grows smoothly. The angle is also only one of several criteria for a second view (see Lecture 1). A view at a favourable angle is of little use if another vessel covers the narrowing in it.

> **Calculation.** Error at the limits of the range: 35 degrees: 1 ÷ sin 35° = 1.74 times the error at 90 degrees; 145 degrees: sin 145° = sin 35°, so the factor is the same; 25 degrees: 1 ÷ sin 25° = 2.37 times

**To remember.** Treat a minimum angle as a compromise of one system and not as a law. Calculate what the angle costs, and compare it with the accuracy that the task requires.

### Diameter from two widths

The rule above concerns the position. For the width of the lumen, depth is almost irrelevant.

A depth error of 1.55 mm changes the magnification of the narrowing by 0.2%, and the diameter of 1.2 mm by 0.002 mm. An error of a single pixel in the distance between the two edges changes it by 0.215 mm, or 18%, which is more than the 0.15 mm that matter in the example.

> **Calculation.** Width and depth: A depth error of 1.55 mm changes the magnification by about 1.55 ÷ 765 = 0.2%; 1.2 mm × 0.2% = 0.002 mm; An error of one pixel in the width: 0.215 mm, or 18% of 1.2 mm

The angle matters for the diameter in another way. Each view gives one width, and the shape of the cross-section has to be assumed. One method assumes a round lumen with the mean of the two widths as its diameter [Solanki et al. 2021, Reconstructing 3D coronary anatomy from coronary angiography], and another uses ellipses for the lumen [Tu et al. 2012, Three-dimensional quantitative coronary angiography]. Even two views at right angles can show equal widths of an oval lumen (see Lecture 1). With a small angle the risk is greater, because both views look at nearly the same side of the vessel.

Suppose that the lumen is oval, 1.6 by 0.9 mm, which gives the same area as the round narrowing, and that two views 30 degrees apart lie 15 degrees to either side of the direction in which the lumen looks widest. Both then look at its broad side, and both show 1.56 mm. A round lumen of this diameter has 1.7 times the true area. The two widths agree perfectly, and the narrowing appears much milder than it is.

> **Calculation.** Widths of an oval lumen: Same area as the round narrowing: 1.6 × 0.9 = 1.44 = 1.2 × 1.2; Views at 45 degrees to both axes: √((1.6² + 0.9²) ÷ 2) = 1.30 mm in both; Area of a circle of that width: (1.30 ÷ 1.2)² = 1.17 times the true area; Two views 15 degrees to either side of the direction that shows the long axis: √((1.6 × cos 15°)² + (0.9 × sin 15°)²) = 1.56 mm in both, and (1.56 ÷ 1.2)² = 1.70 times the true area

**To remember.** Judge a diameter by the quality of the edges and by the angle between the views. Two equal widths do not prove a round lumen, least of all if the views are close together.

#### The closest points of two rays (research level)

The midpoint method can be written in closed form, and the formula shows where the sine in the rule comes from. Let the rays be $\mathbf o_1 + t_1\mathbf d_1$ and $\mathbf o_2 + t_2\mathbf d_2$, where $\mathbf o_k$ is the source of view $k$, $\mathbf d_k$ a unit vector along the ray, and $t_k$ the distance from the source. The squared distance between two points on the rays is minimal where its derivatives with respect to $t_1$ and $t_2$ vanish. With $b = \mathbf d_1\cdot\mathbf d_2$ and $\mathbf w = \mathbf o_1 - \mathbf o_2$, this gives

$$
t_1 = \frac{b\,(\mathbf d_2\cdot\mathbf w) - \mathbf d_1\cdot\mathbf w}{1 - b^2}, \qquad t_2 = \frac{(\mathbf d_2\cdot\mathbf w) - b\,(\mathbf d_1\cdot\mathbf w)}{1 - b^2}.
$$

Since $b = \cos\theta$, the denominator is $\sin^2\theta$. It approaches zero as the rays become parallel. For an error in the plane of the rays, one factor $\sin\theta$ cancels against the numerator, and the other remains as the $1/\sin\theta$ of the rule.

**To remember.** The formula has no solution for parallel rays. Test the denominator before the division, and reject pairs of views with a very small angle.

## 3. Wrong geometry and motion

**In short.** The recorded geometry is often wrong, because the table and the patient move between the two views. Some of these errors appear as a mismatch between the images and can be corrected with matched points. Others leave the two images in agreement and remain hidden. The heart also moves between the views, so both images have to show the same phase of the heartbeat.

The calculation of §2 assumed an offset of 1 mm. This section asks where such errors come from, which of them the images reveal, and how they are corrected. In the usual coronary examination the two views are taken one after the other, so that both the equipment and the heart can move in between.

### Sources of a wrong geometry

Lecture 1 lists what the header of an image does not say: where the patient lies, how the table was moved between the views, and how far the arm bends. For a reconstruction from two views, the movements between the views matter most, because the two images then no longer show the vessel in the same place. The table is often moved to keep the artery in the image, and breathing displaces the heart. One coronary study names breathing and an offset of the isocentre as the errors that it had to correct [Tu et al. 2011, ¶14].

A part of the problem can be avoided during the acquisition. The protocol of the study with 205 lesions asked for two views at least 30 degrees apart [Akrawi et al. 2025 (VERMONT), Appendix 10] and no movement of the table [Akrawi et al. 2025 (VERMONT), Appendix 10].

**To remember.** When a reconstruction is reported, look for how movements of the table and of the patient between the two views were prevented or corrected.

### Visible and practically invisible errors

The two sources and the vessel point span the epipolar plane. An error that moves a ray out of this plane separates the two rays, and the images then disagree. An error within the plane moves the crossing, but the rays still cross.

**Two movements of 5 mm.** Suppose that the narrowing moves by 5 mm between the two views. If it moves perpendicular to the plane of the sources, which for a C-arm without tilt is the direction of the rotation axis, its image lies 6.5 mm beside the epipolar line. This is a mismatch of 23 pixels and can hardly be missed. If it moves within the plane, at right angles to the second ray, the images agree. The estimated point is nevertheless wrong by 5.7 mm with the views of the example, and by 10 mm with views only 30 degrees apart.

> **Calculation.** A movement of 5 mm between the views: Perpendicular to the plane of the sources: the images disagree by 5 mm × 1.294 = 6.5 mm on the detector, or 6.47 ÷ 0.278 = 23 pixels; The midpoint lies halfway between the two positions, 2.5 mm from each; In the plane of the sources, at right angles to ray 2, 62 degrees: 5 ÷ sin 62° = 5.7 mm, and the images agree; 30 degrees: 5 ÷ sin 30° = 10 mm

For points outside the plane of the two sources, a sideways error is not perfectly hidden. In the example, an offset of 1 mm on the detector causes a mismatch of 0.039 mm for a point 50 mm above this plane. This is about one seventh of a pixel. Even with views at right angles it is only a quarter of a pixel. Such an error is therefore *practically invisible*: it exists in the numbers, but the uncertainty of the detected points is likely to cover it.

> **Calculation.** How visible a sideways offset is: Detector 2 shifted by 1 mm, point 50 mm above the plane of the sources; Mismatch on the detector, computed exactly: 0.039 mm at 62 degrees and 0.065 mm at 90 degrees; 0.039 ÷ 0.278 = 0.14 pixel, 0.065 ÷ 0.278 = 0.23 pixel

What a hidden error does to the shape depends on whether it is the same for all points. A constant offset shifts the whole vessel in depth and leaves its form nearly unchanged. In the example, a segment of 10 mm perpendicular to the plane is still 10.01 mm long. An error that differs from point to point distorts the vessel. If the error of a point changes by one pixel over a distance of 1 mm, the centreline there is tilted by about 14 degrees in depth. Uncertain detection has this effect, and so has a heart that deforms between the views.

> **Calculation.** A segment under a constant offset: Two points 10 mm apart perpendicular to the plane of the two sources, detector 2 shifted by 1 mm, views 62 degrees apart; Both estimates move by about 0.88 mm in the same direction; Their distance becomes 10.01 mm, a change of 0.1%

> **Calculation.** A centreline under an error of one pixel: Depth error of one point: 0.215 ÷ sin 62° = 0.24 mm; Over a distance of 1 mm this is a slope of 0.24, or arctan 0.24 = 14 degrees

**To remember.** A mismatch that is larger than the uncertainty of the detected points shows that the geometry, the match, or the shape is wrong. The absence of a mismatch does not prove that the reconstruction is right.

### Correction from matched points

If the recorded geometry is only approximately right, it can be improved with the images themselves. The operator marks a few points that can be identified with certainty in both views, usually branching points or the tip of the catheter. A program then adjusts the position of one view until the epipolar lines pass through the marked partners.

Two studies show how few points are used. In a study of 67 patients, one to three reference points were marked in both views [Tu et al. 2011, ¶14]. In its example the epipolar lines missed the reference points before the correction and passed through them afterwards [Tu et al. 2011, ¶15]. In a study on phantoms, three points, usually branching points, served to estimate the movement of the table by least squares [Solanki et al. 2021, Reconstructing 3D coronary anatomy from coronary angiography].

Other methods adjust the geometry and the shape of the vessel together. This uses more of the image, but it also adds unknowns to a problem that already has too many, and a review of the field doubts that it is realistic [Çimen et al. 2016, 4.1.2. Image Acquisition Geometry and Calibration].

A correction of this kind can remove only what the points reveal. The practically invisible errors remain, and a good fit to three points is weak evidence, because the adjustment was made for exactly these points.

**To remember.** Test a corrected geometry on matched points that were not used for the correction.

### Motion of the heart

In the example, the artery moves by several times the width of the narrowing with every heartbeat, and by several millimetres with breathing (see Lecture 1). Images are therefore selected at the same phase of the heartbeat with the electrocardiogram (ECG), which is called ECG gating. For 3D QCA, images from the end of diastole are common, shortly before the heart contracts. The question here is what remains after this selection, and what it does to the reconstruction.

Two differences remain even if the phases agree exactly. The heart need not have exactly the same shape at the same phase of two beats, and the electrocardiogram does not record breathing. In ten patients who breathed freely, the arteries moved towards the feet on breathing in, but the movement differs along the arteries and is more than a common shift [Shechter et al. 2006, IV. Discussion]. The remaining motion is thus partly a common shift, above all from breathing, and partly a deformation. The shift displaces the vessel, and the deformation distorts its centreline as described above. Of both, only the part across the epipolar plane is visible.

The correction with matched points can remove the visible part of the shift. It cannot undo a deformation, because it changes the position of a whole view and not the shape of the heart.

**To remember.** Two images from the same phase of the heartbeat can still differ by the breath. Check whether a study controlled both.

#### What matched points cannot determine (research level)

This part counts what a set of matched points can reveal about the geometry, and shows that one component always stays open. The position of the second view relative to the first has six unknowns, three for the rotation and three for the translation. A matched pair supplies four measured numbers, two in each image, and adds three unknowns, the position of the point. One condition remains for each pair: the two rays must lie in one plane with the line between the sources. If $\mathbf d_1$ and $\mathbf d_2$ are the directions of the two rays and $\mathbf t$ is the vector from one source to the other, the condition is

$$
\mathbf d_1 \cdot (\mathbf t \times \mathbf d_2) = 0 .
$$

The equation still holds if $\mathbf t$ is multiplied by any number. The length of $\mathbf t$, and with it the size of the reconstructed vessel, can therefore not be found from matched points. Five unknowns remain, which need at least five pairs.

If the angles are trusted and only a movement of the table is sought, three unknowns are left, the components of a shift. By the same argument, the component along the line between the sources stays undetermined, however many points are matched. Its effect is a change of size. In the example, a shift of 5 mm along this line changes all sizes by 0.6%, and the diameter of 3.0 mm by 0.02 mm. With views 30 degrees apart, the change of size doubles to 1.3%. The recorded distances, in particular the 765 mm, therefore fix the size.

> **Calculation.** A shift along the line between the sources: Distance of the sources at 62 degrees: 2 × 765 × sin 31° = 788 mm; A shift of 5 mm changes the size by 5 ÷ 788 = 0.6%, and 3.0 mm by 0.02 mm; At 30 degrees: 2 × 765 × sin 15° = 396 mm, and 5 ÷ 396 = 1.3%

**To remember.** The size of a vessel reconstructed from matched points rests on a recorded distance or on an object of known size, and not on the match.

## 4. False crossings

**In short.** If two vessels lie on the same epipolar line, their rays cross in four places, and only two of these are real. All four fit both images perfectly. More information is needed to select the right pair: the width of the vessels, their order and connection, the arrival of the contrast agent, or another view.

So far each point had one certain partner. A coronary tree has many branches, and an epipolar line usually meets several of them. The rays then cross in more places than there are vessels.

### Four crossings from two vessels

Let the narrowing lie at the isocentre, and let a side branch pass through the same epipolar plane 27 mm away. Each view shows two points on one epipolar line. If the points are paired correctly, the rays cross at the narrowing and at the side branch. If they are paired the other way round, the rays cross as well, in two places where there is no vessel.

These two places are false crossings, often called ghosts. The gap between the rays is zero for all four, so neither the mismatch of §1 nor the gap of §2 distinguishes them. Figure 2 shows the construction. With views at right angles the four points form nearly a rectangle. With a smaller angle the false crossings move away from the vessels. At 30 degrees they lie 32 and 36 mm from the nearest true point, still within the region of the heart.

**Figure 2.** Two vessels in one epipolar plane give two true and two false crossings. The filled points are the narrowing and a side branch, and the open circles are the false crossings. *Try:* change the angle between the views and follow the two false crossings. *Simplified:* one plane, two points without width, and exact rays. The positions are invented.

The number of false crossings grows quickly. Two vessels give 4 crossings, three give 9, and five give 25, of which only five are real. If the vessels are followed over many neighbouring epipolar planes, the false crossings join into false vessels. This is the usual situation in practice. A review of coronary methods notes that an epipolar line rarely gives only one candidate [Çimen et al. 2016, 4.2.2. Back-projection Based Methods].

> **Calculation.** Crossings on one epipolar line: Two vessels: 2 × 2 = 4 crossings, 2 of them true; Three vessels: 3 × 3 = 9 crossings, 3 of them true; Five vessels: 5 × 5 = 25 crossings, 5 of them true

**To remember.** A perfect crossing of two rays does not prove that the points belong together. Count the vessels on the epipolar line before trusting a match.

### Information that separates true from false

Since the positions in the two images cannot decide, other properties have to be compared.

- **Width.** The same vessel should have a similar width in both views after correction for magnification. In the example, the pair of a narrowing of 1.2 mm with a side branch of 2 mm can be rejected. Two branches of similar width cannot be separated in this way.
- **Order and connection.** Neighbouring points of a vessel have neighbouring partners. If the whole course of a branch is matched at once, a pairing that jumps between branches becomes improbable.
- **Contrast agent.** The contrast agent reaches a given point of a vessel at a certain time after the injection. In two views taken during the same injection, both points of a true pair fill at the same moment.
- **Another view.** A false crossing of two views usually projects beside every vessel in a third. A review states that, with much overlap or foreshortening, two images do not suffice to establish the matches [Çimen et al. 2016, 4.2.4. Multi-view Model-based Reconstruction].

How much such information helps was measured in a study of cerebral arteries, which hardly move. It reconstructed one synthetic case [Frisken et al. 2025, Synthetic DSA] from two views, and compared the result with the known centrelines by a score between 0 and 1 (clDice, see Lecture 3 §4). The conditions on width, arrival time, and flow velocity raised the score from 0.06 to 0.49 [Frisken et al. 2025, Synthetic DSA, ‘Table 2’], which is higher than the 0.38 reached with 16 views without them [Frisken et al. 2025, Synthetic DSA, ‘Table 1’]. The price was gaps in some vessels [Frisken et al. 2025, Synthetic DSA, ‘Table 1’]. The result is optimistic, since the authors chose the settings by the same score [Frisken et al. 2025, Reconstruction validation, ‘Synthetic DSA’], for all we can see on the same case, and worked with synthetic images, in which the properties of the vessels are known exactly. We found no comparable measurement for coronary arteries in the papers read.

**To remember.** Name the information that excludes false crossings in a method. If none is named, expect false or missing branches where vessels overlap.

## 5. Three-dimensional measurement in hospitals

**In short.** Programs that compute a coronary segment from two views have been compared with phantoms of known size and with catheters that image the artery from inside. On phantoms the spread of a diameter is about 0.1 mm. In the largest patient study the short diameter was on average about 0.15 mm smaller than in the catheter image, and the long diameter 0.3 to 0.4 mm. By our calculation from its published values, the differences of the short diameter at single positions spread by 0.3 to 0.4 mm around their mean. A single narrowest diameter from few views therefore remains uncertain.

The previous sections derived errors for ideal points. Measurements on phantoms and patients include everything else: blurred edges, the choice of the frame, the correction of the contour, and motion. We found four studies with diameters in millimetres in the papers read, two on phantoms and two on patients.

### From two images to a measurement

The programs differ in detail, but the published protocols follow the same steps.

1.  **Acquisition.** Two films are recorded, at least 25 to 30 degrees apart, if possible without overlap or strong foreshortening. In several of the studies read, a drug that widens the arteries was given before.
2.  **Choice of the frames.** From each film one frame near the end of diastole is taken, in which the vessel is filled with contrast agent. In the study with 205 lesions, a program proposed it from the ECG and the operator could change it [Akrawi et al. 2025 (VERMONT), Appendix 10].
3.  **Contour.** The edges of the lumen are detected automatically, and an operator corrects them where necessary. In the same study 8 to 10% of the contour was corrected on average [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data].
4.  **Match.** One or more points are marked in both images (§3), and the two centrelines are matched.
5.  **Model.** The centreline is triangulated, and round or elliptical cross-sections are placed along it.

The operator can influence the choice of the views, the frame, the contour, and the marked points. A published accuracy therefore describes a program together with its users.

**To remember.** Ask who chose the frames and corrected the contours, and whether a second person reached the same result.

### Results on phantoms

A phantom is an object of known size that is imaged in place of a patient. The reference is then exact, and nothing moves unless the experiment provides for it.

In one study, whose authors tested their own method, narrowings with diameters between 0.74 and 1.77 mm were made by hand in seven aluminium rods, and their diameters were measured with a caliper. The narrowest diameter computed from two views differed from the caliper by 0.05 mm on average [Solanki et al. 2021, Accuracy of the method in reconstructing minimal lumen diameter]. The table had been moved between the views as in a normal examination, but the motion of the heart and of breathing was missing, so the errors may be larger in patients [Solanki et al. 2021, Discussion]. The paper also reports an error of less than 1%. This number refers to the percentage by which the lumen is narrowed. As a share of the diameter itself, the error is about 4%. Every phantom was imaged three times [Solanki et al. 2021, Phantom arterial models], but the paper gives one value for each rod and does not say whether it is a mean. A single reconstruction may therefore spread more than these values suggest.

> **Calculation.** Two ways to state the same errors: Mean size of the seven errors: (0.01 + 0.07 + 0.05 + 0.07 + 0.05 + 0.02 + 0.08) ÷ 7 = 0.05 mm; As a share of each narrowest diameter, on average 4%; With signs, reconstruction minus caliper: mean +0.01 mm, standard deviation 0.06 mm

The other study used precisely manufactured phantoms of vessels with a side branch, and views at various angles. For the narrowest diameter it reports 0.013 ± 0.131 mm, as mean difference and standard deviation [Girasis et al. 2013 (abstract), ¶4]. Only its abstract was available, which does not state the number of phantoms.

These two numbers have different roles. The mean difference, also called the *bias*, states by how much the method errs on average. The standard deviation describes the *spread* of the single measurements around this mean. If the differences follow a normal distribution, 95% of them lie within 1.96 standard deviations of the mean, between the limits of agreement (see Lecture 3 §5). In this phantom the limits are −0.24 and +0.27 mm. The bias is practically zero, yet a single measurement can miss the narrowest diameter by more than 0.15 mm.

> **Calculation.** Limits in the phantom: 0.013 ± 1.96 × 0.131 = −0.24 to +0.27 mm

**To remember.** For a decision about one lesion, read the spread before the bias. Zero bias does not mean that a single measurement is exact.

### Results on patients

In patients the true diameter is unknown. The comparison is made with a catheter that is pushed into the artery and images the lumen from inside, either with sound (intravascular ultrasound, IVUS) or with light (optical coherence tomography, OCT).

The largest comparison that we read includes 74 patients from two hospitals [Tu et al. 2012, Study population], whose images were evaluated afterwards. Two views at least 25 degrees apart were reconstructed with a program whose maker employed several of the authors [Tu et al. 2012, Conflict of interest]. The authors compared the short and the long diameter of the cross-section at matched positions along the vessel, both normal and narrowed. An analyst who did not know the angiographic result measured the catheter images. Bifurcations were excluded [Tu et al. 2012, Frame selection and quantitative IVUS/OCT analysis], and positions with severe overlap were avoided.

- **Against ultrasound.** At 519 positions in 40 vessels [Tu et al. 2012, Results], the short diameter from angiography was smaller by 0.16 mm [Tu et al. 2012, Results] on average, and the long diameter by 0.39 mm [Tu et al. 2012, Results].
- **Against optical coherence tomography.** At 541 positions in 40 other vessels [Tu et al. 2012, Results], the short diameter was smaller by 0.14 mm [Tu et al. 2012, Results], and the long diameter by 0.30 mm [Tu et al. 2012, Results].

The difference of the long diameter is about twice as large. According to the authors, a part of it could come from catheters that lie obliquely in curved vessels, so that a round lumen appears oval [Tu et al. 2012, Discussions]. Another possible part follows from §2, since two views can misjudge an oval lumen.

The bias is only a part of the result. The text and the tables of the paper give no value for the spread at single positions, so we derived it from the published standard deviations and correlations. For the short diameter it is 0.39 mm against ultrasound and 0.31 mm against optical coherence tomography. At a single position the two methods can thus differ by half a millimetre or more in either direction. Averaging over the positions of one vessel, about 13 in number, reduces the spread but does not remove it. By our calculation from the published confidence intervals, which treats the 40 vessels of each group as independent, the mean differences of single vessels still spread by 0.25 mm against ultrasound and 0.16 mm against optical coherence tomography.

> **Calculation.** Spread at single positions, derived from the published values: Ultrasound: √(0.58² + 0.56² − 2 × 0.761 × 0.58 × 0.56) = 0.39 mm; Optical coherence tomography: √(0.65² + 0.61² − 2 × 0.880 × 0.65 × 0.61) = 0.31 mm; Check with the published confidence intervals: 0.41 and 0.30 mm; 95% limits: −0.16 ± 1.96 × 0.39 = −0.9 to +0.6 mm, and −0.14 ± 1.96 × 0.31 = −0.7 to +0.5 mm

> **Calculation.** Spread of the mean differences of single vessels, from the published confidence intervals: Assumed: 40 independent vessels in each group, although they came from 37 patients; Positions per vessel: 519 ÷ 40 = 13 and 541 ÷ 40 = 13.5; Ultrasound, interval 0.10 to 0.26 mm for 40 vessels: 0.08 ÷ 2.02 × √40 = 0.25 mm; Optical coherence tomography, interval 0.09 to 0.19 mm: 0.05 ÷ 2.02 × √40 = 0.16 mm

The second study shows what the third dimension improves. In 29 patients with 45 segments [Lee et al. 2012, Study population], the images came from a rotating C-arm. More than two images were therefore available, but the paper does not state how many the program used. Segments with unclear branching points, overlap, or severe calcification [Lee et al. 2012, Study population] were excluded, so the results do not cover these difficult cases. The length of a segment differed from ultrasound by 0.29 ± 1.06 mm [Lee et al. 2012, Vessel length measurement] with the 3D measurement, but by −1.78 ± 2.55 mm [Lee et al. 2012, Vessel length measurement] in a single projection, which foreshortens it. The mean difference of the diameter hardly changed, although its spread became smaller: −0.56 ± 0.52 mm in 3D [Lee et al. 2012, Vessel length measurement] against −0.64 ± 0.69 mm in 2D [Lee et al. 2012, Vessel length measurement]. The diameter was measured at the start of the segment and not at a narrowing. This agrees with §2: the third dimension corrects a length, while a diameter depends on the edges. Figure 3 compares the results on phantoms and on patients.

**Figure 3.** On phantoms the diameters spread by about 0.1 mm, and in patients the single differences from a catheter measurement are several times larger. The dot marks the mean, and the bar contains 95% of the differences if they are normally distributed. The grey band marks ±0.15 mm, the error that matters in the example. *Simplified:* for the 74 patients only the short diameter is shown. Their bars and those of the aluminium rods are derived by us from published values. The studies differ in vessels, programs, and measured diameters, so the figure is not a ranking.

The spread in patients does not belong to angiography alone. It also contains the errors of the catheter image and of matching the positions along the vessel. In the comparison with optical coherence tomography, two further differences are added: the catheter images could come from any phase of the heartbeat [Tu et al. 2012, Discussions], and the drug that widens the artery was not always given before both examinations [Tu et al. 2012, Limitations]. For ultrasound the authors name as a possible cause breathing during the slow movement of the catheter [Tu et al. 2012, Discussions], which could disturb the match of the positions. Neither catheter method is a true reference. The authors note that both measured a larger lumen than microscopy of the tissue in earlier studies [Tu et al. 2012, Discussions].

**To remember.** Expect a larger gain from the third dimension for lengths than for diameters, because foreshortening affects only the length. In the patients studied, single diameters differed from catheter measurements by several tenths of a millimetre.

### Consequences for the example

In the example, a narrowest diameter that is 0.15 mm too large moves the calculated FFR across the threshold. Suppose that a program measures 1.2 mm. A known bias could be corrected: with the values above, the diameter seen by a catheter would be about 1.34 to 1.36 mm. The derived spread of 0.3 to 0.4 mm cannot be corrected, and it is two to three times the error that matters.

> **Calculation.** What a correction would do: Correcting the mean difference changes 1.2 mm to 1.2 + 0.14 = 1.34 mm or 1.2 + 0.16 = 1.36 mm; The spread of 0.3 to 0.4 mm remains, 2.1 to 2.6 times 0.15 mm

Whether these studies describe the narrowing well is uncertain. Most of their positions lie in wider parts of the vessel, and in the larger study the difference of the long diameter was greater in larger vessels [Tu et al. 2012, Results]. A mean difference over all positions may therefore not hold for a narrow lumen. No study in the papers read compares the narrowest diameter of real lesions with a catheter image. Solanki et al. cite a comparison with optical coherence tomography, for vessels with diameters of 0.72 to 1.03 mm and with an average error of 0.29 mm [Solanki et al. 2021, Discussion]. They state neither the number of vessels nor whether these belonged to patients, and we have not read the study itself.

A pair of views can therefore support a diameter only under conditions, and each of them can be checked: a sufficient angle, both edges visible in both views, no overlap at the narrowing, frames of the same phase, a match tested on independent points, and a spread that is small compared with the error the decision tolerates. If the last condition fails, a third view may help. In one of the phantom studies it brought the observers closer together, whereas the spread against the true size did not fall significantly. Otherwise the decision needs another measurement, for example with a pressure wire. How an error of the diameter continues into the FFR is the subject of Lecture 9 §2.

**To remember.** Compare the spread of a method with the error that the decision tolerates. An agreement of the means over many patients does not make a single value reliable.

The four studies side by side

| Study                         | Object                                       | Views                 | Comparator        | Measured                             | Mean difference ± standard deviation     |
|:------------------------------|:---------------------------------------------|:----------------------|:------------------|:-------------------------------------|:-----------------------------------------|
| Solanki et al. 2021           | 7 aluminium narrowings                       | 2, at least 30° apart | caliper           | narrowest diameter                   | +0.01 ± 0.06 mm (ours, from its Table 1) |
| Girasis et al. 2013, abstract | phantoms of vessels with a side branch       | 2, various angles     | manufactured size | narrowest diameter                   | 0.013 ± 0.131 mm                         |
| Tu et al. 2012                | 37 patients, 40 vessels, 519 positions       | 2, at least 25° apart | IVUS              | short diameter                       | −0.16 ± 0.39 mm (spread ours)            |
| Tu et al. 2012                | 37 other patients, 40 vessels, 541 positions | 2, at least 25° apart | OCT               | short diameter                       | −0.14 ± 0.31 mm (spread ours)            |
| Lee et al. 2012               | 29 patients, 45 segments                     | rotation              | IVUS              | diameter at the start of the segment | −0.56 ± 0.52 mm                          |

The difference is always angiography minus comparator. In the study of Solanki et al., 45 reconstructions of printed coronary models were also compared as whole surfaces, with a distance of 0.65 ± 0.30 mm [Solanki et al. 2021, Accuracy of the method in reconstructing luminal surface topography]. The paper calls it the Hausdorff distance, but the value agrees with the mean of the root mean squares in its Table 2, and not with the largest distances. The comparison of a file with itself already gave 0.28 mm [Solanki et al. 2021, Best achieveable accuracy] because the surface was sampled.

In the phantom study of Girasis et al., the variability between observers was 0.141 mm, and 0.101 mm after a third view was added [Girasis et al. 2013 (abstract), ¶4]. The spread against the true size fell from 0.131 to 0.109 mm, which was not statistically significant [Girasis et al. 2013 (abstract), ¶4], and measurements of length became less exact [Girasis et al. 2013 (abstract), ¶4].

For the long diameter in the study of Tu et al., the mean differences are −0.39 mm (IVUS) and −0.30 mm (OCT).

**To remember.** Compare the object, the comparator, and the place of the measurement before comparing two numbers from different studies.

## 6. Back projection and iteration

**In short.** Back projection can be applied to whole images instead of single points. The values of all images are smeared back along their rays and added. With few views this leaves streaks, which arise for the same reason as false crossings. Iteration compares the projections of the current volume with the measured images and sends the difference back. It improves the agreement with the data, but it stops at the first volume that fits, which need not be the right one.

Matching needs points that can be recognised, and overlap makes this difficult. Another approach avoids the match. It divides the space into small cells, called voxels, and searches for the attenuation in each of them.

### From points to whole images

A pixel of an ideal X-ray image, after the logarithm, holds the sum of the attenuation along its ray (see Lecture 1). To back-project the image, the value of each pixel is distributed over the voxels on its ray. If this is done for all views, a voxel in the vessel receives high values from every view, and a voxel elsewhere usually receives a high value from only some of them.

With two views the difficulty of §4 returns. The rays of a vessel in the first view cross those of another vessel in the second, and the voxels at this crossing receive high values from both views. With more views a true vessel stands out more clearly, because all rays agree there. The single rays remain visible around it as *streaks*. A streak is thus the volume counterpart of an unmatched ray, and a false crossing is a place where two streaks meet.

**To remember.** Back projection marks where structures could be. Only agreement between many views shows where they are.

### An example with four pixels

A very small image shows what such a method can and cannot find. Let it have two by two pixels. Two of them, on one diagonal, contain contrast agent (value 1), and the other two are empty (value 0). These are two vessels, seen in cross-section. The first view measures the sum of each row and the second the sum of each column, so all four measured sums are 1.

Back projection of the first view spreads each sum evenly over its row, and every pixel receives 0.5. The columns of this result also have the sum 1, exactly as measured. All data are explained, and there is nothing left to correct. The result is a uniform grey, although the true image has two bright and two empty pixels. The opposite image, with the vessels on the other diagonal, fits just as well. This opposite image consists of the two false crossings of §4.

> **Calculation.** Back projection on four pixels: Rows: each measured sum 1 is spread over 2 pixels, 1 ÷ 2 = 0.5 each; Columns of this result: 0.5 + 0.5 = 1, as measured, so nothing is corrected

Now add a third view along the true diagonal. It measures 2 on the diagonal that holds the vessels, and 0 at each of the two other corners. The grey image predicts 1, 0.5, and 0.5. If each difference is spread over the pixels of its ray, the correct image results in one step. One suitable measurement achieved what no further processing of the first two could.

> **Calculation.** The third view: Diagonal: measured 2, predicted 0.5 + 0.5 = 1, difference 1, spread over 2 pixels: 0.5 + 0.5 = 1; Each corner: measured 0, predicted 0.5, difference −0.5: 0.5 − 0.5 = 0

**To remember.** An image can explain all measurements and still be wrong in every pixel. If a further step of a method changes nothing, this shows agreement with the data and not with the truth.

### Filtered back projection

Simple back projection blurs the image, since each point adds its value along whole rays. *Filtered back projection* (FBP) corrects this. Before the smearing, each projection is filtered so that sharp changes are emphasised, and slow ones are weakened. With many views from all directions the unwanted contributions then cancel. The version for the diverging rays of a flat detector is named FDK, after its authors Feldkamp, Davis, and Kress. It is fast and in wide use, but it performs poorly if the data are not close to ideal [Biguri et al. 2016, 1. Introduction].

With few views the contributions do not cancel, and strong streaks remain. The formula weights each view as if it stood for all directions around it, which is far from true if these are many. Such methods can make unrealistic assumptions about missing data without stating them [Sidky and Pan 2008, 1. Introduction].

**To remember.** Filtered back projection needs many views from a wide range of directions. With a few views, streaks are to be expected and are not a fault of the program.

### Correction by iteration

Iterative methods start from a first volume, often an empty one, and repeat four steps.

1.  **Project.** Compute the images that the current volume would produce.
2.  **Compare.** Subtract them from the measured images.
3.  **Back-project.** Distribute each difference over the voxels on its ray, in proportion to the length of the ray in each voxel.
4.  **Correct.** Add the result to the volume, multiplied by a step size, and begin again.

The family of these methods is known as *algebraic reconstruction*. Its members differ mainly in how many views are used before the volume is corrected [Biguri et al. 2016, 2.4. Algorithms]: SIRT uses all of them, and SART, the simultaneous algebraic reconstruction technique, one view at a time. In symbols, let $\mathbf x$ be the vector of voxel values, $\mathbf p$ the vector of measured sums, and $A$ the matrix with the length of every ray in every voxel. One correction is

$$
\mathbf x_{\text{new}} = \mathbf x + \lambda\, V A^{\mathsf T} W\,(\mathbf p - A\mathbf x).
$$

Here $\lambda$ is the step size, $A^{\mathsf T}$ the back projection, and $V$ and $W$ are weights that account for the lengths of the rays. Without the weights, this is gradient descent on the squared difference between predicted and measured images. The methods of Lectures 5 and 6, which are fitted to a single patient, follow the same loop with another description of the volume.

Iteration uses the data better than one filtered back projection, and it does not assume anything about directions that were not measured. It does not add information about them either. Where the data leave a choice, the result depends on the first volume, as in the example with four pixels.

For noisy images there is a second limit. Late iterations increasingly fit the noise, so it can be better to stop before the data are explained as closely as possible.

**To remember.** Iteration makes a volume agree with the measured images. What the images do not determine is decided by the first volume and by the moment at which the iteration stops.

Why coronary arteries need more than two views for this approach

Tomographic methods for coronary arteries assume a calibrated system and need more images over a wider range of angles [Çimen et al. 2016, 4.3. Tomographic Reconstruction] than methods based on centrelines. They are therefore used with a C-arm that rotates around the patient during one injection. The heart beats during this rotation, so only images from a part of the heartbeat fit together, and the number of usable views falls again.

One remedy estimates the motion that remains within the chosen part and corrects it during back projection. In six clinical datasets this reduced the artefacts of motion by 13 ± 6% and improved the sharpness of the vessels by 25 ± 12% [Schwemmer et al. 2013 (abstract), Abstract]. Only the abstract was available.

**To remember.** For a rotational run, ask how many images remain after gating, not how many were taken.

## 7. Preferences

**In short.** Since many volumes fit a few views, a method has to prefer some of them. It combines a data term, which measures the disagreement with the images, with a preference, which measures how unusual the volume is. A classical preference favours volumes with few edges. It suppresses noise and streaks well, but it cannot supply a measurement that is missing.

In the example with four pixels the starting image decided the result, without anyone having chosen it deliberately. A better way is to state openly which volume is wanted among all that fit.

### Data term and preference

Two demands are combined. The data term measures how far the projections of a volume are from the measured images. The *preference*, also called regulariser or prior, assigns a small value to volumes that look plausible. One way to combine them is to search for the most plausible volume that agrees with the data within a tolerance:

$$
\min_{\mathbf x}\; R(\mathbf x) \quad \text{such that} \quad \lVert A\mathbf x - \mathbf p\rVert \le \epsilon .
$$

$R$ is the preference, and $\epsilon$ is the permitted disagreement. The tolerance is not only for noise. It has to cover every inconsistency between model and data, including scatter and a simplified model [Sidky and Pan 2008, 2.2. Formulation of the optimization problem and constraints on the solution], and an error of the geometry belongs to it as well. Another common form minimises the sum of the data term and the preference, with a factor that sets the balance.

The best-known preference in tomography is total variation (TV). It adds up the sizes of the differences between neighbouring voxels, without their signs, over the whole volume. The sum is small if the volume consists of a few uniform regions with short borders, and it grows with noise and streaks, which add many small differences. A lumen filled with contrast agent before an even background fits this description roughly.

The preference can also be a reference image of the same patient. One method first reconstructed an average image from all views of a time series, and then allowed each moment only few differences from it. It was tested on the images of one pig in a CT scanner [Chen et al. 2008, Abstract], which is far from two views of a beating coronary artery. Lecture 7 §7 returns to such references.

**To remember.** For every reconstruction method, ask what its data term compares and what its preference favours. Where the data are silent, the preference alone determines the result.

### An experiment with six discs

The effect of both terms can be tried on a simulated slice. It has 40 by 40 pixels and shows six bright discs, the cross-sections of vessels, on an empty background. Its projections are computed with parallel rays from views spread evenly over 180 degrees, and the slice is then reconstructed in three ways: by filtered back projection, by iteration, and by iteration with a preference for few edges. Both iterations run for 50 rounds. The error is the root mean square difference from the true slice (RMSE), where a vessel has the value 1. The noise is given relative to the largest measured sum.

| Views | Noise | Filtered back projection | Iteration | Iteration with preference |
|------:|------:|-------------------------:|----------:|--------------------------:|
|     4 |  none |                    0.363 |     0.110 |                     0.101 |
|     8 |  none |                    0.167 |     0.039 |                     0.029 |
|    20 |  none |                    0.068 |     0.013 |                     0.009 |
|     4 |   10% |                    0.643 |     0.245 |                     0.181 |
|     8 |   10% |                    0.426 |     0.239 |                     0.159 |
|    20 |   10% |                    0.272 |     0.214 |                     0.129 |

The table and Figure 4 show three effects. Without noise, iteration removes most of the error of filtered back projection, and the preference adds less: with eight views the error falls from 0.039 to 0.029. With noise of 10%, the preference becomes more important, and the error falls from 0.239 to 0.159, by a third. The third effect concerns the number of views. With noise, additional views lower the error of the iteration only slowly, from 0.245 with four views to 0.214 with 20. Each row rests on a single random draw of the noise, so small differences between rows mean little.

> **Calculation.** Gain from the preference: 8 views without noise: 0.039 to 0.029, or 26% less; 8 views with 10% noise: 0.239 to 0.159, or 33% less

**Figure 4.** Iteration removes most streaks, and a preference for few edges lowers the remaining error, above all when there is noise. The grey images show the true slice and the three reconstructions, and the coloured ones the size of their errors. *Try:* choose eight views and raise the noise from 0 to 10%. *Simplified:* a slice of 40 by 40 pixels with parallel rays over 180 degrees, with one fixed random draw of the noise. The object consists of uniform discs, which is exactly what this preference favours, so its advantage is probably larger than for real vessels.

**To remember.** A preference helps most when the data are noisy and the object really has the preferred property. Before trusting an improvement, check whether the test object was made of what the method prefers.

### What a preference cannot decide

Return to the four pixels. The two diagonal images and the uniform grey all fit the two views. A preference for few edges selects the grey, because it has no edges at all, and this is again the wrong answer. A preference for images with values of only 0 or 1 rejects the grey, but cannot choose between the two diagonals. Only a statement about this particular object, such as a third view or the known position of a vessel, can do this.

The same holds for the narrowing. If both views show a width of 1.2 mm, a preference for round cross-sections selects a round lumen. If the lumen is oval and looks equally wide in both views, the images do not contradict this choice. The reconstruction looks smooth and plausible, and its area is wrong.

The trained methods of Lectures 4 and 7 replace the simple rule by a preference taken from examples. A network that has seen many coronary trees knows more about them than the rule of few edges, so it can select better. The logic stays the same: where the images are silent, the result shows what is usual among the examples and not what was measured in this patient. A narrowing is by nature a deviation from the usual.

**To remember.** A preference selects among the volumes that fit the data, and does not measure anything. For each part of a reconstruction, ask whether the images or the preference determined it.

#### Optimality and matched back projection (research level)

This part adds three tests for readers who run such an iteration. They show whether a solution of the problem above has been reached, whether the back projection is the right one, and when to stop.

**Optimality.** At a solution with $\lVert A\mathbf x-\mathbf p\rVert=\epsilon$, no small change can lower $R$ without raising the disagreement. The two gradients must therefore point in opposite directions [Sidky and Pan 2008, 2.3. Algorithm selection and necessary conditions for the image solution]. With $\mathbf d_{R}=\nabla R$ and $\mathbf d_{\text{data}}=\nabla\lVert A\mathbf x-\mathbf p\rVert^2$, this means that the cosine of the angle between them,

$$
c = \frac{\mathbf d_{R}\cdot\mathbf d_{\text{data}}}{\lVert\mathbf d_{R}\rVert\,\lVert\mathbf d_{\text{data}}\rVert},
$$

is −1. Voxels that a condition such as non-negative values holds at its limit are left out of both vectors. In practice the value −1 is hard to reach, and one group reports that the image often changes only imperceptibly below −0.5 [Sidky and Pan 2008, 2.3. Algorithm selection and necessary conditions for the image solution] in its simulations of cone-beam CT.

**Matched operators.** In the formula of the correction step, $A^{\mathsf T}$ is the transpose of the $A$ that computed the projections. Fast programs often calculate the two in different ways, for example with different interpolation, and the back projection is then called *unmatched*. This is harmless for many methods, but crucial for Krylov subspace methods [Biguri et al. 2016, 2.3. Toolbox structure, ‘2.3.1. Projection and back projection’] such as conjugate gradients, which rely on the exact transpose. The test uses random vectors $\mathbf u$ and $\mathbf v$. If the operators match, $(A\mathbf u)\cdot\mathbf v$ and $\mathbf u\cdot(A^{\mathsf T}\mathbf v)$ are equal up to rounding.

**Stopping.** An iteration without a preference should end when the disagreement with the data has fallen to the level that noise and model errors explain, the $\epsilon$ above. Beyond this point it fits errors. If each of $m$ measured sums has independent noise with the standard deviation $\sigma$, the expected level is $\epsilon\approx\sigma\sqrt m$. Errors of the geometry raise this level, and they have to be estimated separately, for example from the mismatch of points that were not used for the correction (§3).

**To remember.** If an iteration does not converge, test whether projection and back projection match before changing the step size. Stop when the disagreement with the data has reached the level of its known errors.

## 8. Summary

**In short.** Two views determine a position if the match is right and the geometry is correct. They do not determine the match, the shape of the cross-section, or everything about the geometry. In patients, diameters at single positions differed from catheter measurements by several tenths of a millimetre, so a single narrowest diameter from few views remains uncertain. A preference selects one of the possible volumes and leaves the missing information missing.

- **Matching.** The partner of a point lies on the epipolar line in the other image. The distance from this line tests the geometry, the motion, and the detection together.
- **Depth.** An error on the detector is divided by the magnification and by the sine of the angle between the views. For 1 mm this gives 0.77 mm at 90 degrees and 1.55 mm at 30 degrees.
- **Diameter.** The width comes from the edges in the images and hardly depends on the depth. The shape of the cross-section is an assumption, and a small angle between the views makes this assumption riskier.
- **Geometry and motion.** Tables and patients move between the views. An error across the plane of the sources is visible as a mismatch, but one within this plane is practically invisible. Matched points correct what they reveal, and never the overall size.
- **False crossings.** Several vessels on one epipolar line produce crossings that fit both images perfectly. Widths, connections, contrast arrival, or a further view are needed to reject them.
- **Accuracy.** On phantoms the spread of a diameter was 0.06 and 0.13 mm. In 74 patients it was 0.3 to 0.4 mm for the short diameter at single positions, as we derived from the published values. This is two to three times the error that matters in the example.
- **Volumes.** Back projection and iteration need no match, but they need more views. Agreement with all images does not show that a volume is right.
- **Preferences.** A preference removes noise and streaks if the object has the preferred property. It cannot replace a measurement.

A single question applies to every reconstruction, whether classical or learned: which parts of the result were determined by the images, and which were filled in?

## 9. Open questions

- **How large is the spread at the narrowest diameter of real lesions?** The patient studies in the papers read compare positions along the whole vessel or its start. A decision depends on the narrowest place, where the lumen is only a few pixels wide.
- **How much do errors within the plane of the sources matter in practice?** They are practically invisible in two views, so a study on patients cannot see them without a third view or another reference. We found no measurement of their size.
- **Which information removes false crossings in coronary arteries?** The effect of widths and arrival times was measured on one synthetic case of cerebral arteries. Coronary arteries move, and their contrast agent arrives within a few heartbeats.
- **When does a preference learned from examples hide a lesion?** A rule such as few edges fails in a way that can be predicted. A learned preference may complete a vessel plausibly where the images are silent. Lecture 7 §7 returns to this question.

## 10. Check yourself

**Explain**

1.  Two vessels lie on one epipolar line. Why do both images agree perfectly with a pair of false crossings?
2.  What is the difference between a data term and a preference? Which of them decides where no ray distinguishes two volumes?
3.  A phantom study reports 0.01 ± 0.13 mm for a diameter. What do the two numbers mean, and which is more important for a single patient?

**Estimate**

4.  A point near the isocentre is detected with an error of one pixel, which is 0.278 mm on the detector. The magnification is 1.29. How large is the depth error with views 20 degrees apart, and which angle keeps it below 0.4 mm?
5.  Four vessels cross one epipolar line in both views. How many crossings arise, and how many are false?

**Diagnose**

6.  In a pair of views, three branching points lie 20 pixels beside their epipolar lines, all on the same side. What could have happened, and what do you do before reconstructing?
7.  All branching points lie within one or two pixels of their epipolar lines, but the reconstructed vessel is displaced by about 10 mm from its position in a CT image. Which error fits both observations?

**Decide**

8.  For the narrowing of the example, two views are available, 28 degrees apart. The edges are sharp in both, and another vessel crosses close to the narrowing in one of them. Would you report a narrowest diameter?
9.  A new method reconstructs vessels from four views with a much smaller error than filtered back projection. It was tested on smooth simulated vessels. Which two comparisons do you ask for?
10. In two views taken one after the other, two branches of the same width cross the same epipolar line. Which information can still separate the true pairs from the false ones, and which cannot?

**For the Research depth**

11. The table was moved between the views, and the shift was estimated from eight matched points. The epipolar lines pass through all of them. Why can the vessel still have the wrong size, and by how much for an error of 5 mm along the line between the sources in the example?
12. The disagreement with the data falls at first and then begins to rise again, although the step size is small. What do you test first?

Answers

1.  Each false crossing lies on one measured ray of either view, so its projections coincide with measured points. The images contain no other information about the position (§4).
2.  The data term measures the disagreement with the images. The preference rates volumes without reference to the images. Where no ray distinguishes two volumes, the preference decides, or the first volume if there is no preference (§6, §7).
3.  The first is the bias, the mean difference. The second is the spread, the standard deviation of single differences. For one patient the spread is more important, because the errors of many patients do not cancel in a single measurement (§5).
4.  At the isocentre the error is 0.278 ÷ 1.294 = 0.215 mm, and the depth error is 0.215 ÷ sin 20° = 0.63 mm. The error stays below 0.4 mm if the sine exceeds 0.215 ÷ 0.4 = 0.54, which holds between about 33 and 147 degrees (§2).
5.  4 × 4 = 16 crossings. Four are true and 12 are false (§4).
6.  A common offset across the epipolar lines fits a movement of the table or of the patient between the views. A different phase of the heartbeat is possible as well, but would usually displace the points differently. Check the phase of both frames, correct the geometry with some of the points, and test it on the others (§3).
7.  An error within the plane of the sources, for example a sideways movement between the views. It leaves the images in almost perfect agreement and shifts all points in depth by nearly the same amount (§3). An error in the alignment of the CT image is possible too.
8.  With reservations at most. The angle costs little for the diameter as such, but both views see nearly the same side, so an oval lumen would be missed. The crossing vessel can disturb an edge. A third view, at a larger angle and without overlap, is the better choice. If it cannot be obtained, state the uncertainty (§2, §5).
9.  A comparison with iteration and a simple preference, since filtered back projection is a weak reference with four views. And a test on objects that do not have the preferred property, such as narrowings with irregular edges (§7).
10. A third view can, and so can the connection of each branch with the rest of the tree. The width cannot, because it is the same. The arrival of the contrast agent is of limited use here, since the two views were taken during different injections (§4).
11. A shift along the line between the sources leaves every pair of rays in one plane, so matched points do not show it. The sources are 788 mm apart, and 5 mm change all sizes by 0.6% (§3).
12. Whether the back projection is the transpose of the projection, with two random vectors (§7).

## 11. Limits of the evidence

**In short.** The geometry in this lecture is calculated and can be checked. The evidence on patients is thin: two studies with 103 patients together, both compared with catheter images that are not exact themselves. Results on the phantoms do not include the motion of the heart.

The rules on matching, depth error, false crossings, and the four pixels follow from geometry and arithmetic. We calculated them for the invented narrowing and for ideal points, and they do not depend on a study. Four limitations concern the rest.

- **Few patients.** The two studies on diameters include 74 and 29 patients. The spread for the first is derived by us from published standard deviations and correlations. It agrees with the published confidence intervals, which were calculated as if all positions were independent.
- **Interests and imperfect references.** Several authors of the larger study worked for the maker of the program that was tested. Neither catheter method gives the true size, so a part of the differences belongs to them.
- **Phantoms do not move.** They show the error of the program and of the images under favourable conditions.
- **Abstracts only.** For the range of 35 to 145 degrees, the phantoms with a side branch, and the correction of motion in six datasets, only the abstracts were available. Their methods could not be checked.

The experiment with the discs is a small simulation. The descriptions of the methods without a numbered note are common knowledge of the field or our own summary.

**To remember.** Trust the geometry of this lecture as a calculation, and treat its accuracies in patients as results of two small studies.

Table of evidence

| Result                                                                         | Source                           | Kind of evidence            | Cases                                                       | Checked against               |
|:-------------------------------------------------------------------------------|:---------------------------------|:----------------------------|:------------------------------------------------------------|:------------------------------|
| Depth error, invisible errors, false crossings, four pixels                    | our calculations                 | geometry                    | invented points                                             | direct calculation            |
| Range of 35 to 145 degrees, centreline error below 0.8 mm                      | Movassaghi et al. 2004, abstract | phantom and coronary images | not stated                                                  | predefined reference          |
| Correction of the table movement with three points, narrowest diameter 0.05 mm | Solanki et al. 2021              | phantoms                    | 7 rods, 15 branches of six models printed from patient data | caliper, printed files        |
| Narrowest diameter 0.013 ± 0.131 mm, effect of a third view                    | Girasis et al. 2013, abstract    | phantoms                    | not stated                                                  | manufactured size             |
| Correction of the geometry with one to three points                            | Tu et al. 2011                   | patients, one example shown | 67                                                          | epipolar lines                |
| Short and long diameter against IVUS and OCT, spread derived by us             | Tu et al. 2012                   | patients, retrospective     | 74                                                          | catheter images               |
| Length and diameter against IVUS                                               | Lee et al. 2012                  | patients, rotational run    | 29, with 45 segments                                        | catheter images               |
| Real size of lesions, protocol, contour correction                             | Akrawi et al. 2025 (VERMONT)     | patients                    | 205 lesions                                                 | no reference for the size     |
| Breathing moves the arteries by more than a common shift                       | Shechter et al. 2006             | patients                    | 10                                                          | none                          |
| Conditions against false crossings                                             | Frisken et al. 2025              | simulation, cerebral        | 1                                                           | known centrelines             |
| Residual motion correction                                                     | Schwemmer et al. 2013, abstract  | rotational runs of patients | 6                                                           | first reconstruction          |
| Reference image as a preference                                                | Chen et al. 2008                 | animal, CT scanner          | 1                                                           | reconstruction with all views |
| Comparison of three reconstructions                                            | our simulation                   | six discs, 40 by 40 pixels  | 1                                                           | known slice                   |

## Further reading

- Çimen et al. (2016): a review of methods that reconstruct coronary arteries from X-ray images, from matching to tomography (Çimen et al. 2016).
- Tu et al. (2012): 3D QCA against ultrasound and optical coherence tomography at more than 1,000 positions in 74 patients (Tu et al. 2012).
- Solanki et al. (2021): a reconstruction from two views, tested on phantoms, with a clear description of the correction for table movement (Solanki et al. 2021).
- Sidky and Pan (2008): how to minimise total variation under a limit on the disagreement with the data, and how to test the result (Sidky and Pan 2008).
- Biguri et al. (2016): the TIGRE toolbox, open software with most of the iterative methods of §6 and §7 (Biguri et al. 2016).

## References

- Akrawi et al. 2025 (VERMONT). VERMONT: Vessel Fractional Flow Reserve (vFFR) Assessment of Stenosis Severity: A Prospective Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC12679524/
- Biguri et al. 2016. TIGRE: a MATLAB-GPU toolbox for CBCT image reconstruction. https://doi.org/10.1088/2057-1976/2/5/055010
- Chen et al. 2008. Prior image constrained compressed sensing (PICCS): A method to accurately reconstruct dynamic CT images from highly undersampled projection data sets. https://pmc.ncbi.nlm.nih.gov/articles/PMC2655145/
- Frisken et al. 2025. Spatiotemporally Constrained 3D Reconstruction from Biplanar Digital Subtraction Angiography. https://pmc.ncbi.nlm.nih.gov/articles/PMC12350070/
- Girasis et al. 2013 (abstract). Advanced three-dimensional quantitative coronary angiographic assessment of bifurcation lesions: methodology and phantom validation. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/23680960?resultType=core&format=json
- Lee et al. 2012. Assessment of three dimensional quantitative coronary analysis by using rotational angiography for measurement of vessel length and diameter. https://link.springer.com/article/10.1007/s10554-011-9993-0
- Movassaghi et al. 2004 (abstract). A quantitative analysis of 3-D coronary modeling from two or more projection images.. https://read.qxmd.com/read/15575409/a-quantitative-analysis-of-3-d-coronary-modeling-from-two-or-more-projection-images
- Schwemmer et al. 2013 (abstract). Residual motion compensation in ECG-gated interventional cardiac vasculature reconstruction. https://doi.org/10.1088/0031-9155/58/11/3717
- Shechter et al. 2006. Displacement and Velocity of the Coronary Arteries: Cardiac and Respiratory Motion. https://pmc.ncbi.nlm.nih.gov/articles/PMC2396264/
- Sidky and Pan 2008. Image reconstruction in circular cone-beam computed tomography by constrained, total-variation minimization. https://pmc.ncbi.nlm.nih.gov/articles/PMC2630711/
- Solanki et al. 2021. The importance of three dimensional coronary artery reconstruction accuracy when computing virtual fractional flow reserve from invasive angiography. https://www.nature.com/articles/s41598-021-99065-7
- Tu et al. 2011. In vivo assessment of optimal viewing angles from X-ray coronary angiography. https://eurointervention.pcronline.com/article/in-vivo-assessment-of-optimal-viewing-angles-from-x-ray-coronary-angiography
- Tu et al. 2012. In vivo comparison of arterial lumen dimensions assessed by co-registered three-dimensional (3D) quantitative coronary angiography, intravascular ultrasound and optical coherence tomography. https://pmc.ncbi.nlm.nih.gov/articles/PMC3463784/
- Çimen et al. 2016. Reconstruction of coronary arteries from X-ray angiography: A review. https://eprints.whiterose.ac.uk/id/eprint/100016/1/MEDIMA1082.pdf
