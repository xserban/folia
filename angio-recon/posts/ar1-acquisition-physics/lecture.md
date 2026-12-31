# Projection geometry and missing information

Source: https://xserban.github.io/folia/angio-recon/posts/ar1-acquisition-physics/ · Version 0.17 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Wang et al. 2024 (DeepCA), Table 3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what an X-ray angiogram of a coronary artery measures, and what two such images leave open about the shape of the artery. The lecture opens the series and assumes no other. It explains the medical terms that it uses.*

## Introduction

An X-ray angiogram shows an artery that has been filled with a contrast agent. The X-rays start from a small source, pass through the patient, and reach a flat detector, and each pixel of the detector records how strongly the beam was weakened on its way. A pixel therefore holds one number for a whole straight path through the body. It does not record at which depth along this path the artery lies, or whether one artery or two were crossed. A cardiologist reads the images in spite of this loss, and so does every method that reconstructs the three-dimensional shape of an artery from them.

This series asks how much of the three-dimensional shape of a coronary artery can be recovered from two or a few such images, what fills in the rest, and when the result is good enough for a decision about the patient. The first lecture treats the measurement itself. It explains what one image contains, how the position of the X-ray machine is turned into a camera matrix, which physical effects disturb the image, and how much of the shape two views leave undetermined. All later lectures use these results, because every reconstruction method has to replace what the measurement does not contain.

**Running example.** The series follows one narrowing of a coronary artery, which is invented. It lies in the left anterior descending artery, which supplies the front of the heart. The open channel of the artery is 3.0 mm wide and narrows to 1.2 mm over a length of 10 mm. It is seen in two views taken one after the other, in directions that are 62 degrees apart. For the X-ray machine we assume 765 mm from the source to the centre of rotation, 990 mm from the source to the detector, and detector pixels of 0.278 mm. These are the midpoints of the ranges that one reconstruction study used for the first of two views when it simulated coronary angiography [Wang et al. 2024 (DeepCA), Table 3], and they describe no particular machine.

**Outline.** The background section introduces the names of the arteries, the pinhole camera, and linear systems that lose information. §1 explains what a coronary angiogram is for and why an error of 0.15 mm matters. §2 describes the three distortions of a single view, and §3 derives the projection matrix from the angles of the machine. §4 and §5 treat the value of a pixel, first its physical meaning and then its noise. §6 contains the main calculation of the lecture, the count of what two views determine. §7 adds the motion of the heart and of breathing.

**To remember.** A view records sums along rays. Whatever a reconstruction says about depth comes from another view or from an assumption.

## Background: arteries, cameras, and linear systems

**In short.** Two coronary arteries supply the heart, and an angiogram shows the open channel inside them, the lumen. An X-ray image has the geometry of a pinhole camera, in which the position of a point in the image depends on its depth. A set of linear equations can leave some patterns of the unknown image entirely undetermined, and others so weakly determined that noise hides them.

The lecture combines terms from cardiology, computer vision, and linear algebra. Readers who know one of these fields can skip its part.

### Coronary arteries and their names

The coronary arteries lie on the surface of the heart and supply its muscle with blood. There are two. The *right coronary artery* (RCA) runs around the right side of the heart. The *left coronary artery* begins with a short trunk, the left main artery, and divides into the left anterior descending artery (LAD), which runs down the front of the heart, and the *left circumflex artery* (LCX), which runs around its left side. The arteries on the surface are 2 to 5 mm wide [Solanki et al. 2021, Discussion], and their branches are smaller. The place at which an artery begins is called its *ostium*, and parts far from it are called *distal*. An artery with all its branches is called a *tree*.

The channel through which the blood flows is the lumen. A stenosis is a narrowing of the lumen, usually caused by deposits in the wall. The contrast agent mixes with the blood and therefore shows the lumen and not the wall.

**To remember.** A reconstruction from angiograms is a reconstruction of the lumen. Statements about the wall or its deposits require another kind of image.

### The pinhole camera

All rays of an X-ray image start from one small spot in the X-ray tube and end at the pixels of the detector. This is the geometry of a pinhole camera, with the source in place of the pinhole and the object between the pinhole and the image. A point at distance $D$ from the source, measured along the central ray, and at a sideways distance $d_\perp$ from that ray, appears on a detector at distance $f$ at the position $f\,d_\perp/D$. The division by $D$ means that objects near the source appear larger. In homogeneous coordinates, which add a fourth coordinate 1 to each point, the same operation is a matrix product followed by one division, and §3 writes the X-ray machine in this form.

**To remember.** The position of a point in the image depends on its depth. A size in the image becomes a size in millimetres only if the depth is known.

### Linear systems that lose information

A discretised image can be written as a vector $x$ with $n$ unknown values, and $m$ measured sums along rays as a vector $y$. Each measured value is a weighted sum of the unknowns, so that $y = Ax$ with a matrix $A$ of $m$ rows. The number of independent rows is the *rank* of $A$.

If the rank is smaller than $n$, there are images other than zero for which $Ax = 0$. They form the null space of $A$, which has the dimension $n$ minus the rank. Any of them can be added to a solution without a change in the data. The data then do not decide between the solutions, and a more exact measurement does not help.

Even without a null space the solution can be unusable. The singular values of $A$ state how strongly each pattern of the unknown image appears in the data. A pattern with a small singular value $s$ is weak in the data, and the inversion multiplies the noise along it by $1/s$. The two cases are different failures. In the first the solution is not unique, and in the second it is unique but unstable. A problem with either failure is called *ill-posed* (see well-posedness).

**To remember.** Distinguish the two failures. Less noise helps against small singular values, and only further information, from new views or from assumptions, helps against a null space.

## 1. Coronary angiograms and FFR

**In short.** A coronary angiogram is a short film of a contrast-filled artery, taken from one direction. A narrowing is judged by its smallest diameter, or by the fractional flow reserve (FFR), a ratio of two pressures. FFR reacts strongly to the diameter: in the running example, an error of 0.15 mm moves the calculated value from 0.76 to about 0.85, across the usual threshold of 0.80. A reconstruction for this purpose has to be judged by the error of the narrowest diameter.

Which errors of a reconstruction matter depends on what the images are used for. Coronary angiograms are taken mainly to find narrowings of the arteries, to judge how severe they are, and to guide their treatment. This use determines the scale of the errors discussed in all later sections, so it is described first.

### The examination

*Invasive coronary angiography* is performed through a catheter, a thin tube whose tip is placed at the ostium of the coronary artery. The contrast agent contains iodine, which weakens X-rays much more than blood or muscle does. The X-ray source and the detector are mounted at the two ends of a C-shaped arm, the C-arm, which can be turned around the patient. For each view the arm is moved to the chosen position. Contrast agent is then injected and a series of images is recorded while the arm stands still [Buytaert et al. 2020, Imaging Modality]. One view is thus a short film, recorded for example at 15 images per second [Akrawi et al. 2025 (VERMONT), 2.2. Study Procedures].

An examination contains several views. One laboratory describes three standard views of the right coronary artery [Lee et al. 2012, Two-dimensional quantitative coronary analysis] and four of the left [Lee et al. 2012, Two-dimensional quantitative coronary analysis]. A machine with a single arm records them one after the other. A biplane machine has two arms and records two views at once, but such acquisitions are described as uncommon in clinical practice [Ren et al. 2026, Section 1 Introduction].

A reconstruction of a given segment often has to work with fewer views than the examination contains. A view is useful for it only if the segment is filled with contrast agent, is not covered by another vessel, and does not run towards the source. A commercial system that calculates FFR from angiograms, for example, reconstructs the vessel from two views [Akrawi et al. 2025 (VERMONT), 1. Introduction]. Two views are therefore the standard case of this series.

**To remember.** An examination contains several views, but only some of them show a given segment well. When you read a reconstruction study, note how many views it used and who selected them.

### Narrowings and FFR

The simplest measure of a stenosis is its narrowest diameter. It is often expressed as the diameter stenosis, the reduction in percent relative to a reference diameter, the width that the artery would have without the disease. This measure describes the shape and not its effect on the blood flow, which also depends on the length of the narrowing and on the amount of muscle behind it.

The fractional flow reserve (FFR) measures the effect. It is the pressure behind the narrowing divided by the pressure in the aorta, measured with a thin pressure wire while a drug keeps the blood flow at its maximum [Akrawi et al. 2025 (VERMONT), 2.2. Study Procedures]. In the randomised trial FAME, narrowings in the group guided by FFR received a stent, a small metal tube that holds the artery open, only if the value was 0.80 or less [Tonino et al. 2009 (FAME, abstract), ¶4], and the same threshold is used in the studies of this series. Lecture 9 explains the measurement (§1) and the trials (§6).

The invented narrowing has a reference diameter of 3.0 mm and a narrowest diameter of 1.2 mm, a diameter stenosis of 60%. Its FFR is set to 0.76, below the threshold but close to it. It is shorter and more severe than an average one. In a study of 205 narrowings of intermediate severity, most of them in the LAD or its branches [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data], the means were 2.9 mm for the reference diameter [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data, ‘Table 1’], 1.6 mm for the narrowest one [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data], 23 mm for the length [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data], and 0.81 for the FFR measured with the wire [Akrawi et al. 2025 (VERMONT), 3.3. Correlation and Diagnostic Performance]. The diameters and the length were themselves measured on a reconstruction from two views.

> **Calculation.** Diameter stenosis of the example: 1 − 1.2 ÷ 3.0 = 60%

**To remember.** A narrowing is judged by its narrowest diameter or by its effect on the pressure. Both depend on a single short part of the vessel, which contributes little to an average over the whole tree.

### Effect of 0.15 mm on FFR

FFR can also be calculated from the shape of the lumen, without a pressure wire. The blood loses pressure by friction in the narrow part, and again where the fast jet behind it mixes with slower blood. For a given flow, the loss by friction is inversely proportional to the fourth power of the diameter, and the second loss depends on the diameter about as strongly. A small error of the diameter therefore becomes a large error of the pressure.

Suppose that a reconstruction shows the narrowest diameter as 1.35 mm and not 1.2 mm, an error of 0.15 mm or one eighth. In a simple model of the two losses, in which the whole 10 mm are 1.2 mm wide and the flow is set to give an FFR of 0.76, the calculated FFR increases from 0.76 to 0.86 if the flow is assumed to be unchanged, and to 0.84 if the flow is allowed to increase. Both values lie above 0.80. The narrowing is the same, but the decision that follows from the calculated value is the opposite.

> **Calculation.** FFR after an error of 0.15 mm, with the pressure in the aorta at 100 mmHg: Assumed: a flow of 2.3 mL/s, for which the two losses at 1.2 mm add up to 12.0 + 12.0 = 24 mmHg, so that FFR = 0.76; Diameter: 1.35 ÷ 1.2 = 1.125, and to the fourth power 1.60; Friction in the narrow part: 12.0 ÷ 1.60 = 7.5 mmHg; Loss of the jet behind it: 12.0 mmHg becomes 6.7 mmHg; At the same flow: FFR = (100 − 7.5 − 6.7) ÷ 100 = 0.86; If the resistance of the small vessels stays the same instead, the flow increases and FFR is 0.84

The example is constructed so that the value lies near the threshold, and a narrowing with an FFR of 0.60 would tolerate a larger error. How large the error is depends on the method and on the vessel. One group tested its own method on solid models without movement. For seven metal models with a narrowing, the narrowest diameter was wrong by 0.05 mm on average [Solanki et al. 2021, Accuracy of the method in reconstructing minimal lumen diameter]. For 15 branches of six printed models, each imaged and reconstructed three times, the error of the reconstruction alone changed the calculated FFR by up to about 0.06 in either direction [Solanki et al. 2021, Accuracy of the 3D CA reconstruction method when computing vFFR] in 95% of the cases. An error of 0.15 mm is thus larger than the average error on the metal models. The authors note that the errors may be larger in patients, whose arteries move with the heart and the breath [Solanki et al. 2021, Discussion]. Lecture 2 §5 discusses the errors of diameters measured in patients, and Lecture 9 §2 derives the calculation above.

**To remember.** Ask for the error of the narrowest diameter in millimetres. Near a threshold, an error of 0.1 to 0.2 mm can change the decision, and a score averaged over the tree does not show it.

## 2. Foreshortening, magnification, and overlap

**In short.** One view distorts the artery in three ways. A segment that runs partly along the beam looks too short, by the cosine of its tilt. An object nearer the source looks larger, so that a scale set at another depth gives sizes that are wrong by about 6 to 7% for a difference of 50 mm. Vessels that lie behind one another are added together, and the image does not show which of them is in front. The first two errors can be calculated if the direction and the depth are known. The third is a loss of information, and only another view restores it.

The narrowest diameter and the length of a lesion are read from two-dimensional images, so the errors of this step pass directly into the measurement. Three of them follow from the geometry alone and would occur with a perfect detector. They have different causes and different remedies, and a user of the data has to be able to tell them apart.

### Foreshortening

Consider a straight piece of artery. If it lies parallel to the detector, the image shows its full length, apart from the magnification. If it is tilted by an angle $\psi$ out of this plane, only the component parallel to the detector is visible, which is the length times $\cos\psi$. This effect is called foreshortening, and it is stated as the lost fraction $F = 1 - \cos\psi$. A segment of 10 mm appears 8.7 mm long at a tilt of 30 degrees and 5.0 mm long at 60 degrees. The loss is small for small tilts and then increases quickly.

> **Calculation.** Length of a tilted segment of 10 mm: 15 degrees: 10 × cos 15° = 9.7 mm, or 3% too short; 30 degrees: 10 × cos 30° = 8.7 mm, or 13% too short; 45 degrees: 10 × cos 45° = 7.1 mm, or 29% too short; 60 degrees: 10 × cos 60° = 5.0 mm, or 50% too short

The same quantity can be calculated from two vectors. With the unit vector $\mathbf w$ along the segment and the unit vector $\mathbf d$ along the beam, $$
F = 1 - \sqrt{1 - (\mathbf w\cdot\mathbf d)^2}.
$$ The product $\mathbf w\cdot\mathbf d$ is the cosine of the angle between segment and beam. The formula treats the rays near the segment as parallel. $F$ is zero whenever the beam is perpendicular to the segment, which holds for a whole circle of directions. A good view for one segment is therefore not unique, and it is in general not a good view for another segment.

We let the narrowing point down, to the patient’s left, and slightly forward, as a part of the LAD may do. View 1 is taken from 30 degrees to the left of the front of the chest (LAO 30 in the names of §3). In this view the 10 mm of the narrowing appear as 8.5 mm. View 2 is taken from 30 degrees to the right and 20 degrees towards the head (RAO 30, CRA 20), and shows 9.8 mm. Figure 1 shows the foreshortening of the same segment in all other directions.

> **Calculation.** The narrowing in the two views: View 1: cosine of the angle between segment and beam = 0.529, length 10 × √(1 − 0.529²) = 8.5 mm; View 2: cosine of the angle between segment and beam = 0.207, length 10 × √(1 − 0.207²) = 9.8 mm

**Figure 1.** A segment has a band of good views and not a single best one. The map shows how much shorter the narrowing of the running example appears for each position of the C-arm. The dots mark a loss of 10%. The two circles are the two views of the example. *Try:* select a view and click on the map to move it, and find the region of the greatest loss, in which the beam runs nearly along the segment. *Simplified:* the direction of the segment is invented, and the rays near it are treated as parallel.

View 1 of the example lies outside the band, as views taken in practice sometimes do. One study reconstructed 67 vessel segments that had been treated with a stent and calculated the foreshortening in the view that the cardiologist had used. In 41 of them it was below 10% [Tu et al. 2011, ¶49]. The mean was 8.9%, and the largest value was 40.1% [Tu et al. 2011, ¶49]. These values come from one hospital and rest on the reconstruction itself, which was not compared with an independent measurement. Three of the authors worked for a maker of software for such measurements [Tu et al. 2011, ¶66].

**To remember.** Choose or judge a view for the segment that is measured, and not for the whole tree. A tilt of up to 25 degrees costs less than 10% of the length, whereas a tilt of 60 degrees costs half of it.

### Magnification and its error

A point at the distance $D$ from the source is magnified by the factor $\text{SDD}/D$, where SDD is the distance from the source to the detector. The point around which the C-arm turns is called the isocentre, and its distance from the source is written SOD. An object at the isocentre is magnified by $\text{SDD}/\text{SOD}$, which is 1.294 in our geometry.

> **Calculation.** Magnification at the isocentre: 990 ÷ 765 = 1.294

To convert pixels into millimetres, the scale of the image has to be known at the depth of the vessel. It is calculated from the recorded distances, or it is taken from an object of known size in the image, for which one laboratory used the contrast-filled catheter [Lee et al. 2012, Two-dimensional quantitative coronary analysis]. If the vessel lies at another depth than the object that fixed the scale, all its sizes are wrong by the same factor. For a scale set at the isocentre and a vessel that lies $\delta$ closer to the detector, the relative error is $$
\varepsilon = \frac{\text{SOD}}{\text{SOD}+\delta} - 1 .
$$ The distance to the detector cancels, so only the ratio of $\delta$ to SOD matters.

If the narrowing lies 50 mm closer to the detector than the isocentre, its diameter of 1.2 mm is measured as 1.13 mm. If it lies 50 mm closer to the source, it is measured as 1.28 mm. The error is half as large as the 0.15 mm of §1. The diameter stenosis stays at 60%, because the narrowest and the reference diameter are wrong by the same factor.

> **Calculation.** Size error for 50 mm of depth: 50 mm towards the detector: 765 ÷ 815 = 0.939, or 6.1% too small; 50 mm towards the source: 765 ÷ 715 = 1.070, or 7.0% too large; The narrowing of 1.2 mm is measured as 1.13 mm or 1.28 mm

**To remember.** Expect an error of 6 to 7% for each 50 mm of unknown depth in a geometry of this size. It cancels in a ratio of two neighbouring diameters, but not in a diameter in millimetres, which the calculation of FFR requires.

### Overlap and depth order

Each pixel holds the sum of what lies along its ray (§4). If two vessels cross in the image, the pixels at the crossing hold the sum of both. A sum does not depend on the order of its terms, so the image is the same whichever vessel is in front. In a photograph the nearer object covers the farther one and thereby reveals the order. In an X-ray image both remain visible, and neither covers the other. The vessel closer to the source is magnified more, but this helps only if the true widths are known.

Overlap has two consequences. The first concerns the measurement: at the crossing the edges of both vessels are mixed, and the diameter of neither can be read. The 205 narrowings of §1 are what remained of 225. The 20 that could not be analysed with a reconstruction from two views included 10 with extensive overlap and 2 with foreshortening [Akrawi et al. 2025 (VERMONT), 3.1. Enrollment], although further views had been taken [Akrawi et al. 2025 (VERMONT), 2.1. Study Design and Population].

The second consequence concerns the reconstruction: the depth order of the two vessels cannot be recovered from this view. A second view restores it. Let two vessels cross in the first view, one lying at a distance $h$ in front of the other. If the C-arm is turned by an angle $\theta$ about an axis perpendicular to the beam, the two points that coincided separate in the image by about $h\sin\theta$, before magnification. The side to which the front vessel moves shows that it is in front. For $h = 20$ mm and a turn of 30 degrees the separation is 10 mm. For a turn of a few degrees it is smaller than the vessels are wide, and the order remains unclear.

> **Calculation.** Sideways distance of two crossing vessels after a turn: 20 mm × sin 30° = 10 mm

**To remember.** Do not expect any method to read the depth order from one X-ray view of unknown vessels. If a reconstruction from one view shows an order, the order comes from an assumption about the anatomy.

### Telling the three errors apart

In measured data the three effects occur together, but each leaves a different trace. The traces are useful when a reconstruction disagrees with a measurement and the cause has to be found.

| Observation                                                                | Probable cause                        | Remedy                                                                        |
|:---------------------------------------------------------------------------|:--------------------------------------|:------------------------------------------------------------------------------|
| The length is too small, whereas the diameters are right                   | foreshortening                        | a view perpendicular to the segment, or a length measured in three dimensions |
| All sizes are wrong by the same factor, and the diameter stenosis is right | magnification, that is, a wrong depth | the depth from a second view                                                  |
| One segment has no readable edges, or an implausible diameter              | overlap                               | a view in which the vessels separate                                          |

The first two lines hold for a segment of roughly constant depth. A long vessel that runs towards the source is foreshortened and also magnified differently at its two ends.

**To remember.** Compare lengths and diameters separately. An error of the length alone points to foreshortening, and a common factor in all sizes points to the depth.

## 3. From C-arm angles to a projection matrix

**In short.** The machine records two angles, which give the direction of the beam, and two distances. Together with the size of a pixel, these numbers fix a pinhole camera, and a matrix of 3 × 4 numbers then predicts where any point near the heart appears in the image. The recorded numbers describe the machine and not the patient. They do not say where the patient lies, whether the table was moved, or how the arm bends, so a reconstruction usually has to correct them.

Two views can be combined only if it is known where the source and the detector stood for each of them. The header of an image file contains this information in the form of angles and distances, whereas a reconstruction method needs a camera matrix. The conversion is short, but a mistake in it is hard to recognise in the result, so a complete example is given.

### Angles, distances, and the source position

Angiograms are stored in DICOM, the standard file format of medical imaging. Two angles describe the direction of the beam relative to the patient [DICOM PS3.3, XA Positioner Module, ¶1] and not relative to the room. If both are zero, the patient lies on the back and the detector is in front of the chest.

- **The primary angle $\alpha$** turns the arm around the long axis of the body. It is positive if the detector moves towards the patient’s left [DICOM PS3.3, XA Positioner Module, ¶8], which cardiologists call *left anterior oblique* (LAO), and negative towards the right, *right anterior oblique* (RAO).
- **The secondary angle $\beta$** tilts the arm along the body. It is positive towards the head [DICOM PS3.3, XA Positioner Module, ¶9], *cranial* (CRA), and negative towards the feet, *caudal* (CAU).

The standard compares the two angles with longitude and latitude [DICOM PS3.3, XA Positioner Module, ¶7] on a globe. The header also gives the two distances of §2, from the source to the isocentre (SOD), which the standard calls the distance from the source to the patient, and from the source to the detector (SDD).

Let the $x$ axis point to the patient’s left, $y$ to the back, and $z$ to the head, with the origin at the isocentre. From the comparison with a globe, the unit vector from the isocentre to the detector is $$
\mathbf d(\alpha, \beta) = (\sin\alpha\cos\beta,\; -\cos\alpha\cos\beta,\; \sin\beta).
$$ For $\alpha = \beta = 0$ it is $(0, -1, 0)$, which points to the front of the chest. The source lies on the opposite side, at $\mathbf s = -\text{SOD}\,\mathbf d$, and the centre of the detector at $(\text{SDD}-\text{SOD})\,\mathbf d$.

View 1 has the angles LAO 30 and CRA 0. Its source lies at (−382.5, 662.5, 0) mm, which is behind the patient and to the right. View 2 has the angles RAO 30 and CRA 20, and its source lies at (359.4, 622.6, −261.6) mm, behind the patient, to the left, and towards the feet (Figure 2).

> **Calculation.** Source position of view 1: Beam direction for LAO 30: (sin 30°, −cos 30°, 0) = (0.5, −0.866, 0); Source: −765 × (0.5, −0.866, 0) = (−382.5, 662.5, 0) mm

**Figure 2.** Two angles and two distances fix the source and the detector. The left panel shows the patient from the feet, the right panel from the patient’s left side, both to scale. The opening position is view 1 of the running example. The source is behind the patient whenever the detector is in front. *Try:* set the angles of view 2, −30 and 20 degrees, and follow the source. *Simplified:* the outline of the patient is an ellipse and not anatomy.

**To remember.** Two angles and two distances fix the position of the source and the detector relative to the isocentre. The name of a view states where the detector is, and the source is on the opposite side.

### The projection matrix

The pinhole camera of the background section is written as a projection matrix $P = K\,[R \mid t]$. The matrix $R$ turns the coordinates of the patient into those of the camera, the vector $t$ moves the origin to the source, and $K$ converts millimetres into pixels. For the C-arm, the rows of $R$ are the horizontal direction of the detector, $\mathbf u = (\cos\alpha, \sin\alpha, 0)$, its vertical direction, $\mathbf v = \mathbf d\times\mathbf u$, and the beam $\mathbf d$. The translation is $t = -R\,\mathbf s$. A point $\mathbf X$ of the patient then appears at the pixel $(u, v)$ given by $$
\lambda \begin{pmatrix} u \\ v \\ 1 \end{pmatrix} = K\,[R \mid t]\begin{pmatrix} \mathbf X \\ 1 \end{pmatrix}, \qquad
K = \begin{pmatrix} \text{SDD}/\Delta & 0 & u_0 \\ 0 & \text{SDD}/\Delta & v_0 \\ 0 & 0 & 1 \end{pmatrix}.
$$ Here $\lambda$ is the depth of the point from the source, $\Delta$ is the size of a detector pixel, and $(u_0, v_0)$ is the pixel at which the central ray meets the detector. The quantity $\text{SDD}/\Delta$ is the focal length in pixels.

In view 1, a point 10 mm to the patient’s left of the isocentre lies at a depth of 770 mm and appears 40.1 pixels from the centre of the image. It is seen 40 and not 47 pixels away, because the row direction of the detector is turned by 30 degrees against the left-right axis of the patient.

> **Calculation.** Image position of a point 10 mm to the left, in view 1: Focal length: 990 ÷ 0.278 = 3,561 pixels; Depth: 765 + 10 × sin 30° = 770 mm; Position along the rows: 3,561 × 10 × cos 30° ÷ 770 = 40.1 pixels

One such point is a useful test of any implementation. If the sign of an angle or the direction of an axis is wrong, the point appears on the wrong side or at the wrong distance, although the images may look plausible.

**To remember.** Before you reconstruct, project one point whose image position you can calculate by hand. It reveals a wrong sign or axis that no header value shows.

### What the header does not say

The matrix is only as exact as its inputs. The header describes the position of the machine relative to its own centre of rotation, and four things are missing from it.

**The position of the patient.** The two angles and the distance to the source are only three of the six numbers [Gopalakrishnan et al. 2025b, Appendix M.8 Parsing partial pose parameters in DICOM headers] that place a rigid object in space, and they do not state where the patient lies relative to the arm [Gopalakrishnan et al. 2025b, Appendix M.8 Parsing partial pose parameters in DICOM headers]. This matters whenever another image of the same patient is brought in. In a study of 122 images of the brain from 50 patients, CT volumes were aligned with the X-ray images by an optimiser that started from the values in the header. The result was still wrong by a median of 180.3 mm [Gopalakrishnan et al. 2025b, Scalability on large datasets]. The number applies to these images and this optimiser, and it was reported as a comparison by the authors of another method for the alignment. The reason for it applies to every C-arm, and Lecture 8 treats the alignment.

**Movement of the table.** The table on which the patient lies is usually moved between two views [Solanki et al. 2021, Reconstructing 3D coronary anatomy from coronary angiography] to keep the artery in the image, and this movement is not recorded by every system [Solanki et al. 2021, Reconstructing 3D coronary anatomy from coronary angiography].

**Bending of the arm.** The arm is heavy and bends under its own weight. On a prototype of a mobile C-arm, the point at which the isocentre appears on the detector departed from its position on the average orbit by up to 15.8 mm [Daly et al. 2008, Abstract]. The departure was reproducible, so that a calibration could remove it [Daly et al. 2008, Abstract]. How large it is in ordinary coronary angiography is not reported in the sources read here.

**Movement of the heart** between the two views, which §7 describes.

The effect on the image is easily estimated. In our geometry, a shift of 1 mm parallel to the detector at the isocentre moves the image by 4.7 pixels. The two views then no longer fit together, even if each image is perfect. Reconstruction methods therefore correct the geometry with points that can be recognised in both images, such as branching points of the artery. Lecture 2 §3 explains how.

> **Calculation.** Image shift for 1 mm at the isocentre: 1.294 ÷ 0.278 = 4.66 pixels

**To remember.** Treat the geometry in the header as a first estimate. An unrecorded shift of 1 mm moves the image by almost 5 pixels, nearly the whole width of the example narrowing.

Conventions to check in a dataset

Three choices differ between programs and are not visible in the values of the header, so each has to be checked before the matrix of a dataset is used.

- **Order of the two rotations.** Our formula applies the secondary angle within the plane that the primary angle has reached, as latitude does on a globe. A program that turns about fixed axes of the room in the other order obtains other directions as soon as both angles differ from zero.
- **Orientation of the detector.** We assume that the beam meets the detector at a right angle and that the detector is not turned about the beam. DICOM can record a tilt in separate detector angles [DICOM PS3.3, XA Positioner Module, ¶14].
- **Display of the image.** Rows may run in either direction, so that the left side of the patient appears on the right or on the left of the picture. A known object, such as the spine or a marker, settles the question.

For a rotating acquisition, the main angles hold for the first image only [DICOM PS3.3, XA Positioner Module, ¶7], and separate entries give the change from image to image [DICOM PS3.3, XA Positioner Module, ¶12].

**To remember.** Check the order of the rotations, the detector, and the direction of the rows with one known object. A wrong choice can produce a reconstruction that is wrong and looks plausible.

#### Projection matrices without explicit parameters (research level)

A calibration can deliver the matrix $P$ directly. A phantom, an object with markers at known positions, is imaged in each position of the arm, and the 12 numbers of $P$ are fitted so that the markers appear where they were observed. Angles and distances are not needed. An early C-arm system used such matrices directly in the reconstruction [Navab et al. 1998 (abstract), Abstract], so that the pixel size and the distances did not have to be known [Navab et al. 1998 (abstract), Abstract].

The parameters can be recovered by splitting the left 3 × 3 part of $P$ into an upper triangular matrix $K$ and a rotation $R$, but this step is numerically unstable [Navab et al. 1998 (abstract), Abstract]. The reason can be seen in the geometry: the angle of the beam cone is small, so that a longer focal length together with a greater distance produces almost the same image. Such errors compensate each other in the projection. They do not compensate each other in a single recovered value, such as the distance to the source.

**To remember.** Compare two calibrations by the pixels at which they project known points, and not by their separate parameters.

## 4. Attenuation, bone, and scatter

**In short.** The logarithm of an X-ray image is a sum of attenuation along each ray, so that every pixel gives one linear equation. This is exact only for X-rays of a single energy and without scattered photons. A real tube emits many energies. Bone removes the low energies, at which iodine absorbs best, and therefore weakens the signal of a vessel in the same ray. Scattered photons weaken it further. The same lumen can thus appear thinner or fainter in one place than in another, although nothing in the lumen has changed.

X-rays are absorbed or deflected on their way through the body, and more of them are lost in bone or iodine than in muscle. Most reconstruction methods translate this loss into a simple rule: the logarithm of a pixel is the sum of the attenuation along its ray. The rule is an approximation, and its errors increase where bone lies in the same ray as a vessel.

### The logarithm of the image

A material weakens a beam of a given energy by a fixed fraction for each unit of length. The fraction is described by the linear attenuation coefficient $\mu$, usually given per centimetre. If $I_0$ is the intensity that would arrive without the patient, the law of Beer and Lambert gives the intensity $I$ behind the patient, and its logarithm is a sum along the ray: $$
I = I_0 \exp\!\Big(-\int_{\text{ray}} \mu(\mathbf x)\, \mathrm d\ell\Big), \qquad
y = -\ln\frac{I}{I_0} = \int_{\text{ray}} \mu(\mathbf x)\, \mathrm d\ell .
$$ The value $y$ is called a *line integral*. It is linear in $\mu$, and this is the reason for taking the logarithm. If the body is divided into small cubes (voxels), the pixels of all views together form the linear system $y = Ax$ of the background section. The matrix $A$ contains the length of each ray inside each voxel, and it is the *forward projector* of the later lectures.

To describe a vessel, we compare the pixel at its centre with a pixel just beside it, behind which everything else is equal. The difference of the two values of $y$ is the *signal* of the vessel. For one energy it is the attenuation coefficient of the contrast-filled blood multiplied by the length of the ray inside the lumen, which at the centre of a round vessel seen from the side is its diameter.

Assume that the blood contains 100 mg of iodine per millilitre, a chosen round value, and that all photons have an energy of 40 keV (kiloelectronvolt, the usual unit for the energy of X-ray photons). The normal lumen of 3.0 mm then has a signal of 0.66 and the narrowing one of 0.27, in the ratio of the diameters. The intensity of a pixel therefore also carries information about the thickness of the vessel along the beam, the direction in which the outline says nothing.

> **Calculation.** Signal of a lumen for one energy of 40 keV: Attenuation of the iodine: 22.10 cm²/g × 0.1 g/mL = 2.21 per cm; 3.0 mm: 2.21 × 0.30 = 0.66; 1.2 mm: 2.21 × 0.12 = 0.27

Several reconstruction methods do not use this information. One example first turns the image into a mask of vessel and background, because the contrast agent changes the intensity from one view to the next [Wang et al. 2024 (DeepCA), Section 3.1 Data Preprocessing Block]. This choice avoids the errors described below, and it also discards the thickness.

**To remember.** Establish whether a method uses the intensity of the pixels or only the outline of the vessel. The intensity contains the thickness along the beam but is sensitive to bone, scatter, and the amount of contrast agent.

### Beams with many energies

An X-ray tube emits photons of many energies, up to a limit set by its voltage, which was 87 kV on average [Buytaert et al. 2020, Patient Exposure Evaluation] for the 20 patients with a conventional examination in one study of coronary angiography. The coefficient $\mu$ depends on the energy. The detector then records a sum of exponentials, one for each energy, and the logarithm of a sum is not the sum of the logarithms. The value $y$ is no longer linear in the materials.

The dependence on the energy is strong for iodine (Figure 3). Per gram, iodine attenuates 82 times as much as water at 40 keV and 19 times as much at 80 keV, by the tabulated values for iodine [NIST, iodine, t2] and water [NIST, liquid water, t2]. The photons of low energy therefore contribute most to the signal of a vessel. They are also the photons that bone removes first. The mean energy of a beam increases on its way through the body, an effect called beam hardening, and a hardened beam is less sensitive to iodine.

**Figure 3.** Iodine attenuates X-rays much more strongly than bone or water at every energy shown. Above 33 keV its advantage decreases towards high energies. The curves give the attenuation per gram. The jump of the iodine curve at 33 keV is its K edge, the energy from which photons can remove an electron from the innermost shell. *Simplified:* the tabulated values are joined by straight lines.

Two energies are enough to show the size of the effect. Let the beam contain equal numbers of photons of 40 and 80 keV and cross 15 cm of water in place of the soft tissue. The normal lumen of 3.0 mm then has a signal of 0.20. If 2 cm of bone lie in the same ray, the signal is 0.13, or 62% of it. Read as a thickness, the lumen of 3.0 mm would appear as one of 1.8 mm.

> **Calculation.** Signal of the lumen of 3.0 mm for two energies: The lumen transmits 51.5% of the photons at 40 keV and 90.0% at 80 keV; Share of 40 keV behind 15 cm of water: 21.9%, and with 2 cm of bone 4.9%; Without bone: −ln(0.219 × 0.515 + 0.781 × 0.900) = 0.20; With bone: −ln(0.049 × 0.515 + 0.951 × 0.900) = 0.13, or 62%; Without bone, a lumen of 1.8 mm would give the same signal

This loss is not the shadow of the bone. The shadow is the same in the pixel at the vessel and in the pixel beside it, and it cancels in the difference. What remains is its effect on the energies of the beam. The example shows the direction of this effect and its rough size. Its percentages are not measurements, since a real spectrum is continuous, is filtered, and is weighted by the detector.

**To remember.** Do not read a change of intensity along a vessel directly as a change of its thickness. The same lumen gives a weaker signal where bone lies in the beam.

### Scatter

Some photons change their direction in the body and reach the detector at a pixel that does not lie on their original ray. They add a background that varies slowly over the image. Its size is stated as the scatter-to-primary ratio (SPR), the scattered intensity divided by that of the photons that travelled straight. Scatter adds nearly the same amount to the pixel at the vessel and to the pixel beside it, so it does not cancel in the logarithm. It reduces the difference. For a weak signal the reduction is a division by about $1 + \text{SPR}$.

If the scattered intensity equals the primary one, the signal of the lumen of 3.0 mm falls from 0.20 to 0.10, or to 47%. With 2 cm of bone and half as much scatter as primary radiation, 40% remains (Figure 4).

> **Calculation.** Signal with scatter equal to the primary intensity: Behind the lumen, without scatter: e^−0.204 = 0.816 of the intensity beside it; With scatter: −ln((0.816 + 1) ÷ (1 + 1)) = 0.097; 0.097 ÷ 0.204 = 47%

The amount of scatter depends on the thickness of the patient, the width of the beam, and the distance between the patient and the detector. In a simulation of an object 16 cm wide, the ratio was 1.1 with the detector 22 cm behind the axis of rotation and 0.5 at 60 cm [Sisniega et al. 2013 (abstract), Abstract]. In our geometry this distance is 22.5 cm, and a chest is wider than 16 cm. Machines can reduce scatter with a grid in front of the detector. We found no measured ratio for coronary angiography in the sources read here.

**Figure 4.** The signal of the same vessel becomes weaker with bone in the beam and with scatter. Both curves show the lumen of 3.0 mm. *Try:* set the scatter to zero, and then increase the bone. *Simplified:* two energies stand in for a spectrum, and the concentration of iodine, the 15 cm of water, and the scatter are chosen values.

A usual remedy for the overlying anatomy is subtraction. An image taken before the injection is subtracted from the images taken after it, a technique called digital subtraction angiography. It is suited to vessels that do not move much [Maas et al. 2024, III-B Neural Radiance Fields], such as those of the brain. The beating heart displaces the arteries between the two images, so coronary angiograms usually keep the ribs, the spine, and the catheter in the picture. Subtraction would also remove only the shadow of the bone, and not its effect on the energies.

**To remember.** Scatter and bone reduce the signal, and they vary from view to view. A method that assumes the same attenuation of a vessel in all views carries this difference into the reconstructed shape.

Limits of the example with two energies

The example leaves out four things: the response of the detector, the filters of the tube, the continuous spectrum, and noise. Programs that calculate the spectrum of a tube are freely available. SpekPy, for example, estimates X-ray spectra [Vorbau and Poludniowski 2024, INTRODUCTION] but describes only the primary beam [Vorbau and Poludniowski 2024, INTRODUCTION], so that scatter needs a separate model.

Simulators for training networks can include both effects. DeepDRR treats air, soft tissue, and bone [Unberath et al. 2018, Section 2.2 DeepDRR, ‘Analytic Primary Computation’] separately for each energy and estimates scatter with a trained network. Some reconstruction methods include neither. R2-Gaussian, for example, counts scatter as noise [Zha et al. 2024, Appendix E More discussion of limitation, ‘Anisotropic effects’].

The densities and coefficients come from the tables of NIST. The bone is compact, with a density of 1.92 g/cm³ [NIST, material constants (table 2), t1], and ribs and vertebrae are less dense on average. 2 cm of it is therefore a strong case.

**To remember.** When a method was trained on simulated images, find out whether the simulator contained many energies and scatter. If it did not, the intensities of real images differ from everything the method has seen.

## 5. Noise, dose, and resolution

**In short.** In the geometry of the example, the narrowing of 1.2 mm is 5.6 pixels wide, and the error of 0.15 mm that matters for FFR is less than one pixel. By our estimate for a system with a low dose, a pixel receives about 200 photons, so its value fluctuates by about 7%, roughly as much as the signal of the narrowing in the example. The diameter can be measured reliably only if many pixels along the vessel are combined. More photons would reduce the noise but increase the radiation dose of the patient, and every further view costs dose and contrast agent.

With an ideal beam and without scatter, a pixel would give one exact equation. It does not, because it receives a limited number of photons and has a limited size. Both limits are felt most strongly by small vessels, and they explain why an examination does not simply contain more views.

### Width in pixels

A pixel of the detector corresponds to a smaller length in the patient, because the image is magnified. At the isocentre of our geometry it covers 0.278 mm divided by 1.294, or 0.215 mm.

The normal lumen of 3.0 mm is 14.0 pixels wide in the image, and the narrowing 5.6 pixels. The error of 0.15 mm corresponds to 0.70 of a pixel, or 0.35 of a pixel at each of the two edges.

> **Calculation.** The narrowing in pixels, at the isocentre: Size of a pixel at the isocentre: 0.278 ÷ 1.294 = 0.215 mm; Narrowing: 1.2 ÷ 0.215 = 5.6 pixels; Normal lumen: 3.0 ÷ 0.215 = 14.0 pixels; Error of 0.15 mm: 0.15 ÷ 0.215 = 0.70 pixel, or 0.35 pixel at each edge

Other machines have other pixels. A study of solid models on a clinical system reports one pixel as 0.314 mm [Solanki et al. 2021, Angiographic imaging]. The authors use this value as a length in the patient, so it is to be compared with our 0.215 mm. The conclusion is the same: the required accuracy lies below the size of a pixel. An edge can be located more finely than one pixel, because the values of several neighbouring pixels change gradually across it and can be fitted by a curve. This works only if the shape of the transition is known. The transition is also broadened by the size of the X-ray source, the detector, the movement of the artery, and the smoothing of the image, and all of these are left out of the 5.6 pixels.

**To remember.** Convert every reported error into pixels at the isocentre before you judge it. An accuracy well below one pixel is credible only if many pixels were combined to obtain it.

Blur and the measured width

How much a blurred edge changes the diameter can be calculated for the two lumens of the example. A round lumen has a signal proportional to the length of the ray inside it. We spread this signal with a Gaussian blur and place the edges where it changes most steeply, which is one common definition of an edge.

| Standard deviation of the blur | Lumen of 3.0 mm, measured width | Lumen of 1.2 mm, measured width | Lumen of 1.2 mm, remaining signal at the centre |
|:-------------------------------|--------------------------------:|--------------------------------:|------------------------------------------------:|
| none                           |                         3.00 mm |                         1.20 mm |                                            100% |
| 0.1 mm                         |                         2.86 mm |                         1.07 mm |                                             99% |
| 0.2 mm                         |                         2.74 mm |                         1.00 mm |                                             94% |
| 0.3 mm                         |                         2.63 mm |                         1.00 mm |                                             84% |

A blur of 0.2 mm, about one pixel, changes the measured width of the narrowing by 0.20 mm, more than the error that matters for FFR. The error depends on the definition of the edge, and another definition can give a width that is too large. It can be corrected if the blur is known. The table assumes a round lumen, no noise, and no such correction.

**To remember.** A diameter includes a definition of the edge. Two programs can report different diameters for the same image without either of them being faulty.

### Photons and noise

The arrival of photons is random. If a pixel receives $N$ photons on average, the count fluctuates by $\sqrt N$, and its relative noise is $1/\sqrt N$. For small fluctuations this is also the noise of the logarithm $y$, so it can be compared directly with the signal of a vessel.

The number of photons can be estimated from the dose that reaches the detector. One hospital reports 80 nGy for each image [Kuon et al. 2015 (abstract), ¶4] on its machine with a flat detector. A gray (Gy) is one joule of absorbed energy per kilogram. With photons of 60 keV this dose corresponds to about 2,600 photons on each square millimetre, or about 200 photons for each of our pixels. The relative noise is then 7%. This is an estimate of the order of magnitude, since the energies of the beam and the losses in the detector are not known. The dose also differs between machines. The older system of the same operator used 164 nGy [Kuon et al. 2015 (abstract), ¶4], about twice as much, which would lower the noise to about 5%.

> **Calculation.** Photons for one pixel: One photon of 60 keV on each mm² gives a dose of 0.0307 nGy; 80 ÷ 0.0307 = about 2,600 photons on each mm²; 2,600 × 0.278² = about 200 photons for one pixel; Relative noise: 1 ÷ √200 = 7%; Assumed: one energy, and the energy absorption of water (0.0319 cm²/g) in place of that of air

> **Calculation.** Noise at the higher dose: 200 × 164 ÷ 80 = 410 photons for one pixel; Relative noise: 1 ÷ √410 = 4.9%

With half as much scatter as primary radiation, the narrowing has a signal of 0.057 at its centre. At the lower dose a single pixel has noise of 0.071, and at the higher one 0.049. The signal and the noise are of the same size, so one pixel does not show reliably whether it lies inside the narrowing. Along the 10 mm of the narrowing lie 47 pixels, and we assume a width of 1.2 mm for all of them. Their mean has noise of about 0.010 at the lower dose, and the signal is 5.5 times as large as this. Figure 5 shows the same numbers as an image.

> **Calculation.** Signal and noise of the narrowing, with half as much scatter as primary radiation: Signal at its centre: 0.057, and for the normal lumen 0.131; One pixel: 0.057 ÷ 0.071 = 0.8 times the noise; Pixels along 10 mm: 10 ÷ 0.215 = 47; Mean along the narrowing: noise 0.071 ÷ √47 = 0.0104, and 0.0571 ÷ 0.0104 = 5.5 times the noise

**Figure 5.** The narrowing is only a few pixels wide, and at a low dose the noise hides its edges in any single column of pixels. Above is the calculated image of the running example without noise, below the same image with random noise. Each square is one pixel of the detector. The curves show the signal across the narrowing, once in a single column of pixels and once as the mean of the 47 columns. *Try:* change the number of photons for each pixel, and compare the edges of the narrowing with those of the normal lumen. *Simplified:* the vessel is straight and lies at the isocentre, parallel to the detector. It narrows from 3.0 to 1.2 mm within 1 mm at each end. Blur, bone, other vessels, and movement are left out.

The estimate has a general consequence. A program that measures a diameter combines pixels along the vessel, and often images that follow one another. Combining pixels reduces the noise, but it assumes that the vessel changes little over the combined length. A short narrowing, over which the diameter changes quickly, is therefore harder to measure than a long one of the same width.

**To remember.** Estimate the noise as $1/\sqrt N$ and compare it with the signal of the vessel. If the signal of a single pixel is not clearly larger than its noise, a method that treats pixels separately cannot find the edges reliably.

### Dose and the number of views

More photons would reduce the noise. They would also increase the dose of the patient. To halve the noise, four times as many photons are needed.

The radiation of a whole examination is described by the effective dose. It is measured in millisievert (mSv) and weights the dose of each organ by its sensitivity to radiation. In a hospital in Ghent, 20 conventional examinations with a machine designed for low dose had a median of 4.75 mSv [Buytaert et al. 2020, Patient Organ and Effective Doses], with 11.5 films and 826 images [Buytaert et al. 2020, Patient Exposure Evaluation]. They included one film of the left ventricle, the main chamber of the heart. Another hospital reports a median of 0.5 mSv [Kuon et al. 2015 (abstract), ¶4] for 100 patients, with fewer images per second. The two groups of patients and the machines differ, so the ratio says little about any single cause. It does show that the dose of a view is not a fixed quantity.

Each further view also needs a further injection. In Ghent it was on average 7 mL of contrast agent for a view of the left artery and 6 mL for the right one [Buytaert et al. 2020, Patient Exposure Evaluation]. The views of an examination are thus the result of a compromise, and a reconstruction usually has to accept those that were taken for another purpose.

A stronger filter in the beam together with image processing can save a part of the dose. In a study of 39 patients, films of the left coronary artery were recorded in one direction with the usual dose and with a dose reduced by a median of 53% [ten Cate et al. 2015, Radiation exposure]. For the lower dose, the filter was strengthened and the dose at the detector lowered [ten Cate et al. 2015, Improvements in image processing and acquisition chain], and the processing was improved. The images with less dose were rated equal or better in 85% of the comparisons [ten Cate et al. 2015, Image quality]. If the detector had received 53% fewer photons and nothing else had changed, the noise would have been 1.46 times as large. The processing removes noise by averaging neighbouring pixels [ten Cate et al. 2015, Improvements in image processing and acquisition chain] and successive images [ten Cate et al. 2015, Improvements in image processing and acquisition chain]. The images were judged by eye, and one author was employed by the manufacturer [ten Cate et al. 2015, Conflicts of interest]. The study did not measure whether the smoothing changes a diameter.

> **Calculation.** Noise with fewer photons: With 53% fewer photons: 1 ÷ √(1 − 0.53) = 1.46 times the noise; With half as many: √2 = 1.41 times the noise

**To remember.** Do not solve the problem of missing views by asking for more of them without stating the cost. For a fixed dose, more views mean fewer photons in each, and noise that has been smoothed away can reappear as an error of the edge.

## 6. Missing information

**In short.** Two views of a small image of 16 × 16 pixels give only 31 independent equations for 256 unknowns. The other 225 independent patterns of the image can be changed without any effect on the data, and no reduction of the noise recovers them. In a vessel, two outlines fix two widths but not the shape of the cross-section. More views help only if they look from new directions. Many views within a short arc give enough equations but determine most patterns so weakly that noise hides them.

Up to this point the errors had known causes, and each could be corrected in principle by a better camera model, a better model of attenuation, or more photons. This section assumes that all of these corrections have been made. The geometry is exact, the images are exact line integrals, and there is no noise. It then asks how much of the object two views determine.

### Two views of a small image

Take one slice through the object, divided into 16 × 16 pixels with unknown values. The first view looks along the columns and measures the 16 column sums. The second view looks along the rows and measures the 16 row sums. That gives 32 equations for 256 unknowns. One of them is not new, because the column sums and the row sums add up to the same total. The two views therefore give 31 independent equations, and 225 independent patterns of the image remain undetermined.

> **Calculation.** Independent equations of two views: 16 column sums + 16 row sums = 32; Both sets add up to the same total: 32 − 1 = 31; Open: 256 − 31 = 225 = 15 × 15

What these undetermined patterns look like can be seen in a block of 2 × 2 pixels. Add 1 to the upper left and to the lower right pixel, and subtract 1 from the other two: $$
\begin{pmatrix} +1 & -1 \\ -1 & +1 \end{pmatrix}.
$$ Each row and each column of the block still has the same sum, so neither view changes. The same exchange is possible for any two rows and any two columns. All undetermined patterns can be built from such exchanges of neighbouring rows and columns, of which there are 15 × 15 = 225. They form the null space of the background section.

For a slice of $n\times n$ pixels the count is $$
\text{independent equations} = 2n - 1, \qquad \text{undetermined} = (n-1)^2 .
$$ The undetermined share grows with the resolution. At 128 × 128 pixels it is 98.4%.

> **Calculation.** The same count for a slice of 128 × 128 pixels: Unknowns: 128² = 16,384; Independent equations: 2 × 128 − 1 = 255; Share that stays open: 127² ÷ 128² = 98.4%

The count holds for an image about which nothing is known. The interior of an angiogram is far from arbitrary, since most of it contains no contrast agent and the lumen is a connected tube. Methods use this knowledge, and they can therefore obtain good results from two views. The count shows how much work the knowledge has to do. It does not predict the score of any method, because real methods do not solve for arbitrary pixels.

**To remember.** Two exact views leave nearly all patterns of an unconstrained image undetermined. A detailed volume from two views consists mostly of what the method assumes or has learned.

### Two views of the narrowing

The same gap appears for a single vessel. Assume that the lumen is known to be one filled shape, and that only its outline is taken from each view. Each view then gives one width of the cross-section.

Suppose that two views in directions 90 degrees apart both show a width of 1.2 mm at the narrowest point. A circle with a diameter of 1.2 mm has these widths. So does an ellipse with diameters of 1.6 mm and 0.57 mm, if it is turned by 45 degrees against both views. The area of the ellipse is only 63% of that of the circle. The outlines do not distinguish the two shapes, although the blood flow does.

> **Calculation.** A circle and an oblique ellipse with equal widths: Width of an ellipse with diameters a and b, turned by 45 degrees: √((a² + b²) ÷ 2); a = 1.6 and b = 0.57: √((2.56 + 0.32) ÷ 2) = 1.20 mm in both views; Area: 1.6 × 0.57 ÷ 1.2² = 63% of the area of the circle

The shape has to come from somewhere else. A common choice is to assume a round or elliptic cross-section. One method, for example, assumes a round lumen with the mean of the two diameters [Solanki et al. 2021, Reconstructing 3D coronary anatomy from coronary angiography]. Its authors note that two views do not contain enough information [Solanki et al. 2021, Discussion] to determine the shape of the cross-section. The intensity inside the vessel contains more, because it carries the thickness along the beam (§4). In the example, the ellipse is thinner along both beams than the circle. This information is available only if bone, scatter, and the concentration of iodine are under control.

**To remember.** Two outlines give two widths. When a method reports an area or a cross-section from them, look for the assumption about the shape and for lesions in which it fails.

### Many views over a short arc

If two views are too few, a larger number may seem to be the remedy. The number alone does not decide. Let the small image now be measured from 60 directions with 23 parallel rays each, which together cover its diagonal. If the directions are spread evenly over 180 degrees, all 256 patterns appear in the data. If the same 60 directions are crowded into 30 degrees, beginning with the direction of the columns, all 256 still appear in principle, but many appear only faintly.

The singular values show the difference. For the full 180 degrees, 222 of the 256 singular values exceed one tenth of the largest. For the short arc it is only 80, so 176 patterns are weak (Figure 6). The inversion multiplies the noise along each of them by more than ten times the factor of the strongest pattern, and for the weakest by far more. This is the second failure described in the background section: the solution is unique but unstable.

**Figure 6.** Many views over a short arc give many equations but determine only a few patterns well. Each curve shows, for one set of views of a 16 × 16 image, how strongly the 256 patterns of the image appear in the data, from the strongest to the weakest. Two views determine 31 patterns and leave the rest at zero. *Simplified:* parallel rays, a very small image, and no assumption about the object.

Which patterns are weak can also be stated geometrically. An edge is well determined only if a ray runs along it. For parallel rays over a limited range of angles, edges whose direction lies outside the range are smoothed [Frikel and Quinto 2014, Section 4 Characterization of artifacts]. In a vessel this means that the walls to which some ray is tangent appear sharp, and that the walls facing the beams from the front are blurred along the beam.

These numbers belong to this small example and do not carry over to a real detector. In the example itself, two views 30 degrees apart even have a few more independent equations than two views 90 degrees apart, since oblique rays cut the pixels in more varied ways. Counting equations is therefore not a way to choose the angle between two views.

**To remember.** Ask for the range of directions before the number of views. Sixty views over 30 degrees leave most fine detail to the assumptions of the method.

### Choice of a second view

What a second view adds is mainly the depth, the direction that the first view does not record. If the beams of the two views are $\theta$ apart, a shift of 1 mm along the first beam moves the image of the point in the second view by $\sin\theta$ millimetres, before magnification.

|  Angle between the beams | Shift in view 2 for 1 mm of depth in view 1 | In pixels of the detector |
|-------------------------:|--------------------------------------------:|--------------------------:|
|               10 degrees |                                     0.17 mm |                       0.8 |
|               30 degrees |                                     0.50 mm |                       2.3 |
| 62 degrees (the example) |                                     0.88 mm |                       4.1 |
|               90 degrees |                                     1.00 mm |                       4.7 |

An error of one pixel in locating the vessel in view 2 therefore becomes a depth error that is almost six times as large at 10 degrees as at 90 degrees. Between 60 and 90 degrees the gain is small.

> **Calculation.** Shift in view 2 for 1 mm along the beam of view 1: 10 degrees: sin 10° = 0.17, and × 4.66 = 0.8 pixels; 30 degrees: sin 30° = 0.50, and × 4.66 = 2.3 pixels; 62 degrees: sin 62° = 0.88, and × 4.66 = 4.1 pixels; 90 degrees: sin 90° = 1.00, and × 4.66 = 4.7 pixels

The angle that counts is the one between the beams. It is not the difference of a single C-arm angle, because both the primary and the secondary angle contribute. It can be calculated from the vectors of §3 as $\cos\theta = \mathbf d_1\cdot\mathbf d_2$.

The angle is only one of four conditions. The second view should show the segment without strong foreshortening, without overlap, and in the same phase of the heartbeat as the first (§7). The conditions can conflict. A view at 90 degrees that covers the narrowing with another vessel gives no diameter at all, and one at 50 degrees that shows it freely is the better choice. In practice, the angle is often limited by the body and the machine. One study that reconstructed vessels for the calculation of FFR used views that were at least 30 degrees [Solanki et al. 2021, Reconstructing 3D coronary anatomy from coronary angiography] apart.

**To remember.** Choose the second view by four criteria: a large angle between the beams, little foreshortening of the segment, no overlap, and the same phase of the heart. A freely visible segment at 50 degrees is worth more than a covered one at 90.

#### Cone beams and Tuy’s condition (research level)

The small example used parallel rays in one plane. A real source is a point, so each view is a cone of rays, and the completeness of the data becomes a question in three dimensions. The classical criterion is Tuy’s condition. A stable reconstruction of an object requires that every plane that cuts the object also contains at least one position of the source [Clackdoyle and Noo 2019, II. Background]. This is sufficient only if, in addition, the extent of the object is known and every view shows the whole object. A coronary angiogram does not show the whole chest, so it does not meet the second of these conditions.

A source that moves on a circle does not satisfy the condition for a whole volume [Moriakov et al. 2022, Section 1 Introduction]. Consider a point on the axis of rotation, at the height $z$ above the plane of the circle. A plane through this point that is nearly parallel to the plane of the circle passes above all positions of the source. This happens for all planes whose tilt is smaller than $\arctan(|z|/\text{SOD})$. In our geometry this angle is 3.7 degrees at a height of 50 mm and 7.4 degrees at 100 mm (Figure 7). For a point beside the axis, the limit also depends on the direction of the tilt.

**Figure 7.** Away from the plane of the orbit, a circular orbit misses some planes. Left: side view, to scale, of a point on the axis of rotation, above the circle on which the source moves. Planes in the marked range of tilts contain no position of the source. Right: the normals of these planes form a double cone around the axis of rotation. *Try:* move the point into the plane of the orbit, where the cone disappears. *Simplified:* the source moves on a full circle, whereas a C-arm covers less.

With two views the condition fails completely. Two source positions lie on one line, and every plane that does not meet them is missing. Tuy’s condition thus describes how far rotational acquisitions are from complete data. It does not explain differences between methods that work from two views.

**To remember.** Even a full circle of views is incomplete outside its plane. For a rotating acquisition, expect the largest errors in surfaces that are nearly parallel to the plane of rotation and far from it.

## 7. Heart and breathing motion

**In short.** The coronary arteries move with the heart by about 10 to 26 mm in each beat, depending on the place, and by several millimetres with breathing. Between two successive images at 15 images per second, the artery of the example can move by more than twice the width of its narrowing. The electrocardiogram makes it possible to choose images of the same phase of the heartbeat, but it records nothing about breathing. Two views taken one after the other therefore show two slightly different objects.

On a machine with a single arm, the second view is taken after the arm has been turned and contrast agent has been injected again. The heart has beaten many times in between, and the patient has breathed. The artery then lies in another place and may have another shape, whereas a reconstruction from two views assumes that both show the same object.

### Motion of the heart

The movement of the coronary arteries has been measured with a biplane machine at 30 images per second in 10 patients [Shechter et al. 2006, Abstract]. The left artery was studied in seven of them [Shechter et al. 2006, D. Data Evaluation] and the right one in four [Shechter et al. 2006, D. Data Evaluation]. A point on the LAD, 5 cm from the start of the left main artery, moved by 9.6 mm on average [Shechter et al. 2006, A. Cardiac Displacement, ‘TABLE I’] during a heartbeat, and a point about one third of the way along the right coronary artery by 26.3 mm [Shechter et al. 2006, A. Cardiac Displacement, ‘TABLE I’]. The heart is a thick muscle that shortens and twists, so different points move in different directions, and no single shift describes the movement.

We assign the measured values of the LAD point to the invented narrowing. Its peak speed is 47.5 mm/s [Shechter et al. 2006, C. Cardiac Velocity, ‘TABLE III’]. At 15 images per second it can move by 3.2 mm from one image to the next, which is 15 pixels and more than twice the width of the narrowing.

> **Calculation.** Movement of the artery at its peak speed: 47.5 mm/s ÷ 15 images per second = 3.2 mm, and × 4.66 = 15 pixels; The nearest image is at most half an interval away: 1.6 mm; Right coronary artery: 130.7 ÷ 15 = 8.7 mm

The movement also has an effect within a single image. If we assume an exposure of 5 ms, the narrowing moves by 0.24 mm during the exposure at its peak speed, about one pixel. This blurs the edges that §5 needs. The exposure time is our assumption, because the sources read here do not state one.

> **Calculation.** Movement during one exposure: 47.5 mm/s × 0.005 s = 0.24 mm, and ÷ 0.215 = 1.1 pixels

These speeds are peaks during the contraction. The movement is smallest during diastole, the phase in which the heart muscle relaxes and the chambers fill. The study located the quietest part in the middle of diastole [Shechter et al. 2006, D. Data Evaluation] and determined it separately for each patient. Images for measuring a diameter are therefore usually chosen from diastole.

**To remember.** Two images combine well only if they show the same phase of the heartbeat. While the heart contracts, a mismatch of one image can shift the artery by more than the width of a severe narrowing.

### Gating and breathing

The electrocardiogram (ECG) records the electrical activity of the heart, and it is recorded together with the images. Its largest peak marks the beginning of the contraction, so each image can be assigned to a phase of the heartbeat. Choosing images of equal phase is called ECG gating. Several methods use the end of diastole, just before the next contraction, although the artery is quieter in the middle of diastole. The atria contract shortly before the end, and in the study above the point on the LAD then reached 36.8 mm/s [Shechter et al. 2006, C. Cardiac Velocity, ‘TABLE III’] again. The end of diastole has the advantage that the peak of the ECG marks it. For the 205 narrowings of §1, for example, images at the end of diastole were first selected with the ECG and could then be adjusted [Akrawi et al. 2025 (VERMONT), Appendix 10].

Gating has three limits. The images come at fixed intervals, so the nearest image is up to half an interval away from the desired moment. Successive heartbeats are not identical, especially if the rhythm is irregular. The third limit is breathing. The heart rests on the diaphragm and moves with it, and the ECG contains no record of this. In the same seven patients, who breathed quietly, the point on the LAD moved by 5.6 mm [Shechter et al. 2006, B. Respiratory Displacement, ‘TABLE II’] between breathing in and out, and the movement was more complex than a shift [Shechter et al. 2006, IV. Discussion].

Assume that both views of the narrowing are taken at the end of diastole, view 1 after breathing in and view 2 after breathing out. The ECG phases agree exactly. The narrowing has nevertheless moved by about 5.6 mm, or 4.7 times its own width, and its image by up to 26 pixels.

> **Calculation.** Breathing between two views: 5.6 mm ÷ 1.2 mm = 4.7 times the width of the narrowing; 5.6 × 4.66 = 26 pixels, if the movement is parallel to the detector

Holding the breath reduces this error but does not remove it, because two breath-holds need not end at the same depth. What remains has to be estimated from the images. If the heart had moved only as a rigid body, the error could not be told apart from a wrong position of the C-arm (§3), and the same correction would remove both. Lecture 2 §3 explains this correction and its limits.

A biplane machine records both views at the same moment and avoids most of these errors. In clinical practice, however, the two views are usually taken one after the other [Ren et al. 2026, Section 1 Introduction]. The contrast agent also changes over time, since the artery fills and empties during the film, and Lecture 6 §6 returns to methods that use this. In the brain the arteries move far less, and subtraction is possible. Results from cerebral images should therefore not be transferred to the heart without a separate test.

**To remember.** Matching ECG phases do not prove that two views show the artery at the same place. Breathing is not recorded, and between two separate views it can move the artery by several millimetres.

Rotational runs

In a rotational run the C-arm turns around the patient during one injection of contrast agent. Such a run provides many directions with less contrast agent and a lower dose than a series of separate views. In the hospital in Ghent (§5), the median effective dose was 2.22 mSv with rotational runs and 4.75 mSv with separate views, in two groups of 20 patients [Buytaert et al. 2020, Patient Organ and Effective Doses]. The run for the left artery takes 5.3 seconds [Buytaert et al. 2020, Imaging Modality].

At 60 heartbeats per minute the heart beats about five times during this run. If only images of one phase are kept, five short groups of directions remain from the whole arc. The large number of views is thereby reduced to a few, and the methods for few views apply again. The alternative is to use all images and to estimate the movement together with the shape.

> **Calculation.** Heartbeats during a rotation: 5.3 s × 60 beats per minute ÷ 60 s = about 5 beats

**To remember.** Count the images of one heart phase and not all images of a rotational run. For a beating heart, a run of 5 seconds provides about five usable groups of directions.

## 8. Summary

- **A view records sums along rays.** The outline and the intensity of a vessel are in the image, but neither its depth nor the order of two crossing vessels.
- **The narrowest diameter decides.** In the example, an error of 0.15 mm moves the calculated FFR across the threshold of 0.80. In the image this error is less than one pixel.
- **Distortions have separate causes.** Foreshortening shortens a tilted segment, a wrong depth scales all its sizes, and overlap makes its edges unreadable.
- **The header gives a first estimate of the camera.** It contains neither the position of the patient nor every movement of the table, and 1 mm of unrecorded shift moves the image by almost 5 pixels.
- **The intensity is a line integral only approximately.** Bone and scatter weaken the signal of a vessel, although the vessel itself has not changed.
- **Photons are limited.** In the example, the signal of the narrowing in one pixel is about as large as the noise, so its diameter has to come from many pixels combined. Each further view costs dose and contrast agent.
- **Two views leave most of an image open.** For $n\times n$ pixels, $(n-1)^2$ independent patterns remain undetermined, and two outlines do not fix the cross-section of a vessel.
- **New viewing directions count more than the number of views.** Many views over a short arc are weak data. A second view should have a large angle to the first and show the segment freely.
- **Views taken one after the other differ.** The ECG aligns the phase of the heartbeat but not the breathing.

Lecture 2 continues with the reconstruction itself. It starts from the outlines and centrelines in two views, corrects the geometry with corresponding points, and measures how large the errors of the diameters are in practice.

Numbers of the running example for later lectures

The table collects the values of the example. The later lectures refer to them.

| Quantity                    | Value                                                                                                                          |
|:----------------------------|:-------------------------------------------------------------------------------------------------------------------------------|
| Narrowing                   | reference diameter 3.0 mm, narrowest diameter 1.2 mm, length 10 mm, diameter stenosis 60%, FFR 0.76 (all invented)             |
| Position                    | at the isocentre, direction (0.45, −0.35, −0.82) with $x$ to the left, $y$ to the back, $z$ to the head (invented) |
| Distances                   | source to isocentre 765 mm, source to detector 990 mm                                                                          |
| Pixel                       | 0.278 mm on the detector, 0.215 mm at the isocentre                                                                            |
| Magnification               | 1.294 at the isocentre                                                                                                         |
| View 1                      | LAO 30, CRA 0. The 10 mm appear as 8.5 mm                                                                                      |
| View 2                      | RAO 30, CRA 20. The 10 mm appear as 9.8 mm                                                                                     |
| Angle between the beams     | 62 degrees                                                                                                                     |
| Shift of the image for 1 mm | 4.66 pixels at the isocentre, parallel to the detector                                                                         |
| Width in the image          | 5.6 pixels at the narrowest point, 14.0 pixels for the normal lumen                                                            |

**To remember.** All values of the narrowing are invented, and the geometry consists of midpoints of a simulation. Use them to compare methods, and not as typical clinical values.

## 9. Open questions

- **How accurate is the geometry of a routine coronary examination?** The studies read here report the bending of a prototype and the failure of alignments started from the header. A distribution of the errors for clinical coronary machines, separated into the bending of the arm, table movement, and breathing, would show how much correction a method needs.
- **How much shape can the intensity add?** The thickness along the beam is contained in the image, but bone, scatter, and contrast agent disturb it. An experiment with known elliptic lumens, moving background, and measured scatter could establish whether two views with intensity determine an area better than two outlines.
- **How often does no suitable pair of views exist?** In one study of a single centre, 20 of 225 narrowings could not be analysed, most of them because of overlap, foreshortening, or a tortuous course. For examinations that were not planned for reconstruction, the share is likely to be higher, but we found no such count.
- **Does image processing for low dose change a diameter?** In the study described in §5, the readers judged the quality of the image. A comparison of measured diameters of known objects, with and without processing and at the same dose, would answer the question.

## 10. Check yourself

**Explain**

1.  Two arteries cross in an angiogram. Why does the image not show which one is in front, although a photograph would?
2.  Two noise-free views with exact geometry are given. Why do they still not determine the slice of 16 × 16 pixels, and why does a better detector not help?
3.  A band of bone runs behind a part of an artery. A reconstruction method reads the logarithm of each pixel as the length of the ray inside the lumen. Which two assumptions about the X-rays does this need, and which error do you expect in this part, even after the shadow of the bone has been removed?

**Estimate**

4.  A straight segment of 20 mm is tilted by 45 degrees against the plane of the detector. How long does it appear, apart from the magnification?
5.  The scale of an image is set at the isocentre, 765 mm from the source. The vessel lies 100 mm closer to the source. How large is the error, and what is the measured value of a true diameter of 2.5 mm?
6.  A slice of 8 × 8 pixels is measured by its row sums and its column sums. How many independent equations are there, and how many independent patterns remain undetermined?
7.  A pixel receives 200 photons. How large is its relative noise, and how many photons would halve it?
8.  A narrowest diameter of 1.6 mm lies at the isocentre of the geometry used in this lecture. How many pixels wide is it in the image, and to how many pixels does an error of 0.1 mm correspond?

**Diagnose**

9.  A reconstruction from two views agrees with a reference in all diameters, but the lengths measured in one of the two images are 30% too short. In another patient, all diameters and lengths are 7% too large, whereas the diameter stenosis is right. What is the probable cause in each case?
10. Two views of the LAD were matched by their ECG. The projected vessel is displaced by about 20 pixels against the image in the second view. Which causes are possible, and which observation could distinguish them?

**Decide**

11. View 1 of the running example is LAO 30. For the second view you can choose between three positions: (a) LAO 45 with CAU 25, 29 degrees from view 1, with a foreshortening of 49%, (b) LAO 0 with CRA 30, 41 degrees from view 1, with 1%, or (c) RAO 30 with CRA 20, 62 degrees from view 1, with 2%, but with another branch lying across the narrowing. Which one do you take?
12. A colleague suggests improving a reconstruction from two views by doubling the dose of each. When does this help, and when does it not?

Answers

1.  The pixel holds the sum of the attenuation along the ray, and a sum does not depend on the order of its terms. In a photograph the nearer object covers the farther one (§2).
2.  The 32 sums contain 31 independent equations for 256 unknowns. The remaining patterns change no measured value, so they are absent from the data and not merely hidden by noise (§6).
3.  All photons have the same energy, and no scattered photons reach the detector. In reality the bone removes mainly the photons of low energy, which iodine absorbs best. The signal of the vessel is weaker there, and the lumen appears too thin along the beam. Removing the shadow of the bone does not change this (§4).
4.  20 × cos 45° = 14.1 mm (§2).
5.  765 ÷ 665 = 1.150, so all sizes are 15% too large. The diameter is measured as 2.88 mm (§2).
6.  8 + 8 − 1 = 15 independent equations. 64 − 15 = 49 = 7 × 7 patterns remain (§6).
7.  1 ÷ √200 = 7%. Half of that needs four times as many photons, 800 (§5).
8.  A pixel covers 0.278 × 765 ÷ 990 = 0.215 mm at the isocentre. The narrowing is 1.6 ÷ 0.215 = 7.4 pixels wide, and 0.1 mm is a little less than half a pixel (§5).
9.  In the first case foreshortening in this image, by a tilt of about 45 degrees, because only the length is affected. In the second case a wrong depth or scale, for example a vessel about 50 mm closer to the source than assumed, because all sizes share the factor and the ratio of two diameters is right (§2).
10. Breathing, a movement of the table, a wrong angle, or a difference in phase that the ECG does not show. A shift of the table moves all structures, including the ribs and the spine. Breathing moves the heart and the diaphragm much more than the spine. If the displacement changes between images of one film, it comes from the heart or from breathing (§3, §7).
11. View (b). In (a) the segment runs partly towards the source, and the beams are close together. In (c) the angle is the best, but the overlap prevents the measurement of the diameter. In (b) a depth error is only sin 62° ÷ sin 41° = 1.3 times as large as in (c) (§6).
12. It helps if noise limits the location of the edges, and then by a factor of √2. It does not help against the missing cross-section, overlap, a wrong geometry, or movement (§5, §6).

## 11. Limits of the evidence

**In short.** The geometry and the count of the missing information follow from calculation and are certain within their assumptions. The clinical numbers come from single hospitals and small groups. The number of photons, the amount of scatter, and the exposure time in coronary angiography are estimated or assumed here.

The lecture combines results of different strength, and they should not be used with equal confidence.

- **Calculated results.** Foreshortening, magnification, the projection matrix, and the count of undetermined patterns are exact for the stated geometry. The narrowing itself, its direction, and its two views are invented, and the distances are midpoints of a simulation.
- **Illustrations.** The effect of bone uses two energies and chosen amounts of iodine, water, and bone. The effect of scatter uses chosen ratios. The number of photons is our estimate from one published dose at the detector for each image. These examples show directions and orders of magnitude.
- **Clinical measurements.** Movement was measured in 10 patients, the left artery in seven and the right one in four. Four of the patients had an enlarged and weakened heart. The doses come from hospitals that had reduced them deliberately. The share of narrowings excluded because of overlap comes from one hospital, in which the views had been planned for this analysis.
- **Missing measurements.** We found no measured distribution of geometry errors, no scatter ratio, and no detector blur for coronary angiography in the texts read here.

The statements without a small number are general physics and geometry or our own calculations.

**To remember.** Trust the geometry and the counts, and check the physical values against your own machine before you use them.

Table of evidence

The table lists each main result with its source, the kind of evidence, and the number of cases.

| Result                                                                        | Source                                                   | Kind of evidence                                                                                         | Cases                                             |
|:------------------------------------------------------------------------------|:---------------------------------------------------------|:---------------------------------------------------------------------------------------------------------|:--------------------------------------------------|
| Distances and pixel size of the example                                       | Wang et al. 2024 (Wang et al. 2024 (DeepCA))             | settings of a simulation, coronary, preprint                                                             | none                                              |
| Mean dimensions of narrowings, FFR, and narrowings that could not be analysed | Akrawi et al. 2025 (Akrawi et al. 2025 (VERMONT))        | patients, one hospital, prospective, dimensions from a commercial reconstruction                         | 225 narrowings, 205 of them analysed              |
| Error of FFR from the reconstruction alone                                    | Solanki et al. 2021 (Solanki et al. 2021)                | printed solid models, no movement, authors’ own method                                                   | 45 reconstructions of 15 branches in six models   |
| Threshold of 0.80                                                             | FAME, 2009 (Tonino et al. 2009 (FAME, abstract))         | randomised trial, several hospitals, abstract read                                                       | 1,005 patients                                    |
| Foreshortening in views used in practice                                      | Tu et al. 2011 (Tu et al. 2011)                          | patients, one hospital, calculated from the authors’ reconstruction, three authors from a software maker | 67 vessels                                        |
| Bending of the arm                                                            | Daly et al. 2008 (Daly et al. 2008)                      | calibration of a prototype of a mobile C-arm                                                             | one machine                                       |
| Alignment started from the header, 180.3 mm                                   | Gopalakrishnan et al. 2025 (Gopalakrishnan et al. 2025b) | patients, brain and not heart, one hospital, preprint                                                    | 122 images of 50 patients                         |
| Scatter ratios                                                                | Sisniega et al. 2013 (Sisniega et al. 2013 (abstract))   | simulation of an object of 16 cm, abstract read                                                          | none                                              |
| Dose, contrast agent, number of films                                         | Buytaert et al. 2020 (Buytaert et al. 2020)              | patients, one hospital, 20 per group, one group from an earlier study                                    | 40 patients                                       |
| Dose at the detector, effective dose                                          | Kuon et al. 2015 (Kuon et al. 2015 (abstract))           | patients, one operator, abstract read                                                                    | 100 patients                                      |
| Image quality at 53% less dose                                                | ten Cate et al. 2015 (ten Cate et al. 2015)              | patients, judged by eye, one author from the manufacturer                                                | 39 patients                                       |
| Movement by heart and breathing                                               | Shechter et al. 2006 (Shechter et al. 2006)              | patients, biplane, movement from the authors’ reconstruction                                             | 10 patients (left artery in seven, right in four) |

**To remember.** No clinical number in this lecture has been confirmed here by a second independent hospital. Look for local values before you design an experiment around one of them.

## Further reading

- Shechter et al. (2006), on the movement of the coronary arteries: the tables with displacement and speed for each landmark, by heartbeat and by breathing (Shechter et al. 2006).
- Solanki et al. (2021), on reconstruction for the calculation of FFR: a complete chain from two views to a pressure ratio, with the error of each step on printed models (Solanki et al. 2021).
- Buytaert et al. (2020), on conventional and rotational coronary angiography: how an examination proceeds and what each run contributes to the dose (Buytaert et al. 2020).
- Gopalakrishnan et al. (2025), on aligning CT with X-ray images: the appendix explains which parts of the geometry the header contains (Gopalakrishnan et al. 2025b).
- Clackdoyle and Noo (2019), on cone-beam geometry: a careful account of what can and cannot be reconstructed from cone beams, for readers of the Research parts (Clackdoyle and Noo 2019).
- Frikel and Quinto (2014), on limited angles: which edges are visible and where artefacts arise (Frikel and Quinto 2014).

## References

- Akrawi et al. 2025 (VERMONT). VERMONT: Vessel Fractional Flow Reserve (vFFR) Assessment of Stenosis Severity: A Prospective Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC12679524/
- Akrawi et al. 2026 (VERMONT μQFR). VERMONT μQFR: Diagnostic Accuracy of Murray Law‐Based 2D‐μQFR Compared to 3D‐μQFR and vFFR. https://pmc.ncbi.nlm.nih.gov/articles/PMC13667326/
- Buytaert et al. 2020. Combining Optimized Image Processing With Dual Axis Rotational Angiography: Toward Low‐Dose Invasive Coronary Angiography. https://pmc.ncbi.nlm.nih.gov/articles/PMC7670532/
- Clackdoyle and Noo 2019. Quantification of Tomographic Incompleteness in Cone-Beam Reconstruction. https://pmc.ncbi.nlm.nih.gov/articles/PMC7837589/
- Daly et al. 2008. Geometric calibration of a mobile C-arm for intraoperative cone-beam CT. https://pmc.ncbi.nlm.nih.gov/articles/PMC2809734/
- DICOM PS3.3, XA Positioner Module. Note. https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.7.5.html
- Frikel and Quinto 2014. A paradigm for the characterization of artifacts in tomography. https://arxiv.org/abs/1409.4103
- Gopalakrishnan et al. 2025b. Rapid patient-specific neural networks for intraoperative X-ray to volume registration. https://arxiv.org/abs/2503.16309
- Kuon et al. 2015 (abstract). Latest-generation catheterization systems enable invasive submillisievert coronary angiography. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/24317020?resultType=core&format=json
- Lee et al. 2012. Assessment of three dimensional quantitative coronary analysis by using rotational angiography for measurement of vessel length and diameter. https://link.springer.com/article/10.1007/s10554-011-9993-0
- Maas et al. 2024. NeRF-CA: Dynamic Reconstruction of X-ray Coronary Angiography with Extremely Sparse-views. https://arxiv.org/abs/2408.16355
- Moriakov et al. 2022. End-to-end Memory-Efficient Reconstruction for Cone Beam CT. https://arxiv.org/abs/2205.07358
- Navab et al. 1998 (abstract). 3D reconstruction from projection matrices in a C-arm based 3D-angiography system. https://doi.org/10.1007/bfb0056194
- NIST, iodine. NIST: X-Ray Mass Attenuation Coefficients. https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z53.html
- NIST, liquid water. NIST: X-Ray Mass Attenuation Coefficients. https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html
- NIST, material constants (table 2). NIST: X-Ray Mass Attenuation Coefficients. https://physics.nist.gov/PhysRefData/XrayMassCoef/tab2.html
- Ren et al. 2026. PPCAR-Net: Projection-Refined Parametric 3D Coronary Artery Reconstruction from Sparse X-ray Angiographic Views. https://arxiv.org/abs/2610.09383
- Shechter et al. 2006. Displacement and Velocity of the Coronary Arteries: Cardiac and Respiratory Motion. https://pmc.ncbi.nlm.nih.gov/articles/PMC2396264/
- Sisniega et al. 2013 (abstract). Monte Carlo study of the effects of system geometry and antiscatter grids on cone-beam CT scatter distributions. https://pmc.ncbi.nlm.nih.gov/articles/PMC3651212/
- Solanki et al. 2021. The importance of three dimensional coronary artery reconstruction accuracy when computing virtual fractional flow reserve from invasive angiography. https://www.nature.com/articles/s41598-021-99065-7
- ten Cate et al. 2015. Novel X-ray image noise reduction technology reduces patient radiation dose while maintaining image quality in coronary angiography. https://pmc.ncbi.nlm.nih.gov/articles/PMC4608924/
- Tonino et al. 2009 (FAME, abstract). Fractional flow reserve versus angiography for guiding percutaneous coronary intervention. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/19144937?resultType=core&format=json
- Tu et al. 2011. In vivo assessment of optimal viewing angles from X-ray coronary angiography. https://eurointervention.pcronline.com/article/in-vivo-assessment-of-optimal-viewing-angles-from-x-ray-coronary-angiography
- Unberath et al. 2018. DeepDRR -- A Catalyst for Machine Learning in Fluoroscopy-guided Procedures. https://arxiv.org/abs/1803.08606
- Vorbau and Poludniowski 2024. Technical note: SpekPy Web—online x‐ray spectrum calculations using an interface to the SpekPy toolkit. https://pmc.ncbi.nlm.nih.gov/articles/PMC10929988/
- Wang et al. 2024 (DeepCA). DeepCA: Deep Learning-based 3D Coronary Artery Tree Reconstruction from Two 2D Non-simultaneous X-ray Angiography Projections. https://arxiv.org/abs/2407.14616
- Zha et al. 2024. R²-Gaussian: Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction. https://arxiv.org/abs/2405.20693
