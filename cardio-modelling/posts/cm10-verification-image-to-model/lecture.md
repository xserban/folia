# Verification, validation, and the image-to-model workflow

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm10-verification-image-to-model/ · Version 0.8 (2026-12-29) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Zhu et al. 2026, Fractional Flow Reserve (FFR)], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. This lecture closes the series and builds on cm5, cm8, and cm9. It also uses the grid study of M2.*

## Introduction

A patient has chest pain on exertion. Computed tomography (CT) shows that a coronary artery is narrowed to half of its diameter. Whether this narrowing limits the blood supply of the heart muscle cannot be read from the image alone. It can be measured with a pressure wire passed through the narrowing, an invasive procedure. It can also be computed: the vessel is outlined in the image, a flow problem is solved in the resulting shape, and the pressure behind the narrowing is reported. If the computed pressure is trustworthy, some patients can avoid the wire.

This lecture asks what evidence each step from the image to the prediction needs before the result may be trusted for a stated purpose.

The result of interest is the fractional flow reserve (FFR). It is approximated as the ratio of the pressure behind the narrowing to the pressure in the aorta, under maximal blood flow [Zhu et al. 2026, Fractional Flow Reserve (FFR)], and a value of 0.80 or less is generally considered significant [Zhu et al. 2026, Fractional Flow Reserve (FFR)]. In this lecture it is called the *pressure ratio*. The worked case is synthetic, so that its true shape is known: a vessel 3 mm wide whose throat has a diameter of 1.5 mm. The computed ratio is 0.85, close enough to 0.80 for small errors to matter.

**Overview.** §1 defines verification, validation, calibration, uncertainty quantification, and credibility. §2 follows the case from the image to the pressure ratio, and shows what the pixels do to it. §3 tests whether the solver solves its equations, and §4 how far the result still depends on the grid. §5 turns to validation, with published comparisons and what each of them covers. §6 adds the sources of error and asks which is largest in the example. §7 relates the evidence to the decision it supports, and §8 to what another group needs to repeat the work. §9 shows how the lectures of the series fit into this scheme, and §10 collects a checklist and defaults.

**Related lectures.** The formula for the pressure lost in a stenosis is derived in cm5, which also treats wall shear stress and moving walls. Discretisation and solvers belong to cm8, estimation and the propagation of uncertainty to cm9, and the circuits behind an outlet to cm2 and cm7. M2 derives the observed order, the grid convergence index, and the method of manufactured solutions. They are used here and not derived again.

## Background

This section collects terms that the lecture uses without further explanation. Its statements are standard background, not read for this lecture, unless a source is given.

**Resistance and flow.** For steady flow $Q$, a vessel or a vascular bed with a pressure drop $\Delta p$ has the resistance $\Delta p/Q$. The small vessels behind a coronary artery carry most of the resistance. During an FFR measurement a drug widens them, and the flow is then called hyperaemic. Their resistance is assumed to remain roughly constant in this state [Zhu et al. 2026, Fractional Flow Reserve (FFR)].

**Grids and orders.** A solver replaces the flow field by values on a grid with $N$ cells across the radius. If the error falls in proportion to $1/N^p$, the scheme has the order $p$. Doubling $N$ divides the error by four for $p = 2$. The observed order is the exponent found in a computation, as opposed to the one expected from theory.

**Bias and scatter.** Repeated results can differ from the true value in two ways. The *bias* is the average difference. The *scatter* is the variation around this average, expressed as a standard deviation. Repeating a procedure reveals the scatter but not the bias.

**Limits of agreement and confidence limits.** For two methods applied to the same cases, the limits of agreement are the mean of the differences plus and minus about two standard deviations. If the differences follow a bell curve, about 95% of them lie in between. A *confidence limit* describes how well an average or a share is known, and it moves closer to the estimate with more cases.

**Pixel and resolution.** A pixel is one cell of an image, and a voxel one cell of a volume. Spatial resolution is the smallest distance at which two objects can be told apart. It is set by the scanner and the reconstruction, and is described here by a blur. Smaller pixels alone do not improve it.

**Diagnostic accuracy.** A test sorts cases into positive and negative. Sensitivity is the share of the cases with the condition that the test calls positive, and *specificity* the share of the cases without it that the test calls negative. *Accuracy* is the share of all cases sorted correctly. The positive predictive value is the share of positive results that are right, and it depends on how common the condition is. All four depend on the threshold, here 0.80, and on the reference that decides what is true.

## 1. Terms

**In short.** Verification asks whether the equations were solved correctly. Validation asks whether they describe the patient or the experiment well enough, which only measurements can show. Calibration adjusts the model to measurements, and those measurements cannot then serve as a test. Credibility is the trust that all this evidence justifies for one stated use. Agreement between two programs or two teams is none of the last three. Uncertainty quantification estimates how far uncertain inputs can shift the result.

Suppose that the solver of §2 returns a ratio of 0.85 and that a pressure wire reads 0.78 in the same artery. The difference may come from a mistake in the program, a coarse grid, a wrong diameter, a wrong assumption about the flow, or the wire itself. The terms below follow a review of computational evidence that takes its definitions from engineering standards (Review of in silico evidence, 2026).

**Verification** is the process of determining that a computational model accurately represents the underlying mathematical model and its solution [Review of in silico evidence, 2026, Verification]. It compares a computation with mathematics and needs no patient. It has two parts. Code verification asks whether the program is correct, and calculation verification, also called solution verification, estimates the numerical error of a particular result [Review of in silico evidence, 2026, Verification].

**Validation** is the process of assessing the degree to which the computational model is an accurate representation of the reality of interest [Review of in silico evidence, 2026, Validation]. The measurement on the other side is called the comparator. It has errors of its own, so a validation needs attention to both the model and the comparator [Review of in silico evidence, 2026, Validation]. An early review of the subject, following earlier authors, describes the two activities as “solving the equations right” and “solving the right equations” [Roache 1997, Verification and Validation: Numerical versus Conceptual Modeling], and adds that a code cannot be validated, only a calculation or a range of calculations [Roache 1997, Verification and Validation: Numerical versus Conceptual Modeling].

**Calibration** infers parameters so that the output of the model comes closer to the measurements [Colebank et al. 2024, MODEL CALIBRATION]. The same guideline distinguishes it from validation, which assesses whether a model can reproduce observations without inferring its parameters to match them [Colebank et al. 2024, MODEL CALIBRATION]. A model that was fitted to a cuff pressure should reproduce this pressure, and its agreement with it is no test. It can still be validated against another quantity, such as a pressure difference measured by catheter (§5).

**Uncertainty quantification** estimates the uncertainty of the output from the known or assumed uncertainties of the inputs [Review of in silico evidence, 2026, Assessing the credibility of in silico evidence]. cm9 treats its methods, and §6 applies it to the case.

**Credibility** is the trust in the predictive capability of a computational model for its context of use [Review of in silico evidence, 2026, Model credibility]. The context of use defines the specific role and scope of the model in answering the question of interest [Review of in silico evidence, 2026, Context of use]. The same model may have enough for choosing which patients to examine further and too little for replacing the examination.

| Term                       | What is compared         | With what                           | Needs measurements           |
|----------------------------|--------------------------|-------------------------------------|------------------------------|
| Code verification          | the program              | a problem whose answer is known     | no                           |
| Solution verification      | one result               | the same result on finer grids      | no                           |
| Calibration                | the output of the model  | data used to set its parameters     | yes                          |
| Validation                 | the prediction           | data not used to set its parameters | yes                          |
| Uncertainty quantification | the spread of the output | the uncertainty of the inputs       | for the ranges of the inputs |
| Credibility                | all the evidence         | what the decision requires          | indirectly                   |

### Agreement between models

Two programs may agree although both solve the wrong equations. The early review discusses a simplified flow code that agrees with a more complete one. This shows that the simplification is justified, but to claim validation would be over-reaching, since no comparison with experiment has been made [Roache 1997, Inadequate Error Taxonomies]. If two programs solve the same equations, their agreement supports the verification of both, and still says nothing about the patient.

#### Origin and use of the words (research level)

The assignment of the two words is a convention. The author of the early review calls the choice originally arbitrary [Roache 1997, Verification and Validation: Numerical versus Conceptual Modeling] and mentions that he had used the opposite one himself. In machine learning, a *validation set* is used to choose a model and therefore belongs to what is called calibration here. In a paper that combines both fields, each use should be stated.

The word *validation* is also used more loosely. A study of flow through narrowings states that its model was validated against two independent sources [Gamilov et al. 2026, Validation of the synthetic database]. The first is another numerical model, with a mean deviation of 2.17% [Gamilov et al. 2026, Validation of the synthetic database]. Only the second, a laboratory experiment, is a validation in the sense used here (§5).

## 2. From the image to the pressure ratio

**In short.** An image gives the shape of the vessel only to within a fraction of a pixel, and it gives neither the flow nor the resistance behind the vessel. Both must be estimated or assumed. In this example, which starts close to the limit, a diameter that is too small by a third of a pixel changes the decision. Even the position of the artery relative to the pixels can do so, with the same image quality and the same rule for outlining.

### The steps

A textbook lists four steps of geometric processing: acquisition of the images, enhancement, segmentation, and generation of the mesh [Textbook on modelling the cardiovascular system (preview), Section 2.1 Geometric vascular data]. Segmentation decides which points belong to the open channel of the vessel, the lumen. Boundary conditions, blood properties, and a solver complete the model.

### The case

The vessel is 3 mm wide, which a simulation study calls typical of a major coronary artery [Gamilov et al. 2026, Synthetic database of pressure drops across stenoses]. Over a length of 12 mm it narrows smoothly to 1.5 mm and opens again. Blood has a density of 1060 kg/m³ and a viscosity of 3.5 mPa·s, as in the rest of the series. The remaining values are our assumptions and describe no particular patient: an aortic pressure $p_a$ of 100 mmHg, and a flow of 4.24 mL/s if the vessel were open, which is a mean speed of 0.6 m/s. This lies within the 0.2 to 1.2 m/s that a modelling study uses to cover coronary flow from rest to hyperaemia [Buoso et al. 2019, Section 3.3 ROM training].

The small vessels behind the artery are represented by one resistance $R_m$, with the venous pressure neglected. The open vessel is taken to lose no pressure, so $R_m = 100/4.24 = 23.6$ mmHg·s/mL. The flow $Q$ through the narrowed vessel then follows from

$$
p_a - \Delta p(Q) = R_m\,Q, \qquad \mathrm{FFR} = \frac{p_d}{p_a} = 1 - \frac{\Delta p}{p_a},
$$

where $\Delta p$ is the pressure lost and $p_d$ the pressure behind the narrowing, read 20 mm behind its end.

Two models supply $\Delta p(Q)$.

- **The formula.** The loss of the jet that spreads behind the throat (cm5), plus Poiseuille’s friction summed along the vessel (cm4).
- **The solver.** A small program written for this lecture. It solves the axisymmetric flow equations for a tube that narrows gradually, station by station along the vessel. It assumes steady laminar flow, a rigid wall, constant viscosity, a pressure that is uniform over each cross-section, and negligible friction in the direction of the flow.

The solver gives $Q = 3.60$ mL/s, $\Delta p = 15.0$ mmHg, and a pressure ratio of 0.85. The Reynolds number on the diameter is 463 in the vessel and 926 in the throat. At the same flow the formula gives 13.4 mmHg, of which 9.3 come from the jet and 4.1 from friction. If the formula is used throughout, the ratio is 0.86. §6 solves the steady equations without the simplification of the solver and compares all calculations with a published simulation.

### From pixels to a diameter

Spatial resolution is about 0.2 mm for projection angiography and 0.4 mm for its rotational form [Textbook on modelling the cardiovascular system (preview), Section 2.1.1 Acquisition of clinical images], and better than 1 mm for CT angiography [Textbook on modelling the cardiovascular system (preview), Section 2.1.1 Acquisition of clinical images]. Our synthetic image uses pixels of 0.4 mm, an assumption, so the throat is fewer than four pixels wide. A blur with a standard deviation of 0.3 mm, also assumed, mixes bright blood with dark surroundings at the edge. The outline is found with a common rule, a threshold halfway between the peak intensity in the lumen and the background [Textbook on modelling the cardiovascular system (preview), Section 2.1.3 Image segmentation]. The diameter is that of a circle with the area of all pixels above the threshold.

**Figure 1.** A threshold on a coarse image returns a diameter that depends on the rule and on the position of the grid, and the pressure ratio follows. *Try:* move the grid by half a pixel. The diameter changes from 1.35 to 1.56 mm, and the ratio moves from below 0.80 to well above it. Then lower the threshold to 40%. The section is synthetic, without noise, calcium, or motion. The solid curve keeps the resistance behind the vessel, the dashed curve keeps the flow.

Over random positions of the grid, the estimated diameter is 1.42 mm on average with a standard deviation of 0.07 mm, and it ranges from 1.28 to 1.56 mm (ours). The average is too small because the edge is curved. After blurring, only 42% of the full intensity remains at the true outline, so the contour at half of the intensity lies inside it. The peak of the narrow spot is lowered too. This reduces the threshold and compensates a part of the error: with half of the full intensity as threshold, the average would be 1.35 mm. The sign of the error depends on the blur. With a blur of 0.5 mm the average is 1.60 mm, which is too large (ours). For the open 3 mm vessel the error at a blur of 0.3 mm is only 0.07 mm. A threshold of 40% instead of 50% raises the average for the throat to 1.58 mm. In this image the choice of the rule shifts the result by more than the scatter does.

The pressure ratio equals 0.80 at a throat diameter of 1.38 mm. An error of 0.12 mm, or 0.3 of a pixel, is therefore enough to change the class of this artery, and 35% of the random grid positions do so. This margin belongs to the example. It follows from the starting value of 0.85 and from the assumed flow. With a speed of 0.5 instead of 0.6 m/s in the open vessel, the ratio would be 0.88 and the margin 0.22 mm (ours).

| Throat diameter (mm)                  | 1.1  | 1.3  | 1.4  | 1.5  | 1.6  | 1.9  |
|---------------------------------------|------|------|------|------|------|------|
| Ratio with the resistance kept        | 0.64 | 0.76 | 0.81 | 0.85 | 0.88 | 0.94 |
| Ratio with the flow kept at 3.60 mL/s | 0.38 | 0.70 | 0.79 | 0.85 | 0.89 | 0.95 |

Defining the boundary of the lumen generally requires considerable experience [Textbook on modelling the cardiovascular system (preview), Section 2.1.3 Image segmentation]. Repeated work of one person varies. One CT image was segmented five times by the same user with the same settings [1D vascular networks from segmented images, 3D Rendering]. It showed the lung arteries of one healthy volunteer [1D vascular networks from segmented images, Image Analysis], with voxels of 0.68 × 0.68 × 5 mm [1D vascular networks from segmented images, 3D Rendering]. The systolic pressures that a one-dimensional model computed from the five versions differed by more than 15 mmHg [1D vascular networks from segmented images, Network Pruning], and by about 5 mmHg once all versions were cut to the same number of vessels [1D vascular networks from segmented images, Network Pruning].

### Boundary conditions

At the artificial ends of the domain, pressure or flow should be known, but this would require invasive measurements that cannot easily be carried out [Textbook on modelling the cardiovascular system (preview), Introduction]. Without them the condition has to be assumed, and the result depends on its form. In the case a resistance is prescribed, and in the lower row of the table the flow. With a prescribed flow, the pressure loss grows much faster as the throat narrows, because nothing lets the flow fall. At 1.1 mm the two conditions give 0.64 and 0.38 from the same shape and the same solver. The condition at the outlet is part of the model and must be reported with it.

The value is uncertain as well. With a resistance 20% lower than assumed, the ratio of the case falls from 0.85 to 0.80, and with one 25% higher it rises to 0.89 (ours). A review calls outlet conditions often the most influential and uncertain component of coronary FFR modelling [Zhu et al. 2026, 3D Navier-Stokes Equations, ‘Outlet BC’] and notes that the inflow of a patient is often estimated from vessel size and heart muscle mass [Zhu et al. 2026, 3D Navier-Stokes Equations, ‘Boundary Conditions (BC)’].

#### Definition of the pressure behind the narrowing (research level)

The pressure recovers slowly behind the throat. In the solver, the loss is 17.4 mmHg if the pressure is read 5 mm behind the end of the narrowing, 15.0 mmHg at 20 mm, which is the definition used here, and 13.8 mmHg at 40 mm. At 20 mm the flow next to the wall is still reversed. A real jet at this Reynolds number can become irregular and mix faster (cm5), which the solver cannot show. The position of the reading must be stated and must be the same in the computation and in the measurement.

#### Limits of the solver (research level)

The equations are those of a thin boundary layer, applied to the whole tube. The pressure is taken as uniform over each section, and friction along the axis is neglected, so the solution can be computed station by station downstream. This requires a change of shape that is gradual compared with the radius. Here the steepest wall slope is 0.20 and the radius is an eighth of the length, so the neglected terms are small but not zero. §6 finds that they change the pressure loss of the case by less than 2%. Where the flow reverses, the transport of momentum by the reversed stream is switched off, a common device that allows the march along the vessel to continue (standard background, not read for this lecture). The result in the region of reversed flow is therefore an approximation even on an infinitely fine grid. The solver cannot represent a bend, an eccentric narrowing, a side branch, or an irregular jet. None of the tests in §3 and §4 can reveal these limits.

## 3. Code verification

**In short.** A program is tested on problems whose answer is known in advance. The test should measure how fast the error falls as the grid is refined, and the problems must together use every part of the program. A mistake in the treatment of the narrowing stays invisible if the program is tested only in a straight tube.

Three versions of the solver are compared. The first is the one used in this lecture. The second replaces a second-order difference along the vessel by a first-order one, as happens when a simple scheme is left in the program. The third omits the change of the radius from one term of the equations, a plausible slip in a derivation.

**A test with a known solution.** In a straight tube, developed laminar flow has a parabolic profile and a constant pressure gradient (cm4). All three versions reproduce it, with the same errors, and with the observed order 2.00. A report could truthfully say that the third version was verified against Poiseuille flow. The test is blind to both mistakes, because in this flow nothing changes along the vessel.

**A test with a manufactured solution.** Here the solution is chosen first: a velocity field and a pressure in a narrowing tube, with a profile that changes along the vessel. Inserting them into the equations leaves a remainder, which is added to the solver as a known force. The chosen fields are then the exact solution of the changed equations, so the error of the program is known. M2 describes this method of manufactured solutions and what it cannot detect. The chosen field does not need to be realistic, but the test covers only the terms that it uses.

| Version                | Observed order of the pressure | Reading                              |
|------------------------|--------------------------------|--------------------------------------|
| correct                | 1.99                           | as designed                          |
| first-order difference | 1.03                           | converges, more slowly than designed |
| missing term           | 0.0                            | converges to a wrong answer          |

**Figure 2.** The straight tube does not distinguish the three versions, and the manufactured solution does. *Try:* switch between the two tests and between the three quantities. Orders are computed from the grids with 80 and 160 cells across the radius, and the number of stations along the tube grows in proportion. Both tests use equations without units, at a Reynolds number of 100 formed with the radius and the mean speed.

The errors of the second version shrink steadily, so the order must be measured and not only the decrease of the error.

**A second field, with reversed flow.** The field above flows forward everywhere. It therefore never uses the rule that switches off the transport by reversed flow (§2), on which the worked case relies behind the throat. A second manufactured field has reversed flow near the wall, up to three quarters of the mean speed. The correct version reproduces it with the order 1.99 for the pressure, if the switch is counted as part of the equations. Measured against the equations without the switch, the error does not fall at all (order 0.02, both ours). The test thus confirms that the switch is programmed as intended. It also shows that the switch is a change of the equations, which no finer grid removes.

Passing these tests says that the program solves the equations of §2. It does not say that these equations describe a coronary artery.

#### A manufactured solution for a simple equation (research level)

For the equation $u' = -u$, one can choose $u = \sin x$. Since $u' = \cos x$ is not equal to $-\sin x$, the choice does not solve the equation. It solves $u' = -u + s$ with the added force $s = \cos x + \sin x$. A program for the first equation is run with this force, and its result is compared with $\sin x$.

#### Test cases of other groups (research level)

For the flow in complex shapes, collections of published models can serve as test cases. The Vascular Model Repository offers its models, among other purposes, to verify computational methods for fluid and solid mechanics [Vascular Model Repository (read 2026-12), ¶3]. The reference in such a comparison is another computation, and the comparison is only as strong as its verification. The activation benchmark in cm8 shows how far independent programs can differ on one well-defined problem.

## 4. Solution verification

**In short.** A correct program still makes an error that depends on the grid. Repeating the calculation on finer grids shows its size. Different results need different grids: the pressure loss settles early, the friction on the wall later. A small grid error does not reveal a wrong equation.

In a patient no exact solution exists. The result is therefore computed on at least three grids, and its changes are used to estimate the remaining error. For the case of §2, with the flow held at 3.60 mL/s, the pressure loss is 15.125, 15.057, and 15.042 mmHg with 20, 40, and 80 cells across the radius. The changes shrink by a factor of about 4.6 per doubling, which is an observed order of 2.2.

If the error falls as $1/N^p$, the error left on the finest grid is the last change divided by $2^p - 1$. Subtracting it gives the extrapolated result. The grid convergence index is 1.25 times this error, relative to the result. M2 derives both. The extrapolated loss is 15.038 mmHg and the index of the finest grid is 0.03%. Much finer grids confirm an error of 0.03%. The index is an error band based on experience and not a guaranteed bound.

**Figure 3.** Each result has its own grid error, and the band describes the grid only. *Try:* compare the pressure drop with the reversed wall shear stress, then select the version with a missing term. Its band is as narrow as that of the correct version, but its pressure drop is 2.9 instead of 15.0 mmHg. The horizontal axis on the right shows the square of the cell size, so that a second-order result lies near a straight line. The flow is fixed at 3.60 mL/s.

Three observations carry over to larger simulations.

- **The grid must be judged for the quantity that is reported.** The strongest reversed wall shear stress, behind the throat, has an index of 0.3%, ten times that of the pressure loss. In the aneurysm study cited in cm5 and cm8, the sensitivity to the mesh also rises from mean speed to wall shear stress and its gradients.
- **The index cannot always be computed.** The largest wall shear stress is 107.82, 107.83, and 107.95 Pa on the three grids. The second change is larger than the first, so the formula has no meaningful order. Two causes contribute. The maximum is read at grid points, and these move. If a parabola through the highest points is used instead, the second change is still larger than the first, so the coarse grids are also not yet in the range in which the error follows one power of the cell size (ours). The values still agree within 0.2%.
- **A small index does not replace code verification.** The version with a missing term has an index of 0.03% and is wrong by a factor of five. The first-order version has an index of 2.2% and a true error of 1.7%, so its band is honest. Its order of 1.0 reveals the mistake.

Other numerical settings, such as the tolerance of the iterative solver, the time step, and the length of the domain, need the same treatment. The pressure ratio changes by 0.0006 between 20 and 80 cells. The two positions of the pixels in Figure 1 alone changed it by 0.08, so further refinement would be wasted effort.

#### A common weaker procedure (research level)

Many papers refine the mesh until a result changes by less than a chosen percentage. One study of narrowings doubled the number of elements until the pressure changed by less than 1% [Gamilov et al. 2026, Synthetic database of pressure drops across stenoses], but in a vessel without a narrowing [Gamilov et al. 2026, Synthetic database of pressure drops across stenoses]. It then refined the mesh in the narrowing by a rule and checked vessels with 80% stenosis selectively [Gamilov et al. 2026, Synthetic database of pressure drops across stenoses]. In three dimensions, doubling the number of elements reduces their size by a factor of only $2^{1/3} = 1.26$. For a second-order scheme, a last change of 1% then leaves an error of about $1\%/(1.26^2 - 1) = 1.7\%$, and for a first-order scheme about 3.8% (ours). The remaining error is larger than the last change. The change should be reported together with the refinement ratio, or be converted into an index.

## 5. Validation

**In short.** A validation compares predictions with measurements that were not used to build the model. The result holds for the quantity, the people, and the conditions that were compared. A laboratory model, a small group of patients with a narrowed aorta, and a study of several hundred vessels answer different questions. Every accuracy needs its details: what was compared with what, in how many cases, in whom, by whom, per vessel or per patient, and whether the model had been fitted to the same data.

### Published comparisons

The five comparisons below concern pressure or flow in narrowed or branching arteries.

| Prediction and comparator                                                         | Cases                                                                                                                                                                                           | Fitted to the same data?                                                                                                            | Result                                                                                                                                         |
|-----------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------|
| One-dimensional model against pressure and flow in a silicone network             | 70 sites in one network [Alastruey et al. 2011, Results]                                                                                                                                        | no, parameters measured separately [Alastruey et al. 2011, Introduction]                                                            | mean error 2.5% for pressure and 10.8% for flow [Alastruey et al. 2011, Results]                                                               |
| Three-dimensional steady flow against pressure in a laboratory model              | one asymmetric shape that loses 67% of the diameter [Gamilov et al. 2026, Validation of the synthetic database], water [Gamilov et al. 2026, Validation of the synthetic database]              | no fit reported                                                                                                                     | mean deviation 3.55% [Gamilov et al. 2026, Validation of the synthetic database]                                                               |
| Three-dimensional model with outlet circuits against catheter pressure difference | 11 patients with aortic coarctation [Mercuri 2019, thesis, Section 6.4 Discussion], 5 of them after surgical repair                                                                             | tuned to cuff pressures with a one-dimensional model [Mercuri 2019, thesis, Section 6.2.3 Boundary conditions], not to the catheter | computed minus measured: mean −9 mmHg, limits of agreement −28 and +10 mmHg [Mercuri 2019, thesis, Section 6.3.2 Pressure gradients]           |
| FFR from CT against pressure wire, first study                                    | 103 patients, 159 vessels [Zhu et al. 2026, References], selection not described in the text read                                                                                               | not stated in the text read                                                                                                         | per vessel: mean difference −0.022 ± 0.116, accuracy [Zhu et al. 2026, References] 84% [Zhu et al. 2026, References]                           |
| FFR from CT against pressure wire, later software                                 | 254 patients [US regulator, review DEN130045, HeartFlowNXT], 484 vessels [US regulator, review DEN130045, HeartFlowNXT], known or suspected coronary disease, referred for catheter angiography | not stated in the text read                                                                                                         | per vessel: sensitivity 83.5% [US regulator, review DEN130045, HeartFlowNXT], specificity 85.8% [US regulator, review DEN130045, HeartFlowNXT] |

**The silicone network** is the first row. Its errors are averages for a model with a viscoelastic wall. No parameter was fitted: the geometry, the stiffness, and the boundary values were measured without fitting, apart from the shape of the velocity profile [Alastruey et al. 2011, Introduction]. The data were not new to the model, however. The viscoelastic wall law was studied to explain why an elastic model had disagreed with the same experiment [Alastruey et al. 2011, Introduction]. The error is larger for flow than for pressure, which the authors find consistent with the larger uncertainty of the flow measurements [Alastruey et al. 2011, Discussion].

**The laboratory narrowing** tests one shape. The authors state that further development requires validation with real patient data [Gamilov et al. 2026, Discussion].

**The coarctation study** is the third row. A coarctation is a narrowing of the aorta present from birth. The calibration itself did not always succeed. The outlet parameters were tuned in one dimension and transferred to the three-dimensional model [Mercuri 2019, thesis, Calculating the the peripheral compliances of the outflow 0D models], whose error against the cuff pressures was below 10% in only 6 of the 11 patients [Mercuri 2019, thesis, Section 6.3.1 Effectiveness of the tuning process]. In one patient the computed systolic pressure was 56% too high (ours, from the printed table). Several pressure differences were extracted from the simulation, and the −9 mmHg belong to the one that agreed best [Mercuri 2019, thesis, Section 6.3.2 Pressure gradients]. The quantity that matches the definition of the catheter value, the difference between the two pressure peaks, was in poor agreement [Mercuri 2019, thesis, Section 6.3.2 Pressure gradients]. From the printed table its mean difference is −16 mmHg, with a standard deviation of 15 mmHg (ours). In both cases the model is lower than the catheter [Mercuri 2019, thesis, Section 6.4 Discussion] on average. The author concludes that the model is not suitable for clinical use at this stage [Mercuri 2019, thesis, Abstract].

Two earlier studies used rigid walls (cm5). In 13 patients, with steady flow at peak systole, the mean difference was −0.5 ± 3.3 mmHg before the treatment [Goubergrits et al. 2015 (abstract), ¶4] and 3.0 ± 2.9 mmHg after it [Goubergrits et al. 2015 (abstract), ¶4]. In five patients, reported by the thesis, with pulsating flow, the error was −4.2 ± 4.9 mmHg at rest and −4.4 ± 21.9 mmHg under stress [Mercuri 2019, thesis, Section 1.5 Assessment of aortic coarctationwithanumericalmodel]. In the five patients the scatter was thus smaller than here at rest (10 mmHg for the difference that agreed best, ours) and larger under stress (Mercuri 2019, thesis).

**FFR from CT** has the largest comparisons. The fifth row comes from the review of one program by the regulator in the United States (US regulator, review DEN130045). The manufacturer conducted all three studies of FFR from CT named in this section [US regulator, review DEN130045, SUMMARY OF CLINICAL INFORMATION]. In the one of the fifth row, the wire data were reviewed by an independent laboratory [US regulator, review DEN130045, HeartFlowNXT]. Its numbers need the following qualifications.

- *Correct classes do not imply correct values.* The computed ratios were not precisely correlated with the measured ones across the range [US regulator, review DEN130045, HeartFlowNXT].
- *The error depends on the value.* In the same study, the average error against the wire for computed ratios above 0.90 was −0.01 ± 0.04. It was −0.03 ± 0.08 from 0.76 to 0.80, and −0.05 ± 0.11 at 0.70 or below (printed table, read from the page image).
- *Vessel and patient are different units.* The 484 vessels belong to 254 patients, so they are not independent. A patient counts as positive if one or more vessels are. Counted in this way, sensitivity and specificity were 86.3% and 78.7%, and the positive predictive value was 65.1% (printed table, read from the page image). About one in three patients called positive was negative by the wire.
- *The population was narrow.* Only 1.2% of the patients were Hispanic and none were Black [US regulator, review DEN130045, HeartFlowNXT]. Separately, the document states that it is not clear whether the results generalise beyond the population studied [US regulator, review DEN130045, BENEFIT/RISK DETERMINATION], which it describes as patients with symptoms of coronary artery disease who had a CT scan and a planned catheter examination [US regulator, review DEN130045, BENEFIT/RISK DETERMINATION].
- *An earlier study was less favourable.* With a previous version of the software [US regulator, review DEN130045, DeFACTO Study] and 252 patients [US regulator, review DEN130045, DeFACTO Study], the sensitivity per patient was 90%, but the specificity only 54% [Zhu et al. 2026, Representative diagnostic benchmarks], against 86.3% and 78.7% per patient in the later study.

### Uncertainty on both sides

A pressure wire is not the truth either. Such measurements vary with the quality of the hyperaemia, the drift of the sensor, and the position of the wire [Zhu et al. 2026, Reference standards and endpoint definition]. The wire itself can raise the pressure drop by up to 20%, depending on the vessel [Buoso et al. 2019, Section 1 Introduction]. For the difference of two pressures measured in a laboratory model, a review gives a standard deviation of about 5 mmHg and expects twice as much in patients [Nolte and Bertoglio 2022, Catheterization (invasive)]. It discusses them with an example from the aorta. A value for coronary pressure wires was not found in the texts read here.

Suppose that the case of §2 were measured. If the errors are independent, the standard deviation expected for the difference between computation and measurement is the root of the sum of squares of the three known parts (standard background, not read for this lecture):

$$
u = \sqrt{u_{\mathrm{num}}^2 + u_{\mathrm{input}}^2 + u_{\mathrm{meas}}^2} .
$$

With 0.0006 for the grid, 0.053 for the inputs (§6), and 0.05 for the 5 mmHg of the laboratory model at 100 mmHg, $u$ is 0.073 and $2u$ is 0.15. With the 10 mmHg expected in patients, they are 0.11 and 0.23. If the errors follow a bell curve, about 95% of the differences lie within $2u$. A smaller difference could then be explained by these three parts. It would be evidence neither of an error in the equations nor of their correctness. One patient cannot settle the question. Many patients reveal a common bias, because independent scatter averages out. They do not show whether it comes from the equations, the outlining rule, the assumed resistance, or the wire.

### Dependence on the group

Sensitivity, specificity, and accuracy belong to a model in a group. The same model is more often wrong in a group whose ratios lie close to 0.80.

**Figure 4.** One model error, several accuracies. *Try:* reduce the spread of the group from 0.20 to 0.06 without touching the model. The accuracy falls from about 80% to about 64%. All vessels are synthetic. The true ratios follow a bell curve cut at 1. The computed ratio has a bias of −0.02 and an adjustable scatter, and the reference has its own scatter. By default, the difference between the two has a standard deviation of 0.11, similar to the first study in the table.

For this reason a reported accuracy should come with the distribution of the measured values, and with the difference between computed and measured values across the whole range. Excluding difficult images also matters: it inflates the reported accuracy relative to practice [Zhu et al. 2026, Study design and bias (selection bias, reference standards)]. Poor image quality led to rejection in 2.9% of cases in a registry and in 8.4% in a consecutive clinical group [Zhu et al. 2026, CT-FFR]. In the study of the fifth row, 276 patients were enrolled [US regulator, review DEN130045, HeartFlowNXT] and 254 analysed, a loss of 8% (ours). The document does not give the reasons (US regulator, review DEN130045).

#### Definitions and goals of the comparisons (research level)

**Silicone network.** The two errors are not on one scale. The flow error is relative to the peak flow, and the pressure error to the pressure at each instant. With a purely elastic wall the errors were 3.0% for pressure and 15.7% for flow [Alastruey et al. 2011, Results], against 2.5% and 10.8% with the viscoelastic one. The diameters could not be assessed because they were not measured [Alastruey et al. 2011, Discussion].

**FFR from CT, later study.** The goals were set by the manufacturer. They were 65% for sensitivity and 55% for specificity [US regulator, review DEN130045, HeartFlowNXT], and they had not been agreed with the regulator [US regulator, review DEN130045, HeartFlowNXT]. The lower confidence limits per vessel, 75.3% and 81.5%, lie above them. (US regulator, review DEN130045)

**Coarctation.** The comparator has its own weakness, since imaging and catheter measurements are typically not performed simultaneously [Mercuri 2019, thesis, Section 6.4 Discussion]. In this study six patients were measured on the same day [Mercuri 2019, thesis, Section 6.1.3 Patient-specific pressures], the others up to 35 days later.

#### Agreement between teams (research level)

cm5 introduces the 2015 aneurysm challenge, with five aneurysms. An earlier one, launched in 2012, used a single aneurysm [Valen-Sendstad et al. 2018, Introduction]. Both asked many teams to compute the same case or cases. As far as the text read reports them, they measure the variation between computations and make no comparison with a measured flow. The authors of the 2015 challenge write that it is not at all clear that the majority should rule [Valen-Sendstad et al. 2018, Caveats]. The challenges are evidence about reproducibility (§8) and not about validity.

They are sometimes cited as proof that segmentation causes more variation than the solver. The report does not support this. In the 2012 challenge geometry, flow, and blood properties were given [Valen-Sendstad et al. 2018, Introduction], and the peak pressure drops agreed within 8% [Valen-Sendstad et al. 2018, Introduction]. The speed of the jet into the aneurysm, however, varied strongly, and several solutions were unstable where the rest were not [Valen-Sendstad et al. 2018, Introduction]. In the 2015 challenge everything varied at once. The authors see a prominent role for the inflow [Valen-Sendstad et al. 2018, Caveats], but cannot say to what extent segmentation or solver settings contributed [Valen-Sendstad et al. 2018, Caveats]. That the solver was a minor source is explicitly a speculation [Valen-Sendstad et al. 2018, Conclusions]. Two teams submitted two segmentations each with the same schemes for the flow and the solver, but in one of them the outflow branches differed in number and length [Valen-Sendstad et al. 2018, Intra-team Variability] as well. The wall shear stress in the parent artery differed by 45% [Valen-Sendstad et al. 2018, Intra-team Variability] and 20% [Valen-Sendstad et al. 2018, Intra-team Variability] on average over five cases. The 45% were driven by two of the five [Valen-Sendstad et al. 2018, Intra-team Variability].

## 6. The sum of the errors

**In short.** Each source of error is translated into its effect on the final number, and the effects are compared. In this example the uncertain resistance behind the vessel and the uncertain diameter dominate the inputs, and the grid is negligible. Which of the two is larger depends on how well each is known, so the ranking belongs to the example and not to cardiovascular models in general. The equations may add an error of similar size. Its size is not known here, and no study of the inputs reveals it.

cm9 carries the uncertainty of parameters through a model of the circulation to its predictions. Here the same is done for the pressure ratio of the case. The diameter has a standard deviation of 0.08 mm, close to the scatter found in §2. For the resistance behind the vessel we assume 20%, and for the viscosity 10%. Neither is a measured value. Twenty thousand synthetic vessels are drawn with independent errors, log-normal for the resistance and the viscosity and normal for the diameter, and solved with a fast interpolation of the solver.

| Source                       | Assumed standard deviation | Effect on the pressure ratio |
|------------------------------|----------------------------|------------------------------|
| Resistance behind the vessel | 20%                        | 0.043                        |
| Throat diameter              | 0.08 mm                    | 0.030                        |
| Viscosity                    | 10%                        | 0.001                        |
| Grid, 20 instead of 80 cells | –                          | 0.0006                       |
| All inputs together          |                            | 0.053                        |

The ratio is thus 0.84 ± 0.05. The distribution has a longer tail towards low values: 95% of the vessels lie between 0.72 and 0.93, and one in five lies at or below 0.80. Independent contributions add as squares (§5), so the largest source dominates more than the table suggests. The grid contributes about 0.01% of the variance.

**Figure 5.** The largest source depends on what is assumed about each input and on the case. *Try:* lower the uncertainty of the resistance from 20% to 10%. The diameter becomes the largest source. Then return to 20% and set a systematic error of −0.08 mm, as found for the threshold in §2. The share of vessels at or below 0.80 rises from about 20% to about 40%. The page draws 3,000 vessels, so the last digit may differ from the table. The errors are independent, and the error of the model equations is not included.

Three limits apply.

- **The ranking depends on the ranges.** With 10% uncertainty, the resistance contributes 0.021, less than the diameter. The order reverses if the resistance is known to better than 14%, or if the diameter is uncertain by more than 0.11 mm (ours).
- **A bias is not a scatter.** In the image of §2, the half-maximum rule makes the throat too narrow by 0.08 mm on average. Averaging over observers who use the same rule leaves this error in place. If it is unknown and counted as a further uncertainty of 0.08 mm, the diameter contributes 0.042, as much as the resistance (ours).
- **The error of the equations is missing.** It is treated separately below.

### The error of the equations

The formula and the solver of §2 differ by only 0.013 in the ratio. This closeness is not reassuring, because they share most of their assumptions. cm9 calls the remaining difference between a model and reality the model discrepancy.

**The simplification of the solver.** The full steady equations for laminar axisymmetric flow, solved for the same shape on three grids, keep the terms that the solver of §2 neglects (ours). In the coronary case the loss becomes 15.3 instead of 15.0 mmHg, and the ratio falls by 0.002. Here the simplification costs little.

**A published simulation.** It has a moving wall and pulsating flow in a carotid-sized tube that loses 75% of its area [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery]. Applied to this tube, the formula, the solver, and the full steady equations all give less than the largest pressure drop of the simulation, at each of three pairs of positions. The full steady equations close about half of the gap of the solver at best (details), so the simplification of the solver does not explain it alone. A comparison between models is not a validation, and this one cannot say which of the remaining differences is responsible.

As an illustration only, suppose that the true loss in the coronary case exceeded that of the solver by factors of the size found there, 1.2 to 1.4. The ratio would then be 0.83 to 0.81 instead of 0.85. This shift of 0.02 to 0.04 is comparable to the effects of the diameter and of the resistance. It is not an estimate for coronary arteries. For the case, the effect of pulsation and irregular flow remains unknown, and only a comparison with measurements can supply this term for the context of use (§5).

#### The published comparison (research level)

The published tube is 6 mm wide, with a throat of 3 mm [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery]. We read a largest flow of about 13.6 mL/s from the plots of the paper and apply the three calculations at this flow to the shape, the density, and the viscosity of the paper. The results are compared with the largest drops of the simulation, which occur around peak systole and not necessarily at the same instant (Figueroa et al. 2006).

| Pressure difference               | Published simulation                                                                               | Full steady equations | Solver of §2 | Formula of §2               |
|-----------------------------------|----------------------------------------------------------------------------------------------------|-----------------------|--------------|-----------------------------|
| Inlet to throat                   | about 30 mmHg [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery] | 16.1 mmHg             | 16.0 mmHg    | 13.8 mmHg, without friction |
| 1.5 cm on each side of the throat | 15.72 mmHg [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery]    | 14.5 mmHg             | 13.3 mmHg    | 9.1 mmHg                    |
| Inlet to outlet                   | 13.20 mmHg [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery]    | 10.5 mmHg             | 9.5 mmHg     | 10.2 mmHg                   |

(cm5 gives 8.3 mmHg for both lower values of the formula, because it uses the jet alone. Here wall friction is added.) The rows are three positions in one simulation, each with its largest drop, so they show a discrepancy and not whether it is systematic. The full steady equations close about half of the gap of the solver in the second row, about a quarter in the third, and almost nothing in the first.

Several other differences remain: the pulsation and the inertia of the blood, the moving wall, the transitional flow without axial symmetry [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery], our reading of the plot, inconsistent numbers in the paper (see below), and the numerical error of the published run, for which the paper reports no grid study of this case. The comparison cannot separate these contributions. The factors of 1.2 and 1.4 used above are those of the solver in the last two rows. They need not hold for the coronary case: the Reynolds number in the published throat is about 1530 against 926, and the narrowing is steeper.

The numbers of the paper are not fully consistent. Its stated Reynolds number of 2100 corresponds to 2.6 m/s in the throat, at which our solver gives about 29 mmHg for the first row but more than the simulation in the other two. The plotted flow gives 1.9 m/s. Even the sign of the difference thus depends on which number is used.

The factor also depends on where the pressure is read. For the formula it is 1.7 at 1.7 vessel diameters behind the end of the narrowing, where the pressure still recovers, and 1.3 at the outlet, 16 diameters behind it. With 1.3, the ratio from the formula falls from 0.86 to 0.83.

## 7. Credibility for a decision

**In short.** How much evidence is enough depends on the decision. A model that helps to choose who is examined further needs less than a model that replaces the examination. The evidence must also come from people, vessels, and images like those to which the model will be applied.

### Question, use, and risk

The terms of this section come from the standard ASME V&V 40-2018, which was developed for models that support the development and the regulatory review of medical devices [Review of in silico evidence, 2026, Assessing the credibility of in silico evidence]. It was not read for this lecture and is quoted through a review (Review of in silico evidence, 2026).

The assessment starts from the decision and not from the model. For the case, two contexts of use can be compared.

- **Use A.** The pressure ratio is considered with symptoms, the CT image, and other tests, to decide whether an invasive measurement is needed.
- **Use B.** The pressure ratio alone decides whether the narrowing is treated.

The question of interest is the specific question, decision, or concern that the model helps to address [Review of in silico evidence, 2026, Question of interest]. The model risk is the possibility that using the model leads to a decision that harms the patient or has other undesirable effects [Review of in silico evidence, 2026, Model risk]. It combines two factors. The *influence* of the model is its contribution relative to the other evidence [Review of in silico evidence, 2026, Model risk], and the *consequence* is the significance of the harm that follows from a wrong decision [Review of in silico evidence, 2026, Model risk].

For coronary arteries the consequences are described in the regulatory review of §5. A false positive may lead to an unnecessary catheter examination or treatment [US regulator, review DEN130045, BENEFIT/RISK DETERMINATION], and a false negative to a significant narrowing that is missed [US regulator, review DEN130045, BENEFIT/RISK DETERMINATION]. The document asks for the result to be used together with the history, the symptoms, and other tests [US regulator, review DEN130045, INDICATIONS FOR USE]. In the terms used here, this lowers the influence of the model. A context of use is distinct from the intended use of a device [Review of in silico evidence, 2026, Context of use].

|                                                     | Low influence: other evidence contributes | High influence: the model decides alone |
|-----------------------------------------------------|-------------------------------------------|-----------------------------------------|
| **A wrong decision has minor consequences**         | low risk                                  | medium risk                             |
| **A wrong decision can seriously harm the patient** | medium risk (use A)                       | high risk (use B)                       |

The grades are our illustration. The review states the principle: a diagnosis supported by imaging and clinical assessment has a lower model risk than one that relies solely on the model [Review of in silico evidence, 2026, Assessing the credibility of in silico evidence], and the credibility requirements follow from the risk [Review of in silico evidence, 2026, Assessing the credibility of in silico evidence].

**Worked decision.** The case has a computed ratio of 0.85. For computed ratios from 0.85 to 0.90, the regulatory review gives an average error of −0.03 ± 0.06 against the wire (printed table, read from the page image) (US regulator, review DEN130045). This comes from the later study of §5, with 484 vessels in 254 patients. The number of vessels in this range is not given. The table gives the mean and one standard deviation. We read the error as computed minus measured. If the differences follow a bell curve, the wire would then read 0.88 on average, and 0.80 or less in about 9% of such vessels (ours). With the opposite sign it would read 0.82 on average, and 0.80 or less in about 37% (ours). The first reading is the more likely one. A plot in the same document, of the wire against the computed value for all measurements [US regulator, review DEN130045, HeartFlowNXT], shows a mean difference of about +0.03, the overall error of the table with the opposite sign (read from the page images). For use B, about one in eleven decisions not to treat at such a ratio would contradict the wire, or more than one in three with the opposite sign.

The estimate depends on the study and on the group, and it holds only for vessels and images like those studied. The first study of §5, with earlier software and an error that is not divided by range, would give 27%, or 40% if its difference is measured minus computed, which the text read does not state. With such a scatter, the share also depends on the group. In synthetic groups like those of Figure 4 with a spread of 0.06, it is 6% for a centre of 0.90, 40% for 0.80, and 84% for 0.70 (ours).

### Applicability

Applicability is the relevance of the validation to the context of use [Review of in silico evidence, 2026, Assessing the credibility of in silico evidence]. A gap may exist between the conditions in which a model was validated and those in which it is used [White paper on credibility of cardiovascular models, Key notions in model V&amp;V], and it has to be weighed against the risk [White paper on credibility of cardiovascular models, Key notions in model V&amp;V]. The regulatory review gives examples. Vessels below 1.8 mm are marked as unavailable [US regulator, review DEN130045, LIMITATIONS]. The specificity may decrease in patients with a very high calcium score [US regulator, review DEN130045, LIMITATIONS].

For a new patient, the following should lie inside the range of the validation: age and disease, the vessel and its narrowing, the scanner and image quality, the flow state, and the reported quantity. If the evidence does not cover them, the model can be improved, new data can be collected, or the context of use can be revised [Review of in silico evidence, 2026, Assessing the credibility of in silico evidence]. For the case, this could mean a restriction to use A (Review of in silico evidence, 2026).

#### What the framework does not provide (research level)

The texts read here give no numerical limits. Whether a grid error of 1% or a sensitivity of 83% suffices remains a judgement, which should be fixed and justified before the results are known. Complete public examples are rare. The authors of a white paper on cardiovascular models write that the healthcare community still lacks thorough, worked-out examples for complex models [White paper on credibility of cardiovascular models, Landscape], and call the examples in the standard a good start that is not exhaustive [White paper on credibility of cardiovascular models, Landscape]. For the CT studies of §5, the texts read here report the accuracy, but not the grid studies or the treatment of the boundary conditions behind the numbers.

Groups not evaluated in the CT studies also limit their range. The regulatory review names, among others, patients with a suspected acute coronary syndrome [US regulator, review DEN130045, LIMITATIONS] or earlier bypass surgery [US regulator, review DEN130045, LIMITATIONS], and excessively calcified vessels [US regulator, review DEN130045, LIMITATIONS].

## 8. Reproducibility and reporting

**In short.** A result that nobody can repeat cannot be checked. A report must contain the numbers, the choices, and the programs that produced it, including the steps done by hand. Comparing a reported number with the same number computed again from the files can reveal errors and unclear definitions.

In the 2015 aneurysm challenge (cm5) the organisers recomputed two results from the files of the teams. Overall, the flow rates agreed excellently [Valen-Sendstad et al. 2018, Reported Vs. Computed Quantities]. For 5 of the 16 teams that had reported a flow rate, however, the recomputed value differed by more than 10% [Valen-Sendstad et al. 2018, Reported Vs. Computed Quantities], and for one team the wall shear stress in the files and in the report differed by a factor of nearly 200 [Valen-Sendstad et al. 2018, Reported Vs. Computed Quantities]. Some differences had harmless explanations, such as a flow rate defined at another position, which a complete report would have given.

Image-based models have one step that scripts do not record: the decisions of the person who outlines the vessel. The surface that was used should therefore be published with the result where privacy permits, together with the variation between repeated segmentations.

#### Contents of a report (research level)

The documentation of a computational study should cover the origin of the data, the processing steps, the derivation of the parameters, the software environment, and the evaluation of the results [Review of in silico evidence, 2026, Reporting]. Inputs are reported with their values, uncertainties, and provenance [Review of in silico evidence, 2026, Reporting], and the numerical part with a summary of the grid refinement [Review of in silico evidence, 2026, Reporting]. The guideline for cardiovascular models adds the uncertainty of the output [Colebank et al. 2024, Output Uncertainty] and the code, especially the files that recreate the figures [Colebank et al. 2024, Open-Source Software].

## 9. The series as one chain of evidence

**In short.** Every lecture of the series supplies one link between an image and a decision. Each link needs its own kind of evidence, and good evidence for one link says nothing about the next.

Each earlier lecture supplies one link between an image and a decision, and each link needs its own kind of evidence.

| Step                              | Lectures           | Typical evidence                                                           |
|-----------------------------------|--------------------|----------------------------------------------------------------------------|
| Choice of equations and dimension | cm1, cm2, cm3, cm4 | dimensionless numbers, comparison with a more complete model, measurements |
| Shape from the image              | cm10               | repeated segmentation, objects of known size                               |
| Flow, wall, and tissue laws       | cm5, cm6           | laboratory tests, stating the population and the conditions                |
| Conditions at the cut ends        | cm2, cm7           | measured flow and pressure, sensitivity of the result                      |
| Numerical solution                | cm8                | known solutions, grid and time step studies                                |
| Parameters of the patient         | cm9                | identifiability, intervals, data kept aside                                |
| Prediction and decision           | cm10               | validation in the intended population, applicability                       |

The evidence does not transfer between steps, so a verified solver does not support a segmentation, and effort should go to the step that limits the result, which is not the grid in the case. The same holds for learned models: the agreement of a neural surrogate with its simulator shows only how well it reproduces the simulator, and the verification of the simulator and a validation against measurements are both still needed.

## 10. Checklist, summary, and defaults

**In short.** State the decision first. Test the program on known problems and the result on finer grids. Compare the prediction with measurements that were not used to build the model, in people like those it is meant for. Put all errors on one scale, and say what is missing.

| Step                | Question                                    | Minimum evidence                                            | Result for the case                                                        |
|---------------------|---------------------------------------------|-------------------------------------------------------------|----------------------------------------------------------------------------|
| Purpose             | Which decision, with which other evidence?  | question, context of use, risk                              | use A or use B                                                             |
| Image               | How far does the outline vary?              | repeated segmentation, bias on a known object               | in the synthetic image, 1.42 ± 0.07 mm for a true 1.5 mm                   |
| Boundary conditions | Measured, assumed, or fitted?               | source, range, and effect of each                           | ratio 0.80 to 0.89 for −20% to +25% resistance                             |
| Code                | Does the error fall at the designed order?  | tests that together use every term                          | order 1.99, also with reversed flow                                        |
| Grid                | How large is the remaining error?           | three grids, for the reported quantity                      | 0.03% of the pressure loss                                                 |
| Validation          | Compared with what, in whom?                | independent measurements, errors of both sides              | none, the case is synthetic                                                |
| Error budget        | Which source dominates?                     | all sources in units of the result, including the equations | resistance and diameter among the inputs, error of the equations not known |
| Applicability       | Is this patient inside the validated range? | list of ranges                                              | not assessable                                                             |
| Reporting           | Can others repeat it?                       | code, surface, inputs, versions                             | code of the figures, with automatic checks                                 |

The defaults below are ours.

- **Words.** Use *validation* only for a comparison with measurements, and say whether the model was calibrated and to what. Call a comparison between models *agreement*.
- **Code.** Include manufactured or exact solutions with a changing cross-section and, if it occurs, reversed flow, and report the observed order.
- **Grid.** Use three grids and the quantity of interest. If the changes do not shrink, report the values instead of an index.
- **Effort.** Stop refining once the grid error is small compared with the effect of the remaining uncertainty of the inputs.
- **Image.** Report the bias and the scatter of the diameter separately, in millimetres and in pixels.
- **Boundary conditions.** Report whether flow, pressure, or resistance was kept, and repeat the calculation at both ends of the plausible range.
- **Comparison.** Give the difference and its spread for each range of computed values, the distribution of the measured values, and the rejected cases, in addition to sensitivity and specificity. Say whether vessels or patients are counted.
- **Decision.** Before the comparison, fix the threshold, the required accuracy, and any band around the threshold in which the result counts as undecided.

## 11. Open questions

- **Truth in living vessels.** Geometry, flow, and pressure are rarely measured at the same time and place in one patient. Which combination of measurements would allow the error of the equations to be separated from the error of the inputs?
- **Error of the model equations.** How should the missing term of §6 be estimated for a patient outside the validation group?
- **Segmentation by learned methods.** Automatic outlines remove the variation between observers. They can share one bias across all patients, which repeated application does not reveal.

## 12. Check yourself

1.  A solver reproduces Poiseuille flow with an observed order of 2.00. Why may it still contain a mistake that matters for a narrowed artery?
2.  A grid study gives 16.07, 15.56, and 15.30 mmHg with 20, 40, and 80 cells. What is the observed order, what is the extrapolated value, and what should be investigated if the scheme was designed to be of second order?
3.  The outlet resistance of a model was tuned so that the computed systolic pressure matches the cuff. The authors then report an error of 1% for the systolic pressure and 12 mmHg for the pressure difference across a narrowing, measured by catheter. Which number is a validation?
4.  A model has an accuracy of 80% in a group with pressure ratios from 0.4 to 1.0. It is now used only for patients in whom other tests were inconclusive. What will probably happen to the accuracy, although the model has not changed?
5.  In the worked case, the team can afford one improvement: a grid twice as fine, an image with finer resolution, or a measurement of the flow. Which would you not choose, and what decides between the other two?

Answers

1.  In developed flow in a straight tube nothing changes along the vessel. Terms that contain this change are zero and are not tested. A manufactured solution in a narrowing tube tests them (§3).
2.  The changes are 0.51 and 0.26, so the order is $\log_2(0.51/0.26) \approx 1.0$. The extrapolated value is about $15.30 - 0.26 = 15.04$ mmHg. An order of one in a second-order scheme points to a first-order term in the program or to a grid that is still too coarse (§3, §4).
3.  The second. The systolic pressure was used for the tuning, so its error describes the quality of the fit. The pressure difference was not used (§1, §5).
4.  It will probably fall, because inconclusive cases tend to lie near the threshold, where a small error changes the class (§5).
5.  Not the grid, whose effect on the ratio is below 0.001. The choice between image and flow depends on how uncertain each is. With 20% for the resistance behind the vessel the flow comes first, with 10% the diameter (§6). Smaller pixels alone would reduce the scatter of the diameter, but not the error caused by the blur and the rule (§2). None of the three improvements reduces the error of the equations.

## References

- 1D vascular networks from segmented images. Computational framework for the generation of one-dimensional vascular models accounting for uncertainty in networks extracted from medical images. https://pmc.ncbi.nlm.nih.gov/articles/PMC10836077/
- Alastruey et al. 2011. Pulse wave propagation in a model human arterial network: Assessment of 1-D visco-elastic simulations against in vitro measurements. https://doi.org/10.1016/j.jbiomech.2011.05.041
- Buoso et al. 2019. ORIGINAL PAPER. https://interfacegroup.ch/content/uploads/2025/01/2019_Buoso_BMMB.pdf
- Colebank et al. 2024. REVIEW. https://cheslerlab.org/wp-content/uploads/2024/10/colebank-et-al-2024-guidelines-for-mechanistic-modeling-and-analysis-in-cardiovascular-research.pdf
- Figueroa et al. 2006. A coupled momentum method for modeling blood flow in three-dimensional deformable arteries. https://bloodflow.engin.umich.edu/wp-content/uploads/sites/165/2014/07/CMM-CMAME-2006.pdf
- Gamilov et al. 2026. COMPUTER RESEARCH AND MODELING 2026 VOL. 18 NO. 3 P. e621-e641. https://crm-en.ics.org.ru/uploads/crmissues/crm_2026_3/14_gamilov_en.pdf
- Goubergrits et al. 2015 (abstract). MRI-based computational fluid dynamics for diagnosis and treatment prediction: clinical validation study in patients with coarctation of aorta. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/24723299?resultType=core&format=json
- Mercuri 2019, thesis. TUNING OF BOUNDARY CONDITIONS PARAMETERS FOR HEMODYNAMICS SIMULATION USING PATIENT DATA. https://etheses.whiterose.ac.uk/id/eprint/27193/1/Mercuri_Massimiliano_Thesis.pdf
- Nolte and Bertoglio 2022. Inverse problems in blood flow modeling: A review. https://pmc.ncbi.nlm.nih.gov/articles/PMC9541505/
- Review of in silico evidence, 2026. Ensuring the quality of in silico evidence: application to medical devices. https://academic.oup.com/bib/article/27/4/bbag442/8762911
- Roache 1997. QUANTIFICATION OF UNCERTAINTY IN COMPUTATIONAL FLUID DYNAMICS. http://ftp.demec.ufpr.br/CFD/bibliografia/erros_numericos/Roache_1997.pdf
- Textbook on modelling the cardiovascular system (preview). CAMBRIDGE MONOGRAPHS ON APPLIED AND COMPUTATIONAL MATHEMATICS. https://api.pageplace.de/preview/DT0400.9781108572293_A37530340/preview-9781108572293_A37530340.pdf
- US regulator, review DEN130045. DE NOVO CLASSIFICATION REQUEST FOR FFRCT V. 1.4. https://www.accessdata.fda.gov/cdrh_docs/reviews/den130045.Pdf
- Valen-Sendstad et al. 2018. Real-World Variability in the Prediction of Intracranial Aneurysm Wall Shear Stress: The 2015 International Aneurysm CFD Challenge. https://pmc.ncbi.nlm.nih.gov/articles/PMC6290689/
- Vascular Model Repository (read 2026-12). VASCULAR MODEL REPOSITORY. https://www.vascularmodel.com/
- White paper on credibility of cardiovascular models. Building credibility of computational models in cardiovascular medicine through verification and validation. https://www.europeandissemination.eu/wp-content/uploads/2024/03/SIMCARDIO-compressed.pdf
- Zhu et al. 2026. Imaging-Derived Coronary Fractional Flow Reserve: Advances in Physics-Based, Machine Learning, and Physics-Informed Methods. https://pmc.ncbi.nlm.nih.gov/articles/PMC12935008/
