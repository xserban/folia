# Angiography-derived physiology and clinical trials

Source: https://xserban.github.io/folia/angio-recon/posts/ar8-clinical-translation/ · Version 0.9 (2026-12-22) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Pijls et al. 1996 (abstract), ¶4], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. This lecture builds on ar1, ar2, and ar7.*

## Introduction

A patient with chest pain has an angiogram, and one artery shows a narrowing that removes about half of its diameter. Narrowings of this size are called intermediate: some limit the blood supply of the heart muscle during exertion and some do not, and the shadow on the screen does not tell which. The question at the table is whether to place a stent. Since the 1990s the answer has rested on a pressure measurement. A thin wire with a sensor is passed beyond the narrowing, the small vessels are dilated with a drug, and the ratio of the pressure beyond the narrowing to the pressure in the aorta is read off. This ratio is the fractional flow reserve (FFR). A value at or below 0.80 is the usual signal to treat.

The earlier lectures of this series reconstruct vessels from two-dimensional X-ray projections. This lecture follows such reconstructions to the decision at the table. Several commercial systems compute an estimate of FFR from the angiogram alone, by reconstructing the lumen of the artery and solving a flow model in it. No wire is passed and no drug is given. The lecture follows four questions: how errors of the reconstructed geometry pass into the computed ratio, how the fixed threshold turns small errors into different decisions, how diagnostic studies and randomised trials measure the consequences, and what the trials published up to 2026 found.

The running example is an illustrative lesion of the left anterior descending artery (ours, not a patient from a paper): a reference diameter of 3.0 mm, a narrowest diameter of 1.2 mm over a length of 10 mm, and a true FFR of 0.76 at a mean aortic pressure of 100 mmHg. It is a lesion that should be treated, close enough to the threshold that a small error changes the call.

**Overview.** The background section defines the clinical and statistical terms. §1 writes the pressure drop of a stenosis as a function of its geometry and derives how strongly it depends on the radius. §2 explains how a reference diameter is set across branches, with Murray’s law and the Huo–Kassab law, and how the angiographic indices differ in this step. §3 describes the four angiography-derived indices and what diagnostic studies report about their agreement with the wire, and turns limits of agreement into a band of uncertain decisions around 0.80. §4 explains the design of a non-inferiority trial with a toy calculation. §5 reports the randomised trials. §6 covers fusion of angiography with intravascular imaging and CT. §7 to §10 give the summary, the open problems of the series, questions to check understanding, and the trail of sources.

**Related lectures.** Projection geometry, foreshortening, and overlap are explained in ar1. Two-view triangulation of coronary centrelines is in ar2, with a short note on how classical methods fit a circular or elliptical cross-section around them. Learned vessel models that output a surface mesh or centrelines with radii are in ar3. Evaluation metrics and datasets are in ar7. The fluid mechanics of a stenosis is derived in cardio-modelling cm5, and the dimensionless numbers in cm1. This lecture states the results it needs and links there.

## Background

The terms below are standard background, stated without a source read for this lecture unless a claim says otherwise.

**FFR and hyperaemia.** In hyperaemia the resistance of the small coronary vessels is at its lowest and roughly constant. Flow is then about proportional to the pressure that drives it, so the ratio of the pressure beyond a stenosis, $P_d$, to the aortic pressure, $P_a$, approximates the fraction of the maximal flow that remains. FFR $= P_d / P_a$ is measured during hyperaemia, usually induced with the drug adenosine. A validation study of 1996 described FFR as a new index of the functional severity of coronary stenoses [Pijls et al. 1996 (abstract), ¶4] and compared it with non-invasive tests for ischaemia. In that study, all 21 patients with an FFR below 0.75 showed reversible ischaemia on at least one non-invasive test [Pijls et al. 1996 (abstract), ¶4]. The threshold used today is 0.80. In the FAME trial, which enrolled patients with disease in several arteries [Tonino et al. 2009 (FAME, abstract), ¶4], lesions requiring percutaneous coronary intervention (PCI) were identified by their angiographic appearance [Tonino et al. 2009 (FAME, abstract), ¶4] before randomisation. In one of the two randomised strategies all indicated lesions were stented [Tonino et al. 2009 (FAME, abstract), ¶4], in the other only if the FFR was 0.80 or less [Tonino et al. 2009 (FAME, abstract), ¶4]. The one-year rate of death, myocardial infarction, and repeat revascularisation was 18.3% with angiography alone and 13.2% with FFR guidance [Tonino et al. 2009 (FAME, abstract), ¶4].

**Treatment and imaging.** Percutaneous coronary intervention (PCI) widens a narrowing through a catheter and usually places a stent. Quantitative coronary angiography (QCA) measures diameters and the percent diameter stenosis from angiograms, in one projection (2D-QCA) or from a 3D reconstruction from two (3D-QCA). Intravascular ultrasound (IVUS) and optical coherence tomography (OCT) image the artery from inside, with its wall. Coronary CT angiography (CCTA) images it without a catheter.

**Angiography-derived indices.** Four commercial indices estimate FFR from the angiogram without a wire: the quantitative flow ratio (QFR), its single-view variant, the Murray law-based QFR (μQFR), vessel FFR (vFFR), and FFRangio, a product name. §3 compares them.

**Diagnostic accuracy.** A computed index is compared with the wire at the same threshold. Sensitivity is the share of lesions with FFR ≤ 0.80 that the index also calls positive, specificity the share of the others it calls negative. The positive predictive value and the negative predictive value are the shares of positive and negative calls that are right. Both depend on how common positive lesions are in the study. The AUC summarises sensitivity and specificity over all thresholds. Agreement of the values themselves is reported with limits of agreement: the mean difference plus and minus 1.96 standard deviations of the differences.

**Trial outcomes.** Outcome trials count a composite end point, for example death, myocardial infarction, or repeat revascularisation within one year, analysed by intention-to-treat. Rates are often Kaplan–Meier estimates and comparisons often hazard ratios. A non-inferiority trial asks whether a new strategy is worse than the reference by no more than a margin fixed in advance (§4).

## 1. Pressure drop of a stenosis and its radius sensitivity

**In short.** Blood loses pressure in a narrowing in two ways: by friction along the narrow part, and by the jet that leaves it and mixes with slower blood. Both losses grow very fast as the narrowing gets tighter, roughly with the fourth power of the narrowest radius or faster. A reconstruction that makes the narrowest diameter of our example lesion 0.15 mm too wide, an eighth of its true value, moves the computed FFR from 0.76 to about 0.84 or 0.86, across the threshold of 0.80. The lesion that should be treated would be left alone. How large the shift is depends also on how the model sets the flow.

### The quadratic law

All angiography-derived indices in this lecture compute a pressure drop $\Delta p = P_a - P_d$ from the reconstructed lumen and an assumed flow, and report $1 - \Delta p / P_a$ or an equivalent ratio. The description of the vFFR software states that it applies physical laws including viscous resistance and separation loss effects, as described by Gould and Kirkeeide [Masdjedi et al. 2020 (FAST vFFR), ¶28]. The classical form of such a model, from experiments on model stenoses in the 1970s (standard background, not read for this lecture), is a drop that is linear plus quadratic in the flow $Q$:

$$
\Delta p = k_1 Q + k_2 Q^2 .
$$

The linear term is friction, which dominates at low flow. The quadratic term is the loss behind the throat, where the jet spreads and its excess kinetic energy turns into irregular motion. Part of the drop to the throat is recovered and part is not. cardio-modelling cm5 derives this net loss from a momentum balance. For the running example we take the simplest coefficients that contain both effects (ours):

$$
k_1 = \frac{8\mu L_s}{\pi r_s^4}, \qquad k_2 = \frac{\rho}{2}\left(\frac{1}{A_s} - \frac{1}{A_0}\right)^2 ,
$$

with Poiseuille friction over the throat length $L_s$ at the throat radius $r_s$, and the net expansion loss of cm5 between the throat area $A_s = \pi r_s^2$ and the reference area $A_0$. Viscosity $\mu = 3.5$ mPa·s and density $\rho = 1060$ kg/m³ are the values of cm1. The model assumes steady flow, a rigid round lumen, a flat velocity profile at the exit, full mixing, and no losses at the entrance. It is a teaching model, not the algorithm of any product.

### The running example

For the lesion of 1.2 mm in a 3.0 mm artery over 10 mm, a drop of 24 mmHg, which gives FFR 0.76 at 100 mmHg, needs a flow of 2.33 mL/s, or 140 mL/min (ours). At this flow the two terms happen to be equal, 12.0 mmHg each.

Now let the reconstruction overestimate the narrowest diameter by 0.15 mm, so that it reads 1.35 mm. The radius grows by the factor 1.125 and its fourth power by 1.60. If the flow stays at 2.33 mL/s, the friction term falls to 7.5 mmHg and the expansion term to 6.7 mmHg, and the computed FFR is 0.86 (ours). The decision flips from treat to defer.

Holding the flow fixed overstates the effect. A milder stenosis lets more blood through, and the extra flow raises the drop again. A second model keeps the resistance $R_d$ of the distal vascular bed fixed instead: $P_d = R_d Q$ with venous pressure neglected, $R_d$ set so that the true lesion gives 0.76, and $Q$ found from $P_a = k_1 Q + k_2 Q^2 + R_d Q$. In this model the same error gives FFR 0.84 (ours). It still crosses 0.80. An error of 0.05 mm gives 0.79 and does not, and 0.10 mm gives 0.81 (Figure 1).

**Figure 1.** The computed FFR of the running example rises steeply with an overestimate of the narrowest diameter. *Try:* move the bias to −0.15 mm, an underestimate: the computed value falls to 0.57 with the flow fixed and 0.66 with the bed fixed, and the call stays “treat”. Find the bias at which each curve crosses 0.80. Our two teaching models, steady and rigid, with the flow or the distal resistance held at the value that gives 0.76 for the true lesion.

The two errors are not symmetric in their consequences. For this lesion an underestimate makes the computed value further from the threshold and the call stays right, while an overestimate of a tenth of a millimetre can defer a lesion that needs treatment. For a lesion just above 0.80 the roles reverse, and an underestimate leads to a stent that is not needed.

### Radius sensitivity

How fast each term changes with the radius follows from its exponent (ours). The friction coefficient is proportional to $r_s^{-4}$, so a relative error $\delta r_s / r_s$ changes it by $-4\,\delta r_s / r_s$ to first order. For the expansion term, write $a = A_s / A_0$. Since $A_s \propto r_s^2$,

$$
\frac{d \ln k_2}{d \ln r_s} = 2\,\frac{d}{d\ln r_s}\ln\!\left(\frac{1}{A_s} - \frac{1}{A_0}\right) = 2\cdot\frac{-2/A_s}{1/A_s - 1/A_0} = -\frac{4}{1 - a}.
$$

The expansion term is therefore more sensitive than the fourth power, and the more so the milder the stenosis. For the running example $a = 0.16$ and the exponent is 4.76. For a narrowest diameter of 2.0 mm in the same artery it is 7.2, although the term itself is then small.

With the flow fixed, the relative change of the drop is the average of the two exponents weighted by the shares of the two terms. For the running example the shares are equal and the weighted exponent is 4.38. Since $1 - \text{FFR} = \Delta p / P_a$, a small radius error changes FFR by

$$
\delta\,\text{FFR} \approx (1 - \text{FFR})\; n_{\text{eff}}\; \frac{\delta r_s}{r_s} .
$$

With $1 - \text{FFR} = 0.24$, $n_{\text{eff}} = 4.38$, and $\delta r_s / r_s = 0.075/0.6$, this gives 0.13, against 0.10 from the full calculation (ours). The linear estimate overshoots because the drop is convex in the radius error, but it shows the two factors: lesions near the threshold have $1 - \text{FFR}$ near 0.2, and the error in the radius is multiplied by four or more.

Turned around, the same models give the error a reconstruction may make if the computed value is to stay within 0.02 of the truth: 0.035 mm in diameter with the bed fixed and 0.024 mm with the flow fixed (ours). These are small compared with the pixel sizes of angiographic detectors given in ar1, so the diameter has to come from a lumen model fitted to edges over many pixels, not from single pixels (ours).

#### Flow models of the indices (research level)

The flow is the second input. The FAVOR Pilot study compared three ways to set it for QFR: a fixed empiric hyperaemic velocity, a velocity modelled from the angiogram without a drug, and a velocity measured from the angiogram during adenosine [Tu et al. 2016 (FAVOR Pilot, abstract), ¶4]. On 84 vessels the diagnostic accuracies against FFR ≤ 0.80 were 80%, 86%, and 87% [Tu et al. 2016 (FAVOR Pilot, abstract), ¶4]. In μQFR, contrast flow velocity is derived from TIMI frame count and converted to a hyperaemic velocity [Akrawi et al. 2026 (VERMONT μQFR), 2.2. Study Procedures]. The TIMI frame count is the number of frames the contrast front needs along the artery. vFFR does not count frames. It uses an invasively measured aortic root pressure as the input boundary condition [Akrawi et al. 2025 (VERMONT), 1. Introduction], and in its validation paper the maximum hyperaemic flow was determined empirically from clinical data [Masdjedi et al. 2020 (FAST vFFR), ¶28].

The fixed-flow and fixed-bed curves of Figure 1 bracket what a model with an empirical flow can do. A fixed velocity ignores that a tighter lesion carries less flow at hyperaemia. A resistance model needs the resistance of the distal bed, which the angiogram does not give directly. The exponents of the previous section hold for both, since they concern the coefficients $k_1$ and $k_2$, not the flow.

#### Assumptions of the teaching model (research level)

The Poiseuille term assumes developed flow over the whole throat length. In a 10 mm throat at 2.33 mL/s the Reynolds number is about 750 in blood (ours, from $Re = 4\rho Q / (\pi\mu D)$, cm1), so the entrance length is a sizeable part of the throat and the true friction is somewhat larger. The expansion term assumes a jet no narrower than the throat. An eccentric lumen of the same area has a different loss, and a lumen modelled as round from the widths seen in one or two views can differ in area from the true one, since one or two widths do not fix the area of a non-circular cross-section (ours). Classical methods fit such circles or ellipses (ar2), and the learned models of ar3 that give one radius per centreline point assume a circular cross-section as well. Neither effect changes the conclusion that the narrowest diameter dominates, but both change the numbers. cm5 compares formulas of this kind with a published simulation and finds them low by a factor of 1.6 to 2.2 for a carotid stenosis.

## 2. Reference diameter and bifurcation laws

**In short.** A stenosis is measured against what the artery would be without disease, the reference. An artery gets narrower each time it gives off a branch. A reference drawn as a straight line from the start of the artery to its end ignores these steps and makes a lesion just after a large branch look more severe than it is. Laws from physiology predict how much narrower the artery gets after a branch of known size. Two such laws are in use, Murray’s law and the Huo–Kassab law, and they give different answers for the same branch.

### Two ways to draw a reference

The narrowest diameter alone does not define the lesion. The percent diameter stenosis compares it with a reference diameter, and the flow model needs the healthy size of the artery around the lesion. Conventional QCA and QFR fit the reference to healthy segments. In FAVOR II Europe-Japan the reference vessel of QFR was constructed by fitting to healthy segments, preferably proximal and distal to the lesion [Westra et al. 2018 (FAVOR II Europe-Japan), QFR computation]. vFFR relies on linear tapering of the reference vessel diameter, with side branches not included [Akrawi et al. 2025 (VERMONT), 1. Introduction].

The authors of μQFR note that current QFR solutions assume a linear tapering of the reference vessel size [Tu et al. 2021 (μQFR, abstract), ¶4], which they expect to lower accuracy at bifurcation lesions. In μQFR, a step-down reference diameter function was reconstructed based on the Murray bifurcation fractal law [Tu et al. 2021 (μQFR, abstract), ¶4], after an algorithm delineated the lumen contours of the major arteries including their side branches [Tu et al. 2021 (μQFR, abstract), ¶4]. The reference stays constant between branches and drops at each branch by an amount set by the branch diameter.

### Murray’s law and the Huo–Kassab law

Both laws have the form

$$
D_0^{\gamma} = D_1^{\gamma} + D_2^{\gamma},
$$

for a parent of diameter $D_0$ and two daughters $D_1$ and $D_2$. Murray’s law (1926) has $\gamma = 3$. It follows from minimising the sum of the power needed to drive Poiseuille flow and a cost proportional to blood volume, which makes the flow in each vessel proportional to the cube of its diameter (standard background; the 1926 paper was not read for this lecture). A 2026 editorial on left main bifurcations [Araújo and Ribeiro 2026 (editorial, Portuguese), ¶1] speaks of the cubic relation proposed by Murray [Araújo and Ribeiro 2026 (editorial, Portuguese), ¶3] and of a study that compared the Murray, Finet, and Huo–Kassab models [Araújo and Ribeiro 2026 (editorial, Portuguese), ¶2]. Huo and Kassab derived scaling laws of vascular trees from a different set of assumptions. Their abstract states that with the minimum energy hypothesis, the formulation also yields diameter-length, flow-diameter, and flow-volume scaling laws [Huo and Kassab 2012 (abstract), ¶4]. The flow-diameter exponent of their law, and so the bifurcation exponent $\gamma = 7/3 \approx 2.33$, is standard background here: the abstract does not state it, and the full text was not read for this lecture.

The two exponents give different daughters. A left main artery of 4.2 mm divides into a left anterior descending artery of 3.2 mm and a circumflex artery. Murray’s law gives a circumflex of 3.46 mm, the Huo–Kassab law 3.04 mm (ours). A circumflex lumen of 1.8 mm at its origin is then a 48% or a 41% stenosis. Against a reference of 2.0 mm taken further down the circumflex it would be 10% (ours). The choice of law matters less than the choice between a reference at the lesion and one taken elsewhere.

Which exponent μQFR uses is not stated in the papers read for this lecture: the abstract of the method speaks only of the Murray bifurcation fractal law, and the full text of the method paper could not be obtained.

**Figure 2.** A straight reference from the start to the end of a vessel ignores the steps at its branches and places a lesion just after a large branch against too large a reference. *Try:* switch the law from exponent 3 to 7/3 and see the steps deepen. Move the lesion past the second branch. With the lesion at 35% of the segment, just after a 2.8 mm branch, a 1.6 mm lumen is a 42% stenosis against the step-down reference and 50% against the taper under Murray’s law, 33% and 46% under the Huo–Kassab law. Toy vessel (ours): proximal 3.5 mm, branches of 2.8 and 1.6 mm. The grey lumen follows Murray’s law in both cases, so under 7/3 its healthy segments lie above the step-down reference: a mismatch of laws, not a lesion. The taper here runs to the distal end of the step-down reference, whereas real software fits it to healthy segments chosen by the analyst.

#### Single-view analysis (research level)

A step-down reference needs the diameters of the side branches but not their 3D course, which is one reason μQFR can be computed from one projection. VERMONT μQFR describes the 2D index as using stepwise reconstruction of the reference diameter based on Murray’s bifurcation fractal law and computational fluid dynamics [Akrawi et al. 2026 (VERMONT μQFR), 2.2. Study Procedures]. Its authors attribute the higher specificity of μQFR over vFFR on the same images in part to this step: vFFR assumes linear tapering and does not account for side-branch flow, whereas 2D-μQFR applies stepwise reconstruction based on Murray’s law [Akrawi et al. 2026 (VERMONT μQFR), 4. Discussion], and in part to reduced contour manipulation [Akrawi et al. 2026 (VERMONT μQFR), 4. Discussion] (§3). They also note that eccentric lesions or complex bifurcation anatomy may be less well characterised using single-view analysis [Akrawi et al. 2026 (VERMONT μQFR), 4. Discussion]. A single view sees one width of the lumen. A lumen that is narrow in one direction and wide in the other is assigned the wrong area, with the radius sensitivity of §1. ar1 explains why foreshortening and overlap limit the choice of view.

The step-down reference also distributes the flow. If flow in each branch scales with a power of its diameter, the flow beyond each branch is a known share of the flow before it, and the pressure drop along the main vessel can be computed segment by segment with the right flow in each. A linear taper with side branches ignored carries the full inflow through the whole segment.

## 3. Angiography-derived indices and their agreement with the wire

**In short.** Four commercial indices compute an FFR estimate from the angiogram: QFR, μQFR, vFFR, and FFRangio. They differ in how many views they use, how they draw the reference, and how they set the flow. Against the wire, their validation studies report accuracies of 80 to 93% and sensitivities and specificities of 79 to 96%, each in its own population. Agreement on the value itself is looser: two careful readings of the same vessel can differ by more than 0.1, and near 0.80 that is enough to change many decisions.

### Four indices in one form

Each index takes a lumen geometry, a reference, a flow, and a pressure-drop model, and returns a ratio that is compared with 0.80. The table lists these four inputs for each, from the papers read for this lecture. CT-derived FFR is added as a non-invasive comparison: it computes the same quantity from a coronary CT scan.

| Index    | Lumen geometry                                                                                                                                             | Reference                            | Flow                                                                               | Pressure                      |
|----------|------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------|------------------------------------------------------------------------------------|-------------------------------|
| QFR      | 3D-QCA [Westra et al. 2018 (FAVOR II Europe-Japan), Introduction] from two standard projections [Westra et al. 2018 (FAVOR II Europe-Japan), What Is New?] | fitted to healthy segments           | contrast frame count [Westra et al. 2018 (FAVOR II Europe-Japan), QFR computation] | not stated                    |
| μQFR     | one projection, AI segmentation                                                                                                                            | step-down, Murray’s law              | TIMI frame count                                                                   | not stated                    |
| vFFR     | 3D-QCA from two views at least 30° apart [Masdjedi et al. 2020 (FAST vFFR), ¶26]                                                                           | linear taper, side branches excluded | empirical hyperaemic flow                                                          | measured aortic root pressure |
| FFRangio | angiograms in two or more projections [Fearon et al. 2019 (FAST-FFR, abstract), ¶4]                                                                        | not stated in the abstract           | not stated                                                                         | not stated                    |
| CT-FFR   | coronary CT angiography                                                                                                                                    | not stated in the abstract           | not stated                                                                         | not stated                    |

Inputs of the indices as described in the papers read for this lecture. Entries without an underline are quoted in §1, §2, or below. “Not stated” means not stated in the papers read for this lecture.

μQFR is an index that uses a single angiographic projection with AI-guided vessel segmentation [Akrawi et al. 2026 (VERMONT μQFR), Background]. The table rests on (Westra et al. 2018 (FAVOR II Europe-Japan)) (Akrawi et al. 2026 (VERMONT μQFR)) (Masdjedi et al. 2020 (FAST vFFR)) (Akrawi et al. 2025 (VERMONT)) (Fearon et al. 2019 (FAST-FFR, abstract)). The papers read for this lecture do not describe the internal flow solvers of any product in detail.

### Diagnostic studies

The table collects the validation studies read for this lecture. All use wire FFR ≤ 0.80 as the reference, and each number is the paper’s own. The populations, the share of positive lesions, and the analysis setting (online in the catheterisation laboratory or offline in a core laboratory) differ, so the rows are not a ranking.

| Study                 | Index                  | Setting                                                                                                                                                    | Vessels                                                                                                                     | Result against FFR ≤ 0.80                                                                                                                                                                                         |
|-----------------------|------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| FAVOR Pilot           | QFR, three flow models | multicentre [Tu et al. 2016 (FAVOR Pilot, abstract), ¶4], core laboratory [Tu et al. 2016 (FAVOR Pilot, abstract), ¶4]                                     | 84 vessels in 73 patients [Tu et al. 2016 (FAVOR Pilot, abstract), ¶4]                                                      | accuracy 80%, 86%, and 87% [Tu et al. 2016 (FAVOR Pilot, abstract), ¶4]                                                                                                                                           |
| FAVOR II China        | QFR                    | online, blinded [Xu et al. 2017 (FAVOR II China, abstract), ¶4], 5 centres [Xu et al. 2017 (FAVOR II China, abstract), ¶4]                                 | 328 vessels [Xu et al. 2017 (FAVOR II China, abstract), ¶4] in 308 patients [Xu et al. 2017 (FAVOR II China, abstract), ¶4] | vessel accuracy 92.7% [Xu et al. 2017 (FAVOR II China, abstract), ¶4]                                                                                                                                             |
| FAVOR II Europe-Japan | QFR                    | in-procedure [Westra et al. 2018 (FAVOR II Europe-Japan), Introduction], multicentre [Westra et al. 2018 (FAVOR II Europe-Japan), Study Design]            | 317 vessels in 272 patients [Westra et al. 2018 (FAVOR II Europe-Japan), Results]                                           | per vessel accuracy 86.8% [Westra et al. 2018 (FAVOR II Europe-Japan), Diagnostic Performance of QFR and 2D‐QCA], AUC 0.92 [Westra et al. 2018 (FAVOR II Europe-Japan), Diagnostic Performance of QFR and 2D‐QCA] |
| Tu et al. 2021        | μQFR, single view      | FAVOR II China images [Tu et al. 2021 (μQFR, abstract), ¶4]                                                                                                | 330 vessels of 306 patients [Tu et al. 2021 (μQFR, abstract), ¶4]                                                           | accuracy 93.0% [Tu et al. 2021 (μQFR, abstract), ¶4], sensitivity 87.5%, specificity 96.2% [Tu et al. 2021 (μQFR, abstract), ¶4]                                                                                  |
| FAST-FFR              | FFRangio               | on-site operators [Fearon et al. 2019 (FAST-FFR, abstract), ¶4], 10 centres [Fearon et al. 2019 (FAST-FFR, abstract), ¶4]                                  | 319 vessels [Fearon et al. 2019 (FAST-FFR, abstract), ¶4]                                                                   | sensitivity 94%, specificity 91% [Fearon et al. 2019 (FAST-FFR, abstract), ¶4]                                                                                                                                    |
| VERMONT               | vFFR                   | single centre [Akrawi et al. 2025 (VERMONT), 2.1. Study Design and Population], real time [Akrawi et al. 2025 (VERMONT), 2.1. Study Design and Population] | 225 lesions, 20 excluded [Akrawi et al. 2025 (VERMONT), Results]                                                            | AUC 0.92, sensitivity 90%, specificity 79% [Akrawi et al. 2025 (VERMONT), Results]                                                                                                                                |
| VERMONT μQFR          | 2D-μQFR                | same images, analysed retrospectively [Akrawi et al. 2026 (VERMONT μQFR), 2.1. Study Design and Population]                                                | 205 lesions [Akrawi et al. 2026 (VERMONT μQFR), Results]                                                                    | AUC 0.95, sensitivity 93%, specificity 92% [Akrawi et al. 2026 (VERMONT μQFR), Results]                                                                                                                           |
| NXT                   | CT-FFR                 | 254 patients [Nørgaard et al. 2014 (NXT, abstract), ¶4], CT before angiography [Nørgaard et al. 2014 (NXT, abstract), ¶4]                                  | per patient                                                                                                                 | AUC 0.90, against 0.81 for CT stenosis [Nørgaard et al. 2014 (NXT, abstract), ¶4]                                                                                                                                 |

Validation studies read for this lecture, each with its own population and setting.

The rows rest on (Tu et al. 2016 (FAVOR Pilot, abstract)) (Xu et al. 2017 (FAVOR II China, abstract)) (Westra et al. 2018 (FAVOR II Europe-Japan)) (Tu et al. 2021 (μQFR, abstract)) (Fearon et al. 2019 (FAST-FFR, abstract)) (Akrawi et al. 2025 (VERMONT)) (Akrawi et al. 2026 (VERMONT μQFR)) (Nørgaard et al. 2014 (NXT, abstract)). The one direct comparison of two indices in the table is VERMONT μQFR, which analysed the same lesions with both indices. There, vFFR had an AUC of 0.92 with 79% specificity [Akrawi et al. 2026 (VERMONT μQFR), Results], 2D-μQFR an AUC of 0.95 with 92% specificity, and the two-view 3D-μQFR an AUC of 0.94 [Akrawi et al. 2026 (VERMONT μQFR), Results]. The comparison is not balanced: vFFR was analysed in real time and μQFR retrospectively, which may have introduced systematic biases [Akrawi et al. 2026 (VERMONT μQFR), 4.1. Limitations], and both were analysed by study investigators rather than a core laboratory [Akrawi et al. 2026 (VERMONT μQFR), 4.1. Limitations]. The authors of VERMONT themselves suggest that real-time analysis may have led to more manual contour adjustments at the site of stenosis to minimise the risk of physiological underestimation [Akrawi et al. 2025 (VERMONT), 4. Discussion]. In the terms of §1, such adjustments would narrow the lumen and so guard against the dangerous error, an overestimate of the diameter.

#### Views and exclusions (research level)

In VERMONT, of 20 excluded lesions ten were excluded for extensive overlap and two for foreshortening [Akrawi et al. 2025 (VERMONT), 3.1. Enrollment], the projection problems of ar1. Of these 20, 2D-μQFR was performed in 17, each of which had one projection suitable for analysis [Akrawi et al. 2026 (VERMONT μQFR), 3.8. 2D‐μQFR Analysis of Excluded Lesions]. The same authors suggest that a suboptimal second view may introduce errors in contour detection, lumen sizing, and lesion geometry [Akrawi et al. 2026 (VERMONT μQFR), 4. Discussion], the trade-off between views of ar2 seen from the clinical side.

### Agreement on the value

Sensitivity and specificity count calls. Whether two methods give the same value is a different question. Bland and Altman pointed out that judging agreement by correlation is common and that the use of correlation is misleading [Bland and Altman 1986 (abstract), ¶4]. They proposed an approach based on graphical techniques and simple calculations [Bland and Altman 1986 (abstract), ¶4]: plot the differences against the means, and report the mean difference with limits of agreement.

The REPEAT-QFR study compared the QFR computed during the procedures of the FAVOR III Europe trial with a blinded core-laboratory analysis of the same vessels. Of 1,233 vessels, 1,191 could be analysed in the core laboratory [Kristensen et al. 2026 (REPEAT-QFR, abstract), ¶5]. The mean difference was 0.02, with 95% limits of agreement from −0.26 to 0.29 [Kristensen et al. 2026 (REPEAT-QFR, abstract), ¶5], and diagnostic agreement was 72% [Kristensen et al. 2026 (REPEAT-QFR, abstract), ¶5]. These are two readings of the same images with the same software, not QFR against the wire.

Limits of −0.26 to 0.29 correspond to a standard deviation of the differences of 0.14 (ours, the width divided by 2 × 1.96). Treat one reading as the true value plus a normal error of this size, and ask how often a reading lands on the other side of 0.80 (ours). At a true value of 0.76 it reads above 0.80 with probability 39%. A reading is wrong more often than one time in five for all true values between 0.68 and 0.92 (Figure 3). With the standard deviations of the differences against the wire reported for vFFR in VERMONT, 0.0681 [Akrawi et al. 2025 (VERMONT), 3.3. Correlation and Diagnostic Performance], and for 2D-μQFR in VERMONT μQFR, 0.0548 [Akrawi et al. 2026 (VERMONT μQFR), 3.5. 2D‐μQFR Diagnostic Performance], the same band is ±0.057 and ±0.046 around 0.80 (ours). For μQFR from one view, the method paper reported intra- and inter-observer variability of 0.00 ± 0.03 [Tu et al. 2021 (μQFR, abstract), ¶4], which gives ±0.025 (ours).

**Figure 3.** The wider the disagreement between two readings, the wider the band of true values in which a reading falls on the wrong side of 0.80 more than one time in five. *Try:* set the standard deviation to 0.068 and to 0.055, the values against the wire for vFFR and 2D-μQFR in VERMONT, and to 0.03, the observer variability of μQFR in its method paper. The shaded band shrinks from 0.68–0.92 at 0.14 (REPEAT-QFR) to ±0.025 around 0.80 at 0.03. Our model: one reading equals the true value plus a normal error with the given standard deviation and no bias. The standard deviations from the papers are of differences between two readings, each with its own error, so they overstate the error of one reading if the two errors are of similar size.

#### Sources of disagreement between readings (research level)

REPEAT-QFR graded the in-procedure analyses against the standard operating procedure: 19% very good, 45% good, 28% acceptable, and 8% poor or very poor [Kristensen et al. 2026 (REPEAT-QFR, abstract), ¶5]. Suboptimal angiographic quality, poor analysis quality, a high SYNTAX score, and diabetes predicted larger variability [Kristensen et al. 2026 (REPEAT-QFR, abstract), ¶5] (the SYNTAX score grades the anatomical complexity of coronary disease on the angiogram, standard background), and the authors call the agreement modest [Kristensen et al. 2026 (REPEAT-QFR, abstract), ¶6].

In the earlier FAVOR II Europe-Japan study, in-procedure and core-laboratory QFR showed a correlation, reported as rho, of 0.83 [Westra et al. 2018 (FAVOR II Europe-Japan), Reproducibility] and a mean difference of −0.03 ± 0.07 [Westra et al. 2018 (FAVOR II Europe-Japan), Reproducibility]. With a standard deviation of 0.07 instead of 0.14, the band of Figure 3 is half as wide. The two studies differ in setting: a validation study with trained sites against a large outcome trial.

Manual editing is the step that automation targets. In VERMONT μQFR, 77% of vFFR lesions needed manual adjustment after semi-automated contouring, against 32% of 2D-μQFR lesions after AI-assisted segmentation [Akrawi et al. 2026 (VERMONT μQFR), 3.7. Time Efficacy and Contour Adjustment, ‘Table 2’]. Whether fewer edits mean smaller errors, rather than fewer corrections of errors, the study does not show.

## 4. Non-inferiority trials

**In short.** A wire-free index does not have to be better than the wire to be useful. It is enough if patients treated by its readings do not do clearly worse. A non-inferiority trial fixes in advance how much worse is still acceptable, the margin, and succeeds only if the data rule out anything worse than that. Failing to rule it out is not the same as showing that the new method is worse.

### Hypotheses and the margin

Let $p_T$ and $p_R$ be the one-year event rates with the test strategy (angiography-derived index) and the reference strategy (wire or intravascular imaging), and let $\Delta_{\text{NI}} > 0$ be the margin in percentage points. The trial tests

$$
H_0:\; p_T - p_R \ge \Delta_{\text{NI}} \qquad \text{against} \qquad H_1:\; p_T - p_R < \Delta_{\text{NI}} ,
$$

and rejects $H_0$, so shows non-inferiority, if the upper bound of a one-sided confidence interval for $p_T - p_R$ lies below $\Delta_{\text{NI}}$ (standard background). Trials report a one-sided 97.5% bound, which is the upper end of a two-sided 95% interval, or a one-sided 95% bound, the upper end of a two-sided 90% interval. The reporting of such trials has its own guideline, an extension of the CONSORT checklist for non-inferiority and equivalence trials [Piaggio et al. 2012 (abstract), ¶4], CONSORT standing for Consolidated Standards of Reporting Trials [Piaggio et al. 2012 (abstract), ¶4], because the main CONSORT statement focuses on trials that assess the superiority of one treatment over another [Piaggio et al. 2012 (abstract), ¶4].

### A toy calculation

Take two arms of 965 patients, both with a true event rate of 7%, and a margin of 3.5 percentage points (ours, with numbers of the size used by recent trials). The standard error of the difference between the two observed rates is

$$
\text{SE} = \sqrt{\frac{p_T(1-p_T)}{n} + \frac{p_R(1-p_R)}{n}} = 1.16 \text{ points},
$$

so if the observed difference is zero, the upper 97.5% bound is $1.96\,\text{SE} = 2.28$ points, below the margin. Before the trial, the probability of a bound below 3.5 when the true difference is zero, the power, is $\Phi(3.5/1.16 - 1.96) = 85\%$, where $\Phi$ is the standard normal cumulative distribution function (standard background). With a margin of 2.5 points it is 58%. If the test strategy is truly one point worse, 8% against 7%, the power is still 55%: a trial can show non-inferiority of a strategy that is somewhat worse, as long as the difference is smaller than the margin. For 90% power with a 3.5-point margin, each arm needs 1,117 patients, and with a 2.5-point margin 2,189 (ours, all with the normal approximation).

Two properties follow. First, the margin defines what the trial can show. A margin of 3.5 points on an event rate of 7% allows the test strategy up to half again as many events. Second, the test is built to protect against a false claim: if the true difference equals the margin, a trial of this size shows non-inferiority with probability 2.5%. A trial that fails has not shown that the test strategy is worse. It has failed to show that it is not worse by more than the margin.

### Measurement error in outcome trials

A wrong call changes the treatment, not the event directly. A lesion called negative and deferred adds risk only if it needed treatment, and a lesion called positive and stented adds the risks of the procedure and of the stent without the benefit. The difference in event rates between the arms is roughly the share of patients whose treatment differs between the two strategies, times the difference in risk that the different treatment causes (standard background). For example, if 10% of patients are managed differently and their one-year risk differs by 5 points, the arms differ by 0.5 points (ours, illustrative numbers). The band of uncertain calls of §3 sets the first factor, and the radius sensitivity of §1 sets how wide that band is for a given reconstruction error.

#### One-sided bounds and two-sided intervals (research level)

A two-sided 90% interval has the upper end of a one-sided 95% bound, a two-sided 95% interval that of a one-sided 97.5% bound. The choice is made in the protocol, together with the margin, and trials of the same question have used both (§5). Event rates estimated by Kaplan–Meier and differences estimated from hazard models give bounds that differ slightly from the crude proportions used above. Recomputing the bounds of §5 from the crude counts in the abstracts with the normal approximation gives values within 0.1 points of the reported ones for three of the four trials and 2.11 against 2.21 for FAST III (ours).

## 5. Randomised trials of angiography-derived physiology

**In short.** Five large randomised trials up to 2026 tested angiography-derived indices for treatment decisions. Against decisions from the angiogram by eye, QFR reduced events. Against the pressure wire, QFR failed to show non-inferiority in one European trial, while FFRangio and vFFR met it in two trials published in 2026. Against intravascular ultrasound, angiography-derived FFR met non-inferiority, with fewer vessels treated. The trials tested different products, margins, and patients, so their results do not transfer from one product to another.

### The trials

For all five trials only the abstracts were read. The numbers below are those of the abstracts.

**FAVOR III China** compared QFR with the angiogram read by eye. It was blinded and sham-controlled, at 26 hospitals [Xu et al. 2021 (FAVOR III China, abstract), ¶4], and patients had PCI only if QFR was 0.80 or less, or on visual assessment of the angiogram [Xu et al. 2021 (FAVOR III China, abstract), ¶4]. The primary endpoint was death from any cause, myocardial infarction, or ischaemia-driven revascularisation [Xu et al. 2021 (FAVOR III China, abstract), ¶4] at one year. In 3,825 patients [Xu et al. 2021 (FAVOR III China, abstract), ¶4], it occurred in 5.8% with QFR and 8.8% with angiography, a difference of −3.0 points (95% confidence interval −4.7 to −1.4) [Xu et al. 2021 (FAVOR III China, abstract), ¶4]. This is a superiority result against a weaker reference, as FAME was for the wire.

**FAVOR III Europe** compared QFR with the wire. It enrolled 2,000 patients, 1,008 to QFR and 992 to FFR [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4], with a non-inferiority margin of 3.4% [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4] for death, myocardial infarction, and unplanned revascularisation at 12 months [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. Events occurred in 6.7% with QFR and 4.2% with FFR [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4], a difference of 2.5% with a two-sided 90% interval of 0.9 to 4.2 [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. The upper limit exceeded the margin, so QFR did not meet non-inferiority [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. The lower end of the interval, 0.9, is also above zero, which suggests that QFR guidance in this trial led to more events, although the trial was not designed to test this.

**FLAVOUR II** compared angiography-derived FFR with IVUS for both the decision and the optimisation of the stent [Hu et al. 2025 (FLAVOUR II, abstract), ¶4]. In this trial, angiography-derived FFR was either QFR or μQFR [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Procedures]. Of 1,872 enrolled patients [Hu et al. 2025 (FLAVOUR II, abstract), ¶4], 923 and 916 were randomised after 33 withdrew [Hu et al. 2025 (FLAVOUR II, abstract), ¶4]. With a margin of 2.5 percentage points [Hu et al. 2025 (FLAVOUR II, abstract), ¶4], the outcome occurred in 6.3% against 6.0%, with an upper one-sided 97.5% bound of 2.4 [Hu et al. 2025 (FLAVOUR II, abstract), ¶4], so non-inferiority was met. Fewer vessels were treated: 69.5% of target vessels against 81.0% [Hu et al. 2025 (FLAVOUR II, abstract), ¶4].

**ALL-RISE** compared FFRangio with the wire in 1,930 patients, 965 in each group [Fearon et al. 2026 (ALL-RISE, abstract), ¶4], with a margin of 3.5 percentage points [Fearon et al. 2026 (ALL-RISE, abstract), ¶4]. Events occurred in 6.9% and 7.1% [Fearon et al. 2026 (ALL-RISE, abstract), ¶4], with an upper one-sided 97.5% bound of 2.1 points [Fearon et al. 2026 (ALL-RISE, abstract), ¶4], and non-inferiority was met.

**FAST III** compared vFFR with the wire at 37 European sites [Daemen et al. 2026 (FAST III, abstract), ¶4], in lesions of 30 to 80% diameter stenosis [Daemen et al. 2026 (FAST III, abstract), ¶4]. With 1,116 and 1,095 patients assessed [Daemen et al. 2026 (FAST III, abstract), ¶4] and a margin of 3.0 points [Daemen et al. 2026 (FAST III, abstract), ¶4], events occurred in 7.5% in both groups [Daemen et al. 2026 (FAST III, abstract), ¶4], with a risk difference of −0.02 points and a 95% interval of −2.25 to 2.21 [Daemen et al. 2026 (FAST III, abstract), ¶4], and non-inferiority was met.

**Figure 4.** Each trial against its own margin: the dot is the reported difference in event rates, the bar ends at the reported upper bound, and the dashed tick is the margin. Three bounds lie below their margins, FAVOR III Europe’s lies above. *Try:* in the toy trial at the bottom, raise the observed difference to 1.5 points, or lower the number of patients to 400, and watch the bound cross the margin. The reported values come from the abstracts. The bound of FAVOR III Europe is the end of a two-sided 90% interval, the others of two-sided 95% intervals. The toy trial assumes 7% events in the reference arm and the normal approximation (ours).

### Differences between the trials

The trials differ in more than their result. The products differ (QFR, QFR or μQFR, FFRangio, vFFR), as do the references (angiography by eye, wire, IVUS), the margins (2.5, 3.0, 3.4, and 3.5 points), the confidence levels, and the endpoints, which count unplanned [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4], ischaemia-driven [Xu et al. 2021 (FAVOR III China, abstract), ¶4], or any revascularisation [Daemen et al. 2026 (FAST III, abstract), ¶4]. The populations differ in the stenoses admitted: 30 to 80% diameter stenosis [Daemen et al. 2026 (FAST III, abstract), ¶4] in FAST III, 40–90% by visual estimate [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4] in FAVOR III Europe, 50–90% by visual assessment [Xu et al. 2021 (FAVOR III China, abstract), ¶4] in FAVOR III China, and at least 50% by visual estimation [Hu et al. 2025 (FLAVOUR II, abstract), ¶4] in FLAVOUR II. A pooled statement such as “angiography-derived FFR is non-inferior to the wire” is not what any one trial tested.

Three of the five trials were funded in whole or in part by the makers of the products they tested: ALL-RISE was funded by CathWorks [Fearon et al. 2026 (ALL-RISE, abstract), ¶4], FAST III by Pie Medical Imaging and Siemens Healthineers [Daemen et al. 2026 (FAST III, abstract), ¶4], and FAVOR III Europe by Medis Medical Imaging Systems and Aarhus University [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4].

Why QFR failed in FAVOR III Europe is not settled by the papers read for this lecture. Its authors concluded that the results do not support the use of QFR if FFR is available [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. The REPEAT-QFR analysis of §3 found modest agreement between in-procedure and core-laboratory analyses of the same images, which points at the analysis step rather than at the flow model alone, but it does not link the disagreement to the events.

#### Results by lesion type (research level)

A post hoc analysis of FLAVOUR II grouped vessels by a composite lesion risk score from percent diameter stenosis, lesion length, true bifurcation, ostial lesion, and heavy calcification [Yang et al. 2026 (FLAVOUR II by lesion characteristics), METHODS]. An ostial lesion lies at the origin of a vessel or branch. Target vessel failure, the primary end point, was cardiac death, target-vessel myocardial infarction, or target-vessel revascularisation [Yang et al. 2026 (FLAVOUR II by lesion characteristics), METHODS]. Overall, it occurred in 2.4% of vessels guided by angiography-derived FFR and 1.9% guided by IVUS [Yang et al. 2026 (FLAVOUR II by lesion characteristics), RESULTS]. In high-risk lesions with a score above 0.32 the rates were 5.1% against 1.9% [Yang et al. 2026 (FLAVOUR II by lesion characteristics), RESULTS], and in low-risk lesions 1.5% against 1.9% [Yang et al. 2026 (FLAVOUR II by lesion characteristics), RESULTS]. The authors caution that the analysis was not prespecified and should be considered hypothesis-generating [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Limitations]. Of the factors in the score, bifurcations are where §2 expects the reference to be hardest to set, because it steps down at each branch. Ostial lesions and calcification are not examined for their effect on the reconstruction in the papers read for this lecture.

#### Diagnostic accuracy and clinical outcome (research level)

The indices of §3 reached accuracies of 80 to 93% and sensitivities and specificities of 79 to 96% in their own studies (ours, from the table). QFR still failed to show non-inferiority in one outcome trial, while vFFR, with the lowest sensitivity or specificity in the table, 79% specificity against the wire in VERMONT, met it in FAST III. The validation studies and the outcome trials measured different things in different settings. A validation study checks the calls of trained analysts against the wire, and an outcome trial measures what happens to patients whose treatment followed the calls of many operators. VERMONT, for example, was a study in which all clinical decisions were based on wire FFR [Akrawi et al. 2025 (VERMONT), 5. Limitations], so it could not observe outcomes of vFFR guidance.

## 6. Fusion with intravascular imaging and CT

**In short.** An angiogram shows only the contrast-filled channel, not the vessel wall or its plaque, and it shows nothing where the artery is completely blocked. Intravascular imaging and CT supply what it misses. Joining them to the angiographic reconstruction is a registration problem of the kind treated in ar2.

Intravascular imaging records cross-sections along a pullback of the catheter, without the 3D course of the vessel, and the angiographic reconstruction gives the course with a coarse lumen. Placing each cross-section at the right point of the 3D centreline combines both. AutoFOX fuses angiography with OCT. Its authors name the difficulties as misalignment from the foreshortening of the angiogram and the non-uniform pullback of OCT [Li et al. 2025 (AutoFOX, abstract), ¶4]. Its alignment network reached a mean alignment error of 0.99 ± 0.81 mm along the vessel [Li et al. 2025 (AutoFOX, abstract), ¶4], and the fused models were validated against paired coronary CT angiography as the reference [Li et al. 2025 (AutoFOX, abstract), ¶4]. An alignment error of about a millimetre along the vessel matters for where a stent ends, less for the diameter at the throat, which the OCT measures in its own cross-section.

CT before the procedure helps where the angiogram sees nothing. In a chronic total occlusion the occluded segment carries no contrast. In a randomised trial of 400 patients with such an occlusion [Hong et al. 2021 (CT-CTO, abstract), ¶4], a CT scan before the procedure raised the rate of successful reopening [Hong et al. 2021 (CT-CTO, abstract), ¶4] from 84.0% to 93.5% [Hong et al. 2021 (CT-CTO, abstract), ¶4]. The abstract does not say whether the CT was registered to the live X-ray images or only read beforehand.

CT-derived FFR (§3) is the non-invasive end of the same idea: the whole geometry comes from CT, before any catheter.

## 7. Summary and defaults

**In short.** Wire-free FFR stands or falls with the narrowest diameter of the reconstruction, which enters to the fourth power or more. Small, one-sided errors near 0.80 change decisions. Validation studies report accuracies of 80 to 93%, outcome trials are mixed, and each product needs its own evidence.

- **Geometry.** The pressure drop depends on the narrowest radius with an exponent of 4 for friction and $4/(1 - A_s/A_0)$ for the expansion loss. In the running example, an overestimate of 0.15 mm in diameter moves FFR from 0.76 to 0.84–0.86. Keeping the computed value within 0.02 needs the diameter within about 0.02 to 0.04 mm in our models.
- **Flow.** Holding the flow fixed exaggerates the effect of a geometric error compared with holding the distal resistance fixed. Report which flow model a number assumes.
- **Reference.** A step-down reference across branches avoids overestimating lesions just after a large branch. Murray’s law (exponent 3) and the Huo–Kassab law (7/3) give different steps. State which exponent a method uses, or say that it is not known.
- **Agreement.** Report limits of agreement, not only correlation, and turn them into the band of true values around 0.80 in which calls are unreliable. With the REPEAT-QFR limits that band is 0.68–0.92.
- **Trials.** Read each trial for product, reference, margin, confidence level, endpoint, and population. Non-inferiority to the wire was met for FFRangio (ALL-RISE) and vFFR (FAST III) and not met for QFR (FAVOR III Europe). Angiography-derived FFR met it against IVUS (FLAVOUR II) and was superior to angiography by eye (FAVOR III China).
- **For reconstruction research.** The quantity that matters clinically is the computed index near 0.80, not an overall overlap score. A method should report its error in the narrowest diameter and in the computed index on lesions near the threshold (ar7).

## 8. Open problems of the series

The problems below join the reconstruction methods of ar1 to ar7 with the clinical use of this lecture. They are open in the sense that no source read for this series shows them solved.

- **Error in the narrowest diameter as a benchmark target.** Reconstruction papers report overlap, surface, and centreline metrics (ar7). One reconstruction paper read for this series measures the error at the narrowest point (ar3). On 500 synthetic coronary trees [Iyer et al. 2023, Reconstruction of coronary trees], projected as binary angiograms [Iyer et al. 2023, Synthetic dataset generation], its error in the minimum stenosis diameter was a mean absolute error of 0.27 ± 0.18 mm [Iyer et al. 2023, Reconstruction of coronary trees], and a pressure ratio across a reconstructed stenosis, computed by flow simulation, was 0.886 in the ground truth and 0.895 in the reconstructed vessel [Iyer et al. 2023, Effect of reconstruction error on hemodynamics]. The authors name clinical X-ray angiograms [Iyer et al. 2023, Future work] as a further application. None of the reconstruction papers read for this series measures the narrowest diameter on clinical angiograms against intravascular imaging or the pressure wire (ours, from a reading of their texts), although §1 shows it to be the quantity that dominates. A benchmark with paired angiograms and intravascular imaging would measure it.
- **Uncertainty at the threshold.** Generative and ensemble methods give a spread of reconstructions (ar6). Whether that spread, passed through a pressure-drop model, predicts the band of uncertain calls of §3 for a given lesion is untested. A calibrated band would tell the operator when to use the wire.
- **Motion and non-simultaneous views.** Two views taken at different times see the artery in different phases of the heartbeat (ar1, ar2). Dynamic fields and splats (ar4, ar5) model motion from many views. Recovering a lumen accurate to a few hundredths of a millimetre from two routine views remains open.
- **Pose without calibration.** Angiography-derived indices rely on the recorded C-arm geometry. Differentiable registration (ar2) can correct poses, but its effect on the reconstructed narrowest diameter has not been measured.
- **Physics inside the reconstruction.** The contrast arrival times used for the flow (§1) and the lumen are estimated separately. A reconstruction constrained by contrast kinetics (ar6) and by a differentiable pressure-drop model could use one to correct the other. The trade-off between a stronger prior and hallucinated narrowing (ar6) would need to be measured at the threshold.
- **Eccentric lumens and side branches.** One or two views see widths, not areas. Reconstructions that do not assume round cross-sections (ar3 to ar5) could address the high-risk lesions of the FLAVOUR II analysis, if their accuracy at bifurcations and ostia can be shown.
- **Operator dependence.** REPEAT-QFR found modest agreement between analyses of the same images. Automated segmentation needed fewer manual edits in VERMONT μQFR (§3), but whether it reduces the error at the threshold, in an outcome trial, is not known.

## 9. Check yourself

1.  A reconstruction overestimates the narrowest diameter of the running example by 0.15 mm. In which direction does the computed FFR move, and why does the size of the shift depend on the flow model?
2.  Why is the expansion term of the pressure drop more sensitive to the radius than $r^{-4}$, and when is the difference largest?
3.  A left main artery of 4.2 mm gives off a left anterior descending artery of 3.2 mm. What is the circumflex reference under Murray’s law and under the Huo–Kassab law?
4.  Limits of agreement of −0.26 to 0.29 are reported between two readings. What standard deviation of the differences does this correspond to, and over which band of true values is a reading wrong more than 20% of the time?
5.  Two arms of 965 patients each have 7% events. What is the upper one-sided 97.5% bound if the observed difference is zero, and what is the power for a margin of 3.5 points?
6.  FAVOR III Europe found 6.7% against 4.2% events. Did it show that QFR guidance is worse than FFR guidance? What did it show?
7.  Why can the results of ALL-RISE and FAVOR III Europe not be read as a comparison of FFRangio with QFR?

Answers

1.  Upwards, from 0.76 to 0.86 with the flow fixed and 0.84 with the distal resistance fixed: a milder stenosis carries more flow, which raises the drop again (§1).
2.  Its exponent is $4/(1 - A_s/A_0)$, because the reference area $A_0$ in $1/A_s - 1/A_0$ does not change with the throat. It is largest for mild stenoses, where $A_s/A_0$ is close to 1, but the term itself is then small (§1).
3.  3.46 mm under Murray’s law and 3.04 mm under the Huo–Kassab law (§2).
4.  0.14. True values from 0.68 to 0.92, with one reading modelled as the truth plus a normal error of that size (§3).
5.  2.28 points, and 85% (§4).
6.  No. The upper end of its two-sided 90% interval, 4.2%, exceeded the margin of 3.4%, so non-inferiority was not shown. Inferiority was not the hypothesis tested, although the lower end of the interval, 0.9, lies above zero (§5).
7.  They tested different products in different populations, with different margins (3.5 and 3.4 points), confidence levels, and endpoints, and neither compared the two products directly (§5).

## References

- Akrawi et al. 2025 (VERMONT). VERMONT: Vessel Fractional Flow Reserve (vFFR) Assessment of Stenosis Severity: A Prospective Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC12679524/
- Akrawi et al. 2026 (VERMONT μQFR). VERMONT μQFR: Diagnostic Accuracy of Murray Law‐Based 2D‐μQFR Compared to 3D‐μQFR and vFFR. https://pmc.ncbi.nlm.nih.gov/articles/PMC13667326/
- Andersen et al. 2024 (FAVOR III Europe, abstract). Quantitative flow ratio versus fractional flow reserve for coronary revascularisation guidance (FAVOR III Europe): a multicentre, randomised, non-inferiority trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/39488224?resultType=core&format=json
- Araújo and Ribeiro 2026 (editorial, Portuguese). Modelos Geométricos na Bifurcação do Tronco da Coronária Esquerda: Precisão Matemática versus Complexidade Biológica. https://pmc.ncbi.nlm.nih.gov/articles/PMC13399164/
- Bland and Altman 1986 (abstract). Statistical methods for assessing agreement between two methods of clinical measurement. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/2868172?resultType=core&format=json
- Daemen et al. 2026 (FAST III, abstract). Angiography-Based Physiology to Guide Coronary Revascularization. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/41910382?resultType=core&format=json
- Fearon et al. 2019 (FAST-FFR, abstract). Accuracy of Fractional Flow Reserve Derived From Coronary Angiography. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/30586699?resultType=core&format=json
- Fearon et al. 2026 (ALL-RISE, abstract). Angiography-Derived Fractional Flow Reserve to Guide PCI. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/41910384?resultType=core&format=json
- Hong et al. 2021 (CT-CTO, abstract). Effect of Coronary CTA on Chronic Total Occlusion Percutaneous Coronary Intervention: A Randomized Trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/34147439?resultType=core&format=json
- Hu et al. 2025 (FLAVOUR II, abstract). Angiography-derived fractional flow reserve versus intravascular ultrasound to guide percutaneous coronary intervention in patients with coronary artery disease (FLAVOUR II): a multicentre, randomised, non-inferiority trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/40174597?resultType=core&format=json
- Huo and Kassab 2012 (abstract). Intraspecific scaling laws of vascular trees. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/21676970?resultType=core&format=json
- Iyer et al. 2023. A multi-stage neural network approach for coronary 3D reconstruction from uncalibrated X-ray angiography images. https://pmc.ncbi.nlm.nih.gov/articles/PMC10579444/
- Kristensen et al. 2026 (REPEAT-QFR, abstract). Repeatability and quality assessment of QFR in the FAVOR III Europe trial: the REPEAT-QFR study. https://doi.org/10.4244/eij-d-25-00668
- Li et al. 2025 (AutoFOX, abstract). AutoFOX: An automated cross-modal 3D fusion framework of coronary X-ray angiography and OCT. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/39700845?resultType=core&format=json
- Masdjedi et al. 2020 (FAST vFFR). Validation of a three-dimensional quantitative coronary angiography-based software to calculate fractional flow reserve: the FAST study. https://doi.org/10.4244/eij-d-19-00466
- Nørgaard et al. 2014 (NXT, abstract). Diagnostic performance of noninvasive fractional flow reserve derived from coronary computed tomography angiography in suspected coronary artery disease: the NXT trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/24486266?resultType=core&format=json
- Piaggio et al. 2012 (abstract). Reporting of noninferiority and equivalence randomized trials: extension of the CONSORT 2010 statement. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/23268518?resultType=core&format=json
- Pijls et al. 1996 (abstract). Measurement of fractional flow reserve to assess the functional severity of coronary-artery stenoses. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/8637515?resultType=core&format=json
- Tonino et al. 2009 (FAME, abstract). Fractional flow reserve versus angiography for guiding percutaneous coronary intervention. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/19144937?resultType=core&format=json
- Tu et al. 2016 (FAVOR Pilot, abstract). Diagnostic Accuracy of Fast Computational Approaches to Derive Fractional Flow Reserve From Diagnostic Coronary Angiography: The International Multicenter FAVOR Pilot Study. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/27712739?resultType=core&format=json
- Tu et al. 2021 (μQFR, abstract). Diagnostic accuracy of quantitative flow ratio for assessment of coronary stenosis significance from a single angiographic view: A novel method based on bifurcation fractal law. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/33660921?resultType=core&format=json
- Westra et al. 2018 (FAVOR II Europe-Japan). Diagnostic Performance of In‐Procedure Angiography‐Derived Quantitative Flow Reserve Compared to Pressure‐Derived Fractional Flow Reserve: The FAVOR II Europe‐Japan Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC6064860/
- Xu et al. 2017 (FAVOR II China, abstract). Diagnostic Accuracy of Angiography-Based Quantitative Flow Ratio Measurements for Online Assessment of Coronary Stenosis. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/29101020?resultType=core&format=json
- Xu et al. 2021 (FAVOR III China, abstract). Angiographic quantitative flow ratio-guided coronary intervention (FAVOR III China): a multicentre, randomised, sham-controlled trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/34742368?resultType=core&format=json
- Yang et al. 2026 (FLAVOUR II by lesion characteristics). Angiography-Derived FFR Versus IVUS to Guide PCI According to Angiographic Lesion Characteristics. https://pmc.ncbi.nlm.nih.gov/articles/PMC13574350/
