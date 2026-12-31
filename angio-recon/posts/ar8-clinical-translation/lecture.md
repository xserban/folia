# From the lumen to FFR and clinical trials

Source: https://xserban.github.io/folia/angio-recon/posts/ar8-clinical-translation/ · Version 0.16 (2026-12-27) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Westra et al. 2018 (FAVOR II Europe-Japan), QFR computation], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture follows a reconstructed lumen to the pressure ratio that is calculated from it, compares this ratio with the pressure wire, and explains what randomised trials have shown. It ends with the evidence on patients and the open problems of the whole series. This lecture builds on Lectures 1 to 8.*

## Introduction

The previous lectures ended with a shape: a tree of coronary arteries, reconstructed from two or a few X-ray images. A cardiologist who looks at a narrowing has a different question, namely whether it limits the blood flow so much that a stent is worth considering. Several commercial programs answer this question from the angiogram, without a pressure wire in the artery. They measure the lumen, assume or measure a flow, and calculate the pressure behind the narrowing. This last lecture of the series follows the calculation from the diameter to the decision, and then asks what has been shown in patients.

Two kinds of evidence have to be kept apart. A comparison with a pressure wire shows whether a program returns the right number. A randomised trial shows whether patients whose treatment followed this number fared as well as others. An index can pass the first test and fail the second, and the lecture contains such a case.

**Running example.** The invented narrowing of the series lies in the left anterior descending artery (LAD), whose healthy diameter is 3.0 mm. It is 1.2 mm wide over a length of 10 mm. Its fractional flow reserve (FFR), the pressure behind the narrowing divided by the pressure in the aorta, is 0.76. A reconstruction from two views 62 degrees apart returns 1.35 mm, which is 0.15 mm too wide. Lecture 1 states that the calculated FFR then lies above the threshold of 0.80. Here this result is derived.

**Outline.** The background introduces the four programs that appear in the lecture. §1 explains FFR and the origin of its threshold. §2 contains the main calculation, from an error of the diameter to an error of the pressure. §3 adds the two other inputs, the healthy diameter and the flow, and shows that two programs can agree in FFR although they disagree in the diameter. §4 examines the agreement with the pressure wire. §5 explains how a non-inferiority trial is read, and §6 applies this to the randomised trials. §7 collects the evidence on patients from the whole series, and §8 names what remains open.

**To remember.** When you read a claim about a clinical use, ask first with what the program was compared: a known shape, a pressure wire, or the course of patients. Each comparison answers a different question.

## Background: programs that calculate FFR from angiograms

FFR is measured with a thin wire that carries a pressure sensor. A calculated FFR replaces the wire by a model. The programs whose method is described in the papers read work in this order:

1.  **Lumen.** The edges of the vessel are marked in one or more X-ray images, and a tube with a changing diameter is reconstructed.
2.  **Healthy diameter.** The program estimates how wide the vessel would be without the disease, the reference diameter.
3.  **Flow.** The amount of blood that passes each second is assumed, or estimated from the images.
4.  **Pressure.** A law of fluid mechanics gives the loss of pressure along the tube.

The result is an index between 0 and 1 that is read like FFR. Four such indices appear in the trials.

| Index                        | Program in the papers read                                                                                                                                                                        | Views used for the lumen                                          |
|:-----------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------|
| QFR, quantitative flow ratio | QAngio XA 3D (Medis) [Westra et al. 2018 (FAVOR II Europe-Japan), QFR computation], in one trial a program of Pulse Medical [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Procedures] | two [Westra et al. 2018 (FAVOR II Europe-Japan), QFR computation] |
| μQFR                         | Pulse Medical [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Procedures]                                                                                                               | one [Tu et al. 2021 (μQFR, abstract), ¶4], in a variant two       |
| vFFR, vessel FFR             | CAAS Workstation (Pie Medical Imaging) [Akrawi et al. 2025 (VERMONT), Appendix 10]                                                                                                                | two [Akrawi et al. 2025 (VERMONT), 1. Introduction]               |
| FFRangio                     | CathWorks [Solanki et al. 2021, Introduction]                                                                                                                                                     | two or more [Fearon et al. 2019 (FAST-FFR, abstract), ¶4]         |

The programs work with outlines and geometry, as described in Lecture 2. None of the papers read describes one of the trained or fitted reconstruction methods of Lectures 4 to 7 as part of such a program, apart from networks that mark the vessels in the images.

**To remember.** Keep the name of the index and of the program with every result. “FFR from the angiogram” is a family of programs with different inputs, and evidence for one of them does not cover the others.

## 1. FFR and its threshold

**In short.** FFR compares the pressure behind a narrowing with the pressure in the aorta while the flow is at its maximum. A threshold of 0.75 was examined in 1996 in 45 patients. Later trials used 0.80, and in one of them decisions based on FFR led to fewer events than decisions based on the angiogram. The pressure wire is therefore the usual comparison for a calculated value.

A narrowing matters to the heart muscle through the flow that it still permits. The flow itself is difficult to measure in a single artery, whereas a pressure can be measured with a wire. FFR uses the second quantity as a substitute for the first.

### The measurement

Pressure drives blood through two resistances in series: the narrowing, and behind it the many small vessels of the heart muscle. At rest, the small vessels can widen and compensate for a narrowing, so that a pressure measured at rest says less about its severity. A drug such as adenosine opens them. The state of maximal flow that results is called hyperaemia. The resistance of the small vessels is then low and nearly constant, and the flow is approximately proportional to the pressure that reaches them. The pressure $P_d$ behind the narrowing, divided by the pressure $P_a$ in the aorta, thus estimates the share of the maximal flow that remains:

$$
\text{FFR} = \frac{P_d}{P_a}.
$$

In the example, the aortic pressure is 100 mmHg and the pressure behind the narrowing 76 mmHg. The artery supplies about 76% of the flow that it could supply without the narrowing, under the assumptions just named.

**To remember.** FFR belongs to the state of maximal flow. Before comparing a calculated value with it, check whether the program uses a flow for this state.

### Origin of the threshold

In 1996, Pijls et al. compared FFR with three tests for a lack of blood supply (ischaemia) in 45 patients [Pijls et al. 1996 (abstract), ¶4] with a narrowing of moderate severity. All 21 patients with a value below 0.75 [Pijls et al. 1996 (abstract), ¶4] showed ischaemia in at least one test. Of the 24 patients with a value of 0.75 or higher, 21 showed none in any test [Pijls et al. 1996 (abstract), ¶4]. The study is small, and only its abstract was read.

The later trial FAME used 0.80. It randomised 1,005 patients with narrowings in several arteries [Tonino et al. 2009 (FAME, abstract), ¶4]. In one group, the narrowings that had been selected on the angiogram received a stent. In the other, they received one only at an FFR of 0.80 or less [Tonino et al. 2009 (FAME, abstract), ¶4]. After one year, death, a non-fatal heart attack, or a repeated treatment had occurred in 18.3% of the first and 13.2% of the second group [Tonino et al. 2009 (FAME, abstract), ¶4]. This result concerns the wire and not a calculated index. It explains why the wire became the comparison for all indices of this lecture.

The biology does not change abruptly at 0.80. The number is a convention that turns a continuous quantity into a decision, and values between 0.75 and 0.80 lie between the two thresholds that have been used.

**To remember.** Treat 0.80 as a convention supported by trials with the wire. A value just above it and one just below it describe almost the same narrowing.

## 2. From diameter to pressure

**In short.** Blood loses pressure in a narrowing by friction and in the jet behind it. Both losses decrease with about the fourth power of the diameter or more strongly. In the example, a diameter that is 0.15 mm too large raises the calculated FFR from 0.76 to 0.84 or 0.86, and a diameter that is 0.15 mm too small lowers it to 0.66 or 0.57. An error of about 0.03 mm already changes FFR by 0.02.

The step from a shape to a pressure is where a small error of the reconstruction becomes large. A simple law is sufficient to see why, and its numbers can be followed by hand.

### Two losses of pressure

For blood that flows through a stenosis, the literature uses a law with a term proportional to the flow $Q$ and a term proportional to its square. Lyras and Lee (2021) review this form. The first term describes friction in smooth, layered flow, as in Poiseuille’s law for a tube [Lyras and Lee 2021, Existing reduced-order models]. The second is often attributed to turbulence and the separation of the flow behind the narrowing [Lyras and Lee 2021, Existing reduced-order models], although the authors call its physical meaning more ambiguous [Lyras and Lee 2021, Existing reduced-order models]. The blood leaves the narrow part as a fast jet, which mixes with slower blood, and a part of its energy of motion is lost there.

We use the simplest version with both terms. For a narrowing with the diameter $d$, the length $L$, and the cross-section $A_s$, in an artery with the healthy cross-section $A_0$, the loss of pressure is

$$
\Delta p = \underbrace{\frac{128\,\mu L}{\pi d^4}\,Q}_{\text{friction}} + \underbrace{\frac{\rho}{2}\left(\frac{1}{A_s}-\frac{1}{A_0}\right)^{2} Q^2}_{\text{jet}}.
$$

Here $\mu$ is the viscosity of the blood, set to 3.5 mPa·s, and $\rho$ its density, set to 1,060 kg/m³. The quotient $Q/A_s$ is the mean speed of the blood in the narrowing, and $Q/A_0$ that in the healthy artery. The second term thus contains the square of the difference between the two speeds.

This is a simplified form of the older law of Young and Tsai, as printed by Lyras and Lee. The differences are listed after the calculation.

**To remember.** Both terms contain the narrowest diameter, and the healthy diameter enters only the second. For the pressure, the narrowest place is the part of the reconstruction that has to be right.

### An error of 0.15 mm

**Assumptions.** The narrowing is a round, stiff tube with a diameter of 1.2 mm over its whole length of 10 mm. The pressure in the aorta is 100 mmHg, and the pressure in the veins, at the end of the path, is set to zero. The flow is not measured. It is chosen so that the law gives the FFR of the example, 0.76, and this requires 2.33 mL/s. The number is a result of our model, and we have no measurement with which to compare it.

**True diameter.** Friction and the jet each cost 12.0 mmHg, together 24 mmHg, so that FFR is 0.76.

> **Calculation.** The two losses at the true diameter: Friction: 128 × viscosity × length × flow ÷ (π × diameter⁴) = 128 × 0.0035 × 0.010 × 2.33 millionths ÷ (3.14 × 0.0012⁴) = 1600 Pa = 12.0 mmHg; Speed of the blood: 2.33 mL/s ÷ 1.13 mm² = 2.06 m/s in the narrowing, 2.33 ÷ 7.07 = 0.33 m/s in the healthy artery; Jet: half the density × (difference of the speeds)² = 530 × (2.06 − 0.33)² = 1600 Pa = 12.0 mmHg; FFR = (100 − 12.0 − 12.0) ÷ 100 = 0.76

**Reconstructed diameter.** A diameter of 1.35 mm is larger by one eighth. The friction at the same flow decreases by the fourth power of 1.125, from 12.0 to 7.5 mmHg. The jet is slower, and its loss decreases from 12.0 to 6.7 mmHg. The calculated FFR is 0.86.

> **Calculation.** FFR with a narrowest diameter of 1.35 mm: Diameter: 1.35 ÷ 1.2 = 1.125, and to the fourth power 1.60; Friction at the same flow: 12.0 ÷ 1.60 = 7.5 mmHg; Speed in the narrowing: 2.33 ÷ 1.43 = 1.63 m/s. Jet: 530 × (1.63 − 0.33)² = 897 Pa = 6.7 mmHg; FFR at the same flow: (100 − 7.5 − 6.7) ÷ 100 = 0.86; With an unchanged resistance of the small vessels the flow is 2.57 mL/s. Friction 8.3 and jet 8.1 mmHg, so FFR = 0.84

**A second assumption on the flow.** A wider narrowing lets more blood pass. If the program holds the resistance of the small vessels constant and not the flow, the flow increases to 2.57 mL/s. The larger flow costs additional pressure, and FFR becomes 0.84. The two values are the results of our law under two assumptions on the flow.

The true value lies below 0.80 and both calculated values above it. An error of 0.15 mm, about 0.7 of a pixel in the plane of the heart, reverses the decision (Figure 1).

**Figure 1.** A diameter that is measured 0.15 mm too wide moves the calculated FFR of the example from below to above 0.80. *Try:* move the error to −0.15 mm and compare the two changes. *Simplified:* a round and stiff narrowing with steady flow. The two curves belong to our two assumptions on the flow and not to a commercial program.

**To remember.** To judge a small error of the diameter, divide it by the narrowest diameter and multiply by about four. An error of 5% then changes the calculated loss of pressure by about 20% at the same flow. For larger errors, use the full law.

### Constants of the law

Our law differs from the printed one in three points.

- **Factor of the jet.** The printed law multiplies the second term by a number from experiments, 1.52 [Lyras and Lee 2021, Young and Tsai model \[7, 12–14\]]. We use 1, a value that the paper also tried and describes as the original proposal [Lyras and Lee 2021, Short axisymmetric lesions (G1, G2)].
- **Length.** The printed law replaces the length by a combination of the length and the diameter [Lyras and Lee 2021, Young and Tsai model \[7, 12–14\]]. We use the plain length.
- **Beat of the heart.** The printed law has a third term for the acceleration of the blood. We use a steady flow, which Lyras and Lee consider acceptable for FFR if mean values over a complete heartbeat are used [Lyras and Lee 2021, Eccentric lesion (G4)].

The result depends little on the details of the law. With the factor 1.52 and the changed length, the flow has to be set to a lower value to give 0.76, and the same error then leads to 0.86 or 0.83. A narrowing of 5 or 20 mm length, again with the flow set to give 0.76, also yields 0.84 to 0.86. The reason is that the start is fixed: the calculation distributes a known loss of 24 mmHg between two terms that depend on the diameter in a similar way. What it does not test is the law itself. Lyras and Lee compared the older laws with detailed flow simulations in idealised shapes. In their tests, the law of Young and Tsai deviated from the simulations and gave a larger loss than their own modified law [Lyras and Lee 2021, Eccentric lesion (G4)]. With a factor of 1 for the jet, the loss was smaller, but still larger than with their own law [Lyras and Lee 2021, Short axisymmetric lesions (G1, G2)]. They also cite an earlier study in which the law overestimated the loss in severe narrowings [Lyras and Lee 2021, Young and Tsai model \[7, 12–14\]].

> **Calculation.** The same error with the law as printed: Factor 1.52 for the jet, and a length of 0.83 × 10 + 1.64 × 1.2 = 10.3 mm; The flow that gives 0.76 is now 2.00 and not 2.33 mL/s; At 1.35 mm: FFR = 0.86 at the same flow, 0.83 with the same small vessels

**To remember.** A check with other constants shows how strongly a result depends on them. Whether the law itself is right can be shown only by a comparison with a measurement or a more detailed simulation.

### Direction and size of the error

The same error in the other direction has a larger effect. If the example is measured as 1.05 mm, the calculated FFR is 0.57 at the same flow and 0.66 with the same small vessels. The decision for this narrowing would not change, because the value was already below 0.80. For a narrowing whose true value lies a little above 0.80, the roles are exchanged: a lumen measured too narrow leads to a stent that the wire would not have supported. A program that errs in one direction therefore produces one kind of wrong decision more often than the other.

In the example, an error of only 0.035 mm changes the calculated FFR by 0.02 if the small vessels are unchanged, and 0.024 mm are sufficient at the same flow. This is less than one sixth of a pixel. An error of 0.05 mm, the mean that one group found on metal models (see Lecture 1 §1), gives 0.79 or 0.80 and just reaches the threshold.

> **Calculation.** Error that moves FFR by 0.02: 0.76 becomes 0.78 with an error of 0.035 mm if the small vessels are unchanged, and of 0.024 mm if the flow is unchanged; Pixel in the plane of the heart: 0.215 mm. 0.035 ÷ 0.215 = 0.16 and 0.024 ÷ 0.215 = 0.11 of a pixel

A method cannot be expected to reach a few hundredths of a millimetre for a single narrowing. In patients, single diameters differed from catheter images by several tenths of a millimetre (see Lecture 2 §5). A calculated FFR near the threshold is hence uncertain even before the flow is considered.

**To remember.** Ask for the sign of the mean error and not only for its size. A lumen measured too wide hides narrowings that matter, and one measured too narrow invents them.

#### Power of the jet (research level)

The loss by friction contains $d^{-4}$ exactly. For the jet the power depends on the severity. With the ratio of the areas $a = A_s/A_0 = (d/D_0)^2$, where $D_0$ is the healthy diameter, the term is proportional to $(1/a - 1)^2$, and its local power of the diameter is

$$
-\frac{\partial \ln \Delta p_{\text{jet}}}{\partial \ln d} = \frac{4}{1-a}.
$$

In the example $a$ is 0.16, and the jet depends on the diameter with a power of 4.8. For a lumen of 2.0 mm in the same artery the power is 7.2. The relative effect of an error is thus larger in a mild narrowing. The loss itself is small there, so the absolute effect on FFR is smaller.

> **Calculation.** How strongly the jet depends on the diameter: Ratio of the areas: (1.2 ÷ 3.0)² = 0.16; Local power: 4 ÷ (1 − 0.16) = 4.76; At 2.0 mm: 4 ÷ (1 − 0.44) = 7.2

**To remember.** The rule of the fourth power is a lower limit. For the jet, the power exceeds four and increases as the narrowing becomes milder.

#### Lumens that are not round (research level)

The law assumes a circle. The lumen of a real artery can be oval. With ultrasound from inside, Tu et al. found a mean short diameter of 2.5 mm [Tu et al. 2012, Results] and a mean long diameter of 3.0 mm [Tu et al. 2012, Results] at 519 positions along 40 coronary vessels of patients, and not only at narrowings. For the pressure, the area and the shape of the opening matter, whereas an X-ray image shows a width.

Suppose that the lumen is an ellipse of 1.4 by 1.0 mm. Its area is 3% smaller than that of a circle of 1.2 mm, and with the small vessels of the example its FFR is 0.75. A program with one view assumes a circle. If the view shows the wide side, it calculates 0.86, and if it shows the narrow side, 0.62. Two views at right angles that show both axes give the area correctly. Two views at other angles do not (see Lecture 1 §6).

> **Calculation.** A lumen of 1.4 by 1.0 mm: Area: π ÷ 4 × 1.4 × 1.0 = 1.10 mm², against 1.13 mm² for a circle of 1.2 mm; Friction in an ellipse with these axes: 1.12 times that of the circle; FFR with the same small vessels: 0.75 for the ellipse, 0.76 for the circle of 1.2 mm; One view, circle of 1.4 mm assumed: 0.86. The other view, circle of 1.0 mm assumed: 0.62

**To remember.** For an oval lumen, the choice of the view can cost more than the error of 0.15 mm in the main calculation. Check how a program with one view selects it.

## 3. Reference diameter and flow

**In short.** A program also needs the healthy diameter and the flow, and neither is visible in the narrowing. Two programs were applied to the same 205 narrowings. Their mean narrowest diameters differ by 0.4 mm, their mean FFR only by 0.03 or 0.04. A comparison of the narrowest diameters of two programs therefore does not predict a difference in FFR, although an error of this diameter has a large effect within one program (§2).

The narrowest diameter is the first of three inputs. Each program estimates the healthy diameter and the flow in its own way, and these choices decide whether the results of two programs can be compared.

### The healthy diameter

The reference diameter has two uses. It turns the narrowest diameter into a percentage, the diameter stenosis, and it often determines the flow.

An artery becomes narrower at each branch that it gives off. One way to draw the reference ignores this. vFFR uses a straight taper along the vessel and leaves out the side branches [Akrawi et al. 2025 (VERMONT), 1. Introduction]. μQFR lets the reference decrease in steps, one at each branch [Tu et al. 2021 (μQFR, abstract), ¶4], with a size that follows from the diameter of the branch. Behind a large branch, the straight line lies above the step, and the same lumen appears as a more severe narrowing (Figure 2).

**Figure 2.** A straight reference line passes over the steps at the branches. A narrowing directly behind a large branch then appears more severe: 50% and not 42% for the same lumen of 1.6 mm. *Try:* move the narrowing along the vessel and find the places where both references agree. *Simplified:* an invented vessel whose steps follow Murray’s law. The straight line connects the two ends of the stepped reference, whereas programs fit it to healthy parts of the vessel.

For the pressure itself, the reference matters little. In the example, a reference of 3.3 mm in place of 3.0 mm changes the diameter stenosis from 60 to 64% and FFR at the same flow only from 0.76 to 0.75. The effect becomes large when the program derives the flow from it. If a fixed speed of the blood is multiplied by the area of the healthy artery, a diameter that is 10% too large raises the flow by 21%, and FFR falls to 0.67.

> **Calculation.** Diameter stenosis with another reference: Reference 2.7 mm: 1 − 1.2 ÷ 2.7 = 56%; Reference 3.0 mm: 1 − 1.2 ÷ 3.0 = 60%; Reference 3.3 mm: 1 − 1.2 ÷ 3.3 = 64%

> **Calculation.** Effect of a reference diameter that is 10% too large: Reference 3.3 mm, flow unchanged: FFR = 0.75; Flow = speed × area of the healthy artery: 2.33 × 1.1² = 2.83 mL/s; Friction 12.0 × 1.21 = 14.5 mmHg, jet 18.7 mmHg; FFR = (100 − 14.5 − 18.7) ÷ 100 = 0.67; With 2.7 mm instead: 0.83

Two laws for the diameters at a branch

If one branch and the main vessel are measured, a law of branching supplies the diameter of the other branch. Two laws are in use, and both have the form

$$
D_0^{\gamma} = D_1^{\gamma} + D_2^{\gamma},
$$

in which $D_0$ is the diameter before the branching and $D_1$ and $D_2$ are those behind it. Murray’s law has $\gamma = 3$. It follows from the assumption that an artery minimises the power needed to drive the blood and to maintain its volume. The law of Huo and Kassab starts from other assumptions on the whole tree and is usually quoted with $\gamma = 7/3$. This exponent is not contained in the abstract that we read, which speaks only of relations between diameter, length, flow, and volume [Huo and Kassab 2012 (abstract), ¶4]. We use it here as general knowledge.

A left main artery of 4.2 mm divides into an LAD of 3.2 mm and a second branch. Murray’s law gives 3.46 mm for this branch and the other law 3.04 mm. A lumen of 1.8 mm at its origin is then a narrowing of 48 or 41%. The papers read name Murray’s law for μQFR and do not state the exponent.

> **Calculation.** Second branch by both laws: Exponent 3: 4.2³ − 3.2³ = 41.3, and its cube root is 3.46 mm; Exponent 7/3: 4.2 to the power 7/3 minus 3.2 to the power 7/3 = 28.46 − 15.09 = 13.37, and to the power 3/7 3.04 mm; A lumen of 1.8 mm: 1 − 1.8 ÷ 3.46 = 48%, 1 − 1.8 ÷ 3.04 = 41%

**To remember.** Two correct measurements with two laws can lie on both sides of a threshold for the diameter stenosis. Ask which law a program uses before comparing percentages at a branch.

**To remember.** Look up what a program does with the reference diameter. If it only divides by it, an error changes a percentage. If it also calculates the flow from it, the error enters the pressure with full weight.

### The flow

The pressure depends on the flow at least as directly as on the healthy diameter. In the example, a flow that is assumed 20% too low raises the calculated FFR to 0.83, and one that is 20% too high lowers it to 0.68. An error of the flow of one fifth has about the effect of 0.1 mm in the diameter.

> **Calculation.** Effect of the assumed flow: 20% less, 1.86 mL/s: friction 12.0 × 0.8 = 9.6, jet 12.0 × 0.8² = 7.7 mmHg, FFR = 0.83; 20% more, 2.80 mL/s: friction 12.0 × 1.2 = 14.4, jet 12.0 × 1.2² = 17.3 mmHg, FFR = 0.68

Two ways are common. The flow can be taken from a mean value of earlier patients. vFFR belongs to this group: its flow was derived from clinical data and is adapted with the measured aortic pressure and the shape of the vessel [Masdjedi et al. 2020 (FAST vFFR), ¶28]. The flow can also be estimated from the film, by counting the images in which the contrast agent moves along the vessel (frame count). μQFR converts this speed into one for maximal flow [Akrawi et al. 2026 (VERMONT μQFR), 2.2. Study Procedures].

The pilot study FAVOR compared such choices with the wire on the same 84 vessels of 73 patients, with an analysis in core laboratories. With one fixed speed for all patients, the index classified 80% of the vessels correctly, with a speed from the contrast agent 86%, and with a speed measured under adenosine 87% [Tu et al. 2016 (FAVOR Pilot, abstract), ¶4]. The intervals of the three values overlap widely, and only the abstract was read. The abstract reports a significant advantage of the second choice over the first for the area under the ROC curve [Tu et al. 2016 (FAVOR Pilot, abstract), ¶4].

An estimate from the contrast agent has a condition of its own. The time at which the contrast agent arrives also depends on how fast it was injected, so times from two injections cannot be compared without a correction. In a phantom of the arteries of the brain, through which a pump drove the liquid, all measured times became shorter when the same amount was injected faster [Ionita et al. 2014, 3. Results], and the authors conclude that maps of such times are no diagnostic tool on their own [Ionita et al. 2014, 4. Discussions]. The study did not examine coronary arteries.

**To remember.** When two calculated values differ, compare the flows before the shapes. An improved lumen cannot correct a flow that was assumed for the average patient.

### Two programs on the same 205 narrowings

The study VERMONT measured 205 narrowings of intermediate severity in one hospital with vFFR and with the pressure wire (Akrawi et al. 2025 (VERMONT)). A second paper of the same group analysed the same narrowings later with μQFR (Akrawi et al. 2026 (VERMONT μQFR)). The two papers describe one group of patients and count as one. Their mean values show whether the calculation of §2 can be carried over from one program to another.

| Mean of 205 narrowings | vFFR                                                                                                | μQFR                                                                                                                                                                                                |
|:-----------------------|:----------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Narrowest diameter     | 1.6 mm [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data]            | 2.0 mm [Akrawi et al. 2026 (VERMONT μQFR), 3.2. Baseline Characteristics and Procedural Data]                                                                                                       |
| Reference diameter     | 2.9 mm [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data, ‘Table 1’] | 3.2 mm [Akrawi et al. 2026 (VERMONT μQFR), 3.2. Baseline Characteristics and Procedural Data]                                                                                                       |
| Length                 | 23 mm [Akrawi et al. 2025 (VERMONT), 3.2. Baseline Characteristics and Procedural Data]             | 27 mm [Akrawi et al. 2026 (VERMONT μQFR), 3.2. Baseline Characteristics and Procedural Data, ‘Table 1’]                                                                                             |
| Index                  | 0.79 [Akrawi et al. 2025 (VERMONT), 3.3. Correlation and Diagnostic Performance]                    | 0.82 with one view [Akrawi et al. 2026 (VERMONT μQFR), 3.5. 2D‐μQFR Diagnostic Performance], 0.83 with two [Akrawi et al. 2026 (VERMONT μQFR), 3.6. 3D‐μQFR Correlation and Diagnostic Performance] |
| Pressure wire          | 0.81 [Akrawi et al. 2025 (VERMONT), 3.3. Correlation and Diagnostic Performance]                    | the same measurement                                                                                                                                                                                |

The diameters of the second program come from its analysis with two views, and its index of 0.83 belongs to them. For the analysis with one view, the paper reports no diameter.

The two programs differ by 0.4 mm in the narrowest diameter. This is more than twice the error that reversed the decision in §2. Yet their mean indices differ by only 0.04, or by 0.03 for the analysis with one view, and lie on both sides of the wire.

Our model shows what this requires. The mean values of the first program give an FFR of 0.79 if the flow is 3.8 mL/s. With the same flow, the wider lumen of the second program would give 0.91. To obtain 0.83 from it, the flow has to be 1.6 times as large. This factor is a result of our model and not a measured flow.

> **Calculation.** Mean values of both programs in our model: First program: 1.6 mm over 23 mm in an artery of 2.9 mm. An FFR of 0.79 needs a flow of 3.8 mL/s; Second program: 2.0 mm over 27 mm in an artery of 3.2 mm. At 3.8 mL/s, FFR = 0.91; For the reported 0.83 the flow has to be 6.2 mL/s, 1.6 times as large

The larger healthy diameter explains only a part of it. At the same speed of the blood, the flow increases with the area of the healthy artery, here by a factor of 1.2. The second paper reports a mean speed of 19 cm/s [Akrawi et al. 2026 (VERMONT μQFR), 3.2. Baseline Characteristics and Procedural Data, ‘Table 1’], without stating whether this is the value before or after the conversion to maximal flow. The flow of our model, 6.2 mL/s, would need about 77 cm/s. The papers therefore do not show which input compensates for the wider lumen. Besides the flow, there are at least three other possible reasons:

> **Calculation.** Speeds that belong to the flows of the second program: Area of an artery of 3.2 mm: 8.04 mm². Compared with 2.9 mm: (3.2 ÷ 2.9)² = 1.22; Speed at 6.2 mL/s: 6.22 ÷ 8.04 = 0.77 m/s; Flow at 19 cm/s: 0.19 × 8.04 = 1.5 mL/s

- **The law.** The second program uses a simulation of the flow and not our law.
- **The shape.** Our model gives the narrowest diameter to the whole length. The programs follow the diameter along the vessel, from its origin to the pressure sensor [Akrawi et al. 2026 (VERMONT μQFR), 2.2. Study Procedures].
- **The segment.** The same segments were intended for both programs, but small differences are possible [Akrawi et al. 2026 (VERMONT μQFR), 4.1. Limitations].

In addition, a calculation with mean values does not replace one for each narrowing. The authors themselves connect the difference of the diameters with the smaller number of manual corrections [Akrawi et al. 2026 (VERMONT μQFR), 4. Discussion] in the second program.

Two consequences follow for reconstruction.

- **Within one program**, the flow and the other steps stay the same, and the calculation of §2 applies. The narrowest diameter dominates the change of the result.
- **Between programs**, a diameter is part of a set of inputs that belong together. A more accurate lumen in place of the usual one could make the calculated FFR worse, unless the other inputs are adjusted as well.

**To remember.** Do not carry a diameter from one program into the pressure calculation of another. When you propose a better reconstruction for FFR, test the whole path from the lumen to the pressure ratio.

Inputs of the four indices

The table lists what the papers read state about each input. A gap means that they do not state it, and not that the program lacks it.

| Index       | Healthy diameter                                                                                    | Flow                                                                                            | Pressure                                                                                              |
|:------------|:----------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------|
| QFR (Medis) | fitted to healthy parts of the vessel [Westra et al. 2018 (FAVOR II Europe-Japan), QFR computation] | frame count of the contrast agent [Westra et al. 2018 (FAVOR II Europe-Japan), QFR computation] | not stated                                                                                            |
| μQFR        | steps at branches, Murray’s law                                                                     | frame count, converted to maximal flow                                                          | simulation of the flow [Akrawi et al. 2026 (VERMONT μQFR), 2.2. Study Procedures]                     |
| vFFR        | straight taper, no side branches                                                                    | from clinical data, adapted                                                                     | friction and separation of the flow [Masdjedi et al. 2020 (FAST vFFR), ¶28], measured aortic pressure |
| FFRangio    | not stated                                                                                          | not stated                                                                                      | not stated                                                                                            |

For FFRangio only the abstracts of two studies were available. The description of vFFR in one paper of VERMONT mentions a flow simulation [Akrawi et al. 2025 (VERMONT), 1. Introduction], whereas the paper on the method names the two physical losses of §2.

**To remember.** The published descriptions do not allow a calculation to be repeated from outside. Treat each index as a closed program that is known by its results.

## 4. Agreement with the pressure wire

**In short.** In the diagnostic studies read, calculated indices place about 80 to 93% of the narrowings on the same side of 0.80 as the wire. The single values differ by a standard deviation of 0.05 to 0.07. For true values between about 0.75 and 0.85, more than one in five calculated values fall on the wrong side in our model. In two studies, 71 and 87% of the narrowings in about this range were classified correctly.

Diagnostic studies report two kinds of result. The share of correct decisions depends on which narrowings were included, whereas the spread of the single differences describes the program itself. Both are needed.

### Share of correct decisions

A study can state how often the index and the wire fall on the same side of 0.80, the accuracy [Akrawi et al. 2026 (VERMONT μQFR), 3.5. 2D‐μQFR Diagnostic Performance]. In the same narrowings, it was 83% for vFFR and, for μQFR, 92% with one view and 90% with two [Akrawi et al. 2026 (VERMONT μQFR), 3.6. 3D‐μQFR Correlation and Diagnostic Performance], by the two papers of VERMONT. In FAVOR II Europe-Japan, with 272 patients and 317 vessels [Westra et al. 2018 (FAVOR II Europe-Japan), Results], it was 87% for QFR, against 66% for a diameter stenosis above 50% measured in 2D [Westra et al. 2018 (FAVOR II Europe-Japan), Diagnostic Performance of QFR and 2D‐QCA].

Such a share increases when a study contains many clear cases. A narrowing with an FFR of 0.55 is classified correctly even by an imprecise method. A share of 90% therefore says little about the narrowings for which a measurement is wanted, those near the threshold.

The comparison of the two programs in VERMONT has a further condition. vFFR was calculated during the examination, and μQFR later from the stored images [Akrawi et al. 2026 (VERMONT μQFR), 4.1. Limitations]. Both were operated by the investigators and not by an independent laboratory [Akrawi et al. 2026 (VERMONT μQFR), 4.1. Limitations]. These shares do not show which program is better in use.

**To remember.** Before you compare two accuracies, compare the distributions of the FFR in both studies. More mild and severe narrowings increase the accuracy without any improvement of the program.

### Spread of the single differences

Bland and Altman (1986) showed why a correlation is no measure of agreement: two methods can be closely correlated and still return different values. They proposed to study the differences themselves (Bland and Altman 1986 (abstract)). The mean of the differences and the range that contains 95% of them, the limits of agreement, are now the usual report.

| Study, against the wire                          | Index and setting              | Mean difference and standard deviation                                                                |
|:-------------------------------------------------|:-------------------------------|:------------------------------------------------------------------------------------------------------|
| FAVOR II Europe-Japan                            | QFR, during the examination    | 0.01 ± 0.06 [Westra et al. 2018 (FAVOR II Europe-Japan), Correlation and Agreement]                   |
| VERMONT                                          | vFFR, during the examination   | 0.02 ± 0.07 [Akrawi et al. 2025 (VERMONT), 3.3. Correlation and Diagnostic Performance]               |
| VERMONT, second paper                            | μQFR, one view, afterwards     | −0.01 ± 0.05 [Akrawi et al. 2026 (VERMONT μQFR), 3.5. 2D‐μQFR Diagnostic Performance]                 |
| FAST-FFR (abstract), 319 vessels of 301 patients | FFRangio, by operators on site | about ± 0.07, derived from the limits of −0.14 and 0.12 [Fearon et al. 2019 (FAST-FFR, abstract), ¶4] |

The value for FAST-FFR is derived from its limits of agreement. The mean differences are small, and the sign convention is not the same in all papers. The standard deviations are more important here. The four rows contain three groups of patients, different programs, and different settings. Their similar size is an observation, and no common value should be calculated from them.

> **Calculation.** From limits of agreement to a standard deviation: The limits enclose 95% of the differences, a width of 2 × 1.96 = 3.92 standard deviations; (0.12 + 0.14) ÷ 3.92 = 0.066

A mean difference near zero does not help a single patient. It says that errors in both directions cancel over the group.

**To remember.** Read the standard deviation of the differences first. Twice this number is roughly the distance by which a single calculated value can differ from the wire.

### A band without a decision

Suppose that a calculated value equals the true one plus a normally distributed error with a standard deviation of 0.06. For the example, with a true FFR of 0.76, the program returns a value above 0.80 in 25% of the cases. More than one in five values fall on the wrong side for all narrowings with a true FFR between 0.75 and 0.85. With a standard deviation of 0.07, the band extends from 0.74 to 0.86 (Figure 3).

> **Calculation.** Values with a wrong side in more than one of five cases: A normal error exceeds 0.84 standard deviations in one direction in 20% of the cases; 0.84 × 0.06 = 0.05: from 0.75 to 0.85; 0.84 × 0.07 = 0.06: from 0.74 to 0.86; True value 0.76, standard deviation 0.06: distance 0.04 ÷ 0.06 = 0.67 standard deviations, wrong in 25%

**Figure 3.** Near 0.80, a calculated value often falls on the wrong side, although the average error is small. *Try:* increase the standard deviation to 0.14, the value between two analyses of the same patients in FAVOR III Europe. *Simplified:* normally distributed errors without a mean difference. The wire is taken as the truth, although it has an error of its own.

The width of the band depends on our limit of one in five and on the assumption about the errors. Two studies allow a comparison with measured data. In FAVOR II Europe-Japan, 71% of the narrowings with an FFR between 0.75 and 0.84 [Westra et al. 2018 (FAVOR II Europe-Japan), Subgroup Analysis] were classified correctly, and 93 to 100% in the other ranges. In FAST-FFR it was 87% between 0.75 and 0.85 [Fearon et al. 2019 (FAST-FFR, abstract), ¶4]. If the true values were spread evenly from 0.75 to 0.85, our model would expect 66 and 64%. The first study lies close to the model and the second clearly above it. The model is therefore somewhat pessimistic, and the loss near the threshold differs between programs or between studies. In both studies the accuracy in this range is lower than overall.

> **Calculation.** Expected agreement between 0.75 and 0.85: Assumed: true values spread evenly from 0.75 to 0.85, normal errors without a mean difference; Standard deviation 0.06: right side in 66% of the cases; Standard deviation 0.066: 64%

This band is a range of the true FFR, which is unknown when a program is used alone. A second range refers to the calculated value. FAVOR II Europe-Japan determined two limits of QFR that together give a sensitivity and a specificity above 95% [Westra et al. 2018 (FAVOR II Europe-Japan), Hybrid Model Limits]. The limits were 0.77 and 0.87 [Westra et al. 2018 (FAVOR II Europe-Japan), Hybrid Model Limits], and 64% of the measurements [Westra et al. 2018 (FAVOR II Europe-Japan), Hybrid Model Limits] lay outside them. The two ranges answer different questions. The first states for which true values a program often errs, and the second for which calculated values the study would still have needed the wire. The second belongs to one program, and in this study its limits were applied to the same patients from whom they were derived.

A calculated value is thus least reliable where the decision is most difficult. The authors of VERMONT suggest that values of vFFR of 0.80 or less should be confirmed with the wire [Akrawi et al. 2025 (VERMONT), 4. Discussion]. This is their proposal and was not tested in their study.

**To remember.** Report a calculated FFR near 0.80 with its spread. Close to the threshold, a single value from the programs studied leaves the side open, and the width of this range has to be taken from a study of the same program.

### Two analyses of the same patients

An index depends on the person who marks the edges and selects the images. In VERMONT, 77% of the narrowings needed a manual correction for vFFR, and 32% for μQFR with one view [Akrawi et al. 2026 (VERMONT μQFR), 3.7. Time Efficacy and Contour Adjustment, ‘Table 2’]. Fewer corrections make a program less dependent on the operator. They do not show that its lumen is more accurate. Two readers can agree closely: for μQFR with one view, two blinded observers differed by 0.00 ± 0.03 [Akrawi et al. 2026 (VERMONT μQFR), 3.5. 2D‐μQFR Diagnostic Performance].

FAVOR II Europe-Japan compared the analysis during the examination with a second one in a core laboratory, a specialised group that did not treat the patients. The differences had a standard deviation of 0.07 [Westra et al. 2018 (FAVOR II Europe-Japan), Reproducibility], about as large as the difference from the wire.

The study REPEAT-QFR did the same for patients of the trial FAVOR III Europe (§6). For 1,191 vessels [Kristensen et al. 2026 (REPEAT-QFR, abstract), ¶5], both analyses agreed on the side of the threshold in 72% [Kristensen et al. 2026 (REPEAT-QFR, abstract), ¶5], and the limits of agreement were −0.26 and 0.29 [Kristensen et al. 2026 (REPEAT-QFR, abstract), ¶5]. This corresponds to a standard deviation of 0.14, twice that of the earlier study. In 92% of the analyses in the hospitals, the procedure had been followed at least acceptably [Kristensen et al. 2026 (REPEAT-QFR, abstract), ¶5]. Poor images and a poor analysis predicted a larger variability [Kristensen et al. 2026 (REPEAT-QFR, abstract), ¶5]. Only the abstract was available. It does not say whether both analyses used the same images or the same version of the program, so the difference cannot be assigned to the operator alone. The abstract contains no comparison with the wire.

> **Calculation.** Standard deviation between two readings: (0.29 + 0.26) ÷ 3.92 = 0.14

**To remember.** Ask who operated the program in a validation, and how often. A result of trained analysts describes the best case, and daily use can be less consistent.

#### Narrowings that were left out (research level)

A program can be judged only on the vessels it could analyse. VERMONT enrolled 225 narrowings and excluded 20: 10 because of overlap, 7 for technical reasons, 2 because of foreshortening, and 1 because of a tortuous course [Akrawi et al. 2025 (VERMONT), 3.1. Enrollment]. According to the second paper, the technical reasons include images less than 30 degrees apart [Akrawi et al. 2026 (VERMONT μQFR), 3.1. Enrollment]. More than half of the 20 cases are thus the geometrical problems of Lecture 1 §2. With one view, the second program could analyse 17 of the 20 [Akrawi et al. 2026 (VERMONT μQFR), 3.8. 2D‐μQFR Analysis of Excluded Lesions]. Its authors argue that a second view can add errors if it is a poor one [Akrawi et al. 2026 (VERMONT μQFR), 4. Discussion].

This sets a limit to the value of a second view. It adds information about the shape only if both views show the narrowing. The number of 17 vessels is too small for a comparison of the accuracy.

**To remember.** Look for the number of excluded vessels beside every accuracy. An exclusion because of overlap removes the cases for which a better reconstruction would be most useful.

Diagnostic studies in this lecture

All studies compare an index with a wire-based FFR of 0.80 or less. They differ in the patients, the program, the operator, and the time of the analysis, so the rows are no ranking. Two pairs share their patients: the two papers of VERMONT, and Tu et al. with FAVOR II China.

| Study                     | Index and setting                | Vessels (patients)                                        | Correct side of 0.80                                                                          |
|:--------------------------|:---------------------------------|:----------------------------------------------------------|:----------------------------------------------------------------------------------------------|
| FAVOR Pilot (abstract)    | QFR, core laboratories           | 84 (73) [Tu et al. 2016 (FAVOR Pilot, abstract), ¶4]      | 80, 86, and 87% for three choices of the flow                                                 |
| FAVOR II China (abstract) | QFR, during the examination      | 328 (308) [Xu et al. 2017 (FAVOR II China, abstract), ¶4] | 93% [Xu et al. 2017 (FAVOR II China, abstract), ¶4]                                           |
| FAVOR II Europe-Japan     | QFR, during the examination      | 317 (272)                                                 | 87%                                                                                           |
| Tu et al. 2021 (abstract) | μQFR, patients of FAVOR II China | 330 (306) [Tu et al. 2021 (μQFR, abstract), ¶4]           | 93% [Tu et al. 2021 (μQFR, abstract), ¶4]                                                     |
| FAST-FFR (abstract)       | FFRangio, operators on site      | 319 (301) [Fearon et al. 2019 (FAST-FFR, abstract), ¶4]   | 92% [Fearon et al. 2019 (FAST-FFR, abstract), ¶4]                                             |
| FAST                      | vFFR, afterwards, one hospital   | 100 patients [Masdjedi et al. 2020 (FAST vFFR), ¶3]       | not stated in the paper, area under the ROC curve 0.93 [Masdjedi et al. 2020 (FAST vFFR), ¶3] |
| VERMONT                   | vFFR, during the examination     | 205 of 225 enrolled                                       | 83% [Akrawi et al. 2025 (VERMONT), 3.3. Correlation and Diagnostic Performance]               |
| VERMONT, second paper     | μQFR, one view, afterwards       | the same 205                                              | 92%                                                                                           |

FFR can also be calculated from a CT scan. The study NXT did this in 254 patients [Nørgaard et al. 2014 (NXT, abstract), ¶4] and reports an area under the ROC curve of 0.90, against 0.81 for the narrowing seen in the CT images [Nørgaard et al. 2014 (NXT, abstract), ¶4]. The shape then comes from a volume and not from projections.

**To remember.** Count patients and not papers. Eight rows here describe six groups of patients.

## 5. Reading a non-inferiority trial

**In short.** A non-inferiority trial asks whether a new strategy is worse than the usual one by no more than a margin fixed in advance. The answer depends on the upper end of the confidence interval and not on the difference that was observed. The same data can succeed with one margin and fail with another.

Agreement with the wire is a means to an end. Whether patients fare as well when a program replaces the wire can be answered only by following them. The trials that do so ask an unusual question, and their results are easily misread without the method.

### The question and the margin

Most trials ask whether a new treatment is better. For a program that replaces the wire, equal results would be enough, since it saves the wire and the drug. No trial can prove exact equality, because a small difference always remains possible. A non-inferiority trial therefore asks a question that can be answered: is the new strategy worse by less than a stated amount? This amount is the *margin*. It is fixed before the trial and is a judgement on how much worse would still be acceptable.

What is counted is the *primary endpoint*. In the trials of this lecture it is a composite: a patient has an event if one of several things happens within a year, namely death, a heart attack (myocardial infarction), or a further treatment of a narrowed artery (*revascularisation*).

**To remember.** Look for the margin before the result. It states how many additional events the investigators were prepared to accept.

### A worked example

The following trial is invented. Two groups of 1,000 patients each are formed at random. In one group a program decides, in the other the wire. After one year, 75 patients of the first group have had an event, 7.5%, and 70 of the second, 7.0%. The margin is 3.5 percentage points.

1.  **Observed difference.** The program group has 0.5 points more events.
2.  **Uncertainty.** With other patients the difference would have been another one. The standard error of the difference is the square root of $p_1(1-p_1)/n_1 + p_2(1-p_2)/n_2$. Here $p_1$ and $p_2$ are the shares of patients with an event in the two groups, and $n_1$ and $n_2$ the numbers of patients. In the example it is 1.2 points.
3.  **Confidence interval.** The 95% interval extends 1.96 standard errors in both directions, from −1.8 to 2.8 points. [Calculation: Upper end of the interval in the invented trial: Difference: 7.5 − 7.0 = 0.5 points; Standard error: root of (0.075 × 0.925 ÷ 1000 + 0.070 × 0.930 ÷ 1000) = 1.16 points; Upper end: 0.5 + 1.96 × 1.16 = 2.8 points. Lower end: 0.5 − 2.3 = −1.8 points]
4.  **Comparison with the margin.** The upper end, 2.8 points, is smaller than 3.5. A difference as large as the margin is not compatible with the data at this level, and non-inferiority is shown.

With the same data and a margin of 2.5 points, the trial would have failed. With only 500 patients in each group and the same percentages, the upper end would be 3.7 points, and it would fail with a margin of 3.5 as well.

> **Calculation.** The same trial with 500 patients in each group: Standard error: 1.16 × root of 2 = 1.64 points; Upper end: 0.5 + 1.96 × 1.64 = 3.7 points

A failed trial does not show that the strategy is worse. It shows that a difference as large as the margin could not be excluded. Only if the whole interval lies above zero do the data speak for more events. In the reverse direction, success does not mean equality: the example is compatible with 2.8 additional events in 100 patients.

**To remember.** Compare the upper end of the interval with the margin, and state both numbers when you quote the result. The two observed percentages alone do not contain the answer.

Levels of confidence and other conditions

Non-inferiority concerns only one direction, so many papers give a one-sided bound. The upper end of a two-sided 95% interval is the same number as a one-sided 97.5% bound. The upper end of a two-sided 90% interval corresponds to a one-sided 95% bound, which is a less strict test. Two trials with the same margin but different levels are not equally strict.

Two further conditions matter more here than in a trial for superiority. If many patients do not receive the strategy to which they were assigned, both groups become more alike, and non-inferiority is easier to show. The same happens if few events occur, because a margin in points is then large compared with the rate. An international guideline for the reporting of trials has an extension for this type of trial [Piaggio et al. 2012 (abstract), ¶4].

**To remember.** Check the level of confidence and the rate of events together with the margin. A margin of 3 points is strict at a rate of 20% and generous at a rate of 4%.

## 6. Randomised trials

**In short.** Five large trials tested whether treatment can follow a calculated index. Compared with decisions by eye, QFR led to fewer events. Compared with the pressure wire, QFR failed to show non-inferiority in Europe, with more events than the wire, whereas FFRangio and vFFR succeeded in two trials of 2026. Compared with ultrasound inside the artery, the index succeeded by a tenth of a point. Each result belongs to its program, comparator, margin, and patients. All five are known to us from their abstracts only.

The five trials share a design: patients are assigned at random to two ways of deciding about a stent and are followed for one year. They differ in almost everything else, above all in the comparator, the strategy of the second group. For all five, only the abstracts were read. Details of the conduct, the analysis, and the single components of the endpoint are therefore missing here.

### The five trials

| Trial, index, comparator, patients                                                                                                                                                  | Endpoint after one year                                                                                                 | Margin                                                      | Result                                                                                                                                                                                  |
|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **FAVOR III China** 2021: QFR against the eye (Xu et al. 2021 (FAVOR III China, abstract)). 1,913 and 1,912 [Xu et al. 2021 (FAVOR III China, abstract), ¶4] patients               | death, heart attack, or revascular­isation because of ischaemia [Xu et al. 2021 (FAVOR III China, abstract), ¶4]         | none, test for superiority                                  | 5.8 against 8.8%, difference −3.0 (95% interval −4.7 to −1.4) [Xu et al. 2021 (FAVOR III China, abstract), ¶4]. **Fewer events**                                                        |
| **FAVOR III Europe** 2024: QFR against the wire (Andersen et al. 2024 (FAVOR III Europe, abstract)). 1,008 and 992 [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4] patients | death, heart attack, or unplanned revascular­isation [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]             | 3.4 [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4] | 6.7 against 4.2% [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4], difference 2.5 (90% interval 0.9 to 4.2) [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. **Not met** |
| **FLAVOUR II** 2025: QFR or μQFR against ultrasound (Hu et al. 2025 (FLAVOUR II, abstract)). 923 and 916 [Hu et al. 2025 (FLAVOUR II, abstract), ¶4] patients                       | death, heart attack, or revascular­isation [Hu et al. 2025 (FLAVOUR II, abstract), ¶4]                                   | 2.5 [Hu et al. 2025 (FLAVOUR II, abstract), ¶4]             | 6.3 against 6.0%, difference 0.2, upper bound 2.4 [Hu et al. 2025 (FLAVOUR II, abstract), ¶4]. **Met**                                                                                  |
| **ALL-RISE** 2026: FFRangio against the wire (Fearon et al. 2026 (ALL-RISE, abstract)). 965 and 965 [Fearon et al. 2026 (ALL-RISE, abstract), ¶4] patients                          | death, heart attack, or unplanned, clinically indicated revascular­isation [Fearon et al. 2026 (ALL-RISE, abstract), ¶4] | 3.5 [Fearon et al. 2026 (ALL-RISE, abstract), ¶4]           | 6.9 [Fearon et al. 2026 (ALL-RISE, abstract), ¶4] against 7.1%, difference −0.2, upper bound 2.1 [Fearon et al. 2026 (ALL-RISE, abstract), ¶4]. **Met**                                 |
| **FAST III** 2026: vFFR against the wire (Daemen et al. 2026 (FAST III, abstract)). 1,116 and 1,095 [Daemen et al. 2026 (FAST III, abstract), ¶4] patients                          | death, any heart attack, or any revascular­isation [Daemen et al. 2026 (FAST III, abstract), ¶4]                         | 3.0 [Daemen et al. 2026 (FAST III, abstract), ¶4]           | 7.5 against 7.5%, difference −0.02 (95% interval −2.25 to 2.21) [Daemen et al. 2026 (FAST III, abstract), ¶4]. **Met**                                                                  |

Percentages are the rates of patients with an event. Differences and margins are in percentage points, the index group minus the comparator. The rates are estimates that account for patients whose follow-up ended early (Kaplan-Meier), at least in the abstracts that name the method.

**Figure 4.** A trial succeeds if the upper end of its interval stays below its own margin. FAVOR III Europe is the only one of the four that exceeds it. *Try:* change the number of patients in the invented trial of §5 at the top. *Simplified:* the lower ends for FLAVOUR II and ALL-RISE are not in the abstracts and are left open. The interval of FAVOR III Europe is a 90% interval, and the others belong to the 95% level.

**To remember.** Quote a trial with five facts: the index, the comparator, the endpoint, the margin, and the upper end of the interval. Without the comparator, the results of the five trials seem to contradict each other.

### Against decisions by eye

FAVOR III China compared QFR with the usual practice in which the operator judges the narrowing on the images. Neither the patients nor those who assessed the events knew the group. The group with QFR had fewer events, and the abstract attributes this to fewer heart attacks and fewer repeated treatments because of ischaemia [Xu et al. 2021 (FAVOR III China, abstract), ¶4]. Fewer deaths are not reported there.

The result has the same direction as that of FAME for the wire (§1). It shows that a rule based on an index can be better than the eye. It does not show that the index is as good as the wire, because the wire was not used.

**To remember.** A gain over decisions by eye supports the use of a rule and leaves the accuracy of the index open. For the second question, look at the trials against the wire.

### Against the pressure wire

Three trials replaced the wire by an index, and one failed. In FAVOR III Europe, the upper end of the interval was 4.2 points and exceeded the margin of 3.4. The failure does not depend on the less strict level of 90%: with a 95% interval the upper end would be about 4.5. More than that, the whole interval lies above zero, and the hazard ratio, which compares the rates of events over time, was 1.63 with a 95% interval from 1.11 to 2.41 [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. The patients whose treatment followed QFR had more events. The authors conclude that the results do not support QFR where FFR is available [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4].

> **Calculation.** FAVOR III Europe at the stricter level: 67 of 1,008 = 6.65%, 41 of 992 = 4.13%, difference 2.5 points; Standard error: 1.01 points; Upper end of the two-sided 95% interval: 2.51 + 1.96 × 1.01 = 4.5 points. Simple proportions, without the correction for incomplete follow-up

The reason is unknown. The abstract of REPEAT-QFR names the program and its operation in the hospitals [Kristensen et al. 2026 (REPEAT-QFR, abstract), ¶2] as possible causes. Its finding of a modest agreement between two analyses (§4) makes the second plausible and does not prove it (Kristensen et al. 2026 (REPEAT-QFR, abstract)). QFR had reached an accuracy of 87 and 93% in two diagnostic studies (§4). The abstracts do not state whether the trial used the same version of the program. A good diagnostic study of an index was thus no guarantee of the clinical result.

ALL-RISE and FAST III succeeded with two other programs. In both, the rates of the two groups are nearly equal, and the upper ends of 2.1 and 2.2 points lie well below the margins. The comparison across the three trials is limited. They used different margins and endpoints. The rate in the wire group of FAVOR III Europe, 4.2%, was much lower than in the two others, 7.1 and 7.5%, whereas the rates of the index groups were similar in all three. Whether QFR did worse or the wire group did unusually well cannot be decided from the abstracts.

**To remember.** Treat the result for one index as evidence for this index alone. The success of FFRangio and vFFR does not repair the result of QFR, and the failure of QFR does not extend to them.

### Against ultrasound inside the artery

In FLAVOUR II, the second group was treated with intravascular ultrasound, a catheter that shows the wall and the lumen from inside. In both groups, the method served for the decision about a stent and also for its optimal placement [Hu et al. 2025 (FLAVOUR II, abstract), ¶4]. The index led to fewer treatments, in 69.5% of the vessels against 81.0% [Hu et al. 2025 (FLAVOUR II, abstract), ¶4].

The margin of 2.5 points was met by a tenth of a point. A calculation with the simple proportions gives a similar bound and shows how narrow this is: in this calculation, two more events among the 923 patients of the index group move it above the margin. With the published bound of 2.4, one event might be sufficient. Mortality was 1.8% in the index group and 1.3% in the ultrasound group [Hu et al. 2025 (FLAVOUR II, abstract), ¶4], and this difference is not significant, with an interval from −0.7 to 1.6 points [Hu et al. 2025 (FLAVOUR II, abstract), ¶4]. The trial was not designed to find a difference in mortality, and it does not exclude one.

> **Calculation.** Distance of FLAVOUR II from its margin: Simple proportions, 56 of 923 against 54 of 916: upper end 2.34 points (published: 2.4); With 57 events: 2.46 points. With 58 events: 2.57 points, above 2.5

**To remember.** When a trial meets its margin closely, say so. “Non-inferior” sounds like a clear result, and here it depends on very few events.

FLAVOUR II by type of narrowing

A later analysis of FLAVOUR II asked whether the index does worse in complicated narrowings. It includes 1,726 patients of the trial and counts, for each vessel, death from the heart, a heart attack from this vessel, or its repeated treatment (target vessel failure).

A score was formed from the severity, the length, a branching, a position at the origin of the vessel, and strong calcification. For vessels with a high score, the rate was 5.1% with the index and 1.9% with ultrasound [Yang et al. 2026 (FLAVOUR II by lesion characteristics), RESULTS], a significant difference [Yang et al. 2026 (FLAVOUR II by lesion characteristics), RESULTS]. For a low score it was 1.5 and 1.9%. This looks like a reason to prefer ultrasound in complicated narrowings. The test of exactly this question, whether the effect of the score differs between the two groups, was not significant (P = 0.312 [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Differential TVF Risk According to Lesion Risk in AngioFFR Versus IVUS-Guided Treatment G…]).

The authors nevertheless read the result as favourable to ultrasound in high-risk narrowings, and call it hypothesis-generating [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Conclusions]. They add further limits. The analysis was not planned in advance [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Limitations], the limit between high and low was derived from the same data, and the differences came mainly from repeated treatments [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Limitations]. One author is a co-founder of the maker of the program [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Disclosures].

**To remember.** A difference in one subgroup and none in the other is not yet a difference between the subgroups. Look for the test of the interaction.

### Transfer of the results

The trials admitted different patients. FAST III included narrowings of 30 to 80% [Daemen et al. 2026 (FAST III, abstract), ¶4], FAVOR III Europe 40 to 90% [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4], FAVOR III China 50 to 90% [Xu et al. 2021 (FAVOR III China, abstract), ¶4], and FLAVOUR II at least 50% [Hu et al. 2025 (FLAVOUR II, abstract), ¶4]. FAVOR III Europe examined narrowings that were not the cause of a recent heart attack [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. All five followed the patients for one year, so later differences are unknown.

Three of the five were paid for wholly or partly by the makers of the program tested: ALL-RISE by CathWorks [Fearon et al. 2026 (ALL-RISE, abstract), ¶4], FAST III by Pie Medical Imaging and Siemens Healthineers [Daemen et al. 2026 (FAST III, abstract), ¶4], and FAVOR III Europe by Medis and Aarhus University [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. The one that failed is among them. The abstracts of the two others name public sources, and for FLAVOUR II the maker provided the program without charge [Yang et al. 2026 (FLAVOUR II by lesion characteristics), Acknowledgments].

For the subject of this series, another limit is more important. All trials tested complete programs. None compared two reconstructions of the lumen with the same flow and the same law. They hence do not show whether a better shape would improve the outcome, and a new reconstruction method cannot borrow their results.

**To remember.** A trial supports the program in the version that was tested. If you replace the reconstruction inside it, the agreement with the wire has to be shown again, and the trial speaks no longer for the new version.

## 7. Evidence on patients in this series

**In short.** Evidence from patients exists for almost every step of this series. For the newer methods that recover a whole vessel tree from few or many views, most of it comes from arteries of the brain. For coronary arteries, the older programs were compared with catheter images in 103 patients and with the pressure wire in several studies. No learned or fitted coronary reconstruction in the papers read was compared with a true shape or a measured pressure in patients.

The trials of §6 tested complete programs. The methods of Lectures 4 to 8 stand at an earlier point, and the question is how far their evidence reaches. The two tables collect the studies read for the series in which a reconstruction, an alignment, or a calculated index was tested on patients, with the number of patients, the reference, and the quantity that was measured. The lecture named in each row describes the conditions.

### Coronary arteries

| Method (lecture)                                                                 | Patients                                                                     | Reference                                           | Result                                                                                                                                                                                                       |
|:---------------------------------------------------------------------------------|:-----------------------------------------------------------------------------|:----------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Calculated indices (§4)                                                          | six groups, 73 to 308 patients                                               | pressure wire                                       | FFR, standard deviation of the differences 0.05 to 0.07                                                                                                                                                      |
| Program with two views, Tu et al. 2012 (see Lecture 2 §5) (Tu et al. 2012)       | 74 [Tu et al. 2012, Study population]                                        | ultrasound or optical images from inside the artery | short diameter larger by 0.16 [Tu et al. 2012, Results] or 0.14 mm [Tu et al. 2012, Results], long diameter by 0.39 [Tu et al. 2012, Results] or 0.30 mm [Tu et al. 2012, Results] in the images from inside |
| Program for a rotating arm, Lee et al. 2012 (see Lecture 2 §5) (Lee et al. 2012) | 29 [Lee et al. 2012, Study population]                                       | ultrasound from inside                              | length 0.3 ± 1.1 mm [Lee et al. 2012, Vessel length measurement], diameter at the start of the segment −0.6 ± 0.5 mm [Lee et al. 2012, Vessel length measurement]                                            |
| 3DAngioNet, mesh of a single segment (see Lecture 4 §6) (Bransby et al. 2023)    | 414 [Bransby et al. 2023, Section 3.1 Dataset], 15% of the data for the test | a commercial program on the same images             | mean absolute error of the surface 0.35 mm, possibly without errors of the position [Bransby et al. 2023, Table 1]                                                                                           |
| DeepCA, trained network (see Lecture 4 §3) (Wang et al. 2024 (DeepCA))           | 8 [Wang et al. 2024 (DeepCA), Section 4.1 Datasets]                          | the images themselves                               | Dice of the projection 83% in the first view, and an overlap of 46% within 1 mm in the second, after an alignment [Wang et al. 2024 (DeepCA), Table 1]                                                       |
| Alignment, Park et al. 2022 (see Lecture 8 §6) (Park et al. 2022)                | 50 series of images [Park et al. 2022, 3.1. Dataset]                         | vessels drawn by experts                            | 0.87 mm in the image [Park et al. 2022, 5. Conclusions]                                                                                                                                                      |
| Alignment, Qi et al. 2025, preprint (see Lecture 8 §6) (Qi et al. 2025)          | 10 [Qi et al. 2025, Abstract] by the abstract, other numbers in the text     | vessels in the image                                | 2.7 mm in the image [Qi et al. 2025, V DISCUSSIONS AND CONCLUSIONS]                                                                                                                                          |

Tu et al. and Lee et al. together compared 103 patients with images from inside the artery. CAR-Net, the third alignment of Lecture 8 §6, is known to us from an abstract that does not state the number of patients. The signs in the rows of Tu et al. and Lee et al. are described in Lecture 2 §5.

> **Calculation.** Coronary patients compared with catheter images: 74 (Tu et al.) + 29 (Lee et al.) = 103

Four gaps are visible in the table.

- **The narrowest diameter.** Tu et al. measured at many positions along the vessel, and Lee et al. at the start of a segment. Neither reports the narrowest place of a narrowing. We know one comparison at small diameters, 0.72 to 1.03 mm, only from a citation, with a mean error of 0.29 mm [Solanki et al. 2021, Discussion] (see Lecture 2 §5).
- **An independent shape.** For the two learned methods, the reference came from the same images. For 3DAngioNet, the surfaces were also moved, rotated, and scaled to a common range [Bransby et al. 2023, Section 3.1 Dataset] before the training, so it is not clear whether the error contains the position (see Lecture 4 §6).
- **Space.** The errors of the alignments were measured in the image, where an error along the beam is nearly invisible (see Lecture 8 §3). One earlier comparison was made in space, between vessels from CT and from biplane images. We know it only from a table in Park et al., which gives an error of 1.41 mm for seven test subjects [Park et al. 2022, References] and does not say whether they were patients (see Lecture 8 §7).
- **Fields, kernels, and learned priors.** The coronary results of Lectures 5, 6, and 7 come from simulated images, with the exception of one run of a pig heart (see Lecture 6 §6).

**To remember.** For coronary arteries, accept a claim about the shape in patients only if its reference was obtained without the angiogram that was reconstructed. In the tables of this section, this holds for the catheter images and the pressure wire.

### Arteries of the brain

In the brain, the arteries hardly move, and the arm often turns around the head during one injection. A dense run of images then provides both the few views for a test and a reference from all views. This explains why the newer methods were tested there first.

| Method (lecture)                                                          | Patients                                                                                                                    | Reference                        | Result                                                                                                                                                                              |
|:--------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------|:---------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| TiAVox, field, preprint (see Lecture 5 §5) (Zhou et al. 2023)             | 8 [Zhou et al. 2023, Section 3.1 Data and experiment setting]                                                               | images from other directions     | similarity of images only, 30 views                                                                                                                                                 |
| VPAL, field (see Lecture 5 §5) (Liu et al. 2024a)                         | 30 from two hospitals [Liu et al. 2024a, Section 4.1 Experimental Settings, ‘4.1.1 Dataset’]                                | reconstruction by the scanner    | mean distance of the surfaces 1.3 mm in 15 of them [Liu et al. 2024a, Table 4] and 1.2 mm in the 15 others [Liu et al. 2024a, Table 5], 30 views                                    |
| 4DRGS, kernels (see Lecture 6 §6) (Liu et al. 2024c)                      | 15 [Liu et al. 2024c, Section 4.1 Experimental Settings]                                                                    | reconstruction by the scanner    | mean distance of the surfaces 1.7 ± 0.3 mm [Liu et al. 2024c, Table 2], 30 views                                                                                                    |
| TOGS, kernels (see Lecture 6 §6) (Zhang et al. 2024)                      | 8 [Zhang et al. 2024, V-B Datasets] and 12 [Zhang et al. 2024, V-F Discussion, ‘V-F 1 Analysis of the Method’s Robustness’] | images from other directions     | similarity of images only                                                                                                                                                           |
| Jehkul et al. 2026, kernels (see Lecture 6 §5) (Jehkul et al. 2026)       | 3 [Jehkul et al. 2026, Section 3 Experiments]                                                                               | none                             | pictures, two views together with a CT angiogram of the patient                                                                                                                     |
| X-Strata, trained network, preprint (see Lecture 7 §8) (Wen et al. 2026)  | 98 and 122 [Wen et al. 2026, Section 5.1 Cohort and input budgets]                                                          | 3D recording of the same session | overlap and median Chamfer distance of aneurysm surfaces, with two views 0.34 and 0.48 mm [Wen et al. 2026, Section 5.3 Comparisons by input budget, ‘Sac recovery’]                |
| xvr, alignment, preprint (see Lecture 8 §5) (Gopalakrishnan et al. 2025b) | 50 [Gopalakrishnan et al. 2025b, Scalability on large datasets]                                                             | points marked by hand            | median 1.2 mm in space [Gopalakrishnan et al. 2025b, Scalability on large datasets], aligned by the bones of the skull [Gopalakrishnan et al. 2025b, Scalability on large datasets] |

The numbers of patients cannot be added. TOGS uses the 8 patients of TiAVox, and VPAL and possibly 4DRGS took cases from the same hospital. All rows report results of the authors’ own method.

This evidence does not transfer directly to the heart. VPAL and 4DRGS used 30 views of still vessels, against two views of moving ones. X-Strata worked with one or two views, but it reconstructs aneurysms, which are bulges and not narrowings. The alignment by xvr used the skull, which is rigid and keeps its place relative to the vessels. The bones of the chest do not give the place of a beating heart. For VPAL and 4DRGS, the errors of 1.2 to 1.7 mm are also at least as large as the whole lumen of the example, 1.2 mm. The two quantities are different, since a mean distance over all surfaces includes errors of the position, but the comparison shows how far these methods are from the hundredths of a millimetre of §2.

**To remember.** When a method is presented for vessels in general, look for the organ, the number of views, and the movement in its test on patients. A result from the brain supports the use in the heart only after these three have been compared.

### The missing study

Two studies would close the largest gap. In the first, patients would have an angiogram with two or more views and an image from inside the artery at the same session. A reconstruction made without knowledge of the second would be compared with it at the narrowest place, narrowing by narrowing, with the mean difference, the spread, and the number of missed narrowings. In the second, the same reconstruction would enter one unchanged pressure calculation, beside the lumen of the existing program, and both would be compared with the wire. The second study would show whether a better shape improves the pressure ratio. We found neither among the papers read.

**To remember.** A study of a reconstruction for FFR has to change one thing at a time. If the lumen and the flow are both new, an improved agreement with the wire does not tell which of them caused it.

Joining the angiogram with other images of the artery

The angiogram shows the lumen from outside and nothing of the wall. Two other sources can supply what is missing. Neither replaces a comparison with the wire, and for both only abstracts were read.

**Images from inside.** Optical coherence tomography (OCT) records cross-sections while a catheter is pulled back. It shows the lumen in fine detail but not the course of the vessel in space, which the angiogram supplies. AutoFOX joins the two automatically. The difficulty is to find the place of each cross-section along the vessel, because of foreshortening and an uneven pullback [Li et al. 2025 (AutoFOX, abstract), ¶4]. The mean error along the vessel was 1.0 ± 0.8 mm [Li et al. 2025 (AutoFOX, abstract), ¶4], and the joined models were compared with CT of the same patients [Li et al. 2025 (AutoFOX, abstract), ¶4]. The abstract does not state the number of patients.

**CT.** A closed artery contains no contrast agent and is invisible in the angiogram. A trial with 400 patients [Hong et al. 2021 (CT-CTO, abstract), ¶4] examined whether a CT scan before the treatment helps to reopen arteries that have been closed for a long time (chronic total occlusion). It succeeded in 93.5% with the scan and in 84.0% without [Hong et al. 2021 (CT-CTO, abstract), ¶4]. The number of deaths from the heart did not differ. The abstract does not say whether the scan was aligned with the X-ray images, so the result supports the scan and not a particular alignment.

**To remember.** An added image source helps only at the right place. Ask for the error of the alignment along the vessel before trusting a joined model.

## 8. Open problems of the series

**In short.** Eight problems remain open, in the sense that no paper read for the series solves them. The most important one is a coronary reconstruction whose error at the narrowest place is known in patients. The others concern the pressure, the doubt about a single result, the movement of the heart, the depth, rare narrowings, and lumens that are not round.

Each problem below rests on a gap that one of the lectures has shown. The list is ours. For each problem, we name the observation that would answer it.

1.  **Narrowest diameter in patients.** No study in the papers read compares the narrowest diameter of real narrowings with an image from inside the artery, and one comparison at small diameters is known to us only from a citation (see Lecture 2 §5). Only one method for coronary trees reports an error at the narrowest place, 0.27 mm on invented vessels, and the paper is not consistent on whether this is a diameter or a radius (see Lecture 4 §7). *Needed:* the first study of §7.
2.  **A score that predicts the pressure.** Papers on reconstruction report overlap and distance. No paper read compares such scores by how well they predict an error of FFR (see Lecture 3 §10). *Needed:* several reconstructions of the same narrowings, one pressure law, and a ranking of the scores.
3.  **Lumen and flow together.** Two programs reached nearly the same mean FFR with diameters that differ by 0.4 mm (§3). The papers do not show which input compensates, and it is unknown whether a better lumen improves the result when the flow stays as it was. *Needed:* the second study of §7.
4.  **Doubt about a single result.** Repeated samples of a learned method show how much its results vary, and not whether the place was measured (see Lecture 7 §6). A spread that predicts the undecided band of §4 for one narrowing would show for which narrowings the calculated value is not sufficient. *Needed:* a predicted spread, checked against measured errors near 0.80.
5.  **Heart and breath between two views.** Two views are usually recorded one after the other. Matching the phase of the heartbeat does not remove the shift by the breath (see Lecture 2 §3). DeepCA learned to compensate for a movement between two views, but its shapes were tested on simulated trees that had been rotated and shifted as a whole [Wang et al. 2024 (DeepCA), Section 7.1 Projection Geometry]. On patients it was compared only with the images (see Lecture 4 §3). The fields and kernels with movement were tested with three or more views, on simulations or in one pig (see Lecture 5 §5 and Lecture 6 §6). What remains open is the error of the shape when the two views show a real heart that also changes its form. *Needed:* two routine views of a moving artery whose shape is known.
6.  **Depth in an alignment.** A CT volume can supply the shape that two views lack, but one view hardly determines its depth, and the coronary studies read in full report the errors on patients in the image only (see Lecture 8 §6). *Needed:* an error in space on patients, for example with a second view that was not used for the alignment.
7.  **Rare narrowings.** A learned prior prefers what was frequent in its training set (see Lecture 7 §7). A narrowing is a rare and local deviation. *Needed:* a test set with marked narrowings, and separate counts of those that were missed and those that were invented.
8.  **Lumens that are not round.** Two widths do not determine an area (see Lecture 1 §6), and §2 shows that the choice of the view can change FFR by more than 0.2. *Needed:* cross-sections from inside the artery beside the reconstructed ones, compared by area and not by diameter alone.

Problems 1, 3, and 6 need new data from patients. Problems 2, 5, 7, and 8 can be started with simulated images and printed models, whose true shape is known, although a result there would still have to be repeated in patients. Problem 4 needs both.

**To remember.** A useful next step in this field is a measurement and not another method. An independent reference for one narrowing in each of some dozens of patients would test all methods of this series at the place that matters.

## 9. Summary

**In short.** Near the threshold, an error of 0.15 mm in the narrowest diameter reverses the decision that follows from a calculated FFR. The flow has an effect of similar size, and programs differ in both. Agreement with the wire is close on average and uncertain for true values between about 0.75 and 0.85. Trials have tested complete programs, with different results, and no trial has tested a new reconstruction.

- **FFR** is the pressure behind a narrowing divided by that in the aorta, at maximal flow. The threshold of 0.80 is a convention supported by trials with the wire.
- **Main calculation.** Friction and the jet behind the narrowing decrease with about the fourth power of the diameter or more strongly. In the example, 0.15 mm too much raises FFR from 0.76 to 0.84 or 0.86, and 0.15 mm too little lowers it to 0.66 or 0.57. The values follow from our simplified law, with a flow set to give 0.76.
- **Flow and healthy diameter.** A flow that is 20% wrong changes FFR by 0.07 or 0.08 in our model. The healthy diameter matters mainly where the flow is calculated from it.
- **Between programs.** On the same 205 narrowings, two programs differ by 0.4 mm in the mean narrowest diameter and by 0.03 or 0.04 in the mean index. The diameter of one program can therefore not be used in the pressure calculation of another. Which input compensates is not known.
- **Agreement with the wire.** The standard deviation of single differences was 0.05 to 0.07. For true values between about 0.75 and 0.85, more than one in five calculated values fall on the wrong side in our model. In one study, a sensitivity and a specificity above 95% required two limits of QFR, 0.77 and 0.87, and the values between them would still have needed the wire.
- **Non-inferiority** compares the upper end of a confidence interval with a margin fixed in advance.
- **Trials, read as abstracts.** QFR led to fewer events than decisions by eye, and to more events than the wire in another trial, which did not meet its margin of 3.4 points. FFRangio and vFFR met their margins of 3.5 and 3.0 points against the wire. In FLAVOUR II, the index met its margin of 2.5 points against ultrasound with a bound of 2.4.
- **Patients.** Newer methods for whole vessel trees were tested in patients mostly on arteries of the brain. For coronary arteries, an error at the narrowest place in patients is missing.

**To remember.** Follow a reconstruction to the end of its use: from the diameter to the pressure, from the pressure to the wire, and from the wire to the course of patients. At each step, a good result of the previous one is necessary and not sufficient.

## 10. Check yourself

**1. Explain.** Within one program, the narrowest diameter dominates the calculated FFR. Two programs nevertheless reach nearly the same mean FFR with diameters that differ by 0.4 mm. Explain why both statements can be true.

Answer

Within one program, the healthy diameter, the flow, and the pressure law stay the same when the narrowest diameter changes. The loss of pressure then varies with about the fourth power of the diameter. A second program uses another healthy diameter, and its flow, its pressure law, and the marked segment can differ as well. In our model, the wider lumen would need a flow 1.6 times as large, but the papers do not show which input compensates. The diameters of two programs are therefore not interchangeable, although each program is sensitive to its own.

**2. Estimate.** The example is reconstructed with 1.05 mm in place of 1.2 mm. At the true diameter, friction and the jet each cost 12.0 mmHg. The speed of the blood is 2.06 m/s in the true narrowing and 0.33 m/s in the healthy artery, and the loss of the jet is proportional to the square of their difference. Calculate FFR for the same flow. Does the decision change?

Answer

The ratio of the diameters is 0.875, and its fourth power is 0.586. Friction increases to 12.0 ÷ 0.586 = 20.5 mmHg. The speed increases with the area to 2.06 ÷ 0.875² = 2.69 m/s, so the jet costs 12.0 × (2.36 ÷ 1.73)² = 22.3 mmHg. FFR is (100 − 20.5 − 22.3) ÷ 100 = 0.57. With unchanged small vessels it would be 0.66. The decision stays the same, because 0.76 was already below 0.80. For a narrowing with a true value of 0.84, the same error leads to 0.72 or 0.76 in our model, and the decision is reversed.

**3. Estimate.** In two invented studies, a program places 70% of the narrowings with a wire value between 0.75 and 0.85 on the correct side of 0.80, and 98% of all others. Study A contains 100 narrowings in this range and 100 others, study B 100 in this range and 300 others. Calculate the accuracy of the program in both studies. In which study is the program better?

Answer

Study A finds (70 + 98) ÷ 200 = 84%, and study B finds (70 + 294) ÷ 400 = 91%. The program is equally good in both, because its shares of correct decisions in the two ranges are the same. Study B only contains more clear cases. The accuracies of two studies can hence be compared only if the distribution of the wire values is known.

**4. Estimate.** In an invented trial with 800 patients in each group, 6.0% have an event in both groups. The margin is 3 percentage points. Is non-inferiority shown with a 95% interval? What if the margin were 2 points?

Answer

The standard error is the root of 2 × 0.06 × 0.94 ÷ 800, which is 1.19 points. The upper end of the interval is 0 + 1.96 × 1.19 = 2.3 points. It lies below 3, and non-inferiority is shown. With a margin of 2 points it would not be shown, although the observed rates are equal.

**5. Diagnose.** An invented report states: “Angiography-derived FFR was superior in one trial, inferior in a second, and non-inferior in a third. The evidence is contradictory.” Name what is missing.

Answer

The comparators and the programs are missing. In FAVOR III China, QFR was compared with decisions by eye. In FAVOR III Europe, it was compared with the pressure wire, a stronger comparator. ALL-RISE and FAST III compared other programs with the wire, and FLAVOUR II used ultrasound. An index can be better than the eye and worse than the wire without a contradiction. In addition, “inferior” is the reading of an interval above zero in a trial that was designed to test for non-inferiority.

**6. Diagnose.** An invented paper presents a method that reconstructs vessels in 40 patients with a mean surface error of 0.9 mm. It states that the method is ready for the calculation of FFR in coronary arteries. The patients had images of the brain, with 25 views each. List the steps that are missing.

Answer

The arteries hardly moved, and there were 25 views and not two. The measure averages over all surfaces, whereas FFR depends on the narrowest place, where an error of a few hundredths of a millimetre matters. No flow and no pressure were calculated, and there was no comparison with a wire. The method would first need an error of the narrowest diameter in coronary arteries, with two views and an independent reference.

**7. Decide.** You plan to replace the lumen in an existing program by your own reconstruction. The program has met its margin in a randomised trial. Which evidence do you need before you can claim that the new version is suitable for the same use?

Answer

The trial applies to the version that was tested. First, compare the narrowest diameter of both versions with images from inside the artery, with the mean difference, the spread, and the missed narrowings. Second, compare FFR from both versions with the wire in the same patients, with the flow unchanged, and report the result separately for narrowings with a wire value between 0.75 and 0.85. If the diameters of the new version differ systematically, the flow or another input may have to be adjusted, and the comparison has to be repeated on other patients. Whether a new outcome trial is needed depends on how large the differences are. Agreement with the old version on average is not sufficient, because errors in both directions cancel.

## 11. Limits of the evidence

**In short.** The main calculation rests on a simplified law and an invented narrowing, and its flow has no measurement beside it. The five main trials were read as abstracts. The programs are closed, so that the agreement between two of them with different diameters is not explained.

- **The calculation.** The law assumes a round and stiff tube, steady flow, and a sudden change of the diameter. The flow of 2.33 mL/s is chosen so that FFR is 0.76, and no measured flow supports it. The values 0.84 and 0.86 depend little on this choice, but the factor of 1.6 between the two programs in §3 is a result of the model alone. The speed that one of the papers reports does not confirm it.
- **The band around 0.80.** It assumes normal errors and takes the wire as the truth. The measured share of correct decisions was close to the model in one study and clearly higher in the other.
- **The trials.** All five were read as abstracts. The single components of the endpoints, the share of patients who received the assigned strategy, and the versions of the programs are not known to us.
- **The threshold.** The study of 1996 and the trial FAME were read as abstracts as well.
- **Selection.** The papers were collected for this series and not by a systematic search. Other trials and other indices exist. “We found none” refers to the papers read.
- **Interests.** Three trials were paid for wholly or partly by makers of the programs. FAVOR II Europe-Japan received the program from its maker without charge [Westra et al. 2018 (FAVOR II Europe-Japan), Sources of Funding], and the paper states that the maker had no part in the design or the report [Westra et al. 2018 (FAVOR II Europe-Japan), Sources of Funding]. The maker also trained the participating sites. In FLAVOUR II, too, the program was free of charge (§6). Several diagnostic studies come from groups that develop a program.

**To remember.** Use the calculation to judge the size of an effect, and the studies to judge a program. Neither replaces the other, and none of the numbers in this lecture is a recommendation for the treatment of a patient.

Table of evidence

| Result                                          | Kind of evidence                                                     | Cases                                            | Checked against                    |
|:------------------------------------------------|:---------------------------------------------------------------------|:-------------------------------------------------|:-----------------------------------|
| FFR after an error of the diameter (§2)         | our calculation                                                      | 1 invented narrowing                             | the older law with other constants |
| Older pressure laws, Lyras and Lee 2021         | flow simulation in idealised shapes, no patients                     | shapes with several degrees of narrowing         | detailed simulations               |
| Threshold of 0.75, Pijls et al. 1996 (abstract) | patients, one comparison                                             | 45                                               | tests for ischaemia                |
| FAME 2009 (abstract)                            | randomised trial, wire                                               | 1,005                                            | events after one year              |
| Two programs on the same narrowings, VERMONT    | patients, one hospital, first program prospective, second afterwards | 205 narrowings                                   | pressure wire                      |
| Diagnostic studies (§4)                         | patients, partly abstracts                                           | 73 to 308 patients                               | pressure wire                      |
| REPEAT-QFR (abstract)                           | patients of FAVOR III Europe                                         | 1,191 vessels                                    | second analysis, no wire           |
| Five trials (§6, abstracts)                     | randomised                                                           | 1,839 to 3,825 patients                          | events after one year              |
| FLAVOUR II by type of narrowing                 | later analysis, not planned                                          | 1,726 patients                                   | failure of the treated vessel      |
| Tables of §7                                    | see the lectures named there                                         | 3 to 414 patients, in part used for the training | see there                          |

## Further reading

- Westra et al. (2018), FAVOR II Europe-Japan: a complete diagnostic study, with the accuracy for each range of FFR (Westra et al. 2018 (FAVOR II Europe-Japan)).
- Akrawi et al. (2025 and 2026), VERMONT: two programs on the same narrowings (Akrawi et al. 2025 (VERMONT)) (Akrawi et al. 2026 (VERMONT μQFR)).
- Lyras and Lee (2021): the older pressure laws, their terms, and a comparison with flow simulations (Lyras and Lee 2021).
- Andersen et al. (2024), FAVOR III Europe, and Kristensen et al. (2026), REPEAT-QFR: a trial that did not meet its margin, and a look for the reasons (Andersen et al. 2024 (FAVOR III Europe, abstract)) (Kristensen et al. 2026 (REPEAT-QFR, abstract)).
- Bland and Altman (1986): the classical paper on the agreement of two methods (Bland and Altman 1986 (abstract)).

## References

- Akrawi et al. 2025 (VERMONT). VERMONT: Vessel Fractional Flow Reserve (vFFR) Assessment of Stenosis Severity: A Prospective Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC12679524/
- Akrawi et al. 2026 (VERMONT μQFR). VERMONT μQFR: Diagnostic Accuracy of Murray Law‐Based 2D‐μQFR Compared to 3D‐μQFR and vFFR. https://pmc.ncbi.nlm.nih.gov/articles/PMC13667326/
- Andersen et al. 2024 (FAVOR III Europe, abstract). Quantitative flow ratio versus fractional flow reserve for coronary revascularisation guidance (FAVOR III Europe): a multicentre, randomised, non-inferiority trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/39488224?resultType=core&format=json
- Araújo and Ribeiro 2026 (editorial, Portuguese). Modelos Geométricos na Bifurcação do Tronco da Coronária Esquerda: Precisão Matemática versus Complexidade Biológica. https://pmc.ncbi.nlm.nih.gov/articles/PMC13399164/
- Bland and Altman 1986 (abstract). Statistical methods for assessing agreement between two methods of clinical measurement. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/2868172?resultType=core&format=json
- Bransby et al. 2023. 3D Coronary Vessel Reconstruction from Bi-Plane Angiography using Graph Convolutional Networks. https://arxiv.org/abs/2302.14795
- Daemen et al. 2026 (FAST III, abstract). Angiography-Based Physiology to Guide Coronary Revascularization. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/41910382?resultType=core&format=json
- Fearon et al. 2019 (FAST-FFR, abstract). Accuracy of Fractional Flow Reserve Derived From Coronary Angiography. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/30586699?resultType=core&format=json
- Fearon et al. 2026 (ALL-RISE, abstract). Angiography-Derived Fractional Flow Reserve to Guide PCI. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/41910384?resultType=core&format=json
- Gopalakrishnan et al. 2025b. Rapid patient-specific neural networks for intraoperative X-ray to volume registration. https://arxiv.org/abs/2503.16309
- Hong et al. 2021 (CT-CTO, abstract). Effect of Coronary CTA on Chronic Total Occlusion Percutaneous Coronary Intervention: A Randomized Trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/34147439?resultType=core&format=json
- Hu et al. 2025 (FLAVOUR II, abstract). Angiography-derived fractional flow reserve versus intravascular ultrasound to guide percutaneous coronary intervention in patients with coronary artery disease (FLAVOUR II): a multicentre, randomised, non-inferiority trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/40174597?resultType=core&format=json
- Huo and Kassab 2012 (abstract). Intraspecific scaling laws of vascular trees. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/21676970?resultType=core&format=json
- Ionita et al. 2014. Effect of injection technique on temporal parametric imaging derived from digital subtraction angiography in patient specific phantoms. https://pmc.ncbi.nlm.nih.gov/articles/PMC4187403/
- Jehkul et al. 2026. 3D Cerebrovascular Shape Completion from Biplane Angiography and CTA Prior. https://papers.miccai.org/miccai-2026/paper/2705_paper.pdf
- Kristensen et al. 2026 (REPEAT-QFR, abstract). Repeatability and quality assessment of QFR in the FAVOR III Europe trial: the REPEAT-QFR study. https://doi.org/10.4244/eij-d-25-00668
- Lee et al. 2012. Assessment of three dimensional quantitative coronary analysis by using rotational angiography for measurement of vessel length and diameter. https://link.springer.com/article/10.1007/s10554-011-9993-0
- Li et al. 2025 (AutoFOX, abstract). AutoFOX: An automated cross-modal 3D fusion framework of coronary X-ray angiography and OCT. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/39700845?resultType=core&format=json
- Liu et al. 2024a. 3D Vessel Reconstruction from Sparse-View Dynamic DSA Images via Vessel Probability Guided Attenuation Learning. https://arxiv.org/abs/2405.10705
- Liu et al. 2024c. 4DRGS: 4D Radiative Gaussian Splatting for Efficient 3D Vessel Reconstruction from Sparse-View Dynamic DSA Images. https://arxiv.org/abs/2412.12919
- Lyras and Lee 2021. An improved reduced-order model for pressure drop across arterial stenoses. https://pmc.ncbi.nlm.nih.gov/articles/PMC8486142/
- Masdjedi et al. 2020 (FAST vFFR). Validation of a three-dimensional quantitative coronary angiography-based software to calculate fractional flow reserve: the FAST study. https://doi.org/10.4244/eij-d-19-00466
- Nørgaard et al. 2014 (NXT, abstract). Diagnostic performance of noninvasive fractional flow reserve derived from coronary computed tomography angiography in suspected coronary artery disease: the NXT trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/24486266?resultType=core&format=json
- Park et al. 2022. Deep Learning Segmentation in 2D X-ray Images and Non-Rigid Registration in Multi-Modality Images of Coronary Arteries. https://pmc.ncbi.nlm.nih.gov/articles/PMC9028428/
- Piaggio et al. 2012 (abstract). Reporting of noninferiority and equivalence randomized trials: extension of the CONSORT 2010 statement. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/23268518?resultType=core&format=json
- Pijls et al. 1996 (abstract). Measurement of fractional flow reserve to assess the functional severity of coronary-artery stenoses. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/8637515?resultType=core&format=json
- Qi et al. 2025. A Novel Coronary Artery Registration Method Based on Super-pixel Particle Swarm Optimization. https://arxiv.org/abs/2505.24351
- Solanki et al. 2021. The importance of three dimensional coronary artery reconstruction accuracy when computing virtual fractional flow reserve from invasive angiography. https://www.nature.com/articles/s41598-021-99065-7
- Tonino et al. 2009 (FAME, abstract). Fractional flow reserve versus angiography for guiding percutaneous coronary intervention. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/19144937?resultType=core&format=json
- Tu et al. 2012. In vivo comparison of arterial lumen dimensions assessed by co-registered three-dimensional (3D) quantitative coronary angiography, intravascular ultrasound and optical coherence tomography. https://pmc.ncbi.nlm.nih.gov/articles/PMC3463784/
- Tu et al. 2016 (FAVOR Pilot, abstract). Diagnostic Accuracy of Fast Computational Approaches to Derive Fractional Flow Reserve From Diagnostic Coronary Angiography: The International Multicenter FAVOR Pilot Study. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/27712739?resultType=core&format=json
- Tu et al. 2021 (μQFR, abstract). Diagnostic accuracy of quantitative flow ratio for assessment of coronary stenosis significance from a single angiographic view: A novel method based on bifurcation fractal law. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/33660921?resultType=core&format=json
- Wang et al. 2024 (DeepCA). DeepCA: Deep Learning-based 3D Coronary Artery Tree Reconstruction from Two 2D Non-simultaneous X-ray Angiography Projections. https://arxiv.org/abs/2407.14616
- Wen et al. 2026. X-Strata: Separating Aneurysms and Overlapping Vessels into Layers from 2D X-ray Angiography. https://arxiv.org/abs/2611.17743
- Westra et al. 2018 (FAVOR II Europe-Japan). Diagnostic Performance of In‐Procedure Angiography‐Derived Quantitative Flow Reserve Compared to Pressure‐Derived Fractional Flow Reserve: The FAVOR II Europe‐Japan Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC6064860/
- Xu et al. 2017 (FAVOR II China, abstract). Diagnostic Accuracy of Angiography-Based Quantitative Flow Ratio Measurements for Online Assessment of Coronary Stenosis. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/29101020?resultType=core&format=json
- Xu et al. 2021 (FAVOR III China, abstract). Angiographic quantitative flow ratio-guided coronary intervention (FAVOR III China): a multicentre, randomised, sham-controlled trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/34742368?resultType=core&format=json
- Yang et al. 2026 (FLAVOUR II by lesion characteristics). Angiography-Derived FFR Versus IVUS to Guide PCI According to Angiographic Lesion Characteristics. https://pmc.ncbi.nlm.nih.gov/articles/PMC13574350/
- Zhang et al. 2024. TOGS: Gaussian Splatting with Temporal Opacity Offset for Real-Time 4D DSA Rendering. https://arxiv.org/abs/2403.19586
- Zhou et al. 2023. TiAVox: Time-aware Attenuation Voxels for Sparse-view 4D DSA Reconstruction. https://arxiv.org/abs/2309.02318
