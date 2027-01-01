# Mechanics of the heart muscle

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm6-tissue-and-electrophysiology/ · Version 0.16 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Margara et al. 2021, Experimental data], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture describes how the pull of the heart’s muscle fibres becomes the pressure in a ventricle. It explains how the fibres are arranged, how stiff the resting muscle is, how contraction enters the equations, which tension a heartbeat needs, and how the motion acts back on the muscle. Lecture 1 §4 on the wall and Lecture 3 §4 on the heart are enough to follow this lecture. The electrical activation is the subject of Lecture 6. Medical words are explained where they appear. Nothing in the lecture is medical advice.*

## Introduction

Thin strips of muscle from the left ventricle of human hearts, held at a fixed length at body temperature and stimulated about once per second, pull with 14 to 23 kPa [Margara et al. 2021, Experimental data]. This is 14 to 23 mN for each square millimetre of their cross-section. The blood in a ventricle that ejects at 110 mmHg presses on the wall with 15 kPa. The two numbers have the same unit, but they do not describe the same thing. The first is a pull along a fibre, and the second is a push of the blood on a curved wall. This lecture connects them. It shows which pull a given pressure requires, compares it with the measured one, and finds that in a ventricle with the form of a sphere the measured pull is too small.

Three things are needed on the way: the direction of the fibres in the wall, the stiffness of the resting muscle, and a description of its active pull. Together they form the model of the heart wall that stands inside most simulations of the beating heart. Lecture 3 §4 described the ventricle by one number, its elastance, that rises and falls with each beat. Here we look at the muscle from which this number arises.

**Running example.** The adult of this series is made up, and the values come from different groups of people. The left ventricle holds 134 mL when it is full and 64 mL at the end of the ejection, as calculated in Lecture 3 §4. Its wall contains 140 mL of muscle, a value of our choice. For estimates by hand the ventricle is a sphere with a wall of even thickness.

> **Calculation.** Sphere of our adult: Full: inner radius (3 × 134 ÷ 4π)^(1/3) = 3.17 cm, outer radius with 274 mL 4.03 cm, wall 8.5 mm; Emptied: 2.48 cm, with 204 mL 3.65 cm, wall 11.7 mm

As a sphere, the full ventricle has an inner radius of 32 mm and a wall of 8.5 mm. The emptied one has 25 mm and 11.7 mm. The wall thickens because its muscle keeps its volume. A fibre in the middle of the wall is 15% longer in the full heart than in the emptied one. This stretch of 1.15 is used throughout the lecture.

> **Calculation.** Fibre in the middle of the wall: Half of the muscle, 70 mL, lies inside its layer; Volume inside this layer: 134 + 70 = 204 mL when full, 64 + 70 = 134 mL when emptied; Lengths go with the cube root of the volume: (204 ÷ 134)^(1/3) = 1.15

**Outline.** §1 describes how the direction of the fibres turns through the wall. §2 asks how stiff the resting muscle is and why two published sets of constants give answers that differ by a factor of more than 18. §3 adds the contraction, for which two descriptions are in use. §4 calculates the tension that a heartbeat needs and compares it with measured values. §5 places the muscle between the electrical activation and the motion of the wall, and asks which effects of the motion on the muscle a model must contain.

**To remember.** A pressure and a tension with the same number of kPa are not the same load. Between them stand the size of the chamber, the thickness of the wall, and the direction of the fibres.

## Background

**In short.** Stretch compares a length with the length of the unloaded muscle. Tension is the force of the fibres per area. A pressure of 1 kPa equals 7.5 mmHg. A twitch is one short contraction after a single stimulus, usually measured at a fixed length.

**Stretch.** The *stretch* $\lambda$ in a direction is the present length divided by the length in the unloaded tissue. A value of 1.15 means 15% longer. If the volume stays the same, a strip that becomes longer also becomes thinner. The deformation gradient $\mathbf F$ collects the changes of length and angle in all directions (M6 §1).

**Stress and tension.** *Stress* is force per area. Unless we say otherwise, the area is that of the deformed tissue, which is called the Cauchy stress. For the stress that contracting fibres add along their own direction we use the word *active tension* and the symbol $T_a$. Pressures of the heart are given in mmHg and stresses in kPa, and 1 kPa is 7.5 mmHg. One kPa is also one mN per mm², which is the unit used for muscle strips.

**Energy.** An elastic material gives back the work that was done on it. Its behaviour follows from one function, the strain energy $W$ for each unit of unloaded volume. The stress is the slope of this function (M6 §5).

**Parts of the ventricle.** The *base* is the end with the valves, and the *apex* is the opposite tip. The inner surface of the wall is the *endocardium*, and the outer one the *epicardium*. In diastole the muscle is relaxed and the chamber fills. In systole the muscle contracts and ejects.

**Twitch.** A *twitch* is a single contraction after one stimulus. If the ends of the muscle are held so that its length stays the same, the contraction is *isometric*. A muscle that shortens during the contraction develops less force.

**To remember.** Before using a stiffness or a tension from a paper, note two things: the length that counts as unloaded, and the area by which the force was divided. Both change the number.

## 1. Fibres in the wall

**In short.** The muscle fibres of the ventricle lie in the surface of the wall. From the inside to the outside their direction turns by about 120°. The turn distributes the pull between two directions, around the heart and along it. The direction cannot yet be measured routinely in a patient, so most models take it from a rule.

### The turn through the wall

The cells of the heart muscle are long and lie nearly parallel to their neighbours. The local fibre direction determines in which direction the cells contract, and which direction the electrical wave prefers [Brown et al. 2025, Section 3 Myocardial mesostructure]. It is described by an angle, measured in the surface of the wall from the direction around the heart. This direction is counted counter-clockwise, as seen from the base.

This angle is positive at the inner surface, where the fibres point towards the base, and negative at the outer one, where they point towards the apex [Brown et al. 2025, Section 3 Myocardial mesostructure]. In the free wall of the left ventricle, the part that does not border on the right one, the usual values are +60° and −60° [Brown et al. 2025, Section 3 Myocardial mesostructure]. In the middle of the wall the fibres therefore run around the heart. A review adds that these are nominal values, with large differences between studies, methods, and individuals [Brown et al. 2025, Section 3 Myocardial mesostructure]. The wall between the two ventricles and the walls of the atria are built in a more complicated way [Brown et al. 2025, Section 3 Myocardial mesostructure].

### Pull in two directions

A closed chamber under pressure is loaded in two directions: around its axis and along it. Fibres pull only along themselves. If all of them ran around the heart, nothing but the soft tissue between them would hold the ventricle together from base to apex.

The turn solves this. A fibre at an angle to the direction around the heart contributes to both directions, in proportion to the squared cosine and the squared sine of its angle. Averaged over angles from +60° to −60°, 71% of the pull acts around the heart and 29% along it, if every fibre carries the same tension. For comparison, a thin closed tube under pressure needs 67% and 33%, because the stress around it is twice the stress along it. A real ventricle is neither thin nor a tube, so the closeness of the two pairs does not prove an optimal design.

> **Calculation.** Share of the pull that acts around the heart: Average of the squared cosine of the angle, for angles that run evenly from +60° to −60°; ½ + sin 120° ÷ (4 × 1.047) = 0.71

**Figure 1.** **The turn shares the pull between two directions.** The sheets are layers of the wall, with the fibres of one layer in colour. The line gives the angle against depth. In the bar, the lower part is the share of the pull around the heart and the upper part the share along it. The dashed line marks what a thin closed tube needs. *Try:* set the angle at the inner surface to 0. All the pull then acts around the heart. *Simplified:* flat layers, an even turn, and the same tension in every fibre. Our calculation.

### Where a model takes the directions from

Images made with magnetic resonance can show fibre directions, but long acquisition times, limited resolution, and the motion of the heart still stand in the way of their use in patients [Brown et al. 2025, Section 3 Myocardial mesostructure]. Most models therefore use a *rule*: the user chooses the angles at the two surfaces, and a simple equation fills the wall between them.

A rule gives a smooth and regular pattern, and the result depends on the angles chosen. In one simulation study, quoted in the review, the plane of the valves moved by 14 mm in place of 1 mm when the angles were raised from 40° to 60° on both sides [Brown et al. 2025, Section 5.1 Mechanical interactions among structures of the heart]. Simulations with such smooth rules and with observed directions gave significantly different results [Brown et al. 2025, Section 3 Myocardial mesostructure]. The rules also rest mainly on healthy hearts [Brown et al. 2025, Section 3 Myocardial mesostructure].

The sign of the angle is a possible source of errors. Another paper describes the same turn with +60° at the outer and −60° at the inner surface [Africa et al. 2022, Cardiac fibers: physiology and modeling]. The text does not say whether the angle is counted the other way there, and the example settings in the same paper have the usual signs [Africa et al. 2022, Generating fibers, ‘Complete left ventricle’]. An angle taken from a paper is usable only together with the direction in which it is counted.

**To remember.** Treat the fibre directions as an input that was assumed, unless a paper says how they were measured. Repeat the simulation with angles 10° or 20° smaller before trusting a result that depends on motion along the axis of the heart.

## 2. The resting muscle

**In short.** Resting heart muscle is soft at small stretch and stiffens rapidly when its fibres are pulled. The usual law describes this with eight constants. Two published sets, one from cubes cut out of pig hearts and one from images of a living human heart, give 83 and 4.5 kPa at the same stretch of 15% by our calculation. The cubes were sheared and never pulled in this way. The two sets differ in species, in the kind of test, and in what counts as unloaded, so the difference has no single cause.

### Soft at first, then stiff

Resting muscle has to be soft enough to let the ventricle fill at a low pressure. It also has to prevent overstretching. Like the artery wall in Lecture 1 §4, it achieves both by stiffening with the stretch. Tests on tissue from animals and humans describe it as a material whose response is not proportional to the load, differs between directions, and depends on speed and on the history of loading [Brown et al. 2025, Section 4 Constitutive modeling].

The difference between directions has two causes. The fibres are stiffer along their length than across it. In addition, groups of fibres form thin sheets, which can slide past one another. A model that knows only the fibre direction treats all directions across it alike. The present consensus is that three directions have to be distinguished [Brown et al. 2025, Section 4 Constitutive modeling]: along the fibre, across it within the sheet, and perpendicular to the sheet. Such a material is called *orthotropic*.

### A law with eight constants

The law of Holzapfel and Ogden from 2009 is widely used. We hold only the abstract of this paper. It states that the law starts from the directions of fibres and sheets and was fitted to the existing, “somewhat limited” experimental data, among them tests in simple shear [Holzapfel and Ogden 2009 (abstract), ¶4]. The formula below follows later papers that use it. It adds four parts of the same shape: $$
\begin{aligned}
W ={}& \frac{a}{2b}\big(e^{\,b(I_1-3)}-1\big) && \text{soft tissue between the fibres} \\
&+ \frac{a_f}{2b_f}\big(e^{\,b_f(\lambda_f^2-1)^2}-1\big) && \text{fibres} \\
&+ \frac{a_s}{2b_s}\big(e^{\,b_s(\lambda_s^2-1)^2}-1\big) && \text{sheets} \\
&+ \frac{a_{fs}}{2b_{fs}}\big(e^{\,b_{fs}I_{8fs}^2}-1\big) && \text{shear between fibres and sheets.}
\end{aligned}
$$

Here $I_1$ is the sum of the squared stretches in three perpendicular directions. It equals 3 without deformation (M6 §1). $\lambda_f$ is the stretch along the fibre, and $\lambda_s$ the one across the fibre within the sheet. $I_{8fs}$ is zero as long as fibres and sheets stay perpendicular. The constants called $a$ set the stiffness in kPa, and the exponents called $b$ how quickly it grows [Brown et al. 2025, Section 4 Constitutive modeling]. Fibres and sheets count only when they are longer than unloaded [Brown et al. 2025, Section 4 Constitutive modeling], because a fibre that is pushed together carries no load in this model.

### One stretch, two answers

Take a strip whose fibres run along its length and pull it to $\lambda_f = 1.15$, while its sides are free. Sheets become shorter and nothing is sheared, so only the first two parts of the law remain. The stress along the strip is $$
\begin{aligned}
\sigma ={}& a\,e^{\,b(I_1-3)}\,\Big(\lambda_f^2-\frac1{\lambda_f}\Big) && \text{soft tissue} \\
&+ 2a_f\,\lambda_f^2\,(\lambda_f^2-1)\,e^{\,b_f(\lambda_f^2-1)^2} && \text{fibres,}
\end{aligned}
\qquad I_1 = \lambda_f^2 + \frac{2}{\lambda_f} .
$$

|                             | Cut cubes, pig                                  | Living heart, human                                              |
|:----------------------------|:------------------------------------------------|:-----------------------------------------------------------------|
| $a$ and $b$         | 0.059 kPa, 8.023 [Balaban et al. 2016, Table 4] | 0.1348 kPa, 3.243 [Gao et al. 2015, Section 3.1 Synthetic model] |
| $a_f$ and $b_f$         | 18.472 kPa, 16.026                              | 3.1762 kPa, 4.7435                                               |
| Soft tissue                 | 0.04 kPa                                        | 0.07 kPa                                                         |
| Fibres                      | 83.4 kPa                                        | 4.4 kPa                                                          |
| Stress at a stretch of 1.15 | 83 kPa                                          | 4.5 kPa                                                          |

Constants from two papers, stresses calculated by us. Species and test differ between the columns.

The first set gives 83 kPa and the second 4.5 kPa. In both the fibres carry at least 98% of the stress, and the two answers differ by a factor of 18.5. This factor itself depends on the stretch. It is 6 at a stretch of 1.05, 9 at 1.10, and 51 at 1.20, because the larger exponent takes over.

> **Calculation.** Stress with the first set, cut cubes: First measure: 1.15² + 2 ÷ 1.15 = 3.0616. Second measure less 1: 1.15² − 1 = 0.3225; Soft part: 0.059 × e^(8.023 × 0.0616) × (1.3225 − 0.8696) = 0.04 kPa; Fibres: 2 × 18.472 × 1.3225 × 0.3225 × e^(16.026 × 0.3225²) = 83.4 kPa

> **Calculation.** Stress with the second set, living heart: Soft part: 0.1348 × e^(3.243 × 0.0616) × (1.3225 − 0.8696) = 0.07 kPa; Fibres: 2 × 3.1762 × 1.3225 × 0.3225 × e^(4.7435 × 0.3225²) = 4.4 kPa

**Figure 2.** **The same law gives two groups of answers.** Stress against stretch along the fibre, with free sides. Ochre: constants fitted to cubes from pig hearts. Teal: constants fitted to images of living human hearts. Thin lines: further published fits of each kind. The scale of the stress is logarithmic, so each line of the grid means a factor of 10. *Try:* move the stretch from 1.05 to 1.20 and compare the factors. *Simplified:* elastic muscle of constant volume without active pull. A pull lies outside the shear tests to which the ochre lines were fitted. Our calculation.

### How the two sets were measured

**The first set comes from shear tests on excised tissue.** From each of six pig hearts, three cubes with sides of 3 mm were cut along the directions of fibres and sheets [Balaban et al. 2016, Section 2.5 Description of shearing experiments]. Two opposite faces were glued to plates, and one plate was moved sideways. Before the measurement the samples were deformed repeatedly until they softened no further [Balaban et al. 2016, Section 2.5 Description of shearing experiments]. The first fits used curves read off a published figure [Balaban et al. 2016, Section 1 Introduction]. In a later test with the measured data themselves, the misfit of the first set was larger than that of new fits, which the authors of this test had made to the same data. It was about five times as large [Balaban et al. 2016, Table 4] if the cube is assumed to shear evenly, as in the first fits, and about nine times [Balaban et al. 2016, Table 4] if the shear may differ within the cube. The temperature of the tests is not stated in the passages that we hold. The cubes were sheared and not pulled along their fibres. Our 83 kPa are therefore a prediction of the law outside its test. By our calculation, four other fits to the same series of tests give 75, 109, 127, and 1,229 kPa. The last one describes a sample with a different pattern of stiffness.

**The second set comes from one living person.** The heart of a healthy man of 28 years was imaged with magnetic resonance [Gao et al. 2015, Section 2.3 Study 2: Application to in vivo modelling]. The constants were changed until a simulated ventricle had the volume and the strains of the images at the end of filling. The pressure was not measured, and 8 mmHg were assumed [Gao et al. 2015, Section 2.3 Study 2: Application to in vivo modelling]. If the true pressure was higher, the muscle is stiffer: a fit of the same images with an assumed 16 mmHg gives 9.1 kPa in our test. The shape early in diastole, when the pressure is lowest [Gao et al. 2015, Section 2.3 Study 2: Application to in vivo modelling], counts as unloaded. With the constants of two further volunteers of the study we calculate 3.9 and 4.0 kPa at the same stretch of 1.15.

The second study began with constants from pig tissue, another of the fits to these cubes (75 kPa in our test), and this shows what such a difference means for a heart. With them the simulated ventricle held only 91 mL [Gao et al. 2015, Section 3.1 Synthetic model] at the end of filling, whereas 143 mL had been measured [Gao et al. 2015, Section 3.1 Synthetic model]. The authors call this starting set too stiff for human hearts [Gao et al. 2015, Section 3.2 In vivo estimation].

The species is not the only possible cause. In another study, excised human tissue sheared by 0.5 gave 6 to 7 kPa in the two shears that stretch the fibres, whereas laws fitted to living human hearts gave 1.2 to 1.8 kPa [Palit et al. 2018, Compare with the state-of-the-art]. Here both sides are human, and the gap is still a factor of 3 to 6. The second range was calculated with constants from two hearts and an assumed pressure of 10 mmHg. One of the two is the volunteer of our second set, so the two comparisons are not independent. The authors suspect the changed state of the tissue after its removal [Palit et al. 2018, Compare with the state-of-the-art].

### What a set of constants can be used for

A pull along the fibre says nothing about sheets and shear, because the last four constants do not appear in it. Even the first four are not determined. A larger exponent $b_f$ with a smaller constant $a_f$ passes through the same stress at 1.15 and gives twice the stress at 1.25. The authors of the second study expected from their tests that the eight constants cannot be determined unambiguously [Gao et al. 2015, Section 2.3.1 Sensitivity analysis]. The curve of stress against stretch is better determined than its constants. Seven further fits to the same heart, with other starting values or with added noise, gave different constants and similar curves [Gao et al. 2015, Section 3.2 In vivo estimation]. At a stretch of 1.15, all eight fits give 4.2 to 5.1 kPa by our calculation. All of them assume the same filling pressure of 8 mmHg, so this agreement does not include the error of the pressure. How stiffness and pressure are separated in a patient is explained in section 1 of the lecture “Heart muscle, valves, and the pumping heart” in the series on physics-informed learning. Lecture 11 treats the general question of which parameters data can determine.

> **Calculation.** Two pairs that one test cannot separate: Exponent 8 in place of 4.74, constant 2.26 in place of 3.18 kPa: both give 4.5 kPa at a stretch of 1.15; At 1.25: 25 and 50 kPa

What the law leaves out

The law is elastic, keeps the volume of the muscle constant, and starts from an unloaded shape without stress. None of this is exact.

- **Volume.** The muscle contains blood vessels that are squeezed in systole. A study in healthy people found that the volume of the muscle in systole was 87% or 79% of that in diastole, depending on the imaging method [Brown et al. 2025, Section 4.2 Compressibility]. An older measurement with magnetic resonance, for which the review names neither species nor number, had found less than 2% [Brown et al. 2025, Section 4.2 Compressibility] change. In one simulation, which rests on measurements in sheep, a wall of constant volume needed a much higher active stress to reproduce a measured pressure–volume loop [Brown et al. 2025, Section 4.2 Compressibility] than a wall whose volume may change. The size of the effect is not settled [Brown et al. 2025, Section 4.2 Compressibility].
- **Speed.** Muscle that is deformed quickly is stiffer. How much this matters during a heartbeat is debated [Brown et al. 2025, Section 4.1 Viscosity].
- **Unloaded shape.** Imaging shows neither the unloaded shape of a living heart nor the stress that remains in it without a load [Brown et al. 2025, Section 2 Anatomical model construction]. Every stretch in a living heart is counted from a shape that somebody chose.
- **Scar.** Tissue that replaces dead muscle has other constants and does not contract (treated in section 3 of the lecture on heart muscle in the series on physics-informed learning).

**A digit lost in copying.** One table lists an exponent $b$ of an earlier set as 0.810 [Balaban et al. 2016, Table 4]. A paper that uses what appears to be the same set prints 10.81 [Gao et al. 2015, Section 3.1 Synthetic model]. The first value is probably a misprint. We used 10.81 in the figure.

**To remember.** Look for the original table before entering a constant, and compare one calculated stress with a curve in the paper. A single lost digit passes unnoticed in a list of eight numbers.

**To remember.** Constants belong to their test. For a ventricle that fills, choose a set that was fitted to a filling heart, and state the pressure and the unloaded shape that were assumed with it. Do not combine constants of different sets.

## 3. The contracting muscle

**In short.** Contraction can be described as an additional pull along the fibres, or as a fibre whose unloaded length becomes shorter. Both can be adjusted to agree in every pull along the fibre. If the tissue is sheared, they disagree: in our example by 13% for one part of the shear stress and by 41% for the other. A test that only pulls along the fibre cannot decide between them.

### An additional pull or a shorter fibre

Muscle that is activated and held pulls on its supports. If it is not held, it shortens. A model can start from either observation.

- **Active stress.** The model adds an active stress to that of the resting tissue [Giantesio et al. 2017, 2. Hyperelastic activation]. The user supplies the active tension $T_a$, which acts along the present direction of the fibre.
- **Active strain.** The model splits the deformation into two steps [Giantesio et al. 2017, 2. Hyperelastic activation]. In the first step the unloaded fibre becomes shorter, which stores no energy [Ambrosi and Pezzuto 2011, Introduction]. In the second step the elastic tissue is stretched from this new length to its actual shape. The user supplies the *active shortening* $\zeta$, for example 0.3 for a fibre whose unloaded length has fallen by 30%.

In formulas, with $\mathbf f$ for the present fibre direction, $\boldsymbol\sigma_\text{rest}$ for the stress of the resting law, and $\mathbf F_a$ for the shortening: $$
\text{active stress:}\quad \boldsymbol\sigma = \boldsymbol\sigma_\text{rest}(\mathbf F) + T_a\,\mathbf f\otimes\mathbf f, \qquad\quad
\text{active strain:}\quad \boldsymbol\sigma = \boldsymbol\sigma_\text{rest}(\mathbf F\,\mathbf F_a^{-1}) .
$$ The product $\mathbf f\otimes\mathbf f$ stands for a pull in the direction $\mathbf f$ only. If a fibre is held at its unloaded length and $\zeta$ is 0.3, the second description stretches the elastic tissue to $1/0.7 = 1.43$ of its new length, and this stretch produces the tension.

### Equal along the fibre, different in shear

The two descriptions can be matched. Choose a shortening, calculate the stress for a pull along the fibre, and subtract the stress of the resting tissue. What remains is taken as the active tension. By construction, both now give the same stress for every pull along the fibre.

A study then sheared this matched material, so that the fibres tilt and stretch (Giantesio et al. 2017). The resting law was simpler than that of §2, and its constants were an example [Giantesio et al. 2017, 4. A quantitative example], not a fit to a heart. We repeated the calculation for a shear of 0.3 and a shortening of 0.3. The shear stress has two parts, given here per area of the unloaded tissue.

| Part of the shear stress                           | At rest  | Active stress | Active strain | Difference |
|:---------------------------------------------------|:---------|:--------------|:--------------|:-----------|
| Across the fibres, on planes perpendicular to them | 15.4 kPa | 43.7 kPa      | 38.2 kPa      | 13%        |
| Along the fibres, on planes parallel to them       | 15.5 kPa | 15.5 kPa      | 9.1 kPa       | 41%        |

Our calculation with the constants of the study, a shear of 0.3, a shortening of 0.3, and no stress in the third direction.

The second row shows the reason. An additional pull along the fibre does not change how the tissue between the fibres resists the shear. A shorter fibre does, because at constant volume it is also thicker, so the soft tissue starts from another shape. The authors conclude that the two differ in shear although both fit the data of a pull [Giantesio et al. 2017, Abstract], and that tests with a pull alone are not enough to choose between them [Giantesio et al. 2017, Abstract]. The numbers depend on the measure and on the kind of shear. Per area of the deformed tissue the two parts are equal, and only the 13% remain. If instead planes parallel to the fibres slide along them, the stress is 14.4 kPa with the active stress and 7.6 kPa with the active strain, a difference of 47%. How large the effect is in a beating ventricle does not follow from this example.

### Which description is chosen

|                         | Active stress                                                                                   | Active strain                                                                                   |
|:------------------------|:------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------|
| What has to be supplied | tension $T_a$                                                                                 | shortening $\zeta$                                                                              |
| Link to experiments     | direct: a muscle strip shows a tension                                                          | indirect: the tension follows from the resting law                                              |
| Freedom                 | any dependence on time, length, and speed                                                       | little once the resting law is fixed [Ambrosi and Pezzuto 2011, Final remarks]                  |
| Risk                    | a stable resting law can lose its stability [Giantesio et al. 2017, 2. Hyperelastic activation] | stability is inherited from the resting law [Giantesio et al. 2017, 2. Hyperelastic activation] |

The two descriptions according to Giantesio et al. (2017) and Ambrosi and Pezzuto (2011). The second and third rows hold for a shortening that does not depend on the stretch.

The rest of this lecture uses the active stress, because measured tensions can be entered directly. Its weak point is the shear, and a model that predicts twisting or shear strain should be examined there.

Fibres are not perfectly parallel. Their spread probably explains a part of the tension across the main fibre direction [Brown et al. 2025, Section 4.3 Fiber Dispersion], and several studies add a second active stress for it [Brown et al. 2025, Section 4.3 Fiber Dispersion].

Formulas for the shear stress

The resting law of the example uses $I_1$, a second measure $I_2 = \tfrac12\big(I_1^2 - \operatorname{tr}\mathbf C^2\big)$ with $\mathbf C = \mathbf F^\top\mathbf F$, and the fibre stretch: $$
W = c_1(I_1-3) + c_2(I_2-3) + c_3(\lambda_f-1)^2, \qquad c_1 = 4,\; c_2 = 20,\; c_3 = 40 \text{ kPa} .
$$ For a shear $\kappa$ that tilts the fibres, the fibre stretch is $\lambda = \sqrt{1+\kappa^2}$. With $P_a(\lambda)$ for the matched active tension per unloaded area, $P_{nf}$ for the first row of the table and $P_{fn}$ for the second, one finds $$
\begin{aligned}
\text{active stress:}\quad & P_{nf} = 2\kappa\,\Big[c_1 + c_2 + c_3\Big(1-\frac1\lambda\Big)\Big] + \frac{\kappa}{\lambda}\,P_a(\lambda), \\
\text{active strain:}\quad & P_{nf} = 2\kappa\,\Big[\frac{c_1}{(1-\zeta)^2} + \frac{c_2}{1-\zeta} + \frac{c_3}{1-\zeta}\Big(\frac{1}{1-\zeta}-\frac1\lambda\Big)\Big], \\[4pt]
\text{active stress:}\quad & P_{fn} = 2\kappa\,\big[c_1 + c_2(1+\kappa^2)\big], \\
\text{active strain:}\quad & P_{fn} = 2\kappa\,\Big[c_1(1-\zeta) + c_2\Big((1-\zeta)^2 + \frac{\kappa^2}{1-\zeta}\Big)\Big] .
\end{aligned}
$$ $P_{fn}$ depends on what happens in the third direction. The study leaves this direction free of stress [Giantesio et al. 2017, 4. A quantitative example].

**To remember.** Compare models of contraction in a deformation to which they were not fitted. Agreement in the fitted one was built in.

Two measures of the same tension

A tension can refer to the area of the deformed muscle, as $T_a$ does in this lecture. Many programs use the second Piola–Kirchhoff stress instead, written $S_a$ here, which refers to the unloaded shape. For muscle of constant volume, $T_a = \lambda_f^2\,S_a$.

A set of test problems for heart mechanics prescribes 60 kPa in the second measure [Land et al. 2015, Problem 3: inflation and active contraction of a ventricle]. If the fibre has shortened to 0.85 of its unloaded length, this is a tension of 43 kPa in the first.

> **Calculation.** One tension in two measures: Fibre shortened to 0.85 of its unloaded length, constant volume; 60 × 0.85² = 43 kPa per area of the deformed muscle, 28% less

**To remember.** A maximal tension without the name of its measure is incomplete. In shortened muscle the difference reaches a quarter and more.

Stability of the equations

If the active stress falls when the fibre is stretched, the total stress can fall as well. The equations may then have no equilibrium, and no numerical method can repair this [Ambrosi and Pezzuto 2011, Section 4.1 Examples from the literature]. An active stress along the fibres is safe if its value in the second measure of the previous box increases with the stretch [Ambrosi and Pezzuto 2011, Section 4.1 Examples from the literature]. This condition is sufficient. If it fails, the stiffness of the resting tissue can still keep the sum stable.

**To remember.** If a simulation of the contraction stops without converging, examine how the active stress depends on the stretch before refining the mesh. A finer mesh does not restore a lost equilibrium.

**To remember.** A paper that validates its model of contraction with a pull along the fibre has not tested its shear. Ask for a comparison of twisting or shear strain if the conclusions depend on them.

## 4. The tension that a heartbeat needs

**In short.** In a sphere, the pressure equals the fibre tension times the logarithm of outer over inner radius. Our adult needs 38 kPa at 110 mmHg in the emptied ventricle, 45 kPa at 80 mmHg in the full one, and at most 56 kPa in between, by our calculation. Strips of human heart muscle at a fixed length give 14 to 30 kPa in a single twitch, which corresponds to 40 to 88 mmHg in our emptied sphere (also our calculation). The highest value comes from the right ventricle at about two beats per second. The models examined here close the gap between the needed and the measured tension with a maximal tension that was set and not measured.

### Pressure from fibre tension

The calculation needs three steps. The ventricle is a sphere, all fibres lie in the surface of their layer and run evenly in all directions, and all carry the same tension $T_a$. The stress of the resting tissue is neglected.

**First, the pull in one direction.** A fibre at the angle $\varphi$ to a chosen direction contributes the share $\cos^2\varphi$ of its tension. One cosine is the part of its force in this direction. The other appears because a slanted fibre spreads its force over a larger area of the cut. Averaged over all angles the share is one half. The layer therefore pulls with $T_a/2$ in every direction of its surface, and with nothing across the wall.

**Second, one thin layer.** Cut a layer with radius $r$ and thickness $\mathrm dr$ into two halves. The cut surface is a ring with the area $2\pi r\,\mathrm dr$, on which the fibres pull with $T_a/2$. The pressure is higher inside the layer than outside by an amount $\mathrm dp$, and this difference pushes the halves apart on the circular area $\pi r^2$. Both forces have to be equal: $$
\mathrm dp\cdot \pi r^2 = \frac{T_a}{2}\cdot 2\pi r\,\mathrm dr
\qquad\Longrightarrow\qquad
\mathrm dp = T_a\,\frac{\mathrm dr}{r} .
$$

**Third, all layers.** The wall is a stack of such layers from the inner radius $r_i$ to the outer radius $r_o$, and their contributions add up: $$
p = T_a\,\ln\frac{r_o}{r_i} .
$$

Only the ratio of the two radii matters. A layer near the inside contributes more than one of equal thickness near the outside, because its radius is smaller. The formula also shows what limits a large ventricle: with the same muscle and a wider chamber, the logarithm is smaller and each fibre has to pull harder for the same pressure.

**Running example.** At the end of the ejection the chamber of our adult holds 64 mL. The outer radius is 1.47 times the inner one, and the logarithm is 0.386. A pressure of 110 mmHg is 14.7 kPa. The fibres need 14.7 ÷ 0.386 = 38 kPa. At the beginning of the ejection the chamber is full and its wall is thinner. The logarithm is only 0.238, and 80 mmHg already require 45 kPa. Both pressures are round values. In the loop of Lecture 3 §4 the lowest pressure in the arteries is 72 mmHg, and the valve closes at 104 mmHg, which gives 40 and 36 kPa.

> **Calculation.** Tension that the pressure needs: Emptied: 110 mmHg = 14.7 kPa, ln(3.65 ÷ 2.48) = 0.386, 14.7 ÷ 0.386 = 38 kPa; Full: 80 mmHg = 10.7 kPa, ln(4.03 ÷ 3.17) = 0.238, 10.7 ÷ 0.238 = 45 kPa

In our adult the fibres therefore have to pull harder at the beginning of the ejection than at its end, although the pressure is lower at the beginning. This holds as long as the pressure at the end is less than 1.62 times the pressure at the beginning. The largest tension is needed in between, when the pressure has risen and the chamber is still wide: in the loop of Lecture 3 it is 56 kPa, at 111 mmHg and 115 mL (our calculation).

### Tension of isolated strips and cells

The following tensions were measured in human tissue at 37 °C, at a fixed length. The first three rows come from three experiments, which we know through a paper that collected them for a model of the cell (Margara et al. 2021). The strips were stretched before the test because muscle pulls hardest at one particular length.

| Preparation                                                               | Condition                                                                                              | Tension                                                                                              | Pressure in the emptied sphere |
|:--------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------|:-------------------------------|
| Thin natural strands (trabeculae), left ventricle, hearts without failure | twitch, once per second, at the length of the largest tension                                          | 13.7 ± 1.8 kPa [Margara et al. 2021, Experimental data]                                              | 40 mmHg                        |
| Strips cut from the left ventricle during bypass surgery                  | twitch, 1.2 per second, at the length of the largest tension                                           | 22.8 ± 1.4 kPa [Margara et al. 2021, Experimental data]                                              | 66 mmHg                        |
| Trabeculae, right ventricle, donor heart                                  | twitch, once in 2 seconds and about twice per second, somewhat below the length of the largest tension | 16.7 ± 1.6 and 30.3 ± 4.6 kPa [Margara et al. 2021, Experimental data]                               | 48 and 88 mmHg                 |
| Five single cells, left ventricle, frozen donor hearts                    | membrane made permeable, held at full activation by calcium, value for the resting length              | 40.5 ± 14.9 kPa [Land et al. 2017, Section 3.3 Steady-state force-pCa and length-dependent response] | not a twitch                   |

Measured tensions, and our calculation of the pressure. In the first three rows ± is the standard error of the mean, which says how well the mean is known. In the last one it is the standard deviation, which says how much the single cells differ.

At the rate of our adult, 1.2 beats per second, the strips reach 66 mmHg where 110 mmHg are needed. Even the largest value, obtained at a fast rate in the right ventricle, stays below. At the end of the ejection, when the need is smallest, the needed tension is 1.3 to 2.8 times the measured ones. At its largest, 56 kPa, it is about two to four times as high.

> **Calculation.** Pressure that a measured tension reaches: Pressure = tension × 0.386 × 7.5 mmHg per kPa, emptied heart; 13.7 kPa: 40 mmHg; 16.7 kPa: 48 mmHg; 22.8 kPa: 66 mmHg; 30.3 kPa: 88 mmHg

The cells seem to do better, with 40.5 kPa on average. This is not the tension of a heartbeat. The membrane of these cells was dissolved [Land et al. 2017, Section 2.2 Cell preparation], so that calcium could be supplied from outside until all of the contractile proteins were switched on. In the model of the same authors a twitch reaches between one third and one half of the maximal tension [Land et al. 2017, Section 3.2.2 Crossbridge model]. For 40.5 kPa this would be 14 to 20 kPa, about as much as the strips. Cells and strips do not contradict each other. Both are too weak for our sphere.

> **Calculation.** Single beat of the cells: One third to one half of 40.5 kPa; 13.5 to 20.2 kPa

**Figure 3.** **The tension that a ventricle needs lies above what strips give.** The ring is a cut through the sphere of our adult, with the thickness of the wall to scale. Beside or below it, tensions are compared. The vertical line is the tension that the chosen pressure needs, the dots are the four twitch tensions of the table, and the open mark is the twitch of the model of an intact cell. *Try:* start at 64 mL and 110 mmHg, and increase the volume to 134 mL at the same pressure. The line moves from 38 to 62 kPa. *Simplified:* a sphere with 140 mL of muscle, fibres in all directions of the surface, the same tension everywhere, no stress of the resting tissue. Our calculation.

### The maximal tension in models

The study with the five cells shows how a model of a heart is made strong enough. Its authors built a model from the measurements and then changed several constants for intact muscle and for the whole heart, among them the sensitivity to calcium (Land et al. 2017). Three of the changes concern the size and the speed of the pull.

1.  **The maximal tension.** It was set to 120 kPa. The data on twitches did not determine this value. It was chosen to agree with the force that the contraction of the whole organ requires in earlier work and in recent data of others [Land et al. 2017, C.2 Isometric twitch]. This is about three times the value measured in the cells, whose membrane had been dissolved.
2.  **The first rate of the motor proteins.** The molecules that pull attach, turn, and detach. One rate of this cycle was raised threefold to fit twitches of intact muscle [Land et al. 2017, Section 3.5 Isometric twitch response in intact muscle].
3.  **The second rate.** The twitches could not determine it [Land et al. 2017, Section 3.5 Isometric twitch response in intact muscle]. The authors chose a factor of 7 because the ejection fraction of their simulated hearts, with the shapes of three patients, rose steeply up to about this value [Land et al. 2017, Section 3.6.1 Whole organ simulations].

With the original rates, the simulated hearts ejected only 20 to 25% of their volume [Land et al. 2017, Section 3.6.1 Whole organ simulations]. The final cell model has a twitch of 51 kPa [Land et al. 2017, Section 3.5 Isometric twitch response in intact muscle], which reaches 148 mmHg in our sphere when it is emptied and 91 mmHg when it is full, as long as the fibres do not shorten.

> **Calculation.** Pressure with the tension of the model: 51 × 0.386 × 7.5 = 148 mmHg in the emptied heart; 51 × 0.238 × 7.5 = 91 mmHg in the full one

This is enough at both ends of the ejection. In its middle, at 115 mL, the sphere would reach 101 mmHg where the loop of Lecture 3 has 111 mmHg (calculated with the unrounded volume of the loop).

Setting the maximal tension in this way is reasonable for a model that is to pump. It also has a consequence for the reading of results. The ejection fraction, the share of the volume that is ejected, helped to choose the constants. A normal ejection fraction is then an input and not a prediction. Other models also set their maximal tension: 85 kPa in a sphere used together with measurements in the operating theatre [Coupling data measured in operating theatre with patient-spe, Section 9.3.1.5 Contractility estimation], and 50 kPa in a reduced model of the left heart [Hirschvogel et al. 2024, Table 6]. The three numbers are not defined in the same way and should not be compared directly.

### Reasons for the difference

A difference between 23 and 38 kPa can come from the experiment or from the simplifications of the estimate. The sources that we hold do not decide this. The shape alone explains little of it. A closed tube with the same volumes and fibres that turn from +60° to −60° needs 36 kPa to carry the load around its axis. Along the axis these fibres hold only about two thirds of the load, and the soft tissue has to carry the rest. With ±65° they hold both, and the tube needs 38 kPa, as the sphere does. An ellipsoid twice as long as wide, with a wall of even thickness, needs at least 35 kPa, whatever the direction of its fibres, if only the fibres carry load (our calculations). The volume of the muscle, which we chose, matters more: 100 mL in place of 140 mL give 47 kPa, and 180 mL give 33 kPa.

| What the comparison ignores                                                                              | Effect                                                                                                                                                                                                                                                  |
|:---------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Fibres shorten during the ejection, and a shortening fibre pulls less                                    | the gap is larger than it appears                                                                                                                                                                                                                       |
| At the end of the ejection the fibres are short, whereas the strips were measured near their best length | the gap is larger than it appears                                                                                                                                                                                                                       |
| Preparations may be damaged by freezing, thawing, and cutting, or yield at the glued ends                | the living muscle may be stronger than measured                                                                                                                                                                                                         |
| The cross-section of a cell or strip is difficult to measure                                             | the tension may be too high or too low                                                                                                                                                                                                                  |
| A real ventricle is elongated, and its fibres turn as in §1                                              | small: less than a tenth for the two shapes calculated above                                                                                                                                                                                            |
| The muscle may also pull across its main fibre direction (§3)                                            | depends on the direction: if this pull were 40% of the tension, a value that we assumed, the 38 kPa at the end of the ejection would become 27 kPa if it acts in the surface of the wall only, and 63 kPa if it acts in all directions across the fibre |
| The stress of the resting tissue is neglected                                                            | the gap is slightly smaller at the beginning of the ejection, where this stress carries about 8 of the 80 mmHg if 75 mL count as unloaded, and unchanged at the end                                                                                     |
| The tension differs from layer to layer and is not reached everywhere at the same moment                 | some fibres have to pull harder than the average                                                                                                                                                                                                        |

Simplifications of the estimate and uncertainties of the measurements, with the direction in which they act as far as it is known. Our summary.

For their cells the authors themselves name compliance of the glue [Land et al. 2017, Section 4 Discussion] and subtle damage from freezing and thawing [Land et al. 2017, Section 4 Discussion] as possible causes of the slow contraction, and errors in the measured cell area [Land et al. 2017, Section 3.3 Steady-state force-pCa and length-dependent response] as a possible cause of the differences between cells.

The pressure of the resting sphere

The sphere also gives a rough check of the two sets of constants from §2. If the emptied heart counts as unloaded, the middle layer of the full heart is stretched to 1.15. With the 4.5 kPa of the second set the resting sphere holds a pressure of 8 mmHg, and with the 83 kPa of the first set 149 mmHg. No ventricle fills against such a pressure. The good agreement of the 8 mmHg should not be overrated, because this set was fitted to an assumed pressure of 8 mmHg. In addition, the inner layers are stretched more than the middle one. If each layer has its own stretch, the second set gives 19 mmHg and the first one about 2,900 mmHg. The result also depends on the volume that counts as unloaded: with 75 mL in place of 64, the second set gives 8 mmHg again (see section 1 of the lecture on the pumping heart in the series on physics-informed learning).

> **Calculation.** Pressure of the resting, full sphere: Tension of the middle layer at a stretch of 1.15, all fibres alike: 4.5 × 0.238 × 7.5 = 8 mmHg; With the first set: 83.5 × 0.238 × 7.5 = 149 mmHg; Every layer with its own stretch, 1.10 outside to 1.28 inside, second set: 19 mmHg

**To remember.** Whenever a simulated heart pumps normally, look for the maximal tension and for its origin. If it was adjusted until the heart pumped, the normal stroke volume confirms the adjustment and nothing else. A test needs a quantity that was not used for it.

## 5. From voltage to motion and back

**In short.** The electrical wave releases calcium in each cell, and calcium switches the pull on. The motion acts back on the pull at once: a longer fibre pulls harder, and a fibre that shortens quickly pulls less. A model that calculates the pressure from the tension of its fibres needs both if it is to predict volumes and flows after a change of filling or load. The motion also acts on the voltage. For the pressures and volumes of a healthy heart at a steady rate, this effect can be left out at first.

### From voltage to force

An electrical wave passes through the muscle and changes the voltage across the membrane of each cell (see Lecture 6). In response, the calcium concentration in the cell rises [Land et al. 2017, Section 3.2 Active tension model]. Calcium allows the motor proteins to attach, and the fibre develops tension.

Models describe these steps with different detail. A detailed cell model calculates the calcium, and a model of the contraction takes it as its main input [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction]. A simpler model uses only the time at which the wave arrives, and starts there a law that describes the pull without its causes [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction]. In the simplest case this law is a prescribed curve of tension over time. Such a curve is sufficient for the order in which the parts of a healthy heart contract. It cannot show the effect of a drug on calcium or of a beat that comes too early, because the curve was fixed in advance.

The tension enters the balance of forces in the wall as in §3. For each moment the shape of the ventricle is the one in which the stress of the resting tissue, the active stress, and the pressure of the blood are in equilibrium. What surrounds the heart takes part as well. In one simulation of a whole heart, support by the sac around it, the pericardium, limited the motion of the outer surface and lowered the systolic pressure and the ejection fraction [Brown et al. 2025, Section 5.2 Mechanical boundary conditions, ‘Pericardial BCs’]. Lecture 8 §3 discusses these surroundings, and Lecture 10 §4 the mesh and the time step of the electrical part.

### Length and speed act on the pull

**Length.** A stretched fibre pulls harder, which is the origin of the Frank–Starling mechanism [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction]: a heart that is filled more ejects more. In single heart cells the active force grew linearly with the stretch up to 1.3 times the original length [Ambrosi and Pezzuto 2011, Section 3 Physiological facts]. This paper reports it from another study and does not name the species.

The formula of §4 shows why this is necessary. For the same pressure, the full ventricle of our adult needs 1.62 times the tension of the emptied one. The fibres in the middle of its wall are 15% longer. If tension did not depend on length, a fuller heart would reach a lower pressure. In Lecture 3 §4 a fuller chamber at the same moment of the beat has a higher pressure, which is the meaning of an elastance. The tension must therefore rise with the length by more than the factor that the geometry takes away. Elastance is not a property of the fibre alone. It combines the length dependence of the fibres with the size and the thickness of the chamber.

> **Calculation.** Same pressure, full against emptied: Tension = pressure ÷ logarithm, so the ratio is 0.386 ÷ 0.238 = 1.62

**Speed.** A fibre that shortens quickly pulls less than one that is held. In a simulation of a whole heart the calculated flow through the outlet valves was at first too high. The authors then made the pull more sensitive to the speed, by reducing two characteristic speeds of the muscle to one quarter [Zingaro et al. 2023b, Section 4.2 Calibration of the RDQ20 active contraction model to achieve physiological fl…]. With this change and a slower development of the force, volumes, pressures, and flows all lay in the normal range [Zingaro et al. 2023b, Section 4.2 Calibration of the RDQ20 active contraction model to achieve physiological fl…]. Their explanation is that regions which shorten rapidly lose force, so the shortening becomes more even in space and time [Zingaro et al. 2023b, Section 4.2 Calibration of the RDQ20 active contraction model to achieve physiological fl…]. This is one simulated heart, adjusted to normal values. It shows that the effect is large enough to matter, not how large it is in a person.

### Back to the voltage

The deformation also changes the electrical side. It alters the conductivity of the tissue and opens channels in the membrane that react to stretch [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction], and these effects are considered important in diseased hearts [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction]. Length can act without such channels as well. In one model of a human heart muscle cell, held at 80 to 95% of its best length [Balakina-Vikulova et al. 2020, Simulation of steady-state isometric twitches: model validation], the electrical signal lasted between 230 and 290 ms, depending on the length [Balakina-Vikulova et al. 2020, Simulation of steady-state isometric twitches: model validation].

Many studies calculate the electrical part first and pass it on to the mechanics, without a way back [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction]. This is called *one-way coupling*.

| The motion changes                                                            | Consequence                                                   | When a model needs it                                                                                                                                                             |
|:------------------------------------------------------------------------------|:--------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| the length of the fibres, and with it the pull                                | a fuller heart ejects more                                    | in a model built from fibres, whenever volumes or pressures are predicted for another filling or load                                                                             |
| the speed of shortening, and with it the pull                                 | the ejection becomes slower and more even                     | in a model built from fibres, if the flow through the valves is predicted (shown in one simulated heart)                                                                          |
| conductivity, channels, and the binding of calcium, and with them the voltage | other duration of the electrical signal, perhaps other rhythm | for disturbed rhythm, scar, or stretched hearts. It can wait for the pressures and volumes of a healthy heart at a steady rate, but not for the duration of the electrical signal |

Three ways in which the motion acts back. The last column is our conclusion from the sources of this section, not a tested rule. A model built from fibres calculates the pressure from their tension, whereas the elastance of Lecture 3 §4 contains the effect of the length already.

**To remember.** One-way coupling concerns the voltage only. Length and speed belong to the law of the pull itself. A simulation that prescribes the tension as a fixed curve in time omits both, and its answer to a changed filling or a changed load is then not reliable.

## 6. Summary

**In short.** Fibres turn through the wall and share their pull between two directions. The resting muscle stiffens rapidly with stretch, and its constants depend on the test from which they come. Contraction enters as an additional tension along the fibres. By our estimate with a sphere, a ventricle needs more tension than strips of human muscle develop in a twitch, and the models examined here supply the difference with a chosen maximum. Length and speed of the fibres act on their pull and belong in a model built from fibres that predicts pressures and volumes for another filling or load.

- **Fibres.** The usual angles are +60° at the inner and −60° at the outer surface of the left free wall. They are nominal values, which differ between studies and individuals, and a rule fills the wall between them. With an even turn, 71% of the pull acts around the heart and 29% along it (our calculation).
- **Resting muscle.** Two published sets of constants give 83 and 4.5 kPa at a stretch of 1.15 (our calculation). The first was fitted to shear tests on cubes from pig hearts, the second to images of one healthy volunteer with an assumed pressure of 8 mmHg. With another set fitted to the pig cubes, a simulated human ventricle filled to 91 mL in place of the measured 143 mL.
- **Contracting muscle.** Active stress and active strain can be matched for a pull along the fibre. In a shear they differed by 13% and 41% in our example, whose constants were not fitted to a heart.
- **Tension.** In a sphere, pressure is tension times $\ln(r_o/r_i)$. Our adult needs 38 kPa at 110 mmHg emptied, 45 kPa at 80 mmHg full, and at most 56 kPa in between, at 111 mmHg in the loop of Lecture 3 (our calculation). Twitches of human strips at 37 °C and fixed length gave 14 to 30 kPa. The highest value comes from the right ventricle at about two beats per second. One cell model for whole-heart simulations uses a maximum of 120 kPa. It was set to agree with the force that a whole heart needs, and cells of the same study gave 40.5 kPa at full activation.
- **Feedback.** Longer fibres pull harder, and fast ones pull less. For the pressures and volumes of a healthy heart at a steady rate, the effect on the voltage can wait, which is our conclusion and not a tested rule.

|                                   | Sphere with one tension                                                                                             | Wall in three dimensions with fibres                                                                                                  |
|:----------------------------------|:--------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------|
| **What does it calculate?**       | Pressure from tension, or tension from pressure, for a given volume                                                 | Shape, strain, and stress at every place and moment                                                                                   |
| **What does it leave out?**       | Shape, direction of the fibres, differences between regions                                                         | Depends on the version: often the stress without load, viscosity, and the effect of the motion on the voltage                         |
| **Which data does it need?**      | Volume of muscle and chamber, and one pressure or tension                                                           | Shape from images, angles of the fibres, constants of the resting law, tension over time, pressure of the blood, support from outside |
| **When is a simpler one enough?** | If only the pressure over the volume counts, in a heart whose muscle does not change: the elastance of Lecture 3 §4 | If only the average size of the tension counts, in a wall of roughly even thickness: the sphere                                       |

The four questions of the series for the two models of this lecture.

## 7. Open questions

- **Why is isolated muscle weaker than the heart appears to be?** The preparations, the measurement of their area, and a pull across the fibres may contribute. The shape of the ventricle explains little by our estimate. Without a tension measured in the wall of a living heart, the shares cannot be separated.
- **What are the constants of resting human muscle?** Excised tissue and living hearts give different answers. In a living heart neither the unloaded shape nor, as a rule, the pressure is known.
- **Which description of the contraction is right in shear?** A test on active heart muscle that is sheared could decide. We found none in the papers read for this lecture.
- **How much do the fibre directions of a patient matter?** Smooth rules and observed directions give different simulations. How much this changes a quantity used in the clinic, such as the ejected volume, is not answered in the papers that we read.

## 8. Check yourself

**Explain**

1.  Why would a ventricle whose fibres all run around it be a poor pump, even if the fibres were strong?
2.  The wall of the ventricle becomes thicker during the ejection. Which effect does this have on the tension that a given pressure needs, and which on the tension that the fibres can develop?

**Estimate**

3.  A ventricle has become wide: it holds 250 mL, and its wall still contains 140 mL of muscle. Which tension do the fibres need for 110 mmHg? Use $\ln(r_o/r_i) = \tfrac13\ln(1 + V_\text{muscle}/V_\text{chamber})$, and compare with the ventricle of our adult at the same pressure, once full (62 kPa) and once emptied (38 kPa).
4.  A strip gives 20 kPa. Which pressure would it reach in the emptied ventricle of our adult?

**Diagnose**

5.  A simulated ventricle, started from a shape imaged early in diastole, fills only to 90 mL, although the images show 140 mL at the end of filling. The constants come from a table. What do you suspect?
6.  Two groups use a maximal tension of 60 kPa and the same geometry. One heart pumps clearly less than the other. Name one harmless explanation that has nothing to do with the muscle.
7.  A paper reports that its model “reproduces a normal ejection fraction” and takes this as proof that the cell model is right. What do you look for?

**Decide**

8.  You want to predict how the ejected volume changes if the ventricle is filled more. A colleague suggests to prescribe one measured curve of tension over time in every element. What do you answer?

**Research**

9.  Design an experiment that shows whether active stress or active strain describes heart muscle better.

Answers

1.  Fibres pull only along themselves. Around the heart they would carry the load, but along its axis only the soft tissue between them would hold the wall. The ventricle would lengthen under pressure in place of becoming shorter (§1).
2.  At the same volume of muscle the chamber is smaller and the wall thicker, so the ratio of the radii rises, and each fibre needs less tension for the same pressure. The fibres are also shorter at that moment, and shorter fibres can pull less. The first effect relieves the fibres, and the second weakens them (§4, §5).
3.  $\tfrac13\ln(1 + 140/250) = 0.148$. A pressure of 110 mmHg is 14.7 kPa, so the tension is 14.7 ÷ 0.148 = 99 kPa. This is 1.6 times the tension of our full ventricle and 2.6 times that of the emptied one. If the 250 mL are the volume at the end of filling, only the first comparison shows the effect of the widening. The formula for the logarithm follows from the volumes of the two spheres, because radii go with the cube root of the volume (§4).
4.  20 × 0.386 × 7.5 = 58 mmHg (§4).
5.  Constants that are too stiff for a living heart, for example from excised animal tissue. With such constants the simulated ventricle of §2 held 91 mL in place of 143 mL. A filling pressure that was entered too low would look much the same, so both have to be examined (§2).
6.  The two groups may use different measures of the tension. If the 60 kPa refer to the unloaded shape, a fibre shortened to 0.85 of its unloaded length pulls with only 43 kPa per area of the deformed muscle, and one stretched to 1.15 with 79 kPa. Which of the two hearts pumps less therefore depends on the shape that counts as unloaded (§3, box).
7.  Whether the maximal tension or a rate was adjusted until the ejection fraction was normal. If so, the agreement was built in. A test needs a quantity that was not used, such as the strain in a region of the wall or the response to another filling (§4).
8.  The prescribed curve does not depend on the length of the fibres. A fuller heart then has the same tension and, with its larger radius, reaches a lower pressure at the beginning of the ejection. The model leaves out the main cause of the effect that is asked for. If its ejected volume rises nevertheless, this does not show the response of the muscle to its length. The tension has to depend at least on the stretch, and better also on the speed of shortening (§5).
9.  One possibility: hold thin samples of living heart muscle at body temperature and measure the active tension for pulls along the fibre. Fit both descriptions to these data so that they agree. Then shear the same samples, at rest and while activated, along and across the fibres, and compare the additional shear stress with the two predictions. The shear in which plates parallel to the fibres slide along them is the most informative, because the active stress leaves the force on these plates unchanged and the active strain lowers it. A pull across the fibres, with their length held, would be a further test. Two difficulties have to be controlled: the stress in the third direction has to be known, and the spread of the fibre directions produces shear stress of its own (§3).

## 9. Limits of the evidence

**In short.** The measured tensions come from human samples whose number we mostly do not know, and most of them reach us through a second paper. The constants of the resting muscle come from published curves of shear tests on pig hearts and from three volunteers. The comparisons between them are our own calculations with a made-up ventricle.

- **The ventricle.** Its volumes come from the model of Lecture 3, and 140 mL of muscle are our choice. A sphere with even tension gives the size of the tension and not its distribution.
- **The measured tensions.** We read them in a table of a later paper and not in the original reports. The definition of the cross-section in these experiments is not stated there. For the right ventricle the table gives two different values for the fast rate, 2 and 2.5 per second.
- **The constants.** The first set is quoted from a later paper. The law itself is described after papers that use it, because only the abstract of the original was available to us.
- **The comparison at a stretch of 1.15.** It applies the first set outside its kind of test. The factor of 18.5 describes two sets of constants, and no difference between pigs and humans.
- **The example in shear.** Its constants were chosen by the authors to show an effect. The percentages do not apply to a heart.
- **The simulations.** The effects of the pericardium and of the speed of shortening come from single simulated hearts. For the fibre angles the review does not say how many hearts were simulated.

Table of evidence

The table lists the main published results on which the lecture rests, with the kind of evidence. Further published numbers stand in the text with their sources.

| Result                                                | Source                                                | Kind of evidence                                                 | Cases                                                                |
|:------------------------------------------------------|:------------------------------------------------------|:-----------------------------------------------------------------|:---------------------------------------------------------------------|
| Angles of +60° to −60°                                | Brown et al. 2025                                     | review, nominal values                                           | not stated                                                           |
| Valve plane moves 14 in place of 1 mm                 | Brown et al. 2025, quoting another study              | simulation                                                       | not stated in the review                                             |
| First set of constants                                | Balaban et al. 2016, quoting Holzapfel and Ogden 2009 | fit to curves read off one figure, shear tests on excised tissue | 6 pig hearts in the experiments, number behind the figure not stated |
| Second set of constants                               | Gao et al. 2015                                       | fit to images, pressure assumed                                  | 1 healthy volunteer, and 2 more                                      |
| 6 to 7 against 1.2 to 1.8 kPa in shear                | Palit et al. 2018                                     | bench test of another group against calculation                  | 2 living hearts for the calculation                                  |
| Difference in shear                                   | Giantesio et al. 2017                                 | calculation, repeated by us                                      | none                                                                 |
| Twitch tensions                                       | Margara et al. 2021, quoting three experiments        | bench, human muscle, 37 °C                                       | number not stated in the table                                       |
| 40.5 kPa at full activation                           | Land et al. 2017                                      | bench, human cells, 37 °C                                        | 5 cells                                                              |
| 120 kPa, factor 7                                     | Land et al. 2017                                      | chosen for simulations of a whole heart                          | 3 heart shapes                                                       |
| Speed of shortening                                   | Zingaro et al. 2023                                   | simulation                                                       | 1 heart model                                                        |
| 230 to 290 ms                                         | Balakina-Vikulova et al. 2020                         | cell model                                                       | none                                                                 |
| Numbers without a source in the text or in this table | ours                                                  | choices and calculations                                         | made-up adult, and examples with constants from papers               |

**To remember.** Only two rows contain an active force that was measured in human heart muscle, and one of them reports it second-hand. Everything that is said about the strength of the living heart is calculated from pressure and shape.

**To remember.** Read a tension or a stiffness of heart muscle together with its species, its temperature, its length, and the state of the tissue. If one of them is missing, the number supports an order of magnitude at most.

## Further reading

- Brown et al. (2025): a review of the mechanics of the heart, with fibres, laws of the resting muscle, contraction, and boundary conditions (Brown et al. 2025).
- Gao et al. (2015): how constants of the resting law are estimated from the images of a volunteer (Gao et al. 2015).
- Land et al. (2017): from single human cells to a simulated heart, with an open account of what had to be adjusted (Land et al. 2017).
- Giantesio et al. (2017): active stress and active strain compared (Giantesio et al. 2017).
- Land et al. (2015): test problems for programs that calculate the mechanics of the heart (Land et al. 2015).
- Background module M6 §1, §5, §6, and §8 for deformation, the energy of soft materials, constant volume, and laws with fibres.
- Related lectures: Lecture 3 §4 for the elastance, Lecture 6 for the electrical activation, Lecture 8 for what surrounds the heart, and Lecture 11 for the estimation of parameters. In the series on physics-informed learning, “Heart muscle, valves, and the pumping heart” treats filling pressure, stiffness, and scar in a patient.

## References

- Africa et al. 2022. An open tool based on lifex for myofibers generation in cardiac computational models. https://arxiv.org/abs/2201.03303
- Ambrosi and Pezzuto 2011. Active stress vs. active strain in mechanobiology: constitutive issues. https://staff.polito.it/davide.ambrosi/Papers/jelast.pdf
- Balaban et al. 2016. Adjoint Multi-Start Based Estimation of Cardiac Hyperelastic Material Parameters using Shear Data. https://arxiv.org/abs/1603.03796
- Balakina-Vikulova et al. 2020. Mechano-calcium and mechano-electric feedbacks in the human cardiomyocyte analyzed in a mathematical model. https://pmc.ncbi.nlm.nih.gov/articles/PMC7028825/
- Brown et al. 2025. Cardiac mechanics modeling: recent developments and current challenges. https://arxiv.org/abs/2509.07971
- Coupling data measured in operating theatre with patient-spe. Coupling data measured in operating theatre with patient-specific biomechanical model of heart and vessels to augment haemodynamic monitoring of patients undergoing general anaesthesia.. https://hal.science/tel-03501138v1/file/main.pdf
- Gao et al. 2015. Parameter estimation in a Holzapfel-Ogden law for healthy myocardium. https://www.maths.gla.ac.uk/~xl/PE-online.pdf
- Giantesio et al. 2017. A comparison between active strain and active stress in transversely isotropic hyperelastic materials. https://arxiv.org/abs/1709.04977
- Hirschvogel et al. 2024. Effective Block Preconditioners for Fluid Dynamics Coupled to Reduced Models of a Non-Local Nature. https://arxiv.org/abs/2408.13668
- Holzapfel and Ogden 2009 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/19657007?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/19657007?resultType=core&format=json
- Land et al. 2015. Verification of cardiac mechanics software: benchmark problems and solutions for testing active and passive material behaviour. https://doi.org/10.1098/rspa.2015.0641
- Land et al. 2017. A model of cardiac contraction based on novel measurements of tension development in human cardiomyocytes. https://kclpure.kcl.ac.uk/ws/files/80721838/A_model_of_cardiac_LAND_Publishedonline7April2017_GREEN_AAM_CC_BY_NC_ND_.pdf
- Margara et al. 2021. In-silico human electro-mechanical ventricular modelling and simulation for drug-induced pro-arrhythmia and inotropic risk assessment. https://pmc.ncbi.nlm.nih.gov/articles/PMC7848595/
- Palit et al. 2018. In vivo estimation of passive biomechanical properties of human myocardium. https://pmc.ncbi.nlm.nih.gov/articles/PMC6096751/
- Zingaro et al. 2023b. An electromechanics-driven fluid dynamics model for the simulation of the whole human heart. https://arxiv.org/abs/2301.02148
