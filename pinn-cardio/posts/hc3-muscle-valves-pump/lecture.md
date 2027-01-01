# Heart muscle, valves, and the pumping heart

Source: https://xserban.github.io/folia/pinn-cardio/posts/hc3-muscle-valves-pump/ · Version 0.14 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Zakeri and Nabeebaccus 2026, Diagnosis], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what images of the moving heart can say about its muscle, its pumping, and its valves, and what learned models add. It follows one made-up patient who is breathless although her heart ejects a normal share of its blood. The lecture uses the five lines and the kinds of comparison from Lecture 1. Physics-informed networks are explained in pn1, neural operators in pn2, and the laws of heart muscle in cm6. A sentence on each of them is given where it is needed. Nothing in this lecture is medical advice.*

## Introduction

A heart can pump out a normal share of its blood and still be ill. Between two beats the muscle relaxes, and the left ventricle, the chamber that supplies the body, fills with blood from the lungs. If the muscle is too stiff, it fills only at a higher pressure. This pressure is passed back to the vessels of the lungs, and the patient becomes breathless.

Doctors measure the pump by the ejection fraction, the share of the filled volume that is ejected with one beat. The pressure in the ventricle at the end of filling is called the filling pressure in this lecture. According to a clinical review of 2026, the diagnosis of heart failure with preserved ejection fraction needs three findings together [Zakeri and Nabeebaccus 2026, Diagnosis]: symptoms or signs of heart failure, an ejection fraction of at least 50%, and evidence that the filling pressure is raised. A stiff muscle is one possible reason for the raised pressure, and not the definition of the disease. A second review of 2026 points out that the disease can occur without a disturbed filling, and a disturbed filling without the disease [Creegan et al. 2026, Defining HFpEF].

In practice the raised pressure is mostly inferred from a blood test and an ultrasound scan [Zakeri and Nabeebaccus 2026, Diagnosis]. An image shows neither the stiffness of the muscle nor the filling pressure directly. For the pressure, the first review names the measurement with a catheter [Zakeri and Nabeebaccus 2026, When the diagnosis remains uncertain] as the reference. At rest, 16 mmHg or more [Zakeri and Nabeebaccus 2026, When the diagnosis remains uncertain] in the left ventricle fit the disease. The pressure can be normal at rest and rise only with exercise [Creegan et al. 2026, Invasive Haemodynamics], so that a normal value at rest does not exclude the disease. The examination is invasive, and according to the review it may be useful in selected cases, when the other tests leave the diagnosis open [Zakeri and Nabeebaccus 2026, When the diagnosis remains uncertain]. Several groups therefore try to compute the stiffness of the muscle from images of the moving heart, and some of them use neural networks.

**Running example.** A woman of 71 years becomes breathless when she climbs stairs. Her MRI scan shows a left ventricle that holds 142 mL at the end of filling and 57 mL at the end of the contraction, an ejection fraction of 60% . The valves look normal. The decision is whether she should be referred for a catheter measurement of the filling pressure. **The patient is made up.** Her volumes were chosen by us, and nothing in this lecture is advice for the treatment of a real patient.

> **Calculation.** Ejection fraction: Ejected: 142 − 57 = 85 mL; Share: 85 ÷ 142 = 0.60

The five lines of Lecture 1 describe what a computed stiffness would rest on:

| Line              | For this patient                                                                                                                                                  |
|:------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Decision**      | Refer for a catheter measurement of the filling pressure, or not                                                                                                  |
| **Measured**      | The shape of the ventricle and the movement of its wall, on the MRI scan                                                                                          |
| **Assumed**       | The pressure at the end of filling, the shape without pressure, and the form of the material law                                                                  |
| **Computed**      | The stiffness of the muscle, by a heart model that is fitted to the movement                                                                                      |
| **Compared with** | For the heart models of this lecture mostly another simulation. In none of them was a computed stiffness compared with a catheter measurement in the same patient |

The line “assumed” contains the quantity that the decision is about. The main calculation of the lecture shows what follows from this.

**Outline.** §1 asks what an image can say about the stiffness of the muscle, and why a pressure is needed. §2 turns to networks that find the law of the material themselves. §3 deals with the force of the contraction and with scars, where a model can reproduce the movement and still be wrong. §4 describes a small learned model of the whole pumping heart. §5 leaves the muscle for narrowed and leaking valves, and ends with a network that reads ultrasound films without any physics.

**To remember.** Before you accept a stiffness that was computed from an image, ask where the filling pressure and the shape without pressure came from. If they were assumed, the stiffness contains these assumptions.

## 1. Stiffness and pressure

**In short.** An image shows how far the wall of the heart was stretched, and not the pressure that stretched it. For the usual laws of heart muscle, twice the assumed pressure gives exactly twice the stiffness, with the same picture. If the shape without pressure is known, an image of the filled heart therefore fixes only the ratio of stiffness to pressure. If this shape is unknown, even the ratio is open. A pressure measured in this patient during the scan fixes the common factor, and a second image alone does not.

### What an image shows of a beat

One beat can be drawn as a closed loop of volume and pressure, as in Figure 1. The ventricle fills, builds up pressure with closed valves, ejects blood into the aorta, and relaxes. MRI and ultrasound show the volumes and the movement of the wall. If the aortic valve is not narrowed (§5), the highest pressure can be estimated with a cuff on the arm. The low pressure at the end of filling, in the lower right corner of the loop, is missing in both, and it is the one that belongs to the stiffness of the relaxed muscle.

**Figure 1.** An image shows the volumes of a beat, and the pressures must come from elsewhere. The loop belongs to the made-up patient, with 142 mL at the end of filling and 57 mL after the contraction. The lower curve is the pressure that the relaxed ventricle needs for each volume. *Try:* change the filling pressure from 8 to 16 mmHg. The volumes stay the same, and the curve of the relaxed muscle becomes twice as steep. *Simplified:* the loop is drawn schematically, and its high pressures are chosen by us. The lower curve comes from the model ventricle of this section.

### One image, two explanations

To compute a stiffness, one assumes a law for the material, which says how much stress a given stretch produces. A common choice for heart muscle is the Holzapfel–Ogden law. It derives the stress from a strain energy function with one part for the tissue as a whole and further parts for the direction of the muscle fibres (see cm6 §§1 and 2). In its simplest form it has four constants. Two of them, $a$ and $a_f$, are stiffnesses in kPa. The other two, $b$ and $b_f$, are numbers that say how quickly the tissue becomes stiffer when it is stretched further.

Our model ventricle is a thick-walled sphere. Its wall has a volume of 140 mL, and its material has the constants that a study found for one healthy volunteer (below). We chose its volume without pressure, 80 mL, so that at a filling pressure of 8 mmHg it holds 142 mL, as much as the ventricle of the patient.

Now suppose that the pressure in the patient is 16 mmHg. Which muscle would then hold 142 mL? If $a$ and $a_f$ are both doubled, every stress in the wall doubles at the same stretch. The same shape is in balance again, at twice the pressure . Nothing in the picture distinguishes the two cases, neither the volume nor the stretch at any point of the wall. A sharper image or a larger number of measured points does not help, because both cases give the same values at all points.

> **Calculation.** Stiffness for another filling pressure: Model ventricle with the volunteer’s constants: 142 mL at 8 mmHg; All stiffness constants × 2: every stress in the wall × 2, and the same shape is in balance at 2 × 8 = 16 mmHg; At 12 mmHg: 12 ÷ 8 = 1.5

For the made-up patient, the same MRI scan has two explanations: normal muscle filled at 8 mmHg, or muscle twice as stiff filled at 16 mmHg, a value that counts as elevated. The scan was made in order to find out which of the two is true. A program that reports a stiffness has already chosen, by the pressure that was entered.

Figure 2 shows a second ambiguity. If the constant $b_f$ is changed together with $a_f$, another law passes through the same volume at the same pressure. With $b_f = 8$ instead of 4.7, the ventricle holds 125 mL instead of 120 mL at 4 mmHg, and 161 mL instead of 171 mL at 20 mmHg. One point of the curve therefore does not fix how the muscle behaves at other pressures, even if the pressure at this point is known.

**Figure 2.** One volume fixes the stiffness only together with a pressure. Both curves pass through the measured volume of 142 mL, one for muscle at 8 mmHg and one for muscle twice as stiff at 16 mmHg. *Try:* move the assumed pressure, and read the factor of the stiffness. Then choose the other comparison, in which the pressure is known and the exponent of the fibres differs. *Simplified:* a sphere instead of a ventricle, all fibres in the plane of the wall, no stress in the wall without pressure, and an unloaded volume of 80 mL that was chosen by us.

**To remember.** If a filling pressure was assumed and you find another value plausible, multiply the reported stiffness by the ratio of the two pressures. This holds for the same shape without pressure and if all other loads change in the same proportion. It applies to the stiffness constants, not to the exponents.

### A measured volunteer

Gao and colleagues (2015) fitted the Holzapfel–Ogden law to MRI scans of healthy people (Gao et al. 2015). Nobody had measured the pressure in these hearts, so the authors assumed 8 mmHg, a typical value of the population. For one volunteer they repeated the fit with 10 to 16 mmHg [Gao et al. 2015, Section 3.2 In vivo estimation]. The quality of the fit was the same in all five cases. The computed volume was 143 mL each time [Gao et al. 2015, Section 3.2 In vivo estimation], as in the image, and the difference between computed and measured strains was the same number.

| Assumed pressure | $a$ (kPa) | $b$ | $a_f$ (kPa) | $b_f$ |
|-----------------:|-------------:|--------:|--------------:|--------:|
|           8 mmHg |         0.13 |     3.2 |           3.2 |     4.7 |
|          10 mmHg |         0.09 |     4.3 |           3.8 |     5.5 |
|          12 mmHg |         0.27 |     2.2 |           6.4 |     2.6 |
|          14 mmHg |         0.12 |     4.3 |           6.9 |     3.4 |
|          16 mmHg |         0.05 |     6.5 |           4.3 |     8.8 |

The five fits gave five different sets of constants for the same images, and the images cannot say which of them is right. The single constants show no order. From 14 to 16 mmHg, $a_f$ even falls. The reason is that the fit was free to change the exponents as well, and a larger exponent can replace a larger stiffness. The authors also compared how the stress along the fibres grows with the stretch. In these curves, the stiffness along the fibres generally rises with the assumed pressure [Gao et al. 2015, Section 3.2 In vivo estimation]. For one fixed pressure, on the other hand, different starting points of the fit led to different constants with similar curves of stress and strain [Gao et al. 2015, Section 3.2 In vivo estimation]. The curve is thus better determined than its constants, as long as the pressure is given.

**To remember.** Compare two material laws by the curves they give in the range of the measurement, and not constant by constant. Different constants can describe the same muscle, and one equal constant does not make two muscles equal.

### What the rule needs, and what breaks it

The doubling is not an approximation for small stretches. It is exact for every law that has one common factor in front, $W = k\,W_1$, however far the wall is stretched. The Holzapfel–Ogden law is of this kind if all its stiffness constants are multiplied together. The other conditions concern the loads: the wall is in balance at rest, the blood pressure is the only load, the wall is held only by a fixed base, and the muscle is relaxed and has no stress of its own without pressure.

A piece of information breaks the ambiguity only if it brings in a force of known size:

- **A pressure measured in this patient.** It fixes the factor $k$ if it belongs to the state of filling that the image shows. A known difference between two pressures does the same for two images.
- **A second image, without a pressure.** It does not fix the factor. Two images show how the stretch grows between two states, and this narrows down the exponents. With all stiffnesses and both pressures doubled, however, the two images remain the same [Calculation: Two images at two states of filling: Constants × 1: 120 mL at 4 mmHg and 142 mL at 8 mmHg; Constants × 2: 120 mL at 8 mmHg and 142 mL at 16 mmHg].
- **Another known force.** A pressure from outside, a tissue of known stiffness beside the heart, or a fast movement with a known density would also set a scale. In a slowly filling heart these are rarely known better than the pressure itself.

The cuff on the arm does not close this gap. It estimates the highest pressure, against which the muscle contracts, and can set the scale for the force of the contraction. The stiffness of the relaxed muscle and the filling pressure can still be doubled together, if the force of the contraction is free to adjust.

The shape without pressure is a further assumption, since the heart in the body is never free of load. In our model ventricle, an unloaded volume of 70 mL instead of 80 mL halves the computed stiffness at the same 8 mmHg . Without this shape, the image leaves open even the ratio of stiffness to pressure. This assumption is thus as important as the pressure. An image taken early in the filling can reduce its uncertainty, because it shows the heart nearly without load.

> **Calculation.** Another volume without pressure: 80 mL without pressure: 142 mL at 8 mmHg with the volunteer’s constants; 70 mL without pressure: the same with the constants × 0.52; 90 mL: × 1.68

**To remember.** To obtain a stiffness in kPa, plan for one pressure measured in the same patient during the scan, and state which shape without pressure was assumed. A second image is useful for the form of the law, and only a known force on the relaxed muscle fixes the size of the stiffness.

#### Why the scaling is exact (research level)

Let $\mathbf{x}(\mathbf{X})$ be the deformed shape for the energy $W_1$ and the cavity pressure $p$. In balance, the nominal stress $\mathbf{P}_1 = \partial W_1/\partial \mathbf{F} - q\,\mathbf{F}^{-T}$ satisfies $\nabla\cdot\mathbf{P}_1 = 0$ in the wall and $\mathbf{P}_1\mathbf{N} = -p\,J\mathbf{F}^{-T}\mathbf{N}$ on the inner surface. Here $q$ is the pressure that keeps the volume of the tissue constant. Take the energy $k W_1$ with the same shape, and choose $kq$ in place of $q$. Then the stress is $k\mathbf{P}_1$, its divergence is still zero, and the condition on the inner surface holds for the pressure $kp$. Conditions that fix positions contain no force and stay satisfied. The same shape therefore solves the problem for every pair $(kW_1, kp)$, provided that the shape without pressure, described by $\mathbf{X}$, is the same.

The argument uses only that each term is of first order in the stresses, and it places no limit on the deformation. It fails as soon as one term does not carry the factor: an elastic support of fixed stiffness, a stress of the wall that remains without pressure and is given in kPa, an active tension, or the inertia $\rho\,\ddot{\mathbf{x}}$. For a nearly incompressible tissue, the bulk modulus must carry the factor as well. The argument shows that the factor cannot be found. It does not show that everything else can: whether the exponents are determined depends on the range of stretches in the data.

**To remember.** To test whether a data set can fix a stiffness at all, multiply all stiffnesses and all loads of the model by two. If no predicted observation changes, no fitting method can find the factor. If one changes, repeat the test with a part of them, for example only the relaxed stiffness and the filling pressure.

### The pressure without a catheter

Ultrasound gives indirect signs of the filling pressure, from the speed of the blood that enters the ventricle and the speed of the wall beside the valve. A doctoral thesis of 2021 on heart models for monitoring under anaesthesia judges that these procedures provide only a semi-quantitative assessment [Le Gall 2021 (thesis), Section 2.1 Diastolic dysfunction assessment]. They help to classify the pressure as elevated or not.

Images may also carry signs of the stiffness itself, because a stiff heart differs in other ways. A study in rats shows how far this goes without any learned model (Hauge-Iversen et al. 2025). In 37 animals the aorta had been narrowed by a band for three months, and nine others served as controls. A catheter then measured the slope of the curve of pressure against filled volume, which is a stiffness of the whole chamber. It was 2.2 times as high in the banded animals, 2.12 against 0.95 mmHg per mL [Hauge-Iversen et al. 2025, Main characteristics] . The filled volume, the filling pressure, and the ejection fraction did not differ significantly between the groups. This is possible because the slope describes how fast the pressure rises with further filling. Two curves can meet in one point and differ in their slope, like the two exponents in Figure 2. A combination of several measures from images correlated with 0.76 for MRI and 0.77 for ultrasound [Hauge-Iversen et al. 2025, Multivariate analysis] with this slope. Not every sign was useful in the rats. For the ratio of the two speeds named above, the ultrasound images of the rats showed no significant correlation with the slope [Hauge-Iversen et al. 2025, Correlation of echocardiographic imaging biomarkers against EDPVR slope]. For patients, one of the reviews of the introduction states the opposite, that this ratio correlates well with the stiffness of the left ventricle [Creegan et al. 2026, Echocardiography]. The combination was chosen and tested in the same animals, and the authors ask for a check in other groups [Hauge-Iversen et al. 2025, Comparison between CMR and echocardiography].

> **Calculation.** Stiffness in the two groups: 2.12 ÷ 0.95 = 2.2

Such signs rest on differences between groups, as a statistical estimate does. They can say that a heart resembles the stiff ones. They do not measure the force in this heart, and a disease that changes the signs in another way would mislead them.

What does a learned model add at this point? It can fit the movement faster and in more detail than a classical fit. Without a pressure from the same patient, it cannot decide between the two explanations of the scan by the balance of forces, because the movement is the same in both. A network trained on catheter measurements could use other signs in the image. Its answer would then be a statistical estimate, with the limits just described.

A learned copy of the heart model, for the same question

Fitting a heart model requires many simulations. A later study, which builds on the one with the volunteer, therefore trained statistical copies of the model, called Gaussian processes, on 2,000 simulations [Lazarus et al. 2022, Surrogate model training] with different constants and pressures. With such a copy, far more combinations can be tried than with the model itself, and one sees which of them fit the data equally well. This makes the ambiguity visible for a given patient. It does not remove it, because the copy has the same conditions of balance as its original.

**To remember.** Use a fast copy of a heart model to show the whole set of laws that fit an image. A single best fit from the same copy hides how large this set is.

**To remember.** A stiffness computed with an assumed filling pressure does not measure this pressure. It only restates how far the wall was stretched. This can at most be a statistical sign, like those from ultrasound, and has to be tested as one against measured pressures. For a decision that depends on the pressure, ask for a measured one, or for the range of results over all plausible pressures.

## 2. A law found by a network

**In short.** Some networks choose the form of the material law as well as its constants. In one volunteer, the best law found in this way followed the MRI images 34% more closely than a simple standard law. It did not reproduce tests on excised heart tissue, and the law from excised tissue did not reproduce the living heart. The gain was measured on the images that were used for the fit.

So far the form of the law was given, and only its constants were fitted. One can also leave the form open. The result then depends less on the choice of the user, and one hopes to learn something about the tissue.

### How the network chooses

The networks of this section are constitutive artificial neural networks. Each unit is one possible term of the strain energy, for example a square or an exponential of the stretch along the fibres. The training adjusts the weights of all terms, and a penalty for large weights pushes most of them to zero. What remains is a short formula that can be read (see t4 §3). Two choices of the user still decide which formula it is: the data, which must contain a deformation that excites a term, and the strength of the penalty.

### Fit and transfer

Martonová and colleagues (preprint, 2026) applied this to the living heart (Martonová et al. 2026 (preprint)). They followed the wall of the left ventricle of one healthy volunteer with MRI during filling, and let the network find the law with which a finite element model of this ventricle reproduces the movement. The pressure was again assumed, as 1 kPa [Martonová et al. 2026 (preprint), Section 2.3 Unsupervised constitutive model discovery through finite element simulation] or 7.5 mmHg. The authors give 0.6 to 1.6 kPa as the range in healthy people. By the rule of §1, the stiffness is therefore uncertain by a factor of up to 2.7 between the ends of this range . The form of the law could be affected as well, because the penalty that selects the terms acts on the size of their weights (our reasoning, which the preprint did not test).

> **Calculation.** Range of the assumed pressure: 1.6 ÷ 0.6 = 2.7

| Law                                 | Where the law comes from                 | Mean distance from the MRI movement |
|:------------------------------------|:-----------------------------------------|------------------------------------:|
| Guccione, one fitted constant       | chosen beforehand                        |                             2.46 mm |
| Holzapfel–Ogden, four terms         | chosen beforehand, constants fitted      |                             2.26 mm |
| Best law of the network, four terms | found in this volunteer                  |                             1.62 mm |
| Law of excised human tissue         | found in the laboratory, not fitted here |                             2.70 mm |

The best law reduced the distance by 34.1% against the first row [Martonová et al. 2026 (preprint), Section 3 Results]. That row had only one fitted constant [Martonová et al. 2026 (preprint), Section 3 Results]. Against the Holzapfel–Ogden law, which has as many terms as the new one, the gain is 28% . Both numbers were measured on the movement that had been used for the fit, so a more flexible law has an advantage. The preprint does not report how accurately the MRI method follows a point of the wall, and we therefore cannot say whether 0.6 mm is more than the error of the measurement.

> **Calculation.** Gain over the Holzapfel–Ogden law: (2.26 − 1.62) ÷ 2.26 = 28%

The authors then tested the new laws on another kind of data, stretching and shearing tests on excised heart tissue. None of them reproduced the measured curves [Martonová et al. 2026 (preprint), Section 3 Results], and the fit was worse than a constant value would have been [Martonová et al. 2026 (preprint), Section 3 Results]. In the opposite direction, the law from the laboratory gave the largest distance of all laws with a fibre direction [Martonová et al. 2026 (preprint), Section 3 Results] in the living heart. The order of the stiffnesses was right: the new laws still showed the fibres as the stiffest direction [Martonová et al. 2026 (preprint), In vivo and ex vivo discovery yield different constitutive models].

Several explanations are possible, and the study cannot separate them. Cutting the tissue out changes its loads and releases stresses that it carries in the heart [Martonová et al. 2026 (preprint), Abstract]. The laboratory data are averages over several donors, and the difference may partly be one between people [Martonová et al. 2026 (preprint), In vivo and ex vivo discovery yield different constitutive models]. Filling stretches the wall mainly in two directions, so that the images say little about the others. The best law has in fact no resistance at all [Martonová et al. 2026 (preprint), In vivo and ex vivo discovery yield different constitutive models] against a pull across the layers of the muscle. No real tissue behaves in this way. The movement during filling did not show it, and a simulation of another movement with this law could fail. The authors also report a remedy. When they forced the network to keep a term for the tissue as a whole, the missing resistance returned [Martonová et al. 2026 (preprint), The normal direction remains weakly constrained during filling]. The price was small: the distance of this law from the images is 1.71 mm [Martonová et al. 2026 (preprint), Ventricular filling activates distinct constitutive mechanisms] instead of 1.62 mm.

**To remember.** Test a law that was found in one heart on data that were not used to find it, and choose them by the intended use. For predictions in the same heart, this is another state of filling. A failure on excised tissue shows that the law does not describe that tissue, and not that it is useless in the living heart.

Excised tissue: how stable is the form of the law?

Martonová and colleagues had earlier (2025) applied a network of the same kind to stretching and shearing tests of excised human heart muscle [Martonová et al. 2025, Introduction] and added artificial noise to the measured stresses. Up to a noise of 7%, the network found similar laws with four terms [Martonová et al. 2025, Results and discussion]. The mathematical form of one term was not stable. It was a square up to 3% and again at 10%, and an exponential of the square at 5 and 7% [Martonová et al. 2025, Results and discussion]. At 10% a further term appeared [Martonová et al. 2025, Results and discussion]. The fit was judged on the same tests that were used for training, and with one strength of the penalty.

Apart from this one term, the form of the law was thus fairly stable for one set of data, up to a noise of 7%. That does not contradict the result above, in which the kind of data changed.

**To remember.** Repeat the search for a law with added noise and with another strength of the penalty. Terms that come and go should not be interpreted as properties of the tissue.

Does a law of this kind always give a solution?

A computation needs a law for which a balanced shape exists. Mathematics guarantees this for energies that are polyconvex, a form of convexity in the change of lengths, areas, and volumes, if the energy also grows strongly enough under every large deformation. Networks of this section are often said to be polyconvex by construction. This is correct for the terms in the overall stretch and for the terms in the stretch along a fibre direction, counted only in tension, because they are convex, non-decreasing functions with weights that are not negative.

It does not extend to all terms. Heart muscle also needs terms for the shear between two directions, the coupling invariants. They are not convex in the deformation, and a law that keeps them is not polyconvex by construction. The best law of the volunteer contains two of them. The second condition, growth in every direction, is not supplied by the network either. A law without resistance in one direction does not satisfy it.

This does not mean that such a law must fail in a computation. It means that the guarantee is missing, and that the solver has to be observed.

**To remember.** For a learned law, check two things: which terms survived, and whether every direction still has some stiffness. The words “polyconvex by construction” cover neither the shear terms nor the missing stiffness.

For the made-up patient, a network of this kind could describe the movement of her wall more closely than a standard law. It would not answer the question of the referral, since the pressure would again be entered by hand, and the law would hold for this one filling of this one heart.

**To remember.** A learned form of the law can improve the description of a movement, and it leaves the question of §1 open. Use it when the form of the law is the subject of the study, and not in place of a missing pressure.

## 3. Contraction and scar

**In short.** Networks can estimate stiffness and the force of contraction from the movement of the tissue, and they can locate a scar. So far this has been shown on small simulated blocks, with a law and loads that are mostly known. In one test the network used the wrong law. Without noise in the data, the movement was right to within 1%, and the stiffness was wrong by 16%. With more noise the opposite happened.

A scar after a heart attack is stiffer than healthy muscle and does not contract. If one could see its extent and its stiffness in the movement of the wall, one could judge which part of the muscle still works. The studies of this section use physics-informed neural networks (PINNs). A PINN is trained for one case so that it fits the measured displacements and, as far as possible, satisfies the balance of forces (see pn1). The unknown stiffness or force is found in the same training.

### Stiffness from the displacement

Caforio and colleagues (2023) simulated a thin block of tissue, 10 mm wide and long and 2 mm thick, which was pulled at its sides with a known force (Caforio et al. 2023). The network received displacements at some points, with or without artificial noise, and had to find the stiffness. In one experiment it was given another material law than the one that had produced the data, as would always be the case for a real heart. With suitable constants, the two laws produce a very similar displacement [Caforio et al. 2023, Section 3.5 Impact of model uncertainty]. The table gives the results with the wrong law [Caforio et al. 2023, Table 6] beside those with the right one [Caforio et al. 2023, Table 2], for the same arrangement of fibres.

| Noise in the displacements | Wrong law: error of the displacement | Wrong law: error of the stiffness | Right law: error of the stiffness |
|:---------------------------|-------------------------------------:|----------------------------------:|----------------------------------:|
| none                       |                                 0.8% |                             16.3% |                              3.6% |
| lower level                |                                 5.4% |                             13.5% |                              0.7% |
| higher level               |                                10.6% |                              2.6% |                              9.0% |

The first row shows that a good fit is no proof. The displacement is right to within 1%, and the stiffness is about 16% away from the reference. The reference is the constant with which the wrong law gives nearly the same displacement in a classical solver. The last row shows the other half of the result. There the displacement is worst, and the stiffness looks best. The authors explain this by two errors that happen to cancel [Caforio et al. 2023, Section 3.5 Impact of model uncertainty]. A reader who knew only the 2.6% would conclude that the method becomes better with noise. The stiffness of the wrong law is also not the stiffness of the tissue. It is a value within another description, and the paper does not show that the reference is the best such value. A part of the 16% may therefore belong to the reference.

All values are means of five trainings with different starting values. They come from the developers of the method, and simulated data allow the comparison with a true value, which a real heart does not.

**To remember.** Read the error of the movement and the error of the parameter in the same row, for all levels of noise. If one becomes better while the other becomes worse, suspect that errors cancel, and do not take the best value as proof of the method. Compare it with the spread between the trainings first: with the right law, too, the error of the stiffness fell from 3.6% to 0.7% when a little noise was added.

### Scar and weak contraction

In a further test, the same group used a simpler block without a fibre direction [Caforio et al. 2023, Table 5] and placed a stiffer inclusion in it, up to twice as stiff as its surroundings. The network found the map of the stiffness with an error of 4.4 to 4.7% [Caforio et al. 2023, Table 5] at all levels of noise. For this it received strains as well as displacements, and the force at the sides was known. The largest errors lay at the border between the regions [Caforio et al. 2023, Section 4 Discussion], which is where the extent of a scar is decided.

One result of the same study is useful for real hearts. In another block without fibres, with a soft and a stiff half, the network estimated the ratio of the two stiffnesses [Caforio et al. 2023, Section 3.3 Heterogeneous isotropic material, ‘3.3.1 Region-wise constant material stiffn…] as 0.47 to 0.49, where 0.5 was right. In this run the network was told where the border between the halves lay. When it had to find the map without this information, the ratio was 0.53 to 0.55 [Caforio et al. 2023, Table 4]. By the rule of §1, a ratio inside one heart does not depend on the pressure: if only the pressure is wrong, scar and healthy muscle are wrong by the same factor. A map that shows where the wall is twice as stiff as elsewhere is therefore a more modest goal than a stiffness in kPa, and one that an image can support.

Höfler and colleagues (2025) estimated the force of the contraction in a simulated cube of tissue, 10 mm in each direction (Höfler et al. 2025). The stiffness of the relaxed tissue was known to the network. A scar with weak contraction appeared in its place, with its extent slightly underestimated [Höfler et al. 2025, Section 3.2 Heterogeneous test case - detection of scars, ‘3.2.1 Single spherical scar in…], and here too strains at random points [Höfler et al. 2025, Section 3.2 Heterogeneous test case - detection of scars] were given in addition. The limit between scar and healthy tissue was chosen at a value that was close to the best one for these test cases [Höfler et al. 2025, S-6 Optimal threshold for classification in heterogeneous test cases], which is not known for a patient.

Not every training succeeded. With a contraction that is constant in time, all ten starting values led to a result. When the contraction changed with time and was described by a single number, only 7 of 10 did without noise, and 6 of 10 with noise [Höfler et al. 2025, Table 4]. When its strength could vary from place to place, 8 and 9 of 10 did. The tables give mean errors over the trainings and do not say whether the failed ones are included.

The rule of §1 returns here in another form. In a piece of tissue without a load from outside, the contraction works only against the stiffness of the tissue itself. If both are doubled, the movement is the same. The image therefore fixes the force of contraction only relative to the stiffness that was assumed for the relaxed tissue, as long as inertia is negligible (our argument, by the calculation of §1). In a whole heart, the muscle also works against the blood pressure during ejection. If the aortic valve is not narrowed, a cuff on the arm can estimate this pressure, so that the force of contraction is easier to determine than the stiffness of the relaxed muscle. In front of a narrowed valve, the pressure in the ventricle is higher than the cuff shows.

**To remember.** Use such methods first for ratios within one heart, scar against healthy muscle. An absolute stiffness or force needs a known load, and the count of failed trainings belongs beside every mean error.

### Estimates from images of real hearts

Mu and colleagues (preprint, 2025) go one step further, to the shape and movement of real ventricles (Mu et al. 2025). Their network estimates one stiffness, the common factor of a given material law [Mu et al. 2025, Section 2.2 Myocardial Stiffness and Maximal Tension Estimator, ‘Stiffness Estimation’], and one contraction force for a heart in about one minute [Mu et al. 2025, Section 3.2 Performance of C stiffness Ctextstiffness and T max Ttextmax Estimator]. The minute does not include the tracking of the movement in the images, which typically needed about 1.6 hours for each case [Mu et al. 2025, Section 3.1 Performance of EFDL] with one of their two methods. The errors stayed below 6% [Mu et al. 2025, Section 3.2 Performance of C stiffness Ctextstiffness and T max Ttextmax Estimator] in eight hearts whose movement had been simulated with known values: two adults, two unborn children, and four pigs. For the two hearts with a movement tracked in real images, there was no true value to compare with. The authors took values from the literature and add that these are not ideal [Mu et al. 2025, Section 2.2 Myocardial Stiffness and Maximal Tension Estimator, ‘2.2.5 Datasets and Evalu…].

The filling pressure came from formulas derived from earlier clinical studies [Mu et al. 2025, Section 2.2 Myocardial Stiffness and Maximal Tension Estimator, ‘Stiffness Estimation’]. The one for ultrasound uses the speeds of the blood and of the wall beside the valve. The one for MRI uses only the filled volume and the volume without pressure, which has a consequence that the paper does not discuss. Take two hearts that have the same shape with and without pressure, one of them twice as stiff and filled at twice the pressure. The formula gives both the same pressure, and the method reports the same stiffness for both. It finds the stiffness that belongs to the typical pressure for these two volumes, and it cannot recognise the patient in whom the pressure is another one. The paper does not test the effect of a wrong pressure. In the simulated hearts, the network received the pressure that had been used in the simulation.

For the made-up patient, such a method would report from her MRI scan a stiffness that belongs to a typical filling pressure. The purpose of the referral is to find out whether her pressure is typical. The reported stiffness does not show this, however small the error in the simulated hearts was.

**To remember.** Check whether a pressure was measured, or computed from the same image by a formula for the average patient. In the second case, the stiffness is wrong by the same factor as the pressure, and nothing in the result shows it.

## 4. The pumping heart

**In short.** A small network can reproduce the pressure and the volume of all four chambers of the heart, faster than the heart beats and with an error of 2 to 6%. It learned this from 400 simulations of one patient’s heart. It is a copy of these simulations, and its predictions have been compared only with them. For the next patient, the simulations would have to be run again, or a model that covers many shapes would have to be developed.

The previous sections treated the muscle. A model of the whole pump connects it with the electrical activation, the valves, and the vessels of the body and the lungs (see cm7 §5). A single simulation of such a model takes hours on a large computer. For questions that need many simulations, one therefore trains a fast copy.

### What the copy contains

Salvador and colleagues (2024) trained such a copy for the heart of one woman of 77 years with heart failure and atrial fibrillation (Salvador et al. 2024 (latent ODE)) (Salvador et al. 2023). The full model describes four chambers in three dimensions and the circulation as a circuit. It has 43 parameters that were varied, from the cells to the vessels. The copy has only eight states, the pressure and the volume of each chamber. A network with three layers of 13 neurons says how fast each of them changes at every moment. This is a neural differential equation, and it gives the course of a whole beat for any choice of the 43 parameters.

In five simulations that were kept for the test, the error was about 2 to 6% [Salvador et al. 2024 (latent ODE), Learning atrial and ventricular pressure-volume loops]. The simulation runs 300 times faster than the heart itself beats [Salvador et al. 2023, Abstract] on a laptop. On such simulations it generalised better than Gaussian processes [Salvador et al. 2024 (latent ODE), Discussion], the statistical copies of §1, above all for the ventricles. The authors used the speed to ask which parameters matter most, and to estimate 4 to 11 of them from given curves. These curves came from the same full model, without noise, and the true values lay within the computed ranges [Salvador et al. 2023, Section 3.3 Robust parameter estimation].

The predictions of the copy were thus compared only with simulations of the same model. The full model behind it was adjusted to the patient in a few values, so that its loops agree with a measured peak pressure and with the measured duration of the pressure [Salvador et al. 2024 (latent ODE), Discussion]. Her own loops of pressure and volume were not used [Salvador et al. 2024 (latent ODE), Discussion]. The simulations also assume a regular rhythm, although the patient had atrial fibrillation.

**To remember.** A fast copy of a heart model answers questions about the model: which parameter matters, which curves belong together. Before you use it for a patient, ask what the full model was compared with.

### What a new patient needs

The shape of the heart is not an input of the copy. It is contained in the 400 simulations from which the copy learned, and the authors state that their work covers a single anatomy [Salvador et al. 2024 (latent ODE), Discussion]. For another patient one needs:

- **A shape** of all four chambers, segmented from a scan.
- **New simulations.** One of them takes 6 hours and 20 minutes on 512 processor cores [Salvador et al. 2023, Table 4]. For 405 of them, 107 days pass if they run one after another [Calculation: Simulations for one anatomy: 405 × 6 h 20 min = 2,565 h; 2,565 ÷ 24 = 107 days on 512 processor cores]. The training afterwards takes ten hours. When the preparation pays, and how such times should be compared, is the subject of pn6 §5.
- **Measured curves,** to which the parameters are adjusted. The volumes can come from images. A cuff gives the highest pressure in the arteries. The filling pressures of the chambers need a catheter, and without them the stiffness of the relaxed muscle is open, as in §1.

The authors describe a way around the second point, a model that is trained once on many shapes. They have not built it [Salvador et al. 2024 (latent ODE), Discussion] in this work. A simple alternative without a network also exists. A circuit model describes each chamber by a stiffness that changes with time, can be adjusted to a patient in little time, and says nothing about the place of a fault in the wall (see cm2 §4).

For the made-up patient, the copy would be of no use as it stands, because it was trained for the heart of another woman. With new simulations of her own heart, it could show quickly which combinations of stiffness and circulation fit her volumes. By the calculation of §1, combinations with a normal and with an elevated filling pressure would be among them.

**To remember.** Ask of every fast patient model which part of the patient is fixed inside it and which part can be entered. If the shape is fixed inside, every new patient requires the slow simulations once more.

## 5. Narrowed and leaking valves

**In short.** At a valve, the pressure difference can be computed from the measured speed of the blood. It has to be read together with the flow, because a low difference at a low flow does not exclude a severe narrowing. Learned solvers have little to replace in this measurement. In a flat model valve, a network that solves the flow equations matched a classical solver in slow flow and overestimated the pressure loss by 59 to 280% at the peak flow of a normal heart. A network for the leaflets is accurate on valve shapes that it knows, and it does not report the leak.

The valves of the made-up patient look normal. In many other patients, breathlessness comes from a valve that opens too little or closes incompletely.

### The narrowed valve

Narrowing of the aortic valve, aortic stenosis, affects 1 to 2% of people of 65 years and older in developed countries, and about 12% of those over 75 [Desai et al. 2026, 1. Natural History of Aortic Stenosis]. The ventricle must produce a higher pressure to push the blood through the small opening, and the blood leaves it as a fast jet. A clinical review of 2026 describes a severe narrowing with a high pressure difference by three limits [Desai et al. 2026, 1. Natural History of Aortic Stenosis]: an area of the opening of at most 1.0 cm², a mean pressure difference of at least 40 mmHg, and a peak speed of at least 4 m/s (the review prints cm/s here by mistake, and m/s elsewhere). According to the review, both the American guideline of 2020 and the European one of 2025 recommend a new valve for all patients with a severe narrowing and symptoms [Desai et al. 2026, 2. Current Guideline Recommendations]. The three criteria do not always agree. According to a commentary on the European guideline, disagreement between them is common [Zancanaro et al. 2026, Aortic stenosis and discordance].

Here the force can be measured without a catheter. Ultrasound shows the speed $v$ of the jet, and the law of Bernoulli gives the pressure difference that was needed to accelerate the blood, $\Delta p \approx \tfrac{1}{2}\rho v^2$. This formula is in routine use [Nolte and Bertoglio 2022, Bernoulli‐based methods]. For 4 m/s it gives 64 mmHg at the moment of the highest speed . The 40 mmHg of the criterion are a mean over the ejection and therefore lower. The valve differs from the muscle of §1 in one respect: the density of the blood is known, and so the movement does fix a force. The formula is a simplification, and behind the narrowing a part of the pressure is regained (see Lecture 5 §2 and cm5 §3).

> **Calculation.** Pressure difference that belongs to a jet of 4 m/s: ½ × 1,060 kg/m³ × (4 m/s)² = 8,480 Pa; 8,480 ÷ 133.3 = 64 mmHg

The pressure difference depends on the flow as well as on the opening. Through the same opening of 1.0 cm², half the flow needs only a quarter of the pressure difference . A ventricle that ejects little blood can therefore hide a severe narrowing. The American guideline, as the review quotes it, has its own groups for a severe narrowing with a low flow and a low pressure difference [Desai et al. 2026, 2. Current Guideline Recommendations]. This is one reason why the criteria can disagree, and why the area of the opening is determined beside the pressure difference.

> **Calculation.** One opening at two flows: 400 mL/s through 1.0 cm²: 400 cm/s = 4 m/s, or 64 mmHg; 200 mL/s through 1.0 cm²: 200 cm/s = 2 m/s, or 16 mmHg

What can a network add? Du Toit and Laubscher (2023) trained PINNs that solve the equations of the flow through a two-dimensional valve, without any measured data, and compared them with a finite volume solver (Du Toit and Laubscher 2023). Figure 3 shows the loss of pressure across the valve. At a slow, smooth flow, the network was within 4% of the solver for all three narrowed openings. At 400 mL/s, the peak flow of a healthy man [Du Toit and Laubscher 2023, 5.2. Turbulent Flow], it gave values that were 59%, 126%, and 280% too high . The speed of the jet was much closer, within about 10%.

> **Calculation.** Network against solver at the fast flow: 35°: 2,557 ÷ 1,610 = 1.59, or 59% too high; 55°: 502 ÷ 132 = 3.80, or 280% too high

**Figure 3.** The network matches the solver in slow flow and overestimates the pressure loss in fast flow. Each pair of bars stands for one opening of the valve, with the share of the free area that remains. *Try:* change to the slow flow, and note the scale of the pressure. *Simplified:* a steady flow in two dimensions through rigid leaflets, and the same simple model of turbulence in both methods. The bars show the pressure that is lost between inlet and outlet, not the pressure difference that ultrasound reports. The fully open valve is left out, because the solver gives almost no loss there, and a negative one in the fast flow.

The smallest deviation, 59%, belongs to the narrowest valve. The authors regard their result for this opening as an outlier [Du Toit and Laubscher 2023, 5.1. Laminar Flow], for the slow and for the fast flow, so that it should not be read as a sign that the network improves with the severity. The values cannot be compared with the clinical limits, since the valve is flat and the flow steady. The training for one case also took longer than the solver, which matters for a method without patient data. The authors expect more of the method where the inflow is unknown and a few speeds have been measured [Du Toit and Laubscher 2023, 6. Conclusions]. They did not test this case. The authors made no comparison with clinical data [Du Toit and Laubscher 2023, 2. Case Study Setup].

**To remember.** Before a learned model is used for the pressure at a valve, compare it with the simple formula from the measured speed. Both must mean the same quantity: the largest pressure difference, or the loss that remains behind the valve. A method that has to compute the speed first starts with less information than an ultrasound examination supplies.

### The leaking valve

If a valve does not close, blood flows backwards, which is called regurgitation. At the mitral valve, between the left atrium and the left ventricle, this affects 2 to 3% of the general population in developed countries [Gaspardone et al. 2026, 1. Introduction]. According to the same review, guidelines recommend surgery only for a severe leak [Gaspardone et al. 2026, Section 3.1 Echocardiography]. Three quantities describe the severity: the area of the opening that remains, the volume that flows back in one beat, and its share of the whole [Gaspardone et al. 2026, Section 3.1 Echocardiography]. Ultrasound can estimate all three, and MRI the volume and the share [Gaspardone et al. 2026, Section 3.2 Cardiac Magnetic Resonance].

A model of the leaflets could answer another question, namely how a valve would close after a repair or at another blood pressure. Koohy and colleagues (preprint, 2026) trained a neural operator on simulations of closing mitral and tricuspid valves, 372,829 in two collections (Koohy et al. 2026). For a given shape, blood pressure, and stiffness of the leaflets, it predicts displacement, strain, and stress. Within the range of the training, the displacement was wrong by 0.93% on average [Koohy et al. 2026, Table 1]. For higher pressures and stiffer leaflets than in the training, the error was 4.48% for the displacement and 11.56% for the stress [Koohy et al. 2026, Joint Peak Systolic Blood Pressure and Material Parameter Generalization]. Every valve shape of the test had also been in the training [Koohy et al. 2026, Problem Setup and Evaluation Framework]. There were 22 shapes in the main data and three diseased ones, so that a new patient would be a case that has not been tested.

For the clinical question, one number is missing. The authors report how far the leaflets bulge, how deep they are drawn into the ventricle, and how wide the ring of the valve is. In the three diseased shapes, the mean errors of these measures stayed within 3.5% of the simulation. In the paper we found neither the area over which the leaflets touch nor the area of the opening that remains. The introduction names both as measures of the leak, and the results do not contain them. One of the reported checks shows why this matters. In the shape with a leaflet that bulges backwards, 57% of the predictions outside the training range [Koohy et al. 2026, Geometric and Constitutive Consistency] contained a place where one part of the leaflets passed through another. In the other two diseased shapes this was rare [Koohy et al. 2026, Geometric and Constitutive Consistency]. The overlap was small, 0.22 mm at its deepest [Koohy et al. 2026, Geometric and Constitutive Consistency] on average. It lies, however, where the leaflets meet, and there tenths of a millimetre decide whether a valve is closed (our inference). An error averaged over the whole leaflet does not show this. The cost of this method and its comparison with a strong baseline are treated in pn6 §7.

**To remember.** Ask of a valve model for the error in the quantity that grades the disease, which is the opening that remains and the volume that flows back. A small mean error of the displacement does not include it.

### Reading an ultrasound film without physics

A learned model does not have to compute any mechanics. Holste and colleagues (2023) trained a network to recognise a severe narrowing of the aortic valve in the ordinary ultrasound films of one standard view, without the measurement of the speed (Holste et al. 2023). It learned from 5,257 examinations of one hospital system, and its reference was the report of the cardiologists [Holste et al. 2023, Study population and data source, ‘Echocardiogram interpretation’], whose examinations included that speed.

The network was then tested in two groups from hospitals that had not contributed to the training: 3,072 examinations from four hospitals of the same health network, and 4,226 from one centre in California. The area under the ROC curve, which is 1 for a perfect order of ill and healthy, was 0.942 in the first group and 0.952 in the second [Holste et al. 2023, Methods and results]. The examinations came from routine care, but the share of severe cases was set by the authors. They removed severe cases until the share was 1.5% [Holste et al. 2023, Study population and data source, ‘New England cohort (Yale-New Haven Health network)’], which they give as the share among people of 55 years and older. At this share, only 0.159 of the alarms were right in the first group [Holste et al. 2023, Performance of a deep learning model for severe AS detection based on PLAX videos], so that 84 of 100 were false . In California the value was 0.155. In the comparison that the authors give, many false alarms concerned valves that were narrowed, but less severely [Holste et al. 2023, Model identification of features of AS severity].

> **Calculation.** Right and false alarms: Of 100 alarms, 100 × 0.159 = 16 are right; 100 − 16 = 84 are false

Both kinds of error become clearer in numbers of people. Among 10,000 people, 150 are ill at this share. The authors sum up the sensitivity of the network as 85% [Holste et al. 2023, Discussion]. It would then find 128 of the 150 and miss 22, and raise about 670 false alarms . These numbers are uncertain, for a reason given in the box, and the number of missed people could be clearly higher.

> **Calculation.** Errors among 10,000 people: Ill: 10,000 × 0.015 = 150; Found: 150 × 0.85 = 128, missed: 22; Alarms: 128 ÷ 0.159 = about 800, of which about 670 are false

Why the published sensitivity and specificity do not fit this group

The 85% and the specificity of 96% that the authors name beside it cannot both hold in this group. Together they would make 24 of 100 alarms right, and not 16. With the 85%, a specificity near 93% would fit. If the sensitivity is lower instead, more than 22 are missed (our calculation, because the table with the values of each group was not available to us).

The authors see the best use of the network in ruling out the disease [Holste et al. 2023, Discussion], because more than 99% of its negative answers were right. This number needs a comparison. A test that calls everybody healthy misses all 150 ill people, and 98.5% of its answers are still right. The useful number is therefore the share of the ill people who are missed, 15 of 100 at a sensitivity of 85%. Where the disease is more frequent, a negative answer is worth less: if 30 of 100 people were ill, about 6 of 100 negative answers would be wrong (our calculation with 85% and 93%). Severe cases with a low flow had been excluded from the training and the tests. In a later look at 44 of them, the network recognised a share of 0.727 [Holste et al. 2023, Model generalization to paradoxical low-flow, low-gradient AS], or 73%.

The authors name the lack of a prospective study [Holste et al. 2023, Discussion] as a limit. The study was paid for by a public agency [Holste et al. 2023, Funding]. Two of its authors founded a health company and share a patent application [Holste et al. 2023, Disclosure of Interest], which they call unrelated to this work. A third has provisional patents [Holste et al. 2023, Disclosure of Interest] in this field, and a fourth received fees from two makers of medical devices [Holste et al. 2023, Disclosure of Interest], both of which sell artificial valves.

This network and the models of this lecture have opposite strengths. It has been compared with the judgement of doctors in thousands of examinations from other hospitals, which none of the physical models here has. In return, it only answers the question for which it was trained. It gives no pressure and no stiffness, and it cannot say what would happen after a treatment. For a decision that is already made today by reading an image, it is the closer competitor.

**To remember.** For a question that experts answer by looking at an image, compare a physical model with a network that has learned from the experts. A physical model is needed where a treatment or another state has to be predicted, or where no measurements exist from which a network could learn. It then has to be tested against a measurement of the quantity that it computes.

## 6. Summary

**In short.** Images show how the heart moves, and a stiffness, a force, or a pressure follows from the movement only if a force of known size is added. Learned models of the muscle, of the pump, and of the valves inherit this condition. They make the computation faster or more detailed, and in the studies of this lecture they were compared almost only with simulations.

- **Stiffness and pressure.** If all stiffness constants and the filling pressure are doubled, the same picture results. This is exact for every law with a common factor, at any size of the deformation, if the shape without pressure is the same and no other force of fixed size acts. An image fixes the ratio of stiffness to pressure if the shape without pressure is known, and otherwise not even this. For the made-up patient, 142 mL fit normal muscle at 8 mmHg and muscle twice as stiff at 16 mmHg.
- **The measured volunteer.** With five assumed pressures from 8 to 16 mmHg, the fit to one heart was equally good each time. The five fits gave different constants for the same images. The single constants moved up and down, as they also do between fits at one pressure, and by the curves of the authors the stiffness along the fibres generally rose with the pressure.
- **What removes the ambiguity.** A pressure measured in the patient during the scan, or another known force on the relaxed muscle, fixes the common factor. The shape without pressure remains an assumption: with 70 mL instead of 80 mL, the stiffness of our model ventricle is halved. A second image without a pressure narrows down the form of the law only.
- **A law found by a network.** In one volunteer, it followed the images 34% more closely than a law with one fitted constant and 28% more closely than one with as many terms, on the images used for the fit. It did not reproduce excised tissue, and the law of excised tissue did not reproduce the living heart.
- **Contraction and scar.** In a simulated block and with a wrong law, the displacement was right to within 1% and the stiffness wrong by 16% when the data had no noise. With the most noise, the displacement was worst at 10.6% and the stiffness seemed best at 2.6%. The ratio of two stiffnesses within one heart, such as scar against healthy muscle, does not depend on the pressure. Their difference in kPa does.
- **The pumping heart.** A small network reproduces simulations of one patient’s heart with an error of 2 to 6%. The shape is fixed inside it. A new patient requires new simulations, 107 days on 512 processor cores for as many as in the study if they run one after another, or a model over many shapes, which does not exist in this work.
- **Valves.** At a narrowed valve, the measured speed of the blood gives the pressure difference. It depends on the flow as well, so that a low value at a low flow does not exclude a severe narrowing. A PINN overestimated the pressure loss by 59 to 280% in fast flow through a flat valve. An operator for the leaflets was accurate on shapes that it knew, and the leak itself is not reported.
- **A network without physics.** On ultrasound films from other hospitals, it recognised severe narrowing with an area under the curve of 0.94 to 0.95. At a share of 1.5% ill, 84 of 100 alarms were false. The authors recommend it for ruling out the disease. If the sensitivity of 85% that they give for all groups together holds here, 15 of 100 ill people are missed. Calling everybody healthy would already give 98.5% right negative answers.

**What does a learned model add to the decision in the example?** With the 142 mL and without a pressure, a learned heart model adds nothing that could decide on the referral, and neither does a classical one. Indirect signs from ultrasound help to classify the pressure as elevated or not, without measuring it, and a network trained on catheter measurements might do so too. None of the studies in this lecture tested such a network. A learned heart model could make a measured pressure more useful: once the pressure is known and a shape without pressure is assumed, a fast fit can give the stiffness of the muscle and a map of its differences. Whether treatment improves with this knowledge has not been tested in the studies of this lecture.

## 7. Open questions

- **How accurate is a computed stiffness in patients?** None of the studies of heart models in this lecture compares a stiffness from images with a catheter measurement in the same patients. The study in rats shows that such a comparison is possible, with measures from images instead of a model. In patients it could be made in those who receive a catheter for another reason.
- **How small can the pressure measurement be?** A known pressure difference between two states would set the scale. It is open whether a difference that ultrasound can estimate would be accurate enough, and how its error passes into the stiffness.
- **Which part of the difference between living and excised muscle belongs to the tissue?** The comparison in §2 changed the person, the state of the tissue, and the kind of deformation at the same time. A study that separates them would need images and tissue from the same heart, for example images of a heart before a transplantation and samples of the same heart afterwards.
- **Can a model of the whole heart cover many shapes?** The authors of the copy in §4 propose descriptions of the shape as an additional input. We found no test of such a whole-heart model on an unknown patient among our sources.
- **Can a learned model predict the leak of a valve?** For this, the area of contact and the remaining opening would have to be reported and compared with a measurement. Small overlaps of the leaflets would have to be excluded by the construction of the network and not only counted afterwards.

## 8. Check yourself

**Explain**

1.  A colleague says: “With a sharper MRI scanner, the stiffness of the heart muscle could be computed without a catheter.” Which part of the statement is right, and which is wrong?
2.  In the volunteer of §1, the constant $a_f$ falls from 6.9 to 4.3 kPa when the assumed pressure rises from 14 to 16 mmHg. Does this contradict the rule that a higher pressure requires a stiffer muscle?

**Estimate**

3.  A program reports a stiffness of 3.0 kPa for a patient, computed with a filling pressure of 10 mmHg. A catheter then shows 18 mmHg. Which stiffness follows, and which conditions do you need for this?
4.  Ultrasound shows a jet of 3.5 m/s at the aortic valve. Which pressure difference belongs to it at this moment? In another patient the speed is twice as high. What happens to the pressure difference?
5.  A network with a sensitivity of 85% and a specificity of 93% is applied to 10,000 people, of whom 1.5% have a severe narrowing of the valve. How many alarms are right, and how many are false?

**Diagnose**

6.  A paper reports that a network found the stiffness of simulated tissue with an error of 2%. In the same table, the displacement is wrong by 11% for this case, and by 1% in a case in which the stiffness was wrong by 15%. What do you suspect, and what do you ask for?

**Decide**

7.  A clinic wants to use a program that computes the stiffness of the heart from MRI, in order to avoid catheter examinations in breathless patients with a normal ejection fraction. The program takes the pressure from a formula that contains the filled volume. What do you advise?

**Research**

8.  Your group can add one item to a study with MRI of the beating heart: a second scan after an infusion that fills the heart more, or a pressure measured with a catheter during the first scan. The aim is the material law of the muscle. Which one do you choose, and what does the other one add?

Answers

1.  A sharper image gives more points and more exact stretches, which helps with the form of the law and with differences between regions. The size of the stiffness remains open, because twice the stiffness at twice the pressure gives the same stretch at every point. Even the ratio of the two is known only if the shape without pressure is. The catheter supplies the pressure, and no image quality replaces it.
2.  No. The exponent $b_f$ rises at the same time from 3.4 to 8.8, so that the fibres become stiff more quickly when they are stretched. With the two constants of the fibres alone, the law for 14 mmHg gives the larger stress until the fibres are about 14% longer than without load, and the law for 16 mmHg beyond it. The rule says that all stiffnesses double with the pressure if the exponents stay the same. Here the exponents changed, so that no single constant has to rise.
3.  3.0 × 18 ÷ 10 = 5.4 kPa. The conditions are that the catheter pressure belongs to the same state of filling as the image, which a measurement on another day does not guarantee, that the other loads were zero or scale as well, that the same shape without pressure is used, and that the exponents are kept. If the program had also fitted the exponents, the calculation holds for the law with the same exponents, and another fit can give other numbers with a similar curve.
4.  ½ × 1,060 × 3.5² = 6,490 Pa, or 49 mmHg. At twice the speed, the pressure difference is four times as large. The formula neglects friction, the speed before the valve, and the pressure that is regained behind it. To compare the two valves one would also need the flow, because a smaller flow through the same opening gives a lower speed.
5.  150 people are ill, of whom about 128 are found. Of the 9,850 others, 7% or about 690 receive a false alarm. Of about 817 alarms, 16% are right. This is close to the 0.159 of the study in §5. About 22 ill people are missed. Of the negative answers 99.8% are right, but calling everybody healthy would already give 98.5%.
6.  Two errors probably cancel, for example those of a wrong law and of the noise, or the good value is an accident of the training. The best value occurs where the movement is described worst. Ask for a test with data from another law than the one in the network, for all levels of noise, and for the spread over several trainings.
7.  Advise against it as a replacement for the catheter. Take a normal heart, and one that is twice as stiff and filled at twice the pressure. Both have the same shape with and without pressure, so the formula gives them the same pressure, and the program reports the same stiffness for both. The patients for whom the question is asked are those in whom the pressure may differ from the average. The program could be tested in patients who receive a catheter anyway, by a comparison of the computed with the measured pressure and stiffness.
8.  The pressure, if the size of the stiffness is part of the aim, since the second scan leaves the common factor open even if both images are perfect. The shape without pressure has to be assumed with either choice. The second scan adds information about the exponents, because it shows the muscle at larger stretches. The best design has both, with the pressure measured in both states. If the catheter records the pressure during the whole filling while the images are taken, the first scan alone already gives several pairs of pressure and stretch. If only the form of the law or the ratio between regions matters, the second scan can be the better choice.

## 9. Limits of the evidence

**In short.** Most results come from simulated tissue or from one to three healthy volunteers, and were obtained by the developers of the methods. Our own calculation uses a sphere. The strongest evidence of the lecture in number of patients belongs to a network without physics.

- **Few hearts.** The study of the assumed pressure varied it for one of three volunteers. The law found by a network rests on one volunteer, the copy of the whole heart on one patient, and the operator for the valves on 25 shapes, all of which it had seen.
- **Simulated data.** Stiffness, contraction, and scar were recovered from data that a solver had computed. Real data also contain errors of the tracking and of the shape, and an unknown law. Only the experiment with the wrong law approaches the last of these.
- **Authors testing their own work.** This applies to all learned methods of this lecture. The law from one volunteer, the estimate from real images, and the operator for the valves are preprints.
- **Our model ventricle is a sphere.** It shows how the pressure enters, with numbers of the right size. It cannot reproduce the volumes of the real ventricle at other pressures. The exact doubling does not depend on the sphere. The other numbers, such as the effect of 70 instead of 80 mL without pressure, do, and the 80 mL were chosen by us.
- **The clinical statements** come mostly from clinical reviews that report the guidelines, in one place from a commentary on a guideline, and in one from a doctoral thesis. The guidelines themselves were not available to us in full.
- **The comparison in rats** concerns young male animals with a narrowed aorta. Patients with a normal ejection fraction are older and have other diseases at the same time.

**To remember.** Treat the exact doubling in §1 as the most reliable result of this lecture, because it follows from the balance of forces. The percentages of the single studies belong to their own test cases.

Table of evidence

| Result                                                     | Source                          | Kind of evidence                                                           | Cases and check                                                                                                             |
|:-----------------------------------------------------------|:--------------------------------|:---------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------|
| Same fit for five assumed pressures                        | Gao et al. 2015                 | classical fit to MRI, compared with the same images                        | one of three healthy volunteers, no pressure measured                                                                       |
| Stiffness of the chamber from image measures               | Hauge-Iversen et al. 2025       | classical, compared with a catheter                                        | 46 rats (40 with MRI and 43 with ultrasound for the combined measures), fitted and tested in the same animals               |
| Law found by a network in the living heart                 | Martonová et al. 2026, preprint | authors’ own test, compared with the fitted images and with excised tissue | one healthy volunteer                                                                                                       |
| Law found by a network in excised muscle                   | Martonová et al. 2025           | authors’ own test on the training data                                     | published tests of human tissue                                                                                             |
| Stiffness and scar in a block                              | Caforio et al. 2023             | authors’ own test, compared with simulations                               | one block, five trainings for each case                                                                                     |
| Contraction and scar in a cube                             | Höfler et al. 2025              | authors’ own test, compared with simulations                               | one cube, ten starting values, failures counted                                                                             |
| Stiffness and contraction from images                      | Mu et al. 2025, preprint        | authors’ own test, compared with simulations                               | eight simulated hearts, two real ones without a reference                                                                   |
| Copy of the whole heart                                    | Salvador et al. 2024            | authors’ own test, compared with simulations                               | one patient’s shape, five test simulations                                                                                  |
| Flow through a narrowed valve                              | Du Toit and Laubscher 2023      | authors’ own test, compared with a solver                                  | one flat valve with four openings and two flows                                                                             |
| Leaflets of the valves                                     | Koohy et al. 2026, preprint     | authors’ own test, compared with simulations                               | 22 shapes and three diseased ones, none unknown                                                                             |
| Severe narrowing on ultrasound films                       | Holste et al. 2023              | retrospective, compared with doctors’ reports                              | 3,072 examinations from other hospitals of the same network and 4,226 from another state, share of severe cases set to 1.5% |
| Doubling of pressure and stiffness, needs of a new patient | ours                            | calculation                                                                | made-up patient, sphere, published constants and times                                                                      |

**To remember.** Look in the last column for the number of independent hearts, not for the number of simulations. Many simulations of one shape count as one heart when the question is a new patient.

## Further reading

- Gao et al. (2015): a readable account of a fit to MRI, with its assumptions, the test of five pressures, and an open discussion of what cannot be found (Gao et al. 2015).
- Caforio et al. (2023): the experiment with the wrong law, and the comparison of two ways of training (Caforio et al. 2023).
- Lazarus et al. (2022): how to find out which constants of the muscle law an image determines (Lazarus et al. 2022).
- Desai et al. (2026): a clinical review of severe narrowing of the aortic valve without symptoms, with the trials on early treatment (Desai et al. 2026).
- Gaspardone et al. (2026): a clinical review of the leaking mitral valve, with the measures of its severity (Gaspardone et al. 2026).
- cm6 and cm7 in the series on computational cardiovascular modelling: the laws of heart muscle, and a ventricle in a closed circulation. Background module M6 §5, §6, and §8 for energies, constant volume, and fibres.
- pn6 §7: the cost of the valve operator and a checklist for reported speed. Lecture 2: the electrical activation of the heart.

## References

- Caforio et al. 2023. Physics-informed Neural Network Estimation of Material Properties in Soft Tissue Nonlinear Biomechanical Models. https://arxiv.org/abs/2312.09787
- Creegan et al. 2026. The diagnosis and subclassification of heart failure with preserved ejection fraction: a review. https://pmc.ncbi.nlm.nih.gov/articles/PMC13031184/
- Desai et al. 2026. A Contemporary Approach to the Management of Asymptomatic Severe Aortic Stenosis. https://pmc.ncbi.nlm.nih.gov/articles/PMC13163651/
- Du Toit and Laubscher 2023. Evaluation of Physics-Informed Neural Network Solution Accuracy and Efficiency for Modeling Aortic Transvalvular Blood Flow. https://www.mdpi.com/2297-8747/28/2/62/pdf?version=1681465367
- Gao et al. 2015. Parameter estimation in a Holzapfel-Ogden law for healthy myocardium. https://www.maths.gla.ac.uk/~xl/PE-online.pdf
- Gaspardone et al. 2026. Mitral Regurgitation in Contemporary Practice: From Diagnosis to Management. https://pmc.ncbi.nlm.nih.gov/articles/PMC13540021/
- Hauge-Iversen et al. 2025. Non-invasive estimation of left ventricular chamber stiffness using cardiovascular magnetic resonance and echocardiography. https://pmc.ncbi.nlm.nih.gov/articles/PMC12182815/
- Holste et al. 2023. Severe aortic stenosis detection by deep learning applied to echocardiography. https://pmc.ncbi.nlm.nih.gov/articles/PMC11004929/
- Höfler et al. 2025. Physics-informed neural network estimation of active material properties in time-dependent cardiac biomechanical models. https://arxiv.org/abs/2505.03382
- Koohy et al. 2026. A Physics-Conditioned Neural Operator for Generalization of Atrioventricular Valve Mechanics across Pressure and Tissue Properties. https://arxiv.org/abs/2609.23826
- Lazarus et al. 2022. Sensitivity analysis and inverse uncertainty quantification for the left ventricular passive mechanics. https://pmc.ncbi.nlm.nih.gov/articles/PMC9132878/
- Le Gall 2021 (thesis). Coupling data measured in operating theatre with patient-specific biomechanical model of heart and vessels to augment haemodynamic monitoring of patients undergoing general anaesthesia.. https://hal.science/tel-03501138v1/file/main.pdf
- Martonová et al. 2025. Discovering dispersion: How robust is automated model discovery for human myocardial tissue?. https://pmc.ncbi.nlm.nih.gov/articles/PMC12618453/
- Martonová et al. 2026 (preprint). Constitutive discovery in the living human heart. https://www.biorxiv.org/content/10.64898/2026.07.11.737831v1.full.pdf
- Mu et al. 2025. IMC-PINN-FE: A Physics-Informed Neural Network for Patient-Specific Left Ventricular Finite Element Modeling with Image Motion Consistency and Biomechanical Parameter Estimation. https://arxiv.org/abs/2506.20696
- Nolte and Bertoglio 2022. Inverse problems in blood flow modeling: A review. https://pmc.ncbi.nlm.nih.gov/articles/PMC9541505/
- Salvador et al. 2023. Real-time whole-heart electromechanical simulations using Latent Neural Ordinary Differential Equations. https://arxiv.org/abs/2306.05321
- Salvador et al. 2024 (latent ODE). Whole-heart electromechanical simulations using Latent Neural Ordinary Differential Equations. https://pmc.ncbi.nlm.nih.gov/articles/PMC11009296/
- Zakeri and Nabeebaccus 2026. Heart failure with preserved ejection fraction (HFpEF): Diagnosis and management for the general physician. https://pmc.ncbi.nlm.nih.gov/articles/PMC13356613/
- Zancanaro et al. 2026. 2025 ESC/EACTS Valvular Guidelines: imaging perspective over a new treatment direction. https://pmc.ncbi.nlm.nih.gov/articles/PMC12871073/
