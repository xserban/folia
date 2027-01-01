# Adaptation of a trained model to a new case

Source: https://xserban.github.io/folia/pde-foundation-models/posts/fm2-adaptation/ · Version 0.28 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Painter et al. 2006, The rigid tube model], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a model that was trained on simulated cases can be used for a new hospital, a new kind of vessel, or a single patient, and what is lost when it is trained further. The lecture builds on Lecture 1, which explains pretraining and when it helps.*

## Introduction

Suppose that a hospital uses a network which predicts the wall shear stress of an artery from its image. The network was trained on many simulated arteries and works well there. In a second hospital its errors are twice as large. Someone proposes to simulate a few arteries of the new patients and to continue the training with them. This is often done, and it is only one of several possibilities. It costs simulations, and afterwards the network may be worse for the patients of the first hospital.

This lecture is about the choice between these possibilities. Changing a trained model, or its use, so that it serves a case for which it was not trained is called *adaptation* here. The word includes ways in which no weight of the network changes. The choice is often presented as a question about the network: how many weights to train, and which. The lecture starts from the other side and asks what the new setting supplies. It may be a known quantity that the model never received, measurements of the case, the differential equation, a few solved cases, or access to the old training data. Each of them allows something different.

**Running example.** The lecture uses the family of carotid arteries of this series. The vessels are straight, with radii from 3 to 5 mm, a viscosity of 3.5 mPa·s, and steady flow. In a first group of patients every artery carries 6 mL/s. In a second group the flow grows with the size of the vessel. A model has learned the wall shear stress of the first group from the radius alone, and it is then used in the second. Both groups are made up and describe no patient or dataset. The model has a single weight and is no neural network, and a formula gives the exact answer, so every error can be calculated. Such an example can explain why a method works or fails. It is no evidence that the method works for a trained network. It also hides the main difficulty of real patients, the shape of their vessels.

Beside the example stand published studies. The main one treats aneurysms of brain arteries, which are bulges of the vessel wall. Elhadidy et al. trained a network on one group of simulated aneurysms and then adapted it to three further groups, one after the other (§7). A second study adapts a network to a leaking heart valve with the velocity measured in one plane (§3).

**Outline.** The background section recalls fine-tuning, the difference between a solved case and a measurement, and the formula for the wall shear stress. §1 lists what a new setting can supply. The next sections take these kinds of information in turn: a missing input (§2), measurements of the case (§3), the equation (§4), and a few solved cases (§5). §6 examines what is lost in the old setting and how old data limit the loss. §7 applies all this to the aneurysms. Whether pretraining on many physical systems helps at all is the subject of Lecture 1. Here a pretrained model is given.

**To remember.** Before a trained model is changed, ask what the new setting supplies. The answer limits the choice of the method, and in some cases no weight has to change.

## Background: fine-tuning, solved cases, and wall shear stress

**In short.** Fine-tuning continues the training of a finished network with cases of a new setting. A solved case contains the complete answer, whereas a measurement contains only a part of it, for the case at hand. The wall shear stress of a straight artery grows with the flow and falls steeply with the radius.

### Training that continues

Pretraining is the first training of a network, usually on many simulated cases. Fine-tuning continues from the weights reached there, with cases of a new setting. A network *trained from scratch* starts from random weights and sees only the new cases. It is the control for every claim that the earlier training was useful. A pretrained network may have learned one kind of physics, for example flow in aneurysms, or many kinds. Only the second is called a foundation model in this series.

A new setting causes errors because of a distribution shift: the cases differ from those in the training. The inputs may be different, for example other shapes. The relation between input and output may be different too, for example because the same vessel now carries another flow. This second kind is harder to notice, because each input looks familiar.

### Solved cases and measurements

Three kinds of data have to be kept apart.

| Kind of data | Contains                                                                     | Example                                         |
|:-------------|:-----------------------------------------------------------------------------|:------------------------------------------------|
| Solved case  | input and complete output for one case of the new setting                    | a vessel with its simulated flow field          |
| Measurement  | a part of the output, or a quantity that depends on it, for the case at hand | the velocity in one plane of a patient’s vessel |
| Input alone  | input without any output                                                     | the shape of a vessel that nobody has simulated |

A solved case usually comes from a numerical solver, and it teaches the network something about *other* cases. A measurement belongs to the case that is to be predicted. Papers often call a solved case a *label*.

### Wall shear stress of a straight artery

The wall shear stress $\tau_w$ is the friction force of the blood on each unit of area of the vessel wall. For steady Poiseuille flow in a straight, rigid tube with radius $R$, flow $Q$, and viscosity $\mu$ it is

$$
\tau_w = \frac{4\mu Q}{\pi R^3}.
$$

It follows from two results of Painter et al.: the flow is $\pi G R^4/(8\mu)$ [Painter et al. 2006, The rigid tube model] and the force on the wall is $GR/2$ for each unit of area [Painter et al. 2006, The rigid tube model], where $G$ is the drop of pressure for each unit of length. Eliminating $G$ gives the formula. The derivation is in the background module M5 §6.

An artery of the first group with a radius of 4 mm and a flow of 6 mL/s has a wall shear stress of 0.42 Pa. At the same flow, a radius of 3 mm gives 0.99 Pa and a radius of 5 mm gives 0.21 Pa.

> **Calculation.** Wall shear stress at 3 and at 5 mm, flow 6 mL/s: 4 × 0.0035 Pa·s × 6 × 10⁻⁶ m³/s ÷ (π × (0.004 m)³) = 0.418 Pa at 4 mm; × (4 ÷ 3)³ = 0.990 Pa at 3 mm; × (4 ÷ 5)³ = 0.214 Pa at 5 mm

A pulsating flow has a different value at every moment. Its average size over one heartbeat is called the time-averaged wall shear stress, abbreviated TAWSS. It is the quantity predicted in the aneurysm study.

**To remember.** A solved case teaches a model about other cases, and a measurement corrects the case at hand. In a straight artery the wall shear stress depends on radius *and* flow, so the radius alone does not determine it.

## 1. What the new setting supplies

**In short.** Five kinds of information can be available for a new setting: a known quantity, measurements of the case, the equation, a few solved cases, and old training data. Each enters at a different place, as an input, as a correction of the output, or in the training. A measurement can work without any change of the weights, and so can a known quantity if the model was trained with it as an input.

Consider the hospital of the introduction again. Its engineers could ask their colleagues many questions about the network. A more useful first question concerns the new patients: what do we know about them that the network does not use? The table lists the possible answers. It is our summary, and the sections give the reasons. The last column names the test that each way needs before the adapted model is used.

| The new setting supplies                               | How it can be used                                                                       | Do weights change?                                                                          | Main condition                                                         | What tests it                                                                                             |
|:-------------------------------------------------------|:-----------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------|
| A known quantity that separates old and new cases (§2) | as an additional input                                                                   | no, if the model was trained with this input, otherwise yes                                 | the training varied it enough to show its own effect                   | solved cases that combine the inputs as the new patients do, for example a small artery with a large flow |
| Measurements of the case (§3)                          | to correct the output, or as a target of training                                        | no, or for this case only                                                                   | the measuring process is known, and the measurement is accurate enough | a second measurement at another place that was not used, compared before and after the correction         |
| The equation and inputs without solutions (§4)         | equation loss in the training, or a correction of a single prediction (see Lecture 3 §5) | yes in the training, no in the correction                                                   | the output contains the variables of the equation                      | solutions or measurements of a few new cases, because a small residual is not a small error               |
| A few solved cases (§5)                                | fine-tuning of all weights or of a small part                                            | yes, unless the model was trained to receive solved examples as an input (see Lecture 1 §1) | the cases show how the new setting differs                             | further solved cases, kept back from the training and from every choice, beside a network from scratch    |
| Old training cases (§6)                                | mixed with the new ones                                                                  | yes                                                                                         | the old cases may be kept and shared                                   | a fixed set of test cases from each earlier setting                                                       |

The rows do not exclude each other. The study of the heart valve in §3 combines a measurement with old training cases, and training with an equation can be combined with solved cases. Old cases and a few new ones can together teach the model an input that it did not have before (§2). The rows differ, however, in what they can teach. A corrected output serves one prediction, and training with cases of the new setting serves the later patients there. A measurement in one patient says little about the next one, whereas measurements in many patients show how the new setting differs. The equation says nothing about a flow at the inlet that nobody has measured.

The last row is of another kind than the others, because old data do not show how the new patients differ. They protect what the model already knew. Whether this protection is needed depends on the use of the model: a network that will only ever serve the second hospital may forget the first. Old cases can still be useful there, because they can keep the network plausible where a few new cases give no information (§6).

**Figure 1.** The five kinds of information enter at different places of the same trained network. Grey parts keep their weights, green parts are trained, and the ochre arrow shows where the information enters. *Try:* go through the five kinds and observe which of them leave the entire network grey. *Simplified:* a known quantity needs no training only if the network was trained with it as an input, real methods combine several kinds, a measurement can also be used for training (§3), and the equation can also correct a single prediction.

**To remember.** List the available information before choosing a method, combine what is available, and plan the test together with the method. A measurement can be used without new training, and so can a known quantity that the model already receives as an input. The equation, solved cases, and old cases act through training in this lecture. Two exceptions are treated elsewhere: an equation that corrects a single prediction (see Lecture 3 §5), and a model that receives solved examples as an input (see Lecture 1 §1).

## 2. A missing input

**In short.** A model that knows only the radius cannot serve two groups of patients whose flow differs. Retraining moves the error from one group to the other. A model that was trained with the flow as an input serves both, and no weight changes. This requires that the flow is known for each patient, and that it varied enough in the training to separate its effect from that of the radius.

### Retraining moves the error

In the first group every artery carries 6 mL/s. The wall shear stress is then proportional to $R^{-3}$. In the second group the mean velocity is the same in every vessel, so the flow is proportional to $R^2$ and the wall shear stress to $R^{-1}$. Both groups agree at a radius of 4 mm. The model receives only the radius and has one weight $w$:

$$
\tau_w = 0.418\ \mathrm{Pa}\cdot\left(\frac{R}{4\ \mathrm{mm}}\right)^{w}.
$$

Training on the first group gives $w=-3$, which is exact there. In the second group this model is wrong. For a radius of 3 mm it predicts 0.99 Pa, although the flow there is only 3.4 mL/s and the correct value is 0.56 Pa. At 5 mm it predicts 0.21 Pa instead of 0.33 Pa.

> **Calculation.** The same vessels in the second group: flow 6 × (3 ÷ 4)² = 3.38 mL/s at 3 mm, and 6 × (5 ÷ 4)² = 9.38 mL/s at 5 mm; wall shear stress 0.418 × 4 ÷ 3 = 0.557 Pa, and 0.418 × 4 ÷ 5 = 0.334 Pa; the old model gives 0.990 and 0.214 Pa, errors of +78% and −36%

To compare groups, one number for each is needed. We use the relative $L^2$ error: the root mean square of the error over all radii from 3 to 5 mm, divided by the root mean square of the correct values. For the old model in the second group it is 39%.

> **Calculation.** Error of the old weight in the second group: difference between the curves of the weights −3 and −1, squared and averaged over radii from 3 to 5 mm, evenly spread in ln(R); divided by the average square of the correct wall shear stress, then the square root; = 38.9%

Now the model is retrained on the second group. Its weight becomes $w=-1$, and the error there disappears. In the first group, however, the same model now has an error of 31%. The error was not removed. It moved to the other hospital. If both groups are used in equal parts, the weight settles between them, at $-2$ if the differences of the logarithms are minimised, and the model is about 17% wrong in each. No choice of the weight serves both groups, because the same radius has two correct answers. More patients do not change this, and neither does a network with more weights, as long as the radius is its only input.

> **Calculation.** Error of the new weight in the first group: the same measure, with −1 as the weight of the model and −3 as the correct one; = 31.1%

> **Calculation.** One weight for both groups: equal shares of both groups in the training, squared differences of the logarithms: w = (−1 − 3) ÷ 2 = −2; error 17.0% in the first group and 17.6% in the second

**To remember.** Two groups that need different answers for the same input cannot be served by one model with that input. Retraining then only decides how the error is divided between the groups.

### The flow as an input

The formula for the wall shear stress shows what is missing. In logarithms, with $\tau_0 = 0.418$ Pa, $Q_0 = 6$ mL/s, and $R_0 = 4$ mm, it reads

$$
\ln\frac{\tau_w}{\tau_0} = \ln\frac{Q}{Q_0} - 3\,\ln\frac{R}{R_0}.
$$

A model of this form receives radius *and* flow. Its two coefficients, 1 and −3, are the same for both groups. For the artery with 3 mm and 3.4 mL/s it gives 0.56 Pa, the exact value. Nothing is retrained, nothing is forgotten, and nobody has to say to which group a patient belongs.

> **Calculation.** Flow as an input, 3 mm, second group: ln(τ/τ₀) = ln(3.375 ÷ 6) − 3 × ln(3 ÷ 4) = −0.575 + 0.863 = 0.288; τ = 0.418 Pa × e^0.288 = 0.557 Pa, the exact value

**Figure 2.** One weight cannot serve two groups, whereas the flow as an input can. The broad lines are the correct wall shear stress of the first group and of the second, the thin line is the model. *Try:* start with the model trained on the first group, retrain it on the second, and then give it the flow. Repeat this with a flow proportional to $R^3$. *Simplified:* a formula with one or two weights stands for a network, and all errors come from the missing input, none from training.

Giving a model a description of the setting as an additional input is called *conditioning* in machine learning. Imaging offers a published example. CardioMM reconstructs heart images from fast scans, and it receives a short text on the scanner and the scan. It was tested on participants from centres it had never seen, without further training [Wang et al. 2025c, Generalization capability across external centers]. The box at the end of §3 gives the results, together with a caution: the text is only a small part of the reason for its accuracy.

**To remember.** If a known quantity separates the old cases from the new ones, make it an input. One set of weights can then serve both, once it was trained on cases in which this quantity varies.

### When this works

The example is favourable, because the law is known and simple. For a network three conditions have to be met.

- **The training shows the effect of the quantity.** A network trained only at 6 mL/s has seen one value of the flow. Adding a second input to it teaches nothing, because no case shows what the flow does. Our model avoids the problem only because its form was taken from the formula. Different values alone are not sufficient either. In the second group the flow varies from 3.4 to 9.4 mL/s, but always with $R^2$. A model that was trained on this group alone can be exact there although it ignores the flow and uses only the radius, and in the first group it is still 31% wrong. The training should therefore include vessels of similar radius with clearly different flows, over the range in which the network will be used (see pn2 §5 in the series on physics-informed networks). Radius and flow may be related, as long as their effects can be told apart. How much variation is enough cannot be said in general. It has to be tested with solved cases that combine the values as the new patients do, for example a small artery with a large flow.
- **The quantity is known for each patient.** Flow can be measured, for example by ultrasound, and the measurement has an error. In our formula, 10% too much flow makes the wall shear stress 10% too high, and a radius that is 5% too small makes it 17% too high. [Calculation: Errors of the inputs: wall shear stress is proportional to the flow: 10% more flow gives 10% more; radius 5% too small: 1 ÷ 0.95³ = 1.17, so 17% too high] The new input is useful if the error it brings is smaller than the error it removes. This has to be judged for each group: in the first group the old model was exact, and a wrong flow only adds an error.
- **It is the quantity that separates the groups.** If the patients of the second hospital also have vessels of another shape, the flow removes only a part of the error.

An input can also be added later. The network is then trained again, on old and new solved cases together. In the formula, the old cases fix the coefficient of the radius, and a single new case at 3 mm then gives the coefficient of the flow. A network needs more cases, because the form of its dependence on the flow is not given.

> **Calculation.** Adding the flow later: old cases: the flow is always 6 mL/s, so ln(Q ÷ Q₀) = 0 and only the coefficient of the radius acts, −3; new case at 3 mm: (0.288 − 0.863) ÷ ln(3.375 ÷ 6) = −0.575 ÷ −0.575 = 1, the coefficient of the flow

A missing input can be recognised before any further training. Look in both groups for cases with nearly equal inputs and clearly different correct answers. If the answers differ by more than their own uncertainty, additional weights will not help.

**To remember.** Conditioning replaces retraining only if the quantity is known for each patient and the original training varied it enough to separate its effect from that of the other inputs. It is best planned when the training cases are designed.

## 3. Measurements of the case

**In short.** A measurement in one patient can correct the prediction for this patient. If the measuring process is known, the output can be corrected directly and no weight changes. The measurement can also serve as a target of training for this one case. Both ways improve what the measurement determines. In a study of a leaking heart valve, the error fell strongly in the plane used for the training. More than 3 mm away from it, the error fell strongly only where it was a global one, namely a wrong direction of the jet, and at some places it became larger.

### Correcting the output

Suppose that the exact relation between the true field and the measured values is known. The measured values then follow from any candidate field by a calculation. If the output of the network does not reproduce them, it can be changed until it does, or until it comes close enough if the measurement has an error of its own. This step is called data consistency. It uses the measurement at the time of prediction and leaves the network as it is.

Magnetic resonance imaging (MRI) is the clearest case. The scanner does not record an image. It records values of the Fourier transform of the image, and a fast scan records only a part of them. In the network CardioMM, steps of a network alternate with steps that restore the recorded values. At the recorded positions the result is a compromise between network and measurement, and at all others the network decides alone [Wang et al. 2025c, Section 2.4 Physics-informed data consistency module]. If another scan records other positions, the step changes with it, and no training is needed for this. The box below gives the details.

Three conditions limit the method. The relation between field and measurement has to be known, as it is for the Fourier transform. The error of the measurement has to be considered: if a prediction is 5% wrong and the measurement 10%, exact agreement with the measurement can make the result worse, so it should be followed only in part. And the correction acts only on what was recorded. Whatever the scan did not record still comes from the network and from its training cases.

**To remember.** A measurement with a known measuring process can correct an output without new training, and it deserves as much weight as its accuracy allows. The part that was not measured remains a prediction of the network.

### Training on the measurement of one case

A measurement can also be used as a target: the training continues for a short time until the output agrees with the measured values of this patient. The weights change, and they then belong to this case. The method is called *test-time adaptation*.

Hoffmann et al. studied it for a leaking mitral valve, through which blood flows back in a jet. Their study used no patients. The valve was represented by plates with an opening, mounted in a laboratory model of the heart. A DeepONet (see pn2 §4 in the series on physics-informed networks) was trained on simulations of nine openings [Hoffmann et al. 2026, II.1 CFD-based Synthetic Dataset, ‘II.1.1 Geometry and Computational Domain’]. It receives the velocity in one plane and predicts the velocity in the volume. For a new opening the training was continued with the velocity in this plane as the target. The old simulations stayed in the training, a protection that §6 explains, and the adaptation took between 10 minutes and 1.5 hours [Hoffmann et al. 2026, II.4 Training Strategy].

The reference has to be named with care. For two new openings the authors compared the result with *their own simulation* of the same opening, which they call synthetic ground truth. The plane given to the network was taken from this simulation as well [Hoffmann et al. 2026, II.4 Training Strategy]. This allows errors to be computed everywhere in the volume, and no error of a measurement enters. The following table therefore shows results under ideal conditions. For four openings they compared it with velocities *measured* in the laboratory with a laser and particles in the fluid (particle image velocimetry). Two of the four had been in the training as simulations [Hoffmann et al. 2026, III.2 Application to Experimental Data], and a third is one of the two new openings. For three of the four only one plane was measured [Hoffmann et al. 2026, II.2 Experimental Dataset], so errors in the volume could be checked for a single opening. Their errors are divided by the standard deviation of the velocity, so that 100% is the error of a prediction that always gives the mean.

| Opening and reference          | Place               | Before | After | Most similar training case |
|:-------------------------------|:--------------------|:-------|:------|:---------------------------|
| Largest drop shape, simulation | in the plane        | 46%    | 6%    | 40%                        |
|                                | more than 3 mm away | 62%    | 52%   | 51%                        |
| Bent slot, simulation          | in the plane        | 41%    | 6%    | 41%                        |
|                                | more than 3 mm away | 75%    | 76%   | 76%                        |

The values are those of the authors’ second table [Hoffmann et al. 2026, Table 2]. The last column uses no network: it takes the training case whose plane is most similar to the given one. In the plane, the adaptation removed most of the error. Away from it, the result was no better than this lookup. The authors conclude that away from the plane the network mainly identifies the closest training case [Hoffmann et al. 2026, III.1 Validation on Synthetic Data, ‘III.1.3 Role of the training database and a second o…]. For the bent slot the adaptation even did harm further out. From about 5 mm on, the adapted network was worse than before [Hoffmann et al. 2026, III.1 Validation on Synthetic Data, ‘III.1.2 Decay away from the supervised plane’], by up to 22 percentage points, because it increased the velocity of a jet that it predicted too wide. The authors did not train a network from scratch on the plane, and the lookup takes the role of the control.

The artery shows how a fit to one place can harm the others. Take the model with one weight in the first group, where it is exact, and fit it to a single value of the wall shear stress, measured at a radius of 3.9 mm and 5% too high. The weight changes from −3 to −4.9. The disagreement with the measurement disappears, and at 3 mm the model is now 74% too high. A small correction at one place was extended to all others.

> **Calculation.** Fit to one place: measured: 0.418 × (3.9 ÷ 4)⁻³ × 1.05 = 0.473 Pa; weight: ln(0.473 ÷ 0.418) ÷ ln(3.9 ÷ 4) = −4.9; at 3 mm: (3 ÷ 4)^−4.93 × 0.418 = 1.72 Pa instead of 0.99 Pa, 74% too high

**To remember.** After such an adaptation, the good agreement in the plane is no evidence for the rest of the volume, because the plane was the target of the training. The rest can even become worse. Check the result at places that were not used, before and after the adaptation.

### What a measurement determines

One further opening gave a different result. The jet of this valve was directed to one side, which no training case had shown. It was also the only opening with laboratory measurements in several planes. The comparison covers five moments early in the contraction of the heart and the two velocity components in the planes. Before the adaptation the error was above 250% in every plane. Afterwards it was 9% in the plane used, 23% at a distance of 2 mm, and 54% at 6 mm [Hoffmann et al. 2026, Table 3]. The authors explain the difference by the kind of error. Here the network had the wrong direction of the jet in the entire volume [Hoffmann et al. 2026, III.2 Application to Experimental Data, ‘III.2.1 Reconstruction in and around the supervi…], and one plane shows the direction. For the two simulated openings of the table, the width and the outer layers of the jet were wrong, and the plane does not show them.

The artery shows the same distinction. In a straight, rigid vessel, the velocity measured in one plane gives the flow, and the same flow passes through every other plane. In this model one plane then corrects the entire vessel, and with it a wrong assumption on the group of the patient. Suppose now that the vessel narrows from 4 to 3 mm further downstream. The measured plane is unchanged, but by the formula for a straight tube the wall shear stress in the narrowing is 0.99 Pa instead of 0.42 Pa. The formula holds only where the velocity profile has become a parabola again, far behind the change of radius. In a short narrowing the stress depends on the place and on the shape of the narrowing, and this formula does not give it. The plane fixes the flow and says nothing about the shape elsewhere.

> **Calculation.** A narrowing that the measured plane does not show: the same 6 mL/s pass through both places; from 4 to 3 mm: 0.418 × (4 ÷ 3)³ = 0.990 Pa, 2.4 times as much

The example can be stated in general. Let $x$ be the complete state of a vessel, its shape and its flow, and let $H(x)$ be what the instrument would show for it, here the velocity in one plane. The straight vessel and the narrowed one are two states with the same $H(x)$. A method that uses only the measured value has to treat them alike. The conservation of mass does not separate them, and neither does the complete equation, because both flows are possible. A second plane at the narrowing separates them, and so does an image of the shape. The training cases can only make one of the two more probable. Lecture 3 §3 uses the same $H$ to steer a generative model by a measurement.

An error that the plane does not show needs further information. A longer training on the same plane does not supply it. For the largest drop shape, between 100 and 1,600 steps, the error away from the plane changed by less than 5 percentage points [Hoffmann et al. 2026, D.1 Additional training and adaptation runs]. A suitable training case can supply it. When the authors left an opening of middle size out of the first training, the adaptation to its plane recovered only about 40% of what was lost away from the plane [Hoffmann et al. 2026, D.1 Additional training and adaptation runs]. A second measurement can supply it too. In a test with simulated values for the largest drop shape, a second plane, perpendicular to the first, reduced the error at the places outside both planes from 55% to 39% [Hoffmann et al. 2026, Abstract], and for the bent slot it fell from 71% to 59%. The authors call this test idealised, because the second plane had no noise and no error of position [Hoffmann et al. 2026, III.1 Validation on Synthetic Data, ‘III.1.3 Role of the training database and a second o…].

A final result of the study shows how easily an adaptation is credited with too much. The volume of blood that flows back in one beat is the quantity of interest to a physician. Laboratory values of it exist for two openings. After the adaptation the prediction agreed well with them, 37.5 against 35.1 mL and 42.8 against 44.9 mL. Before the adaptation, however, it was already 36.0 and 43.1 mL. The agreement does not come from the adaptation [Hoffmann et al. 2026, III.2 Application to Experimental Data, ‘III.2.2 Integral quantities’], as the authors state themselves. It does not come from the simulations of these two openings either. They were in the training, but they gave markedly higher values [Hoffmann et al. 2026, III.2 Application to Experimental Data, ‘III.2.2 Integral quantities’], 45 and 57 mL. The authors attribute the agreement to the measured plane that the network receives as its input [Hoffmann et al. 2026, III.2 Application to Experimental Data, ‘III.2.2 Integral quantities’]. The comparison is not exact, because the laboratory values come from another series of measurements under other driving conditions [Hoffmann et al. 2026, III.2 Application to Experimental Data, ‘III.2.2 Integral quantities’].

For the two openings of the table, the reference is the simulation. The bent slot reached its value: the volume rose from 53 to 61 mL, and the simulation gives 61 mL [Hoffmann et al. 2026, Table 2]. For the largest drop shape it rose only from 43 to 52 mL, against 86 mL in the simulation. In repeated runs, too, it stayed 30 to 40% too low [Hoffmann et al. 2026, V Conclusion].

**To remember.** A measurement corrects global errors that it reveals, such as a wrong flow or a wrong direction of a jet. Local structure at other places needs further measurements. Report the value before the adaptation beside the value after it.

MRI: k-space, coils, and data consistency

**What is recorded.** An MRI scanner records the spatial Fourier transform of the image, called k-space. The centre of k-space describes the coarse structure of the image, the outer part the fine detail. Several receiver coils record at the same time. Each coil sees the nearby part of the body more strongly, which is described by its sensitivity map. For one coil the measurement is therefore

$$
y = M\,F\,(S\,x) + \text{noise},
$$

where $x$ is the image, $S$ the sensitivity map, $F$ the Fourier transform, and $M$ the mask that selects the recorded positions.

**Why a part is missing.** The recording of k-space takes time, and the patient has to hold the breath. An accelerated scan therefore records only a part. The acceleration factor compares the complete number of positions with the recorded one. Many images then agree with the recorded values, and a choice between them needs additional knowledge. A trained network supplies it from its training images.

**The correction.** Let $\hat y$ be the k-space of the present estimate and $\lambda_\mathrm{dc}$ a positive weight. The step returns

$$
y_\mathrm{new} = \begin{cases}\dfrac{\lambda_\mathrm{dc}\,y + \hat y}{1+\lambda_\mathrm{dc}} & \text{at recorded positions,}\\[2mm] \hat y & \text{elsewhere.}\end{cases}
$$

A large weight trusts the measurement, a small one the network, which is reasonable if the measurement contains much noise. The form is ours, written for a single coil. The published equation places the weight at the term of the network, so its weight is $1/\lambda_\mathrm{dc}$, and in the training it starts from 1 [Wang et al. 2025c, Section 2.4 Physics-informed data consistency module].

**What is known and what is learned.** The mask and the Fourier transform are known for every scan. The sensitivity maps are not, and CardioMM estimates them with a network of its own [Wang et al. 2025c, Section 2.3 Text-aware image de-aliasing module] from the centre of k-space, which is always recorded completely. Only the first part of the measuring process is thus exact.

**To remember.** In MRI the pattern of the scan and the Fourier transform are known, so the recorded values can be enforced for any new pattern. The unrecorded part of k-space is supplied by the training.

CardioMM: one network for many scanners

**Data and network.** Wang et al. collected data from 1,504 participants in 13 centres [Wang et al. 2025c, MMCMR-427K is a comprehensive CMR k-space database], with field strengths from 0.55 to 5.0 T. For training they used 789 participants from eight of the centres [Wang et al. 2025c, Database preparation]. The network alternates a learned step that removes artefacts with the data consistency of the previous box. A text encoder, whose weights stay fixed, turns two short descriptions into numbers: one of the patient and the scanner, one of the pattern and the acceleration. Each learned step has a part that analyses the image and a part that rebuilds it. The texts enter only the second part, so that the first treats all images alike [Wang et al. 2025c, CardioMM is a CMR reconstruction foundation model].

**New centres.** No network was retrained for the centres outside the training. The comparison at usual field strengths includes four of the five centres outside the training [Wang et al. 2025c, Generalization capability across external centers]. It covers 321 participants [Wang et al. 2025c, Generalization capability across external centers]. The table gives the peak signal-to-noise ratio in decibels, where larger is better.

| Centre | PromptMR | same network without text | CardioMM |
|:-------|:---------|:--------------------------|:---------|
| SHQT   | 38.01    | 38.24                     | 38.87    |
| SHSX   | 35.44    | 35.53                     | 36.09    |
| EJHS   | 33.26    | 33.99                     | 34.55    |
| UKSK   | 31.71    | 32.00                     | 32.28    |

These are averages from the authors’ supplement [Wang et al. 2025c, Supplementary Note 4. More results of generalization capability across external centers]. CardioMM was better than PromptMR by 0.57 to 1.29 dB, and better than its own copy without text by 0.28 to 0.63 dB. PromptMR is an earlier network that learns its descriptions from the data [Xin et al. 2023, Abstract]. At the fourth centre only finished images existed, so the authors made the k-space from them [Wang et al. 2025c, Database preparation]. The measurements that the network had to respect there were thus synthetic (Wang et al. 2025c).

> **Calculation.** Differences in PSNR at the four centres: against PromptMR 0.86, 0.65, 1.29, 0.57 dB; against the same network without text 0.63, 0.56, 0.56, 0.28 dB

**What the text adds.** On test data from the training centres, the text improved the result by 0.68 dB [Wang et al. 2025c, Ablation study], a reduction of the mean squared error by about 15%. The comparison does not isolate data consistency, because the learned rivals use it as well.

> **Calculation.** From decibels to mean squared error: 1 − 10^(−0.068) = 14.5% lower

**Ejection fraction.** The ejection fraction is the share of its blood that the left ventricle pumps out in one beat, and it is itself a percentage. At 8-fold acceleration, the value from CardioMM’s images was compared with the value from the complete scan of the same person, for 355 participants [Wang et al. 2025c, Clinical applicability of automated imaging phenotyping for diagnostic support] from all centres, including those of the training. The correlation was 0.977, the mean difference 0.58 percentage points, and 95% of the differences are expected between −6.5 and +7.6 points [Wang et al. 2025c, Clinical applicability of automated imaging phenotyping for diagnostic support]. The conventional method SENSE had a correlation of 0.60 and a mean difference of 16 points [Wang et al. 2025c, Clinical applicability of automated imaging phenotyping for diagnostic support]. It was used here beyond its range, since it typically supports only up to about 3-fold acceleration [Wang et al. 2025c, Compared methods]. The comparison shows that SENSE fails at 8-fold acceleration. It does not show how the two compare in ordinary clinical use.

**Readers and limits.** Five radiologists rated images of 168 participants [Wang et al. 2025c, Reader study for qualitative assessment], also from all centres. They judged the overall quality of CardioMM’s and PromptMR’s images almost alike, with 4.43 and 4.40 of 5 points [Wang et al. 2025c, Supplementary Table 9 \| Reader study across seven centers, using three undersampling patt…]. All fast scans were made afterwards, by deleting values from complete scans [Wang et al. 2025c, Database preparation], and the authors ask for a prospective test in clinical work [Wang et al. 2025c, Discussion and conclusion]. The clinical side of this study is discussed in hc8 §2 of the cardiovascular series.

**To remember.** CardioMM served new centres without new training. The recorded data and the broad training set were common to the learned methods compared, and the text accounts for an improvement of less than 1 dB.

## 4. The equation in place of solutions

**In short.** If the equation of the new setting is known, a network can be trained on it without solved cases. This requires that the output contains the quantities in the equation, that the grid resolves them, and that the inputs of the new setting and the conditions at the wall, the inlet, and the outlet are known or can be determined from measurements. Published tests on simple equations succeeded without a single solved case of the new setting. In two of them a network trained from scratch in the same way did worse.

The first lecture of the series on physics-informed networks (pn1) trains a network on the residual of an equation, that is, on what remains when its output is inserted. The same loss can be used in fine-tuning. A pretrained network receives inputs of the new setting, for which nobody has computed a solution. Its output is inserted into the equation, and the training reduces the residual. Only the solutions are saved in this way. The inputs still have to resemble those of the new setting.

### What the output has to contain

Take an artery of the second group with a radius of 3 mm. A model that predicts the velocity over the cross-section can be tested with the momentum balance, in which the pressure gradient $G$ and the friction cancel:

$$
\frac{\mu}{r}\frac{\mathrm d}{\mathrm dr}\left(r\,\frac{\mathrm du}{\mathrm dr}\right) + G = 0 .
$$

The correct flow of 3.4 mL/s needs a gradient of 371 Pa/m. A model that still assumes 6 mL/s gives a velocity that would need 660 Pa/m. With the known gradient inserted, 289 Pa/m remain, and training can reduce them. The balance alone is not sufficient. If 0.05 m/s is added to the correct velocity everywhere, it is still exactly fulfilled, but the flow is 4.8 instead of 3.4 mL/s. Zero velocity at the wall therefore has to be trained as well or built into the network. Moreover, the method works only if $G$ is known for the new patients. A model that receives the radius alone can satisfy the balance for *any* gradient, and the equation does not reveal which one is right. The missing input of §2 is still missing. Measurements of the velocity could supply it, because an unknown constant can be sought together with the field (see pn1 §3 in the series on physics-informed networks).

> **Calculation.** Pressure gradient at 3 mm for two flows: 3.38 mL/s: 8 × 0.0035 × 3.375 × 10⁻⁶ ÷ (π × (0.003 m)⁴) = 371 Pa/m; 6 mL/s: 660 Pa/m; residual of the momentum equation 289 Pa/m, or 78% of the true gradient

> **Calculation.** Flow after adding a constant velocity: 0.05 m/s × π × (0.003 m)² = 1.41 mL/s; 3.38 + 1.41 = 4.8 mL/s

A model whose only output is the wall shear stress cannot be tested in this way, because the velocity does not appear. For a straight tube there is an exception, since the balance of forces gives $\tau_w = GR/2$ directly. For the vessel of a patient no such formula exists. The network of the aneurysm study in §7, for example, turns images of a contrast agent into a map of the averaged wall shear stress. Neither is a variable of the Navier–Stokes equations, so its output alone gives no residual.

A second condition concerns the grid. The equation holds for the true flow and not for coarse averages of it. Farazpay and Bora trained networks from scratch, with and without the residual of the equation, on five one-dimensional equations. On fine grids the residual helped in the nonlinear problems. On the coarsest grids, which did not resolve the solution, the error was five to six times larger than with a general penalty on the network [Farazpay and Bora 2026, Section 3.4 The benefit reverses under nonlinear under-resolution] for two of the equations, Burgers’ equation and the Korteweg–de Vries equation. Even the correct values on the coarse grid violate the equation. It is our inference that the same caution applies to flow images of a scanner, whose picture elements are often large compared with the layer of slow blood at the wall.

A balance of forces on a whole piece of the vessel asks less of the grid, because it contains no second derivative (see pn1 §4 in the series on physics-informed networks).

In steady flow through a straight vessel, the pressure difference between the two ends of a piece, times the cross-section, equals the friction on its wall. For 1 cm of the artery with 3 mm radius, both are 0.105 mN. If the pressure at the outlet is taken only 1 Pa too low, the pressure pushes with 0.133 mN, and the balance is violated by 27%. The balance thus shows that pressures and friction do not fit together. It does not show which of them is wrong. The friction still requires the slope of the velocity at the wall, which a coarse grid resolves poorly. In a pulsating flow or a vessel of varying shape, the acceleration of the blood and the momentum that enters and leaves have to be added.

> **Calculation.** Forces on 1 cm of the artery with a radius of 3 mm: Pressure: 371 Pa/m × 0.01 m = 3.71 Pa, times the cross-section of 28.3 mm² = 0.105 mN; Friction: 0.557 Pa × 2π × 3 mm × 10 mm = 0.105 mN; Outlet pressure 1 Pa too low: 4.71 Pa × 28.3 mm² = 0.133 mN, 27% more than the friction

**To remember.** Before training on the equation, check three things: the output contains its variables, the grid resolves the solution, and the quantities in the equation and the conditions at the wall, the inlet, and the outlet are known for the new cases or are determined by additional measurements.

### Published tests

Four studies adapted a pretrained network that serves many inputs by training it on the equation. All use simulated reference solutions of simple problems, and in each the authors tested their own method.

| Study and problem                                                                | Solved cases of the new setting  | Result with pretraining                                                                                                       | Network from scratch, trained on the same equation                                                                                                  |
|:---------------------------------------------------------------------------------|:---------------------------------|:------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------|
| Zhu et al. 2025, Burgers, wave, and diffusion–reaction equation in one dimension | none                             | error about 1% [Zhu et al. 2025a, Section 4.5 Downstream task: Solving unseen PDE families by zero-shot physics-informed fi…] | several percent                                                                                                                                     |
| Herle et al. 2026, light in waveguides, two random seeds                         | none                             | 14% and 21% [Herle et al. 2026, Abstract]                                                                                     | 32% and 30%                                                                                                                                         |
| Song et al. 2026, eight problems in two dimensions                               | none, but the values at the edge | the smaller error on all eight                                                                                                | between 1.2 and more than 10 times the error [Song et al. 2026, Section 4.3 Ablation Studies], but with all weights trained instead of a small part |
| Medvedev et al. 2026, Poisson equation                                           | one                              | as good as the same pretrained network with at least 32 solved cases and no equation                                          | only a network of another design, without the further inputs                                                                                        |

(Zhu et al. 2025a) (Herle et al. 2026) (Song et al. 2026) (Medvedev et al. 2026)

The first two rows are proper comparisons: only the starting weights differ. In both, the new equations had not been part of the pretraining. For Zhu et al., however, it had contained close relatives. The diffusion–reaction equation of the test differs from three equations of the pretraining [Zhu et al. 2025a, Table 1] only in the reaction term. The network of Herle et al. had been pretrained on flows [Herle et al. 2026, Section 2.2 Label-free electromagnetic adaptation, ‘Forward propagation’], and it was adapted with 384 inputs without solutions [Herle et al. 2026, Section 2.2 Label-free electromagnetic adaptation, ‘Forward propagation’]. In the study of the third row, seven of all eleven problems had equations that were new to the network [Song et al. 2026, Section 4.1 Setup]. Of the eight in the row, by the overview of the authors [Song et al. 2026, Table 10], four had a new equation, one a partly new one, and three a known one. The networks there were also trained on the values at the edge of the field at all times [Song et al. 2026, Section 3.1 Problem Formulation], which are a small part of the solution.

The first two rows do not say that the new setting was free of cost. The network of Zhu et al. had been trained before on 100 solved cases of each of ten other equations, and on these equations themselves [Zhu et al. 2025a, Section 4.5 Downstream task: Solving unseen PDE families by zero-shot physics-informed fi…], and for each new equation it received 50,000 inputs without solutions [Zhu et al. 2025a, Section 4.5 Downstream task: Solving unseen PDE families by zero-shot physics-informed fi…].

The last row is easily misread. Both sides of the comparison start from the same pretrained network, and the Poisson equation was new to it [Medvedev et al. 2026, Abstract]. The row therefore does not show what the pretraining contributes. One solved case together with the equation reached the accuracy of at least 32 solved cases without it [Medvedev et al. 2026, Section 5 Results and Discussion, ‘Interpolation Performance’]. The two networks did not receive the same information, however. The first was also given a practically unlimited number of new inputs, drawn from another and more varied family than the test cases of this comparison [Medvedev et al. 2026, Section 4.1 Datasets, ‘Physics-informed Training’]. The gain therefore comes from the equation *and* from these inputs. The authors name the variety of the inputs as a reason [Medvedev et al. 2026, Section 5 Results and Discussion, ‘Interpolation Performance’] themselves. In a second test, on inputs of the varied family, this network had the smallest errors with one solved case, but there it had been trained on inputs of the same kind as the test cases [Medvedev et al. 2026, Section 5 Results and Discussion, ‘Extrapolation Performance’], whereas the others had not. When many solved cases were available, the network trained on them alone had the smallest error, but a larger residual [Medvedev et al. 2026, Section 5 Results and Discussion, ‘Interpolation Performance’].

The equation is no remedy in every case. In the study of the heart valve, adding the conservation of mass to the adaptation made the predictions worse [Hoffmann et al. 2026, II.4 Training Strategy]. Kotchourko et al. used the equation in a different place, in the *pretraining*, and fine-tuned with solved cases. On equations not seen before, the networks pretrained in this way needed much fine-tuning and were not consistently better than networks trained from scratch [Kotchourko et al. 2025, Section 5.3 Shifting Focus to Unseen PDEs]. On the equations of the pretraining, with slightly changed constants, they needed fewer solved cases [Kotchourko et al. 2025, Section 5.2 n n -Shot Generalization and Noise Robustness, ‘Generalization to new physics’]. Lecture 1 §5 describes this study.

A small residual is, finally, not a small error. It shows that the output agrees with the stated equation at the tested points (see pn1 §5 in the series on physics-informed networks).

**To remember.** The equation can replace solved cases for simple simulated problems. A fair comparison counts the inputs as well as the solved cases, and it includes a network trained from scratch on the same equation.

## 5. A few solved cases

**In short.** A few solved cases of the new setting allow fine-tuning. They have to come from the region where the new setting differs from the old one. Training only a small added part protects the old skill if this part is used for the new setting only. It needs little storage, but in several studies it was less accurate than training all of them. Whether the pretrained network was useful can be judged only beside a network trained from scratch on the same cases.

### Which cases to solve

The model of the first group is to be adapted to the second with one solved case. If this case is an artery of 3 mm, its wall shear stress of 0.56 Pa gives the weight −1 exactly. If the case is an artery of 4 mm, it gives nothing. Both groups have the same value there, the old model is already right, and every weight fits. One case was enough because the model has only one weight and the correct form. A network has no such guarantee.

> **Calculation.** The weight from one solved case: R = 3 mm, τ = 0.557 Pa: ln(0.557 ÷ 0.418) ÷ ln(3 ÷ 4) = −1.0; R = 4 mm, τ = 0.418 Pa: ln(1) ÷ ln(1) = 0 ÷ 0, so every weight fits

A new case is informative where the old model is wrong. The errors of the old model on a few test cases of the new setting therefore show where to simulate next. A few new cases should still cover the rest of the range, so that the network does not become worse there, and the final test needs cases that were not used for this choice. A test set with arteries of 4 mm only would report no error at all in our example.

### How many weights to train

The largest change is *full fine-tuning*, in which all weights are trained. Several methods change less. They keep the pretrained weights fixed (*frozen*) and train a small part that is added for the new setting. This part may be an additional layer or a small correction of each weight matrix. The corrections are often restricted to a low rank, which means that they are written as a product of two thin matrices. This method is called LoRA.

In the example the frozen weight is −3. A second weight $\delta$ is added for the second group only, so that its model uses $-3+\delta$. Training gives $\delta=2$. The first group keeps its exact model, because nothing in it has changed. In return, somebody has to know to which group a patient belongs.

**Figure 3.** An added part changes the model for the new group only. Above, the frozen network in grey and the added part in green. Below, the wall shear stress of the second group (broad line), the frozen model, and the model with the added weight. *Try:* move the added weight until the error of the second group disappears, and read the error of the first group. *Simplified:* the scheme shows one added layer beside the network, and the curves come from a formula with one frozen and one added weight.

A small part is cheaper to store, but it is not always as accurate. Zhang et al. adapted a pretrained network with a billion weights to compressible flows in three dimensions. The first two of them start from random fields and differ in the Mach number, the ratio of the velocity to the speed of sound.

| What was trained              | Share of the weights | Error, flow at Mach 1 | Error, flow at Mach 0.1 | Error, turbulent flow |
|:------------------------------|:---------------------|:----------------------|:------------------------|:----------------------|
| LoRA                          | 1.4%                 | 0.64                  | 0.62                    | 0.68                  |
| The authors’ own added layers | 1.9%                 | 0.53                  | 0.46                    | 0.45                  |
| All weights                   | 100%                 | 0.54                  | 0.40                    | 0.24                  |

These are relative errors from the authors’ table [Zhang et al. 2025c, Table 2]. At Mach 1, the best small part was as good as full fine-tuning. For the turbulent flow, it had almost twice the error. All errors in the table are large, and the table contains no network trained from scratch. The order of the methods is not fixed either. On a network of another design, a transformer, LoRA had a smaller error than simple added layers [Zhang et al. 2025c, Section 5.3 Discussions], and full fine-tuning was again clearly best.

**To remember.** Compare the accuracy of a small added part with that of full fine-tuning on the same cases, because it can be clearly worse.

### The control: a network from scratch

Suppose that an adapted network has an error of 4%. This number does not show whether the pretraining was useful. A network trained from scratch on the same new cases may do equally well, and an added part may be large enough to learn the task alone. The authors of the study of wings in Lecture 1 §5 tested both on their own network. It had been pretrained on simulated flow around airfoils of other shapes. The error of the lift with 1,000 solved cases was as follows.

| Network                                               | Mean error of the lift coefficient |
|:------------------------------------------------------|:-----------------------------------|
| Pretrained, all weights fine-tuned                    | 0.039                              |
| Pretrained and frozen, with an added part of 5%       | 0.041                              |
| Trained from scratch                                  | 0.054                              |
| Never pretrained and frozen, with the same added part | 0.112                              |

The mean size of the coefficient in the test was 0.56 [Bhargav et al. 2026, Appendix E Source-family generalization and zero-shot transfer], so the errors are between 7 and 20% of it. The last row is the informative one. The same added part on a frozen network with random weights was worse than training from scratch [Bhargav et al. 2026, Section 3 Results, ‘(Q2) What the pretrained representation supplies’]. The good result of the second row therefore comes from the pretrained weights. The table rests on one selection of the training cases, and 1,000 solved cases are far more than a hospital would simulate.

> **Calculation.** Errors as shares of the mean size: 0.039, 0.041, 0.054, 0.112 ÷ 0.56 = 7%, 7%, 10%, 20%

The table helps to keep four questions apart that a single error mixes.

- **The unchanged model.** Is any adaptation needed? Here it was. Before the fine-tuning, the error of the pretrained network was 0.88 of the mean size of the coefficient, hardly better than predicting no lift at all [Bhargav et al. 2026, Section 2 Experimental setup, ‘Zero-shot accuracy: the shift is real’].
- **The value of the pretrained weights.** The first and the third row answer this, 0.039 against 0.054, and for the frozen network the second and the fourth.
- **The price of the restriction.** With a small trained part the error was 0.041 instead of 0.039, so the restriction cost little in this case.
- **The simple rival.** No row shows whether a method of another kind would have been as good.

The evaluation sheet in Lecture 1 §7 adds what a complete report contains beside the errors: the inputs, the split, the reference, and the cost.

For blood vessels, we found three studies with such a control in the papers that we hold. Two of them treat coronary arteries of patients (Suk et al. 2025) (Sun et al. 2025) and are told in Lecture 1 §7. In one of them, the local radius as an additional input raised the share of correctly assigned points of the wall from 42 to 51% without any pretraining [Suk et al. 2025, Table 2], whereas the pretraining alone raised it to 46%. Better inputs are therefore worth a test before a longer pretraining, as §2 suggests.

The third study concerns the flow in an aneurysm, and it compares the time of training. Cruz-González et al. trained networks on the flow equations alone, each for one steady flow in an idealised aneurysm of the abdominal aorta. For seven velocities at the inlet, they compared networks trained from scratch [Cruz-González et al. 2026, 5.1.4. Transfer Learning for Accelerating the Training Process] with networks that started from the weights for another velocity. On one graphics card of the type NVIDIA RTX A6000 [Cruz-González et al. 2026, 5. Results], the latter needed 6 to 7 hours instead of 10 to reach the same loss [Cruz-González et al. 2026, 5.1.4. Transfer Learning for Accelerating the Training Process], not counting the training of the network from which they started. Their velocity error was larger for the three lowest velocities, equal for the next, and smaller for the three highest, for example 1.0% against 0.9% at the lowest and 3.0% against 3.6% at the highest. A classical solver needed about 3 minutes for such a flow [Cruz-González et al. 2026, 5.2.2. DeepONets Vs PI-DeepONets]. The shape was the same in all cases, so the study shows that a nearby solution shortens the training, and nothing about other vessels.

For aneurysms of brain arteries, whose shape differs between patients, we found no such control. Garnier et al. pretrained a network on artificial aneurysms and fine-tuned it on more than 40 simulated flows in 13 real ones [Garnier et al. 2025, Section 1 Introduction], without reporting a network trained from scratch on these cases. Sheng et al., in another study than the one of this name in Lecture 1 §7, pretrained on 984 idealised aneurysms. On shapes that were not idealised, the relative error was 62% without adaptation and 37% after fine-tuning on all these shapes but one [Sheng et al. 2026 (abstract), ¶4]. Only the abstract of this study was available to us. It gives neither the number of these shapes nor a control from scratch. The second study shows that fine-tuning helped a pretrained network, and neither shows that the pretraining was needed. Lecture 1 collects such controls for other problems.

**To remember.** Accept a gain from pretraining only beside a network of the same design and size trained from scratch on the same new cases. In the two studies on coronary arteries the pretrained network was better by some comparisons and not clearly better by others, depending on the inputs or on the measure. Whether the model is worth using is a second question, and for that it must also beat the best simple rival (see Lecture 1 §6).

An added part with physical knowledge

An added part can contain knowledge about the new setting. Hassan et al. adapted networks that predict the water level of coastal floods to new regions. Their added part compares the height of the ground with a learned water level. It uses no equation loss. Added to full fine-tuning, in which all weights are trained, it lowered the error with three solved cases of the new region by 23%, and on average over all numbers of cases by 13% [Hassan et al. 2026, Section 5.2 Few-Shot Transfer, ‘Where the gain comes from’]. When the pretrained network stayed frozen and only a small head was trained, the gain was 12% with three cases and 2% on average. Without any case of the new region, the networks with this part were worse [Hassan et al. 2026, Section 5.2 Few-Shot Transfer, ‘Zero-shot behavior’], probably because the learned water level still belonged to the old region. The authors tested their own method on simulated floods.

**To remember.** Physical knowledge in the added part helped here once at least one case of the new setting was available. Without a case it was a disadvantage.

A small network from a large one

Fine-tuned foundation models can be too large or too slow for use. In distillation a small network, the student, is trained on the outputs of the large one, the teacher. The teacher can produce as many outputs as desired, so a few solved cases go further.

Musekamp et al. fine-tuned a network with 629 million weights on a few simulated flows with and without friction [Musekamp et al. 2026, Section 5 Experiments], continued these flows with it, and trained a network with 174,000 weights on the result. On their hardware, one step of the student took 22 ms instead of 269 ms for 64 cases at once [Musekamp et al. 2026, Table 1], and its error was equal to that of the teacher or smaller. The tasks were selected, however. Only tasks were used on which the teacher was better than the small network trained directly on the few cases [Musekamp et al. 2026, Section 5 Experiments]. In some other settings the small network alone was already better than the pretrained one, and the authors recommend distillation only after a test on held-out cases [Musekamp et al. 2026, Section 5.1 Main Results]. The times compare two networks. They do not compare a network with a solver.

A student learns what the teacher does, including its errors. Outside the range of the teacher’s outputs, neither has been tested.

**To remember.** Distillation makes a good model smaller. First check that the large model is better than a small one trained directly on the same cases.

#### How a low-rank correction works (research level)

A layer of a network multiplies its input by a matrix $W_0$ with $d_\mathrm{out}$ rows and $d_\mathrm{in}$ columns. LoRA keeps $W_0$ and adds a correction of low rank $k$:

$$
W = W_0 + \mathbf B\mathbf A, \qquad \mathbf B\in\mathbb R^{d_\mathrm{out}\times k},\quad \mathbf A\in\mathbb R^{k\times d_\mathrm{in}}.
$$

Only $\mathbf A$ and $\mathbf B$ are trained. They have $k\,(d_\mathrm{in}+d_\mathrm{out})$ entries, for a layer of 64 by 64 with $k=4$ an eighth of the entries of $W_0$. For larger matrices the share is smaller.

> **Calculation.** Entries of a rank-4 update: 4 × (64 + 64) = 512 instead of 64 × 64 = 4,096

At the start, $\mathbf A$ is random and $\mathbf B$ is zero [Hu et al. 2021a, Section 4.1 Low-Rank-Parametrized Update Matrices]. The adapted network therefore begins as the pretrained one. If both were zero, neither would ever change. The gradient with respect to $\mathbf B$ contains the factor $\mathbf A$ and the gradient with respect to $\mathbf A$ the factor $\mathbf B$, so each would be zero as well. A random $\mathbf A$ gives $\mathbf B$ a gradient in the first step.

After the training, $\mathbf B\mathbf A$ can be added to $W_0$, so that the network is as fast as before [Hu et al. 2021a, Section 4.1 Low-Rank-Parametrized Update Matrices]. If the corrections of several groups are to be kept, they are stored separately, and the right one is chosen for each case.

The training itself becomes cheaper too, but by less than the number of weights suggests. In the study of Zhang et al., LoRA trained 1.4% of the weights and needed, for the flows that start from random fields, 15.9 GB of memory, against 25.3 GB for full fine-tuning [Zhang et al. 2025c, Table 2], which is 63%. Fewer gradients and less information for the optimiser have to be stored, whereas the intermediate results of the frozen layers are still needed to calculate the gradients.

> **Calculation.** Memory in the training, LoRA against full fine-tuning: 15.85 GB ÷ 25.27 GB = 0.63

The restriction to a low rank assumes that the necessary change is simple. Whether it is depends on the task. A change of physics may alter many independent directions of a matrix, and then a small $k$ cannot represent it. Zhang et al. give this as the reason for the larger error of LoRA. They examined the changes that full fine-tuning had made for the flow at Mach 1, and by their criterion, nearly every block of the network needed at least 240 of 256 directions [Zhang et al. 2025c, C.9 Spectral Diagnostics of Δ ​ W Delta W after Full-Rank Fine-Tuning, ‘Diagnostics at M…]. The flow at Mach 0.1 gave a similar picture, and for the turbulent flow we found no such examination. The count describes the change that full fine-tuning made. It does not prove that no smaller change would be as good: at Mach 1, the authors’ own added layers, which are small nonlinear networks and no low-rank corrections, reached the error of full fine-tuning with 1.9% of the weights.

**To remember.** A low-rank correction starts exactly at the pretrained network and trains few numbers. It can represent only simple changes, and only an experiment shows whether the new setting needs more.

## 6. Forgetting

**In short.** Training on new cases can destroy what a network could do before. The loss does not appear in the test of the new setting. It has to be measured with cases of every earlier one. Mixing old cases into the training reduces the loss if the inputs distinguish the settings. In one study a share of 1% had a large effect. A separate added part avoids it, if the group of each new case is known.

### The loss is invisible in the new setting

In §2 the retrained model was perfect in the second group and 31% wrong in the first. A report on the second hospital would have shown only success. The same happens in networks, where it is called *catastrophic forgetting*. All weights serve all cases, and the training on new cases changes them without any regard to the old ones.

Mian et al. measured it for Walrus, a foundation model with 1.3 billion weights (see Lecture 1 §7), pretrained on simulations of many kinds of physics. They fine-tuned it on the simulated flow around a cylinder and then tested it on the old tasks. The error for a wave problem was 35 times as large as before, whereas for a magnetised fluid it had hardly changed. The first number needs a comment. The large ratios arose because the errors had been close to zero before [Mian et al. 2026, Section 3 Catastrophic Forgetting & Replay, ‘Catastrophic forgetting is rapid and dataset…]. In absolute terms another task lost most, sound waves in a maze [Mian et al. 2026, Section 3 Catastrophic Forgetting & Replay, ‘Catastrophic forgetting is rapid and dataset…]. The same study adapted the network to *measured* velocities of the same flow and examined how old cases protect it. The authors describe one network, one kind of flow, and one run for each setting, and they cannot say how far the findings carry over [Mian et al. 2026, Appendix A Limitations].

**To remember.** Keep a fixed set of test cases for every earlier setting and repeat it after each training. If these cases are also used to choose settings of the training, such as the moment to stop, they are no longer an independent test, and the final test needs others. Report absolute errors, because ratios can mislead when the old error was very small.

If it is always known to which setting a case belongs, the simplest protection of the old skill is a copy. The old network stays as it is, and the fine-tuned copy serves the new setting. Three steps come before it: test the old network unchanged on cases of the new setting, look for a missing input (§2), and train a network from scratch on the new cases for comparison (§5). The price of a copy is storage, and one more model that has to be maintained. An added part for each setting (§5) does the same with less storage.

The copy protects the old setting only. It can itself forget what a few new cases do not show. It can also be wrong for patients of the new hospital who resemble the first group, in our example by 31%. The name of the hospital is therefore a sufficient label only if it determines how input and output are related. Other methods are needed when one model has to serve all settings, or when the setting of a case is not known.

### Old cases in the training

The first of these methods mixes old cases into the training of the new setting. It is called *replay* or rehearsal.

In the example, replay gives the weight a place between −1 and −3. The numbers hold if the squared differences of the logarithms are minimised, as in §2, and if both groups contain the same radii. The errors are then calculated from the stresses themselves. With a share of 10% old cases, the error of the second group is 3% and that of the first 28%. With a share of 50%, both are about 17%. Replay moves the error between the groups, and cannot remove it, because one weight cannot serve both.

> **Calculation.** Share of old cases in the training and the errors: 10%: weight −1.2, error 28.5% in the first group and 3.3% in the second; 25%: weight −1.5, error 24.4% in the first group and 8.4% in the second; 50%: weight −2.0, error 17.0% in the first group and 17.6% in the second

A network with many weights is in a better position. If its inputs distinguish the settings, it can serve both, and the old cases then show it what must not change. In the study of Mian et al., the network first learned the simulated flow and then the measured one. Without old cases, the error on the simulated flow rose from 0.045 to 0.377. With 1% of old cases in the training it stayed below 0.13 [Mian et al. 2026, Section 3 Catastrophic Forgetting & Replay, ‘Sim replay provides an efficient remedy’]. This is a strong effect of a small share, and it concerns the flow that was simulated just before, not the tasks of the original pretraining.

Hoffmann et al. used the same protection in the study of §3, where the old simulations stayed in the training. Before the adaptation, the error of the main velocity component on one of the old openings was about 12% [Hoffmann et al. 2026, Table 5]. After it, the error was 20 to 23% with the old simulations and 62 to 73% without them [Hoffmann et al. 2026, D.1 Additional training and adaptation runs]. The old simulations thus limited the forgetting and did not prevent it. They also influenced the new openings at places away from the plane. For the bent slot, the error there was 132% without them and 78% with them [Hoffmann et al. 2026, D.1 Additional training and adaptation runs]. For the largest drop shape it was 53% and 51%, almost the same (Hoffmann et al. 2026). In one of two cases, old simulations therefore prevented a much larger error where the new measurement gave no information.

Replay requires that the old cases may be stored and passed on. For data of patients this can be restricted, depending on the rules that apply. For simulated cases the main question is whether the makers of the model have published them.

**To remember.** When a trained model is handed over, a selection of its training cases should come with it, because old cases can be mixed into a later training only if they are available.

### One after the other, or together?

If old and new cases are both available from the beginning, the network can be trained on both together. Rautela et al. compared the two orders for four laboratory flows, around a cylinder, a controlled cylinder, a body that moves with the flow, and a foil [Rautela et al. 2026a, Section 4 Experimental Setup], with networks trained from scratch and two sizes of network, which gives eight comparisons. The old setting is a simulation and the new one a laboratory measurement of the same kind of flow.

- *Judged on both settings together*, joint training was best in all eight. The other ways were simulation only, experiment only, and one after the other. Joint training had an error 39 to 58% below that of the best of them [Rautela et al. 2026a, Section 5.1 Joint training gives the best balanced dual-domain performance].
- *Judged on the measured flows alone*, first simulation and then experiment was best in six of the eight [Rautela et al. 2026a, Section 5.2 Sequential fine-tuning specializes to experiment and forgets simulation].

Both sizes of network agree for every flow, so the second result holds for three of the four flows, which could also be chance.

Both results are consistent. Training on the measurements last fits the network to them, and it forgets the simulation: its error there was 2.5 to 7 times as large as that of a network trained on the simulation only [Rautela et al. 2026a, Section 5.2 Sequential fine-tuning specializes to experiment and forgets simulation]. Which order is better depends on where the model will be used.

**To remember.** Train on old and new cases together if one model has to serve both settings and its inputs distinguish them. If it will be used only in the new one, training on the new cases last can be more accurate there.

## 7. Aneurysms, group by group

**In short.** A network learned the averaged wall shear stress of simulated aneurysms and was then adapted to three further groups with eight cases each. Trained without protection, it lost almost everything it had known about the earlier groups. An added layer for each group prevented this, if the group was known. The study shows forgetting and its prevention. It does not show that the first training was useful for the new groups, because no network was trained from scratch.

### The task and the groups

An intracranial aneurysm is a bulge of an artery of the brain. The wall shear stress in it is difficult to measure in a patient. Elhadidy et al. study whether it can be inferred from the passage of a contrast agent, which computed tomography could show [Elhadidy et al. 2026b, Section 4 Discussion]. Their network is a Fourier neural operator (see pn2 §2 in the series on physics-informed networks). Its input is five images of the concentration in a plane of the aneurysm, and its output is a map of the time-averaged wall shear stress [Elhadidy et al. 2026b, Section 2.2 Dataset, ‘2.2.3 Automated Pipeline’].

All images come from simulations. The aneurysms are idealised shapes with three varied dimensions, and the study has no patients. The 230 simulations form four groups:

- **Group A**, the first training: 200 simulations, from 40 shapes with five inflows each [Elhadidy et al. 2026b, Section 2.2 Dataset, ‘2.2.1 Overview’]
- **Groups B, C, and D**, the new settings: ten simulations each, with ten shapes and one inflow. Shapes and inflows lie outside the range of group A and of each other [Elhadidy et al. 2026b, Section 2.2 Dataset, ‘2.2.1 Overview’]

In each new group, eight simulations were used for training and two for testing. The groups arrived one after the other, and every method was tested on all earlier groups after each step.

In the paper the authors report a score instead of an error, namely $e^{-3\varepsilon/5}$ for a relative $L^2$ error $\varepsilon$. The errors themselves stand in a supplement that we do not hold. The score makes large errors look small. A score of 0.91 is an error of about 16%, and a score of 0.66 one of about 68%. The published scores are averages over ten runs, and our conversions give the error that corresponds to the average score. The average error of the runs is at least as large, because the score falls more and more slowly as the error grows. Where the runs differ much, it can be clearly larger.

> **Calculation.** From score to relative error: score = e^(−3 × error ÷ 5), so error = −(5 ÷ 3) × ln(score); scores 0.985, 0.910, 0.663, 0.192; errors about 2.5%, 16%, 68%, 275%

**To remember.** The new settings of this study are simulated and consist of eight training cases each. Convert the score into an error before judging it.

### What was lost, and what prevented it

Without protection, the network reached the highest score of all methods on each new group and lost the earlier ones. After group B, the score on group A had fallen from 0.985 to 0.663 [Elhadidy et al. 2026b, Section 3.2 Stage 2: Fine-Tuning on Task B]. After the last group, the scores for A, B, C, and D were 0.572, 0.265, 0.192, and 0.864 [Elhadidy et al. 2026b, Table 2]. For group C the score corresponds to an error of about 275%, and the average error is at least as large. This is far worse than a prediction of zero everywhere, whose error is 100%.

> **Calculation.** Errors after the last group, trained one after the other: scores 0.572, 0.265, 0.192, 0.864; errors about 93%, 221%, 275%, 24%

The authors compared ten ways of training. Four of them show the pattern.

**Figure 4.** Each new group damages the earlier ones unless something protects them. A row gives the scores after training on one more group, and a column follows one group through time. A score of 1 means no error. *Try:* start with training one group after the other, read the column of group A downwards, and compare it with the other methods. *Simplified:* the numbers are the authors’ averages over ten runs with two test cases for each new group and run, and the errors below the table are our conversions of these averages, which are lower bounds of the average errors. Of the two versions of replay in the study, the one with the higher average is shown.

- **Penalty on changes.** The method EWC makes it costly to change those weights that were important for earlier groups. It lost less, and it learned the last group least well of all ten methods [Elhadidy et al. 2026b, Section 3.4 Stage 4: Fine-Tuning on Task D].
- **Replay.** A store of up to 18 old simulations [Elhadidy et al. 2026b, Section 2.4 Continual Learning (CL) Algorithms, ‘2.4.4 Replay-Based’] was mixed into the training. This is no small share, because each new group supplies only eight. The last group was learned as well as without protection, with a score of 0.860, and the losses were much smaller. The error on group A still rose from about 2.5% to 29%.
- **An added layer for each group.** The authors’ own method keeps the network of group A frozen and trains one additional layer for each new group [Elhadidy et al. 2026b, Section 2.5 Single-Layer Extension with Fourier Neural Operator (SLE-FNO)], which adds 1.5 to 4.4% to the number of weights [Elhadidy et al. 2026b, Section 2.5 Single-Layer Extension with Fourier Neural Operator (SLE-FNO)]. Nothing is lost by construction (Elhadidy et al. 2026b).

The protection by a frozen network had a price. For group D the score was 0.830, against 0.864 without protection. In terms of the error, this corresponds to about 31% against 24%. Both values are converted from average scores, so they do not prove that the average errors have the same order. The average over all groups was 0.876 for the authors’ method, 0.875 for LoRA, and 0.872 for a third method with a frozen network [Elhadidy et al. 2026b, Section 3.4 Stage 4: Fine-Tuning on Task D]. These differences are far smaller than the scatter between runs, so the study does not show that one of the three is better.

> **Calculation.** Errors after the last group, with protection: one added layer for each group: scores 0.985, 0.898, 0.789, 0.830; errors about 2.5%, 18%, 39%, 31%; replay of 18 stored cases: scores 0.841, 0.854, 0.740, 0.860; errors about 29%, 26%, 50%, 25%

**To remember.** In this study, freezing the first network and adding a part for each group prevented forgetting, as long as the group was known. It cost some accuracy in the last group, and the kind of added part made no visible difference to the average score.

### Which group does a new patient belong to?

The added layers require a decision for each new case. In the main comparison, the group is assumed to be known [Elhadidy et al. 2026b, Section 2.8 SLE-FNO Routing]. In practice the group of a new patient is not known. The authors therefore also tested a classifier that compares the images of a new case with those of each group. It was right in 456 of 460 tests [Elhadidy et al. 2026b, A.4 KPCA-Based Classification: Cross-Validation Results], which sounds excellent. However, 400 of these tests were cases of group A. All four errors concerned group D, where only 80% were assigned correctly [Elhadidy et al. 2026b, A.6 End-to-End Inference]. These 20 tests are based on at most ten different simulations, because the group contains no more. The four wrongly assigned cases were all taken for group A and therefore predicted by the unchanged first network. The score of group D fell from 0.830 to 0.778 (Elhadidy et al. 2026b).

> **Calculation.** Correct choices in 460 tests: four wrong ones: 456 ÷ 460 = 99.1%; all four in group D, with 2 test cases in each of 10 runs: 16 ÷ 20 = 80%

Another wrong choice, which did not occur in these tests, would do more harm than no adaptation. In a separate test without the classifier, the layer trained for group C gave group D a score of 0.014, whereas the unchanged first network reached 0.513 [Elhadidy et al. 2026b, Table 5]. The first of these scores corresponds to an error of about 710%. The second still corresponds to about 111%, and on groups B and C the unchanged network had errors of about 108% and 198%. By this measure it was no better than a prediction of zero on any new group, although the authors call its output a reasonable prediction [Elhadidy et al. 2026b, A.6 End-to-End Inference]. An added layer is valid for its group only, and its output does not show that it was used for another one. How an unfamiliar input can be recognised, also in this study, is described in pn2 §5.

> **Calculation.** Errors on the new groups without a suitable added layer: unchanged first network on B, C, and D: scores 0.522, 0.304, 0.513; errors about 108%, 198%, 111%; layer of group C on group D: score 0.014, error about 710%

The rule of §2 suggests another question. The groups differ in shape *and* inflow. The network receives neither directly and has to infer both from the images of the contrast agent. Would a single network with the inflow as an additional input serve all four groups? The study did not test this, and it would require a first training with a wide range of inflows. The question is ours.

**To remember.** A frozen network with added parts moves the difficulty to the choice of the part. Report for each group separately how often the choice is wrong, and what a wrong choice costs.

### What the study does not show

The study is careful about forgetting. For the question of a hospital, whether to adapt an existing network, four things are missing.

- **No network was trained from scratch on the eight cases.** It remains open whether the first training on group A helped the later groups.
- **No network was trained on all four groups together.** §6 gives a reason to expect that this would be the strongest rival, if the old cases are available.
- **Nothing was measured.** The authors state that the study is restricted to idealised shapes and simulated data without noise [Elhadidy et al. 2026b, Section 4 Discussion]. It contains no patient and no image of a scanner.
- **The test is small, and its preparation is not fully described.** Each run tests two cases of a new group. The settings of each method were chosen by their results in a validation [Elhadidy et al. 2026b, A.1 Hyperparameter Tuning Protocol], but the paper does not say which cases were used for it. It does not say either whether the five simulations of one shape of group A were kept on one side of the split between training and test.

A map of the wall shear stress is, moreover, not yet a statement about risk. Both high and low values have been associated with the growth and rupture of aneurysms [Bozorgpour and Kim 2025, 3.1. Wall Shear Stress (WSS)], and this lecture takes no side. If a network in medical use is adapted again and again, the changes also have to be planned and approved, which is discussed in hc10 §4 of the cardiovascular series.

**To remember.** The study demonstrates forgetting and its prevention in simulated, idealised aneurysms. Whether pretraining helps a new group of aneurysms, and what happens with patients, has not been tested in it.

## 8. Summary

**In short.** The information that a new setting supplies decides how a trained model is adapted. A known quantity belongs in the input, a measurement corrects the case at hand, and the equation, solved cases, and old cases act mainly through training. Each training on new cases needs a test on the old ones, and each claim for pretraining needs a network trained from scratch beside it.

- **A missing input.** If the correct answer differs for the same input, retraining moves the error to the other group. In the example it was 39% in the second group before and 31% in the first group after. A model with the flow as an input has neither error and needs no retraining. For a network, the original training has to vary this quantity enough to separate its effect from that of the other inputs.
- **Measurements.** A measurement improves what it determines. In the study of the leaking valve, the error in the plane used for the training fell from 46% to 6% for one simulated opening. Further away the result was no better than a lookup, and for another opening it became worse. A wrong direction of the jet, by contrast, was largely corrected in the other planes too.
- **The equation.** It can replace solved cases if the output contains its variables, the grid resolves the solution, and the inputs and the conditions at the wall, the inlet, and the outlet are known or can be determined from measurements. The published successes concern simple, simulated problems.
- **A few solved cases.** Solve cases mainly where the old model is wrong. A small added part needs little storage, but it can be clearly less accurate than full fine-tuning.
- **Forgetting.** It is invisible in the test of the new setting. Old cases in the training limit it if the inputs distinguish the settings, and an added part for each group avoids it if the group is known.
- **One after the other or together.** In one study of four laboratory flows, joint training was better for both settings together, and training on the measurements last was better for the measurements alone in three of the four.
- **The control.** A network from scratch on the same cases is needed beside every claim for pretraining, and the best simple rival before the model is used. In one study of coronary arteries, the local radius as an input helped more than pretraining.
- **Aneurysms.** The main study shows forgetting and its prevention in simulated aneurysms. It contains no control from scratch.

## 9. Open questions

- **Does pretraining on simulated flow help with the flow in vessels of patients?** The two controls that we hold for coronary arteries concern pretraining on shapes or with simplified equations, and in both the gain depended on the inputs or on the measure (see Lecture 1 §7). A third control concerns a single idealised aneurysm of the aorta and the time of training. For aneurysms of brain arteries the comparison is missing (§5), although the experiment is simple.
- **How far does a measurement reach?** In the study of the leaking valve the benefit halved within about 3 mm of the plane [Hoffmann et al. 2026, Abstract]. Whether this distance depends on the vessel, the network, or the training cases is not known. For a patient it would decide how many planes have to be recorded.
- **Which old cases should be kept?** Stored cases limited forgetting in all three studies of this lecture that used them. The authors of the aneurysm study did not vary the size of the store and name such tests as future work [Elhadidy et al. 2026b, Section 4 Discussion].
- **Can one network with the right inputs replace several added parts?** §2 shows it for a formula. We hold no study that compares the two for groups of vessels with different shape and flow.
- **How should an adaptation be tested with a single patient?** The measurement used for the adaptation cannot test it. A second, independent measurement is needed, and its cost is rarely discussed.

## 10. Check yourself

**One question.** A model predicts the wall shear stress from the radius of the vessel alone. In a new hospital, patients with the same radius have another flow, and the model is wrong there. One model is to serve both hospitals. Is it enough to retrain it on the new patients?

Answer

No. The same radius now belongs to two values of the stress, one for each flow, and retraining only moves the error from one group to the other. One model for both needs the flow as an input, and training cases in which vessels of similar radius have clearly different flows.

**Explain**

1.  A hospital has two kinds of data from its new patients: ten vessels with a simulated flow field, and the velocity in one plane of each patient, measured by ultrasound. Which of them are solved cases and which are measurements, and what can each be used for?
2.  In the running example, a colleague proposes to collect 1,000 patients of both groups and to train a larger network on the radius alone. Why does the error remain, and what removes it?
3.  A network receives images of a contrast agent and gives only a map of the wall shear stress. Why can it not simply be fine-tuned with the Navier–Stokes equations?

**Estimate**

4.  In a third hospital the flow is proportional to $R^3$, a relation known as Murray’s law, with 6 mL/s at 4 mm. The model of the first group is used for an artery of 3 mm. How large is its error? The model is then retrained on the third hospital. Which weight does it get, and what does it predict for a patient of the first group with 3 mm?
5.  A paper uses the score $e^{-3\varepsilon/5}$ and reports an improvement from 0.80 to 0.90. Which errors correspond to these scores? What does a score of 0.50 mean?
6.  The flow of a patient is measured 10% too high in one plane. Further downstream, the radius of a narrowing is taken 10% too small from the image. How large is the error of the wall shear stress there from each cause, according to the formula for a straight tube?
7.  At the depth Research: a layer of 128 by 128 receives a low-rank correction with $k=8$. How many numbers are trained, and which share of the layer is this? What does the network compute before the first training step?

**Diagnose**

8.  In a new hospital a network predicts the wall shear stress too high for small arteries and too low for large ones. For arteries of average size it is correct. What is the probable cause, and which data do you look at first?
9.  After an adaptation to one measured plane, the error in this plane is 3%. The team concludes that the entire velocity field is now accurate to 3%. What is wrong with the conclusion, and how can it be tested?
10. A company writes that its pretrained model “needs one solved case where others need 32”. Name three questions that you ask before you believe that the pretraining is the reason.

**Decide**

11. A network was trained on simulated arteries with flows between 3 and 10 mL/s and receives radius and flow. A new hospital measures the flow of each patient by ultrasound. Do you fine-tune? What changes if the training contained only a flow of 6 mL/s?
12. A second hospital supplies twelve solved cases. The first hospital continues to use the model, and its training cases were deleted. The hospital of every patient is known. What do you do?
13. Simulations and laboratory measurements of the same valves are available from the beginning. The model will later be used only for measured flows. Do you train on both together or on the measurements last, and how do you decide?

Answers

1.  The simulated vessels are solved cases, because they contain input and complete output. They can be used for fine-tuning, and a part of them for testing. The planes are measurements of the case at hand. They can correct the prediction for the same patient, or serve as a target of a short training for this patient. One of them says little about the next patient. All of them together can test the network in this plane, and they show how the flow in the new hospital differs (Background, §1, §3).
2.  The same radius has two correct answers, so no function of the radius fits both groups. More patients or weights do not change this. The flow as an input removes the error, if it is known for each patient (§2).
3.  The equations contain velocity and pressure, and the network gives neither. Its output alone leaves nothing to insert. One would need a network that predicts velocity and pressure as well, a grid that resolves them, and the conditions at the wall, the inlet, and the outlet (§4).
4.  The flow at 3 mm is 6 × (3 ÷ 4)³ ≈ 2.5 mL/s, and the wall shear stress is 0.42 Pa, as in every vessel of this hospital. The model predicts 0.99 Pa, about 140% too much. After retraining the weight is 0: the radius no longer matters. For the patient of the first group it now predicts 0.42 instead of 0.99 Pa, 58% too little. Over all radii, the errors are 57% before the retraining and 43% in the first group after it (§2).
5.  $\varepsilon = -\tfrac53\ln(\text{score})$. The scores 0.80 and 0.90 mean errors of about 37% and 18%, so the error is halved. A score of 0.50 is an error of about 116%, larger than that of a prediction of zero everywhere (§7).
6.  The wall shear stress is proportional to the flow, so the first error is 10%. It passes unchanged to every place downstream, because the same flow passes through. The second is 1 ÷ 0.9³ ≈ 1.37, or 37% too high. For errors of the same percentage, the radius matters more than the flow (§2, §3).
7.  8 × (128 + 128) = 2,048 numbers, an eighth of the 16,384 entries. Before the first step the correction is zero, so the network computes exactly what the pretrained one computes (§5, Research part).
8.  The flow probably grows with the size of the vessel in this hospital, whereas it was fixed or grew less in the training. The input then lacks the flow. Look at the measured flows against the radii, and compare them with those of the training cases. Check the radii as well: if the images show small arteries too small and large ones too large, the pattern is the same (§2).
9.  The plane was the target of the training, so its error is no test. Away from the plane the output is determined by the training cases, and an error of the shape or of the jet can remain there or even grow. Test it with a second plane that was not used, and compare it with the prediction before the adaptation (§3).
10. For example: Was a network of the same design trained from scratch on the same data? Did the model receive the equation or further inputs without solutions? Had the pretraining used solved cases of similar problems? Do the others have the same design and size, and were they adapted equally well? On which problem and by whom was it measured (§4, §5)?
11. First test the network without any training on some solved cases of the new hospital, with the measured flow as the input. If this succeeds, there is no need for new weights. It can fail although each flow lies in the training range: the shapes may differ, a small artery with a large flow may never have occurred in the training, or the ultrasound may be inaccurate, since an error of 10% in the flow passes on to the result. If the training contained only 6 mL/s, the network has not learned the effect of the flow. Then it has to be trained again, on the old cases and new solved cases with other flows, or the known dependence on the flow has to be built in (§2).
12. First test the old network unchanged on the twelve cases, and ask whether a missing input explains the errors. If training is needed, keep the old network for the first hospital, and adapt a copy for the second. As the hospital is always known, no model has to serve both, but patients of the second hospital who resemble the first group need a separate test. Compare full fine-tuning with a small added part, and both with the unchanged network and with a network trained from scratch on the same cases. Use cross-validation, because there are only twelve. With so few cases a small difference between the methods decides nothing. Then prefer the smaller change, and test it on further patients (§2, §5, §6).
13. For measured flows alone, training on the measurements last was better in six of eight comparisons, that is, for three of four flows. Try both orders and judge them on measured flows that were not used in the training. If the model also has to reproduce simulations, joint training is preferable, provided that the inputs show which of the two is asked for (§6).

## 11. Limits of the evidence

**In short.** Nearly all results in this lecture come from simulations and were measured by the authors of the method. Several studies contain no network trained from scratch on the same few cases, as the table below shows. The imaging study used scans of patients and healthy persons, but it is a test without adaptation of weights. The example on the arteries is our own calculation with one weight, and no network was trained for it.

Three limitations matter most for the conclusions.

- **The calculation shows a cause and not its size in a network.** The model of §2 has one weight and the correct form. A trained network adds errors of its own and can use other features of the input. The percentages should not be transferred.
- **Real vessels differ in shape.** The groups of the example differ only in the flow, a single number. For patients, shape, flow, and image quality change together, and it may be unclear which quantity is missing.
- **The test sets are small.** The aneurysm study tests two cases of each new group in one run, and the volume around a valve could be compared with laboratory values for one opening only.

**To remember.** For blood vessels, the methods of this lecture are supported mainly by simulations and laboratory models. For a new hospital, they are reasons to test a method and do not predict its result.

Table of evidence

“Control from scratch” means a network of the same design, trained only on the cases of the new setting. The studies were read as preprints or, in one case, as an abstract. In nearly all of them the authors tested their own method.

| Result                                            | Source                           | Kind of evidence                                            | Cases of the new setting                                                         | Control from scratch                        |
|:--------------------------------------------------|:---------------------------------|:------------------------------------------------------------|:---------------------------------------------------------------------------------|:--------------------------------------------|
| Missing input, retraining, replay with one weight | this lecture                     | calculation, made-up arteries                               | all radii from 3 to 5 mm                                                         | not applicable                              |
| Adaptation to one measured plane                  | Hoffmann et al. 2026             | simulation and laboratory, no patients                      | six cases with five openings, two of them known from the training as simulations | no, lookup of the most similar case instead |
| Network for many scanners                         | Wang et al. 2025                 | scans of patients and healthy persons, shortened afterwards | no training, 395 participants                                                    | not applicable                              |
| Training on the equation                          | Zhu et al. 2025                  | simulation, one dimension                                   | none solved, 50,000 inputs                                                       | yes                                         |
|                                                   | Herle et al. 2026                | simulation, waveguides                                      | none solved, 384 inputs                                                          | yes                                         |
|                                                   | Song et al. 2026                 | simulation, two dimensions                                  | none solved, values at the edge given                                            | yes, but with more trained weights          |
|                                                   | Medvedev et al. 2026             | simulation, Poisson equation                                | one solved, further inputs                                                       | no, only networks of another design         |
| Equation in the pretraining                       | Kotchourko et al. 2025           | simulation                                                  | different numbers                                                                | yes                                         |
| Equation on coarse grids                          | Farazpay and Bora 2026           | simulation, one dimension                                   | trained from scratch only                                                        | not applicable                              |
| Small trained parts                               | Zhang et al. 2025                | simulation, three dimensions                                | benchmark training sets                                                          | no                                          |
|                                                   | Bhargav et al. 2026              | simulation, airfoils                                        | 1,000                                                                            | yes                                         |
|                                                   | Hassan et al. 2026               | simulation, coastal floods                                  | 0 to 10                                                                          | none reported                               |
| Fine-tuning for aneurysms                         | Garnier et al. 2025              | simulation in real shapes                                   | 13 shapes, more than 40 flows                                                    | none reported                               |
|                                                   | Sheng et al. 2026, abstract only | simulation in shapes that are not idealised                 | not in the abstract                                                              | none in the abstract                        |
| Pretraining for coronary arteries                 | Suk et al. 2025                  | arteries of patients, simulated flow                        | 49 arteries                                                                      | yes, but smaller than the pretrained model  |
|                                                   | Sun et al. 2025                  | arteries of patients, later heart events                    | 634 narrowed arteries                                                            | yes                                         |
| Start from another flow                           | Cruz-González et al. 2026        | simulation, one idealised aneurysm of the aorta             | none solved, seven velocities                                                    | yes                                         |
| Forgetting and replay                             | Mian et al. 2026                 | simulation and laboratory flow                              | one flow, one run                                                                | no                                          |
| Order of simulation and experiment                | Rautela et al. 2026a             | simulation and laboratory flows                             | four flows                                                                       | all networks from scratch                   |
| Four groups of aneurysms                          | Elhadidy et al. 2026b            | simulation, idealised shapes                                | eight for each group                                                             | no                                          |

**To remember.** Read the last column first. Where it says “no”, the study compares ways of adapting a network, and it cannot show that the earlier training was needed.

## Further reading

- Elhadidy et al. (2026): the main study, with ten ways of training one after the other and a clear description of each (Elhadidy et al. 2026b).
- Hoffmann et al. (2026): adaptation to a measured plane, with a comparison with a simple lookup and an open discussion of what the measurement cannot determine (Hoffmann et al. 2026).
- Wang et al. (2025): reconstruction of heart images from 13 centres (Wang et al. 2025c).
- Hu et al., *LoRA* (2021): short, and the source of the low-rank correction (Hu et al. 2021a).
- Bhargav et al. (2026): what pretraining, frozen weights, and added parts each contribute, with the control on random frozen weights (Bhargav et al. 2026).
- Rautela et al. (2026): simulation and experiment, together or one after the other (Rautela et al. 2026a).
- Background modules: M5 §6 and §7 for the flow in a tube and the wall shear stress, M8 §1 and §10 for measures of error and the comparison of models.

## References

- Bhargav et al. 2026. How Does Distribution Shift Shape Pretraining Gains in Neural PDE Surrogates?. https://arxiv.org/abs/2609.20814
- Bozorgpour and Kim 2025. CFD-Based Quantification of Hemodynamic Variables in Cerebral Aneurysms: How Hemodynamics Shape Aneurysm Fate. https://arxiv.org/abs/2505.14695
- Cruz-González et al. 2026. Enhanced vascular flow simulations in aortic aneurysm via physics-informed neural networks and deep operator networks. https://hal.science/hal-05504252v1/file/Paper_AAA_steady_2025.pdf
- Elhadidy et al. 2026b. SLE-FNO: Single-Layer Extensions for Task-Agnostic Continual Learning in Fourier Neural Operators. https://arxiv.org/abs/2603.20410
- Farazpay and Bora 2026. When Known Physics Helps Neural PDE Models: Residual Constraints Out-Regularize Generic Priors for Nonlinear Dynamics. https://arxiv.org/abs/2609.34012
- Garnier et al. 2025. Graph Deep Learning for Intracranial Aneurysm Blood Flow Simulation and Risk Assessment. https://arxiv.org/abs/2512.09013
- Hassan et al. 2026. A Model-Agnostic Physics-Guided Adapter for Few-Shot Transfer of Coastal Flood Prediction Models to Unseen Regions. https://arxiv.org/abs/2609.37565
- Herle et al. 2026. Does fluid pretraining help neural networks learn optical waveguide modes without solver labels?. https://arxiv.org/abs/2611.37110
- Hoffmann et al. 2026. Reconstruction of 4D Mitral Regurgitation Hemodynamics from Sparse Planar Data using Deep Operator Networks with Test-Time Adaptation. https://arxiv.org/abs/2609.20857
- Hu et al. 2021a. LoRA: Low-Rank Adaptation of Large Language Models. https://arxiv.org/abs/2106.09685
- Kotchourko et al. 2025. Residuals Are Not Enough: Limits of Physics-Informed Pre-Training for Scientific Foundation Models. https://arxiv.org/abs/2503.19081
- Medvedev et al. 2026. Physics-informed fine-tuning of foundation models for partial differential equations. https://arxiv.org/abs/2603.15431
- Mian et al. 2026. Frozen in Time: How a Physics Foundation Model Forgets Under Sim-to-Real Adaptation. https://arxiv.org/abs/2610.40857
- Musekamp et al. 2026. Distillation of Foundation Models for Time-dependent PDEs. https://arxiv.org/abs/2608.11937
- Painter et al. 2006. Pulsatile blood flow, shear force, energy dissipation and Murray's Law. https://pmc.ncbi.nlm.nih.gov/articles/PMC1590016/
- Rautela et al. 2026a. Sim+Real: Joint Simulation-Experiment Training Improves Balanced Prediction in Physical Systems. https://arxiv.org/abs/2610.01974
- Sheng et al. 2026 (abstract). Geometry-aware PointNet for rapid prediction of cerebral aneurysm hemodynamics. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/41825291?resultType=core&format=json
- Song et al. 2026. Unsupervised Adaptation of PDE Foundation Models. https://arxiv.org/abs/2608.07053
- Suk et al. 2025. GReAT: leveraging geometric artery data to improve wall shear stress assessment. https://arxiv.org/abs/2508.19030
- Sun et al. 2025. Physics-informed self-supervised learning for predictive modeling of coronary artery digital twins. https://arxiv.org/abs/2512.03055
- Wang et al. 2025c. Enabling Ultra-Fast Cardiovascular Imaging Across Heterogeneous Clinical Environments with A Generalist Foundation Model and Multimodal Database. https://arxiv.org/abs/2512.21652
- Xin et al. 2023. Fill the K-Space and Refine the Image: Prompting for Dynamic and Multi-Contrast MRI Reconstruction. https://arxiv.org/abs/2309.13839
- Zhang et al. 2025c. F-Adapter: Frequency-Adaptive Parameter-Efficient Fine-Tuning in Scientific Machine Learning. https://arxiv.org/abs/2509.23173
- Zhu et al. 2025a. PI-MFM: Physics-informed multimodal foundation model for solving partial differential equations. https://arxiv.org/abs/2512.23056
