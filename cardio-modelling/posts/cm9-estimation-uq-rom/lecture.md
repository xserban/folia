# Estimation, uncertainty, and reduced models

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm9-estimation-uq-rom/ · Version 0.17 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Nolte and Bertoglio 2022, Catheterization (invasive)], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how the parameters of a model are found from measurements, and how far they can be trusted. It calculates the uncertainty of a resistance by hand, separates noise from a wrong flow and a wrong model, and shows which of them a longer recording removes. It then asks when a wrong parameter still predicts correctly, what a sensitivity index depends on, how a filter follows a patient, how a map of stiffness is estimated, and what a reduced model costs before it saves time. The lecture builds on Lecture 3, whose model of the arteries is used throughout. Helpful are the background module M4 §1, §5, and §11 for the statistics and Lecture 10 for the cost of a simulation. Nothing in the lecture is medical advice.*

## Introduction

A doctor measures the pressure in an artery and the flow that the heart sends into it. From the two, a model returns numbers that no instrument shows directly: the resistance of the small vessels and the compliance of the arteries, which says how much blood they can store. The earlier lectures assumed that such numbers are known. Here we ask how they are found, how far they can be trusted, and what can still be predicted when they are wrong.

The answer depends less on the computer than on the measurement. A program that fits a curve always returns numbers, and usually also an interval around them. Both can look convincing when the flow meter reads 10% too high. The main task of this lecture is therefore to separate errors that disappear when one measures longer from errors that stay.

**Running example.** The made-up adult of Lecture 3 returns: 72 beats per minute, 70 mL per beat, and a mean pressure of 89 mmHg, close to 90. The total resistance is 1.00 mmHg·s/mL, of which 0.05 lie at the entrance and 0.95 in the small vessels. The compliance is 1.5 mL/mmHg, and the veins have 5 mmHg. The values are of the usual size and come from different groups of people. Because we made this adult up, we know the true answer and can see how far an estimate misses it.

**Outline.** §1 calculates how uncertain a resistance is if flow and pressure are. §2 separates three kinds of error and asks which of them a longer recording removes. §3 shows when a wrong parameter still gives the right prediction. §4 asks which input matters most, and how the answer depends on what one assumes. §5 follows a parameter that changes with time. §6 turns to a stiffness that differs from place to place, with one unknown at every point. §7 treats reduced models, which make many repeated calculations affordable, and what they cost before they save anything.

**To remember.** Before you use a fitted number, ask which measurement gave it its size, and how that measurement could be wrong. The fit itself cannot answer this.

## Background

**In short.** Fitting means choosing the parameters of a model so that its curve lies close to the measured one. The spread of an estimate says how much it would change if the measurement were repeated. An interval is only as good as the description of the errors that went into it.

**Fitting.** The model turns parameters into a pressure curve. Fitting goes the other way and is therefore called an inverse problem. The usual rule is *least squares*: take the parameters for which the sum of the squared differences between measured and calculated values is smallest. What remains of the differences is the *residual*. In Lecture 10 the same word means what remains of an equation when an approximate solution is put into it.

**Standard deviation.** It describes the size of a random error. If the errors follow a bell curve, about two thirds of them are smaller than one standard deviation, and 95% are smaller than two. “Known to 10%” means in this lecture that the relative error has a standard deviation of 10%.

**Interval.** An estimate with a standard deviation is often given as a 95% interval, about two standard deviations to each side. If the calculation is right, 95 of 100 such intervals contain the true value. This share is called coverage.

**Where the rest is explained.** The background module on probability and uncertainty derives the fit from the probability of the data (M4 §1), and explains intervals (M4 §5), samplers that draw many plausible parameter sets (M4 §8), and parameters that data cannot fix (M4 §11). From it the reader needs two facts. Least squares is the best fit if the errors are zero on average, independent, equally large, and follow a bell curve. Independent errors that are zero on average shrink in the mean of $n$ samples by $\sqrt n$. The second problem that gives all derivatives at once, which §6 uses, is explained in the background module M1 §8 and §9.

**To remember.** A 95% interval is a statement about the errors that somebody assumed. Read the assumption together with the interval, because the number alone does not show it.

## 1. A resistance and the flow behind it

**In short.** A resistance is a pressure difference divided by a flow, so an error of the flow goes into it in full. If the flow of our adult is known to 10% and each of the two pressures to 3 mmHg, the resistance is known to 11%. Better pressures cannot bring it below 10%. The compliance is just as uncertain. Only the product of the two is known better, if the pressure in the veins is known.

### The uncertainty by hand

The mean pressure drives the mean flow through all the small vessels. If $\bar p$ is the mean pressure in the aorta, $p_v$ the pressure in the veins, and $\bar Q$ the mean flow, the total resistance is

$$
R_T = \frac{\bar p - p_v}{\bar Q}.
$$

For our adult this is 84 mmHg divided by 84 mL/s, or 1.00 mmHg·s/mL.

> **Calculation.** Resistance from the mean values: (89 − 5) mmHg ÷ 84 mL/s; = 1.00 mmHg·s/mL

Each of the three measured numbers has an error. If the errors are small and have nothing to do with each other, their squares add:

$$
\left(\frac{\sigma_R}{R_T}\right)^2 = \left(\frac{\sigma_Q}{\bar Q}\right)^2 + \frac{\sigma_p^2 + \sigma_v^2}{(\bar p - p_v)^2}.
$$

Here $\sigma$ stands for a standard deviation: of the resistance, the flow, the pressure in the aorta, and the pressure in the veins.

Suppose the flow is known to 10%, and the mean pressure and the pressure of the veins to 3 mmHg each. These are assumptions of ours. Then the resistance is known to 11%. With perfect pressures it would still be 10%. With the same pressures and a flow known to 5%, it would be 7%.

> **Calculation.** Uncertainty of the resistance: Flow: 10%; Pressure difference: √(3² + 3²) = 4.2 mmHg of 84 mmHg, which is 5.1%; Together: √(10² + 5.1²) = 11.2%

> **Calculation.** Which measurement to improve: Perfect pressures, flow known to 10%: 10%; Same pressures, flow known to 5%: √(5² + 5.1²) = 7.1%

Squares make the largest error dominate. The effort therefore belongs to the worst measurement. With the errors assumed here this is the flow.

How large are the errors in practice? For the pressure, a review speaks of a precision within a few mmHg [Nolte and Bertoglio 2022, Catheterization (invasive)]. For the difference between two measured pressures, the standard deviation was about 5 mmHg on the bench [Nolte and Bertoglio 2022, Catheterization (invasive)], which is about 3.5 mmHg for each pressure if their errors are equally large and independent (ours). In the living body it is expected to be twice as large [Nolte and Bertoglio 2022, Catheterization (invasive)], which is less favourable. The review does not say how many measurements stand behind these numbers (Nolte and Bertoglio 2022). An error of 10 mmHg in our difference of 84 mmHg would be 12%, more than the 10% assumed for the flow, and the pressures would then have to be improved first. The mean over many beats is known better only if the errors change from beat to beat (§2). For the flow we found no reliable general number in the papers we hold, and the 5 to 20% in this lecture are assumed. One patient shows that errors of this size occur. She had a repaired heart defect, and her blood flow was measured with magnetic resonance imaging behind the right and behind the left ventricle. In a steady state both ventricles must send the same amount forward, if no blood crosses between the two sides. The table of the study gives 32.9 mL [Inverse analysis of a 3D–0D closed-loop model, Clinical measurements of a repaired ToF patient, ‘Table 5’] and 39.1 mL [Inverse analysis of a 3D–0D closed-loop model, Clinical measurements of a repaired ToF patient, ‘Table 5’] per beat, a difference of 17%. In both rows of the table, the forward and the returning amount add up exactly to the ejected volume, so one of the three was probably calculated from the other two, and the difference may contain errors of the volumes as well. The authors report themselves that their volumes and flows did not quite fulfil the conservation of mass [Inverse analysis of a 3D–0D closed-loop model, Discussion].

> **Calculation.** Two flows that should agree: 39.1 − 32.9 = 6.2 mL; 6.2 mL ÷ mean of both, 36.0 mL = 17%

**To remember.** Compare the relative errors of the flow and of the pressure difference, and improve the larger one first. In our example this is the flow. If one error is at least twice the other, removing the smaller one completely improves the resistance by about a tenth at most.

### Resistance and compliance together

The whole pressure curve contains more than its mean. Its decay after the closure of the valve gives the product of compliance and the resistance behind the entrance, 1.5 × 0.95 = 1.43 s in our adult. This does not separate the two. Lecture 3 §3 shows why: twice the flow through half the resistance, with twice the compliance, gives exactly the same pressure. An unknown factor on the flow therefore moves resistance and compliance in opposite directions, and their product stays.

**Figure 1.** **An uncertain flow stretches the possible answers along a curve on which resistance times compliance is constant.** Each point is one repetition of the measurement and the fit, and the ellipse is expected to hold 95% of them. *Try:* set the error of the flow to 0. The cloud shrinks to a small spot. *Simplified:* one beat, 100 pressure samples with independent noise of 2 mmHg, a known pressure of the veins, and a flow that is wrong by one factor over the whole beat. Our calculation.

| Flow known to | Resistance of the small vessels | Compliance | Their product |
|:--------------|--------------------------------:|-----------:|--------------:|
| exactly       |                            0.3% |       2.1% |          2.1% |
| 5%            |                            5.0% |       5.4% |          2.1% |
| 10%           |                             10% |        10% |          2.1% |
| 20%           |                             20% |        20% |          2.1% |

Standard deviations of the estimates from one beat of our adult, with the assumptions of the figure. Our calculation.

The first row is the reason why programs can report very small errors. It holds only if the flow is exact. A guideline for heart and vessel models recommends to avoid interpreting parameters that the data do not fix [Colebank et al. 2024, Identifiability]. In our example the product may be interpreted, and the two factors only as well as the flow is known.

**To remember.** Report the product of resistance and compliance if the flow is doubtful. It does not depend on the size of the flow, but it does depend on the pressure of the veins and on the model. With the inertance that is missing in §2, it is about 40% too high.

### The pressure in the veins

The decay does not end at zero but near the pressure of the veins, which is rarely measured. Suppose the flow is exact and this pressure is known to 3 mmHg. The resistance is then uncertain by 3.7%, and the product, which was safe before, by 4.3%. If nothing at all is known about the pressure of the veins, one beat leaves resistance and product uncertain by about 50%. Even 100 averaged beats leave 5%, and only if the noise is independent. All four values are our calculation for the adult.

The reason is visible in the formula for the resistance. The mean pressure is the sum of the pressure of the veins and of flow times resistance. A steady recording shows the sum. Only the slight bend of the decay tells the two parts apart, and noise hides it. Two steady states with different flows would separate them better, if the veins and the small vessels stay the same in between.

**To remember.** State which pressure of the veins was used, and repeat the fit with a value 3 mmHg higher and lower. This shows at once how much of the result rests on the assumption.

The numbers at the outlets of a large model

This box explains how the parameters at the ends of a detailed artery model are found, a question left open in Lecture 3 §5. Each outlet with three elements needs three numbers. A model of the aorta with nine outlets needs 27. A cuff and a measured flow in every branch give about 11. The rest has to come from rules.

> **Calculation.** Known and unknown numbers at nine outlets: Unknown: 9 × 3 = 27; Known: the mean flow, eight shares of it, and two pressures of the cuff: 1 + 8 + 2 = 11

A common order is:

1.  The mean pressure and the total flow give the total resistance.
2.  The measured share of each branch divides it: a branch that receives a tenth of the flow gets ten times the total resistance.
3.  The height of the pulse gives the total compliance, which is divided in proportion to the flow: a branch that receives a tenth of the flow gets a tenth of the total compliance. The product of resistance and compliance is then the same in every branch.
4.  The size of each vessel gives the resistance at its entrance (see Lecture 3 §2).
5.  The large model runs, its pressures and flows are compared with the measured ones, and the numbers are corrected.

Each run of the large model is expensive. A small lumped model often takes its place in step 5, with a few large runs to correct it. In another way, the large model itself is run in every round. A review reports that in a pulmonary artery the pressure differences and flows were matched to 1% after 3 to 5 rounds [Nolte and Bertoglio 2022, Root‐finding]. It does not say from whom the measurements came. This is agreement with the values that were put in and says nothing about their errors. In a test with artificial data for the aorta of one patient, 27 parameters were estimated, and pressures in addition to the flows helped to find them [Nolte and Bertoglio 2022, Sequential approaches].

**To remember.** Ask for each outlet which numbers were measured and which were divided by a rule. The rule decides the result wherever a branch differs from the average.

## 2. Noise, a wrong flow, and a wrong model

**In short.** A longer recording reduces noise. It does not correct a flow that reads 10% too high, nor a model in which a part is missing. In both cases the interval becomes narrower around a wrong value. Noise lies in between if it lasts: neighbouring samples then repeat each other, and the number of independent samples counts, not the number of samples. If the noise of our example lasts for 0.05 s, intervals that ignore this contain the true compliance in only 48 of 100 cases.

### Noise

Noise is an error that changes from sample to sample and is zero on average. If the errors of all samples are independent, the error of the mean falls with the square root of their number.

We record the pressure of our adult 100 times in each beat, with a noise of 2 mmHg. The mean pressure is then known to 0.2 mmHg after one beat, and to 0.02 mmHg after 100 beats.

> **Calculation.** Error of the mean pressure, independent noise: One beat: 2 mmHg ÷ √100 = 0.2 mmHg; 100 beats: 2 mmHg ÷ √10,000 = 0.02 mmHg

An error of 0.02 mmHg sounds too good for an instrument that is wrong by 2 mmHg each time. It is right only if no error lasts longer than one sample.

### Noise that lasts

Real errors often last. A catheter sways, a patient breathes, an amplifier drifts. If the pressure reads 2 mmHg too high now, it probably still does a hundredth of a second later. The next sample then adds little that is new.

A simple rule tells how many samples count. If the similarity between two errors fades within a time $t_c$, a recording of length $t$ holds about

$$
n_\text{ind} = \frac{t}{2\,t_c}
$$

independent samples. More precisely, the similarity is assumed to fall exponentially, to 37% after $t_c$, and the recording to be much longer than $t_c$. The number of samples per second does not appear, but the count is never higher than the number of samples taken. Sampling ten times faster gives ten times as many numbers and hardly any more knowledge.

Let the noise of 2 mmHg last for 0.05 s. One beat then holds only about 8 independent samples and not 100. The mean pressure is known to 0.7 mmHg, and after 100 beats to 0.07 mmHg. If an error drifts slowly and lasts for 5 s, 100 beats hold 8 independent samples together. The mean pressure is known to 0.7 mmHg after almost a minute and a half, and the calculation that takes all samples as independent claims 0.02 mmHg.

> **Calculation.** Error of the mean pressure, noise that lasts 0.05 s: Independent samples in a beat: 0.833 s ÷ (2 × 0.05 s) = 8.3; 2 mmHg ÷ √8.3 = 0.7 mmHg; 100 beats: 833 independent samples, 0.07 mmHg

> **Calculation.** Error of the mean pressure, noise that lasts 5 s: Independent samples in 100 beats: 83.3 s ÷ (2 × 5 s) = 8.3; 2 mmHg ÷ √8.3 = 0.7 mmHg

The rule does not hold for an error that swings to and fro, such as the regular rise and fall of the pressure with each breath. Such an error cancels in the mean over whole breaths, and after 100 beats much less than 0.7 mmHg remains. For the mean pressure of a single beat it acts almost like an error that never changes.

| Error of 2 mmHg     | Independent samples in 1 and 100 beats | Error of the mean pressure after 1 beat | After 100 beats |
|:--------------------|---------------------------------------:|----------------------------------------:|----------------:|
| New in every sample |                         100 and 10,000 |                                0.2 mmHg |       0.02 mmHg |
| Lasts 0.05 s        |                              9 and 830 |                                0.7 mmHg |       0.07 mmHg |
| Lasts 5 s           |                                1 and 9 |                                1.9 mmHg |        0.7 mmHg |
| Never changes       |                                1 and 1 |                                  2 mmHg |          2 mmHg |

The same size of error with four durations. Exact sums for an exponential fading, which is why 9 stands where the rule gives 8. Our calculation.

The fitted compliance suffers in the same way. With noise that lasts 0.05 s, a fit that takes all 100 samples of a beat as independent claims an uncertainty of 2.1%. The true one is 6.3%. The 95% interval then contains the true compliance in 48 of 100 cases, and averaging many beats does not change this share. The estimate improves, and the interval shrinks just as fast. The lecture pn5 of the series on physics-informed learning finds the same for another set of numbers (section 3): its 90% interval contains the true value in 46% of the cases, and faster sampling makes this worse. The remedy described there is to fit every beat separately and to take the scatter between the beats. This works if the errors do not last from one beat to the next.

How can one find out how long an error lasts? The residual shows only errors that are short compared with the recording, because the fit absorbs the slow ones. If the noise lasts for 5 s, the residual of a single beat suggests less than 0.1 s. A better way is to divide a long recording into blocks and to calculate the error of the mean from the scatter between the blocks, divided by the square root of their number, first with short and then with longer ones. In our test with 300 beats and noise that lasts for 5 s, blocks of 1, 3, 10, and 30 beats give 0.11, 0.18, 0.28, and 0.35 mmHg. The true value is 0.40. As long as the result grows with the length of the blocks, it is too small.

**To remember.** If an error fades without swinging back, and the recording is much longer than the time for which it lasts, divide the length of the recording by twice this time. This is about the number of independent samples in a mean. If the time is unknown, compare blocks of growing length. If the calculated uncertainty keeps growing with them, report it as a lower limit.

### A wrong flow and a wrong model

Some errors never change. Two of them matter most in practice.

- **The wrong scale.** The flow meter reads 10% too high in every beat.
- **The wrong model.** Something that acts in the body is missing in the equations. Statistics calls this model discrepancy. As an example, we let the pressure of our adult come from a model with an additional inertance of 0.0075 mmHg·s²/mL beside the entrance and a resistance of 1.00 behind it, and fit the model without it (see Lecture 3 §3).

| Kind of error                  | Compliance after 1 beat | After 100 beats |
|:-------------------------------|------------------------:|----------------:|
| Independent noise              |            1.39 to 1.51 |    1.49 to 1.50 |
| Noise that lasts 0.05 s        |            1.29 to 1.38 |    1.48 to 1.49 |
| Flow reads 10% too high        |            1.53 to 1.66 |    1.64 to 1.65 |
| Inertance missing in the model |            1.95 to 2.18 |    2.14 to 2.16 |

95% intervals in mL/mmHg, each calculated as if the noise were independent and nothing else were wrong. The true value is 1.50. One series of random numbers, the same for all rows. Our calculation.

In the first two rows the estimate approaches the truth, although the second interval claims too much. In the last two it approaches a wrong value: 10% too high with the wrong flow, and 43% too high with the wrong model. The interval becomes narrower all the same, because it only knows the noise.

**Figure 2.** **After 100 beats all four intervals are narrow, and two of them are far from the true compliance.** Above: what the fit leaves over, sample by sample. Below: the estimated compliance with its 95% interval, and the true value (dashed). *Try:* go back to one beat and raise the number step by step. The first two estimates move to the dashed line, the last two do not. *Simplified:* the lasting noise fades within 0.05 s and starts anew in every beat, and the size of the missing inertance is our choice. Our calculation.

An error of the numerical method acts like a wrong model. If a damping scheme flattens the pulse, a fit gives the wall less friction than it has, so that the sum is right (see Lecture 10 §5).

### What the residual shows

A look at the residual finds some of these errors and misses others.

- **Independent noise** leaves a residual without a pattern.
- **Noise that lasts** leaves neighbouring residuals that resemble each other. Their correlation is 0.8 in our example.
- **The missing inertance** also leaves a pattern, but it is hidden at first. In a single beat, the residual is 1.9 mmHg with the wrong model and 1.8 with the right one. After averaging 100 beats the noise is gone, 0.9 mmHg remain, and the correlation of neighbours is 0.9.
- **The wrong flow** leaves nothing. The fit is as good as with the right flow, because a wrong resistance and a wrong compliance absorb the error completely.

A pattern therefore says that something is wrong, but not what. Lasting noise and a missing part of the model can look alike. A pattern that returns in the same place in every beat points to an error that is tied to the heartbeat. This can be a missing part of the model, but also an instrument that distorts every beat alike or a measured flow curve with a wrong shape. A pattern that changes from beat to beat points to noise. The absence of a pattern proves little. If the pressure of the veins is assumed 3 mmHg too high, the resistance is wrong by 4%, and only 0.02 mmHg remain in the residual, which even 100 beats do not show. The guideline quoted in §1 notes that discrepancy is ignored in most cardiovascular studies [Colebank et al. 2024, Measurement Error and Model Discrepancy], and asks authors to report whether their residuals are independent.

**To remember.** Record longer against noise. Against a wrong flow use a second method of measuring it. The flow behind the other ventricle, measured with the same device, does not reveal a scale that is wrong in both places. Against a wrong model average many beats and look for what remains, because only then does the pattern stand out from the noise. If nothing remains, the model can still be wrong.

Can the error of the model be fitted as well?

This box describes an extension that is often proposed. One adds an unknown function of time to the model, which takes up whatever the model cannot explain, and estimates it together with the parameters. The interval of the compliance then becomes wider, which is honest.

It does not make the compliance right. The data show only the sum of model and correction. A curve can be explained by a compliance of 2.15 with a small correction or by 1.50 with a larger one, and without further knowledge the fit prefers the small one. The correction becomes useful if something is known about it, for example that it acts only during the ejection.

**To remember.** An added correction describes doubt and does not remove it. To find the true parameter one needs a further measurement or the missing physics.

## 3. Wrong parameters and right predictions

**In short.** A model with wrong parameters can still predict correctly. In our adult, a flow read 10% too low makes the resistance 11% too high. The effect of a drug that lowers the resistance by a given share is nevertheless predicted exactly, if the flow stays as it was. The effect of 20 mL more blood per beat is not. In the first case the change is a share, and the wrong scale of the flow cancels. In the second it is given in millilitres, and the error returns. If a part of the model is missing, a change given as a share can be predicted wrongly as well.

### A harmless case and a harmful one

The flow meter reads 63 mL per beat, and our adult pumps 70. The fit gives a total resistance of 1.11 in place of 1.00 and a compliance of 1.35 in place of 1.50. The calculated pressure is the same as the measured one, at every moment.

> **Calculation.** Our adult with 63 in place of 70 mL per beat: Mean flow: 63 × 1.2 = 75.6 mL/s; Total resistance: 84 ÷ 75.6 = 1.11; Compliance: 1.5 × 63 ÷ 70 = 1.35; Resistance times compliance, and with it the pressure, stay the same

**A drug lowers the resistance of the small vessels by 20%.** The true mean pressure falls from 89 to 73 mmHg. The fitted model says 73 mmHg as well. Its flow is too low, its resistance too high, and only the product of the two enters the pressure. The whole pressure curve agrees, if the flow and the compliance stay as they were. In a closed loop the flow changes with the resistance (see Lecture 3 §4).

> **Calculation.** Resistance of the small vessels 20% lower: True: 0.05 + 0.8 × 0.95 = 0.81, times 84 mL/s, plus 5 mmHg = 73.0 mmHg; Fitted: 0.0556 + 0.8 × 1.0556 = 0.90, times 75.6 mL/s, plus 5 mmHg = 73.0 mmHg

**The heart pumps 20 mL more per beat.** The true mean pressure rises to 113 mmHg, and the fitted model predicts 116. The highest pressure is 142 mmHg in truth and 145 in the model.

> **Calculation.** The heart pumps 20 mL more per beat: True: 90 mL × 1.2 per second × 1.00 + 5 = 113 mmHg; Fitted: 83 mL × 1.2 per second × 1.11 + 5 = 116 mmHg; Each is a mean over the beat

The second change is given in millilitres. The fitted model thinks that 20 mL are 32% of the stroke volume, and in truth they are 29%. The error of the flow had been absorbed by the resistance, and now it comes back. If the same change were given as “20% more than before”, the prediction would be exact again: 106 mmHg in both. Whether a wrong parameter does harm thus depends on the question and even on the unit in which it is asked.

> **Calculation.** The heart pumps 20% more per beat: True: 1.2 × 84 × 1.00 + 5 = 106 mmHg; Fitted: 1.2 × 75.6 × 1.11 + 5 = 106 mmHg

With a missing part of the model, the harm depends on the question as well. We take the fit of §2 without the inertance, with its compliance of 2.15 in place of 1.50, and change one thing at a time.

| Change                     | Pulse pressure, fitted model |    True |  Error |
|:---------------------------|-----------------------------:|--------:|-------:|
| None                       |                      29 mmHg | 30 mmHg | 1 mmHg |
| Total resistance 20% lower |                      29 mmHg | 30 mmHg | 1 mmHg |
| 20 mL more per beat        |                      37 mmHg | 38 mmHg | 1 mmHg |
| Compliance halved          |                      49 mmHg | 58 mmHg | 9 mmHg |

Highest minus lowest pressure of our adult with an inertance beside the entrance, which the fitted model does not have. Our calculation for one size of the inertance.

The compliance was the parameter that had absorbed the missing inertance. Of the changes in the table, only that of the compliance gives a bad prediction. The pulse pressure is then wrong by 9 mmHg, although the original curve was fitted to better than 1 mmHg on average.

It is not enough to ask which parameter has absorbed an error. With the wrong flow it was the resistance, and a drug that acts on the resistance was still predicted exactly, because a common factor cancels in a change that is given as a share. A missing part of the model is no common factor and does not cancel in this way. A better test is to repeat the prediction with other models that fit the same data equally well. It finds only those errors that one has thought of.

**To remember.** Repeat a prediction with other models that fit the data equally well: with a flow 10% higher and 10% lower and all parameters fitted again, and with the part that may be missing. If the predictions differ, the good fit before the change is no argument for any of them. If they agree, this covers only the errors that were tried.

### An interval for the prediction

If a parameter is uncertain, the prediction should not be calculated once but for many parameter sets that all fit the data. The spread of the results is the uncertainty of the prediction. The background module M4 §8 explains how such sets are drawn. The figure shows the result for the two changes from above.

**Figure 3.** **The same uncertain flow leaves one prediction sharp and blurs the other.** The coloured bands contain 95% of the predicted pressures, and the line shows the true pressure. *Try:* raise the error of the flow from 0 to 20%. The left band stays narrow, the right one grows. *Simplified:* one beat with independent noise, a known pressure of the veins, and no error of the model itself. Our calculation.

| Flow known to | Compliance (mL/mmHg) | Highest pressure, resistance 20% lower | Highest pressure, 20 mL more |
|:--------------|---------------------:|---------------------------------------:|-----------------------------:|
| exactly       |         1.46 to 1.58 |                          95 to 96 mmHg |              141 to 143 mmHg |
| 10%           |         1.25 to 1.86 |                          95 to 96 mmHg |              136 to 148 mmHg |
| 20%           |         1.03 to 2.26 |                          95 to 96 mmHg |              132 to 156 mmHg |

95% intervals for our adult. The true values are 95.4 and 141.5 mmHg. Our calculation.

Such an interval covers only the errors that were put in. With the inertance missing, no interval of this kind would contain the true pulse after a halving of the compliance. This can be found only by comparing the model with a measurement that it has not seen. The guideline quoted in §1 recommends to keep data for the test apart from data for the fit [Colebank et al. 2024, Model Validation]. The best test resembles the planned change.

**To remember.** Give the interval of the predicted quantity and not only of the parameters. A poorly known parameter can belong to a well-known answer, and the reverse is possible as well.

### Fitting a heart in parts

A model of the whole heart has dozens of parameters, and fitting all of them at once is slow. The patient of §1 shows another way, which Lecture 8 §5 mentions without details. The authors divided the model at the places where they had measurements (Inverse analysis of a 3D–0D closed-loop model). The arteries were fitted alone, with the measured flow as the given input [Inverse analysis of a 3D–0D closed-loop model, Inverse analysis framework, ‘Identification of 0D submodels parameters’], so that the highest and lowest pressure agreed. The muscle of the chambers was fitted afterwards, so that the volumes agreed.

This has two advantages. Every part is small, and an error in one part does not spread into the others [Inverse analysis of a 3D–0D closed-loop model, Discussion], since each receives measured values and not the results of its neighbour. It also has a price. A wrong measurement at a border enters both sides as if it were the truth, and here the flows behind the two ventricles differed by 17%, a part of which may come from the volumes (§1). The authors gave the flows priority and adjusted the volumes to them [Inverse analysis of a 3D–0D closed-loop model, Discussion].

Not everything could be fitted. For the veins the measurements did not exist [Inverse analysis of a 3D–0D closed-loop model, Inverse analysis framework, ‘Identification of 0D submodels parameters’], and their values were derived from those of the arteries by a rule. The resting stiffness of the muscle and the support by the bag around the heart could not be separated [Inverse analysis of a 3D–0D closed-loop model, Limitations]. How well this model predicted the state after the operation is told in Lecture 8 §5. It is one patient, and the method was tested by those who developed it.

**To remember.** For a model that was fitted in parts, ask which measurement stands at each border. An error there is not visible in either part, because both accept it as given.

## 4. Sensitivity and the assumed ranges

**In short.** A sensitivity index says which input contributes most to the spread of a result. It is not a property of the model alone, but holds for one result and for the assumed ranges. In our calculation, resistance and flow each account for half of the spread of the mean pressure if both may vary by 20%. If the resistance may vary by 40% and the flow by 10%, the resistance accounts for 94%. The model is the same. Only the ranges were chosen differently, and somebody chose them.

### Shares of the spread

A model has several uncertain inputs, and one wants to know which of them should be measured better. Let all inputs vary within ranges, run the model many times, and look at the variance of the result, the square of its standard deviation. The Sobol index of an input is its share of this variance. The *first* index counts what the input does alone. The *total* index adds what it does together with others.

The pressure that drives the blood of our adult through the body is flow times resistance. Let both be equally likely anywhere within 20% of their value. Each then has an index of about 50%. Now let the resistance vary by 40%, because it differs much between people, and the flow by 10%, because it was measured. The index of the resistance is 94% and that of the flow 6%.

> **Calculation.** Shares with ±20% for both: Variance of a factor that is equally likely between 0.8 and 1.2: 0.2² ÷ 3 = 0.0133; Variance of the product: 1.0133² − 1 = 0.0268; 0.0133 ÷ 0.0268 = 49.7% for each, and 0.7% for both acting together

> **Calculation.** Shares with ±40% for the resistance and ±10% for the flow: Variances of the factors: 0.4² ÷ 3 = 0.0533 and 0.1² ÷ 3 = 0.0033; Variance of the product: 1.0533 × 1.0033 − 1 = 0.0568; 0.0533 ÷ 0.0568 = 94% for the resistance, 0.0033 ÷ 0.0568 = 6% for the flow

For small ranges this follows a simple rule. In a product, the shares of two inputs are to each other as the squares of their relative ranges. An input with four times the range of the other has 16 times its share.

The same happens with the full pressure curve.

| Ranges                                           | Result         | Resistance | Compliance | Stroke volume | Entrance |
|:-------------------------------------------------|:---------------|-----------:|-----------:|--------------:|---------:|
| all ±20%                                         | mean pressure  |       0.48 |          0 |          0.53 |        0 |
|                                                  | pulse pressure |          0 |       0.29 |          0.63 |     0.07 |
| compliance ±40%, stroke volume ±10%, others ±20% | mean pressure  |       0.78 |          0 |          0.22 |        0 |
|                                                  | pulse pressure |          0 |       0.85 |          0.10 |     0.04 |

Total indices of the four inputs for our adult, who has a fixed pressure of the veins and a fixed heart rate. Values below 0.01 are given as 0. Our calculation.

With the first choice one would measure the stroke volume better to know the pulse pressure. With the second one would look at the compliance.

Two published studies say the same about their own models. The authors of a whole-heart study note that a wider range gives a larger index [Salvador et al. 2023, Appendix E Global sensitivity analysis], and that their results hold for the ranges that they used. A simulation study of the resting heart muscle calculated the indices for two different distributions of the inputs. The rankings agreed broadly, with one exception [Lazarus et al. 2022, Sensitivity analysis one]: the filling pressure had much less influence with one of them.

**To remember.** Write the ranges beside every sensitivity index, with the reason for each. If a range is a guess, repeat the analysis with half of it and with twice as much while the other ranges stay, and use only the part of the ranking that survives. In a product, scaling all ranges together changes the shares hardly at all and is no test.

### What an index does not say

- **It does not give the size of the effect.** An input can have an index of 0.9 for a result that hardly changes at all. A study of a circulation model warns that the absolute change may be small [Huang et al. 2025, Section 3.2 Sensitivity analysis, ‘3.2.2 Global sensitivity analysis’]. Give the standard deviation of the result as well. In the table it is 13 and 6 mmHg for mean and pulse pressure with the first choice, and 10 and 8 mmHg with the second.
- **It does not say that an input can be estimated.** Resistance and flow both have large indices for the mean pressure, and the pressure alone cannot separate them (§1). A small index does not exclude an estimate either. The entrance has an index of at most 0.07 in the table, and with an exact flow the fit of §1 still finds it to 3% from one beat, because it uses the whole curve and not one number of it.
- **It assumes independent inputs.** In people, a large heart goes with a large flow and a low resistance. Independent ranges then describe combinations that do not exist. If flow and resistance vary by 20% each but nearly always in opposite directions (correlation −0.9), their product spreads by 5 mmHg and not by 14, by our calculation, and the shares no longer add up to 100%.

**To remember.** Use an index to decide what is worth measuring. To decide what can be fitted, look at the intervals of §1.

The number of runs

This box counts the runs of the model that a sensitivity analysis needs. A common scheme starts from $K$ samples, each with a value for all $n$ inputs, and needs $K(n+2)$ [Tlałka et al. 2024, Global sensitivity analysis (GSA)] runs. For a small circulation model with 36 inputs [Tlałka et al. 2024, Model outputs], the authors found stable indices at 100,000 samples [Tlałka et al. 2024, One-chamber GSA]. They did not draw the samples at random but spread them evenly over the ranges by a fixed sequence [Tlałka et al. 2024, Global sensitivity analysis (GSA)]. By the formula this is 3.8 million runs.

A model of the whole heart cannot be run so often. In the study named above, one simulation took 6 hours and 20 minutes on 512 cores, and 704,000 simulations would have taken 508 years [Salvador et al. 2023, Table 4]. The authors trained a fast substitute on 405 simulations, which took 107 days [Salvador et al. 2023, Table 4], and analysed the substitute in two hours. The indices are then those of the substitute. §7 asks what this exchange costs.

Changing one input at a time by a few per cent needs only $n+1$ runs. It describes the neighbourhood of one state and misses what inputs do together. For a first selection this is often enough, but it can miss an input whose effect begins slowly. The lasting pressure loss of a narrowing is an example. At a speed of 1 m/s in the open vessel, 5% less area costs 0.01 mmHg, and 50% less costs 4 mmHg, by our calculation.

**To remember.** Start with changes of one input at a time, and include both ends of its range, which takes $2n+1$ runs. Drop the inputs that do nothing there either, and spend the many runs on the rest.

## 5. A parameter that changes with time

**In short.** A patient changes during a treatment, and one constant value then describes neither the state before nor the state after. A filter predicts the next measurement, compares it with the real one, and corrects its parameters by a part of the difference. How large this part is depends on how fast one allows the parameters to change. If the assumed change is too slow, the filter follows late and is sure of itself. If it is too fast, it follows the noise.

### One step by hand

We follow the resistance of our adult from beat to beat. After many beats the filter expects 1.00. A drug has begun to act, and the next beat alone would give 0.80, with a standard deviation of 0.05 from the noise. Which value should the filter take?

It depends on how much change it considers possible. If the resistance may change from one beat to the next by about 0.05, expectation and measurement deserve equal trust, and the new estimate is 0.90. If only a change of 0.01 is considered possible, the measurement gets a weight of 4%, and the estimate stays at 0.99. With 0.20 the weight is 94%, and the estimate is 0.81.

> **Calculation.** One step of a filter: Weight of the measurement: 0.05² ÷ (0.05² + 0.05²) = 0.5; 1.00 + 0.5 × (0.80 − 1.00) = 0.90

> **Calculation.** The same step with other assumptions: Spread of the change 0.01: weight 0.0001 ÷ 0.0026 = 0.04, estimate 0.99; Spread of the change 0.20: weight 0.0400 ÷ 0.0425 = 0.94, estimate 0.81

This is a Kalman filter with a single unknown. The weight of the measurement is

$$
K = \frac{\sigma_e^2}{\sigma_e^2 + \sigma_m^2},
$$

where $\sigma_e$ is the standard deviation of the expectation and $\sigma_m$ that of the measurement. To keep the calculation short, we counted only the assumed change in $\sigma_e$ and left out the remaining uncertainty of the old estimate. With several parameters the numbers become matrices, and the idea is the same.

**To remember.** The assumed speed of change is an input of the filter and not a result. Whoever reports a filtered curve should report this number with it.

### The filter judges its own forecast

The filter offers a check that a single fit does not have. Before each measurement it states what it expects and how far off it may be. If the differences are regularly larger than stated, its assumptions are wrong. In the step above, a filter that allows a change of 0.01 meets a difference four times as large as expected. By chance, a difference of almost four times the expected size is very rare. A single one can still be a disturbed beat. Several in a row in the same direction show that something in the assumptions is wrong.

> **Calculation.** Size of the surprise: Expected spread of the difference with 0.01: √(0.01² + 0.05²) = 0.051; Seen: 0.20, which is 3.9 times as much; With 0.05: √(0.05² + 0.05²) = 0.071, and 0.20 is 2.8 times as much

**Figure 4.** **The assumed speed of change decides between a late answer and a noisy one.** The resistance of the small vessels falls by 30% after beat 10 (dashed). The line is the estimate, and the band is its 95% interval. *Try:* lower the assumed change to 0.3% per second. The filter needs about four beats, and its narrow band misses the truth on the way. *Simplified:* the flow is exact, the pressure noise is independent, and the model has no missing part. Our calculation.

| Assumed change per second | Beats until 90% of the fall is seen | Scatter afterwards | Forecast errors, seen over expected |
|--------------------------:|------------------------------------:|-------------------:|------------------------------------:|
|                      0.3% |                                 4.0 |               0.2% |                                1.48 |
|                        3% |                                 0.9 |                 1% |                                1.03 |
|                       30% |                                 0.3 |                 6% |                                0.99 |

Means over 40 artificial records. The last column should be 1. Our calculation.

One constant value for the whole record gives a resistance of 0.75, between 0.95 before and 0.67 after the change. It also leaves a residual of 10 mmHg, five times the noise. The value 1 in the last column is necessary and not sufficient: the filter with 30% also reaches it, although its estimate jumps. The reverse also happens: with a slow change, with a wrong size of the noise, or with noise that lasts, a value close to 1 can belong to a filter whose band does not contain the truth (box “Four tests of the check”).

Two signs together say more than one value. The first is how the value changes when the assumed change is raised: it falls and then stays the same, and the setting at which this begins is the one to take. The second is whether neighbouring forecast errors resemble each other. In a good filter they do not.

One limit remains from the earlier sections. A filter attributes every change to the parameters that it is allowed to change. If the heart pumps 10% less and the flow meter does not notice, the filter reports a resistance that is 10% lower.

**To remember.** Raise the assumed change until the forecast errors, compared with their stated size, become no smaller, and take the slowest setting that reaches this level. Check that the level is close to 1 and that neighbouring errors do not resemble each other. Then ask whether something else than the filtered parameter could have changed.

Four tests of the check

This box shows why the size of the forecast errors alone is a weak guide. How close to 1 is close enough? If the errors are independent, chance moves the value of one record by about $1/\sqrt{2n}$ for $n$ forecasts. Our records have 2,800 without the first two beats, which gives 0.013. The filter with 0.3% therefore fails clearly even in a single record. With 3%, a single record could hardly tell 1.03 from chance. The table gives means over 40 records, which chance moves by only 0.002. The excess of 0.03 is therefore real, and it arises in the beats after the sudden fall, which this filter also follows with a short delay. Four further tests of ours show the limits.

- **A slow change.** If the same fall is spread over 100 beats, a filter with 0.1% per second reaches 1.06. This looks almost right, although it is more than chance explains, and the 95% band contains the true resistance during less than a tenth of the fall.
- **A wrong size of the noise.** If the filter assumes a noise of 4 mmHg and the true one is 2, the value falls to 0.5 for fast settings. Slow settings can then come close to 1 by accident.
- **Noise that lasts.** With noise that lasts for 0.05 s and a constant resistance, the filter with 0.3% reaches 0.99, but its band contains the truth in only 74% of the time. Neighbouring forecast errors reveal it, with a correlation of 0.8 in place of 0. A faster filter does not help. The value then keeps falling, and the filter follows the noise.
- **A missing part of the model.** If the pressure contains the inertance of §2 and the filter does not know it, the value stays at about 1.4, although the size of the noise is right.

If the value stays far from 1, the assumed size of the noise is wrong or the model lacks something. If neighbouring errors resemble each other, the noise lasts or the model lacks something, and the band cannot be trusted at any speed.

Filters for models that are not simple formulas

This box says what a filter needs if the model is a program. The step above assumes that the measurement depends on the parameter in proportion. For other models one runs a few copies side by side, each with slightly different values, and reads the uncertainty from the spread of their results. The figure uses such a filter, called *unscented*, with two running copies for each of three unknowns, six in all. The smallest version needs one run more than there are parameters [Balaban et al. 2016, Section 1 Introduction].

The copies can run at the same time, and the program does not have to be changed. This makes filters attractive for a few parameters of a large model. For thousands of parameters they need thousands of copies, or a reduced description of the unknowns.

**To remember.** Consider a filter if the program cannot deliver derivatives, the unknowns are few, and the data arrive one after another.

## 6. A stiffness that differs from place to place

**In short.** If the stiffness of a wall differs from place to place, the unknown is a curve with one value at every point. Changing one point after the other to see its effect would take one simulation per point. A second, related problem gives the effects of all points at once. This makes the fit affordable. It does not make it well determined: noise and missing parts of the model still appear as stiffness. In one patient the aorta seemed stiffer where it touched its neighbours, because the model did not contain the contact.

### A patch in the wall

A diseased artery is often stiff in some places and soft in others. Images show how far the wall moves, and from this one wants to know where it is stiff.

We take 40 mm of a carotid artery of our adult, with a radius of 4 mm. A pulse of 40 mmHg pushes the wall outwards. The healthy wall moves by 0.40 mm. A patch of 10 mm is three times as stiff and moves by 0.14 mm. We measure the movement at 81 points with a noise of 0.02 mm and look for the stiffness at the same 81 points.

> **Calculation.** Displacement of the wall: Stiffness for a pulse wave of 5 m/s: 2 × 1060 × 5² ÷ 0.004 Pa/m = 13.25 kPa/mm; 40 mmHg = 5.3 kPa. Healthy wall: 5.3 ÷ 13.25 = 0.40 mm

In the simplest model the pressure $p$ is carried by the stiffness $k$ of the wall and by a tension $T_a$ along it, which pulls neighbouring points together:

$$
k(x)\,u(x) - T_a\,\frac{d^2u}{dx^2} = p.
$$

Here $u$ is the movement of the wall. The tension of 80 N/m is our choice. It is a force per width of the wall, and not the active tension of the muscle in Lecture 7, which has the same symbol. The equation could be solved for $k$ at once. This fails, because the second derivative turns the small noise into large jumps. In our example it creates an uncertainty of 16 kPa, three times the load itself. A problem in which small errors of the data become large errors of the answer is called *ill-posed*.

> **Calculation.** Why the noise is amplified: Curvature from three neighbouring points 0.5 mm apart: noise √6 × 0.02 mm ÷ (0.5 mm)² = 0.2 per mm; Times the tension along the wall, 80 N/m: 16 kPa. The load is 5.3 kPa

One therefore adds a wish: neighbouring points should have similar stiffness. The fit then makes the sum of two terms small, the misfit to the data and the roughness of the curve. This is regularisation. A weight decides how much the wish counts.

| Weight of the smoothness | Residual, compared with the noise | Error of the stiffness | Highest stiffness (true 3) |
|-------------------------:|----------------------------------:|-----------------------:|---------------------------:|
|                    0.001 |                              0.66 |                   1.67 |                         14 |
|                        1 |                              0.99 |                   0.18 |                        3.3 |
|                    1,000 |                               3.9 |                   0.79 |                        1.4 |

Stiffness relative to the healthy wall, for one artificial measurement. In eight others the error with weight 1 lies between 0.16 and 0.26, and the highest stiffness with weight 0.001 between 5 and 18. Our calculation.

With a small weight, the curve follows the noise and invents a wall that is in one place 14 times as stiff as normal. With a large weight, the patch disappears. Our weight of 1 was chosen so that the residual is as large as the noise. The best fit to the data is the worst answer here.

A residual as large as the noise does not prove that the map is right. A patch of 2 mm, also three times as stiff, appears only twice as stiff as the healthy wall with weight 1, and the residual gives no warning: it is about 0.9 of the noise, as with the wide patch (ours). The smoothness removes narrow features, whether they are noise or disease.

**Figure 5.** **The fit that follows the points most closely gives the worst stiffness.** Above: the measured movement (points) and the fit (line). Below: the estimated stiffness (line) and the true one (dashed). Values above 5 are cut off, and the highest one stands below the figure. *Try:* raise the weight to 1, where the patch appears, and then to 1,000, where it is lost. *Simplified:* a wall that reacts in proportion, a constant load, and data from the same model that is fitted, which is the best case. Our calculation.

**To remember.** If a residual is clearly smaller than the noise, the fit has begun to explain the noise, and in a map of stiffness this can look like disease. A residual as large as the noise does not prove the map. Test with artificial data how narrow a stiff region may be before your weight hides it.

When the size of the noise is a bad guide to the weight

This box names two further conditions. To choose the weight by the size of the noise, one needs noise of known size that is independent from point to point, and a model without a missing part. Two tests of ours show what happens otherwise.

- **Noise that lasts.** If the error of the movement lasts along the wall, so that points up to 5 mm apart have similar errors, the residual at weight 1 is only 0.4 of the noise, because the fit follows the slow error. A residual as large as the noise then requires a weight above 10, which makes the map worse.
- **A missing part.** If something outside supports a healthy wall in the same place, the data are the same as for a stiff patch. The residual is as good, and the patch is false.

### All derivatives with one extra solution

To improve the 81 values, the fit has to know in which direction each of them should move. The simple way changes one value, solves the model again, and compares. This takes 82 solutions for one round. A better way asks the question in reverse: how much would a small extra push at each point of the wall change the misfit? One additional linear problem answers this for all points together. From its solution, the effect of every single stiffness follows by a multiplication. Two solutions replace 82.

> **Calculation.** Solutions of the model for one direction of improvement: Changing each point in turn: 1 + 81 = 82; With the second problem: 1 + 1 = 2

This is the adjoint method. With a weight of 1, the whole fit takes 24 rounds, and thus 48 solutions in place of 1,968. The gain grows with the number of unknowns. For the simple way the cost rises in proportion to it [Nolte and Bertoglio 2022, Variational data assimilation], and for the adjoint method it is practically independent of it [Nolte and Bertoglio 2022, Variational data assimilation]. The price is work on the program, which has to deliver the reverse problem. If the model develops in time, the reverse problem runs backwards, and the states of the forward run have to be stored or calculated again.

> **Calculation.** Solutions of the model for the whole fit: 24 rounds × 2 = 48; 24 rounds × 82 = 1,968

The method makes the fit faster and not better determined. It finds the same answer as the slow way, with the same dependence on noise, weight, and model.

**To remember.** Use the adjoint method when the unknowns are many and the results to be matched are combined in one number. For a handful of parameters, repeated runs are simpler and need no change of the program.

The adjoint method in formulas, and how to test it

This box derives the second problem for our wall and names two tests. Written for the 81 points, the model is $A(m)\,u = b$, where $m$ holds the logarithms of the stiffness. The misfit to the data $d$ with the noise $\sigma_u$ is $F = \tfrac12\sum_i (u_i - d_i)^2/\sigma_u^2$. If $m_j$ changes, $u$ changes by $-A^{-1}(\partial A/\partial m_j)\,u$, and the misfit by

$$
\frac{\partial F}{\partial m_j} = -\,w^\top A^{-1}\,\frac{\partial A}{\partial m_j}\,u, \qquad w_i = \frac{u_i - d_i}{\sigma_u^2}.
$$

Read from the right, this needs one solution for every $j$. Read from the left, the row $w^\top A^{-1}$ is the same for all $j$. One solution of $A^\top\lambda = -w$ delivers it, and then $\partial F/\partial m_j = \lambda^\top(\partial A/\partial m_j)\,u$. The derivative of the smoothness term is added directly. For the general theory see M1 §8 and §9.

A wrong derivative often still improves the fit for a while, so it has to be tested.

- **Comparison with small changes.** At a few points the slow way must give the same number.
- **Order of the remainder.** Take a step of size $\epsilon$ and subtract the change predicted by the derivative. What is left must fall to a quarter when $\epsilon$ is halved. If the derivative is wrong by 10%, it falls only to a half. A study of pig heart muscle used this test [Balaban et al. 2016, Section 3.1 Verification].

One can first derive the reverse equation and then divide it into steps, or first divide the model into steps and then reverse the program. Only the second way gives the exact derivative of what the computer calculates. The first can cause the search to fail [Nolte and Bertoglio 2022, Variational data assimilation, ‘General adjoint‐based optimization algorithm’], although both are used successfully [Nolte and Bertoglio 2022, Variational data assimilation, ‘General adjoint‐based optimization algorithm’].

**To remember.** Test the derivative before the first fit. The test takes a few runs, and an error found later has already spoiled every result.

### A contact that looked like stiffness

How well does this work outside an artificial example? A review by Nolte and Bertoglio describes two tests of a method that Bertoglio and colleagues had developed. It estimates the stiffness of several segments from the movement of the wall in magnetic resonance images, with a filter like that of §5 (Nolte and Bertoglio 2022).

- **On the bench.** In a silicone tube with ten segments, the estimated stiffness agreed with a mechanical test [Nolte and Bertoglio 2022, Sequential approaches], and a patch that had been added in one place showed as stiffer.
- **In one patient.** The aorta had been narrowed and repaired, and five regions were estimated. The model followed the images more closely than before. But the wall seemed stiffer where the aorta touches neighbouring vessels, because this contact was not in the model [Nolte and Bertoglio 2022, Sequential approaches].

The explanation is the authors’ own. The review reports no independent measurement of the stiffness of this aorta, so the size of the error is unknown, and one patient does not show how often it occurs. The mechanism is that of §2. The neighbour hinders the movement, the model has no neighbour, and the stiffness absorbs the difference. The review adds that the movement of the surface alone is not enough to separate the wall from its support [Nolte and Bertoglio 2022, Discussion and perspectives].

Two lectures of the series on physics-informed learning treat similar questions: hc3 the stiffness of heart muscle and the filling pressure (section 1) and the estimation of stiffness and contraction, so far on simulated blocks (section 3), and hc4 (section 1) the resistance of the small vessels behind a narrowed coronary artery.

**To remember.** Before a stiff region in a map is called diseased, look in the images at what lies beside it. If a bone or a vessel touches the wall there, repeat the estimate with this contact in the model.

## 7. Reduced models

**In short.** Many plausible parameter sets, sensitivity indices, and repeated fits need hundreds or thousands of runs. A reduced model learns a few typical shapes from finished simulations and calculates only their mixture. In our example, two shapes suffice for an error of 1% if a stiff patch stays in place, and eight are needed if it moves. For a position 8 mm outside the trained range the error is 36%, almost as if the patch had been ignored. The gain in time counts only after the training runs are paid for.

### A mixture of typical shapes

The wall of §6 has 81 unknowns. If only the stiffness of the patch changes, all solutions look alike: flat outside, with a dent whose depth varies. Each can be described as a mixture of a few shapes.

A reduced-order model uses this in two phases.

1.  **Preparation.** The full model is solved for a number of training cases. A standard procedure, proper orthogonal decomposition, extracts the shapes that describe these solutions best. They are called *modes*.
2.  **Use.** For a new case, the solution is written as a mixture of the modes. The equations of the model, restricted to these modes, determine how much of each is needed.

The equations are kept, and only the freedom of the solution is limited. A learned model that goes directly from input to result does without them. The series on physics-informed learning treats such models in pn2, and compares them there with reduced models (section 8).

The reduced equations

This box writes the two phases as formulas. The columns of the matrix $V$ are the $r$ modes, and the solution is $u \approx Vz$ with $r$ unknown numbers $z$. The full equation $Au = b$ is required to hold as seen by the modes:

$$
\left(V^\top A\,V\right) z = V^\top b.
$$

For our wall this is a system of 2 or 8 equations in place of 81. If the parameter enters $A$ as a factor, as the stiffness of a fixed patch does, the small matrices can be prepared in advance. If it enters in another way, as the position of the patch does, or if the equations are nonlinear, the small system has to be assembled from the large one again and again, and the dependence on the full model remains [MacRaild et al. 2024, Proper orthogonal decomposition with projection]. Further approximations then evaluate the large model only at selected points.

**To remember.** Few modes do not guarantee a fast model. Ask whether the small system can be built without visiting every point of the large one.

**To remember.** A reduced model is a summary of solutions that already exist. Ask first which cases were in the training, and only then how many modes it has.

### A feature that moves

We build two reduced models of the wall, each from 41 training solutions with one varying parameter. In the first, the patch stays in the middle, and its stiffness varies from 1 to 5 times that of the healthy wall. In the second, the patch is always three times as stiff, and its centre moves from 10 to 30 mm.

| Largest error allowed | Modes, stiffness varies | Modes, patch moves |
|----------------------:|------------------------:|-------------------:|
|                    1% |                       2 |                  8 |
|                  0.1% |                       3 |                 20 |

Tested on 23 cases that lie between the training cases. The error is the mean over the segment, and at single points of the moving patch it is about three times as large. Our calculation.

Both have one parameter, so the number of parameters is not the reason. A dent of varying depth is one shape with a varying factor. A dent that moves is a new shape at every position.

Outside the training it becomes worse. We train a third model only with patches centred between 10 and 20 mm and use six modes.

- **Patch at 15 mm, inside the range.** The error is 0.4%.
- **Patch at 28 mm, outside.** The error is 36%. Ignoring the patch completely gives 38%. With twelve modes it is still 33%.

The training does not warn of this, because the training cases themselves are reproduced to 0.3%. Not every step outside the range is harmful: the model of the fixed patch, trained up to five times the healthy stiffness, still has an error of 0.4% at ten times, with three modes. The size of the step does not tell which of the two one has. A test does not tell either if the feature did not vary in it: the model of the fixed patch errs by 6% as soon as the patch shifts by 1 mm. For our wall there is a check without a full run. One puts the reduced solution into the full equations and looks at what remains. An exact solution would leave nothing. This is 6% of the load for the patch at 15 mm, 4% for the patch with ten times the stiffness, and 68% for the patch at 28 mm.

**Figure 6.** **Where no patch was in the training, the reduced model puts dents in the wrong places.** Left: the largest error against the number of modes, for a patch of varying stiffness and for a moving one. Right: the full and the reduced solution, with the trained positions shaded. *Try:* move the patch into the shaded region, and outside it raise the number of modes. *Simplified:* one dimension, a constant load, and equations so small that no time is saved. Our calculation.

**To remember.** Test a reduced model with cases beyond the edge of its training and not only between the training cases. If a feature moves, such as a narrowing, a scar, or a wave front, plan the training so that it visits every place that matters.

### Gain and preparation

Two published examples show what can be gained in the heart and in the arteries. Both compare the reduced model with the full one and not with a measurement, and in both the authors tested their own method (sources in the box below the table). For the electrical wave, the states were also sorted into groups, each with its own modes.

|                         | Electrical wave in a ventricle                                                               | Pressure drop in a coronary segment      |
|:------------------------|:---------------------------------------------------------------------------------------------|:-----------------------------------------|
| **Full model, one run** | 64 minutes                                                                                   | about 14 hours on one core               |
| **Reduced model**       | about 2 minutes                                                                              | about 37 minutes                         |
| **Gain**                | 35.5 times with several groups of modes, 3.4 with one                                        | 23 to 25 times                           |
| **Error**               | about 1% on average                                                                          | up to 25%, below 8 mmHg                  |
| **Preparation**         | 50 full runs, 53 hours                                                                       | probably 75 full runs, about 1,000 hours |
| **Pays from**           | use 52, or use 71 with one group                                                             | use 79 at the earliest                   |
| **Tested for**          | 30 other sets of conductivity and fibre angle, within the same ranges, in the same ventricle | 25 other shapes of the same kind         |

The times of the reduced models, the two times for the coronary segment, the preparation, and the row “Pays from” are our calculation from the numbers of the two reports. The time to extract the modes is not included, because we found it in neither. For the coronary segments, further runs with the reduced equations, one for each training case [Buoso et al. 2019, Section 3.3 ROM training] belong to the preparation, and their time is not given. The full runs for the test are not included either. With them, time is saved from use 83 and from use 105 on.

The two examples in detail

This box says where the numbers of the table come from.

**The electrical wave** crosses the muscle as a front and is a feature that moves. Pagani et al. studied an idealised left ventricle with a simple model of the cell (Pagani et al. 2017). With one common set of modes, they needed 275 for the voltage and 1,956 for the reaction of the cells [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle], and the gain was only 3.4. They then sorted the states into groups and gave each its own modes. This raised the gain to 35.5 [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle], the best of four ways of grouping, and roughly doubled the memory. The full model took 64 minutes [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle], and the training used 50 runs, the test 30 others [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle]. The preparation is therefore paid back from use 52 on.

> **Calculation.** When the reduced model of the ventricle pays: Preparation: 50 × 64 min = 53 h; One use: 64 ÷ 35.5 = 1.8 min, so each saves 62.2 min; 3,200 ÷ 62.2 = 51.4, so time is saved from use 52 on; With a gain of 3.4: from use 71 on

**The coronary segment** is a straight tube of 40 mm that was deformed into many shapes on the computer. Buoso et al. report a gain of about 25 [Buoso et al. 2019, Abstract]. Their times per step, 2.5 and 0.11 seconds [Buoso et al. 2019, Section 4 Discussion], give 23. For the 0.1 seconds of flow that they simulate, the reduced model still needs more than half an hour. The errors of the pressure drop were at most 25% and below 8 mmHg [Buoso et al. 2019, Section 4 Discussion], and the drop was mostly estimated too low. In 25 shapes that were not used in the training, the errors were very similar [Buoso et al. 2019, Section 4 Discussion]. The authors judge their size to be within the range of the errors that the wire itself causes [Buoso et al. 2019, Section 4 Discussion] when the pressure is measured in a patient. The report calls the preparation the most expensive part and gives no time for it. We infer 75 full runs, one for each shape of the training, from the number of stored pictures. The authors have applied for a patent.

> **Calculation.** Time for one coronary segment: Full: 20,000 steps × 2.5 s = 14 h; Reduced: 20,000 steps × 0.11 s = 37 min; Ratio: 2.5 ÷ 0.11 = 23

> **Calculation.** Runs for the preparation, inferred: Stored every 0.0005 s between 0.08 and 0.10 s: 41 times per run; 6,150 ÷ (75 shapes × 41 times) = 2, the two pressure corrections in each time step; 75 × 13.9 h = 1,042 h on one core; Time is saved from use 79 on

**To remember.** The gain depends on how the modes are chosen. In neither example is the time for the whole preparation reported.

In the coronary example the pressure drop was mostly estimated too low. An error that mostly has the same sign is not noise. Used in a fit, a model that underestimates the pressure drop acts like the wrong model of §2.

The number of test cases limits what a good test shows. If 25 cases are a random sample of the later use and none of them fails, up to 11% of the later cases may still fail (95% limit, our calculation). Artificial shapes of the same family are no such sample of patients.

**When it pays.** Let the preparation take $M$ full runs, those for the test included, and let one use be $a$ times faster. Time is saved after

$$
\frac{M}{1 - 1/a}
$$

uses. For large $a$ this is just $M$. A model that is a hundred times faster still has to be used more often than it was trained. The lecture pn6 (§5) extends the count to learned models, the search for good settings, and the work of people. A thousand runs for one sensitivity analysis justify the preparation easily. A single patient with a single question does not, unless the same reduced model serves the next patient too, and for a new shape of vessel this has to be shown first. A review calls an anatomy outside the training typically very challenging [MacRaild et al. 2024, Proper orthogonal decomposition with projection].

**To remember.** Ask three things about every reported gain: how many full runs came before it, which changes were in the test, and whether your patient lies inside them. The factor alone answers none of these.

## 8. Summary

**In short.** A fitted parameter is as good as the worst measurement behind it, and in our example this is the flow. A longer recording removes noise, more slowly if the noise lasts, and leaves a wrong flow or a wrong model as it was. A wrong parameter can still predict correctly, as long as its error cancels in the planned change. Sensitivity indices, filters, smooth maps, and reduced models all contain a choice that somebody has made: ranges, a speed of change, a weight, or a set of training cases.

- **The flow behind a resistance.** With a flow known to 10% and two pressures known to 3 mmHg, the resistance of our adult is known to 11%. The product of resistance and compliance does not depend on the size of the flow, but it does depend on the pressure of the veins and on the model.
- **Three kinds of error.** If the noise fades without swinging back, the number of independent samples in a long recording is about its length divided by twice the time for which the noise lasts. A flow that reads 10% too high makes the compliance 10% too high, and a missing inertance of our chosen size makes it 43% too high, after one beat and after a hundred.
- **Prediction.** In our calculation for the adult, a flow read 10% too low leaves the prediction for a 20% lower resistance exact, if the flow stays as it was. For 20 mL more per beat the calculated mean pressure is 116 in place of 113 mmHg. With the inertance missing, the pulse pressure is wrong by 1 mmHg before the compliance is halved, and by 9 mmHg after it.
- **Sensitivity.** The share of the resistance in the spread of the mean pressure is 50 or 94% in our calculation, depending only on the assumed ranges.
- **Changes with time.** A filter compares its forecasts with the measurements. The assumed speed of change decides how late or how noisy its answer is.
- **Many unknowns.** One extra solution gives the derivatives for all points. In one patient a contact that was missing in the model appeared as stiffness of the aorta.
- **Reduced models.** Their error is known only for cases like those in the test. In two published examples, both compared with the full model and not with a measurement, it was about 1% on average for the electrical wave and up to 25% for the pressure drop in artificial coronary segments. By our count, the gain begins there with use 52 and with use 79 at the earliest, and later if the runs for the test are counted.

|                                   | Fitting a lumped model                                                   | Mapping a stiffness                                                                                                                                                        | Reduced model                                                              |
|:----------------------------------|:-------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------|
| **What does it calculate?**       | A few parameters and their intervals                                     | One value at every point                                                                                                                                                   | The answer of a full model, faster                                         |
| **What does it leave out?**       | Errors that nobody described: a wrong flow, a missing part               | Fine detail, which the smoothness removes, and everything beside the wall                                                                                                  | Shapes that were not in the training                                       |
| **Which data does it need?**      | Pressure, flow, and the pressure of the veins, or an assumption about it | Movement of the wall, the load, and the size of the noise                                                                                                                  | Finished runs of the full model over the whole range of use                |
| **When is a simpler one enough?** | For the total resistance, a division of two mean values                  | If one value for the whole segment is enough, the speed of the pulse (see Lecture 4 §3). It gives no exact average, because stiff places are crossed faster and count less | If fewer runs are needed than training and test would take, the full model |

The four questions of the series for the three tasks of this lecture.

| Task                                       | Runs of the full model, for $n$ unknowns            |
|:-------------------------------------------|:--------------------------------------------------------|
| One round of a fit, changing each unknown  | $n+1$                                                 |
| One round of a fit with the adjoint method | 2, the second one linear                                |
| Filter with the fewest copies              | $n+1$ side by side                                    |
| Sensitivity by small changes               | $n+1$                                                 |
| Sobol indices                              | $K(n+2)$, with $K$ often in the thousands            |
| Many plausible parameter sets              | thousands to hundreds of thousands, one after the other |

Orders of magnitude for planning. With a run of an hour, only the first four rows are practical without a faster model, and with hundreds of unknowns only the second.

## 9. Open questions

- **How accurate is a measured flow in a patient?** The intervals of this lecture depend on it more than on anything else. We hold no study that compares two methods for the flow in a sufficient number of patients. To measure the same flow twice with two methods, as part of each modelling study, would answer it.
- **How long does the error of a measured pressure last?** The rule of §2 needs this time. The lecture pn5 (§5) found no measured value in the papers read for it. It could be found from a recording of a steady state.
- **How can the error of the model be described without hiding it in the parameters?** Proposals exist, but the data alone cannot separate the two (§2). Planned changes, such as a change of posture or a drug with a known effect, would show which parameters are real.
- **When may a reduced model be used for a new patient?** Tests with other shapes of the same artificial family do not answer this. What is missing is a warning that the present case lies outside the training. The check of §7 with the full equations was tried only on our wall.
- **Does it help the patient?** Whether a treatment chosen with fitted parameters is better than one chosen without them is a question for trials. The lecture hc9 of the series on physics-informed learning (section 6) discusses it for models that accompany a patient over time.

## 10. Check yourself

**Explain**

1.  Why can a better pressure sensor not make a resistance more certain than the flow?
2.  A recording is sampled 1,000 times per second in place of 100. Why may the estimate hardly improve?
3.  Why does a flow that reads 10% too high leave no trace in the residual?

**Estimate**

4.  The flow is known to 8%, the mean pressure to 4 mmHg, and the pressure of the veins to 3 mmHg. The pressure difference is 84 mmHg. How well is the resistance known?
5.  The noise of a pressure sensor is 3 mmHg and lasts for 0.1 s. How well is the mean pressure known after 20 s?
6.  A reduced model needs 200 full runs for its preparation and is five times faster than the full one. From which use on does it save time?
7.  A map has 500 unknowns, and the fit takes 30 rounds. How many solutions of the model does it need with and without the adjoint method?

**Diagnose**

8.  Two hospitals publish sensitivity indices for the same model. In one the resistance is the most important input, in the other the stroke volume. Has one of them made an error?
9.  After averaging 200 beats, the residual shows the same wave at the beginning of each ejection. What does it point to, and what does it say about the interval of the compliance?
10. A map of the aorta shows a stiff region where it runs along the spine. What do you check?
11. A filter reports a slow fall of the resistance. Its forecast errors are twice as large as stated, and all have the same sign. What do you change first?

**Decide**

12. A compliance was fitted with a model that lacks an inertance. May it be used to predict the effect of a drug that relaxes the small vessels? And the effect of a stiffer artificial aorta?
13. You can afford one more measurement for our adult: a pressure sensor with half the error, or a second measurement of the flow with another method. Which one do you choose?

**Research**

14. Plan a test that shows whether a reduced model of a narrowed artery may be used for a new patient.

Answers

1.  The resistance is the pressure difference divided by the flow, so a relative error of the flow goes into it in full. Better pressures remove only the other term (§1).
2.  If the error lasts for longer than a hundredth of a second, the additional samples repeat what is already known. The length of the recording counts (§2).
3.  A resistance that is 9% lower and a compliance that is 10% higher absorb it completely. The calculated pressure is identical (§§1 and 2).
4.  The pressure difference has an error of 5 mmHg, which is 6% of 84. √(8² + 6²) = 10% (§1).
5.  20 s ÷ (2 × 0.1 s) = 100 independent samples. 3 mmHg ÷ √100 = 0.3 mmHg (§2).
6.  200 ÷ (1 − 1/5) = 250, so from use 251 on (§7).
7.  With it, 2 × 30 = 60. Without it, 501 × 30 = 15,030 (§6).
8.  Not necessarily. The indices belong to one result and to the assumed ranges. Compare first whether both looked at the same result, for example the mean or the pulse pressure, and then the ranges (§4).
9.  It points to an error that is tied to the heartbeat, because it returns in the same place in every beat. A part that the model lacks is one possibility, and an instrument that distorts every beat alike is another. The interval describes only the noise, and it is too narrow around a value that may be wrong (§2).
10. Whether the spine hinders the movement and the model contains this. Without the contact, the hindrance is read as stiffness (§6).
11. The assumed speed of change is probably too small, so raise it and look at the forecast errors again. If their size stays wrong, the assumed noise is wrong or the model lacks something, and if neighbouring errors still resemble each other, the noise lasts or the model lacks something. If both are in order, the resistance need not have changed: a fast filter also turns a drifting pressure sensor or an unnoticed change of the flow into a change of the resistance. This needs a separate measurement (§5).
12. For the drug probably yes, if the flow stays as it was or is measured again. In our example the pulse pressure stayed within 1 mmHg. If the heart answers with more flow, the pressure falls less than predicted (see Lecture 3 §4). For the artificial aorta no: the model with the inertance fits the same data and predicts another pulse pressure (§3).
13. The second flow, with the errors assumed in §1. The flow is then the largest error, and a different method also reveals a wrong scale, which a repetition with the same device cannot (§§1 and 2).
14. Take full simulations of real vessels from patients who were not used in the training, some of them with a narrowing at a place that the training did not contain. Fix the tolerated error of the pressure drop in advance. Report the errors separately for cases inside and outside the training range, the time for the preparation, and whether the model gives a warning in the cases in which it fails. A comparison with measured pressures is a further step (§7).

## 11. Limits of the evidence

**In short.** Most numbers of this lecture come from an adult whom we made up, with errors that we assumed. They show how errors spread, and not how large they are in patients. We hold no comparative study on the accuracy of a measured flow. The published examples are single patients, bench tests, or simulations, mostly reported by those who developed the method.

- **The sizes of the errors are assumed.** This holds for 5 to 20% for the flow, 3 mmHg for the pressures, and 2 mmHg and 0.05 s for the noise. If the flow in your laboratory is known to 2%, the pressures become the limit.
- **The example is small.** A Windkessel has three parameters. In larger models more parameters can replace each other, so the difficulties shown here are the simplest ones.
- **The missing inertance is one case.** The error of 43% belongs to one chosen size. A larger inertance would give a smaller error of the compliance (see Lecture 3 §3).
- **Artificial data are friendly.** In §§5 to 7 the data come from the same model that is fitted. Real data add everything that the model leaves out.
- **One patient each.** The two flows that disagree come from one woman with a repaired heart defect, and the contact that looked like stiffness from another single patient. Both show that something can happen, and not how often.
- **Reduced models.** The preparation of 75 runs for the coronary segments is our inference from the number of stored pictures. Different computers were used, so the two columns of the table should not be compared with each other.

Table of evidence

| Result                                                                       | Source                                                | Kind of evidence                                               | Cases                                |
|:-----------------------------------------------------------------------------|:------------------------------------------------------|:---------------------------------------------------------------|:-------------------------------------|
| Resistance, kinds of error, predictions, indices, filter, wall, reduced wall | ours                                                  | calculation with artificial data                               | one made-up adult                    |
| Precision of a pressure measurement                                          | Nolte and Bertoglio 2022                              | statement of a review                                          | not given                            |
| Two flows that should agree                                                  | study of a patient with a repaired heart defect, 2025 | measurement in a patient                                       | 1                                    |
| Fit of a heart in parts                                                      | the same study                                        | authors’ own method                                            | 1                                    |
| Residuals and data for the test                                              | Colebank et al. 2024                                  | guideline                                                      | none                                 |
| Indices depend on the ranges                                                 | Salvador et al. 2023, and a study of heart muscle     | remarks and one comparison in simulations                      | 1 model each                         |
| 27 outlet parameters                                                         | Nolte and Bertoglio 2022 on the work of others        | simulation with artificial data                                | 1 aorta                              |
| Pressure and flow matched to 1%, pulmonary artery                            | Nolte and Bertoglio 2022 on the work of others        | simulation adjusted to measurements whose origin is not stated | not given                            |
| Stiffness of a tube                                                          | the same review on the authors’ own method            | bench test against a mechanical test                           | 1 tube                               |
| Stiffness of an aorta, contact                                               | the same review on the authors’ own method            | patient, without a measured stiffness                          | 1                                    |
| Reduced model of the electrical wave                                         | Pagani et al.                                         | simulation, authors’ own method                                | 1 idealised ventricle, 30 test cases |
| Reduced model of coronary segments                                           | Buoso et al. 2019                                     | simulation, authors’ own method, patent application            | 25 artificial test shapes            |

**To remember.** None of these rows shows that a fitted parameter improved the treatment of a patient. They show how a parameter is found and how it can mislead.

**To remember.** Use the calculations as a pattern and put in your own errors. The conclusions about what a longer recording can and cannot do remain, but the numbers will change.

## Further reading

- Nolte and Bertoglio (2022): a review of inverse problems in blood flow, from images to outlets and walls (Nolte and Bertoglio 2022).
- Colebank et al. (2024): a guideline for models of heart and vessels, with sections on parameters that data cannot fix and on residuals (Colebank et al. 2024).
- Westerhof et al. (2009): the Windkessel and the ways of estimating its compliance (Westerhof et al. 2009).
- Balaban et al. (2016): a readable example of the adjoint method for heart muscle, with its tests (Balaban et al. 2016).
- A review of reduced models for blood flow in vessels, with their limits (MacRaild et al. 2024).
- The background module M4 for the statistics, and M1 §8 and §9 for the adjoint method in general.
- In the series on physics-informed learning, pn5 on uncertainty, pn6 on fair comparisons of fast and full models, and hc9 (§3) on a flow borrowed from a finger cuff.

## References

- Balaban et al. 2016. Adjoint Multi-Start Based Estimation of Cardiac Hyperelastic Material Parameters using Shear Data. https://arxiv.org/abs/1603.03796
- Buoso et al. 2019. Reduced-order modeling of blood flow for noninvasive functional evaluation of coronary artery disease. https://interfacegroup.ch/content/uploads/2025/01/2019_Buoso_BMMB.pdf
- Colebank et al. 2024. Guidelines for mechanistic modeling and analysis in cardiovascular research. https://cheslerlab.org/wp-content/uploads/2024/10/colebank-et-al-2024-guidelines-for-mechanistic-modeling-and-analysis-in-cardiovascular-research.pdf
- Huang et al. 2025. Cardiovascular function changes following lung resection: a computational model to compare afterload increase and contractility loss mechanisms. https://arxiv.org/abs/2505.01264
- Inverse analysis of a 3D–0D closed-loop model. Inverse analysis of patient-specific parameters of a 3D–0D closed-loop cardiovascular model with an exemplary application to an adult tetralogy of Fallot case. https://pmc.ncbi.nlm.nih.gov/articles/PMC12618424/
- Lazarus et al. 2022. Sensitivity analysis and inverse uncertainty quantification for the left ventricular passive mechanics. https://pmc.ncbi.nlm.nih.gov/articles/PMC9132878/
- MacRaild et al. 2024. Accelerated simulation methodologies for computational vascular flow modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC10864099/
- Nolte and Bertoglio 2022. Inverse problems in blood flow modeling: A review. https://pmc.ncbi.nlm.nih.gov/articles/PMC9541505/
- Pagani et al. 2017. MATHICSE Technical Report Nr. 25.2017 November 2017. https://www.epfl.ch/labs/mathicse/wp-content/uploads/2018/10/Report-25.2017_SP_AM_AQ.pdf
- Salvador et al. 2023. Real-time whole-heart electromechanical simulations using Latent Neural Ordinary Differential Equations. https://arxiv.org/abs/2306.05321
- Tlałka et al. 2024. Sensitivity analysis of closed-loop one-chamber and four-chamber models with baroreflex. https://pmc.ncbi.nlm.nih.gov/articles/PMC11706439/
- Westerhof et al. 2009. The arterial Windkessel. https://link.springer.com/content/pdf/10.1007/s11517-008-0359-2.pdf
