# Uncertainty of physics-informed estimates

Source: https://xserban.github.io/folia/pinns/posts/pn5-uncertainty/ · Version 0.36 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [De Florio et al. 2024, Abstract], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains where the uncertainty of an estimated parameter or a predicted flow comes from, how an interval is obtained, and how one finds out whether the interval deserves its stated percentage. The lecture builds on Lecture 1, which introduces the running example, and refers to Lecture 4 for the consequences of a wrong wall. The background module M4 contains the statistics.*

## Introduction

Lecture 1 estimated the ratio of pressure gradient and viscosity in an artery from noisy velocities. Ten networks agreed closely, and all of them were about 1.6% too high, because they had learned from the same noisy data (see Lecture 1 §3). A single number without an interval hides this, and an interval calculated from the agreement of the ten networks would have missed the true value.

This lecture is about intervals: for a parameter such as the stiffness of the arteries, for a predicted pressure, and for the output of an operator. A stated 90% interval should contain the true value in about 90 of 100 comparable cases. The fraction that is actually reached is called coverage. It cannot be read from the interval, however carefully the interval was calculated. It has to be derived from assumptions or counted on cases with a known answer.

**Running example.** The artery of this series has the size of a carotid, with a radius of 4 mm, a flow of 6 mL/s, and a viscosity of 3.5 mPa·s. New in this lecture is the pressure that drives the flow. After the heart valve closes, the pressure in the arteries falls while the blood drains through the small vessels downstream. The speed of this fall contains information on the resistance of the small vessels and on the elasticity of the large ones. Both values describe the whole circulation, into which the heart pumps 80 mL/s on average, and not the one carotid with its 6 mL/s. We calculate with the excess pressure, the pressure above the level towards which it falls. It starts at 90 mmHg and drops to 63 mmHg within 0.56 s, the diastole of a heart that beats 72 times per minute.

> **Calculation.** Pressure decay of the example: Time constant = 1.00 mmHg·s/mL × 1.60 mL/mmHg = 1.60 s; Diastole: 0.67 × 60 s ÷ 72 = 0.558 s, with 100 samples per second 56 samples; 90 mmHg × exp(−0.558 ÷ 1.60) = 63 mmHg

Artery and pressure are made up, with round values, and they describe no patient or dataset. The measurements are synthetic: exact values with random noise added. This allows us to repeat the measurement thousands of times and to count how often an interval contains the truth, which is impossible in a patient. A real pressure curve is harder to interpret. Waves are reflected, the elasticity changes with the pressure, the sensor has errors of its own, and the true values are never known.

The fall of the pressure follows a formula with two unknowns. Fitting it requires no network, and in our calculations we use none. An ordinary fit takes milliseconds, so the coverage can be counted, and the errors of the training do not obscure the effect of the noise. The conclusions on noise, data, and wrong models carry over to a network as minimum requirements: a network that is trained on the same data with the same assumptions about the noise cannot obtain information that the data do not contain. The additional uncertainty that the network itself contributes is the subject of §5 and §6, where studies from the literature supply the numbers.

**Outline.** §1 distinguishes three sources of uncertainty. §2 asks which parameters a pressure curve determines at all. §3 contains the main calculation: how the coverage falls if the size or the persistence of the noise is misjudged. §4 converts an uncertain radius into an interval for the pressure gradient. §5 compares methods that attach an uncertainty to a network, and §6 does the same for operators. §7 explains how intervals can be corrected with calibration cases, and §8 what remains of this correction in a new hospital.

**To remember.** Treat the percentage of an interval as a claim that needs its own evidence. Ask on how many cases with a known answer it was counted, and whether these cases resemble the one at hand.

## 1. Three sources of uncertainty

**In short.** An estimate can be uncertain because the measurements are noisy, because there are few of them, or because the equation is wrong. More data reduce the effect of the first two. They do not help against a wrong equation. In our example with a wrong model, ten times as many samples reduce the coverage of a 90% interval in the middle of the curve from 78% to 18%.

A band round a predicted curve usually answers one question: how much would the curve change if the same measurement were repeated and analysed in the same way? Whether the analysis itself was right is a separate question. To keep the two apart, the literature distinguishes three sources of uncertainty.

### Noise, few data, and a wrong model

De Florio et al. describe the sources in a study of the circulation (De Florio et al. 2024):

- **Noise** (aleatoric uncertainty): the scatter of the measurements, which remains for each single value however many are taken.
- **Few data** (epistemic uncertainty): the uncertainty of the fitted curve, which shrinks when informative data are added. We also count numerical errors here, such as those of an unfinished training, because more work reduces them.
- **A wrong model** (model-form uncertainty): the equation, or an assumption about the vessel, does not describe the real system [De Florio et al. 2024, Abstract].

In the example, the arteries behave like an elastic reservoir that empties through a resistance, the Windkessel model (see the background module M5 §13). With the resistance $R_a$ and the compliance $C_a$, the volume that the reservoir takes up per unit of pressure, the excess pressure during diastole is

$$
P_e(t) = P_{e,0}\, e^{-t/\tau_{\mathrm{WK}}}, \qquad \tau_{\mathrm{WK}} = R_a C_a .
$$

The *time constant* $\tau_{\mathrm{WK}}$ is 1.60 s. The pressure is read 100 times per second with noise of 2.06 mmHg, the value of De Florio et al. for the arterial pressure [De Florio et al. 2024, Table 1], which is 2% of its maximum. Starting pressure and time constant are fitted by least squares. If each deviation is independent of the others, the time constant has a standard deviation of about 0.06 s, or 4%.

> **Calculation.** Standard deviation of the fitted time constant: Least squares with two unknowns, starting pressure and time constant; Independent noise of 2.06 mmHg, 56 samples, linear approximation: 0.058 s, or 3.6%; 90% interval: ±1.645 × 0.058 = ±0.095 s; With 1,000 samples per second: 0.018 s

A single new reading scatters by 2 mmHg round the curve. The curve itself is known to 0.3 mmHg in the middle of diastole. With ten times as many samples, the second value falls to 0.1 mmHg and the first remains.

**To remember.** State whether a band describes the curve or the next measurement. For the same data the two can differ by a factor of seven, as here, and only the first becomes narrower with more data.

### More data with a wrong model

Real arteries become stiffer as the pressure rises. Suppose, therefore, that the data come from arteries whose compliance grows from 1.60 to about 2.0 mL/mmHg while the pressure falls, and that the analyst still fits a constant compliance. The fitted curve then deviates from the true one by at most 0.5 mmHg on average, a quarter of the noise of a single sample. In a plot of one beat it would hardly be noticed.

> **Calculation.** Trace of the wrong model in the residuals: Largest mean deviation of the fitted curve: 0.5 mmHg, at the start; Noise of a single sample: 2.06 mmHg, or 4 times as large

| Samples per second | Standard deviation of the curve | Covered, right model | Covered, wrong model |
|-------------------:|--------------------------------:|---------------------:|---------------------:|
|                100 |                       0.28 mmHg |                  91% |                  78% |
|                400 |                       0.14 mmHg |                  90% |                  49% |
|              1,000 |                       0.09 mmHg |                  89% |                  18% |

> **Calculation.** 90% interval of the curve in the middle of diastole, 4,000 repetitions each: Data from a compliance of 1.60 × exp(−0.01 × (P − 90)) mL/mmHg, fitted with a constant compliance; 100 samples per second: standard deviation 0.28 mmHg, mean deviation 0.22 mmHg, covered 78%, with the right model 91%; 400 samples per second: standard deviation 0.14 mmHg, mean deviation 0.23 mmHg, covered 49%, with the right model 90%; 1,000 samples per second: standard deviation 0.09 mmHg, mean deviation 0.23 mmHg, covered 18%, with the right model 89%; Mean fitted time constant 1.81 s

The table counts how often the 90% interval contains the true curve in the middle of diastole. With the right model the coverage stays near 90%. With the wrong one it falls as the data increase, because the interval shrinks and the deviation stays. The fitted time constant is 1.81 s, a compromise between the values that the arteries pass through during the decay.

**Figure 1.** More data narrow the band round a wrong curve. The vertical axis shows the difference from the true pressure, so that the true curve is the horizontal line at zero. The thin line is the average fitted curve, and the shaded band is the 90% interval round it. *Try:* reduce the number of samples, and the wider band contains the true curve again. Then choose the right model. *Simplified:* independent noise of known size, one diastole, and one kind of wrong model.

The size of this effect depends on how wrong the model is, and here we chose it. The direction does not depend on the choice: if the noise is independent from sample to sample, enough data make the interval narrower than any fixed deviation. In a physics-informed network the equation loss enforces the assumed model, so that a small residual does not protect against this error (see Lecture 1 §5 for a wrong wall with a small residual).

**To remember.** If the interval becomes narrower with more data, this says nothing about the model. Fit a second plausible model as well. If the results differ by more than the interval, the choice of the model belongs in the stated uncertainty.

### A case from the literature

De Florio et al. estimated pressures and flows of a circulation model with six equations, one per compartment [De Florio et al. 2024, Section 2 The CVSim-6 cardiovascular model], using their own variant of a physics-informed network. They repeated the training 100 times, each time with fresh random noise and new starting weights [De Florio et al. 2024, Section 3.3 Uncertainty Quantification]. This took about 10 minutes [De Florio et al. 2024, Section 5.1 Ablation study under combined aleatoric and epistemic uncertainty, ‘5.1.1 Sta…]. The standard deviation of the estimated arterial pressure, from noise and random starting weights together, decreased to about 3 mmHg after a few heartbeats [De Florio et al. 2024, Section 5.1 Ablation study under combined aleatoric and epistemic uncertainty, ‘5.1.1 Sta…]. This is more than the noise of a single reading, 2.06 mmHg. The value is not comparable with the 0.3 mmHg of our fitted curve, which comes from the noise alone.

Two conditions limit what this shows. The data were synthetic and came from the same equations that were then fitted, an inverse crime, which removes the third source by construction. In a separate test the authors used a wrong equation on purpose, a constant resistance of the lung vessels in place of one that depends on the flow. They added a learned correction, which almost removed the systematic error of the pressure in the lung artery [De Florio et al. 2024, Section 5.2 Misspecified compartment: linear approximation of non-linear pulmonary resist…], but the estimated flow through the lungs became very uncertain [De Florio et al. 2024, Section 5.2 Misspecified compartment: linear approximation of non-linear pulmonary resist…]. Secondly, fresh noise is available only if the exact curve is known. For a patient there is one recording, and the repetitions have to come from the fitted curve with noise of an assumed size. The method then inherits that assumption. The study does not report how often its intervals contained the true values.

A network is not necessary for a model of this kind, since equations in time alone can be fitted with a standard solver. Its possible advantage lies in problems where each solution is expensive, or where a velocity field in space has to be found as well.

**To remember.** Check how the repetitions behind an interval were produced. Fresh noise of assumed size, added to a curve from the same equations, tests the arithmetic of a method. It tests neither the size of the noise nor the equations.

## 2. What the data determine

**In short.** Some parameters cannot be found from a measurement, however precise it is. A falling pressure determines the product of resistance and compliance but neither of them alone. A measured mean flow separates the two. Other parameters can be found in principle but hardly in practice: if the level towards which the pressure falls is unknown as well, the time constant from a single beat becomes almost worthless.

A method can return an interval for every parameter that it is given, including a parameter about which the data say nothing. In that case the interval reflects the starting values or the prior distribution. Before discussing how to calculate intervals, one therefore has to ask which quantities the data determine. This property is called identifiability.

### A product instead of two parameters

Lecture 1 §3 met this problem for the velocity in a vessel, which determines only the ratio of pressure gradient and viscosity. The pressure in diastole has the same difficulty with a product.

The curve depends on $R_a$ and $C_a$ only through $\tau_{\mathrm{WK}} = R_a C_a$. A resistance of 1.00 with a compliance of 1.60, a resistance of 1.25 with 1.28, and a resistance of 2.00 with 0.80 therefore give exactly the same pressure at every moment. More samples or a better sensor cannot distinguish them.

> **Calculation.** Pairs with the same product: 1.00 × 1.60 = 1.60 s; 1.25 × 1.28 = 1.60 s; 2.00 × 0.80 = 1.60 s

A second measurement can. Averaged over whole beats, the reservoir neither fills nor empties, and the mean flow equals the mean excess pressure divided by the resistance. With a mean flow of 80 mL/s from the heart into all arteries and a mean excess pressure of 80 mmHg, the resistance is 1.00 mmHg·s/mL, and the compliance follows from the time constant. If the flow is known only to 10%, the uncertainty of the compliance is 11%, almost all of it from the flow.

> **Calculation.** Resistance and compliance with the mean flow: Resistance = mean excess pressure ÷ mean flow = 80 mmHg ÷ 80 mL/s = 1.00 mmHg·s/mL; Compliance = time constant ÷ resistance = 1.60 s ÷ 1.00 = 1.60 mL/mmHg; Mean flow uncertain by 10%, time constant by 3.6%: compliance uncertain by √(10² + 3.6²) = 10.6%

**Figure 2.** The falling pressure alone allows many pairs of resistance and compliance, and the mean flow selects one. The shaded area marks the pairs that fit the measurements well. The line joins all pairs with a product of 1.60 s, and the dot is the true pair. *Try:* add the mean flow, known to 10% or to 3%. *Simplified:* noise of known size, independent from sample to sample, and a mean flow whose error is normally distributed.

**To remember.** Report the combination that the data determine, here the time constant, before its parts. If the parts are needed, name the additional measurement that separates them, because its error often dominates the result.

### Determined in principle, but not in practice

The second kind of problem is harder to notice, because the formula permits a unique answer. The literature calls it *practical* non-identifiability, in contrast to the *structural* kind above.

So far we assumed that the level towards which the pressure falls is known. In a patient it lies above zero and is not measured directly. If it is fitted as a third unknown, the standard deviation of the time constant rises from 0.06 s to 1.3 s, almost the value of the time constant itself. The number comes from a linear approximation, which is no longer accurate for so large an uncertainty, but the conclusion is clear. Within 0.56 s only the first third of the time constant is seen, and a slow decay to a low level looks like a faster decay to a higher one.

> **Calculation.** The pressure towards which the decay tends as a third unknown: Same noise and samples, linear approximation; Standard deviation of the time constant: 1.27 s instead of 0.058 s; With 1,000 samples per second: 0.40 s

The network does not remove the problem, and it may conceal it. A physics-informed network with three trainable parameters returns three numbers. In the study of De Florio et al., the arterial compliance was estimated in the last of six scenarios, with few pressures available. There the uncertainty of the pressures in both ventricles doubled [De Florio et al. 2024, Section 5.1 Ablation study under combined aleatoric and epistemic uncertainty, ‘5.1.1 Sta…]. The authors attribute this to the fact that the measured pressure can be explained by a change of the ventricular volume or of the compliance [De Florio et al. 2024, Section 5.1 Ablation study under combined aleatoric and epistemic uncertainty, ‘5.1.1 Sta…].

Three checks help before a network is trained. An analysis of the equations shows which parameters or combinations are determined by perfect data, that is, structurally. Daneker et al. place this analysis before the training, and after it an analysis of the practical kind, which uses the estimated values [Daneker et al. 2022, Section 1 Introduction]. A profile likelihood fixes one parameter at a series of values and fits the others again each time. If the fit hardly becomes worse, the data do not determine the parameter. Wieland et al. recommend it over the common approximation from the curvature at the best fit, which they consider severely deficient [Wieland et al. 2021, Abstract]. The background module M4 §3 explains the curvature, and M4 §11 the profile. Finally, a fit can be started from different values. Results that differ with equal quality of fit indicate a parameter that is not determined.

**To remember.** Fix a doubtful parameter at two very different values and fit the rest again. If the measurements are reproduced equally well, an interval for this parameter describes the assumptions of the method and not the patient.

## 3. Coverage of an interval

**In short.** A 90% interval keeps its promise only if its assumptions about the noise are right. In our example the coverage falls to 57% if the noise is assumed at half its size, and to 46% if the deviations persist for 0.05 s, a duration that we chose, although independent deviations were assumed. Faster sampling makes the second error worse. A published analysis of blood pressure measured in a mouse points in the same direction: the interval became five times as wide when persistent deviations were allowed for.

Suppose that the parameters are identifiable and the model is right. What remains is the noise. Its size and its behaviour in time have to be assumed for every interval, and the assumption is often made by the software. This section examines how much depends on it.

### Counting instead of believing

The word *interval* covers two ideas. A confidence interval belongs to a procedure that contains the true value in 90% of repetitions. A credible interval contains 90% of the probability that remains after prior knowledge and data have been combined. The second does not promise the first. If the assumed distributions are right, a credible interval also contains the true value in 90% of cases, on average over true values that follow the prior distribution, and Bayesian predictions are well calibrated [Fong and Holmes 2021, Abstract]. If they are wrong, the coverage can be poor [Fong and Holmes 2021, Abstract]. For both kinds, the test is to count.

We repeat the measurement of one diastole 20,000 times with fresh noise, fit the time constant each time, and count how often the 90% interval contains the true value of 1.60 s. If the noise is as assumed, independent and of 2.06 mmHg, the count is 90%.

Now the noise is assumed too small, at 1.0 instead of 2.06 mmHg, for example because the data sheet of the sensor was used and the movement of the patient was not considered. Each interval is then only half as wide as it should be, and it contains the true value in 57% of the cases.

> **Calculation.** Coverage if the noise is assumed too small: Interval too narrow by 1.0 ÷ 2.06 = 0.485; Covered: 2Φ(0.485 × 1.645) − 1 = 57.5%; 20,000 simulated repetitions: 57%

An error of this kind can be found. The differences between data and fitted curve, the *residuals* of the fit, scatter by about 2 mmHg (not to be confused with the residual of an equation in Lecture 1), and their size contradicts the assumption. The noise level can also be estimated from them. If the deviations are independent, this repairs the interval.

**To remember.** Compare the assumed noise with the scatter of the residuals before trusting an interval. A mismatch by a factor of two is easy to see, and it reduces a nominal 90% to less than 60%.

### Noise that persists

The second assumption receives less attention. The usual formula treats 56 samples as 56 independent pieces of information. Many disturbances last longer than the distance between two samples: the catheter moves, the patient breathes, or the monitor smooths the signal. If one value is too high, its neighbours are then too high as well. The statistical name is correlated noise.

We give the deviations the correct size of 2.06 mmHg and let them persist for 0.05 s. More precisely, the correlation between two deviations falls exponentially with their distance in time and reaches 37% after 0.05 s. The analyst does not know this and assumes independent noise. The interval for the time constant now contains the true value in only 46% of 20,000 repetitions. The estimates scatter almost three times as much as the analysis claims. If the size is assumed too small in addition, the coverage is about 23%.

> **Calculation.** Coverage if deviations persist for 0.05 s: Correlation of two deviations at the distance Δt: exp(−Δt ÷ 0.05 s), size 2.06 mmHg, as assumed; True standard deviation of the fitted time constant 0.16 s, claimed 0.059 s; 20,000 simulated repetitions: 46% covered, linear approximation 45%

> **Calculation.** Both errors together: Deviations persist for 0.05 s, and their size is assumed as 1.0 instead of 2.06 mmHg; Claimed ÷ true standard deviation = 0.028 ÷ 0.157 = 0.18; Covered, linear approximation: 23%

**Figure 3.** Persistent deviations scatter the estimates more widely, and the intervals do not show it. Each horizontal bar is the 90% interval from one repeated measurement of the same diastole. The vertical line is the true time constant. Bars that miss it are drawn in a second colour and with an open dot. *Try:* draw 40 new repetitions several times and watch the count vary. Then change the duration of the deviations and the assumed size of the noise. The sentence below the figure also gives the long-run value, 46% in the first state. The set shown at first consists of the first 40 repetitions of the program and was not selected. *Simplified:* 40 repetitions are too few for a precise percentage. The model is right, and only the noise is misjudged.

The duration of 0.05 s is our assumption. It corresponds to about a tenth of the diastole, and we have found no measured value for arterial pressure in the papers read. The result therefore has to be judged by how it changes with the assumptions.

| Change of the assumption                              | Coverage |
|:------------------------------------------------------|---------:|
| Independent deviations                                |      90% |
| Duration 0.01 s                                       |      75% |
| Duration 0.02 s                                       |      61% |
| **Duration 0.05 s**                                   |  **46%** |
| Duration 0.1 or 0.2 s                                 |      38% |
| Duration 2 s, longer than the diastole                |      64% |
| 0.05 s, smooth instead of jagged deviations           |      45% |
| 0.05 s, only half of the variance persists            |      58% |
| 0.05 s, deviations swing round the curve every 0.15 s |      73% |

> **Calculation.** Coverage of the 90% interval for other durations, 20,000 repetitions each: 0.01 s: 75%; 0.02 s: 61%; 0.05 s: 46%; 0.1 s: 38%; 0.2 s: 38%; 0.5 s: 43%; 2.0 s: 64%

> **Calculation.** Coverage for other forms of the correlation, duration 0.05 s: Correlation exp(−Δt ÷ 0.05 s): 46%; Smooth deviations, exp(−(Δt ÷ 0.05 s)²): 45%; Half of the variance persists and half is independent: 58%

Jagged and smooth deviations of the same size and duration have nearly the same effect. The duration matters more, and so does the share of the variance that persists. Deviations that swing from one side of the curve to the other and back every 0.15 s partly cancel. With this period the coverage is 73%. With a period of 0.10 s it is 87%, because faster swings cancel more, and with 0.30 s it is 55%. Even 0.01 s, the distance between two samples, reduces the coverage to 75%. Very long deviations are less harmful for the time constant, because they shift the whole curve and leave its shape almost unchanged.

> **Calculation.** Deviations that swing round the curve, 200,000 repetitions each: Correlation exp(−Δt ÷ 0.05 s) × cos(2π Δt ÷ period), size 2.06 mmHg; Period 0.1 s: 87% covered; Period 0.15 s: 73% covered; Period 0.3 s: 55% covered

**To remember.** Plot the residuals in the order of time. If several neighbours lie on the same side of the curve again and again, the number of samples overstates the information, and the interval is too narrow.

### Remedies that fail and remedies that work

Two obvious remedies do not work. *Sampling faster* adds values that repeat the same deviation. With 10 samples per second the time constant scatters by 0.19 s, and with 1,000 it still scatters by 0.16 s. The calculated interval, however, becomes nine times narrower, and the coverage falls from 88% to 16%. *Estimating the noise level from the fit* does not help either. The fitted curve follows part of the slow deviations, the residuals look smaller than the noise is, and the coverage drops further, to 39%.

> **Calculation.** Sampling rate with deviations that persist for 0.05 s: 10 samples per second: true standard deviation 0.19 s, claimed 0.170 s, covered 88%; 100 samples per second: true standard deviation 0.16 s, claimed 0.059 s, covered 46%; 1,000 samples per second: true standard deviation 0.16 s, claimed 0.019 s, covered 16%

> **Calculation.** Noise level estimated from the fit, deviations that persist for 0.05 s: Estimated size 1.8 instead of 2.06 mmHg, because the curve follows part of the deviations; Covered: 39%; For comparison, independent noise: 89%

One check and two remedies help in the example:

- **Examine the residuals.** With independent noise, the correlation between neighbouring residuals lies between −0.25 and 0.18 in most repetitions, and with a duration of 0.05 s between 0.5 and 0.84. The two cases are well separated even with a single beat. If only half of the variance persists, the ranges overlap, and one beat may not reveal it. [Calculation: Correlation of neighbouring residuals, middle 90% of 20,000 repetitions: Independent noise: −0.25 to 0.18; Deviations that persist for 0.05 s: 0.50 to 0.84; Half of the variance persists: 0.00 to 0.52]
- **Use several beats.** Fit each beat separately, and take the scatter of the results. With ten beats, the interval from this scatter covers the true value in 90% of the repetitions, and the interval from the ten individual fits in 44%. [Calculation: Mean time constant of ten beats, deviations that persist for 0.05 s within a beat, 20,000 repetitions: Interval from the spread of the ten values, 1.833 × standard deviation ÷ √10: 90% covered; Interval from the ten fits with independent noise: 44% covered] The method requires no knowledge of the duration. It fails if a disturbance affects all beats in the same way, such as a sensor that always reads too high.
- **Put the persistence into the analysis.** If its form and duration are known, the fit with the correct correlation covers 90% again. The interval is then more than twice as wide. [Calculation: Fit with the correct correlation: Standard deviation of the time constant 0.15 s, claimed 0.15 s; Covered: 90%]

The same questions arise in the check with withheld data (see Lecture 1 §6). Whether the deviations from new data are too large can be judged only if the size of the noise is known from another source. A pattern in the deviations, such as a trend across the radius, can be a sign of a wrong wall without this knowledge, as long as the noise is independent from one measured value to the next. Persistent deviations produce patterns of their own. In a pressure curve, a pattern alone therefore does not show that the model is wrong.

**To remember.** Derive the interval from the scatter between beats, days, or observers whenever such repetitions exist. They contain disturbances that a formula for a single recording leaves out.

#### The formula for persistent noise (research level)

Near the solution, the fitted time constant is a weighted sum of the deviations $\varepsilon_i$ of the $n$ samples, $\hat\tau_{\mathrm{WK}} - \tau_{\mathrm{WK}} \approx \sum_i h_i \varepsilon_i$. The weights $h_i$ follow from the derivatives of the curve with respect to the unknowns (see M4 §3, which writes $w_i$ for them). If the deviations have the standard deviation $\sigma$ and the correlation $\rho_{ij}$, the variance is

$$
\mathrm{Var}(\hat\tau_{\mathrm{WK}}) \approx \sigma^2 \sum_{i=1}^{n}\sum_{j=1}^{n} h_i h_j \rho_{ij}.
$$

The usual formula keeps only the terms with $i=j$, and their sum falls in proportion to $1/n$. For persistent deviations the terms between neighbours have the same sign, because $h_i$ changes slowly. When the sampling becomes faster, the double sum tends to a fixed value instead of zero. For a normally distributed estimate, the coverage follows from the ratio of the claimed to the true standard deviation as $2\Phi(1.645\,\sigma_{\text{claimed}}/\sigma_{\text{true}})-1$, where $\Phi$ is the distribution function of the normal distribution. For 0.05 s the formula gives 45%, against 46% in the simulation. The agreement shows that the linear approximation is sufficient here, although the curve is not linear in the time constant.

**To remember.** The formula needs only the derivatives of the fitted curve and an assumed correlation. It can therefore be evaluated for several plausible durations in a few lines, without refitting the data.

### A published case with measured pressure

Paun et al. examined the same problem with measured data (Paun et al. 2020). They fitted a one-dimensional flow model of 21 arteries of the lung [Paun et al. 2020, Synthetic data] to the pressure in the main artery of the lung, which a catheter recorded in a mouse, averaged over 20 heartbeats [Paun et al. 2020, Physiological data]. The model was solved numerically, without a physics-informed network, and a statistical approximation accelerated the two analyses shown here (see the notes at the end). One analysis assumed independent deviations. The second one, which the authors propose, allowed for deviations that are correlated in time.

| Analysis of the measured pressure |          Stiffness parameter, 10⁴ g/(cm·s²) | 95% credible interval |
|:----------------------------------|--------------------------------------------:|----------------------:|
| Independent deviations            | 5.17 [Paun et al. 2020, Physiological data] |          5.09 to 5.25 |
| Correlated deviations             | 4.31 [Paun et al. 2020, Physiological data] |          3.91 to 4.72 |

The second interval is five times as wide, and the two do not overlap. The true stiffness of the mouse is unknown, so neither value can be checked directly. A statistical criterion for the choice between models favoured the analysis with correlated deviations, although its curve lay further from the measurements [Paun et al. 2020, Physiological data]. The authors also repeated the analysis with 20 synthetic data sets that contain correlated deviations. With the assumption of independence, the true values lay in the outer tails of the calculated distribution for most data sets [Paun et al. 2020, Importance of correcting for model mismatch]. The article does not state the coverage as a number.

> **Calculation.** Stiffness parameter with and without the mismatch, width of the 95% intervals: Ignored: 5.25 − 5.09 = 0.16; Included: 4.72 − 3.91 = 0.81; 0.81 ÷ 0.16 = 5.1

Three qualifications belong to this result. The estimates themselves did not improve: with synthetic data their error was slightly smaller for the simple analysis, 0.02 against 0.03 [Paun et al. 2020, Synthetic data] in relative squared deviation. The authors point this out themselves and add that a small error of the estimates does not exclude a much too narrow interval [Paun et al. 2020, Synthetic data]. They prefer a measure that judges estimate and interval together, the probability density that the analysis assigns to the true values. By this measure the simple analysis was clearly worse for the four parameters that the data determine [Paun et al. 2020, Synthetic data], whereas, in the three data sets that the article shows as examples, the wider distribution of the other analysis contained the true values [Paun et al. 2020, Synthetic data]. They also conclude that neglecting the correlated part distorts the estimates [Paun et al. 2020, Importance of correcting for model mismatch], which the squared deviation does not show. The gain lies in the interval. Secondly, the correlated part contains errors of the model as well as of the sensor, and the two could not be separated [Paun et al. 2020, Model mismatch]. The authors name smoothing and averaging of the signal, and vessel shapes taken from another mouse [Paun et al. 2020, Model mismatch], among the possible causes. Thirdly, the data come from one mouse [Paun et al. 2020, Limitations and future directions], and the article gives no duration that could replace our 0.05 s.

**To remember.** A much wider interval after allowing for correlated deviations is no failure of the analysis. It shows that the narrow interval counted the same information several times.

## 4. An uncertain radius

**In short.** The radius of a vessel is read from an image and is itself uncertain. If the flow is given, a radius that is 5% too small makes the pressure gradient 23% too large. An uncertain radius therefore produces a wide interval that extends further upwards than downwards. In our example the flow is known to 5%. A 90% interval that contains only this error covers the true pressure gradient in 54% of the cases if the radius is uncertain by 2.5%, and in 31% if it is uncertain by 5%.

In the calculations so far, the shape of the vessel did not appear, because the pressure was described by a resistance. As soon as velocity, pressure gradient, or wall shear stress in a particular artery is of interest, the wall enters. Lecture 4 §5 calculated the effect of one wrong wall. Here the wall is unknown within a range, and the question is which range of results follows.

### The given quantity

In the straight artery with steady flow $Q$, viscosity $\mu$, and radius $R$, the pressure gradient $G$ and the wall shear stress $\tau_w$ are

$$
G = \frac{8\mu Q}{\pi R^4}, \qquad \tau_w = \frac{4\mu Q}{\pi R^3}.
$$

If the radius is drawn as 3.8 instead of 4.0 mm, 5% too small, and the flow of 6 mL/s is known, the pressure gradient comes out 23% and the wall shear stress 17% too large. If instead the mean velocity is known, for example from ultrasound, the errors are 11% and 5%, but the flow, velocity times area, is then 10% too small.

> **Calculation.** Radius drawn 5% too small, 3.8 instead of 4.0 mm: Flow given: pressure gradient × 1 ÷ 0.95⁴ = 1.23, wall shear stress × 1 ÷ 0.95³ = 1.17; Mean velocity given: pressure gradient × 1 ÷ 0.95² = 1.11, wall shear stress × 1 ÷ 0.95 = 1.05, flow × 0.95² = 0.90

The factor between the error of the radius and the error of the result thus depends on what was measured. The rule of the fourth power holds for the pressure gradient at a given flow. Applied to a measurement of velocity, it would double the error.

**To remember.** Write down which quantity was measured before converting an error of the radius. The same radius error has an effect of 23% or 11% on the pressure gradient, depending on whether flow or mean velocity is given.

### From an interval of the radius to an interval of the result

Suppose that the radius is normally distributed round 4.0 mm with a standard deviation of 5%, or 0.2 mm. The value is an assumption, chosen as a round number. Its 90% interval extends from 3.67 to 4.33 mm. Since the pressure gradient falls steadily with increasing radius, the ends of the interval can be converted directly. The wide end gives 152 Pa/m, the narrow end 294 Pa/m, and the central value is 209 Pa/m.

> **Calculation.** From an interval of the radius to intervals of the results: Standard deviation 5%: radius 4.0 ± 1.645 × 0.2 mm, or 3.67 to 4.33 mm; Pressure gradient, proportional to 1 ÷ radius⁴: 152 to 294 Pa/m, or −27% to +41%; Wall shear stress, proportional to 1 ÷ radius³: 0.33 to 0.54 Pa; Standard deviation 2.5%: pressure gradient 178 to 247 Pa/m

The interval extends 27% downwards and 41% upwards. A symmetric statement such as “209 ± 34%” would misplace both ends.

**Figure 4.** An uncertain radius becomes a wide and lopsided interval for the pressure gradient. The curve is the pressure gradient that belongs to each radius. The thick bar on the horizontal axis is the 90% interval of the radius, and the bar on the vertical axis the resulting interval of the pressure gradient. *Try:* change the uncertainty of the radius, and give the mean velocity instead of the flow. The curve becomes flatter and the interval narrower. *Simplified:* a straight, round artery with steady flow, in which only the radius is uncertain.

For a vessel of irregular shape there is no such formula. The calculation is then repeated with several plausible walls, and the scatter of the results is reported. This is where the running time of the method matters. A numerical solver or a network with a fixed wall has to be run once per wall, whereas an operator that accepts the shape as an input can process many walls quickly, if its error is small compared with the effect of the wall (see Lecture 2 §7).

**To remember.** Convert both ends of the radius interval if the radius is uncertain by more than about 2%. For the pressure gradient at a given flow, multiplying the relative uncertainty by four is a good estimate for smaller values, but for larger ones it hides that a radius drawn too small does more damage than one drawn too large.

### An interval that leaves the radius out

In practice the wall is often drawn once and then treated as known. Let the flow have a standard deviation of 5%, and calculate a 90% interval for the pressure gradient from this alone. If the radius has an error of its own that the analysis does not mention, the coverage falls:

| Standard deviation of the radius | Coverage, flow given | Coverage, mean velocity given |
|---------------------------------:|---------------------:|------------------------------:|
|                                0 |                  90% |                           90% |
|                               1% |                  80% |                           87% |
|                             2.5% |                  54% |                           76% |
|                               5% |                  31% |                           54% |

> **Calculation.** Coverage of an interval for the pressure gradient that contains only the error of the flow: Flow with a standard deviation of 5%, radius with an independent error, both normally distributed; Radius 0%: 90%; Radius 1%: 80%; Radius 2.5%: 54%; Radius 5%: 31%; If the mean velocity is measured instead of the flow, 1%, 2.5%, and 5%: 87%, 76%, and 54%

If flow and radius are both uncertain by 5%, the radius contributes about 94% of the variance. This holds approximately, for small errors that are independent of each other. If the flow was itself calculated from the radius and a velocity, the two errors are linked, and the calculation has to start from radius and velocity. A more precise flow measurement would hardly improve the result. It would even lower the coverage in the table, because the stated interval, which leaves out the radius, would become narrower while the error of the radius remained. With a flow known to 2%, the 54% and 31% become 25% and 13%, and with a flow known only to 10% they become 76% and 54%.

> **Calculation.** Contribution of radius and flow, each with a standard deviation of 5%: Radius: 4 × 5% = 20%, squared 400. Flow: 5%, squared 25; Share of the radius in the variance: 400 ÷ 425 = 94%

> **Calculation.** The same coverage for other uncertainties of the flow, flow given: Radius uncertain by 2.5%, flow by 2%, 5%, and 10%: 25%, 54%, and 76%; Radius uncertain by 5%: 13%, 31%, and 54%

The calculation assumes that the drawn radius deviates by the same proportion along the whole vessel. Random deviations that point inwards at one place and outwards at another partly cancel. A small systematic error remains, because a place drawn too narrow raises the pressure gradient more than a place drawn too wide by the same amount lowers it: if the local deviations have a standard deviation of 5%, the calculated fall in pressure along the vessel is on average about 2.6% too large. This is an approximation for small deviations. Lecture 4 §5 compares three studies of uncertain walls. One of them, by Colebank et al., segmented one image of an excised mouse lung 25 times, each time with other settings of the program. The standard deviation of the radius reached 21% of the mean in the most variable of 32 vessels [Colebank et al. 2019, 3.2. Inverse uncertainty quantification]. Such repeated segmentations show the scatter and not the common error. If every segmentation of an image is too narrow because the image is blurred, their agreement is as misleading as that of the ten networks in Lecture 1.

> **Calculation.** Mean effect of local deviations of the radius, flow given: Each short piece treated as a straight tube, deviations with a standard deviation of 5%; A piece 5% narrower: 1 ÷ 0.95⁴ = 1.23, a piece 5% wider: 1 ÷ 1.05⁴ = 0.82; Average, first terms of the expansion for small deviations: 1 + 10 × 0.05² + 105 × 0.05⁴ = 1.026; A normal distribution taken literally would include radii close to zero, and its average would be infinite; Lognormal radius, never zero, same mean and standard deviation: (1 + 0.05²)¹⁰ = 1.025

The strong dependence can also be used in the opposite direction. If flow and pressure gradient are both measured, each to 5%, the formula yields the radius to about 2%. In a network with such measurements it can therefore be sensible to treat the radius as an unknown instead of fixing it.

> **Calculation.** Radius from pressure gradient and flow: Radius proportional to (flow ÷ pressure gradient)^¼; Both uncertain by 5%: √(5² + 5²) ÷ 4 = 1.8%

**To remember.** Spend the effort on the radius first if the pressure gradient at a given flow is the aim. An interval should state whether the wall was treated as known, because this omission can matter more than all errors that were included.

## 5. Bayesian networks, ensembles, and dropout

**In short.** Three families of methods attach an uncertainty to a network. Bayesian networks calculate a distribution over the weights, ensembles train several networks, and dropout switches off random parts of one network. In the comparisons from the literature none is best everywhere. The same method was far too narrow for one equation and too wide for another. The scatter of dropout did not grow reliably for unfamiliar inputs or for noisier data. An ensemble shows only those errors on which its members can disagree.

A fit with two unknowns has a formula for its uncertainty. A network has thousands of weights, and many different settings fit the same data. The methods of this section explore some of these settings and take the scatter of the predictions as the uncertainty. They differ in cost and in which settings they reach.

### Three ways to obtain a scatter

- **Bayesian networks.** The weights and the unknown parameters receive a prior distribution, and the data and the equation turn it into a posterior distribution. The most thorough way to draw samples from it is Hamiltonian Monte Carlo, and variational inference is a cheaper approximation (see M4 §8 and §9). For the fit of a function of one variable, with 50 steps of the sampler for each proposal, Psaros et al. give a cost of four to five times that of an ordinary training [Psaros et al. 2022, Section 6.6 Performance versus cost] for the first. The ratio says nothing about the accuracy.
- **Ensembles** (deep ensemble). Several networks are trained with different starting weights and, in some studies, with fresh noise. The cost is that of as many trainings as there are networks [Psaros et al. 2022, Section 6.6 Performance versus cost]. The scatter is usually calculated with equal weights for all members.
- **Dropout.** A single network is trained while random units are switched off in every step. During prediction, units are again switched off at random, and the prediction is repeated. This can be interpreted as an approximate Bayesian method [Gal and Ghahramani 2015, Abstract]. It costs about as much as one training.

For a physics-informed network, all three share a difficulty. The residual of the equation at a point is not a measurement and has no noise. A Bayesian method nevertheless needs a number that states how far the equation may be violated. This number is a choice of the modeller. It acts like the weight of the equation in the loss, and it affects the width of the interval.

**To remember.** Ask of a Bayesian physics-informed network which size of violation was assumed for the equation. Repeat the calculation with a value three times larger and three times smaller, since the data do not supply this number.

### One parameter, four methods

Yang et al. estimated a coefficient with the true value 0.7 in a one-dimensional equation of diffusion and reaction. The synthetic measurements were six values of the solution inside the region, two at its ends, and 32 of the source term [Yang et al. 2020, Section 3.3 Inverse PDE problems, ‘3.3.1 1D diffusion-reaction system with nonlinear sour…]. For the larger noise of 0.1, which did not apply to the two values at the ends, they report:

| Method                   |                          Estimate | Stated standard deviation | Error, in standard deviations |
|:-------------------------|----------------------------------:|--------------------------:|------------------------------:|
| Hamiltonian Monte Carlo  | 0.665 [Yang et al. 2020, Table 1] |                     0.056 |                           0.6 |
| Variational inference    |                             0.775 |                     0.036 |                           2.1 |
| Dropout, 1% of the units |                             0.746 |                    0.0065 |                             7 |
| Dropout, 5% of the units |                             0.633 |                    0.0065 |                            10 |

> **Calculation.** Distance from the true value 0.7 in stated standard deviations, noise 0.1: Sampling: 0.035 ÷ 0.0563 = 0.6; Variational inference: 0.075 ÷ 0.0358 = 2.1; Dropout 1%: 0.046 ÷ 0.0065 = 7; Dropout 5%: 0.067 ÷ 0.0065 = 10

The two dropout networks state a small uncertainty and miss the true value by a multiple of it. With 5% dropout, the stated uncertainty even fell when the noise increased [Yang et al. 2020, Section 3.3 Inverse PDE problems, ‘3.3.1 1D diffusion-reaction system with nonlinear sour…]. At the smaller noise of 0.01 the misses were less extreme, about three stated standard deviations with 1% dropout and one and a half with 5% [Yang et al. 2020, Table 1] by our division. The comparison has limits. The table shows a single data set for each noise level, so it demonstrates large misses but not a coverage. The authors developed the Bayesian variant themselves. In addition, the coefficient is an ordinary trainable number to which dropout does not apply, and its scatter was taken from the last 10,000 steps of the training [Yang et al. 2020, Section 3.3 Inverse PDE problems, ‘3.3.1 1D diffusion-reaction system with nonlinear sour…], which measures how restless the training was.

**To remember.** Compare the stated uncertainty at two noise levels before using a method. If it does not grow with the noise, it does not measure the effect of the noise.

### No method is best everywhere

Yu et al. counted the coverage of several methods for two equations (Yu et al. 2025). The intervals were meant to cover 95% of the test values.

| Method                                         | Allen–Cahn equation, two dimensions |                                       Helmholtz equation, three dimensions |
|:-----------------------------------------------|------------------------------------:|---------------------------------------------------------------------------:|
| Dropout                                        |       42% [Yu et al. 2025, Table 1] |                                              99% [Yu et al. 2025, Table 2] |
| Distance to training data in the hidden layers |       84% [Yu et al. 2025, Table 1] |                                              12% [Yu et al. 2025, Table 2] |
| Distance to training data in space             |      100% [Yu et al. 2025, Table 1] |                                             100% [Yu et al. 2025, Table 2] |
| Variational inference                          |       99% [Yu et al. 2025, Table 1] | not reported, unstable [Yu et al. 2025, Section 4.3 3D Helmholtz Equation] |
| Hamiltonian Monte Carlo                        |       76% [Yu et al. 2025, Table 1] |                                                     not reported, unstable |

Dropout was much too narrow in the first problem and too wide in the second. The method that performed best in the table of Yang et al. covered only 76% here. The study is a preprint with synthetic data, its first problem has 100 test values [Yu et al. 2025, Section 4.2 2D Allen–Cahn Equation] and its second 200 [Yu et al. 2025, Section 4.3 3D Helmholtz Equation], and the authors use these figures to motivate the correction that §7 describes. The width also depends on settings, for example the assumed noise, that a different group might have chosen differently.

In a larger comparison, Psaros et al. counted Hamiltonian Monte Carlo and ensembles among the methods expected to perform best [Psaros et al. 2022, Section 6.6 Performance versus cost], at the highest cost. The following findings on dropout come from one of their tests, the fit of a function of one variable to 32 or 16 synthetic values [Psaros et al. 2022, Section 6.1 Discontinuous function approximation, ‘6.1.1 Known homoscedastic noise’]. The uncertainty of dropout did not increase consistently outside the training range [Psaros et al. 2022, Section 6.1 Discontinuous function approximation, ‘6.1.1 Known homoscedastic noise’], and, unlike that of the sampling method, its epistemic part did not grow with more noise or fewer data [Psaros et al. 2022, Section 6.1 Discontinuous function approximation, ‘6.1.1 Known homoscedastic noise’]. Even so, dropout scored better in a common measure of predictive quality [Psaros et al. 2022, Section 6.1 Discontinuous function approximation, ‘6.1.1 Known homoscedastic noise’], because that measure punished the caution of the other method. The authors recommend comparing several methods with several measures [Psaros et al. 2022, Section 6.6 Performance versus cost] and correcting the result with separate data.

**To remember.** Do not adopt an uncertainty method because it was reliable in another article. Count its coverage on a problem that resembles your own and has a known solution, including inputs outside the training range.

### What an ensemble can see

The scatter of an ensemble is often read as a warning signal: where the members disagree, the prediction is uncertain. The reverse conclusion, that agreement means accuracy, is wrong. The following calculation extends the example of Lecture 2 §5 and contains no network.

The weight of the first harmonic of the flow falls with the heart rate. Seven values between 60 and 90 beats per minute are given, each with noise of 1%, and a straight line is fitted. Repeated with fresh noise, this produces an ensemble of lines. At 120 beats per minute the lines differ from one another by a standard deviation of only 3%. Yet all of them are about 29% too low, ten times this scatter. The members share the assumption of a straight line, and none of them can contradict it.

> **Calculation.** Ten straight lines for the weight of the first harmonic, noise of 1% in the seven training values: At 120 beats a minute, exact weight 0.1097, straight line 0.0783: −29%; Standard deviation between lines fitted to fresh noise: 0.0030, or 3% of the exact weight; Deviation ÷ standard deviation = 10

The four different formulas of Lecture 2 §5 do disagree at this heart rate. Their errors range from −29% to +15%, and the exact value lies between them.

Networks are more flexible than straight lines, so an ensemble of networks can disagree outside the data. In the study of Psaros et al., the uncertainty of an ensemble of five operators [Psaros et al. 2022, Section 6.5 Operator learning and out-of-distribution data detection: 2D flow in heteroge…] for the simulated flow through a porous medium, with complete and noise-free inputs, grew for unfamiliar inputs and covered the errors [Psaros et al. 2022, Section 7.2 Findings]. What the members have in common, however, remains invisible: the same equation, the same wall, the same measurements, and the same kind of network.

**To remember.** List what all members of an ensemble share. An error in any of these items does not appear in their scatter. Vary the wall, the equation, or the data between the members if these are uncertain.

## 6. Intervals for operators

**In short.** An operator predicts whole curves for new inputs, and its error differs from input to input. Methods that let the operator state its own uncertainty were far too narrow in a published test: intervals meant to cover 95% covered between 4 and 83%. A correction with additional cases restored about 95% for inputs of the same kind. For unusual inputs an interval has to become wider, and whether it does must be tested separately. If an operator replaces the solver in the estimation of parameters, its error belongs in the interval as well.

The uncertainty of a physics-informed network concerns one vessel and its measurements. A neural operator is trained on many cases and is then applied to inputs without any measurements of the output (see Lecture 2). Noise plays a smaller part here. The leading question is how far the prediction for a new input can be from what the solver would have calculated.

### Operators that state their own uncertainty

One approach gives the operator a second output. It predicts, for each point, either a standard deviation in addition to the mean, or a lower and an upper limit instead of a single value. Both are trained on the same cases as the prediction itself.

Moya et al. counted how often such intervals contained the solution (Moya et al. 2024). The nominal value was 95%, and the test comprised 100 curves with 100 points each [Moya et al. 2024, Section 4 Numerical Experiments]. The table gives the share of covered points, averaged over all curves, and not the share of curves that were covered completely.

| Problem                  |    Mean and standard deviation |           Lower and upper limit | After the correction of §7 |
|:-------------------------|-------------------------------:|--------------------------------:|---------------------------:|
| Pendulum                 | 4% [Moya et al. 2024, Table 3] | 55% [Moya et al. 2024, Table 3] |                 95 and 96% |
| Diffusion with reaction  | 9% [Moya et al. 2024, Table 4] | 83% [Moya et al. 2024, Table 4] |                 96 and 96% |
| Viscous Burgers equation | 8% [Moya et al. 2024, Table 5] | 73% [Moya et al. 2024, Table 5] |                 95 and 96% |

The figures before the correction do not prove that such outputs are useless. The article proposes the correction, and the uncorrected operators serve as its starting point. They do show that a network can state an interval without any error message although the interval misses far more often than the nominal 5%, and in one of the two designs almost always.

A plausible reason is that an operator with many weights reproduces its training cases closely, so that the errors which it could use to learn its uncertainty are smaller than those for new inputs. The article does not test this explanation.

**To remember.** Calculate the coverage of an operator on complete curves that were not used for the training of the prediction or of the interval. Without this test, a stated standard deviation has no meaning beyond a colour in the figure.

### Unusual inputs

All test cases in the table resemble the training cases. In use, an operator will at some time receive a different one, and Lecture 2 §5 shows how large the error can then become. In a test on simulated arterial networks, reported in a preprint, the deviations from the solver were five to seven times larger for conditions outside the training range than inside. An interval of fixed width, determined on ordinary cases, would be far too narrow there.

Two properties are therefore needed: a correct width for ordinary inputs, and a warning for others. The first can be produced by a correction with additional cases (§7). The second has to come from a quantity that reacts to the input. Psaros et al. propose three measures for this purpose, one of which is the scatter of an ensemble. In their own test the measures followed the errors for unfamiliar inputs and could raise a warning [Psaros et al. 2022, Section 7.2 Findings]. The test concerned a single equation, for the flow through a porous medium [Psaros et al. 2022, Section 6.5 Operator learning and out-of-distribution data detection: 2D flow in heteroge…], and not vessels.

For blood flow, a warning can use what is known about the input: the range of radius, heart rate, and flow in the training, their combinations, and the shape of the waveform. If the operator predicts the whole velocity field, the residual of the equation, together with the velocity at the wall, supplies a second, independent signal (see Lecture 2 §5). Neither gives an interval. They indicate that the interval is no longer supported.

**To remember.** Separate the two tasks. Determine the width of the interval on ordinary cases, and define in advance the inputs for which the operator returns no interval and a solver is used instead.

### An operator in place of the solver

The posterior distribution of a patient’s parameters, such as the stiffness of the vessels, is usually calculated by sampling (see M4 §8). Every proposed set of parameters requires at least one new solution of the equations, and thousands of proposals are common. With a solver that takes minutes, this is hardly feasible. A trained operator can take its place, because one evaluation is fast (see Lecture 2).

The samples then describe the parameters that suit the operator, not the solver. An error of the operator acts like a wrong model (§1): it shifts the estimate, and more samples do not reduce it. The interval therefore needs a term for this error, determined on solved cases that were not used in the training. The samples also lie only where the operator found a good fit, so parameters that it wrongly rejected do not appear among them.

Ryan et al. tested an operator of their own, trained for the one-dimensional flow equations in a network of 17 arteries [Ryan et al. 2026, Methods]. With it in place of the solver they estimated parameters for two patients, without calling the solver during the sampling [Ryan et al. 2026, Discussion]. Their analysis contains a term for persistent deviations between prediction and measurement [Ryan et al. 2026, Patient-Specific Physical Parameter Inference]. Its size and duration are estimated for each vessel, together with the parameters [Ryan et al. 2026, Patient-Specific Physical Parameter Inference], from the patient’s flow and not from solved cases. By our reading, this term takes up errors of the equations, of the operator, and of the measurement together and cannot separate them. It misses an error of the operator that the estimated parameters compensate. The authors also compared the operator with the solver on separate cases. We give no value, because the unit of these errors is not clear from the text that we hold (see the notes in Lecture 2). Two patients show that the method can be carried out, not that its intervals are correct.

**To remember.** An operator makes sampling affordable, but its own error has to be part of the interval. Repeat some of the final samples and some rejected parameters with the solver, and compare the differences with the error that the interval allows for. This tests the operator, and not the equations or the wall.

## 7. Conformal prediction

**In short.** Conformal prediction corrects the width of an interval with cases for which the true answer is known. It works for any model and needs no assumption about the form of the noise. Its promise is an average over many cases. In a simulated example from a preprint, intervals with 94% coverage overall reached only 76% in the noisy regions. For patients, the unit that counts is the patient and not the heartbeat.

The previous sections found intervals that were too narrow for reasons that differed from method to method. If the only aim is the correct percentage, the reason need not be known. It is sufficient to observe how large the errors are in cases with a known answer, and to set the width accordingly.

### The method

Conformal prediction requires a finished model and a calibration set, cases with known answers that were not used in the training. For each of these cases the size of the error is recorded. The errors are sorted, and the interval for a new case receives the width of an error close to the upper end of the list. For $n$ calibration patients, the steps are:

1.  Calculate one error for each patient. If a whole curve is to be covered, take the largest absolute error of the curve.
2.  Sort the $n$ errors from the smallest to the largest.
3.  Multiply $n + 1$ by the desired level and round up. The result is the rank $k$.
4.  If $k$ is at most $n$, the $k$-th smallest error is the half-width of the interval. If $k$ is larger than $n$, this recipe gives no finite interval at the desired level. With seven patients and a level of 90%, for example, the rank is 8. [Calculation: Rank for seven calibration patients: (7 + 1) × 0.9 = 7.2, rounded up to 8; 8 is larger than 7, so the interval is unbounded]

For an interval of 90% and 19 calibration patients, the 18th smallest of the 19 errors is taken. If it is 6 mmHg, every prediction is given as ± 6 mmHg. For a new patient from the same population, the error is then equally likely to take any of the 20 places in the list, and in 18 of 20 cases it does not exceed this value.

> **Calculation.** Interval from 19 calibration patients: Rank: (19 + 1) × 0.9 = 18, the 18th smallest of the 19 errors; Coverage averaged over calibration sets: 18 ÷ 20 = 90%; Standard deviation of the coverage between calibration sets: 6.5%; Probability of a set with less than 80% coverage: 8%; With 199 patients: standard deviation 2.1%

The proof is given in the background module M4 §6. It needs one assumption, exchangeability: the new case must be as likely to occur at any place in the order as the calibration cases, which holds for independent patients from one population. The model may be a network, an operator, or a formula, and it may even be a poor one [Angelopoulos and Bates 2021, Section 1.1 Instructions for Conformal Prediction]. The interval of a poor model is correct on average and wide.

The width can also follow the case. If the error is divided by the uncertainty that the network states, the correction becomes a common factor for all stated uncertainties. In the studies of §5 and §6, corrections of this kind changed the coverage from between 12 and 100% to between 92 [Yu et al. 2025, Table 2] and 97% [Yu et al. 2025, Table 1] for the methods of Yu et al., with a nominal value of 95%.

**To remember.** Reserve calibration cases before the training begins. Cases that the model has already seen have errors that are too small, and the resulting interval is too narrow.

### The meaning of the average

The promise concerns the average over calibration sets and over cases. This leaves three gaps.

**A single calibration set can be unlucky.** With 19 patients the coverage scatters from set to set with a standard deviation of 6.5 percentage points, and in 8% of the sets it is below 80%. With 199 patients the standard deviation is 2 percentage points. For a finite interval of 95%, at least 19 patients are required.

> **Calculation.** Smallest number of calibration patients for a finite interval: The rank (n + 1) × level must not exceed n; Level 90%: 9 patients, rank 9; Level 95%: 19 patients, rank 19

**Groups can be covered unequally.** Yu et al. simulated measurements of one damped oscillation with three regions of larger noise [Yu et al. 2025, Section 5.2 Numerical Results, ‘5.2.1 1D Damped Harmonic Oscillator Equation’]. With one common factor for the stated uncertainties of all points, the coverage of 1,000 test values was 94% overall [Yu et al. 2025, Table 3] and 76% in the noisy regions [Yu et al. 2025, Section 5.2 Numerical Results, ‘5.2.1 1D Damped Harmonic Oscillator Equation’], against a nominal 95%. A factor that follows the local size of the errors, the method the authors propose, reached 94% there [Yu et al. 2025, Section 5.2 Numerical Results, ‘5.2.1 1D Damped Harmonic Oscillator Equation’] and gave narrower intervals on average. In medicine the regions correspond to groups of patients: a small group with irregular heartbeats can be missed again and again without a visible effect on the average. If the groups are known in advance, calibration can be carried out separately for each [Angelopoulos and Bates 2021, Section 4.1 Group-Balanced Conformal Prediction], which requires enough patients in every group.

**The individual patient receives no promise.** The statement “this patient’s value lies in the interval with 90% probability” does not follow. For intervals without assumptions about the distribution, such a promise is impossible in general [Angelopoulos and Bates 2021, Section 3.1 Evaluating Adaptivity, ‘Conditional coverage’].

**To remember.** Request the coverage for each group that matters, for example severe narrowings, small vessels, and irregular rhythms, together with the number of patients in it. An overall value can hide a group in which one case out of four is missed.

### Beats or patients

A study has 19 patients and records 50 beats from each. This gives 950 errors, and it is tempting to calibrate with all of them. The beats of one patient are not exchangeable with those of another, because the errors of one patient resemble each other: the same wall was drawn, and the same sensor position was used. We simulate this with an error that is shared by all beats of a patient, with a standard deviation of 2 mmHg, and an additional error of 1 mmHg for each beat.

With beats as the unit, the interval is ± 3.7 mmHg and covers 89% of the beats of new patients on average. This looks acceptable. In 7% of the new patients, however, fewer than half of the beats are covered. In addition, the coverage scatters between calibration sets by 4.7 percentage points, and not by the 1 percentage point that 950 independent errors would give.

With patients as the unit, each patient contributes only the largest of the 50 errors. The interval grows to ± 5.8 mmHg, and it covers all 50 beats in 90% of the new patients.

> **Calculation.** Beats or patients as the unit, 19 patients with 50 beats each, 20,000 repetitions: Error = offset of the patient, standard deviation 2 mmHg, + error of the beat, 1 mmHg; Beats as units: ±3.7 mmHg, 89% of the beats of new patients covered; New patients with less than half of their beats covered: 7%; Spread of the coverage between calibration sets: 4.7%, calculated exactly for each set, for 950 independent beats it would be 1.0%; Patients as units, largest error of each: ±5.8 mmHg, all 50 beats covered in 90% of new patients

The two sizes of the errors are our assumption. The larger the shared error is in relation to that of the single beat, the more the result depends on the number of patients and the less on the number of beats.

The same argument applies to the points of a curve or of a velocity field. Moya et al. assume that the calibration data are independent [Moya et al. 2024, Section 3.1 Split Conformal Prediction for DeepONet]. Matlia et al. point out that the values along one output curve may depend strongly on each other [Conformalized quantum DeepONet ensembles 2026, Section 5 Conformal Calibration] and calibrate with complete curves as units. A small calibration set of complete cases is more honest than a large one of points.

**To remember.** Count patients, and not beats, slices, or points. A calibration on “10,000 values” from ten patients is a calibration on ten cases.

### Calibration without true values

For a parameter such as the compliance of a patient’s arteries, the true value is not available, so that no error can be recorded. A calibration with simulated patients is possible. Podina et al. demonstrated the principle with their own method for the growth rate in an equation in time (Podina et al. 2024). They drew 1,000 values of the parameter from an assumed distribution [Podina et al. 2024, Section 2.2 Conformalizing an ODE parameter estimate (inverse problem)], simulated data for each, estimated the parameter with a separate network every time, and calibrated an interval of 80% with the errors of 800 of these cases [Podina et al. 2024, Section 2.2 Conformalizing an ODE parameter estimate (inverse problem)]. The interval is valid if the true parameter comes from the assumed distribution [Podina et al. 2024, Section 2.2 Conformalizing an ODE parameter estimate (inverse problem)].

This condition is the weak point in medicine. The simulated patients have the noise, the shapes, and the equation that were programmed. The correction repairs the errors of the method, such as an unfinished training or too narrow a formula. Errors of the simulation remain, because the calibration cases contain them as well.

**To remember.** State whether an interval was calibrated against measurements or against simulations. The second kind describes the agreement with the simulation, and its percentage does not carry over to patients without further evidence.

## 8. Patients from a new hospital

**In short.** A calibrated interval is valid for patients like those of the calibration. If normally distributed errors are twice as large in a new hospital, an unchanged 90% interval covers 59%. The interval gives no sign of this. A moderate number of patients with reference measurements from the new hospital can reveal the change and correct the width.

The assumption behind the calibration, exchangeability, fails in ordinary situations: another scanner, another person who draws the walls, older patients, or a disease that was rare in the calibration set. The change is called a distribution shift. This section calculates its effect on an interval and lists what can be done.

### Larger errors with an unchanged interval

An interval was calibrated in one hospital, where the errors are normally distributed and it covers 90%. In the second hospital the images are less sharp. The errors have the same distribution but are larger by a common factor. The width of the interval stays as it was.

| Errors larger by the factor | Coverage of the 90% interval |
|----------------------------:|-----------------------------:|
|                           1 |                          90% |
|                        1.25 |                          81% |
|                         1.5 |                          73% |
|                           2 |                          59% |
|                           3 |                          42% |

> **Calculation.** Coverage of an unchanged 90% interval if the errors grow: Normally distributed errors: 2Φ(1.645 ÷ factor) − 1; Factor 1.25: 81%; Factor 1.5: 73%; Factor 2: 59%; Factor 3: 42%

**Figure 5.** The same interval covers fewer patients if their errors are larger. The pale curve shows the distribution of the errors in the first hospital and the thin curve that in the second. The two vertical lines are the limits of the unchanged interval, and the shaded parts are the patients who are missed. *Try:* move the factor from 1 to 3. *Simplified:* all errors grow by the same factor and remain normally distributed. In reality a shift may affect only some patients, or move all errors in one direction.

The factors are examples and not measurements. The form of the errors matters as well. For errors that follow a Laplace distribution, which has more extreme values, the coverage after doubling would be 68%, and for errors spread evenly between two limits 45%. The table also assumes that every patient is affected. If only one patient in four has doubled errors, the overall coverage is still 82%, although these patients are covered in only 59% of the cases.

> **Calculation.** Doubled errors of another form: Laplace distribution, more extreme values: 1 − 0.1^½ = 68%; Even distribution between two limits: 90% ÷ 2 = 45%

> **Calculation.** Doubled errors in one patient out of four: 0.75 × 90% + 0.25 × 59% = 82%

A change in the error by a factor of two is not extreme. A radius that is uncertain by 5% instead of 2.5% doubles the width of the interval for the pressure gradient (§4). A poorer image would be sufficient.

**To remember.** Before an interval is used in a new hospital, list what has changed: device, person, population, and disease. Every item is a reason to count the coverage again.

### Counting again

The most direct remedy is a new calibration with patients from the new hospital. The method of §7 needs at least 9 of them for a finite 90% interval, and considerably more if the coverage of this one calibration set is to be reliable. Fewer patients can still reveal a shift. If 5 of 10 new patients lie outside a 90% interval, bad luck is an unlikely explanation. Its probability is 0.2% if the interval covers exactly 90%, and 1% if it was calibrated with only 19 patients, because its actual coverage is then uncertain (§7).

> **Calculation.** Five or more of ten new patients outside a 90% interval by chance: Each patient outside with probability 10%, independently; Sum over 5 to 10 patients: 0.16%; Averaged over the coverage after calibration with 19 patients, Beta(18, 2): 1.05%

Three other methods from statistics are available if new true values are scarce. None of them was tested for blood flow in the papers read.

- **Weights for the calibration cases.** If only the mixture of the inputs has changed, for example the age of the patients, calibration cases that resemble the new patients receive a larger weight [Tibshirani et al. 2019, Abstract]. The ratio of the two input distributions has to be known. In practice it can be estimated from many inputs of the new hospital [Tibshirani et al. 2019, Abstract], for which no true values are required, but the promise then depends on this estimate. The method does not help if the errors change for the same inputs, as with a new sensor.
- **Adjustment during use.** If the true values become known later, the width can be adapted continuously to changes over time [Gibbs and Candès 2021, Abstract]. It is increased after a miss and slightly reduced after a hit. The promise then concerns the average over a long time, not the next patient.
- **Smaller weights for old cases.** If the change is gradual, cases that are likely to differ from the present one receive little weight [Barber et al. 2022, Section 1.2 Our contributions]. The loss of coverage remains bounded if the differences are small.

#### The weights in the first method (research level)

Let $p(x)$ be the distribution of the inputs in the first hospital and $\tilde p(x)$ that in the second, and assume that the distribution of the errors for a given input is the same in both. Each calibration case $i$ receives the weight $w_i = \tilde p(x_i)/p(x_i)$. The rank of §7 is replaced by a weighted one: the errors are sorted, and their weights are added until the sum, divided by the total weight including that of the new case, reaches 90%. The error of the new case is unknown and counts as infinite. If the calibration cases alone do not reach 90%, the interval is therefore infinite. The method also requires that every kind of patient in the second hospital can occur in the first [Tibshirani et al. 2019, Section 2.1 Weighted conformal prediction]. If one case has a much larger weight than all others, the interval depends on this case alone. The effective number of cases, $(\sum_i w_i)^2/\sum_i w_i^2$, shows this. It falls quickly when the populations differ in many properties (see M4 §10).

**To remember.** Report the effective number of calibration cases together with a reweighted interval. If it is small, a few patients determine the interval, and new measurements are the better choice.

### Order of the steps

The sections of this lecture can be read as an order in which the uncertainty of an estimate is examined.

| Step | Question                                                                  | Section |
|:-----|:--------------------------------------------------------------------------|:--------|
| 1    | Do the data determine this quantity, or only a combination?               | §2      |
| 2    | Do the size and the course of the residuals agree with the assumed noise? | §3      |
| 3    | Is the wall contained in the interval?                                    | §4      |
| 4    | Does the result change with a second plausible model?                     | §1      |
| 5    | Does the method widen with more noise, fewer data, and unusual inputs?    | §5, §6  |
| 6    | On how many patients was the coverage counted, and in which groups?       | §7      |
| 7    | Do the new patients resemble them?                                        | §8      |

The order is our recommendation. Each step can invalidate the following ones: a calibrated interval for a parameter that the data do not determine is only an elaborate way of stating the prior knowledge.

**To remember.** Begin with the questions that need no network. Identifiability, residuals, and radius can be examined with a formula or a simple fit, in much less time than a training takes.

## 9. Summary

**In short.** An interval depends on its assumptions about noise, shape, and model, and a violated assumption does not make it visibly wider. Its percentage has to be counted on cases with a known answer, with the patient as the unit, and again for every new population.

- **Sources.** More data reduce the uncertainty from noise and from a small number of measurements. With a wrong model they narrow the band round a wrong curve.
- **Identifiability.** A falling pressure determines the product of resistance and compliance. The mean flow separates the two, and if the level towards which the pressure falls is unknown, the time constant from one beat is almost worthless.
- **Noise.** In the example, a noise level assumed at half its size reduces a nominal 90% to 57%, and deviations that persist for 0.05 s, a duration that we assumed, reduce it to 46%. Faster sampling does not help against persistence, whereas repeated beats do.
- **Radius.** For a given flow, a radius uncertain by 5% leads to an interval for the pressure gradient from −27% to +41%. If this uncertainty is left out and only the error of the flow, 5%, is stated, a 90% interval covers 31%.
- **Networks.** None of the common methods is reliable for every problem. An ensemble shows only the errors that its members do not share.
- **Operators.** Intervals that the operator states itself were far too narrow in the published test. Unusual inputs need a separate warning.
- **Conformal prediction.** It corrects the width for any model and promises an average over cases. Groups can lie far below it, and the number of patients is what counts.
- **New hospitals.** If normally distributed errors double, 90% becomes 59%, and only new reference measurements show it.

## 10. Open questions

- **How long do deviations persist in real pressure and flow signals?** The coverage in §3 depends strongly on this duration, on the share of the variance that persists, and on whether the deviations swing from side to side. We found no measured value for arterial pressure in the papers read for this lecture, up to December 2026.
- **How often do intervals of physics-informed networks contain the true value for blood flow?** The studies cited here with a counted coverage use general equations. The study of the circulation reports intervals and no coverage.
- **How large is the common error of segmented radii?** Repeated segmentations show the scatter between them. The error shared by all of them requires a reference, for example a vessel model with known dimensions in the same scanner.
- **Can noise and a wrong model be separated?** Paun et al. could not separate them with one recording. Repeated measurements in the same person under changed conditions, for example at a different heart rate, might help, because a model error should change with the condition in a systematic way.
- **How many patients does a calibration for a medical decision need?** The formula of §7 gives the scatter of the overall coverage. For small groups with a severe disease, which are often the most important ones, the required number can be out of reach.

## 11. Check yourself

**One question.** An interval is to contain all 50 recorded heartbeats of a new patient. For its calibration there are 50 beats from each of 19 patients. How many cases count, and which error does each of them contribute?

Answer

Nineteen. The beats of one patient resemble one another, so 950 beats are not 950 independent cases. The new case is a patient, so each calibration patient contributes one error, here the largest of the 50. If the interval is computed from all 950 errors, it does not become an interval for patients by being called one. The number of patients also decides how reliable the stated coverage is.

**Explain**

1.  A pressure curve is recorded with ten times as many samples, and the band round the fitted curve becomes three times narrower. Which of the three sources of uncertainty has become smaller, and which has not?
2.  Why can the fall of the pressure in diastole not determine the resistance, and which additional measurement solves the problem?
3.  Why does an ensemble of ten networks with a common wrong wall not show the error of the wall?

**Estimate**

4.  The noise was assumed to be 2 mmHg, and it is 3 mmHg, independent and normally distributed. The estimate is normally distributed as well. What is the approximate coverage of a nominal 90% interval? Use the table of §8.
5.  The radius of a vessel is 2.0 mm with a 90% interval from 1.8 to 2.2 mm, and the flow is known. Calculate the interval for the pressure gradient, relative to the central value.
6.  A calibration set has 39 patients. Which of the sorted errors determines the width of a 90% interval?

**Diagnose**

7.  The estimated pressure curve has a narrow band. In a plot of the residuals, the first fifteen values are positive, the next twenty negative, and the rest positive. Name two possible causes. How could you distinguish them?
8.  An operator covers 95% of all points in the test set. In a review, the curves of 4 of 60 test patients lie outside the interval for more than half of the beat. How do both observations fit together?
9.  A dropout network states the same uncertainty for a heart rate of 70 and one of 180 beats per minute. The training ended at 100. How do you interpret this?

**Decide**

10. A company offers an estimate of arterial compliance from a cuff pressure “with a 95% confidence interval, validated on 20,000 heartbeats”. Which three questions do you ask?
11. You have a budget for either a flow sensor that is twice as precise or a better scanner that halves the uncertainty of the radius. Flow and radius are each uncertain by 4%, and the pressure gradient is required. What do you choose?
12. A 90% interval was calibrated with 200 patients in one hospital. A second hospital with a different scanner can provide reference measurements for 15 patients. How do you use them?

**Research**

13. The deviations of a signal persist for a time that is long compared with the recording. Why does the calculated interval of the starting pressure then fail more often than that of the time constant?

Answers

1.  The part that comes from the small number of data has become smaller, with the square root of the number of samples. The noise of a single reading is unchanged, and so is the error of a wrong model. The factor of three also requires that the deviations are independent (§1, §3).
2.  The curve contains resistance and compliance only as a product, so many pairs give the same curve. The mean flow, together with the mean excess pressure, gives the resistance, and the compliance follows (§2).
3.  The scatter shows differences between the members. All members have the same wall, so its error affects them equally and does not contribute to the scatter (§5).
4.  The interval is too narrow by the factor 1.5, which corresponds to errors that are 1.5 times as large as assumed. The table gives 73% (§8).
5.  The wide end gives (2.0 ÷ 2.2)⁴ = 0.68, the narrow end (2.0 ÷ 1.8)⁴ = 1.52. The interval extends from 32% below to 52% above the central value (§4).
6.  The rank is (39 + 1) × 0.9 = 36, so the 36th smallest error (§7).
7.  The noise may persist, for example because of breathing or smoothing in the monitor, or the model may be wrong, for example with a constant compliance. In repeated beats a wrong model produces the same pattern every time, whereas random persistent deviations differ from beat to beat. A disturbance that is tied to the heartbeat would also repeat, so the test does not exclude it (§3).
8.  The 95% is an average over points. The missed points are concentrated in a few patients, because the errors within a patient are related. Four patients out of 60 are about 7%, but only a part of their points is missed, so the share by points can remain at 95%. If a patient counts as covered only when the whole curve lies inside the interval, at most 56 of the 60 patients, or 93%, are covered. Both numbers can be right: if the four patients each miss 75% of their points and all others none, the share by points is exactly 95%. [Calculation: Coverage by points and by patients, curves of equal length: Missed points: 4 × 75% ÷ 60 = 5%, so 95% are covered; Curves covered completely: 56 ÷ 60 = 93%] The patients concerned should be examined for a common property (§7).
9.  The uncertainty does not react to an input far outside the training range. The stated value for 180 is not supported by the training. The heart rate itself should trigger the warning (§5, §6).
10. Possible questions are: From how many patients do the 20,000 beats come? Against which reference for the compliance was the interval checked, a measurement or a simulation? What was the coverage in the group of patients for whom the device is intended? A fourth concerns identifiability: from which additional information does the method separate compliance from resistance (§2, §7, §8)?
11. The radius contributes 4 × 4% = 16%, the flow 4%. Together this is 16.5%. A better flow sensor lowers it to 16.1%, a better radius to 8.9%. The better scanner is the better choice. Repeating the present scan once would achieve less. If the errors of the two scans are independent, their mean is uncertain by 4% ÷ √2 = 2.8%, and the pressure gradient by 12%. An error that both scans share would remain (§4).
12. First count how many of the 15 lie outside the interval. Then calibrate again: with 15 patients the rank for 90% is 15, because 16 × 0.9 = 14.4 is rounded up, so that the largest error determines the width. The new width cannot be tested on the same 15 patients, only on later ones. The interval is valid on average but uncertain, and it should be updated when more patients are available. Adding the 200 patients without weights would hide the difference between the hospitals (§7, §8).
13. A deviation that lasts longer than the recording shifts all samples by nearly the same amount. The fit assigns most of this shift to the starting pressure. The interval for independent noise is narrow for the starting pressure, because it treats the shift as if it averaged out, and the shift exceeds it several times. The time constant is determined by the relative fall during the recording, which a common shift changes less in comparison with its wider interval. At a duration of 2 s, the estimates of the starting pressure scatter 3.6 times as much as calculated, and those of the time constant 1.8 times. [Calculation: Deviations that persist for 2 s, 20,000 repetitions: Starting pressure: standard deviation 2.12 mmHg, claimed 0.59 mmHg, 35% covered; Time constant: standard deviation 0.106 s, claimed 0.058 s, 64% covered] The table of §3 shows how the coverage for the time constant recovers at a duration of 2 s.

## 12. Limits of the evidence

**In short.** Our calculations concern a made-up artery with two unknowns and no trained network. The coverage values for networks, taken from the literature, come from synthetic data, and mostly from authors who tested their own method. Only two of the studies in the table estimate parameters from measured flow or pressure, one in a single mouse and one in two patients, and neither counts the coverage there.

Four limitations affect the conclusions most.

- **Assumed noise.** The duration of 0.05 s and the four forms of persistence in §3 are ours. They show how sensitive an interval is, and not how wrong intervals in a particular hospital are.
- **A simple fit instead of a network.** Noise, a wrong model, and an uncertain radius affect a network as well. A trained network adds errors of its own, whose size our calculations do not show. The regularising effect of the training can also change the scatter in either direction.
- **Assumed scatter of the radius.** The standard deviations of 1, 2.5, and 5% in §4 are examples. No value for the error of a carotid radius against a known true wall was found in the papers read.
- **Tables of single studies.** The results of §5 and §6 depend on the settings of the authors, such as the assumed noise and the length of the training. They support the statement that methods can fail, and not a general ranking.

**To remember.** Transfer the questions of this lecture to your own problem, and calculate the percentages again with your own noise, vessel, and patients.

Table of evidence

The table lists the kind of evidence behind each result, the cases, and the reference against which it was checked.

| Result                                      | Source                                      | Kind of evidence                                        | Cases                                                                                                                                     | Reference                                                      |
|:--------------------------------------------|:--------------------------------------------|:--------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------|
| Coverage with misjudged noise               | this lecture                                | simulation of a fit with two unknowns                   | 20,000 repetitions or more for most values, 4,000 at 1,000 samples per second                                                             | known true value                                               |
| Coverage with a wrong model                 | this lecture                                | simulation                                              | 4,000 repetitions per value                                                                                                               | known true curve                                               |
| Interval for an uncertain radius            | this lecture                                | calculation with exact formulas                         | one straight artery                                                                                                                       | exact solution                                                 |
| Beats against patients                      | this lecture                                | simulation of errors, no model                          | 20,000 repetitions, 19 patients each                                                                                                      | known errors                                                   |
| Uncertainty of a circulation model          | De Florio et al. 2024, preprint, own method | synthetic data from the same equations                  | 100 trainings per scenario                                                                                                                | known true values, coverage not reported                       |
| Persistent deviations                       | Paun et al. 2020                            | measured pressure and synthetic data, own method        | one mouse, 20 synthetic data sets                                                                                                         | true values only for the synthetic data                        |
| Coefficient with four methods               | Yang et al. 2020, own method                | synthetic data                                          | one data set per noise level                                                                                                              | known true value                                               |
| Comparison of uncertainty methods           | Psaros et al. 2022, partly own methods      | synthetic data, several equations                       | several problems, but the findings on dropout from one function of one variable, and those on operators from flow through a porous medium | known solutions                                                |
| Coverage before and after correction        | Yu et al. 2025, preprint, own method        | synthetic data                                          | 100 and 200 test values in §5, 1,000 in §7                                                                                                | known solutions                                                |
| Coverage of operators                       | Moya et al. 2024, own method                | simulation, three equations                             | 100 test curves each                                                                                                                      | numerical solutions                                            |
| Parameters of two patients with an operator | Ryan et al. 2026, own method                | demonstration, called a proof of concept by the authors | 2 patients                                                                                                                                | measured flow used for the fit, arm cuff, coverage not counted |
| Calibration with simulated data             | Podina et al. 2024, own method              | simulation, equations in time                           | 1,000 trainings                                                                                                                           | known true values                                              |
| Scatter of radii                            | Colebank et al. 2019                        | one image of an excised mouse lung                      | 25 segmentations with different settings                                                                                                  | none                                                           |

**To remember.** No row counts the coverage of a physics-informed network or an operator against measurements in patients.

## Further reading

- Angelopoulos and Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* (2021): the method of §7 with examples and code, including groups and shifts (Angelopoulos and Bates 2021).
- Psaros et al., *Uncertainty Quantification in Scientific Machine Learning: Methods, Metrics, and Comparisons* (2022): a broad comparison for networks and operators (Psaros et al. 2022).
- Paun et al., *Assessing model mismatch and model selection in a Bayesian uncertainty quantification analysis of a fluid-dynamics model of pulmonary blood circulation* (2020): persistent deviations in a measured pressure (Paun et al. 2020).
- De Florio et al., *Quantification of total uncertainty in the physics-informed reconstruction of CVSim-6 physiology* (2024): three sources of uncertainty in one framework (De Florio et al. 2024).
- Wieland et al., *On structural and practical identifiability* (2021): a short overview of §2 (Wieland et al. 2021).
- Lakshminarayanan et al., *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles* (2016): the original work on ensembles of networks (Lakshminarayanan et al. 2016).

## References

- Angelopoulos and Bates 2021. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. https://arxiv.org/abs/2107.07511
- Barber et al. 2022. Conformal prediction beyond exchangeability. https://arxiv.org/abs/2202.13415
- Colebank et al. 2019. Influence of image segmentation on one-dimensional fluid dynamics predictions in the mouse pulmonary arteries. https://pmc.ncbi.nlm.nih.gov/articles/PMC6833336/
- Conformalized quantum DeepONet ensembles 2026. Conformalized Quantum DeepONet Ensembles: Towards Scalable Operator Learning with Distribution-Free Guarantees. https://arxiv.org/abs/2605.00330
- Daneker et al. 2022. Systems Biology: Identifiability analysis and parameter identification via systems-biology informed neural networks. https://arxiv.org/abs/2202.01723
- De Florio et al. 2024. Quantification of total uncertainty in the physics-informed reconstruction of CVSim-6 physiology. https://arxiv.org/abs/2408.07201
- Fong and Holmes 2021. Conformal Bayesian Computation. https://arxiv.org/abs/2106.06137
- Gal and Ghahramani 2015. Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. https://arxiv.org/abs/1506.02142
- Gibbs and Candès 2021. Adaptive Conformal Inference Under Distribution Shift. https://arxiv.org/abs/2106.00170
- Lakshminarayanan et al. 2016. Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. https://arxiv.org/abs/1612.01474
- Moya et al. 2024. Conformalized-DeepONet: A Distribution-Free Framework for Uncertainty Quantification in Deep Operator Networks. https://arxiv.org/abs/2402.15406
- Paun et al. 2020. Assessing model mismatch and model selection in a Bayesian uncertainty quantification analysis of a fluid-dynamics model of pulmonary blood circulation. https://doi.org/10.1098/rsif.2020.0886
- Podina et al. 2024. Conformalized Physics-Informed Neural Networks. https://arxiv.org/abs/2405.08111
- Psaros et al. 2022. Uncertainty Quantification in Scientific Machine Learning: Methods, Metrics, and Comparisons. https://arxiv.org/abs/2201.07766
- Ryan et al. 2026. Physics-Informed Neural Operators for Parameter Inference in Multi-vessel Cardiovascular Networks. https://doi.org/10.1007/s10439-026-04219-1
- Tibshirani et al. 2019. Conformal Prediction Under Covariate Shift. https://arxiv.org/abs/1904.06019
- Wieland et al. 2021. On structural and practical identifiability. https://arxiv.org/abs/2102.05100
- Yang et al. 2020. B-PINNs: Bayesian Physics-Informed Neural Networks for Forward and Inverse PDE Problems with Noisy Data. https://arxiv.org/abs/2003.06097
- Yu et al. 2025. A Conformal Prediction Framework for Uncertainty Quantification in Physics-Informed Neural Networks. https://arxiv.org/abs/2509.13717
