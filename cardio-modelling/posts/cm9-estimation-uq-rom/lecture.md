# Parameter estimation, uncertainty quantification, and reduced-order models

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm9-estimation-uq-rom/ · Version 0.7 (2026-12-14) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Nolte and Bertoglio 2022, Catheterization (invasive)], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. This lecture builds on cm2, cm6, and cm8. The Windkessel models of cm2 are needed throughout.*

## Introduction

A model of the circulation contains numbers that nobody can read off a patient: the compliance of the arteries, the resistance of the small vessels, the stiffness of one stretch of wall. They are inferred by adjusting the model until it reproduces what was measured. This lecture asks three questions about that step. Given measurements from one patient, which parameters can be determined? How certain is a prediction made with them? And how can the many model runs this needs be afforded?

One worked case serves for the first two questions: the three-element Windkessel of cm2, fitted to pressure and flow at the aorta. The patient is synthetic, so the true parameters are known and every answer can be checked. For the third question the unknown becomes a field, the stiffness of an arterial wall along its length, and the number of parameters grows from 3 to 81.

Three words are used for different things in this literature, and the lecture keeps them apart:

- **Measurement noise** is an error that changes from sample to sample and averages out.
- **Calibration error** is an error of the instrument that repeats in every sample, such as a flow meter that reads 10% too high. The word *calibration* alone means the adjustment of model parameters to data. pn5 uses it also for the coverage of intervals.
- **Model discrepancy** is the difference that remains between the real system and the model with its best parameters.

**Overview.** §1 states the fit as a least-squares problem. §2 asks which parameters the data determine, and what is lost when the size of the flow or the venous pressure is not known. §3 compares the three kinds of error. §4 covers sensitivity indices, and §5 the posterior distribution and the interval of a prediction. §6 follows a parameter that changes during the recording. §7 computes gradients for many unknowns, and §8 replaces the full model by a projection onto a few modes. §9 compares the methods by the number of model runs they need.

**Related lectures.** The Windkessel models belong to cm2, solvers and their cost to cm8, ionic and tissue models to cm6, and the steps from verification to credibility to cm10. Uncertainty in general is treated in pn5, with a single diastolic decay as its example. Discretisation and linear solvers are in M2, weak forms in M1.

## Background

This section is standard background, not read for this lecture. pn5 gives more detail.

**Forward and inverse problem.** A model maps parameters $\theta$ to outputs $y(\theta)$, such as a pressure at 100 times. The inverse problem asks which $\theta$ belong to measured outputs $d$.

**Relative errors.** All parameters here are positive, and we work with their natural logarithms: a small standard deviation of 0.02 in $\ln C$ is a relative error of 2% in $C$.

**Likelihood and least squares.** Suppose $d_i = y_i(\theta) + \varepsilon_i$, where the errors $\varepsilon_i$ are independent and Gaussian with mean zero and standard deviation $\sigma$. Their distribution is a bell curve, with 95% of the values within $1.96\,\sigma$ of the mean. The height of this curve, the probability density of one sample, is proportional to $e^{-(d_i-y_i)^2/2\sigma^2}$. Independent samples multiply, so their exponents add. The density of all data for given parameters, the likelihood, is proportional to $e^{-\chi^2/2}$ with the misfit $\chi^2(\theta) = \sum_i (d_i - y_i(\theta))^2/\sigma^2$. It is largest where $\chi^2$ is smallest, so the most likely parameters are the least-squares fit. For the true parameters each term of $\chi^2$ is one on average, because $\sigma^2$ is the mean squared error. Fitting three parameters to 100 samples absorbs about three terms, which leaves 97 *degrees of freedom* and an expected minimum of 97.

**One unknown.** The *standard error* is the standard deviation that an estimate would have over many repeated experiments. In the example of §1 a change of the resistance by 1% moves each of 100 pressure samples by about 0.8 mmHg. One sample with noise of 2 mmHg therefore fixes the resistance only to 2.5%. The mean of $n$ independent samples scatters $\sqrt n$ times less than one sample, so 100 samples give 0.25% (ours). In general, with $J_i = \partial y_i/\partial\ln\theta$, the standard error of $\ln\theta$ is $\sigma/\sqrt{\sum_i J_i^2}$. §1 finds 0.3%, because two more parameters are estimated from the same data. Near its minimum $\chi^2$ rises with the square of the distance, counted in standard errors. A rise of $1.96^2 = 3.84$ therefore corresponds to 1.96 standard errors, the half-width of a 95% interval.

**Several unknowns.** Their errors can be linked. The *variance* is the square of the standard deviation, and the *covariance* of two errors is the mean of their product. Divided by the two standard deviations the covariance becomes the *correlation*, between −1 and 1. A correlation near −1 means that one estimate is too high whenever the other is too low. For small errors the matrix of all variances and covariances is approximately $(J^\top J/\sigma^2)^{-1}$, where $J$ has one column per parameter. The matrix in the bracket is the *Fisher information*. For one unknown it is $\sum_i J_i^2/\sigma^2$, one over the squared standard error. Suppose that raising one parameter by 1% and lowering another by 1% leaves every output the same, to first order. The matrix turns this direction into zero, which is what an *eigenvalue* of zero means, and it has no inverse. The data then say nothing about a change in that direction, but they can still determine the product of the two parameters, which it leaves unchanged.

**Prior and posterior.** The *prior* is a distribution that states what is plausible before the data are seen, for example that a flow meter is right to about 10% (one standard deviation). Bayes’ rule multiplies it by the likelihood and rescales the result to total probability one. This is the posterior distribution of the parameters.

**Intervals.** A 95% *credible interval* holds the parameter with 95% probability under the posterior. A 95% *confidence interval* comes from a procedure that is meant to contain the true value in 95% of repeated experiments. The 95% is the *nominal* level. The share that is really reached is the *coverage*. For the fit in this lecture the two kinds of interval nearly coincide (§5).

## 1. The Windkessel as an estimation problem

**In short.** Fitting a model means choosing its parameters so that its output comes as close as possible to the measurement. With pressure and flow over one heartbeat, three numbers that describe the arteries can be recovered to within a few per cent. That holds for a perfect model, an exact flow, and a known pressure in the veins. The rest of the lecture asks what happens when these assumptions fail.

The synthetic patient is the running example of cm2, an illustrative adult at rest. The heart beats at 1.2 Hz and ejects 70 mL in 0.30 s as one half sine, which gives a mean flow of 84 mL/s and a peak of 367 mL/s (ours). In the three-element model the pressure is $$
p(t) = p_v + Z_c\,Q(t) + p_C(t), \qquad C\,\frac{\mathrm d p_C}{\mathrm d t} = Q - \frac{p_C}{R_d},
$$ where $p_C$ is counted from the venous pressure $p_v = 5$ mmHg, so it is 5 mmHg lower than the $p_C$ of cm2. The other values are the characteristic impedance $Z_c = 0.05$ mmHg·s/mL, the distal resistance $R_d = 0.95$ mmHg·s/mL, and the compliance $C = 1.5$ mL/mmHg. They are the values of cm2, where their sources are given, and not measurements of a person. The resulting pressure is 111/70 mmHg with a mean of 89 (ours).

The measurement consists of 100 pressure samples over one beat with independent noise of $\sigma = 2$ mmHg. The noise level is our choice. It is at the favourable end: a review considers catheter measurements of pressure precise to within a few mmHg [Nolte and Bertoglio 2022, Catheterization (invasive)], but gives 5 mmHg and more for pressure differences (§13). The flow and the venous pressure are taken as exact in this section.

With $\theta = (R_d, C, Z_c)$ the fit minimises $$
\chi^2(\theta) = \sum_{i=1}^{100} \frac{\bigl(d_i - p(t_i;\theta)\bigr)^2}{\sigma^2} .
$$ This is the established way to obtain Windkessel parameters from pressure and flow [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance]. For our first synthetic record the result is:

| Parameter           | True | Fitted | Standard error |
|---------------------|------|--------|----------------|
| $R_d$ (mmHg·s/mL) | 0.95 | 0.954  | 0.3%           |
| $C$ (mL/mmHg)   | 1.5  | 1.52   | 2.1%           |
| $Z_c$ (mmHg·s/mL) | 0.05 | 0.0499 | 3.1%           |

One beat, 100 samples, noise 2 mmHg, flow and venous pressure known exactly (ours). cm2 gives slightly larger errors for 84 samples.

The resistance is the most certain because it is fixed by the mean pressure, to which all samples contribute, and because the venous pressure is taken as known. The minimum $\chi^2$ is 84 for 97 degrees of freedom. A ratio near one means that the residuals are as large as the assumed noise. Three distant starting points lead to the same minimum, and one fit takes 37 evaluations of the model.

The data need not be whole curves. A study of one patient with repaired tetralogy of Fallot fitted the arterial Windkessels to the extreme pressures, the pressure at the end of the cycle, and the steepest rise. In its model of the whole heart, the parameters of the passive muscle and of its support by the pericardium could not be identified individually [Inverse analysis of a 3D–0D closed-loop model, Limitations].

#### Fitting a whole-heart model in parts (research level)

The authors of this study split a large inverse problem into small, independent, well-posed ones [Inverse analysis of a 3D–0D closed-loop model, Abstract], which was possible because the quantities that couple the parts had been measured [Inverse analysis of a 3D–0D closed-loop model, Abstract]. They report that both fits had a unique minimum [Inverse analysis of a 3D–0D closed-loop model, Results of the inverse analysis framework, ‘Table 8’], one for each of the two arterial Windkessels. The venous parameters were tied to the arterial ones by fixed rules, since the pressures and flows they need could not be measured [Inverse analysis of a 3D–0D closed-loop model, Inverse analysis framework, ‘Identification of 0D submodels parameters’]. The measured volumes and flows were not fully consistent with each other [Inverse analysis of a 3D–0D closed-loop model, Discussion], so the volumes were adjusted.

## 2. Identifiability and the missing flow

**In short.** Some parameters cannot be found, however accurate the measurement. Double the flow, halve both resistances, double the compliance, and the pressure stays exactly the same. Someone who knows the pressure and the shape of the flow, but not its size, cannot tell these two patients apart. If the venous pressure is known as well, one thing remains certain: the product of resistance and compliance, which sets how fast the arteries drain. Someone who knows nothing about the flow cannot determine even that.

A parameter is *structurally* identifiable if perfect data of the planned kind determine it. It is *practically* identifiable if the actual data, with their noise, determine it well enough for the purpose. The first property belongs to the model and the choice of outputs, the second also to the noise and the number of samples.

**A direction without information.** cm2 shows that the pressure of the three-element model does not change when the flow is multiplied by a factor $g$ (there written $k$) and the parameters become $$
(R_d,\; C,\; Z_c) \;\to\; (R_d/g,\; g\,C,\; Z_c/g) .
$$ If the flow is known only up to scale, $g$ is a fourth unknown. The Fisher information for the four logarithms has one eigenvalue equal to zero, and no amount of pressure data changes this (ours). What the pressure still determines depends on what else is known:

- **Shape of the flow and venous pressure known.** The two time constants $R_dC$ and $Z_cC$ are determined, and so is the ratio of flow to compliance. For the time constants it is already enough that the inflow is zero while the valve is closed (cm2). A review uses this to detect the end of ejection from the pressure alone, where the estimation reduces to two time constants [Westerhof et al. 2009, Section 4 Use and clinical relevance of the Windkessel].
- **Venous pressure known to a few mmHg.** The mean pressure fixes only the sum $p_v + (R_d + Z_c)\bar Q$, with the mean flow $\bar Q$. Even with an exact flow, an uncertainty of 3 mmHg in $p_v$ raises the error of $R_d$ from 0.3% to 3.7% and that of $R_dC$ from 2.1% to 4.3%, while that of $C$ stays at 2.1%. If $p_v$ is fitted without prior knowledge, the errors of $R_d$ and $R_dC$ after one beat are about 50%, so neither is determined in practice (ours, see also cm2). An error of this size lies outside the range of the linear estimate and only shows that the data do not suffice. This differs from the unknown scale of the flow: the diastolic decay bends towards $p_v$ and so contains it, and 100 beats of a correct model with a constant $p_v$ would reduce both errors to 5% (ours).
- **Nothing known about the flow.** None of these quantities is determined, because every set of parameters reproduces the pressure with some inflow (cm2).

The results below belong to the first case, with the size of the flow known to a stated accuracy, unless another error of the venous pressure is given.

**The profile of the misfit.** The *profile likelihood* of $C$ is found by fixing $C$ at a series of values, refitting the other parameters each time, and recording how far $\chi^2$ rises above its minimum. With exact flow the rise is 159 at $C = 1.2$ and 219 at $C = 2.2$ mL/mmHg, where 3.84 marks the 95% interval. With flow of unknown scale the profile is flat: the rise is zero at both, since $R_d$ and $g$ compensate (ours).

**Between the two extremes.** In practice the scale of the flow is known to some accuracy. A relative standard deviation $s$ of the calibration error enters as a prior on $\ln g$.

| Flow scale known to | Error of $R_d$ | Error of $C$ | Error of $R_dC$ |
|---------------------|------------------|------------------|------------------|
| Exactly             | 0.3%             | 2.1%             | 2.1%             |
| 5%                  | 5.0%             | 5.4%             | 2.1%             |
| 10%                 | 10%              | 10.2%            | 2.1%             |
| 20%                 | 20%              | 20.1%            | 2.1%             |

Relative standard deviations for one beat with 2 mmHg noise, venous pressure and shape of the flow known (ours, linearised in the logarithms).

With an error of more than a few per cent, the parameters are no better known than the flow itself, and more pressure samples would not help. At 10% the correlation between the errors of $R_d$ and $C$ is −0.98: the estimate slides along a line of constant product, as Figure 1 shows.

**Figure 1.** An uncertain flow scale stretches the estimates of resistance and compliance along a line of constant product, and leaves their product as certain as before. Dots: 300 fits to synthetic beats (ochre). Line: 95% ellipse from the Fisher information and the stated flow error (ink). Dashed: constant $R_dC$ (grey). Cross: true values. *Try:* set the flow error to zero, then raise it to 20%. The cloud grows along the dashed line and not across it. Simplifications: venous pressure and shape of the flow known, correct model, one constant gain per record.

### Identifiability in larger models

In models with many parameters the directions without information are harder to see. A guideline for cardiovascular modelling calls parameters without influence on the output hard or impossible to identify [Colebank et al. 2024, Identifiability], and recommends to assess identifiability and not to interpret estimates that the data do not determine uniquely [Colebank et al. 2024, Identifiability].

The myocardium is an example, described in detail in cm6. One study estimated the Holzapfel–Ogden law of passive heart muscle from 24 regional strains and one cavity volume [Gao et al. 2015, Section 2.3 Study 2: Application to in vivo modelling] of one healthy volunteer. The eight parameters are unlikely to be estimated unambiguously [Gao et al. 2015, Section 2.3.1 Sensitivity analysis], and the filling pressure was assumed to be 8 mmHg [Gao et al. 2015, Section 2.3 Study 2: Application to in vivo modelling]. With assumed pressures up to 16 mmHg [Gao et al. 2015, Section 3.2 In vivo estimation], the fit reproduced volume and strains equally well each time, but with another material: with a higher assumed pressure the fibres were in general stiffer [Gao et al. 2015, Section 3.2 In vivo estimation]. The stress at a stretch of 1.15 along the fibres doubles from 4.5 to 9.1 kPa between 8 and 16 mmHg (ours). At a fixed pressure, different starting values gave different constants but reasonable agreement in the stress–strain curves of the fibres [Gao et al. 2015, Section 3.2 In vivo estimation].

In arteries, surface distances alone do not separate the stiffness of the wall from the support by the surrounding tissue [Nolte and Bertoglio 2022, Discussion and perspectives]. In both cases the remedy is another measurement or a parameter fixed from a source, and not a better optimiser.

#### What sensitivity can and cannot show about identifiability (research level)

A parameter without influence cannot be identified. The converse is false. When the flow is known only up to its scale, $R_d$, $C$, and $g$ all influence the pressure strongly, and none of them is identifiable, because their effects are linearly dependent. A ranking by sensitivity therefore finds candidates to fix, and the eigenvalues of the Fisher information, the profile, or the posterior are needed to find dependent groups.

The Fisher information is local. It describes the curvature at one point and misses a second minimum. Restarting the optimiser from many points is the usual protection. A study of shear tests on pig heart muscle used 30 random starting points per experiment [Balaban et al. 2016, Section 3.3 Parameter estimation with experimental stress data, ‘3.3.2 Material parameter…], and an upper bound on every parameter, without which many fits crashed or ended in poorer local minima [Balaban et al. 2016, Section 3.3 Parameter estimation with experimental stress data, ‘3.3.2 Material parameter…].

## 3. Noise, calibration error, and model discrepancy

**In short.** Measuring for longer removes random noise. It does not correct a flow meter that always reads too high, and it does not correct a model that leaves something out. In both cases a longer recording gives a narrower interval around a wrong value. A wrong model often leaves a pattern in the remaining error. A wrong scale leaves none.

The standard errors of §1 assume independent noise, an exact flow, and a correct model. We now violate one assumption at a time and fit the same three-element model with the same formula for its interval. In the second case the recorded flow is 10% too high. In the third the data come from the parallel four-element model of cm2, with the same total resistance, compliance, and characteristic impedance and an inertance of 0.0075 mmHg·s²/mL. Averaging $N$ beats reduces the noise to $\sigma/\sqrt N$.

| Data contain                              | $C$ from 1 beat | $C$ from 100 beats | Residual after 100 beats | Coverage, 1 beat |
|-------------------------------------------|---------------------|------------------------|--------------------------|------------------|
| Noise only                                | 1.45                | 1.489 to 1.501         | 0.18 mmHg, no pattern    | 95%              |
| Noise and a flow reading 10% high         | 1.60                | 1.64 to 1.65           | 0.18 mmHg, no pattern    | Below 2%         |
| Noise and an inertance missing in the fit | 2.06                | 2.14 to 2.16           | 0.86 mmHg, clear pattern | 0%               |

Estimates of the compliance, in mL/mmHg, whose true value is 1.5. The ranges are nominal 95% intervals. Coverage is the share of 400 synthetic records whose interval contains the true value (ours).

**Noise** behaves as assumed, provided that its level is right: with $\sigma$ set to half its true value, coverage falls to 68% (ours).

**Calibration error** moves the estimate along the line of constant product of §2, so $C$ comes out 10% too high and $R_d$ 9% too low. The fit is exactly as good as before. Neither the residuals nor the value of $\chi^2$ can reveal the error. Only an independent measurement can, for example of the stroke volume by a second method.

**Model discrepancy** biases $C$ by 43% after 100 beats. cm2 found the same bias without noise. A review reports that the three-element model overestimates compliance, and that the four-element model does not, although its inertance is usually estimated poorly [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance], citing for the first point a study of the pulmonary arteries of dogs and pigs. The size of the bias in the human aorta is not shown there.

After one beat the size of the residual rarely shows the misfit. In the record of the table it is 1.93 mmHg against 1.79 for the correct model, and in only about one record in three does $\chi^2$ alone exceed its 95% limit of 121. A comparison of models is more sensitive, if one suspects which element is missing: the four-element model lowers $\chi^2$ of one beat by 19 on average, where a fall of 3.84 would be significant for one more parameter (ours). After 100 beats the correlation between neighbouring residuals is 0.92, against 0 for the correct model, and $\chi^2$ is about 1,840 where 97 is expected (ours). Figure 2 shows the pattern emerging.

**Figure 2.** With more beats, all three intervals shrink, but only the first around the true value. Upper row: pressure residual of the fit over one beat. Lower row: estimate of the compliance with its nominal 95% interval against the true value (dashed). *Try:* go from 1 to 100 beats. The noise disappears and a pattern remains on the right, where the model lacks an element. In the middle, where the flow reads 10% high, nothing remains to see. Simplifications: identical beats, one random record, constant gain.

### When a biased model predicts well

A biased parameter does not always spoil the prediction. Calibrate the three-element model to 100 beats of the four-element system and change both in the same way:

| Intervention                  | Systolic pressure, predicted and true | Pulse pressure, predicted and true |
|-------------------------------|---------------------------------------|------------------------------------|
| None (calibration state)      | 104.5 and 104.0                       | 28.8 and 29.8                      |
| Total resistance falls by 20% | 87.9 and 87.5                         | 28.9 and 29.9                      |
| Stroke volume rises by 20 mL  | 133.0 and 132.3                       | 37.0 and 38.3                      |
| Compliance halves             | 114.8 and 119.0                       | 48.7 and 58.1                      |

Pressures in mmHg. Predicted: three-element model calibrated to 100 beats. True: four-element system (ours).

For the first two changes the effective parameters compensate for the missing element. The error stays below 1 mmHg in the systolic and below 1.5 mmHg in the pulse pressure. Halving the compliance changes the quantity that absorbed the missing physics, and the predicted pulse pressure is 9 mmHg too low, against 1 mmHg in the calibration state. Agreement with the calibration data would not have warned of it. One should therefore keep calibration and validation data separate [Colebank et al. 2024, Model Validation], and choose validation data close to the intended use (cm10).

According to the same guideline, model discrepancy is ignored in most cardiovascular studies [Colebank et al. 2024, Measurement Error and Model Discrepancy].

#### Including the discrepancy in the statistical model (research level)

One can add a correlated error term $\delta(t)$ to the model, $d = y(\theta) + \delta + \varepsilon$, usually a Gaussian process, and estimate it together with $\theta$ (standard background, not read for this lecture). The interval of the parameters then widens, as it should. The price is a new identifiability problem: a flexible $\delta$ can explain part of what $\theta$ should explain, and only prior knowledge of the size and smoothness of $\delta$ separates them. It does not repair the last prediction above either, because $\delta$ was learned in the unchanged state.

## 4. Sensitivity indices

**In short.** A sensitivity index says what share of the spread of an output comes from the spread of one input. It answers the question which measurement would be most worth improving. The answer depends on how uncertain each input was assumed to be. A statement such as “the compliance explains 73% of the variation” is incomplete without the ranges.

Let the inputs $\theta_i$ vary independently over chosen ranges, and let $\mathrm{Var}(y)$ be the resulting variance of an output $y$. The first-order Sobol index $S_i$ is the share of this variance removed on average when $\theta_i$ becomes known. The total index $S_{Ti}$ is the share that remains on average when everything except $\theta_i$ is known. It includes interactions. In formulas, $$
S_i = \frac{\mathrm{Var}\bigl(\mathrm E[y\mid\theta_i]\bigr)}{\mathrm{Var}(y)}, \qquad S_{Ti} = \frac{\mathrm E\bigl[\mathrm{Var}(y\mid\theta_{\sim i})\bigr]}{\mathrm{Var}(y)},
$$ where $\theta_{\sim i}$ denotes all inputs except $\theta_i$ (standard background, not read for this lecture).

**An example by hand.** Take the time constant $\tau = RC$ with $R$ uniform on 0.8 to 1.2 mmHg·s/mL and $C$ uniform on 1 to 2 mL/mmHg. With $\xi_1, \xi_2$ uniform on −1 to 1, $$
\tau = (1 + 0.2\,\xi_1)(1.5 + 0.5\,\xi_2) = 1.5 + 0.3\,\xi_1 + 0.5\,\xi_2 + 0.1\,\xi_1\xi_2 .
$$ Each $\xi$ has variance 1/3 and the product has variance 1/9. The three terms contribute 27/900, 75/900, and 1/900, so $\mathrm{Var}(\tau) = 103/900 = 0.114$ s². This gives $S_R = 27/103 = 0.262$, $S_C = 75/103 = 0.728$, and an interaction of 0.010. The total indices are 0.272 and 0.738 (ours).

The compliance seems to matter almost three times as much as the resistance, although both enter $\tau$ in the same way. The difference comes only from the ranges, ±20% for $R$ and ±33% for $C$. With ±20% for both, each first-order index is 0.497 (ours).

**Windkessel outputs.** The table gives total indices for the running example under two choices of ranges, and the spread of each output. First-order and total indices differ by less than 0.01 here, so interactions are negligible (ours).

| Output         | Ranges                            | $R_d$ | $C$ | $Z_c$ | Stroke volume | Standard deviation (mmHg) |
|----------------|-----------------------------------|----------|----------|----------|---------------|---------------------------|
| Mean pressure  | All ±20%                          | 0.48     | 0.00     | 0.00     | 0.53          | 13.4                      |
| Pulse pressure | All ±20%                          | 0.00     | 0.29     | 0.07     | 0.63          | 6.0                       |
| Mean pressure  | $C$ ±40%, stroke volume ±10% | 0.78     | 0.00     | 0.00     | 0.22          | 10.4                      |
| Pulse pressure | $C$ ±40%, stroke volume ±10% | 0.00     | 0.85     | 0.04     | 0.10          | 7.8                       |

Total sensitivity indices, from 48,000 model runs per output, stable to 0.02 between two random seeds (ours). The inputs are independent and uniform within their ranges. $R_d$ and $Z_c$ vary by ±20% in all rows.

Two features belong to the model and hold for both choices: the mean pressure does not depend on the compliance, and the pulse pressure hardly depends on the distal resistance. The order of the others depends on the ranges. With stroke volume known to ±20%, improving its measurement reduces the spread of the pulse pressure most. With ±10%, the compliance dominates.

Global sensitivities depend on inputs defined by the user [Lazarus et al. 2022, Introduction]. In a simulation study of the passive left ventricle the rankings under two priors broadly agreed [Lazarus et al. 2022, Sensitivity analysis one], with one exception: the filling pressure was significantly less influential under one of them [Lazarus et al. 2022, Sensitivity analysis one]. An index is also relative: a parameter can dominate an output that changes only little [Huang et al. 2025, Section 3.2 Sensitivity analysis, ‘3.2.2 Global sensitivity analysis’].

**Cost.** The usual estimator needs $K(n+2)$ model runs for $n$ parameters and $K$ samples [Tlałka et al. 2024, Global sensitivity analysis (GSA)]. A study of lumped heart models with 36 parameters [Tlałka et al. 2024, Model outputs], each varied by ±10% [Tlałka et al. 2024, Global sensitivity analysis (GSA), ‘A table displaying the parameter dimension, the numbe…], found for its one-chamber model convergence at about 100,000 samples [Tlałka et al. 2024, One-chamber GSA], which is 3.8 million runs (ours). A whole-heart study put the cost of its analysis at 508 years [Salvador et al. 2023, Table 4] for 704,000 simulations of 6 hours and 20 minutes on 512 cores each [Salvador et al. 2023, Table 4], run one after the other, and used a learned surrogate instead. Learned surrogates belong to the pinns and pinn-cardio series.

#### Ways to reduce the cost (research level)

Fitting a polynomial to a set of runs and reading the indices from its coefficients, the method of *polynomial chaos*, reduced the number of runs by an order of magnitude [Guide to uncertainty quantification, 2016, Abstract] for two cardiovascular models, one of them an estimate of arterial compliance.

The learned surrogate of the whole-heart study itself needed 405 of these simulations, or 107 days [Salvador et al. 2023, Table 4].

## 5. Posterior and prediction intervals

**In short.** Often the parameters are not wanted for themselves but for a prediction: the pressure after a drug widens the small vessels, or after the heart ejects more blood. A prediction can be certain although the parameters are not. Whether it is depends on whether the question needs the part that the data left open.

**Sampling the posterior.** With a prior that is flat in the logarithms, the posterior of the Windkessel parameters is proportional to $e^{-\chi^2/2}$. We draw from it with a random-walk Metropolis sampler, the simplest kind of Markov chain Monte Carlo: propose a small random step, accept it always if the misfit falls and with probability $e^{-\Delta\chi^2/2}$ if it rises. Four chains start from different points, and all 20,000 draws are used below. The step follows the inverse Fisher information, and a third of the proposals are accepted.

The number $\hat R$ compares the spread between the chains with that within them and approaches 1 when they agree. Here it is below 1.004. The 20,000 draws are worth at least 1,540 independent ones, and another seed moves the ends of the interval of $C$ by less than 0.006 (ours).

The 95% credible interval is 1.46 to 1.58 mL/mmHg for $C$ and 0.949 to 0.960 mmHg·s/mL for $R_d$. The interval from the standard error in §1 is the same to this precision for $C$, because with 100 samples the posterior is nearly Gaussian. Sampling is worth its cost when it is not, for instance near a bound. A study of the left ventricle used five chains from different starting points and required $\hat R$ below 1.01 [Lazarus et al. 2022, Posterior parameter inference].

**From parameters to a prediction.** Each draw is run through the model under the new condition, and the spread of the outputs is the prediction interval. This interval concerns the true pressure. A new noisy measurement would scatter more. We take the flow scale as uncertain by $s$, the shape of the flow and the venous pressure as known, and ask two questions about the same patient:

- **Vasodilation.** $R_d$ falls by 20% and the flow stays as it is.
- **Volume.** The stroke volume rises by 20 mL and the arteries stay as they are.

| Flow scale known to | 95% interval of $C$ | Systolic, vasodilation | Systolic, volume |
|---------------------|--------------------------|------------------------|------------------|
| Exactly             | 1.46 to 1.58             | 94.7 to 96.4           | 141 to 143       |
| 10%                 | 1.25 to 1.86             | 94.7 to 96.4           | 136 to 148       |
| 20%                 | 1.03 to 2.26             | 94.7 to 96.4           | 132 to 156       |
| True value          | 1.5                      | 95.4                   | 141.5            |

Compliance in mL/mmHg and pressure in mmHg (ours). Between 20 random seeds the ends in the volume column move by up to 0.4 mmHg at 10% and by up to 0.8 mmHg at 20%.

With a known venous pressure the vasodilation is predicted to within 1 mmHg, even when the compliance is uncertain by a factor of two. A relative change of $R_d$ at unchanged flow involves only $R_dC$, $Z_cC$, and the ratio of flow to compliance. None of the three changes with $g$, and the pressure determines them if the venous pressure and the shape of the flow are known (§2). If the venous pressure is known only to 3 mmHg, the 95% interval of the same record widens from 1.7 to 2.9 mmHg, 94 to 97 mmHg, again for every error of the flow scale (ours). The second question adds an absolute volume. Its effect is $1 + 20/(70\,g)$ times the present pressure above venous, so the unknown scale $g$ enters directly. Had the question been a rise by 20 *per cent*, $g$ would cancel, and the answer would be certain again. Figure 3 shows both.

**Figure 3.** The same uncertain parameters give a certain answer to one question and an uncertain answer to another. Left: pressure after a 20% fall of the distal resistance (teal band, 95%). Right: pressure after a 20 mL rise of the stroke volume (magenta band). Dark line: true response. *Try:* raise the error of the flow scale from 0 to 20%. The interval of $C$ widens tenfold, the left band does not change, and the right band opens. Simplifications: correct model, known venous pressure and shape of the flow, constant gain, no reflexes.

An interval should therefore be reported for the quantity of interest. The guideline cited above reports the same for a larger model of both ventricles, calibrated to simulated experiments [Colebank et al. 2024, Output Uncertainty]: outputs that were not part of the calibration remained substantially uncertain [Colebank et al. 2024, Output Uncertainty]. These intervals still assume a correct model. The last row of the second table in §3 showed an error of 9 mmHg that no posterior of the wrong model contains.

#### Checks of the sampler (research level)

| Check                                            | Result                   | Purpose                                                                                   |
|--------------------------------------------------|--------------------------|-------------------------------------------------------------------------------------------|
| $\hat R$                                         | Below 1.004              | Compares the spread between chains with that within them. It approaches 1 when they agree |
| Effective sample size                            | 1,540 to 2,060 of 20,000 | Number of independent draws that would give the same accuracy                             |
| Ends of the interval of $C$ over five seeds | Vary by less than 0.006  | Result does not depend on the seed                                                        |

Checks of the sampler for the running example (ours). If one chain is displaced by 10% in $C$, $\hat R$ exceeds 1.01.

## 6. Sequential filtering

**In short.** A patient changes while being monitored. A filter processes the measurement as it arrives, corrects its estimate a little at every sample, and can follow a resistance that falls during the recording. It has one setting that matters: how fast the parameter is believed to change. Set too low, the filter reacts late. Set too high, it follows the noise.

The fits so far use the whole record at once. A *sequential* method updates the estimate at each sample, from all observations gathered so far and none from the future [Nolte and Bertoglio 2022, Sequential data assimilation]. The Kalman filter does this with a mean and a covariance in two steps:

1.  **Forecast.** Advance the state by the model over one time step. The covariance follows the model, and the assumed random change adds to it.
2.  **Update.** Compare the forecast with the measurement. Correct the state by the difference times a gain, which weighs the forecast variance against the noise variance. The covariance shrinks.

To estimate parameters, they are added to the state. Here the state is $(p_C, \ln R_d, \ln C)$, with $Z_c$ and $p_v$ known. The model gives no equation for the parameters, so a *random walk* is assumed, a sum of small independent random steps: $\ln R_d$ changes by a standard deviation $q$ over one second, and by $q\sqrt t$ over $t$ seconds. The compliance is estimated too, but assumed to stay constant. The *unscented* filter handles the nonlinearity by running the model from a few chosen points around the mean, here six, and computing the mean and covariance of the results.

**A resistance that falls.** The record has 30 beats. After beat 10 the distal resistance falls by 30%, from 0.95 to 0.665 mmHg·s/mL.

| Assumed change $q$ per second | Beats until 90% of the fall is seen | Scatter of $R_d$ in the last 10 beats | Spread of the standardised errors |
|------------------------------------|-------------------------------------|------------------------------------------|-----------------------------------|
| 0.3%                               | 4.0                                 | 0.2%                                     | 1.48                              |
| 3%                                 | 0.9                                 | 1%                                       | 1.03                              |
| 30%                                | 0.3                                 | 6%                                       | 0.99                              |

Unscented filter on synthetic pressure with exact flow, averages over 40 random records (ours). The spread varies by 0.015 (standard deviation) between records.

The last column tests the filter against itself. The difference between each forecast and the measurement, divided by its predicted standard deviation, should have a spread of one. With $q$ too small the spread is 1.48, which is visible without knowing the truth. With $q$ too large the spread stays within 0.02 of one, which a single record hardly resolves. The larger scatter is then the only sign. In a record without a change the spread is one even for $q = 0$ (ours).

**Figure 4.** A filter follows a sudden fall of the resistance with a delay set by the change it was told to expect. Teal: estimate with 95% band. Dashed: true resistance. Grey line: the best constant value for the whole record. *Try:* set the assumed change to 0.3% per second and read the delay, then to 30% and read the scatter. The spread of the standardised errors shows when the setting is too small. Simplifications: one random record, exact flow, known $Z_c$ and venous pressure, one step.

Fitting one constant set of parameters to the same record gives $R_d = 0.75$, which is true at no time, and a compliance of 1.9 instead of 1.5. The residual of 10 mmHg against a noise of 2 shows that something is wrong (ours). The filter has a related weakness. Its simplest form assumes that parameters are constant in time [Nolte and Bertoglio 2022, Estimation of boundary data only], and a random walk expects only as much change as it was told. A quantity that varies within the beat strains this assumption. One study nevertheless estimated a pulsating inflow in this way, and in a flow phantom found good agreement with independent velocity measurements [Nolte and Bertoglio 2022, Estimation of boundary data only].

**In larger models.** For a three-dimensional model the full covariance cannot be stored. A reduced-order filter keeps the uncertainty in the parameters only and needs one model run per parameter plus one [Nolte and Bertoglio 2022, Reduced‐order Kalman filtering (perfect knowledge on X(t \<sub\>0\</sub\>))].

#### Uses of the reduced-order filter (research level)

The runs of this filter can go in parallel. It was used to estimate 27 Windkessel parameters [Nolte and Bertoglio 2022, Sequential approaches] of an aorta with synthetic data, where pressure measurements were crucial when the initial pressure was wrong [Nolte and Bertoglio 2022, Sequential approaches]. Another route estimates in a lumped surrogate and corrects it with a few three-dimensional runs [Nolte and Bertoglio 2022, Sequential approaches].

## 7. Gradients for many unknowns

**In short.** The stiffness of an artery can differ from place to place. The unknown is then a curve and not a number. Changing each point of the curve in turn to see what happens would take one simulation per point. A second, related simulation gives the effect of all points at once. Even so, the data leave fine detail open, and the method must be told to prefer smooth answers.

**The problem.** A carotid segment of 40 mm length and 4 mm radius is stretched by a pulse pressure of $p = 40$ mmHg. The displacement $u(x)$ of its wall satisfies, in a linear model with an assumed axial tension $T_a$, $$
-T_a\,u'' + k(x)\,u = p , \qquad u' = 0 \ \text{at the ends}.
$$ The stiffness $k$ is the pressure per unit of radial displacement, $\beta/(\sqrt\pi\,r_0^2)$ in the symbols of cm3. By the relation given there it is $k_0 = 2\rho c^2/r_0 = 13.3$ kPa/mm for a wave speed of 5 m/s, and a patch of 10 mm is three times as stiff. The 5 m/s is the round value of this series for the aorta. cm3 finds 6 to 8 m/s for the carotid, which would make the wall 1.4 to 2.6 times as stiff and change the numbers but not the method. $T_a = 80$ N/m is our choice. It sets a length $\sqrt{T_a/k_0} = 2.5$ mm over which the wall smooths differences in stiffness. The displacement is 0.40 mm away from the patch and 0.14 mm on it. We observe it at 81 points with noise of 0.02 mm and look for $k$ at the same 81 points (all ours).

**Regularisation.** With $m = \ln(k/k_0)$ the cost function is $$
F(m) = \frac12\sum_i \frac{(u_i - d_i)^2}{\sigma_u^2} + \frac{\eta\,\ell}{2}\int_0^{\ell} (m')^2\,\mathrm dx ,
$$ with segment length $\ell$ and a weight $\eta$. The second term penalises rapid changes. Without it the problem is *ill-posed*, the opposite of well-posed: small errors in $u$ cause large errors in $k$. The equation gives $k = (p + T_a u'')/u$, and a second difference on a grid of spacing $h$ multiplies independent noise by about $\sqrt6/h^2$. With $h = 0.5$ mm the noise of 0.02 mm becomes 0.2 mm⁻¹ in $u''$, and $T_a u''$ is then uncertain by 16 kPa, three times the load of 5.3 kPa (ours). Regularisation is crucial in this case [Nolte and Bertoglio 2022, General mathematical formulation], and the same is stated for the contractility of heart muscle as an unknown field [Pozzi et al. 2024, Section 2.2 The cost functional].

| Weight $\eta$ | Residual over noise | Error of $k/k_0$ | Highest $k/k_0$ (true 3) |
|-----------------|---------------------|-------------------|---------------------------|
| 0.001           | 0.66                | 1.67              | 14                        |
| 1               | 0.99                | 0.18              | 3.3                       |
| 1000            | 3.9                 | 0.79              | 1.4                       |

Estimates of the stiffness field for three weights and one noise record. Residual and error are root-mean-square values (ours). Over eight other records the error for $\eta = 1$ lies between 0.16 and 0.26, and the highest value for $\eta = 0.001$ between 5 and 18.

With a small weight the curve fits the noise and the stiffness oscillates. With a large one the patch disappears. A useful rule is to raise $\eta$ until the residual equals the noise (the discrepancy principle, standard background, not read for this lecture). The noise level must be known, and the result is slightly too smooth, since the fit absorbs part of the noise. A residual well below the noise is a warning and not a success.

**Figure 5.** The weight of the smoothness term decides between noise and loss of the patch. Upper plot: measured displacement (dots) and fit (teal). Lower plot: estimated stiffness (teal) and true stiffness (dashed). *Try:* move the weight until the residual equals the noise level. The estimate then shows the patch, with rounded edges. Smaller weights fit the dots better and give a worse stiffness. Simplifications: linear wall, static load, synthetic data from the same model.

**The gradient.** Minimising $F$ needs its derivative with respect to all 81 unknowns. Write the discretised model as $A(m)\,u = b$. Changing $m_j$ changes $u$ by $-A^{-1}(\partial A/\partial m_j)u$, and the data term by $$
-\,w^\top A^{-1}\,\frac{\partial A}{\partial m_j}\,u , \qquad w = \frac{u-d}{\sigma_u^2} .
$$ Read from right to left, this needs one solve for every $j$, as finite differences do, 82 solves in total. Read from left to right, $w^\top A^{-1}$ is the same for all $j$. The adjoint method computes this one vector. One extra solve, $$
A^\top \lambda = -w, \qquad \frac{\partial F}{\partial m_j} = \lambda^\top \frac{\partial A}{\partial m_j}\,u + \text{(smoothness term)},
$$ serves all $j$. The gradient costs 2 solves instead of 82. The complete fit with $\eta = 1$ takes 24 gradients, which is 48 solves with the adjoint and 1,968 with one-sided differences (ours).

The gain grows with the number of unknowns: finite differences scale linearly with it [Nolte and Bertoglio 2022, Variational data assimilation], the adjoint method has a cost basically independent of it [Nolte and Bertoglio 2022, Variational data assimilation]. This refers to the solves. The products with $\partial A/\partial m_j$ are still formed for every unknown, but they are cheap.

**Testing a gradient.** A wrong adjoint often still reduces $F$ for a while. Two tests are standard. Compare with central differences at a few points, where ours agree to a relative error below $10^{-6}$. And check that $F(m + \epsilon v) - F(m) - \epsilon\,v^\top\nabla F$ falls with $\epsilon^2$. A study of pig heart muscle used the second test [Balaban et al. 2016, Section 3.1 Verification].

**Do the measurements suffice?** The estimate above uses data that the same model produced, on the same grid, so it is a best case. An experiment came closer to a real test, with the reduced-order filter of §6 in place of an adjoint: the stiffness of ten sub-segments of a silicone tube was estimated from magnetic resonance images [Nolte and Bertoglio 2022, Sequential approaches] and matched a mechanical test [Nolte and Bertoglio 2022, Sequential approaches]. A stiff patch added to one segment was found [Nolte and Bertoglio 2022, Sequential approaches]. In one patient with a repaired narrowing of the aorta, the same approach gave too high a stiffness where the aorta touches other vessels, because that contact was not in the model [Nolte and Bertoglio 2022, Sequential approaches]. This is a model discrepancy in the sense of §3.

#### Time-dependent problems (research level)

For a model that evolves in time the adjoint equation runs backwards from the last time to the first. At each step it needs the forward solution at that time, so the whole trajectory must be stored [Nolte and Bertoglio 2022, Variational data assimilation, ‘General adjoint‐based optimization algorithm’], or recomputed from checkpoints. The backward problem is linear and costs about as much as the forward problem or less [Nolte and Bertoglio 2022, Variational data assimilation, ‘General adjoint‐based optimization algorithm’].

Two orders of work exist. Deriving the adjoint equation first and discretising it afterwards gives a gradient that agrees with the discrete cost function only up to discretisation error. Discretising first and transposing the discrete equations gives the exact gradient of the discrete cost function, which is what the optimiser and both tests above need. The second test is sensitive: a gradient that is wrong by 10% gives a remainder that falls only with $\epsilon$ (ours). Reverse-mode automatic differentiation does the same for a program (standard background, not read for this lecture).

**Filter or adjoint.** For few parameters and a model that is hard to differentiate, a filter or finite differences are simpler: both need one run more than there are parameters [Balaban et al. 2016, Section 1 Introduction], and these runs are independent. The filter needs them once for the whole record, finite differences at every step of the optimiser. For a field, only the adjoint method remains affordable. It returns a best fit and not an uncertainty. An approximate covariance needs the curvature of $F$, hence further solves.

#### Published examples (research level)

For eight parameters of heart muscle, fitted to shear tests on pig tissue, one study estimated the adjoint gradient to be 48 times faster than finite differences [Balaban et al. 2016, Section 4.4 Implications for organ-scale image-based parameter estimation with spatially…]. This is a count and not a timing: each of eight nonlinear solves takes about six linear ones [Balaban et al. 2016, Section 4.3 Computing functional gradients in cardiac mechanics], and the adjoint equation takes one. The forward solution, which both methods need, is left out (Balaban et al. 2016).

A study of flow in an aneurysm estimated the inflow over time and the initial velocity, more than 200,000 unknowns from a dog’s vessel measured outside the body [Nolte and Bertoglio 2022, Estimation of boundary data and initial condition], for which finite differences would be out of the question. To make this solvable the grid was coarse and the viscosity was raised artificially [Nolte and Bertoglio 2022, Estimation of boundary data and initial condition]. The result agreed with the data only qualitatively [Nolte and Bertoglio 2022, Estimation of boundary data and initial condition].

## 8. Projection-based reduced models

**In short.** If all solutions of interest look alike, each can be written as a mixture of a few typical shapes. A reduced model stores these shapes and computes only the mixture. This works well when a parameter changes the strength of a feature. It works poorly when the feature moves, and it can fail for situations that were not among the examples used to build it.

**Construction.** A reduced-order model by projection has two phases:

- **Offline.** Solve the full model for a set of training parameters. Collect the solutions, the *snapshots*, and extract the $r$ shapes that represent them best by proper orthogonal decomposition (POD). These *modes* are the leading left singular vectors of the matrix of snapshots, and the discarded singular values measure what they miss of the training solutions. Let the columns of $V$ be the modes.
- **Online.** For a new parameter write $u \approx Vz$ with $r$ unknown coefficients $z$, and require that the residual $AVz - b$ is orthogonal to every mode, $V^\top(AVz - b) = 0$. This gives $$
\bigl(V^\top A(\theta)\,V\bigr)\,z = V^\top b .
$$

This is the Galerkin method with modes in place of finite elements. POD alone is not a model [Review of accelerated vascular flow simulation, Proper orthogonal decomposition]: it describes the snapshots, and the projected equations make the prediction. The difference from a learned surrogate is that the equations are kept.

**When it works.** We reduce the wall problem of §7 for two families of 41 training solutions each. In the first the patch stays in place and its stiffness varies from 1 to 5 times $k_0$. In the second the stiffness is fixed at 3 and the centre of the patch moves from 10 to 30 mm.

| Modes needed for a worst error of | Stiffness varies | Patch moves |
|-----------------------------------|------------------|-------------|
| 1%                                | 2                | 8           |
| 0.1%                              | 3                | 20          |

Largest relative error of the displacement over 23 parameter values between the training values, in the root-mean-square sense along the segment and against the full discrete solution (ours). At single points on a moving patch the error can be more than three times as large.

Both families have one parameter, so the number of parameters does not decide. A moving feature visits new places, and each needs its own shape.

**When it fails.** Train only with patches centred between 10 and 20 mm. A patch at 15.2 mm is reproduced with 6 modes to 0.4%. A patch at 28 mm gives an error of 36%, hardly less than the 38% made by ignoring the patch altogether, and 12 modes still give 33%. The training data do not warn of this: the 6 modes reproduce the training solutions to 0.3% (root mean square).

The failure belongs to the moving feature and not to every extrapolation. The basis for the patch that stays in place, trained up to 5 times $k_0$, still has an error of only 0.4% with 3 modes when the patch is 10 times as stiff as the rest (ours). Without a test one does not know which case applies. Figure 6 shows the moving patch.

**Figure 6.** For a moving patch a reduced model is accurate where it was trained and wrong outside, and more modes hardly help. Left: error against the number of modes for a patch of varying stiffness (ochre) and a moving patch (teal). Right: full solution (dark) and reduced solution (magenta) for a basis trained with patches centred in the shaded range. *Try:* move the patch beyond 20 mm and add modes. The error hardly falls. Simplifications: a linear, static problem in one dimension, for which no speed-up is claimed.

**Evidence from cardiovascular models.** Electrical activation of the heart is the moving-feature case, since a front crosses the tissue. The authors of one study state that a single global basis becomes inefficient for moving features such as fronts [Pagani et al. 2017, 1.1. The need of local reduced order models]. For an idealised left ventricle with 31,765 mesh vertices [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle] and a simple ionic model [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle] with two variables, the global basis needed 275 modes for the potential and 1,956 for the nonlinear ionic term [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle], and the speed-up was only 3.4 [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle]. Several small bases, one for each group of similar states, raised it to 35.5 [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle], and the mean error stayed near 1%, as with the global basis [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle].

For steady inflow into synthetic coronary segments, one straight tube deformed into different shapes [Buoso et al. 2019, Section 2.2 Geometry database], a reduced Navier–Stokes model was about 25 times faster [Buoso et al. 2019, Abstract]. Against the full model, not against measurements, the errors of the pressure drop in the training cases were up to 25% and below 8 mmHg [Buoso et al. 2019, Section 4 Discussion] and mostly underestimates [Buoso et al. 2019, Section 4 Discussion], and those in 25 test cases of the same family were very similar [Buoso et al. 2019, Section 4 Discussion]. Used for estimation, such a systematic error acts as a model discrepancy (§3).

**When it pays.** Let the offline phase take $M$ full runs and let the online run be $a$ times faster. The reduced model saves time after $M/(1 - 1/a)$ queries. In the study of the heart the full model took 64 minutes [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle] and the training set had 50 parameter vectors [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle], which is 53 hours of training. At a speed-up of 35.5 it saves time from the 52nd query on, at 3.4 from the 71st (ours, without the time to build the basis). A posterior justifies this cost, provided that it stays inside the trained range: 20,000 draws in sequence would take more than two years with the full model (ours).

#### The two studies in more detail (research level)

**Activation.** The speed-up of 35.5 is the best of four ways of grouping the states (21 to 35.5), and the storage doubled [Pagani et al. 2017, 5.2. Test case II: idealized left ventricle]. In the paper’s other test, a square of tissue in which an ischaemic region changes its place and size [Pagani et al. 2017, 5.1. Test case I: monodomain equation], the gain was smaller: from about 6 with the global basis [Pagani et al. 2017, 5.1.2. Local ROMs] to at most 12.8 [Pagani et al. 2017, 5.1.2. Local ROMs].

**Coronary flow.** Each time step solves for 330 and 282 unknowns for velocity and pressure instead of 225,000 and 75,000 [Buoso et al. 2019, Section 4 Discussion]. The speed-up of about 25 is far less than this reduction in size. The source does not separate the causes. It notes that the reduced matrices are dense [Buoso et al. 2019, Section 4 Discussion], and that the times include the exchange of data with the flow solver [Buoso et al. 2019, Section 4 Discussion].

#### Further limits (research level)

- **Nonlinear terms.** Projection does not remove the dependence on the full model when the equations are nonlinear [Review of accelerated vascular flow simulation, Proper orthogonal decomposition with projection], because the nonlinear term is evaluated on the full grid and then projected. *Hyper-reduction* evaluates it at selected points only. It supplied the 1,956 functions above. The same happens for a linear equation if the parameter does not enter $A$ as a sum of fixed matrices with scalar factors. The stiffness of a fixed patch does, the position of a patch does not.
- **Geometry.** A geometry outside the training data is typically very challenging [Review of accelerated vascular flow simulation, Proper orthogonal decomposition with projection], and anatomies differ between patients in more ways than a few parameters describe.
- **Stability.** Stability over long times is not guaranteed for unsteady flow [Review of accelerated vascular flow simulation, Proper orthogonal decomposition with projection]. The modes that are dropped are often those that dissipate energy. The review adds that periodically driven flows have given accurate long-term predictions [Review of accelerated vascular flow simulation, Proper orthogonal decomposition with projection].
- **Access.** Projection needs the implementation of the full solver [Review of accelerated vascular flow simulation, Proper orthogonal decomposition with projection], which commercial software often does not provide.
- **Error bounds.** For linear problems of the type used here, computable bounds on the reduction error exist (standard background, not read for this lecture). For the nonlinear activation problem the authors of the 2017 study knew of no a posteriori bounds [Pagani et al. 2017, 1.2. The content of this paper and comparison with other existing approaches]. Test solutions then take their place.
- **Gain in practice.** One run of the coronary model, 0.1 s of flow [Buoso et al. 2019, Section 3.3 ROM training] in 20,000 steps, still takes about 37 minutes instead of 14 hours (ours, from its times per step [Buoso et al. 2019, Section 4 Discussion]). In one stiffness estimation on synthetic data with three moduli and two geometries [Nolte and Bertoglio 2022, Variational approaches], a basis built from solutions at different moduli reduced the number of linear solves only slightly [Nolte and Bertoglio 2022, Variational approaches].

## 9. Methods and their cost

**In short.** The methods differ in what they return and in how many simulations they use. A best fit needs tens, an interval for the prediction thousands, a full sensitivity analysis many thousands to millions. How long one simulation takes decides what can be asked.

The table lists the methods of this lecture for $n$ unknown parameters.

| Method                         | Returns                        | Model runs                                                                                           | Suited to                     | Main weakness                       |
|--------------------------------|--------------------------------|------------------------------------------------------------------------------------------------------|-------------------------------|-------------------------------------|
| Least squares with differences | Best fit, local errors         | $n+1$ per gradient with one-sided differences, $2n$ with central ones as in §1, tens of steps | Few parameters                | Local, assumes a correct model      |
| Profile likelihood             | Interval, flat directions      | One fit per point                                                                                    | Few parameters of interest    | One parameter at a time             |
| Sobol indices                  | Ranking of inputs              | $K(n+2)$, $K$ from thousands to 100,000                                                         | Planning of measurements      | Depends on the ranges               |
| Metropolis sampling            | Posterior, prediction interval | Thousands, in sequence                                                                               | Fast models                   | Slow for many correlated parameters |
| Reduced-order filter           | Estimate over time             | $n+1$ in parallel                                                                                 | Parameters that drift         | Needs an assumed rate of change     |
| Adjoint method                 | Gradient for any $n$      | 2 solves per gradient                                                                                | Fields                        | Derivation, storage, no interval    |
| Projection                     | Cheaper model                  | Tens to hundreds offline                                                                             | Many queries in a known range | Moving features, new geometry       |

Run counts for a generic problem (ours). Our unscented filter of §6 uses six points for three states, a variant with more points than the minimum.

A review of vascular flow gives gains of projection methods of one to three orders of magnitude [Review of accelerated vascular flow simulation, Proper orthogonal decomposition with interpolation], and adds that attempts to cover arbitrary geometry have seen either large errors or minimal acceleration [Review of accelerated vascular flow simulation, Proper orthogonal decomposition with interpolation]. Every replacement of the model adds its own error to the list of §3, and that error has to be measured on test solutions and included in the interval.

## 10. Summary and defaults

**In short.** Before fitting, ask what the data can determine. After fitting, look at what remains of the error. Report the uncertainty of the answer that is needed, for the ranges and the model that were assumed. Use cheaper models only inside the range in which they were tested.

- **Before the fit.** Compute the Fisher information, or a profile for each parameter, with the planned data. If a direction is flat, add a measurement, fix a parameter with a source, or report only the combination that is determined.
- **Scale of the flow.** Treat the gain of the flow measurement as an unknown with a stated prior. Resistance and compliance are never more certain than this gain.
- **Venous pressure.** State the assumed value and its uncertainty. It enters the resistance and the time constant directly.
- **After the fit.** Plot the residuals over time, and report whether they are independent and identically distributed [Colebank et al. 2024, Measurement Error and Model Discrepancy]. Compare $\chi^2$ with the degrees of freedom, and with that of a model with one more element. Repeat the fit from several starting points.
- **Discrepancy.** A narrow interval is no evidence for the model. Test it on a change like the one to be predicted.
- **Sensitivity.** State the ranges and the spread of the output next to every index. Repeat with another seed and other ranges.
- **Sampling.** Use at least four chains, require $\hat R$ below 1.01, and report effective sample sizes and the variation between seeds.
- **Filtering.** Choose the smallest assumed rate of change for which the standardised forecast errors have a spread of one. The test detects a rate that is too small, hardly one that is too large.
- **Fields.** Use the adjoint method, test the gradient, and choose the regularisation so that the residual matches the noise.
- **Reduced models.** Count the queries first. Test on parameters that were not used for training, and refuse queries outside the trained range, or test there against the full model.

## 11. Open questions

- **Discrepancy in clinical use.** For a patient the true system is not known, and a discrepancy term learned in one state need not hold in another. Which validation data reveal an error that matters for the intended prediction is unsolved in general.
- **Errors of the flow measurement.** The results of §2 and §5 depend on how well the flow scale is known. We found no figure in the texts read for the gain error of flow measurements in the aorta, and used 5 to 20% as examples.
- **Uncertainty of fields.** Adjoint methods give a best estimate for thousands of unknowns. Intervals for such fields depend strongly on the regularisation, which acts as a prior that is rarely defended in physical terms.
- **Reduced models and transport.** Local bases help with moving fronts but multiply storage and training. How to bound the error for nonlinear activation, and for a new anatomy, remains open in the texts read.

## 12. Check yourself

1.  The pressure waveform of a patient, the venous pressure, and the shape of the flow are known, but not the stroke volume. A fit with an assumed stroke volume of 70 mL gives $R_d = 0.95$ mmHg·s/mL and $C = 1.5$ mL/mmHg. The true stroke volume is 56 mL. What are the true values, and which number from the fit is still correct?
2.  The interval of the compliance after 100 beats is ten times narrower than after one beat. Why is this no evidence that the estimate is accurate, and which two observations would cast doubt on the model?
3.  The time constant $\tau = RC$ has $R$ uniform within ±30% and $C$ within ±10%. Neglect the interaction. What share of the variance comes from $R$?
4.  A prediction interval is narrow although the intervals of all parameters are wide. Is this a mistake?
5.  A wall model has 5,000 unknown stiffness values. How many solves does one gradient need with one-sided finite differences, and how many with the adjoint method? What does the adjoint method not provide?
6.  A reduced model was trained with 60 full runs and is 4 times faster. After how many queries does it save time? Name one reason not to use it even then.

Answers

1.  The flow is 0.8 times the assumed one. The true values are $R_d = 0.95/0.8 = 1.19$ mmHg·s/mL and $C = 0.8 \times 1.5 = 1.2$ mL/mmHg. The product $R_dC = 1.43$ s is unchanged, as is $Z_cC$ (§2). Both would be wrong if the assumed venous pressure were.
2.  The width reflects the noise only. A wrong flow scale or a missing element shifts the estimate and leaves the width small. A pattern in the residuals and a $\chi^2$ far above the degrees of freedom point to the model (§3). A wrong flow scale shows in neither.
3.  The contributions are proportional to $0.3^2$ and $0.1^2$, so 90% comes from $R$. With equal ranges it would be half (§4).
4.  No. The prediction may depend only on combinations that the data determine, as for the vasodilation in §5. It should still be checked against model discrepancy and an error of the venous pressure.
5.  5,001 and 2. The adjoint method gives no interval, and it does not remove the need for regularisation (§7).
6.  After $60/(1 - 1/4) = 80$ queries. The patient’s geometry or parameters may lie outside the trained range (§8).

## References

- Balaban et al. 2016. Adjoint Multi-Start Based Estimation of Cardiac Hyperelastic Material Parameters using Shear Data. https://arxiv.org/abs/1603.03796
- Buoso et al. 2019. ORIGINAL PAPER. https://interfacegroup.ch/content/uploads/2025/01/2019_Buoso_BMMB.pdf
- Colebank et al. 2024. REVIEW. https://cheslerlab.org/wp-content/uploads/2024/10/colebank-et-al-2024-guidelines-for-mechanistic-modeling-and-analysis-in-cardiovascular-research.pdf
- Gao et al. 2015. Parameter estimation in a Holzapfel-Ogden law for healthy myocardium. https://www.maths.gla.ac.uk/~xl/PE-online.pdf
- Guide to uncertainty quantification, 2016. A guide to uncertainty quantification and sensitivity analysis for cardiovascular applications. https://cris.maastrichtuniversity.nl/en/publications/a-guide-to-uncertainty-quantification-and-sensitivity-analysis-fo/
- Huang et al. 2025. Cardiovascular function changes following lung resection: a computational model to compare afterload increase and contractility loss mechanisms. https://arxiv.org/abs/2505.01264
- Inverse analysis of a 3D–0D closed-loop model. Inverse analysis of patient-specific parameters of a 3D–0D closed-loop cardiovascular model with an exemplary application to an adult tetralogy of Fallot case. https://pmc.ncbi.nlm.nih.gov/articles/PMC12618424/
- Lazarus et al. 2022. Sensitivity analysis and inverse uncertainty quantification for the left ventricular passive mechanics. https://pmc.ncbi.nlm.nih.gov/articles/PMC9132878/
- Nolte and Bertoglio 2022. Inverse problems in blood flow modeling: A review. https://pmc.ncbi.nlm.nih.gov/articles/PMC9541505/
- Pagani et al. 2017. MATHICSE Technical Report Nr. 25.2017 November 2017. https://www.epfl.ch/labs/mathicse/wp-content/uploads/2018/10/Report-25.2017_SP_AM_AQ.pdf
- Pozzi et al. 2024. Reconstruction of the local contractility of the cardiac muscle from deficient apparent kinematics. https://arxiv.org/abs/2404.11137
- Review of accelerated vascular flow simulation. Accelerated simulation methodologies for computational vascular flow modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC10864099/
- Salvador et al. 2023. Real-time whole-heart electromechanical simulations using Latent Neural Ordinary Differential Equations. https://arxiv.org/abs/2306.05321
- Tlałka et al. 2024. Sensitivity analysis of closed-loop one-chamber and four-chamber models with baroreflex. https://pmc.ncbi.nlm.nih.gov/articles/PMC11706439/
- Westerhof et al. 2009. The arterial Windkessel. https://link.springer.com/content/pdf/10.1007/s11517-008-0359-2.pdf
