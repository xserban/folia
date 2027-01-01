# Generative models for flow fields

Source: https://xserban.github.io/folia/pde-foundation-models/posts/fm3-generative/ · Version 0.28 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Guglietta et al. 2026, I Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what a generative model can say about a flow that was measured at a few places, and why the agreement of its samples is no proof that they are right for a new patient. The lecture uses the idea of coverage from pn5 of the series on physics-informed networks and explains it again in short. Readers from machine learning find the flow in a straight tube in the background module M5 §6.*

## Introduction

The flow in an artery can seldom be measured everywhere. An instrument gives the velocity in one plane, or the pressure at two points, and the rest has to be completed. The introduction to a recent study of the heart states the difficulty plainly: several velocity fields can agree with the same measurements [Guglietta et al. 2026, I Introduction]. A network trained on simulated cases can choose among them. The usual network returns one field. A generative model returns as many as we want, each different, and each similar to the cases it was trained on.

This looks like an answer to the question that a single field leaves open: how certain is the result? If a hundred generated fields agree at some point of the vessel, one would like to trust the value there. The lecture examines whether this is justified. A generated field shows what is plausible given three things: the cases of the training set, the assumed error of the measurement, and a method of sampling that is itself approximate. If the patient does not belong to the training set, the fields may agree with each other and all be wrong.

**Running example.** An artery is 10 cm long and has a radius of 4 mm. Over 2 cm it is narrowed to 60% of this radius. The narrowing lies either upstream, between 3 and 5 cm, or downstream, between 7 and 9 cm. The flow is steady and known, 6 mL/s, and the viscosity is 3.5 mPa·s. The pressure drop over the entire vessel is measured. It is 48.9 Pa in both cases, so it does not reveal where the narrowing is. Only the viscous loss of a straight tube is counted. The additional losses at the entrance and behind the narrowing are left out, although in a real artery they can be of similar size. The vessel belongs to the made-up family of arteries used in this series and describes no patient. It is straight, and so it hides the main difficulty of real patients, the shape of their vessels. A formula solves it, so no network is needed, and every statement can be calculated. The example explains why a method works or fails. How well a trained network performs can only be seen from published tests.

> **Calculation.** Pressure drop with a narrowing of 2 cm: Pressure gradient at 4 mm: 8 × 0.0035 Pa·s × 6 × 10⁻⁶ m³/s ÷ (π × (0.004 m)⁴) = 209 Pa/m; At 2.4 mm: 209 ÷ 0.6⁴ = 1,612 Pa/m; 8 cm wide and 2 cm narrow: 0.08 × 209 + 0.02 × 1,612 = 48.9 Pa, wherever the narrowing lies; Without a narrowing: 0.10 × 209 = 20.9 Pa

In the last part of the lecture the example is a group of vessels without a narrowing, whose radii scatter around 4 mm. There one can count how often a stated interval contains the true radius.

The main published study concerns the left side of the heart. Guglietta et al. trained generative models on simulated heartbeats of one person, one for the aorta and one for the ventricle, and let them complete velocity fields of which about 30% was given (§7).

**Outline.** §1 shows why a single best estimate can be a vessel that contradicts the measurement. §2 explains how a generative model makes a sample, and §3 how a measurement steers a trained model without new training. §4 reports published accuracies, including a repetition by a second group. §5 asks what is gained when the differential equation or other physical conditions are used during sampling. §6 contains the main calculation: how often a stated interval contains the truth for patients who differ from the training set. §7 applies the results to the heart and the aorta. Lecture 1 explains pretraining and Lecture 2 the adaptation of a trained model. Neither is required here.

**To remember.** Generated fields show what is plausible under the training set, the assumed measurement error, and the method of sampling. Whether they contain the truth for a new patient has to be tested.

## 1. The average answer

**In short.** When two different vessels explain a measurement equally well, a network trained for the smallest average squared error returns something between them. The result can be a vessel that fits neither the measurement nor any case of the training set. Several samples avoid this. Averages are still useful, if they are taken at the end.

### One measurement and two vessels

Suppose that the training set contains many vessels with an upstream narrowing and equally many with a downstream one. A network receives the measured pressure drop of 48.9 Pa and is asked for the radius along the vessel. Training usually minimises the average squared error. The best answer under this measure is known exactly: it is the average of all radii that are compatible with the input, called the conditional expectation.

Here two vessels are compatible, each with probability one half. At every place where one of them is narrow, the other is wide, and the average radius is 3.2 mm. The network therefore returns a vessel with two mild narrowings. Its pressure drop is 32.9 Pa, a third less than the measured one. Such a vessel could exist, and with 32.9 Pa it obeys the law of the tube. But it does not have the measured pressure drop, and the training set contains nothing like it.

> **Calculation.** Pressure drop of the average vessel: 4 cm with a radius of (4.0 + 2.4) ÷ 2 = 3.2 mm: 209 ÷ 0.8⁴ = 510 Pa/m; 0.06 × 209 + 0.04 × 510 = 32.9 Pa; 32.9 ÷ 48.9 = 0.67, so 33% too little

**Figure 1.** Two vessels with the same pressure drop, and their average, which has another. Above, the selected vessel. Below, the pressure that is lost up to each point, for all three. *Try:* switch between the vessels, and compare the pressure drops at the right end. *Simplified:* straight tube, steady flow, viscous loss only.

The reason is that the pressure drop is not proportional to the radius. The pressure gradient of a tube grows as $1/R^4$ (see M5 §6), so a narrow place costs far more pressure than a wide one saves. For the same reason the averages of two quantities need not fit together. Where one of the two vessels is narrow, the average radius is 3.2 mm, to which the law assigns a pressure gradient of 510 Pa/m. The average of the two pressure gradients is 910 Pa/m. A network that returned both averages would contradict the law, although each of its answers is optimal for itself.

> **Calculation.** Average radius and average pressure gradient in a place that is narrow in one of the two vessels: Average gradient: (1,612 + 209) ÷ 2 = 910 Pa/m; Gradient that belongs to the average radius of 3.2 mm: 510 Pa/m

**To remember.** The best average answer is an average of possible cases. Where the law is not linear, it can contradict the measurement that all these cases fit.

### Networks that learned the average

The effect appears in published tests. The authors of DiffusionPDE trained an operator network (DeepONet) for a simulated flow through a porous material (Darcy flow, §4), on inputs that were known at 500 points only. Its answers were nearly the same for every test input [Huang et al. 2024, Appendix G Training Baselines Methods on Partial Inputs], which they explain by a solution that minimises the average error over all candidates [Huang et al. 2024, Appendix G Training Baselines Methods on Partial Inputs].

A generative model has another aim. It learns the probabilities of the training cases, and it then draws a case at random. In the example it would return the upstream vessel in half of the draws and the downstream one in the other half. In the language of Bayesian statistics, the training set defines a prior, the probabilities before the measurement. The measurement enters through its likelihood, the probability of the measured value for each candidate. Both together give the posterior, the probabilities after the measurement (see M4 §2). Each draw from the posterior is a sample.

An average is not wrong in itself. If only the mean of the radius or of the velocity is wanted, the average answer is the right one, and it has the smallest expected squared error. This also holds for a quantity that depends on the radius in a nonlinear way, if a network is trained to return this quantity itself. A network trained on the pressure drop up to the middle of the vessel returns the correct average of it, and no generative model is needed for this one number. Averages also serve well when all possible cases are close together. The error arises when an average field is inserted into a law that is not linear.

**To remember.** Calculate the wanted quantity, for example the pressure drop, in every sample first and average afterwards. Look at the single values before averaging: if they form two groups, their average may belong to neither.

## 2. From noise to a field

**In short.** A diffusion model learns to remove noise from corrupted fields. To make a new field, it starts from pure noise and removes it in many small steps. Early steps give blurred averages, late ones a single sharp field. Another random start gives another field.

### Removing noise

Write $x$ for a complete field, in the example the radii of ten segments of 1 cm. For the training, a field is taken from the training set, and random noise with the standard deviation $\sigma$ is added to every value. A network receives the corrupted field and the noise level and has to return the clean field. It is called a denoiser and written $D(x;\sigma)$. A model of this kind is a diffusion model. The word has nothing to do with the diffusion of a substance in blood. It refers to the gradual spreading of the noise.

The denoiser is trained with a squared error, so §1 applies to it: its best answer is an average, taken over all clean fields that could have led to the corrupted one. When the noise is strong, nearly every field of the training set is a candidate, and the average is blurred. When the noise is weak, only the fields close to the corrupted one remain.

A sample is made by going from strong to weak noise. One starts from pure noise, asks the denoiser for its estimate, and moves a small step towards it. The estimate at the new, lower noise level is slightly sharper, and the next step follows it. In the common formulation of Karras et al., each small step follows

$$
\frac{\mathrm dx}{\mathrm d\sigma} = \frac{x - D(x;\sigma)}{\sigma},
$$

from a large $\sigma$ down to zero (Karras et al. 2022). In this version the steps contain no further chance, and the starting noise is the only source of randomness [Karras et al. 2022, Section 2 Expressing diffusion models in a common framework]. Other versions add a little new noise in every step.

**To remember.** Every single step moves towards an average. The sample as a whole is no average, because the candidates become fewer as the noise falls.

### The two vessels

For the running example the best denoiser can be written down, because the training set contains only two vessels. Its answer is their average, weighted with the probability of each. At strong noise both weights are close to one half, and the estimate is the average vessel of §1. What counts are the noisy radii at the two possible places. Add the two radii at the downstream place and subtract the two at the upstream place. For the clean upstream vessel the result is 4.0 + 4.0 − 2.4 − 2.4 = 3.2 mm. Suppose that the noisy vessel happens to give this value. With a noise of 10 mm, the probability of the upstream vessel is then 51%. With 3 mm it is 64%, and with 1 mm it is 99%. The decision falls within a limited range of the noise.

> **Calculation.** Probability of the narrowing upstream, from ten noisy radii: d = sum of the two noisy radii at the downstream place minus the sum of the two at the upstream place; Probability = 1 ÷ (1 + exp(−1.6 mm × d ÷ noise²)); For d = 3.2 mm: noise 10 mm: 51%, noise 3 mm: 64%, noise 1 mm: 99%

**Figure 2.** One run settles on one of the two vessels as the noise falls. Each row shows the vessel that the denoiser returns at the given noise level, from strong noise above to weak noise below. *Try:* choose another start, compare the first rows, which are nearly equal, with the last ones, and see which vessel is returned. *Simplified:* two training vessels and an exact denoiser. We chose the three starts so that both results occur. A real training set contains thousands of fields, and the network only approximates the best denoiser.

This calculation also shows a limit of the example. With an exact denoiser and two training vessels, the model can return nothing but these two. A trained network does not reproduce its training set so strictly. If the training set is large enough, it usually returns new fields that resemble the old ones. It may also repeat training fields, which has to be tested. Whether these new fields are correct solutions is not guaranteed by the training.

**To remember.** The starting noise decides which vessel is returned. Many starts show the possible vessels, as far as the training set contains them.

#### Why removing noise reveals the probabilities (research level)

The direction of a step has a statistical meaning. Let $p(x;\sigma)$ be the probability density of the corrupted fields at noise level $\sigma$. For a training set of $n$ fields $x_i$ it is the average of $n$ normal distributions, one around each field. The slope of the logarithm of this density is the score function. Differentiating the sum gives

$$
\nabla\log p(x;\sigma) = \sum_i w_i(x)\,\frac{x_i-x}{\sigma^2} = \frac{D(x;\sigma)-x}{\sigma^2},
$$

where $w_i(x)$ is the probability that $x$ arose from the field $x_i$, and $D=\sum_i w_i x_i$ is the best denoiser. A network that removes noise therefore knows the slope of the logarithm of the density, and this slope points towards more probable fields [Karras et al. 2022, Section 2 Expressing diffusion models in a common framework]. The normalising constant of the density, which nobody can calculate for a complicated set of fields, drops out. The relation is known as Tweedie’s formula (Efron 2011). With it, the equation for $\mathrm dx/\mathrm d\sigma$ above becomes $-\sigma\nabla\log p(x;\sigma)$.

**To remember.** A denoiser is an estimate of the slope of the log probability, written in other units.

Flow matching, a close relative

Flow matching describes the same transport from noise to fields in another way. For each training field one draws a noise field and connects the two by a path, for example a straight line. A network learns the velocity along these paths, by regression and without simulating the transport during the training [Lipman et al. 2022, Abstract]. A sample is made by following the learned velocity from a random start.

The learned velocity is again an average, over all paths that pass through a point. What this lecture says about samples, steering, and coverage holds for flow matching as well. The study of the corrected samples in §5 uses it.

**To remember.** Diffusion and flow matching differ in the paths and in the training. Both turn random noise into fields that resemble the training set.

## 3. One trained model for many questions

**In short.** A trained generative model can be steered by measurements without further training. During sampling, each step is corrected so that the field agrees better with the measurement. The correction is approximate. Apart from the error of this approximation, the training set alone decides between cases that fit the measurement equally well. One model of the atmosphere has answered several different questions in this way.

### A measurement steers the sampling

So far the model draws fields from its training distribution and knows nothing about the patient. One way to change this is to train it with the measurement as an additional input. The model is then bound to this kind of measurement. A second way leaves the network as it is and changes only the sampling. After each step the present estimate is compared with the measurement $y$, and $x$ is moved so that the disagreement falls:

$$
x \;\leftarrow\; x - \zeta\,\nabla_x\,\bigl\lVert y - H\!\left(D(x;\sigma)\right)\bigr\rVert^2 .
$$

Here $H$ calculates from a complete field what the instrument would measure, in the example the pressure drop. The number $\zeta$ sets the strength of the correction. The method is called diffusion posterior sampling (Chung et al. 2022). For another instrument, only $H$ and $y$ are exchanged.

The rule contains an approximation. At a high noise level it compares the measurement with the *average* of all candidates, and §1 has shown that the average may fit badly although every candidate fits. In the example, the denoiser first returns the average vessel with 32.9 Pa. The measured value is 48.9 Pa, so the rule sees an error of 16 Pa. Yet both training vessels agree with the measurement exactly, and nothing has to be corrected. As long as the two vessels are exactly equally probable, the error has no effect, because a very small shift towards either of them leaves the pressure drop of the average vessel unchanged. As soon as one vessel is slightly more probable, the rule moves the noisy field further towards it, although the measurement favours neither. In this symmetric example each vessel is still returned in half of the runs. In general the shares can change. As the noise falls the error of the rule vanishes, but its effect on the samples can remain. The authors of the method prove an upper bound [Chung et al. 2022, Section 3.1 Approximation of the likelihood] for one quantity: the error in the probability of the measurement, given the noisy field, at a single noise level. The bound contains the average distance of the candidates from their mean, which is not known for a flow field. It does not state how far the finished samples are from the correct posterior. In addition, $\zeta$ is usually tuned on test problems. In one of the studies of §4 it was set with the help of a small validation set [Yao et al. 2025, Appendix G Implementation Details of the Guidance Mechanism].

**To remember.** Steering needs no new training. The price is an approximation, so the spread of steered samples is not automatically that of the correct posterior.

### Where the measurement is silent

Add a second pressure sensor in the middle of the vessel. Up to this point an upstream narrowing costs 38.5 Pa and a downstream one 10.4 Pa. If the sensor has an error of 5 Pa, the difference of 28 Pa decides the question. If the error is 1 mmHg, which is 133 Pa, the reading tells almost nothing: even an exact reading of 38.5 Pa leaves the probability of the upstream vessel at 50.6%.

> **Calculation.** Pressure drop over the first 5 cm: Narrowing upstream: 0.03 × 209 + 0.02 × 1,612 = 38.5 Pa; Narrowing downstream: 0.05 × 209 = 10.4 Pa; Difference 28.1 Pa

> **Calculation.** Odds for the upstream vessel if the sensor reads the exact 38.5 Pa: Error 5 Pa: exp(28.1² ÷ (2 × 5²)) = exp(15.7), several million to 1; Error 133 Pa: exp(28.1² ÷ (2 × 133²)) = 1.02 to 1, a probability of 50.6%

What the model returns in this second case is decided by the training set. If nine of ten training vessels are narrowed upstream, about nine of ten samples will be, and a reader could take this for knowledge about the patient. A narrowing in the middle, between 4 and 6 cm, also has a pressure drop of 48.9 Pa. It will never be returned, because no training vessel has it. The agreement of the samples then tells something about the simulations and nothing about the patient.

The general rule concerns the relative probability of two cases. A measurement changes it only if the two cases fit the measurement differently. This does not mean that a quantity without a sensor stays unknown. If it is related to the measured quantity in the training set, the measurement informs about it as well, as far as this relation holds for the patient.

**To remember.** Before the agreement of samples is interpreted, ask whether it comes from the measurement or from the training set. Samples drawn without the measurement show the difference.

### One model of the atmosphere for several tasks

If a measurement can steer a finished model, one pretrained model could serve many tasks. This is the promise of foundation models (see Lecture 1), here without any fine-tuning. The clearest example that we hold comes from weather research. WIND, by Aich et al., is a single pretrained model [Aich et al. 2026, Abstract] of the atmosphere, a diffusion model for short sequences of weather maps. It was trained on ERA5, a reconstruction of past weather from observations and a numerical model, at a coarse resolution of 1.5°. For a new task only the function that we call $H$ changes [Aich et al. 2026, 3.1. Task-Specific Operators]. Its steering rule is a refinement of the one above and takes the uncertainty of the denoised estimate into account [Aich et al. 2026, 3. Approach]. The authors tested their own model on data of the same kind. The results differ from task to task:

| Task                                 | Result of WIND                                                                                                                                      | Better alternative in the same paper                                                                                              |
|:-------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------|
| Complete a map from 1% of its points | error of the geopotential 48.64 against 80.97 for a model trained for this task [Aich et al. 2026, C.5. Enforcing Global Dry Air Mass Conservation] | none for eight of ten variables. The geopotential shows by far the largest difference, and for most of the others it is below 10% |
| Refine a coarse map                  | more fine detail than the specialised models, larger error than the best of them                                                                    | the specialised model has the smallest error [Aich et al. 2026, 4. Experiments]                                                   |
| Forecast over 14 days                | better than the authors’ own specialised model after the first days                                                                                 | specialised weather models score better at medium range [Aich et al. 2026, 4. Experiments]                                        |

The specialised models that the authors trained themselves have the same network design as WIND [Aich et al. 2026, A.2. Architecture &amp; Hyperparameters], except for one further rival in the second task. In the third task, the forecasts that were compared with the authors’ own model start from 24 dates according to the text [Aich et al. 2026, 4. Experiments] and from 100 according to a figure [Aich et al. 2026, 3. Approach].

For the temperature near the ground, five days ahead, the score of WIND is about 30% worse than that of GenCast, a specialised generative model. The score is the CRPS, explained in §6, and smaller is better. The authors point out that WIND was trained at a coarser resolution than specialised models use, so part of the difference may come from there.

> **Calculation.** Score for the temperature near the ground, five days ahead: 0.624 K ÷ 0.482 K = 1.29

Three limits reported by the authors matter for this lecture. The spread of the forecasts was too small at first [Aich et al. 2026, 4. Experiments] and became appropriate only later. Extreme events were underestimated [Aich et al. 2026, 5. Discussion and Future Work]. The third limit is the most instructive. For one storm of July 2021, the authors made the starting state 2 K warmer and correspondingly more humid, and compared the heaviest rain in a forecast over 24 hours with that of the unchanged forecast. With steering, which held the mean temperature and humidity at the raised values, the rain increased by about 14% [Aich et al. 2026, Applying the model in a different climate], close to the value expected from theory. Without steering, the forecast kept only half of this increase [Aich et al. 2026, Applying the model in a different climate], because the model returned towards the climate of its training [Aich et al. 2026, Applying the model in a different climate]. A model of blood flow can be expected to treat an unusual patient in the same way. This is our conclusion by analogy, and it has not been tested.

**To remember.** One pretrained generative model can answer several questions without fine-tuning. A specialised model may still be better, and an unusual state can be drawn towards the training set, as in this study.

### A solver as the rival

The question of this section is older than generative models. Classical Bayesian inversion combines a chosen prior, for example on the radii, with a numerical solver that calculates the measurement for each candidate. Many candidates are tried, and those that agree with the measurement are kept with the correct probabilities (see M4 §8). The equation then holds up to the accuracy of the solver, no training set is needed, and every assumption is written down. The price is one solution of the equations for each candidate, often many thousands.

Between the two stands a mixture: a learned prior with a classical solver as $H$. We hold one comparison. Yao et al. looked for the permeability of a porous material from the pressure in it, with 2D simulations. In one version a finite-difference solver calculated the pressure during sampling, in the other the generative model had learned permeability and pressure together (Yao et al. 2025). Both versions were built by the authors, and the second is their method FunDPS (§4). According to the paper, all experiments ran on one graphics card of the same type [Yao et al. 2025, Appendix F Detailed Experiment Setup, ‘Speed comparison’].

| Version                    | Time | Error, complete pressure         | with noise | with gaps |
|:---------------------------|:-----|:---------------------------------|:-----------|:----------|
| Solver inside the sampling | 57 s | 4.28% [Yao et al. 2025, Table 2] | 4.67%      | 4.47%     |
| Everything learned         | 15 s | 3.64% [Yao et al. 2025, Table 2] | 6.32%      | 3.95%     |

Without noise the learned version was slightly better and four times faster. With noise its error rose by three quarters, whereas that of the version with the solver rose by about a tenth. Measurements in patients always contain noise. The table is one test on one problem, with 50 steps for one version and 500 for the other, and the passage states neither the strength of the noise nor the number of test cases. The prior was learned in both versions, so a fully classical inversion was not tested.

**To remember.** A solver is a serious rival when the number of unknowns is small. In the one test that we hold, with a whole field as the unknown and a learned prior in both versions, the version with a solver inside the sampling was also less sensitive to noise. A new generative method should be compared with it.

## 4. Published accuracy

**In short.** On simulated test problems with few sensors, generative models have far smaller errors than operators that were trained on complete fields. With complete input the advantage is small or absent. A second group repeated the best known study with the original code and obtained other numbers, most of them worse.

### Few sensors

DiffusionPDE is the study most often quoted (Huang et al. 2024). For each equation, one diffusion model learned pairs of fields, for example the permeability of a porous material and the pressure in it (Darcy flow). Sampling was steered by the known values and by the equation. The test problems are two-dimensional and simulated, and the sensors have no error. In four of the five problems 500 of the 128 × 128 points, about 3% [Huang et al. 2024, Section 4.4 Main Evaluation Results] are known, and for the flow around a cylinder 1% [Huang et al. 2024, Section 4.4 Main Evaluation Results]. The errors are averages over 1,000 test cases [Huang et al. 2024, Section 4.4 Main Evaluation Results].

For the solution of the Darcy problem from the material, the authors report an error of 2.5%, against 28% for a Fourier neural operator (FNO) [Huang et al. 2024, Table 1]. In the opposite direction, where the error is the share of wrongly assigned points, it is 3.2% against 49% [Huang et al. 2024, Table 1]. For the other equations the errors of the FNO lie between 70% and about 100%, and above 200% in two inverse problems. An error of 100% is what one obtains by returning zero everywhere. Such numbers show that the operators were used outside their purpose. They had been trained on complete fields [Huang et al. 2024, Appendix G Training Baselines Methods on Partial Inputs] and received only these few points in the test. The authors justify this choice, because operators trained with sparse input were poor as well (§1). They also tried to improve the answers of the four rival networks, three operators and a physics-informed network, afterwards with the help of the equation. For the solution of the Darcy problem, the physics-informed network came down to 6.9% [Huang et al. 2024, Table 5], close to the repeated value of DiffusionPDE below. The operators kept errors of about 30%.

Stronger rivals are methods made for incomplete input. The main table contains none, but the paper reports two elsewhere. A classical kernel method, whose settings are not described, had errors of 18.4% for the solution of the Darcy problem, 14.3% for the Poisson, and 23.1% for the Helmholtz equation [Huang et al. 2024, Appendix N Comparison with Other Baselines]. This is about 3 to 7 times the published error of DiffusionPDE, but less than that of every operator in the table. In the opposite direction its errors were between 34% and 143%. For the flow on a periodic square, a transformer for sparse input (OFormer) had errors of about 17% and 23% [Huang et al. 2024, Section 4.5 Advantage of Guided Sampling], against 6.9% and 10.4% for DiffusionPDE. It needed 3.2 s for a case, and DiffusionPDE 140 s [Huang et al. 2024, Table 7]. A comparison with Gaussian process regression, which completes a field from the mean and the covariance of known fields, is missing.

> **Calculation.** Published errors of the kernel method divided by those of DiffusionPDE, solution, 500 points: Darcy flow: 18.4 ÷ 2.5 = 7.4, Poisson: 14.3 ÷ 4.5 = 3.2, Helmholtz: 23.1 ÷ 8.8 = 2.6

With complete input, the picture changes. All methods improve, and the operators most. DiffusionPDE still has the smallest error in eight of the ten tasks, often by a small margin, such as 2.0% against 2.1% [Huang et al. 2024, Table 4] for the material of the Darcy problem. The exception is the flow on a periodic square. For the evolution of a flow by the Navier–Stokes equations, an operator trained with the equation had an error of 1.1%, and DiffusionPDE 6.1% [Huang et al. 2024, Table 4].

**To remember.** The strength of generative models lies in incomplete input. When the input is complete, the advantage shrinks, and an operator can be more accurate.

### A second group

Yao et al. developed a competing method, FunDPS, and ran DiffusionPDE again with the official code and weights [Yao et al. 2025, Appendix I Reproducibility of DiffusionPDE]. They report that they could not reproduce the published numbers and were in contact with the authors about it (Yao et al. 2025). Of ten values, seven were worse and three better. For Darcy flow the repeated errors are about 2.5 times the published ones.

> **Calculation.** Repeated values divided by published ones, Darcy flow: Solution from the material: 6.07% ÷ 2.5% = 2.4; Material from the solution: 7.87% ÷ 3.2% = 2.5

**Figure 3.** Published and repeated errors differ, and with few sensors both are far below those of the operator. *Try:* go through the five equations and look for the values that became better in the repetition. *Simplified:* the repetition was made by a group with a competing method. Neither table gives a scatter between runs.

Which numbers are correct cannot be decided from the two papers. The second group had an interest in the result, as the first one had. The conclusion that survives both tables is the coarse one: with few sensors, operators trained on complete input have far larger errors than the generative model. After an improvement of the answers with the help of the equation, only one of 40 errors came near, and it belongs to the physics-informed network and not to an operator. A difference between 2.5% and 6% should not decide between two methods as long as two groups obtain both numbers for the same one. The first group also gives a standard deviation from its 1,000 test cases, 0.7 percentage points for the solution of the Darcy problem and 0.9 for the opposite direction [Huang et al. 2024, Table 6]. It describes the scatter within one evaluation. It does not show how much the average changes when the network is trained again or the program is run by others.

FunDPS itself reports smaller errors than the repeated DiffusionPDE in all ten tasks with 500 steps, and 15 s for a sample against 190 s [Yao et al. 2025, Section 4.2 Results, ‘Inference speed’] for the 2,000 steps of DiffusionPDE, both on one RTX 4090 graphics card. No solver was timed beside them in this comparison. One detail concerns the next section: for Darcy flow and the Poisson equation, FunDPS gave the equation the weight zero [Yao et al. 2025, Table 4]. In these four tasks, its samples were steered by the sensor values alone.

All ten tasks in both studies

Errors in per cent. “Forward” means from the material or the initial state to the solution, “inverse” the opposite direction. Published values: 2406.17763, Table 1. Repeated values and FunDPS with 500 steps: 2505.17004, Tables 13 and 1. The last column is the Fourier neural operator (FNO), as published by the first group.

| Equation                         | Direction | DiffusionPDE, published | repeated | FunDPS |   FNO |
|:---------------------------------|:----------|------------------------:|---------:|-------:|------:|
| Darcy flow                       | forward   |                     2.5 |     6.07 |   2.49 |  28.2 |
|                                  | inverse   |                     3.2 |     7.87 |   5.18 |  49.3 |
| Poisson                          | forward   |                     4.5 |     4.88 |   1.99 | 100.9 |
|                                  | inverse   |                    20.0 |    21.10 |  20.47 | 232.7 |
| Helmholtz                        | forward   |                     8.8 |    12.64 |   2.13 |  98.2 |
|                                  | inverse   |                    22.6 |    19.07 |  17.16 | 218.2 |
| Navier–Stokes, periodic square   | forward   |                     6.9 |     3.78 |   3.32 | 101.4 |
|                                  | inverse   |                    10.4 |     9.63 |   8.48 |  96.0 |
| Navier–Stokes, around a cylinder | forward   |                     3.9 |     9.69 |   4.90 |  82.8 |
|                                  | inverse   |                     2.7 |     4.18 |   4.08 |  69.6 |

For the inverse direction of Darcy flow the material has only two values, and the error is the share of wrongly assigned points. Yao et al. also call the equation term of DiffusionPDE for the Navier–Stokes problems invalid [Yao et al. 2025, Appendix E Detailed Dataset Description, ‘Navier-Stokes Equations’]. On the periodic square, the quantity that it sets to zero is zero for every field, so the term carries no information. They state the same fault for the flow around a cylinder [Yao et al. 2025, Appendix E Detailed Dataset Description, ‘Navier-Stokes Equations with Boundary Condition…]. There, however, the first group describes another condition, the conservation of mass, which a generated field can violate. Yao et al. kept the term for comparison. For the periodic square they expect little effect, as it has a small weight.

**To remember.** Inverse problems for the Poisson and Helmholtz equations keep errors near 20% in every version. With few sensors, none of them recovers these fields accurately.

### What the tables do not show

Three questions of a clinical user stay open. The first concerns noise. In the tables the sensor values are exact. In a separate test by the first group with an added noise of 15%, the error of DiffusionPDE for the solution of the Darcy problem was about 10% [Huang et al. 2024, Appendix K Robustness of DiffusionPDE], four times the 2.5% that the same authors report without noise.

The second concerns new kinds of cases. The test fields came from the same random generator as the training pairs. Huang et al. used 50,000 pairs for each equation [Huang et al. 2024, Section 4.2 Dataset Preparation and Training]. Yao et al. state the same number, but 14,000 for the flow around a cylinder [Yao et al. 2025, Appendix F Detailed Experiment Setup, ‘Datasets’]. The third concerns uncertainty. The tables give the error of the returned field. They do not count how often the spread of several samples contains the truth, and only this would answer the question of the introduction.

**To remember.** A small error on test cases of the training kind says nothing about the coverage, and nothing about a patient of another kind.

## 5. The equation during sampling

**In short.** The generated fields of a trained model obey physical laws only approximately. A correction can enforce a condition, such as a given initial state or a conserved total. In one study, a correction of the finished sample alone left the mean field nearly as wrong as before. One way of correcting during the sampling improved it in all tests. Another way, a strict projection at every step, made it worse for one equation and better for three. As long as several solutions fit the measurements, a satisfied equation does not prove that the field is the right one.

### A correct law and a wrong vessel

The training fields come from a solver, so they satisfy the equation. The model learns this only from the examples and reproduces it only roughly. It is natural to add the equation to the sampling. Two ways are common. In the first, the residual of the equation is treated like a further measurement, with a weight of its own, as in DiffusionPDE. In the second, a field is replaced by the nearest one that satisfies the condition exactly. This is called a projection. It is used for conditions that can be written down simply, such as a conserved total or a given initial state, and seldom for the entire differential equation.

The running example shows what neither can achieve. The upstream and the downstream vessel both obey the law of the tube and both have the measured pressure drop. If the patient has the one and the model returns the other, the residual is zero and the narrowing is in the wrong place. A satisfied equation removes fields that are impossible. It cannot decide between those that are possible.

**To remember.** The equation excludes impossible fields. If several remain, the information which of them belongs to the patient must come from measurements.

### Correction of the finished sample

It would be simplest to leave the sampling alone and to correct only its result. The average vessel of §1 shows the weakness of this idea. Its pressure drop is 32.9 instead of 48.9 Pa. If all radii are reduced by about 9%, to 3.62 mm in the wide parts and 2.90 mm in the two mild narrowings, measurement and law are satisfied exactly. The vessel still has two narrowings where the patient has one. The correction has removed the sign that something was wrong.

> **Calculation.** Average vessel, corrected to the measured pressure drop: The drop grows as 1 ÷ radius⁴, so every radius is multiplied by (32.9 ÷ 48.9)^¼ = 0.906; 4.0 mm becomes 3.62 mm, 3.2 mm becomes 2.90 mm

A published test agrees. Utkarsh et al. studied problems with exactly known conditions (Utkarsh et al. 2025). In the four tests below, the initial state and a conserved total amount were prescribed. The differential equation itself was not enforced as a whole. For Burgers’ equation, PCFM also received a discrete form of the conservation law over five steps [Utkarsh et al. 2025, Section 4.2 Nonlinear Hard Constraints, ‘4.2.2 Nonlinear Local Dynamics and Shock Constra…], so its small error there need not be due to the initial state and the total alone. The model had been trained without any condition [Utkarsh et al. 2025, Section 4 Experiments and Results] on solutions with many initial states. Without a correction nobody tells it which initial state is meant, so its mean field should be close to the average over all of them. The column “No correction” below shows this uninformed answer. Their method PCFM (physics-constrained flow matching) estimates the finished field at every step, corrects this estimate, and returns to the present noise level with it. In a control experiment the authors applied the correction only at the last step [Utkarsh et al. 2025, L.1 Effect of Intermediate Projections]. Both versions satisfy the conditions exactly, with one exception: for Burgers’ equation the conserved total was violated [Utkarsh et al. 2025, Table 6] after a correction at the end. They differ in the fields. A likely reason, which is our reading, is that a correction at the end inserts the initial state and adjusts the total, but otherwise leaves the uninformed answer at later times nearly unchanged.

The measure in the table is the MMSE, the squared difference between the mean of the generated fields and the mean of the reference solutions [Utkarsh et al. 2025, Appendix J Evaluation Metrics, ‘MMSE and SMSE’]. A second measure, the SMSE, compares the standard deviations in the same way. Both describe a set of samples. They do not measure the error for a single case, nor do they count coverage. For each problem, 512 generated samples, or 100 for the Navier–Stokes equations [Utkarsh et al. 2025, Appendix J Evaluation Metrics], were compared with as many reference solutions that share one prescribed condition, in the table below an initial state.

| Problem                | No correction |                 Finished sample only | During sampling (PCFM) |
|:-----------------------|--------------:|-------------------------------------:|-----------------------:|
| Heat equation          |          4.56 |  4.31 [Utkarsh et al. 2025, Table 6] |                  0.241 |
| Navier–Stokes          |          16.5 | 16.47 [Utkarsh et al. 2025, Table 6] |                   4.59 |
| Reaction and diffusion |          2.92 |                                 2.82 |                  0.026 |
| Burgers’ equation      |          13.7 |                                10.59 |                  0.052 |

All values are MMSE in units of 10⁻², from Tables 3 and 6 of the paper. The correction of the finished sample did not spoil the mean field. It left it almost as wrong as without any correction, except for Burgers’ equation, where it improved somewhat. The version that corrects during the sampling had a far smaller squared error, by a factor of 18 for the heat equation. The error itself is then about four times smaller. For the standard deviations the gain was smaller, and all tests are simulations by the authors of the method.

> **Calculation.** Error of the mean field, correction of the finished sample only: Heat: 4.31 ÷ 0.241 = 18 times the squared error of the correction during sampling, 4.2 times the error itself; Navier–Stokes: 16.47 ÷ 4.59 = 3.6 times, 1.9 times the error itself; Against no correction at all: heat 4.31 ÷ 4.56 = 0.95, Navier–Stokes 16.47 ÷ 16.5 = 1.00

**Figure 4.** A correction of the finished sample enforces the prescribed conditions, except for the conserved total of Burgers’ equation, and the mean field stays about as wrong as without a correction. The bars show the difference between the mean of the generated fields and that of the reference solutions, relative to no correction. *Try:* compare the four problems. *Simplified:* we show the square root of the published MMSE, so the bars are proportional to the error itself. One published study, by the authors of the method.

“Correct during sampling” is no complete advice either. The same study includes a method that projects the noisy field itself strictly at every step. It satisfied all conditions, too. For heat, reaction and diffusion, and the Navier–Stokes equations its mean field was better than without a correction, for heat clearly (0.45 against 4.56 [Utkarsh et al. 2025, Table 3]) and for Navier–Stokes less so (12.2 against 16.5). For Burgers’ equation with a given initial state it was much worse than without a correction [Utkarsh et al. 2025, Table 3], 153 against 13.7 in the units of the table. In a further test of the same equation, with a prescribed boundary value, it was also worse (11.8 against 4.86). The result thus depends on the problem. The authors suspect that strict projections restrict the path of the sampling too much [Utkarsh et al. 2025, Appendix H Sampling Setups for PCFM and Other Baselines, ‘PDM’].

The best method of the study was also tested with new cases. The model had been trained with a front in the middle of the domain, and in the test the front started near one of the two ends [Utkarsh et al. 2025, L.4 Evaluation on Generating Out-of-Distribution Samples]. The conditions were still satisfied exactly. The error of the mean field was about six times as large as for familiar cases. It remained below that of the other methods. The satisfied conditions thus gave no sign of the change that mattered.

> **Calculation.** Error of the mean field for a front outside the training range: 1.83 ÷ 0.052 = 35 times the squared error, 5.9 times the error itself

**To remember.** Whichever way of correction is chosen, the field itself has to be tested. A condition that is satisfied by construction no longer warns.

### A smaller equation error

A last comparison separates the two measures completely. Zhang et al. report for simulated Darcy flow the mean square of the residual, called *equation error* here, and the difference of the mean fields for several methods, which they compare with one of their own (Zhang et al. 2025a). Sampling steered by the equation, as in DiffusionPDE, had a smaller equation error than the same kind of model without it [Zhang et al. 2025a, Table 1], 1.07 against 1.59 in units of 10⁻⁴. Its mean field was about four times as far off [Zhang et al. 2025a, Table 1] in the squared measure, 0.419 against 0.108 in units of 10⁻². For Burgers’ equation, in the same table, both numbers became smaller. Which of the two happens cannot be read from the equation error.

Three properties of generated fields thus need three separate tests.

| Property                              | Tested in this section by                             | What the test leaves open                                                                                                       |
|:--------------------------------------|:------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------|
| The prescribed condition is satisfied | the violation of the condition, or the equation error | whether the field is right. A corrected sample can satisfy the condition exactly, with the mean field nearly as wrong as before |
| The mean field is right               | the MMSE                                              | whether the samples differ from one another by the right amount                                                                 |
| The spread is right                   | the SMSE, which compares the standard deviations      | how often an interval contains the truth. This has to be counted (§6)                                                           |

Three properties of a set of generated fields. A good result in one row does not imply a good one in another.

A clinical vessel adds a further difficulty. The equation is inserted with a shape, a viscosity, and conditions at the ends, and each of them may be wrong for the patient. An exact correction then enforces a wrong statement (see pn4 §5 in the series on physics-informed networks).

**To remember.** A small equation error is no measure of the field error. Both have to be reported, and the field error needs reference solutions or independent measurements.

## 6. Coverage of generated samples

**In short.** If a generative model is perfect, the patients resemble the training set, and the measurement error is known correctly, a 90% interval from samples contains the truth in 90% of the cases, on average over these patients. For other patients nothing ensures this. In our example, an interval of unchanged width contains the true radius of an average patient in 98% of the cases, and that of a patient 30% away in 25%. The width gives no warning here. A comparison of the measurement with the training set often does, but it misses a quarter of the cases at 30%, and in these the interval is wrong.

### The interval of a patient outside the training set

From many samples one can read an interval that holds the central 90% of them. The coverage is the share of cases in which such an interval contains the true value (see pn5 §3 in the series on physics-informed networks). For the test we choose a case in which everything can be calculated.

The unknown is now the radius $R$ of an artery without a narrowing. The assumptions are:

- The radii of the training set are normally distributed around 4 mm, with a standard deviation of 0.4 mm (10%).
- A measurement of the radius has a random, normally distributed error with a standard deviation of 0.4 mm, and this value is known.
- The generative model has learned the training set perfectly, and its samples follow the correct posterior. Nothing is approximated.

The posterior is then a normal distribution. Its mean is a weighted average of training mean and measurement. With equal standard deviations both have the weight one half. In general, with $s_0$ for the scatter of the training set and $s_m$ for the measurement error,

$$
\hat R = 4\ \text{mm} + w\,(y-4\ \text{mm}),\qquad w=\frac{s_0^2}{s_0^2+s_m^2},
$$

$$
s=\frac{s_0\,s_m}{\sqrt{s_0^2+s_m^2}}.
$$

The standard deviation $s$ of the samples is 0.283 mm, and the 90% interval extends 0.465 mm to each side, which is 11.6% of 4 mm. Here $y$ is the measured radius, which does not appear in the formula for $s$. The interval has the same width for every patient.

> **Calculation.** Estimate and interval for one patient: Weight of the measurement: 0.4² ÷ (0.4² + 0.4²) = 0.5; Standard deviation: 1 ÷ √(1 ÷ 0.4² + 1 ÷ 0.4²) = 0.283 mm; Half width of the 90% interval: 1.645 × 0.283 = 0.465 mm, or 11.6% of 4 mm

Now consider a patient with a radius of 5.2 mm, 30% above the average. Repeated measurements scatter around 5.2 mm, but the estimate lies halfway to the training mean, at 4.6 mm on average. The distance of 0.6 mm to the truth is larger than the half width of the interval. Only when the measurement happens to be too high does the interval reach the true radius, which occurs in 25% of the measurements.

> **Calculation.** Coverage for a radius of 5.2 mm: Average measurement 5.2 mm, average estimate 4.0 + 0.5 × 1.2 = 4.6 mm; Scatter of the estimate: 0.5 × 0.4 = 0.2 mm; The interval reaches 5.2 mm if the estimate is above 5.2 − 0.465 = 4.735 mm, 0.67 standard deviations above its average; Probability 25%

| True radius | Distance from the training mean | Half width of the interval | Coverage |
|:------------|:--------------------------------|:---------------------------|:---------|
| 4.0 mm      | 0%                              | 0.465 mm                   | 98%      |
| 4.4 mm      | 10%                             | 0.465 mm                   | 91%      |
| 4.8 mm      | 20%                             | 0.465 mm                   | 63%      |
| 5.2 mm      | 30%                             | 0.465 mm                   | 25%      |

The average patient is covered even better than promised. If patients are drawn from the training distribution, the average over all of them is exactly 90%. The promise of the interval is therefore kept, but it concerns the group and no single patient. A clinic that sees more patients at the edge receives less than 90%.

> **Calculation.** Coverage for the other radii, in the same way: 4.0 mm: average estimate 4.0 mm, coverage 98%; 4.4 mm: average estimate 4.2 mm, coverage 91%; 4.8 mm: average estimate 4.4 mm, coverage 63%

**Figure 5.** The interval has the same width for every patient, while the coverage falls with the distance from the training mean. Each row shows a typical interval for one true radius, which is marked by a diamond. *Try:* reduce the measurement error, then return and widen the training set, and observe which of the two changes helps the patient with 5.2 mm. *Simplified:* one unknown, normal distributions, a perfect generative model, and a correctly known measurement error.

The word coverage can thus refer to different things, and a report has to say which one is meant.

- **Over all patients like those of the training.** The interval contains the true radius in 90% of the cases, if the model is perfect.
- **For one true radius.** The share lies between 98 and 25% in the table.
- **For a new measurement of the same patient.** A further measurement has an error of its own, so the interval that contains it in 90% of the cases over all patients is wider. It is called the posterior predictive interval, and its half width is 0.81 mm instead of 0.465 mm. [Calculation: Interval for a new measurement of the same patient: Scatter of the samples and error of the new measurement together: √(0.283² + 0.4²) = 0.490 mm; Half width 1.645 × 0.490 = 0.81 mm, against 0.465 mm for the radius itself] §7 uses it for the test against measurements.

**To remember.** In this calculation the training set and the assumed error alone determine the width of the spread. The width is no evidence that this patient is covered.

### Other errors and other training sets

How much depends on the chosen numbers? The formula gives the answer for other cases.

> **Calculation.** Coverage for radii of 4.0, 4.4, 4.8, and 5.2 mm under other assumptions: Training scatter 0.4 mm, measurement error 0.2 mm: half width 0.29 mm, coverage 93%, 90%, 80%, 63%; Training scatter 0.4 mm, measurement error 0.8 mm: half width 0.59 mm, coverage 100%, 95%, 37%, 1%; Training scatter 0.8 mm, measurement error 0.4 mm: half width 0.59 mm, coverage 93%, 93%, 90%, 86%; No training set, only the measurement with an error of 0.4 mm: half width 1.645 × 0.4 = 0.66 mm, coverage 90% for every radius

| Scatter of the training set | Measurement error | Half width | 4.0 mm | 4.4 mm | 4.8 mm | 5.2 mm |
|:----------------------------|:------------------|:-----------|-------:|-------:|-------:|-------:|
| 0.4 mm                      | 0.4 mm            | 0.47 mm    |    98% |    91% |    63% |    25% |
| 0.4 mm                      | 0.2 mm            | 0.29 mm    |    93% |    90% |    80% |    63% |
| 0.4 mm                      | 0.8 mm            | 0.59 mm    |   100% |    95% |    37% |     1% |
| 0.8 mm                      | 0.4 mm            | 0.59 mm    |    93% |    93% |    90% |    86% |
| no training set             | 0.4 mm            | 0.66 mm    |    90% |    90% |    90% |    90% |

A better measurement takes weight from the training set. The interval becomes narrower and is nevertheless more often right for the unusual patient. A worse measurement gives a wider interval that almost never contains the radius of 5.2 mm. Between the second and the third row the interval doubles in width, and the coverage at the edge falls from 63% to 1%. A wide spread is therefore not cautious in itself.

In this table, a wider training set helps most. With a scatter of 0.8 mm the patient with 5.2 mm is no longer unusual. This patient is 1.5 standard deviations from the mean instead of three. The last row uses the measurement alone. It keeps 90% for everybody and pays with the widest interval. The training set makes the interval narrower, and the unusual patients bear the risk.

**To remember.** The coverage at the edge depends on the ratio of measurement error to training scatter, and on how many standard deviations of the training set the patient lies from its mean. More precise measurements and a wider training set help the unusual patient. The width alone does not show whether they were sufficient.

### Signs that do warn

The constant width is a property of normal distributions. With other training sets the width does react, though not necessarily in the right direction. Suppose that the training radii are spread evenly between 3 and 5 mm. For a measured radius of 4.0 mm the 90% interval has a width of 1.3 mm. For a measured radius of 5.2 mm, which lies beyond this range, it extends from 4.34 to 4.98 mm and is only 0.6 mm wide, because all samples crowd at the edge of the training set. A measured 5.2 mm is not a true 5.2 mm, so the interval can be right, for example for a true radius of 4.8 mm. If the true radius is 5.2 mm, however, it is certainly wrong, since the model cannot return such a radius, and yet it is narrower than the interval for a measurement of 4.0 mm.

> **Calculation.** Training radii spread evenly between 3 and 5 mm, measurement error 0.4 mm: Measured 4.0 mm: 90% interval from 3.36 to 4.64 mm, width 1.3 mm; Measured 5.2 mm: 4.34 to 4.98 mm, width 0.6 mm

A useful warning compares the measurement with what the training set predicts for it. In the main calculation, measured values should scatter by 0.566 mm around 4 mm, and 90% of them should lie between 3.07 and 4.93 mm. For the patient with a true radius of 5.2 mm, 75% of the measurements fall outside. For a true radius of 4.0 mm this happens in 2%. Over all patients like those of the training it happens in 10%, which are false alarms. The warning has gaps. At a true radius of 5.2 mm, a quarter of the measurements are not flagged. They happen to be too low, and in all of these cases the interval misses the true radius, because it reaches 5.2 mm only for a measurement above 5.47 mm.

> **Calculation.** Measurements that lie outside the central 90% of what the training set predicts: Predicted scatter of a measurement over all patients: √(0.4² + 0.4²) = 0.566 mm, limits 4.0 ± 1.645 × 0.566 = 3.07 and 4.93 mm; The measurements of one patient scatter by 0.4 mm around the true radius. Share outside: 2% at 4.0 mm, 9% at 4.4 mm, 37% at 4.8 mm, 75% at 5.2 mm; At 5.2 mm the interval reaches the true radius only for a measurement above 4 + (1.2 − 0.465) ÷ 0.5 = 5.47 mm; Instrument that reads 0.4 mm too low: 37% at 5.2 mm, 9% at 4.0 mm

The warning also needs a correct instrument. If it reads 0.4 mm too low, the share of 75% falls to 37%, and the average patient is flagged more often. If many values are measured, the limits have to be set for all of them together. With ten independent values, each tested singly with 10% false alarms, 65% of the ordinary patients would have at least one alarm. Finally, the measurement has to depend on the unusual property. A pressure drop could not warn of a narrowing in an unusual place (§3). The warning is nevertheless more than the spread offers.

> **Calculation.** Ten measured values, each with 10% false alarms: 1 − 0.9¹⁰ = 0.65

In a generative model the same test can be done with samples. One draws fields without the measurement, calculates what the instrument would show for each, and looks where the actual measurement lies. After the steering, one checks whether the samples still disagree with the measurement by more than its error.

**To remember.** Compare the measurement with samples drawn without it. A measurement in the outer range is a reason to distrust the spread. A measurement in the usual range is no proof that the spread is right.

### Scores for a set of samples

Two measures are common in weather research and increasingly used for flow fields. The *continuous ranked probability score* (CRPS) judges a set of samples $X$ against the true value $x^\ast$:

$$
\mathrm{CRPS} = \mathbb E\,\lvert X-x^\ast\rvert - \tfrac12\,\mathbb E\,\lvert X-X'\rvert .
$$

The first part is the average distance of the samples from the truth. The second part is half the average distance between two samples, drawn independently. Without it, the score would reward a set in which all samples are equal. Smaller is better, and for a single value the score is the ordinary absolute error. In the running example, let the pressure drop up to the middle be 38.5 Pa. The average answer of 24.5 Pa has a score of 14.0 Pa. The two samples 38.5 and 10.4 Pa have 7.0 Pa. The score has the unit of the quantity, and it is evaluated for each point of a field separately. It cannot see whether the values of one sample fit together. A quantity that joins several places, such as the pressure drop between two points or the flow through a cross-section, should therefore be calculated in every sample and scored as well.

> **Calculation.** Score of two forecasts for the pressure drop over the first 5 cm, true value 38.5 Pa: Average answer 24.5 Pa: error 14.0 Pa; Two samples, 38.5 and 10.4 Pa: average error (0 + 28.1) ÷ 2 = 14.0, minus half of the average distance between two draws, 28.1 ÷ 4 = 7.0; 14.0 − 7.0 = 7.0 Pa

The spread–skill ratio divides the standard deviation of the samples by the typical error of their mean, taken over many cases. If the truth behaves like one more sample, the ratio is about 1. A ratio below 1 means that the spread is too small. A ratio of 1 does not show that the samples are useful for the single patient: samples drawn from the training set without any measurement have a spread and an error of 0.4 mm in the main calculation, and thus also the ratio 1. The ratio is calculated over a group and shares the weakness of every average. In the main calculation the ratio over all patients is 1. For the patients with 4.0 mm it is 1.4, and for those with 5.2 mm it is 0.45.

> **Calculation.** Spread divided by the error of the estimate: Radius 4.0 mm: error only from the scatter, 0.2 mm, ratio 0.283 ÷ 0.2 = 1.4; Radius 5.2 mm: √(0.6² + 0.2²) = 0.63 mm, ratio 0.283 ÷ 0.63 = 0.45; Over all patients like those of the training: error 0.283 mm, ratio 1

**To remember.** A good average score is compatible with a bad coverage in a subgroup. Scores have to be reported by group, and the groups must include patients who are rare in the training set.

### Published ensembles

Weather forecasting has the best tests of coverage, because the weather that was forecast can be observed a few days later. In a test by its authors on the year 2019 [Price et al. 2024 (Nature), Baselines], GenCast, a diffusion model for the weather, had a better score than the leading classical ensemble in 97.2% of 1,320 comparisons [Price et al. 2024 (Nature), Ensemble skill], which are not independent of each other [Price et al. 2024 (Nature), Ensemble skill]. The comparison was not made with raw measurements. Each model was judged against its own reference [Price et al. 2024 (Nature), Baselines], a state of the atmosphere reconstructed from observations and a numerical model. For GenCast these were the ERA5 data (§3), and for the classical ensemble the starting states of another forecast of its weather centre. The authors do this for a fair comparison and call it established practice [Price et al. 2024 (Nature), Baselines]. The spread of GenCast was only slightly too small [Price et al. 2024 (Nature), Ensemble calibration]. The authors also built a set of forecasts from a network with a single answer, by changing its starting state at random. This set was consistently too certain [Price et al. 2024 (Nature), Ensemble calibration]. Some variation in the results is thus not enough.

The atmosphere offers what a clinic does not: one system, observed every day for decades, and a daily comparison with the weather that followed, as reconstructed from observations. For the flow in arteries no such record exists in the texts we hold.

Samples without a diffusion model

Samples can also be obtained by a change of the training. Diaconu et al. took networks that predict one flow field and trained them further with the CRPS as the loss, so that random numbers inside the network give different answers (Diaconu et al. 2026). The flows were simulated in two dimensions. The table shows, for one of their networks (Walrus), the comparison with the ordinary network and with four copies of it that were trained further separately (a deep ensemble). The four copies require four times the computing effort [Diaconu et al. 2026, E.3 Comparison to Probabilistic Baselines, ‘E.3.1 Comparison to Deep Ensembles’].

| Flow                                | Method                |  CRPS |                    Spread–skill ratio |
|:------------------------------------|:----------------------|------:|--------------------------------------:|
| Compressible flow (Euler equations) | one ordinary network  | 0.081 | 0.018 [Diaconu et al. 2026, Table 19] |
|                                     | deep ensemble         | 0.062 |                                 0.653 |
|                                     | trained with the CRPS | 0.038 |                                 0.908 |
| Convection (Rayleigh–Bénard)        | one ordinary network  | 0.086 |                                 0.164 |
|                                     | deep ensemble         | 0.051 |                                 0.829 |
|                                     | trained with the CRPS | 0.050 |                                 0.905 |

For the convection the simple ensemble was nearly as good. For the compressible flow it was clearly worse. The authors point out that a ratio of 1 is necessary and not sufficient [Diaconu et al. 2026, D.1 Metrics] for a perfect forecast. All tests were made on the authors’ own method and on flows of the training kind.

**To remember.** Several copies of an ordinary network are the simple rival for every generative model. The gain over them depends on the flow.

**To remember.** Well-tested spreads exist for the weather, where forecasts are compared every day with the weather reconstructed from observations. This experience does not transfer to patients without a similar test.

## 7. Flow in the heart and the aorta

**In short.** Generative models completed simulated velocity fields of the left heart from a strip that covered about 30% of the field. The training and the test used different heartbeats of the same simulated person. Coverage was not counted. Two further studies concern an aorta and canine hearts. None of the three shows what happens for flow in a new patient.

### Heartbeats of one simulated person

Guglietta et al. simulated the left side of the heart, with moving walls and valves, in the shape of a healthy man of 44 years [Guglietta et al. 2026, II.1 Fluid–structure–electrophysiology interaction (FSEI) simulations] obtained from computed tomography. The heart rate was 60 beats per minute. Two diffusion models of the same design, one for a region of the aorta and one for a region of the ventricle, learned the velocity in four parallel planes. The data consist of 50 heartbeats, 25 for training and 25 for the test [Guglietta et al. 2026, II.2 Database construction], with 100 instants per beat. One heartbeat required about 30 hours on two graphics cards [Guglietta et al. 2026, IV Conclusions, limitations and future perspectives], so the 50 beats took about 1,500 hours.

> **Calculation.** Computing time of the simulated heartbeats: 50 × 30 h = 1,500 h on two graphics cards, without the three discarded beats

Because the flow is partly turbulent, the beats differ, and the test fields are new to the model. But shape, heart rate, and valves are the same. In the terms of §6, the test cases are drawn from the same distribution as the training cases, so the study says nothing about a case outside it. The authors say this themselves: the ability to generate new flow states does not mean a transfer to other anatomies or conditions [Guglietta et al. 2026, III.1 Unconditional generation].

For the main experiment, a horizontal strip through the field was given, and the models filled in the remaining 70%. The finished models were steered by the strip (§3), without further training [Guglietta et al. 2026, III.2 Conditional generation]. The authors reconstructed one slice of the aorta and one of the ventricle [Guglietta et al. 2026, Appendix A Diffusion model (DM)], each 4,000 times. The large number describes the spread for two fields very precisely. It does not tell how often such a spread contains the truth, because for this many different fields would be needed.

**To remember.** The study tests new heartbeats of one person. Neither the number of test images nor the 4,000 samples replaces a second patient.

### What the spread shows

The samples reproduce the main structure of the flow. They differ most where the missing flow is complicated, for example in a jet, and little where it is calm. The spread is thus governed by the complexity of the missing flow rather than only by the distance from the strip [Guglietta et al. 2026, III.2 Conditional generation]. Within the training distribution this is a useful property, because it points to regions in which a further measurement would tell most.

The study includes a classical rival, Gaussian process regression. It is based on the mean and the covariance of the training fields. For this comparison a separate generative model was trained [Guglietta et al. 2026, III.3 GPR baseline] on a smaller region of the aorta. For one given observation it had the smaller mean error at both points examined. The classical method had the narrower distributions of the error, concentrated away from zero. For the smoother flow in the ventricle the two methods were more alike [Guglietta et al. 2026, III.3 GPR baseline], which the authors mention without showing the data. The authors conclude that a smaller spread need not mean a more accurate result [Guglietta et al. 2026, III.3 GPR baseline]. This is the finding of §6 in a simulated heart, even without a new patient.

The limits are stated openly in the paper. The given strip was exact, without the noise and the artefacts of a measurement [Guglietta et al. 2026, IV Conclusions, limitations and future perspectives]. Conservation of mass and the condition at the moving walls were not enforced. The spread has not been calibrated for clinical measurements [Guglietta et al. 2026, IV Conclusions, limitations and future perspectives].

**To remember.** The spread marks regions that the strip leaves open for this heart. Whether it has the right size, for this heart or another one, has not been counted.

### A narrowed aorta and canine hearts

Two further studies come from neighbouring problems. Xue et al. predict the pressure on the wall of a narrowed aorta, whose shape was taken from a patient (Xue et al. 2026). All values come from simulations with a lattice Boltzmann solver, and of 100 simulated heartbeats, 80 served for training, 10 for validation, and 10 for the test [Xue et al. 2026, II.3 Stenotic aortic flow]. A first network advances a coarse pressure map in time, and a diffusion model adds the fine detail. The combination followed the simulated pressure better than the first network alone, which the paper shows in graphs without a table of errors. For 40 s of flow it took 27.5 s on one graphics card, against 8.28 h of the solver on 128 [Xue et al. 2026, II.3 Stenotic aortic flow]. The main text does not name the type of the graphics cards on either side. The ratio of the times is about 1,100. The factor of 140,000 in the paper also counts the number of cards. The two results are not the same, however: the solver gives the entire three-dimensional flow, and the network only the pressure on the wall [Xue et al. 2026, II.3 Stenotic aortic flow] of the one aorta it was trained on. The time for the training simulations has to be added. The spread of the samples was not examined.

> **Calculation.** Two ways to count the saving of time: 8.28 h ÷ 27.5 s = 29,808 s ÷ 27.5 s = 1,084; Multiplied by the 128 graphics cards of the solver: 138,743

Jara and Meyers treat an electrical problem, the reconstruction of the voltage on the surface of the heart from the voltage on the body surface (Jara and Meyers 2026). Here a part of the data is measured. The voltages on the heart were recorded on isolated canine hearts [Jara and Meyers 2026, IV-A Dataset Description] in a tank shaped like a torso. The voltages on the body surface were calculated from them, and noise was added [Jara and Meyers 2026, IV-A Dataset Description]. The test used four hearts that were not in the training [Jara and Meyers 2026, IV-A Dataset Description], a stricter test than new beats of the same heart. The diffusion model reached a correlation of 0.78 with the measured voltages, a simple convolutional network 0.77 [Jara and Meyers 2026, Table in IV-B Results]. With 17 beats this difference is small. The mean squared error was 6% lower. Three hearts supplied the training data.

The samples of this model differed little. The authors suspect the cause in the calculated body surface voltages, which contained one noise level and one model of the torso [Jara and Meyers 2026, IV-B Results]. If they are right, this agrees with the main calculation in one point: the assumed measurement helps to determine the spread. In any case, a narrow spread does not show that a new heart is covered.

**To remember.** In the texts we hold, one generative model was compared with voltages measured on isolated canine hearts. No generated flow field was compared with measured blood flow, and in none of the three studies was coverage counted.

### A test for use in patients

What would be needed before a spread is shown to a physician? The following steps are our conclusion from the preceding sections.

1.  **New persons in the test.** Training and test must be separated by person, and the number of persons decides the weight of the result.

2.  **Independent measurements.** The generated field is compared with a measurement that did not steer it, for example the velocity in a second plane.

3.  **Realistic errors.** The steering receives measurements with the noise and the systematic errors of the instrument.

4.  **Coverage by group.** For the quantity that matters, one counts how often the 90% interval contains the independent measurement, separately for common and rare anatomies. This measurement has an error of its own. Even the perfect model of §6 would contain a measured value with an error of 0.4 mm in only 66% of the cases. [Calculation: A perfect model compared with a measured value: Scatter of the difference: √(0.283² + 0.4²) = 0.490 mm; Half width 0.465 ÷ 0.490 = 0.95 standard deviations, probability 66%; Widened half width 1.645 × 0.490 = 0.81 mm, probability 90%; Reference with an error of 0.1 mm, without widening: 88%] Two questions therefore have to be kept apart.

    - *Does the interval contain the true value?* This can be tested only with a reference that is much more accurate than the interval is wide.
    - *Does the model predict a new reading of the instrument?* For this, a reading with its error is simulated for each sample, and the interval is taken from these simulated readings. It is the posterior predictive interval of §6. If all distributions are normal and the errors independent, the variances simply add.

    The second test is fair for a good model, but it does not answer the first question, and it hides much of the failure of a bad model. For a true radius of 5.2 mm the interval contains the truth in 25% of the cases. With a reference error of 0.4 mm the interval for a new reading contains this reading in 68%, and with an error of 0.1 mm in 32%. The width is reported too, because a very wide interval contains almost everything. The groups must be large: with ten patients, a correct 90% interval contains the value in eight or fewer in a quarter of such tests.

    > **Calculation.** A true radius of 5.2 mm, tested with a measured reference: Average estimate 4.6 mm, scatter 0.2 mm, true coverage 25%; Reference error 0.4 mm: scatter of the difference √(0.2² + 0.4²) = 0.447 mm, widened half width 1.645 × √(0.283² + 0.4²) = 0.806 mm, contains the reference value in 68%; Reference error 0.1 mm: scatter of the difference √(0.2² + 0.1²) = 0.224 mm, widened half width 1.645 × √(0.283² + 0.1²) = 0.493 mm, contains the reference value in 32%

    > **Calculation.** Chance of a poor count for a correct interval: Ten patients, 90% each: probability of 8 or fewer = 1 − 0.9¹⁰ − 10 × 0.1 × 0.9⁹ = 26%

5.  **Simple rivals.** Gaussian process regression, several copies of an ordinary network, and an inversion with a solver receive the same data.

6.  **A rule for refusal.** It is fixed in advance when a measurement lies too far outside the training set for an answer to be given.

These steps concern the spread. The remaining entries of a complete report, from the inputs to the cost, are listed in the evaluation sheet in Lecture 1 §7.

If the coverage falls short, the intervals can be widened with the help of a calibration set (see pn5 §7 in the series on physics-informed networks). This again assumes that later patients resemble those of the calibration.

**To remember.** A spread can be trusted for the kind of patients, measurements, and quantities for which its coverage has been counted in enough cases, against an accurate reference, and found adequate.

## 8. Summary

**In short.** Samples avoid the average of contradictory cases and show several explanations of a measurement. Between cases that fit the measurement equally well, they repeat the proportions of the training set, apart from the error of the steering. Whether their spread contains the truth must be counted, in the group of patients for whom the model will be used.

- **Average.** With two possible vessels, the best average answer is a third vessel with a pressure drop of 32.9 instead of 48.9 Pa. The wanted quantity should be calculated in every sample and averaged afterwards, unless the values form separate groups (§1).
- **Sampling.** A diffusion model removes noise in small steps. The starting noise decides which of the possible fields appears (§2).
- **Steering.** A measurement can steer a finished model without new training. The rule is approximate, and between cases that fit the measurement equally well the training set decides (§3).
- **Accuracy.** With few sensors, generative models were far better than operators trained on complete input. Two groups obtained different numbers for the same model (§4).
- **Equation.** In one study, a correction of the finished sample enforced the given initial state and, in three of four tests, the conserved total, and left the mean field nearly as wrong as before. One way of correcting during the sampling reduced the error in all tests, whereas a strict projection at every step increased it for one equation. A small equation error is no measure of the field error (§5).
- **Coverage.** In the calculated example, intervals of the same width contain the truth in 98% of the cases for an average patient and in 25% for a patient 30% away from the training mean. The disagreement between the measurement and the training set gives a better warning than the width, but it misses some of these patients (§6).
- **Heart.** The main study shows new heartbeats of one simulated person. We hold no test of a generated flow field against measured blood flow (§7).

**To remember.** A generative model answers the question “what would be plausible among my training cases?” The question “what is true for this patient?” needs measurements and a test with patients of the same kind.

## 9. Open questions

- **How does the spread behave for a new anatomy?** The study of the left heart could be repeated with several simulated persons, of whom one is left out each time. This requires no measurement in patients, but it requires many simulations of 30 hours each.
- **How large is the error of the steering for flow fields?** For a problem with a known posterior, the samples could be compared with it. The published tests of §4 compare with one true field and do not separate the error of the steering from that of the learned prior.
- **Can the disagreement with the training set serve as an alarm?** §6 shows it for one number. For a velocity field one would have to decide which properties are compared. A narrowing in an unusual place may not appear in any of them.
- **When is a learned prior better than a chosen one?** For a few unknown numbers, a chosen prior and a solver are transparent and sufficient. For an entire turbulent field, nobody can write down a prior. We hold no study that locates the boundary for blood vessels.
- **Do constraints improve the coverage?** The tests of §5 measure means and standard deviations. Whether intervals contain the truth more often after a correction was not counted.

## 10. Check yourself

**One question.** A generative model receives a measurement, and all its samples show a narrowing at the same place. What do you ask before you believe it?

Answer

Whether the agreement comes from the measurement or from the training set. Draw samples without the measurement and compare the shares, not only the most frequent place. If nearly all of these samples already show the narrowing at this place, the agreement says little about the patient. If the share rises from 60% to more than 99%, the measurement can have said much, although the most frequent place is the same. This is so if it fits the first place much better than the others. Check this fit directly, because approximate steering can raise the share of the more frequent place even if the measurement fits both equally well (§3). Ask also whether the training set contains narrowings at other places at all.

> **Calculation.** A measurement that favours one of two places: Shares before: 60% and 40%. The measurement is 100 times as probable with the first place as with the second; After: 60 × 100 ÷ (60 × 100 + 40) = 99.3%

**Explain**

1.  A colleague sees a predicted vessel with two mild narrowings. The training set contains only vessels with a single severe one. How can this happen although the network was trained well?
2.  A network is trained to return the pressure gradient, and another to return the radius. Both give the best average answer. Why may their results contradict the law of the tube?
3.  Each step of the sampling moves towards an average. Why is the finished sample no average?

**Estimate**

4.  The narrowing in the running example is reduced to a radius of 2.0 mm instead of 2.4 mm. How large is the pressure drop, and what is the pressure drop of the average vessel?
5.  The measurement error of §6 is 0.2 mm instead of 0.4 mm. How often does the 90% interval contain a true radius of 4.8 mm? Calculate the weight, the width, and the scatter of the estimate.
6.  A model gives a spread of 0.3 mm. The error of its mean is 0.2 mm for common patients and 0.9 mm for rare ones. What is the spread–skill ratio in both groups, and what does it mean?

**Diagnose**

7.  A generated velocity field satisfies the conservation of mass to the last digit, and it agrees with the measured plane. A measurement in a second plane deviates by 40%. Which explanations are possible?
8.  A team reports that 4,000 samples for one patient deviate by only 2% from each other, and concludes that the error is about 2%. What is missing?
9.  A measured radius lies far outside the values that the training set predicts, and the interval of the samples is particularly narrow. How do the two observations fit together?
10. A paper states an error of 3% with 3% of the points known, and errors of 100% for all rival methods. Which questions do you ask?

**Decide**

11. The mean velocity in the aorta is wanted, and the training set covers the patients of the clinic well. Do you need a generative model?

12. Three unknown resistances of a vessel model are to be determined from a noisy pressure curve, and the solver takes 0.1 s. A generative model is offered. What do you compare it with?

13. A company offers a generated flow field with an uncertainty map for children with a narrowed aorta. The training set consists of simulated adults. What do you require before the map is used?

14. The training set of the running example now also contains vessels with the narrowing in the middle, between 4 and 6 cm, as many as of the other two kinds. The flow is known, and the total pressure drop of 48.9 Pa is the same for all three. You may add one sensor, 3, 5, 6, or 8 cm from the inlet, which measures the pressure drop up to its place with an error of 2 Pa (standard deviation). Which place do you choose, which ambiguity does the sensor remove, and which one remains? What would a reading of 24.5 Pa mean for a model whose training set contained no vessel with the narrowing in the middle? And if the sensor steers the model, which measurement is left to test the result?

**Research**

15. The denoiser returns the average vessel with 32.9 Pa at high noise. Explain why the steering rule sees an error although all candidates fit the measurement, and name the quantity that it should have averaged instead.

Answers

1.  The input fits an upstream and a downstream narrowing. The smallest squared error is reached by the average of both, and this average has two mild narrowings. Good training leads to it and does not prevent it (§1).
2.  The law is not linear: the pressure gradient rises more and more steeply as the radius falls. The average of the pressure gradients is larger than the gradient that belongs to the average radius, in the example 910 against 510 Pa/m (§1).
3.  The average is taken over the fields that are compatible with the present noisy field. As the noise falls, fewer candidates remain, and in the end there is one (§2).
4.  The pressure drop is 83.6 Pa, that of the average vessel 38.9 Pa, less than half. [Calculation: Narrowing to 2.0 mm: Gradient there: 209 × (4 ÷ 2)⁴ = 3,342 Pa/m, drop 0.08 × 209 + 0.02 × 3,342 = 83.6 Pa; Average vessel, 4 cm with 3.0 mm: 209 × (4 ÷ 3)⁴ = 660 Pa/m, drop 0.06 × 209 + 0.04 × 660 = 38.9 Pa; 38.9 ÷ 83.6 = 0.47] A more severe narrowing makes the average worse.
5.  The weight of the measurement is 0.8, the half width 0.29 mm, and the scatter of the estimate 0.16 mm. The coverage is about 80%, against 63% with the larger error. [Calculation: Coverage for 4.8 mm with a measurement error of 0.2 mm: Weight of the measurement 0.16 ÷ (0.16 + 0.04) = 0.8, standard deviation 0.179 mm, half width 0.294 mm; Average estimate 4 + 0.8 × 0.8 = 4.64 mm, scatter 0.8 × 0.2 = 0.16 mm; The interval reaches 4.8 mm if the estimate is above 4.506 mm, 0.84 standard deviations below its average, probability 80%; The estimate also has to lie below 4.8 + 0.294 = 5.094 mm, which fails in 0.2%] The interval is narrower and yet more often right.
6.  The ratios are 1.5 and 0.33. For common patients the spread is larger than necessary, for rare ones it is far too small. A value for all patients together would lie between them (§6).
7.  Conservation of mass is only one of the equations, so the field may violate the balance of forces. If it satisfies this as well, it can still be another possible flow. The shape, the inflow, or the training set may not fit the patient. The measurement may be wrong, too. The equation error distinguishes none of these cases (§5).
8.  The spread shows the agreement of the samples with each other. A comparison with the truth is missing, for many patients and not for one. The number of samples only makes the spread itself more precise (§6, §7).
9.  Both can have the same cause. All samples crowd at the edge of the training set, because the model has no cases beyond it. The narrow interval is a result of the unusual measurement and no sign of certainty. Whether it is wrong depends on the true radius: it may lie inside, if the measurement was too high, or outside, where the model cannot reach it (§6).
10. Were the rivals trained on complete input? Is a classical reconstruction among them? Do the sensors have noise? Do the test cases come from the same generator as the training cases? Has another group repeated the result (§4)?
11. Probably not. If one best value is enough, a network with a single answer has the smallest expected squared error. The mean velocity depends linearly on the field, so it can also be read from an average field. If an interval is needed, a calibrated interval around this answer is a simple alternative (§1, §6).
12. Compare it with Bayesian inversion by the solver itself. For three unknowns and 0.1 s for each solution, tens of thousands of trials take about an hour or a few. The prior is written down, and the equation is solved in every trial (§3).
13. A test with children that were not in the training, with measurements that did not steer the model, and with a count of the coverage for the quantity of interest, which turns out adequate. These measurements should be much more accurate than the stated interval is wide. If they are not, the interval is widened by their error, and the test then overlooks part of the failures. Before that, compare the children’s measurements with samples drawn without them. Adult simulations alone make it likely that the map is too optimistic at the edge (§6, §7).
14. The place at 5 cm. The three vessels lose 38.5, 24.5, and 10.4 Pa up to there, and the differences of 14 Pa are seven times the error of the sensor. [Calculation: Pressure drop from the inlet to the sensor, narrowing upstream, in the middle, and downstream: Sensor at 3 cm: 6.3, 6.3, 6.3 Pa; Sensor at 5 cm: 38.5, 24.5, 10.4 Pa; Sensor at 6 cm: 40.6, 40.6, 12.5 Pa; Sensor at 8 cm: 44.8, 44.8, 30.7 Pa; At 5 cm neighbours differ by 14.0 Pa. A middle vessel is taken for one of the others if the reading is wrong by more than half of this, 7.0 Pa: 0.05% of the readings with an error of 2 Pa, 16% with 5 Pa; Vessel with two mild narrowings from §5: half of its 48.9 Pa are lost in each half, 24.5 Pa] At 3 cm all three agree, and at 6 and 8 cm the upstream and the middle narrowing agree, because both lie completely before the sensor. The sensor thus removes the ambiguity of the place among these three vessels. With an error of 5 Pa, a middle narrowing would already be taken for one of the others in 16% of the readings. The shape remains ambiguous: the vessel with two mild narrowings from §5, corrected to 48.9 Pa, also loses 24.5 Pa up to 5 cm. An image or another sensor would have to exclude it. A model without the middle vessel can return only 38.5 or 10.4 Pa, and both disagree with the reading by 14 Pa. This disagreement shows that its training set lacks a vessel like that of the patient. The total pressure drop alone gave no such sign (§3, §6). Once the sensor and the total pressure drop steer the model, agreement with them is no test any more, although a disagreement that remains is still a warning. The test needs a third measurement that was kept apart, for example an image of the radius, which would also separate one narrowing from two mild ones (§7).
15. The rule uses the likelihood of the average field, $p(y\mid \mathbb E[x_0])$. Correct would be the average of the likelihoods of the candidates, $\mathbb E[p(y\mid x_0)]$. Both averages are taken over the clean fields that are possible for the present noisy field. The rule sees an error because $H$ is not linear: the pressure drop of the average vessel then differs from the average of the pressure drops. In which direction depends on the curvature of $H$. Here the pressure drop rises more and more steeply as the radius falls, so the average vessel has a smaller pressure drop than the two candidates, which both fit the measurement (§3).

## 11. Limits of the evidence

**In short.** All blood flow fields in this lecture are simulated. Most numbers were measured by the authors of the method. The coverage of 98% and 25% is our own calculation for one unknown number with a perfect model, and no network was trained for it.

Four limits apply to the conclusions.

- **The main calculation is an ideal case.** It has one unknown, normal distributions, and an exact posterior. It shows that the spread can fail even when nothing is approximated. The coverage of a trained model has to be counted separately, because its own errors come in addition.
- **The published studies measured no coverage.** For the heart, the aorta, and the test problems of §4 we know errors and spreads. How often an interval contained the truth was not reported there.
- **The conclusion on new patients is an analogy.** It rests on the calculation, on the weather model that returned to its training climate, and on the narrow spread for the canine hearts, whose cause is only suspected. We hold no direct test with a new anatomy in a flow.
- **Several sources are preprints.** The study of the left heart, the study of the aorta, and that of the canine hearts were read in this form. The papers were collected up to December 2026 and not by a systematic search.

**To remember.** The warning about the spread rests on a calculation and on indirect observations. A direct test with new patients would be the most valuable addition.

Table of evidence

| Result                                        | Source                  | Kind of evidence                                      | New cases in the test                          | Coverage counted         |
|:----------------------------------------------|:------------------------|:------------------------------------------------------|:-----------------------------------------------|:-------------------------|
| Two vessels and their average                 | this lecture            | calculation, made-up vessels                          | not applicable                                 | not applicable           |
| Coverage for unusual patients                 | this lecture            | calculation, one unknown                              | patients 0 to 30% away                         | yes, calculated          |
| One model of the atmosphere for several tasks | Aich et al. 2026 (WIND) | past weather, reconstructed from observations         | later dates                                    | spread against error     |
| Solver or learned relation as $H$         | Yao et al. 2025         | simulation, two dimensions                            | same generator                                 | no                       |
| Few sensors                                   | Huang et al. 2024       | simulation, two dimensions                            | 1,000, same generator                          | no                       |
| Repetition of it                              | Yao et al. 2025         | simulation, competing group                           | same problems                                  | no                       |
| Correction at the end or during sampling      | Utkarsh et al. 2025     | simulation, own method                                | same family, and one test with a shifted front | no                       |
| Equation error and field error                | Zhang et al. 2025a      | simulation, own method                                | same generator                                 | no                       |
| Weather ensembles                             | Price et al. 2024       | past weather, own method                              | a later year                                   | yes, by ranks and spread |
| Training with the CRPS                        | Diaconu et al. 2026     | simulation, own method                                | same flows                                     | spread against error     |
| Left heart                                    | Guglietta et al. 2026   | simulation, own method                                | new beats of one person                        | no                       |
| Narrowed aorta                                | Xue et al. 2026         | simulation, own method                                | later beats of one aorta                       | no                       |
| Canine hearts                                 | Jara and Meyers 2026    | measured on the heart, calculated on the body surface | four new hearts, 17 beats                      | no                       |

**To remember.** Three studies compare the spread with the error over many cases, and none of them concerns blood flow. Only one study in the table tests new hearts.

## Further reading

- Guglietta et al. (2026): the main study, clear about its limits, with a classical rival (Guglietta et al. 2026).
- Karras et al. (2022): the clearest description of the sampling and of its choices (Karras et al. 2022).
- Chung et al. (2022): the steering by measurements, with the approximation in the third section (Chung et al. 2022).
- Yao et al. (2025): the repetition of a published result, and the comparison with a solver in the appendix (Yao et al. 2025).
- Utkarsh et al. (2025): corrections during the sampling, with the control experiment in the appendix (Utkarsh et al. 2025).
- Price et al. (2024): how the spread of a forecast is tested thoroughly (Price et al. 2024 (Nature)).
- The lecture pn5 of the series on physics-informed networks for coverage and calibration, and the background module M4 §2 for posteriors, and M4 §8, §9, and §10 for their calculation.

## References

- Aich et al. 2026. WIND: Weather Inverse Diffusion for Zero-Shot Atmospheric Modeling. https://publications.pik-potsdam.de/pubman/item/item_34907_1/component/file_34908/Aich_2026_2602.03924v2.pdf
- Chung et al. 2022. Diffusion Posterior Sampling for General Noisy Inverse Problems. https://arxiv.org/abs/2209.14687
- Diaconu et al. 2026. Probabilistic Retrofitting of Learned Simulators. https://arxiv.org/abs/2603.01949
- Efron 2011. Tweedie’s Formula and Selection Bias. https://pmc.ncbi.nlm.nih.gov/articles/PMC3325056/
- Guglietta et al. 2026. Augmentation of cardiovascular flow measurements with generative diffusion models. https://arxiv.org/abs/2611.27917
- Huang et al. 2024. DiffusionPDE: Generative PDE-Solving Under Partial Observation. https://arxiv.org/abs/2406.17763
- Jara and Meyers 2026. Geometry-Free Conditional Diffusion Modeling for Solving the Inverse Electrocardiography Problem. https://arxiv.org/abs/2601.18615
- Karras et al. 2022. Elucidating the Design Space of Diffusion-Based Generative Models. https://arxiv.org/abs/2206.00364
- Lipman et al. 2022. Flow Matching for Generative Modeling. https://arxiv.org/abs/2210.02747
- Price et al. 2024 (Nature). Probabilistic weather forecasting with machine learning. https://www.nature.com/articles/s41586-024-08252-9
- Utkarsh et al. 2025. Physics-Constrained Flow Matching: Sampling Generative Models with Hard Constraints. https://arxiv.org/abs/2506.04171
- Xue et al. 2026. Uni-Flow: a unified autoregressive-diffusion model for complex multiscale flows. https://arxiv.org/abs/2602.15592
- Yao et al. 2025. Guided Diffusion Sampling on Function Spaces with Applications to PDEs. https://arxiv.org/abs/2505.17004
- Zhang et al. 2025a. Physics-Informed Distillation of Diffusion Models for PDE-Constrained Generation. https://arxiv.org/abs/2505.22391
