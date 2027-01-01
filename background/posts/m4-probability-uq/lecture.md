# Probability and uncertainty

Source: https://xserban.github.io/folia/background/posts/m4-probability-uq/ · Version 0.12 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Daxberger et al. 2021, Section 2 The Laplace Approximation in Deep Learning], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how imperfect measurements turn into knowledge about a quantity that was not measured, how certain this knowledge is, and how a statement of certainty can be tested. It follows one short record of a falling blood pressure through all sections. The reader needs the mean, the standard deviation, and simple derivatives. No other lecture is needed beforehand.*

## Introduction

After each heartbeat, the valve at the outlet of the heart closes, and the pressure in the large arteries falls until the next beat. The arteries were stretched while the heart pumped, and now they press their blood out through the small vessels. How fast the pressure falls says something about the person: if the small vessels offer the same resistance, stiff arteries, which hold little extra blood, empty quickly, and elastic ones empty slowly.

Nobody can read the speed of this fall directly. A sensor delivers a list of pressures, each a little wrong. From the list one calculates a number, and the number is a little wrong too. This lecture is about the distance between the two: what a list of imperfect measurements says about a quantity that was not measured, how certain the answer is, and how one finds out whether a stated certainty can be trusted.

**Running example.** A sensor in an artery records the pressure for 0.55 s after the valve has closed, 100 times a second. This gives 56 values in mmHg, the usual unit of blood pressure. We count the pressure from the level toward which it falls, and take this level as known. Theory for a simple elastic artery predicts the curve

$$
P(t) = P_0\, e^{-t/\tau}.
$$

The starting pressure $P_0$ and the *decay time* $\tau$ are unknown. After one decay time, 37% of the starting pressure is left. Our record starts at 90.6 mmHg and ends at 65.6 mmHg, and neighbouring values jump up and down by about 2 mmHg. The best curve has $\tau = 1.64$ s.

The record is made up. We drew it on a computer with $P_0 = 90$ mmHg, $\tau = 1.60$ s, and random errors with a standard deviation of 2.06 mmHg. This is an advantage: here the true answer is known, and every statement of certainty can be compared with it. The record is not a typical draw. We chose it among 20,000, because the whole record gives an ordinary fit and its first tenth of a second an unusual one. Section 11 says how often this happens.

The best curve misses the true decay time by 0.04 s. With a real patient, nobody would know this. A report could say “1.64 s”, or “1.64 s, give or take 0.10 s”, or “between 1.54 and 1.74 s with 90% certainty”. These sentences sound alike and promise different things. A trained network that prints an error bar next to its prediction makes the same kind of promise, and the same questions apply to it.

**Outline.** The background collects what is needed about chance: spread, the normal curve, and dependence. Sections 1 to 3 go from the data to the decay time and to its error bar. Section 4 shows how the same error bar fails if the noise persists from one sample to the next. Section 5 says what an interval promises and how one counts whether the promise is kept. Section 6 presents conformal prediction, which reaches a promised rate of success without a correct model, under one condition on the cases. Section 7 separates noise, missing knowledge, and a wrong model. Sections 8 to 10 treat the calculations needed when no formula is available: random walks, simpler stand-ins, and weighted samples. Section 11 asks whether the data determine an unknown at all. Section 12 reads the error bars of networks with these tools.

**To remember.** An estimate without a statement of its certainty is incomplete, and a statement of certainty is itself a claim that can be tested.

## Background: chance, spread, and dependence

**In short.** A distribution says how probable the possible values of a quantity are. Its standard deviation measures the spread. Independent errors of the same finite spread partly cancel in a mean, so the spread of a mean of $N$ values is smaller by the factor $\sqrt N$. Errors that resemble each other cancel less, and a shared error does not cancel at all.

### Probability and distribution

In this lecture, probability is used in two ways. The first describes repetition: if the sensor were started again and again under the same conditions, its error would be larger than 3.4 mmHg, upward or downward, in one of ten samples. The second describes knowledge: after seeing the record, we hold it to be 90% probable that the decay time lies in a certain range, although the decay time of this person does not vary. Both obey the same rules of calculation. They answer different questions, and the difference returns in Section 5.

A distribution says how probability is spread over the possible values. For a quantity that can take any value, the probability of a single exact value is zero, and one works with a density: a curve whose area over a range is the probability of this range. A density is not a probability. It carries a unit, here “per mmHg”, and it can be larger than one.

Two numbers summarise a distribution. The *mean* is its centre of gravity. The variance is the mean squared distance from the mean, and its square root is the standard deviation, the typical distance. We call the standard deviation of an *estimate*, over imagined repetitions of the whole measurement, its standard error.

### The normal curve

Many errors are sums of numerous small, independent contributions. Such sums tend toward one bell-shaped distribution, the *normal curve* (also called Gaussian). This is the central limit theorem. It holds well for the middle of a sum of many similar parts. It says little about rare, extreme errors, and one dominating contribution spoils it.

For the normal curve, 68% of the values lie within one standard deviation of the mean, 90% within 1.645, and 95% within 1.96. In our calculations, $\Phi(z)$ is the share of the values below the mean plus $z$ standard deviations. We use 90% in this lecture, as the lectures on uncertainty in other series do. For the sensor, with a standard deviation $\sigma = 2.06$ mmHg, 90% of the errors are smaller than 3.4 mmHg.

> **Calculation.** 90% of the errors of the sensor: 1.645 × 2.06 mmHg = 3.4 mmHg

### Adding errors

If two errors are independent, knowing one says nothing about the other. Then their variances add: the sum has the variance $\sigma_1^2 + \sigma_2^2$. Errors of 3 and 4 mmHg together give 5 mmHg and not 7, because they often point in opposite directions.

The same rule explains why averaging helps. The sum of $N$ independent errors has the variance $N\sigma^2$. Dividing by $N$ gives the mean, with the standard deviation $\sigma/\sqrt N$. The mean of our 56 independent errors has a standard deviation of 0.28 mmHg. Four times as many samples halve the spread, and a hundred times as many gain one decimal place.

> **Calculation.** Spread of the mean of 56 independent errors: 2.06 / √56 = 0.28 mmHg

### Dependence

Two quantities that tend to be high together have a positive covariance: the mean product of their distances from their means. Divided by both standard deviations it becomes the correlation $\rho$, a number between −1 and 1. The variance of a sum is, in general,

$$
\mathrm{Var}[x_1 + x_2] = \sigma_1^2 + \sigma_2^2 + 2\rho\,\sigma_1\sigma_2 .
$$

With $\rho = 1$, errors of 3 and 4 mmHg add to 7 mmHg. With $\rho = -1$, they leave 1 mmHg. Correlation describes only the part of a relation that follows a straight line: two quantities can have correlation zero and still depend on each other.

In a mean of many samples, a dependence between neighbours has large effects. An offset of the sensor that stays for the whole record is an error with correlation 1 between all samples, and the mean of 56 samples contains all of it. Between the two extremes lies noise that persists for a while, a slow drift or the breathing of the patient. Section 4 works this out.

### Conditional probability

The probability of an event usually changes once something else is known. We write $p(A \mid B)$ for the probability of $A$ given $B$. The order matters. Of 100 stiff arteries, 90 may show a fast fall of the pressure. This does not mean that 90 of 100 fast falls come from stiff arteries. If 10 of 100 people have stiff arteries, and 20 of the 90 others show a fast fall for other reasons, then 1,000 people contain 90 fast falls from stiff arteries and 200 from others, and only 31% of the fast falls come from stiff ones (invented numbers). Going from $p(\text{data} \mid \text{cause})$ to $p(\text{cause} \mid \text{data})$ needs the frequency of the cause beforehand. This is Bayes’ rule, and Section 2 uses it for the decay time.

> **Calculation.** Fast falls that come from stiff arteries: of 1,000 people, 100 have stiff arteries, and 90 of them a fast fall; of the 900 others, 20 in 90 have one: 200; 90 / (90 + 200) = 31%

**To remember.** Averaging removes independent errors at the rate $1/\sqrt N$. It does not remove what the errors have in common.

## 1. From data to an unknown quantity

**In short.** The likelihood says how probable the measured data would be for each candidate value of the unknown. If the errors are independent, bell-shaped, and equally large, the candidate with the highest likelihood is the one with the smallest sum of squared distances. Nearby candidates explain the data almost as well, and this is where uncertainty comes from.

### Candidates and their likelihood

We cannot calculate the decay time from the 56 pressures by solving an equation: no curve of the family $P_0 e^{-t/\tau}$ passes through all points. Instead, we ask of each candidate pair $(P_0, \tau)$ how well it explains the record.

Take one sample. At 0.28 s the sensor shows 74.6 mmHg. The candidate $P_0 = 90$ mmHg, $\tau = 1.60$ s predicts 75.6 mmHg. If this candidate were true, the sensor would have erred by −1.0 mmHg, half a standard deviation, which happens all the time. The candidate $\tau = 1.20$ s with the same start predicts 71.3 mmHg, and the sensor would have erred by 3.3 mmHg, which is rarer. The normal curve turns each error into a probability density. If the errors are independent, the densities of all 56 samples are multiplied. The product, read as a function of the candidate while the data stay fixed, is the likelihood $L(P_0, \tau)$.

> **Calculation.** One sample and two candidates: 90 × e^(−0.28/1.60) = 75.6 mmHg, distance −1.0 mmHg; 90 × e^(−0.28/1.20) = 71.3 mmHg, distance 3.3 mmHg

The likelihood is not a probability of the candidate. It says how probable the data are if the candidate is true, and by the last part of the background this is a different thing.

### Least squares

Products of many small numbers are awkward, so one takes the logarithm. The density of one error $e$ is proportional to $e^{-e^2/2\sigma^2}$, and its logarithm is $-e^2/2\sigma^2$ plus a constant. For the whole record,

$$
\log L(P_0,\tau) = -\tfrac12\, M(P_0,\tau) + \text{constant}, \qquad M = \sum_{i=1}^{56} \frac{\bigl(y_i - P_0 e^{-t_i/\tau}\bigr)^2}{\sigma^2}.
$$

We call $M$ the *misfit*. The distances $y_i - P_0 e^{-t_i/\tau}$ are the *fit residuals*: data minus fitted curve. The highest likelihood belongs to the smallest misfit, so the best candidate, the *maximum likelihood* estimate, is found by least squares. The squares do not come from convenience alone. They follow from the assumption of normal errors.

The derivation used four conditions, and each can fail:

- **Independent.** With dependent errors, the densities cannot simply be multiplied (Section 4).
- **Equally large.** If the standard deviation differs between samples, each square is divided by its own $\sigma_i^2$, and a good sample counts more than a poor one. This holds for known $\sigma_i$. If they depend on the candidate, for example as a fixed percentage of the predicted pressure, the factor in front of the normal curve changes too, and the smallest misfit is no longer the highest likelihood.
- **Bell-shaped.** If large errors are more frequent than the normal curve allows, a single outlier pulls the least-squares curve. For errors with the density proportional to $e^{-|e|/b}$, the same argument leads to the sum of the absolute distances, which reacts less to outliers.
- **The right curve.** The argument compares members of one family of curves. It does not say that the family contains the truth (Section 5).

**To remember.** Least squares gives the candidate under which the data are most probable, if the errors are independent, normal, and equally large.

### The valley

For our record, the smallest misfit is 53.1, at $P_0 = 89.7$ mmHg and $\tau = 1.64$ s. If the curve is right and the noise level is known, 56 samples with two fitted numbers should give a misfit near 54, with a standard deviation of about 10, so nothing looks wrong. The true pair, 90 mmHg and 1.60 s, has a misfit of 53.7. It explains the data almost as well as the best pair. For $\tau = 2.0$ s, even the best starting pressure leaves a misfit of 76.5, which is 23 more and makes the data about 120,000 times less probable.

> **Calculation.** Misfit of three candidates: best pair (89.7 mmHg, 1.64 s): 53.1; true pair (90 mmHg, 1.60 s): 53.7; decay time 2.0 s with its best start of 87.3 mmHg: 76.5; the likelihoods of the first and the last differ by the factor e^((76.5 − 53.1)/2), about 120,000

Figure 1 shows the misfit for all pairs. The good candidates form a long, slanted valley. A higher start with a faster fall produces nearly the same pressures as a lower start with a slower fall, at least within the recorded half second. The data fix the combination well and each number alone less well.

**Figure 1.** **A whole valley of candidates explains the record almost equally well.** Left: the record and one candidate curve. Right: the misfit for pairs of starting pressure and decay time, with the candidate (ring), the best pair (cross), and the truth (dot). The dark region holds the pairs whose misfit exceeds the smallest one by less than 4.6, a 90% region for two unknowns. *Try:* lower the starting pressure to 89 mmHg and find the decay time that brings the curve back into the region. *Simplified:* invented data with a known noise level.

### When the noise level is unknown

Often nobody knows $\sigma$. The fit residuals give an estimate: the sum of their squares, divided by the number of samples minus the number of fitted unknowns. Here this is $\sqrt{225/54} = 2.04$ mmHg, close to the true 2.06. The division by 54 instead of 56 corrects for the freedom of the curve, which has bent toward the data. With few samples the estimate itself is uncertain, and intervals have to be wider on average than with a known $\sigma$. The *t-distribution* describes this case.

> **Calculation.** Noise level from the fit: sum of the squared fit residuals: 225 mmHg²; √(225 / (56 − 2)) = 2.04 mmHg

The estimate inherits the conditions. If the curve is wrong in shape, its error enters the residuals and is counted as noise. If the noise is a slow drift, the curve follows it, and the residuals look too small.

**To remember.** The result of a measurement is not one best candidate. It is the whole set of candidates that explain the data nearly as well.

## 2. What was known before

**In short.** Bayes’ rule multiplies the likelihood by the prior, which says what was held probable before the data. The result is the posterior. If the data are much more precise than the prior, the prior hardly matters. If they are much less precise, it decides the answer. A penalty added to a loss function acts like a prior.

### Bayes’ rule

The likelihood ranks candidates by the data alone. Usually more is known. Decay times of 0.1 s or 20 s do not occur in people, and other patients have been measured before. The prior distribution $p(\theta)$ expresses such knowledge as a distribution of the unknown $\theta$. Bayes’ rule combines both:

$$
p(\theta \mid \text{data}) = \frac{p(\text{data} \mid \theta)\; p(\theta)}{p(\text{data})}.
$$

The left side is the posterior distribution: how probable each value is after the data. The denominator does not depend on $\theta$. It only scales the area under the curve to one. In words, the posterior is the likelihood times the prior, rescaled.

### Two sources, one weighted mean

For one unknown with a normal prior and a normally distributed measurement, the product is again a normal curve, and the rule becomes simple. Each source gets a weight, the reciprocal of its variance. The weights add, and the posterior mean is the weighted mean.

Suppose that earlier examinations of similar people gave decay times of 1.3 s on average, with a standard deviation of 0.2 s (invented). Our record alone says 1.64 s with a standard deviation of 0.06 s, as Section 3 will show. The record is about three times as precise and therefore has eleven times the weight. The combination gives 1.61 s, with a standard deviation of 0.058 s. The exact calculation with the curved valley gives 1.62 s and 0.056 s.

> **Calculation.** Weighted mean of data and prior: weights 1/0.061² = 271 and 1/0.2² = 25, ratio 11; (271 × 1.643 + 25 × 1.3) / 296 = 1.61 s; 1 / √296 = 0.058 s

> **Calculation.** Posterior of the whole record with the prior 1.3 ± 0.2 s, flat in the starting pressure, on a grid: mean 1.62 s, standard deviation 0.056 s

Now suppose that the sensor had failed after 0.1 s. Here our record is the unusual one that the introduction announced: its first 11 samples fit best with 3.3 s, far from the truth, and many other values fit almost as well. With the same prior, the posterior has its mean at 1.46 s and its central 90% between 1.19 and 1.74 s. This looks like a good measurement. A second analyst, who admits a prior standard deviation of 0.8 s, gets 2.1 s, with 90% between 1.4 and 3.0 s. The data are the same. Most of the first answer came from the prior. Most other short records show the same with a smaller difference. In 2,000 further simulated ones, the means of the two analysts lay 0.37 s apart in the median, against 0.67 s here.

> **Calculation.** Short record, two priors, calculated on a grid: prior 1.3 ± 0.2 s: mean 1.46 s, central 90% from 1.19 to 1.74 s; prior 1.3 ± 0.8 s, positive values only: mean 2.12 s, central 90% from 1.39 to 3.04 s; best fit without a prior: 3.3 s

> **Calculation.** Distance between the means under the two priors: our record: 2.12 − 1.46 s = 0.67 s (from unrounded values); 2,000 other short records: median 0.37 s, smaller than 0.67 s in 92% of them

**Figure 2.** **With a long record the data decide, with a short one the prior does.** Curves for the decay time: prior, likelihood, and posterior, each scaled to the same height. *Try:* choose the first 0.1 s and widen the prior, then do the same with the whole record. *Simplified:* for each decay time, the starting pressure has been averaged over all its values, without prior knowledge about it.

This suggests a check that costs little: repeat the analysis with a different reasonable prior. If the answer moves, the report has to say so. A stable answer does not prove that the prior or the model is right. Nor does it prove that the data decided: without any data, the priors 1.3 ± 0.2 s and 1.3 ± 0.4 s also give the same mean. One therefore compares the posterior with the prior as well. If it is hardly narrower and has hardly moved, the data have said little.

A “neutral” prior that says nothing does not exist in general. A prior that is flat in the decay time $\tau$ is not flat in the rate $1/\tau$. With the short record, a flat prior over all positive decay times does not even give a posterior. A constant pressure, the limit of an infinite decay time, still explains the 11 samples fairly well. The product of likelihood and prior then does not fall to zero, its area is infinite, and the result depends on where the analyst cuts the range off. Strictly, this is true for the whole record too. There, a constant pressure is so improbable that no sensible cut changes the answer.

**To remember.** The weight of data and prior depends on their precision. If a reasonable change of the prior clearly moves the answer, the data have not decided the question. If it does not, look also whether the posterior is much narrower than the prior.

### A penalty is a prior

Training a network or solving an inverse problem (**M9**) often means minimising a misfit plus a penalty. Taking the logarithm of Bayes’ rule shows what this does. With a normal prior of mean $m$ and standard deviation $s$,

$$
-2\log p(\theta \mid \text{data}) = M(\theta) + \frac{(\theta - m)^2}{s^2} + \text{constant}.
$$

The most probable value a posteriori (the MAP estimate) minimises the misfit plus a squared distance from $m$. This is the Tikhonov penalty of inverse problems and, for $m = 0$, the usual weight decay of networks. Daxberger and colleagues use the correspondence in this direction: because weight decay is so common, they assume a normal prior with mean zero for the weights [Daxberger et al. 2021, Section 2 The Laplace Approximation in Deep Learning].

If the misfit is written without the division by $\sigma^2$, the weight of the penalty is $\lambda = \sigma^2/s^2$. In this reading, a strong penalty states that the noise is large or that the unknown is known well beforehand. The reading helps to choose $\lambda$, if $\sigma$ and $s$ are known. It also has a limit. The minimum is a single point of the posterior, and a fit with a penalty gives no error bar by itself. A penalty chosen only to make training stable need not describe anybody’s knowledge.

The weighted mean, derived by completing the square

For a prior $\mathcal N(m, s^2)$ and a measurement $y$ with the standard deviation $u$, minus twice the logarithm of the posterior is, up to a constant,

$$
\frac{(y-\theta)^2}{u^2} + \frac{(\theta-m)^2}{s^2} = \theta^2\left(\frac1{u^2}+\frac1{s^2}\right) - 2\theta\left(\frac{y}{u^2}+\frac{m}{s^2}\right) + \dots
$$

A parabola in $\theta$ belongs to a normal curve. Its variance $v$ is the reciprocal of the factor of $\theta^2$, and its centre follows from the factor of $-2\theta$:

$$
\frac1v = \frac1{u^2} + \frac1{s^2}, \qquad \text{mean} = v\left(\frac{y}{u^2}+\frac{m}{s^2}\right).
$$

The posterior is always narrower than both sources in this case, even if they contradict each other. If $y$ and $m$ lie many standard deviations apart, the formula still reports a narrow curve between them, where neither source expects the value. Such a conflict is a reason to doubt one of the assumptions.

## 3. The spread of an estimate

**In short.** A sharp valley in the misfit means a precise estimate, a flat one an uncertain estimate. The curvature at the bottom gives the standard error, and correlated unknowns make each other less certain. The delta method carries a spread through a formula by its slope. Both are approximations for small spreads, and the curvature gives the right error only if the noise is described rightly.

### Curvature

Near its lowest point, a smooth valley looks like a parabola. For one unknown with a misfit of curvature $2F$,

$$
M(\theta) \approx M_{\min} + F\,(\theta - \hat\theta)^2, \qquad \text{standard error} \approx \frac{1}{\sqrt F}.
$$

At a distance of one standard error the misfit has risen by 1, at 1.645 standard errors by 2.7. For data with normal errors, $F$ has a simple form. Let $h_i$ be the *sensitivity* of sample $i$: the change of its predicted pressure, divided by the small change of the unknown that causes it. At 0.28 s, for example, the sensitivity to the decay time is 8.3 mmHg per second, so a decay time longer by 0.1 s raises the predicted pressure by about 0.8 mmHg. Then $F = \sum_i h_i^2/\sigma^2$. Each sample contributes according to how strongly the unknown acts on it, compared with the noise. $F$ is the Fisher information of this problem.

If the starting pressure were known, the decay time would have a standard error of 0.032 s. But the start is unknown too. Then $F$ is a table of 2 × 2 numbers, a matrix, and its inverse contains the variances and the covariance of both estimates. The standard error of the decay time rises to 0.058 s, and that of the start is 0.59 mmHg. The two errors have a correlation of −0.84: whoever estimates the start too low tends to estimate the decay time too high. This is the slanted valley of Figure 1.

> **Calculation.** Standard errors from the sensitivities, at the true values: decay time alone: 0.032 s; both unknown, from the inverse of the 2 × 2 matrix: 0.058 s and 0.59 mmHg, correlation −0.84; ratio 0.032 / 0.058 = √(1 − 0.84²) = 0.55

We checked the approximation by drawing 20,000 new records from the true curve and fitting each of them. The decay times had a standard deviation of 0.058 s, and 90% of them lay between 1.51 and 1.70 s.

> **Calculation.** 20,000 refits of records from the true curve: standard deviation of the decay times: 0.058 s; middle 90%: 1.51 to 1.70 s; correlation with the starting pressures: −0.84

In practice the true values are unknown, and one calculates the curvature at the best fit. For our record this gives 0.061 s instead of 0.058 s. The 90% interval is $1.64 \pm 1.645 \times 0.061$, from 1.54 to 1.74 s.

> **Calculation.** 90% interval from the curvature at the best fit: 1.643 ± 1.645 × 0.061 s: 1.54 to 1.74 s

Used for a posterior, the same step is called the Laplace approximation: one finds the highest point, measures the curvature there (the prior adds its own), and replaces the posterior by a normal curve. For a trained network, this can be done afterwards, without a new training [Daxberger et al. 2021, Section 2 The Laplace Approximation in Deep Learning]. It sees one peak only.

**To remember.** The standard error comes from the curvature of the misfit, if the curve and the noise are described rightly. An error bar for one unknown has to leave the other unknowns free, otherwise it is too narrow whenever the errors of the estimates are correlated.

### Through a formula

The decay time is rarely the final goal. For a simple elastic artery it is the product of the resistance $R_a$ of the small vessels and the compliance $C_a$, which says how much blood the artery takes up per mmHg: $\tau = R_a C_a$. If the mean flow has been measured separately, $R_a$ is known, and $C_a = \tau/R_a$. The uncertainty of $C_a$ then follows from those of $\tau$ and $R_a$.

A small error $\Delta\tau$ changes a smooth function $g(\tau)$ by the slope times $\Delta\tau$. The spread is therefore multiplied by the slope:

$$
\text{standard error of } g \approx |g'(\hat\tau)| \times \text{standard error of } \hat\tau .
$$

This is the delta method. With several independent inputs, the contributions add as squares. For products and quotients, the relative errors add in this way.

The decay time has a relative standard error of 3.7%. Suppose the resistance is 1.00 mmHg·s/mL with a relative standard error of 5%. The compliance is then 1.64 mL/mmHg, with a relative standard error of $\sqrt{3.7^2 + 5^2} = 6.2\%$. Even a perfect pressure sensor would leave 5%, the contribution of the resistance.

> **Calculation.** Compliance from decay time and resistance: relative standard errors 0.061/1.64 = 3.7% and 5%; √(3.7² + 5²) = 6.2%, or 0.10 mL/mmHg

For the fitted curve at a given time, both unknowns contribute and their correlation counts. At 0.28 s, in the middle of the record, the curve has a standard error of 0.28 mmHg, and at its start 0.59 mmHg. A single sample is uncertain by 2.06 mmHg. The fit knows the curve much better than any sample, if the curve has the right form.

> **Calculation.** Standard error of the fitted curve: at 0 s: 0.59 mmHg; at 0.28 s: 0.28 mmHg; at 0.55 s: 0.50 mmHg

### Where the approximation ends

Both steps replace a curve by its tangent or its parabola. They need an estimate precise enough that the function hardly bends within its spread.

With the first 0.1 s only, the formula gives a standard error of 0.58 s. In 20,000 such short records, the middle 90% of the estimates reached from 1.0 to 3.8 s: 0.6 s below the truth and 2.2 s above it. A symmetric “± 0.95 s” describes neither side.

> **Calculation.** Short records of 11 samples: standard error from the curvature at the true values: 0.58 s, and 1.645 times this is 0.95 s; middle 90% of 20,000 simulated estimates: 1.0 to 3.8 s (fits with a falling curve)

One remedy is to work with a quantity in which the spread is more even, here the rate $1/\tau$. Another is to follow the misfit itself instead of its parabola (Section 11), or to draw samples (Section 8).

For many independent data from a right model, the approximation improves. Under regularity conditions, the spread of the estimate approaches a normal curve whose width follows from the Fisher information. The error of using this normal curve is negligible only if there are enough data [Ly et al. 2017, B.1 Asymptotic normality of the MLE for vector-valued parameters]. How many are enough depends on the process that produced the data, and this is what one does not know. Simulated records, as above, give an answer for one assumed truth.

#### General definition and a bound (research level)

For a model with density $p(y\mid\theta)$, the *score* is the gradient of $\log p(y \mid \theta)$ with respect to $\theta$. The Fisher information matrix is its covariance over data drawn from the model, $F = \mathrm E\bigl[\nabla\log p\,\nabla\log p^{\mathsf T}\bigr]$. Under conditions that allow differentiation and integration to be exchanged, it equals the expected negative second derivative, $F = -\mathrm E\bigl[\nabla^2\log p\bigr]$. For the model $y = f(\theta) + e$ with normal errors of covariance $\Sigma_e$, both give $F = J^{\mathsf T}\Sigma_e^{-1}J$, with the matrix $J$ of the sensitivities.

The Cramér-Rao bound states that the covariance of an estimate without systematic error cannot be smaller than $F^{-1}$. It concerns unbiased estimates only. An estimate that uses a prior accepts a bias and can have a smaller mean squared error.

Near the best fit of the linearised model, $\hat\theta - \theta \approx (J^{\mathsf T}J)^{-1}J^{\mathsf T}e$ for equal, independent errors. Each estimate is a weighted sum of the errors, $\hat\tau - \tau \approx \sum_i w_i e_i$. The weights $w_i$ depend on the sampling times and the curve, not on the errors. Section 4 uses this form.

The second derivative measured at the best fit (the *observed* information) and its expectation agree for the linear model with known noise. In general they differ, and for networks the second-derivative matrix can have negative directions, which is why positive approximations such as the Gauss-Newton matrix $J^{\mathsf T}J/\sigma^2$ are used.

## 4. Noise that persists

**In short.** If an error lasts for several samples, these samples do not count as independent pieces of information. The estimate then usually lands further from the truth, and the usual formula gives an error bar that is too small to show this. Once the samples lie closer together than the noise lasts, faster sampling hardly helps against this noise, because it repeats the same errors. New records with fresh noise help, or a model of the noise.

### The same noise level, a different record

The least-squares formula assumed independent errors. Many real disturbances last longer than the distance between two samples: a slow drift of the sensor, a movement of the catheter, the influence of breathing.

A simple description is a correlation that fades with the time between two samples, $\rho(\Delta t) = e^{-|\Delta t|/t_c}$, where $t_c$ is the correlation time. Each single error still has a standard deviation of 2.06 mmHg. With $t_c = 0.05$ s, neighbouring samples at 100 Hz have a correlation of 0.82. An error above zero tends to stay above zero for several samples.

> **Calculation.** Correlation of neighbouring samples: e^(−0.01/0.05) = 0.82

**Figure 3.** **Noise of equal size can look alike in a single sample and act differently on the result.** Left: the errors of one record, with the chosen correlation time. Right: the share of 90% intervals for the decay time that contain the truth, if the formula for independent errors is used. *Try:* move the correlation time from its smallest value to 0.05 s, and watch how long the errors stay on one side. Then move it to the largest value, where the error hardly changes during the record. *Simplified:* the share is calculated with the linear approximation, and the correlation fades exponentially. In one short record, slow noise can look smaller than it is.

### The worth of a sample

Take the mean of $N$ errors first. Its variance is the sum of all covariances divided by $N^2$:

$$
\mathrm{Var}[\bar e] = \frac{\sigma^2}{N^2}\sum_{i,j}\rho_{ij} = \frac{\sigma^2}{N_{\text{eff}}}, \qquad N_{\text{eff}} = \frac{N^2}{\sum_{i,j}\rho_{ij}} .
$$

The effective sample size $N_{\text{eff}}$ is the number of independent samples that would give the mean the same spread. For a record of length $T$ that is much longer than $t_c$, and densely sampled, it is about $T/(2t_c)$. The sampling rate does not appear. In our record with $t_c = 0.05$ s, the 56 samples are worth about 6 for the mean.

> **Calculation.** Worth of 56 samples with a correlation time of 0.05 s: sum of all 56 × 56 correlations: 512; 56² / 512 = 6.1; rough rule for long records: 0.55 / (2 × 0.05) = 5.5

An error of sample $i$ shifts the fitted decay time by about $w_i$ times its size. The weights $w_i$ follow from the sampling times and the curve, and the sum over all pairs has to be formed with them: $\mathrm{Var}[\hat\tau] \approx \sigma^2\sum_{i,j} w_i w_j \rho_{ij}$. The standard error grows from 0.058 to 0.16 s, by a factor of 2.7. The formula for independent errors knows nothing of this and still reports 0.058 s. In 20,000 simulated records, the 90% intervals built with it contained the true decay time in 46% of the cases.

> **Calculation.** Persistent noise and the decay time: standard error with the correlations: 0.157 s (linear), 0.164 s in 20,000 simulated records; 0.157 / 0.058 = 2.7; share of 90% intervals with the truth: 46% in the simulation, 45% by the linear approximation

Faster sampling makes this worse. At 1,000 samples a second, the same formula reports 0.019 s, and the true standard error stays at 0.16 s. By the linear approximation, only 15% of the intervals would then contain the truth. The lecture **pn5** (section 3) states 16% for this case, from a count in 4,000 simulated records, whose standard error is 0.6 percentage points.

> **Calculation.** 1,000 samples a second, same persistence: reported standard error 0.019 s, true one 0.16 s; 2 Φ(1.645 × 0.0187 / 0.1604) − 1 = 15%

> **Calculation.** Standard error of a count in 4,000 records: √(0.16 × 0.84 / 4,000) = 0.6 percentage points

The mechanism holds for other instruments and for images. Neighbouring pixels, grid points of a simulation, or several beats of one patient share errors. Whoever counts them as independent cases gets a small standard error for a large number of copies. How much is lost depends on what is estimated. Noise that is the same in two samples cancels in their *difference*, so some estimates even gain from it. This can happen to our decay time as well, at the right end of Figure 3. If the error stayed the same for the whole record, the standard error would be 0.043 s, and the usual bar would be too wide.

> **Calculation.** Error that is constant over the record: 2.06 mmHg × sum of the weights of the 56 samples = 0.043 s, against 0.058 s for independent errors; 2 Φ(1.645 × 0.0576 / 0.0433) − 1 = 97% of the intervals contain the truth

**To remember.** Against positively correlated noise that lasts longer than the distance between two samples, still more samples in the same time help little, for a mean or a slowly varying curve. The usual formula still reports a gain.

### Signs and remedies

Fit residuals give a hint. For independent errors, neighbouring residuals have a correlation near zero, in our record 0.01. Long runs on one side of the curve suggest noise that persists, or a curve of the wrong form. Residuals alone do not tell which. For noise that persists for 0.05 s the hint is clear: in simulated records the correlation mostly lies between 0.50 and 0.84, against −0.25 and 0.18 for independent errors (**pn5**, section 3). It is weaker if only a part of the noise persists. And if the noise changes very slowly, the curve follows it, and this part is missing in the residuals.

> **Calculation.** Correlation of neighbouring fit residuals in our record: 0.01

What helps depends on the case:

- **More independent records.** The noise of another beat or another day is a fresh draw, if its cause does not last that long. The spread of the estimates from several records shows the real standard error without any formula for the noise.
- **A model of the noise.** If the correlation $\rho_{ij}$ is known, the misfit uses the inverse of the full covariance matrix instead of $1/\sigma^2$. The error bar then becomes honest, and the estimate can improve. The correlation time has to be known or estimated, which is difficult if the record is not much longer than it.
- **Resampling in blocks.** The bootstrap, which **M8** explains in Section 6, has to draw whole blocks of neighbouring residuals, or whole records. Drawing single residuals destroys the correlation and repeats the error.

Persistent noise hardly shifts the estimate to one side: in our simulation, least squares still gave 1.62 s on average. A single estimate is nevertheless worse, since its standard error is 0.16 s and not 0.058 s. It misses the truth by more than 0.1 s in about 53% of the records, against 8% for independent noise. The usual bar hides this loss.

> **Calculation.** Misses of more than 0.1 s, normal approximation: 2 × (1 − Φ(0.1 / 0.160)) = 53%; 2 × (1 − Φ(0.1 / 0.058)) = 8%

## 5. Intervals and their coverage

**In short.** An interval is a promise about a stated target: a parameter, a new measurement, or a whole curve. Its coverage is the share of cases in which the promise is kept. One checks it by counting over many cases with known truth, and the count itself has an error. Coverage is an average, and an interval with the right coverage can still be useless or wrong for some cases.

### Four kinds of interval

“Between 1.54 and 1.74 s with 90% certainty” can mean different things.

| Interval               | Question it answers                                     | What is counted                                  |
|:-----------------------|:--------------------------------------------------------|:-------------------------------------------------|
| Confidence interval    | Where does the fixed unknown value lie?                 | repeated measurements of the same truth          |
| Credible interval      | Where does the unknown value lie, given prior and data? | cases whose truths are drawn from the prior      |
| Prediction interval    | Where will the next measurement lie?                    | new measurements                                 |
| Band for a whole curve | Does the curve lie inside everywhere?                   | whole curves, with one miss counted as a failure |

For confidence intervals, Morey and colleagues stress whose property the 90% is: it belongs to the procedure, which is random, while the interval in the report is fixed [Morey et al. 2016, Definition 1 (Confidence interval)]. The true value lies in it or does not. Whoever wants a probability for this one interval needs a prior, and then speaks of a credible interval.

In our example the two nearly coincide. For many independent data, a smooth model with one peak, and a prior without a strong opinion, they often do. With the short record of Section 2 they do not.

The third kind is often confused with the first. At 0.28 s, the fitted curve has a 90% interval of ± 0.46 mmHg. A new sample at this time carries the noise of the sensor as well, and its interval has to be ± 3.4 mmHg. In our 20,000 simulated records, the interval for the curve contained the true curve in 90% of the cases, and a new sample in only 18%. Neither number is a fault. They answer two questions.

> **Calculation.** Curve and new sample at 0.28 s: curve: ± 1.645 × 0.279 = ± 0.46 mmHg; new sample: ± 1.645 × √(0.279² + 2.06²) = ± 3.4 mmHg; in 20,000 records, the first held the curve in 90% and a new sample in 18%, the second held a new sample in 90%

### Coverage, and how to count it

The coverage of a procedure is the share of cases in which its intervals contain their target. If it agrees with the stated level, the procedure is called *calibrated*. (**M8** uses the same word for a stated risk that agrees with the observed frequency.) Coverage cannot be seen in one interval. It needs many cases in which the truth is known or becomes known later.

If such cases are missing, a computer can supply them. One chooses a truth, draws data with a noise model, calculates the interval, and repeats this many times.

**Figure 4.** **A 90% interval misses in about one of ten cases if its assumptions hold, and can miss far more often if they fail.** Forty simulated records from the same true curve, each with its interval for the decay time. The vertical line is the truth. *Try:* let the analyst take the noise for half as large as it is, or let the noise persist for 0.05 s. *Simplified:* only forty records for each kind of noise, so the shares differ from those of a long run. The case with the noise taken too small uses the records of the first case.

With the right noise level, 90% of the intervals in the long simulation contained the truth. An analyst who takes the noise for 1.0 mmHg instead of 2.06 reaches 57%. The fitted curve is the same in both cases, only the bar is shorter. Here the misfit of Section 1 would show that something is wrong, the noise level or the curve: for our record, calculated with 1.0 mmHg, it is 225 instead of about 54. A wrong assumption can also err on the other side: with 4.12 mmHg, twice the true value, the intervals are twice as long as needed and contain the truth in 99.9% of the cases.

> **Calculation.** Noise taken as 1.0 mmHg: 20,000 simulated records: 57% of the intervals contain the truth, 90% with the right level; linear approximation: 2 Φ(1.645 × 1.0/2.06) − 1 = 58%

> **Calculation.** Noise taken as 4.12 mmHg: 2 Φ(1.645 × 2) − 1 = 99.9%

A simulation tests the procedure under the assumptions of the simulation. If the same wrong model produces the data and the interval, the coverage looks perfect. For a real test, the cases have to come from outside.

### The count has an error too

Suppose a method is tested on 20 patients, and 18 of 20 intervals contain the truth. This does not show that its coverage is 90%.

The number of hits varies by chance, so the share needs an interval of its own. The usual formula, share plus or minus 1.645 standard errors, gives 79 to 101% here, and a coverage above 100% cannot exist. The Wilson interval avoids this. It asks of each candidate coverage whether the observed count would be unusual for it, and keeps those for which it would not be. For 18 of 20 it gives 74 to 97%. The test is compatible with a good method and with a poor one.

> **Calculation.** 18 hits of 20, 90% intervals: usual formula: 0.90 ± 1.645 × √(0.9 × 0.1/20) gives 79% to 101%; Wilson: 74% to 97%

More cases narrow the interval. For 180 hits of 200, the same share, it is 86 to 93%.

How many cases are enough depends on the difference that matters. Suppose that a test should tell a coverage of 85% from one of 90%. Of the methods that do cover 90%, it may wrongly reject 5%. Of those that cover only 85%, it may overlook 20%. This needs roughly 250 independent cases. Several beats of the same patient are not independent cases.

> **Calculation.** Cases needed to tell a coverage of 90% from 85%: one-sided test at 5%, missed in one of five studies: factors 1.645 and 0.84; ((1.645 × √(0.9 × 0.1) + 0.84 × √(0.85 × 0.15)) / 0.05)² = 252

The Wilson interval, derived

Let $k$ of $n$ independent intervals contain their target, and let $\hat p = k/n$. If the true coverage is $p$, then $\hat p$ has the standard deviation $\sqrt{p(1-p)/n}$ and is approximately normal. The candidate $p$ is kept if

$$
(\hat p - p)^2 \le z^2\,\frac{p(1-p)}{n}, \qquad z = 1.645 \text{ for } 90\%.
$$

This is a quadratic inequality in $p$, and its two roots are the ends:

$$
\frac{\hat p + \dfrac{z^2}{2n} \pm z\sqrt{\dfrac{\hat p(1-\hat p)}{n} + \dfrac{z^2}{4n^2}}}{1 + \dfrac{z^2}{n}} .
$$

The usual formula puts $\hat p$ instead of $p$ into the standard deviation. This is the only difference. It matters near 0 and 1, where the standard deviation changes quickly with $p$. Both use the normal curve for a count, so neither holds its level exactly, and the real coverage jumps up and down with $n$ and $p$.

An example shows the size of the difference. For a true coverage of 95% and 20 cases, the usual 90% interval contains the truth in only 63% of such tests, the Wilson interval in 92%. For 20 hits of 20, the usual formula even gives an interval of zero length.

> **Calculation.** How often the interval of a count contains a true coverage of 95%, n = 20: usual formula: 63%; Wilson: 92%; summed over all counts from 0 to 20 with their binomial probabilities

**To remember.** Coverage is a frequency over cases. To judge a method by it, one needs the number of independent cases, the interval of the count, and the width of the intervals, since very wide ones always reach a high coverage.

### Average coverage hides the details

A band around the fitted curve that holds 90% at each single time does not hold the whole curve in 90% of the cases. In the simulation, the whole true curve stayed inside the band in 75%. The errors at different times are strongly correlated here, because only two numbers are fitted. A band with independent chances at many times would do far worse. Widening the band by the factor $2.146/1.645 = 1.30$ raised the share to 91%.

> **Calculation.** Band at single times and for the whole curve, 20,000 records, 56 times: true curve inside at 0.28 s: 90%; inside at all 56 times: 75%; band wider by √4.605 / 1.645 = 1.30: inside at all times in 91%

The factor 2.146 protects every combination of two unknowns at once, and it is therefore slightly more than needed for one curve. A report has to say which of the two statements it makes. The lecture on uncertain clotting models treats the same question for predicted curves (**t5**, section 5).

An average over cases hides even more. A method may cover 99% of the easy patients and 60% of the difficult ones, and report 90%. A method that gives everybody the same, very wide interval covers 90% and says nothing about the single person. Coverage therefore needs a second number, the *width*, and a look at groups.

### A wrong curve

So far, the truth belonged to the family of fitted curves. Now let the pressure fall toward a level 5 mmHg higher than the analyst assumes. The true curve is $5 + 85\,e^{-t/1.6}$, and the analyst still fits $P_0 e^{-t/\tau}$. The best curve of this family differs from the truth by only 0.02 mmHg on average, a hundredth of the noise. A plot of the residuals would not show it. Yet its decay time is 1.71 s, not 1.60 s.

The 90% interval now contains the true decay time in 48% of the simulated records. With 400 samples a second it is 3%, and with 1,000 a second the truth was missed in all 4,000 records.

> **Calculation.** Truth 5 + 85 e^(−t/1.6), fitted curve without the 5: best fit without noise: decay time 1.71 s, distance 0.02 mmHg (root mean square); 100 samples a second, 20,000 records: 48% of the intervals contain 1.60 s; 400 and 1,000 samples a second, 4,000 records each: 3% and 0%

With more data, the interval contracts around the wrong value. The error bar measures how well the data fix the best member of the family, and it does not ask whether the family is right. Good residuals do not exclude such an error either: here the curve itself is predicted almost perfectly within the recorded time, and only the meaning of its parameter is wrong.

**To remember.** An error bar from a fit is conditional on the model. More independent data make it smaller, whether or not the model is right.

## 6. Conformal prediction

**In short.** Conformal prediction measures the errors of a finished model on new cases and takes one of the largest among them as the distance from the prediction to each end of the interval. The error of the next case does not exceed it with at least the promised probability, if this case is exchangeable with the measured ones. The model may be wrong. The promise is an average over cases, and nothing is promised for a new kind of patient.

### Using the errors instead of a theory

All intervals so far rested on a model of the noise and of the curve. For a large network no such model is at hand. But its errors can be observed.

A network has been trained to predict the pressure 0.5 s after the closing of the valve from the first 0.1 s of the record. For 19 people who were not used for training, the whole record exists, and the prediction can be compared with the measured pressure at 0.5 s. Sorted by size, the 19 errors are (invented, in mmHg):

0.2, 0.4, 0.7, 0.9, 1.3, 1.5, 1.8, 2.1, 2.4, 2.6, 3.0, 3.3, 3.8, 4.2, 4.7, 5.3, 6.1, **7.4**, 10.2

The 18th of them is 7.4 mmHg. For the next person, the report states the prediction ± 7.4 mmHg. If the next person is of the same kind as the 19, this interval contains the value that the sensor will show with a probability of 90%. The probability refers to the choice of all 20 people.

The recipe is called split conformal prediction. The 19 people form the calibration set. The error is the *score* $s_i$, a number that says how badly the prediction fits. For $n$ calibration cases and the level $1-\alpha$, one takes the score with the rank

$$
k = \lceil (n+1)(1-\alpha) \rceil ,
$$

rounded up to a whole number, and calls it $\hat q$. Here $k = 20 \times 0.9 = 18$.

### The argument

The argument uses nothing but the order of the scores. Put the 19 calibration scores and the unknown score of the next person in one row, and sort all 20. The question is which place the new one takes.

If the next person is of the same kind as the others, no place is preferred. Each of the 20 people could equally well have been the “new” one. So the new score takes each of the 20 places with probability 1/20. It lies among the lowest 18 with a probability of 18/20 = 90%. And if it does, it is not larger than the 18th smallest of the other 19, which is $\hat q$.

> **Calculation.** Rank and coverage for 19 cases: k = (19 + 1) × 0.9 = 18; k / (n + 1) = 18 / 20 = 90%

The condition has a name. Cases are exchangeable if every order of them is equally probable. Independent draws from one population are exchangeable. Nowhere did the argument need a good network, a normal curve, or a large number of cases. A poor network has large errors, and its intervals become wide.

The promise is “at least $1-\alpha$”, since the rank is rounded up. Without ties among the scores it is exact: $k/(n+1)$, and this is less than $1-\alpha + 1/(n+1)$. With 9 cases, the smallest number for 90%, the rank is 9, and the largest error is used. With fewer, no finite interval can be promised. For 95% one needs at least 19.

A frequent mistake is to take the 90% point of the $n$ scores themselves, without the “+1”. With 10 cases this is the 9th smallest score, and the coverage is 9/11, about 82%.

> **Calculation.** The rule without the +1, 10 cases: 9th of 10 scores: 9 / 11 = 82%; right rank (10 + 1) × 0.9 = 9.9, rounded up to 10: 10 / 11 = 91%

**Figure 5.** **The next score takes each place in the order with equal probability.** Top: calibration scores, the chosen rank, and the places open for a new score. Bottom: how the real coverage varies between different calibration sets of this size. *Try:* compare 19 with 199 cases. *Simplified:* exchangeable cases without ties.

**To remember.** The guarantee of conformal prediction needs a new case that is exchangeable with the calibration cases, and a model and a score that were fixed without looking at them. It does not need a correct model.

### What is not promised

**Not for this calibration set.** The 90% is an average that also runs over the choice of the calibration people. Our 19 may by chance have had small errors, and then every later interval is too narrow. The real coverage of a fixed set of 19 varies with a standard deviation of 6.5 percentage points, and it is below 80% for 8% of such sets. With 199 cases the standard deviation is 2.1 points.

> **Calculation.** Coverage of one calibration set, Beta(k, n + 1 − k): n = 19, k = 18: mean 90%, standard deviation 6.5%, below 80% with probability 8%; n = 199, k = 180: standard deviation 2.1%

**Not for this patient.** The 90% is also an average over patients. Angelopoulos and Bates state the limit plainly: the promised coverage cannot be guaranteed for every single value of the input in the most general case [Angelopoulos and Bates 2021, Section 3.1 Evaluating Adaptivity, ‘Conditional coverage’].

Suppose that four of five people are easy, with normal errors of 3 mmHg (standard deviation), and one of five is difficult, with 6 mmHg. With many calibration cases, $\hat q$ is 6.0 mmHg. The interval contains the measured value for 95% of the easy and for 68% of the difficult people, and for 90% on average.

> **Calculation.** Easy and difficult people, normal errors: 0.8 × (2Φ(q/3) − 1) + 0.2 × (2Φ(q/6) − 1) = 0.9 at q = 6.0 mmHg; easy: 2Φ(6.0/3) − 1 = 95%; difficult: 2Φ(6.0/6) − 1 = 68%

Two remedies exist. One calibrates separately in groups that are fixed beforehand, and each group then needs its own calibration cases. Or one chooses a score that grows with the expected difficulty, for example the error divided by a predicted spread. The guarantee stays the same average, but the widths follow the difficulty, and the differences between groups can shrink. A poor score gives valid and useless intervals [Angelopoulos and Bates 2021, Section 1.1 Instructions for Conformal Prediction, ‘Choice of score function’].

**Not for a whole curve,** unless the score belongs to the whole curve, for example its largest error. And not for cases that are copies: if the 19 scores are 19 beats of one person, they say how the error varies from beat to beat in this person.

### When the patients change

The condition breaks if the new hospital sees other people than the one that supplied the calibration set.

In the new hospital, three of five people are difficult instead of one of five. The interval of ± 6.0 mmHg now covers 79% on average. The network has not changed, and no number in its output shows the loss.

> **Calculation.** Three of five people difficult: 0.4 × 95.4% + 0.6 × 68.2% = 79%

If one knows *how* the mixture has changed, the calibration scores can be weighted. Take 200 calibration people, 160 easy and 40 difficult. Let each difficult person count $0.6/0.2 = 3$ times and each easy one $0.4/0.8 = 0.5$ times. The weighted numbers are then 120 difficult and 80 easy, three of five, as in the new hospital. With many calibration cases, the weighted 90% point is 8.4 mmHg, and the coverage is 90% again.

> **Calculation.** Weighted calibration: weights 0.6/0.2 = 3 and 0.4/0.8 = 0.5 turn the old mixture into the new one; 0.4 × (2Φ(q/3) − 1) + 0.6 × (2Φ(q/6) − 1) = 0.9 at q = 8.4 mmHg

Tibshirani and colleagues prove that such weights restore the average guarantee for a shift in the inputs (covariate shift) with a known ratio of the two densities, and they assume that the relation between input and outcome stays the same [Tibshirani et al. 2019, Section 2 Covariate shift]. The price is precision: with unequal weights, the 200 people are worth only about 70 to 100 equally weighted ones (Section 10).

The conditions are strict. A kind of patient that does not occur in the calibration set has no score to be weighted. If the relation itself has changed, for instance because another sensor is used, weights on the inputs do not repair it. In practice the ratio is estimated, and the guarantee then holds only as well as the estimate. Measuring new calibration cases in the new hospital avoids all three difficulties. The lecture on uncertainty in physics-informed learning also treats patients from a new hospital (**pn5**, section 8).

**To remember.** Conformal coverage is an average over calibration sets and patients. It can be too low in a group, and it falls when the share of difficult patients grows, without any sign in the output.

#### The proof, and the weighted version (research level)

*Equal places.* Let $s_1,\dots,s_n,s_{n+1}$ be exchangeable and almost surely distinct. For each order of the values, all $n+1$ assignments of the labels are equally probable, so the rank $R$ of $s_{n+1}$ among all $n+1$ values is uniform on $1,\dots,n+1$. The event $s_{n+1} \le \hat q = s_{(k)}$, with $s_{(k)}$ the $k$-th smallest of the first $n$, is the event $R \le k$: if $R \le k$, at most $k-1$ of the others lie below $s_{n+1}$, so the $k$-th smallest of them lies above it, and conversely. Hence

$$
\Pr(s_{n+1} \le \hat q) = \frac{k}{n+1} = \frac{\lceil (n+1)(1-\alpha)\rceil}{n+1} \ge 1-\alpha .
$$

Ties can only raise this probability. The scores are exchangeable if the cases are and if the model was fixed before the calibration cases were seen. A model that was trained on them has smaller errors there than on the next case. Angelopoulos and Bates note that exchangeability suffices in place of independent draws from one distribution [Angelopoulos and Bates 2021, Appendix D Theorem and Proof: Coverage Property of Conformal Prediction].

*One calibration set.* For independent cases with a continuous score distribution $G$, the coverage given the calibration set is $G(s_{(k)})$. Since $G(s_i)$ is uniform on $[0,1]$, this is the $k$-th smallest of $n$ uniform numbers, which follows the distribution $\mathrm{Beta}(k,\,n+1-k)$. Its mean is $k/(n+1)$. Vovk showed that a promise for the fixed calibration set is possible. It contains two numbers: a coverage for this set, and the probability with which a calibration set reaches it [Vovk 2012, Section 1 Introduction]. With 19 cases and the rank 18, the coverage is below 90% for 42% of the calibration sets. For a small probability of failure, one therefore has to promise a lower coverage or choose a higher rank. A higher rank needs enough cases: with 19, even the largest error, rank 19, leaves a probability of 14%.

> **Calculation.** Coverage of one calibration set below 90%, n = 19, k = 18: 19 × 0.9¹⁸ − 18 × 0.9¹⁹ = 42%

> **Calculation.** Coverage below 90% with the largest error of 19 cases: 0.9¹⁹ = 14%

*Weights.* Let the new input come from a density $\tilde p(x)$ and the calibration inputs from $p(x)$, with the same $p(y\mid x)$. With $w(x) = \tilde p(x)/p(x)$, each calibration score receives the probability $w(x_i)/\bigl(\sum_j w(x_j) + w(x_{n+1})\bigr)$, and the rest of the probability, $w(x_{n+1})$ over the same sum, sits at infinity. The interval uses the $1-\alpha$ quantile of this weighted distribution. The coverage is again at least $1-\alpha$, if the new inputs have no probability where the old ones have none [Tibshirani et al. 2019, Section 2.1 Weighted conformal prediction]. In the finite case the new patient’s own weight enters. If its share of the sum exceeds $\alpha$, the interval is infinite, and this is the correct answer. With few calibration cases this happens often.

*Nearly nothing is assumed, so something is given up.* Within the same freedom from assumptions, useful coverage for a single input that has probability zero cannot be had [Vovk 2012, Section 1 Introduction].

## 7. Kinds of uncertainty

**In short.** The variance of a prediction splits into noise that stays even if the model is known, and missing knowledge that shrinks with suitable data. The split depends on the chosen model and inputs. A wrong model has no part of its own. What the residuals show of it is counted as noise, if the noise level is estimated from them, and the rest appears in no error bar calculated inside the model.

### Two parts of one variance

We return to one person and ask for the pressure that the sensor will show at a later time. Two things make the answer uncertain. The sensor adds its noise, and we do not know the curve exactly. Let $\theta$ stand for the unknowns of the curve. The law of total variance says that the two parts add:

$$
\underbrace{\mathrm{Var}[y]}_{\text{total}} = \underbrace{\mathrm E_\theta\bigl[\mathrm{Var}[y\mid\theta]\bigr]}_{\text{noise, on average}} + \underbrace{\mathrm{Var}_\theta\bigl[\mathrm E[y\mid\theta]\bigr]}_{\text{spread of the curve}} .
$$

The first part is called aleatoric, from the Latin word for dice. It stays when the curve is known. The second is called epistemic, from the Greek word for knowledge. It shrinks when data fix the curve.

We know the first 0.1 s of a record and predict the sensor value at 0.5 s, with the linear approximation of Section 3. The noise contributes a standard deviation of 2.06 mmHg, the unknown curve 6.7 mmHg. In terms of variances, 91% of the uncertainty is missing knowledge. With the first 0.2 s it is 57%, and with the whole record 5%. A longer record helps much in the first case and hardly at all in the last. Only a better sensor would help there.

> **Calculation.** Share of missing knowledge at 0.5 s: first 0.1 s: 6.7² / (6.7² + 2.06²) = 91%; first 0.2 s: 2.4 mmHg, 57%; whole record: 0.45 mmHg, 5%; linear approximation at the true values

**Figure 6.** **Beyond the end of the record, missing knowledge grows, and after a short record it dominates.** The bands show the 90% range of a new sensor value: the inner part for noise alone, the outer part for noise and the unknown curve together. *Try:* shorten the record to 0.1 s and read the share at 0.5 s and at 1.0 s. *Simplified:* linear approximation with the true curve, and a model that is assumed to be right. Long after the times drawn here, missing knowledge shrinks again, because every curve of this family ends at the same known level.

The split is useful because it says what to do next. If missing knowledge dominates, more or better placed data help. If noise dominates, one needs another instrument, or has to accept the uncertainty. This holds for the next value of the sensor. For the true pressure at that time, the noise of a new sample does not count, and only the spread of the curve remains. The split therefore needs a stated target, like the interval in Section 5.

**To remember.** Ask of each part of an uncertainty what would make it smaller. This question is clearer than the names of the parts.

### A border that depends on the setting

The two names sound like properties of nature, and they are not. Suppose the decay time varies from beat to beat because of breathing. To somebody who sees only the pressure, this is scatter without a visible cause, and it counts as noise. Somebody who also records the breathing can predict a part of it. The same variation has moved from the first part to the second.

Hüllermeier and Waegeman say this in general: the two kinds are not absolute, they depend on the setting, that is, on the inputs, the outcomes, the family of models, and the process that produces the data [Hüllermeier and Waegeman 2019, Section 2.3 Reducible versus irreducible uncertainty]. “More data” is equally ambiguous. More samples of the same record reduce the uncertainty about this person’s decay time. They say little about how decay times differ between people.

The law of total variance also has limits of its own:

- It is a statement about variances. It does not split an interval into two lengths, since standard deviations do not add. In the example, 6.7 and 2.06 mmHg give 7.0 mmHg.
- If a distribution has two peaks or a long tail, its variance describes it poorly.
- It uses the distribution of $\theta$ that one puts in. If this is wrong, as in Section 9, the second part is wrong too, mostly too small, and the law does not notice.

### The wrong model

Both parts were calculated with the assumption that the true curve belongs to the family. In the last example of Section 5 it did not: the pressure fell toward another level. With many samples, the second part shrinks toward zero, and the first is the noise of the sensor. The decay time is wrong by 0.11 s, and no part of the sum contains this error.

Hüllermeier and Waegeman describe the usual practice: the family of models is taken as correct, and the uncertainty of this choice is ignored [Hüllermeier and Waegeman 2019, Section 2.4 Approximation and model uncertainty]. They add that some such assumption cannot be avoided.

Some errors of the model are visible in the record itself. A constant pressure, fitted to our record, leaves a misfit of 794 instead of 55. The wrong level leaves nothing to see. For such errors the following possibilities remain, none of which is complete:

> **Calculation.** Misfit of a constant pressure for all 56 samples: 794, against an expected 56 − 1 = 55

- Compare with data from outside the fit: another instrument, another range, later times.
- Widen the family, here by making the final level a third unknown. This moves a part of the model error into missing knowledge. Section 11 shows the price.
- Calculate with two or three different models and report the differences. If all models share a mistake, their agreement does not show it.
- Measure the errors of the finished method on real cases and use them, as in conformal prediction.

**To remember.** Total variance has no term for a wrong model. Look at the residuals first, which can show a clearly wrong shape. If they look normal, as in this example, only a comparison with something outside the fit can show the error.

#### Derivation, and entropy instead of variance (research level)

Write $m(\theta) = \mathrm E[y \mid \theta]$ and split the deviation from the overall mean: $y - \mathrm E[y] = (y - m(\theta)) + (m(\theta) - \mathrm E[y])$. Squaring and averaging gives the two terms of the law and twice the mean of the product. For fixed $\theta$ the second bracket is a constant and the first has the mean zero, so the product vanishes on average. Nothing else is used, neither a normal curve nor independence. Two conditions are hidden in the notation: the variances have to exist, and $\theta$ has to follow the distribution over which the average is formed.

For a classifier, one often uses the entropy $H$ in place of the variance. Depeweg and colleagues split the entropy of the averaged prediction into the average entropy for given weights and the rest, and give the split of the variance as an alternative [Depeweg et al. 2017, Section 3 Uncertainty Decomposition in BNN+LV]. The rest is the mutual information between outcome and weights, and it is zero if all weights predict the same probabilities.

## 8. Drawing from a posterior

**In short.** If a distribution cannot be written down in a usable form, one can still calculate with random draws from it. The Metropolis method obtains such draws by a random walk that accepts or rejects steps by comparing the heights of the distribution at the old and the new point. Draws of a walk depend on each other, so fewer count than were made. Several walks from distant starts can show that the walks have not settled. They cannot prove that they have.

### Why draws are useful

With two unknowns, we can calculate the posterior on a fine grid of 641 × 601 pairs. With ten unknowns and the same grid, this is impossible: each new unknown multiplies the number of points by several hundred. The networks of today have millions.

Draws avoid the grid. If $\theta_1,\dots,\theta_N$ are independent draws from the posterior, the mean of any function $g(\theta_i)$ over the draws approaches its posterior mean, the sorted draws give intervals, and a curve calculated from each draw gives a band. This is the Monte Carlo method. Its error is the standard deviation of $g$ divided by $\sqrt N$. The number of unknowns does not appear in this rule, if one *has* independent draws. To get them is the difficult part.

### The Metropolis walk

The posterior is the likelihood times the prior, divided by an unknown constant. The Metropolis method never needs the constant. It is a walk in the space of the unknowns, the simplest form of Markov chain Monte Carlo:

1.  Stand at a point $\theta$. Propose a random step to $\theta'$, with equal probability for a step and its reverse.
2.  Calculate the ratio $r$ of the posterior heights, $r = p(\theta')/p(\theta)$. The unknown constant cancels.
3.  If $r \ge 1$, go. If $r < 1$, go with probability $r$, and otherwise stay.
4.  Write down where you stand, also if you stayed, and repeat.

Walking uphill is always allowed, and downhill sometimes. In the long run, the walk visits each region in proportion to its posterior probability.

The reason is a balance. Take two points, one with three times the height of the other. Steps from the low to the high point are always accepted, steps back in one of three cases. If the high point is visited three times as often, the traffic in both directions is equal, and the shares stay as they are. This is called detailed balance. That the walk also *reaches* these shares needs more: it must be able to get from every region to every other. This may take a very long time.

We let four such walks, called *chains*, explore the posterior of our record, each with 10,000 steps and with starts far from the best pair. The prior is flat in both unknowns. Section 2 showed that such a prior needs a cut. The grid ends at a decay time of 2.6 s. The chains only exclude values below zero, so strictly they have no posterior to settle to, and endless chains would in the end spend almost all steps at ever longer decay times. In a run of this length this makes no visible difference. For a constant pressure, the limit of these long times, the likelihood is smaller than at its maximum by a factor of more than $10^{160}$. After a first stretch of 1,000 steps, which is thrown away (the warm-up), the decay times have a mean of 1.65 s and a standard deviation of 0.061 s. The grid gives the same numbers. About 36% of the proposed steps were accepted.

> **Calculation.** Likelihood of a constant pressure, whole record: (793.5 − 53.1) / 2 = 370; exp(370) = 10 to the power of 160.8

> **Calculation.** Four chains, steps 1.7 times the spread of the posterior: accepted: 36%; mean 1.65 s, standard deviation 0.061 s, grid: 1.65 and 0.061 s; R̂ = 1.001, effective size 4,900 of 36,000

**To remember.** The Metropolis method needs only ratios of posterior heights. If the posterior has a finite area and the walk can reach every region, the method is exact in the limit of an endless walk. This limit says nothing about the walk one has.

### The length of the step

Successive points of a walk lie close together. As in Section 4, dependent values count less. The 36,000 kept steps are worth about 4,900 independent draws.

The proposal decides how bad this is. With steps 34 times smaller, 95% of the proposals were accepted, which looks like success. The chains crept, and the same number of steps was worth about 30 independent draws. Their mean was 1.74 s instead of 1.65 s. Even 30 is too high a number, because it is calculated within each chain, and the four chains had not yet come together. With very large steps, only 0.3% were accepted, and the chains stood still most of the time. A high share of accepted steps is therefore no sign of quality.

> **Calculation.** Other step lengths, same number of steps: 0.05 times the spread: 95% accepted, effective size 31, mean 1.74 s, R̂ = 2.6; 30 times the spread: 0.3% accepted, effective size 75, R̂ = 1.06

### Chains that have not settled

A single chain can look quiet and be wrong. The best-known check uses several chains from widely separated starts and compares two spreads: the spread *within* the chains and the spread *between* their means. If all chains explore the same distribution, both tell the same story. The ratio $\hat R$ is then close to 1. If each chain hangs in its own region, the means differ more than the movement within the chains explains, and $\hat R$ is clearly larger than 1. In common practice, each chain is also cut into halves, so that a slow drift within one chain is noticed (split $\hat R$). In our example, $\hat R$ is 1.001 for the good steps and 2.6 for the small ones. For the very large steps it is 1.06, although those chains are worth only about 75 draws. A value near 1 therefore does not replace the effective sample size.

Betancourt calls it the most powerful of the empirical tests and reads a value away from 1 as a reason for doubt [Betancourt 2017, Section 2.3 Pathological Behavior]. The reverse conclusion is not allowed.

We constructed a posterior with two separate peaks that hold 30% and 70% of the probability. Four chains that all started near the larger peak gave $\hat R = 1.01$. None of them ever visited the smaller peak. All four agreed, and all four missed 30% of the answer. Two chains started at each peak gave $\hat R = 5.6$.

> **Calculation.** Peaks at −2.5 (30%) and 2.5 (70%), each with a spread of 0.5: four starts near 2.5, 2,000 steps of size 0.3: R̂ = 1.01; two starts at each peak: R̂ = 5.6

Sanz-Alonso and Al-Ghattas say the same of diagnostics that rest on statistical tests: they can show that chains have not settled, and they cannot guarantee that they have [Sanz-Alonso and Al-Ghattas 2024, Section 3 Six Challenges, ‘Challenge 6: Assessing Convergence’]. Besides $\hat R$, a report should therefore state the number and the places of the starts, the effective sample size, and the plots of the chains.

**Figure 7.** **Chains that agree have passed a test, and chains that started together have hardly been tested.** Four chains over their steps, one colour for each. *Try:* compare the good with the small steps, and then the two starts for the posterior with two peaks. *Simplified:* only every fifth or tenth step is drawn, and the two-peak posterior has one unknown.

**To remember.** Start several chains far apart. Clear disagreement shows that they have not settled. Agreement is a passed test, not a proof.

### Using the slope: Hamiltonian Monte Carlo

With many unknowns, random steps are nearly always poor ones. Hamiltonian Monte Carlo uses the gradient. Picture the misfit as a landscape and the current point as a ball. The ball gets a random push, rolls for a while without friction, and stops far from its start, if the time is chosen well. After too long a time it can be back where it began. Its height plus its energy of motion stays constant, so the end point would always be accepted if the motion were calculated exactly.

It is calculated in small time steps, so the energy is slightly wrong, and an acceptance step as above corrects this. Neal describes the gain: distant proposals without the slow random walk [Neal 2012, ¶2].

For our record, 4,000 such proposals with six small time steps each were accepted in 99% of the cases and were worth about 3,200 independent draws. Each proposal costs six gradients, so the comparison with the simple walk has to count the calculations.

The length of the path matters. With 25 time steps instead of six, the ball swung once across the valley and back, and stopped close to its start. Nearly all proposals were accepted again, and the 4,000 were worth only about 9 draws, a rough number, since it comes from a single chain that had hardly moved. Common programs therefore vary the length or adapt it while they run.

The size of the time steps matters as well. With steps about eight times as long, the motion became unstable, and 0.4% were accepted. With two medium steps, 89% were accepted and the spread was right. The same two steps without the acceptance step gave a spread of 0.071 s instead of 0.061 s.

> **Calculation.** Hamiltonian Monte Carlo in scaled coordinates: step 0.25, six steps, 4,000 proposals: 99% accepted, effective size 3,200; step 0.25, 25 steps, 4,000 proposals: 100% accepted, effective size 9; step 2.1, six steps: 0.4% accepted; step 1.0, two steps, 4,000 proposals: 89% accepted, standard deviation 0.062 s; step 1.0, two steps, no acceptance step, 20,000 proposals: standard deviation 0.071 s

If the error of the energy explodes at some places, the software reports a *divergence*. Betancourt advises to doubt all results of such a chain [Betancourt 2017, Section 6.2 Diagnosing Regions of High Curvature]: the chain may have failed to enter a narrow region. Hamiltonian Monte Carlo does not remove the difficulty of several peaks. A ball with an ordinary push rarely crosses a high ridge.

The numbers $\hat R$ and effective sample size

Let $m$ (half) chains have $n$ steps each, with the means $\bar\theta_j$ and variances $s_j^2$. Let $W$ be the mean of the $s_j^2$ and $V$ the variance of the $\bar\theta_j$. Then

$$
\hat R = \sqrt{\frac{n-1}{n} + \frac{V}{W}} .
$$

If the chains explore the same distribution and each is long, $V$ is small compared with $W$ and $\hat R \to 1$. Limits such as 1.01 or 1.1 are conventions. The number belongs to one quantity: $\hat R$ has to be calculated for every quantity that is reported. It compares means: two chains with the spread 1 and two with the spread 5 around the same mean give $\hat R = 1.00$, although they do not explore the same distribution.

> **Calculation.** Four chains of 5,000 independent normal draws with mean 0 and the spreads 1, 1, 5, 5: R̂ = 1.00

For a long chain whose values $l$ steps apart have the correlation $\rho_l$, the effective sample size for the mean is $N/(1 + 2\sum_{l\ge1}\rho_l)$. We ended the sum at the first pair of neighbouring terms with a negative sum. The error of the posterior mean is the posterior standard deviation divided by the square root of the effective size, here $0.061/\sqrt{4{,}900}$ or 0.0009 s. The ends of an interval need more draws than the mean, because few draws lie near them.

#### Why the acceptance rule works (research level)

Let $q(\theta'\mid\theta) = q(\theta\mid\theta')$ be the symmetric proposal and $a = \min(1, p(\theta')/p(\theta))$. For two points with $p(\theta') \le p(\theta)$,

$$
p(\theta)\,q(\theta'\mid\theta)\,\frac{p(\theta')}{p(\theta)} = p(\theta')\,q(\theta\mid\theta')\cdot 1 ,
$$

so the flow from $\theta$ to $\theta'$ equals the reverse flow. Summing over $\theta$ shows that $p$ does not change under a step. For proposals that are not symmetric, the ratio is multiplied by $q(\theta\mid\theta')/q(\theta'\mid\theta)$ (Metropolis-Hastings). Convergence to $p$ from every start needs in addition that the chain can reach every region of positive probability and does not run in a fixed cycle.

*Hamiltonian version.* The energy is $H(\theta, r) = -\log p(\theta) + \tfrac12 r^{\mathsf T}r$ with a random momentum $r$. The leapfrog scheme takes a half step in $r$, a full step $\epsilon$ in $\theta$, and a half step in $r$. It preserves volume and can be reversed, and this is why the simple acceptance probability $\min(1, e^{H_{\text{old}} - H_{\text{new}}})$ is correct. For a normal posterior with the standard deviation 1, it is stable for $\epsilon < 2$. Without the acceptance step, it then samples a normal curve with the variance $1/(1-\epsilon^2/4)$, which is too wide. For $\epsilon = 1$ the spread is too large by the factor 1.155, and the run above agrees with this. In several dimensions the narrowest direction limits $\epsilon$.

> **Calculation.** Spread without the acceptance step, normal posterior, step 1.0: 1 / √(1 − 1/4) = 1.155; 1.155 × 0.0614 s = 0.071 s

*Path length.* In the same normal posterior, each step turns the point $(\theta, r)$ by an angle $\varphi$ with $\cos\varphi = 1 - \epsilon^2/2$. A full turn returns to the start, and for small steps it takes $2\pi/\epsilon$ of them, 25 for $\epsilon = 0.25$. After half a turn, the end point is the mirror image of the start, whatever the push was. With $\epsilon = 1$ the angle is 60°, so three steps are half a turn, and a chain of such proposals jumps between two points. After a quarter of a turn of the exact motion, the end point depends only on the push and not on the start. With several unknowns of different spread, no single length is right for all.

## 9. Simpler stand-ins: variational inference

**In short.** Variational inference replaces a difficult posterior by the closest member of a simple family, which turns sampling into optimisation. With the usual distance, the stand-in avoids places where the posterior is small. It is therefore usually too narrow for each single unknown, and it can settle on one of several peaks. The value that the optimisation reaches does not show this.

### Optimisation instead of a walk

For a network with a million weights, a long walk is expensive. Variational inference chooses a family of simple distributions $q$, such as normal curves, and looks for the member that lies closest to the posterior $p$. Blei and colleagues summarise the trade: sampling has a guarantee of exactness in the limit, and the stand-in is usually faster and has none [Blei et al. 2016, Section 1 Introduction].

“Closest” needs a measure of distance. The usual one is the Kullback-Leibler divergence

$$
\mathrm{KL}(q\,\|\,p) = \mathrm E_q\!\left[\log\frac{q(\theta)}{p(\theta)}\right].
$$

It can be minimised without knowing the constant of the posterior, and the average runs over the simple distribution $q$, from which one can draw. It is zero if both agree. It is not symmetric, and this has consequences.

### The reason for the narrow result

Look at the fraction. At a place where $q$ has probability and $p$ has almost none, $\log(q/p)$ is large, and this costs much. At a place where $p$ has probability and $q$ has none, nothing is counted, because the average runs over $q$. So $q$ withdraws from every place where $p$ is small. It pays little for regions that it misses.

Take the slanted valley of Section 1, with a correlation of −0.84 between start and decay time. Let the family consist of distributions in which both are independent (a *mean-field* family). Such a distribution has no slant. To cover the whole valley, it would have to cover the corners beside it as well, where the posterior is small. So it stays in the middle. The best member gives the decay time a standard deviation of 0.032 s instead of 0.058 s. This is the value that holds if the starting pressure is *known*.

> **Calculation.** Spread of the best independent stand-in: 0.0576 s × √(1 − 0.835²) = 0.032 s

**Figure 8.** **An independent stand-in misses the ends of the slanted posterior and is too narrow for each unknown.** The slanted ellipse holds 90% of the posterior, the other one 90% of the best stand-in. The curves below show the distribution of the decay time alone. *Try:* set the correlation to zero, and then move it back toward −1. *Simplified:* both distributions are normal.

In this example the loss follows from the correlation alone: the factor is $\sqrt{1-\rho^2}$. Blei and colleagues state the tendency in general: the variance is usually underestimated, as a consequence of the objective [Blei et al. 2016, Section 1 Introduction]. They add that predictions may be accurate all the same. “Usually” is the right word. If the family contains the posterior, the result is exact, and for a misfit of another shape single variances can also come out too large.

What is calculated from several unknowns can become too uncertain even for a normal posterior. At 0.28 s, in the middle of the record, the stand-in gives the curve a standard deviation of 0.38 mmHg instead of 0.28 mmHg. At the start it gives 0.32 instead of 0.59 mmHg. In the middle, a start that is too low and a decay time that is too high cancel each other. The stand-in has lost this relation.

> **Calculation.** Spread of the curve from the independent stand-in, linear approximation at the true values: standard deviations 0.324 mmHg and 0.0317 s, correlation 0; sensitivities at 0.28 s: 0.839 and 8.26 mmHg per s: √((0.839 × 0.324)² + (8.26 × 0.0317)²) = 0.38 mmHg, with the correlation 0.28 mmHg; at 0 s: 0.32 mmHg, with the correlation 0.59 mmHg

With two separate peaks, a single normal stand-in often sits on one of them and reports its small width. Which one it finds depends on the start. With the reverse distance $\mathrm{KL}(p\,\|\,q)$ it covers both peaks and puts much probability in the empty space between them. Neither is a good description, because the family has no member with two peaks.

**To remember.** A stand-in cannot show what its family cannot express. With the usual distance, it is in most cases too certain about each single unknown. For a prediction it can err on either side.

The objective reached by the optimisation does not reveal the loss, since its value for the perfect stand-in is unknown. One can compare with long chains on a smaller version of the problem, give the family correlations and see whether the widths grow, or measure the coverage. If the widths do not grow, this excludes neither a second peak nor a long tail.

#### The objective, and the factor for the normal case (research level)

Since $\log p(\theta\mid D) = \log p(D,\theta) - \log p(D)$,

$$
\log p(D) = \underbrace{\mathrm E_q[\log p(D,\theta) - \log q(\theta)]}_{\text{ELBO}} + \mathrm{KL}\bigl(q(\theta)\,\|\,p(\theta\mid D)\bigr) .
$$

The left side does not depend on $q$, so raising the first term (the *evidence lower bound*) lowers the divergence. The gap to the unknown $\log p(D)$ remains unknown.

Let $p$ be normal with mean zero and the inverse covariance (precision) matrix $\Lambda$, and $q$ a product of normal curves with the variances $v_i$. Up to constants, $\mathrm{KL}(q\|p) = \tfrac12\sum_i(\Lambda_{ii}v_i - \log v_i)$, with the minimum $v_i = 1/\Lambda_{ii}$. This is the variance of unknown $i$ with all others *fixed*. The marginal variance is $\Sigma_{ii} \ge 1/\Lambda_{ii}$. For two unknowns, $1/\Lambda_{22} = \Sigma_{22}(1-\rho^2)$. So for a normal posterior, the mean-field variances are never too large.

## 10. Weighted samples

**In short.** Draws from a wrong distribution can be corrected by weights, the ratio of the wanted to the used density. If the two distributions differ much, a few draws carry nearly all the weight, and the effective sample size says so. It does not notice regions that no draw has reached.

### Draws with weights

There is a third way to a posterior. Draw candidates from a distribution $q$ that is easy to draw from, for example the prior, and give each a weight

$$
w_i \propto \frac{p(\theta_i)}{q(\theta_i)} .
$$

If $q$ is the prior, the weight is simply the likelihood: how well this candidate explains the data. Dividing the weights by their sum removes unknown constants. Every mean is then a weighted mean. This is importance sampling.

The same idea has appeared in Section 6. There the calibration patients were the draws, the new hospital was the wanted distribution, and a difficult patient counted three times.

### Collapse of the weights

If the weights are very unequal, most draws contribute nothing. The usual measure is

$$
N_{\text{eff}} = \frac{\bigl(\sum_i w_i\bigr)^2}{\sum_i w_i^2} .
$$

It equals $N$ for equal weights and 1 if a single draw has all the weight. For the 200 calibration patients of Section 6, with 160 weights of 0.5 and 40 of 3, it is 100. For the 90% point of the errors they are worth even less, about 70, because the difficult people with the large weights also have the large errors.

> **Calculation.** Effective number of the calibration patients: sum of the weights: 160 × 0.5 + 40 × 3 = 200; sum of their squares: 160 × 0.25 + 40 × 9 = 400; 200² / 400 = 100

> **Calculation.** Worth of 200 weighted calibration people for the 90% point, many cases: mean of w² × (share covered × 0.1² + share missed × 0.9²) at 8.4 mmHg: 0.2 × 9 × 0.141 + 0.8 × 0.25 × 0.014 = 0.256; 200 × 0.9 × 0.1 / 0.256 = 70

We draw 2,048 pairs evenly from a box: starting pressures from 80 to 100 mmHg, decay times from 1.0 to 2.5 s. We weight them with the likelihood of our record. With the first 14 samples, about 150 draws count. With the first 28 samples it is about 50, and with all 56 samples 17. The better the data, the smaller the valley, and the fewer draws fall into it.

> **Calculation.** Effective number of 2,048 even draws, median of 200 runs: 14 samples: 154; 28 samples: 53; 56 samples: 17

**Figure 9.** **The more the data say, the fewer random candidates survive.** 2,048 candidates drawn evenly from a box, with the area of each dot proportional to its weight. *Try:* lengthen the record step by step. *Simplified:* one fixed set of candidates, with a known noise level. At 14 samples the box cuts off long decay times that the data still allow.

For this case, the number can be estimated beforehand: the effective share is about the size of the valley divided by the size of the box. With each further unknown that the data determine well, another such factor is multiplied. Weight collapse is therefore most pronounced in high dimensions [Sanz-Alonso and Al-Ghattas 2024, Section 4 Ten Ideas, ‘Idea 3: Weighting Samples’]. Unknowns that the data do not touch do no harm. What counts is how far prior and posterior differ.

Filters that follow a patient in time meet the problem at every new measurement. They redraw candidates in proportion to their weights and move them a little. This spreads the surviving candidates again, and it does not recover what was lost. The lecture on drug dose describes the use of such a filter (**t11**, section 3). Another lecture on clotting weights one fixed set of candidates and does not redraw them (**t3**, section 6).

**To remember.** Report the effective number of weighted draws, not the number of draws. Redrawing makes the weights equal and adds no information.

### What the effective number does not see

Now the box for the decay time reaches only from 1.9 to 2.5 s. The posterior mean of our record, 1.65 s, lies outside. The weighted mean is 1.92 s, and it repeats within 0.006 s in new runs. The result is stable and wrong. A weight can raise a draw, and it cannot create one.

> **Calculation.** Draws from 1.9 to 2.5 s only, 200 runs: weighted mean 1.92 s, standard deviation between runs 0.006 s; effective number 9 (median)

Here the effective number was also small, 9 of 2,048, which calls for caution. But the right box had given only 17, so the number does not tell the wrong box from the right one. Nor does it have to be small. If a second peak lies outside the range of the draws and the first one is well covered, the number looks good. Elvira and colleagues go further: they show that the derivation of the formula rests on so many assumptions that it can hardly pass as a reasonable approximation [Elvira et al. 2018, Abstract]. It also ignores which quantity is averaged. It is a warning sign that works in one direction, like $\hat R$.

### Ratios that have to be learned

Often both densities are unknown, and only samples from each exist: patients of the old and of the new hospital. Estimating two densities in many dimensions and dividing them is unstable. It is easier to train a classifier that says from which hospital a patient comes. If it states the probability $c(x)$ for the new hospital, and both samples are equally large, the density ratio is

$$
w(x) = \frac{c(x)}{1-c(x)} .
$$

With unequal samples a constant factor is added, which cancels in weighted means. Tibshirani and colleagues obtain the weights for conformal prediction in this way [Tibshirani et al. 2019, Section 2.3 Airfoil data example, ‘Coverage of weighted conformal with estimated weights’].

The ratio is as good as the stated probabilities. A classifier that ranks patients well but states 0.99 instead of 0.90 makes the weight eleven times too large. (**M8**, section 4, separates ranking and calibration.) If the classifier tells the hospitals apart without error, also for patients it was not trained on, the two groups hardly overlap, if at all, and weights cannot carry a conclusion from one to the other.

> **Calculation.** Weight from a stated probability of 0.99 instead of 0.90: (0.99/0.01) / (0.90/0.10) = 99 / 9 = 11

**To remember.** Weights transfer a result only to cases of which the sample contains some examples, and only if the same input still has the same outcomes. Where old and new cases do not overlap, they cannot help.

#### Where the formula for the effective number comes from (research level)

Let the draws come from $q$, with normalised $w = p/q$, so that $\mathrm E_q[w] = 1$. The weighted mean of $g$ has, for large $N$, the variance $\mathrm E_q[w^2(g-\bar g)^2]/N$ (delta method for a ratio). If $w$ and $(g-\bar g)^2$ are taken as unrelated in a suitable sense, this is approximately $\mathrm{Var}_p[g]\,\mathrm E_q[w^2]/N$, and the effective number is

$$
N_{\text{eff}} \approx \frac{N}{\mathrm E_q[w^2]} = \frac{N}{1+\chi^2(p\,\|\,q)}, \qquad \chi^2(p\|q) = \int \frac{(p-q)^2}{q}\,d\theta .
$$

Replacing the average by the sample gives the formula above. Agapiou and colleagues place the second moment of the weights at the centre of their analysis of the cost of importance sampling [Agapiou et al. 2015, Section 1.1 Our Purpose].

For a normal posterior with covariance $\Sigma$ in two dimensions and an even distribution over a box of area $|B|$ that contains it, $\mathrm E_q[w^2] = |B|\int p^2 = |B|/(4\pi\sqrt{\det\Sigma})$. For the whole record this predicts 17 of 2,048.

> **Calculation.** Predicted effective number: area of the box: 20 mmHg × 1.5 s = 30; √det Σ = 0.587 × 0.0607 × √(1 − 0.84²) = 0.0196; 2,048 × 4π × 0.0196 / 30 = 17

If $q$ has lighter tails than $p$, $\mathrm E_q[w^2]$ can be infinite. The sample value is then finite all the same, and it misleads until a rare draw with an enormous weight arrives.

## 11. What the data determine

**In short.** An unknown is structurally identifiable if perfect data would fix it, and practically identifiable if the given data fix it within a finite interval. The profile likelihood shows both failures. If even perfect data leave a whole range of values open, the profile is flat. If only the given data are too weak, it stays low on at least one side. Sensitivities show before a measurement which unknowns it can separate and which times are worth measuring.

### Two unknowns with one effect

For the simple elastic artery, $\tau = R_a C_a$. The pressure curve contains the product and nothing else. A resistance of 1.0 with a compliance of 1.6, and a resistance of 2.0 with a compliance of 0.8, give the same curve at every time. A perfect sensor and an endless record could not tell them apart.

The product is structurally identifiable from the falling pressure, its factors are not. The remedy is another kind of data. The mean flow together with the mean pressure gives the resistance, and the decay time then gives the compliance, as in Section 3. A prior would also give an answer for each factor. This answer would come from the prior, since the data change nothing along the direction in which the product stays constant.

This can be seen in the sensitivities. Doubling $R_a$ and doubling $C_a$ change the predicted pressures in the same way, so the two columns of sensitivities are proportional. The matrix $F$ of Section 3 then has the rank 1 instead of 2. It has no inverse, and no standard error exists for $R_a$ or $C_a$ alone. A program that reports one anyway has added something, for instance a small number on the diagonal, and this acts as a prior.

A large effect of a parameter does not help. The pressure at 0.5 s reacts strongly to $R_a$ and as strongly to $C_a$. An analysis that ranks parameters by their influence on the output would put both on top, and neither can be determined.

**To remember.** To be identifiable, an unknown needs an effect that no combination of the other unknowns can imitate. A strong effect alone is not enough.

### Practical identifiability

The decay time is structurally identifiable from any stretch of the curve. In practice the noise decides. Wieland and colleagues put the relation like this: the structural property implies the practical one only for endless data without noise [Wieland et al. 2021, From structural to practical identifiability]. They call an unknown practically identifiable if its confidence interval is finite.

Wherever the matrix $F$ has an inverse, the parabola of Section 3 gives a finite interval. To see an infinite one, one has to follow the misfit itself.

### The profile likelihood

Fix the decay time at some value, and let all other unknowns adapt as well as they can. Write down the misfit that remains. Repeat this for many decay times. The result is the profile of the decay time. Its lowest point is the best fit. All values whose profile lies less than 2.7 above the lowest point form a 90% interval. The number 2.7 is $1.645^2$, the same rise as at the ends of the normal interval.

For the whole record, the profile is nearly a parabola. Its interval reaches from 1.55 to 1.75 s, close to the 1.54 to 1.74 s of Section 3. With the first 0.2 s it is 1.27 to 2.01 s, longer on the right side than on the left. With the first 0.1 s, the lowest point lies at 3.3 s, the lower end at 1.48 s, and there is **no upper end**. The profile flattens out below the limit. Even a constant pressure, an endless decay time, has a misfit of only 1.8 above the best one.

> **Calculation.** 90% intervals from the profile: 56 samples: 1.55 to 1.75 s; 21 samples: 1.27 to 2.01 s, lowest point 1.56 s; 11 samples: from 1.48 s, no upper end, lowest point 3.3 s; constant pressure, 11 samples: 1.8 above the minimum, limit 2.7

**Figure 10.** **In this short record, the profile never rises to the limit on the right side.** The misfit above its minimum, for each decay time with the best starting pressure. The dashed line is the limit for 90%. *Try:* lengthen the record from 0.1 to 0.2 s. *Simplified:* known noise level, one record.

The open interval is the right form of the answer. It says that, at the level of 90%, this record does not limit the decay time from above. The formula of Section 3, used at the best fit, would have printed 3.3 ± 4.0 s, that is, −0.7 to 7.2 s. The negative lower end is a warning. The upper end looks like a limit, which the data do not give.

> **Calculation.** Curvature at the best fit of the first 11 samples: standard error 2.40 s; 3.27 ± 1.645 × 2.40 s: −0.7 to 7.2 s

Whether an interval is open also depends on the level. At 80% the limit is 1.64 instead of 2.7, and the same profile has an upper end, at 61 s. A finite interval is thus a weak demand, and it can be useless. Judge the width by what the answer is needed for.

> **Calculation.** Short record, 80% interval from the profile: limit 1.282² = 1.64, constant pressure 1.83 above the minimum; 1.68 to 61 s

A profile is not tied to the scale on which one writes the unknown. Whether one draws it for $\tau$ or for $1/\tau$, the same values lie below the limit. Its limit 2.7 rests on the same approximation for many data as before, in a milder form, and on a known noise level. Where the unknown lies at the edge of its possible range, the number changes.

### How often the upper end is missing

We chose this record because it shows the effect, and the effect is not rare. We simulated 20,000 short records from the true curve and followed the profile in each.

> **Calculation.** Short records without an upper end, 20,000 simulated: open: 13%, closed: 87%; the interval contains the truth in 90% of all records, 62% of the open ones, and 94% of the closed ones

| Short records        | Share | Interval contains the truth |
|:---------------------|------:|----------------------------:|
| all                  |  100% |                         90% |
| with an upper end    |   87% |                         94% |
| without an upper end |   13% |                         62% |

The promise of 90% holds for all records together and not for the open ones alone. An interval is open when the noise makes the fall look slow. In the most extreme of these records, even the lower end lies above the truth. For a true decay time of 1.6 s, the lower end of an open interval, such as the 1.5 s of our record, is therefore less certain than the word “90%” suggests. For other true values the shares in the table are different.

**To remember.** An interval without an end is a result. It tells what the data do not know, and a symmetric error bar hides it.

### One unknown more

In Section 5, a wrong final level of the pressure spoiled the decay time without leaving a trace. The obvious remedy is to fit the level as well. With three unknowns, however, the standard error of the decay time rises from 0.058 to 1.27 s. Within the 0.55 s of the record the pressure falls to 71% of its start, and over this stretch a slower fall toward a lower level looks almost the same as a faster one toward a higher level. An error of 1.27 s is too large for the linear approximation. The number only says that this record hardly limits the decay time once the level is unknown (see also **pn5**, section 2).

> **Calculation.** Third unknown: the final level: standard error of the decay time from the 3 × 3 matrix: 1.27 s, against 0.058 s with a known level

This is a typical choice. The smaller model gives a precise answer that depends on an assumption. The larger one gives an honest answer that says little. Data of another kind help more than either: a record that lasts longer, in which the curve flattens, would show the level. It has to be much longer. With twice the length, the standard error is still 0.27 s, and the next heartbeat usually ends the record before that.

> **Calculation.** Three unknowns, record of 1.1 s at 100 Hz: standard error of the decay time from the 3 × 3 matrix: 0.27 s

### Planning a measurement

The matrix $F$ needs the sampling times, the noise level, and a rough guess of the unknowns. It does not need the data. One can therefore ask beforehand what a measurement will be worth.

Suppose we may take 22 samples. Taken one after another, they cover the first 0.21 s and give a standard error of 0.21 s. With 11 at the start and 11 from 0.45 to 0.55 s, it is 0.067 s. This is nearly as good as all 56 samples, with 0.058 s. The late samples see a fall large enough to compare with the noise.

> **Calculation.** Standard error of the decay time for three plans: 22 samples from 0 to 0.21 s: 0.21 s; 11 samples from 0 to 0.10 s and 11 from 0.45 to 0.55 s: 0.067 s; all 56 samples: 0.058 s

The calculation assumes independent noise and the right curve. If the noise persists for 0.05 s, samples that lie close together repeat each other. The plan with two groups then gives 0.16 s, and 22 samples spread evenly over the record give 0.15 s, whereas with independent noise the two groups are better (0.067 against 0.089 s). Samples at the two ends give a good precision for two unknowns, and they cannot show whether the curve between them has the assumed form. Some samples in between are the price for a test of the model. Since the guess of the unknowns enters, one repeats the calculation for several plausible values.

> **Calculation.** Two plans of 22 samples, independent noise and a correlation time of 0.05 s: 11 at the start and 11 at the end: 0.067 and 0.162 s; evenly from 0 to 0.55 s: 0.089 and 0.154 s

**To remember.** Where and what one measures can matter more than how many samples one takes, and this can be calculated before the measurement.

Two lectures ask the same questions of other models. **t3** treats measurements near a vessel wall (section 1) and the choice of the next clotting test (section 7), and **cm9** treats resistance and compliance (section 1) and sensitivity (section 4). **M9** treats unknowns that are whole functions, where noise is amplified without limit if nothing else is known.

#### Rank, null directions, and the limit 2.7 (research level)

*Local test.* Let $J$ be the matrix of sensitivities $\partial f_i/\partial\theta_j$ for many noise-free times. If its rank is smaller than the number of unknowns, a direction $v$ with $Jv = 0$ exists, along which the data do not change to first order. For $(R_a, C_a)$ this direction is $(R_a, -C_a)$. If the rank is smaller in a whole neighbourhood, a whole curve of parameters gives the same data. Full rank at the true point implies local identifiability, and it does not exclude a second, distant solution. On a computer the rank is a question of degree: the singular values of $J$, in units of the noise and of the expected size of each unknown, show which combinations are determined well. A very small one means a practical failure, an exact zero a structural one. Wanika and colleagues describe a related test for models made of differential equations. It uses derivatives of the observation in time, and again the rank of a matrix: full rank of the matrix of derivatives suggests that the parameters can be separated at least locally [Wanika et al. 2024, ¶33].

*The profile.* Wieland and colleagues define it as the minimum of the misfit over all other parameters, and note that a structurally non-identifiable parameter gives a flat line [Wieland et al. 2021, Analysis of structural identifiability using experimental data]. The reverse does not hold. From a single sample, every decay time fits exactly with its own start, so the profile is flat, although a second sampling time would fix the decay time.

*The share of open intervals.* This share can be estimated before the measurement, from a guess of the unknowns and with the linear approximation. In terms of the rate $1/\tau$, the truth of 0.625 per second lies 2.8 standard errors above zero, and the interval is open whenever the estimate lies less than 1.645 of them above zero.

> **Calculation.** Expected share of short records without an upper end: rate 1/1.6 = 0.625 per second, standard error 0.225, ratio 2.78; Φ(1.645 − 2.78) = 13%

*The limit.* For the linear model with known noise, the rise of the profile at the true value is exactly the square of one standard normal variable, a chi-squared variable with one degree of freedom. Its 90% point is 2.706. For several unknowns at once, the limit is the 90% point with as many degrees of freedom as unknowns that are tested *together*, 4.605 for two. The unknowns that only adapt do not count, and the number of data does not either. Using the 90% point for 54 degrees of freedom, 67.7, would accept far too much, for the whole record even a decay time of 2.0 s.

> **Calculation.** The 90% point for 54 degrees of freedom: a chi-squared variable with 54 degrees of freedom exceeds 67.7 with probability 10%; rise of the misfit at 2.0 s, whole record: 23

## 12. Networks with error bars

**In short.** Networks can state the noise, the missing knowledge, or both. Ensembles, dropout, and Bayesian networks produce the second part by varying the weights, and each sees only the differences that its own variation creates. An error that all versions share is invisible to them. Their intervals have to be tested like any others.

### Networks as fits

A network trained with the squared error is a least-squares fit, with all the conditions of Section 1. Weight decay acts like a prior on the weights. What is different is the size. With more weights than data, many settings explain the data equally well, and the single weights are not identifiable. This does not matter in itself: what counts is the spread of the *predictions* over all these settings.

| Method                                            | What is varied                                   | What the spread does not contain                                 |
|:--------------------------------------------------|:-------------------------------------------------|:-----------------------------------------------------------------|
| Network with two outputs, mean and noise          | nothing, the noise is learned from the residuals | missing knowledge, hidden errors of the model                    |
| Ensemble: several trainings from different starts | the start, sometimes the data                    | errors shared by all members                                     |
| Dropout at prediction                             | a random part of the units is switched off       | everything beyond this pattern, whose strength the user sets     |
| Bayesian network by sampling or a stand-in        | the weights, according to prior and data         | peaks not visited, correlations not in the family, a wrong model |
| Laplace approximation                             | the weights around the trained point             | other peaks, a wrong model                                       |
| Conformal interval                                | nothing, it uses measured errors                 | the reason of the error, and new kinds of patients               |

The first row gives the noise part of Section 7, if the network has room and data to learn it. Kendall and Gal point out its blind spot: cases far from the training data cannot be recognised by the noise part alone [Kendall and Gal 2017, Section 1 Introduction]. The next four rows supply the knowledge part. Psaros and colleagues describe ensembles as a search for several minima of the loss [Psaros et al. 2022, Section 4.2 Ensembles], where Bayesian methods approximate the posterior instead. Gal and Ghahramani showed that dropout is more than a trick of training: it can be read as the fit of a stand-in to the posterior of a certain random function, a deep Gaussian process [Gal and Ghahramani 2015, Section 3 Dropout as a Bayesian Approximation]. It therefore inherits the limits of Section 9.

### What agreement shows

Suppose that each member of an ensemble errs by a common part $b$, which comes from the same data and the same wrong equation, and by an own part with the standard deviation $s$. The spread of the members estimates $s$. The mean of ten members errs by about $b$, because the own parts average out. If $b$ is 5 mmHg and $s$ is 1 mmHg, the members agree within about 1 mmHg and are all wrong by about 5 mmHg. This is Section 4 once more: shared errors do not average out, and the spread does not show them.

> **Calculation.** Error of the mean of ten members: own parts: 1 / √10 = 0.3 mmHg; with the shared part: √(5² + 0.3²) = 5.0 mmHg

The shared part can be large far from the data, where all members continue the curve by the habits of the same architecture. The members may diverge there, which is the hoped-for warning, or continue alike. Neither is guaranteed.

Nor does a perfect calculation help if the model is wrong. Lakshminarayanan and colleagues point this out for Bayesian averaging: even the exact version need not be robust when the model does not fit the new domain [Lakshminarayanan et al. 2016, Section 1 Introduction].

Therefore the same test applies to every row of the table: new cases with known answers, in the region of use, a count of the hits with its interval, and the width. If the intervals are too narrow, they can be stretched by a factor, and conformal prediction chooses this factor with the guarantee of Section 6, which is an average and needs exchangeable cases. The lecture on uncertainty in physics-informed learning compares the methods on equations and operators (**pn5**, sections 5 to 7). A neighbouring lecture carries uncertain inputs through a clotting model (**t5**, section 4).

**To remember.** The spread of an ensemble or of a Bayesian network measures disagreement among the versions tried. Whether it covers the real error has to be measured on new cases.

### Reading a stated certainty

The questions of the lecture, in the order in which they can be put to a paper:

1.  What is the target of the interval: a parameter, a mean, a new value, or a whole curve?
2.  Which assumptions produced it? Independent errors, known noise, one peak, a right model?
3.  Was its coverage counted, on how many independent cases, and in which population?
4.  How wide is it, and how does coverage differ between groups?
5.  Which errors can it not contain?

## Summary

A list of imperfect measurements does not give one answer. It gives a set of candidates, and the likelihood says how well each explains the data. For independent, normal errors of equal size, the best candidate is the least-squares fit. A prior adds earlier knowledge, and it decides the answer where data are weak.

The curvature of the misfit gives the error bar, if the spread is small and the other unknowns are left free. The bar fails in typical ways. Noise that persists usually moves the estimate further from the truth, while the bar stays short, and more samples in the same time hardly help. A wrong curve lets it contract around a wrong value. A short record can leave an interval without an end, which the profile shows and the usual formula hides.

An interval is a promise about a stated target. Its coverage can be counted, and the count has an error bar too. Conformal prediction reaches a promised coverage without a right model, on average over exchangeable cases. It promises nothing for a single patient or for a hospital with other patients.

Noise and missing knowledge add to the total variance. An error of the model has no term of its own, and a good fit does not exclude it. Sampling, stand-ins, and weights make the calculations possible. The usual warning signs of sampling and weights ($\hat R$ and the effective number) can show a failure without being able to exclude one, and the objective of a stand-in does not show what it has lost. The same holds for the spread of an ensemble.

**To remember.** Every error bar answers the question “how far could the truth be, *if* …”. Read the condition first, then the number, and then look for the count that tested it.

## Open questions

- **Intervals without assumptions for dependent cases.** The simple argument of conformal prediction needs exchangeable cases. Beats of one patient, or patients followed in time, are not exchangeable, and extensions pay with weaker promises or further assumptions.
- **Coverage for the single patient.** It cannot be guaranteed without assumptions for every kind of input. Which weaker promise, for groups or for similar patients, serves a clinical decision best is not settled.
- **The error of the model.** No general method measures the distance between a family of models and reality from the data used for the fit alone. Comparisons with other models or instruments give partial answers.
- **Uncertainty of large networks.** A network has so many equivalent weight settings that no chain can visit all. It is unclear which parts of the exact posterior matter for the predictions, and so what a good approximation would have to keep.

## Check yourself

1.  A cooling cup. A thermometer shows the temperature above that of the room. The model is $y = A e^{-t/\tau}$ with a known start $A = 60$ °C. You take one reading at $t = 10$ minutes, with an error of 1 °C (standard deviation): 36.4 °C. Estimate $\tau$ and its 90% interval. At which time would one reading be most useful?

From $36.4 = 60\,e^{-10/\tau}$ follows $\tau = 10/\ln(60/36.4) = 20.0$ minutes. The sensitivity is $A\,t\,e^{-t/\tau}/\tau^2 = 60\cdot10\cdot0.607/400 = 0.91$ °C per minute, so the standard error is $1/0.91 = 1.1$ minutes, and the 90% interval is about 18.2 to 21.8 minutes. The sensitivity $t\,e^{-t/\tau}$ is largest at $t = \tau$. A reading after about 20 minutes would reduce the standard error to 0.9 minutes. This needs a guess of $\tau$ beforehand.

> **Calculation.** Cooling cup: 10 / ln(60/36.4) = 20.0 minutes; sensitivity at 10 minutes: 60 × 10 × e^(−0.5) / 20² = 0.91 °C per minute, standard error 1.1 minutes; 1.645 × 1.1 = 1.8 minutes; at 20 minutes: 1.10 °C per minute, standard error 0.9 minutes

2.  A friend measures the same cup 100 times within one second and reports an error 10 times smaller. What do you ask?

Whether the errors of the 100 readings are independent. A thermometer that reads 0.5 °C too high does so in all of them, and the mean keeps this error. Within one second even a slow fluctuation hardly changes. The 100 readings show the fast part of the noise only.

3.  A prior says 1.2 ± 0.1 s, a measurement says 2.0 ± 0.1 s (standard deviations). What does the formula give, and what do you conclude?

Equal weights give 1.6 s with a standard deviation of 0.07 s. The two sources differ by 0.8 s, and the expected difference has a standard deviation of 0.14 s. They contradict each other at more than five standard deviations. One of them is wrong, this person does not belong to the group described by the prior, or a standard deviation is stated too small. If, for example, the noise persists as in Section 4, the error of the measurement can be 2.7 times as large, and the distance is then 2.8 standard deviations. The narrow result in the middle is a product of the formula.

> **Calculation.** Two sources in conflict: combined: 0.1 / √2 = 0.07 s; difference: 0.8 / √(0.1² + 0.1²) = 5.7 standard deviations

> **Calculation.** The same conflict with a larger error of the measurement: 0.8 / √(0.1² + 0.27²) = 2.8

4.  You have 39 calibration patients and want 90% intervals. Which score do you take? What is the coverage on average? Would it also hold for children, if all 39 were adults?

The rank is $\lceil 40 \times 0.9\rceil = 36$, the 36th smallest score, and the coverage is $36/40 = 90\%$ on average over calibration sets and patients like these. For children it need not hold, since they are not exchangeable with the adults. No weight repairs this, because the calibration set contains no child.

> **Calculation.** Rank for 39 cases: (39 + 1) × 0.9 = 36; 36 / 40 = 90%

5.  A network’s 90% intervals contained the truth in 45 of 50 new patients. A colleague says: “So they are right for each patient with 90%.” Correct the sentence.

First, 45 of 50 has a Wilson interval of 81 to 95%, so the coverage is known only roughly. Second, the count is an average over these patients. It can hide a group with a much lower share. Third, it holds for patients like the 50. For one patient, the interval contains the truth or not.

> **Calculation.** Wilson interval for 45 of 50, 90%: 81% to 95%

6.  Two chains give means of 1.20 and 1.90 with a spread of 0.05 within each. A third analyst runs four chains from the first best fit and gets $\hat R = 1.00$. Whom do you believe?

The first two chains show at least two regions of good candidates, or chains that have not settled. The four chains started at the same place, so their agreement does not answer the question. One would start chains in both regions, compare the heights of the posterior there, and look for a reason in the model, for example two parameter sets with the same output.

7.  An ensemble of ten networks predicts a pressure of 72 ± 1 mmHg. The measured value is 80 mmHg, with a sensor error of 2 mmHg (both are standard deviations). Which of these can explain the difference: persistent sensor error, a wrong equation in the loss, too few training cases, chance?

Chance is unlikely: the difference of 8 mmHg compares with $\sqrt{1^2+2^2} = 2.2$ mmHg. The other three remain possible. A sensor offset, a wrong equation, and missing cases each act on all ten networks or on the measurement, and none of them has to appear in the spread of the ensemble. A second instrument, a model with another equation, or predictions for similar cases that were in the training data would help to separate them. None of these tests is decisive alone: another equation can also agree with the measured value by chance.

8.  You follow a dye that disappears from the blood and want its rate of decay $k$. The profile of $k$ has its lowest value, 12.0, at 0.5 per minute. Toward smaller rates it crosses 14.7 at 0.2 per minute. Toward larger rates it rises and levels off at 13.5. Read off the 90% interval, and say what you would measure next (invented numbers).

The limit is $12.0 + 2.7 = 14.7$. The lower end is 0.2 per minute, and there is no upper end, since the profile stays at 1.5 above its minimum. The data exclude a slow decay and not a fast one. Probably the dye had nearly disappeared by the second sample, so more samples at early times are needed. More samples at late times would add little. A program that prints $0.5 \pm$ something would hide this.

> **Calculation.** Profile of the dye: limit 12.0 + 2.7 = 14.7; 13.5 − 12.0 = 1.5, below 2.7 and below the limit of 1.64 for 80%

9.  You have 100 weighted calibration cases: 90 with the weight 0.5 and 10 with the weight 5.5. What is their effective number? Would a larger number prove that the weighting is right?

The sum of the weights is $45 + 55 = 100$ and the sum of their squares $22.5 + 302.5 = 325$, so the effective number is $100^2/325 = 31$. Ten cases carry more than half of the weight. A larger number would prove little. It does not notice a kind of case that is missing in the calibration set, and it does not test whether the weights themselves are right.

> **Calculation.** Effective number of 100 weighted cases: sum 90 × 0.5 + 10 × 5.5 = 100; sum of the squares 90 × 0.25 + 10 × 30.25 = 325; 100² / 325 = 31

## Limits of the evidence

The record, the patients, the errors of the network, and the two hospitals are invented. The record was chosen among many simulated ones, because its whole length gives an ordinary fit and its first tenth of a second gives an interval without an upper end. The shares for refits, coverage, and open intervals come from 20,000 simulated records each, and the comparison of two priors from 2,000. All have one true curve and normal noise of a known size. They would differ for other curves, noise levels, and record lengths. The coverage with the wrong curve uses 20,000 records at 100 samples a second and 4,000 at the higher rates. The results on chains, those of Hamiltonian Monte Carlo included, rest on one run for each setting, those on weighted draws on 200 repetitions with one record. They are observations in this example and not laws. The formulas of Sections 1 to 3 and the argument of Section 6 are general within their stated conditions.

The basic results on likelihood, least squares, Bayes’ rule, the delta method, the Metropolis rule, and the Wilson interval are standard statistics. They are derived or explained here without a source. The notes name sources for statements that go beyond this. We have no source at hand for the history of these methods, for the original definition of $\hat R$, for the Wilson interval, for resampling in blocks, for the Cramér-Rao bound, or for the limits 2.7, 4.6, and 67.7 of the misfit.

The lecture does not treat hypothesis tests (**M8**), processes that change at random in time, hierarchical models of many patients, Gaussian processes, or conformal prediction for time series. The numbers say nothing about the measurement or treatment of real patients.

Sources and what they support

| Source                                                                                                                                                                                                     | Used for                                                   | Kind                        |
|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------|:----------------------------|
| Ly and colleagues (Ly et al. 2017)                                                                                                                                                                         | normal spread of estimates for many data                   | tutorial                    |
| Morey and colleagues (Morey et al. 2016)                                                                                                                                                                   | meaning of a confidence interval                           | argument with examples      |
| Angelopoulos and Bates (Angelopoulos and Bates 2021)                                                                                                                                                       | conformal prediction, its guarantee and limits             | tutorial with proofs        |
| Vovk (Vovk 2012)                                                                                                                                                                                           | coverage for a fixed calibration set and for single inputs | theorems                    |
| Tibshirani and colleagues (Tibshirani et al. 2019)                                                                                                                                                         | weights for changed inputs                                 | theorem and simulation      |
| Hüllermeier and Waegeman (Hüllermeier and Waegeman 2019), Kendall and Gal (Kendall and Gal 2017), Depeweg and colleagues (Depeweg et al. 2017)                                                             | kinds of uncertainty                                       | survey, method papers       |
| Betancourt (Betancourt 2017), Neal (Neal 2012), Sanz-Alonso and Al-Ghattas (Sanz-Alonso and Al-Ghattas 2024)                                                                                               | sampling and its checks                                    | tutorials and lecture notes |
| Blei and colleagues (Blei et al. 2016)                                                                                                                                                                     | variational inference                                      | review                      |
| Elvira and colleagues (Elvira et al. 2018), Agapiou and colleagues (Agapiou et al. 2015)                                                                                                                   | effective number of weighted draws                         | derivation and analysis     |
| Wieland and colleagues (Wieland et al. 2021), Wanika and colleagues (Wanika et al. 2024)                                                                                                                   | identifiability and profiles                               | reviews                     |
| Daxberger and colleagues (Daxberger et al. 2021), Gal and Ghahramani (Gal and Ghahramani 2015), Lakshminarayanan and colleagues (Lakshminarayanan et al. 2016), Psaros and colleagues (Psaros et al. 2022) | networks with error bars                                   | method papers, review       |

## Further reading

- **Ly and colleagues** (Ly et al. 2017) explain the Fisher information with simple examples.
- **Morey and colleagues** (Morey et al. 2016) discuss what confidence intervals do not say.
- **Angelopoulos and Bates** (Angelopoulos and Bates 2021) introduce conformal prediction with short programs.
- **Hüllermeier and Waegeman** (Hüllermeier and Waegeman 2019) survey the two kinds of uncertainty in machine learning.
- **Betancourt** (Betancourt 2017) explains Hamiltonian Monte Carlo with pictures instead of proofs.
- **Blei and colleagues** (Blei et al. 2016) review variational inference for statisticians.
- **Wieland and colleagues** (Wieland et al. 2021) show identifiability on small biological models.
- **Psaros and colleagues** (Psaros et al. 2022) compare methods for networks that solve equations.

Lectures that build on this one: **pn1**, **pn5**, and **fm3** (learned models with physics), **hc1** (networks for the circulation), **t3**, **t5**, and **t11** (clotting), and **cm9** (models of the circulation with measured data). The neighbouring lecture **M8** judges the results of whole studies, and **M9** treats problems whose solution reacts too strongly to noise.

## References

- Agapiou et al. 2015. Importance Sampling: Intrinsic Dimension and Computational Cost. https://arxiv.org/abs/1511.06196
- Angelopoulos and Bates 2021. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. https://arxiv.org/abs/2107.07511
- Betancourt 2017. A Conceptual Introduction to Hamiltonian Monte Carlo. https://arxiv.org/abs/1701.02434
- Blei et al. 2016. Variational Inference: A Review for Statisticians. https://arxiv.org/abs/1601.00670
- Daxberger et al. 2021. Laplace Redux -- Effortless Bayesian Deep Learning. https://arxiv.org/abs/2106.14806
- Depeweg et al. 2017. Decomposition of Uncertainty in Bayesian Deep Learning for Efficient and Risk-sensitive Learning. https://arxiv.org/abs/1710.07283
- Elvira et al. 2018. Rethinking the Effective Sample Size. https://arxiv.org/abs/1809.04129
- Gal and Ghahramani 2015. Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. https://arxiv.org/abs/1506.02142
- Hüllermeier and Waegeman 2019. Aleatoric and Epistemic Uncertainty in Machine Learning: An Introduction to Concepts and Methods. https://arxiv.org/abs/1910.09457
- Kendall and Gal 2017. What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?. https://arxiv.org/abs/1703.04977
- Lakshminarayanan et al. 2016. Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. https://arxiv.org/abs/1612.01474
- Ly et al. 2017. A Tutorial on Fisher Information. https://arxiv.org/abs/1705.01064
- Morey et al. 2016. The fallacy of placing confidence in confidence intervals. https://pmc.ncbi.nlm.nih.gov/articles/PMC4742505/
- Neal 2012. MCMC using Hamiltonian dynamics. https://arxiv.org/abs/1206.1901
- Psaros et al. 2022. Uncertainty Quantification in Scientific Machine Learning: Methods, Metrics, and Comparisons. https://arxiv.org/abs/2201.07766
- Sanz-Alonso and Al-Ghattas 2024. A First Course in Monte Carlo Methods. https://arxiv.org/abs/2405.16359
- Tibshirani et al. 2019. Conformal Prediction Under Covariate Shift. https://arxiv.org/abs/1904.06019
- Vovk 2012. Conditional validity of inductive conformal predictors. https://arxiv.org/abs/1209.2673
- Wanika et al. 2024. Structural and practical identifiability analysis in bioengineering: a beginner’s guide. https://jbioleng.biomedcentral.com/counter/pdf/10.1186/s13036-024-00410-x
- Wieland et al. 2021. On structural and practical identifiability. https://arxiv.org/abs/2102.05100
