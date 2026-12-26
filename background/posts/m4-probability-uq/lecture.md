# Probability, inference and uncertainty

Source: https://xserban.github.io/folia/background/posts/m4-probability-uq/ · Version 0.3 (2026-12-12) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, §5, ¶3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*The introduction may be added in later versions.*

## Reader’s guide

| Lecture | Sections       | Pointer                                              |
|---------|----------------|------------------------------------------------------|
| pn1     | S7             |                                                      |
| pn2     | S1, S5         | burn-in (S5)                                         |
| pn3     | S1             | Gauss–Newton matrix                                  |
| pn4     | S5             | Monte Carlo estimates                                |
| pn5     | S1-S7          | the running example is pn5’s pressure decay          |
| pn6     | S2, S3         |                                                      |
| fm1     | S7             |                                                      |
| fm3     | S1, S2, S5     | direction of the KL divergence (S5)                  |
| fm4     | S1, S5         |                                                      |
| t1      | S7             |                                                      |
| t3      | S1, S5-S7      |                                                      |
| t5      | S2-S6          |                                                      |
| t9      | S6             | training range (S6), and the Sobol index hover in S7 |
| t6      | S2             | Wilson interval                                      |
| t7      | S2, S4, S5     | random-effects prediction interval in M8 S7          |
| t8      | S2, S3         | error budgets in M8 S6                               |
| cm9     | S1, S2, S5, S7 | random-walk Metropolis (S5)                          |

## S1. Likelihood, posterior and the local toolkit: MAP, Laplace, Fisher, delta method

**In short.** A likelihood scores how well each parameter value explains the data, and Bayes’ rule combines it with a prior into a posterior distribution over the parameters. Near its peak the posterior is close to a Gaussian whose covariance is the inverse curvature of the negative log posterior. For Gaussian noise and a weak prior that curvature is approximately the Fisher information, which gives standard deviations for the parameters and, by the delta method, for anything computed from them.

M4 follows pn5’s diastolic pressure decay throughout. During diastole the excess arterial pressure falls as $P_e(t) = P_{e,0}\,e^{-t/\tau_{\mathrm{WK}}}$, with time constant $\tau_{\mathrm{WK}} = R_aC_a$, resistance times compliance (the Windkessel model of pn5 and M5). The numbers are pn5’s: $P_{e,0} = 90$ mmHg, $\tau_{\mathrm{WK}} = 1.60$ s, and $n = 56$ samples $y_i$ at $t_i = 0, 0.01, \dots, 0.55$ s, each with Gaussian noise of known standard deviation $\sigma = 2.06$ mmHg. Each section draws fresh noise. We write $u(t;\mathbf m)$ for the model’s prediction with parameters $\mathbf m = (P_{e,0}, \tau_{\mathrm{WK}})$, as in M1 S9. Which values of $\mathbf m$ do the samples support, and how precisely?

### Likelihood, prior and posterior

The likelihood $p(D\mid\mathbf m)$ is the probability density of the observed data $D = (y_1, \dots, y_n)$, as a function of the parameters. If $y_i = u(t_i;\mathbf m) + \varepsilon_i$ with independent $\varepsilon_i \sim N(0, \sigma^2)$, then (ours) $$
-\log p(D\mid\mathbf m) = \frac{\chi^2(\mathbf m)}{2} + \frac n2\log(2\pi\sigma^2) , \qquad \chi^2(\mathbf m) = \sum_{i=1}^n \frac{\bigl(y_i - u(t_i;\mathbf m)\bigr)^2}{\sigma^2} ,
$$ so maximising the likelihood is weighted least squares. A prior $p(\mathbf m)$ states what is plausible before the data are seen. Bayes’ rule gives the posterior $$
p(\mathbf m\mid D) = \frac{p(D\mid\mathbf m)\,p(\mathbf m)}{p(D)} , \qquad p(D) = \int p(D\mid\mathbf m)\,p(\mathbf m)\,d\mathbf m ,
$$ where the evidence, or marginal likelihood, $p(D)$ makes the posterior integrate to one (Psaros et al., text read). A prediction of a new observation $y_*$ at time $t_*$ averages over the posterior, $p(y_*\mid t_*, D) = \int p(y_*\mid t_*, \mathbf m)\,p(\mathbf m\mid D)\,d\mathbf m$, the posterior predictive (Psaros et al. and Daxberger et al., text read). This is Bayesian inference. For a network, the weights $\theta$ take the place of $\mathbf m$.

### MAP estimate and Tikhonov regularisation

The maximum a posteriori (MAP) estimate $\hat{\mathbf m}$ maximises the posterior. Since $p(D)$ does not depend on $\mathbf m$, it minimises $\chi^2/2 - \log p(\mathbf m)$. With a Gaussian prior $N(\mathbf m_0, \Sigma_0)$, $-\log p(\mathbf m) = \tfrac12(\mathbf m - \mathbf m_0)^{\top}\Sigma_0^{-1}(\mathbf m - \mathbf m_0) + \text{const}$, so the MAP estimate minimises $$
\frac{\chi^2(\mathbf m)}{2} + \frac12(\mathbf m - \mathbf m_0)^{\top}\Sigma_0^{-1}(\mathbf m - \mathbf m_0) ,
$$ the Tikhonov (ridge) regularisation of the least-squares problem (ours). Weight decay in deep learning, added to a loss summed over the data, is this penalty with $\mathbf m_0 = 0$ and $\Sigma_0 = \lambda^{-1}I$, and the trained weights are then a MAP estimate (Daxberger et al., text read). A flat prior gives back the maximum-likelihood estimate.

### Laplace approximation and Fisher information

The Laplace approximation expands $-\log p(\mathbf m\mid D)$ to second order around $\hat{\mathbf m}$, where its gradient vanishes, so the posterior becomes the Gaussian $N(\hat{\mathbf m}, A^{-1})$, with $A$ the Hessian of the negative log posterior at the MAP (Daxberger et al. and Psaros et al., text read), provided $A$ is positive definite (ours). This holds because the negative log density of a multivariate Gaussian $N(\boldsymbol\mu, \Sigma)$ is the quadratic $\tfrac12(\mathbf m - \boldsymbol\mu)^{\top}\Sigma^{-1}(\mathbf m - \boldsymbol\mu)$ plus a constant.

With the Jacobian $J_{ij} = \partial u(t_i;\mathbf m)/\partial m_j$, the Hessian of the negative log-likelihood is (ours) $$
\nabla^2\frac{\chi^2}{2} = \frac{J^{\top}J}{\sigma^2} - \sum_{i=1}^n \frac{y_i - u(t_i;\mathbf m)}{\sigma^2}\,\nabla^2_{\mathbf m} u(t_i;\mathbf m) .
$$ At the true parameters the residuals $y_i - u(t_i;\mathbf m)$ have mean zero, so the expected Hessian is the first term. The Fisher information is the expected outer product of the score, the gradient of the log-likelihood, over data drawn at the same $\mathbf m$, and under mild regularity conditions it equals minus the expected Hessian of the log-likelihood (Ly et al., text read). For Gaussian noise, therefore (ours), $$
F = \frac{J^{\top}J}{\sigma^2} ,
$$ the Gauss–Newton matrix: the Hessian without its residual term. Daxberger et al. use it as the default curvature for networks (text read), and pn3 meets it in training.

For a model linear in $\mathbf m$ the residual term vanishes, $-\log p(\mathbf m\mid D)$ is exactly quadratic, and the Laplace Gaussian is the exact posterior, with covariance $(F + \Sigma_0^{-1})^{-1}$ under the Gaussian prior and $F^{-1}$ under a flat prior. $F^{-1}$ is then also the covariance of the least-squares estimate over repeated data sets (ours). For a nonlinear model, $A^{-1}$ approximates the posterior covariance for the data at hand, while $F^{-1}$ at the true parameters is the large-sample covariance of the maximum-likelihood estimate, an approximation that a finite $n$ may not support (Ly et al., text read). They agree when the prior is weak and the model is nearly linear over the width of the posterior. By the Cramér–Rao bound, no unbiased estimator of $m_j$ has a variance below $(F^{-1})_{jj}$, though the maximum-likelihood estimate is in general not unbiased (Ly et al., text read).

### The toy’s Fisher matrix

At the true parameters, $F^{-1}$ gives (ours):

| Quantity                   |           Value |
|----------------------------|----------------:|
| $\mathrm{sd}(\tau_{\mathrm{WK}})$                    | 0.0576 s (3.6%) |
| $\mathrm{sd}(P_{e,0})$                    |      0.589 mmHg |
| correlation $\rho$        |         $-0.835$ |
| $\mathrm{sd}(\tau_{\mathrm{WK}})$ with $P_{e,0}$ known |        0.0317 s |

The negative correlation is a trade: a slightly higher start and a slightly faster decay fit almost as well. Knowing $P_{e,0}$ narrows $\tau_{\mathrm{WK}}$ by the factor $1/\sqrt{1 - \rho^2} = 1.8$: a Gaussian component has variance $\Sigma_{jj}$ with the others unknown and $1/(\Sigma^{-1})_{jj}$, here $1/F_{\tau\tau}$, with them known. Least-squares refits of 2,000 simulated data sets have standard deviations 0.586 mmHg and 0.0574 s, within Monte Carlo error (about 0.009 mmHg) of the Fisher values. For one simulated trace with a flat prior, the grid-computed posterior standard deviation of $\tau_{\mathrm{WK}}$ is within 1.2% of the Laplace value (ours): over the width of its posterior the toy is close to linear.

### Delta method and linearised predictive

A quantity $g(\mathbf m)$ computed from the parameters inherits their uncertainty. Linearising $g$ around the estimate gives the delta method (standard background, not read), $$
\mathrm{Var}(g) \approx \nabla g^{\top}\,\Sigma\,\nabla g ,
$$ with $\nabla g$ taken at $\hat{\mathbf m}$. Taking $\Sigma = F^{-1}$ gives, for a weak prior, the variance of $g(\hat{\mathbf m})$ over repeated data sets, and $\Sigma = A^{-1}$ the posterior variance of $g(\mathbf m)$ for the data at hand. S2 builds on the difference. For the compliance $C_a = \tau_{\mathrm{WK}}/R_a$ with $R_a = 1.00$ mmHg·s/mL known, $\mathrm{sd}(C_a) = \mathrm{sd}(\tau_{\mathrm{WK}})/R_a = 0.0576$ mL/mmHg, and the delta method is exact here since $g$ is linear (ours). Taking $g = u(t_*;\mathbf m)$ gives the linearised variance $\nabla_{\mathbf m}u^{\top}A^{-1}\nabla_{\mathbf m}u$ of the fitted curve, the formula Psaros et al. use for networks (text read), and a new observation adds the noise, $\sigma^2 + \nabla_{\mathbf m}u^{\top}A^{-1}\nabla_{\mathbf m}u$ (Daxberger et al., text read). In the toy, with $A \approx F$ at the true parameters, the fitted curve at $t_* = 0.28$ s has standard deviation 0.28 mmHg, so a new sample there has 2.08 mmHg against the noise 2.06 (ours). S4 splits such a predictive variance into its parts.

When a linearisation is in doubt, the bootstrap reads the uncertainty from refits to resampled data (standard background, not read).

**References for this section.**

- A. Ly, M. Marsman, J. Verhagen, R. Grasman, and E.-J. Wagenmakers, *A tutorial on Fisher information*, arXiv:1705.01064 (version 2), 2017 (CC BY-NC-SA 4.0). Text read for the definition of the Fisher information as the expected outer product of the score and its equivalence with minus the expected Hessian, the Fisher information matrix, the asymptotic normality of the maximum-likelihood estimate with its finite-sample caveat, and the Cramér–Rao bound with the inverse Fisher matrix and its remark that the maximum-likelihood estimate is in general not unbiased.
- E. Daxberger, A. Kristiadi, A. Immer, R. Eschenhagen, M. Bauer, and P. Hennig, *Laplace Redux: effortless Bayesian deep learning*, NeurIPS 2021, arXiv:2106.14806 (version 3). Text read for weight decay as a Gaussian prior and trained weights as a MAP estimate, the Laplace approximation and its Gaussian form, the Gauss–Newton curvature as the default for networks, and the predictive distribution with the linearised network.
- A. F. Psaros, X. Meng, Z. Zou, L. Guo, and G. E. Karniadakis, *Uncertainty quantification in scientific machine learning: methods, metrics, and comparisons*, arXiv:2201.07766 (version 1), 2022 (CC BY 4.0). Text read for Bayes’ rule, the evidence, the posterior predictive integral, the Laplace approximation, and the linearised epistemic variance.
- Standard background, not read for this lecture: the multivariate Gaussian density, the delta method, and the bootstrap.
- Ours: the negative log-likelihood as half the weighted sum of squares, the MAP estimate as Tikhonov regularisation, the Hessian of the weighted sum of squares and the Fisher matrix $J^{\top}J/\sigma^2$ for Gaussian noise, exactness of the Laplace approximation for a linear model, the proviso that $A$ be positive definite, the marginal against conditional variance of a Gaussian component, the component reading of the Cramér–Rao bound, the toy’s Fisher numbers, refits, and grid posterior, the two readings of the delta formula, the delta-method example, and the predictive numbers; all checked by script.

## S2. Intervals and coverage

**In short.** An interval promises to contain its target in a stated fraction of cases, its coverage. Confidence, prediction, and credible intervals differ in their target, and the kinds of coverage in what the fraction averages over. A simulation checks the promise, with a binomial error.

### Quantiles and three kinds of interval

The quantile of a distribution at level $\gamma$ is the smallest value that at least a fraction $\gamma$ of it does not exceed. In a sample of $n$ values the $\lceil\gamma n\rceil$-th smallest, an order statistic, plays this role. A central interval at level $1 - \alpha$ runs from the $\alpha/2$ to the $1 - \alpha/2$ quantile, and the miscoverage $\alpha$ is the fraction of cases it may miss (standard background, not read). For a Gaussian at 95% it is the mean plus or minus 1.96 standard deviations, 1.96 being the 97.5% quantile of the standard normal, and t8’s coverage factor of 2 gives 95.4% (ours).

A confidence interval targets a fixed parameter. Morey et al. define it through its procedure: a 95% confidence procedure gives intervals that contain the true value in 95% of repeated samples, whatever that value is, while one computed interval carries no probability of its own (text read). An estimate from random data is itself random. Its standard deviation over repeated data sets is its standard error. A prediction interval targets a new observation, so it must also hold that observation’s noise (both standard background, not read). A credible interval holds a stated mass of the posterior distribution (S1). It contains the parameter with that probability given the prior and the data (Morey et al., text read), but it promises no coverage at a fixed true value.

In the running example, with $\sigma$ known, the Wald interval $\hat\tau_{\mathrm{WK}} \pm 1.96\,\mathrm{sd}(\hat\tau_{\mathrm{WK}})$, with the standard error from S1’s inverse Fisher matrix at the estimate, is the approximate confidence interval that Ly et al. build from Fisher information (text read). It contains the true $\tau_{\mathrm{WK}}$ in 94.8% of 4,000 simulated data sets (ours). The prediction interval for a new sample, $\hat P_e(t) \pm 1.96\sqrt{\sigma^2 + \sigma_{\mathrm{fit}}^2(t)}$, with $\sigma_{\mathrm{fit}}^2(t)$ the linearised variance of the fitted curve $\hat P_e(t) = u(t;\hat{\mathbf m})$ (S1), contains the new sample in 95.0% of cases over the 56 times, the curve’s confidence interval in 28% (ours). With a prior flat in $(P_{e,0}, \tau_{\mathrm{WK}})$ the central 95% credible interval nearly coincides with the Wald interval (S1). Their ends differ by about a fifth of a standard deviation, from the model’s curvature in $\tau_{\mathrm{WK}}$ (ours).

### Kinds of coverage

Marginal coverage averages over the data that set the interval, the new input, and its outcome. Input-conditional coverage, for each fixed input, cannot be guaranteed without assumptions on the distribution, though a correct model can give it (ours), whereas group-conditional coverage, for each predefined group, can be reached by calibrating each group separately (all three: Angelopoulos and Bates, text read). Calibration-conditional coverage is the coverage given one calibration set. It varies from set to set around the marginal coverage, which is its mean (ours), and S3 gives its distribution. Vovk’s training-conditional validity, an $(\epsilon, \delta)$ guarantee, asks that it be at least $1 - \epsilon$ with probability at least $1 - \delta$ (text read).

For a band over times or locations, pointwise coverage holds at each point separately and simultaneous coverage for the whole output at once. Simultaneous coverage implies pointwise coverage, but not the reverse (ours). The running example’s 95% band $\hat P_e(t) \pm 1.96\,\sigma_{\mathrm{fit}}(t)$ contains the true curve at a given time in 95.0% of 2,000 data sets on average, but the whole curve in only 86.6%. To first order the curve’s error is $\nabla_{\mathbf m}u^{\top}\mathbf d$, with $\mathbf d = \hat{\mathbf m} - \mathbf m$, and by the Cauchy–Schwarz inequality the whole curve lies inside the band $\hat P_e(t) \pm 2.45\,\sigma_{\mathrm{fit}}(t)$ whenever $\mathbf d^{\top}F\mathbf d \le 2.45^2$. This quantity approximately follows the chi-squared distribution with two degrees of freedom, that of a sum of two squared independent standard normals, whose 95% quantile is $5.99 < 2.45^2$, so the band covers at least 95% of whole curves, 95.3% in the simulation (ours).

A calibration plot repeats the check at every nominal level, plotting the observed against the nominal fraction (Psaros et al., text read). With $\sigma$ assumed half its true value, the running example’s over-confident central intervals fall below the diagonal at every level, and the nominal 95% interval for $\tau_{\mathrm{WK}}$ covers in 67% of data sets (ours). pn5 §6 treats recalibration.

### Checking coverage by simulation

To check a coverage claim, simulate $N$ independent data sets from a known truth, build the interval in each, and count the $N_{\mathrm{in}}$ that contain the target. With true coverage $c$, each run hits with probability $c$ (variance $c(1 - c)$), so the count $N_{\mathrm{in}}$ is binomial and the observed coverage $\hat c = N_{\mathrm{in}}/N$ has the Monte Carlo standard error $\sqrt{c(1 - c)/N}$ (standard background, not read). For $N = 4{,}000$ and $c = 0.95$ this is 0.0034, so the observed 0.948 lies within one standard error of 0.95 and the over-confident 0.67 about 80 such standard errors away (ours). Counting the 56 times of one simulated curve as 56 independent runs, though they share one fit, understates the error of the mean pointwise coverage about fivefold (ours).

With few runs or a coverage near one, $\hat c \pm 1.96\sqrt{\hat c(1 - \hat c)/N}$ is a poor interval for $c$, with zero width when every run succeeds. The Wilson interval (standard background, not read) puts the candidate $c$, not $\hat c$, into the standard error: it collects every $c$ within $1.96\sqrt{c(1 - c)/N}$ of $\hat c$, and solving the quadratic gives (ours)

$$
\frac{N_{\mathrm{in}} + 1.96^2/2}{N + 1.96^2} \pm \frac{1.96}{N + 1.96^2}\sqrt{\frac{N_{\mathrm{in}}(N - N_{\mathrm{in}})}{N} + \frac{1.96^2}{4}} .
$$

For $N = 20$ and $c = 0.95$ the first interval contains $c$ in 64% of experiments, the Wilson interval in 92% (ours). t6 reports a Wilson interval.

**References for this section.**

- R. D. Morey, R. Hoekstra, J. N. Rouder, M. D. Lee, and E.-J. Wagenmakers, *The fallacy of placing confidence in confidence intervals*, Psychonomic Bulletin & Review 23 (2016) 103-123, doi:10.3758/s13423-015-0947-8 (CC BY 4.0). Text read for the definition of a confidence procedure by repeated sampling, the distinction between a procedure and a computed interval, and the reading of a credible interval with its need for a prior.
- A. N. Angelopoulos and S. Bates, *A gentle introduction to conformal prediction and distribution-free uncertainty quantification*, arXiv:2107.07511 (version 6). Text read for marginal coverage, the impossibility of input-conditional coverage in general and the condition (an arbitrary continuous distribution) under which the impossibility holds, and group-balanced coverage by separate calibration.
- V. Vovk, *Conditional validity of inductive conformal predictors*, arXiv:1209.2673 (version 2). Text read for training-conditional validity as an $(\epsilon, \delta)$ guarantee on the coverage given the training set.
- A. Ly, M. Marsman, J. Verhagen, R. Grasman, and E.-J. Wagenmakers, *A tutorial on Fisher information*, arXiv:1705.01064 (version 2), 2017 (CC BY-NC-SA 4.0). Text read for confidence intervals from the normal approximation with the Fisher information and the approximate character of the interval.
- A. F. Psaros, X. Meng, Z. Zou, L. Guo, and G. E. Karniadakis, *Uncertainty quantification in scientific machine learning: methods, metrics, and comparisons*, arXiv:2201.07766 (version 1), 2022 (CC BY 4.0). Text read for the calibration plot.
- Ours: the Gaussian coverage factors, the Wald, prediction, and credible intervals of the running example with their coverages, the dependence of the credible interval on the parametrisation of the flat prior, input-conditional coverage under a correct model, the implication from simultaneous to pointwise coverage, the band’s pointwise and whole-curve coverage with the first-order argument for the widened factor, the over-confident model and its calibration curve, the Monte Carlo errors, the effect of dependent points, and the Wilson formula with its coverage at small $N$; all checked by script.
- Standard background, not read for this lecture: quantiles, order statistics, miscoverage, the standard error, the prediction interval, the binomial distribution, the standard error of a coverage count, the chi-squared distribution, and the Wilson score interval.

## S3. Conformal prediction

**In short.** Conformal prediction turns any fitted model, right or wrong, into intervals that contain a new outcome with probability at least $1-\alpha$, provided the cases of a held-out calibration set and the new cases are exchangeable and the model was fixed without them. The promise averages over calibration sets and cases: it varies between small calibration sets, says nothing about a particular input, and lapses when new cases come from another distribution.

### The split conformal recipe

Unlike S2’s intervals, which need a right model and noise level, split conformal prediction needs only a model fixed in advance and $n$ cases it has not seen (not S1’s 56 samples). Here the model is the decay curve $\hat P_e(t)$ fitted to a new simulated trace (S1), and a calibration case is one measurement $(t_i, y_i)$ at a random sample time of its own fresh trace. The recipe (Angelopoulos and Bates, text read):

1.  Score each case by its disagreement with the model, here the nonconformity score $s_i = |y_i - \hat P_e(t_i)|/\sigma$ (not S1’s score). Any fixed scale in place of $\sigma$ gives the same interval (ours).
2.  Take $\hat q = s_{(k_\alpha)}$, the $k_\alpha$-th smallest score, with $k_\alpha = \lceil (n+1)(1-\alpha) \rceil$ (rounded up), the quantile of the scores at level $k_\alpha/n$.
3.  Report $\mathcal C(t) = \hat P_e(t) \pm \hat q\,\sigma$ for a new case $(t_{\mathrm{test}}, y_{\mathrm{test}})$.

If $\alpha < 1/(n+1)$, then $k_\alpha > n$ and $\hat q = \infty$ (text read): for $n = 19$, whenever $\alpha < 0.05$.

### Why the guarantee holds

Cases are exchangeable if their joint distribution is unchanged by reordering them, as for independent draws from one distribution (Vovk, text read). The argument (ours) follows Angelopoulos and Bates and Tibshirani et al. (text read). With the model fixed beforehand, each score is one fixed function of its case, so the $n$ calibration scores and the new score $s_{\mathrm{test}}$ are exchangeable. Every ordering of the $n+1$ scores is then equally likely, so if ties have probability zero, as for independent cases with continuous scores, $s_{\mathrm{test}}$ holds each rank with probability $1/(n+1)$. The new case is covered exactly when fewer than $k_\alpha$ calibration scores lie below $s_{\mathrm{test}}$, that is, when its rank is at most $k_\alpha$, so $$
P\big(y_{\mathrm{test}} \in \mathcal C(t_{\mathrm{test}})\big) = \frac{k_\alpha}{n+1} , \qquad
1-\alpha \le \frac{k_\alpha}{n+1} < 1-\alpha+\frac{1}{n+1} ,
$$ since $(n+1)(1-\alpha) \le k_\alpha < (n+1)(1-\alpha)+1$. With ties the upper bound can fail.

For $n = 19$ and $\alpha = 0.1$, $k_\alpha = 18$ and the coverage is exactly $18/20 = 0.90$. The $+1$ in $n+1$ is the finite-sample correction: at $n = 10$, the index $\lceil n(1-\alpha)\rceil = 9$ would cover only $9/11 = 0.818$, not $10/11 = 0.909$. Over 20,000 simulated calibration sets the fitted curve covers 0.90, and so does a wrong curve with $P_{e,0} = 90$ mmHg and $\tau_{\mathrm{WK}} = 1.3$ s, but its median $\hat q$ is 3.0 against 1.7, so its intervals are 12.3 mmHg wide against 7.1. A poor model pays in width, not in coverage (ours).

### What the guarantee does not say

The probability is S2’s *marginal* coverage. Input-conditional coverage is not guaranteed in general (S2). Here each time has probability 1/56, so calibrating each time separately would restore it, with at least 9 cases per time (Vovk, text read; the 9 is ours). Pooled, the wrong curve errs most in late diastole: its coverage is 0.99 at $t = 0$ and 0.72 at $t = 0.55$ s, averaging 0.90 (ours).

Calibration-conditional coverage (S2) is $F_s(\hat q)$, random through $\hat q$, with $F_s$ the distribution function of a score. For independent cases and continuous $F_s$, the values $F_s(s_i)$ are independent and uniform on $[0,1]$ (the probability integral transform), so, $F_s$ being non-decreasing, $F_s(\hat q)$ is the $k_\alpha$-th order statistic (S2) of $n$ uniform variables, which follows the Beta distribution $\mathrm{Beta}(k_\alpha, n+1-k_\alpha)$, with density proportional to $v^{k_\alpha-1}(1-v)^{n-k_\alpha}$ (standard background, not read), Angelopoulos and Bates’s $\mathrm{Beta}(n+1-l,\ l)$ with $l = \lfloor(n+1)\alpha\rfloor$ (text read). For $n = 19$, $\mathrm{Beta}(18, 2)$ has mean 0.90 and standard deviation 0.065, and one calibration set covers less than 0.80 with probability 0.083: Vovk’s training-conditional validity, coverage at least $1-\epsilon$ with probability at least $1-\delta$ (text read), holds for $\epsilon = 0.2$, $\delta = 0.083$.

The model must be fixed without the calibration and test cases (Tibshirani et al., text read). A curve fitted on the 19 calibration cases themselves has too small scores there, and coverage falls to 0.86 (ours). The guarantee is about the exchangeable unit: points of one patient are not exchangeable with a new patient’s point (ours; pn5 §7).

### Distribution shift

If new cases come from another distribution, exchangeability fails and the guarantee lapses (Angelopoulos and Bates, text read). Under a distribution shift that makes the test noise $\kappa$ times larger, the coverage for the true curve is $2\Phi(1.645/\kappa) - 1$: its calibration score is $|Z|$, its test score $\kappa|Z|$, with $Z$ standard normal and $\Phi$ its distribution function, and for large $n$, $\hat q$ approaches $\Phi^{-1}(0.95) = 1.645$. This is 0.727 for $\kappa = 1.5$ and 0.589 for $\kappa = 2$ (ours). The width does not change, so nothing in the output signals the loss.

Under covariate shift only the input distribution changes, not the distribution of $y$ given the input. Weighted conformal prediction then restores the guarantee (Tibshirani et al., text read): with the known density ratio $w(t) = p_{\mathrm{te}}(t)/p_{\mathrm{tr}}(t)$ of new to calibration inputs (S6), finite where new inputs occur, $\hat q$ is the $1-\alpha$ quantile of the calibration scores weighted by $w(t_i)$, with the new case’s weight at a score of $+\infty$. Weighting cannot repair the noise shift, which changes $y$ given $t$ (ours). Adaptive conformal inference is left to t5 and pn5 §8.

**References for this section.**

- A. N. Angelopoulos and S. Bates, *A gentle introduction to conformal prediction and distribution-free uncertainty quantification*, arXiv:2107.07511 (version 6, 7 December 2022). Text read for the split conformal recipe, the score scaled by an uncertainty estimate, the infinite interval for small $\alpha$, the rank argument with its bounds and the continuity condition, the Beta law of calibration-conditional coverage, the loss of the guarantee under distribution shift, and weighted conformal prediction under covariate shift.
- V. Vovk, *Conditional validity of inductive conformal predictors*, arXiv:1209.2673 (version 2, 24 September 2012). Text read for the definition of exchangeability, training-conditional validity as coverage at least $1-\epsilon$ with probability at least $1-\delta$, and object-conditional validity by separate calibration when the object has positive probability.
- R. J. Tibshirani, R. F. Barber, E. J. Candès, and A. Ramdas, *Conformal prediction under covariate shift*, arXiv:1904.06019 (version 3, 6 July 2020; NeurIPS 2019). Text read for the quantile lemma with its exact value without ties, exchangeability as weaker than independence, split conformal with a regression function fixed on independent data, covariate shift, and weighted conformal prediction with a known likelihood ratio and the new case’s weight at infinity.
- Ours: the rank argument as written, the exact coverage and its bounds for the running example, the finite-sample correction at $n = 10$, the scale invariance of the interval, the fitted and wrong curves with their widths, the input-conditional coverage of the wrong curve and the 9 cases per time, coverage given the set as $F_s(\hat q)$, the Beta(18, 2) numbers and their reading as $(\epsilon, \delta)$, the model fitted on the calibration cases, the noise-scale shift, and the remark that weighting cannot repair it; all checked by script. The sentence on patients as the exchangeable unit is reasoning, not checked.
- Standard background, not read: the probability integral transform, the Beta density, and that the $k$-th smallest of $n$ independent uniform variables follows a Beta($k$, $n+1-k$) distribution.

## S4. Total variance: aleatoric and epistemic uncertainty

**In short.** A prediction that averages over plausible models, such as ensemble members or posterior samples, has a variance that splits exactly into the average noise variance the models predict, aleatoric, and the variance of their mean predictions, epistemic. For a well-specified model only the second shrinks with more data, and where the boundary lies depends on the model.

### The law of total variance

A predictive band is wide because each model predicts noise around its curve and because the models disagree about the curve. Let $\theta$ be what the model is unsure of (network weights, or the toy’s parameters $\mathbf m$), drawn from S1’s posterior or uniformly from $M$ ensemble members, and $y$ a new observation at one input, so that $\operatorname{Var}[y]$ is the predictive variance (S1’s posterior predictive variance in the first case). The law of total variance states $$
\operatorname{Var}[y] = \underbrace{\mathbb E\big[\operatorname{Var}[y\mid\theta]\big]}_{\text{aleatoric}} + \underbrace{\operatorname{Var}\big[\mathbb E[y\mid\theta]\big]}_{\text{epistemic}} .
$$ The conditional expectation $\mu(\theta) = \mathbb E[y\mid\theta]$, the mean of $y$ with $\theta$ held fixed, is random when $\theta$ is and averages to $\mathbb E[y]$ (tower property; standard background, not read). Averaging $\mathbb E[y^2\mid\theta] = \operatorname{Var}[y\mid\theta] + \mu(\theta)^2$ likewise gives $$
\mathbb E[y^2] = \mathbb E\big[\operatorname{Var}[y\mid\theta]\big] + \mathbb E\big[\mu(\theta)^2\big] , \qquad \mathbb E[y] = \mathbb E\big[\mu(\theta)\big] ,
$$ and subtracting $\mathbb E[y]^2$ leaves $\mathbb E[\mu^2] - \mathbb E[\mu]^2 = \operatorname{Var}[\mu]$ as the second term (ours). Depeweg et al. split a Bayesian network’s predictive variance this way (text read). For the $M$ members the second term is the mean squared deviation of the member means, with divisor $M$ (Psaros et al., text read; ours, checked).

### The running example

S1’s Fisher matrix gives the fitted curve a standard deviation of 0.28 mmHg at mid-diastole ($t = 0.28$ s) and 0.59 mmHg at $t = 0$, against noise $\sigma = 2.06$ mmHg, and 2,000 refits to fresh noise agree. Such refits sample the fit, not the posterior, and stand in for it only because the toy is nearly linear and the prior flat (S1). The total is 2.08 mmHg at mid-diastole and 2.14 mmHg at $t = 0$, the epistemic share under 2% and about 8% (ours). Sampling at 1,000 Hz shrinks the epistemic standard deviation about threefold ($\approx\sqrt{551/56}$), while doubling $\sigma$ doubles it and keeps its share, so the epistemic term depends on the noise (ours; Psaros et al., text read).

Noise whose variance depends on the input is heteroscedastic. A network can output that variance too (Psaros et al., text read; Kendall and Gal, abstract read), and the aleatoric term becomes the members’ average variance, $\operatorname{Var}[y] = \frac1M\sum_m \sigma_m^2 + \frac1M\sum_m (\mu_m - \bar\mu)^2$ (Psaros et al., text read; ours, checked). The toy’s noise has constant $\sigma$, yet the measurement’s coefficient of variation, standard deviation over mean, rises from 2.3% at $t = 0$ to 3.2% at $t = 0.55$ s (ours).

### Limits of the split

Adding an input feature that separates overlapping classes can turn aleatoric uncertainty into epistemic, so the distinction holds only within a chosen set of inputs, outputs, and model class (Hüllermeier and Waegeman, text read). pn5 §1 shows one paper using “aleatoric” both for noise and for scarce data. The epistemic term is only as good as the inference: a single trained network, a point estimate, reports none (Psaros et al., text read). Model-form error, an error in the equations themselves, is identified by neither term, because the split assumes the model class contains the truth (Hüllermeier and Waegeman, text read). It biases the mean, and a fitted noise variance absorbs part of it (ours). pn5 §1 shows a band narrowing around a wrong curve as data grow, and M8 treats such errors.

**References for this section.**

- S. Depeweg, J. M. Hernández-Lobato, F. Doshi-Velez, and S. Udluft, *Decomposition of uncertainty in Bayesian deep learning for efficient and risk-sensitive learning*, ICML 2018, arXiv:1710.07283 (version 4). Text read for the law of total variance as the split into aleatoric and epistemic parts.
- E. Hüllermeier and W. Waegeman, *Aleatoric and epistemic uncertainty in machine learning: an introduction to concepts and methods*, Machine Learning (2021), arXiv:1910.09457 (version 3). Text read for the definitions, the dependence of the split on the setting, the overlapping-classes example, and the assumption of a correctly specified model class.
- A. F. Psaros, X. Meng, Z. Zou, L. Guo, and G. E. Karniadakis, *Uncertainty quantification in scientific machine learning: methods, metrics, and comparisons*, arXiv:2201.07766 (version 1), 2022 (CC BY 4.0). Text read for the predictive variance conditioned on the data (Eq. A.2), the mixture variance of an ensemble, the heteroscedastic variant, the dependence of the epistemic part on the noise, and a single trained network as a point estimate without epistemic uncertainty.
- A. Kendall and Y. Gal, *What uncertainties do we need in Bayesian deep learning for computer vision?*, NIPS 2017, arXiv:1703.04977 (version 2). Abstract read for input-dependent aleatoric uncertainty.
- Ours: the proof of the law of total variance, the $1/M$ form of the ensemble term, the toy’s epistemic and total standard deviations, shares, design changes, the coefficients of variation, and the bias and inflated noise estimate of a misspecified fit; all checked by script.
- Standard background, not read: the averaging of a conditional expectation (tower property).

## S5. Computing a posterior: MCMC, HMC and variational inference

**In short.** A posterior known only up to a constant can be sampled by a Markov chain whose accept-or-reject rule makes the posterior its long-run distribution, with an error set by the effective number of independent draws. Variational inference instead fits the closest member of a simple family: faster, but too narrow in mean-field form, which on the toy nearly halves the standard deviation of $\tau_{\mathrm{WK}}$, while two samplers reproduce the grid posterior.

The posterior of S1, $p(\mathbf m\mid D) \propto p(D\mid\mathbf m)\,p(\mathbf m)$, is known only up to the evidence $p(D)$, an integral over all parameters. For a new simulated trace of the toy, with a flat prior, a grid evaluates it, and the grid posterior is the reference below. No grid is possible for a network’s weights: one samples the posterior or replaces it by a simpler density.

### Monte Carlo estimates

A Monte Carlo estimate (M1 S1, M2 S5) replaces an expectation by an average, $\mathbb E[h(\mathbf m)] \approx \frac1N\sum_{i=1}^N h(\mathbf m^{(i)})$, for draws $\mathbf m^{(i)}$ from the posterior and a quantity of interest $h$, such as $\tau_{\mathrm{WK}}$ or a predicted pressure. For independent draws the average is unbiased, its expectation being the exact value, and its variance is $\mathrm{Var}[h(\mathbf m)]/N$. Its standard error (S2), the standard deviation of the average, therefore falls as $1/\sqrt N$, whatever the number of parameters (Sanz-Alonso and Al-Ghattas, text read).

### Random-walk Metropolis

Markov chain Monte Carlo (MCMC) produces dependent posterior draws: each draw is generated from the previous one by a rule chosen so that the posterior is the chain’s long-run (stationary) distribution. Random-walk Metropolis proposes $\mathbf m' = \mathbf m$ plus a random step from a symmetric density, $g(-\boldsymbol\delta) = g(\boldsymbol\delta)$, and accepts it with probability $a = \min\{1,\, p(\mathbf m'\mid D)/p(\mathbf m\mid D)\}$. Otherwise the chain stays at $\mathbf m$ and counts it again. Only the ratio enters, so the unknown evidence cancels (Sanz-Alonso and Al-Ghattas, text read). The probability density of being at $\mathbf m$ and moving to a different $\mathbf m'$ is $$
p(\mathbf m\mid D)\, g(\mathbf m' - \mathbf m)\, a = g(\mathbf m' - \mathbf m)\,\min\{p(\mathbf m\mid D),\, p(\mathbf m'\mid D)\} ,
$$ symmetric in $\mathbf m$ and $\mathbf m'$. This detailed balance keeps a chain that has reached the posterior there (Sanz-Alonso and Al-Ghattas, text read; the symmetric form is ours).

The chain starts away from the posterior, so the first draws, the burn-in or warm-up, are discarded (Sanz-Alonso and Al-Ghattas; Betancourt, text read). Successive draws are correlated. For a long stationary chain the effective sample size $\mathrm{ESS}_{\mathrm{MCMC}} = N/(1 + 2\sum_{k\ge1}\rho_k)$, with $\rho_k$ the correlation between draws $k$ steps apart, is the number of independent draws whose average has about the same variance, so the chain average has standard error $\mathrm{sd}/\sqrt{\mathrm{ESS}_{\mathrm{MCMC}}}$ (Sanz-Alonso and Al-Ghattas, text read). Small steps are nearly always accepted but move little, large ones are mostly rejected, so the acceptance rate tunes the step (text read).

Steps are drawn from $N(\mathbf 0, 1.7^2F^{-1})$, with S1’s $F$ at this trace’s MAP, so that one step size suits both parameters. A chain of 40,000 steps started at $P_{e,0} = 80$ mmHg and $\tau_{\mathrm{WK}} = 2.4$ s, with the first 2,000 discarded, accepts 36% of proposals, has an ESS of about 5,000 for $\tau_{\mathrm{WK}}$, and gives a posterior standard deviation of 0.0585 s, against 0.0581 s on the grid, within one standard error (ours). A step 30 times smaller is accepted 97% of the time, but its ESS is only 20 to 42 in six runs (ours).

### Hamiltonian Monte Carlo

Random-walk steps must stay small where the posterior is narrow, which slows the chain in many dimensions. Hamiltonian Monte Carlo (HMC) uses the gradient, from automatic differentiation (M2 S5), to move further. In coordinates rescaled so that the posterior is roughly a standard Gaussian, it treats $U(\mathbf m) = -\log p(\mathbf m\mid D) + \text{const}$ as a potential energy, adds a momentum $\mathbf r$, and samples the joint density $\propto e^{-\mathcal H}$, with $\mathcal H = U(\mathbf m) + \tfrac12\lVert\mathbf r\rVert_2^2$. This is the posterior times a standard Gaussian in $\mathbf r$, so dropping $\mathbf r$ leaves posterior draws, and redrawing $\mathbf r$ from that Gaussian at each iteration leaves the joint density unchanged (Sanz-Alonso and Al-Ghattas; Betancourt, text read). Between redraws $(\mathbf m, \mathbf r)$ follows Hamilton’s equations $\dot{\mathbf m} = \mathbf r$, $\dot{\mathbf r} = -\nabla U(\mathbf m)$, which conserve $\mathcal H$, so the motion can travel far and still be accepted (text read). They are solved by $L$ leapfrog steps of size $h_{\mathrm{L}}$, $$
\mathbf r \leftarrow \mathbf r - \tfrac{h_{\mathrm{L}}}{2}\nabla U(\mathbf m) , \qquad \mathbf m \leftarrow \mathbf m + h_{\mathrm{L}}\,\mathbf r , \qquad \mathbf r \leftarrow \mathbf r - \tfrac{h_{\mathrm{L}}}{2}\nabla U(\mathbf m) ,
$$ a time stepper that is reversible and preserves volume in $(\mathbf m, \mathbf r)$, which the acceptance rule below requires, but conserves $\mathcal H$ only approximately. The end point is therefore accepted with probability $\min\{1, \exp(\mathcal H_{\mathrm{start}} - \mathcal H_{\mathrm{end}})\}$, the Metropolis ratio of the joint density (text read). Where the posterior curves too sharply for the step, the numerical trajectory diverges to very large energies, which makes the estimates unreliable (Betancourt, text read).

With the rescaling by $F^{-1}$, $h_{\mathrm{L}} = 0.25$, and $L = 6$, 3,500 iterations after a warm-up of 500 accept 99% of proposals, give an ESS of about 2,800, and match the grid’s mean and standard deviation of $\tau_{\mathrm{WK}}$ within three standard errors (ours). At $h_{\mathrm{L}} = 2.1$, past leapfrog’s limit of 2 for these unit-curvature coordinates, 904 of 1,000 trajectories diverge (ours). Without the accept step ($h_{\mathrm{L}} = 1$, $L = 2$) the standard deviation of $\tau_{\mathrm{WK}}$ comes out 13% too large (ours).

### Variational inference

Variational inference (VI) replaces sampling by optimisation. It takes the member of a family of simple densities $q$, for instance Gaussians, closest to the posterior in the Kullback–Leibler (KL) divergence $$
\mathrm{KL}(q\,\|\,p) = \mathbb E_{q}\!\left[\log\frac{q(\mathbf m)}{p(\mathbf m\mid D)}\right] \ge 0 ,
$$ zero only for $q = p$ and not symmetric (Blei et al.; Sanz-Alonso and Al-Ghattas, text read). Writing $p(\mathbf m\mid D) = p(D\mid\mathbf m)\,p(\mathbf m)/p(D)$ inside the logarithm gives $$
\log p(D) = \mathrm{ELBO}(q) + \mathrm{KL}(q\,\|\,p) , \qquad \mathrm{ELBO}(q) = \mathbb E_{q}\big[\log p(D\mid\mathbf m) + \log p(\mathbf m) - \log q(\mathbf m)\big] .
$$ Maximising the evidence lower bound (ELBO), which does not need $p(D)$, therefore minimises the divergence, and the ELBO bounds $\log p(D)$ from below (Blei et al.; Sanz-Alonso and Al-Ghattas, text read).

The mean-field family takes $q$ as a product of one density per parameter, so it ignores every correlation (Blei et al., text read). For a Gaussian posterior with precision matrix (inverse covariance) $\Lambda$ and Gaussian factors of standard deviation $s_i$, the divergence is $\tfrac12\sum_i(\Lambda_{ii}s_i^2 - \log s_i^2)$ plus terms free of the $s_i$, smallest at $s_i^2 = 1/\Lambda_{ii}$, the variance of parameter $i$ with the others held fixed (S1; ours). With two parameters of correlation $\rho$ this is the marginal variance times $1 - \rho^2$. For S1’s Fisher matrix at the truth ($\rho = -0.835$) the standard deviation of $\tau_{\mathrm{WK}}$ shrinks by $\sqrt{1-\rho^2} = 0.550$, from 0.0576 s to 0.0317 s, S1’s value with $P_{e,0}$ known, and by 0.544 for this trace’s posterior (ours). Blei et al. call this underestimation common and trace it to the direction of the divergence: $\mathrm{KL}(q\,\|\,p)$ penalises mass of $q$ where $p$ has little, the reverse less (text read).

Two equal Gaussian modes at $\pm 2$, each of standard deviation 0.6, separate the two directions (ours). The Gaussian that minimises $\mathrm{KL}(q\,\|\,p)$ sits on one mode, with mean 2.00 and standard deviation 0.60. The one that minimises $\mathrm{KL}(p\,\|\,q)$ matches the mean and variance of $p$, mean 0 and standard deviation 2.09, and covers both modes and the empty region between them. The first behaviour is called mode-seeking and the second mass-covering (standard background, not read). pn5 §3 discusses dropout as approximate VI. t7’s particle filter weights samples by the likelihood of each new observation (Sanz-Alonso and Al-Ghattas, text read; weight collapse in S6).

**References for this section.**

- D. Sanz-Alonso and O. Al-Ghattas, *A First Course in Monte Carlo Methods*, arXiv:2405.16359 (version 2), CC BY 4.0. Text read for the unbiasedness and variance of the Monte Carlo average, the Metropolis–Hastings acceptance rule with the target known up to a constant and its detailed balance, random-walk proposals and the effect of the step size on acceptance and exploration, burn-in and the effective sample size of a Markov chain, the augmented target $e^{-H}$ and its position marginal, Hamilton’s equations and conservation of $H$, momentum refreshment, the leapfrog scheme with its reversibility and volume preservation as the conditions under which HMC leaves its target invariant, the Metropolis correction in HMC, the Kullback–Leibler divergence, the ELBO and its relation to the evidence, the mean-field family, and the bootstrap particle filter.
- M. Betancourt, *A Conceptual Introduction to Hamiltonian Monte Carlo*, arXiv:1701.02434 (version 2). Text read for warm-up, the Hamiltonian as a negative log density with potential and kinetic parts, the Euclidean metric set from the target covariance, the Metropolis–Hastings correction of the integrator’s error, and divergent trajectories as a warning sign.
- D. M. Blei, A. Kucukelbir, and J. D. McAuliffe, *Variational Inference: A Review for Statisticians*, arXiv:1601.00670 (version 9). Text read for variational inference as minimisation of $\mathrm{KL}(q\,\|\,p)$, the ELBO and the identity $\log p(D) = \mathrm{ELBO}(q) + \mathrm{KL}(q\,\|\,p)$, the mean-field family, and the underestimation of posterior variance with its explanation by the direction of the divergence.
- Standard background, not read for this lecture: the names mode-seeking and mass-covering for the two directions of the KL divergence.
- Ours: the symmetric-proposal form of detailed balance, all toy numbers (random-walk Metropolis against the grid, the too-small step, HMC with its divergent and uncorrected controls, and the mean-field factor of this trace’s posterior), the stability limit of leapfrog on a Gaussian, the mean-field variance $1/\Lambda_{ii}$ and the factor $\sqrt{1-\rho^2}$, and the two-mode example with moment matching for $\mathrm{KL}(p\,\|\,q)$; all checked by script.

## S6. Importance sampling, effective sample size and density ratios

**In short.** Importance sampling estimates an average under one distribution from samples of another, weighting each sample by the ratio of the two densities. The effective sample size $1/\sum_b \bar w_b^2$ measures how unevenly the weights are spread: it falls as data sharpen the posterior, and a large value does not show that the estimate is right.

When can samples from the wrong distribution, such as prior draws when the posterior (S1) is wanted, be reused?

### Importance weights

Let $p$ be the target density, $q$ a proposal density we can sample, and $h$ the function to average. If $q(x) > 0$ wherever $h(x)p(x) \ne 0$, $$
\mathbb E_p[h] = \int h\,\frac{p}{q}\,q\,\mathrm dx = \mathbb E_q[h\,w] , \qquad w(x) = \frac{p(x)}{q(x)} ,
$$ so the mean of $h(x_b)w(x_b)$ over $N$ independent draws from $q$ is unbiased, with variance $\mathrm{Var}_q[hw]/N$ (Sanz-Alonso and Al-Ghattas, text read).

For a posterior, known only up to its normalising constant (S1), the self-normalised estimator divides by the sum of the weights, so the constant cancels: $$
\hat I = \sum_{b=1}^{N} \bar w_b\,h(x_b) , \qquad \bar w_b = \frac{w_b}{\sum_{j=1}^{N} w_j} .
$$ It is biased, but for $|h| \le 1$ its bias and mean squared error are at most $2\zeta/N$ and $4\zeta/N$, with $\zeta = \mathbb E_q[w^2]/\mathbb E_q[w]^2$ (Sanz-Alonso and Al-Ghattas, text read). With the prior as proposal, $w_b$ is the likelihood of candidate $b$ up to the constant $1/p(D)$, and $\bar w_b = \exp(\ell_b - \operatorname{logsumexp}_j \ell_j)$ for log-likelihoods $\ell_b$, with $\operatorname{logsumexp}_j \ell_j = \log\sum_j e^{\ell_j}$, t3’s weighting (ours).

The proposal should have heavier tails than the target (Sanz-Alonso and Al-Ghattas, text read): for a standard normal target and a normal proposal with standard deviation $0.5$, $w = \tfrac12 e^{3x^2/2}$ and $\zeta$ is infinite, so the bounds say nothing (ours).

### Effective sample size

Elvira et al. define the effective sample size (ESS) as the number of draws from $p$ that would match the self-normalised estimator’s variance. Rarely computable, it is replaced by Kong’s approximation (text read) $$
\mathrm{ESS}_{\mathrm{IS}} = \frac{1}{\sum_{b=1}^{N} \bar w_b^2} ,
$$ which counts the loss from unequal weights, as S5’s $\mathrm{ESS}_{\mathrm{MCMC}}$ counts that from correlated draws.

It ignores $h$, cannot exceed $N$ although a good proposal can beat direct sampling, and stays at least 1 when the estimator’s variance is infinite (Elvira et al., text read).

### Collapse as data accumulate

In the running example $N = 2{,}048$ candidates $(P_{e,0}, \tau_{\mathrm{WK}})$, uniform on $[80, 100]$ mmHg $\times$ $[1.0, 2.5]$ s, are weighted by the likelihood of the first $n$ samples. Over 20 new simulated data sets, the median ESS is 158, 56, and 16 for $n = 14$, 28, and 56 (ours). $N/\mathrm{ESS}_{\mathrm{IS}} = \tfrac1N\sum_b w_b^2 \big/ \big(\tfrac1N\sum_b w_b\big)^2$ estimates $\zeta$, one plus the chi-squared divergence $\int (p-q)^2/q\,\mathrm dx$ (Sanz-Alonso and Al-Ghattas, text read), which for a Gaussian likelihood with covariance $\Sigma$ well inside a prior box $B$ of area $|B|$ gives (ours) $$
\mathrm{ESS}_{\mathrm{IS}} \approx N\,\frac{4\pi\sqrt{\det\Sigma}}{|B|} ,
$$ 199, 54, and 16 with S1’s inverse Fisher matrix of the first $n$ samples; at $n = 14$ the box cuts the likelihood and exact integration gives 179 for noise-free data. The posterior covers an area of about $2\pi\sqrt{\det\Sigma}$, 5% of the box at $n = 14$ and 0.4% at $n = 56$, and $\mathrm{ESS}_{\mathrm{IS}}/N$ is twice that share (ours). With $d$ parameters the share is a product of $d$ width ratios, so the ESS falls geometrically with $d$ (ours; Sanz-Alonso and Al-Ghattas, text read).

At $n = 56$ the weighted mean of $\tau_{\mathrm{WK}}$ is within 0.3 posterior standard deviations of the grid value in all 20 runs. Candidates with $\tau_{\mathrm{WK}}$ on $[2.5, 3.0]$ s put $q = 0$ where the posterior lies: they give ESS 2 to 11 (against 11 to 25) and a mean at least 12 posterior standard deviations off (ours), so an ESS of about 10 does not flag the failure.

### Density ratios and covariate shift

Under covariate shift, a distribution shift with training inputs from $p_{\mathrm{tr}}(x)$, test inputs from $p_{\mathrm{te}}(x)$, and the law of $y$ given $x$ unchanged, weighted conformal prediction weights calibration scores by $w(x) = p_{\mathrm{te}}(x)/p_{\mathrm{tr}}(x)$ (S3), estimated up to a constant from a classifier’s odds (Tibshirani et al., text read). It is the importance weight with $p = p_{\mathrm{te}}$ and $q = p_{\mathrm{tr}}$. Where $p_{\mathrm{tr}} = 0 < p_{\mathrm{te}}$, at out-of-distribution inputs, the support condition fails: no training input lies there, so no reweighting reaches them. With training inputs uniform on $[0, 1]$ and test on $[0.5, 1.5]$, the weighted mean of $x$ is 0.75, not 1.0 (ours).

**References for this section.**

- D. Sanz-Alonso and O. Al-Ghattas, *A First Course in Monte Carlo Methods*, arXiv:2405.16359 (version 2), CC BY 4.0. Text read for the importance sampling identity, its unbiasedness and variance, the self-normalised (autonormalised) estimator with its bias and mean squared error bounds $2\zeta/N$ and $4\zeta/N$, heavier proposal tails, the ESS formula, its link to the second moment of the weights and the chi-squared divergence, and the growth of the cost with dimension.
- V. Elvira, L. Martino, and C. P. Robert, *Rethinking the Effective Sample Size*, arXiv:1809.04129 (version 2). Text read for the variance-based definition of the ESS, the formula as Kong’s approximation, and its limits.
- R. J. Tibshirani, R. F. Barber, E. J. Candès, and A. Ramdas, *Conformal prediction under covariate shift*, arXiv:1904.06019 (version 3). Text read for covariate shift, weighting conformal scores by the likelihood ratio of test to training inputs, the support condition, and estimating the ratio from a classifier’s odds.
- Ours: the toy weighting as t3’s, the infinite second moment of the light-tailed weights, the toy’s ESS values, the Gaussian approximation of the ESS with the box quadrature at $n = 14$ and its reading as the posterior’s share of the box, the agreement with the grid posterior and the failure of the missing proposal, the density ratio as an importance weight, and the failure outside the training support; all checked by script.

## S7. Identifiability: structural, Fisher rank, profile likelihood

**In short.** A parameter is identifiable if the data determine it: structurally, if noise-free measurements of the outputs fix its value, and practically, if the finite, noisy data at hand confine it to a finite interval. The rank of the Fisher matrix tests the first locally, and the profile likelihood, which re-fits the other parameters at each value of the one in question, gives intervals that test the second.

Before asking how uncertain an estimate is (S1, S2), ask whether the data determine it. In the running example, $P_e(t) = P_{e,0}e^{-t/\tau_{\mathrm{WK}}}$ with $\tau_{\mathrm{WK}} = R_aC_a$, so the arterial resistance and compliance enter only through their product.

### Structural identifiability

A parameter $m_i$ of $\mathbf m$ is structurally identifiable at $\mathbf m$ if the parameter vectors $\mathbf m^*$ that produce the same noise-free outputs have $m_i^* = m_i$: globally if this holds for all such $\mathbf m^*$, locally if for those in a neighbourhood of $\mathbf m$ (Wanika et al., text read; Wieland et al., text read). In the toy, $(2R_a, C_a/2)$ gives the same curve as $(R_a, C_a)$, as does every pair on the curve $R_aC_a = 1.60$ s, so neither $R_a$ nor $C_a$ is identifiable from pressure, not even locally. $P_{e,0} = P_e(0)$ and $\tau_{\mathrm{WK}}$, which any later sample of the noise-free curve gives, are globally identifiable if $P_{e,0} \neq 0$ (ours). Wanika et al. name two remedies (text read): treat the combination as one parameter, here $\tau_{\mathrm{WK}}$, or observe another output. A measured mean flow fixes $R_a$ (pn5 §2), and then $C_a = \tau_{\mathrm{WK}}/R_a$.

### The rank of the Fisher matrix

The columns of the Jacobian $J$ in S1’s Fisher matrix $F = J^{\top}J/\sigma^2$ are the sensitivities $\partial P_e(t_i)/\partial m_j$ of the outputs (for a PDE model, from forward or adjoint equations, M1 S9). In $(R_a, C_a)$, with $P_{e,0}$ known, both columns are multiples of one curve, $$
R_a\frac{\partial P_e}{\partial R_a} = C_a\frac{\partial P_e}{\partial C_a} = \frac{t}{\tau_{\mathrm{WK}}}\,P_e(t) ,
$$ so $J\,(R_a, -C_a)^{\top} = 0$. $F$ has rank 1, and its zero eigenvalue has the eigenvector $(R_a, -C_a)$, the tangent of the curve $R_aC_a = \text{const}$ along which no output changes (ours; eigenvalue ratio below $10^{-12}$ in the script). The zero holds for any sample times and noise level, so it is structural. Conversely, if $J$ has full column rank, no small change of the parameters leaves all outputs unchanged, and the parameters are locally identifiable (ours).

A near-zero eigenvalue, in logarithmic parameters, is the practical counterpart. Fisher matrices of independent data add, so a separate measurement of $R_a$ with standard deviation $s_R$ adds $1/s_R^2$ to the $(R_a, R_a)$ entry of $F$ in $(P_{e,0}, R_a, C_a)$ and gives it full rank. As $s_R$ grows, the smallest eigenvalue falls towards zero, $\mathrm{sd}(C_a)$ grows without bound, and the correlation of $R_a$ and $C_a$ tends to $-1$ (ours): structurally identifiable, but poorly determined, with $F$ ill-conditioned (M2 S3).

### Practical identifiability and the profile likelihood

Structural identifiability guarantees a precise estimate only for infinitely many noise-free data, and Wieland et al. call a parameter practically identifiable when its likelihood-based confidence interval is finite (text read). The profile likelihood gives such intervals: fix the parameter of interest, re-fit all others, and record the smallest attainable $\chi^2$ of S1, with $\chi^2_{\min}$ its minimum over all parameters, $$
\mathrm{PL}(\tau_{\mathrm{WK}}) = \min_{P_{e,0}} \chi^2(P_{e,0}, \tau_{\mathrm{WK}}) , \qquad
\{\tau_{\mathrm{WK}} : \mathrm{PL}(\tau_{\mathrm{WK}}) \le \chi^2_{\min} + \Delta\}
$$ (Wieland et al., text read). They take $\Delta$ as the 95% quantile of the chi-squared distribution with one degree of freedom (S2) for an interval of one parameter, 3.84, and two degrees for a joint region of both give 5.99 (ours). By Wilks’s theorem, for large samples $\mathrm{PL}$ at the true value minus $\chi^2_{\min}$ has approximately the chi-squared distribution with one degree of freedom per fixed parameter (standard background, not read). For a model linear in its parameters with Gaussian noise of known $\sigma$ the law is exact, and the profile interval equals S2’s Wald interval $\hat m \pm 1.96\,\mathrm{sd}$, since $\sqrt{3.84} = 1.96$ (ours). Wanika et al. count observations minus parameters instead (text read), here 54 degrees of freedom and a threshold of 72.2. That distribution is approximately the law of $\chi^2_{\min}$ itself, a test of the fit, and such intervals, over four times as wide, covered the truth in all 20,000 traces (ours).

For a new simulated trace, $\hat\tau_{\mathrm{WK}} = 1.702$ s, the profile interval is $[1.58, 1.84]$ s, slightly longer on the side of slower decay, and the Wald interval is $[1.57, 1.83]$ s. Over 20,000 traces the profile interval covers the true 1.60 s in 0.949 of them and the Wald interval in 0.950. The two intervals agree because the model is close to linear in $\tau_{\mathrm{WK}}$ over two standard deviations, 7% of its value. With noise ten times larger, the Wald interval covers the truth in 0.909 of the traces and the profile interval in 0.948, and 21% of the profile intervals have no upper end: those traces cannot exclude an arbitrarily slow decay, which a symmetric Wald interval cannot show (ours). Wieland et al. report the same for nonlinear models (text read). A structurally non-identifiable parameter has a flat profile (Wieland et al., text read): profiling $R_a$, with $C_a$ and $P_{e,0}$ re-fitted, returns $\chi^2_{\min}$ at every $R_a$ (ours).

### Sensitivity before fitting

At a nominal parameter value the columns of $J$ can be computed before any data are taken. A column near zero, or nearly a combination of others, shows that a planned measurement cannot determine that parameter (ours; t3 §4). Global sensitivity analysis cannot detect the second: in the toy $R_a$ and $C_a$ each have a large Sobol index, yet neither is identifiable (ours).

**References for this section.**

- L. Wanika, J. R. Egan, N. Swaminathan, C. A. Duran-Villalobos, J. Branke, S. Goldrick, and M. Chappell, *Structural and practical identifiability analysis in bioengineering: a beginner’s guide*, Journal of Biological Engineering 18 (2024) 20, doi:10.1186/s13036-024-00410-x (CC BY 4.0). Text read for the global and local definitions of structural identifiability, the treatment of an identifiable combination as one parameter, additional outputs, and the chi-squared threshold of the profile likelihood with its count of degrees of freedom. Text read for the defining equation (p. 3).
- F. G. Wieland, A. L. Hauber, M. Rosenblatt, C. Tönsing, and J. Timmer, *On structural and practical identifiability*, Current Opinion in Systems Biology 25 (2021) 60–69, arXiv:2102.05100v2 (CC BY 4.0). Text read for the definitions of structural and practical identifiability, the profile likelihood and its likelihood-based confidence interval with the chi-squared quantile for one degree of freedom, flat and one-sided profiles, and the limits of intervals from the Fisher matrix in nonlinear models.
- Standard background, not read for this lecture: Wilks’s theorem on the large-sample chi-squared distribution of the likelihood-ratio statistic.
- Ours: the rank-1 Fisher matrix of the toy in $(R_a, C_a)$ and its null vector, the full-rank statement, the effect of a separate measurement of $R_a$ on the eigenvalues, $\mathrm{sd}(C_a)$, and the correlation, the 5.99 threshold, the equality of profile and Wald intervals for a linear model, the toy’s profile intervals and coverages with their controls, the width and coverage of intervals with the 54-degree threshold, and the Sobol indices of $R_a$ and $C_a$; all checked by script.
