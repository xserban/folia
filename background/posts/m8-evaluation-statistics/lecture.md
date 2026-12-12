# Evaluation, error budgets and clinical statistics

Source: https://xserban.github.io/folia/background/posts/m8-evaluation-statistics/ · Version 0.2 (2026-12-12) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, §5, ¶3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 20 minutes. The introduction may be added in later versions.*

## Reader’s guide

| Lecture             | Sections       | Pointer                       |
|---------------------|----------------|-------------------------------|
| pn2                 | S3             | unit of splitting             |
| pn3                 | S4, S6         | seeds (S4), error budget (S6) |
| pn4                 | S3, S7         |                               |
| pn5                 | S2, S5, S6     | coverage theory in M4         |
| pn6                 | S1, S4, S7     | its protocol is pn6 §7        |
| fm1                 | S1, S4         |                               |
| fm2                 | S1, S4, S5     |                               |
| fm3                 | S5             |                               |
| fm4                 | S1, S3         |                               |
| t1                  | S1, S2, S7     | I² (S7)                       |
| t2                  | S1, S3         |                               |
| t3                  | S1, S2, S4     |                               |
| t4                  | S1-S3, S6      |                               |
| t5                  | S3, S6         |                               |
| t9                  | S2, S3         |                               |
| t6                  | S1-S5, S7      | Hanley-McNeil and DeLong (S4) |
| t7                  | S1-S3, S5, S7  | prediction interval (S7)      |
| t8                  | S2, S3, S6, S7 |                               |
| cm5, cm6, cm9, cm10 | S1, S2, S4-S6  |                               |

Interval bounds are printed outward.

## S1. Metrics for fields and agreement

**In short.** A field error depends on its normalisation and averaging: by two normalisations, one prediction of M4’s pressure decay scores 0.0087 and 0.087. Agreement of two methods is judged from their differences, not their correlation, and pooled overlap scores hide errors in small structures.

### Field errors and their normalisation

Take M4’s diastolic decay as the true field, $u_i = 90\,e^{-t_i/1.60}$ mmHg at the 56 times $t_i = 0, 0.01, \dots, 0.55$ s, and a prediction $v_i$ with time constant 1.68 s, 5% too slow. Its root-mean-square error (RMSE) is 0.666 mmHg. With $\langle\cdot\rangle$ the mean over points and $\bar u = \langle u\rangle$, $$
\mathrm{RMSE} = \langle (v-u)^2\rangle^{1/2}, \qquad
\mathrm{nRMSE} = \frac{\mathrm{RMSE}}{\langle u^2\rangle^{1/2}}, \qquad
\mathrm{VRMSE} = \frac{\mathrm{RMSE}}{\mathrm{sd}(u)}, \quad \mathrm{sd}(u) = \langle (u-\bar u)^2\rangle^{1/2}.
$$ On a uniform grid the nRMSE is the relative $L^2$ error $\lVert v-u\rVert/\lVert u\rVert$, and the VRMSE divides by the spread of the truth. Here nRMSE = 0.0087 and VRMSE = 0.087. For any prediction their ratio is $\langle u^2\rangle^{1/2}/\mathrm{sd}(u) = (1 + \bar u^2/\mathrm{sd}(u)^2)^{1/2} = 76.56/7.69 = 9.96$: the decay has a large mean and a small spread (ours). The constant prediction $\bar u$ scores VRMSE = 1 exactly but nRMSE = 0.100 (ours), so an nRMSE of 10% can mean that nothing of the decay was predicted (pn6 §1).

### Aggregating over points and cases

On a non-uniform mesh the integral norm weights each node by its cell size $w_j$, unlike a plain mean over nodes. With the 56 samples crowded towards $t = 0$, at $t_j = 0.55\,(j/55)^2$ s, the plain RMSE is 0.526 mmHg and the cell-weighted one $(\sum_j w_j (v_j-u_j)^2/\sum_j w_j)^{1/2}$ is 0.664 mmHg (ours). A relative error pooled over cases is dominated by the largest-norm cases, and medians or trimmed means hide the worst cases (ours). Image-analysis guidelines compute metrics per image before aggregating (Maier-Hein et al. 2022), since pooling lets large structures mask errors in small ones (Reinke et al. 2023). A field error bounds the error in a linear quantity of interest such as a regional mean (ours), but a peak value only weakly, so pn6 §7 asks for both.

### Correlation and agreement

The running example’s surrogate predicts the solver’s residence time $x_i$ of 200 patients as $y_i = 0.9x_i + 0.1$ s plus noise with sd 0.15 s. Its Pearson correlation with the solver is $r = 0.984$. A correlation measures closeness to some straight line, not to $y = x$ (Giavarina 2015): $y = 1.3x$ has $r = 1$ and is off by 0.66 s on average (ours). It also grows with the cohort’s range (Giavarina 2015): among the 43 patients with $1.8 < x_i < 2.2$ s, $r = 0.62$ (ours).

Bland-Altman analysis plots the differences $d_i = y_i - x_i$ against the means $(x_i + y_i)/2$ (Giavarina 2015). Their mean $\bar d = -0.126$ s is the bias, and the limits of agreement $\bar d \pm 1.96\,s_d = [-0.491, 0.239]$ s, with $s_d = 0.186$ s their standard deviation, contain about 95% of differences if these are close to Gaussian (Giavarina 2015). Their regression on the means has slope $-0.105$, a proportional bias (Giavarina 2015), so the fixed limits hold only on average: at the 95th percentile of $x$ they contain 89% of differences (ours). Acceptable limits are a clinical choice, made in advance (Giavarina 2015). The absolute-agreement intraclass correlation coefficient penalises bias but, like $r$, grows with the spread of the cohort (standard background, not read): 0.97 here, 0.50 in the band (ours).

### Overlap of segmentations

For voxel sets $A$ (reference) and $B$ (prediction), the Dice score $2|A\cap B|/(|A|+|B|)$ and the intersection over union (IoU) $|A\cap B|/|A\cup B|$ satisfy Dice = 2 IoU/(1 + IoU) (Maier-Hein et al. 2022), since $|A\cup B| = |A|+|B|-|A\cap B|$, so they rank predictions on one image identically, but means over images can disagree (ours). One voxel weighs more in a small structure (Reinke et al. 2023): missing one voxel of a 4-voxel structure gives Dice 0.857, of a 1,000-voxel structure 0.9995.

**References for this section.**

- Giavarina, *Understanding Bland Altman analysis*, Biochemia Medica 25 (2015) 141-151. Text read for correlation as a measure of association rather than agreement, its growth with a wide sample, the plot of differences against means, the limits of agreement, the regression of differences for a proportional bias, and acceptable limits as a clinical decision.
- Maier-Hein, Reinke, Godau, Tizabi, Buettner, Christodoulou, Glocker, Isensee, Kleesiek et al., *Metrics reloaded: Recommendations for image analysis validation*, arXiv:2206.01653 (version 8, 23 February 2024; Nature Methods 2024), CC BY 4.0. Text read for computing a metric per image before aggregating and the relation Dice = 2 IoU/(1 + IoU).
- Reinke, Tizabi, Baumgartner, Eisenmann, Heckmann-Nötzel, Kavur, Rädsch, Sudre, Acion et al., *Understanding metric-related pitfalls in image analysis validation*, arXiv:2302.01790 (version 4, 23 February 2024; Nature Methods 2024), CC BY 4.0. Text read for aggregation over the hierarchy of the data, pooling that hides errors in small structures, and the weight of a single voxel in a small structure.
- Ours: all numbers of the decay, the crowded samples, the cohort, the narrow band, and the segmentation examples, the ratio of VRMSE to nRMSE, the constant prediction, the effect of pooling over cases, the step from the union to the Dice-IoU relation, the order of means over images, the coverage of the fixed limits across the range, and the bound for a linear quantity of interest, all checked by script.
- Standard background, not read: the intraclass correlation coefficient (absolute-agreement form) and its dependence on the spread of the cohort (checked numerically for this cohort only).

## S2. Metrics for classifiers and risk models

**In short.** When only the prevalence changes, sensitivity and specificity stay fixed, whereas precision and accuracy move. The AUC measures ranking, calibration the match of stated risks to observed rates, and net benefit whether acting on the model beats treating everyone or no one, and in a centre with a rarer outcome a model keeps its AUC but can lose the other two.

### Counts at one threshold and the role of prevalence

In the running example 30 of 200 patients develop a thrombus, a prevalence $p = 0.15$. Risk scores are normal with unit variance and mean $d' = 1.190$ for cases, 0 for non-cases (the binormal model, standard background, not read). Calling scores above $d' - \Phi^{-1}(0.80) = 0.349$ positive, with $\Phi$ the standard normal distribution function, flags 80% of cases, the sensitivity, and clears 63.6% of non-cases, the specificity. The expected confusion matrix holds 24 true positives (TP), 6 false negatives (FN), 62 false positives (FP), and 108 true negatives (TN): 24 of the 86 flagged patients have the outcome, a precision (positive predictive value) of 0.28. In general (ours), $$
\mathrm{Se} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}, \quad
\mathrm{Sp} = \frac{\mathrm{TN}}{\mathrm{TN}+\mathrm{FP}}, \quad
\mathrm{PPV} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}} = \frac{p\,\mathrm{Se}}{p\,\mathrm{Se}+(1-p)(1-\mathrm{Sp})}, \quad
\mathrm{Acc} = \frac{\mathrm{TP}+\mathrm{TN}}{n} = p\,\mathrm{Se}+(1-p)\,\mathrm{Sp} .
$$

Sensitivity and specificity are computed within one class each, so they stay fixed when only $p$ changes, whereas precision, accuracy, and the F1 score mix the classes and move with it (Reinke et al. 2023). At $p = 0.01$ the precision is 0.022: 8 of 10 cases are flagged with 360 of 990 non-cases. Accuracy, 0.661 at $p = 0.15$, is below the 0.850 of always answering “no thrombus”, the majority-class baseline.

### The ROC curve and the AUC

Moving the threshold traces sensitivity against $1-\mathrm{Sp}$, the ROC curve (Maier-Hein et al. 2022). The area under it, the AUC, is the probability that a random case scores above a random non-case: 0.5 for an unrelated score, 1 for perfect ranking (Maier-Hein et al. 2022) (Collins et al. 2024a). On a sample it is the share of correctly ordered pairs of a case and a non-case, ties counting one half (standard background, not read). It measures discrimination (the C-index for time-to-event outcomes) (Collins et al. 2024a). For the binormal model, a case’s minus a non-case’s score, $S_1 - S_0$, is normal with mean $d'$ and variance 2, so (ours) $$
A = P(S_1 > S_0) = \Phi\!\left(\frac{d'}{\sqrt 2}\right),
$$ and $d' = \sqrt 2\,\Phi^{-1}(0.80)$ gives $A = 0.80$. Changing only $p$, or the score by a strictly increasing map, leaves the AUC unchanged (ours).

### Calibration of a risk model

A risk model states a probability $\hat r(s)$ for score $s$. Bayes’ rule in odds form, with $f_1$ and $f_0$ the score densities of cases and non-cases, gives (ours) $$
\operatorname{logit} \hat r(s) = \operatorname{logit} p + \log\frac{f_1(s)}{f_0(s)} = \operatorname{logit} 0.15 + d' s - \tfrac12 d'^2 , \qquad \operatorname{logit} r = \log\frac{r}{1-r} .
$$ In centre A these risks match observed rates: the model is calibrated. A logistic regression of the outcome on the stated log-odds, $\operatorname{logit} P(\text{outcome}) = a + b \operatorname{logit} \hat r$, should give calibration slope $b = 1$ and intercept $a = 0$. With $b$ fixed at 1, the calibration-in-the-large $a$ shifts every stated log-odds until the mean risk equals the observed rate, and is negative when risks are too high. A flexible calibration curve shows more (Van Calster et al. 2019) (Collins et al. 2024a).

In centre B ($p = 0.05$) the within-class distributions and the AUC are unchanged, but the model still assumes $p = 0.15$: mean stated risk 0.131, observed 0.050. As $f_1/f_0$ does not depend on $p$, the intercept is $\operatorname{logit} 0.05 - \operatorname{logit} 0.15 = -1.210$, not $\operatorname{logit} 0.050 - \operatorname{logit} 0.131 = -1.05$, and the slope 1 (ours). In centre A, log-odds stretched by 1.5 about $\operatorname{logit} 0.15$ keep the AUC of 0.80, but the true log-odds are then $\operatorname{logit} 0.15 + (\operatorname{logit}\hat r - \operatorname{logit} 0.15)/1.5$: slope $0.667$, intercept $\tfrac13\operatorname{logit} 0.15 = -0.578$ (ours), and risks too extreme, as in an overfitted model (Van Calster et al. 2019) (Collins et al. 2024a).

### Net benefit

Treating above a threshold risk $p_t = 0.10$, odds of 1 to 9, rates a missed case nine times worse than a needless treatment (Vickers et al. 2019). Net benefit subtracts false positives, weighted by these odds, from true positives, $$
\mathrm{NB} = p\,\mathrm{Se} - (1-p)(1-\mathrm{Sp})\,\frac{p_t}{1-p_t} ,
$$ in true positives per patient (Vickers et al. 2019). In centre A the model, treating when $\hat r(s) \ge 0.10$ (score above 0.206), has $\mathrm{Se} = 0.837$, $\mathrm{Sp} = 0.582$, and $\mathrm{NB} = 0.0861$, against 0.0556 for treating everyone ($\mathrm{Se} = 1$, $\mathrm{Sp} = 0$) and 0 for no one (ours). A model must beat both defaults over the relevant range of $p_t$ (the decision curve), and net benefit depends on calibration as well as discrimination (Vickers et al. 2019). In centre B the same rule, now treating from a true risk of 0.032, has $\mathrm{NB} = -0.002$, below treating no one, and the recalibrated model 0.013, with the same AUC (ours).

**References for this section.**

- Reinke, Tizabi, Baumgartner, Eisenmann, Heckmann-Nötzel, Kavur, Rädsch, Sudre, Acion et al., *Understanding metric-related pitfalls in image analysis validation*, arXiv:2302.01790 (version 4, 23 February 2024; Nature Methods 2024), CC BY 4.0. Text read for the prevalence dependence of accuracy, precision, and the F1 score, against sensitivity and specificity.
- Maier-Hein, Reinke, Godau, Tizabi, Buettner, Christodoulou, Glocker, Isensee, Kleesiek et al., *Metrics reloaded: Recommendations for image analysis validation*, arXiv:2206.01653 (version 8, 23 February 2024; Nature Methods 2024), CC BY 4.0. Text read for counting metrics on a confusion matrix, the ROC curve as sensitivity against 1 − specificity over thresholds, the AUC as a ranking probability with 0.5 for a random classifier, and its independence of prevalence.
- Collins, Dhiman, Ma, Schlussel, Archer, Van Calster, Harrell et al., *Evaluation of clinical prediction models (part 1): from development to external validation*, BMJ 384 (2024) e074819, CC BY 4.0. Text read for discrimination, the c statistic with 0.5 for a coin toss and 1 for perfect discrimination, the c index, calibration-in-the-large, the calibration slope, and overfitting.
- Van Calster, McLernon, van Smeden, Wynants, and Steyerberg, *Calibration: the Achilles heel of predictive analytics*, BMC Medicine 17 (2019) 230, CC BY 4.0. Text read for calibration-in-the-large, the calibration intercept and slope, the sign of the intercept, the flexible calibration curve, and overfitting as the cause of risks that are too extreme.
- Vickers, van Calster, and Steyerberg, *A simple, step-by-step guide to interpreting decision curve analysis*, Diagnostic and Prognostic Research 3 (2019) 18, CC BY 4.0. Text read for net benefit, its unit, the threshold probability as odds, the comparison with treating all and none, and the dependence of net benefit on calibration.
- Ours: the counting formulas and the expected confusion matrix of the running example, precision and accuracy at two prevalences, $A = \Phi(d'/\sqrt 2)$, the invariance of the AUC, the Bayes risk of the binormal score, the intercept and slope after transport, the intercept as a mean-matching shift and its difference from the logit gap of the means, the slope and intercept of the stretched model, the net benefits in both centres, and the true risk at the untransported threshold. All checked by script.
- Standard background, not read: the binormal model, the AUC of a sample as the share of correctly ordered pairs with ties one half (the Mann-Whitney form), the odds form of Bayes’ rule and logistic regression, and the intercept fitted with the slope fixed at 1.

## S3. Held-out data, cross-validation and leakage

**In short.** A test score estimates performance on new patients only if nothing about them reached the model: not their other scans, choices made from their results, or preprocessing fitted to them. Splits keep each unit of the claim (patient, geometry, or centre) on one side, and tuning stays inside the training part.

### Apparent, internal, and external validation

A model’s score on its own training data, its apparent performance, is optimistic (Collins et al. 2024a). Internal validation estimates performance on new patients from the same source: a held-out split, bootstrap optimism correction, or k-fold cross-validation, which holds out each fold in turn and trains on the rest (Collins et al. 2024a) (Raschka 2018). Cross-validation evaluates a training procedure, not one fitted model (Varma and Simon 2006). Leave-one-out, one independent case per fold, is unbiased for the procedure trained on one case fewer (ours) and almost unbiased for the model trained on all cases (Varma and Simon 2006). External validation tests the finished model on data from other centres or a later period (Collins et al. 2024a).

### The unit of splitting

Give each of the cohort’s 200 patients three scans, each five numbers that differ little within a patient, and a coin-toss outcome. A nearest-neighbour classifier, copying the outcome of the closest training scan, has accuracy 0.973 when a random fifth of the scans is held out and 0.50, chance, when a fifth of the patients is (200 repetitions, ours). A held-out scan usually has a sibling in training, so the classifier recognises the patient, not the outcome (Varoquaux and Cheplygina 2022). With probability about $0.2^2 = 0.04$ both siblings are held out too and it copies another patient, a coin toss, so the expected accuracy is at most about $1 - 0.04/2 = 0.98$ (ours). Scans of one patient are pseudoreplicates, not independent cases (standard background, not read), as are time steps of one simulation and solver runs sharing a geometry (t2 §8 and pn6 §7 item 7).

### Selection on test data and nested cross-validation

Selecting by test score also leaks. Twenty pure-noise models on a 60-case test set with 9 events reach a best AUC of 0.695 on average (best of five: 0.62), the chosen one scoring 0.499 on new cases (2,000 repetitions, ours). Tuning a threshold, a hyperparameter, or the stopping epoch on test data does the same (Raschka 2018) (Cawley and Talbot 2010). The remedy makes every choice and every fitted preprocessing step part of training: a separate validation set, or nested cross-validation, tuning in an inner loop and scoring on outer folds the tuning never saw (Varma and Simon 2006) (Raschka 2018). On the coin-toss cohort, the best of 20 neighbour counts scores 0.53 under five-fold cross-validation and 0.50 nested (ours).

### Kinds of leakage

Kapoor and Narayanan define data leakage as a spurious link between inputs and outcome created by how data were collected, sampled, or processed, and sort it into three groups (Kapoor and Narayanan 2022):

- training and test data not kept apart (no test set, imputation or feature selection fitted to all data, and duplicates across the split),
- features unavailable at prediction time or standing in for the outcome,
- test data not drawn from the population of the claim (test cases dated before training cases, dependent cases as above, and a biased test sample).

**References for this section.**

- Kapoor and Narayanan, *Leakage and the reproducibility crisis in ML-based science*, arXiv:2207.07048 (version 1, 14 July 2022). Text read for the definition of data leakage and its taxonomy in three groups and eight kinds, including nonindependence of training and test samples from the same people.
- Varma and Simon, *Bias in error estimation when using cross-validation for model selection*, BMC Bioinformatics 7 (2006) 91, CC BY 2.0. Text read for nested cross-validation (tuning in an inner loop, the estimate from an outer loop), leave-one-out as almost unbiased, a training procedure rather than one fitted model as the object of cross-validation, a separate validation set, and preprocessing inside the loop.
- Cawley and Talbot, *On over-fitting in model selection and subsequent selection bias in performance evaluation*, Journal of Machine Learning Research 11 (2010) 2079–2107. Text read for selection bias from tuning on the evaluation data and model selection as part of fitting.
- Raschka, *Model evaluation, model selection, and algorithm selection in machine learning*, arXiv:1811.12808 (version 3, 11 November 2020). Text read for the holdout method, k-fold and leave-one-out cross-validation, reuse of the test set for tuning, and nested cross-validation.
- Varoquaux and Cheplygina, *Machine learning for medical imaging: methodological failures and recommendations for the future*, npj Digital Medicine 5 (2022) 48, CC BY 4.0. Text read for leakage from repeated measures of one patient across the split, where the model learns to recognise the patient.
- Collins, Dhiman, Ma, Schlussel, Archer, Van Calster, Harrell et al., *Evaluation of clinical prediction models (part 1): from development to external validation*, BMJ 384 (2024) e074819, CC BY 4.0. Text read for apparent performance, internal validation by splitting and resampling, the bootstrap as an evaluation of the model-building process, and external validation in other centres or later periods.
- Ours: the scan-level and patient-level leakage toy with the sibling bound as a bound on the expected accuracy, the best-of-20 null models and its growth with the number of candidates, the nested and non-nested estimates on the coin-toss cohort, and leave-one-out with independent units as unbiased for the procedure trained on one unit fewer; all checked by script.
- Standard background, not read: pseudoreplication as a term (repeated measurements of one unit counted as independent cases).

## S4. Uncertainty on a metric

**In short.** A metric on a few hundred test patients or a few training runs is an estimate whose error bar can match the gaps between top methods (Varoquaux and Cheplygina 2022). A bootstrap over whole patients gives its test-set part, repeated training the rest, and two models on the same patients need a paired comparison.

### A metric on a finite test set

Flagging 24 of the cohort’s 30 cases gives a sensitivity of 0.80, with standard error $\sqrt{0.8 \times 0.2/30} = 0.073$ and Wilson interval (M4 S2) 0.62 to 0.91 (ours). This binomial bar, for independent patients, is a best case: errors correlated across scans of one patient widen it (Varoquaux 2017) (Bouthillier et al. 2021).

For the AUC (S2) the pairs of a case and a non-case share patients, and the sample AUC has variance (standard background, not read) $$
\mathrm{Var}(\widehat A) = \frac{A(1-A) + (n_1-1)(Q_1-A^2) + (n_0-1)(Q_2-A^2)}{n_1 n_0},
$$ with $n_1$ cases, $n_0$ non-cases, $Q_1$ the probability that two random cases both outscore one non-case, and $Q_2$ that one case outscores two non-cases. For S2’s binormal model, $A = 0.80$, $n_1 = 30$ and $n_0 = 170$, the standard error is 0.043 (ours). Hanley and McNeil’s $Q_1 = A/(2-A)$ and $Q_2 = 2A^2/(1+A)$, exact for exponentially distributed scores (standard background, not read), give 0.050, 17% too large (ours). On one cohort, DeLong’s estimate (standard background, not read) is 0.041 (AUC 0.777, ours).

### The bootstrap over patients

The bootstrap recomputes a trained model’s metric on test sets redrawn with replacement from the original, and the percentile interval takes the 2.5% and 97.5% quantiles of these (Raschka 2018). Resampling cases and non-cases separately keeps 30 events in each (Agarwal et al. 2021). The unit drawn is S3’s unit of splitting: with three noisy scans per patient, resampling scans gives a spread of 0.025 against the true 0.043, and patients 0.041 (ours).

The 95% percentile interval covers the true AUC 0.80 in 0.93 ± 0.004 of 4,000 simulated cohorts. A high sample AUC comes with a small spread, so most misses lie above the truth. A DeLong interval on the logit scale, $\mathrm{logit}\,\widehat A \pm 1.96\,\mathrm{SE}/[\widehat A(1-\widehat A)]$ by the delta method, transformed back, covers about 0.95 (ours).

### Seeds, splits and searches as sources of variance

A test-set interval holds the trained model fixed. Retraining adds variance from the seeds of initialisation and data order, the data split, and the hyperparameter search, which should all be randomised (Bouthillier et al. 2021). More test patients do not reduce it. Over $n$ seeds the standard error of the mean score is the standard deviation of one run’s score over $\sqrt n$. Across cross-validation folds, whose scores correlate because they share training data, it is too small (Varoquaux 2017).

Take two methods with true difference $\delta = 0.01$ and seed standard deviation $\sigma = 0.02$. With three seeds each the difference of means has standard error $\sigma\sqrt{2/3} = 0.016$, and Welch’s t-test at the two-sided 5% level (S5) rejects in 5.5% of simulated runs, against 3.5% when there is no difference (ours). Detecting it with probability 0.8, the statistical power, needs $$
n = 2\left[\Phi^{-1}(0.975) + \Phi^{-1}(0.80)\right]^2 \frac{\sigma^2}{\delta^2} = 62.8,
$$ that is, 63 seeds per method (ours, normal approximation; 64 with the t-test).

### Paired comparisons on one test set

Two models tend to fail on the same patients, and (standard background, not read) $$
\mathrm{Var}(\widehat A_B - \widehat A_A) = \mathrm{Var}(\widehat A_A) + \mathrm{Var}(\widehat A_B) - 2\,\mathrm{Cov}(\widehat A_A, \widehat A_B),
$$ so a positive covariance narrows the difference’s spread. The paired bootstrap resamples patients once for both models (Bouthillier et al. 2021). For two models whose AUC estimates correlate at 0.84, it gives the difference a standard deviation of 0.024, close to the true 0.025, against 0.062 when the models are resampled separately (ours).

McNemar’s test compares two classifiers at fixed thresholds through the patients on whom they disagree (Raschka 2018). If 15 of 200 patients are right under A only and 5 under B only, its exact binomial p-value is 0.041 (ours).

**References for this section.**

- Varoquaux, *Cross-validation failure: small sample sizes lead to large error bars*, arXiv:1706.07581 (version 1, 23 June 2017; NeuroImage 2018). Text read for the binomial law as a best case for the error of a measured accuracy, the loss of degrees of freedom when samples come from the same subject, and the optimism of error bars computed across cross-validation folds.
- Bouthillier et al., *Accounting for variance in machine learning benchmarks*, arXiv:2103.03098 (version 1, 1 March 2021; MLSys 2021), CC BY 4.0. Text read for the sources of variance in a trained pipeline (data sampling, augmentation, initialisation, dropout, data order, and hyperparameter optimisation), the recommendation to randomise as many sources as possible, the binomial model of a test accuracy and its widening under correlated errors, and pairing of runs by seeding.
- Agarwal, Schwarzer, Castro, Courville, and Bellemare, *Deep reinforcement learning at the edge of the statistical precipice*, arXiv:2108.13264 (version 4, 5 January 2022; NeurIPS 2021), CC BY 4.0. Text read for stratified bootstrap resampling (runs resampled separately for each task).
- Raschka, *Model evaluation, model selection, and algorithm selection in machine learning*, arXiv:1811.12808 (version 3, 11 November 2020). Text read for the binomial standard error of a test accuracy, the bootstrap as an estimate of a sampling distribution, the percentile interval, the case for a paired test on one test set, and McNemar’s test with its continuity correction and exact binomial form.
- Varoquaux and Cheplygina, *Machine learning for medical imaging: methodological failures and recommendations for the future*, npj Digital Medicine 5 (2022) 48, CC BY 4.0. Text read for evaluation noise larger than the gains between top methods in medical-imaging challenges, and the sources of noise in experimental results.
- Ours: the standard error and Wilson interval of 24/30, the binormal values of $Q_1$, $Q_2$ and the exact standard error of the AUC, the empirical and DeLong standard errors of the running example, the 17% excess of Hanley-McNeil, the coverage of the percentile and logit-scale intervals with the Monte Carlo error of the coverage and the logit interval’s balanced misses, the scan and patient bootstraps, the standard error and power with three seeds (5.5%) and the 63 seeds (64 with the t-test), the paired and unpaired bootstraps, and the McNemar example; all checked by script.
- Standard background, not read: the variance of the sample AUC, DeLong’s and Hanley and McNeil’s estimators of it (with Hanley and McNeil’s closed-form $Q_1$, $Q_2$), the delta method for the logit interval, the law of total variance, the normal-approximation sample size for comparing two means, and the variance of a difference.

## S5. Tests, significance and multiple comparisons

**In short.** A p-value measures how unusual the data would be under no real difference and the test’s assumptions, not whether there is one or how large. Twenty independent comparisons without real differences give at least one “significant” result with probability 0.64, and Holm’s procedure caps it at 0.05.

### What a p-value says

A test starts from a null hypothesis $H_0$, such as equal AUCs of two models. The p-value is the probability, computed as if $H_0$ and every other assumption held, of a test statistic (here the AUC difference) at least as extreme as the observed one, and a test at level $\alpha$ rejects $H_0$ when it is at most $\alpha$ (Greenland et al. 2016) (Dror et al. 2018). Under a true $H_0$, $P(\text{p-value} \le \alpha') \le \alpha'$ for every level $\alpha'$ (standard background, not read).

It is not the probability that $H_0$ is true, the size of the effect, or the chance that a repeat study is significant (Greenland et al. 2016). A test’s statistical power (S4) is its probability of rejecting $H_0$ when a given difference is real. With S4’s three seeds per method, Welch’s test rejects for a true 0.01 difference in 5.5% of runs (3.5% without one), so “no significant difference” says almost nothing (ours). The difference with its interval (S4) says more.

### Paired tests

For two models scored on the same cases, the paired t-test asks whether the mean per-case difference is zero, the Wilcoxon signed-rank test ranks the absolute differences and needs them symmetric, not normal, and McNemar’s test (S4) counts disagreements (Demšar 2006) (Dror et al. 2018). A permutation test, swapping the models’ score ranks within cases (ours), and the paired bootstrap (S4) suit metrics like the AUC that are not means over cases (Dror et al. 2018). All need independent cases: patients, not scans (S3).

Across data sets, Wilcoxon’s test compares two methods, Friedman’s several (Demšar 2006). A t-test over the folds of one cross-validation rejects a true $H_0$ too often, as training sets overlap (Demšar 2006) (Raschka 2018).

### Many comparisons

The family-wise error rate is the chance of rejecting at least one true $H_0$. For $m$ independent comparisons without real differences it is $1-(1-\alpha)^m$: 0.64 for twenty at $\alpha = 0.05$ (ours). With p-values $p_1, \dots, p_m$ sorted as $p_{(1)} \le \dots \le p_{(m)}$:

- the Bonferroni correction rejects if $p_j \le \alpha/m$, so for any dependence, and whichever hypotheses are true, the family-wise rate is at most $\sum_{\text{true } H_0} P(p_j \le \alpha/m) \le m \cdot \alpha/m = \alpha$, as a union’s probability is at most the sum (ours),
- Holm’s procedure compares $p_{(j)}$ with $\alpha/(m-j+1)$ from the smallest up, stopping at the first failure: the same guarantee, at least as many rejections (Demšar 2006),
- Benjamini-Hochberg rejects the $j$ smallest for the largest $j$ with $p_{(j)} \le j\alpha/m$, keeping the false discovery rate, the expected share of true $H_0$ among rejections, at most $\alpha$ for independent tests (standard background, not read), not the family-wise rate (ours).

For p-values 0.001, 0.004, 0.012, 0.03, and 0.04 they reject two, three (Holm stops at $0.03 > 0.025$), and five (ours).

No correction repairs analyses chosen after seeing results or tests left unreported (S7) (Greenland et al. 2016).

**References for this section.**

- Greenland, Senn, Rothman, Carlin, Poole, Goodman, and Altman, *Statistical tests, P values, confidence intervals, and power: a guide to misinterpretations*, European Journal of Epidemiology 31 (2016) 337-350, PMC4877414, CC BY 4.0. Text read for the p-value as a probability under every assumption of the model, its misreadings (probability of the hypothesis, size of the effect, and replication), power, the interval before the test, and selective reporting.
- Demšar, *Statistical comparisons of classifiers over multiple data sets*, Journal of Machine Learning Research 7 (2006) 1-30. Text read for the paired t-test, the Wilcoxon signed-rank and Friedman tests over data sets, the elevated error of t-tests over cross-validation folds, the family-wise error, and Holm’s step-down procedure with its guarantee.
- Dror, Baumer, Shlomov, and Reichart, *The hitchhiker’s guide to testing statistical significance in natural language processing*, Proceedings of ACL 2018, 1383-1392, CC BY 4.0. Text read for the definition of the p-value and the significance level, the Wilcoxon signed-rank test with the null of symmetric differences, permutation and paired bootstrap tests, and the choice of a sampling-based test when the statistic’s distribution is unknown.
- Raschka, *Model evaluation, model selection, and algorithm selection in machine learning*, arXiv:1811.12808 (version 3, 11 November 2020). Text read for the overlap of training sets that makes cross-validated paired t-tests unreliable.
- Ours: the AUC example of a null hypothesis, the power of three seeds per method, the family-wise error rate formula and its value for twenty comparisons, the union bound for Bonferroni, the inclusion of Bonferroni’s rejections in Holm’s and Holm’s in Benjamini-Hochberg’s, the five-p-value example, the permutation test on ranks for models on different score scales, the Wilcoxon test’s rejections for skewed differences of mean zero, and the family-wise rate of Benjamini-Hochberg with real differences present; all checked by script.
- Standard background, not read: the validity of a p-value, P(p-value ≤ α′) ≤ α′ under a true null, and the Benjamini-Hochberg procedure and its control of the false discovery rate for independent tests.

## S6. Error budgets and the evaluation of stated uncertainty

**In short.** An error budget states each error of one predicted number as a standard deviation and combines them into one uncertainty, compared with the distance to a decision threshold. A stated uncertainty is checked by its coverage on test cases, and a shortfall takes many cases to detect.

### Standard uncertainties of Type A and Type B

A prediction’s error is its difference from the unknown true value, and its uncertainty says how large that error may plausibly be. A systematic error is the part that would remain in the mean of many repeated predictions, and a random error the part that varies around that mean. A recognised systematic effect is corrected, not covered by a wider band, and only the uncertainty of the correction enters the budget (Taylor and Kuyatt 1994) (JCGM 2008).

Corrected for its proportional bias by inverting the line of $y$ on $x$ fitted to S1’s 200 pairs, $\hat x = (y - 0.123)/0.886$, the surrogate’s errors against the solver shrink in standard deviation from 0.186 s to 0.17 s (ours). Each error enters as a standard uncertainty $u_i$, a standard deviation, of Type A if evaluated statistically from repeated observations, as here, and of Type B if from a bound or a specification. A grid study’s band (M2 S6), taken as a bound $\pm a$, $a = 0.05$ s, is read, with nothing else known, as a rectangular distribution, $u_\mathrm{num} = a/\sqrt3 = 0.029$ s (Taylor and Kuyatt 1994). Model-form error appears in no study of inputs or meshes (M4 S4), only against measurements. We take 0.10 s (illustrative). This fixed unknown offset enters as the standard deviation of a distribution of belief, as the GUM allows (JCGM 2008).

### Combining: root-sum-square, bounds and the coverage factor

The total error is the sum of the three, so its variance is

$$
u_c^2 = \sum_i u_i^2 + 2\sum_{i<j} \rho_{ij}\, u_i u_j ,
$$

with $\rho_{ij}$ the correlation of errors $i$ and $j$. This is the law of propagation of uncertainty for a sum, and the root-sum-square when the errors are uncorrelated (Taylor and Kuyatt 1994). Here the combined standard uncertainty is $u_c = \sqrt{0.17^2 + 0.029^2 + 0.10^2} = 0.199$ s (ours).

The expanded uncertainty $U = k u_c$, with coverage factor $k$, gives the band $\hat x \pm U$. For a Gaussian error $k = 2$ covers 95.45% (Taylor and Kuyatt 1994). Here $U = 0.399$ s (ours). The plain sum, 0.299 s, is $u_c$ with $\rho = 1$ for every pair, and $\rho = 0.5$ between the surrogate and model-form errors gives $u_c = 0.238$ s (ours).

A sum of bounds is a bound, but a root-sum-square of bounds is not. For uniform errors within $\pm 0.15$ and $\pm 0.05$ s, 5.8% of cases exceed their root-sum-square, 0.158 s (ours), and a bound placed in the formula unconverted yields an uncertainty of ill-defined meaning (JCGM 2008).

### Against a decision threshold

Suppose the corrected surrogate predicts 2.55 s and the decision changes at 3.0 s (illustrative). The margin, 0.45 s, exceeds $U = 0.399$ s, and, for Gaussian surrogate and model-form errors, an error beyond it has probability 1.2%. With $\rho = 0.5$, $U = 0.476$ s crosses the threshold, and the probability is 2.9% (ours), so the assumed correlations and $k$ are reported with $U$ (Taylor and Kuyatt 1994). t8 §4 applies this.

### Checking a stated uncertainty on test data

A surrogate reporting $\hat x \pm 1.96 \times 0.17$ s, its Type A term alone, as a 95% interval contains the true value with probability 0.905 (ours). If it covers 54 of 60 test cases, the observed coverage $\hat c = N_\mathrm{in}/N = 0.900$ has the Wilson interval (M4 S2) \[0.798, 0.954\], which contains 0.95, and 60 cases with no shared error miss the shortfall with probability 0.66 (ours). To tell 0.90 from 0.95 with a one-sided 5% test and power 0.8, the normal approximation needs

$$
N = \left(\frac{\Phi^{-1}(0.95)\sqrt{0.95 \cdot 0.05} + \Phi^{-1}(0.80)\sqrt{0.90 \cdot 0.10}}{0.95 - 0.90}\right)^2 \approx 150
$$

test cases (ours). The binomial count is a best case that treats cases as independent (Varoquaux 2017). Three scans of one patient that share one error count as one case (S3), so at $c = 0.90$ the standard error of $\hat c$ from 60 such scans is that of 20 cases, 0.067 rather than 0.039 (ours).

Coverage is read with width, per subgroup, and at several levels in a calibration plot for intervals, and a conformal interval keeps its guarantee only on cases not used to calibrate it (M4 S2, S3).

**References for this section.**

- Taylor and Kuyatt, *Guidelines for evaluating and expressing the uncertainty of NIST measurement results*, NIST Technical Note 1297, 1994 edition (National Institute of Standards and Technology). Text read for error against uncertainty, corrections for systematic effects, Type A and Type B evaluation, the rectangular distribution for a bound, the law of propagation of uncertainty with covariances and the root-sum-of-squares, expanded uncertainty with the coverage factor and the Gaussian coverage of $k = 2$, and reporting $U$ with $k$.
- Joint Committee for Guides in Metrology, *Evaluation of measurement data: Guide to the expression of uncertainty in measurement* (GUM), JCGM 100:2008. Text read for applying known corrections instead of enlarging the uncertainty, a realistic rather than a “safe” uncertainty, the ill-defined meaning of a maximum bound placed in the propagation formula, the probability of a Type B evaluation as a degree of belief, and a systematic effect of unknown fixed value evaluated from an a priori distribution.
- Varoquaux, *Cross-validation failure: small sample sizes lead to large error bars*, arXiv:1706.07581 (version 1, 23 June 2017; NeuroImage 2018). Text read for the binomial law of a test-set count as a best case that ignores correlation between samples.
- Ours: the Type A term of the running example, the error of the corrected prediction by inverting the fitted line, the combined and expanded uncertainty of the budget, the plain sum as full correlation, the correlation term at $\rho = 0.5$, the share of uniform errors beyond the root-sum-square of two bounds, the threshold example with its probabilities, the coverage of an interval that omits two terms, the chance that 60 cases with no shared error miss the shortfall, the test size, and the standard error of clustered test cases. All are checked by script.
- Standard background, not read: the normal-approximation sample size for a one-sided test of a proportion, and the design effect of clustered test cases.

## S7. Baselines, evidence and reporting

**In short.** A gain over a baseline counts only if the baseline had a fair chance, and an ablation shows which part of a method produced it. Clinical evidence is judged by its test data, design, and reporting, and a random-effects meta-analysis pools centres, with a prediction interval for a new one.

### Baselines and ablations

A baseline is what a new method must beat. Trivial ones (the majority class, the constant mean, and the last value carried forward) can be hard to beat: at sensitivity 0.80, S2’s risk score is less accurate than always answering “no thrombus” (0.661 against 0.850), though always “no” has AUC 0.5. The metric must match the use (S2). S1’s constant mean scores VRMSE 1. A strong baseline is the best classical method, tuned with equal effort. An underestimated one is weak. A learned solver should be compared at equal accuracy or equal runtime with an efficient numerical method (McGreivy and Hakim 2024), as in pn6 §2-§4. Clinical practice without imaging is a baseline too (Varoquaux and Cheplygina 2022).

An ablation removes one component at a time and measures again. Without it the source of a gain stays hidden, and sometimes one change among several produced all of it (Lipton and Steinhardt 2018). S4 gives the interval each comparison needs, pn6 §7 what to report.

### Study designs, risk of bias and reporting

Evidence for a clinical model grows from apparent performance through internal to external validation (S3) (Collins et al. 2024a). Retrospective studies use existing records, prospective ones collect data forward. A model that changes treatment is a health intervention, tested in a randomised trial on patient outcomes (Varoquaux and Cheplygina 2022). t8 ranks these designs.

PROBAST+AI rates a study in four domains, from participants to analysis, for the risk of bias of its performance estimates, in either direction, and for applicability (Moons et al. 2025). TRIPOD+AI is a 27-item reporting checklist, not a quality tool. CONSORT-AI covers trial reports (Collins et al. 2024b). Favourable external validations are more likely to be published (Collins et al. 2024a).

### Pooling studies: random-effects meta-analysis

Five centres report AUCs 0.80, 0.74, 0.85, 0.70, and 0.78 (Figure 1). Internal-external cross-validation gives such a table, often as a forest plot, for a modelling procedure, each centre scored by a model fitted without it (Collins et al. 2024a). Each AUC $\hat A_j$ goes to the logit scale, $\hat\theta_j = \log[\hat A_j/(1-\hat A_j)]$, with standard error $s_j$, the Hanley-McNeil one (S4) divided by $\hat A_j(1-\hat A_j)$ (delta method, M4 S1).

A fixed-effect analysis assumes one true value and weights centre $j$ by $w_j = 1/s_j^2$. Cochran’s statistic $$
Q = \sum_{j=1}^{n_c} w_j\,(\hat\theta_j - \bar\theta)^2 , \qquad \bar\theta = \frac{\sum_j w_j \hat\theta_j}{\sum_j w_j} ,
$$ is 4.61, approximately chi-squared on $n_c - 1 = 4$ degrees of freedom (p-value 0.33). The I² statistic $I^2 = \max[0,\,(Q - n_c + 1)/Q] = 0.13$ estimates the share of the observed spread that is not sampling error (IntHout et al. 2016). Hanley-McNeil errors are too large here (S4) and hide heterogeneity: exact ones give $I^2 = 0.36$. A random-effects meta-analysis gives each centre its own true value $\theta_j$, drawn from a Gaussian with mean $\mu$ and between-centre variance $\tau^2$, so $\hat\theta_j$ has variance $s_j^2 + \tau^2$, with $s_j$ known. With the DerSimonian-Laird estimate and weights $w_j^* = 1/(s_j^2 + \hat\tau^2)$, $$
\hat\tau^2 = \max\Big[0,\ \frac{Q - n_c + 1}{\sum_j w_j - \sum_j w_j^2/\sum_j w_j}\Big] , \qquad \hat\mu = \frac{\sum_j w_j^*\hat\theta_j}{\sum_j w_j^*} , \qquad \mathrm{se}(\hat\mu) = \Big(\sum_j w_j^*\Big)^{-1/2} ,
$$ $\hat\tau^2 = 0.0145$ and the pooled AUC, the inverse logit of $\hat\mu$, is 0.780, 95% confidence interval \[0.726, 0.826\] ($\hat\mu \pm 1.96\,\mathrm{se}(\hat\mu)$).

That interval is for $\mu$. A new centre’s true value scatters about $\mu$ with standard deviation $\tau$, independently of $\hat\mu$, so the variances add, and the nominal 95% prediction interval for its true AUC is $$
\hat\mu \pm t_{0.975,\,n_c-2}\,\sqrt{\hat\tau^2 + \mathrm{se}(\hat\mu)^2} ,
$$ here \[0.659, 0.867\] (IntHout et al. 2016), twice as wide. Student’s $t$ quantile on $n_c - 2$ degrees of freedom, $t_{0.975,3} = 3.18$, is a convention. With $\hat\tau^2 = 0$ and 1.96 the two intervals coincide. The quantile alone widens the interval by 3.18/1.96 = 1.6, and $\hat\tau^2$ by 1.3. The interval assumes Gaussian effects and a new centre exchangeable with the five (IntHout et al. 2016). The non-significant $Q$ says little: with this $\hat\tau^2$ the test rejects in 8% of simulated meta-analyses (ours).

**Figure 1.** Each square and line is a centre’s AUC and 95% confidence interval, the diamond is the pooled AUC with its confidence interval, and the outlined bar is the prediction interval for a new centre’s true AUC. The axis is the logit scale labelled in AUC. Synthetic data, ours, every drawn number checked by script.

**References for this section.**

- Collins, Dhiman, Ma, Schlussel, Archer, Van Calster, Harrell et al., *Evaluation of clinical prediction models (part 1): from development to external validation*, BMJ 384 (2024) e074819, CC BY 4.0. Text read for internal and external validation, internal-external cross-validation by centre with a forest plot, that internal-external cross-validation scores each centre with a model developed without it, and publication bias in external validation.
- Collins, Moons, Dhiman, Riley, Beam, Van Calster, Ghassemi et al., *TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods*, BMJ 385 (2024) e078378, CC BY 4.0. Text read for the 27-item checklist, its scope, that it is not a quality appraisal tool, and the scope of CONSORT-AI.
- Moons, Damen, Kaul, Hooft, Andaur Navarro, Dhiman, Beam et al., *PROBAST+AI: an updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods*, BMJ 388 (2025) e082505, CC BY-NC 4.0. Text read for the four domains, risk of bias in either direction, and applicability.
- IntHout, Ioannidis, Rovers, and Goeman, *Plea for routinely presenting prediction intervals in meta-analysis*, BMJ Open 6 (2016) e010247, CC BY-NC 4.0. Text read for the meaning of $I^2$ and $\tau$, the prediction interval, its form, its coincidence with the confidence interval without heterogeneity, and its assumptions.
- McGreivy and Hakim, *Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations*, arXiv:2407.07218 (version 1, 9 July 2024), CC BY 4.0. Text read for the definition of a weak baseline and the two rules for comparisons with numerical solvers.
- Lipton and Steinhardt, *Troubling trends in machine learning scholarship*, arXiv:1807.03341 (version 2, 26 July 2018). Text read for missing ablations and unidentified sources of empirical gains.
- Varoquaux and Cheplygina, *Machine learning for medical imaging: methodological failures and recommendations for the future*, npj Digital Medicine 5 (2022) 48, CC BY 4.0. Text read for simple and clinical baselines and for a deployed model as a health intervention, tested in randomised trials on patient outcomes.
- Ours: the baseline numbers of the running example, the five-centre meta-analysis (standard errors, $Q$, $I^2$, $\tau^2$, pooled AUC, confidence and prediction intervals, their width ratio, and the factor of the $t$ quantile), the power of the $Q$ test, the heterogeneity with exact binormal standard errors, and the split of the prediction interval’s widening; all checked by script.
- Standard background, not read: persistence as a baseline, retrospective and prospective studies, the logit transform and the delta method, Cochran’s $Q$ and its chi-squared reference, the $I^2$ formula, the DerSimonian-Laird estimator, the $t$ quantile on $n_c - 2$ degrees of freedom, the random-effects model with known within-centre variances, the inverse-variance pooled mean and its standard error, and the inverse-logit reading of the pooled AUC.

## References

- Agarwal et al. 2021. Deep Reinforcement Learning at the Edge of the Statistical Precipice. https://arxiv.org/abs/2108.13264
- Bouthillier et al. 2021. Accounting for Variance in Machine Learning Benchmarks. https://arxiv.org/abs/2103.03098
- Cawley and Talbot 2010. On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf
- Collins et al. 2024a. Evaluation of clinical prediction models (part 1): from development to external validation. https://pmc.ncbi.nlm.nih.gov/articles/PMC10772854/
- Collins et al. 2024b. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/
- Demšar 2006. Statistical Comparisons of Classifiers over Multiple Data Sets. https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf
- Dror et al. 2018. The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing. https://aclanthology.org/P18-1128.pdf
- Giavarina 2015. Understanding Bland Altman analysis. https://pmc.ncbi.nlm.nih.gov/articles/PMC4470095/
- Greenland et al. 2016. Statistical tests, P values, confidence intervals, and power: a guide to misinterpretations. https://pmc.ncbi.nlm.nih.gov/articles/PMC4877414/
- IntHout et al. 2016. Plea for routinely presenting prediction intervals in meta-analysis. https://pmc.ncbi.nlm.nih.gov/articles/PMC4947751/
- JCGM 2008. Evaluation of measurement data - Guide to the expression of uncertainty in measurement (JCGM 100:2008). https://www.bipm.org/documents/20126/2071204/JCGM_100_2008_E.pdf
- Kapoor and Narayanan 2022. Leakage and the Reproducibility Crisis in ML-based Science. https://arxiv.org/abs/2207.07048
- Lipton and Steinhardt 2018. Troubling Trends in Machine Learning Scholarship. https://arxiv.org/abs/1807.03341
- Maier-Hein et al. 2022. Metrics reloaded: Recommendations for image analysis validation. https://arxiv.org/abs/2206.01653
- McGreivy and Hakim 2024. Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations. https://arxiv.org/abs/2407.07218
- Moons et al. 2025. PROBAST+AI: an updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods. https://pmc.ncbi.nlm.nih.gov/articles/PMC11931409/
- Raschka 2018. Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning. https://arxiv.org/abs/1811.12808
- Reinke et al. 2023. Understanding metric-related pitfalls in image analysis validation. https://arxiv.org/abs/2302.01790
- Taylor and Kuyatt 1994. NIST Technical Note 1297 1994 Edition. https://nvlpubs.nist.gov/nistpubs/Legacy/TN/nbstechnicalnote1297.pdf
- Van Calster et al. 2019. Calibration: the Achilles heel of predictive analytics. https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996/
- Varma and Simon 2006. Bias in error estimation when using cross-validation for model selection. https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/
- Varoquaux 2017. Cross-validation failure: small sample sizes lead to large error bars. https://arxiv.org/abs/1706.07581
- Varoquaux and Cheplygina 2022. Machine learning for medical imaging: methodological failures and recommendations for the future. https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663/
- Vickers et al. 2019. A simple, step-by-step guide to interpreting decision curve analysis. https://pmc.ncbi.nlm.nih.gov/articles/PMC6777022/
