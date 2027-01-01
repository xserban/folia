# Evaluation and clinical statistics

Source: https://xserban.github.io/folia/background/posts/m8-evaluation-statistics/ · Version 0.12 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Giavarina 2015, Correlation and linear regression], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture teaches how to judge the result of a study with a learned model of flow, vessels, or patients: what an error, a correlation, an area under a curve, or a p-value shows, and what it leaves open. It follows one constructed study from the abstract to a verdict. No other lecture is needed beforehand.*

## Introduction

A paper on a learned model of blood flow usually ends with a few numbers: an error of 1%, a correlation of 0.98, an area under a curve of 0.80, a p-value of 0.04. Even if each of them was calculated correctly, a reader can draw the wrong conclusion from it. A number of this kind answers one narrow question about one group of patients. The conclusion in the abstract is often wider.

This lecture teaches how to read such numbers. It assumes no statistics beyond a first course, and it can be read without the lectures on blood flow, clotting, or learned models that build on it.

**Running example.** We constructed a study, with invented patients and numbers, that returns through the whole lecture. Its subject is a widened artery in which blood stays long and can clot. A flow simulation, the *solver*, calculates how many seconds the blood stays in the widened part, the residence time. A network has learned to give the same number from a CT scan within seconds. A second step turns the number, together with the age of the patient, into a risk between 0 and 100%. The abstract says:

1.  In 200 patients of our hospital, the network agreed with the solver, with a correlation of 0.98.
2.  The risk score separated the 30 patients who developed a clot within one year from the other 170, with an area under the curve of 0.80.
3.  It recognised 24 of the 30 patients with a clot.
4.  It gave the right answer in significantly more patients than an established score (p = 0.04).
5.  It can guide treatment in other hospitals.

The first four sentences report what was found in 200 patients. The fifth is a promise about patients whom nobody has examined yet. The question of the lecture is how much of this promise the first four sentences support.

**Outline.** The background recalls what a standard error and a 95% interval are. Sections 1 and 2 treat predicted fields and measured quantities: how large an error is, and when two methods agree. Sections 3 and 4 turn to patients, with right and wrong alarms, the ranking of patients, and stated risks. Sections 5 to 7 ask whether a good score could have come from the choice of the data or from chance, and what a test of significance adds. Section 8 explains two results of clinical trials: the proof that a method is not much worse, and the ratio of event rates. Section 9 compares an error with the distance to a decision. Sections 10 to 12 leave the single number and look at the rivals, at the design of the study, and at several studies together. Section 13 returns to the abstract and reads it again.

**To remember.** Before judging a number, write down which question it answers, in which patients, and compared with what. Most disputes about a result are settled at this step.

## Background: samples, spreads, and intervals

**In short.** A study examines a sample and wants to say something about all patients of the same kind. The spread of the patients describes how much they differ from each other. The standard error describes how far the result of the study would move if other patients had been drawn. It shrinks with the square root of the number of patients, and it does not contain mistakes in the design.

### Spread and standard error

The *mean* of a list of values is their sum divided by their number. The standard deviation describes how far the values typically lie from the mean. It is the square root of the mean squared distance. For many quantities, a histogram of the values has roughly the shape of a bell, the *normal curve*. About 68% of the values then lie within one standard deviation of the mean, and about 95% within 1.96 standard deviations. Clinical quantities are often lopsided, and then these two shares are only approximate.

A study sees a sample. If it were repeated with other patients of the same kind, its mean would come out slightly different each time. The standard deviation of the result over such imagined repetitions is the standard error. For a mean of $n$ independent values with the standard deviation $s$ it is $s/\sqrt{n}$. Four times as many patients halve it.

The two are easily confused, because both are written with the sign ±. A standard deviation says how much *patients* differ, and it does not shrink when more of them are examined. A standard error says how uncertain the *mean* is. A paper that writes “2.2 ± 0.1 s” has to say which of them is meant.

### A 95% interval

The result plus and minus 1.96 standard errors gives a 95% confidence interval. If the standard error itself was estimated from few values, the factor is larger. It is then taken from the *t-distribution*, for example 2.78 for five values. The 95% belong to the procedure: if the study were repeated many times, and every assumption held, about 95 of 100 such intervals would contain the true value. Whether the one interval in the paper is among them is not known. As a working reading, the interval lists the true values that are reasonably compatible with the data.

An interval contains only what the repetition would change, which is chance in the choice of patients. If all patients came from a clinic for severe cases, or if the scanner measured 10% too much, every repetition has the same fault, and the interval is narrow round a wrong value.

### Shares, odds, and log-odds

A *share* of 20% corresponds to odds of 20 to 80, or 0.25. Odds have no upper limit, and their logarithm runs from minus to plus infinity with zero at a share of 50%. This logarithm, the *logit*, is used in this lecture for two purposes. Shifting every risk by the same amount is meaningful on this scale, where no risk can leave the range from 0 to 100%, and the results of several studies can be averaged on it.

**To remember.** At every “±”, ask whether it describes the spread of patients or the uncertainty of a mean. Neither contains a fault that all patients of the study share.

## 1. Errors of a field

**In short.** A relative error is an error divided by a scale, and the choice of the scale can change the percentage tenfold. A mean over many points and many patients can hide the place and the patient that matter. An error of a field is therefore readable only with its denominator, its weights, and its worst cases.

A surrogate model, such as the network of our study, often predicts a whole field: the velocity at a million points, or the pressure over time. The result is a list of differences between prediction and reference. We say *reference* and not truth, because the reference is itself a simulation or a measurement with an error. The most common summary is the root-mean-square error, RMSE: square all differences, take the mean, and take the root. It has the unit of the quantity, and large differences count more than small ones.

### The denominator

An error of 0.7 mmHg says little until it is compared with something. Two scales are common. Let $u_i$ be the reference at point $i$, $v_i$ the prediction, and $\bar u$ the mean of the reference. The normalised error divides by the size of the reference, and the variance-scaled error by its swing round the mean:

$$
\text{nRMSE} = \sqrt{\frac{\sum_i (v_i-u_i)^2}{\sum_i u_i^2}}, \qquad
\text{VRMSE} = \sqrt{\frac{\sum_i (v_i-u_i)^2}{\sum_i (u_i-\bar u)^2}} .
$$

In our study the network also predicts the pressure in the artery between two heartbeats. It falls from 90 to 64 mmHg within 0.55 s. The predicted curve falls a little too slowly, and at the end it is 1.1 mmHg too high. The RMSE is 0.67 mmHg. Divided by the size of the pressure this is 0.9%, and divided by the swing it is 9%.

> **Calculation.** The error of the pressure curve against two denominators: Typical error (RMSE) over 56 times: 0.67 mmHg; Typical size of the pressure (root mean square): 76.6 mmHg, so 0.67 ÷ 76.6 = 0.9%; Swing of the pressure round its mean (standard deviation): 7.7 mmHg, so 0.67 ÷ 7.7 = 8.7%

Neither number is wrong. The first compares the error with a pressure that is always far above zero. The second compares it with the change that the network had to predict. The test for a denominator is a prediction without any content. A flat line at the mean pressure misses the whole fall, and it has a normalised error of only 10%. Its variance-scaled error is 100%. With the second scale, a value of 100% therefore marks an error as large as that of the flat line at the mean, whatever the quantity.

> **Calculation.** A flat line at the mean pressure as a prediction: Its error is the swing itself, 7.7 mmHg; Against the size: 7.7 ÷ 76.6 = 10%; Against the swing: 7.7 ÷ 7.7 = 100%

For pressure there is a further reason for care. In an incompressible flow between rigid walls only differences of pressure drive the blood, so the zero of the scale is free. If 60 mmHg are subtracted from both curves, nothing has changed in the flow, and the normalised error rises from 0.9% to 3.7%. The variance-scaled error stays the same (Figure 1). It is protected only against a shift of both curves. If the prediction alone lies 8 mmHg too high throughout, its variance-scaled error is 104%, although every difference of pressure in it is right. Where only differences count, a constant offset has to be removed before the error is calculated.

> **Calculation.** The same error after 60 mmHg have been subtracted from both curves: Typical size of the pressure above 60 mmHg: 17.9 mmHg; 0.67 ÷ 17.9 = 3.7%; The swing round the mean stays 7.7 mmHg, and so does the ratio of 8.7%

> **Calculation.** A prediction with the right shape that lies 8 mmHg too high: RMSE: 8 mmHg; Against the swing: 8 ÷ 7.7 = 104%

**Figure 1.** The same two curves give a small or a large percentage, depending on the scale by which the error is divided. The reference and the prediction are drawn above, and the two relative errors below them. *Try:* subtract a constant from both curves. The distance between them and the variance-scaled error stay the same, while the normalised error grows. *Simplified:* one constructed curve without noise.

The benchmark collections for learned flow models differ in this choice, so their percentages cannot be placed side by side (**pn6** gives the reasons and an example with a sine curve).

### Means over points, and means over patients

Two averages stand between the differences and the published number: one over the points of a patient, and one over the patients. Each of them has weights, whether the paper names them or not.

The points of a mesh are not spread evenly. A mesh is fine at the wall and coarse in the middle. A plain mean over its points counts the wall many times, and a mean weighted with the size of the cells counts each cubic millimetre once. Both can be useful, and they answer different questions.

For the mean over patients there are again two ways, and they can disagree strongly. Take ten patients in whom the drop of pressure along the vessel is predicted, each with an error of 1 mmHg. In nine of them the drop is 2 mmHg, and in the tenth it is 40. The relative error is 50% in nine patients and 2.5% in one, and the mean of these percentages is 45%. If all values are first put into one sum, the result is 8%, because the one large drop fills the denominator. The second number describes no single patient: its errors come mostly from the nine, and its scale almost wholly from the tenth. If the tenth were predicted without any error, it would still be 7.4%.

> **Calculation.** Ten patients, each with an error of 1 mmHg in the pressure drop: Nine drops of 2 mmHg: 1 ÷ 2 = 50% each. One drop of 40 mmHg: 1 ÷ 40 = 2.5%; Mean of the ten percentages: (9 × 50% + 2.5%) ÷ 10 = 45%; All values in one sum: √(10 × 1²) ÷ √(9 × 2² + 40²) = 3.16 ÷ 40.4 = 7.8%

> **Calculation.** The same ten patients, if the tenth is predicted without any error: Errors of the other nine in one sum: √(9 × 1²) = 3.00; 3.00 ÷ 40.4 = 7.4%

Means also hide rare failures. If 99 cases have an error of 1% and one has an error of 50%, the mean is 1.5%. A median would be 1%. A reader who wants to use the model for the next patient needs the worst cases and the share of cases above a stated error.

> **Calculation.** One hundred cases, one of them badly wrong: (99 × 1% + 1 × 50%) ÷ 100 = 1.5%

Crowded samples, and a weighted mean

The effect of the weights can be calculated with the pressure curves of the running example. At 56 even times the RMSE is 0.67 mmHg. If the 56 times crowd at the beginning, where the two curves have not yet separated, the same formula gives 0.53 mmHg. Nothing about the prediction has changed.

> **Calculation.** The same two curves, sampled more densely at the beginning: 56 even times: 0.67 mmHg; 56 times at 0.55 s × (j ÷ 55)², j from 0 to 55: 0.53 mmHg; The crowded times, each weighted with half the distance between its neighbours: 0.66 mmHg

The remedy is to weight each value with the length of time, or the volume, that it stands for. If $w_i$ is this length, the mean squared error is $\sum_i w_i (v_i-u_i)^2 / \sum_i w_i$. With these weights the crowded samples give 0.66 mmHg again, up to the error of the sampling itself. The formula approximates an integral, so its value no longer depends on where the points lie, as long as they are dense enough. This is also the reason why an error in the sense of an integral, the relative $L^2$ error, equals the simple nRMSE only on an even grid.

**To remember.** If a mesh or a time grid is uneven, ask whether the error was weighted. Without weights, the grid is part of the result.

### The quantity that is needed

The last question is whether the field is the right object at all. A doctor or an engineer rarely needs the mean error of a velocity. They need the largest pressure drop, the friction of the blood at one place of the wall, or the residence time. Such a quantity can be much worse than the field: friction depends on how the velocity changes close to the wall, and a small error there disappears in the mean over the whole volume. It can also be better, if errors of opposite sign cancel. Neither can be read from the error of the field. The needed quantity has to be calculated from the prediction and compared by itself.

**To remember.** For a relative error, ask three things: what stands in the denominator, how points and patients were weighted, and how large the error is in the worst cases and in the quantity that is needed.

## 2. Agreement of two methods

**In short.** A correlation says how well the points lie on some straight line. It does not say that the line is the right one, and it rises when the patients differ more from each other. Whether one method can replace another is answered by the differences between them, in the unit of the quantity, compared with a limit that was fixed before. For outlines on a scan, the usual overlap score depends strongly on the size of the structure.

After the field we turn to a single number for each patient that is obtained in two ways: the residence time from the network and from the solver, or a pressure from a cuff and from a catheter. The reader wants to know whether the new method can stand in for the old one.

### Two weaknesses of a correlation

The correlation $r$ is 1 if all points lie on a rising straight line, and 0 if knowing one value does not help to place the other on a line. Two properties make it unsuitable as a measure of agreement.

It ignores the position and the slope of the line. A network that multiplies every residence time by 1.3 has a correlation of 1 with the solver, and it is wrong in every patient, by 0.65 s on average. A methods paper states it directly: two methods can be strongly correlated and still not agree [Giavarina 2015, Correlation and linear regression].

> **Calculation.** A network that multiplies every value by 1.3: Correlation with the solver: 1.00; Mean difference: 0.3 × 2.17 s = 0.65 s

It also depends on the patients. The more they differ, the more easily the points form a line.

The residence times in our study range from 0.65 to 6.1 s, and the correlation between network and solver is 0.98. In the 59 patients whose times lie between 1.7 and 2.3 s, the same network with the same errors has a correlation of 0.76.

> **Calculation.** The same network in patients who resemble each other: 59 of the 200 patients lie between 1.7 and 2.3 s; Their correlation is 0.76, against 0.98 in all 200

So a correlation from a mixed group cannot be compared with one from a uniform group, and a study can raise it by including extreme patients. A p-value for the correlation helps even less. Two methods that were built to measure the same thing are related, and showing that the relation is not zero shows nothing about its quality.

### Limits of agreement

The direct way is to subtract. For each patient, take the difference between the two methods. The mean of the differences is the *bias*, the part by which the new method is shifted. The mean plus and minus 1.96 standard deviations of the differences gives the limits of agreement. If the differences follow roughly a normal curve, about 95% of the patients lie between them. The plot that shows the differences against the mean of the two methods, or against the reference, bears the names of Bland and Altman. Drawn against the reference, it is suitable only if the reference itself scatters little compared with the differences between the patients, as we assume for the solver. Otherwise the scatter of the reference alone makes the differences, new method minus reference, sink towards the right: where the reference is too high by chance, the difference is too low.

In our study the network gives on average 0.12 s less than the solver, and the limits reach from −0.46 to 0.22 s. The plot in Figure 2 shows more. The differences sink towards the right. In the 31 patients with more than 3 s, the network gives 0.27 s too little on average. These are the patients whose blood stays longest, and for them the study was made.

> **Calculation.** Limits of agreement for the residence time, 200 constructed patients: Mean of the differences, network minus solver: −0.12 s; Standard deviation of the differences: 0.17 s; −0.12 ± 1.96 × 0.17: from −0.46 to 0.22 s

> **Calculation.** The patients with a residence time above 3 s: 31 of the 200 patients; Mean difference, network minus solver: −0.27 s

**Figure 2.** A high correlation and a wrong value go together. The first panel draws the network against the solver, with the line of equality. The second draws the difference against the solver, with the bias and the limits of agreement. *Try:* choose the network that multiplies by 1.3. The correlation becomes 1 and the differences grow. Then return to the network of the study, keep only patients with similar times, and watch the correlation fall. *Simplified:* 200 constructed patients, and the solver is taken as the reference.

One pair of limits for all patients hides such a slope. Limits for groups of patients, or a line through the differences, describe it better. The box below gives a common cause.

Limits of agreement do not decide by themselves whether the agreement is sufficient. Whether the range is narrow enough follows only from the biological or clinical purpose [Giavarina 2015, Bias and agreement limits]. The largest acceptable difference should therefore be fixed before the data are seen. For the residence time, half a second may be harmless in one use and decisive in another. Section 9 shows how such a limit follows from a decision, and **hc1** (section 5) calculates what published limits mean for a single patient.

Why the differences slope, and what the reference adds

Two effects shape the differences and do not come from a careless network.

A slope has a common cause. A network that is trained to make its mean squared error small pulls uncertain predictions towards the middle, so that high values come out too low and low values too high.

The differences also contain the error of the reference. If the reference scatters by itself, even two measurements with the reference method do not agree perfectly. A study that measured each patient twice with this method can say how much of the width of the limits is due to it.

**To remember.** Look at the plot of the differences for a slope, and ask whether the reference was repeated. Without a repetition, the limits contain the errors of both methods, and nobody can say how much belongs to the new one.

A single number for agreement: the intraclass correlation

Some papers report an intraclass correlation coefficient, ICC, which punishes a shift and a wrong scale. It is the share of the total variance that comes from real differences between patients. If $\sigma_s^2$ is the variance between patients, $\sigma_m^2$ the variance due to a shift between the methods, and $\sigma_e^2$ the remaining variance, then

$$
\text{ICC} = \frac{\sigma_s^2}{\sigma_s^2+\sigma_m^2+\sigma_e^2} .
$$

This is the version for *absolute agreement*. Another version, for *consistency*, leaves out $\sigma_m^2$ and forgives a constant shift, so the paper has to say which one it used.

The network that multiplies by 1.3 has a correlation of 1 and an ICC of 0.81. The ICC keeps the other weakness of the correlation, because the variance between patients stands in it. For the network of our study it is 0.97 in all patients and 0.68 in the 59 similar ones.

> **Calculation.** Intraclass correlation for absolute agreement: All 200 patients: 0.97; The 59 patients between 1.7 and 2.3 s, same network: 0.68; The network that multiplies by 1.3, all 200 patients: 0.81

**To remember.** An ICC can detect a shift that a correlation misses. It still depends on how different the patients are, so ask for the limits of agreement beside it.

### Overlap of two outlines

A model of flow starts from an outline of the vessel on a scan. A network that draws it is compared with an expert by the overlap of the two shapes. The Dice score is twice the shared volume divided by the sum of the two volumes. The intersection over union, IoU, is the shared volume divided by the volume that at least one of them covers. Both are 1 for identical shapes and 0 for separate ones.

The overlap depends on the size of the structure. If one voxel is missed, a structure of 4 voxels has a Dice score of 0.86 and a structure of 1,000 voxels one of 0.9995. A shift of the whole outline by one voxel costs a thin branch far more than the aorta (Figure 3). A single pixel changes the score of a small structure noticeably [Reinke et al. 2023, Figure in Extended Data], as a catalogue of such pitfalls shows. Scores for vessels of different width can thus not be compared, and if all voxels of all structures are counted together, the large ones cover up the errors in the small ones.

> **Calculation.** One voxel of the reference is missed: Structure of 4 voxels: 2 × 3 ÷ (4 + 3) = 0.86; Structure of 1,000 voxels: 2 × 999 ÷ (1,000 + 999) = 0.9995

**Figure 3.** The same shift by one voxel costs a thin vessel more overlap than a wide one. Two outlines of a round vessel are drawn, the second one voxel to the right. Voxels covered by both are filled, and the others are marked by their outline. *Try:* change the width of the vessel. *Simplified:* one slice, a round vessel, and an error that is a pure shift.

An overlap says nothing about the place of the error either. A few voxels at the narrowest point of a vessel are invisible in the Dice score, and they can decide the pressure drop. If the outline feeds a flow model, the test is the quantity that the model calculates from it (**t10** compares a high overlap with a weaker agreement of the wall friction).

How Dice and IoU are related, and a companion for thin shapes

On one image, the two overlap scores carry the same information. With $\text{Dice} = 2\,\text{IoU}/(1+\text{IoU})$, an IoU of 0.75 is a Dice score of 0.86. The Dice score is always the larger of the two, except at 0 and 1, where they are equal. The order of two methods on one image is therefore the same with both. The order of their *means* over many images can differ, because the relation is curved.

For thin or branching vessels, a distance between the two outlines is reported beside the overlap, for example the mean distance or the distance that 95% of the outline points do not exceed. Such a distance is stated in millimetres and shows a missed branch that the overlap forgives. The largest distance between the outlines, the *Hausdorff distance*, is decided by a single stray voxel. This is why its 95% version is usually preferred.

**To remember.** Compare a Dice score only with a Dice score, and only for structures of similar size. For vessels, ask for a distance in millimetres as well, and for the branches that were missed: the 95% version of the distance does not notice a missing branch that holds fewer than 5% of the outline points.

**To remember.** Where a paper reports a correlation as agreement, look for the bias and the limits of agreement, in all patients and in those with high values. If they are missing, the question of replacement is open, however high the correlation is.

## 3. Right and wrong alarms

**In short.** Sensitivity and specificity describe a test within the ill and within the healthy. How many of its alarms are right depends in addition on how frequent the disease is. The same score that gives 28% right alarms in our study would give 2% where one patient in a hundred is ill. The share of right answers is no measure of quality if the event is rare.

The second half of the study predicts an event: a clot within one year. The score gives each patient a risk, and a *threshold* turns the risk into a yes or a no. Everything in this section holds for one chosen threshold.

### Four counts

Each patient ends in one of four groups, depending on what the score said and what happened. The table of the four counts is also called the confusion matrix.

|              | Clot within a year |         No clot | Together |
|:-------------|-------------------:|----------------:|---------:|
| **Alarm**    |           24 found | 62 false alarms |       86 |
| **No alarm** |           6 missed |     108 cleared |      114 |
| **Together** |                 30 |             170 |      200 |

The four counts at the chosen threshold, in the constructed study.

Two shares are calculated within the columns. The sensitivity is the share of the patients with a clot who were recognised, 24 of 30 or 80%. The specificity is the share of the patients without a clot who were cleared, 108 of 170 or 64%. The abstract reported the first number and not the second.

Two other shares are calculated within the rows, and these are the ones that a doctor needs after the alarm has sounded. The positive predictive value, called precision in machine learning, is the share of alarms that are right: 24 of 86, or 28%. The negative predictive value is the share of all-clears that are right, 108 of 114, or 95%.

> **Calculation.** The alarms in the test group: 30 with a clot: 24 found, 6 missed; 170 without a clot: 62 false alarms, 108 cleared; Right alarms: 24 ÷ (24 + 62) = 24 ÷ 86 = 28%; Right all-clears: 108 ÷ (108 + 6) = 108 ÷ 114 = 95%

### The same score where the disease is rare

Sensitivity and specificity look at the ill and the healthy separately, so they do not change if only the numbers of ill and healthy change. The share of right alarms changes, because it compares the two groups with each other. The share of patients who have the event is called the prevalence.

In our study the prevalence is 15%. We take the same score to a screening programme in which 1% of the patients develop a clot. Of 1,000 patients, 10 have the event, and 8 of them are found. Of the 990 others, 361 receive a false alarm. Only 2% of the alarms are now right.

> **Calculation.** The same score where 1% of the patients develop a clot: Of 1,000 patients, 10 with a clot: 80% found, so 8; 990 without a clot: 36.5% false alarms, so 361; Right alarms: 8 ÷ (8 + 361) = 2%

Figure 4 shows both situations. Nothing in the score has changed. There are simply many more healthy patients who can receive a false alarm. For a rare event, the specificity therefore decides what the alarms are worth.

**Figure 4.** Where the event is rare, most alarms are false, although the score is the same. Each square is one of 1,000 patients, first in the study and below in a group with 1% ill patients. *Try:* raise the prevalence in the lower group, and then the specificity in both. *Simplified:* sensitivity and specificity stay fixed when the prevalence changes.

That the two shares stay fixed is itself an assumption. In a screening programme the ill patients often have milder disease than in a hospital, and are harder to recognise. The sensitivity then falls together with the prevalence. A test should be examined in the kind of patients in whom it will be used.

### The share of right answers

The *accuracy* is the share of all patients who received the right answer. It is the number that is easiest to understand and easiest to misread.

In our study it is 66%. A program that says “no clot” to everybody reaches 85%. The score finds 24 patients at the price of 62 false alarms, and the other program finds nobody. The score is therefore the more useful of the two if a missed clot weighs more than about 2.6 false alarms. The accuracy cannot show this, because it counts a missed clot and a false alarm as equally bad, and because the many patients without a clot dominate it.

> **Calculation.** Share of right answers in the test group: Score: (24 + 108) ÷ 200 = 66%; Always no clot: 170 ÷ 200 = 85%

> **Calculation.** When the score is worth more than no alarm at all: 24 found, 62 false alarms; 62 ÷ 24 = 2.6 false alarms for each patient found

An accuracy is therefore meaningful only beside the accuracy of the majority answer. A study that reports 92% where 93% of the patients are healthy has reported a program that does worse than no program by this measure.

Two summary numbers: F1, and the sum of both shares

Two numbers combine the shares into one. The F1 score is the harmonic mean of sensitivity and positive predictive value, $2\,\text{PPV}\cdot\text{Se}/(\text{PPV}+\text{Se})$. It is large only if both are large, and it has the same formula as the Dice score of Section 2. In our study it is 0.41, against 0.26 for an alarm for everybody. It ignores the patients who were cleared correctly, and it depends on the prevalence, so F1 scores from two groups of patients cannot be compared.

> **Calculation.** F1 in the test group: Score: 2 × 0.28 × 0.80 ÷ (0.28 + 0.80) = 0.41; Always alarm: 2 × 0.15 × 1 ÷ (0.15 + 1) = 0.26

The sum of sensitivity and specificity does not depend on the prevalence. A program that does not look at the patient reaches 100% on average over many tests, whether it says the same to everybody or tosses a coin. Our score reaches 144%. The sum shows quickly whether a score has any information. It gives a missed clot among the few and a false alarm among the many a fixed exchange rate that nobody chose, so it is not a basis for a decision (**hc10** uses it as a first test).

> **Calculation.** Both shares together: Score: 80% + 64% = 144%; Any program that does not look at the patient: 100%

**To remember.** Compare an F1 score only within one group of patients. Use the sum of sensitivity and specificity to detect an empty program, and not to choose a threshold for patients.

**To remember.** From sensitivity, specificity, and the prevalence among your own patients, write down the four counts for 1,000 of them. The two rows then show what an alarm and an all-clear are worth, for a prevalence that the paper may not have had.

## 4. Ranking and calibration

**In short.** A risk score can be good in two ways. It can place patients with the event above the others, which is measured by the area under the curve. And its stated risks can be true, which is called calibration. One does not follow from the other: in a hospital with fewer events the ranking may stay the same, while every stated risk is too high, in our example 2.6 times on average. Decisions use the stated risk, so they fail with it.

The counts of the last section depend on the threshold. This section looks at the score itself, before a threshold turns it into an alarm.

### Ranking: the area under the curve

If the threshold is lowered, more clots are found and more false alarms are given. The curve of sensitivity against the share of false alarms, drawn for all thresholds, is the ROC curve. A useless score lies on the diagonal, where both shares are always equal. The area under the curve, AUC, is 1 for a perfect score and 0.5 for a useless one.

The AUC has a meaning that needs no curve. Take one patient with the event and one without, at random. The AUC is the probability that the first has the higher score, with ties counted as one half. Clinical papers call this ability to rank discrimination, and the AUC the *c statistic*.

In our study there are 30 × 170 = 5,100 such pairs. An AUC of 0.80 means that 4,080 of them are in the right order. Figure 5 shows the two groups and the threshold that was chosen.

> **Calculation.** The AUC as a count of pairs: 30 with a clot × 170 without = 5,100 pairs; 0.80 × 5,100 = 4,080 pairs in the right order

**Figure 5.** The threshold moves along the curve, and the area under the curve does not change. Above, the scores of the patients without and with a clot are drawn as two curves. Below, the point on the ROC curve belongs to the threshold. *Try:* lower the threshold to find more clots, and read how many false alarms are added. *Simplified:* both groups follow normal curves of equal width.

This also shows what the AUC leaves out. It uses only the order of the patients. If every stated risk were halved, the AUC would stay the same. It averages over all thresholds, also over those that no doctor would use. And it is a statement about pairs, which never occur in a clinic: a doctor sees one patient and a number.

### Calibration: whether the stated risk is true

If a score states a risk of 10% for a hundred patients, about ten of them should have the event. A score with this property at every stated risk is calibrated. To test this, sort the patients by their stated risk, form groups, and compare the mean stated risk with the observed share in each group. Calibration alone does not make a score useful: a program that states 15% for every patient of our study is calibrated, and its AUC is 0.5.

Two kinds of failure are frequent, and two numbers describe them. In the first, all risks are too high or too low. The *calibration intercept* measures this shift on the log-odds scale and should be 0. In the second, the risks are too extreme: the high ones too high, and the low ones too low. The calibration slope, which should be 1, then lies below 1. The second is the typical trace of a score that was fitted too closely to a small group of patients.

The order of the patients can be right while the risks are wrong. Van Calster and others report an example from a validation with 2 million patients in the United Kingdom: one score for the risk of a cardiovascular disease within ten years had an area of 0.771 and was well calibrated, and another had an area of 0.776 and overestimated the risk [Van Calster et al. 2019, How can inaccurate risk predictions be misleading?]. The areas are nearly equal. At a threshold of 20%, however, the first selected 110 of 1,000 men aged 35 to 74 for treatment and the second 206 [Van Calster et al. 2019, How can inaccurate risk predictions be misleading?].

### Another hospital

The most common reason for a failed calibration is a move to a place where the event is less or more frequent.

Hospital B uses the score of our study. Only 5% of its patients develop a clot, against 15% in hospital A, and otherwise the patients are alike. The AUC is 0.80 in both. In hospital B the score states a risk of 13% on average, and 5% is observed. The true risk of a single patient follows from the odds. The odds of a clot are 15 to 85, or 0.176, in hospital A and 5 to 95, or 0.053, in hospital B, which is 0.30 times as much. The odds of every patient have to be multiplied by this factor. A stated risk of 10% has the odds 0.11, and 0.11 × 0.30 is 0.033. The patient therefore has in truth a risk of about 3%.

> **Calculation.** Hospital B, where 5% of the patients develop a clot: Mean of the stated risks: 13%; Observed: 5%, so the score states 2.6 times too much on average

> **Calculation.** What a stated risk of 10% means in hospital B: Odds of a clot: hospital A 15 ÷ 85 = 0.176, hospital B 5 ÷ 95 = 0.053, ratio 0.298; Stated risk of 10%, as odds: 10 ÷ 90 = 0.111; 0.111 × 0.298 = 0.033, as a risk 3.2%

The score learned in hospital A how frequent clots are there, and this knowledge is built into every number it states. The remedy is mild if only the frequency differs: a single shift of all risks on the log-odds scale, estimated from patients of hospital B, repairs the calibration (Figure 6). If the slope is wrong as well, two numbers have to be estimated, and if the inputs mean something else in the new place, for example because of another scanner, the score has to be fitted anew.

**Figure 6.** In a hospital with fewer clots, the ranking survives and the stated risks do not. The lines show the observed share of clots for each stated risk. Hospital A lies on the diagonal, where the stated risks are true. The dot marks a stated risk of 30%. *Try:* correct the level of the risks in hospital B. The area under the curve is 0.80 in both hospitals and in both states. *Simplified:* the hospitals differ in one respect only, the frequency of clots.

The AUC can also fall in a new hospital. This happens if the patients there are more alike, so that they are harder to separate, or if the score used a peculiarity of the first hospital. A constant AUC, as in our example, is the favourable case.

### The benefit at a threshold

Ranking and calibration are properties of the score. Whether it helps depends on the decision. Suppose that patients with a risk above 10% would receive an additional examination. Choosing 10% says how the two mistakes are weighed. The odds at 10% are 1 to 9, so a missed case is considered nine times as bad as an unnecessary examination [Vickers et al. 2019, Step 3: The unit of preference is threshold probability]. The net benefit uses this exchange rate. It counts the patients who were found, and subtracts one ninth of the false alarms. It must be compared with the two strategies that need no score: an alarm for everybody and an alarm for nobody. A plot of the net benefit over a range of thresholds is called a decision curve.

In hospital A the score finds 126 of the 150 patients in every 1,000 who develop a clot, with 355 false alarms. The net benefit is 126 − 355 ÷ 9 = 86. An alarm for everybody finds all 150, but gives 850 false alarms, and 150 − 850 ÷ 9 = 56. An alarm for nobody gives 0, so the score is the best of the three.

> **Calculation.** Net benefit in hospital A at a threshold of 10%, per 1,000 patients: 150 develop a clot; Score: 126 found, 355 false alarms: 126 − 355 ÷ 9 = 86; Alarm for everybody: 150 − 850 ÷ 9 = 56; Alarm for nobody: 0

In hospital B the delivered score does slightly more harm than good, although its AUC is as high as before. After the correction of the stated risks it is useful again. The box gives the numbers for both.

The benefit is calculated, not observed. It assumes that the examination helps those who are found, and that the exchange rate is the right one. Whether patients fare better is a question for a trial (Section 11).

The net benefit in both hospitals, in numbers

The table gives the net benefit for the two hospitals of our study, for 1,000 patients in each.

| Per 1,000 patients, threshold 10% | Hospital A | Hospital B |
|:----------------------------------|-----------:|-----------:|
| Alarm for nobody                  |          0 |          0 |
| Alarm for everybody               |         56 |        −56 |
| Score as delivered                |         86 |         −2 |
| Score with corrected risks        |         86 |         13 |

Net benefit in the constructed study, in patients found, after subtracting the price of the false alarms.

In hospital B the delivered score finds 42 of the 50 patients, and its 397 false alarms cost slightly more than this is worth. With corrected risks it finds 24 and gives 105 false alarms.

> **Calculation.** Net benefit in hospital B at a threshold of 10%, per 1,000 patients: 50 develop a clot; Score as delivered: 42 found, 397 false alarms: 42 − 397 ÷ 9 = −2; Score with corrected level: 24 found, 105 false alarms: 24 − 105 ÷ 9 = 13; Alarm for everybody: 50 − 950 ÷ 9 = −56

**To remember.** Compare a net benefit with both strategies that need no score. A value above zero is not enough where an alarm for everybody reaches more.

#### Shifts on the log-odds scale (research level)

Let the score $x$ be distributed normally with a variance of 1, round 0 in patients without the event and round $d$ in patients with it. The AUC is the probability that a difference with the mean $d$ and the variance 2 is positive:

$$
\text{AUC} = \Phi\!\left(\frac{d}{\sqrt 2}\right),
$$

where $\Phi$ is the distribution function of the normal curve. An AUC of 0.80 gives $d = 1.19$. By Bayes’ rule, the true risk at the prevalence $p$ is

$$
\operatorname{logit} P(\text{event} \mid x) = \operatorname{logit} p + d\,x - \tfrac{1}{2} d^2 .
$$

The prevalence stands in one additive term. A move from $p_A$ to $p_B$ with unchanged curves therefore shifts every risk by the same amount, $\operatorname{logit} p_B - \operatorname{logit} p_A$, here −1.21, and leaves the slope at 1. In a regression of the outcome on the stated log-odds, this shift is the calibration intercept. If the score is instead too extreme by a factor $c$, so that it states $c$ times the right log-odds, the slope is $1/c$.

The net benefit at the threshold $p_t$, with the sensitivity Se and the specificity Sp at this threshold, is

$$
\text{NB} = \text{Se}\cdot p - (1-\text{Sp})(1-p)\,\frac{p_t}{1-p_t} .
$$

An alarm for everybody has Se = 1 and Sp = 0. If $H$ is the harm of an unneeded examination and $B$ the harm of a missed event, the threshold at which both choices are equal is $p_t = H/(H+B)$. The net benefit of a calibrated score is at least as large as that of both simple strategies, at every threshold. A score that falls below one of them is therefore miscalibrated, or its result is due to chance.

**To remember.** The derivation holds only if the two curves keep their shape in the new hospital. If the slope there differs from 1, a shift is not enough.

**To remember.** Ask for two results of every risk score: how well it ranks, and whether its stated risks are true among patients like yours. A score with a high AUC and unknown calibration may order patients, and its stated risks should not be compared with a risk at which the decision changes, such as 10%.

## 5. Data for the test

**In short.** A score has to be tested on data that had no part in its making. This fails in many ways: scans of one patient on both sides, inputs that already contain the outcome, preparation of the data before the division, and a choice among many versions on the test patients. In each case the result can look better than it is, and in most of them even a program without any knowledge can look good. The division has to follow the claim: new patients for a claim about patients, new hospitals for a claim about hospitals.

### Three kinds of test

A model that is examined on its own training data can repeat what it has memorised. Such a result is called apparent performance, and it is typically better than in new patients, most of all for small groups and flexible models. In an internal validation, the test patients come from the same source as the training patients and were kept apart. In an external validation, they come from another hospital or another country. Patients of the same hospital from a later time are a weaker form of this test. Only a test elsewhere can reveal the failure after a move to another hospital that Section 4 described.

A random division of one group of patients is an internal test. Guidance for prediction models calls it an error to regard such a division as a strength: the two parts are often labelled independent, although they come from the same dataset [Collins et al. 2024a, Random split]. The words differ between the fields. In medicine, *validation* means a test. In machine learning, the *validation set* is the part on which settings are chosen, and the final examination takes place on the *test set*. We use the latter names for data and the medical names for kinds of tests.

### The unit of the division

In the methods part of our constructed study we read: “Three scans were available for each patient. The 600 scans were divided at random into five parts. Each part was tested with a network that had been trained on the other four, and the results of the three scans were averaged for each patient.” Every patient has thus been tested, and yet these sentences are enough to doubt all results. While one scan of a patient is in the test, another one is almost always in the training.

What this does can be shown with a program that knows nothing about clots. It looks for the most similar scan in the training data and copies its answer. We simulated 200 patients with three scans each and let a coin decide who has the event, so that nothing can be predicted. If a fifth of the scans is held out, the program is right in 97% of the cases. If a fifth of the patients is held out, it is right in about half. It has recognised the patients (Figure 7).

> **Calculation.** A program that copies the answer of the most similar training scan, simulated: 200 patients with three scans each, five numbers per scan, outcome decided by a coin; A fifth of the scans held out: 97% right; A fifth of the patients held out: 49% right; Mean of 100 simulated studies each

**Figure 7.** Scans of one patient on both sides turn recognition into apparent prediction. Each patient has three scans, drawn as three neighbouring points, and the outcome was decided by a coin. A test scan, drawn with a ring, receives the answer of the nearest training scan. *Try:* hold out patients in place of scans. *Simplified:* two features for each scan, 30 constructed patients.

The same holds for slices of one scan, heartbeats of one recording, segments of one vessel, and simulations that share a geometry. The rule is to divide by the unit about which something is claimed. A claim about new patients needs new patients in the test, and a claim about new hospitals needs new hospitals. With several hospitals, each can be left out in turn, and the scatter of the results shows how far one can rely on a move (internal-external validation [Collins et al. 2024a, Evaluation at model development: internal-external cross validation, ‘Internal-external c…],).

### The best of many

A test set loses its value when it is used for choosing.

Further down in the methods we read: “We trained 20 networks with different settings and report the one with the best result on the test patients.” Suppose that none of the 20 had any information. Each would have an expected AUC of 0.50, and chance would move it up or down. The best of the 20 would be expected at about 0.61. In a smaller test with 60 patients and 9 clots it would be about 0.70.

> **Calculation.** The best of 20 scores without any information: Expected largest of 20 independent normal values: 1.87 standard errors above the mean; 200 patients, 30 with a clot: standard error 0.057, best AUC 0.50 + 1.87 × 0.057 = 0.61; 60 patients, 9 with a clot: standard error 0.105, best AUC 0.50 + 1.87 × 0.105 = 0.70

**Figure 8.** The best of many useless scores looks useful, and more so in a small test. The dots are the expected AUCs of 20 scores without any information, and the filled dot is the best one. *Try:* raise the number of scores, and then the number of patients in the lower test. *Simplified:* the scores are independent of each other. Networks trained on the same data resemble each other, and the effect is then smaller.

Figure 8 shows where all 20 would be expected. A published AUC of 0.70 from a small test with an unreported number of attempts can thus be compatible with no knowledge at all. If the networks do have information, the selected one still looks better than it is. The remedy is a third part of the data: train on the first, choose on the second, and use the third once, at the end. The number of attempts belongs in the paper.

The same happens slowly and without intention if a researcher looks at the test result, improves the method, and looks again. Varoquaux and Cheplygina call this “overfitting by observer” [Varoquaux and Cheplygina 2022, Improper evaluation procedures and leakage]. A public benchmark that many groups use for years is exposed to it as well.

Cross-validation, and choosing inside it

If there are too few patients to set aside a third part, the parts can take turns. In cross-validation with ten parts, the model is trained ten times on nine parts and tested on the tenth, so that each patient is tested once. The result describes the procedure of building a model, and not the final model, which is trained on all data.

If settings are chosen by the same cross-validation, the best result is again a selected one. Varma and Simon showed it with many simulated data sets of 40 samples without any information. The true error was 50% on average, and the estimate for the chosen setting 37.8% with one kind of classifier and 41.7% with another [Varma and Simon 2006, Nested CV with shrunken centroids and SVM]. The remedy is nested cross-validation: an inner loop chooses the setting within the training part, and an outer loop tests the finished choice. In the same study it gave 54.2% on average for the first classifier, close to the truth [Varma and Simon 2006, Nested CV with shrunken centroids and SVM].

Leaving out one patient at a time uses the most data for training, and it is expensive for networks. Another method, the *optimism correction* by the bootstrap (Section 6), builds the model anew in many redrawn groups. It measures how much better each model does in its own group than in the original one, and subtracts the mean of this excess from the apparent performance. In small studies, the result of any cross-validation remains uncertain, because the number of patients is what it is. The scatter between the ten parts does not measure this uncertainty well, since their training data overlap (one analysis found, in simulated data and with other divisions, that the standard error calculated from such a scatter is too small [Varoquaux 2017, Abstract],).

**To remember.** Everything that is learned or chosen from data belongs inside the loop: scaling, selection of inputs, filling of gaps, and settings.

### Further leaks

*Leakage* means that information reaches the model in the test which it would not have in use. Kapoor and Narayanan describe it as a spurious link between inputs and outcome that comes from collecting, sampling, or preparing the data [Kapoor and Narayanan 2022, Section 2.1 Data leakage causes irreproducible results]. They collected reviews from 17 fields in which errors of this kind had been found, in 329 papers [Kapoor and Narayanan 2022, Abstract]. These papers were not a random sample, so the numbers show that the problem is widespread and not how large its share is.

A leak through the inputs is the hardest to see, because it needs knowledge of the subject. One study predicted high blood pressure and used drugs against high blood pressure as an input [Kapoor and Narayanan 2022, Section 2.4 Towards a solution: A taxonomy of data leakage]. In our field, a scan that was ordered because a clot was suspected, or a scanner that is used only for emergencies, can play the same part.

The kinds of leakage, for looking up

This table lists the ways in which information can leak into a test. It follows the eight kinds of Kapoor and Narayanan (Kapoor and Narayanan 2022). The examples from blood flow are ours.

| Kind                                    | Example from our field                                                     |
|:----------------------------------------|:---------------------------------------------------------------------------|
| **No separation of training and test**  |                                                                            |
| No test set                             | the error of a network on the simulations with which it was trained        |
| Preparation before the division         | gaps filled, or values scaled, with the mean of all patients               |
| Inputs selected before the division     | the ten flow features that differ most between the groups, in all patients |
| Duplicates                              | the same patient under two numbers                                         |
| **Inputs that would not be available**  | a scan ordered on suspicion of a clot                                      |
| **Test data that do not fit the claim** |                                                                            |
| Future before past                      | training with patients of 2024, test with patients of 2020                 |
| Dependent cases                         | scans, slices, or heartbeats of one patient on both sides                  |
| Selected test cases                     | patients with poor images left out of the test only                        |

**To remember.** Go through the list with the methods part of a paper beside you. A kind that is not mentioned is an open question to the authors, and not yet a fault.

**To remember.** For every test, find the sentence that says how the data were divided, by which unit, and what was chosen after the test had been seen. If scans were divided and patients are claimed, the result does not support the claim, whatever its size.

## 6. Uncertainty of a score

**In short.** A score measured in 200 patients would come out differently in 200 others. The uncertainty of the sensitivity depends on the number of patients with the event, and that of the AUC mostly on the smaller of the two groups. These are usually the same patients, and the number of all patients says little. The interval has to be calculated over patients, even if each of them gave many scans. Two methods should be compared in the same patients, where their difference is usually known much more precisely than in two different groups.

### Chance in the choice of the patients

The abstract says that the score recognised 24 of 30 patients with a clot, or 80%. With only 30 such patients, the 95% interval reaches from 63% to 90%. The AUC of 0.80 has a standard error of 0.043, and its interval reaches from 0.72 to 0.88. Even if the test had none of the faults of Section 5, the study would be compatible with a mediocre score and with a very good one.

> **Calculation.** 95% intervals for two shares (Wilson): 24 of 30: 63% to 90%; 108 of 170: 56% to 70%; For comparison, 6 of 6: 61% to 100%

> **Calculation.** Interval for the AUC, 30 patients with and 170 without a clot: Standard error for two normal curves of equal width: 0.043; 0.80 ± 1.96 × 0.043: from 0.72 to 0.88

The sensitivity is calculated from the patients with the event alone, so the 170 others do not make it more certain. For the AUC both groups count, but the smaller one limits the result. With 5,000 patients without a clot in place of 170, the standard error would fall only from 0.043 to 0.040. With ten times as many patients in both groups it falls to 0.014. The number to look for in a paper is therefore the number of events, or the number of patients without the event if they are fewer.

> **Calculation.** Standard error of an AUC of 0.80 in other groups: 30 with and 170 without a clot: 0.043; 30 with and 5,000 without: 0.040; 300 with and 1,700 without: 0.014

Very small groups give the most striking results. A test that recognised 6 of 6 patients has a sensitivity of 100%, and an interval from 61 to 100%. The interval used here was proposed by Wilson. Unlike the simple rule of 1.96 standard errors, it stays between 0 and 100% and gives a sensible width for 6 of 6.

### The bootstrap

For many scores no simple formula exists. The bootstrap replaces the formula by repeated drawing. From the 200 patients of the test, draw 200 at random, putting each one back, so that some appear twice and others not at all. Calculate the score in this new group, and repeat the drawing 2,000 times. The spread of the 2,000 results estimates the standard error, and the range that contains the middle 95% is an interval.

In our test group the bootstrap gives a spread of 0.044 and an interval from 0.71 to 0.88, almost the same as the formula.

> **Calculation.** Bootstrap of the constructed test group, 2,000 repetitions: AUC of the group: 0.80; Spread of the repeated AUCs: 0.044; Middle 95%: 0.71 to 0.88

What is drawn must be the independent unit. If each patient has three scans and the 600 scans are drawn as if they came from 600 patients, the spread shrinks to 0.026, and the interval becomes far too narrow. The information has not grown, because three nearly equal scans of a patient tell little more than one. The rule is the one from Section 5: draw patients, and take all scans of a drawn patient along.

> **Calculation.** The same with three identical scans of each patient, drawn as 600 separate cases: Spread of the repeated AUCs: 0.026, about 0.044 ÷ √3

### Chance in the training

A network that is trained twice, with different random starting values, gives two different scores. This is a second source of uncertainty, and the interval over patients does not contain it. It matters when *methods* are compared, because a method that won with one starting value may lose with the next.

A comparison with a few runs shows little. Suppose that single runs scatter by 0.02 and that a new method is better by 0.01 on average. With three runs of each method, a test finds this gain in 8% of the cases. It would take 63 runs of each to find it with a chance of 80%. An analysis of such benchmarks recommends to vary as many sources of chance as possible, including the starting values, the choice of the data, and the search for settings [Bouthillier et al. 2021, Section 1 Introduction: trustworthy benchmarks account for fluctuations]. Many runs on the same small test set still say nothing about other patients.

> **Calculation.** Training runs needed to see a gain of 0.01 if single runs scatter by 0.02: Three runs each: standard error of the difference 0.02 × √(2 ÷ 3) = 0.016; Chance that a t-test on three runs each finds the gain: 8%; For a chance of 80%: 2 × (1.96 + 0.84)² × 0.02² ÷ 0.01² = 63 runs each

### Two methods in the same patients

Whether one score is better than another is a question about their difference. If both are tested in the same patients, the difference is usually much more certain than in two different groups, because a group with many difficult patients lowers both results. How much is gained depends on the correlation between the two results. For equal standard errors, the difference is more certain than each result alone only if this correlation is above 0.5.

Take two scores with an AUC near 0.80 and a standard error of 0.043 each. If they were tested in two different groups, the difference would have a standard error of 0.061. In the same patients, and with results that rise and fall together with a correlation of 0.8, it is 0.027. A gain of 0.06 is lost in the noise in the first case and is more than two standard errors in the second.

> **Calculation.** Standard error of the difference of two AUCs, each with a standard error of 0.043: Two different groups of patients: 0.043 × √2 = 0.061; The same patients, correlation 0.8: 0.043 × √(2 × (1 − 0.8)) = 0.027

Two consequences follow. A new method should be compared with its rival in the same patients, and the paper should give the interval of the *difference*. And the overlap of two separate intervals does not decide a paired comparison: the intervals from 0.72 to 0.88 and from 0.66 to 0.82 overlap widely, and the second score may still be reliably worse. The usual tools are the bootstrap, in which both scores are calculated for each drawn group, and the test of DeLong for two AUCs.

Formulas for the standard error of an AUC

The standard error of an AUC can be estimated from three numbers: the AUC $A$, the number $n_1$ of patients with the event, and the number $n_0$ without. The general formula is

$$
\text{SE}^2 = \frac{A(1-A) + (n_1-1)(Q_1-A^2) + (n_0-1)(Q_2-A^2)}{n_1\,n_0} .
$$

$Q_1$ is the probability that two random patients with the event both rank above one without it, and $Q_2$ the probability that one patient with the event ranks above two without. They depend on the shape of the two groups. For our numbers we calculated them for two normal curves of equal width.

Hanley and McNeil proposed the shortcut $Q_1 = A/(2-A)$ and $Q_2 = 2A^2/(1+A)$, which needs only the AUC. For our study it gives 0.050 in place of 0.043. It is useful for a quick estimate from a paper that gives no interval (**t6**, section 3, uses it in this way). With the data at hand, the bootstrap or the estimate of DeLong is preferable, because both use the observed scores.

> **Calculation.** The formula of Hanley and McNeil for the constructed group: Q₁ = 0.80 ÷ 1.20 = 0.667, Q₂ = 2 × 0.64 ÷ 1.80 = 0.711; Standard error 0.050, against 0.043 for two normal curves of equal width

For the difference of two scores with the standard errors $s_1$ and $s_2$ and the correlation $\rho$ between the two results,

$$
\text{SE}_{\text{difference}} = \sqrt{s_1^2 + s_2^2 - 2\rho\, s_1 s_2} .
$$

**To remember.** With the AUC and the number of events you can estimate an interval that a paper left out. For a difference in the same patients you need the correlation, which only the authors can calculate.

**To remember.** Look for the size of the smaller group, usually the patients with the event, and for the unit over which the interval was calculated. For a comparison, ask for the interval of the difference in the same patients, and for the scatter between training runs.

## 7. Tests and intervals

**In short.** A p-value says how often chance alone would give a result at least as far from “no difference” as the observed one. It is not the probability that there is no difference, and it says nothing about the size of the effect. The interval beside it shows which sizes are compatible with the data. It should be read against the smallest difference that matters. With many comparisons, some p-values become small without any effect.

### The meaning of a p-value

The abstract reports that the score gave the right answer in more patients than an established score, with p = 0.04. The numbers behind it are simple. Both scores were tested in the same 200 patients. In 180 of them both were right or both were wrong, and these patients say nothing about which score is better. In the other 20, the new score was right 15 times and the old one 5 times.

Suppose the two scores were equally good. Each of the 20 disagreements would then go to one or the other like the toss of a coin. Twenty tosses give a result as uneven as 15 to 5, or more so, in either direction in 4.1% of the repetitions. This share is the p-value. The assumption that both are equal is the null hypothesis. The test is named after McNemar (Figure 9).

> **Calculation.** The two scores in the same 200 patients: Both right 117, only the new score right 15, only the old one right 5, both wrong 63; New score: 117 + 15 = 132 right. Old score: 117 + 5 = 122 right; 20 fair coin tosses give 15 or more of one side with probability 2 × 0.0207 = 0.041

**Figure 9.** The p-value is the share of the chance results that are at least as uneven as the observed one. Each bar shows how often a number of wins occurs if every disagreement is decided by a coin. The coloured bars are at least as far from the middle as the result. *Try:* change the wins of the new score from 15 to 14, and then the number of disagreements. *Simplified:* the patients are independent of each other.

In general, a p-value is the probability that the test quantity would have been at least as large as observed, if every assumption of the model were correct, including the hypothesis under test [Greenland et al. 2016, Uncertainty, probability, and statistical significance]. The words “every assumption” matter. A small p-value can also arise because patients were counted twice, or because the best of many comparisons was reported. By convention, a result with p below 0.05 is called *statistically significant*. This limit, the *significance level*, is a habit, and nothing special happens at it: with 14 to 6 in place of 15 to 5, the p-value would be 0.12. A significant result without a real difference is called a *type I error*, and a real difference that is not found a *type II error*.

### Four misreadings

The following misreadings are common, and a list by Greenland and others names many more (Greenland et al. 2016).

- **“The probability that there is no difference is 4%.”** The p-value assumes that the hypothesis is true, and is not the probability of the hypothesis [Greenland et al. 2016, Common misinterpretations of single P values]. How probable a hypothesis is after the study depends also on how plausible it was before.
- **“The effect is important.”** In a large study, very small effects can become significant [Greenland et al. 2016, Common misinterpretations of single P values].
- **“p = 0.3, so there is no effect.”** In a small study, even a large effect can fail to become significant. The study may have been unable to see it.
- **“One study found a significant effect and the other did not, so they contradict each other.”** Two studies with exactly the same effect of 3 can have p = 0.13 and p = 0.003, if the second one is twice as precise [Greenland et al. 2016, Common misinterpretations of P value comparisons and predictions].

The chance that a study finds an effect of a given size is its power. It grows with the number of patients and the size of the effect. A study is often planned for a power of 80%, which means that it would overlook a real effect of the planned size once in five times.

### The interval beside the p-value

The p-value answers whether the data are compatible with no difference. The interval answers which differences they are compatible with, and this is nearly always the more useful question.

The new score was right in 132 of 200 patients and the old one in 122. The difference is 5 percentage points, and the 95% interval reaches from 0.7 to 9.3 points. It does not contain zero, in agreement with p = 0.04. It also shows that the gain may be negligible or considerable. And it concerns the share of right answers, in which both scores do worse than “no clot” for everybody (Section 3). The significant improvement is an improvement over a weak rival, on a measure that does not fit the question.

> **Calculation.** 95% interval for the difference in right answers: Difference: (15 − 5) ÷ 200 = 5 percentage points; Standard error: √(15 + 5 − 10² ÷ 200) ÷ 200 = 2.2 points; 5 ± 1.96 × 2.21: from 0.7 to 9.3 points

Two further constructed comparisons show why the interval is needed. In 20,000 patients a difference of 0.5 points has p = 0.03, with an interval from 0.05 to 0.95 points. The result is significant, and gains of one point or more are hardly compatible with the data. In 40 patients a difference of 10 points has p = 0.29, with an interval from −4 to 24 points. The result is not significant, and a large gain is still possible. The two p-values suggest that the first method is better and the second is not. The intervals say that the first gain is small and the second is unknown.

> **Calculation.** A comparison in 20,000 patients: Only the new score right 1,100, only the old one right 1,000: difference 0.5 points; Standard error 0.23 points, interval 0.05 to 0.95 points; 0.5 ÷ 0.23 = 2.2 standard errors, p = 0.03

> **Calculation.** A comparison in 40 patients: Only the new score right 6, only the old one right 2: difference 10 points; Standard error 6.9 points, interval −4 to 24 points; 8 coin tosses, 6 or more of one side: p = 0.29

To read an interval, one needs the smallest difference that would matter, and it has to come from the use and not from the data. If the whole interval lies above it, the gain is relevant. If the whole interval lies below it, a relevant gain is excluded, whatever the p-value. If the interval contains it, the study leaves the question open. Suppose that a gain matters from 3 points on. In our study, with 0.7 to 9.3 points, it then remains open whether the gain is relevant. The comparison in 20,000 patients excludes a relevant gain, although it is significant. The one in 40 patients excludes neither a relevant gain nor a loss (Figure 10).

The simple formula behind these intervals is too rough if the two methods disagree in few patients. It can then exclude zero although the exact test finds no significance (Question 5 at the end shows such a case).

**Figure 10.** The position of the interval tells more than the p-value. Each bar is the interval of the difference in the share of right answers, for the three constructed comparisons. The solid vertical line marks no difference, and the dashed one the smallest gain that matters, here 3 points. *Try:* lower the smallest gain that matters to 0.5 points. The whole interval of our study then lies above it, although neither the data nor the p-value have changed. *Simplified:* the simple formula was used for all three.

Which test for two methods in the same cases

If two methods are tested in the same patients, the test has to use the pairs. The table lists the usual choices.

| What is compared                                                   | Test                                 | What to know                                                                               |
|:-------------------------------------------------------------------|:-------------------------------------|:-------------------------------------------------------------------------------------------|
| Right or wrong in each patient                                     | McNemar                              | uses only the cases in which the two disagree                                              |
| A number for each patient, for example an error                    | paired t-test                        | assumes that the mean difference follows a normal curve, a mild assumption in large groups |
| Whether the differences lie mostly on one side, also with outliers | Wilcoxon signed-rank test            | uses the ranks of the differences, and assumes that they scatter symmetrically             |
| Any score, also F1 or a mean Dice score                            | permutation test                     | exchanges the two methods at random within each patient, and needs no formula              |
| Two AUCs                                                           | DeLong, or a bootstrap over patients |                                                                                            |
| Several methods over many data sets                                | Friedman test, then corrected pairs  | needs a good number of data sets                                                           |

The signed-rank test does not compare the means. If a new method is better by 1 unit in 18 patients and worse by 30 units in 2, the test favours it with p = 0.008, although it is worse by 2.1 units on average. With five patients, its p-value cannot fall below 0.06.

> **Calculation.** The signed-rank test and the mean: 18 differences of +1 and 2 of −30: mean (18 − 60) ÷ 20 = −2.1; Each gain has the rank 9.5, and the two losses together have 19 + 20 = 39: exact two-sided p = 0.008; Five patients, all differences on one side: p = 2 ÷ 2⁵ = 0.06

One use is invalid although it is frequent: a t-test over the ten results of a cross-validation. The ten training sets overlap, so the ten results are not independent, and the test finds differences too easily.

**To remember.** Choose the test before looking at the result, use the pairs, and treat patients, not scans or parts of a cross-validation, as the cases.

### Many comparisons

A limit of 0.05 allows one false finding in twenty comparisons without any effect. If a paper tests 20 vessels, subgroups, or features, each without a real difference, the chance of at least one p-value below 0.05 is 64%, provided the comparisons are independent. A single p-value just below 0.05 among twenty is what chance would provide, whereas a much smaller one can remain after a correction.

> **Calculation.** At least one p-value below 0.05 without any real difference: 20 independent comparisons: 1 − 0.95²⁰ = 64%; 5 independent comparisons: 1 − 0.95⁵ = 23%

The number of comparisons made is often larger than the number reported. A trustworthy paper names its main comparison before the data are seen, reports all others, and corrects for their number. The simplest correction, named after Bonferroni, divides the limit by the number of comparisons.

Three corrections, on the same five p-values

Three corrections for several comparisons are in common use. They answer slightly different questions, so they can lead to different results. A study reports five p-values: 0.001, 0.004, 0.012, 0.03, and 0.04.

> **Calculation.** Five p-values, 0.001, 0.004, 0.012, 0.03, and 0.04, under three corrections: Bonferroni, limit 0.05 ÷ 5 = 0.01 for each: 2 remain; Holm, limits 0.010, 0.0125, 0.0167, 0.025, 0.05 from the smallest up, stop at the first failure: 3 remain; Benjamini and Hochberg, limits 0.01, 0.02, 0.03, 0.04, 0.05, up to the largest that passes: 5 remain

| Procedure              | Rule                                                                       | Remain | What it limits                                      |
|:-----------------------|:---------------------------------------------------------------------------|-------:|:----------------------------------------------------|
| Bonferroni             | each below 0.05 ÷ 5                                                        |      2 | chance of any false finding                         |
| Holm                   | from the smallest up, below 0.05 ÷ 5, ÷ 4, ÷ 3, and so on, until one fails |      3 | chance of any false finding                         |
| Benjamini and Hochberg | the largest that lies below its rank × 0.05 ÷ 5, and all smaller ones      |      5 | expected share of false findings among the findings |

The chance of any false finding is called the family-wise error rate, and the expected share of false findings among the findings the false discovery rate. Bonferroni and Holm hold for any dependence between the comparisons, and Holm finds at least as much, so there is little reason to use Bonferroni except its simplicity. The third procedure is more generous, because it accepts that some findings are false. It suits a search among hundreds of features that are examined again later. Its guarantee was shown for independent comparisons and for some kinds of positive dependence.

**To remember.** For one or a few claims, use Holm. For a search that will be followed by another study, a limited share of false findings is enough. In both cases, report how many comparisons were made.

**To remember.** Read the interval first and the p-value second. Compare the interval with the smallest difference that matters, count the comparisons that were made, and do not take “not significant” for “no difference”.

## 8. Non-inferiority and hazard ratios

**In short.** A new method that spares the patient something can be acceptable even if it is a little worse. A non-inferiority study fixes beforehand how much worse it may be, and compares the interval with this margin, so the result convinces only as far as the margin does. A hazard ratio compares how fast events occur in two groups. How many patients benefit follows from it only together with the numbers of events.

Clinical trials often report two results that Section 7 did not cover. Both use an interval, and both are easily read as saying more than they do. Our constructed study contains neither, so most examples come from published trials.

### Non-inferiority

Sometimes a new method does not have to be better. A calculation from images that spares the patient a wire in the artery is welcome if it leads to equally good results. Equality cannot be shown, because every interval has a width. A missing significance does not show it either, as the comparison in 40 patients in Section 7 illustrates.

A non-inferiority study therefore asks whether the new method is at most a little worse. The authors fix beforehand how much worse would be acceptable, the *margin*. The method is called non-inferior if the whole interval of the difference lies on the good side of the margin.

Two trials of blood flow calculated from images show both outcomes. In FAVOR III Europe, with 2,000 patients [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4], the outcome was death, a heart attack, or an unplanned procedure to restore the blood flow within 12 months [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. It occurred in 6.7% of the patients treated according to the calculation and in 4.2% of those treated according to the wire [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. The difference was 2.5 points, with a two-sided 90% interval from 0.9 to 4.2 [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4], and it crossed the margin of 3.4 [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. Non-inferiority was not shown. The calculation also did worse in this trial, as the 95% interval of the hazard ratio below shows. FLAVOUR II compared another calculation with an ultrasound probe in the artery, in 923 and 916 patients [Hu et al. 2025 (FLAVOUR II, abstract), ¶4]. There the difference was 0.2 points and the upper end of the one-sided 97.5% interval 2.4 [Hu et al. 2025 (FLAVOUR II, abstract), ¶4], just inside the margin of 2.5 [Hu et al. 2025 (FLAVOUR II, abstract), ¶4]. Figure 11 shows both.

**Figure 11.** Non-inferiority depends on two things, the upper end of the interval and the margin. Each bar is the interval for the additional events in the group of the calculation, so values to the right are worse. The dashed line is the margin, at first the one that each trial fixed beforehand. *Try:* give both trials a margin of 5 points. FAVOR III Europe would then show non-inferiority as well, although the calculation did worse. *Simplified:* the trials reported a two-sided 90% interval and the bound of a one-sided 97.5% interval, so the bars do not have the same confidence. For the second trial, only the upper end is known to us.

“Non-inferior” thus means “not worse by more than the margin”. A generous margin makes the proof easy, so the margin has to be judged first. With 5 points, FAVOR III Europe would have passed. A careless study also helps: if many patients do not receive the treatment of their group, the two groups become alike.

### Events over time: the hazard ratio

Clinical studies often follow patients for months, and they compare not only how many had an event but also when. The *hazard* is the rate at which events occur at a given moment among those who have not had one yet. The hazard ratio divides the rate in the new group by the rate in the old one. If the event is unwanted, a ratio below 1 favours the new treatment, and an interval that contains 1 leaves the direction open. In FAVOR III Europe it was 1.63 for the calculation against the wire, with a 95% interval from 1.11 to 2.41 [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4], so the events came at a higher rate in the group of the calculation.

The ratio does not say how many patients benefit. Suppose that 19 of 100 patients have an event within a year under the usual care. The hazard ratio acts on the share of patients without an event, here 0.81, as an exponent. With a hazard ratio of 0.5, which stays the same throughout the year, this share becomes $0.81^{0.5} = 0.90$, so 10 of 100 have an event. If the usual care leads to an event in 2 of 1,000 patients, the same ratio spares one patient in a thousand. A hazard ratio should therefore be read together with the numbers of events in both groups.

> **Calculation.** From a hazard ratio to a number of patients: Usual care: 19 of 100 have an event within a year, 81 do not; Hazard ratio 0.5: the share without an event is √0.81 = 0.90; 10 of 100 have an event, 9 fewer

The method can use patients who leave the study early or have no event until its end, which is called censoring. It assumes that those who leave have the same prospects as those who stay. A single ratio also describes the whole period only if it is roughly constant over time (**hc4** discusses several trials that report it).

**To remember.** Judge the margin before you look at the interval, and do not read “non-inferior” as “equally good”. Read a hazard ratio beside the numbers of events in both groups, because the ratio alone does not say how many patients benefit.

## 9. Error budgets and thresholds

**In short.** An error budget lists all errors of one calculated number and adds them. Independent spreads add as squares, so one that is clearly larger than the others dominates. A known bias is corrected or kept apart. Whether the total is small enough depends on the distance between the result and the threshold at which the decision changes. A stated interval can be tested by counting how many patients lie inside it, and a small group of patients cannot do this precisely.

The network of our study is compared with the solver, but the patient does not have the residence time of the solver. The solver has errors of its own. A statement about the patient needs all of them.

### A list of errors

A budget names each error of one number and states its size in the same unit. Three forms of statement have to be brought together.

- A *spread* is a standard deviation, usually obtained by counting. It says how far the value typically lies from the truth.
- A *limit* says that the error is not larger than a certain amount. A cautious estimate from a study with finer and finer meshes is usually entered as a limit. It is not a strict one (**M2**, section 11).
- A *bias* always goes in the same direction. If it is known, it is corrected. If it is only suspected, it stands on a separate line and does not enter a sum of spreads.

We make the budget for one patient of our study.

The network has a known fault: it gives about 0.9 times the solver’s value plus 0.1 s. This is removed by calculating backwards, and a spread of 0.17 s remains. For the mesh of the solver we enter a limit of ± 0.05 s. If every value within this limit is equally likely, it corresponds to a spread of 0.03 s. The equations are an approximation as well: the wall is rigid in the model, and the inflow was assumed. For this we take a spread of 0.10 s, which is an assumption and not a measurement.

> **Calculation.** Removing the known fault of the network: Network = 0.9 × solver + 0.1 s ± 0.15 s; Corrected value = (network − 0.1 s) ÷ 0.9; Remaining spread: 0.15 ÷ 0.9 = 0.17 s

> **Calculation.** From a limit to a spread: ± 0.05 s, every value inside equally likely: 0.05 ÷ √3 = 0.03 s

### Adding the errors

If errors arise independently of each other, large ones rarely coincide. Their spreads then add as squares, like the sides of a right-angled triangle.

| Error                                    |     Spread | Where the number comes from |
|:-----------------------------------------|-----------:|:----------------------------|
| Network against solver, after correction |     0.17 s | 200 constructed patients    |
| Mesh                                     |     0.03 s | limit of ± 0.05 s           |
| Equations and inflow                     |     0.10 s | assumed                     |
| **Together**                             | **0.20 s** | root of the sum of squares  |

Error budget of the residence time for one patient. All numbers are constructed.

Here the total is governed by the largest term. Without the mesh error the total would be 0.19 s, so a finer mesh is wasted effort. Without the network it would fall to 0.10 s. A budget therefore also shows where improvement pays.

> **Calculation.** Total spread of the residence time: √(0.17² + 0.03² + 0.10²) = 0.20 s; Without the network: √(0.03² + 0.10²) = 0.10 s; Without the mesh: √(0.17² + 0.10²) = 0.19 s

The rule of squares needs independence. If the network and the equations tend to fail in the same patients and in the same direction, for example at very slow flow, their errors grow together and the total is larger. If this cannot be excluded, the plain sum, here 0.30 s, is a cautious upper estimate of the total spread. The first line comes from the test of the abstract, in which scans of the same patients lay on both sides (Section 5). In new patients this spread may be larger. The weakest line of the budget is the third. Its size was assumed, and only measurements in patients can replace the assumption.

### Distance to the threshold

A constructed rule of the hospital says that patients with a residence time above 3.0 s are examined more often. For one patient the corrected value is 2.55 s. The distance to the threshold is 0.45 s, or 2.3 times the total spread. If the errors follow a normal curve, the true value lies beyond the threshold with a chance of about 1%. If the errors of network and equations are correlated by 0.5, the chance is about 3%. For a patient with a value of 2.9 s, the same budget would leave the decision open.

> **Calculation.** Distance to the threshold: 3.0 − 2.55 = 0.45 s; 0.45 ÷ 0.196 = 2.3 times the total spread; Chance of a value beyond the threshold for a normal curve: 1%; If the errors of network and equations are correlated by 0.5: total spread 0.24 s, chance 3%

This is the answer to the question of when an error is small enough. The same error can be harmless in one patient and decisive in the next. A useful study therefore reports, in addition to the mean error, how many patients lie so close to the threshold that the error could change the decision. The threshold itself also has an uncertainty, which is often larger than that of the calculation. Whether a residence time of 3 s says anything about a clot is a question of its own, which no error budget answers (**t8** treats this step).

### Testing a stated interval

Some models give an interval for each patient. The claim that 95% of the true values lie inside can be tested by counting. The share is called the coverage. **M4**, section 5, explains what such an interval promises, and **M4**, section 6, how its width can be chosen.

Suppose the authors give an interval that contains only the error of the network, ± 1.96 × 0.17 s. Compared with the solver it is right in 95% of the patients. Compared with the true values in the patients, it is right in 90%, because the other two errors are missing.

> **Calculation.** Patients inside an interval that contains the network’s error only: Interval ± 1.96 × 0.17 s, true spread 0.20 s; Covered: 90% instead of 95%

Now 60 patients are measured with a method whose own error is negligible, and the value lies inside in 54 of them, or 90%. The interval for this share reaches from 80 to 95%, so the count can hardly tell 90% from 95%. A precision of ± 5 points would take about 140 patients. Even then, if the true share is 90%, about three such studies in ten would fail to exclude 95%.

> **Calculation.** Can 60 patients show whether 95% are covered?: 54 of 60 inside, 90%, interval 80% to 95%; For ± 5 points around 90%: 1.96² × 0.9 × 0.1 ÷ 0.05² = 138 patients; If the true share is 90%, the interval excludes 95% in 74% of the studies with 138 patients and in 65% of those with 140, because patients are counted in whole numbers

If the 60 values were three measurements in each of 20 patients, with nearly the same error in each of the three, they would count for little more than 20.

Coverage has to be read together with the width. One interval for everybody, from 0.9 to 4.4 s, contains 95% of the solver’s values in our study without looking at any patient. Coverage on average is not enough either. An interval can be too wide for the simple patients and too narrow for the difficult ones and still contain 95% of all values. The count should be repeated in the group for which the decision is hard.

> **Calculation.** One interval for all patients: The solver’s values are constructed as 2 s × exp(0.4 z), with z from a normal curve; 2 × exp(−0.4 × 1.96) = 0.91 s, and 2 × exp(0.4 × 1.96) = 4.38 s

The words of the metrology guides

Engineering papers follow the vocabulary of two guides on uncertainty in measurement, which corresponds to the words used here.

- A *standard uncertainty* is an uncertainty stated as a standard deviation. An evaluation of *Type A* uses a series of observations, and one of *Type B* uses other knowledge, such as a data sheet or a limit. In our budget, the first line is of Type A and the others are of Type B. The types describe where a number comes from, and not whether an error is random or systematic.
- For limits of ± $a$ within which every value is equally probable [Taylor and Kuyatt 1994, 4. Type B Evaluation of Standard Uncertainty], the standard uncertainty is $a/\sqrt 3$. The conversion comes before the sum. If limits themselves are added as squares, the result is neither a limit nor a standard uncertainty.
- The *combined standard uncertainty* $u_c$ is the root of the sum of squares. For two errors with a correlation $\rho$ it is $u_c^2 = u_1^2 + u_2^2 + 2\rho\,u_1 u_2$.
- The *expanded uncertainty* is $U = k\,u_c$ with the coverage factor $k$. For a normal curve, $k = 2$ gives an interval with about 95%. In our budget it is 0.4 s.

**To remember.** At every “±” in an engineering paper, look for the factor. ± 0.4 s with $k = 2$ and ± 0.2 s with $k = 1$ are the same statement.

**To remember.** List all errors of the needed number, also those that were not measured. Then compare the total with the distance to the threshold, patient by patient. An interval that contains only the easy part of the error looks precise and is wrong too often.

## 10. Baselines and ablations

**In short.** A result has a meaning only beside a rival. The empty rival shows whether anything was achieved, a simple one whether the effort was necessary, and the best available one whether there is progress. A gain also needs an explanation, and leaving out one part at a time shows on which part it depends, unless two parts can replace each other.

### Three rivals

A baseline is the method with which a new one is compared. Three kinds answer three questions.

- The *empty* baseline does not look at the case: the majority answer, the mean of all patients, or yesterday’s value for a forecast. A method that does not beat it has shown nothing on this measure.
- The *simple* baseline uses little: the diameter of the vessel, the age, a straight line through three inputs, or a formula for the pressure drop. If it does nearly as well, the simple method is preferable, because it is easier to test and to explain.
- The *strong* baseline is the best that is available for the task, set up with the same care as the new method.

In our study the rival was “an established score”, and the measure was the share of right answers. The empty baseline does better than both scores on this measure. The paper names no simple rival. A reader would like to know what AUC the diameter of the artery or the age reaches, because the risk score uses the age as an input. If the age alone reached 0.78, the study would not show that the residence time adds anything. With the standard error of 0.027 from Section 6, the interval of the gain would reach from −0.03 to 0.07.

> **Calculation.** An AUC of 0.80 against 0.78 in the same patients: 0.02 ± 1.96 × 0.027: from −0.03 to 0.07

### Fair and weak comparisons

A new method receives months of attention, and the rival is often run once with its default settings. The comparison then measures the attention. A fair one gives both the same data, the same number of attempts at the settings, and the same measure, and it states what was done.

For learned flow models the comparison with a classical solver has its own trap: the solver can be made faster by accepting a larger error, so the times are comparable only at equal error. A systematic review examined this for flow problems. Of 76 articles that claimed to outperform a standard numerical method, 60 compared with a weak baseline [McGreivy and Hakim 2024, Section 2 Weak baselines]. When the authors repeated ten results with a stronger baseline, it was better than the learned solver in seven [McGreivy and Hakim 2024, Section 2 Weak baselines]. The ten were chosen among often cited articles and simple geometries, and the review left out several classes of problems, so the shares do not apply to all learned solvers (**pn6** explains the fair comparison step by step).

### Ablations

A new method usually changes several things at once: the network, the training data, an additional term in the loss (the quantity that the training makes small), the settings. An ablation removes one of them at a time and measures again. If the result stays the same without the additional term, the term was not the reason for the gain. If several changes are proposed at once, it is sometimes a single one that brought the improvement [Lipton and Steinhardt 2018, Section 3.2 Failure to Identify the Sources of Empirical Gains].

An ablation has limits. Two parts can replace each other, so that leaving out either one does no harm although one of them is needed. The effect of a part can also lie within the scatter of the training runs (Section 6). The most informative ablation for a model with physics in it removes the physics and gives the same network the same data.

**To remember.** Before you accept an improvement, calculate what the empty rival reaches, look for a simple one, and check that the strong one was given the same effort. If a paper changes several things at once, ask which of them was removed again.

## 11. Study designs and risk of bias

**In short.** How patients came into a study often matters more than the statistics afterwards. Looking back at old records, choosing clear cases, and following only the patients with a positive result each shift the numbers, and a larger number of patients does not repair this. Whether the use of a model helps patients can be shown only by a comparison of patients treated with and without it, ideally assigned by chance.

The intervals of Sections 6 to 8 describe chance. They assume that the patients in the study are like those for whom the result is meant. This section treats the ways in which they are not.

### Retrospective, prospective, and randomised studies

In a retrospective study, the patients and the outcomes already exist, and the model is applied to the records. This is quick, and it allows the authors to see the outcomes while they build the model. In a prospective study, the model and the question are fixed first, and the patients come afterwards. The prediction is written down before anybody knows the outcome.

Both show at best that a model predicts well. Whether patients fare better if doctors use it is a third question. If patients treated with the help of the model do better than others, they may have been healthier from the start, or treated in a better hospital. A cause that influences both the treatment and the outcome in this way is called a confounder. A randomised trial assigns the patients by lot. At the start, the two groups then differ only by chance in everything that is known and unknown. If both are also followed and examined in the same way, a difference in the outcome beyond chance is due to the assigned treatment.

| Kind of evidence                     | What it can show                                                                  | What stays open                                                       |
|:-------------------------------------|:----------------------------------------------------------------------------------|:----------------------------------------------------------------------|
| Same patients as in training         | the model can describe these data                                                 | everything about new patients                                         |
| Held-out patients of the same source | it works for similar patients                                                     | other hospitals                                                       |
| Patients of other sources            | it works elsewhere                                                                | use in daily practice                                                 |
| Prospective test                     | it works on patients who come one after another, without knowledge of the outcome | other hospitals, if the test ran in one, and whether anybody benefits |
| Randomised trial of its use          | patients fare better or worse with it                                             | other hospitals and other uses                                        |

Kinds of evidence for a prediction model, from weak to strong. The order concerns the question, and each kind can be carried out well or badly.

The number of patients does not move a study down this table. Ten thousand records from one hospital remain a retrospective study of one hospital (**hc1** and **t8** use such ladders for flow models and for clotting).

### Four ways to a result that is too good

**The patients are too clear.** If severe cases are compared with healthy volunteers, any test separates them. In practice the difficult patients lie between. This is called spectrum bias, and it raises sensitivity and specificity.

**The outcome was examined only after an alarm.** If only patients with a positive test receive the exact examination, the missed ones remain undiscovered, and the sensitivity looks too high. This is called verification bias.

**The outcome knows the prediction.** If the doctor who decides whether there is a clot has seen the score, the two are no longer independent. The same holds if the prediction is part of the definition of the outcome.

**Patients are missing.** Scans of poor quality, patients who did not return, and cases in which the program failed are often left out. They are rarely a random selection. A paper should say how many patients were available at the start and why each group was left out.

Our constructed study looks back at the records of one hospital. Of 260 patients, 60 were excluded because the network could not outline the vessel, and the paper mentions this in one line. For a new patient, the first question is whether the network gives a result at all, and in about a quarter it did not. The sensitivity of 80% applies to the others.

### Unpublished results

A study with a disappointing result is published less often. This publication bias acts on the literature and not on the single study. In a random sample of articles on learned solvers for partial differential equations, 94.8% of the abstracts that mentioned positive or negative results of experiments mentioned only positive ones [McGreivy and Hakim 2024, Section 3 Reporting biases]. This proves no single paper wrong. It means that the average of the published results is probably better than the average of all results. A protocol registered before the study, with the main comparison named, makes the omission visible.

Checklists: PROBAST+AI, TRIPOD+AI, and others

Several checklists turn these points into questions. They serve two different purposes, judging and reporting.

PROBAST+AI is a tool for *judging* a prediction model. It goes through four domains [Moons et al. 2025, PROBAST+AI, ‘Noteworthy changes and additions to PROBAST+AI’]: the participants and data sources, the predictors, the outcome, and the analysis. In each it asks about the quality of the development of the model, and about the risk of bias in its test. In the first three it also asks about *applicability* [Moons et al. 2025, Step 3: Assess quality, risk of bias, and applicability of the prediction model for each…], that is, whether the patients, the predictors, and the outcome fit the reader’s question. The bias can go in either direction, so that the true performance is over- or underestimated [Moons et al. 2025, Risk of bias].

TRIPOD+AI is a list for *reporting*, with 27 items [Collins et al. 2024b, Summary points]. Its authors state that it is not a tool for judging quality [Collins et al. 2024b, TRIPOD+AI statement, ‘Noteworthy changes and additions to TRIPOD 2015’]. A paper can fulfil every item and describe a poor study completely. CONSORT-AI plays the same part for randomised trials of systems with artificial intelligence, and DECIDE-AI for their first use in a clinic.

**To remember.** A paper that names a reporting checklist has told you that you can find the information. Whether the study is sound, you still have to judge.

**To remember.** Before reading the numbers, find out how the patients were selected, who was left out, who determined the outcome, and whether that person knew the prediction. No statistical method corrects these points afterwards without further assumptions.

## 12. Several studies together

**In short.** A meta-analysis combines the results of several studies and gives a mean with a confidence interval. This interval tells where the mean of all such hospitals lies. The prediction interval tells what to expect in the next hospital, and it is wider if the hospitals differ. A reader who wants to use a score in a new place needs the second.

One study describes one group of patients. If a score has been examined in several hospitals, the results can be combined in a *meta-analysis*. More precise results receive a larger weight. The combination has two parts that are easily mixed up: a mean, and the differences between the hospitals.

### Two sources of scatter

The results of five hospitals differ for two reasons. Each was measured in a limited number of patients, so chance moves it. And the score may truly work better in one hospital than in another. The second kind of difference is called heterogeneity. A random-effects meta-analysis allows for it. It assumes that each hospital has its own true value, and it estimates the mean of these values and their spread, called $\tau$.

Suppose that the score was examined anew, without the faults of Section 5, in our hospital and in four others. The five AUCs are 0.80, 0.74, 0.85, 0.70, and 0.78. The first happens to equal the number in the abstract, which itself could not be used here. The mean is 0.78, and its 95% confidence interval reaches from 0.73 to 0.83. The interval for the true AUC in a further hospital of the same kind reaches from 0.64 to 0.88. An AUC measured there would scatter more, because chance in the choice of its patients is added.

> **Calculation.** Five constructed hospitals together, calculated with the log-odds of the AUC: AUC 0.80, 0.74, 0.85, 0.70, 0.78 with 30, 25, 40, 20, and 35 clots; Spread between hospitals: Q = 6.3 with 4 degrees of freedom, τ = 0.20, I² = 36%; Mean: 1.28 ± 1.96 × 0.149, as an AUC 0.78, from 0.73 to 0.83; Next hospital: 1.28 ± 2.78 × √(0.20² + 0.149²), as an AUC from 0.64 to 0.88

**Figure 12.** The interval for the next hospital is much wider than the interval for the mean. Each line is one constructed hospital with its 95% interval, and larger squares have more weight. The diamond is the mean with its confidence interval, and the bar below it is the prediction interval. *Try:* give every hospital ten times as many patients. The interval for the mean hardly changes, because it is limited by the differences between the hospitals. The interval for the next hospital becomes wider: chance now explains little of the scatter of the five results, so nearly all of it counts as real differences. *Simplified:* the standard errors are calculated for normal curves of equal width.

### Two intervals for two questions

Figure 12 is a forest plot, the usual picture of a meta-analysis. It draws both intervals below the five hospitals. The confidence interval answers how well the *mean* of all such hospitals is known. With more and more hospitals it shrinks to a point. The prediction interval answers where the true effects of 95% of similar future studies are expected [IntHout et al. 2016, Prediction intervals]. It does not shrink to a point, because the hospitals really differ.

The difference has consequences. Among meta-analyses with a significant mean and with some heterogeneity, the prediction interval contained “no effect” in 347 of 479, or 72% [IntHout et al. 2016, Results]. A treatment can thus help on average and be without benefit in some places.

If a paper reports a prediction interval that is identical to the confidence interval although the hospitals differ strongly, one of the two is probably a slip (**t6** shows such a case).

### The size of the differences

Many papers state $I^2$, the share of the scatter that is not explained by chance. In our example it is 36%. The number is often read as the size of the differences, and it is not. It depends on the number of patients: with ten times as many patients in each hospital and the same five AUCs, it becomes 94%. Very precise studies can have a high $I^2$ with tiny differences, and small studies one of 0 with very different effects [IntHout et al. 2016, Interpretation of heterogeneity]. The spread $\tau$ and the prediction interval describe the differences in the unit of the result.

> **Calculation.** The same five AUCs with ten times as many patients in each hospital: I² = 94%, τ = 0.32; Mean 0.78, from 0.72 to 0.82; Next hospital: from 0.57 to 0.90

A combination does not improve the studies. If all five looked back at clear cases, the mean has the same bias with a narrower interval. And with five hospitals the spread between them is itself poorly known, so the prediction interval is a rough guide.

#### The calculation (research level)

AUCs are combined on the log-odds scale, $\theta_j = \operatorname{logit}(A_j)$, with the standard error $s_j = \text{SE}_j / \big(A_j(1-A_j)\big)$. The random-effects model states

$$
\hat\theta_j \sim \mathcal N(\theta_j, s_j^2), \qquad \theta_j \sim \mathcal N(\mu, \tau^2).
$$

With the weights $w_j = 1/s_j^2$ and the weighted mean $\bar\theta$, the scatter of the results is measured by $Q = \sum_j w_j(\hat\theta_j-\bar\theta)^2$. If all hospitals had the same true value, $Q$ would be about $k-1$ for $k$ hospitals. The excess gives

$$
I^2 = \max\!\left(0, \frac{Q-(k-1)}{Q}\right), \qquad
\hat\tau^2 = \max\!\left(0, \frac{Q-(k-1)}{\sum_j w_j - \sum_j w_j^2/\sum_j w_j}\right).
$$

This estimate of $\tau^2$ is named after DerSimonian and Laird, and others exist. The mean $\hat\mu$ uses the weights $1/(s_j^2+\hat\tau^2)$, and its standard error is the root of one divided by their sum. The two intervals are

$$
\hat\mu \pm 1.96\,\text{SE}(\hat\mu), \qquad
\hat\mu \pm t_{k-1}\sqrt{\hat\tau^2+\text{SE}(\hat\mu)^2} .
$$

The factor $t_{k-1}$ comes from the $t$-distribution and allows for the uncertain $\hat\tau$. We follow the analysis of prediction intervals cited above and use $k-1$ degrees of freedom. Its example has seven studies [IntHout et al. 2016, Example: topical steroids for nasal polyps] and 6 degrees of freedom [IntHout et al. 2016, Example: topical steroids for nasal polyps]. Other texts use $k-2$, which gives 0.62 to 0.89 in our example. For few studies, the simple confidence interval above is also somewhat too narrow, and corrected versions exist.

> **Calculation.** With the other common choice of the factor: 3 degrees of freedom: factor 3.18 instead of 2.78; Next hospital: from 0.62 to 0.89

**To remember.** With few hospitals, state which estimate of $\tau$ and which factor were used. The prediction interval depends visibly on both.

**To remember.** For a decision about your own hospital, look for the prediction interval, and not for the confidence interval of the mean. If it is missing, compare the scatter of the single hospitals in the plot with the length of their own intervals, because small studies scatter by chance alone.

## 13. The study, read again

**In short.** The questions of this lecture have an order: first the design and the data, then the measure and the rival, and only then the size and the uncertainty of the number. Applied to the constructed study, they leave its last sentence without support and most of the others open. They also show which further data would be needed.

The sections treated one question each. A reader of a paper needs them in the order in which they can end the reading: if scans of the same patient lie on both sides of the division, the p-value no longer matters.

| Question                                               | Section | In the constructed study                                                                                             |
|:-------------------------------------------------------|:--------|:---------------------------------------------------------------------------------------------------------------------|
| 1\. Who are the patients, and who is missing?          | 11      | records of one hospital, 60 of 260 left out                                                                          |
| 2\. What is the reference?                             | 1, 2, 9 | for the network a solver, for the score the observed clots                                                           |
| 3\. By which unit were the data divided?               | 5       | by scans, with three from each patient                                                                               |
| 4\. How many versions were tried on the test patients? | 5       | 20, and the best was reported                                                                                        |
| 5\. Does the measure fit the question?                 | 1 to 4  | correlation for agreement, right answers for a rare event                                                            |
| 6\. What do the empty and the simple rival reach?      | 3, 10   | the empty one is better in right answers, a simple one is missing                                                    |
| 7\. How large is the result, and how uncertain?        | 6 to 8  | AUC 0.72 to 0.88, gain of 0.7 to 9.3 points, if chance were the only fault                                           |
| 8\. Are the stated risks true, also elsewhere?         | 4       | not reported                                                                                                         |
| 9\. Is the error small enough for the decision?        | 9       | open, because the error against patients was assumed, and the error against the solver may be larger in new patients |
| 10\. What is expected in the next hospital?            | 4, 12   | unknown, because one hospital cannot show it                                                                         |

Ten questions for a study, in the order in which we recommend asking them.

We return to the five sentences of the abstract.

1.  *The network agreed with the solver, with a correlation of 0.98.* The correlation does not show agreement. The limits, −0.46 to 0.22 s, describe the differences for all patients together. The plot of the differences shows in addition that the values are too low in the patients with the longest residence times. This fault can be corrected. The limits come from the same division by scans, however, so the errors may be larger in new patients.
2.  *An area under the curve of 0.80.* Scans of the same patients lay on both sides, and the best of 20 versions was reported. The number cannot be used for new patients. A new test is needed.
3.  *It recognised 24 of 30.* True as a count in this group. It comes from the same division and the same selected version as the AUC, so it cannot be used for new patients either. The interval from 63 to 90% contains chance alone. The 62 false alarms were left out.
4.  *Significantly more right answers.* The comparison was not fair. The new score had the advantage of the division by scans and of the choice among 20 versions. The established score had neither, if it was fixed before the study. The p-value of 0.04 speaks only about chance and does not remove these advantages. The gain also concerns a measure on which an empty program wins.
5.  *It can guide treatment in other hospitals.* Nothing in the study supports this, because no other hospital was examined and no treatment was guided. In a hospital with fewer clots, the stated risks would be too high even if the ranking stayed the same.

The study is not worthless. It describes a network and a risk score that can be tested, and it shows which faults the next test has to avoid. Whether the residence times are close to those of the solver in new patients is as open as the ranking. The test would divide by patients, fix one version beforehand, include a simple rival, and take place in a second hospital.

**To remember.** Read the methods before the results, and stop at the first question whose answer removes the basis of the number. Then write down what the study does show, which is usually less than the abstract says and more than nothing.

## Summary

A number in a paper answers one question about one group of patients. The lecture has gone through the questions that decide how far it carries.

For a predicted **field**, the percentage depends on the denominator and the weights, and the mean hides the worst case. For two **methods** that measure the same thing, the differences count and not the correlation. For an **alarm**, the share of right alarms depends on how frequent the event is. A **risk score** can rank patients well and still state false risks, above all in a hospital with fewer events.

A **test** needs patients who had no part in the making of the model, neither in the training nor in the choice among versions. The **uncertainty** of a score is governed by the smaller group, usually the patients with the event. A **p-value** describes how often chance alone would give a result at least as extreme, and the interval beside it shows which differences remain possible. An **error** is small enough if the total of all errors is clearly smaller than the distance to the threshold.

The surroundings decide as much as the number. A **non-inferior** method may be worse, by no more than a margin that somebody chose. A gain over a **weak rival** is not progress, a careful calculation does not correct a **biased selection** of patients, and the mean of several hospitals does not describe the next one.

**To remember.** If you remember one habit from this lecture, let it be this: calculate what an empty program would reach in the same patients, and what the score would do in your own.

## Open questions

- **How should several sources of uncertainty be reported together?** Patients, training runs, settings, and hospitals each add their own scatter. Most papers report one of them, and a common form for all is missing.
- **How can a score be watched after its introduction?** Patients, scanners, and treatments change, and a successful score changes the outcomes that it predicts, because patients at high risk are treated. The observed risks then no longer show whether the stated ones were right.
- **How much agreement does a decision need?** Limits of acceptable error for calculated flow quantities are rarely derived from a decision. For many quantities, such as residence time, the threshold itself is not established.
- **What replaces a test set that has been used for years?** Public benchmarks lose their value with every method that is adjusted to them, and new ones with clinical outcomes are expensive.

## Check yourself

1.  A test has a sensitivity of 90% and a specificity of 90%. Of 1,000 patients, 5% are ill. What share of the alarms is right?
2.  A program for a rare event reports 90% right answers in 200 patients, 16 of whom had the event. What else do you need to know, and what do you compare first?
3.  A network and a solver agree with a correlation of 0.99 in the pressure drop. The limits of agreement, for network minus solver, reach from −6 to 2 mmHg. An intervention is considered above 20 mmHg. For which patients is the network sufficient?
4.  A calculated value is 9.2, and the threshold is 10. The network contributes a spread of 0.3 and the model equations one of 0.4, independently of each other. How likely is it that the true value lies beyond the threshold? (In a normal curve, 5% of the values lie more than 1.64 standard deviations above the mean.)
5.  Two segmentation methods were compared in 40 patients. In 30 the results are equally good, in 8 the new method is better, and in 2 the old one. Is the new method better? (Ten tosses of a coin give 8 or more of one side in 11% of the repetitions.)
6.  A new diagnostic method may lead to at most 3 percentage points more events than the old one. In three trials, the 95% intervals for the difference are −1.0 to 2.4, −1.5 to 3.6, and 0.4 to 2.8 points. What does each show?
7.  A paper divides 5,000 heartbeats of 50 patients at random into training and test and reports an AUC of 0.97. Name two reasons why the number may not hold for new patients.
8.  A meta-analysis reports a mean AUC of 0.82, with a confidence interval from 0.79 to 0.85 and a prediction interval from 0.60 to 0.93. Your hospital wants to introduce the score. Which interval do you use, and what do you do first?
9.  A risk score is calibrated in a hospital in which 20% of the patients have the event. In your hospital 10% have it, and otherwise the patients are alike. What is the true risk of a patient for whom the score states 50%? Does the AUC change?
10. Under the usual care, 40 of 1,000 patients have an event within a year. A new treatment has a hazard ratio of 0.7, which stays the same throughout the year. How many patients in 1,000 are spared an event?

Answers

The answers follow in the order of the questions.

1.  Of 50 ill patients, 45 receive an alarm. Of 950 healthy ones, 95 do. The share is 45 of 140, or 32%. [Calculation: Exercise 1: 50 ill: 45 found, 5 missed; 950 healthy: 10% false alarms, so 95; Right alarms: 45 ÷ (45 + 95) = 32%]
2.  The empty program, “no event” for everybody, is right in 92%, so the reported program does worse on this measure. [Calculation: Exercise 2: Always no event: 184 ÷ 200 = 92%; Program: 180 ÷ 200 = 90%] You need the four counts, or sensitivity and specificity, and best also the ranking and the calibration.
3.  The correlation does not help. The network gives values that are 2 mmHg too low on average, and in 95% of the patients the error lies between 6 too low and 2 too high. A patient with a network value well below 14 or well above 22 mmHg is very probably on the same side of the threshold with the solver. Between them the network does not decide. Correcting the mean shift would move this range to 16 to 24 mmHg, but not narrow it, because its width comes from the scatter of the differences. [Calculation: The undecided range before and after the correction: Solver minus network from −2 to 6 mmHg: undecided from 20 − 6 = 14 to 20 + 2 = 22 mmHg; After a correction by 2 mmHg, from −4 to 4 mmHg: undecided from 16 to 24 mmHg; Width 8 mmHg in both cases] All this concerns agreement with the solver, and not with a measurement.
4.  The total spread is 0.5, and the distance of 0.8 is 1.6 spreads. With a normal curve, the chance is about 5%. [Calculation: Exercise 4: √(0.3² + 0.4²) = 0.5; Distance: 10 − 9.2 = 0.8, so 0.8 ÷ 0.5 = 1.6 spreads; Chance beyond the threshold for a normal curve: 5%] If the two errors tend to go in the same direction, it is higher, and if they tend to compensate each other, it is lower.
5.  The 30 equal results say nothing. In 10 disagreements, 8 to 2 or a more uneven result would occur by chance with a probability of 0.11. [Calculation: Exercise 5: 10 fair coin tosses, 8 or more of one side: 2 × (45 + 10 + 1) ÷ 1,024 = 0.11] The study does not show that the new method is better, and it does not show that both are equal. It is too small. The simple interval of Section 7 would reach from 0.2 to 29.8 points and just exclude zero. With ten disagreements that formula is too rough, and the exact probability decides. [Calculation: The simple interval in Exercise 5: Difference: (8 − 2) ÷ 40 = 15 points; Standard error: √(8 + 2 − 6² ÷ 40) ÷ 40 = 7.5 points; 15 ± 1.96 × 7.54: from 0.2 to 29.8 points, although p = 0.11]
6.  The first trial shows non-inferiority: the whole interval lies below 3. It does not show that the method is better or equal. The second shows nothing definite. The third also shows non-inferiority, although the method is worse, because the interval lies above 0 and below 3. [Calculation: Exercise 6: Upper end of the interval 2.4 points, margin 3 points: inside; Upper end 3.6 points: beyond the margin; Lower end 0.4 points: above 0, so the new method is worse]
7.  Heartbeats of the same patient lie on both sides, so the network can recognise the patient. The uncertainty is governed by the 50 patients and not by the 5,000 heartbeats. In addition, all patients may come from one source, and several versions may have been tried on the test.
8.  The prediction interval, because your hospital is the next one and not the mean. It contains values at which the score is of little use. Before the introduction, test ranking and calibration in your own patients, with enough events.
9.  The odds of the event are 20 to 80, or 0.25, in the first hospital and 10 to 90, or 0.111, in yours, which is 0.44 times as much. A stated risk of 50% has the odds 1. The true odds are 0.44, which is a risk of 0.44 ÷ 1.44, or 31%. [Calculation: Exercise 9: Odds of the event: 20 ÷ 80 = 0.25 and 10 ÷ 90 = 0.111, ratio 0.44; Stated risk of 50%: odds 1, so the true odds are 0.44; 0.44 ÷ 1.44 = 31%] The AUC stays the same, because the order of the patients does not change.
10. The share without an event rises from 0.960 to $0.960^{0.7} = 0.972$. About 28 of 1,000 have an event, so about 12 are spared one. [Calculation: Exercise 10: Usual care: 1,000 − 40 = 960 without an event; 0.960^0.7 = 0.972, so 28 of 1,000 have an event; 40 − 28 = 12] The ratio alone would not have shown how few they are.

**To remember.** If an answer surprised you, write down the four counts, or draw the interval. Both turn most of these questions into simple arithmetic.

## Limits of the evidence

The lecture teaches methods, and its evidence differs from that of a lecture on results.

- **The main example is constructed.** The study, its patients, its faults, and all its numbers are ours. The faults were put in to be found. A real study rarely has all of them, and its authors rarely describe them so openly.
- **The calculations use simple shapes.** Scores follow two normal curves of equal width, patients are independent of each other, and the hospitals differ only in the frequency of clots. Real groups deviate from this, and the numbers would change. We expect the direction of most effects to be the same for other shapes, but we have not calculated it. The effect of a new hospital on the ranking can go either way.
- **General statistics is stated without a source.** Definitions and formulas that stand in every textbook have no note in the margin. Statements about single studies and disputed points have one.
- **Shares from reviews apply to what was reviewed.** The 60 weak baselines among 76 articles concern flow problems and exclude several classes. The 329 papers with leakage were gathered from reviews that looked for errors. Neither is the share in the whole literature.
- **Two trials were read as abstracts.** For FAVOR III Europe and FLAVOUR II we hold the abstract and not the full article, so we cannot judge their conduct.
- **Checklists change.** PROBAST+AI and TRIPOD+AI are described as in the texts of 2024 and 2025.

**To remember.** The rules of this lecture rest on calculation and can be checked by hand. The shares from reviews show that a fault occurs often, and not how often it occurs in the paper before you.

Table of evidence

The table lists the sources that carry a statement in the text, with the kind of evidence behind each.

| Statement                                             | Source                                  | Kind of evidence                          | Extent                                        |
|:------------------------------------------------------|:----------------------------------------|:------------------------------------------|:----------------------------------------------|
| Correlation is not agreement, limits fixed beforehand | Giavarina 2015                          | methods article                           | constructed example                           |
| One voxel in a small structure                        | Reinke et al. 2023                      | catalogue of pitfalls by experts          | illustrations                                 |
| Equal ranking, different calibration                  | Van Calster et al. 2019                 | methods article that reports a validation | 2 million patients                            |
| Exchange rate at a threshold                          | Vickers et al. 2019                     | methods article                           | worked example                                |
| Random division is not independent                    | Collins et al. 2024a                    | guidance                                  | none                                          |
| Best setting on data without information              | Varma and Simon 2006                    | simulation                                | samples of 40                                 |
| Overfitting by the researcher who looks at the test   | Varoquaux and Cheplygina 2022           | review with recommendations               | none                                          |
| Kinds of leakage                                      | Kapoor and Narayanan 2022               | survey of reviews, preprint               | 17 fields, 329 papers                         |
| Error across the parts of a cross-validation          | Varoquaux 2017                          | simulation and brain images               | preprint read                                 |
| Sources of chance in benchmarks                       | Bouthillier et al. 2021                 | experiments with networks                 | preprint read                                 |
| Meaning of the p-value                                | Greenland et al. 2016                   | methods article by several statisticians  | none                                          |
| Non-inferiority                                       | FAVOR III Europe, FLAVOUR II            | randomised trials, abstracts              | 2,000 and 1,839 patients                      |
| From limits to a standard uncertainty                 | Taylor and Kuyatt 1994                  | guideline of a standards institute        | none                                          |
| Weak baselines                                        | McGreivy and Hakim 2024                 | systematic review                         | 82 articles                                   |
| One change among several brings the gain              | Lipton and Steinhardt 2018              | critical essay, preprint read             | none                                          |
| Prediction intervals                                  | IntHout et al. 2016                     | analysis of published meta-analyses       | 479 with a significant mean and heterogeneity |
| Checklists                                            | Collins et al. 2024b, Moons et al. 2025 | consensus of experts                      | none                                          |

**To remember.** Most rows are methods or guidance. Only the validation of the two cardiovascular scores and the two trials report on patients.

## Further reading

These texts explain a part of the lecture more fully, and most need little mathematics.

- **p-values and intervals:** Greenland and others go through the common misreadings one after another (Greenland et al. 2016).
- **Agreement:** Giavarina works through a Bland-Altman plot with numbers that can be recalculated (Giavarina 2015).
- **Calibration and benefit:** Van Calster and others on calibration (Van Calster et al. 2019), and Vickers and others with a step-by-step guide to decision curves (Vickers et al. 2019).
- **Testing a prediction model:** Collins and others describe the ways to divide data and what each can show (Collins et al. 2024a).
- **Machine learning in medical imaging:** Varoquaux and Cheplygina on data, rivals, and benchmarks (Varoquaux and Cheplygina 2022).
- **Leakage:** Kapoor and Narayanan with their list of eight kinds (Kapoor and Narayanan 2022).
- **Measures for images:** Reinke and others with a picture for each pitfall (Reinke et al. 2023).
- **Several studies together:** IntHout and others on prediction intervals (IntHout et al. 2016).

These lectures of the other series use the module most:

- **pn6** compares learned and classical solvers at equal error, and **pn5** tests the coverage of intervals.
- **hc1** grades the evidence for a calculated flow quantity, and **hc4** discusses trials with hazard ratios and margins.
- **fm1** compares foundation models with simple rivals.
- **t6** and **t7** judge models of clots in patients, and **t8** asks when a model may inform a decision.
- **cm10** treats the validation of models of the heart.

## References

- Andersen et al. 2024 (FAVOR III Europe, abstract). Quantitative flow ratio versus fractional flow reserve for coronary revascularisation guidance (FAVOR III Europe): a multicentre, randomised, non-inferiority trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/39488224?resultType=core&format=json
- Bouthillier et al. 2021. Accounting for Variance in Machine Learning Benchmarks. https://arxiv.org/abs/2103.03098
- Collins et al. 2024a. Evaluation of clinical prediction models (part 1): from development to external validation. https://pmc.ncbi.nlm.nih.gov/articles/PMC10772854/
- Collins et al. 2024b. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/
- Giavarina 2015. Understanding Bland Altman analysis. https://pmc.ncbi.nlm.nih.gov/articles/PMC4470095/
- Greenland et al. 2016. Statistical tests, P values, confidence intervals, and power: a guide to misinterpretations. https://pmc.ncbi.nlm.nih.gov/articles/PMC4877414/
- Hu et al. 2025 (FLAVOUR II, abstract). Angiography-derived fractional flow reserve versus intravascular ultrasound to guide percutaneous coronary intervention in patients with coronary artery disease (FLAVOUR II): a multicentre, randomised, non-inferiority trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/40174597?resultType=core&format=json
- IntHout et al. 2016. Plea for routinely presenting prediction intervals in meta-analysis. https://pmc.ncbi.nlm.nih.gov/articles/PMC4947751/
- Kapoor and Narayanan 2022. Leakage and the Reproducibility Crisis in ML-based Science. https://arxiv.org/abs/2207.07048
- Lipton and Steinhardt 2018. Troubling Trends in Machine Learning Scholarship. https://arxiv.org/abs/1807.03341
- McGreivy and Hakim 2024. Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations. https://arxiv.org/abs/2407.07218
- Moons et al. 2025. PROBAST+AI: an updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods. https://pmc.ncbi.nlm.nih.gov/articles/PMC11931409/
- Reinke et al. 2023. Understanding metric-related pitfalls in image analysis validation. https://arxiv.org/abs/2302.01790
- Taylor and Kuyatt 1994. NIST Technical Note 1297 1994 Edition. https://nvlpubs.nist.gov/nistpubs/Legacy/TN/nbstechnicalnote1297.pdf
- Van Calster et al. 2019. Calibration: the Achilles heel of predictive analytics. https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996/
- Varma and Simon 2006. Bias in error estimation when using cross-validation for model selection. https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/
- Varoquaux 2017. Cross-validation failure: small sample sizes lead to large error bars. https://arxiv.org/abs/1706.07581
- Varoquaux and Cheplygina 2022. Machine learning for medical imaging: methodological failures and recommendations for the future. https://pmc.ncbi.nlm.nih.gov/articles/PMC9005663/
- Vickers et al. 2019. A simple, step-by-step guide to interpreting decision curve analysis. https://pmc.ncbi.nlm.nih.gov/articles/PMC6777022/
