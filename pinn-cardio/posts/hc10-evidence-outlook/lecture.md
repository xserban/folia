# From a published model to clinical use

Source: https://xserban.github.io/folia/pinn-cardio/posts/hc10-evidence-outlook/ · Version 0.14 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Itu et al. 2016 (abstract), ¶4], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture describes what lies between a published model and its use for patients, and it closes the series. It follows a made-up hospital that is offered a learned copy of its flow solver, calculates in how many vessels the decision would change, and reads the documents and trials on which the use of such programs rests. It then puts the ten decisions of the series side by side and asks what makes a strong test. It helps to have read Lecture 1, which introduces the pressure ratio and the levels of evidence. Other medical knowledge is not needed. Nothing in the lecture is medical advice.*

## Introduction

A published model becomes useful when a hospital applies it to its own patients. Between the paper and this use lie a comparison with a measurement, the decision of an authority, sometimes a trial, and at the end the question whether the results hold for these patients, on these scanners, and with this version of the program. This lecture follows that way for the pressure ratio of the coronary arteries, the one application in the series for which we hold documents of every step. It then collects what the other lectures found.

A few sentences are enough for readers who begin here. A narrowed artery of the heart matters if too little blood can pass. During a catheter examination, a thin wire measures the pressure behind the narrowing and divides it by the pressure in the aorta. A ratio of 0.80 or less is generally regarded as significant (see Lecture 1). A program can compute the same ratio from a CT scan, by solving the equations of the flow or with a network that learned from such solutions. This lecture calls them the solver and the copy, and the measured value the wire.

**Running example.** A hospital sends patients with a narrowed coronary artery to a catheter examination if the computed ratio is 0.80 or less. It uses a program with a solver for about 1,000 vessels a year. The solver runs in the hospital and needs about three minutes for each patient. A manufacturer offers a learned copy of this solver. Its brochure states a correlation of 0.9994 with the solver, the value that was published for a real network in 2016. The hospital has to decide whether the copy may take the place of the solver. **The hospital, its program, and the offer are made up,** and nothing in this lecture is advice for the treatment of a real patient.

| Line              | For this hospital                                                                                                                            |
|:------------------|:---------------------------------------------------------------------------------------------------------------------------------------------|
| **Decision**      | Replace the solver by the learned copy, or keep it                                                                                           |
| **Measured**      | The CT scan of each patient                                                                                                                  |
| **Assumed**       | The flow at maximal effort in each patient, as before. In addition, that these patients and scans resemble those from which the copy learned |
| **Computed**      | The pressure ratio, by the solver or by the copy                                                                                             |
| **Compared with** | The solver in the brochure, and the wire in published studies of other patients                                                              |

The question of the series applies here as well: what would one know without the learned model? The answer is unusually simple, because the hospital already has the solver.

**Outline.** §1 calculates what a close copy changes in the decision, and what a small constant offset changes. §2 reads the documents with which such programs were admitted in the United States. §3 compares trials by what the other group received. §4 describes what is special about learned models once they are in use. §5 puts the decisions of all ten lectures side by side. §6 derives from them what makes a strong test. The levels of evidence are defined in Lecture 1 §4 and are used here only as numbers.

**To remember.** A program that is offered to a hospital raises three questions: with what was it compared, in whom, and which version was it?

## 1. Solver, copy, and wire

**In short.** In a study of 125 narrowings, a learned copy agreed almost perfectly with its solver and was right in 83% of the narrowings compared with the wire. The answer “never significant” would have been right in 70%. If the ratios scatter by 0.10 around 0.85, which is our assumption, the copying error of this study moves about 1% of the vessels across the limit of 0.80, and that of a later registry about 2%. A constant offset of 0.02, a size that we chose, moves about 7%, and the correlation with the solver does not show it.

### One study, two comparisons

Itu and colleagues published the network in 2016 (Itu et al. 2016 (abstract)). It learned from artificial arteries, for which a simplified solver had computed the ratio. The test used 87 patients with 125 narrowings, in whom the wire had been used as well. We hold only the abstract.

| Comparison in the same 125 narrowings   | Result                                                                                       | Question it answers                              | Level |
|:----------------------------------------|:---------------------------------------------------------------------------------------------|:-------------------------------------------------|:------|
| Copy against solver                     | Correlation 0.9994, mean difference −0.0008, scatter 0.0039 [Itu et al. 2016 (abstract), ¶4] | Did the network learn the solver?                | 1     |
| Copy against wire                       | Right in 83% [Itu et al. 2016 (abstract), ¶4]                                                | Is the narrowing on the right side of the limit? | 4     |
| “Never significant” against wire (ours) | Right in 70%                                                                                 | How much of the 83% needs no program?            | none  |

The levels are those of Lecture 1 §4.

The wire found 38 significant narrowings among the 125 [Itu et al. 2016 (abstract), ¶4]. A rule that calls none of them significant is therefore right in the other 87. The rule is useless, since it finds nobody who needs help. It shows how high a share of right answers is without any information about the single vessel, and that the copy adds something to it. With 125 narrowings, both shares are uncertain by about 7 to 8 points, and probably by somewhat more, because several narrowings can belong to one patient. In the larger registry of Lecture 4 §3, the learned ratio was right in 78% of 525 vessels, and “never significant” would have been right in 60%.

> **Calculation.** The study of 2016 in numbers of narrowings: Significant on the wire: 38 of 125, of which 81.6% = 31 were recognised; Not significant: 87 of 125, of which 83.9% = 73 were recognised; Right: 31 + 73 = 104 of 125 = 83%, wrong: 21; The rule “never significant”: 87 of 125 = 70%

> **Calculation.** Uncertainty of the two shares in 125 narrowings: Calculated as if the narrowings were independent of each other; 104 of 125: 95% interval 76% to 89%; 87 of 125: 95% interval 61% to 77%

The gain from the copy was time, and little of it. On the same workstation with eight processor cores, the solver needed on average 196 seconds and the network 2.4 [Itu et al. 2016 (abstract), ¶4]. The abstract does not give the accuracy of the solver against the wire. Both times are short compared with the preparation of the scan (see Lecture 1 §6). Lecture 4 §2 describes the network.

**To remember.** The agreement with the solver says that the copy was made well. The agreement with the wire says how close the number comes to the measurement, and it is the one to compare with a rule that needs no program. Whether patients benefit is a third question (§3).

### What the copying error changes

A correlation cannot be translated directly into decisions. The question for the hospital is how many vessels receive another class, because the copy lies on the other side of 0.80. Only vessels close to the limit can do so. Two quantities are therefore enough: how many vessels lie close to the limit, and how large the copying error is.

For the first we need an assumption. We take ratios that follow a bell curve with mean 0.85 and standard deviation 0.10. About 31% of the vessels then lie below 0.80, as in the study, where the wire found 30%. Near the limit there are 3.5% of the vessels for each 0.01 of the ratio.

> **Calculation.** Vessels close to the limit: Assumed: bell curve with mean 0.85 and standard deviation 0.10; Below 0.80 lie 31% of the vessels; Height of the curve at 0.80: 3.5% of the vessels for each 0.01 of the ratio

The copying error had a standard deviation of 0.0039, so an average size of 0.003. We assume that it is as large near the limit as elsewhere. A vessel changes sides if its error points towards the limit and is larger than its distance from the limit. The share of such vessels is the density at the limit multiplied by the average size of the error, and this is 1.1%.

> **Calculation.** Vessels that change sides because of the copying error: Average size of an error with standard deviation 0.0039: 0.8 × 0.0039 = 0.0031; Share of the vessels: 3.5% × 0.0031 ÷ 0.01 = 1.1%; The exact sum over all ratios gives the same 1.1%

In the 125 narrowings, this is one or two. Compared with the wire, 21 were wrong. By this estimate, nearly all of these errors were already present in the solver. They can come from the tracing of the artery, from the assumed flow, and from the wire itself, which does not give exactly the same value twice. A better copy would not remove them. For the one or two narrowings, however, the copy does change the advice.

> **Calculation.** Copying error beside all wrong classes: Moved by the copying error: 1.1% of 125 = 1.4 narrowings; Wrong compared with the wire: 21 narrowings

The study of 2016 came from the makers of the network. In the later registry with 525 vessels, four of whose 17 authors also came from the maker, the correlation between the learned and the computed ratio was 0.997 [Coenen et al. 2018 (abstract), ¶4]. With the same assumed spread, this belongs to a copying error twice as large, and about 2% of the vessels change sides.

> **Calculation.** The copying error in the registry: Correlation 0.997 and spread 0.10: error = 0.10 × √(1 ÷ 0.997² − 1) = 0.0078; Share of the vessels: 3.5% × 0.8 × 0.0078 ÷ 0.01 = 2.2%, or 2.0 to 2.4% with the rounding of the correlation

**To remember.** To judge a copying error, multiply its average size by the density of vessels at the limit. The result is the share of vessels with another class, and it says more than the correlation. An error that all solutions of the solver share remains in the copy.

### What a constant offset changes

Now let the copy be shifted, so that all its values are 0.02 too high. Such a shift can arise if the copy meets vessels or images that differ from those of its training, and reacts to the difference where the solver does not. The vessels between 0.78 and 0.80 then move to the other side, and these are about 7%.

> **Calculation.** Vessels that change sides because of a constant offset: Two steps of 0.01: 2 × 3.5% = 7%; Exact: 6.7% if all values are 0.02 too high, 7.4% if they are 0.02 too low

The correlation with the solver remains exactly the same, because it ignores a number that is added to all values. A brochure that states only the correlation would not reveal the shift. The study of 2016 also stated the mean difference, which would.

> **Calculation.** Correlation with the solver: Copying error only: 0.10 ÷ √(0.10² + 0.0039²) = 0.9992; With an offset in addition: the same value, because a correlation ignores what is added to all values

**Figure 1.** A shift that is easily overlooked in the cloud of points moves about 7% of the vessels to the other class, and the correlation stays at 0.999. Each point is one vessel, with the ratio of the solver on the horizontal axis and that of the copy on the vertical one. Highlighted points have changed sides. *Try:* set the offset to zero and increase the scatter, until as many vessels change sides as with an offset of 0.02. *Simplified:* 300 invented vessels with a bell curve around 0.85, an error of the same size everywhere, and no wire. The shares in the text below the drawing are calculated for the whole curve and not counted from the points.

A scatter that moves as many vessels as the offset of 0.02 would have to be about six times as large as the published one. The correlation would then fall to 0.97. A correlation thus warns of scatter and not of a shift. The size of 0.02 is our choice. At equal size the two errors hardly differ: an offset of 0.0039 moves 1.4% of the vessels, and the scatter of 0.0039 moves 1.1%. The danger of the offset is that it can grow without being seen in the correlation. The two errors also differ in their direction. In Figure 1 the scatter moves vessels both ways, so that improvements and mistakes partly balance. The shift moves all of them the same way, here from “refer” to “do not refer”.

> **Calculation.** The scatter that moves as many vessels as the offset: Scatter of 0.024: 6.6% of the vessels change sides; Correlation: 0.10 ÷ √(0.10² + 0.024²) = 0.97

> **Calculation.** Offset and scatter of the same size: Offset of 0.0039 upwards: 3.5% × 0.0039 ÷ 0.01 = 1.4%; Scatter with standard deviation 0.0039: 1.1%

With 1,000 vessels a year, the copying error of the brochure would change the class of about 11 vessels in the hospital. An unnoticed shift of 0.02 upwards would change about 67, all of them from “refer” to “do not refer”. The number of patients differs from the number of vessels: a patient with a second significant narrowing is still referred. The brochure rules out neither, because its value comes from other patients and other scanners.

> **Calculation.** A year with 1,000 vessels: Copying error: 1.1% of 1,000 = 11; Offset of 0.02 upwards: 6.7% of 1,000 = 67, all from “refer” to “do not refer”

How the result depends on our assumption

The spread of 0.10 is assumed, since the abstract does not give it. Three things speak for its size. If the copying error does not depend on the ratio, the published correlation and the published scatter together imply a spread of about 0.11. Two commercial programs applied to 216 vessels gave spreads on both sides of it, 0.08 and 0.17 [Li et al. 2024, Paired sample t-test]. And with 0.10 the share below the limit agrees with the study.

> **Calculation.** The spread that belongs to the published values: If the copying error does not depend on the ratio, correlation = spread ÷ √(spread² + error²); 0.9994 and 0.0039 give a spread of 0.11, or 0.11 to 0.12 with the rounding of the correlation

With another spread, and always 31% of the vessels below the limit, the shares change as follows.

| Spread of the ratios | Copying error 0.0039 | Offset 0.02 upwards | Offset 0.02 downwards |
|:---------------------|:---------------------|:--------------------|:----------------------|
| 0.08                 | 1.4%                 | 8.2%                | 9.3%                  |
| 0.10                 | 1.1%                 | 6.7%                | 7.4%                  |
| 0.12                 | 0.9%                 | 5.6%                | 6.1%                  |
| 0.15                 | 0.7%                 | 4.5%                | 4.8%                  |

A bell curve also contains a few ratios above 1, which do not occur in reality. This does not matter here, because only the vessels near 0.80 count.

**To remember.** The size of the shares depends on the assumed spread. That an offset of 0.02 moves about six times as many vessels as a copying error of 0.0039 holds for all spreads in the table.

**To remember.** Ask for the number of vessels whose class changes, and in which direction. The correlation does not show a shift. Even a mean difference of zero does not exclude one near the limit, for example if the copy draws all values towards their mean.

### A test that needs no wire

The hospital can learn a great deal without a new catheter examination. Suppose that it runs both programs on its own scans of the past year, and that the two classes differ in 1% of the vessels. In the other 99%, both are right or both are wrong. Whatever the wire would have shown, the shares of right classes can then differ by at most 1 percentage point on these scans.

This upper bound holds for every program and every group of patients, if both programs give a class for every vessel. Scans without a result have to be counted separately.

The bound concerns all right answers together, and it can hide a serious loss. Suppose that 10 of 1,000 vessels change, and that all 10 are significant narrowings that the copy misses. The share of right classes falls by only 1 point. If 50 of the 1,000 vessels are significant, the share of recognised narrowings falls by 20 points, and with 310 by 3 points. The hospital therefore has to count both directions separately, and to look at how close to 0.80 the changed vessels lie. Changes far from the limit cannot come from a small copying error.

> **Calculation.** One per cent of changed classes, all of them missed narrowings: Changed: 10 of 1,000 vessels; 50 significant narrowings: 10 ÷ 50 = 20%; 310 significant narrowings: 10 ÷ 310 = 3%

If the classes differ in 10% of the vessels, the copy may be much worse, much better, or equally good. Then the wire is needed in the vessels in which the two programs disagree, since the others contribute equally to both.

The bound compares the copy with the solver and says nothing about the solver. If the solver is wrong in every fifth vessel, a faithful copy is wrong in about every fifth vessel as well.

Can a copy be better than its solver?

If the copying error has no bias and is not correlated with the error of the solver, the copy cannot come closer to the wire than the solver in the mean squared difference. The reason is a sum of squares. The error of the copy is the error of the solver plus the copying error, and without a correlation their squares add.

For other measures there is no such limit.

- **Class.** The wire shows 0.79, the solver 0.805, and the copy 0.799. The copy is on the right side by luck.
- **Correlation.** A copy that enlarges the true differences between the patients a little can correlate better with the wire than its solver, although its mean squared difference is larger. [Calculation: A copy that agrees better with the wire than its solver: Wire values with standard deviation 1, solver = wire + independent error with standard deviation 1; Copy = solver + 0.1 × (wire − its mean): the copying error is zero on average and not correlated with the error of the solver; Correlation with the wire: solver 1 ÷ √2 = 0.71, copy 1.1 ÷ √(1.1² + 1) = 0.74; Mean squared difference from the wire: solver 1, copy 1 + 0.1² = 1.01] Training on a solver alone gives a network no reason to do this.

A network can become better than the solver in all three measures if measurements enter its training. Then it is no longer a pure copy, and the bound above on the difference between the two still holds.

Random errors of the solver are a special case. A network trained on many solutions learns their average and leaves the random part out. Its copying error is then correlated with the error of the solver, so that the rule above does not apply, and the copy can come closer to the wire.

**To remember.** A small advantage of a copy over its solver in one study can be chance. Without measured data in the training, a copy can remove random errors of its solver, but it keeps the errors that all solutions share.

The hospital asks the manufacturer for a trial period in which both programs run on the same scans. If only about 1 to 2% of the vessels change, as we calculated for the two published studies, in both directions and all close to 0.80, the copy is about as useful as the solver was, and the gain is about three minutes of computing for each patient. A few hundred vessels are the least that is needed: with 3 changed classes in 300, the true share can lie between 0.3 and 3%. So few changes do not show the direction either, because three of them all point the same way by chance in one case of four. The scans of a whole year are better.

> **Calculation.** How precise the trial period is: 3 changed classes in 300 vessels = 1%; 95% interval: 0.3% to 2.9%

**To remember.** If a new program is to replace an old one, first count in how many of your own patients the decision changes. This share limits how much the share of right answers can fall or rise. Count the two directions separately, because a missed narrowing and a false alarm have different consequences.

## 2. What the regulator saw

**In short.** The first program for the pressure ratio from CT was admitted in the United States in 2014, a learned one in 2022. In both cases, the published summary rests the accuracy on patients in whom the wire had been used. The document of 2014 also states limits: which patients were missing, which targets were set, and what was not clear. The American guidance on the credibility of models covers models built on physics, and not learned models that stand alone.

### Two ways to a clearance

Software that calculates a value for a medical decision counts as a medical device. In the United States, the Food and Drug Administration (FDA) decides about it before it is sold. Two of its procedures matter here. In a De Novo request, a new kind of device is examined for the first time, and the FDA sets conditions for all later devices of this kind. In a 510(k) clearance, the manufacturer shows that its device is substantially equivalent to one that is already sold, the *predicate*. Both end with a public summary.

Clearance is level 6 in this series, a status and not a comparison. The level of the evidence behind it has to be read from the summary.

### Four documents

| Date and document                                          | What was admitted                                                                                                                                          | Accuracy that the summary reports                                                                                                                           |
|:-----------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **26 November 2014**, De Novo, version 1.4                 | A flow simulation [FDA De Novo DEN130045 (FFRCT v1.4), DEVICE DESCRIPTION] at the manufacturer, from the CT scan of the patient                            | Prospective study [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT] with 254 patients [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT], against the wire |
| **13 January 2016**, 510(k), version 2.0                   | The next version, with the same technological characteristics [FDA 510(k) K152733 (FFRCT v2.0, 2016), Section 5.6 Technological Characteristics of Device] | The data of the same study [FDA 510(k) K152733 (FFRCT v2.0, 2016), Section 5.10.2.2 FFRCT v2.0 Clinical Validation], calculated again                       |
| **1 April 2022**, 510(k), another manufacturer             | A program that estimates the ratio with deep neural networks [FDA 510(k) K213657 (DEEPVESSEL FFR, 2022), Device Description]                               | 244 patients from eight hospitals [FDA 510(k) K213657 (DEEPVESSEL FFR, 2022), Performance Data], against the wire                                           |
| **18 July 2025**, 510(k), version 4.0 of the first program | A retrained algorithm for deposits in the vessel wall [FDA 510(k) K250902 (Heartflow Analysis, 2025), Section 6.1 Algorithm Updates]                       | Markings of physicians for these deposits. No new accuracy of the pressure ratio                                                                            |

Sources: (FDA De Novo DEN130045 (FFRCT v1.4)), (FDA 510(k) K152733 (FFRCT v2.0, 2016)), (FDA 510(k) K213657 (DEEPVESSEL FFR, 2022)), (FDA 510(k) K250902 (Heartflow Analysis, 2025)). The date of the first is the one in the database of the FDA (FDA De Novo database entry DEN130045).

Which parts of the first program are learned?

The first program consists of a solver as far as the document of 2014 describes it. The document of 2025 calls the device AI-based [FDA 510(k) K250902 (Heartflow Analysis, 2025), 5. Indications for Use] and says that its core technology has been trained with deep learning since 2015 [FDA 510(k) K250902 (Heartflow Analysis, 2025), 6. Technological Characteristics of Device]. The ratio itself is still described as the result of a simulation [FDA 510(k) K250902 (Heartflow Analysis, 2025), 5. Indications for Use]. Apart from the analysis of the deposits, the summary does not name which steps are learned. The division into “a solver” and “a learned program” is therefore less sharp in products than in this lecture.

**To remember.** Read a clearance as a date, a version, and a stated use. The evidence behind it is described in the summary, and it can be older than the version.

### The numbers behind the clearances

In the study for the first program, the targets for the vessels were fixed in advance: at least 65% of the significant narrowings recognised, and at least 55% of the others cleared. The manufacturer chose these targets, and the FDA had not agreed to them [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT], because the study took place outside the United States. The results were clearly better, 84% [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT] and 86% [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT].

A comparison with simple rules says more than the targets. For whole patients the document of 2016 contains the necessary shares.

| Rule, compared with the wire in the same 254 patients | Right                                                                                       |
|:------------------------------------------------------|:--------------------------------------------------------------------------------------------|
| Reading the CT scan by eye, narrowing above 50%       | 53% [FDA 510(k) K152733 (FFRCT v2.0, 2016), Section 5.10.2.1.1 HeartFlow NXT study results] |
| “Never significant” (ours)                            | 69%                                                                                         |
| Computed ratio, version 1.4                           | 81% [FDA 510(k) K152733 (FFRCT v2.0, 2016), Section 5.10.2.1.1 HeartFlow NXT study results] |

The computed ratio was better than both. The low share for the reading by eye has an explanation, too. It recognised 94% of the patients with a significant narrowing [FDA 510(k) K152733 (FFRCT v2.0, 2016), Section 5.10.2.1.1 HeartFlow NXT study results] and paid for this with many false alarms. The share of right answers does not say which kind of error a method makes.

> **Calculation.** The study of 254 patients, in numbers of patients: The published shares fit only one division: 80 patients with a significant narrowing, 174 without; Recognised: 69 of 80 = 86.3%, cleared: 137 of 174 = 78.7%; Right: 206 of 254 = 81%; The rule “never significant”: 174 of 254 = 69%

The learned program of 2022 was right in 85% of its 244 patients [FDA 510(k) K213657 (DEEPVESSEL FFR, 2022), Performance Data], where “never significant” would have been right in 58%. The 85% must not be compared with the 81% above. The patients were different, and the share of significant narrowings was larger.

> **Calculation.** The study of 244 patients, in numbers of patients: The published shares fit only one division: 103 patients with a significant narrowing, 141 without; Recognised: 90 of 103 = 87.4%, cleared: 118 of 141 = 83.7%; Right: 208 of 244 = 85%; The rule “never significant”: 141 of 244 = 58%

The predicate of the learned program was version 2.0 of the first one [FDA 510(k) K213657 (DEEPVESSEL FFR, 2022), Submitter]. According to the summary, the two differ only in the algorithms [FDA 510(k) K213657 (DEEPVESSEL FFR, 2022), Conclusions]. They were not applied to the same patients, as far as the summary shows. The summary says that the study met criteria fixed in advance [FDA 510(k) K213657 (DEEPVESSEL FFR, 2022), Performance Data], with targets of 75 and 70% [FDA 510(k) K213657 (DEEPVESSEL FFR, 2022), Performance Data] for the vessels. It does not state what the networks had learned from, whether their computed flow was tested, or whether the patients were examined for this study or earlier. An authority may have seen more than it publishes. The reader of the summary has not.

For the hospital, a clearance of the copy would show that an authority accepted it for a stated use. Whether this version was compared with the wire, and in whom, has to be read in the summary. The clearance would not show in how many vessels the copy and the present solver decide differently. That is the test at the end of §1.

**To remember.** A clearance through an equivalent predecessor does not mean that the two programs were tested against each other. Look for the accuracy against the measurement, for the simplest rule in the same patients, and for what the summary leaves open.

### What the regulator wrote about the limits

The document of 2014 names its own limits openly. The agreement was not precise over the whole range of the ratio [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT]. Among the patients there were no Black patients, and only 1.2% were Hispanic [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT]. More calcium in the arteries could be expected in these groups, and the performance was maintained below a calcium score of 1,000 [FDA De Novo DEN130045 (FFRCT v1.4), HeartFlowNXT], a measure of the calcium seen on the CT scan. This argument is indirect and does not replace a test in these groups (see Lecture 1 §7). All patients already had an appointment for a catheter examination, and it was not clear whether the results hold for a broader group [FDA De Novo DEN130045 (FFRCT v1.4), BENEFIT/RISK DETERMINATION].

The FDA then set conditions for all devices of this kind. The computed value has to be compared with a clinically accepted method [FDA De Novo DEN130045 (FFRCT v1.4), SPECIAL CONTROLS], and the validity of the modelling has to be shown by tests outside the patient as well [FDA De Novo DEN130045 (FFRCT v1.4), SPECIAL CONTROLS]. For the first program, this was a comparison with measured velocities in a laboratory model [FDA De Novo DEN130045 (FFRCT v1.4), PERFORMANCE TESTING - BENCH].

In November 2023 [Credibility of Computational Models Program: Medical Devices, Credibility of Computational Models Program: Research on Computational Models and Simulat…], the FDA published guidance on how the credibility of a computational model can be shown. It is written for models built on physics or on mechanisms [FDA, credibility of computational modelling, Assessing the Credibility of Computational Modeling and Simulation in Medical Device Subm…] and does not apply to learned models that stand alone [Credibility of Computational Models Program: Medical Devices, Credibility of Computational Models Program: Research on Computational Models and Simulat…]. For devices with artificial intelligence, the FDA announced a separate guidance on 7 January 2025, as a draft that is not yet to be applied [FDA, notice of 7 January 2025, ¶1]. By our reading, a learned copy of a solver has something of both: it learned from a model built on physics, and it runs as a learned model. We hold neither guidance in full, only the pages and the notice that announce them, and these do not say how such a copy is treated. In the European Union, software of this kind falls under the regulation of medical devices of 2017 [Lwele and Chikweto 2026, Section 10 Ethical, Regulatory, and Deployment Considerations]. In December 2026 we hold no published European summary that could be set beside the four American ones.

**To remember.** The most useful sentences of such a document are those on patients who were missing and on claims that could not be confirmed. Compare them with your own patients.

## 3. Trials and their comparators

**In short.** Accuracy does not show that patients fare better. This is tested by trials in which one group is treated with the program and another without it. What such a trial can claim depends on what the other group received and on the event that was counted. Learned programs have been tested in trials, for the coronary arteries and for ablation. In both, one result was clearly better, and another one that matters to patients was not.

### The same method against two rivals

A program that calculates the pressure ratio from X-ray films, without a wire, was tested in several large trials, of which two are compared here (all in Lecture 4 §4). In China, 2021, the other group was treated by the visual impression of the films. After one year, 5.8% with the program and 8.8% without it [Xu et al. 2021 (FAVOR III China, abstract), ¶4] had died, had an infarction, or needed a further treatment for a lack of blood in the heart muscle. In Europe, 2024, the other group was treated with the wire. Now the program had the worse result, 6.7% against 4.2% [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4], with a similar but not identical definition of the events.

The two results do not contradict each other. A program can be better than the eye and worse than the wire. The trials also differed in the patients, the hospitals, and the years, so the comparator need not explain the whole difference. It does decide what sentence each trial can support.

**To remember.** “Better in a trial” is an incomplete sentence. It needs the ending “than”, followed by what the other group received.

### What each comparator allows

| The other group received                                                            | Trials                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | What such a trial can claim                                                                                                                                                                                     |
|:------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Usual care**                                                                      | TARGET 2023, 1,216 patients, *learned* ratio from CT: 28 against 46% [Yang et al. 2023 (TARGET, abstract), ¶4] of the catheter examinations without consequence, serious events not clearly different [Yang et al. 2023 (TARGET, abstract), ¶4]                                                                                                                                                                                                                                                                                                                                | For the event that was counted, the whole strategy is better or worse than this usual care. A difference that was not found is no proof of equality. The accuracy of the number is not tested                   |
| **Usual care**                                                                      | FORECAST 2021, 1,400 patients, ratio from CT within a strategy: costs, not clearly different [Curzen et al. 2021 (FORECAST), Primary endpoint: total cardiac costs at 9 months]                                                                                                                                                                                                                                                                                                                                                                                                | As for TARGET                                                                                                                                                                                                   |
| **Usual care**                                                                      | PRECISE 2023, 2,103 patients, ratio from CT within a strategy: 4.2 against 11.3% [Douglas et al. 2023 (PRECISE), Primary Net Effectiveness End Point] with a counted event. The difference comes from catheter examinations without a relevant narrowing, 27 against 107 [Douglas et al. 2023 (PRECISE), Primary Net Effectiveness End Point]. Deaths and infarctions, 18 against 12 [Douglas et al. 2023 (PRECISE), Primary Net Effectiveness End Point], were not clearly different                                                                                          | As for TARGET                                                                                                                                                                                                   |
| **Usual care**                                                                      | PIONEER IV 2026, 2,130 patients, ratio from X-ray films, news page: 7.4 against 6.1% [American College of Cardiology 2026 (PIONEER IV news page), PIONEER IV: Angiography-Derived FFR vs. Usual Care in Patients Undergoing PCI] with an event, non-inferiority not shown. Among the patients who were treated according to the plan it was shown, with 5.5 against 5.3% [American College of Cardiology 2026 (PIONEER IV news page), PIONEER IV: Angiography-Derived FFR vs. Usual Care in Patients Undergoing PCI]. This group, however, is no longer formed by chance alone | As for TARGET                                                                                                                                                                                                   |
| **The eye of the physician**                                                        | FAVOR III China 2021, 3,825 patients, ratio from X-ray films: fewer events, see above                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | Treatment chosen with this number is better than treatment chosen by eye, in such patients                                                                                                                      |
| **A measurement in the artery**                                                     | FAVOR III Europe 2024, 2,000 patients, the same ratio: more events, see above, non-inferiority not shown [Andersen et al. 2024 (FAVOR III Europe, abstract), ¶4]. ALL-RISE 2026, 1,930 patients, another program, news page: 6.9 against 7.1% [American College of Cardiology 2026 (ALL-RISE news page), ALL-RISE: AI-Supported Coronary Flow Assessment Performs Similarly to Gold-Standard Wire-…], non-inferior                                                                                                                                                             | For these events, treatment with the program is not worse than with the measurement by more than a margin fixed in advance. If this is not shown, the program can be worse, or the trial too small              |
| **The standard treatment alone**                                                    | TAILORED-AF 2025, 374 patients, *learned* program that marks places for ablation: after one procedure, 88 against 70% [Deisenhofer et al. 2025 (TAILORED-AF), Primary efficacy endpoint] free of atrial fibrillation, but 60 and 60% [Deisenhofer et al. 2025 (TAILORED-AF), Secondary efficacy endpoints] free of all fast rhythms of the atria. After one or two procedures, 76 against 71% [Deisenhofer et al. 2025 (TAILORED-AF), Secondary efficacy endpoints] were free of all of them, not clearly different                                                            | Program and additional treatment together have an effect. Whether the places have to come from the program remains open                                                                                         |
| **The standard treatment alone**                                                    | CUVIA-PRR 2025, 304 patients, places from a *simulation*, press release: 78 against 60% [European Society of Cardiology 2025 (CUVIA-PRR press release), ¶8] free of all fast rhythms of the atria after 18 months                                                                                                                                                                                                                                                                                                                                                              | As for TAILORED-AF                                                                                                                                                                                              |
| **No simulation**, in the same years but mostly earlier, and not assigned by chance | Planned Fontan operations 2026, 396 patients, of whom 217 with a classical simulation: early venous pressure 14.2 [Benli et al. 2026, CFD-guided sizing subcohort (Era II)] against 15.3 mmHg, serious events within five years not clearly different [Benli et al. 2026, CFD-guided sizing subcohort (Era II)]                                                                                                                                                                                                                                                                | The two groups differ. The study corrected for known differences [Benli et al. 2026, CFD-guided sizing subcohort (Era II)], but the cause can still lie in the later period or in the selection of the patients |

Coronary trials: see Lecture 4 §4, with intervals and the other results. Ablation: see Lecture 2 §7. Fontan operations: see Lecture 7 §2. Interests of makers: see §10. Of two numbers, the first belongs to the group with the program or the simulation. TARGET and both FAVOR III trials are known to us as abstracts only. In both FAVOR III trials and in ALL-RISE, an event is a death, an infarction, or a further treatment of the arteries within one year, with small differences between the trials. In PIONEER IV, a stroke counts as well [American College of Cardiology 2026 (PIONEER IV news page), PIONEER IV: Angiography-Derived FFR vs. Usual Care in Patients Undergoing PCI]. A program is called non-inferior if the trial excludes a disadvantage larger than a margin fixed in advance.

Two rows contain a learned program. In ALL-RISE, artificial intelligence only reduces the manual steps (see Lecture 4 §4). The program for ablation learned from electrograms that experts had marked [Deisenhofer et al. 2025 (TAILORED-AF), Machine-learning algorithm], and the paper describes no equation of the electrical wave in it. What the program of TARGET learned from is described in two ways in its published design (see Lecture 4 §4). Neither trial was made to show what physics adds to a learned model. Both rows also have two halves. In TARGET, fewer examinations were without consequence, partly because more patients were treated, and symptoms improved to a similar degree in both groups. In TAILORED-AF, atrial fibrillation returned less frequently after one procedure, while other fast rhythms made up for it, and the procedure took almost twice as long.

**To remember.** First cover the result and read only what each group received and which event was counted. Then write down the strongest sentence that the trial could support, and compare it with the headline.

### A trial that a poor program could win

In trials against usual care, a poor program can look good. If the usual care refers many patients without need, a program that shows 0.90 for everybody also reduces the needless examinations. The harm would appear in lasting complaints, in later treatments, and in the number of infarctions and deaths, if these are recorded and the trial is large and long enough. The benefit has to be read together with these numbers.

A trial against the wire has the opposite weakness. If the patients have few events, two strategies look alike even if one of them is worse. This is why the margin matters, and why it has to be smaller than the harm that one wants to exclude.

None of the trials in the table compared a learned with a calculated ratio, and for the hospital such a trial would hardly be sensible. If the two programs decide differently in 1% of the vessels, the patients receive nearly the same treatment, and no trial of realistic size would find a difference. If they decide differently in 10%, the first question is which of them agrees better with the wire in these vessels.

**To remember.** A trial is worth its effort where a program changes many decisions. Count the changed decisions first.

## 4. Training data as part of the model

**In short.** A solver is wrong if its equations or its inputs are wrong. A learned model can also be wrong because a patient does not resemble those from whom it learned. In neither case does the computed value announce the error. After a new scanner or a new version, both need a new comparison. For the learned model it is harder to say in advance which results will change. Planned changes can be approved in advance, if the plan states the tests and the limits.

### What can be checked without a patient

A solver can be tested by itself. One refines its grid and watches whether the result settles, and one compares it with cases whose solution is known (see cm10 §3 and §4 in the series on computational cardiovascular modelling). The numerical error can be estimated for a new patient too, if the same refinement is repeated for his or her artery.

A network has no grid that could be refined. A small error on the training examples does not guarantee accuracy [Lwele and Chikweto 2026, Section 8 Verification, Validation, and Uncertainty Quantification]. Its error for a new patient depends on how close this patient is to the training examples, and it is usually known only from tests on similar people. The solver can still help here. If a learned model answers a question that a solver can answer too, single cases can be calculated again with the solver at any time, in patients for whom no measurement exists. This holds for a copy and for a network trained on the equations.

Solver and learned model, side by side

| Question                                          | Solver                                              | Learned model                                                                    |
|:--------------------------------------------------|:----------------------------------------------------|:---------------------------------------------------------------------------------|
| What determines the result?                       | Equations, inputs, and grid                         | The same inputs, the training examples, and the course of the training           |
| How is the calculation checked for a new patient? | With a finer grid                                   | With a solver, if one can answer the same question, otherwise with a measurement |
| What happens far from known cases?                | The equations still hold. Their assumptions may not | No statement is possible without a test                                          |
| What changes with a new version?                  | Usually a part that can be named                    | Possibly every result, also where nothing was meant to change                    |

Neither column is the better one in general. The equations of a solver do not help if the assumed flow is wrong, and a network that learned from measurements can correct such an error.

**To remember.** Ask of a learned model for whom it was trained and for whom it was tested. These two groups belong to the description of the model, like the equations of a solver.

### Other patients, other scanners

A difference between the training examples and the later use is called a distribution shift. Its size cannot be predicted from the first test. In the series, it was sometimes large and sometimes small.

- **A large loss.** A network that recognised ruptured aneurysms by their shape fell from an area under the curve of 0.85 to 0.71 in a second collection of patients. A simple model fell from 0.82 to 0.67 in the same two collections (see Lecture 6 §4). The loss is therefore no special fault of the network.
- **A small loss.** A network for severe narrowing of the aortic valve reached 0.98 in later patients of its own hospital, and 0.94 and 0.95 in two groups elsewhere [Holste et al. 2023, Methods and results] (see Lecture 3 §5).
- **A new person.** For the blood pressure from a sensor on the skin, the errors scattered by 7.6 mmHg if the network knew the person, and by 12.1 mmHg if it knew only four pressures of this person, in 15 young volunteers (see Lecture 9 §2).

Classical programs are affected as well. Of the first program for the pressure ratio, the American document says that its performance is unknown for scanners for which it was not tested [FDA De Novo DEN130045 (FFRCT v1.4), LIMITATIONS].

In its second year, the hospital buys a new CT scanner. Nobody changes the copy, and yet its results can shift. The solver receives the same new images and reacts as well, but not necessarily in the same way. The hospital repeats the test of §1 with scans from the new scanner. If the classes now differ in 7% of the vessels instead of 1%, and all in the same direction, it has found a shift without a single wire. Which of the two programs is closer to the truth, it does not know yet. The test also has a blind spot: if the arteries appear wider on the new images, both programs shift together, and their classes still agree. Only a measurement would show this.

**To remember.** Whether a program works elsewhere is shown by results from elsewhere, if they include enough patients who were not selected in the same way as before. After a change of the scanner or of the kind of patients, the comparison has to be repeated.

### A new version

Programs in hospitals do not normally learn on their own. The usual case is a locked model, which stays as it was when it was tested. The manufacturer of the first program writes that its algorithms are frozen and validated before each release [FDA 510(k) K250902 (Heartflow Analysis, 2025), 6. Technological Characteristics of Device]. A version trained anew with more data is a new model, and it needs new evidence.

The documents of §2 show two kinds of evidence for a new version.

**The same targets again.** In 2016 the new version was applied to the data of the earlier study and passed the same targets as the old one. That both versions pass does not show that they agree. Two programs that are right in 87% of the vessels, as the learned one of 2022 was, can disagree in none of them or in up to 26%. For a patient who receives another answer after an update, this is the difference that counts. The summary of 2016 does not report in how many vessels the two versions differed.

> **Calculation.** How far two programs of equal accuracy can disagree: Right in 86.8% of 311 vessels, so wrong in 41; Wrong in the same 41 vessels: no disagreement; Wrong in different vessels: 41 + 41 = 82 of 311 = 26%

**A plan for changes.** Since the changes of a learned program can be foreseen, they can be approved in advance. A change control plan states what will be changed, how the change will be tested, and which limits must be kept. The authorities of the United States, Canada, and the United Kingdom have written common principles for such plans, according to which the changes must stay within the original purpose of the device [Predetermined Change Control Plans: Guiding Principles, Guiding Principles]. The FDA announced its final guidance on them [FDA, notice of 4 December 2024, ¶1] on 4 December 2024. The clearance of July 2025 contains such a plan, with three planned changes to the recognition of deposits [FDA 510(k) K250902 (Heartflow Analysis, 2025), 10. Summary of Predetermined Change Control Plan (PCCP)] in the vessel wall. Each new version must be not inferior to the original one [FDA 510(k) K250902 (Heartflow Analysis, 2025), 10. Summary of Predetermined Change Control Plan (PCCP)] within limits that the summary does not give in numbers. Only for the overlap of the marked areas does it name one, a Dice score of 0.7. The plan does not cover the pressure ratio.

Two ways in which evidence wears out

**Small losses.** If each version were compared only with the one before it, small accepted losses could add up. A comparison with the original version, as in the plan above, prevents this.

> **Calculation.** Small losses that add up: Accepted loss for each new version: 2 percentage points; Five new versions, each compared with the one before: 5 × 2 = 10 percentage points; Five new versions, each compared with the original one: 2 percentage points

**The test data.** If the same patients are used to choose between many versions, the chosen one fits these patients a little too well, and the next test in new patients is disappointing. The manufacturer of the first program keeps the cases for its tests in a separate library [FDA 510(k) K250902 (Heartflow Analysis, 2025), 7. Summary of Performance Data], so that they do not enter the training.

**To remember.** A series of small, accepted steps needs one fixed starting point, and from time to time new patients.

**To remember.** For an update, ask three things: with which version was it compared, in which patients, and in how many of them does the answer change?

## 5. The series in one table

**In short.** Each lecture followed one decision. In Lectures 1, 3, 4, and 7 the computed answer rested on a quantity that nobody had measured in the patient, and a learned model did not supply it. Networks with equations were mostly compared with simulations. Their best comparisons with a measurement in patients, and those of copies of solvers, concern the coronary pressure ratio. What learned models added so far is mostly time, and in some studies smaller errors with few data. For each decision one can name the next study that would say more.

The table has two parts with the same ten rows. The first asks what the answer depends on, and how far one gets without a learned model. The second asks what a learned model has shown, and what should come next. All patients are made up, and the results stand in the section named in each row.

### Decision, basis, and rival

| Lecture and decision                                          | The computed answer depends on                                                                                                                                                       | Simple rival                                                                                                                                      |
|:--------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------|
| **1.** Refer for a catheter examination with a ratio of 0.78? | The assumed flow in the artery, and the difference to expect in one patient (§3, §5)                                                                                                 | The solver, which needs three minutes more                                                                                                        |
| **2.** Where to ablate in a scar?                             | The limit that defines the scar, and the arrival times of the wave (§3, §7)                                                                                                          | For the place, the usual procedure with the catheter. For the fibre angle, three measured directions, by hand in uniform tissue                   |
| **3.** Measure the filling pressure with a catheter?          | The filling pressure itself. Twice the pressure gives twice the stiffness from the same image (§1)                                                                                   | Indirect signs from ultrasound                                                                                                                    |
| **4.** Refer with a ratio of 0.86?                            | The assumed resistance of the small vessels. If it is 26% lower, the ratio is 0.80 (§1)                                                                                              | “Never significant”, right in 60% of the vessels against 78% with the learned ratio (§3)                                                          |
| **5.** Examine a narrowed aorta with a catheter?              | The flow, which was measured during the scan and differs at other times, and the definition of the pressure difference (§2)                                                          | Two arm and leg cuffs, or “20 mmHg” for everybody. In ten patients their mean errors were 7.3 and 7.6 mmHg, against 8.6 for the flow model (§2)   |
| **6.** Close or observe an aneurysm?                          | A rupture in the future, while most models learned from past ones (§1)                                                                                                               | The place of the aneurysm: area under the curve 0.66 against 0.71 for the network, in a second collection (§4)                                    |
| **7.** Measure the pressure in the lung with a catheter?      | The assumed lowest pressure. With 8 instead of 16 mmHg, the mean falls from 21.5 to 13.5 mmHg (§1)                                                                                   | One line, the law of the vessel wall, which gives the same value as the network                                                                   |
| **8.** Decide on a pacemaker from a shortened scan?           | What the network adds from other people. The limit for his ejection fraction is 2 points away, and fast and complete images differed by up to about 7 points in 19 of 20 people (§2) | The usual complete scan. For a small erased spot, the image filled with zeros, which shows it equally well, though with false copies of the heart |
| **9.** Treat a fall of the pressure at night as insufficient? | The share of a change that the watch follows (§1)                                                                                                                                    | The calibration value, or the average fall for everybody (§1)                                                                                     |
| **10.** Replace a solver by its copy?                         | Everything on which the solver depends, and the resemblance of the patients to the training (§1, §4)                                                                                 | The solver                                                                                                                                        |

The sections are those of the lecture in the same row. The numbers for the simple rivals in Lectures 4 to 7 are our own calculations. The rivals do not all use the same information. The solver, the law of the vessel wall, the place of the aneurysm, and the calibration value use what the model has as well. The rivals in Lectures 2 and 3 and the cuffs in Lecture 5 are other measurements. “Never significant”, “20 mmHg”, and the average fall use nothing from the patient.

The middle column has a pattern. The flow or the resistance in Lectures 1 and 4, the filling pressure in Lecture 3, and the lowest pressure in Lecture 7 are quantities that the equations need and do not contain. A solver and its copy stand before the same gap, and a more exact copy does not close it. A measurement would, but in Lectures 3 and 7 this is the catheter examination that one hoped to avoid. A network trained on such measurements in other people could narrow the gap, and it would have to be tested against them. The other rows depend on something else, for example the definition of the scar or of the pressure difference, the future of an aneurysm, or the knowledge that a network brings along.

The last column needs care. That a rival comes close in ten patients does not show that the model is worthless. It shows that these patients cannot tell the two apart. And a small mean error of the answer “20 mmHg” helps nobody, because it gives every patient the same advice.

**To remember.** Before asking for a better model, look for the quantity that decides the answer and was not measured. In Lectures 1, 3, 4, and 7 there was one.

### Learned models, and the next study

| Lecture                              | A learned model was compared with (level)                                                                                                                                                                                                                                                                                                                                                                                                                                                      | A study that could change the decision                                                                                                                                                                                         |
|:-------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **1 and 4.** Coronary pressure ratio | Copy of a solver: the wire, in 351 patients of five centres (4). Network trained with the equations, for X-ray films and not for CT: the wire, in 184 people [Xie et al. 2025 (abstract), ¶4], abstract, split not stated (4)                                                                                                                                                                                                                                                                  | Learned and computed ratio near 0.80, and the wire in a random part of the patients above it as well                                                                                                                           |
| **2.** Arrhythmia                    | Simulations (1). In one patient, points of the map that were left out (3). *Without physics:* a program that marks places for ablation, in a randomised trial of the treatment, which has no level (§3)                                                                                                                                                                                                                                                                                        | Simulated targets were added to the standard ablation in one randomised trial, which we know from a press release (§3). Next: simulated or learned targets against the same amount of ablation at places from the measured map |
| **3.** Heart muscle                  | Simulations (1). In one volunteer, the images of the fit (3). *Without physics:* reports of cardiologists on valves, in other hospitals (4)                                                                                                                                                                                                                                                                                                                                                    | Stiffness from images beside the catheter pressure in the same patients                                                                                                                                                        |
| **5.** Aorta                         | Simulations (1). In one volunteer, the speed of the blood and the area of the vessel (3). Pressure difference in patients: good agreement with the catheter [Jara et al. 2025 (ISMRM abstract), Synopsis] in a conference abstract, without the number of patients, so that it stays open whether this is 3 or 4                                                                                                                                                                               | Cuffs, scan, and catheter on the same day, with the definition of the difference fixed in advance                                                                                                                              |
| **6.** Neck and brain                | Simulations (1). For the neck artery, flow measured by MRI in 234 people (3). *Without physics:* past ruptures, in a second collection                                                                                                                                                                                                                                                                                                                                                         | Patients with unruptured aneurysms who are followed, with the learned value added to the usual risk score                                                                                                                      |
| **7.** Lung and one ventricle        | Simulations (1). The pressure of the volunteer was compared with nothing, so it has no level. *Without physics:* the catheter, in 40 later patients of the same hospital (4)                                                                                                                                                                                                                                                                                                                   | Network, flow signs, and catheter in the same patients                                                                                                                                                                         |
| **8.** Images                        | Complete recordings of the same scan in 355 persons, split not stated (3). A separate usual scan in 50 patients under 18 years (5)                                                                                                                                                                                                                                                                                                                                                             | Patients who cannot hold their breath, with a separate reference                                                                                                                                                               |
| **9.** Wearables                     | A finger cuff, in 15 volunteers of whom each was left out once, except for four given pressures (3). *Commercial programs of mostly unknown construction:* 24 hours with an arm cuff, in 50 people (4), and in 78 patients in a study planned in advance [Hongyo et al. 2026, Study design] (5). Catheter and cuffs, in 768 people [Qiu et al. 2026, Baseline Characteristics of the Participant Cohort], by the developers, who do not state whether these people were new to the program (4) | People new to the program whose pressure changes by different amounts, beside the simple rivals                                                                                                                                |
| **10.** Use in a hospital            | Solver and wire (1 and 4)                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Both programs on the scans of the hospital, and the wire where they disagree                                                                                                                                                   |

Levels as in Lecture 1 §4: 1 simulation, 3 people with a technical reference or one or a few people, 4 patients with the clinical reference, 5 the same in a study planned in advance with a fixed model. They belong to the comparison named in the cell and not to the lecture. We chose the strongest comparisons in the papers that we hold.

For the learned coronary ratio, a meta-analysis lists three of its 13 studies as prospective, among them the registry with 525 vessels [Lian and Zhang 2025, Studies and selection]. We hold no text that confirms it, so the level stays at 4 (Lian and Zhang 2025).

Three things can be read from this part.

**Equations and patients rarely meet.** The networks with equations of the flow or of the tissue were mostly tested against simulations. Exceptions with a clinical measurement in patients are the coronary ratio, for a copy of a solver and for networks trained with the equations (see Lecture 4 §5), and the narrowed aorta, for which we know only the short abstract (see Lecture 5 §2). This is a statement about the papers that we hold and not about what is possible.

**The contribution so far is mostly time.** A copy gives the answer of its solver sooner, and a shortened scan spares the patient minutes in the scanner. Whether such a gain matters depends on the slowest step of the whole examination (see Lecture 1 §6). In some studies the equations also reduced the error when few measurements were given, as for the blood pressure of people whom the network knew (see Lecture 9 §2 and Lecture 9 §3).

**A second contribution is knowledge from other people.** A network can recognise a narrowed valve without a measurement of the speed, or fill gaps in an image. This is information that no equation contains. It is only as good as the resemblance between the patient and the people from whom it comes.

**To remember.** A level says with what a result was compared, and it is no mark for quality. Whether a copy can replace its solver is tested first on level 1. The next useful study is often not a larger one of the same kind, but one in which the missing quantity is measured.

## 6. What makes a strong test

**In short.** Four demands separate strong from weak tests in this series: patients from elsewhere, a simple rival, the decision besides the accuracy, and a criterion that a program without information does not meet. They presuppose a reference that fits the question and enough patients to exclude chance, and they hold for classical models as well. None of them is sufficient alone.

### Four demands

The first question remains what the result was compared with. A copy can be tested on the scans of another hospital, beside a simple rival, with counted decisions and a good criterion. If its solver is the reference, the test still says nothing about the patients. For a statement about patients, the reference has to be a measurement in patients. The four demands come on top of this.

| Demand                                      | What it reveals                                                                                  | Why it is not enough alone                                                                                                                                                                                                                                                                       |
|:--------------------------------------------|:-------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Patients from elsewhere**                 | A network that knows one hospital only. In Lecture 6 it lost 0.14 of its area under the curve    | The other group can share the same fault: the aneurysms of Lecture 6 were grouped by a past rupture in both places, so that nothing was learned about a future one. The valve network of Lecture 3 lost little elsewhere, and still 84 of 100 alarms were false when 1.5% of the people were ill |
| **A simple rival**                          | A gain that belongs to the group of patients. In Lecture 4, “never significant” was right in 60% | A rival with a small mean error can be useless for the decision, such as “20 mmHg” for everybody in Lecture 5                                                                                                                                                                                    |
| **The decision, with both kinds of error**  | A number that improves without changing anything, or that shifts everybody to one side (§1)      | A trial can succeed because of additional treatment (§3), and says little about the number                                                                                                                                                                                                       |
| **A criterion that an empty program fails** | A test that measures nothing, such as the pressure at rest in Lecture 9                          | A program can pass with information of the wrong kind, for example from the clock instead of the skin                                                                                                                                                                                            |

The first demand is about the patients, the second about the comparison, the third about the consequence, and the fourth about the criterion itself. A study can meet three of them and fail at the fourth. It can also meet all four in so few patients that the gain may be chance. None is special to learned models: the flow model of Lecture 5 is a classical one, and in ten patients it was not shown to be better than two cuffs.

**To remember.** Go through the four demands one after the other, and name for each what the study did. An unmet demand is a gap in the evidence and not a proof that the program fails.

### Empty programs

The fourth demand is the least familiar, and it can be tested at a desk. Imagine a program that does not look at the patient, and calculate which result it would reach.

- For the share of right answers, the empty program is “never significant”. It was right in 70% of the narrowings in §1.
- For the mean error, it is a constant value in the middle of the usual range.
- For the correlation over many people, it is a value that was once set for each person. In Lecture 9 §1 it reached 0.94, with the spreads assumed there.
- For the number of needless examinations, it is a program that refers nobody.

Each criterion has its own empty program, so a good result needs a criterion for which no empty program does well. For yes-or-no answers there is a simple one. Add the share of ill people who are recognised and the share of the others who are cleared. A program that does not look at the patient reaches 100% on average, whether it says the same to everybody or tosses a coin. In a small group, chance alone moves the sum by several points. The copy of 2016 reached 166%, and the reading of the CT scan by eye 128%, although it had fewer right answers than “never significant”. The sum shows whether a program uses information about the patient. Whether it uses enough for a decision depends on how frequent the disease is and what each error costs (see Lecture 1 §7).

> **Calculation.** Recognised and cleared together: Program that says “significant” in a share s of the patients without looking at them: recognised s, cleared 1 − s, together 100%; Copy of 2016: 81.6% + 83.9% = 165.5%; Reading the CT scan by eye, 254 patients: 93.8% + 33.9% = 127.7%; Computed ratio in the same patients: 86.3% + 78.7% = 165.0%

**To remember.** Before you are impressed by a result, calculate what a program would reach that has never seen the patient.

The demands applied to one study

An example from outside the ten decisions shows how the demands are used. CARDIAC-FM is a network without equations. It learned from electrocardiograms and MRI scans of the same people in the UK Biobank and estimates who will develop atrial fibrillation or heart failure within five years. The study is a preprint of 2026 (Li et al. 2026 (CARDIAC-FM, preprint)).

- **Patients from elsewhere: met.** The authors tested their network in two American groups [Li et al. 2026 (CARDIAC-FM, preprint), External Validation in CHS and MESA Cohorts], one with 5,806 people [Li et al. 2026 (CARDIAC-FM, preprint), External Validation in CHS and MESA Cohorts] and one for which 6,814 had been enrolled [Li et al. 2026 (CARDIAC-FM, preprint), External Validation in CHS and MESA Cohorts]. There it received the electrocardiogram and no MRI [Li et al. 2026 (CARDIAC-FM, preprint), External Validation in CHS and MESA Cohorts]. Within the UK Biobank, people were divided and not scans [Li et al. 2026 (CARDIAC-FM, preprint), UK Biobank Data and Participant Characteristics].
- **A simple rival: met.** The rival was the usual score from traditional risk factors [Li et al. 2026 (CARDIAC-FM, preprint), Overview of Multimodal AI model]. In the first American group, network and score together were better than the score alone by 0.03 of the area under the curve for atrial fibrillation and 0.02 for heart failure [Li et al. 2026 (CARDIAC-FM, preprint), External Validation in CHS and MESA Cohorts], with an area of 0.73 and 0.77 [Li et al. 2026 (CARDIAC-FM, preprint), External Validation in CHS and MESA Cohorts]. The division into risk groups was better as well [Li et al. 2026 (CARDIAC-FM, preprint), External Validation in CHS and MESA Cohorts]. In the second group, network and score together again separated the people best. There, however, the division into risk groups was only similar to that of the score for atrial fibrillation and worse for heart failure [Li et al. 2026 (CARDIAC-FM, preprint), External Validation in CHS and MESA Cohorts], until the network had been adapted with a part of the data.
- **The decision: open.** The main text does not say for how many people the advice would change, or whether the stated risks agree with the observed ones.
- **An empty program: excluded.** The area under the curve is 0.5 for a program without information. For network and score together, the empty program is the score alone, so that only the gain of 0.02 to 0.03 counts. The main text gives no interval for it, so chance cannot be excluded.

This is a strong test of a modest gain, although its precision is not stated. It is stronger than many tests with more impressive numbers, because it shows what the network adds to a score that already exists.

**To remember.** If network and score are tested together, compare them with the score alone.

The four demands and the plan of the hospital

For the hospital, the four demands lead to a short plan. It asks only about the replacement, so the solver is the reference, and the plan says nothing about the agreement with the wire. Its own patients take the place of the patients from elsewhere. No other rival is needed. The decision is counted in vessels that change sides, separately for each direction. And the empty program is a copy that always shows the same ratio. It would be exposed at once, because it would decide differently from the solver in at least 31% of the vessels.

**To remember.** A small gain over a good rival in new patients, if it is larger than chance, is better evidence than an impressive result without a rival in patients of the training hospital.

## 7. Summary

**In short.** A close copy of a solver changes few decisions and repeats the errors that all solutions of the solver share. A constant offset can change more, and the correlation does not show it. The American summaries for programs that compute the pressure ratio rest on their accuracy against the wire. Trials support statements only about the comparison that they made. Learned models depend on their training data, so that new patients, scanners, and versions need new comparisons. In four of the ten decisions of the series, the missing piece was a measurement.

- **Copy, solver, and wire.** In 125 narrowings, a copy agreed with its solver with a correlation of 0.9994 and was right in 83% compared with the wire. “Never significant” would have been right in 70% (§1).
- **What changes at the limit.** If the ratios scatter by 0.10 around 0.85, which is our assumption, the copying error moves 1.1% of the vessels across 0.80, or about 2% with the correlation of a later registry, and an offset of 0.02 about 7% (§1).
- **An upper bound.** If two programs give different classes in 1% of the vessels, their shares of right classes differ by at most 1 point. This needs no wire, and it says nothing about how good either program is. The share of recognised narrowings can change by more (§1).
- **Clearances.** In the American summaries of 2014 and 2022, the accuracy rests on 254 and 244 patients with the wire. The learned program was admitted as equivalent to a program with a solver. The summary reports no direct comparison of the two (§2).
- **Trials.** The ratio from X-ray films was better than the eye in China and worse than the wire in Europe, with different patients. A learned ratio from CT led to fewer examinations without consequence, partly through more treatments, and not to clearly fewer serious events. After one procedure, a learned program for ablation had reduced atrial fibrillation and not the total of fast rhythms of the atria (§3).
- **Versions.** Two programs that are both right in 87% of the vessels can disagree in up to 26%. A plan for changes can be approved in advance and should compare each version with the original one, so that small losses do not add up (§4).
- **The series.** In four decisions, the quantity that decides the answer was not measured in the patient: the maximal flow or the resistance in Lectures 1 and 4, the filling pressure in Lecture 3, and the lowest pressure in Lecture 7. Networks with equations were mostly compared with simulations, and with a clinical measurement in patients mainly for the coronary ratio (§5).
- **A strong test** has a reference in patients, enough patients, some of them from elsewhere, a simple rival, the decision with both kinds of error, and a criterion that a program without information fails (§6).

The hospital can now decide in steps. It first reads for which use and which version the copy was admitted, and with what it was compared. It then runs both programs on its own scans and counts the changed classes in each direction and the scans without a result. If only about 1 to 2% of the vessels change, in both directions and close to 0.80, the copy may take the place of the solver. The gain is three minutes, and whether these matter depends on the rest of the examination. If clearly more vessels change, or if nearly all of many changes point in one direction, the hospital keeps the solver until the wire has shown which program is right in these vessels. It repeats the test after each new version and each new scanner. A shift of both programs together would remain unseen. The larger question, whether the assumed flow is right for its patients, is untouched by the choice. This is an illustration and not advice for a real hospital.

### The question of the series

Lecture 1 asked what a learned model adds to a decision about a patient’s heart and vessels, compared with what one would know without it. The answer of the ten lectures has three parts.

Where a solver exists and is trusted, a learned model can give nearly the same answer sooner. Where the answer depends on a quantity that was not measured, it gives an answer too, and this answer rests on an assumption or on other people. Where it uses information that no equation contains, it can add something new, and only measurements in patients can show how much.

Readers who have come this far can take a paper on such a model and do the following: fill in the five lines of Lecture 1, find the assumption that decides the result, name the level of the comparison, calculate what the simplest rival would have reached if the paper gives the numbers for it, and say which study should come next. None of these steps requires training a network. They show what a result supports and what it leaves open. To apply it to a single patient, one also needs the difference to expect in one person, the consequences of both kinds of error, and a group that resembles this patient (see Lecture 1 §5 and Lecture 1 §7).

**To remember.** For each new result ask three questions. What was measured in this patient, what came from elsewhere, and what would one have decided without the model?

## 8. Open questions

- **How frequently does a learned copy change a decision in practice?** The published studies give correlations and shares of right classes. The number of patients with another class, and its direction, could be reported for every copy, and it needs no catheter.
- **How should a learned copy of a solver be examined for a clearance?** The American guidance of 2023 covers models built on physics, and a draft of January 2025 covers devices with artificial intelligence. In the parts that we hold in December 2026, the mixed case is not treated. A comparison with the solver on many scans and with the wire on some would use the strengths of both.
- **Is there a benefit for patients from the learned part itself?** The trials that we hold tested strategies in which several things changed at once. Where the learned part changes many decisions, a trial with and without this part would be possible, as for the targets of an ablation.
- **How large may a difference between two versions be?** A limit for a program that measures deposits in the vessel wall says nothing about how many patients receive another advice. For the pressure ratio we found no published rule.
- **Which measurement brings the most?** For several decisions of §5 one can calculate how much a measured flow, pressure, or stiffness would narrow the answer. Such calculations could decide which study is done first. In the papers that we hold, we found hardly any.
- **How long does a test remain valid?** Scanners, treatments, and patients change. Regular repetition of the comparison is easy for a copy, whose solver is still available, and hard for a network that learned from measurements.

## 9. Check yourself

**Explain**

1.  A learned copy has a correlation of 0.9994 with its solver. Why can it still give another advice in 7% of the vessels?
2.  One trial finds a program better than usual care, another finds the same program worse than a measurement in the artery. Explain how both can be right.

**Estimate**

3.  In a hospital, 6% of all vessels lie in each step of 0.01 of the ratio near 0.80. A copy has no offset and a copying error with an average size of 0.008. In how many of 1,000 vessels does the class change? In how many does it change with an offset of 0.01 and no other error?
4.  Two programs run on the same 1,000 vessels and give another class in 40 of them. The present program is right in 80% of the vessels compared with the wire. Between which values must the share of the new program lie?
5.  A program recognises 60% of the ill people and clears 45% of the others. What do you conclude?

**Diagnose**

6.  A company writes: “Version 3 was tested on the same patients as version 2 and passed the same targets. Customers will notice no difference.” What is missing?
7.  A press release says: “With our learned program, needless catheter examinations fell by a third.” The other group received the usual care. Name two numbers that you ask for, with your reasons.
8.  A paper reports that a network for the pressure in an artery has a mean absolute error of 7 mmHg in patients whose pressures scatter by 8 mmHg around their mean. The authors call this accurate. What do you calculate?

**Decide**

9.  A hospital has the money for one of two projects: a test of a new copy against its solver on 5,000 stored scans, or a test against the wire in 100 patients. It wants to know whether it may replace the solver. Which do you recommend? Would your answer change if the hospital wanted to know whether the computed ratio is good enough to spare patients the wire?
10. You may add one demand to the permission for a program whose versions change every year. Which one do you choose?

**Research**

11. Choose one row of the second table in §5 and design the next study. State the decision, the missing quantity, the simple rival, the patients, the main result, and the empty program that your criterion excludes.

Answers

1.  The correlation ignores a number that is added to all values. If the copy is 0.02 too high everywhere, the points still lie close to a straight line, and the vessels between 0.78 and 0.80 receive another class. With the spread assumed in §1, these are about 7%.
2.  The two trials answer different questions. If the program lies between usual care and the measurement in quality, it wins against the first and loses against the second. The patients and the treatments of the two trials can differ as well.
3.  The share is the density multiplied by the average size of the error: 6% × 0.8 = 4.8%, so 48 of 1,000 vessels, in both directions. The offset of 0.01 moves 6%, so 60 vessels, all in the same direction.
4.  The classes differ in 4% of the vessels, so the shares of right classes differ by at most 4 points. The new program is right in 76 to 84%. Only the wire in the 40 vessels can say more.
5.  The sum is 105%. A program that does not look at the patient reaches 100% on average. The 5 points can be chance, so the number of patients is needed. Even if they are real, the program hardly helps with a decision.
6.  The number of patients who receive another answer with version 3, and in which direction. Two versions can pass the same targets and be wrong in different patients. The repeated use of the same patients is a second weakness if they also served to choose between variants of version 3.
7.  The number of serious events and of later unplanned treatments, because a program that refers nobody also lowers the needless examinations. Narrowings that were missed can be counted only if patients without a referral were examined as well. And the number of treatments, because an examination may count as useful only since a treatment followed. The numbers of patients behind “a third”, with their interval, are a good answer too.
8.  The rival is the mean pressure for everybody. If the pressures follow a bell curve, its mean error is about 0.8 × 8 = 6.4 mmHg, which is smaller than 7. This number alone does not show that the network uses information about the patient. A network with a constant offset could still order the patients correctly. It would help to see whether it recognises who has a high and who a low pressure.
9.  For the replacement, the 5,000 scans. The share of changed classes limits the possible loss of accuracy, and the scans are there. If many classes change, the wire is needed in these vessels. For the second question the 100 patients are necessary, because a comparison of two computations says nothing about the wire. They have to include patients with a computed ratio above 0.80, since these are the ones who would be spared the wire, also some near the limit. The interval of the result will be wide: with 80 of 100 right, it reaches from about 71 to 87%.
10. One good choice: for each version, the manufacturer reports in how many patients of a fixed collection that it does not use for training the advice differs from that of the original version, separately for both directions. This detects shifts and slow drift between the versions. It does not detect a change of the patients or scanners, because the collection stays the same, nor does it show which version is right, and it has to be supplemented by measurements. Other choices can be defended, if they say what a failure would look like.
11. A possible design for the filling pressure of the heart (see Lecture 3). Decision: catheter or not. Missing quantity: the filling pressure. Program under test: a network trained on catheter measurements in other patients, because the images alone do not contain the pressure. Patients: people who receive a catheter for another reason, from at least two hospitals, with an ultrasound or MRI examination on the same day. Rival: the indirect signs from ultrasound, judged by the usual rules. Main result: the shares of patients with raised pressure who are recognised, and of the others who are cleared, for both methods in the same patients. Empty program: the average pressure for everybody, which has a moderate mean error and reaches a sum of exactly 100% with this criterion. To be fixed in advance: the limit for a raised pressure, the version of the program, and the treatment of images without a result.

## 10. Limits of the evidence

**In short.** The main calculation rests on an assumed spread of the ratios and on one published copying error. The regulatory part uses American summaries of a single kind of program. The tables of trials and of the series contain what the ten lectures hold, and they are no systematic review. The levels in the second table of §5 were assigned by us.

- **The main calculation.** The bell curve with mean 0.85 and standard deviation 0.10 is an assumption. With a spread of 0.08 to 0.15, the copying error moves 0.7 to 1.4% of the vessels and the offset 4.5 to 9.3%. The offset of 0.02 was chosen and not observed. We assume that the copying error does not depend on the ratio. The abstract does not show it. If the whole published scatter came from the third of the vessels between 0.75 and 0.85, the copying error would move 1.9% instead of 1.1%. With the correlation of the registry, it is 2.2%.
- **Abstracts and news pages.** The study of 2016, the later registry, TARGET, both FAVOR III trials, and the studies of Xie et al. and Jara et al. were read as abstracts. For ALL-RISE and PIONEER IV we hold news pages of the American College of Cardiology, and for CUVIA-PRR a press release.
- **One kind of program.** The documents in §2 concern the coronary pressure ratio only. For other programs of this series, such as the one for faster heart scans, we had not looked for clearances by December 2026. A clearance or its absence is therefore not reported for them.
- **American documents.** We hold public summaries, which are shorter than the applications. That a summary does not mention something does not mean that the authority did not see it. European certificates have no comparable public summary among our sources.
- **State of the rules.** The guidance is that of November 2023, and the latest clearance that we describe is of July 2025. For the draft of 7 January 2025 on devices with artificial intelligence and for the final guidance of 4 December 2024 on change control plans, we hold only the official notices with an abstract (FDA, notice of 7 January 2025) (FDA, notice of 4 December 2024). Whether the draft has become final since then, we do not know. The rules can have changed.
- **Numbers of patients.** The divisions into 80 and 174 and into 103 and 141 patients are calculated from the published shares.
- **Interests.** The studies behind the clearances were presented by the manufacturers. The trial TAILORED-AF was paid for by the manufacturer of the program [Deisenhofer et al. 2025 (TAILORED-AF), Trial design]. Lecture 4 §10 names the interests in the coronary studies.

**To remember.** The clearances and trials in this lecture are a state of the end of 2026. The bound of §1 and the empty programs of §6 are arithmetic and stay valid.

Table of evidence

| Result                                        | Source                                           | Kind of evidence                                                                                           | Cases and check                                                                  |
|:----------------------------------------------|:-------------------------------------------------|:-----------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------|
| Copy against solver and wire                  | Itu et al. 2016, abstract                        | test by the maker, in patients with the wire                                                               | 87 patients, 125 narrowings, trained on artificial arteries                      |
| Vessels that change sides                     | ours                                             | calculation with an assumed bell curve                                                                     | no patients                                                                      |
| Upper bound for the change in accuracy        | ours                                             | arithmetic                                                                                                 | holds for all programs with two classes                                          |
| Copy against solver, repeated                 | Coenen et al. 2018, abstract                     | registry of five centres, four authors from the maker                                                      | 351 patients, 525 vessels                                                        |
| Two programs on the same scans                | Li et al. 2024                                   | one hospital, without the wire                                                                             | 72 patients, 216 vessels                                                         |
| First clearance                               | FDA, De Novo DEN130045, 2014                     | decision with a summary, prospective study against the wire                                                | 254 patients, 484 vessels                                                        |
| Second version                                | FDA, K152733, 2016                               | summary, the same study calculated again                                                                   | per patient 235 by our count, number of vessels not stated                       |
| Learned program                               | FDA, K213657, 2022                               | summary, eight hospitals, against the wire, criteria fixed in advance, time of the examinations not stated | 244 patients, 311 vessels. What the networks learned from: not stated            |
| Version 4.0 with a plan for changes           | FDA, K250902, 2025                               | summary, deposits against markings of physicians                                                           | 100 patients, 583 deposits, 67 institutions                                      |
| Trials                                        | see Lecture 4 §4, Lecture 2 §7, and Lecture 7 §2 | randomised, except the planned Fontan operations                                                           | 304 to 3,825 patients in the randomised ones of the table, 396 Fontan operations |
| Risk of heart failure and atrial fibrillation | CARDIAC-FM 2026, preprint                        | authors’ own test, learned without equations, people divided, two outside groups                           | trained on about 34,600 of 57,609 examinations                                   |
| The ten decisions                             | Lectures 1 to 9                                  | see the tables of evidence there                                                                           |                                                                                  |

**To remember.** The rows with patients show how accurate programs were. The rows with our own calculations show what such an accuracy means for a decision.

## Further reading

- The decision of the FDA of 2014 on the first program for the pressure ratio from CT: a document that names benefits, risks, missing patients, and conditions (FDA De Novo DEN130045 (FFRCT v1.4)).
- The summary of the learned program of 2022, best read beside the first, to see what a summary may leave out (FDA 510(k) K213657 (DEEPVESSEL FFR, 2022)).
- The common principles for change control plans of the authorities of the United States, Canada, and the United Kingdom (Predetermined Change Control Plans: Guiding Principles).
- A review of such plans, with the example of a cleared program for ultrasound in pregnancy (Carvalho et al. 2025).
- Lwele and Chikweto (2026): a review of digital twins of the heart and vessels, with a chapter on verification, validation, and uncertainty (Lwele and Chikweto 2026).
- cm10 in the series on computational cardiovascular modelling: how a classical model is verified, validated, and judged for a decision.
- t8 in the series on thrombosis: the credibility of a model for a stated use, with a checklist applied to one study.
- fm4 §7 in the series on foundation models: what one pretrained model can do for a new patient, and how a wrong result is noticed.
- Background module M8 §2, §3, and §5 for agreement, the shares of recognised and cleared patients, and the division of the data.

## References

- American College of Cardiology 2026 (ALL-RISE news page). ALL-RISE: AI-Supported Coronary Flow Assessment Performs Similarly to Gold-Standard Wire-Based Testing. https://www.acc.org/Latest-in-Cardiology/Articles/2026/03/25/21/27/sun-830am-allrise-acc-2026
- American College of Cardiology 2026 (PIONEER IV news page). PIONEER IV: Angiography-Derived FFR vs. Usual Care in Patients Undergoing PCI. https://www.acc.org/Latest-in-Cardiology/Articles/2026/11/02/22/45/tues-145pm-pioneer-tct-2026
- Andersen et al. 2024 (FAVOR III Europe, abstract). Quantitative flow ratio versus fractional flow reserve for coronary revascularisation guidance (FAVOR III Europe): a multicentre, randomised, non-inferiority trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/39488224?resultType=core&format=json
- Benli et al. 2026. Outcomes of a Physiology-driven Extracardiac Fontan Strategy Incorporating Computational Fluid Dynamics: A Multicentre Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC13253576/
- Carvalho et al. 2025. Predetermined Change Control Plans: Guiding Principles for Advancing Safe, Effective, and High-Quality AI-ML Technologies. https://pmc.ncbi.nlm.nih.gov/articles/PMC12577744/
- Coenen et al. 2018 (abstract). Diagnostic Accuracy of a Machine-Learning Approach to Coronary Computed Tomographic Angiography-Based Fractional Flow Reserve: Result From the MACHINE Consortium. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/29914866?resultType=core&format=json
- Credibility of Computational Models Program: Medical Devices. Credibility of Computational Models Program: Medical Devices Research. https://www.fda.gov/medical-devices/medical-device-regulatory-science-research-programs-conducted-osel/credibility-computational-models-program-research-computational-models-and-simulation-associated
- Curzen et al. 2021 (FORECAST). Fractional flow reserve derived from computed tomography coronary angiography in the assessment and management of stable chest pain: the FORECAST randomized trial. https://pmc.ncbi.nlm.nih.gov/articles/PMC8648068/
- Deisenhofer et al. 2025 (TAILORED-AF). Artificial intelligence for individualized treatment of persistent atrial fibrillation: a randomized controlled trial. https://pmc.ncbi.nlm.nih.gov/articles/PMC12003177/
- Douglas et al. 2023 (PRECISE). Comparison of an Initial Risk-Based Testing Strategy vs Usual Testing in Stable Symptomatic Patients With Suspected Coronary Artery Disease. https://pmc.ncbi.nlm.nih.gov/articles/PMC10448364/
- European Society of Cardiology 2025 (CUVIA-PRR press release). Digital twin technology helps reduce the recurrence of atrial arrhythmias after catheter ablation for persistent atrial fibrillation. https://www.escardio.org/news/press/press-releases/Digital-twin-technology-helps-reduce-the-recurrence-of-atrial-arrhythmias-after-catheter-ablation-for-persistent-atrial-fibrillation/
- FDA 510(k) K152733 (FFRCT v2.0, 2016). Dear Windi Hary:. https://www.accessdata.fda.gov/cdrh_docs/pdf15/K152733.pdf
- FDA 510(k) K213657 (DEEPVESSEL FFR, 2022). DEPARTMENT OF HEALTH AND HUMAN SERVICES Food and Drug Administration. https://www.accessdata.fda.gov/cdrh_docs/pdf21/K213657.pdf
- FDA 510(k) K250902 (Heartflow Analysis, 2025). DEPARTMENT OF HEALTH AND HUMAN SERVICES. https://www.accessdata.fda.gov/cdrh_docs/pdf25/K250902.pdf
- FDA De Novo database entry DEN130045. Device Classification Under Section 513(f)(2)(De Novo). https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/denovo.cfm?ID=DEN130045
- FDA De Novo DEN130045 (FFRCT v1.4). DE NOVO CLASSIFICATION REQUEST FOR FFRCT V. 1.4. https://www.accessdata.fda.gov/cdrh_docs/reviews/den130045.Pdf
- FDA, credibility of computational modelling. Assessing the Credibility of Computational Modeling and Simulation. https://www.fda.gov/regulatory-information/search-fda-guidance-documents/assessing-credibility-computational-modeling-and-simulation-medical-device-submissions
- FDA, notice of 4 December 2024. Marketing Submission Recommendations for a Predetermined Change Control Plan for Artificial Intelligence-Enabled Device Software Functions; Guidance; Availability (Federal Register). https://www.federalregister.gov/api/v1/documents/2024-28361.json
- FDA, notice of 7 January 2025. Artificial Intelligence-Enabled Device Software Functions: Lifecycle Management and Marketing Submission Recommendations; Draft Guidance; Availability (Federal Register). https://www.federalregister.gov/api/v1/documents/2024-31543.json
- Holste et al. 2023. Severe aortic stenosis detection by deep learning applied to echocardiography. https://pmc.ncbi.nlm.nih.gov/articles/PMC11004929/
- Hongyo et al. 2026. Evaluation of Alysis-001 cuffless blood pressure estimation algorithm against the European Society of Hypertension awake/asleep test criteria in hypertensive patients. https://pmc.ncbi.nlm.nih.gov/articles/PMC13736482/
- Itu et al. 2016 (abstract). A machine-learning approach for computation of fractional flow reserve from coronary computed tomography. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/27079692?resultType=core&format=json
- Jara et al. 2025 (ISMRM abstract). Prediction of peak-to-peak pressure gradient in patients with aortic coarctation using PINNs from Magnetic Resonance Images. https://archive.ismrm.org/2025/3667.html
- Li et al. 2024. CT coronary fractional flow reserve based on artificial intelligence using different software: a repeatability study. https://pmc.ncbi.nlm.nih.gov/articles/PMC11515450/
- Li et al. 2026 (CARDIAC-FM, preprint). CARDIAC-FM: A Multimodal Foundation Model for Cardiovascular Risk Prediction Using ECG and Cardiac MRI. https://www.medrxiv.org/content/10.64898/2026.03.16.26348526v1.full-text
- Lian and Zhang 2025. The diagnostic performance of machine learning-based FFRCT for coronary artery disease: A meta-analysis. https://pmc.ncbi.nlm.nih.gov/articles/PMC12596863/
- Lwele and Chikweto 2026. Cardiovascular Digital Twins from Physics Based to Data Driven Approaches. https://arxiv.org/abs/2608.02135
- Predetermined Change Control Plans: Guiding Principles. Predetermined Change Control Plans: Guiding Principles. https://www.fda.gov/medical-devices/artificial-intelligence-enabled-medical-devices/predetermined-change-control-plans-machine-learning-enabled-medical-devices-guiding-principles
- Qiu et al. 2026. Clinical Validation of Photoplethysmography‐Based Finger Cuffless Blood Pressure Monitoring Following European Society of Hypertension Recommendations. https://pmc.ncbi.nlm.nih.gov/articles/PMC13889062/
- Xie et al. 2025 (abstract). Bi-variational physics-informed operator network for fractional flow reserve curve assessment from coronary angiography. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/40245779?resultType=core&format=json
- Xu et al. 2021 (FAVOR III China, abstract). Angiographic quantitative flow ratio-guided coronary intervention (FAVOR III China): a multicentre, randomised, sham-controlled trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/34742368?resultType=core&format=json
- Yang et al. 2023 (TARGET, abstract). On-Site Computed Tomography-Derived Fractional Flow Reserve to Guide Management of Patients With Stable Coronary Artery Disease: The TARGET Randomized Trial. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/36870065?resultType=core&format=json
