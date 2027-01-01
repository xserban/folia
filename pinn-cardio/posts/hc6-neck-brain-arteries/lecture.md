# Arteries of the neck and brain

Source: https://xserban.github.io/folia/pinn-cardio/posts/hc6-neck-brain-arteries/ · Version 0.12 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Etminan et al. 2022 (ESO guideline), Abstract], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture asks what models of flow and shape add to three decisions about arteries of the neck and brain. It follows a made-up patient with an aneurysm found by chance, compares learned models with the place of the aneurysm alone, and calculates how a narrowing after a bleed changes the velocity of the blood. It helps to have read Lecture 1, which introduces the levels of evidence. Other medical knowledge is not needed. Nothing in the lecture is medical advice.*

## Introduction

An intracranial aneurysm is a bulge in the wall of an artery of the brain. About 3% of the population [Etminan et al. 2022 (ESO guideline), Abstract] have one, mostly without knowing it. Many are found by chance, in a scan made for a headache or for dizziness [Etminan et al. 2022 (ESO guideline), Introduction]. Most never bleed. If one does, up to 35% to 45% of the patients die, and about 30% survive with severe damage [Etminan et al. 2022 (ESO guideline), Introduction]. The aneurysm can be closed before it bleeds, and this treatment can itself cause a stroke.

The decision therefore needs an estimate of a future event. Today it comes from a few simple facts, such as the size and the place of the aneurysm. Simulations and networks promise more, namely the friction of the blood on the wall, or a detailed description of the shape. This lecture asks whether these add anything to the simple facts. It then turns to two other arteries. In the neck, a network learned the flow from measurements in 234 people. In the brain, arteries can narrow in the days after a bleed, and an elementary law of flow is enough to check what the published numbers mean.

**Running example.** A woman of 55 has an MRI scan because of headaches. It shows an aneurysm of 5 mm on the middle cerebral artery, a large artery at the side of the brain. The aneurysm has not bled, and the headaches have another cause. Should it be closed, or should it be observed with further scans? **The patient is made up,** and nothing in this lecture is advice for the treatment of a real patient.

| Line              | For this patient                                                                                       |
|:------------------|:-------------------------------------------------------------------------------------------------------|
| **Decision**      | Close the aneurysm, or observe it with repeated scans                                                  |
| **Measured**      | The shape, size, and place of the aneurysm, on the scan. Her age, blood pressure, and history          |
| **Assumed**       | The flow in the artery, taken from other people. The strength of the wall is not known at all          |
| **Computed**      | The wall shear stress by a solver or a learned copy, or a probability by a network that sees the shape |
| **Compared with** | Aneurysms of other patients that had already bled, and hardly ever with aneurysms that bled later      |

The last line contains the main difficulty of the first four sections. Almost all learned models of rupture were trained and tested to tell aneurysms that *have* bled from others that have not. The patient’s question is a different one.

**Outline.** §1 describes the decision, the score that doctors use, and the difference between a past and a future rupture. §2 shows how far 26 teams differed when they calculated the wall shear stress in the same aneurysms. §3 asks what a network learns from such calculations, and §4 what the shape alone can tell, compared with the place alone. §5 treats the network for the artery of the neck, which was trained on measurements and not on simulations. §6 follows a second patient after a bleed and contains the main calculation. Three subjects are treated elsewhere in the series on physics-informed networks and foundation models: how flow is obtained from a dye (pn1 §3), after how many cases a network repays its training (pn6 §5), and pretraining for aneurysms (fm1 §7).

**To remember.** For every model that promises a risk of rupture, ask first whether the aneurysms in its data had bled before or after the image was taken.

## 1. The decision about an aneurysm

**In short.** Doctors compare the risk of a rupture in the coming years with the risk of the treatment. Both are small for most patients, and according to a guideline of 2022 no completed trial compares closing with observing. A simple score from six facts estimates the first risk. Most learned models answer another question, namely which aneurysms in a collection had already bled.

### Two risks of different kinds

A guideline of the European Stroke Organisation of 2022 suggests closing an aneurysm if the estimated risk of a rupture within five years is higher than the risk of the treatment [Etminan et al. 2022 (ESO guideline), Abstract]. It rates the evidence for all its recommendations as very low [Etminan et al. 2022 (ESO guideline), Abstract], because no randomised trial of closing against observing has been completed [Etminan et al. 2022 (ESO guideline), Analysis of current evidence]. One such trial stopped after 80 of 2,000 planned patients [Etminan et al. 2022 (ESO guideline), Analysis of current evidence].

The guideline gives an idea of the numbers. For most aneurysms that are found, the risk of a rupture within five years is not higher than 1% or 2% [Etminan et al. 2022 (ESO guideline), Table 6]. The risk of a poor outcome because of a complication of the treatment is about 2% to 4% [Etminan et al. 2022 (ESO guideline), Table 6]. At first sight, this speaks for observing.

The two numbers are of different kinds, as the guideline itself says. The risk of the treatment is taken once. The risk of a rupture belongs to a period [Etminan et al. 2022 (ESO guideline), Table 6] and goes on after five years. For the patient of our example, we assume a risk of 1.5% within five years, which fits this statement. If it stayed constant, it would add up to about 7% in 25 years. Whether it stays constant is not known. A 55-year-old and an 85-year-old with the same aneurysm can therefore reasonably be advised differently. An aneurysm that is seen to grow by 1 mm or more is a different case, with a risk of a rupture of about 4% within one year [Etminan et al. 2022 (ESO guideline), Additional information]. The guideline names life expectancy [Etminan et al. 2022 (ESO guideline), Table 6] among the points to be weighed, and leaves the final decision to a team of specialists together with the patient.

> **Calculation.** A constant risk over a longer time: 1.5% in 5 years, five such periods in 25 years; Without a rupture: 0.985 × 0.985 × 0.985 × 0.985 × 0.985 = 0.927; Rupture: 1 − 0.927 = 7%

### The score as the rival

The best-known estimate is the PHASES score. Greving et al. derived it from 8,382 participants of six studies in which patients were followed over time [Greving et al. 2014 (PHASES, abstract), ¶4]. Of these, 230 had a rupture [Greving et al. 2014 (PHASES, abstract), ¶4] while they were followed, for about three and a half years on average. The authors give a risk of 3.4% within five years [Greving et al. 2014 (PHASES, abstract), ¶4]. This is an average over these studies and not the risk of our patient. The score uses six facts: age, high blood pressure, an earlier bleed, the size and the place of the aneurysm, and the region of the world [Greving et al. 2014 (PHASES, abstract), ¶4]. We hold only the abstract of this paper.

> **Calculation.** Average time of observation: 29,166 person-years ÷ 8,382 persons = 3.5 years

The estimates reach from 0.25% to more than 15% [Greving et al. 2014 (PHASES, abstract), ¶4], for North America and for Europe without Finland, so six facts already separate patients strongly. The score also has known gaps. It leaves out the shape of the aneurysm, smoking, and aneurysms in the family [Etminan et al. 2022 (ESO guideline), Introduction]. In a Japanese study of 5,720 patients, aneurysms with an irregular bulge on their wall ruptured about 1.6 times as frequently [Etminan et al. 2022 (ESO guideline), Analysis of current evidence] (interval 1.08 to 2.48). The patients behind the score were moreover those who had not been treated [Etminan et al. 2022 (ESO guideline), Introduction], for example because their doctors thought the aneurysm harmless.

The shape is thus a reasonable place to look for something better, and the Japanese result comes from patients who were followed. A learned model has to show that it adds to what the six facts already say.

### Past and future ruptures

An image of an aneurysm that has bled was made after the bleed. Collections of such images are easy to obtain, since every hospital with an emergency department has them. A model can be trained to tell the ruptured aneurysms from the unruptured ones. The result is a statement about the *state* of the aneurysm on the day of the scan. In a review of twelve studies of networks for aneurysms, five of the seven clinical ones [Arend et al. 2026, 3.4. Geometric Encoding for Clinical Endpoints] were of this kind. One of the two others predicted growth on later scans (§4).

Such a number cannot simply be read as a prediction, for four reasons.

- **The rupture may have changed the shape.** Xiang et al. wrote in 2011 that no study had examined this [Xiang et al. 2011, Limitations of This Study], and saw in it a possible source of error. Cao et al. cite studies in which the shape did not change considerably [Cao et al. 2024, ¶46]. The question is open.
- **The two groups come to the hospital in different ways.** Patients with a bleed arrive as emergencies. The unruptured aneurysms in a collection were often examined because a treatment was considered. Cao et al. say of their own collections that these aneurysms are more likely to qualify for a treatment [Cao et al. 2024, ¶44] and may therefore be larger and more irregular than usual. This can make the task harder than in practice. Other differences between the groups can make it easier, as §4 shows.
- **Some aneurysms could never have been observed.** An aneurysm that ruptures soon after it has formed appears only in the ruptured group. The aneurysm of our patient was found before any rupture, and it may be of another kind.
- **The mixture is artificial.** In the collections of §4, between 27% and 55% of the aneurysms had bled. Among patients like the one in our example, one or two of a hundred will bleed within five years.

A small calculation shows how strongly the first reason alone can act. The area under the curve (AUC) is the probability that a model ranks a randomly chosen ruptured aneurysm above a randomly chosen unruptured one. Guessing gives 0.5. Suppose that some measure of irregularity has the same distribution in all aneurysms, so that it says nothing about the future. If a rupture then raises it by one standard deviation, the measure reaches an AUC of 0.76 for the state. This is an illustration, and no paper that we hold gives the size of such a change. It shows that a good AUC for the state is compatible with no knowledge of the future.

> **Calculation.** An AUC created by the rupture itself: Before the rupture both groups have the same bell curve, afterwards the ruptured group is higher by one standard deviation; The difference of two random values has a standard deviation of √2 = 1.41; Probability that the ruptured one is higher: area under the bell curve up to 1 ÷ 1.41 = 0.71, which is 0.76

**For the patient.** A score from six facts gives an estimate of her risk that rests on people who were followed. If a program offers a value from her images, she and her doctors should ask whether the value was ever compared with ruptures that happened later.

**To remember.** A model that recognises aneurysms that have bled has not been shown to predict which aneurysm will bleed. Growth or rupture during later observation is the comparison that counts for the decision.

## 2. The spread between simulation teams

**In short.** The wall shear stress in an aneurysm is calculated, and the result depends on who calculates it. When 26 teams received the same images of five aneurysms, the middle half of their results for the mean wall shear stress reached from 2.2 to 6.3 Pa. Division by the stress in the neighbouring artery reduced the spread considerably. A network trained on the results of one team learns that team’s choices as well.

Wall shear stress $\tau_w$ is the force with which the flowing blood pulls along the wall, divided by the area, in pascals (Pa). The cells that line the vessel react to it. This is why it is studied as a possible cause of growth and rupture. Which value is dangerous is disputed. Large studies looking back have connected rupture both with low and with high wall shear stress [Valen-Sendstad et al. 2018, Introduction]. The equations and the quantities derived from the stress are explained in the series on cardiovascular modelling (cm5 §2).

It is not measured in patients. MRI can record the flow, but in an aneurysm it is, according to the review, too coarse to decide between simulations that disagree [Arend et al. 2026, 1. Introduction]. The simulation is therefore the reference itself, and we have to ask how firm it is.

### Twenty-six teams and five aneurysms

Valen-Sendstad et al. organised a test in 2015. The teams received only the image volumes [Valen-Sendstad et al. 2018, Challenge Study Design] of five patients, each with an aneurysm of the middle cerebral artery. They were free in the tracing of the vessel, the solver, the flow, and the properties of the blood [Valen-Sendstad et al. 2018, Challenge Study Design], as in a normal project. Twenty-six teams [Valen-Sendstad et al. 2018, Response to the Challenge] sent results, two of them from two tracings, which gave 28 sets of data.

| Quantity, mean of the five aneurysms          | Middle value | Middle half of the results                                                  | Upper end divided by lower end |
|:----------------------------------------------|:-------------|:----------------------------------------------------------------------------|:-------------------------------|
| Wall shear stress in the aneurysm             | 4.57 Pa      | 2.24 to 6.31 Pa [Valen-Sendstad et al. 2018, Wall Shear Stress Variability] | 2.8                            |
| The same, divided by the stress in the artery | 0.561        | 0.405 to 0.583 [Valen-Sendstad et al. 2018, Wall Shear Stress Variability]  | 1.4                            |

These rows contain 27 of the 28 sets. A quarter of the results lay below each range and a quarter above it. The spread did not come from beginners. The teams with much experience agreed no better than the others [Valen-Sendstad et al. 2018, Summary of Key Findings]. One team that traced the vessels twice obtained mean stresses that differed by 42% [Valen-Sendstad et al. 2018, Intra-team Variability]. The flows of its two versions were on average only 8% apart [Valen-Sendstad et al. 2018, Intra-team Variability], but in one aneurysm as much as 38% [Valen-Sendstad et al. 2018, Intra-team Variability]. The ratio in the second row reduced the difference from 42% to 4% [Valen-Sendstad et al. 2018, Intra-team Variability]. For the other team with two tracings, the mean stresses hardly differed [Valen-Sendstad et al. 2018, Intra-team Variability].

> **Calculation.** The spread as a factor: Wall shear stress: 6.31 ÷ 2.24 = 2.8; Divided by the stress in the artery: 0.583 ÷ 0.405 = 1.4

### What a ratio removes, and what it does not

A part of the spread has a simple cause. At a given shape, more flow means more friction, and the flow was not given. The authors note that the stress in the aneurysm should be proportional to the flow [Valen-Sendstad et al. 2018, Summary of Key Findings]. The flow assumed by the teams varied by 23% [Valen-Sendstad et al. 2018, Summary of Key Findings]. This means that the middle half of the values reached from about 23% below its centre to 23% above it, a factor of 1.6 from end to end. For the stress the same measure is 48% [Valen-Sendstad et al. 2018, Summary of Key Findings], which is the factor of 2.8. The flow therefore explains a part of the spread and not all of it.

> **Calculation.** The spread of the flow as a factor: Flow, 23% around the centre: 1.23 ÷ 0.77 = 1.6; Stress, 48% around the centre: 1.48 ÷ 0.52 = 2.8

Division by the stress in the artery removes everything that changes both stresses by about the same factor. A wrong flow does this, and so does a part of the errors in tracing, as the team with the 42% shows. Reporting this ratio is therefore useful advice for every team. The order of the aneurysms was also more stable than the values. Nearly all teams [Valen-Sendstad et al. 2018, Wall Shear Stress Variability] found the highest relative stress in the same one. For aneurysms with similar values, the order still differed.

A ratio does not cure everything. The middle half excludes the extremes. If the upper and the lower tenth are left out instead, the spread of the relative stress is 63% and no longer 18% [Valen-Sendstad et al. 2018, Looking Beyond IQR and CoD]. And agreement is not accuracy. The authors remind the reader that the majority need not be right [Valen-Sendstad et al. 2018, Caveats], since the true flow of these patients is unknown.

**For the patient.** Two laboratories may report 2.5 and 6 Pa for her aneurysm, and both have worked carefully. A fixed limit in pascals would then lead to different advice, depending on the laboratory.

**To remember.** Before comparing a computed wall shear stress with a limit or with another study, ask which flow was assumed and whether the value was divided by the stress in the artery. Without this, values from different teams can differ by a factor of two to three for the same images.

An earlier test with one ruptured aneurysm

An earlier test of 2013 is sometimes quoted as a success. Twenty-six teams received two aneurysms of which one had bled, and all but five teams named the right one [Valen-Sendstad et al. 2018, Introduction]. This is one question answered by many teams, not many questions. If a common belief, for example that low stress is dangerous, happens to fit this pair, most teams are right together. Only one team found the place of the rupture [Valen-Sendstad et al. 2018, Introduction].

**To remember.** If many teams answer one question correctly, count this as one answer. Ask how many different cases were judged.

## 3. Learned wall shear stress

**In short.** Networks can copy flow simulations of aneurysms in less than a minute. In one study, two additional inputs, the inflow and the change of the velocity in time, reduced the error over a longer calculation more than five times. Physical terms in the training reduced it by about another fifth, and only together with these inputs. The error grew on shapes of real patients. A better copy does not make the assumed flow right, and it does not show that the wall shear stress predicts a rupture.

A simulation of one aneurysm solves the equations of flow, named after Navier and Stokes. It takes an hour or more, and much longer with the preparation of the images. A learned copy could give the result while the patient is still in the hospital. Two questions have to be separated. How well does the network copy its solver? And what is the copied value worth?

### The inflow as an input

Lannelongue et al. trained a graph network on simulations of 105 shapes, of which 10 were kept for the test [Lannelongue et al. 2026, Dataset]. Each shape joins the bulge of a real aneurysm to an artificial artery [Lannelongue et al. 2026, Dataset] that is the same in all cases. The network advances the flow in small steps through the heartbeat, and each step starts from the result of the one before. Errors can therefore add up. The study tested two additions separately and together: information about the inflow with the change of the velocity in time, and physical terms in the training (Lannelongue et al. 2026).

| Network                                | Error after one step | Error after 50 steps                                        |
|:---------------------------------------|:---------------------|:------------------------------------------------------------|
| Without additions                      | 1.11 mm/s            | 50.51 mm/s [Lannelongue et al. 2026, Numerical performance] |
| With physical terms                    | 1.06 mm/s            | 55.62 mm/s [Lannelongue et al. 2026, Numerical performance] |
| With the inflow and the change in time | 1.09 mm/s            | 9.22 mm/s [Lannelongue et al. 2026, Numerical performance]  |
| With these inputs and physical terms   | 0.85 mm/s            | 7.58 mm/s [Lannelongue et al. 2026, Numerical performance]  |

After one step the four networks are close to each other. After 50 steps, the two additional inputs have divided the error by 5.5. The physical terms alone did not improve the long calculation [Lannelongue et al. 2026, Numerical performance]. Added to the two inputs, they divided the error by another 1.2.

> **Calculation.** Which addition reduced the error after 50 steps: Inflow and change in time: 50.51 ÷ 9.22 = 5.5; Physical terms alone: 50.51 ÷ 55.62 = 0.9, so the error is larger; Physical terms after the two inputs: 9.22 ÷ 7.58 = 1.2; All together: 50.51 ÷ 7.58 = 6.7

The reason is plain. How fast the blood moves in the next moment depends on how hard the heart pushes, and a network that is not told this cannot know it. In a separate test, the inflow helped even without the change of the velocity in time, whereas the change in time without the inflow did not lead to a usable network [Lannelongue et al. 2026, Numerical performance]. The equations do not supply the missing number. The same pattern appears in other lectures of this series, for example with the resistance of the small vessels in Lecture 4 §5. How errors add up over many steps is shown with another example in pn4 §7.

**To remember.** When a paper credits “physics” with a gain, look for the version that received the same inputs without the physical terms. Only this comparison shows what the equations contributed. A small gain should also return when the training is repeated from other random starts.

### Shapes of patients, and the wall

The error grew when the shape came entirely from patients. In four such vessels, the velocity error after 50 steps was 11%, against 1.6% in the original test [Lannelongue et al. 2026, Discussion]. For the wall shear stress, averaged over the heartbeat, the authors report errors within 10% [Lannelongue et al. 2026, Numerical performance] in the original test, in relation to the largest stress of the case.

A second network, by Garnier et al., was tested on five aneurysms that all belong to a single patient [Garnier et al. 2025, Section 6.1 Shapes, ‘Validation Set’]. In one, the mean wall shear stress was 3.34 Pa and the network was wrong by 1.17 Pa [Garnier et al. 2025, Section 4.2 Risk metric analysis]. In the other four it was 0.29 Pa on average, with a mean error of 0.11 Pa [Garnier et al. 2025, Section 4.2 Risk metric analysis]. Both are more than a third of the value. The introduction of the same paper speaks of predictions within 5% of the simulation [Garnier et al. 2025, Section 1 Introduction]. A difference between two such statements usually comes from the number by which the error is divided, and it is worth a search in the methods. What the pretraining of this network contributed is discussed in fm1 §7.

> **Calculation.** Error in relation to the value: 1.17 ÷ 3.34 = 35%; 0.11 ÷ 0.29 = 38%

These errors must not be set against the spread between teams in §2. The 10% above refer to the largest stress of the case and can be a large part of the mean in the aneurysm. The two also mean different things. The spread between teams stands for what is unknown about the patient, for example the flow, and the network inherits one team’s answer to it. If the assumed flow is 20% too high, solver and network are too high together, by about 20%, however exact the copy is.

### What the speed is worth

The network of Lannelongue et al. calculates a heartbeat in under a minute, where the solver needs about an hour [Lannelongue et al. 2026, Discussion]. The solver is the group’s own finite-element program [Lannelongue et al. 2026, Dataset generation], and the paper does not say on which computers the two times were measured. The speed has to be read together with the error of the network, 1.6% in the original test and 11% on vessels of patients. Both were stated after 50 of the 80 steps of the heartbeat, and we found no value for the end. The authors count 20 simulations [Lannelongue et al. 2026, Discussion] until the training is repaid. This leaves out the simulations used for the training. With the 70 hours [Lannelongue et al. 2026, Discussion] that they state for everything, it is about 70. Tracing the vessel is needed in both cases and does not change this number. It does change how much faster the whole examination becomes. If the tracing takes an hour, the total falls from two hours to one, and not to a minute. The general formula stands in pn6 §5.

> **Calculation.** Cases until the network has repaid its cost: Training only: 20 h ÷ 1 h for each case = 20; With the simulations for the training: 70 h ÷ 1 h = 70; The network’s own time of under one minute is neglected

A network that is trained anew for each patient, with the equations and without solved cases, has no such advantage. For one aneurysm with a steady flow, Moser et al. report that such a training took around 78 hours [Moser et al. 2023, 3.2. Comparison of Training and Inference Runtimes].

Speed is valuable where many calculations are needed for one question, for example to vary the unknown flow of the patient and to report a range. It is also valuable for a study that follows thousands of patients. Neither has been done in the papers discussed here. The review found no study that linked the flow calculated by such a network to a later rupture, to growth, or to stability [Arend et al. 2026, 3.6. Generalization, External Validation and the Transfer Gap], and Lannelongue et al. write that a quantity strongly connected with the risk of rupture has not been found yet [Lannelongue et al. 2026, Discussion]. Flow measured in the patient would remove the largest assumption. A method that calculates it from a dye is described in pn1 §3, so far with simulated data for the aneurysm.

**To remember.** A learned wall shear stress is one team’s simulation, given faster. Ask for its error on complete vessels of patients, and for the range that results if the unknown flow is varied.

A risk score from the computed flow

Garnier et al. also turned their results into a score. Four quantities, among them the highest wall shear stress, receive 0, 1, or 2 points by limits from the literature, and the mean is the score. For five aneurysms it was calculated once with the solver and once with the network.

| Aneurysm | From the solver                               | From the network |
|:---------|:----------------------------------------------|:-----------------|
| 1        | 1.00, moderate [Garnier et al. 2025, Table 1] | 1.25, moderate   |
| 2        | 0.75, low [Garnier et al. 2025, Table 1]      | 1.00, moderate   |
| 3        | 0.50, low                                     | 0.50, low        |
| 4        | 0.75, low                                     | 0.75, low        |
| 5        | 0.75, low [Garnier et al. 2025, Table 1]      | 1.00, moderate   |

The authors conclude that the network agreed with the solver within 0.25 points in all cases [Garnier et al. 2025, Section 5 Conclusion]. With four quantities and whole points, 0.25 is the smallest difference that is possible at all. Two of the five aneurysms moved into another class, both upwards. The score itself has not been compared with any rupture. The authors say that they did not study its validity [Garnier et al. 2025, Section 4.3 Clinical validation and risk stratification] and use it only to compare network and solver.

**To remember.** Compare a deviation with the steps of the scale and with the limits between the classes. A small number can still change the class of two patients in five.

## 4. Shape against size and place

**In short.** Learned descriptions of the shape separate ruptured from unruptured aneurysms well in the hospital where they were trained, and in some tests less well elsewhere. In one study the area under the curve fell from 0.85 to 0.71, and that of a simple model of the shape from 0.82 to 0.67 in the same two collections. By our calculation, the place of the aneurysm alone reaches 0.73 and 0.66 there. A new model should show what it adds to such simple facts.

The shape can be read from the image without assuming a flow. It also influences the flow, so part of what a simulation could tell may already be contained in it.

### Shape and flow in the same patients

Xiang et al. compared the two in 119 aneurysms, of which 38 had bled [Xiang et al. 2011, Methods], with classical simulations and simple statistics. The best measure of the shape was the size ratio, the size of the aneurysm divided by the width of its artery. It reached an AUC of 0.83 [Xiang et al. 2011, Results]. Two quantities of the flow, low wall shear stress and changes of its direction, reached 0.85 [Xiang et al. 2011, Results], and all three together 0.89 [Xiang et al. 2011, Results]. The size in millimetres alone had 0.62 [Xiang et al. 2011, Differences between ruptured and unruptured groups from univariate analyses, ‘Table 2’].

The differences between shape, flow, and both were not statistically significant [Xiang et al. 2011, Multivariate logistic regression on the significant variables]. The numbers therefore allow a gain from the flow and do not show one. The authors also explain why the two are so close: the flow patterns connected with rupture are common in aneurysms of complicated or long shapes [Xiang et al. 2011, Relationship between Morphological and Hemodynamic Parameters]. The models were tested on the same aneurysms from which they had been derived, which makes all three values somewhat too good (Xiang et al. 2011).

### The place as a rival

There is a simpler explanation for part of the success, and the paper mentions it. More than half of the ruptured aneurysms lay on the anterior communicating artery (21 of 38) [Xiang et al. 2011, Limitations of This Study], a short vessel between the two front arteries of the brain. More than half of the unruptured ones lay on the internal carotid artery. The first vessel is thin and the second wide. A size ratio, which divides by the width of the vessel, also says something about the place.

The value of the place alone can be calculated, because the two papers of this section print how many aneurysms lay at each place. A clinical review names both communicating arteries and the arteries at the back [Itani and Aoki 2025, 4. Clinical Evidence from Cohorts] of the brain as places with higher rupture rates. We call an aneurysm at one of these places suspicious and every other one not. The size, the shape, and the flow are ignored. The review refers to large cohort studies, and the rule was not fitted to the aneurysms on which we test it. The review does not name the anterior cerebral artery, which we count among the others (§10).

For comparison, we also rank all six places by the share of ruptured aneurysms in the training data of Cao et al., described below, and apply this ranking unchanged to the two other collections. It is finer, but it was read off from a hospital collection of the same kind as in the test. The rule with two groups is therefore the fairer rival.

**Figure 1.** The place alone comes close to some models of shape and flow. Each point is an area under the curve for telling ruptured from unruptured aneurysms. The filled points belong to the rule with two groups of places, the open coloured ones to the ranking of six places. *Read:* in the training data the learned model is clearly ahead of the place, and in the second collection the distance is small. *Simplified:* the values for the place are our own calculation from the printed tables. The aneurysms had already bled when they were counted, so the figure says nothing about the risk of a future rupture. The error of each value in the two smaller collections is a little less than ± 0.1, so differences of a few hundredths mean nothing.

Figure 1 shows the result. With the two groups, the place reaches an AUC of 0.73 in the training data of Cao et al., 0.66 in the second collection of the same study, and 0.78 in the 119 aneurysms of Xiang et al. With the ranking of six places, the values are 0.78, 0.69, and 0.86.

> **Calculation.** The place alone, with two groups: Suspicious: both communicating arteries and the arteries at the back. Not suspicious: the three other places; With two groups, the AUC is the mean of two shares: the suspicious ones among the ruptured aneurysms, and the others among the unruptured ones; Training data: (93 ÷ 124 + 242 ÷ 340) ÷ 2 = 0.73; Second collection: (48 ÷ 87 + 55 ÷ 72) ÷ 2 = 0.66; Xiang et al.: (31 ÷ 38 + 61 ÷ 81) ÷ 2 = 0.78

> **Calculation.** The place alone: Order, by the share of ruptured aneurysms in the training data: anterior communicating artery 54 of 95, posterior communicating artery 26 of 55, anterior cerebral artery 8 of 22, arteries at the back 13 of 41, middle cerebral artery 13 of 117, internal carotid artery 10 of 134; AUC: share of all pairs of a ruptured and an unruptured aneurysm in which the ruptured one lies at the higher place, with equal places counted as one half; Training data, 124 ruptured and 340 unruptured: 0.78; Second collection, 87 and 72, same order: 0.69; Xiang et al., 38 and 81, same order: 0.86

Both calculations have the weakness that §1 criticises, since they are tested on past ruptures in hospital collections. They show which AUC can be reached for the state without looking at the shape at all, and not how much the place matters for the risk of a patient.

Two similar values side by side also do not tell whether one measure adds to the other. Two measures with 0.66 and 0.71 that are independent of each other, and whose values follow bell curves, would together reach 0.75. If a network with 0.71 had only recognised the place, both together would stay at 0.71. Place and shape are hardly independent, as the size ratio shows, so the 0.75 is an illustration and no estimate for this network. The useful comparison is therefore between a model with the new input and the same model without it.

> **Calculation.** Two independent measures together: In each group, both measures follow bell curves and do not depend on each other; An AUC of 0.66 corresponds to 0.41 on the bell curve, and 0.71 to 0.55; Together: √(0.41² + 0.55²) = 0.69, which corresponds to 0.75

**To remember.** Before asking for a better network, ask how well the place and the size alone separate the same aneurysms, and how much the network adds when it is combined with them. For the decision about a patient, the same has to be shown for later ruptures.

### Three tests on aneurysms from another source

The review of twelve studies names three tests on aneurysms from another source [Arend et al. 2026, 3.6. Generalization, External Validation and the Transfer Gap] (external validation). Its abstract speaks of two.

**Cao et al. 2024.** The network receives points on the surface of the aneurysm, with or without a piece of the artery. It was trained on 124 ruptured and 340 unruptured [Cao et al. 2024, ¶8] aneurysms and then applied to a second collection with 87 and 72 [Cao et al. 2024, ¶8]. The AUC fell from 0.85 [Cao et al. 2024, ¶34] to 0.71 [Cao et al. 2024, ¶36]. A simple statistical model of the shape, made earlier by the owners of the two collections, had fallen as well, from 0.82 to 0.67 [Cao et al. 2024, ¶37]. Cao et al. took these two values from the earlier study and do not say whether it used exactly the same aneurysms (Cao et al. 2024).

In the second collection, the network was thus 0.04 ahead of the simple model and 0.05 ahead of the place with two groups. With 159 aneurysms, both differences are well within chance. The review comes to another conclusion, namely that the network fell below the simple model [Arend et al. 2026, 3.6. Generalization, External Validation and the Transfer Gap]. It compares the network in the second collection with the simple model in the first.

The two other tests are known to us only through the review (see the box). Of the three, one showed a clear loss of the AUC, one a small loss in very few cases, and one almost none.

Details of the three tests

**Cao et al.** Two details weaken the result further. In each training run, the state of the network with the best curve was chosen by looking at the training data, the inner test, and the second collection [Cao et al. 2024, ¶24] together, so the second collection was not untouched. And the mixture was different: 27% of the aneurysms were ruptured in the first collection and 55% in the second [Cao et al. 2024, ¶43]. The anterior communicating artery, the place with the largest share of ruptured aneurysms in the training data, occurred only once [Cao et al. 2024, t1].

**Choi et al. and Zhou et al.** are known to us only through the review. They too used the state of the aneurysm on the day of the image. Choi et al. went from 0.851 to 0.805 [Arend et al. 2026, 3.6. Generalization, External Validation and the Transfer Gap], with 24 aneurysms in the second set and an inconsistency in how they are counted. On their own 500 aneurysms, the PHASES score reached 0.700 [Arend et al. 2026, 3.4. Geometric Encoding for Clinical Endpoints]. Zhou et al. tested their network on 57 aneurysms from four other hospitals [Arend et al. 2026, 3.6. Generalization, External Validation and the Transfer Gap] and lost almost nothing of the AUC, which was 0.943. The share of right answers was lower than in the first test, 86% [Arend et al. 2026, 3.6. Generalization, External Validation and the Transfer Gap] against 91% [Arend et al. 2026, 3.4. Geometric Encoding for Clinical Endpoints]. With only 57 aneurysms, this difference can be chance. In a test with four doctors, the same network raised the share of right answers by about seven points [Arend et al. 2026, 3.4. Geometric Encoding for Clinical Endpoints].

### A test with later scans

One study in the review comes closer to the question of the patient. Bizjak et al. followed 44 aneurysms [Arend et al. 2026, 4.2. What the Included Studies Contribute to the Biomaterials Question] with repeated scans. A network of the same type as that of Cao et al. predicted from the shape which of them would grow. It was right in 82% of the cases, against 68% for a simpler learned model and 63% for the best single measure of the shape [Arend et al. 2026, 4.2. What the Included Studies Contribute to the Biomaterials Question]. Its AUC was 0.795 [Arend et al. 2026, 3.4. Geometric Encoding for Clinical Endpoints]. It found 96% of the aneurysms that grew and cleared 63% of the others [Arend et al. 2026, 3.4. Geometric Encoding for Clinical Endpoints]. These values fit only if 25 of the 44 grew. The answer “growth” for every aneurysm would thus have been right in 57% of the cases. Where growth is rarer, the share of right answers would be different, and more of the warnings would be false.

> **Calculation.** How many of the 44 aneurysms grew: Shares of 0.96 found, 0.63 cleared, and 0.82 right among 44 fit only one set of whole numbers: 24 of 25 that grew, and 12 of 19 others; Right answers: (24 + 12) ÷ 44 = 82%; Always answering growth: 25 ÷ 44 = 57%

This speaks for the learned shape, and growth is a sign that counts for the decision (§1). But 44 aneurysms are very few, and a difference of 14 points corresponds to about six of them. According to the review, the network was tested only within the same group of patients [Arend et al. 2026, 3.8. Translational Stage of the Included Studies]. The review mentions no comparison with the place or with a score.

### Sixty-two studies together

A meta-analysis of 2026 combined 62 studies looking back, with 29,709 patients [Patel et al. 2026 (abstract), ¶4]. We hold its abstract. In data kept for testing, learned models reached an AUC of 0.84, simple statistical models 0.81, and PHASES 0.65 [Patel et al. 2026 (abstract), ¶4]. Models with quantities of the flow or with fine patterns of the image did better than shape alone [Patel et al. 2026 (abstract), ¶4]. In other hospitals the sensitivity stayed at 0.82, while the specificity fell to 0.66 [Patel et al. 2026 (abstract), ¶4]. The authors also saw signs that small studies gave better results [Patel et al. 2026 (abstract), ¶4], and for most studies the risk of a bias remained unclear. They ask for tests in patients who are followed [Patel et al. 2026 (abstract), ¶4] before such models are used.

The low value of PHASES is not the defeat that it seems to be. The score was made to estimate future ruptures, and here it was asked about past ones. The value also comes from other studies and other patients than our values for the place, so the two cannot be compared with each other.

What would the numbers mean if they did hold for the future? Take the patient of our example, with a risk of 1.5% within five years, and a model with a sensitivity of 0.82 and a specificity of 0.66. After a warning her risk would be 3.5%, and after a clearance 0.4%. The risk of the treatment is about 2% to 4%. Within five years, the warning would put her inside this range and decide little, and the clearance would lower a risk that already lies below it. Over a longer time a warning weighs more, because the risk of a rupture goes on and that of the treatment is taken once (§1). For patients with a higher risk at the start, the same model could matter more. This is a reason to carry out the missing study, and not a result that can be used today.

> **Calculation.** A warning and a clearance, if status and future were the same: Will bleed: 1.5%, of whom 0.82 × 1.5 = 1.23 are found and 0.27 missed; Will not bleed: 98.5%, of whom 0.34 × 98.5 = 33.5 are warned and 65.0 cleared; After a warning: 1.23 ÷ (1.23 + 33.5) = 3.5%; After a clearance: 0.27 ÷ (0.27 + 65.0) = 0.4%

**For the patient.** Her aneurysm lies on the middle cerebral artery, a place with few ruptured aneurysms in the training data. A network may call it harmless for this reason alone. This would not be new information, because her doctors know the place.

**To remember.** A fall of the AUC in another hospital has to be read beside the fall of a simple model between the same collections. And no AUC for the state of an aneurysm tells the risk in per cent, which is what is compared with the risk of the treatment.

## 5. A network trained on measured flow in 234 people

**In short.** A network learned the blood flow in the carotid artery from MRI measurements in 234 people, without any simulation. In people it had not seen, its error was a little more than half the size of the velocities. Physical terms in the training made the flow smoother and more consistent with the conservation of mass, but not clearly more accurate. The study contains hardly any information on narrowed arteries, which are the ones that need a decision.

The carotid artery carries blood along the neck to the brain and divides into a branch for the brain and one for the face. Plaque collects at this division, and pieces of it can cause a stroke. If the artery is narrowed, the question is whether the plaque should be removed or a stent placed. According to a review of 2026, the decision depends first on whether the narrowing has already caused symptoms [Lima et al. 2026, Clinical presentation]. An operation is of proven use in patients with symptoms and a narrowing of 70% to 99% [Lima et al. 2026, Historical evolution of treatment] of the diameter, and of less use between 50% and 69%. The first examination is ultrasound [Lima et al. 2026, Diagnostic imaging], where a high velocity indicates a narrowing.

A complete picture of the flow is not needed for this decision today. It is of interest for research on where plaque forms, and it is the subject of the study described here. The study is unusual for another reason. Nearly all networks for vessels learn from simulations. This one learned from measurements, so for once no solver stands between the network and the person.

### What was measured and what was learned

Suk et al. used MRI scans of 234 people [Suk et al. 2024, Section 3.1 4D flow MRI dataset], giving 128 left and 154 right carotid arteries [Suk et al. 2024, Section 3.1 4D flow MRI dataset]. They had been followed for years because of an inherited high cholesterol, treated since childhood, or as healthy brothers and sisters of such patients [Suk et al. 2024, Section 3.1 4D flow MRI dataset]. The scans were 4D flow MRI, which records the velocity of the blood at many points. Only the moment of the fastest flow in the heartbeat was used (Suk et al. 2024).

The network receives the shape of the artery and two numbers on the inflow, the size of the mean velocity at the entrance and its variation. Both numbers come from the same scan [Suk et al. 2024, Section 3.2 Machine learning model, ‘Inflow conditioning’] that serves as the reference. They stand for an ultrasound measurement that would be available in practice. The data were divided ten times into training and test, and both arteries of a person always stayed on the same side [Suk et al. 2024, Section 4 Experiments and results]. This is the right way to do it.

### What the physical terms changed

The physical terms penalise a velocity field that creates or loses blood, and one that violates the balance of forces. How far a field violates an equation is called its residual. The table gives the error, as the size of the wrong part divided by the size of the measured velocities, and the residual of the conservation of mass in the units of the paper. “Symmetry built in” means that the network turns its answer with the artery if the artery is turned (pn4 §6).

| Network                              | Relative error                  | Residual of mass                |
|:-------------------------------------|:--------------------------------|:--------------------------------|
| Each point treated separately        | 0.59                            | 16.0 [Suk et al. 2024, Table 1] |
| Points linked with their neighbours  | 0.56 [Suk et al. 2024, Table 1] | 12.5                            |
| Symmetry built in                    | 0.55 [Suk et al. 2024, Table 1] | 9.8                             |
| Linked points with physical terms    | 0.53 [Suk et al. 2024, Table 1] | 7.2                             |
| Symmetry built in and physical terms | 0.54 [Suk et al. 2024, Table 1] | 5.8                             |

**Figure 2.** From the first to the last network, the residual fell from 16.0 to 5.8 and the error only from 0.59 to 0.54. Left: relative error of five networks in people who were not in the training, with the spread between people. Right: residual of the conservation of mass. The dashed line belongs to a straight pipe and not to the carotid artery. It shows the error of a rival that knows only the mean velocity and gives it to every point. *Read:* follow the filled points and then the bars from top to bottom. *Simplified:* the dashed line is our own calculation for a parabolic flow with noise. The study reports no such rival.

Figure 2 shows the main result. When physical terms were added to the network with linked points, the residual fell from 12.5 to 7.2, and the error from 0.56 to 0.53. The authors call the second change statistically insignificant [Suk et al. 2024, Section 4.1 Velocity field estimation in 4D flow MRI, ‘4.1.3 Physics-informed extensions’]. A small residual means that the field could be a flow. It does not mean that it is the flow of this person. This is the same difference between residual and error as in pn1 §5. The description of the shape around each point and the inflow numbers both helped. Without either of them, the error was significantly larger [Suk et al. 2024, Section 4.1 Velocity field estimation in 4D flow MRI, ‘4.1.4 Ablation studies’], although the steps were small here too, 0.61 without this description and 0.58 without the inflow, against 0.56.

One detail of the momentum term deserves attention, because it can be found in other papers as well. The pressure is unknown in these data, and the authors left it out, together with the change in time. What remains is not the law of motion, since in a real flow the pressure balances the other parts. The flow that satisfies the reduced term perfectly is one that has the same velocity everywhere. The authors observed exactly this: when the physical terms were given too much weight, the network returned the mean velocity at every point [Suk et al. 2024, Section 4.1 Velocity field estimation in 4D flow MRI, ‘4.1.3 Physics-informed extensions’]. With a small weight, the terms mainly smooth the field.

### How good is an error of 0.54?

An answer needs two marks, one for what is possible and one for what is trivial.

The measurement itself contains noise, so no error can reach zero. When the authors fitted a network with physical terms to the scan of each single person, a difference of 0.29 [Suk et al. 2024, Section 4.1 Velocity field estimation in 4D flow MRI, ‘4.1.5 Subject-specific physics-inf…] remained. If this is mostly noise, it marks roughly the best that a perfect prediction could reach. The true mark can lie a little higher or lower, because such a network also smooths some real flow away and follows some of the noise.

The trivial rival gives the mean velocity to every point. Its size is one of the two input numbers, and its direction follows from the shape of the entrance. The paper does not report its error. For steady flow in a straight pipe we can calculate it. It is 0.50 without noise and 0.56 with a noise of 0.29. The networks are at 0.53 to 0.59. The carotid artery is not a straight pipe. It divides and widens, so a uniform velocity would probably do worse there than in our pipe, but at the peak of the heartbeat the profile is flatter, and then it would do better. The comparison therefore proves nothing against the network.

> **Calculation.** Error of a uniform velocity in a pipe with a parabolic flow: Highest velocity 1: mean over the cross-section 1/2, mean of the squares 1/3; Without noise: √(1 − (1/4) ÷ (1/3)) = 0.50; With noise of 0.29 in the measurement: √(0.50² × (1 − 0.29²) + 0.29²) = 0.56

The study itself contains a hint and no answer. The network without the description of the shape had an error of 0.61. It received the two inflow numbers and could have learned to give one velocity to every point. The two numbers contain the size of the velocity, however, and not its direction. The simple rival knows the direction from the shape and could therefore do better than 0.61. Whether the best networks are ahead of it can only be said when its error is reported.

### What the study can say about patients

Arteries traced on another kind of MRI

The authors also gave the network arteries traced on another kind of MRI, which shows the wall and not the flow. The inflow numbers still came from the 4D flow scan [Suk et al. 2024, Section 4.2 Generalisation to black-blood MRI], and in several cases the velocity was too low [Suk et al. 2024, Section 4.2 Generalisation to black-blood MRI]. The wall shear stress was not calculated, because it would need velocities without noise close to the wall [Suk et al. 2024, Section 5 Discussion and conclusion].

The authors point out that the arteries in their data are similar to each other [Suk et al. 2024, Section 5 Discussion and conclusion] and that a network can fail on shapes unlike those of the training. Narrowed arteries are such shapes. The paper does not say that patients with a relevant narrowing took part, and the group makes it unlikely. The result thus belongs to people without the disease for which the decision is made. Compared with the levels in Lecture 1 §4, it is a test in people against a technical reference, because the same scan supplied the inputs and the reference.

**To remember.** If physical terms lower the residual, ask whether the error fell as well. Ask also which terms of the equation were left out, and how a constant prediction would have scored.

When an artery without symptoms is treated

Whether a narrowing without symptoms should be treated has been disputed for a long time, since drugs have become better. The review reports the double trial CREST-2, with 1,245 and 1,240 patients who had a narrowing of at least 70% and no recent symptoms [Lima et al. 2026, The CREST-2 trial]. All received drugs, and one half of each trial also a stent or an operation. The main end point counted strokes and deaths soon after the start and later strokes on the treated side.

| After four years | Drugs alone                                                            | With treatment | Difference                                                                                         |
|:-----------------|:-----------------------------------------------------------------------|:---------------|:---------------------------------------------------------------------------------------------------|
| Stent            | 6.0% [Lima et al. 2026, Results of the stenting trial (CREST-2)]       | 2.8%           | 3.2 points, interval 0.2 to 6.2 [Lima et al. 2026, Results of the stenting trial (CREST-2)]        |
| Operation        | 5.3% [Lima et al. 2026, Results of the endarterectomy trial (CREST-2)] | 3.7%           | 1.6 points, interval −1.1 to 4.3 [Lima et al. 2026, Results of the endarterectomy trial (CREST-2)] |

The treatment has a price that is paid at once. In the first 44 days, seven strokes and one death [Lima et al. 2026, Results of the stenting trial (CREST-2)] occurred with a stent and none with drugs alone. With the operation there were nine strokes, against three with drugs alone [Lima et al. 2026, Results of the endarterectomy trial (CREST-2)]. All are contained in the table. For the stent the difference is just outside of chance, for the operation it is not. Since the intervals overlap widely, the trials do not show that a stent is better than an operation (Lima et al. 2026). With drugs alone, about 94 or 95 of 100 patients had no event in either trial. A model that recognises the others beforehand would be useful here, and it would have to be tested in patients like these.

**To remember.** The useful question for a flow model of the carotid artery is which patient without symptoms will have a stroke in spite of drugs. A more accurate velocity field is only a means to this.

## 6. Narrowing of the arteries after a bleed

**In short.** After a bleed, arteries of the brain can narrow for days. Ultrasound through the skull measures the velocity of the blood, which rises in a narrow vessel if the flow stays the same. A narrowing of 10% of the diameter raises it by a factor of 1.23. If the flow falls to less than half at the same time, a limit for the velocity can miss even a narrowing by half. The ratio to the velocity in the neck removes this error as long as the flow changes by the same factor in both arteries.

The second patient of this lecture has a different problem, and most of the physics needed for it fits into one line.

**Running example, second patient.** The aneurysm of a man of 50 has ruptured and was closed on the same day. He is now in intensive care. On the fifth day, the mean velocity in his middle cerebral artery has risen from 60 to 74 cm/s. Does this mean that the artery is narrowing, and should he have a CT scan of the arteries? **This patient is made up as well.** The velocities are chosen for the calculation.

### The danger and the examinations

Some days after a bleed, the large arteries at the base of the brain can contract. This cerebral vasospasm is seen in up to 70% of the patients [Marques et al. 2025, Vascular dysfunction]. It begins after three to four days and is strongest after 7 to 10 days [Marques et al. 2025, Vascular dysfunction]. In about 30% [Marques et al. 2025, INTRODUCTION] of the patients, parts of the brain receive too little blood in this period. The two are related but not the same. Such a lack of blood occurred in 3% of the patients with no or a mild narrowing, in 10% with a moderate, and in 46% with a severe one [Marques et al. 2025, Vascular dysfunction]. More than half of the patients with a severe narrowing were thus spared, and other processes in the brain contribute.

The reference for the narrowing is an X-ray examination with a catheter. CT with a contrast agent comes close to it. In a meta-analysis it found 82% of the narrowed pieces of artery and cleared 97% of the others [Marques et al. 2025, Digital subtraction angiography and computed tomography angiography]. Both need X-rays and a contrast agent and are therefore not repeated every day. Ultrasound through the skull can be. It measures the velocity and not the width. A mean velocity above 120 cm/s [Marques et al. 2025, Transcranial Doppler ultrasonography] in the middle cerebral artery is taken as a sign of vasospasm, and so is a rise by 50 cm/s or more within a day.

### The velocity in a narrowed artery

Blood does not disappear in a vessel. The flow $Q$ is the mean velocity $v$ times the area of the cross-section, and the area is proportional to the square of the diameter. If a fraction $x$ of the diameter is lost and the flow changes to the fraction $q$ of its earlier value, the velocity becomes

$$
v = v_0\,\frac{q}{(1-x)^2}.
$$

With 10% of the diameter lost and the same flow, the velocity rises by a factor of 1.23, from 60 to 74 cm/s. This is the rise in the second patient. A small loss of diameter becomes a larger rise of the velocity, which is why ultrasound can notice a narrowing at all.

> **Calculation.** Velocity in an artery narrowed by 10% of the diameter: Remaining diameter: 0.9; Remaining area: 0.9² = 0.81, a loss of 19%; Velocity at the same flow: 1 ÷ 0.81 = 1.23 times; 1.23 × 60 cm/s = 74 cm/s

The limit of 120 cm/s is reached much later. Starting from 60 cm/s, the velocity has to double, and at constant flow this needs a narrowing of 29%. In the clinical grading, a narrowing of up to 25% belongs to the first of four grades [Marques et al. 2025, Digital subtraction angiography and computed tomography angiography]. At constant flow, the limit is therefore blind for the first grade in this patient. This may be acceptable, because mild narrowing rarely causes harm.

> **Calculation.** Narrowing at which the velocity reaches 120 cm/s: Needed factor: 120 ÷ 60 = 2; (1 − x)² = 1 ÷ 2, so 1 − x = 0.71 and x = 0.29

**Figure 3.** A fall of the flow can hide a narrowing from the limit of 120 cm/s. The curve gives the velocity in the middle cerebral artery for each narrowing, at the chosen flow. The grey curve belongs to an unchanged flow. *Try:* set the narrowing to 50% and lower the flow from 100% to 45%. The velocity falls below the limit, and the ratio stays at 6. Then set the narrowing to 0% and the flow to 220%. Now the velocity is above the limit without any narrowing. *Simplified:* normal velocities of 60 cm/s in the brain and 40 cm/s in the neck are our choice, the vessel narrows evenly, and the flow changes by the same factor in both arteries.

### What the limit misses if the flow falls

In reality the flow does not stay the same, for two reasons. A patient in intensive care may have a low blood pressure, which lowers the flow everywhere. And the narrowed vessel itself resists the flow, so less blood passes through it. In a severe narrowing, the velocity can therefore fall again although the vessel becomes still narrower. A low velocity alone is no proof of a wide vessel. Figure 3 shows the consequence. Suppose half of the diameter is lost. At constant flow the velocity would be four times as high, 240 cm/s, and nobody would miss it. If the flow has fallen to less than half, the velocity stays below 120 cm/s. A patient with a dangerous combination, a severe narrowing and little flow, can thus have a velocity below the limit. The rise by 48 cm/s would also just escape the second sign. For a slight narrowing, a small change is enough. A flow 19% lower cancels the effect of 10% completely, since 0.81 × 1.23 is 1.

> **Calculation.** A narrowing of 50% with a reduced flow: Same flow: 60 ÷ 0.5² = 240 cm/s; Flow at which the limit is just reached: 120 ÷ 240 = 50%; With 45% of the flow: 0.45 × 240 = 108 cm/s

The opposite error exists too. If the flow more than doubles, for example because of a fever or a lack of red blood cells [Marques et al. 2025, Transcranial Doppler ultrasonography, ‘Transcranial Doppler criteria for other cerebral a…], the velocity exceeds 120 cm/s without any narrowing.

Doctors have a remedy that needs no network. The Lindegaard ratio divides the velocity in the middle cerebral artery by that in the internal carotid artery in the neck, which does not contract. If the flow changes by the same factor in both, the factor cancels:

$$
\frac{v_\text{brain}}{v_\text{neck}} = \frac{v_{0,\text{brain}}}{v_{0,\text{neck}}}\cdot\frac{1}{(1-x)^2}.
$$

| Narrowing of the diameter | Flow | Velocity in the brain | Velocity in the neck | Ratio |
|:--------------------------|:-----|:----------------------|:---------------------|:------|
| none                      | 100% | 60 cm/s               | 40 cm/s              | 1.5   |
| 10%                       | 100% | 74 cm/s               | 40 cm/s              | 1.9   |
| 30%                       | 100% | 122 cm/s              | 40 cm/s              | 3.1   |
| 50%                       | 45%  | 108 cm/s              | 18 cm/s              | 6.0   |
| none                      | 220% | 132 cm/s              | 88 cm/s              | 1.5   |

A ratio above 3 indicates vasospasm, and above 6 a severe one [Marques et al. 2025, Transcranial Doppler ultrasonography, ‘Transcranial Doppler criteria for other cerebral a…]. The fourth and the fifth row are the cases in which the velocity alone misleads and the ratio does not, as long as the flow changes equally in both arteries.

> **Calculation.** Rows of the table: 10%: 60 ÷ 0.81 = 74, 74 ÷ 40 = 1.9; 30%: 60 ÷ 0.49 = 122, 122 ÷ 40 = 3.1; 50% with 45% of the flow: 0.45 × 60 ÷ 0.25 = 108, 0.45 × 40 = 18, 108 ÷ 18 = 6.0; Flow of 220%: 2.2 × 60 = 132, 2.2 × 40 = 88, 132 ÷ 88 = 1.5

The study after which the ratio is named fits this picture. In 76 patients after a bleed, Lindegaard et al. found the velocity in the brain higher and the velocity in the neck lower [Lindegaard et al. 1989 (abstract), ¶4] when the X-ray images showed a narrowing. The flow had apparently fallen. The ratio agreed with the images better than the velocity did, 0.64 against 0.47 [Lindegaard et al. 1989 (abstract), ¶4] on a scale where 0 is chance and 1 is full agreement. We hold only the abstract.

The ratio also has a limit. It is safe if the flow changes by the same factor in both arteries, as with a low blood pressure. If the narrowing itself reduces the flow, the neck loses less, because the artery there also feeds others, such as the front artery of the brain. The ratio is then too low. If two thirds of the flow in the neck go to the middle cerebral artery, which is our assumption, the ratio in the fourth row is 4.3 and not 6.0. This is still above 3. A narrowing of 35% with 60% of the flow, however, would stay below both limits, with 85 cm/s and a ratio of 2.9.

> **Calculation.** The ratio if only the brain artery loses flow: Our assumption: two thirds of the flow in the neck go to the middle cerebral artery, and the last third stays the same; 50% narrower with 45% of the flow, velocity in the neck: 40 × (2/3 × 0.45 + 1/3) = 25 cm/s; Ratio: 108 ÷ 25.3 = 4.3; 35% narrower with 60% of the flow: 60 × 0.6 ÷ 0.65² = 85 cm/s in the brain, 40 × (2/3 × 0.6 + 1/3) = 29 cm/s in the neck, ratio 2.9

**To remember.** A velocity mixes two things, how narrow the vessel is and how much blood flows. Ask for a second measurement that contains only one of them, here the velocity in the neck.

### How well ultrasound does in patients

A meta-analysis of 2026 combined 32 studies with 3,594 patients [Fujimoto et al. 2026, Results]. In the middle cerebral artery, ultrasound found 76% of the patients with vasospasm and cleared 77% of the others [Fujimoto et al. 2026, Results], with different limits. The most frequent one was 120 cm/s, in 12 studies [Fujimoto et al. 2026, Results]. The seven studies that used the ratio reached 82% and 88% [Fujimoto et al. 2026, Results], with wide intervals. This agrees with the calculation, and the authors ask for caution because the studies are few [Fujimoto et al. 2026, Discussion].

What a result means depends on how frequent vasospasm is among the patients. The 70% from the beginning of this section is an upper value, and it counts a narrowing in any large artery of the brain. With 70%, 89% of the patients with a high velocity have a narrowing, and of those with a normal velocity still 42%. At a lower frequency both shares are smaller. The authors calculate with 30% instead, which is the frequency of the lack of blood and not of the narrowing. They obtain 59% after a high velocity and 11% after a normal one [Fujimoto et al. 2026, Discussion]. The rarer vasospasm is, the more of the warnings are false. The more frequent it is, the less a normal velocity excludes it.

> **Calculation.** What an ultrasound result means at a frequency of 70%: High velocity: 0.76 × 70 = 53.2 with a narrowing and 0.23 × 30 = 6.9 without, so 53.2 ÷ 60.1 = 89%; Normal velocity: 0.24 × 70 = 16.8 with a narrowing and 0.77 × 30 = 23.1 without, so 16.8 ÷ 39.9 = 42%

Weaknesses of the studies in the meta-analysis

The studies had weaknesses that can shift the numbers in both directions. In 26 of the 32 [Fujimoto et al. 2026, Results], the reference included images of the arteries. In five [Fujimoto et al. 2026, Results] it showed only the lack of blood that can follow, for example by an examination of the patient or a CT scan of the brain. In 14 [Fujimoto et al. 2026, Discussion] it was unclear whether those who judged the images knew the ultrasound result. Some patients may also have been treated between the two examinations (Fujimoto et al. 2026).

### What a network was shown to do

Sarabian et al. developed a physics-informed network for the arteries at the base of the brain. It combines ultrasound velocities at a few points with equations for the flow along each vessel. The velocities came from one healthy volunteer [Sarabian et al. 2021, III-A Brain hemodynamic predictions]. In this person, the authors compared the velocities of the network with flow MRI at ten places and found good agreement [Sarabian et al. 2021, III-A Brain hemodynamic predictions]. A classical simulation agreed much less [Sarabian et al. 2021, III-A Brain hemodynamic predictions]. The text gives no number for either. The simulation had received the inflow from the MRI and resistances from the literature, but not the ultrasound values, so the two did not have the same inputs. The test of the network was also not fully independent. It had learned the relation between the velocity and the width of the vessels from a simulation whose inflow came from the same flow MRI [Sarabian et al. 2021, II-B Area surrogate physics-informed neural networks].

For the vasospasm no patient was available. The data were made with a simulation of the same kind of flow [Sarabian et al. 2021, III-B Cerebral vasospasm diagnosis], for a narrowing of one artery by 10% to 60% of the diameter. The network was then compared with this simulation, and the authors called the agreement good.

Continuity allows a check. The authors report a Lindegaard ratio above 3 for all six levels, including 10% [Sarabian et al. 2021, III-B Cerebral vasospasm diagnosis]. At constant flow, a narrowing of 10% raises the ratio only 1.23 times. To lie above 3 afterwards, the ratio of the healthy volunteer must have been above 2.43 already. Such a starting value would already be close to the limit of 3. If the narrowing reduced the flow in this artery more than in the neck, the starting value would have to be higher still. The text does not give the ratio of the volunteer. We cannot say that the result is wrong. It does not show that a narrowing of 10% can be recognised in a person with an ordinary ratio.

> **Calculation.** The smallest ratio before the narrowing: 3 × 0.81 = 2.43; From an ordinary ratio of 1.5, the value 3 is reached at (1 − x)² = 0.5, so at a narrowing of 29%

Two further points limit the test. The authors gave the network the pressure of the healthy state [Sarabian et al. 2021, III-B Cerebral vasospasm diagnosis] and say themselves that the result becomes unreliable for a severe narrowing, where the pressure changes most. And a rival with the same inputs is missing. If the flow is assumed to be unchanged, the narrowing follows from the two velocities in one line, $x = 1 - \sqrt{v_0/v}$. From 60 and 74 cm/s it gives 10%. A network is worth its effort if it does better than this line where the line fails, namely when the flow changes. A narrowing alone may have reduced the flow in the simulations, but the paper does not say by how much. A change of the whole flow, as with a low blood pressure or a fever, was not tested. All simulations used the same conditions at the ends of the vessels [Sarabian et al. 2021, III-B Cerebral vasospasm diagnosis], which the authors call not realistic.

> **Calculation.** Narrowing from two velocities at the same flow: 60 ÷ 74 = 0.81; √0.81 = 0.90; 1 − 0.90 = 10%

**For the second patient.** The rise from 60 to 74 cm/s fits a narrowing of 10% at the same flow. It also fits a flow 23% higher in an unchanged artery. The velocity in the neck can help to separate the two: 40 cm/s would speak for the first, and 49 cm/s for the second. This works only if repeated measurements differ by clearly less than these 23%, and a single pair of values is weak evidence. Whether he needs a CT scan depends moreover on his condition, which no ultrasound value replaces.

**To remember.** Before trusting a complicated method, calculate what the conservation of mass alone predicts for the published numbers if the flow is unchanged. It costs one line and shows which value must then have been there before.

## 7. Summary

**In short.** Whether an aneurysm is closed depends on a future rupture, and most models were tested on past ones. The computed wall shear stress differs between teams, and a network copies one of them. Learned shapes are slightly ahead of simple models, and in the one outside collection that we could test, not clearly ahead of the place of the aneurysm. For the neck artery, physical terms improved the consistency and not clearly the accuracy. After a bleed, one line of physics explains when ultrasound misleads.

- **The decision.** For most aneurysms the risk of a rupture within five years is at most 1% or 2%, and that of a poor outcome after treatment about 2% to 4%. The first goes on with time, the second is taken once. No completed trial compares closing with observing (guideline of 2022).
- **Past and future.** Five of seven clinical studies in a review used aneurysms that had bled before the image was taken. If a rupture itself changed a measure by one standard deviation, this alone would give an AUC of 0.76. How much ruptures change the shape is disputed.
- **The spread between teams.** For the same five aneurysms, the middle half of the results reached from 2.24 to 6.31 Pa, a factor of 2.8. The assumed flow explains a part of this. Divided by the stress in the artery, it was a factor of 1.4, but the extremes remained far apart.
- **Learned wall shear stress.** In one study of simulated flow, the inflow and the change of the velocity in time, as additional inputs, reduced the error after 50 steps 5.5 times, and physical terms a further 1.2 times. Alone, the physical terms did not help. On complete vessels of patients the error was larger.
- **Shape, flow, and place.** In 119 aneurysms, shape and flow reached an AUC of 0.83 and 0.85 without a significant difference. By our calculation, the place alone reaches 0.78 there with a rule of two groups.
- **Aneurysms from another source.** A network fell from 0.85 to 0.71 and a simple model from 0.82 to 0.67 in the same two collections. The place alone gives 0.66 in the second one (our calculation). Two further tests are known to us only from a review. One with 24 aneurysms showed a small loss of the AUC, and one with 57 almost none.
- **Later growth.** One network predicted which of 44 aneurysms would grow, better than simple measures of the shape. It was not tested in another hospital.
- **The neck artery.** In 234 people, physical terms lowered the residual of mass from 12.5 to 7.2 and the error from 0.56 to 0.53, which is not significant. A uniform velocity would have an error of 0.50 to 0.56 in a straight pipe with a parabolic flow, and this rival was not reported for the artery.
- **Vasospasm.** A narrowing of 10% of the diameter raises the velocity 1.23 times at constant flow. A narrowing of 50% stays below 120 cm/s if the flow falls to less than half, for a normal velocity of 60 cm/s. The ratio to the neck still shows it, if the flow falls equally in both arteries. If the narrowing itself reduces the flow, the ratio is too low.
- **Ultrasound in patients.** In the middle cerebral artery, it found 76% of the patients with vasospasm and cleared 77% of the others in 32 studies. Seven studies with the ratio had better values with wide intervals.

## 8. Open questions

- **Does a computed or learned quantity predict growth or rupture in patients who are followed?** This is the question behind the first four sections. According to the review, two studies had an end point that lay in the future, each with fewer than sixty aneurysms. One predicted growth (§4), the other the return of aneurysms after treatment. Growth is more frequent than rupture and would allow smaller studies.
- **How much does a learned shape add to size and place?** The calculation in §4 can be repeated with every collection that states the place. The better test adds the learned value to the PHASES score in the same patients and measures the gain.
- **Does a rupture change the shape?** Patients who had a scan before and after their bleed could answer it. Our sources disagree and give no numbers.
- **Which flow should be assumed for a patient?** A range of flows would give a range for the wall shear stress. We do not know whether the order of aneurysms remains stable within that range.
- **What would the network for the neck artery do with a narrowing?** It was trained on people for whom a relevant narrowing is unlikely. Measurements in patients before an operation would be the natural next test, compared with a uniform velocity and with a simulation.
- **Can a network recognise vasospasm if the flow changes?** The next test after the simulated one needs daily ultrasound and an X-ray or CT examination of the same patients. The rival is the ratio to the velocity in the neck.
- **Would an earlier recognition of vasospasm help?** The narrowing is only one cause of the lack of blood. Whether treating it earlier because of a model improves the outcome can only be shown by a trial.

## 9. Check yourself

**Explain**

1.  A network recognises ruptured aneurysms with an AUC of 0.90. Why does this not show that it can help the patient of our example?
2.  Two careful teams calculate 2.5 and 6 Pa for the same aneurysm. Which choice probably differed, and why does a division by the stress in the artery help?
3.  A physical term in the training lowers the residual, and the error stays the same. How is this possible?

**Estimate**

4.  An artery loses 20% of its diameter at constant flow. By which factor does the velocity rise? How far may the flow fall until the velocity is the same as before?
5.  A patient has 150 cm/s in the middle cerebral artery and 60 cm/s in the neck. Two days earlier, the values were 60 and 40. What is the ratio now? How large is the narrowing, if the flow changed by the same factor in both arteries, and how has the flow changed?
6.  A model has a sensitivity of 0.90 and a specificity of 0.70 for a rupture within five years, tested in patients who were followed. The risk in your clinic is 2%. How large is it after a warning and after a clearance?

**Diagnose**

7.  A paper states: “Our network lost performance in another hospital. The AUC fell from 0.88 to 0.75, so it is worse than the simple model with its 0.80.” What do you ask?
8.  An article reports that a physics-informed network had 40% less error than the usual one. The physics-informed one also received the measured inflow. What is missing?
9.  A press release says: “Our program computes the wall shear stress with an error of 3% and thus identifies dangerous aneurysms.” Name the two gaps in this conclusion.

**Decide**

10. A hospital wants to buy a program that states a risk of rupture from the image. It was trained on 5,000 aneurysms, of which 1,500 had bled. What do you require before it is used?
11. You can pay for one of two projects: a network that copies flow simulations of aneurysms ten times more exactly, or measurements of the flow in 100 patients with aneurysms who are then followed. Which do you choose?

**Research**

12. Design a study that shows whether a learned description of the shape improves the decision about unruptured aneurysms. Name the patients, the end point, the rivals, and what has to be fixed in advance.

Answers

1.  The AUC says how well the network separates aneurysms that have bled from others. Her aneurysm has not bled, and the question is whether it will. The rupture may have changed the shape, and the two groups reached the hospital in different ways, for example with different places of the aneurysm. The AUC also gives no risk in per cent.
2.  Most likely the flow, or the tracing of the vessel, which changes the flow as well if it is calculated from the width. The stress is about proportional to the flow, although the flow explains only a part of the differences between teams. A flow that is assumed too high raises the stress in the aneurysm and in the artery by the same factor, so the factor cancels in the ratio. Errors in the shape of the artery cancel in part, and errors in the shape of the aneurysm do not.
3.  The residual measures whether the field obeys the equations, and many fields do. A smoother field with the wrong velocities can have a small residual. In the study of §5, moreover, the pressure was left out of the momentum term, so that the same velocity everywhere satisfies the terms perfectly.
4.  The remaining area is 0.8² = 0.64, and the velocity rises 1 ÷ 0.64 = 1.56 times. A flow lower by 36% cancels this.
5.  The ratio is 2.5, and it was 1.5. The factor 2.5 ÷ 1.5 = 1.67 is 1 ÷ (1 − x)², so x is 23% of the diameter. The velocity in the neck rose from 40 to 60, so the flow has risen to 150%. Check: 60 × 1.5 × 1.67 = 150. The velocity lies above the limit of 120 cm/s and the ratio below 3. Both effects contribute, and neither limit describes this patient well.
6.  Of 1,000 patients, 20 will have a rupture, 18 of them with a warning. Of the other 980, 294 are warned. After a warning the risk is 18 of 312, or 6%. After a clearance it is 2 of 688, or 0.3%. Compared with a risk of the treatment of 2% to 4%, both statements could influence the decision, if the patients are like those in the test.
7.  Where the 0.80 was measured. If it comes from the first hospital, the comparison is unfair. The simple model has to be applied to the second hospital, where it may fall too. Ask also for the number of aneurysms, for the interval of the difference, and for the result of size and place alone.
8.  A network without physical terms that also receives the inflow. In §3, the additional inputs accounted for most of the gain. Without this comparison, the 40% cannot be assigned to the physics.
9.  First, the 3% is the distance from a simulation, which itself depends on the assumed flow and differs between teams. Second, even an exact wall shear stress identifies dangerous aneurysms only if it predicts ruptures in patients who were followed, and both low and high values have been connected with rupture. One may add the question by which number the error was divided.
10. A test in patients with unruptured aneurysms who were followed, from other hospitals, with growth or rupture as the end point, and with enough such events that chance does not decide the result. A comparison with PHASES and with size and place in the same patients, which shows what the program adds. A check that the stated risks agree with the observed frequencies. In the training data 30% had bled, so a raw probability from the network is far too high for ordinary patients. A statement on how the aneurysms of one patient were divided between training and test.
11. The measurements, unless the copying error is larger than the uncertainty of the flow. In §2 the teams differed by a factor of 2.8 although all solved nearly the same equations, and a part of this was due to the flow. A more exact copy does not reduce that. The measurements show how wrong usual assumptions are, and the later course shows whether the value matters. With 100 patients only few events are expected, about one or two ruptures in five years, so growth has to be the end point, and the project is a first step.
12. One possible design: patients with an unruptured aneurysm for which the team has decided to observe, from several hospitals, with a scan at the beginning and further scans at fixed times. The end point is growth of at least 1 mm or a rupture within a fixed period, judged by people who do not know the predictions. The rivals are the PHASES score, and size and place alone. The network and its version, the size of the expected gain, the number of events needed to see it, and the treatment of patients who are operated on meanwhile are fixed before the start. The results are the gain in separation when the learned value is added to the score, and the agreement of stated and observed risks. The result holds for patients who are observed, because those with the most suspicious aneurysms are usually treated and never enter the study.

## 10. Limits of the evidence

**In short.** Both patients and the normal velocities are made up. The calculation on the place of the aneurysm is ours, uses printed tables only, and has not been checked by others. Several important sources were available to us only as abstracts, and two of the three tests on aneurysms from another source only through a review.

- **The calculation on the place.** It rests on the number of aneurysms at six places in two papers. We grouped several arteries at the back of the brain to make the papers comparable. The rule with two groups comes from a clinical review, which does not name the anterior cerebral artery. We counted it among the places that are not suspicious. If it counts as suspicious, the values are 0.74, 0.67, and 0.75. We chose this rule after the ranking of six places had been calculated, but took it from the review. The 0.78 of the ranking in the training data is slightly too good, because it was read off there. The error of a little less than ± 0.1 follows from a standard formula and assumes independent aneurysms, although some patients had more than one.
- **The main calculation.** It assumes an even narrowing and a mean velocity over the cross-section. The share of two thirds in the calculation on the ratio is our assumption as well. A narrowing in one spot or an unfavourable angle of the ultrasound beam changes the measured value. The normal velocities of 60 and 40 cm/s are our choice, and our sources give no normal range. With 50 cm/s at the start, the limit of 120 cm/s would be reached at a narrowing of 35% instead of 29%. [Calculation: Another normal velocity: 120 ÷ 50 = 2.4; (1 − x)² = 1 ÷ 2.4 = 0.417, so 1 − x = 0.645 and x = 35%]
- **The uniform velocity in a pipe.** The 0.50 and 0.56 belong to a parabolic flow in a straight pipe, with noise that does not depend on the flow. They are a scale and no result for the carotid artery.
- **Abstracts only.** The PHASES study, the study of Lindegaard et al., and the meta-analysis of 62 studies were read as abstracts. The American guideline of 2023 on the treatment after a bleed is known to us only by its abstract, which contains no single recommendations (Hoh et al. 2023 (AHA guideline, abstract)), so nothing in §6 is taken from it. The studies of Bizjak et al., Choi et al., and Zhou et al. are known only through the review.
- **Division by person.** The network for the neck artery was divided by person. For the networks on aneurysms, our sources do not say whether two aneurysms of one patient could be in the training and in the test.
- **Who measured.** The networks discussed here were tested by their own authors. The 2015 test of the simulation teams was organised by three researchers who also belong to this field.
- **What is missing.** Strokes caused by a blocked artery of the brain are more frequent than bleeds and are not treated here, because we found no physics-informed network for them in our sources. The guideline of 2022 may have been followed by newer ones.

**To remember.** Take from this lecture the three comparisons and not the single numbers: with the place alone, with the version that has the same inputs, and with the conservation of mass.

Table of evidence

| Result                              | Source                                        | Kind of evidence                                             | Cases and check                                                    |
|:------------------------------------|:----------------------------------------------|:-------------------------------------------------------------|:-------------------------------------------------------------------|
| Risk of rupture and of treatment    | Etminan et al. 2022                           | guideline, by its own rating very low evidence               | nine studies with follow-up, 309 ruptures                          |
| PHASES score                        | Greving et al. 2014, abstract                 | patients who were followed, six studies                      | 8,382 people, 230 ruptures                                         |
| Spread between teams                | Valen-Sendstad et al. 2018                    | comparison of simulations, no measurement                    | 5 aneurysms, 26 teams                                              |
| Inflow and physical terms           | Lannelongue et al. 2026                       | copy compared with its solver                                | 105 half-artificial shapes, 10 for the test, 4 vessels of patients |
| Learned wall shear stress and score | Garnier et al. 2025, preprint                 | copy compared with its solver                                | 5 aneurysms of one patient                                         |
| Shape against flow                  | Xiang et al. 2011                             | state of the aneurysm, one hospital, tested on its own data  | 119 aneurysms, 106 patients                                        |
| Shape from points                   | Cao et al. 2024                               | state of the aneurysm, second collection                     | 464 and 159 aneurysms                                              |
| Place alone                         | our calculation                               | state of the aneurysm, printed tables                        | 464, 159, and 119 aneurysms                                        |
| Shape from images                   | Choi et al., through Arend et al. 2026        | state of the aneurysm, second set from another kind of image | 500 and 24 aneurysms                                               |
| Shape and image, four hospitals     | Zhou et al., through Arend et al. 2026        | state of the aneurysm, other hospitals                       | 57 aneurysms                                                       |
| Growth on later scans               | Bizjak et al. 2021, through Arend et al. 2026 | patients who were followed, no outside test                  | 44 aneurysms                                                       |
| Learned models together             | Patel et al. 2026, abstract                   | meta-analysis of studies looking back                        | 62 studies, 29,709 patients                                        |
| Flow in the neck artery             | Suk et al. 2024, preprint                     | people, compared with the same kind of scan                  | 234 people, ten-fold, divided by person                            |
| Velocities in the brain arteries    | Sarabian et al. 2021, preprint                | person, compared with flow MRI                               | one healthy volunteer, no number                                   |
| Vasospasm from velocities           | the same                                      | simulation compared with simulation                          | the same volunteer as the model, six levels                        |
| Ultrasound against images           | Fujimoto et al. 2026                          | meta-analysis, partly clinical reference                     | 32 studies, 3,594 patients                                         |
| Ratio and velocity                  | Lindegaard et al. 1989, abstract              | compared with X-ray images                                   | 76 patients                                                        |

## Further reading

- Etminan et al. (2022): the European guideline on unruptured aneurysms. The discussion at the end explains why trials are so difficult here (Etminan et al. 2022 (ESO guideline)).
- Valen-Sendstad et al. (2018): what 26 teams made of the same images, with every step from the tracing to the result (Valen-Sendstad et al. 2018).
- Xiang et al. (2011): a clear study of shape and flow in the same aneurysms, with an open list of its limits (Xiang et al. 2011).
- Arend et al. (2026): a review of networks on graphs and points for aneurysms, both for the flow and for the state (Arend et al. 2026).
- Itani and Aoki (2025): a review of what is known about the biology of growth and rupture (Itani and Aoki 2025).
- Fujimoto et al. (2026): the meta-analysis of ultrasound for vasospasm (Fujimoto et al. 2026).
- cm5 in the series on cardiovascular modelling: section 1 on the conditions at the ends of a vessel, section 2 on the wall shear stress over a heartbeat.
- Background module M8 §3, §4, and §5 for sensitivity and specificity, the area under the curve, and tests on divided data.

## References

- Arend et al. 2026. Graph and Geometric Deep Learning for Intracranial Aneurysm Geometry and Hemodynamics: A Systematic Review with Implications for Neurovascular Implant Design and Evaluation. https://www.mdpi.com/2075-1729/16/9/1538
- Cao et al. 2024. VICON: Vision In-Context Operator Networks for Multi-Physics Fluid Dynamics Prediction. https://arxiv.org/abs/2411.16063
- Etminan et al. 2022 (ESO guideline). European Stroke Organisation (ESO) guidelines on management of unruptured intracranial aneurysms. https://pmc.ncbi.nlm.nih.gov/articles/PMC9446328/
- Fujimoto et al. 2026. Diagnostic accuracy of transcranial Doppler for cerebral vasospasm in aneurysmal subarachnoid hemorrhage: a systematic review and meta-analysis. https://pmc.ncbi.nlm.nih.gov/articles/PMC12952058/
- Garnier et al. 2025. Graph Deep Learning for Intracranial Aneurysm Blood Flow Simulation and Risk Assessment. https://arxiv.org/abs/2512.09013
- Greving et al. 2014 (PHASES, abstract). Development of the PHASES score for prediction of risk of rupture of intracranial aneurysms: a pooled analysis of six prospective cohort studies. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/24290159?resultType=core&format=json
- Hoh et al. 2023 (AHA guideline, abstract). 2023 Guideline for the Management of Patients With Aneurysmal Subarachnoid Hemorrhage: A Guideline From the American Heart Association/American Stroke Association. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/37212182?resultType=core&format=json
- Itani and Aoki 2025. Mechanisms of Intracranial Aneurysm Rupture: An Integrative Review of Experimental and Clinical Evidence. https://pmc.ncbi.nlm.nih.gov/articles/PMC12653054/
- Lannelongue et al. 2026. Physics constrained graph neural network for real time prediction of intracranial aneurysm hemodynamics. https://pubmed.ncbi.nlm.nih.gov/41652107/
- Lima et al. 2026. Treatment of carotid stenosis: an updated review. https://pmc.ncbi.nlm.nih.gov/articles/PMC13343524/
- Lindegaard et al. 1989 (abstract). Cerebral vasospasm diagnosis by means of angiography and blood velocity measurements. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/2683600?resultType=core&format=json
- Marques et al. 2025. Delayed cerebral ischemia after aneurysmal subarachnoid hemorrhage: a narrative review. https://pmc.ncbi.nlm.nih.gov/articles/PMC12196565/
- Moser et al. 2023. Modeling of 3D Blood Flows with Physics-Informed Neural Networks: Comparison of Network Architectures. https://www.mdpi.com/2311-5521/8/2/46
- Patel et al. 2026 (abstract). Diagnostic performance of machine learning models versus established risk stratification for intracranial aneurysm rupture: a systematic review and bivariate meta-analysis. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/42242899?resultType=core&format=json
- Sarabian et al. 2021. Physics-informed neural networks for improving cerebral hemodynamics predictions. https://arxiv.org/abs/2108.11498
- Suk et al. 2024. Physics-informed graph neural networks for flow field estimation in carotid arteries. https://arxiv.org/abs/2408.07110
- Valen-Sendstad et al. 2018. Real-World Variability in the Prediction of Intracranial Aneurysm Wall Shear Stress: The 2015 International Aneurysm CFD Challenge. https://pmc.ncbi.nlm.nih.gov/articles/PMC6290689/
- Xiang et al. 2011. Hemodynamic-Morphologic Discriminants for Intracranial Aneurysm Rupture. https://pmc.ncbi.nlm.nih.gov/articles/PMC3021316/
