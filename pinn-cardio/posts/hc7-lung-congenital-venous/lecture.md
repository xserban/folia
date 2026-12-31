# The lung, congenital heart disease, and veins

Source: https://xserban.github.io/folia/pinn-cardio/posts/hc7-lung-congenital-venous/ · Version 0.12 (2026-12-30) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Kovacs et al. 2024, Haemodynamic criteria of pulmonary hypertension], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how far images can replace a catheter where the pressure is low and hard to reach. It follows a made-up patient with breathlessness and a suspected raised pressure in the artery of the lung, compares readings of MRI and ultrasound with the catheter, and recalculates the published result of a network by hand. Further parts treat children with one pumping chamber, radioactive particles for liver tumours, and, briefly, veins and the smallest vessels. It helps to have read Lecture 1, which introduces the levels of evidence, and Lecture 5 §1, which shows that a flow gives no level of pressure. Other medical knowledge is not needed. Nothing in the lecture is medical advice.*

## Introduction

The right half of the heart pumps the blood through the lungs, and it does so at a much lower pressure than the left half needs for the body. Raised pressure there has a limit in numbers, a mean of 20 mmHg [Kovacs et al. 2024, Haemodynamic criteria of pulmonary hypertension]. A right heart catheterisation measures it: a thin tube is pushed through a vein and the right heart into the artery of the lung. A scan would be easier for the patient. This lecture asks how far a scan gets, and what a model adds.

The same difficulty links the four subjects of the lecture. What the doctor needs to know can be measured only by a catheter, or cannot be measured before the treatment at all. In the lung it is a pressure. In children with one pumping chamber it is the result of an operation. In the liver it is the place where radioactive particles will lodge. In the veins it is the pressure in a vessel that can collapse.

**Running example.** A woman of 58 years has been short of breath on the stairs for months. An ultrasound examination of the heart shows a jet of 3.1 m/s flowing back through the valve between the right chamber and the right atrium. This raises the suspicion of a raised pressure in the artery of the lung. She has an MRI scan. The area of the artery grows by 10% in each beat, and the pulse wave runs along it with 6 m/s. The question is whether she needs a catheter examination. **The patient is made up,** and nothing in this lecture is advice for the treatment of a real patient.

| Line              | For this patient                                                                                                    |
|:------------------|:--------------------------------------------------------------------------------------------------------------------|
| **Decision**      | Examine her with a catheter now, or continue without it                                                             |
| **Measured**      | The jet by ultrasound. The area of the artery, the velocity of the blood, and the speed of the pulse wave by MRI    |
| **Assumed**       | The lowest pressure in each beat, the pressure in the right atrium, and the law that links the area to the pressure |
| **Computed**      | The highest and the mean pressure in the artery of the lung                                                         |
| **Compared with** | The catheter, in other patients                                                                                     |

As in the whole series, one question returns in every section: how far would one get without the learned model, with the same measurements? In the lung, a short formula reaches the published value of the network for one volunteer. In the papers we hold, neither of the two was compared with a catheter, whereas simpler signs of the flow were.

**Outline.** §1 treats the pressure in the lung. It compares three ways to read a scan without a flow model or an assumed pressure with the catheter, and then recalculates the published result of a network by hand. §2 turns to children with one pumping chamber, to a loss of energy measured with a catheter, and to operations planned with a simulation. §3 asks whether a network can predict the way of radioactive particles in the liver. §4 is short and deals with veins and the smallest vessels. The levels of evidence are defined in Lecture 1 §4.

**To remember.** If a scan is said to give the pressure in the lung, ask where the lowest pressure of the beat came from, and how far the method was from a catheter in single patients.

## 1. Pressure in the lung

**In short.** Raised pressure in the artery of the lung is defined by a mean above 20 mmHg, measured by catheter. MRI signs of the flow have been compared with the catheter in small groups. For about 95% of single patients, the differences are expected to stay within about 7 to 14 mmHg, depending on the method. A physics-informed network gave 21.5 mmHg for one healthy volunteer, without a measured pressure. A formula with the same assumptions gives the same value, and 13.5 mmHg if the lowest pressure is assumed to be 8 instead of 16 mmHg.

Pulmonary hypertension is the name for a raised pressure in the arteries of the lung. About 1% of all people [Kovacs et al. 2024, Common and rare forms of PH] have it, and most patients who are examined for it are short of breath or tire quickly [Kovacs et al. 2024, Diagnostic algorithm]. The numbers in this part come from a review of 2024 by an international group of experts. It follows the criteria [Kovacs et al. 2024, Haemodynamic criteria of pulmonary hypertension] of the European guideline of 2022 (Humbert et al. 2022 (ESC/ERS guideline, abstract)).

### What the catheter decides

The mean pressure alone does not name the disease. The pressure can rise because the vessels of the lung are narrowed. It can also rise because the left heart does not take up the blood quickly enough, so that it backs up into the lung. The two are treated differently, and the catheter separates them by a second pressure. For the wedge pressure, a small balloon at its tip closes a branch of the artery for a moment, and the tip then feels the pressure from the left side of the heart. In the review, a disease of the lung vessels means a mean above 20 mmHg with a wedge pressure of at most 15 mmHg and a raised resistance [Kovacs et al. 2024, Haemodynamic criteria of pulmonary hypertension]. A wedge pressure above 15 mmHg points to the left heart [Kovacs et al. 2024, Haemodynamic criteria of pulmonary hypertension]. The resistance is the fall of the mean pressure through the lung divided by the flow.

Not everybody with a suspicion gets a catheter. The first instrument is ultrasound, and it uses a leak. If the valve between right chamber and right atrium does not close completely, blood shoots back in a jet, and the speed of the jet shows the pressure difference that drives it. The rule is the one of Lecture 5 §2: four times the square of the speed, in m/s, gives the difference in mmHg. The review calls a raised pressure likely above 3.4 m/s [Kovacs et al. 2024, Diagnostic algorithm] and gives an intermediate probability between 2.9 and 3.4 m/s [Kovacs et al. 2024, Diagnostic algorithm], which further signs in the images can raise.

With 3.1 m/s, the patient lies in the middle range. The jet means a pressure difference of 38 mmHg. With an assumed 5 mmHg in the right atrium, and if the valve towards the lung is not narrowed, the highest pressure in the artery of the lung is about 43 mmHg. This is the peak of the beat. The limit of 20 mmHg refers to the mean, and the jet does not give it directly.

> **Calculation.** Pressure in the artery of the lung from the jet: 4 × 3.1² = 38 mmHg between the right chamber and the right atrium; + 5 mmHg assumed in the atrium = 43 mmHg

The review adds that errors of ultrasound in both directions are quite common [Kovacs et al. 2024, Diagnostic algorithm]. It recommends the catheter if useful information or a consequence for the treatment is to be expected [Kovacs et al. 2024, Diagnostic algorithm]. This is mostly the case with a high probability, or with an intermediate one in patients with certain risk factors or related diseases [Kovacs et al. 2024, Diagnostic algorithm].

**To remember.** The catheter answers two questions, how high the pressure is and whether the lung or the left heart is the cause. A method that estimates only the mean pressure can replace it for the first question at best.

### Signs of the flow, without a model

If the pressure in the artery of the lung is raised, the artery widens and the blood swirls in it. MRI shows both. Two studies read such signs from MRI images, and a third let a network judge films of ultrasound. All three compared the result with the catheter. None of them has to assume a lowest pressure, because the link between image and pressure, or between image and disease, was learned from other patients.

**A formula from two measured quantities.** Dantoing et al. measured 32 patients of one hospital in 2020 to 2022, with a median of three days [Dantoing et al. 2026, Analysis group] between MRI and catheter. From the first 22 they derived a formula. It contains the largest area of the artery and a measure of the twisting flow in the right chamber [Dantoing et al. 2026, Multivariate estimation models for mPAP and sPAP, ‘Multiple linear regression models’]. The last ten patients [Dantoing et al. 2026, Study population] were kept for the test. In them, the mean difference from the catheter was only 0.4 mmHg. The limits of agreement, between which about 95% of the single differences are expected, were about −14 and +14 mmHg [Dantoing et al. 2026, Multivariate estimation models for mPAP and sPAP, ‘Bland-Altman bootstrap analysis’]. With ten patients, these limits are themselves uncertain. The 95% interval of the lower one reaches from about −20 to −3 mmHg [Dantoing et al. 2026, Multivariate estimation models for mPAP and sPAP, ‘Bland-Altman bootstrap analysis’], that of the upper one from 8 to 18 mmHg. The authors call the agreement strong for the size of the group [Dantoing et al. 2026, Estimation of pulmonary artery pressure in MRI] and the method promising [Dantoing et al. 2026, Limitations of the study].

> **Calculation.** Limits of agreement in the ten patients: Published: −13.63 to +14.38 mmHg; Width 28.0 mmHg ÷ 3.92 = 7.1 mmHg standard deviation

**The lifetime of a vortex.** At raised pressure a vortex forms in the artery of the lung, and the higher the pressure, the longer it lasts within the beat. Abdula et al. looked for it by eye and turned its duration into a mean pressure with a fixed formula [Abdula et al. 2025, Image analysis]. In 20 patients with a catheter examination they compared two types of scan. A stack of planes gave a mean difference of 0.6 mmHg with a standard deviation of 3.1 [Abdula et al. 2025, Comparison between estimated mPAP by CMR and RHC]. A scan of the whole volume at once gave 1.1 ± 4.6 mmHg [Abdula et al. 2025, Comparison between estimated mPAP by CMR and RHC]. By our calculation this means limits of about −5 to +7 and −8 to +10 mmHg.

> **Calculation.** Limits of agreement from mean and standard deviation: Stack of planes: 0.6 ± 1.96 × 3.1 = −5.5 to +6.7 mmHg; Whole volume: 1.1 ± 1.96 × 4.6 = −7.9 to +10.1 mmHg; Two readers, stack of planes: 0.3 ± 1.96 × 9.0 = −17.3 to +17.9 mmHg

These limits are narrower than those of the first formula, and they have two conditions. First, the formula cannot state a pressure below 16 mmHg. The patients were chosen accordingly, with catheter values above 16 mmHg [Abdula et al. 2025, Study participants]. Only two of the 20 had no raised pressure. The stack of planes classified all 20 correctly, and the whole volume called both patients without the disease ill and overlooked one ill patient [Abdula et al. 2025, Diagnostic differentiation of pulmonary hypertension]. Second, the answer depends on the reader. This was examined in 20 patients of another group, mostly with moderate values. Two readers of the stack of planes differed with a standard deviation of 9 mmHg [Abdula et al. 2025, Reproducibility analysis], three times as much as the method and the catheter. One of the 20 pictures in a beat corresponds to 3 mmHg. Between the scan and the catheter lay a median of 61 days [Abdula et al. 2025, Quantification of mPAP]. Three of the authors work for the manufacturer [Abdula et al. 2025, Contributor Information] of the scanner.

> **Calculation.** The lowest value and the step of the reading: No vortex, 0% of the beat: (0 + 25.44) ÷ 1.59 = 16.0 mmHg; One of 20 pictures, 5% of the beat: 5 ÷ 1.59 = 3.1 mmHg

Earlier studies disagree about the link itself. Dantoing et al. report that earlier studies of one group found it to be strong, while another study of patients with the disease found no significant one [Dantoing et al. 2026, Vorticity and helicity]. We hold none of these studies.

**Figure 1.** In single patients, an MRI reading may miss the catheter by up to about 7 to 14 mmHg, depending on the method. Each bar shows the range that is expected to contain 95% of the differences, and the mark in it the mean difference. The lowest bar compares two readers of the same images. *Simplified:* the bars are calculated from mean and standard deviation, except for the area and flow formula, whose limits are published. The groups have ten to twenty patients and are different, so the bars do not rank the methods.

Figure 1 can be read with the example in mind. If the method with the narrowest bar gives 20 mmHg, the catheter could show roughly anything from 13 to 25 mmHg, and with the formula of Dantoing et al. anything from 6 to 34.

**A network that reads ultrasound.** Xi et al. trained a network on films of one standard ultrasound view. It knows no flow equation and answers with ill or healthy, without a pressure. In a first test it separated the groups almost perfectly [Xi et al. 2026, Model performance, ‘Patient-level performance of the multi-level supervised mod…’]. Most persons without the disease in this study were clearly healthy by ultrasound and had no catheter [Xi et al. 2026, Study population], and they were younger, with a median age of 38 against 58 years. Age alone does not explain the result, because the separation was almost as good among 38 ill and 38 other persons [Xi et al. 2026, Sensitivity analyses] matched for sex and, less closely, for age. But in the whole test 65 ill persons and only six without the disease had a catheter [Xi et al. 2026, Sensitivity analyses]. A test with mostly clear cases says little about the doubtful ones (Xi et al. 2026).

The more useful test used 40 later patients, all with a catheter and with similar age and sex in both groups [Xi et al. 2026, Limitation]. The network recognised 21 of 24 ill patients and 13 of 16 without the disease. The 95% intervals reach from 73 to 100% for the first share and from 60 to 100% [Xi et al. 2026, Model performance, ‘Patient-level performance of the multi-level supervised mod…’] for the second. The decision is hardest in mild disease. In both tests together, 24 of 28 such patients [Xi et al. 2026, Comparison with conventional echocardiographic parameters for detecting mild PH] were recognised, and the network separated them from people without the disease better than the usual measures of ultrasound [Xi et al. 2026, Comparison with conventional echocardiographic parameters for detecting mild PH]. All patients came from one hospital with a special department for the disease. The authors name the selection of the patients and the small number of patients without the disease [Xi et al. 2026, Limitation] as limits.

> **Calculation.** Patients behind the two shares: 0.875 × 24 = 21 of 24 with the disease; 0.813 × 16 = 13 of 16 without it

| Method                              | Catheter patients in the test | Result                                                      | What it does not give                 |
|:------------------------------------|:------------------------------|:------------------------------------------------------------|:--------------------------------------|
| Area and twisting flow, formula     | 10                            | about −14 to +14 mmHg                                       | wedge pressure, resistance            |
| Vortex in a stack of planes, by eye | 20                            | about −5 to +7 mmHg                                         | the same, and pressures below 16 mmHg |
| Vortex in the whole volume, by eye  | 20                            | about −8 to +10 mmHg                                        | the same, and pressures below 16 mmHg |
| Network on ultrasound films         | 40                            | 21 of 24 ill found, 13 of 16 without the disease recognised | any pressure, the kind of disease     |

The review of 2024 judges such work in the same way. It calls MRI a promising candidate [Kovacs et al. 2024, Role of cardiopulmonary exercise testing and MRI in the diagnosis of PH], and states that a wider test is lacking [Kovacs et al. 2024, Role of cardiopulmonary exercise testing and MRI in the diagnosis of PH].

**To remember.** Read limits of agreement together with the group: who was included, how many were healthy, and who read the images. A small mean difference alone says nothing about one patient.

### A network in one healthy volunteer

The rivals above learned from patients with catheter values. A physics-informed network promises to do without them, because the pressure is to follow from the laws of flow. Jara et al. tried this in 2025 in one healthy volunteer [Pulmonary 1D PINN study 2025, 2.3. Implementation in a Clinical Case]. MRI gave the velocity at both ends of the main artery of the lung and its two branches. The network then filled in velocity, area, and pressure along the three vessels, so that the equations for the flow in elastic tubes were met approximately. The paper states that no pressure was prescribed at the ends [Pulmonary 1D PINN study 2025, 2.2. Physics-Informed Neural Networks] and calls itself a proof of concept [Pulmonary 1D PINN study 2025, 1. Introduction].

The flow does not contain the level of the pressure (see Lecture 5 §1). It must have entered elsewhere, and the way leads through the law that links the area of a vessel to the pressure in it, also called the tube law:

$$
p = p_0 + \beta\left(\sqrt{A} - \sqrt{A_0}\right).
$$

Here $p$ is the pressure, $A$ the area, and $\beta$ the stiffness of the wall. $A_0$ is the smallest area in the beat, and $p_0$ the pressure at this area, so $p_0$ is the lowest pressure. If these constants and the area at the ends are given, the pressure at the ends is given as well, before any training. The table shows where they came from.

| Quantity                     | Value                        | Source                                                                                                                               |
|:-----------------------------|:-----------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|
| Lowest pressure $p_0$       | 16 mmHg                      | assumed as the pressure around the vessels [Pulmonary 1D PINN study 2025, 3. Results]                                                |
| Growth of the area in a beat | 10%                          | the largest area measured, the smallest one estimated from it [Pulmonary 1D PINN study 2025, 2.3. Implementation in a Clinical Case] |
| Stiffness $\beta$             | from a wave speed of 4.0 m/s | measured from the delay between two places [Pulmonary 1D PINN study 2025, 2.3. Implementation in a Clinical Case]                    |

Two of the three are assumptions, and the calculation takes two lines. The area grows by 10%, its square root by 4.9%, and with the printed stiffness [Pulmonary 1D PINN study 2025, 2.3. Implementation in a Clinical Case] the pressure rises by 16.6 mmHg above the lowest value. The mean pressure of a beat is commonly estimated as the lowest pressure plus a third of this rise. The result is a highest pressure of 32.6 and a mean of 21.5 mmHg. The paper reports 16 to 32.5 mmHg [Pulmonary 1D PINN study 2025, 3. Results] and a mean of 21.5 mmHg [Pulmonary 1D PINN study 2025, 3. Results]. The formula reproduces both without a network.

> **Calculation.** The volunteer without a network: Stiffness: 2.326 × 10⁶ Pa/m × √(3.82 × 10⁻⁴ m²) = 45.5 kPa; Highest pressure above the lowest: 45.5 kPa × (√1.10 − 1) = 2.22 kPa = 16.6 mmHg; Highest: 16 + 16.6 = 32.6 mmHg; Mean: 16 + 16.6 ÷ 3 = 21.5 mmHg

Of the 21.5 mmHg, 16 were put in as an assumption. This value is high for a healthy person. A healthy control in another modelling study, composed from the literature, has 8 mmHg as the lowest pressure [Colunga et al. 2023, Data extraction]. With 8 mmHg, the same scan and the same formula give a mean of 13.5 mmHg. The change of the area matters as well. With 5% instead of 10% the mean is 18.8 mmHg, and with 20% it is 26.8 mmHg. The authors write that 21.5 mmHg agrees with the range expected for healthy persons [Pulmonary 1D PINN study 2025, 3. Results]. By the limit of 20 mmHg, however, this healthy volunteer would have a raised pressure.

> **Calculation.** The volunteer with a lowest pressure of 8 mmHg: Mean: 8 + 16.6 ÷ 3 = 13.5 mmHg

> **Calculation.** Other changes of the area, lowest pressure 16 mmHg: 5%: 45.5 kPa × (√1.05 − 1) = 8.4 mmHg, mean 18.8 mmHg; 20%: 45.5 kPa × (√1.20 − 1) = 32.5 mmHg, mean 26.8 mmHg

**Figure 2.** The mean pressure follows the assumed lowest pressure one to one. The upper line shows the assumption of the paper, 16 mmHg, and the lower line 8 mmHg. The point is the published value. *Try:* move the third line with the slider, and see where it crosses the limit of 20 mmHg. *Simplified:* only the law of the wall is used, with the printed stiffness of the main artery, and the mean is the lowest pressure plus a third of the rise.

Figure 2 shows more than a weakness of one paper. With such a law, any method that obtains the pressure from the movement of the wall needs a level from outside, whether a formula or a network does the calculation.

Do the printed constants fit together?

In a tube with this law, the wave speed $c$ follows from the stiffness: $\beta\sqrt{A_0} = 2\rho c^2$, with the density $\rho$ = 1060 kg/m³ (cm3 §3 in the series on computational cardiovascular modelling). With the measured 4.01 m/s, the right side is 34.1 kPa. The printed $\beta$ gives 45.5 kPa, a third more. It would belong to a wave speed of 4.6 m/s. The formula for $\beta$ contains a factor of 4/3 for a wall that keeps its volume, and the formula for the wave speed leaves it out.

With the stiffness that fits the measured speed, the pressure rises by 12.5 mmHg and the mean is 20.2 mmHg. The conclusion stays the same: the assumed 16 mmHg are then an even larger part of the result.

> **Calculation.** The volunteer with the stiffness that fits the wave speed: 2 × 1060 kg/m³ × (4.01 m/s)² = 34.1 kPa; 34.1 kPa × (√1.10 − 1) = 12.5 mmHg; Mean: 16 + 12.5 ÷ 3 = 20.2 mmHg

The wave speed itself is delicate. It comes from a delay of 15.5 ms over 62 mm, and the pictures of the scan are 26 ms apart. The delay was read from interpolated curves. An error of 5 ms in either direction would give 3.0 or 5.9 m/s.

> **Calculation.** Time between two pictures: 0.89 s ÷ 34 = 26 ms

**To remember.** If a stiffness was calculated from a wave speed, put it back into the formula for the wave speed. If another speed comes out, two formulas were mixed.

A network can add something to the formula. Between the ends of the vessels it fills in values that agree with the flow equations. If the area were known from the images only with errors, the flow could correct it. The paper does not report the result of the formula beside that of the network. It names the missing pressure measurement [Pulmonary 1D PINN study 2025, 4. Discussion] as a limit, says that the use in the disease has not been explored [Pulmonary 1D PINN study 2025, 4. Discussion], and asks for a comparison with the catheter.

**To remember.** Before you credit a network with a pressure, put its assumptions into the simplest formula. If the formula gives the same value, the network has added nothing to it. The value is then as good as the numbers that were put in, so ask which of them were measured.

### Back to the decision

In the patient, the wave speed of 6 m/s and the 10% growth of the area give a rise of 28 mmHg. The stiffness is calculated here directly from the wave speed. For the volunteer, this way gives a quarter less than the printed value, as the closed box above explains. The mean pressure is 17 mmHg if the lowest is 8, and 23 mmHg if the lowest is 14. The limit of 20 is reached at 11 mmHg. Nobody has measured this number.

> **Calculation.** Height of the pressure rise in the patient: Stiffness: 2 × 1060 kg/m³ × (6 m/s)² = 76.3 kPa; 76.3 kPa × (√1.10 − 1) = 3.73 kPa = 28 mmHg

> **Calculation.** Mean pressure of the patient for two lowest pressures: 8 mmHg: 8 + 27.9 ÷ 3 = 17 mmHg; 14 mmHg: 14 + 27.9 ÷ 3 = 23 mmHg; Limit reached at 20 − 27.9 ÷ 3 = 11 mmHg

Ultrasound could supply it. If the highest pressure is 43 mmHg, the lowest is 43 minus 28, or about 15, and the mean about 25 mmHg. This combination is our own suggestion, and we have found no test of it. It rests on several uncertain numbers, among them the growth of the area and the assumed pressure in the right atrium. Two others show how much this matters. A jet read as 2.9 or as 3.3 m/s gives 20 or 30 mmHg. The wave speed enters with its square: with 5 or 7 instead of 6 m/s, the mean is 31 or 18 mmHg. In a stiff artery, the height of the rise needs as much care as the level.

> **Calculation.** Mean pressure with the level from ultrasound: Lowest: 43.4 − 27.9 = 15.5 mmHg; Mean: 15.5 + 27.9 ÷ 3 = 25 mmHg; Jet read as 2.9 m/s: 20 mmHg, as 3.3 m/s: 30 mmHg

> **Calculation.** Mean pressure for two other wave speeds: 5 m/s: rise 19.4 mmHg, mean 43.44 − 2 × 19.4 ÷ 3 = 31 mmHg; 7 m/s: rise 38.0 mmHg, mean 43.44 − 2 × 38.0 ÷ 3 = 18 mmHg

For the patient this means that no scan in this section settles the question. Her estimate of 25 mmHg lies nearer to the limit than most of the methods can resolve. More important, even an exact mean pressure would leave open whether the lung or the left heart is the cause. The scans can raise or lower the suspicion. Whether the examination is worthwhile depends on her other diseases, her risk factors, and what would follow from the result.

A network would have to show its value in the following way: patients with a suspicion, MRI and catheter within a few days, and three estimates from the same scan, by the flow signs, by the formula, and by the network. On 29 December 2026 we held no study of the artery of the lung that compares a physics-informed network with a catheter.

**To remember.** An estimate settles a decision only if its limits, found in patients like this one, are narrower than its distance from the threshold, and only if the threshold is the whole question.

## 2. One ventricle

**In short.** Some children are born with only one usable pumping chamber. After the last operation, the blood of the body flows through the lungs without a pump. Simulations are used to plan this connection. In a retrospective study without random assignment, patients whose connection was planned with a simulation had a slightly lower venous pressure early afterwards. No difference in serious events was found within five years. A network for the connection reached an error of 6 to 7%, tested on shapes that it had already seen.

In the healthy heart, the right chamber drives the blood through the lungs and the left one through the body. If one of them is missing or too small, the remaining chamber has to serve the body. In the Fontan circulation, surgeons therefore connect the two large veins of the body directly to the arteries of the lungs. The upper and the lower vein meet in a junction like a crossroads, the total cavopulmonary connection. The operation has succeeded widely: many centres report that more than 90% of the patients are alive after ten years [Benli et al. 2026, Introduction]. But nothing pumps the blood through the lungs any more. The pressure in the veins has to do it, and the circulation remains very sensitive to a venous pressure that is too high [Benli et al. 2026, Introduction].

Two questions about the shape of the junction can be put to a model before the operation. How much pressure is lost in it? And do both lungs receive blood from the liver?

### Loss of energy, measured with a catheter

The first question is usually put as the power loss, the energy that the blood loses per second between the veins and the arteries of the lungs. Divided by the flow, it is a pressure difference. Few values measured in patients [Dahshi et al. 2026, Background] were available, and most came from simulations. Dahshi et al. measured it in 2026 in 20 children with a catheter inside the MRI scanner, so that pressure and flow were recorded together. The children were under general anaesthesia [Dahshi et al. 2026, Interventional CMR data collection] and ventilated, so the values may differ in children who are awake. They found 17.5 ± 10.8 mW [Dahshi et al. 2026, Patient demographics].

Seventeen of the children had a small opening, left on purpose between the connection and the atrium. It lets some blood bypass the lungs, which lowers the venous pressure and also the oxygen content. In nine children the opening was closed with a balloon for a test. The loss, corrected for flow and body size, fell from 0.27 to 0.13 [Dahshi et al. 2026, Patient demographics].

This does not have to mean that the opening wastes energy by friction. The usual formula adds up the energy that flows in from the veins and subtracts the energy that flows out to the lungs. Blood that leaves through the opening is missing in the second sum and is counted as lost. The authors warn that the formula may mislead [Dahshi et al. 2026, Discussion] for this reason. From the mean pressures and flows [Dahshi et al. 2026, Heart volumetrics and circulatory system hemodynamics] of the paper we obtain a loss of 19 mW. By our calculation, the larger part of it belongs to blood that is missing on the way to the lungs. A test closure and a second number of the paper are discussed in the box.

> **Calculation.** Power loss from the mean values of the 20 children: In: 18.3 mL/s × 15.0 mmHg + 24.9 × 14.6 = 638 mL/s × mmHg; Out: 15.1 × 14.1 + 20.3 × 13.9 = 495; Difference 143 × 0.1333 mW = 19 mW; The energy of motion is left out

> **Calculation.** The part of the missing blood: In 43.2 mL/s, out to the lungs 35.4 mL/s: 7.8 mL/s are missing; They carry 7.8 × 14.0 mmHg = 109 mL/s × mmHg = 14.5 mW; Left for the junction: 19.06 − 14.54 = 4.5 mW, a pressure difference of 0.8 mmHg; If this difference were 0.5 mmHg smaller or larger, the missing blood would still be 90 or 66% of the loss

A narrow connection was linked to a larger loss, but only modestly. Its width explained about a quarter of the variation [Dahshi et al. 2026, Discussion] between the 20 children. In the nine children after the closure, the link was about as strong but not significant [Dahshi et al. 2026, Patient demographics]. With so few children, this does not mean that there is none.

How large is the share of the missing blood?

The test closure supports the direction. In the mean values of the nine children, the loss fell from 23.4 to 13.8 mW, or by 41%, although some blood was still missing in the measurement. An exact share cannot be derived from mean values. The paper contains a number that is easily taken for it: the flow through the opening goes along with 46.5% of the variation [Dahshi et al. 2026, Discussion] of the corrected loss between the children. The paper also words it as a share of the loss, but it describes how the children differ.

> **Calculation.** The nine children before and after the test closure: Before: 19.7 × 15.2 + 25.6 × 14.9 − 14.7 × 14.4 − 20.7 × 14.2 = 175 mL/s × mmHg = 23.4 mW; After: 19.5 × 15.6 + 25.6 × 15.3 − 17.6 × 14.2 − 24.1 × 14.2 = 104 mL/s × mmHg = 13.8 mW; 1 − 13.8 ÷ 23.4 = 41%; Still missing after the closure: 45.1 − 41.7 = 3.4 mL/s

**To remember.** If a power loss is reported for a Fontan circulation, ask first whether there is an opening to the atrium. The usual formula counts blood that leaves through it as lost energy.

### Operations planned with a simulation

The second question, the blood of the liver, is important for a reason that has nothing to do with energy. If one lung does not receive this blood [van Bakel et al. 2018, Single Ventricle Circulation and Pulmonary Arteriovenous Malformations], abnormal short circuits between its arteries and veins can form, and blood passes without taking up oxygen. The likely reason is a substance from the liver.

Van Bakel et al. described such a patient in 2018, a woman of 18 years with an oxygen saturation of 82%. A flow simulation was adjusted to her measured flows and pressures. In it, the whole blood of the liver went to the left lung [van Bakel et al. 2018, Baseline Simulation Results], and the diseased right lung received none. Two operations were then simulated. The first sent on average 80% to the right lung [van Bakel et al. 2018, Simulation Results of the Surgical Options], the second 70% [van Bakel et al. 2018, Simulation Results of the Surgical Options], with smaller changes during the beat. The second was chosen and performed. Images afterwards showed blood of the liver in both lungs, and after 11 months the saturation had risen to 96% [van Bakel et al. 2018, Clinical Outcomes]. The simulation compared two operations before either was performed, which no measurement can do. It is one patient, and the other operation might have helped her as well.

The next step is a large group. Benli et al. reported 788 operations at four centres in Türkiye and Iraq. In the later years, a simulation helped to choose the width of the connection in 217 patients, and 179 were operated on without one. The simulation compared the planned width with one 2 mm larger and one 2 mm smaller, and it changed the plan in 42% of the cases [Benli et al. 2026, CFD-guided sizing subcohort (Era II)].

| Outcome                                           | With simulation                                                               | Without   | Judged by the study                                                           |
|:--------------------------------------------------|:------------------------------------------------------------------------------|:----------|:------------------------------------------------------------------------------|
| Venous pressure early after the operation, median | 14.2 mmHg [Benli et al. 2026, CFD-guided sizing subcohort (Era II)]           | 15.3 mmHg | significant                                                                   |
| Fluid around the lungs for a long time            | 11.9% [Benli et al. 2026, CFD-guided sizing subcohort (Era II)]               | 17.3%     | just significant                                                              |
| Blood clots within five years, hazard ratio       | 0.72 (0.41 to 1.26) [Benli et al. 2026, CFD-guided sizing subcohort (Era II)] | 1         | not significant                                                               |
| Serious events within five years                  |                                                                               |           | no difference found [Benli et al. 2026, CFD-guided sizing subcohort (Era II)] |

The patients were not assigned at random. Simulations were used only in the later years and for selected shapes [Benli et al. 2026, Discussion]. Even within these years they were the last 217 [Benli et al. 2026, Computational fluid dynamics], so the comparison group was mostly operated on earlier, and other parts of the treatment changed too. The study corrected for this as far as possible. Its authors call the simulation an aid for the decision [Benli et al. 2026, Discussion] and claim no causal effect. The shares with long-lasting fluid also leave a doubt, because a table of the paper counts fewer such patients than the two shares suggest (see §8). For blood clots, no difference was found, but the interval allows 59% fewer and 26% more.

**To remember.** The best evidence that we hold for simulations before a Fontan operation is one instructive patient and one large retrospective comparison with a small early difference. Neither shows that patients live longer or better with it.

### A network for the junction

The simulation of van Bakel et al. needed several days of computing [van Bakel et al. 2018, Present and Future Challenges] for a case. A network that knows many junctions could answer at once. Isaev et al. trained one in 2024 with simulated junctions, whose flow a solver had calculated from the Navier–Stokes equations for a steady flow [Isaev et al. 2024, 6. Conclusions]. Its input is the shape, described by a few radii, angles, and an offset, together with the pressures at the four ends. Its output is the flow through each end. On two sets of simulated junctions, a plain network had an average error of 8 and 10% [Isaev et al. 2024, 5. Results]. With a penalty for flows that do not add up to zero, the error was 6 to 7% [Isaev et al. 2024, 5. Results] on both. The networks were compared by their best error on the test cases [Isaev et al. 2024, 5. Results], which makes the errors look somewhat too small.

The error depends on how the test was built. One data set had 180 shapes with 64 calculations each [Isaev et al. 2024, 5. Results], the other 100 shapes with 50 combinations of pressures each [Isaev et al. 2024, 5. Results]. For the test, a fifth of all cases was drawn at random [Isaev et al. 2024, 5. Results], and as we read it not a fifth of the shapes. Practically every shape in the test had therefore been in the training, with other pressures. The error of 6 to 7% holds for new pressures in known shapes. For a new patient, whose shape is new, the paper gives no error. A fair test sets whole shapes aside. The same question arises whenever several cases come from one patient, and pn2 §7 in the series on physics-informed networks treats operators for new shapes.

> **Calculation.** Chance that a shape is new in the test: 50 cases for each shape, each with a chance of 20% to go into the test; All 50 in the test: 0.2⁵⁰ ≈ 10⁻³⁵

Three further points separate the network from the operating room. The junctions were flat. They were also rigid, with a steady flow, which the authors call the more limiting assumption [Isaev et al. 2024, 6. Conclusions]. They ask for a test with real patients [Isaev et al. 2024, 6. Conclusions]. The training pressures differ by at most 1.5 mmHg. The pressure lost in the junctions of the 20 children, about 0.8 mmHg by our rough calculation, lies within this range, but an error of 0.5 mmHg in a catheter reading would already change it by more than half. Finally, the outputs are four flows. The share of the liver’s blood that reaches each lung, the reason for the operation in the patient of van Bakel et al., is not among them.

> **Calculation.** Range of the training pressures: 100 Pa ÷ 133.3 = 0.75 mmHg; Largest difference: 200 Pa = 1.5 mmHg

A second learned model belongs to the same patients and to another vessel. Ryan et al. fitted a fast copy of a model of the body’s arteries to the measured flow of two patients with a Fontan circulation [Ryan et al. 2026, Methods] and compared the predicted pressure with an arm cuff. It says nothing about the junction or the lungs. For a patient, it would offer an estimate of the pressure in the arteries of the body, and the authors call it a proof of concept [Ryan et al. 2026, Discussion]. The method is explained in pn2 §5 and pn5 §6.

**To remember.** Similar shapes in training and test make a test easy. Ask whether whole shapes, or whole patients, were kept away from the training.

## 3. Radioactive particles for the liver

**In short.** In one treatment of liver tumours, small radioactive spheres are washed into the tumour through its artery. A simulation of the flow could help to choose the position of the catheter. In the only study of a physics-informed network that we hold, for one patient, the network failed without values from the finished simulation. With 1% of them two settings gave an accurate velocity, and the others needed 5 to 10%. Such a network replaces nothing yet, because the simulation must already exist.

The normal liver receives most of its blood from a vein that comes from the intestines, and a tumour of the liver mostly from the artery [Kotsifa et al. 2026, 2. Biological and Physical Principles of TARE]. Radioembolisation uses this difference. A doctor pushes a catheter into the artery of the liver and releases tiny spheres with a radioactive substance. The spheres are carried along by the blood and stick in the small vessels. Where they end up is decided by the anatomy of the vessels and the flow [Kotsifa et al. 2026, 2. Biological and Physical Principles of TARE]. Their radiation reaches on average 2.5 mm into the tissue [Kotsifa et al. 2026, 2. Biological and Physical Principles of TARE], so a wrong branch means a wrong place of treatment.

### The plan before the treatment

Today the plan rests on a rehearsal. Test particles are injected first, if possible from the same position of the catheter [Kotsifa et al. 2026, 4.3. \<sup\>99m\</sup\>Tc-MAA Simulation], and a scan shows where they went. It answers two questions: how much reaches the lungs, and how the rest is distributed in the liver. The dose is then calculated from this distribution.

That the dose should be planned for the tumour is supported by a randomised phase 2 trial. Patients with locally advanced hepatocellular carcinoma, a cancer that starts in the liver itself, received either a dose calculated for the tumour or a standard dose for the treated lobe of the liver. The tumour responded in 71% instead of 36% [Kotsifa et al. 2026, 4.5. Dosimetry], and the median survival was 26.6 instead of 10.7 months [Kotsifa et al. 2026, 4.5. Dosimetry]. We know the trial only from a review, which gives neither the number of patients nor an interval. The trial changed the dose together with its planning, so it does not show how much an accurate prediction of the distribution contributes.

The rehearsal is imperfect. The test particles have another shape and size than the spheres, and the catheter may lie a little differently the second time. The review nevertheless calls this way of planning the most widely tested one [Kotsifa et al. 2026, 4.5.3. Partition Model]. It is the rival that a flow simulation has to beat.

What a simulation could add is a comparison of positions of the catheter without a new injection. It needs the shape of the arterial tree, which a scan provides, and the conditions at the ends of its branches. A review of 2025 calls these conditions entirely unknown [Panneerselvam et al. 2025, Section 2.1.3 Patient-specific boundary conditions], although some studies measured the inflow by ultrasound [Panneerselvam et al. 2025, Section 2.1.3 Patient-specific boundary conditions], and states that such simulations have not yet guided a treatment [Panneerselvam et al. 2025, Section 3.1 Applications of CFD to radioembolization treatment planning].

### A network for one arterial tree

Taatizadeh et al. described a physics-informed network for one patient in a preprint of September 2026 (Taatizadeh et al. 2026). The tree has one inlet and 46 ends. First, a conventional program solved the Navier–Stokes equations for a steady flow in rigid vessels [Taatizadeh et al. 2026, 4. Discussion], without the pulsation of the heart, and gave the velocity and the pressure at about 105,000 points. The network then received the same equations, the conditions at the edges, and a share of the calculated points. It was tested at the remaining ones. The measure is $R^2$, the coefficient of determination: 1 means perfect agreement, and 0 means no better than the average velocity everywhere.

**Figure 3.** The networks needed between 1 and 10% of the solution that they were to replace, for an $R^2$ of about 0.95. Each line belongs to one type of network, and each point to one training. The dashed line marks 1%, the shaded range the 5 to 10% that the authors advise. *Simplified:* four of the settings in the paper, one velocity component, one patient, and one training for each point.

Without any calculated point, the training ended close to a flow of zero. Zero velocity and constant pressure meet the equations inside the vessel and the condition at the wall perfectly. Only the inflow contradicts them, and it was not enough to lead the training away from this state [Taatizadeh et al. 2026, Section 3.3 Failure mode below the data floor]. Together with the inflow, the equations do determine the flow. The training did not find it.

With 1%, two of the settings reached an $R^2$ of about 0.95 [Taatizadeh et al. 2026, 4. Discussion]: a plain network whose training only encourages the correct inflow, and a network with three bands of frequencies into which the inflow is built. Three others lay between 0.86 and 0.94. One failed with an $R^2$ of −0.02, after a short training [Taatizadeh et al. 2026, Section 3.3 Failure mode below the data floor]. The authors therefore advise 5 to 10% for a margin that does not depend on the type of network, and never less than 1% [Taatizadeh et al. 2026, 4. Discussion]. One per cent sounds like little. It is about 1,050 points, one in every cube of 1.3 mm.

> **Calculation.** Density of the given points: 1% of 105,284 = 1,053 points in 2,400 mm³; One point in 2.3 mm³, a cube of 1.3 mm; At 5%: 5,264 points, a cube of 0.8 mm

For the treatment, the place of the spheres counts. The authors calculated the distribution of the spheres from both flows, with the network that had received 20% of the points. The mean dose and the volumes of tissue above given doses agreed within 2.4% [Taatizadeh et al. 2026, Section 3.4 Absorbed-dose comparison], and the activity in the tumour within 5.6% [Taatizadeh et al. 2026, Section 3.4 Absorbed-dose comparison]. A different network with only 0.1% of the points missed 59% of the flow [Taatizadeh et al. 2026, Section 3.4 Absorbed-dose comparison]. For 1%, the paper gives no distribution of the dose.

### What the network is needed for

The given points are part of the solution. For this patient, the program had calculated all 105,000 values and the flow through all 46 ends before the training began. The training took hours to days [Taatizadeh et al. 2026, Section 2.5 Loss formulation and training] on one graphics processor, and the program hours [Taatizadeh et al. 2026, Section 2.6 Reference data and accuracy metrics] on a computer that the paper does not name. The network trained with 20% of the points then answers in two seconds [Taatizadeh et al. 2026, Section 3.1 Matched-budget comparison] on an ordinary processor with four cores. Its speeds differ from the simulation by 0.64% of their range on average [Taatizadeh et al. 2026, Section 3.1 Matched-budget comparison]. In the part around the first branching, however, the error is 2.4 to 3.0% [Taatizadeh et al. 2026, 4. Discussion], and the authors call it the most relevant one for the dose [Taatizadeh et al. 2026, 4. Discussion]. The answer is fast, but the stored solution could be read at once as well.

The rival with the same inputs is an interpolation between the given points, without any equation. The paper does not report one. With one point in every 1.3 mm, it might do well in the wide branches and badly in the narrow ones, but this is a guess of ours and was not calculated.

A network would be useful if it answered for a new position of the catheter or for other conditions at the ends. The authors name this transfer [Taatizadeh et al. 2026, 4. Discussion] as the condition for a use during the treatment. It was not tested. They also name the largest gap in the simulation itself: all 46 ends had the same pressure of zero, and replacing this assumption is their most important next step [Taatizadeh et al. 2026, 4. Discussion]. A network trained on this simulation inherits the assumption, and the agreement between the two cannot reveal it. Only a comparison with a measured distribution could, for example with a scan after the treatment, which shows where the spheres really went [Kotsifa et al. 2026, 4.5.4. Voxel-Based Dosimetry and Post-Treatment Verification]. For a conventional simulation, the preprint cites one such comparison with an agreeing result [Taatizadeh et al. 2026, 1. Introduction].

**To remember.** A network that needs part of the solution fills it in. In this study 1 to 10% was enough for the velocity, depending on the network. For the dose, agreement was shown with 20% only. Ask what the network can do that the finished solution cannot.

## 4. Veins and small vessels

**In short.** Veins are soft and can collapse, so pressure and area are linked differently than in arteries. Among the papers we hold, no learned model of the flow in a vein was compared with an independent measurement. For the smallest vessels, we hold only a review of experiments in mice.

An artery is round because the pressure inside is much higher than outside. In a vein the difference is a few mmHg, and if it becomes negative, the vein flattens. The formula of §1 cannot describe this. Classical models use a law with two powers of the area, of which 10 and −1.5 [ICACT blood-flow PINN 2024, II. METHODS] are common values for veins. It has a consequence for the pulse wave: when the open area has fallen to 72%, the wave runs only half as fast. The blood can then be faster than the wave, and a model needs other conditions at its ends. The laws and their waves are treated in cm3 §6 in the series on computational cardiovascular modelling.

> **Calculation.** Wave speed of a vein with the exponents 10 and −1.5: Speed² is proportional to 10 a¹⁰ + 1.5 a⁻¹·⁵, with a the share of the open area; a = 1: 11.5; a = 0.72: 2.83; √(2.83 ÷ 11.5) = 0.50

One conference paper of 2024 writes this law for veins into a physics-informed network. Its test, however, is an artery of the neck [ICACT blood-flow PINN 2024, An arterial tree with branches：], with the law for arteries, and the curves are compared with another model by eye. A second paper, on circulatory shock, describes a framework with a network for the return of the blood through the veins and states that none was built or tested [Circulatory shock framework 2026, 3.3. Physics-Informed Neural Networks for Inverse Modeling]. Patel et al. applied a network that sharpens flow images to a large vein of the brain [Patel et al. 2024, Discussion] of one healthy volunteer, and the result was judged by eye. On 29 December 2026 we held no learned model of the flow in a vein that was compared with an independent measurement, and the simple rival, a classical one-dimensional model with the law for veins, has no tested competitor. Clots in veins are the subject of a series of their own, the series on thrombosis, which begins with t1.

The smallest vessels are too many to be drawn one by one. Classical models treat the tissue as a sponge through which the blood seeps. Such models of the heart muscle were difficult to adjust to a person and had not been applied to patients [Montino Pelagi et al. 2024, Introduction] in their first form. A review describes networks that reconstruct the flow of the fluid around brain vessels in living mice [Ahmadi et al. 2025, Section 2.1 Method Illustrated], from particles followed under a microscope. It gives no error against an independent measurement, and we do not hold the original papers. For decisions about patients, nothing follows from this yet. The flow through the smallest vessels of the heart, where a decision depends on it, is treated in Lecture 4 §1.

**To remember.** In the papers we hold, no learned model of the flow in a vein was compared with an independent measurement. If one is offered, ask for a test in which the vein collapses, and for the classical model beside it.

## 5. Summary

**In short.** In the lung, readings of MRI flow signs have been compared with the catheter in small groups, and the physics-informed network has not. Its published value follows from an assumed lowest pressure. For children with one ventricle, simulations are used to plan operations. In a retrospective study, the venous pressure early afterwards was slightly lower with a simulation, which may have other causes. For the liver, the only network that we hold needed part of the finished simulation. For veins we hold no learned model of the flow that was compared with an independent measurement.

- **The decision in the lung.** Raised pressure means a mean above 20 mmHg, by catheter. The catheter also shows whether the lung or the left heart is the cause. None of the methods tested here estimates this from a scan.
- **Flow signs against the catheter.** Limits of agreement of about −14 to +14 mmHg for a formula with area and twisting flow (10 patients), and by our calculation about −5 to +7 and −8 to +10 mmHg for the lifetime of a vortex (20 patients). Two readers of the same images differed by more.
- **A network on ultrasound films.** In 40 later patients of the same hospital, 21 of 24 with the disease and 13 of 16 without it were recognised, and in two tests together 24 of 28 with mild disease. It gives no pressure.
- **The healthy volunteer.** The network reported a mean of 21.5 mmHg. The law of the wall with the same assumptions gives the same value, and 13.5 mmHg with a lowest pressure of 8 instead of 16 mmHg. The pressure was not measured.
- **Power loss with one ventricle.** Measured by catheter in 20 children, it was 17.5 ± 10.8 mW. The usual formula also counts blood that leaves through an opening to the atrium, by our calculation from mean values the larger part.
- **Planned operations.** In one patient, a simulation showed that one lung received no blood from the liver, and helped to choose the operation. In a retrospective comparison of 396 patients, the early venous pressure was 14.2 with and 15.3 mmHg without a simulation. No difference in serious events was found within five years.
- **A network for the junction.** An error of 6 to 7% on simulated junctions, for shapes that were also in the training. The error for a new shape is not reported.
- **A network for the liver.** Without values of the finished simulation the training failed. For the velocity, 1% of them was enough in two settings, and the authors advise 5 to 10%. For the dose, agreement was shown with 20% only. New positions of the catheter were not tested.
- **Veins and small vessels.** In the papers we hold, no learned model of the flow in a vein was compared with an independent measurement.

## 6. Open questions

- **Does a flow model add anything to the flow signs in the lung?** Both could be calculated from the same scans of patients who also have a catheter examination. We found no study that does it.
- **Where can the lowest pressure come from without a catheter?** Ultrasound gives a value for the peak of the beat in patients with a leaking valve. Whether the combination with the area from MRI is better than ultrasound alone is untested.
- **Can a scan show the cause?** The wedge pressure separates the lung from the left heart. The size and the filling of the left atrium contain a hint, but the studies of this lecture did not estimate it.
- **How accurate are predictions of an operation with one ventricle?** The simulation is made before and the result is seen afterwards, so the comparison is possible. It would need the predicted and the measured share of the liver’s blood in many patients.
- **Does planning with a simulation help the patients?** The retrospective study cannot separate it from other changes in the same years. A random assignment, or a start at different times in different hospitals, could.
- **Can a network for the liver transfer to a new position of the catheter?** This is the point at which it would replace a simulation. The test would be a set of positions kept away from the training, with an interpolation as the rival.
- **Which conditions hold at the ends of the arterial tree of the liver?** A scan after the treatment shows the distribution of the spheres. It could be used to adjust these conditions, if some patients are kept aside for the test.

## 7. Check yourself

**Explain**

1.  A program calculates a mean pressure of 17 mmHg in the artery of the lung from an MRI scan, without a catheter and without ultrasound. From where can the level come?
2.  Why does a catheter examination remain useful even if a scan gave the exact mean pressure?
3.  The network for the liver was trained without data, only with the equations and the condition at the inlet, and it predicted almost no flow. Why could the training end there, although this is not the solution?

**Estimate**

4.  In another patient, the wave speed in the artery of the lung is 5 m/s, the area grows by 15% in a beat, and the lowest pressure is assumed to be 10 mmHg. Calculate the mean pressure. What changes if the lowest pressure is 12 mmHg?
5.  A vortex is visible during 30% of the beat. Which mean pressure follows from the formula of Abdula et al.? How much does one picture more or less change it?
6.  A junction without an opening loses 6 mW at a flow of 40 mL/s. Which pressure difference is this?

**Diagnose**

7.  A network separates ill and healthy persons almost perfectly. The ill are patients of a special hospital, the healthy are younger volunteers. What do you ask?
8.  A network for the Fontan junction has an error of 3% on 1,000 test cases. The 5,000 cases come from 50 shapes and were divided at random. What does the 3% mean?
9.  Patients whose operation was planned with a simulation had a lower venous pressure. Which other explanations are possible?

**Decide**

10. For a patient like the one in the example, an MRI method with limits of −14 to +14 mmHg gives a mean of 18 mmHg. A colleague says: “Below 20, so no catheter is needed.” What do you answer?
11. A clinic is offered the network for the liver, with the argument that it calculates the flow in two seconds. Which two questions decide?

**Research**

12. Design a study that shows whether a physics-informed network improves the estimate of the mean pressure in the lung. Name the rivals, the reference, and what has to be fixed in advance.

Answers

1.  Not from the flow. Either a lowest pressure was assumed, or the program was adjusted to catheter values of other people and gives a value typical for such images. In the first case one asks for the assumed value, in the second for the group.
2.  The mean pressure defines the disease but does not show the cause. The wedge pressure separates a disease of the lung vessels from a disease of the left heart, and with the flow one obtains the resistance. The treatment depends on both.
3.  A flow of zero with constant pressure meets the equations and the condition at the wall. Only the inflow contradicts it. If this contradiction weighs little in the training, or lies far from most of the points, small steps do not lead away from the state. The training loss is high there, but it hardly falls in the nearest directions.
4.  Stiffness: 2 × 1060 × 5² = 53,000 Pa. The square root of the area grows by 7.2%, so the rise is 3,836 Pa, or 29 mmHg. The mean is 10 + 9.6 = 19.6 mmHg. With 12 mmHg it is 21.6 mmHg and lies on the other side of the limit.
5.  (30 + 25.44) ÷ 1.59 = 35 mmHg. With 20 pictures in a beat, one picture is 5% and changes the result by 3 mmHg.
6.  0.006 W ÷ 0.00004 m³/s = 150 Pa, or 1.1 mmHg. It is a small difference in absolute terms, and a catheter would have to measure both sides very accurately.
7.  Whether the network recognised the disease or the age and the way the images were taken. One asks for a test in which all persons were sent for the same suspicion and all had a catheter. In the example of §1, the values were lower in such a group.
8.  It is the error for new pressures in known shapes. With 100 cases for each shape, every shape is almost certainly in the training. For a new patient one needs a test with whole shapes kept aside.
9.  The simulated patients were operated on later and had selected shapes, and other parts of the care had changed. The surgeons may also have had more experience. The study corrected for the year and the centre, but only for what was recorded. In addition, several outcomes were compared, and only some differed.
10. The catheter could show anything from 4 to 32 mmHg. The value lies 2 mmHg from the limit, so it does not settle the question. It also does not show the cause. The decision depends on the whole picture, for example on the jet, her other diseases, and the consequences of a result.
11. First, whether the network answers for a new patient or a new position of the catheter without a new simulation. If not, the simulation is the real cost, and it takes hours. Second, whether the predicted distribution was compared with a scan after the treatment. Agreement with the simulation cannot show errors that both share.
12. One possible design: patients with a suspicion of a raised pressure, all of them with MRI and catheter within a few days, whatever the scan shows. The rivals are ultrasound, a flow sign such as the vortex, the law of the wall with the same constants as the network, and the same mean value for everyone. The reference is the mean pressure by catheter, read without knowledge of the scan. Fixed in advance are the number of patients, chosen so that a network that is truly better has a high chance to pass, the source of the lowest pressure and of the stiffness, the main measure, for example the mean absolute error, and a margin. The network has to be better than the best rival by more than the margin, with an interval over the patients that excludes smaller gains. Every value that comes from the catheter is kept away from the network. Patients without a raised pressure must be well represented. A second hospital shows whether the result holds elsewhere.

## 8. Limits of the evidence

**In short.** The strongest comparisons with a catheter in this lecture have 10 to 40 patients and come from single centres. The physics-informed networks treated here were compared with simulations or with typical values, and never with a measurement in the lung, the Fontan junction, or the liver.

- **The calculations are illustrations.** The patient is made up. The mean pressure as the lowest plus a third of the rise is a rule of thumb. The law of the wall is the one of the paper and has one stiffness for the whole beat.
- **The limits of agreement are partly ours.** For Abdula et al. they were calculated from mean and standard deviation, with the usual factor of 1.96. We read the value after ± as a standard deviation. The paper says so for its averages and for the two readers, and not separately for the catheter. With 20 patients, such limits can be wrong by several mmHg.
- **The split of the power loss is ours.** It uses mean values of pressure and flow, although the loss is a product in each child. The total of 19 mW differs from the published 17.5 mW. The amount of missing blood is a difference of measured flows and carries their errors.
- **Missing records.** Benli et al. left out 383 of 1,171 patients [Benli et al. 2026, Study design and population], mostly because records were incomplete.
- **A count that does not fit.** The shares of patients with long-lasting fluid in the study of Benli et al. leave a doubt. As plain shares of the two groups they would be about 57 patients, [Calculation: Patients with long-lasting fluid: 11.9% of 217 = 26, and 17.3% of 179 = 31; Together 57] but a table of the paper counts 38 in all 396 patients [Benli et al. 2026, Early postoperative outcomes]. The table counts only drainage for more than 14 days [Benli et al. 2026, Early postoperative outcomes], whereas the methods also include treatment beyond the usual drainage [Benli et al. 2026, End-points and definitions]. The shares of the two groups may follow the wider definition or be weighted, but the paper does not explain the difference (Benli et al. 2026).
- **Guideline.** We hold only the database record of the European guideline of 2022, without its limits. All limits for the lung come from the review of Kovacs et al., whose first author also worked on the guideline.
- **Preprint and demonstrations.** The study of the liver had no completed peer review in the version that we read. The studies of the volunteer, the junction, and the liver test methods of their own authors.
- **Not treated.** Clots in the lung, repaired heart defects with two ventricles, valve diseases of children, and the vein that leads to the liver. We searched for them in the texts that we hold and found no learned flow model with a result to report.

**To remember.** Take the questions from this lecture and not the limits. A limit for a diagnosis or a treatment has to be read in the guideline that is valid at the time.

Table of evidence

| Result                                                  | Source                           | Kind of evidence                                                    | Cases and check                              |
|:--------------------------------------------------------|:---------------------------------|:--------------------------------------------------------------------|:---------------------------------------------|
| Definition and diagnosis of raised pressure in the lung | Kovacs et al. 2024               | review by an international expert group                             |                                              |
| Mean pressure from area and twisting flow               | Dantoing et al. 2026             | formula fitted to catheter values, prospective, one hospital        | 22 patients for the formula, 10 for the test |
| Mean pressure from the lifetime of a vortex             | Abdula et al. 2025               | reading by eye with a fixed formula, prospective                    | 20 patients with a catheter, 45 analysed     |
| Ultrasound films                                        | Xi et al. 2026                   | learned program without flow equations, retrospective, one hospital | 40 later patients with a catheter            |
| Pressure in the lung from MRI                           | Jara et al. 2025                 | network, compared with normal values only                           | 1 healthy volunteer                          |
| Power loss with one ventricle                           | Dahshi et al. 2026               | measurement with a catheter in the scanner, retrospective selection | 20 children, 9 with a test closure           |
| Part of the loss through missing blood                  | ours                             | calculation from the mean values of the paper                       | the same 20 children                         |
| Revision of a Fontan connection                         | van Bakel et al. 2018            | simulation before, images after the operation                       | 1 patient, 11 months                         |
| Width of the connection with a simulation               | Benli et al. 2026                | retrospective comparison, weighted                                  | 217 patients with, 179 without               |
| Flow in the junction                                    | Isaev et al. 2024                | network against the solver that supplied the data, division by case | 100 and 180 simulated shapes                 |
| Arteries of patients with one ventricle                 | Ryan et al. 2026                 | operator, arm cuff                                                  | 2 patients                                   |
| Planned dose in the liver                               | Kotsifa et al. 2026              | review, quotes a randomised trial                                   |                                              |
| Flow in the arteries of the liver                       | Taatizadeh et al. 2026, preprint | network against the solver that supplied part of the data           | 1 patient                                    |
| Law for veins in a network                              | conference paper of 2024         | network against another model, by eye, in an artery                 | 1 simulated case                             |

**To remember.** Look for the rows that compare an estimate with a catheter. They belong to methods without a flow equation. None of them is a physics-informed network.

## Further reading

- Kovacs et al. (2024): how a raised pressure in the lung is defined and examined, step by step (Kovacs et al. 2024).
- Abdula et al. (2025): short, with pictures of the vortex and an honest comparison of two readers (Abdula et al. 2025).
- Jara et al. (2025): the network for the volunteer, with all constants needed to repeat the calculation of §1 (Pulmonary 1D PINN study 2025).
- Van Bakel et al. (2018): the most readable account of a planned operation, from the scan to the follow-up (van Bakel et al. 2018).
- Dahshi et al. (2026): the measured power loss and the discussion of its definition (Dahshi et al. 2026).
- Taatizadeh et al. (2026): a careful study of how much data a physics-informed network needs (Taatizadeh et al. 2026).
- Related lectures: Lecture 5 §1 for shape, height, and level of a pressure, cm3 for the law of the wall and pulse waves, pn2 §7 for operators and new shapes, and Lecture 8 for the measurement of flow by MRI.

## References

- Abdula et al. 2025. Estimation of mean pulmonary artery pressure by cardiovascular magnetic resonance 4D Flow and compressed sensing. https://pmc.ncbi.nlm.nih.gov/articles/PMC12671403/
- Ahmadi et al. 2025. Physics-Informed Machine Learning in Biomedical Science and Engineering. https://arxiv.org/abs/2510.05433
- Benli et al. 2026. Outcomes of a Physiology-driven Extracardiac Fontan Strategy Incorporating Computational Fluid Dynamics: A Multicentre Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC13253576/
- Circulatory shock framework 2026. The Geometry of Circulatory Shock: A Conceptual Multi-Scale Lagrangian Framework for Physiology-Informed Hemodynamic Phenotyping. https://pmc.ncbi.nlm.nih.gov/articles/PMC13258238/
- CMBE2026. CMBE2026. https://compbiomed.net/wp-content/uploads/2026/06/CMBE2026Vol2.pdf
- Colunga et al. 2023. Parameter inference in a computational model of haemodynamics in pulmonary hypertension. https://pmc.ncbi.nlm.nih.gov/articles/PMC9974303/
- Dahshi et al. 2026. Direct assessment of total cavopulmonary connection power loss with interventional cardiac magnetic resonance in Fontan circulation. https://pmc.ncbi.nlm.nih.gov/articles/PMC13254671/
- Dantoing et al. 2026. Quantification of pulmonary arterial pressure with 4D flow cardiac MRI velocity mapping in patients with suspected pulmonary hypertension: Comparison with right heart catheterization. https://pmc.ncbi.nlm.nih.gov/articles/PMC13105347/
- De Florio et al. 2024. Quantification of total uncertainty in the physics-informed reconstruction of CVSim-6 physiology. https://arxiv.org/abs/2408.07201
- Humbert et al. 2022 (ESC/ERS guideline, abstract). 2022 ESC/ERS Guidelines for the diagnosis and treatment of pulmonary hypertension. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/36028254?resultType=core&format=json
- ICACT blood-flow PINN 2024. Physics-Informed Neural Networks for solving Blood Flows. http://icact.org/upload/2024/0208/20240208_finalpaper.pdf
- Isaev et al. 2024. Physically Informed Deep Learning Technique for Estimating Blood Flow Parameters in Four-Vessel Junction after the Fontan Procedure. https://www.mdpi.com/2079-3197/12/3/41/pdf?version=1708941397
- Kotsifa et al. 2026. Transarterial Radioembolization for Hepatocellular Carcinoma: Why, When, and How?. https://pmc.ncbi.nlm.nih.gov/articles/PMC13858389/
- Kovacs et al. 2024. Definition, classification and diagnosis of pulmonary hypertension. https://pmc.ncbi.nlm.nih.gov/articles/PMC11533989/
- Montino Pelagi et al. 2024. Modeling cardiac microcirculation for the simulation of coronary flow and 3D myocardial perfusion. https://pmc.ncbi.nlm.nih.gov/articles/PMC11554812/
- Panneerselvam et al. 2025. Towards Digital Twins for Optimal Radioembolization. https://arxiv.org/abs/2509.02607
- Patel et al. 2024. Super-Resolving and Denoising 4D flow MRI of Neurofluids Using Physics-Guided Neural Networks. https://pmc.ncbi.nlm.nih.gov/articles/PMC12476268/
- Pulmonary 1D PINN study 2025. Physics-Informed Neural Network for Modeling the Pulmonary Artery Blood Pressure from Magnetic Resonance Images: A Reduced-Order Navier–Stokes Model. https://pubmed.ncbi.nlm.nih.gov/41007622/
- Ryan et al. 2026. Physics-Informed Neural Operators for Parameter Inference in Multi-vessel Cardiovascular Networks. https://doi.org/10.1007/s10439-026-04219-1
- Taatizadeh et al. 2026. A Physics-Informed Neural Network Surrogate for Patient-Specific Hepatic Arterial Hemodynamics in Yttrium-90 Radioembolization: Network Architecture, Boundary-Condition Enforcement, and Data Efficiency. https://www.biorxiv.org/content/10.64898/2026.09.26.754555v1.full.pdf
- van Bakel et al. 2018. ORIGINAL ARTICLE. https://bloodflow.engin.umich.edu/wp-content/uploads/sites/165/2018/02/vanBakel-et-al-JCTR2018.pdf
- Xi et al. 2026. Single-view echocardiography-based deep learning for pulmonary hypertension detection: a multi-level supervised and explainable approach. https://pmc.ncbi.nlm.nih.gov/articles/PMC13654119/
