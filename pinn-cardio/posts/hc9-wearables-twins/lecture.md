# Blood pressure from wearables, and digital twins

Source: https://xserban.github.io/folia/pinn-cardio/posts/hc9-wearables-twins/ · Version 0.11 (2026-12-30) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Hove et al. 2026, Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what one can conclude from the blood pressure that a watch or ring shows without a cuff. It follows a made-up patient whose watch reports that his pressure hardly falls at night, and compares devices with a rival that always repeats the value of its calibration. Further parts treat two networks with a rule or an equation from physiology, the interval for a person whom a network does not know, the tests and guidelines as of December 2026, and digital twins. It helps to have read Lecture 1, which introduces the levels of evidence and the limits of agreement. Other medical knowledge is not needed. Nothing in the lecture is medical advice.*

## Introduction

Watches, rings, and wristbands already show a blood pressure, without a cuff that squeezes the arm. They measure light or a weak electrical current in the skin, and a program turns the signal into mmHg. Such cuffless devices could show what the cuff can hardly show: the pressure during sleep, during a day at work, and in the weeks after a new drug.

This lecture asks what one can conclude from such a number, and what physics adds to it. Two of the learned models that it describes contain a rule or an equation from physiology. The commercial devices use learned programs whose construction is mostly unknown, and they are the rivals that patients really wear. At the end, the same questions are put to the digital twin, a model of one patient that is kept up to date with new measurements.

**Running example.** A man of 61 years has a systolic pressure of about 140 mmHg by day. He wears a watch that was set with an arm cuff in the practice, at 140 mmHg. In the morning the watch reports that his pressure fell by only 7.5% during the night. A fall of less than 10% is linked to a higher risk for the heart and the vessels [Hove et al. 2026, Introduction]. We know what the watch does not know: his pressure really fell to 119 mmHg, which is 15%. The question is what his doctor may conclude from the watch. **The patient is made up,** and nothing in this lecture is advice for the treatment of a real patient.

| Line              | For this patient                                                                                                                 |
|:------------------|:---------------------------------------------------------------------------------------------------------------------------------|
| **Decision**      | Treat him as a person whose pressure does not fall enough at night, or first measure a day and a night with an arm cuff          |
| **Measured**      | One cuff value for the calibration, and the light signal at the wrist                                                            |
| **Assumed**       | That a change of the signal means the same change of pressure today as on the day of the calibration, also lying down and asleep |
| **Computed**      | The pressure by day and at night, and the difference between them                                                                |
| **Compared with** | An arm cuff that inflates every 20 to 30 minutes over 24 hours, in other people                                                  |

The last line has a weak point of its own. The arm cuff also makes errors, and one night differs from another. According to recent studies, which the authors of one device test cite, even such cuffs may not always pass the European test for the fall at night [Hongyo et al. 2026, Limitations]. None of the sources we hold gives the size of this error for the fall at night. Where this lecture speaks of the measured fall at night, it means the fall measured with such a cuff.

The question of the whole series is how far one gets without the learned model, with the same measurements. Here the simplest rival is almost absurd: a device that shows the calibration value again and again. It passes some of the tests by which devices have been judged.

**Outline.** §1 follows this rival through the usual tests and finds the kind of test that exposes it and its stronger relatives. §2 describes a network that contains a rule from physiology, tested in 15 volunteers. §3 turns to a model of the arteries inside a network, and to a flow that was borrowed from another device. §4 asks how wide an interval has to be for a new person. §5 collects what was tested in commercial and new devices, and what the guidelines say. §6 is about digital twins. The levels of evidence are defined in Lecture 1 §4.

**To remember.** If a device without a cuff shows a pressure, ask when it was last set with a cuff, and whether it was tested while the pressure of the same person changed.

## 1. A device that never moves

**In short.** A device that is set with a cuff and then always repeats this value can pass a test at rest, because the pressure hardly changes within minutes. Accuracy at rest and the ability to follow a change are therefore two different properties. The second is shown only by a test in which the pressure of the same person changes: from day to night, or after a drug. Even there, the average error is not enough. The test has to show that the device recognises in whom the pressure falls much and in whom little.

### What the watch measures

Most watches use photoplethysmography: a small lamp shines into the skin, and a sensor measures how much light comes back. With every heartbeat a little more blood fills the vessels, and the signal shows a wave. Its shape depends on the pressure, and also on the stiffness of the arteries, on the temperature, and on the tension of the small vessels. The statement of the European Society of Hypertension of 2022 notes that the pressure can rise while the size of the wave grows or shrinks [Stergiou et al. 2022 (ESH statement), 3.1.2. Pulse wave analysis (PWA)].

The level in mmHg is not in the signal. It comes from outside, as in every pressure that is calculated from motion (see Lecture 5 §1). Many devices take it from a cuff at the beginning, and again after days or weeks [Cohen et al. 2026 (AHA statement), MECHANISMS OF CUFFLESS BP MEASUREMENT]. Others start from age, sex, and body size [Cohen et al. 2026 (AHA statement), MECHANISMS OF CUFFLESS BP MEASUREMENT]. The American Heart Association draws the consequence in a statement of 2026: the signal serves only to follow changes from the level of the calibration [Cohen et al. 2026 (AHA statement), MECHANISMS OF CUFFLESS BP MEASUREMENT], although the display looks like a measured pressure.

**To remember.** A calibrated watch contains two things: a level that the cuff supplied, and changes that the signal is supposed to supply. A test has to show that the second part works.

### At rest

The usual test for arm cuffs compares a new device with a trained observer, in people who sit quietly. For the first of its criteria, the mean error may be at most 5 mmHg in either direction, and its standard deviation at most 8 mmHg [Stergiou et al. 2022 (ESH statement), 4.1.1. Calibration and blood pressure changes]. For a cuff, this is a sensible test, because a cuff measures every time anew.

Now imagine a watch with a broken sensor. It was set at 140 mmHg and shows 140 for ever. Its error is the difference between the calibration value and the present pressure. If the pressure at rest varies by 5 mmHg around the calibration value, the error is 0 ± 5 mmHg, and the watch passes.

This was tried with real data. Some of the authors of a review of 2025 took two earlier tests of cuffs and put the first cuff value in place of all later readings. The errors of the systolic pressure were 1.1 ± 6.5 mmHg in one test and 4.8 ± 6.4 mmHg in the other [Mukkamala et al. 2025, New Work Toward Validation Standards]. Both lie within the limits. The analysis is the group’s own and unpublished [Mukkamala et al. 2025, New Work Toward Validation Standards]. The European statement of 2022 reported the same result [Stergiou et al. 2022 (ESH statement), 4.1.1. Calibration and blood pressure changes] without the numbers, probably from the same two tests. The cause lies in the rules of the test, which exclude people whose cuff values differ by more than 12 mmHg systolic or 8 mmHg diastolic [Stergiou et al. 2022 (ESH statement), 4.1.1. Calibration and blood pressure changes]. Where the pressure must not change, a constant value is good enough.

Two other common proofs fail as well.

- **A high correlation over many people.** People differ in their usual pressure. A constant watch carries this difference, because each was set for its owner. If the usual pressures scatter by 20 mmHg between people, and the pressure of one person by 5 mmHg, the constant watches reach a correlation of 0.94 with the cuff. [Calculation: Correlation of the constant device in many people: Spread of the usual pressure between people 20 mmHg, changes within one person 5 mmHg, both at the calibration and later; Shared part of the variance: 20² ÷ (20² + 5²) = 400 ÷ 425 = 0.94; Within each person the displayed value does not change, so it has no correlation with the pressure] Within each person, they follow nothing.
- **Many readings.** A thousand readings of a constant watch are one reading, repeated.

**To remember.** A small error at rest shows that a watch stays near its calibration value while the pressure does so too. A constant value does the same. Whether the watch follows a change remains open, and an error of the cuff that served for both the calibration and the test remains hidden.

### At night and after a drug

A watch may also be only partly broken. Let it follow a fixed share of every true change. A share of 0 is the constant watch, a share of 1 a perfect one. As long as the pressure hardly changes, all of them pass the test at rest.

The watch of our patient follows half of each change. His pressure falls from 140 to 119 mmHg, and the watch shows 129.5 mmHg, a fall of 7.5% instead of 15%. The doctor reads that the fall at night is not sufficient. This is wrong, and the error is in the watch and not in the patient.

> **Calculation.** The night on a watch that shows half of each change: True: 140 → 119 mmHg, a fall of 21 mmHg = 15%; Shown: 140 − 21 ÷ 2 = 129.5 mmHg, a fall of 7.5%; The shown fall stays below 10% if the watch follows less than 10 ÷ 15 = 67% of the change

Some weeks later he takes a drug, and his pressure by day falls by 10 mmHg to 130 mmHg. The watch shows 135 mmHg. The drug seems to work only half as well as it does, and the next step might be a higher dose.

> **Calculation.** A drug that lowers the pressure by 10 mmHg: True: 140 → 130 mmHg; Shown with half of the change: 140 − 10 ÷ 2 = 135 mmHg

**Figure 1.** A watch that always shows its calibration value has a small error at rest. It is wrong at night and after a drug. The solid line is the true pressure of our patient, the dashed line the watch. *Try:* let the watch follow a larger share of each change, and see from which share the shown fall at night reaches 10%. *Simplified:* one person, no noise, and the same share for every kind of change. Real devices can follow one kind and miss another.

In Figure 1, the pressure at rest varies by 5 mmHg. A constant watch would fail there only if the pressure varied by more than 8 mmHg, or if its mean had moved by more than 5 mmHg since the calibration. The rules of the tests at rest make both unlikely.

What exposes the constant watch is a change within one person. The night is such a change, and it can be tested with an arm cuff that inflates by itself for 24 hours, the ambulatory measurement. It is the reference for the pressure at night [Hove et al. 2026, Introduction]. For each person one calculates the fall by the cuff and the fall by the watch, and compares the two.

**To remember.** A watch that follows only part of a change can make a normal night look flat and an effective drug look weak. Both errors stay invisible in a test at rest.

### Stronger rivals for the night

A constant value is the weakest rival. For the night, a stronger one costs just as little. The pressure of most people falls during sleep. A program that knows the time can subtract an average fall every night, without any signal from the skin. Two studies of 2026 allow a calculation of how far one gets. Hove et al. compared a device on the upper arm with an ambulatory cuff in 50 people in Oslo (Hove et al. 2026). Hongyo et al. did the same with a wristband in 78 treated patients in Osaka (Hongyo et al. 2026). The rivals are our calculation from the published mean and standard deviation of the measured fall.

> **Calculation.** Two simple rivals in the 50 people in Oslo: Measured fall at night 14.3 ± 7.2 mmHg; Watch that shows no fall: error −14.3 ± 7.2 mmHg; Fixed fall of 14.3 mmHg for everybody: error 0 ± 7.2 mmHg, no correlation with the measured fall; Fixed fall of 16.8 mmHg, the average of Osaka: error 2.5 ± 7.2 mmHg

> **Calculation.** The same rivals in the 78 patients in Osaka: Measured fall at night 16.8 ± 13.1 mmHg; No fall shown: error −16.8 ± 13.1 mmHg; Fixed fall of 16.8 mmHg for everybody: error 0 ± 13.1 mmHg

| Error of the systolic fall at night, in mmHg | Oslo, 50 people                                                          | Osaka, 78 patients                                                                                                                          |
|:---------------------------------------------|:-------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------|
| Always the calibration value (ours)          | −14.3 ± 7.2                                                              | −16.8 ± 13.1                                                                                                                                |
| The same average fall for everybody (ours)   | 0 ± 7.2                                                                  | 0 ± 13.1                                                                                                                                    |
| The tested device                            | +1.6 ± 4.9 [Hove et al. 2026, Comparison of mean awake-asleep BP change] | −4.2 [Hongyo et al. 2026, 24-h, awake, and asleep blood pressure values] ± 5.3 [Hongyo et al. 2026, Fulfillment of ESH evaluation criteria] |
| Correlation of shown and measured fall       | 0.75 [Hove et al. 2026, Discussion]                                      | 0.92 [Hongyo et al. 2026, Fulfillment of ESH evaluation criteria]                                                                           |

Mean and standard deviation of shown minus measured fall. For Osaka, readings with the arm at rest.

The constant value fails in both groups, because its mean error is far beyond 5 mmHg. The average fall is a stronger rival. In Oslo it would stay within 5 ± 8 mmHg without looking at the patient, and only the missing correlation would expose it. The European recommendations ask for a correlation of at least 0.70 [Hove et al. 2026, Discussion] for this reason among others, as we understand them. The rival has a small advantage, since its average comes from the same people. With the average of Osaka, its error in Oslo would be 2.5 ± 7.2 mmHg and still within the limits.

The correlation in the last row does not concern the level of the pressure, as in the list above, but its change. There is one fall for each person, and the question is whether those whose pressure falls much by the cuff also fall much by the device. It says nothing about the course of the night within one person. It also depends strongly on how much the people of a study differ [Hove et al. 2026, Discussion], so that 0.75 in Oslo and 0.92 in Osaka do not show which device is better.

The table also contains good news. Both devices scattered less than the average fall does, clearly so in Osaka. They must therefore have followed something that differs from person to person. Earlier programs did not always achieve this. In a large project of Microsoft, learned programs with signals from the wrist brought no additional value over the calibration and the time of day [Mukkamala et al. 2025, Brief Recap of Issues and Conclusions of Earlier Publications].

What the devices followed need not be the pressure. This leads to a third rival, a program that knows only the clock and the heart rate. The heart rate falls during sleep and rises with exercise, and both changes differ between people. Such a program could therefore show different falls in different people, and partly the right ones. A review of 2023 asks that a test rule out that a device relies too much on the heart rate [Validating cuffless devices (review), ‘Key Findings’]. We found no test of this third rival in the papers we hold. The European recommendations contain no comparison with simple rivals, for practical reasons [Mukkamala et al. 2025, New Work Toward Validation Standards].

**To remember.** Ask for a test in people whose pressure changes by different amounts. A useful device recognises who changes much and who little, and does so better than the calibration value, better than the average change, and better than a program with only the clock and the heart rate.

## 2. A network with a rule from physiology

**In short.** Sel et al. trained a network for each of 15 young volunteers, with a rule that links neighbouring heartbeats. For heartbeats of a known person, the error of the systolic pressure was 1.3 ± 7.6 mmHg, and 1.8 ± 14.4 mmHg for the same network without the rule. For a person whom the network had not seen, it was 0.2 ± 12.1 mmHg, with four pressures of this person given, among them the lowest and the highest. All tests used recordings in which the pressure was raised on purpose. The main text of the paper does not compare the network with the calibration value alone.

### The rule

Sel and colleagues in Texas measured with bioimpedance, a weak alternating current through the skin at the wrist or the finger. Blood conducts well, so that the signal follows the filling of the artery. From each heartbeat they took three quantities [Sel et al. 2023, Physics-informed neural network model for cuffless BP estimation]: the size of the wave, a measure of the speed of the pulse wave, and the heart rate.

No equation is known that turns these three into a pressure for every person. The authors therefore use a weaker rule. From one heartbeat to the next, the pressure should change as the three quantities change, with factors that the network itself supplies. In a formula, for the predicted pressure $P$ and the quantities $u_1$ to $u_3$ of heartbeat $i$:

$$
P_{i+1} \approx P_i + \sum_{k=1}^{3} \frac{\partial P}{\partial u_k}\,(u_{k,i+1} - u_{k,i})
$$

This is a Taylor approximation, the straight line that touches a curve. The training punishes deviations from it, for every pair of neighbouring heartbeats. It needs no measured pressure for this, so that heartbeats without a cuff value take part in the training as well. These include the signals of the heartbeats on which the network is tested later [Sel et al. 2023, Physics-informed neural network model for cuffless BP estimation], though not their pressures. The rule comes from mathematics, and physiology enters through the choice of the three quantities. That this choice matters was shown by a control: with three arbitrary quantities from inside the network [Sel et al. 2023, Ablation study on physiological features used in Taylor's approximation], the training became unstable or the error grew.

**To remember.** “Physics-informed” can mean a law of nature or a rule of smoothness. Here it is the second. It makes neighbouring heartbeats consistent with each other, and does not contain a law for the pressure.

### The division of the data

The volunteers were adults of 19 to 31 years, 14 men and one woman [Sel et al. 2023, Study description and human participation]. They squeezed a hand grip or held a hand in ice water, which raises the pressure. The reference was a cuff on the finger that follows every heartbeat [Sel et al. 2023, Study design]. This cuff is a recognised method, though not a measurement inside the artery.

For the main result, each volunteer had an own network. From the recording, one heartbeat was given for each step of 1 mmHg [Sel et al. 2023, Model training with minimally labeled data], and all others were used for the test. In the example of the paper, this meant 65 of 878 heartbeats [Sel et al. 2023, Interpretation of Taylor polynomial parameters], about 7%.

> **Calculation.** Labels of the example: 65 ÷ 878 beats = 7.4%, one for each step of 1 mmHg

**Figure 2.** If one heartbeat is given for each step of 1 mmHg, every tested heartbeat has a close neighbour with known pressure. The line is an invented recording in which the pressure rises twice, and the dots are the heartbeats whose pressure is given to the network. *Try:* choose the four calibration points for a new person, or the lowest and highest values, which §3 uses. *Simplified:* the recording is ours, and only the systolic pressure is shown.

Figure 2 shows that a small share of given heartbeats does not make the test a test of something new. The given values cover the whole range, and they come from the same recording as the test. A person who wants such a network would have to sit with a finger cuff while the pressure runs through its whole range.

A division by person asks the harder question. The network learns from 14 volunteers and is tested on the fifteenth, which is called leave-one-subject-out. Four pressures of the new person are still given, the first, the last, the lowest, and the highest [Sel et al. 2023, DISCUSSIONS]. The authors say themselves that the lowest and the highest cannot be found in real use [Sel et al. 2023, DISCUSSIONS].

**To remember.** Ask of every wearable whether the tested heartbeats belong to people from the training. Heartbeats of one recording resemble each other, and a division by heartbeat cannot show how the network does in another recording or another person.

### What was found

| Systolic pressure, error in mmHg  | Same person, other heartbeats                                                         | New person, four points given                                                                                                   |
|:----------------------------------|:--------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------|
| Network with the rule             | 1.3 ± 7.6 [Sel et al. 2023, PINN model training, testing and performance evaluation]  | 0.2 ± 12.1 [Sel et al. 2023, Model performance under out-of-distribution and intersubject evaluation strategies]                |
| Same network without the rule     | 1.8 ± 14.4 [Sel et al. 2023, PINN model training, testing and performance evaluation] | in the supplement                                                                                                               |
| Best of the other learned methods | see below                                                                             | spread 1.3 times as large [Sel et al. 2023, Model performance under out-of-distribution and intersubject evaluation strategies] |

Fifteen volunteers. We do not hold the supplement of the paper.

With few given heartbeats, the rule halves the error, from 14.5 to 7.7 mmHg with mean and spread taken together. Against stronger rivals the gain is smaller. Here the paper gives root mean square errors averaged over its three datasets, which probably explains why the value of the network differs a little from the 7.7 mmHg above. Classical learned methods reached 8.9 to 10.8 mmHg against 7.1 mmHg [Sel et al. 2023, PINN model training, testing and performance evaluation], although some of them were given 75% or more of the heartbeats. For a new person, the spread was 1.3 times lower than that of the best rival for the systolic and 1.1 times lower for the diastolic pressure.

> **Calculation.** Error with and without the rule: With: √(1.3² + 7.6²) = 7.7 mmHg; Without: √(1.8² + 14.4²) = 14.5 mmHg

The rule also helped where the middle of the range was missing in the training. Networks that saw only the low and the high pressures of a person had an error of −1.3 ± 7.0 mmHg in between [Sel et al. 2023, Model performance under out-of-distribution and intersubject evaluation strategies]. The spread was 1.5 times lower than with the best rival. This is a gap inside the known range. Pressures outside it were not tested.

How does the network compare with the constant value of §1? The main text does not say. Take a device that always shows the mean pressure of the whole recording. Its error is as large as the spread of the pressure in this recording. If the pressure of a new person varied by about 12 mmHg, the device would do as well as the network, and if it varied more, clearly worse. The average error and the average correlation that the paper gives for the known persons allow both. The device would also know a mean that nobody knows in advance. The values of the single persons, which could decide this, are not in the main text.

**To remember.** The rule makes good use of few given heartbeats of a known person. Whether it follows the pressure of an unknown person better than a constant value cannot be read from the main text of the paper.

## 3. An artery model in the network

**In short.** Osman et al. put a simple model of the arteries into the training. In 29 people, each with an own network, the errors of the systolic and diastolic pressure became smaller by 25% with a ring and by 12% with a wristband. In the variant that the authors prefer, the error over the whole curve hardly changed with the wristband. The model also returns a resistance and a compliance. Their size depends on a flow that was borrowed from the finger cuff, and if the whole flow is wrong by one factor, the parameters change and the pressure stays as it was.

### The model

The Windkessel model treats the arteries as an elastic chamber with a narrow outlet. The heart pumps the flow $Q$ in, the compliance $C$ stores a part of it, and the rest leaves through the resistance $R$:

$$
C\,\frac{dP}{dt} + \frac{P}{R} = Q(t)
$$

It is explained in cm2 §2 of the series on cardiovascular modelling. In the network of Osman and colleagues, from the same laboratory in Texas, this equation is part of the training (Osman et al. 2026 (PMC copy)). The signal is again bioimpedance. Its change with time serves as a stand-in for the flow [Osman et al. 2026 (PMC copy), Study design].

The study has 6 presumably healthy people with a ring and 23 patients with high blood pressure with a wristband [Osman et al. 2026 (PMC copy), Introduction]. Each has an own network [Osman et al. 2026 (PMC copy), Cuffless blood pressure validation], trained on the 5 or 10% of the heartbeats with the lowest and the highest pressure and tested on those between. When a network was used for another person of the ring group, the errors rose significantly [Osman et al. 2026 (PMC copy), Interpretation of physiological parameters]. A test on new people is therefore not part of the result.

| Average reduction of the error through the artery model | Ring, 6 people | Wristband, 23 patients |
|:--------------------------------------------------------|:---------------|:-----------------------|
| Systolic and diastolic pressure                         | 25%            | 12%                    |
| Whole pressure curve                                    | 8%             | 0.5%                   |

Our averages over both training sizes from table 1 of the paper, for the variant that the authors name as the best. [Calculation: Reduction of the error by the artery model, averages over two training sizes: Systolic and diastolic: ring 25%, wristband 12%; Whole curve: ring 8%, wristband 0.5%]

In absolute terms, the systolic error of the wristband fell from 8.4 to 7.0 mmHg [Osman et al. 2026 (PMC copy), Cuffless blood pressure validation] with 10% of the heartbeats.

Other variants of the artery model

With a resistance and compliance calculated anew for each heartbeat, some networks were worse than the one without the model. A variant with a third element lowered the wristband error of the whole curve more clearly, from 7.2 to 6.7 mmHg [Osman et al. 2026 (PMC copy), Cuffless blood pressure validation] with 10% of the heartbeats. The best variant was chosen by these same results, so that its gain may be smaller in new recordings.

**To remember.** The artery model lowers the error at the highest and the lowest point of the pulse by up to about 2 mmHg. It was tested on people whom the network already knew.

### The borrowed flow

The signal of the wristband has no unit of flow. To obtain millilitres, it was scaled with the volume that the heart ejects in each beat, the stroke volume. This volume came from the software of the finger cuff [Osman et al. 2026 (PMC copy), Discussions], which itself calculates it from the shape of the pressure curve. Nobody measured a flow.

What happens if the borrowed volume is wrong? Take the pressure of our patient by day, 140 over 85 mmHg, with 70 beats per minute.

|                | Stroke volume right, 70 mL | Read 10% too high, 77 mL |
|:---------------|:---------------------------|:-------------------------|
| Mean flow      | 81.7 mL/s                  | 89.8 mL/s                |
| Resistance     | 1.27 mmHg·s/mL             | 1.15 mmHg·s/mL           |
| Compliance     | 1.27 mL/mmHg               | 1.40 mL/mmHg             |
| Mean pressure  | 103 mmHg                   | 103 mmHg                 |
| Pressure curve |                            | the same                 |

The same pressure with two flows. The two values of 1.27 agree by chance. [Calculation: Resistance and compliance with the flow read 10% too high: Mean pressure 85 + 55 ÷ 3 = 103.3 mmHg, mean flow 70 mL × 70 ÷ 60 s = 81.67 mL/s; Resistance 103.3 ÷ 81.67 = 1.265, with 10% more flow 103.3 ÷ 89.83 = 1.150 mmHg·s/mL; Compliance 70 ÷ 55 = 1.27, with 10% more flow 77 ÷ 55 = 1.40 mL/mmHg; Mean pressure: 81.67 × 1.265 = 89.83 × 1.150 = 103.3 mmHg]

If the flow is multiplied by a number, the equation keeps the same solution $P$ as soon as the compliance is multiplied and the resistance divided by this number. The pressure cannot reveal such an error. The resistance is too low by 9% and the compliance too high by 10%, and both look like properties of the patient. Only an error in the shape of the flow would change the pressure curve. That a pressure alone fixes only the product of the two is the subject of pn5 §2.

This also explains a result that sounds like a proof. The resistance and compliance of the networks deviated by 3.7 and 8.6% from the reference [Osman et al. 2026 (PMC copy), Interpretation of physiological parameters]. The reference was calculated from the pressure of the finger cuff and the same scaled flow [Osman et al. 2026 (PMC copy), Interpretation of physiological parameters]. An error of the flow stands on both sides and cancels. For the resistance, the 3.7% mainly say how well the network met the mean pressure.

In 50 simulated people [Osman et al. 2026 (PMC copy), Synthetic dataset generation] with a known flow, the errors were small as well. But their pressure had been calculated with the same equation [Osman et al. 2026 (PMC copy), Synthetic dataset generation] that the network contains. This shows that the training finds the parameters if the model is true, and not that they are right in real arteries. With strong noise in the flow, that of the resistance grew to about 20% [Osman et al. 2026 (PMC copy), Validation of arterial parameters using the AorticFlowWave dataset].

The authors name the borrowed volume as a limitation [Osman et al. 2026 (PMC copy), Discussions]. They add that part of the agreement may come from shared assumptions [Osman et al. 2026 (PMC copy), Discussions], and propose an independent measurement of the volume. Ultrasound or MRI would supply one.

When the equation was solved directly, with the parameters found by the network, the pressure was wrong by 21 to 24 mmHg [Osman et al. 2026 (PMC copy), Cuffless blood pressure validation]. With this flow and these parameters, the equation thus does not reproduce the pressure of these people. In the network it acts as a guide for the training, beside the signal and the given heartbeats.

**To remember.** For every parameter of a patient, ask which quantity fixed its size. If that quantity was borrowed from another device, the parameter is at least as uncertain as the loan, even if the pressure fits perfectly.

## 4. Interval for a new person

**In short.** An error of ± 7.6 mmHg for known people gives an interval of about ± 15 mmHg. For a new person, such an interval contains the true value in about 78% of the cases and not in 95%, by our calculation from the results of §2. With 12.1 mmHg, the interval has to be about ± 24 mmHg wide, and this holds for young volunteers with four given pressures.

A single number on the display hides how far it can be wrong. An honest device would show a range. The width of this range is usually taken from the errors of the test, as 1.96 times their standard deviation (see Lecture 1 §5). The question is which errors.

Suppose the watch of our patient contained the network of §2, and the manufacturer printed the interval from the known people, ± 15 mmHg. Our patient is a new person. For new people the errors scattered by 12.1 mmHg, and only about 78% of them lie within ± 15 mmHg. In every fourth or fifth reading, the true pressure would lie outside the printed range. An interval for 95% would have to be about ± 24 mmHg wide. A reading of 129 mmHg at night would then mean a pressure between about 105 and 153 mmHg. For our patient, even this is probably too narrow. The 12.1 mmHg were reached in volunteers of 19 to 31 years, with four given pressures. He is 61, and his watch was set once.

> **Calculation.** Interval from known people, used for a new person: Width from known people: ± 1.96 × 7.6 = ± 14.9 mmHg; Errors of a new person: 0.2 ± 12.1 mmHg, assumed to be normally distributed; Share within ± 14.9 mmHg: 78%; Width needed for 95%: ± 1.96 × 12.1 = ± 23.7 mmHg

The calculation assumes a bell-shaped distribution. It also treats all new people alike, which is probably too favourable. If one person is read too high all the time and another too low, the printed interval is right almost always in some people and hardly ever in others. The paper averages the spread over the 15 people, so that these differences are hidden.

This matters for the average of a night as well. If 50 readings scatter by chance, their average is much more accurate than a single one. If the watch reads this patient 10 mmHg too high throughout, the average of 50 readings is 10 mmHg too high. Only the changing part of an error becomes smaller by averaging, as pn5 §3 shows with a calculation.

The remedy is to calibrate the interval with people and not with heartbeats. Each person counts once, for example with the largest error, and the method of pn5 §7 then turns these values into an interval. For 95%, this method needs at least 19 people. The 15 volunteers of §2 allow 94% at best. Several hundred would be a solid basis. An interval from the largest errors promises more than the usual one: it contains all readings of 95% of the people, and is therefore wider.

> **Calculation.** People needed for an interval of 95%: With n people, the largest value covers n ÷ (n + 1) of the new people on average; 15 people: 15 ÷ 16 = 94%; 19 people: 19 ÷ 20 = 95%

**To remember.** An interval holds for the kind of case from which it was made. For a watch that is sold to strangers, it has to come from the errors in strangers.

## 5. Devices and guidelines

**In short.** At the end of 2026, the American and European guidelines advise against cuffless devices for the diagnosis and treatment of high blood pressure, and the Korean guideline of 2026 allows them for measurements outside the practice, as a weak recommendation. Some earlier devices missed the fall at night or the effect of a drug. Several studies of 2024 to 2026 report that newer ones follow the fall at night, on average and also from person to person, some more closely than others. One group reports that its own device passed all six tests of the European recommendations. A device can pass the test for the night and still report an insufficient fall for one in four patients whose fall is sufficient.

### Six tests

Since 2023, the recommendations of the European Society of Hypertension have named six tests [Stergiou et al. 2023 (abstract), ¶4] for devices that measure from time to time. We hold only the abstract of the recommendations, and not every device needs all six [Stergiou et al. 2023 (abstract), ¶4]. Devices that are set with a cuff generally do not take the test at rest, because it would be superfluous for them [Mukkamala et al. 2025, New Work Toward Validation Standards], as some of the authors explain. The recommendations thus draw the conclusion of §1. The last two columns are our reading, for the first two rivals of §1.

| Test                                                                                                             | What it examines                   | Always the calibration value                             | Fixed average fall at night |
|:-----------------------------------------------------------------------------------------------------------------|:-----------------------------------|:---------------------------------------------------------|:----------------------------|
| At rest, generally not for devices set with a cuff [Mukkamala et al. 2025, New Work Toward Validation Standards] | accuracy of the level              | would pass soon after a calibration                      | would pass likewise         |
| Position of the arm                                                                                              | effect of the height of the sensor | not exposed, if the pressure stays the same              | not exposed                 |
| Drug treatment                                                                                                   | a fall within weeks                | exposed, if the drug lowers the mean by more than 5 mmHg | exposed likewise            |
| Awake and asleep                                                                                                 | the fall at night                  | exposed                                                  | exposed by the correlation  |
| Exercise                                                                                                         | a rise                             | exposed, if the rise is large enough                     | exposed likewise            |
| Before the next calibration                                                                                      | stability over weeks               | not exposed, if the pressure is stable                   | not exposed                 |

“Exposed” concerns these two rivals only. The watch of our patient, which follows half of each change, would just pass the drug test. After a fall of 10 mmHg its mean error is 5 mmHg.

Why the position of the arm is tested

The height of the sensor matters because the blood has weight. If the wrist hangs 10 cm below the heart, the pressure in it is about 8 mmHg higher. The American statement calls devices on the wrist and hand highly susceptible to this error [Cohen et al. 2026 (AHA statement), Table 1].

**To remember.** Read in a test report how much the reference itself changed. If the change is small or not given, a constant value could have passed as well. If it is large, compare the error with it.

### What was found

| Device and study                                      | People and reference                                                | Result for the systolic pressure                                                                                                                                                                                                                                                                                                 |
|:------------------------------------------------------|:--------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Aktiia wristband, two studies cited by reviews        | ambulatory cuff, and home cuff after a new drug                     | Average by day estimated, size of the fall at night not [Mukkamala et al. 2025, Recent Publications on Regulatory Cleared Devices Remain Unconvincing]. In another study, the effect of a drug was not detected [Clinical Hypertension review 2026, Completing the ESH validation pathway: updated progress and the global race] |
| Samsung watch, cited by a review                      | arm cuff                                                            | Reading often similar to the calibration value [Mukkamala et al. 2025, Recent Publications on Regulatory Cleared Devices Remain Unconvincing]                                                                                                                                                                                    |
| Method of the Sky Labs ring, cited by the same review | catheter in the artery, more than 4,000 patients in surgery         | Signals of a finger clip and not of the ring. Spread of the error 7.5 mmHg, against 19.8 mmHg for the calibration value alone [Mukkamala et al. 2025, Recent Publications on Regulatory Cleared Devices Remain Unconvincing]                                                                                                     |
| Sky Labs ring, cited by Hove et al.                   | ambulatory cuff, 33 people                                          | Mean difference of the falls at night −3.4 ± 5.9 mmHg [Hove et al. 2026, Discussion], where Hove et al. do not say what the sign means, and similar results in 35 people later [Hove et al. 2026, Discussion]. In the first study, the calibration value was chosen from the same 24 hours [Hove et al. 2026, Discussion]        |
| Aidee, upper arm, Hove et al. 2026                    | ambulatory cuff, 50 people in Oslo, 10 of them treated              | Fall at night 1.6 ± 4.9 mmHg too large. Nobody in the group had a rising pressure at night [Hove et al. 2026, Strengths and limitations]                                                                                                                                                                                         |
| Alysis wristband, Hongyo et al. 2026                  | ambulatory cuff, 78 treated patients in Osaka                       | Fall at night 4.2 ± 5.3 mmHg too small, within the limits (Hongyo et al. 2026)                                                                                                                                                                                                                                                   |
| D1 on the finger, Qiu et al. 2026                     | catheter, office cuff, and ambulatory cuff, 768 people in Guangzhou | All tests passed [Qiu et al. 2026, DISCUSSION]. Fall at night 1.4 ± 3.1 mmHg [Qiu et al. 2026, The Photoplethysmography‐Based Monitor Demonstrated High Accuracy and Met Guideline Stand…] different                                                                                                                             |

Some tested devices without a cuff. The rows differ in people, references, and conditions, and do not form a ranking.

The review of 2025 calls two of the older studies independent, one of the Aktiia wristband, in which some authors of the review took part [Mukkamala et al. 2025, Recent Publications on Regulatory Cleared Devices Remain Unconvincing], and that of the Samsung watch [Mukkamala et al. 2025, Recent Publications on Regulatory Cleared Devices Remain Unconvincing]. The studies of 2026 were not independent of the makers. In Oslo, three authors are employees of the company [Hove et al. 2026, Conflicts of interest], while the money came from a public fund [Hove et al. 2026, Funding]. The study in Osaka was paid for by the company [Hongyo et al. 2026, Conflict of interest], while a separate university department did the statistics [Hongyo et al. 2026, Data management and blinding]. The group in Guangzhou developed the device itself [Qiu et al. 2026, What Are the Clinical Implications?] and names only public funds.

**A closer look at the most complete study.** Qiu et al. say that theirs is the first study to follow the European recommendations fully [Qiu et al. 2026, DISCUSSION]. They also name a deviation, fewer readings by day and night than asked for [Qiu et al. 2026, DISCUSSION]. In the drug test, 90 patients were measured after four weeks of treatment, with an error of 2.9 ± 4.7 mmHg [Qiu et al. 2026, The Photoplethysmography‐Based Monitor Demonstrated High Accuracy and Met Guideline Stand…]. The main text does not say how much the drugs had lowered the pressure. Without this number, the reader cannot see whether the calibration value alone would have failed. It may stand in the supplement, which we do not hold.

The night gives more information. The device showed a mean fall of 9.5 mmHg, the cuff 10.9 mmHg, and the correlation of the two falls over the people was 0.95 [Qiu et al. 2026, The Photoplethysmography‐Based Monitor Demonstrated High Accuracy and Met Guideline Stand…]. At high pressures the error grew with the pressure [Qiu et al. 2026, DISCUSSION]. A second group with other patients should repeat the tests.

> **Calculation.** Fall at night from the mean values of the 107 people: Arm cuff: 130.05 − 119.20 = 10.9 mmHg; Finger device: 127.61 − 118.14 = 9.5 mmHg

**To remember.** The newer studies report that a device without a cuff can follow the fall at night, on average and also from person to person, with correlations of the falls from about 0.75 to 0.95. What is missing are independent repetitions, comparisons with the simple rivals, and more people whose pressure stays the same or rises at night.

### Passing a test, and one patient

The study in Osaka shows what a passed test means for one patient. The wristband of Hongyo et al. met all three criteria [Hongyo et al. 2026, Fulfillment of ESH evaluation criteria]. It has no cuff calibration and uses age, height, and weight [Hongyo et al. 2026, Structure and measurement principle] besides the signal. It read too low by day and slightly too high at night [Hongyo et al. 2026, 24-h, awake, and asleep blood pressure values], so that it showed about 75% of the true fall. The authors also counted how the patients were classified.

> **Calculation.** Fall at night in the 78 patients: Shown 12.6 mmHg, measured 16.8 mmHg; 12.59 ÷ 16.76 = 75%

| Arm cuff                         | Wristband: fall of 10% or more |                                Wristband: less than 10% |
|:---------------------------------|-------------------------------:|--------------------------------------------------------:|
| Fall of 10% or more, 48 patients |                             36 | 12 [Hongyo et al. 2026, Dipping pattern classification] |
| Less than 10%, 30 patients       |                              2 | 28 [Hongyo et al. 2026, Dipping pattern classification] |

Classification of the fall at night in Osaka, with two groups of the paper joined.

Of 30 patients with an insufficient fall, 28 were recognised. But 12 of 48 with a sufficient fall were called insufficient as well. If the wristband reports an insufficient fall, it is right in 28 of 40 cases. In a group with more people whose fall is sufficient, this share would be lower.

> **Calculation.** Patients without a sufficient fall, according to the wristband: Arm cuff: 30 without a sufficient fall, 28 of them recognised = 93%; Arm cuff: 15 + 33 = 48 with a sufficient fall, 1 + 11 = 12 of them called insufficient = 25%; Called insufficient: 28 + 12 = 40, of which 70% correctly

The watch of our patient makes the same kind of mistake, with another device in another group: a fall of 15% is shown as 7.5%. Its report is a reason to look more closely and no diagnosis. The arm cuff for 24 hours is the better evidence, at the price of one uncomfortable night. Because one night differs from another, a single recording leaves some doubt too, most of all if the fall is close to 10%.

**To remember.** A limit of ± 5 and ± 8 mmHg is generous compared with the quantity in question. For a pressure of 140 mmHg, the border between a sufficient and an insufficient fall lies at 14 mmHg.

### Guidelines

| Guideline                                                                  | Position on devices without a cuff                                                                                                                                                                                                           |
|:---------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| United States 2025                                                         | Advises against them for diagnosis and treatment, until they are more precise and reliable [Cohen et al. 2026 (AHA statement), Abstract]                                                                                                     |
| European Society of Cardiology 2024, European Society of Hypertension 2023 | Not recommended [Clinical Hypertension review 2026, Abstract], according to a review of 2026                                                                                                                                                 |
| European Society of Cardiology, scientific statement 2026                  | Not recommended for clinical decisions [Clinical Hypertension review 2026, International guidelines versus KSH: from “Not to be” to conditional “To be”], according to the same review                                                       |
| Korea 2026                                                                 | Weak recommendation for measurements outside the practice [Clinical Hypertension review 2026, International guidelines versus KSH: from “Not to be” to conditional “To be”], based on studies of a Korean ring, according to the same review |

Guidelines as of December 2026, as far as we hold them.

The review of 2026 was written by authors who helped to develop the Korean guideline [Clinical Hypertension review 2026, Acknowledgements].

A permission to sell is something else than a recommendation. In the United States, a device for blood pressure can be cleared without a formal test by an established protocol [Cohen et al. 2026 (AHA statement), CUFFLESS DEVICE VALIDATION]. A review of 63 publications up to 2025 warns against one verdict for all: the evidence belongs to the single device, with its program, its calibration, and its use [Bustamante-Rodríguez et al. 2026, Wearable and portable cuffless devices]. A new version of the program is a new device in this sense.

Promise and risk, in the words of the American statement

The American statement describes the promise, an incredible potential [Cohen et al. 2026 (AHA statement), CONCLUSION AND FUTURE DIRECTIONS], and the risk of unsuitable care [Cohen et al. 2026 (AHA statement), CONCLUSION AND FUTURE DIRECTIONS] if the devices guide treatment before the open questions are answered.

**To remember.** Permission to sell, a passed test, and a recommendation by a guideline are three different things. Ask for each separately, with the year.

## 6. Digital twins

**In short.** A digital twin is a model of one patient that is updated with new measurements and used for decisions. In the papers we hold, such models were fitted to data, mostly simulated ones. A fit shows that the model can be adjusted to a patient. It is no test of a prediction. That test is the same for every model that promises a change: the prediction comes first, the measurement follows, and the model has to do better than two simple rivals.

**The promise.** The word digital twin promises more than a model of a patient. A review of 2026 distinguishes three steps. A model stands alone. A shadow receives data from the patient. In a twin, the results also flow back into the decisions [Lwele and Chikweto 2026, Section 1.2 Digital twins in cardiovascular healthcare]. For our patient, a twin would take in the pressures from his watch, adjust the resistance and compliance of his arteries, and tell his doctor by how many mmHg a certain drug will lower his pressure at night.

**What was shown.** The network with the artery model of §3 carries the word “digital twins” in its title. The step towards a twin was tested in one participant [Osman et al. 2026 (PMC copy), WPINN update analysis]. A network trained at rest followed the pressure poorly when it was raised. It was then trained again with heartbeats from the raised phase, and followed better. These heartbeats came with the pressure of the finger cuff, which nobody wears at home. No future change was predicted. Two larger models are described in other lectures. A copy of the whole pumping heart was compared with simulations of the same heart (see Lecture 3 §4), and a circulation of six compartments was fitted to simulated pressures (pn5 §1).

**A fit and a prediction.** Two free values, a resistance and a compliance, can reproduce almost any two numbers, the mean pressure and the pulse height of a patient. If the flow is not known, different pairs do so equally well (§3). The good fit therefore says little about the next month. The review states it in the same sense: an adjustment to measurements of the same patient does not constitute independent validation [Lwele and Chikweto 2026, Section 8 Verification, Validation, and Uncertainty Quantification], and studies that compare predictions with what happened later are comparatively rare [Lwele and Chikweto 2026, Section 8 Verification, Validation, and Uncertainty Quantification]. They exist in a neighbouring field. In ablation, targets from simulated hearts of single patients have been used in studies, one of them randomised and so far reported only in a press release (see Lecture 2 §7). For blood pressure, we hold no such study.

**The test for our patient.** Before he takes the new drug, his twin states the pressure that is to be expected in four weeks, by day and at night, with an interval. The number is written down. After four weeks, the arm cuff measures for 24 hours. This is repeated in many patients. The rivals are again simple: no change, and the average effect of the drug in other patients. If the drug lowers the pressure by 10 mmHg on average, the twin adds something for the single patient only if it states better than “10 mmHg” who will have 4 and who 16. Two recordings differ also without a drug, and an unusually high value in the first is mostly followed by a lower one in the second. A rule that knows only the first recording can therefore predict a part of the change. A group without a change of treatment shows how large this part is.

**To remember.** Ask of a digital twin what you ask of any other model: predictions written down before the event, and in many patients a smaller error than “no change” and the average change. A good fit does not show this.

## 7. Summary

**In short.** A device without a cuff has to show that it recognises in whom the pressure changes much and in whom little. Tests at rest cannot show this. With few given heartbeats of a known person, the two networks with physiology had smaller errors than the same networks without it. For new people, tested with one of them, the error was larger, and an interval has to say so. Newer devices follow the fall at night in studies by or with their makers. Models of single patients still need tests of real predictions.

- **The constant value.** A watch that always shows its calibration value stayed within 5 ± 8 mmHg in two real tests at rest, according to an unpublished analysis cited in a review. At night its mean error would be 14 to 17 mmHg, by our calculation.
- **The average night.** A fixed fall for everybody, taken from the same people, would have had an error of 0 ± 7.2 mmHg in 50 people in Oslo and of 0 ± 13.1 mmHg in 78 patients in Osaka. The tested devices had 1.6 ± 4.9 and −4.2 ± 5.3 mmHg. A program with only the clock and the heart rate has not been tested as a rival in the papers we hold.
- **A rule between heartbeats.** In 15 young volunteers, the error was 1.3 ± 7.6 mmHg for known people and 0.2 ± 12.1 mmHg for a new one, with four given pressures. For a new person, the spread was 1.3 times lower than with the best other learned method for the systolic pressure, and 1.1 times for the diastolic pressure. The main text contains no comparison with a constant value.
- **An artery model.** It lowered the systolic and diastolic errors by 25% with a ring in 6 people, and by 12% with a wristband in 23 patients, always for people whom the network knew. Over the whole curve, the error with the wristband hardly changed in the preferred variant, and in others it became somewhat smaller or larger.
- **The borrowed flow.** If the whole flow is read 10% too high, the resistance comes out 9% too low and the compliance 10% too high. The pressure does not change and gives no warning.
- **The interval.** A width taken from known people covers about 78% for a new person instead of 95%, if the errors are normally distributed.
- **One patient.** In Osaka, a wristband passed the test for the night and called 12 of 48 patients with a sufficient fall insufficient.
- **Guidelines.** Those of the United States (2025) and Europe (2023 and 2024) advise against devices without a cuff for the diagnosis of high blood pressure. The Korean one (2026) contains a weak recommendation for use outside the practice.
- **Digital twins.** In the papers we hold, no twin of the blood pressure predicted a change that was measured afterwards.

## 8. Open questions

- **Does physiology help a device for new people?** The network of §3 was trained for single known people only, and that of §2 was tested on 15 people with four given pressures each. A test needs many people, a division by person, one ordinary calibration, and the rivals of §1.
- **How much of the fall at night comes from the signal?** A device may also use the time of day, the posture, or the heart rate. A second program, trained with these quantities and without the shape of the wave, would show it in the same test.
- **Do the devices recognise people whose pressure does not fall?** In Oslo nobody had a rising pressure at night. The study in Osaka had 30 patients with less than 10%. These people matter most and are few in the studies.
- **How long does a calibration last?** Studies of weeks exist, partly by the makers. We hold none that follows a device over a year of changing drugs and changing health.
- **Can the volume of the heartbeat be measured by the wearable itself?** Without an independent flow, resistance and compliance have no reliable size. A comparison with ultrasound or MRI in the same people would show how far a wearable gets.
- **Are normal values of the cuff valid for other devices?** The limits for high pressure and for the fall at night come from cuffs. A device that shows 75% of the fall needs other limits or a correction, and either has to be tested in new people.
- **Does it help patients?** According to the American statement of 2026, none of the data from these devices has been linked to what later happened to the patients [Cohen et al. 2026 (AHA statement), Abstract].

## 9. Check yourself

**Explain**

1.  A ring was set with a cuff and compared with the same cuff ten minutes later, in 85 people at rest. The error was 0.5 ± 6 mmHg. Why does this say little about the ring?
2.  Readings of a watch and of a cuff from 200 people lie close to one line, with a correlation of 0.93. How can a device without a working sensor reach this?
3.  Two people have the same pressure curve. A network returns a resistance for one that is 10% lower than for the other. Give two explanations.

**Estimate**

4.  A woman has 150 mmHg by day, and her pressure falls by 12% at night. Her watch was set by day and follows 60% of each change. Which fall does it show? How is she classified?
5.  A person has a mean pressure of 95 mmHg and a flow of 5 L/min. Calculate the resistance in mmHg·s/mL. What comes out if the flow is read as 6 L/min?
6.  A device has an error of 0 ± 6 mmHg in people from the training and 0 ± 9 mmHg in new people. How wide is the 95% interval for a new person? Which share does the interval from the training people cover?

**Diagnose**

7.  In a diagram of watch against cuff, the readings of each person form a horizontal row. What does this mean?
8.  A network was trained on 80% of the heartbeats of each person and tested on the other 20%. The error is 3 mmHg. What do you ask?
9.  A device passes a drug test with an error of 2 ± 5 mmHg after four weeks of treatment. Which number do you look for in the paper?

**Decide**

10. A patient brings the report of his watch: “Your pressure does not fall at night.” He asks whether he should take his tablets in the evening. What should be found out first, and how?
11. A clinic is offered a digital twin that reproduces the blood pressure of 100 patients within 3 mmHg. Which question decides whether it is of use?

**Research**

12. Design a study that shows whether an artery model in the network improves the estimate of the fall at night. Name the people, the reference, the rivals, the division of the data, and what has to be fixed in advance.

Answers

1.  The pressure hardly changes in ten minutes at rest. The calibration value alone would probably have a similar error, so that the test cannot tell the ring from a constant value. It does not show either that the ring measures nothing. An error of the cuff would also remain hidden, because the same cuff was used twice. A change of the pressure within the people is missing.
2.  Each device was set at the pressure of its owner. The differences between the people then appear in both values, although no device follows a change. One should look at the changes within each person.
3.  The vessels of the two may really differ, together with the flow. Or the flow of one was read about 10% too high, for example because the borrowed stroke volume was wrong. The pressure cannot separate the two.
4.  Her pressure falls by 18 mmHg to 132 mmHg. The watch shows a fall of 10.8 mmHg, which is 7.2%. She is classified as a person with an insufficient fall, although her true fall is above 10%.
5.  5 L/min are 83.3 mL/s, so the resistance is 95 ÷ 83.3 = 1.14 mmHg·s/mL. With 6 L/min it is 0.95 mmHg·s/mL, 17% lower, for the same pressure.
6.  ± 1.96 × 9 = ± 17.6 mmHg. The interval from the training people is ± 11.8 mmHg and covers about 81% of the errors in new people, if they are normally distributed.
7.  The watch shows the same value while the pressure changes. It repeats the calibration. The authors of a review call such rows a sign that changes are not measured at all [Mukkamala et al. 2025, Recent Publications Continue to be Problematic].
8.  How large the error is in people who were not in the training. Neighbouring heartbeats of one recording are almost equal, so that the test is easy. One also asks how much the pressure changed, and what the mean pressure of each person alone would achieve.
9.  The change of the reference pressure from the calibration to the test. If it was below 5 mmHg on average and similar in all patients, the calibration value would have passed as well. If it was larger, one compares the error with it. After a fall of 10 mmHg, a device that shows half of it has a mean error of 5 mmHg and still passes. One also asks whether the device recognised in whom the drug worked well.
10. Whether the pressure really does not fall. The best evidence is a measurement with an arm cuff over 24 hours, repeated if the result is close to 10%. In the study in Osaka, with another device, 12 of 40 such reports did not agree with the arm cuff. The time of taking tablets is a matter for the doctor and is not answered by the watch.
11. Whether it predicted changes before they happened, for example the effect of a drug in many patients, and whether its error was smaller than that of “no change” and of the average effect in other patients. The 3 mmHg describe a fit.
12. One possibility: several hundred people, treated and untreated, with a planned share of people whose pressure does not fall. The reference is the ambulatory cuff, with a second cuff device for the calibration on another day. The networks with and without the artery model are identical in all other respects. Rivals are the calibration value, the average fall, and a network that receives only the time, age, and heart rate. The data are divided by person, best with a second hospital for the test. There are three end points. The first is the mean and the spread of the difference between shown and measured fall, which a constant offset cannot pass. The second is the share recognised correctly, separately for people with and without a sufficient fall, which the answer “falls enough” for everybody cannot pass. The third is the difference in the spread between the networks with and without the artery model, which answers the question. Both also have to do better than the program with time, age, and heart rate, because otherwise neither has shown that it uses the shape of the wave. These, the number of people, and the treatment of missing nights are fixed in advance.

## 10. Limits of the evidence

**In short.** The two networks with physiology were tested in 15 and 29 people, on recordings with a finger cuff as the reference, by their own authors. The three device studies of 2026 that we read have 50 to 768 people and were partly paid for or carried out by the makers. Results on other devices are known to us only from other papers. The rivals for the night are our own calculations, and those at rest come from reviews.

- **The calculations are illustrations.** The patient is made up, and a real watch does not follow the same share of every change. The rivals in §1 use published means and standard deviations.
- **The interval is an estimate.** The 78% rest on a normal distribution and on an average of the spread over 15 people. In single people the share can be much higher or lower.
- **Shared volunteers.** The studies of §2 and §3 both use a dataset of the same laboratory with the name ring-CPT. Some volunteers may be counted in both.
- **Supplements and abstracts.** We do not hold the supplements of Sel et al. and Qiu et al. Of the European recommendations of 2023 we hold only the abstract. The European guidelines and the Korean one are known to us through a review whose authors took part in the Korean one.
- **Cited studies.** The results for the devices of Aktiia, Samsung, and Sky Labs come from reviews, one of them by authors who develop other methods without a cuff [Mukkamala et al. 2025, Footnotes] or were paid by makers. We have not read the original papers.
- **References.** The finger cuff of §2 and §3 has errors of its own as well. A part of every scatter between device and cuff belongs to the cuff.
- **Not treated.** Children, pregnancy, irregular heart rhythm, and use in intensive care, where other rules apply. Several of the studies excluded such people.

**To remember.** The numbers for the devices are a picture of 2026. The two questions behind them last longer: did the pressure change in the test, and was the person new?

Table of evidence

| Result                                  | Source                                      | Kind of evidence                                                                                           | People and division of the data                                                                                |
|:----------------------------------------|:--------------------------------------------|:-----------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------|
| Calibration value passes a test at rest | Mukkamala et al. 2025, Stergiou et al. 2022 | unpublished analysis of the authors’ own data                                                              | two tests of cuffs, number of people not stated                                                                |
| Rivals for the night                    | ours, from Hove et al. and Hongyo et al.    | calculation from mean and standard deviation                                                               | 50 and 78 people                                                                                               |
| Rule between heartbeats                 | Sel et al. 2023                             | learned model against a finger cuff                                                                        | 15 volunteers, other heartbeats of the same person, and each person left out once                              |
| Artery model in the network             | Osman et al. 2026                           | learned model against a finger cuff                                                                        | 6 and 23 people, other heartbeats of the same person                                                           |
| Resistance and compliance               | Osman et al. 2026                           | against values from the same flow, and against simulated people whose pressure came from the same equation | the same people, 50 simulated                                                                                  |
| Interval for a new person               | ours, from Sel et al.                       | calculation with a normal distribution                                                                     | 15 volunteers                                                                                                  |
| Fall at night, upper arm                | Hove et al. 2026                            | against an ambulatory cuff, three authors from the maker                                                   | 50 people, 1 night. Whether they were new to the program: not stated                                           |
| Fall at night, wristband                | Hongyo et al. 2026                          | against an ambulatory cuff, paid for by the maker                                                          | 78 treated patients, none of them used for the training [Hongyo et al. 2026, Alysis-001 algorithm development] |
| Six tests, finger                       | Qiu et al. 2026                             | against catheter and cuffs, by the developers                                                              | 768 people. Whether they were new to the program: not stated in the main text                                  |
| Digital twins                           | Lwele and Chikweto 2026, preprint           | review                                                                                                     |                                                                                                                |

**To remember.** Only one row tests a physics-informed network in people whom it did not know. It has 15 volunteers and four given pressures.

## Further reading

- Mukkamala et al. (2025): a clear and critical review, with the constant value and other rivals (Mukkamala et al. 2025).
- Cohen et al. (2026): the statement of the American Heart Association, with a table of the test protocols (Cohen et al. 2026 (AHA statement)).
- Stergiou et al. (2022): the European statement that explains the difference between measuring and following (Stergiou et al. 2022 (ESH statement)).
- Hongyo et al. (2026): an open account of a passed test and of the patients who were classified wrongly (Hongyo et al. 2026).
- Sel et al. (2023): the network with a rule between heartbeats (Sel et al. 2023).
- Osman et al. (2026): the network with the artery model, with a frank passage on the borrowed volume (Osman et al. 2026 (PMC copy)).
- Related lectures: Lecture 5 §1 for the level of a pressure, Lecture 10 for the way from a paper to clinical use, cm2 for models of the arteries, and pn5 §7 for intervals that count patients.

## References

- Bustamante-Rodríguez et al. 2026. Wearable, cuffless, and portable devices for blood pressure monitoring (2015–2025): a scoping review of technologies, calibration, clinical validation, and regulatory frameworks. https://pmc.ncbi.nlm.nih.gov/articles/PMC13506816/
- Clinical Hypertension review 2026. To be (IIb), or not to be (IIb) – That is the current status of cuffless blood pressure monitoring device. https://clinicalhypertension.org/DOIx.php?id=10.5646/ch.2026.32.e40
- Cohen et al. 2026 (AHA statement). Cuffless Devices for the Measurement of Blood Pressure: A Scientific Statement From the American Heart Association. https://pmc.ncbi.nlm.nih.gov/articles/PMC13335599/
- Hongyo et al. 2026. Evaluation of Alysis-001 cuffless blood pressure estimation algorithm against the European Society of Hypertension awake/asleep test criteria in hypertensive patients. https://pmc.ncbi.nlm.nih.gov/articles/PMC13736482/
- Hove et al. 2026. Nocturnal blood pressure dipping in adults: a comparison between cuffless and ambulatory blood pressure monitoring. https://pmc.ncbi.nlm.nih.gov/articles/PMC13873439/
- Lwele and Chikweto 2026. Cardiovascular Digital Twins from Physics Based to Data Driven Approaches. https://arxiv.org/abs/2608.02135
- Mukkamala et al. 2025. Cuffless Blood Pressure Measurement: Where Do We Actually Stand?. https://pmc.ncbi.nlm.nih.gov/articles/PMC12331212/
- Osman et al. 2026. Cardiovascular digital twins using a Windkessel physics informed neural network. https://www.nature.com/articles/s41746-026-02610-9_reference.pdf
- Osman et al. 2026 (PMC copy). Cardiovascular digital twins using a Windkessel physics informed neural network. https://pubmed.ncbi.nlm.nih.gov/41965786/
- Qiu et al. 2026. Clinical Validation of Photoplethysmography‐Based Finger Cuffless Blood Pressure Monitoring Following European Society of Hypertension Recommendations. https://pmc.ncbi.nlm.nih.gov/articles/PMC13889062/
- Sel et al. 2023. Physics-informed neural networks for modeling physiological time series for cuffless blood pressure estimation. https://www.nature.com/articles/s41746-023-00853-4.pdf
- Stergiou et al. 2022 (ESH statement). Cuffless blood pressure measuring devices: review and statement by the European Society of Hypertension Working Group on Blood Pressure Monitoring and Cardiovascular Variability. https://ora.ox.ac.uk/objects/uuid:f4fbfdca-7536-443f-9b0c-495369041ebf/files/sj098zc05h
- Stergiou et al. 2023 (abstract). European Society of Hypertension recommendations for the validation of cuffless blood pressure measuring devices: European Society of Hypertension Working Group on Blood Pressure Monitoring and Cardiovascular Variability. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/37303198?resultType=core&format=json
- Validating cuffless devices (review). Validating cuffless continuous blood pressure monitoring devices. https://pmc.ncbi.nlm.nih.gov/articles/PMC9971997/
