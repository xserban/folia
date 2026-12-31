# The aorta: pressure, narrowing, and wall

Source: https://xserban.github.io/folia/pinn-cardio/posts/hc5-aorta-arterial-tree/ · Version 0.10 (2026-12-30) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Fierley et al. 2026, Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what images of the aorta reveal about the pressure in it, and what they leave open. It follows a made-up patient whose aorta has narrowed again after an operation, calculates three pressure differences for the same narrowing, and compares published flow models with the catheter and with simple cuffs. Shorter parts treat aneurysms, damage of the wall, and models of the whole arterial tree. It helps to have read Lecture 1, which introduces the levels of evidence. Other medical knowledge is not needed. Nothing in the lecture is medical advice.*

## Introduction

The aorta is the largest artery. It leaves the heart, turns downwards in the chest, and supplies the whole body. Three of its diseases are treated in this lecture. It can be narrowed from birth, it can widen into an aneurysm, and its wall can tear. In all three, doctors decide with the help of a single number, a pressure difference or a diameter.

The introductory patient has the first disease. An aortic coarctation is a narrowing present from birth, usually where the aorta has given off the arteries to the head and arms. The heart has to pump against it, and the blood pressure rises in front of it. An operation or a balloon widens the narrow part, but this does not end the matter. High blood pressure persists in up to one third of the patients after the repair [Fierley et al. 2026, Introduction], and the narrowing can return.

**Running example.** A woman of 24 years was operated on for a coarctation as a child. Her blood pressure has risen, and an MRI scan shows a new narrowing. The aorta is narrowed from 20 to 10 mm. It has lost 50% of its diameter there, and 75% of its area. The scan also measures the velocity of the blood. In front of the narrowing it reaches 0.8 m/s at the peak of the beat, averaged over the cross-section. The question is whether a catheter should now measure the pressure difference across the narrowing. **The patient is made up,** and nothing in this lecture is advice for the treatment of a real patient.

| Line              | For this patient                                                                                                                                                  |
|:------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Decision**      | Measure the pressure difference by catheter now, or continue with scans and cuffs                                                                                 |
| **Measured**      | The shape of the aorta and the velocity of the blood, by MRI. The pressure by cuff, 138 over 82 mmHg at the right arm and a systolic value of 120 mmHg at the leg |
| **Assumed**       | The stiffness of the wall, the pressure from which each beat starts, and a flow like that during the scan                                                         |
| **Computed**      | The rise of the pressure in each beat, and the pressure difference across the narrowing                                                                           |
| **Compared with** | The catheter, in other patients                                                                                                                                   |

The pressure difference matters because recommendations use it. A preprint of 2026 states the common limit for a treatment as 20 mmHg or more [Nair et al. 2026 (preprint), Section 1 Introduction]. With cuffs the patient has 18 mmHg. The images permit other values, and the lecture shows that three of them lie above 20 and mean different things.

One question returns in every section: how far would one get without the learned model, with the same measurements? The simple rival is therefore named each time before the result.

**Outline.** §1 asks what a measured velocity says about pressure, and contains the main calculation. §2 treats the narrowing: three pressure differences in one vessel, flow models compared with the catheter in patients, and the cuffs as their rival. §3 turns to aneurysms and to the number of cases after which a fast copy of a simulation pays. §4 asks whether networks can recognise damage of the wall, and §5 whether a model of the whole arterial tree needs a network. The levels of evidence are defined in Lecture 1 §4.

**To remember.** If someone states “the gradient” of a narrowed aorta, ask between which two places, at which moment of the beat, and with which method it was obtained.

## 1. Pressure in the aorta from flow

**In short.** A measured velocity shows when the pressure in the aorta rises. The height of the rise depends on the stiffness of the wall: the same velocity gives 32 mmHg in a flexible aorta and 51 mmHg in a stiffer one, as long as no wave returns. The level from which the pressure rises is not contained in the flow at all. A cuff on the arm supplies it, with errors of its own.

An MRI scanner measures velocities and shapes, and no pressures. A flow model or a network that announces a pressure has therefore added something. This section separates what the images provide from what is added.

### Shape, height, and level

When the heart ejects blood into the aorta, the wall yields, and a wave of pressure runs along the vessel. As long as this wave travels in one direction only, pressure and velocity rise together, and the two are proportional:

$$
\Delta p = \rho\, c\, \Delta U.
$$

Here $\Delta U$ is the change of the mean velocity, $\rho$ the density of the blood, about 1060 kg/m³, and $c$ the speed of the wave, the pulse wave speed. The wave is much faster than the blood. The stiffer the wall, the faster it runs.

In front of the narrowing, the velocity of the patient rises from almost zero to 0.8 m/s in each beat. In a flexible aorta with a wave speed of 5 m/s, the pressure rises by 32 mmHg. If her aorta is stiffer, with 8 m/s, the same velocity means 51 mmHg.

> **Calculation.** Height of the pressure rise: 1060 kg/m³ × 5 m/s × 0.8 m/s = 4,240 Pa; ÷ 133.3 Pa per mmHg = 32 mmHg

> **Calculation.** Height in a stiffer aorta: 1060 × 8 × 0.8 = 6,784 Pa; ÷ 133.3 = 51 mmHg

Both numbers count only the wave that comes from the heart. A narrowing sends part of it back, so for this patient they are a lower estimate. How much is missing is shown below, under returning waves.

The scan is the same in both cases, and neither number says from where the pressure rises. A beat from 60 to 92 mmHg and one from 90 to 122 mmHg fit the velocity equally well.

A pressure curve thus consists of three pieces of information with different origins:

| Part of the curve                  | Where it comes from                                                                          | If it is wrong                                            |
|:-----------------------------------|:---------------------------------------------------------------------------------------------|:----------------------------------------------------------|
| **Shape**, the course in time      | the measured velocity, during the early rise                                                 | the peak comes too early or too late                      |
| **Height** of the rise             | the stiffness of the wall, as the wave speed, which may be measured in the images or assumed | an error of 10% in the wave speed gives 10% in the height |
| **Level** at which the rise begins | a pressure measured elsewhere, or an assumption                                              | the whole curve is shifted                                |

That the level is missing has a simple reason. Blood is moved by differences of pressure. If the pressure were 30 mmHg higher everywhere, inside the vessel and around it, the blood would flow in the same way. The equation of motion contains only the change of the pressure from place to place.

**Figure 1.** One measured velocity fits many pressure curves. The upper curve is the velocity of the patient. The shaded band below contains the pressure curves for wave speeds of 3.3 to 10 m/s and starting levels of 60 to 90 mmHg. *Try:* change the wave speed, then the starting level, and watch which of the two changes the height. *Simplified:* one wave in one direction, so the pressure returns to its starting level when the velocity does. In a real aorta it falls slowly until the next beat.

Figure 1 is no statistical interval. It shows which curves the measurement permits if the stiffness and the level are known only within these limits and no wave returns.

Where the formula comes from

Consider a wave front that runs along the vessel with the speed $c$. In a short time $\Delta t$ it passes a piece of blood of the length $c\,\Delta t$. For each unit of cross-section, this piece has the mass $\rho\, c\,\Delta t$, and its velocity rises by $\Delta U$. The force that causes this is the pressure difference $\Delta p$ across the front, and it acts during $\Delta t$. Force times time equals mass times change of velocity:

$$
\Delta p\,\Delta t = \rho\, c\,\Delta t\,\Delta U.
$$

Dividing by $\Delta t$ gives the formula. The velocity of the blood was neglected against $c$, and so was friction. This is standard background, and cm3 §3 in the series on computational cardiovascular modelling derives the wave speed from the stiffness.

**To remember.** The formula is Newton’s law for a wave front. It holds for one front running in one direction, in a vessel whose stiffness does not change along the way.

**To remember.** Divide every pressure obtained from images into shape, height, and level, and ask for the source of each. A model that reports a pressure in mmHg has received the level from somewhere.

### Waves that return

Part of each wave is reflected where the arteries branch or change their stiffness, and a narrowing reflects as well. A wave from a narrower or stiffer part raises the pressure, like the first one. But it slows the blood down, because it pushes against the flow. Pressure and velocity are then no longer proportional. A wave from a wider or softer part, such as an aneurysm, does the opposite: it lowers the pressure and speeds the blood up.

In the patient, the narrowing itself is the nearest place that sends waves back. If it lies 10 cm further on, the first of them returns after 40 ms, before the velocity has reached its peak. Suppose that a fifth of the pressure wave has come back at the moment of the peak. The measured velocity of 0.8 m/s then belongs to a pressure rise of 48 mmHg instead of 32. The formula for one wave would be a third too low. The share of a fifth is our choice, to show the direction and the size of the error.

> **Calculation.** The first returning wave in the patient: Way to the narrowing and back: 2 × 0.10 m = 0.20 m; 0.20 m ÷ 5 m/s = 40 ms

> **Calculation.** The rise with a returning wave: Velocity: the wave going forward gives +u, the returning one takes 0.2 u away, and 0.8 u = 0.8 m/s, so u = 1.0 m/s; Pressure of the wave going forward: 1060 × 5 × 1.0 = 5,300 Pa = 39.8 mmHg; Pressure of the returning wave: 0.2 × 39.8 = 8.0 mmHg; Together: 48 mmHg

The formula is therefore safe only in the first part of the beat, before the first reflection arrives. For the rest, one needs more than the velocity. One way is a model of the vessel that contains the reflections (cm3 §§4 and 5 in the series on computational cardiovascular modelling). The other is the area of the vessel over the beat, since the wall widens with the pressure whatever the direction of the waves.

**To remember.** Waves that return from a narrowing or a stiffer part raise the pressure and lower the velocity. A pressure peak calculated from the velocity with the simple formula is then too low. After a reflection at a wider part it is too high.

### The stiffness from the same scan

The wave speed can be obtained from the images. The velocity is recorded in two planes, and the distance between them is divided by the delay of the pulse. The difficulty is the short delay. Over 10 cm, a wave of 5 m/s needs 20 ms, which is no longer than the time between two images in many recordings. If the delay is read 10 ms too long or too short, the result lies between 3.3 and 10 m/s, and the height of the pressure rise between 21 and 64 mmHg. Planes that are further apart and a fit to the whole curve reduce this error.

> **Calculation.** Wave speed from two planes that are 10 cm apart: True delay: 0.10 m ÷ 5 m/s = 20 ms; Read 10 ms too long: 0.10 ÷ 0.030 = 3.3 m/s, height 21 mmHg; Read 10 ms too short: 0.10 ÷ 0.010 = 10 m/s, height 64 mmHg

Such a value is also an average between the planes. After a repair, the stiffness can change within a few centimetres.

A single plane can be enough if the area is measured as well as the velocity. During the early rise, the additional flow fills the widening vessel behind the wave front, so the wave speed is the increase of the flow divided by the increase of the area [Mercuri (PhD thesis), Section 6.2.2 Mechanical properties]. Such methods rely on a part of the beat without returning waves [Alastruey et al. 2023, 3.2.3. Pulse-wave velocity]. In our patient this part lasts about 40 ms, which is hardly more than two images, and a wave returning from the narrowing makes the calculated wave speed too low. The images also need a high spatial resolution [Mercuri (PhD thesis), Section 6.2.2 Mechanical properties], because the widening is small. If the stiffness stays the same during the beat, the area then gives the height of the pressure at every moment, returning waves included. The level is still missing, because the stiffness and the area only say how far the pressure has moved from its starting point.

**To remember.** Ask over which distance the wave speed was measured and how many images were recorded per second. An error of the wave speed passes unchanged into the height of the pressure, and a delay read as half its true length doubles the height.

### A network in one healthy volunteer

Kissas et al. used a physics-informed neural network to obtain the pressure in the aorta from MRI (Kissas et al. 2019). They examined one healthy woman of 27 years [Kissas et al. 2019, Section 3.3 Flow through the aorta/carotid bifurcation of a healthy human subject, ‘3.3.2…]. Area and velocity were measured in four planes of the aorta and in one carotid artery. The network received the measurements of the carotid artery and of the first and last plane [Kissas et al. 2019, Section 3.3 Flow through the aorta/carotid bifurcation of a healthy human subject, ‘3.3.1…], and was tested on a plane in between. There, the velocity agreed well with the measurement and was slightly too high [Kissas et al. 2019, Section 3.3 Flow through the aorta/carotid bifurcation of a healthy human subject, ‘3.3.4…].

The three parts of the pressure can be assigned:

- **Shape:** from the measured area, by a law that links area and pressure. The wall widens when the pressure rises.
- **Height:** from the stiffness in this law. It was not measured but taken from an empirical relation in the literature [Kissas et al. 2019, Section 2.1 A simplified model of pulsatile flow in arterial networks].
- **Level:** also from outside. The authors state that the balance of momentum alone is not sufficient for the absolute pressure [Kissas et al. 2019, Section 2.2 Physics-informed neural networks]. For the volunteer they used diastolic values from the literature [Kissas et al. 2019, Section 2.2 Physics-informed neural networks].

The pressure itself was not measured. The paper says that it lies between 80 and 120 mmHg, as in a healthy person [Kissas et al. 2019, Section 3.3 Flow through the aorta/carotid bifurcation of a healthy human subject, ‘3.3.3…]. This is a weak test, because the lower end was put in and the stiffness is that of an average person. For velocity and area, the study therefore has a comparison with a measurement, in one person, and for the pressure it has none (on such comparisons see Lecture 1 §4).

Which rival has the same inputs? The law of the wall itself. The measured area of any plane, inserted into the law with the same stiffness and the same level, gives a pressure curve without any network. What remains for the network is to connect the planes: it smooths the measurements, makes them agree with the conservation of mass and momentum, and gives values between the planes. We found no comparison with this rival in the paper, so it is unknown how much the network adds to the pressure. For an artery in the neck, a similar comparison can be estimated, and the formula comes close to the network (pn1 §7 in the series on physics-informed networks).

**To remember.** A pressure in the normal range is no confirmation if the starting level was taken from the normal range. Ask for the pressure that the law of the wall gives alone, with the same constants.

### The cuff on the arm as the rival

The cheapest source of a level is the cuff. It measures the pressure in the arm and not in the aorta, and the two differ. The peak is usually higher in the arm, because the wave changes on its way. In a computer model of the arteries from birth to the age of 20 years, the rise from the lowest to the highest pressure was in the arm 1.15 to 1.39 times that in the aorta [Pressure and Flow Relations in the Systemic Arterial Tree Th, Results], and it increased with the age. Devices with a cuff therefore estimate the aortic pressure from the curve recorded at the arm.

Shoji et al. tested one such device in 36 patients who had a catheter examination of the coronary arteries, with both measurements at the same time. We hold only the abstract (Shoji et al. 2017 (abstract)). For the aorta, the device read 4.6 ± 9.9 mmHg too low for the systolic pressure and 18.5 ± 10.6 mmHg too low for the difference between systole and diastole [Shoji et al. 2017 (abstract), ¶4]. The abstract gives the numbers with a minus sign and says that the device tends to lower values, which is why we read them so. Together they mean that the diastolic pressure was about 14 mmHg too high. According to the authors, the errors come mainly from the calibration with the arm cuff [Shoji et al. 2017 (abstract), ¶4] and not from the calculation that follows.

> **Calculation.** Diastolic pressure implied by the two mean differences: Diastolic = systolic − pulse pressure; Difference of the cuff from the catheter: −4.6 − (−18.5) = +13.9 mmHg

The cuff thus supplies a level that a velocity cannot supply, and it does so with an error that every model inherits. If a model receives the diastolic pressure from the cuff, its curve begins at the wrong place by the same amount. In return, the cuff already says something about the height. In the patient of our example it shows 138 mmHg over 82, a rise of 56 mmHg in the arm.

**To remember.** Compare a pressure model of the aorta with the cuff alone, since the model needs the cuff anyway. The model has to be better than its own input, measured against a catheter.

## 2. A narrowed aorta

**In short.** One narrowing has several pressure differences. In our patient they are 23, 38, and 41 mmHg, depending on the place and the method. With a slightly milder narrowing or less flow, some of them pass 20 mmHg and others do not. In three small studies, classical flow models agreed with the catheter within a few mmHg on average. In a fourth, with values for single patients, the model was 9 mmHg too low, and ten patients could not show whether it was better than two cuffs. For physics-informed networks we found only a conference abstract without numbers.

### Three pressure differences in one vessel

In the narrowing the same amount of blood passes through a smaller opening, so it must flow faster. The pressure falls where the blood is accelerated. Behind the narrowest point the blood leaves as a jet, which mixes with the slower blood around it. Part of the pressure returns there, and the rest is lost in eddies.

In the narrowing, the diameter of the patient’s aorta is halved and the area falls to a quarter. The velocity rises from 0.8 to 3.2 m/s.

- **Down to the narrowest point** the pressure falls by 38 mmHg. [Calculation: Pressure fall to the narrowest point: Speed there: 0.8 × (20 ÷ 10)² = 3.2 m/s; ½ × 1060 × (3.2² − 0.8²) = 5,088 Pa = 38 mmHg] This is what a pressure sensor in the narrowing itself would notice.
- **Across the whole narrowing** only 23 mmHg are lost for good. [Calculation: Lasting loss: ½ × 1060 × (3.2 − 0.8)² = 3,053 Pa = 23 mmHg] The remaining 15 mmHg return behind it. This is closest to what a catheter measures between the ascending aorta and a place far below the narrowing.
- **The rule of ultrasound** gives 41 mmHg. [Calculation: The rule of ultrasound: 4 × 3.2² = 41 mmHg] It uses only the highest velocity $V$ and calculates $4V^2$. It estimates the fall to the narrowest point and leaves out the velocity in front of it.

The return of the pressure is called pressure recovery. The formulas behind the three numbers are

$$
\Delta p_\text{narrowest} = \tfrac12\rho\,(U_t^2 - U^2), \qquad \Delta p_\text{lasting} = \tfrac12\rho\,(U_t - U)^2, \qquad \Delta p_\text{ultrasound} = 4\,U_t^2,
$$

with the mean velocity $U$ in front of the narrowing and $U_t$ in it. In the third formula, the velocity is inserted in m/s, and the result is in mmHg. cm5 §3 derives the lasting loss. All three describe one moment, the peak of the beat, and leave out friction, the acceleration of the blood during the beat, and the fact that the jet becomes a little narrower than the opening. For the case in cm5, a full simulation found about twice the values of such formulas. They show the pattern, and their size is approximate.

**Figure 2.** The same narrowing has three pressure differences, and they reach 20 mmHg at different widths. *Try:* set the narrowing to 45% of the diameter. The lasting loss is then below 20 mmHg, and the other two values are above it. Then lower the velocity. *Simplified:* one moment of the beat, a flat velocity profile, no friction, and no side vessels. The narrowing is given in per cent of the diameter.

The values react strongly to the state of the patient. All of them grow with the square of the flow. If the heart ejects 10% less blood than during the scan, the lasting loss falls from 23 to 19 mmHg, below 20. After exercise, or under a drug that stimulates the heart, they are higher than at rest.

> **Calculation.** The three values for a flow 10% smaller: All three grow with the square of the flow: 0.9² = 0.81; Lasting loss: 0.81 × 22.9 = 19 mmHg; Fall to the narrowest point: 0.81 × 38.2 = 31 mmHg; Rule of ultrasound: 0.81 × 41.0 = 33 mmHg

**To remember.** Two correct methods can differ by a factor of almost two for a narrowing of 50%, and by more for a milder one. Before two values are compared, both must refer to the same places, the same moment, and the same flow.

### Which difference the decision uses

A catheter usually reports the difference between two peaks: the highest pressure above the narrowing minus the highest pressure below it. The two peaks do not occur at the same instant, since the wave needs time to pass. This *peak-to-peak* value is therefore a fourth definition, which exists at no single moment of the beat.

We do not hold the guidelines themselves. A clinical study of 2026 quotes the rules of the American and European societies by which its patients were managed (Fierley et al. 2026). A catheter examination was recommended in one of three cases:

- a mean pressure difference by ultrasound above 20 mmHg [Fierley et al. 2026, Study design and population],
- a mean difference above 10 mmHg if the heart pumps poorly [Fierley et al. 2026, Study design and population],
- high blood pressure together with more than 20 mmHg between arm and leg [Fierley et al. 2026, Study design and population].

The European rules add a narrowing of more than 50% together with high blood pressure [Fierley et al. 2026, Study design and population].

The word *mean* is important here. In the same study, the median over all visits was 32.5 mmHg for the largest difference by ultrasound [Fierley et al. 2026, Study design and population], 16.5 mmHg [Fierley et al. 2026, Study design and population] for the mean difference by ultrasound, and 2.5 mmHg [Fierley et al. 2026, Study design and population] for the difference between arm and leg. Three measures of the same group thus lie above, near, and far below 20.

By these rules our patient is a borderline case in every respect. Her cuffs differ by 18 mmHg, her narrowing has exactly 50%, and the 41 mmHg of the ultrasound rule are a peak and no mean. The computed loss of 23 mmHg belongs to one moment and corresponds to none of the three. It can at best be set beside a catheter value, and the next part shows how well that works. A value for which a limit was made would be the mean difference by ultrasound, or the catheter measurement itself. If this mean is taken over the ejection, and the velocity has the form drawn in §1, it is half of the peak value, about 20 mmHg, and again at the limit.

> **Calculation.** Mean of the ultrasound rule during ejection: Velocity: half a sine wave, so the average of its square is ½ of the highest value; ½ × 41.0 = 20 mmHg

**To remember.** Read a limit together with the measurement for which it was made. A limit of 20 mmHg for a mean value cannot be applied to a peak value.

### Flow models against the catheter

Can a flow model replace the catheter? For the coarctation, classical models were compared with it in patients. They solve the equations of the flow in the measured shape and contain no network. All four studies are small, and three of them are known to us only as abstracts.

| Study                             | Patients | Agreement with the catheter                                                                                                 | The less favourable part                                                                                                                                                |
|:----------------------------------|---------:|:----------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Goubergrits et al. 2015, abstract |       13 | Before treatment, a mean difference of −0.5 ± 3.3 mmHg [Goubergrits et al. 2015 (abstract), ¶4]                             | After treatment, +3.0 ± 2.9 mmHg [Goubergrits et al. 2015 (abstract), ¶4], where the computed difference was only about 7 mmHg [Goubergrits et al. 2015 (abstract), ¶4] |
| Itu et al. 2013, abstract         |        4 | A mean absolute error of less than 2 mmHg [Itu et al. 2013 (abstract), ¶4]                                                  | The authors call the results preliminary [Itu et al. 2013 (abstract), ¶4]. No interval                                                                                  |
| Ralovich et al. 2015, abstract    |        6 | An average difference of 2.4 mmHg before and 1.1 mmHg after the operation [Ralovich et al. 2015 (abstract), ¶4]             | 5.0 ± 3.0 mmHg [Ralovich et al. 2015 (abstract), ¶4] when the result of a treatment was predicted in advance                                                            |
| Mercuri, doctoral thesis          |       11 | The best of several definitions missed the catheter by 10 ± 8 mmHg [Mercuri (PhD thesis), Section 6.3.2 Pressure gradients] | Mean difference −9 mmHg, with limits of −28 and +10 mmHg [Mercuri (PhD thesis), Section 6.3.2 Pressure gradients]                                                       |

Classical flow models compared with a catheter in patients with coarctation. The numbers after ± are standard deviations, as we read the abstracts.

The studies did not compare the same quantity. Goubergrits et al. compared the pressure drop at the peak of the beat [Goubergrits et al. 2015 (abstract), ¶4], Itu et al. the peak difference of the catheter [Itu et al. 2013 (abstract), ¶4], and the abstract of Ralovich et al. does not define its difference. In the thesis the catheter value is the difference of the two peaks. The states differ as well. The abstract of Goubergrits et al. mentions a scan before the catheter examination [Goubergrits et al. 2015 (abstract), ¶4] and none after the treatment, and it says that the model predicted the reduction [Goubergrits et al. 2015 (abstract), ¶4]. Its values after the treatment may therefore be predictions made in advance.

The first line shows how a favourable average can be read for a single patient. If the differences follow a bell curve, about 95% of the patients lie between −7 and +6 mmHg before the treatment, and between −3 and +9 afterwards. With 13 patients, these limits are themselves uncertain. A computed 23 mmHg would then fit a catheter value between about 17 and 30. The published interval of −2.6 to 1.5 mmHg is narrower, because it belongs to the average of the group (see Lecture 1 §5).

> **Calculation.** Range for single patients from mean and standard deviation: Before treatment: −0.5 ± 1.96 × 3.33 = −7 to +6 mmHg; After treatment: 3.0 ± 1.96 × 2.91 = −3 to +9 mmHg

The catheter is no perfect reference either. A review states its precision as a few mmHg [Nolte and Bertoglio 2022, Catheterization (invasive)]. For the difference of two readings, it gives a standard deviation of about 5 mmHg in a laboratory model, and expects twice as much in the living body [Nolte and Bertoglio 2022, Catheterization (invasive)]. The errors in the thesis scatter by about as much, so a part of this scatter can come from the catheter. Their mean of −9 mmHg cannot be explained in this way, because random errors go in both directions. The review adds, however, that a catheter disturbs the flow and may read too high [Nolte and Bertoglio 2022, Catheterization (invasive)]. This could contribute to the mean, but the review gives no size. The errors in the three abstracts are smaller than the scatter expected in the living body, and the abstracts do not explain this. In the thesis, scan, cuffs, and catheter were typically not recorded at the same time [Mercuri (PhD thesis), Section 6.4 Discussion], so the flow could differ as well.

The thesis also shows how much the definition matters. For its first patient, one and the same simulation gives 1 mmHg as the difference of the two peaks, 9 across the narrow part at the peak of the beat, and 35 as the largest difference at any moment. The catheter showed 32 [Mercuri (PhD thesis), Section 6.3.2 Pressure gradients]. The author concludes that the model is not suitable for clinical use at this stage [Mercuri (PhD thesis), Section 6.5 Conclusion].

These results come from patients and were compared with the measurement that doctors use, which says more than a comparison with a simulation (see Lecture 1 §4). A network would need patients who were absent from its training. That requirement has no counterpart here, as long as nothing in a model was fitted to the catheter values of the group. In the thesis the model was adjusted to the arm cuff of each patient, and neither to the leg cuff nor to the catheter. With 4 and 6 patients, two of the four groups are hardly more than first tests.

**To remember.** Read the results before and after a treatment separately. In one study the mean error after the treatment was almost half of the computed difference that remained, and in another the prediction in advance was twice as far off as the calculation from the scan before the treatment. A doctor who plans a treatment needs the prediction in advance.

### Two cuffs as the rival

A simple rival needs no scan. One cuff at the arm and one at the leg show the pressure in front of and behind the narrowing. The thesis calls this the first step of the assessment [Mercuri (PhD thesis), Section 1.4.5 Aortic Coarctation]. The preprint quoted in the introduction considers it unreliable and cites a study with an average error of 72% [Nair et al. 2026 (preprint), Section 1 Introduction].

The thesis contains a table with all three values for its patients. We calculated the errors from it, a comparison that the thesis does not make. In the ten patients with a value from the cuffs, the flow model missed the catheter by 8.6 mmHg on average and the cuffs by 7.3 mmHg. The simplest rival measures nothing at all: the answer “20 mmHg” for everyone misses the catheter by 7.6 mmHg.

> **Calculation.** Errors in the ten patients with a cuff difference: Model: mean of the absolute errors 86 ÷ 10 = 8.6 mmHg, mean error −80 ÷ 10 = −8.0 mmHg; Cuffs: 73 ÷ 10 = 7.3 mmHg, mean error −5 ÷ 10 = −0.5 mmHg

> **Calculation.** One fixed value for everyone: Distances of the ten catheter values from 20 mmHg: 12 + 0 + 11 + 1 + 3 + 1 + 6 + 14 + 18 + 10 = 76; 76 ÷ 10 = 7.6 mmHg

**Figure 3.** Flow model and cuffs both miss the catheter by several mmHg on average, and ten patients cannot show which is closer. Each row is one patient of the thesis, ordered by the catheter value, and the line marks 20 mmHg. For one patient there is no value from the cuffs. *Simplified:* the catheter value is a difference of two peaks, and the value of the model belongs to one moment. Of several computed definitions, the one that agreed best is shown. Scan, cuffs, and catheter were not recorded at the same time.

The three numbers do not have the same definition. The catheter value is the difference of the two peaks, and the cuffs also compare the peak in the arm with the peak in the leg. The value of the model is the difference across the narrowing at the peak of the beat, for which the thesis found the best agreement. For the difference of the two peaks, the same simulations missed the catheter by about 18 mmHg. With this definition the model was clearly worse than the cuffs. The inputs differ as well. The model received an MRI scan and the pressure at the right arm [Mercuri (PhD thesis), Section 6.4 Discussion], but not the value at the leg. The catheter values were taken at rest and without sedation [Mercuri (PhD thesis), Section 6.4 Discussion].

> **Calculation.** The same model with the definition of the catheter: Absolute errors in the ten patients: 31 + 17 + 16 + 5 + 14 + 20 + 13 + 19 + 21 + 28 = 184; 184 ÷ 10 = 18 mmHg

> **Calculation.** The same comparison with the definition of the catheter: Error of the model minus error of the cuffs: mean 11.1 mmHg, standard deviation 7.3 mmHg; 11.1 ± 2.26 × 7.3 ÷ √10 = 6 to 16 mmHg

With the computed definition of Figure 3, the ten patients leave the question open. The errors of model and cuffs differ by 1.3 mmHg, and the 95% interval reaches from −5 to +8 mmHg, so either could be the better one. The scatter of the catheter itself, 5 to 10 mmHg by the review quoted above, is larger than this difference. All patients had also been chosen for a catheter examination, so low values are rare among them, which helps a fixed answer. At the limit of 20 mmHg the picture is the same: the model was on the side of the catheter in 7 of the ten, the cuffs in 8, and the answer “always above” in 8. Such a group cannot show whether a scan and a model add anything to the cuffs. It cannot show either that the cuffs are enough.

> **Calculation.** Difference between the two methods in the same patients: Error of the model minus error of the cuffs: mean 1.3 mmHg, standard deviation 8.9 mmHg; 1.3 ± 2.26 × 8.9 ÷ √10 = −5 to +8 mmHg

> **Calculation.** Agreement with the catheter at the limit of 20 mmHg, same ten patients: Catheter at or above 20 mmHg: 8 of 10; Model on the same side: 7 of 10; Cuffs on the same side: 8 of 10; The answer “always above”: 8 of 10

The cuffs have limits that the group does not show. The artery of the left arm can itself be narrowed, which hides the difference if the pressure is taken there. Another limit is shared with the catheter. When small side vessels carry blood around the narrowing, the pressure difference shrinks although the narrowing is severe, and the catheter shows this small value too. A cuff also says nothing about the place of the narrowing or the result of a planned treatment. For these questions an image is needed, and perhaps a model.

**To remember.** Before a flow model is judged, let the cuffs and one fixed value make the same prediction for the same patients, and ask whether the group is large enough to tell the three apart. The scan can be needed for other reasons, such as the place of the narrowing.

### What networks have shown

**A physics-informed network against the catheter.** We found one study with this comparison. Jara et al. presented it at a conference in 2025, and only a short abstract is open to us (Jara et al. 2025 (ISMRM abstract)). Two networks receive the area and the mean velocity in the ascending aorta and at the diaphragm [Jara et al. 2025 (ISMRM abstract), Synopsis] and predict the pressure at both places, from which the peak-to-peak difference follows. The result is described as in good agreement with the catheter [Jara et al. 2025 (ISMRM abstract), Synopsis]. The number of patients, the error, and the source of the pressure level are not stated in this text. After §1, the last point is the first question to ask. If both networks have the same level, it cancels in the difference. If each has its own, an error of the levels enters it fully.

**A physics-informed network against a solver.** A study of 2026 tested networks on narrowed channels in two dimensions with a steady flow [Athanasiou et al. 2026, 1. Introduction] and claims no clinical use. The authors compared their own networks with a solver in 18 cases [Athanasiou et al. 2026, 2.4. Training Protocol, Inputs and Validation Set]. The result illustrates the role of the level again. When the conditions at the walls and at the outlet were built into the network, the median error of the pressure at the narrowest point fell from 38.8 to 17.1%, while that of the pressure difference rose from 10.4 to 12.2% [Athanasiou et al. 2026, 3.5. Mitigation Strategies, ‘3.5.1. Hard Boundary-Condition Enforcement’]. The authors call the ranking for the difference only indicative [Athanasiou et al. 2026, 3.5. Mitigation Strategies, ‘3.5.1. Hard Boundary-Condition Enforcement’], because the differences between the networks are about as large as the uncertainty of the solver. A shift that is the same on both sides of the narrowing disappears in the difference. A better pressure field therefore need not give a better pressure difference, and the decision uses the second.

**A learned prediction without flow equations.** Fierley et al. asked a different question: which patients will need another treatment? Their program was developed and tested with routine data, among them blood pressure, ultrasound, and MRI measurements, of 218 visits by 160 patients [Fierley et al. 2026, Added value of this study] in one hospital. In the 59 visits kept for the test, the area under the curve was 0.90, with a sensitivity of 90% and a specificity of 75% [Fierley et al. 2026, Model performance]. This is the result of one division of the data. In 25 other divisions within the development data, the best program for this question reached only 0.78 on average [Fierley et al. 2026, Model performance]. In the test, about half of the alarms were false, since the precision was 0.51 [Fierley et al. 2026, Model performance].

The event itself is a decision of doctors, who also look at the pressure difference. A program can therefore score well by repeating their rule, and the test does not show who benefits from a treatment.

How the visits were divided, and what the program relied on

Two points have to be known to read this result. The data were divided by visit and not by patient [Fierley et al. 2026, Study design and population], so that 24 of the test visits belong to patients who also occur in the training data. The authors checked the effect. Without these visits the area was 0.95, and with only these visits 0.84 [Fierley et al. 2026, Model performance], which is the opposite of what a leak between training and test would produce, though both groups are small. In addition, only 13 of the 59 visits [Fierley et al. 2026, Study design and population] were followed by the event. The printed uncertainty of 0.01 describes repetitions of the training [Fierley et al. 2026, Machine learning] and not the chance of having these patients and no others. The authors also examined which inputs count most. In a variant that uses each input only by itself, it was the length of the observation [Fierley et al. 2026, Feature importance based on Shapley additive explanations], which at the time of the visit lies in the future. The largest pressure difference follows among the inputs that raise the risk. The variant with the results above also uses products of two inputs, and the length of the observation is part of the most important products [Fierley et al. 2026, Feature importance based on Shapley additive explanations].

**To remember.** A network that predicts the pressure difference and a program that predicts the next treatment answer different questions. The first is judged by the catheter, the second by later treatments in patients of another hospital, and these are decisions of doctors.

Maps of the pressure difference from MRI

Velocity images in three dimensions and in time (4D flow MRI) permit another way. The equation of motion is solved for the pressure, and the measured velocities are inserted. No stiffness is needed, and no network. The result is a map of pressure differences. The level is again missing and is set by hand.

**In patients, without a catheter.** Rengier et al. calculated such maps for four patients with a repaired or unrepaired coarctation and four volunteers. The pressure at the beginning of the aorta was set to zero [Rengier et al. 2014, Standardized visualization of pressure difference maps]. Two patients, one of them with a good result of the repair, showed a fall of 12 mmHg at the narrowing that returned directly behind it [Rengier et al. 2014, Evaluation of patients]. This is the pressure recovery of this section, visible in a person. A comparison with the catheter was not part of the study [Rengier et al. 2014, Discussion], but the authors report good agreement in earlier experiments with laboratory models.

**With a catheter, in tubes.** Nair et al. printed elastic models of the aortas of two patients, added more severe narrowings, and measured the pressure in them with a catheter, in eight experiments [Nair et al. 2026 (preprint), Section 2.7 Analysis]. The usual maps were on average 6.7 mmHg too low, with limits from −10.6 to −3.6 [Nair et al. 2026 (preprint), Section 3 Results]. A new recording that also captures the acceleration of the blood was 3.0 mmHg too high, with limits from −0.3 to +6.8 [Nair et al. 2026 (preprint), Section 3 Results]. A classical simulation with a moving wall was the closest, with a mean difference of 0.05 mmHg and limits from −3.6 to +3.7 [Nair et al. 2026 (preprint), Section 3 Results]. The study is a preprint, and the authors test their own recording method. They name tests in patients [Nair et al. 2026 (preprint), Section 4 Discussion] as the next step.

**To remember.** In a tube the inflow, the pressures, and the wall are known. The agreement there shows what the method can achieve, and a patient adds movement, side vessels, and an unknown wall.

## 3. Aneurysms

**In short.** Whether an aneurysm of the aorta is repaired depends mainly on its diameter. What matters is the load on the wall compared with its strength. The diameter stands in for the load and leaves out the strength. Flow models and networks could add to it. The networks in this section were compared with simulations or with nothing, and not with what later happened to patients. Compared with the solver, a learned copy of a flow simulation repaid its training only after about 310 new flows in the same vessel, or about 200 if the equation was left out of the training, which made the copy less accurate in part of the tests.

### The diameter as a stand-in

An aortic aneurysm is a lasting widening of the aorta. In the abdomen, the term is used from a diameter of 30 mm [Schahab et al. 2026, Introduction]. Most patients notice nothing. If the aneurysm ruptures, more than 80% die without an operation [Schahab et al. 2026, Introduction]. The operation carries a risk too, so it is offered when the risk of a rupture is thought to be larger.

A clinical review of 2026 describes 55 mm in men and 50 mm in women [Schahab et al. 2026, Diagnosis and screening] as widely accepted limits, supported by randomised trials and guidelines. The same review says that the diameter may not reflect the risk of irregular or long aneurysms [Schahab et al. 2026, Diagnosis and screening], and that the way of measuring alone can change it by up to 5 mm [Schahab et al. 2026, Diagnosis and screening]. Another paper notes that aneurysms below 50 mm have ruptured [Ramazanli et al. 2025, 1. Introduction].

Why does the diameter work at all? The force that pulls at the wall grows with the pressure and the radius, and it is distributed over the thickness of the wall (Laplace’s law). A wider vessel therefore carries a larger load. What the diameter leaves out is the thickness, the irregular shape, and above all the strength of the wall. An aneurysm ruptures when the load exceeds the strength at one place, and the strength cannot be seen on a scan.

This opens a role for models. They can calculate the load for the individual shape. According to the review, such quantities rarely enter clinical decisions [Schahab et al. 2026, Pathomechanism of AAA]. Their rivals are simple as well: the volume from an ultrasound image was more sensitive to growth than the diameter [Schahab et al. 2026, Diagnosis and screening] in one study. The review also names a study from CT in which volume and the friction of the blood on the wall together improved the prediction of growth and rupture risk [Schahab et al. 2026, Diagnosis and screening]. We do not hold this study and cannot say how large the gain was. Learned programs that predict growth from many features exist too, without equations, and the review finds that external tests are mostly insufficient [Schahab et al. 2026, Diagnostics and screening of AAA].

**To remember.** Compare a new measure for the risk of an aneurysm with the diameter and with the volume, in patients who were followed over time. Agreement with a simulation says nothing about ruptures.

### A fast copy of a flow simulation

A preprint by Cruz-González et al. shows what a network costs and saves in an artificial aneurysm (Cruz-González et al. 2026). The vessel is simplified and the flow steady. The classical simulation, with the finite-volume program Fluent, takes about 3 minutes [Cruz-González et al. 2026, 3.1. Ground Truth CFD simulations] for one flow.

A physics-informed network that solves the same case once took 9.6 hours [Cruz-González et al. 2026, 5.1.3. PINNs without Data]. This is no copy but a replacement of the solver, and it is far slower. An operator is different: it learns from several solved flows and then answers for new ones (pn2 §4). Trained on five flows, it needs about 8 seconds [Cruz-González et al. 2026, 5.2.2. DeepONets Vs PI-DeepONets] for a new one, which the authors state as 22.5 times faster. The price is an error. For three flows that were not used in the training, the operator deviated from the simulation by 3 to 4% in the velocity [Cruz-González et al. 2026, 5.2.2. DeepONets Vs PI-DeepONets] and 2 to 3% in the pressure [Cruz-González et al. 2026, 5.2.2. DeepONets Vs PI-DeepONets], after training with points on five cross-sections.

The training took 14.5 hours or a little more [Cruz-González et al. 2026, 5.2.2. DeepONets Vs PI-DeepONets] and has to be repaid. This happens after about 310 new flows. Until then the simulation is faster in total. The calculation counts the time of the graphics card, on which the network ran, and that of the computer of the simulation, which the preprint does not name, as equal. It leaves out the search for good settings. An operator without the equation in its training was 1.6 times faster to train [Cruz-González et al. 2026, 5.2.2. DeepONets Vs PI-DeepONets]. It answers in the same 8 seconds [Cruz-González et al. 2026, 6. Discussion and conclusions] and pays after about 200 flows. With training points spread at random, the two were closer to each other in accuracy [Cruz-González et al. 2026, 5.2.2. DeepONets Vs PI-DeepONets]. With points on the five cross-sections, the one without the equation had errors of 10 to 12% in the velocity [Cruz-González et al. 2026, 5.2.2. DeepONets Vs PI-DeepONets] and 9 to 10% in the pressure [Cruz-González et al. 2026, 5.2.2. DeepONets Vs PI-DeepONets], about three to four times as large as those with it.

> **Calculation.** Number of new flows after which the operator pays: Five training simulations: 5 × 180 s = 900 s; Training: 14.52 h = 52,272 s; Saved for each new flow: 180 s − 8 s = 172 s; (52,272 + 900) ÷ 172 = 309

> **Calculation.** The operator without the equation: Training: 52,272 s ÷ 1.6 = 32,670 s; (32,670 + 900) ÷ 172 = 195

A patient hardly needs 200 or 310 different flows in the same vessel. Another patient has another shape, for which this operator was not trained. A copy of this kind would pay for a question with many repetitions, for example how the uncertainty of the inflow spreads to the result. Even then there is a rival without training. Only one number changes from flow to flow, the velocity at the entrance, so within their range one can interpolate between the five solved flows. We found no comparison with this in the preprint. pn6 §5 gives the general formula, and pn2 §7 describes operators for changing shapes.

**To remember.** Divide the cost of the training and its simulations by the time saved for each case, and ask whether so many cases with the same shape will ever occur. The result counts only if the copy is accurate enough and simple interpolation between the solved cases is not.

A network fitted to one aorta without a reference

Arques et al. fitted a physics-informed network to an abdominal aorta from a CT scan (Arques et al. 2026). The pressure at the entrance was made to swing between 80 mmHg and 120 mmHg [Arques et al. 2026, Section 3.3 PINN implementation], and at the end it was held constant [Arques et al. 2026, Section 3.1 Mathematical background, ‘3.1.2 Developing 4D fluid equations’] at 80 mmHg. These are usual values of a healthy adult. Neither was measured in this person.

The swing from 80 to 120 mmHg is a change in time at one place. In a real aorta, the pressure at the lower end rises almost as high a moment later. If it is held at 80 mmHg, a difference of up to 40 mmHg acts along the vessel. This is more than the lasting loss in the narrowing of §2.

The authors had no simulation for comparison [Arques et al. 2026, Section 5 Discussion] and judged the network by how well it satisfies its own equations, and by its resemblance to published results. The first shows that a solution was found for the imposed pressures. It cannot show that these pressures were right.

**To remember.** Look at the conditions at the ends of the vessel before looking at the flow inside. A small residual with wrong conditions is an accurate solution of another problem (pn1 §5).

## 4. Wall damage: growth and tearing

**In short.** Networks can work backwards from the widening of a vessel to the damage in its wall, as long as the data come from the same simulation as the training. In one test, a noise of 5% that was independent from point to point raised the error from 4 to 44% with a few sensors, and from 2 to 8% with whole images. For tears in the wall, a network predicts the pressure of a simulated tear well if it is given the damage, which cannot be seen in a patient.

§3 ended with the strength of the wall, which no scan shows. Two groups have asked whether a network can come closer to it, one for the slow widening of the aorta in the chest and one for the tearing of its wall. Both use simulated data only.

### From the shape back to the damage

The wall of the aorta is renewed all the time. If its elastic fibres are damaged, or if the cells no longer sense the load correctly, the vessel widens over months and years. Models of growth and remodelling calculate this widening from a given damage (cm12 §§3 and 5). Doctors would need the reverse: they see the widened vessel and want to know the damage.

Goswami et al. trained operators for this reverse question (Goswami et al. 2022). The inputs are two maps of the vessel surface, its widening and its distensibility, which says how much the vessel stretches in each beat. The output is a map of the damage. All data come from a growth model applied to a cylinder of the size of a mouse aorta. The noise was added only to the test data [Goswami et al. 2022, Table 3] and not to the training data.

| Input of the network      | Error without noise |                 Error with 5% noise |
|:--------------------------|--------------------:|------------------------------------:|
| 25 sensors close together |                3.9% |  44% [Goswami et al. 2022, Table 3] |
| 9 sensors further apart   |                2.7% |  33% [Goswami et al. 2022, Table 3] |
| The whole maps as images  |                2.3% | 8.2% [Goswami et al. 2022, Table 3] |

Error of the calculated damage in the study of Goswami et al., relative to the size of the damage. The networks were trained on 545 simulated vessels and tested on 45 others, all with cells that no longer sense the load correctly.

Without noise the three inputs seem almost equal. The noise separates them. A likely reason is that with a few sensors each wrong reading counts fully. A whole image contains many neighbouring values of the same smooth widening, and the errors of single points partly cancel. This helps because the added noise was independent from point to point [Goswami et al. 2022, Section 3.2 Performance of the surrogate models]. The errors of a real scan are often related over larger areas and would cancel less. For damage of random shape, with 90 instead of 545 training cases and 10 for the test, the error with whole images was again small without noise, but 5% noise raised it from 2.3 to 16% [Goswami et al. 2022, Table 4]. In this study images were thus much less sensitive, but not immune.

The use of both maps helps as well. In a later study of the same kind, with 450 simulated vessels for the training and 50 for the test, the best networks recovered the damage with an error of about 5% from the widening alone [Li et al. 2025d, Overall prediction accuracy], and the distensibility reduced the errors to about half [Li et al. 2025d, Effects of distensibility maps]. We found no test with noise in it.

The step to a patient is large. The networks were tested with the model that also produced their training data, so an error of that model does not show. The widening is measured against the healthy vessel, which nobody has imaged in most patients. And the damage in a living wall cannot be measured for comparison. The authors of the later study name the adaptation to data from human aneurysms [Li et al. 2025d, Limitations] as an open task. So far, the networks have been compared only with another computation (see Lecture 1 §4).

A simple rival is missing in both studies: the two maps themselves as indicators of where the damage lies. The comparison would be informative, because the maps do not always point to the same place. If the cells no longer sense the load, the vessel is widest on the side opposite to where it stretches least [Goswami et al. 2022, Section 3.1 Dilatation and distensibility in TAA]. If the elastic fibres are damaged, both places coincide.

**To remember.** Ask for the error with noise before the number of sensors or the kind of network. An error of 3% on clean simulated data says little about a measurement in a patient.

### When the wall tears

In an aortic dissection, blood enters the wall through a tear and separates its layers. Whether the tear runs on depends on fine connections between the elastic layers. Yin et al. simulated 2,100 pieces of such a wall [Yin et al. 2021, Section 3.1 Data Preparation] with different arrangements of these connections, modelled on the tissue of mice, and trained operators on the results. The question was which pressure drives the tear forward.

The answer depends on what the network is told:

- **With the true damage** in the wall as an input, the error of the pressure was 3.7% [Yin et al. 2021, Section 3.3 Pressure–Volume Curve ( Net P-V )].
- **With the damage estimated** by a second network from the displacement of the wall, it was 4.9% [Yin et al. 2021, Section 3.3 Pressure–Volume Curve ( Net P-V )].
- **Without the damage,** two models for comparison, an operator of the same kind and a linear model, had errors of 8.6 and 6.7% [Yin et al. 2021, Section 3.3 Pressure–Volume Curve ( Net P-V )]. The better of the two, as we read the order of the numbers, is the linear one.
- **From the arrangement of the connections alone,** the predicted damage was plausible at first, and its error grew drastically in the later stages [Yin et al. 2021, Section 5.2 Field Predictions based on strut maps].

The last case is the one that the authors aim at. In a patient the situation is worse, since neither the connections nor the displacement inside the wall can be imaged today at this scale. The study explains which information carries the prediction. It is no forecast for a person.

The question of the clinic comes later in the disease: will an aorta that is already torn become wider? We found no learned model for it in our sources.

**To remember.** Check which quantity of a study cannot be measured in patients. Here it is the damage in the wall. One study needs it for the test of its result, and the other as an input.

## 5. The arterial tree

**In short.** Pressure and flow in the whole arterial tree can be calculated by a simplified model without a network, in one study in about two minutes. A learned operator did the same in less than ten seconds, and its training pays only after thousands of runs. For one run in one patient the speed hardly matters. It matters if each patient needs very many runs.

A patient has more than one aorta. The waves of §1 are reflected in the whole tree, and the cuff of §2 measures at its ends. A *one-dimensional* model describes this tree by the area, the mean velocity, and the pressure along each vessel (cm3 §1). It gives up the details within a cross-section, and in return it is fast.

It is also tested. In a laboratory model of 37 artificial arteries, such a calculation, with a wall that also reacts with a delay, differed from the measurement by 2.5% for the pressure and 10.8% for the flow [Alastruey et al. 2011, Results] on average. In the laboratory, however, the dimensions and the stiffness of each tube were known. In a patient they have to be estimated, and this is the larger source of error.

A learned replacement therefore competes with a model that is already fast. Zhao et al. describe an operator for 55 arteries in a preprint. The classical program, Nektar1D, took 113 seconds for one virtual person [Zhao et al. 2026, Table 6], and the operator was 17 times faster [Zhao et al. 2026, Table 6], on one graphics card [Zhao et al. 2026, Appendix E Parallelized Throughput and Hardware-Usage Disclosure] against one processor core. These are averages over the test cases, a tenth of 1,783 virtual persons [Zhao et al. 2026, Section 6.1 Experimental Setup, ‘Datasets’]. For one person this saves less than two minutes. For the pressure, the copy deviated from the program by 1.2% [Zhao et al. 2026, Table 6] and by 9% for stiffer arteries [Zhao et al. 2026, Section 6.7 OOD with Elastic Vascular Aging and Hypertension] than those in the training. For the velocity it was 2.2 and 15%. The authors note that the one-dimensional equations themselves deviate by 5 to 10% [Zhao et al. 2026, Section 6.4 Network-Level Performance] from measurements in people or from three-dimensional simulations. Persons were not measured.

> **Calculation.** Time of the operator for one person: 113.3 s ÷ 17.3 = 6.5 s; Saved: 107 s

Where does the speed help? For one run in one patient it does not. It can help in a study with many virtual persons, or if the model is run hundreds of times for each patient to fit it to the measurements or to follow their uncertainty. By the calculation in pn6 §5, the operator pays after about 1,900 runs if only the elapsed time counts, and after 66,000 runs or more if the hours of all processors are added. A network can also correct what the simplified model leaves out. In a narrowed aorta, a graph network trained on three-dimensional simulations was more accurate than the one-dimensional model and slower (pn6 §4). It was tested on the shape on which it had been trained. fm4 §4 in the series on foundation models shows a mixed way, in which a network supplies only the losses at the branches.

The pressure in the artery of the neck, which can be reached by ultrasound, is treated in pn1 §7.

**To remember.** Before a network for the arterial tree is trained, run the one-dimensional model once, look at the clock, and multiply by the number of runs that each patient needs. If this time is acceptable, spend the effort on the stiffness and the outflow of the individual patient.

## 6. Summary

**In short.** Images of the aorta give the shape of a pressure curve and differences of pressure. The height needs the stiffness, and the level a measurement elsewhere. In coarctation, flow models agreed with the catheter on average in three small studies and were 9 mmHg too low in a fourth. Whether they are better than two cuffs, the ten patients in whom we could compare do not show. Learned models of the aorta have mostly been compared with simulations.

- **Shape, height, and level.** A rise of the velocity by 0.8 m/s means 32 mmHg at a wave speed of 5 m/s and 51 mmHg at 8 m/s. The level does not follow from the flow. The formula holds for one wave in one direction, and waves returning from a narrowing make its result too low.
- **One volunteer.** In the study by Kissas et al., level and stiffness came from the literature and the pressure was not measured. The law of the wall alone would be the rival with the same inputs, and it was not reported.
- **The arm cuff.** It supplies the level, with errors. In 36 patients, one device read the aortic systolic pressure 4.6 mmHg too low on average, as we read the sign in the abstract, and by our calculation the diastolic pressure about 14 mmHg too high.
- **Three differences.** The same narrowing of 50% of the diameter gives 23 mmHg as the lasting loss, 38 down to the narrowest point, and 41 by the rule of ultrasound. A flow 10% smaller moves the first below 20.
- **Limits.** The quoted rules use a mean value by ultrasound or a difference between arm and leg. Computed values at the peak of the beat belong to another definition.
- **Flow models against the catheter.** In 13 patients the mean difference was −0.5 mmHg before the treatment and +3.0 mmHg after it. In 11 patients of a thesis the mean difference was −9 mmHg, with limits of agreement of −28 and +10 mmHg.
- **Rivals of the flow model.** In ten of these patients, by our calculation, the mean absolute error was 8.6 mmHg for the flow model with the computed definition that agreed best, 7.3 for the cuffs, and 7.6 for the answer “20 mmHg” for everyone. The group is too small to rank them.
- **Aneurysms.** The diameter stands in for the load on the wall and leaves out its strength. Compared with the solver, a copy of a flow simulation paid after about 310 new flows in the same vessel, or about 200 without the equation in its training, which made it less accurate in part of the tests.
- **Wall damage.** With 5% noise that was independent from point to point, the error rose from 4 to 44% with a few sensors and from 2 to 8% with whole images. All data were simulated.
- **The arterial tree.** In one study, a one-dimensional model needed about two minutes for a run. A learned copy saves these minutes and not the measurements, so it helps only with very many runs.

## 7. Open questions

- **How large is the gain of a flow model over two cuffs in coarctation?** Ten patients cannot answer this. It would take a study in which cuffs, scan, and catheter are recorded on the same day, with the definition of the pressure difference fixed in advance.
- **Can the result of a treatment be predicted?** In one abstract, the error was largest for the treatment that was only planned. In another, the mean difference was larger after the treatment than before it, and these values may be predictions as well (§2). The planned state is also the case in which no measurement can replace the model.
- **What does a physics-informed network add to the law of the wall?** For the aorta we found no study that reports both with the same inputs.
- **Can the pressure level be obtained from images at all?** The flow does not contain it. A stiffness that rises with the pressure would leave a trace of the level in the movement of the wall. Whether it can be separated from differences between persons, our sources do not say.
- **Which measure of the wall predicts a rupture or a tear?** This requires patients who are followed for years, including those who are not operated on. Their diameter decides about the operation, so patients with large diameters are rarely observed without treatment.
- **Would noise in the training help the networks of §4?** In the study with the table, noise was added only for the test. A training with noisy data is an obvious next step.

## 8. Check yourself

**Explain**

1.  A network calculates 118 over 78 mmHg in the aorta from MRI images alone, without a cuff. From where can the 78 come?
2.  An ultrasound examination gives 41 mmHg for a narrowing and a catheter 23 mmHg. Both worked correctly. How is this possible?
3.  Why does the pressure behind a narrowing rise again, although the vessel does nothing to pump the blood?

**Estimate**

4.  The mean velocity in an aorta rises by 0.6 m/s, and the pulse wave speed is 6 m/s. By how much does the pressure rise? By how much does the result change if the wave speed is 10% higher?
5.  Use the aorta of §2 with 0.8 m/s, but with a narrowing of 40% of the diameter. Calculate the three pressure differences. Which of them exceed 20 mmHg?
6.  A solver needs 6 hours for one aneurysm. An operator is trained for 2 hours on ten such simulations and answers in one minute. After how many new cases does it pay? What must be true of these cases?

**Diagnose**

7.  A paper reports: “The mean difference between model and catheter was only 0.5 mmHg, so the model can replace the catheter.” The standard deviation is 8 mmHg. What do you answer?
8.  A network finds the damage in simulated aneurysms with an error of 3%, from nine sensors. Which two questions do you ask before you believe that it will work in patients?
9.  A program for patients with coarctation was tested on visits that were chosen at random. What can go wrong, and how can one check it with the same data?

**Decide**

10. In a patient like the one of our example, a flow model gives a lasting loss of 23 mmHg. A colleague says: “Above 20, so she needs a treatment.” What is missing?
11. A clinic considers having a network trained that replaces the one-dimensional model of the arterial tree. It examines 200 patients a year. What do you recommend?

**Research**

12. Design a study that shows whether a physics-informed network improves the estimate of the pressure difference in coarctation. Name the rivals, the reference, and what has to be fixed in advance.

Answers

1.  Not from the velocities. The level came from a typical value, or the network was trained with pressures of other people and gives back their average. With a law of the wall, a level is also needed, since the law links the area to the pressure relative to a reference state. The rise of 40 mmHg additionally rests on a stiffness that someone assumed or measured.
2.  The rule of ultrasound uses the highest velocity and estimates the fall to the narrowest point. Behind it, part of the pressure returns. The catheter was placed further down and saw only the lasting loss. The rule also leaves out the velocity in front of the narrowing. In the calculation of §2 the two values differ by this much.
3.  The blood in the jet is fast. When it slows down behind the narrowing, its motion pushes against the blood ahead, and the pressure rises. Part of the energy of motion is thus turned back into pressure, and the rest becomes eddies and finally heat.
4.  1060 × 6 × 0.6 = 3,816 Pa, or 29 mmHg. The pressure rise is proportional to the wave speed, so it becomes 10% larger, about 31 mmHg. Both hold as long as no reflected wave has arrived.
5.  The area falls to 0.6² = 0.36, and the velocity rises to 2.2 m/s. The lasting loss is 8 mmHg, the fall to the narrowest point 17 mmHg, and the rule of ultrasound gives 19.8 mmHg. None exceeds 20. With 50% all three did.
6.  The cost in advance is 10 × 6 + 2 = 62 hours. Each new case saves almost 6 hours, so the operator pays with the eleventh case. This number is small because the training is short compared with the solver. The new cases have to resemble the ten training cases. Ten shapes will hardly cover the variety of patients.
7.  The mean says that the errors balance out. For a single patient, 95% of the differences lie between about −15 and +16 mmHg if they follow a bell curve. Near a limit of 20 mmHg, such a model cannot separate the patients. One should also ask how the cuffs did in the same group.
8.  First, how large the error is when the sensor readings contain noise. In §4 it rose from 3 to 33% for nine sensors. Second, whether the test data came from the same model as the training data. If so, the test cannot show errors of the model. A third question is how the healthy shape is known, from which the widening is measured.
9.  Visits of the same patient can end up in the training and in the test. The program may then recognise the patient. One can repeat the test without these visits and with these visits only, as Fierley et al. did. A division by patient avoids the question.
10. First, the definition: the 23 mmHg is a value at one moment, and the limits quoted in §2 refer to a mean value or to cuffs. They also recommend a catheter examination and not yet a treatment. The limit of 20 mmHg for a treatment, quoted in the introduction, refers to the difference that a catheter measures. Second, the uncertainty: with 10% less flow it would be 19 mmHg, and in the studies single patients differed by several mmHg up to more than 20. Third, the rest of the patient, for example her blood pressure and her complaints. The value can support the decision for a catheter measurement. It cannot replace the decision about a treatment.
11. Not for the speed, if each patient needs one run or a few. For 200 patients a year, about 6 hours of computing time are then saved in total. With 100 runs for each patient it would be about 590 hours, and the answer could change. These 20,000 runs a year exceed the break-even of §5 if only the elapsed time counts, and stay below it if the hours of all processors are added. [Calculation: The clinic with 100 runs for each patient: Saved for each run: 107 s; One run: 200 × 107 s = 6 hours; 100 runs: 20,000 × 107 s = 594 hours] The preparation of the images and the choice of the stiffness remain. A network would be interesting if it were more accurate in narrowed vessels and had been tested on shapes that it had not seen.
12. One possible design: patients with a planned catheter examination, with scan, cuffs, and catheter on the same day. The rivals are the difference between arm and leg, the rule of ultrasound, a classical one-dimensional model with the same inputs as the network, and one fixed value for everyone. The reference is the difference of the peak pressures, measured with two sensors at the same time at fixed places. The computed difference has the same definition as the reference. This definition, the source of the level and of the stiffness, and a margin are fixed before the catheter values are seen. The main results are the differences between the absolute error of the network and those of the cuffs and of the classical model, with their intervals over the patients. The group has to be large enough for intervals narrower than the margin, which ten patients did not allow in §2. If the network was trained on patients, none of them may take part.

## 9. Limits of the evidence

**In short.** The main calculations use a made-up patient and simple formulas. The best studies of flow models in coarctation were available to us only as abstracts, with 4 to 13 patients. For networks in patients with a diseased aorta, we hold no result with a stated error against a measured pressure.

- **The calculations are illustrations.** The formula of §1 describes a single wave. The formulas of §2 leave out friction, acceleration, and side vessels. In the case examined in cm5, a simulation gave about twice their values.
- **The comparison of cuffs and flow model is ours.** It rests on ten patients of one thesis, whose three values have different definitions. With the computed definition of the figure it cannot rank model and cuffs. The computed definition was chosen because it agreed best, which favours the model. With the definition that the catheter uses, the model was clearly worse than the cuffs. Six of the eleven patients were measured with cuffs on the day of the scan, the others up to 35 days later.
- **Abstracts only.** This applies to the studies of Goubergrits et al., Itu et al., Ralovich et al., and Shoji et al., and to the conference contribution of Jara et al. We could not check which of the pressure differences was computed in each case beyond what the abstracts say.
- **Interests.** We could not read the statements on interests of the studies held as abstracts. Nearly all studies test a method of their own authors, among them all models and networks for coarctation. In the abstracts of Itu et al. and Ralovich et al., the first address given is that of Siemens [Itu et al. 2013 (abstract), ¶4].
- **Preprints.** The studies of Nair et al., Cruz-González et al., Arques et al., and Zhao et al. had no completed peer review in the version that we read.
- **Medical limits.** We do not hold the guidelines themselves. The limits for coarctation are quoted from a clinical study and a preprint, those for the abdominal aorta from a clinical review of 2026.

**To remember.** Take the questions from this lecture and not the limits. A treatment limit has to be read in the guideline that is valid at the time.

Table of evidence

| Result                                      | Source                                 | Kind of evidence                                                                          | Cases and check                                 |
|:--------------------------------------------|:---------------------------------------|:------------------------------------------------------------------------------------------|:------------------------------------------------|
| Pressure in the aorta from MRI              | Kissas et al. 2019                     | network, velocity and area tested in one plane, pressure only compared with normal values | 1 healthy volunteer                             |
| Aortic pressure from an arm cuff            | Shoji et al. 2017, abstract            | device compared with a simultaneous measurement in the aorta                              | 36 patients                                     |
| Coarctation, three-dimensional model        | Goubergrits et al. 2015, abstract      | classical model against the catheter                                                      | 13 patients, before and after treatment         |
| Coarctation, reduced model                  | Itu et al. 2013, abstract              | classical model against the catheter                                                      | 4 patients                                      |
| Coarctation, model with planned stent       | Ralovich et al. 2015, abstract         | classical model against the catheter                                                      | 6 patients                                      |
| Coarctation, model adjusted to the arm cuff | Mercuri, thesis of 2019                | classical model against the catheter                                                      | 11 patients, 5 after an operation               |
| Cuffs against the flow model                | ours                                   | calculation from a table of the thesis                                                    | 10 patients                                     |
| Coarctation, network                        | Jara et al. 2025, conference abstract  | network against the catheter, no numbers                                                  | not stated                                      |
| Pressure maps from MRI                      | Rengier et al. 2014                    | classical calculation, no reference                                                       | 4 patients, 4 volunteers                        |
| Pressure maps from MRI                      | Nair et al. 2026, preprint             | classical calculation against a catheter in printed models                                | 8 experiments, shapes of 2 patients             |
| New treatment after coarctation             | Fierley et al. 2026                    | learned program without flow equations, division by visit                                 | 160 patients, 218 visits, 13 events in the test |
| Narrowed channel                            | study of 2026 in *Computation*         | network against a solver                                                                  | 18 simulated cases                              |
| Aneurysm of simple shape                    | Cruz-González et al., preprint         | network and operator against a solver                                                     | 1 shape, 5 flows for training                   |
| Damage of the wall                          | Goswami et al. 2022, follow-up of 2025 | operator against the model that supplied the data                                         | simulated mouse-sized vessels                   |
| Tear in the wall                            | Yin et al. 2021                        | operator against the model that supplied the data                                         | 2,100 simulations                               |
| Arterial tree                               | Zhao et al., preprint                  | operator against a one-dimensional program                                                | virtual persons, 55 arteries                    |

**To remember.** Look for the rows with a catheter or a cuff. Apart from the printed models of Nair et al., they rest on pressures measured in patients, and none of them reports the error of a network that calculates a pressure.

## Further reading

- Kissas et al. (2019): the study with one volunteer, with a clear statement of what the equations do not determine (Kissas et al. 2019).
- Schahab et al. (2026): a clinical review of aneurysms of the abdominal aorta, with the limits of the diameter (Schahab et al. 2026).
- Fierley et al. (2026): routine care of patients with coarctation in numbers, with the rules for a catheter examination (Fierley et al. 2026).
- Mercuri, thesis: a complete calculation from the scan to the pressure difference, with all values of the single patients (Mercuri (PhD thesis)).
- Rengier et al. (2014): maps of the pressure difference in patients, with pictures (Rengier et al. 2014).
- Related lectures: cm3 for pulse waves, cm5 §3 for the flow through a narrowing, cm12 for growth, pn1 §7 for the pressure in the artery of the neck, and fm3 §7 for a generated flow in a narrowed aorta.

## References

- Alastruey et al. 2011. Pulse wave propagation in a model human arterial network: Assessment of 1-D visco-elastic simulations against in vitro measurements. https://doi.org/10.1016/j.jbiomech.2011.05.041
- Alastruey et al. 2023. REVIEW. https://ris.utwente.nl/ws/files/307824789/ajpheart.00705.2022.pdf
- Arques et al. 2026. Physics Informed Neural Network model for the dynamical study of Abdominal Aortic Aneurysm. https://arxiv.org/abs/2609.15104
- Athanasiou et al. 2026. On the Performance of Physics-Informed Neural Networks for Hemodynamic Predictions in Parameterized Vascular Stenoses. https://www.mdpi.com/2079-3197/14/9/221
- Cruz-González et al. 2026. Enhanced vascular flow simulations in aortic aneurysm via physics-informed neural networks and deep operator networks. https://hal.science/hal-05504252v1/file/Paper_AAA_steady_2025.pdf
- Fierley et al. 2026. Prediction of hypertension and restenosis under guideline-directed management in aortic coarctation: development and validation of machine-learning models. https://pmc.ncbi.nlm.nih.gov/articles/PMC13320318/
- Goswami et al. 2022. Neural operator learning of heterogeneous mechanobiological insults contributing to aortic aneurysms. https://arxiv.org/abs/2205.03780
- Goubergrits et al. 2015 (abstract). MRI-based computational fluid dynamics for diagnosis and treatment prediction: clinical validation study in patients with coarctation of aorta. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/24723299?resultType=core&format=json
- Itu et al. 2013 (abstract). Non-invasive hemodynamic assessment of aortic coarctation: validation with in vivo measurements. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/23232558?resultType=core&format=json
- Jara et al. 2025 (ISMRM abstract). Prediction of peak-to-peak pressure gradient in patients with aortic coarctation using PINNs from Magnetic Resonance Images. https://archive.ismrm.org/2025/3667.html
- Kissas et al. 2019. Machine learning in cardiovascular flows modeling: Predicting arterial blood pressure from non-invasive 4D flow MRI data using physics-informed neural networks. https://arxiv.org/abs/1905.04817
- Li et al. 2025d. Importance of localized dilatation and distensibility in identifying determinants of thoracic aortic aneurysm with neural operators. https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1013550
- Mercuri (PhD thesis). TUNING OF BOUNDARY CONDITIONS PARAMETERS FOR HEMODYNAMICS SIMULATION USING PATIENT DATA. https://etheses.whiterose.ac.uk/id/eprint/27193/1/Mercuri_Massimiliano_Thesis.pdf
- Nair et al. 2026 (preprint). MRI-Based Pressure Gradient Mapping in Patient-Specific Models of Coarctation of the Aorta. https://www.medrxiv.org/content/10.64898/2026.05.27.26353898v1.full-text
- Nolte and Bertoglio 2022. Inverse problems in blood flow modeling: A review. https://pmc.ncbi.nlm.nih.gov/articles/PMC9541505/
- Pressure and Flow Relations in the Systemic Arterial Tree Th. Pressure and Flow Relations in the Systemic Arterial Tree Throughout Development From Newborn to Adult. https://pmc.ncbi.nlm.nih.gov/articles/PMC7248228/
- Ralovich et al. 2015 (abstract). Noninvasive hemodynamic assessment, treatment outcome prediction and follow-up of aortic coarctation from MR imaging. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/25979009?resultType=core&format=json
- Ramazanli et al. 2025. Modeling Techniques and Boundary Conditions in Abdominal Aortic Aneurysm Analysis: Latest Developments in Simulation and Integration of Machine Learning and Data-Driven Approaches. https://pmc.ncbi.nlm.nih.gov/articles/PMC12108684/
- Rengier et al. 2014. Noninvasive pressure difference mapping derived from 4D flow MRI in patients with unrepaired and repaired aortic coarctation. https://pmc.ncbi.nlm.nih.gov/articles/PMC3996241/
- Schahab et al. 2026. Abdominal aortic aneurysm progression: A review of preclinical and clinical data. https://pmc.ncbi.nlm.nih.gov/articles/PMC13346152/
- Shoji et al. 2017 (abstract). Invasive validation of a novel brachial cuff-based oscillometric device (SphygmoCor XCEL) for measuring central blood pressure. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/27763994?resultType=core&format=json
- Yin et al. 2021. Simulating progressive intramural damage leading to aortic dissection using an operator-regression neural network. https://arxiv.org/abs/2108.11985
- Zhao et al. 2026. A Bifurcation-Based Domain Decomposition Method with Neural Operators for Blood Flow Simulation. https://arxiv.org/abs/2610.02238
