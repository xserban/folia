# Lumped models of the circulation

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm2-lumped-models/ · Version 0.15 (2026-12-30) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Heldt et al. 2002, Parameter Assignments], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture describes the circulation by a few numbers per part. It explains why the arterial pressure does not fall to zero between two beats, what a pressure curve can and cannot tell, how a heart answers to a higher resistance, and what has to stand at the outlets of a larger model. Lecture 1 gives the ladder of models and the made-up adult. Its §5 is enough to follow this lecture. Medical words are explained where they appear. Nothing in the lecture is medical advice.*

## Introduction

The heart pumps for about a third of each beat. Then its outlet valve closes, and for the rest of the beat it sends nothing into the arteries. Yet the blood in the small vessels keeps flowing, and the pressure in the arteries falls only from about 100 to 70 mmHg before the next beat. This lecture explains the reason with two numbers and one short calculation.

The model behind it is a *lumped model*. It divides the circulation into a few parts and gives each part one pressure and one stored volume. Flows connect the parts. Where inside the part the blood is, the model does not say. Lecture 1 §5 placed this model on the lowest step of the ladder. Here we look at what it can do, which numbers it needs, and where it stops. Such models are used on their own, and they also close the open ends of models in three dimensions.

**Running example.** The made-up adult of Lecture 1 returns: 72 beats per minute, 70 mL per beat, 84 mL/s on average. For this lecture the adult gets an arterial system, described by the values below. They are round numbers of the usual size and do not describe anyone in particular.

| Quantity                                | Value                                     | Where it comes from                   |
|:----------------------------------------|:------------------------------------------|:--------------------------------------|
| Flow into the aorta                     | half a sine wave of 0.30 s, peak 367 mL/s | our choice                            |
| Resistance of the whole circulation     | 1.00 mmHg·s/mL                            | our choice, a common round value      |
| Share of it at the entrance             | 0.05                                      | width of the aorta and wave speed, §2 |
| Volume that the arteries store per mmHg | 1.5 mL/mmHg                               | our choice                            |
| Pressure of the veins                   | 5 mmHg                                    | our choice                            |
| Aorta and carotid artery                | 32 and 8 mm wide, 5 m/s                   | Lecture 1                             |

The resistance equals the 1.0 mmHg·s/mL [Heldt et al. 2002, Parameter Assignments] in a published model of the circulation. That model uses 2.0 mL/mmHg for the arteries, chosen to match a decay found by experiment [Heldt et al. 2002, Parameter Assignments].

**Outline.** §1 describes a single vessel by three numbers. §2 builds the smallest model of all arteries and calculates the fall from 100 to 70 mmHg. §3 shows that one pressure curve cannot fix all numbers of this model. §4 adds the heart and asks what happens when the resistance rises. §5 turns to the outlets of larger models, among them an artery that feeds the heart muscle itself. §6 collects the questions for which one number per part is not enough.

**To remember.** A lumped model answers questions about how much and when, for a whole part of the circulation. Ask it nothing about where.

## Background

**In short.** Five words are enough for this lecture: systole and diastole for the two parts of a beat, pulse pressure for the height of the pulse, and compliance and elastance for soft and stiff. A pressure that drives its own fall drops along an exponential curve, described by one time constant.

**One beat.** In *systole* the muscle of the left ventricle, the main pumping chamber, contracts and pushes blood through the aortic valve into the aorta. In *diastole* the muscle relaxes, the aortic valve is closed, and the chamber fills again. The volume pushed out in one beat is the stroke volume. In our adult it is 70 mL.

**Pressures.** The highest pressure of a beat is the systolic pressure, and the lowest is the diastolic pressure. The difference is the *pulse pressure*. The *mean pressure* is the average over the whole beat. It is usually below the middle between the two, because the pressure is high only for a short time. In our adult the difference is small. All pressures are given in mmHg above the air outside.

**Soft and stiff.** The *compliance* of a part says how much more volume it holds when its pressure rises by 1 mmHg. Its inverse is the elastance, the rise of pressure for 1 mL more. A soft balloon has a large compliance and a small elastance. For arteries one usually gives the compliance, and for the heart the elastance.

**A store that empties itself.** Imagine a bucket with a hole near the bottom. The higher the water stands, the faster it runs out, and the faster the level falls. If outflow and level are proportional, the level falls by the same share in equal times. After one *time constant* 37% is left, after two 14%. The arteries behave in this way while the aortic valve is closed. The background module M2 S2 treats such equations and their solution by computer.

**To remember.** A time constant is a property of the store and its outlet together. It says nothing about the starting height.

## 1. A vessel as three numbers

**In short.** A piece of a vessel does three things: it resists the flow, it stores blood, and it carries momentum. Each can be written as one number, calculated from width, length, viscosity, and wave speed. In the aorta resistance hardly counts, and in small arteries it is what counts. Because a vessel stores blood, the flow that enters and the flow that leaves are not the same at each moment, even if the segment has only one pressure.

### Resisting

Friction uses up pressure along a vessel. The *resistance* $R$ is the fall in pressure per unit of flow. For steady flow in a long, straight tube of radius $r$ and length $\ell$ (M5 S4, and Lecture 2 §1) it is

$$
R = \frac{8\,\mu\,\ell}{\pi r^4},
$$

with the viscosity $\mu$. The fourth power decides everything that follows. Half the radius means sixteen times the resistance.

For 5 cm of our carotid artery the formula gives 0.013 mmHg·s/mL, so its mean flow of 6 mL/s uses up 0.08 mmHg. In 30 cm of the aorta the whole output of the heart costs 0.03 mmHg. Together, the arteries that one can see on an ordinary image use up a small part of the 84 mmHg that are lost between aorta and veins. The rest is lost where vessels are narrow: mainly in the smallest arteries and the *arterioles* [Westerhof et al. 2009, Section 1 Introduction] that follow them. The body has millions of these vessels side by side, and yet the fourth power wins. They are also the place where the body adjusts its resistance, because muscle in their wall can change the radius.

> **Calculation.** Pressure used up by friction in 5 cm of the carotid artery: Resistance: 8 × 0.0035 × 0.05 ÷ (π × 0.004⁴) Pa·s/m³ = 0.013 mmHg·s/mL; × 6 mL/s = 0.08 mmHg

> **Calculation.** Pressure used up by friction in 30 cm of the aorta: 8 × 0.0035 × 0.30 ÷ (π × 0.016⁴) Pa·s/m³ = 0.00031 mmHg·s/mL; × 84 mL/s = 0.03 mmHg

### Storing

When the pressure rises, the wall gives way and the vessel holds more blood. The *compliance* $C$ is the extra volume per unit of pressure. For a segment with cross-section $A$ it follows from the wave speed $c$ of Lecture 1 §5:

$$
C = \frac{A\,\ell}{\rho\,c^2}.
$$

A stiff wall gives a fast wave and a small store. The 5 cm of the carotid artery contain 2.5 mL of blood and take up 0.0126 mL more for each mmHg. This looks negligible, but it has a consequence. If the pressure swings by 20 mmHg to either side of its mean, the flow that enters the segment and the flow that leaves it differ by up to 1.9 mL/s. That is about a third of the mean flow of 6 mL/s. Our 5 m/s may be too slow for this artery, since published stiffness values give 5.8 to 8.2 m/s (our calculation, see Lecture 4 §3). At 7 m/s the difference would be about half as large.

> **Calculation.** Volume stored by 5 cm of the carotid artery: Volume of the segment: π × (0.8 cm)² ÷ 4 × 5 cm = 2.51 mL; Density × wave speed² = 1060 × 5² = 26,500 Pa = 199 mmHg; 2.51 ÷ 199 = 0.0126 mL per mmHg

> **Calculation.** Largest difference between inflow and outflow: Pressure as one sine wave with 20 mmHg to either side of the mean, 1.2 per second; Fastest rise: 2π × 1.2 × 20 = 151 mmHg/s; 0.0126 × 151 = 1.9 mL/s

**One pressure for a segment therefore does not mean one flow.** The two flows are equal only on average over a beat. A model of a store has an inflow and an outflow, and a reader has to know which of them a result shows.

### Carrying momentum

Blood has mass. To speed it up, a pressure difference is needed even without friction, and to slow it down, one in the opposite direction. The *inertance* $L$ is the pressure difference per unit of change of the flow in time:

$$
L = \frac{\rho\,\ell}{A}.
$$

In the 5 cm of the carotid artery the swinging part of the flow needs up to 0.38 mmHg for this. The friction of the same swinging part, taken from the formula for steady flow, is only 0.08 mmHg, almost five times less. Lecture 2 (§§2 and 3) shows why the formula for steady flow is too low here. The order remains the same.

> **Calculation.** Pressure for speeding up and slowing down: Inertance: 1060 × 0.05 ÷ (5.03 × 10⁻⁵) Pa·s²/m³ = 0.0079 mmHg·s²/mL; Flow as one sine wave with 12.4 − 6 = 6.4 mL/s to either side: 2π × 1.2 × 6.4 × 0.0079 = 0.38 mmHg

### Size decides

| Segment                       | Resistance $R$ (mmHg·s/mL) | Inertance $L$ (mmHg·s²/mL) | Compliance $C$ (mL/mmHg) | Inertia over friction |
|:------------------------------|-------------------------------:|-------------------------------:|-----------------------------:|----------------------:|
| Aorta, 32 mm wide, 30 cm long |                        0.00031 |                         0.0030 |                         1.21 |                    73 |
| Carotid artery, 8 mm, 5 cm    |                          0.013 |                         0.0079 |                        0.013 |                   4.6 |
| Small artery, 2 mm, 5 cm      |                            3.3 |                           0.13 |                      0.00079 |                  0.29 |

Our calculation for straight tubes with 3.5 mPa·s and 5 m/s in all three. In a real small artery the wave is faster, which makes the store still smaller. The last column compares both forces for one swing per beat and steady friction.

From the first row to the last the roles change. The aorta stores and carries momentum. The small artery resists. A model of all arteries can use this: one store for the large vessels and one resistance for the small ones. That is the model of the next section.

**To remember.** Before you write three numbers for every vessel, compare their effects for your widths and your heart rate. Usually one or two of them matter, and the others only make the model harder to fit.

## 2. The Windkessel

**In short.** The arteries store part of each beat and release it while the valve is closed. One store that empties through one resistance shows this: the pressure falls with a time constant equal to resistance times compliance. In our calculation for our adult this is 1.43 s, with the resistance of 0.95 mmHg·s/mL behind the entrance of the arteries, and the pressure falls from 100 to 70 mmHg. A third number at the entrance improves the shape of the pressure in systole. The mean pressure depends only on flow, resistance, and the pressure of the veins.

### Why the pressure does not fall to zero

Suppose the arteries were rigid. Then the blood would have to leave at the same rate at which the heart sends it in. The pressure would follow the flow, rise to 372 mmHg at the peak, and drop to the 5 mmHg of the veins as soon as the valve closes. Nothing like this happens. Real arteries widen, keep part of the blood, and push it on later.

> **Calculation.** Pressure without a store: Peak flow of the half sine: 70 ÷ 0.30 × π/2 = 367 mL/s; 5 + 1.00 × 367 = 372 mmHg, and 5 mmHg as soon as the valve is closed

The idea is old. In the early nineteenth century Weber probably was the first to compare the large arteries with a part of the fire engines of his time [Westerhof et al. 2009, Section 1 Introduction]. In such an engine, water was pumped in strokes into a closed chamber. The air in the chamber was pressed together and pushed the water out evenly. The chamber was called *Windkessel*, German for air chamber [Alastruey et al. 2023, 2.2.4. Applications], and the model has kept the name.

The Windkessel model with *two elements* has one store $C$ for all arteries and one resistance $R$ for all small vessels. What flows in either is stored or leaves:

$$
Q(t) = C\,\frac{\mathrm{d}p}{\mathrm{d}t} + \frac{p - p_v}{R},
$$

with the inflow $Q$ from the heart, the arterial pressure $p$, and the pressure of the veins $p_v$.

### From 100 to 70 mmHg

While the valve is closed, the inflow is zero. What remains is the bucket with the hole from the background section. The pressure above that of the veins falls by the same share in equal times, with the time constant

$$
\tau = R\,C.
$$

**Calculation by hand.** In our adult the store of 1.5 mL/mmHg empties through 0.95 mmHg·s/mL, the resistance behind the entrance. The time constant is 0.95 × 1.5 = 1.43 s. The valve is closed for 0.53 s of each beat. In this time 68.8% of the pressure above that of the veins remains. If the valve closes at 100 mmHg, the next beat begins at 5 + 95 × 0.688 = 70 mmHg.

> **Calculation.** From 100 to 70 mmHg: Time constant: 0.95 × 1.5 = 1.425 s; Time with a closed valve: 0.833 − 0.300 = 0.533 s; Share that is left: e to the power −0.533 ÷ 1.425 = 0.688; Above the venous pressure: (100 − 5) × 0.688 = 65 mmHg; 65 + 5 = 70 mmHg

In these 0.53 s the store gives back 44.5 mL. So more than 60% of the 70 mL reach the small vessels after the heart has finished pumping.

> **Calculation.** Volume that leaves the store while the valve is closed: 1.5 mL/mmHg × (100.0 − 70.3) mmHg = 44.5 mL; 44.5 ÷ 70 = 0.64

The result shows at once what changes the lowest pressure. For the same flow from the heart, a shorter pause, a larger resistance, or a larger store keeps it high. Stiff arteries let it fall further, and they also raise the peak, because less of the stroke finds room.

Other parts of this course use other values. The background module M5 S6 and the lecture on uncertainty in the series on physics-informed learning take 1.6 mL/mmHg and one resistance of 1.00 mmHg·s/mL without a share at the entrance, which gives a time constant of 1.60 s. The lecture on uncertainty adds a mean flow of 80 mL/s. They describe another made-up circulation. The model quoted in the introduction aims at 1.9 s, found by experiment [Heldt et al. 2002, Parameter Assignments] in an earlier study. In whom it was found, the passage does not say.

### A third number at the entrance

In systole the model with two elements does less well. When the heart begins to eject, a real aorta answers with a steep rise of pressure. The reason is a wave: the blood that enters pushes a pressure pulse in front of it. For a wave that travels in one direction, pressure and flow rise together. Their ratio is the characteristic impedance

$$
Z_c = \frac{\rho\,c}{A}.
$$

With the width of our aorta it is 0.049 mmHg·s/mL. We use 0.05. The model with *three elements* puts this number in front of the store. The pressure in the aorta is then the pressure in the store plus $Z_c\,Q$. In people and other mammals $Z_c$ is about 5 to 7% of the resistance of the small vessels [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel].

> **Calculation.** Characteristic impedance of our aorta: Density × wave speed ÷ cross-section: 1060 × 5 ÷ (8.04 × 10⁻⁴) Pa·s/m³; = 0.049 mmHg·s/mL

**Figure 1.** **The same beat in two models.** Upper panel: the flow from the heart. Lower panel: the pressure in the aorta. With two elements (dashed) it swings between 74 and 105 mmHg, with three elements between 70 and 111 mmHg. The mean is 89 mmHg in both. *Try:* halve the store, then raise the resistance, and watch which of the two changes the mean. *Simplified:* the flow is imposed and stays the same whatever the pressure does. Our calculation.

How good is this? In one study, a model of 55 arteries with travelling waves was replaced by two elements. Its pressure at the beginning of the aorta changed by less than 5% [Epstein et al. 2015, Effect of Wave Reflections on Aortic Pressure and Flow Waveforms], with the decay in diastole captured precisely and the pressure in systole not described well [Epstein et al. 2015, Normotensive 55-Artery Model]. The comparison is between two models. It does not say how far either is from a person. With three elements, details are still missing, such as the small kink in the rising pressure and the *augmentation* [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel], the further rise of the pressure after this kink, which is often ascribed to a returning wave (see Lecture 4 §4). The overall curves are nevertheless close to measured ones [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel], which the review shows with two beats from the human aorta.

### Which resistance is meant

Over a whole beat the store gives back what it took. The mean pressure therefore depends on the resistance and not on the compliance:

> **Calculation.** Mean pressure: 70 mL × 1.2 per second = 84 mL/s; 5 + 1.00 × 84 = 89 mmHg

$$
\bar p = p_v + R_T\,\bar Q .
$$

Here $R_T$ is the *total* resistance from the aorta to the veins, 1.00 mmHg·s/mL in our adult. In the model with three elements it has two parts, $Z_c = 0.05$ at the entrance and $R_d = 0.95$ behind it. A doctor who divides mean pressure by mean flow gets the total. A program with three elements asks for the outer part. If the total is typed in by mistake, the mean pressure is 4.2 mmHg too high. The error is small enough to be overlooked, and a fit then corrects it by a wrong value elsewhere.

> **Calculation.** The total resistance written into the outer element: 0.05 + 1.00 = 1.05 mmHg·s/mL; 5 + 1.05 × 84 = 93.2 mmHg, which is 4.2 too high

There is a second trap. $Z_c$ is not a resistance [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel]. It describes a wave and uses up no pressure in a steady flow. The model treats it like a resistance anyway, and so the steady flow pays for it. A fourth element was introduced to repair this.

Models with four elements

This box describes two ways to add the inertance of §1 to the Windkessel, and why three elements are used more often.

**Beside the entrance.** The inertance lies parallel to $Z_c$. A steady flow then passes through it without loss, and $Z_c$ acts only on fast changes. This is meant to reduce the error of three elements in the slow part of the flow [Westerhof et al. 2009, Section 3 The four-element Windkessel]. With an inertance of 0.0075 mmHg·s²/mL, which we chose, and a total resistance of 1.00, our adult has 104/74 mmHg.

**Behind the entrance.** The inertance lies in series with $Z_c$ and acts on fast changes only, and is chosen so that its effect stays small [Westerhof et al. 2009, Section 3 The four-element Windkessel]. With 0.0005 mmHg·s²/mL our adult has 110/70 mmHg.

Both are called “four-element Windkessel” in papers, so look at the drawing before you copy a value. The inertance is very difficult to estimate, which is an argument for three elements [Westerhof et al. 2009, Section 3 The four-element Windkessel].

**To remember.** Resistance sets the mean pressure. Resistance times compliance sets how fast it falls while the valve is closed. When you take a resistance from a paper, find out first whether it includes the entrance.

## 3. What pressure alone can tell

**In short.** Pressure is easier to measure than flow. Can the numbers of the Windkessel be found from the pressure curve alone? Only the product of resistance and compliance can, and in practice only if the resting pressure is known, because one short decay hardly shows it. Twice the flow through half the resistance gives exactly the same pressure curve. Even with the flow measured, the compliance depends on the model that is fitted: in one and the same pressure curve, three and four elements see different compliances.

### Two people, one curve

Take our adult and change three things. The heart pumps twice as much, all resistances are half as large, and the store is twice as large. The pressure across every part is flow times resistance, so nothing changes there. The time constant is resistance times compliance, so nothing changes in the decay either. The two people have the same pressure at every moment, and one of them has twice the blood flow.

No better instrument and no cleverer fit can tell them apart from the pressure. The information is not in the curve. Shi et al. describe the general case: with too few measurements of pressure and flow, more than one set of values can satisfy the data [Shi et al. 2011, Parameter settings of 0D models], and it is hard to tell which one is right. Parameters that the data do not fix are called not identifiable. Lecture 11 is about them.

**Figure 2.** **Pressure alone gives a valley, pressure and flow give a point.** Each place in the map is a model with three elements, compared with the pressure of our adult (cross). The weaker the colour, the better the curves agree. With pressure alone, a valley runs along the dashed line, on which resistance times compliance is constant. *Try:* switch to pressure and flow. *Simplified:* perfect data without noise, a known pressure of the veins, and an entrance that is always 5% of the total resistance. Our calculation.

With one measured flow the valley closes to a point. A single number is enough: the cardiac output, the flow averaged over the beat. If the pressure of the veins is known, the mean pressure then gives the total resistance, and the decay gives the compliance. The share of the entrance has to be assumed for this, but it changes the compliance by a few per cent only.

### The pressure at rest

One more quantity hides in the decay. The pressure does not fall towards zero. It falls towards a resting pressure, in our model that of the veins. Whoever assumes zero gets a time constant of 1.52 s in place of 1.43 s. In people the resting value depends on how strongly the small vessels are contracted, and it is hard to obtain [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance]. In our adult the error is 6%. With a higher resting pressure or a longer pause it would be larger.

> **Calculation.** Time constant with the wrong resting pressure: Straight line through the logarithm of our pressure while the valve is closed; Pressure counted from 5 mmHg: 1.43 s; Pressure counted from 0: 1.52 s, 6% more

Perfect data would show the resting pressure in the curvature of the decay. A single measured pause hardly does: with independent noise of 1 mmHg on 53 points of one pause, a fit of both in our calculation gave time constants between about 0.9 and 3 s in nine of ten cases, where the true value is 1.43 s. The review mentions such a fit of both as an alternative [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance], and the mean of many beats helps: with 30 pauses averaged, the range shrinks to 1.3 to 1.6 s. The mean pressure cannot help here. It is the resting pressure plus flow times resistance, one equation for two unknowns. Data from a single steady state of one person do not separate them well. Lecture 11 shows by how much the uncertainty grows.

### Shortcuts for the compliance

Nobody can seal off the arteries of a person and inflate them [Alastruey et al. 2023, 3.2.4. Compliance], so every value of the total compliance is an estimate that goes through a model. Three ways are common. What is said here about their errors comes from the review of Westerhof et al. The review quotes other studies for it and does not say in these passages how or in whom they tested the methods.

**Stroke volume divided by pulse pressure.** This would be right if no blood left the arteries while the heart ejects. But blood leaves all the time, and the ratio is too high, by up to 60% [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance]. In our adult it gives 1.71 mL/mmHg in the model with three elements and 2.26 with two, where the true value is 1.50.

> **Calculation.** Stroke volume divided by pulse pressure: Three elements: 70 ÷ (111.2 − 70.3) = 1.71 mL/mmHg, 14% too much; Two elements: 70 ÷ (105.0 − 74.1) = 2.26 mL/mmHg, 51% too much

**Fitting the highest and the lowest pressure with two elements.** This needs the measured flow. The shape of the curve comes out wrong, but the two pressures are predicted accurately [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance], because they depend mostly on the slow part of the pulse. Westerhof et al. report that this method was superior to the first, and to one that uses the area under the pressure curve in diastole, in a comparison.

**Fitting the whole curve.** With three elements the compliance is overestimated, which is not the case with four elements, although the inertance is then usually poor [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance].

Our own test shows how this can happen. We took the pressure of a model with four elements, the inertance beside the entrance, and fitted three elements to it. The best fit missed the curve by less than 1 mmHg on average. Its compliance was 2.16 mL/mmHg, and the true value was 1.50. The size of this error belongs to the inertance that we chose, 0.0075 mmHg·s²/mL. With 0.02 the fit gives 1.82, and with 0.05 it gives 1.62. The fit used the compliance to imitate an element that it did not have.

**To remember.** A good fit shows that a model can produce the curve. It does not show that its numbers are properties of the person. Before you use a fitted compliance, ask which other values would have fitted as well.

## 4. The heart as a chamber that stiffens

**In short.** So far the heart sent the same flow into the arteries whatever the pressure. A real heart does not. It can be described as a chamber whose walls become stiff and soft again in each beat. In our closed loop, which has no nerves and no lungs, half as much resistance again lowers the stroke volume from 70 to 53 mL, and the mean pressure rises from 93 to 103 mmHg. With the imposed flow of §2 it would rise from 89 to 131 mmHg.

### A pump made of stiffness

How can one describe the left ventricle without its shape and its fibres? In the 1970s Suga et al. proposed the *time-varying elastance* [Shi et al. 2011, Isolated chamber models]. The pressure in the chamber is

$$
p_{lv}(t) = E(t)\,\bigl(V(t) - V_0\bigr),
$$

with the volume $V$ and the volume $V_0$ at which the pressure would be zero. The elastance $E$ is small in diastole, so the chamber fills at low pressure. In systole it rises to its maximum. A review describes the beat in this way: the chamber cycles between a soft and a stiff state [Walley 2016, Time-varying elastance].

Two valves turn this into a pump. A valve is a door that opens in one direction: blood passes only while the pressure before the valve is higher than after it. The beat then has four parts:

1.  **Tightening.** Both valves are closed. The chamber stiffens, and the pressure rises at constant volume.
2.  **Ejection.** The pressure in the chamber exceeds that in the aorta, and the aortic valve opens [Walley 2016, Ventricular pressure–volume loops].
3.  **Relaxing.** The aortic valve has closed. The chamber softens, and the pressure falls at constant volume.
4.  **Filling.** The pressure drops below that of the veins, and blood flows in.

Plotted with the volume to the right and the pressure upwards, one beat is a loop, the pressure–volume loop. Its area is the work done on the blood. In our adult it is about 1 joule per beat, enough to lift an apple by one metre.

### Closing the loop

We join four parts: this chamber, two valves, the three elements of §2, and a soft store for the veins. The blood that leaves the arteries returns to the veins, and from there to the heart. Nothing is imposed except the heart rate and the amount of blood. The largest and smallest elastance, 2.00 and 0.06 mmHg/mL, and the softness of the veins come from a published model [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…]. The curve between the two elastances is a formula in common use [Yusuf et al. 2026, Section 2.1 Deterministic Models, ‘2.1.1 Time-Varying Elastance Model’]. We chose the amount of blood so that the stroke volume is 70 mL.

**Our adult in the loop.** The left ventricle fills to 134 mL and empties to 64 mL. Two corners of the loop can be checked by hand, because the pressure and the stiffness are known there. The ejection fraction, the share of the filled volume that is ejected, is 0.52. The aorta has 114/72 mmHg with a mean of 93 mmHg. The flow now has a shape of its own. It lasts 0.25 s and peaks at 495 mL/s, shorter and higher than the half sine of §2.

> **Calculation.** Both volumes by hand: The valve closes at 104 mmHg, shortly after the largest stiffness, when it is 1.92 mmHg/mL: 10 + 104 ÷ 1.92 = 64 mL; At the end of filling the pressure is 7.46 mmHg: 10 + 7.46 ÷ 0.06 = 134 mL; 134 − 64 = 70 mL

The mean is 4 mmHg higher than in §2, although flow and resistance are the same. The pressure of the veins makes the difference: here it is a result, 8.9 mmHg, and no longer 5 mmHg by choice.

### When the resistance rises

Now the small vessels contract, and the total resistance rises from 1.00 to 1.50 mmHg·s/mL. What happens to the pressure?

|                          | Rest | Resistance 1.50, flow imposed | Resistance 1.50, closed loop |
|:-------------------------|-----:|------------------------------:|-----------------------------:|
| Stroke volume (mL)       |   70 |                            70 |                           53 |
| Mean pressure (mmHg)     |   93 |                           131 |                          103 |
| Volume when filled (mL)  |  134 |                               |                          121 |
| Volume when emptied (mL) |   64 |                               |                           68 |
| Ejection fraction        | 0.52 |                               |                         0.44 |

Our calculation. The column with the imposed flow uses the model of §2, which starts from 89 mmHg.

With an imposed flow the answer is simple and wrong. The model obeys, sends 84 mL/s through a larger resistance, and reports 131 mmHg. It has no way to say that a heart may not manage this.

> **Calculation.** Mean pressure with an imposed flow: Total resistance 1.50 in place of 1.00, 84 mL/s as before; 5 + 1.50 × 84 = 131 mmHg

In the loop the heart answers. The mean pressure rises to 103 mmHg, and the stroke volume falls by 17 mL. Two causes act together:

> **Calculation.** Mean pressure in the loop: 53.1 mL × 1.2 per second = 63.7 mL/s; Pressure of the veins 7.8 mmHg: 7.8 + 1.50 × 63.7 = 103 mmHg

- **The load is higher.** The heart has to eject against a higher pressure. The valve opens later, and the ejection ends at a larger volume. The load during ejection is called *afterload*.
- **The filling is lower.** The arteries hold 17 mL more than before, and this blood is missing in the veins and in the heart. The filling before the beat is called *preload*.

How much does each cause cost? One can try it in the model: add blood until the ventricle fills to 134 mL again, as at rest. The stroke volume is then 59 mL. So the load alone costs 11 mL, and the lower filling another 6 mL. In a different order of steps the shares come out slightly differently, because the two causes depend on each other.

**Figure 3.** **The heart answers to its load.** First panel: pressure and volume of the left ventricle over one beat, with the state at rest as a thin line. The dashed lines are the largest and the smallest stiffness. Second panel: the pressures in ventricle and aorta. *Try:* raise the resistance to 1.50 and compare the mean pressure with that of the imposed flow below the figure. Then make the heart stronger. *Simplified:* one ventricle, no lungs, no nerves, and a fixed heart rate. Our calculation.

### What the loop still hides

A closed loop looks complete. It is not, and in this example the omissions matter.

**The rest of the circulation.** Our loop has one ventricle and one store of veins. With the right heart and the lungs added, as in Lecture 8 §4, a different store feeds the left ventricle. In our calculation for that larger loop its filling then hardly changes, and the stroke volume falls only to about 60 mL. So both loops agree on the direction of the answer, and its size depends on how much of the circulation is in the model.

A comparison with a published calculation points the same way. There 1% more resistance costs 0.28% of the stroke volume [Westerhof et al. 2009, Section 4 Use and clinical relevance of the Windkessel]. Our loop loses 0.64%. If we hold the pressure of the veins constant, it loses 0.35%. In our loop, almost half of the loss from such a small step therefore comes from the filling. How the published model fills its heart, we do not know.

**The nerves.** In a person, sensors in the large arteries report a change of pressure, and nerves alter heart rate, force, and resistance. According to a review, this can double the arterial pressure within 5 to 10 seconds [Shi et al. 2011, Neuro-regulation] (see also Lecture 8 §6). The review does not say there in whom this was measured. Our result is what would happen without them. If more changes than the resistance, even the direction can change. If the heart slows to 60 beats per minute and the veins give 60 mL more blood to the loop, our stroke volume at a resistance of 1.50 is 72 mL, more than the 70 mL at rest. The mean flow, 72 mL/s, still lies below the 84 mL/s at rest, because there are fewer beats. Both amounts are our choice, and they do not describe the answer of the nerves to a higher pressure.

**The volumes.** The pressures and flows of the loop do not depend on $V_0$, as long as the *stressed* blood, the part that stretches the walls, keeps its amount. We took 10 mL. A published model uses 50 mL [Heldt et al. 2002, Parameter Assignments]. With 50 mL, and 40 mL more blood in all, our adult would have exactly the same pressures and the same stroke volume, and an ejection fraction of 0.40 in place of 0.52. Judged by this share alone, the two hearts look different, and yet it is the same pump in both cases. A pressure curve and a flow curve therefore do not fix the size of the ventricle.

How good is the picture of a chamber that stiffens?

This box collects what measurements say about the elastance, and one result about which of its numbers matters most.

- **The end of systole.** For loops with different loads and equal strength of the heart, the points at the end of systole lie close to a straight line [Walley 2016, The end-systolic pressure–volume relationship and Emax], whose slope is the largest elastance.
- **The rest of the beat.** Lankhaar et al. fitted six models to pressure and volume measured in five sheep. The lines that join equal times of the beat were not straight [Lankhaar et al. 2009, Discussion]. Once the number of parameters was counted, however, a model with straight lines came out best, by a small margin [Lankhaar et al. 2009, Discussion]. It is not the model of this section, because in it the volume at zero pressure changes during the beat [Lankhaar et al. 2009, Linear Model with Free Intercept (LinFree)]. The authors call one of the models with curved lines virtually equal [Lankhaar et al. 2009, Discussion] to it. For questions in which the exact course in time does not matter, the classical elastance may do [Lankhaar et al. 2009, Discussion].
- **Which number matters most.** In a published closed loop with one ventricle and without nerves, the smallest elastance dominates most of the results [Tlałka et al. 2024, One-chamber]. For the stroke volume of our loop this is not so. There 1% more of the smallest elastance lowers the stroke volume by 0.3%, and 1% more resistance lowers it by 0.64%. Which number matters most depends on the model and on the result one asks for.

Lecture 7 explains where the elastance comes from: from the fibres of the heart muscle.

**To remember.** Impose a flow if you know it for the state you ask about. If you ask how the circulation answers to a change and the new flow is not known, the heart has to be in the model, because it is part of the answer.

## 5. At the outlets of a larger model

**In short.** A model in three dimensions ends where the image ends. What lies behind must be described, or the model divides the flow in the wrong way. In a simulated branch with one side narrowed to a quarter of its area, equal pressures at both outlets sent 70% of the flow to the open side. With small vessels behind both outlets it was half and half. The arteries of the heart muscle need a further term, because the muscle squeezes them in every beat.

### The outlet decides how the flow divides

Suppose you simulate the lower end of the aorta, where it divides into the arteries of the two legs. The image ends a few centimetres further on. The computer needs a statement about each end. The simplest one is a pressure, the same on both sides.

Vignon-Clementel et al. calculated what this does (Vignon-Clementel et al. 2006). In their idealised branch with rigid walls one side has lost 75% of its cross-section [Vignon-Clementel et al. 2006, 3. Results], which is half of the diameter. With equal pressures at both ends, 70% of the flow went to the open side and 30% to the narrowed one [Vignon-Clementel et al. 2006, 3. Results]. With equal small vessels behind both ends, described as a branching tree, it was 50% and 50% [Vignon-Clementel et al. 2006, 3. Results].

The reason is a comparison of resistances. With fixed pressures at the ends, only the short pieces inside the model resist, and there the narrowing matters. In the body the small vessels follow, and their resistance is far larger than that of both pieces. A calculation with round numbers shows the effect. If the narrowed piece resists 2.33 times as much as the open one, the flow divides 70 to 30. Put 20 times the resistance of the open piece behind each, and it divides 52 to 48.

> **Calculation.** Division of the flow with small vessels behind both branches: Large branches alone, 70 to 30: the narrowed one resists 70 ÷ 30 = 2.33 times as much as the other; Add 20 times the resistance of the open branch behind each: 21 and 22.33; Share of the open branch: 22.33 ÷ (21 + 22.33) = 52%

The result holds for rest. The authors add in their paper of 2006, without showing data, that it agrees with observations in patients at rest whose arteries to the legs have lost less than 85% of the area [Vignon-Clementel et al. 2006, 3. Results]. When the small vessels open during exercise, their resistance falls, and the narrowing begins to count. A diagnosis can be built on this, and Lecture 12 §2 is about it.

### Which model to put there

| Outlet                         | What it says                                                         | What goes wrong or right                                                                                                                    |
|:-------------------------------|:---------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------|
| Fixed pressure                 | The pressure at the outlet stays the same, however much blood passes | The large pieces alone decide the division of the flow. At the inlet, the pressure hardly pulses [Vignon-Clementel et al. 2006, 3. Results] |
| One resistance                 | Pressure and flow rise and fall together                             | The mean is right. The pulse of the pressure is unrealistically large [Vignon-Clementel et al. 2006, 3. Results]                            |
| Windkessel with three elements | The vessels behind also store blood                                  | Mean and pulse can both be right, if three numbers per outlet are known                                                                     |

The behaviour of the first two outlets as in the simulations of Vignon-Clementel et al. for a carotid artery with rigid walls.

Three numbers per outlet are more than anyone measures. In practice one starts with the total resistance and compliance of the person and divides them among the outlets, for example according to the measured share of the flow. Lecture 5 §1 explains how outlets are attached to a model in three dimensions, and Lecture 11 how their numbers are found.

### An artery that is squeezed by the heart

The coronary arteries leave the aorta directly above the valve and feed the muscle of the heart. One would expect their flow to be highest in systole, when the pressure in the aorta is highest. In the arteries of the left ventricle it is the other way round. The contraction squeezes the small vessels inside the muscle [Duanmu et al. 2019, 2.4. Inlet and Boundary Conditions], so that most of the blood flows in diastole.

An outlet with a constant resistance cannot show this. Montino Pelagi et al. simulated the coronary arteries of a patient twice, with small vessels that yield and with rigid ones. With the rigid ones the hindrance in systole was completely absent, and the flow was highest in systole [Montino Pelagi et al. 2024, Comparison with rigid microcirculation model], against what is measured in the living body.

One repair is short. The small vessels do not empty against a constant pressure, but against one that rises when the muscle contracts. In a model of the coronary tree this pressure is a share of the pressure in the ventricle plus a constant [Duanmu et al. 2019, 2.4. Inlet and Boundary Conditions] of 20 mmHg [Duanmu et al. 2019, 2.4. Inlet and Boundary Conditions]. For vessels that feed the left ventricle the authors took a share of 33% [Duanmu et al. 2019, 2.4. Inlet and Boundary Conditions] and chose it so that the pressure curves look as in the body [Duanmu et al. 2019, 2.4. Inlet and Boundary Conditions].

**The same outlet for our adult.** We take the pressures of aorta and ventricle from the loop of §4 and send blood through one constant resistance. Without a share of the ventricular pressure, the flow follows the aorta: it peaks in systole, 0.22 s after the beginning of the beat, and its mean in systole is 1.11 times that in diastole. Systole is counted here from the beginning of the contraction to the closure of the aortic valve. With 33% the peak moves to 0.44 s, after the aortic valve has closed, and the ratio falls to 0.76. With 50% it is 0.55.

Ratios of the mean flows in systole and diastole, measured with Doppler ultrasound in an earlier study and quoted by Montino Pelagi et al. without the number or kind of subjects in the passages that we read, are 0.22 in the main branch on the front of the left ventricle and 0.85 in the right coronary artery [Montino Pelagi et al. 2024, Analysis of hemodynamics results]. The two arteries differ because the right ventricle works at a lower pressure and squeezes less. Our curve with 33% has the right order of events and still too much flow in systole for a left coronary artery. The ratio alone does not tell why, since a share of 75% would give 0.21 in our calculation. One thing that is certainly missing is a store. In our model inflow and outflow of the muscle are equal at every moment, whereas the small vessels in the muscle hold blood that is pressed out and filled again in each beat. Models with several layers of the wall and a store in each [Müller et al. 2023, ¶114] describe this.

**Figure 4.** **The muscle moves the flow into diastole.** Upper panel: pressures in the aorta and in the left ventricle, from the loop of §4. Lower panel: flow through a constant resistance, divided by its mean, without pressure from the muscle (dashed) and with it (solid). *Try:* move the share from 0 to 50%. *Simplified:* one resistance, no store, a back pressure of 20 mmHg, and flow in one direction only. Our calculation, not a measured flow.

**To remember.** An outlet is a statement about everything that the image does not show. Before you believe how a model divides the flow, look at what stands at its ends, and for the heart muscle also at what squeezes it.

## 6. Where one number is not enough

**In short.** A lumped model has no inside. It cannot say when a pulse arrives, how it grows on its way, or how the blood rubs on the wall. Dividing a vessel into several parts brings the delay back: in our calculation for a straight piece of the aorta of 30 cm, four parts come close to a tube with waves. A narrowing and the wall shear stress need more than additional parts.

### Delay and growth of the pulse

The pulse needs time. At 5 m/s it passes 30 cm in 0.06 s. In a model with one pressure for these 30 cm it needs no time at all. The pulse also changes its height on the way, because a wave returns from the end and adds to the arriving one (see Lecture 4 §4). In our calculation for a tube of this length, closed by a Windkessel, the pulse pressure is 29 mmHg at the inlet and 37 mmHg at the outlet. The one compartment gives 32 mmHg for both.

> **Calculation.** Delay over 30 cm: 0.30 m ÷ 5 m/s = 0.06 s

Several compartments in a row bring both effects back.

**Figure 5.** **More parts, more of the wave.** Thin lines: pressure at the inlet and the outlet of a tube of 30 cm. Broad lines: the same places in a row of compartments. With one compartment both places share a curve, with four the rows come close to the tube. *Try:* go from 1 to 8. *Simplified:* a straight tube without friction, one wave speed, and an imposed flow. Our calculation.

| Compartments | Pulse pressure at inlet and outlet (mmHg) | Average error (mmHg) |
|-------------:|:------------------------------------------|:---------------------|
|            1 | 32 and 32                                 | 2.4 and 1.6          |
|            2 | 31 and 34                                 | 1.5 and 0.8          |
|            4 | 30 and 36                                 | 0.7 and 0.3          |
|            8 | 30 and 37                                 | 0.3 and 0.2          |
|         Tube | 29 and 37                                 |                      |

Our calculation. The error is the root of the mean squared difference from the tube over one beat, first at the inlet and then at the outlet.

Such a row is a coarse form of a model with one dimension. Without the transport of momentum by the flow itself, a model with one dimension becomes a row of lumped models once it is cut into pieces [Shi et al. 2011, Introduction]. The gain has a price: every compartment needs a width, a length, and a stiffness.

### A narrowing inside a segment

A strong narrowing defeats the idea of one pressure for a segment, however short the segment is. Before the narrowing the pressure is higher than behind it. Lecture 1 §5 estimated a loss of 13 mmHg if our carotid artery were only 2 mm wide at one place.

One could add a resistance for it. But this loss does not grow in proportion to the flow. It grows roughly with the square of the flow, because it comes from eddies behind the narrowest place and not from friction in a smooth stream. A resistance that fits at rest is too small during exercise. Lecture 5 §3 gives the formula that is used in its place.

### The wall

The wall shear stress depends on how the speed falls towards the wall, at one place and at one moment. A lumped model knows the flow through a segment, and nothing about its profile. For a long straight artery one can calculate a value from the flow (see Lecture 2 §3). In a bend or behind a branch, no number of compartments leads to it.

### Changes in one place

A single store stands for all arteries together. If only the aorta stiffens, the model can lower the total compliance, but it cannot show that the pressure pulse now travels differently in the chest and in the arm. Westerhof et al. say it briefly: the effects of local changes of the vessels cannot be studied [Westerhof et al. 2009, Section 7 Limitation of the Windkessels], and the pressure behind the entrance element is not the pressure further down the arteries [Westerhof et al. 2009, Section 7 Limitation of the Windkessels].

| Question                                                 | One Windkessel                  | What is needed                                                               |
|:---------------------------------------------------------|:--------------------------------|:-----------------------------------------------------------------------------|
| Mean pressure, or its fall in diastole, for a known flow | enough                          |                                                                              |
| Response of the whole circulation to a change            | with the heart in a closed loop | the lungs and the nerves, if the size of the response counts (see Lecture 8) |
| Arrival and height of the pulse in the arm               | no                              | compartments in a row, or one dimension (see Lecture 4)                      |
| Loss at a narrowing                                      | no                              | a law for the loss, or three dimensions (see Lecture 5)                      |
| Shear stress on the wall of a branch                     | no                              | three dimensions (see Lecture 5)                                             |

Questions about the arteries and the smallest model that can answer them.

**To remember.** If the answer contains the words “where” or “arrives”, one number per part cannot give it. Add parts for a delay, and dimensions for a pattern.

## 7. Summary

**In short.** The arteries store blood in systole and give it back in diastole. A store that empties through a resistance explains why the pressure falls slowly, in our calculation from 100 to 70 mmHg. The mean pressure depends on flow, resistance, and the pressure of the veins. Pressure alone cannot separate flow from resistance, even if the pressure of the veins is known. If the question is how the circulation answers to a change, and the new flow is not known, the heart belongs in the model. If it is where or when something happens in a vessel, one pressure is not enough.

- **A vessel as three numbers.** Resistance grows with the inverse fourth power of the radius, so small arteries and arterioles use up most of the pressure. Large arteries store. A segment with one pressure can still have two flows: in 5 cm of our carotid artery inflow and outflow differ by up to 1.9 mL/s if the pressure swings as a sine wave by 20 mmHg to either side, and by more if it rises more steeply.
- **The Windkessel.** The time constant of the fall is the resistance behind the entrance times the compliance. In our calculation for our adult it is 1.43 s, and more than 60% of the stroke reaches the small vessels while the aortic valve is closed. A third number at the entrance improves the shape of the pressure in systole.
- **Pressure alone.** Twice the flow, half the resistances, and twice the store give the same curve. The measured flow, averaged over the beat, resolves this. A fitted compliance still depends on the model: in our test with one chosen inertance, three elements gave 2.16 mL/mmHg for a true value of 1.50.
- **The heart.** With half as much resistance again, our closed loop loses a quarter of its stroke volume, and the mean pressure rises from 93 to 103 mmHg. With an imposed flow it rises from 89 to 131 mmHg. The size of the loss depends on the veins and lungs in the model.
- **Outlets.** In one simulated branch with 75% of the area lost on one side, equal pressures at both ends sent 70% of the flow to the open side. With equal small vessels behind both, it was half and half. This is a result for rest. During exercise the narrowing counts more. A coronary outlet also needs the pressure of the contracting muscle.
- **Limits.** One pressure has no delay. Several parts in a row bring the delay back. The wall shear stress in a bend or a branch stays out of reach.

|                                   | One Windkessel                                                                         | Closed loop with a heart                                                                                                                                     |
|:----------------------------------|:---------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **What does it calculate?**       | Arterial pressure for a given flow                                                     | Pressures, flows, and volumes of heart, arteries, and veins                                                                                                  |
| **What does it leave out?**       | The heart’s answer, waves, single vessels                                              | Waves, single vessels, and here also lungs and nerves                                                                                                        |
| **Which data does it need?**      | Flow from the heart, total resistance, compliance, pressure of the veins               | Also the stiffness of the heart in both states, the amount of blood that stretches the walls, and, for the volumes of the heart, the volume at zero pressure |
| **When is a simpler one enough?** | If only the mean pressure counts: flow times resistance plus the pressure of the veins | If only the arterial pressure counts, and the flow is known for the state in question                                                                        |

The four questions of the series for the two models of this lecture.

## 8. Open questions

- **What is the compliance of a living person?** It cannot be measured directly, and each method assumes a model. A comparison of methods shows how far they agree. It does not show which of them is right.
- **How large is the resting pressure of the arteries?** The pressure towards which the decay tends decides the time constant. It is probably not the same as the pressure of the veins, and a single beat contains little information about it.
- **How much does the stroke volume of a person fall when only the resistance rises?** Our two loops give 53 and 60 mL. In a person nerves act at the same time, so an experiment that isolates the effect of the resistance is difficult.
- **Which share of the pressure in the ventricle acts on the small vessels of the heart muscle?** The 33% used in §5 were chosen to give realistic curves. A share that is fitted in this way is not a measurement of the pressure in the muscle.

## 9. Check yourself

**Explain**

1.  Why does the arterial pressure not fall to the pressure of the veins between two beats? Use the words store and resistance.
2.  A segment has one pressure. Why can its inflow and outflow still differ, and when are they equal?
3.  Why does the compliance not appear in the formula for the mean pressure?

**Estimate**

4.  An older adult has a resistance of 1.2 mmHg·s/mL behind the entrance and a compliance of 0.8 mL/mmHg. The valve closes at 120 mmHg and stays closed for 0.5 s. The pressure of the veins is 5 mmHg. What is the pressure at the next beat?
5.  The same person pumps 80 mL/s with a total resistance of 1.25 mmHg·s/mL. What is the mean pressure?

**Diagnose**

6.  A program with three elements gives a mean pressure that is 5% too high. All flows are right. What do you check first?
7.  A group fits resistance and compliance to a measured pressure curve and reports both with small errors. The flow was not measured. What must have happened?
8.  In a simulation of the coronary arteries, the flow of the left artery peaks together with the pressure in the aorta. Where do you look?

**Decide**

9.  A drug widens the small vessels. A colleague wants to predict the new pressure and imposes the flow measured before the drug was given. What do you suggest?

**Research**

10. Design a test that shows whether a compliance found with three elements is a property of the person or of the model.

Answers

1.  In systole more blood enters the arteries than leaves them, and the walls stretch to store the rest. In diastole the store empties through the resistance of the small vessels. With a time constant of 1.43 s and a pause of 0.53 s, more than two thirds of the pressure above that of the veins is left (§2).
2.  While the pressure rises, part of the inflow stays in the segment. While it falls, the segment gives blood back. Averaged over a repeating beat the two flows are equal (§1).
3.  Over a repeating beat the store gives back exactly what it took. So the average flow through the resistance equals the average inflow, whatever the size of the store (§2).
4.  The time constant is 1.2 × 0.8 = 0.96 s. The share left is $e^{-0.5/0.96} = 0.59$. The pressure is 5 + 115 × 0.59 = 73 mmHg (§2).
5.  5 + 1.25 × 80 = 105 mmHg (§2).
6.  Whether the total resistance was typed in where the program expects the part behind the entrance. The entrance is then counted twice, which adds about 5% (§2). A pressure of the veins that is added twice would look much the same.
7.  Something else fixed the scale of the flow: an assumed stroke volume, a value from other people, or a narrow range allowed for one parameter. The pressure curve determines the product and not both numbers (§3).
8.  At the outlets. A constant resistance or a constant pressure makes the flow follow the aorta, and a Windkessel alone does not change this. An outlet for the left ventricle needs a pressure that rises with the contraction (§5).
9.  The flow will not stay the same. If the drug acts on the small vessels alone, the lower load lets the heart eject more, and the prediction with an imposed flow gives too low a pressure. If it also widens the veins, the heart fills less, and the prediction can be too high. A closed loop with the heart shows which effect prevails without nerves, if both effects of the drug are in it. Nerves can change the size and even the direction, and the lungs change the size, so a flow measured with the drug would be best (§4).
10. One possibility: record pressure and flow in the same person at two or three resistances while the arteries stay the same. Fit the compliance with two, three, and four elements in each state. A property of the person should not change with the resistance, and the models should agree on it. Compliance also falls with pressure, so states with a similar mean pressure are needed. If the models disagree, at least one of the values belongs to its model. A constant value alone is not enough: in our example three elements give nearly the same wrong compliance at total resistances from 0.7 to 1.6, and only the comparison with four elements shows the fault. Nor is a passed test a proof: a flow measured 20% too high makes the compliance of every model 20% too high (§3).

## 10. Limits of the evidence

**In short.** Most numbers of this lecture are our own calculations for a made-up adult. They show how the parts of a model act on each other. The sources are mainly reviews and simulations, and few statements rest directly on measurements in people.

- **Round values.** Resistance, compliance, and the pressure of the veins are our choice. In the loop we also chose the amount of blood so that the stroke volume is 70 mL. That its pressures look normal is therefore no test of the model.
- **The flow from the heart.** Half a sine wave is an assumption. In our closed loop the flow is shorter and higher. The peak pressure in systole depends on this shape, the mean pressure does not.
- **Constant numbers.** Real arteries become stiffer when the pressure rises, and real small vessels change their width. Both are constant here, also when the resistance is raised by half.
- **One simulation for the outlets.** The division 70 to 30 comes from one idealised branch with rigid walls. The agreement with patients is a statement of the authors, not a comparison shown in the study.
- **The coronary flow.** Our curve has one resistance and no store. The measured ratios come from a study with Doppler ultrasound that we know only through the paper that quotes them.
- **Models compared with models.** The error of less than 5% for two elements was measured against a model with 55 arteries, whose own error is not contained in it.

Table of evidence

This table lists the published results on which the lecture rests, with the kind of evidence.

| Result                                                                                                                                     | Source                               | Kind of evidence                                       | Cases                                   |
|:-------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------|:-------------------------------------------------------|:----------------------------------------|
| Resistance sits in the smallest arteries and arterioles, entrance 5 to 7%                                                                  | Westerhof et al. 2009                | review                                                 | mammals, number not stated              |
| Stroke volume over pulse pressure up to 60% too high, three elements overestimate the compliance                                           | Westerhof et al. 2009                | review, quoting other studies                          | not stated in the passages that we read |
| 0.28% less stroke volume for 1% more resistance                                                                                            | Westerhof et al. 2009                | calculation with a model of heart and arteries, quoted | none                                    |
| Less than 5% error with two elements                                                                                                       | Epstein et al. 2015                  | model against model                                    | 1 model with 55 arteries                |
| Curved lines of the elastance, but a model with straight lines and a changing volume at zero pressure best once its parameters are counted | Lankhaar et al. 2009                 | pressure and volume measured                           | 5 sheep                                 |
| 70 to 30 against 50 to 50                                                                                                                  | Vignon-Clementel et al. 2006         | simulation, rigid walls                                | 1 idealised branch                      |
| No hindrance in systole with rigid small vessels                                                                                           | Montino Pelagi et al. 2024           | simulation                                             | 1 patient                               |
| Ratios 0.22 and 0.85                                                                                                                       | the same, quoting Marcus et al. 1999 | Doppler ultrasound in the living body                  | not stated in the passages that we read |
| Share of 33% of the pressure in the ventricle                                                                                              | Duanmu et al. 2019                   | value chosen in a model                                | 1 model of the coronary tree            |
| Time constant of 1.9 s                                                                                                                     | Heldt et al. 2002                    | experiment, quoted                                     | not stated in the passages that we read |
| Pressure doubled by the nerves within 5 to 10 seconds                                                                                      | Shi et al. 2011                      | review                                                 | not stated in the passages that we read |
| Stiffness of the ventricle, 2.00 and 0.06 mmHg/mL, and softness of the veins                                                               | Tlałka et al. 2024                   | constants of a model                                   | none                                    |
| Numbers without a source mark in the text                                                                                                  | ours                                 | choices, and calculations with lumped models           | made-up adult                           |

**To remember.** Look at the third column. “Model against model” shows what a simplification changes. Only a comparison with measurements shows whether the result is right.

**To remember.** Trust the direction of an effect in a lumped model sooner than its size. The size depends on the parts that somebody decided to leave out. If such a part acts in the opposite direction, as a slower heart and more blood from the veins do for the stroke volume in §4, even the direction may change.

## Further reading

- Westerhof et al. (2009): the review of the Windkessel, short and readable, with the methods to estimate its numbers (Westerhof et al. 2009).
- Shi et al. (2011): lumped models of vessels, heart, and valves, and their link to models with one dimension (Shi et al. 2011).
- Walley (2016): the pressure–volume loop explained for clinicians (Walley 2016).
- Vignon-Clementel et al. (2006): why the outlet decides, with the example of §5 (Vignon-Clementel et al. 2006).
- Montino Pelagi et al. (2024): flow and pressure in the coronary arteries and in the heart muscle (Montino Pelagi et al. 2024).
- Background modules: M5 S4 for the resistance of a tube, M5 S6 for the Windkessel in short form, and M2 S2 for equations in time.
- Related lectures: Lecture 1 §5 for the ladder of models, Lecture 4 for waves, Lecture 5 for outlets and narrowings, Lecture 8 for the whole circulation, and Lecture 11 for the estimation of parameters.

## References

- Alastruey et al. 2023. Arterial pulse wave modeling and analysis for vascular-age studies: a review from VascAgeNet. https://ris.utwente.nl/ws/files/307824789/ajpheart.00705.2022.pdf
- Duanmu et al. 2019. A One-Dimensional Hemodynamic Model of the Coronary Arterial Tree. https://pmc.ncbi.nlm.nih.gov/articles/PMC6629789/
- Epstein et al. 2015. Reducing the number of parameters in 1D arterial blood flow modeling: less is more for patient-specific simulations. https://pmc.ncbi.nlm.nih.gov/articles/PMC4491523/
- Heldt et al. 2002. Computational modeling of cardiovascular response to orthostatic stress. https://incci.mit.edu/wp-content/uploads/2024/07/heldt-et-al-2002-computational-modeling-of-cardiovascular-response-to-orthostatic-stress.pdf
- Lankhaar et al. 2009. Modeling the Instantaneous Pressure–Volume Relation of the Left Ventricle: A Comparison of Six Models. https://pmc.ncbi.nlm.nih.gov/articles/PMC3233835/
- Montino Pelagi et al. 2024. Modeling cardiac microcirculation for the simulation of coronary flow and 3D myocardial perfusion. https://pmc.ncbi.nlm.nih.gov/articles/PMC11554812/
- Müller et al. 2023. An anatomically detailed arterial-venous network model. Cerebral and coronary circulation. https://www.frontiersin.org/articles/10.3389/fphys.2023.1162391/pdf
- Shi et al. 2011. Review of Zero-D and 1-D Models of Blood Flow in the Cardiovascular System. https://pmc.ncbi.nlm.nih.gov/articles/PMC3103466/
- Tlałka et al. 2024. Sensitivity analysis of closed-loop one-chamber and four-chamber models with baroreflex. https://pmc.ncbi.nlm.nih.gov/articles/PMC11706439/
- Vignon-Clementel et al. 2006. Outflow boundary conditions for three-dimensional finite element modeling of blood flow and pressure in arteries. https://bloodflow.engin.umich.edu/wp-content/uploads/sites/165/2014/08/BC-CMAME-2006.pdf
- Walley 2016. Left ventricular function: time-varying elastance and left ventricular aortic coupling. https://pmc.ncbi.nlm.nih.gov/articles/PMC5018161/
- Westerhof et al. 2009. The arterial Windkessel. https://link.springer.com/content/pdf/10.1007/s11517-008-0359-2.pdf
- Yusuf et al. 2026. Advances in Modeling Techniques for Ventricular Assist Devices: A Comprehensive Review and Future Directions. https://arxiv.org/abs/2609.20518
