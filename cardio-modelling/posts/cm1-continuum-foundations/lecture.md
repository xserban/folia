# Simplifications in models of blood flow

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm1-continuum-foundations/ · Version 0.16 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Colebank et al. 2024, Modeling Languages and Packages], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture opens the series. It explains what models of blood flow leave out: the cells of the blood, its changing viscosity, the movement of the wall, and one or more dimensions. Two short calculations for a made-up adult show which simplification holds in the aorta and which in the artery of the neck. No earlier lecture is needed. Medical words are explained where they appear. Nothing in the lecture is medical advice.*

## Introduction

No simulation follows the blood through every vessel of the body. A model with three dimensions resolves the flow in a few vessels and can take hours to days for one run [Colebank et al. 2024, Modeling Languages and Packages]. A model that gives each part of the circulation a single pressure typically takes seconds to minutes [Colebank et al. 2024, Modeling Languages and Packages]. The fast model is not a worse version of the slow one. It answers other questions, and it does so because of what it leaves out.

This is the first of twelve lectures on models of the heart and the blood vessels. One question runs through all of them: **which model is simple enough to use and still right for the question at hand?** The lecture starts with the arteries and with four simplifications that nearly every model of blood flow makes. Blood is treated as a smooth fluid. Its viscosity is often a single number. The wall of the vessel is rigid, or it moves. And the flow is described in space, along a line, or by one value for a whole segment.

**Running example.** The series follows one adult at rest. **The person is made up,** and the values come from different groups of people, so they do not describe anyone in particular. Two arteries of this adult are compared here. The *aorta* leaves the heart, and the *carotid artery* carries blood along the neck to the head.

| Quantity                             | Value                                    | Where it comes from                                               |
|:-------------------------------------|:-----------------------------------------|:------------------------------------------------------------------|
| Heart rate                           | 72 beats per minute, or 1.2 per second   | our choice                                                        |
| Blood leaving the heart              | 70 mL per beat, 84 mL/s on average       | our choice                                                        |
| Blood                                | density 1,060 kg/m³, viscosity 3.5 mPa·s | common values, the viscosity is discussed in §3                   |
| Diameter of the aorta near the heart | 32 mm                                    | a survey, which took it from a simulation study                   |
| Diameter of the carotid artery       | 8 mm                                     | the same survey, which took it from a paper on a laboratory model |
| Flow in the carotid artery           | 6 mL/s on average, 12.4 mL/s at the peak | mean as in 17 volunteers, peak from an invented beat              |
| Speed of the pulse wave              | 5 m/s                                    | a round value, discussed in §5                                    |

The two diameters stand as 32.0 [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’] and 8.00 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’] in the survey, which collects values for the design of laboratory models. The mean flow agrees with 6.0 mL/s, calculated from ultrasound of the carotid arteries of 17 healthy people [Holdsworth et al. 1999 (abstract), ¶4] between 24 and 34 years. Only the abstract of that study was available to us.

At the end of every lecture, the same four questions are put to its models: What does the model calculate? What does it leave out? Which data does it need? When is a simpler one enough?

**Outline.** §1 explains why blood speeds up in a narrower vessel and what the two basic laws leave open. §2 contains the main calculation: friction reaches 0.66 mm into the vessel, which is little in the aorta and much in the carotid artery. §3 asks when one number is enough for the viscosity, and §4 what happens to a wall that widens. §5 orders the models by what they keep, and ends with a table that leads from the question to the model.

**To remember.** Before reading a result of a blood flow model, list what the model leaves out. The list decides which questions the result can answer.

## Background

Four ideas are used in all sections. The derivations stand in the background module on blood flow (M5 §1 to §7).

**Shear rate.** Blood sticks to the wall of a vessel and moves fastest near the middle. The speed therefore changes across the vessel. The shear rate is this change per distance. If the speed rises by 100 mm/s over 1 mm, the shear rate is 100 per second. In steady flow through a straight tube it is largest at the wall and zero on the axis.

**Viscosity and wall shear stress.** Layers that slide past each other rub. The force per area is the shear stress, and the *viscosity* is the shear stress divided by the shear rate. At the wall it is called the wall shear stress: the pull of the blood along the wall, in pascals.

**The beat as a sum of sine waves.** The flow repeats with every heartbeat. Any such curve can be written as its mean plus sine waves with one, two, three, and more swings per beat, the *harmonics*. A volume of lecture notes considers 6 to 10 of them enough to capture the pressure wave in its main traits [Blood flow lecture notes, Warsaw 2005, 1.3. Pressure and Flow in the Cardiovascular System]. For a first estimate the slowest one is used, with one swing per beat. Its frequency is 1.2 per second in our adult.

**Numbers without a unit.** Whether an effect matters is decided by comparing it with another one. The ratio of two lengths, two forces, or two times has no unit. If it is far from 1, one of the two effects can often be left out, though not everywhere: close to the wall friction always counts. The lecture uses four such ratios: width of the vessel against a blood cell, radius against the reach of friction, momentum against friction, and length of a segment against the length of the pulse wave.

**To remember.** When someone gives a shear rate for a vessel, ask at which place in the vessel and at which moment of the beat. In steady flow it runs from zero on the axis to its largest value at the wall, and in pulsating flow the largest value can lie elsewhere for a moment.

## 1. Volume and force

**In short.** In large arteries blood can be treated as a smooth fluid, because they are many cells wide, 1,000 and 4,000 in our two examples. Two laws then hold everywhere. The volume that enters a section leaves it, at once if the wall is rigid and over a whole beat if it moves, so blood is faster where the vessel is narrower. And blood speeds up only if a force pushes it, so the pressure falls on the way into the narrow part. The two laws do not say how strong friction is or how stiff the wall is. Those have to be measured.

### Blood as a smooth fluid

Almost half of the blood consists of cells. Red blood cells are discs of 6 to 8 μm in diameter [Wajihah and Sankar 2023, Components of blood] and make up about 40 to 45% of the volume [Wajihah and Sankar 2023, Components of blood]. This share is the haematocrit. A model of a smooth fluid replaces the cells by averages. The speed “at a point” is the average over a small region that holds many cells and is still small against the vessel.

Our carotid artery is 1,000 cells wide and the aorta 4,000. There is ample room for such an average in both.

> **Calculation.** Cells across the vessel: 8 mm ÷ 8 μm = 1,000 in the carotid artery; 32 mm ÷ 8 μm = 4,000 in the aorta

In small vessels the room is missing. Below about one millimetre [Wajihah and Sankar 2023, Blood viscosity] the viscosity of blood appears lower than in a wide tube, and much more clearly so in vessels of 100 to 200 μm. One reason is that the cells keep away from the wall. A viscosity measured in a large sample is then no longer the right number.

### A narrower vessel

Blood hardly changes its volume when it is pressed. The same volume per second must therefore pass through every cross-section of a rigid tube. If the area is halved, the mean speed doubles.

The blood needs a push to become faster. The push is a difference of pressure: higher in the wide part, lower in the narrow part. Without friction and in steady flow, the fall in pressure is $$
\Delta p = \tfrac12\,\rho\,\big(U_2^2 - U_1^2\big),
$$ with the density $\rho$ and the mean speeds $U_1$ before and $U_2$ in the narrow part. The square is important: twice the speed difference needs more than twice the pressure.

At the peak of the beat the blood in the aorta of our adult flows at about 0.46 m/s, if the 70 mL leave the heart within 0.30 s. Suppose that the aorta narrowed from 32 to 24 mm, a narrowing by a quarter of the diameter. The speed would rise to 0.81 m/s, and the pressure would fall by 1.8 mmHg. This is little against an arterial pressure of about 100 mmHg. For stronger narrowings the fall grows quickly, and part of the pressure is lost for good (see Lecture 5 §3).

> **Calculation.** Peak flow and speed in the aorta: Our assumption: the 70 mL leave the heart within 0.30 s, as half a sine wave; Mean during that time: 70 ÷ 0.30 = 233 mL/s, peak: × π/2 = 367 mL/s; Cross-section: π × (3.2 cm)² ÷ 4 = 8.04 cm²; 367 ÷ 8.04 = 46 cm/s

> **Calculation.** The same flow through a narrower aorta: Area smaller by (32 ÷ 24)² = 1.78, so the speed rises from 0.46 to 0.81 m/s; ½ × 1060 × (0.81² − 0.46²) = 238 Pa, with unrounded speeds; ÷ 133.3 Pa per mmHg = 1.8 mmHg

### What the two laws leave open

The first law is the balance of volume, the second is Newton’s: density times acceleration equals the force on a small piece of blood. Acceleration has two parts. The flow at a fixed place changes during the beat, and a piece of blood moves to a place where the flow is different, such as the narrowing above. Both parts will return in §2.

The laws hold for every fluid, and also for the wall. They say that forces act, but not how large friction is at a given shear rate, or how much the wall gives way. This needs a law of the material, which comes from experiments. §3 supplies it for blood and §4 for the wall. In addition, a model needs values at its edges: the speed at the wall, the flow at the inlet, and whatever the rest of the body does at the outlets. These boundary conditions are often the least known part (see Lecture 5 §1).

The equations in symbols

This box writes the two laws as equations for a fluid with constant viscosity $\mu$. They are the Navier–Stokes equations, derived in M5 §4: $$
\nabla\cdot\mathbf u = 0, \qquad
\rho\left(\frac{\partial\mathbf u}{\partial t} + \mathbf u\cdot\nabla\mathbf u\right) = -\nabla p + \mu\,\nabla^2\mathbf u .
$$ Here $\mathbf u$ is the velocity and $p$ the pressure, measured without the part that is due to gravity. The first equation is the balance of volume. In the second, the left side is density times acceleration, with the change in time first and the change of place second. The right side is the force of the pressure and the force of friction. These are four equations for four unknowns, the three components of the velocity and the pressure. If the viscosity varies from place to place, the last term changes its form.

In a solid wall the same second law holds. The material law is then written with the stretch and not with the rate of stretching (M6 §3 and §5).

**To remember.** Match each term of the equation with one of the simplifications of this lecture. Whoever drops a term should be able to say how small it is against the others.

**To remember.** Split every model of blood flow into the two laws and the assumptions about the material and the edges. The laws are not in dispute, so a doubtful result should send you to the assumptions first.

## 2. How far friction reaches

**In short.** Friction at the wall slows the blood, but it needs time to spread towards the middle. In our adult, the flow swings back and forth so quickly that friction acts over a length of 0.66 mm, by our calculation. This length is the same in all vessels. In the aorta it is 1/24 of the radius, so most of the pulsating blood moves like a solid plug. In the carotid artery it is 1/6. There the slowing can be felt over more than half of the radius, and the profile lies between a plug and a parabola.

### A length of 0.66 mm

In a long tube with steady flow, friction has had enough time to act on all of the blood. The speed across the vessel is then a parabola, highest on the axis. This is Poiseuille flow (see Lecture 2 §1).

In an artery the flow keeps changing. Each change begins at the wall, where the blood sticks, and spreads inwards from layer to layer. It spreads like heat into a cold body: in a time $t$ it advances by about $\sqrt{\nu t}$. Here $\nu = \mu/\rho$ is the viscosity divided by the density, called kinematic viscosity. For a flow that swings with the frequency $f$, the time available is about $1/\omega$, with $\omega = 2\pi f$. After this time, 0.13 s in our adult, the swing has already changed clearly. Friction therefore reaches $$
\delta = \sqrt{\frac{\nu}{\omega}} .
$$

For our adult, $\delta$ is 0.66 mm. Only the blood and the heart rate enter the calculation. The length is therefore the same in the aorta, in the carotid artery, and in every other vessel of this person.

> **Calculation.** Reach of friction: Kinematic viscosity: 0.0035 ÷ 1060 = 3.3 × 10⁻⁶ m²/s = 3.3 mm²/s; Angular frequency: 2π × 1.2 per second = 7.54 per second; √(3.3 ÷ 7.54) = 0.66 mm

The length is a scale and not a boundary. Beside a flat wall, 5% of the disturbance is still present at a depth of 2.8 mm. In the aorta this is less than a fifth of the way to the axis, in the carotid artery more than two thirds.

> **Calculation.** Depth at which only 5% of the disturbance is left: Beside a flat wall it falls by the factor e over √2 × 0.66 mm = 0.94 mm; ln 20 × 0.94 mm = 2.8 mm; Share of the radius: 2.8 ÷ 16 = 18% in the aorta, 2.8 ÷ 4 = 70% in the carotid artery

### The Womersley number: radius against reach

The radius $R$ divided by this length is the Womersley number: $$
\mathrm{Wo} = \frac{R}{\delta} = R\,\sqrt{\frac{\omega}{\nu}} .
$$

It is 24 in the aorta and 6 in the carotid artery.

> **Calculation.** Radius in units of this length: Aorta: 16 mm ÷ 0.66 mm = 24; Carotid artery: 4 mm ÷ 0.66 mm = 6

If Wo is well below 1, friction reaches the axis in each swing, and the profile is a parabola at every moment. If Wo is far above 1, the middle of the vessel moves as a plug. Figure 1 shows our two arteries. In the aorta, the swinging part of the flow is almost as fast on the axis as on average over the cross-section. In the carotid artery it is 1.34 times as fast on the axis (exact solution for a straight rigid tube, our calculation). A parabola would give 2, a plug 1. The fastest place is not the axis but a ring a little more than 2 mm from the wall, in both arteries. Lecture 2 §2 explains why.

**Figure 1.** Speed of the swinging part of the flow across the two arteries, drawn at the same scale. Dark bands at the walls show the length $\delta$, light bands the depth at which 5% of the disturbance is left beside a flat wall. The bands are equally wide in both vessels. They leave a wide core in the aorta and little in the carotid artery. The dashed lines show a parabola and a plug with the same mean speed. *Try:* raise the heart rate and watch the bands narrow in both vessels, then make the small artery 3 mm wide. *Simplified:* one sine wave in a long, straight, rigid tube, without the steady part of the flow. The curve shows the largest speed at each place, and these are not all reached at the same moment.

This holds for the swinging part alone. The mean flow of the beat would keep its parabola in a tube long enough. The aorta is far too short for this and curved as well (see Lecture 2 §4). Faster harmonics have thinner layers: ten swings per beat instead of one make $\delta$ smaller by the factor $\sqrt{10} \approx 3.2$.

### The Reynolds number: momentum against friction

The second ratio compares the momentum that the blood carries along with friction. It is the Reynolds number $\mathrm{Re} = UD/\nu$, with the mean speed $U$ and the diameter $D$. At high values, blood that has been set in motion keeps its direction. It overshoots a bend, or it forms a jet behind a narrowing. In a long straight pipe with steady flow, irregular eddies become possible at about 2,000 (M5 §5).

In our aorta the number is about 1,000 on average and 4,400 at the peak of the beat. In the carotid artery it is about 290 and 600.

> **Calculation.** Reynolds numbers: Aorta: 0.10 m/s × 0.032 m ÷ (3.3 × 10⁻⁶ m²/s) = 1,012 on average, with 0.46 m/s 4,417 at the peak; Carotid artery: 0.12 m/s × 0.008 m ÷ (3.3 × 10⁻⁶ m²/s) = 289 on average, with 0.25 m/s 598 at the peak; Computed with unrounded speeds

The aorta thus passes the limit of the straight pipe at every beat, and the carotid artery stays well below it. This does not prove that the flow in the aorta is turbulent. The peak is short, and the aorta is not a straight pipe. It does show that one word is missing in many descriptions: a Reynolds number has to be called a mean or a peak. A survey notes that the mean is typically 3 to 4 times smaller than the peak [Williamson et al. 2024, Part 1: Literature Search], and cites one study of the aorta for it. In our carotid artery the factor is 2.

### Calculated and measured values

A review of the literature collected both numbers for 14 arteries (Williamson et al. 2024). For the aorta and the carotid artery it could use values from people, seven studies for the first and two for the second [Williamson et al. 2024, Results]. The seven cover all parts of the aorta, and five of them the part near the heart. Because sources were few, irregular and diseased vessels were included as well [Williamson et al. 2024, Part 1: Literature Search]. Where there were several studies, their ranges were averaged [Williamson et al. 2024, Part 1: Literature Search], so single people can lie outside.

|                                 | Aorta near the heart                                                          | Carotid artery                                                              |
|:--------------------------------|:------------------------------------------------------------------------------|:----------------------------------------------------------------------------|
| Womersley number, our adult     | 24.2                                                                          | 6.0                                                                         |
| Womersley number, survey        | 15.0 to 20.6 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’]   | 5.66 to 6.46 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’] |
| Peak Reynolds number, our adult | 4,400                                                                         | 600                                                                         |
| Peak Reynolds number, survey    | 3,144 to 6,836 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’] | 556 to 716 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’]   |

Our values from the calculations above, and the ranges of a survey of the literature.

Three of the four values lie inside the range. The Womersley number of our aorta is 17% above the upper end. The inputs can explain it: a width of 27 mm in place of 32, or 52 beats per minute in place of 72, would give 20.6. The carotid value depends on the width as well. Ultrasound in 33 healthy volunteers [Blood flow lecture notes, Warsaw 2005, 5.2. Tissue Motion Estimation] gave 6.9 mm on average [Blood flow lecture notes, Warsaw 2005, 5.2. Tissue Motion Estimation], and with this width Wo is 5.2. The conclusion does not depend on such differences. In all cases the aorta lies far above the carotid artery, and both lie far above 1.

Traps when numbers are copied, and a third ratio

This box lists conventions that change the numbers without a warning.

**Radius or diameter.** The Womersley number is usually formed with the radius and the Reynolds number with the diameter. The survey does the same, as far as can be reconstructed: its formulas are missing in the text available to us, but the flow and the period that it gives for a model of the carotid artery fit this choice only. With the diameter in both, our carotid artery would have a Womersley number of 12.

**Swings or angle.** Some texts use the frequency $f$ in place of $\omega = 2\pi f$. The Womersley number is then smaller by the factor $\sqrt{2\pi} \approx 2.5$.

**Human or dog.** Search engines often return the value 8 for the abdominal aorta. According to the survey, it was found in a dog [Williamson et al. 2024, Part 1: Literature Search], and 12 is typical for people.

**A third number.** The two parts of the acceleration can be compared as well, the change in time with the change of place. Their ratio is the Strouhal number, $\mathrm{St} = \omega D/U = 4\,\mathrm{Wo}^2/\mathrm{Re}$. At the peak of the beat it is 0.5 in our aorta and 0.2 in the carotid artery. Where the vessel changes over the length of one diameter, as at a branch, the change of place is then the larger part. Along a straight stretch it is the other way round. It adds no new information, since it follows from the other two.

**To remember.** Recompute a dimensionless number from diameter, speed, frequency, and viscosity before you compare it. If it is off by 2, 2.5, or 6.3, look for a different convention.

**To remember.** Compute $\delta$ once for a person and compare it with the radius of each vessel. Where the radius is much larger, the assumption of a parabolic profile fails for the swinging flow, before anything has been simulated. A small ratio does not prove a parabola, because the vessel must also be long and straight.

## 3. Blood as a fluid

**In short.** Blood is thicker when it flows slowly. Many models use one constant number all the same. For the pressure in a large artery this is harmless, because friction in such a vessel uses up very little pressure. For the size of the average wall shear stress it is doubtful, even in a healthy carotid artery: with a common law for thinning blood we calculate 37% more than with the usual constant, at the same steady flow. The pattern on the wall changes less than the values, according to a simulation study.

### Why blood gets thinner

In slow flow red blood cells stick together and form stacks, like coins. The stacks break up when the shear rate rises, and the viscosity falls [Shibeshi and Collins 2005, Section 1 INTRODUCTION]. A fluid that behaves in this way is called shear thinning. A fluid with constant viscosity is called Newtonian.

A common description of thinning blood is the Carreau model. It has a high viscosity at rest, a low one in fast flow, and a smooth passage between them (M5 §1). With constants that several papers print, the viscosity falls from 56 mPa·s at rest to 3.45 mPa·s in fast flow [Vijayaratnam et al. 2015, Blood Rheology Models, ‘Blood rheological model equations’]. The usual constant of 3.5 mPa·s [Ramazanli et al. 2025, Constitutive Models for Blood] is thus the value for fast flow, applied everywhere.

### No sharp threshold

Many papers justify the constant with a threshold for the shear rate. The threshold differs from paper to paper, and even within one.

- **100 per second.** One study of blood in arteries states that a constant viscosity is only acceptable above 100 per second [Vijayaratnam et al. 2015, Blood Rheology Models], and cites an earlier work. A comparison of sixteen viscosity models names the same value [Tzirakis et al. 2023, 2.2. Non-Newtonian Blood Rheological Models].
- **400 per second.** The first study reads another value from its own plot of the laws: they are roughly constant above 400 per second [Vijayaratnam et al. 2015, Blood Rheology Models, ‘Blood rheological model equations’].
- **50 per second.** Lecture notes on blood flow give about 50 per second [Blood flow lecture notes, Warsaw 2005, 2. Blood as a Newtonian Fluid] and conclude that a constant is enough for all practical calculations.

The values do not contradict each other as much as it seems, because the curve has no threshold. With the constants above, the viscosity at 100 per second is still 36% higher than in very fast flow. At 400 it is 15% higher, and it comes within 10% only at about 750 per second (our calculation). None of the passages says which deviation is accepted. We suppose that different tolerances explain a part of the differences.

### The carotid artery with both laws

On average over the beat, 6 mL/s flow through the carotid artery of our adult. We treat this flow as steady. With the constant 3.5 mPa·s the wall shear stress is 0.42 Pa. With thinning blood and the same flow it is 0.57 Pa, 37% more. About 70% of the cross-section has a shear rate below 100 per second. At the peak flow of 12.4 mL/s, again treated as steady, the difference is still 22%.

> **Calculation.** Wall shear stress in the carotid artery with both laws: Mean speed: 6 mL/s through 0.50 cm² = 0.12 m/s; Shear rate at the wall with constant viscosity: 8 × 0.12 ÷ 0.008 = 119 per second; Constant viscosity: 0.0035 × 119 = 0.42 Pa; Thinning blood, solved numerically for the same 6 mL/s: 0.57 Pa; 0.571 ÷ 0.418 = 1.37

In a pulsating flow the difference is smaller, and thinning blood still gives more. We solved the equation of the tube step by step for two made-up beats with the same average and the same peak, one a sine wave and one a short pulse. Averaged over the beat with its sign, so that backward stress counts as negative, the wall shear stress is 28% and 35% higher with thinning blood than with the constant. If only the size counts and not the direction, the averages differ by 19% and 31%. The largest value of the beat is only 15% and 14% higher, less than the steady estimate.

The difference has two causes, the law and the constant with which it is compared. A larger constant would hide it. With 4.8 mPa·s a Newtonian fluid would give the same wall shear stress at this flow. Constants of about 4 to 4.5 mPa·s [Fan et al. 2025, Section 3.1 Numerical simulations] are used too, and in our artery 4 would leave a difference of 20% and 4.5 one of 6%. No single number is right for all vessels, since the shear rate differs between them.

> **Calculation.** The constant that gives the same wall shear stress: 3.5 mPa·s × 1.37 = 4.8 mPa·s

**Figure 2.** Viscosity of thinning blood against the shear rate, on logarithmic axes. The horizontal line is the constant viscosity. The thick part of the curve shows which shear rates occur in our carotid artery, up to the wall. On the axis the rate is zero, which a logarithmic axis cannot show. At the average flow most of the cross-section lies on the steep part of the curve, where the constant is too low. *Try:* move the constant to 4.8 mPa·s, and the two wall shear stresses agree. Then raise the flow to 12.4 mL/s, and they differ again. *Simplified:* steady flow in a straight rigid tube, and one published set of constants for the Carreau law.

The pressure is a different matter. Over 10 cm of this artery friction uses up 0.16 mmHg with the constant and 0.21 mmHg with thinning blood. The relative difference is again 37%, but both values are tiny against the arterial pressure of about 100 mmHg. Most of the pressure is used up in much smaller vessels (see Lecture 3 §1).

> **Calculation.** Fall in pressure through friction over 10 cm of the carotid artery: Force balance: 4 × wall shear stress × length ÷ diameter; Constant viscosity: 4 × 0.42 × 0.10 ÷ 0.008 = 21 Pa = 0.16 mmHg; Thinning blood: 4 × 0.57 × 0.10 ÷ 0.008 = 29 Pa = 0.21 mmHg

### What simulations show

The calculation above holds for a straight tube. Two simulation studies tested the choice of the law in vessels with branches, both with rigid walls and an idealised shape.

- **Sixteen laws in one branching vessel.** The highest values at the wall depended on the law. The distribution on the wall was similar in all sixteen [Tzirakis et al. 2023, 3. Results]. The authors expect larger differences in realistic shapes [Tzirakis et al. 2023, 5. Conclusions].
- **An abdominal aorta with its branches to the kidneys.** The study used three idealised vessels [Computational Assessment of Shear Stress-Driven Flow Alterat, Abstract], one healthy, one with one narrowing, and one with two, at different blood pressures. Here the constant viscosity gave slightly higher values than a law for thinning blood at the places where the wall shear stress, averaged over the beat, is largest [Computational Assessment of Shear Stress-Driven Flow Alterat, 3.5. Time-Averaged Wall Shear Stress]. The authors see in this difference the thinning of blood [Computational Assessment of Shear Stress-Driven Flow Alterat, 3.5. Time-Averaged Wall Shear Stress]. The direction is opposite to our calculation.

For the carotid artery itself, a study with magnetic resonance imaging and simulation used a constant viscosity. It refers to an earlier study in which thinning blood had a negligible effect on the flow where the artery divides [Manbachi et al. 2011, 4.3. Potential Limitations], and its authors expect the same for the straight artery before it. We have not read the earlier study. The sentence speaks of the flow and not of the average wall shear stress of our calculation.

The result for the abdominal aorta does not contradict our calculation in principle. It concerns the places with the fastest shear, where a law for thinning blood usually comes close to the constant, in that study 3.45 mPa·s [Computational Assessment of Shear Stress-Driven Flow Alterat, 2.1. Governing Equations]. Our calculation concerns an average flow in a straight vessel. This explanation is our supposition: the constants of the law used there are not in the text available to us, so we could not check it. It would explain why the difference is small. The higher value with the constant needs a further reason, for example that the law falls below 3.45 mPa·s in the fastest flow, or that the blood is distributed differently over the cross-section. Together the two studies that compared viscosity laws and our calculation say that even the sign of the error depends on the place, the flow, and the constants.

The doubt grows where a vessel is wide and the flow slow. If the same flow passes through a vessel three times as wide, as in a large aneurysm, a local widening of an artery, the typical shear rate falls by a factor of 27. Starting from 100 per second, it would fall to about 4, and the Carreau law then gives a viscosity three times as high (our estimate). A real aneurysm also contains jets and slow eddies, which this estimate does not show.

> **Calculation.** The same flow in a vessel three times as wide: Area 9 times larger, so the mean speed is 9 times lower; The same change of speed is spread over 3 times the width; 9 × 3 = 27

What a viscosity law leaves out, and a number copied with an error

This box collects three limits of the Carreau law that matter when it is used for a person.

**A copied constant.** One paper prints the exponent of the law as 0.3568 [Vijayaratnam et al. 2015, Blood Rheology Models, ‘Blood rheological model equations’], another as 0.568 [Al-Jumaily et al. 2024, 2.2. CFD Setup], with nearly the same other constants. The digits suggest that a 3 was lost, but we do not hold the paper with the original measurements. By our calculation, the second set gives a viscosity 1.65 times the first at 100 per second. In our carotid artery with steady flow, the wall shear stress would be 126% higher than with the constant of 3.5 mPa·s, not 37%. The copying of the constants can thus matter more than the choice between the laws.

**Differences between people.** Blood with more red cells is thicker. The Carreau law has no input for this [Vijayaratnam et al. 2015, Introduction]. The same paper considers it unlikely that any law can capture the differences between people [Vijayaratnam et al. 2015, Introduction].

**Memory.** Stacks need time to form. The lecture notes quoted above give ten to sixty seconds [Blood flow lecture notes, Warsaw 2005, 2. Blood as a Newtonian Fluid], much longer than a beat. A law that knows only the present shear rate thickens the blood at once. During the short slow phases of a beat it may therefore exaggerate the effect. This argument is ours and has not been tested here.

**To remember.** Trace the constants of a viscosity law to the measurement behind them, or at least run the calculation with a second published set. The difference shows how far the result can be trusted.

**To remember.** Ask for a tolerance and not for a threshold. For the pressure in a large artery a constant viscosity will do, and probably for the pattern on the wall. If the size of the wall shear stress is the result, or an area below a fixed limit, calculate it with both laws and report both, because a constant can be tuned to one flow only.

## 4. The wall

**In short.** When the pressure widens an artery, its wall becomes thinner, because its volume stays the same. The wall then has to carry more load with less material. Two families of collagen fibres take over: they are wavy at first, tighten, and make the artery stiff. A model may treat the wall as rigid if only the flow in a short piece is of interest and the blood stored there is little against this flow. A rigid model cannot show a pulse wave.

### A wider ring has a thinner wall

Artery walls can be treated as incompressible [Ogden, summer-school chapter, Section 2.1 The Geometry of Deformation], like rubber. Picture a ring cut from an artery. If its circumference grows by 10% and its length along the vessel stays the same, the wall must become about 9% thinner.

> **Calculation.** Thickness of the wider ring: Circumference × thickness stays the same: 1.10 × thickness = 1; 1 ÷ 1.10 = 0.91, so the wall is 9% thinner

The load on the wall rises at the same time. In a thin ring, the stress around the vessel is the pressure times the radius divided by the thickness (M6 §3). After the widening the radius is larger and the thickness smaller. The stress is 21% higher, even at the same pressure. A soft material would therefore give way more and more easily, like a balloon that suddenly becomes easy to inflate. A healthy artery does not do this.

> **Calculation.** Stress in the wall at the same pressure: Stress around the vessel = pressure × radius ÷ thickness; 1.10 ÷ 0.91 = 1.21

### Fibres that tighten

The reason is collagen. In the simplest description an artery contains two families of collagen fibres wound around it like opposite screw threads [Ogden, summer-school chapter, Section 1 Introduction]. At small stretch the fibres are wavy, and the soft material between them carries the load [Ogden, summer-school chapter, Section 1 Introduction]. Once they are straight, the wall stiffens rapidly (Ogden, summer-school chapter).

This has a consequence for models. The stiffness of an artery is not a constant. It depends on the pressure at which it is measured, and a value from a person at rest does not hold at high blood pressure. Lecture 4 §2 turns this into a law between pressure and width. The laws with fibres are explained in M6 §8, and Lecture 7 uses them for the muscle of the heart.

### Rigid or moving

The movement of the wall stores blood. When the pressure rises at one place, the vessel widens there and takes up volume, and shortly afterwards it pushes this volume on. In this way the pressure travels along the artery as a wave. In a rigid tube nothing can be stored. The same flow passes through every cross-section at the same moment, and a change of pressure at the inlet is felt at once along the whole tube.

A rigid wall is therefore wrong in principle for the pulse, but it can still be good enough for the flow in a short piece. Models in three dimensions typically assume rigid walls [Colebank et al. 2024, Fluid Mechanics Models]. How much the wall shear stress changes when the wall moves is a question of its own, with answers that differ widely (see Lecture 5 §6).

What a simple law of the wall leaves out

This box gives the simplest law for a soft wall and names what it does not contain.

The neo-Hookean law describes rubber with one constant, the shear modulus $G$ (M6 §5). For the ring above, it gives a difference of $0.38\,G$ between the stress around the vessel and the stress through the wall (our calculation). It contains no fibres, so it does not stiffen like an artery. Two further effects are missing:

- **Stress without load.** An artery that carries no load, neither a pressure nor a pull along its length, is still not free of stress. The stress that remains is called residual stress [Ogden, summer-school chapter, Section 2.2.1 Residual Stress], and a model that starts from an unloaded ring without it distributes the load differently through the wall.
- **Loss in every beat.** A real wall gives back slightly less energy than it has stored. A law based on stored energy alone has no such loss (M6 §9).

**To remember.** Before using a stiffness from a paper, note the pressure at which it was measured and the law to which it belongs. A constant taken out of its law has no meaning.

**To remember.** Decide between a rigid and a moving wall by the question. If the travel of the pressure pulse matters, the wall has to move, because the wave exists only through the wall. If only its height matters, a store behind a rigid vessel can be enough.

## 5. The ladder of models

**In short.** Models of blood flow form a ladder. At the top the flow is calculated at every point in three dimensions. One step down, only width, flow, and pressure along the vessel remain. At the bottom a whole segment has a single pressure. The last step is allowed if the segment is short against the pulse wave, which is about 4 m long in our example, and contains no strong narrowing. Within a beat, one pressure describes 5 cm of an artery and not the 60 cm of the aorta. For the slow fall between two beats it can serve all large arteries. The question decides how far down one may go.

### What each step discards

**From three dimensions to one.** A one-dimensional model averages over each cross-section. A formal derivation names the conditions: the vessel is long against its width, round, and changes its width slowly [Čanić et al. 2006, Table with parameter values]. It also assumes a small to medium Reynolds number, about 1,000 [Čanić et al. 2006, Table with parameter values], which our aorta exceeds at the peak of the beat. Under such conditions the pressure is the same across the whole cross-section [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’]. The profile of the speed is lost, and with it the friction at the wall. It has to be replaced by an assumption. Often a parabola is assumed [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’], although §2 has shown that the swinging part of the flow is not parabolic in either of our arteries. The same review also gives a flatter profile that agrees well with experiments [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’] of an earlier study, without saying of which kind they were. In addition, the model needs a law that links pressure and width, because two equations remain for three unknowns [Kim and Tithof 2025, Section 3.2 Constitutive equation]. Lecture 4 develops this model.

**From one dimension to a single value.** A lumped model, also called zero-dimensional or 0D, gives each segment one pressure, and one flow if the segment stores no blood. Position no longer appears. If the one-dimensional model is divided into short pieces and the transport of momentum along the vessel is neglected, a row of lumped models remains [Shi et al. 2011, Introduction]. The neglected part is small when the blood is much slower than the wave. In our aorta the ratio is 0.46 to 5 m/s at the peak of the beat, or 9%. It would be larger in a narrowing. Lecture 3 is about lumped models.

### One pressure for a segment

The pulse wave takes time to pass through a segment. If one value is to stand for the whole segment, the pressures at its two ends must be nearly equal at every moment. The measure is the wavelength, the way that the wave travels during one beat: its speed $c$ divided by the frequency $f$.

With 5 m/s and 1.2 beats per second, the wave of our adult is 4.2 m long, longer than the person. A piece of the carotid artery of 5 cm is about 1% of it. A way of 60 cm, which we take for the length of the aorta, is 14%. The length matters through the pressure difference between the two ends. For a single sine wave this difference is at most 0.08 times the amplitude over the short piece, and it reaches 0.87 times over the long way. One pressure is a good description of the first and a bad one of the second.

> **Calculation.** Wavelength and segment: 5 m/s ÷ 1.2 per second = 4.2 m; 5 cm: 1.2% of the wavelength, 0.05 ÷ 5 = 10 ms; 60 cm: 14% of the wavelength, 0.60 ÷ 5 = 120 ms

> **Calculation.** Largest pressure difference between the two ends: For a single sine wave: 2 × amplitude × sin(π × length ÷ wavelength); 5 cm: 2 × sin(π × 0.012) = 0.08 times the amplitude; 60 cm: 2 × sin(π × 0.144) = 0.87 times the amplitude

Two limits remain. The short piece must not contain a strong narrowing: from 8 to 2 mm, about 13 mmHg would be lost where the vessel widens again, at a steady flow of 6 mL/s (our estimate for a sudden widening, without friction, see Lecture 5 §3). And one pressure does not mean one flow. If the pressure swings by 20 mmHg to each side of its mean, once per beat, the 5 cm store blood, and inflow and outflow differ by up to 1.9 mL/s, 30% of the swing of the carotid flow (our calculation, see Lecture 3 §1). A lumped model therefore needs a store in such a segment.

**Figure 3.** One arterial segment on the three steps of the ladder. Top: in three dimensions the speed varies across the vessel (drawn schematically). Middle: in one dimension the pressure varies along the vessel, here at the moment of the largest difference between the ends. Dotted lines mark the highest and the lowest pressure of the wave. Bottom: the lumped model has one pressure, and the shaded area is what it misses. *Try:* shorten the segment to 5 cm, and the shaded area nearly disappears. Then choose a faster wave, as in a stiffer artery, and a longer segment is allowed. *Simplified:* one sine wave of 1.2 swings per second, travelling in one direction without reflections.

The estimate uses the slowest harmonic. The steep rise of the pressure contains faster ones with shorter waves. For the tenth harmonic the wave is only 0.42 m long, and even across 5 cm the pressures differ by up to 0.74 times its amplitude. This harmonic is small, at least in the speed of the blood. In the carotid arteries of the 17 volunteers mentioned in the introduction, 95% of the content of the speed signal lay below 12 swings per second [Holdsworth et al. 1999 (abstract), ¶4]. The mean and the height of the pulse can thus be right in a model that gets the shape of its rise wrong.

> **Calculation.** The same 5 cm for the tenth harmonic: 5 m/s ÷ 12 per second = 0.42 m; 2 × sin(π × 0.05 ÷ 0.42) = 0.74

### How certain is the speed of the wave?

The 5 m/s are a round value with a weak basis. The study from which we take them, a model of the arteries from birth to adulthood, quotes measurements of about 5 m/s at 20 years, where the model itself gave 7 [Westerhof et al. 2020, Pulse Wave Velocity]. Measured speed and measured pressure did not fit together in this model. Lecture 4 §3 tells the details and shows why a speed measured on the body surface is only an estimate. The speed also differs between people. In 521 healthy men and women of the Framingham study, age was the strongest correlate of a higher speed [Mitchell et al. 2004 (abstract), ¶4] (abstract only). A third paper gives a range of about 4 to 15 m/s [Epstein et al. 2015, Remark 1] for the arteries as a whole.

Our conclusion survives this. At 7 m/s the largest difference over 60 cm is still 0.64 times the amplitude, and over 5 cm it is 0.05. At 15 m/s, in a very stiff aorta, it would be 0.30 over 60 cm. For the pressure, the short segment is safe in all three cases, if it has no narrowing. For the long one the error shrinks as a share of the amplitude. In mmHg it does not: at the same swing of the flow, the amplitude grows with the speed of the wave, and the difference between the ends stays almost the same (our calculation, without reflections).

### From the question to the model

A guideline for models of the circulation advises that the quantity of interest should decide the type of the model [Colebank et al. 2024, Fluid Mechanics Models]. The table applies this to the subjects of the coming lectures.

| Question                                                                                   | Simplest model that can answer it                      | Why nothing simpler                                                                                          | Lecture |
|:-------------------------------------------------------------------------------------------|:-------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------|:--------|
| Why does the pressure not fall to zero between two beats?                                  | Lumped model with one store and one resistance         | Without a store the pressure follows the flow                                                                | 3       |
| How does the pulse change on its way to the wrist, and what does a reflection add?         | One dimension, moving wall                             | One value per segment has no travel time inside the segment                                                  | 4       |
| How large is the mean friction in a straight vessel?                                       | Formula for a tube                                     | The formula is exact in a long, round vessel with constant viscosity, if the flow is known                   | 2       |
| Where on the wall of a branching artery is the shear low?                                  | Three dimensions                                       | An average over the cross-section has no sides                                                               | 5       |
| How does the wall shear stress in a branching artery react if the heart beats differently? | Three dimensions, joined to a lumped model of the rest | A vessel alone does not know the heart, and a lumped model alone gives the flow but not the shear at a place | 8       |

Questions and models, our summary.

The second and the fourth row agree with a review of simple models of the circulation. It finds that one-dimensional models can represent the transmission of waves [Shi et al. 2011, Introduction], and that flow near branches or in eddies needs three dimensions [Shi et al. 2011, Introduction].

Within its limits a simple model can be as good as a complex one. The guideline cites a comparison of simulations of the ascending and descending aorta, in which the relation of pressure and flow was nearly identical in one dimension and in three dimensions with a moving wall [Colebank et al. 2024, Fluid Mechanics Models]. We know this comparison only through the guideline, and it is one between two models, not between a model and a patient.

The steps can also be mixed. For an aneurysm of the abdominal aorta it is common practice to compute the widened piece in three dimensions and the vessels behind it with a simpler model [Ramazanli et al. 2025, 3.2.3. Lumped Parameter Model]. Each part of the body then stands on the step that its question needs.

**To remember.** Write down the quantity you need before choosing a model. Then start at the bottom of the ladder and climb only when you can name the thing that the simpler model cannot show.

## 6. Summary

**In short.** The width of a vessel, the reach of friction, and the length of the pulse wave decide which simplification holds. In our adult the width is 8 or 32 mm. The other two are 0.66 mm and 4.2 m by our calculation. Two divisions tell whether the swinging flow is flat in a long, straight vessel and whether one pressure is enough for a segment without a strong narrowing. What remains uncertain are the numbers for the material: the viscosity at low shear rate, and the stiffness that sets the speed of the wave.

- **Smooth fluid.** Our two arteries are 1,000 and 4,000 cells wide, so averages over many cells make sense. Below about 1 mm the viscosity from a large sample no longer holds.
- **Narrowing.** The same volume passes, so the blood is faster in the narrow part, and the pressure falls there. From 32 to 24 mm this costs 1.8 mmHg at the peak of the beat, without friction (our calculation).
- **Reach of friction.** By our calculation 0.66 mm in both arteries, for one swing per beat. The swinging flow is nearly a plug in the aorta, where Wo is 24, and lies between plug and parabola in the carotid artery, where Wo is 6.
- **Viscosity.** One constant is good enough for the pressure in a large artery, because friction uses up only about 0.2 mmHg over 10 cm of our carotid artery (steady flow, our calculation). For the size of the mean wall shear stress it is doubtful: by our calculation for our carotid artery, with steady flow and one published set of constants, thinning blood gives 37% more than 3.5 mPa·s, and in two made-up beats 28% and 35% more, averaged with the sign, or 19% and 31% for the size alone. In a simulation of another vessel, the largest values on the wall, averaged over the beat, were slightly lower with thinning blood.
- **Wall.** A thin ring that is 10% wider is 9% thinner and carries 21% more stress at the same pressure (our calculation). Collagen fibres that tighten prevent it from giving way. Only a wall that moves can carry a pulse wave.
- **Ladder.** One pressure serves a segment that is short against the wave of about 4 m and has no strong narrowing. Over 5 cm the ends differ by 0.08 times the amplitude, over 60 cm by 0.87 times (our calculation, one sine wave without reflections, 5 m/s). The wave speed is uncertain, and the conclusion holds at 7 m/s as well.

|                                   | Three dimensions                                                                             | One dimension                                                                        | Lumped model                                                      |
|:----------------------------------|:---------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|:------------------------------------------------------------------|
| **What does it calculate?**       | Velocity and pressure at every point                                                         | Width, flow, and pressure along the vessel                                           | One pressure per segment, and the flow into and out of it         |
| **What does it leave out?**       | Single cells, often the movement of the wall, the rest of the body                           | The profile of the speed, eddies, the sides of a branch                              | Position, and so the travel of the wave within a segment          |
| **Which data does it need?**      | Shape from images, flow at the inlet, conditions at the outlets                              | Lengths and widths, stiffness of the walls, resistance at the ends                   | A few numbers for resistance and storage, the flow from the heart |
| **When is a simpler one enough?** | If averages over the cross-section answer the question, and friction and losses can be given | If neither a travel time, a reflection, nor the steep rise of the pulse is asked for | If only the mean pressure counts: flow times resistance           |

The four questions of the series for the three steps of the ladder.

## 7. Open questions

- **How large is the error of a constant viscosity in patients?** Our calculation is for a straight tube, and the two simulation studies used idealised shapes. A comparison would need the measured viscosity of the person’s own blood, and a measured wall shear stress that does not itself assume a viscosity.
- **Does thinning act during a single beat?** Stacks of cells take many seconds to form, if the value quoted in §3 is right. Laws that react at once could then overstate the effect in pulsating flow.
- **Which constants belong to the Carreau law?** Two versions of the exponent circulate. The original measurements would show which one is a copying error.
- **Which regime holds in the smaller arteries?** In its search of the literature, the survey found no Reynolds or Womersley numbers measured in people for the femoral artery in the thigh, the artery of the kidney, and the upper artery of the bowel [Williamson et al. 2024, Part 1: Literature Search].
- **Why do the measured wave speed and the measured pressure of young adults not fit together in the model of §5?** The way the distance is measured, the model, or both may be at fault.

## 8. Check yourself

**Explain**

1.  The reach of friction is the same in the aorta and in the carotid artery. Explain why, and why the speed profiles still differ.
2.  What does each step down the ladder discard, and what has to be added in its place?
3.  A constant viscosity changes the wall shear stress of our carotid artery by a third and the arterial pressure hardly at all. How can both be true?

**Estimate**

4.  An artery is 3 mm wide, and the heart beats 60 times per minute. Compute the reach of friction and the Womersley number with $\nu = 3.3\ \mathrm{mm^2/s}$. Is the swinging part of the flow a plug?
5.  A segment of 10 cm lies in an artery with a wave speed of 8 m/s, at 72 beats per minute. How long does the wave take, and what share of the wavelength is the segment? Is one pressure enough?

**Diagnose**

6.  A paper gives a Reynolds number of 1,000 for the aorta and concludes that the flow never comes near the limit of a straight pipe. What is missing?
7.  A lumped model with one pressure for the whole aorta reproduces the pressures measured in the arm, highest and lowest. A colleague uses it to calculate the delay of the pulse between chest and groin and obtains zero. Is there a fault in the program?

**Decide**

8.  A group wants to compare the size of the mean wall shear stress in the carotid arteries of two people with different haematocrit. The shape of the arteries and the flow are measured in both. The group plans a simulation in three dimensions with rigid walls and 3.5 mPa·s. What would you change first?

**Research**

9.  Design a small study that tests whether a constant viscosity is good enough for the wall shear stress in the carotid artery. Which quantities have to be measured in every person, and which result would settle the question?

Answers

1.  The length $\sqrt{\nu/\omega}$ contains only the blood and the heart rate. The profile depends on this length compared with the radius: 1/24 in the aorta and 1/6 in the carotid artery (§2).
2.  From three dimensions to one, the profile of the speed is lost. An assumption about friction and a law between pressure and width are added. From one dimension to a lumped model, position is lost. Resistance and storage of the segment are added as numbers (§5).
3.  The pressure used up by friction also changes by a third. But over 10 cm it is only about 0.2 mmHg, against a pressure of about 100 mmHg (§3).
4.  With $\omega = 6.28$ per second, $\delta = \sqrt{3.3/6.28} = 0.72$ mm. The radius of 1.5 mm gives a Womersley number of 2.1. Friction reaches the axis, so the flow is not a plug. It is closer to a parabola than in our carotid artery (§2).
5.  The wave takes $0.10/8 = 12.5$ ms. The wavelength is $8/1.2 = 6.7$ m, so the segment is 1.5% of it. The largest difference between the ends is 0.09 times the amplitude for the slowest harmonic. One pressure is enough if the segment has no strong narrowing, unless the steep rise of the pulse is the subject (§5).
6.  Whether the value is a mean or a peak. In our adult a mean of about 1,000 goes with a peak of about 4,400 (§2). The limit also comes from steady flow in a straight pipe.
7.  No. The model has only one pressure for the aorta, so chest and groin change together. The delay is what this step of the ladder has discarded. A model with one dimension, or a row of short segments, can show it. Agreement with two pressures in the arm says nothing about it (§5).
8.  The viscosity. The two people differ in the property that a single constant leaves out, and the size of the mean wall shear stress is the quantity that reacts to it. The first step would be measured viscosities, or a law with the haematocrit as an input. The Carreau law of §3 has none, whereas others, such as the Casson law, do. Whether the wall may stay rigid is a second question (§§3 and 4).
9.  One possibility: in each person measure the viscosity of a blood sample over the range of shear rates from about 1 to 1,000 per second, the haematocrit, the shape of the artery, and the flow over the beat. Calculate the wall shear stress with the person’s own curve and with one constant for everyone, at the same flow. Fix beforehand which difference would matter, for example one that changes the order of the people. A comparison between two calculations shows only the effect of the law. To show which one is right, a measured velocity close to the wall is needed as well.

## 9. Limits of the evidence

**In short.** The main results of this lecture are our own calculations for straight, round tubes and a made-up adult. They show which effect is large and which is small. They are not measurements. The measured values quoted here come from different groups of people, some of them through a second paper.

- **A made-up person.** The diameters come from a survey for builders of laboratory models. It took the width of the aorta from a simulation study, whose aorta it describes as aged and irregular [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’], and does not explain how the 32 mm were obtained. Ultrasound gave a narrower carotid artery, 6.9 mm in place of 8.
- **The peak of the carotid flow may be low.** In the 17 volunteers, the highest speed in the middle of the artery was 108 cm/s, against 39 cm/s on average over the beat [Holdsworth et al. 1999 (abstract), ¶4], a ratio of 2.8. In our invented beat the flow rises to only 2.1 times its mean. Speed in the middle and flow are not the same quantity, but a real beat of a young person is probably steeper. The difference between the two viscosity laws at the peak would then be smaller than the values of §3.
- **Steady flow in §3.** The 37% hold for a steady flow equal to the average of the beat, in a long straight tube, with one set of constants. Our calculation of a pulsating flow used two made-up beats, the same constants, and a law that reacts at once. It gave 28% and 35% for the average with its sign, and 19% and 31% for the average of the size alone.
- **Idealised shapes.** Both simulation studies on viscosity used simplified vessels with rigid walls. Neither was compared with a measurement of the wall shear stress in the passages that we read.
- **Second-hand values.** The measured wave speed, the comparison of the aorta in one and three dimensions, and the threshold of 100 per second are quoted through papers that cite them. Of two studies with measurements in healthy people only the abstracts were available.
- **One wave.** The estimates of §5 leave out waves that return from branches. With them, the pressure difference between two places can be larger or smaller. For a short segment it at most doubles, relative to the incoming wave.

Table of evidence

This table lists the published results on which the lecture rests, with the kind of evidence.

| Result                                                        | Source                                      | Kind of evidence                                                          | Cases                                                            |
|:--------------------------------------------------------------|:--------------------------------------------|:--------------------------------------------------------------------------|:-----------------------------------------------------------------|
| Ranges of Womersley and Reynolds number                       | Williamson et al. 2024                      | survey of measurements in people                                          | 5 studies for the aorta near the heart, 2 for the carotid artery |
| Width of the carotid artery                                   | lecture notes of 2005                       | ultrasound                                                                | 33 volunteers, 50 pieces of artery                               |
| Mean flow and frequencies in the carotid artery               | Holdsworth et al. 1999, abstract            | ultrasound, flow calculated from the speed                                | 17 volunteers, 3,560 beats                                       |
| Threshold of 100 and 400 per second                           | Vijayaratnam et al. 2015                    | citation, and reading of a plot of laws                                   | none                                                             |
| Sixteen viscosity laws                                        | Tzirakis et al. 2023                        | simulation, pulsating flow, rigid walls                                   | 1 idealised branching vessel                                     |
| Constant against thinning blood in the abdominal aorta        | study of 2026 in *Computation*              | simulation, rigid walls                                                   | 3 idealised vessels, healthy and with one or two narrowings      |
| Wave speed of 5 and 7 m/s at 20 years                         | Westerhof et al. 2020                       | quoted measurement, and a model                                           | model for ages from 0 to 20 years                                |
| Wave speed and age                                            | Mitchell et al. 2004, abstract              | measurement at neck, arm, and groin                                       | 188 men and 333 women, healthy                                   |
| Aorta in one and three dimensions                             | Xiao et al., quoted by Colebank et al. 2024 | model against model, with a moving wall in three dimensions               | not stated in the guideline                                      |
| 37% (steady), 28% and 35% (two beats), 0.66 mm, 0.08 and 0.87 | ours                                        | calculations for a straight tube, the last three values for one sine wave | made-up adult                                                    |

**To remember.** Look for the rows with people in them. They support the size of vessels and flows. None of them measured the effect of a simplification.

**To remember.** Use the calculations of this lecture to sort effects by size, and measured values of your own vessel to decide. An estimate that puts an effect at a third of the result is a reason to check, not a correction factor.

## Further reading

- Shi et al. (2011): a review of lumped and one-dimensional models, with a clear account of what each can represent (Shi et al. 2011).
- Colebank et al. (2024): guidelines for models of the circulation, with advice on the choice of the model and on its testing (Colebank et al. 2024).
- Williamson et al. (2024): Womersley and Reynolds numbers of 14 arteries, and how to copy them in the laboratory (Williamson et al. 2024).
- Ogden, book chapter: the mechanics of artery walls with fibres, for readers who like equations (Ogden, summer-school chapter).
- Background modules: M5 §1, §4, §5, §6, and §7 for the viscosity laws, the equations, the dimensionless numbers, and steady and pulsating flow in a tube, and M6 §1, §2, §3, and §8 for stretch, stress, and fibres.
- Related lectures: Lecture 2 for flow in a straight tube, Lecture 3 for lumped models, Lecture 4 for pressure waves, and Lecture 5 for three dimensions and moving walls.

## References

- Al-Jumaily et al. 2024. Computational Modeling Approach to Profile Hemodynamical Behavior in a Healthy Aorta. https://pmc.ncbi.nlm.nih.gov/articles/PMC11428636/
- Blood flow lecture notes, Warsaw 2005. Blood Flow Modelling and Diagnostics (lecture notes). http://bluebox.ippt.pan.pl/~tkowale/bf2005/bf2005_book.pdf
- Colebank et al. 2024. Guidelines for mechanistic modeling and analysis in cardiovascular research. https://cheslerlab.org/wp-content/uploads/2024/10/colebank-et-al-2024-guidelines-for-mechanistic-modeling-and-analysis-in-cardiovascular-research.pdf
- Computational Assessment of Shear Stress-Driven Flow Alterat. Computational Assessment of Shear Stress-Driven Flow Alterations at the Renal Artery Origin Under Varying Pressure Conditions. https://www.mdpi.com/2079-3197/14/4/85
- Epstein et al. 2015. Reducing the number of parameters in 1D arterial blood flow modeling: less is more for patient-specific simulations. https://pmc.ncbi.nlm.nih.gov/articles/PMC4491523/
- Fan et al. 2025. Integrated multidisciplinary approach to aneurysm hemodynamic analysis: numerical simulation, in Vitro experiment, and deep learning. https://pmc.ncbi.nlm.nih.gov/articles/PMC12172625/
- Holdsworth et al. 1999 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/10475577?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/10475577?resultType=core&format=json
- Kim and Tithof 2025. One-dimensional modeling of blood flow: A comprehensive yet concise review. https://arxiv.org/abs/2508.18484
- Manbachi et al. 2011. On the Shape of the Common Carotid Artery, with Implications for Blood Velocity Profiles. https://pmc.ncbi.nlm.nih.gov/articles/PMC3494738/
- Mitchell et al. 2004 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/15123572?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/15123572?resultType=core&format=json
- Ogden, summer-school chapter. Nonlinear Continuum Mechanics and Modeling the Elasticity of Soft Biological Tissues with a Focus on Artery Walls. https://summerschool.tugraz.at/images/phocadownload/Ogden-Book_Chapter-2016.pdf
- Ramazanli et al. 2025. Modeling Techniques and Boundary Conditions in Abdominal Aortic Aneurysm Analysis: Latest Developments in Simulation and Integration of Machine Learning and Data-Driven Approaches. https://pmc.ncbi.nlm.nih.gov/articles/PMC12108684/
- Shi et al. 2011. Review of Zero-D and 1-D Models of Blood Flow in the Cardiovascular System. https://pmc.ncbi.nlm.nih.gov/articles/PMC3103466/
- Shibeshi and Collins 2005. The Rheology of Blood Flow in a Branched Arterial System. https://pmc.ncbi.nlm.nih.gov/articles/PMC1552100/
- Tzirakis et al. 2023. Classification of Blood Rheological Models through an Idealized Symmetrical Bifurcation. https://www.mdpi.com/2073-8994/15/3/630
- Vijayaratnam et al. 2015. The Impact of Blood Rheology on Drug Transport in Stented Arteries: Steady Simulations. https://pmc.ncbi.nlm.nih.gov/articles/PMC4466567/
- Wajihah and Sankar 2023. A review on non-Newtonian fluid models for multi-layered blood rheology in constricted arteries. https://pmc.ncbi.nlm.nih.gov/articles/PMC9886544/
- Westerhof et al. 2020. Pressure and Flow Relations in the Systemic Arterial Tree Throughout Development From Newborn to Adult. https://pmc.ncbi.nlm.nih.gov/articles/PMC7248228/
- Williamson et al. 2024. Literature Survey for In-Vivo Reynolds and Womersley Numbers of Various Arteries and Implications for Compliant In-Vitro Modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC11319390/
- Čanić et al. 2006. Modeling viscoelastic behavior of arterial walls and their interaction with pulsatile blood flow. https://www.math.uh.edu/~canic/hemodynamics/SIAPviscoelastic.pdf
