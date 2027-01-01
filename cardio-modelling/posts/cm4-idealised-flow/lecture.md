# Flow in a straight tube

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm4-idealised-flow/ · Version 0.18 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture treats a flow of blood that can be calculated exactly, steady and pulsating flow in a long, straight, rigid tube. It calculates the friction on the wall of a made-up carotid artery, first by hand and then for a whole beat, and shows why the pulsation raises this friction in one problem and lowers it in another. It then asks when an artery resembles the tube, and what a program has proved that reproduces the solution. Read Lecture 1 first, above all the part on Reynolds and Womersley numbers (see Lecture 1 §2). Medical words are explained where they appear. Nothing in the lecture is medical advice.*

## Introduction

One flow of blood can be calculated exactly: the flow in a long, straight, rigid tube with a constant viscosity. No artery is such a tube. Its solution is nevertheless used in many models of the circulation. It supplies the friction that simpler models cannot calculate, it is a common choice for the velocity at the entrance of a simulation in three dimensions, and it is the first test that a new program has to pass.

Two of the questions that it answers sound simple and are easily answered wrongly. Does the pulsation of the blood raise or lower the friction on the wall, compared with the formula for steady flow? And at what distance from its beginning does an artery start to behave like the tube? This lecture answers both with numbers, and then asks what has been proved when a program reproduces the solution.

**Running example.** We stay with the carotid artery, the large artery of the neck, of the adult from Lecture 1. **The person is made up,** and the values come from different groups of people.

| Quantity                                   | Value                                      | Where it comes from                                  |
|:-------------------------------------------|:-------------------------------------------|:-----------------------------------------------------|
| Width of the carotid artery                | 8 mm                                       | the survey used in Lecture 1                         |
| Flow in it                                 | 6 mL/s on average, 12.4 mL/s at the peak   | mean as in 17 volunteers, shape of the beat invented |
| Blood                                      | density 1,060 kg/m³, viscosity 3.5 mPa·s   | common values, viscosity constant throughout         |
| Heart rate                                 | 72 beats per minute, one beat lasts 833 ms | our choice                                           |
| Reach of friction $\delta$                   | 0.66 mm                                    | Lecture 1 §2                                         |
| Womersley number, radius divided by $\delta$ | 6.0                                        | Lecture 1 §2                                         |

For comparison, the aorta of the same person is 32 mm wide and has a Womersley number of 24. A constant viscosity is an assumption with consequences: with thinning blood the mean friction on the wall of this artery would be about a third higher, by our calculation in Lecture 1 §3.

**Outline.** §1 calculates the friction of a steady flow by hand. §2 lets the flow pulsate and explains why the blood near the wall turns back first. §3 contains the main result: the friction rises or falls with the pulsation, depending on what is held fixed. §4 calculates how long an artery would have to be, and what a bend does. §5 collects the uses of the solution and what a passed test leaves open.

**To remember.** Many models contain the straight tube without saying so. Look for it in three places: in the law of friction, in the velocity at the entrance, and in the flow that was calculated from a single measured speed.

## Background

Three ideas return in every section. Reynolds number, Womersley number, and the reach of friction are explained in Lecture 1 §2. Where this lecture speaks of the friction at the wall, it means the wall shear stress.

**Developed flow.** Blood that enters a tube changes its profile on the way, until friction has reached the axis. From there on every cross-section looks like the one before, and the flow is called fully developed. Two forces remain in a steady flow, the pressure and the friction. Blood that moves along the tube never comes to a place where the speed is different, so no force is needed to carry it there. The whole theory of §§1 to 3 rests on this. §4 asks where it holds.

**Pressure gradient.** What drives the blood is not the pressure but its fall along the tube. The fall per metre is called the *pressure gradient* here and written $\Gamma$. It is positive if it drives the blood forwards. The background module M5 writes $G$ for the same quantity.

**Given and calculated.** A tube has one pressure gradient and one flow, and each determines the other. In a problem one of them is given and the other is calculated. This choice looks like a formality. §3 shows that it reverses an answer.

**To remember.** Before reading a result on friction, find the sentence that says what was given: the flow, or the pressure gradient. If there is no such sentence, the result cannot be compared with another one.

## 1. Steady flow

**In short.** In a steady, developed flow the pressure gradient pushes on the cross-section, and friction at the wall holds the blood back. The two forces are equal, whatever the profile looks like. With constant viscosity the profile is a parabola, and the mean flow of our carotid artery gives a wall shear stress of 0.42 Pa, by hand. If a tube is narrowed to half its width at the same flow, the wall shear stress rises eightfold. At the same pressure gradient it falls to half.

### Two forces in balance

Consider a piece of tube with radius $R$ and length $L$. The blood in it moves at a constant speed, so the forces on it cancel. The pressure pushes with $\Gamma L$ on the cross-section $\pi R^2$. The wall holds back with the wall shear stress $\tau_w$ on the surface $2\pi R L$. Equal forces mean

$$
\tau_w = \frac{\Gamma R}{2} .
$$

Neither the viscosity nor the profile was needed. The relation therefore holds for thinning blood as well. It says how the pressure gradient and the friction belong together, but not how much blood flows.

### The parabola

For the flow, the viscosity is needed. The same balance holds for every inner cylinder of blood, so the shear stress grows evenly from zero on the axis to $\tau_w$ at the wall. With constant viscosity $\mu$, the shear rate grows evenly too, and the speed is a parabola. This is Poiseuille flow (box below, and M5 §6). On the axis the blood is twice as fast as on average. The flow $Q$ and the wall shear stress are

$$
Q = \frac{\pi R^4}{8\mu}\,\Gamma , \qquad \tau_w = \frac{8\,\mu\,U}{D} ,
$$

with the mean speed $U$, which is the flow divided by the cross-section, and the width $D = 2R$. The first formula gives the resistance of a tube of length $L$: the fall in pressure per flow is $8\mu L/(\pi R^4)$.

**By hand.** The mean flow of our carotid artery is 6 mL/s, or 6 cm³/s. The cross-section is 0.503 cm², so the blood moves at 11.9 cm/s on average. The shear rate at the wall is $8U/D = 119$ per second. Multiplied by the viscosity, this gives a wall shear stress of 0.42 Pa. The force balance then gives the pressure that friction uses up over 10 cm, 0.16 mmHg. This is very little against an arterial pressure of about 100 mmHg.

> **Calculation.** Mean wall shear stress in the carotid artery: Cross-section: π × (0.8 cm)² ÷ 4 = 0.503 cm²; Mean speed: 6 cm³/s ÷ 0.503 cm² = 11.9 cm/s = 0.119 m/s; Shear rate at the wall: 8 × 0.119 m/s ÷ 0.008 m = 119 per second; Wall shear stress: 0.0035 Pa·s × 119 per second = 0.42 Pa

> **Calculation.** Fall in pressure over 10 cm: Force balance: 4 × 0.42 Pa ÷ 0.008 m = 209 Pa per metre, with unrounded values; Over 0.10 m: 21 Pa = 0.16 mmHg

### Half the width

A long tube is replaced by one of half the width. Either the flow stays the same, or the pressure gradient does.

| Half the width          | Mean speed | Wall shear stress |     Flow | Pressure gradient |
|:------------------------|-----------:|------------------:|---------:|------------------:|
| Flow given              |        × 4 |               × 8 | the same |              × 16 |
| Pressure gradient given |        ÷ 4 |               ÷ 2 |     ÷ 16 |          the same |

Steady, developed flow with constant viscosity in a tube that is narrowed to half its width along its whole length.

The wall shear stress rises in one case and falls in the other. Both rows follow from the same two formulas. In a large artery the first row usually comes closer, because friction in the artery itself uses up almost none of the pressure. The heart and the small vessels behind the artery set the flow. A short narrowing is a different problem, in which the blood speeds up and slows down (see Lecture 5 §3).

At a given flow, the wall shear stress falls with the third power of the width. A width that is 10% too small makes it 37% too large. If the flow is known, the width of the vessel is therefore often the most sensitive input of a calculated wall shear stress. If the flow itself was calculated from a measured speed and the width, most of this effect cancels. At a given speed, a width that is 10% too small makes the wall shear stress only 11% too large.

The parabola from the force balance

The parabola follows from the force balance in two lines. A cylinder of blood with radius $r$ inside the tube is pushed by $\Gamma L$ on $\pi r^2$ and held back by the shear stress $\tau$ on $2\pi r L$. So $\tau = \Gamma r/2$. The shear stress is the viscosity times the shear rate, and the speed $u$ falls outwards:

$$
-\mu\,\frac{du}{dr} = \frac{\Gamma r}{2} \quad\Rightarrow\quad u(r) = \frac{\Gamma}{4\mu}\left(R^2 - r^2\right) ,
$$

because the speed is zero at the wall. Adding up the speed over all rings of area $2\pi r\,dr$ gives the flow, $\pi\Gamma R^4/(8\mu)$. Divided by the cross-section this is $\Gamma R^2/(8\mu)$, half the speed on the axis. For thinning blood only the first step changes: the shear stress still grows evenly, but the shear rate does not, and the profile becomes blunter.

**To remember.** Repeat the first line for any law of the viscosity. If the pressure gradient is given, the shear stress in a developed flow is known before the profile is. If the flow is given, the gradient has to be found first, and this needs the profile.

The flat channel, a common stand-in for the tube

Some test problems, also those for learned models, are two-dimensional: blood flows between two parallel plates. This box compares such a channel with a tube of the same width and the same mean speed (our calculation, formulas in a box of M5 §6).

|                                                 | Tube    | Flat channel |
|:------------------------------------------------|:--------|:-------------|
| Speed on the axis, over the mean                | 2       | 1.5          |
| Wall shear stress                               | $8\mu U/D$ | $6\mu U/D$      |
| Pressure gradient                               | $32\mu U/D^2$ | $12\mu U/D^2$      |
| Mean speed at half the width, flow given        | × 4     | × 2          |
| Wall shear stress at half the width, flow given | × 8     | × 4          |

The channel has wall on two sides and the tube all around. The friction of the channel is therefore 25% lower to begin with, and a narrowing changes it less.

**To remember.** Do not transfer a value of the wall shear stress from a flat picture to an artery. In steady flow at the same width and mean speed it is 25% too low, and at half the width, with the flow given, more than 60%. At the same speed on the axis the two agree, so the comparison depends on what is held fixed.

**To remember.** For a developed flow with constant viscosity, estimate the mean wall shear stress from flow and width before you start a simulation: $8\mu U/D$. If the simulated mean of a nearly straight vessel is far from it, look for a reason, beginning with the width.

## 2. Pulsating flow

**In short.** Blood has mass, so it follows a changing pressure gradient with a delay. Near the wall friction has taken away most of its momentum. The blood there is slow and turns back early. The blood in the middle has more momentum and turns late. For one swing per beat in our carotid artery, the friction at the wall follows the pressure gradient after 95 ms and the flow after 173 ms, by our calculation with the exact solution. For a moment the blood near the wall already runs backwards while the middle still runs forwards.

### The delay of the flow

The heart makes the pressure gradient rise and fall in every beat. As in Lecture 1, the beat is divided into its mean and a sum of sine waves, the harmonics. In a straight, rigid tube with constant viscosity this is more than a way of writing. The equation of the developed flow contains no products of speeds, and therefore each harmonic can be solved alone and the solutions added [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow]. The mean gives the parabola of §1. The rest of this section follows the first harmonic, one swing per beat, and leaves the mean out until §3.

Three effects share the work in a swinging flow: the pressure gradient pushes, friction brakes, and the mass of the blood resists every change of speed. Which of the last two is larger depends on the width.

- **Narrow tube, Wo well below 1.** Friction reaches the axis at once. The flow is a parabola at every moment and rises and falls together with the pressure gradient.
- **Wide tube, Wo far above 1.** Most of the blood feels no friction. It behaves like a body that is pushed back and forth: its speed keeps growing as long as the push lasts, and is highest at the moment when the push ends. The flow lags behind the pressure gradient by a quarter of a swing [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow].

In our carotid artery, with a Womersley number of 6, the flow comes 173 ms after the pressure gradient. This is close to a quarter of the beat, 208 ms. Changing the speed of the blood takes 2.5 times as much force as friction does. In the aorta the delay is almost exactly a quarter of the beat, and the factor is 12.

> **Calculation.** Delays in the carotid artery, one swing per beat: One beat: 60 s ÷ 72 = 833 ms, which is a full turn of 360 degrees; Wall shear stress: 41.2 degrees behind the pressure gradient, 41.2 ÷ 360 × 833 = 95 ms; Flow: 74.9 degrees behind it, 74.9 ÷ 360 × 833 = 173 ms; The two angles come from the exact solution

> **Calculation.** Speeding up against friction in the carotid artery: Compared with the friction of a parabola: Womersley number squared ÷ 8; 6.04² ÷ 8 = 4.6; The friction is 1.80 times that of the parabola (§3): 4.6 ÷ 1.80 = 2.5

### Which blood turns first

Figure 1 shows the profile at a chosen moment. When the pressure gradient changes its sign, it brakes all of the blood equally. The blood close to the wall is slow, because friction holds it back, so a short push is enough to turn it round. The blood in the middle is fast and needs a longer push. As a result, the two parts of the cross-section move in opposite directions for part of every swing. The friction at the wall depends on the blood nearest to it. It therefore follows the pressure gradient after only 95 ms, 78 ms ahead of the flow.

**Figure 1.** The blood near the wall turns before the blood in the middle. Upper panel: profile of a swinging flow across the tube, at the moment marked below. The thin lines show it at eight moments of the beat. Lower panel: pressure gradient, wall shear stress, and flow over one beat, each drawn with the same height. In the opening state as much blood runs forwards as backwards, and the friction at the wall has already changed its direction. *Try:* move the moment through the beat, then choose the tube of 1 mm. The three curves almost fall together, and the profile becomes a parabola. *Simplified:* one sine wave without the steady part, in a long, straight, rigid tube.

### Steeper at the wall, fastest beside the middle

Two features of the profile have consequences later.

**It is steep at the wall.** In a parabola the speed rises over the whole radius, 4 mm in our artery. In the swinging flow it rises within a layer whose thickness is set by the reach of friction, 0.66 mm. The same amount of blood therefore passes with a steeper rise at the wall. The formula for steady flow, $8\mu U/D$, does not know this and gives too little friction for the swinging part. §3 calculates how much is missing.

**The fastest place is a ring.** Taken over the whole swing, the highest speed does not occur on the axis but a little more than 2 mm from the wall, in the carotid artery and in the aorta alike. The braking spreads from the wall like a wave and needs time to travel inwards. At a depth of 2 mm it arrives more than a third of a swing late. By then the blood there has begun to move the other way, and the delayed braking supports it. Further inside, the disturbance has almost died out.

This ring belongs to the swinging part alone. If the steady parabola is added, the axis can remain the fastest place at every moment. In the beat of §3 it does.

The exact solution in symbols

This box gives the formula behind the numbers. The background module M5 §7 shows how the equations of flow reduce to the balance below, and derives the solution step by step. The pressure gradient swings as $\hat\Gamma\cos\omega t$, with $\omega = 2\pi$ times the heart rate. The balance of the developed flow is

$$
\rho\,\frac{\partial u}{\partial t} = \hat\Gamma\cos\omega t + \frac{\mu}{r}\,\frac{\partial}{\partial r}\!\left(r\,\frac{\partial u}{\partial r}\right) .
$$

Painter et al. (2006) derive the solution and arrive at the result that Womersley had published without a derivation [Painter et al. 2006, The rigid tube model]. It is called Womersley flow:

$$
u(r,t) = \mathrm{Re}\left\{\frac{\hat\Gamma}{i\rho\omega}\left[1 - \frac{J_0\!\left(i^{3/2}\,\mathrm{Wo}\,r/R\right)}{J_0\!\left(i^{3/2}\,\mathrm{Wo}\right)}\right]e^{i\omega t}\right\} .
$$

Here $\mathrm{Re}\{\,\}$ means the real part and not the Reynolds number, and $i$ is the imaginary unit. The factor in front of the bracket is the speed that the blood would have without friction. The $i$ in its denominator is the delay of a quarter of a swing. The fraction in the bracket is what friction takes away. It is 1 at the wall, so that the speed is zero there, and fades towards the axis. $J_0$ is a Bessel function, which takes the place in a round tube that sine and cosine have in a flat one. The $n$th harmonic follows with $n\omega$ in place of $\omega$ and $\sqrt n\,\mathrm{Wo}$ in place of $\mathrm{Wo}$.

We calculated the solution twice, with the formula and by solving the balance on a fine grid without Bessel functions. The factors of §3 agree to within 0.01%.

**To remember.** Check an implementation of this formula at its two ends, in size as well as in shape: for small Wo a parabola with the flow of §1, and for large Wo a plug a quarter of a swing late. An error in the power of $i$ shows there. The diameter in place of the radius shows only in the size. For small Wo it gives a perfect parabola with four times the flow.

**To remember.** In the pulsating flow of a large artery, compare moments as well as sizes. Friction at the wall, flow, and pressure gradient reach their peaks at different times, so a snapshot at peak flow shows neither the largest friction nor the largest pressure gradient.

## 3. Wall shear stress in a pulsating flow

**In short.** Does the pulsation raise the friction at the wall? Compared with the formulas for steady flow, applied at each moment, yes, if the flow is given, and no, if the pressure gradient is given. Both follow from the same solution. By our calculation, the swinging part of the flow in our carotid artery causes 1.80 times the friction of a parabola with the same flow. In our invented beat the largest wall shear stress is 1.60 Pa, where the parabola gives 0.86 Pa. The mean over the beat stays at the steady value of 0.42 Pa, as long as the direction is counted, the viscosity is constant, and the tube is long and rigid.

### Two questions with opposite answers

“Does the wall shear stress rise with the pulsation?” has no answer until it is said what stays the same. In both cases below, the swinging flow is compared with a slow swing in the same tube, for which the formulas of §1 hold at every moment.

**The swing of the pressure gradient is given.** The blood has little time to speed up before the push reverses. Less blood moves than in a slow swing, and the friction is lower as well. By our calculation with the exact solution, 17% of the flow and 31% of the wall shear stress are left in our carotid artery. In the aorta it is 1% and 8%. For large Womersley numbers this share of the friction falls towards zero [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow]. The friction itself does not vanish in a wider artery. At the same pressure gradient and heart rate it is about the same in our two arteries, because the friction of the slow swing, with which it is compared, grows with the width.

**The swing of the flow is given.** The same amount of blood has to pass, now through a profile that is steep at the wall. The friction is higher than that of the parabola: 1.80 times in our carotid artery and 6.3 times in the aorta.

The two answers do not contradict each other. In the carotid artery the pressure gradient must be 5.8 times as large as in a slow swing to move the same amount of blood. Of this larger push, 31% ends up as friction, and $5.8 \times 0.31 = 1.80$.

**Figure 2.** The same solution gives two opposite curves. Both show the wall shear stress of a swinging flow, divided by the value from the formula for steady flow. With the flow given it rises with the width, and with the pressure gradient given it falls. Both scales are logarithmic. *Try:* choose a small artery of 2 mm. Both curves are close to 1, and the formula for steady flow is good enough. Then raise the heart rate. *Simplified:* one sine wave, constant viscosity, long rigid tube, without the steady part.

For an artery the second question is usually the useful one. The flow can be measured by ultrasound or magnetic resonance imaging. The pressure gradient along a carotid artery is small, on average about 0.2 mmHg over 10 cm, and is hardly ever known. Moreover, the flow in a large artery is set by the heart and the small vessels and not by the friction in the artery itself (§1).

### An estimate by hand

The factor 1.80 comes from the exact solution, but its size can be found with one division. If the speed rises from zero to its mean value $U$ within the reach of friction $\delta$, the shear rate is $U/\delta$.

Let the flow of our carotid artery swing by 6 mL/s to either side. The mean speed then swings by 0.119 m/s. Over 0.66 mm this gives a shear rate of 180 per second and a wall shear stress of 0.63 Pa. The parabola gives 0.42 Pa and the exact solution 0.75 Pa. The estimate is 16% too low, the parabola 44%.

> **Calculation.** Estimate from the reach of friction: Swing of the mean speed: 0.119 m/s, for 6 mL/s; ÷ 0.00066 m = 180 per second; × 0.0035 Pa·s = 0.63 Pa

The estimate improves with the Womersley number. It is within 10% of the exact value from about 10 upwards, and the parabola up to about 2.9 (our calculation). The carotid artery lies between the two ranges and needs the exact factor. Both limits hold for one swing per beat. A whole beat also contains faster harmonics, so the parabola fails earlier for its peak.

### One beat

Now the steady part is added. The mean flow causes the friction of §1, and each harmonic causes its own, with its own factor and its own lead over the flow. The values are summed at each moment.

**One sine wave.** Let the flow swing around its mean of 6 mL/s by another 6 mL/s. The steady part gives 0.42 Pa and the swinging part 0.75 Pa. The largest wall shear stress is 1.17 Pa. The parabola gives 0.84 Pa at the peak flow of 12 mL/s. At its lowest the wall shear stress is negative: the blood at the wall runs backwards, although the flow through the cross-section never turns. Lecture 5 §2 continues with this beat.

> **Calculation.** Largest wall shear stress for one sine wave: Steady part: 0.42 Pa; Swinging part: 1.80 × 0.42 = 0.75 Pa, with unrounded values; Largest value: 0.42 + 0.75 = 1.17 Pa, smallest: 0.42 − 0.75 = −0.33 Pa; Parabola at the peak flow of 12 mL/s: 2 × 0.42 = 0.84 Pa

**A beat with a steep rise.** Figure 3 shows the invented beat of our adult, made of five sine waves. The flow reaches its peak of 12.4 mL/s after 160 ms. The largest wall shear stress, 1.60 Pa, comes 42 ms earlier, while the flow is still rising. The parabola gives at most 0.86 Pa. During 13% of the beat the blood at the wall runs backwards.

**Figure 3.** The largest friction comes before the largest flow and is almost twice that of a parabola. Upper panel: flow in our carotid artery over one beat. Lower panel: wall shear stress from the exact solution (thick line) and from the formula for steady flow at each moment (dashed). Where the thick line runs below zero, the blood at the wall flows backwards. *Try:* switch to the single sine wave. The peak becomes lower and the backward phase longer, although the mean flow is the same and the peak flow nearly so. *Simplified:* both beats are invented, the tube is long, straight, and rigid, and the viscosity is constant.

Both beats have the same mean flow and nearly the same peak, and yet their largest wall shear stresses are 1.17 and 1.60 Pa. The steep rise makes the difference. It contains fast harmonics, and their friction exceeds the parabola by more, 2.4 times for the second harmonic and 2.9 times for the third. Their timing counts as well. The same beat run backwards in time, with a slow rise and a steep fall, has the same harmonics and the same peak flow, but its largest wall shear stress is only 1.20 Pa (our calculation). A peak of the wall shear stress therefore cannot be calculated from the peak of the flow alone. The shape of the beat is needed.

### Mean and peak

The mean is a different matter. Every sine wave spends as much time above zero as below, so the swinging part cancels over a beat. What remains is the steady value of the mean flow, 0.42 Pa for both beats. This is exact for a developed flow with constant viscosity in a rigid tube. Four conditions limit the statement:

- **Direction counted.** If only the strength is averaged, backward friction no longer cancels forward friction. The mean strength is 0.55 Pa for the sine wave and 0.44 Pa for our beat. This is the average used in most studies (see Lecture 5 §2).
- **Constant viscosity.** Thinning blood breaks the sum of the harmonics. In the calculation of Lecture 1 §3 it raises the mean, with the direction counted, by 28 and 35% in two other made-up beats, compared with the constant 3.5 mPa·s.
- **Developed flow.** Near an entrance and in a bend the mean is distributed differently (§4).
- **Rigid wall.** If the artery is widest when the flow is largest, the mean tends to be lower, because the friction falls with the third power of the width.

In people these conditions do not hold exactly. The lecture notes used above report that, in direct measurements with ultrasound, the shear rate at the wall was higher than the value calculated from the speed on the axis with a parabola, for the mean as for the peak [Blood flow lecture notes, Warsaw 2005, 6. Shear Stress]. The passage names arteries with a yielding wall in particular, and gives neither the size of the difference nor the number of people. It concerns the formula with the speed on the axis, which is too low as soon as the profile is blunter than a parabola. The formula with the flow is probably too low as well, but by less. In the entrance flow of §4, after 4 cm, the first is 21% too low and the second 10% (our calculation).

Laboratory models that replace the pulse by steady flows

This box applies the section to a common experiment. Laboratory models with rigid walls are sometimes run with a series of steady flows in place of the pulse, because the change of the flow in time is held to be immaterial there [Williamson et al. 2024, Reynolds and Womersley Number In-Vivo]. For the wall shear stress our calculation supports half of this. Under the four conditions the mean over the series is right. The peak is not: in our beat the series would give 0.86 Pa in place of 1.60. A rigid wall removes the travelling wave, but not the mass of the blood.

Measured means in the carotid artery, and what the width does to them

Three published means for this artery stand in one volume of lecture notes (Blood flow lecture notes, Warsaw 2005), and this box compares them with our 0.42 Pa.

| Value                                                                 | What it is                                                                                |
|:----------------------------------------------------------------------|:------------------------------------------------------------------------------------------|
| about 1.3 Pa [Blood flow lecture notes, Warsaw 2005, 6. Shear Stress] | the authors’ own observation, probably with ultrasound, number of people not stated there |
| 0.83 ± 0.15 Pa [Blood flow lecture notes, Warsaw 2005, 4. Discussion] | measured shear rate of other authors, with 4 mPa·s, number of people not stated there     |
| 0.65 Pa [Blood flow lecture notes, Warsaw 2005, 3. Results]           | model of the large arteries, 6.5 mL/s                                                     |

The authors of the model explain its distance from the measured 0.83 Pa by the different widths of the arteries [Blood flow lecture notes, Warsaw 2005, 4. Discussion]. The third power of §1 shows how much this can be. At the same 6 mL/s an artery of 6.9 mm, the mean of an ultrasound study quoted in Lecture 1, has 0.65 Pa, and one of 6.3 mm has 0.86 Pa. Magnetic resonance imaging of 28 mostly older people even gave 5.0 mm [Manbachi et al. 2011, 3.1. Shape Characterization], which would mean 1.71 Pa at our flow. Ultrasound studies of people of similar age found 6.1 to 6.5 mm [Manbachi et al. 2011, 4.2. Relationship to previous work]. The authors explain a part of the difference by the place of the measurement and the larger share of women, and consider their mean 7 to 14% too small [Manbachi et al. 2011, 4.2. Relationship to previous work] for the rest. Our 8 mm is a wide artery by all of these measurements. The low mean of our example is a consequence of this choice.

> **Calculation.** Mean wall shear stress for other widths at 6 mL/s: It falls with the third power of the width, computed with unrounded values; 6.9 mm: 0.42 × (8 ÷ 6.9)³ = 0.65 Pa; 6.3 mm: 0.42 × (8 ÷ 6.3)³ = 0.86 Pa; 5.0 mm: 0.42 × (8 ÷ 5.0)³ = 1.71 Pa

The width can thus explain a large part of the spread between 0.42 and 1.3 Pa, but perhaps not all of it. At 6 mL/s, 1.3 Pa would need a width of 5.5 mm (our calculation), less than the means from ultrasound. How much it explains here is open, because flow and width are not given for all three values, and the viscosity differs as well: the two lower published values were calculated with 4 mPa·s. The authors tested their explanation and call the agreement good, within 20% [Blood flow lecture notes, Warsaw 2005, 4. Discussion]. With the widths of the other study, their model gave 1.04 Pa [Blood flow lecture notes, Warsaw 2005, 4. Discussion], now more than the measured 0.83. The measured value is 20% below this result, and the result is 26% above the measured value.

**To remember.** Never compare two values of the wall shear stress without the width and the flow behind them. At the same flow, a difference of 8% in the width already changes the value by about a quarter.

**To remember.** Ask of every statement on pulsation and wall shear stress: at a given flow or at a given pressure gradient, the swinging part or the whole flow, the peak or the mean? For a peak at a given flow, use the exact factor and the exact lead for each harmonic. The formula $8\mu U/D$ gives the mean under the four conditions of this section, and too low a peak in a large artery.

## 4. Entrance and bends

**In short.** An artery is like the tube of this lecture only where it is straight, and only behind its entrance length. If the blood enters with a flat profile, the steady part of the flow in our carotid artery needs 13 cm to become a parabola, more than such arteries are long. The friction at the wall comes within 10% of its final value much earlier, after about 4 cm for the steady and 3 cm for the swinging part, by our calculation. Bends are the harder problem. In simulations of a typical carotid artery, even slight ones make the wall shear stress unequal around the circumference.

### The steady part

Let blood enter a tube with the same speed everywhere, as from a wide chamber. At the wall it stops at once. The braked layer grows inwards along the way, while the core becomes faster, because the same volume has to pass. When the layers meet on the axis, the parabola forms.

The distance until the speed on the axis has reached 99% of its final value is the entrance length $L_e$. Friction needs a time proportional to $R^2/\nu$ to reach the axis, and in this time the blood travels at about its mean speed. The entrance length is therefore proportional to $U D^2/\nu$, that is, to the Reynolds number times the width. We calculated the constant for the steady flow (box below):

$$
L_e \approx 0.056\ \mathrm{Re}\; D .
$$

With the mean Reynolds number of 289, the entrance length in our carotid artery is 16 widths, or 13 cm. In the aorta it would be 1.8 m, far more than the aorta is long.

> **Calculation.** Entrance length of the steady flow in the carotid artery: Mean Reynolds number: 0.119 m/s × 0.008 m ÷ (3.3 × 10⁻⁶ m²/s) = 289, with unrounded values; 0.056 × 289 = 16.2 diameters; 16.2 × 8 mm = 130 mm = 13 cm

> **Calculation.** Entrance length in the aorta: Mean Reynolds number for 84 mL/s: 1,012; 0.056 × 1,012 = 57 diameters; 57 × 32 mm = 1.8 m

The width cancels if the flow is given: the length is 22 mm for every mL/s, in a wide tube as in a narrow one. The carotid arteries measured in one study were all shorter than 13 cm, the longest 12 cm [Manbachi et al. 2011, References]. In 28 people the left one measured 10 cm on average and the right one 8 cm [Manbachi et al. 2011, 3.1. Shape Characterization]. Even a straight carotid artery of these lengths would not carry a finished parabola.

**Figure 4.** The parabola is not finished when the artery ends, but the friction nearly is. Upper panel: profiles of a steady flow along a straight tube that the blood enters with equal speed everywhere. Lower panel: wall shear stress over its final value. The shaded band spans the two mean lengths measured for the carotid artery. *Try:* lower the flow to 3 mL/s. The entrance length falls to half and the profile is developed before the artery ends. *Simplified:* steady flow, a flat profile at the entrance, a straight tube of 8 mm, drawn much shorter than it is.

For the wall shear stress the entrance is less serious, as the lower panel of Figure 4 shows. It starts very high, falls quickly, and is within 10% of its final value after a little more than 4 cm, a third of the entrance length. After 10 cm it is 2% too high. The axis, by contrast, still lacks 12% of its speed after 4 cm. The pressure needs longer too, because it also has to speed up the core: over the first 10 cm it falls 1.4 times as much as in the parabola (our calculation).

Simpler models nevertheless take the resistance of a vessel from the parabola (see Lecture 3 §1). For the pressure this is usually acceptable, for two reasons. In small arteries, where the resistance counts, the entrance is short: with 0.1 mL/s it is about 2 mm. In large arteries the parabola is a poor description, but friction uses up only a fraction of a mmHg there.

### The swinging part

The swinging part settles faster. Friction does not have to reach the axis, because its influence ends after a few times $\delta$ in any case. In our carotid artery the difference is small, because friction reaches over more than half of the radius there. The wall shear stress is within 10% after about 3 cm for the swinging part and 4 cm for the steady part. The speed on the axis is within 1% after about 11 and 13 cm (our calculation for a small swing, box below). That the swinging part has the shorter inlet length [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow] is known from theory for Womersley numbers above 1.

A recommendation on the length of the inlet is easily misread. A review of models of the abdominal aorta reports that the pulsating profile is obtained with an inlet length of at least 3 widths if the simulation starts from a parabola, and that 10 are enough if it starts from a flat profile [Ramazanli et al. 2025, 3.1. Inlet BCs]. The added piece of tube serves to produce the exact profile of a long tube without programming it. Whether 10 widths are enough for the steady part depends on the Reynolds number. At the beginning of our aorta, where the whole output of the heart passes, the formula above asks for 57. The abdominal aorta carries only a part of this flow and needs fewer, but the number has to be calculated from its own flow and width. The inlet also does not show that the blood of the patient has this profile. It makes the choice between a parabola and a flat profile less important, but replaces it by another choice: with a longer inlet, the simulation represents a long straight tube more exactly. The artery in the body may have been anything but that.

### Bends

In a bend the blood is pushed outwards by its own momentum, the fast blood in the middle more than the slow blood at the wall. The core drifts to the outer side, and slow blood returns along the walls to the inner side. Two eddies form across the direction of flow, the *secondary flow*. After some distance, the fastest blood lies towards the outer wall [Blood flow lecture notes, Warsaw 2005, 2.2.1. Steady flow in a curved tube], and so does the high wall shear stress. Directly at the beginning of a bend that the blood enters with a flat profile, the order is reversed: there the speed is highest at the inner wall [Blood flow lecture notes, Warsaw 2005, 2.2.1. Steady flow in a curved tube]. The rule “fast blood is outside” therefore needs a distance. In our aorta the blood moves only about 9 cm in a whole beat, less than three widths, so the rule should not be assumed in its first part.

How strong the effect is can be judged by the *Dean number*, the Reynolds number times the square root of the vessel radius divided by the radius of the bend. Definitions vary, so a value is useful only together with its formula.

The part of the carotid artery in the neck is only slightly bent. A typical radius of the bend is 60 times the radius of the vessel [Manbachi et al. 2011, 3.2. CFD Models]. In the chest it is 15 times [Manbachi et al. 2011, 3.2. CFD Models], a much stronger bend. For our adult this gives a Dean number of 37 at the mean flow and 77 at the peak.

> **Calculation.** Dean number of the carotid artery: Radius of the vessel ÷ radius of the bend: 1/60, square root 0.129; Mean flow: 289 × 0.129 = 37; Peak flow: 598 × 0.129 = 77

A Dean number of 65 [Manbachi et al. 2011, 4.1. Summary and implications of findings] was enough to distort the profile clearly in simulations of a typical carotid artery, by the group that measured the lengths. The simulation started with the exact pulsating profile and used rigid walls. Near the outlet the wall shear stress, averaged over the beat, lay between 0.75 and 2.25 times [Manbachi et al. 2011, 4.1. Summary and implications of findings] the value at the inlet, depending on the side of the artery. At the mean flow our artery has little more than half of this Dean number, so its spread may differ. If the same spread held, the 0.42 Pa would become 0.3 to 0.9 Pa. The authors conclude, in the words of an earlier study, that developed flow in this artery is “the exception rather than the rule” [Manbachi et al. 2011, 4.1. Summary and implications of findings]. They did not compare their result with measured velocities.

> **Calculation.** The same spread in our artery: 0.75 × 0.42 = 0.3 Pa and 2.25 × 0.42 = 0.9 Pa

### What is measured

Measurements in people show the effect of bends as well. In 51 curved arteries of the brain, found among 44 healthy adults, magnetic resonance imaging of the flow gave 1.49 Pa on the outer side and 1.26 Pa on the inner side [Bai et al. 2022, Regional variation of WSS and OSI at inner and outer curvatures of curved M1 section, ‘WS…] for the wall shear stress averaged over the beat. Only about 3 image points [Bai et al. 2022, Limitations] fit across that artery, so both values are rough. The direction of the difference agrees with the theory of the bend. For the carotid artery, a report on ultrasound measurements in people, whose number it does not state there, describes profiles that are mostly parabolic between the pulses and at the start of a pulse, and flat at its peak [Blood flow lecture notes, Warsaw 2005, 3.1. In vivo Test]. While the flow slows down, the blood near the wall can be faster than in the middle [Blood flow lecture notes, Warsaw 2005, 3.1. In vivo Test], which does not happen in our beat of §3. The profiles of the tube are thus recognisable in the artery, but not reliable for every place on its wall.

How much does this matter for a simulation that needs a profile at its entrance? One study compared simulations of the carotid bifurcation, the place where the artery divides, with three assumed profiles against simulations with the profile measured in the same patient. With the parabola, the wall shear stress averaged over the beat and a measure of its change of direction came closest to those with the measured profile [Campbell et al. 2012 (abstract), ¶4], closer than the exact pulsating one. The shape of the vessel and the flow over the beat had more influence than the profile [Campbell et al. 2012 (abstract), ¶4]. Only the abstract was available to us, and it does not say how many patients were studied. The more exact solution is not automatically the better input.

How the entrance was calculated, and why other constants exist

This box explains where the 0.056 comes from. We solved the equations of steady flow in a simplified form for long tubes, in which the friction between neighbouring cross-sections is neglected and the pressure is the same across the section. The friction between the wall and the layers further inside is kept. The profile is flat at the entrance and is followed downstream in small steps. Two independent programs give 0.0558 and 0.0556.

| Question                       |         Distance |
|:-------------------------------|-----------------:|
| Axis at 95% of its final speed | 0.031 Re $D$ |
| Axis at 99% of its final speed | 0.056 Re $D$ |
| Wall shear stress within 10%   | 0.019 Re $D$ |
| Wall shear stress within 5%    | 0.028 Re $D$ |

**The swinging part.** In the entrance the profile changes along the way, so the equations contain products of speeds, and the sum of §2 is not exact there. We therefore calculated the mean flow together with a small swing of 1 mL/s. An estimate by hand gives only the order of magnitude: friction needs about $1/\omega$, or 0.13 s, to reach over the length $\delta$, and in this time the blood travels 2 to 3 cm.

> **Calculation.** Way of the blood while friction reaches δ: Time: 1 ÷ 7.54 per second = 0.13 s; At the mean speed: 12 cm/s × 0.13 s = 1.6 cm; At the peak speed: 25 cm/s × 0.13 s = 3.3 cm

**The criterion.** A constant without its criterion is of little use. A flat profile at the entrance is also an assumption. The blood enters the left carotid artery from the arch of the aorta, and its profile there is probably already skewed.

The lecture notes used above calculate an entrance length of about 40 radii for the carotid artery, at a Reynolds number of 300 [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow]. This is 20 widths, against 17 with our constant, and leads to the same conclusion.

**To remember.** When you quote an entrance length, name the quantity and the tolerance.

**To remember.** Before you assume developed flow, make two checks. Compare the length of the straight piece with $0.056\ \mathrm{Re}\,D$, or with a third of it if only the mean wall shear stress counts. Then look for bends, also just upstream. In a bend the value at one place on the wall is not that of the tube, and even the average around the circumference can lie well above it (example in §5).

## 5. What the straight tube is good for

**In short.** The exact solution has three good uses: as an estimate by hand, as a part of simpler models, and as the first test of a program. A passed test shows that the program handles an evenly falling pressure, friction with constant viscosity, and the change in time, to the accuracy that was reached. It proves nothing about the carrying of momentum, about bends and branches, about irregular flow, or about the choice of the model, because none of these occurs in the exact solution.

### Three uses

**As an estimate.** Mean wall shear stress, loss of pressure, and entrance length follow from flow, width, and viscosity in a minute. A simulation that departs from these values by a factor of two needs an explanation. There can be a good one. In a comparison of 26 teams that simulated the same five aneurysms, bulges of arteries in the brain, the wall shear stress in the artery leading to the aneurysm, averaged around the circumference, was 1.5 times the value of the parabola [Valen-Sendstad et al. 2018, Inflow and Outflow Variability] in the median. Each team’s own flow and width enter both values, so the profile makes the difference. Among the teams that also simulated the bends of the artery upstream, the median lay between 1.3 and 1.7 [Valen-Sendstad et al. 2018, Inflow and Outflow Variability] in the five cases. From this the authors conclude that the flow in this artery cannot be assumed to be developed [Valen-Sendstad et al. 2018, Inflow and Outflow Variability].

**As a part of simpler models.** A model without a cross-section cannot calculate the friction, so it has to be told. Lumped models take the resistance of §1 (see Lecture 3 §1). Models along the vessel need a profile for the friction and mostly assume one that never changes over the beat (see Lecture 4 §1). §3 shows the consequence. If this profile is a parabola, the friction is too weak for the swinging part, by a factor of 1.8 in our carotid artery. A fixed profile that is steeper at the wall can correct this for one width and one frequency, but then gives too much friction for the mean flow. In both cases the friction depends only on the present flow and comes too late.

**As a bridge from a measured speed to the flow.** Ultrasound often gives only the highest speed in the cross-section, usually that on the axis, whereas the flow is what a model needs. The step from one to the other assumes a profile. In the study of 17 volunteers behind our mean flow, the flow was calculated with the solution of §2 [Holdsworth et al. 1999 (abstract), ¶4]. The 6 mL/s of our example are thus not a pure measurement. They contain the assumption of a long, straight tube.

### What a passed test proves

New flow programs are usually run first on a steady and on a pulsating flow in a straight tube. This is right, because the exact answer is known at every point and at every moment. But the test sees only those parts of the equations that are at work in a straight tube. The last column of the table mentions invented answers, which are explained below it.

| Part of the program                                                                         | Tested by the steady tube | Tested by the pulsating tube | A test that can see it                                |
|:--------------------------------------------------------------------------------------------|:--------------------------|:-----------------------------|:------------------------------------------------------|
| Pressure, friction, blood at rest at the wall                                               | yes                       | yes                          |                                                       |
| Change in time                                                                              | no                        | yes                          |                                                       |
| Carrying of momentum along and across the flow                                              | no                        | no                           | entrance of the tube, bend, invented answer           |
| Terms that contain a change of width                                                        | no                        | no                           | narrowing tube, invented answer                       |
| Balance of volume, and its link with the pressure, where the velocity changes along the way | no                        | no                           | invented answer                                       |
| Viscosity that depends on the shear rate                                                    | no                        | no                           | steady tube with thinning blood                       |
| Irregular (turbulent) flow                                                                  | no                        | no                           | experiment, or a calculation that resolves the eddies |
| Coupling to a simpler model at the outlet                                                   | no                        | no                           | tube that ends in a known resistance and store        |
| Moving wall                                                                                 | no                        | no                           | pressure wave in an elastic tube                      |
| Shape taken from an image, choice of conditions at the ends                                 | no                        | no                           | measurement                                           |

What the exact solution for a straight, rigid tube with constant viscosity can test (our compilation).

The third row is the most important one. In a developed flow the blood carries momentum along the tube, but arrives where the speed is the same. The term of the equations that describes this is exactly zero. A program with a wrong factor in front of this term multiplies zero by the wrong factor and passes. In a narrowing or a bend the same term decides where the jet goes, and the fault appears there for the first time.

Lecture 12 §3 carries this out: two solvers with a built-in fault pass the test in the straight tube without a sign of trouble, and only an invented answer exposes them. The method of manufactured solutions is the systematic remedy. The answer is chosen first, any smooth velocity that uses all terms, and the program is given the additional force that makes this answer exact. The entrance flow of §4 is a simple extra test, since there the profile changes on its way. Its reference comes from simplified equations, however, and is not exact.

Even a program without faults may describe the wrong thing. The solution of this lecture assumes a straight, rigid tube, a constant viscosity, and developed flow. Passing the test says nothing on whether an artery satisfies these assumptions.

A narrowing that is almost round: when a symmetric model hides the answer

This box gives an example of a flow for which the test in the tube is no preparation. A round tube narrows evenly, leaving a quarter of its area. A model that uses the symmetry calculates only one slice of the round tube, and gives a straight jet along the axis.

Samuelsson et al. calculated the steady flow in this shape in three dimensions, without assuming symmetry (Samuelsson et al. 2015). Between mean Reynolds numbers of 390 and 713, formed with the width of the open tube, two solutions exist for the same conditions [Samuelsson et al. 2015, IV. CONCLUSION]: the straight jet, and a jet that leans strongly to one side. If the narrowing is shifted sideways by only 0.27% of the width, the straight jet loses its stability at 350 instead of 713 [Samuelsson et al. 2015, IV. CONCLUSION]. In an artery of 8 mm this shift is 0.02 mm.

A slice cannot show the leaning jet. A finer mesh, that is, more and smaller cells in the calculation, does not help, because it refines the symmetric answer. The result is for a steady inflow and one idealised shape. The leaning jet itself begins to swing from a Reynolds number of 417 [Samuelsson et al. 2015, IV. CONCLUSION]. The study says nothing on the jet in a particular patient.

**To remember.** Symmetry of the model is an assumption about the flow. Test it with a slightly disturbed shape in three dimensions.

**To remember.** Write behind every test which terms of the equations were at work in it. For blood flow in a narrowing or a bend, add at least one test in which the profile changes along the way. Report “passed in a straight tube” as what it is, a necessary first step.

## 6. Summary

**In short.** In a long, straight, rigid tube with constant viscosity, friction can be calculated exactly. The mean wall shear stress follows from flow and width by hand, 0.42 Pa in our carotid artery. For a given flow, the pulsation raises the friction of the swinging part above that of a parabola, by our calculation to 1.80 times in this artery. For a given pressure gradient it lowers this friction below that of a slow swing. Real arteries are too short and too bent for the solution to hold at every place on the wall.

- **Steady flow.** The pressure gradient times half the radius equals the wall shear stress, for any viscosity. With constant viscosity the profile is a parabola. Half the width at the same flow means eight times the wall shear stress.
- **Pulsating flow.** The blood near the wall is slow and turns first. For one swing per beat in our carotid artery, the friction follows the pressure gradient after 95 ms and the flow after 173 ms (our calculation).
- **Given flow.** The swinging part causes 1.80 times the friction of the parabola in our carotid artery and 6.3 times in our aorta. In our invented beat the largest value is 1.60 Pa, against 0.86 Pa from the parabola (our calculation).
- **Given pressure gradient.** Of the friction of a slow swing, 31% is left in our carotid artery and 8% in our aorta (our calculation).
- **Mean over the beat.** It equals the steady value of the mean flow if the direction is counted, the viscosity is constant, the wall is rigid, and the flow is developed.
- **Entrance.** The steady part needs 13 cm in our carotid artery, by our calculation with a flat profile at the entrance. The mean lengths of real ones are 8 and 10 cm. The wall shear stress is within 10% after a little more than 4 cm.
- **Bends.** In a simulation of a typical carotid artery the wall shear stress varied threefold around the circumference.
- **Test.** A program that reproduces the straight tube has not yet shown that it carries momentum correctly.

| Question                     | Exact solution for the straight tube                                                                                                                                                                              |
|:-----------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **What does it calculate?**  | Velocity over the cross-section, wall shear stress, and pressure gradient, at every moment of the beat                                                                                                            |
| **What does it leave out?**  | Entrance, bends, branches, narrowings, thinning blood, irregular (turbulent) flow, and the moving wall                                                                                                            |
| **Which data does it need?** | Width, viscosity, density, heart rate, and either the flow or the pressure gradient over the beat                                                                                                                 |
| **When is it enough?**       | For the mean pressure loss of a vessel many times longer than its entrance length, as small arteries are, for the size of the mean wall shear stress in a nearly straight one, and as the first test of a program |

The four questions of the series, for the flow of this lecture.

## 7. Open questions

- **Which profile do the blood vessels of a patient have at the entrance of a simulation?** In the study of §4 the parabola did better than the exact pulsating profile, in one region, the carotid bifurcation. Whether this holds for other arteries we have not found in the papers read here.
- **How large is the peak of the wall shear stress in a real carotid artery?** Our 1.60 Pa belong to an invented beat. One type of ultrasound system measures the shear rate 0.3 mm from the wall [Blood flow lecture notes, Warsaw 2005, 6. Shear Stress], and in an artery of 6 mm it is about 10% too low for this reason [Blood flow lecture notes, Warsaw 2005, 6. Shear Stress]. This holds for a parabola, however steep it is. At the peak the profile is steep only in a thin layer, and its slope falls faster with the distance from the wall, so we expect a larger error.
- **Can the Dean number predict the distortion?** The authors of the simulation of §4 warn that their simplifications may matter for a quantitative prediction from the bend alone [Manbachi et al. 2011, 4.3. Potential Limitations].
- **How should thinning blood and pulsation be combined?** With a viscosity that depends on the shear rate the harmonics no longer add up, and the factor 1.80 has no exact counterpart. Every beat has to be calculated by itself.

## 8. Check yourself

**Explain**

1.  A colleague asks whether the pulsation raises or lowers the wall shear stress in a large artery. Why can the question not be answered as it stands? Give both complete questions and their answers.
2.  Why does the blood near the wall turn back earlier than the blood on the axis, although the same pressure gradient acts on both?

**Estimate**

3.  An artery is 6 mm wide and carries 3 mL/s on average. The viscosity is 3.5 mPa·s and the density 1,060 kg/m³. Calculate the mean speed, the mean wall shear stress, and the entrance length of the steady part.
4.  The flow in the same artery swings by 3 mL/s around its mean, with 72 beats per minute. Estimate the swinging part of the wall shear stress from the reach of friction. Does the wall shear stress change its direction?

**Diagnose**

5.  A report gives the largest wall shear stress of a carotid artery as $8\mu U/D$ with the speed at peak flow. Is the value too high or too low, and which information is missing to correct it?
6.  A new program reproduces the pulsating flow in a straight tube to four digits. In a narrowed tube its pressure loss is wrong, and a finer mesh, that is, more and smaller cells in the calculation, does not change this. Which part of the program do you suspect, and why did the test not show it?

**Decide**

7.  For a simulation of the aorta, a group extends the inlet by 10 widths and writes that the influence of the inlet profile is thereby removed. What does the extension achieve, and what would you ask for?

**Research**

8.  In the volunteers of §5 the highest speed in the cross-section, which we take for the speed on the axis, was 38.8 cm/s on average, and the calculated mean flow was 6.0 mL/s. Which width belongs to this pair if the mean profile is a parabola? What follows for our adult with 8 mm?
9.  In a straight tube each harmonic can be calculated alone. Explain why this is not possible in a bend, and what it means for a table of ready factors such as the 1.80.

Answers

1.  It does not say what is held fixed. At a given swing of the flow, the friction of the swinging part is higher than that of a parabola, 1.80 times in our carotid artery. At a given swing of the pressure gradient it is lower, 31% of the slow swing. The mean over the beat changes in neither case, under the four conditions of §3.
2.  The pressure gradient changes the speed of all blood equally. The blood near the wall is slow, because friction holds it back. A short push is enough to turn it round, whereas the fast blood on the axis needs a longer one. This holds if the mass of the blood counts. At a small Womersley number, friction balances the pressure everywhere, and all of the blood turns at almost the same time (§2).
3.  The cross-section is 0.283 cm², so the mean speed is 10.6 cm/s. The wall shear stress is $8 \times 0.0035 \times 0.106/0.006 = 0.50$ Pa. The mean Reynolds number is 193, and the entrance length $0.056 \times 193 \times 6$ mm, about 6.5 cm (§§1 and 4).
4.  The mean speed swings by 0.106 m/s. Divided by 0.66 mm and multiplied by the viscosity this gives 0.56 Pa. This is more than the steady 0.50 Pa, so the direction changes at the wall. The exact value is 0.71 Pa, with a factor of 1.43 at a Womersley number of 4.5. The estimate is 21% low, because the number is not large (§3).
5.  Too low in a large artery, as the swinging part causes more friction than the parabola. The shape of the flow over the beat is missing. With it, each harmonic gets its own factor and its own lead. Width, viscosity, and a check for entrance and bends are needed as well (§3).
6.  The part that carries momentum, or a term that contains the change of the width. In a straight tube both are exactly zero, whatever factor stands in front of them. That a finer mesh does not help excludes a coarse mesh. It does not exclude other causes that a finer mesh cannot remove: a model that forces symmetry, the conditions at the ends, or a reference that was measured and not calculated from the same equations (§5).
7.  The extension brings the flat profile closer to that of a long straight tube. For the mean flow it does not reach it: our aorta would need 57 widths, and after 10 the axis has only 1.6 times the mean speed in place of 2 (our calculation). Even a longer extension would not remove the influence of the choice, since the choice is then “long straight tube”. The aorta begins at the heart valve and is bent. Ask for a comparison of two plausible profiles, best with a measured one, and for the change in the quantity of interest (§4).
8.  In a parabola the mean speed is half the axis speed, 19.4 cm/s. The cross-section is then 0.31 cm² and the width 6.3 mm. [Calculation: Width that belongs to the measured speed and the calculated flow: Average speed on the axis 38.8 cm/s, in a parabola twice the mean speed: 19.4 cm/s; 6.0 cm³/s ÷ 19.4 cm/s = 0.31 cm²; Width of a circle with this area: 6.3 mm] The mean profile over the beat is a parabola in the exact solution too, so the step is allowed there. In real arteries the mean profile can be blunter. This would not change the width, because the 6.0 mL/s were themselves calculated with the exact solution (§5). The true flow would then be larger than 6.0 mL/s. An artery of 8 mm with 6 mL/s has slower blood than these volunteers. Our adult combines a flow and a width from different groups (§§3 and 5).
9.  In a bend the secondary flow carries momentum across the section, and this term contains products of speeds. The product of two harmonics creates new ones, so the sum of two solutions is no longer a solution [Blood flow lecture notes, Warsaw 2005, 2.2.1. Steady flow in a curved tube]. A factor from a table for the straight tube has no exact meaning there, and even the mean over the beat depends on the pulsation (§§2 and 4).

## 9. Limits of the evidence

**In short.** The central numbers of this lecture are exact for an idealised tube and an invented beat. They are not measurements. The evidence from people concerns the shape of the carotid artery, its flow, and one curved artery of the brain. Statements on bends in the carotid artery rest on one simulation study.

- **A made-up person.** Width and flow come from different groups. The width of 8 mm is large compared with ultrasound (6.9 mm) and with magnetic resonance imaging of older people (5.0 mm, by the authors’ own account somewhat too small). Between 5 and 8 mm the wall shear stress at a given flow changes by a factor of about four.
- **An invented beat.** The five sine waves were chosen for a smooth pulse. Compared with the 17 volunteers, the pulse is gentle: their highest speed reached 108 cm/s at the peak [Holdsworth et al. 1999 (abstract), ¶4] and 39 cm/s on average [Holdsworth et al. 1999 (abstract), ¶4], a ratio of 2.8, against 1.6 in our beat (our calculation). The rise that §3 calls steep is so only beside a sine wave. A steeper one would give a higher peak of the wall shear stress.
- **Constant viscosity.** With thinning blood the mean in our artery would be about a third higher than with 3.5 mPa·s, by our calculation in Lecture 1 §3, and the harmonics would no longer add up exactly. The authors of the simulation of §4 expect the effect to be small. They cite an earlier study in which the influence of thinning blood was negligible for the flow at the carotid bifurcation [Manbachi et al. 2011, 4.3. Potential Limitations]. The artery in their own simulation is narrower than ours. At a given flow this raises the shear rate, so we expect a smaller effect there than in our artery.
- **Orderly flow.** The exact solution assumes that the blood moves in orderly layers. In a long pipe with steady flow, irregular eddies become possible at a Reynolds number of about 2,000 (see Lecture 1 §2). Our carotid artery stays below this with about 600 at the peak. The aorta reaches 4,400, so its factor of 6.3 belongs to the idealised tube.
- **Rigid wall.** The moving wall changes width and profile during the beat. The lecture does not estimate this effect.
- **Simulation of the bends.** It used rigid walls, a constant viscosity, a developed profile at the inlet, and a Womersley number of 3, half of ours. It was not compared with measured velocities.
- **Wall shear stress from images.** It is calculated from velocities near the wall. With about three image points across the artery it depends on the method used.
- **Abstracts.** Of the study of the 17 volunteers and of the comparison of inlet profiles we read only the abstracts.

Table of evidence

This table lists the published results on which the lecture rests, with the kind of evidence.

| Result                                                               | Source                           | Kind of evidence                                      | Cases                                 |
|:---------------------------------------------------------------------|:---------------------------------|:------------------------------------------------------|:--------------------------------------|
| Length, width, and bends of the carotid artery                       | Manbachi et al. 2011             | magnetic resonance imaging                            | 28 people, mostly older               |
| Wall shear stress in a bent carotid artery                           | Manbachi et al. 2011             | simulation, rigid walls                               | typical shapes built from the medians |
| Outer and inner side of a bend                                       | Bai et al. 2022                  | wall shear stress calculated from measured velocities | 44 healthy adults                     |
| Mean flow in the carotid artery                                      | Holdsworth et al. 1999, abstract | ultrasound, flow calculated from the speed            | 17 volunteers                         |
| Results with the parabola closest to those with the measured profile | Campbell et al. 2012, abstract   | simulation against simulation                         | number not in the abstract            |
| Means of 0.65, 0.83, and 1.3 Pa                                      | lecture notes of 2005            | a model, a quoted measurement, and a measurement      | not all stated                        |
| 1.5 times the parabola before an aneurysm                            | Valen-Sendstad et al. 2018       | simulations                                           | 26 teams, 5 cases                     |
| Leaning jet behind a narrowing                                       | Samuelsson et al. 2015           | simulation and stability analysis, steady flow        | 1 idealised shape                     |
| Inlet of at least 3 widths, or of 10                                 | Ramazanli et al. 2025            | review that quotes one study                          | not stated there                      |
| 1.80 and 6.3 times, 1.60 Pa, 13 cm                                   | ours                             | exact solution, and a calculation for the entrance    | made-up adult                         |

**To remember.** Count the rows in which a calculated wall shear stress was compared with one measured in the same artery. There is none, and this is the reason why the assumptions deserve so much attention. The model behind the 0.65 Pa was compared only with values from other people.

**To remember.** Use the numbers of this lecture for the size of an effect and for its direction. For a value in a person, measure the width and the flow over the beat, and use the real shape of the vessel.

## Further reading

- Painter et al. (2006): steady and pulsating flow in a tube, with the solution written out step by step (Painter et al. 2006).
- Manbachi et al. (2011): how long, how wide, and how bent the carotid artery is, and what this does to the profile (Manbachi et al. 2011).
- Blood flow lecture notes, Warsaw 2005: entrance flow, curved tubes, and ultrasound measurements of the shear rate in one volume (Blood flow lecture notes, Warsaw 2005).
- Background modules: M5 §4 for the equations, M5 §6 and §7 for the derivation of the exact solutions, M5 §6 also for the entrance length, and M2 §11 for invented answers as tests.
- Related lectures: Lecture 1 for Reynolds and Womersley numbers and for thinning blood, Lecture 3 for lumped models, Lecture 4 for models along the vessel, Lecture 5 for wall shear stress in three dimensions, and Lecture 12 for tests of programs.

## References

- Bai et al. 2022. Distribution and regional variation of wall shear stress in the curved middle cerebral artery using four-dimensional flow magnetic resonance imaging. https://pmc.ncbi.nlm.nih.gov/articles/PMC9703110/
- Blood flow lecture notes, Warsaw 2005. Blood Flow Modelling and Diagnostics (lecture notes). http://bluebox.ippt.pan.pl/~tkowale/bf2005/bf2005_book.pdf
- Campbell et al. 2012 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/22757489?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/22757489?resultType=core&format=json
- Holdsworth et al. 1999 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/10475577?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/10475577?resultType=core&format=json
- Manbachi et al. 2011. On the Shape of the Common Carotid Artery, with Implications for Blood Velocity Profiles. https://pmc.ncbi.nlm.nih.gov/articles/PMC3494738/
- Painter et al. 2006. Pulsatile blood flow, shear force, energy dissipation and Murray's Law. https://pmc.ncbi.nlm.nih.gov/articles/PMC1590016/
- Ramazanli et al. 2025. Modeling Techniques and Boundary Conditions in Abdominal Aortic Aneurysm Analysis: Latest Developments in Simulation and Integration of Machine Learning and Data-Driven Approaches. https://pmc.ncbi.nlm.nih.gov/articles/PMC12108684/
- Samuelsson et al. 2015. Breaking axi-symmetry in stenotic flow lowers the critical transition Reynolds number. https://mpj1001.user.srcf.net/papers/PoF_Samuelson_Tam_Juniper.pdf
- Valen-Sendstad et al. 2018. Real-World Variability in the Prediction of Intracranial Aneurysm Wall Shear Stress: The 2015 International Aneurysm CFD Challenge. https://pmc.ncbi.nlm.nih.gov/articles/PMC6290689/
- Williamson et al. 2024. Literature Survey for In-Vivo Reynolds and Womersley Numbers of Various Arteries and Implications for Compliant In-Vitro Modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC11319390/
