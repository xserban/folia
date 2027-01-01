# Pressure waves along the arteries

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm3-arterial-wave-models/ · Version 0.17 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Epstein et al. 2015, ¶4], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture follows the pulse along the arteries. It explains what sets its speed, how the speed is measured and what it can and cannot tell about a person, what happens where an artery divides, and how a measured rise of pressure is separated into an arriving and a returning wave. Lecture 1 gives the ladder of models and the made-up adult, and Lecture 3 the pressure in the aorta. Its §2 is enough to follow this lecture. Medical words are explained where they appear. Nothing in the lecture is medical advice.*

## Introduction

A beat that is felt at the wrist left the heart about a tenth of a second earlier. The blood that left the heart with it is still in the aorta. What has arrived is a wave: a rise of pressure that widens one piece of artery after the other, and runs along the vessel about ten times faster than the blood itself flows at its fastest.

Doctors measure the speed of this wave to judge how stiff the arteries are. Models use it to predict how the pressure in the arm differs from the pressure at the heart. A model with a single pressure for all arteries can do neither, because in it the wave speed is assumed to be infinite [Epstein et al. 2015, ¶4]. A *one-dimensional model* can. It follows the blood only along the vessels and needs three quantities at each position: the area of the cross-section, the flow, and the pressure. This is the step of the ladder in Lecture 1 §5 that lies between a lumped model and a full calculation in space.

**Running example.** The made-up adult of Lecture 1 returns. The values below are round numbers from different groups of people and describe no one in particular.

| Quantity                                                       | Value                                          | Where it comes from            |
|:---------------------------------------------------------------|:-----------------------------------------------|:-------------------------------|
| Width and length of the aorta                                  | 32 mm and 60 cm                                | Lecture 1                      |
| Highest velocity in the aorta, averaged over the cross-section | 0.46 m/s                                       | Lecture 1                      |
| Ejection by the heart                                          | half a sine wave of 0.30 s                     | Lecture 3                      |
| Pressure in the aorta                                          | 111 mmHg at the highest, 70 mmHg at the lowest | Lecture 3                      |
| Speed of the pulse                                             | 5 m/s                                          | a round value, discussed in §3 |
| Density of the blood                                           | 1,060 kg/m³                                    | Lecture 1                      |

**Outline.** §1 averages the flow over thin slices of the artery, which leaves two equations. §2 adds the law of the wall, a rule for how much an artery widens under pressure. §3 derives the speed of the pulse, describes its measurement in a clinic, and asks what a fast pulse means. §4 follows the wave to a place where the artery divides and sends part of it back. §5 separates a measured rise of pressure into an arriving and a returning wave, by hand. §6 turns to veins, which can collapse. §7 collects how well such models agree with other models and with people.

**To remember.** The pulse is a wave in the pressure and the wall. When it arrives says nothing about when the blood arrives.

## Background

**In short.** A wave carries a change from place to place without carrying the material along. In an artery, the change is a rise of pressure. What the wall carries is the difference between the pressure inside and outside. Three words are needed for the wall: stiffness, slope, and transmural pressure.

**A wave.** Push the first of a row of people who stand shoulder to shoulder. The push runs through the row, although each person moves only a little. A wave has a speed $c$, the speed of the push, which differs from the speed of the people. In an artery the push is the pressure from the heart. The *pulse wave speed* is about 4 to 15 m/s [Epstein et al. 2015, Remark 1].

**Long waves.** One beat of our adult lasts 0.83 s. In this time a wave at 5 m/s travels 4.2 m, more than twice the height of a person. The aorta therefore never contains the whole wave of one beat. Within a short piece of 5 cm the pressure is nearly the same at each moment, whereas between the two ends of the aorta it can differ considerably (see Lecture 1 §5). An arriving wave and a returning wave overlap during a large part of the beat.

**Pressure across the wall.** The wall carries the difference between the pressure inside and the pressure of the tissue outside. It is called the *transmural pressure*. For most arteries the pressure outside is small, and the two are nearly the same. For veins the difference matters (§6).

**Slope.** Several statements of this lecture concern a slope: how many mmHg more are needed for a little more area. A curve can be high and flat, or low and steep. The background module M2 §1 to §5 explains how equations in space and time are solved in steps of space and time, and M5 §13 gives a short form of the subject of this lecture.

**To remember.** Keep three speeds apart: that of the wave, that of the blood, and that at which the wall moves outwards. Only the first is the pulse wave speed.

## 1. Averages over a slice

**In short.** Cut the artery into thin slices. Blood that enters a slice and does not leave it widens the slice. Blood in a slice is accelerated by a higher pressure behind it and slowed by friction at the wall. These two statements give two equations for three quantities, so one rule is still missing. The friction cannot be calculated from averages. It is assumed, and so is the wall shear stress that such a model reports.

### What enters and does not leave

A one-dimensional model knows three values at each position $z$ along the vessel and each time $t$: the area $A$ of the cross-section, the flow $Q$, and the pressure $p$. The mean velocity is $U = Q/A$. Where in the cross-section the blood runs fast or slowly, the model does not know.

Take a piece of artery that is 10 cm long. At one moment 100 mL/s enter and 90 mL/s leave. The difference must find room, so the area grows by 1 cm² per second. After a tenth of a second our aorta is 1.2% wider in area. For a very thin slice this becomes the first equation, the balance of volume:

> **Calculation.** A slice that fills: Volume stored per second: 100 − 90 = 10 mL, or 10 cm³; Spread over a length of 10 cm: the area grows by 1 cm² per second; In 0.1 s by 0.1 cm², which is 1.2% of the 8.0 cm² of our aorta

$$
\frac{\partial A}{\partial t} + \frac{\partial Q}{\partial z} = 0 .
$$

The first term is the rate at which the area grows. The second is the change of the flow along the vessel. The equation contains no assumption about the wall. It says only that blood is neither made nor lost.

### What sets the blood in motion

The second equation is Newton’s law for the blood in a slice:

$$
\frac{\partial Q}{\partial t} + \frac{\partial}{\partial z}\!\left(\alpha\,\frac{Q^2}{A}\right) + \frac{A}{\rho}\,\frac{\partial p}{\partial z} = -K_R\,U .
$$

From left to right, the terms describe the change of the flow in time, the momentum carried along by the blood itself, the difference of the pressure between the two ends of the slice, and the friction at the wall. Here $\rho$ is the density. The numbers $\alpha$ and $K_R$ come from the shape of the velocity across the vessel.

In numbers for our aorta: when the valve opens, the blood gains speed at 4.8 m/s². To push 10 cm of blood in this way, the pressure behind it has to be about 3.8 mmHg higher than in front of it. The friction at the peak of the flow needs only 0.04 mmHg over the same 10 cm if the profile is a parabola, and 0.1 mmHg with the blunt profile below.

> **Calculation.** Pressure for 10 cm of our aorta: Speed 0.46 × sin(π × t ÷ 0.30 s), so at the start it grows by 0.46 × π ÷ 0.30 = 4.82 m/s²; Acceleration: 1060 × 4.82 × 0.10 = 511 Pa = 3.8 mmHg; Friction, parabola: 8 × 0.0035 × 0.46 × 0.10 ÷ 0.016² = 5 Pa = 0.04 mmHg; Blunt profile: 2.75 × 0.04 = 0.1 mmHg

Several assumptions stand behind this form. The vessel is nearly straight and round. The pressure is the same across the whole cross-section [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’], which is a good approximation as long as the wave is much longer than the vessel is wide. Moreover, the vessel has a fixed length and is held along its axis [Alastruey et al. 2023, 2.1.1. Formulation], so its wall moves only outwards and inwards. A bend, a sac, or the jet behind a narrowing breaks these assumptions. The pressure lost there has to be added by a formula from another source (see Lecture 5).

### Friction is an assumption

Blood sticks to the wall, so the friction depends on how steeply the velocity rises from the wall towards the middle. The average velocity does not contain this information. The modeller therefore chooses a shape. A parabola is right for a slow, steady flow in a long tube. In large arteries the swinging part of the flow is blunter, in the aorta almost a plug (see Lecture 1 §2), while the mean flow tends towards the parabola, which it does not reach in the aorta (see Lecture 2 §4). One fixed shape has to serve for both. For the same mean velocity, a common blunt profile gives 2.75 times the friction of the parabola.

> **Calculation.** Friction of the blunt profile: Friction grows with exponent + 2: 9 + 2 = 11 for the blunt profile, 2 + 2 = 4 for the parabola; 11 ÷ 4 = 2.75

| Shape of the velocity | Speed in the middle ÷ mean speed | $\alpha$ | Friction, parabola = 1 |
|:----------------------|:---------------------------------|:--------|:-----------------------|
| Parabola              | 2                                | 1.33    | 1                      |
| Blunt, exponent 9     | 1.22                             | 1.10    | 2.75                   |

Two assumed profiles with the same mean velocity (ours, from the formula in the box below).

For the pressure pulse in the largest arteries the choice matters little. A thesis reports a numerical study with a profile that follows the changes of the beat. In comparison with it, a fixed profile had small effects on the waves of pressure and flow, but larger ones on the wall shear stress [Mercuri 2019, thesis, Section 3.2 The governing equations of the 1D nonlinear model]. The second half has a simple reason. In these models the wall shear stress follows from the profile that somebody has prescribed [Čanić et al. 2006, MODELING VISCOELASTIC BEHAVIOR OF ARTERIAL WALLS AND THEIR INTERACTION WITH PULSATILE BLO…]. With the blunt profile it is 2.75 times as large as with the parabola, for the same flow in the same artery (ours).

A family of velocity profiles

This box gives the formula behind the two numbers and says how good the usual choice is.

**The formula.** With the exponent $\zeta$, the distance $r$ from the axis, and the radius $r_w$ of the vessel,

$$
u(r) = U\,\frac{\zeta+2}{\zeta}\left[1 - \left(\frac{r}{r_w}\right)^{\zeta}\right], \qquad \alpha = \frac{\zeta+2}{\zeta+1}, \qquad K_R = 2(\zeta+2)\,\pi\,\nu ,
$$

where $\nu = \mu/\rho$ is the viscosity divided by the density. The exponent 2 is the parabola with $K_R = 8\pi\nu$, and the exponent 9 the blunt profile with $K_R = 22\pi\nu$.

**The usual pair.** The momentum coefficient $\alpha$ is set to 1 in most cases, while the exponent of the friction varies [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’]. One paper calls such a pair inconsistent, but useful, because the equations become simpler and the friction stays finite [Acosta et al. 2014, Section 1 Introduction].

**The exponent 9.** A review says that it agrees well with experiments [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’]. We could not read the experiment. In a study of 37 silicone vessels, all input values were measured directly except the shape of the velocity profile [Alastruey et al. 2011, Introduction].

**Friction that depends on the frequency.** In reality the fast parts of a beat have more friction than a parabola gives them, and it comes earlier than the flow (see Lecture 2 §3). In large arteries this friction can be much stronger than that of the parabola [Du et al. 2015, One-dimensional model of blood flow in arteries]. Some models calculate it for each harmonic from the exact solution of Lecture 2 (§2).

**To remember.** When you read a one-dimensional study, look for two numbers: the exponent of the friction and the momentum coefficient. If they belong to different profiles, this is usual and not an error, but it should be stated.

**To remember.** A one-dimensional model calculates pressure and flow. Its wall shear stress is the assumed profile, written in another form. If the wall shear stress is the question, use a model that calculates the velocity across the vessel.

## 2. The law of the wall

**In short.** The missing rule says how much the artery widens when the pressure rises. It is called a tube law and stands for the whole wall. Several formulas are in use. For small changes they agree. For a radius 10% larger, as in our aorta during one beat, the two laws compared here differ by 6 mmHg out of 40 to 46 in our calculation. Real walls also answer with a delay, which flattens the pulse.

### From pressure to area

The two equations of §1 contain three unknowns, so one more equation is needed [Kim and Tithof 2025, Section 3.2 Constitutive equation]. The *tube law* supplies it. It connects the pressure inside a vessel with its area at the same position and the same moment.

How much does our aorta widen in a beat? Its pressure swings between 70 and 111 mmHg. With the speed of 5 m/s and the simplest law below, its radius grows by about 10% and its area by about a fifth. This is no longer a small change.

> **Calculation.** Widening of our aorta during a beat: Density × speed²: 1060 × 5² = 26,500 Pa = 199 mmHg; Pulse pressure: 111 − 70 = 41 mmHg; Linear wall: 41 ÷ (2 × 199) = 0.10, so the radius grows by about 10%; Area: 1.10² = 1.21, about a fifth more

Published values for the ascending aorta, the first part of the vessel, point to a similar size. A survey lists 29.0 to 37.7 per MPa [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’] as its relative stretch per pressure. It describes the quantity as the change of volume that the wall allows under the pulse pressure [Williamson et al. 2024, Compliant Phantoms In-Vitro], so we read it as a change of area. A pulse pressure of 40 mmHg then widens the diameter by 7 to 10%. In a one-dimensional calculation for a network of 37 silicone vessels, the ascending aorta changed its diameter by less than 6.5% [Alastruey et al. 2011, Discussion]. The authors did not measure the diameter, so this value was not tested.

> **Calculation.** Widening read from the survey: 40 mmHg = 5,333 Pa = 0.00533 MPa; Area: 29.0 × 0.00533 = 15%, and 37.7 × 0.00533 = 20%; Diameter: √1.15 = 1.07, and √1.20 = 1.10

### Two laws

Let $a = A/A_0$ be the area divided by the area at a reference pressure, and $c_0$ the wave speed at this area. §3 explains why the stiffness can be given as a speed. The two laws are

$$
p - p_0 = 2\,\rho c_0^2\,\left(\sqrt a - 1\right) \quad\text{(linear wall)}, \qquad p - p_0 = \tfrac12\,\rho c_0^2\,\left(a^2 - 1\right)\quad\text{(quadratic)},
$$

where $p_0$ is the pressure at the reference area. In the first, the pressure grows in proportion to the radius. In the second it grows faster. The first is a common choice, used for example in a recent review [Kim and Tithof 2025, Section 3.2 Constitutive equation].

For 1% more area both laws ask for 2 mmHg. For a radius 10% larger they ask for 40 and 46 mmHg. The local wave speed differs even more, 5.2 against 6.1 m/s. Real arteries behave more like the second law, because the collagen fibres in their wall straighten and then carry the load. At high pressure these fibres are stretched and hinder a further widening [Blood flow lecture notes, Warsaw 2005, 1.3. Pressure and Flow in the Cardiovascular System].

> **Calculation.** Two laws at a radius 10% larger: Relative area: 1.1² = 1.21; Linear wall: 2 × 199 × (1.1 − 1) = 40 mmHg; Quadratic law: 0.5 × 199 × (1.21² − 1) = 46 mmHg

**Figure 1.** **Two laws that agree at first and then part.** First panel: pressure above the pressure at the reference area. Second panel: local speed of the pulse. For a radius 10% larger the linear wall gives 40 mmHg and 5.2 m/s, the quadratic law 46 mmHg and 6.1 m/s. *Try:* move the radius to 2%, where the curves can hardly be told apart, then to 15%. The button adds the two laws of the box below, in which the pulse becomes slower. *Simplified:* all laws have 5 m/s at the reference area, and none is fitted to an artery. Our calculation.

A law has to be fitted to vessels before it describes one. In a study that we know only from its abstract, tube laws were fitted to measurements on vessels of sheep and humans outside the body [Colombo et al. 2024 (abstract), ¶4], and they described the measured curves of pressure and area accurately.

### A wall that answers late

So far the area follows the pressure at once. A real wall is also a little viscous: it resists being stretched quickly. While the pressure rises, the area lags behind, and part of the energy of the pulse becomes heat. The fast parts of the pulse lose most, so the wave becomes smoother on its way.

In the study of 37 silicone vessels, the calculated pressure and flow were compared with measurements on the same network. A viscous wall in place of a purely elastic one lowered the average error of the flow from 15.7 to 10.8%, and that of the pressure from 3.0 to 2.5% [Alastruey et al. 2011, Results]. The effect was strongest from the fifth harmonic upwards [Alastruey et al. 2011, Discussion], that is, on the fast details. Silicone is much less viscous than an artery. The authors measured 3.0 kPa·s [Alastruey et al. 2011, Numerical parameters from in vitro data] on it and call 24 kPa·s more realistic, after data on the carotid and femoral arteries of men with normal blood pressure [Alastruey et al. 2011, Discussion].

Friction in the blood damps the pulse as well, and in small vessels it takes over. There the wave equation turns into an equation in which pressure only spreads and fades [Blood flow lecture notes, Warsaw 2005, 3.4. Wave Propagation]. A numerical method can flatten a pulse in the same way without any physical cause (see Lecture 10 §5).

Two more laws, and two meanings of β

This box completes the list of laws, shows how their stiffness is written in papers, and gives the term for the viscous wall.

**Two more laws.** A paper on a network model, which itself uses the quadratic law, mentions a law with the inverse root of the area [Du et al. 2015, One-dimensional model of blood flow in arteries] from earlier works. The ring of soft rubber from Lecture 1 §4 gives the last row.

| Law          | $(p - p_0)/(\rho c_0^2)$ | Local speed ÷ $c_0$ | At $a = 1.21$          |
|:-------------|:--------|:----------------------|:--------------------|
| Linear wall  | $2(\sqrt a - 1)$ | $a^{1/4}$               | 39.8 mmHg, 5.24 m/s |
| Quadratic    | $\tfrac12(a^2 - 1)$ | $a$               | 46.1 mmHg, 6.05 m/s |
| Inverse root | $2(1 - 1/\sqrt a)$ | $a^{-1/4}$               | 36.1 mmHg, 4.77 m/s |
| Rubber ring  | $\tfrac12(1 - a^{-2})$ | $a^{-1}$               | 31.5 mmHg, 4.13 m/s |

Four laws with the same speed at the reference area (ours). The highest pressure is 46% above the lowest.

In the last two, the vessel becomes softer as it widens, and the pulse slows down. This is the wrong direction for an artery at high pressure.

**Two meanings of β.** The linear wall is usually written with a stiffness parameter. For a thin wall in a vessel of fixed length, with the elastic modulus $E$, the thickness $h$, and Poisson’s ratio $\nu_P$ (0.5 for a material that keeps its volume),

$$
p - p_0 = \frac{\beta}{A_0}\left(\sqrt A - \sqrt{A_0}\right), \qquad \beta = \frac{\sqrt\pi\,E\,h}{1-\nu_P^2}, \qquad c_0^2 = \frac{\beta}{2\rho\sqrt{A_0}} .
$$

Other papers write $\beta$ for the whole factor $\beta/A_0$. Call it $\beta'$. Then $\beta'\sqrt{A_0} = 2\rho c_0^2$. The first has the unit Pa·m, the second Pa/m. For an artery of 1 cm² they differ by a factor of 10,000. The speed $c_0$ avoids the confusion.

**Reference area.** Some models take the area at the lowest pressure of the beat [Epstein et al. 2015, One-Dimensional Formulation], others the area of an unloaded vessel. The stiffness must belong to the same state as the area.

**The viscous term.** For a wall with an elastic and a viscous part side by side, the linear law gains the term

$$
\frac{\Gamma}{A_0\sqrt A}\,\frac{\partial A}{\partial t}, \qquad \Gamma = \tfrac23\sqrt\pi\,\varphi\,h \quad (\nu_P = 0.5),
$$

with the viscosity $\varphi$ of the wall in Pa·s.

**To remember.** Before you copy a stiffness from a paper, calculate the wave speed that it gives. If the result for an artery lies far outside 4 to 15 m/s, the unit, the reference area, or the definition is probably wrong.

**To remember.** If the radius changes by more than a few per cent during a beat, calculate with two tube laws. The difference between the results shows how much, at the least, depends on a formula that nobody has measured for this artery.

## 3. The speed of the pulse

**In short.** The pulse travels because the wall stretches and springs back while the blood has inertia. Its speed follows from the slope of the curve of pressure against area. A stiffer or thicker wall makes it faster, a wider vessel slower. The same artery also becomes faster when the pressure rises. A fast pulse therefore does not prove that the wall itself has changed. In studies of groups, a faster pulse goes together with more heart attacks and strokes. This does not show that slowing the pulse would prevent them.

### Slope, not level

Imagine the pressure rising at one end of an artery. The blood there pushes outwards, and the wall stretches. The stretched wall presses on the blood, and the blood is pushed into the next piece, where the same thing happens. If the wall yields easily, much blood has to be moved to build up a little pressure, and the wave is slow. If the wall is stiff, a little blood is enough, and the wave is fast.

For small changes, the two equations of §1 and the law of the wall combine into a wave equation with the speed

$$
c^2 = \frac{A}{\rho}\,\frac{\mathrm dp}{\mathrm dA} .
$$

This is the *Bramwell–Hill* relation. The factor $\mathrm dp/\mathrm dA$ is the slope of the curve of pressure against area. In words: divide the additional pressure by the relative growth of the area and by the density, then take the square root. With 5 m/s, 1% more area costs 2 mmHg. With 10 m/s it costs 8 mmHg, because the speed enters as a square.

The pressure itself does not appear. Two people can have the same blood pressure and very different wave speeds, and the reverse is also possible. The speed is a statement about the next mmHg.

### “A fast pulse means a stiff wall”

This sentence is a useful first thought, and it is incomplete. For a thin wall of thickness $h$ in a vessel of radius $r_0$ that keeps its length (§1), and a material that keeps its volume and has the elastic modulus $E$, the stress needed per relative stretch, the relation becomes the *Moens–Korteweg* formula:

$$
c_0 = \sqrt{\frac{2\,E\,h}{3\,\rho\,r_0}} .
$$

The speed grows with the stiffness of the material and with the thickness of the wall, and falls with the radius [Alastruey et al. 2023, 3.2.3. Pulse-wave velocity]. Twice the stiffness turns 5 into 7.1 m/s. Twice the thickness, or half the radius with the same wall, does exactly the same. The speed alone cannot tell the three apart.

> **Calculation.** Wave speed with twice the stiffness: 5 × √2 = 7.1 m/s

A fourth influence is the pressure at the time of the measurement. The higher it is, the faster the pulse in the same wall [Park et al. 2022, Methodologic Aspects]. The wall has been stretched to a steeper part of its curve. With the quadratic law of §2, a radius 10% larger raises the speed from 5 to 6 m/s without any change of the material. Correspondingly, drugs that lower the blood pressure lower the wave speed within weeks, before the wall itself has become less stiff [Park et al. 2022, Methodology Perspectives].

> **Calculation.** Wave speed of the same wall at a higher pressure: Quadratic law: the speed grows in proportion to the area; Radius 10% larger: 5 × 1.21 = 6.05 m/s

**To remember.** Read a wave speed together with the blood pressure at which it was measured. Only at the same pressure, thickness, and width does a faster pulse mean a stiffer material.

### The pressure that a wave carries

As long as a wave runs in one direction only, its pressure and its velocity rise together:

$$
\Delta p = \rho\,c\,\Delta U .
$$

The relation is called *water hammer*, after the blow in a water pipe when a tap is closed quickly. For our aorta, a velocity rising from 0 to 0.46 m/s goes with 18 mmHg. Lecture 3 §2 used the same relation in the form of the characteristic impedance $Z_c = \rho c/A$, which connects pressure with flow instead of velocity. For a wave that runs back towards the heart, the sign changes: where it raises the pressure, it slows the blood. The separation in §5 rests on this difference.

> **Calculation.** Pressure of the wave at the beginning of our aorta: 1060 × 5 × 0.46 = 2,438 Pa; = 18 mmHg

### How the speed is measured

The usual measurement in a clinic takes the pulse at two places, one after the other or together. One sensor lies on the carotid artery at the neck, the other on the femoral artery at the groin. The *foot* of the wave, where the pressure begins to rise, is found in both curves. The speed is the distance on the body surface divided by the delay between the two feet [Park et al. 2022, Carotid-Femoral Pulse Wave Velocity, ‘Concept and Principles’]. It is called the carotid–femoral pulse wave velocity.

For a distance of 0.50 m and a delay of 0.100 s, the result is 5.0 m/s. A distance that is 5 cm too long gives 5.5 m/s, a delay that is 10 ms too short 5.6 m/s. The faster the pulse, the more the delay matters. At a true speed of 10 m/s, the same 10 ms turn the result into 12.5 m/s. The path should therefore be long: the longer it is, the smaller the relative error of the delay [Park et al. 2022, Methodologic Aspects].

> **Calculation.** Speed from distance and delay: 0.50 m ÷ 0.100 s = 5.0 m/s; Distance 5 cm too long: 0.55 ÷ 0.100 = 5.5 m/s; Delay 10 ms too short: 0.50 ÷ 0.090 = 5.6 m/s

> **Calculation.** The same error of 10 ms with a fast pulse: True speed 10 m/s: the delay is 0.50 ÷ 10 = 0.050 s; Measured: 0.50 ÷ 0.040 = 12.5 m/s

Distance and delay are both rough estimates, since the pulse does not run from the neck to the groin [Park et al. 2022, Carotid-Femoral Pulse Wave Velocity, ‘Concept and Principles’]. It leaves the heart and runs up to the neck and down to the groin at the same time. The delay therefore belongs to the difference between these two paths, and the full distance from neck to groin makes the speed too high. The method is regarded as the standard for the stiffness of the aorta, although it leaves out the first part, the ascending aorta [Park et al. 2022, Carotid-Femoral Pulse Wave Velocity, ‘Clinical Evidence’]. It gives one average over arteries of different stiffness, a *regional* speed. The formulas above hold for one place, a *local* speed. Because the foot is used, the speed measured in the clinic also belongs to the lowest pressure of the beat. It does not show how steep the curve of the wall is at the highest pressure, where the two laws of §2 differ. In calculations with one-dimensional models, where the truth is known, this measurement was a good indicator of the stiffness of the aorta, while strong reflections made estimates of the speed worse [Alastruey et al. 2023, 3.2.3. Pulse-wave velocity].

### What the speed predicts

The aorta becomes stiffer with age. In a comparison of 521 healthy men and women, known to us from the abstract, age was the strongest correlate of a faster pulse, followed by others such as the mean blood pressure and the heart rate [Mitchell et al. 2004 (abstract), ¶4].

An expert group from Asia summarises what a fast pulse means for the future of a person. It quotes a study in which one standard deviation more of the carotid–femoral speed goes with a 30% higher risk of heart attacks, strokes, and similar events, after correction for the usual risk factors [Park et al. 2022, Brachial-Ankle Pulse Wave Velocity, ‘Table 1’], and the association remains after correction for the blood pressure [Park et al. 2022, CV Risk Stratification for Medical Use]. These are observations of groups. They say that people with a fast pulse fall ill more often. They do not say that the stiffness is the cause, and they do not say what happens if the speed is lowered. According to the same group, it is still open whether a treatment guided by the wave speed brings a benefit [Park et al. 2022, Abstract] beyond the present care, and large randomised studies are still needed.

**To remember.** A quantity can predict a disease without causing it. Two things that both become more frequent with age go together in a population, although neither causes the other. Whether a change of the wave speed helps a patient can be shown only by a trial in which the speed is changed and the events are counted. If the treatment also lowers the blood pressure, even such a trial does not show which of the two changes helped.

### Where the 5 m/s come from

This series uses 5 m/s as a round value for the aorta. Behind it stands a speed of about 5 m/s measured between neck and groin at 20 years of age [Westerhof et al. 2020, Pulse Wave Velocity]. We know it only from another paper, in which this speed and the measured blood pressure do not fit together. Its model of the arterial tree gave 7 m/s. One explanation of the authors for the difference between 5 and 7 m/s is that the arteries of their model are too stiff [Westerhof et al. 2020, Pulse Wave Velocity].

When the authors halved the stiffness, so that the model also had about 5 m/s, the pressure in the aorta became 100/83 mmHg. They call this a very low pulse pressure that contradicts measurements [Westerhof et al. 2020, Pulse Wave Velocity] and ask for more studies of the stiffness in children who grow up [Westerhof et al. 2020, Pulse Wave Velocity].

> **Calculation.** Speed with half the stiffness: √0.5 = 0.71; 7 m/s × 0.71 = 5.0, about 5 m/s

Moreover, a distance measured on the body is too long and makes the aortic speed too high [Westerhof et al. 2020, Pulse Wave Velocity]. In the model this error is even larger than in the measurements [Westerhof et al. 2020, Pulse Wave Velocity], so the 7 m/s are not the true speed of its aorta either. For the 5 m/s the two doubts point in opposite directions: the blood pressure to a higher value, the distance to a lower one.

Published stiffness values support the size, but not the exact number. From three sets we calculate 5.0 to 5.7 m/s for the aorta and from four sets 5.8 to 8.2 m/s for the carotid artery (see the box). For an older person, 5 m/s would be too slow.

Wave speeds from published stiffness values

This box shows what the wave speed becomes with the numbers that different models use.

| Input                                                                            | Aorta          | Carotid artery                     |
|:---------------------------------------------------------------------------------|:---------------|:-----------------------------------|
| Survey of the stretch per pressure (ascending aorta, left common carotid artery) | 5.0 to 5.7 m/s | 7.0 to 7.5 m/s                     |
| Network model with β′ (box in §2) and area                                       | 5.3 m/s        | 5.8 m/s (right) and 6.2 m/s (left) |
| Formulas fitted to stiffness and thickness                                       | 5.2 m/s        | 8.2 m/s                            |
| Test case with one carotid artery                                                |                | 7.1 m/s                            |

Wave speeds calculated from published inputs with 1,060 kg/m³ and Poisson’s ratio 0.5 (ours).

The sources are the survey with 29.0 to 37.7 and 16.8 to 19.3 per MPa [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’], a network model with a β′ of 0.023 × 10⁸ Pa/m for the ascending aorta [Kim and Tithof 2025, Table 4], formulas fitted to measurements of other groups [Du et al. 2015, One-dimensional model of blood flow in arteries], and a test case with a wall of 0.30 mm [Kim and Tithof 2025, Table 2].

The equation that defines the quantity of the survey is missing in the text that we have. Its words speak of a change of volume, and only the reading as a change of area fits the wall thicknesses that it allows for its silicone models (ours). A stretch of the diameter would give speeds lower by a factor of 1.4. The survey takes the values from a textbook and does not say at which pressure and in how many people they were measured. The other models are not independent evidence either, because the stiffness in a model is often chosen so that the wave speed looks right.

**To remember.** Agreement between models is weak support for a number that the models may have copied from each other.

Paths of information, and why the front does not become vertical

This box follows the full equations without the restriction to small changes. It explains how many conditions a model needs at its ends.

**Two paths.** Without friction and with $\alpha = 1$, the equations can be written for an observer who runs along with the wave. For the linear wall, the quantity

$$
w_\pm = U \pm 4c
$$

stays constant for an observer who moves at $U + c$ or $U - c$. The two paths are called *characteristics* and the two quantities *Riemann invariants*. As long as the blood is slower than the wave, one path leads away from the heart and the other back. At each end of a vessel one of them arrives from inside, so exactly one condition has to be given at each end [Shi et al. 2011, Boundary conditions]. If a program is given pressure and flow at the same end, the two will contradict each other.

**The crest overtakes the foot.** At the crest of the pulse the blood flows faster and the vessel is wider, so the crest runs faster than the foot. The front becomes steeper on its way. In our adult the foot runs at 5 m/s and the crest at 5.6 m/s. The front would become vertical after 4.2 m with the linear wall and after 2.6 m with the quadratic law. The aorta has only 0.6 m. A real heart ejects more abruptly than our half sine wave, and the distance shrinks in the same proportion. Friction and the viscous wall act against the steepening. The equations as such produce such jumps, but they are not seen in healthy people [Čanić et al. 2006, MODELING VISCOELASTIC BEHAVIOR OF ARTERIAL WALLS AND THEIR INTERACTION WITH PULSATILE BLO…].

> **Calculation.** Distance after which the front of the pulse would be vertical: Foot 5 m/s, crest 5 + 1.25 × 0.46 = 5.6 m/s; Steepest rise of the half sine: π × 0.46 ÷ 0.30 = 4.8 m/s²; Linear wall: 5² ÷ (1.25 × 4.8) = 4.2 m; Quadratic law: 5² ÷ (2 × 4.8) = 2.6 m

**Limits.** With an elastic law the paths exist, with a viscous wall this method no longer applies [Acosta et al. 2014, Section 1 Introduction].

**To remember.** Count the conditions at the ends before you start a calculation: one at each end while the blood is slower than the wave. In §6 this count changes.

**To remember.** Use 5 m/s for estimates in a young adult and state the source of the value when a result depends on it. Every travel time and every separation of waves in this lecture changes with it.

## 4. Where an artery divides

**In short.** At a branching, part of the wave runs on and part turns back. What counts is how much flow the branches accept at the same pressure compared with the parent vessel. Narrow or stiff branches accept less and send a rise of pressure back as a rise. Wide or soft branches send it back as a fall. The returning share belongs to one place and is not the whole returning wave of a body. For the end of the human aorta we found only model values in the papers that we hold. In our calculation, one published set returns almost nothing, and another gives a small rise or a small fall, depending on how its table is read.

### What the branches accept

A wave of pressure $p$ carries a flow. From the water hammer relation it is $Q = Y\,p$ with

$$
Y = \frac{A}{\rho\,c} .
$$

$Y$ says how much flow a vessel accepts per unit of pressure. It is the inverse of the characteristic impedance. A wide, soft vessel accepts much, and a narrow, stiff one little.

At the branching two things must hold. The flow that arrives equals the flow that leaves, and the pressure is the same on all sides. If the branches together accept less than the parent delivers, blood is held back in front of them, and the pressure rises. This additional pressure runs back as a wave. The returning share is the *reflection coefficient* $\mathcal R$, with $Y_0$ for the parent and $Y_1$ and $Y_2$ for the branches:

$$
\mathcal R = \frac{Y_0 - (Y_1 + Y_2)}{Y_0 + (Y_1 + Y_2)} .
$$

A closed end accepts nothing: $\mathcal R = 1$, and the wave returns completely. Branches that accept exactly as much as the parent send nothing back.

We give our aorta an end. It has narrowed to a radius of 8.0 mm and divides into two arteries with a radius of 5.2 mm and stiffer walls. The wave runs at 6.27 m/s before and at 8.23 m/s behind the branching. These numbers are chosen, not measured. The branches accept only 64% as much flow as the parent, and 22% of the pressure returns. Had the branches the same wave speed as the parent, only 8% would return. The difference in wave speed matters here more than the difference in area. The speed is higher for two reasons: the material is stiffer, and the branches are narrower (§3).

> **Calculation.** Returning share at our branching: Area of both branches ÷ area of the parent: 2 × 5.2² ÷ 8.0² = 0.845; Speeds: 8.23 ÷ 6.27 = 1.313; The branches accept 0.845 ÷ 1.313 = 0.644 of the flow that the parent accepts at the same pressure; (1 − 0.644) ÷ (1 + 0.644) = 0.217, about 0.22

In front of the branching, the arriving and the returning rise add up. The pressure there swings more than it would in an endless vessel. This is one reason why the pulse pressure increases locally along the large arteries [Shi et al. 2011, Models of the systemic vasculature]. A model with one pressure cannot show it.

**Figure 2.** **A rise that returns as a rise or as a fall.** The dotted curve is the arriving wave with height 1. After it has met the branching, one part runs back (magenta) and one part runs on into each branch (teal). In our example 22% return. *Try:* choose the wide branches, where the returning wave becomes negative. Then raise the speed in the branches until nothing returns. *Simplified:* small waves, no friction, and no second reflection further out. Our calculation.

### When it returns

With 5 m/s along the whole aorta, the way from the heart to its end and back takes 0.24 s. If the speed rose evenly to the value chosen above for the end of the aorta, it would be 0.21 s (ours). These are times of the foot. Our heart ejects for 0.30 s, so the beginning of the returning rise arrives while the valve is still open, late in systole. Its crest leaves the heart with the highest flow at 0.15 s and is back at 0.39 s, after the valve has closed. In an aorta with 10 m/s the foot would return after 0.12 s and the crest at 0.27 s, so the heart would have to pump against most of the rise. In addition, the arriving wave itself would be twice as high for the same flow, 37 in place of 18 mmHg, because $\rho c U$ grows with the speed (ours).

> **Calculation.** Time until the returning wave reaches the heart: There and back: 2 × 0.60 m ÷ 5 m/s = 0.24 s; At 10 m/s: 0.12 s

This picture of one reflecting site is taught widely, and it is too simple. If it were right, the returning wave would arrive clearly earlier in old age, when the pulse is faster. The usual sign of its arrival is a bend in the pressure curve. In curves in which the bend comes before the highest pressure, its time hardly changes with age [Alastruey et al. 2023, 3.3.2. Indices of vascular age]. A review calls the idea of a few separate sites probably an oversimplification [Alastruey et al. 2023, 3.3.2. Indices of vascular age] and adds that detailed analyses with models speak against equating the bend with the return of the wave. Each branching, each gradual narrowing, and the many small vessels at the ends send back a part. The returning wave is their sum, and the sum can be large. In the model with three elements of Lecture 3 §2, which has no branching, the outlet returns 63% of the first harmonic, the slowest sine wave of the beat (ours). This model has no distances, so it cannot say from which places in a body the returning wave comes.

Four sets of numbers for the end of the aorta

This box repeats the calculation with published model values and shows how much the result depends on them.

| Inputs                                   | Speeds in parent and branches (m/s) | Area of both branches ÷ parent | $\mathcal R$ |
|:-----------------------------------------|:------------------------------------|:-------------------------------|:--------|
| Our example                              | 6.3 and 8.2                         | 0.85                           | +0.22   |
| Network model                            | 5.1 and 5.7                         | 1.11                           | +0.003  |
| Test case, printed numbers read as radii | 6.1 and 7.3                         | 0.97                           | +0.10   |
| The same, read as areas                  | 7.9 and 8.5                         | 1.40                           | −0.13   |

Returning share for four sets of model inputs (ours).

The network model [Kim and Tithof 2025, Table 4] and the test case [Kim and Tithof 2025, Table 3] stand in the same review, which copied both from earlier work. In the test case, two numbers are printed as areas in cm². As radii in cm they would fit better to the wall thickness and to a resistance printed in the same table. We cannot decide the question without the original paper. Nothing else differs between the last two rows, and the returning wave changes its sign.

**Static or total pressure.** We used the same pressure $p$ on both sides. Many nonlinear models use the total pressure $p + \tfrac12\rho U^2$ [Kim and Tithof 2025, Section 7 Conjunctions] instead. For a wave with 0.5 m/s in our example this changes $\mathcal R$ by only 0.005 (ours). Neither choice describes the loss behind a sharp branch. A paper names pressure losses at branches [Pegolotti et al. 2023, Section 1 Introduction] as one reason why simple models sometimes fail.

**Time in the network model.** There the aorta is 44 cm long, and the wave needs 0.18 s there and back (ours).

**To remember.** A returning share without the areas and speeds behind it cannot be compared with another one.

**To remember.** To find out what a branching does, compare area divided by wave speed on both sides. A change of the width alone or of the stiffness alone gives half of the answer.

## 5. Separating two waves

**In short.** A sensor in an artery records arriving and returning waves added together. If the velocity of the blood is measured at the same place, the two can be separated, because a returning rise of pressure slows the blood. The separation needs the wave speed. In our calculation by hand, 6 in place of 5 m/s makes the returning wave a fifth smaller. A small returning wave can disappear in this way, or one can appear that does not exist.

### Pressure and velocity together

A pressure curve alone does not show from which side a rise came. The velocity gives the missing information. In a wave from the heart, pressure and velocity change in the same direction: both rise or both fall. In a returning wave they change in opposite directions. Let $p$ and $U$ be the changes since the beginning of the beat, both at the same moment, with $U$ as the average over the cross-section. The arriving, or forward, part $p_f$ and the returning, or backward, part $p_b$ are

$$
p_f = \tfrac12\left(p + \rho c\,U\right), \qquad p_b = \tfrac12\left(p - \rho c\,U\right) .
$$

The two add up to the measured pressure, whatever value $c$ has. If the measured pressure is exactly $\rho c U$, the returning waves add up to zero.

The formulas assume small changes, no friction, and a wave speed that stays constant during the beat. In a real artery the speed rises with the pressure (§3). The formulas also need care after the valve has closed. The velocity near the heart is then close to zero, and they give half of the remaining pressure to each direction. This is the pressure of arteries that empty slowly, and not a pulse that has just returned from one place.

### One rise of pressure, by hand

**Calculation by hand.** At one place in the aorta the pressure rises by 40 mmHg while the velocity rises by 0.5 m/s. The wave speed there is 5 m/s. A wave from the heart alone would have brought 19.9 mmHg with this velocity. The measured rise is larger, so a returning wave must have added pressure and slowed the blood. The two formulas give 29.9 mmHg for the forward part and 10.1 mmHg for the returning part.

> **Calculation.** Separation with the right speed of 5 m/s: 1060 × 5 × 0.5 = 2,650 Pa = 19.9 mmHg; Forward: (40 + 19.9) ÷ 2 = 29.9 mmHg; Returning: (40 − 19.9) ÷ 2 = 10.1 mmHg

Now suppose that the wave speed is not known and is assumed to be 6 m/s. The measured curves are the same. The result is 31.9 mmHg forward and 8.1 mmHg returning. The returning wave is a fifth smaller, although nothing in the artery has changed.

> **Calculation.** The same rise with an assumed speed of 6 m/s: 1060 × 6 × 0.5 = 3,180 Pa = 23.9 mmHg; Forward: (40 + 23.9) ÷ 2 = 31.9 mmHg; Returning: (40 − 23.9) ÷ 2 = 8.1 mmHg; 8.1 ÷ 10.1 = 0.80, a fifth less

The calculation also assumes that the speed stays at 5 m/s while the pressure rises. If pressure and velocity rise in step and the wall follows the quadratic law of §2, the returning part is 9.1 and not 10.1 mmHg, although the speed at the beginning is right (ours).

The returning part suffers more than the forward part, because it is the small difference of two large numbers. In general, a speed that is too high by the fraction $e$ gives

$$
p_b' = \left(1 + \tfrac e2\right)p_b - \tfrac e2\,p_f .
$$

With a speed 20% too high, a tenth of the forward wave is subtracted. A true returning wave of 10% almost vanishes: 1% of the forward wave is left. With a speed 20% too low, the same wave appears almost twice as large. And before anything has returned, the wrong speed already produces a returning wave: a false fall if the speed is too high, a false rise if it is too low.

> **Calculation.** A small returning wave and a speed 20% too high: True returning wave: 0.10 of the forward wave; Calculated: 1.1 × 0.10 − 0.1 = 0.01 of the forward wave

**Figure 3.** **A wrong speed changes the returning wave.** Above: a calculated record at 20 cm from a branching that returns 22%, with its true forward and returning parts. Below: the returning wave found with an assumed speed (solid) and the true one (dashed). With 6 m/s it begins with a fall of 1.3 mmHg that does not exist and that hides the beginning of the true rise. *Try:* set the assumed speed to 5 m/s, where both curves agree, and then to 4 m/s, where a false rise takes the place of the fall. *Simplified:* one pulse, one branching, no friction, no noise. The true speed is 5 m/s. Our calculation.

Three further points belong to the measurement. The velocity enters only through the product $\rho c U$, so an error of the velocity acts exactly like the same error of the speed. A sensor in the middle of the vessel reads 1.22 times the average if the profile is the blunt one of §1. This has the same effect as a speed 22% too high. Pressure and velocity have to be aligned in time [Alastruey et al. 2023, 3.2.2. Wave intensity analysis], because a shift between them creates waves that are not there. The review says this of the wave intensity (box below), and it holds for the separation too. If the pressure in the record of the figure is read 10 ms late, a false fall of up to 1.0 mmHg appears even with the right speed (ours). Finally, the separation gives the direction of a wave, not the place from which it returned [Alastruey et al. 2023, 3.2.1. Forward- and backward-traveling waveforms].

The height of the returning wave has also been studied in groups of people. A review calls it an independent predictor [Alastruey et al. 2023, 3.2.1. Forward- and backward-traveling waveforms] of heart attacks and similar events. Independent means that the link remained when other known risks were taken into account. The review does not say at this place which risks and which groups these were. As for the wave speed in §3, this is an association.

Wave intensity, and a wave speed from the same record

This box describes a common way to show waves and a method that avoids a second place of measurement.

**Wave intensity.** Take the changes of pressure and velocity over a short time and multiply them:

$$
\mathrm dI = \mathrm dp\;\mathrm dU .
$$

The product is the *wave intensity*. A positive value means that the forward waves are stronger at this moment, a negative value that the returning ones are [Broyd et al. 2017, 2.2. Wave intensity analysis: mathematical derivation]. The product needs no wave speed [Broyd et al. 2017, 2.2. Wave intensity analysis: mathematical derivation] and is therefore safer than the separated parts. Its size depends on how often the signal was sampled [Broyd et al. 2017, 2.2. Wave intensity analysis: mathematical derivation]. With half the time step each value falls to a quarter (ours). Published values can be compared only if they are given with derivatives in time or with the time step.

Such products stress the fast parts of a signal. In calculations with one-dimensional models they showed the main waves of systole, but missed the contribution of returning waves in diastole [Alastruey et al. 2023, 3.2.2. Wave intensity analysis].

**Speed from the same record.** The *sum of squares* estimates the speed from pressure and velocity at one place, $c = \frac{1}{\rho}\sqrt{\sum \mathrm dp^2/\sum \mathrm dU^2}$, summed over the whole beat [Broyd et al. 2017, 2.2. Wave intensity analysis: mathematical derivation]. It is exact if arriving and returning changes do not overlap. In the record of Figure 3 with a true 5 m/s, it gives 7.5 m/s at 5 cm from the branching and 4.2 m/s at 44 cm (ours).

**To remember.** A method that finds the speed from the same record as the waves is most wrong where the returning wave is strong, close to the branching.

**To remember.** Repeat every separation with a speed 20% higher and 20% lower. What disappears or changes its sign cannot be told apart from an error of the speed, even if it is real. What survives has passed one test only. Repeat it with a small shift in time between pressure and velocity, such as 10 ms, because a false wave from such a shift can survive all three speeds.

## 6. Veins

**In short.** The pressure in veins is low, and it can fall below the pressure of the surrounding tissue. The vein then becomes flat. A law for veins must contain this. For a common one we calculate that the wave is slowest when 72% of the neutral area is left: half as fast as in the neutral state. With a large flow the blood can then become as fast as the wave. Where this happens at an end of the model, the usual condition there no longer fits.

### A vessel that collapses

An artery is round because its pressure is far above that of the tissue around it. A vein has a thinner wall and a much lower pressure, and it can become elliptic or close for a time [Blood flow lecture notes, Warsaw 2005, 1.3. Pressure and Flow in the Cardiovascular System]. A look at the veins on the back of a hand shows this: they stand out while the hand hangs down and vanish when it is raised above the head. Large veins inside the body are usually at least partly collapsed [Shi et al. 2011, Venous collapse due to environmental pressure].

The laws of §2 fail here. They come from a round ring that is stretched. A flat vein is not stretched, it is bent, and it needs very little pressure to change its area by a lot. At high filling, on the other hand, the fibres of its wall tighten, and the vein becomes stiff. The elastic part of a law used in a model of all large arteries and veins has one term for each side:

$$
p - p_{\text{ext}} = K\left(a^{10} - a^{-3/2}\right) + p_0 ,
$$

with the pressure outside $p_{\text{ext}}$, a constant pressure $p_0$, a stiffness $K$, and again $a = A/A_0$. The first power describes the stiffening of the full vein, the second its collapse [Müller et al. 2023, ¶58]. The two exponents belong to the model. The same study uses other exponents for the dural sinuses [Müller et al. 2023, ¶166], the venous channels in the stiff membrane around the brain, which holds them open. All its other veins have the exponents above (Müller et al. 2023).

### The slowest wave

The relation of §3 between slope and speed holds for every law. For this one it gives

$$
c^2 = \frac{K}{\rho}\left(10\,a^{10} + \tfrac32\,a^{-3/2}\right) .
$$

Our adult gets a vein in which the wave runs at 2 m/s at the neutral area. This value is our choice. When the vein has only 72% of this area, the wave runs at half the speed, 1 m/s. This is the lowest value of this law. If the vein becomes flatter still, the speed rises again, because the last remaining opening resists closing. If it is filled beyond the neutral area, the speed rises steeply: with 10% more area it is 3.1 m/s.

> **Calculation.** A vein with 72% of its area: 0.72 to the power 10 = 0.037, and 0.72 to the power −1.5 = 1.64; Speed² compared with the neutral area: (10 × 0.037 + 1.5 × 1.64) ÷ (10 + 1.5) = 0.25; Speed: √0.25 = 0.50 of the speed at the neutral area

**Figure 4.** **The wave is slowest in a partly collapsed vein.** First panel: pressure across the wall of a vein and of an artery with the linear wall. Second panel: speed of the wave, divided by the speed at the neutral area. At 72% of its area the vein has lost 4 mmHg, and its wave is half as fast. The artery would need a fall of 60 mmHg, which lies below the first panel. *Try:* move the area from 1 to 0.7 and then to 0.4, and compare how much pressure the vein and the artery need. *Simplified:* one law, with a wave of 2 m/s in the neutral vein and 5 m/s in the artery. Our calculation.

### Blood as fast as the wave

In healthy arteries the blood is much slower than the wave. In a partly collapsed vein this is not certain, because the wave slows down while the same flow has to pass through a smaller area. In a vein with a neutral area of 1 cm², of which 72% are left, the two are equally fast at a flow of 72 mL/s. This is most of the 84 mL/s that the heart of our adult pumps, so an ordinary vein of this size is far from it. Narrower, softer, or flatter veins with a large flow come closer. With 40% of the area left, 57 mL/s are enough (ours).

> **Calculation.** Flow at which the blood keeps up with the wave: Slowest wave in our vein: about 0.5 × 2 m/s = 1 m/s; Area 72% of 1 cm²: 0.72 cm²; 100 cm/s × 0.72 cm² = 72 mL/s

A flow that is faster than its waves is called *supercritical* [Shi et al. 2011, Glossary]. In models of the neck veins of a giraffe, where the blood falls a long way, the flow was believed to be of this kind and formed a train of steep waves [Shi et al. 2011, Applications of 1D models]. For a model this has a practical consequence. News can no longer travel upstream. If the flow is supercritical along the whole vessel, both conditions have to be given at the entrance, and none at the exit. A program that expects one at each end is then given a wrong problem, and may still return a curve. If only a stretch in the middle is supercritical, one condition at each end remains right, but the program has to describe the jump behind this stretch.

**To remember.** In a model with veins, write out the largest ratio of blood speed to wave speed. If it comes near 1, check the law of the wall, the pressure outside, and the conditions at the ends before you interpret the result.

## 7. How accurate is one dimension?

**In short.** In large healthy arteries, one-dimensional models differ from full three-dimensional models by about 1 to 2% in pressure and 2 to 5% in flow. Compared with laboratory models and with people, the differences are mostly larger, up to 13% in pressure, with 21% in the abdominal aorta in one study, and up to 26% in flow in one laboratory study. The first comparison tests the equations. The second also tests the numbers that were put in.

### Compared with what?

A review collected the errors that different studies report (Alastruey et al. 2023).

| Compared with                        | Arteries                        | Error of the pressure | Error of the flow          |
|:-------------------------------------|:--------------------------------|:----------------------|:---------------------------|
| 3D models, four comparisons          | large, healthy                  | 1.2 to 2.1%           | 2.1 to 5.0%                |
| 3D model, one comparison             | with a narrowing or a widening  | 5.4%                  | 7.3%                       |
| Laboratory network, two studies      | 37 silicone vessels             | 2.5 and 4.0%          | 10.8 and 25.6%             |
| Two other laboratory models          | 9 vessels, and an aorta alone   | 10.0 and 5.0%         | not given                  |
| Measurements in people, four studies | large arteries                  | 6.0 to 13.0%          | 7.0 and 11.0%, two studies |
| Measurements in animals, two studies | a bypass, and coronary arteries | not given             | 4.2 and 16.7%              |

Relative errors of one-dimensional models, from the entries of the review that give a number for pressure or flow.

The numbers come from the rows on healthy arteries [Alastruey et al. 2023, A Different types of pulse waves], diseased ones [Alastruey et al. 2023, A Different types of pulse waves], laboratory models [Alastruey et al. 2023, A Different types of pulse waves], people [Alastruey et al. 2023, A Different types of pulse waves], and animals [Alastruey et al. 2023, A Different types of pulse waves]. They are upper bounds [Alastruey et al. 2023, A Different types of pulse waves], and the studies measure the error in different ways. The 6.0% in people leave out the abdominal aorta, where the error was 21% [Alastruey et al. 2023, A Different types of pulse waves].

The first row shows that averaging over the cross-section costs little in a healthy, large artery. The model has the same geometry, the same wall, and the same ends as its partner. In a person, all of these have to be measured or assumed, and the measurement has errors as well. The larger numbers further down therefore do not show that the equations are wrong. Nor does the first row show that a model is right for a patient. For one person the size of the error matters. If the 13% refer to the highest pressure of our adult, they are 14 mmHg, more than the returning wave of 10 mmHg in §5 (ours). A model with this error cannot replace a measurement of such a wave.

Two studies are often cited here, and we know both only from their abstracts. One built a model of all large arteries and compared it with young volunteers. Its curves compared well with the measured ones, as the agreement between a general model and an average person [Reymond et al. 2009 (abstract), ¶4]. This is not a test for one patient. The other gave the same six tasks to six numerical methods and found good agreement among all of them [Boileau et al. 2015 (abstract), ¶4]. This is a test of the programs.

### When one dimension fits the question

The review names the range for which the comparisons speak: large arteries, a steady repeating beat, a person lying down, one beat [Alastruey et al. 2023, 2.1.3. Verification].

| Question                                                   | One dimension                                                             | If not, what instead                                       |
|:-----------------------------------------------------------|:--------------------------------------------------------------------------|:-----------------------------------------------------------|
| When does the pulse arrive, how high is it in the arm?     | yes                                                                       |                                                            |
| How does a stiffer aorta change the pressure at the heart? | yes, with a heart in the model                                            |                                                            |
| Mean pressure for a given flow                             | more than needed                                                          | lumped model (see Lecture 3)                               |
| Loss of pressure in a narrowing                            | only with an added formula                                                | three dimensions, or a test of the formula (see Lecture 5) |
| Wall shear stress behind a branch or in a sac              | no                                                                        | three dimensions (see Lecture 5)                           |
| Collapsing vein                                            | possible with a law for collapse, but not tested by the comparisons above |                                                            |

Questions for a one-dimensional model (our summary).

The stiffness of each piece of artery is the number that is known least. The geometry comes from an image. The stiffness does not, and it enters every speed, every returning wave, and every pressure. How it can be estimated from measurements is the subject of Lecture 11.

**To remember.** Ask of every reported error: compared with what? A small difference from a three-dimensional model supports the simplification. Only a comparison with measurements in the same person supports a statement about that person, and only if these measurements were not used to set the model. It holds for the quantity and the artery that were compared.

## 8. Summary

**In short.** The pulse is a wave in the pressure and the wall. Its speed follows from the slope of the curve of pressure against area, so it depends on material, thickness, width, and the pressure at the time of measurement. Branches that accept less flow than the parent send part of a rise back as a rise. To separate the two waves, pressure, velocity, and the wave speed are needed at one place. A wrong speed changes the returning wave or invents one.

- **Averages.** Two equations describe area, flow, and pressure in thin slices. The friction, and with it the wall shear stress, comes from an assumed profile.
- **The wall.** A tube law completes the equations. With a radius 10% larger, as in our aorta during a beat, the two laws compared here give 40 and 46 mmHg in our calculation. In calculations for a network of 37 silicone vessels, a viscous wall in place of an elastic one lowered the difference from the measured flow from 15.7 to 10.8%.
- **The speed.** It rises with stiffness, thickness, and blood pressure and falls with the width. Between neck and groin, a delay of 0.1 s for paths that differ by 0.5 m gives 5 m/s. In studies of groups a fast pulse goes together with later heart attacks and strokes. Whether lowering it helps is open. In the model of the paper from which we have the 5 m/s, this value and the measured blood pressure do not fit together.
- **The returning wave.** In our example with chosen numbers, 22% of the rise that reaches the end of the aorta turn back there, and with 5 m/s along the whole aorta the foot of this wave is at the heart after 0.24 s. We calculated the same for two published sets of model values. One returns almost nothing. The other gives +0.10 or −0.13, depending on how its table is read. In a person, many places send back a part, and the whole returning wave is their sum.
- **Separation.** In our calculation by hand, a rise of 40 mmHg with 0.5 m/s consists of 29.9 mmHg forward and 10.1 mmHg returning. With an assumed 6 in place of 5 m/s, the returning part becomes 8.1 mmHg. A velocity 20% too high does the same, and a shift in time between the two signals creates false waves.
- **Veins.** They can collapse. In a common law the wave is slowest at 72% of the neutral area, at half the speed (our calculation). If the blood is faster than the wave along the whole vessel, both conditions belong at the entrance.
- **Accuracy.** About 1 to 2% in pressure and 2 to 5% in flow against three-dimensional models of healthy arteries. Against people up to 13% in pressure, and 21% in the abdominal aorta in one study.

|                                   | One-dimensional model                                                                               | Separation of a measured pulse                                               |
|:----------------------------------|:----------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------|
| **What does it calculate?**       | Area, flow, and pressure along the vessels in time                                                  | Forward and returning part of the pressure at one place                      |
| **What does it leave out?**       | The flow across the vessel, bends, jets, the true wall shear stress                                 | Where a wave has returned, large changes, friction                           |
| **Which data does it need?**      | Length, width, and stiffness of each piece, the flow from the heart, the outlets                    | Pressure and velocity at the same place and time, the local wave speed       |
| **When is a simpler one enough?** | If only the mean pressure or the pressure in the whole arterial system is asked for (see Lecture 3) | If only the height of the pulse at the place of the measurement is asked for |

The four questions of the series for the two tools of this lecture.

## 9. Open questions

- **How much returns from the end of the human aorta?** Our sources contain no measurement, only two sets of model values, and for one of them the sign depends on how its table is read. A measurement would need pressure, velocity, and local wave speed at the same place, in people of different ages.
- **When does the returning wave arrive?** The bend in the pressure curve that is used as its sign hardly moves with age in curves in which it comes before the highest pressure, although the pulse becomes faster. It is not yet clear how the arrival can best be determined.
- **Does it help to lower the wave speed?** A faster pulse goes together with later disease. Trials would have to separate a softer wall from a lower blood pressure.
- **Which friction is right in medium-sized arteries?** No fixed profile fits the mean flow and all harmonics at once. Which simple replacement is good enough is not settled by the sources that we read.
- **How soft is a vein in the living body?** The pressure outside, the filling, and the posture change all the time. The exponents 10 and −3/2 are values of a model.

## 10. Check yourself

**Explain**

1.  Why does the pulse reach the wrist long before the blood that left the heart with it?
2.  An artery has a high pressure and a slow wave. How is this possible?
3.  Why does a one-dimensional model calculate the pressure, but not the wall shear stress in the same sense?

**Estimate**

4.  The aorta of our adult becomes stiffer, and the wave runs at 8 m/s. How long does the pulse need for the 60 cm, before and after?
5.  The branches of an artery accept 1.5 times as much flow at the same pressure as the parent. What does a rise of pressure of 20 mmHg send back?
6.  At one place the pressure rises by 30 mmHg and the velocity by 0.6 m/s. The wave speed is 5 m/s. How large is the returning part? What do you find with an assumed 6 m/s?

**Diagnose**

7.  After four weeks with a drug for high blood pressure, the wave speed of a patient has fallen from 10 to 9 m/s. A colleague writes that the drug has softened the aorta. What is missing?
8.  A separation shows a returning fall of pressure at the very beginning of each beat, before anything can have returned. What do you check first?
9.  You copy β = 490 from a paper for an artery of 1 cm² and get a wave speed of 0.05 m/s. What has happened? (This question uses the box on the two meanings of β in §2.)

**Decide**

10. A group wants to know how the pressure at the heart changes when the aorta becomes stiffer, and also where the wall shear stress in the arch becomes low. Which models do you suggest?

**Research**

11. Design a study that shows whether a drug changes the wall of the aorta and not only the blood pressure.

Answers

1.  The wave needs only a small push of the blood at each place, while the blood itself has to move the whole way. At its fastest the blood flows at 0.46 m/s in our aorta, and the wave at 5 m/s. On average over the beat the blood is slower still (Introduction, §3).
2.  The speed depends on the slope of the pressure curve and not on its height. If much additional area costs only a little additional pressure, the wave is slow, whatever the pressure is. A wide vessel with a thin wall behaves in this way (§3).
3.  Pressure and flow follow from the two balances and the law of the wall. The wall shear stress depends on how steeply the velocity rises at the wall. The averages do not contain this, so it follows from the assumed profile (§1).
4.  0.12 s before and 0.075 s after. [Calculation: Delay of the pulse with a stiffer aorta: 0.60 m ÷ 5 m/s = 0.12 s; 0.60 m ÷ 8 m/s = 0.075 s] The blood itself does not become faster in this way (§3).
5.  $\mathcal R = (1 - 1.5)/(1 + 1.5) = -0.2$. A fall of 4 mmHg returns (§4).
6.  With 5 m/s the wave would bring 1060 × 5 × 0.6 = 3,180 Pa = 23.9 mmHg. The returning part is (30 − 23.9)/2 = 3.1 mmHg. With 6 m/s the product is 28.6 mmHg and the returning part 0.7 mmHg. More than three quarters of the wave have disappeared (§5).
7.  The blood pressure at both measurements. The same wall lets the wave run more slowly at a lower pressure, so a part of the fall, or all of it, needs no softer wall. How much depends on the fall of the pressure and on the curve of this wall. With the quadratic law of §2, the pressure would have to fall by about 76 mmHg. In a wall whose slope $A\,\mathrm dp/\mathrm dA$ grows in proportion to the pressure, a fall by 19% is enough (ours). The error of the method also counts: at 10 m/s and 0.5 m, a delay that is 6 ms longer is enough for 9 m/s (§3).
8.  The alignment in time and the product $\rho c U$. If the pressure is read too late, a false fall appears at once, where the velocity rises most steeply. If the assumed speed or the measured velocity is too high, part of the forward wave is subtracted, and the false fall grows with the velocity itself. Therefore compare the shape of the fall with the velocity: a fall that is deepest where the velocity rises most steeply points to the time, and one that grows with the velocity itself points to the speed or the measured velocity. This works only until the true returning wave arrives, because its rise then covers the false fall (§5).
9.  The number has the unit Pa·m, and the formula expected Pa/m. The first definition gives $c_0^2 = 490/(2 \times 1060 \times 0.01)$, so $c_0$ = 4.8 m/s. The wrong use is too low by a factor of 100 in the speed (§2).
10. For the first question a one-dimensional model of the arteries with a heart that answers to its load (see Lecture 3 §4). For the second a three-dimensional model of the arch, with ends taken from the first (see Lecture 5). One model for both would be expensive and would answer the first question no better.
11. Measure the wave speed at the same blood pressure with and without the drug, for example by comparing it with another drug that lowers the pressure equally. Assign people by chance, wait until the pressure is stable, and measure the width and thickness of the aorta too. If both groups show the same speed, this does not prove that the drug has no effect on the wall, because the other drug may have changed it too. The speed alone cannot separate material, thickness, width, and pressure. Whether the change prevents disease is a further question, which only counted events can answer (§3).

## 11. Limits of the evidence

**In short.** The equations of this lecture are well founded. The numbers are less so. The adult is made up, the values of the branching are chosen, and several of the published stiffness values that we used come from models that took them from earlier work. What a fast pulse means for patients rests on observations of groups, which we know through a consensus paper and a review.

- **Our calculations.** All numbers for our adult are for small waves without friction unless something else is stated. The aorta during a beat is close to the limit of “small”: its area changes by a fifth.
- **The speed of 5 m/s.** It is a measurement at 20 years, reported by a paper in whose model it does not fit together with the measured blood pressure. It is a regional average, not the speed at one place.
- **The end of the aorta.** Our 22% follow from chosen numbers. The four sets in §4 show how inputs change the result. They do not show how people differ.
- **Prediction.** The 30% higher risk is an association after correction for known risk factors. We did not read the studies behind it.
- **Accuracy.** The table in §7 comes from one review. We did not read the individual studies, and their errors are defined in different ways.
- **Veins.** The law with the exponents 10 and −3/2 is used in models. We have no measured curve of a human vein, and our 2 m/s are a choice.
- **Abstracts.** The study of age and wave speed, the comparison with volunteers, the comparison of six methods, and the fit of tube laws are known to us only from their abstracts.

Table of evidence

This table lists the main published results on which the lecture rests, with the kind of evidence. Further published numbers carry their source where they stand in the text.

| Result                                                                                       | Source                                                     | Kind of evidence                                             | Cases                                             |
|:---------------------------------------------------------------------------------------------|:-----------------------------------------------------------|:-------------------------------------------------------------|:--------------------------------------------------|
| Small effect of the profile on pressure and flow, larger on the wall shear stress            | Mercuri 2019, quoting another study                        | calculation                                                  | not stated in the passages that we read           |
| Viscous wall: error of the flow 15.7 to 10.8%                                                | Alastruey et al. 2011                                      | laboratory model against calculation                         | 1 network of 37 silicone vessels                  |
| Tube laws fit measured curves                                                                | Colombo et al. 2024, abstract                              | vessels outside the body                                     | sheep and humans, number not in the abstract      |
| Speed rises with the blood pressure and falls within weeks of treatment                      | Park et al. 2022                                           | consensus paper                                              | not stated in the passages that we read           |
| Age as the strongest correlate of the speed                                                  | Mitchell et al. 2004, abstract                             | measurement in people                                        | 188 men and 333 women, healthy                    |
| 30% higher risk per standard deviation of the carotid–femoral speed                          | Park et al. 2022, quoting another study                    | observation of groups                                        | not stated in the passages that we read           |
| 5 m/s at 20 years, 7 m/s in the model                                                        | Westerhof et al. 2020, quoting another study for the first | measurement and model                                        | 1 model                                           |
| Bend before the highest pressure hardly moves with age                                       | Alastruey et al. 2023                                      | review                                                       | not stated in the passages that we read           |
| Height of the returning wave as an independent predictor of heart attacks and similar events | Alastruey et al. 2023, quoting other studies               | observation of groups                                        | not stated in the passages that we read           |
| Law for collapsing veins                                                                     | Müller et al. 2023                                         | formula in a model                                           | 1 model of arteries and veins                     |
| Errors of one-dimensional models                                                             | Alastruey et al. 2023                                      | review                                                       | 15 entries with numbers                           |
| Numbers for our adult, the laws of the wall, the branching, the separation, and the vein     | ours                                                       | calculations, for small waves unless the text says otherwise | made-up adult, partly with published model values |

**To remember.** Look for the rows on living people. The three that concern groups, on age, on risk, and on the returning wave, report associations. Most of the others are models, laboratory work, and reviews.

**To remember.** In this lecture, trust the relations more than the values. That the speed enters every separation is certain. How large it is in the aorta of a given person has to be measured.

## Further reading

- Alastruey et al. (2023): one-dimensional models of the pulse, separation of waves, and the measurement of the wave speed, with a table of comparisons (Alastruey et al. 2023).
- Kim and Tithof (2025): the equations derived step by step, with the conditions at ends and branches and a program for beginners (Kim and Tithof 2025).
- Park et al. (2022): how the wave speed is measured in practice, and what is known about its use (Park et al. 2022).
- Broyd et al. (2017): wave intensity and its use in the coronary arteries (Broyd et al. 2017).
- Shi et al. (2011): lumped and one-dimensional models side by side, including vessels that collapse (Shi et al. 2011).
- Background modules: M5 §13 for this subject in short form, and M2 §1 to §5 for solving equations in steps of space and time.
- Related lectures: Lecture 1 §5 for the ladder of models, Lecture 2 for the flow across a vessel, Lecture 3 for lumped models and outlets, Lecture 5 for narrowings and moving walls, Lecture 10 §5 for the time step and false damping, and Lecture 11 for the estimation of the stiffness.

## References

- Acosta et al. 2014. Numerical method of characteristics for one-dimensional blood flow. https://arxiv.org/abs/1411.5574
- Alastruey et al. 2011. Pulse wave propagation in a model human arterial network: Assessment of 1-D visco-elastic simulations against in vitro measurements. https://doi.org/10.1016/j.jbiomech.2011.05.041
- Alastruey et al. 2023. Arterial pulse wave modeling and analysis for vascular-age studies: a review from VascAgeNet. https://ris.utwente.nl/ws/files/307824789/ajpheart.00705.2022.pdf
- Blood flow lecture notes, Warsaw 2005. Blood Flow Modelling and Diagnostics (lecture notes). http://bluebox.ippt.pan.pl/~tkowale/bf2005/bf2005_book.pdf
- Boileau et al. 2015 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/26100764?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/26100764?resultType=core&format=json
- Broyd et al. 2017. Wave intensity analysis and its application to the coronary circulation. https://pmc.ncbi.nlm.nih.gov/articles/PMC5621714/
- Colombo et al. 2024 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/38363555?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/38363555?resultType=core&format=json
- Du et al. 2015. Outflow Boundary Conditions for Blood Flow in Arterial Trees. https://pmc.ncbi.nlm.nih.gov/articles/PMC4441455/
- Epstein et al. 2015. Reducing the number of parameters in 1D arterial blood flow modeling: less is more for patient-specific simulations. https://pmc.ncbi.nlm.nih.gov/articles/PMC4491523/
- Kim and Tithof 2025. One-dimensional modeling of blood flow: A comprehensive yet concise review. https://arxiv.org/abs/2508.18484
- Mercuri 2019, thesis. Tuning of boundary conditions parameters for hemodynamics simulation using patient data. https://etheses.whiterose.ac.uk/id/eprint/27193/1/Mercuri_Massimiliano_Thesis.pdf
- Mitchell et al. 2004 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/15123572?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/15123572?resultType=core&format=json
- Müller et al. 2023. An anatomically detailed arterial-venous network model. Cerebral and coronary circulation. https://www.frontiersin.org/articles/10.3389/fphys.2023.1162391/pdf
- Park et al. 2022. Expert Consensus on the Clinical Use of Pulse Wave Velocity in Asia. https://pmc.ncbi.nlm.nih.gov/articles/PMC9843646/
- Pegolotti et al. 2023. Learning Reduced-Order Models for Cardiovascular Simulations with Graph Neural Networks. https://arxiv.org/abs/2303.07310
- Reymond et al. 2009 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/19429832?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/19429832?resultType=core&format=json
- Shi et al. 2011. Review of Zero-D and 1-D Models of Blood Flow in the Cardiovascular System. https://pmc.ncbi.nlm.nih.gov/articles/PMC3103466/
- Westerhof et al. 2020. Pressure and Flow Relations in the Systemic Arterial Tree Throughout Development From Newborn to Adult. https://pmc.ncbi.nlm.nih.gov/articles/PMC7248228/
- Williamson et al. 2024. Literature Survey for In-Vivo Reynolds and Womersley Numbers of Various Arteries and Implications for Compliant In-Vitro Modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC11319390/
- Čanić et al. 2006. Modeling viscoelastic behavior of arterial walls and their interaction with pulsatile blood flow. https://www.math.uh.edu/~canic/hemodynamics/SIAPviscoelastic.pdf
