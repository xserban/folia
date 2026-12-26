# Idealised flow in tubes and channels

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm4-idealised-flow/ · Version 0.7 (2026-12-14) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. The lecture builds on cm1, which introduces the Reynolds and Womersley numbers.*

## Introduction

The flow in a straight, rigid tube is one of the few problems of blood flow with an exact solution. No artery is such a tube. The solution is still used in three ways: to test a solver or a learned model, to prescribe the velocity at the inlet of a larger simulation, and to supply the wall friction that one-dimensional and lumped models leave out. This lecture derives what the solution says about velocity and wall shear stress, and asks when it stops being a useful description of an artery.

The running example is the pair of arteries used throughout the series.

| Quantity                                                                | Ascending aorta                                                             | Common carotid                                                              |
|-------------------------------------------------------------------------|-----------------------------------------------------------------------------|-----------------------------------------------------------------------------|
| Diameter at rest                                                        | 32.0 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’]           | 8.00 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’]           |
| Peak Reynolds number, in vivo                                           | 3144 to 6836 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’] | 556 to 716 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’]   |
| Section-mean speed $U$ at peak flow (ours)                           | 0.32 to 0.71 m/s                                                            | 0.23 to 0.30 m/s                                                            |
| Womersley number, in vivo                                               | 15.0 to 20.6 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’] | 5.66 to 6.46 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’] |
| Womersley number on the radius, computed from the diameter above (ours) | 24.2                                                                        | 6.0                                                                         |
| Wall shear rate, estimate $8U/D$ (ours)                                 | 81 to 176 s⁻¹                                                               | 229 to 296 s⁻¹                                                              |
| Wall shear rate, estimate $U/\delta$ (ours)                                 | 490 to 1066 s⁻¹                                                             | 347 to 447 s⁻¹                                                              |

Re is taken on the diameter and Wo on the radius, as in cm1. The Reynolds and Womersley numbers were collected by a survey from in-vivo studies. Where several studies exist, the survey averages their ranges [Williamson et al. 2024, Part 1: Literature Search]. The standard deviations given for the two limits of the Reynolds number are 1357 and 1570 in the aorta [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’] and 129 and 72 in the carotid [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’]. The two diameters are the values the survey adopts for its laboratory models, each from one cited paper (Williamson et al. 2024). The other rows were computed in cm1 with a heart rate of 1.2 Hz, a density $\rho = 1060$ kg/m³, and a viscosity $\mu = 3.5$ mPa·s. The last two rows estimate the same quantity and differ by a factor of six in the aorta. The first assumes a parabolic velocity profile. The second assumes a layer of thickness $\delta = \sqrt{\nu/\omega} = 0.66$ mm at the wall, with $\nu = \mu/\rho$ the kinematic viscosity and $\omega$ the angular frequency of the heartbeat. The exact solution decides between them. The computed aortic Wo lies above the surveyed range, for reasons discussed in cm1, so the results for the aorta are given for both.

**Overview.** §1 solves steady flow in a tube and in a plane channel, side by side. §2 lets the pressure gradient oscillate and shows how the Womersley number changes the profile and its timing. §3 computes the wall shear stress, tests both estimates, and adds a steady part to the flow. §4 asks how far from its inlet a flow becomes independent of the inlet. §5 discusses what two-dimensional models are used for and what they miss, with a narrowed artery as the main example. §6 collects the values and their sources.

**Related lectures.** The dimensionless numbers and the length $\delta$ are introduced in cm1. Models that use these solutions as friction laws are the subject of cm2 and cm3, and three-dimensional flow in real vessel shapes that of cm5. pn2 uses the oscillating solution of §2 as a test problem for learned operators.

## Background

**In short.** In a long straight tube the flow looks the same at every cross-section. Each thin layer of blood then keeps its own speed along the tube, and only three things act on it: the pressure pushing it forward, the friction with its neighbours, and its own inertia. When the push goes back and forth, the blood follows with a delay. A heartbeat can be treated as a sum of simple back-and-forth motions, because the pieces do not disturb each other in a straight rigid tube.

This section collects what the rest of the lecture assumes. Statements without a citation are standard background, not read for this lecture.

**Fully developed flow.** Let $z$ be the distance along the vessel and $u$ the velocity in that direction. A flow is *fully developed* if $u$ does not change with $z$. In a straight tube the other velocity components are then zero, and the convective term of the Navier–Stokes equations vanishes, because no fluid moves to a place where the velocity is different. The equation that remains is linear.

**Pressure gradient.** We write $\Gamma = -\partial p/\partial z$ for the pressure drop per unit length, so that a positive $\Gamma$ drives the flow forward. The usual letter $G$ is kept for the shear modulus of the wall. In a developed flow $\Gamma$ is the same at every point of the section and along the tube.

**Conditions at the wall.** Blood sticks to the wall, so $u = 0$ there. The friction per unit wall area is the wall shear stress $\tau_w$, which is $\mu$ times the velocity gradient at the wall. It is counted positive when the wall holds back a forward flow.

**Amplitude and phase.** An oscillating quantity is written $q(t) = |\hat q|\cos(\omega t + \varphi)$. The complex number $\hat q = |\hat q|\,e^{i\varphi}$ holds both the amplitude and the phase, and $q(t)$ is the real part of $\hat q\,e^{i\omega t}$. If one signal has the larger phase, it reaches its maximum earlier and is said to *lead*. At 1.2 Hz the cycle lasts 833 ms, so a lead of 45° is 104 ms.

**Harmonics.** A periodic signal is a sum of a steady part and cosines at $\omega, 2\omega, 3\omega, \dots$, its *harmonics* (a Fourier series). Because the equation of developed flow is linear, its solution for a periodic signal is the sum of the solutions for the harmonics [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow]. The $n$th harmonic has its own Womersley number, $\sqrt n$ times the first. For the carotid the second harmonic has $\mathrm{Wo} = 8.5$ (ours).

## 1. Steady flow in a tube and a channel

**In short.** In a steady flow the pressure push on the blood is balanced by friction at the wall. Blood on the axis moves fastest and blood at the wall not at all, and the speeds in between form a parabola. A tube has wall all around, whereas a channel between two plates has wall only above and below. If the width is halved and the same amount of blood must pass, the speed in the tube rises fourfold and that in the channel twofold. A flat picture of a narrowing therefore understates what happens in a round vessel.

### The force balance

Take the carotid at the lower end of its peak flow, with $U = 0.23$ m/s, and suppose for now that the flow were steady. On a piece of tube of length $L$, pressure pushes with the force $\Gamma L\cdot\pi R^2$ and the wall holds back with $\tau_w\cdot 2\pi R L$. The two are equal, so $$
\tau_w = \frac{\Gamma R}{2} = \frac{\Gamma D}{4} .
$$ This holds for any fluid and any profile. The profile is needed to relate $\tau_w$ to the speed. For blood treated as an incompressible viscous fluid [Painter et al. 2006, The rigid tube model] in a straight circular cylinder [Painter et al. 2006, The rigid tube model], a constant gradient gives Poiseuille flow [Painter et al. 2006, The rigid tube model], a parabola (definition). The wall shear rate is then $8U/D = 229$ s⁻¹, the wall shear stress $8\mu U/D = 0.80$ Pa, and the pressure gradient 402 Pa/m, or about 3 mmHg per metre (ours).

### Two geometries in one form

A *plane channel* is the space between two parallel plates. It is the two-dimensional counterpart of the tube, and many test problems use it. We write $b$ for its height and $y$ for the distance from the mid-plane. The same steps, a force balance followed by one integration, give both solutions (ours, checked by quadrature).

|                              | Tube, diameter $D = 2R$  | Channel, height $b$                 |
|------------------------------|-------------------------|-----------------------------------------|
| Velocity                     | $u = \dfrac{\Gamma}{4\mu}\,(R^2 - r^2)$                 | $u = \dfrac{\Gamma}{2\mu}\,\big(\tfrac{b^2}{4} - y^2\big)$                                 |
| Mean speed                   | $U = \dfrac{\Gamma D^2}{32\mu}$                 | $U = \dfrac{\Gamma b^2}{12\mu}$                                 |
| Speed on the axis            | $2U$                 | $1.5U$                                 |
| Wall shear stress            | $\tau_w = \dfrac{8\mu U}{D}$                 | $\tau_w = \dfrac{6\mu U}{b}$                                 |
| Flow rate at a given $\Gamma$ | proportional to $D^4$ | proportional to $b^3$, per unit depth |

Both flows are parabolas, and their constants differ. At the same width and mean speed the tube has 4/3 of the wall shear stress of the channel and needs 8/3 of its pressure gradient. A value of wall stress from a two-dimensional channel simulation is therefore 25% below that of a tube, before any other difference is considered.

### A narrowing in each geometry

Narrow both vessels to half their width and keep the flow rate. In the tube the area falls to a quarter, so the mean speed rises four times, the wall shear stress eight times, and the pressure gradient sixteen times. In the channel the speed rises twice, the wall shear stress four times, and the gradient eight times (ours). Figure 1 shows other values.

**Figure 1.** Steady flow in a tube and in a plane channel with the same original width and mean speed. Each keeps its own volume flow when it is narrowed. Arrows are velocities, to a common scale, in units of the original mean speed. The dashed vertical line is the mean speed. *Try:* leave 50% of the width open. The mean speed is then 4 times its original value in the tube and 2 times in the channel. The figure treats the narrow section as long and straight. It does not show the flow that enters or leaves a narrowing.

## 2. Oscillating flow

**In short.** When the push goes back and forth, blood needs time to respond. In a narrow vessel friction reaches every layer within a beat, and the whole profile rises and falls as a parabola, in step with the push. In a wide vessel friction acts mostly in a layer near the wall. The core moves almost as one block and lags behind. Near the wall the blood has been slowed down by friction, has little momentum, and turns around first. For a moment in each beat, blood near the wall flows backwards while the core still flows forwards.

### Three terms and one number

Let the pressure gradient oscillate, $\Gamma(t) = \hat\Gamma\cos\omega t$. The momentum balance of developed flow has three terms, $$
\rho\,\frac{\partial u}{\partial t} = \Gamma(t) + \mu\,\nabla^2_{\!\perp} u ,
$$ inertia, drive, and friction. The operator $\nabla^2_{\!\perp}$ contains the second derivatives across the vessel: $\tfrac1r\partial_r(r\,\partial_r)$ in the tube and $\partial_y^2$ in the channel. Friction evens out the velocity over a distance of about $\delta = 0.66$ mm in the time $1/\omega$. The Womersley number counts how many such distances fit into the radius, $$
\mathrm{Wo} = \frac{a}{\delta} = a\sqrt{\frac{\omega}{\nu}} ,
$$ where $a$ is the radius $R$ of the tube or the half-height $b/2$ of the channel. It is 6.0 in the carotid and 24.2 in the aorta. The length $\delta$ is a scale and not an edge. The effect of a flat wall falls to 5% at $4.2\,\delta$, or 2.8 mm (cm1). That is about 70% of the radius of the carotid, which therefore has no core untouched by friction, and 17% of that of the aorta (ours).

### The solution

Both geometries have the solution $$
\hat u = \frac{\hat\Gamma}{i\rho\omega}\,\big(1 - \phi\big), \qquad
\phi_{\text{tube}} = \frac{J_0\big(i^{3/2}\,\mathrm{Wo}\,r/R\big)}{J_0\big(i^{3/2}\,\mathrm{Wo}\big)}, \qquad
\phi_{\text{channel}} = \frac{\cosh\big(i^{1/2}\,\mathrm{Wo}\,y/a\big)}{\cosh\big(i^{1/2}\,\mathrm{Wo}\big)} .
$$ The factor $\hat\Gamma/(i\rho\omega)$ is the velocity the fluid would have without friction. It lags the gradient by 90°, as the velocity of any mass pushed back and forth does. The function $\phi$ is the part that friction removes. It equals 1 at the wall, where the velocity must vanish, and decays towards the axis. In the tube it uses the Bessel function of order zero [Painter et al. 2006, The rigid tube model].

Both forms solve $\nabla^2_{\!\perp}\phi = (i\omega/\nu)\,\phi$, which follows from inserting $\hat u$ into the momentum balance. A Bessel function plays the part in round geometries that the cosine has in flat ones, and $\cosh x = \cos(ix)$. For a real argument both oscillate. For the complex arguments used here their size grows from the axis to the wall, at large Wo roughly as $e^{r/(\sqrt2\,\delta)}$. The power $i^{3/2}$ is explained in the details below.

### Flow and wall shear from one number

The flow and the wall shear stress depend on $\phi$ only through its mean over the section, which we call the *Womersley function* $F$. The reason is short (ours). In the tube, multiply the equation for $\phi$ by $r$ and integrate from the axis to the wall: $$
R\,\phi'(R) = \frac{i\omega}{\nu}\int_0^R \phi\,r\,dr = \frac{i\omega}{\nu}\,\frac{R^2}{2}\,F .
$$ The slope of $\phi$ at the wall is fixed by its mean. The wall shear stress is $\mu\,\hat\Gamma/(i\rho\omega)\cdot\phi'(R) = \tfrac12\hat\Gamma R\,F$, which is $F$ times the steady value of §1. The mean velocity is $\hat U = \hat\Gamma/(i\rho\omega)\cdot(1 - F)$, to be compared with the steady $\hat\Gamma R^2/(8\mu)$. The channel follows in the same way. Relative to the steady flow under a constant gradient of the same size, $$
\frac{\hat U}{U_{\text{steady}}} = \frac{c_g\,(1 - F)}{i\,\mathrm{Wo}^2}, \qquad
\frac{\hat\tau_w}{\tau_{\text{steady}}} = F ,
$$ with the geometry constant $c_g = 8$ in the tube and $c_g = 3$ in the channel. Everything in this section and the next follows from these two ratios.

### Small and large Womersley numbers

| Tube, gradient held (ours) | Flow over steady | Flow lags the gradient by |
|----------------------------|------------------|---------------------------|
| $\mathrm{Wo} = 1$                    | 0.986            | 9.5°                      |
| $\mathrm{Wo} = 6.0$, carotid           | 0.17             | 75°                       |
| $\mathrm{Wo} = 24.2$, aorta             | 0.013            | 86.5°                     |
| Limit of small Wo          | 1                | $\mathrm{Wo}^2/6$ (radians)         |
| Limit of large Wo          | $8/\mathrm{Wo}^2$          | 90°                       |

At small Wo, the pressure gradient is in phase with the flow [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow], and the profile is the parabola of §1 at each instant. Such a flow is called *quasi-steady*. At large Wo the solution is an oscillating plug flow [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow] a quarter cycle behind the gradient, with a thin layer at the wall. In that layer friction is as large as inertia. Close to the wall it dominates, and there the flow behaves as it does at small Womersley numbers [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow].

The numbers can be read in reverse. To drive the same oscillating flow, the carotid needs a pressure gradient 5.8 times the Poiseuille value and the aorta about 77 times (ours). Most of that gradient accelerates and decelerates the blood. In the aorta the inertial force is 11.6 times the wall friction, and in the carotid 2.5 times (ours, amplitudes at the fundamental frequency). If the parts of the gradient out of phase and in phase with the flow are compared instead, as in cm2, the ratios are 17 and 3.7 (ours).

### The profile over the cycle

In Figure 2 the amplitude of the mean velocity is held fixed, so that only the shape changes with Wo. At Wo = 24.2 the axis moves with 1.06 times the mean amplitude, against 2 for the parabola. The largest amplitude, 1.14 times the mean, lies about 2 mm from the wall and not on the axis (ours). When the mean flow passes through zero, parts of the section move in opposite directions.

**Figure 2.** Velocity profile of a purely oscillating flow in a tube (teal), for an adjustable Womersley number. The amplitude of the mean velocity is the same at every setting. The dashed ochre curve is the parabola with the same mean velocity at the same moment, and the faint curves are the profile at eight moments of the cycle. *Try:* set the Womersley number to 6.0 and the time to 90°. The mean velocity is zero, the blood near the axis still moves forwards, and the blood near the wall already moves backwards. Then set it to 1.0: the two curves nearly coincide. The flow has no steady part, and the tube is straight and rigid.

#### Checks and conventions (research level)

**The power $i^{3/2}$.** In the channel the equation for $\phi$ is $\phi'' = (i\omega/\nu)\,\phi$, whose even solution is $\cosh(\sqrt{i\omega/\nu}\;y)$. In the tube the term $\phi'/r$ is added, and the solution that is finite on the axis is $J_0(\sqrt{-i\omega/\nu}\;r)$. Since $-i = i^3$, its argument contains $i^{3/2}$.

**Closed form of $F$.** Writing out the mean of $\phi$ gives (ours, checked by quadrature) $$
F_{\text{tube}} = \frac{2\,J_1(k)}{k\,J_0(k)},\quad k = i^{3/2}\,\mathrm{Wo}, \qquad
F_{\text{channel}} = \frac{\tanh\kappa}{\kappa},\quad \kappa = i^{1/2}\,\mathrm{Wo} ,
$$ with $J_1$ the Bessel function of order one, which enters as the integral of $r J_0$.

**Two checks of the solution.** The flow gains and phase lags computed here agree with a published table in its rows for 0.5 [Painter et al. 2006, Flow in an elastic tube], 1 [Painter et al. 2006, Flow in an elastic tube], and 5 [Painter et al. 2006, Flow in an elastic tube] to within 0.002%. They also agree with a finite-volume solution of the momentum balance that uses no Bessel functions, to within 0.01% at Womersley numbers of 1, 6.0, 15, and 24.2 (ours). The derivation in that paper arrives at the result Womersley published without one [Painter et al. 2006, The rigid tube model].

**Phase at small Wo.** The flow lags the gradient by $\mathrm{Wo}^2/6$ and the wall shear stress lags it by $\mathrm{Wo}^2/8$ (ours). An electrical analogue that puts the steady resistance and the inertia of the whole tube in series (the resistance and inertance of cm2) gives $\mathrm{Wo}^2/8$ for the flow. At $\mathrm{Wo} = 0.5$ this is 1.8° against 2.4°. Such an analogue is an approximation even in the limit, because it takes the friction to be in phase with the flow. The wall shear stress leads the flow by $\mathrm{Wo}^2/24$ (ours), and $\mathrm{Wo}^2/8 + \mathrm{Wo}^2/24 = \mathrm{Wo}^2/6$.

**Frequency and angular frequency.** The same paper states that at a heart rate of 1/s the squared parameter $\omega/\nu$ is about 32 per cm² [Painter et al. 2006, Flow in an elastic tube]. That is the value for $\omega = 1$ s⁻¹. One beat per second has $\omega = 2\pi$ s⁻¹, so the Womersley numbers the paper derives from it are too small by a factor $\sqrt{2\pi} \approx 2.5$ (ours). The solution and the table are unaffected.

**Length in Wo.** This series uses the radius. With the diameter the number doubles, and the factors of §3, read at the doubled number, would be too high by a factor of 1.8 in the carotid and 2.0 in the aorta (ours).

## 3. Wall shear stress in oscillating flow

**In short.** Does a faster pulse raise or lower the friction at the wall? Both answers are right, for different questions. If the push keeps its size, the blood has less time to speed up, it moves less, and the friction falls. If the amount of blood moved keeps its size, the same speeds must be reached next to a thinner layer, and the friction rises. Flow is what is usually known in an artery, so the second answer is the more useful one. In the aorta the friction of the back-and-forth part alone is then four to six times the value that a parabola would give. A real pulse also has a steady part, and the quicker the flow rises at the start of a beat, the higher the friction.

### What is held fixed

Two questions sound alike and have opposite answers.

- *The amplitude of the pressure gradient is held.* The wall shear stress over its steady value is $|F|$. It is 0.31 in the carotid and 0.082 in the aorta, and tends to $2/\mathrm{Wo}$ (ours). This is the statement that the wall shear stress tends to zero at large Womersley numbers [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow].
- *The amplitude of the flow is held.* The wall shear stress over the Poiseuille value $8\mu U/D$ is $$
Z = \frac{\hat\tau_w}{8\mu\hat U/D} = \frac{i\,\mathrm{Wo}^2\,F}{8\,(1 - F)} ,
$$ which rises with Wo and tends to $\mathrm{Wo}/4$ in size (ours). We call $|Z|$ the *wall factor*. The angle of $Z$ is the lead of the wall shear stress over the flow.

The surveyed Reynolds numbers are measures of flow, and no pressure gradient is given with them. The second question is therefore the relevant one for both examples. Figure 3 shows the two cases side by side.

**Figure 3.** Wall shear stress against the Womersley number, for a purely oscillating flow in a tube. Left: the amplitude of the flow is held, and the value is relative to the parabolic estimate 8U/D. Right: the amplitude of the pressure gradient is held, and the value is relative to the steady flow under that gradient. Dashed lines are the two estimates and the large-Wo limit. The ring follows the slider. *Try:* move from the carotid to the aorta. The curve rises on the left and falls on the right. Blood viscosity is constant and only one harmonic is present.

### The two estimates tested

With the flow amplitude held, one harmonic, a rigid tube, and a constant viscosity (ours):

|                                              | Carotid, Wo = 6.0 | Aorta, Wo = 24.2 |
|----------------------------------------------|-------------------|------------------|
| **Exact wall factor over $8U/D$**          | **1.80**          | **6.32**         |
| Estimate $U/\delta$, as a factor over $8U/D$ | 1.51, 16% low     | 6.04, 4% low     |
| Estimate $8U/D$                            | 1, 44% low        | 1, 84% low       |
| Wall shear leads the flow by                 | 34°               | 42°              |

Here $U$ is the amplitude of the mean velocity, and the steady part of the flow is added below. The surveyed Womersley numbers, lower in the aorta than the computed one, give a factor of 4.0 to 5.4 there and 1.71 to 1.90 in the carotid (ours).

The estimate $U/\delta$ equals $\mathrm{Wo}/4$ times $8U/D$, which is exactly the large-Wo limit of the wall factor. It is the better estimate in both arteries. As a working rule for a single harmonic without a steady part (ours), $8U/D$ is within 10% of the exact value up to $\mathrm{Wo} \approx 2.9$, and $U/\delta$ from $\mathrm{Wo} \approx 10$ upwards. The carotid lies between the two ranges.

### Why the wall leads

Near the wall the fluid has little momentum and follows the pressure gradient with a short delay. The fluid near the axis has much momentum and follows late. The wall shear stress reflects the fluid near the wall. Behind the pressure gradient, the wall shear stress lags by 41° and the flow by 75° in the carotid, and by 44° and 86.5° in the aorta (ours). The wall shear stress therefore leads the flow, and it changes sign while the blood near the axis still moves forwards. The lead grows with Wo to 45° at most. In the two arteries it is 78 ms and 98 ms of the 833 ms cycle (ours).

A consequence concerns models that set $\tau_w = 8\mu U/D$ at each instant. For the oscillating part they are wrong in size and also in timing, and they reverse the wall shear stress only when the mean flow reverses.

### A flow with a steady part

Arterial flow has a mean, and the ratio of peak to mean differs between arteries. The survey states that the mean Reynolds number is typically 3 to 4 times smaller than the peak value [Williamson et al. 2024, Part 1: Literature Search], citing a study of the healthy aorta. In two models of the common carotid the pulse is weaker relative to the mean. A typical waveform with a mean of 368 and a peak of 521 mL/min [Mancini et al. 2019, Methods], the input of a simulation, has a ratio of 1.4. A model of the arterial network computes 10.76 and 6.514 mL/s [Blood flow lecture notes, Warsaw 2005, 3. Results], a ratio of 1.65. We use 3.5 for the aorta, and 1.4 and 1.65 for the carotid. These carotid values are uncertain. The two model flows have peak Reynolds numbers of 419 and 519 at 8 mm, below the surveyed 556 to 716. If the surveyed peaks belonged to these mean flows, the ratio would be 1.8 to 2.4 (ours).

The steady part gives its Poiseuille value and only the oscillating part is multiplied by $Z$, so the two shear forces add [Painter et al. 2006, The rigid tube model]. Three invented waveforms show the effect: a mean plus one harmonic, a half-sine ejection that rises to its peak in 187 ms, and a smooth ejection that rises in 83 ms. In the last two the flow between ejections is constant and sets the ratio of peak to mean. Values are relative to $8U/D$, with $U$ the peak of the total flow (ours).

| Artery and waveform   | Largest wall factor | Wall factor at peak flow | Cycle with reversed wall shear |
|-----------------------|---------------------|--------------------------|--------------------------------|
| Carotid, one harmonic | 1.24 to 1.32        | 1.15 to 1.20             | 0 to 18%                       |
| Carotid, slow rise    | 1.29 to 1.39        | 1.18 to 1.25             | 0 to 3%                        |
| Carotid, fast rise    | 1.59 to 1.79        | 1.41 to 1.56             | none                           |
| Aorta, one harmonic   | 4.80                | 3.62                     | 48%                            |
| Aorta, slow rise      | 5.36                | 4.01                     | 67%                            |
| Aorta, fast rise      | 8.25                | 6.32                     | 78%                            |

The aortic rows use Wo = 24.2. At the surveyed 15.0 to 20.6 the largest factors are 3.2 to 4.6 for the two slower waveforms and 5.3 to 7.1 for the fast one, and the factors at peak flow 2.5 to 5.5 (ours). These are results for three shapes and not bounds. Two properties of the waveform decide them.

- *The ratio of peak to mean.* A larger steady part pulls the factor towards 1 and makes a reversal less likely. With the ratios of 1.8 to 2.4 in the carotid, the largest factor would be 1.4 to 1.6 for the two slower waveforms and 1.9 to 2.2 for the fast one, and the wall shear would be reversed for up to 37% of the cycle (ours). In the aorta the one-harmonic flow itself runs backwards for 37% of it.
- *The rise time.* At large Wo, a flow that rises linearly from rest in a time $T_r$ has a largest wall shear stress of $2/\sqrt{\pi\omega T_r}$ times $\mu U/\delta$ (ours). The factor is 1 for a rise of 169 ms and 1.42 for one of 83 ms.

In the examples of the table the estimate $U/\delta$ is too high for the two slower waveforms and too low for the fast one, by at most 27% (ours). No measured rise time was available, so we do not say which waveform is closest to a real pulse.

One result needs no Womersley number. Every harmonic averages to zero over a cycle, so in a rigid tube with constant viscosity the time-averaged wall shear stress of developed flow equals the Poiseuille value of the mean flow, whatever the waveform (ours). A series of steady flows, which laboratory models with rigid walls often use instead of the pulse, is therefore right on average. At peak flow it is too low, in the aortic examples by a factor of 3.6 to 6.3 at Wo = 24.2 and 2.5 to 5.5 at the surveyed values (ours).

**Figure 4.** Flow (thin line) and wall shear stress (thick line) over one beat. Both are scaled so that a parabolic profile would make the two curves coincide. The dot marks the largest wall shear stress, and the dashed line is the estimate $U/\delta$. *Try:* switch from the fast to the slow rise at the same ratio of peak to mean. The largest wall shear falls from above the dashed line to below it. Then switch to the aorta, where the wall shear reverses for a large part of the beat although the flow of the two ejection waveforms is never negative. All waveforms are invented.

#### Friction models and measurements (research level)

**The estimate $U/\delta$ with a steady part.** At Wo = 24.2 and a ratio of 3.5 the estimate lies 26 and 13% above the largest wall shear stress of the first two waveforms and 27% below that of the third. In the carotid, at ratios of 1.4 and 1.65, it lies between 22% above and 16% below, and at 2.4 between 3% above and 31% below. For aortic ratios of 3 to 4 at Wo = 24.2, the largest factor is 4.5 to 5.8 for the two slower waveforms and 7.8 to 8.6 for the fast one (ours). One secondary source allows a ratio of about 3 in the carotid, with a time-averaged Reynolds number of 380 [Samuelsson et al. 2015, Problem setup] and a peak of up to 1200 [Samuelsson et al. 2015, Problem setup]. The wall shear stress would then be reversed for 18 to 41% of the cycle (ours).

**The pulse as a series of steady flows.** The survey reports that, for rigid models with an incompressible fluid, the Womersley number is often not considered [Williamson et al. 2024, Reynolds and Womersley Number In-Vivo]. The reason it gives is that without storage the variation of the flow rate is immaterial to the flow characteristics captured [Williamson et al. 2024, Reynolds and Womersley Number In-Vivo], so the pulse is represented by a series of steady flows [Williamson et al. 2024, Reynolds and Womersley Number In-Vivo]. In developed flow such a series gives the correct time average of the wall shear stress, but not its value at peak flow, as shown above. Rigidity removes the travelling wave and the storage, and the inertia of the blood remains. The survey itself recommends matching the Womersley number [Williamson et al. 2024, Reynolds and Womersley Number In-Vivo].

**A correction in closed form.** For large Wo the wall factor is $Z \approx i^{1/2}\,\mathrm{Wo}/4 + 3/8$. The second term brings the size to within 2% for $\mathrm{Wo} > 4$, and to 1.80 and 6.32 in the two arteries. The phase is less accurate, 7° too large at $\mathrm{Wo} = 4$ and 3° in the carotid (ours). The real part of the exact $Z$, the part in phase with the flow, is 1.50 in the carotid and 4.66 in the aorta, where the closed form gives 1.44 and 4.65. That is the ratio of viscous resistance between Womersley and Poiseuille flow at the fundamental frequency. One lumped model uses a function of this kind [A distributed lumped parameter model of blood flow, 2.5. Unsteadiness], and a model of arterial trees notes that the viscous effect can be significantly enhanced compared with that of the Poiseuille profile [Du et al. 2015, One-dimensional model of blood flow in arteries].

**A fixed profile.** One-dimensional models often assume a parabolic profile for the friction term [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’], or a flatter one, $u \propto 1 - (r/R)^\gamma$ with $\gamma = 9$ [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’]. The exponent is written $\zeta$ in cm3, which discusses the choice. A fixed exponent gives a wall shear rate of $(\gamma + 2)/4$ times $8U/D$ at every Wo, without any lead. Matching the in-phase part above would need $\gamma \approx 4$ in the carotid and $\gamma \approx 17$ in the aorta, and would then multiply the friction of the mean flow as well, where the exact factor is 1 (ours).

**The parabolic method against measurement.** The wall shear rate can be computed indirectly, from the measured speed on the axis and an assumed parabola. A 2005 chapter on ultrasound methods reports that, compared with direct measurement of the velocity gradient, the indirect method underestimates the mean and the peak-systolic shear rate [Blood flow lecture notes, Warsaw 2005, 6. Shear Stress], especially for compliant vessels [Blood flow lecture notes, Warsaw 2005, 6. Shear Stress], and that elastic arteries show a blunted profile with an exponent above 3 [Blood flow lecture notes, Warsaw 2005, 6. Shear Stress]. The direct method itself reads the gradient 0.3 mm from the wall [Blood flow lecture notes, Warsaw 2005, 6. Shear Stress], which underestimates it by about 10% [Blood flow lecture notes, Warsaw 2005, 6. Shear Stress] in an artery of 6 mm. The low peak agrees with the theory of this section. The low *mean* does not, since in developed flow a parabola gives the mean correctly. The source finds the difference mainly in compliant vessels, so the moving wall is one candidate, and undeveloped flow (§4) is another.

**The mean wall shear stress of the carotid.** Values for the same artery differ by a factor of two. The authors of that chapter observed about 1.3 Pa [Blood flow lecture notes, Warsaw 2005, 6. Shear Stress] as a mean value, a measured shear rate times an estimated viscosity. Other authors, quoted in the same volume, measured 0.83 ± 0.15 Pa [Blood flow lecture notes, Warsaw 2005, 4. Discussion], and the network model gives 0.65 Pa [Blood flow lecture notes, Warsaw 2005, 3. Results]. For developed flow the mean is $32\mu Q/(\pi D^3)$, with $Q$ the mean flow rate, so the diameter matters most. The two flow rates quoted above, 6.1 and 6.5 mL/s, give 0.43 to 0.45 Pa at the 8 mm of this series, 0.67 to 0.71 Pa at 6.9 mm, and 1.0 to 1.1 Pa at 6 mm (ours, 3.5 mPa·s). The middle value is the mean diameter [Blood flow lecture notes, Warsaw 2005, 5.2. Tissue Motion Estimation] measured by ultrasound in 33 healthy volunteers [Blood flow lecture notes, Warsaw 2005, 5.2. Tissue Motion Estimation]. The authors of the network model likewise explain the gap to the measurements by the diameters [Blood flow lecture notes, Warsaw 2005, 4. Discussion]. With the diameters of the measured group, the network model gives 1.04 Pa [Blood flow lecture notes, Warsaw 2005, 4. Discussion], above the measured 0.83. Flow and diameter can therefore produce a spread of this size, but neither is reported for the 1.3 Pa. A viscosity that increases sharply below 200 s⁻¹ [Blood flow lecture notes, Warsaw 2005, 6. Shear Stress] and flow that is not fully developed would raise the stress further. The ratio of peak to mean matters as well: the aortic 3 to 4, applied to the surveyed carotid peaks, would give only 2.9 to 5.0 mL/s and 0.20 to 0.34 Pa. Absolute values of wall shear stress in this lecture are consequences of the inputs, and the ratios are its results.

## 4. Entrance length

**In short.** Blood that enters a tube does not know its final profile at once. Friction starts at the wall and works its way to the axis while the blood travels downstream. The distance this takes is the entrance length. Faster flow and wider tubes need a longer distance. In the aorta the distance would be metres, far longer than the vessel. In the carotid it is about as long as the vessel itself. The textbook profile for steady flow is therefore never reached in the aorta, and in the carotid at best near the end of a long one, because real arteries also bend and branch.

### Steady flow

The *entrance length* $L_e$ is the length needed for the boundary layer to contain the complete cross-section [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow]. The boundary layer is the region in which friction has slowed the flow. The scaling follows from two times. Friction needs a time of order $R^2/\nu$ to reach the axis, and the blood moves a distance $U R^2/\nu$ in that time, so $L_e/D$ is proportional to Re. The constant depends on the definition. We take the point at which the speed on the axis reaches 99% of $2U$, starting from a uniform profile. Solving the boundary-layer equations in a tube gives (ours, independent of the grid to within 1%) $$
\frac{L_e}{D} = 0.0556\,\mathrm{Re} .
$$ For 95% of $2U$ the constant is 0.031. The equations assume laminar flow and a Reynolds number well above 1. At the upper aortic values the flow may not be laminar, and the formula is then only indicative.

As an approximation, we take the steady part to develop as a steady flow at the mean Reynolds number. The two parts interact near the inlet, where the equations are not linear, so the lengths are estimates. For the aorta the mean is the surveyed peak divided by 3 to 4. For the carotid it follows from the mean flow rates of §3, 6.1 and 6.5 mL/s. A flow rate $Q$ fixes the entrance length without the diameter, since $\mathrm{Re}\,D = 4Q/(\pi\nu)$ and therefore $L_e = 0.0556\cdot 4Q/(\pi\nu)$.

| Steady part (ours, except the vessel lengths) | Aorta                                 | Carotid                                                                                                                   |
|-----------------------------------------------|---------------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| Mean Reynolds number, at 32 and 8 mm          | 786 to 2279                           | 296 to 314                                                                                                                |
| Entrance length in diameters                  | 44 to 127                             | 16 to 17                                                                                                                  |
| Entrance length                               | 1.4 to 4.1 m                          | 131 to 140 mm                                                                                                             |
| Vessel length in published models             | 4.0 cm [Kim and Tithof 2025, Table 4] | 126 mm [Kim and Tithof 2025, Table 2], 17.7 cm [Kim and Tithof 2025, Table 4], and 20.8 cm [Kim and Tithof 2025, Table 4] |

The vessel lengths are parameters of one-dimensional models, copied by a review from earlier work (Kim and Tithof 2025). The ascending aorta is only 1 to 3% as long as its entrance region. The shortest carotid ends before its steady flow is developed, and the two longer ones are developed over their last 21 to 37% (ours).

In the entrance region the wall shear stress is above the Poiseuille value, because the profile is still flat and steep at the wall. It comes within 10% after a third of the entrance length (ours), well before the speed on the axis settles. With a uniform inlet profile, the steady wall shear at the end of a 40 mm aorta would be 1.9 to 2.6 times the Poiseuille value (ours).

**Figure 5.** Steady flow entering a tube with a uniform velocity, at an adjustable mean flow rate. Left: wall shear stress along the vessel, with the entrance region shaded and the vessel lengths used in models as vertical lines. At a given flow rate this curve is the same for every diameter. Right: the velocity profile at the first of these lengths, with the fully developed parabola dashed. *Try:* raise the carotid flow from 6.5 mL/s until the entrance region passes the second line. Then switch to the aorta, where the profile at the end of the vessel is almost flat. Real inlet profiles are not uniform, and both vessels are curved.

### The oscillating part

The oscillating part develops over a shorter distance. Its wall layer does not grow to the axis. It stops at a thickness of a few $\delta$, a distance of the order that friction reaches in a time $1/\omega$, and in that time the blood moves about $U/\omega$. This gives 3.0 to 3.9 cm in the carotid and 4.3 to 9.4 cm in the aorta at peak speed. These are orders of magnitude and not predictions (ours). The source of the definition above agrees that the inlet length is smaller for oscillating flow [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow], and adds the condition that Wo is above 1, since at lower values it is of the same size as in steady flow [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow].

The Womersley solution is therefore plausible for the oscillating part over most of the carotid. In the ascending aorta, whose length is at or below the estimate, it is uncertain, because $U/\omega$ is only an order of magnitude. In neither vessel does it describe the whole flow near the inlet.

#### Conventions and evidence (research level)

Published constants mix two lengths and several definitions. The definition above comes from lecture notes. Another study in the same volume requires an inlet length of at least 0.06 times the radius times a Reynolds number on the diameter [Blood flow lecture notes, Warsaw 2005, 2. Method]. With our definition the constant on the radius is twice 0.0556, about 0.11. Whether the factor of two comes from another criterion or from a confusion of radius and diameter cannot be decided from the text.

The higher wall shear near an inlet appears in patient-specific simulations. When 26 teams simulated aneurysms of a cerebral artery from the same images, the computed wall shear stress in the parent artery was 1.5 times the Poiseuille value, in the median [Valen-Sendstad et al. 2018, Inflow and Outflow Variability]. The authors conclude that the profiles there cannot be assumed to be fully developed [Valen-Sendstad et al. 2018, Inflow and Outflow Variability]. Curvature and the shape of the vessel may contribute to that ratio as well.

The lecture notes give 40 radii for a Reynolds number of 300, which is 160 mm at a diameter of 8 mm. Our constant gives 133 mm. The notes conclude that the carotid flow will never become fully developed [Blood flow lecture notes, Warsaw 2005, 2.1.1. Fully Developed Flow].

The 126 mm of the table belong to a vessel of 5.3 mm diameter, and the 177 and 208 mm to the right and left carotid of a network model, 9.5 and 8.3 mm wide (diameters ours, from the listed areas). The wall shear stress is 35% above the Poiseuille value after a tenth of the entrance length, 14% above after a quarter, and 1% above at 126 mm in the carotid, if the vessel is straight (ours).

Laboratory studies avoid the question with long tubes. In an experiment with water at a Reynolds number of 1800, after a straight smooth pipe of 120 diameters [Molochnikov et al. 2022, 1. EXPERIMENTAL EQUIPMENT AND MEASUREMENT TECHNIQUE], the measured velocity profile showed satisfactory agreement with the Poiseuille profile [Molochnikov et al. 2022, 1. EXPERIMENTAL EQUIPMENT AND MEASUREMENT TECHNIQUE]. A thesis reports an experiment with 96 diameters [Goswami 2018, thesis, Section 1.3.2 Numerical studies for steady flow] at Reynolds numbers of 500 to 2000. By our constant that suffices up to about 1700. The thesis also reports a computation of pulsating entrance flow in which the variation of the entrance length over the cycle became smaller at higher Womersley numbers [Goswami 2018, thesis, Section 1.3.3 Numerical studies for pulsatile flow]. The original papers behind the two reports of the thesis were not read for this lecture.

## 5. Uses and limits of two-dimensional models

**In short.** Flat or rotationally symmetric models are cheap and can be solved very accurately, so they are good for testing a method and for seeing one effect at a time. They fail when the real flow is three-dimensional. Behind a narrowing in an artery, the jet of blood can bend to one side even if the narrowing is almost perfectly round. A rotationally symmetric model cannot show that, however fine its grid is. Real narrowings are never perfectly round.

### Three uses

**A test case.** The solution of §2 is exact, so the error of a solver, or of a network trained on the equations, can be measured without a reference simulation. It tests the unsteady and the viscous term and the wall condition. It does *not* test the convective term, which is zero in developed flow, or the treatment of curved, branching, or moving walls. Reports of such a test should state Wo, what was held fixed, and the error of the wall shear stress separately from that of the velocity, because at large Wo the wall layer fills a small part of the section.

**An inlet condition.** A three-dimensional simulation needs a velocity profile at its inlet. A review of models of abdominal aortic aneurysms reports that most studies use flat or parabolic profiles [Ramazanli et al. 2025, 3.1. Inlet BCs], although these cannot fully capture flow reversal [Ramazanli et al. 2025, 3.1. Inlet BCs]. For an extended inlet tube, which reduces the influence of the choice, the review recommends 3 diameters for a parabolic and 10 for a flat profile [Ramazanli et al. 2025, 3.1. Inlet BCs]. With a parabolic inlet the steady part is developed from the start. The length $U/\omega$ of §4 is 1.3 to 2.9 diameters in the ascending aorta (ours), so 3 diameters may suffice for the oscillating part. With a flat inlet, 10 diameters are far less than the 44 to 127 that the steady part needs there.

**A friction law.** One-dimensional and lumped models need the wall friction from a flow they do not resolve. §3 gives it for developed flow, harmonic by harmonic.

### Assumptions and what they remove

| Assumption         | What the solution no longer shows                       | Evidence for the two arteries                                                                                                            |
|--------------------|---------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------|
| Developed flow     | Higher wall shear near an inlet or branch               | Fails in the aorta. In the carotid the speed on the axis is undeveloped over most of the length, the wall shear only near the inlet (§4) |
| Straight vessel    | Secondary flow across the section                       | Both vessels are curved or end in a branch                                                                                               |
| Rigid wall         | Travelling waves, storage of blood, changes of diameter | Waves need a model with a length (cm3)                                                                                                   |
| Axisymmetric flow  | Skewed jets, swirl, most turbulence                     | See the narrowing below                                                                                                                  |
| Plane flow         | Round jets, swirl, three-dimensional turbulence         | The jet may skew, at a threshold of its own                                                                                              |
| Constant viscosity | Shear thinning                                          | Small effect at peak flow in healthy large arteries (cm1)                                                                                |

*Curvature* changes the problem and does not only correct it. In a curved tube harmonics may no longer be added [Blood flow lecture notes, Warsaw 2005, 2.2.1. Steady flow in a curved tube], because the equations become nonlinear. In a simulation of one patient’s narrowed carotid, with water as the fluid [Mancini et al. 2019, Methods] and a constant inflow at the peak rate [Mancini et al. 2019, Methods], the flow became unstable upstream of the narrowing already [Mancini et al. 2019, General Flow Features], which the authors attribute to the curvature and the non-parabolic inflow of the internal carotid. The Reynolds number was 1380 [Mancini et al. 2019, Methods], 3.3 times the value in blood [Mancini et al. 2019, Discussion], so the result does not show that the same happens in blood (cm5).

*Wall motion* has two parts. If the inner surface is only dragged along the axis while the radius is constant [Painter et al. 2006, Flow in an elastic tube], flow and wall shear are closely approximated by the rigid-tube expressions [Painter et al. 2006, Flow in an elastic tube]. Widening of the artery is not covered by that result, and neither are waves. One laboratory comparison attributes a 61% over-estimate of the largest relative wall shear stress at peak systole [Williamson et al. 2024, Background] to the rigid wall, as reported by the survey. cm5 discusses how far that number can be used.

### Plane channel, axisymmetric tube, and real narrowing

Three models of a narrowed artery, or stenosis, are often called idealised, and they fail at different points.

**Plane channel.** At half the width a channel loses 50% of its area and a tube 75%, so the speed rises twice and four times (§1). Without friction, the pressure plus $\tfrac12\rho U^2$ stays constant along the flow (*Bernoulli’s equation*, standard background). Speeding the blood up from $U$ to $mU$ therefore costs $(m^2 - 1)\cdot\tfrac12\rho U^2$, which is 3 units for $m = 2$ and 15 for $m = 4$. For the carotid at $U = 0.23$ m/s that is 0.6 and 3.1 mmHg (ours). A plane channel computed over its full height can also develop a jet that bends to one side (standard background, not read for this lecture). Its threshold differs from that of a tube and does not carry over.

**Axisymmetric tube.** It has the right areas and imposes symmetry. It is solved in the two coordinates $r$ and $z$ and is the standard idealised stenosis. Whether the true flow keeps this symmetry is a question of stability. A steady flow is *stable* if small disturbances die out, and *unstable* if they grow until the flow changes into another one. The equations can have two stable flows at the same Reynolds number, and the starting state then decides which one appears. An axisymmetric model cannot test this.

For a round stenosis that removes 75% of the area, in steady flow with a parabolic inlet profile [Samuelsson et al. 2015, Problem setup], one study finds two groups of stable solutions at the same Reynolds number [Samuelsson et al. 2015, IV. CONCLUSION]. In one the jet is symmetric and in the other it is skewed to one side. Both exist from Re = 390 to Re = 713 [Samuelsson et al. 2015, IV. CONCLUSION], and above 713 the symmetric one is unstable. The surveyed peak Reynolds numbers of the healthy carotid, 556 to 716, lie in or near this range, and the mean values of §4, about 300, lie below it. The comparison is only indicative, because the computations are for steady flow, one smooth shape, and one degree of narrowing.

**Asymmetric stenosis.** An earlier three-dimensional simulation of the same shape found laminar flow behind a symmetric stenosis at Re = 500 and 1000 [Varghese et al. 2007, abstract, Abstract]. With the throat displaced by 5% of the diameter [Varghese et al. 2007, abstract, Abstract], the flow at Re = 1000 became turbulent about five diameters downstream [Varghese et al. 2007, abstract, Abstract]. The authors of the stability study conclude that real stenoses are always asymmetric and likely to be more turbulent than simulations suggest [Samuelsson et al. 2015, IV. CONCLUSION].

The practical conclusion depends on the quantity of interest. An axisymmetric model can show how speed and wall shear grow in a smooth throat. It should not be used for the flow behind the throat at Reynolds numbers of a few hundred and above for a narrowing of this degree. The pressure drop of a stenosis and the transitional flow behind it are treated in cm5.

#### Inlet profiles and the symmetric stenosis (research level)

**Inlet profiles.** Among 26 teams that simulated aneurysms of a cerebral artery from the same images, the choice was almost evenly divided between plug and developed profiles [Valen-Sendstad et al. 2018, Inflow and Outflow Variability]. One team’s outlying wall shear stress appears to come from a plug profile with a short inlet length [Valen-Sendstad et al. 2018, Outlier and/or Inconsistent Data]. Another team with the same choice had unusually low values [Valen-Sendstad et al. 2018, Outlier and/or Inconsistent Data], so the cause is not certain.

**The symmetric stenosis.** In the stability study the skewed jet itself oscillates from Re = 417 [Samuelsson et al. 2015, IV. CONCLUSION] and shows bursts of turbulence from about 525 [Samuelsson et al. 2015, IV. CONCLUSION]. If the throat is displaced by only 0.27% of the diameter, the limit of 713 falls to 350 [Samuelsson et al. 2015, IV. CONCLUSION].

The laminar result at Re = 1000 does not fit the stability limit of 713. The later authors, who adopted the geometry of the earlier study [Samuelsson et al. 2015, Problem setup], suggest that the earlier simulation was not run long enough for the instability to grow [Samuelsson et al. 2015, Discussion]. A third computation puts the upper limit at 722, which agrees with 713. The lower ends do not agree. The stability study finds 390, and reports 580 for the third computation [Samuelsson et al. 2015, Discussion], which it attributes to the different starting states [Samuelsson et al. 2015, Discussion]. A review gives 690 to 722 [Molochnikov et al. 2022, Flow Structure and Transition to Local Turbulence Downstream of an Asymmetric Narrowing t…] for that computation. The difference between 580 and 690 could not be resolved from the available texts.

A steady, symmetric, grid-converged solution can thus still be one that nature does not select. Grid refinement does not detect this, whereas a small asymmetric disturbance and a long run in three dimensions can.

## 6. Values and their sources

**In short.** The numbers of this lecture come from several studies and do not describe one person. Some were measured in people, some were assumed, and some were copied from earlier models. The waveforms are invented.

The survey (Williamson et al. 2024), the review of one-dimensional models (Kim and Tithof 2025), and the 2005 chapter on ultrasound (Blood flow lecture notes, Warsaw 2005) are the main sources of the numerical inputs. The inputs come from different studies and do not describe one individual. No measured waveform was available, so the three waveforms of §3 are invented.

#### Table of values (research level)

| Quantity                                     | Value                          | Population or model                                                   | Source and status                                             |
|----------------------------------------------|--------------------------------|-----------------------------------------------------------------------|---------------------------------------------------------------|
| Diameter, ascending aorta and common carotid | 32.0 and 8.00 mm               | arteries at rest, chosen for laboratory models                        | survey, each from one cited paper, as in cm1                  |
| Diameter, common carotid                     | 6.9 mm, SD 0.66 mm             | 33 healthy volunteers, 50 segments                                    | measured, ultrasound, 2005 volume                             |
| Peak Reynolds number                         | 3144 to 6836, and 556 to 716   | in-vivo studies                                                       | survey                                                        |
| Womersley number                             | 15.0 to 20.6, and 5.66 to 6.46 | in-vivo studies                                                       | survey                                                        |
| Peak over mean flow, aorta                   | 3 to 4                         | healthy aorta, from the title of the cited study                      | survey, citing another paper                                  |
| Mean and peak flow, common carotid           | 6.13 and 8.68 mL/s             | typical waveform, subjects not stated                                 | input of a simulation (Mancini et al. 2019)                   |
| Mean and peak flow, common carotid           | 6.51 and 10.76 mL/s            | model of the arterial network                                         | computed, 2005 volume                                         |
| Density, viscosity, heart rate               | 1060 kg/m³, 3.5 mPa·s, 1.2 Hz  | illustrative adult at rest                                            | values of cm1, assumed constant                               |
| Length, common carotid                       | 126, 177, and 208 mm           | parameters of one-dimensional models, vessels of 5.3, 9.5, and 8.3 mm | copied by a review                                            |
| Length, ascending aorta                      | 4.0 cm                         | parameter of a one-dimensional model                                  | copied by a review                                            |
| Mean wall shear stress, common carotid       | about 1.3 Pa                   | subjects not stated in the passage                                    | measured shear rate times an estimated viscosity, 2005 volume |
| Mean wall shear stress, common carotid       | 0.83 ± 0.15 Pa, and 0.65 Pa    | subjects not stated, and network model                                | measured by other authors, and computed, 2005 volume          |
| Profile exponent $\gamma$                    | 9                              | not stated                                                            | copied by a review                                            |
| Wall factors, entrance constant              | 1.80, 6.32, and 0.0556         | rigid straight tube                                                   | computed for this lecture                                     |
| Waveforms of §3                              | three shapes                   | invented                                                              | no measured waveform was used                                 |

## 7. Summary and defaults

**In short.** The exact solutions for straight tubes show how friction, inertia, and the pulse share the work. Use them to test a method and to set an inlet. In the neck artery and the aorta, do not assume a parabola during the beat. Do not trust a symmetric model for the flow behind a narrowing.

- **Steady part.** Use the tube, $\tau_w = 8\mu U/D$. A plane channel of the same width and speed gives 25% less wall stress. For developed flow in a rigid tube with constant viscosity this formula is exact for the time average in pulsating flow too.
- **Oscillating part.** State what is held fixed. At a given flow amplitude the wall shear stress is 1.80 times $8\mu U/D$ in the carotid and 6.32 times in the aorta, for the oscillating part alone, one harmonic, and a rigid tube. The surveyed aortic Womersley numbers give 4.0 to 5.4.
- **Estimates.** For a single harmonic without a steady part, $8U/D$ up to $\mathrm{Wo} \approx 2.9$, $U/\delta$ from $\mathrm{Wo} \approx 10$, and the exact factor in between. With a steady part and higher harmonics, $U/\delta$ is a rough estimate, too high for slow rises of the flow and too low for fast ones. State the waveform with any such factor.
- **Timing.** The wall shear stress leads the flow by up to 45°. A model with $\tau_w \propto U$ at each instant misses this.
- **Entrance length.** $0.0556\,\mathrm{Re}\,D$ for the steady part, with the mean Reynolds number, and of order $U/\omega$ for the oscillating part. For the steady part only the flow rate matters. The ascending aorta is never developed. In the carotid the length is 131 to 140 mm, so the steady part is developed at best near the end of a long one.
- **Two-dimensional models.** A good test case, a possible inlet condition, and a source of friction laws. An axisymmetric model cannot show the loss of symmetry behind a stenosis, and grid refinement does not reveal the omission. A plane channel can lose its symmetry, but its threshold does not carry over to a tube.

## 8. Open questions

- **Measured against ideal profiles.** How close the Womersley profile comes to measured profiles in the two arteries at their own Wo. One report describes carotid profiles measured with ultrasound in words: parabolic in diastole and early systole, and flat at the systolic peak [Blood flow lecture notes, Warsaw 2005, 3.1. In vivo Test], with higher speeds near the wall than in the centre in some particular conditions, such as the deceleration [Blood flow lecture notes, Warsaw 2005, 3.1. In vivo Test]. The flattening at peak flow agrees with §2. The last observation does not. In a straight rigid tube the blood near the wall slows first, so the profile becomes more pointed during deceleration. With the waveforms of §3 in the carotid, the speed on the axis is 1.6 to 1.8 times the mean at peak flow and 2.2 to 3.4 times at the end of the deceleration, and it is the largest speed throughout (ours). Curvature, undeveloped flow, and the moving wall are candidates for the difference. The report gives no Womersley number, so no comparison in numbers is possible.
- **The mean wall shear stress in the carotid.** Whether the measured value equals the Poiseuille value when the flow rate and the diameter are known for the same vessel. Differences in these two inputs can produce most of the spread between studies (§3). Undeveloped flow, curvature, shear thinning, and the moving wall are candidates for what remains.
- **The rise time of the flow.** Which of the wall factors of §3 applies to a real pulse. This needs measured waveforms in both arteries.
- **A friction law with the right limits.** How one-dimensional models can use a factor near 1 for the mean flow and Wo-dependent factors for the harmonics at acceptable cost (cm3).
- **Symmetry breaking in pulsating flow.** The thresholds of §5 are for steady flow. The authors of the stability study ask for work under more realistic conditions, such as a pulsating inlet [Samuelsson et al. 2015, IV. CONCLUSION].

## 9. Check yourself

1.  The pressure gradient in a large artery changes sign. Which part of the section reverses first, and why?
2.  A tube and a plane channel are both narrowed to half their width at the same flow rate. By what factor does the mean speed rise in each?
3.  A tube and a channel have the same width and the same mean speed in steady flow. Which has the higher wall shear stress, and by how much?
4.  Does the wall shear stress rise or fall with the Womersley number?
5.  Which of the two estimates, $8U/D$ or $U/\delta$, is better in the carotid at $\mathrm{Wo} = 6.0$, and how far is it from the exact value?
6.  Suppose a carotid model is 126 mm long and has a diameter of 8 mm and a mean Reynolds number of 200. How long is the entrance region of the steady part, and is the flow at the outlet developed?
7.  A study compares a flow at $\mathrm{Wo} = 15$ with one at $\mathrm{Wo} = 0.2$, at the same radius of 10 mm, heart rate of 1.2 Hz, density, and pressure gradient of 1000 Pa/m, and calls the second an arteriole. What else differs between the two flows?

Answers

1.  The part near the wall. Friction has kept its momentum small, so the pressure gradient turns it around sooner. The core has more momentum and follows later (§2 and §3).
2.  Four times in the tube and twice in the channel, because the area of a tube goes with the square of its diameter (§1).
3.  The tube, by a factor of 4/3 (§1).
4.  The question is incomplete. It falls if the amplitude of the pressure gradient is held, and rises if the amplitude of the flow is held (§3).
5.  $U/\delta$, which is 16% low. $8U/D$ is 44% low. Both hold for one harmonic without a steady part (§3).
6.  $0.0556 \times 200 \times 8$ mm, about 89 mm. The flow is developed only in the last 37 mm, if the vessel is straight. The flow rates of §4 correspond to a Reynolds number of about 300 at this diameter, and the entrance length is then longer than the model (§4).
7.  The viscosity. At a fixed radius and frequency, Wo falls from 15 to 0.2 only if the viscosity rises 5,625 times, to about 20 Pa·s. With the same blood, $\mathrm{Wo} = 0.2$ belongs to a radius of 0.13 mm. At a pressure gradient of amplitude 1000 Pa/m, the value of the study, its wall shear stress is then 0.067 Pa, against 0.65 Pa in the large tube (ours).

## References

- A distributed lumped parameter model of blood flow. A distributed lumped parameter model of blood flow. https://pmc.ncbi.nlm.nih.gov/articles/PMC7725998/
- Blood flow lecture notes, Warsaw 2005. 6 LECTURE NOTES. http://bluebox.ippt.pan.pl/~tkowale/bf2005/bf2005_book.pdf
- Du et al. 2015. Outflow Boundary Conditions for Blood Flow in Arterial Trees. https://pmc.ncbi.nlm.nih.gov/articles/PMC4441455/
- Goswami 2018, thesis. Numerical Study of Pulsatile Flow through Stenosed Artery. http://20.198.91.3:8080/jspui/bitstream/123456789/514/1/PhD%20THESIS.pdf
- Kim and Tithof 2025. One-dimensional modeling of blood flow: A comprehensive yet concise review. https://arxiv.org/abs/2508.18484
- Mancini et al. 2019. High-Frequency Fluctuations in Post-stenotic Patient Specific Carotid Stenosis Fluid Dynamics: A Computational Fluid Dynamics Strategy Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC6527791/
- Molochnikov et al. 2022. Flow Structure and Transition to Local Turbulence Downstream of an Asymmetric Narrowing that Imitates Arterial Stenosis. https://link.springer.com/content/pdf/10.1134/S0015462822602303.pdf
- Painter et al. 2006. Pulsatile blood flow, shear force, energy dissipation and Murray's Law. https://pmc.ncbi.nlm.nih.gov/articles/PMC1590016/
- Ramazanli et al. 2025. Modeling Techniques and Boundary Conditions in Abdominal Aortic Aneurysm Analysis: Latest Developments in Simulation and Integration of Machine Learning and Data-Driven Approaches. https://pmc.ncbi.nlm.nih.gov/articles/PMC12108684/
- Samuelsson et al. 2015. Breaking axi-symmetry in stenotic flow lowers the critical transition Reynolds number. https://mpj1001.user.srcf.net/papers/PoF_Samuelson_Tam_Juniper.pdf
- Valen-Sendstad et al. 2018. Real-World Variability in the Prediction of Intracranial Aneurysm Wall Shear Stress: The 2015 International Aneurysm CFD Challenge. https://pmc.ncbi.nlm.nih.gov/articles/PMC6290689/
- Varghese et al. 2007, abstract. Direct numerical simulation of stenotic flows. Part 1. Steady flow. https://experts.illinois.edu/en/publications/direct-numerical-simulation-of-stenotic-flows-part-1-steady-flow/
- Williamson et al. 2024. Literature Survey for In-Vivo Reynolds and Womersley Numbers of Various Arteries and Implications for Compliant In-Vitro Modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC11319390/
