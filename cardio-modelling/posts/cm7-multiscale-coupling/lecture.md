# Multiscale coupling, the whole heart, growth, and remodelling

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm7-multiscale-coupling/ · Version 0.7 (2026-12-14) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. This lecture builds on cm1 and cm2. cm3 (waves), cm5 (outlets and added mass), and cm6 (muscle) are helpful.*

## Introduction

A detailed model covers only a part of the circulation. A three-dimensional model of the aorta ends at cut surfaces, and a model of the ventricular wall needs a pressure inside the cavity. What lies outside is usually described by a lumped-parameter model, with one pressure per compartment. The joined model is called multiscale. It can fail at the joint although each part is correct by itself.

This lecture asks how models of different dimension and different physics are joined into one heart and circulation, what must be matched at each interface, and what changes when the model must also describe months of growth and remodelling. Three time scales appear: milliseconds for the exchange between two solvers, seconds to a minute until the heartbeat repeats itself, and months for growth.

The running example is the illustrative adult at rest of cm1 and cm2.

| Quantity                             | Value                                                                                                                                                                                                                                                   | Origin                                                                                                                      |
|--------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------|
| Heart rate, period                   | 1.2 Hz, 0.833 s                                                                                                                                                                                                                                         | cm1                                                                                                                         |
| Flow into the ascending aorta        | 70 mL in 0.30 s, half sine, peak 367 mL/s                                                                                                                                                                                                               | cm2, idealised                                                                                                              |
| Ascending aorta                      | 32 mm, pulse wave speed 5 m/s                                                                                                                                                                                                                           | cm1. The speed is a round value, measured between the carotid and the femoral artery and reported second-hand (cm3)         |
| Segment resolved in three dimensions | 5 cm long                                                                                                                                                                                                                                               | Our choice                                                                                                                  |
| Arterial resistance and compliance   | 0.95 mmHg·s/mL distal, 0.05 proximal, 1.5 mL/mmHg                                                                                                                                                                                                       | cm2                                                                                                                         |
| Left ventricle                       | 2.00 [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…] and 0.06 mmHg/mL [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…] | Copied by the source from a reference that the version read here does not identify, population unknown (Tlałka et al. 2024) |

**Overview.** §1 states what is exchanged at an interface and what is lost there. §2 treats the exchange in time, with an example that fails above a certain time step. §3 compares zero-dimensional, one-dimensional, and closed-loop surroundings for a three-dimensional region. §4 connects a ventricle to a closed circulation and asks when the result is periodic. §5 assembles the whole heart, and §6 adds the fast regulation of pressure. §7 and §8 ask how a wall adapts to a lasting load and whether the adaptation ends, and §9 lists parameter values.

**Related lectures.** cm2 derives the circuit elements and the elastance model. cm3 owns the one-dimensional equations and the conditions at vessel junctions. cm5 treats three-dimensional flow, the moving wall, and the instability of outlets with inflow. cm6 describes the muscle. Linear solvers and discretisation belong to cm8, calibration to cm9, and verification to cm10.

## Background

*Standard background, stated here without a source read for this lecture.*

**Dimension of a model.** A 3D model gives velocity $\boldsymbol u$ and pressure $p$ at every point of a region. A 1D model gives the flow rate $Q$, the mean pressure, and the cross-sectional area along a vessel. A 0D model gives one pressure and one flow per compartment, as functions of time.

**Explicit and implicit steps.** A time step of size $\Delta t$ leads from time $t_n$ to $t_{n+1}$. An explicit method uses known values at $t_n$ on the right-hand side. An implicit method uses the unknown values at $t_{n+1}$ and has to solve for them (explicit and implicit methods). If each step multiplies an error by a factor whose size exceeds 1, the method is unstable.

**Conditions at a boundary.** A boundary condition that prescribes the velocity is called a Dirichlet condition. One that prescribes the traction, here mostly the pressure, is the Neumann condition of the flow equations. A coupling in which one side receives the velocity and the other the traction is called Dirichlet–Neumann.

**Heartbeat.** Blood passes from the right heart through the lungs to the left heart and from there through the body. Each ventricle has an inlet valve (tricuspid on the right, mitral on the left) and an outlet valve (pulmonary and aortic). A beat has four phases: filling, contraction with all valves of the chamber closed (isovolumetric), ejection, and relaxation with closed valves. Contraction and ejection form systole, relaxation and filling diastole. Pressure plotted against volume gives a closed pressure–volume loop, whose area is the work of the beat (cm2).

**Elastance.** The ventricular pressure is $p_{lv} = E(t)\,(V - V_0)$, with the volume $V$, the volume $V_0$ at zero pressure, and an elastance $E(t)$ that rises and falls once per beat (cm2).

**Stress in a wall.** In a thin-walled sphere of radius $r$ and wall thickness $h$ under the pressure $p$, the mean stress in the wall is $\sigma = p\,r/(2h)$, valid for $h \ll r$. In a long thin cylinder the circumferential stress is $p\,r/h$.

**Stretch.** The stretch $\lambda$ is the current length of a fibre divided by a reference length. The reference is a choice (cm6).

**Constituents of a wall.** Collagen forms stiff fibres that are renewed throughout life. Elastin is a soft elastic network, formed early in life and hardly renewed. Muscle cells are hardly replaced, but the proteins inside them are. The stretch at which cells deposit new fibres is called the preferred stretch.

## 1. What crosses an interface

**In short.** Two models meet at a cut through a vessel or at the surface of a heart chamber. The blood that leaves one model must enter the other, and both must agree on the pressure. Each side can therefore be told only one of the two quantities and must return the other. A detailed model also knows how the flow is distributed over the cut, which a simple model does not. This missing information has to be assumed, and some energy of motion gets lost in the account.

### Two quantities, one condition per side

At a cut $\Gamma$ a 3D model has a whole field of velocities and tractions. A 0D model has two numbers. They are joined through averages:

$$
Q = \int_\Gamma \boldsymbol u\cdot\boldsymbol n\,\mathrm dA, \qquad \bar p = \frac1A\int_\Gamma p\,\mathrm dA .
$$

Conservation of mass requires the same $Q$ on both sides. The balance of force requires the same pressure, in a sense made precise below. As long as the blood moves more slowly than the pulse wave (cm3), which is the usual case, one condition has to be set for each side [Shi et al. 2011, Multi-scale modelling]. If the circuit prescribes the pressure, the 3D model returns the flow, and the reverse. In one study of the filling of the left ventricle [Shi et al. 2011, Multi-scale modelling], the circuit supplied the pressure and the 3D model the flow [Shi et al. 2011, Multi-scale modelling].

### The missing distribution

A flow rate says nothing about the velocity profile, so it is insufficient as a condition for a 2D or 3D model [Shi et al. 2011, Multi-scale modelling]. The condition is called defective. It can be completed in three ways:

- assume a profile, for which the oscillating profile of a long tube (cm4) is considered admissible [Shi et al. 2011, Multi-scale modelling],
- enforce the flow rate with a Lagrange multiplier, one of two published approaches [Shi et al. 2011, Multi-scale modelling], which then acts as a uniform traction,
- prescribe the mean pressure as a uniform traction and let the profile develop (Shi et al. 2011).

The third way is the usual one at outlets. It assumes nothing about the profile, and its consequences for inflow are described in cm5.

### Static or total pressure

Multiplying the momentum equation by the velocity shows which power a 3D region passes through the cut. For a uniform pressure it is

$$
P = \int_\Gamma \left(p + \tfrac12\rho|\boldsymbol u|^2\right)\boldsymbol u\cdot\boldsymbol n\,\mathrm dA = Q\left(\bar p + \alpha_k\,\tfrac12\rho U^2\right), \qquad U = Q/A .
$$

The second form assumes a velocity normal to the cut and leaves out the small work of the viscous stresses. The factor $\alpha_k = \frac1A\int_\Gamma (u_n/U)^3\,\mathrm dA$, with the normal velocity $u_n$, describes the profile. It is 1 for a flat and 2 for a parabolic one (ours). A compartment of a circuit has no kinetic energy and accounts for the power $Q\,\bar p$. If the static pressures agree, the term with $U^2$ leaves the 3D region and enters nothing. If the total pressures agree, $\bar p_{0D} = \bar p + \alpha_k\tfrac12\rho U^2$, the power is preserved.

| Cut, at a peak flow of 367 mL/s | Mean speed $U$ | $\tfrac12\rho U^2$, flat profile |
|---------------------------------|--------------------|-----------------------|
| Ascending aorta, 32 mm          | 0.46 m/s           | 0.83 mmHg             |
| The same flow through 16 mm     | 1.82 m/s           | 13.2 mmHg             |

Kinetic term at an interface (ours). Halving the diameter multiplies it by 16.

In the wide healthy aorta the difference is about 1% of the arterial pressure and can be neglected. At a narrow cut it cannot. Both choices describe a physical situation. Blood that flows from a wide reservoir into a vessel loses static pressure as it speeds up, so the *total* pressure of the reservoir belongs at the inlet. Blood that flows out into a wide space dissipates its kinetic energy there, so the *static* pressure belongs at the outlet. One model of a surgical conduit made this distinction, with the total pressure upstream [Shi et al. 2011, Multi-scale modelling] and the static pressure downstream [Shi et al. 2011, Multi-scale modelling]. The better remedy is a cut at a wide and straight part of the vessel.

### Interfaces with tissue

A heart chamber meets the circuit at the inner surface of its wall. The circuit usually sees the wall only through the volume $V$ of the cavity, and the wall sees the blood as a spatially uniform pressure [Brown et al. 2025, Section 5.2 Mechanical boundary conditions]. The pair of coupling variables is then volume, or its rate, and pressure [Brown et al. 2025, Section 6.3 Circulatory dynamics]:

$$
\frac{\mathrm dV(\boldsymbol d)}{\mathrm dt} = Q_{\mathrm{in}}(p) - Q_{\mathrm{out}}(p),
$$

where $\boldsymbol d$ is the displacement of the wall. The mass balance of the chamber [Inverse analysis of a 3D–0D closed-loop model, 3D–0D coupled cardiovascular forward model, ‘Coupling conditions’] is the coupling condition, and the unknown $p$ is what enforces it. While all valves of the chamber are closed, the right-hand side is zero. No circuit element then determines the pressure. It takes whatever value keeps the volume constant, which is the role of a Lagrange multiplier.

## 2. Exchange in time

**In short.** Two programs can be run in turn. The flow program computes a flow, the circuit program answers with a pressure, and this pressure is used in the next step. The answer is then always one step late. If the step is too long, the flow overshoots, the pressure corrects too strongly in the opposite direction, and the calculation fails. Solving for both at once removes this limit. It does not remove the error of a long step.

### An example that can be run by hand

Let a rigid segment of the ascending aorta stand in for the 3D model. Only its inertance $L_3$ and its resistance $R_3$ matter for the total flow:

$$
L_3\frac{\mathrm dQ}{\mathrm dt} + R_3 Q = p_{\mathrm{in}} - p_{\mathrm{out}}, \qquad p_{\mathrm{out}} = Z_c Q + p_C .
$$

The right part is the three-element Windkessel of cm2, with its proximal resistance $Z_c$ and the pressure $p_C$ of the compliance $C$. For 5 cm of a 32 mm vessel, $L_3 = \rho\ell/A = 0.0005$ mmHg·s²/mL. The resistance is small, and 0.001 mmHg·s/mL is our choice. $Z_c$ is 0.05 mmHg·s/mL.

The inlet pressure is given, and the segment is advanced with an implicit (backward Euler) step. It remains to decide which $p_{\mathrm{out}}$ it receives.

*Explicit coupling* uses the value of the previous step, $p_{\mathrm{out}} = Z_cQ^n + p_C^n$. Neglect the compliance for the moment, so that $p_C$ is constant. An error in the flow then develops without driving pressure, $L_3(Q^{n+1} - Q^n)/\Delta t + R_3Q^{n+1} = -Z_cQ^n$. Solving for $Q^{n+1}/Q^n$ gives the factor per step

$$
g = \frac{L_3/\Delta t - Z_c}{L_3/\Delta t + R_3}.
$$

| $\Delta t$ | $L_3/\Delta t$ | $g$ | Behaviour of an error |
|---------|---------|---------|-----------------------|
| 5 ms    | 0.100   | 0.50    | Decays                |
| 10 ms   | 0.050   | 0.00    | Removed at once       |
| 15 ms   | 0.033   | −0.49   | Oscillates and decays |
| 30 ms   | 0.017   | −1.89   | Oscillates and grows  |

Explicit coupling without the compliance (ours).

*Implicit coupling* uses $p_{\mathrm{out}} = Z_cQ^{n+1} + p_C^{n+1}$. The resistance of the circuit joins the denominator, $g = (L_3/\Delta t)/(L_3/\Delta t + R_3 + Z_c)$, which lies between 0 and 1 for every step.

### The step limit

Setting $g = -1$ gives $\Delta t < 2L_3/(Z_c - R_3)$ for $Z_c > R_3$, here 20.4 ms, and no limit for $Z_c \le R_3$. This second statement holds only without the compliance. With it (ours, distal resistance neglected),

$$
\Delta t_{\max} = C\left[-(Z_c - R_3) + \sqrt{(Z_c - R_3)^2 + 4L_3/C}\,\right].
$$

For the example this is 18.2 ms, and simulations on both sides of the limit confirm the value (Figure 1). For $Z_c = R_3$ the limit is $2\sqrt{L_3C} = 55$ ms. Three consequences follow.

- *The limit has a physical meaning.* If $Z_c = \rho c/A$ is the characteristic impedance of the same vessel and $R_3 \approx 0$, then $2L_3/Z_c = 2\ell/c$. This is the time a pulse wave needs to travel through the segment and back, here 20 ms. A segment of 1 cm allows only about 4 ms.
- *A resistive outlet is worse.* If the outlet is a pure resistance of 1.0 mmHg·s/mL, the whole arterial resistance, the limit falls to 1.0 ms.
- *Inertia inside helps and resistance outside harms.* This is the reverse of the added-mass problem in cm5. There the fluid load is proportional to the acceleration of the wall, so that the step size cancels. Here the load is proportional to the flow, and a short enough step always works as long as $L_3 > 0$.

The numbers belong to this arrangement: a rigid region with a given inlet pressure, a backward Euler step, and an outlet pressure from the previous step. Extrapolating the outlet pressure from the last two steps lowers the limit from 18 to 6 ms. If the *inflow* is prescribed and there is one outlet, the outlet flow is fixed and this instability cannot occur. With several outlets it acts on the division of the flow. If the exchange is reversed, so that the circuit returns the flow and the 3D model the pressure, short steps are the unstable ones (ours).

**Figure 1.** Explicit coupling fails above a step that the segment and the outlet determine. *Try:* raise the time step in the explicit scheme until the flow starts to alternate and then diverges, and switch to the implicit scheme at the same step. Then shorten the segment. The exact solution is known, because the inlet pressure was computed from it. A rigid segment without spatial resolution and with a given inlet pressure stands in for the 3D model.

### Accuracy before stability

The stable range is not the accurate range. The table compares both schemes with the exact solution of the equations.

| $\Delta t$ | Explicit | Implicit |
|---------|----------|----------|
| 1 ms    | 0.4%     | 0.2%     |
| 5 ms    | 1.8%     | 0.9%     |
| 10 ms   | 3.7%     | 1.7%     |
| 15 ms   | 5.9%     | 2.4%     |

Error of the flow in per cent of its peak, root mean square over twelve beats (ours). The average includes diastole, when the flow is zero. During ejection alone the explicit values are about 1.6 times and the implicit ones about 1.4 times as large.

Up to about 10 ms both errors grow in proportion to the step. Close to its limit the explicit one grows faster, to 13% at 18 ms. The largest momentary errors occur where the ejection starts and stops abruptly. At 5 ms they are about 5% of the peak in both schemes. Implicit coupling thus removes the limit and, in this example, about half of the average error. Up to a step of 5 ms it does not reduce the largest momentary error. The error of the first-order step remains.

### Three ways to be implicit

*Monolithic.* All unknowns are solved together. For a 0D model connected to several outlets [Hirschvogel et al. 2024, Section 2.3 Preconditioning and Linear Solution, ‘2.3.1 Schur Complement Preconditioner S…], the matrix acquires entries between boundaries that are far apart, which the linear solver has to handle (cm8). A published model of all four heart chambers [Inverse analysis of a 3D–0D closed-loop model, Introduction] with a closed circuit is solved with one monolithic Newton–Raphson scheme [Inverse analysis of a 3D–0D closed-loop model, 3D–0D coupled cardiovascular forward model, ‘Discretization and solution’].

*Condensed.* The circuit is eliminated. At the level of one step it is a linear relation $p_{\mathrm{out}} = a\,Q^{n+1} + b$, and the number $a$ is added to the outlet of the 3D model. The circuit’s stiffness contribution is condensed into the fluid matrix [Hirschvogel et al. 2024, Section 1 Introduction]. The pressure and velocity at the outlet then remain unknowns of the solution [Vignon-Clementel et al. 2006, 2.4.2. Impedance boundary condition]. The authors of this approach report that implicit coupling improves convergence, above all with several outlets [Vignon-Clementel et al. 2006, 1. Introduction]. This is experience and not a measurement.

*Repeated exchange.* The two programs are called several times within a step until the pressure no longer changes. The result of one exchange is the input of the next, which is a fixed-point iteration. One exchange multiplies the error of the pressure by about $-Z_c\Delta t/(L_3 + R_3\Delta t)$. In the example this has a size below 1 only for $\Delta t < L_3/(Z_c - R_3)$, *half* the limit of explicit coupling, or 9.1 ms with the compliance. At 10 ms the single explicit exchange is stable, and the repeated exchange diverges (ours). Applying only half of each correction, the relaxation of cm5, repairs the example up to 23.9 ms.

With a 0D partner the condensed form costs little, because the circuit reduces to two numbers per outlet, or to a small matrix and a vector if it connects the outlets. With valves these are recomputed in each iteration.

#### Other schemes and arrangements (research level)

| Step of the segment, outlet pressure         | Limit with compliance | Without |
|----------------------------------------------|-----------------------|---------|
| Backward Euler, old value (the example)      | 18.2 ms               | 20.4 ms |
| Trapezoidal, old value                       | 17.9 ms               | 20.0 ms |
| Forward Euler, old value                     | 17.6 ms               | 19.6 ms |
| Second-order backward differences, old value | 33.3 ms               | 40.8 ms |
| Backward Euler, extrapolated value           | 6.4 ms                | 6.7 ms  |

Limit of one explicit exchange per step, for the segment and circuit of the example (ours). The compliance is always advanced implicitly.

**Relaxation.** With the share $\omega_r$ of each correction, one repeated exchange multiplies the error by $1 - \omega_r\,[1 + Z_c\Delta t/(L_3 + R_3\Delta t)]$, here without the compliance. Its size must stay below 1.

**Reversed exchange.** The circuit receives the old pressure $p^n$ and returns $Q^{n+1} = (p^n - p_C)/Z_c$, and the segment returns the new pressure. Without the compliance the step matrix has the eigenvalue $-1$ at the same step $2L_3/(Z_c - R_3)$. Now the exchange is stable above this value and unstable below it, as in the added-mass problem.

**Given inflow, two outlets.** The inlet pressure adjusts so that the flows of both branches add up to the inflow. Only a disturbance that moves flow from one branch to the other remains. It obeys the equation of the example with the sums of both inertances, resistances, and impedances, so the limit without compliance is twice the sum of the $L_3$ divided by the sum of the $Z_c - R_3$.

## 3. What to place around a three-dimensional region

**In short.** The surroundings of a detailed region can be a given pressure, a small circuit at each outlet, a model with travelling waves, or a closed circulation with a heart. Each step answers one more question. The small circuit lets the flow distribute itself according to the demand of the organs. The wave model lets the pulse leave the region without an artificial echo. The closed circulation lets the heart react.

All surroundings can be written as one relation between the pressure and the flow at the cut:

$$
p_{\mathrm{out}}(t) = \underbrace{Z\,Q(t)}_{\text{immediate}} + \underbrace{p_{\mathrm{past}}(t)}_{\text{history of the same cut}} + \underbrace{p_{\mathrm{others}}(t)}_{\text{other cuts and the heart}} .
$$

| Surroundings   | $Z$ | $p_{\mathrm{past}}$                    | $p_{\mathrm{others}}$                     | What it adds                    |
|----------------|---------|----------------------------|-----------------------------|---------------------------------|
| Given pressure | 0       | 0                          | Prescribed                  | Nothing                         |
| Resistance     | $R$ | 0                          | 0                           | Distribution of the mean flow   |
| Windkessel     | $Z_c$ | Pressure of the compliance | 0                           | Pulse pressure, diastolic decay |
| 1D vessel      | $Z_c$ | Waves that return later    | 0                           | Reflections at the right time   |
| Closed circuit | $Z_c$ | Compartment pressures      | Heart, other outlets, veins | Response of the heart           |

Models around a 3D region in one common form (ours, for small disturbances in the 1D row).

The immediate part $Z$ in the second column dominates the limit of explicit coupling, so the limit of §2 extends beyond its example. A 1D vessel answers a sudden change of flow with its characteristic impedance until the first reflection returns. For steps shorter than this time, $2\ell_1/c$ for a 1D vessel of length $\ell_1$, the limit $2L_3/(Z_c - R_3)$ of §2 therefore applies to a 1D outlet with the same $Z_c$ as well, in the same arrangement.

### From a given pressure to a circuit

If all outlets have the same pressure, the flow divides according to the resistance of the modelled branches alone [Vignon-Clementel et al. 2006, 1. Introduction]. In reality most of the resistance lies downstream, outside the model. The source calls closed-loop models optimal and 0D or 1D outlet models the simpler approach [Vignon-Clementel et al. 2006, 1. Introduction]. cm2 gives the rule for $Z_c$ and the distal resistance. It also notes that compliance already contained in a moving 3D or 1D wall has to be subtracted from that of the outlet circuit.

### 3D–1D–0D

A 1D vessel between the 3D region and the circuit serves to reduce the cost and to remove the effect of outgoing waves [Shi et al. 2011, Multi-scale modelling]. The conditions at the cut are the same as at a junction of two 1D vessels in cm3: equal flow, equal total pressure (or equal mean pressure), and the information that travels towards the cut inside the 1D vessel. The far end of the 1D vessel receives a Windkessel. The loss of §1 does not carry over to this cut, because a 1D vessel has kinetic energy of its own. With equal mean pressure the power changes only if the area or the velocity profile differs between the two sides.

Such a cut reflects waves if $Z_c$ differs between the two sides, and also if the 3D region is rigid, because it then has inertia and no compliance. A rigid insert of length $\ell$ in a long elastic tube of the same diameter reflects the share

$$
|\mathcal R| = \frac{x}{\sqrt{1 + x^2}}, \qquad x = \frac{\pi f\ell}{c}
$$

of an incoming wave of frequency $f$ (ours, no friction, small waves). For 5 cm and 5 m/s this is 4% at the heart rate and 30% at 10 Hz. A rigid region thus distorts the steep parts of the pulse although all interface conditions are met. The correct description of wave reflection [Shi et al. 2011, Conclusions and Recommendations] belongs to the matching.

### 3D–0D with a closed loop

In a closed circuit every outlet pressure depends on every other one through the veins and the heart. A change in one vessel can then alter the stroke volume. An example is a model of one patient’s large arteries, joined to a left heart, arterioles, and veins, without a pulmonary circulation [Tilt test in a coupled 3D–0D model, 2015, Closed-loop model of the systemic circulation]. §6 returns to its results (Tilt test in a coupled 3D–0D model, 2015).

No model suits every application [Shi et al. 2011, Conclusions and Recommendations]. Outlet circuits suffice for a local flow pattern at a measured inflow. A 1D part is needed if the timing of reflected waves matters. A closed loop is needed if the intervention can change the output of the heart, as a change of total resistance does.

## 4. A ventricle in a closed circulation

**In short.** A heart that is connected to a closed circulation no longer pumps a prescribed amount. How much it ejects depends on how much returns to it and on the pressure it has to overcome. After a change, the first beats differ from each other, and the left and the right side of the heart may pump different amounts. The blood then shifts between the lungs and the body until both sides agree. Only the repeating beat at the end is a result of the model.

### The loop

The smallest loop that contains both sides of the heart has six volumes: two ventricles, systemic arteries and veins, and pulmonary arteries and veins. Each volume changes by inflow minus outflow. For the left ventricle, with $(x)_+ = \max(x, 0)$ for a valve that lets blood pass in one direction only,

$$
\frac{\mathrm dV_{lv}}{\mathrm dt} = \frac{(p_{pv} - p_{lv})_+}{R_v} - \frac{(p_{lv} - p_{ao})_+}{R_v}, \qquad p_{lv} = E(t)\,(V_{lv} - V_0) .
$$

A 3D ventricle replaces the second equation and leaves the rest unchanged. The elastance rises and falls along a double Hill curve [Fu et al. 2020, The Heart, ‘Ventricle’], with its maximum at 0.2 s plus 0.15 periods [Fu et al. 2020, The Heart, ‘Ventricle’], here 0.325 s. This formula comes from a model of patients with a congenital heart defect (Fu et al. 2020). The constants of the curve’s shape [Yusuf et al. 2026, Section 2.1 Deterministic Models, ‘2.1.1 Time-Varying Elastance Model’] are those of a review, as in cm2. The right heart, the lungs, and the blood volume are our choices (§9).

With them the left ventricle fills to 138 mL and ejects 73 mL, an ejection fraction of 0.53. The aortic pressure is 116 over 72 mmHg with a mean of 94. The ejection lasts 0.25 s and reaches 516 mL/s, shorter and faster than the prescribed flow of the running example (ours).

### Preload and afterload

Preload is the filling of the ventricle before it contracts, often expressed as the pressure in the atrium [Walley 2016, Classic ventricular function curves]. Afterload is the load against which it ejects. Output rises with preload [Walley 2016, Classic ventricular function curves], and a higher afterload lowers the whole curve [Walley 2016, Modified ventricular function curves]. In a closed loop neither is an input. Both follow from the blood volume, the resistances, the compliances, and the contraction.

| Change                     | Filled volume (mL) | Emptied volume (mL) | Stroke volume (mL) | Mean pressure (mmHg) |
|----------------------------|--------------------|---------------------|--------------------|----------------------|
| Reference                  | 138.4              | 65.0                | 73.3               | 94.2                 |
| Stressed blood volume +10% | 151.2              | 70.6                | 80.6               | 103.6                |
| Distal resistance +50%     | 138.9              | 76.0                | 62.9               | 116.7                |
| Maximal elastance −50%     | 168.2              | 107.0               | 61.2               | 78.9                 |

Periodic states of the six-volume loop, without regulation (ours). The *stressed* volume is the part of the blood that stretches the vessels. Its reference value is 670 mL. All pressures, and all volumes above $V_0$, scale in proportion to it, as the second row shows.

### What a higher resistance does

With 50% more resistance the stroke volume falls by 10.5 mL. In the six-volume loop the filled volume hardly changes (+0.5 mL), and the emptied volume rises by 10.9 mL. In the one-ventricle loop of cm2, where the systemic veins feed the left ventricle directly, the stroke volume falls by 16.1 mL and the filled volume by 12.2 mL (ours, same arteries and left ventricle, venous compliance 11 instead of 30 mL/mmHg).

These differences of volume do not separate causes. A ventricle that fills less also empties to a smaller volume, and this hides a part of what the higher load does. The effects can be separated by a computation: raise the resistance, and add blood until the old filling is restored.

| Loop                                                                 | Change of stroke volume | Higher load at the old filling | Reduced filling |
|----------------------------------------------------------------------|-------------------------|--------------------------------|-----------------|
| Six volumes                                                          | −10.5                   | −10.7                          | +0.2            |
| One ventricle, venous compliance 11                                  | −16.1                   | −10.2                          | −5.9            |
| One ventricle, venous compliance 30, same stroke volume at the start | −14.3                   | −10.2                          | −4.1            |

Effect of 50% more distal resistance in mL, split in two steps (ours). In the opposite order the second row reads −9.2 and −6.9, with the same ranking.

The direct effect of the load is thus about the same in both loops, 10 to 11 mL, and it is the larger part. The one-ventricle loop adds a loss through reduced filling, which the six-volume loop does not show with these parameters. The smaller venous compliance accounts for a part of this loss. The rest comes with the different path, in which no right heart and lungs lie between the systemic veins and the left ventricle.

In the six-volume loop the right ventricle, too, ejects only the smaller stroke volume, and needs less filling to do so (details below).

Other parameters give a similar picture. In 90% of 233 random variants of this loop the filled volume changed by −5 to +6 mL, and the higher load at the old filling cost 83 to 137% of the lost stroke volume (ours). Reduced filling was thus rarely an important part of the loss in this circuit. A statement such as “the stroke volume fell because the heart filled less” needs both the circuit and the way in which the effects were separated.

**Figure 2.** The same change of resistance lowers the filled volume in one circuit and not in the other. The bars show how much the stroke volume, the filled volume, and the emptied volume change. The first is the second minus the third, and they do not separate causes. *Try:* raise the resistance in the six-volume loop, then switch to the loop with one ventricle, and compare the effect at the old filling given below the plots. Then change the blood volume. Both circuits use the same left ventricle and arteries, and no regulation.

### The periodic state

The state of the loop at the start of a beat determines the state at the start of the next one. A periodic solution is a state that this map leaves unchanged, also called a limit cycle.

Started from an arbitrary distribution of the same blood volume, the example ejects 47.0 mL on the left and 48.0 mL on the right in the first beat, 81.9 and 73.7 mL in the second, and 73.4 and 73.1 mL in the fifth. It needs 4 beats to come within 1% of the final stroke volume and 6 beats for 0.1% (Figure 3). With 10 to 60% of the blood in the lungs at the start it needs 4 to 7 and 6 to 10 beats. The error changes its sign on the way and shrinks near the end by a factor of 0.42 per beat on average. The difference of 8 mL between left and right in the second beat only reflects the wrong start. At the periodic state both must agree in a heart without leaking valves or shunts, since blood would otherwise accumulate [Brown et al. 2025, Section 5.1 Mechanical interactions among structures of the heart].

**Figure 3.** The two sides of the heart agree only after several beats, and the final state depends on the total blood volume and not on its first distribution. *Try:* move the starting blood into the lungs, and compare the final stroke volume. Then change the total volume. Finally start from the periodic state of a slightly different heart. The loop has no regulation, so its transient is shorter than that of a person.

The final state is independent of the initial conditions [Inverse analysis of a 3D–0D closed-loop model, 3D–0D coupled cardiovascular forward model, ‘Discretization and solution’] in the view of one study. This needs a restriction. A closed loop conserves its blood. The distribution is forgotten and the total is not.

### A good start

Two published whole-heart simulations stop after 5 [Salvador et al. 2023, Appendix B Mathematical and numerical modeling of the 3D-0D solver] and 20 beats [Zingaro et al. 2023b, Section 4.1 Computational setup]. The number is a property of the whole model, and slow compartments lengthen it. One remedy is a good start. Replace the 3D ventricle by an elastance, run this 0D loop to its periodic state, and use its volumes. This helps only if the substitute is calibrated. A substitute with errors of 20% in the elastance and 16% in the resistance brought the first beat much closer to the final value, but saved no beats compared with the arbitrary start (ours).

#### Beats to the periodic state (research level)

| Simulation                                                             | Beats or time                                                                                                              |
|------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------|
| Idealised aortic bifurcation with a stenosis, constant outlet pressure | 2 cycles until periodic, in a run of 10 cycles [Vignon-Clementel et al. 2006, 3. Results]                                  |
| The same with an impedance outlet                                      | About 6 cycles [Vignon-Clementel et al. 2006, 3. Results]                                                                  |
| Whole heart, anatomy of one patient with heart failure                 | 5 beats, “near-to-steady-state” [Salvador et al. 2023, Appendix B Mathematical and numerical modeling of the 3D-0D solver] |
| Whole heart, average healthy geometry, muscle and circuit only         | 20 beats, the last one reported [Zingaro et al. 2023b, Section 4.1 Computational setup]                                    |

Transients in four simulations (Vignon-Clementel et al. 2006) (Salvador et al. 2023) (Zingaro et al. 2023b).

**The imperfect substitute.** With 20% too little elastance and 16% too much resistance in the 0D substitute, the example starts with a stroke volume of 78.5 mL instead of 47.0 mL, 7% from the final value. It still needs 4 beats for 1% and 7 for 0.1% (ours). The arbitrary start needs 4 and 6.

#### Where the blood goes in the six-volume loop (research level)

With 50% more resistance the arteries take up 38.5 mL, counted at the start of the beat. The systemic veins give 21.5 mL of it, the right ventricle 13.9 mL, and the pulmonary arteries 3.4 mL. The filled volume of the right ventricle falls from 124 to 109 mL. The left ventricle is filled from the pulmonary veins, whose mean pressure hardly changes (9.1 against 9.3 mmHg), and neither does its filled volume. Storage in the lungs is not the reason for this: with about a tenth of the pulmonary compliances the filled volume of the left ventricle even rises by 3.8 mL (ours).

#### The random variants (research level)

Seven quantities and the blood volume were multiplied by factors between 0.5 and 2, drawn evenly on a logarithmic scale: the compliances of the systemic arteries and veins and of the pulmonary arteries and veins, the pulmonary resistance, and both elastances of the right ventricle. Of 400 draws, the 233 with an output of 3 to 8 L/min and a mean arterial pressure of 60 to 130 mmHg before the change were kept. The 5th percentile, the median, and the 95th percentile were −4.6, +0.9, and +6.1 mL for the change of the filled volume, and 83, 105, and 137% for the share of the lost stroke volume that the higher load cost at the old filling (ours). The left ventricle, the valves, and the heart rate were not varied.

#### Solving for the periodic state (research level)

The periodic state is a root of $\boldsymbol\Phi(\boldsymbol X) - \boldsymbol X = \boldsymbol 0$, where $\boldsymbol X$ contains the volumes at the start of a beat and $\boldsymbol\Phi$ maps them to those one beat later. With the total volume fixed, the six-volume loop has five free unknowns. Newton’s method needs the derivative of $\boldsymbol\Phi$, found by repeating the beat with small changes. From the second beat, two Newton steps reduce the error below $10^{-8}$ mL (ours). They cost 20 additional beats for the derivatives, so nothing is gained in this fast loop. The method pays if the slowest factor is close to 1, or if the derivative is taken from a 0D substitute.

The sum of the six volumes is the same before and after a beat, so $(1, \dots, 1)$ is a left eigenvector of the derivative of $\boldsymbol\Phi$ with the eigenvalue 1. A Newton method on all six unknowns therefore meets a singular matrix.

## 5. The whole heart

**In short.** A complete heart model joins electricity, muscle, blood, and circulation. Computing all of them together in full detail is rarely done. One common simplification lets the muscle move the blood and ignores the push of the blood on the muscle beyond a single pressure. This saves much work, but the pressure is then unreliable while all valves are closed.

The parts form a chain. Electrical activation starts the active stress (cm6), the stress deforms the wall, the wall moves the blood, and the blood pressure loads the wall. The circuit closes the last step. The decision concerns which of these effects also act backwards.

| Coupling                | Passed on                   | Returned                 | Used when                            |
|-------------------------|-----------------------------|--------------------------|--------------------------------------|
| Wall and circuit        | Volume of each chamber      | One pressure per chamber | Pump function, pressure–volume loops |
| Wall to blood, one-way  | Motion of the inner surface | Nothing                  | Flow patterns at a known motion      |
| Wall and blood, two-way | Velocity of the surface     | Traction at every point  | Valves, filling, local loads (cm5)   |

Levels of coupling between muscle and blood. Each row needs the circuit at its inlets and outlets. Here *one-way* refers to wall and blood. In cm6 it refers to electrical activation and deformation.

A published whole-heart simulation shows the first two rows. Its geometry is one average healthy heart from a commercial model [Zingaro et al. 2023b, Section 4.1 Computational setup]. In the first stage, muscle and circuit are coupled in both directions, with the pressures of the four chambers as Lagrange multipliers of the volume constraints [Zingaro et al. 2023b, Section 2.1 The whole-heart electromechanical model]. The numerical scheme still solves the physical parts one after the other [Zingaro et al. 2023b, Section 3 Numerical methods, ‘Numerical methods for the EM model’]. In the second stage the computed motion drives the blood, with no feedback from the fluid to the wall [Zingaro et al. 2023b, Section 1 Introduction]. The circuit and the blood are exchanged separately and explicitly [Zingaro et al. 2023b, Section 3 Numerical methods, ‘Numerical scheme for the coupled CFD problem’], as in §2.

The one-way step has a price that §1 predicts. While all valves of a ventricle are closed, its volume is fixed by the imposed motion and the pressure is not well defined, so that it oscillates [Zingaro et al. 2023b, Section 5 Discussion, limitations, and further developments]. The valves could then not react to the pressure, and their times of opening and closing had to be prescribed [Zingaro et al. 2023b, Section 5 Discussion, limitations, and further developments]. Two-way coupling may remove this defect [Zingaro et al. 2023b, Section 5 Discussion, limitations, and further developments], according to the authors.

The same study shows that correct volumes do not guarantee correct flow. With its first muscle parameters the stroke volumes were in the normal range, while the peak flow through the valves was significantly too high [Zingaro et al. 2023b, Section 4.2 Calibration of the RDQ20 active contraction model to achieve physiological fl…]. The authors then tuned the muscle model by hand. Slower generation of force lowered the peak flow but also the stroke volume, below its range [Zingaro et al. 2023b, Section 4.2 Calibration of the RDQ20 active contraction model to achieve physiological fl…]. A steeper fall of the force with the speed of shortening [Zingaro et al. 2023b, Section 4.2 Calibration of the RDQ20 active contraction model to achieve physiological fl…], added to this change, brought all quantities into range [Zingaro et al. 2023b, Section 4.2 Calibration of the RDQ20 active contraction model to achieve physiological fl…]. The peak aortic flow went from 697 to 399 mL/s [Zingaro et al. 2023b, Table 4] and the left stroke volume from 96 to 85 mL [Zingaro et al. 2023b, Table 4]. The targets were values from the literature [Zingaro et al. 2023b, Section 4.2 Calibration of the RDQ20 active contraction model to achieve physiological fl…] and not data of one person, so this agreement is a result of the calibration. In the flow simulation that followed, the mean left atrial pressure was 13.3 mmHg, above the reference range of 2 to 12 [Zingaro et al. 2023b, Table 5].

A second model uses the anatomy of one woman of 77 with heart failure [Salvador et al. 2023, Appendix A Four-chamber heart geometry] and couples it to a published closed-loop circuit [Salvador et al. 2023, Appendix B Mathematical and numerical modeling of the 3D-0D solver]. Its calibrations aim at simulated test cases [Salvador et al. 2023, Section 3.3 Robust parameter estimation] and not at measurements of the patient. cm8 gives the cost of such models, which is the reason for the reduced models of cm9.

Of the whole-heart studies read here, one was calibrated to a single patient and then compared with later measurements. The patient was an adult with a repaired congenital heart defect (tetralogy of Fallot) and a leaking pulmonary valve [Inverse analysis of a 3D–0D closed-loop model, Introduction]. Parameters of circuit and muscle were identified [Inverse analysis of a 3D–0D closed-loop model, Inverse analysis framework] from images, flows, and catheter pressures [Inverse analysis of a 3D–0D closed-loop model, Clinical measurements] (cm9). The leak was then removed in the model, and nothing else was changed [Inverse analysis of a 3D–0D closed-loop model, Outcome prediction of a pulmonary valve replacement]. The stroke volume of the right ventricle fell from 76 to 47.2 mL in the model, against 49.1 mL measured [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment] 15 months after the real correction. Other quantities agreed less well. The filled volume of the right ventricle fell by 31.2 mL in the model and by 58.3 mL in the patient [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment]. In the left ventricle the model even missed the direction of some changes. From 59.3 mL before the correction [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment, ‘Table 9’] its emptied volume rose to 74.4 mL in the model [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment, ‘Table 9’] and fell to 50.5 mL in the patient [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment, ‘Table 9’]. Its ejection fraction of 40.5% fell to 38.1% in the model [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment, ‘Table 9’] and rose to 52.1% in the patient [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment, ‘Table 9’]. Of the 14 quantities that the study lists for both ventricles, ten moved in the same direction in model and patient. The other four all belong to the left ventricle (details below).

The authors state that the size of the change was not predicted accurately for some quantities [Inverse analysis of a 3D–0D closed-loop model, Discussion]. They name growth and remodelling, which the model leaves out, as a possible explanation [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment] for the difference in the right ventricle, and regard the measurements as a qualitative reference only [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment]. After 15 months a difference is not only an error of the model, and an agreement does not confirm it.

#### More on the two models of patients (research level)

The model of the woman with heart failure solves for the chamber pressures in one monolithic scheme [Salvador et al. 2023, Appendix B Mathematical and numerical modeling of the 3D-0D solver], and the paper varies 43 parameters [Salvador et al. 2023, Section 2 Methods].

The table gives all quantities listed in the study of the repaired heart defect. It shows the right ventricle before the correction [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment, ‘Table 9’], in the model [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment, ‘Table 9’], and 15 months later [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment, ‘Table 9’], and the left ventricle before [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment, ‘Table 9’], in the model [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment, ‘Table 9’], and later [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment, ‘Table 9’].

| Quantity              | Right: before | Right: model | Right: later | Left: before | Left: model | Left: later |
|-----------------------|---------------|--------------|--------------|--------------|-------------|-------------|
| Filled volume (mL)    | 192.3         | 161.1        | 134          | 99.7         | 120.2       | 105.5       |
| Emptied volume (mL)   | 116.3         | 113.9        | 84.9         | 59.3         | **74.4**    | **50.5**    |
| Stroke volume (mL)    | 76.0          | 47.2         | 49.1         | 40.4         | 45.8        | 55          |
| Ejection fraction (%) | 39.5          | 29.3         | 37.3         | 40.5         | **38.1**    | **52.1**    |
| Forward volume (mL)   | 32.9          | 47.0         | 48.1         | 39.1         | 45.6        | 52          |
| Backward volume (mL)  | 43.1          | 0.2          | 1            | 1.3          | **0.2**     | **3**       |
| Backward share (%)    | 56.7          | 0.42         | 2            | 3.2          | **0.44**    | **5.4**     |

Removal of a leak of the pulmonary valve in one patient: measured before, predicted by the model, and measured 15 months later. Bold: model and patient moved in opposite directions. The version read here lost the units and explains no abbreviations. The volumes of the text are in mL, and the last three rows are read as flow through the outlet valve, because forward and backward volume add up to the stroke volume. The later ejection fraction on the right does not follow from its volumes, which give 36.6% (ours).

## 6. Fast regulation of the pressure

**In short.** Sensors in the arteries near the heart and the brain report the blood pressure. If it falls, the nervous system raises the heart rate, the force of the heart, and the resistance of the vessels, and it tightens the veins. This takes seconds to a minute. A model without this reflex exaggerates the response to a change, and a model with it needs more beats before it settles.

The baroreflex is a feedback loop. The simplest version, used here, compares the mean arterial pressure $\bar p$ of a beat with a set value $p_{\mathrm{set}}$ and changes each regulated parameter $\theta$ with a delay:

$$
\tau_\theta\frac{\mathrm d\theta}{\mathrm dt} = \theta_0\left(1 + G_\theta\,\frac{p_{\mathrm{set}} - \bar p}{p_{\mathrm{set}}}\right) - \theta .
$$

Published models are richer. One version converts the pressure to nerve activity through S-shaped functions and adds pure delays. Its description is based on experiments on dogs [Tlałka et al. 2024, Background]. We take four time constants from it and choose the gains.

| Regulated parameter    | $\tau_\theta$                                                                                  | Gain $G_\theta$ (ours) |
|------------------------|-------------------------------------------------------------------------------------------|----------------------|
| Heart period           | 2 s [Tlałka et al. 2024, Mechanical one-chamber model, ‘Parameters of baroreflex model’]  | −1.5                 |
| Distal resistance      | 6 s [Tlałka et al. 2024, Mechanical one-chamber model, ‘Parameters of baroreflex model’]  | 1.5                  |
| Maximal elastance      | 8 s [Tlałka et al. 2024, Mechanical one-chamber model, ‘Parameters of baroreflex model’]  | 1.0                  |
| Stressed venous volume | 20 s [Tlałka et al. 2024, Mechanical one-chamber model, ‘Parameters of baroreflex model’] | 0.4 of the total     |

Simplified reflex of the example (Tlałka et al. 2024). The source regulates the *unstressed* venous volume. At fixed total volume a fall of one is an equal rise of the other. Its pure delays of 0.2 to 5 s [Tlałka et al. 2024, Background] and a faster nervous path for the heart period (1.5 s) [Tlałka et al. 2024, Mechanical one-chamber model, ‘Parameters of baroreflex model’] are left out here.

Suppose that 10% of the stressed blood volume is lost at once. Without the reflex the mean pressure falls from 94.2 to 84.7 mmHg and settles there within 7 beats (to 0.1 mmHg). With the reflex it falls to 87.6, recovers to 90.8 mmHg, and needs 36 beats, or 28 s. The heart rate rises from 72 to a maximum of 78 beats per minute. The set value is not reached again, because a correction proportional to the error needs a remaining error (ours, Figure 4).

**Figure 4.** At the reference gain the reflex reduces the fall of the pressure by about two thirds and makes the approach to the periodic state longer. *Try:* set the gain to zero, then to its threefold value, and compare the final pressure. The stroke volume ends slightly lower with the reflex than without it (64 against 66 mL). The higher resistance and the faster rate reduce it by more than the recruited venous blood and the stronger contraction raise it. Gains are ours and were not fitted to a person.

A simulation of a tilt from lying to standing used a reflex of this kind together with a 3D model of the large arteries of one patient. Without the reflex, pressures in the upper vessels fell by about 10 mmHg [Tilt test in a coupled 3D–0D model, 2015, Hemodynamics of tilt test: control and no-control cases]. With it, the heart rate rose by up to 15% [Tilt test in a coupled 3D–0D model, 2015, Baroreflex effect on the controlled variables] and the carotid pressures recovered without exceeding the values before the tilt [Tilt test in a coupled 3D–0D model, 2015, Baroreflex effect on the hemodynamics of the systemic circulation]. Those in the descending aorta and the subclavian arteries did exceed them [Tilt test in a coupled 3D–0D model, 2015, Baroreflex effect on the hemodynamics of the systemic circulation]. All these values are simulated. Gravity acted only in the 3D part [Tilt test in a coupled 3D–0D model, 2015, Limitations and future work], which over-estimates the pressures in the upper branches [Tilt test in a coupled 3D–0D model, 2015, Limitations and future work]. The agreement with measured data is described as qualitative [Tilt test in a coupled 3D–0D model, 2015, Limitations and future work].

A model without regulation thus describes what the mechanics alone would do. A circuit calibrated at rest contains the reflex in its resting parameters, which change with the state.

#### Limits of the tilt simulation (research level)

A steady state was not fully reached [Tilt test in a coupled 3D–0D model, 2015, Hemodynamics of tilt test: control and no-control cases, ‘Table 5’]. Heart rate, pressure range, and duration of the recovery differed [Tilt test in a coupled 3D–0D model, 2015, Limitations and future work] from measured data, and validation is left to future work [Tilt test in a coupled 3D–0D model, 2015, Limitations and future work]. The model has no lungs, so the caution of §4 applies to its stroke volume.

## 7. Growth and remodelling

**In short.** Heart muscle and vessel walls renew themselves. If the load stays high for weeks, the wall gains material, and this is called growth. If the new material is laid down in a different state, the resting shape changes, and this is called remodelling. Models usually assume that cells add material when the stress is above a preferred value. In the simplest case a wall under higher pressure then thickens until the stress is normal again. Whether the cavity keeps its size depends on how much of the old material is replaced along the way.

### Two time scales

Let $s$ be the time in days, as opposed to $t$ within a beat. During months of growth the inertia of the tissue is irrelevant, and published models neglect it [Gebauer et al. 2024, Section 2 Mathematical modeling]. At each $s$, the wall carries a representative load with its present mass and structure, and the resulting stress determines how both change.

One assumption drives most models. Cells are supposed to keep a preferred mechanical state, the homeostatic state, usually a stress $\sigma_h$. For arteries one review gives about 1.5 Pa for the wall shear stress and 150 kPa for the stress in the wall [Constrained mixture models, twenty years after, 3.5. Constitutive Relations], with other values in other species [Constrained mixture models, twenty years after, 3.5. Constitutive Relations]. It adds that regulation tends towards the set-point and does not necessarily reach it [Constrained mixture models, twenty years after, 2. MECHANOBIOLOGY and HOMEOSTASIS]. For the heart, the quantity that is kept constant remains unclear [Gebauer et al. 2022, Section 4.1 Prestress].

### Two model families in one form

Consider one family of fibres with mass ratio $M$ (1 at the start) and natural length ratio $\lambda_r$, the length at which a fibre would be in its original state. If the tissue is stretched by $\lambda$, the fibres feel $\lambda_e = \lambda/\lambda_r$ relative to their preferred stretch, and their stress is $\sigma(\lambda_e)$. Two equations describe the slow change:

$$
\frac{\mathrm dM}{\mathrm ds} = M\,k_\sigma\,\frac{\sigma - \sigma_h}{\sigma_h}, \qquad \frac{\mathrm d\lambda_r}{\mathrm ds} = \frac{\lambda_r}{T}\,\frac{\sigma - \sigma_h}{\beta\,\sigma_h} .
$$

The first says that mass is gained while the stress is too high, at a rate set by the gain $k_\sigma$. The second describes renewal. Old fibres are removed after a mean life $T$, and new ones are laid down at the preferred stretch. In a wall held at fixed length, a share $\mathrm ds/T$ of the fibres is replaced in each interval. The mean deviation $\ln\lambda_e$ from the preferred stretch then decays at the rate $1/T$, so that $\mathrm d\ln\lambda_r/\mathrm ds = \ln\lambda_e/T$. With the stiffness of the fibre relative to its stress, $\beta = \mathrm d\ln\sigma/\mathrm d\ln\lambda_e$, this deviation is $(\sigma - \sigma_h)/(\beta\sigma_h)$ near the target, which gives the second equation (our linearised form).

| Family                           | Mass                                     | Natural length                                            | Consequence                                                                                 |
|----------------------------------|------------------------------------------|-----------------------------------------------------------|---------------------------------------------------------------------------------------------|
| Kinematic growth                 | Grows by a rule, with a chosen direction | Changes only if the rule includes growth along the fibres | The shape follows the rule. With growth across the fibres only, the original radius returns |
| Constrained mixture, homogenised | First equation, for each constituent     | Second equation, averaged over all deposits               | Fading memory                                                                               |
| Constrained mixture, classical   | Deposits and removal at every past time  | One for every deposit                                     | Full history is stored                                                                      |

Model families in the notation of this section (ours).

Kinematic growth splits the deformation into a growth part and an elastic part, $\boldsymbol F = \boldsymbol F_e\boldsymbol F_g$. The direction and extent of growth are prescribed [Gebauer et al. 2022, Section 4.2 Mechanobiological stability], and such models have described both thicker and wider hearts [Gebauer et al. 2022, Section 1.3 Mathematical models of cardiac G&R]. The approach rests largely on heuristic definitions of growth [Cyron et al. 2016, Abstract] and does not represent turnover [Cyron et al. 2016, 2.1. Basic Kinematics]. The classical mixture must follow every deposit made at any earlier time [Gebauer et al. 2024, Section 1 Introduction], and the homogenised version avoids this.

### A worked adaptation

The systolic pressure in a ventricle rises from 120 to 140 mmHg and stays there. The load ratio is $\gamma = 140/120 = 1.167$. A thin sphere stands for the ventricle at the end of systole only. Its fibres are spread evenly in the plane of the wall and follow a collagen law. Muscle cells, active tension, and filling are left out.

*Fixed radius.* If the cavity keeps its size, the stress is $\sigma/\sigma_h = \gamma/M$, and the first equation becomes $\mathrm dM/\mathrm ds = k_\sigma(\gamma - M)$. Its solution is

$$
M(s) = \gamma - (\gamma - 1)\,e^{-k_\sigma s} .
$$

With $k_\sigma = 1/75$ per day (ours), the wall is 8% thicker after 52 days and approaches 16.7%. The fixed radius was assumed, so the example says nothing about stability.

*Load at a free radius.* The tissue keeps its density. If the mass grows by the factor $M$ and the radius by $\lambda$, the wall volume $4\pi r^2h$ of the sphere gives $h/h_0 = M/\lambda^2$. Inserted in $\sigma = p\,r/(2h)$, this gives $\sigma/\sigma_h = \gamma\lambda^3/M$. A long cylinder has $h/h_0 = M/\lambda$ and $\sigma/\sigma_h = \gamma\lambda^2/M$. A wider wall is thus loaded more for two reasons, its radius and its smaller thickness.

*Free radius, no renewal.* The higher pressure first stretches the wall by 0.7%. The fibre stress rises by 19%, more than the pressure. Mass is added until $\sigma = \sigma_h$. As the natural length has not changed, the radius returns to its old value. The final state is the same: 16.7% more thickness and no dilatation.

*Free radius with renewal.* We use a published collagen law with exponent 11.2 [Gebauer et al. 2024, Section 3 Quasi-1D Tissue patch example], preferred stretch 1.062 [Gebauer et al. 2024, Section 3 Quasi-1D Tissue patch example], and a mean life of 15 days [Gebauer et al. 2024, Section 3 Quasi-1D Tissue patch example]. This gives $\beta = 26.1$ (ours). While the mass is still too small, the fibres are renewed in a stretched state, and the radius creeps outwards. With $k_\sigma T = 0.2$ the sphere ends with a radius 6.4% larger and a wall 24% thicker (ours). This gain is our choice. The published value that belongs to these parameters is 0.1 [Gebauer et al. 2024, Section 3 Quasi-1D Tissue patch example], and with it this sphere does not reach an end (§8).

The stress returns to normal in all three cases, and only the third cavity is larger at the end.

Growth of the heart muscle is called hypertrophy. If both the mass and the wall thickness relative to the diameter increase, it is called concentric [Gebauer et al. 2022, Section 1.1 Phenotypes of cardiac G&R in heart failure]. Added mass at constant relative thickness is called eccentric [Gebauer et al. 2022, Section 1.1 Phenotypes of cardiac G&R in heart failure]. All three examples are concentric by this rule.

#### Full history against the homogenised form (research level)

In one model of two ventricles the full history meant 12,000 stored states per integration point after 2,400 steps [Gebauer et al. 2024, Section 4.3 Results], and the number grows with each step. In a vessel model of a growing aneurysm [Cyron et al. 2016, 3.2. Active enlargement of abdominal aortic aneurysms], the homogenised version gave nearly the same result for moderate deformations [Cyron et al. 2016, 3.2. Active enlargement of abdominal aortic aneurysms]. It can fail when the load changes rapidly [Gebauer et al. 2024, Section 1 Introduction].

## 8. Does the adaptation end?

**In short.** A wall that widens has to carry more load at the same pressure. If it adds material quickly enough, the stress falls and the process stops. If old material is replaced faster than new material strengthens the wall, the wall keeps widening. The same model can thus describe a healthy adaptation and an endless dilatation. Which of them occurs depends on rates and on the share of the load carried by material that is not replaced. Both are poorly known for the human heart.

### A race between two rates

Let $S = \ln(\sigma/\sigma_h)$ be the deviation of the stress. By §7, $\sigma \propto p\,r^n/M$, with $n = 3$ for a thin sphere and $n = 2$ for a long cylinder. Differentiating the balance and inserting the two equations of §7 gives, for small deviations (ours),

$$
\frac{\mathrm dS}{\mathrm ds} = -\,\frac{k_\sigma T\beta - n}{T\,(\beta - n)}\,S .
$$

The adaptation ends if $\beta > n$ and

$$
k_\sigma T\,\beta > n .
$$

The first condition is elastic. The wall must be stiff enough not to burst at once. It follows from the second if $k_\sigma T \le 1$. The second compares the two rates. Within one mean life $T$, growth reduces the stress by an amount proportional to $k_\sigma T$, and renewal lets the radius drift by an amount proportional to $1/\beta$.

If the condition holds, the final state follows as well:

$$
\frac{r_\infty}{r_0} = \gamma^{1/(k_\sigma T\beta - n)}, \qquad \frac{h_\infty}{h_0} = \gamma\,\frac{r_\infty}{r_0} .
$$

| $k_\sigma T$ | $k_\sigma T\beta$ | Radius | Thickness | Time constant (days) |
|----------|----------|--------|-----------|----------------------|
| 0.10     | 2.6      | No end | No end    | Grows                |
| 0.13     | 3.4      | +31%   | +53%      | 881                  |
| 0.15     | 3.9      | +15%   | +34%      | 379                  |
| 0.20     | 5.2      | +6.4%  | +24%      | 156                  |
| 0.30     | 7.8      | +3.0%  | +20%      | 72                   |

Sphere after a rise from 120 to 140 mmHg (ours). The published gain of the collagen law is 0.10. Radius and thickness are from the nonlinear equations, time constants from the linear theory. The formula for $r_\infty$ overestimates the radius close to the limit, with +48% instead of +31% at 0.13.

The threshold for the sphere is $k_\sigma T = 3/26.1 = 0.115$, and 0.077 for the cylinder (Figure 5). Just above it, at 0.12, the wall recovers its stress only after years and with a radius 73% larger. Stability in this sense is not the same as health.

**Figure 5.** The gain decides whether the wall stops growing, and renewal decides whether the radius returns. *Try:* lower the gain from 0.2 (our choice) to 0.12 and follow the radius, then go to 0.1, the published value. Switch the renewal off: the radius returns at any gain. Switch to the cylinder: the limit moves to 0.077.

### Comparison with a three-dimensional model

A published study followed an idealised left ventricle [Gebauer et al. 2022, Section 3 Numerical examples] with muscle fibres, collagen, and elastin under raised systolic pressure. Its dimensions come from images of one healthy woman of 33 [Gebauer et al. 2022, Section 3 Numerical examples], and all its results are simulated. A higher gain extended the range of pressures with a stable end [Gebauer et al. 2022, Section 3.2 Mechanobiological stability]. This is the trend of the condition above. The limits themselves do not agree.

| $k_\sigma T$ | Pressure (mmHg) | Study                                                                 | Our sphere |
|----------|-----------------|-----------------------------------------------------------------------|------------|
| 0.05     | 135             | End [Gebauer et al. 2022, Section 3.2 Mechanobiological stability]    | No end     |
| 0.1      | 140             | End [Gebauer et al. 2022, Section 3.2 Mechanobiological stability]    | No end     |
| 0.1      | 180             | No end [Gebauer et al. 2022, Section 3.2 Mechanobiological stability] | No end     |
| 0.2      | 225             | No end [Gebauer et al. 2022, Section 3.2 Mechanobiological stability] | End        |

Does growth end after a rise from 120 mmHg? Study (Gebauer et al. 2022) against the sphere (ours). *No end* means for the sphere that the radius passes eight times its first value.

A later study by the same group used the same gain of 0.1 [Gebauer et al. 2024, Section 5.3 Computational costs] in two ventricles from images of one healthy woman [Gebauer et al. 2024, Section 4 3D cardiac example]. Its growth, too, was stable at 140 and unstable at 180 mmHg [Gebauer et al. 2024, Section 4.2 Loading scenario].

In our equations the limit does not depend on the pressure, because fibres that are renewed carry the whole load. In the study they do not. Its muscle stress first rose from 22 to 22.9 kPa [Gebauer et al. 2022, Section 3.2 Mechanobiological stability], or 4%, against 19% in the sphere. It contains elastin, which is not renewed, and elastic supports that bear more of the load the stiffer they are [Gebauer et al. 2022, Section 3.2 Mechanobiological stability]. Either may explain the disagreement. A test with elastin in the sphere did not settle it (details below).

The condition $k_\sigma T\beta > n$ thus describes the mechanism, a race between growth and renewal. It gives no threshold for a heart. The value 0.115 belongs to a thin sphere with one kind of fibre and a collagen law from vessels.

At 140 mmHg and $k_\sigma T = 0.1$ the study ended with a thinner wall, 9.5 mm or −12% [Gebauer et al. 2022, Section 3.2 Mechanobiological stability], and a wider cavity, 45 mm or +20% [Gebauer et al. 2022, Section 3.2 Mechanobiological stability]. The authors call this eccentric [Gebauer et al. 2022, Section 4.4 Phenotype], although the relative thickness falls. Our sphere cannot show a thinner wall. It thickens whenever the growth ends, because the stress can return to its target only if $h$ grows with $\gamma\,r$. The two models thus disagree on the shape as well as on the limit.

### Evidence from experiments and patients

The authors note that experiments with an artificially narrowed aorta (species not stated there) typically show a thicker wall within days to weeks [Gebauer et al. 2022, Section 4.4 Phenotype], unlike their model. In patients the pattern is less clear, typically a mixture [Gebauer et al. 2022, Section 4.4 Phenotype], and one survey they cite found the eccentric form more often [Gebauer et al. 2022, Section 4.4 Phenotype]. Other diseases often influence [Gebauer et al. 2022, Section 4.4 Phenotype] these observations. Their model cannot distinguish a pressure from a volume overload [Gebauer et al. 2022, Section 4.4 Phenotype].

None of the texts read here measures the gain $k_\sigma T$ or observes the limit in a person. The authors state that growth is unstable in many patients and progresses to heart failure [Gebauer et al. 2022, Section 4.2 Mechanobiological stability]. For the model this is an interpretation, since its validation would need images taken over time [Gebauer et al. 2022, Section 4.5 Experimental validation]. They also note that a heart can fail at a stable end state [Gebauer et al. 2022, Section 4.7 Limitations and future perspectives], and that unstable growth can be too slow to matter within a lifetime [Gebauer et al. 2022, Section 4.7 Limitations and future perspectives].

### Reversal

If the pressure returns to 120 mmHg after the sphere has adapted ($k_\sigma T = 0.2$), radius and wall thickness end 1.6% below their first values (ours). In the study, too, the return from the stable state was nearly complete [Gebauer et al. 2022, Section 3.3 Reversal]. The cavity ended 1.6% narrower, but the wall 2.0% thicker [Gebauer et al. 2022, Section 3.3 Reversal]. When the pressure was returned to 120 mmHg after 150 days of unstable growth at 180 mmHg, a wall 10% thicker [Gebauer et al. 2022, Section 3.3 Reversal] and a cavity 8% narrower [Gebauer et al. 2022, Section 3.3 Reversal] remained.

Elastin adds a lasting difference in arteries. Its normal half-life is 50 years or more [Constrained mixture models, twenty years after, 3.5. Constitutive Relations], so that adaptation in maturity cannot be perfect [Constrained mixture models, twenty years after, 4.1. Adaptations – Axial Extension, Flow, Pressure].

### Joining the slow and the fast model

The load of the growth equations comes from the beating heart. The consistent scheme alternates:

1.  run the closed loop of §4 to its periodic state, at fixed mass and natural lengths,
2.  take a representative load, for example the systolic stress or an average over the beat,
3.  advance the growth equations by a step that is short compared with $T$,
4.  update the geometry and the stiffness of the heart, and repeat.

The choice in step 2 is a modelling decision. How a tissue under strong cyclic load keeps its preferred stress is poorly understood [Gebauer et al. 2022, Section 2.5 Prestress]. The study above held the loads constant [Gebauer et al. 2022, Section 4.7 Limitations and future perspectives] and treated only the slow scale [Gebauer et al. 2022, Section 4.7 Limitations and future perspectives]. This is a strong assumption: in the loop of §4, a ventricle that loses half of its elastance also lowers its own pressure by 15 mmHg (ours).

#### Derivation of the condition (research level)

Write $l = \ln\lambda$, $l_r = \ln\lambda_r$, $m = \ln M$, and $q = \ln\gamma$. Near the target $S = \beta(l - l_r)$, and the balance gives $S = q + n\,l - m$. The slow equations are $m' = k_\sigma S$ and $l_r' = S/(\beta T)$. Eliminating $l$,

$$
S\left(1 - \frac n\beta\right) = q + n\,l_r - m, \qquad S'\left(1 - \frac n\beta\right) = \left(\frac{n}{\beta T} - k_\sigma\right)S ,
$$

which is the equation above. Dividing the two slow equations gives $m = k_\sigma T\beta\,l_r$ at all times. At the end $S = 0$, hence $l = l_r$ and $q + n\,l - m = 0$. This yields $l = q/(k_\sigma T\beta - n)$. The fibre stress has one target and the geometry has two unknowns. The end state is therefore one point on a line of possible equilibria, selected by the path. Without renewal, $T \to \infty$ at fixed $k_\sigma$, so $l_r = 0$ and the radius returns.

The nonlinear check uses $\sigma \propto \xi^2(\xi^2 - 1)\exp(b(\xi^2 - 1)^2)$, with $\xi$ the stretch of a fibre from its stress-free length, the product of $\lambda_e$ and the preferred stretch. In the renewal equation it replaces $\beta$ by the local slope $\mathrm d(\sigma/\sigma_h)/\mathrm d\ln\lambda_e$ and the rate $1/T$ by the deposition rate $\dot M/M + 1/T$, which is the structure of the homogenised model.

**Return to the old pressure.** In the linear theory the return is exact. The deviation of 1.6% arises because the stress rises more steeply with stretch above the target than below it, so that growth and recovery do not follow the same line (ours).

#### The sphere with elastin, and the mean stress in the study (research level)

**Elastin.** The added material is an equibiaxial neo-Hookean sheet of constant mass with the stress $\propto \xi^2 - \xi^{-4}$, where $\xi$ is its stretch from the stress-free state. Close to the start the condition becomes $(1 - f_e)\,k_\sigma T\beta + f_e\beta_e > n$, with the share $f_e$ of the load and the relative stiffness $\beta_e$ of the elastin. A weak prestretch gives a large $\beta_e$, 50 at 1.02 against 2.6 at 1.5, and this value falls as the wall widens. The sphere is then stable after a small rise of the pressure and unstable after a large one.

The first three rows of the table can be matched with $f_e = 0.1$, but only for a prestretch between 1.018 and 1.024, which was found by search. Other shares need other values, 1.009 to 1.012 at 5% and 1.033 to 1.046 at 20% (ours). The fit does not explain the study, for three reasons:

- The study reports a largest elastin prestretch of about 1.5 [Gebauer et al. 2022, Section 3.1 Prestress], with smaller values towards the outer surface [Gebauer et al. 2022, Section 3.1 Prestress]. With 1.5 in the sphere, shares of 5 to 50% give no end at 140 mmHg and a gain of 0.1 (ours).
- The first rise of the fibre stress stays at 18% in the sphere with 10% elastin and a prestretch of 1.02, against 4% in the study (ours).
- Elastin with $\beta_e = 50$ is stiffer relative to its stress than the collagen of the example, which does not fit the usual picture of a soft network.

The test shows only that material without renewal can make the limit depend on the pressure. The elastic supports of the study were not tested.

**Mean stress.** By the balance of forces on a closed thick sphere with the dimensions of the study at 140 mmHg, the mean wall stress is about 1.7 times its original value (ours, 1.6 with the thin-wall formula), while the stress of each fibre returned to its target. The share of collagen rose from 10 to 12% [Gebauer et al. 2022, Section 3.2 Mechanobiological stability]. This, the elastin, the supports, or the replacement of the spheroid by a sphere may account for the difference. We have not separated them.

#### What the mean life does to the answer (research level)

The condition contains only the product $k_\sigma T$. The duration contains $T$ itself. The value of 15 days comes with a parameter set taken from an earlier study [Gebauer et al. 2024, Section 3 Quasi-1D Tissue patch example], which modelled vessels [Gebauer et al. 2022, Section 3 Numerical examples] and not the heart. For collagen of the healthy heart, 0.6% is synthesised per day [Gebauer et al. 2022, Section 1.2 Fundamentals of G&R, ‘1.2.2 Turnover’] according to a source quoted in. In the renewal model this corresponds to a mean life of 167 days and a half-life of 116 days (ours), within the quoted 80 to 120 days [Gebauer et al. 2022, Section 1.2 Fundamentals of G&R, ‘1.2.2 Turnover’]. With this value every time constant in the table is 11 times longer at the same $k_\sigma T$. The same source states that parameters of this model class have not been developed for the heart muscle [Gebauer et al. 2022, Section 3 Numerical examples]. The time axis of such a simulation should therefore be read as a multiple of $T$.

## 9. Parameter values

**In short.** Many numbers of the examples were chosen so that the model gives a plausible resting state, and others were copied from earlier models. They are not measurements of one person. The speed at which tissue is renewed depends on what is meant: muscle cells are hardly replaced, whereas the collagen around them is.

Values marked “ours” were chosen so that the loop gives a plausible resting state. They are not measurements. The segment and the arteries are given in §2 and the introduction, and the time constants and gains of the reflex in §6.

| Quantity                                     | Value                                                                                                                                                                                                                                                | Origin and population                                                                                                         |
|----------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|
| Left ventricle: $E_{\max}$, $E_{\min}$           | 2.00 [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…], 0.06 [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…] mmHg/mL | Copied by the source from a reference that the version read here does not identify, population unknown (Tlałka et al. 2024)   |
| Pulmonary arterial compliance                | 4.50 mL/mmHg [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…]                                                                                                                        | Given by the source without a reference (Tlałka et al. 2024)                                                                  |
| Right ventricle: $E_{\max}$, $E_{\min}$          | 0.6, 0.04 mmHg/mL                                                                                                                                                                                                                                    | Ours                                                                                                                          |
| Pulmonary resistance                         | 0.10 mmHg·s/mL                                                                                                                                                                                                                                       | Ours                                                                                                                          |
| Venous compliances, systemic and pulmonary   | 30, 10 mL/mmHg                                                                                                                                                                                                                                       | Ours                                                                                                                          |
| Open valves                                  | 0.01 mmHg·s/mL each, plus 0.005 (tricuspid) and 0.01 (pulmonary) of inflow and outflow tracts                                                                                                                                                        | Ours                                                                                                                          |
| Stressed blood volume, $V_0$              | 670 mL, 10 mL per ventricle                                                                                                                                                                                                                          | Ours                                                                                                                          |
| Collagen: exponent, preferred stretch        | 11.2 [Gebauer et al. 2024, Section 3 Quasi-1D Tissue patch example], 1.062 [Gebauer et al. 2024, Section 3 Quasi-1D Tissue patch example]                                                                                                            | Copied by the source [Gebauer et al. 2024, Section 3 Quasi-1D Tissue patch example] from a vascular model, for a tissue patch |
| Mean life, gain                              | 15 days [Gebauer et al. 2024, Section 3 Quasi-1D Tissue patch example], 0.1 per mean life [Gebauer et al. 2024, Section 3 Quasi-1D Tissue patch example]                                                                                             | As above (Gebauer et al. 2024). The gain of 0.2 in §7 is ours                                                                 |
| Renewal of collagen, healthy heart           | 0.6% per day [Gebauer et al. 2022, Section 1.2 Fundamentals of G&R, ‘1.2.2 Turnover’]                                                                                                                                                                | Quoted through a modelling study, species not stated there (Gebauer et al. 2022)                                              |
| Renewal of heart muscle cells, healthy adult | Below 1% per year [Gebauer et al. 2022, Section 1.2 Fundamentals of G&R, ‘1.2.2 Turnover’]                                                                                                                                                           | Quoted through the same study (Gebauer et al. 2022)                                                                           |

Parameters of the examples.

The last two rows show why the word *turnover* needs a subject. Muscle cells are hardly replaced, whereas their contractile proteins and the surrounding collagen are. A growth model of the heart uses the latter.

## 10. Summary and defaults

**In short.** Two models are joined by handing over one flow and one pressure. The exchange can fail although each model is correct, so check it with a shorter step. Let a closed loop run until the beat repeats itself, and report how much blood it contains. For growth, follow the size of the chamber or vessel as well as the stress in its wall.

- An interface exchanges one flow and one pressure, with one condition per side. The distribution over the cut is an assumption.
- Place cuts at wide, straight parts. Use the static pressure at outlets. At a narrow inlet fed from a wide space, use the total pressure.
- Couple 0D circuits implicitly, by adding their resistance to the outlet of the 3D model. If explicit coupling is unavoidable and the inlet pressure is given, keep a backward Euler step well below $2L_3/(Z_c - R_3)$. Other schemes, above all extrapolation, have other limits (§2). Check the error with half the step in either case.
- Do not repeat an exchange without damping. In the example the limit for undamped repetition is half the limit of a single explicit exchange.
- Choose the surroundings by the question: outlet circuits for local flow, a 1D part for wave timing, and a closed loop if the output of the heart may change.
- In a closed loop, set the total blood volume deliberately and report it. Continue until the volumes of two successive beats agree within a stated tolerance, and check that left and right stroke volumes are equal in a heart without leaks or shunts.
- Start from the periodic state of a *calibrated* 0D substitute. A poorly calibrated one saved no beats in our example.
- Do not read causes from differences of filled and emptied volume. Restore the old filling to isolate the effect of the load.
- State whether regulation is included. Without it, results describe the mechanics alone.
- For growth, report $k_\sigma T$, the stiffness ratio $\beta$, and the share of the load on material without renewal, and follow the radius as well as the stress. The condition $k_\sigma T\beta > n$ explains a mechanism and gives no threshold for a heart.

## 11. Open questions

- *Which load controls growth?* Peak stress, mean stress, and stretch lead to different shapes for the same pressure history. The studies read here choose one and do not compare.
- *Which parameters apply to the human heart?* No text read here gives a measured gain. The authors of the ventricular study state that data to validate the microstructural features are lacking [Gebauer et al. 2022, Section 4.5 Experimental validation].
- *Why does the limit of stability depend on the pressure in three dimensions?* Elastin and elastic supports are candidates. A simple test with elastin did not decide it (§8).
- *How accurate is an explicit 3D–0D exchange near the closing of a valve?* There the flow changes fastest, and our example with a half sine does not contain it.
- *How should regulation and growth be joined?* The reflex acts within a minute and growth within months. A set value that itself shifts under lasting high pressure would connect them. None of the texts read here models this.

## 12. Check yourself

1.  A circuit prescribes the pressure at an outlet of a 3D model. May it also prescribe the flow there?
2.  A rigid 3D segment with a given inlet pressure is 2 cm long in a vessel with a wave speed of 5 m/s, and friction is negligible. It is advanced with backward Euler steps. Up to which step is explicit coupling to a matched Windkessel stable? Is this step also accurate?
3.  In the arrangement of §2 without the compliance, with $L_3/\Delta t = 0.04$, $Z_c = 0.05$, and $R_3 = 0$ mmHg·s/mL, is a single explicit exchange per step stable? Is repeating it until convergence possible without damping?
4.  In the second beat after the start of a closed-loop simulation, the left ventricle ejects 8 mL more than the right one. Is this a finding?
5.  Two whole-heart models use the same ventricle and the same arteries but settle at different mean pressures. Neither has an error. Name one parameter that can explain this.
6.  A thin spherical wall, all of whose load is carried by renewed fibres, has $\beta = 20$ and $k_\sigma T = 0.2$. Does its growth end after a rise of the pressure by 10%? By how much does the radius change according to the linear theory, and by how much without renewal?

Answers

1.  No. One condition is set per side. If the pressure is prescribed, the flow is a result and is passed to the circuit.
2.  The limit is $2\ell/c = 8$ ms, slightly less with the compliance included (7.6 ms for the circuit of §2). The error grows fastest close to the limit, so a step well below it is needed. A convergence test with half the step shows the error.
3.  The factor per step is $(0.04 - 0.05)/0.04 = -0.25$, so the single exchange is stable. One repetition multiplies the error by $-0.05/0.04 = -1.25$, so undamped repetition diverges.
4.  No. At the periodic state both stroke volumes are equal in a heart without leaks or shunts. The difference measures the distance of the starting state from it.
5.  The stressed blood volume. A closed loop conserves it, and each value has its own periodic state. Other parts of the circuit, for example the venous compliance, act in the same way.
6.  Yes. $k_\sigma T\beta = 4 > 3$ and $\beta > 3$. The radius grows by the factor $1.1^{1/(4-3)} = 1.10$, or 10%. Without renewal it returns to its original value. This is a statement about the model and not about a heart.

## References

- Brown et al. 2025. Cardiac mechanics modeling: recent developments and current challenges. https://arxiv.org/abs/2509.07971
- Constrained mixture models, twenty years after. Constrained Mixture Models of Soft Tissue Growth and Remodeling – Twenty Years After. https://pmc.ncbi.nlm.nih.gov/articles/PMC8415366/
- Cyron et al. 2016. A homogenized constrained mixture (and mechanical analog) model for growth and remodeling of soft tissue. https://pmc.ncbi.nlm.nih.gov/articles/PMC8378243/
- Fu et al. 2020. Numerical Simulation of the Effect of Pulmonary Vascular Resistance on the Hemodynamics of Reoperation After Failure of One and a Half Ventricle Repair. https://pmc.ncbi.nlm.nih.gov/articles/PMC7090855/
- Gebauer et al. 2022. A homogenized constrained mixture model of cardiac growth and remodeling: Analyzing mechanobiological stability and reversal. https://arxiv.org/abs/2203.12615
- Gebauer et al. 2024. Adaptive integration of history variables in constrained mixture models for organ-scale growth and remodeling. https://arxiv.org/abs/2404.09706
- Hirschvogel et al. 2024. Effective Block Preconditioners for Fluid Dynamics Coupled to Reduced Models of a Non-Local Nature. https://arxiv.org/abs/2408.13668
- Inverse analysis of a 3D–0D closed-loop model. Inverse analysis of patient-specific parameters of a 3D–0D closed-loop cardiovascular model with an exemplary application to an adult tetralogy of Fallot case. https://pmc.ncbi.nlm.nih.gov/articles/PMC12618424/
- Salvador et al. 2023. Real-time whole-heart electromechanical simulations using Latent Neural Ordinary Differential Equations. https://arxiv.org/abs/2306.05321
- Shi et al. 2011. Review of Zero-D and 1-D Models of Blood Flow in the Cardiovascular System. https://pmc.ncbi.nlm.nih.gov/articles/PMC3103466/
- Tilt test in a coupled 3D–0D model, 2015. Simulation of short-term pressure regulation during the tilt test in a coupled 3D–0D closed-loop model of the circulation. https://pmc.ncbi.nlm.nih.gov/articles/PMC4490186/
- Tlałka et al. 2024. Sensitivity analysis of closed-loop one-chamber and four-chamber models with baroreflex. https://pmc.ncbi.nlm.nih.gov/articles/PMC11706439/
- Vignon-Clementel et al. 2006. Outflow boundary conditions for three-dimensional finite element modeling of blood flow and pressure in arteries. https://bloodflow.engin.umich.edu/wp-content/uploads/sites/165/2014/08/BC-CMAME-2006.pdf
- Walley 2016. Left ventricular function: time-varying elastance and left ventricular aortic coupling. https://pmc.ncbi.nlm.nih.gov/articles/PMC5018161/
- Yusuf et al. 2026. Advances in Modeling Techniques for Ventricular Assist Devices: A Comprehensive Review and Future Directions. https://arxiv.org/abs/2609.20518
- Zingaro et al. 2023b. An electromechanics-driven fluid dynamics model for the simulation of the whole human heart. https://arxiv.org/abs/2301.02148
