# Numerical methods and software

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm8-numerical-methods/ · Version 0.7 (2026-12-14) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. The lecture assumes cm1 and, for §4, the activation models of cm6. Readers without a course in numerical analysis should first read §S2 of M1 (weak form) and §§S1 to S3 of M2 (discretisation, time stepping, linear systems). cm5 helps with §§2, 3, and 7.*

## Introduction

The equations of blood flow and of electrical activation in the heart have no general solution by formula. A computer solves them on a mesh, one time step after another. General numerical analysis, covered in M2 (numerics), explains why such a scheme converges when the mesh and the step shrink. In practice neither can shrink far enough. This lecture asks which numerical difficulties are specific to blood flow and heart tissue, which method answers each of them, and what a solution costs.

Two running examples supply the numbers. For flow, they are the ascending aorta and the common carotid artery of an illustrative adult at rest, as in cm1. For tissue, it is a benchmark block of ventricular muscle on which eleven codes were compared.

| Quantity                                     | Value                                                                                                                                   | Origin                                                                                                                                     |
|----------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------|
| Diameter, ascending aorta and common carotid | 32.0 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’] and 8.00 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’] | At rest, adopted by a survey from one study each (cm1) (Williamson et al. 2024)                                                            |
| Peak speed $U$, aorta and carotid         | 0.32–0.71 and 0.23–0.30 m/s                                                                                                             | Ours, from surveyed Reynolds numbers (cm1)                                                                                                 |
| Kinematic viscosity $\nu$ of blood          | $3.30\times10^{-6}$ m²/s                                                                                                                             | From 3.5 mPa·s and 1060 kg/m³, assumed (cm1)                                                                                               |
| Pulse wave speed $c$                      | about 5 m/s [Westerhof et al. 2020, Pulse Wave Velocity]                                                                                | At 20 years, from the carotid to the femoral artery, secondary source (Westerhof et al. 2020). For the carotid itself cm3 finds 6 to 8 m/s |
| Heart rate                                   | 1.2 Hz, one beat in 833 ms                                                                                                              | Our choice                                                                                                                                 |
| Tissue block                                 | 20 × 7 × 3 mm [Niederer et al. 2011, Table 3]                                                                                           | Benchmark definition (Niederer et al. 2011)                                                                                                |

Four difficulties follow from these numbers. Blood moves fast against its viscosity, so transport dominates diffusion on every affordable mesh. Blood is incompressible, so the pressure has no equation of its own. The electrical front in tissue is thinner than a millimetre and rises in about a millisecond. The pressure wave in an artery runs much faster than the blood.

**Overview.** §§1–5 treat these difficulties in the same order: symptom, small example, remedy, and price. The pressure takes two sections, one on the choice of functions (§2) and one on its separation from the velocity (§3). §6 turns to the linear systems, §7 to reported costs, and §8 to open-source software. §9 lists the methods with their prices.

**Related lectures.** The flow equations and regimes are in cm1, the one-dimensional equations in cm3, fluid–structure interaction in cm5, tissue and activation models in cm6, and coupled problems in cm7. How to verify a code and a mesh is the subject of cm10. Stencils, stability regions, operator splitting, and the conjugate gradient method are treated in M2, and weak forms in M1 (analysis).

## Background

The ideas below are standard background, not read for this lecture. M1 and M2 treat them in detail.

**Mesh and unknowns.** The finite element method divides the domain into elements and describes each field by its values at nodes, with a simple function in between. A linear element joins the nodal values by straight lines, and a quadratic one by parabolas. The finite volume method stores averages over cells and balances the flux through their faces. The unknown numbers are the *degrees of freedom*. A linear element for flow in three dimensions has four per node, three velocity components and one pressure.

**Galerkin’s choice.** A finite element solution satisfies the equation in a weighted average sense. Multiply the equation by a test function, integrate, and require the result to vanish for every function of a chosen space. Integration by parts then moves derivatives from the solution to the test function, which gives the weak form. In the Galerkin method the test functions come from the same space as the solution. On a uniform mesh in one dimension, linear elements then turn a first derivative into a central difference.

**Explicit and implicit steps.** An explicit method computes the new values directly from the old ones. Each step is cheap, and above a limiting step length errors grow without bound. An implicit method solves a system of equations for the new values, so its steps cost more and can be longer. Operator splitting advances the parts of an equation in turn, at the price of an additional error.

**Order.** A scheme has order $p$ if halving the step or the spacing divides its error by about $2^p$. A first-order scheme halves the error, and a second-order scheme quarters it.

**Three step limits.** Let $h$ be the mesh spacing. In an explicit scheme, transport at speed $U$ allows steps up to about $h/U$, waves at speed $c$ up to about $h/(c+U)$, and diffusion with coefficient $D$ up to $h^2/2D$ on a line. Take $h = 1$ mm. Blood at 0.71 m/s allows 1.4 ms, and a pulse wave at 5 m/s allows 0.18 ms. Halving the mesh halves the first two limits and quarters the third.

## 1. Transport that dominates diffusion

**In short.** Flowing blood carries its momentum along much faster than viscosity can smooth it out. A standard scheme on an ordinary mesh then produces a zigzag that has nothing to do with the flow. Adding a little artificial viscosity removes the zigzag. The modern recipe adds it only along the flow and only as much as needed, because too much of it blurs the solution.

**Symptom.** Dominant transport produces oscillations from node to node, mainly in the velocity [Tezduyar 1992, I. Introduction]. The controlling number is the cell Péclet number, which compares transport with diffusion across one mesh cell: $$
\mathrm{Pe}_h = \frac{U h}{2\nu} .
$$ The Galerkin method can oscillate when $\mathrm{Pe}_h > 1$. M2 derives this threshold with other letters, $\mathrm{Pe}_h = \vartheta h/2\varepsilon$.

In the aorta at peak flow a mesh of 1 mm gives $\mathrm{Pe}_h = 48$ to 108, and in the carotid 35 to 45 (ours). Reaching $\mathrm{Pe}_h = 1$ in the aorta needs a spacing of 21 µm at the lower speed and 9 µm at the higher one. A 5 cm piece of the aorta filled with cubes of 21 µm would have 4 billion of them. The oscillation therefore has to be prevented by the scheme.

**Small example.** As in M2, a quantity $u$ is carried at speed $U$ through a unit length and diffuses with coefficient $\nu$, with $u=0$ at the inlet and $u=1$ at the outlet. The exact solution is zero almost everywhere and rises to one in a thin boundary layer at the outlet. Figure 1 solves this on ten elements. At $\mathrm{Pe}_h = 5$ the Galerkin solution swings down to −0.70. First-order upwinding, which looks only at the upstream neighbour, does not oscillate and smears the layer: at the last interior node it gives 0.091 instead of 0.000045. The third method passes through the exact values.

**Figure 1.** A coarse mesh makes the Galerkin solution oscillate (left), full upwinding smears the layer (centre), and the streamline-upwind method with the optimal parameter matches the exact nodal values (right). *Try:* lower the cell Péclet number to 1, where the oscillation disappears, then raise it to 20. One dimension, constant speed, no source. The exact match is special to this case.

**Remedy.** The streamline-upwind/Petrov–Galerkin method (SUPG) uses test functions that differ from the functions of the solution. It changes the test function $w$ to $w + \tau_s\,\mathbf u\cdot\nabla w$, so that it leans against the flow. The parameter $\tau_s$ is a time. With linear elements in one dimension, constant speed, and no source, the change has the same effect as an extra viscosity $\tau_s U^2$ that acts only along the flow. The three methods in the figure then differ in one number, the extra viscosity divided by $\nu$:

| Method             | Extra viscosity / $\nu$ | At $\mathrm{Pe}_h = 5$ |
|--------------------|---------------------------|------------|
| Galerkin           | 0                         | 0          |
| First-order upwind | $\mathrm{Pe}_h$                   | 5          |
| SUPG, optimal      | $\mathrm{Pe}_h\coth\mathrm{Pe}_h - 1$                   | 4.0        |

Extra viscosity along the flow (ours, one dimension, linear elements).

The optimal value makes the nodal values exact on this line. With a source that varies along it they are no longer exact (research depth).

The amount is not so different from upwinding. The difference is in how it enters. The residual is what remains when the computed solution is inserted into the equation. SUPG multiplies the whole residual of the momentum equation, including pressure, body force, and time derivative. The added terms vanish for the exact solution [Tezduyar 1992, I. Introduction], so the method stays *consistent*: the exact solution satisfies it. Plain upwinding changes the equation itself.

Finite volume codes have the same problem [Tezduyar 1992, I. Introduction] and answer it with the choice of flux, for example a second-order upwind scheme [Al-Jumaily et al. 2024, 2.2. CFD Setup] in a published simulation of a healthy aorta.

**Price.** The parameter plays an important role in the accuracy [Tezduyar and Sathe 2002, 1. Introduction], and in three dimensions no formula gives exact values. Over-stabilisation [Tezduyar 1992, VI. Concluding Remarks] adds numerical diffusion. A thicker computed boundary layer lowers the wall shear stress. The scheme and its parameter therefore belong in the description of a simulation.

#### The optimal parameter on a line (research level)

The optimal value follows from asking for exact nodal values. With the total viscosity $\nu' = \nu + \tau_s U^2$, $q = Uh/2\nu'$, and the differences $d_j = u_j - u_{j-1}$, the scheme reads $(1-q)\,d_{j+1} = (1+q)\,d_j$. Neighbouring differences therefore grow by the factor $(1+q)/(1-q)$. The exact solution grows by $e^{2\mathrm{Pe}_h}$ over one cell. The two agree if $q = \tanh\mathrm{Pe}_h$, which gives $$
\tau_s = \frac{h}{2U}\left(\coth\mathrm{Pe}_h - \frac{1}{\mathrm{Pe}_h}\right) .
$$

With a source that varies along the line the nodal values are no longer exact. For the source $\sin 3\pi x$ at $\mathrm{Pe}_h = 5$ the largest nodal error is 3% of the largest value (ours).

#### The stabilisation parameter in three dimensions (research level)

A common definition combines three time scales, one for transport, one for the time step, and one for diffusion (Tezduyar and Sathe 2002): $$
\tau_s = \left[\left(\frac{2U}{h}\right)^2 + \left(\frac{2}{\Delta t}\right)^2 + \left(\frac{4\nu}{h^2}\right)^2\right]^{-1/2} .
$$ For the aorta at $U = 0.32$ m/s, $h = 1$ mm, and $\Delta t = 1$ ms, the three scales are 1.56, 0.50, and 76 ms, and the result is $\tau_s = 0.48$ ms (ours). The smallest scale controls the sum, and here that is the time step. The extra viscosity along the flow, $\tau_s U^2$, is 15 times that of blood. It multiplies the residual, so it acts only where the computed flow fails to satisfy the equations.

The dependence on $\Delta t$ has a side effect. With a step ten times shorter $\tau_s$ falls by a factor of 9.5, and the extra viscosity from 15 to 1.5 times that of blood (ours). The stabilisation weakens just when the user expects a better answer. A study that refines only the time step changes the spatial scheme as well. Space and time should be refined together, or the definition of $\tau_s$ should be reported.

Variational multiscale methods derive similar terms from a model of the motion below the mesh size. A cardiovascular flow solver offers both, and states that both stabilise the velocity–pressure pair and transport-dominated regimes [Africa et al. 2023, Section 2.3 Numerical methods].

## 2. Pairs of velocity and pressure functions

**In short.** Blood hardly changes its volume, and the pressure is whatever is needed to keep it that way. On a mesh, some patterns of pressure push equally on all sides of every node and have no effect on the computed flow. A method that allows such patterns can return a checkerboard instead of a pressure. Either describe the velocity more finely than the pressure, or add a term that penalises the pattern.

**Symptom.** The velocity looks plausible, and the pressure alternates from node to node. The cause is an unsuitable combination of functions for velocity and pressure [Tezduyar 1992, I. Introduction]. Wall loads are computed from the pressure, so the error matters even if the velocity is correct.

The pressure enters the weak form in one place. Multiply the momentum equation by a velocity function $\mathbf v$ that vanishes on the walls, and integrate. Integration by parts turns $\int\nabla p\cdot\mathbf v$ into $-\int p\,\nabla\cdot\mathbf v$ (M1). A pressure for which this integral is zero for every velocity function of the mesh has no effect on the computed flow, and the equations cannot determine it.

**Small example.** Consider slow flow in a square cavity whose upper side moves. Describe velocity and pressure by the same bilinear functions on a grid of 12 × 12 cells. For a pressure that is +1 and −1 on alternating nodes the integral is zero for every interior velocity function. On this grid there are eight such independent pressures. One is the constant, which is legitimate because only pressure differences act on the flow. The other seven are artefacts (ours).

Figure 2 shows the pressure when a small stabilising term is added, so that the system can be solved at all. With a strength of $\beta = 0.001$ an alternating pattern covers the field, a mixture of the seven, and the largest pressure is 77 instead of 9.9. At $\beta = 0.05$ to 0.1 the field agrees with the reference within 3 to 4%. At $\beta = 1$ the pattern is gone, and so are the peaks in the corners, with an error of 36%.

**Figure 2.** Equal functions for velocity and pressure give an alternating pattern when the stabilisation is weak and a flattened pressure when it is strong (left). Quadratic velocity with linear pressure needs no stabilisation (right). *Try:* raise the strength from 0.001 to 0.1 and then to 10, and watch the corners at the top. Slow steady flow in a cavity driven at the top with a smooth speed profile. The two sides use the same pressure nodes.

**The condition.** The pair has to satisfy a discrete inf-sup condition. M1 introduces an inf-sup condition for a single unknown, and here it is needed for a pair. For a velocity space $V_h$ and a pressure space $Q_h$ it asks for a number $b > 0$, independent of the mesh, with $$
\min_{q\in Q_h}\ \max_{\mathbf v\in V_h}\ \frac{\int q\,\nabla\cdot\mathbf v}{\lVert\nabla\mathbf v\rVert\,\lVert q\rVert} \ \ge\ b .
$$ The minimum runs over nonzero pressures with mean zero. The two norms are the root-mean-square sizes of the velocity gradient and of the pressure. In words, every pressure pattern must be felt by some velocity, and not arbitrarily weakly on fine meshes. The condition excludes equal-order continuous elements [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…]. It can be computed on a small grid:

| Cells per side | Equal order: patterns not felt (without the constant) | Equal order: weakest pattern that is felt | Quadratic velocity: weakest pattern |
|----------------|-------------------------------------------------------|-------------------------------------------|-------------------------------------|
| 4              | 7                                                     | 0.19                                      | 0.47                                |
| 8              | 7                                                     | 0.11                                      | 0.46                                |
| 12             | 7                                                     | 0.07                                      | 0.46                                |

Discrete inf-sup values $b$ in the square cavity (ours).

For equal order $b = 0$ because of the seven silent patterns, and the remaining ones are felt more and more weakly as the mesh is refined. For quadratic velocity the value changes little. It is still 0.45 on 40 cells per side, where that of equal order has fallen to 0.02.

**Remedy.** There are two. The first is a stable pair, such as quadratic velocity with linear pressure, called the *Taylor–Hood* element. The second keeps equal functions and adds a stabilising term. The pressure-stabilising/Petrov–Galerkin method (PSPG) adds the residual of the momentum equation multiplied by $\nabla q$. It is one of the most popular stabilisations [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…]. One solver simulated an aorta with linear elements for both fields and SUPG–PSPG stabilisation [Africa et al. 2023, Section 4.3 Application to a vascular case (Test III)].

**Price.** On the grid of the figure, quadratic velocity needs 1,227 unknowns and the equal-order pair 411 (ours). This compares the same cells, not the same accuracy. The equal-order pair has a parameter instead, with a wrong value in both directions.

**Heart muscle.** Muscle is treated as nearly or fully incompressible. Its mixed form, with a separate pressure, needs a pair that satisfies the same condition [Brown et al. 2025, Section 7 Numerical formulations]. The usual elements are discussed at research depth.

#### Elements for heart muscle (research level)

Low-order elements that enforce incompressibility by a penalty are known to suffer from mesh locking and pressure instability [Brown et al. 2025, Section 7 Numerical formulations]. Locking makes the computed tissue too stiff. For the mixed form a recent review calls Taylor–Hood the most common choice [Brown et al. 2025, Section 7 Numerical formulations]. It adds that such elements are not sufficiently robust at large strains [Brown et al. 2025, Section 7 Numerical formulations], so that low-order pairs are favoured in practice [Brown et al. 2025, Section 7 Numerical formulations].

The review names two further routes (Brown et al. 2025). A widely used low-order pair, trilinear displacement with constant pressure, is only marginally stable and can show spurious pressures [Brown et al. 2025, Section 7 Numerical formulations]. Linear tetrahedra with added stabilising terms [Brown et al. 2025, Section 7 Numerical formulations] are the other.

#### Pressure stabilisation at small time steps (research level)

Earlier work reported that for PSPG a sufficiently small time step necessarily leads to an unstable pressure [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…]. This would be inconvenient for pulsatile flow, where the step is set by the pulse. A later analysis of the time-dependent Stokes equations (slow flow without the transport term) proved error bounds without a restriction on the length of the step [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…] and showed that the instability does not occur with a suitable initial velocity [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…]. The bounds hold for regular solutions [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…], and the fully discrete analysis was made for the backward Euler scheme [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…]. From this we conclude that a pressure that oscillates only in the first steps of a simulation may point to the initial condition.

#### The example of the cavity (research level)

Neither pair of the example conserves volume exactly in each cell. The largest net flow out of a cell is 9 to 15 times larger with the stabilised pair at $\beta = 0.05$ and 0.1 than with quadratic velocity (ours).

Two simplifications separate the example from PSPG. We add $-\beta h^2\,(\nabla p,\nabla q)/\mu$ alone, without the rest of the residual, so the exact solution does not satisfy the modified equations. This is part of the reason why the pressure flattens at large $\beta$. The inf-sup values are measured with the gradient norm of the velocity and the mean-square norm of the pressure, on uniform square grids. Triangles and other boundary conditions give other values.

## 3. Splitting velocity from pressure

**In short.** Solving for velocity and pressure together is expensive. Many codes first move the fluid without caring about its volume, and then correct the result with a pressure. This is much cheaper per step. The correction disturbs the flow close to walls and openings, which is where the results are often read. Between walls, keeping the old pressure in the first step makes the error much smaller. At an opening, an error of the pressure can remain however short the step is.

**Symptom.** The equations for velocity and pressure are coupled, and the coupled system is costly to solve (§6). Splitting schemes [Dong 2015, Section 1 Introduction] separate them and are in common use. This splitting separates a constraint from the motion, while that of §4 separates two processes. Its symptom is an error of pressure and wall shear stress that is largest at the boundary. Refining the mesh does not remove it.

**Small example.** One step of a *projection method* solves the momentum equation for an intermediate velocity [Griffith 2017, Section 4 Solution methodology] without the constraint, and then projects it onto the divergence-free fields [Griffith 2017, Section 4 Solution methodology]. Write $\mathbf u^*$ for the intermediate velocity and $\phi$ for the correction: $$
\rho\,\frac{\mathbf u^* - \mathbf u^{n}}{\Delta t} = -\nabla p^{\,\text{old}} + \mu\nabla^2\mathbf u^* + \mathbf f, \qquad
\nabla^2\phi = \frac{\rho}{\Delta t}\,\nabla\cdot\mathbf u^*, \qquad
\mathbf u^{n+1} = \mathbf u^* - \frac{\Delta t}{\rho}\nabla\phi .
$$ Requiring $\nabla\cdot\mathbf u^{n+1} = 0$ in the third equation gives the second. The new pressure is $p^{\,\text{old}} + \phi$. Two versions differ in one term. The pressure is *left out* of the first step if $p^{\,\text{old}} = 0$, and *kept* if it is the pressure of the previous step.

The equation for $\phi$ needs a condition at the wall that the original problem does not have. The wall-normal velocity is already correct, so $\phi$ gets zero slope across the wall. True pressure gradients across a wall are in general not zero. The tangential gradient of $\phi$ also moves the fluid along the wall, where it should stick.

Figure 3 shows the result for a channel 8 mm high, the diameter of the carotid, with an oscillating flow at 1.2 Hz whose exact solution we prescribed. Walls close the channel above and below. The error plotted is the one due to splitting alone. The reference repeats the two steps within each time step until the velocity is divergence-free, and uses the corrected pressure update described under the remedy.

**Figure 3.** The splitting error of the pressure is largest at the walls and is much smaller when the old pressure is kept in the first step (teal) than when it is left out (magenta). Each point shows the largest error over one cycle, after the start has died away. *Try:* shorten the time step from 8 to 0.5 ms and compare how fast the two curves flatten. One wavelength of a prescribed oscillating flow between two walls, without an outlet and without the transport term. Other flows give errors of other sizes.

| Time step | Wall shear stress error, pressure left out | Pressure kept | Error of the time step itself |
|-----------|--------------------------------------------|---------------|-------------------------------|
| 8 ms      | 10.6%                                      | 0.7%          | 3.4%                          |
| 4 ms      | 5.4%                                       | 0.2%          | 1.7%                          |
| 1 ms      | 1.4%                                       | 0.01%         | 0.4%                          |

Largest errors over one cycle in the closed channel, as a share of the amplitude of the wall shear stress (ours). The wall shear stress is taken from the intermediate velocity, which sticks to the wall.

With the pressure left out, the error halves with the step. It exceeds the error of the time-stepping formula itself by a factor of about three, so splitting controls the accuracy. With the pressure kept the error of the shear stress quarters when the step is halved, and is negligible in this channel.

**Outlets.** An open side changes this. The stress there is prescribed and has two parts, the pressure and a viscous part $\mu\,\partial u_n/\partial n$. The correction needs a value, and the obvious choice is the change of the prescribed one. The viscous part is then lost. We opened one side of the channel and kept the old pressure. The pressure error at the outlet stayed at about 4% of the amplitude for every step from 8 to 1 ms, the size of the lost viscous part. If the outlet pressure is constant, this error sits in a layer that a shorter step makes thinner and not weaker: it falls to half within 0.02 mm at 4 ms and 0.005 mm at 1 ms. With an outlet pressure that varied as strongly as the pressure in the channel, the wall shear stress on the opposite side was affected as well. Its error was 6.2% at 4 ms and 1.5% at 1 ms, more than three times the error of the time step itself (ours).

**Remedy.** Keep the old pressure, and check the result near outlets. A study of 38 aneurysms used such a scheme, in which the tentative velocity is computed with the pressure of the previous step [Evju et al. 2017, Methods], and states second-order convergence in time and space [Evju et al. 2017, Methods].

If an error remains, the two steps can be repeated within the time step. In the open channel with the varying pressure, one repetition lowered the error of the wall shear stress from 6.2 to 0.2% at 4 ms. The pressure error at the outlet stayed at 4% even after ten passes. Removing it needs a *corrected update*, which also subtracts $\mu\nabla\cdot\mathbf u^*$ from the pressure and so restores the viscous part. With this update the error at the outlet, again at 4 ms, was 3.0% after one pass and 0.03% after two (ours). The projection step can also serve as a preconditioner for the coupled system (§6), which eliminates the splitting error [Griffith 2017, Section 4 Solution methodology].

**Price.** Splitting replaces one coupled solve by several simpler ones. The cost moves into the boundary conditions, because each of the two steps needs an artificial one [Griffith 2017, Section 4 Solution methodology]. Our test agrees with the warning that high-order accuracy may not be possible with outflow boundaries [Griffith 2017, Section 4 Solution methodology], and every arterial model has outlets. Backflow at an outlet and the fast feedback between flow and a light wall are separate instabilities and are treated in cm5.

#### Thickness of the layer at the wall (research level)

The steepest part of the error arises where the correction has the wrong slope. In one time step viscosity carries a disturbance over a distance of about $\sqrt{\nu\Delta t}$, which is 0.057 mm at 1 ms and 0.115 mm at 4 ms for blood. The physical viscous length of the pulse, $\sqrt{\nu/\omega}$ with $\omega = 2\pi\times1.2$ Hz, is 0.66 mm (cm1). With the pressure left out, the numerical layer is thus several times thinner than the physical one and comparable with the first cells of a mesh refined at the wall. With the pressure kept, the layer in our channel is thinner still. It is close to $\omega\Delta t\sqrt{\nu/\omega}$, 0.02 mm at 4 ms, and halves with the step. On a coarser mesh such a layer cannot be seen and still spoils the first cell.

With the pressure left out, the figure shows two parts: a steep part next to the wall and a slow variation across the whole channel. The largest error of the wall pressure falls from 1.5% at 4 ms to 0.5% at 1 ms, more slowly than the step. With the pressure kept it falls from 0.16% to 0.04%, about in proportion to the step. The second order of the wall shear stress thus does not extend to the pressure at the wall. The corrected update also removes the false slope at the wall. Here it leaves 0.03% at 4 ms and 0.002% at 1 ms after one pass (ours). The variants are standard background and were not read for this lecture.

The closed channel has smooth, fixed, flat walls. Every run starts with the fluid at rest. The scheme only adds changes to the pressure, so a viscous part that is contained in the starting pressure would stay in it.

#### The open channel (research level)

In the open channel, fluid moves through a flat side opposite the wall, the velocity across the channel grows with the square of the distance from the wall, and the viscous part is 4% of the pressure amplitude. The first step uses the stress at the new time, and the correction at the outlet is the change of the prescribed pressure. The errors are differences from the reference, which repeats the corrected update to convergence. They are the largest values over one settled cycle. A second calculation, which solves for the settled cycle directly and has no start, gives the same values.

With a constant outlet pressure the error of the wall shear stress is of second order, 2.2% at 4 ms and 0.14% at 1 ms, and nothing is left of the pressure error 1 mm from the outlet. With the varying pressure, whose amplitude equals that of the pressure difference across the channel, the error at the outlet is the same and a second part reaches across the channel. At 1 mm from the outlet it is 2.0% at 4 ms and 0.5% at 1 ms. This part falls with the step and disappears when the two steps are repeated (ours).

Keeping the old pressure is not better in every case. With the pressure left out, the error of the wall shear stress at 4 ms is 72% for the constant outlet pressure. For the varying one it is only 0.5%. The exact pressure in this case happens to vanish at the wall. The pressure error at the outlet is 4% in both (ours). Corners where an outlet meets a wall are not covered.

## 4. The activation front

**In short.** When the heart is activated, the voltage of each cell jumps within about a millisecond, and the jump sweeps through the muscle as a narrow front. Across the fibres the front is only a fifth of a millimetre thick. A mesh that is too coarse gives it a false speed and can stop it. A fine mesh needs tiny time steps if the scheme is simple. Most codes split the problem, so that each part gets a suitable method.

The equations are those of cm6. The transmembrane potential $v$ spreads by diffusion and is driven by ionic currents, which depend on gating variables at every point. The diffusion coefficient $D = K_m/(\chi C_m)$, the tissue conductivity divided by the membrane area per volume and the membrane capacitance (cm6), is 0.095 mm²/ms along the fibres and 0.0126 mm²/ms across them with the values of the benchmark.

**Symptom in space.** The computed wave travels at the wrong speed and still looks like a wave. In the benchmark, for most codes the wave became faster as the mesh was refined [Niederer et al. 2011, (a). Results]. At a spacing of 0.5 mm the last activation time had errors of about 180–230% [Niederer et al. 2011, (a). Converging simulations] in most codes, and two codes showed that the error can be smaller [Niederer et al. 2011, (a). Converging simulations]. Even at 0.1 mm it ranged from 37.8 to 48.7 ms [Niederer et al. 2011, (a). Converging simulations], for a converged value between about 42.5 and 43 ms [Niederer et al. 2011, (a). Converging simulations].

**Small example.** We take the simplest equation with a travelling front, $\partial_t v = \partial_x(D\,\partial_x v) + k\,v(v-v_\text{th})(1-v)$, for which the speed $\vartheta$ is known exactly (cm6). Here $v$ is scaled from 0 at rest to 1 in the excited state, $v_\text{th}$ is the threshold, and $k$ is a rate. With $v_\text{th} = 0.1$ and $k = 11.8$ ms⁻¹, chosen to give 0.6 m/s along the fibres, the same equation gives 0.22 m/s across them. The rise from 10% to 90% takes 0.56 mm along the fibres and 0.20 mm across.

**Figure 4.** The same mesh resolves the front along the fibres (teal) and misses it across them (ochre). Left: the front sampled at the nodes. Right: speed on the mesh relative to the exact speed, for a lumped mass matrix (solid) and a consistent one (dashed), with the current evaluated at the nodes. *Try:* raise the spacing from 0.1 to 0.25 mm, the value often quoted as sufficient, and then to 0.65 mm. A plane front on a line with a simple cubic current, and time steps short enough not to matter. Ionic models with a steeper rise need finer meshes.

The two curves for each direction differ in the treatment of the time derivative. Linear elements couple the rates of change at neighbouring nodes through the mass matrix. Adding up each row onto the diagonal, called mass lumping, removes the coupling and makes explicit steps possible.

| Spacing | Lumped, along | Lumped, across | Consistent, along | Consistent, across |
|---------|---------------|----------------|-------------------|--------------------|
| 0.1 mm  | 99%           | 93%            | 101%              | 105%               |
| 0.2 mm  | 96%           | 81%            | 103%              | 108%               |
| 0.5 mm  | 84%           | 40%            | 108%              | 87%                |

Speed on the mesh, as a share of the exact speed (ours). The ionic current is evaluated at the nodes.

With the current evaluated at the nodes, the lumped front is always too slow, and it stops altogether at about 0.63 mm across the fibres and 1.7 mm along them. The consistent matrix makes it too fast on moderate meshes. If the potential is interpolated and the current integrated inside each element, both are too fast: across the fibres the consistent matrix gives 124% at 0.2 mm and 215% at 0.5 mm, and the lumped one 128% and 232% (ours). The description of a code should state both choices.

The error differs between the directions, so a higher conductivity along the fibres does not correct a delay across them.

**Symptom in time.** An explicit scheme fails above a step that shrinks with the square of the spacing. For the standard seven-point difference formula in three dimensions, $$
\Delta t \ \le\ \frac{h^2}{2\,(D_\text{along} + 2D_\text{across})} ,
$$ which is 0.042 ms at 0.1 mm and 0.010 ms at 0.05 mm for the benchmark (ours). This agrees with the observation that three codes ran with 0.04 ms and failed with 0.05 ms [Niederer et al. 2011, (b). Failed simulations]. One beat at 0.1 mm then takes 20,000 steps.

**Stiffness of the ionic model.** The variables of the model change on very different scales, with typically a factor of 100 to 1000 between fast and slow [Coudière et al. 2017, Introduction]. For the gates this is stiffness at every node, which refining the mesh does not change. Take a gate that relaxes towards 1 with a time constant of 0.02 ms, and a step of 0.05 ms. The explicit Euler step multiplies the distance to the target by $1 - 0.05/0.02 = -1.5$. The distance grows from step to step, and the gate leaves the interval from 0 to 1. If the voltage is held fixed during the step, the exact solution is an exponential, which takes a gate from 0 to 0.92 in one step. This is the *Rush–Larsen* method, which keeps the gate within 0 and 1 at any step [openCARP manual 7.0, Section 3.1.1 Hodgkin-Huxley dynamics].

**Remedy.** The common solution combines three choices.

1.  Split reaction from diffusion. The currents are integrated at each node separately, and the diffusion by one linear system for the whole mesh.
2.  Integrate the gates with exponentials and the diffusion implicitly, so that neither limits the step.
3.  Use a finer mesh and shorter steps for electricity than for mechanics. Reported values are a few hundred microns [Brown et al. 2025, Section 7 Numerical formulations] with sub-millisecond steps [Brown et al. 2025, Section 7 Numerical formulations] for electricity, and 1 to 5 mm [Brown et al. 2025, Section 7 Numerical formulations] with steps of about 1 ms [Brown et al. 2025, Section 7 Numerical formulations] for mechanics.

If only the arrival time is needed, an eikonal model avoids the front altogether. It works on much coarser grids [Sali 2016, thesis, Abstract], and some situations are not well captured by it [Sali 2016, thesis, Abstract].

**Price.** An implicit step removes the stability limit and leaves the accuracy limit. In one published test a step of 0.05 ms gave a last activation 10% later than a step of 0.005 ms, with the same scheme and mesh (research depth). The ionic model remains a large item. One human cell model needs 50 exponentials at every node [Coudière et al. 2017, Introduction] per evaluation, and such evaluations are the predominant load [Coudière et al. 2017, Introduction].

#### The mass matrix in the benchmark (research level)

In the benchmark two codes were much less sensitive to the mesh. The developers of one suggested as a possible reason [Niederer et al. 2011, 6. Discussion] that neither lumps the mass matrix. In both, activation times on coarse meshes rose substantially with lumping [Niederer et al. 2011, 6. Discussion]. In one of the two the wave slowed slightly as the mesh was refined [Niederer et al. 2011, (a). Results], as in our example with the consistent matrix and the nodal current. The other differed most from the remaining codes on the finest mesh, so less sensitivity to the mesh is not the same as agreement.

The treatment of the current was tested in one code. Two ways of evaluating it inside the elements changed the results by up to 8% at 0.1 mm [Niederer et al. 2011, 6. Discussion].

#### Implicit runs of the benchmark (research level)

The developers of the commercial code LS-DYNA ran the benchmark at 0.1 mm with a step of 0.05 ms. Two explicit schemes failed, and two implicit ones succeeded [L’Eplattenier et al., LS-DYNA report, ¶38]. Their last activation times were 44.2 [L’Eplattenier et al., LS-DYNA report, t3] and 46.1 ms [L’Eplattenier et al., LS-DYNA report, t3], against 40.8 ms [L’Eplattenier et al., LS-DYNA report, t3] from one of the explicit schemes with a step ten times shorter. The converged range from the benchmark is 42.5 to 43 ms. The report calls the implicit results accurate. They are 3 to 7% above the upper end of this range (ours), while the explicit scheme with the short step ends below it. The comparison with the range therefore mixes the error of the step with that of the mesh. The bidomain scheme of the same report isolates the step: 44.4 ms [L’Eplattenier et al., LS-DYNA report, t3] at 0.05 ms and 40.4 ms [L’Eplattenier et al., LS-DYNA report, t3] at 0.005 ms on the same mesh of 0.1 mm.

#### The rule of 0.25 mm and the order of the gate update (research level)

The spacing of 0.25 mm is often quoted as sufficient, and the benchmark authors question it. In our example it slows the lumped front by 6% along the fibres and by about a quarter across them. An error of 5% needs 0.24 mm along the fibres and 0.09 mm across. The relevant quantity is the number of intervals on the rise of the front, about 2.3 for 5%. A reaction–diffusion model is elsewhere said to need a scale of 0.1 mm [Pezzuto et al. 2017, 1. Introduction]. Both statements are made without a direction or a tolerance, and neither should be used as a guarantee.

The exponential update is exact only for a frozen voltage. During the upstroke the voltage changes within one step, so the method as a whole is of first order. Methods of higher order in the same spirit have been constructed (Coudière et al. 2017). A stable gate at a long step is therefore no evidence of an accurate upstroke.

## 5. One-dimensional wave schemes

**In short.** The pressure pulse runs along an artery many times faster than the blood itself. A simple scheme must not let the pulse cross more than one mesh cell in a step, so the pulse and the shortest vessel piece set the time step. Schemes without this limit exist. Some of them flatten the pulse, which looks like the damping of a soft wall.

**Symptom.** The one-dimensional equations of cm3 carry waves at speed $c$. In explicit schemes this speed dictates the time step [Acosta et al. 2014, Section 1 Introduction], although it may be at least ten times the speed of the blood [Acosta et al. 2014, Section 1 Introduction] for typical parameters. In our aorta the ratio is 7 at the highest peak speed (ours). The limit is the CFL condition, a Courant number of at most one for the schemes used here: $$
\mathrm{Co} = \frac{(c+U)\,\Delta t}{h} \le 1 .
$$ With $c = 5$ m/s, $U = 0.71$ m/s (the highest peak speed in our aorta), and $h = 1$ cm the step is at most 1.75 ms, or 476 steps per beat. Transport alone would allow 14 ms, eight times as much (ours). The limit applies to the smallest cell of the network. One vessel piece of 1 mm brings the whole model to 4,760 steps per beat, unless each vessel takes its own step.

**Small example.** In a uniform vessel without friction, a small pulse travels without changing its shape, so every change is an error. Figure 5 sends a pulse with a standard deviation of 10 cm, or 20 ms, over a distance of 1 m. With a spacing of 1 cm and Co = 0.5, the first-order upwind scheme delivers 82% of its height, a first-order implicit scheme 63%, and the Lax–Wendroff scheme, an explicit scheme of second order, nearly 100%. At Co = 1.2 the two explicit schemes are unstable. The implicit scheme runs at any step, and at Co = 5 the pulse keeps 38% of its height.

**Figure 5.** A pulse after 1 m of travel, which should arrive unchanged (grey). The upwind scheme (ochre) and the implicit scheme (blue) flatten it, and the second-order scheme (teal) preserves it up to a Courant number of one. *Try:* raise the Courant number from 0.5 past 1, then return to 0.5 and coarsen the mesh to 4 cm. One wave in one direction, constant speed, no friction, no reflections, and a speed of 5 m/s.

The loss of the upwind scheme acts like a diffusion, the numerical diffusion of M2, which falls with the spacing. To lose only 1% of the height, the spacing would have to be 0.4 mm (ours, formula at research depth).

**Remedy.** Use at least second order in space and time. A review of the one-dimensional equations presents an explicit second-order finite volume scheme [Kim and Tithof 2025, Section 5.2 Steps for MUSCL implementation]. A simulation of a network of 37 segments chose a high-order scheme because it carries waves without excessive dispersion and diffusion errors [Alastruey et al. 2011, Numerical solution].

**Price.** Explicit schemes pay with the step, and implicit first-order schemes with false damping. Friction and a viscoelastic wall damp the pulse as well (cm3). If a wall viscosity is fitted to measured pulses with a damping scheme, the fitted value contains the numerical damping. Halving the mesh at a fixed Courant number exposes the numerical part.

#### Height of the damped pulse (research level)

The error of the upwind scheme acts like a diffusion with coefficient $\tfrac12 c h(1-\mathrm{Co})$. A Gaussian pulse with standard deviation $s$ then has, after a distance $L$, the height $$
\left[1 + \frac{h\,(1-\mathrm{Co})\,L}{s^2}\right]^{-1/2} .
$$ For the values above this is $(1 + 0.01\times0.5\times1/0.01)^{-1/2} = 0.82$. The implicit scheme has $1+\mathrm{Co}$ in place of $1-\mathrm{Co}$, which gives 0.63 at Co = 0.5 and 0.38 at Co = 5.

#### Schemes without the wave limit (research level)

Following the wave along its own path (its characteristic, cm3) removes the limit. A method built on this idea is stable regardless of the time step [Acosta et al. 2014, Section 2 Characteristics for one-dimensional blood flow]. It is first-order accurate [Acosta et al. 2014, Table 1], and its authors observe numerical diffusion on coarse meshes [Acosta et al. 2014, Section 7 Conclusion], so the warning above applies to it as well. They estimate that it is at least three orders of magnitude more efficient [Acosta et al. 2014, Section 6.3 Vessel networks] than their explicit discontinuous Galerkin scheme, which works with separate polynomials on each element. The estimate combines the time per unknown of their own Matlab programs [Acosta et al. 2014, Section 6.2 Single uniform vessel], measured over 20 steps [Acosta et al. 2014, Section 6.2 Single uniform vessel] in one vessel, with the ratio of the allowed steps. It is not a timing of two complete simulations at equal accuracy. In a network of five vessels the two solutions differed by less than 2% [Acosta et al. 2014, Section 6.3 Vessel networks].

A viscoelastic wall adds a second-derivative term in space, and with it a step limit of the diffusion type. In the network of 37 segments, which represents a silicone model, the step fell from 100 to 20 µs when wall viscosity was included. The authors still found the explicit scheme practical [Alastruey et al. 2011, Numerical solution]. If the viscoelastic relaxation time is short, an explicit step can become prohibitively small [Bertaglia and Pareschi 2023, Section 4 Asymptotic-preserving method]. The proposed remedy treats the waves explicitly and the relaxation implicitly (Bertaglia and Pareschi 2023).

## 6. Linear systems and preconditioning

**In short.** Every implicit step ends in a large set of linear equations. For flow and mechanics, solving it often takes most of the computing time. For electrical activation the model of the ionic currents can cost more. The equations for flow are awkward because volume conservation adds rows of zeros. General solvers then need very many rounds. A good preconditioner, an approximate solver built from knowledge of the flow, keeps the number of rounds small as the mesh grows.

**Symptom.** An implicit step for velocity and pressure leads to a saddle-point system, $$
\begin{bmatrix}\mathbf A & \mathbf B^\top\\ \mathbf B & \mathbf 0\end{bmatrix}
\begin{bmatrix}\mathbf u\\ \mathbf p\end{bmatrix} =
\begin{bmatrix}\mathbf f\\ \mathbf 0\end{bmatrix},
$$ where $\mathbf A$ collects inertia, transport, and viscosity, and $\mathbf B$ is the divergence. A stabilised method has a small matrix in place of the zero block. Direct elimination needs too much memory in three dimensions, so a Krylov method such as GMRES is used. It improves the solution round by round and uses the matrix only through products with vectors. The rounds needed grow with the mesh. In solid mechanics, the authors of one code put over 90% of the time of large implicit problems [Maas et al. 2012, Journal of Biomechanical Engineering] into the linear solver.

**Small example.** The matrices of the stable pair of §2 are small enough to try. The load is the moving side of the cavity. The table counts the rounds needed to reduce the residual by a factor of $10^6$.

| Unknowns | Steady, none | Steady, viscous | Short step, none | Short step, viscous | Short step, inertial | Short step, both |
|----------|--------------|-----------------|------------------|---------------------|----------------------|------------------|
| 123      | 68           | 9               | 92               | 11                  | 3                    | 3                |
| 291      | 172          | 9               | 180              | 18                  | 3                    | 3                |
| 531      | 246          | 9               | 243              | 25                  | 3                    | 3                |
| 843      | 323          | 9               | 303              | 31                  | 3                    | 3                |

GMRES rounds in the square cavity without transport, by approximation of the pressure block (ours). “Short step” is 1 ms in a cavity of 10 mm with the viscosity of blood. Other loads give other counts.

Without help the rounds grow with the number of unknowns. The other columns use a block preconditioner. A preconditioner turns the system into one whose matrix is closer to the identity. The first row of the system gives $\mathbf u = \mathbf A^{-1}(\mathbf f - \mathbf B^\top\mathbf p)$. Inserted in the second row, this leaves an equation for the pressure alone, $\mathbf B\mathbf A^{-1}\mathbf B^\top\mathbf p = \mathbf B\mathbf A^{-1}\mathbf f$. Its matrix $\mathbf S = \mathbf B\mathbf A^{-1}\mathbf B^\top$ is, up to the sign, the Schur complement. The preconditioner replaces $\mathbf S$ by something cheap.

**Remedy.** The cheap replacement depends on the physics. If viscosity dominates, $\mathbf A$ acts like $-\mu\nabla^2$. Its inverse cancels the two derivatives in $\mathbf B$ and $\mathbf B^\top$, so $\mathbf S$ behaves like $1/\mu$ times the identity, and a pressure mass matrix is enough. If inertia dominates, $\mathbf A$ is about $\rho/\Delta t$ times a mass matrix, and $\mathbf S$ behaves like $\Delta t/\rho$ times a Laplacian. The second case applies at the short step of the table. The viscous part alone then needs more and more rounds as the mesh is refined, while the inertial part alone does as well as both parts together.

The ratio of inertia to viscosity is $L^2/(\nu\Delta t)$ for a structure of size $L$, about $3\times10^4$ here. If it is much smaller, as in fine cells at a wall, both parts are needed (research depth). The test contains no transport and solves the velocity block exactly. It shows which pressure block fits, and not the rounds or the time of a real solver. The Poisson equation for the pressure in §3 is the same inertial part, which is why a projection step can serve as a preconditioner.

**Price.** Each round applies approximate solvers for both blocks, so few rounds are not automatically fast. A preconditioner also has to be adapted when the model changes. Coupling the outlets to a lumped circuit (cm7) adds dense blocks to the matrix, and a moving wall adds further unknowns (cm5).

#### Both parts of the pressure block (research level)

At a ratio of 300, a cavity of 1 mm with a step of 1 ms, either part alone takes 9 to 17 rounds and both together 7 (ours). On the scale of one cell the ratio is $h^2/(\nu\Delta t)$, which is also 300 at 1 mm and falls to one at 0.06 mm. The viscous part therefore matters in fine cells at a wall.

The counts depend on the load. The three rounds of the table belong to the moving side of the cavity. With a random load at the short step, the inertial part takes 7 to 8 rounds on every mesh, with or without the viscous part, and the viscous part alone 21 to 50 (ours). The conclusion is the same.

#### The SIMPLE approximation (research level)

A published flow solver uses GMRES with a block preconditioner of the SIMPLE type [Africa et al. 2023, Section 2.4 Linear algebra] and approximates the two blocks by algebraic multigrid or domain decomposition [Africa et al. 2023, Section 2.4 Linear algebra]. Multigrid solves on a sequence of coarser problems, and domain decomposition on overlapping or separate pieces of the domain.

SIMPLE replaces $\mathbf A^{-1}$ inside $\mathbf S$ by the inverse of its diagonal. This is reasonable if inertia dominates, and flows with strong convection may suffer from it [Hirschvogel et al. 2024, Section 2.3 Preconditioning and Linear Solution, ‘2.3.1 Schur Complement Preconditioner S…].

#### What the electrical problem needs instead (research level)

For monodomain activation the system matrix is the mass matrix plus $\Delta t$ times a diffusion matrix. It is symmetric and positive definite, and the short step keeps it close to the mass matrix, so few rounds are needed. The conjugate gradient method with a simple preconditioner solves it. A block of tissue with 100 million elements ran on 8 nodes of 12 cores [L’Eplattenier et al., LS-DYNA report, ¶54] in this way, at a step of 0.01 ms. Its developers state no run time (L’Eplattenier et al., LS-DYNA report). The bidomain model adds an equation for the potential outside the cells that contains no time derivative. One simulator has separate parabolic, ionic, and elliptic components [openCARP manual 7.0, Section 1.1 Package description] for this reason. A short step does not help the elliptic part, and the cost of the bidomain model can be prohibitive [Finsberg 2025, Statement of need] for large or long simulations.

## 7. Reported cost

**In short.** In the three flow runs tabulated here, one heartbeat cost between about 200 and 27,000 core-hours. Two whole-heart models of electricity and contraction cost about 320 and 650. For very detailed models one paper cites up to 96,000. The numbers come from different problems on different machines and do not rank the codes. Halving the mesh size in three dimensions multiplies the cost by about sixteen if the time step is halved as well.

A core-hour is one processor core used for one hour. The table converts reported runs (our conversion): a whole-heart model (Zingaro et al. 2023b), two test cases of a flow solver (Africa et al. 2023), and a typical figure for activation (Pezzuto et al. 2017).

| Run                                               | Size and step                                                                                                                               | Cores                                                                          | Wall time as reported                                                       | Core-hours per beat (ours) |
|---------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|-----------------------------------------------------------------------------|----------------------------|
| Whole heart, electromechanics                     | 451,250 unknowns (310,505 [Zingaro et al. 2023b, Table 1] electrical and 140,745 [Zingaro et al. 2023b, Table 1] mechanical), 0.05 and 1 ms | 240                                                                            | 1 h 20 min per beat [Zingaro et al. 2023b, Section 4.1 Computational setup] | 320                        |
| Whole heart, blood flow                           | 2,608,816 unknowns [Zingaro et al. 2023b, Table 1], 0.1 ms                                                                                  | 480 [Zingaro et al. 2023b, Section 4.1 Computational setup]                    | 56 h per beat                                                               | 26,880                     |
| Aorta with rigid walls, healthy child of 11 years | 2.9 million tetrahedra, 1 ms                                                                                                                | 92 [Africa et al. 2023, Section 4.3 Application to a vascular case (Test III)] | 6.3 h for 3 beats                                                           | 193                        |
| Left atrium with moving walls                     | 2.4 million tetrahedra, 0.5 ms                                                                                                              | 240 [Africa et al. 2023, Section 4.4 Application to a cardiac case (Test IV)]  | about 22 h for 3 beats                                                      | 1,760                      |
| One beat, bidomain, typical                       | not stated                                                                                                                                  | not stated                                                                     | about a million core-seconds [Pezzuto et al. 2017, 1. Introduction]         | about 280                  |

Reported runs, one heartbeat each. The last row is a remark without a source, in a paper that proposes a faster method.

Figures for activation and contraction spread as well. Another whole-heart model needed 6 h 20 min on 512 cores for five beats [Salvador et al. 2023, Table 4], or 649 core-hours per beat (ours). A further paper, citing earlier work, puts a model with detailed excitation and contraction at up to 40 × 2,400 CPU hours [Peirlinck et al. 2022, Section 4 Discussion] for one cycle, which is 96,000.

In the whole-heart model of the table, one beat of flow cost 84 times as much as one beat of electromechanics. The flow problem has 5.8 times as many unknowns, a moving domain with valves, only about 5,400 unknowns per core, and a step that is ten times shorter than the mechanical and twice as long as the electrical one. The source does not separate these effects. Its study computed 20 beats of electromechanics [Zingaro et al. 2023b, Section 4.1 Computational setup] and two of flow [Zingaro et al. 2023b, Section 4.1 Computational setup]. At the reported cost per beat, flow then took about 8 times as much as electromechanics, and not 84 times (ours).

**Cost of refinement.** If the solver is perfect, the cost is proportional to unknowns times steps. Halving the spacing in three dimensions gives 8 times the unknowns. The cost rises by 16 if the step is proportional to $h$, and by 32 if it is proportional to $h^2$, as for explicit diffusion. One reported refinement of a steady and a pulsatile flow at a fixed geometry cost 22% and 11% more per cell on the larger mesh (research depth).

**Cost of a moving wall.** In a model of a healthy abdominal aorta, a deformable wall cost slightly over twice [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta] as much as a rigid one, because of its shorter step [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta]. In its conclusions the same paper gives about 2 to 3 times [Figueroa et al. 2006, 4. Conclusions and future work]. The method keeps the mesh fixed [Figueroa et al. 2006, 4. Conclusions and future work], and its authors expect that updating the mesh would lose part of this efficiency [Figueroa et al. 2006, 4. Conclusions and future work].

**What accuracy the cost buys.** In 38 aneurysms, going from a coarse to a fine mesh changed the overall velocity by less than 1.2% [Evju et al. 2017, Results], while the maximum wall shear stress was too low on the coarse mesh by 15.6% on average [Evju et al. 2017, Results]. Five of the aneurysms [Evju et al. 2017, Results] were solved on further meshes. Between their two finest meshes, the maximum still changed by up to 12%, and its spatial gradient by up to 40% [Evju et al. 2017, Results]. The authors note that the wall geometry also changed slightly with the mesh, which might contribute [Evju et al. 2017, Discussion]. The mesh has to be judged by the quantity that will be reported. cm10 treats the procedure for a mesh study.

**Parallel scaling.** *Strong scaling* measures how the time falls when more cores share the same problem. In a test by its developers on a cube with an exact solution [Africa et al. 2023, Section 4.1 Software verification and parallel performance (Test I)] and 53 million unknowns, a flow solver scaled linearly up to 768 cores, about 70,000 unknowns per core [Africa et al. 2023, Section 4.1 Software verification and parallel performance (Test I)]. From there the assembly still scaled and the linear solver did not [Africa et al. 2023, Section 4.1 Software verification and parallel performance (Test I)]. Beyond such a point more cores shorten the run and raise the bill in core-hours.

#### Refinement in a carotid, and other sources of spread (research level)

In a stenosed carotid, a mesh of 22 million cells cost 4.60 times [Mancini et al. 2019, Constant Flow Simulations] as much as one of 6 million at constant inflow, and 4.18 times [Mancini et al. 2019, Pulsatile Flow Simulations] at pulsatile inflow [Mancini et al. 2019, Pulsatile Flow Simulations]. The number of cells differs by a factor of 3.8, so the cost per cell was 22% and 11% higher on the larger mesh (ours). The larger mesh also ran on 96 cores [Mancini et al. 2019, Methods] instead of 32, and the source does not separate this effect.

Numerics is not the only source of spread. In a challenge with many teams, the wall shear stress in the sac varied sometimes by orders of magnitude [Valen-Sendstad et al. 2018, Summary of Key Findings], with differences in the geometry and the boundary conditions as well as the solver. There was more agreement on patterns and on the ranking of cases [Valen-Sendstad et al. 2018, Summary of Key Findings] after division by the wall shear stress in the parent artery.

#### A second scaling test (research level)

For a pipe coupled to a lumped circuit, another group found speedups close to linear up to 32 cores [Hirschvogel et al. 2024, Section 3 Fluid-0D: Blocked Pipe Flow with Bypass, ‘Strong scaling’], about 16,000 unknowns per core (ours), and a fall-off towards 7,000 at 72 cores. The load at which scaling ends thus differs by a factor of about four between the two tests.

#### Limits of these comparisons (research level)

For activation, one paper reports 5 hours on 48 nodes [Yin et al. 2024, Section 3.7 Example 3: Predicting patient-specific electrical wave propagation in the lef…] for one beat with openCARP, without the number of cores. It serves as the baseline for the authors’ own learned model.

In the second source of the table the left atrium cost nine times as much per beat as the aorta, at a similar number of elements. Its step is half as long and its walls move. It also has an immersed valve, another stabilisation, another processor, and more cores. Per time step the whole-heart flow, the aorta, and the atrium cost 3.4, 0.20, and 0.88 core-hours (ours, with the beats of 0.8, 0.95, and 1.0 s of the sources).

No uniform timing comparison of three-dimensional cardiovascular codes was available for this lecture. The activation benchmark did not ask for performance figures [Niederer et al. 2011, (c). Benchmark evolution], and the runs in the table solve different problems. The runs of the whole heart, the aorta, and the left atrium were reported by groups that develop the code they used.

A table in the carotid study lists 16 to 128 cores for meshes of 0.17 to 51 million cells. It records how many cores each mesh was given and is not a scaling test: the load rises from 11,000 to 400,000 cells per core. The fluid in this study had the viscosity of water.

The aortic run is described as three beats of 0.95 s with a final time of 3.8 s, which is four beats. The table uses three. With four it would be 145 core-hours per beat. Core-hours also hide the hardware. Cores of different generations differ in speed, and codes for graphics processors do not fit the unit at all.

## 8. Open-source software

**In short.** Several open programs cover blood flow, tissue mechanics, and electrical activation. They differ in what they solve and in how they handle the difficulties above. The details change from year to year, so check the current documentation before choosing.

The table is a selection. It lists what the sources read for this lecture state, with their dates. If a function is not listed, the source does not mention it, which does not mean that it is missing.

| Software                        | Covers                                                                                                                                                       | Numerical choices stated                                                                                                                           | Date of the sources                                         |
|---------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------|
| SimVascular with svMultiPhysics | Images to flow, moving walls [SimVascular website (read 2026-12), ¶8], electrophysiology                                                                     | Tetrahedra, hexahedra, and wedges, SUPG and PSPG, generalised-α time stepping                                                                      | Website, December 2026. Table, 2023. Review, 2025           |
| lifex with lifex-cfd            | Cardiac function [lifex website (read 2026-12), ¶2]: flow, electrophysiology, fibres, tissue mechanics [Brown et al. 2025, Section 7 Numerical formulations] | SUPG–PSPG or multiscale terms, backward differences of order 1–3, SIMPLE-type preconditioner                                                       | Papers, 2023 and 2024. Review, 2025. Website, December 2026 |
| openCARP                        | Single cell to organ [openCARP website (read 2026-12), ¶1], electrophysiology                                                                                | Operator splitting, exponential gate updates                                                                                                       | Manual, 2021. Website, December 2026                        |
| fenicsx-beat                    | Monodomain electrophysiology, in Python [Finsberg 2025, Summary]                                                                                             | Finite elements of FEniCSx                                                                                                                         | Paper, October 2025                                         |
| Chaste                          | Cardiac module in a library for computational biology                                                                                                        | Finite elements on tetrahedra [Niederer et al. 2011, Table 4], consistent mass matrix, no operator splitting [Niederer et al. 2011, 6. Discussion] | Benchmark, 2011. Review, 2025                               |
| FEBio                           | General biomechanics, vascular flow [Africa et al. 2023, Section 1 Introduction], also used for the heart                                                    | Three-field elements against locking (2012), direct and iterative solvers [Africa et al. 2023, Table 1] and generalised-α time stepping (2023)     | Paper, 2012. Table, 2023. Review, 2025                      |
| Oasis                           | Blood flow                                                                                                                                                   | Splitting of velocity and pressure [Africa et al. 2023, Table 1]                                                                                   | Table, 2023                                                 |
| Ambit                           | Multiphysics, on the Python-based FEniCS                                                                                                                     | SIMPLE-type block preconditioners                                                                                                                  | Paper, 2024. Review, 2025                                   |

Open-source software as described in the sources read for this lecture. Entries that rest on sources from 2011 to 2023 may be out of date.

Two cautions apply. “Open” has several meanings: openCARP has public source code and is free for academic purposes [openCARP website (read 2026-12), ¶1], which does not include commercial use. Versions matter as well, so a published simulation should state the version of the code.

Whichever code is chosen, run a problem with a known answer first (cm10).

#### Sources of the table (research level)

The comparison table of 2023 is in the lifex-cfd paper (Africa et al. 2023), so it was written by the authors of one of the codes that it lists. The review of 2025 describes Chaste, svMultiPhysics, FEBio, and Ambit [Brown et al. 2025, Section 7 Numerical formulations] among others. The further papers are those of lifex (Bucelli 2024), FEBio (Maas et al. 2012), fenicsx-beat (Finsberg 2025), and the preconditioners in Ambit (Hirschvogel et al. 2024). The websites are those of SimVascular (SimVascular website (read 2026-12)) and lifex (lifex website (read 2026-12)), and the manual is that of openCARP (openCARP manual 7.0). The website of openCARP named version 20.0 as the current release [openCARP website (read 2026-12), ¶4] when it was read in December 2026, with newer changes available only from the development branch.

## 9. Methods and their prices

**In short.** Each difficulty has a standard answer, and each answer has a cost that should be checked. The table pairs them.

| Difficulty                                      | Number that signals it                                  | Method                                                                 | Price                                                                 | Check                                                                                          |
|-------------------------------------------------|---------------------------------------------------------|------------------------------------------------------------------------|-----------------------------------------------------------------------|------------------------------------------------------------------------------------------------|
| Transport dominates diffusion (§1)              | $\mathrm{Pe}_h = Uh/2\nu$ above 1                                        | SUPG, multiscale terms, second-order upwind                            | Numerical diffusion, a parameter                                      | Wall shear stress on two meshes                                                                |
| Pressure patterns not felt by the velocity (§2) | Inf-sup value $b$ near 0, or falling with $h$ | Stable pair, or PSPG                                                   | More unknowns, or a parameter                                         | Plot the pressure at the nodes                                                                 |
| Splitting of velocity and pressure (§3)         | $\sqrt{\nu\Delta t}$ against the first cell                         | Keep the old pressure, repeat the steps, correct the update at outlets | Error at walls, and at outlets an error that the step does not remove | Halve the step. Repeat the two steps, which tests the shear stress and not the outlet pressure |
| Thin activation front (§4)                      | Width of the front / $h$                           | Fine mesh, or an eikonal model                                         | Unknowns                                                              | Speed across the fibres                                                                        |
| Explicit diffusion (§4)                         | $\Delta t$ against $h^2/2\sum D$                               | Implicit diffusion                                                     | One linear system per step                                            | Front position at two steps                                                                    |
| Fast gates (§4)                                 | $\Delta t$/time constant above 1                          | Exponential update                                                     | First order in time                                                   | Upstroke at two steps                                                                          |
| Fast pressure wave (§5)                         | $\mathrm{Co} = (c+U)\Delta t/h$ above 1                                        | Second-order explicit scheme                                           | Steps set by the smallest cell                                        | Height of a travelling pulse                                                                   |
| Large saddle-point system (§6)                  | Rounds per step against mesh                            | Block preconditioner with an inertial and a viscous part               | Work per round                                                        | Rounds on two meshes                                                                           |

The signals describe the model problems of §§1–6, which also give worked values. They are not limits for other problems.

## 10. Summary and defaults

**In short.** Stabilise the transport, choose velocity and pressure functions that fit together, keep the old pressure when splitting and treat the pressure at outlets separately, resolve the electrical front across the fibres, and let the fastest wave set the step. Then refine once and see whether the answer you report has changed.

- **Three-dimensional flow.** Expect $\mathrm{Pe}_h \gg 1$ on every affordable mesh, and use a stabilised or second-order upwind scheme. Report the scheme with its parameter.
- **Velocity and pressure.** Use Taylor–Hood elements, or linear elements with PSPG. Look at the raw nodal pressure once.
- **Splitting.** Keep the old pressure in the first step. Check the wall shear stress near outlets by repeating the two steps within one time step. This does not test the pressure at the outlet itself, which needs the corrected update (§3) or a coupled solution. Judge the step by the wall shear stress, not by the velocity in the core.
- **Activation.** Choose the spacing from the front across the fibres. In our example 0.1 mm still gives an error of 7% in that direction (§4). Report the treatment of the mass matrix and of the current. Use implicit diffusion and exponential gate updates, and check the activation time with a shorter step.
- **One-dimensional networks.** Use a second-order scheme with Co just below one in the smallest cell. Do not fit a wall viscosity with a first-order scheme.
- **Linear solver.** For pulsatile flow use a pressure block with the inertial part, and add the viscous part if the mesh is fine at the wall. Treat a growth of the rounds under refinement as a defect.
- **Cost.** Plan for a factor of 16 per halving of the spacing in three dimensions if the step is halved too, and measure the scaling on the problem at hand before choosing the number of cores (§7).

## 11. Open questions

- **A timing comparison of codes.** A comparison with a common tolerance, machine, and cost is missing from the sources read here, for activation and for three-dimensional flow. For one-dimensional schemes a comparison exists that includes the running time for one cardiac cycle [Acosta et al. 2014, Section 1 Introduction]. It is cited in a paper of §5 (Acosta et al. 2014) and was not read for this lecture.
- **The spread between codes at 0.1 mm.** At this spacing the last activation still differed by 11 ms between the codes of the benchmark, and its authors state that the reason is not clear [Niederer et al. 2011, (a). Converging simulations]. Three codes refined to 0.05 mm gave 43.18, 42.76, and 42.53 ms [Niederer et al. 2011, (a). Converging simulations], a spread of less than 0.7 ms. The refinement was not reported for the other eight (Niederer et al. 2011).
- **Resolution across the fibres.** Published rules give one spacing without a direction. How large the error of the transverse speed is in whole-heart meshes of a few hundred microns, and how far tuned conductivities hide it, has to be measured with ionic models.
- **Numerical and physical damping.** For studies that fit a wall viscosity to pulses, we found no estimate of the numerical share in the texts read here. A study of a silicone network avoids the question, because it estimated the wall viscosity from an extension test [Alastruey et al. 2011, Numerical parameters from in vitro data].

## 12. Check yourself

1.  Blood flows at 0.5 m/s through a mesh of 0.5 mm. Compute the cell Péclet number with $\nu = 3.3\times10^{-6}$ m²/s. Will the Galerkin method be free of oscillations?
2.  A simulation shows a smooth velocity and a pressure that alternates from node to node. Which condition is violated, and which two remedies are there?
3.  A splitting scheme leaves the pressure out of the first step and gives a wall shear stress with a splitting error of 5.4% at 4 ms. What error do you expect at 1 ms, and what would you change first?
4.  An explicit activation scheme runs at 0.1 mm with a step of 0.04 ms. Which step does it need at 0.05 mm, and by which factor does the cost of a three-dimensional block rise?
5.  Two codes solve the same activation problem at 0.25 mm, and both evaluate the ionic current at the nodes. One wave is too slow across the fibres and the other slightly too fast. Which difference between the codes could explain this?
6.  A first-order implicit scheme reproduces a measured damped pulse in an artery without any wall viscosity. Why is this not evidence that the wall is elastic?

Answers

1.  $0.5\times0.0005/(2\times3.3\times10^{-6}) = 38$. No, the threshold is 1 (§1).
2.  The discrete inf-sup condition. Use a stable pair such as Taylor–Hood, or add a stabilising term such as PSPG (§2).
3.  About 1.4%, because the error falls in proportion to the step. Between walls, keeping the old pressure in the first step helps more than shortening the step. Near an outlet the wall shear stress and the pressure have to be checked separately (§3).
4.  A quarter, 0.01 ms. There are 8 times as many nodes and 4 times as many steps, so the cost rises by a factor of 32 (§§4, 7).
5.  The treatment of the mass matrix. Lumping slows the front on coarse meshes, and the consistent matrix makes it slightly too fast. If the current were integrated inside the elements, both waves could be much too fast (§4).
6.  The scheme damps the pulse by itself. At Co = 5 and a spacing of 1 cm our pulse kept 38% of its height after 1 m without any physical damping. Refining the mesh and the step together would show how much remains (§5).

## References

- Acosta et al. 2014. Numerical method of characteristics for one-dimensional blood flow. https://arxiv.org/abs/1411.5574
- Africa et al. 2023. lifex-cfd: an open-source computational fluid dynamics solver for cardiovascular applications. https://arxiv.org/abs/2304.12032
- Al-Jumaily et al. 2024. Computational Modeling Approach to Profile Hemodynamical Behavior in a Healthy Aorta. https://pmc.ncbi.nlm.nih.gov/articles/PMC11428636/
- Alastruey et al. 2011. Pulse wave propagation in a model human arterial network: Assessment of 1-D visco-elastic simulations against in vitro measurements. https://doi.org/10.1016/j.jbiomech.2011.05.041
- Bertaglia and Pareschi 2023. Multiscale constitutive framework of 1D blood flow modeling: Asymptotic limits and numerical methods. https://arxiv.org/abs/2302.09374
- Brown et al. 2025. Cardiac mechanics modeling: recent developments and current challenges. https://arxiv.org/abs/2509.07971
- Bucelli 2024. The lifex library version 2.0. https://arxiv.org/abs/2411.19624
- Coudière et al. 2017. Rush-Larsen time-stepping methods of high order for stiff problems in cardiac electrophysiology. https://arxiv.org/abs/1712.02260
- Dong 2015. A Convective-like Energy-Stable Open Boundary Condition for Simulations of Incompressible Flows. https://arxiv.org/abs/1506.01320
- Evju et al. 2017. Robustness of common hemodynamic indicators with respect to numerical resolution in 38 middle cerebral artery aneurysms. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0177566
- Figueroa et al. 2006. A coupled momentum method for modeling blood flow in three-dimensional deformable arteries. https://bloodflow.engin.umich.edu/wp-content/uploads/sites/165/2014/07/CMM-CMAME-2006.pdf
- Finsberg 2025. fenicsx-beat - An Open Source Simulation Framework for Cardiac Electrophysiology. https://joss.theoj.org/papers/10.21105/joss.08416.pdf
- Griffith 2017. Immersed boundary model of aortic heart valve dynamics with physiological driving and loading conditions. https://arxiv.org/abs/1703.09265
- Hirschvogel et al. 2024. Effective Block Preconditioners for Fluid Dynamics Coupled to Reduced Models of a Non-Local Nature. https://arxiv.org/abs/2408.13668
- John and Novo 2015. ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQUATIONS AVOIDING TIME STEP RESTRICTIONS∗. https://www.wias-berlin.de/people/john/ELECTRONIC_PAPERS/JN15.SINUM.pdf
- Kim and Tithof 2025. One-dimensional modeling of blood flow: A comprehensive yet concise review. https://arxiv.org/abs/2508.18484
- lifex website (read 2026-12). lifex. https://lifex.gitlab.io/
- Maas et al. 2012. Steve A. Maas Benjamin J. Ellis. https://febio.org/site/uploads/maas_jbme_2012.pdf
- Mancini et al. 2019. High-Frequency Fluctuations in Post-stenotic Patient Specific Carotid Stenosis Fluid Dynamics: A Computational Fluid Dynamics Strategy Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC6527791/
- Niederer et al. 2011. Verification of cardiac tissue electrophysiology simulators using an N-version benchmark. https://doi.org/10.1098/rsta.2011.0139
- openCARP manual 7.0. openCARP. https://opencarp.org/manual/opencarp-manual-v7.0.pdf
- openCARP website (read 2026-12). Cardiac Electrophysiology Simulator. https://opencarp.org/
- Peirlinck et al. 2022. ORIGINAL PAPER. http://biomechanics.stanford.edu/paper/CMECH22.pdf
- Pezzuto et al. 2017. Evaluation of a Rapid Anisotropic Model for ECG Simulation. https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2017.00265/full
- Sali 2016, thesis. Coupling of Monodomain and Eikonal Models for Cardiac Electrophysiology. https://opus4.kobv.de/opus4-zib/files/6050/ZR-16-50.pdf
- Salvador et al. 2023. Real-time whole-heart electromechanical simulations using Latent Neural Ordinary Differential Equations. https://arxiv.org/abs/2306.05321
- SimVascular website (read 2026-12). SimVascular. https://simvascular.github.io/
- Tezduyar 1992. Stabilized Finite Element Formulations for Incompressible Flow Computationst. https://www.tafsm.org/PUB_PRE/jALL/j32-AAM-Stab92.pdf
- Tezduyar and Sathe 2002. Stabilization Parameters in SUPG and PSPG Formulations. https://real.mtak.hu/223452/1/4-1-TEZDUYAR-V4N1.pdf
- Valen-Sendstad et al. 2018. Real-World Variability in the Prediction of Intracranial Aneurysm Wall Shear Stress: The 2015 International Aneurysm CFD Challenge. https://pmc.ncbi.nlm.nih.gov/articles/PMC6290689/
- Westerhof et al. 2020. Pressure and Flow Relations in the Systemic Arterial Tree Throughout Development From Newborn to Adult. https://pmc.ncbi.nlm.nih.gov/articles/PMC7248228/
- Williamson et al. 2024. Literature Survey for In-Vivo Reynolds and Womersley Numbers of Various Arteries and Implications for Compliant In-Vitro Modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC11319390/
- Yin et al. 2024. DIMON: Learning Solution Operators of Partial Differential Equations on a Diffeomorphic Family of Domains. https://arxiv.org/abs/2402.07250
- Zingaro et al. 2023b. An electromechanics-driven fluid dynamics model for the simulation of the whole human heart. https://arxiv.org/abs/2301.02148
