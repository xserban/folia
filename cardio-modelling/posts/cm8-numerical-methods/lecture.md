# Numerical methods for blood flow and heart tissue

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm8-numerical-methods/ · Version 0.18 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Niederer et al. 2011, Table 3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains why the equations of blood flow and of the electrical wave in the heart are hard for a computer, and what a solution costs. It treats four typical faults of a computed solution: a zigzag in the velocity, a chessboard in the pressure, a front at the wrong speed, and a pulse that loses its height. It then calculates by hand how much work one heartbeat needs, shows when half the spacing costs 16 times and when 32 times as much, and compares this rule with published runs. It helps to know the models of Lectures 4 to 6. Readers without a course in numerical analysis should first read the background modules M1 §3 and M2 §1 to §7.*

## Introduction

The equations of flowing blood and of the electrical wave in the heart have no general solution in the form of a formula. A computer solves them approximately. It divides the space into small cells and the time into small steps, and it calculates one step after another. General numerical analysis shows that such a solution approaches the true one if the cells and the steps shrink. In blood vessels and in heart muscle, neither can shrink as far as this argument would need.

Four properties of the body cause the difficulty. Blood moves fast compared with the smoothing effect of its viscosity. It hardly changes its volume, so its pressure has no equation of its own. The electrical front in heart muscle is thinner than a millimetre. And the pressure pulse runs along an artery many times faster than the blood itself. Each of them has a typical sign in the computed solution, a method that answers it, and a price.

**Running example.** An adult at rest has a heart rate of 72 beats per minute, so one beat lasts 833 ms. The person is made up, and the values come from different groups of people. Two pieces of the body are calculated.

- **Five centimetres of the common carotid artery**, the large artery at the side of the neck, with a diameter of 8 mm. At the peak of the beat, 12.4 mL of blood pass each second, so the velocity averaged over the cross-section is 0.25 m/s. [Calculation: Mean velocity in the carotid artery at the peak of the beat: Area: π × (0.4 cm)² = 0.503 cm²; 12.4 cm³/s ÷ 0.503 cm² = 24.7 cm/s, rounded to 0.25 m/s]
- **A block of heart muscle of 20 × 7 × 3 mm.** It is the test problem [Niederer et al. 2011, Table 3] on which eleven programs for the electrical wave were compared.

The question for both is the same: how fine must the mesh be, how short the time step, and how long does the computer need for one beat?

| Quantity                             | Value                                                           | Origin                                                                                                                         |
|:-------------------------------------|:----------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------|
| Diameter of the carotid artery       | 8 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’]  | survey, one study at rest (Williamson et al. 2024)                                                                             |
| Diameter of the ascending aorta      | 32 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’] | the same survey, another study (Williamson et al. 2024)                                                                        |
| Peak velocity in the ascending aorta | 0.32 to 0.71 m/s, in our adult 0.46 m/s                         | range ours, from measured peak Reynolds numbers of 3144 to 6836 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’] |
| Blood                                | 1,060 kg/m³ and 3.5 mPa·s                                       | assumed                                                                                                                        |
| Speed of the pulse wave              | about 5 m/s [Westerhof et al. 2020, Pulse Wave Velocity]        | at the age of 20 years, secondary source (Westerhof et al. 2020)                                                               |

**Outline.** §§1 to 5 take the difficulties in turn: transport, pressure, the separation of the two, the electrical front, and the pressure wave. Each begins with the sign by which the difficulty is recognised and ends with what its remedy costs. §6 brings the threads together and calculates the cost of one heartbeat by hand. It then compares the calculation with the core-hours of published runs. Lecture 5 explains the equations of the flow, Lecture 6 those of the electrical wave, Lecture 4 those of the pulse in one dimension, and Lecture 12 the procedure by which a program and a mesh are tested.

**To remember.** Before starting a simulation, ask two questions: which feature of the solution is the thinnest, and which is the fastest process that the method has to follow? The first sets the mesh. The second usually sets the time step, unless the method for diffusion is explicit, which means that it uses only values of the step before. The mesh then limits the step. Both together set the cost.

## Background

This part collects the few numerical ideas that the lecture needs. They are standard knowledge, and two background modules treat them in full: one the equations in averaged form (M1 §3), and the other the mesh (M2 §1 to §3), the time step (M2 §4 and §5), and the systems of linear equations (M2 §6 and §7).

**Mesh and unknowns.** The finite element method divides the region into cells, called elements, and stores the solution at their corners, the nodes. In between, it is a simple function, for example a straight line. The finite volume method stores an average for each cell and keeps account of what passes through its faces. The stored numbers are the *unknowns*. For flow in three dimensions, the simplest elements have four at each node, three components of the velocity and one pressure.

**An equation fulfilled on average.** A solution made of straight pieces cannot satisfy a differential equation at every point. What remains when it is inserted is the residual. The method therefore multiplies the residual by a test function, integrates, and requires the result to be zero for every test function of a chosen set. This is the weak form of the equation. In the Galerkin method, the test functions are taken from the same set as the solution. Several remedies of this lecture consist in choosing them differently.

**Two kinds of time step.** An explicit method calculates the new values directly from the old ones. Its steps are cheap, but above a limiting length its errors grow without bound. An implicit method solves a system of equations for all new values at once. Its steps cost more and can be longer.

**Order.** A method has order $p$ if halving the spacing or the step divides the error by about $2^p$. A first-order method halves its error, a second-order method quarters it.

Explicit methods have three limits, one for each kind of process. Let $h$ be the spacing of the mesh.

| Process                                      | Largest explicit step, about | If $h$ is halved   |
|:---------------------------------------------|:-----------------------------|:----------------------|
| Transport with velocity $U$               | $h/U$                       | half the step         |
| Waves with speed $c$ in moving blood      | $h/(c+U)$                       | half the step         |
| Diffusion with coefficient $D$, on a line | $h^2/2D$                       | a quarter of the step |

In the carotid artery with a mesh of 1 mm, the blood alone allows steps of 4 ms. The pulse wave allows only 0.19 ms, because it is some twenty times faster. The viscosity of blood would allow about 150 ms on a line and a third of this, about 50 ms, in three dimensions (ours). It sets no limit on this mesh.

> **Calculation.** Largest explicit steps on a mesh of 1 mm: Transport: 1 mm ÷ 0.25 m/s = 4 ms; Pulse wave: 1 mm ÷ (5 + 0.25) m/s = 0.19 ms

**To remember.** When the spacing is halved, transport and waves ask for half the step, and diffusion asks for a quarter. This difference returns in §6 as the difference between 16 and 32 times the cost.

## 1. Transport and artificial zigzags

**In short.** Moving blood carries its own velocity along, much faster than viscosity can smooth it. On a usual mesh, a standard method can then produce a zigzag from node to node that has nothing to do with the flow. It arises where the velocity changes sharply within a cell. No mesh that we could afford excludes this in the core of an artery. The usual remedy is a little artificial viscosity, only along the flow and only where the equation is not yet satisfied. Too much of it blurs the solution.

Moving blood carries its momentum downstream, while viscosity spreads this momentum to the neighbouring blood. The first process is *transport*, the second a form of diffusion. In large arteries transport is far stronger. A mesh cannot follow this imbalance, and the result is the best-known fault of flow simulations.

### The sign and its number

The computed velocity zigzags from node to node [Tezduyar 1992, I. Introduction]. Whether this can happen is told by the cell Péclet number, which compares transport with diffusion over the width of one cell:

$$
\mathrm{Pe}_h = \frac{U h}{2\nu} .
$$

Here $\nu$ is the viscosity divided by the density. On a line, the Galerkin method can zigzag as soon as this number exceeds 1. Background module M2 §3 derives the limit. The number tells whether a zigzag is possible, and not whether it appears. It appears where the solution changes sharply within a cell. A smooth wave with 20 cells to a wavelength, free to leave at the outlet, is calculated by the Galerkin method with an error of at most 2%, even at a cell Péclet number of 38 (ours).

In the carotid artery, a mesh of 1 mm gives a cell Péclet number of 38. To reach 1, the spacing would have to be 0.026 mm. The five centimetres of artery would then need about 136 million points, at each of which four unknowns are calculated in every time step. In the ascending aorta, where the blood is faster, the number is 48 to 108 at 1 mm (ours).

> **Calculation.** Cell Péclet number in the carotid artery: Kinematic viscosity: 0.0035 Pa·s ÷ 1,060 kg/m³ = 3.30 mm²/s; 250 mm/s × 1 mm ÷ (2 × 3.30 mm²/s) = 38

> **Calculation.** Mesh with a cell Péclet number of 1: Spacing: 2 × 3.30 mm²/s ÷ 250 mm/s = 0.0264 mm; Volume of 5 cm of artery: 0.503 cm² × 5 cm = 2,513 mm³; 2,513 mm³ ÷ (0.0264 mm)³ = 136 million points

A finer mesh is thus no practical answer for the core of a large artery. At the wall it is different. The velocity goes to zero there, and the mesh must be fine near the wall anyway, because the wall shear stress is read from the slope of the velocity.

**To remember.** In a large artery, the cell Péclet number is far above 1 on every mesh that one can afford. Wherever the velocity changes sharply within a cell, the method has to deal with the zigzag, since the mesh cannot.

### Three methods on ten elements

A small example shows what the methods do. A quantity is carried along a line of length 1. It is 0 at the inlet, is held at 1 at the outlet, and also diffuses. The true solution is almost zero everywhere and rises to 1 in a thin boundary layer at the outlet. M2 §3 works through this example as water in a tube that is held at 80 °C at the outlet, with ten cells and the same cell Péclet number of 5. Divided by 80 °C, its values are those given below. Here a third method is added (Figure 1).

- **Galerkin.** The solution swings down to −0.70, although the quantity can never be negative.
- **Upwind.** The difference looks only at the neighbour from which the flow comes. The zigzag disappears, and the layer becomes too thick: at the last node before the outlet the value is 0.091 instead of nearly 0.
- **Streamline upwind.** Less is added than in the second method, and the values at the nodes are exact.

**Figure 1.** On a coarse mesh, the Galerkin solution zigzags (left), the upwind solution is smeared (middle), and the streamline-upwind method meets the true values at the nodes (right). *Try:* lower the cell Péclet number to 1, where the zigzag disappears, and then raise it to 20. *Simplified:* one dimension, constant velocity, and no source. Only in this case are the nodal values exact.

All three can be read as the Galerkin method with a different amount of additional viscosity along the flow.

| Method                         | Additional viscosity, as a multiple of the real one | At a cell Péclet number of 5 |
|:-------------------------------|:----------------------------------------------------|:-----------------------------|
| Galerkin                       | 0                                                   | 0                            |
| Upwind of first order          | $\mathrm{Pe}_h$                                             | 5                            |
| Streamline upwind, best amount | $\mathrm{Pe}_h\coth\mathrm{Pe}_h - 1$                                             | 4.0                          |

Additional viscosity on a line with linear elements (ours).

**To remember.** A smooth picture proves little. The upwind solution is smooth as well, and its layer is too thick. In this layer, the value changes along the flow. At the wall of an artery, the velocity changes across the flow, and upwinding thickens that layer only where the flow crosses the cells at an angle. The wall shear stress is then too low.

### The remedy used in practice

The amounts 4.0 and 5 are close. The important difference is how they enter. Plain upwinding changes the equation, so even the exact solution no longer satisfies it. The streamline-upwind/Petrov–Galerkin method, SUPG for short, changes the test function instead. It replaces the test function $w$ by

$$
w + \tau_s\,\mathbf u\cdot\nabla w ,
$$

which gives more weight to the upstream side. The parameter $\tau_s$ is a time. The additional term multiplies the whole residual of the momentum equation. Where the exact solution is inserted, it is zero [Tezduyar 1992, I. Introduction]. Such a method is called *consistent*. On a line, its effect is that of an additional viscosity $\tau_s U^2$ along the flow, and it needs no such viscosity across the flow.

Programs with finite volumes have the same difficulty [Tezduyar 1992, I. Introduction]. They answer it in the way they calculate the flow through the faces of a cell. A published simulation of a healthy aorta, for example, used an upwind formula of second order [Al-Jumaily et al. 2024, 2.2. CFD Setup].

### A shorter step weakens the remedy

The parameter has a strong influence on the accuracy [Tezduyar and Sathe 2002, 1. Introduction], and in three dimensions no formula makes the nodal values exact. A common choice combines three times: that of transport through half a cell, half the time step, and that of diffusion over a cell. The shortest of them counts most.

In the carotid artery with a mesh of 1 mm and a step of 1 ms, the added viscosity along the flow is about 9 times that of blood. With a step ten times shorter it is only 0.9 times. It acts only as far as the computed flow fails to satisfy the equations.

> **Calculation.** Added viscosity along the flow, spacing 1 mm: Three times: 1 mm ÷ (2 × 250 mm/s) = 2.0 ms for transport, half the time step, and (1 mm)² ÷ (4 × 3.30 mm²/s) = 76 ms for viscosity; Combined as 1 ÷ √(1/a² + 1/b² + 1/c²); Step of 1 ms: 0.485 ms, and 0.485 ms × (250 mm/s)² ÷ 3.30 mm²/s = 9.2; Step of 0.1 ms: 0.050 ms, and the same product gives 0.9

A user who refines only the time step expects a better answer. With this choice of the parameter, the protection against the zigzag becomes weaker at the same time, because the time step is part of the parameter. The study then changes two things at once.

Too large a parameter has the opposite fault. A review of these methods warns that one must avoid adding too much numerical diffusion [Tezduyar 1992, VI. Concluding Remarks]. A second family of methods, called variational multiscale, reaches similar terms by modelling the motion that is too small for the mesh. One cardiovascular program offers two methods: SUPG together with an additional term for the pressure (§2), and a variational multiscale method. Its authors say that each of the two stabilises pressure and transport [Africa et al. 2023, Section 2.3 Numerical methods].

**To remember.** Refine the mesh and the time step together, and report the method with its parameter. If only the step is shortened, the artificial viscosity changes as well, and the comparison does not show the error of the step alone.

The formulas for the parameter

**On a line.** The best parameter follows from the demand that the nodal values be exact. With the total viscosity $\nu' = \nu + \tau_s U^2$, let $q = Uh/2\nu'$ and let $d_j$ be the difference between the values at node $j$ and the node before it. The method then reads $(1-q)\,d_{j+1} = (1+q)\,d_j$, so the differences grow by the factor $(1+q)/(1-q)$ from cell to cell. In the exact solution they grow by $e^{2\mathrm{Pe}_h}$. Both agree if $q = \tanh\mathrm{Pe}_h$, which gives

$$
\tau_s = \frac{h}{2U}\left(\coth\mathrm{Pe}_h - \frac{1}{\mathrm{Pe}_h}\right) .
$$

With a source that varies along the line, the nodal values are no longer exact. For the source $\sin 3\pi x$ at a cell Péclet number of 5, the largest error at a node is 3% of the largest value (ours).

**In three dimensions.** The common choice named above is (Tezduyar and Sathe 2002)

$$
\tau_s = \left[\left(\frac{2U}{h}\right)^2 + \left(\frac{2}{\Delta t}\right)^2 + \left(\frac{4\nu}{h^2}\right)^2\right]^{-1/2} .
$$

For the ascending aorta with 0.32 m/s, 1 mm, and 1 ms it gives 0.48 ms, and the added viscosity is 15 times that of blood. A step ten times shorter lowers it to 1.5 times (ours).

**To remember.** The formula for a line is exact, and that for three dimensions is a reasonable combination of three times. A result that depends strongly on the parameter is not yet resolved by the mesh.

## 2. Pressure patterns without a velocity

**In short.** The pressure of blood is whatever is needed to keep its volume constant. On a mesh, some patterns of the pressure push equally from all sides on every node, so that the computed flow does not notice them. A method that permits such patterns can return a chessboard in place of a pressure. Either the velocity is described more finely than the pressure, or an additional term suppresses the pattern.

Blood practically cannot be compressed. What flows into a cell must flow out of it. The pressure has no equation of its own: it takes exactly the values that make the velocity satisfy this condition. On a mesh, this indirect role leads to a second typical fault.

### A chessboard in the pressure

The velocity looks reasonable, and the pressure jumps up and down from node to node. The cause is a poor combination of functions for velocity and pressure [Tezduyar 1992, I. Introduction]. The fault matters even if the velocity is correct, because the load on a vessel wall is calculated from the pressure.

Imagine a mesh of squares and a pressure of +1 and −1 on alternate nodes. Around each node, the pushes of the neighbours cancel. The velocity feels nothing, so the equations cannot say whether the pattern is there. In formulas, the pressure enters the weak form only through the integral

$$
\int p\ \nabla\cdot\mathbf v ,
$$

where $\mathbf v$ runs through the velocity functions of the mesh. A pressure for which the integral is zero for all of them is a silent pattern.

Figure 2 shows this for slow flow in a square box whose upper side moves, on 12 × 12 cells. With the same functions for velocity and pressure there are eight silent patterns. One is the constant pressure, which is harmless, because only differences of pressure move the fluid. The other seven are artefacts (ours).

**Figure 2.** With the same functions for velocity and pressure, a weak additional term leaves a chessboard, and a strong one flattens the pressure (left). With a finer description of the velocity no additional term is needed (right). *Try:* raise the strength from 0.001 to 0.1 and then to 10, and watch the upper corners. *Simplified:* slow and steady flow in a box with a smooth motion of the upper side. Both sides use the same nodes for the pressure.

**To remember.** A correct velocity does not guarantee a correct pressure. Look once at the raw values of the pressure at the nodes, before any smoothing by the plotting program.

### Two remedies and their price

The first remedy describes the velocity more finely than the pressure, for example with parabolas for the velocity and straight lines for the pressure. This combination is called the *Taylor–Hood* element. On the mesh of the figure it has 1,227 unknowns, against 411 for equal functions (ours). This compares equal meshes and not equal accuracy.

The second remedy keeps equal functions and adds a term that reacts to differences of the pressure from node to node. The widespread PSPG method [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…] does this in the consistent way of §1, with the residual of the equation. A published simulation of an aorta used linear functions for both fields with SUPG and PSPG [Africa et al. 2023, Section 4.3 Application to a vascular case (Test III)].

The price of the second remedy is a parameter that can be wrong in both directions. In our example with a simple additional term, the pressure at a strength of 0.001 is a chessboard with peaks of 77 instead of 9.9. Between 0.05 and 0.1 the error is 3 to 4%. At a strength of 1 the pattern has disappeared, together with the true peaks in the corners, and the error is 36% (ours).

The same condition returns in heart muscle, which also hardly changes its volume. If the pressure is an unknown of its own there, displacement and pressure must fit together in the same way [Brown et al. 2025, Section 7 Numerical formulations]. Lecture 7 describes the muscle, and the second box below names the usual elements.

**To remember.** Ask of a flow program which functions it uses for velocity and pressure. If they are equal, ask what suppresses the chessboard. It can be an additional term, whose strength belongs in the report, or the separate pressure step of §3, whose effect depends on the time step. A pressure that looks very smooth may have been flattened by too strong a term.

The condition as a formula

The discrete inf-sup condition says when velocity functions and pressure functions fit together. It asks for a number $b > 0$ that does not depend on the mesh, with

$$
\min_{q}\ \max_{\mathbf v}\ \frac{\int q\,\nabla\cdot\mathbf v}{\lVert\nabla\mathbf v\rVert\,\lVert q\rVert} \ \ge\ b .
$$

The minimum runs over all pressures of the mesh with mean value zero, the maximum over all velocities. In words, every pattern of the pressure must be felt by some velocity, and not ever more weakly on finer meshes. The condition excludes equal continuous functions [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…]. Background module M1 §4 introduces, in its Research part, such a condition for a single unknown field.

| Cells per side | Equal functions: silent patterns, without the constant | Equal functions: weakest pattern that is felt | Finer velocity: weakest pattern |
|:---------------|:-------------------------------------------------------|:----------------------------------------------|:--------------------------------|
| 4              | 7                                                      | 0.19                                          | 0.47                            |
| 8              | 7                                                      | 0.11                                          | 0.46                            |
| 12             | 7                                                      | 0.07                                          | 0.46                            |

The number $b$ in the square box, once the silent patterns are set aside (ours).

With equal functions, the seven silent patterns make $b$ zero, and the others are felt ever more weakly on finer meshes. On 40 cells per side the value has fallen to 0.02. With the finer velocity it is still 0.45. The values hold for uniform squares.

**To remember.** Refining the mesh does not repair a poor combination. The weakest pattern is felt less on the finer mesh.

Elements for heart muscle

A recent review describes the choices for muscle (Brown et al. 2025). Simple elements that enforce the constant volume by a penalty become too stiff and show faulty pressures [Brown et al. 2025, Section 7 Numerical formulations]. The first effect is called *locking*. If the pressure is an unknown of its own, the Taylor–Hood element is the most common of the pairs that fit together [Brown et al. 2025, Section 7 Numerical formulations]. According to the review, however, elements of higher order of this kind are not robust enough for large deformations [Brown et al. 2025, Section 7 Numerical formulations], so that simple pairs are preferred in practice [Brown et al. 2025, Section 7 Numerical formulations]. One of them, with a constant pressure in each brick-shaped cell, is stable only at the limit and can show false patterns [Brown et al. 2025, Section 7 Numerical formulations]. Linear tetrahedra with additional stabilising terms [Brown et al. 2025, Section 7 Numerical formulations] are the other route.

**To remember.** A muscle that looks too stiff may be a fault of the elements. Repeat the calculation with another type of element before changing the material.

The pressure at very short time steps

Earlier work on the PSPG method reported that a very short time step must lead to an unstable pressure [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…]. For the beating flow in arteries this would be awkward. A later analysis of slow flow without transport proved error bounds for steps of any length [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…], and showed that the fault does not appear with a suitable velocity at the start [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…]. The proof holds for smooth solutions [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…] and one simple implicit method [John and Novo 2015, ANALYSIS OF THE PRESSURE STABILIZED PETROV-GALERKIN METHOD FOR THE EVOLUTIONARY STOKES EQ…].

**To remember.** If the pressure swings only in the first steps of a simulation, suspect the state from which it was started.

What the example of the box leaves out

Our additional term is $-\beta h^2(\nabla p,\nabla q)/\mu$, where $\beta$ is the strength in the figure. It is only a part of the PSPG method and is not consistent, which is one reason why the pressure becomes flat at large strength. Neither combination in the example keeps the volume of each single cell exactly. At a strength of 0.05 and 0.1, the largest net flow out of a cell is 9 to 15 times larger with equal functions than with the finer velocity (ours).

**To remember.** The example shows the two faults, too weak and too strong. The values 0.05 and 0.1 are not a recommendation for another program.

## 3. Velocity and pressure in separate steps

**In short.** It is expensive to solve for velocity and pressure together. Many programs first move the blood without regard to its volume and then correct the result with a pressure. This is cheaper, and it disturbs the solution near walls and openings, where results are often read. Between walls, in our example, the disturbance almost vanishes if the first step keeps the pressure of the previous one. At an opening, an error of the pressure can remain, however short the step is.

In every time step, velocity and pressure depend on each other. Calculating them together requires the solution of one large and awkward system of equations (§6). Programs therefore often separate the two [Dong 2015, Section 1 Introduction]. It is worth knowing what this shortcut costs, since its error does not disappear when the mesh is refined.

### The two steps of the shortcut

The usual shortcut is the *projection method*. It calculates a provisional velocity from the momentum equation [Griffith 2017, Section 4 Solution methodology], without asking for a constant volume. It then removes the part that changes the volume [Griffith 2017, Section 4 Solution methodology]. With $\mathbf u^*$ for the provisional velocity and $\phi$ for the correction of the pressure, and with transport left out for brevity, one time step reads

$$
\begin{aligned}
\rho\,\frac{\mathbf u^* - \mathbf u^{n}}{\Delta t} &= -\nabla p^{\text{old}} + \mu\nabla^2\mathbf u^* , \\
\nabla^2\phi &= \frac{\rho}{\Delta t}\,\nabla\cdot\mathbf u^* , \\
\mathbf u^{n+1} &= \mathbf u^* - \frac{\Delta t}{\rho}\nabla\phi .
\end{aligned}
$$

The second line follows from the third if the new velocity is to keep the volume constant. The new pressure is $p^{\text{old}} + \phi$. There are two variants. In the first, the old pressure is *left out* of the first line. In the second, it is *kept*.

The weak point is the boundary. The equation for $\phi$ needs a condition at the wall, although the original problem has none for the pressure. The usual choice is that $\phi$ has no slope across the wall. The true pressure may well have one. In addition, the correction pushes the fluid along the wall, where it should stick.

**To remember.** The shortcut makes its error at the boundary. That is where the wall shear stress and the pressure difference of a vessel are read, so a good velocity in the middle does not show that the shortcut was harmless.

### Between two walls

We calculated both variants for a channel 8 mm high, as wide as the carotid artery of our adult, with a flow that swings at the heart rate and whose exact solution is known. To see the error of the shortcut alone, each result was compared with a second calculation that repeats the two steps until velocity and pressure fit together.

| Time step | Error of the wall shear stress, pressure left out | Pressure kept | For comparison: error of the time step itself |
|:----------|:--------------------------------------------------|:--------------|:----------------------------------------------|
| 8 ms      | 10.6%                                             | 0.7%          | 3.4%                                          |
| 4 ms      | 5.4%                                              | 0.2%          | 1.7%                                          |
| 1 ms      | 1.4%                                              | 0.01%         | 0.4%                                          |

Largest error during one beat in a channel between two walls, as a share of the amplitude of the wall shear stress (ours).

If the pressure is left out, the shortcut is about three times as harmful as the time step itself. If it is kept, the shortcut hardly matters in this channel. Halving the step halves the first error and quarters the second.

**To remember.** Between walls, keep the old pressure in the first step. This costs nothing, and in our channel at 4 ms it lowered the error of the wall shear stress from 5.4 to 0.2%.

### At an opening

Every model of an artery ends somewhere, and the blood leaves through an open side. There, the force on the fluid is prescribed. It consists of the pressure and a small viscous part. The correction needs a value at this side, and the obvious choice takes only the change of the prescribed force into account. The viscous part gets lost.

We opened one side of the channel and kept the old pressure. The pressure at the opening was then wrong by about 4% of its amplitude, with steps of 8 ms as well as with steps of 0.5 ms (Figure 3, right). These 4% are exactly the lost viscous part of our example. Away from the opening the error shrinks with the step.

**Figure 3.** Between two walls, the error of the shortcut falls with the time step, and it is small if the old pressure is kept (left). At an opening it stays at about 4% for every step (right). *Try:* shorten the step from 8 to 0.5 ms, and compare the right edge of both pictures. *Simplified:* one wavelength of a prescribed swinging flow, without transport. The jagged line next to the opening belongs to a layer thinner than a tenth of a millimetre. In the right-hand example the prescribed pressure swings as strongly as the pressure inside the channel. At 8 ms, the error just beside the opening is even larger than at the opening itself, about 6%. Other flows give errors of other sizes.

A published study of a heart valve warns in the same sense that, with the usual form of the shortcut, a high order of accuracy may be out of reach where fluid flows out [Griffith 2017, Section 4 Solution methodology].

What helps? In our example, repeating the two steps once within each time step lowered the error of the wall shear stress from 6.2 to 0.2% at 4 ms. The error of the pressure at the opening stayed at 4% even after ten repetitions. It disappears only if the correction of the pressure also contains the lost viscous part (box). Another way is to solve for both together and to use the shortcut only as an aid for the solver, which removes the error of the splitting [Griffith 2017, Section 4 Solution methodology].

The shortcut remains useful. In a study of 38 aneurysms of brain arteries, whose program kept the old pressure [Evju et al. 2017, Methods], the authors state second-order accuracy in space and time [Evju et al. 2017, Methods]. Backflow at an open end is another difficulty, which Lecture 5 §4 treats.

**To remember.** Read pressures and wall shear stresses at some distance from the open ends. Shortening the time step tests the error inside the vessel. The constant error at the opening itself does not show up in this test.

Layers at the wall and the open channel in numbers

**Thickness of the layer.** During one time step, viscosity carries a disturbance over a distance of about $\sqrt{\nu\Delta t}$. For blood this is 0.057 mm at 1 ms and 0.115 mm at 4 ms. With the pressure left out, the error is steepest in a layer of this kind, which is as thin as the first cells of a mesh refined at the wall. With the pressure kept, the layer is thinner still, about 0.02 mm at 4 ms. The largest error of the pressure at the wall falls from 1.5% at 4 ms to 0.5% at 1 ms in the first variant, and from 0.16 to 0.04% in the second (ours).

**The two outlets.** In the open channel, the fluid leaves through a flat side opposite the wall. The viscous part is 4% of the amplitude of the pressure.

| Pressure prescribed at the opening                  | Error of the wall shear stress on the opposite side, 4 ms | 1 ms  | Error of the pressure 1 mm from the opening, 4 ms | 1 ms          |
|:----------------------------------------------------|:----------------------------------------------------------|:------|:--------------------------------------------------|:--------------|
| Constant                                            | 2.2%                                                      | 0.14% | practically 0                                     | practically 0 |
| Swinging as strongly as the pressure in the channel | 6.2%                                                      | 1.5%  | 2.0%                                              | 0.5%          |

The open channel with the old pressure kept (ours).

In both cases the error at the opening itself is 4%. With the constant pressure it sits in a thin layer that a shorter step makes thinner and not weaker.

**The missing part.** The error at the opening disappears if $\mu\,\nabla\cdot\mathbf u^*$ is subtracted from the new pressure. With this corrected form, the error at the opening at 4 ms was 3.0% after one pass and 0.03% after two (ours).

**An exception.** The old pressure is not always the better choice. In the open channel with the swinging pressure, the wall shear stress was wrong by only 0.5% at 4 ms if the pressure was left out. In this special flow the true pressure happens to be zero at the wall. With the constant pressure the same variant was wrong by 72% (ours). Corners, where a wall meets an opening, are not contained in the example.

**To remember.** The errors depend on the flow and on the condition at the opening. For a flow of one’s own, repeating the two steps within one time step is a quick test of the wall shear stress.

## 4. Mesh and time step for the electrical front

**In short.** In each place of the heart, the voltage jumps within about a millisecond, and the jump runs through the muscle as a front. Across the fibres this front is only a fifth of a millimetre thick in our example. A mesh that is too coarse gives it a wrong speed and can even stop it. In a comparison of eleven programs, the spacing of the mesh mattered far more than the time step, and the usual time steps were sufficient wherever the program ran. The mesh should therefore be judged across the fibres.

Lecture 6 describes how the front arises. The voltage spreads from cell to cell like heat, and at each place the currents through the cell membrane drive it up. Here we need only two properties: the front is thin, and it is about three times faster along the fibres than across them. A program must resolve this thin front, because its speed decides when each part of the heart contracts.

### Eleven programs and one block of muscle

A wave travelling at the wrong speed still looks like a wave. The error becomes visible only by comparison. In a study of 2011, eleven programs calculated the same block of muscle, stimulated at one corner, with three spacings and three time steps [Niederer et al. 2011, (d). Numerical methods]. The groups compared the time at which the last corner is activated. The programs were compared with each other and not with a heart (Niederer et al. 2011).

| Spacing | Last activation                                                                                                                                                              | Judgement                                                                                             |
|:--------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------|
| 0.5 mm  | errors of about 180 to 230% [Niederer et al. 2011, (a). Converging simulations] in all programs with finite differences and most with finite elements, that is 120 to 142 ms | far from the solution                                                                                 |
| 0.1 mm  | 37.8 to 48.7 ms [Niederer et al. 2011, (a). Converging simulations] in all eleven                                                                                            | some errors above 10% [Niederer et al. 2011, (a). Converging simulations]                             |
| 0.05 mm | 43.18, 42.76, and 42.53 ms [Niederer et al. 2011, (a). Converging simulations] in the three that tried                                                                       | the true value is probably between 42.5 and 43 ms [Niederer et al. 2011, (a). Converging simulations] |

The comparison of eleven programs. The times in the first row follow from the stated errors and a true value of 43 ms (ours).

In most programs, the last corner is thus reached at 120 to 142 ms on the coarse mesh, whereas the true value is about 43 ms.

> **Calculation.** Last activation at a spacing of 0.5 mm: 180% error: 43 ms × 2.8 = 120 ms; 230% error: 43 ms × 3.3 = 142 ms

For most programs, a finer mesh made the wave faster [Niederer et al. 2011, (a). Results]. Two programs were much less sensitive to the mesh, which shows that so large an error is not inevitable [Niederer et al. 2011, (a). Converging simulations].

The time step had much less influence. The authors found no significant effect on the activation times [Niederer et al. 2011, (a). Results]. They conclude that the steps used in earlier studies are short enough, provided that the calculation runs at all [Niederer et al. 2011, (a). Converging simulations], and that the spacing is what the results depend on [Niederer et al. 2011, (a). Converging simulations].

This holds for arrival times in tissue at rest. It need not carry over to a wave that circles: with one of two ionic models, such a wave changed its form and place with the time step (see Lecture 6 §1).

**To remember.** For arrival times, spend the computing time on the mesh first and on the time step second. Ask of every published activation map which spacing it used, since a map with a front that is too slow looks just as convincing.

### Along and across the fibres

Why is a spacing of 0.5 mm so harmful? The answer is the thickness of the front. We take the simplest equation with a travelling front, for which the exact speed is known (see Lecture 6 §2),

$$
\partial_t v = \partial_x(D\,\partial_x v) + k\,v\,(v-v_\text{th})(1-v) .
$$

Here $v$ is the voltage, scaled from 0 at rest to 1 in the excited state, $v_\text{th} = 0.1$ is the threshold, and $k$ is a rate. The coefficient $D$ says how fast the voltage spreads. The values are those of Lecture 6 §2. With the conductivities of the benchmark, $D$ is 0.095 mm²/ms along the fibres and 0.0126 mm²/ms across them. The rate is chosen so that the front moves with 0.6 m/s along the fibres, and the same equation then gives 0.22 m/s across them. The rise of the voltage from 10 to 90% extends over 0.56 mm along the fibres and only 0.20 mm across.

| Spacing | Speed along the fibres | Speed across the fibres |
|:--------|:-----------------------|:------------------------|
| 0.1 mm  | 99%                    | 93%                     |
| 0.2 mm  | 96%                    | 81%                     |
| 0.5 mm  | 84%                    | 40%                     |

Speed on the mesh as a share of the true speed (ours, straight front on a line).

The table holds for linear elements with *lumping*, a common simplification that treats the rate of change at each node separately. The first box below shows what changes without it.

Across the fibres, the front stops altogether at a spacing of about 0.63 mm, and along them only at 1.7 mm. The voltage then no longer reaches the threshold at the next node. The computed heart would have a block of conduction that is a product of the mesh.

**Figure 4.** The same mesh resolves the front along the fibres and misses it across them. Left: the front at the nodes of the mesh. Right: the speed on the mesh as a share of the true speed, with the usual simplification of the mass matrix, called lumping (solid), and without it (dashed). *Try:* raise the spacing from 0.1 to 0.25 mm, which is often quoted as sufficient, and then to 0.65 mm. *Simplified:* a straight front on a line with one simple current, and very short time steps. Models with real ionic currents rise more steeply and need finer meshes.

A spacing of 0.25 mm is often quoted as sufficient [Niederer et al. 2011, (a). Converging simulations], and the authors of the benchmark doubt it. In our example it slows the front by 6% along the fibres and by a quarter across them. For an error of 5%, a spacing of 0.24 mm is enough along the fibres, and 0.09 mm is needed across. These two values belong to this front. Its thickness is its speed times the duration of the rise, here 0.93 ms. If the voltage rises in half the time at the same speed, the front is half as thick, and the same error requires half the spacing, 0.045 mm across the fibres.

It is tempting to raise the conductivity in the program until the speed is right again. This helps in one direction at a time. A correction found along the fibres does not remove the larger error across them, and it hides the fault of the mesh in a property of the tissue.

**To remember.** Judge the mesh by the front across the fibres. Two to three cells on the rise of the voltage gave an error of about 5% in our example. A steeper rise makes the front thinner and requires smaller cells. If the conductivity was adjusted on a coarse mesh, it belongs to this mesh and may not be carried over to another.

### The time step

A simple explicit method has a limit for the spreading of the voltage. In three dimensions it is

$$
\Delta t \ \le\ \frac{h^2}{2\,(D_\text{along} + 2D_\text{across})} .
$$

For the block of muscle this means 0.042 ms at a spacing of 0.1 mm, and a quarter of it, 0.010 ms, at 0.05 mm. One beat at 0.1 mm then has about 20,000 steps.

> **Calculation.** Largest explicit step for the front in three dimensions: Coefficients: 0.095 + 2 × 0.0126 = 0.120 mm²/ms; Spacing 0.1 mm: 0.01 mm² ÷ (2 × 0.120 mm²/ms) = 0.042 ms; Spacing 0.05 mm: a quarter, 0.010 ms

This agrees with the benchmark, where three programs ran with 0.04 ms and failed with 0.05 ms [Niederer et al. 2011, (b). Failed simulations]. The limit decides whether the program runs. How accurate the result is, is a separate question.

A second limit comes from the cell membrane. Its gates, which open and close the channels for the ions, move very fast. In models of heart cells, the fastest and slowest variables typically differ by a factor of 100 to 1000 [Coudière et al. 2017, Introduction]. Such a system is called stiff. Take a gate that approaches its target 1 with a time constant of 0.02 ms, and a step of 0.05 ms. The explicit step overshoots, and the gate jumps to 2.5 and then to −1.25, although it must lie between 0 and 1.

> **Calculation.** Two explicit steps of a fast gate: Each step multiplies the distance to the target by 1 − 0.05 ÷ 0.02 = −1.5; Start at 0, target 1: the distance 1 becomes −1.5, and the gate jumps to 2.5; Second step: the distance becomes +2.25, and the gate falls to −1.25

The remedy uses the exact solution. If the voltage is held fixed during a step, each gate follows an exponential curve, which leads it from 0 to 0.92. This *Rush–Larsen* method keeps every gate between 0 and 1, however long the step [openCARP manual 7.0, Section 3.1.1 Hodgkin-Huxley dynamics].

Programs usually combine three measures.

1.  They separate the currents at each node from the spreading between the nodes. This is called operator splitting (M2 §5).
2.  They move the gates with exponentials and calculate the spreading implicitly. Neither then limits the step.
3.  They use a finer mesh and shorter steps for the electrical wave than for the movement of the muscle. A review names a few hundred micrometres [Brown et al. 2025, Section 7 Numerical formulations] and steps below a millisecond [Brown et al. 2025, Section 7 Numerical formulations] for the wave, and 1 to 5 mm [Brown et al. 2025, Section 7 Numerical formulations] with steps of about 1 ms [Brown et al. 2025, Section 7 Numerical formulations] for the movement.

An implicit step removes the limit for stability, and accuracy remains a separate question. The benchmark found the usual steps sufficient. In one other program, the longest step delayed the last activation by 10% (box). A check with a shorter step is therefore still worth its price.

If only the arrival times are needed, a simpler model avoids the front altogether. The eikonal model calculates the arrival time directly and works on much coarser meshes [Sali 2016, thesis, Abstract]. The approximation is generally rather good [Sali 2016, thesis, Abstract], but it misses some situations [Sali 2016, thesis, Abstract]. Lecture 6 §4 says when it is enough.

**To remember.** The limit of an explicit method tells whether the program runs, not whether its answer is right. A gate that stays between 0 and 1 is likewise no proof of an accurate rise of the voltage.

Two choices inside the program that change the speed

**The mass matrix.** With linear elements, the rates of change at neighbouring nodes are coupled through the mass matrix. Many programs add up each row on the diagonal, which is called mass lumping. The coupling disappears, and explicit steps become possible. The table in the open text holds for this choice. With the full matrix, the front is too fast on moderate meshes.

| Spacing | Full matrix, along | Full matrix, across |
|:--------|:-------------------|:--------------------|
| 0.1 mm  | 101%               | 105%                |
| 0.2 mm  | 103%               | 108%                |
| 0.5 mm  | 108%               | 87%                 |

Speed as a share of the true speed with the full mass matrix and the current calculated at the nodes (ours).

The error across the fibres first grows and then changes its sign. Two meshes can therefore agree although both are wrong: at 0.12 and at 0.24 mm, the front is 7% too fast across the fibres (ours). A third, finer mesh reveals this.

In the benchmark, the developers of one of the two less sensitive programs gave this as a possible reason [Niederer et al. 2011, 6. Discussion]. Neither program lumps the matrix. With lumping, their activation times on coarse meshes rose clearly [Niederer et al. 2011, 6. Discussion].

**The current.** The current through the membrane can be calculated at the nodes or inside the elements. If the voltage is interpolated and the current is calculated inside, the front in our example becomes much too fast across the fibres: 128% at 0.2 mm and 232% at 0.5 mm with lumping, and 124 and 215% without it. In one program of the benchmark, two ways of calculating the current changed the results by up to 8% at 0.1 mm [Niederer et al. 2011, 6. Discussion].

**To remember.** A front can be too slow or too fast on the same mesh, depending on the program. The report of a simulation should name both choices.

The time step in one other program

The makers of the commercial program LS-DYNA repeated the benchmark (L’Eplattenier et al., LS-DYNA report). In their table, the size of the mesh again matters most. One of its methods uses the model with separate voltages inside and outside the cells (bidomain), and not the simpler model of the benchmark. With this method, the last activation at the longest step comes at 61.2 ms for 0.5 mm [L’Eplattenier et al., LS-DYNA report, t3] and 44.4 ms for 0.1 mm [L’Eplattenier et al., LS-DYNA report, t3]. The step is not without effect, however. At 0.1 mm, the same method gives 40.4 ms [L’Eplattenier et al., LS-DYNA report, t3] with a step ten times shorter, so the long step delays the last activation by 10% (ours). The value at the short step is itself about 2 ms below the range in which the benchmark expects the true one. At the longest step, two explicit methods failed, and two implicit ones ran [L’Eplattenier et al., LS-DYNA report, ¶38], with 44.2 [L’Eplattenier et al., LS-DYNA report, t3] and 46.1 ms [L’Eplattenier et al., LS-DYNA report, t3].

This is one program, tested by its makers. The finding of the benchmark rests on the programs that ran at all steps. Both agree that the spacing has the larger effect.

The exponential formula for the gates is exact only while the voltage stands still. During the rise of the voltage it does not, so the method as a whole is of first order. Formulas of higher order in the same spirit exist (Coudière et al. 2017).

**To remember.** If a program allows a long step because it is implicit, repeat one calculation with a step several times shorter and compare the last activation time.

## 5. Pressure waves in one dimension

**In short.** The pressure pulse runs along an artery many times faster than the blood. In a simple method, the pulse must not cross more than one cell in one step, so the pulse and the shortest cell of the network set the time step. Methods without this limit exist, but a simple one flattens the pulse. This looks exactly like the damping by a viscous vessel wall.

A model of the whole arterial tree follows the blood only along the vessels (see Lecture 4). It has few unknowns, and one calculation takes seconds or minutes instead of hours or days. Its difficulty is the pressure pulse. The pulse runs at the speed $c$, relative to blood that moves with $U$.

### The step that the pulse permits

In explicit methods, the speed of the pulse sets the time step [Acosta et al. 2014, Section 1 Introduction], although the blood itself is perhaps ten times slower or more [Acosta et al. 2014, Section 1 Introduction]. The Courant number measures how many cells the pulse crosses in one step:

$$
\mathrm{Co} = \frac{(c+U)\,\Delta t}{h} .
$$

For the simple explicit methods of this section it must not exceed 1. This is the CFL condition.

In a network with cells of 1 cm, the pulse of our adult permits steps of 1.9 ms, or about 440 steps for a beat. The limit is set by the smallest cell. A single vessel piece of 1 mm raises the number for the whole network to about 4,400, unless each vessel has its own step.

> **Calculation.** Steps for one beat in a network with cells of 1 cm: 10 mm ÷ (5 + 0.25) m/s = 1.9 ms; 833 ms ÷ 1.9 ms = 438, about 440 steps; With one cell of 1 mm: ten times as many, about 4,400

**To remember.** Before calculating a network, look for its shortest cell. It sets the time step for everything else if the pulse is equally fast everywhere, and it may be a tiny side branch that no one needs. If the speeds differ, the smallest ratio of cell length to speed decides.

### A pulse that loses its height

In a uniform vessel without friction, a small pulse keeps its shape while it travels. Any change is an error of the method, which makes the test simple. Figure 5 sends a pulse with a width of 10 cm (standard deviation) over a distance of 1 m, with cells of 1 cm.

| Method                                | Courant number | Height after 1 m |
|:--------------------------------------|:---------------|:-----------------|
| Explicit, first order (upwind)        | 0.5            | 82%              |
| Implicit, first order                 | 0.5            | 63%              |
| Implicit, first order                 | 5              | 38%              |
| Explicit, second order (Lax–Wendroff) | 0.5            | nearly 100%      |

Height of a pulse that should arrive unchanged (ours).

Above a Courant number of 1, both explicit methods fail. The implicit method runs with any step and pays with a flat pulse.

**Figure 5.** A pulse after 1 m, which should arrive unchanged (grey). Both simple methods flatten it, and on cells of 1 cm the method of second order keeps its shape up to a Courant number of 1. On cells of 4 cm it distorts the pulse as well. *Try:* raise the Courant number from 0.5 to a value above 1, then return to 0.5 and use cells of 4 cm. *Simplified:* one wave in one direction at 5 m/s, without friction and reflections.

The loss can be calculated in advance. The error of the first-order method acts like an additional diffusion, called numerical diffusion (M2 §3). A bell-shaped pulse of width $s$ has the following height after the distance $L$:

$$
\text{height} = \left[1 + \frac{h\,(1-\mathrm{Co})\,L}{s^2}\right]^{-1/2} .
$$

For the implicit method, $1+\mathrm{Co}$ takes the place of $1-\mathrm{Co}$. The formula gives the values of the table. It also shows how slowly a finer mesh helps. With cells of half the size, the explicit method keeps 89% instead of 82%. For a loss of only 1%, the cells would have to be 0.4 mm long (ours).

> **Calculation.** Height of the pulse after 1 m: Upwind scheme, Courant number 0.5: 1 + 0.01 × (1 − 0.5) × 1 ÷ 0.1² = 1.5, and 1 ÷ √1.5 = 0.82; Implicit scheme, Courant number 0.5: 1 + 0.01 × 1.5 × 1 ÷ 0.1² = 2.5, and 1 ÷ √2.5 = 0.63; Implicit scheme, Courant number 5: 1 + 0.01 × 6 × 1 ÷ 0.1² = 7, and 1 ÷ √7 = 0.38

> **Calculation.** Height with a spacing of 0.5 cm: 1 + 0.005 × 0.5 × 1 ÷ 0.1² = 1.25, and 1 ÷ √1.25 = 0.89

The remedy is a method of at least second order. A review of the subject presents such an explicit method [Kim and Tithof 2025, Section 5.2 Steps for MUSCL implementation]. A study of a network of 37 vessels chose one of high order because it carries waves without distorting or flattening them much [Alastruey et al. 2011, Numerical solution]. Used well, different methods agree. A comparison of six methods on six test cases, which we know only from its abstract, reports good agreement for the main features of pressure, flow, and area [Boileau et al. 2015 (abstract), ¶4].

**To remember.** Use a method of second order, with a Courant number just below 1 in the smallest cell. An implicit method of first order is comfortable, and its comfort is paid for with the height of the pulse.

### False damping and a viscous wall

In a real artery, the pulse is damped too, by friction in the blood and by the viscosity of the wall (see Lecture 4 §2). The method and the body thus produce the same picture. This becomes dangerous when the viscosity of the wall is estimated by fitting a model to measured pulses (see Lecture 11). If the method already flattens the pulse, the estimate of the wall viscosity comes out too small. If the wall is left out of the model, the fit may even look good for the wrong reason.

One laboratory study avoided the question. For its network of silicone tubes it took the wall viscosity from a stretching test of the material [Alastruey et al. 2011, Numerical parameters from in vitro data] and not from the pulses.

**To remember.** Before the damping of a pulse is attributed to the wall, halve the cells and the time step together. The part that changes comes from the method. What remains is not yet the wall, because halving removes only about half of the false widening of a first-order method. In our example with a Courant number of 5, the height rises from 38 to 50%, although nothing at all should be lost.

Methods without the limit, and walls that shorten the step

**Following the wave.** A method that follows each wave along its own path has no such limit. One of them is stable with any step [Acosta et al. 2014, Section 2 Characteristics for one-dimensional blood flow]. It is of first order [Acosta et al. 2014, Table 1], and its authors observe false diffusion on coarse meshes [Acosta et al. 2014, Section 7 Conclusion], so the warning above holds for it as well. They estimate that it is at least a thousand times as efficient [Acosta et al. 2014, Section 6.3 Vessel networks] as their own explicit comparison method. The estimate combines the time per unknown, measured over 20 steps [Acosta et al. 2014, Section 6.2 Single uniform vessel] in their Matlab programs [Acosta et al. 2014, Section 6.2 Single uniform vessel], with the ratio of the permitted steps. It is not a timing of two complete calculations of equal accuracy. In a network of five vessels, the two results differed by less than 2% [Acosta et al. 2014, Section 6.3 Vessel networks].

**A viscous wall.** The viscosity of the wall adds a term of the diffusion type, with a shorter limit. In the network of 37 vessels, the step had to be shortened [Alastruey et al. 2011, Numerical solution] from 100 to 20 µs. The authors still call an explicit method practical [Alastruey et al. 2011, Numerical solution]. If the wall reacts very fast, the step can become too short to be useful [Bertaglia and Pareschi 2023, Section 4 Asymptotic-preserving method]. The authors of that study therefore treat the waves explicitly and the reaction of the wall implicitly (Bertaglia and Pareschi 2023).

**To remember.** A method without a limit for the step still has a limit for accuracy. Compare methods at equal accuracy, not at equal cells.

## 6. The cost of a heartbeat

**In short.** The amount of work for one beat is roughly the number of unknowns times the number of time steps. For five centimetres of the carotid artery we obtain about one billion, for a small block of heart muscle about eight billion. Half the spacing costs 16 times as much if the step is halved too, and 32 times as much if the step must be quartered. By our conversion, the five published runs compared here took between about 200 and 27,000 core-hours for one beat. These numbers belong to different problems and do not rank the programs.

The preceding sections named two demands: a fine mesh and a short step. Together they decide whether a question can be answered at all. We first calculate the cost by hand and then look at what others report. The two are kept apart. A rule tells how the cost changes if one program refines its mesh. It does not tell how long another program takes.

### Unknowns times steps

If a program spends about the same work on each unknown in each step, the cost of a beat is

$$
\text{cost} \ \propto\ \text{unknowns} \times \text{steps} .
$$

This assumption is favourable. It requires a solver that does not become slower on larger meshes.

**The carotid artery, 0.2 mm.** The piece of 5 cm needs about 314,000 points and four unknowns at each. If the step follows the blood, which should cross about one cell per step, one beat has about 1,040 steps. The product is 1.3 billion.

> **Calculation.** Unknowns times steps in the carotid artery: Points: 2,513 mm³ ÷ (0.2 mm)³ = 314,159; Unknowns: 4 × 314,159 = 1.26 million; Step: 0.2 mm ÷ 0.25 m/s = 0.8 ms, so 833 ms ÷ 0.8 ms = 1,042 steps; 1.26 million × 1,042 = 1.3 billion

**The block of heart muscle, 0.1 mm.** The block has only a sixth of the volume, but its mesh is twice as fine. It needs 420,000 points with one voltage each. An explicit method takes about 20,000 steps for a beat. The product is 8.4 billion, over six times that of the artery. The currents through the cell membrane are not yet counted. In one model of a human heart cell they need 50 exponential functions at each node [Coudière et al. 2017, Introduction] per evaluation, and they are the largest part of the work [Coudière et al. 2017, Introduction].

> **Calculation.** Unknowns times steps in the block of muscle: Points: 20 × 7 × 3 mm³ ÷ (0.1 mm)³ = 420,000; Step: 0.0415 ms, so 833 ms ÷ 0.0415 ms = 20,075 steps; 420,000 × 20,075 = 8.4 billion

**The whole muscle of the left ventricle.** With 140 mL of muscle, the value of our adult, and the same mesh there are 140 million points, and one beat has 2.8 million million updates. If a core needed one microsecond for each, which is our assumption, this would take about 780 hours of one core.

> **Calculation.** The whole left ventricular muscle: 140 mL = 140,000 mm³, and ÷ (0.1 mm)³ = 140 million points; 140 million × 20,075 steps = 2.8 million million updates; × 1 µs = 2.8 million seconds = 780 hours of one core

What makes the heart muscle expensive is the thin front together with the explicit limit. In the artery, it is the number of points. With an implicit method for the spreading of the voltage, the longest step of the benchmark, 0.05 ms, would be possible. At 0.1 mm this saves little, because the explicit limit is 0.042 ms. The saving grows on finer meshes, where the explicit limit falls quickly.

**To remember.** Calculate unknowns times steps before starting a simulation. This takes a minute, and it shows whether the mesh or the step is the expensive part.

### Half the spacing: 16 or 32 times the cost

In three dimensions, half the spacing means eight times as many points, two in each direction. What happens to the step depends on the reason for which it was chosen.

| Reason for the step                                                                        | Step at half the spacing | Cost                 |
|:-------------------------------------------------------------------------------------------|:-------------------------|:---------------------|
| Fixed by something else, for example an implicit method whose step is already short enough | unchanged                | 8 × 1 = 8 times      |
| Transport or a wave: the step is proportional to the spacing $h$                       | half                     | 8 × 2 = **16 times** |
| Explicit diffusion: the step is proportional to $h^2$                                    | a quarter                | 8 × 4 = **32 times** |

Cost of half the spacing in three dimensions, for constant work per unknown and step.

The carotid artery belongs to the second row, and an explicit calculation of the electrical front to the third, as long as the spreading of the voltage sets the step. On a coarser mesh, the currents through the membrane can set it. If they allow at most 0.05 ms, the longest step of the benchmark, going from 0.2 to 0.1 mm costs only about 10 times as much. Going from 0.1 to 0.05 mm costs 32 times as much. There is another way into the third row. If a program is of second order in space and of first order in time, half the spacing quarters the error of the mesh, and only a quarter of the step quarters the error of the step as well. Accuracy then demands what stability demanded before.

> **Calculation.** Half the spacing with a step of at most 0.05 ms: The limit for the spreading equals 0.05 ms at a spacing of √(2 × 0.120 mm²/ms × 0.05 ms) = 0.11 mm; From 0.2 to 0.1 mm: 8 × 0.05 ÷ 0.0415 = 9.6; From 0.1 to 0.05 mm: 8 × 4 = 32

The step can also be dictated by a process that nobody is interested in. If the wall of the carotid artery moves, the pulse wave runs through the model. An explicit method would then need steps 21 times shorter than the blood alone. Implicit methods avoid this. In a published model of one healthy abdominal aorta, a moving wall cost slightly more than twice [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta] as much as a rigid one, because the step was made shorter [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta]. In its conclusions the paper says about two to three times [Figueroa et al. 2006, 4. Conclusions and future work]. This holds for the authors’ own method, which does not move the mesh of the blood [Figueroa et al. 2006, 4. Conclusions and future work]. Lecture 5 §5 describes the methods.

> **Calculation.** Steps with and without the pulse wave, spacing 0.2 mm: Blood alone: 0.8 ms; Blood and wave, explicit: 0.2 mm ÷ 5.25 m/s = 0.038 ms; 0.8 ÷ 0.038 = 21

**Does the rule hold in practice?** One study permits a test. It calculated the flow in the narrowed carotid artery of one patient on two meshes with the same time step. The larger mesh has 3.76 times as many cells, so the rule expects 3.76 times the cost. Reported were 4.60 times [Mancini et al. 2019, Constant Flow Simulations] for a constant flow and 4.18 times [Mancini et al. 2019, Pulsatile Flow Simulations] for a pulsating one. The large mesh thus cost 22 and 11% more than the rule says. It also ran on 96 cores [Mancini et al. 2019, Methods] instead of 32, and the source does not separate the two effects.

> **Calculation.** Rule and report for a narrowed carotid artery: Cells: 22.43 ÷ 5.97 = 3.76, with the same time step; Constant flow: 4.60 ÷ 3.76 = 1.22, so 22% more than the rule; Pulsating flow: 4.18 ÷ 3.76 = 1.11, so 11% more

**To remember.** Expect 16 times the cost for half the spacing in a flow if the step is halved as well, and 32 times for an explicit calculation of the electrical front if the spreading of the voltage sets the step. Both assume that the whole mesh is refined. For an implicit method the cost is higher if the solver becomes slower on the larger mesh. If the step stays the same while the mesh is refined, only a part of the error is tested.

### What one step costs

The rule assumes constant work per unknown. For an implicit method, this is the hard part. Each step ends in a large system of linear equations. In the mechanics of tissue, the authors of one program report that it takes over 90% of the computing time of large implicit problems [Maas et al. 2012, Journal of Biomechanical Engineering].

Such systems are solved round by round. Each round improves the solution, and the number of rounds decides the cost. For flow, the constant volume makes the system awkward, because its equations contain no pressure (M2 §7 names the methods for such systems). In a small example of ours, the rounds rose from 68 to 323 when the unknowns rose from 123 to 843. The work per unknown was then no longer constant, and the rule of the last part would have failed.

A preconditioner repairs this. It is a rough and cheap solution of the same problem, applied in every round. For flow it must contain an idea of how the pressure reacts, and this depends on the time step. With short steps, inertia decides. With long steps or in very small cells, viscosity decides. In our example with a short step, the right choice needed 3 rounds on every mesh. The wrong one needed 11 rounds on the smallest mesh and 31 on the largest (ours, box).

The electrical wave is easier in this respect. In the simplest tissue model the system is well behaved, and a short step makes it easier still. In the model with separate voltages inside and outside the cells, a second equation contains no time step, and its cost can prevent large or long calculations [Finsberg 2025, Statement of need].

**To remember.** Watch the number of rounds per step when the mesh is refined. If it grows, the solver does not fit the problem, and the estimate of 16 is too low. An explicit method has no such rounds.

### What published runs report

A core-hour is one processor core used for one hour. The table converts reported runs to one beat. The runs of the aorta, the atrium, and the whole heart were reported by the developers of the program. For the aorta, the paper gives two durations that do not agree. With four beats in place of three, the value would be 145 (see the notes at the end).

> **Calculation.** Core-hours for one beat: Aorta: 92 × 6.3 h ÷ 3 beats = 193; Narrowed carotid artery: 3.65 s for a step × 20,000 steps × 96 cores ÷ 3,600 = 1,947; Left atrium: 240 × 22 h ÷ 3 = 1,760; Whole heart, blood flow: 480 × 56 h = 26,880; Whole heart, activation and contraction: 240 × 1.333 h = 320

| Run                                                                                         | Mesh and step                                                                                                 | Computer, as reported                                                                                                                                  | Core-hours per beat (ours) |
|:--------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------|
| Aorta of a child, rigid walls (Africa et al. 2023)                                          | 2.9 million cells [Africa et al. 2023, Table 2], on average 0.8 mm, 1 ms                                      | 92 cores [Africa et al. 2023, Section 4.3 Application to a vascular case (Test III)] (Xeon Platinum 8160), 6.3 h for 3 beats                           | 193                        |
| Narrowed carotid artery of one patient, rigid walls, fluid like water (Mancini et al. 2019) | 22 million cells [Mancini et al. 2019, Methods], on average 0.19 mm, 0.05 ms                                  | 96 cores, 3.65 s for each step [Mancini et al. 2019, Pulsatile Flow Simulations]                                                                       | 1,947                      |
| Left atrium, moving walls (Africa et al. 2023)                                              | 2.4 million cells, on average 0.8 mm, 0.5 ms                                                                  | 240 cores, about 22 h [Africa et al. 2023, Section 4.4 Application to a cardiac case (Test IV)] for 3 beats (Xeon 8260)                                | 1,760                      |
| Whole heart, flow of the blood (Zingaro et al. 2023b)                                       | 3.9 million cells [Zingaro et al. 2023b, Table 1], on average 1.0 mm, 0.1 ms                                  | 480 cores [Zingaro et al. 2023b, Section 4.1 Computational setup] (Xeon 8260), 56 h [Zingaro et al. 2023b, Section 4.1 Computational setup] for 1 beat | 26,880                     |
| Whole heart, electrical wave and contraction (Zingaro et al. 2023b)                         | 0.18 million cells [Zingaro et al. 2023b, Table 1], on average 3.0 mm, 0.05 ms electrical and 1 ms mechanical | 240 cores of the same type, 1 h 20 min for 1 beat                                                                                                      | 320                        |

Reported runs, converted to core-hours for one heartbeat.

The numbers spread by a factor of more than 100. This is no ranking of the programs, because the problems differ in the number of cells, the number of steps, moving walls, valves, and the hardware. A rule of cost can therefore not be carried over from one of these programs to another, even if the runs are divided by cells and steps (box below).

Why the runs differ even for each cell and step

This box compares the four runs of the blood for each cell and step, counts the beats that the study of the whole heart needed, and adds two further reports.

If the four runs of the blood are divided by cells and steps, the spread does not disappear. One core needed 0.016 ms for one cell and one step in the narrowed artery, 0.25 ms in the aorta, 1.3 ms in the atrium, and 3.1 ms in the whole heart, a range of about 200. Even the last three, which were calculated with programs of one family [Zingaro et al. 2023b, Section 4.1 Computational setup], differ by a factor of 12. All four used linear functions for velocity and pressure, as the papers say of the narrowed artery [Mancini et al. 2019, Methods] and the whole heart [Zingaro et al. 2023b, Section 3 Numerical methods, ‘Numerical methods for the CFD cardiac model’]. The walls are rigid in the narrowed artery and in the aorta [Africa et al. 2023, Section 4.3 Application to a vascular case (Test III)] alike. Only the narrowed artery was calculated with a method that separates velocity and pressure (§3). In the atrium and in the whole heart, walls and valves move. The atrium [Africa et al. 2023, Section 4.4 Application to a cardiac case (Test IV)] and the whole heart [Zingaro et al. 2023b, Section 4.1 Computational setup] ran on the same supercomputer, so the processor does not explain the difference between them. The number of cores differs as well. With four unknowns at each node, the atrium had only about 6,500 unknowns per core [Africa et al. 2023, Table 2] and the whole heart 5,400 [Zingaro et al. 2023b, Table 1], against 24,000 in the aorta [Africa et al. 2023, Table 2] (ours), and a small share can make a core less efficient (box on more processors). The sources do not show which part of the difference comes from the problem, the method, the program, and the number of cores.

> **Calculation.** Time of one core for one cell and one step: Aorta: 193 × 3,600 s ÷ (2.92 million cells × 950 steps) = 0.25 ms; Narrowed carotid artery: 1,947 × 3,600 s ÷ (22.43 million × 20,000) = 0.016 ms; Left atrium: 1,760 × 3,600 s ÷ (2.44 million × 2,000) = 1.3 ms; Whole heart: 26,880 × 3,600 s ÷ (3.89 million × 8,000) = 3.1 ms; Largest ÷ smallest: 3.1 ÷ 0.016 = about 200

In the study of the whole heart, one beat of blood flow cost 84 times as much as one beat of electrical wave and contraction. The study itself calculated two beats of flow [Zingaro et al. 2023b, Section 4.1 Computational setup] and 20 beats of the other part [Zingaro et al. 2023b, Section 4.1 Computational setup], until it repeated itself. In total, the flow cost about 8 times as much. A cost per beat is thus only half of the information.

> **Calculation.** Flow against activation and contraction in the study of the whole heart: One beat: 26,880 ÷ 320 = 84; Study: 2 beats × 26,880 = 53,760, and 20 beats × 320 = 6,400; 53,760 ÷ 6,400 = 8.4

Two further reports show the range for heart models that contain the electrical wave. Another whole-heart model needed 6 h 20 min on 512 cores for five beats [Salvador et al. 2023, Table 4], which is 649 core-hours per beat (ours). One paper, citing earlier work, puts a very detailed model at up to 40 × 2,400 CPU hours [Peirlinck et al. 2022, Section 4 Discussion] for one beat, that is 96,000.

**To remember.** A cost per beat says little without the number of beats, and the cost per cell and step differed by a factor of about 200 between these runs.

The last row of the table deserves a look at the mesh. Its cells are 3 mm wide on average. The electrical part uses parabolas inside the cells [Zingaro et al. 2023b, Section 3 Numerical methods, ‘Numerical methods for the EM model’], so its nodes are about 1.5 mm apart (ours). By the standard of §4 this is coarse. Fifteen times finer nodes, about 0.1 mm, would mean several thousand times as many points. A cheap run and a fine mesh are not to be had together.

**To remember.** A number of core-hours is useful only together with the cells, the steps, the beats, and the hardware. With these, one can estimate the next run of the same program on a similar problem. For a different problem the estimate can fail: scaled by cells and steps, the run of the aorta gives about 2,200 core-hours for the flow in the whole heart (ours), and 26,880 follow from the report on the same family of programs.

### What a finer mesh buys

The price is worth paying only if the answer changes. How much it changes depends on the quantity.

In the study of 38 aneurysms, a coarse and a finer mesh gave almost the same velocity [Evju et al. 2017, Results]. The difference was below 1.2% in a measure for the whole vessel (the L2 norm), so it can be larger in single places. The highest wall shear stress was 15.6% too low on average [Evju et al. 2017, Results] on the coarse mesh. The values on the two meshes nevertheless correlated very strongly [Evju et al. 2017, Results], so a comparison between aneurysms suffers less than the single value. Five of the aneurysms were calculated on further meshes. Between the two finest, the mean wall shear stress changed by up to 5% [Evju et al. 2017, Results]. The highest wall shear stress still changed by up to 12% and its change along the wall by up to 40% [Evju et al. 2017, Results]. Part of this may come from the shape, because the wall itself changed slightly with the mesh [Evju et al. 2017, Discussion].

In the narrowed carotid artery, the blood leaves the narrow part as an unsteady jet, and its small vortices need a fine mesh. The authors chose 0.19 mm and a step of 0.05 ms as the best compromise [Mancini et al. 2019, Temporal Refinement Study], with the thinnest cells in and behind the narrowing. Their three coarser meshes gave different swings of the velocity [Mancini et al. 2019, Spatial Refinement Study] in the jet than the two finest. This is one vessel with a fluid like water, not a rule for all narrowings.

**To remember.** Judge the mesh by the quantity that will be reported. A mesh that is good enough for the velocity can be too coarse for the wall shear stress. Lecture 12 §4 shows how to test this and how to state the remaining error.

How the pressure block of the solver is chosen

An implicit step for velocity and pressure leads to a saddle-point system,

$$
\begin{bmatrix}\mathbf A & \mathbf B^\top\\ \mathbf B & \mathbf 0\end{bmatrix}
\begin{bmatrix}\mathbf u\\ \mathbf p\end{bmatrix} =
\begin{bmatrix}\mathbf f\\ \mathbf 0\end{bmatrix} ,
$$

where $\mathbf A$ contains inertia, transport, and viscosity, and $\mathbf B$ the change of volume. It is solved with a method such as GMRES (M2 §7). Eliminating the velocity leaves an equation for the pressure alone, with the matrix $\mathbf S = \mathbf B\mathbf A^{-1}\mathbf B^\top$. Up to the sign, this is the Schur complement. The preconditioner replaces it by something cheap.

- **Viscosity dominates.** $\mathbf A$ acts like $-\mu\nabla^2$. Its inverse cancels the two derivatives in $\mathbf B$ and $\mathbf B^\top$. $\mathbf S$ then acts like a multiplication by $1/\mu$.
- **Inertia dominates.** $\mathbf A$ acts like $\rho/\Delta t$. The two derivatives remain, and $\mathbf S$ acts like $-(\Delta t/\rho)\nabla^2$. This is the pressure equation of §3, which is why the shortcut of §3 can serve as a preconditioner.

| Unknowns | Long step, no help | Long step, viscous block | Short step, no help | Short step, viscous block | Short step, inertial block |
|:---------|:-------------------|:-------------------------|:--------------------|:--------------------------|:---------------------------|
| 123      | 68                 | 9                        | 92                  | 11                        | 3                          |
| 291      | 172                | 9                        | 180                 | 18                        | 3                          |
| 531      | 246                | 9                        | 243                 | 25                        | 3                          |
| 843      | 323                | 9                        | 303                 | 31                        | 3                          |

Rounds of GMRES until the residual has fallen by a factor of one million, in the box of §2 without transport (ours). “Long step” is the steady flow, “short step” 1 ms in a box of 10 mm with the viscosity of blood.

The ratio of inertia to viscosity is $L^2/(\nu\Delta t)$ for a structure of size $L$, about 30,000 here. For a single cell it is $h^2/(\nu\Delta t)$, 300 at 1 mm and 1 at 0.06 mm. In fine cells at a wall, both parts are therefore needed. Our test solves the velocity part exactly and contains no transport. It shows which block fits and not how long a real solver takes.

One published program uses GMRES with a block preconditioner of the type SIMPLE [Africa et al. 2023, Section 2.4 Linear algebra]. This type replaces $\mathbf A^{-1}$ by the inverse of the diagonal of $\mathbf A$, which suits short steps. Flows with strong transport may suffer from it [Hirschvogel et al. 2024, Section 2.3 Preconditioning and Linear Solution, ‘2.3.1 Schur Complement Preconditioner S…].

**To remember.** If the time step of a program is changed by a factor of ten, the best preconditioner can change as well. A run that suddenly becomes slow may have this simple reason.

More processors

More cores shorten the waiting time as long as each has enough to do. In a test by its developers on a cube with 53 million unknowns, a flow program became faster in proportion up to 768 cores, or about 70,000 unknowns per core [Africa et al. 2023, Section 4.1 Software verification and parallel performance (Test I)]. Beyond this, the solver of the linear system fell behind [Africa et al. 2023, Section 4.1 Software verification and parallel performance (Test I)]. For a pipe coupled to a small circuit, another group found an almost proportional gain up to 32 cores [Hirschvogel et al. 2024, Section 3 Fluid-0D: Blocked Pipe Flow with Bypass, ‘Strong scaling’], about 16,000 unknowns per core (ours). The flow in the whole heart had only about 5,400 unknowns per core [Zingaro et al. 2023b, Table 1] (ours).

The limit thus depends on the program and the problem. Past this limit, more cores still shorten the wait a little and raise the bill in core-hours.

**To remember.** Measure the time of a few steps with different numbers of cores before a long run. The cheapest run in core-hours is seldom the fastest one.

Free programs, as of December 2026

The table is a selection. It states what the sources read for this lecture say, with their dates. If a function is missing here, the source does not mention it.

| Program                                                              | Purpose                                                                                                 | Numerical choices named                                                                        | Date of the sources                   |
|:---------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------|:--------------------------------------|
| SimVascular with svMultiPhysics (SimVascular website (read 2026-12)) | from the image to the flow, with moving walls [SimVascular website (read 2026-12), ¶8], electrical wave | SUPG and PSPG                                                                                  | website 2026, table 2023, review 2025 |
| lifex, lifex-cfd (Bucelli 2024) (lifex website (read 2026-12))       | function of the heart [lifex website (read 2026-12), ¶2]: flow, electrical wave, muscle                 | SUPG and PSPG or multiscale terms, preconditioner of the type SIMPLE                           | papers 2023 and 2024, website 2026    |
| openCARP (openCARP website (read 2026-12))                           | electrical wave, from the cell to the organ [openCARP website (read 2026-12), ¶1]                       | operator splitting, exponential update of the gates                                            | manual 2021, website 2026             |
| fenicsx-beat (Finsberg 2025)                                         | electrical wave, in Python [Finsberg 2025, Summary]                                                     | finite elements                                                                                | paper 2025                            |
| Chaste (Niederer et al. 2011)                                        | electrical wave within a library for biology                                                            | finite elements, full mass matrix, no operator splitting [Niederer et al. 2011, 6. Discussion] | benchmark 2011, review 2025           |
| FEBio (Maas et al. 2012)                                             | mechanics of tissue, flow in vessels [Africa et al. 2023, Section 1 Introduction]                       | elements against locking                                                                       | paper 2012, table 2023                |
| Oasis (Africa et al. 2023)                                           | flow of blood                                                                                           | velocity and pressure in separate steps [Africa et al. 2023, Table 1]                          | table 2023                            |
| Ambit (Hirschvogel et al. 2024)                                      | coupled problems of the heart                                                                           | block preconditioners of the type SIMPLE                                                       | paper 2024                            |

Free programs as described in the sources read.

The comparison table of 2023 is part of the paper on lifex-cfd, so it was written by the makers of one of the programs (Africa et al. 2023). The review of 2025 is independent of that paper (Brown et al. 2025). “Free” has several meanings. The code of openCARP is public and free for academic purposes [openCARP website (read 2026-12), ¶1], which does not cover commercial use. The programs change every year, so a publication should name the version.

**To remember.** Choose a program by the difficulty that matters most in your problem, and read its current documentation. Whichever it is, first let it solve a problem with a known answer (see Lecture 12 §3).

## 7. Summary

**In short.** Fast transport, a pressure without an equation of its own, a thin electrical front, and a fast pulse each leave a typical trace in a computed solution. For each there is a method, and each method has a price. The mesh is set by the thinnest feature, and the time step by the fastest process that the method has to follow or by the limit of an explicit method. Half the spacing costs 16 times as much in a flow whose step is halved too, and 32 times as much for an explicit electrical front whose step must be quartered.

- **Zigzag in the velocity.** In the carotid artery of our adult, a mesh of 1 mm has a cell Péclet number of 38 by our calculation, far above the limit of 1. Where the velocity changes sharply within a cell, a zigzag can appear. The usual remedy adds viscosity along the flow, in a consistent way. With a common choice of the parameter, a shorter step alone weakens this protection.
- **Chessboard in the pressure.** Some patterns of the pressure are felt by no velocity. Use a finer description of the velocity, or an additional term with a stated strength. Look at the raw pressure once.
- **Separate steps for velocity and pressure.** Between walls, keep the old pressure. At an opening, an error remained in our example at every time step.
- **The electrical front.** In the comparison of eleven programs, the spacing mattered far more than the time step, and the usual steps were sufficient wherever the program ran. In our example with lumping, a mesh of 0.1 mm still gave a front 7% too slow across the fibres. A steeper rise of the voltage makes this error larger.
- **The pressure pulse.** The smallest cell sets the step of the network. A simple method flattens the pulse and can be mistaken for a viscous wall.
- **Cost by the rule.** By our calculation, unknowns times steps give 1.3 billion for five centimetres of the carotid artery at 0.2 mm, and 8.4 billion for a small block of muscle at 0.1 mm.
- **Cost by report.** By our conversion, the five runs compared here took between about 200 and 27,000 core-hours per beat. Per cell and step, the four runs of the blood differ by a factor of about 200 (ours), for reasons that the sources do not separate.

The next table collects the signs. The numbers belong to the examples of this lecture and are not limits for other problems.

| Difficulty             | Number that announces it                                                                               | Usual method                                                        | Price                          | Check                                                                                                                           |
|:-----------------------|:-------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------|:-------------------------------|:--------------------------------------------------------------------------------------------------------------------------------|
| Transport (§1)         | cell Péclet number $Uh/2\nu$ above 1                                                                     | SUPG, multiscale terms, upwind of second order                      | false diffusion, a parameter   | wall shear stress on a second mesh, and on a third for the size of the error                                                    |
| Pressure patterns (§2) | equal functions for velocity and pressure                                                              | Taylor–Hood, or PSPG                                                | more unknowns, or a parameter  | raw pressure at the nodes                                                                                                       |
| Separate steps (§3)    | none in advance                                                                                        | old pressure kept, steps repeated, correction at openings           | error at walls and openings    | at walls, repeat the two steps within one time step. At an opening this shows nothing: compare with a solution of both together |
| Electrical front (§4)  | width of the front across the fibres, divided by $h$                                               | fine mesh, or eikonal model                                         | unknowns                       | speed across the fibres on three meshes                                                                                         |
| Fast gates (§4)        | time step divided by the time constant above 1                                                         | exponential update                                                  | first order in time            | last activation with a shorter step                                                                                             |
| Pressure pulse (§5)    | Courant number above 1 (an explicit method fails), or a method of first order (the pulse becomes flat) | explicit method of second order, with a Courant number just below 1 | steps set by the smallest cell | height of a travelling pulse                                                                                                    |
| Linear system (§6)     | rounds per step grow with the mesh                                                                     | preconditioner that fits the step                                   | work in each round             | rounds on two meshes                                                                                                            |

The methods of this lecture solve four models of the series. The last question of the table is the most useful one before a large calculation.

|                                   | Flow in three dimensions                                                                                                  | Pulse in one dimension                                                                                                           | Electrical front                                                                                       | Arrival times (eikonal)                                                              |
|:----------------------------------|:--------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|
| **What does it calculate?**       | velocity, pressure, wall shear stress                                                                                     | pressure and flow along the vessels                                                                                              | voltage at each place and time                                                                         | time of activation at each place                                                     |
| **What does it leave out?**       | motion smaller than the mesh, and the wall unless it is added                                                             | everything across the vessel                                                                                                     | single cells                                                                                           | the form of the voltage, and some special situations                                 |
| **Which data does it need?**      | shape, inflow, conditions at the open ends                                                                                | lengths, widths, and stiffness of the vessels                                                                                    | fibre directions, conductivities, model of the cell                                                    | fibre directions, speeds                                                             |
| **When is a simpler one enough?** | if only pressure and flow along the vessel are asked for, and the losses in narrowings are small or known (see Lecture 5) | if only the total pressure and flow are asked for, and the travel time and reflection of the pulse do not matter (see Lecture 3) | if only arrival times in tissue at rest are asked for, away from scars and narrow gaps (see Lecture 6) | if a map measured in the same heart and the same rhythm already answers the question |

**To remember.** Four checks find most of the errors of this lecture: the raw pressure at the nodes, the reported quantity on a second mesh, one calculation with a shorter step, and a problem with a known answer. A second mesh shows whether the result still changes. How much error is left takes a third (see Lecture 12 §4). The constant error at an opening (§3) escapes the first three checks. The fourth finds it only if that problem has an opening.

## 8. Open questions

- **How do the programs compare in speed at equal accuracy?** The benchmark of the electrical wave did not ask for computing times [Niederer et al. 2011, (c). Benchmark evolution]. For flow in three dimensions we found no comparison with a common problem, machine, and tolerance in the papers we hold. For the pulse in one dimension, a study cites one that includes the time for one beat [Acosta et al. 2014, Section 1 Introduction], which we have not read.
- **Why did the programs still differ at 0.1 mm?** The last activation spread over 11 ms, and the authors could not explain it [Niederer et al. 2011, (a). Converging simulations]. Three programs at half the spacing agreed within less than 0.7 ms. The benchmark shows no such refinement for the other eight (Niederer et al. 2011).
- **How wrong is the speed across the fibres in models of whole hearts?** Published rules name one spacing without a direction. How far adjusted conductivities hide the error would have to be measured with realistic models of the cell.
- **How much of a fitted wall viscosity is numerical?** We found no estimate in the studies read here that fit the wall to measured pulses.
- **Can the parameter of the added viscosity be avoided?** For the best-known methods it depends on the mesh and on the time step. A result that no longer depends on it would show that the mesh is fine enough, and studies seldom report this test. This last point is our impression and not a count.

**To remember.** A fair comparison of two programs needs the same problem, the same accuracy, and the same machine. As long as one of the three is missing, treat a claim of speed as a claim about one program.

## 9. Check yourself

**Explain**

1.  Why can a finer mesh not simply remove the zigzag of §1 in the core of a large artery?
2.  The equations of blood flow contain no equation for the pressure. How does a pressure nevertheless come about, and how can a chessboard appear in it?
3.  Why does a mesh of 0.5 mm disturb the electrical wave across the fibres more than along them?

**Estimate**

4.  Blood flows at 0.5 m/s through a mesh of 0.5 mm. Calculate the cell Péclet number with a viscosity of 3.3 mm²/s. Can the Galerkin method zigzag?
5.  A block of muscle of 10 × 10 × 2 mm is calculated explicitly at a spacing of 0.2 mm. How many points and how many steps does one beat of 833 ms need? By which factor does the product rise at 0.1 mm?
6.  Your flow simulation costs 200 core-hours per beat, and its step is proportional to the spacing. You have 5,000 core-hours for one beat. How often can you halve the spacing?
7.  A pulse with a standard deviation of 10 cm runs 1 m along a vessel with cells of 2 cm, calculated by the explicit method of first order at a Courant number of 0.8. How much of its height remains?

**Diagnose**

8.  A simulation shows a smooth velocity, and the pressure jumps from node to node. What is wrong, and which two remedies are there?
9.  A colleague shortens only the time step, by a factor of ten, and a zigzag appears that was not there before. How is this possible?
10. The same model of a network, without any viscosity of the wall, reproduces the damping of a measured pulse perfectly. The program uses an implicit method of first order. What do you suspect, and how do you test it?

**Decide**

11. For a study of arrival times in the heart, there is money either for half the spacing or for a step ten times shorter. The present values are 0.25 mm and 0.02 ms, and the program is implicit. What do you choose?
12. A program calculates velocity and pressure in separate steps. (a) You need the wall shear stress between two walls, as in the channel of §3. Neither the error of the shortcut nor that of the time step may exceed 1% of the amplitude. How long may the step be, and how many steps does a beat of 833 ms need, if the old pressure is left out and if it is kept? (b) At an open end, the pressure is wrong by 4% with a step of 4 ms and again with 1 ms. A colleague proposes 0.1 ms. What do you answer?
13. A company writes: “Our program needs 320 core-hours for a beat, the competitor 26,880.” What do you ask?

**Research**

14. Design a test that compares two programs for blood flow fairly. What must be equal, and what do you report?

Answers

1.  The cell Péclet number falls only in proportion to the spacing. In the carotid artery, the spacing would have to shrink from 1 mm to 0.026 mm, and 5 cm of artery would need 136 million points. Halving the spacing already costs 16 times as much if the step is halved too. At the wall a fine mesh is needed and possible, because it is confined to a thin layer.
2.  The pressure takes the values that keep the volume constant. The velocity feels it only through the pushes on the nodes. If the pushes of a pattern cancel at every node, the equations cannot determine whether it is there.
3.  The front moves more slowly across the fibres and is thinner there, about 0.20 mm against 0.56 mm. At 0.5 mm, not a single cell lies within the rise of the voltage across the fibres. In our example the speed falls to 40% there, and to 84% along the fibres.
4.  500 mm/s × 0.5 mm ÷ (2 × 3.3 mm²/s) = 38. Yes, since the limit on a line is 1.
5.  200 mm³ ÷ 0.008 mm³ = 25,000 points. The step at 0.1 mm is 0.042 ms, and at 0.2 mm four times as long, 0.17 ms. This gives about 5,000 steps and a product of 125 million. At 0.1 mm there are 8 times as many points and 4 times as many steps, so the factor is 32. This counts only the limit for the spreading of the voltage. The currents through the membrane can require a shorter step on the coarse mesh. If they allow at most 0.05 ms, as assumed in §6, the coarse mesh needs about 16,700 steps, and the factor is only about 10.
6.  Once. The first halving costs 200 × 16 = 3,200 core-hours, the second would cost 51,200. This assumes that the solver needs the same number of rounds on the finer mesh. If the rounds increase by more than a factor of 1.56, even the first halving exceeds the 5,000 core-hours.
7.  1 + 0.02 × 0.2 × 1 ÷ 0.01 = 1.4, and 1 ÷ √1.4 = 0.85, so 85% remain.
8.  Velocity and pressure are described by functions that do not fit together. Either the velocity is described more finely, for example with Taylor–Hood elements, or a consistent additional term such as PSPG is used. The load on the wall should not be calculated from this pressure.
9.  In a common form of the method, the parameter of the added viscosity contains the time step. A shorter step makes it smaller, and the protection against the zigzag weakens. The remedy is to refine space and time together or to choose another definition of the parameter.
10. The method may have damped the pulse. In our example, the implicit method left 38% of the height at a Courant number of 5, without any physical damping. Halve cells and step together. If the damping becomes weaker, it came at least partly from the method, and the good agreement was an accident. What remains after one halving still contains an error of the method, so the cells and the step are halved again until the damping no longer changes.
11. Half the spacing. In the benchmark, the spacing had by far the larger influence, and in our example with lumping 0.25 mm makes the front a quarter too slow across the fibres. A single calculation with a shorter step is still a sensible check. The numbers of cells and the money must be compared too: half the spacing costs at least 8 times as much. If this is too much, an eikonal model is an alternative for arrival times.
12. 1.  If the old pressure is left out, the shortcut gives 1.4% at 1 ms, and its error is proportional to the step. For 1% the step may be about 0.7 ms, which means about 1,200 steps. The error of the step itself is then only about 0.3%. If the old pressure is kept, the shortcut stays below 1% even at 8 ms. Now the time step itself sets the limit: its error is 1.7% at 4 ms and proportional to the step, so the step may be about 2.3 ms long, which means about 360 steps. In this channel, keeping the old pressure saves about 70% of the steps. In another flow the numbers have to be measured again. (b) A shorter step does not help. An error that is equal at 4 and 1 ms does not come from the length of the step. In the channel of §3, it came from the viscous part of the prescribed force, which the correction of the pressure leaves out. This is the first suspicion here, and a finer mesh tests whether the spacing is the cause instead. If the suspicion is right, the correction must contain this part, or velocity and pressure must be solved together. Otherwise, read the pressure at some distance from the opening, where the error in our channel did shrink with the step.
13. Whether both calculate the same thing. These two numbers come from one study and one group of programs: the smaller is the electrical wave with the contraction, the larger the flow of the blood. One also asks for cells, steps, beats, hardware, and accuracy.
14. Equal are the shape, the conditions at the open ends, the fluid, the machine, and the quantity to be reported, for example the highest wall shear stress. Each program is run on three or more meshes with its own best step, so that its error can be estimated. A reference solution on a much finer mesh supplies the true value. Report the core-hours that each program needs to reach the same error, with the version, the parameters, and the number of cores. The meshes themselves need not be equal, because a program of higher order needs fewer cells.

## 10. Limits of the evidence

**In short.** The small examples of this lecture show how an error arises. They do not predict its size in another simulation. The best comparison of programs concerns the electrical wave, dates from 2011, and compares programs with each other. Most reported computing times come from the makers of the programs.

- **Our examples are small.** Ten elements on a line, a square box, a channel, and a single front were chosen because their exact or converged solution is known. They contain no turbulence, no curved vessel, and no realistic model of a heart cell.
- **The calculated cost is a rule.** It assumes equal work for each unknown and step, and a mesh with the same spacing everywhere. Real meshes are finer at the wall and coarser in the middle. The one microsecond per update in §6 is an assumption.
- **One benchmark.** The statement that the time steps in use are sufficient comes from one block of muscle with one model of the cell. It is not a guarantee for other models, and one other program showed a delay of 10% at the longest step.
- **Core-hours.** Cores of different types and years differ in speed. Some reports give only the number of cores and not their type. Programs for graphics processors cannot be expressed in this unit at all, and we have no source on their cost here.
- **Interests.** The runs of the aorta, the atrium, and the whole heart, the test with more processors, the method for the moving wall, and the method that follows the waves are reported by their own developers. LS-DYNA is a commercial program, and the report comes from its maker.
- **Only an abstract.** The comparison of six methods for the pulse in one dimension is known to us only from its abstract.

**To remember.** Take the questions and the ways of testing from this lecture, and measure the numbers again for your own problem.

Table of evidence

| Result                                                                | Source                                    | Kind of evidence                                                                             | Cases and check                                  |
|:----------------------------------------------------------------------|:------------------------------------------|:---------------------------------------------------------------------------------------------|:-------------------------------------------------|
| Zigzag, silent patterns, shortcut, front, pulse, rounds of the solver | ours                                      | small example programs                                                                       | exact or converged solutions                     |
| Spacing against time step, electrical wave                            | Niederer et al. 2011                      | comparison of programs, no measurement                                                       | 11 programs, 1 block, 3 programs refined further |
| The same block with LS-DYNA                                           | L’Eplattenier et al.                      | report of the maker                                                                          | 1 program, 5 methods                             |
| Pressure at short time steps                                          | John and Novo 2015                        | mathematical proof                                                                           | slow flow without transport                      |
| Error at openings                                                     | Griffith 2017                             | statement in a study of a heart valve                                                        | no test of its own on this point                 |
| Six methods for the pulse                                             | Boileau et al. 2015, abstract             | comparison of programs, also with theory, three-dimensional calculations, and silicone tubes | 6 test cases                                     |
| Method that follows the waves                                         | Acosta et al. 2014                        | own method against own second program                                                        | 1 and 5 vessels                                  |
| Network of silicone tubes                                             | Alastruey et al. 2011                     | model against a laboratory experiment                                                        | 37 vessels                                       |
| Mesh and wall shear stress                                            | Evju et al. 2017                          | simulation on several meshes                                                                 | 38 aneurysms, 5 on four meshes                   |
| Mesh, step, and cost behind a narrowing                               | Mancini et al. 2019                       | simulation on five meshes, with a free program                                               | 1 patient, rigid walls, fluid like water         |
| Moving against rigid wall                                             | Figueroa et al. 2006                      | cost of the authors’ own method                                                              | 1 healthy abdominal aorta                        |
| Core-hours, aorta and atrium                                          | Africa et al. 2023                        | report of the developers                                                                     | 1 run each                                       |
| Core-hours, whole heart                                               | Zingaro et al. 2023, Salvador et al. 2023 | reports of the developers                                                                    | 1 set-up each                                    |
| Core-hours, very detailed model                                       | Peirlinck et al. 2022                     | remark that cites earlier work                                                               | not checked                                      |

**To remember.** None of these rows compares a computed result with a patient. Most compare calculations with each other or with a known answer, and only the networks of silicone tubes were measured. What each kind of comparison can prove is the subject of Lecture 12 (§1).

## Further reading

- Niederer et al. (2011): the comparison of eleven programs, with a clear description of the test and its open points (Niederer et al. 2011).
- Tezduyar (1992): a detailed introduction to the methods with additional terms for transport and pressure (Tezduyar 1992).
- Griffith (2017): a heart valve in moving blood, with a readable discussion of what the separate steps cost (Griffith 2017).
- Mancini et al. (2019): how a mesh and a step were chosen for one narrowed artery, with the cost (Mancini et al. 2019).
- Kim and Tithof (2025): a review of the equations and methods for the pulse in one dimension (Kim and Tithof 2025).
- Brown et al. (2025): a review of models of the heart muscle, with a section on elements, meshes, and programs (Brown et al. 2025).
- The series on physics-informed networks asks in its Lecture 6 (§2) when a coarser mesh is the best rival of a learned model, and uses the same rule of cost.

## References

- Acosta et al. 2014. Numerical method of characteristics for one-dimensional blood flow. https://arxiv.org/abs/1411.5574
- Africa et al. 2023. lifex-cfd: an open-source computational fluid dynamics solver for cardiovascular applications. https://arxiv.org/abs/2304.12032
- Al-Jumaily et al. 2024. Computational Modeling Approach to Profile Hemodynamical Behavior in a Healthy Aorta. https://pmc.ncbi.nlm.nih.gov/articles/PMC11428636/
- Alastruey et al. 2011. Pulse wave propagation in a model human arterial network: Assessment of 1-D visco-elastic simulations against in vitro measurements. https://doi.org/10.1016/j.jbiomech.2011.05.041
- Bertaglia and Pareschi 2023. Multiscale constitutive framework of 1D blood flow modeling: Asymptotic limits and numerical methods. https://arxiv.org/abs/2302.09374
- Boileau et al. 2015 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/26100764?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/26100764?resultType=core&format=json
- Brown et al. 2025. Cardiac mechanics modeling: recent developments and current challenges. https://arxiv.org/abs/2509.07971
- Bucelli 2024. The lifex library version 2.0. https://arxiv.org/abs/2411.19624
- Coudière et al. 2017. Rush-Larsen time-stepping methods of high order for stiff problems in cardiac electrophysiology. https://arxiv.org/abs/1712.02260
- Dong 2015. A Convective-like Energy-Stable Open Boundary Condition for Simulations of Incompressible Flows. https://arxiv.org/abs/1506.01320
- Evju et al. 2017. Robustness of common hemodynamic indicators with respect to numerical resolution in 38 middle cerebral artery aneurysms. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0177566
- Figueroa et al. 2006. A coupled momentum method for modeling blood flow in three-dimensional deformable arteries. https://bloodflow.engin.umich.edu/wp-content/uploads/sites/165/2014/07/CMM-CMAME-2006.pdf
- Finsberg 2025. fenicsx-beat - An Open Source Simulation Framework for Cardiac Electrophysiology. https://joss.theoj.org/papers/10.21105/joss.08416.pdf
- Griffith 2017. Immersed boundary model of aortic heart valve dynamics with physiological driving and loading conditions. https://arxiv.org/abs/1703.09265
- Hirschvogel et al. 2024. Effective Block Preconditioners for Fluid Dynamics Coupled to Reduced Models of a Non-Local Nature. https://arxiv.org/abs/2408.13668
- John and Novo 2015. Analysis of the pressure stabilized Petrov-Galerkin method for the evolutionary Stokes equations avoiding time step restrictions. https://www.wias-berlin.de/people/john/ELECTRONIC_PAPERS/JN15.SINUM.pdf
- Kim and Tithof 2025. One-dimensional modeling of blood flow: A comprehensive yet concise review. https://arxiv.org/abs/2508.18484
- lifex website (read 2026-12). lifex. https://lifex.gitlab.io/
- Maas et al. 2012. FEBio: Finite Elements for Biomechanics. https://febio.org/site/uploads/maas_jbme_2012.pdf
- Mancini et al. 2019. High-Frequency Fluctuations in Post-stenotic Patient Specific Carotid Stenosis Fluid Dynamics: A Computational Fluid Dynamics Strategy Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC6527791/
- Niederer et al. 2011. Verification of cardiac tissue electrophysiology simulators using an N-version benchmark. https://doi.org/10.1098/rsta.2011.0139
- openCARP manual 7.0. openCARP User's Manual. https://opencarp.org/manual/opencarp-manual-v7.0.pdf
- openCARP website (read 2026-12). Cardiac Electrophysiology Simulator. https://opencarp.org/
- Peirlinck et al. 2022. How drugs modulate the performance of the human heart. http://biomechanics.stanford.edu/paper/CMECH22.pdf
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
