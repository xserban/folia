# Flow and transport of blood

Source: https://xserban.github.io/folia/background/posts/m5-blood-flow-transport/ · Version 0.3 (2026-12-12) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, §5, ¶3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.

*The introduction may be added in later versions.*

## Reader’s guide

| Lecture  | Sections       | Pointer                                        |
|----------|----------------|------------------------------------------------|
| pn1      | S4, S6         | mean velocity (S4), tube law (S6)              |
| pn2      | S4             | Painter et al.’s gains and lags                |
| pn3      | S5             |                                                |
| pn4      | S1, S3, S4, S7 | zero divergence (S1), Murray’s law (S4)        |
| pn5      | S6             | Windkessel                                     |
| fm1      | S3, S5, S7     | zero divergence (S7)                           |
| fm2      | S3-S5          | Poiseuille wall shear (S4), Péclet number (S5) |
| fm3      | S6             | Darcy flow                                     |
| t1       | S1-S6          | t1’s 60 µm tube (S2, S3)                       |
| t2       | S2-S4          | Couette flow (S2)                              |
| t3       | S5, S7         | automatic differentiation (S7)                 |
| t4       | S4, S6         | Windkessel models (S6)                         |
| t5       | S3, S5         | Stokes limit (S3)                              |
| t9       | S6             | porous clot                                    |
| t6       | S3, S4         | cycle indices (S4)                             |
| t7       | S1-S6          | scalar shear rate (S2)                         |
| t8       | S2             |                                                |
| cm1–cm5  | S1-S4, S6      | deeper treatment                               |
| cm7–cm10 | S3-S6          |                                                |

## S1. Continuum description of blood and incompressibility

**In short.** At the scale of an artery, blood is described by smooth fields of density and velocity, read either at fixed points (the Eulerian description) or along the paths of fluid parcels (the Lagrangian description), with the material derivative linking the two. For a fluid of constant density, conservation of mass reduces to zero divergence of the velocity: the volume entering any region equals the volume leaving it.

The running example of S1–S4 is the cardio series’ common carotid artery, diameter $D = 8$ mm, with an illustrative mean flow rate $Q = 6$ mL/s (our choice).

### Velocity field and the continuum scale

Blood is a suspension in which red cells 8–10 µm across fill 40–45% of the volume (Kucaba-Piętal). The carotid is 800 to 1,000 cell diameters wide (ours), so blood can be treated as a continuum: each point stands for a small fluid element holding many cells and carries its averaged properties (Kucaba-Piętal). Two fields describe it (Tong), the density $\rho(\mathbf x, t)$ and the velocity $\mathbf u(\mathbf x, t)$. The picture fails when cells and vessel have similar sizes (Vennemann and Westerweel), as in capillaries and in t1’s 60 µm tube, fewer than eight cells across (ours), where cell-scale models take over (t1, t2).

In steady Poiseuille flow (S4) the velocity points along the vessel’s axis, with unit vector $\mathbf e_x$, and depends only on the distance $r$ from it: $$
\mathbf u = u(r)\,\mathbf e_x, \qquad u(r) = 2U\Big(1 - \frac{r^2}{R^2}\Big), \qquad U = \frac{Q}{\pi R^2},
$$ with $R = D/2$ the radius and $U$ the mean velocity, so that $\int_0^R u\,2\pi r\,dr = Q$: in the carotid $U = 0.119$ m/s, and $2U = 0.239$ m/s on the axis (ours). A pathline is the path a parcel follows and a streamline a curve tangent to the velocity at one instant. In a steady flow, unchanging at every fixed point, the two coincide (Tong).

### Eulerian and Lagrangian descriptions and the material derivative

Fields such as $\mathbf u(\mathbf x, t)$, which give what a sensor fixed at $\mathbf x$ would measure, form the Eulerian description. The Lagrangian description follows each parcel, labelled by its position $\mathbf X$ at $t = 0$, along its pathline, $d\mathbf x/dt = \mathbf u(\mathbf x(t), t)$ (Tong). In the Poiseuille profile, a parcel on the axis crosses 10 cm in 0.42 s, one at $r = 0.9R$ in 2.2 s (ours). Quantities collected along a path, such as the stress a platelet accumulates (t7) or its exposure time, are Lagrangian.

The rate of change of a field $c(\mathbf x, t)$, a concentration for example, seen by a moving parcel follows from the chain rule (Tong): $$
\frac{\mathrm Dc}{\mathrm Dt} = \frac{d}{dt}\,c\big(\mathbf x(t), t\big) = \frac{\partial c}{\partial t} + \nabla c\cdot\frac{d\mathbf x}{dt} = \frac{\partial c}{\partial t} + \mathbf u\cdot\nabla c .
$$ This material derivative adds to the local rate $\partial c/\partial t$ the advective term $\mathbf u\cdot\nabla c$, the change from being carried to where $c$ differs. For the velocity, $\mathrm D\mathbf u/\mathrm Dt = \partial\mathbf u/\partial t + (\mathbf u\cdot\nabla)\mathbf u$ is the parcel’s acceleration, where $(\mathbf u\cdot\nabla)\mathbf u = (\nabla\mathbf u)\,\mathbf u$ and the velocity gradient $\nabla\mathbf u$ is the matrix of entries $\partial u_i/\partial x_j$. Parcels speed up through a steady narrowing, while in Poiseuille flow $(\mathbf u\cdot\nabla)\mathbf u = u\,(\partial u/\partial x)\,\mathbf e_x = \mathbf 0$ (ours).

### Conservation of mass and incompressibility

Mass is conserved locally (Tong): $$
\frac{\partial\rho}{\partial t} + \nabla\cdot(\rho\,\mathbf u) = 0 .
$$ Integrated over a fixed region $V$ with boundary $\partial V$ and outward unit normal $\mathbf n$, it becomes, by the divergence theorem (M1), $\frac{d}{dt}\int_V \rho\,dV = -\oint_{\partial V} \rho\,\mathbf u\cdot\mathbf n\,dS$: the mass inside changes only by the flux through $\partial V$ (Tong).

Blood is treated as incompressible, with constant density, an approximation Tong ties to speeds far below the speed of sound, about 1,500 m/s in water: the carotid’s centreline speed is $1.6\times10^{-4}$ of it (ours). The mass balance then reduces to $$
\nabla\cdot\mathbf u = 0, \qquad \oint_{\partial V} \mathbf u\cdot\mathbf n\,dS = 0 \ \text{ for every region } V,
$$ (Tong, the integral form ours): the volume entering a region per unit time equals the volume leaving it. Along a rigid, unbranched vessel, $Q$ is the same at every cross-section, so a narrowing to half the area doubles the mean velocity, from 0.119 to 0.239 m/s (ours, after Tong’s narrowing pipe). A distending wall stores volume, so in a pulsing artery $Q$ varies along the vessel (ours, S6).

For a solid, M6 S1 writes incompressibility as $J = \det\mathbf F = 1$. For a flow, $\mathbf F = \partial\mathbf x/\partial\mathbf X$ is the gradient of the map from a parcel’s label to its position at time $t$, so $J = 1$ at $t = 0$, and $\mathrm DJ/\mathrm Dt = J\,\nabla\cdot\mathbf u$, where $\nabla\cdot\mathbf u$ is the divergence of the velocity with respect to $\mathbf x$, M6’s $\operatorname{div}$. Zero divergence is the rate form of $J = 1$: a small parcel keeps its volume as it moves (ours).

**References for this section.**

- D. Tong, *Fluid Mechanics*, University of Cambridge lecture notes, chapters “Introduction” and “Inviscid Flows” (free copy on the author’s site, no licence stated, text read; published as *Lectures on Theoretical Physics*, vol. 4, Cambridge University Press, 2025). Text read for the continuum hypothesis and the density and velocity fields, the Eulerian and Lagrangian descriptions, steady flow, pathlines and streamlines, the material derivative, local conservation of mass in its differential and integral forms, incompressibility as zero divergence and its validity at speeds far below the speed of sound, and the narrowing pipe. Text read for the formulas.
- A. Kucaba-Piętal, *Blood as complex fluid, flow of suspensions*, pp. 9–30 in T. A. Kowalewski (ed.), *Blood Flow Modelling and Diagnostics*, ABIOMED Lecture Notes 6, IPPT PAN, Warsaw, 2005 (© IPPT; free copy on the editor’s site, text read). Text read for the size and volume fraction of red cells, blood as a continuum medium, and capillaries as vessels of red-cell size.
- P. Vennemann and J. Westerweel, *Full-field blood velocity measurement techniques*, pp. 91–108 in the same volume. Text read for the scale at which blood is treated as a continuous phase or as a two-phase flow.
- Ours: the cell counts across the carotid and across t1’s tube, the running velocities and crossing times, the acceleration of Poiseuille flow in velocity-gradient form, the speed ratio, the zero flux of a divergence-free field, the narrowing example with its condition on the wall and branches and the moving-wall consequence, and the rate form $\mathrm DJ/\mathrm Dt = J\,\nabla\cdot\mathbf u$; all checked by script.

## S2. Viscosity, stress and blood rheology

**In short.** Viscosity is the ratio of a fluid’s shear stress to its shear rate. In a Newtonian fluid it is constant, so the velocity gradient fixes the stress, including the wall shear stress. Blood’s viscosity falls as the shear rate rises, and a constant 3.5 mPa·s is accepted only where shear rates exceed about 100 s⁻¹.

The running examples are S1’s carotid (diameter 8 mm, mean flow 6 mL/s, density 1060 kg/m³, viscosity 3.5 mPa·s) and t1’s 60 µm tube carrying 1.3 µL/min.

### Shear rate, shear stress and viscosity

Take fluid between two parallel plates a gap $H$ apart, the lower fixed and the upper moving at speed $u_w$ along $x$. The fluid sticks to each plate (no slip, S3), and without a pressure gradient the velocity rises linearly with the distance $y$ from the fixed plate, $u(y) = u_w y/H$: Couette flow (Tong). A plate moving at 1 m/s across a 1 mm gap shears blood at 1,000 s⁻¹, and the blood resists with 3.5 Pa (ours).

The shear rate $\dot\gamma = du/dy$, in s⁻¹, is here $u_w/H$ everywhere. The force per unit area that keeps the plate moving is the shear stress $\tau$, and for a Newtonian fluid $$
\tau = \mu\dot\gamma ,
$$ with $\mu$ the dynamic viscosity in Pa·s, where 1 mPa·s is 1 cP (Tong and Kucaba-Piętal). S4 derives the wall shear rate of steady tube flow, $\dot\gamma_w = 4Q/(\pi R^3)$: 119 s⁻¹ in the carotid and 1,022 s⁻¹ in the tube, so $\tau_w = \mu\dot\gamma_w$ is 0.418 Pa and 3.58 Pa (ours).

### The stress of a Newtonian fluid and the wall shear stress

In three dimensions the force per unit area on a surface with unit normal $\mathbf n$ is the traction $\boldsymbol\sigma\mathbf n$, with $\boldsymbol\sigma$ the symmetric Cauchy stress (Tong; M6 S2). A fluid at rest carries only pressure, $\boldsymbol\sigma = -p\mathbf I$. A Newtonian fluid adds a part linear in the velocity gradient. For an isotropic, incompressible fluid (Tong, and Szumbarski and Mizerski) $$
\boldsymbol\sigma = -p\,\mathbf I + 2\mu\,\dot{\boldsymbol\varepsilon}(\mathbf u), \qquad \dot{\boldsymbol\varepsilon}(\mathbf u) = \tfrac12\big(\nabla\mathbf u + \nabla\mathbf u^{\top}\big).
$$ Here $\nabla\mathbf u$ has entries $\partial u_i/\partial x_j$, and the strain-rate tensor $\dot{\boldsymbol\varepsilon}$ is M6 S1’s small-strain tensor with velocity in place of displacement. Isotropy and the symmetry of $\boldsymbol\sigma$ exclude the skew part of $\nabla\mathbf u$, a local rotation (Tong), so fluid turning as a rigid body carries no viscous stress (ours). For Couette flow $\dot\varepsilon_{xy} = \dot\gamma/2$ and the shear stress $\sigma_{xy} = \mu\dot\gamma$ (ours).

With $\mathbf n$ the outward unit normal of the fluid (S1), $-\boldsymbol\sigma\mathbf n$ is the force per unit area the fluid exerts on a wall, and its tangential part the wall shear stress vector $\boldsymbol\tau_w$, of magnitude $\tau_w$. At a stationary no-slip wall the derivatives of $\mathbf u$ along the wall vanish, and with $\nabla\cdot\mathbf u = 0$ the normal part is exactly $p$ and $$
\boldsymbol\tau_w = \mu\,\frac{\partial\mathbf u_t}{\partial y},
$$ the derivative of the tangential velocity with the distance $y$ from the wall (ours). In Poiseuille flow $\tau_w = 4\mu Q/(\pi R^3)$ (ours).

In a three-dimensional flow the scalar shear rate is $\dot\gamma = \sqrt{2\,\dot{\boldsymbol\varepsilon}:\dot{\boldsymbol\varepsilon}}$, with $\dot{\boldsymbol\varepsilon}:\dot{\boldsymbol\varepsilon}$ the sum of squared entries (Szumbarski and Mizerski). It reduces to $|du/dy|$ in a shear flow of any orientation (ours).

### Blood as a suspension: haematocrit and shear thinning

Red cells, carried with white cells and platelets in plasma, dominate blood’s flow behaviour (Nader et al.). Plasma is Newtonian, about 1.2 mPa·s (Nader et al. and Kucaba-Piętal). The volume fraction of red cells, the haematocrit, averages about 46% in men and 42% in women (Kucaba-Piętal). Blood viscosity rises with the haematocrit, far more at low than at high shear rates, and with the plasma viscosity (Nader et al.).

Blood is shear thinning: its viscosity falls as the shear rate rises, from 60 mPa·s at 0.1 s⁻¹ to 5 or 6 mPa·s at 200 s⁻¹ (Nader et al.). At low shear rates red cells stack into reversible aggregates, rouleaux, which break up as the shear rate grows (Nader et al. and Kucaba-Piętal), and at higher rates the cells deform and align with the flow (Nader et al.). In steady flow they migrate towards the axis and leave a plasma-rich layer at the wall (Vijayaratnam et al.), which lowers blood’s apparent viscosity and, at fixed flow, the wall shear stress (Nader et al.). Blood’s viscoelasticity is not treated here (Nader et al.; M6 S5).

### Non-Newtonian laws and when a constant viscosity is enough

A generalised Newtonian model keeps $\boldsymbol\sigma = -p\mathbf I + 2\mu(\dot\gamma)\,\dot{\boldsymbol\varepsilon}$, with the apparent viscosity $\mu = \tau/\dot\gamma$ a function of the scalar shear rate (Szumbarski and Mizerski). Three laws recur: $$
\tau = m_p\dot\gamma^{\,n_p}, \qquad \sqrt{\tau} = \sqrt{\tau_y} + \sqrt{\mu_{\mathrm{Cas}}\dot\gamma}\ \ (\tau \ge \tau_y), \qquad \mu(\dot\gamma) = \mu_\infty + (\mu_0 - \mu_\infty)\big[1 + (\lambda_C\dot\gamma)^2\big]^{(n_C - 1)/2} .
$$ The power law (left) thins for $n_p < 1$, but its viscosity is unbounded at low shear and vanishes at high shear, so simulations cap it (Kucaba-Piętal and Vijayaratnam et al.). The Casson model (centre) has a yield stress $\tau_y$, about 5 mPa for blood, below which it does not flow (Kucaba-Piętal). The Carreau model (right) runs from $\mu_0$ at rest to $\mu_\infty$. With Vijayaratnam et al.’s $\mu_0 = 0.056$ Pa·s, $\mu_\infty = 3.45$ mPa·s, $\lambda_C = 3.313$ s, and $n_C = 0.3568$ it gives 27.1 mPa·s at 1 s⁻¹, 8.98 at 10 s⁻¹, 4.57 at the carotid’s 119 s⁻¹, and 3.74 at 1,000 s⁻¹ (ours).

A Newtonian model is acceptable only where shear rates exceed 100 s⁻¹ (Vijayaratnam et al.). In the carotid the shear rate falls linearly from 119 s⁻¹ at the wall to zero on the axis (S4) and is below 100 s⁻¹ over 70% of the cross-section (ours). A Carreau fluid carrying the same flow has $\tau_w = 0.571$ Pa, 37% above 0.418 Pa (ours). The rule fails where shear stays low, in recirculation behind a stent strut (Vijayaratnam et al.) or in low-shear cavities such as t6’s left atrial appendage and aneurysm sacs. Where such regions persist, Szumbarski and Mizerski advise a generalised Newtonian model.

**References for this section.**

- D. Tong, *Fluid Mechanics*, University of Cambridge lecture notes, chapter “The Navier-Stokes Equation” (free copy on the author’s site, no licence stated, text read; published as *Lectures on Theoretical Physics*, vol. 4, Cambridge University Press, 2025). Text read for the stress tensor and traction, its symmetry, the Newtonian stress with the rate-of-strain tensor, isotropy as the reason the viscous stress is symmetric, the bulk viscosity, the dynamic viscosity, and Couette flow with its stress. Text read for the formulas.
- E. Nader, S. Skinner, M. Romana, R. Fort, N. Lemonne, N. Guillot, A. Gauthier, S. Antoine-Jonville, C. Renoux, M.-D. Hardy-Dessources, E. Stauffer, P. Joly, Y. Bertrand, and P. Connes, *Blood rheology: key parameters, impact on blood flow, role in sickle cell disease and effects of exercise*, Front. Physiol. 10 (2019) 1329, doi:10.3389/fphys.2019.01329 (CC BY). Text read for the composition of blood, shear thinning with its measured range, haematocrit and plasma viscosity, red-cell deformability and aggregation, and the cell-free layer with its effect on apparent viscosity and wall shear stress.
- A. Kucaba-Piętal, *Blood as complex fluid, flow of suspensions*, pp. 9–30 in T. A. Kowalewski (ed.), *Blood Flow Modelling and Diagnostics*, ABIOMED Lecture Notes 6, IPPT PAN, Warsaw, 2005 (© IPPT; free copy on the editor’s site, text read). Text read for plasma viscosity, the haematocrit and its normal values, rouleaux, the yield stress of blood, Newton’s law of viscosity, and the power law and Casson models. Text read for the formulas.
- J. Szumbarski and J. K. Mizerski, *Mathematical and numerical modelling of cardiovascular flows*, pp. 361–402 in the same volume. Text read for the deformation-rate tensor, the Newtonian and generalised Newtonian stress, the scalar shear rate, the Carreau law with the parameters used here, and the advice on regions of low shear. Text read for the formulas.
- P. R. S. Vijayaratnam, C. C. O’Brien, J. A. Reizes, T. J. Barber, and E. R. Edelman, *The impact of blood rheology on drug transport in stented arteries: steady simulations*, PLoS ONE 10 (2015) e0128178, doi:10.1371/journal.pone.0128178 (CC BY). Text read for the 100 s⁻¹ rule, the table of rheological laws with the Carreau parameters, the limits of the power law, and the plasma-rich layer near walls.
- Ours: the Couette numbers and the wall shear rates and stresses of the running examples, the absence of viscous stress under rigid rotation, the stress of Couette flow from the tensor formula, the wall shear stress as the viscosity times the derivative of the tangential velocity with the distance from a stationary wall, the Poiseuille traction, the scalar shear rate of a shear flow, the Carreau values, the share of the carotid’s cross-section below 100 s⁻¹, and the wall shear stress of a Carreau fluid at the same flow; all checked by script.

## S3. Navier-Stokes equations, boundary conditions and dimensionless numbers

**In short.** The Navier–Stokes equations state Newton’s second law for every small parcel of an incompressible fluid, with pressure and viscous friction as the forces, and require zero divergence of the velocity, which fixes the pressure without an equation of its own. With conditions at walls, inlets, and outlets they define the flow, and the Reynolds, Womersley, and Strouhal numbers say which terms matter: all of them in the running example’s carotid, almost only pressure and friction in t1’s 60 µm tube.

### The incompressible Navier-Stokes equations and the pressure

S1 wrote the mass balance of an incompressible fluid as $\nabla\cdot\mathbf u = 0$, and S2 the stress of a Newtonian fluid as $\boldsymbol\sigma = -p\,\mathbf I + 2\mu\,\dot{\boldsymbol\varepsilon}(\mathbf u)$. Newton’s second law for a small parcel of density $\rho$ that moves with the flow is $\rho\,\mathrm D\mathbf u/\mathrm Dt = \nabla\cdot\boldsymbol\sigma + \mathbf b$, with $\nabla\cdot\boldsymbol\sigma$ taken row by row, $\mathrm D/\mathrm Dt$ S1’s material derivative, and $\mathbf b$ a body force per unit volume, such as gravity (Tong). For constant $\mu$ the viscous part gives $\nabla\cdot(2\mu\dot{\boldsymbol\varepsilon}) = \mu\Delta\mathbf u + \mu\nabla(\nabla\cdot\mathbf u)$, and the last term vanishes (ours). The result is the incompressible Navier–Stokes equations (Tong and Bhatia et al.) $$
\rho\Big(\frac{\partial\mathbf u}{\partial t} + (\mathbf u\cdot\nabla)\mathbf u\Big) = -\nabla p + \mu\Delta\mathbf u + \mathbf b, \qquad \nabla\cdot\mathbf u = 0 .
$$ On the left are the unsteady and the convective inertia, on the right the pressure force, viscous friction, and the body force. M1’s Appendix A divides by $\rho$, so that its $p$ stands for $p/\rho$, and writes $\varepsilon$ for the kinematic viscosity $\nu = \mu/\rho$ and $\tau$ for time.

The four equations have four unknowns, the three velocity components and $p$ (Tong), but no time derivative of $p$ appears. Taking the divergence of the momentum equation and using $\nabla\cdot\mathbf u = 0$ gives, at each instant, a Poisson equation (ours) $$
\Delta p = -\rho\,\nabla\cdot\big((\mathbf u\cdot\nabla)\mathbf u\big) + \nabla\cdot\mathbf b .
$$ With a boundary condition from the momentum equation at the wall (standard background, not read), the pressure is whatever the velocity field needs to stay divergence-free: it is the Lagrange multiplier of the constraint, as the discrete pressure is in M2 S3’s saddle-point system. When the velocity is given on the whole boundary, or the box is periodic, $p$ enters only through $\nabla p$, so adding a constant to $p$ changes nothing, and a solver or a network must fix this pressure gauge, for example $p = 0$ at one point or a zero mean. A pressure or traction outlet fixes the constant itself (ours). M1’s Taylor–Green vortex, an exact two-dimensional solution, satisfies both equations (ours).

### Boundary conditions at walls, inlets and outlets

The viscous term is second order in space, so on each part of the boundary, direction by direction, either the velocity or the force on the fluid is given, and the pressure enters only through that force (ours). At a wall the no-slip condition holds: the fluid touching the wall moves with it, along the wall as well as across, so $\mathbf u = \mathbf 0$ at a fixed wall. It is an added condition, not a consequence of the equations, and most experiments confirm it (Tong). An inlet gets a velocity profile, a parabola (S4) or a measured one. At an outlet the usual choices are a prescribed pressure or a traction-free condition, $\boldsymbol\sigma\mathbf n = \mathbf 0$ with $\mathbf n$ the outward unit normal, as pn4 writes it (standard background, not read).

Neither describes the vessels downstream. A 3D CFD model ends where its branches are cut off, and its outlet boundary conditions often come from coupled 0D or 1D models such as S6’s Windkessel (Shi et al.). These return a flow rate or a pressure, not a velocity profile, and Shi et al. name a Womersley profile (S4) as one way to supply it.

### Reynolds, Womersley and Strouhal numbers

The carotid of the running example has diameter $D = 8$ mm, mean velocity $U = 0.119$ m/s, $\nu = 3.30 \times 10^{-6}$ m²/s, and a heart rate $f_{\mathrm{H}} = 1.2$ Hz, so $\omega = 2\pi f_{\mathrm{H}} = 7.54$ s⁻¹. Measuring length in units of $D$, velocity in $U$, time in $1/\omega$, and pressure in $\rho U^2$ turns the momentum equation without body force into (ours, as cm1) $$
\mathrm{St}\,\frac{\partial\mathbf u}{\partial t} + (\mathbf u\cdot\nabla)\mathbf u = -\nabla p + \frac{1}{\mathrm{Re}}\,\Delta\mathbf u, \qquad
\mathrm{Re} = \frac{UD}{\nu}, \quad \mathrm{St} = \frac{\omega D}{U}, \quad \mathrm{Wo} = R\sqrt{\frac{\omega}{\nu}} = \frac{R}{\delta},
$$ in scaled symbols. The Reynolds number compares convective inertia with viscous friction, the Strouhal number unsteady with convective inertia (Tong), and the Womersley number the radius $R = D/2$ with $\delta = \sqrt{\nu/\omega}$, the distance over which viscosity carries momentum in a time $1/\omega$. Since $\mathrm{Wo}^2 = \mathrm{St}\,\mathrm{Re}/4$, only two of the three are independent (ours, and Williamson et al., who define Re and Wo in the same way).

For the carotid, Re = 289, $\delta = 0.66$ mm, Wo = 6.04, and St = 0.505 (ours, cm1 prints Wo = 6.0). For t1’s tube, $D = 60$ µm and $U = 7.66$ mm/s give Re = 0.139 and Wo = 0.045 (ours, t1 prints Re = 0.14).

### Stokes and Euler limits, separation and transition

When Re and $\mathrm{St}\,\mathrm{Re} = 4\mathrm{Wo}^2$ are both small, inertia is negligible beside friction and, with pressure measured in $\mu U/D$ in place of $\rho U^2$, the equations reduce to the Stokes equations $\nabla p = \mu\Delta\mathbf u + \mathbf b$, $\nabla\cdot\mathbf u = 0$, with no-slip at walls. Stokes flows have no time derivative and follow the forcing at every instant (Tong). t1’s tube, with Re = 0.139 and $4\mathrm{Wo}^2 = 0.008$, is in this regime (ours).

When Re is large, dropping the viscous term leaves the Euler equations. They are first order in space and admit only $\mathbf u\cdot\mathbf n = 0$ at a wall, so no-slip cannot be imposed on them (Tong). Viscosity then still acts in a thin boundary layer along the wall (Tong). The carotid, with Re = 289 and Wo = 6.04, is near neither limit.

Flow can leave a wall and recirculate at modest Re, past a circular cylinder already at Re of about 10 (Tong). Behind a narrowing, separation sets in well below the Reynolds number at which steady flow in a long straight pipe turns from smooth, laminar layers to turbulence, about 2,000 (standard background, not read).

### Divergence-free fields: Helmholtz-Hodge decomposition and Leray projection

A smooth vector field $\mathbf v$ on a bounded domain with a smooth boundary can be written as $\mathbf v = \nabla\phi_{\mathrm{H}} + \mathbf w$, with $\nabla\cdot\mathbf w = 0$ and $\mathbf w$ tangential to the boundary: the Helmholtz–Hodge decomposition (Bhatia et al.). This condition makes the parts unique and orthogonal, and other conditions give other parts (Bhatia et al.). The map $\mathbb P: \mathbf v \mapsto \mathbf w$ is the Leray projection (name standard background, not read). It removes every gradient, $\mathbb P\nabla\phi_{\mathrm{H}} = \mathbf 0$, and leaves unchanged a divergence-free field that is tangential to the boundary (ours). Projection methods for the Navier–Stokes equations advance the momentum equation without the constraint, then project the result (Bhatia et al.).

On a periodic box, $\mathbf v = \sum_{\boldsymbol\xi}\hat{\mathbf v}_{\boldsymbol\xi}e^{\mathrm i\boldsymbol\xi\cdot\mathbf x}$ and $\nabla$ acts on each term as multiplication by $\mathrm i\boldsymbol\xi$ (M3 S1 in one variable). For $\boldsymbol\xi \neq \mathbf 0$ the projection keeps the part of $\hat{\mathbf v}_{\boldsymbol\xi}$ orthogonal to $\boldsymbol\xi$, $\hat{\mathbf w}_{\boldsymbol\xi} = \hat{\mathbf v}_{\boldsymbol\xi} - \boldsymbol\xi(\boldsymbol\xi\cdot\hat{\mathbf v}_{\boldsymbol\xi})/|\boldsymbol\xi|^2$, and the mean ($\boldsymbol\xi = \mathbf 0$) stays, so every divergence-free field is unchanged (ours, Fourier route as Bhatia et al.). In a vessel it sets the normal velocity to zero on the whole boundary, inlet and outlet included, which removes the through-flow, and does not give no-slip (ours).

**References for this section.**

- D. Tong, *Fluid Mechanics*, University of Cambridge lecture notes, chapters “Introduction”, “Inviscid Flows”, and “The Navier-Stokes Equation” (free copy on the author’s site, no licence stated, text read; published as *Lectures on Theoretical Physics*, vol. 4, Cambridge University Press, 2025). Text read for the Navier–Stokes equation and the kinematic viscosity, the count of equations and unknowns, the no-slip condition at fixed and moving walls and why it is added, the meanings of the Reynolds and Strouhal numbers, the Stokes equations and their lack of a time derivative, the Euler limit and the boundary layer, and the separation of flow past a cylinder at low Reynolds number. Text read for the formulas.
- P. N. Williamson, P. D. Docherty, M. Jermy, and B. M. Steven, *Literature survey for in-vivo Reynolds and Womersley numbers of various arteries and implications for compliant in-vitro modelling*, Cardiovascular Engineering and Technology 15 (2024) 418–430, doi:10.1007/s13239-024-00723-4 (CC BY). Text read for the definitions of the Reynolds and Womersley numbers through the flow rate, the diameter, and the heart rate, and for the Strouhal number as a function of the other two.
- H. Bhatia, G. Norgard, V. Pascucci, and P.-T. Bremer, *The Helmholtz–Hodge decomposition: a survey*, IEEE Transactions on Visualization and Computer Graphics 19 (2013) 1386–1404 (author copy, no open licence stated, text read). Text read for the decomposition on a domain with a smooth boundary and the role of its boundary conditions, projection methods for the incompressible Navier–Stokes equations, and the Fourier-domain computation on periodic domains.
- Y. Shi, P. Lawford, and R. Hose, *Review of zero-D and 1-D models of blood flow in the cardiovascular system*, BioMedical Engineering OnLine 10 (2011) 33, doi:10.1186/1475-925X-10-33 (CC BY). Text read for 3D models whose boundary conditions come from coupled 0D and 1D models, the Windkessel as an outlet, and the missing velocity profile at such a coupling.
- Standard background, not read for this lecture: the boundary condition of the pressure Poisson equation, the traction-free and prescribed-pressure outlet conditions, the Reynolds number of transition in a straight pipe (about 2,000) and separation behind a narrowing below it, and the name Leray projection.
- Ours: the divergence of the viscous stress, the pressure Poisson equation, the count of boundary conditions direction by direction, the conditions under which the pressure constant is free, the Taylor–Green check, the scaled equation, the viscous pressure scale of the Stokes limit and the identity between Re, Wo, and St, the numbers of the carotid and the tube, the two conditions of the Stokes limit, the Fourier form of the projection with its checks, and the projection on a bounded domain (tangential fields kept, the through-flow removed); all checked by script.

## S4. Poiseuille and Womersley flow and wall shear stress

**In short.** In a long straight tube a steady pressure gradient drives a parabolic velocity profile, and the friction of the blood on the wall, the wall shear stress, follows from the pressure gradient and the radius alone. A pulsating gradient flattens the profile and delays the flow, so in a rigid-tube model of the carotid the oscillating part of the wall shear at the heart rate is 1.8 times what the steady formula predicts from the flow, and indices computed over a beat (TAWSS, OSI, ECAP, and RRT) summarise how its size and direction vary.

The running example is the carotid artery of S1–S3: radius $R = 4$ mm, mean flow $Q = 6$ mL/s (our illustrative choice), and $\mathrm{Wo} = 6.04$.

### Planar and tube Poiseuille flow

Far enough from an inlet, the velocity profile in a straight vessel stops changing along the axis: the flow is fully developed (van de Vosse). The velocity then points along the axis $x$ and varies only across the section, so $\nabla\cdot\mathbf u$ and the inertial term $(\mathbf u\cdot\nabla)\mathbf u$ vanish, and a steady flow balances the pressure gradient $G = -\partial p/\partial x$, constant along the vessel, against viscous friction (ours, from S3).

Between parallel plates at $y = 0, H$ the balance reads $\mu u'' = -G$ with $u(0) = u(H) = 0$, and in a tube of radius $R$, where the Laplacian of $u(r)$ is $(1/r)(ru')'$, it reads $(\mu/r)(r u')' = -G$ with $u(R) = 0$ and $u$ finite on the axis. The solutions are planar and tube Poiseuille flow (Tong, and Painter et al. for the tube): $$
u(y) = \frac{G}{2\mu}\,y\,(H - y), \quad q = \frac{GH^3}{12\mu}, \qquad\qquad u(r) = \frac{G}{4\mu}\,(R^2 - r^2), \quad Q = \frac{\pi G R^4}{8\mu},
$$ with $q$ the flow per unit depth between the plates (ours). The mean velocity is two thirds of the centreline value between plates and half of it in the tube (ours). At a fixed $q$ the gradient grows as $H^{-3}$ (ours).

### Wall shear rate and the lubrication approximation

The wall shear stress $\tau_w$ is the tangential force per unit area of the blood on the wall (S2). A force balance on a cylinder of blood of radius $R$ and length $L$ gives it without the profile: the pressure difference $GL$ acting on the end area $\pi R^2$ is balanced by $\tau_w$ acting on the side $2\pi RL$, so $\tau_w = GR/2$ (ours, and Painter et al. from the profile). This holds for any viscosity law in steady fully developed flow. Only the next step needs the Newtonian parabola: the wall shear rate is $$
\dot\gamma_w = |u'(R)| = \frac{4Q}{\pi R^3} = \frac{4U}{R}, \qquad \tau_w = \mu\,\dot\gamma_w ,
$$ with $U = Q/(\pi R^2)$ the mean velocity (ours). For the carotid, $U = 0.119$ m/s, the centreline velocity is $0.239$ m/s, $\dot\gamma_w = 119\ \mathrm{s}^{-1}$, $\tau_w = 0.418$ Pa, and $G = 209$ Pa/m, a pressure drop of 21 Pa over 10 cm (ours).

These values assume a developed profile. Van de Vosse puts the entrance length, over which the profile develops, at $0.056\,\mathrm{Re}$ diameters, 13 cm for our carotid (ours), and concludes that carotid flow never becomes fully developed (cm4 treats entrance flow).

At a fixed $Q$, $\dot\gamma_w \propto R^{-3}$, so halving the radius multiplies the wall shear rate by eight (ours). The lubrication approximation applies the tube or channel relation at each cross-section of a slowly narrowing vessel, valid when the wall slope and its product with Re are small (standard background, not read). Re is below 0.3 at t1’s four stenoses (§2), but at the carotid’s 289 the approximation holds only for very gentle narrowings (ours). The same law underlies Murray’s law: if every vessel keeps the same $\tau_w$ and viscosity, then $Q \propto R^3$, and conservation of flow at a branch gives $R_0^3 = R_1^3 + R_2^3$ for a parent and two daughters (ours). Painter et al. give this argument and Murray’s energy argument, and pn4 treats the law’s range.

### Pulsatile flow and the Womersley solution

The pressure gradient of a heartbeat repeats with angular frequency $\omega = 2\pi \times 1.2$ Hz, so it can be written as a Fourier series $G(t) = G_0 + \sum_{k\ge 1}\mathrm{Re}\big(\hat G_k e^{\mathrm i k\omega t}\big)$ with complex amplitudes $\hat G_k$, twice M3 S1’s coefficients of $e^{\mathrm i k\omega t}$. The fully developed flow obeys $\rho\,\partial u/\partial t = G(t) + (\mu/r)\,\partial_r(r\,\partial_r u)$, which is linear, so each harmonic is solved alone and the solutions are added (van de Vosse). The constant term gives Poiseuille flow. For one harmonic, $u = \mathrm{Re}\big(\hat u(r)\,e^{\mathrm i\omega t}\big)$, the time derivative becomes a factor $\mathrm i\omega$, and the amplitude obeys $$
\mathrm i\omega\rho\,\hat u = \hat G + \frac{\mu}{r}\,(r\hat u')', \qquad \hat u(R) = 0 .
$$ Its solution that is finite on the axis is Womersley flow (Painter et al., van de Vosse) $$
\hat u(r) = \frac{\hat G}{\mathrm i\omega\rho}\left[1 - \frac{J_0(\Lambda r/R)}{J_0(\Lambda)}\right], \qquad \Lambda = \mathrm i^{3/2}\,\mathrm{Wo},
$$ with $J_0$ the Bessel function of order zero and $\mathrm{Wo} = R\sqrt{\omega/\nu}$ the Womersley number of S3. For harmonic $k$, $\omega$ becomes $k\omega$ and $\mathrm{Wo}$ becomes $\mathrm{Wo}\sqrt k$ (ours). The solution assumes a rigid, straight tube, a Newtonian fluid, and no pressure waves (cm3).

Two limits explain the shape (van de Vosse). For $\mathrm{Wo} \ll 1$ viscosity dominates, and the profile is the Poiseuille parabola of the instantaneous gradient, in phase with it. For $\mathrm{Wo} \gg 1$ inertia dominates: the core moves as a plug a quarter cycle behind the gradient, and viscosity acts only in a wall layer of thickness of order $\delta = \sqrt{\nu/\omega}$, which is 0.66 mm in the carotid (S3).

Integrating the profile gives the flow rate of a harmonic, and differentiating it at the wall gives its wall shear stress. Each is compared with a steady reference: the flow with the Poiseuille flow of the same gradient amplitude, and the wall shear with the quasi-steady value $4\mu\hat Q/(\pi R^3)$ of the same flow amplitude (van de Vosse’s formulas, ratios ours): $$
\frac{\hat Q}{\pi\hat G R^4/(8\mu)} = \frac{8}{\mathrm i\,\mathrm{Wo}^2}\,\big[1 - F_{10}\big], \qquad \frac{\hat\tau_w}{4\mu\hat Q/(\pi R^3)} = \frac{\mathrm i\,\mathrm{Wo}^2}{8}\,\frac{F_{10}}{1 - F_{10}}, \qquad F_{10} = \frac{2J_1(\Lambda)}{\Lambda J_0(\Lambda)} .
$$ The modulus of the first ratio is the gain of the flow and minus its argument the phase lag. The modulus of the second says how far the quasi-steady formula misjudges the oscillating wall shear (ours).

| Wo                | Flow gain | Lag    | Wall shear / quasi-steady |
|-------------------|-----------|--------|---------------------------|
| 1                 | 0.9856    | 9.45°  | 1.002                     |
| 2                 | 0.8249    | 33.26° | 1.027                     |
| 3                 | 0.5484    | 54.30° | 1.122                     |
| 6.04 (carotid)    | 0.173     | 74.9°  | 1.80                      |
| 24.2 (aorta, cm1) | 0.0129    | 86.5°  | 6.32                      |

The first three rows reproduce Painter et al.’s gains and lags, which pn2 uses (ours). At the carotid’s heart rate the oscillating flow is 17% of what the same gradient would drive in steady flow, and its wall shear is 1.80 times the quasi-steady estimate (2.42 at the second harmonic). The cause is the wall layer: the velocity falls from its core value to zero across about $\delta$ rather than across $R$, so for large Wo the ratio grows like $\mathrm{Wo}/4$ (ours). The formula $4\mu Q/(\pi R^3)$ is exact for the mean flow but underestimates the pulsatile part in large arteries.

### Wall shear stress on a vessel wall and its cycle indices

On a curved wall $\boldsymbol\tau_w$ is a vector, the tangential part of the traction (S2). At a stationary wall without slip the velocity vanishes along the wall, and with $\nabla\cdot\mathbf u = 0$ the viscous traction is already tangential: $\boldsymbol\tau_w = \mu\,\partial\mathbf u/\partial y$, with $y$ the distance from the wall into the blood, along $-\mathbf n$ (S2). S7 treats its prediction (fm2, t4).

Over a beat of period $T$ four indices summarise $\boldsymbol\tau_w(t)$ at a wall point (standard background, not read; t6 states and cites them): $$
\mathrm{TAWSS} = \frac1T\int_0^T\lvert\boldsymbol\tau_w\rvert\,dt, \quad \mathrm{OSI} = \frac12\Big(1 - \frac{\lvert\bar{\boldsymbol\tau}_w\rvert}{\mathrm{TAWSS}}\Big), \quad \mathrm{ECAP} = \frac{\mathrm{OSI}}{\mathrm{TAWSS}}, \quad \mathrm{RRT} = \frac{1}{(1 - 2\,\mathrm{OSI})\,\mathrm{TAWSS}} = \frac{1}{\lvert\bar{\boldsymbol\tau}_w\rvert},
$$ with $\bar{\boldsymbol\tau}_w = \frac1T\int_0^T\boldsymbol\tau_w\,dt$ the mean vector (last equality ours). TAWSS is the mean magnitude, OSI runs from 0 (one direction throughout) to 0.5 (zero mean vector), ECAP is large where the wall shear is weak and reverses, and RRT is large where the mean pull is weak.

For the carotid, suppose the flow oscillates about its mean in one harmonic with an amplitude equal to the mean (our illustrative choice). The quasi-steady formula then gives a wall shear between 0 and 0.836 Pa that never reverses, so OSI = 0. With the Womersley factor the oscillating part is 0.752 Pa, the wall shear reverses for 31% of the beat, TAWSS is 0.55 Pa, and OSI is 0.12 (ours).

**References for this section.**

- P. R. Painter, P. Edén, and H.-U. Bengtsson, *Pulsatile blood flow, shear force, energy dissipation and Murray’s Law*, Theor. Biol. Med. Model. 3 (2006) 31, doi:10.1186/1742-4682-3-31 (CC BY). Text read for the steady profile, flow rate, and wall shear force in a rigid tube, the harmonic equation, the Womersley profile with the Bessel function of order zero and the flow and wall shear of an oscillating gradient, the table of the Bessel moduli, flow gain, and phase lag, and Murray’s law with its energy and wall-shear derivations.
- F. van de Vosse, *Pressure and flow in the cardiovascular system*, pp. 31–90 in T. A. Kowalewski (ed.), *Blood Flow Modelling and Diagnostics*, ABIOMED Lecture Notes 6, IPPT PAN, Warsaw, 2005 (© IPPT; free copy on the editor’s site, text read). Text read for fully developed flow, superposition of harmonics, the small and large Womersley number limits, the Womersley profile and function, the wall shear stress and flow rate of a harmonic, the entrance length with its carotid example, and the thickness of the oscillating boundary layer. Text read for the formulas.
- D. Tong, *Fluid Mechanics*, University of Cambridge lecture notes, chapter “The Navier-Stokes Equation” (free copy on the author’s site, no licence stated, text read; published as *Lectures on Theoretical Physics*, vol. 4, Cambridge University Press, 2025). Text read for planar and circular Poiseuille flow and their formulas.
- Standard background, not read for this lecture: the definitions of TAWSS, OSI, ECAP, and RRT (t6 quotes and cites its sources), the lubrication approximation and its validity conditions, the axisymmetric Laplacian, and the real form of a Fourier series.
- Ours: the reduced equations, the planar flow per unit depth and both mean-to-centreline factors, the $H^{-3}$ law, the force balance and its validity for any viscosity law, the wall shear rate and the carotid numbers, the entrance length of the carotid, the $R^{-3}$ factor and Murray’s law from constant wall shear, the factor 2 against M3’s coefficients, the frequency and Womersley number of harmonic $k$, the lubrication conditions applied to t1 and the carotid, the two Womersley ratios and their table, the second-harmonic ratio, the $\mathrm{Wo}/4$ growth, the wall shear vector at a no-slip wall, RRT as the reciprocal of the mean vector’s magnitude, and the carotid index example; all checked by script.

## S5. Advection-diffusion transport

**In short.** A substance dissolved in blood is carried by the flow and spreads by diffusion, and the Péclet number, the ratio of the two rates, is in the thousands in a 60 µm tube and near ten million in the carotid. Its concentration therefore changes in wall layers micrometres thick, thinner than the cells of a mesh built for the flow.

The examples are t1’s 60 µm tube and the carotid, with a protein of diffusivity $D_c = 10^{-10}$ m²/s (t1’s $10^{-6}$ cm²/s), and t3’s toy.

### Passive scalars and the advection-diffusion-reaction equation

Let $c(\mathbf x, t)$ be the concentration of a species, its amount per unit volume. A species that does not change the flow, such as a dye, a contrast agent, or a dilute drug, is a passive scalar. Its flux is advection by the flow, $c\mathbf u$, plus diffusion down the gradient, $-D_c\nabla c$ (Fick’s law, Nepf). A balance over every fixed region (S1) gives at each point $\partial c/\partial t + \nabla\cdot(c\mathbf u - D_c\nabla c) = f(c)$, with $f$ the rate at which reactions produce the species. Since $\nabla\cdot(c\mathbf u) = \mathbf u\cdot\nabla c + c\,\nabla\cdot\mathbf u$ and $\nabla\cdot\mathbf u = 0$, for constant $D_c$ (ours) $$
\frac{\partial c}{\partial t} + \mathbf u\cdot\nabla c = D_c\,\Delta c + f(c).
$$ With $f = 0$ this is the advection-diffusion equation, and with no flux through the boundary its flux form conserves the total amount for any $\mathbf u$, the advective form only if $\nabla\cdot\mathbf u = 0$ (ours). With reactions it is the advection-diffusion-reaction (ADR) equation, one per species in coagulation models, coupled through $f$ (t1 §5).

In a uniform flow $U$ an instantaneous release spreads as a Gaussian whose centre moves with the flow and whose standard deviation grows as $\sqrt{2D_c t}$ (Nepf). At the carotid’s mean speed, after one second the centre has moved 12 cm and the standard deviation is 14 µm. Shear in the Poiseuille profile, 0.24 m/s on the axis (S4), draws it out over 24 cm instead (ours).

### Péclet and Damköhler numbers

Over a length $L$, advection takes a time of order $L/U$ and diffusion of order $L^2/D_c$. Their ratio is the Péclet number $\mathrm{Pe} = UL/D_c$, the factor of the advection term in Nepf’s dimensionless equation, or $1/\mathrm{Pe}$ that of diffusion when time is scaled by $L/U$ (ours). $L$ must be stated: t1 takes the diameter, pn3 a segment length. On the diameter $D$ (ours):

|           | $U$  | $D$ | Re    | Pe       |
|-----------|-----------|----------|-------|----------|
| t1’s tube | 7.66 mm/s | 60 µm    | 0.139 | $4.6 \times 10^3$ |
| carotid   | 0.119 m/s | 8 mm     | 289   | $9.5 \times 10^6$ |

Pe is large even where Re is small because $\mathrm{Pe} = \mathrm{Re}\,\nu/D_c$ (ours), and the Schmidt number $\nu/D_c$ is $3.3 \times 10^4$.

The Damköhler number compares a reaction rate with the transport rate, for a first-order reaction, $f = -k_r c$ with rate constant $k_r$, as $\mathrm{Da} = k_r L/U$ (standard background, not read). At large Da the supply by the flow limits the reaction, and at small Da little reacts while blood crosses the region.

### Thin concentration layers

t3’s toy is Arzani et al.’s steady problem $Uc' = D_c c''$ on $0 \le x \le 1$ with $c(0) = 1$, $c(1) = 0.1$, and, with $L = 1$, $\mathrm{Pe} = U/D_c = 100$. Its solution, theirs rearranged (ours), $$
c(x) = c(0) + \big(c(1) - c(0)\big)\,\frac{e^{\mathrm{Pe}\,x} - 1}{e^{\mathrm{Pe}} - 1},
$$ is 1.000 to three decimals up to $x = 0.9$, 0.669 at $x = 0.99$, with wall gradient $c'(1) = -90.0$. The boundary layer at $x = 1$ is $D_c/U = 1/\mathrm{Pe}$ thick. It forms at the outflow because without diffusion the equation could meet only the inflow value (ours).

At a vessel wall the velocity is zero and the flow runs along the wall, at about $\dot\gamma_w y$ at a distance $y$, with $\dot\gamma_w$ the wall shear rate (S4). A species released or absorbed by the wall from $x = 0$ on diffuses a distance $\delta_c$ in a time $\delta_c^2/D_c$, while the flow at that height carries it $x = \dot\gamma_w\delta_c \cdot \delta_c^2/D_c$, so, for a layer thin against the radius (the balance ours), $$
\delta_c \approx \left(\frac{D_c\,x}{\dot\gamma_w}\right)^{1/3},
$$ the Lévêque scaling (standard background, not read). At $x = 1$ mm this is 4.6 µm in the tube ($\dot\gamma_w = 1{,}022$ s⁻¹) and 9.4 µm in the carotid (119 s⁻¹), a quarter of a per cent of its radius. The carotid layer takes $\delta_c^2/D_c = 0.9$ s to form, about one beat, so there the steady estimate is rough (ours).

### Numerical consequences of high Péclet number

On cells of size $h$ the cell Péclet number $\mathrm{Pe}_h = Uh/(2D_c)$ compares transport with diffusion across one cell, and central differences oscillate when it exceeds 1 (M2 S1, on the toy’s equation). At the carotid’s mean speed and $h = 0.1$ mm, an illustrative flow-mesh cell, $\mathrm{Pe}_h = 6.0 \times 10^4$. First-order upwind differences stay monotone but add the numerical diffusion $Uh/2$ (M2 S1), here $6.0 \times 10^{-6}$ m²/s, $\mathrm{Pe}_h$ times the protein’s: along the flow the computed concentration behaves as if Pe were about 160 instead of $9.5 \times 10^6$ (ours). Across the wall layer a wall-aligned grid adds none, but its cell is ten times the carotid layer’s 9.4 µm (ours). Cells fine enough for the layer also shorten an explicit time step, which the CFL condition ties to $h/U$ (M2 S2).

A reacting wall takes up the species at the rate the diffusive flux delivers it, for a first-order wall reaction $-D_c\,\partial c/\partial n = k_w c$ with $\mathbf n$ pointing out of the blood, a Robin condition (standard background, not read). t1 §5 enters wall reactions in this way, and the biochemistry belongs to M7.

**References for this section.**

- H. Nepf, *5. Advection and diffusion of an instantaneous release*, MIT OpenCourseWare 1.061/1.61 Transport Processes in the Environment, Fall 2008 (CC BY-NC-SA 4.0). Text read for Fickian diffusion and the transport equation of a uniform flow, the Gaussian solution whose centre moves with the flow and whose length scale grows as $\sqrt{2Dt}$, the Péclet number as the ratio of the diffusion and advection time scales, and its appearance as the factor of the advection term in the scaled equation. Text read for the formulas.
- A. Arzani, J.-X. Wang, and R. M. D’Souza, *Uncovering near-wall blood flow from sparse data with physics-informed neural networks*, arXiv:2104.08249 (version 2), 2021 (CC BY 4.0). Text read for the one-dimensional steady advection-diffusion test case, its boundary values, parameters, and analytical solution, and for thin concentration boundary layers at large Péclet numbers in cardiovascular mass transport.
- Standard background, not read for this lecture: the Damköhler number, the Lévêque scaling of a near-wall concentration layer, the Schmidt number, and the flux condition of a wall reaction.
- Ours: the advection-diffusion-reaction equation from the flux balance, the conservation statement for the flux and the advective form, the carotid’s Gaussian numbers and the shear spread of a release in the carotid, the 1/Pe form of the scaled equation, the table, $\mathrm{Pe} = \mathrm{Re}\,\nu/D_c$ and the Schmidt number of the protein, the rearranged toy solution and its numbers, the $1/\mathrm{Pe}$ thickness and the reason for the outflow layer, the balance behind the cube-root scaling, the layer thicknesses and the diffusion time of the carotid layer, the cell Péclet number, numerical diffusion and effective Péclet number of the carotid, and the cell-to-layer ratio; all checked by script.

## S6. Windkessel, one-dimensional models and porous media

**In short.** A reduced model replaces the flow in a region by a law with a few lumped coefficients: a Windkessel relates pressure to inflow through a resistance and a compliance, a one-dimensional model keeps only the distance along each vessel, and Darcy’s law gives the seepage through a clot from its permeability. Each law assumes a flow that it no longer computes, most often S4’s Poiseuille flow.

### Windkessel models

Large arteries stretch in systole and recoil in diastole, while small arteries and arterioles resist the flow. The two-element Windkessel, the simplest lumped-parameter model, represents the first by a compliance $C_a$, the volume stored per unit rise in pressure, and the second by a resistance $R_a$, the pressure drop per unit flow, with the veins at zero pressure (Shi et al., Westerhof et al.). Conservation of volume for an inflow $Q(t)$ and a pressure $p(t)$ gives pn5’s equation $$
Q(t) = \frac{p}{R_a} + C_a\,\frac{dp}{dt}.
$$ In diastole the aortic valve is closed, $Q = 0$, and the pressure decays as $p(t) = p(t_d)\,e^{-(t - t_d)/(R_aC_a)}$ from the start of diastole $t_d$ (Westerhof et al.). With pn5’s $R_a = 1.00$ mmHg·s/mL and $C_a = 1.60$ mL/mmHg, $R_aC_a = 1.60$ s, and 0.5 s into diastole 0.732 of the pressure remains (ours). Over a periodic beat $C_a\,dp/dt$ averages to zero, so the mean pressure is $R_a$ times the mean flow (ours), as Westerhof et al. define it. Large arteries add little: by S4’s Poiseuille relation a segment of length $L$ has the resistance $8\mu L/(\pi R^4)$, and 10 cm of the carotid gives 0.026 mmHg·s/mL, 2.6% of pn5’s $R_a$ for the whole systemic bed (ours).

The two-element model’s impedance, the ratio of the complex amplitudes of pressure and flow at one frequency, $R_a/(1 + {\mathrm{i}}\omega R_aC_a)$ (ours), falls towards zero at high frequencies, whereas the measured aortic impedance levels off at the characteristic impedance of the proximal aorta (Westerhof et al.). The three-element Windkessel puts this impedance $Z_c$ in series before the $R_aC_a$ pair, $p = Z_cQ + p_1$ with $Q = p_1/R_a + C_a\,dp_1/dt$, so mean pressure over mean flow becomes $R_a + Z_c$, with $Z_c$ about 5–7% of $R_a$ in the systemic circulation (Westerhof et al.). Windkessels close the outlets of one- and three-dimensional models (Shi et al., Kim and Tithof).

### One-dimensional area-flow models

One-dimensional blood-flow models average the flow over each cross-section. When the radius is small against the pulse wavelength, the pressure is uniform across a section (Shi et al.), and the unknowns are the area $A(x,t)$, the flow rate $Q(x,t)$, and the pressure $p(x,t)$. Integrating $\nabla\cdot\mathbf u = 0$ and the axial momentum balance over the section, with no slip and a wall moving with the fluid, gives (Kim and Tithof) $$
\frac{\partial A}{\partial t} + \frac{\partial Q}{\partial x} = 0, \qquad
\frac{\partial Q}{\partial t} + \frac{\partial}{\partial x}\Big(\alpha\,\frac{Q^2}{A}\Big) + \frac{A}{\rho}\,\frac{\partial p}{\partial x} = -8\pi\nu\,\frac{Q}{A}.
$$ Averaging removed the velocity profile, which the momentum-flux factor $\alpha = (A/Q^2)\int_A u^2\,dA$ and the friction need, so a profile is assumed. For S4’s parabola $\alpha = 4/3$, and the wall shear stress $4\mu Q/(\pi R^3)$ on the perimeter $2\pi R$ gives, divided by $\rho$, the friction $8\pi\nu Q/A$ (ours; Kim and Tithof state the assumption). For large Wo they pair $\alpha = 1$, the flat-profile value, with the friction $22\pi\nu Q/A$ of a flatter profile whose own $\alpha$ is 1.1 (ours). The choice matters: at the carotid’s fundamental frequency (Wo = 6.04) S4’s Womersley profile has a wall shear amplitude 1.80 times the Poiseuille value for the same flow amplitude, while the mean flow keeps $8\pi\nu Q/A$ (ours).

A tube law, an algebraic relation between pressure and area that stands for the elastic wall, closes the two equations in three unknowns (Kim and Tithof), and its slope sets the pulse wave speed, whose square is $(A/\rho)\,dp/dA$ (ours). The model keeps wave travel, which cm3 treats, and branching, and drops the profile, secondary flow, and recirculation, so it needs axially dominated flow (Shi et al.).

### Flow through porous media: Darcy and Brinkman

A clot is a mesh of fibrin fibres and platelets through which plasma still seeps (t1, t9). As a porous medium it obeys Darcy’s law, $$
\mathbf u = -\frac{\kappa}{\mu}\,\nabla p,
$$ with $\mathbf u$ the volume flux per unit area of the medium and $\kappa$ the permeability, an area. Wufsus et al. measured $\kappa$ from $1.5\times10^{-5}$ to $0.12$ µm² in fibrin gels and platelet-rich clots, and $1.2\times10^{-2}$ µm² in a plasma clot. With plasma’s viscosity of 1.2 mPa·s (Nader et al.) and a gradient of 1 mmHg per mm, the seepage is 1.3 µm/s (ours). By S4, a straight tube obeys the same law for its mean velocity with $\kappa = R^2/8$ (ours): $2.0\times10^{-6}$ m² for the carotid, about $10^8$ times the plasma clot’s.

Darcy’s law has no viscous term, so it cannot meet the no-slip condition on large inclusions such as platelets. The Brinkman equation adds it back (Wufsus et al.), $$
\mu\,\Delta\mathbf u - \frac{\mu}{\kappa}\,\mathbf u - \nabla p = \mathbf 0, \qquad \nabla\cdot\mathbf u = 0,
$$ S3’s Stokes equations with a drag term (t1’s Navier–Stokes–Brinkman form adds inertia). Between plates a distance $H$ apart Wufsus et al. give $\kappa_{\mathrm{eff}} = \kappa\,[1 - (2\sqrt\kappa/H)\tanh(H/(2\sqrt\kappa))]$, which tends to Darcy’s $\kappa$ when $\sqrt\kappa \ll H$ and to S4’s planar Poiseuille value, $(H/2)^2/3 = H^2/12$, with the half-gap $H/2$, as $\kappa \to \infty$ (ours). For the plasma clot the screening length $\sqrt\kappa$, the reach of a wall’s no-slip condition, is 110 nm, and platelets 2.2 µm apart, modelled as plates at Wufsus et al.’s threshold, lower the permeability by 10% (ours). Faster flow adds a Forchheimer term, quadratic in the velocity (standard background, not read). fm3’s Darcy flow lumps $\kappa/\mu$ into one coefficient, and t6 treats a flow diverter as a thin porous surface.

**References for this section.**

- Y. Shi, P. Lawford, and R. Hose, *Review of zero-D and 1-D models of blood flow in the cardiovascular system*, BioMedical Engineering OnLine 10 (2011) 33, doi:10.1186/1475-925X-10-33 (CC BY). Text read for the two- and three-element Windkessels, the series element of the three-element model, Windkessels as terminal conditions of one- and three-dimensional models, the long-wave condition for a uniform pressure over a section, and the validity of one-dimensional models.
- N. Westerhof, J.-W. Lankhaar, and B. E. Westerhof, *The arterial Windkessel*, Medical & Biological Engineering & Computing 47 (2009) 131–141, doi:10.1007/s11517-008-0359-2 (CC BY-NC). Text read for compliance, resistance, the diastolic decay with time constant RC, the input impedance of the two- and three-element models, and the characteristic impedance. Text read for the formulas.
- D. Kim and J. Tithof, *One-dimensional modeling of blood flow: a comprehensive yet concise review*, arXiv:2508.18484 (version 1), 2025 (CC BY 4.0). Text read for the cross-section averaged equations, the definition of the momentum-flux factor and the choice α = 1, the friction term under an assumed profile, the tube law and the wave speed, and Windkessel outlets.
- A. R. Wufsus, N. E. Macera, and K. B. Neeves, *The hydraulic permeability of blood clots as a function of fibrin and platelet density*, Biophysical Journal 104 (2013) 1812–1823, doi:10.1016/j.bpj.2013.02.055 (CC BY-NC-ND). Text read for Darcy’s law, the measured permeabilities, the Brinkman equation, the flow between two plates, the platelet spacing, and the screening length. The formulas were read in the publisher’s markup of the held copy.
- E. Nader, S. Skinner, M. Romana, R. Fort, N. Lemonne, N. Guillot, A. Gauthier, S. Antoine-Jonville, C. Renoux, M.-D. Hardy-Dessources, E. Stauffer, P. Joly, Y. Bertrand, and P. Connes, *Blood rheology: key parameters, impact on blood flow, role in sickle cell disease and effects of exercise*, Front. Physiol. 10 (2019) 1329, doi:10.3389/fphys.2019.01329 (CC BY). Text read for the viscosity of plasma.
- Standard background, not read for this lecture: the Forchheimer term.
- Ours: the origin of the Windkessel equation in conservation of volume, the decay numbers with pn5’s values, the mean relation, the Poiseuille resistance of a carotid segment, the impedance of the two-element model, the momentum-flux factor and friction of the parabolic profile, α of the flatter profile, the Womersley factor at the carotid’s heart rate, the friction of the mean flow, the wave speed from the slope of the tube law, the seepage through a plasma clot, the permeability of a tube, the limits of the Brinkman permeability between plates, with the half-gap in the Poiseuille limit, the screening length as the reach of the no-slip condition, and the 10% reduction; all checked by script.

## S7. What learned flow solvers need

**In short.** A network for blood flow is trained on the residuals of the Navier–Stokes equations (S3) and on data. It must also fix the pressure’s free constant, keep the divergence zero, meet or replace the boundary conditions, and resolve the near-wall flow where the wall shear stress is read.

### Lecture symbols

| Source                           | Writes                                                 | Here                   |
|----------------------------------|--------------------------------------------------------|------------------------|
| pn4                              | $\mathbf v$ for the velocity                              | $\mathbf u$ (S1)          |
| pn2                              | $\alpha R$                                               | Wo, on the radius (S3) |
| pn1                              | $\Pi = dp/dx$                                               | $G = -\partial p/\partial x$ (S4)          |
| t3, Arzani et al., Raissi et al. | $D$, $\nu$, or $\kappa$ for a diffusivity; Pec | $D_c$; Pe (S5)      |

### Residuals, the pressure gauge and zero divergence

A PINN represents velocity and pressure by networks $\mathbf u_\theta(\mathbf x, t)$ and $p_\theta(\mathbf x, t)$ with weights $\theta$, and penalises at collocation points the residuals of S3’s equations, $$
\mathbf r_{\mathrm{m}} = \rho\big(\partial_t\mathbf u_\theta + (\mathbf u_\theta\cdot\nabla)\mathbf u_\theta\big) + \nabla p_\theta - \mu\Delta\mathbf u_\theta - \mathbf b , \qquad r_{\mathrm{c}} = \nabla\cdot\mathbf u_\theta ,
$$ with derivatives from automatic differentiation (Arzani et al., Raissi et al.). $\mathbf r_{\mathrm{m}}$ needs second derivatives of $\mathbf u_\theta$ (ours).

Only $\nabla p_\theta$ appears, so S3’s pressure gauge stays free unless a pressure datum, outlet pressure or traction, or $p_\theta = 0$ at one point or on average fixes it (ours).

Zero divergence has three routes. The penalty $\lvert r_{\mathrm{c}}\rvert^2$ leaves a divergence that shrinks as its weight grows but, where data or the network conflict with it, never vanishes (ours). In two dimensions a scalar network $\psi_\theta$, a stream function, gives $\mathbf u_\theta = (\partial_y\psi_\theta, -\partial_x\psi_\theta)$, divergence-free for every $\theta$, and in three the curl of a vector potential (Bhatia et al.; pn4 owns both). S3’s Leray projection zeroes the normal velocity on the whole boundary (Bhatia et al.): in a vessel it shuts the inlet and outlets and breaks no-slip (ours).

### Boundary conditions and wall shear from a network

No-slip and an inlet profile enter as a further penalty, or are built in as $\mathbf u_\theta = \mathbf g + \phi\,\mathbf z_\theta$, with $\phi$ zero where $\mathbf g$ carries the data and $\mathbf z_\theta$ a free network (a lift, pn4). Arzani et al. replace unknown inlet and outlet conditions by sparse velocity data: the inverse problem is then not unique, and their network missed the inlet profile but matched the wall shear stress near the sensors.

Wall shear stress, the tangential traction (S2), is a first derivative at the wall, so a velocity error growing as $u_{\mathrm{err}}\,y/\ell$ at distance $y$ from the wall changes it by $\mu\,u_{\mathrm{err}}/\ell$ (ours). In S4’s carotid ($\tau_w = 0.418$ Pa), the error $u_{\mathrm{err}}\,(y/\ell)\,e^{-y/\ell}$ ($u_{\mathrm{err}} = 1.19$ mm/s, $\ell = 40$ µm) keeps no-slip and zero divergence, peaks at 0.44 mm/s at $y = \ell$, and changes $\tau_w$ by 0.10 Pa, a quarter. Of the residuals, only $\mathbf r_{\mathrm{m}}$ sees it, 25 times the pressure gradient at the wall, but 2% of evenly spread points lie in $y < \ell$, so collocation must be refined there (ours).

**References for this section.**

- A. Arzani, J.-X. Wang, and R. M. D’Souza, *Uncovering near-wall blood flow from sparse data with physics-informed neural networks*, arXiv:2104.08249 (version 2), 2021 (CC BY 4.0). Text read for the Navier–Stokes residual loss, a boundary loss on part of the boundary only, unknown inlet and outlet conditions replaced by sparse velocity data, the lack of a unique solution, and wall shear stress recovered while the inlet profile is not.
- M. Raissi, A. Yazdani, and G. E. Karniadakis, *Hidden fluid mechanics: a Navier–Stokes informed deep learning framework for assimilating flow visualization data*, arXiv:1808.04327 (version 1), 2018. Text read for residuals by automatic differentiation, the symbol-table readings (κ, Pec), velocity and pressure inferred from a passive scalar without velocity boundary conditions, and wall shear stress from the network’s velocity gradient.
- H. Bhatia, G. Norgard, V. Pascucci, and P.-T. Bremer, *The Helmholtz–Hodge decomposition: a survey*, IEEE Transactions on Visualization and Computer Graphics 19 (2013) 1386–1404 (author copy, no open licence stated, text read). Text read for divergence-free fields from a stream function or a vector potential, for the divergence-free part tangential to the boundary, and for the dependence of the decomposition on its boundary conditions.
- Ours: the derivative orders of the residuals, the free constant in the pressure and what fixes it, the condition under which the penalty leaves a nonzero divergence, the scaling of a wall-shear error with $u_{\mathrm{err}}/\ell$ and the sampling conclusion, and the projection’s effect on no-slip and on through-flow; all checked by script.
