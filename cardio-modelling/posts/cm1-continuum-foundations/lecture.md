# Continuum foundations and dimensionless regimes

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm1-continuum-foundations/ · Version 0.7 (2026-12-14) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. This is the first lecture of the series and needs no earlier one.*

## Introduction

Before any equation of blood flow is solved, four choices have been made. Blood is treated as a continuous fluid or as a suspension of cells. Its viscosity is constant or depends on how fast it is sheared. The vessel wall is rigid or deforms. The flow is resolved in three dimensions, along one axis, or not at all in space. Each choice removes something from the model, and whether the loss matters depends on the vessel. This lecture asks which choices are justified in a given vessel, and which numbers decide.

Two arteries of an illustrative adult at rest serve as the running example. The ascending aorta leaves the heart, and the common carotid artery carries blood along the neck to the head. A literature survey lists their sizes and flow regimes.

| Quantity                      | Ascending aorta                                                             | Common carotid                                                              |
|-------------------------------|-----------------------------------------------------------------------------|-----------------------------------------------------------------------------|
| Diameter at rest              | 32.0 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’]           | 8.00 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’]           |
| Peak Reynolds number, in vivo | 3144 to 6836 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’] | 556 to 716 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’]   |
| Womersley number, in vivo     | 15.0 to 20.6 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’] | 5.66 to 6.46 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’] |

The survey covers 14 major arteries [Williamson et al. 2024, Methods] and rests on few measurements: seven in-vivo studies for the aorta and two for the carotid [Williamson et al. 2024, Results]. Where several studies exist, the survey averages their ranges [Williamson et al. 2024, Part 1: Literature Search], so a single study can lie outside the limits in the table. The standard deviations given for the two limits of the Reynolds number are 1357 and 1570 in the aorta [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’] and 129 and 72 in the carotid [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’]. Across the 14 arteries the survey also includes irregular and diseased vessels [Williamson et al. 2024, Part 1: Literature Search]. The two dimensionless numbers in the table are defined and computed in §4.

**Overview.** §1 states the balance laws of blood and wall, which leave the stress undetermined. §2 supplies the stress for blood and tests the assumption of a constant viscosity in a healthy aorta and in an aneurysm. §3 supplies the stress for the wall. §4 computes the dimensionless numbers of the two arteries and compares them with the survey. §5 asks when the flow can be described along one axis or by a single pressure. §6 collects the parameter values with their sources.

**Related lectures.** Single-compartment models are the subject of cm2, the one-dimensional equations and their waves of cm3, exact solutions for tubes of cm4, and the coupling of flow and wall of cm5. Constitutive laws learned from data are in t4.

## Background

The four ideas below are standard background from continuum mechanics, stated here without a source read for this lecture.

**Fields and their derivatives.** A *field* assigns a value to every point and time: the pressure $p(\mathbf x, t)$ is a scalar field, the velocity $\mathbf u(\mathbf x, t)$ a vector field. The gradient $\nabla p$ points in the direction in which the pressure rises fastest, with the rate of rise as its length. The divergence $\nabla\cdot\mathbf u$ is the net outflow of volume from a small region, per unit volume and time. If as much fluid enters every small region as leaves it, the divergence is zero.

**Stress.** Cut a material along an imagined plane. The material on one side pulls, pushes, or drags the material on the other, and this force divided by the area is the *traction*. Its part perpendicular to the plane is the normal component, and its part along the plane is the shear component. The traction depends on the orientation of the plane. The *stress tensor* $\boldsymbol\sigma$ is the 3 × 3 matrix that returns the traction $\boldsymbol\sigma\mathbf n$ for any unit normal $\mathbf n$, with tension counted as positive. A fluid at rest has only pressure, $\boldsymbol\sigma = -p\mathbf I$, with the same push on every plane.

**Shear rate.** Take two parallel plates 1 mm apart with fluid between them, the lower fixed and the upper sliding at 100 mm/s. The fluid sticks to both plates, so its speed changes by 100 mm/s over 1 mm. The shear rate is the ratio, $\dot\gamma = 100\ \text{s}^{-1}$. In steady flow through a straight tube the fluid moves fastest on the axis, so the shear rate is largest at the wall and zero on the axis. In a general flow it is $\dot\gamma = \sqrt{2\,\mathbf D:\mathbf D}$, where $\mathbf D = \tfrac12(\nabla\mathbf u + \nabla\mathbf u^\top)$ is the symmetric part of the velocity gradient and the colon sums the products of matching entries. For the plates $\mathbf D$ has two entries $\dot\gamma/2$, which gives $\dot\gamma$ again.

**Viscosity.** The force per area that keeps the upper plate moving is the shear stress $\tau = \mu\dot\gamma$, with $\mu$ the dynamic viscosity. For $\mu = 3.5$ mPa·s it is 0.35 Pa. A fluid is *Newtonian* if $\mu$ does not depend on $\dot\gamma$. Divided by the density, $\nu = \mu/\rho$ is the kinematic viscosity, which sets how fast velocity differences spread.

## 1. Balance laws for a continuum

**In short.** Blood is full of cells, but the cells are about a thousand times smaller than the carotid artery, so blood can be described as a smooth fluid. Two bookkeeping rules then hold everywhere. What flows into a region must flow out, because blood is hardly compressible, so blood speeds up where a vessel narrows. And the fluid speeds up or slows down only if a force acts on it: pressure, or friction with its surroundings. The same rules hold for the vessel wall. They do not say how strong the friction is, or how stiff the wall is. That information has to come from measurements on the material.

### The continuum assumption

Blood is a suspension. Red blood cells are discs with a mean diameter of 6–8 μm [Wajihah and Sankar 2023, Components of blood], and they fill around 40–45% of the volume [Wajihah and Sankar 2023, Components of blood]. This volume fraction is the haematocrit. The continuum assumption replaces the cells by fields: velocity, pressure, and density at a point stand for averages over a region that is large against a cell and small against the distances over which the flow changes.

Such a region exists if the two lengths are far apart. With 8 μm for a cell, the carotid is 1,000 cells wide and the aorta 4,000 (ours). In small vessels the separation is lost. The apparent viscosity falls with the diameter in vessels narrower than one millimetre, and considerably more so between 100 and 200 μm [Wajihah and Sankar 2023, Blood viscosity], because the cells move away from the wall. A vessel of 100 μm is only about 12 cells wide. A single viscosity measured in bulk does not carry over to such vessels. Both running examples are far from this limit.

### Mass and momentum of the blood

Take a fixed region inside the vessel, as in Figure 1. Blood is treated as incompressible, so its density $\rho$ is constant and the volume that enters the region must leave it at the same moment: $$
\nabla\cdot\mathbf u = 0 .
$$ If the aorta narrowed from 32 mm to 24 mm, the area would fall by a factor $(32/24)^2 = 1.78$ and the mean speed would rise by the same factor, from 0.32 to 0.58 m/s (ours, with the speed derived in §4).

The second law is Newton’s, per unit volume: $$
\rho\left(\frac{\partial\mathbf u}{\partial t} + \mathbf u\cdot\nabla\mathbf u\right) = \nabla\cdot\boldsymbol\sigma .
$$ The left side is density times acceleration. A fluid particle accelerates for two reasons: the flow at a fixed point changes during the heartbeat (the first term, *unsteady* inertia), and the particle moves to a place where the flow is different, such as a narrowing (the second term, *convective* inertia). The right side, the divergence of each row of $\boldsymbol\sigma$, is the net force of the surrounding fluid. Gravity is omitted, which means that $p$ is measured relative to the hydrostatic pressure. In the narrowing above, steady flow without friction would need, by Bernoulli’s equation, a pressure drop of $\tfrac12\rho(0.58^2 - 0.32^2) \approx 121$ Pa, or 0.9 mmHg (ours, $\rho = 1060$ kg/m³, unrounded speeds).

**Figure 1.** The balance laws in a narrowing vessel. The shaded region is fixed in space. Teal arrows show the mean speed through its two faces at a common scale, ochre arrows the pressure on the faces, and magenta arrows the drag of the wall. The same volume leaves as enters, so the speed rises where the vessel is narrower, and the rise needs a pressure drop. *Try:* reduce the outlet diameter from 24 mm to 18 mm and watch the pressure drop grow much faster than the speed. The inlet is the ascending aorta at the lower end of the surveyed peak Reynolds numbers. The narrowing is invented, and the pressure drop is for steady flow without friction.

### Momentum of the wall

The wall obeys the same law, written for a solid. A solid has an unloaded shape, and it is natural to follow each material point from there. Let $\mathbf X$ be the position of a point in that shape, $\mathbf d(\mathbf X, t)$ its displacement, and $\rho_0$ the density there. Then $$
\rho_0\,\frac{\partial^2\mathbf d}{\partial t^2} = \nabla_{\!X}\cdot\mathbf P .
$$ There is no convective term, because each point is followed. The *first Piola–Kirchhoff stress* $\mathbf P$ is the force per area of the undeformed body, whereas $\boldsymbol\sigma$, the *Cauchy stress*, is the same force per area of the deformed body. The divergence acts on the second index of $\mathbf P$, the undeformed one. An artery in the body is under pressure and stretched along its length, so an image does not show its unloaded shape (standard background, not read for this lecture).

### Constitutive laws and boundary conditions

Count unknowns and equations for the blood. Mass and momentum give four equations in three dimensions. The unknowns are three velocity components and the six independent entries of a symmetric stress tensor, nine in total. The wall has the same gap. The missing relation says how a material responds to being deformed. It is called a constitutive law, it is specific to the material, and it comes from experiments. The next two sections supply the constitutive laws of blood and of the wall.

The equations also need an initial state and boundary conditions. The choice between a rigid and a deforming wall is one. Blood sticks to the wall, so its velocity there is zero or that of the moving wall, and on a moving wall the forces of blood and wall must also balance (standard background, not read for this lecture). The cut ends of a simulated aneurysm, for example, must be coupled to the flow upstream and downstream [Ramazanli et al. 2025, 3. Modeling Boundary Conditions in Fluid Domain].

## 2. The viscosity of blood

**In short.** Blood gets thinner the faster it is sheared. When it moves slowly, red cells stack like coins and the stacks resist the flow. When it moves fast, the stacks break up and the cells line up with the flow. In large healthy arteries the shear near the wall is fairly fast, and treating blood as equally thick everywhere is a reasonable first approximation. In a wide aneurysm the same flow spreads over a much larger cross-section. The shear drops, more in the section as a whole than at the wall, and the approximation becomes doubtful.

### Constant and shear-dependent viscosity

At shear rates below 100 s⁻¹ red cells aggregate into stacks called rouleaux [Shibeshi and Collins 2005, Section 1 INTRODUCTION]. The stacks disperse as the shear rate rises, and the viscosity falls [Shibeshi and Collins 2005, Section 1 INTRODUCTION]. A fluid whose viscosity falls with the shear rate is called *shear-thinning*.

The two common models have one form. The stress is a pressure plus a viscous part proportional to the rate of deformation, $$
\boldsymbol\sigma = -p\,\mathbf I + 2\,\mu(\dot\gamma)\,\mathbf D ,
$$ and they differ only in the function $\mu(\dot\gamma)$: $$
\text{Newtonian:}\quad \mu(\dot\gamma) = \mu_N ,
\qquad
\text{Carreau:}\quad \mu(\dot\gamma) = \mu_\infty + (\mu_0 - \mu_\infty)\left[1 + (\lambda\dot\gamma)^2\right]^{(n-1)/2} .
$$ In the Newtonian model the viscosity is one number, for example 3.5 mPa·s [Ramazanli et al. 2025, Constitutive Models for Blood] (3.5 cP). In the Carreau model $\mu_0$ is the viscosity at rest, $\mu_\infty$ the value approached at high shear, $\lambda$ the time that sets where thinning begins (near $\dot\gamma = 1/\lambda$), and $n < 1$ the exponent that sets how fast the viscosity falls. A widely copied set of constants is $\mu_0 = 0.056$ and $\mu_\infty = 0.00345$ Pa·s, $\lambda = 3.313$ s, $n = 0.3568$ [Vijayaratnam et al. 2015, Blood Rheology Models, ‘Blood rheological model equations’]. Either law leaves four unknowns, $\mathbf u$ and $p$, for the four equations of §1. The pressure takes the value that keeps $\nabla\cdot\mathbf u = 0$. With constant viscosity the viscous force $\nabla\cdot(2\mu\mathbf D)$ reduces to $\mu_N\nabla^2\mathbf u$, where $\nabla^2$ sums the second derivatives, and the balance laws become the Navier–Stokes equations (standard background, not read for this lecture): $$
\rho\left(\frac{\partial\mathbf u}{\partial t} + \mathbf u\cdot\nabla\mathbf u\right) = -\nabla p + \mu_N\nabla^2\mathbf u , \qquad \nabla\cdot\mathbf u = 0 .
$$ If the viscosity varies from point to point, the form $\nabla\cdot(2\mu\mathbf D)$ must be kept.

| Shear rate | Carreau viscosity | Relative to $\mu_\infty$ | Shear stress |
|------------|-------------------|---------------------|--------------|
| 1 s⁻¹      | 27.1 mPa·s        | 7.85                | 0.027 Pa     |
| 100 s⁻¹    | 4.7 mPa·s         | 1.36                | 0.47 Pa      |
| 200 s⁻¹    | 4.3 mPa·s         | 1.23                | 0.85 Pa      |

Values computed from the constants above (ours).

### The shear rate above which viscosity is nearly constant

The figure of 100 s⁻¹ is often used as the threshold above which blood may be treated as Newtonian. A study of sixteen viscosity models, discussed below, states that above it all of them converge to the Newtonian case [Tzirakis et al. 2023, 2.2. Non-Newtonian Blood Rheological Models]. The Carreau law with the constants above does not support a threshold there. At 100 s⁻¹ the viscosity is still 36% above its high-shear value, and it comes within 10% only above about 750 s⁻¹ (ours). A comparison of several blood models describes the viscosity as approximately constant above 400 s⁻¹ [Vijayaratnam et al. 2015, Blood Rheology Models, ‘Blood rheological model equations’].

Whether this matters depends on the question. Over one heartbeat the shear rate in blood flow varies from 0 to about 1000 s⁻¹ [Tzirakis et al. 2023, 1. Introduction], so both regimes can occur within one beat. In simulations of one idealised bifurcation with rigid walls and the sixteen viscosity models, the highest values of the wall measures depended on the model, but their distribution had similar features in all of them [Tzirakis et al. 2023, 3. Results]. In that case a constant viscosity was adequate for the pattern on the wall and not for the values. The authors expect larger differences in realistic geometries [Tzirakis et al. 2023, 5. Conclusions].

### Shear rates in a healthy aorta and an aneurysm

Two rough estimates describe different parts of a vessel of diameter $D$ and mean speed $U$. The *section estimate* $8U/D$ is the wall value of steady Poiseuille flow. The average over the section is two thirds of it for a parabolic profile and one half for a nearly flat one (ours), so it stands here for the section as a whole. When the flow oscillates at a large Womersley number Wo, the velocity changes mostly within a layer at the wall, whose scale $\delta = 0.66$ mm does not depend on the vessel (§4). The *wall estimate* for an oscillation of amplitude $U$ is therefore $U/\delta$. It is Wo/4 times the section estimate, and so the larger of the two when Wo is above 4, as in both arteries. At peak flow the section estimate is 81 to 176 s⁻¹ in the ascending aorta and 229 to 296 s⁻¹ in the carotid, and the wall estimate 490 to 1066 s⁻¹ and 347 to 447 s⁻¹ (ours, with the speeds of §4).

Both are orders of magnitude. For a flow that only swings back and forth, as a single sine wave, the wall value can be computed exactly (cm4). The wall estimate is then 4% too low in the aorta and 16% too low in the carotid, where the layer is not thin against the radius (ours). Arterial flow also has a steady part, and its waveform is not a sine wave. In the examples of cm4 the wall estimate is then too high or too low by up to about 30%. In the core of the aorta the shear rate is lower than either estimate.

An *aneurysm* is a local widening. In the abdominal aorta below the kidneys it is diagnosed when the diameter exceeds 1.5 times its normal size, about 3 cm [Ramazanli et al. 2025, 1. Introduction], and above 6 cm the risk of rupture is 10 to 20% per year [Ramazanli et al. 2025, 1. Introduction]. Take a healthy diameter of 20 mm, which is 3 cm divided by 1.5, and the lower surveyed peak Reynolds number of this segment, 1324 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’]. These inputs do not fit each other exactly: the survey gives a Womersley number of 12 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’] for the segment, which would need a diameter of 15.9 mm, and 20 mm gives 15.1 (ours). Send the same flow rate through a wider tube. The mean speed falls as $1/D^2$, so the section estimate falls as $1/D^3$ and the wall estimate as $1/D^2$.

| Diameter        | Section estimate $8U/D$ | Viscosity relative to $\mu_\infty$, section | Wall estimate $U/\delta$ | Viscosity relative to $\mu_\infty$, wall |
|-----------------|--------------------------|----------------------------------------|-----------------------|-------------------------------------|
| 20 mm (healthy) | 87 s⁻¹                   | 1.40                                   | 330 s⁻¹               | 1.17                                |
| 30 mm           | 26 s⁻¹                   | 1.87                                   | 147 s⁻¹               | 1.28                                |
| 60 mm           | 3 s⁻¹                    | 4.30                                   | 37 s⁻¹                | 1.69                                |

The same flow rate through three diameters, with the Carreau law (ours).

On both estimates the viscosity rises as the vessel widens, from 20 to 60 mm by a factor of 3.1 for the section and 1.4 at the wall. The lower Reynolds number gives the larger effect. With the upper surveyed value, 3536 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’], the viscosity at 60 mm is 2.8 times $\mu_\infty$ for the section and 1.4 times at the wall. A real aneurysm has a jet, recirculation, and often a clot along its wall, so the local shear rates differ from the estimates in both directions (standard background, not read for this lecture). A constant viscosity therefore needs an argument in an aneurysm.

**Figure 2.** Viscosity of blood against shear rate under the Carreau law, on logarithmic axes. The band marks values within 10% of the high-shear limit. For the abdominal aorta at peak flow, healthy (20 mm) and widened with the flow rate held fixed, filled dots mark the section estimate $8U/D$ and open circles the wall estimate $U/\delta$. *Try:* widen the vessel from 30 to 60 mm. The filled dot rises from 1.87 to 4.30 times the high-shear value, the open circle from 1.28 to 1.69 times. The dashed line at 100 s⁻¹ crosses the curve well above the band. The markers are estimates, not a simulation, and the core lies at lower shear rates than either.

#### Disagreements and neglected effects (research level)

**Copied constants.** The exponent $n$ is printed as 0.3568 [Vijayaratnam et al. 2015, Blood Rheology Models, ‘Blood rheological model equations’] in one paper and as 0.568, with the same $\lambda = 3.313$ s [Al-Jumaily et al. 2024, 2.2. CFD Setup] in a simulation of a healthy aorta. At 100 s⁻¹ the second value gives a viscosity 1.65 times the first (ours, each with its own $\mu_\infty$, 0.0035 and 0.00345 Pa·s). The digits suggest a dropped 3, but neither paper is the original fit. It is usually credited to Cho and Kensey (1991), which was not available for this lecture.

**Haematocrit.** The Carreau law cannot represent differences in haematocrit [Vijayaratnam et al. 2015, Introduction], although a higher haematocrit raises the viscosity [Ramazanli et al. 2025, Constitutive Models for Blood], more so at low shear rates than at high ones [Tzirakis et al. 2023, 1. Introduction]. Models such as the Casson law take it as an input.

**Elasticity of the blood.** Because red cells are elastic, blood is viscoelastic [Ramazanli et al. 2025, Constitutive Models for Blood]: part of the stress depends on the history of the deformation. Neither law above has memory.

## 3. The vessel wall as an elastic solid

**In short.** When pressure rises the vessel widens, and its wall becomes thinner, because the wall keeps its volume like a piece of rubber. The wall stores energy as it stretches and gives it back when the pressure falls. A model of the wall is a rule for how much energy a given stretch stores. Arteries are soft at small stretch and stiffen quickly once their collagen fibres are straight.

### Stretch and the deformation gradient

Take a ring of artery and inflate it until its circumference grows by 10%, with its length held fixed. The *stretch* in a direction is the new length divided by the old, so the circumferential stretch is $\lambda_\theta = 1.1$ and the axial stretch is $\lambda_z = 1$. These are not the Carreau time $\lambda$ of §2. Artery walls can be treated as incompressible [Ogden, summer-school chapter, Section 2.1 The Geometry of Deformation], so the three stretches multiply to one, and the wall thins by $\lambda_r = 1/(1.1\times1) = 0.909$, about 9%. The 10% is an illustrative value.

For a general deformation, let a point move from $\mathbf X$ to $\mathbf x$. The *deformation gradient* is the gradient of $\mathbf x$ with respect to $\mathbf X$ [Ogden, summer-school chapter, Section 2.1 The Geometry of Deformation], $$
\mathbf F = \frac{\partial\mathbf x}{\partial\mathbf X}, \qquad J = \det\mathbf F ,
$$ and $J$ is the local ratio of deformed to undeformed volume [Ogden, summer-school chapter, Section 2.1 The Geometry of Deformation]. For the ring, $\mathbf F$ is diagonal with entries $\lambda_r, \lambda_\theta, \lambda_z$, and incompressibility reads $J = 1$.

### The strain energy

A material whose stress derives from a stored energy is called hyperelastic. The energy per unit undeformed volume is written $W(\mathbf F)$. The simplest law for a soft solid is the *neo-Hookean* one (standard background, not read for this lecture): $$
W = \frac{G}{2}\,(I_1 - 3), \qquad I_1 = \operatorname{tr}(\mathbf F^\top\mathbf F) = \lambda_r^2 + \lambda_\theta^2 + \lambda_z^2 ,
$$ where $G$ is the shear modulus. $I_1$ is 3 in the unloaded shape and does not change under a rigid rotation, which stores no energy. In the direction of a stretch $\lambda_i$ the force per deformed area is $\lambda_i\,\partial W/\partial\lambda_i - p_w$. The index w stands for the wall, and $p_w$ is an unknown pressure that enforces the incompressibility constraint [Ogden, summer-school chapter, Section 3.1 The Elastic Strain-Energy Function]. This gives the wall law in the same form as the fluid law of §2: $$
\text{blood:}\quad \boldsymbol\sigma = -p\,\mathbf I + 2\mu(\dot\gamma)\,\mathbf D ,
\qquad
\text{wall:}\quad \boldsymbol\sigma = -p_w\,\mathbf I + G\,\mathbf F\mathbf F^\top .
$$ In both, a pressure keeps the volume constant and a second term carries the material’s response. The fluid responds to the *rate* of deformation and the solid to the deformation itself. The $p_w$ of the wall is a multiplier, not the blood pressure $p$, and equals $G$ in the unloaded wall (ours). The stress of §1 is $\mathbf P = J\boldsymbol\sigma\mathbf F^{-\top}$ (standard background, not read for this lecture).

For the ring, $I_1 = 0.826 + 1.21 + 1 = 3.036$, and the difference between circumferential and radial stress is $G(\lambda_\theta^2 - \lambda_r^2) = 0.384\,G$. Linear elasticity, valid for small strains, gives $2G(\varepsilon_\theta - \varepsilon_r)$ with $\varepsilon_\theta = -\varepsilon_r = 0.1$, that is $0.4\,G$, about 4% more (ours).

In a thin ring of thickness $h$ and radius $r$, the balance of forces makes the blood pressure $h/r$ times this difference. With the unloaded thickness $H$ and radius $R$ it is $G\,(H/R)\,(1 - \lambda_\theta^{-4})$, or $0.317\,G H/R$ here (ours, without the inertia of the wall). Such a relation between pressure and area is a *tube law* (cm3).

**Figure 3.** A vessel inflated at fixed length. Left: the cross-section unloaded (dashed) and inflated (teal), with the wall thickness exaggerated. Right: an element of the wall, whose sides become the circumferential and the radial stretch. The element grows wider and thinner, and its area stays the same. *Try:* raise the stretch to 1.50. The wall thins to two thirds of its thickness. The law is isotropic, the same in every direction. Arterial tissue has fibre directions and stiffens more.

### Fibres

An artery stiffens far more than the neo-Hookean law predicts. In the simplest description it contains two families of collagen fibres that wind helically around its axis [Ogden, summer-school chapter, Section 1 Introduction]. At small stretch the fibres are wavy and the load is borne by the soft matrix, and the tissue stiffens rapidly once the fibres reach their natural length [Ogden, summer-school chapter, Section 1 Introduction]. Models of arteries therefore add fibre terms to $W$, while the isotropic part keeps the neo-Hookean form [Ogden, summer-school chapter, Section 6.1.2 A Strain-Energy Function for a Rotationally Symmetric Dispersion] in the model discussed there. Fibre laws for the heart muscle are in cm6.

#### Conventions and neglected effects (research level)

**The factor of two.** Some texts write the neo-Hookean energy as $W = c\,(I_1 - 3)$, without the one half, so that $c = G/2$. A value of $c$ used as if it were $G$ makes the wall half as stiff as intended (ours). The energy must be quoted together with its constant.

**Invariants that depend on the sign of a fibre direction.** Laws for heart muscle use a fibre direction $\mathbf f_0$ and a sheet direction $\mathbf s_0$, and a coupling term $I_{8fs} = \mathbf f_0\cdot(\mathbf C\mathbf s_0)$ [Gao et al. 2015, Section 2.1 Constitutive law for passive myocardium] with $\mathbf C = \mathbf F^\top\mathbf F$. Reversing the arrow of $\mathbf f_0$ describes the same fibre but changes the sign of $I_{8fs}$ (ours). An energy must therefore use its square or another even function, and a network that receives $I_{8fs}$ as an input would otherwise depend on an arbitrary choice of sign.

**Residual stress.** The unloaded artery is not free of stress: residual stress exists in the absence of loads [Ogden, summer-school chapter, Section 2.2.1 Residual Stress]. A ring cut open springs apart (standard background, not read for this lecture). The law above takes the unloaded shape as stress-free.

**Viscoelasticity.** The law has no memory. A real wall also dissipates part of the energy in each cycle (standard background, not read for this lecture).

## 4. Dimensionless numbers in two arteries

**In short.** Three effects compete in a pulsing artery: the momentum of the moving blood, the start and stop of each heartbeat, and friction. Dimensionless numbers compare them in pairs. As the flow swings back and forth, friction spreads from the wall over a length of about 0.7 mm and fades within a few such lengths. That covers much of the carotid, with a radius of 4 mm. In the aorta, with a radius of 16 mm, it covers only the outer part, and most of the blood moves almost as a solid plug. The momentum of the moving blood matters most where a vessel bends, branches, or narrows, and the start and stop along a straight stretch.

### Scaling the momentum balance

Measure length in units of the diameter $D$, speed in units of a typical speed $U$, time in units of $1/\omega$ with $\omega = 2\pi f$ for a heart rate $f$, and pressure in units of $\rho U^2$. The momentum balance of a Newtonian fluid with kinematic viscosity $\nu = \mu/\rho$ becomes $$
\mathrm{St}\,\frac{\partial\mathbf u}{\partial t} + \mathbf u\cdot\nabla\mathbf u = -\nabla p + \frac{1}{\mathrm{Re}}\,\nabla^2\mathbf u ,
$$ in which the symbols now stand for scaled quantities. Three numbers describe the pairs of effects: $$
\mathrm{Re} = \frac{UD}{\nu}, \qquad
\mathrm{Wo} = \frac D2\sqrt{\frac{\omega}{\nu}}, \qquad
\mathrm{St} = \frac{\omega D}{U} = \frac{4\,\mathrm{Wo}^2}{\mathrm{Re}} .
$$

- The **Reynolds number** Re is the ratio of inertial to viscous forces [Williamson et al. 2024, Reynolds and Womersley Number In-Vivo], with the convective part of the inertia.
- The **Womersley number** Wo compares unsteady inertia with viscosity. The length $\delta = \sqrt{\nu/\omega}$ is the distance over which viscosity carries momentum in a time $1/\omega$, and Wo is the radius divided by $\delta$.
- The **Strouhal number** St compares unsteady with convective inertia.

Only two of the three are independent, because the third compares the two effects that the others compare with viscosity. In the convective term, and so in Re and St, $D$ stands for the distance over which the velocity changes along the flow, as at a branch, bend, or narrowing.

### The two arteries

Take a heart rate of 1.2 Hz (72 beats per minute, our choice), $\rho = 1060$ kg/m³ [Al-Jumaily et al. 2024, 2.2. CFD Setup], and $\mu = 3.5$ mPa·s. Then $\nu = 3.3\times10^{-6}$ m²/s, $\omega = 7.5$ s⁻¹, and $\delta = 0.66$ mm in both arteries, since $\delta$ does not depend on the vessel.

|                                          | Ascending aorta  | Common carotid   |
|------------------------------------------|------------------|------------------|
| Radius                                   | 16 mm            | 4 mm             |
| $\delta$ as a share of the radius        | 4%               | 17%              |
| Wo, computed                             | 24.2             | 6.0              |
| Wo, surveyed                             | 15.0 to 20.6     | 5.66 to 6.46     |
| Speed implied by the surveyed peak Re    | 0.32 to 0.71 m/s | 0.23 to 0.30 m/s |
| St, from the computed Wo and surveyed Re | 0.74 to 0.34     | 0.26 to 0.20     |

Computed values are ours. Surveyed values are those of the introduction.

**Reynolds number.** In both arteries Re is far above 1, so convective inertia dominates viscosity where a vessel branches, bends, or narrows, except close to the walls. Steady flow in a long straight pipe usually changes from *laminar*, in smooth layers, to *turbulent*, with irregular fluctuations of many sizes, at a Reynolds number of a few thousand (standard background, not read for this lecture). The aorta reaches that range at peak flow and the carotid does not. The pipe threshold does not transfer directly, because the peak lasts only a fraction of the beat and the aorta is curved. The definition of the speed also matters. The survey states that the mean Reynolds number is typically 3–4 times smaller than the peak [Williamson et al. 2024, Part 1: Literature Search], citing a study of the healthy aorta [Williamson et al. 2024, References], so a mean value can hide a peak in the transitional range. In the carotid the ratio is smaller, 1.4 and 1.65 in two models (cm4).

**Womersley number.** In a long straight tube with small Wo, viscosity has time to act across the whole vessel, and the velocity profile is the parabola of steady flow at every moment. With large Wo, the oscillating part of the flow feels viscosity only in a layer at the wall, and the core moves with a nearly flat profile that lags behind the pressure gradient. In a tube long enough for the flow to develop, the steady part keeps its parabola. The ascending aorta is far too short for that, and a carotid is about as long as the distance needed (cm4). The layer has no edge: next to a flat wall the disturbance falls to 5% at $4.2\,\delta$, or 2.8 mm (ours). Both arteries have Wo well above 1, so the parabola is wrong in both at peak flow, and more so in the aorta. The carotid lies between the two limits: on its axis the oscillating part reaches 1.34 times the mean speed of the section, against 2 for a parabola and 1 for a plug (ours). This is why §2 estimated the wall separately. The exact profiles are derived in cm4.

**Strouhal number.** St is below 1 at peak flow in both arteries, so at a branch, bend, or narrowing convective inertia is the larger of the two, though unsteady inertia is not negligible. Along a nearly uniform vessel the order is reversed. In a straight tube with a profile that does not change along it the convective term is zero, and for a pulse wave of speed $c$ it is, in this equation for the velocity, about $U/c$ times the unsteady term. With $c = 5$ m/s (§5) this ratio is 0.06 to 0.14 in the aorta and 0.05 to 0.06 in the carotid, and with 7 m/s in the carotid 0.03 to 0.04 (ours).

### Computed and surveyed Womersley numbers

The computed carotid value lies inside the surveyed range, and the aortic value lies above it. The inputs do not belong to one group of people. The survey calls the two diameters in-vivo parameters [Williamson et al. 2024, Part 2: Case Studies] and uses them to design laboratory models. It takes the aortic one from a simulation study [Williamson et al. 2024, References] whose aortic arch and descending aorta it describes elsewhere as aged and irregular [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’], and the carotid one from a paper on building a laboratory model [Williamson et al. 2024, References]. How the 32 mm follow from the simulated aortas is not stated. The heart rate and the viscosity are our choices. With the other inputs fixed, a diameter of 27.3 mm or a heart rate of 0.87 Hz (52 beats per minute) would give 20.6, the upper surveyed limit (ours). The computed value is 17% above the upper and 61% above the lower surveyed limit, so a patient’s value needs that patient’s diameter and heart rate. The implied speeds are as uncertain: with 27.3 mm, $U$ would be 17% and $8U/D$ 37% higher (ours).

The agreement in the carotid also depends on the diameter. Ultrasound in 33 healthy volunteers [Blood flow lecture notes, Warsaw 2005, 5.2. Tissue Motion Estimation] gave 6.9 mm on average [Blood flow lecture notes, Warsaw 2005, 5.2. Tissue Motion Estimation], with which Wo is 5.2, below the surveyed range (ours).

**Figure 4.** The 14 surveyed arteries in the plane of Womersley and peak Reynolds number. Each box spans the range given by the survey, an average of the reported ranges where several studies exist. Dashed boxes mark the three arteries without in-vivo data. The ascending aorta (teal) and the common carotid (ochre) lie far apart. The dashed vertical lines are the Womersley numbers computed from the two diameters. *Try:* lower the heart rate to 52 beats per minute, where the aortic line reaches the edge of its box, while the carotid line leaves its own. Boxes combine studies with different people and methods, and are not distributions over a population.

#### Choices of length and frequency (research level)

**Radius or diameter.** The survey takes its length as the proximal diameter at rest [Williamson et al. 2024, Reynolds and Womersley Number In-Vivo], and the formulas themselves are missing from the text available to us. For a model of the carotid at five times life size, 40 mm wide, it gives a maximum flow of 13.7 L/min [Williamson et al. 2024, Part 2: Case Studies] and a period of at least 5.46 s [Williamson et al. 2024, Part 2: Case Studies] in a mixture with $\nu = 9.34\times10^{-6}$ m²/s [Williamson et al. 2024, Working Fluid Analogues, ‘Table 1’]. This is Re = 778 on the diameter and 389 on the radius, against an upper surveyed value of 716. It is Wo = 7.0 on the radius and 14.0 on the diameter, against 6.46 (ours). The survey therefore uses the diameter in Re and the radius in Wo, the usual mixed convention.

**Frequency or angular frequency.** Many texts define the Strouhal number with the frequency $f$ in place of $\omega$. It is then smaller by $2\pi$, and the relation becomes $\mathrm{Wo}^2 = \tfrac{\pi}{2}\,\mathrm{Re}\,(fD/U)$ (ours). Copying the relation from one convention into the other changes Wo by a factor $\sqrt{2\pi} \approx 2.5$.

**Species.** A canine value measured at 2 Hz is often returned for the human abdominal aorta [Williamson et al. 2024, Part 1: Literature Search].

**Higher harmonics.** The heart rate is the lowest frequency of the pulse. The tenth harmonic, at 12 Hz, has $\delta$ smaller and Wo larger by $\sqrt{10} \approx 3.2$ (ours), so fast features of the waveform are confined to an even thinner layer.

## 5. Reduction to one and zero dimensions

**In short.** A full model follows the blood at every point of the vessel. A one-dimensional model keeps only what changes along the vessel: its width, the flow, and the pressure. A zero-dimensional model divides the vessels into compartments and gives each one pressure. The pulse travels along the arteries as a wave at several metres per second. Over a few centimetres the delay is negligible and one compartment is enough. Over the length of the aorta it is not, and the wave needs a model with a length or a chain of short compartments.

### From three dimensions to one

The one-dimensional model averages over each cross-section. The unknowns become the area $A(z,t)$, the flow rate $Q(z,t)$, and the pressure $p(z,t)$ along the axis $z$. The balance of volume becomes $\partial A/\partial t + \partial Q/\partial z = 0$. The averaging is justified under conditions stated by a formal derivation: a small ratio of radius to length [Čanić et al. 2006, Table with parameter values], a radius that varies slowly along the vessel [Čanić et al. 2006, Table with parameter values], and axial symmetry. The derivation also assumes a Reynolds number of about 1000 [Čanić et al. 2006, Table with parameter values], which the aorta exceeds at peak flow (§10). A review of the one-dimensional equations applies the long-wave approximation [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’] and finds that the pressure is constant in the radial direction [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’]. For a pulse wave, the length to compare with the radius is the wavelength.

Two pieces of information are lost and must be supplied. The wall friction depends on the velocity profile, which is no longer computed. So does the averaged convective term, which carries a factor of 4/3 for a parabola and 1 for a flat profile (ours). A parabolic profile is often assumed [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’], although §4 shows that it does not describe either artery at peak flow. In developed flow the parabola still gives the time average of the friction correctly, for a rigid tube and a constant viscosity (cm4). Furthermore, the two balance laws contain three unknowns, so a relation between area and pressure is needed [Kim and Tithof 2025, Section 3.2 Constitutive equation]. That relation is the tube law of §3 (cm3). It also makes the pulse wave possible: a local rise in pressure widens the vessel, and the blood stored there pushes into the next section.

### From one dimension to zero

The zero-dimensional, or lumped-parameter, model assumes a uniform pressure, flow, and volume within each compartment [Shi et al. 2011, Introduction]. It can be obtained from the model above: discretised in space and without the convective term, the one-dimensional equations become a series of zero-dimensional models [Shi et al. 2011, Introduction]. Each compartment stores the difference between its inflow and outflow (cm2). The convective term may be dropped if the blood is slow against the wave. The ratio of the two terms is $U/c$ in the equation for the velocity, at most 0.14 in the two arteries (§4), and about twice that in the equation for the flow rate $Q$ if the profile is nearly flat (cm3). The condition fails at a strong narrowing. The second condition concerns the wavelength. One pressure can stand for a whole segment if the pulse crosses it in a small part of the beat, that is, if the segment is short against the wavelength $$
\Lambda = \frac{c}{f} ,
$$ where $c$ is the speed of the pulse wave.

Reported wave speeds are about 4–15 m/s [Epstein et al. 2015, Remark 1]. A modelling study of development quotes measurements of about 500 cm/s at 20 years of age [Westerhof et al. 2020, Pulse Wave Velocity] between carotid and femoral arteries. This is an average over several arteries, and the study notes that the way the distance is measured leads to an overestimation of the aortic speed [Westerhof et al. 2020, Pulse Wave Velocity]. We use 5 m/s as a round value. Speeds computed from published stiffness values are 5 to 6 m/s for the aorta and 6 to 8 m/s for the carotid (cm3). With $c = 5$ m/s and $f = 1.2$ Hz the wavelength is $\Lambda = 4.17$ m. For a wave of amplitude $\hat p$ the largest pressure difference between two points a distance $L < \Lambda/2$ apart is $2\hat p\sin(\pi L/\Lambda)$. Compare three lengths (ours):

- **The aortic radius**, 16 mm, is 0.4% of $\Lambda$. The condition for a one-dimensional description holds easily.
- **A carotid segment of 5 cm** (an illustrative length) is 1.2% of $\Lambda$. The wave crosses it in 10 ms of an 833 ms beat. The largest pressure difference between its ends is 0.08 times the amplitude of the wave, and one compartment is a fair description. At 7 m/s, inside the carotid range of cm3, the time and the difference would be smaller still, 7 ms and 0.05.
- **A path of 60 cm**, about the length of the aorta (illustrative), is 14% of $\Lambda$. The wave needs 120 ms, and the pressure difference between the ends reaches 0.87 times the amplitude. A single compartment sets this difference to zero. A chain can show it: a series of compartments approaches a one-dimensional model without the convective term [Shi et al. 2011, 1D cardiovascular models].

The estimate uses the fundamental frequency and a single wave without reflections from branches or changes in stiffness. The steep rise of the pressure pulse contains higher harmonics, the parts at multiples of the heart rate, with shorter wavelengths. At 12 Hz and 5 m/s, $\Lambda$ is 0.42 m, and the difference across the 5 cm segment is 0.74 times the amplitude of that harmonic (ours). Conditions that hold for the fundamental can therefore fail for the shape of the waveform.

**Figure 5.** One arterial segment in three models. Top: the three-dimensional model resolves the velocity across and along the vessel (profiles drawn schematically). Middle: the one-dimensional model keeps the pressure along the axis, here a travelling wave. Bottom: a single zero-dimensional compartment has one pressure (ochre) for the whole segment, and the shaded area is its difference from the wave. *Try:* shorten the segment to 5 cm. The wave becomes flat over the segment and the shaded area nearly disappears. The wave is a single sinusoid at 1.2 Hz and 5 m/s without reflections.

### The choice of model

| Model | Unknowns                 | Condition                                                                 | Not represented                                                    |
|-------|--------------------------|---------------------------------------------------------------------------|--------------------------------------------------------------------|
| 3D    | $\mathbf u, p$ at every point  | Continuum (§1), mesh fine enough for any turbulence                       | Individual cells                                                   |
| 1D    | $A, Q, p$ along the axis  | Radius small against wavelength and length, slowly varying radius         | Velocity profile, separation, flow in curved and branching regions |
| 0D    | $Q, p$ per compartment | Compartment short against the wavelength, $U$ small against $c$ | Wave travel and reflection within a compartment                    |

Complex flow patterns, for example near bifurcations or in separated flow, require a three-dimensional solution [Shi et al. 2011, Introduction], and one-dimensional models can represent wave transmission [Shi et al. 2011, Introduction]. Within its conditions a reduced model can be accurate. Several studies found similar outputs from one- and three-dimensional models [Colebank et al. 2024, Fluid Mechanics Models], and in one comparison in the aorta the pressure-flow relations were nearly identical [Colebank et al. 2024, Fluid Mechanics Models] to those of a three-dimensional model with deforming walls. The same guidelines advise that the quantity of interest should decide the model [Colebank et al. 2024, Fluid Mechanics Models]. The models are also combined: in aneurysm simulations, a three-dimensional region with a zero- or one-dimensional model at its outlets is common practice [Ramazanli et al. 2025, 3.2.3. Lumped Parameter Model] (cm7).

### Rigid or deforming wall

The last of the four choices interacts with the dimension. A rigid vessel cannot carry a pulse wave of finite speed. With a fixed area the balance of volume reduces to $\partial Q/\partial z = 0$, so the flow rate changes everywhere at once (ours). A one-dimensional model of waves therefore needs a deforming wall. A three-dimensional model of a short segment can be rigid, since the wave crosses it almost instantly, but the local result can change. Reported effects on the wall shear stress, the friction of the blood on the wall, range from insignificant to large (cm5). The largest of them comes from rigid and compliant laboratory models of healthy carotid arteries [Williamson et al. 2024, References], for which the survey quotes a 61% over-estimate of the maximum relative wall shear stress at peak systole [Williamson et al. 2024, Background] with the rigid wall. It does not say what the stress is relative to, or whether the flow was the same in both models. The coupled problem is the subject of cm5.

## 6. Parameter values and their sources

**In short.** Most simulations of blood flow use the same few numbers for density and viscosity. Several of them have been copied from paper to paper, and the first source is not always easy to find. The table says where each value used here was read.

| Parameter                     | Value and source                                                                                                                     | Remark                                                                                                              |
|-------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------|
| Density of blood, $\rho$    | 1060 kg/m³ [Al-Jumaily et al. 2024, 2.2. CFD Setup]                                                                                  | Assumed there, not measured                                                                                         |
| Newtonian viscosity, $\mu_N$ | 3.5 mPa·s [Ramazanli et al. 2025, Constitutive Models for Blood]                                                                     | Review, first approximation                                                                                         |
| Carreau constants             | $\mu_0 = 0.056$, $\mu_\infty = 0.00345$ Pa·s, $\lambda = 3.313$ s, $n = 0.3568$ [Vijayaratnam et al. 2015, Blood Rheology Models, ‘Blood rheological model equations’] | Secondary. Original fit not read                                                                                    |
| Haematocrit                   | 40–45% [Wajihah and Sankar 2023, Components of blood]                                                                                | Review, regular human blood                                                                                         |
| Diameter, ascending aorta     | 32.0 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’]                                                                    | At rest, adopted by the survey from a simulation study                                                              |
| Diameter, common carotid      | 8.00 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’]                                                                    | At rest, left side, adopted by the survey from a paper on a laboratory model. An ultrasound study gives 6.9 mm (§4) |
| Pulse wave speed              | about 5 m/s at 20 years [Westerhof et al. 2020, Pulse Wave Velocity]                                                                 | Secondary, carotid to femoral, used as a round value                                                                |
| Heart rate                    | 1.2 Hz                                                                                                                               | Our choice                                                                                                          |

None of these values describes a particular patient. Viscosity varies with haematocrit, diameter with age, sex, and body size, and wave speed with the stiffness of the wall (standard background, not read for this lecture). How uncertain inputs of this kind propagate to a prediction is the subject of cm9.

## 7. Summary and defaults

**In short.** Large arteries can be modelled as tubes of smooth fluid. A constant viscosity is a reasonable start in healthy large arteries and needs an argument in an aneurysm. Use a model with a length when the travelling pulse matters, and a full three-dimensional model when the local flow pattern matters.

- **Continuum.** Justified in both arteries, which are 1,000 and 4,000 red cells wide. Below about 1 mm a viscosity measured in bulk no longer carries over.
- **Viscosity.** Constant viscosity is a reasonable first model in healthy large arteries, where the wall estimate at peak flow gives a viscosity within about 20% of the high-shear value. In an aneurysm, run both laws and compare the quantity of interest. The Carreau law with the common constants is within 10% of its plateau only above about 750 s⁻¹.
- **Wall.** A strain energy determines the stress. State its form together with its constants.
- **Regime.** Report Re and Wo with their length scales and viscosity, and say whether Re is a peak or a mean value. Both arteries have Wo well above 1, so a parabolic profile is not a good description of either at peak flow. Convective inertia exceeds unsteady inertia at branches, bends, and narrowings, not along a uniform vessel.
- **Dimension.** One dimension when the radius is small against the wavelength and the section is nearly uniform. Zero dimensions when each compartment is short against the wavelength and the blood is slow against the wave. Three dimensions when the local flow pattern is the question.

## 8. Open questions

- **The size of the viscosity error in aneurysms.** On the estimates of §2, widening the aorta from 20 to 60 mm raises the viscosity 3.1 times for the section and 1.4 times at the wall. They do not show how much wall shear stress or residence time changes as a result.
- **In-vivo regimes of smaller arteries.** The survey found no in-vivo data for the femoral, superior mesenteric, and renal arteries [Williamson et al. 2024, Results].
- **Friction in one-dimensional models.** Which velocity profile to assume when Wo is large, and how much the choice affects pressure and flow (cm3).
- **Origin of copied constants.** How far the spread between published Carreau constants reflects different blood samples, and how far copying errors.

## 9. Check yourself

1.  Two fluids obey the same momentum balance but flow differently through the same tube under the same pressure difference. Which part of the model differs?
2.  In which of the two arteries does the viscous layer fill a larger share of the radius?
3.  Compute the Womersley number of an 8 mm carotid at 1.2 Hz, with $\nu = 3.3\times10^{-6}$ m²/s, on the radius and on the diameter. Which one agrees with the survey?
4.  With the Carreau constants of §2, how far above its high-shear value is the viscosity at 100 s⁻¹, and above which shear rate is it within 10%?
5.  Can a single zero-dimensional compartment predict the delay of the pressure pulse between the two ends of the aorta? Which condition fails?
6.  One paper prints a Carreau exponent of 0.568 and another 0.3568, with the same $\lambda$ and $\mu_0$. What should be checked before either is used, and how large is the difference at 100 s⁻¹?

Answers

1.  The constitutive law, which relates the stress to the rate of deformation. The balance laws are the same for every fluid (§1).
2.  The carotid. The viscous length is 0.66 mm in both, which is 17% of a 4 mm radius and 4% of a 16 mm radius (§4).
3.  6.0 on the radius and 12.1 on the diameter. The surveyed range is 5.66 to 6.46, so the radius agrees (§4).
4.  36% above. It is within 10% only above about 750 s⁻¹ (§2).
5.  No. It has one pressure, so the two ends change together. The segment is not short against the wavelength: 60 cm is 14% of 4.17 m. A chain of short compartments can approximate the delay (§5).
6.  The original fit from which both values were taken, and the values of the other constants used with it. At 100 s⁻¹ the viscosity with 0.568 is 1.65 times the one with 0.3568 (§2).

## References

- Al-Jumaily et al. 2024. Computational Modeling Approach to Profile Hemodynamical Behavior in a Healthy Aorta. https://pmc.ncbi.nlm.nih.gov/articles/PMC11428636/
- Blood flow lecture notes, Warsaw 2005. 6 LECTURE NOTES. http://bluebox.ippt.pan.pl/~tkowale/bf2005/bf2005_book.pdf
- Colebank et al. 2024. REVIEW. https://cheslerlab.org/wp-content/uploads/2024/10/colebank-et-al-2024-guidelines-for-mechanistic-modeling-and-analysis-in-cardiovascular-research.pdf
- Epstein et al. 2015. Reducing the number of parameters in 1D arterial blood flow modeling: less is more for patient-specific simulations. https://pmc.ncbi.nlm.nih.gov/articles/PMC4491523/
- Gao et al. 2015. Parameter estimation in a Holzapfel-Ogden law for healthy myocardium. https://www.maths.gla.ac.uk/~xl/PE-online.pdf
- Kim and Tithof 2025. One-dimensional modeling of blood flow: A comprehensive yet concise review. https://arxiv.org/abs/2508.18484
- Ogden, summer-school chapter. Nonlinear Continuum Mechanics and Modeling the Elasticity of Soft Biological Tissues with a Focus on Artery Walls. https://summerschool.tugraz.at/images/phocadownload/Ogden-Book_Chapter-2016.pdf
- Ramazanli et al. 2025. Modeling Techniques and Boundary Conditions in Abdominal Aortic Aneurysm Analysis: Latest Developments in Simulation and Integration of Machine Learning and Data-Driven Approaches. https://pmc.ncbi.nlm.nih.gov/articles/PMC12108684/
- Shi et al. 2011. Review of Zero-D and 1-D Models of Blood Flow in the Cardiovascular System. https://pmc.ncbi.nlm.nih.gov/articles/PMC3103466/
- Shibeshi and Collins 2005. The Rheology of Blood Flow in a Branched Arterial System. https://pmc.ncbi.nlm.nih.gov/articles/PMC1552100/
- Tzirakis et al. 2023. Classification of Blood Rheological Models through an Idealized Symmetrical Bifurcation. https://www.mdpi.com/2073-8994/15/3/630
- Vijayaratnam et al. 2015. The Impact of Blood Rheology on Drug Transport in Stented Arteries: Steady Simulations. https://pmc.ncbi.nlm.nih.gov/articles/PMC4466567/
- Wajihah and Sankar 2023. A review on non-Newtonian fluid models for multi-layered blood rheology in constricted arteries. https://pmc.ncbi.nlm.nih.gov/articles/PMC9886544/
- Westerhof et al. 2020. Pressure and Flow Relations in the Systemic Arterial Tree Throughout Development From Newborn to Adult. https://pmc.ncbi.nlm.nih.gov/articles/PMC7248228/
- Williamson et al. 2024. Literature Survey for In-Vivo Reynolds and Womersley Numbers of Various Arteries and Implications for Compliant In-Vitro Modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC11319390/
- Čanić et al. 2006. MODELING VISCOELASTIC BEHAVIOR OF ARTERIAL WALLS AND THEIR INTERACTION WITH PULSATILE BLOOD FLOW∗. https://www.math.uh.edu/~canic/hemodynamics/SIAPviscoelastic.pdf
