# Flow and transport of blood

Source: https://xserban.github.io/folia/background/posts/m5-blood-flow-transport/ · Version 0.12 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Nader et al. 2019, Blood is Not a Simple Fluid], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture teaches the fluid mechanics behind models of blood flow: what blood is as a fluid, where the equations of its motion come from, which flows can be calculated by hand, how substances and clots enter, and what a learned flow solver has to respect. It follows one artery with its numbers from the first section to the last. No other lecture is needed beforehand.*

## Introduction

A program that simulates the blood in an artery, and a network that learned to imitate it, both return a velocity and a pressure at every point. Doctors and biologists ask for other things: how strongly the blood rubs at the wall, how long it stays behind a narrowing, how much of a clotting factor reaches an injury. Between the field and the answer stands the mechanics of fluids. Without it, a wrong field is hard to recognise, because it can look smooth and plausible everywhere.

This lecture gives the part of fluid mechanics that is needed to read, estimate, and check such results. It requires calculus and vectors, and no earlier course on fluids. It can be read without the other lectures.

**Running example.** One artery returns in every section: the common carotid artery, which supplies the head and runs along the neck. Ours is an idealised one, a long straight tube, with rounded numbers that we chose.

| Quantity                          | Value                                        |
|:----------------------------------|:---------------------------------------------|
| Width (inner diameter)            | 8 mm, so the radius is 4 mm                  |
| Flow, mean over the beat          | 6 mL per second                              |
| Mean speed over the cross-section | 0.12 m/s                                     |
| Heart rate                        | 1.2 beats per second, so a beat lasts 0.83 s |
| Density of blood                  | 1,060 kg/m³                                  |
| Viscosity of blood                | 3.5 mPa·s, explained in Section 1            |

The artery of the running example. The lectures on modelling of the heart and vessels use the same numbers.

The mean speed is the flow divided by the area of the cross-section. At one place we later narrow it to 4 mm, and at another we fill a gap with a clot.

> **Calculation.** Mean speed: Cross-section: π × (0.4 cm)² = 0.503 cm²; 6 cm³ per second ÷ 0.503 cm² = 11.9 cm/s = 0.12 m/s

Most of the questions can be answered for this artery by hand, at least roughly. The hand calculation does not replace the simulation. It tells which result to expect, and how fine the mesh or how dense the training points must be.

**Outline.** Sections 1 to 3 describe the material: what blood is as a fluid, how its motion is recorded, and which forces act inside it. Section 4 joins them to the equations of motion and explains the unusual part of the pressure. Section 5 introduces the two numbers that tell which terms matter in a given vessel. Sections 6 and 7 solve the two flows that can be calculated completely, the steady and the pulsating flow in a tube. Section 8 turns to the wall shear stress over a beat and the four indices made from it. Section 9 shows how a measured or predicted field is freed from the part that no incompressible flow can have. Sections 10 and 11 follow substances in the blood, in the open vessel and in the thin layer at the wall. Section 12 lets plasma seep through a clot, and Section 13 replaces the vessel by models with few numbers. Section 14 collects what all this requires of a learned flow solver.

## Background: fields, slopes, and units

**In short.** A field gives a number or an arrow at every point. The gradient tells how fast a number changes in each direction, the divergence tells whether more leaves a small region than enters it, and the Laplacian compares a point with its surroundings. Every term of an equation has the same unit, and the unit tells what is balanced.

The lecture uses three operations on fields. Each has a meaning that can be stated without a formula.

- **Gradient.** The pressure $p$ is one number at each point. Its gradient $\nabla p$ is an arrow that points to where the pressure rises fastest, and its length is the rise per metre. Blood is pushed the opposite way, from high to low pressure.
- **Divergence.** The velocity $\mathbf u = (u, v, w)$ is an arrow at each point. Its divergence $\nabla\cdot\mathbf u = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} + \frac{\partial w}{\partial z}$ is the net outflow from a small region, divided by the volume of the region. If it is positive, more leaves than enters.
- **Laplacian.** $\Delta c = \nabla\cdot\nabla c$ adds the second derivatives. It is negative where a value lies above the mean of its close surroundings and positive where it lies below. A quantity that changes in proportion to its Laplacian therefore evens out. Heat, dissolved substances, and, as Section 4 shows, momentum behave in this way.

A **flux** is an amount that passes through an area in a time, for example a mass per square metre and second. A **balance** states that the content of a region changes by what flows in, minus what flows out, plus what is made inside. All equations of this lecture are balances: of volume, of momentum, or of a dissolved substance.

**Units.** Pressure and stress are forces per area, in pascals (Pa). Pressures in the body are given in millimetres of mercury, and 1 mmHg is 133 Pa. A pressure gradient has the unit Pa per metre, which is a force per volume. Flows are given in millilitres per second, and one millilitre is one cubic centimetre. Lengths range from the width of an artery in millimetres to the size of a cell in micrometres (µm, a thousandth of a millimetre).

**Letters.** The pressure gradient that drives the flow is written $G$, the fall of the pressure per metre along the vessel. The lectures on modelling of the heart and vessels write $\Gamma$ for the same quantity. The coordinate along the vessel is $x$, and $r$ is the distance from the axis. Capital $U$ is the mean speed over the cross-section, and $Q$ is the flow.

Checking the unit of every term is the quickest test of an equation. If one term is a force per volume, all of them are.

## 1. Blood as a fluid

**In short.** Blood is plasma crowded with red cells. In vessels much wider than a cell it can be treated as one continuous fluid. The faster neighbouring layers slide past each other, the thinner it becomes, so a constant viscosity is an approximation. The usual constant is the value of fast shear. Its error shrinks gradually as the shear rate rises, and no sharp limit separates right from wrong. Whether it is small enough depends on the quantity asked for.

### Cells in plasma

Blood is a suspension. Its cells float in plasma, a solution of proteins and salts [Nader et al. 2019, Blood is Not a Simple Fluid], and the red cells influence its flow most [Nader et al. 2019, Blood is Not a Simple Fluid]. A red cell is a flat disc with a dent on both sides, 6 to 8 µm wide [Wajihah and Sankar 2023, Components of blood]. Red cells fill 40 to 45% of the volume [Wajihah and Sankar 2023, Components of blood], a share called the haematocrit. Another review gives 7 to 8 µm [Nader et al. 2019, RBC Deformability] for the width. The lecture calculates with 8 µm.

So many cells lie in every drop that nobody follows them one by one. Instead, velocity, pressure, and concentration are treated as smooth fields that have a value at each point. Such a point stands for a small cube, large enough to contain many cells and small enough that the flow hardly changes across it. This is the continuum assumption.

In our artery the assumption is easily met. A cube with edges of 0.1 mm still contains more than 5,000 red cells, at 5 to 6 million per cubic millimetre [Wajihah and Sankar 2023, Components of blood], and 80 such cubes fit across the vessel. About 1,000 red cells would lie side by side from wall to wall. In a laboratory tube of 60 µm, which the lectures on blood clots use, only seven or eight would. There the cells are no longer small, and a single viscosity describes the mixture poorly.

> **Calculation.** Red cells in a cube of 0.1 mm: Volume: 0.1³ = 0.001 mm³; 5 to 6 million per mm³ × 0.001 mm³ = 5,000 to 6,000

> **Calculation.** Red cells side by side: Carotid artery: 8 mm ÷ 8 µm = 1,000; Tube of 60 µm: 60 ÷ 8 = 7.5

**To remember.** Compare the width of the vessel with 8 µm before trusting a model of blood as one fluid. With hundreds of cells across the vessel the assumption is safe. With fewer than about ten, the cells themselves have to be part of the model, or the result needs a warning.

### Shear rate and viscosity

A fluid at rest cannot hold its shape against a sideways pull. It gives way, and it resists only by the speed at which it gives way. The simplest experiment places the fluid between two parallel plates and moves the upper one. The layer at each plate moves with the plate, and the layers between them slide over each other, a motion called Couette flow. The difference in speed between neighbouring layers, divided by their distance, is the shear rate $\dot\gamma$, measured in “per second”. The force that drags the plate, divided by its area, is the shear stress $\tau$. The viscosity $\mu$ is their ratio:

$$
\tau = \mu\,\dot\gamma .
$$

If blood of 3.5 mPa·s fills a gap of 1 mm and the upper plate moves at 1 m/s, the shear rate is 1,000 per second and the shear stress 3.5 Pa. In a vessel the wall takes the part of the resting plate, and the shear rate is the slope of the speed across the vessel. It is largest at the wall and zero on the axis. Whoever wants the friction at a wall therefore needs the slope of the speed there, and not the speed itself.

> **Calculation.** Shear stress between two plates: Shear rate: 1 m/s ÷ 0.001 m = 1,000 per second; 0.0035 Pa·s × 1,000 per second = 3.5 Pa

If the viscosity is the same at every shear rate, the fluid is called Newtonian. Plasma is such a fluid [Nader et al. 2019, Plasma Viscosity], with 1.2 to 1.3 mPa·s at body temperature [Nader et al. 2019, Plasma Viscosity]. Whole blood is not.

### Thinning

At rest and in slow flow, red cells stick together. They form stacks at low shear rates, and faster shear separates them again [Nader et al. 2019, RBC Aggregation]. The stacks, or rouleaux, hinder the sliding of the layers, so slow blood is thick. In fast shear the cells are single, they deform, and they align with the flow, so the blood becomes thinner. This behaviour is called shear thinning. The same blood can have 60 mPa·s at a shear rate of 0.1 per second and 5 or 6 mPa·s at 200 per second [Nader et al. 2019, Blood is Not a Simple Fluid].

Two further properties matter for the reading of numbers. More red cells make the blood thicker: one more point of haematocrit raises the viscosity by an estimated 4% in fast shear [Nader et al. 2019, Effect of Hematocrit], and by more in slow shear. A viscosity therefore belongs to a person as well as to a flow. And the stacks need ten to sixty seconds to form [Kowalewski (ed.) 2005, 2. Blood as a Newtonian Fluid], so blood that is slow for only a part of a beat does not have the time to thicken fully.

### When a constant viscosity is good enough

Published advice differs. One study of a flow model reports that a constant is acceptable only at shear rates above 100 per second [Vijayaratnam et al. 2015, Blood Rheology Models], and refers to earlier work for this. The same study finds that its laws for thinning blood give a nearly constant viscosity above 400 per second [Vijayaratnam et al. 2015, Blood Rheology Models, ‘Blood rheological model equations’]. A volume of lecture notes puts the limit at the wall of the largest vein and concludes that a constant will do for all practical calculations [Kowalewski (ed.) 2005, 2. Blood as a Newtonian Fluid].

These statements contradict each other only if one looks for a threshold. There is none. The laws that describe thinning blood fall smoothly towards a lowest value and never have a corner. A common one, the Carreau law, uses constants printed in the same study with a lowest value of 3.45 mPa·s [Vijayaratnam et al. 2015, Blood Rheology Models, ‘Blood rheological model equations’]. With them, we calculate how far the viscosity lies above this lowest value: 36% at 100 per second, 15% at 400, and 10% only at 750. Someone who accepts an error of a third will say “above 100”, and someone who wants 10% will say “above 750” (Figure 1). These limits belong to a constant equal to the lowest value. A constant chosen for the vessel does better in a limited range: 4.5 mPa·s stays within 10% of the law from about 80 to 310 per second.

> **Calculation.** The Carreau law against its lowest value of 3.45 mPa·s: At 10 per second: 8.98 mPa·s, 160% above; At 100 per second: 4.71 mPa·s, 36% above; At 400 per second: 3.97 mPa·s, 15% above; 10% above is reached at 750 per second

> **Calculation.** A constant of 4.5 mPa·s against the Carreau law: At 80 per second: 4.90 mPa·s, 9% above; At 310 per second: 4.06 mPa·s, 10% below; The constant that gives the wall shear stress of the law in our artery: 0.0035 × 0.57 ÷ 0.42 = 4.8 mPa·s

**Figure 1.** A constant equal to the lowest viscosity becomes better gradually, and the limit follows from the error that one accepts. The curve is the Carreau law for blood, the dashed line its lowest value, and the shaded part the shear rates at which the law stays within the chosen tolerance. *Try:* change the tolerance from 36% to 10%. The limit moves from about 100 to about 750 per second, although the blood is the same. *Simplified:* one published set of constants, without the time that the stacks need and without differences between persons.

In our artery, with steady flow at the mean of 6 mL/s, the shear rate is 119 per second at the wall and falls to zero on the axis. In 70% of the cross-section it lies below 100 per second. A rule that asks for more than 100 per second would thus exclude our artery, one of the larger ones of the body. If the constant of 3.5 mPa·s is replaced by the Carreau law at the same flow, the wall shear stress rises from 0.42 to 0.57 Pa, by 37%.

> **Calculation.** Share of the cross-section with a shear rate below 100 per second: The shear rate rises in proportion to the distance from the axis, up to 119 per second at the wall; 100 ÷ 119.4 = 0.84 of the radius; 0.838² = 70% of the area

> **Calculation.** Thinning blood in our artery, at the same flow: Carreau law, steady flow, solved with a program for the wall shear stress that gives 6 mL/s; 0.57 Pa instead of 0.42 Pa, 37% more

Most of this fault lies in the value of the constant and not in its being constant: 4.8 mPa·s would give the same 0.57 Pa. But this value is known only after the calculation with the law, and it belongs to this width and this flow. A difference of 37% matters if the size of the wall shear stress is the result. It matters little if only the pressure in a large artery is wanted, because friction uses up very little pressure there (Section 6). The question is treated with published comparisons in the lecture on the foundations of blood and tissue (**cm1**, section 3), which comes to the same advice.

Three laws for the viscosity of blood

A fluid whose viscosity depends only on the present shear rate is called *generalised Newtonian*. Each law gives the viscosity as a function of the shear rate $\dot\gamma$, and the laws differ mainly where the blood is slow.

- **Power law:** $\mu = m\,\dot\gamma^{\,n-1}$ with $n < 1$. It has two constants. It is convenient for formulas, but it goes to infinity in blood at rest and to zero in very fast shear, and neither is realistic.
- **Casson law:** $\sqrt{\tau} = \sqrt{\tau_y} + \sqrt{\mu_c\,\dot\gamma}$. Below a small yield stress $\tau_y$ the blood does not flow at all. The yield stress of blood is about 5 mPa [Kowalewski (ed.) 2005, 3.3. Yield Stress and Thixotropy] in one set of notes, about a hundredth of the wall shear stress in our artery.
- **Carreau law:** $\mu = \mu_\infty + (\mu_0 - \mu_\infty)\,[1 + (\lambda\dot\gamma)^2]^{(n-1)/2}$. It falls from $\mu_0 = 56$ mPa·s at rest to $\mu_\infty = 3.45$ mPa·s, with $\lambda = 3.313$ s and $n = 0.3568$ [Vijayaratnam et al. 2015, Blood Rheology Models, ‘Blood rheological model equations’] in the study quoted above. This is the law used in our calculations.

The laws agree in fast shear, because they were fitted to similar measurements there. In slow shear they disagree widely, so a result that depends on slow blood should be calculated with two of them.

What a viscosity law leaves out

A viscosity law knows one thing only, the present shear rate. Blood has at least three properties beyond this.

**Time.** The stacks form and dissolve within seconds. A law reacts at once and therefore thickens the blood too much during the short slow phase of a beat.

**Elasticity.** Deformed cells spring back, so blood returns a little of the work done on it. Fluids with this property are called viscoelastic, and a review counts blood among them [Nader et al. 2019, Blood is Not a Simple Fluid].

**Position of the cells.** Red cells drift towards the axis and leave a thin layer with few cells at the wall when the flow is steady and developed [Vijayaratnam et al. 2015, Blood Rheology Models, ‘Blood rheological model equations’]. In a narrow vessel this layer is a large part of the cross-section, and it lets the core slide more easily. Blood therefore appears thinner in vessels below about 1 mm [Wajihah and Sankar 2023, Blood viscosity]. The effect is named after Fåhraeus and Lindqvist. A law with only one shear rate cannot show it.

A law of thinning blood thus repairs one fault of the constant viscosity and leaves these three.

**To remember.** Ask for a tolerance and not for a threshold. Calculate the largest and the smallest shear rate that matter for your question, and read from a viscosity law how far your constant is from it there. Expect the largest errors where blood stays slow for many seconds, such as in a bulge, in an eddy behind a narrowing, or in a vein.

## 2. Velocity and moving portions

**In short.** A flow is described by the velocity at fixed points, or by the paths of portions of blood. Newton’s law holds for the portions. The material derivative translates it to fixed points. It shows that blood can accelerate although the flow is steady, because it moves to a place with another speed. Blood is practically incompressible, so the divergence of its velocity is zero at every point.

### Two ways to record a flow

An ultrasound probe held at one place records the speed of whatever blood passes there. A cell that is carried along experiences something else: the speeds at all the places on its way. Both records describe the same flow.

The first is called the Eulerian description. It is a field $\mathbf u(\mathbf x, t)$ that gives the velocity at the fixed place $\mathbf x$ at the time $t$. Images, simulations, and most networks work with it. The second is the Lagrangian description. It follows a portion of blood along its path $\mathbf x(t)$, which obeys $\frac{d\mathbf x}{dt} = \mathbf u(\mathbf x(t), t)$. It is needed when the history counts, for example the time that a platelet has spent in fast shear. In a pulsating flow such a path is not the same as a *streamline*, a curve that follows the arrows of the field at one frozen moment. Pictures of simulated flow usually show streamlines.

The two views give different impressions of the same steady flow. In our artery the speed on the axis is twice the mean, 0.24 m/s, and a portion of blood there travels 10 cm in 0.4 s. At nine tenths of the radius the speed is only 0.05 m/s, and the same way takes 2.2 s. A probe at any fixed point sees no change at all, while the ages of the blood leaving the artery at these two places differ fivefold.

> **Calculation.** Time to travel 10 cm along the artery: On the axis: 0.10 m ÷ 0.239 m/s = 0.42 s; At nine tenths of the radius: speed 0.239 × (1 − 0.9²) = 0.045 m/s, so 2.2 s

**To remember.** Decide first whether a question concerns a place or a portion of blood. Wall shear stress belongs to a place. Activation of platelets and the age of the blood depend on a path. If the flow changes in time, the velocity field at one moment cannot answer them.

### Acceleration in a steady flow

Suppose that a portion of blood carries a property $c$, such as its temperature or a concentration. In a short time $dt$ it moves by $\mathbf u\,dt$. The value that it meets changes for two reasons: the field at the old place changes in time, and the portion arrives at a new place. Together,

$$
\frac{Dc}{Dt} = \frac{\partial c}{\partial t} + \mathbf u\cdot\nabla c .
$$

This is the material derivative, the rate of change that a moving portion experiences. The second term is the speed along the path times the slope of the field along the path. It follows from the chain rule applied to $c(\mathbf x(t), t)$.

The same holds for the velocity itself. The acceleration of a portion of blood is

$$
\frac{D\mathbf u}{Dt} = \frac{\partial\mathbf u}{\partial t} + (\mathbf u\cdot\nabla)\mathbf u .
$$

The second term contains the velocity twice. It makes the equations of motion nonlinear, and most of the difficulty of fluid mechanics comes from it.

At one place our artery narrows from 8 to 4 mm within 2 cm. A quarter of the area is left, so the mean speed must rise from 0.12 to 0.48 m/s. The flow may be perfectly steady, and yet each portion of blood is accelerated on its way. If the speed rises evenly along this stretch, then in its middle the acceleration is 5.3 m/s², more than half of the acceleration of free fall. The heartbeat causes much less in the straight part. If the flow swings by 6 mL/s to either side of its mean, the acceleration there reaches 0.90 m/s².

> **Calculation.** Acceleration on the way into the narrow place: Speed rises from 0.119 to 0.477 m/s over 0.02 m; Rise per metre: 0.358 ÷ 0.02 = 17.9 per second; In the middle of the way: speed 0.30 m/s × 17.9 per second = 5.3 m/s²

> **Calculation.** Acceleration by the heartbeat: Mean speed swings by 0.119 m/s in a sine wave with 1.2 beats per second; 2 × π × 1.2 = 7.54 per second; Largest value: 0.119 × 7.54 = 0.90 m/s²

“Steady” means that nothing changes at a fixed place, and not that nothing accelerates. Where a vessel changes its width or direction, forces act even if the flow is constant.

### Volume is preserved

Mass is neither made nor lost. If blood flows out of a small region faster than it flows in, the density inside must fall. The balance of mass is

$$
\frac{\partial\rho}{\partial t} + \nabla\cdot(\rho\,\mathbf u) = 0 .
$$

Liquids hardly change their density. The changes caused by the motion itself are about the square of the ratio between the speed of the flow and the speed of sound, about 1,500 m/s in water [Tong, Fluid Mechanics ch. 1–2, Incompressible Fluids]. For our artery this is a few parts in a hundred million. The density can therefore be taken as constant and leaves the equation:

> **Calculation.** Is blood compressed by its own motion?: Highest speed ÷ speed of sound: 0.24 ÷ 1,500 = 0.00016; Relative change of density, about the square of this: 3 in 100 million

$$
\nabla\cdot\mathbf u = 0 .
$$

This is the condition of incompressibility. It says that the net outflow from every region is zero, however small the region is. Two consequences are used throughout the lecture. In a rigid tube the flow $Q$ is the same through every cross-section, so half the area means twice the speed. And the three components of the velocity are not independent of each other. If blood speeds up along the vessel, it must also move towards the axis.

In the narrowing stretch of our artery, the speed rises along the axis by 18 per second, that is, by 18 m/s for each metre. The flow inwards has to compensate this exactly, with 9 per second in each of the two directions across. A field that shows the rise along the vessel and no motion inwards cannot be a flow of blood, however plausible it looks.

> **Calculation.** Flow inwards that belongs to the rise in speed: Along the artery: + 18 per second; In each of the two directions across: − 9 per second; Sum: 0

A real artery is elastic. It stores blood while the pressure rises, so the flow through two cross-sections can differ at the same moment. This does not contradict the condition above. The blood in it keeps its volume, and the vessel becomes wider. Section 13 uses this storage.

Volume of a moving portion, and the link to solid mechanics

This box connects the divergence with the factor $J$ of solid mechanics, for readers who know the deformation of solids (**M6**, section 1). Follow a small portion of blood from its place $\mathbf X$ at the start to its place $\mathbf x$ now. The matrix of the derivatives $\partial\mathbf x/\partial\mathbf X$ has a determinant $J$, the present volume divided by the volume at the start. For a short time $dt$, the portion is mapped by $\mathbf x + \mathbf u\,dt$, whose matrix is $I + \nabla\mathbf u\,dt$. Its determinant is $1 + (\nabla\cdot\mathbf u)\,dt$, apart from terms with $dt^2$. Therefore

$$
\frac{DJ}{Dt} = J\,\nabla\cdot\mathbf u .
$$

The divergence is the relative rate at which the volume of a portion grows. If it is zero everywhere, $J = 1$ for all times. “Zero divergence” in a fluid and “$J = 1$” in a tissue that keeps its volume are the same statement, once as a rate and once as a total.

Fluids are described by rates and solids by totals, because a fluid forgets its shape at the start.

**To remember.** The condition $\nabla\cdot\mathbf u = 0$ holds at every point and at every moment. It is the simplest test of any measured, simulated, or learned velocity field, because it needs no pressure, no viscosity, and no boundary conditions. It needs all three components in space: a right field cut to one plane can fail. Passing it does not show that the field is right.

## 3. Stress

**In short.** Stress is a force per area, and in a fluid it depends on the direction of the surface on which it acts. A matrix, the stress tensor, turns the direction of a surface into the force on it. In blood with a constant viscosity it has two parts: the pressure, which pushes equally on every surface, and the friction, which follows from the rate at which the blood is deformed. At a resting wall the friction is the wall shear stress.

### From a direction to a force

One shear stress was enough for the two plates of Section 1, because only one surface and one direction mattered. Inside a flow, a surface can be drawn in any direction. Imagine a small flat cut through the blood at one point. The blood on one side acts on the blood on the other side with a force, and this force, divided by the area of the cut, is called the traction $\mathbf t$. If the cut is turned, the traction changes, in size and in direction.

The direction of the cut is given by the arrow $\mathbf n$ of length one that stands at right angles to it. A balance of forces on a very small tetrahedron shows that the traction depends on $\mathbf n$ in the simplest possible way, by a matrix:

$$
\mathbf t = \boldsymbol\sigma\,\mathbf n .
$$

The matrix $\boldsymbol\sigma$ is the Cauchy stress, or stress tensor. To readers who know arrays, a tensor may be only a block of numbers. Here it is a rule: a direction goes in, a force per area comes out. The nine numbers are the form this rule takes for chosen axes. With other axes the numbers change, and the force on a given cut does not. An array of nine arbitrary numbers, such as the pixels of a small image, has no such meaning. In a program the rule is one matrix product, `t = sigma @ n`, evaluated at each point.

Balance of the turning forces on a small cube requires that the matrix is symmetric. Six of the nine numbers are therefore independent in space, and three in a plane.

A single number for “the stress” in a flow therefore hides a choice of surface, and the choice has to be named.

### Pressure and friction

In a fluid at rest, every cut feels the same push at right angles to it, the pressure $p$. The traction is $-p\,\mathbf n$, and the matrix is $-p$ times the unit matrix $I$. The minus sign says that pressure pushes and does not pull.

In a moving fluid friction is added. It depends on how fast the blood is being deformed, and not on how fast it moves or turns as a whole. The rate of deformation is the symmetric part of the matrix of all velocity slopes, the strain-rate tensor

$$
\dot{\boldsymbol\varepsilon} = \tfrac12\left(\nabla\mathbf u + (\nabla\mathbf u)^{\mathsf T}\right).
$$

Blood that rotates like a wheel has slopes of the speed, but its symmetric part is zero. No layer slides over another, and no friction arises. For a fluid with one viscosity the stress is

$$
\boldsymbol\sigma = -p\,I + 2\mu\,\dot{\boldsymbol\varepsilon} .
$$

**Between the two plates** of Section 1, with $x$ along the plates and $y$ across, this gives

$$
\boldsymbol\sigma = \begin{pmatrix} -p & \tau \\ \tau & -p \end{pmatrix}, \qquad \tau = \mu\dot\gamma = 3.5\ \text{Pa}.
$$

For a cut parallel to the plates, $\mathbf n = (0, 1)$, the traction is $(\tau, -p)$: a drag along the cut and the push of the pressure. For a cut at 45 degrees, $\mathbf n = (1, 1)/\sqrt2$, the friction part has the same size of 3.5 Pa, but it now pulls straight outwards. On the other diagonal it pushes straight inwards. The same shear flow therefore drags along one cut, stretches along one diagonal, and squeezes along the other (Figure 2). A red cell in this flow is stretched along the first diagonal and squeezed along the second.

> **Calculation.** The matrix times three directions, with p left out and τ = 3.5 Pa: Matrix with the rows (0, 3.5) and (3.5, 0); Direction (0, 1): force (3.5, 0), along the cut; Direction (0.71, 0.71): force (2.5, 2.5), of size 3.5, outwards at right angles to the cut; Direction (0.71, −0.71): force (−2.5, 2.5), of size 3.5, inwards

**Figure 2.** One matrix gives a drag, a pull, or a push, depending on the direction of the cut. The thick line is a cut through blood in shear, and the thin arrow gives its direction. The coloured arrow is the friction per area that the blood on the side of the thin arrow exerts across the cut. The pressure is left out. *Try:* turn the cut from 45 to 0 degrees. The force keeps its size of 3.5 Pa, but it changes from a pull at right angles to the cut to a drag along it. At 135 degrees it is a push. *Simplified:* a plane flow between two plates with 1,000 per second.

Friction follows from the deformation, and pressure does not. A model that is asked for forces has to return both, and its slopes of the velocity have to be right.

### At the wall

At the wall of a vessel both parts have a clear meaning. Blood sticks to the wall, so the velocity is zero there and stays zero along it. Only the slope across the wall is left, and because the divergence is zero, it concerns only the speed along the wall. The pressure then acts exactly at right angles to the wall, and the friction exactly along it. The size of the friction is the wall shear stress

$$
\tau_w = \mu\,\frac{\partial u_t}{\partial y}\Big|_{\text{wall}},
$$

with the speed $u_t$ along the wall and the distance $y$ from it. In general it is an arrow in the plane of the wall. It acts on the innermost cells of the artery, which respond to it.

The two forces differ enormously in size. The pressure in our artery is about 100 mmHg, or 13,000 Pa. The wall shear stress of the mean flow is 0.42 Pa (Section 6), about 30,000 times smaller. The pressure stretches the wall, whereas the friction is far too weak for this. It matters as a signal to the cells and as a sign of slow or fast flow near the wall.

> **Calculation.** Pressure and friction at the wall: Pressure: 100 mmHg × 133.3 = 13,330 Pa; Wall shear stress: 0.42 Pa; Ratio: about 32,000

A small wall shear stress is hard to obtain. It has to be found from the slope of a velocity that itself goes to zero, at the place where images are blurred and meshes are coarse. Section 14 shows what this means for a learned field.

Components, symmetry, and the shear rate in three dimensions

This box gives the forms that appear in papers and programs. With $\mathbf u = (u, v, w)$, two typical entries of the friction part $2\mu\dot{\boldsymbol\varepsilon}$ are

$$
2\mu\,\frac{\partial u}{\partial x} \quad\text{(on the diagonal)}, \qquad \mu\left(\frac{\partial u}{\partial y} + \frac{\partial v}{\partial x}\right) \quad\text{(beside it)}.
$$

**Why symmetric.** The entry beside the diagonal in row $x$ and column $y$ is the force along $x$ on the faces of a small cube that point along $y$. If it differed from the entry in row $y$ and column $x$, the two pairs of forces would turn the cube. The turning force shrinks with the third power of its edge, but the resistance of its mass to turning shrinks with the fifth. A tiny cube would spin infinitely fast. The two entries are therefore equal.

**One shear rate from a matrix.** A viscosity law needs one number $\dot\gamma$ in a flow with nine slopes. The usual choice is

$$
\dot\gamma = \sqrt{2\,\dot{\boldsymbol\varepsilon} : \dot{\boldsymbol\varepsilon}},
$$

the square root of twice the sum of the squares of all nine entries. Between two plates the only entries are $\dot\gamma/2$, twice, and the formula returns $\dot\gamma$. It does not depend on the choice of axes. This invariance [Kowalewski (ed.) 2005, 1.1. Mathematical Model of a Viscous Incompressible Flow] is what makes it usable in a law for the material.

**The mean of the diagonal.** The entries on the diagonal of $\dot{\boldsymbol\varepsilon}$ add up to $\nabla\cdot\mathbf u = 0$. The mean of the diagonal of $\boldsymbol\sigma$ is therefore exactly $-p$.

Programs differ in two details: whether the factor 2 stands under the root, and whether the friction is written with $\mu$ or $2\mu$. Formulas taken from two papers easily differ by this factor.

**To remember.** At the wall, the size of the friction is viscosity times slope. Before comparing two values of the wall shear stress, ask how far from the wall each slope was taken.

## 4. The equations of motion and the pressure

**In short.** Newton’s law for each portion of blood, together with the preserved volume, gives the Navier-Stokes equations. Mass times acceleration equals the push of the pressure gradient plus the friction between layers. In an incompressible flow the pressure has no law of its own. At every moment it takes the values that keep the divergence at zero, and in a rigid vessel only its differences act. The motion is determined once the state at the start and the conditions at the walls, inlets, and outlets are given.

### Newton’s law for a small cube of blood

Consider a small cube of blood that moves with the flow. Its mass per volume is $\rho$, and its acceleration is the material derivative of Section 2. The forces on it come from the stress on its six faces. If the stress on opposite faces were equal, the forces would cancel. Only the *change* of the stress across the cube is left, and per volume this is the divergence of the stress tensor:

$$
\rho\,\frac{D\mathbf u}{Dt} = \nabla\cdot\boldsymbol\sigma .
$$

Now the stress of Section 3 is inserted. The divergence of $-p\,I$ is $-\nabla p$. For a constant viscosity the divergence of $2\mu\dot{\boldsymbol\varepsilon}$ is $\mu\,\Delta\mathbf u$, because the other part contains $\nabla\cdot\mathbf u$ and vanishes. The result is the Navier-Stokes equations:

$$
\rho\left(\frac{\partial\mathbf u}{\partial t} + (\mathbf u\cdot\nabla)\mathbf u\right) = -\nabla p + \mu\,\Delta\mathbf u, \qquad \nabla\cdot\mathbf u = 0 .
$$

From left to right, the terms are the change in time, the acceleration by moving to another place, the push of the pressure gradient, and friction. Each is a force per volume. If the viscosity changes with the shear rate, the last term stays in the longer form $\nabla\cdot(2\mu\dot{\boldsymbol\varepsilon})$. The weight of the blood can be included in $p$. It matters for the pressure in the legs of a standing person and hardly for the flow.

The friction term has the form of the diffusion of heat. It spreads momentum from fast to slow regions [Tong, Fluid Mechanics ch. 3, Viscosity Causes Di↵usion of Momentum]. The coefficient of this spreading is $\nu = \mu/\rho$, the kinematic viscosity. For our blood it is 3.3 × 10⁻⁶ m²/s.

The sizes of the terms can be compared in our artery. The friction of the mean flow amounts to 209 Pa per metre, as Section 6 derives. The swing of the speed by the heartbeat requires up to 954 Pa per metre, and the way into the narrow place about 5,700. At most moments of the beat, the pressure gradient in a large artery therefore mainly accelerates or slows down blood, and friction takes the smaller part. Over a whole beat in a straight piece the acceleration cancels, and the mean pressure loss is due to friction alone.

> **Calculation.** The terms in our artery, in Pa per metre: Friction of the mean flow: 209; Swing of the speed: 1,060 × 0.90 = 954; Way into the narrow place: 1,060 × 5.3 = 5,660

When a simulated flow surprises, it helps to ask which of the four terms is large at that place.

### What the pressure does

The equations determine the velocity step by step: the first one says how $\mathbf u$ changes in time. For the pressure nothing comparable exists. No equation contains $\partial p/\partial t$. The pressure appears only through its gradient, and the second equation does not contain it at all.

Its task is hidden in this gap. Suppose that at some moment friction and the motion itself are about to push blood into a small region from all sides. The volume cannot shrink. The pressure in the region rises, at once, until its gradient drives as much blood out as is pushed in. The pressure is whatever is needed to keep $\nabla\cdot\mathbf u = 0$. In an incompressible model this adjustment takes no time, and it reaches the whole vessel at once. In reality it travels at the speed of sound, or, in an elastic artery, at the much lower speed of the pulse wave.

Three consequences follow.

- **Only differences count.** If the same number is added to $p$ everywhere, the motion in a rigid vessel does not change. The level is set by a condition at an outlet, or it stays free, at each moment anew. If it is free, two fields of the pressure may be compared only after this constant has been removed. In an elastic vessel the level matters, because it decides the width.
- **The pressure follows from the velocity.** If the velocity is known everywhere and at all times, the first equation gives $\nabla p$, and with it $p$ up to a constant. This is how pressure differences are calculated from flow images. The second derivatives in the friction term make the result sensitive to noise.
- **The pressure joins all points of the vessel.** A change at one place acts everywhere at once. Simulation programs therefore spend much of their time on the pressure.

**To remember.** Inside the vessel, treat the pressure of an incompressible flow as an answer: it takes the values that keep the divergence at zero. Only at the openings can it be prescribed. Ask of a method how it finds the pressure, and of two pressures where each one is set to zero.

### Conditions at walls, inlets, and outlets

The equations hold in every vessel. What distinguishes one flow from another is stated at the edges and at the start.

- **At a wall** the blood has the velocity of the wall, which is zero for a rigid one. This no-slip condition does not follow from the equations. It is added because experiments support it in most cases [Tong, Fluid Mechanics ch. 3, Section 3.2.1 The No-Slip Boundary Condition].
- **At an inlet** the velocity is prescribed at every point of the cross-section. Usually only the flow has been measured, and the profile is assumed.
- **At an outlet** neither velocity nor pressure is known, because both depend on the vessels behind it. Common choices are zero traction, a given pressure, or a short model of the vessels that were cut off (Section 13).
- **At the start** a velocity field without divergence is needed. For a periodic beat, several beats are calculated until the start is forgotten.

The outlets deserve the most attention. In a branching vessel they decide how the flow is divided, and no refinement of the mesh repairs a wrong choice. The lecture on three-dimensional flow treats this in detail (**cm5**, section 1).

**To remember.** Read the conditions at the inlets and outlets before the results. Together with the shape of the vessel they carry the information about the person, whereas the equations are the same for everybody.

An equation for the pressure alone

The statement that the pressure enforces the preserved volume can be made exact. Take the divergence of the first Navier-Stokes equation. The divergence of $\partial\mathbf u/\partial t$ and that of $\Delta\mathbf u$ vanish, because $\nabla\cdot\mathbf u = 0$. What remains is

$$
\Delta p = -\rho\,\nabla\cdot\big((\mathbf u\cdot\nabla)\mathbf u\big).
$$

This is a Poisson equation. It contains no time, so at each moment the pressure is fixed by the velocity at the same moment. A change of the velocity at one place changes the pressure everywhere at once. The equation needs a condition at the edges, usually on the slope of $p$, and then it determines $p$ up to a constant.

In a straight tube with a flow along $x$ only, the right side is zero. The pressure then falls linearly, as Section 6 uses.

A program or a network that treats velocity and pressure separately needs a step that joins them, and it is usually a form of this equation.

A flow for testing programs: the Taylor-Green vortex

Few flows with all four terms of the equation can be written down. One of them is a pattern of square eddies in a plane, the Taylor-Green vortex. With $k = \pi/a$ for eddies of the width $a$,

$$
u = U\sin kx\,\cos ky\;e^{-2\nu k^2 t}, \qquad v = -U\cos kx\,\sin ky\;e^{-2\nu k^2 t},
$$

$$
p = \frac{\rho U^2}{4}\,(\cos 2kx + \cos 2ky)\;e^{-4\nu k^2 t} .
$$

The divergence is zero, because $\partial u/\partial x$ and $\partial v/\partial y$ cancel. The pressure gradient balances the acceleration by motion, and friction balances the change in time. Eddies of blood 1 mm wide lose most of their speed within a fiftieth of a second.

> **Calculation.** Decay of eddies 1 mm wide: 2 × ν × (π ÷ 0.001 m)² = 65 per second; The speed falls to 37% in 1 ÷ 65 s = 15 ms

The example tests a solver or a network for the divergence, for the friction, and for the pressure up to its free constant. It has no walls, so it says nothing about the wall shear stress.

#### The pressure as a Lagrange multiplier (research level)

In optimisation, a constraint is enforced by a Lagrange multiplier, an extra unknown whose value is the force that keeps the solution on the constraint. The pressure has this role. For very slow flow, without the two terms on the left, this can be shown in a few lines.

Among all velocity fields without divergence that satisfy the conditions at the walls, slow flow minimises the rate at which friction turns work into heat, here without further forces. The integral below is half of this rate, which has the same minimum:

$$
\min_{\mathbf u}\ \int \mu\,\dot{\boldsymbol\varepsilon}:\dot{\boldsymbol\varepsilon}\;dV \quad\text{subject to}\quad \nabla\cdot\mathbf u = 0 .
$$

Add the constraint with a multiplier $p(\mathbf x)$ and look for a stationary point of

$$
\mathcal L(\mathbf u, p) = \int \big(\mu\,\dot{\boldsymbol\varepsilon}:\dot{\boldsymbol\varepsilon} - p\,\nabla\cdot\mathbf u\big)\,dV .
$$

Change $\mathbf u$ by a small field $\delta\mathbf u$ that vanishes at the walls. The change of $\mathcal L$ is $\int (2\mu\,\dot{\boldsymbol\varepsilon}:\nabla\delta\mathbf u - p\,\nabla\cdot\delta\mathbf u)\,dV$. Integration by parts moves the derivatives away from $\delta\mathbf u$ and gives $-\int \delta\mathbf u\cdot(\mu\Delta\mathbf u - \nabla p)\,dV$. It vanishes for every $\delta\mathbf u$ only if

$$
\mu\,\Delta\mathbf u = \nabla p,
$$

the equation of slow flow. The multiplier of the constraint is the pressure. It is a field and not a single number because the constraint holds at every point.

For readers from machine learning, this explains a difference between two ways of training. A penalty adds the square of the divergence to the quantity that is minimised, with a finite weight. In the problem above, without a pressure, some divergence then always remains. In a network that also returns the pressure, all terms of the loss could vanish together, and divergence remains for other reasons, for example because the training is incomplete, the network is too limited, or the data contradict the equations. The second way is a multiplier, which is adjusted until no divergence remains. The pressure is its physical form.

A penalty on the divergence is thus not the same thing as the pressure. Wherever the other terms cannot all be satisfied, a finite weight trades a little volume for a smaller loss elsewhere.

## 5. Two numbers that sort flows

**In short.** Two ratios tell which terms of the equations matter in a vessel. The Reynolds number compares the acceleration by motion with friction. The Womersley number compares the radius of the vessel with the distance over which friction can follow the heartbeat. Each needs its speed, length, and rate to be stated. At constant viscosity, rigid vessels with the same shape, conditions, and numbers have the same flow, apart from the scale. In large arteries inertia dominates, and in vessels thinner than a tenth of a millimetre friction decides nearly everything.

### Reynolds number

The acceleration by motion is of the size $\rho U^2/D$, and the friction of the size $\mu U/D^2$. Their ratio is the Reynolds number

$$
\mathrm{Re} = \frac{\rho U D}{\mu} = \frac{UD}{\nu} .
$$

If it is small, friction rules, and the flow follows the shape of the vessel closely. If it is large, blood keeps its direction, leaves the wall behind a narrowing, and forms eddies. In a straight tube the flow stays orderly up to about 2,000. Behind narrowings, the order is lost at much lower values.

In our artery the mean Reynolds number is 289. At the peak of the beat, with 12.4 mL/s, it is 598. This peak belongs to the beat that the lectures on modelling use for the same artery. Sections 7 and 8 replace the beat by a single sine wave, which reaches 12 mL/s.

> **Calculation.** Reynolds number of the carotid artery: Kinematic viscosity: 0.0035 ÷ 1,060 = 3.30 millionths of a m²/s; Mean flow: 0.119 × 0.008 ÷ 0.0000033 = 289, with unrounded values; Peak flow of 12.4 mL/s: 0.25 m/s, so 598

The definition contains choices. Some authors insert the radius for the width, the peak for the mean speed, or the speed on the axis for the mean over the cross-section. Each choice changes the value by a factor of about two. A review reports that the mean Reynolds number is typically three to four times smaller than the peak [Williamson et al. 2024, ¶81]. In our gentle beat the factor is only 2.1.

**To remember.** A Reynolds number without its speed and its length is not usable. Convert it to your own definition before comparing.

### Womersley number

Every heartbeat pushes the blood forwards and slows it again. At the wall it cannot follow, and friction carries this hold inwards. The distance over which friction can follow the beat is

$$
\delta = \sqrt{\nu/\omega}, \qquad \omega = 2\pi \times \text{beats per second}.
$$

This follows from units and from the spreading of momentum: something that diffuses with the coefficient $\nu$ covers in a time $1/\omega$, about a sixth of a beat, a distance of about $\sqrt{\nu/\omega}$. We call $\delta$ the reach of friction. The Womersley number counts how many of these distances fit into the radius:

$$
\mathrm{Wo} = \frac{R}{\delta} = R\sqrt{\frac{\omega}{\nu}} .
$$

In our artery the reach of friction is 0.66 mm, and the radius is 4 mm. The Womersley number is 6.0. The braked layer at the wall has time to follow the push and the pull of the heart. The core does not. Section 7 calculates the result.

> **Calculation.** Reach of friction and Womersley number: Angular frequency of the beat: 2 × π × 1.2 = 7.54 per second; √(0.0000033 ÷ 7.54) = 0.66 mm; 4 ÷ 0.66 = 6.0

If the number is below about 1, friction covers the whole cross-section all the time. The flow then follows the pressure gradient without delay, and the formulas for steady flow hold at every moment. Such a flow is called quasi-steady. The number rises with the width and only with the square root of the heart rate, so the width decides.

In a vessel much narrower than the reach of friction, steady formulas hold at every moment of the beat. In a wider vessel they give too large a swing of the flow for a given pressure gradient, clearly so from a radius of about twice this reach on. For a measured flow they give too small a swing of the friction, by a tenth at three times the reach and by more in wider vessels. In a long straight tube the mean over the beat stays right, if the direction of the friction is counted. At a narrowing or a branch of a large artery, the loss of pressure grows roughly with the square of the flow. The loss calculated from the mean flow is then smaller than the mean loss, and a steady formula need not hold at each moment either.

### Scaled flows

Two rigid vessels with the same shape, the same conditions, a constant viscosity, and the same Reynolds and Womersley numbers have the same flow, apart from the scale. This allows experiments with enlarged models and other fluids, and it allows a network to be trained on scaled data. The condition at the outlets has to be scaled as well.

The Strouhal number, and the equation without units

A third ratio compares the two kinds of acceleration with each other. The change in time is of the size $\rho\,\omega U$ and the acceleration by motion of the size $\rho U^2/D$. Their ratio is the Strouhal number

$$
\mathrm{St} = \frac{\omega D}{U} = \frac{4\,\mathrm{Wo}^2}{\mathrm{Re}} .
$$

It contains nothing new, because it follows from the other two. Some papers write the beats per second in place of $\omega$, which makes the value 6.3 times smaller. In our artery it is 0.51 with the mean speed and 0.24 with the speed at the peak of the beat. Where the vessel changes over a distance of one width, as in a narrowing or a branch, the acceleration by motion is then the larger part. In the straight part it vanishes, and the change in time is all that is left.

> **Calculation.** Strouhal number: With the mean speed: 7.54 × 0.008 ÷ 0.119 = 0.51; With the mean speed at the peak of the beat: 7.54 × 0.008 ÷ 0.247 = 0.24

With the three numbers, the equation can be written without units. Speeds are divided by $U$, lengths by $D$, times by $1/\omega$, and the pressure by $\rho U^2$:

$$
\mathrm{St}\,\frac{\partial\mathbf u}{\partial t} + (\mathbf u\cdot\nabla)\mathbf u = -\nabla p + \frac{1}{\mathrm{Re}}\,\Delta\mathbf u .
$$

Only two numbers are left in the equation, because St follows from Re and Wo. This is the reason why two vessels with the same numbers can have the same flow.

### Four vessels

| Vessel                               | Width   | Flow              | Reynolds number | Womersley number | What follows                                                              |
|:-------------------------------------|:--------|:------------------|:----------------|:-----------------|:--------------------------------------------------------------------------|
| Main artery behind the heart (aorta) | 32 mm   | 84 mL/s           | 1,012           | 24               | inertia everywhere but in a thin layer                                    |
| Carotid artery of the example        | 8 mm    | 6 mL/s            | 289             | 6.0              | inertia in the core, friction near the wall                               |
| Small artery                         | 2 mm    | 0.1 mL/s          | 19              | 1.5              | friction rules in the straight part, inertia counts at bends and branches |
| Laboratory tube for clots            | 0.06 mm | 1.3 µL per minute | 0.14            | 0.045            | friction only, steady at every moment                                     |

Four vessels with one heart rate of 1.2 per second and one viscosity, mean flows, our calculation. The first two are vessels of the lectures on modelling, the third has round values that we chose, and the last is a tube from an experiment used in the lectures on clots.

The numbers of the table and of Figure 3 follow from width and flow alone. The two extremes have names. If both numbers are small, the left side of the equation drops out, and $\nabla p = \mu\,\Delta\mathbf u$ remains, the equation of Stokes flow. It is linear and has no memory: at each moment the flow is determined by the present push. If the Reynolds number is large, one may be tempted to drop the friction, which gives the Euler equations. They describe the core well, but they cannot satisfy the no-slip condition. The friction does not disappear with a large number. It withdraws into a thin layer at the wall, and the wall shear stress is decided there.

> **Calculation.** The four vessels of the table: 32 mm and 84 mL/s: speed 104 mm/s, Reynolds 1,012, Womersley 24.2; 8 mm and 6 mL/s: speed 119 mm/s, Reynolds 289, Womersley 6.0; 2 mm and 0.1 mL/s: speed 32 mm/s, Reynolds 19, Womersley 1.5; 0.06 mm and 1.3 µL per minute: speed 7.7 mm/s, Reynolds 0.14, Womersley 0.045

**Figure 3.** Vessels of the same body lie in different regimes. Each point is a vessel of the table. To the right the motion of the blood matters more, and upwards the heartbeat matters more. *Try:* set a width and a flow of your own. At a fixed flow, a wider vessel moves up and to the left, because its blood is slower. *Simplified:* mean flow, constant viscosity, and one heart rate.

**To remember.** Before choosing a model, compare the radius with 0.7 mm, the reach of friction at a normal heart rate, and calculate Re. Radius below 0.7 mm: steady formulas hold at each moment in a straight tube. If Re is small as well, the equations of slow flow are enough everywhere. Both numbers large: the full equations are needed, with fine cells at the wall.

## 6. Steady flow in a tube

**In short.** In a long straight tube with a steady flow and constant viscosity, the profile is a parabola, and everything follows from width, flow, and viscosity. At a given flow, the pressure loss rises with the fourth power of a smaller width and the wall shear stress with the third. The balance of forces behind the wall shear stress holds for every viscosity law. In a large artery the parabola is rarely complete, because it needs a long entrance. In a narrow place it hardly forms at all.

### The parabola

Consider a long straight tube of radius $R$ in which the flow no longer changes along the way. No portion of blood is accelerated, so the forces on it cancel. Take a cylinder of blood around the axis, with radius $r$ and length $L$. The pressure falls by $G$ per metre and pushes on its two ends with the net force $\pi r^2\,G L$. The friction on its side holds it back with $2\pi r L\,\tau$. Both are equal, and therefore

$$
\tau(r) = \frac{G\,r}{2} .
$$

The shear stress rises in a straight line from zero on the axis to its largest value at the wall, $\tau_w = GR/2$. No viscosity was used. The result holds for constant viscosity, for thinning blood, and for any other fluid, as long as the tube is long and the flow steady. It can therefore test whether a program balances its forces, but not whether its viscosity law is right, because a wrong law passes as well. For the law, one compares the flow that belongs to this pressure gradient.

The viscosity enters with the next step. With $\tau = -\mu\,du/dr$ and constant $\mu$, the slope is $du/dr = -Gr/(2\mu)$. The speed is zero at the wall, and integration from there gives

$$
u(r) = \frac{G}{4\mu}\,(R^2 - r^2) .
$$

This is the parabola of Poiseuille flow. Summing the speed over rings of area $2\pi r\,dr$ gives the flow, and dividing by the cross-section gives the mean speed:

$$
Q = \frac{\pi R^4 G}{8\mu}, \qquad U = \frac{Q}{\pi R^2} = \tfrac12\,u(0), \qquad \tau_w = \frac{4\mu Q}{\pi R^3} = \frac{8\mu U}{D} .
$$

In our artery the mean flow requires a pressure gradient of 209 Pa per metre. Over 10 cm this is only 0.16 mmHg, very little beside a pressure of 100 mmHg. The wall shear stress is 0.42 Pa, and both ways of calculating it agree.

> **Calculation.** Pressure gradient of the steady flow: 8 × 0.0035 × 0.000006 ÷ (π × 0.004⁴) = 209 Pa per metre; Over 10 cm: 21 Pa = 0.16 mmHg

> **Calculation.** Wall shear stress of the steady flow: 4 × 0.0035 × 0.000006 ÷ (π × 0.004³) = 0.42 Pa; The same from the balance of forces: 209 × 0.004 ÷ 2 = 0.42 Pa

**To remember.** In a long tube with steady flow, $\tau_w = GR/2$ holds for every fluid, and $\tau_w = 4\mu Q/(\pi R^3)$ only for a constant viscosity. Say of every comparison whether the pressure gradient or the flow was kept the same. In a short throat both formulas lose their basis.

### The third and the fourth power

The formulas are most useful as comparisons. At the same flow and viscosity, the pressure loss per length is proportional to $1/R^4$ and the wall shear stress to $1/R^3$. In a tube of half the width, the pressure falls 16 times as fast, and the wall shear stress is eight times as large.

This has a consequence for studies that take the width from images and the flow from elsewhere. If the width of our artery is measured as 7 mm in place of 8, the calculated wall shear stress rises by half, from 0.42 to 0.62 Pa. An error of one millimetre in the width, about one voxel of a coarse image, can thus change the result more than the choice between the constant and the Carreau law (37%, Section 1). If the mean speed is measured in place of the flow, the same error adds only 14%, and if the pressure gradient is given, it lowers the result by 12%.

> **Calculation.** One millimetre less in the width, at the same flow: (8 ÷ 7)³ = 1.49; 0.42 × 1.49 = 0.62 Pa

> **Calculation.** 7 mm in place of 8, with something else given: Same mean speed: 8 ÷ 7 = 1.14, so 0.48 Pa; Same pressure gradient: 7 ÷ 8 = 0.875, so 0.37 Pa

**To remember.** At a given flow, an uncertainty of the width enters the wall shear stress three times over, and at a given mean speed once. Ask first how the width was measured, and whether the flow or the speed was.

### The entrance

The parabola does not exist from the start. If blood enters a tube with the same speed everywhere, it is stopped at the wall, and the braked layer grows inwards. In our calculation for steady flow, the speed on the axis comes within 1% of its final value after the entrance length

$$
L_e \approx 0.056\,\mathrm{Re}\,D .
$$

In our artery this is 16 widths, or 13 cm. Carotid arteries are shorter. A set of lecture notes concludes for the same artery that the steady flow never becomes fully developed [Kowalewski (ed.) 2005, 2.1.1. Fully Developed Flow].

> **Calculation.** Entrance length: 0.056 × 289 = 16 widths; 16.2 × 0.8 cm = 13 cm

The wall shear stress reaches its final value earlier than the profile does. The lecture on idealised flow calculates it along the entrance (**cm4**, section 4). In small vessels the entrance is short, but it does not vanish. The formula holds for Reynolds numbers well above 10. At smaller ones the profile still needs about half a width to become a parabola, which is 30 µm in the laboratory tube of 60 µm.

**To remember.** Before applying the parabola, compare 0.056 Re D with the length of the straight piece. In large arteries the piece is usually shorter, and the formulas give only the size. In vessels below about 1 mm the entrance hardly matters, but there the viscosity depends on the width (Section 1).

### A narrow place

A narrowing of an artery is called a stenosis. Its degree is ambiguous: a vessel narrowed to half its width keeps a quarter of its area. “50%” and “75%” can mean the same vessel, so the lecture names the width.

Our artery is narrowed from 8 to 4 mm. At the mean flow the speed rises fourfold, from 0.12 to 0.48 m/s. The energy for this comes from the pressure, which falls by about 0.8 mmHg. Behind the narrow place the jet mixes with slow blood. A part of the pressure returns, and 0.5 mmHg are lost for good. At the flow of the peak, the loss is about four times as large, because it grows with the square of the speed.

> **Calculation.** The narrow place at the mean flow: Half the width: a quarter of the area, so 4 × 0.12 = 0.48 m/s; Fall of the pressure by the rise in speed: ½ × 1,060 × (0.477² − 0.119²) = 113 Pa = 0.8 mmHg; Lost for good: ½ × 1,060 × (0.477 − 0.119)² = 68 Pa = 0.5 mmHg; Friction of a finished parabola over 1 cm of the narrow place: 16 × 209 × 0.01 = 33 Pa

The two estimates use the balance of energy up to the throat and the balance of momentum behind it. The lecture on three-dimensional flow derives them and compares them with simulations, in which the losses were clearly larger (**cm5**, section 3).

It is tempting to insert the 4 mm into the formulas of the parabola. The wall shear stress would be eight times 0.42, or 3.3 Pa. This is too low in a short throat. The Reynolds number there is 578, and a parabola would need another 13 cm to form. The blood enters with a flat profile, so the slope at the wall is much steeper than that of the parabola.

> **Calculation.** Would a parabola form in the narrow place?: Reynolds number: 2 × 289 = 578; 0.056 × 578 × 0.4 cm = 13 cm

**To remember.** In a narrowing use the balance of volume for the speed and the balances of energy and momentum for the pressure. The formula for the parabola gives at best a lower estimate of the friction in a short throat.

Flow between plates, and slowly changing gaps

Many test problems for learned solvers use two parallel plates at the distance $H$ in place of a tube. The same steps, with a slab in place of a cylinder, give

$$
\tau_w = \frac{GH}{2}, \qquad u(y) = \frac{G}{2\mu}\,y\,(H - y), \qquad Q' = \frac{G H^3}{12\mu},
$$

with the flow $Q'$ per metre of width. The speed in the middle is 1.5 times the mean, against 2 in a tube.

If the width changes slowly along the way, these formulas can be applied at each place with the local width. This is the lubrication approximation. It needs two conditions: the slope of the wall must be small, and the product of slope and Reynolds number must be small as well. The second one says that the profile has time to adjust. In an artery with a Reynolds number of several hundred it usually fails, even for a gentle narrowing.

A result for two plates does not carry over to a tube with the same width, so a factor such as 1.5 or 2 needs its geometry.

Widths at a branch: Murray’s rule

The third power also appears at branches. Suppose that a vessel adjusts its width until the wall shear stress has the same value everywhere. Since $\tau_w \propto Q/R^3$, the flow in each vessel is then proportional to $R^3$. The flow of the parent vessel is the sum of the flows of its daughters, and therefore

$$
R_0^3 = R_1^3 + R_2^3 .
$$

Two equal daughters each have 0.79 times the width of the parent. Murray obtained the same rule in another way, by asking for the smallest sum of the power spent on friction and the power needed to maintain the blood.

> **Calculation.** Width of two equal daughters: 2 × R³ = 1, so R = (1 ÷ 2)^(1 ÷ 3) = 0.79; Area of both together: 2 × 0.794² = 1.26

Murray’s rule is an idealisation. It assumes a parabola in every vessel, and measured wall shear stresses do differ: a chapter in a set of lecture notes reports about 1.3 Pa in the carotid artery, observed by its authors, and 0.3 to 0.5 Pa from other studies in arteries of the arm and leg [Kowalewski (ed.) 2005, 6. Shear Stress]. The low values in the arm and leg are those at rest. The value in the carotid artery is three times that of our artery, which is a wide one with a moderate flow.

Where flows into branches are unknown, the rule gives a plausible guess. It replaces a measurement that is missing.

Thinning blood in the same tube

With thinning blood the straight line $\tau = Gr/2$ stays, and the profile changes. Near the axis the shear stress is small, the blood is thick, and the speed is almost the same everywhere. Near the wall it is thinner, and the slope is steeper. The profile is blunter than a parabola.

In our calculation with the Carreau law, 6 mL/s need a wall shear stress of 0.57 Pa in place of 0.42, and the pressure gradient rises by the same 37%. This is the comparison *at the same flow*. If the pressure gradient is given in place of the flow, the wall shear stress is the same for both fluids, because it equals $GR/2$, and the flow is smaller for the thinning blood.

“Thinning blood raises the wall shear stress” is therefore true only for a given flow.

## 7. Pulsating flow in a tube

**In short.** When the pressure gradient swings with the heartbeat, the mass of the blood counts. In a tube much wider than the reach of friction, the core lags a quarter of a beat behind the push, and it moves less than under a slow swing of the same push. The layer at the wall follows earlier. In our artery, with one sine wave, only 17% of the flow of a very slow swing remains. For a given swing of the flow, the friction at the wall is 1.8 times that of the parabola.

### Why the core lags

Friction does not reach the core of a wide tube before the push has changed again. There, the pressure gradient has only the mass of the blood to push:

$$
\rho\,\frac{\partial u}{\partial t} = G(t) .
$$

The push determines how fast the speed *changes*, and not the speed itself. If $G$ swings as a cosine, the speed swings as a sine. It is largest when the push has just fallen to zero, a quarter of a beat later. Its size is $\hat G/(\rho\omega)$, so a faster beat gives less motion. The core moves as a plug, with the same speed everywhere, because the push is the same everywhere.

At the wall the blood does not move. Near it there is little speed and therefore little to accelerate, and friction balances the push without much delay. The layer at the wall is thus ahead of the core. When the push reverses, the blood at the wall turns first, while the core still runs forward.

A delay of the flow behind the pressure gradient is therefore expected and no sign of an error by itself. In a long tube it stays below a quarter of a beat, and in narrow vessels it is short.

### One swing, calculated

The equations of motion for a straight tube with the flow along $x$ are

$$
\rho\,\frac{\partial u}{\partial t} = G(t) + \mu\left(\frac{\partial^2 u}{\partial r^2} + \frac1r\,\frac{\partial u}{\partial r}\right) .
$$

The nonlinear term is absent, because no portion of blood reaches a place with another speed. The equation is linear, so a beat can be divided into a steady part and sine waves, its harmonics, which are solved one by one and added. The steady part is the parabola. The solution for one sine wave is called Womersley flow. It has a closed form, which the box below derives completely, and it depends only on the Womersley number.

In our artery, with a Womersley number of 6.0, a swinging pressure gradient moves only 17% of the flow that a very slow swing of the same size would move. The flow lags by 75 degrees, or 173 ms. The friction at the wall falls less, to 31%, and lags by only 95 ms. It is ahead of the flow by 78 ms (Figure 4).

> **Calculation.** The swinging part in our artery, exact solution: Womersley number 6.04: 17% of the flow of a very slow swing, with a lag of 75°; 74.9 ÷ 360 × 833 ms = 173 ms

> **Calculation.** The friction at the wall in the same solution: 31% of the value of a very slow swing, lag 41°, or 95 ms; Lead over the flow: 173 − 95 = 78 ms

To swing the flow by 6 mL/s to either side, the pressure gradient must swing by 1,200 Pa per metre, six times the gradient of the steady flow. Most of it serves to accelerate the blood.

> **Calculation.** The push that swings the flow by 6 mL/s: Slow swing: 209 Pa per metre; 209 ÷ 0.1735 = 1,200 Pa per metre; To accelerate the same blood without friction: 954 Pa per metre

**Figure 4.** In a wide tube the core lags and the wall turns first. First panel: profiles of the swinging part of the flow at one moment (thick) and at others of the beat (thin). At the moment shown first, the blood at the wall already runs backwards while the core still runs forwards. Second panel: pressure gradient (push), flow, and friction at the wall over the beat, each divided by its own largest value. *Try:* lower the Womersley number from 6 to 1. The profile becomes a parabola that rises and falls, and the three curves of the second panel lie almost on top of each other. *Simplified:* one sine wave without the steady part, a long rigid tube, and constant viscosity.

### The friction for a given flow

Usually the flow is measured and the pressure gradient is not. The question is then how much friction belongs to a given swing of the flow. The two shares of the calculation answer it. The flow keeps 17% and the friction 31%, so per unit of flow the friction is $0.31/0.17 = 1.8$ times that of the parabola. The reason is the profile: the same flow passes with a flat core and a steep edge.

> **Calculation.** Friction for a given swing of the flow: 0.312 ÷ 0.1735 = 1.80; Swing of the flow by 6 mL/s: 1.80 × 0.42 = 0.75 Pa

The factor rises with the Womersley number. It is 1.0 up to about 1, then 1.1 at 3, 1.8 at 6, and 6.3 in the aorta with 24. The harmonics of a real beat are faster than the beat itself and have larger factors, for example 2.4 for the second harmonic in our artery. The mean over the beat, with the direction counted, is not affected, because every sine wave cancels over its period. The mean strength without the direction can be larger, as Section 8 shows.

The solution has limits. It assumes a long tube, so entrances, bends, and branches are excluded. It assumes a rigid wall, so that the flow is the same at every cross-section. In a real artery the pulse travels as a wave, the wall stores blood, and the flow at one moment differs along the way (Section 13). It also assumes that the viscosity is constant, because otherwise the waves cannot be added.

**To remember.** Divide a pulsating flow into its mean and its swing. In a long tube, a steady formula applied at each moment gives the right mean of the wall shear stress, if the direction is counted, and too small a swing for a measured flow: by about a tenth at a Womersley number of 3, and by almost a half at 6, as in our artery.

The complete derivation, with the step to the Bessel function

The derivation needs complex numbers and one power series. It goes from the equation above to the flow and the friction in five steps. A published account notes that Womersley gave no derivation for the rigid tube [Painter et al. 2006, The rigid tube model]. The route here, by separating a particular solution, is the second of two that this account describes [Painter et al. 2006, The rigid tube model].

**1. From waves to an equation in $r$.** Write the pressure gradient as the real part of $\hat G\,e^{i\omega t}$ and look for a speed of the same form, $u = \hat u(r)\,e^{i\omega t}$. The derivative in time becomes a factor $i\omega$, and the exponential cancels:

$$
i\omega\rho\,\hat u = \hat G + \mu\left(\hat u'' + \frac1r\,\hat u'\right) .
$$

The complex number $\hat u(r)$ contains the size of the swing and its delay.

**2. Split off the core.** Without friction, $\hat u = \hat G/(i\omega\rho)$. This constant also solves the full equation, because its derivatives are zero. Set

$$
\hat u(r) = \frac{\hat G}{i\omega\rho} + w(r) .
$$

The remainder $w$ describes the hold of the wall. It satisfies the equation without the push:

$$
w'' + \frac1r\,w' - \frac{i\omega}{\nu}\,w = 0 .
$$

**3. The step to the Bessel function.** Choose a new variable $s = \Lambda\,r/R$ with a number $\Lambda$ still to be chosen. Each derivative in $r$ gives a factor $\Lambda/R$. After division by $(\Lambda/R)^2$,

$$
\frac{d^2w}{ds^2} + \frac1s\,\frac{dw}{ds} - \frac{i\omega R^2}{\nu\,\Lambda^2}\,w = 0 .
$$

Since $\omega R^2/\nu = \mathrm{Wo}^2$, the last factor is $-i\,\mathrm{Wo}^2/\Lambda^2$. It becomes $+1$ for $\Lambda^2 = -i\,\mathrm{Wo}^2 = i^3\,\mathrm{Wo}^2$, that is, for

$$
\Lambda = i^{3/2}\,\mathrm{Wo} .
$$

The equation is now $w'' + w'/s + w = 0$, Bessel’s equation of order zero. Its solution can be found directly. Insert the series $w = b_0 + b_1 s + b_2 s^2 + \dots$ and collect equal powers of $s$. The term with $1/s$ demands $b_1 = 0$. The term with $s^{n-2}$ demands

$$
n^2\,b_n = -\,b_{n-2} .
$$

All odd terms therefore vanish, and the even ones follow from $b_0$:

$$
w = b_0\left(1 - \frac{s^2}{2^2} + \frac{s^4}{2^2\,4^2} - \frac{s^6}{2^2\,4^2\,6^2} + \dots\right) = b_0\,J_0(s) .
$$

The series in the bracket is the Bessel function $J_0$. It is a cosine-like function for tubes, and here its argument is complex. The equation is of second order and has a second solution. That one contains $\ln s$ and becomes infinite on the axis, where the speed must be finite. It is excluded.

**4. The no-slip condition.** At the wall $r = R$ and $s = \Lambda$. From $\hat u(R) = 0$ follows $b_0 = -\hat G/\big(i\omega\rho\,J_0(\Lambda)\big)$, and

$$
\hat u(r) = \frac{\hat G}{i\omega\rho}\left(1 - \frac{J_0(\Lambda\,r/R)}{J_0(\Lambda)}\right) .
$$

**5. Flow and friction.** The flow is the integral of $\hat u$ over rings $2\pi r\,dr$. Integrating the series term by term gives $\int_0^{\Lambda} s\,J_0(s)\,ds = \Lambda\,J_1(\Lambda)$, where $J_1 = -J_0'$ is the Bessel function of order one. The friction is $\hat\tau_w = -\mu\,\hat u'(R)$. With the abbreviation

$$
F = \frac{2\,J_1(\Lambda)}{\Lambda\,J_0(\Lambda)}
$$

both take a short form:

$$
\hat Q = \frac{\pi R^2\,\hat G}{i\omega\rho}\,(1 - F), \qquad \hat\tau_w = \frac{\hat G R}{2}\,F .
$$

**A check without Bessel functions.** Newton’s law for all the blood in one metre of the tube reads: mass times acceleration, $i\omega\rho\,\hat Q$, equals the push $\pi R^2\hat G$ minus the hold of the wall $2\pi R\,\hat\tau_w$. The two results satisfy it exactly. Friction gets the share $F$ of the push, and acceleration gets the rest.

**Reading the result.** For small Womersley numbers $F$ approaches 1, and $1 - F$ approaches $i\,\mathrm{Wo}^2/8$, which returns the parabola of Section 6. For large ones $F$ approaches $2/(\sqrt i\,\mathrm{Wo})$. The factor of the friction for a given flow then grows as $\mathrm{Wo}/4$, and the friction is 45 degrees ahead of the flow.

| Womersley number  | Flow, share of a slow swing | Lag of the flow | Friction for a given flow, against the parabola |
|:------------------|:----------------------------|:----------------|:------------------------------------------------|
| 1                 | 99%                         | 9°              | 1.00                                            |
| 2                 | 82%                         | 33°             | 1.03                                            |
| 3                 | 55%                         | 54°             | 1.12                                            |
| 6.04 (our artery) | 17%                         | 75°             | 1.80                                            |
| 24.2 (aorta)      | 1.3%                        | 87°             | 6.32                                            |

The exact solution for five Womersley numbers, our calculation.

The solution is the motion of a core without friction minus the hold of the wall, which decays inwards. A program evaluates $F$ for each harmonic with a library that accepts complex arguments, and the first and the fourth row of the table can serve as its test.

## 8. Wall shear stress over a heartbeat

**In short.** Over a beat the wall shear stress changes its size and sometimes its direction. Four indices reduce this movement to single numbers: the mean strength, the oscillation index, and two combinations of them. At each point of the wall they contain only two independent numbers. They do not tell how high the peak was or when the direction changed, and two different movements can have the same indices. A relation between such an index and a disease, found in one group of patients, is not a cause.

### The movement over a beat

The wall shear stress at a point is an arrow in the plane of the wall. In a straight tube it can only point forwards or backwards. At a branch or behind a narrowing, it can also turn sideways.

Let the flow in our artery swing in one sine wave by 6 mL/s around its mean of 6 mL/s. The flow then just reaches zero once in each beat and never turns. The friction does. Its steady part is 0.42 Pa and its swinging part 0.75 Pa, so it moves between 1.17 and −0.33 Pa. During 31% of the beat, the blood at the wall runs backwards. The formula of the parabola, applied at each moment, would give values between 0 and 0.84 Pa and no reversal.

> **Calculation.** Wall shear stress over the beat: Highest: 0.42 + 0.75 = 1.17 Pa; Lowest: 0.42 − 0.75 = −0.33 Pa; Parabola at each moment: from 0 to 2 × 0.42 = 0.84 Pa

A swing of the flow by more than 56% of the mean already turns the friction in this artery. Reversal at the wall is thus no sign of disease in itself. It belongs to the pulse in a wide vessel.

> **Calculation.** When does the friction turn backwards?: The swinging part must exceed the steady one: 1.80 × swing of the flow \> mean flow; 1 ÷ 1.80 = 0.56 of the mean flow

**To remember.** Do not conclude from a flow that never turns that the friction at the wall never turns. In a wide artery the wall reverses first.

### Four indices

Let $\boldsymbol\tau_w(t)$ be the arrow of the wall shear stress and $T$ the length of the beat. Two averages can be formed. One takes the size first and then the mean. The other takes the mean of the arrows and then the size, so that opposite directions cancel:

$$
\mathrm{TAWSS} = \frac1T\int_0^T |\boldsymbol\tau_w|\,dt, \qquad m = \left|\,\frac1T\int_0^T \boldsymbol\tau_w\,dt\,\right| .
$$

The first is the time-averaged wall shear stress, TAWSS, the mean strength. The second, $m$, is never larger. All indices are made from these two:

- **Oscillatory shear index:** $\mathrm{OSI} = \tfrac12\,(1 - m/\mathrm{TAWSS})$. It is 0 if the direction never changes and ½ if forward and backward friction cancel completely.
- **Relative residence time:** $\mathrm{RRT} = 1/m$, which is often written as $1/[(1 - 2\,\mathrm{OSI})\cdot\mathrm{TAWSS}]$. It was introduced with the idea that a weak and changing friction reflects a long stay of the blood near the wall [Xiang et al. 2011, Hemodynamic Parameters Calculation, ‘Relative Residence Time (RRT)’]. Its unit is 1/Pa. It is no time.
- **Endothelial cell activation potential:** $\mathrm{ECAP} = \mathrm{OSI}/\mathrm{TAWSS}$, also in 1/Pa. It is large where the friction is weak and changes direction.

For the beat above, the mean with the direction counted is the steady value of 0.42 Pa. The mean strength is higher, 0.55 Pa, because backward friction counts as well. The OSI is 0.12, the RRT 2.4 per Pa, and the ECAP 0.22 per Pa. With the formula of the parabola at each moment, the TAWSS would be 0.42 Pa and the OSI zero. A steady calculation would thus have missed the reversal and a quarter of the mean strength.

> **Calculation.** The four indices of this beat: Mean with the direction counted: 0.42 Pa; Mean strength (TAWSS): 0.55 Pa, summed over the beat by a program; OSI: ½ × (1 − 0.418 ÷ 0.555) = 0.12; RRT: 1 ÷ 0.418 = 2.4 per Pa; ECAP: 0.123 ÷ 0.555 = 0.22 per Pa

**To remember.** Ask of every “mean wall shear stress” whether the direction was counted. In our artery the two means differ by a third, although they come from the same curve.

### What the indices leave out

The four indices are made from two numbers. If TAWSS and $m$ are known at a point of the wall, the other values at this point follow. A study that tests all four against a disease has therefore tested two quantities in four forms, and not four independent ones. Means over a region of the wall no longer follow from each other exactly, because RRT and ECAP give much weight to the points with the weakest friction.

Everything else about the movement is lost. A friction that stays at 1 Pa and one that swings between 0 and 2 Pa have the same mean, the same TAWSS, and an OSI of zero. The order in time, the peak, and the speed of the change do not appear in any of the four (Figure 5). The OSI also depends on a ratio: where the friction is almost zero it can be large, although hardly any force acts.

> **Calculation.** Two different movements with the same indices, in Pa: Steady 1: mean 1, mean strength 1, OSI 0; 1 + sine wave of 1, never below zero: mean 1, mean strength 1, OSI 0, highest value 2

**Figure 5.** One beat of friction becomes two averages, and the indices follow from them. The curve is the wall shear stress in our artery for one sine wave, shaded where the blood at the wall runs backwards. The dashed line is the friction of the parabola with the same flow. *Try:* lower the swing of the flow from 100% to 50% of the mean. The reversal disappears and the OSI falls to zero, although the friction still changes strongly. *Simplified:* one sine wave, one direction, and a long tube.

The link to disease needs care as well. In a study of 119 brain aneurysms (bulges of arteries), a low wall shear stress and a high OSI went together with rupture [Xiang et al. 2011, Hemodynamic Measures]. The authors list the limits themselves: all patients came from one centre, and the rupture itself may have changed the images [Xiang et al. 2011, Limitations of This Study]. The flow was simulated, and the aneurysms were examined after some had ruptured. This shows an association and neither a cause nor a limit value for a patient.

The size of the indices depends on the model. The viscosity law, the width, the shape of the beat, and the distance from the wall at which the slope is taken all enter. The lecture on three-dimensional flow follows these influences for a branching artery (**cm5**, section 2).

**To remember.** Read an index together with the curve from which it was made, at least for one point of the wall. RRT and ECAP repeat the information of TAWSS and OSI, and none of the four tells the peak or the moment. Do not compare values from two studies with a common limit unless width and flow were measured, and viscosity and definition chosen, in the same way.

## 9. Removing what is not a flow

**In short.** A measured or predicted velocity field usually has some divergence and can then not be a flow of an incompressible fluid. Every field can be split into a part without divergence and the gradient of a potential. Projection removes the second part. It corrects only the errors that show up as divergence. Of random noise in space, a third of the energy is removed and two thirds stay. Near walls, the result depends on the condition chosen there.

### The split

Magnetic resonance imaging measures the three components of the velocity separately, each with its own noise. A network with three outputs does something similar. Nothing guarantees that the three fit together, and in general $\nabla\cdot\mathbf v \neq 0$ for such a field $\mathbf v$.

A theorem named after Helmholtz and Hodge helps. A smooth field can be written as

$$
\mathbf v = \mathbf u + \nabla\varphi, \qquad \nabla\cdot\mathbf u = 0 ,
$$

with a scalar field $\varphi$, and with a suitable condition at the boundary the split is unique [Bhatia et al. 2013, Section 3.3.1 HHD-Two Component Form]. This is the Helmholtz-Hodge decomposition. The two parts are found in two steps. Taking the divergence of the equation gives a Poisson equation for the potential,

$$
\Delta\varphi = \nabla\cdot\mathbf v ,
$$

and subtraction gives the flow, $\mathbf u = \mathbf v - \nabla\varphi$. The operation that takes $\mathbf v$ to $\mathbf u$ is called a projection. Applied a second time, it changes nothing. Among all fields without divergence that fit the condition at the boundary, $\mathbf u$ is the closest to $\mathbf v$ in the sum of squares.

The pressure of Section 4 does the same work. At every moment, friction and motion alone would create divergence, and the pressure gradient removes it. Many simulation programs are built this way: they first calculate a velocity without regard to the volume and then project it. These projection methods go back to Chorin [Bhatia et al. 2013, Section 4.1 Projection Methods in Solving NSE for Incompressible Fluids] (**cm8**, section 3).

A “pressure step” or a “Poisson solve” in a paper is this operation, with the same limits. A “divergence-free layer” may be a projection or the curl of another field (Section 14).

### How much of an error it removes

Every error can be composed of waves. Take one wave that varies along the first axis, with error arrows $(3, 4)$ times a sine. Only the first component changes along its own direction and produces divergence. The second one slides sideways and produces none. The projection removes the 3 and leaves the 4, so an error of size 5 becomes one of size 4. In general the part along the wave disappears and the part across it stays (Figure 6).

> **Calculation.** One wave of an error, split: Wave along the first axis, error arrows (3, 4); Removed: 3. What remains: 4 of 5, or 80%; Energy: 9 of 25 removed, 16 of 25 remain

Noise without a preferred direction has a third of its energy along the wave in space and half of it in a plane. After the projection, 82% of the error remains in space and 71% in a plane. Projection is therefore a modest filter for noise. It is still worth doing if the conditions at walls and openings are kept, because every flow of blood has zero divergence. A test in a plane makes it look better than it is in a vessel.

> **Calculation.** Error without any preferred direction: In space one of three directions is removed: √(2 ÷ 3) = 82% remains; In a plane one of two: √(1 ÷ 2) = 71% remains

**Figure 6.** Projection removes the part of an error along its wave and keeps the part across it. First panel: the arrows of an error, a single wave from left to right. Second panel: what remains after the projection. *Try:* turn the error arrows from 53 to 90 degrees against the wave. The projection then removes nothing, although the error is as large as before. At 0 degrees it removes everything. *Simplified:* one wave far from any wall.

**To remember.** Zero divergence after a projection says nothing about the remaining error, and the gain in divergence is no gain in accuracy by itself. Report the distance to a reference as well, and test in three dimensions if the method is meant for vessels.

#### What happens at the walls (research level)

In a box without walls, the projection is a multiplication of each Fourier wave with a small matrix. In a vessel the Poisson equation needs a condition at the boundary, and different conditions give different splits, each of them unique [Bhatia et al. 2013, Section 3.3.1 HHD-Two Component Form].

The usual choice requires that $\mathbf u$ has no component through the boundary. This is right at a wall. At an inlet or an outlet it is wrong, because blood does pass there. A vessel projected in this way is closed at both ends, and the program removes the through-flow. At openings one has to prescribe either the normal component or the potential.

The condition fixes only the component at right angles to the wall. Along the wall, the gradient $\nabla\varphi$ is in general not zero. If $\mathbf v$ satisfied no-slip before, $\mathbf u = \mathbf v - \nabla\varphi$ no longer does. The projection has exchanged a small divergence for a small slip, and the wall shear stress depends on the slope there. Programs for flow repair this with a further friction step or by coupling both steps. A single projection at the end of a network does not.

**To remember.** After any projection check three things at once: the divergence, the slip at the wall, and the flow through inlet and outlet. A correction of the first can damage the other two.

## 10. Substances carried by blood

**In short.** A dissolved substance moves with the blood and spreads by diffusion. The Péclet number compares both. For proteins in an artery it is in the millions, so along the vessel diffusion hardly counts. Across the vessel it cannot be left out, because at a wall nothing else brings a substance to the surface. Whether a reaction has time to act is told by the Damköhler number, the time of stay times the rate. The time of stay itself obeys the same equation as a substance.

### Balance of a substance

Let $c$ be the concentration of a clotting factor, a drug, or a contrast agent, as an amount per volume. Its flux has two parts. The flow carries $c\,\mathbf u$. Random motion of the molecules carries the substance from high to low concentration, with $-D_c\nabla c$. The coefficient $D_c$ is the diffusivity. The balance over a small region, with a source $S$ from reactions, is

$$
\frac{\partial c}{\partial t} + \mathbf u\cdot\nabla c = D_c\,\Delta c + S .
$$

The left side is the material derivative of Section 2. It says that a portion of blood keeps its concentration unless diffusion or a reaction changes it. This form uses $\nabla\cdot\mathbf u = 0$, as the box at the end of this section explains. A substance that does not influence the flow is called a passive scalar. The velocity can then be calculated first and the substance afterwards.

The lecture calculates with $D_c = 10^{-10}$ m²/s, a round value that we assume for a protein in blood. Cells moving in shear stir their surroundings, which can raise the effective value for larger particles such as platelets.

In one second the blood of our artery moves by 12 cm on average, and diffusion spreads the substance by 14 µm. To reach the wall from the axis by diffusion alone, a molecule would need about 22 hours. Yet a drop of dye does not travel as a drop. The axis is twice as fast as the mean and the wall is at rest, so after one second the drop is drawn out over 24 cm.

> **Calculation.** Two distances after one second: With the flow: 12 cm; By diffusion: √(2 × 10⁻¹⁰ m²/s × 1 s) = 14 µm

> **Calculation.** Diffusion from the axis to the wall: 0.004² ÷ (2 × 10⁻¹⁰) = 80,000 s = 22 hours

Mixing across the vessel needs eddies, bends, or branches, and a model of a straight tube has none of them.

### Péclet number

The ratio of transport by flow to transport by diffusion is the Péclet number

$$
\mathrm{Pe} = \frac{U D}{D_c} .
$$

It is 9.5 million in our artery and still 4,600 in the laboratory tube of 60 µm, although friction rules there. The two numbers differ from the Reynolds number because momentum spreads 33,000 times faster than a protein in blood. A flow can therefore be orderly and ruled by friction and at the same time contain sharp fronts of concentration.

> **Calculation.** Péclet numbers: Carotid artery: 0.119 × 0.008 ÷ 10⁻¹⁰ = 9.5 million; Tube of 60 µm: 7.66 mm/s × 0.06 mm ÷ 10⁻¹⁰ m²/s = 4,600

It is tempting to drop a term that is a million times smaller. As in Section 5, this fails at the wall. Where the blood is at rest, only diffusion brings a substance to the surface, and it does so through a very thin layer with a steep slope. Section 11 calculates its thickness.

**To remember.** A large Péclet number does not mean that diffusion can be omitted. It means that diffusion acts in thin layers, which a coarse mesh or a smooth network does not see. An error of the velocity near the wall passes into every concentration there.

### Damköhler number

Clotting is a set of reactions, and the flow decides how much time they have. If a reaction has the rate $k$, in “per second”, and the blood stays for the time $L/U$, the product is the Damköhler number

$$
\mathrm{Da} = \frac{k\,L}{U} .
$$

If it is small, the products are washed away before they accumulate. If it is large, the reaction runs to its end on the spot.

Take a reaction with a rate of 0.1 per second, a value that we assume. Along 10 cm of our artery it has 0.84 s, and Da is 0.08. In an eddy where blood stays for 100 s, Da is 10. The same reaction is hardly noticeable in one place and nearly complete in the other.

> **Calculation.** The same reaction in two places, 0.1 per second: Artery of 10 cm at 0.12 m/s: 0.84 s, so 0.1 × 0.84 = 0.08; Eddy in which the blood stays 100 s: 0.1 × 100 = 10

If the reaction takes place on the wall, it appears as a boundary condition. The amount that diffuses to the surface equals the amount that reacts there, $D_c\,\partial c/\partial y = k_w\,c$, where $y$ is the distance from the wall and $k_w$ has the unit of a speed. A condition that joins the value and the slope in this way is called a Robin condition. If the reaction is much faster than diffusion through the layer, the concentration at the wall is close to zero, and the supply sets the pace.

**To remember.** Before blaming the chemistry of a clot model, calculate Da for the slowest place in the flow. A wrong time of stay changes the result as much as a wrong rate does.

### The age of the blood

The time that blood has spent in a region can be calculated like a concentration. Let $a(\mathbf x, t)$ be the mean age of the blood at a point, counted from its entry. Every portion becomes older by one second in each second. The source is therefore 1:

$$
\frac{\partial a}{\partial t} + \mathbf u\cdot\nabla a = D_c\,\Delta a + 1, \qquad a = 0 \text{ at the inlet} .
$$

This field is called the residence time. Diffusion mixes old and young blood. In a steady tube without diffusion the solution is $a = x/u(r)$, the distance divided by the local speed. At the end of 10 cm of our artery the blood on the axis is 0.4 s old and the blood at nine tenths of the radius 2.2 s, as in Section 2. At the wall itself the age without diffusion has no limit.

Studies of clots use this equation where blood stands still for long. One study of the left atrium of the heart computed the residence time in this way [Maidu et al. 2026 (preprint), Section 2.2 Computational fluid dynamics analysis], and then asked how well a network recovers it from a contrast agent [Maidu et al. 2026 (preprint), Abstract]. The study is a preprint with simulated data.

Three quantities are easily confused. The age $a$ belongs to a point. The *exposure time* belongs to one path and counts the time inside a region, with every return. The RRT of Section 8 is an index of the wall in 1/Pa and no time at all. The lecture on cheap models of clotting explains how the age is used there (**t5**, section 2).

**To remember.** When a paper reports a “residence time”, find out which equation or path it comes from, where the clock starts, and whether the calculation ran long enough. In a slow eddy the age still rises after many beats.

Two forms of the balance, and a velocity with divergence

The balance of a small region contains what flows through its surface. Written for the whole flux, it is

$$
\frac{\partial c}{\partial t} + \nabla\cdot(c\,\mathbf u) = \nabla\cdot(D_c\nabla c) + S .
$$

This is the *flux form*. The product rule gives $\nabla\cdot(c\,\mathbf u) = \mathbf u\cdot\nabla c + c\,\nabla\cdot\mathbf u$. For $\nabla\cdot\mathbf u = 0$ and a constant $D_c$ the form in the text follows, and both are equal.

A velocity from a network or a measurement usually has some divergence, and then the two forms differ by $c\,\nabla\cdot\mathbf u$. The flux form keeps the total amount, but an even concentration does not stay even. The form in the text keeps an even concentration even, but it creates or destroys substance where there is no reaction. A divergence of 0.1 per second acts like the reaction of our example, which also has a rate of 0.1 per second.

Neither form repairs the velocity. The divergence should be compared with the rates of the reactions, or removed first (Section 9).

## 11. The thin layer at the wall

**In short.** Where a surface consumes or releases a substance, the concentration changes within a layer that is much thinner than the layer of friction. Its thickness grows with the third root of the distance along the wall and shrinks with the third root of the shear rate. For a protein in our artery the estimate is about 10 µm after 1 mm and 20 µm after 1 cm. At a surface that reacts fast, a mesh with cells of 0.1 mm finds only a part of the supply.

### A balance of two times

Suppose that a patch of the wall begins to consume a substance, for example where the inner cells of the artery are damaged. The blood that arrives at the patch has the full concentration. Downstream of its edge, a layer of depleted blood grows into the vessel. Its thickness $\delta_c$ follows from a race between two processes.

Close to the wall the speed rises in a straight line, $u = \dot\gamma_w\,y$. At the edge of the layer it is $\dot\gamma_w\,\delta_c$, so the blood passes the distance $x$ since the start of the patch within the time

$$
t_{\text{flow}} = \frac{x}{\dot\gamma_w\,\delta_c} .
$$

Diffusion needs the time $t_{\text{diff}} = \delta_c^2/D_c$ to cross the layer. The layer is as thick as diffusion could reach during the passage. Setting both times equal gives

$$
\delta_c = \left(\frac{D_c\,x}{\dot\gamma_w}\right)^{1/3} .
$$

This is an estimate. It leaves out a factor between one and three, which depends on where the edge of the layer is drawn. If the thickness is defined by the slope of the concentration at the wall, the factor is 1.9. At three times the estimated thickness the concentration has reached 99% of its full value. (The time above leaves out the factor ½ used in Section 10. Under the third root this changes little.)

In our artery, with a shear rate of 119 per second at the wall, the estimate is 9.4 µm at 1 mm behind the edge of the patch, and 20 µm after 1 cm. Friction reaches 0.66 mm in the same artery, seventy times farther than the layer at 1 mm. The layer at 1 mm forms within 0.9 s, about one beat. In the laboratory tube the shear rate is almost nine times higher, and the layer is only half as thick, 4.6 µm.

> **Calculation.** Thickness of the thin layer in our artery: 1 mm downstream: (10⁻¹⁰ × 0.001 ÷ 119)^(1 ÷ 3) = 9.4 µm; 1 cm downstream: 10^(1 ÷ 3) = 2.15 times as thick, 20 µm; 10 cm downstream: 44 µm

> **Calculation.** Time in which the layer forms: (9.4 µm)² ÷ 10⁻¹⁰ m²/s = 0.9 s

> **Calculation.** The same in the tube of 60 µm: Shear rate at the wall: 1,020 per second; 1 mm downstream: 4.6 µm

The third root makes the layer insensitive. Eight times the shear rate only halves the thickness. The supply of the wall depends on the slope of the concentration, about $c/\delta_c$. It therefore rises only with the third root of the shear rate, and it is largest at the upstream edge of the patch (Figure 7).

**Figure 7.** The estimated layer at the wall is thinner than a cell of 0.1 mm over the whole length of the artery. The curve is the estimated thickness of the layer against the distance from the start of the patch, and the dashed line the size of one cell. *Try:* choose the diffusivity of a small molecule, ten times larger. The layer becomes about twice as thick, and the estimate still stays below a cell of 0.1 mm. *Simplified:* the estimate leaves out the factor of one to three named in the text. It holds for steady flow over a flat patch that consumes all that arrives.

### What a mesh has to resolve

To calculate the slope at the wall, several cells must lie inside the layer, which reaches to about three times the estimate $\delta_c$. For an estimate of 9 µm this means cells of at most 9 µm at right angles to the wall, and finer ones to show that the result no longer changes. With a simple program of ours, cells of this size give the supply of the first millimetre within 3%, whereas cells of 0.1 mm give only about a quarter of it. If the whole artery were filled with cells of 9 µm, 10 cm of it would need seven billion. Programs therefore use flat cells at the wall, thin across the layer and long along it, and coarse ones in the core. A smooth concentration field is no evidence for a sufficient mesh. The thickness of the first cell at the wall tells more, compared with the layer at the shortest distance that matters.

> **Calculation.** Supply of the first millimetre, calculated with uniform cells at the wall: Steady flow with 119 per second at the wall, divided by the exact solution; Cells of 9.4 µm, as thick as the estimate: 103%; Cells of 0.1 mm: 23%

> **Calculation.** Cells of 9 µm in the whole artery: Volume of 10 cm: 0.503 cm² × 10 cm = 5.0 cm³; One cell: 0.0009³ = 7.3 × 10⁻¹⁰ cm³, so 6.9 × 10⁹ cells

Inside the vessel a second error is common. Simple numerical schemes act as if the diffusion were stronger than it is, which is called numerical diffusion. At sharp fronts that the flow crosses, it can exceed the real diffusion of a protein by tens of thousands of times in our artery, if the cells are 0.1 mm wide. The picture then looks smooth and stable, and the front is spread over many cells.

A network has to resolve the layer as well. Its training points take the place of the cells, and Section 14 counts how many of them fall into a thin layer.

Numerical diffusion, and the step in time

**Numerical diffusion.** The simplest stable scheme looks only upstream for its slopes. Its error acts like an additional diffusion with the coefficient $U h/2$, where $h$ is the size of a cell (**M2**, section 3). With cells of 0.1 mm and the mean speed of our artery, the artificial diffusion is 60,000 times the real one. The program solves a flow with a Péclet number of about 160 in place of 9.5 million.

> **Calculation.** Artificial diffusion of a simple scheme, cells of 0.1 mm: Half of speed × cell: 0.119 × 0.0001 ÷ 2 = 6 × 10⁻⁶ m²/s; Against 10⁻¹⁰ m²/s: 60,000 times as large; Péclet number that the program really solves: 0.119 × 0.008 ÷ (6 × 10⁻⁶) = 160

The ratio of artificial to real diffusion is the cell Péclet number $U h/(2D_c)$. The speed to insert is the one along the direction in which the concentration changes. In a wall layer this is the direction across the layer, and the flow has hardly any speed in it. The estimate above is therefore the worst case, for a sharp front that the flow crosses. At the wall itself, with cells aligned to it, the error comes mainly from a slope that no cell resolves. Schemes of higher order reduce the artificial diffusion, but they produce waves beside steep fronts if the cells are too large.

**Step in time.** In the simplest programs blood must not cross more than one cell in a step, so cells of 0.1 mm on the axis allow steps of at most 0.4 ms. Programs that solve for all cells at once avoid this limit, but each of their steps costs more. **M2**, section 4, derives both limits, for transport and for diffusion.

> **Calculation.** Longest step in time: 0.1 mm ÷ 0.24 m/s = 0.42 ms

**To remember.** Estimate $\delta_c$ before calculating a reaction at a wall, and name the substance, the distance, and the shear rate with it. Compare it with the first cell or the first training points at the wall. If these are clearly coarser and the surface reacts fast, the calculated supply is a property of the mesh and not of the blood. A slow reaction hardly uses up the layer and depends on the mesh much less.

## 12. Flow through a clot

**In short.** A clot is a sponge of fibres and platelets, and plasma seeps through it. On average the speed is proportional to the pressure gradient, and the factor contains the permeability, which has the unit of an area. Its root is the distance at which a surface inside the clot is still felt. In a bench experiment, plasma clots without platelets were about ten times as permeable as clots in which platelets filled 37% of the volume. Under a gradient of 1 mmHg per millimetre, we calculate speeds of about 1 and 0.1 µm per second.

### Darcy’s law

Inside a clot the paths of the plasma between the fibres are too many and too fine to be followed. As with the red cells in Section 1, one uses averages over a small cube, now one that contains many pores. At these small sizes the Reynolds number is tiny, and the flow is linear in the push. The mean speed is therefore proportional to the pressure gradient $G$:

$$
\mathbf u = -\frac{\kappa}{\mu}\,\nabla p, \qquad \text{in one direction}\quad u = \frac{\kappa\,G}{\mu} .
$$

This is Darcy’s law. The speed $u$ is the flow divided by the whole area, fibres included. The plasma between the fibres moves faster. The factor $\kappa$, the permeability, describes the sponge only. The viscosity describes the fluid, here plasma, because the cells cannot pass.

The permeability has the unit of an area. It is roughly the square of the width of the pores, multiplied by a small number for their share and their winding course. An open tube can be read in the same way: Poiseuille’s formula gives $\kappa = R^2/8$. For our artery this is more than a hundred million times the permeability of the clot below.

> **Calculation.** Our open artery as if it were a porous medium: Permeability: 0.004² ÷ 8 = 2 × 10⁻⁶ m²; Against 1.2 × 10⁻¹⁴ m²: 1.7 × 10⁸ times as large

The root of a permeability is a length that can be compared with the pores under a microscope. It is always smaller than they are: in an open tube it is about a sixth of the width, and with few pores or winding paths it can be a twentieth or less. A root larger than the pores points to an error.

### Measured permeabilities

Wufsus and others pressed a buffer solution through clots in small tubes on the bench and measured the flow [Wufsus et al. 2013, Introduction]. The gels of pure fibrin were made from human protein and the clots with platelets from the blood of cattle, and there was no blood flow outside.

- **Plasma of cattle, clotted without platelets:** 0.012 µm², with a spread of half this value [Wufsus et al. 2013, Permeability of platelet-rich clots].
- **Clots with many platelets:** where platelets filled 37% of the volume, the permeability was about ten times lower than in a gel of pure fibrin [Wufsus et al. 2013, Permeability of platelet-rich clots]. For these clots with platelets it was 0.0011 µm², which is also about a tenth of the value of the plasma clot.
- **All samples:** clots with platelets ranged over three powers of ten [Wufsus et al. 2013, Discussion], depending mainly on the share of the platelets.

A clot fills a small gap in the wall of our artery. Let the pressure fall by 1 mmHg over each millimetre. Through the clot of plasma alone, plasma seeps with 1.3 µm per second. It needs 13 minutes for 1 mm, or somewhat less, because only the space between the fibres is open to it. Diffusion with the coefficient of Section 10 would need 83 minutes for the same distance, so the seeping flow carries most of a protein into this clot.

> **Calculation.** Speed of plasma through a clot of fibrin: Pressure gradient: 1 mmHg per mm = 133,000 Pa per metre; Permeability 0.012 µm² = 1.2 × 10⁻¹⁴ m², viscosity of plasma 0.0012 Pa·s; 1.2 × 10⁻¹⁴ ÷ 0.0012 × 133,000 = 1.3 × 10⁻⁶ m/s

> **Calculation.** Two ways through 1 mm of clot: With the flow: 1,000 µm ÷ 1.33 µm/s = 13 minutes; By diffusion with 10⁻¹⁰ m²/s: (1 mm)² ÷ (2 × 10⁻¹⁰ m²/s) = 83 minutes; Péclet number: 1.33 µm/s × 1 mm ÷ 10⁻¹⁰ m²/s = 13

With many platelets the speed falls to 0.12 µm per second. With the same coefficient of diffusion, both ways would be about equally slow. The coefficient was assumed for open blood, however. If diffusion in the dense clot is ten times slower, the seeping flow leads, and for a small molecule with five times the coefficient diffusion does.

> **Calculation.** The same with many platelets, permeability 0.0011 µm²: Speed: 0.12 µm/s; Péclet number: 1.2

> **Calculation.** The dense clot with other coefficients of diffusion: Ten times smaller, 10⁻¹¹ m²/s: Péclet number 12; Five times larger, 5 × 10⁻¹⁰ m²/s: Péclet number 0.24

The comparison shows why the permeability matters for treatment models. Together with the pressure gradient, the thickness of the clot, and the coefficient of diffusion, it decides whether a dissolved drug reaches the inside mainly with the flow or by diffusion. The pressure gradient across a clot is a condition of the vessel and is often unknown. All speeds above are proportional to it.

**To remember.** A permeability without the kind of clot, the share of platelets and fibres, and the conditions of the measurement is not usable. Within the one study above, the values for clots with platelets differ by a factor of about 700, and the calculated speeds by the same factor.

### Between open flow and sponge

At the surface of a clot, open blood flow meets seeping plasma. Darcy’s law contains no friction between layers, so it cannot satisfy a no-slip condition at a solid surface in the clot or join the flow outside smoothly. The Brinkman equation adds the friction of Section 4 to Darcy’s law:

$$
\nabla p = \mu\,\Delta\mathbf u - \frac{\mu}{\kappa}\,\mathbf u .
$$

Where $\kappa$ is very large, the last term vanishes, and slow open flow remains. Where $\kappa$ is small, the last term dominates, and Darcy’s law remains. One equation therefore covers the vessel and the clot, with a permeability that changes from place to place. Simulations of growing clots use this, and it spares them a moving boundary.

The two terms on the right are equal at the distance $\sqrt\kappa$. It is called the screening length, because the influence of a surface fades within it. Wufsus and others use the same length [Wufsus et al. 2013, Permeability of platelet-rich clots].

In the clot of plasma alone the screening length is 0.11 µm. A platelet is more than ten times larger. Between two platelets the flow through the fibres therefore hardly notices the surfaces, unless they are close together. By our calculation, the surfaces reduce the permeability of the gap by 10% if they are 2.2 µm apart (Figure 8).

> **Calculation.** Screening length of the clot: √(0.012 µm²) = 0.11 µm = 110 nm

> **Calculation.** Loss of permeability between two plates 2.2 µm apart: 2 × 0.11 ÷ 2.2 × tanh(2.2 ÷ (2 × 0.11)) = 10%

The authors use this distance as their criterion as well. Their images, however, showed that platelets already lowered the permeability when gaps of about 10 µm remained [Wufsus et al. 2013, Permeability of platelet-rich clots, ‘Table 2’]. They explain this by longer, winding paths and faster flow in the fibres between them [Wufsus et al. 2013, Permeability of platelet-rich clots, ‘Table 2’]. The simple picture of two plates thus underestimates the platelets.

**Figure 8.** Two surfaces slow the seeping flow by more than a tenth only if they are less than about twenty screening lengths apart. The curve shows how much of the permeability of the fibres is left in a gap between two plates. *Try:* choose the denser fibres. The screening length is shorter, and the plates have to be closer to have an effect. *Simplified:* two flat plates in place of platelets, without the winding paths that the experiment points to.

If the cells of a mesh and the distances between obstacles are much larger than $\sqrt\kappa$, Darcy’s law suffices inside the clot. At its surface the layer of the thickness $\sqrt\kappa$ is then not resolved, and the calculated friction there is an artefact of the mesh.

Clots from patients

From published analyses of clots taken from patients, the authors infer that arterial clots probably contain a much larger share of fibrin than clots formed from plasma. For clots rich in fibrin the authors expect 0.001 to 0.0001 µm² [Wufsus et al. 2013, Discussion]. This is a prediction from the share of the solids and no measurement. Under the pressure gradient of our example, plasma would seep through them with 0.1 to 0.01 µm per second.

> **Calculation.** Speed through a clot rich in fibrin: 1.33 µm/s × 0.001 ÷ 0.012 = 0.11 µm/s; 1.33 µm/s × 0.0001 ÷ 0.012 = 0.011 µm/s

The gap between two plates, and faster flow

**Two plates.** Let two plates at the distance $H$ enclose a sponge, with the flow along them and $y$ counted from the middle. The Brinkman equation reads $\mu u'' - \mu u/\kappa = -G$. With no slip at both plates its solution is

$$
u(y) = \frac{\kappa G}{\mu}\left(1 - \frac{\cosh(y/\sqrt\kappa)}{\cosh(H/2\sqrt\kappa)}\right).
$$

The mean over the gap defines an effective permeability:

$$
\kappa_{\text{eff}} = \kappa\left(1 - \frac{2\sqrt\kappa}{H}\,\tanh\frac{H}{2\sqrt\kappa}\right).
$$

For a wide gap the bracket approaches 1. For a very narrow one $\kappa_{\text{eff}}$ approaches $H^2/12$, the value of open plates in Section 6, because the plates are then closer together than the fibres.

**Faster flow.** If the Reynolds number of a pore is no longer small, the pressure gradient rises faster than the speed. The usual Forchheimer correction adds a term with the square of the speed. In a clot with 1 µm per second it is negligible. It matters in coarse porous devices with fast flow, such as filters.

The two plates are a good test for a program with the Brinkman equation. It has to return Darcy’s law for a wide gap and $H^2/12$ for a narrow one.

**To remember.** A clot is not impermeable, and it is not open either. Two numbers place it: the speed $\kappa G/\mu$ tells how much passes, and the Péclet number with the thickness of the clot tells whether the flow or diffusion carries a substance through it.

## 13. Short models of long vessels

**In short.** For many questions the details across a vessel can be averaged away. The Windkessel replaces all arteries by one store and one resistance and gives the pressure over time, but no wave. A one-dimensional model keeps the position along the vessel and shows the pulse wave, but it has to assume the profile. Both provide the outlets for models in three dimensions, and neither can calculate the friction at a wall where the profile is unusual.

### The Windkessel

The large arteries are elastic. While the heart ejects blood they widen and store a part of it. While the valve is closed they push it on into the small vessels, where nearly all the resistance lies. The simplest model has these two properties only. The store takes up $C_a$ millilitres for each mmHg, its compliance. The small vessels let $p/R_a$ pass, with the resistance $R_a$. The volume that enters is stored or passes on:

$$
Q(t) = C_a\,\frac{dp}{dt} + \frac{p}{R_a} .
$$

This is the Windkessel, named after the air chamber in old fire engines. It has no space at all. The name for such models is lumped model, or 0D. It describes the arteries at their entrance, and what happens within the tree, such as travelling and reflected waves, cannot be studied with it [Westerhof et al. 2009, Section 1 Introduction].

While the valve is closed, $Q = 0$, and the pressure falls exponentially with the decay time $R_aC_a$. If the pressure is counted from that of the veins, $p_v$, the formula stays the same.

The person to whom our artery belongs has a resistance of 0.95 mmHg·s/mL behind the entrance and a compliance of 1.5 mL/mmHg, as in the lectures on modelling. The decay time is 1.43 s. If the valve closes at 100 mmHg, and the veins have 5 mmHg, the next beat begins at 70 mmHg.

> **Calculation.** The pressure between two beats: Decay time: 0.95 × 1.5 = 1.43 s; The valve is closed for 0.83 − 0.30 = 0.53 s; e^(−0.53 ÷ 1.43) = 0.69 is left; 5 + 95 × 0.688 = 70 mmHg

The store acts as a filter. The swing of the flow goes almost completely into the store, and little more than the mean passes through the resistance. This is why the pressure in the arteries stays high between two beats, and why stiff arteries, with a small store, have large swings of the pressure at the same mean (Figure 9).

**Figure 9.** For a given flow, the resistance sets the mean pressure, and the store sets its swing. The curve is the pressure of a Windkessel over three beats, the shaded parts are the times when the valve is open. *Try:* halve the compliance. The pressure swings about twice as far, and its mean stays where it was. Then raise the resistance. The mean rises. *Simplified:* one store and one resistance, an ejection in the form of half a sine wave, and no waves.

A third element is often added at the entrance, a small resistance $Z_c$ that stands for the first stretch of the elastic artery. It improves the shape of the pressure while the valve is open. It amounts to about 5 to 7% of the resistance of the small vessels in mammals [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel]. The lecture on lumped models uses it and explains how the values are found (**cm2**, section 2).

**To remember.** The two numbers of a Windkessel have different effects: the mean pressure for a given flow belongs to the resistance, the swing almost only to the compliance, and the time of the decay to both. Before copying a pair of values, check whether the resistance includes the entrance.

The Windkessel for each sine wave, other numbers, and a fourth element

This box shows why the third element is needed. For one sine wave, pressure and flow are written as in the derivation of Section 7, as $\hat p\,e^{i\omega t}$ and $\hat Q\,e^{i\omega t}$. The equation of the Windkessel then gives their ratio, the **impedance**:

$$
\frac{\hat p}{\hat Q} = \frac{R_a}{1 + i\omega R_aC_a} .
$$

It is a resistance that depends on the rate. For $\omega = 0$ it is $R_a$. At the rate of the heartbeat only 9% of it is left, so only 9% of the swing of the flow passes through the resistance, and nearly all of it fills and empties the store. For fast waves the impedance falls towards zero. In measurements on mammals it does not fall to zero but to a constant value [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel], the characteristic impedance of the first stretch of the aorta. This value is $Z_c$. Placed in front of the store, it gives

> **Calculation.** Swings of the pressure for each unit of swinging flow: 2 × π × 1.2 per second × 1.43 s = 10.7; 1 ÷ √(1 + 10.7²) = 9% of the resistance

$$
p = Z_c\,Q + p_1, \qquad Q = C_a\,\frac{dp_1}{dt} + \frac{p_1}{R_a},
$$

and the mean pressure for a given mean flow belongs to the sum $R_a + Z_c$.

In our example $Z_c$ is 0.05 mmHg·s/mL. The two elements alone have an impedance of 0.044 already for the second harmonic, less than $Z_c$. All faster parts of the beat are therefore governed by the third element.

> **Calculation.** Impedance of two elements for the second harmonic: 2 × 2π × 1.2 per second × 1.43 s = 21.5; 0.95 ÷ √(1 + 21.5²) = 0.044 mmHg·s/mL

**Other numbers.** In the example of the text, the next beat begins at 70 mmHg. Another pair of numbers, 1.00 mmHg·s/mL and 1.60 mL/mmHg, gives 73 mmHg. It is used in some lectures on learned solvers, where the resistance is that of the whole path from the heart to the veins.

> **Calculation.** With another pair of numbers, 1.00 and 1.60: Decay time 1.60 s, left after 0.53 s: 0.72; 5 + 95 × 0.72 = 73 mmHg

**A fourth element** stands for the mass of the blood that has to be accelerated, the inertance. For a tube of the length $L$ it is $\rho L/A$. In our artery, at the rate of the heartbeat, its effect on the pressure is 4.6 times that of the resistance. This is the statement of Section 7 in the language of short models. For the whole arterial tree, the fourth element affects only the mean and the slowest waves [Westerhof et al. 2009, Section 3 The four-element Windkessel] if it is placed in parallel with $Z_c$.

> **Calculation.** Mass against friction in 10 cm of our artery: Mass: 1,060 × 0.1 m ÷ 0.503 cm² = 2.11 × 10⁶ Pa·s²/m³, times 7.54 per second = 15.9 × 10⁶; Friction: 209 Pa/m × 0.1 m ÷ 6 mL/s = 3.48 × 10⁶; Ratio 4.6, which is Wo² ÷ 8

### Models along the vessel

A one-dimensional model divides the vessel into thin slices. For each slice it keeps the area $A(x, t)$, the flow $Q(x, t)$, and the mean pressure $p(x, t)$. The balances of Sections 2 and 4 are averaged over the slice. This requires that the blood moves mainly along the vessel. Eddies and flow across it are lost.

The averaging has a price. The friction at the wall depends on the profile, and the profile is no longer known. Usually the friction of the parabola is inserted. Section 7 shows its limit: for the swinging part it is too small, in our artery by a factor of 1.8. The box at the end of this part gives the equations.

A small disturbance of the area travels in such a model as a wave. Its speed is

$$
c = \sqrt{\frac{A}{\rho}\,\frac{dp}{dA}},
$$

larger in a stiffer vessel. This is the pulse that can be felt at the wrist. It is much faster than the blood itself.

With a wave speed of 5 m/s, the value of the lectures on modelling, the pulse passes 10 cm of our artery in 20 ms, a small part of the beat of 833 ms. The pulse is thus almost simultaneous at both ends. A rigid model of this piece is acceptable for the mean flow and the mean pressure loss, but not for the exact course of the flow: if the pressure swings by 30 mmHg, as in Figure 9, the piece stores 0.8 mL, 15% of the 5 mL that pass in a beat.

> **Calculation.** How long the pulse takes along the artery: 0.10 m ÷ 5 m/s = 20 ms; A beat lasts 833 ms

> **Calculation.** Blood stored by 10 cm of our artery: Volume: 5.0 mL. Stored for each mmHg, with a wave speed of 5 m/s: volume × 133 Pa ÷ (density × 5²) = 0.025 mL; 30 mmHg × 0.025 = 0.8 mL; Flow of one beat: 6 mL/s × 0.83 s = 5.0 mL

In steady flow, 10 cm of it use up 0.2% of the 95 mmHg that lie between the arteries and the veins, which confirms that the pressure is lost in the small vessels and not here.

> **Calculation.** Pressure used up by 10 cm of the carotid artery: Between the arteries and the veins: 100 − 5 = 95 mmHg; 0.157 ÷ 95 = 0.2%

The lecture on models along the vessel derives the equations and treats branches and reflections (**cm3**, sections 1 to 3).

**To remember.** A one-dimensional model returns a wall shear stress because it has assumed a profile, and a Windkessel has no place at all. What was averaged away cannot be asked of the model afterwards. Use the first for pressure, flow, and waves in long vessels, and the second for the pressure over time.

The equations of a one-dimensional model

Three statements hold for each slice: one for the volume, one for the momentum, and one for the wall.

**Volume.** What flows in and not out widens the slice:

$$
\frac{\partial A}{\partial t} + \frac{\partial Q}{\partial x} = 0 .
$$

**Momentum.** Change in time, transport of momentum, push of the pressure, and friction at the wall:

$$
\frac{\partial Q}{\partial t} + \frac{\partial}{\partial x}\left(\alpha\,\frac{Q^2}{A}\right) + \frac{A}{\rho}\,\frac{\partial p}{\partial x} = -\,8\pi\nu\,\frac{Q}{A} .
$$

**Wall.** A law $p = p(A)$ says how much pressure widens the vessel.

Two terms depend on the unknown profile. The number $\alpha$ compares the transported momentum with that of a flat profile. It is 1 for a flat profile and 4/3 for a parabola. The friction term is that of the parabola, because $2\pi R\,\tau_w/\rho$ with $\tau_w = 4\mu Q/(\pi R^3)$ gives $8\pi\nu Q/A$. This choice is common [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’]. Some models insert a blunter profile with a larger friction. One such profile has 22 in place of the 8 [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’]. The profile chosen for the friction should then be used for $\alpha$ as well.

### The choice between them

| Question                                      | Shortest model that can answer it       |
|:----------------------------------------------|:----------------------------------------|
| Mean pressure for a given flow                | one resistance                          |
| Fall of the pressure between beats            | Windkessel                              |
| Delay of the pulse between neck and wrist     | one-dimensional, elastic wall           |
| Division of the flow between branches         | one-dimensional or lumped, with outlets |
| Friction at the wall in a long straight piece | Womersley solution of Section 7         |
| Friction at a branch, eddy behind a narrowing | three dimensions                        |

Questions about an artery, and the simplest model that contains the answer.

Models of different kinds are often joined. A model in three dimensions covers the piece of interest, and Windkessels at its outlets stand for everything behind. The quality of the detailed part is then limited by two or three numbers at each outlet.

**To remember.** Choose the model by the question and take the simplest one that contains the answer. A more detailed model needs more inputs, and if these are guessed, its result may be no better.

## 14. What a learned flow solver has to respect

**In short.** A network that returns velocity and pressure has to satisfy the same conditions as any other method: preserved volume, no slip, conditions at inlets and outlets, and a pressure whose level is free unless an opening fixes it. It can meet them exactly by its construction or approximately by its loss. The slope of the velocity at the wall is the most sensitive quantity. An error of the speed far below 1% can change the wall shear stress by a quarter, and only few of evenly spread training points lie where this happens.

### Exact or approximate

A physics-informed network, a PINN, represents $\mathbf u$ and $p$ by a network and trains it so that the equations hold at chosen points, the collocation points. What is left when the output is inserted into an equation is the residual, and the loss contains its square. The slopes in the equation, for friction the second ones, are calculated from the network itself by automatic differentiation. Conditions at walls and measured values are added as further terms with weights. A network that learns from finished simulations has no such terms at first and only imitates.

In both cases a condition can be built in or asked for.

| Condition             | Built in                                                 | Asked for in the loss                     |
|:----------------------|:---------------------------------------------------------|:------------------------------------------|
| Preserved volume      | output is a curl, or a projection at the end             | squared divergence at the training points |
| No slip               | output multiplied by a function that is zero at the wall | squared speed at points on the wall       |
| Flow at inlets        | profile given as part of the output                      | squared difference to the profile         |
| Level of the pressure | one value fixed                                          | free, removed before comparing            |

Two ways to meet a condition. The first holds everywhere, the second approximately and between the points only as far as the network is smooth.

Building in has its own costs. In a plane the velocity can be written as the curl of a stream function, and in space as that of a vector potential. This needs one more derivative of the network, and in space the potential is not unique. A projection can break no-slip and close the openings (Section 9). Conditions that are built in can also conflict: a factor that makes the speed zero at the wall destroys the zero divergence of a curl, if it is applied after the curl. It has to be applied to the potential instead, and there its slope must be zero at the wall as well, as for the square of the distance. Otherwise the blood slips. A part of the potential that carries the given flow has to be added without this factor, because a potential that is zero at all walls lets no blood through the vessel.

**To remember.** For each of the four conditions, note whether it is built in, asked for, or missing. A small total loss does not tell which one is violated.

### The pressure and the openings

If no opening fixes a value, the pressure is known only up to a constant (Section 4). A network trained without a pressure value may return a field that is right in every force and shifted by any number. In a study that inferred the flow around a cylinder from a transported substance, the authors note that their pressure is shifted by a constant, as is natural for such a flow [Raissi et al. 2018, Figure 3]. Such a shift is no error. An error measure that does not remove it reports one, and a relative error of the pressure depends on the chosen zero, as the background module on evaluation shows (M8, section 1).

The conditions at the openings are more than a technical detail. Without them the equations have many solutions. Measured points inside the vessel can replace them, but only in the region that they determine. Arzani and others left inlet and outlet open and gave five measured points in a plane model of a narrowed artery [Arzani et al. 2021, Section 2.3 Blood flow problems, ‘2.3.2 Test case 2: 2D blood flow in a stenosis’]. The network did not recover the flow at the inlet, whereas the flow near the points agreed with the simulation [Arzani et al. 2021, Section 3.2 Test case 2: 2D blood flow in a stenosis]. The test used simulated data without noise, steady flow, and constant viscosity.

**To remember.** If no condition fixes the level of the pressure, remove the mean from both pressures at each moment before comparing them. If an outlet fixes it, compare the level too. Look at the field near the openings separately. A good agreement near the measured points need not extend to the rest.

### Close to the wall

The wall shear stress needs the slope of the speed at the wall. An error can be small in the speed and large in the slope, if it changes quickly. This can be shown with numbers.

Suppose that a network returns the parabola of our artery with a small error near the wall. The error rises from zero at the wall to its largest value at a distance of 40 µm and then fades. This largest value is 0.44 mm/s, less than 0.4% of the mean speed. No-slip is satisfied exactly, and no plot of the velocity shows the fault. The slope at the wall, however, is wrong by 30 per second, which is 0.10 Pa, or a quarter of the wall shear stress (Figure 10).

> **Calculation.** A small error of the speed near the wall: Error = 1.19 mm/s × (y ÷ 40 µm) × e^(−y ÷ 40 µm); Largest at 40 µm: 1.19 ÷ 2.718 = 0.44 mm/s, 0.4% of the mean speed; Slope at the wall: 1.19 mm/s ÷ 0.04 mm = 30 per second; 0.0035 × 29.8 = 0.10 Pa, 25% of 0.42 Pa

The residual would reveal the error, because it contains the second derivative. At the wall it is 25 times the pressure gradient of the flow. But the residual is only evaluated at the training points. If they are spread evenly over the cross-section, 2% of them lie within 40 µm of the wall. Of 1,000 points, 20 see the fault. The residual there is so large that its root mean square over all points is still twice the pressure gradient, so the loss shows the fault. With 50 points, however, only one of them is expected in this strip, and points that keep a distance from the wall see almost nothing.

> **Calculation.** The error of the equation at the wall: 0.0035 × 2 × 0.00119 ÷ 0.00004² = 5,210 Pa per metre; Against 209: 25 times

> **Calculation.** Points close to the wall: Share of the area within 40 µm of the wall: 1 − (1 − 0.04 ÷ 4)² = 2%

> **Calculation.** Weight of the few points near the wall: Error of the equation at the distance y: 12.5 × 209 Pa per metre × (2 − y ÷ 40 µm) × e^(−y ÷ 40 µm); Mean of its square over the cross-section, about: 2% × 12.5² × 1.25 = 3.9; Root: 2.0 times 209 Pa per metre

**Figure 10.** An error that is invisible in the velocity changes the wall shear stress by a quarter. First panel: speed from the wall to the axis, exact (dashed) and with the error (thick). Second panel: the shear stress near the wall from the same two curves. *Try:* keep the size of the error and move it closer to the wall. No difference appears in the first panel, and the wall shear stress becomes worse. *Simplified:* steady flow, and one constructed form of the error.

Three remedies follow. More points can be placed near the wall, and their distance chosen by the thickness of the layer. The wall shear stress can be compared directly with a reference, and not only the velocity. And the formulas of this lecture provide a check without a reference: in a long tube with steady flow, the wall shear stress times the circumference has to balance the fall of the pressure per metre times the area. The balance alone is not enough, because a field with twice the speed and twice the pressure passes it. The pressure gradient or the wall shear stress has to agree with the value for the known flow (Section 6) as well.

The same applies to substances, more strongly. Their layers are ten to a hundred times thinner than those of friction. A box below gives an example.

**To remember.** Judge a learned flow by the quantity that will be used. If this is the wall shear stress, ask for its own error, for the distance of the first training points from the wall, and for the comparison with the formula for the known flow. A velocity error of 1% answers none of these, and neither does a small loss at a few evenly spread points.

A test problem with a thin layer

A substance is carried along a line and diffuses a little. Its concentration is 1 at the start and is held at 0.1 at the end. With a Péclet number of only 100, nine tenths of the way show no change at all. One hundredth before the end the concentration is still 0.67. Arzani and others solved this problem, with these numbers, without giving the network the end values [Arzani et al. 2021, Section 2.3 Blood flow problems, ‘2.3.1 Test case 1: 1D advection-diffusion transport’], and they conclude that one of the three measured points has to lie in the thin layer [Arzani et al. 2021, Section 4 Discussion].

> **Calculation.** The equation with a steep end, Péclet number 100: Concentration 1 at the start and 0.1 at the end; One hundredth before the end: 1 − 0.9 × e^(−1) = 0.67; Slope at the end: −0.9 × 100 = −90

### A short list for reading

1.  **Vessel:** width, flow, rate, and viscosity, and from them Re, Wo, and the wall shear stress of the parabola.
2.  **Conditions:** what is prescribed at inlets and outlets, and from which measurement.
3.  **Volume:** the divergence as a number with a unit, compared with the shear rate, and the flow through several cross-sections.
4.  **Pressure:** what fixes its level, and differences only if nothing does.
5.  **Wall:** slip, first points or cells, and the error of the wall shear stress itself.
6.  **Substances:** thickness of the layer, against the distance of the points.
7.  **Rival:** the formula or the short model that answers the same question.

The lectures on physics-informed networks continue here. They treat the exact conditions at walls (**pn4**, section 1) and conservation (**pn4**, section 3), and the flow from magnetic resonance images (**hc8**, section 3).

## Summary

**The material.** Blood is a suspension of red cells and behaves as one fluid in vessels much wider than a cell. It becomes thinner in fast shear. A constant viscosity is an approximation. Its error depends on the constant and on the range of shear rates and has no threshold, so the accepted error decides.

**The equations.** Newton’s law for a moving portion, the preserved volume, and one law for the friction give the Navier-Stokes equations. Stress is a rule that turns the direction of a surface into the force on it. The pressure has no law of its own in time. It takes the values that keep the divergence at zero, and in a rigid vessel only its differences act.

**The vessel.** Width, speed, rate, and viscosity give the Reynolds and the Womersley number, and these tell which terms count. In a long tube with steady flow the wall shear stress falls with the third power of the width, at a given flow. In a pulsating flow in a wide tube the core lags, the wall turns first, and the friction for a given swing of the flow is larger than that of the parabola, 1.8 times in our artery. The mean over the beat is not affected, as long as the direction is counted.

**The substances.** Along an artery the flow carries them. At a wall that consumes them quickly, only diffusion through a layer of some 10 µm supplies the surface. With a mesh or a set of training points that misses this layer, the calculated supply depends on their spacing and not on the blood. In a clot, the permeability decides how much seeps through.

**The models.** A Windkessel answers questions about the pressure over time: for a given flow, the resistance sets the mean and the store the swing. A one-dimensional model answers questions about waves. Neither knows the profile. A projection removes the divergence and does not make a field correct. A learned field needs its own test at the wall, because an error below 1% of the speed can change the friction by a quarter.

**To remember.** If you remember one habit from this lecture, let it be this: before looking at a result, estimate it. Width, flow, heart rate, and viscosity give Re, Wo, the wall shear stress, and the reach of friction within minutes. With the diffusivity and a distance they also give the layer of a substance. The result has to explain any large deviation.

## Open questions

- **Which law describes slow blood for a particular person?** The laws contain neither the time in which stacks form nor the differences between persons. Data of both kinds together are rare, and we did not search for them systematically.
- **Which property of the friction do the cells of the wall respond to?** The common indices keep two numbers of a beat. Whether the peak, the change of direction, or the rate of change matters more cannot be read from indices that contain none of these.
- **How permeable are clots in patients?** The measurements used here come from the bench. The values for clots from patients in a box of Section 12 are predictions from their composition.
- **How can a learned solver show its own error at the wall?** The residual reveals the error only where it is evaluated. A cheap and reliable estimate of the error of the wall shear stress, without a reference solution, would be useful for all methods.
- **How should unknown outlets be treated?** The division of the flow between branches depends on vessels that no image shows. Assumed resistances enter the results, and a result without their uncertainty hides this.

Most of these questions concern the inputs and the walls and not the equations. A better solver does not answer them, but it can show how much the answer depends on what is unknown.

## Check yourself

The exercises use only the open text. Unless stated otherwise, the density is 1,060 kg/m³, the viscosity 3.5 mPa·s, and the rate 1.2 beats per second.

**1. A smaller artery.** An artery is 3 mm wide and carries 1 mL/s. Estimate the mean speed, the Reynolds and the Womersley number, the wall shear stress, and the entrance length. Which formulas of Section 6 can be applied, and with what reservation?

**2. Two studies.** One study reports a mean wall shear stress of 0.42 Pa in a group with arteries 8 mm wide, another 0.78 Pa in a group with arteries 6.5 mm wide. The second concludes that friction is regulated differently in its group. Is this conclusion supported?

**3. A beat in two halves.** At one point of a wall the friction is 0.5 Pa forwards during the first half of the beat and 0.3 Pa backwards during the second. Calculate TAWSS, OSI, RRT, and ECAP. What does none of them tell?

**4. A mesh for a clotting factor.** A model calculates how much of a protein reaches an injury 5 mm behind its upstream edge. The shear rate at the wall is 500 per second, the diffusivity 10⁻¹⁰ m²/s, and the first cell at the wall 50 µm thick. The authors show that the velocity no longer changes on a finer mesh. Is the mesh sufficient for their question?

**5. A denser clot.** The pressure falls by 2 mmHg over a clot of 1 mm with a permeability of 0.0011 µm². How fast does plasma seep through, and how long does it take? The viscosity of plasma is 1.2 mPa·s.

**6. A network with guarantees.** A paper states: “Our velocity has zero divergence by construction, its error is 1%, and the wall shear stress is therefore reliable.” Name two reasons why the conclusion does not follow, and one test that would support it.

**7. A projection.** A measured field contains an error in the form of a single wave of 10 mm/s. Its arrows make an angle of 60 degrees with the direction of the wave. How large is the error after a projection? Does the projection improve the slope at a wall?

**8. Pulsation.** A colleague calculates the wall shear stress of the aorta by inserting the measured flow at each moment into the formula of the parabola. Which result will be right, and which will be wrong? In which direction?

Answers

**1.** The speed is 0.14 m/s, Re is 129, Wo is 2.3, the wall shear stress 1.3 Pa, and the entrance length 2.2 cm. The formulas give the mean over the beat behind the entrance, in a straight piece. Friction reaches much of the cross-section, so the swing of the wall shear stress is only slightly larger than the steady formulas say. An artery of this size often has bends and branches within 2 cm, and there the formulas give only the size.

> **Calculation.** Exercise 1: Speed: 1 cm³ per second ÷ 0.0707 cm² = 0.14 m/s; Reynolds number: 0.1415 × 0.003 ÷ 0.0000033 = 129; Womersley number: 1.5 ÷ 0.66 = 2.3; Wall shear stress: 8 × 0.0035 × 0.1415 ÷ 0.003 = 1.3 Pa; Entrance length: 0.056 × 129 × 0.3 cm = 2.2 cm

**2.** No. If the flow was the same, the smaller width alone raises 0.42 to 0.78 Pa. It would explain the whole difference, and nothing shows that the walls react differently. The opposite is not shown either, because the width itself may be a result of regulation. The study would have to report the flow of both groups and explain why the widths differ.

> **Calculation.** Exercise 2: (8 ÷ 6.5)³ = 1.86; 0.42 × 1.86 = 0.78 Pa

**3.** TAWSS is 0.4 Pa, OSI 0.375, RRT 10 per Pa, and ECAP 0.94 per Pa. None of them tells when the friction ran backwards, whether it did so once or many times, and that its largest value was 0.5 Pa.

> **Calculation.** Exercise 3: Mean strength: (0.5 + 0.3) ÷ 2 = 0.4 Pa; Mean with the direction: (0.5 − 0.3) ÷ 2 = 0.1 Pa; OSI: ½ × (1 − 0.1 ÷ 0.4) = 0.375; RRT: 1 ÷ 0.1 = 10 per Pa; ECAP: 0.375 ÷ 0.4 = 0.94 per Pa

**4.** No. The estimate for the layer is 10 µm at this distance, and the whole layer reaches to about 30 µm. The first cell of 50 µm is thicker than that. Upstream the layer is even thinner. That the velocity no longer changes shows that the layer of friction is resolved, and the layer of the protein is much thinner. The amount that reaches the wall has to be shown to be independent of the mesh, with cells of 10 µm and less at the wall. Only if the injury bound the protein very slowly would the layer stay almost full and the coarse cell do little harm.

> **Calculation.** Exercise 4: 10⁻¹⁰ × 0.005 ÷ 500 = 10⁻¹⁵ m³; Third root: 10⁻⁵ m = 10 µm

**5.** Plasma seeps with 0.24 µm per second and needs 68 minutes. The time is an upper estimate, because only the space between the platelets and fibres is open to the plasma, and it moves faster there.

> **Calculation.** Exercise 5: Gradient: 2 mmHg per mm = 267,000 Pa per metre; 1.1 × 10⁻¹⁵ ÷ 0.0012 × 267,000 = 0.24 × 10⁻⁶ m/s; 1,000 µm ÷ 0.244 µm/s = 68 minutes

**6.** First, zero divergence does not limit the size of an error. A field can preserve the volume and be wrong everywhere. Second, the wall shear stress depends on the slope at the wall, and an error of far less than 1% of the speed can change it by a quarter if it varies over a few tens of micrometres. A test would be the error of the wall shear stress itself against a reference with a fine mesh at the wall. In a long tube with steady flow and constant viscosity, the comparison with $4\mu Q/(\pi R^3)$ would serve as well. The balance of wall friction and pressure loss alone would not, because both can be wrong by the same factor.

**7.** The part along the wave, 5 mm/s, is removed, and 8.7 mm/s remain. So 87% of the error stays. The slope at a wall is not improved in general. The projection can even create a slip at the wall, which has to be corrected in a further step.

> **Calculation.** Exercise 7: Part along the wave: 10 × cos 60° = 5 mm/s, removed; Part across: 10 × sin 60° = 8.7 mm/s, remains

**8.** The mean over the beat, with the direction counted, is right for a long tube with constant viscosity, because the swinging part cancels. The swing is much too small, and so is the mean strength (TAWSS) if the friction reverses. The Womersley number is 24, and the factor for one sine wave at the rate of the heart is 6.3. The steady formula also misses that the friction leads the flow and turns backwards. The aorta is moreover short compared with its entrance length and strongly curved, so even the mean is only an estimate.

## Limits of the evidence

The lecture teaches a theory that is well established, and most of its numbers are our own calculations. Its limits lie in the example and in the values of the material.

- **The artery is constructed.** A straight tube of 8 mm with 6 mL/s and one sine wave does not belong to a person. It is a wide carotid artery with a moderate flow, and its wall shear stress is therefore low. Real beats contain faster harmonics, and real arteries bend, branch, and move.
- **Three values are assumed.** The diffusivity of 10⁻¹⁰ m²/s, the reaction rate of 0.1 per second, and the pressure gradient of 1 mmHg per mm across the clot were chosen as round examples. The results that contain them show an order of magnitude.
- **General fluid mechanics is stated without a source.** Definitions, derivations, and classical results that stand in every textbook have no note in the margin. This includes the value of about 2,000 for the loss of order in a straight tube. Statements about single studies and disputed points have one.
- **Values of blood come from reviews and notes.** The widths of red cells, the viscosities, and the time for the formation of stacks were read in reviews and lecture notes and not in the original measurements. One of the notes gives larger cells in passing, 8 to 10 µm [Kowalewski (ed.) 2005, 3.3. Yield Stress and Thixotropy]. We followed the two reviews.
- **The laws of thinning blood rest on one set of constants.** Other published constants exist and change the results of Section 1.
- **Permeabilities come from one bench study.** Its clots formed at rest, without red cells, from proteins of humans and cattle.
- **Learned solvers are illustrated and not reviewed.** Two studies are quoted for single points. The example with an error near the wall is constructed.

The formulas can be trusted within their conditions. The numbers for blood, clots, and diffusion are examples, and a real case needs its own.

Table of evidence

The table lists the sources that carry a statement in the lecture, and what kind of text each one is.

| Source                                                                                            | Kind                                                      | Used for                                                          |
|:--------------------------------------------------------------------------------------------------|:----------------------------------------------------------|:------------------------------------------------------------------|
| Nader and others 2019 (Nader et al. 2019)                                                         | review                                                    | composition, viscosity, stacks of red cells                       |
| Wajihah and Sankar 2023 (Wajihah and Sankar 2023)                                                 | review of models                                          | size and number of red cells, narrow vessels                      |
| Vijayaratnam and others 2015 (Vijayaratnam et al. 2015)                                           | simulation study                                          | constants of the Carreau law, range of a constant viscosity       |
| Kowalewski (ed.) 2005 (Kowalewski (ed.) 2005)                                                     | lecture notes of a summer school                          | stacks, entrance length, yield stress, measured wall shear stress |
| Tong, two chapters of lecture notes (Tong, Fluid Mechanics ch. 1–2) (Tong, Fluid Mechanics ch. 3) | lecture notes                                             | speed of sound, spreading of momentum, no-slip                    |
| Painter and others 2006 (Painter et al. 2006)                                                     | mathematical article                                      | history and derivation of the pulsating flow                      |
| Williamson and others 2024 (Williamson et al. 2024)                                               | review of experiments                                     | mean and peak Reynolds numbers                                    |
| Xiang and others 2011 (Xiang et al. 2011)                                                         | 119 aneurysms of one centre, simulated flow, looking back | indices of the wall shear stress                                  |
| Bhatia and others 2013 (Bhatia et al. 2013)                                                       | survey of mathematics                                     | splitting of vector fields                                        |
| Maidu and others 2026 (Maidu et al. 2026 (preprint))                                              | preprint, simulated data of six patients                  | age of the blood as an equation                                   |
| Wufsus and others 2013 (Wufsus et al. 2013)                                                       | bench experiment                                          | permeability of clots                                             |
| Westerhof and others 2009 (Westerhof et al. 2009)                                                 | review                                                    | Windkessel                                                        |
| Kim and Tithof 2025 (Kim and Tithof 2025)                                                         | preprint, tutorial                                        | one-dimensional models                                            |
| Raissi and others 2018 (Raissi et al. 2018)                                                       | preprint, simulated data                                  | constant in the pressure                                          |
| Arzani and others 2021 (Arzani et al. 2021)                                                       | simulated data without noise                              | conditions and points near the wall                               |

Sources and their kind. “Simulated data” means that the reference was itself a simulation.

No source in this table shows that a calculated index predicts the course of a patient.

## Further reading

These texts explain a part of the lecture more fully.

- **Fluid mechanics from the beginning:** Tong’s lecture notes, with the stress tensor and simple viscous flows in the chapter on viscosity (Tong, Fluid Mechanics ch. 3).
- **Blood as a material:** Nader and others on red cells, stacks, and viscosity (Nader et al. 2019).
- **Pulsating flow:** Painter and others derive the solution step by step with a power series and extend it to a moving wall (Painter et al. 2006).
- **Windkessel:** Westerhof and others on its history, its elements, and its limits (Westerhof et al. 2009).
- **Models along the vessel:** Kim and Tithof with a complete numerical recipe (Kim and Tithof 2025), and Shi and others with a comparison of lumped and one-dimensional models (Shi et al. 2011).
- **Splitting a vector field:** Bhatia and others on boundary conditions and applications (Bhatia et al. 2013).
- **Permeability of clots:** Wufsus and others with measurements and models side by side (Wufsus et al. 2013).

These lectures of the other series use the module most:

- **cm1** and **cm4** treat blood, friction, and the pulsating flow in more depth, and **cm5** turns to three dimensions.
- **cm2** and **cm3** are about lumped and one-dimensional models.
- **pn1**, **pn2**, and **pn4** train networks on the equations of this lecture, and **hc8** reconstructs flow from images.
- **t1** and **t3** calculate clotting in flowing blood, **t5** uses the age of the blood, **t6** the indices of the wall, and **t9** the clot as a sponge.

## References

- Arzani et al. 2021. Uncovering near-wall blood flow from sparse data with physics-informed neural networks. https://arxiv.org/abs/2104.08249
- Bhatia et al. 2013. The Helmholtz-Hodge Decomposition-A Survey. https://www.sci.utah.edu/~hbhatia/pubs/2013_TVCG_survey.pdf
- Kim and Tithof 2025. One-dimensional modeling of blood flow: A comprehensive yet concise review. https://arxiv.org/abs/2508.18484
- Kowalewski (ed.) 2005. Blood Flow Modelling and Diagnostics (ABIOMED Lecture Notes 6). http://bluebox.ippt.pan.pl/~tkowale/bf2005/bf2005_book.pdf
- Maidu et al. 2026 (preprint). Left atrial flow and thrombosis risk from 4D CT contrast dynamics by physics-informed neural network and indicator dilution theory. https://www.biorxiv.org/content/10.64898/2026.03.31.715623.full.pdf
- Nader et al. 2019. Blood Rheology: Key Parameters, Impact on Blood Flow, Role in Sickle Cell Disease and Effects of Exercise. https://pmc.ncbi.nlm.nih.gov/articles/PMC6842957/
- Painter et al. 2006. Pulsatile blood flow, shear force, energy dissipation and Murray's Law. https://pmc.ncbi.nlm.nih.gov/articles/PMC1590016/
- Raissi et al. 2018. Hidden Fluid Mechanics: A Navier-Stokes Informed Deep Learning Framework for Assimilating Flow Visualization Data. https://arxiv.org/abs/1808.04327
- Shi et al. 2011. Review of Zero-D and 1-D Models of Blood Flow in the Cardiovascular System. https://pmc.ncbi.nlm.nih.gov/articles/PMC3103466/
- Tong, Fluid Mechanics ch. 1–2. Fluid Mechanics. https://davidtong.org/pdfs/teaching/fluid-mechanics/fluids1.pdf
- Tong, Fluid Mechanics ch. 3. 3 The Navier-Stokes Equation. https://davidtong.org/pdfs/teaching/fluid-mechanics/fluids2.pdf
- Vijayaratnam et al. 2015. The Impact of Blood Rheology on Drug Transport in Stented Arteries: Steady Simulations. https://pmc.ncbi.nlm.nih.gov/articles/PMC4466567/
- Wajihah and Sankar 2023. A review on non-Newtonian fluid models for multi-layered blood rheology in constricted arteries. https://pmc.ncbi.nlm.nih.gov/articles/PMC9886544/
- Westerhof et al. 2009. The arterial Windkessel. https://link.springer.com/content/pdf/10.1007/s11517-008-0359-2.pdf
- Williamson et al. 2024. Literature Survey for In-Vivo Reynolds and Womersley Numbers of Various Arteries and Implications for Compliant In-Vitro Modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC11319390/
- Wufsus et al. 2013. The Hydraulic Permeability of Blood Clots as a Function of Fibrin and Platelet Density. https://pmc.ncbi.nlm.nih.gov/articles/PMC3628570/
- Xiang et al. 2011. Hemodynamic-Morphologic Discriminants for Intracranial Aneurysm Rupture. https://pmc.ncbi.nlm.nih.gov/articles/PMC3021316/
