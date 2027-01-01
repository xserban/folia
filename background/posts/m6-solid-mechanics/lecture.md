# Solid mechanics and constitutive models

Source: https://xserban.github.io/folia/background/posts/m6-solid-mechanics/ · Version 0.12 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Brown et al. 2025, Section 2 Anatomical model construction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture teaches the solid mechanics behind models of soft tissue and blood clots: how a large deformation is described, which forces act inside a body, how a material is described by a stored energy, what fibres, time, muscle, and growth add, and what a neural network can learn of it. It follows one strip cut from an artery, and the artery itself, with their numbers from the first section to the last. No other lecture is needed beforehand.*

## Introduction

A model of an artery, a heart, or a blood clot has to say what happens when the tissue is pulled, pressed, or held. An elastic modulus, one number from a table, seems to answer this. For steel it does. Soft tissue can be stretched by tens of percent, becomes stiffer on the way, answers differently in different directions, and relaxes while it is held. One number then describes one state of one test.

This lecture gives the part of solid mechanics that is needed to read such a model, to use it, and to judge it. It needs calculus and matrices, and no earlier course on mechanics. A reader who knows the small deformations of steel will meet familiar words with a new meaning.

**Running example.** A strip is cut from the wall of an artery, along the length of the vessel. A machine holds its two ends, pulls it slowly, and records the force. All values are constructed and rounded.

| Quantity                             | Value                          |
|:-------------------------------------|:-------------------------------|
| Length, width, and thickness at rest | 10 mm, 4 mm, and 1 mm          |
| Length when pulled                   | 15 mm                          |
| Force at this length                 | 42.2 mN                        |
| Volume                               | 40 mm³, and it does not change |

The strip of the running example.

The force is the weight of 4.3 g.

> **Calculation.** Weight with the same force: 42.2 mN ÷ 9.81 m/s² = 4.3 g

The artery from which it was cut returns as well. It is the common carotid artery of the module on blood flow, with an inner radius of 4 mm under a blood pressure of 100 mmHg. We add a wall of 1 mm. Without blood, our artery shrinks to an inner radius of 2.25 mm and a wall of 1.5 mm.

> **Calculation.** The artery without pressure: The length of the vessel is held, so the cross-section of the wall keeps its area; Under pressure: π × (5² − 4²) = 28.3 mm²; At rest: π × (3.75² − 2.25²) = 28.3 mm²

The strip and the artery belong to the same tissue, and the lecture asks whether what was measured on the one can predict the other. The answer comes in three steps. The strip gives a law for the soft part of the wall (Sections 1 to 7). This law cannot hold the blood pressure, because fibres that the test of the strip did not stretch carry most of the load (Section 8). Even the law with fibres assumes that the tissue has no memory and no stress of its own, and both assumptions are given up at the end (Sections 9 and 10).

**Outline.** Section 1 describes a change of shape, first with one number and then with a matrix. Section 2 introduces the two kinds of stress. Section 3 balances the forces in a ring, at every point, and in a computer program, as far as possible without a law of the material. Section 4 recalls the law for small deformations with its two constants and shows where it fails. Section 5 replaces it by a stored energy. Section 6 treats materials that keep their volume and the pressure that the shape does not reveal. Section 7 asks how constants are found and what one test cannot tell. Section 8 adds fibres, and Section 9 adds time. Section 10 turns to active tension, residual stress, and growth, which living tissue adds. Section 11 compares the ways in which a neural network can solve such problems or learn a law.

## Background: forces, energies, and matrices

**In short.** A body at rest is in balance: all forces on any part of it add up to zero. Work is force times distance, and an elastic body stores the work done on it. A matrix turns one arrow into another, and its determinant tells how volumes change.

**Forces and units.** A newton (N) is the force that gives one kilogram an acceleration of 1 m/s². The forces on a small strip of tissue are thousandths of a newton (mN). Force per area has the unit pascal (Pa), and 1 kPa is 1 mN per mm². This makes calculations with small samples easy: millimetres, millinewtons, and kilopascals fit together without factors. A blood pressure of 100 mmHg is 13.3 kPa.

**Balance.** The deformations of this lecture are slow enough that the mass of the tissue does not matter. Then the forces on the whole body, and on every part that we cut out in thought, add up to zero. Cutting in thought is the main tool of mechanics. It makes the forces inside a body visible as forces on a cut.

**Energy and slope.** If a force $f$ lengthens a body by $d\ell$, it does the work $f\,d\ell$. An elastic body stores this work and returns it when it is released. The force is therefore the slope of the stored energy over the length. Section 5 uses this to derive a whole law of a material from one function. The unit of energy is the joule (J), and an energy per volume of 1 kJ/m³ is the same as 1 kPa.

**Matrices.** A matrix $A$ turns an arrow $\mathbf a$ into the arrow $A\mathbf a$. The matrix $I$ leaves every arrow unchanged. $A^{\mathsf T}$ is the matrix with rows and columns exchanged, $A^{-1}$ undoes $A$, and the determinant $\det A$ is the factor by which $A$ changes volumes. $\operatorname{diag}(a,b,c)$ has $a$, $b$, and $c$ on the diagonal and zeros elsewhere. The trace $\operatorname{tr}A$ is the sum of the diagonal.

**Letters.** Capital $\mathbf X$ is the place of a point of the tissue at rest, and small $\mathbf x$ is its place now. $\lambda$ is a stretch, $G$ the shear modulus, and $p$ the unknown pressure inside the tissue that Section 6 explains. The pressure of the blood is written $p_\mathrm{in}$. Other lectures write $\mu$ for the shear modulus (**t4**) or $q$ for the unknown pressure (**hc3**), and in the lectures on heart muscle (**cm6**) and on growth and ageing (**cm12**) the letter $p$ is the blood pressure.

## 1. Stretch and deformation

**In short.** A stretch is the present length divided by the length at rest. In a body it differs with the direction and from point to point, and a matrix, the deformation gradient, holds all of it. The matrix also contains the turning of the body, which causes no stress. Measures of strain for large deformations remove the turning. The usual strain of small deformations does not.

### One strip

Pull the strip from 10 to 15 mm. Its *stretch* is the ratio of the two lengths,

$$
\lambda = \frac{\text{length now}}{\text{length at rest}} = \frac{15}{10} = 1.5 .
$$

A stretch of 1 means no change, above 1 the strip is longer, and below 1 it is shorter. The stretch has no unit, and it does not depend on the size of the sample. A strip of 20 mm pulled to 30 mm is stretched as much as ours.

The strip also becomes narrower and thinner. Soft tissue is mostly water, and its volume hardly changes when it is pulled. We assume for now that it does not change at all, and that the strip shrinks equally in width and thickness. Both must then shrink by the factor $1/\sqrt\lambda$, because the three factors multiply to one:

$$
\lambda\cdot\frac{1}{\sqrt\lambda}\cdot\frac{1}{\sqrt\lambda} = 1 .
$$

The pulled strip is 15 mm long, 3.27 mm wide, and 0.82 mm thick. Its volume is still 40 mm³.

> **Calculation.** Shape of the pulled strip: 1 ÷ √1.5 = 0.816; Width 4 × 0.816 = 3.27 mm, thickness 0.82 mm; Volume: 15 × 4 × 1 ÷ 1.5 = 40 mm³

### From a strip to a matrix

In the wall of a beating heart the stretch differs from place to place and with the direction. To record it, we mark a point of the tissue by its place at rest $\mathbf X$ and follow it to its present place $\mathbf x(\mathbf X)$. A very short arrow $d\mathbf X$ drawn on the tissue at rest becomes another arrow $d\mathbf x$. The rule that connects the two is the matrix of the derivatives,

$$
d\mathbf x = F\,d\mathbf X, \qquad F = \frac{\partial\mathbf x}{\partial\mathbf X} .
$$

$F$ is the deformation gradient. Close to a point every smooth deformation acts like this one matrix. In the materials of this lecture, the stress at the point depends on the deformation only through this matrix. Two things come in addition: the unknown pressure of Section 6 and the history in Section 9.

For the strip, with its length along the first axis, the matrix is

$$
F = \operatorname{diag}\!\left(\lambda,\ \tfrac{1}{\sqrt\lambda},\ \tfrac{1}{\sqrt\lambda}\right) = \operatorname{diag}(1.5,\ 0.816,\ 0.816).
$$

An arrow along the strip becomes 1.5 times as long, and an arrow across it shrinks to 82%. The determinant

$$
J = \det F
$$

is the present volume of a small piece divided by its volume at rest. For the strip it is 1. A tissue that keeps its volume has $J = 1$ at every point. This is the same statement as the divergence of zero for a fluid (**M5**, section 2), once as a total and once as a rate.

Every measure of deformation refers to a state at rest, the reference configuration. In a laboratory the state at rest can be seen. In a patient it cannot, because an artery or a heart in an image always carries a pressure. Models then often take the imaged shape as the state at rest. A review of heart modelling notes that imaging in the living body cannot capture the unloaded shape or the residual stresses [Brown et al. 2025, Section 2 Anatomical model construction].

**To remember.** Ask of every stretch or strain to which state it refers. In the middle of its wall, our artery is stretched by about half relative to the empty vessel and not at all relative to an image under pressure. The constants of a law belong to one of these states and change their meaning in the other.

### Turning is not deforming

A piece of tissue can turn without any deformation. In a beating heart both happen together. The matrix $F$ contains both: a pure turn by the angle $\theta$ has the matrix $R$ with $\cos\theta$ and $\sin\theta$ as entries, which is not $I$ although nothing was stretched. Stress arises from the stretching only. So the turn has to be removed.

This is done by looking at lengths. The squared length of the new arrow is

$$
|d\mathbf x|^2 = (F d\mathbf X)\cdot(F d\mathbf X) = d\mathbf X\cdot(C\,d\mathbf X), \qquad C = F^{\mathsf T}F .
$$

If the tissue is turned in addition, $F$ becomes $RF$. Because $R^{\mathsf T}R = I$, the product $C$ stays the same. The matrix $C$, the right Cauchy-Green tensor, holds the squared stretches of all directions and nothing about the turn. For the strip it is $\operatorname{diag}(\lambda^2, 1/\lambda, 1/\lambda)$.

The usual strain of engineering does not remove the turn. The small strain $\varepsilon = \tfrac12(F + F^{\mathsf T}) - I$ gives the change of length divided by the length for every direction, as long as all stretches are close to one and all turns are tiny. Figure 1 compares it with the Green-Lagrange strain $E = \tfrac12(C - I)$, which is built from $C$.

**Figure 1.** A turned square seems compressed in the small strain. The dashed square is at rest, the full one is now. At a stretch of 1 nothing is deformed, and $E$ is zero at every angle, while the small strain reports a shortening of 13% at 30 degrees. *Try:* set the turn to 0 and the stretch to 1.02: now both strains agree. *Simplified:* two dimensions, and the turn follows after the stretch.

Our strip has three strains at the same length, depending on the definition. The change of length over the length at rest gives 0.50, the Green-Lagrange strain 0.625, and the logarithm of the stretch 0.405. For a stretch of 1.01, all three lie between 0.0099 and 0.0101. Without the definition, a strain of 0.5 in a paper on soft tissue is not a complete statement.

> **Calculation.** Three strains at the stretch 1.5: 1.5 − 1 = 0.50; (1.5² − 1) ÷ 2 = 0.625; ln 1.5 = 0.405

Turning misleads the small strain already at modest angles. A tissue that is stretched by only 0.1% and turned by 0.1 radian, about 6 degrees, shows a small strain of −0.4%, a compression where there is an extension. In a slender body, small strains are therefore no permission to use the small strain.

> **Calculation.** A small stretch and a small turn: Green-Lagrange strain: (1.001² − 1) ÷ 2 = 0.0010; Small strain: 1.001 × cos(0.1) − 1 = −0.0040

**To remember.** Use the small strain only if the strains are small and half the squared turn, in radians, is much smaller than the strains. A turn of 6 degrees is already too large for a strain of 0.1%. A long and slender body that bends or twists violates the second condition long before the first.

### Numbers that do not depend on the axes

Let $\lambda_1$, $\lambda_2$, and $\lambda_3$ be the stretches along the three directions in which a piece is only lengthened or shortened and not sheared. In the strip these are the directions along and across it. A material without preferred direction can only respond to quantities that do not depend on the choice of the axes. Three invariants contain all of them:

$$
I_1 = \operatorname{tr}C = \lambda_1^2 + \lambda_2^2 + \lambda_3^2, \qquad
I_2 = \lambda_1^2\lambda_2^2 + \lambda_2^2\lambda_3^2 + \lambda_3^2\lambda_1^2, \qquad
I_3 = \det C = J^2 .
$$

At rest they are 3, 3, and 1. $I_1$ measures how much lengths have changed, averaged over all directions: the mean of the squared stretch is $I_1/3$. $I_2$ does the same for areas. For the strip,

$$
I_1 = \lambda^2 + \frac{2}{\lambda}, \qquad I_2 = 2\lambda + \frac{1}{\lambda^2},
$$

which gives 3.583 and 3.444 at the stretch 1.5.

> **Calculation.** Invariants of the strip: I₁ = 1.5² + 2 ÷ 1.5 = 3.583; I₂ = 2 × 1.5 + 1 ÷ 1.5² = 3.444

Turn and stretch separated

**Separation.** Every $F$ with positive determinant can be written in exactly one way as $F = RU$, with a turn $R$ and a symmetric matrix $U$ with positive stretches. This is the polar decomposition. In the axes that belong to $U$, the tissue is stretched by three numbers $\lambda_1, \lambda_2, \lambda_3$ without any shear. These principal stretches are the singular values of $F$, so they can be calculated with any library for linear algebra. $C = U^2$ has the squares as its eigenvalues.

**Three strains.** The small strain follows from $E = \tfrac12(F^{\mathsf T}F - I)$ if $F = I + H$ and the product $H^{\mathsf T}H$ is left out. This product contains the squared turn. For a pure turn by $\theta$, half of it is $1 - \cos\theta$ and cancels the false shortening $\cos\theta - 1$.

## 2. Force per area, then and now

**In short.** Stress is force per area. The pulled strip has a smaller cross-section than the strip at rest, so one force gives two stresses. The nominal stress uses the area at rest and is what a testing machine reports. The true stress uses the present area and is what the tissue bears. For a strip of constant volume the true stress is the nominal one times the stretch.

### One force, two areas

The machine pulls with 42.2 mN. To compare the strip with a wider one, the force is divided by an area. There are two candidates, and both are in use.

- The nominal stress $P$ divides by the area at rest. It is also called the engineering stress or the first Piola-Kirchhoff stress. It needs no measurement of the strip during the pull.
- The true or Cauchy stress $\sigma$ divides by the present area. It tells how hard the tissue is loaded, and it enters the balance of forces in the present shape.

If the volume stays the same, a strip that is $\lambda$ times as long has a cross-section $\lambda$ times smaller. Therefore

$$
\sigma = \lambda P .
$$

At rest the cross-section is 4 mm², in the pulled strip 2.67 mm². The same 42.2 mN give a nominal stress of 10.56 kPa and a true stress of 15.83 kPa. The ratio is the stretch, 1.5.

> **Calculation.** Two stresses from one force: Area at rest: 4 × 1 = 4 mm², so 42.2 ÷ 4 = 10.56 kPa; Present area: 4 ÷ 1.5 = 2.67 mm², so 42.2 ÷ 2.67 = 15.83 kPa

**Figure 2.** One force, two stresses. Both curves describe the strip of the example, and the shaded strip shows its present cross-section. They start with the same slope and drift apart as the cross-section shrinks. *Try:* go below 1, where the strip is pressed: now the cross-section grows, and the nominal stress is the larger one in size. *Simplified:* the strip keeps its volume and stays straight when it is pressed. A real strip would bend sideways.

A modulus that was fitted to nominal stress gives wrong forces when it is used as if it belonged to true stress. In the strip at a stretch of 1.5 the calculated force is then one third too small.

> **Calculation.** Nominal stress taken for true stress: 10.56 kPa × 2.67 mm² = 28.1 mN; 28.1 ÷ 42.2 = 0.67

**To remember.** Convert before comparing. Two curves of stress over stretch can only be compared after both are nominal or both are true. If a paper does not say which one it plots, look for “force per undeformed area” in its methods.

### A stress for every direction

The areas above belong to a cut straight across the strip. On a slanted cut the same force acts on a larger area and at an angle. The module on blood flow (**M5**, section 3) introduced the stress as a rule that turns a direction into a force, and the same rule holds here. For a cut with the unit arrow $\mathbf n$ perpendicular to it, the force per area on the cut is

$$
\mathbf t = \sigma\,\mathbf n .
$$

$\sigma$ is now a matrix of three rows and three columns, which is symmetric because small pieces do not start to spin by themselves. The entries on the diagonal pull or push across a cut, and the others act along it as shear stress. For the pulled strip only one entry is different from zero, $\sigma_{11} = 15.83$ kPa. The sides of the strip are free, and nothing pushes on them.

In a fluid at rest, the stress is the same push in all directions. In a solid at rest it can be different in every direction, as in the strip. This is what distinguishes the two: a solid can carry shear without moving.

Many computer programs store the shape at rest and calculate on it. They use the nominal stress as a matrix $P$. It turns the direction of a surface at rest into the present force on it.

Conversion in general, and a third stress

An area at rest with the arrow $\mathbf N\,dA$ becomes the area $\mathbf n\,da = J F^{-\mathsf T}\mathbf N\,dA$ (Nanson’s formula). Both stresses must give the same force, $P\,\mathbf N\,dA = \sigma\,\mathbf n\,da$. Hence

$$
P = J\,\sigma F^{-\mathsf T}, \qquad \sigma = \frac1J\,P F^{\mathsf T} .
$$

For the strip, $J = 1$ and $F_{11} = \lambda$, which returns $P = \sigma/\lambda$. $P$ is not symmetric in general, because it connects a direction at rest with a force now. The order of its entries is not the same in all texts: in the chapter by Ogden, the matrix called nominal stress is the transpose of the first Piola-Kirchhoff stress [Ogden 2017, Section 2.2 Stress and Equilibrium].

Many programs and papers use the second Piola-Kirchhoff stress $S = F^{-1}P$. It is symmetric and does not change when the body turns. Its meaning is less direct, because the force itself is carried back to the shape at rest. For the strip it is $P/\lambda = 7.04$ kPa. Its natural partner is the strain $E$, as $P$ is the partner of $F$: $P$ times the change of $F$ and $S$ times the change of $E$ both give the work per volume at rest. With the stored energy $W$ of Section 5, $S = 2\,\partial W/\partial C$ for materials whose volume may change. For constant volume the unknown pressure of Section 6 comes in addition, as for $P$.

> **Calculation.** Third stress of the strip: 10.56 ÷ 1.5 = 7.04 kPa

## 3. Balance of forces

**In short.** Every part of a body at rest is pushed and pulled by forces that add up to zero. For a round tube under pressure, without load from outside, this alone gives the mean stress along the circumference: pressure times present inner radius divided by present thickness, whatever the wall is made of. How the stress is distributed inside the wall, and which shape belongs to which pressure, does need a law of the material. Programs solve the balance in a weaker form that allows a mesh of simple pieces.

### A ring under pressure

Cut a ring of the height $H$ from the artery, and cut it in thought into two halves. The blood pushes the upper half upwards. The two cut ends hold it down.

The push of the blood on a curved surface looks complicated, because its direction changes along the surface. Its upward part is simple. It is the pressure times the area that one sees from above, the width $2r$ times the height $H$. The two cut ends have the area $hH$ each, with the wall thickness $h$. If the mean stress on them is $\bar\sigma_\theta$, the balance reads

$$
p_\mathrm{in}\,2r H = \bar\sigma_\theta\,2hH .
$$

The height cancels, and

$$
\bar\sigma_\theta = \frac{p_\mathrm{in}\,r}{h} .
$$

This is often called Laplace’s law. The stress along the circumference is called the hoop stress. Here $r$ is the present inner radius and $h$ the present thickness. With this radius the formula holds exactly for the mean over the thickness, also for a thick wall, if the pressure outside is zero.

The artery under 100 mmHg has an inner radius of 4 mm and a wall of 1 mm. The mean hoop stress is 53 kPa, four times the blood pressure. The law of the wall was not used, and it was not needed.

> **Calculation.** Mean hoop stress of the artery: 100 mmHg = 13.3 kPa; 13.3 × 4 ÷ 1 = 53 kPa

**Figure 3.** The mean stress in the wall follows from three numbers. The arrows of the blood push the half ring upwards, and the two cut ends hold it with the same force. *Try:* double the radius at the same thickness, or halve the thickness: both double the stress. *Simplified:* the pressure outside is zero, and the blood does not move.

A cut straight across the vessel gives the stress along it. If the vessel is closed at its end, the pressure pushes on the circle $\pi r^2$, and for a thin wall the ring $2\pi r h$ holds it. The mean stress along the vessel from the pressure is then $p_\mathrm{in}r/(2h)$, half as large. In the body an artery is in addition held stretched along its length by its surroundings, which adds to this. For a thin sphere every cut gives the same half value, a formula that lectures on the heart use (**cm12**, section 2). A textbook derivation for thin vessels notes that such a stress is a result of the balance alone, without dependence on the material [Roylance 2001a, PRESSURE VESSELS].

A modeller has to insert the *present* radius and thickness. At rest our artery has a radius of 2.25 mm and a wall of 1.5 mm. With these numbers the formula gives 20 kPa, 2.7 times too little. Pressure makes a soft vessel wider and its wall thinner, and both raise the stress.

> **Calculation.** The same with the sizes at rest: 13.3 × 2.25 ÷ 1.5 = 20 kPa; 53 ÷ 20 = 2.7

**To remember.** The mean hoop stress in the wall of a round vessel needs a pressure and two present lengths, and no constants of the tissue. Use it to check a simulation at rest: if the mean hoop stress differs from $p_\mathrm{in}r/h$ in a straight, round piece with the same wall thickness all round, without load from outside, and far from ends, branches, and narrowings, something is wrong. Near these places, neighbouring rings help to carry the load, and the formula does not hold for a single ring. Agreement does not show that the law of the wall is right, because every law passes.

### What the balance does not tell

In a wall of 1 mm on a radius of 4 mm the stress need not be the same inside and outside. Consider a thin layer of the wall between the radii $r$ and $r + dr$. The neighbouring layers press on it with the radial stress $\sigma_r$, and its own hoop stress holds it. The same balance of a half ring, now for the layer, gives

$$
\frac{d\sigma_r}{dr} = \frac{\sigma_\theta - \sigma_r}{r} .
$$

At the inner surface $\sigma_r = -p_\mathrm{in}$, and outside it is zero. Summed over the wall,

$$
p_\mathrm{in} = \int_{r_i}^{r_o}\frac{\sigma_\theta - \sigma_r}{r}\,dr .
$$

The blood pressure is carried by the *difference* between the hoop stress and the radial stress. The balance says what this integral must be. It does not say how the difference is distributed over the wall, and it does not say at which radius the artery comes to rest. Both depend on the law of the material. Section 8 uses this formula to inflate the artery.

### Balance at every point

In a body of any shape the cut is made around a tiny cube. If the stress is the same on two opposite faces, the forces cancel. A net force arises only if the stress changes from place to place. The sum over all faces is the divergence of the stress, and the balance at every point is

$$
\nabla\cdot\sigma = 0 ,
$$

or, written in the shape at rest with the nominal stress, $\operatorname{Div}P = 0$. These are three equations, one for each direction. If the weight of the tissue matters, or if it is accelerated, these forces appear on the right-hand side. This equation inside the body, together with what is prescribed at its surface, is called the strong form.

At the surface there are two kinds of conditions. At some places the position is given, for example where the clamps hold the strip. This is an essential boundary condition. At other places the force per area $\sigma\mathbf n$ is given, for example $-p_\mathrm{in}\mathbf n$ where blood pushes. This is a natural boundary condition. A free surface is a surface with a given force, namely zero.

Three equations are not enough for the six independent entries of the stress. The balance has to be completed by a law that connects the stress with the deformation. Everything from Section 4 on is about this law.

### Virtual work, and the way to a program

Most programs do not demand the balance at every point. They use another formulation that says the same and is easier to approximate. Imagine that the body, in its final position, is moved a little further by any small displacement $\delta\mathbf u$ that respects the clamps, a virtual displacement. If the body is in balance, the work of the outer forces on this imagined motion equals the work that the stresses do on the change of shape:

$$
\int_{V} P : \delta F\,dV = \int_{A} \mathbf t_0\cdot\delta\mathbf u\,dA .
$$

Here $\mathbf t_0$ is the force per area at rest, $\delta F$ the change of $F$ caused by $\delta\mathbf u$, and the sign $:$ multiplies the matrices entry by entry and adds up. This is the principle of virtual work. If it holds for *every* allowed $\delta\mathbf u$, and the stress is smooth, it is equivalent to the balance at every point. It contains no derivative of the stress, so it also makes sense for a shape made of simple pieces with kinks between them. For a heated rod, **M1**, section 3, derives the same form under the name weak form.

The finite element method uses this freedom (**M2**, section 2). The body is divided into small elements. Within each, the displacement is a simple function that is determined by the displacements of the corners, the nodes. The principle is then demanded only for motions of the nodes. For each node and direction this gives one equation: the forces with which the neighbouring elements pull at the node, and the load on it, add up to zero.

**A program by hand.** Two strips of the same tissue, each 10 mm long at rest, are joined end to end. The first has our cross-section of 4 mm², the second only 2 mm². The ends are held 30 mm apart. Where is the joint?

The only unknown is the place $x$ of the joint. For the force in each strip we use the law that Section 5 derives, a nominal stress of $G(\lambda - \lambda^{-2})$ with $G = 10$ kPa. The balance at the joint is

$$
R(x) = 4\cdot 10\,(\lambda_1 - \lambda_1^{-2}) - 2\cdot 10\,(\lambda_2 - \lambda_2^{-2}) = 0, \qquad \lambda_1 = \frac{x}{10},\quad \lambda_2 = \frac{30-x}{10} .
$$

We start in the middle, $x = 15$ mm. The wide strip pulls with 42.2 mN and the narrow one with 21.1 mN, so 21.1 mN are not balanced. The slope of $R$ there is 9.56 mN per mm. Newton’s method divides the one by the other and moves the joint by 2.21 mm to the left. After two more steps the joint rests at 12.88 mm, and both strips pull with 27.4 mN.

> **Calculation.** Place of the joint by Newton’s method: At 15 mm: 4 × 10.56 − 2 × 10.56 = 21.1 mN, slope 9.56 mN per mm, step 2.21 mm; At 12.79 mm: −0.95 mN, slope 10.6 mN per mm; At 12.88 mm: below 0.01 mN; Stretches 1.29 and 1.71, force 27.4 mN in both

A program for a whole heart does the same with many thousands of unknowns. $R$ becomes a long list, and its slope a large matrix, the stiffness matrix, which has to be calculated from the law of the material (**t4**, section 5).

**To remember.** A solver that uses Newton’s method (**M2**, section 8) needs two things from a law: the stress for a given deformation, and the change of the stress for a small change of the deformation. If a law, learned or written, gives a good stress and a bad slope, such a solver can converge slowly or not at all.

Derivation of virtual work, and loads that follow the surface

Multiply $\operatorname{Div}P = 0$ by $\delta\mathbf u$ and integrate over the body at rest. The product rule gives $\operatorname{Div}(P^{\mathsf T}\delta\mathbf u) = (\operatorname{Div}P)\cdot\delta\mathbf u + P:\delta F$, because $\delta F$ is the matrix of the derivatives of $\delta\mathbf u$. The divergence theorem turns the left-hand side into an integral over the surface of $(P\mathbf N)\cdot\delta\mathbf u$. At clamped places $\delta\mathbf u = 0$, and elsewhere $P\mathbf N = \mathbf t_0$. What remains is the principle of virtual work. With a weight $\mathbf b_0$ per volume at rest and an acceleration $\ddot{\mathbf u}$, the balance is $\operatorname{Div}P + \mathbf b_0 = \rho_0\ddot{\mathbf u}$ with the density $\rho_0$ at rest, and both terms return under the integral over the volume. Going back, a $\delta\mathbf u$ that differs from zero only near one point shows that $\operatorname{Div}P$ must vanish there.

**Loads.** A weight hung on the strip is a dead load: the force stays the same, whatever the strip does. Blood pressure is different. It always acts perpendicular to the present surface, and the force on a patch grows with the patch. Written in the shape at rest it is $\mathbf t_0 = -p_\mathrm{in}\,J F^{-\mathsf T}\mathbf N$, which depends on the solution. A program that keeps the direction and the area of the surface at rest loads an inflated artery wrongly. A comparison of programs for heart mechanics therefore contains a test for pressure conditions that change with the deformed surface [Land et al. 2015, Methods].

## 4. Small deformations: Hooke’s law and its two constants

**In short.** For small deformations the stress is proportional to the strain. Young’s modulus says how hard a material is to lengthen, and Poisson’s ratio how much it narrows. For a material without preferred direction these two suffice. Soft tissue leaves the range of this law at stretches of a few percent. A modulus of soft tissue is then a slope at one stretch and not a constant.

### Young’s modulus and Poisson’s ratio

Pull a bar by a small strain $\varepsilon$. For small strains all definitions of strain and stress from Sections 1 and 2 agree, and the stress is proportional to the strain:

$$
\sigma = E\,\varepsilon .
$$

From here on, the letter $E$ no longer stands for the strain of Section 1. The factor $E$ is Young’s modulus, a stress. It is the stress that would double the length, if the law held so far. While the bar becomes longer, it becomes narrower. Poisson’s ratio $\nu$ is the strain across the bar divided by the strain along it, with the sign reversed. If the volume stays the same, the two directions across must share the loss equally, so $\nu = 1/2$. Most solids become slightly larger when pulled and have a smaller value.

A homogeneous material without preferred direction needs only these two. A single pulling test gives both [Mihai and Goriely 2017, Introduction], if the width is measured as well as the length. Two other constants are often more convenient and can be calculated from them. The shear modulus $G$ is the resistance to a change of shape, and the bulk modulus $K$ the resistance to a change of volume:

$$
G = \frac{E}{2(1+\nu)}, \qquad K = \frac{E}{3(1-2\nu)} .
$$

For a material that keeps its volume, $\nu = 1/2$, the first gives $E = 3G$ and the second an infinite $K$.

Near rest, our strip has the shear modulus 10 kPa and therefore Young’s modulus 30 kPa. For comparison, a course on materials uses for steel 207 GPa and a Poisson’s ratio of 0.3 [Roylance 2000a, Example 2], which is seven million times as much.

> **Calculation.** Steel against the strip: 207 GPa = 207,000,000 kPa; 207,000,000 ÷ 30 = 6.9 million

### Why the law fails for soft tissue

Apply Hooke’s law to the strip at the stretch of 1.5, where the strain is 0.5. It fails in three ways.

- **The stress depends on the reading.** The law gives $30\times0.5 = 15$ kPa. Read as a nominal stress, this is 42% too much. Read as a true stress, it is 5% too little. [Calculation: Hooke’s law at a strain of 0.5: Against the nominal stress: 15 ÷ 10.56 = 1.42; Against the true stress: 15 ÷ 15.83 = 0.95; Pressed to half the length: 10 × (0.5 − 1 ÷ 0.5²) = −35 kPa, and 30 × (−0.5) = −15 kPa] That one of the two is close is an accident of this stretch. Pressed to half its length, the strip carries a nominal stress of −35 kPa, and the law says −15 kPa.
- **The volume is lost.** With $\nu = 1/2$, the law narrows the strip by 25% in width and thickness. The result has 34 mm³ in place of 40 mm³. [Calculation: Volume in Hooke’s law: Width and thickness: 1 − 0.5 × 0.5 = 0.75 of the values at rest; 15 × 3 × 0.75 = 33.8 mm³, where 40 mm³ are needed] The condition “constant volume” in Hooke’s law holds only as long as the squares of the strains can be neglected.
- **A turn causes stress.** Section 1 showed that the small strain reports a deformation where a body only turns.

These three faults come from geometry, and they would occur for rubber as well. Real tissue adds a fourth. Its stiffness rises with the stretch, because wavy fibres become straight and begin to carry load (Section 8). In general, the response of a nonlinear elastic material is described by functions of the deformation and not by constants [Mihai and Goriely 2017, Introduction].

Where the range of small strains ends depends on the accepted error, as for the viscosity of blood (**M5**, section 1). For our strip, Hooke’s law overestimates the nominal stress by about 1% at a strain of 0.01 and by 10% at a strain of 0.1.

> **Calculation.** Hooke’s law at small strains: Strain 0.01: 30 × 0.01 = 0.3 kPa, and the law of Section 5 gives 0.297 kPa, ratio 1.01; Strain 0.1: 3 kPa against 2.74 kPa, ratio 1.10

### What a modulus of soft tissue means

Papers still give Young’s moduli of arteries, and models of pulse waves use them (**cm3**, section 2). Such a number is useful if it is read as a slope: how much the stress rises for a little more stretch, *around a given state*. The slope of our strip is 30 kPa at rest and 15.9 kPa at the stretch 1.5, if nominal stress is plotted over the stretch. With true stress over stretch it is 34.4 kPa there. Three laboratories with the same strip can therefore report 30, 16, and 34 kPa without any error.

> **Calculation.** Slopes of the law of Section 5: Nominal stress: 10 × (1 + 2 ÷ λ³), which is 30 at the stretch 1 and 15.9 at 1.5; True stress: 10 × (2λ + 1 ÷ λ²), which is 34.4 at 1.5

**To remember.** A modulus of soft tissue needs three additions: the state at which it was taken, the kind of stress, and the direction. Without them it cannot be put into a model. If only a modulus is known, use it for small changes around its own state. Even the widening of an artery during one heartbeat can be too large for this: our artery becomes almost twice as stiff between 80 and 120 mmHg (Section 8).

Hooke’s law for all directions

For a material without preferred direction,

$$
\sigma = \Lambda\,\operatorname{tr}(\varepsilon)\,I + 2G\,\varepsilon .
$$

$\Lambda$ and $G$ are the Lamé parameters. The usual letters are $\lambda$ and $\mu$, which here would collide with the stretch. The first term answers the change of volume $\operatorname{tr}\varepsilon$ with the same push in all directions, and the second answers the change of shape. Any two of $E$, $\nu$, $G$, $K$, and $\Lambda$ determine the others, for example $\Lambda = K - \tfrac23 G = 2G\nu/(1-2\nu)$.

For a bar with free sides, set the two stresses across to zero. This gives the strain across as $-\nu\varepsilon$ with $\nu = \Lambda/(2(\Lambda+G))$, and the stress along as $E\varepsilon$ with $E = G(3\Lambda+2G)/(\Lambda+G)$. For $\Lambda\to\infty$ the first tends to $1/2$ and the second to $3G$.

In the limit of constant volume, $\Lambda$ becomes infinite while $\operatorname{tr}\varepsilon$ becomes zero. Their product stays finite, and the formula does not say what it is. Section 6 explains this product.

## 5. Materials described by an energy

**In short.** An elastic tissue stores the work that is done on it. If the stored energy is known as a function of the deformation, its slopes give the stresses in every test, for constant volume up to a pressure that Section 6 explains. One function replaces a collection of curves, and it can never create energy in a cycle. The usual laws are short formulas for this function. The simplest, the neo-Hookean law, has one constant.

### One function in place of a curve

The curve of the strip could be stored as a table. Such a table answers one question only: the force for this kind of pull. It says nothing about a strip that is pulled in two directions or sheared. It could also be inconsistent. A set of separate curves may return more work on release than was put in, which no material can do for ever.

Both problems disappear if one stores the energy. Let $W$ be the work stored in a piece of tissue, divided by its volume at rest. A material is hyperelastic if $W$ depends only on the present deformation $F$, not on the way there and not on the time. $W$ is its strain energy function. To lengthen our strip a little, the machine does the work force times change of length. Per volume this is $P\,d\lambda$. All of it is stored, so $dW = P\,d\lambda$, and

$$
P = \frac{dW}{d\lambda} .
$$

The stress is the slope of the energy. In general, each entry of the nominal stress is the slope of $W$ over the matching entry of $F$:

$$
P = \frac{\partial W}{\partial F} .
$$

This formula holds for materials whose volume may change. Section 6 adds the term that constant volume requires. For a reader from machine learning it is familiar: one scalar function, and its gradient by automatic differentiation.

### The simplest law

The choice of $W$ is not free. A turn must not change the energy, so $W$ can depend on $F$ only through $C$. This requirement is called objectivity. If the material has no preferred direction, only the three invariants of Section 1 remain, and with constant volume only $I_1$ and $I_2$. At rest the energy is zero. The simplest choice is proportional to $I_1 - 3$:

$$
W = \frac{G}{2}\,(I_1 - 3) .
$$

This is the neo-Hookean law. Its only constant is the shear modulus. For the strip, $I_1 = \lambda^2 + 2/\lambda$, so the energy and its slope are

$$
W(\lambda) = \frac G2\left(\lambda^2 + \frac2\lambda - 3\right), \qquad P = \frac{dW}{d\lambda} = G\left(\lambda - \frac1{\lambda^2}\right).
$$

With $G = 10$ kPa and the stretch 1.5, the nominal stress is $10\times(1.5 - 0.444) = 10.56$ kPa, the value of the machine. The stored energy is 2.92 kJ/m³, or 117 millionths of a joule in the whole strip. The two belong together: when the stretch rises from 1.50 to 1.51, the energy rises by 0.106 kJ/m³, and 0.106 divided by 0.01 is the stress again, apart from the change of the stress on this small step.

> **Calculation.** Energy stored in the strip: 10 ÷ 2 × (3.583 − 3) = 2.92 kJ/m³; 2.92 kJ/m³ × 40 mm³ = 117 millionths of a joule

> **Calculation.** Slope of the energy: W(1.51) − W(1.50) = 3.023 − 2.917 = 0.106 kJ/m³; 0.106 ÷ 0.01 = 10.6 kPa, the stress in the middle of the step

The neo-Hookean curve is not a straight line, although its energy is the simplest possible. Its bend comes from the geometry of large deformations. Near rest, $\lambda - \lambda^{-2}$ is about $3(\lambda - 1)$, which is Hooke’s law with $E = 3G$.

### The relatives

Other laws differ in the function and not in the way from the function to the stress. Write $W_1$ and $W_2$ for the slopes of $W$ over $I_1$ and $I_2$. For the strip, the chain rule gives for every law of this kind

$$
P = 2\left(\lambda - \frac1{\lambda^2}\right)\left(W_1 + \frac{W_2}{\lambda}\right).
$$

The first factor is geometry and the same for all. The second is the material.

| Law           | Energy $W$ | What it adds                                                       |
|:--------------|:----------------|:-------------------------------------------------------------------|
| Neo-Hookean   | $\frac G2(I_1-3)$        | one constant, for rubber at moderate stretch and for soft matrix   |
| Mooney-Rivlin | $c_1(I_1-3)+c_2(I_2-3)$        | a second constant that matters most when two directions are pulled |
| Yeoh          | $c_1(I_1-3)+c_2(I_1-3)^2+c_3(I_1-3)^3$        | stiffening at large stretch                                        |
| Demiray       | $\frac{a}{2b}\left(e^{b(I_1-3)}-1\right)$        | exponential stiffening in all directions, for soft tissue          |

Common laws for materials without preferred direction and with constant volume. Near rest the shear modulus is $2(W_1+W_2)$ for all, which is $G$, $2(c_1+c_2)$, $2c_1$, and $a$.

The exponential in the last law is typical of tissue. Its slope $W_1 = \frac a2 e^{b(I_1-3)}$ grows by a fixed factor for each step of $I_1$, so a small error in the stretch becomes a large error in the stress.

A law is a statement about a class of tissues. Its constants belong to one tissue. And the class can be wrong although the fit is good, as Section 7 shows. Which conditions a law should satisfy beyond those named here is the subject of another lecture (**t4**, section 2). One of them, convexity in a generalised sense, guarantees together with a condition on the growth of the energy that a shape of least energy exists.

**To remember.** Prefer a law that is the slope of an energy over a curve that was fitted to stress directly. The energy gives the stresses in every direction, for constant volume up to the unknown pressure. No cycle of stretching can yield work for nothing, and if the energy depends on $F$ only through $C$, the true stress is symmetric. A stress fitted alone can violate all three.

A stored energy also has a limit. It excludes everything that depends on time or history: relaxation, lost work, damage, and growth. For soft tissues an elastic law is a starting point for more complex models [Mihai and Goriely 2017, Soft tissues]. Section 9 takes the next step.

The whole body, and the principle of least energy

If all loads can also be written as an energy, the body as a whole has a total potential energy: the stored energy minus the work of the loads,

$$
\Pi = \int_V W(F)\,dV - \int_A \mathbf t_0\cdot\mathbf u\,dA .
$$

A small change $\delta\mathbf u$ changes it by $\int P:\delta F\,dV - \int\mathbf t_0\cdot\delta\mathbf u\,dA$. This is zero for all allowed changes exactly if the principle of virtual work of Section 3 holds. The body is in balance where $\Pi$ has slope zero, and the balance is stable where $\Pi$ has a minimum. For constant volume, only motions that keep the volume are compared.

For the strip with a hung load of nominal stress $P_0$, the energy per volume is $W(\lambda) - P_0(\lambda - 1)$. The width $1/\sqrt\lambda$ is already inserted, so the volume is kept. With $P_0 = 10.56$ kPa its minimum lies at $\lambda = 1.5$. Section 11 uses this as the loss of a network. Loads that follow the surface, such as a pressure, have such an energy only under special conditions. For a closed vessel with a given pressure it is $-p_\mathrm{in}$ times the enclosed volume.

## 6. Constant volume and the unknown pressure

**In short.** A material that keeps its volume does not react to a uniform push from all sides by a change of shape. Its deformation therefore tells the stress only up to an unknown pressure. This pressure follows from the balance of forces and the conditions at the boundary. For a strip with free sides it is found in one line. In numerical methods the constraint causes trouble: simple elements become much too stiff, and the remedy is to treat the pressure as an unknown of its own.

### What the shape does not tell

Put the strip into a water tank and raise the pressure of the water. If the tissue cannot change its volume, nothing visible happens, whatever the pressure. The stress inside, however, has changed by exactly this pressure. So two states with the same shape can have different stresses, and no function of $F$ can return both.

For a material of constant volume the stored energy therefore gives only a part of the stress. The other part is a push $p$ of the same size in all directions that the deformation leaves open:

$$
\sigma = \frac{\partial W}{\partial F}F^{\mathsf T} - p\,I , \qquad\text{or}\qquad P = \frac{\partial W}{\partial F} - p\,F^{-\mathsf T} .
$$

The pressure $p$ does no work, because the volume does not change. This is why the energy does not know it. In the equations of blood flow the pressure has the same role (**M5**, section 4).

For the neo-Hookean law, the formula becomes simple in the directions along which the tissue is only lengthened or shortened. The slope of $W$ over the stretch $\lambda_i$ is $G\lambda_i$, and the product with $\lambda_i$ gives

$$
\sigma_i = G\lambda_i^2 - p .
$$

The first part is known from the shape and the law, and $p$ is the same number in all three directions.

### The pressure in the strip, step by step

1.  **Deformation.** The stretch is $\lambda = 1.5$ along the strip and $1/\sqrt\lambda = 0.816$ in both directions across.
2.  **Stress with unknown pressure.** Along the strip $\sigma_1 = G\lambda^2 - p$, which is $22.5 - p$ in kPa. Across it $\sigma_2 = \sigma_3 = G/\lambda - p$, which is $6.67 - p$.
3.  **Boundary.** Nothing touches the sides of the strip. The force on them is zero, and since the stress is the same everywhere in the strip, $\sigma_2 = 0$. This gives $p = G/\lambda = 6.67$ kPa.
4.  **Result.** $\sigma_1 = G\left(\lambda^2 - \dfrac1\lambda\right) = 15.83$ kPa, and with $P = \sigma_1/\lambda$ the nominal stress is $G\left(\lambda - \dfrac{1}{\lambda^2}\right) = 10.56$ kPa. [Calculation: Unknown pressure and stress of the strip: p = 10 ÷ 1.5 = 6.67 kPa; σ₁ = 10 × 1.5² − 6.67 = 15.83 kPa; 15.83 ÷ 1.5 = 10.56 kPa]

This is the value of the machine and the formula that the energy of the strip gave in Section 5. There, the free sides were already built in, because the width was set to $1/\sqrt\lambda$.

### The same strip with pushed sides

Only step 3 uses the surroundings. If they change, the stress changes with them, although the shape stays the same.

Press on the two wide sides and the two narrow sides with 5 kPa, by water for example, and hold the length at 15 mm. Now $\sigma_2 = -5$ kPa, so $p = 11.67$ kPa. The stress along the strip falls to 10.83 kPa and the force to 28.9 mN.

> **Calculation.** The same shape with pushed sides: σ₂ = 6.67 − p = −5, so p = 11.67 kPa; σ₁ = 22.5 − 11.67 = 10.83 kPa; Force: 10.83 × 2.67 mm² = 28.9 mN

**Figure 4.** The same shape belongs to many stresses. The strip is held at a stretch of 1.5 while its sides are pushed. The bars show the stress along the strip, the stress across, the unknown pressure, and the difference of the two stresses, which never changes. *Try:* push with more than 15.8 kPa: the ends then have to be pressed to hold the length. *Simplified:* the push on the sides is even, and the clamps do not disturb it.

Both states share the difference $\sigma_1 - \sigma_2 = 15.83$ kPa. This is not special to the strip. In the difference of two directions $p$ cancels, and for the neo-Hookean law

$$
\sigma_1 - \sigma_3 = G\left(\lambda_1^2 - \lambda_3^2\right),
$$

so the shape and the law together determine the differences of stress, and the surroundings determine the level. This also explains why the balance of the tube in Section 3 is useful. The blood pressure is an integral of a difference of stresses, and the unknown pressure drops out.

**To remember.** For a material of constant volume, a measured or predicted deformation does not determine the stress, even if the law is known. Together with the law it gives differences between directions. To find the level, look for a surface where the force is known, and carry the pressure from there through the balance of forces.

The algebra for three tests, with two constants

**Two constants.** For the laws of Section 5 with the slopes $W_1$ and $W_2$, the stress in the direction $i$ is

$$
\sigma_i = 2W_1\lambda_i^2 - 2W_2\lambda_i^{-2} - p .
$$

The sign of the second term comes from $I_2$, which for constant volume is $\lambda_1^{-2}+\lambda_2^{-2}+\lambda_3^{-2}$. The derivative of $W$ with respect to $\lambda_i$, multiplied by $\lambda_i$, gives the two terms. For the neo-Hookean law, $2W_1 = G$ and $W_2 = 0$.

**The tests.** In each test the sheet is thin, its faces are free, and the third direction is the thickness. So $\sigma_3 = 0$, and $p = 2W_1\lambda_3^2 - 2W_2\lambda_3^{-2}$. Inserted in $\sigma_1$,

$$
\sigma_1 = 2W_1(\lambda_1^2 - \lambda_3^2) + 2W_2\left(\lambda_3^{-2} - \lambda_1^{-2}\right).
$$

Because $\lambda_1\lambda_2\lambda_3 = 1$, the second bracket is $(\lambda_1^2-\lambda_3^2)/(\lambda_1^2\lambda_3^2) = (\lambda_1^2-\lambda_3^2)\,\lambda_2^2$. So

$$
\sigma_1 - \sigma_3 = 2\left(\lambda_1^2 - \lambda_3^2\right)\left(W_1 + \lambda_2^2\,W_2\right) ,
$$

which also holds if $\sigma_3$ is not zero, because a push from all sides cancels in the difference. The nominal stress is $P_1 = \sigma_1/\lambda_1$.

| Test                   | $\lambda_2$, $\lambda_3$ | $I_1$ and $I_2$ | Pressure $p$ | Nominal stress $P_1$ |
|:-----------------------|:-------------------|:----------------------|:------------------|:------------------------|
| One direction          | $\lambda^{-1/2}$, $\lambda^{-1/2}$ | $\lambda^2+2/\lambda$, $\ 2\lambda+\lambda^{-2}$    | $2W_1/\lambda-2W_2\lambda$          | $2(\lambda-\lambda^{-2})(W_1+W_2/\lambda)$                |
| Two directions equally | $\lambda$, $\lambda^{-2}$ | $2\lambda^2+\lambda^{-4}$, $\ \lambda^4+2\lambda^{-2}$    | $2W_1\lambda^{-4}-2W_2\lambda^4$          | $2(\lambda-\lambda^{-5})(W_1+\lambda^2W_2)$                |
| Wide sheet, width held | $1$, $\lambda^{-1}$ | both $\lambda^2+1+\lambda^{-2}$         | $2W_1\lambda^{-2}-2W_2\lambda^2$          | $2(\lambda-\lambda^{-3})(W_1+W_2)$                |

Three tests of a sheet with constant volume. The third is called pure shear, because in turned axes it is a shear without a change of area in the plane.

A second stress acts in the third test across the pull, because the width is held: $\sigma_2 = 2(1-\lambda^{-2})(W_1+\lambda^2W_2)$. It can be measured and gives a second equation.

**Another form.** Many texts use $B = FF^{\mathsf T}$ and the slopes of the invariants, $\partial I_1/\partial F = 2F$ and $\partial I_2/\partial F = 2(I_1F - FC)$, and write $\sigma = -p'I + 2W_1B + 2W_2(I_1B - B^2)$. Its $p'$ differs from ours by $2W_2I_2$, because $I_1B - B^2 = I_2I - B^{-1}$ for constant volume. For the strip it is $p' = 2W_1/\lambda + 2W_2(\lambda+\lambda^{-2})$. The stresses agree.

The unknown pressure and the mean pressure

The letter $p$ is not the mean pressure in the tissue. The mean of the three normal stresses in the strip is $15.83/3 = 5.28$ kPa, a mean *pull*, while $p$ is $+6.67$ kPa. The value of $p$ depends on how $W$ is written. With $W$ written in another way, $p$ changes and $\sigma$ does not. Papers that report a field of $p$ have to say which definition they use.

> **Calculation.** Mean of the three normal stresses: (15.83 + 0 + 0) ÷ 3 = 5.28 kPa

### The volume of living tissue

Constant volume is an assumption. For artery walls it is a common one: many soft tissues, including artery walls, can be treated as incompressible [Ogden 2017, Section 2.1 The Geometry of Deformation].

In the healthy beating heart the newer evidence speaks against it. A review reports that the studies up to 2008 were summarised as a change of at most 4% during a heartbeat [Brown et al. 2025, Section 4.2 Compressibility]. Later measurements in healthy sheep found that the wall of the left ventricle lost 15% of its volume on average during contraction [Brown et al. 2025, Section 4.2 Compressibility], and in healthy people the volume fell to 87% or 79%, depending on the method of imaging [Brown et al. 2025, Section 4.2 Compressibility]. Diseased hearts differed. In sheep, the region of a heart attack lost much less volume, and in some cases it gained some [Brown et al. 2025, Section 4.2 Compressibility]. In patients with heart failure whose heart ejects too small a share of its blood, magnetic resonance images showed the same volume before and after the contraction [Brown et al. 2025, Section 4.2 Compressibility]. Blood that is pressed out of the wall is one explanation for the loss of volume in healthy hearts, and the review calls the mechanisms incompletely understood [Brown et al. 2025, Section 4.2 Compressibility].

A clot can lose liquid as well. Its platelets pull at the mesh and press some liquid out (**M7**, section 1), and **M5**, section 12, calculates how slowly plasma seeps through a dense clot.

**To remember.** State whether constant volume was measured or assumed. In a model of the contracting heart, a wrong assumption leads to a wrong thickening of the wall, and no program reports this as an error.

### Nearly constant volume in a program

Programs often allow a small change of volume and punish it with a large bulk modulus. The energy then has a second part, for example $\frac K2(J-1)^2$, and the pressure follows from the change of volume as $-K(J-1)$. No unknown pressure is left. We take the first part of the energy in a form that feels only the change of shape (box on the split below). Then $-K(J-1)$ is the mean pressure in the tissue, and not the $p$ of the four steps above.

If $K$ is a thousand times $G$, Poisson’s ratio at rest is 0.4995. In our strip the mean of the three normal stresses is a pull of $15.83/3 = 5.28$ kPa. It increases the volume by about 0.05%. As a model of this strip that is harmless. For the numerical method it is not, as a count shows.

> **Calculation.** Large bulk modulus: ν = (3K − 2G) ÷ (6K + 2G) with K = 10,000 kPa and G = 10 kPa: 0.4995; Change of volume: 5.28 ÷ 10,000 = 0.05%

In a large flat mesh of square cells there is about one node for each cell, and each node can move in two directions. This gives two free motions per cell. If the change of volume is punished at four points of the cell, three independent conditions have to be satisfied in each cell. With more conditions than motions, often no motion is left that satisfies them all, and the mesh hardly deforms. This artificial stiffness is called locking. If the change of volume is punished only once per cell, in its mean, there is one condition for two motions, and the mesh can move. In effect each cell then has one pressure of its own.

Figure 5 shows a block of tissue that is held at the left and pushed up at the right. With 32 by 16 square cells and a Poisson’s ratio of 0.3, the method with four points gives 99.7% of the right motion, and at 0.4999 only 30%. With the mean of each cell, the same mesh gives 99.8%.

> **Calculation.** Motion of the block against a finer mesh: Small finite element program, 32 × 16 square cells, compared with 40 × 20 cells and the mean per cell; Four points per cell: 99.7% at ν = 0.3 and 30% at 0.4999; Mean per cell: 99.9% and 99.8%

**Figure 5.** Near constant volume, a usual mesh becomes far too stiff. Both methods use the same cells and differ only in where a change of volume is punished. Towards the right the material comes closer to constant volume. *Try:* refine the mesh: with four points per cell, refinement helps little near constant volume, and with the mean it is hardly needed. *Simplified:* small deformations of a thick block, square cells with four corners, compared with a mesh of 40 by 20 cells.

A finer mesh does not always reveal the fault. At a Poisson’s ratio of 0.49999, four points per cell give 20.7%, 21.0%, and 21.8% of the right motion with 4, 8, and 16 rows of cells. This looks settled and is almost five times too small.

> **Calculation.** Locked block on finer meshes: Poisson’s ratio 0.49999, four points per cell; 8 × 4, 16 × 8, and 32 × 16 cells: 20.7%, 21.0%, and 21.8% of the right motion; Compared with 40 × 20 cells and the mean per cell

Three remedies are common: punishing only the mean change of volume, using elements with more freedom, or carrying the pressure as a second unknown field beside the displacement. The last one is the mixed form. A review of heart modelling describes the same: the formulation with a large bulk modulus is, in combination with simple elements, known to suffer from locking and unstable pressures [Brown et al. 2025, Section 7 Numerical formulations].

**To remember.** Before trusting a stress from a model with Poisson’s ratio close to 0.5, ask which elements were used, and compare with elements that are made for constant volume. A finer mesh alone is no safe test. Look at the pressure as well, because it can be wrong where the displacement is right. A stiffness fitted with a locked model comes out too low.

The energy split into shape and volume

With a large $K$ it is useful that the first part of the energy feels the change of shape only. One divides $F$ by $J^{1/3}$, which gives a matrix with determinant one, and uses the invariant $\bar I_1 = J^{-2/3}I_1$:

$$
W = \frac G2\left(\bar I_1 - 3\right) + \frac K2\,(J-1)^2 .
$$

The mean of the three normal stresses then comes only from the second part, $\tfrac13\operatorname{tr}\sigma = K(J-1)$. Without the split, the neo-Hookean term alone would give a stress at rest. The change of the nominal stress of the strip by a finite $K$ is of the size $G/K$. With $K = 1000\,G$ it is below 0.1%.

For fibres the split can mislead, because a fibre whose stretch is divided by $J^{1/3}$ does not feel the real length of the tissue. The review cited above refers to a study which showed that a law for a compressible material with fibres needs, to describe changes of volume that depend on the direction, the full invariants of the fibres and not the divided ones [Brown et al. 2025, Section 4 Constitutive modeling].

#### The pressure as a multiplier (research level)

The equations with $p$ follow from a principle. The body minimises its potential energy $\Pi$ under the condition $J = 1$ at every point. A condition is added to an energy with a Lagrange multiplier:

$$
\mathcal L(\mathbf u, p) = \int_V \left[W(F) - p\,(J - 1)\right]dV - \int_A \mathbf t_0\cdot\mathbf u\,dA .
$$

A slope of zero in $\mathbf u$ gives the balance with $P = \partial W/\partial F - pJF^{-\mathsf T}$, because $\partial J/\partial F = JF^{-\mathsf T}$. A slope of zero in $p$ gives $J = 1$. The pressure is the price of the constraint: it says by how much the energy would change, per unit of volume, if the tissue could change its volume a little.

The solution is a minimum of the energy only among the motions that keep the volume. In the larger space of all $\mathbf u$ and $p$ it is a saddle, as on a mountain pass. $\mathcal L$ is linear in $p$, so it has no minimum in $p$. With $p$ held fixed, the solution need not be a minimum in $\mathbf u$ either. Our strip with the hung load shows this. If all three stretches grow by one factor $s$, then $I_1$ grows by $s^2$ and $J$ by $s^3$, and with the nominal stress $P_0$ of the load

$$
\mathcal L(s) = \tfrac G2 I_1s^2 - p\,s^3 - P_0\lambda s + \text{constant} .
$$

Its slope at $s = 1$ is zero, as it must be at the solution. Its second derivative there is $GI_1 - 6p = 35.8 - 40 = -4.2$ kPa, so $\mathcal L$ falls if the strip swells or shrinks.

> **Calculation.** Curvature for a fixed pressure: Slope: 10 × 3.583 − 3 × 6.67 − 10.56 × 1.5 = 0; Second derivative: 10 × 3.583 − 6 × 6.67 = −4.2 kPa

Two consequences follow. First, descending in both unknowns does not lead to the solution, and descending in $\mathbf u$ while rising in $p$ need not lead to it either. Section 11 returns to this for networks. Second, after discretisation the matrix has a block of zeros, a saddle-point system, and it can be solved reliably only if the pressure has not too many unknowns compared with the displacement. The precise statement is the inf-sup condition (**M1**, section 4). A usual pair that satisfies it takes quadratic functions for the displacement and linear ones for the pressure. In the example of Figure 5, one pressure per cell was enough for the displacement. For the pressure itself this pair is known to allow a false checkerboard pattern on regular meshes, so the field of $p$ has to be looked at separately.

## 7. Constants from tests

**In short.** The constants of a law are found by fitting it to measured forces. A good fit shows that the law describes this test. It does not show that the constants are unique or that the law holds for other kinds of deformation. Two laws that agree in a pull in one direction can differ by almost half in an equal pull in two directions, and by little in a third test. The test has to contain the kinds of deformation that the model will meet.

### From a force to a constant

For the neo-Hookean law one measurement is enough, because there is one constant:

$$
G = \frac{P}{\lambda - \lambda^{-2}} = \frac{10.56\ \text{kPa}}{1.0556} = 10\ \text{kPa} .
$$

In practice, the machine records many pairs of stretch and force, and the constants are chosen so that the sum of the squared differences is smallest. This is the same task as training a small model.

Two errors enter before any fitting. The stress is the force divided by the cross-section at rest. If the thickness of 1 mm is measured 10% too large, every stress and $G$ come out 9% too low, and the fit looks as good as before. And the length at rest has to be known. A soft strip hangs in a slight curve, and the first force appears only when it is straight. If the strip was already stretched by 5% when the machine was set to zero, its real stretch is 1.05 times the reported one.

> **Calculation.** Error of the thickness: 1 ÷ 1.1 = 0.91, which is 9% too low

### What one test cannot tell

Suppose that the strip is described by either of these two laws:

- Law A: neo-Hookean, $W_1 = 5$ kPa and $W_2 = 0$.
- Law B: Mooney-Rivlin, $W_1 = 3.8$ kPa and $W_2 = 1.5$ kPa.

The box on three tests in Section 6 gives the stress of a sheet with free faces for both laws:

$$
\sigma_1 = 2\left(\lambda_1^2 - \lambda_3^2\right)\left(W_1 + \lambda_2^2\,W_2\right) .
$$

The first bracket is known from the shape. The second contains the material, and how strongly $W_2$ counts depends on the stretch $\lambda_2$ across the pull.

In a pull in one direction, the sheet narrows, $\lambda_2^2 = 1/\lambda$, and the material enters as $W_1 + W_2/\lambda$. Between the stretches 1.1 and 1.5 this is 5 for law A and between 5.2 and 4.8 for law B. The forces differ by at most 4%, which the scatter between samples can easily hide. Now pull a square sheet equally in two directions. Then $\lambda_2 = \lambda$, and the material enters as $W_1 + \lambda^2W_2$. At the stretch 1.5 this is 5 for law A and 7.2 for law B, and law B predicts 44% more stress.

> **Calculation.** Two laws in two tests at the stretch 1.5: One direction: 5 against 3.8 + 1.5 ÷ 1.5 = 4.8, and nominal stresses 10.6 and 10.1 kPa; Two directions: 5 against 3.8 + 1.5 × 2.25 = 7.2, and 13.7 and 19.6 kPa; 19.6 ÷ 13.7 = 1.44

**Figure 6.** Two laws that agree in one test part in another. The left curves belong to a pull in one direction, the right ones to an equal pull in two. *Try:* change the second constant of law B: its first constant follows, so that both laws agree at the stretch 1.25 in the left test. The left curves then differ little, and the right ones strongly. *Simplified:* no scatter of measurements is shown, and the law has no fibres.

The reason is that a pull in one direction walks along one path through all possible deformations. A law is a function on the whole space, and the test fixes it only on the path. A review of nonlinear elastic materials quotes a demand that was made for rubber and extends it to soft tissue: a theory has to explain other types of strain besides a simple pull and push [Mihai and Goriely 2017, Examples and applications].

How large the error becomes depends on the later use. In an artery the tissue is pulled around the vessel and cannot narrow freely along it. If the length is held at its value at rest, as in our artery, then $\lambda_2 = 1$, and the material enters as $W_1 + W_2$. This is 5 for law A and 5.3 for law B, a difference of only 6%. With a stretch of 1.2 along the vessel the difference is 19%. The 44% of the equal pull would overestimate the error for this artery, and the 4% of the strip would underestimate it.

> **Calculation.** Two laws in an artery: Length at rest: 3.8 + 1.5 = 5.3 against 5, 6% more; Stretch of 1.2 along the vessel: 3.8 + 1.5 × 1.44 = 5.96 against 5, 19% more

Within one law, constants can also replace each other. **M4**, section 11, explains in general what data determine. In an exponential law, a larger factor and a smaller exponent give nearly the same curve over a limited range. The lecture on the muscle of the heart has two such pairs that agree in the test and differ by a factor of two a little beyond it (**cm6**, section 2).

With fibres the problem becomes larger. For a tissue of constant volume with two families of fibres, a chapter on artery walls counts seven unknown functions, one slope of the energy for each invariant, and notes that at present experiments cannot separate them all [Ogden 2017, Section 4.1 Application to Fiber-Reinforced Materials]. Every usable law is therefore an assumption in addition to the data.

**To remember.** Write the test beside the constants: which directions were pulled, up to which stretch, and how fast. Outside this range a law is a guess, however good the fit was. Before a law is used, let it predict a test of another kind, as close as possible to the later use. A second pull in the same direction does not separate laws A and B.

### Constants from images

In a patient no strip can be cut. The movement is taken from images, and the constants are changed until the model moves in the same way. This meets the unknown level of the forces. In slow movements, mass and weight hardly matter. If all stresses in the tissue and the blood pressure are then multiplied by two, the balance still holds, and every movement is the same. Without a measured force or pressure, images of slow movements can give ratios of stiffness at most. Fast movements are an exception: a shear wave runs faster in stiffer tissue, and its speed together with the known density gives the shear modulus itself. The lectures on physics-informed networks for the heart show the limit to ratios with a whole heart (**hc3**, section 1).

Inside one body, other ways are open. If a sheet with a hole is pulled, its parts are stretched in many different ways at once. The displacement of all points and the total force then contain much more than one curve. A recent study identifies laws from the displacement of all points and the force, recorded in one test that creates many kinds of deformation [Alheit et al. 2026, Abstract], on constructed data with known laws.

## 8. Fibres and direction

**In short.** Collagen fibres make soft tissue stiff in their own direction. At small stretch they are wavy and carry little, and when they are straight the stiffness rises steeply. A model adds to the soft matrix an energy that depends on the stretch of the fibres. In our artery the matrix alone could hold 38 mmHg at most. With fibres around the vessel the same wall holds 100 mmHg, and small changes of the pressure change its width only a little.

### The strip that was cut across the fibres

The law of the strip is neo-Hookean with $G = 10$ kPa. To see which pressure it can hold, we inflate the artery in thought. Its length is held, and the volume of the wall is kept. The formula for the tube in Section 3 needs the difference of the hoop stress and the radial stress in every layer. It is found in three steps.

1.  **Radius at rest.** The area between the inner surface and the layer stays the same. A layer that is now at the radius $r$ was therefore at the radius $R$ with $R^2 - R_i^2 = r^2 - r_i^2$, where $R_i = 2.25$ mm and $r_i = 4$ mm are the inner radii at rest and now.
2.  **Stretch.** The circumference grows with the radius, so the layer is stretched by $\lambda_\theta = r/R$ around the vessel. Because its length is held, it becomes thinner by the factor $1/\lambda_\theta$.
3.  **Difference of the stresses.** By Section 6 it is $\sigma_\theta - \sigma_r = G(\lambda_\theta^2 - \lambda_\theta^{-2})$.

In the middle of the wall, $r = 4.5$ mm. There $R = 3.05$ mm, the stretch is 1.47, and the difference is 17.1 kPa. The table adds the two surfaces and, for later, the part of the fibres.

> **Calculation.** Three layers of the wall: Middle: R² = 4.5² − 4² + 2.25² = 9.31, so R = 3.05 mm, and 4.5 ÷ 3.05 = 1.47; Matrix: 10 × (1.475² − 1 ÷ 1.475²) = 17.1 kPa; Fibres: 2 × 1.475² × 4 × 1.174 × e^(0.2 × 1.174²) = 26.9 kPa

| Radius now | Radius at rest | Stretch | Matrix   | Fibres    |
|:-----------|:---------------|:--------|:---------|:----------|
| 4 mm       | 2.25 mm        | 1.78    | 28.4 kPa | 138.9 kPa |
| 4.5 mm     | 3.05 mm        | 1.47    | 17.1 kPa | 26.9 kPa  |
| 5 mm       | 3.75 mm        | 1.33    | 12.2 kPa | 12.5 kPa  |

Hoop stress minus radial stress in three layers of the artery at an inner radius of 4 mm.

The pressure is the sum of these differences over the wall, each multiplied by the thickness of its layer and divided by its radius. With the middle layer alone, the matrix gives $17.1 \times 1/4.5 = 3.8$ kPa, or 29 mmHg. The sum over many thin layers gives 31 mmHg.

> **Calculation.** Pressure held by the matrix: One layer: 17.1 × 1 ÷ 4.5 = 3.8 kPa = 29 mmHg; Integral over the wall at 4 mm: 31 mmHg

This contradicts what an artery does. At its radius of 4 mm the wall would have to hold 100 mmHg. Even if it is inflated without limit, the pressure only approaches 38 mmHg and never exceeds it. The stress grows with the square of the stretch, and the thickness divided by the radius falls with its square, so the two cancel. At any normal pressure of an artery, a vessel of this material would widen without end.

> **Calculation.** Largest pressure of the matrix alone: For a very wide tube the integral approaches G × ln(outer ÷ inner radius at rest); 10 × ln(3.75 ÷ 2.25) = 5.1 kPa = 38 mmHg

The constant was not measured wrongly. The strip was cut along the vessel, and we constructed this artery so that its strong fibres run around it. In the strip they lay across the pull, became shorter, and carried nothing. The test was right, and the law describes the matrix. What holds the artery did not take part in the test.

### What the failure does not show

We know about the fibres because we constructed the tissue. The failure under pressure alone shows only that the law does not stiffen enough. A law without any direction can repair this as well. The law of Demiray with $a = 1.77$ kPa and $b = 2.97$ carries the same 10.56 kPa at the stretch 1.5 and holds 99 mmHg at 4 mm.

> **Calculation.** A law without direction through the same point: Slope: W₁ = 1.77 ÷ 2 × e^(2.97 × 0.583) = 5 kPa at the stretch 1.5, as in the neo-Hookean law; Tube at 4 mm: 99 mmHg; Strip at the stretch 1.2: 1.2 kPa, where the neo-Hookean law gives 5.1 kPa

Two further measurements help, and only the second one shows a direction:

- **The rest of the curve of the first strip.** At the stretch 1.2 the neo-Hookean law gives 5.1 kPa and this law only 1.2 kPa. This separates these two laws. It does not exclude a law without direction that stiffens only beyond the stretch 1.5, which the inner part of the wall exceeds.
- **A second strip, cut around the vessel.** It is stiffer than the first only if the tissue has a direction.

### How fibres enter a law

Collagen is much stiffer than the material around it. In a wall without load its fibres are wavy. An overview of artery walls describes the result as a soft toe region where the wavy fibres hardly resist, followed by rapid stiffening when they reach their natural lengths [Ogden 2017, Section 1 Introduction].

Let the unit arrow $\mathbf a_0$ be the direction of the fibres at rest. After the deformation, the arrow is $F\mathbf a_0$, and its squared length is a new invariant,

$$
I_4 = \mathbf a_0\cdot(C\,\mathbf a_0) = \lambda_f^2 ,
$$

the squared stretch of the fibres. The energy may now depend on it, and it is usually a sum of the matrix and the fibres:

$$
W = \frac G2(I_1 - 3) + \frac{k_1}{2k_2}\left(e^{k_2(I_4-1)^2} - 1\right) \quad\text{for } I_4 > 1 .
$$

The constant $k_1$ is a stress and sets the stiffness of the fibres when they begin to carry. The number $k_2$ has no unit and sets how fast they stiffen. For $I_4 \le 1$ the second part is left out, because a thin wavy fibre buckles and does not resist being pressed. This is the form of the Holzapfel-Gasser-Ogden law for arteries, in its simplest version. A tissue with one direction of fibres is the same in all directions across it, which is called transverse isotropy.

Along the fibres the nominal stress gets the additional part

$$
P_f = \frac{dW_f}{d\lambda} = 2\lambda\,k_1(I_4-1)\,e^{k_2(I_4-1)^2}, \qquad I_4 = \lambda^2 .
$$

We choose $k_1 = 4$ kPa and $k_2 = 0.2$, so that the artery fits its pressure. A second strip, cut around the vessel and pulled along its fibres to the stretch 1.5, carries 10.6 kPa in the matrix and 20.5 kPa in the fibres, 31.1 kPa together. At the stretch 1.2 the fibres carry 4.4 kPa, less than the matrix with 5.1 kPa. The first strip, cut along the vessel, still carries 10.56 kPa.

> **Calculation.** A strip along the fibres: At 1.5: I₄ − 1 = 1.25, so 2 × 1.5 × 4 × 1.25 × e^(0.2 × 1.25²) = 20.5 kPa; Matrix 10.6 kPa, together 31.1 kPa; At 1.2: 2 × 1.2 × 4 × 0.44 × e^(0.2 × 0.44²) = 4.4 kPa, matrix 5.1 kPa

### The artery under pressure

The fibres add $\lambda_\theta P_f(\lambda_\theta)$ to the hoop stress and nothing to the radial one. This is the last column of the table above. At the inner surface it is five times the part of the matrix, and at the outer one about equal to it. The sum over the wall now gives about 99 mmHg at the radius of 4 mm.

From 80 to 120 mmHg the radius grows only from 3.80 to 4.17 mm. The wall becomes stiffer on the way. At 80 mmHg a further widening costs 79 mmHg per millimetre of radius, and at 120 mmHg it costs 146. The vessel is thus soft at low pressure and stiff at high pressure. In this way it can store blood in each beat without widening much further when the pressure rises.

> **Calculation.** The artery with fibres: Integral over the wall at 4 mm: 99 mmHg; 80 mmHg at 3.80 mm, 120 mmHg at 4.17 mm

> **Calculation.** Stiffness of the artery: Slope of the pressure over the inner radius at 80 mmHg: 79 mmHg per mm; At 120 mmHg: 146 mmHg per mm; 146 ÷ 79 = 1.9

**Figure 7.** The matrix alone cannot hold the artery. The curves show the pressure that is needed to hold a given inner radius, with and without fibres around the vessel. The dashed line marks 100 mmHg. *Try:* lower the stiffness of the fibres and look at how far the vessel widens before it holds 100 mmHg. *Simplified:* all fibres run exactly around the vessel, its length is held, and there is no stress at rest.

Real arteries are less simple. An idealised artery has two families of collagen fibres that wind around it like screws of opposite sense [Ogden 2017, Section 1 Introduction]. Such fibres hold the length as well. The layers differ: in measurements on human arteries of the heart and the brain, the directions were more widely scattered in the inner and the outer layer than in the middle one [Ogden 2017, Section 6 The Effect of Fiber Dispersion]. The stretches of our artery were chosen for the sake of the example and not taken from a measurement. The argument remains: where fibres carry most of the load, they decide the behaviour under pressure, and a test across them does not see them.

**To remember.** Ask in which direction a sample was cut and where its fibres ran. A law without direction, fitted to a strip of artery or heart muscle, describes this strip. In the organ it can be wrong by a factor and not by percent.

Fibres at an angle to the pull

Let the fibres make the angle $\Theta$ with the strip at rest, in the plane of its wide side, and let the strip shrink equally in width and thickness. Then

$$
I_4 = \lambda^2\cos^2\Theta + \frac{\sin^2\Theta}{\lambda} .
$$

Fibres along the strip are stretched and fibres across it are shortened. At the stretch 1.5 the limit, $I_4 = 1$, lies at $\Theta = 62.7$ degrees. At very small stretch it lies at 54.7 degrees. In this law, fibres beyond the limit carry nothing. During the pull the fibres turn towards the strip, $\tan\theta = \lambda^{-3/2}\tan\Theta$, so more and more of them are loaded favourably. This turning alone makes the curve stiffer, also for fibres with a linear law.

> **Calculation.** Direction whose length does not change: 1.5² × c + (1 − c) ÷ 1.5 = 1 for c = cos²Θ = 0.2105, so Θ = 62.7°; For a stretch close to 1: c = 1 ÷ 3, so Θ = 54.7°

A strip with one family of slanted fibres does not stay straight. It tends to shear, and the clamps prevent this near the ends. It also shrinks by different amounts in width and thickness as soon as the fibres carry. The formula above is therefore exact only for an imposed deformation of this kind, and a first estimate for a real strip.

The angle of 54.7 degrees appears in technology too. In a closed tube whose strings carry everything, it is the angle from the axis at which the strings balance the double stress around the tube, known as the magic angle of wound vessels [Roylance 2001a, Example 1].

Two families, scattered fibres, and heart muscle

**Two families.** Each fibre family has its own direction and its own invariant, $I_4$ and $I_6$, and its own energy. The energies are added. In this form the families do not feel each other.

**Scatter.** Real fibres are spread around a mean direction. The common law replaces $I_4$ by a mixture of $I_1$ and $I_4$ with a number $\kappa$ for the dispersion: $I_4^* = \kappa I_1 + (1-3\kappa)I_4$. For $\kappa = 0$ all fibres are aligned, and for $\kappa = 1/3$ they point in all directions equally. The price is that the switch “only if stretched” then acts on the mean and not on each fibre.

**Heart muscle** has fibres in layers, so that three directions differ. The usual law adds an exponential term for the fibres, one for the layers, and one for the shear between them (**cm6**, section 2).

**Clots.** Fibrin, the network of a clot, stiffens with stretch as well. In shear tests of clots the stiffness increased with the strain [van Kempen et al. 2016, Strain stiffening]. Its fibres have no common direction at rest and turn into the direction of the pull, so laws without a preferred direction at rest are the usual start.

## 9. Time and lost work

**In short.** Soft tissue remembers. Held at a fixed length, its force falls. Held at a fixed force, it goes on lengthening for some time. Pulled back and forth, it returns less work than it received. Three elements, two springs and a dashpot, show all of this with one relaxation time. Whether a tissue appears soft or stiff, elastic or lossy, depends on the duration of the load compared with this time.

### Holding the strip

So far the force depended only on the present length. Now pull the strip quickly and hold it. The force is largest at once and then falls, fast at first and more slowly later, until a part of it remains. This is stress relaxation. Inside, water moves, and bonds and fibres rearrange, and both take time.

The simplest description uses two elements. A *spring* has a stress proportional to its strain, $\sigma = E\varepsilon$, and returns all work. A dashpot has a stress proportional to the *rate* of its strain, $\sigma = \eta\,\dot\varepsilon$, with a viscosity $\eta$ in Pa·s. It returns nothing, and all work becomes heat. In this section the strains are small, so that the laws are linear.

- In the Maxwell model the two stand in series. Held at a fixed length, its force falls to zero. It is a slow fluid.
- In the Kelvin-Voigt model they stand side by side. It describes a delayed lengthening. A sudden stretch would need an infinite force in the dashpot, and after it there is no relaxation. It is often used for artery walls in models of pulse waves, where no sudden steps occur (**cm3**, section 2).
- In the standard linear solid a spring $E_\infty$ stands beside a Maxwell element with the spring $E_1$ and the dashpot $\eta$. It is the simplest model that relaxes to a lasting force.

Held at the strain $\varepsilon_0$ from the time zero on, the third model has the stress

$$
\sigma(t) = \left(E_\infty + E_1 e^{-t/\tau}\right)\varepsilon_0, \qquad \tau = \frac{\eta}{E_1} .
$$

The factor of $\varepsilon_0$ is the relaxation modulus. It starts at $E_\infty + E_1$ and falls to $E_\infty$, and $\tau$ is the relaxation time, after which 37% of the falling part is left.

We give the strip a memory: $E_\infty = 30$ kPa, which is Young’s modulus from Section 4, $E_1 = 60$ kPa, and $\eta = 60$ kPa·s, so $\tau$ is 1 s. Stretched suddenly by 20% and held, it carries 18 kPa at first and 6 kPa at the end. The test of Section 1 was done slowly, and it has measured only the lasting part. At a strain of 20% the linear law is already rough. It serves here to keep the arithmetic short.

> **Calculation.** Stress of the held strip: At once: (30 + 60) × 0.2 = 18 kPa; At the end: 30 × 0.2 = 6 kPa

### Holding the force

Hang a weight on the strip instead. It lengthens at once by a part and then continues to lengthen towards a final value. This is creep. With the same three elements and the stress 6 kPa, the strain is 0.067 at first and 0.20 at the end.

> **Calculation.** Creep under 6 kPa: At once: 6 ÷ (30 + 60) = 0.067; At the end: 6 ÷ 30 = 0.20

Creep is slower than relaxation. The strip relaxes with the time of 1 s and creeps with the time

$$
\tau_c = \tau\,\frac{E_\infty + E_1}{E_\infty} = 3\ \text{s} .
$$

In relaxation the dashpot is driven by the spring in series with it in the same arm, while the total length stays the same. In creep the load passes step by step from this arm to the lasting spring, which has to be stretched on the way. Notes on viscoelasticity call the longer time of creep a general result that does not depend on the model [Roylance 2001b, Example 5]. A time from one test may therefore not be used as the time of the other.

**Figure 8.** Three models under a held length and a held force. Only the standard linear solid both relaxes and keeps a lasting force. *Try:* change from the held length to the held force, and compare how long the curves need to settle. *Simplified:* small strains, one relaxation time, and an immediate step. The sudden step gives the Kelvin-Voigt model an infinite force at the first moment, which is not drawn.

**To remember.** Compare the duration of the load with the relaxation time if the length is held, and with the creep time if the force is held. Much shorter: the tissue answers like a stiff spring. Much longer: like a soft one, or it flows if the model has no lasting spring. Only between the two does the time itself have to be modelled. With several relaxation times the comparison has to be made for each.

### Pulling back and forth

A heartbeat holds neither the length nor the force. Let the strain swing as $\varepsilon = \varepsilon_a\sin\omega t$, where $\omega$ is $2\pi$ times the number of swings per second. The stress of the strip is the sum of its two arms.

1.  **The lasting spring** follows the strain at every moment. Its stress is $E_\infty\varepsilon_a\sin\omega t$.

2.  **The Maxwell arm** has a spring and a dashpot in series. Both carry the same stress $\sigma_1$, and their rates of strain add up, $\dot\varepsilon = \dot\sigma_1/E_1 + \sigma_1/\eta$. Multiplied by $\eta$, this is

    $$
\tau\dot\sigma_1 + \sigma_1 = \eta\,\dot\varepsilon .
$$

3.  **Very slow and very fast swings.** In a very slow swing the first term is small. The arm has the stress $\eta\dot\varepsilon$ of the dashpot, which is in step with the *rate* of the strain. In a very fast swing the first term dominates. Then $\dot\sigma_1 = E_1\dot\varepsilon$, and the arm acts like its spring, in step with the strain itself.

4.  **All swings between.** The stress of the arm has both parts, $\sigma_1 = a\sin\omega t + b\cos\omega t$. Inserted in the equation, the terms with the sine give $a = \omega\tau\,b$, and those with the cosine $\omega\tau\,a + b = E_1\omega\tau\,\varepsilon_a$. Hence

    $$
a = E_1\varepsilon_a\,\frac{(\omega\tau)^2}{1+(\omega\tau)^2}, \qquad b = E_1\varepsilon_a\,\frac{\omega\tau}{1+(\omega\tau)^2} .
$$

Together, the stress has a part in step with the strain and a part in step with its rate:

$$
\sigma = \varepsilon_a\left(E'\sin\omega t + E''\cos\omega t\right), \qquad
E' = E_\infty + E_1\frac{(\omega\tau)^2}{1+(\omega\tau)^2}, \quad
E'' = E_1\frac{\omega\tau}{1+(\omega\tau)^2} .
$$

At $\omega\tau = 1$ both fractions are one half. Our strip then has $E' = 30 + 30 = 60$ kPa and $E'' = 30$ kPa.

The storage modulus $E'$ belongs to the work that comes back. The loss modulus $E''$ belongs to the work that does not. Plotted against the strain, the stress runs around a loop, which is called hysteresis. The area of the loop is the work lost in each cycle per volume, $\pi E''\varepsilon_a^2$. The ratio $E''/E'$ is called the loss tangent.

The loss is small for very slow swings, because the dashpot moves slowly and resists little. It is also small for very fast ones, because the dashpot has no time to move and its spring does all the work. For a given swing of the *length* it is largest at $\omega\tau = 1$.

For a given swing of the *force* the answer is another one, because a stiffer strip then moves less. As in relaxation and creep, the creep time takes the place of $\tau$. In our strip the loss is largest at $\omega\tau = 1/3$, and there it is 1.7 times as large as at $\omega\tau = 1$.

> **Calculation.** Loss for a given swing of the force: The loss grows with E″ ÷ (E′² + E″²); ωτ = 1: 30 ÷ (60² + 30²) = 0.0067; ωτ = 1/3: storage 36 kPa, loss 18 kPa, and 18 ÷ (36² + 18²) = 0.0111; 0.0111 ÷ 0.0067 = 1.7

At 1.2 heartbeats per second, $\omega\tau = 7.54$. The strip then has a storage modulus of 89 kPa and a loss modulus of 7.8 kPa. For a swing of 5% it loses 0.061 kJ/m³ in each beat, 55% of the largest energy that swings in and out of it. At this rate it is three times as stiff as in the slow test.

> **Calculation.** The strip at the rate of the heart: ωτ = 2π × 1.2 × 1 = 7.54; Storage: 30 + 60 × 56.8 ÷ 57.8 = 89 kPa; Loss: 60 × 7.54 ÷ 57.8 = 7.8 kPa; Lost in one beat: π × 7.82 × 0.05² = 0.061 kJ/m³; Largest energy in step with the strain: 89 × 0.05² ÷ 2 = 0.111 kJ/m³, ratio 0.55

**Figure 9.** The lost work depends on the rate. Left: storage and loss modulus over the rate of the swing. Right: the loop of stress and strain at the chosen rate. *Try:* move from a slow to a fast swing: the loop is thin, then wide, then thin and steep. *Simplified:* one relaxation time of 1 s. In tissue the loss changes much less with the rate.

The last remark matters in practice. Measured tissue usually has a loss that is spread over many rates, and a single relaxation time cannot follow it. The remedy is several Maxwell elements side by side, the generalised Maxwell model, each with its own time. Experiments show the loop itself clearly. In human heart muscle outside the body, it was significant even under very slow loading [Brown et al. 2025, Section 4.1 Viscosity].

In one study of clots made from the blood of pigs [van Kempen et al. 2016, Blood preparation], the storage modulus in shear was at least ten times the loss modulus [van Kempen et al. 2016, Frequency response], for swings of 1% strain with rates $\omega$ from 0.63 to 63 per second [van Kempen et al. 2016, Rheometry]. One swing then takes between 10 and 0.1 s. For loads of this duration, such clots answer mainly as elastic solids.

The test does not show whether they flow under a load that lasts for hours. A Maxwell model with a relaxation time of 100 s is a fluid. At the slowest of these rates its storage modulus is nevertheless 63 times its loss modulus, and at the faster ones the ratio is larger. The authors call the clots solids for a second reason as well: both moduli have only a minor dependence on the rate [van Kempen et al. 2016, Frequency response]. This speaks against the simple fluid of our example, whose loss modulus falls about a hundredfold over the same range. It does not exclude a fluid with several relaxation times, whose flow shows only under loads that last much longer than the longest swing of 10 s. Whether a clot flows under a long load has to be tested with a load that lasts as long.

> **Calculation.** A slow fluid in a fast test: In a Maxwell model storage ÷ loss = ωτ; 0.63 × 100 = 63

How much the memory matters for a beating heart is disputed (**cm1**, section 4, treats the artery). For a clot that is held under load, a law with memory is the usual choice (**t4**, section 4).

**To remember.** A stiffness from ultrasound or a fast oscillation need not be the stiffness of a slow test. In our strip they differ by a factor of three without any change of the tissue. State the rate together with the modulus.

The equation of the model, any history, and steps in time

**Equation.** The stress is the sum of the two arms, $\sigma = E_\infty\varepsilon + \sigma_1$, and the Maxwell arm obeys $\tau\dot\sigma_1 + \sigma_1 = \eta\,\dot\varepsilon$. With $\sigma_1 = \sigma - E_\infty\varepsilon$ this becomes $\sigma + \tau\dot\sigma = E_\infty\left(\varepsilon + \tau_c\,\dot\varepsilon\right)$, where $\tau_c = \tau(E_\infty+E_1)/E_\infty$. For a fixed strain it gives the relaxation with $\tau$, and for a fixed stress the creep with $\tau_c$. For swings, both moduli are often written as one complex number, $E^* = E' + iE''$.

**Another arrangement.** Some lectures put a spring in series with a Kelvin-Voigt element. It is the same model with other constants. Its sudden modulus is $E_0 = E_\infty + E_1$. The first lecture on physics-informed networks writes $E_0$, $E_\infty$, and a relaxation time for the same three quantities (**pn1**, section 7). For $E_1\to\infty$ at fixed $\eta$, the relaxation time goes to zero and the Kelvin-Voigt model remains.

**Any history.** In a linear model the effects of small steps of strain add up, each with its own age:

$$
\sigma(t) = \int_{0}^{t}\left(E_\infty + E_1e^{-(t-s)/\tau}\right)\dot\varepsilon(s)\,ds .
$$

This is the superposition of Boltzmann. If the 20% of our strip are not reached suddenly but evenly within 0.5 s, the stress at the end of the pull is 15.4 kPa in place of 18, and 2 s after the start 8.1 kPa. A relaxation test therefore underestimates the sudden modulus if the pull is not much faster than the relaxation.

> **Calculation.** An even pull within 0.5 s: At 0.5 s: 6 + 60 × 0.4 × (1 − e^(−0.5)) = 15.4 kPa; At 2 s: 6 + 9.44 × e^(−1.5) = 8.1 kPa

**Steps in time.** A program updates $\sigma_1$ in steps of $\Delta t$. The simple explicit step grows without limit for $\Delta t > 2\tau$. Multiplying the old value by $e^{-\Delta t/\tau}$ and adding $E_1\,\Delta\varepsilon\,(1-e^{-\Delta t/\tau})\tau/\Delta t$ is exact for an even pull within the step.

Lost work, the second law, and large deformations

The work done on the model is either stored in the springs or lost in the dashpot, $\sigma\dot\varepsilon = \dot W + \sigma_1^2/\eta$. The dissipation $\sigma_1^2/\eta$ is never negative if $\eta > 0$. This is what the second law of thermodynamics demands of a law of a material: no cycle may yield work at a constant temperature. In the sudden stretch by 20%, the second spring stores $\tfrac12 E_1\varepsilon_0^2 = 1.2$ kJ/m³, and during the relaxation all of it is lost in the dashpot. A network that learns a law with memory can be built so that its dissipation cannot become negative (Section 11).

> **Calculation.** Energy lost in the relaxation: ½ × 60 × 0.2² = 1.2 kJ/m³

For large deformations the springs are replaced by stored energies, and the dashpot acts on an inner state that follows the deformation with a delay. In a common approach the deformation is split into an elastic and a viscous part, $F = F_eF_v$. In another, the stress has a memory and the deformation is not split. Small strains, and this section, are the limit of both.

Loss by rate is not the only loss. Many soft tissues follow a lower curve when they are pulled for the second time, and the change lasts. This softening depends on the largest stretch reached so far and not on time. A viscoelastic model cannot describe it. Laboratories therefore often pull a sample several times before they record.

## 10. Active tension, residual stress, and growth

**In short.** Living tissue differs from rubber in three ways. Muscle produces a tension of its own. The unloaded tissue carries stresses inside, which an artery shows by springing open when it is cut. And tissue adds and removes material, which changes the length at which it is without load. All three are described by changing what counts as the state at rest, or by adding a stress to it.

### Muscle that pulls

A muscle can carry a force without being stretched. The usual model adds an active stress along the fibres to the passive one [Giantesio et al. 2017, 1. Introduction],

$$
\sigma = \sigma_\mathrm{passive} + T_a\,\mathbf a\otimes\mathbf a ,
$$

where $\mathbf a$ is the present unit direction of the fibres, $\mathbf a\otimes\mathbf a$ the matrix with the entries $a_ia_j$, and $T_a$ the active tension. Here it is a force per present area. Some papers use the area at rest or the third stress of Section 2, and the values then differ by a factor of the stretch or its square (**cm6**, section 3).

Suppose that our strip contained muscle with $T_a = 10$ kPa. If its ends are held at the length at rest, they feel 10 kPa. If they are released, the strip shortens until the pushing matrix balances the muscle, $G(\lambda^2 - 1/\lambda) + T_a = 0$. This gives $\lambda = 0.68$, so the strip is 6.8 mm long.

> **Calculation.** Free strip with active tension: 10 × (λ² − 1 ÷ λ) + 10 = 0, which is λ³ + λ = 1; λ = 0.682: 0.318 + 0.682 = 1.000

A second way describes the same muscle by a shortening in place of a force. The active part changes the length that the muscle would have without load, and the elastic part $F_e$ connects this length with the real one: $F = F_eF_a$. This is called active strain. If the active tension and the active shortening are one constant each, the two can be adjusted to agree in one state, and then they differ in others. If the free strip is to shorten to 6.8 mm in both, the held strip feels 14.7 kPa with active strain and 10 kPa with active stress.

> **Calculation.** The same strip with active strain, held at 10 mm: Length without load: 6.82 mm, so the elastic stretch is 1.466; 10 × (1.466² − 1 ÷ 1.466) = 14.7 kPa

A comparison along the strip alone cannot decide between them, because a tension that rises suitably with the stretch would make both agree in every such pull. A comparison of both for materials with fibres found that agreement in a pull along the fibres is not enough to decide which one is better [Giantesio et al. 2017, 1. Introduction]. The lecture on the muscle of the heart compares them in shear (**cm6**, section 3).

> **Calculation.** Active stress that imitates the active strain: Needed tension at the stretches 0.7, 1, and 1.2: 10.2, 14.7, and 19.2 kPa

### Stress without load

Cut a ring of artery, free of blood, and cut it once through its wall. It springs open into a sector, and this shows that the uncut ring carried a stress [Ogden 2017, Section 1 Introduction]. Such a stress without load is called residual stress. In the closed ring the inner side was pressed together and the outer side pulled. Forces add up to zero on every cut, so the mean hoop stress of the unloaded ring is zero.

Under pressure this has a large effect. In the artery of Section 8 the ring was assumed to be free of stress at rest. Then the inner side is stretched much more than the outer one, 1.78 against 1.33, and the stiffening fibres turn this into a large difference in stress. If the ring springs open when it is cut, its inner side starts from a compression. Under pressure the stretch is then more even.

In our artery at 99 mmHg, without residual stress, the hoop stress falls from 154 kPa at the inner surface to 25 kPa at the outer one, while the mean is 53 kPa. If the ring opens by a gap of 180 degrees, the same pressure gives 55 kPa inside and 52 kPa outside. The mean cannot change, because the balance of Section 3 fixes it.

> **Calculation.** Hoop stress with and without residual stress: Free of stress as a closed ring: 154 kPa inside, 25 kPa outside, mean 53 kPa; Free of stress as half a ring: 55 kPa inside, 52 kPa outside, mean 53 kPa; Both for the same pressure and the same loaded shape

The loaded shape is the same in both cases. Without pressure, the second artery is a little narrower than the first, with an inner radius of 2.15 in place of 2.25 mm.

> **Calculation.** Inner radius without pressure: Free of stress as a closed ring: 2.25 mm; Free of stress as half a ring: the radius at which the pressure is zero is 2.15 mm

How even the stress becomes depends on the gap. We chose 180 degrees because it gives nearly equal values. With a gap of 90 degrees the stress is 95 kPa inside and 36 kPa outside. With 270 degrees it is 30 and 77 kPa, and the peak has moved to the outer surface.

> **Calculation.** Hoop stress with other gaps: Gap of 90 degrees: 95 kPa inside, 36 kPa outside; Gap of 270 degrees: 30 kPa inside, 77 kPa outside; Same pressure, same loaded shape, mean 53 kPa

**Figure 10.** Residual stress changes how the wall shares its load. The drawing shows the ring cut open at rest, and the full curve the hoop stress through the wall at 99 mmHg. The dashed line is the mean, which is the same in all cases. *Try:* increase the gap and watch the peak at the inner surface fall. Clearly beyond 180 degrees the outer side carries more. *Simplified:* one layer with fibres around the vessel. The angle is a free choice here, and a wall of several layers need not open by one angle.

This is the reason why models without residual stress predict high peaks of stress at the inner surface. Such a peak can come from the missing residual stress and not from the disease that is studied. The angle cannot be seen in an image of a patient.

**To remember.** Ask of every stress field in a vessel wall which state was taken as free of stress. If it was the closed ring, the mean is reliable, and the peak at the inner surface probably is not. If a gap was assumed, ask where its size comes from.

### Growth

In weeks and months, tissue adds and removes material. Let the strip be held at 15 mm for a long time, and let it add material along its length until its length without load is 12 mm and no longer 10 mm. The length has not changed, and a look at the length alone shows nothing. Its elastic stretch, however, is now $15/12 = 1.25$, and its stress has fallen from 15.8 to 7.6 kPa.

> **Calculation.** Stress after growth at a held length: Elastic stretch: 15 ÷ 12 = 1.25; 10 × (1.25² − 1 ÷ 1.25) = 7.6 kPa, before 15.8 kPa

In general, the deformation is split into growth and an elastic part:

$$
F = F_eF_g .
$$

$F_g$ is the change of size and shape that each small piece would undergo if it were alone. $F_e$ is the elastic deformation that fits the pieces together and carries the load. Only $F_e$ enters the energy. Growth changes the volume by the factor $\det F_g$, and the elastic part keeps the volume. In the strip $F_g$ has the factor 1.2 along the length and adds 20% of volume. At the same length the strip is therefore thicker than before, with a cross-section of 3.2 in place of 2.67 mm². Its force has fallen less than its stress, from 42.2 to 24.4 mN, because the lower stress acts on a larger area.

> **Calculation.** Force after growth at a held length: Volume: 1.2 × 40 = 48 mm³, so the cross-section is 48 ÷ 15 = 3.2 mm²; Force: 7.63 × 3.2 = 24.4 mN, 58% of 42.2 mN

If neighbouring pieces grow differently, they no longer fit together without force. Growth then produces residual stress, and the description of growth seems to have come largely from the wish to understand residual stresses [Cyron and Humphrey 2017, Section 3.1 Kinematic growth models].

The split says nothing about *why* and how fast $F_g$ changes. A common rule lets the wall thicken until its stress has returned to a preferred value. By Laplace’s law, a wall under 20% more pressure at the same radius has to become 20% thicker for this. A second family of models follows the renewal instead. Each constituent of the wall is removed and replaced at its own rate, and new fibres are laid down already stretched. A review sees the limit of the first approach in the fact that it does not consider these processes, and $F_g$ is typically chosen by rule of thumb [Cyron and Humphrey 2017, Section 3.1 Kinematic growth models]. Both approaches are treated with examples in the lecture on growth and ageing (**cm12**, section 3).

The three additions have a common form. Active strain and growth take out of $F$ a factor that changes the length at rest, and residual stress can be described in the same way, by the sector of the cut ring. In each case the energy acts on $F_e$ and not on the visible $F$. An image shows $F$ at best.

The heart as a sphere

A first estimate for the heart takes its left chamber as a sphere with the inner radius $r_i$ and the outer radius $r_o$. In a thin sphere, a cut through the middle gives $p_\mathrm{in}\,\pi r^2 = \bar\sigma\,2\pi rh$, so the mean wall stress is $p_\mathrm{in}r/(2h)$. With the numbers of our artery a sphere would have 27 kPa in place of 53 kPa.

> **Calculation.** A thin sphere with the sizes of the artery: 13.3 × 4 ÷ (2 × 1) = 27 kPa

This is already rough, because the wall is a quarter of the radius: with the exact area of the cut the mean is 24 kPa. The heart’s wall is thicker still. In a sphere two hoop stresses act at right angles to each other, and the balance of a thin layer is

> **Calculation.** The sphere with the exact area: 13.3 × 4² ÷ (5² − 4²) = 24 kPa

$$
\frac{d\sigma_r}{dr} = \frac{\sigma_\theta + \sigma_\phi - 2\sigma_r}{r} .
$$

If the fibres lie in all directions parallel to the surface and carry the active tension $T_a$, the two hoop stresses together are higher by $T_a$ than without muscle. If the stress that the law of the resting tissue gives is neglected, only the unknown pressure $p$ of Section 6 remains beside the muscle. It acts equally in all three directions and cancels in the balance. So $d\sigma_r/dr = T_a/r$, and the sum over the wall gives

$$
p_\mathrm{in} = T_a\ln\frac{r_o}{r_i} .
$$

The pressure that a given tension can produce depends only on the ratio of the radii. The lecture on the muscle of the heart calculates the tension of a heartbeat with it (**cm6**, section 4).

## 11. Learned solvers and learned laws

**In short.** A neural network can represent the displacement of a body. It can be trained on the balance at every point, on the stored energy, or on displacement and stress together. The three losses see different things, and none of them tells from its value alone whether the stress is right. Networks can also learn the law of the material. They are more useful if the rules of this lecture are built in and not only hoped for.

### Three losses for one problem

In a physics-informed network the displacement $\mathbf u(\mathbf X)$ is the output of a network, and its derivatives follow by automatic differentiation. From them follow $F$, the stress, and a loss. There are three common choices, and the table after them compares them.

**The balance at every point.** The strong form of Section 3 is taken at many points, and the squared misses are added up. Misses at the boundary are further terms. This form is general but demanding. It needs second derivatives, so a network of straight pieces (ReLU) cannot be used, and its loss consists of terms with different units that have to be weighted against each other.

**The energy.** The loss is the stored energy minus the work of the loads, and its minimum is the solution (last box of Section 5). The body has to be held somewhere, because otherwise a load that is not balanced pulls it away, and the energy has no minimum. This loss has one term and no weights except for the clamps, and it needs only first derivatives [Fuhg and Bouklas 2021, Section 3 Deep neural networks, Physics-informed Neural Networks and the Deep Energy Meth…]. This is the deep energy method. Its price is the sum over the volume. The energy is approximated by a weighted sum at selected points [Samaniego et al. 2019, Section 4.2 Deep Energy Method], and a network can learn to put strong deformation between the points, where the sum does not see it. The loss then falls below the true minimum. New points in every step and a check on a denser set expose this.

**Displacement and stress together.** In the mixed form the network returns both. The balance then needs only first derivatives of the stress, and the law of the material becomes a further term of the loss.

|                             | Strong form                                                     | Energy                                                                 | Mixed form                                                    |
|:----------------------------|:----------------------------------------------------------------|:-----------------------------------------------------------------------|:--------------------------------------------------------------|
| Loss                        | squared $\operatorname{Div}P$ at many points, squared misses at the boundary | stored energy minus work of the loads                                  | as the strong form, with displacement *and* stress as outputs |
| Derivatives of $\mathbf u$     | second                                                          | first                                                                  | first                                                         |
| Given forces at the surface | must be added as a term                                         | contained in the work of the loads                                     | imposed on the stress output                                  |
| Value at the solution       | zero                                                            | unknown                                                                | zero                                                          |
| Needs                       | a law with a smooth stress                                      | a law with an energy, loads with an energy, a good sum over the volume | weights between more terms                                    |
| Constant volume             | a second output $p$, and $(J-1)^2$ as a term                | a punishment $\tfrac K2(J-1)^2$ as a part of the energy                          | as the strong form                                            |
| Time and lost work          | possible                                                        | only step by step                                                      | possible                                                      |

Three ways to train a network on a problem of solid mechanics. Clamped places can be built into the output in all three.

### What the strip reveals about the losses

The strip with the hung load of 10.56 kPa is a fair small test, because we know the solution.

Let a network propose that the strip is stretched evenly by some factor $\lambda$. An even stretch has the same stress everywhere, so $\operatorname{Div}P = 0$ at every inner point, for *every* $\lambda$. The loss inside is exactly zero for the right stretch and for all wrong ones. Only the term at the end of the strip, where the load hangs, distinguishes them. If this term has a small weight, or few points, the training can report a tiny loss for a wrong length.

The energy per volume, $W(\lambda) - P_0(\lambda-1)$, has its minimum at 1.5. A guess of 1.4 lies 0.08 kJ/m³ higher, a small difference that the optimiser has to find.

> **Calculation.** Energy of the strip with its load: Stretch 1.5: 2.917 − 10.56 × 0.5 = −2.361 kJ/m³; Stretch 1.4: 1.943 − 10.56 × 0.4 = −2.279 kJ/m³; Difference 0.08 kJ/m³

The minimum of the energy is not zero, here −2.36 kJ/m³, so the value of the loss does not show how far the training has come. A comparison with the energy of a finite element solution helps only in part, because close to the minimum the energy hardly changes. A stretch of 1.45 in place of 1.5 misses the energy by 0.9% and the nominal stress by 7.7%. The stress should therefore be compared as well. Without such a solution, the balance at every point *and* the forces at the surface can be evaluated afterwards.

> **Calculation.** Energy and stress close to the minimum: Energy at the stretch 1.45: −2.341 against −2.361 kJ/m³, 0.9%; Nominal stress: 9.74 against 10.56 kPa, 7.7%

**Figure 11.** For an evenly stretched strip, the balance inside does not see the size of the stretch, and the energy does. Curves over the guessed stretch: the loss inside, the loss at the loaded end, and the energy. *Try:* change the load: the minimum of the energy and the zero at the end move together, and the curve of the inside stays at zero. *Simplified:* only even stretches are allowed. A network can also propose uneven ones, and then the loss inside has work to do.

**To remember.** Report the parts of a loss separately, with units. Where the load is given as a force at the surface, this force decides the size of the deformation, and its term is the first to check. In the strip, a loss inside of zero is compatible with any length.

### Where solids are hard for networks

**Nearly constant volume.** The trouble of Section 6 returns. In the strong form, the large bulk modulus multiplies one part of the loss, and the training spends its effort on the volume alone. A study of this case reports that a standard network returned almost no displacement, with an error of about 100% [Dick et al. 2025, Section 6.1 Example 1 (Two-dimensional case)], when the Lamé parameter for the volume was 10⁵ times the shear modulus. Its authors split the equations into balanced parts [Dick et al. 2025, Section 1 Introduction] and came to an error of 0.2% in the same problem. According to them the cause is the imbalance between the two parts of the stress [Dick et al. 2025, Section 1 Introduction], which steers the training towards a solution near zero [Dick et al. 2025, Section 3 Effects of incompressibility: Volumetric locking in PINN training]. The result resembles locking, but in finite elements the cause is that the elements have too few ways to deform.

In the energy form, the punishment $\tfrac K2(J-1)^2$ keeps the solution a minimum, with an error that falls as $K$ grows. The unknown pressure $p$ of Section 6 cannot simply be added as a second output and the energy be minimised. At a fixed $p$ the solution need not be a minimum in the displacement. The Research part below shows what can be done.

**Concentrated stress.** At a corner, a clamp, or the edge of a hole, the stress changes over a short distance. Networks prefer smooth functions. In one comparison, by the authors of a competing method, the strong form and the energy average out such concentrations [Fuhg and Bouklas 2021, Section 4 Mixed Deep Energy Method (MDEM)] while the displacement looks right. This is the same warning as for the friction at the wall of a vessel (**M5**, section 14): a quantity that contains a derivative is usually worse than the field from which it is taken.

**Loads that follow the surface** have a simple energy only in special cases, such as a given pressure in a closed vessel (Section 5). Friction and lost work have none for the whole process. Memory can be treated step by step, with an energy for each step in time.

#### The mixed form (research level)

The term for the law is the squared difference between the stress output of the network and the stress that the law gives for its displacement. Forces at the surface can be imposed on the stress output directly. In one study, which estimated the two constants of Hooke’s law, separate networks for displacement and stress worked better than one network for both [Haghighat et al. 2020, Section 3.3 Identification of model parameters: PINN trained on the exact solution], with constructed data. In the comparison above, the version of the energy method with additional stress outputs resolved the stress at the clamp [Fuhg and Bouklas 2021, Section 5.1 Uniaxial loading], which the other two did not. It was proposed by the same authors and shown in two dimensions.

For constant volume there is another mixed form, the one of Section 6. Its second output is the pressure $p$ in place of the whole stress, and $J = 1$ becomes a term of the loss. One might use the function $\mathcal L(\mathbf u,p)$ of Section 6 as a loss. Gradient descent in both outputs can lower it without limit, by choosing $p$ of the same sign as $J - 1$ and making it large. Raising the function in $p$ while the displacement lowers it is not enough in general either, because the solution need not be a minimum in $\mathbf u$ at fixed $p$.

Two ways remain:

- **Add the punishment and keep $p$.** At the solution $J = 1$, so the term $\tfrac K2(J-1)^2$ changes neither the stress nor $p$ there. Away from it, every change of volume costs energy, and with a large enough $K$ the solution becomes a minimum in $\mathbf u$ at the right $p$. In our strip the second derivative for an even growth rises from $-4.2$ kPa to $9K - 4.2$ kPa. Now $\mathbf u$ can lower the function while $p$ raises it. This is known as the augmented Lagrangian method.
- **Return to squared residuals** of the balance and of $J = 1$. Their minimum is zero, and the difficulties of the strong form return with them.

We tested the first way on the strip with its hung load, with the three stretches and $p$ as the only unknowns and without a network. Without the punishment, the two stretches across fell to zero. With $K = 100$ kPa the same steps found the stretches 1.5 and 0.816 and $p = 6.67$ kPa.

> **Calculation.** Lowering in the stretches and raising in p: Start: stretches 1.2, 0.9, and 0.9, and p = 3 kPa; Steps: 0.001 for the stretches and 0.01 for p; Without punishment: the stretches across fall below 0.001; With K = 100 kPa: 1.500, 0.816, 0.816, and p = 6.67 kPa

A punishment of the volume alone, without $p$, avoids the saddle altogether. Its error is of the size $G/K$, and a large $K$ brings back the imbalance. For our strip this error is below 1% at 100 times $G$ and below 0.1% at 1000 times $G$.

If the pressure is prescribed nowhere and the whole surface is clamped, $p$ is determined only up to a constant. One value then has to be fixed.

### Laws that are learned

The other use of networks replaces the formula for $W$. A network that maps the deformation directly to the stress can violate every rule of Section 5. It may change its answer when the sample turns, produce work in a cycle, or carry a stress at rest. The usual design avoids this by its structure:

- **Inputs are invariants**, so turns have no effect.
- **The output is one energy**, and the stress is its slope. No cycle produces work.
- **The value and the slope at rest** are subtracted, or vanish by the choice of the functions. For constant volume, the unknown pressure takes up what is left.
- **The energy is convex in a suitable sense**, by layers that cannot bend the wrong way.
- **For a memory**, a second potential gives the rate of the inner state, and its shape makes the dissipation non-negative.

Such networks exist for elastic tissue with all these conditions built in and the common laws as special cases [Linka and Kuhl 2022, Section 5 Constitutive Artificial Neural Networks], and for viscoelastic tissue with objectivity and the second law satisfied from the start [Tac et al. 2023, Abstract]. The lectures on thrombosis treat them in detail (**t4**, sections 2 to 4).

The rules remove impossible laws. They do not choose the right one among the possible. A flexible network that was trained on pulls in one direction is as free in two directions as laws A and B of Section 7, and usually freer. A learned law needs *more* kinds of tests than a formula with two constants.

**To remember.** Judge a learned law by a test that was kept out of the training and that differs in kind: another direction, another rate, or another mode of loading, as close as possible to the later use. An accuracy on held-out points of the same curves says little.

## Summary

**The deformation.** The deformation gradient $F$ maps short arrows at rest to arrows now. It contains turns, which cause no stress. $C = F^{\mathsf T}F$ and the invariants made from it do not contain them. Every stretch refers to a state at rest, which in a patient is not visible.

**The forces.** Stress is a rule that turns a direction into a force per area. The nominal stress refers to the area at rest and the true stress to the present one. The balance of forces alone gives the mean hoop stress in the wall of a round vessel without load from outside, $p_\mathrm{in}r/h$ with the present radius and thickness. The distribution in the wall and the shape need a law of the material.

**The law.** For a material without preferred direction, Hooke’s law with two constants holds for small strains, if the squared turns are much smaller than the strains. For larger ones, the stress of an elastic material is the slope of a stored energy. For constant volume, this leaves a pressure open, which the boundary conditions and the balance fix. In programs, constant volume needs elements or unknowns that are made for it.

**The artery.** The strip along the vessel gave a law for the matrix, and with it the artery could not hold 40 mmHg. Fibres around the vessel, which the strip test did not stretch, hold 100 mmHg. The failure alone did not show that fibres were missing. This needs a second strip in the other direction. Constants from one test describe this test, and how wrong they are elsewhere depends on the later use. A model of the organ needs the directions, rates, and stretches of the organ.

**What living tissue adds.** The duration of the load, compared with the relaxation time, decides whether a tissue appears soft or stiff. Muscle adds a tension, growth changes the size at rest, and residual stress changes how the load is distributed in the wall. How even the load becomes depends on the gap of the cut ring. In each case the stress depends on more than the visible deformation.

**Networks.** The strong form, the energy, and the mixed form see different things. In the strong form, an evenly stretched strip has no loss inside, whatever its length. At constant volume the solution is a minimum of the energy only among shapes that keep the volume. Learned laws should have the rules built in, and they need several kinds of tests.

**To remember.** If you remember one habit from this lecture, let it be this: before a stress is believed, ask for four statements. Which state counts as rest? Which area does the stress refer to? Which test gave the constants, in which direction and at which rate? And does the mean stress agree with the balance of forces?

## Open questions

- **What is the state at rest of an artery or a heart in a living person?** Images show loaded shapes only. Methods exist that calculate backwards to an unloaded shape, and they usually leave out the residual stress.
- **How much do time and loss matter in the beating heart?** One review finds the question still under debate [Brown et al. 2025, Section 4.1 Viscosity].
- **Is tissue incompressible enough?** For the contracting wall of a healthy heart, the newer measurements quoted in Section 6 contradict it, and older ones do not. In infarcted regions of sheep hearts and in patients with one form of heart failure, the loss of volume was smaller or absent, and some infarcted regions gained volume. What this means for the constants that were fitted under the assumption is not settled.
- **Which set of tests is sufficient for a tissue with fibres?** There is no general answer. Tests with many kinds of deformation in one sample are a promising way. The study named in Section 7 showed this on constructed data.

## Check yourself

The exercises use only the open text. Unless stated otherwise, the volume is constant and the law is neo-Hookean.

**1. A piece of clot.** A strip of clot is 8 mm long, 3 mm wide, and 1 mm thick at rest. A force of 9 mN holds it at 10 mm. Calculate the stretch, both stresses, the shear modulus, and Young’s modulus near rest. Name one property of clots that this calculation ignores.

**2. A wider vessel.** An artery with an inner radius of 10 mm and a wall of 1.5 mm widens over the years to 15 mm with a wall of 1.0 mm. The pressure is 120 mmHg, or 16 kPa. How does the mean hoop stress change? Which assumption about the material did you need?

**3. Two laboratories.** One group reports a Young’s modulus of 30 kPa, another 16 kPa, both for strips of the same tissue. Name two reasons other than a difference of the samples.

**4. A strip in a cuff.** The strip of the running example is held at the stretch 1.5 while its sides are pushed with 8 kPa. Which force do the clamps measure? A network was trained on strips with free sides to predict the stress from $F$ alone. What does it return in this case?

**5. One curve.** A study fits a law with two constants to a pull in one direction, up to the stretch 1.4, with an excellent fit. It then uses the law to calculate the wall of an artery. Which two things are missing, and which test would you ask for first?

**6. A memory.** A sample is stretched quickly by 5% and held. Its stress is 4.0 kPa at once, 2.1 kPa after 2 s, and 1.0 kPa after a long time. Determine the three constants of the standard linear solid. With which characteristic time would the same sample creep?

**7. Growth or relaxation.** A strip is held at 15 mm. After some weeks its force has fallen to less than half. One colleague says that it has relaxed, another that it has grown. Which single measurement would you make after the strip is released?

**8. A perfect loss.** A network for the strip with a hung load reports a squared residual of the balance of 10⁻¹⁰ at 10,000 points, and the predicted stretch is 1.2 instead of 1.5. How is this possible, and which number should have been reported?

**9. Fibres in a strip.** A tissue has the energy $W = \tfrac G2(I_1 - 3) + c\,(I_4 - 1)^2$ with $G = 10$ kPa and $c = 2$ kPa. The second part counts only for $I_4 > 1$. Derive the nominal stress of a strip that is pulled along its fibres, and calculate it at the stretch 1.2. What does a strip carry at the same stretch if its fibres lie exactly across the pull? A colleague has tested only the second strip and plans to use its law for a vessel whose fibres run around it. What is the consequence?

Answers

**1.** The stretch is 1.25, the nominal stress 3.0 kPa, the true stress 3.75 kPa, the shear modulus 4.9 kPa, and Young’s modulus 14.8 kPa. The calculation ignores the time. A clot relaxes while it is held, so the force of 9 mN belongs to a certain moment. It also ignores that a clot can lose plasma and with it volume, and that it stiffens with the stretch.

> **Calculation.** Exercise 1: Stretch: 10 ÷ 8 = 1.25; Nominal stress: 9 mN ÷ 3 mm² = 3.0 kPa, true stress 3.0 × 1.25 = 3.75 kPa; Shear modulus: 3.0 ÷ (1.25 − 1 ÷ 1.25²) = 4.9 kPa; Young’s modulus: 3 × 4.92 = 14.8 kPa

**2.** It rises from 107 to 240 kPa, to 2.25 times. No assumption about the material was needed. The formula gives only the mean for a round vessel without load from outside. The peak can be higher than this mean, in a round vessel at the inner surface (Section 10), and also in a vessel that is not round or whose wall is not equally thick all round.

> **Calculation.** Exercise 2: Before: 16 × 10 ÷ 1.5 = 107 kPa; After: 16 × 15 ÷ 1.0 = 240 kPa; 240 ÷ 107 = 2.25

**3.** One may have measured near rest and the other at a stretch of about 1.5, where the slope of the nominal stress is half as large, as Section 4 shows. They may have used different rates: a fast test contains the part that relaxes. They may have divided by different areas, or cut the strips in different directions.

**4.** The true stress along the strip is $15.83 - 8 = 7.83$ kPa, the nominal stress 5.22 kPa, and the force 20.9 mN. The network returns the same stress as for free sides, because $F$ is the same. It cannot know the push. It should learn the energy, and the solver should find the pressure from the boundary.

> **Calculation.** Exercise 4: 15.83 − 8 = 7.83 kPa; 7.83 ÷ 1.5 = 5.22 kPa; 7.83 × 4 ÷ 1.5 = 20.9 mN

**5.** The law has no direction, although the artery has fibres, and it was tested in one direction only, although the artery is pulled in two. It may also lack the state at rest and residual stress. The first test to ask for is a pull in two directions, around the vessel and along it, with both forces recorded and up to the stretches in the body.

**6.** The sudden modulus is $4.0/0.05 = 80$ kPa and the lasting one 20 kPa, so $E_\infty = 20$ and $E_1 = 60$ kPa. The falling part has shrunk from 3.0 to 1.1 kPa in 2 s, which gives a relaxation time of 2.0 s and a viscosity of 120 kPa·s. In creep the time is four times as long, 8 s, if the model is right. Three readings always fit three constants, so they do not test the model. A model with two relaxing arms, with times of 0.5 and 6 s, gives the same three readings. In creep it is faster at first, but it takes longer to approach its final length. A fourth reading at 0.5 s would separate the two, 3.3 against 2.9 kPa.

> **Calculation.** Exercise 6: 4.0 ÷ 0.05 = 80 kPa, 1.0 ÷ 0.05 = 20 kPa, difference 60 kPa; 1.1 ÷ 3.0 = 0.37, and 2 s ÷ ln(3.0 ÷ 1.1) = 2.0 s; Viscosity: 60 × 2.0 = 120 kPa·s; Creep: 2.0 × 80 ÷ 20 = 8 s

> **Calculation.** Exercise 6, two relaxing arms: Arms of 30 kPa with 0.5 s and 30 kPa with 6 s beside a spring of 20 kPa; At once 4.0, after 2 s 2.1, at the end 1.0 kPa; After 0.5 s: 2.9 kPa, with one arm 3.3 kPa; Creep: 63% of the way after 12.6 s in place of 8 s

**7.** Measure the mass of the tissue without its water, and compare it with that of a neighbouring strip taken at the start. Growth adds material, and relaxation does not. The length without load is the easier measurement, but it decides only in one direction. If the strip returns to its old length after some waiting, it has relaxed and not grown in length. If it stays longer, it may have grown, but a strip without a lasting spring, or a damaged one, stays longer as well. The force alone cannot distinguish the two.

**8.** An even stretch of any size satisfies the balance inside exactly. The network has found one of them, with the wrong force at the end. The difference between the stress at the end and the load should have been reported: at the stretch 1.2 the strip carries 5.06 kPa in place of 10.56 kPa.

> **Calculation.** Exercise 8: 10 × (1.2 − 1 ÷ 1.2²) = 5.06 kPa

**9.** Along the fibres $I_4 = \lambda^2$. The matrix gives $G(\lambda - \lambda^{-2})$ as before. The slope of the second part over the stretch is $2c\,(\lambda^2 - 1)\cdot 2\lambda = 4c\,\lambda(\lambda^2 - 1)$. At the stretch 1.2 the matrix carries 5.06 kPa and the fibres 4.22 kPa, together 9.28 kPa. Across the pull the fibres are shortened, $I_4 = 1/\lambda = 0.83$. They carry nothing, and the strip has 5.06 kPa. The law of the second strip contains only $G$. It underestimates the stress around the vessel, and a model with it widens too much under pressure. A strip cut around the vessel, or an inflation test, is needed as well.

> **Calculation.** Exercise 9: Matrix: 10 × (1.2 − 1 ÷ 1.2²) = 5.06 kPa; Fibres: 4 × 2 × 1.2 × (1.2² − 1) = 4.22 kPa; Together 9.28 kPa; Across: I₄ = 1 ÷ 1.2 = 0.83, below 1

## Limits of the evidence

The lecture teaches a theory that is well established, and most of its numbers are our own calculations. Its limits lie in the example and in the values of the material.

- **Strip, artery, and constants are constructed.** The shear modulus of 10 kPa, the two constants of the fibres, and the sizes at rest were chosen so that the numbers are simple and the artery holds about 100 mmHg. They were not fitted to measurements. The stretches of 1.3 to 1.8 in the wall follow from this choice, and we hold no measurement with which to compare them.
- **The artery is simplified.** All fibres run around it, its length is held at the length at rest, and its wall has one layer. Real arteries are stretched along their length, have slanted fibres, and have layers that differ. How much laws A and B differ in an artery, and where the peak of the stress lies, depends on these choices.
- **General mechanics is stated without a source.** Definitions, derivations, and results that stand in every textbook have no note in the margin. This includes the names and forms of the common laws, the conditions for a pair of elements, the speed of shear waves, the spread of the loss over many rates, and the softening after the first pull. Statements about single studies and disputed points have one.
- **The gap of the cut ring is an assumption.** The value of 180 degrees was chosen because it makes our stress nearly even. We hold no measurement of this angle in a human artery. The original paper on the law with scattered fibres could not be obtained either, and the chapter by Ogden stands in its place.
- **The relaxation time of 1 s is an assumption.** It lies where the effects can be shown. The ratio of storage and loss in clots comes from one laboratory study with blood from pigs, and it says nothing about loads that last for hours.
- **Learned solvers are illustrated and not reviewed.** The studies were carried out on simple shapes, often by the authors of the recommended method. That a method failed there does not show that it must fail.

The formulas can be trusted within their conditions. The constants are examples, and a real tissue needs its own.

Table of evidence

The table lists the sources that carry a statement in the lecture, and what kind of text each one is.

| Source                                                                                                                                                                                       | Kind                                    | Used for                                                       |
|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------|:---------------------------------------------------------------|
| Ogden 2017 (Ogden 2017)                                                                                                                                                                      | chapter on the mechanics of soft tissue | fibres, constant volume, residual stress, limits of tests      |
| Mihai and Goriely 2017 (Mihai and Goriely 2017)                                                                                                                                              | review of moduli at large deformation   | two constants, functions in place of constants, types of tests |
| Roylance 2000 and 2001 (Roylance 2001a), (Roylance 2000a), (Roylance 2001b)                                                                                                                  | course notes                            | pressure vessels, steel, creep and relaxation                  |
| Brown and others 2025 (Brown et al. 2025)                                                                                                                                                    | review of heart modelling, preprint     | shape at rest, locking, loss of volume, time                   |
| Land and others 2015 (Land et al. 2015)                                                                                                                                                      | comparison of programs                  | loads that follow the surface                                  |
| Giantesio and others 2017 (Giantesio et al. 2017)                                                                                                                                            | theoretical study                       | active stress and active strain                                |
| Cyron and Humphrey 2017 (Cyron and Humphrey 2017)                                                                                                                                            | review                                  | growth                                                         |
| van Kempen and others 2016 (van Kempen et al. 2016)                                                                                                                                          | laboratory study of clots               | stiffening, storage and loss                                   |
| Samaniego and others 2019 (Samaniego et al. 2019), Fuhg and Bouklas 2021 (Fuhg and Bouklas 2021), Haghighat and others 2020 (Haghighat et al. 2020), Dick and others 2025 (Dick et al. 2025) | method papers on networks               | losses, concentrated stress, nearly constant volume            |
| Linka and Kuhl 2022 (Linka and Kuhl 2022), Tac and others 2023 (Tac et al. 2023), Alheit and others 2026 (Alheit et al. 2026)                                                                | method papers on learned laws           | rules built into the network, tests with many deformations     |

## Further reading

These texts explain a part of the lecture more fully.

- **Mechanics of soft tissue with fibres and residual stress:** the chapter by Ogden, with the tube and the cut ring worked out (Ogden 2017).
- **Moduli at large deformation:** Mihai and Goriely show how many different quantities are called a modulus (Mihai and Goriely 2017).
- **First steps for engineers:** the course notes by Roylance on deformation (Roylance 2000b), balance (Roylance 2000c), and viscoelasticity (Roylance 2001b).
- **Modelling of the heart:** the review by Brown and others, with sections on laws, volume, and numerical methods (Brown et al. 2025).
- **Growth:** the review by Cyron and Humphrey, which compares the two families of models (Cyron and Humphrey 2017).
- **Energy as a loss:** Samaniego and others, with worked examples step by step (Samaniego et al. 2019).

These lectures of the other series use the module most:

- **t4** treats learned laws, their rules, and the coupling with a solver.
- **cm1** and **cm3** use the mechanics of the artery wall, **cm5** couples the wall with the flow, **cm6** treats heart muscle and active tension, and **cm12** growth, ageing, and aneurysms.
- **hc3** estimates the stiffness of the heart muscle from images, and **pn1** treats networks for a wall with memory.

## References

- Alheit et al. 2026. CANN-EUCLID: unsupervised constitutive artificial neural network model discovery from full-field data. https://arxiv.org/abs/2606.14565
- Brown et al. 2025. Cardiac mechanics modeling: recent developments and current challenges. https://arxiv.org/abs/2509.07971
- Cyron and Humphrey 2017. Growth and Remodeling of Load-Bearing Biological Soft Tissues. https://pmc.ncbi.nlm.nih.gov/articles/PMC5342900/
- Dick et al. 2025. A decomposition-based robust training of physics-informed neural networks for nearly incompressible linear elasticity. https://arxiv.org/abs/2505.21994
- Fuhg and Bouklas 2021. The mixed deep energy method for resolving concentration features in finite strain hyperelasticity. https://arxiv.org/abs/2104.09623
- Giantesio et al. 2017. A comparison between active strain and active stress in transversely isotropic hyperelastic materials. https://arxiv.org/abs/1709.04977
- Haghighat et al. 2020. A deep learning framework for solution and discovery in solid mechanics. https://arxiv.org/abs/2003.02751
- Land et al. 2015. Verification of cardiac mechanics software: benchmark problems and solutions for testing active and passive material behaviour. https://doi.org/10.1098/rspa.2015.0641
- Linka and Kuhl 2022. A new family of Constitutive Artificial Neural Networks towards automated model discovery. https://arxiv.org/abs/2210.02202
- Mihai and Goriely 2017. How to characterize a nonlinear elastic material? A review on nonlinear constitutive parameters in isotropic finite elasticity. https://pmc.ncbi.nlm.nih.gov/articles/PMC5719638/
- Ogden 2017. Nonlinear Continuum Mechanics and Modeling the Elasticity of Soft Biological Tissues with a Focus on Artery Walls. https://summerschool.tugraz.at/images/phocadownload/Ogden-Book_Chapter-2016.pdf
- Roylance 2000a. Constitutive Equations. https://ocw.mit.edu/courses/3-11-mechanics-of-materials-fall-1999/b51fefe25af90628d210e7029c7f744c_MIT3_11F99_const.pdf
- Roylance 2000b. The Kinematic Equations. https://ocw.mit.edu/courses/3-11-mechanics-of-materials-fall-1999/d2507a08fe8bf09123bd0b333917a036_MIT3_11F99_kin.pdf
- Roylance 2000c. The Equilibrium Equations. https://ocw.mit.edu/courses/3-11-mechanics-of-materials-fall-1999/e0adfb0f62091b587d39b99bfc213e19_MIT3_11F99_eq.pdf
- Roylance 2001a. Pressure Vessels. https://ocw.mit.edu/courses/3-11-mechanics-of-materials-fall-1999/082fcd712adffa589a670f9f8dfdd49a_MIT3_11F99_pv.pdf
- Roylance 2001b. Engineering Viscoelasticity. https://ocw.mit.edu/courses/3-11-mechanics-of-materials-fall-1999/d173f95347f59d59dd9b7387ab4303e7_MIT3_11F99_visco.pdf
- Samaniego et al. 2019. An Energy Approach to the Solution of Partial Differential Equations in Computational Mechanics via Machine Learning: Concepts, Implementation and Applications. https://arxiv.org/abs/1908.10407
- Tac et al. 2023. Data-driven anisotropic finite viscoelasticity using neural ordinary differential equations. https://arxiv.org/abs/2302.03598
- van Kempen et al. 2016. A constitutive model for developing blood clots with various compositions and their nonlinear viscoelastic behavior. https://pmc.ncbi.nlm.nih.gov/articles/PMC4792371/
