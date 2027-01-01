# Built-in constraints, conservation, and symmetry

Source: https://xserban.github.io/folia/pinns/posts/pn4-hard-constraints/ · Version 0.32 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Sun et al. 2019, Section 2.3 Boundary Condition Enforcement], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains which properties of a blood flow can be guaranteed by the construction of a network, among them the velocity at the wall, the conservation of mass, and the behaviour of a turned vessel, and what such a guarantee leaves open. The lecture builds on Lecture 1, which introduces the running example and the loss of a physics-informed network.*

## Introduction

In the previous lectures, everything that a network should respect was added to its loss: the equation, the condition at the wall, and the measurements. A loss term is a request. Training makes its violation small but not zero, and how small depends on the weight of the term and on the course of the training (see Lecture 3 §5).

Some requirements can be met in another way. The network is embedded in a formula that satisfies the requirement for every value of the weights, before any training. Such a requirement is called a *built-in* or hard constraint, in contrast to a *penalty* in the loss, a soft constraint. This lecture treats three requirements of this kind for blood flow: the blood is at rest at the wall, no blood is lost between two cross-sections, and the prediction turns with the vessel when the vessel is turned.

**Running example.** The lecture uses the artery of this series, a straight vessel with the size of a carotid: radius $R=4$ mm, flow 6 mL/s, mean velocity 0.12 m/s, and viscosity 3.5 mPa·s. The flow is steady. New in this lecture is a narrowing of the artery, whose radius falls smoothly to 60%, or 2.4 mm, and then returns to 4 mm. The artery and its narrowing are made up, with round values, and they describe no patient or dataset. In a straight vessel the exact solution is known, and at the narrowing the exact flow through every cross-section is known. Real narrowings are harder. They are irregular, the flow may separate behind them, the wall moves, and its position is known only from an image.

One calculation, on the conservation of mass in §3, is made in a plane channel, the space between two parallel walls, because the construction is simplest there. The corresponding numbers for the round artery are given beside it. Two studies of trained networks from the literature, the second a preprint, are examined more closely: flow in a narrowed vessel by Sun et al. (§1, §7) and electrical activity of the heart by Tran et al. (§7). Results of other studies are given in the sections concerned.

**Outline.** §1 compares a penalty for the wall condition with a construction. §2 shows what the construction costs near corners. §3 asks whether a correct wall also conserves the flow, and introduces the stream function. §4 separates a law from an assumption at a branching vessel. §5 calculates the consequence of a wall that is built in at the wrong place. §6 treats vessels that are turned in space. §7 examines whether guarantees improve the results of trained networks, and §8 summarises when to build in, when to use a penalty, and when to do neither.

**To remember.** A built-in constraint holds for every network, trained or not. For the same reason, the fact that it holds is no evidence that the network has learned anything.

## 1. The wall condition

**In short.** Blood is at rest at a rigid wall. A penalty in the loss makes the velocity there small, and a construction makes it exactly zero by multiplying the output of the network by a factor that vanishes at the wall. In one published study of a narrowed vessel, by the authors of the method, networks with a penalty of fixed weight failed and networks with the built-in condition succeeded. In tests on other equations, a penalty with a well-chosen weight was a valid alternative.

The no-slip condition belongs to the statement of the problem. Without it the equation of the artery has many solutions, and Lecture 1 §5 showed ten networks that satisfied the equation almost perfectly and were wrong by 13% to 68% of the mean velocity. The question here is only how the condition is given to the network.

### Penalty and construction

With a penalty, the network output $u_\theta$ is the velocity itself, and the loss contains the mean square of its value at points on the wall, multiplied by the weight $\lambda_\mathrm{wall}$ (see Lecture 1 §2). With a construction, the output of the network is called $z_\theta$, and the velocity is defined as

$$
u_\theta(r) = \underbrace{\big(R^2 - r^2\big)}_{\text{wall factor}}\; z_\theta(r) .
$$

The *wall factor* is zero at $r=R$, so the velocity there is zero for every finite output $z_\theta$. No wall loss and no weight are needed. The equation loss is computed from $u_\theta$ as before, and automatic differentiation passes through the factor. The factor settles only the wall: for a slope of zero on the axis, which the residual also requires (see Lecture 1 §5), the network should receive $r^2$ instead of $r$.

A construction can also exclude the correct solution, and this has to be checked. Here it does not. The exact velocity is $\frac{G}{4\mu}(R^2-r^2)$, with the pressure gradient $G$ and the viscosity $\mu$, so the network only has to learn the constant $z_\theta = G/(4\mu)$. In general the velocity takes the form

$$
u_\theta = g + \varphi\, z_\theta ,
$$

where $\varphi$ is a function that vanishes on the boundary and is positive inside, and $g$ is any smooth function with the prescribed boundary values. Such a formula is called a trial function. At a rigid wall $g=0$. At an inlet with a given velocity profile, $g$ has to reproduce the profile, and if the wall moves, $g$ has to take the velocity of the wall. For an artery whose shape is known only from an image there is no formula for $\varphi$. One proposal is to train a small network in advance to represent it [Sun et al. 2019, Section 2.3 Boundary Condition Enforcement]. The condition is then satisfied only as accurately as this small network vanishes at the wall.

**Figure 1.** With the wall factor, the velocity is zero at the wall whatever the network returns. The thin line shows the output of an untrained network with random weights across the artery, scaled as a velocity. The thick line shows the same output multiplied by the wall factor. *Try:* switch between six sets of random weights. The thin line meets the walls at arbitrary values, and the thick one always at zero. Between the walls neither of them resembles the exact profile. *Simplified:* one velocity component in a straight vessel.

Figure 1 also shows the limit of the guarantee. An untrained network with the wall factor has a perfect wall and is wrong everywhere else.

**To remember.** Before building in a condition, write the known solution of a simple case in the chosen form. If this requires a network output that is infinite or discontinuous, the construction works against the training.

### What the weight of a penalty decides

If one velocity satisfies all terms of the loss, the weights only affect the course of the training. In practice the terms contradict each other, because measurements contain errors and the network is limited. The weight then decides how the contradiction is shared.

A simple case shows this. Suppose that all measured velocities are too high by 5% of the mean velocity, for example because of a constant error of the instrument. A constant added to the profile leaves the residual unchanged, so only the wall loss opposes it. (A wrong ultrasound angle is not an example, because it multiplies all velocities by one factor, so that the velocity at the wall stays zero.) With equal weights of data loss and wall loss, half of the offset, 2.5% of the mean velocity, remains at the wall. With a wall loss weighted 100 times as much, 0.05% remains. With a construction the velocity at the wall is zero, and the offset has to appear elsewhere, in the data loss or in an unknown constant.

> **Calculation.** Velocity left at the wall by two competing losses: All measurements are too high by δ, and only a constant c can be added to the profile; Minimum of λ_wall c² + λ_data (c − δ)²: c = δ λ_data ÷ (λ_data + λ_wall); δ = 5% of the mean velocity, equal weights: c = 2.5%; Wall loss with 100 times the weight: c = 5% ÷ 101 = 0.05%

A very large weight therefore approaches the construction. It also makes the training harder, because the loss changes much faster in some directions than in others (see Lecture 3 §1).

**To remember.** Report the velocity that remains at the wall together with the result, in per cent of the mean velocity. It is quickly computed, and it reveals a weight that was too small.

### Published comparisons

Sun et al. trained networks for the Navier–Stokes equations of steady, two-dimensional flow in idealised vessels, among them one with a smooth narrowing. The networks received no simulated or measured velocities, only the equations and the boundary conditions. For the narrowing, the wall condition was built in with a factor of the form $R(x)^2-y^2$ [Sun et al. 2019, Section 3.2 Blood Flow with Standardized Geometry]. The pressures at inlet and outlet were built in as well, as the authors describe for a straight tube [Sun et al. 2019, Section 3.1 Circular Pipe Flow]. For comparison, the authors trained the same case with penalties. The *boundary loss* then contains all boundary conditions, the pressures at inlet and outlet as well as the wall, and it received one of four fixed weights.

| Weight of the boundary loss | Boundary loss after training | Loss of the momentum equation along the vessel |
|----------------------------:|-----------------------------:|-----------------------------------------------:|
|                           1 |                      $1\times10^{-3}$ |                                        $1\times10^{-4}$ |
|                          10 |                      $2\times10^{-4}$ |                                        $3\times10^{-3}$ |
|                         100 |                      $7\times10^{-6}$ |                                        $8\times10^{-3}$ |
|                       1,000 |                      $1\times10^{-7}$ |                                        $1\times10^{-2}$ |

Two losses that compete, in the narrowed vessel of Sun et al. [Sun et al. 2019, Table 2]

With a rising weight the boundary values improve and the equation deteriorates. According to the authors, none of the four weights led to a physical flow pattern [Sun et al. 2019, Section 4.1 Pitfall on Using Soft Boundary Enforcement], whereas the network with the built-in wall agreed with the numerical solver. In a straight pipe, however, both methods gave excellent results [Sun et al. 2019, Section 4.1 Pitfall on Using Soft Boundary Enforcement], which the authors mention without showing numbers. The comparison has three limitations. The authors tested their own method, the weights were fixed during training, and the failure is shown in pictures, without an error for each weight.

Berrone et al. compared four ways to impose boundary values, on polygonal domains and with several equations that do not concern blood flow. They report that, on average, building the condition in led to more efficient and more accurate solvers [Berrone et al. 2023, Introduction]. The best method was the one described in the box of §2, and one of the authors had introduced it earlier. A variant with a different construction gave suboptimal results and could prevent convergence [Berrone et al. 2023, Conclusions]. The authors call the penalty a valid alternative whose weight is crucial [Berrone et al. 2023, Conclusions], and they kept this weight fixed [Berrone et al. 2023, Conclusions], although it can be adjusted during training. Methods that adjust it are described in Lecture 3 §5, and neither study compares them with a construction.

**To remember.** For a wall whose position is known, start with the construction, because it removes one weight that would have to be tuned. When a paper reports that a penalty failed, look for the weights that were tried and whether they were adjusted during training.

Conditions on the derivative, and neural operators

**Prescribed derivatives.** Some conditions prescribe the derivative perpendicular to the boundary, for example zero flux of a substance through the wall. This is a Neumann condition. It can be built in with a more elaborate trial function that also contains the derivative of $\varphi$ (Sukumar and Srivastava 2021). Sun et al. chose a mixture: conditions on the derivative entered the loss, and prescribed values were built in [Sun et al. 2019, Section 2.3 Boundary Condition Enforcement].

**Neural operators.** The wall factor can also be applied to the output of an operator, if the factor is computed for each new vessel. Saad et al. instead change the operator itself, so that it satisfies boundary conditions by its structure [Saad et al. 2022, Abstract].

**To remember.** A mixture is legitimate. Prescribed values are easy to build in, and conditions on derivatives can remain in the loss if their violation is reported.

## 2. The cost at corners

**In short.** A wall factor that measures the distance to the boundary has a sharp bend at every corner. Its second derivatives grow without limit towards the corner, and friction in the flow equation contains second derivatives. A few points near a corner can then dominate the loss. The usual remedy is to keep the points of the equation loss at a small distance from corners.

A straight wall causes no difficulty. The factor $R^2-r^2$ is smooth, and its second derivatives are constant. Difficulties arise where two parts of the boundary meet at an angle and both carry a built-in condition. In vessels this happens where the plane of the inlet meets the wall, and in simplified models at the sharp edge between two branches.

### Growth of the second derivative

Consider a right-angled corner, with $x$ and $y$ the distances from the two sides. The function

$$
\varphi = \frac{x\,y}{\sqrt{x^2+y^2}}
$$

is zero on both sides, and close to one side it is approximately the distance to that side. Sums of second derivatives such as the friction term contain the Laplacian of $\varphi$. On the diagonal, at the distance $d$ from the corner, it is $-1.5/d$. At 1, 0.1, and 0.01 mm its size is 1.5, 15, and 150 per millimetre. The exact solution has no such growth in general, so the network output $z_\theta$ would have to compensate for it precisely.

> **Calculation.** Second derivatives of the wall factor near a corner: φ = xy ÷ √(x² + y²), Laplacian −3xy ÷ (x² + y²)^1.5; On the diagonal, at the distance d from the corner: −1.5 ÷ d; d = 1, 0.1, and 0.01 mm: 1.5, 15, and 150 per mm

**Figure 2.** The second derivative of the wall factor grows without limit towards a corner. The first panel shows lines of equal value of the factor in a corner of 2 mm by 2 mm. The second shows the size of its Laplacian along the diagonal, with logarithmic axes. *Try:* move the point towards the corner. Each time the distance is halved, the Laplacian doubles. *Simplified:* one right-angled corner in two dimensions and one formula for the factor.

The formula is not the cause. Every function that behaves like a distance at both sides has a jump in its slope at the corner, and its second derivatives grow in proportion to $1/d$. The plain product $\varphi=xy$ avoids the growth, because its Laplacian is zero. Its value, however, is not a distance: at 0.1 mm from both sides it is ten times smaller than at 0.1 mm from one side and 1 mm from the other. The network output has to compensate for this, and it becomes large near the corner if the solution does not decrease equally fast. Sukumar and Srivastava look for factors that approximate the distance near each side, and note that the product does not have this property [Sukumar and Srivastava 2021, 3.2. R-equivalence operation].

These authors describe the problem for the Poisson equation, which contains the Laplacian, on the unit square. The Laplacians of their factors grow without limit at the corners [Sukumar and Srivastava 2021, 10.1. Laplacian of approximate distance fields], so that regions near the corners can contribute very much to the loss [Sukumar and Srivastava 2021, 10.1. Laplacian of approximate distance fields]. They place the points of the equation loss inside the domain and not very close to the corners [Sukumar and Srivastava 2021, 10.1. Laplacian of approximate distance fields]. In their test they leave out a strip of 0.01 of the side along every edge. For a vessel 8 mm wide this is 0.08 mm from each wall, and at least 0.11 mm from the corner itself. Losses based on the energy contain only first derivatives, which remain bounded, and are not affected [Sukumar and Srivastava 2021, 10.1. Laplacian of approximate distance fields] (see Lecture 1 §4 for this form).

> **Calculation.** Margin along the sides: 0.01 of the side of the unit square, applied to a side of 8 mm; 0.01 × 8 mm = 0.08 mm from each side; From the corner at least √2 × 0.08 = 0.11 mm

**To remember.** If the loss of a network with built-in conditions is dominated by a few points, look at their position first. A margin around the corners is a legitimate remedy, but the equation is then not tested there, and this has to be stated.

#### Sum of the loss near a corner (research level)

The growth $1/d$ also has a consequence for the mean over many random points. The equation loss contains the square, which grows as $1/d^2$, while the area of a thin ring at the distance $d$ shrinks in proportion to $d$. Let $\vartheta$ be the angle measured from one side, so that $x=d\cos\vartheta$ and $y=d\sin\vartheta$. The Laplacian is then $-3\sin 2\vartheta/(2d)$. The integral of the squared Laplacian between two distances is therefore proportional to the logarithm of their ratio:

$$
\int_0^{\pi/2}\!\!\int_{d_1}^{d_2} \Big(\frac{3\sin 2\vartheta}{2\,d}\Big)^2 d\;\mathrm d d\,\mathrm d\vartheta
= \frac{9\pi}{16}\,\ln\frac{d_2}{d_1} .
$$

Each additional factor of ten in the smallest distance adds the same amount, 4.1. The growth is slow, but it has no end: with more and more random points the mean does not approach a fixed value, and its fluctuations are large, because single points close to the corner contribute much. A comparison of losses between two runs with different numbers of points then has no clear meaning.

> **Calculation.** Integral of the squared Laplacian between two distances: Laplacian −1.5 sin 2θ ÷ d, squared 2.25 sin² 2θ ÷ d²; Over the quarter circle: 2.25 × π ÷ 4 = 1.77, times ln(outer ÷ inner distance); Each factor of ten in the inner distance adds 1.77 × 2.30 = 4.1

**To remember.** With a factor of this kind, compare runs only on the same fixed set of test points with a stated margin.

Distance functions built from pieces

A boundary of many straight or curved pieces requires one function $\varphi$ that vanishes on all of them. The theory of R-functions combines the factors $\varphi_i$ of the single pieces into one [Sukumar and Srivastava 2021, 3. R-functions and Approximate Distance Functions]. For two pieces the rule used above is

$$
\varphi = \Big(\frac{1}{\varphi_1^{2}} + \frac{1}{\varphi_2^{2}}\Big)^{-1/2} = \frac{\varphi_1\varphi_2}{\sqrt{\varphi_1^2+\varphi_2^2}},
$$

and it can be applied to any number of pieces. The exact distance to the boundary is less suitable, because it has a bend in the middle of the vessel, where two walls are equally far away. In a round vessel this is the axis.

Another possibility is a small network trained to approximate the distance [Berg and Nyström 2017, Section 3.2 Smooth distance function computation]. It is smooth, but it vanishes only approximately at the wall, and the condition is then no longer exact.

**To remember.** Prefer a smooth formula such as $R^2-r^2$ where the shape permits it, and avoid the exact distance.

## 3. Conservation of mass

**In short.** A field can satisfy the wall condition perfectly and still lose blood. In a channel narrowed to 60%, a field with a perfect wall, a parabolic profile, and an unchanged velocity on the centre line transports only 60% of the inflow through the narrowest place. A stream function prevents this by its structure, because it carries the same flow through every cross-section if its values at the walls are fixed. It guarantees neither the correct velocity profile nor the correct wall shear stress.

Blood is almost incompressible. In a rigid vessel the same volume therefore passes every cross-section per second, 6 mL in the artery. Locally, this means that the divergence of the velocity is zero (background module M5 §2). The wall condition of §1 says nothing about it.

### The flow at the narrowing

In this section the round artery is replaced by a plane channel with the same dimensions: the walls are at the distance $R(z)$ on both sides of the centre line, 4 mm at the inlet and 2.4 mm at the narrowest place, the *throat*. The height above the centre line is $y$, and $\bar y = y/R(z)$ is the relative height. The mean velocity at the inlet is 0.12 m/s, as in the artery.

A network with the wall factor could return the following field. At every position the profile is a parabola that is zero at the local wall, and the velocity on the centre line is the same as at the inlet. The wall condition holds exactly, and the arrows look plausible. At the throat, however, the mean velocity is unchanged and the channel is narrower, so only 60% of the inflow passes. The other 40% has disappeared. In the round artery the area shrinks with the square of the radius, and 64% would be lost.

> **Calculation.** Flow of a field that is only zero at the wall: Channel, throat at 60% of the half-width, same velocity in the middle, parabolic profile; Mean velocity unchanged, width × 0.6: flow × 0.60, a loss of 40%; Round tube: area × 0.6² = 0.36, a loss of 64%

This field is one of many that the wall factor permits. If the network returned a constant, the loss would be 78%. The equation loss for the conservation of mass would oppose both fields. It does so as a penalty, with the difficulties of §1.

> **Calculation.** The same with a constant network output: Wall factor R(z)² − y² times a constant: the velocity in the middle falls with 0.6² = 0.36; Flow in the channel × 0.36 × 0.6 = 0.22, a loss of 78%

**Figure 3.** A perfect wall does not conserve the flow, and a stream function does. The first panel shows the narrowed vessel with lines that divide the flow into equal parts, as given by the stream function. The second shows the flow through each cross-section, in per cent of the inflow, for the stream function and for the field with an unchanged velocity on the centre line. *Try:* change the radius of the throat. Switch from the channel to the round tube, where the loss is larger. *Simplified:* smooth, symmetric narrowing. The profiles are assumed to be parabolic, which is not a solution of the flow equation behind a real narrowing.

**To remember.** Compute the flow through several cross-sections of every predicted velocity field. The test requires neither a reference solution nor a derivative, and it detects an error that pictures of the velocity hide.

### The stream function

In two dimensions, conservation can be built in with a stream function $\psi(z,y)$. The network represents $\psi$, and the two velocity components are computed as its derivatives:

$$
u = \frac{\partial\psi}{\partial y}, \qquad v = -\frac{\partial\psi}{\partial z},
\qquad\text{so that}\qquad
\frac{\partial u}{\partial z}+\frac{\partial v}{\partial y} = \frac{\partial^2\psi}{\partial z\,\partial y}-\frac{\partial^2\psi}{\partial y\,\partial z} = 0 .
$$

The divergence is zero for every smooth function $\psi$, because the order of the two derivatives does not matter. The flow through a cross-section is the integral of $u$ over $y$, which is the difference between the values of $\psi$ at the two walls. If this difference is the same everywhere, so is the flow.

**A stream function for the narrowed channel.** Let $Q$ be the flow per unit depth of the channel. The function

$$
\psi_0 = \frac{Q}{4}\,\big(3\bar y - \bar y^3\big), \qquad \bar y = \frac{y}{R(z)},
$$

has the values $\pm Q/2$ at the walls, and therefore carries the flow $Q$ through every cross-section. The velocities are

$$
u = \frac{3Q}{4R(z)}\,\big(1-\bar y^2\big), \qquad v = u\,\bar y\,\frac{\mathrm dR}{\mathrm dz} .
$$

Both are zero at the walls. The mean velocity rises by a factor of 1.67 at the throat of the channel. In the round artery it would rise by a factor of 2.78, from 0.12 to 0.33 m/s.

> **Calculation.** Mean velocity at a throat of 60%: Channel: 1 ÷ 0.6 = 1.67; Round tube: 1 ÷ 0.6² = 2.78; Artery: 0.119 m/s × 2.78 = 0.33 m/s

The network now supplies a correction that must not disturb these properties. Its output is again called $z_\theta$, not to be confused with the position $z$:

$$
\psi_\theta = \psi_0 + \varphi^2 z_\theta, \qquad \varphi = R(z)^2 - y^2 .
$$

The factor is squared because the velocities are *derivatives* of $\psi$. With $\varphi$ alone, the flow would still be correct, but the derivative of $\varphi z_\theta$ perpendicular to the wall would not vanish, and the blood would slide along the wall. With $\varphi^2$, value and slope of the correction are both zero there. Every network in this form satisfies the wall condition and carries the correct flow.

**To remember.** Count the derivatives between the output of the network and the constrained quantity before choosing the power of the wall factor. With one derivative in between, value and slope both have to be fixed at the wall.

### What remains open

The two guarantees do not make the field correct. Let $U$ be the mean velocity, and take $z_\theta$ such that, in the straight part of the channel, the velocity becomes

$$
u = U\Big[\tfrac32\big(1-\bar y^2\big) + \tfrac38\big(1-\bar y^2\big)\big(1-5\bar y^2\big)\Big] .
$$

The flow is exactly correct, the velocity at the wall is exactly zero, and no volume is lost at any point. Nevertheless, the velocity in the middle is 25% too high, and the wall shear stress is zero instead of its correct value. An estimate of the wall shear stress from this field would be entirely wrong, although every built-in property is satisfied. Only the balance of forces excludes the field, and it is still imposed by the equation loss.

> **Calculation.** A second flow with the same stream function at the walls: Velocity in units of the mean: 1.5(1 − ȳ²) + a(1 − ȳ²)(1 − 5ȳ²), with a = 3/8; The added part is the derivative of ȳ(1 − ȳ²)², which is zero in the middle and at the wall, so the flow stays the same; Middle: 1.5 + 0.375 = 1.875 instead of 1.5, or 25% too high; Slope at the wall: −3 + 8a = 0, so the wall shear stress is zero; Root mean square of the added part: 24% of the mean velocity

The construction also has a cost. Friction contains second derivatives of the velocity, which are third derivatives of $\psi$. Rao et al. trained networks for the Navier–Stokes equations of the steady flow around a cylinder in a channel, with a stream function and the pressure as outputs. The relative error of the velocity was about 74%, and with the stresses as additional outputs it fell to 1.8% [Rao et al. 2020, Table 1] for the size, among nine, that was best with the additional outputs. Over all nine, the errors were 69% to 81% and 1.8% to 4.7%, always with the same fixed weight of the boundary loss. Both versions conserved mass exactly. The one without the additional outputs did not satisfy the no-slip condition at the channel walls [Rao et al. 2020, Section 3.1 Steady flow], which was only a penalty. Its training depended strongly on the weight of this penalty [Rao et al. 2020, Section 3.1 Steady flow], and larger weights, up to five times this one, lowered the final loss. The article gives no velocity error for them, so part of the difference may be due to the weight. The version with the additional outputs gave consistent results for different weights [Rao et al. 2020, Section 3.1 Steady flow]. The authors attribute the improvement to the lower order of the derivatives in the loss [Rao et al. 2020, Section 3.1 Steady flow]. They tested their own method on this example.

The narrowing itself raises the forces. For slow flow in a gently narrowing vessel, the pressure gradient at the throat would be 4.6 times as large as in the wide part in the channel, and 7.7 times in the round artery. The stream function $\psi_0$ does not contain these values. They follow from the balance of forces, and at the flow of our artery the inertia of the blood adds to them.

> **Calculation.** Slow, slowly narrowing flow at a throat of 60%: Channel: pressure gradient 1 ÷ 0.6³ = 4.63 times, wall shear stress 1 ÷ 0.6² = 2.78 times; Round tube: pressure gradient 1 ÷ 0.6⁴ = 7.72 times, wall shear stress 1 ÷ 0.6³ = 4.63 times

**To remember.** List what a construction leaves open before trusting its output. For a stream function this is the velocity profile, and with it the wall shear stress and the pressure.

#### Three dimensions (research level)

In three dimensions the stream function is replaced by a vector potential $\mathbf A$ with three components, and the velocity is its curl, $\mathbf u=\nabla\times\mathbf A$. The divergence of a curl is zero. Bisbal et al. used a velocity defined in this way, which satisfies the conservation of mass automatically [Bisbal et al. 2023 (ISMRM abstract), ¶5] to reduce the noise of blood velocities measured by magnetic resonance imaging. The abstract as we have it describes the method and the tests, among them a visual comparison on patient data with a narrowed aorta [Bisbal et al. 2023 (ISMRM abstract), ¶12], but the error values are missing in our copy.

The wall condition is transferred with the squared factor. If $\mathbf A = \mathbf A_0 + \varphi^2\mathbf w_\theta$, the correction to the velocity is

$$
\nabla\times(\varphi^2\mathbf w_\theta) = \varphi^2\,\nabla\times\mathbf w_\theta + 2\varphi\,\nabla\varphi\times\mathbf w_\theta ,
$$

and both terms vanish where $\varphi=0$. With $\varphi$ in place of $\varphi^2$, the term $\nabla\varphi\times\mathbf w_\theta$ would remain at the wall. It is parallel to the wall, because $\nabla\varphi$ is perpendicular to it, so the wall would be impermeable but the blood would slip. The remaining difficulty is $\mathbf A_0$, a potential that carries the prescribed flow and is at rest at the wall. For a real vessel there is no formula for it, and it has to be computed or approximated separately.

For a round vessel without rotation around the axis, one scalar function is sufficient. With $u=\frac1r\frac{\partial\psi}{\partial r}$ and $v=-\frac1r\frac{\partial\psi}{\partial z}$ for the velocities along the vessel and in the radial direction, the stream function of the parabola is $\psi_0=\frac{Q}{2\pi}(2s^2-s^4)$, where $s=r/R(z)$. Because of the division by $r$, the correction needs a further factor that vanishes on the axis: $\psi_\theta=\psi_0+r^2\varphi^2z_\theta$ with $\varphi=R(z)^2-r^2$. Without $r^2$, the stream function would take arbitrary values on the axis, so that the flow would change along the vessel and the velocities could grow without limit towards the axis. The network $z_\theta$ should also receive $r^2$ and not $r$. A part of $z_\theta$ that grows in proportion to $r$ would give the velocity along the vessel such a part as well, and thus a kink on the axis, where the profile should be smooth.

A field that is not free of divergence can also be corrected afterwards by a projection. The background module M5 §9 explains the Leray projection and why it does not by itself keep the blood at rest at the wall.

**To remember.** In three dimensions, the effort lies in the potential that carries the inflow and vanishes at the wall. Plan this part before choosing the network.

Conservation in space and time

If a density changes in time, for example the concentration of a contrast agent, conservation connects time and space: the density at a point can only change through the flux. Richter-Powell et al. observe that every solution of this law is a field without divergence [Richter-Powell et al. 2022, Abstract] if time is treated as one more coordinate. The field has the density as its component in the direction of time and the flux as its components in space. In a network constructed in this way, the total amount changes only by what flows through the boundary. The authors tested it on small fluid problems without walls at which the fluid is at rest and call them toy examples [Richter-Powell et al. 2022, Section 5 Neural approximations to PDE solutions].

**To remember.** A stream function conserves volume. For a transported substance, the density and its flux have to be constructed together.

## 4. Laws and assumptions at a branching

**In short.** At a branching, the flow of the parent vessel equals the sum of the flows of its daughters. This is a law and can be built in. How the flow divides is another matter. Rules that derive the shares from the radii, such as Murray’s law, are assumptions about how arteries grow, and the resulting share changes considerably with the assumed exponent.

A model of an arterial tree contains many branchings, and a network can be constrained at each of them. Two statements are often used together although they differ in kind.

### The balance of flows

A rigid branching stores no blood, so $Q_0 = Q_1 + Q_2$. The balance can be built in by letting the network supply only a share $w_\theta$ between 0 and 1:

$$
Q_1 = w_\theta\,Q_0, \qquad Q_2 = (1-w_\theta)\,Q_0 .
$$

If the network output is $a_\theta$, the function $w_\theta = 1/(1+e^{-a_\theta})$ keeps the share in this range. The sum is correct for every network. This form contains an additional assumption, however. A share between 0 and 1 excludes blood that flows backwards in one daughter while it flows forwards in the parent, which can occur during a heartbeat. A form without this restriction lets the network supply $Q_1$ itself and sets $Q_2=Q_0-Q_1$. If the wall is elastic, the branching stores a small volume, and the balance holds only on average over a beat.

**To remember.** Examine each convenient form for what it excludes besides the intended violation. Here the sum is a law, and the range of the share is an assumption.

### Murray’s rule for the shares

Murray’s law relates the radii at a branching: $R_0^3 = R_1^3 + R_2^3$. It follows if the flow in every vessel is proportional to the cube of its radius, that is, if the wall shear stress is the same everywhere (background module M5 §6). Under this assumption the radii determine the shares, $w = R_1^3/(R_1^3+R_2^3)$.

Measured radii support the exponent on average, whereas the reason for it is less certain. Painter et al. derive the law from a constant wall shear stress, for flow with a steady and a pulsating part, and conclude that it holds approximately in all arteries but the largest [Painter et al. 2006, Shear force and Murray's Law]. For the pulsating part, their argument needs two factors to be nearly equal, which they show up to a Womersley number of about 2.5 [Painter et al. 2006, Shear force and Murray's Law]. The artery of this series has a Womersley number of 6 (see the background section of Lecture 2), so for this artery the argument covers only the steady flow considered here. For the pulsating part, the range of radii that the authors cover is in our view smaller than they state (see the notes on the sources at the end). The authors cite measurements in mammals with an exponent close to 3 [Painter et al. 2006, Discussion] and argue against another model, with 2 instead of 3 as the exponent in larger arteries [Painter et al. 2006, Murray's principle of energy minimization]. Why the exponent is close to 3 is not settled according to the authors [Painter et al. 2006, Discussion]. A single vessel can deviate from any such rule, above all if it is diseased: behind a narrowed branch, the flow follows the resistance and not the healthy radius.

**The artery divides.** Suppose that the artery divides into daughters with radii of 3.5 and 2.5 mm, invented values like the others. The larger one receives 66%, 73%, or 79% of the flow for exponents of 2, 3, and 4. The smaller one receives 2.0, 1.6, or 1.2 mL/s, so its flow, and with it the wall shear stress at a given radius, differs by a factor of 1.6 between the extremes. The sum is 6 mL/s in all three cases.

> **Calculation.** Share of the larger daughter vessel, radii 3.5 and 2.5 mm: Exponent 2: 3.5² ÷ (3.5² + 2.5²) = 0.662, flow 4.0 mL/s, smaller vessel 2.0 mL/s; Exponent 3: 3.5³ ÷ (3.5³ + 2.5³) = 0.733, flow 4.4 mL/s, smaller vessel 1.6 mL/s; Exponent 4: 3.5⁴ ÷ (3.5⁴ + 2.5⁴) = 0.793, flow 4.8 mL/s, smaller vessel 1.2 mL/s; Smaller vessel, exponent 2 against 4: 2.03 ÷ 1.24 = 1.64

**Figure 4.** The balance of flows holds for every exponent, but the shares differ. The bars show how a flow of 6 mL/s divides between the two daughters for exponents of 2, 3, and 4. *Try:* make the smaller vessel narrower. The share of the larger one approaches 100% for all exponents, while the small flows still differ by large factors. *Simplified:* the shares follow from the radii alone. In a real tree they also depend on the resistance of all vessels downstream.

At very unequal branchings, radii are a poor test of the exponent. If one daughter is less than half as wide as the parent, the relations with exponents of 2, 3, and 4 give nearly the same radii [Painter et al. 2006, Shear force and Murray's Law]. The flow of the small vessel is nevertheless sensitive. With a daughter of 1.0 mm in place of 2.5 mm, it would be 0.45, 0.14, or 0.04 mL/s. At such branchings, radii that agree with Murray’s law are therefore weak evidence that the flows do.

> **Calculation.** Smaller vessel of 1.0 mm instead of 2.5 mm: Share of the larger vessel for exponents 2, 3, and 4: 0.925, 0.977, 0.993; Flow of the smaller vessel: 0.45, 0.14, and 0.04 mL/s

Networks for arterial trees have used the rule as part of their structure. Zhang et al. analysed coronary arteries in angiograms, and in their model Murray’s law is built in as a hard constraint [Zhang et al. 2024 (MICCAI), Section 1 Introduction]. Coronary disease narrows individual branches, so it is precisely the case in which the assumption should be tested.

**To remember.** Build in the balance, and treat the shares as unknowns with a preference. Murray’s rule can serve as the starting value or as a penalty that measurements can override. Used in this way it still helps where measurements are missing.

### What the outlets decide

The balance at a branching is one equation for two unknown flows. The second piece of information lies outside the model, because the flow also depends on the resistance of all vessels downstream. Guo et al. simulated an idealised, two-dimensional branching with two daughters of the same width [Guo et al. 2025, III . A . Generation of Flow Fields], one of them obstructed further downstream. The flow divides unequally, which is not visible in the shape of the region examined [Guo et al. 2025, III . A . Generation of Flow Fields].

A model of a branching artery therefore needs a condition at each outlet (background module M5 §4). It can be a measured share of the flow, with the last share following from the balance, or a resistance that links pressure and flow. A Windkessel model adds the elasticity of the vessels, and is the usual description of the arteries that were cut off [Kissas et al. 2019, Section 2.8 Windkessel model parameter identification as post processing].

The resistances can also be estimated from measurements inside the vessel. Garay et al., who tested their own method, left the parameters at all five outlets of a simulated aorta [Garay et al. 2023, Section 2.2 Physics-Informed Neural Networks (PINNs)] to the training, given simulated noisy velocities and a mean pressure. In steady flow, with the conservation of mass as a penalty, the resistances were at most about 3% too high. Only for pulsating flow did they build it in with a vector potential (§3). There, the Windkessel model of the authors has two resistances and an elasticity per outlet, and the larger of the two resistances at each outlet [Garay et al. 2023, Table 5] was 22 to 43% too high, averaged over five trainings. The search did not start from nothing: the authors drew the starting values between half and twice the true value [Garay et al. 2023, Section 2.2 Physics-Informed Neural Networks (PINNs)].

> **Calculation.** Estimated resistance divided by the reference value, five outlets, Garay et al: Steady flow, total resistance: 12.86 ÷ 12.74 = 1.01, 12.89 ÷ 12.74 = 1.01, 10.78 ÷ 10.75 = 1.00, 12.71 ÷ 12.30 = 1.03, 1.78 ÷ 1.74 = 1.02; Pulsating flow, resistance of the distant vessels: 15.76 ÷ 12.02 = 1.31, 16.75 ÷ 12.02 = 1.39, 14.51 ÷ 10.14 = 1.43, 14.46 ÷ 11.61 = 1.25, 2.02 ÷ 1.65 = 1.22

**To remember.** A condition at an outlet is a measurement, an estimate, or an assumption, never a law. If a wrong share of the flow is built in, the network reproduces its error exactly, and the balance of flows remains satisfied and does not show it.

## 5. A wrong wall

**In short.** A built-in condition is exact at the place where it was drawn. If the wall is drawn 0.1 mm too far inside an artery of 4 mm radius, a perfectly trained network returns the flow of a narrower artery with a residual of zero. Which quantity suffers most depends on what is given. With a given pressure gradient, the flow is about 10% and the wall shear stress 2.5% too low, and the velocity is too low by about 10% of the mean velocity. With a given flow, the pressure gradient is 11% and the wall shear stress 8% too high. At a narrowing the same 0.1 mm has a greater effect. Three studies from the literature show how much radii vary between segmentations of the same image.

The position of the wall is read from an image by segmentation, the marking of the pixels that belong to the vessel. Lecture 1 §5 trained networks with the wall drawn at 3.9 mm instead of 4 mm. There the condition was a penalty. Here it is built in, and for the straight artery the consequence can be calculated exactly.

### The error without measurements

With a construction, the wall factor is $R_\mathrm{d}^2 - r^2$, where $R_\mathrm{d}$ is the drawn radius. If the training succeeds perfectly, the network solves the equation in the drawn vessel. What goes wrong depends on which quantity is given.

**Drawn radius 3.9 mm.** If the pressure gradient and the viscosity are given, the velocity is too low by 9.9% of the mean velocity at every radius up to 3.9 mm, the flow is 9.6% too low, and the wall shear stress is 2.5% too low. If instead the flow is given, as with a stream function whose values at the walls are fixed, the mean velocity is 5% too high, the wall shear stress 8% too high, and the pressure gradient 11% too high. In both cases the residual is zero, the velocity at the drawn wall is zero, and the flow is the same in every cross-section.

> **Calculation.** Wall built in at 3.9 mm, pressure gradient and viscosity given: 3.9 ÷ 4.0 = 0.975; Velocity lower by 2 × (1 − 0.975²) = 0.099 times the mean velocity at every radius up to 3.9 mm; Flow × 0.975⁴ = 0.904, or 9.6% too low; Wall shear stress × 0.975, or 2.5% too low

> **Calculation.** Wall built in at 3.9 mm, flow given: Mean velocity 1 ÷ 0.975² = 1.052 times; Pressure gradient 1 ÷ 0.975⁴ = 1.107 times; Wall shear stress 1 ÷ 0.975³ = 1.079 times

**Figure 5.** A wall built in at the wrong place gives a smooth and wrong profile. The pale line is the exact velocity in the artery, and the thin line the velocity of a perfectly trained network whose wall was built in at the drawn radius. The figure opens with 3.6 mm, four times the deviation of the text, so that the difference can be seen. *Try:* move the drawn wall, and change whether the pressure gradient or the flow is given. For a wall drawn too far inside and a given flow, the velocity becomes too high in the middle instead of too low, but the residual is zero in every state. *Simplified:* a straight, round artery with steady flow, in which only the radius is wrong.

The absolute error of the image matters most where the vessel is narrow. At a throat of 2.4 mm the same 0.1 mm is 4% of the radius. In a gently narrowed vessel with a given flow, it would make the local pressure gradient 19% and the wall shear stress 14% too high. These are often the quantities for which the narrowing is studied.

> **Calculation.** The same 0.1 mm at a throat of 2.4 mm: 2.3 ÷ 2.4 = 0.958; Pressure gradient given: flow × 0.958⁴ = 0.843, or 16% too low; Flow given: pressure gradient × 1.19, wall shear stress × 1.14

The sign matters as well. With the wall drawn too far outside, at 4.1 mm, and a given pressure gradient, the flow is 10% too high, and the network predicts moving blood in a region that belongs to the wall.

> **Calculation.** Wall built in at 4.1 mm, pressure gradient given: 4.1 ÷ 4.0 = 1.025; Flow × 1.025⁴ = 1.104, or 10% too high

**To remember.** Convert the uncertainty of the wall into the uncertainty of the result before training. For a straight vessel this takes one line: a relative error of the radius is multiplied by about 3 for the wall shear stress and by about 4 for the pressure gradient if the flow is given.

### The error with measurements

Measured velocities can contradict the wrong wall. With a construction, they cannot change the velocity at the wall, whatever their number and precision. The remaining freedom lies in the constants. For the artery, take the parabola that is zero at 3.9 mm and fits the exact velocities best, with equal areas of the cross-section weighted equally. It has a ratio of pressure gradient and viscosity that is 7.8% too high and still deviates from the true velocity by 4.9% of the mean velocity.

> **Calculation.** Best parabola with its zero at 3.9 mm for the exact velocities: Least squares over the drawn cross-section, equal areas weighted equally, no noise; Curvature 1.078 times the true one, so the ratio of pressure gradient and viscosity is 7.8% too high; Remaining error, root mean square: 4.9% of the mean velocity; At 3.9 mm: true velocity 9.9% of the mean velocity, built-in value 0; On the axis: the fit is 4.9% of the mean velocity too high

The networks of Lecture 1 §5, trained with a penalty and noisy measurements, came close to these values: a ratio 7.5% to 10% too high and an error of 4.4% to 4.7%. In that run, the penalty was thus nearly as rigid as a construction, but not completely. The measurements moved the velocity at the drawn wall to 1.7% to 1.9% of the mean velocity, against 0.4% with the correct wall. This is a hint for a reader who is given the wall loss separately, and a construction removes it. What remains is a pattern in the differences between measurement and prediction. In our calculation without noise, the true velocity lies above the fit by 9.9% of the mean velocity at the drawn wall, and below it by 4.9% on the axis. With noise, single values hide the pattern, but a test for a trend across the radius can show it. For networks with a penalty and the same wrong wall, the test found the fault in nearly all sets of 40 withheld measurements with a noise of 5%, and in about half with 10% (see Lecture 1 §6). We expect a similar result for a built-in wall, because the remaining errors are similar, but have not trained such networks. The noise need not be known for this test, and a trend does not show which fault caused it. The size of the differences, in contrast, can be judged only if the noise is known from elsewhere.

Two remedies are possible. The radius can become an unknown of the inverse problem, with the wall factor depending on it, if there are measurements close to the wall. Alternatively, the training can be repeated with several plausible radii. How the uncertain radius is converted into an interval for the result is the subject of Lecture 5 §4.

**To remember.** With a built-in wall, plot the differences between measurement and prediction against the distance from the wall. A trend near the wall is a reason to examine the drawn radius, and also the measurements close to the wall, which can have a systematic error of their own. If no trend is visible, the wall can still be wrong, above all if the noise is large.

### The size of segmentation errors

The value of 0.1 mm is our assumption. Three studies from the literature, one of them a preprint, indicate which variation has to be expected. None of them measured the error against a known true wall in a patient, and all of them calculated its effect with numerical solvers and not with networks.

- **Repeated segmentation of one mouse lung.** Colebank et al. segmented one image 25 times with different settings [Colebank et al. 2019, 2.2. Image analysis, ‘2.2.1. Image segmentation’], a scan of an excised lung. Among 32 vessels, the standard deviation of the radius reached at most 21% of its mean [Colebank et al. 2019, 3.2. Inverse uncertainty quantification], and the relative variation was larger in smaller vessels [Colebank et al. 2019, 3.2. Inverse uncertainty quantification]. For pressure and flow, the variation of the connections between vessels mattered more than that of radius and length [Colebank et al. 2019, Abstract].
- **Two human images.** Bartolo et al. segmented one scan of pulmonary arteries five times and one of the aorta of a patient with a congenital heart defect ten times. They calculated the flow with a one-dimensional model. They found that the radius had the largest influence, compared with the position of the branchings and the segmentation [Bartolo et al. 2023, INTRODUCTION]. This does not contradict the first study, because the influence of radius and branchings was calculated within one representative network [Bartolo et al. 2023, Simula�ons], and therefore, as we read it, with unchanged connections. Between the five segmentations of the lung arteries, the number of vessels differed, and the calculated systolic pressure with it, by more than 15 mmHg [Bartolo et al. 2023, RESULTS]. After the authors had cut all five to the same number of vessels, about 5 mmHg remained [Bartolo et al. 2023, RESULTS]. When they varied the radius of the left common carotid around 3.6 mm, the calculated systolic pressure covered a range of 70 mmHg [Bartolo et al. 2023, DISCUSSION]. The width of the variation is not stated clearly enough to convert this into a sensitivity.
- **One aorta with random local changes.** Bošnjak et al. moved the wall of one aorta by random local displacements with a mean size of 0.25, 0.5, and 1.0 mm, in about 300,000 simulations [Bošnjak et al. 2024, Abstract]. Mean values did not change. The variation in late systole was below 2% for the flow rates and about 10% for the wall shear stress [Bošnjak et al. 2024, Section 5 Conclusion and future work], averaged over regions of the wall. In diastole, when the values are close to zero, the relative variation reached 25% [Bošnjak et al. 2024, Section 5 Conclusion and future work]. At single points the differences might be much larger [Bošnjak et al. 2024, Section 5 Conclusion and future work]. The authors conclude that displacements up to 1.0 mm are acceptable for engineering accuracy in flow and pressure [Bošnjak et al. 2024, Section 5 Conclusion and future work] and, during systole, also in the averaged wall shear stress [Bošnjak et al. 2024, Section 5 Conclusion and future work]. They add that even 0.25 mm may be too much for stricter aims [Bošnjak et al. 2024, Section 5 Conclusion and future work].

The third result does not contradict our calculation. Displacements that point inwards at one place and outwards at another partly cancel, while a wall that is drawn too far inside everywhere does not. In addition, the vessel is wide. A healthy aorta has a radius of about 15 mm [Bošnjak et al. 2024, Section 2.1 The boundary as a random field], so that 0.5 mm is 3% of it, but 12.5% of the radius of our artery.

> **Calculation.** Size of a perturbation relative to the radius: 0.25 and 0.5 mm in an aorta of 15 mm: 1.7% and 3.3%; The same in a carotid of 4 mm: 6% and 12.5%

**To remember.** Ask of every statement about segmentation errors whether it concerns random local deviations or a systematic shift, and in how wide a vessel. Random deviations partly cancel in quantities that are averaged over the vessel, but not at a single point. A systematic shift acts with the full power of the radius.

## 6. Symmetry

**In short.** If a vessel is turned in space, its flow turns with it, and nothing else changes. An ordinary network does not know this. It can fail on an orientation that was absent from its training. The property can be built into the layers, or the vessel can be brought into a standard position before the network is applied. Both rest on the assumption that the complete problem has the symmetry, including its boundary conditions.

For a network that represents one solution in one vessel, orientation is irrelevant. It matters for networks that are applied to many vessels, such as the operators of Lecture 2.

### A turned vessel

Let the artery be turned by an angle $\vartheta$, and let the flow at the inlet turn with it. The exact velocity at the corresponding point has the same size and is turned by the same angle. This relation between input and output is called equivariance: turning first and predicting then gives the same as predicting first and turning then. Pressure is a number without a direction. It keeps its value, which is called invariance.

Suppose that a model was trained only on vessels in one orientation and always predicts the direction it has learned. Even if the speed is exactly correct at each point, the velocity vector of a vessel turned by 10° is wrong by 17% of its size, and by 52% at 30°.

> **Calculation.** Error of a velocity with the right size and the wrong direction: Turned by the angle ϑ: 2 sin(ϑ ÷ 2) times the velocity; 5°: 9%; 10°: 17%; 30°: 52%

**Figure 6.** A model that has learned one direction fails when the vessel is turned. Broad arrows show the exact velocity, and thin arrows the prediction. *Try:* turn the vessel, and then let the model take its frame from the vessel. The error disappears for all angles. *Simplified:* the model knows the exact speed. A trained network could also predict a wrong speed, or could have learned other orientations from its training cases.

Published tests with trained networks show that the effect is real and depends on the problem. Helwig et al. used simulated two-dimensional flows on a square, solutions of the Navier–Stokes equations, and turned the test cases by 90° [Helwig et al. 2023, Section 4.2 Experimental Settings]. The authors developed the network with symmetric layers that is in the last row.

| Network                              | Test cases as in training, step by step | The same, turned by 90° | Test cases as in training, all times at once | The same, turned by 90° |
|:-------------------------------------|----------------------------------------:|------------------------:|---------------------------------------------:|------------------------:|
| Fourier neural operator              |                                    4.2% |                    9.9% |                                        26.0% |                   26.8% |
| The same, trained with turned copies |                                    4.8% |                    4.7% |                                        15.8% |                   15.9% |
| With symmetric layers                |                                    2.2% |                    2.2% |                                        10.7% |                   10.7% |

Relative error on 100 simulated test flows whose problem is unchanged by a turn of 90°. Mean of three runs, two versions of each network, from Helwig et al. [Helwig et al. 2023, Table 3]

The ordinary network predicting step by step more than doubled its error. The version predicting all times at once hardly changed when the cases were turned, but its error was large from the start.

Equal errors do not yet prove the symmetry, because two predictions can be wrong by the same amount in different ways. A direct measure compares the network $N$ with itself, for an input $x$ and a turn $T$:

$$
\frac{\lVert N(Tx) - T N(x)\rVert}{\lVert N(x)\rVert} .
$$

It is zero for exact symmetry, also where the prediction is wrong.

**To remember.** Test a model for many vessels with turned copies of its test cases. The correct answer is known without a new simulation, because it is the old one, turned.

### Three ways to obtain the symmetry

**Turned copies in the training.** Each training case is presented in several orientations. This requires no change of the network, and the symmetry is learned approximately. In the table above, the errors for turned and unturned cases became equal. The error itself rose from 4.2% to 4.8% in the first version of the network and fell from 26.0% to 15.8% in the second.

**Symmetric layers.** The layers are constructed such that turning the input turns the output, for every value of the weights. In the table, such a network had the lowest error in both versions. In another test of the same study, on the flow of shallow water without this symmetry and with all times at once, it came second to the ordinary operator [Helwig et al. 2023, Section 4.3 Results and Analysis, ‘4.3.2 Shallow Water equations’]. That test is weak evidence on symmetry, however, because all networks had errors above 40% [Helwig et al. 2023, Section 4.3 Results and Analysis, ‘4.3.2 Shallow Water equations’]. The guarantee covers the turns for which the layers were built, here multiples of 90°.

**A frame taken from the vessel.** The vessel is turned into a standard position, the network is applied, and the result is turned back. This is canonicalisation. It works with any network and any angle, but it requires a rule that determines the position from the shape. Gueyffier studied slow two-dimensional flow around closed shapes. He measured how far the predicted flow violates the wall condition, on shapes that were not in the training [Gueyffier 2026, Section 2 Experimental summary and metrics], relative to the size of the flow that has to be corrected there. For ellipses in one orientation this violation was $5.4\times10^{-7}$, and with free orientation $3.1\times10^{-1}$ [Gueyffier 2026, Section 7 Invariance, not capacity, governs cross-shape generalization, ‘Ablation isolate…]. In the test of the remedy, a standard position together with a fixed starting point on the outline reduced it from $3.6\times10^{-1}$ to $3.9\times10^{-5}$ [Gueyffier 2026, Section 7 Invariance, not capacity, governs cross-shape generalization, ‘Canonicalization…]. The work is a preprint by one author on his own method.

The rule fails for shapes without a preferred direction. In the same study, the direction found for a circle was practically random [Gueyffier 2026, Section 7 Invariance, not capacity, governs cross-shape generalization, ‘Robustness of th…]. A vessel has a clear axis, but the axis alone does not distinguish inlet from outlet. If the two are exchanged, the predicted flow runs backwards. The rule therefore has to use the inlet.

**To remember.** For single vessels, a frame along the centre line from the inlet to the outlet is the simplest solution. In three dimensions, the turn around this line has to be fixed as well, for example by the plane of a bend. Test the rule on inputs that are nearly symmetric, and on small changes of the segmentation, because the frame can jump there.

### When the symmetry is absent

A symmetry belongs to the complete problem. The flow equations have no preferred direction, but the conditions can introduce one. If the vessel is turned while the velocity at the inlet is still prescribed in the old direction, the problem is a different one. The same holds for a scanner whose resolution differs between directions, because the measurements then depend on the orientation of the vessel.

Gravity is less important than it seems. In a rigid vessel filled with blood of constant density, it changes the pressure by the weight of the column of blood. The velocity remains the same if the flow is prescribed, or if the pressures prescribed at the two ends contain this weight. If a horizontal and an upright vessel are given the same pressures at their ends, their flows differ, because gravity then drives or brakes the blood. In an elastic vessel the pressure also changes the radius, and the symmetry is lost.

A broken symmetry can be treated by giving the direction to the network as an additional input, for example the direction of gravity. If vessel and direction are turned together, the solution turns with them, and the symmetric layers remain valid.

**To remember.** Before building in a symmetry, list everything with a direction: inlet, outlet, gravity, and scanner. Each item either has to turn with the vessel or has to become an input.

## 7. Plausible against accurate

**In short.** Built-in constraints often improve accuracy, but not always, and accuracy does not show whether a physical law is respected. In one ablation on the electrical activity of the heart, described in a preprint, removing the constraints raised the voltage error by only about a tenth, while the net charge, which should be near zero, rose from about 8% to more than 40% of all charge added and removed, signs ignored. In another study, networks with a built-in wall that learned from the equations alone were less accurate than the same networks trained on simulated flows.

Two properties have to be distinguished. A result is *accurate* if it is close to a reference, and it is *plausible* in the sense of this lecture if it satisfies a physical law. §3 gave a field that is plausible and not accurate. This section adds the opposite case.

### Accuracy with a violated law

Tran et al. developed PhysCARD, a network that simulates the electrical activity of the heart on a mesh, step by step (Tran et al. 2026). Each step first computes the reaction of the single cells and then the exchange of charge between neighbouring points. The exchange is constrained by construction: what leaves one point arrives at the other, charge flows only from higher to lower voltage, and none enters scar tissue. The authors state that these properties hold independently of the learned parameters [Tran et al. 2026, Section 3.3 Physics-Encoded Conductance Diffusion]. All data are simulated, with the monodomain equation for the spread of the voltage and a simple model of the cells, in the hearts of 37 patients after an infarction [Tran et al. 2026, Section 4.1 Dataset Construction and Simulation] from one hospital, and the work is a preprint.

The authors replaced the constrained exchange by two freer versions and trained again.

| Version                           | Error of the voltage, mV | Net charge |
|:----------------------------------|-------------------------:|-----------:|
| With constraints                  |                     4.97 |      −7.5% |
| Free function for each connection |                     5.46 |      47.6% |
| Constraints removed               |                     5.60 |      42.5% |

Voltage errors [Tran et al. 2026, Section 4.5 Ablation Study] and charge balance [Tran et al. 2026, Section 4.5 Ablation Study] in the ablation of Tran et al. The voltage errors come from complete simulations, and the charge from single steps of the exchange.

The voltage error rose by 10% and 13%. The exchange, which should only redistribute the charge, was far from balanced in both freer versions. The table uses the authors’ measure, the difference between added and removed charge divided by their sum [Tran et al. 2026, Table 4]. For a single step, a value of 50% would mean that three times as much charge is added as removed. The published percentages summarise many states. If they are averages over these states, they cannot be converted into such a ratio. The authors suggest compensation as the explanation: free versions may reach a competitive accuracy by adding artificial charge that offsets errors elsewhere in the model [Tran et al. 2026, Section 4.5 Ablation Study]. A model of this kind may fail in a new situation in which the errors no longer cancel. The ablation does not test this.

> **Calculation.** Change of the voltage error in the ablation: 4.97 to 5.46 mV: 10% higher; 4.97 to 5.60 mV: 13% higher

> **Calculation.** Added and removed charge for a net charge of 50%: Net charge = (added − removed) ÷ (added + removed); 0.5: added ÷ removed = 1.5 ÷ 0.5 = 3

The value of −7.5% is not zero although the exchange is balanced exactly between each pair of points. It decreased from −11.8% to −1.9% on finer meshes [Tran et al. 2026, Section 4.5 Ablation Study]. The balance that is built in belongs to the points of the mesh, and the evaluated one weights each point by its volume. The two can differ whenever neighbouring points have different volumes. In this study the difference was smaller on finer meshes.

> **Calculation.** Two neighbouring points with unequal volumes, an example of ours: Volumes 1 and 2, changes of the voltage by the exchange +1 and −1 mV; Sum over the points: 1 − 1 = 0, so the exchange is balanced; Sum weighted by volume: 1 × 1 − 2 × 1 = −1, so charge seems to be lost

**Figure 7.** Without the constraints the voltage error rises by about a tenth, but the balance of charge becomes far worse. Each row is one version of the network in the ablation of Tran et al. The first group of bars shows the voltage error, and the second the net charge weighted by volume, which would be 0% for a perfect balance. With the constraints it is −7.5% and not zero, because they balance the exchange between points and not between volumes. *Simplified:* only two of the measures in the study are shown, for the three versions that differ in the exchange of charge.

**To remember.** Measure the constrained quantity separately from the error, in the versions with and without the constraint, and with the definition that the application requires.

### Six methods compared

The same study compares PhysCARD with five other networks: PI-GNN, an earlier version from the same group, MeshGraphNet, PhyMPGN, GINO, and AGATA. The authors adapted or reimplemented several of them, and each followed its own training protocol [Tran et al. 2026, Section 4.4 Comparison Study]. The errors are those of the authors.

| Method         | Error after one step, mV | Error over the complete simulation, mV |
|:---------------|-------------------------:|---------------------------------------:|
| PhysCARD       |             0.34 to 0.58 |                                   4.52 |
| PI-GNN         |             0.34 to 0.58 |                                   16.1 |
| PhyMPGN        |             0.34 to 0.58 |                                   17.6 |
| MeshGraphNet   |             0.34 to 0.58 |                                   23.3 |
| GINO and AGATA |             2.26 to 5.55 |                          at least 39.2 |

Voltage errors on test cases from the comparison of Tran et al. [Tran et al. 2026, Section 4.4 Comparison Study] For the error after one step, their text gives only the ranges. The value for PhysCARD differs from the one in the ablation. This comparison covers 20 test simulations on the two mesh sizes used in training, and the ablation also five on a finer mesh. On that mesh, several of the other methods became unstable or did not recover [Tran et al. 2026, Section 4.4 Comparison Study].

Four methods are nearly equal after one step and differ by up to a factor of five after many. In a rollout, each prediction is the input of the next, and small violations accumulate. The ablation names candidates for the cause. Without the exact resting state, the error in the late phase of the beat rose from 16.4 to 39.8 mV [Tran et al. 2026, Section 4.5 Ablation Study]. This constraint improved accuracy strongly in this phase, while removing those on the exchange of charge raised the error over the complete simulation by about a tenth.

PhysCARD was not better in every respect. For the time at which each point is activated, PhyMPGN reached an error of 1.38 ms against 1.23 ms, which is no significant difference [Tran et al. 2026, Section 4.4 Comparison Study]. It was considerably worse for the time of recovery. The cost of trained models is the subject of Lecture 6.

**To remember.** Judge a model that advances step by step by its complete simulation, and ask which single constraint produced the gain. Within one network, one constraint can matter much and another little.

### Built-in wall, two sources of information

The study by Sun et al. allows another comparison (§1). The authors trained the same networks once with the equations alone and once with flows simulated by a solver, with only the loss exchanged [Sun et al. 2019, Section 4.3 Physics-Constrained Data-Free Learning vs. Traditional Data-Driven Learning]. The task was the flow in the narrowed vessel for a range of viscosities.

| Viscosities used for training | Error, equations | Error, simulated data | Training, equations | Training, simulated data | Simulations |
|------------------------------:|-----------------:|----------------------:|--------------------:|-------------------------:|------------:|
|                            10 |         $4.13\times10^{-4}$ |              $1.49\times10^{-5}$ |             7,598 s |                  6,900 s |       400 s |
|                            20 |         $8.18\times10^{-5}$ |              $6.83\times10^{-6}$ |            12,977 s |                 11,967 s |       800 s |
|                            30 |         $6.02\times10^{-5}$ |              $2.43\times10^{-6}$ |            25,988 s |                 19,982 s |     1,200 s |
|                            40 |         $3.29\times10^{-5}$ |              $1.33\times10^{-6}$ |            28,543 s |                 22,497 s |     1,600 s |
|                            50 |         $7.27\times10^{-5}$ |              $2.64\times10^{-6}$ |            31,996 s |                 30,893 s |     2,000 s |

Test error of the velocity along the vessel, with the training time on a GPU (NVIDIA GTX 1080 Ti) and the time for the simulations on a CPU (OpenFOAM, a finite volume solver, 40 s for each flow on a mesh of 10,000 cells). The reference of the test comes from the same solver. All values are from Sun et al. [Sun et al. 2019, Table 3]

The networks trained on simulated flows had errors 12 to 28 times smaller. The authors call them slightly more accurate [Sun et al. 2019, Section 4.3 Physics-Constrained Data-Free Learning vs. Traditional Data-Driven Learning], probably because all errors are small in absolute terms. Training took almost equally long, 8.9 and 8.6 hours for 50 viscosities, and the simulations added about half an hour. For the other four numbers of viscosities, training with the equations took 8% to 30% longer than training with simulated data, and still 2% to 23% longer if the time of the simulations is added and a second on the CPU counts as much as one on the GPU. In this two-dimensional example the equations therefore saved time only in one of five cases, and there about 3%. The authors expect the balance to change for three-dimensional flows, whose simulation is expensive.

> **Calculation.** Error with equations divided by error with simulated data: 10 values of the viscosity: 4.13 × 10⁻⁴ ÷ 1.49 × 10⁻⁵ = 28; 20: 8.18 × 10⁻⁵ ÷ 6.83 × 10⁻⁶ = 12; 50: 7.27 × 10⁻⁵ ÷ 2.64 × 10⁻⁶ = 28

> **Calculation.** Training times in hours, 50 values of the viscosity: Equations: 31,996 s ÷ 3,600 = 8.9 h; Simulated data: 30,893 s ÷ 3,600 = 8.6 h, and 2,000 s = 0.6 h for the simulations on a CPU

> **Calculation.** Training with equations divided by training with simulated data, for 10, 20, 30, 40, and 50 viscosities: Training only: 1.10, 1.08, 1.30, 1.27, 1.04; Time of the simulations added to the second (GPU and CPU seconds counted alike): 1.04, 1.02, 1.23, 1.18, 0.97

In this study, a correct wall and the equations were thus sufficient for a small error without any simulated flow, but simulated flows gave a smaller one at a similar cost.

**To remember.** Compare a constrained network with an unconstrained one that has received the same information, and also with one trained on simulated cases at the same total cost. Only the first comparison shows the effect of the constraint.

Hamiltonian networks: a conserved energy, and friction

A mechanical system without friction conserves its energy. Its state consists of momenta $p$ and positions $q$, and a function $\mathcal H(p,q)$, the Hamiltonian, determines the motion:

$$
\frac{\mathrm d p}{\mathrm d t} = -\frac{\partial\mathcal H}{\partial q}, \qquad \frac{\mathrm d q}{\mathrm d t} = \frac{\partial\mathcal H}{\partial p} .
$$

Along this motion $\mathcal H$ does not change. Greydanus et al. let a network learn $\mathcal H$ instead of the motion [Greydanus et al. 2019, Section 2 Theory] and obtain the motion from its derivatives. The learned quantity is then conserved for every network, apart from the error of the time steps.

The authors tested their method first on three tasks. There, the networks had about the same loss as ordinary ones and conserved the energy much better [Greydanus et al. 2019, Section 3.2 Results]. The third task used measurements of a real pendulum with a small amount of friction [Greydanus et al. 2019, Section 3 Learning a Hamiltonian from Data]. Its energy decreases, and the network kept it roughly constant all the same [Greydanus et al. 2019, Section 3.2 Results]. The authors call this a fundamental limitation [Greydanus et al. 2019, Section 3.2 Results].

In the steady flow of our artery, friction turns the whole work of the pressure into heat. A network that conserves mechanical energy would exclude the correct flow.

**To remember.** Check that the law applies to the system before building it in. A wrong law, once built in, cannot be corrected by data.

## 8. Choice of a constraint

**In short.** Build in what is certain and can be written as a simple formula. Use a penalty or a prior distribution for what is only assumed, so that measurements can contradict it. Do neither if the statement is doubtful and can be tested with the data. In all cases, report the violation of the laws that were not built in.

Three questions decide between the options. Is the statement a law under the conditions of the problem, or an assumption? Are the quantities in it known, such as the position of the wall? Does the construction leave the correct solution reachable and the training feasible?

| Requirement                                                        | Status                              | Recommendation                                                                       | What to watch                                |
|:-------------------------------------------------------------------|:------------------------------------|:-------------------------------------------------------------------------------------|:---------------------------------------------|
| Blood at rest at a rigid wall, position well known                 | law                                 | build in                                                                             | corners (§2)                                 |
| The same, position uncertain                                       | law with an uncertain input         | build in with the radius as an unknown, or repeat with several radii                 | trend near the wall (§5)                     |
| Conservation of volume, two-dimensional or symmetric about an axis | law                                 | stream function                                                                      | third derivatives, profile remains open (§3) |
| Conservation of volume in a real three-dimensional vessel          | law                                 | penalty first, vector potential if the flow through the cross-sections remains wrong | potential for the inflow (§3)                |
| Sum of the flows at a branching                                    | law                                 | build in                                                                             | no exclusion of reverse flow (§4)            |
| Shares of the daughters after Murray                               | assumption                          | penalty or prior                                                                     | diseased and large vessels (§4)              |
| Turned vessel, network for many vessels                            | law, if all conditions turn as well | frame from inlet to outlet, or symmetric layers                                      | nearly symmetric shapes (§6)                 |
| Conservation of mechanical energy                                  | wrong for viscous flow              | neither                                                                              | §7, box                                      |

Our recommendations from the arguments of this lecture. They have not been compared in one study.

A penalty has an advantage that this lecture has met twice. It can be violated, and the violation carries information. A wall loss that stays high may point to a wrong wall, and a branching that resists Murray’s rule may point to a narrowed vessel. This information is available only if the violation is looked at.

For an unknown share or radius, the most complete form is a prior distribution, which states a preferred value and how far the true value may lie from it. Lecture 5 §4 calculates with such a distribution for the radius.

**The narrowed artery.** For a single narrowed artery with a well-known, round wall, we would use the axially symmetric stream function of §3 (Research part), the squared wall factor together with the factor $r^2$ that the axis requires, and the measured flow. The equation loss then has the task of finding the profile and the pressure. If the radius of the throat were uncertain by 0.1 mm, we would repeat the calculation with several radii before refining the network, because this uncertainty changes the wall shear stress by about 14% according to our estimate for a gentle narrowing (§5).

**To remember.** State for each requirement whether it was built in, penalised, or ignored, and give the remaining violation for the last two groups. A reader can then see which part of the plausibility was learned.

## 9. Summary

**In short.** A construction guarantees one property for every network and says nothing about the others. In our example of a channel narrowed to 60%, a field with a correct wall loses 40% of the flow. A correct flow can have the wrong wall shear stress, and a small error can hide a violated law. A wrong wall or a wrong assumption is guaranteed just as firmly as a correct one.

- **Wall.** The wall factor replaces a loss term and its weight. A penalty with a well-chosen weight remains a valid alternative.
- **Corners.** The second derivatives of a wall factor that measures distance grow in proportion to one divided by the distance from the corner. A margin without points is the usual remedy.
- **Mass.** A stream function with fixed values at the walls carries the same flow through every cross-section. The profile, the wall shear stress, and the pressure remain to be learned.
- **Branching.** The sum of the flows is a law. The shares that follow from the radii are an assumption, and the flow of a small branch depends strongly on it.
- **Wrong wall.** A radius 2.5% too small changes the pressure gradient by 11% if the flow is given, and the residual does not show it. The effect grows in narrow vessels.
- **Symmetry.** A network for many vessels has to predict the same flow for a turned vessel. Layers or a frame taken from the vessel can ensure this if inlet and outlet turn as well.
- **Evidence.** Constraints improved accuracy in most of the comparisons cited here, in which the authors mostly tested their own method. Whether the law is respected has to be measured in addition.
- **Choice.** Laws with known inputs are built in, and assumptions enter as a penalty or a prior distribution.

## 10. Open questions

- **Does built-in conservation help with measurements from patients?** In the papers read for this lecture, up to December 2026, we found no study that tests this for a network predicting the flow in a vessel. The tests with a measured error used simulations or idealised shapes. The abstract by Bisbal et al. (§3) also examines patient data, but only by eye.
- **Is a construction better than an adjusted penalty?** The comparisons of §1 kept the weight of the penalty fixed. A comparison with the adjusted weights of Lecture 3 §5, for the same vessel and the same cost, would answer the question.
- **How does a stream function compare with a penalty for the divergence in a vessel?** We found no comparison with numbers for blood flow in the papers read. Garay et al. (§4) report for the pulsating flow in their simulated aorta that the vector potential improved the estimates and made the computation four times as long [Garay et al. 2023, Section 4 Discussion], on the same type of GPU (NVIDIA RTX A6000), but give no results without it. The published example of §3 varies the derivatives and not the constraint.
- **How should a condition at an outlet enter a network?** Each outlet needs a measurement or an assumption about the vessels downstream (§4). In the papers read for this lecture, we found no comparison of a built-in condition, a penalty, and an unknown resistance that is estimated as by Garay et al.
- **How can a wrong wall be detected if it is built in?** A trend in the differences across the radius is a possible sign (§5). It was tested for networks with a penalty, one artery, and one wrong wall (see Lecture 1 §6). Tests with a built-in wall, with an irregular vessel, and with real measurements are missing here, and a trend does not distinguish a wrong wall from an error of the instrument.

## 11. Check yourself

**One question.** A network returns zero velocity at the wall by its construction. Does its flow conserve mass?

Answer

Not necessarily. The construction determines the velocity at the wall only. The flow through the cross-section can still change along the vessel, and conservation of mass needs its own constraint or its own check.

**Explain**

1.  A network with a wall factor has just been created and not yet trained. Which property of the blood flow does it satisfy, and why does this say nothing about its quality?
2.  Why does a velocity field with a perfect wall condition not necessarily conserve mass?
3.  Why is the wall factor squared in the stream function, but not in the velocity?
4.  At the depth Research: in three dimensions a correction $\varphi\mathbf w_\theta$ is added to the vector potential, with $\varphi$ not squared. What does the velocity do at the wall, and which property survives?

**Estimate**

5.  A plane channel narrows to 50% of its half-width. A field has a parabolic profile at each position, is zero at the wall, and keeps the velocity on the centre line. Which part of the inflow is missing at the throat? Which part would be missing in a round tube?
6.  The radius of a vessel is drawn as 1.9 mm, and it is 2.0 mm. The flow is known from another measurement. By how much are the pressure gradient and the wall shear stress wrong?
7.  The radius of another vessel is drawn as 2.1 mm, and it is 2.0 mm. Now the pressure gradient and the viscosity are given. By how much are the flow and the wall shear stress wrong?
8.  At the depth Research: a wall factor behaves like the distance to both sides of a corner. The smallest distance of a point from the corner is reduced from 0.1 to 0.001 mm. By how much does the integral of the squared Laplacian grow, if it was calculated from 1 mm inwards?

**Diagnose**

9.  A predicted flow in a narrowed vessel has no velocity at the wall, no divergence, and the correct flow in each cross-section. The wall shear stress is only half as large as in the numerical solver. How is this possible, and which loss would you inspect?
10. A network with a built-in wall fits ultrasound velocities well in the middle of the vessel. Close to the wall, almost all measured values lie above the prediction. Name the most likely cause and one other possibility.
11. An operator predicts the flow in vertical vessels with an error of 3% and in horizontal ones with an error of 40%. The speeds are approximately correct. What was probably missing in the training, and which remedy requires no new training?

**Decide**

12. For a tree of coronary arteries with a narrowed branch, a colleague wants to fix the shares of the flow with Murray’s law in the structure of the network, “because it is physics”. What do you reply?
13. A team has a two-dimensional model of a channel with exactly known walls and needs the wall shear stress. Would you use a penalty, a wall factor, or a stream function?
14. Two networks have voltage errors of 5.0 and 5.5 mV. The second creates 40% net charge in the exchange between points. For which purpose could you still accept the second, and for which not?

Answers

1.  It satisfies the no-slip condition, because the factor is zero at the wall whatever the network returns. The property comes from the formula and not from the training, so it holds equally for a useless network (§1).
2.  The wall condition concerns the velocity at the wall only. The flow is the integral over the cross-section, and it can change along the vessel while the velocity at the wall stays zero (§3).
3.  The velocity is a derivative of the stream function. For it to vanish, the slope of the correction has to vanish at the wall as well as its value, and the square ensures both (§3).
4.  The term $\nabla\varphi\times\mathbf w_\theta$ remains at the wall. It is parallel to the wall, so no blood passes through the wall, but the blood slides along it. The divergence is still zero, because the velocity is still a curl (§3, Research part).
5.  In the channel the mean velocity is unchanged and the width is halved, so 50% is missing. In the tube the area falls to 25%, and 75% is missing (§3).
6.  The ratio is 0.95. The pressure gradient is wrong by 1 ÷ 0.95⁴ = 1.23, or 23% too high, and the wall shear stress by 1 ÷ 0.95³ = 1.17, or 17% too high (§5).
7.  The ratio is 1.05. The flow is wrong by 1.05⁴ = 1.22, or 22% too high, and the wall shear stress by 1.05, or 5% too high. The flow is now the most sensitive quantity, whereas with a given flow it was correct and the pressure gradient absorbed the error (§5).
8.  The integral is proportional to the logarithm of the ratio of the distances. It covered one factor of ten and now covers three, so it is three times as large (§2, Research part).
9.  A stream function or another construction can guarantee all three properties and leave the profile open. Inspect the equation loss for the balance of forces, in particular close to the wall, and the number of points there (§3).
10. The wall was probably drawn too far inside the vessel, so that the prediction is forced to zero where blood still moves. Another possibility is an error of the measurement close to the wall, for example if the ultrasound beam averages over a region that is too large (§5).
11. Horizontal vessels were probably missing or rare, and the network has learned a direction. Turning each vessel into the orientation of the training and turning the result back requires no new training. This is valid only if everything else that has a direction turns too, such as the inflow and gravity. The frame has to be defined from the inlet to the outlet (§6).
12. The sum of the flows is physics and can be built in. Murray’s law assumes the same wall shear stress in all vessels, and this is doubtful in a narrowed branch. The shares should be unknowns, with the rule as a prior or penalty that measurements can override (§4).
13. A stream function with the squared wall factor is suitable, because the walls are known and the problem is two-dimensional. The team has to watch the third derivatives. The wall shear stress is not guaranteed and has to be tested, for example against a solver in a simple case. If the training fails, a wall factor for the velocity with a penalty for the divergence is a simpler choice (§3, §8).
14. It may be acceptable for predicting voltages in situations like those of the test. It is not suitable for conclusions about the exchange of charge itself, for example the conductance of tissue, and it is risky in new situations, because its small error may rest on errors that cancel (§7).

## 12. Limits of the evidence

**In short.** The calculations on the artery are exact, but they concern a made-up, simple vessel. No network was trained for this lecture. The results on trained networks come from a small number of studies, in which the authors mostly tested their own method against simulations.

Three limitations affect the conclusions most.

- **Fields that are possible, and fields that occur.** The field that loses 40% of the flow and the one without wall shear stress show what the constraints permit. They do not show how often trained networks produce such errors.
- **Few comparisons of construction and penalty.** The statement that a construction is a good first choice for a known wall rests on two studies, and only one of them concerns vessels. Both used fixed weights.
- **Segmentation errors without a true wall.** The three studies of §5 measured the variation between segmentations or assumed one. The error against the real wall can be larger, because all segmentations of one image can share the same shift.

**To remember.** Use the calculated percentages to judge which errors a guarantee leaves open, and those from the literature to judge how large they were in a particular study. Neither replaces the test on one’s own problem.

Table of evidence

| Result                                                              | Source                                                         | Kind of evidence                                                      | Cases                                                     | Reference                              |
|:--------------------------------------------------------------------|:---------------------------------------------------------------|:----------------------------------------------------------------------|:----------------------------------------------------------|:---------------------------------------|
| Lost flow, wrong wall, turned vessel, shares at a branching         | this lecture                                                   | calculation, made-up artery                                           | one vessel                                                | exact formulas                         |
| Penalty against built-in wall                                       | Sun et al. 2019, own method                                    | simulation, idealised narrowing in two dimensions                     | four weights                                              | numerical solver, compared in pictures |
| Four ways to impose boundary values                                 | Berrone et al. 2023, one of them from an author’s earlier work | simulation, not blood flow                                            | several equations on polygons                             | known or numerical solutions           |
| Growth of the second derivative at corners                          | Sukumar and Srivastava 2021                                    | analysis and simulation                                               | square and other shapes                                   | known solutions                        |
| Stream function with and without stresses as outputs                | Rao et al. 2020, own method                                    | simulation, flow around a cylinder                                    | nine sizes of network                                     | numerical solver                       |
| Velocity from a vector potential, for noisy magnetic resonance data | Bisbal et al. 2023, conference abstract, own method            | simulation, and patient data judged by eye                            | not stated in the part we have                            | simulated flow                         |
| Resistances at the outlets, estimated by a network                  | Garay et al. 2023, preprint, own method                        | simulation, one aorta with five outlets, simulated noisy measurements | mean of five trainings                                    | known values of the simulation         |
| Range of Murray’s law                                               | Painter et al. 2006                                            | derivation, with cited measurements                                   |                                                           |                                        |
| Variation of radii                                                  | Colebank et al. 2019                                           | one image of a mouse lung                                             | 25 segmentations                                          | none                                   |
| Variation of radii                                                  | Bartolo et al. 2023                                            | two human images                                                      | 5 and 10 segmentations                                    | none                                   |
| Effect of random displacements of the wall                          | Bošnjak et al. 2024, preprint                                  | simulation, one aorta                                                 | about 300,000                                             | undisturbed aorta                      |
| Turned test cases                                                   | Helwig et al. 2023, own method                                 | simulation, flow on a square                                          | 100 test flows, mean of three runs                        | numerical solver                       |
| Frame taken from the shape                                          | Gueyffier 2026, preprint, own method                           | simulation, slow flow in two dimensions                               | ellipses and other shapes                                 | wall condition on new shapes           |
| Constraints on the exchange of charge                               | Tran et al. 2026, preprint, own method                         | simulation in the hearts of 37 patients                               | 25 test simulations in the ablation, 20 in the comparison | numerical solver                       |

**To remember.** No row gives a measured error of a constrained network against velocities from patients.

## Further reading

- Sun et al., *Surrogate Modeling for Fluid Flows Based on Physics-Constrained Deep Learning Without Simulation Data* (2019): built-in walls for idealised vessels, with the comparison of §1 (Sun et al. 2019).
- Berrone et al., *Enforcing Dirichlet boundary conditions in physics-informed neural networks and variational physics-informed neural networks* (2023): four methods side by side, with a balanced discussion of the penalty (Berrone et al. 2023).
- Sukumar and Srivastava, *Exact imposition of boundary conditions with distance functions in physics-informed deep neural networks* (2021): the construction for complex boundaries, and the problem at corners (Sukumar and Srivastava 2021).
- Richter-Powell et al., *Neural Conservation Laws* (2022): fields without divergence in any number of dimensions (Richter-Powell et al. 2022).
- Helwig et al., *Group Equivariant Fourier Neural Operators for Partial Differential Equations* (2023): symmetric layers for the operators of Lecture 2 (Helwig et al. 2023).
- Colebank et al., *Influence of image segmentation on one-dimensional fluid dynamics predictions in the mouse pulmonary arteries* (2019): what repeated segmentation does to a flow model (Colebank et al. 2019).

## References

- Bartolo et al. 2023. Computational framework for the generation of one-dimensional vascular models accounting for uncertainty in networks extracted from medical images. https://arxiv.org/abs/2309.08779
- Berg and Nyström 2017. A unified deep artificial neural network approach to partial differential equations in complex geometries. https://arxiv.org/abs/1711.06464
- Berrone et al. 2023. Enforcing Dirichlet boundary conditions in physics-informed neural networks and variational physics-informed neural networks. https://pmc.ncbi.nlm.nih.gov/articles/PMC10432987/
- Bisbal et al. 2023 (ISMRM abstract). . https://cds.ismrm.org/protected/23MProceedings/PDFfiles/4612_Si2JT8RFA.html
- Bošnjak et al. 2024. Geometric Uncertainty of Patient-Specific Blood Vessels and its Impact on Aortic Hemodynamics. https://arxiv.org/abs/2410.19472
- Colebank et al. 2019. Influence of image segmentation on one-dimensional fluid dynamics predictions in the mouse pulmonary arteries. https://pmc.ncbi.nlm.nih.gov/articles/PMC6833336/
- Garay et al. 2023. Physics-informed neural networks for blood flow inverse problems. https://arxiv.org/abs/2308.00927
- Greydanus et al. 2019. Hamiltonian Neural Networks. https://arxiv.org/abs/1906.01563
- Gueyffier 2026. Solver Exactness, Learned Flexibility: Equivariant Boundary-Correction Operators for Stokes Flow. https://arxiv.org/abs/2606.25075
- Guo et al. 2025. Computed Tomography (CT)-derived Cardiovascular Flow Estimation Using Physics-Informed Neural Networks Improves with Sinogram-based Training: A Simulation Study. https://arxiv.org/abs/2511.03876
- Helwig et al. 2023. Group Equivariant Fourier Neural Operators for Partial Differential Equations. https://arxiv.org/abs/2306.05697
- Kissas et al. 2019. Machine learning in cardiovascular flows modeling: Predicting arterial blood pressure from non-invasive 4D flow MRI data using physics-informed neural networks. https://arxiv.org/abs/1905.04817
- Painter et al. 2006. Pulsatile blood flow, shear force, energy dissipation and Murray's Law. https://pmc.ncbi.nlm.nih.gov/articles/PMC1590016/
- Rao et al. 2020. Physics-informed deep learning for incompressible laminar flows. https://arxiv.org/abs/2002.10558
- Richter-Powell et al. 2022. Neural Conservation Laws: A Divergence-Free Perspective. https://arxiv.org/abs/2210.01741
- Saad et al. 2022. Guiding continuous operator learning through Physics-based boundary constraints. https://arxiv.org/abs/2212.07477
- Sukumar and Srivastava 2021. Exact imposition of boundary conditions with distance functions in physics-informed deep neural networks. https://arxiv.org/abs/2104.08426
- Sun et al. 2019. Surrogate Modeling for Fluid Flows Based on Physics-Constrained Deep Learning Without Simulation Data. https://arxiv.org/abs/1906.02382
- Tran et al. 2026. PhysCARD: Physics-Grounded Reaction-Diffusion Learning for Long-Horizon Electrophysiology Simulation in Cardiac Digital Twins. https://arxiv.org/abs/2611.39819
- Zhang et al. 2024 (MICCAI). Variational Field Constraint Learning for Degree of Coronary Artery Ischemia Assessment. https://papers.miccai.org/miccai-2024/paper/0134_paper.pdf
