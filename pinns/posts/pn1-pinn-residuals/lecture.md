# Physics-informed neural networks

Source: https://xserban.github.io/folia/pinns/posts/pn1-pinn-residuals/ · Version 0.34 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Bertaglia and Cabini 2026, Section 1 Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a neural network is trained to satisfy an equation and a set of measurements at the same time, and how wrong such a network can still be when its training loss is small. The lecture opens the series. It assumes that you know neural networks, gradient descent, and partial derivatives, and it explains the mechanics of the flow where they are needed.*

## Introduction

The velocity of the blood in an artery can be measured from outside the body, for example with ultrasound. The pressure inside a deep artery cannot be obtained so easily: measuring it is challenging and typically requires an invasive procedure [Bertaglia and Cabini 2026, Section 1 Introduction]. The two quantities are connected by the laws of mechanics, because a difference in pressure drives the blood and friction slows it. In principle, the measured velocity together with these laws therefore contains information about the pressure.

A physics-informed neural network (PINN) is one way to use this connection. It is an ordinary network that receives a position, and in general also a time, and returns the velocity or another physical quantity at that point. Its training loss contains two kinds of terms. One compares the output with the measurements, as in any regression. The other inserts the output into the equation of the flow and penalises what is left over. This remainder is called the residual. Unknown constants of the equation, such as the pressure gradient, can be trained together with the network.

The residual has one great practical advantage: it can be computed at any point without knowing the solution. This is also where a misunderstanding can begin. The *error*, the difference between the network and the true solution, is what matters to the user, and it cannot be computed as long as the solution is unknown. A report that the loss fell to a very small value describes the residual and the fit to the data. How large the error can still be is a separate question, and it is the question of this lecture.

**Running example.** All six lectures of the series use the same artery, which resembles a carotid artery, the vessel that supplies the head on each side of the neck. **The example is made up.** It is a straight, rigid tube with a radius of 4 mm and a mean flow of 6 mL/s, and its values are round numbers chosen by us. It is no patient and no dataset. Its “measurements” are synthetic: we take the exact solution at some points and add random noise. §1 describes the example in full and says what it lacks compared with a real artery.

One study from the literature, a preprint, stands beside it. Its authors reconstruct the pressure in a simulated aorta, and in the carotid arteries of three volunteers, from the area of the vessel and the velocity of the blood. It is the subject of §7.

**The series.** The question of the six lectures is what a network that knows the equations can tell us about the flow in an artery, how wrong it can be, and when it is worth its cost against a classical solver. This lecture treats one artery and one network. Lecture 2 trains one network for a whole family of flows, Lecture 3 explains why training often stalls, and Lecture 4 builds constraints such as the wall condition into the network. Lecture 5 asks how uncertain an estimate is, and Lecture 6 compares learned and classical solvers.

**Outline.** §1 introduces the artery, its equation, and its synthetic measurements. §2 constructs the loss term by term. §3 asks which unknown parameters the measurements can determine at all, and §4 compares three ways of writing the residual. §5 contains the main calculation, the relation between residual and error. §6 collects checks for the usual case in which the true solution is unknown, and §7 applies all of this to the study of the simulated aorta.

**Preparation and a first reading.** §1 explains the flow in the artery as far as this lecture needs it. If the balance of pressure and friction in a tube is new to you, read the background module M5 §6 first. M9 §2 shows why a differential equation needs a condition at the wall, and M2 §10 how a program computes the derivatives of a network. For a first reading, §1 to §3 and [the part of §5 on a wall in the wrong place](#a-wall-in-the-wrong-place) are sufficient. After them you should be able to say what each term of the loss tests, and why a small loss can belong to a wrong velocity. The one question at the start of §10 is the shortest test of this, and Question 5 there a longer one. The bound in §5, the checks in §6, and the study in §7 can follow in a second reading.

**To remember.** The residual of a network can always be computed, and its error in general cannot. When you read that a loss is small, ask which statement about the error follows from it, and under which conditions.

## 1. Flow in an artery as an equation with data

**In short.** In a straight artery with steady flow, the pressure that pushes the blood forward is balanced by friction. This balance is an equation for the velocity, and together with the condition that the blood is at rest at the wall it has exactly one solution. The artery of this series is made up, with round values, and its measurements are synthetic. The true answer is therefore known, and every error can be measured, which is not possible in a patient. In a forward problem all constants are given and the velocity is sought. In an inverse problem the velocity is measured, and a constant such as the pressure gradient is sought.

A network can only be trained on an equation that has been written down completely, with all conditions that single out one solution. This section does so for the artery and separates the three kinds of information that the later loss will combine: the equation, the condition at the wall, and the measurements.

### Equation, wall, and exact solution

Consider the blood in a straight, rigid tube of radius $R$. The pressure $p$ falls along the vessel, whose axis is $z$. The Newtonian model, used throughout, treats blood as a fluid with a constant viscosity $\mu$, the constant that relates friction between neighbouring layers of fluid to the difference in their speeds. If the flow is steady and has the same velocity profile everywhere along the tube, the fluid does not accelerate, and two effects balance at every point:

$$
\underbrace{\mu\,\frac1r\frac{\mathrm d}{\mathrm dr}\Big(r\,\frac{\mathrm du}{\mathrm dr}\Big)}_{\text{friction}} \;+\; \underbrace{G}_{\text{push of the pressure}} = 0 .
$$

Here $u(r)$ is the velocity along the vessel at the distance $r$ from the axis, and $G = -\mathrm dp/\mathrm dz$ is the *pressure gradient*, the fall in pressure per metre, positive when it drives the flow forwards. The equation alone has many solutions, because adding a constant to $u$ changes neither term. The missing information is the condition at the wall, where the blood adheres and is at rest, $u(R) = 0$. This is called the no-slip condition. The two together have one solution that is finite on the axis, Poiseuille flow (Painter et al. 2006):

$$
u(r) = \frac{G}{4\mu}\,\big(R^2 - r^2\big) = 2U\Big(1 - \frac{r^2}{R^2}\Big) .
$$

The profile is a parabola. $U = GR^2/(8\mu)$ is the mean velocity over the cross-section, and the velocity on the axis is twice as high. The friction of the blood on the wall, the wall shear stress, follows from the slope of the profile at the wall and equals $\tau_w = GR/2$. The background module M5 §6 derives these formulas.

The artery of the series has a radius of 4 mm, a mean flow of 6 mL/s, a viscosity of 3.5 mPa·s, and a density of 1,060 kg/m³. Its mean velocity is then 0.119 m/s, its pressure gradient 209 Pa/m, and its wall shear stress 0.418 Pa. Over a length of 10 cm the pressure falls by only 21 Pa, or 0.16 mmHg. In this lecture velocities are given in per cent of the mean velocity $U$, so that 1% means 1.2 mm/s, and residuals in per cent of the pressure gradient $G$.

> **Calculation.** The artery in numbers: Mean velocity: 6 × 10⁻⁶ m³/s ÷ (π × 0.004² m²) = 0.119 m/s; Pressure gradient: 8 × 0.0035 × 0.1194 ÷ 0.004² = 209 Pa/m; Wall shear stress: 209 × 0.004 ÷ 2 = 0.418 Pa

> **Calculation.** Fall of the pressure over 10 cm: 208.9 Pa/m × 0.1 m = 20.9 Pa; 20.9 ÷ 133.3 Pa per mmHg = 0.16 mmHg

**To remember.** Write down which quantities the equation contains, and which condition selects its solution. A network can infer only what is connected to the measurements by one of the two.

### Synthetic measurements

For a real artery, the velocity at a point has been measured, but its true value is not known. The difference between the network and the truth could then not be stated, and this difference is the subject of the lecture. For this reason the example uses synthetic measurements, values of the exact solution with random noise added.

The measurements are velocities at 40 points, spread so that each stands for an equal part of the cross-section. To each exact value we add a random number from a normal distribution with a mean of zero and a standard deviation of 5% of the mean velocity, about 6 mm/s. A further 40 values are generated in the same way at other points and are kept aside for the checks of §6. The amount of noise is our choice, and does not describe a particular device.

The advantage is that the true velocity, the true pressure gradient, and the true viscosity are all known, so that each can be compared with its estimate. The example is also simpler than a real artery in ways that matter when results are transferred.

- **The equation is exactly right.** The measurements were generated by the same equation that the network is trained on. The test therefore leaves out the error of the model itself. If the data are also computed with the same solver as the estimate, such a test is called an inverse crime. In a patient the vessel bends, branches, and narrows, its wall moves, and the profile needs a certain length to develop.
- **The radius is known exactly.** In a patient it is read from an image.
- **The noise is independent from point to point.** Real errors are often shared by many points, for example when the angle of an ultrasound beam is wrong.
- **The flow is steady.** The heart drives a pulsating flow. In a rigid tube with a developed profile the equation is linear, and the velocity averaged over one beat obeys the steady equation exactly. The steady example therefore describes this average. §3 and §5 return to the pulsation.

A method that fails on the example will hardly work in a patient. A method that succeeds has shown only that it can solve this equation from such data.

**To remember.** A test on synthetic data shows the errors of the method, because the truth is known. It says nothing about errors of the equation, because the data were made with it. Ask of every validation with simulated data which of the two it measured.

### Forward and inverse problems

The same equation is used in two directions. In a forward problem the constants $G$, $\mu$, and $R$ are given, and the velocity is sought. The equation and the wall condition determine it completely, so no measurement is needed. For the artery the answer is the parabola above, and for most real shapes a classical solver computes it.

In an inverse problem the velocity has been measured at some points, and one of the constants is sought, for example the pressure gradient. The information then runs from the effect back to its cause. Such a problem can have no solution that fits all noisy measurements exactly, or many that fit them equally well, and small errors in the measurements can become large errors in the constant. A PINN treats both directions with the same loss, and only the terms and the trained quantities change. This is convenient, but it does not remove the difficulties of the inverse direction, which §3 examines.

**To remember.** Before an inverse problem is solved, list what is unknown on one side and what is measured on the other. The network does not add information to this list.

## 2. The composite loss

**In short.** The network is a function of the position whose derivatives can be computed exactly. Inserted into the equation, it leaves a residual at every point. The loss is a weighted sum of mean squares: the residual at chosen points inside the vessel, the velocity at the wall, and the difference from the measurements. Each term sees a different kind of error. A wavy error produces a large residual and nothing at the wall. An error that shifts the entire profile produces no residual at all, and only the wall and the data reveal it. The terms should therefore be reported one by one.

In ordinary regression the loss compares the network with measured values, and between the measurements nothing constrains it. The equation adds a constraint at every point of the vessel. To use it in training, the statement “the friction balances the push” must be turned into a number that is zero when the statement holds and that a gradient step can reduce.

### The residual and its collocation points

The network is written $u_\theta(r)$. It receives the radial position $r$ and returns a velocity, and $\theta$ stands for its weights. Because it consists of matrix products and smooth functions, its derivatives with respect to $r$ follow from the chain rule, layer by layer. Automatic differentiation carries this out, without the approximation by differences between neighbouring points that a classical solver uses. Inserted into the equation, the network leaves the residual

$$
\mathcal R(r) = \mu\,\frac1r\frac{\mathrm d}{\mathrm dr}\Big(r\,\frac{\mathrm du_\theta}{\mathrm dr}\Big) + G .
$$

It has the unit of a pressure gradient. A residual of 10 Pa/m at some point means that friction and push fail to cancel there by 10 Pa/m, about 5% of the 209 Pa/m that drive the flow. It does not mean that the velocity is wrong by 5%. The relation between the two is the subject of §5.

> **Calculation.** A residual of 10 Pa/m: 10 ÷ 209 = 0.048, or 4.8%

The residual is evaluated at a finite number of collocation points inside the vessel. No measurement is needed there, so they can be chosen freely and in any number. If the points are spread evenly over the area, the mean of the squared residuals estimates the average over the whole cross-section. Like every estimate from samples, it can miss what lies between them.

A constructed example shows how this can happen. Suppose that only five collocation points are used, at about 13%, 31%, 48%, 65%, and 83% of the radius, and that the network returns the exact parabola plus a wavy error with six zeros, five of which lie exactly at these points. The error is the sixth of the natural waves introduced below, which friction turns into multiples of themselves. Its residual is therefore zero wherever the wave itself is zero. The equation loss and the wall loss are then exactly zero, although the velocity on the axis is wrong by the full height of the wave. This depends on the exact positions, which are the zeros of the wave. At the rounded percentages given here, an error of 5% of the mean velocity on the axis already leaves a residual of 4% of the pressure gradient.

> **Calculation.** The five points, exact and rounded: Zeros of the sixth wave: 13.31%, 30.55%, 47.89%, 65.25%, and 82.62% of the radius; Residual of the wave on the axis: 18.071² ÷ 8 × 5% = 204% of the pressure gradient; Root mean square at the five exact points: 0; At 13%, 31%, 48%, 65%, and 83%: 4.0%

The remedy is simple. Many points are used, or new random points are drawn during training, and the residual is finally computed at points that were not used. Lecture 3 treats the placement of the points.

**To remember.** The loss knows the residual only at the collocation points. After training, compute the residual again on a finer set of points, and report that value.

How a small network and its derivatives are computed

The networks trained for this lecture have two hidden layers of 20 units with the activation function $\tanh$. Their derivatives with respect to the position are computed together with their values, and this box shows the rule for one layer.

A layer forms $y = \tanh(a)$ from $a = Wx + b$. If $x'$ and $x''$ are the first and second derivatives of its input with respect to $r$, then $a' = Wx'$ and $a'' = Wx''$, and with $q = 1 - y^2$, the derivative of $\tanh$,

$$
y' = q\,a', \qquad y'' = q\,a'' - 2\,y\,q\,(a')^2 .
$$

At the input, $x = r$, $x' = 1$, and $x'' = 0$. For the networks of §5 that receive $r^2$, $x = r^2$, $x' = 2r$, and $x'' = 2$. Applied to each layer in turn, the rule gives the velocity and its two derivatives without any step size. Training then differentiates the loss once more, with respect to the weights, by ordinary backpropagation. The background module M2 §10 explains forward and reverse differentiation.

**To remember.** The activation function must have as many useful derivatives as the equation needs. The second derivative of a ReLU network is zero almost everywhere, so such a network cannot satisfy this equation in the form used here.

### The terms of the loss

The complete loss adds the conditions that the equation does not contain. For the steady flow in the artery it is

$$
L = \lambda_\mathrm{eq}\,L_\mathrm{eq} + \lambda_\mathrm{wall}\,L_\mathrm{wall} + \lambda_\mathrm{data}\,L_\mathrm{data} .
$$

- **The equation loss** $L_\mathrm{eq}$ is the mean of $\mathcal R^2$ over the collocation points.
- **The wall loss** $L_\mathrm{wall}$ is $u_\theta(R)^2$, the square of the velocity at the wall, which should be zero.
- **The data loss** $L_\mathrm{data}$ is the mean of the squared differences between the network and the measurements. In a forward problem it is absent.

The factors $\lambda$ are the weights of the loss terms, chosen by the user. Because the three terms have different units, the residual and the velocities are divided by typical sizes before they are squared, here by a pressure gradient and a velocity, so that the terms become plain numbers. An unsteady flow requires one more term, for the velocity at the start, and collocation points that are spread over time as well as over the vessel. A review of the theory notes that the wall term can be regarded as a special case of the data term [De Ryck and Mishra 2024, Section 2.3 Physics-informed residuals and loss functions, ‘2.3.1 Classical formulation’], with the wall as the place of the measurement.

All terms are penalties. A condition enforced in this way is called *soft*, because the optimiser may violate it a little if this reduces another term. Lecture 4 replaces the wall loss by a network that is zero at the wall by construction.

What each term can see becomes clear if the network is wrong in a known way. Two kinds of error are useful for this purpose. Any smooth error of the velocity profile can be written as a sum of them, just as a periodic signal can be written as a sum of sine waves. The first is a *wave*, an error that vanishes at the wall and, except for the first wave, changes its sign on the way there. In a round tube the natural waves have the shape of Bessel functions, which look like cosines whose height decreases outwards. They have a convenient property: friction turns each wave into a multiple of itself. The wave with number $k$ crosses zero $k$ times, counting the wall. Its friction term is the wave itself, multiplied by $-\mu\,j_k^2/R^2$, where $j_1 = 2.405$, $j_2 = 5.520$, and $j_3 = 8.654$ are tabulated numbers. The second error is an *offset*, a velocity that is too high by the same amount everywhere, also at the wall.

Let the network return the exact profile plus the third wave, with a height on the axis of 5% of the mean velocity. The residual of the exact profile is zero, so only the wave contributes, and its residual on the axis is 47% of the pressure gradient. The wall loss is zero, because the wave vanishes at the wall. Now let the network return the exact profile plus an offset of 5%. The derivatives do not change, so the residual is zero everywhere, and only the wall loss, with 5% of the mean velocity, reveals the error. The measurements could reveal both errors, but the noise of a single value is also 5%, so many measurements are needed.

> **Calculation.** Residual of the third wave on the axis: Factor: 8.654² ÷ 8 = 9.36 (derived in §5); 9.36 × 5% = 47% of the pressure gradient

Figure 1 shows the two errors side by side with the terms that respond to them.

**Figure 1.** Each term of the loss sees a different error. The upper panel shows the velocity across the artery, exact (broad pale line) and with an error added (thin line). The lower panel shows the residual that belongs to it, in per cent of the pressure gradient. At first the error is the third wave with a height of 5% of the mean velocity: it is barely visible in the profile, and its residual reaches 47%. *Try:* add an offset of 5%. The profile is now wrong at the wall, and the residual does not change. *Simplified:* the errors are added by hand, and no network is trained.

The example also shows why the weights are difficult to choose. Two errors of the same height appear as 47% in one term and as 5% in another, and the squares that enter the loss differ even more. Weights can be found by trial: the authors of the study in §7 weighted the data ten times as much as the equation [Bertaglia and Cabini 2026, Section 2.4 APNN implementation and validation datasets, ‘2.4.1 APNN architecture and tra…], and state that they selected these values empirically. Lecture 3 examines automatic methods.

**To remember.** A total loss mixes terms that see different errors. Ask for each term separately, each relative to a physical quantity, before judging a training run.

## 3. Unknown parameters

**In short.** An unknown constant of the equation can be trained together with the network. Whether it can be found depends on the equation and on the kind of measurement, and not on the network. The steady velocity in an artery determines only the pressure gradient divided by the viscosity: doubling both leaves every velocity unchanged. In our run, ten networks trained on the same data agreed on this ratio within 0.4%, and arrived at viscosities between 2.2 and 10.5 mPa·s. A further measurement is needed to separate the two, for example the viscosity itself.

So far, all constants of the equation were known. In the application that motivates the lecture, the velocity is measured and the pressure gradient is unknown. Including it in the training requires only one change. The unknown constant becomes a trainable number, the gradient of the loss with respect to it is computed like that of any weight, and each step of the optimiser adjusts the network and the constant together. A classical method would instead solve the equation repeatedly for trial values of the constant. The joint training is simpler to set up, but it is not generally the more accurate way. In one comparison of existing methods on synthetic data, for Burgers’ equation and for a decaying vortex in two and in three dimensions, a finite element solver combined with an optimiser was mostly better on noisy inverse problems [Jekic et al. 2025, Section 1.1 Contributions and outline], judged mainly by the velocity. Neither method was reliable on the three-dimensional problem, and there the authors hesitate to call the solver the better one [Jekic et al. 2025, Section 4.3 3D Taylor-Green Vortex, ‘4.3.2 Results, 3D Taylor-Green Vortex’] (see Lecture 6 §6).

This convenience is no evidence that the measurements contain the answer. An optimiser always ends at some value of the constant. Before training, one therefore has to ask whether another value would explain the same measurements equally well.

### Gradient and viscosity

The exact solution answers the question for the artery. In $u(r) = \frac{G}{4\mu}(R^2 - r^2)$, the pressure gradient and the viscosity appear only as the ratio $G/\mu$. A fluid that is twice as viscous and is driven by twice the pressure gradient has exactly the same velocity at every point. Measurements of the velocity, however many and however precise, therefore determine the ratio and nothing more.

The residual shows the same. If $G$ and $\mu$ are both multiplied by the same factor, $\mathcal R$ is multiplied by it as well, and a residual of zero remains zero. The data loss and the wall loss do not contain the two constants at all. In the plane of the two unknowns, the loss therefore has a valley along the line of constant $G/\mu$, and every point at its bottom is an equally good solution. Such constants are called structurally non-identifiable: even perfect data would not fix them.

The remaining freedom also has a direction. If both constants are multiplied by a factor $c$ and the network stays the same, the equation loss is multiplied by $c^2$, and the other two terms do not change. Smaller constants therefore reduce the loss although the network has not improved. Dividing the residual by the trained $G$, or training only the ratio, removes this side effect.

**To remember.** Before training, look for combinations of the unknown constants that leave every measured quantity unchanged. If one exists, train the combination and not the separate constants.

### Ten networks and ten viscosities

The argument concerns the minimum of the loss. A training run shows what an unsuspecting user would see.

**Our run.** Ten networks were trained on the same 40 noisy velocities, each with its own random weights and its own starting values, between 1 and 10 mPa·s for the viscosity and between 50 and 1,000 Pa/m for the pressure gradient. Each had two hidden layers of 20 units and 64 collocation points, and was trained for 20,000 steps with all weights of the loss terms equal to one. Such weights mean little without the scales. Here velocities were divided by the mean velocity, and the residual by 100 Pa/m, a round number chosen without knowledge of the answer. Divided by the true pressure gradient of 209 Pa/m, the equation term of the loss would be 4.4 times smaller. The same scales hold for our runs in §5, whose residuals are reported as fractions of the pressure gradient. All ten networks are reported.

> **Calculation.** Scale of the residual in the loss: (208.9 ÷ 100)² = 4.36

All ten succeeded by the usual standards. The residual at 1,000 new points was at most 2.7% of the pressure gradient that the network had found, and the velocity was wrong by 1.7% of the mean velocity. The viscosities, however, lie between 2.2 and 10.5 mPa·s, against a true value of 3.5, and the pressure gradients between 135 and 635 Pa/m, against 209. The ratio of the two is nearly the same in all ten, between 60,400 and 60,700 per metre and second, 1.3% to 1.7% above the true value.

> **Calculation.** The ten networks compared with the exact solution, at 1,000 new points: Residual, root mean square: 0.35% to 2.72% of the trained pressure gradient; Error of the velocity, root mean square: 1.67% to 1.69% of the mean velocity

> **Calculation.** Ratio of pressure gradient and viscosity: True: 208.89 ÷ 0.0035 = 59,683 per metre and second; Ten networks: 60,440 to 60,668; Relative to the true value: 1.0127 to 1.0165

Figure 2 shows the ten results. All lie on one line through the origin, and where on the line a network ends depends on where it started. A single run would have returned one viscosity, and nothing in its loss would have indicated that the value was arbitrary.

**Figure 2.** The velocity fixes only the ratio of pressure gradient and viscosity. Each open circle is the starting point of one of ten networks in our run, and each filled circle its result after training. The ten results lie on one line through the origin, the line of constant ratio, which nearly passes through the true values (diamond). *Try:* assume that the viscosity is known, and read the pressure gradient that all ten networks then agree on. *Simplified:* one artery, one set of 40 synthetic measurements, and one size of network.

A viscosity that no longer changes is no evidence either. The runs above stored the viscosity only at the start and at the end, so we repeated them with the same random numbers and recorded it every 1,000 steps. The final values were identical. In the second half of the training the viscosities changed by at most 1.1%, which looks like convergence. The step size, however, is reduced continuously during these runs, to a thousandth of its first value at the end. In ten further runs with a constant step size, every viscosity was still decreasing, by 6% to 9% in the second half, whereas the ratios changed by less than 0.3%. The apparent stability is therefore partly a result of the small steps. The common decrease fits the side effect named above, that smaller constants make the equation loss smaller. We did not test this explanation with a separate run. The authors of the comparison cited above suspect the same mechanism [Jekic et al. 2025, Section 5.1 1D Burgers’ equation] in their own runs.

> **Calculation.** Change from step 10,000 to step 20,000, ten networks each: Step size decreasing: viscosity 0.04% to 1.1% lower; Step size constant: viscosity 5.8% to 9.1% lower; Step size constant: ratio changed by at most 0.25%

The runs contain a second lesson. The ten ratios agree with each other within 0.4%, whereas all of them are wrong by about 1.6%. The common deviation comes from the noise, which is the same for all ten because they were trained on the same measurements. Fitting the exact parabola to the 40 values by least squares, without any network, gives almost the same ratio, 1.4% above the true value. Agreement between networks thus measures how well the training converges, and not how close the result is to the truth. How the noise limits the precision of an estimate is the subject of Lecture 5.

> **Calculation.** Spread and common deviation: Largest minus smallest ratio: (60,668 − 60,440) ÷ 59,683 = 0.38%; Mean of the ten: 60,617, which is 1.6% above the true value

> **Calculation.** The ratio without a network: Height of the best parabola through the 40 values, converted to the ratio: 60,538 per metre and second; 60,538 ÷ 59,683 = 1.014

**To remember.** A constant that is stable at the end of training is not thereby determined by the data, because small steps alone can produce this picture. Repeat the training from other starting values of the constant, and not only from other weights of the network.

### Measurements that separate the two

If the velocity alone does not suffice, the next question is what should be measured in addition. The answer follows from the equation: a useful measurement contains the two constants in another combination than their ratio.

- **The viscosity.** With a known $\mu$ the ratio gives $G$ at once. The estimate inherits the error of the assumed value: a viscosity that is 20% too high makes the pressure gradient 20% too high.
- **The pressure at two places.** Their difference gives $G$, and the ratio then gives $\mu$. In the steady example this is hardly practical, because the pressure falls by only 0.16 mmHg over 10 cm, and the instrument would have to resolve a small part of this.
- **The unsteady flow.** When the velocity changes in time, part of the pressure gradient accelerates the blood. The equation becomes $\rho\,\partial u/\partial t = G(t) + \mu\,\frac1r\frac{\partial}{\partial r}\big(r\frac{\partial u}{\partial r}\big)$, where $\rho$ is the density (Painter et al. 2006). The acceleration on the left contains neither unknown, so with a known density it serves as a scale for the other two terms. $G$ and $\mu$ can then be separated in principle, provided that friction varies across the vessel, that is, that the profile does not remain a parabola. How precisely this succeeds with noisy data is not calculated in this series. Lecture 5 §2 and §3 describe how it could be tested.

Two further quantities need attention. The first is the level of the pressure, which the velocity never determines. The equation contains only the change of the pressure along the vessel, so the pressure itself has to be measured at one place at least. The second is the wall shear stress, which a steady velocity does not determine either: the slope of the velocity at the wall follows from the measurements, but the stress is this slope multiplied by $\mu$.

**To remember.** Choose an additional measurement by the combination that is missing, not by what is easiest to add. More values of the same velocity improve the ratio and never separate its two parts.

Fields that were never measured, in published work

An equation can also reveal a whole field that was not measured, if it is linked to one that was. Two early studies show this, and both were tested by their own authors on simulated flows.

In the first, a network received velocities behind a cylinder, 5,000 values or 1% of the simulated data [Raissi et al. 2017b, Section 2.1 Example (Burgers’ Equation), ‘2.1.1 Example (Navier-Stokes Equation)’], and was trained on the Navier–Stokes equations with two unknown coefficients. It returned the coefficients with errors of 0.078% and 4.67% without noise, and 0.17% and 5.70% with 1% noise [Raissi et al. 2017b, Section 2.1 Example (Burgers’ Equation), ‘2.1.1 Example (Navier-Stokes Equation)’], and also a pressure field that agreed in shape with the simulation. The authors point out that the level of the pressure remains undetermined [Raissi et al. 2017b, Section 2.1 Example (Burgers’ Equation), ‘2.1.1 Example (Navier-Stokes Equation)’]. The reason is the one given above: only changes in the pressure enter the equation.

In the second study the only input was the concentration of a dye carried by the flow, and the network was trained on the Navier–Stokes equations together with the equation for the transport of the dye. For one simulated flow in an aneurysm of a brain artery, with a geometry taken from a patient and exact concentrations from the simulation [Raissi et al. 2020, Abstract], the network returned velocity and pressure without any information about the conditions at the boundary [Raissi et al. 2020, Abstract]. The main text describes the agreement with the simulation as very good [Raissi et al. 2020, Abstract], without a number. A related approach goes further and proposes the terms of the equation themselves from data (Raissi 2018). It is not used in this series.

**To remember.** A hidden field can be inferred only as far as the equation ties it to the measured one. Ask which part of it, such as the level of the pressure, the equation leaves open.

## 4. Forms of the residual

**In short.** One equation can be turned into a loss in three ways. The strong form asks for a balance of forces at every point and needs second derivatives. The weak form asks for a balance over whole regions, needs only first derivatives, and also accepts solutions with kinks. The variational form replaces the balance by an energy that is smallest for the correct flow, and exists only for some equations. The forms have the same solution when it is smooth, but they weight errors differently. A loss value from one cannot be compared with a value from another.

The residual of §2 is the most common form and not the only one. The choice matters for two reasons. It decides which derivatives of the network are needed, and it decides how strongly an error of a given shape counts.

The strong form takes the equation literally at each collocation point. It contains the second derivative of the velocity, so it requires a solution that has one. Suppose, as a constructed example, that a layer near the wall of the artery had a different viscosity from the core. The friction term is then $\frac1r\frac{\mathrm d}{\mathrm dr}\big(r\,\mu(r)\,\frac{\mathrm du}{\mathrm dr}\big)$, with the viscosity inside the outer derivative. The friction force, $\mu\,\mathrm du/\mathrm dr$ per area, is continuous across the border between the two layers, so the slope of the velocity must jump there. The velocity profile has a kink, its second derivative does not exist at the border, and the strong form cannot be evaluated at the one place where the physics is interesting.

The weak form multiplies the equation by a test function and integrates over the cross-section. The solution must satisfy the resulting equation for every admissible test function. One choice has a direct physical meaning. If the test function is 1 inside a radius $r$ and 0 outside it, the integral becomes the balance of forces on a cylinder of blood of that radius, per unit length:

$$
\underbrace{G\,\pi r^2}_{\text{push on the end faces}} \;+\; \underbrace{2\pi r\,\mu\,\frac{\mathrm du}{\mathrm dr}}_{\text{friction on the side}} = 0 .
$$

Only the first derivative remains, and in the example with two layers this balance holds on both sides of the border with the local value of $\mu$. In general, one derivative is moved from the network to the test function by integration by parts. Networks trained in this way, called variational PINNs by their authors although they use the weak form and no energy, use polynomials as test functions, each on a part of the domain (Kharazmi et al. 2020). The strong form is contained as a special case, in which the test functions are concentrated at the collocation points [Kharazmi et al. 2020, Section 1 Introduction]. The price is an additional choice. A finite set of test functions sees only what these functions can resolve, and a wave that is finer than all of them can pass unnoticed.

The *variational form* does not use a balance at all. For some equations the solution is the minimum of an energy, and the network can be trained to reduce this energy directly. The method is known as Deep Ritz (E and Yu 2017). For the flow in the artery such an energy exists, and the box below evaluates it. It requires that the equation is the derivative of an energy [De Ryck and Mishra 2024, Section 2.3 Physics-informed residuals and loss functions, ‘2.3.3 Variational formulation’], which holds for slow, steady, viscous flow but not for the Navier–Stokes equations with inertia.

The forms also differ in the weight they give to an error. The last column of the table below compares the third wave of §2 with the first at the same root-mean-square error in the velocity. In the strong form the third wave costs 168 times as much, in the energy 13 times as much, and in a comparison with measured velocities exactly as much. The strong form therefore suppresses fine waves most severely and is, in relation, least sensitive to slow errors that extend over the entire vessel.

> **Calculation.** Weight of the third wave relative to the first, at the same root-mean-square error: Ratio of the wave numbers: 8.654 ÷ 2.405 = 3.60; Strong form, squared second derivative: 3.60 to the fourth power = 168; Energy, squared first derivative: 3.60² = 13; Data, squared velocity: 1

| Form                 | Demand on the network                          | Derivatives needed here | Weight of the third wave relative to the first |
|:---------------------|:-----------------------------------------------|:------------------------|-----------------------------------------------:|
| Strong               | the residual is zero at each collocation point | two                     |                                            168 |
| Weak                 | the balance holds for each test function       | one                     |                  depends on the test functions |
| Variational          | the energy is as small as possible             | one                     |                                             13 |
| For comparison: data | the velocity agrees with the measurements      | none                    |                                              1 |

Three forms of the same equation, for the steady flow in the artery.

Some solutions are so rough that they require a form of their own. In models of arteries, waves can in principle steepen until they form a jump. For equations that produce jumps, a review of the theory notes that the solution may not satisfy the strong form at every point [De Ryck and Mishra 2024, Section 2.3 Physics-informed residuals and loss functions, ‘2.3.2 Weak formulation’]. For the simplest class of them, conservation laws with a single unknown, a variant called weak PINN has been proposed and analysed [De Ryck et al. 2022b, Abstract]. The flows of this series are smooth, and it uses the strong form.

**To remember.** Choose the form by the smoothness of the solution: a jump in a material property or in the solution rules out the strong form at that place. Never compare the loss values of two forms, because the same error has a different size in each.

The energy of the flow in the artery

For the steady flow in a tube, the quantity to be minimised per metre of vessel is

$$
E[u] = 2\pi\int_0^R \Big(\frac{\mu}{2}\Big(\frac{\mathrm du}{\mathrm dr}\Big)^2 - G\,u\Big)\, r\,\mathrm dr ,
$$

over all velocities that vanish at the wall. The first part is half the power lost by friction, and the second is the power supplied by the pressure. Setting the derivative of $E$ to zero gives back the equation of §1.

At the exact solution the two powers are equal, so the minimum is minus half the power of the pressure. For the artery it is −0.63 mW per metre. An error that vanishes at the wall always raises the energy. The third wave with a height of 5% raises it by only 0.17% of this value, although its residual in the strong form is 47%.

> **Calculation.** The smallest energy, per metre of vessel: Power of the pressure: 209 Pa/m × 6 × 10⁻⁶ m³/s = 1.25 mW/m; Half of it, with a minus sign: −0.63 mW/m

> **Calculation.** Rise of the energy by the third wave: Relative to the minimum: (height ÷ mean velocity)² × 8.654² × J₁(8.654)² ÷ 8; 0.05² × 74.9 × 0.0737 ÷ 8 = 0.0017, or 0.17%

The minimum is thus not zero, and it is usually unknown. Whereas a strong residual of zero proves that the equation is satisfied, an energy of −0.62 mW per metre proves nothing until the minimum is known. The wall condition also needs an extra term here, and the original paper uses a penalty with a fixed weight of 500 [E and Yu 2017, Section 3.1 The Poisson equation in two dimension] in its first example.

**To remember.** A decreasing energy shows progress, but its value does not show how far the minimum is away. With the variational form, plan an independent check of the solution from the start.

## 5. Residual and error

**In short.** The error obeys the same equation as the flow, with the residual as its cause. Solving that equation shows how large an error a given residual can hide. A smooth error of 5% of the mean velocity leaves a residual of 3.6% in the artery, a fine wave of the same height leaves almost 600%, and a uniform offset leaves nothing. For the artery, the error is at most 1.4 times the relative residual plus the error of the velocity at the true wall. Error and residual are measured here as root mean squares over the cross-section. This statement holds for one stated problem, and it requires the average of the residual over the whole cross-section, up to the axis. In our runs this average was finite only for networks that receive the square of the radius, and their errors stayed below the bound. In the runs without measurements, a wall drawn 0.1 mm too far inside gave the same small loss as the correct wall, with a velocity that was wrong by 10%. With measurements the data loss rose by about a third, and the velocity was still wrong by more than 4%.

The loss measures residuals, and the user needs the velocity. This section connects the two for the artery, where the connection can be calculated completely. The result is a bound, and the conditions under which it holds are as important as its number.

### Errors of different shapes

Let $e = u_\theta - u$ be the error of the network. The exact velocity satisfies the equation, so subtracting the exact equation from the residual cancels $G$ and leaves

$$
\mu\,\frac1r\frac{\mathrm d}{\mathrm dr}\Big(r\,\frac{\mathrm de}{\mathrm dr}\Big) = \mathcal R(r), \qquad e(R) = u_\theta(R) .
$$

The error thus follows an equation of the same kind as the flow. It is driven by the residual inside the vessel and by the velocity that the network wrongly returns at the wall. To pass from the residual to the error, this equation has to be solved, which means integrating twice. Integration smooths. A residual that alternates quickly in sign largely cancels and leaves a small error, whereas a residual of one sign adds up.

The waves of §2 turn this into numbers. The wave $k$ with the height $a$ on the axis has a residual with the height $\mu\,a\,j_k^2/R^2$. Relative to the pressure gradient $G = 8\mu U/R^2$, this becomes

$$
\frac{\text{height of the residual}}{G} = \frac{j_k^2}{8}\cdot\frac{a}{U} .
$$

The viscosity, the radius, and the flow have disappeared. The factor $j_k^2/8$ is 0.72 for the first wave, 9.4 for the third, and 117 for the tenth.

**Four errors of the same height.** Each error is 5% of the mean velocity on the axis. The first wave leaves a residual of 3.6% of the pressure gradient, the third 47%, and the tenth 587%. The offset leaves none. The consequences for quantities of medical interest are different again. The first wave changes the flow rate by 2.2%, the tenth by 0.05%, and the offset by the full 5%. The wall shear stress shows the opposite order among the waves, because it depends on the slope at the wall: the first wave changes it by 1.6%, the tenth by 5.5%, and the offset not at all.

> **Calculation.** Residual of an error of 5%: First wave: 2.405² ÷ 8 = 0.723, times 5% = 3.6%; Third wave: 8.654² ÷ 8 = 9.36, times 5% = 47%; Tenth wave: 30.635² ÷ 8 = 117.3, times 5% = 587%; Offset: its derivatives are zero, so the residual is 0%

> **Calculation.** Flow rate and wall shear stress: Flow rate, relative: 2 × 5% × \|J₁(j)\| ÷ j; First wave: 2 × 5% × 0.519 ÷ 2.405 = 2.16%; Third wave: 2 × 5% × 0.271 ÷ 8.654 = 0.31%; Tenth wave: 2 × 5% × 0.144 ÷ 30.635 = 0.05%; Wall shear stress, relative: 5% × j × \|J₁(j)\| ÷ 4; First wave: 5% × 2.405 × 0.519 ÷ 4 = 1.6%; Third wave: 5% × 8.654 × 0.271 ÷ 4 = 2.9%; Tenth wave: 5% × 30.635 × 0.144 ÷ 4 = 5.5%

| Error, 5% of the mean velocity on the axis | Residual on the axis, % of the pressure gradient | Error of the flow rate | Error of the wall shear stress |
|:-------------------------------------------|-------------------------------------------------:|-----------------------:|-------------------------------:|
| First wave                                 |                                              3.6 |                   2.2% |                           1.6% |
| Third wave                                 |                                               47 |                   0.3% |                           2.9% |
| Tenth wave                                 |                                              587 |                  0.05% |                           5.5% |
| Offset                                     |                                                0 |                     5% |                             0% |

Four errors of the same height in the artery, and what the residual shows of them. Sizes without sign.

The calculation can be read in the other direction, which is the one needed in practice. Suppose that a residual of 3.6% is reported and nothing else. If it has the shape of the first wave, the velocity on the axis is wrong by 5%. If it has the shape of the tenth, the velocity is wrong by only 0.03%. Figure 3 shows all ten waves. The residual therefore does not determine the error. Among the waves, the first hides the largest error behind a given residual.

> **Calculation.** Error behind a residual of 3.6%: First wave: 3.6% ÷ 0.723 = 5.0%; Tenth wave: 3.6% ÷ 117.3 = 0.03%

**Figure 3.** The same residual can belong to very different errors. Each point is one wave, from the first to the tenth. Its residual is plotted to the right and its error upwards, both by their height on the axis and on logarithmic scales. At first all ten waves have the same residual, 3.6% of the pressure gradient, and their errors range from 5% to 0.03%. The line marks the largest error that a single wave can have for a given residual. For an error of any other shape it is a limit only if both are taken as root mean squares over the cross-section. The point at the left edge is an offset, whose residual is zero. *Try:* switch to ten waves with the same error, and read their residuals. *Simplified:* steady flow in a round tube, where all of this can be calculated exactly.

The first wave also yields a bound for an error of any shape, provided that residual and error are both measured as averages. Let $\|\cdot\|$ be the root mean square over the cross-section. Then

$$
\frac{\|e\|}{U} \;\le\; 1.39\,\frac{\|\mathcal R\|}{G} \;+\; \frac{|u_\theta(R)|}{U} .
$$

The number 1.39 is $8/j_1^2$, the reciprocal of the factor of the first wave, rounded up so that the bound remains valid. The second term covers the offset. For the values on the axis the bound does not hold: a residual of 1% of the pressure gradient that is the same everywhere belongs to an error of 1% of the flow itself, which is 2% of the mean velocity on the axis. Properties of this kind are called stability estimates: a small residual implies a small error, with a constant that belongs to the equation and not to the network.

> **Calculation.** Constant of the bound: 8 ÷ 2.405² = 1.383, rounded up to 1.39

Three things are thus required before an error can be derived from a residual: the residual over the whole domain and not only at the collocation points, the error at the wall, and the constant. For the artery the constant is harmless. For other equations it can be large, can grow with time, or may not exist, which the Research part describes.

**To remember.** A residual limits the error only together with the constant of the equation and the error at the boundary. If a paper reports a residual alone, ask for the other two.

### The bound in trained networks

The first requirement, the residual over the whole domain, is less simple than it appears. For the round artery it depends on what the network receives as its input.

**Our run.** Two sets of ten networks were trained on the equation with the correct wall, with known viscosity and pressure gradient and without measurements. The first set receives the position $r$, as in §3. The second receives its square, $r^2$. Everything else is the same, including the 64 collocation points, the starting weights, and the 20,000 steps.

| Residual averaged over                  | Input $r$ |   Input $r^2$ |
|:----------------------------------------|--------------:|----------------:|
| The 64 training points                  |  0.02 to 0.07 |   0.005 to 0.06 |
| 1,000 points                            |    0.3 to 1.0 |   0.005 to 0.06 |
| 100,000 points                          |    0.7 to 2.5 |   0.005 to 0.06 |
| **Largest error that the bound allows** |      no limit |   0.007 to 0.08 |
| **Actual error of the velocity**        |  0.05 to 0.19 | 0.0001 to 0.004 |

Smallest and largest value among the ten networks of each set, root mean square. Residuals in per cent of the pressure gradient, errors in per cent of the mean velocity.

The two sets differ on the axis. The exact profile is flat there, so its slope is zero. A network that receives $r$ can have another slope, and all ten had one. It was small, between 0.03 and 0.09 mean velocities per radius, whereas the slope of the exact profile at the wall is 4 in this unit. The friction term, however, contains the slope divided by $r$. Close to the axis the residual therefore grows without limit.

The training hardly notices this, because the innermost of the 64 points lies at 9% of the radius. A finer set has points closer to the axis, and the averaged residual rises with each refinement, as the table shows. Over the whole cross-section the average is infinite. The bound is still true, but it allows any error and thus says nothing about these networks.

A network that receives $r^2$ has the slope zero on the axis, whatever its weights are. Its residual is nearly the same at 64, 1,000, and 100,000 points, so we take it as an estimate of the average that the bound requires. Such agreement is strong evidence but no proof, because every set of points is finite. With this estimate the bound allows errors of at most about 0.08%, and the actual errors were 22 to 69 times smaller. The bound agrees with the runs and is cautious, as a worst case must be. The networks with $r^2$ were also the more accurate ones in these runs: the worst of them had an error 14 times smaller than the best network with $r$. This advantage cannot be transferred to other flows without a test, because the exact profile of this example is simply a straight line in $r^2$.

> **Calculation.** The bound for the ten networks with the input r²: Residual: 0.0054% to 0.059% of the pressure gradient, alike at 64, 1,000, and 100,000 points; In a single network it changes by at most 1.2% from 64 to 100,000 points, and by less than 0.1% from 1,000 to 1,000,000; Bound: 8 ÷ 2.405² × residual + velocity at the wall (about 0.0001% at most) = 0.0075% to 0.082% of the mean velocity; Actual errors: 0.00013% to 0.0038%; Bound ÷ error: 22 to 69

> **Calculation.** Error with the two inputs: Smallest error with the input r: 0.054%; Largest error with the input r²: 0.0038%; Ratio: 14

**To remember.** Calculate the residual with several numbers of points before inserting it into a bound. If the value keeps rising, look for a place, such as the axis, where the network can violate a property of the exact solution, and build this property into its input.

### A wall in the wrong place

The bound compares the network with the exact solution of the problem *as it was stated*. If the statement itself is wrong and no measurement contradicts it, the loss cannot show it. For an artery the most likely fault of this kind is the position of the wall, which is read from an image.

If the wall is drawn at 3.9 mm and not at 4.0 mm, the network is trained to be zero at 3.9 mm. The profile that satisfies the equation there is the correct parabola minus a constant, 9.9% of the mean velocity. The equation loss and the wall loss of this profile are both exactly zero.

> **Calculation.** Profile with the wall at 3.9 mm: 3.9 ÷ 4.0 = 0.975; The velocity is lower by 2 × (1 − 0.975²) = 0.099 times the mean velocity, or 9.9%

**Our run.** The forward problem, with known viscosity and pressure gradient and without measurements, was given to three groups of ten networks, all with the input $r^2$. The first group is the second set above, trained with the wall at the correct position. The second was trained without any wall loss, and the third with the wall at 3.9 mm.

| Wall loss                | Residual at new points, % of the pressure gradient | Error of the velocity, % of the mean velocity |
|:-------------------------|---------------------------------------------------:|----------------------------------------------:|
| Wall at 4.0 mm (correct) |                                      0.005 to 0.06 |                               0.0001 to 0.004 |
| No wall loss             |                                      0.003 to 0.04 |                                      13 to 68 |
| Wall at 3.9 mm           |                                      0.006 to 0.06 |                                           9.9 |

Smallest and largest value among ten networks in each group. Root mean square over the cross-section, in the third group up to 3.9 mm.

The residuals of the three groups cannot be told apart. The errors of the second and the third group, however, are more than 2,600 times as large as those of the first. Without a wall loss, the equation is satisfied by the parabola plus any constant, and each of the ten networks ended at another constant. Its size is arbitrary: ten networks with the input $r$ and without a wall loss were wrong by 305% to 463%. In all other respects the three groups with the input $r$ led to the same conclusion.

> **Calculation.** Errors of the three groups: Largest error with the correct wall: 0.0038%; Smallest error of the two other groups: 9.9%; Ratio: 2,623

> **Calculation.** The three groups with the input r, residual at 1,000 points: Correct wall: residual 0.3% to 1.0%, error 0.05% to 0.19%; No wall loss: residual 0.1% to 0.7%, error 305% to 463%; Wall at 3.9 mm: residual 0.2% to 1.0%, error 9.7% to 9.8%

Figure 4 shows the 30 profiles. In the third group, all ten networks agree with each other, so repeating the training with other random weights would have strengthened the confidence in a wrong result.

**Figure 4.** Equally small residuals can belong to right and wrong velocities. The first panel shows the velocity profiles of the ten networks of one group (thin lines) and the exact profile (broad pale line). Beyond a wall drawn at 3.9 mm the profiles are dashed, because the networks were not trained there. The second panel shows the residual and the error of all 30 networks, with the selected group highlighted. *Try:* switch between the three groups. Their errors differ by orders of magnitude, and their residuals are equally small. *Simplified:* a forward problem with known constants, one artery, and one size of network, with the input $r^2$.

In an inverse problem, the measurements contradict the wrong wall, and the loss can react. How clearly it does so depends on what else is free to adapt.

**The same wall with measurements.** The ten networks of §3 were trained again, with the input $r$, on the same 40 noisy velocities, with viscosity and pressure gradient unknown, but with the wall at 3.9 mm. The velocity was then wrong by 4.4% to 4.7% of the mean velocity, less than half as much as without measurements. A part of the fault had moved into the estimated constant: the ratio of pressure gradient and viscosity became 7.5% to 10% too high, against 1.3% to 1.7% with the correct wall. The residual at 1,000 new points ranged from 0.1% to 11% of the pressure gradient that the network had found, and in four of the ten networks it was higher than in any network with the correct wall. The data loss increased from 0.0031 to between 0.0040 and 0.0043. This corresponds to a typical deviation from the measurements of 6.3% to 6.5% of the mean velocity and not of 5.6%. The wall loss increased at least twentyfold: the velocity at the drawn wall was 1.7% to 1.9% of the mean velocity, against 0.4% with the correct wall.

> **Calculation.** Ten networks with measurements and the wall at 3.9 mm: Error of the velocity over the whole cross-section, root mean square: 4.44% to 4.70% of the mean velocity; Ratio: 64,133 to 65,676 per metre and second, true value 59,683; Too high by 7.5% to 10.0%

> **Calculation.** Typical deviation from the 40 measurements used for training: Correct wall: √0.00309 = 5.6%; Wall at 3.9 mm: √0.00402 = 6.3% to √0.00426 = 6.5%

> **Calculation.** Velocity at the drawn wall, square root of the wall loss: Wall at 3.9 mm: √0.00029 = 1.7% to √0.00036 = 1.9%; Correct wall: at most √0.000014 = 0.4%; Smallest increase: 0.000288 ÷ 0.0000143 = 20 times

These increases are easy to see here, because a run with the correct wall is available for comparison. An investigator has only the higher values. If the noise is known to be 5%, a deviation of 6.3% from 40 measurements is suspicious. If it is not known, the size of the deviation alone cannot be distinguished from noise. The wall loss is a further hint, provided that it is reported separately. §6 examines what the size and the pattern of such deviations can show.

The effect can also be estimated without training. If the flow rate is measured and the pressure gradient is calculated from it, a radius that is 2.5% too small makes the pressure gradient 11% too large, because it depends on the fourth power of the radius. Lecture 4 §5 examines a wrong wall for networks that satisfy the wall condition exactly.

> **Calculation.** Pressure gradient from the flow rate, with a radius of 3.9 mm: The pressure gradient is proportional to the flow rate divided by the fourth power of the radius; 1 ÷ 0.975⁴ = 1.107, or 11% too high

**To remember.** The loss tests whether the network solves the stated problem, and it shows a wrong statement only as far as measurements contradict it. An unknown constant can absorb a large part of the contradiction. Vary the inputs that were read from an image, such as the position of the wall, and report how much the result changes.

### Three sources of error

The remaining question is why a trained network has a residual at all. The theory divides the total error into three parts [De Ryck and Mishra 2024, Section 3 Analysis].

- **Approximation.** A network of the given size may be unable to represent the solution with a smaller residual. A larger network or a better suited one reduces this part.
- **Points.** The loss is evaluated at a finite number of points and can be smaller there than elsewhere, as in the example with five points in §2. More points, or new ones during training, reduce this part.
- **Optimisation.** Training may stop at weights that are worse than the best ones for this network. More capacity or more points do not help here. Lecture 3 is about this part.

Two further errors lie outside this division, because they concern the problem and not its solution: noise in the measurements, and a wrong model, such as the wall at 3.9 mm.

Each part has its own test. If the residual at new points is much larger than at the training points, there were too few points, or the network violates a property of the exact solution at some place, as the networks with the input $r$ did on the axis. If both are large, the network or the optimiser is at fault, and a longer run or a larger network shows which. If both are small and an independent measurement disagrees, the model or the measurement has to be examined.

**To remember.** Locate the error before changing the network. Compare the residual at training points, the residual at new points, and an independent measurement, and change the part that this comparison identifies.

#### Derivation of the bound, and where it fails (research level)

**The constant of the artery.** Split the error into the offset $u_\theta(R)$ and a remainder $e_0$ that vanishes at the wall. The offset does not contribute to the residual, so $\mathcal R = \mu\,\Delta_r e_0$ with $\Delta_r = \frac1r\frac{\mathrm d}{\mathrm dr}\big(r\frac{\mathrm d}{\mathrm dr}\big)$. The Bessel functions $J_0(j_k r/R)$ are the eigenfunctions of $-\Delta_r$ with a zero at the wall. Their eigenvalues are $j_k^2/R^2$, and they are orthogonal with the weight $r$, which is the weight of the average over the cross-section. Expanding $e_0 = \sum_k a_k J_0(j_k r/R)$ gives $\mathcal R = -\mu\sum_k a_k (j_k^2/R^2)\,J_0(j_k r/R)$. Since $j_k \ge j_1$ for every $k$,

$$
\begin{aligned} \|\mathcal R\| \;&\ge\; \frac{\mu\, j_1^2}{R^2}\,\|e_0\| , \\ \text{so}\quad \|e\| \;&\le\; \frac{R^2}{\mu\, j_1^2}\,\|\mathcal R\| + |u_\theta(R)| . \end{aligned}
$$

Dividing by $U = GR^2/(8\mu)$ gives the form with $8/j_1^2 = 1.383$. Equality holds for the first wave alone.

The axis requires care. Multiplying the equation for $e_0$ by $r\,e_0$ and integrating by parts leaves the boundary term $r\,e_0\,e_0'$. It vanishes at the wall, and on the axis for every bounded slope, so the inequality holds for every smooth network. Its right side is finite only if $e_0'(0) = 0$. Otherwise $\mathcal R$ contains the part $\mu\,e_0'(0)/r$, and the integral of its square with the weight $r$ diverges like $\int \mathrm dr/r$. A single mean over $n$ points does not show this, because it is finite and grows only slowly. With $a$ for the slope on the axis in mean velocities per radius, the mean square of the residual relative to $G$ increases by about $a^2 \ln(10)/64$ for each tenfold increase of $n$, and the runs show this increase. With the input $q = r^2$ the friction term becomes $4\mu\,(u' + q\,u'')$, with derivatives with respect to $q$. It is bounded on the axis, and the slope $2r\,u'$ is zero there. The inequality is the Poincaré inequality for the disc, applied to the equation. The background module M9 §9 explains where the constant of the disc comes from, and M1 §4 treats bounds of this kind.

> **Calculation.** Growth of the residual with the number of points, network with the steepest slope on the axis: Slope: a = 0.0915 mean velocities per radius; Expected for each tenfold increase: a² × ln 10 ÷ 64 = 0.00030; Computed from 100,000 to 1,000,000 points: 2.99%² − 2.45%² = 0.00029

**Pulsating flow.** In a rigid tube with a developed profile, the unsteady equation is $\rho\,\partial_t u = G(t) + \mu\,\Delta_r u$. With the residual $\mathcal R = G + \mu\,\Delta_r u_\theta - \rho\,\partial_t u_\theta$, the error obeys $\rho\,\partial_t e = \mu\,\Delta_r e - \mathcal R$. For exact values at the wall, a bound that can be computed without the solution was given for linear evolution equations by Hillebrecht and Unger [Hillebrecht and Unger 2022, III-A Hard boundary constraints]:

$$
\begin{aligned} \|e(t)\| \;\le\;& M e^{\omega t}\,\|e(0)\| \\ &+ \int_0^t M e^{\omega (t-s)}\,\frac{\|\mathcal R(s)\|}{\rho}\,\mathrm ds . \end{aligned}
$$

The constants $M$ and $\omega$ belong to the equation. In several applications the constants can be calculated, and $\omega$ can be determined as the real part of the largest eigenvalue of the operator [Hillebrecht and Unger 2022, III-A Hard boundary constraints], here $-\mu j_1^2/(\rho R^2)$, and $M$ is 1 because the eigenfunctions are orthogonal.

For the artery $\omega$ is −1.19 per second. An error in the assumed starting velocity decays with a time constant of 0.84 s, about the duration of one heartbeat at 72 beats per minute, which is 0.83 s. After three beats, 5% of it remains. A constant residual of 1% of the pressure gradient leads in the long run to at most 1.39% error, the same number as in the steady case. For this flow the constant does not grow with time, and a starting value that is unknown can be replaced by calculating a few beats in advance.

> **Calculation.** Decay of a wrong start in the artery: Viscosity divided by density: 0.0035 ÷ 1060 = 3.30 × 10⁻⁶ m²/s; Rate: 3.30 × 10⁻⁶ × 2.405² ÷ 0.004² = 1.19 per second, so the time constant is 0.84 s; One beat: 60 s ÷ 72 = 0.83 s; After three beats, 2.5 s: exp(−1.19 × 2.5) = 0.05

**Constants that grow.** This good behaviour comes from the friction, which damps every error. For equations with a nonlinear source term, the constant in a published estimate contains a factor that increases exponentially with the duration [De Ryck and Mishra 2024, Section 5.1 Stability for forward problems]. The estimate then remains true but soon says little.

**Equations without a constant.** For the Hamilton–Jacobi–Bellman equation of optimal control, there is an example in which the integral of the $p$-th power of the residual is as small as desired, the final condition is met exactly, and the error is still as large as desired, for every $p$ up to a quarter of the dimension $d$ [De Ryck and Mishra 2024, Section 5.1 Stability for forward problems] (Wang et al. 2022b). The usual mean square, $p = 2$, is therefore affected from eight dimensions on. The remedy proposed is a loss that penalises the largest residual [Wang et al. 2022b, Abstract].

**Inverse problems.** Here the estimate usually depends on an assumption about the solution, such as a limit on its size, and is called conditional stability. The data and the equation then control the error only through a power smaller than one, or through a logarithm. For one inverse problem of the Poisson equation, the published bound on the whole domain is a negative power, below one, of the size of the logarithm of the combined residual of equation and data, with a constant that also depends on the network itself [De Ryck and Mishra 2024, Section 5.2 Stability for inverse problems]. If the combined residual falls from 0.01 to 0.0001, a hundredfold, such a bound improves by less than a factor of two, provided that the constant stays the same.

> **Calculation.** A bound with the logarithm of the residual: Size of the logarithm: 4.6 at 0.01 and 9.2 at 0.0001, twice as large; Bound: divided by 2 to a power between 0 and 1, so by less than 2

**To remember.** The bound of the artery cannot be carried over to another equation. Before quoting a bound, find out whether its constant is known, whether it grows with time, and whether it needs assumptions about the solution.

## 6. Error without a reference

**In short.** In a real application the exact solution is unknown, and the error has to be judged by indirect checks. Each check sees some faults and misses others. New collocation points reveal too few points but not a wrong wall. Measurements can reveal a wrong wall in two ways. The size of their deviations from the network can be compared with the noise, if the noise is known from elsewhere. The deviations can also be plotted against the position, where a trend is a sign of a fault even if the noise is unknown. Neither shows which fault it is. Solving the equation again with the estimated constants shows whether network and constants belong together. Agreement between several trainings shows only that the training is repeatable. A convincing report combines checks that fail for different reasons.

All errors in §3 and §5 were calculated with the exact solution. For a real vessel there is none, and a bound with a known constant is rarely available either. What remains are checks, each of which compares the result with something that did not enter the training. The artery allows us to examine the checks themselves, because here the truth is known.

**The residual at new points.** This check costs almost nothing and should always be made. In the constructed example with five collocation points (see §2) it exposes the hidden wave at once. It does not expose the wall at 3.9 mm, since the residual is small everywhere in that case (see §5).

**Withheld measurements.** A part of the measurements is kept out of the training and is then compared with the network. This check can also reveal a wrong equation or a wrong wall. The deviations, measured value minus network, have to be examined for two things, their size and their pattern.

*Size.* The deviations are compared with the noise. An error far below the noise remains invisible.

In the run of §3, 40 further velocities were withheld. The ten networks deviate from them by 5.3% of the mean velocity (root mean square). The exact solution deviates from them by 5.2%. The remaining error of the networks, 1.7%, is almost invisible beside the noise. The wall at 3.9 mm would be detected in the networks of §5 that were trained without measurements. There it lowers every velocity by about 10% of the mean velocity, and the mean of 40 deviations is uncertain by only 0.8%.

> **Calculation.** Deviation from the 40 withheld velocities, root mean square: Ten networks: 5.28% to 5.30% of the mean velocity; Exact solution: 5.20%, which is the noise of these 40 values

> **Calculation.** Detecting a common deviation with 40 noisy values: Uncertainty of their mean: 5% ÷ √40 = 0.8%; Wall at 3.9 mm: 9.9%, about 12 times as large

A network that was trained on measurements has partly adapted to them, and the fault is harder to see. With the wall at 3.9 mm, the networks of §5 have an error of 4.4% to 4.7%. Together with a noise of 5%, this gives deviations of about 7%. Whether 7% is too much can be judged only with a noise level known from elsewhere, for example from repeated measurements at one place. It cannot be judged by a comparison with the training measurements, because they contradict the wrong wall in the same way and deviate from the network by a similar amount. We tested this in further runs of our own, with ten networks for each wall. Their size and training were those of §3, but each network had its own 40 measurements with a noise of 5%, and each was compared with many new sets of withheld values. The size of 40 withheld deviations revealed the wrong wall in 76% of the sets if the noise was known. If the noise was taken from the training measurements, it did so in 5%, no more often than a false alarm.

> **Calculation.** Error and noise together, if they are independent: √(5² + 4.4²) = 6.7% to √(5² + 4.7²) = 6.9%

> **Calculation.** Share of the sets of 40 withheld values that are reported, by their size, noise of 5%: Noise known: 76% with the wall at 3.9 mm, 6% with the correct wall; Noise taken from the training values: 5% with the wall at 3.9 mm, 7% with the correct wall

*Pattern.* The deviations are plotted against the position in the vessel. Independent noise scatters around zero everywhere. A wall that is drawn too far inside leaves a trend: near the wall the measured velocities lie mostly above the network, and towards the middle mostly below it. The noise does not have to be known for this, because the scatter around the trend shows how large it is.

**The trend in the artery.** In the same networks, with a noise of 5% and the wall at 3.9 mm, a test for a trend reported a fault in 96% of the sets of 40 withheld values. Even the 40 training values showed the trend, in all ten networks. With the correct wall, the test gave a false alarm in 6% of the withheld sets and in none of the ten networks. With a noise of 10%, the trend was found in only 47% of the withheld sets and in six of ten networks.

> **Calculation.** Share of the sets of 40 withheld values that are reported, by their trend: Noise of 5%: 96% with the wall at 3.9 mm, 6% with the correct wall; Noise of 10%: 47% with the wall at 3.9 mm, 6% with the correct wall; The 40 training values, noise of 5%: 10 of 10 networks with the wall at 3.9 mm, 0 of 10 with the correct wall; The 40 training values, noise of 10%: 6 of 10 and 0 of 10

Both ways have limits.

- **More noise hides both.** The absence of a trend is therefore no proof that the wall is right.
- **A trend does not say what is wrong.** If the instrument adds the same small velocity to every value, a trend can appear although the wall is right.
- **A common factor shows in neither if the constants are unknown.** If the angle of the ultrasound beam is wrong, all velocities are scaled by the same factor. The constants absorb it, and the withheld values, which share it, agree with the wrong result.
- **A weak trend can come from the network itself.** Its remaining error also varies with the position. In the networks of §3, which had the correct wall, 40 withheld values showed a trend in 23% of the sets, and more values make even a small error visible.

How the size and the trend were tested

For each setting ten networks were trained on 40 measurements, and 10,000 sets of new withheld values were drawn for each network. The limits were set so that pure noise exceeds them in 5% of the sets. For 40 values and a known noise of 5%, the limit for the size is a deviation of 5.9%. The noise has to be known well for this, since the limit is not far above it. For the trend, a straight line in the squared radius is fitted to the deviations, and its slope is compared with the scatter around the line.

> **Calculation.** Limit for 40 values and a known noise of 5%: 95% point of chi-squared with 40 degrees of freedom: 55.76; 5% × √(55.76 ÷ 40) = 5.9%

| Networks                                | Wall    | Size, noise known | Size, noise from the training values | Trend | Trend in the 40 training values |
|:----------------------------------------|:--------|------------------:|-------------------------------------:|------:|--------------------------------:|
| Noise of 5%, own set for each           | correct |                6% |                                   7% |    6% |                         0 of 10 |
| Noise of 5%, own set for each           | 3.9 mm  |               76% |                                   5% |   96% |                        10 of 10 |
| Noise of 5%, one common set (§3 and §5) | correct |               13% |                                   0% |   23% |                         0 of 10 |
| Noise of 5%, one common set (§3 and §5) | 3.9 mm  |               88% |                                   1% |  100% |                        10 of 10 |
| Noise of 10%, own set for each          | correct |                6% |                                   7% |    6% |                         0 of 10 |
| Noise of 10%, own set for each          | 3.9 mm  |               21% |                                   7% |   47% |                         6 of 10 |

Share of the sets of 40 withheld values in which a fault is reported, mean of ten networks. The last column counts networks. With the correct wall, a report is a false alarm or shows the small error of the network itself.

The networks with noise of their own have velocity errors of 3.7% to 4.6% with the wrong wall and a noise of 5%, slightly less than those of §5. Single networks differ. With a noise of 5% and the wall at 3.9 mm, the size showed the fault in 66% to 88% of the sets if the noise was known, and the trend in 83% to 99%. With a noise of 10% these ranges are 14% to 35% and 30% to 66%. With a noise of 5% that is estimated from the training values, the correct wall was reported in none of the sets for some networks and in 40% of them for another.

More values help against a stronger noise. With 10% noise and 400 withheld values, the trend was found in nearly all sets and the size showed the fault in 73%. They also reveal the error of the network. The networks of §3 have the correct wall and an error of 1.7%. The trend was reported for them in 23% of the sets of 40 values and in 98% of the sets of 400.

> **Calculation.** More withheld values, noise of 10%, wall at 3.9 mm: 100 values: 35% by size with known noise, 82% by trend; 400 values: 73% by size with known noise, 100% by trend

> **Calculation.** Trend in the networks of §3, correct wall: 40 withheld values: reported in 23% of the sets; 400 withheld values: reported in 98% of the sets; 40 training values: 0 of 10 networks

For systematic errors of the measurements, the exact profile was fitted in place of a network. A constant 5% of the mean velocity, added to every value, gave a trend in 73% of the sets. A common factor of 1.05 gave one in 8%, about as often as measurements without a systematic error.

> **Calculation.** Trend with the correct wall and a systematic error of the measurements, exact profile fitted to 40 values: 5% of the mean velocity added to every value: reported in 73% of the sets of 40 withheld values; Every value multiplied by 1.05: reported in 8% of the sets of 40 withheld values; No systematic error: reported in 7% of the sets of 40 withheld values

All these shares hold for independent noise, for places spread over the whole cross-section up to the wall, and for this fault.

**To remember.** Before relying on such a test, apply it to synthetic data with the correct wall and with a wrong one. This shows how often it gives a false alarm and which size of fault it can find with the available measurements.

Withheld measurements are sometimes also used to decide when to stop the training. This failed in the comparison cited in §3, for Burgers’ equation in one dimension with synthetic data and strong noise. In the training histories that the authors show, the model passed its best state and became worse, and the validation loss did not show when [Jekic et al. 2025, Section 4.1 1D Burgers’ equation, ‘4.1.2 Results, 1D Burgers’ equation’].

**Solving again.** The estimated constants are inserted into a classical solver, and its solution is compared with the network. In a joint training the network and the constants can compensate for each other’s errors, and this check separates them. It requires a solver for the problem, but only for a single solution. §7 contains an example in which the two differ by a factor of two.

**Another physical quantity.** The estimate is compared with a quantity that was not used, such as the total flow measured further along the vessel. A related check without a new measurement is the balance of forces on a section of the vessel: for the artery, the pressure gradient times the area has to equal the friction on the wall. A network that is trained point by point does not satisfy such totals automatically. Since the balance follows from the equation, it cannot reveal a wrong wall or an undetermined constant.

**A problem with a known solution.** The whole program is run on synthetic data of the same kind, with a similar geometry and similar noise, as in this lecture. This detects faults in the code and unidentifiable constants. It cannot detect that the equation is wrong for the real vessel.

**Repeated training.** Several networks with different random starting values show how well the training converges. As §3 and §5 have demonstrated, their agreement is not evidence of accuracy, since all of them share the data, the equation, and the wall.

| Check                         | Too few points                   | Constant not determined                              | Wall in the wrong place                                                | Shared error of all measurements                              |
|:------------------------------|:---------------------------------|:-----------------------------------------------------|:-----------------------------------------------------------------------|:--------------------------------------------------------------|
| Residual at new points        | detects                          | misses                                               | misses                                                                 | misses                                                        |
| Withheld measurements         | detects if larger than the noise | misses                                               | often, by a trend, or by the size if the noise is known from elsewhere | misses a common factor, an added constant can show as a trend |
| Solving again                 | detects                          | misses                                               | misses                                                                 | misses                                                        |
| Another physical quantity     | sometimes                        | detects if it contains the missing combination       | often                                                                  | detects if measured independently                             |
| Problem with a known solution | detects                          | detects                                              | misses                                                                 | misses                                                        |
| Repeated training             | sometimes                        | detects if the constants start from different values | misses                                                                 | misses                                                        |

What each check can detect. Our own summary, from the examples of this lecture.

No row of the table is complete. If the constants are unknown, only the measurement of another physical quantity can detect a factor that all measurements share, and it is also the most expensive check. This is the reason why studies of blood pressure from ultrasound need a measured pressure for comparison, and why the quality of that measurement matters as much as that of the method.

**To remember.** Report at least one check that uses the equation only, such as the residual at new points, and one that uses a measurement kept out of the training. Compare the size of the deviations with a noise level known from elsewhere, because the fit itself cannot supply it. Also plot them against the position, because a trend can show a fault that the size alone may hide. State which faults neither check would have shown.

## 7. Pressure from ultrasound of an artery

**In short.** One method, described in a preprint, infers the pressure in an artery from its area and the velocity of the blood, measured at a single place. In a simulated aorta its mean pressure error was 0.28%, against 21% for an ordinary PINN. A formula that uses only the inputs of the method, without any network, would reach roughly 0.3% to 0.5% at the measured place by our estimate, which assumes a pulse pressure of 30 to 50 mmHg because the study does not state it. The constants of the vessel wall were recovered less well, with errors of 13% and 21%. In three volunteers the pressure differed by 4.9% to 6.5% from a reference that had itself been scaled to an arm cuff.

The previous sections used an example made for the purpose. A study from the literature shows the same questions on a problem closer to practice: the pressure in an artery is sought, only area and velocity are measured, and constants of the wall are unknown. It is an arXiv preprint, and its authors test their own method (Bertaglia and Cabini 2026).

### The method and its inputs

The model is one-dimensional. It describes the area of the vessel, the mean velocity, and the pressure as functions of the time and the position along the vessel. Two equations state the conservation of mass and the balance of momentum. Unlike the equation of our artery, this balance contains no friction of the blood. The authors neglect it [Bertaglia and Cabini 2026, Section 2.1 Multiscale viscoelastic blood flow model], because they regard its effect in their cases as negligible beside the damping by the wall. A third equation connects the pressure with the area through the wall, which is elastic and also reacts with a delay. Its behaviour is described by a stiffness $E_0$ for sudden changes, a lower stiffness $E_\infty$ for slow ones, and a relaxation time $\tau_r$ in which the wall passes from one to the other. The background module M5 §13 explains such vessel models, and M6 §9 this kind of wall.

The networks receive area and velocity at a single place along the vessel [Bertaglia and Cabini 2026, Section 2.4 APNN implementation and validation datasets, ‘2.4.1 APNN architecture and tra…], and pressure, $E_0$, and $\tau_r$ are to be found. No conditions at the ends of the vessel [Bertaglia and Cabini 2026, Section 2.3 APNN applied to blood flow modeling] are imposed. Several things are, however, given.

- **The diastolic pressure**, which fixes the level [Bertaglia and Cabini 2026, Section 2.3 APNN applied to blood flow modeling] that the equations leave open (see §3).
- **The slow stiffness** $E_\infty$, calculated from a wave speed [Bertaglia and Cabini 2026, Section 2.1 Multiscale viscoelastic blood flow model, ‘2.1.1 Viscoelastic parameters cali…] that is itself taken from measurements or the literature [Bertaglia and Cabini 2026, Section 2.1 Multiscale viscoelastic blood flow model, ‘2.1.1 Viscoelastic parameters cali…].
- **The geometry**, that is, the radius of the unloaded vessel and the thickness of its wall.

Two versions are compared. The ordinary PINN uses the wall equation in its usual form. The other is called asymptotic-preserving. In it, the wall equation is multiplied by the relaxation time. Both have the same solutions, but when $\tau_r$ is small, the multiplied form continuously becomes the law of an elastic wall, in which the pressure follows directly from the area. This is an instance of the lesson of §2 and §4: forms with the same solutions can give very different losses.

The first test uses a simulated aorta: one vessel, calculated by a classical solver with 12 cells [Bertaglia and Cabini 2026, Table 1] from the same equations that the networks are trained on. By the terms of §1 it tests the method and not the model.

**To remember.** List what a method was given before judging what it inferred. Here the level of the pressure, the slow stiffness, and the geometry were given. Together with the measured area, these already determine most of the pressure in the simulated aorta.

### Pressure against a simple baseline

At the measured place, the asymptotic-preserving network has a mean relative error of 0.28% [Bertaglia and Cabini 2026, Table 3] for the pressure, and the ordinary PINN one of 21.12% [Bertaglia and Cabini 2026, Table 3]. Both reproduce the area and the velocity well. The case is thus an example of a good fit with a wrong hidden field: the ordinary network matches the measured area within 0.03%, and its pressure curve has a visibly lower amplitude [Bertaglia and Cabini 2026, Section 3.1 Synthetic data tests results] than the reference.

A comparison of two networks does not show how difficult the problem is. The study contains no simpler method, so we estimate one. The given quantities define an elastic law, which turns each measured area into a pressure without any training. It neglects only the delay of the wall. With the constants of the simulated aorta, this neglect is equivalent to a shift in time by about 3 ms, in a heartbeat of 950 ms. The mean error that results depends on the range of the pressure during the beat, which the paper does not state. For assumed ranges of 30 to 50 mmHg it is 0.25% to 0.39%. An area error like that of the networks adds a little less than 0.1%.

> **Calculation.** Delay between the pressure and the elastic law: 0.009 s × (0.727 ÷ 0.533 − 1) = 0.0033 s, or 3.3 ms; One beat at 63 beats per minute: 60 ÷ 63 = 0.952 s

> **Calculation.** Mean relative error of the elastic law: Diastolic pressure: 9.467 kPa = 71 mmHg; Pulse pressure 30 mmHg: mean change 2 × 30 ÷ 0.952 = 63 mmHg/s, times 0.003276 s = 0.206 mmHg, divided by a mean pressure of 81 mmHg = 0.25%; Pulse pressure 50 mmHg: mean change 2 × 50 ÷ 0.952 = 105 mmHg/s, times 0.003276 s = 0.344 mmHg, divided by a mean pressure of 88 mmHg = 0.39%

Under these assumptions, the elastic law alone would reach roughly the same accuracy as the better network. The area of this simulated aorta follows the pressure with so little delay that there is hardly anything left to learn at the measured place. A second comparison puts the ordinary PINN into perspective. The constant diastolic pressure, assumed for the entire beat, would have an error of 12% to 19% under the same assumptions. An error of 21% is no better than that. Figure 5 places the results side by side.

> **Calculation.** Error of a constant diastolic pressure: Pulse pressure 30 mmHg: the mean pressure is one third of it higher, 10.0 ÷ 81 = 12%; Pulse pressure 50 mmHg: the mean pressure is one third of it higher, 16.7 ÷ 88 = 19%

**Figure 5.** A good pressure needs a comparison. The points show the mean relative error of the pressure in the simulated aorta at the measured place, on a logarithmic scale: the two networks of the study, and two estimates of ours that use no network. The second view shows the errors of the two wall constants. *Try:* change the assumed pulse pressure, which the paper does not state, and see that the elastic law stays close to the better network and the constant pressure close to the ordinary one. *Simplified:* the two baselines assume a pressure that rises and falls once per beat, and a small delay of the wall.

Two points should be added in fairness. The baseline yields the pressure only where the area is measured. The network also returns area, velocity, and pressure along the rest of the vessel, where it had no measurements, with an error of 0.26% for the pressure [Bertaglia and Cabini 2026, Table 3] over the whole domain. And the estimate is ours, made with stated assumptions and not with the authors’ data. It shows that the comparison is needed, not that the method has no advantage.

**To remember.** Compare an inferred quantity with the value that the given inputs yield without a network. If the two errors are similar, the study has not yet shown what the training adds.

### Wall constants and three volunteers

The two wall constants are a more demanding test, because no simple formula yields them. The better network estimated $E_0$ and $\tau_r$ with errors of 12.73% and 20.84% [Bertaglia and Cabini 2026, Section 3.1 Synthetic data tests results]. For the ordinary PINN the errors were 89% and almost 70,000% [Bertaglia and Cabini 2026, Section 3.1 Synthetic data tests results]. An excellent pressure and mediocre constants thus occur in the same run, and §3 suggests why. When the delay is short, the pressure depends on the two constants mainly through the product $\tau_r\,(E_0 - E_\infty)$. This combination is what the pressure curve contains, and even it enters only as a correction of a few tenths of a per cent. That is our reading, and the authors name practical identifiability as a subject for future work [Bertaglia and Cabini 2026, Section 4 Conclusions].

The authors also made the check called solving again in §6. They inserted the constants of the better network into the classical solver and obtained a pressure error of 0.59% [Bertaglia and Cabini 2026, Section 3.1 Synthetic data tests results, ‘Effect of parameter-identification error on th…], twice that of the network. This solver had also produced the reference [Bertaglia and Cabini 2026, Section 2.4 APNN implementation and validation datasets, ‘Effect of parameter-identificat…], so the check shows the effect of the constants and not the error of the model. As a possible explanation they suggest that the network can partly compensate [Bertaglia and Cabini 2026, Section 3.1 Synthetic data tests results, ‘Effect of parameter-identification error on th…] for the errors of the constants. An error reported for the network is therefore not the error of the model with the estimated constants.

The second test used the common carotid arteries of three healthy volunteers, with area and velocity from ultrasound. The pressure differed from the reference by 4.90%, 6.46%, and 5.71% [Bertaglia and Cabini 2026, Section 3.2 In vivo data tests results]. Three properties of this comparison limit what it shows.

- **The reference is calibrated.** It was recorded with a pen pressed on the neck (applanation tonometry), which gives the shape of the pressure curve in arbitrary units. Its maximum and minimum were set to the systolic and diastolic pressures of an arm cuff [Bertaglia and Cabini 2026, Section 2.4 APNN implementation and validation datasets, ‘Internal pressure’]. It is not a pressure measured inside the carotid artery. The authors justify the scaling with a mean and a diastolic pressure that are similar along the arteries [Bertaglia and Cabini 2026, Section 2.4 APNN implementation and validation datasets, ‘Internal pressure’]. This argument does not cover the systolic pressure, to which the maximum was set. The network received the diastolic pressure as a known input [Bertaglia and Cabini 2026, Section 2.3 APNN applied to blood flow modeling], so it did not infer the lowest value of the curve.
- **It was aligned in time.** The pressure curve was shifted until it matched the area curve best [Bertaglia and Cabini 2026, Section 2.4 APNN implementation and validation datasets, ‘Internal pressure’]. A delay between the two, which is the effect of the relaxation time, is thereby partly removed from the reference. The area curve is also what the network was trained on, so the reference is not independent of its input. Velocity and pressure were averaged over several beats [Bertaglia and Cabini 2026, Section 2.4 APNN implementation and validation datasets, ‘Internal pressure’], and the area comes from a single one.
- **The stiffness is only partly individual.** The table of the vessels lists the same wall thickness [Bertaglia and Cabini 2026, Table 2] and the same wave speed for all three persons, so that their slow stiffnesses differ only through the measured radius. The slow stiffness depends on the square of the wave speed, so a true speed that is 10% higher means a stiffness 21% higher, and with the elastic law the calculated range of the pressure changes in the same proportion. [Calculation: Stiffness from the wave speed: 1.10² = 1.21, or 21% higher]

For the volunteers, the reference values of the wall constants are estimates as well, and the authors state that they do not represent exact ground truth [Bertaglia and Cabini 2026, Section 3.2 In vivo data tests results]. The study therefore shows that the method runs on real recordings and returns plausible pressures. Whether it is accurate enough for a medical decision would require more persons, individual stiffnesses, and a pressure measured inside the vessel.

**To remember.** Judge each inferred quantity by its own reference, and ask how that reference was obtained. A pressure close to a calibrated curve is agreement with the calibration as much as with the artery.

## 8. Summary

**In short.** A PINN is trained to leave a small residual in the equation, at the wall, and against the data. The residual can be computed and the error cannot. For the artery the two are linked by a known constant, but only if the wall is right. Which unknown constants can be found is decided by the equation and the kind of measurement. A result becomes convincing through checks that fail for different reasons, and through comparison with what the given inputs yield alone.

- **The composite loss.** The loss adds the residual at collocation points, the velocity at the wall, and the difference from the measurements. Each term sees a different error. Report each one separately, and compute the residual again at points that were not used in training.
- **Unknown parameters.** The steady velocity in an artery fixes only the pressure gradient divided by the viscosity. Ten networks in our run found this ratio within 2% of the truth and ten different viscosities. Look for such combinations before training, and choose the additional measurement that separates them.
- **Forms of the residual.** The strong, the weak, and the variational form have the same solution when it is smooth. They need different derivatives and weight errors differently, so their values cannot be compared.
- **Residual and error.** The error is the residual after two integrations, plus the error at the wall. In the artery an error of 5% can leave a residual of 3.6%, of almost 600%, or of zero. The bound, 1.39 times the relative residual plus the relative error at the wall, holds for root mean squares over the cross-section, and for this flow and this geometry only. In our runs it could be applied to networks that receive $r^2$, but not to those that receive $r$, whose residual has no finite average up to the axis.
- **A wrong statement of the problem.** In a forward problem without measurements, a wall drawn 0.1 mm too far inside gives the same small loss and a velocity that is wrong by 10%. With measurements a part of the fault moves into the estimated constant: in our runs the ratio was 7.5% to 10% too high, the velocity was still wrong by more than 4%, and the data loss rose by about a third.
- **Checks without a reference.** New points, withheld measurements, solving again, and a further physical quantity each detect other faults. The deviations of measurements from the network are judged by their size, for which the noise has to be known from elsewhere, and by their pattern. A trend across the vessel is a sign of a fault even if the noise is unknown, but it does not show which fault. Agreement between repeated trainings shows convergence, not accuracy.
- **The case from the literature.** In a simulated aorta, an asymptotic-preserving network inferred the pressure within 0.3%. By our estimate, which assumes a pulse pressure of 30 to 50 mmHg, the elastic law with the same inputs would do about as well at the measured place. The two wall constants were wrong by 13% and 21%.

A small loss is thus the beginning of an evaluation and not its result. What the network can tell about an artery is limited by the equation, by the measurements, and by the inputs that were taken as given.

## 9. Open questions

- **Can the error of a PINN be bounded for flow in a real artery?** Computable bounds exist for linear equations, and their authors treat nonlinear ones only approximately [Hillebrecht and Unger 2022, VI Discussion]. For the Navier–Stokes equations in a branching vessel with an uncertain wall, no bound of practical size is known to us.
- **Which constants of the vessel wall can area and velocity determine?** In the study of §7 two constants were recovered only roughly from data without a model error. A calculation of what the data determine at best, before any network is trained, would show whether the method or the measurement is the limit. Lecture 5 introduces the tools.
- **When should the training be stopped if the data are noisy?** For Burgers’ equation with strong noise, the withheld data did not show the best moment (§6). The authors of that comparison call for new criteria for stopping [Jekic et al. 2025, Section 1.1 Contributions and outline].
- **What does the network add to simple formulas?** Studies of inferred pressure should report a baseline that uses the same inputs without training. We estimated one for a single study. Whether the advantage of the networks lies in the places without measurements remains to be tested.

## 10. Check yourself

**One question.** The velocity of a network is too high by the same amount everywhere in the artery. What does the residual of the equation show?

Answer

Nothing. The equation contains only derivatives of the velocity across the vessel, and a constant does not change them. The error appears at the wall, where the velocity should be zero, if the wall is drawn in the right place, or in a comparison with measurements.

**Explain**

1.  A network satisfies the equation of the artery at every point, exactly. Why can its velocity still be wrong everywhere?
2.  Why does an error with many oscillations produce a large residual, although the error itself is small?

**Estimate**

3.  The velocity error of a network has the shape of the second wave ($j_2 = 5.52$), with a height of 2% of the mean velocity on the axis. How large is the residual on the axis, in per cent of the pressure gradient?
4.  Consider the flow between two parallel plates at the distance $H$, with $\mu\,u'' + G = 0$ and $u = 0$ at both plates. The mean velocity is $U = GH^2/(12\mu)$. The error is $a\sin(k\pi y/H)$, which has $k$ half waves between the plates. Derive the residual relative to $G$ for $a$ equal to 5% of $U$, for $k = 1$ and $k = 3$. What is the constant of the bound here?
5.  In the artery, the radius was read from the image as 4.2 mm, although it is 4.0 mm. The viscosity and the pressure gradient are known. By how much is the velocity wrong, and what does the loss show?

**Diagnose**

6.  A colleague infers viscosity and pressure gradient from a steady velocity profile. The loss is small, the fit is excellent, and the viscosity is stable during the last 10,000 steps. A second run gives another viscosity. What happened, and which number in both runs should agree?
7.  The residual is 0.2% at the training points and 30% at new points. The withheld measurements agree within the noise. What do you look at first, and what do you change?
8.  A report says: “The network deviates from 200 withheld velocities by 6.5% and from the training velocities by 6.4%. The agreement of the two values shows that the model is right, and that the noise of the instrument is about 6.5%.” The manufacturer states a noise of 5%. What is wrong with the argument, how large would the hidden error be, and which plot of the same data should the report add?

**Decide**

9.  You may add one measurement to the velocity profile in order to find the pressure gradient: 400 more velocities, the viscosity of a blood sample with an uncertainty of 5%, or the flow rate. Which do you choose?
10. A manuscript reports a pressure error of 1% for a PINN that was given the diastolic pressure, the wall stiffness, and the measured area. Which two results do you ask for before you accept that the network was needed?
11. A thin layer of fluid near the wall has a lower viscosity than the core, with a sharp border between them. Both viscosities and the pressure gradient are known. Which form of the residual do you choose for a single network across both layers, and why not the others?

**Research**

12. An artery has the same blood but a radius of 2 mm. After what time has the effect of a wrong starting velocity fallen to 5%? How does the constant of the bound relative to $G$ change? Why can neither result be carried over to the Hamilton–Jacobi–Bellman equation of §5?

Answers

1.  The equation contains only derivatives of the velocity across the vessel, so adding a constant changes nothing. Only the condition at the wall or a measurement reveals the constant (§5).
2.  The residual contains the second derivative. The faster a curve oscillates, the more strongly it bends, and the residual measures the bending. In the other direction, integration cancels the alternating signs (§5).
3.  The factor is 5.52² ÷ 8 = 3.81, and 3.81 × 2% = 7.6% of the pressure gradient (§5).
4.  The second derivative of the sine multiplies it by $-(k\pi/H)^2$, so the residual has the height $\mu a (k\pi/H)^2$. With $G = 12\mu U/H^2$ this is $k^2\pi^2/12$ times $a/U$. For 5% it gives 4.1% for $k = 1$ and 37% for $k = 3$. The constant is the reciprocal for $k = 1$, 12 ÷ π² = 1.22, close to the 1.39 of the tube (§5).
5.  The network is zero at 4.2 mm, so the profile is too high by the constant 2 × (1.05² − 1) = 0.205, or 20.5% of the mean velocity. The residual and the wall loss are both zero. Independent information is needed to show the error, for example a measured velocity, a measured flow, or a second measurement of the radius (§5).
6.  The steady velocity determines only the ratio of the two constants. The loss has a valley, and each run stops at a place that depends on its starting values. That the viscosity looks stable is no evidence, because a reduced step size can produce the same picture. The ratio of pressure gradient and viscosity should agree in both runs (§3).
7.  First plot the residual against the distance from the axis. If it is large in many places between the training points, there were too few points: use more, or draw new ones during training. If it is large only close to the axis, the network probably has a slope there that the exact solution does not have. Give it $r^2$ as input in place of $r$ (§5). The agreement with the measurements shows only that the error is not much larger than their noise (§2, §6).
8.  The training and the withheld velocities come from the same vessel and contradict a wrong model in the same way, so that equal deviations say nothing about the model. To judge their size, the noise has to be known independently. If it is 5%, the error of the network is about √(6.5² − 5²) = 4.2% of the mean velocity, and a wrong wall is one possible cause. Repeated measurements at one place would show whether the noise is 5% or 6.5%. A trend of the deviations across the vessel would be a sign of a fault even without them (§6).
9.  The viscosity. It separates the two constants, and the pressure gradient then has an uncertainty of about 5% plus that of the ratio. More velocities, and also the flow rate, which is an integral of the velocity, improve only the ratio (§3).
10. The error of the pressure that follows from the area and the stiffness by the elastic law, without training, and the error at places where nothing was measured. The recovered constants of the wall, each with its own reference, would be a useful third (§7).
11. The weak form, for example as the balance of forces on cylinders of fluid. It contains the first derivative only and holds on both sides of the border with the local viscosity. The strong form fails at the border, where the slope of the velocity jumps. The energy also needs only the first derivative and is possible, but its value does not show how close the solution is, so it would require a further check (§4).
12. The time constant is proportional to the square of the radius, so it is a quarter of 0.84 s, or 0.21 s. A fall to 5% takes about three time constants, 0.63 s. The constant relative to $G$ remains 1.39, because the radius cancels. Both results follow from the friction, which damps every error in a linear equation with known velocity at the wall. For the Hamilton–Jacobi–Bellman equation there are examples with a small residual and a large error, with the usual mean square and from eight dimensions on. A constant of this kind therefore cannot be promised for that class of equations as a whole, although single cases may behave well (§5, Research).

## 11. Limits of the evidence

**In short.** The relations between residual and error in this lecture are calculations for one simple flow, for which everything is known. Our training runs are small and use ten networks for each setting. The case from the literature is a preprint in which the authors test their own method, on one simulated vessel and three volunteers. None of this shows how accurate a PINN is in a patient.

- **The main results are exact but narrow.** The numbers of §5 hold for steady flow in a straight, rigid, round tube with a constant viscosity. Real arteries bend, branch, and move. Which kinds of error a residual hides carries over to them, and the constant does not.
- **Our training runs show that something can happen, not how often.** They use one architecture, one optimiser, and one artery. Except in the tests of §6, the measurements are one set with a noise of 5%. How often measurements show a wrong wall depends on the size of the fault, on the noise, on the number and the places of the values, and on the test. The data were made with the equation that the networks were trained on. The problem is also so simple that no network would be needed for it.
- **The case from the literature is small.** One simulated vessel and three healthy volunteers were studied, by the authors of the method. The pressure of the volunteers was compared with a curve calibrated to an arm cuff.
- **Our baseline is an estimate.** It was not calculated with the data of the study. It assumes a pulse pressure of 30 to 50 mmHg, a pressure that rises and falls once per beat, and a small delay of the wall.
- **Theorems hold under their assumptions.** The bounds quoted in the Research part concern the equations named there. The example of the Hamilton–Jacobi–Bellman equation shows that a small loss can be misleading in high dimension, and not that it is in every such problem.

**To remember.** Transfer the way of reasoning to other flows, and not the numbers. For a new vessel, repeat the calculation of a bound, or test with synthetic data that resemble the real measurements.

Table of evidence

| Result                                                                                                  | Source                     | Kind of evidence                     | Cases and check                                                                                                   |
|:--------------------------------------------------------------------------------------------------------|:---------------------------|:-------------------------------------|:------------------------------------------------------------------------------------------------------------------|
| Residual, error, and bound for the artery                                                               | ours                       | calculation                          | one flow, exact solution                                                                                          |
| The bound holds for networks with the input $r^2$ and says nothing for those with the input $r$ | ours                       | calculation and training runs        | 2 sets of 10 networks, exact solution                                                                             |
| Only the ratio of gradient and viscosity is found                                                       | ours                       | calculation and training runs        | 10 networks, one synthetic data set                                                                               |
| Viscosity still decreasing with a constant step size                                                    | ours                       | training runs                        | 10 networks                                                                                                       |
| Small loss with a wrong or missing wall condition, without measurements                                 | ours                       | calculation and training runs        | 3 groups of 10 networks, exact solution                                                                           |
| The size of the deviations shows the wrong wall only if the noise is known, a trend can show it without | ours                       | training runs and random sets        | 10 networks for each wall and each noise of 5% and 10%, 10,000 withheld sets for each, one artery, one wrong wall |
| Coefficients and pressure behind a cylinder                                                             | Raissi et al. 2017b        | authors’ own method                  | one simulated flow                                                                                                |
| Velocity and pressure from a dye                                                                        | Raissi et al. 2020         | authors’ own method                  | simulated flows, one aneurysm geometry from a patient                                                             |
| Pressure and wall constants in the aorta                                                                | Bertaglia and Cabini 2026  | preprint, authors’ own method        | one simulated vessel, same model                                                                                  |
| Pressure in the carotid artery                                                                          | Bertaglia and Cabini 2026  | preprint, authors’ own method        | 3 volunteers, tonometry scaled to an arm cuff                                                                     |
| Elastic law as a baseline                                                                               | ours                       | estimate with assumed pulse pressure | none                                                                                                              |
| Withheld data do not show the best state                                                                | Jekic et al. 2025          | comparison of methods                | Burgers’ equation in one dimension, synthetic data                                                                |
| Classical solver with optimiser mostly better on noisy inverse problems                                 | Jekic et al. 2025          | comparison of methods                | three synthetic problems                                                                                          |
| Error divided into three parts, estimates with growing constants, conditional stability                 | De Ryck and Mishra 2024    | review with proofs                   | theory                                                                                                            |
| Computable bound for linear evolution equations                                                         | Hillebrecht and Unger 2022 | proof and examples                   | four equations                                                                                                    |
| No bound by the mean square in high dimension                                                           | Wang et al. 2022b          | proof and experiments                | one class of equations                                                                                            |

## Further reading

- De Ryck and Mishra, *Numerical analysis of physics-informed neural networks* (2024), Sections 2 and 3 for the forms of the loss and the parts of the error, and Section 5 for stability (De Ryck and Mishra 2024).
- Raissi et al., *Physics Informed Deep Learning* (2017), Parts I and II: the papers that introduced the name, short and readable, with a forward and an inverse use (Raissi et al. 2017a) (Raissi et al. 2017b).
- Hillebrecht and Unger, *Certified machine learning* (2022): bounds that can be computed after training, with four worked examples (Hillebrecht and Unger 2022).
- Bertaglia and Cabini (2026): the study of §7, with a clear description of its measurements and their calibration (Bertaglia and Cabini 2026).
- Background modules: M1 §4 for bounds, M9 §9 for eigenvalues, M2 §10 for automatic differentiation, M4 §11 for identifiability, M5 §6 and §7 for the flow in a tube, with the pulsating case, and M6 §9 for walls that react with a delay.

## References

- Bertaglia and Cabini 2026. Asymptotic-Preserving Neural Networks for Pressure Reconstruction in Multiscale Blood Flow Modeling. https://arxiv.org/abs/2604.06287
- De Ryck and Mishra 2024. Numerical analysis of physics-informed neural networks and related models in physics-informed machine learning. https://arxiv.org/abs/2402.10926
- De Ryck et al. 2022b. wPINNs: Weak Physics informed neural networks for approximating entropy solutions of hyperbolic conservation laws. https://arxiv.org/abs/2207.08483
- E and Yu 2017. The Deep Ritz method: A deep learning-based numerical algorithm for solving variational problems. https://arxiv.org/abs/1710.00211
- Hillebrecht and Unger 2022. Certified machine learning: Rigorous a posteriori error bounds for PDE defined PINNs. https://arxiv.org/abs/2210.03426
- Jekic et al. 2025. Examining the robustness of Physics-Informed Neural Networks to noise for Inverse Problems. https://arxiv.org/abs/2509.20191
- Kharazmi et al. 2020. hp-VPINNs: Variational Physics-Informed Neural Networks With Domain Decomposition. https://arxiv.org/abs/2003.05385
- Painter et al. 2006. Pulsatile blood flow, shear force, energy dissipation and Murray's Law. https://pmc.ncbi.nlm.nih.gov/articles/PMC1590016/
- Raissi 2018. Deep Hidden Physics Models: Deep Learning of Nonlinear Partial Differential Equations. https://arxiv.org/abs/1801.06637
- Raissi et al. 2017a. Physics Informed Deep Learning (Part I): Data-driven Solutions of Nonlinear Partial Differential Equations. https://arxiv.org/abs/1711.10561
- Raissi et al. 2017b. Physics Informed Deep Learning (Part II): Data-driven Discovery of Nonlinear Partial Differential Equations. https://arxiv.org/abs/1711.10566
- Raissi et al. 2020. Hidden fluid mechanics: Learning velocity and pressure fields from flow visualizations. https://pmc.ncbi.nlm.nih.gov/articles/PMC7219083/
- Wang et al. 2022b. Is $L^2$ Physics-Informed Loss Always Suitable for Training Physics-Informed Neural Network?. https://arxiv.org/abs/2206.02016
