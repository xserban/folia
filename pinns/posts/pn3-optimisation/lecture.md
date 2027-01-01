# Training of physics-informed networks

Source: https://xserban.github.io/folia/pinns/posts/pn3-optimisation/ · Version 0.27 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Krishnapriyan et al. 2021, Section 3.1 Learning convection, ‘Observations’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains why the training of a physics-informed neural network often stalls, and how to find out which of several remedies to try first. The lecture builds on Lecture 1, which introduces the loss and the residual, and uses the pulsating flow of Lecture 2.*

## Introduction

A neural network can be large enough to represent a solution and still not find it. In a study of simple equations with known solutions, physics-informed neural networks (PINNs) reached errors of nearly 100%, although the architecture had enough capacity to represent the solution [Krishnapriyan et al. 2021, Section 3.1 Learning convection, ‘Observations’]. What failed was the training. The loss decreased quickly at first and then hardly at all, and the network that remained was far from the solution.

Lecture 1 named three sources of error in such a network: too few parameters, too few points at which the equation is tested, and a training that stops before the loss is as small as it could be. This lecture is about the third. It concerns PINNs more than ordinary networks, because their loss contains derivatives of the output. The derivatives make some errors expensive and others almost free, and an optimiser that takes small steps downhill then corrects the free ones extremely slowly.

Many remedies have been published: scaled equations, encodings of the input, automatic weights of the loss terms, other optimisers, other placements of the points. Each was successful in the tests of its authors, but in the comparisons below none of them helped everywhere. They act on different causes, so the useful question is which cause limits the training at hand. For each cause the lecture describes what it does, how it can be recognised, and what the published comparisons show about the remedy.

**Running example.** The artery of Lecture 1 returns: a straight, rigid tube with a radius of 4 mm and a mean flow of 6 mL/s, with a viscosity of 3.5 mPa·s and a density of 1,060 kg/m³. The mean velocity is 0.12 m/s, and the pressure falls by 209 Pa per metre. **The example is made up**, and its exact solutions serve as reference. It appears in three forms: as steady flow, as the pulsating flow of Lecture 2, and with a *bolus* of contrast agent, a short portion of dye that the blood carries along. A real artery would be harder to train on, because it has branches, a moving wall, and a shape that is known only approximately.

We trained small networks on all three forms. These runs are our own, with ten starting values for each setting, and all of them are reported. They show what can happen, and not how often it happens in general.

**Outline.** After a short background on the curvature of a loss, §1 writes the equation of the artery as a matrix and calculates why training on it is slow. §2 shows failures in trained networks and how to test whether the equation is their cause. The following sections each treat one cause or one remedy: the scaling of the equations (§3), the late learning of fine detail (§4), the weights of the loss terms (§5), the order of time (§6), the optimiser (§7), a change of the loss that removes most of the difficulty of §1 (§8), and the placement of the points (§9). §10 collects them in a table that leads from symptom to cause.

**To remember.** When a PINN is wrong, find out first whether its training has stalled and why. A larger network or more points do not help if the optimiser cannot reach the solution that the present network could already represent.

## Background: curvature and steps

**In short.** Gradient descent moves the parameters a small step downhill. The step must be small enough for the direction in which the loss is most strongly curved, and this step is far too small for directions in which the loss is nearly flat. The ratio between the largest and the smallest curvature, the condition number, therefore determines how many steps are needed.

Training moves the parameters $\theta$ of a network against the gradient of the loss $L$. How fast this succeeds depends on the shape of the loss, and near a minimum this shape is described by its curvature. This section explains the two quantities that the rest of the lecture uses. The background module M2 §6 explains the condition number of a system of linear equations, and M2 §7 the descent in a narrow valley.

### Curvature in many directions

Near a minimum a smooth loss is approximately a quadratic function. Its second derivatives form a matrix, the Hessian. The eigenvectors of this matrix are directions in the space of the parameters, and each eigenvalue is the curvature of the loss along its direction. A large eigenvalue means that the loss rises steeply when one moves along this direction, and a small one means that it hardly changes.

With a step size $\eta$, gradient descent multiplies the remaining distance to the minimum along a direction of curvature $\lambda$ by

$$
1 - \eta\lambda
$$

in every step. The step size is the same for all directions. If $\eta$ is larger than $2/\lambda_{\max}$, the factor for the steepest direction lies below −1, and the distance grows instead of shrinking. This limit applies to all directions, also to the flat ones, where a much longer step would be appropriate.

### Condition number and number of steps

The condition number $\kappa$ is the ratio of the largest to the smallest curvature,

$$
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} .
$$

With the best constant step size, the distance along the steepest and along the flattest direction shrinks by the factor $(\kappa - 1)/(\kappa + 1)$ per step, which is close to $1 - 2/\kappa$ if $\kappa$ is large. To reduce the distance to a tenth, gradient descent then needs

$$
\frac{\ln 10}{2}\,\kappa \approx 1.15\,\kappa
$$

steps. A condition number of 1,000 costs about 1,150 steps, and one of a million costs more than a million. If all curvatures are equal, $\kappa = 1$, and a single step is sufficient.

Two restrictions apply to networks. Their loss is not quadratic, so the formula holds only near a minimum, and some directions may have no curvature at all. In addition, the common optimiser Adam is not plain gradient descent: it divides the step of each parameter by the typical size of its recent gradients. This helps if the steep directions coincide with single parameters. It helps less if a steep direction is a combination of many parameters.

**To remember.** Read a condition number as a price in steps. With gradient descent the price rises in proportion to it, so a tenfold condition number means about ten times as many steps for the same accuracy.

## 1. Conditioning

**In short.** On a grid the equation of the flow becomes a matrix. The matrix treats a jagged error, which changes sign from one ring of the artery to the next, about a thousand times more strictly than a smooth one. The loss uses the square of the residual, and the square turns the thousand into a million. The step of gradient descent has to suit the jagged errors, and with it the smooth one needs more than a million steps. A network does not have this matrix, but its loss contains the same squared equation.

The simplest case in which training on an equation is slow contains no neural network at all. It is therefore a good place to begin: the unknowns are the velocities at a few places in the artery, everything can be calculated, and the slowness remains.

### The equation of the artery as a matrix

In steady flow the pressure gradient $G$ and the friction between neighbouring layers of blood are in balance. With $r$ the distance from the axis, $R$ the radius, $\mu$ the viscosity, and $u$ the velocity, the equation is

$$
-\frac{\mu}{r}\frac{\mathrm d}{\mathrm dr}\!\left(r\frac{\mathrm du}{\mathrm dr}\right) = G, \qquad u(R) = 0 .
$$

We divide the cross-section into 40 rings, each 0.1 mm wide, and look for one velocity per ring. The friction on a ring follows from the differences between its velocity and those of its two neighbours, and next to the wall from the difference to zero. This is a finite volume method. It turns the equation into a linear system $A\mathbf u = \mathbf g$, in which $\mathbf u$ holds the 40 velocities, $\mathbf g$ holds the value $G$ 40 times, and the matrix $A$ applies the friction.

A classical solver solves this system directly. Here we *train* on it instead, that is, we start with some velocities and improve them by gradient descent. There are two losses with the same solution $\mathbf u^*$. The first compares the velocities with the solution, and the second uses only the equation:

$$
\begin{aligned}
L_\mathrm{data} &= \tfrac12\,\lVert \mathbf u - \mathbf u^* \rVert^2, \\
L_\mathrm{eq} &= \tfrac12\,\lVert A\mathbf u - \mathbf g \rVert^2 = \tfrac12\,\lVert A(\mathbf u - \mathbf u^*) \rVert^2 .
\end{aligned}
$$

The squared double bars denote the sum of the squared values over the rings, each ring counted with its area, and gradients are taken in the same measure. The two losses have the same minimum and differ only through the matrix [Wen et al. 2026, Section 1 Introduction, ‘Ill-Conditioning of Physics-Informed Losses’]. Their curvatures are very different. For $L_\mathrm{data}$ every direction has curvature 1. For $L_\mathrm{eq}$ the Hessian is $A^2$, the matrix applied twice, because friction acts equally between two neighbouring rings and $A$ is therefore symmetric in this measure. Each curvature is then the *square* of an eigenvalue of $A$.

### The condition number of the artery

The eigenvalues of $A$ can be estimated by hand. We measure them in units of $\mu/R^2$, which cancels in every ratio.

**The smallest eigenvalue** belongs to the smoothest possible error, the first wave of Lecture 1: highest on the axis and falling to zero at the wall. Its eigenvalue is the square of the first zero of the Bessel function $J_0$, $2.405^2 = 5.78$, and it hardly depends on the number of rings.

**The largest eigenvalue** belongs to the most jagged error, whose sign changes from ring to ring. The difference between neighbours is then twice the value itself, and a second difference divides by the square of the ring width. With rings of width $R/n$ this gives $4n^2$, so $4 \times 40^2 = 6{,}400$ for 40 rings.

**The condition number** of the matrix is the ratio, 6,400 ÷ 5.78, or about 1,100. The loss on the residual contains the matrix twice, so its condition number is the square of this, about 1.2 million.

> **Calculation.** Condition numbers of the artery with 40 rings: Smallest eigenvalue: 2.405² = 5.78 (computed for the 40 rings: 5.782); Largest eigenvalue: 4 × 40² = 6,400 (computed: 6,400); Matrix: 6,400 ÷ 5.782 = 1,107; Loss: 1,107² = 1.225 million

In steps, the difference is dramatic. Gradient descent on $L_\mathrm{data}$ needs a single step. On $L_\mathrm{eq}$, the smooth part of the error falls to a tenth after about 1.4 million steps, by the formula of the background section. This count assumes the best constant step size, which lies just below the limit of stability. The most jagged error then overshoots its target in every step and fades as slowly as the smooth one. With half this step size the most jagged error disappears in the first step, but the smooth one needs twice as many steps, about 2.8 million.

> **Calculation.** Steps until the smooth error has fallen to a tenth: 1.15 × 1.225 million = 1.41 million; If the matrix were not squared: 1.15 × 1,107 = about 1,270

What an observer sees depends on the start.

We take half the best step size. *If all velocities are zero at the start,* the error is itself a smooth profile, and 69% of the loss belongs to the smoothest error alone. After 10,000 steps the loss is still at 77% of its first value and the error at 99%. The training seems to stand still. *If all 40 patterns of error are present with equal strength,* the loss falls to 1% within ten steps, but the error is still at 53%. After 10,000 steps the loss has reached about two millionths of its first value, and the error 21%. Here the training seems successful, and what remains is a broad, smooth error of the velocity.

> **Calculation.** Gradient descent on the loss of the residual, 40 rings, step size 1 ÷ (largest curvature): In every step the error pattern with eigenvalue λ is multiplied by 1 − (λ ÷ 6,400)²; Start from zero velocity: the smoothest pattern has 69% of the loss; After 10,000 steps: smoothest pattern (1 − 1 ÷ 1.225 million) to the power 10,000 = 0.992, loss 77%, error 99%; All patterns equal, after 10 steps: loss 0.9%, error 53%; All patterns equal, after 10,000 steps: loss 1.6 millionths, error 21%; With the best step size, from zero velocity, after 10,000 steps: loss 72%, error 98%

A finer grid makes this worse. Half the ring width multiplies the largest eigenvalue by four and leaves the smallest unchanged. The condition number of the matrix grows by a factor of four and that of the loss by sixteen. The table shows three grids.

| Rings | Ring width | $\kappa$ of the matrix $A$ | $\kappa$ of the loss $L_\mathrm{eq}$ |
|------:|-----------:|------------------------------:|----------------------------:|
|    20 |     0.2 mm |                           280 |                      77,000 |
|    40 |     0.1 mm |                         1,100 |                 1.2 million |
|    80 |    0.05 mm |                         4,400 |                  20 million |

Condition numbers of the friction in the artery on three grids, one velocity per ring. Our calculation.

Figure 1 shows the curvatures of all 40 directions. The third curve in it belongs to a remedy that §8 explains.

**Figure 1.** Squaring the equation squares the spread of its curvatures. Each line shows the curvatures of one loss, sorted from the smoothest to the most jagged error and divided by the largest. The comparison with the solution is flat, and the loss on the residual falls to about a millionth. *Try:* refine the grid from 40 to 80 rings, then add 5% of an approximate inverse (§8). *Simplified:* the unknowns are velocities in rings of a straight artery in steady flow, and not the parameters of a network.

**To remember.** Expect the smooth, large-scale part of an error to disappear last when you train on a residual. A loss that has fallen a millionfold is no proof of the opposite, because this is the very part to which it is almost blind.

### From the matrix to a network

How much of this holds for a PINN? It has no rings and no matrix. Its unknowns are the parameters of a network, and one parameter changes the velocity everywhere at once. The number 1.2 million is therefore **not** the condition number of a network’s loss. Three things carry over, and two do not.

- *The squared equation carries over.* The loss of a PINN contains the squared residual, so an error is weighted by the square of what the equation does to it. Lecture 1 §4 calculated this for waves without any grid: at equal size, the third wave costs 168 times as much as the first.
- *The blindness to smooth errors carries over.* A smooth error with a small residual pulls only weakly at the parameters, unless the residual reacts very strongly to one of them.
- *The effect of high derivatives carries over.* Equations with more derivatives, and solutions with finer detail, spread the curvatures further.
- *The number does not carry over.* It depends on the ring width, and a network has none. A network of moderate size also cannot produce the jagged pattern that gives the largest eigenvalue.
- *The dependence on the grid does not carry over either.* On a grid, a coarser one lowers the condition number, and a PINN has no grid to coarsen.

In place of the grid, the network adds a conditioning of its own: some shapes are easy to reach by changing its parameters and others are hard. §4 is about this part. The number of steps in the calculation is likewise that of gradient descent, and PINNs are usually trained with Adam. The loss of such a matrix stays difficult for Adam too: Wen et al. report slow training on a similar one, for Poisson’s equation in a square, without any neural network and with Adam [Wen et al. 2026, Section 1 Introduction, ‘Ill-Conditioning of Physics-Informed Losses’].

**To remember.** Use the condition number of the matrix to understand why training on the equation is slow, and not to predict the number of training steps of a network. For the network, measure how the loss terms and the error develop.

### Pulsating flow and short steps in time

In pulsating flow the blood also has to be accelerated, and this helps. A classical solver advances the velocity in small steps in time. In each step the matrix contains, besides friction, the term $\rho/\Delta t$, with the density $\rho$ and the time step $\Delta t$. This term adds the same amount to every eigenvalue. It lifts the small ones and hardly matters for the large ones.

With 40 rings and a step of 1 ms, the added term is 840 times as large as the smallest eigenvalue of the friction and about three quarters of the largest one. The condition number of the matrix falls from 1,100 to 2.3. With a step of one whole beat it is still about 550.

> **Calculation.** One step in time with 40 rings: Friction: 0.0035 ÷ 0.004² = 218.75 Pa·s/m², times 5.782 = 1,265 and times 6,400 = 1.40 million; Acceleration, 1 ms: 1060 ÷ 0.001 = 1.06 million, or 838 times the smallest; Ratio, 1 ms: (1.40 + 1.06) ÷ (0.0013 + 1.06) = 2.3; One beat, 0.833 s: 1060 ÷ 0.833 = 1,272, ratio 552

A short step in time is thus an easy problem, and a long one is almost as difficult as steady flow. Wen et al. make the same observation for their learned time steps, whose conditioning is much tamer [Wen et al. 2026, Section 3.2 Allen-Cahn Equation, ‘Discussion’] than that of steady problems. An ordinary PINN does not profit from this. It treats the whole interval of time as one problem and has no steps. This is one argument for training on short intervals one after another, to which §6 returns. It is a strong argument only if the interval is much shorter than the 0.84 s in which friction damps a wrong start. For a whole beat the condition number is only halved. The calculation also concerns a solver that takes one step at a time, and we did not repeat it for the loss of a network.

**To remember.** Compare the time interval with the time in which the flow forgets its beginning. The acceleration improves the conditioning noticeably only if the interval is much shorter.

#### The part of the network in theory (research level)

The relation between equation and network can be stated precisely when the training stays close to its starting point, so that the output depends almost linearly on the parameters. Let $\mathcal L$ be the operator of a linear equation, $\mathcal L^*$ its adjoint, and $K$ the neural tangent kernel, which describes how a training step at one point changes the output at another. De Ryck and Mishra show that the conditioning of the training is tied to that of a composed operator [De Ryck and Mishra 2024, Section 7.3 Training and operator preconditioning], in our notation

$$
\mathcal L^*\mathcal L \circ K .
$$

The first factor is the squared equation, the continuous form of $A^2$ above. The second factor belongs to the network. For supervised learning the first factor is the identity, and only the kernel remains [De Ryck and Mishra 2024, Section 7.3 Training and operator preconditioning].

Both factors can be seen in the derivatives of the loss. Let $\mathbf R$ hold the residuals at the points and $J_u$ the derivatives of the output there with respect to the parameters. For $L_\mathrm{eq} = \tfrac12\lVert\mathbf R\rVert^2$,

$$
\nabla_\theta L_\mathrm{eq} = J_{\mathcal R}^\top\,\mathbf R, \qquad \nabla_\theta^2 L_\mathrm{eq} \approx J_{\mathcal R}^\top J_{\mathcal R}, \qquad J_{\mathcal R} = \mathcal L\, J_u .
$$

The approximation, named after Gauss and Newton, omits a part that vanishes together with the residual. The equation thus enters the curvature twice, and each time it acts on what the parameters can change.

For wide networks Rathore et al. prove a related statement about the same composition. If its eigenvalues decay like a power, the condition number grows with the number of points at which the residual is tested [Rathore et al. 2024, Section 8.2 Ill-conditioned Differential Operators Lead to Challenging Optimization]. The matrix of the artery is the special case in which the network is replaced by one free value per ring.

The composition also shows what an ideal network would do: its kernel would be the inverse of the squared equation, so that the product is the identity. No common network has this property. §4 describes what the kernel does instead, and §8 inserts an approximate inverse by other means.

**To remember.** Consider the equation and the network together. An encoding or an architecture that suits one equation may be unfavourable for another, because only the composition determines the speed of training.

## 2. Failures in networks

**In short.** Failed training has been shown in many simple equations. A wave that travels slowly through its domain is learned, and one that travels a few times faster is not. In our own runs, a network learned one beat of the pulsating flow and failed on six. The equation was not needed for this failure: the same network also failed when it was shown the exact velocity, and both trainings came much closer with more steps, during which the step size also fell more slowly. A loss that no longer falls thus has several possible causes, and the curve alone does not tell which one is at work.

The calculation of §1 concerned a matrix. Whether networks suffer in the same way has to be measured. This section begins with published measurements and continues with runs of our own, in which another cause was at work.

### Faster transport, larger error

Krishnapriyan et al. trained PINNs on several equations with known solutions and increased one coefficient at a time (Krishnapriyan et al. 2021). Their first example is pure transport. A sine wave moves with speed $\beta$ through a domain of length $2\pi$ for one unit of time, and what leaves at one end enters at the other. The solution keeps its shape, so nothing about it is complicated.

At low speeds the networks were accurate, and above a speed of 10 their error approached 100% [Krishnapriyan et al. 2021, Section 3.1 Learning convection, ‘Observations’]. At a speed of 10 the wave has crossed the domain only about 1.6 times. The network used four layers of 50 neurons and the optimiser L-BFGS [Krishnapriyan et al. 2021, Section 3 Possible failure modes for physics-informed neural networks, ‘Experiment setup’]. When the authors raised the speed step by step and continued each time with the trained network, the same architecture did reach the solution. At a speed of 30 the error was 90% when trained directly and 2% when trained in steps [Krishnapriyan et al. 2021, Table 1]. This separates two explanations: the network was able to represent the solution, and the direct training did not find it.

Changing the weight of the equation was no substitute. It changed the error but did not resolve the problem [Krishnapriyan et al. 2021, Section 4.1 Soft PDE regularization and optimization difficulties].

Rathore et al. examined the loss of such networks directly (Rathore et al. 2024). The complete Hessian of a network is too large to write down, but the distribution of its eigenvalues can be estimated. For transport at speed 40 they found single curvatures above 10,000 next to a large number near zero [Rathore et al. 2024, Section 5.1 The PINN Loss is Ill-conditioned]. This is the picture of Figure 1, measured in a network. Of the terms of the loss, the one with the equation was the most badly conditioned [Rathore et al. 2024, Section 5.2 The Ill-conditioning is Due to the Residual Loss].

They also measured what a small loss means. On the transport equation, a loss of 0.001 went with an error of about 10%, and only a loss a hundred times smaller with an error of 1% [Rathore et al. 2024, Section 4 Good Solutions Require Near-zero Loss]. The last decades of the loss, in which gradient descent is slowest, are thus the ones that determine the accuracy.

**To remember.** Make a problem easier until the training succeeds, and then return to the original in steps. If the same network succeeds on the way, its size was not the obstacle.

### One beat and six beats of the artery

We looked for the same behaviour in the running example.

**Our run.** The pulsating flow of Lecture 2 has a mean pressure gradient of 209 Pa/m and five harmonics (1, 2, 3, 4, and 6), and its exact solution is known. Networks with three hidden layers of 24 neurons received the distance from the axis and the time. They were trained on the scaled equation, the wall condition, and the exact velocity at the start, without any measurements. Two settings differed only in the length of the interval, one beat or six. Both had ten starting values, 10,000 steps of Adam, and 512 collocation points that were drawn again in every step. In the loss, the residual was divided by the mean pressure gradient, 209 Pa/m, and the velocities by the mean velocity, with all weights equal to one. Where a residual is reported, it is divided by the root mean square of the pulsating gradient, 982 Pa/m, which is 4.7 times as large.

> **Calculation.** Two scales for the residual of the pulsating flow: Mean gradient: 209 Pa/m; Root mean square over the beat: √(208.9² + (800² + 800² + 600² + 400² + 200²) ÷ 2) = 982 Pa/m; Ratio: 4.7

On one beat, all ten networks learned the flow, with errors between 2.5% and 4.4%. On six beats, none did. Their errors fell to about 50% within the first 1,000 steps and hardly at all after 5,000. At the end they lay between 36% and 41%. Figure 2 shows why the number is so high: the networks follow the pulse roughly for two beats after the start, and some of them again near the end. In between they draw an almost constant velocity. Its mean is about right, and the pulse is missing.

> **Calculation.** Error of the ten networks of each setting, root mean square over the cross-section and time, as a fraction of the exact velocity: One beat: 2.5% to 4.4%; Six beats: 36.2% to 40.8%, of which the first beat alone 15% to 25% and the last 17% to 51%; Oscillations of harmonic 6: 6 in one beat, 6 × 6 = 36 in six beats

**Figure 2.** The network that learns one beat of the flow fails on six, and a longer training removes most of the error. Above, the velocity on the axis: the exact solution (broad pale line) and the ten networks of one setting. Below, the error during training for all networks, with the selected setting highlighted. *Try:* compare six beats with the same network shown the exact velocity, then select the longer training. The settings with harmonics and with causal weights belong to §4 and §6. *Simplified:* very small networks in a made-up straight artery, one optimiser, and the same number of points in all settings, so that six beats have fewer points per beat.

The six beats contain nothing new, since each beat is the same. For the network they are nevertheless a different task. It has to represent 36 oscillations of the fastest harmonic instead of six, with the same number of parameters, points, and steps.

### The equation, the network, or the step size

It would be easy to blame the equation for this failure, because §1 has just shown how badly its square is conditioned. Two tests can examine this. The first trains the same network on the known answer, *without any equation*. If it fails there too, the equation is not needed to explain the failure. The second changes the course of the training. The step size of our first run fell steadily to a hundredth of its first value, which is common practice because it calms the training at the end. A loss that has become flat can then mean that a minimum has been reached, or only that the steps have become too small.

**Further runs on six beats.** Network, points, and the ten starting values are those of the first run. We added these runs after its result was known.

| The network is trained on       |  Steps | Step size | Error of the velocity |
|:--------------------------------|-------:|:----------|----------------------:|
| The equation, first run         | 10,000 | falling   |        36.2% to 40.8% |
| The equation                    | 10,000 | constant  |         9.9% to 32.7% |
| The equation                    | 60,000 | falling   |         5.7% to 10.4% |
| The exact velocity, no equation | 10,000 | falling   |        41.6% to 45.8% |
| The exact velocity, no equation | 10,000 | constant  |         4.0% to 24.0% |
| The exact velocity, no equation | 60,000 | falling   |          2.7% to 3.3% |

Smallest and largest error among the ten networks of each row. “Falling” means a steady decrease to a hundredth over the whole training, “constant” the first value throughout. [Calculation: Middle of the ten errors (median) in each row: First run: 37.9%; Constant step size: 14.6%; 60,000 steps: 8.1%; Exact velocity shown: 45.3%; The same, constant step size: 8.2%; The same, 60,000 steps: 3.0%; Mean flow without the pulse: root of (mean square of the pulsating part ÷ mean square of the whole) = 46.4%; 60,000 steps, error after the first 10,000: 13% to 30%]

The first test is clear. When the network was shown the exact velocity at the collocation points, it failed as well, with errors of 42% to 46%. The mean flow without any pulse has an error of 46%, so these networks had learned the steady part of the flow and hardly any of the pulse.

The second test explains the plateau. With a constant step size and the same number of steps, the errors with the equation fell to between 10% and 33% and were still falling. The plateau is thus largely due to the step size. With 60,000 steps the errors fell to between 5.7% and 10.4%. In this longer training the step size also stayed large for longer, so it does not show separately what the additional steps contributed. The network was thus large enough for errors of this size, and the step size of the first training fell too early.

The failure on six beats is therefore **no evidence for the conditioning of §1**. The network learns the many oscillations slowly whether it is trained on an equation or on the answer, a tendency that §4 describes. The equation may still have made the training harder: after 60,000 steps the errors with the equation were about 8%, and those without it about 3%. We did not examine the reason.

The test is worth copying. A known answer exists for some simplified version of most problems, and a fit to it takes one more training.

**To remember.** Before you blame the equation, train the same network on a known answer without the equation, and repeat the training with more steps and a step size that stays large for longer. Look for the cause in the equation and its loss only if the network passes the first test and still fails after a longer training.

### A problem that did not fail

**Our run.** Before the pulse we had tried another case, for which we expected a failure. A bolus with a width of 1 cm moves with the mean velocity through 20 cm of the artery, without spreading. We compared a path of 3 cm with one of 12 cm, each with ten starting values. The size of the networks, the optimiser, and the numbers of points and steps were those of the pulse. All 20 networks succeeded, with errors between 0.4% and 1.3%, over the long path as over the short one. So did ten more over the long path with the causal weights of §6.

> **Calculation.** Error of the ten networks of each setting, root mean square over the segment and time, as a fraction of the exact concentration: Path of 3 cm (0.25 s): 0.4% to 1.3%; Path of 12 cm (1 s): 0.6% to 1.2%; Path of 12 cm with causal weights: 0.6% to 1.1%

The path is long compared with the bolus but short compared with the published example. The bolus crosses 0.6 of its segment, whereas the published networks failed when the wave crossed the domain more than about 1.6 times.

In a further run of ours, added later, the bolus travelled 48 cm in a segment of 60 cm. Nine of the ten networks had errors between 1% and 9%, and one had an error of 30%.

> **Calculation.** Path of 48 cm in a segment of 60 cm, ten networks: Errors in rising order: 0.8%, 1.5%, 1.7%, 1.9%, 2.0%, 2.0%, 3.3%, 5.8%, 8.8%, 29.8%

A transport equation alone does not cause a failure. The errors were larger in the longest run, and there it depended on the starting value whether a network succeeded. We cannot attribute this to the distance alone, because the segment was also three times as long, with the same number of points and steps.

**To remember.** Test your own problem before you add remedies. A small network and a simplified case with a known solution show within minutes whether the training stalls at all.

## 3. Scaling of the equations

**In short.** In SI units the numbers of a flow problem differ by many orders of magnitude, and a loss adds their squares. In the artery the equation then enters the loss with three million times the size of the wall condition. Dividing every quantity by a typical value of the problem removes this imbalance before training begins. The step is called nondimensionalisation. It costs nothing, but it is not sufficient on its own.

A loss has no units. When squared pascals per metre are added to squared metres per second, the choice of units decides which of the two the optimiser takes seriously. This cause of failed training is the easiest to remove, so it is the first to check.

### Units as hidden weights

Take the artery in SI units, and a network that returns the mean velocity, 0.12 m/s, everywhere, also at the wall. The velocity does not change across the vessel, so there is no friction. The residual is then the full pressure gradient, 209 Pa/m, and its square is about 44,000. The velocity at the wall is wrong by 0.12 m/s, and its square is 0.014. With both weights $\lambda_\mathrm{eq}$ and $\lambda_\mathrm{wall}$ set to one, the equation counts three million times as much as the wall. In millimetres and kilopascals the ratio would be a different one, although the physics is the same.

> **Calculation.** Residual and wall in SI units, all weights one: Residual: 208.89² = 43,635; Wall: 0.119² = 0.0142; Ratio: 3.1 million

A user who writes “all weights are one” has therefore not made a neutral choice. The weights are hidden in the units.

The remedy is the dimensionless form of the equations. Every quantity is divided by a typical value of the problem, a *scale*, so that the new variables are of order one. For the artery the radius $R$, the mean velocity $U$, and the pressure gradient $G$ are natural scales. With $s = r/R$ and $\tilde u = u/U$ the equation becomes

$$
\frac{1}{8}\,\frac1s\frac{\mathrm d}{\mathrm ds}\!\left(s\,\frac{\mathrm d\tilde u}{\mathrm ds}\right) + 1 = 0, \qquad \tilde u(1) = 0 .
$$

The 8 arises because $G = 8\mu U/R^2$ in this flow. The residual is now a fraction of the pressure gradient and the wall error a fraction of the mean velocity, so both begin at about one. If the mean velocity is not known beforehand, a rough estimate serves equally well, because only the order of magnitude matters.

A second reason concerns the network itself. Its starting weights are chosen on the assumption that inputs are of moderate size, for example with mean zero and variance one [Wang et al. 2023, Section 3 Non-dimensionalization]. A radius between 0 and 0.004 m violates this assumption: all inputs look nearly the same to the first layer, and the network begins as an almost constant function.

**To remember.** Write the equations in dimensionless form before you choose any weight. Otherwise the units choose the weights for you, and the result changes with them.

### What scaling changes in practice

**Our run.** We trained the network of Lecture 1 on the steady flow in three versions: with everything scaled, with a scaled network but the loss in SI units, and with network and loss in SI units. Each network had two hidden layers of 20 units, 64 points, and 20,000 steps of Adam with a falling step size. Equation, points, optimiser, and the ten starting values were the same.

| Version                          | Residual, per cent of $G$ | Error of the velocity, per cent of $U$ |
|:---------------------------------|------------------------------:|-------------------------------------------:|
| Everything scaled                |                  0.4% to 1.0% |                             0.08% to 0.19% |
| Scaled network, loss in SI units |                  0.1% to 0.7% |                             0.02% to 1.39% |
| Network and loss in SI units     |                  0.4% to 1.9% |                            0.05% to 17.91% |

Smallest and largest value among the ten networks of each version, root mean square over the cross-section. Exact solution as reference. [Calculation: Middle of the ten networks (median) in each version: Everything scaled: error 0.13%; Loss in SI units: error 0.15%; Everything in SI units: error 0.72%]

The residuals are about equally small in all three, at most 2% of the pressure gradient. The errors differ. With everything scaled, all ten networks were accurate to 0.2%. With everything in SI units, half of them were wrong by about 1% or more, and in the worst case the velocity at the wall, and with it the whole profile, was off by 18% of the mean velocity. The equation was satisfied, and the wall was neglected. The imbalance of the loss explains this only in part. It was the same in the second version, where the middle of the ten errors was nearly as small as with everything scaled and the largest was 1.4%. The very large errors appeared only when the inputs and the output of the network were unscaled as well. Other networks of the third version did well. In this easy problem scaling did not make the best network better. It made all ten good, so that the result hardly depended on the starting value.

Published evidence points in the same direction, with a qualification. Wang et al. solved a steady viscous flow around a cylinder and removed one component at a time from their training recipe (Wang et al. 2023). With the complete recipe the error was 0.054% [Wang et al. 2023, Table 4], and without scaling it was 97% [Wang et al. 2023, Table 4]. This is a dramatic difference, but the same table shows that scaling alone would not have been sufficient. Without the encoding of the input that §4 describes, the error was 96% [Wang et al. 2023, Table 4], although everything was scaled. Several components were each indispensable in this problem. No repeated runs are reported, and the authors tested their own recipe.

They also warn that scaling does not resolve all difficulties [Wang et al. 2023, Section 3 Non-dimensionalization]. Even in dimensionless variables the residual contains derivatives, and the derivatives of a function with fine detail can be far larger than the function. The imbalance that remains is the subject of §5.

**To remember.** Scale first, then compare the size of each loss term at the start of training. Terms that still differ by orders of magnitude need weights, and a method that is tested without scaling is not tested fairly.

## 4. Spectral bias

**In short.** Networks learn the broad shape of a function first and its fine detail last. For a flow this affects sharp fronts, thin layers, and rapid changes in time. If the relevant frequencies are known, they can be supplied to the network as additional inputs, and the detail is then learned early. Frequencies that are too high do harm, because the network then also fits noise.

The conditioning of §1 is a difficulty of the equation. A second difficulty lies in the network and also occurs in ordinary regression, when the network is simply shown the correct values, as in the test of §2.

### Broad shape first, fine detail last

Rahaman et al. trained networks on sums of waves and observed that low frequencies are learned before high ones [Rahaman et al. 2018, Section 1 Introduction]. They called this preference spectral bias. Their networks were ordinary regression networks with rectified linear units, not PINNs. For PINNs, Wang et al. describe the corresponding preference in terms of the kernel [Wang et al. 2020c, Abstract] of §1: a shape is learned at the speed of its eigenvalue, and the eigenvalues of smooth shapes are the large ones.

This seems to contradict §1, where the smooth error was the slow one. The two effects are opposed. The squared equation favours fine detail, and the network favours broad shapes. For equations of high order the first effect can dominate, and for functions with much detail the second. In a trained network both ends can therefore suffer, the very smooth and the very detailed part. This is our reading of the two results together.

A bolus of dye shows the second effect. Suppose that it occupies the artery like a bell curve with a width (standard deviation) $\sigma_b$ of 1 cm, in a segment of 20 cm. Written as a sum of waves along the vessel, it contains noticeable parts down to a wavelength of about two widths, here 2 cm. The network has to learn about ten oscillations over the segment. Wide bolus, few waves: at a width of 3 cm three would suffice.

> **Calculation.** Finest wave in the bolus: A bell curve of width σ contains waves of k radians per length in proportion to exp(−k²σ²/2); This falls to 1% at k = 3.03 ÷ σ, a wavelength of 2π σ ÷ 3.03 = 2.07 σ; For 1 cm: 2.1 cm, or 10 oscillations over 20 cm. For 3 cm: 3

Figure 3 shows the order in which these waves are learned in a simple model. Early in training the curve is too low and too broad. Its peak and its flanks, which carry the arrival time, come last.

**Figure 3.** The broad shape of a bolus is learned first and its fine detail last. The first panel shows the bolus, noisy measurements of it, and the fit after a number of training steps. The second panel shows how much of each wave has been learned. *Try:* increase the number of steps with the plain network, then switch to the encoding and raise its scale from 1 to 15. *Simplified:* this is a formula for the order of learning, and **not** a trained network. The speed of each wave in the plain network is assumed.

**To remember.** Estimate the finest detail that the solution must contain, as a number of oscillations over the domain. If it is more than a few, a plain network will learn it late or not at all, and this can be seen as a curve that is too smooth.

### Encoding of the inputs

The remedy is to give the network the oscillations as inputs. In addition to a coordinate $x$ it receives the values

$$
\cos(b_1 x),\ \sin(b_1 x),\ \ldots,\ \cos(b_m x),\ \sin(b_m x)
$$

for a set of frequencies $b_1, \ldots, b_m$. The network then only has to combine oscillations that already exist and no longer has to build them from smooth functions. If the frequencies are drawn at random with a chosen spread $\sigma_F$, this is called an encoding with *random* Fourier features. Tancik et al. showed for regression that an ordinary network fails to learn high frequencies and that such an encoding removes the difficulty [Tancik et al. 2020, Abstract]. The encoding is not related to the Fourier layer of Lecture 2, which transforms whole functions.

The spread has to be chosen with care. If it is too small, the detail is still missing. If it is too large, the network also fits high-frequency detail that is not in the data [Tancik et al. 2020, A.4 Visualizing underfitting and overfitting in 2D]. Figure 3 shows both cases.

In pulsating flow the frequencies are known, because they are multiples of the heart rate. They need not be drawn at random.

**Our run.** We repeated the six beats of §2 and gave the network the sine and cosine of the first six harmonics of the heartbeat as additional inputs, also of the fifth, which does not occur in this flow. Apart from the wider first layer that these inputs require, nothing else was changed. The network therefore has 1,585 parameters in place of 1,297, so the size was tested separately (see below). All ten networks now learned the flow, with errors between 3.6% and 6.5% instead of 36% to 41%, in the same 10,000 steps with a falling step size. The additional parameters do not explain this. A plain network with 27 neurons in each layer and 1,621 parameters had errors of 32% to 41%. The harmonics also help without the equation. Shown the exact velocity, the networks with harmonics had errors of 0.8% to 1.6% instead of 42% to 46%. The plain network can represent the six beats too, and it learned them in a training six times as long (§2). In this example the harmonics thus save training steps.

> **Calculation.** Parameters of the two networks, three hidden layers of 24 neurons: Two inputs: 2 × 24 + 24 = 72; Two inputs and twelve for the harmonics: 14 × 24 + 24 = 360; Second and third layer: 2 × (24 × 24 + 24) = 1,200, output: 24 + 1 = 25; Together 1,297 and 1,585

> **Calculation.** Six beats with the harmonics 1 to 6 of the heartbeat as inputs: Ten networks: 3.6% to 6.5%; Without them: 36.2% to 40.8%

> **Calculation.** Six beats, plain network with 27 neurons in each of the three layers: Parameters: 2 × 27 + 27 + 2 × (27 × 27 + 27) + 27 + 1 = 1,621; Ten networks: 32.4% to 41.4%, median 37.1%; Median with 24 neurons: 37.9%, with the harmonics: 4.6%

Two limits remain. The wall is fitted poorly even in the successful networks: there the velocity was wrong by 8% to 18% of the mean velocity, against 7% to 12% for a single beat and 12% to 27% for the plain network after 60,000 steps. In addition, exact harmonics present every beat to the network in the same form. In a further run the heart rate was 5% higher than the one supplied, so that this was no longer true. The errors rose to between 10% and 18%, still far below those of the plain network. A heart rate that changes from beat to beat was not tested.

> **Calculation.** Velocity at the wall, which should be zero, root mean square over time, as a fraction of the mean velocity: Six beats: 29% to 43%; One beat: 7% to 12%; Six beats, harmonics as inputs: 8% to 18%; Six beats, 60,000 steps: 12% to 27%

> **Calculation.** Six beats, harmonics as inputs, heart rate of the flow 5% higher than that of the inputs: Ten networks: 9.9% to 17.8%

For PINNs the effect was large in published recipes. In the study of §3, removing the encoding raised the error from 0.058% to 44% [Wang et al. 2023, Table 2] on the Allen–Cahn equation, a standard test with reaction and diffusion, and from 1.0% to 43% [Wang et al. 2023, Table 3] on transport at high speed. But an encoding does not repair everything. For a one-dimensional wave equation Wang et al. tested their own encodings, without reporting repeated runs, and found that encodings alone left the error at 100% [Wang et al. 2020c, Table 1]. Only separate encodings for space and time together with automatic weights of the loss terms reduced it to 0.1% [Wang et al. 2020c, Table 1]. Two causes were present, and removing one of them showed little or no improvement: with automatic weights alone the error was still 88% [Wang et al. 2020c, Table 1].

**To remember.** Supply the frequencies that the physics prescribes, such as the harmonics of the heartbeat, and no higher ones than the data can support. If the encoding alone does not help, another cause may be hiding its effect.

## 5. Weights of the loss terms

**In short.** The terms of a loss compete for the same parameters. If one of them pulls much more strongly, the optimiser serves it and neglects the others, often the condition at the wall. Automatic methods adjust the weights during training so that all terms pull with similar strength. They were essential in some tests. In one test with noisy data, balancing the gradients did not reduce the error or even increased it, whereas weights for single points reduced it. Fixed weights gave the smallest error of all there, but they had been selected with the true answer at hand.

After scaling, all terms may begin at a similar size and still pull with different strength. What moves the parameters is not the value of a loss term but its gradient, and the gradient of the residual contains the derivatives of the equation.

### One term outweighs the others

Wang et al. recorded the gradients of each term during training on a two-dimensional wave problem with a known solution (the Helmholtz equation) (Wang et al. 2020a). The gradients of the boundary term were concentrated around zero and much smaller than those of the residual [Wang et al. 2020a, Section 2.2 Gradient pathologies in physics-informed neural networks]. The network satisfied the equation and fitted the boundary poorly, so that its solution was wrong by 16% [Wang et al. 2020a, Section 2.2 Gradient pathologies in physics-informed neural networks]. An equation without its boundary condition has many solutions, and the network had found one of the others.

The authors also explain when to expect this. For a solution that oscillates like $\sin(Cx)$, a bound on the gradient of the residual term grows like the fourth power of $C$, whereas the bound for the boundary term does not contain it [Wang et al. 2020a, Section 2.3 Gradient analysis for physics-informed neural networks]. It is the fourth power of §1 again: two derivatives, squared.

### Automatic weights

An automatic method makes the neglected term heavier during training. The most common type compares gradients. For each term $i$, the length of its gradient $\lVert\nabla_\theta L_i\rVert$ is computed, and a target weight is set to the sum of all lengths divided by its own,

$$
\hat\lambda_i = \frac{\sum_j \lVert\nabla_\theta L_j\rVert}{\lVert\nabla_\theta L_i\rVert} .
$$

After multiplication by these weights, all gradients have the same length. Because gradients fluctuate, the weight in use moves only part of the way in each update, $\lambda_i \leftarrow (1-\alpha)\lambda_i + \alpha\hat\lambda_i$. The number $\alpha$ between 0 and 1 is the speed of adjustment. Other methods derive the weights from the neural tangent kernel [Wang et al. 2020b, Abstract] or give every collocation point a weight of its own that grows with the residual accumulated there [Anagnostopoulos et al. 2023, Abstract]. The last kind is called residual-based attention (RBA).

In favourable cases the gain is large. On the Helmholtz problem, the automatic weights proposed by the authors reduced the error from 16% to 1.3% [Wang et al. 2020a, Figure 6]. In the recipe of §3, fast transport failed without them, with an error of 113% instead of 1% [Wang et al. 2023, Table 3].

### A test against a careful fixed choice

What is usually missing is a comparison with fixed weights that were themselves chosen with care. One study provides both. Höfler et al. estimate the active tension of heart muscle from its deformation, in a simulated cube of 10 mm with a known answer (Höfler et al. 2025). How muscle contracts is the subject of another series (see hc3), and here only the test of the weights is of interest. The training data contained noise, and each setting was repeated with ten starting values.

| Weights of the loss terms                         |     Error of the estimated tension |
|:--------------------------------------------------|-----------------------------------:|
| Fixed, first choice                               | 7.2% [Höfler et al. 2025, Table 1] |
| Automatic by gradients, fast adjustment ($\alpha = 0.5$) |  29% [Höfler et al. 2025, Table 1] |
| Automatic by gradients, slow adjustment ($\alpha = 0.1$) | 9.0% [Höfler et al. 2025, Table 1] |
| Residual-based attention                          | 4.6% [Höfler et al. 2025, Table 1] |
| Fixed, best of a systematic search                | 2.0% [Höfler et al. 2025, Table 2] |

One simulated muscle cube with 5% noise, measured by the authors of the study, who did not develop the automatic methods. The first four rows are means over ten starting values.

Balancing the gradients did not reduce the error of the tension in this test, and with fast adjustment it made it four times larger. With slow adjustment the error was comparable to that of the fixed weights, and according to the authors it varied less between the starting values. Weights for single points helped. The smallest error of all belongs to fixed weights that the authors found by scanning many combinations. This last row is not quite comparable with the others. The best weights were selected with the true tension at hand, which is not available in practice, and the table does not state that the value is a mean over starting values. It shows what fixed weights can achieve, and not what a user would find.

A possible reason for the harm is noise. Jekic et al. estimated the viscosity from synthetic noisy measurements, for Burgers’ equation and for the Navier–Stokes equations of a decaying vortex, and report that automatic weights tended to fail with noisy data [Jekic et al. 2025, Section 6 Conclusion]. They suspect that a data term with a growing weight makes it more profitable to fit the noise than to respect the equation [Jekic et al. 2025, Section 5.2 2D Taylor-Green Vortex]. In the same study, however, automatic weights were necessary for acceptable results [Jekic et al. 2025, Section 4.2 2D Taylor-Green Vortex, ‘4.2.1 Specific experimental setup’] for the vortex, whereas for Burgers’ equation the best results came without them [Jekic et al. 2025, Table 3]. Whether they help cannot be told in advance from these studies.

**To remember.** Begin with scaled equations and a small search over fixed weights, made on a synthetic case whose answer you know. Use automatic weights if one term still stalls. With noisy measurements, watch the weight of the data term, because it may grow until the network fits the noise.

Gradients that point in opposite directions

Weights change the length of a gradient but not its direction. If two gradients form an obtuse angle and one of them is much longer, a step against their sum mainly follows the longer one and can make the other term worse.

A calculation with two parameters shows this. Let the gradient of the wall term be $(1, 0)$, and let the gradient of the residual be ten times as long and form an angle of 120° with it. A small step $\eta$ against the sum of both reduces the residual term, but it *raises* the wall term by $4\eta$. Figure 4 shows the step.

> **Calculation.** A step along the sum of two gradients: Residual gradient: 10 × (cos 120°, sin 120°) = (−5, 8.66); Sum: (1 − 5, 8.66) = (−4, 8.66); Change of the wall loss: −η × (1, 0) · (−4, 8.66) = +4η

Weights that make the two gradients equally long prevent this, because the sum of two equally long gradients opposes neither of them. They do not remove the conflict. At 120° each term then falls only half as fast as it would alone, and at 180° neither moves. With three or more terms, two of them together can still outweigh a third.

> **Calculation.** Two gradients of length 1 at an angle: Fall of each loss per step, as a fraction of its fall alone: 1 + cos(angle); 120°: 1 − 0.5 = 0.5; 180°: 1 − 1 = 0

**Figure 4.** A step against the sum of two gradients can increase one of the losses. The arrows show the gradient of the wall term, the gradient of the residual term, their sum (dashed), and the sum after the opposing parts were removed. *Try:* reduce the angle below 90°, where the conflict disappears. *Simplified:* two parameters instead of thousands, and only infinitesimally small steps.

One group of methods removes the opposing part before the step. In the simplest version each of two conflicting gradients is projected onto the plane perpendicular to the other [Yu et al. 2020, Abstract]. It was introduced for networks with several tasks. Related methods for PINNs guarantee that the step does not oppose any of the terms [Liu et al. 2024a, Abstract]. A study of optimisers (§7) judges the gains of such methods as incremental [Wang et al. 2025a, Section 5 Gradient Alignment in Quasi Second-Order Optimization]. Its authors recommend an optimiser of another kind, so this is not an independent verdict.

**To remember.** If one loss term rises whenever another falls, compare the lengths and the directions of their gradients. Weights can correct unequal lengths, but they cannot remove opposite directions. Impose the wall condition exactly if this is possible (see Lecture 4), so that its term disappears.

## 6. Order of time

**In short.** In a problem that develops in time, the later state follows from the earlier one. A loss that adds all times at once does not know this, and a network can satisfy the equation at late times with a state that belongs to a wrong beginning. Causal weights keep the late times almost silent until the early ones are right. This helped greatly when it was the only remedy, and little when a recipe already contained several others. Training on short intervals, one after another, serves the same purpose.

A classical solver cannot make this mistake, because it calculates one moment after the other. A PINN receives all moments in a single loss.

### Late times fitted to a wrong beginning

The equation alone does not know the initial state. It only says how one state leads to the next. A concentration of zero everywhere, for example, satisfies the transport equation perfectly at all late times. It becomes wrong only through the bolus at the beginning. If the network reaches such a state at late times before the beginning has been learned, the residual there is already zero, and nothing pulls it away.

Wang et al. observed this for the Allen–Cahn equation. In their failed network the residual was large near the start and fell to nearly zero after half of the time interval [Wang et al. 2022a, Section 2 Physics-informed neural networks (PINNs), ‘PINNs can violate physical causality’]. The late times looked solved and were not. The authors conclude that a small residual at one time has a meaning only if the network is accurate at all earlier times [Wang et al. 2022a, Section 2 Physics-informed neural networks (PINNs), ‘PINNs can violate physical causality’].

### Causal weights

Their remedy, called causal weights here, divides the interval into $N$ slices in time. Let $L_i$ be the mean squared residual in slice $i$. The loss of each slice is multiplied by a weight that depends on all earlier slices,

$$
w_1 = 1, \qquad w_i = \exp\!\Big(-\varepsilon \sum_{j<i} L_j\Big) .
$$

As long as the earlier losses are large, the exponential is almost zero, and slice $i$ hardly contributes. When they have become small, the weight approaches one. The number $\varepsilon$ sets how small they must become. The weights are calculated from the present losses and then treated as constants, so the optimiser cannot gain anything by making early losses large.

Let the bolus travel along the artery for one second, divided into four slices of 0.25 s. In each slice it moves by 3 cm. Early in training the four losses may be 0.5, 0.4, 0.3, and 0.2 (values chosen by us). With $\varepsilon = 10$ the second weight is $e^{-5}$, about 0.007, and the fourth is $e^{-12}$, about six millionths. Only the first slice is trained. When its loss has fallen to 0.005, the second weight rises to 0.95, and the second slice joins. Figure 5 shows the rule.

> **Calculation.** Causal weights of four slices, ε = 10: Slice 2: e to the power −10 × 0.5 = 0.0067; Slice 3: e to the power −10 × 0.9 = 0.00012; Slice 4: e to the power −10 × 1.2 = 0.0000061; Slice 2 later: e to the power −10 × 0.005 = 0.95; Path in one slice: 11.9 cm/s × 0.25 s = 3.0 cm

**Figure 5.** Later slices of time wait until the earlier ones are right. Above, the position of the bolus in the middle of each slice. Below, the loss of each slice and the weight that follows from the rule. *Try:* reduce the loss of the first slice to 0.005 and watch the second weight rise, then increase $\varepsilon$ to 100. *Simplified:* the losses are set by hand, and no network is trained.

The choice of $\varepsilon$ is delicate. A very small value can leave the late times badly trained, and a large one makes training difficult, because the early losses must become very small before anything else is trained [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘Sensitivity on the causa…]. The authors therefore increase it in stages [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘Sensitivity on the causa…]. The weights also serve as a check: if some of them are still close to zero at the end, the late times were never trained.

**To remember.** Record the residual for each slice of time, and not only its sum. Late slices that are finished while early ones are not are a sign of this failure.

### Alone and within a full recipe

The evidence has two halves that belong together. In the first, causal weights were the only change. On the Allen–Cahn equation the error fell from 50% [Wang et al. 2022a, Table 1] to 0.14% [Wang et al. 2022a, Table 1], a factor of about 350, without another change of the method [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘A simple re-formulation’]. The training was not equally long, however: 200,000 steps for the first network [Wang et al. 2022a, Section 2 Physics-informed neural networks (PINNs), ‘An illustrative example’] and 300,000 for the second [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘A simple re-formulation’]. The loss of the first had barely changed after the first few thousand steps [Wang et al. 2022a, Section 2 Physics-informed neural networks (PINNs), ‘An illustrative example’], so the additional steps are unlikely to explain the difference.

> **Calculation.** Gain of causal weights alone: 0.498 ÷ 0.00143 = 348

In the second half, causal weights were removed from a complete recipe that also contained an encoding of the input and automatic weights of the terms (Wang et al. 2023). The error then rose by a factor of 1.5 to 2.7.

> **Calculation.** Loss of accuracy without causal weights: Allen–Cahn: 0.159 ÷ 0.0584 = 2.7; Transport: 1.49 ÷ 1.02 = 1.5; Kuramoto–Sivashinsky: 0.0258 ÷ 0.0142 = 1.8

| Equation              |                    Complete recipe |             Without causal weights |
|:----------------------|-----------------------------------:|-----------------------------------:|
| Allen–Cahn            | 0.058% [Wang et al. 2023, Table 2] |  0.16% [Wang et al. 2023, Table 2] |
| Transport at speed 80 |   1.0% [Wang et al. 2023, Table 3] |   1.5% [Wang et al. 2023, Table 3] |
| Kuramoto–Sivashinsky  | 0.014% [Wang et al. 2023, Table 5] | 0.026% [Wang et al. 2023, Table 5] |

Error with and without causal weights in one recipe. The third equation describes a disturbance that grows and becomes irregular. Repeated runs are not reported.

Both studies come from the same group, which introduced the method. Together they suggest that several remedies act on the same failure, so that the last one added contributes little. This is our reading, and the authors do not test it.

**Our run.** We tried causal weights on the six beats of §2, with 24 slices and nothing else changed. They did not rescue the training. In a first trial $\varepsilon$ began at 0.001, which proved so small that no slice was ever held back noticeably. The errors were as before, 35% to 41%. In a second trial it began at 0.1, and the errors ranged from 36% to 85%. The first beat did become more accurate than without the weights, with errors of 9% to 15% instead of 15% to 25%. But the early slices never became accurate enough for the later ones to join fully. Both trials had the length and the falling step size of the first run, which §2 identified as the reason for its failure. Causal weights do not remove this cause, and because they hold back late slices, they may need even more steps. The trials therefore show only that the weights are no substitute for a sufficient training.

> **Calculation.** Six beats with causal weights, 24 slices: First trial, ε from 0.001: 35.2% to 41.4%; Second trial, ε from 0.1: 35.5% to 84.9%; Second trial, first beat alone: 9% to 15%, last beat alone: 46% to 76%

**To remember.** Judge a remedy by what it adds to the training you already have. A large factor against a plain network says little about its value in a recipe with other remedies.

### Short intervals instead

The simplest way to respect the order of time is to train on a short interval, take the final state as the new beginning, and continue. Krishnapriyan et al. compared this with training on the entire interval at once, for a reaction with diffusion. With intervals of a tenth of the time the error was 1.2% instead of 51% [Krishnapriyan et al. 2021, Table 2]. Such a sequence needs one training per interval, and an error made in one interval is handed on to the next.

In the artery a wrong start fades with a time constant of 0.84 s, about one beat (see Lecture 1 §5). Errors at the end of one beat are therefore largely forgotten after the next few. For flow in a vessel, training beat by beat is a natural division. For the bolus, which keeps its shape and position, nothing is forgotten.

**To remember.** For a long interval, train a sequence of short ones before you build a more elaborate loss. Check the state at each transition, because the next interval treats it as exact.

## 7. Optimisers

**In short.** The usual optimiser, Adam, follows the gradient and knows little about the curvature. Methods such as L-BFGS estimate the curvature from earlier steps and can move quickly along flat directions. Whether a phase of L-BFGS after Adam is worthwhile is disputed. In one study it reduced the error up to fourteenfold, and in another it changed nothing. The two studies used very different training, and the difference suggests an explanation.

If a loss is badly conditioned, one can change the loss, which is the subject of §8, or use an optimiser that takes its curvature into account.

### Adam and L-BFGS

*Newton’s method* divides the step along each direction by the curvature of this direction. On a quadratic loss it reaches the minimum in one step, whatever the condition number. It needs the inverse of the Hessian, which is far too large for a network. L-BFGS is a quasi-Newton method: it approximates this inverse from the changes of the gradient during the last few dozen steps. In every step it also searches for a suitable step length along the chosen direction.

Two properties matter for its use. First, it needs exact gradients. If the collocation points change from step to step, the changes of the gradient no longer describe the curvature alone. It is therefore used with points that stay fixed, at least during each phase of L-BFGS. Second, methods of this kind are attracted to saddle points [Rathore et al. 2024, Section 6.2 Intuition From Optimization Theory], places where the gradient vanishes although the loss still falls in some direction. This is the usual argument for beginning with Adam and changing to L-BFGS later (Rathore et al. 2024).

### Two studies that disagree

Rathore et al. compared the three possibilities on transport, reaction, and wave equations, and reported the best result over four widths of the network [Rathore et al. 2024, Table 1]. Adam followed by L-BFGS had the smallest error on all three. Wang et al. compared Adam with and without a subsequent L-BFGS phase on four equations (Wang et al. 2025a). The errors hardly changed, by 4% of their value at most.

| Study and equation             |                                 Adam |                    Adam, then L-BFGS | Ratio |
|:-------------------------------|-------------------------------------:|-------------------------------------:|------:|
| Rathore, transport at speed 40 |  6.0% [Rathore et al. 2024, Table 1] | 0.42% [Rathore et al. 2024, Table 1] |    14 |
| Rathore, reaction              |                                 2.1% |                                 1.9% |   1.1 |
| Rathore, wave                  |                                  35% |                                 5.5% |   6.3 |
| Wang, wave                     | 0.0052% [Wang et al. 2025a, Table 3] |                              0.0051% |  1.01 |
| Wang, Burgers                  | 0.0082% [Wang et al. 2025a, Table 3] |                              0.0082% |  1.00 |
| Wang, Allen–Cahn               | 0.0022% [Wang et al. 2025a, Table 3] |                              0.0023% |  1.00 |
| Wang, Korteweg–De Vries        |  0.070% [Wang et al. 2025a, Table 3] |                               0.073% |  0.96 |

Error with and without a phase of L-BFGS. The ratio is the error with Adam alone divided by the error with both, and a value above 1 means that L-BFGS helped. The equations of the two studies are not the same, also where they bear the same name. [Calculation: Ratios from the printed errors: Rathore: 5.96 ÷ 0.419 = 14.2, 2.12 ÷ 1.92 = 1.10, 34.9 ÷ 5.52 = 6.3; Wang: 5.15 ÷ 5.08 = 1.01, 8.20 ÷ 8.20 = 1.00, 2.24 ÷ 2.25 = 1.00, 7.04 ÷ 7.33 = 0.96]

The conditions of the two studies differ in almost every respect.

|             | Rathore et al.                                                                                        | Wang et al.                                                                                                             |
|:------------|:------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------|
| Network     | plain, three hidden layers [Rathore et al. 2024, Section 2.2 Experimental Methodology]                | an architecture developed for PINNs, with encodings [Wang et al. 2025a, Section 6 Experiments, ‘Baselines’]             |
| Loss        | no automatic or causal weights described for these runs                                               | automatic weights and causal weights [Wang et al. 2025a, Section 6 Experiments, ‘Baselines’]                            |
| Points      | 10,000 fixed points [Rathore et al. 2024, Section 2.2 Experimental Methodology]                       | small batches with Adam, so the points change from step to step [Wang et al. 2025a, Section 6 Experiments, ‘Baselines’] |
| Steps       | 41,000 in total for each method [Rathore et al. 2024, Section 2.2 Experimental Methodology]           | not stated for the L-BFGS phase                                                                                         |
| Repetitions | five starting values [Rathore et al. 2024, Section 2.2 Experimental Methodology], best value reported | not stated for this table                                                                                               |

Conditions of the two comparisons. The entry “encodings” refers to the design of the network in the second study.

Our reading is this. In the first study conditioning limited the training. The network was plain, no other remedy was present, and the errors with Adam were between 2% and 35%. L-BFGS could remove this limit, and it did so on two of three equations. In the second study other remedies had already brought the errors below 0.1%, and whatever remained was not removed by L-BFGS. Neither study tests this explanation. The details of the L-BFGS phase in the second study, above all its number of steps and whether the points were kept fixed, are missing in the text we hold, so a poorly tuned phase cannot be excluded either.

**To remember.** Try L-BFGS after Adam if a plain network has stalled at an error of some per cent, with fixed points and double precision. If other remedies are already in place and the error is small, do not expect a gain from it.

### Methods that use more of the curvature

Even L-BFGS does not finish the task. In the first study it stopped before the end of the training, because its search found no acceptable step [Rathore et al. 2024, Section 7.1 Why is the Loss Under-optimized?], although the loss could still be reduced. The authors continue with a method of their own that solves the equations of Newton’s method approximately. The error fell further on all three equations, from 0.42% to 0.19% for transport, from 1.9% to 1.0% for the reaction, and from 5.5% to 1.3% for the wave [Rathore et al. 2024, Table 2]. Each step of this method took 5, 20, and 322 times as long as one of L-BFGS [Rathore et al. 2024, Section 7.4 Why Not Use NNCG Directly After Adam?] on these three equations, on the same type of graphics processor [Rathore et al. 2024, Section 2.2 Experimental Methodology].

A *natural gradient* measures a step by the change of the network’s output and not by the change of its parameters. How the change of the output is measured matters. Müller and Zeinhofer use the curvature of the loss itself, regarded as a function of the output [Müller and Zeinhofer 2023, 1. Introduction], and call their method the *energy natural gradient*. For small networks the step can be calculated exactly. With 257 parameters [Müller and Zeinhofer 2023, 4.1. Poisson Equation] on the two-dimensional Poisson equation with a known solution, the median error over ten starting values was 0.000024% [Müller and Zeinhofer 2023, 4.1. Poisson Equation], against 0.11% with Adam, which was given 400 times as many steps [Müller and Zeinhofer 2023, 4.1. Poisson Equation]. A natural gradient with a general measure of the output, which does not take the loss into account, did not converge at all [Müller and Zeinhofer 2023, 4.1. Poisson Equation] in the same test. The calculation of each step grows with the cube of the number of parameters, so this exact form is limited to small networks. It also depends on precision. In a repetition on the same equation, by authors who recommend another optimiser, the error of this method with 256 hidden units, reported as the best result over ten starting values, was 16% in single precision and 0.00006% in double precision [Wang et al. 2025a, Table 2].

SOAP comes from the training of large networks. It estimates the curvature for each layer of the network from an average over many recent steps, so it tolerates points that change from step to step. In the second study of the tables above it had a smaller error than Adam on all ten equations, by a factor between 1.9 and 19. The largest improvement was on a pair of reacting substances, from 0.36% to 0.019% [Wang et al. 2025a, Table 3]. On two of the ten equations another optimiser of the same family, Muon, was better. The training took about twice as long [Wang et al. 2025a, Section 6 Experiments, ‘Computational costs’] on the same type of graphics processor [Wang et al. 2025a, Table 7], with a range from 1.1 to 3.9 times over the ten equations, and the authors tested it within their own recipe.

> **Calculation.** Error with Adam divided by the error with SOAP, ten equations: wave 6.4, Burgers 2.0, Allen–Cahn 6.4, Korteweg–De Vries 2.1, Kuramoto–Sivashinsky 1.9, Grey–Scott 19.2, Ginzburg–Landau 3.1, cavity 8.1, Kolmogorov 6.4, Rayleigh–Taylor 14.0

> **Calculation.** Training time with SOAP divided by the time with Adam, ten equations: smallest, Rayleigh–Taylor: 21.73 h ÷ 20.23 h = 1.1; largest, Allen–Cahn: 5.83 h ÷ 1.48 h = 3.9

These methods show that much of the remaining error of a PINN is an error of training. The networks did not become larger, and their errors fell by large factors.

**To remember.** Compare optimisers at equal computing time and in double precision. A step of a curvature method can cost as much as hundreds of simpler ones, and its advantage can vanish in single precision.

## 8. Preconditioning

**In short.** The slow training of §1 has a classical remedy. Before the residual is squared, it is multiplied by an approximate inverse of the matrix, a preconditioner. The loss then resembles a comparison with the solution, although the solution is not known. In one study, neural operators trained in this way were compared with operators trained on solved cases. They were about as accurate for one equation, somewhat less accurate for a second, and more accurate for a third. The method requires a grid and an equation for which a good and inexpensive approximate inverse exists.

Solvers for linear systems have met the condition numbers of §1 for decades. They do not take a million steps, because they transform the system first.

### An approximate inverse in the loss

A preconditioner $P$ is a matrix that approximates the inverse of $A$ and is inexpensive to apply. Wen et al. insert it into the loss (Wen et al. 2026):

$$
L_\mathrm{pre} = \tfrac12\,\lVert P(A\mathbf u - \mathbf g)\rVert^2 = \tfrac12\,\lVert PA(\mathbf u - \mathbf u^*)\rVert^2 .
$$

Without a preconditioner, $P$ is the identity, and the loss is that of the residual. With the exact inverse it becomes the comparison with the solution [Wen et al. 2026, Section 1 Introduction, ‘Preconditioned Physics-Informed Training’], for which every curvature is one. The exact inverse would be pointless, since applying it means solving the problem. An approximation between the two is sufficient.

For the artery with 40 rings we mix the two extremes and take 95% of the identity and 5% of the inverse, after scaling the matrix so that its largest eigenvalue is one. The largest curvature remains at one. The smallest was 1 divided by 1,107, squared. The share of the inverse adds 0.05 before the square, so it becomes about 0.051 squared. The condition number of the loss falls from 1.2 million to about 390, and with 10% of the inverse to about 98. The third curve in Figure 1 shows this.

> **Calculation.** Condition number with a share of the inverse: 5%: 0.95 ÷ 1,107 + 0.05 = 0.05086, and 1 ÷ 0.05086² = 387; 10%: 0.90 ÷ 1,107 + 0.10 = 0.10081, and 1 ÷ 0.10081² = 98

The calculation explains why a rough approximation helps so much. The smooth errors are the ones with nearly vanishing curvature, and any share of the inverse lifts exactly these. In practice the approximate inverse comes from multigrid, a classical method that corrects the smooth part of an error on coarser grids. One can also describe the transformation in the language of §7: the optimiser stays the same, and the curvature is corrected in the loss.

**To remember.** If your equation already has a fast classical solver on a grid, use its preconditioner inside the loss. A rough one is enough, because the smooth errors are corrected first.

### Results for three equations

The study trained neural operators (see Lecture 2) and not PINNs, so the output is a set of values on a grid and $A$ is a real matrix. All methods were compared by the authors of the preconditioned loss, with three starting values each.

| Equation                                |         Preconditioned residual | Solved cases |                          Plain residual, same or similar network | Plain residual, DeepONet |
|:----------------------------------------|--------------------------------:|-------------:|-----------------------------------------------------------------:|-------------------------:|
| Poisson                                 | 5.1% [Wen et al. 2026, Table 1] |         4.7% |                                                              33% |                      21% |
| Allen–Cahn, one time step after another | 3.2% [Wen et al. 2026, Table 1] |         2.0% |                                                             5.3% |                      90% |
| Stokes flow, velocity                   | 1.6% [Wen et al. 2026, Table 1] |         3.3% | 31% [Wen et al. 2026, Section 3.3 Stokes Equation, ‘Discussion’] |                      40% |

Error on test cases, mean over three starting values. “Solved cases” are operators trained on solutions of a classical solver. In the fourth column the first two rows are FNOs whose residual uses finite differences, and the third is the authors’ own loss without the preconditioner, taken from their text. The last column is a different design of network, so it differs in more than the loss.

The first row is the case of §1: steady, elliptic, and badly conditioned. Here the preconditioner makes the difference between failure and success. In the second row the gain over the plain residual is small, a factor of 1.7. This agrees with §1, because the operator advances in short steps, which are well conditioned from the start. In the third row the plain residual failed as in the first, and its remaining error was smooth and of large scale [Wen et al. 2026, Section 3.3 Stokes Equation, ‘Discussion’], as the calculation of §1 predicts. With the preconditioner, the operator trained without solutions was more accurate than the one trained with them, and the authors have no clear explanation for this [Wen et al. 2026, Section 3.3 Stokes Equation, ‘Discussion’].

One observation returns to the question of §1, how much of the difficulty belongs to the network. The authors improved the preconditioner step by step. Below a condition number of about 1,000 to 10,000, further improvement hardly helped [Wen et al. 2026, Section 3.1 Poisson Equation, ‘Ill-Conditioning Prevents Physics-Informed Training’]. They attribute the remainder to the network itself [Wen et al. 2026, Section 3.1 Poisson Equation, ‘Ill-Conditioning Prevents Physics-Informed Training’], but they did not measure it.

The limits are those of the classical method. For problems dominated by transport, or for waves of high frequency, good preconditioners are often not available [Wen et al. 2026, Section 4 Conclusion and Limitations], and the study tested none. The steady flow in the artery is therefore a good candidate, and the bolus of contrast agent is not. A PINN of Lecture 1 has no grid and no matrix. Using the method there would require evaluating the network on a grid.

**To remember.** Consider a preconditioned loss when an operator is trained on a grid and its equation is steady and dominated by diffusion or friction. For transport, look to the order of time (§6) first.

## 9. Placement of points

**In short.** A PINN tests its equation only at chosen points. A fixed set can miss what lies between them. Drawing new random points during training costs almost nothing and is the fair baseline for every cleverer method. Points that follow the residual were better still where the solution has a sharp front. In one test, new random points gave no advantage over fixed ones when there were very many points or very few.

The residual is tested at collocation points, and Lecture 1 §2 showed that an error can hide between them completely. This raises two questions: where should the points lie, and should they stay there?

### Fixed points and new random points

Wu et al. compared ten ways to place the points, on four forward problems with at least ten repetitions each (Wu et al. 2022). Four of these ways are shown in the table.

| Placement                           |           Burgers, 2,000 points | Wave, 2,000 points | Diffusion, 30 points |
|:------------------------------------|--------------------------------:|-------------------:|---------------------:|
| Regular grid, fixed                 |   14% [Wu et al. 2022, Table 2] |                81% |                0.66% |
| Random, fixed                       |   13% [Wu et al. 2022, Table 2] |                68% |                0.74% |
| Random, drawn again during training |  1.7% [Wu et al. 2022, Table 2] |              0.72% |                0.12% |
| Following the residual (RAD)        | 0.02% [Wu et al. 2022, Table 2] |              0.09% |                0.11% |

Mean error for four of ten placements. RAD is the authors’ own method. Burgers’ equation develops a steep front, the wave has several frequencies, and the diffusion problem is smooth.

For the wave, the largest step in the table lies between the second and the third row. Merely drawing the points again reduced the error from 68% to 0.72%. For Burgers’ equation it reduced the error eightfold, and following the residual brought a much larger further gain. New points close the gaps in which an error could hide, and over the whole training the network sees far more places. New points in every step exclude an optimiser such as L-BFGS, which needs a set that stays fixed for a while (§7). A compromise is to change the points only from time to time. For RAD on Burgers’ equation the authors drew new points every 2,000 steps, of which 1,000 were steps of Adam and 1,000 of L-BFGS [Wu et al. 2022, Section 3.3 Burgers’ equation].

A comparison of a clever placement with a fixed grid therefore exaggerates its benefit. Against the grid, RAD is better by a factor of about 700 on Burgers’ equation, and against new random points by a factor of about 85. On the smooth problem the two are equal within their variation.

> **Calculation.** Gain of RAD on Burgers’ equation: Against the grid: 13.7 ÷ 0.02 = 685; Against new random points: 1.69 ÷ 0.02 = 84.5 (0.02% is printed with one digit, so both are rough)

**To remember.** Draw new random points during training as a default with Adam, and compare every adaptive method with this baseline and not with a fixed grid.

### Points that follow the residual

RAD draws the points with a probability that grows with the size of the residual, plus a constant so that no region is left empty. Both parts are needed. Without the first, the placement is uniform. Without the second, the points crowd at one place, and an error elsewhere is no longer noticed. For the bolus such a rule would place most points along its moving flanks.

Moving the points also changes what is minimised: the mean over points drawn with the density $q$ estimates $\int q\,\mathcal R^2$, so that regions with many points count more. The residual that is reported should therefore be computed on separate, evenly spread points.

Two conditions limit the result. The authors chose a rather small number of points in order to show the differences [Wu et al. 2022, Section 3.1 Summary]. And the benefit of drawing again was not present at every number. On the wave problem it was large with 4,000 points, but with 1,000 points neither fixed nor redrawn random points succeeded, and with 10,000 the fixed ones were already accurate [Wu et al. 2022, Section 3.5 Wave equation]. With few points, following the residual was much better than the other adaptive methods tested [Wu et al. 2022, Section 3.5 Wave equation]. If points are cheap, more of them can replace a clever placement. In three space dimensions and time they are not cheap.

The residual is only a guide. It is large where the equation is violated, which is not always where the error is large, as Lecture 1 §5 explains. A region with a wrong but smooth velocity attracts no points.

**To remember.** Let points follow the residual if the solution has fronts or thin layers whose place is not known in advance. If you know the place, such as the wall of a vessel, simply put more points there.

One network for each part of the domain

A related idea divides the domain, and not only the points. Each part receives its own small network, and additional conditions connect neighbouring parts. Within a small part the solution is simpler, and a detail that is fine on the scale of the whole vessel is broad on the scale of the part. This counteracts the spectral bias of §4.

The division also has a price. Hu et al. analysed both effects: simpler parts are easier to learn, but each network sees fewer points and is more prone to overfitting [Hu et al. 2021b, Abstract]. On five equations (Korteweg–De Vries, heat, transport, Poisson, and Euler) the divided networks were better, equal, or worse, depending on the problem and on the way of dividing.

**To remember.** Divide the domain if the solution has different character in different parts, for example along a vessel with a narrowing. For a smooth solution with few points, a single network is the safer choice.

## 10. From symptom to cause

**In short.** A stalled training can have several causes, and each has its own remedy. Recording the loss terms, the residual by time, and the output separately usually shows which one is at work. The order of the checks matters: errors in the code, missing scaling, and a training that is too short come first, because they imitate all other causes. Change one thing at a time, and repeat every comparison with several starting values.

The preceding sections went from cause to remedy. In practice one starts from the other end, with a curve of the loss that no longer falls.

### What to record

A single number for the loss is not enough. The following records cost little and separate the causes:

- each loss term by itself, without its weight
- the length of the gradient of each term, every few hundred steps
- the residual for each slice of time
- the output at a few fixed places, for example the velocity on the axis over time
- the step size, because a loss that no longer falls may only reflect a step size that has become small
- the same for at least five starting values

With a reference solution the error can be recorded as well. It is worth constructing one. For a simplified case of the same problem, such as steady flow in a straight vessel, the exact solution is often known, and a training that fails there will not succeed on the harder case.

**To remember.** Record the terms separately from the first run on. The sum of the loss hides exactly the information that distinguishes one cause from another.

### A table of symptoms

The checks are listed in the order in which we would make them. The last column separates what was measured from what is common practice, because not every row rests on a published comparison.

| Symptom                                                              | Likely cause                                                                                                       | First change                                                                                               | Basis                                            |
|:---------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------|:-------------------------------------------------|
| Residual does not vanish for a known solution inserted into the code | error in the code                                                                                                  | correct the code                                                                                           | practice, own check                              |
| Loss terms differ by many orders of magnitude at the start           | units                                                                                                              | dimensionless form (§3)                                                                                    | one study, own run                               |
| Loss flat after the step size has become small                       | training too short                                                                                                 | several times as many steps, step size large for longer (§2)                                               | own run                                          |
| The network fails also on a known answer without the equation        | the network or its training, and not the equation                                                                  | more steps or an encoding (§2, §4)                                                                         | own run                                          |
| Residual small, wall or start wrong                                  | weights of the terms                                                                                               | raise the weight of the wall, or impose the wall condition exactly (§5, Lecture 4)                         | several studies, both directions                 |
| Output too smooth, fast changes missing                              | spectral bias                                                                                                      | known frequencies as inputs, or a shorter interval (§4)                                                    | several studies, own run                         |
| Late times finished, early ones not                                  | order of time                                                                                                      | short intervals or causal weights (§6)                                                                     | several studies                                  |
| All terms fall slowly together, error some per cent, plain network   | conditioning                                                                                                       | L-BFGS after Adam, fixed points, double precision (§7)                                                     | two studies that disagree                        |
| The same on a grid, steady problem                                   | conditioning                                                                                                       | preconditioned loss (§8)                                                                                   | one study                                        |
| Residual small at the points, large between them in many places      | too few points                                                                                                     | new random points during training (§9)                                                                     | one study with ten methods                       |
| Residual large only close to one place                               | on the axis: the network has a slope there that the solution does not have. At a steep front: too few points there | on the axis: $r^2$ as input in place of $r$ (see Lecture 1 §5). At a front: more points there (§9) | own run of Lecture 1, one study with ten methods |
| Results differ strongly between starting values                      | any of the above                                                                                                   | more repetitions, then the rows above                                                                      | practice                                         |

From symptom to first change. “Own run” refers to the small trainings of this lecture, which show only what can happen.

The rows are not exclusive. In several studies above, two causes were present, and removing one of them changed nothing visible. If a change that should help does not, keep it in mind and combine it with the next one before discarding it.

The six beats of §2 illustrate the use of the table. The first row was checked by inserting the exact velocity into the residual of the program. It left 0.001% of the pressure gradient, as much as the numerical derivatives used for this check explain, whereas a density that is 10% too high on purpose left 9.5%. The code of the equation was therefore not the cause. The second row did not apply either, because the equations were scaled. The residual as a whole stayed at about 70% to 80% of the pressure gradient, both as root mean squares, or about 680 to 790 Pa/m. This is more than three times the mean gradient (§2). So the late times did not look finished while they were wrong. The output was far too smooth, with the pulse missing for whole beats. Three further rows of the table apply. The network also failed on the exact velocity without the equation (§2). The step size had become small, and with six times as many steps the plain network learned the flow. The output lacked the fast changes, and with the known harmonics as inputs ten networks learned it in the original number of steps. The wall was not fitted well either, with errors of about 30% to 40% of the mean velocity. A search that began there would have tried higher weights first. In a further run of ours, with ten starting values and weights of 100 for the wall and the start, the velocity at the wall was wrong by only 1% to 3% of the mean velocity, but the error of the whole velocity rose to between 44% and 54%.

> **Calculation.** The exact velocity inserted into the residual of the program, relative to the pressure gradient, root mean square: Numerical derivatives with a step of 0.001: 0.0053%; Numerical derivatives with a step of 0.0005: 0.0013%; Half the step leaves a quarter, as expected if only the numerical derivatives are inexact; Density 10% too high, step of 0.001: 9.5%

> **Calculation.** Six beats, weights of the wall and the start 100 instead of 1: Velocity at the wall: 1% to 3% of the mean velocity; Error of the velocity: 44.1% to 53.9%

**To remember.** Change one thing at a time, in the order of the table, and compare over several starting values. If nothing helps, shorten or simplify the problem until training succeeds, and then return step by step.

### When training is the wrong tool

Before a long search for the right recipe, one question should be asked: does the problem need a network? For the steady and the pulsating flow of this lecture a classical solver has no difficulty at all. The matrix with 40 rings is solved directly in a fraction of a second. A PINN is of interest where measurements have to be combined with the equation, or where unknown parameters are sought (see Lecture 1 §3). If the shape and the boundary conditions are known, however, a solver with an optimiser should be tried first (see Lecture 6 §6).

**To remember.** Solve the forward problem classically if you can, and use it to test your training. Keep the effort of a PINN for problems in which data or unknown parameters are part of the task and a solver with an optimiser does not suffice, for example because a boundary condition is missing.

## 11. Summary

**In short.** Training on an equation can stall because errors that are smooth hardly change the residual, because networks learn fine detail late, because loss terms compete, and because a loss over all times ignores their order. Scaling, known frequencies, short intervals, and new random points are simple and act early. Automatic weights and curvature methods help in some settings and not in others.

A physics-informed loss contains the square of an equation. On a grid of 40 rings in the artery, this turns a condition number of about 1,100 into one of 1.2 million, and the errors that disappear last are the smooth ones. A network has no such matrix, but it has the same squared equation and, in addition, preferences of its own: it learns broad shapes before fine detail.

Failures in networks begin at moderate difficulty, for example when a wave travels a few times through the domain or when a pulsating flow is followed over several beats. They are not inevitable, and their cause is not always the equation. In our own runs all networks learned one beat of the pulse and none learned six in the same number of steps. The same network also failed when it was shown the exact velocity. With six times as many steps, and a step size that stayed large for longer, it learned the six beats with errors of 6% to 10%. This failure shows the slow learning of fine detail and the effect of a step size that fell too early. It is no evidence for the conditioning of the equation.

The published remedies act on different causes, and their success depends on what else is in the recipe:

- Scaling the equations was indispensable in one published recipe, together with other components, and in our run it removed the dependence on the starting value.
- Encodings of the input helped greatly where fine detail was missing. In our run, known harmonics as inputs reduced the error over six beats from about 40% to about 5% in the same number of steps.
- Automatic weights were essential for some equations. In a test with noise, balancing the gradients did not reduce the error or even increased it, weights for single points reduced it, and a fixed choice, selected with the true answer at hand, gave the smallest error.
- Causal weights reduced the error by a factor of 350 alone and by a factor of up to 2.7 in a full recipe.
- L-BFGS after Adam helped in one study with plain networks and changed nothing in another with many remedies.
- A preconditioned loss removed most of the difficulty for steady problems on a grid.
- Drawing new random points gave most of the gain of adaptive placement for a wave with several frequencies, and a small part of it for a steep front.

**To remember.** First find the cause, then choose the remedy. Begin with what is simple and has a clear reason: correct code, dimensionless equations, enough training steps, known frequencies, short intervals, and new random points.

## 12. Open questions

- **Weights chosen in advance.** No study we read predicts from the equation and the data whether automatic weights will help or harm. A comparison would need fixed weights found by an equally careful search that does not use the true answer.
- **L-BFGS in a full recipe.** The disagreement of §7 could be settled by one experiment: the same equation and network, with the remedies added one by one, and an L-BFGS phase after each. We found no such study among the papers read for this lecture.
- **Preconditioning for transport.** A good approximate inverse for problems dominated by transport is an open question for classical solvers as well. Whether a rough one would suffice for a loss has not been tested in the papers we read.
- **Preconditioner and curvature method together.** Below a certain condition number the network itself seems to limit the training, and this is what curvature methods address. Whether the two gains add up is unknown to us.
- **Vessels.** The comparisons in this lecture use simple domains, mostly in one or two dimensions. In the papers we read, none of the remedies was compared systematically on flow in a realistic vessel.

**To remember.** Treat results on standard equations as candidates for your own problem and not as recommendations. The question that matters for a vessel, which remedy helps on a three-dimensional shape with noisy measurements, has hardly been examined.

## 13. Check yourself

**One question.** The loss of a PINN has stopped falling, and the error is large. Which training shows whether the equation is needed to explain this?

Answer

Train the same network for the same number of steps directly on the solution of the same problem, without the equation. A classical solver can supply this solution if no formula exists. A merely similar problem can be easier or harder to fit and is a weaker test. If the network also fails when it is trained on the solution itself, the equation is not needed to explain the failure, and the network or its training has to be changed. If it succeeds, the equation or its loss is involved.

**Explain**

1.  The losses $\tfrac12\lVert\mathbf u - \mathbf u^*\rVert^2$ and $\tfrac12\lVert A\mathbf u - \mathbf g\rVert^2$ have the same minimum. Why does gradient descent need so many more steps on the second, and which part of the error disappears last?
2.  Why can a network satisfy the transport equation perfectly at late times and still be completely wrong there?

**Estimate**

3.  Divide the cross-section of the artery into 100 rings. Estimate the condition number of the matrix and of the loss, and the number of gradient steps that reduce the smooth error to a tenth.
4.  A vessel of 1 mm radius carries blood with a mean velocity of 0.05 m/s and a viscosity of 3.5 mPa·s. What is the pressure gradient of steady flow, and by which factor does the squared residual exceed the squared wall error in SI units if both weights are one and the network returns the mean velocity everywhere, also at the wall?
5.  A bolus with a width of 0.5 cm moves through a segment of 20 cm. About how many oscillations over the segment does a network have to represent?
6.  The interval is divided into three slices with losses 0.2, 0.1, and 0.4, and $\varepsilon = 20$. What are the weights?

**Diagnose**

7.  A PINN of pulsating flow has a small loss at the wall and at the start. The velocity on the axis follows the mean of the pulse but not its peaks. Name the most likely cause and the first change.
8.  The loss of a PINN has been flat for thousands of steps at an error of 40%. The step size decreases during the training. Which two further trainings separate the equation, the network, and the step size as possible causes, and what does each result tell you?
9.  A colleague reports that a new method for placing points is 700 times better than a regular grid. What do you ask?

**Decide**

10. Your training on noisy measurements has stalled at an error of 5%, with a plain network, scaled equations, and points that are redrawn in every step. Would you add automatic weights, L-BFGS, or neither? State what you would look at first.
11. You want to train an operator without solved cases for steady flow in many vessel shapes, on a grid. Which change of the loss do you consider, and why would you not choose it for the transport of a contrast agent?

Answers

1.  The curvatures of the second loss are the squares of the eigenvalues of $A$. The step size is limited by the largest of them, which belongs to jagged errors, and this step is far too small for the smooth errors with their tiny curvature. With a step safely below the limit, the jagged errors fade at once and the smooth, large-scale part disappears last.
2.  The equation says only how one state follows from the previous one. A concentration of zero everywhere, for example, has no residual. That the state is wrong follows only from the beginning, and if the beginning has not been learned yet, nothing in the residual at late times shows this.
3.  The largest eigenvalue is $4 \times 100^2 = 40{,}000$ and the smallest 5.78, so the matrix has a condition number of about 6,900 and the loss one of about 48 million. The steps are 1.15 times this, about 55 million. [Calculation: 100 rings: 40,000 ÷ 5.78 = 6,920; Squared: 48 million, times 1.15 = 55 million]
4.  The gradient is $8\mu U/R^2 = 8 \times 0.0035 \times 0.05 / 0.001^2 = 1{,}400$ Pa/m. The squares are about 2 million and 0.0025, so the ratio is about 800 million. [Calculation: Vessel of 1 mm radius in SI units: 1,400² = 1,960,000 and 0.05² = 0.0025; Ratio: 784 million] It is larger than in the artery, although the vessel is smaller.
5.  The waves reach down to about two widths, 1 cm, so about 20 oscillations. [Calculation: Waves in a bolus of 0.5 cm: Finest wavelength: 2.07 × 0.5 cm = 1.04 cm; 20 ÷ 1.04 = 19]
6.  $w_1 = 1$, $w_2 = e^{-20 \times 0.2} = e^{-4} = 0.018$, and $w_3 = e^{-20 \times 0.3} = e^{-6} = 0.0025$. The loss of the third slice does not affect its own weight. [Calculation: Causal weights with ε = 20: e to the power −4 = 0.018; e to the power −6 = 0.0025]
7.  Spectral bias: broad shape right, fast changes missing. Give the network sine and cosine of the harmonics of the heartbeat as inputs, or train on a single beat. The weights of the wall and the start are not the problem, since both are fitted. Check also that the step size had not become small before the peaks were learned. Too few points in time can produce the same picture, which a training with more points and unchanged inputs would show.
8.  First, the same network on a known answer without the equation. If it fails there too, the equation is not needed to explain the failure, and the network or its training has to be changed. If it succeeds, the equation or its loss is involved. Second, the same training with several times as many steps or a step size that stays large. If the error now falls, the first training was too short or its step size fell too early. Only a training with the same number of steps and a larger step size separates these two. In §2 the first test showed that the equation was not needed for the failure, and the second that the step size had fallen too early. Neither excludes that the equation made the training harder.
9.  How it compares with new random points at the same number of points. In the comparison of §9 this baseline was itself eight times better than the grid, so a factor of about 85 remained. Ask also for the number of points, because with very many or very few the difference can disappear, and for the number of repetitions.
10. Look first at the loss terms separately, and at the output. With points that are redrawn in every step, L-BFGS cannot be used. It needs points that stay fixed during its phase. With noisy data, automatic weights can drive the network to fit the noise, so watch the data term. If all terms fall slowly together, fixed points and L-BFGS are a reasonable first trial. If one term stalls, a small search over fixed weights comes first.
11. A preconditioned residual, because steady flow is dominated by friction, and approximate inverses exist for such equations on a grid. For transport, good preconditioners are often missing, and the study cited in §8 did not test it.

## 14. Limits of the evidence

**In short.** Most comparisons were made by the authors of the method that won, on standard equations with known solutions. Repeated runs are often missing. The own calculations of this lecture concern a straight tube, and the own runs concern very small networks.

The table lists what each main result rests on.

Evidence by result

| Result                                                                           | Tested on                                                                   | Repetitions                               | Tested by                         | Main limit                                                                     |
|:---------------------------------------------------------------------------------|:----------------------------------------------------------------------------|:------------------------------------------|:----------------------------------|:-------------------------------------------------------------------------------|
| Plain PINNs fail at moderate transport speed (Krishnapriyan et al. 2021)         | one-dimensional equations, exact solutions                                  | at least ten                              | authors of the remedy             | one network size, L-BFGS only                                                  |
| Curvatures of trained networks (Rathore et al. 2024)                             | transport, reaction, wave                                                   | five starting values                      | authors of a new optimiser        | one-dimensional problems                                                       |
| Scaling, encoding, and other components removed one at a time (Wang et al. 2023) | standard equations, reference solutions                                     | none reported                             | authors of the recipe             | components interact                                                            |
| Encodings and automatic weights for a wave (Wang et al. 2020c)                   | one-dimensional wave equation, exact solution                               | none reported                             | authors of the method             | two remedies had to act together                                               |
| Automatic weights (Wang et al. 2020a)                                            | two-dimensional Helmholtz equation, exact solution                          | single trainings for the errors told here | authors of the method             | one weighting method                                                           |
| Automatic weights with noisy data (Jekic et al. 2025)                            | Burgers’ equation, and a vortex in two and three dimensions, synthetic data | thirty starting values                    | authors who used existing methods | no table compares trainings with and without the weights                       |
| Loss weights in muscle (Höfler et al. 2025)                                      | one simulated cube, 5% noise                                                | ten starting values                       | authors of the approach           | best fixed weights chosen with the true value, preprint                        |
| Causal weights alone (Wang et al. 2022a)                                         | Allen–Cahn equation                                                         | none reported in the table                | authors of the method             | 300,000 against 200,000 steps                                                  |
| Adam and L-BFGS (Rathore et al. 2024) (Wang et al. 2025a)                        | three and four equations                                                    | five, not stated                          | authors of other optimisers       | conditions differ in almost every respect                                      |
| Energy natural gradient (Müller and Zeinhofer 2023)                              | two-dimensional Poisson equation, 257 parameters                            | ten starting values                       | authors of the method             | small networks                                                                 |
| Preconditioned loss (Wen et al. 2026)                                            | three equations, operators on grids                                         | three starting values                     | authors of the method             | no transport, preprint                                                         |
| Placement of points (Wu et al. 2022)                                             | four forward problems                                                       | at least ten                              | authors of the winning method     | number of points chosen to show differences                                    |
| Our runs                                                                         | bolus, steady flow, one and six beats                                       | ten starting values, all reported         | ourselves                         | very small networks, one optimiser, further runs added after the first results |

What the main results rest on.

**To remember.** Look for a comparison by someone who gains nothing from the winner. Among the papers read, the closest are the test of loss weights in muscle and the comparison of Adam with L-BFGS, in which the authors tested methods of others.

Three further limits concern our own material. The condition numbers belong to one velocity per ring in a straight tube, and another discretisation gives other numbers with the same growth. The main runs used one size of network and one course of the step size. The failure on six beats holds only for that training: a longer one, whose step size fell more slowly, reduced the errors to between 6% and 10% (§2). A slightly larger plain network, with 27 instead of 24 neurons in each layer, failed in the same way (§4). Much larger networks were not tested. The explanation of the disagreement in §7 is our reading and has not been tested.

**To remember.** Use the numbers of this lecture to understand the causes and their order of magnitude. For your own problem, repeat the comparison with your equation, your noise, and several starting values.

## Further reading

- Krishnapriyan et al., a clear study of failing PINNs on simple equations, with training by increasing difficulty and in short intervals (Krishnapriyan et al. 2021).
- Wang et al., a practical guide to training PINNs, with tables that remove one component at a time (Wang et al. 2023).
- Rathore et al., curvature of the loss of trained networks, and the reasons for combining Adam with L-BFGS (Rathore et al. 2024).
- De Ryck and Mishra, a mathematical review that connects the training speed with the squared operator and the kernel (De Ryck and Mishra 2024).
- Wen et al., the residual with a preconditioner for neural operators (Wen et al. 2026).
- Dangel et al. and Guzmán-Cordero et al., two ways to make natural gradients affordable for larger networks (Dangel et al. 2024) (Guzmán-Cordero et al. 2025).
- The background module M2 §6 and §7, on linear systems, condition numbers, and multigrid.

Papers read and notes

The matrix of §1 uses rings of equal width, one velocity in the middle of each ring, and the velocity zero at the wall, half a ring from the last value. The eigenvalues were computed in a sense that counts each ring with its area, and the numbers of steps assume that the gradient is taken in the same sense. In this sense the matrix is its own adjoint, so that the Hessian of $L_\mathrm{eq}$ is $A^2$. With the ordinary scalar product it would be neither $A^2$ nor $A^\top A$, because the areas of the rings enter. The computed smallest eigenvalue is 5.782 for 40 rings, and the exact one for infinitely many rings is $2.4048^2 = 5.783$.

Our runs: scripts and results are stored with the lecture. The first experiment was the bolus of §2, for which we expected a failure over the long distance. It did not occur. The experiment with one and six beats was designed afterwards, and its first four settings were fixed before the first of them was run. The strict causal weights were added after the weak ones had finished. The further runs of §2, §4, and §10 were added after a check of this lecture had questioned the first explanation, which blamed the equation among other causes. All their settings were fixed before the first of them was run, and all results are stored. The check of §10 with the exact velocity (`runs/exact_check.py`) also compared the derivatives that the program computes for a network with automatic ones, and they agreed to rounding. It uses the constants and the driving pressure of the program, and it does not test the training loop. One setting is not described in the text: one beat with the exact velocity shown and no equation, which all ten networks learned.

The numbers of the muscle test come from different tables of the same paper, which average in a different order. Its main table reports 4.9% for residual-based attention, and its supplement 4.6%.

## References

- Anagnostopoulos et al. 2023. Residual-based attention in physics-informed neural networks. https://arxiv.org/abs/2307.00379
- Dangel et al. 2024. Kronecker-Factored Approximate Curvature for Physics-Informed Neural Networks. https://arxiv.org/abs/2405.15603
- De Ryck and Mishra 2024. Numerical analysis of physics-informed neural networks and related models in physics-informed machine learning. https://arxiv.org/abs/2402.10926
- Guzmán-Cordero et al. 2025. Improving Energy Natural Gradient Descent through Woodbury, Momentum, and Randomization. https://arxiv.org/abs/2505.12149
- Hu et al. 2021b. When Do Extended Physics-Informed Neural Networks (XPINNs) Improve Generalization?. https://arxiv.org/abs/2109.09444
- Höfler et al. 2025. Physics-informed neural network estimation of active material properties in time-dependent cardiac biomechanical models. https://arxiv.org/abs/2505.03382
- Jekic et al. 2025. Examining the robustness of Physics-Informed Neural Networks to noise for Inverse Problems. https://arxiv.org/abs/2509.20191
- Krishnapriyan et al. 2021. Characterizing possible failure modes in physics-informed neural networks. https://arxiv.org/abs/2109.01050
- Liu et al. 2024a. ConFIG: Towards Conflict-free Training of Physics Informed Neural Networks. https://arxiv.org/abs/2408.11104
- Müller and Zeinhofer 2023. Achieving High Accuracy with PINNs via Energy Natural Gradient Descent. https://proceedings.mlr.press/v202/muller23b/muller23b.pdf
- Rahaman et al. 2018. On the Spectral Bias of Neural Networks. https://arxiv.org/abs/1806.08734
- Rathore et al. 2024. Challenges in Training PINNs: A Loss Landscape Perspective. https://arxiv.org/abs/2402.01868
- Tancik et al. 2020. Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains. https://arxiv.org/abs/2006.10739
- Wang et al. 2020a. Understanding and mitigating gradient pathologies in physics-informed neural networks. https://arxiv.org/abs/2001.04536
- Wang et al. 2020b. When and why PINNs fail to train: A neural tangent kernel perspective. https://arxiv.org/abs/2007.14527
- Wang et al. 2020c. On the eigenvector bias of Fourier feature networks: From regression to solving multi-scale PDEs with physics-informed neural networks. https://arxiv.org/abs/2012.10047
- Wang et al. 2022a. Respecting causality is all you need for training physics-informed neural networks. https://arxiv.org/abs/2203.07404
- Wang et al. 2023. An Expert's Guide to Training Physics-informed Neural Networks. https://arxiv.org/abs/2308.08468
- Wang et al. 2025a. Gradient Alignment in Physics-informed Neural Networks: A Second-Order Optimization Perspective. https://arxiv.org/abs/2502.00604
- Wen et al. 2026. Preconditioned Physics-Informed Neural Operator Training. https://arxiv.org/abs/2609.36216
- Wu et al. 2022. A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks. https://arxiv.org/abs/2207.10289
- Yu et al. 2020. Gradient Surgery for Multi-Task Learning. https://arxiv.org/abs/2001.06782
