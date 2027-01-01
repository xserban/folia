# Hybrid solvers

Source: https://xserban.github.io/folia/pde-foundation-models/posts/fm4-hybrid-open-problems/ · Version 0.33 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Kochkov et al. 2021, II.2 Learned solvers, ‘II.2.1 Learned interpolation (LI)’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a trained network and a classical solver can share a calculation, what an error of the network then costs, and which simpler methods such a hybrid has to beat. The lecture closes the series on foundation models. It can be read without the three before it, except for the last two sections and the final exercise, which refer to them. Readers from machine learning find the iterative solution of linear systems in the background module M2 §6 and §7, and the pulsating flow in a tube in M5 §7.*

## Introduction

A classical solver divides a vessel into small cells and satisfies the equations of the flow in each of them, step by step. It is slow, and its result can be checked: the cells can be made smaller, and the remaining error in the equations is known. A trained network answers at once, and its result carries no such check. It is therefore natural to combine the two. A *hybrid solver*, as the word is used here, is a calculation in which a classical method computes one part and a trained network another.

Such a combination does not automatically keep the best of both. If the network supplies one term of the equation, a small error enters every later step, and the solver calculates an accurate solution of an equation that is slightly wrong. If the network only proposes a starting point, and the solver then continues until the correct equation is satisfied, the same error costs only computing time, provided that the solver converges, that the problem has a single solution, and that the solver is not stopped too early. The lecture follows this distinction, asks what published hybrids were compared with, and ends with the question of the whole series.

**Running example.** An artery of the made-up family used in this series has a radius of 4 mm and a mean flow of 6 mL/s. It is straight and rigid, the viscosity is 3.5 mPa·s, and the density is 1,060 kg/m³. The flow now pulsates at 72 beats per minute. A simplified model describes it by one number at each moment, the mean velocity over the cross-section, and therefore needs a formula for the friction at the wall. §2 fits this formula to the exact solution and examines what happens to quantities that were not fitted. No patient stands behind the example, and no network was trained. A straight tube also hides the main difficulty of real patients, the shape of their vessels. The example explains a mechanism and is no evidence for or against any published method.

The main published case for vessels is a preprint by Rubio et al. They replaced the resistances and inertias in simple models of arteries by learned ones, and the pressure error against a three-dimensional simulation fell to between about a half and a quarter in three groups of vessels (§4).

**Outline.** §1 separates learned parts that replace a term from those that start or accelerate a solver. §2 contains the main calculation, the friction in a pulsating flow. §3 explains why a learned term should be trained while the solver runs, and §4 reports the vessel models. §5 asks which simpler methods a hybrid has to beat, and at which accuracy. §6 places a pretrained model of the kind described in Lecture 1 beside a solver. §7 closes the series.

**To remember.** Ask of every hybrid solver which part is learned, and whether a calculation with the correct equation still follows it. The answer shows whether an error of the network delays the result or changes it. An error in the shape of the vessel or in the inflow remains in both cases, and so does the error of a grid that is too coarse.

## 1. Replacing or accelerating

**In short.** A learned part can replace a term of the calculation, or it can only start or speed up a solver that continues until the correct equation is satisfied. In the first case an error of the network changes the result. In the second it costs only time, under four conditions: the solver converges, the problem has a single solution, the stopping rule measures the error in the correct equation strictly enough, and the time suffices to fulfil it. Neither role corrects a wrong shape, a wrong inflow, or a grid that is too coarse. In a published solver for networks of arteries, a learned part sits inside an iteration. The iteration converged also for cases unlike those of the training, but the errors there were about six times as large as for familiar ones. How much of this comes from the learned part was not measured.

### A replaced term

Many calculations contain a term that is unknown or too expensive to resolve. Turbulent eddies smaller than a cell are one example, and the friction at the wall in a model that knows only the mean velocity is another. The formula that stands for such a term is called a closure. A network can take its place, and the solver then uses the output of the network as if it were exact.

Nothing in the solver detects an error of this term. Smaller cells and shorter time steps bring the calculation closer to the solution of the equation *with the learned term*, and this equation is not the original one. A replacement can still be an improvement, because the classical formula that it replaces is often crude. The comparison is then between two approximations, and the better one has to be found by a test.

Some replacements are built so that their error is limited. Kochkov et al. let a network choose only the weights with which neighbouring velocities are averaged, inside a solver that balances the flow into and out of each cell (Kochkov et al. 2021). The scheme is designed to remain accurate as the cells become smaller [Kochkov et al. 2021, II.2 Learned solvers, ‘II.2.1 Learned interpolation (LI)’]. Refinement then remains a meaningful check, unlike for a closure.

**To remember.** Test a solver with a replaced term against the original problem. Refining its grid shows only how accurately the changed equation is solved.

### A starting guess

A large system of equations is usually solved by iteration: a first guess is improved in many steps, until the equations are satisfied to a chosen tolerance. Two things can be learned here without touching the equations. A network can propose the first guess, or it can propose how the remaining error is corrected in each step, which is the role of a preconditioner.

Consider a solver that divides the error by ten in every ten iterations. From zero, with an error of 100%, it needs 30 iterations to reach 0.1%. If a network supplies a guess with an error of 10%, it needs 20. If the network fails and its guess is wrong by 300%, it needs 35, and the final result is the same within the tolerance. The advantage depends on the tolerance. For an error of 0.0001% the numbers are 60 and 50, so the saving falls from a third to a sixth.

> **Calculation.** Iterations of a solver that divides the error by ten in every ten iterations: Start at zero, error 100%: 30 iterations to 0.1%, 60 to 0.0001%; Start with an error of 10%: 20 and 50; Start with an error of 300%: 35 and 65

Um et al. measured such a head start with their own method, in 100 simulated test cases [Um et al. 2020, B.4 Inference of Initial Guesses for Conjugate Gradient Solvers, ‘Results’]. They calculated a pressure field in two dimensions by the conjugate gradient method, a standard iteration. To an accuracy of 10⁻³ it took 122 iterations from zero and 30 from the guess of their best network [Um et al. 2020, Table 1]. The best network had been trained together with five steps of the solver. Another one had been trained only to make the error in the equation, the residual, small, and from its guess the solver needed 79. A guess that nearly satisfies the equation is thus not necessarily the best one to start from. At 10⁻⁶ the iterations of the two were 167 and 181 [Um et al. 2020, Table 5], so most of the difference between them had disappeared. The article does not give the number from zero at this accuracy. It counts iterations and not seconds, and the time of the network comes in addition.

A saving of iterations is also no proof that the method is fast. McGreivy and Hakim reviewed published comparisons of learned and classical methods for flows and related equations (McGreivy and Hakim 2024). Among the studies in which a network accelerates an iterative solver, at least three passed their test for a fair comparison. Others failed because a much better classical method exists for the problem. One of these is a study in which a network supplies the first guess [McGreivy and Hakim 2024, Supplementary Information]. It counted iterations at equal accuracy, but its rival was a weak iteration for this problem [McGreivy and Hakim 2024, Supplementary Information]. Even if the result of such a hybrid is as good as that of the solver, it can arrive later than that of a better solver without a network (§5).

**To remember.** Measure a learned guess by the iterations and the time that it saves at your tolerance. A small error in the equation does not show that the saving is large. Report failures as well: how often the solver did not converge from the guess, and the time lost before it was started again without the network.

### Conditions

The statement that an error costs only time holds under four conditions.

- **The solver converges from the proposed start.** For the pressure problem above this is assured. A solver for a nonlinear problem can fail to converge from a poor guess.
- **There is only one solution.** A nonlinear problem can have several, and the guess then decides which one is found. Behind a symmetric narrowing, for example, the jet can attach to one wall or to the other.
- **The stopping rule sees the error.** It has to refer to the correct equation, because a solver with a learned term checks only the changed one. It also has to be strict enough. With a tolerance of 10%, a guess with an error of just under 10% is accepted as it is, and the solver has corrected nothing. Moreover, solvers measure the error in the equation, which is not the error of the solution. The two can differ by a large factor. In the artery of pn1 §5, in the series on physics-informed networks, an equation error of 3.6% can belong to a velocity that is wrong by 5% or by only 0.03%, depending on the shape of the error.
- **The time suffices.** If the solver is stopped after a fixed number of iterations, a poor guess leaves a larger error in the result. In the calculation above, the guess that is wrong by 300% would end at 0.3% after 30 iterations, and not at 0.1%.

A learned preconditioner has to satisfy three more. It may change the path of the iteration, but it must not change the equations that are finally satisfied. It must also not suppress a part of the error almost completely, because the iteration then hardly corrects this part. The stopping rule should therefore use the error in the original equations, and not the one after the preconditioner, in which the suppressed part is invisible. Finally, the iteration has to permit it. The ordinary conjugate gradient method assumes that the preconditioner is the same in every step. A network whose correction changes from step to step needs a variant made for this case.

If all this is fulfilled, the result is as good as that of the solver, and not better. The error of the grid remains, because the stopping rule concerns only the equations on the chosen grid. How far their solution is from that of the differential equation has to be estimated with a finer grid. A wrong shape of the vessel, a wrong inflow, or a wrong condition at the outlets leads to a converged and wrong flow.

**To remember.** For a nonlinear problem, start the solver from two different guesses. If the results differ, repeat both with a stricter tolerance. If the difference remains, the guess has decided the result, and the learned part is no longer a mere accelerator. Two starts that agree are no proof that only one solution exists.

### A learned part inside an iteration

The two roles can be difficult to tell apart. Zhao et al. calculate the pulsating flow in a network of arteries with a one-dimensional model (Zhao et al. 2026). They divide the network into its branchings, solve each branching by itself, and exchange the waveforms at the joints until neighbouring branchings agree. This is a classical iteration. The solver for the single branching, however, is replaced by a trained operator [Zhao et al. 2026, Section 6.4 Network-Level Performance].

The iteration removes the disagreement at the joints. It cannot remove an error that the operator makes within a branching, because no classical solver follows. In the terms of this section, the learned part is a replacement, although it stands inside an iteration that converges. The table compares two versions of the same iteration in the tree of 55 arteries, one with the operator and one with a classical solver for each branching. Both were stopped after 30 rounds.

| Virtual subjects                                   | Part for the single branching |             Error of the pressure |            Error of the velocity |
|:---------------------------------------------------|:------------------------------|----------------------------------:|---------------------------------:|
| Like those of the training                         | trained operator              |  1.2% [Zhao et al. 2026, Table 9] |                             2.2% |
| Like those of the training                         | classical solver              |  0.8% [Zhao et al. 2026, Table 6] | 1.7% [Zhao et al. 2026, Table 6] |
| Prematurely stiff arteries and high blood pressure | trained operator              | 7.6% [Zhao et al. 2026, Table 10] |                              12% |
| Prematurely stiff arteries and high blood pressure | classical solver              |                      not reported |                     not reported |

Mean difference from a classical one-dimensional solver for the entire tree. Simulated virtual subjects, about 180 like those of the training (a tenth of 1,783 [Zhao et al. 2026, Section 6.1 Experimental Setup, ‘Datasets’]) and 32 with stiff arteries and high blood pressure [Zhao et al. 2026, Section 6.7 OOD with Elastic Vascular Aging and Hypertension]. Preprint, authors testing their own method.

For subjects like those of the training, the values of 1.2 and 2.2% are thus not the error of the operator alone. Much of the difference is also present without a network. It became smaller with more rounds: with a classical solver in the branchings and 50 rounds, it was 0.14 and 0.31% [Zhao et al. 2026, D.1 Convergence vs. network size]. For the unusual subjects the operator had errors about six times as large, and every one of these calculations converged, according to the authors [Zhao et al. 2026, Table 10]. How much of this increase comes from the operator is not known, because the classical version was not reported for them. The speed of the method is discussed in §5.

The study also contains an example of the fourth condition, without any network. For a smaller network of seven arteries, the authors stopped the iteration after 20 rounds, here with a classical solver for each branching. Started from a simplified model of the vessels, it reached an error of the pressure of about 0.01%, and started from zero 7.5% [Zhao et al. 2026, Section 6.2 Warm-Start Ablation]. With a fixed number of rounds, the start determined the accuracy and not only the time.

**To remember.** Do not take the convergence of an iteration as a sign that a learned part inside it is right. Convergence shows that the parts agree with one another. Ask in addition for the error against a solver without the learned part, also for cases unlike the training.

### One problem with both roles

Gueyffier tested both roles on one problem, the slow, steady flow inside closed curves of different shape, in two dimensions (Gueyffier 2026). The equations are linear, and an exact solver exists. The network learned a correction that belongs to the boundary and depends on its shape.

| Role of the learned correction        | Shapes like those of the training                                                                                                    | Shapes outside                                                                                                                                                                                                                                   |
|:--------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Replaces the solution at the boundary | error of the velocity in the fluid 0.2% [Gueyffier 2026, Section 9 Closing the coupling: an end-to-end learned bounded-domain solve] | in a separate test, the error at the boundary rose about 42-fold [Gueyffier 2026, Section 6 Geometric generalization, validated and bounded, ‘Interpolation generalizes; ex…] when the deformation was 2.4 times the largest one in the training |
| Accelerates the exact solver          | 4 instead of 12 iterations, with the solution of the exact solver [Gueyffier 2026, Section 12 Conclusion]                            | not reported                                                                                                                                                                                                                                     |

Two roles of a learned correction in slow viscous flow, tested by its author. Preprint, mathematical shapes, no vessels.

In the author’s words on a further comparison with another network, the exact part “does not rescue” the learned correction outside the training [Gueyffier 2026, Section 10 Data efficiency: the split against black-box and geometry-aware baselines, ‘A…]. A calculation that is exact in all parts but one is only as reliable as this one part. The author attributes the weakness to the form of this correction, which describes the whole shape at once, and not to learned corrections in general [Gueyffier 2026, Section 10 Data efficiency: the split against black-box and geometry-aware baselines, ‘A…]. A form that uses only the neighbourhood of each point reduced it. For the accelerated solver the preprint gives iterations and no time. It also limits its own result: the method presupposes a linear flow with a known elementary solution, and the transfer to nonlinear flow is open [Gueyffier 2026, Section 12 Conclusion]. Blood flow in a large artery is nonlinear.

**To remember.** If you may choose, let a network start or accelerate a solver before you let it replace a term. Check the four conditions first, state the saving at the tolerance that you need, and compare the time with that of the best classical solver. At a strict tolerance, a head start saves a smaller share of the work.

## 2. Friction in a pulsating flow

**In short.** A simplified model of a pulsating flow uses the wall friction of a steady flow. In our example, for a given pressure gradient, its velocity swings by 23% too much at 72 beats per minute. A formula with two fitted numbers removes this error completely at this rate. It is less accurate at other rates, and it makes the steady flow a third too small. A comparison of the swings alone does not reveal this, whereas one of the whole curve with its mean does. A formula of a better form, also with two numbers, is right in steady flow and at the fitted rate. This is a calculation for one made-up artery, and no network was trained.

### The simplified equation

The mean velocity $U$ over the cross-section of a straight artery changes because the pressure gradient $G$ drives the flow and the wall slows it down. In a steady flow the velocity profile is a parabola (Poiseuille flow), and the friction is $8\mu U/R^2$, with the viscosity $\mu$ and the radius $R$. The simplified model uses this friction also when the flow pulsates:

$$
\rho\,\frac{dU}{dt} = G(t) - \frac{8\mu}{R^2}\,U .
$$

Here $\rho$ is the density. The left side is the inertia of the blood. Many models of whole vessel networks contain this equation, for example the one in §4.

In a pulsating flow the profile is no parabola. At the wall itself the fluid is at rest. Close to it, where the friction dominates, the velocity follows a change of the pressure gradient with little delay, whereas the fluid in the centre lags behind because of its inertia. The velocity therefore rises more steeply from the wall, and the friction is larger than the formula says. How strongly this matters depends on the Womersley number, $\mathrm{Wo} = R\sqrt{\omega\rho/\mu}$, where $\omega$ is 2π times the number of beats per second. In a rigid straight tube the pulsating flow has an exact solution, Womersley flow (see the background module M5 §7), so that the simplified model can be tested.

In the artery, Wo is 6.0 at 72 beats per minute. The steady part of the flow needs a pressure gradient of 209 Pa/m and has a mean velocity of 11.9 cm/s. In addition, the gradient swings up and down as a sine curve, by 1,000 Pa/m in each direction, a round value chosen by us. This largest deviation from the mean, the amplitude, is called the swing here, for the gradient and for the velocity. For a sine curve, the simplified equation gives the swing of the velocity as the swing of the gradient divided by $\sqrt{(\omega\rho)^2 + (8\mu/R^2)^2}$. The first term under the root stands for the inertia, and the second for the friction. The velocity then swings by 9.9 cm/s according to the exact solution, and by 12.2 cm/s in the simplified model, which is 23% too much. The two curves also differ slightly in their timing. Their largest difference during the beat is 24% of the exact swing.

> **Calculation.** The pulsation at 72 beats per minute: Rate in radians: 2π × 72 ÷ 60 s = 7.54 per second; Wo = 4 mm × √(7.54 per s ÷ 3.30 mm²/s) = 6.0

> **Calculation.** Steady part: Mean velocity: 6 mL/s ÷ (π × (4 mm)²) = 11.9 cm/s; Pressure gradient: 8 × 0.0035 Pa·s ÷ (0.004 m)² × 0.119 m/s = 1,750 × 0.119 = 209 Pa/m

> **Calculation.** Swing of the mean velocity at 72 beats per minute for a gradient that swings by 1,000 Pa/m: Inertia: 7.54 per s × 1,060 kg/m³ = 7,992 Pa·s/m²; Friction of steady flow: 8 × 0.0035 ÷ 0.004² = 1,750 Pa·s/m²; Simplified: 1,000 ÷ √(7,992² + 1,750²) = 12.2 cm/s; Exact, from the formula for an oscillating flow in a tube: 9.9 cm/s; 12.2 ÷ 9.9 = 1.23

> **Calculation.** Difference of the two sine curves: Its height is 2.4 cm/s, or 24% of the exact swing; The sizes differ by 23%, and the simplified curve lags by 2.7 more degrees of the 360° of a beat

This second measure is used from here on: the largest difference between model and exact solution during a beat, divided by the exact swing, and for steady flow divided by the steady velocity. The equation is linear, so that the steady part and the pulsating part can be examined separately, and the size of the swing does not matter for these ratios. All of them hold for a given pressure gradient.

**To remember.** Estimate the Womersley number before you use the friction of a steady flow for a pulsating one. Below 1 it is a good approximation. In this artery, at a value of 6.0 and for a given pressure gradient, the velocity swings by 23% too much. The error does not grow steadily with this number, because at high rates the inertia outweighs the friction.

### Two fitted numbers

The friction term can be corrected in the simplest way by two numbers, $a$ and $b$. One multiplies the velocity, the other its rate of change:

$$
\text{friction} = \frac{8\mu}{R^2}\left(a\,U + b\,\frac{dU}{dt}\right).
$$

With $a=1$ and $b=0$ it is the friction of steady flow. A fit to the exact solution at 72 beats per minute gives $a = 1.50$ and $b = 0.133$ s, and it is perfect, because two numbers suffice to match the size and the timing of one sine curve. This is the simplest form of a learned closure. A network would have more numbers, but it would be adjusted in the same way, so that a chosen quantity agrees on the cases of the training.

> **Calculation.** The two numbers that match the exact swing and its timing at 72 beats per minute: a = 1.50, b = 0.133 s; Friction: 1.50 × 1,750 = 2,620 Pa·s/m²; Inertia with the second term: 7.54 × (1,060 + 1,750 × 0.133) = 9,742 Pa·s/m²; Swing: 1,000 ÷ √(2,620² + 9,742²) = 9.9 cm/s

Now the steady part is calculated with the same formula. The friction is 1.50 times too large, and for the given pressure gradient the flow is 4.0 instead of 6 mL/s, a third too small. The uncorrected model was exact here. The correction has repaired the swing and damaged the mean flow, which is often the first quantity of interest. A comparison of the swings at 72 beats per minute, however careful, does not show it. The full curve with its mean does: the fitted model is 4.0 cm/s too slow at every moment, whereas the uncorrected one is at most 2.4 cm/s off. With a larger swing the order of the two can be reversed.

> **Calculation.** Steady part with the fitted term: Friction 1.50 times too large, so the velocity is 1 ÷ 1.50 = 0.67 of the exact one; Flow 0.67 × 6 mL/s = 4.0 mL/s, 33% too small

> **Calculation.** Whole beat, steady part and swing of 1,000 Pa/m together: Fitted term: swing exact, steady part 11.9 × (1 − 0.67) = 4.0 cm/s too small; Friction of steady flow: steady part exact, swing at most 2.4 cm/s off

**To remember.** After a fit, first calculate the quantities that the model reproduced correctly before. A correction can improve one of them and damage another.

### Other rates

The fitted formula was also not made for other heart rates. The table contains the results for four versions of the friction term, two of which are explained below.

| Friction term                                                   | Steady |  40 |  72 | 120 | 180 |
|:----------------------------------------------------------------|-------:|----:|----:|----:|----:|
| Friction of steady flow, nothing fitted                         |     0% | 27% | 24% | 20% | 17% |
| Two numbers, fitted at 72                                       |    33% |  8% |  0% |  5% |  7% |
| One number ($b$), right in steady flow by construction      |     0% |  8% |  9% | 10% | 10% |
| Two numbers with a memory, right in steady flow by construction |     0% |  2% |  0% |  3% |  5% |

Largest difference from the exact flow during a beat, divided by the exact swing, for a given pressure gradient. Columns: beats per minute of a sine curve. All fits use the rate of 72 only. [Calculation: Largest difference between model and exact flow during the beat, divided by the exact swing, at 0 (steady), 40, 72, 120, and 180 beats per minute: Friction of steady flow: 0%, 27%, 24%, 20%, 17%; a = 1.50 and b = 0.133 s: 33%, 8%, 0%, 5%, 7%; a = 1 and b = 0.138 s: 0%, 8%, 9%, 10%, 10%; With memory, c = 2.51 and a time constant of 0.066 s: 0%, 2%, 0%, 3%, 5%]

Between 40 and 180 beats per minute the fitted term is far better than no correction, although it was adjusted at one rate only. Its error is largest where the uncorrected model had none (Figure 1). The same holds for the faster parts of a single beat. A real pressure curve is no sine curve, but a sum of sine curves at 72, 144, 216 beats per minute and so on, on top of a steady part. The fitted term is 6% off for the second and 8% for the third.

> **Calculation.** Faster parts of a beat at 72 per minute, fitted term a = 1.50, b = 0.133 s: Twice the rate, 144 per minute: difference 6%; Three times, 216 per minute: 8%

**Figure 1.** For a given pressure gradient, a term that is exact at the rate of its fit is wrong by a third in steady flow. The lines show the largest difference from the exact flow, as a share of the exact swing, at each heart rate. The dashed line is the friction of steady flow without a fit, the solid line the term with two fitted numbers. *Try:* move the rate of the fit from 72 to 180 beats per minute and read the error at zero, the steady flow. Then choose the term with a memory. *Simplified:* one straight, rigid artery with a radius of 4 mm, sine curves instead of a heartbeat, and a fit to an exact solution. No network was trained.

One explanation would be that too few rates were used. A fit to all four rates together changes $a$ to 1.39 and still leaves the steady flow 28% too small. If steady flow is included in the fit, its error falls to 5%, and the errors at the four rates are 8 to 9%. The one missing condition thus helped far more than three additional rates: the largest of the five errors fell from 28 to 9%. Further data of any kind cannot improve this noticeably, because no pair of numbers brings the largest error below 8%. The exact solution requires a different $a$ at each rate, from 1 in steady flow to 2.10 at 180 beats per minute, so no pair of constants can be right everywhere.

> **Calculation.** Two numbers fitted to several rates at once, smallest sum of the squared relative differences: 40, 72, 120, and 180 beats per minute: a = 1.39, b = 0.123 s, differences 28%, 7%, 2%, 5%, 7%; The same and steady flow: a = 1.06, b = 0.127 s, differences 5%, 8%, 8%, 8%, 9%; Smallest possible value of the largest of the five differences: 8% (a = 1.09, b = 0.113 s)

> **Calculation.** The value of a that the exact solution requires at each rate: 1.24 at 40, 1.50 at 72, 1.80 at 120, 2.10 at 180 beats per minute, and 1 in steady flow

**To remember.** First include every condition that matters in the fit. If the remaining error is still too large and only moves from one condition to another, change the form of the term, because more data of the same kind will not help.

### The form of the term

Some knowledge about the friction needs no fit. In steady flow, the friction is known. The third row of the table uses this: $a$ is fixed at 1, and only $b$ is adjusted. The steady flow is then exact, and the error is at most 10% at all rates up to 180. For a single number this is a good result, and at the rate of the fit it is worse than before.

The last row changes the form. The additional friction arises from *recent* changes of the velocity, before the profile has adapted to them. We therefore add a quantity $V$, which follows each change of $U$ and then decays with a time constant $\tau$:

$$
\text{friction} = \frac{8\mu}{R^2}\,(U + c\,V), \qquad \frac{dV}{dt} = \frac{dU}{dt} - \frac{V}{\tau} .
$$

In steady flow $V$ is zero, and the friction is the known one, whatever the values of $c$ and $\tau$. The fit at 72 beats per minute gives $c = 2.51$ and $\tau = 0.066$ s. The term is exact at this rate, exact in steady flow, and at most 5% off in between and up to 180 beats per minute. It has two fitted numbers, like the first correction. The improvement comes from the form and not from more data or more parameters.

The size of the error depends on what is given. Here it is the pressure gradient. If the flow is given and the gradient is wanted, as in many applications, the lesson is the same with other numbers. The term with $a = 1.50$ makes the gradient of a steady flow 50% too large, and the friction of steady flow makes the swing of the gradient at 72 beats per minute 19% too small. In a network of vessels, the small vessels downstream largely determine the mean flow, so that a wrong friction in one artery appears mainly as a wrong pressure drop.

> **Calculation.** The flow is given and the pressure gradient is calculated: Fitted term, steady flow: 1.50 times the exact gradient, 50% too large; Friction of steady flow at 72 beats per minute: 1 ÷ 1.23 = 0.81, so the swing of the gradient is 19% too small

This is an easy case. The exact solution was available, the tube is straight and rigid, and we knew where to look for the fault. In a curved or branching vessel the friction has no formula, and a network may be the better choice for the unknown part. The two steps can still be transferred: build in the limits that are known, and test a quantity that the fit did not use.

**To remember.** Test a fitted or learned term on a quantity and in a condition that the fit did not use, and choose one for which the simple model is known to be right, such as steady flow. If the term fails there, change its form so that the known limit holds by construction. One such test is never enough. The friction of steady flow passes it perfectly and is 24% off at 72 beats per minute, and a term with a built-in limit passes it by construction. Therefore test a further condition as well, such as another rate.

#### The exact solution (research level)

For a gradient $\hat G e^{\mathrm i\omega t}$, the exact mean velocity has the complex amplitude

$$
\hat U = \frac{\hat G}{\mathrm i\omega\rho}\left[1 - \frac{2J_1(\Lambda)}{\Lambda J_0(\Lambda)}\right], \qquad \Lambda = \mathrm i^{3/2}\,\mathrm{Wo},
$$

with the Bessel functions $J_0$ and $J_1$. All models above have the form $\hat U = \hat G/(\mathrm i\omega\rho + 8\mu f(\omega)/R^2)$, with $f = 1$ for the friction of steady flow, $f = a + \mathrm i\omega b$ for the fitted term, and $f = 1 + c\,\mathrm i\omega\tau/(1+\mathrm i\omega\tau)$ for the term with a memory. The error in the table is $|\hat U_{\text{model}}/\hat U_{\text{exact}} - 1|$. Solving the exact $\hat U$ for $f$ gives the values of $a$ and $b$ directly, as real part and imaginary part divided by $\omega$. We checked the formula against a numerical solution of the profile on 2,000 rings.

## 3. Training inside the solver

**In short.** A learned term with a small error in single steps can fail in a long calculation, because it soon meets states that its own errors have produced. Training over many steps of the running solver lets it see such states. In one test in two dimensions this reduced the error from a third of that of the coarse solver to less than a tenth. In another test, a simplified flow equation driven by random forces, it brought no clear gain over training on single steps. Stability in long calculations is not guaranteed by it.

### The states of the training

A learned correction is usually meant for a coarse solver. The coarse solver is fast and makes an error in each step, and the network is trained to remove this error, with a fine solver as the reference. The simplest training uses single steps. The network receives states from a finished simulation and learns the correction for each of them.

In use, the situation is different. The correction of the first step changes the state of the second. After a hundred steps the solver is in a state that the network itself has helped to produce, and it may resemble none of the training. Its corrections become less accurate there, the state moves further away, and the calculation can become unstable. Calculating forward in this way is called a rollout.

The remedy is to train the network inside the running solver. Several steps are calculated with the present network, the result is compared with the reference, and the weights are changed so that the error after all these steps becomes smaller. For this, the solver must be *differentiable*, which means that the program can calculate how the final error depends on each earlier output of the network. The network then receives the states in which it will be used, and it learns the later effect of its corrections.

**To remember.** Find out from which states a learned correction was trained. If they come only from finished simulations, its error in single steps says little about a long calculation.

### Results

Um et al. compared the two ways with the same network and the same number of weights (Um et al. 2020). In a flow behind a cylinder in two dimensions, the coarse solver had an error of 0.146 in the velocity. With a correction trained on single steps it was 0.049, and with one trained over 32 steps of the solver 0.013 [Um et al. 2020, Section 4 Results, ‘Unsteady Wake Flow’]. This is a third and a tenth of the original error. Figure 2 shows the steps between. The authors tested their own method, on simulated flows, and the five test cases [Um et al. 2020, B.1 Unsteady Wake Flow in Two Dimensions, ‘Results’] lay between those of the training.

> **Calculation.** Error in the wake of a cylinder, two dimensions, as a share of the error of the coarse solver: Correction trained on single steps: 0.049 ÷ 0.146 = 34%; Trained over 32 steps of the solver: 0.013 ÷ 0.146 = 9%

**Figure 2.** In this test the error fell as the correction was trained over more steps of the solver. The first point stands for training on single steps outside the running solver, and the others for training inside it. Each point is the mean error of the velocity in simulated flows behind a cylinder in two dimensions, relative to a solver on a grid four times finer. The upper line marks the coarse solver without a correction. *Try:* choose the flow in three dimensions, where the gain was much smaller. *Simplified:* the points are published means, and the scatter over the test cases is left out, as is a third way of training with corrections prepared in advance. The dotted line only connects the points. One group measured its own method.

In three dimensions the gain was smaller. The coarse solver had an error of 0.167, and the correction trained over 16 steps reduced it to 0.130 [Um et al. 2020, B.5 Three-dimensional Unsteady Wake Flow, ‘Results’], by 22%. The correction trained on single steps shows the mechanism described above. It worked well for about 100 to 150 steps, after which small oscillations accumulated [Um et al. 2020, B.5 Three-dimensional Unsteady Wake Flow, ‘Results’], and in the end it was worse than no correction [Um et al. 2020, B.5 Three-dimensional Unsteady Wake Flow, ‘Results’]. The average over the whole test, 0.143, hides this. A test shorter than 100 steps would have found no fault.

> **Calculation.** Wake in three dimensions: Reduction of the error: (0.167 − 0.130) ÷ 0.167 = 22%

The same was observed in a model of the atmosphere, NeuralGCM, in which networks supply the processes that the grid does not resolve (Kochkov et al. 2023). Its authors trained it on past weather, reconstructed from observations [Kochkov et al. 2023, Introduction], and tested it themselves. Its training began with 6 hours and was extended to 5 days [Kochkov et al. 2023, Training]. A control that differed only in this respect and was trained on at most 12 hours was less accurate and much less stable [Kochkov et al. 2023, Section 8.6 Ablation tests, ‘8.6.2 Training on shorter rollouts’], with a sharp rise of the error after 13 days. One trained on single steps of one hour became unstable after a few days [Kochkov et al. 2023, Section 8.6 Ablation tests, ‘8.6.2 Training on shorter rollouts’].

**To remember.** Look at the error over time as well as at its average, because an average can hide a calculation that is about to fail.

### Limits of the remedy

Longer training did not make the atmospheric model stable in general. The fully trained version was started 37 times for a simulation of 40 years, and 22 runs reached the end [Kochkov et al. 2023, Climate Simulations, ‘Decadal simulations - AMIP-like experiments’]. The analysis in the article uses these 22. Forty years are, of course, far more than the 5 days of the training.

The gain also depends on the problem. When Um et al. drove a simplified flow equation without pressure (Burgers’ equation) by random forces, training inside the solver was not significantly better than the simpler ways [Um et al. 2020, Section 4 Results, ‘Forced Advection-Diffusion’]. Their explanation is that the future cannot be predicted from the present state in this case, so that looking ahead teaches nothing. A heartbeat is closer to the predictable case, but we hold no test of this for a vessel.

Finally, the price. Each step of the training now contains steps of the solver, and the solver has to be written so that it can be differentiated. The alternative of §6 needs no such solver.

**To remember.** Judge a learned term by a complete calculation of the length that you need, started from several states. Stability over the length of the training does not show that the calculation remains stable for much longer times.

## 4. Vessel networks with learned resistances

**In short.** In simple models of arteries, small networks can replace the formulas for the resistance and the inertia of vessels and branchings. In one preprint, the pressure error against a three-dimensional simulation fell from 5.5 to 2.6% for aortas, from 8.1 to 3.7% for the aorta with the arteries to the legs, and from 30.4 to 7.9% for the arteries of the lungs. The last value required two further steps, and if one of them was left out, it was about 17%. With one training for all groups together the gain was smaller, from 12.8 to 7.1%. The test covered 32 anatomies with rigid walls and no measured pressure. An additional quadratic term made the result of the common training much worse.

### The model

A network of arteries can be described without any spatial detail. Each piece of vessel becomes an element with a flow and a pressure at either end, as in an electric circuit. Such a zero-dimensional or 0D model calculates a heartbeat in seconds, whereas a three-dimensional simulation of the same vessels can take days on many processors (see pn6 §4 in the series on physics-informed networks).

The standard formula for one vessel contains the friction of a steady flow, a small correction for a narrowing, and the inertia [Rubio et al. 2026, Section 2.1 0D Physics-Based ROM]. It is the simplified equation of §2, applied to a piece of vessel. At a branching, the standard model assumes that the pressure is the same in all vessels that meet there. In reality the flow separates and turns, and pressure is lost.

Rubio et al. keep the circuit and learn its elements (Rubio et al. 2026). From about twenty quantities, mostly measures of the shape such as length, radius, and angle, small networks predict the resistance and the inertia of each vessel and each branching. The solver then calculates the whole circuit as before, in less than two seconds [Rubio et al. 2026, Section 2.4 Pipeline Overview]. In the terms of §1 this is a replacement: the solver satisfies the balance of the flows exactly, and it cannot notice a wrong resistance.

**To remember.** Look first for what the standard formulas neglect. A learned term has the most to gain there, provided that the neglected part has a noticeable effect on the wanted result. In vessels that branch many times, the branchings are an example, because the standard model assumes no loss of pressure there.

### Pressure errors

The shapes come from patients, and the flows are simulated. The reference is a three-dimensional simulation with rigid walls. The error is the relative error of the pressure at the inlet, at the moment of the beat at which the difference is largest.

| Vessels                        | Anatomies | Standard formulas | Learned elements |
|:-------------------------------|----------:|------------------:|-----------------:|
| Aorta                          |        10 |              5.5% |             2.6% |
| Aorta and arteries to the legs |        17 |              8.1% |             3.7% |
| Arteries of the lungs          |         5 |             30.4% |             7.9% |
| All together, one training     |        32 |             12.8% |             7.1% |

Mean error of the inlet pressure against a three-dimensional simulation, from the cross-validation of Rubio et al. [Rubio et al. 2026, Section 3 Results] The numbers of anatomies are theirs [Rubio et al. 2026, Section 2.5 Data]. Preprint, authors testing their own method.

In the three separate groups, the error became two to four times smaller. The largest gain concerns the arteries of the lungs. They branch many times, and the authors attribute the high error of the standard model to the many branchings that it does not describe [Rubio et al. 2026, Section 4 Discussion]. A formula that is known to be crude is thus replaced at the place where it matters most. This is the most favourable situation for a learned term. The aortas and the arteries to the legs have longer vessels and fewer branchings, and according to the authors the learned vessels therefore bring a marked gain there [Rubio et al. 2026, Section 4 Discussion].

> **Calculation.** Ratio of the errors before and after learning: Aortas 5.5 ÷ 2.6 = 2.1; Aorta with the arteries to the legs 8.1 ÷ 3.7 = 2.2; Arteries of the lungs 30.4 ÷ 7.9 = 3.8; All together 12.8 ÷ 7.1 = 1.8

The last row is the closest to the question of this series, whether one model can serve many kinds of cases. One training for all groups together gave the smallest gain, a factor of 1.8. According to the authors, the reason is probably that the networks must cover more kinds of shapes without substantially more data [Rubio et al. 2026, Section 4 Discussion].

Several conditions belong to these numbers.

- **Few shapes.** The networks were tested by cross-validation, on anatomies that were left out of the training. According to the article, each of five trials sets 10% of the anatomies aside [Rubio et al. 2026, Section 2.5 Data]. With five anatomies of the lungs, this can hardly be more than one in each trial. The authors name the small amount of data as a primary limitation [Rubio et al. 2026, Section 5 Limitations and Future Work].
- **Two further steps.** The learned version also moves the borders of the branchings further into the vessels, and its training gives more weight to vessels near the inlet. The standard version does neither. For the arteries of the lungs, the learned error was about 17% without the weighting [Rubio et al. 2026, Section 3 Results] and also without the moved borders [Rubio et al. 2026, Section 3 Results]. The 7.9% in the table require both. In the common training, moving the borders made the error slightly larger, 7.1 instead of 6.1%.
- **A simulation as the reference.** No pressure measured in a patient was used, and the walls were rigid.
- **A group that was left out.** Patients with high pressure in the lung arteries were excluded [Rubio et al. 2026, Section 9.2 Anatomical Cohorts]. In these models, the conditions at the outlets determine the pressure almost alone, and the vessels hardly matter. A better resistance of the vessels would have little effect there.
- **A limit of the form.** Even with the best possible values of its elements, the simple model cannot reproduce the three-dimensional simulation exactly [Rubio et al. 2026, Section 5 Limitations and Future Work]. No amount of training removes this remainder.

**To remember.** Count the anatomies behind a mean error, and not the vessels or time steps. With five anatomies, one unusual shape can change the mean considerably.

### The quadratic term

Pressure losses behind a narrowing or at a branching increase roughly with the square of the flow, so a quadratic term in the resistance is physically sensible. The authors tested it at the first vessel and the first branching [Rubio et al. 2026, Section 2.1 0D Physics-Based ROM, ‘2.1.1 Modified Junction Handling’]. Within each group the change was small, in one group for the better and in two for the worse, and all within the statistical uncertainty [Rubio et al. 2026, Section 3 Results]. When the networks were trained on all groups together, the error became 59.5% instead of 7.1% [Rubio et al. 2026, Section 3 Results].

The authors give two reasons. More has to be learned from the same few cases, and the calculated pressure is much more sensitive to an error in the quadratic resistance [Rubio et al. 2026, Section 4 Discussion] than to one in the linear resistance. They expect that more data could change the result. For the hybrid solver this means that the error of a learned number has to be judged by its effect on the result of the solver. It is the counterpart of §2: there another form with the same number of fitted values helped, because it contained a known limit. Here a form with an additional value did harm in the common training. If the authors’ explanation is right, the few cases hardly determined this value.

**To remember.** Add a further learned quantity only if the available cases determine it, and compare the result of the whole solver with and without it.

## 5. The simpler rivals

**In short.** A hybrid solver has to be compared with a classical method at the same accuracy, and with a good one. Among the papers we hold, one well-known comparison, for turbulence in two dimensions, was made at equal accuracy. It gave a speed-up of about 80, and of about 40 in a further test. With a more suitable classical solver, a later review found the learned one to be slightly slower. For vessels and hearts we found no speed-up of a learned hybrid that was measured at equal accuracy. A simpler physical model can be the strongest rival, because it needs no training, and it can be wrong in a real heart like any other model.

### Speed at equal accuracy

Every solver becomes faster if a larger error is allowed. A speed-up therefore needs two additions, the accuracy on both sides and the method on the other side (see pn6 §2 in the series on physics-informed networks). The table applies this to the hybrid methods of this lecture and to one simplified model.

| Study                                                                                    | Reported gain                                                                                              | Accuracy on both sides                                                                                                                                                                                                                                             | Rival and hardware                                                       |
|:-----------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------|
| Kochkov et al., turbulence in two dimensions (Kochkov et al. 2021)                       | about 80 times [Kochkov et al. 2021, III.1 Accelerating DNS, ‘III.1.2 Computational efficiency’]           | equal, by the similarity of the eddies to those of a very fine simulation                                                                                                                                                                                          | their own solver without learning, one core of a TPU for both            |
| Um et al., wake in three dimensions (Um et al. 2020)                                     | more than 68 times [Um et al. 2020, Section 5 Ablations and Discussion, ‘Runtime Performance’]             | unequal: error 0.130 with the network, and the rival is the reference itself                                                                                                                                                                                       | fine solver on a CPU, network and coarse solver on a GPU                 |
| Gueyffier, slow flow (Gueyffier 2026)                                                    | 4 instead of 12 iterations                                                                                 | equal, both exact                                                                                                                                                                                                                                                  | the same solver without learning, no times given                         |
| Tran et al., PhysCARD, voltage in the heart (Tran et al. 2026)                           | 106 to 168 times [Tran et al. 2026, Section 4.8 Cross-Resolution Scalability and Computational Efficiency] | unequal: error of the voltage 4.5 mV [Tran et al. 2026, Section 4.4 Comparison Study] on the two coarser meshes and 7.2 mV [Tran et al. 2026, Section 4.8 Cross-Resolution Scalability and Computational Efficiency] on the finest, and the rival is the reference | openCARP at a time step of 25 µs, with its linear solver on the same GPU |
| Zhao et al., pulsating flow in 55 arteries (Zhao et al. 2026)                            | 17 times [Zhao et al. 2026, Section 6.4 Network-Level Performance]                                         | unequal: 1.2% error of the pressure and 2.2% of the velocity, and the rival is the reference                                                                                                                                                                       | Nektar1D as a single process on a CPU, network on a GPU                  |
| Schrotter et al., simplified model of the heart, nothing learned (Schrotter et al. 2026) | about 275 times [Schrotter et al. 2026, Performance benchmarks]                                            | unequal: mean correlation of the electrocardiograms 0.88, and the rival is the reference                                                                                                                                                                           | detailed model on a finer mesh, 192 cores against 32                     |

Reported gains in time or iterations, all measured or calculated by the authors of the method.

Only the first and the third row compare at equal accuracy. A comparison of the errors at equal time would be equally valid. The vessel models of §4 come close to it, because learned and standard elements enter the same kind of circuit. Their rival is the standard formula, and the simulations for the training come in addition.

The first row deserves a closer look, because it is often quoted. Kochkov et al. found that their solver with learned averages is as accurate as an ordinary one on a grid about ten times finer in each direction [Kochkov et al. 2021, III.1 Accelerating DNS, ‘III.1.1 Accuracy’]. On the same grid it is about 12 times slower [Kochkov et al. 2021, III.1 Accelerating DNS, ‘III.1.2 Computational efficiency’]. Ten times fewer points in two directions, and ten times fewer time steps, give a factor of 1,000, and 1,000 divided by 12 is about 80. This is a comparison as it should be made, on one kind of hardware. The factor belongs to flows like those of the training. For a flow with smaller eddies, the learned solver matched a grid seven times finer [Kochkov et al. 2021, III.1 Accelerating DNS, ‘III.1.3 Generalization’] instead of ten. In a test with a classical model of the small eddies, the gain was about 40 times [Kochkov et al. 2021, III.3 Acceleration of LES].

The rival, however, was a solver of the same type, the finite volume method, without the network. For turbulence in a square with periodic edges, a pseudo-spectral method is far more efficient. McGreivy and Hakim repeated the comparison and found that, on a graphics card, such a solver was more than 80 times faster than the rival chosen by the authors [McGreivy and Hakim 2024, Supplementary Information]. In their table the result changes from 80 times faster to slightly slower [McGreivy and Hakim 2024, Table 2]. They also report that the original authors themselves repeated the test later [McGreivy and Hakim 2024, Supplementary Information] with a strong spectral solver, and that it was faster than a similar learned one. We know this later paper only from their review.

The review also examined networks that accelerate an iterative solver. One that failed its test is described in §1. One that passed is the study by Luz et al., which counts iterations to a fixed tolerance [McGreivy and Hakim 2024, Supplementary Information] against an efficient classical method. It concerns a simple equation in two dimensions, and we know it only from the review.

For turbulence, the advantage was thus real against one method and disappeared against another. It does not follow that learned averages are useless. Pseudo-spectral methods require simple domains, and a branching artery is none. Whether a learned scheme would win there against the best solver for vessels has not been tested in the papers we hold.

The study that comes closest is the one by Zhao et al., described in §1. With the trained operator, the calculation for 55 arteries was 17 times faster than the classical solver, which needed 113 seconds [Zhao et al. 2026, Table 6]. Three conditions belong to this factor. The classical solver is also the reference, and the article reports no run of it with fewer cells at the error of the operator. It ran as a single process on a CPU, and the operator on a graphics card. Before the first use, the training cases took about 35 hours on 200 processor cores [Zhao et al. 2026, Section 6.1 Experimental Setup, ‘Datasets’], and the training 20 hours. The iteration itself is no faster method: with a classical solver in each branching, it was about 30 times slower than the ordinary calculation [Zhao et al. 2026, Table 6].

**To remember.** Before you believe a factor of speed, find the accuracy on both sides and the best classical method for this kind of problem. If the rival is the reference solution itself, the factor says how expensive the reference was, and little about the hybrid.

### Simpler physics

Some calculations become cheap because the physics is simplified, without any learning. The 0D models of §4 with their standard formulas are an example. For the heart, an eikonal model calculates when the electrical wave arrives at each point, instead of resolving the steep change of the voltage within the wave. It therefore permits much larger cells.

Schrotter et al. extended such a model so that the wave can circulate and activate the tissue repeatedly (Schrotter et al. 2026). They simulated five seconds of a fast abnormal rhythm in one model of a human heart, into which a scar mapped from a pig heart had been inserted. The detailed model needed about 17 hours on 192 processor cores [Schrotter et al. 2026, Performance benchmarks], and the simplified one about 4 minutes on 32 cores, with cells of 1 mm instead of 0.25 mm [Schrotter et al. 2026, Performance benchmarks]. The average time between two beats was almost the same, 330 and 331 ms [Schrotter et al. 2026, Experiment F - whole-heart VT]. The curves of the calculated electrocardiogram agreed with a mean correlation of 0.88, between 0.71 and 0.93 in the single leads [Schrotter et al. 2026, Experiment F - whole-heart VT]. The reference is a simulation, and the authors tested their own model. In a check of the grid they found that cells of 1 mm changed the length of the cycle if the coarser grid did not preserve the borders between the kinds of tissue, and that this error accumulated over time [Schrotter et al. 2026, Discussion]. They also list what it cannot represent, for example the behaviour of the tissue at the centre of a rotating wave [Schrotter et al. 2026, Discussion].

A learned method for the same task is PhysCARD. It keeps the separation of the classical solver into a reaction of the cells and a spread of the charge, and it learns both parts (see pn4 §7 in the series on physics-informed networks, and hc2 §6). It was tested by its authors in 25 simulations [Tran et al. 2026, Table 3]. Two conditions belong to its speed factors in the table above. Each test starts from the reference solution at 10 ms [Tran et al. 2026, Table 2], when the wave has already been started by the classical solver. And the article reports no run of the classical solver at the error of the network, for example with a longer time step. A direct comparison of PhysCARD with a simplified model such as that of Schrotter et al. is missing as well, so we cannot say which of the two is preferable.

Simpler physics is not safe either. Vadhavkar et al. adapted several models to measurements on the canine heart, stimulated at four sites [Vadhavkar et al. 2026, Section 5.1 Experimental Settings]. Each time, three sites served for the adaptation and the fourth for the test [Vadhavkar et al. 2026, Section 5.1 Experimental Settings]. The two whose equations were purely classical performed well on synthetic data and clearly overestimated the times of recovery in the measurements [Vadhavkar et al. 2026, Section 5.2 Results]. Of the two other hybrids tested, one had a similar problem. The other, which is fitted anew in each case and not adapted by a trained network, had the lowest error of all in the times of recovery, though the difference to the authors’ own hybrid was small compared with the scatter [Vadhavkar et al. 2026, Section 5.2 Results]. The authors’ hybrid was the best in the times of activation. This is one experiment, reported by the authors of one of the methods. The authors explain it by a gap between the equations and the real heart. In such a case, a learned part has a purpose that no finer grid can fulfil.

Solvers written by language models

A large language model can write the program of a classical solver. Nothing in this solver is learned from flow data, and the result can be checked like any other program, by smaller cells and by problems with a known solution (see the background module M2 §11).

Li et al. tested this on five equations (Li et al. 2025b). The model writes a program, corrects it with the help of the error messages, and then improves it with a score as feedback. The best programs were more accurate than the authors’ reference solver on four of the five problems [Li et al. 2025b, Section 5.1 How Well Do LLMs Generate PDE Solvers?]. The condition is the way of selection. The score is the error against a reference solution. The five best programs of the first stage [Li et al. 2025b, Section 5.3 Can LLMs Improve Solvers via Self-Refinement?] were improved further, and for each language model the best of twelve improved programs is reported [Li et al. 2025b, Section 5.3 Can LLMs Improve Solvers via Self-Refinement?]. The same kind of error thus guided the improvement, selected the program, and measured the result. For a new vessel no reference solution exists, and this selection would not be possible. The fifth problem was solved well only after a human hint. In a test with one language model, the hint reduced the error from 0.144 to 0.0017 [Li et al. 2025b, Appendix D Case Study on Reaction-Diffusion Equation], each time for the best of 32 programs [Li et al. 2025b, Table 10].

**To remember.** Treat a program written by a language model like one written by a stranger. Test it on problems with a known solution that were not used to select it.

**To remember.** Compare a hybrid with three things before it is used: the best classical solver at the same error, a simpler physical model, and the same solver with its old formula. Each of the three can make the network superfluous for a different reason.

## 6. A pretrained model beside a solver

**In short.** A solver can act as a teacher of a pretrained model. In one preprint with periodic test flows and one channel flow, this lowered the error in long calculations. By the authors’ account, most of the gain came from training over several steps. In use the network then works alone, without a check. That a pretrained model starts a solver for vessels, or that a solver checks it and takes over when needed, is our proposal and has not been tested in the papers we hold. Such a solver reveals errors of the network. It does not reveal a wrong inflow or a wrong shape that both share.

### The solver as teacher

The models of Lecture 1 predict the next state of a flow from earlier ones and are fine-tuned on a few simulated cases of the new problem. In a long calculation they meet the difficulty of §3: after some steps they are in states that no training case contains, and the stored simulations offer no correct answer for these states.

Wei et al. obtain this answer from a solver (Wei et al. 2026). The network calculates several steps, and from each state that it reaches the solver calculates the correct continuation. The network is then trained on these continuations. The solver is only called and never differentiated, so any existing solver can be used [Wei et al. 2026, Section 3 Method: Solver-as-Teacher, ‘Multi-Step Solver Branching’]. This is the difference from §3.

They tested their method on six pretrained models and seven simulated problems, in 24 combinations. The method has three versions. All train over several steps. One takes its targets from stored simulations, and the other two use the solver as teacher, one of them together with stored simulations [Wei et al. 2026, Section 3 Method: Solver-as-Teacher, ‘Training Objective’]. One of the three had the lowest error in 23 of them [Wei et al. 2026, Section 5.1 In-Distribution Benchmark Results, ‘SaT variants dominate long-rollout accura…], and in 22 it was a version with the solver. In the remaining one, the version with stored targets was the best by a small margin [Wei et al. 2026, Table 22]. Compared with ordinary fine-tuning, the error averaged over the models fell by up to 90%. The larger part of this gain has a simpler cause. Training over several steps, with stored targets, accounts for most of the improvement [Wei et al. 2026, Section 5.1 In-Distribution Benchmark Results, ‘Full dynamic loss stabilizes chaotic roll…]. The targets of the solver reduced the averaged error by a further 2 to 23%, depending on the problem.

> **Calculation.** Lowest error in the 24 combinations, counted in Table 22 of Wei et al: A version with the solver as teacher: 22; The version with stored targets: 1; A larger network as teacher: 1

The averages hide exceptions, and the solver also supplies more data than the stored simulations contain. A further test of the authors examines six combinations of network and problem for this reason. In two of the six, training over several steps with stored targets was worse than ordinary fine-tuning [Wei et al. 2026, Table 18]. Training on a larger set of stored simulations, with as many targets in each pass as the solver supplies, lowered the error of this version in all six [Wei et al. 2026, Appendix I Static Solver Data versus On-Policy Targets]. A version with the solver as teacher still had the lowest error in each [Wei et al. 2026, Appendix I Static Solver Data versus On-Policy Targets], 1.5 to 45% below that with the larger stored set. The gain from the solver is therefore not only a matter of more data, at least in these six.

Four limits have to be stated.

- **Simple domains.** The seven problems are flows and waves in periodic boxes, and an appendix adds a channel. Complex shapes were not tested [Wei et al. 2026, Section 6 Concluding Remarks, ‘Limitations’].
- **Selection.** The version of each network that was kept is the one with the lowest error on the held-out simulations [Wei et al. 2026, E.3 Dataset Generation and Solver Parameters, ‘Training data and splits’], and the reported errors come from the first five of these simulations. The errors are therefore probably somewhat too low. As all methods were treated in the same way, the order is less affected.
- **No control from scratch.** The article compares ways of fine-tuning. We found no comparison with a network without pretraining that was trained in the same way, so it does not show what the pretraining contributed (see Lecture 1 §4).
- **A good teacher is required.** With a teacher on a grid so coarse that it became unstable, the error of the network rose from 0.090 to 0.268 [Wei et al. 2026, Section 6 Concluding Remarks, ‘Limitations’] in one problem.

The preprint also compares the time that the solver and the fastest of the networks [Wei et al. 2026, A.3 Inference Speed of the Surrogate and the Solver] need for one state of the flow, on the same graphics card. The solver is a pseudo-spectral one [Wei et al. 2026, A.3 Inference Speed of the Surrogate and the Solver] (§5), and for the channel one with an iteration [Wei et al. 2026, A.3 Inference Speed of the Surrogate and the Solver]. In six of ten cases the solver was faster, by up to 36 times [Wei et al. 2026, Table 9]. In two there was hardly a difference, and in two the network was about three times faster. The solver is the reference here, so the network is also the less accurate of the two. The table of times does not state its error. The network was faster where the solver needed many small steps on a fine grid or an expensive iteration [Wei et al. 2026, A.3 Inference Speed of the Surrogate and the Solver]. We expect this situation in vessels with a fine mesh at the wall, but it was not tested there.

> **Calculation.** Rows of the table of times by Wei et al: Solver faster: 6 (factors 2.8 to 36.4), equal or nearly so: 2, network faster: 2 (2.6 and 3.0), 10 in total

**To remember.** If a solver improves the training of a network, ask for the same training without it. In this study, the authors attribute most of the gain to training over several steps, and the solver added a further part.

### Further roles

After this training the network calculates alone. The solver has improved it and does not check it. In the terms of §1 the network replaces the entire solver, and its errors cost accuracy. The table lists other divisions of the work.

| Role of the pretrained model                        | Role of the solver                    | An error of the network costs                                                                    | What we hold                                                                   |
|:----------------------------------------------------|:--------------------------------------|:-------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------|
| predicts alone                                      | teacher during the training           | accuracy                                                                                         | tested in periodic flows and one channel (Wei et al. 2026)                     |
| supplies a first guess                              | continues to a tolerance              | time, under the conditions of §1                                                                 | tested with networks for one problem (§1), not with a model pretrained on many |
| predicts, and its error in the equation is measured | takes over if this error is too large | accuracy, by an unknown amount, because the limit applies to the error in the equation, and time | no test found                                                                  |
| supplies a term, such as the friction               | calculates everything else            | accuracy                                                                                         | tested with small networks (§3, §4), not with a pretrained model               |

Ways to combine a pretrained model with a solver. The second, third, and fourth rows are our proposals as far as pretrained models are concerned.

We consider the second row the best first experiment for vessels. It keeps the accuracy of the solver, it can be measured without a new reference, and it answers a simple question: how much time does the guess save at the tolerance that is needed? In a pulsating flow the previous time step is already a good guess that costs nothing. A continuation of the last two steps in a straight line is often better. For a sine curve with 1,000 steps in each beat, the first is wrong by at most 0.6% of the swing, and the second by at most 0.004%. A real beat contains faster parts, for which both errors are larger. The best of these simple guesses is the rival, and not a start from zero. If the pretrained model does not beat it, it is not useful as a starting guess here. Its prediction can still be accurate enough for another purpose, and the same experiment measures this error.

> **Calculation.** Simple guesses for a sine curve with 1,000 time steps in each period: Change in one step: at most 2π ÷ 1,000 = 0.6% of the swing, which is the error of the previous step as a guess; Straight line through the last two steps: at most (2π ÷ 1,000)² = 0.004%

The third row looks attractive and requires more care. The error in the equation can be calculated without a reference, but it does not measure the error of the flow. In a study described in Lecture 3 §5, a correction of the finished samples enforced given conditions and, in three of four tests, left the mean field nearly as wrong as before. If the inflow or the shape is wrong, a small error in the equation sets no limit at all to the error of the flow. For correct inputs, the limit would have to be calibrated on solved cases of the same kind.

**To remember.** Test a pretrained model first as a starting guess for the solver that you already trust, and compare it with the best simple guess from the previous time steps. Under the conditions of §1, a failure costs only computing time, and each solved case also shows the error of the prediction.

## 7. What the series has shown

**In short.** One trained model can reduce the number of solved cases for a new simulated problem, and it can be adapted to a new setting if the necessary information is supplied. In the papers we hold, up to December 2026, no study shows that pretraining on many kinds of physics helps with a patient. For blood flow, almost every reference is a simulation, so these studies test the agreement with a solver and not with the vessel. For a new patient, we recommend using such a model beside a solver, which reveals errors of the network, and a measurement, which can also reveal a wrong shape, inflow, or outlet. This follows from the reasoning of §1 and has not been tested for a pretrained model in vessels in the papers we hold.

The four lectures asked what a model that was trained once on many simulated cases can do for a new patient, what has to be changed, and how a wrong result is noticed.

| Lecture | Question                            | What the evidence supports                                                                                                                                                                          | On what it rests                                                                                                                                        | What is missing                                                                                          |
|:--------|:------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------|
| 1       | Does pretraining save solved cases? | Often fewer cases than the same network from scratch, by a factor that depends strongly on the comparison and is smaller for new equations. In one benchmark it did harm in part of the comparisons | simulated problems, mostly measured by the makers of the models, and films of fruit-fly embryos                                                         | a gain from pretraining on many kinds of physics over a control from scratch, in the vessels of patients |
| 2       | How is a model adapted?             | The information that the new setting supplies decides: a quantity as input, a measurement, the equation, or a few solved cases                                                                      | simulated flows, a few experiments, and calculations on the made-up arteries                                                                            | a test in patients, with the old cases tested again afterwards                                           |
| 3       | What do generated fields say?       | Possible flows under the training set. In our calculation with a perfect model, their spread is right on average for cases like those of the training                                               | our calculation for one unknown radius. The main study, on new beats of one simulated left heart, did not count how often the spread contains the truth | coverage counted in new patients, against measurements                                                   |
| 4       | What does a solver add?             | A check of the network, if it continues to convergence with the correct equation. Better formulas in vessel models                                                                                  | 32 anatomies and one group of virtual subjects with simulations as the reference, and test flows in simple domains                                      | a comparison at equal accuracy with the best classical method in a vessel, and a measured pressure       |

The four lectures in short. The rows summarise the evidence cited in each lecture and are no systematic review.

### What one trained model can do for a new patient

It can shorten the way to a usable approximation of the solver, if the new problem resembles the training or some solved cases of it are available. How much it shortens this way has to be measured for each problem, with the same network from scratch beside it. Whether the model is worth using is a second question, and for that it must also beat the best simple rival (see Lecture 1 §6). In the studies of coronary arteries described in Lecture 1, the pretrained network was better by some comparisons and not clearly better by others.

It cannot supply information that is absent from its input. The example occurred in every lecture in another form. In Lecture 1, two arteries with the same profile had different futures. In Lecture 2, one model served two groups with different flows only after the flow had become an input. In Lecture 3, one pressure drop belonged to two different vessels. In the present lecture, the information was missing from the fit and not from the input: a friction term fitted to a pulsation was wrong for the steady flow. A larger model alone changes none of this. A measurement, a further input, cases of the missing kind, or a known law does.

### What has to be changed

What has to be changed depends on what is known about the new patients. If a known quantity, such as the flow, was an input of the training, and the training varied it enough to show its own effect over the range of the new patients, no weight has to change. A measurement can correct the case at hand, if the measuring process is known and the measurement is accurate enough. If neither is sufficient, the model is trained further, with a few solved cases that show how the new patients differ, or with the equation. The equation can be used only if the output contains its variables and its quantities and the conditions at the wall, the inlet, and the outlet are known or can be determined from measurements. The old cases are tested again afterwards (see Lecture 2 §1 to §6).

### How a wrong result is noticed

Three signs that seem reassuring are weak. A small error on cases like those of the training says nothing about others. A satisfied equation is no proof of a correct field if the shape, the inflow, or the conditions at the outlets are wrong. And generated fields that agree with one another can share the same error.

Better signs come from outside the model. These are a measurement that was not used, a limit that is known exactly, such as steady flow, a solver that continues from the prediction to convergence, and the old cases tested again after each adaptation. They reveal different errors. A solver with the same wrong shape, inflow, or outlets confirms a wrong flow, and only a measurement can show this. A model can satisfy a known limit and be wrong elsewhere. If the model states an interval, its coverage has to be counted in patients of the same kind (see Lecture 3 §6, and pn5 §8 for patients from a new hospital). Which signs will be used can be decided before the first patient is examined.

### Two goals of a study

Two goals are easily confused when a study reports a small error.

- **The technical goal** concerns the cost. How long does the method take to reach a fixed accuracy, compared with a solver whose own error has been shown to be small enough on finer grids? The reference is a more accurate calculation of the same equations, with the same shape, inflow, and outlets.
- **The physical goal** concerns the vessel. Does the prediction agree with a measurement that was used neither for the training nor for the inputs of the calculation, within the error of this measurement?

Reaching the first goal does not show that the second is reached. A network can agree with its solver within 1% and be as wrong about the patient as this solver, for example because both assume a rigid wall or a wrong outlet. The reverse also holds. Agreement with a measurement does not show that the method is faster than a good solver. The pressure errors of §4 and the speed of §5 belong to the first goal, although most of the speeds were not measured at a fixed accuracy. The measurements on the canine heart in §5 belong to the second.

### What would change the picture

The most useful study would be modest in its methods. It would take one question about vessels, such as the pressure drop across a narrowing, and compare five answers on the same new patients: a pretrained and fine-tuned network, the same network from scratch, a 0D model with its standard formulas, a 0D model with learned elements, and a solver at the accuracy that the question requires. The reference would be a pressure measured in the vessel. With the solver as the reference, the same study would also answer the technical question. All costs would be stated, including the solved cases for the training. The evaluation sheet in Lecture 1 §7 lists what else has to be written down. In the papers we hold, we found no such study. Our selection was not systematic, so one may exist.

**To remember.** For a new patient, use a trained model together with something that can contradict it: a converged solver, a measurement that was kept back, or a limit that is known. State which errors this check can reveal. A solver, for example, does not reveal a wrong inflow that it shares with the model. Without any such check, the result is a hypothesis, however fast it was obtained.

## 8. Summary

**In short.** An error of a learned part costs only time if a solver afterwards converges to the single solution of the correct equation, with a tolerance that is strict enough and sufficient time. It costs accuracy if the part replaces a term. In both cases, an error in the shape, the inflow, or the grid remains. A learned term has to be tested in the running solver and on quantities outside its fit. A speed counts only at equal accuracy against a good classical method.

- **Two roles.** A guess or a preconditioner leaves the final result to the solver, under the conditions of §1. A replaced term is not checked by anything in the solver, but it can still be better than a crude formula (§1).
- **The head start.** In one test, a learned guess reduced 122 iterations to 30 at a moderate accuracy. Between two learned guesses, most of the difference disappeared at a strict one (§1).
- **Friction.** In the made-up artery, two fitted numbers removed an error of 24% at 72 beats per minute and, for a given pressure gradient, made the steady flow a third too small. The curve of the whole beat with its mean reveals this fault, and the comparison of the swings does not. A term with a memory, also with two numbers, was right in both and at most 5% off between 0 and 180 beats per minute (§2).
- **Training inside the solver.** In one flow in two dimensions, the error fell to a tenth of that of the coarse solver, against a third with training on single steps. In a simplified flow equation with random forces, it was not clearly better than training on single steps, and 15 of 37 long runs of an atmospheric model were unstable although it had been trained over many steps (§3).
- **Vessels.** In one study, learned resistances and inertias reduced the pressure error to between about a half and a quarter in three groups of vessels, with 32 anatomies in all and simulations as the reference. One training for all groups together gave a smaller gain, a factor of 1.8. A quadratic term raised the error of this common training from 7.1 to 59.5% (§4).
- **Rivals.** For turbulence in two dimensions, a learned solver was about 80 times faster at equal accuracy than an ordinary one, about 40 times in a further test, and slightly slower than a more suitable one. For vessels and hearts we found no speed-up of a learned hybrid that was measured at equal accuracy (§5).
- **Pretrained models.** A solver can teach a pretrained model. As a guess for a solver, such a model has not been tested in the papers we hold. Its rival is the best simple guess from the previous time steps (§6).

**To remember.** Begin the judgement of a hybrid solver with five questions. What is learned? What checks it? On which quantity outside the fit was it tested? Which classical method was allowed the same error? How many independent cases were tested, and against which reference? The evaluation sheet in Lecture 1 §7 adds the inputs, the tuning of the rival, and the cost.

## 9. Open questions

- **Does a learned solver win in a vessel?** The comparison of times at equal accuracy that we hold concerns turbulence in a periodic square, where a very efficient classical method exists. In a branching vessel this method cannot be used directly, and the result could be different. The closest study of arteries compared its times with those of the reference itself (§5).
- **How much does a guess save in a pulsating flow?** The saving of a learned guess compared with the simple guesses of §6 is not reported in the papers we hold.
- **Which limits can be built into a learned term?** Steady flow is one for the friction in a straight vessel. For the loss of pressure at a branching, obvious candidates are no loss without flow and the behaviour of very slow flow. How much such limits improve the results for new shapes could be tested with the data of §4.
- **When does a hybrid calculation become unstable?** Training over more steps helped in several studies and did not prevent all failures. We know of no reliable sign before the failure occurs.
- **How should an incomplete equation be treated?** If the classical model itself deviates from the measurements, a solver that converges to it confirms the wrong result. A learned part could describe the deviation, and it would have to be distinguished from errors of the measurement (see pn5 §1 in the series on physics-informed networks).

## 10. Check yourself

**One question.** A network supplies the starting guess of a solver, and the solver continues to its tolerance. Which errors does the solver remove, and which remain?

Answer

It removes the error of the guess if it converges, if it checks the correct equation, if the problem has a single solution, and if the tolerance is strict enough. The last condition is easily missed, because the solver checks how well the equations are satisfied and not how far the solution is off. Take the two equations $x = 1$ and $0.000001\,y = 0.000001$, whose solution is $x = y = 1$. The guess $x = 1$, $y = 0$ leaves an error of only 0.000001 in the equations and passes a tolerance of 0.00001, although $y$ is completely wrong (see M2 §6). Compare the wanted quantity from this start with that from an ordinary one, and repeat both with a stricter tolerance. Agreement is a good sign and no proof. The errors of the grid, of a wrong inflow, and of a wrong shape remain, because the solver has them as well.

**Explain**

1.  A network proposes the starting pressure for a solver, and its proposal is completely wrong for one patient. Under which conditions is the final result nevertheless correct?
2.  Why can a correction with a small error in each single step lead to an unstable calculation after a hundred steps?
3.  In §2, two formulas with two fitted numbers each agree exactly with the solution at 72 beats per minute. Why is one of them also right in steady flow?

**Estimate**

4.  The gradient in the artery of the running example swings by 1,000 Pa/m at 120 beats per minute. Calculate the swing of the velocity with the friction of steady flow, and compare it with the exact value of 6.27 cm/s.
5.  A fitted friction term has $a = 1.3$. By how much is the steady flow wrong for a given pressure gradient, and by how much the pressure gradient for a given steady flow?
6.  A solver divides the error by ten in every ten iterations. A guess has an error of 20%. Which share of the iterations does it save compared with a start at zero, for a final error of 1% and of 0.0001%? Count whole iterations.

**Diagnose**

7.  A preprint reports a hybrid solver that is 200 times faster than “the simulation”. The simulation was also used to calculate the errors. What does the factor say, and what is missing?
8.  A learned friction term reproduces the measured pulsation of the flow in ten patients within 2%. The mean flow is not mentioned. What do you ask?
9.  In a study of 5 anatomies of one kind, an additional learned quantity reduces the error of the resistance itself, while the pressure of the whole network becomes less accurate. How is this possible?

**Decide**

10. You have a classical model of the arteries of the leg and 25 three-dimensional simulations. The model uses the friction of a steady flow and assumes no loss of pressure at the branchings. Which part would you learn first, and how would you test it?
11. A pretrained model predicts the flow in a new shape in one second. The solver takes three hours. The question of the clinic requires an error below 5%. How would you use the model, before anything is known about its error on such shapes?

**Research**

12. Design an experiment that shows whether a pretrained model is a useful starting guess for the pressure in a pulsating flow. Name the rival guess, the tolerance, and what is counted.
13. The friction term of §2 with the two numbers $a$ and $b$ agrees with the exact solution at one rate. At high rates, both parts of the exact friction, the one in step with the velocity and the one in step with its change, grow roughly with the square root of the rate. Why can no fixed pair of numbers follow this?
14. A group compares 40 settings of its network by the same division of the anatomies into five parts. It reports the error of the best setting from this division. Why is this error probably too low, and how would you obtain a better estimate?

**Design a whole study**

15. This exercise closes the series. Suppose that a hospital wants to know the pressure drop across a narrowing in an artery of the leg without inserting a pressure wire. The inputs are the shape from an image and the flow from ultrasound. A pretrained network is to be fine-tuned with simulations of earlier patients. In 40 further patients the pressure drop will also be measured with a wire, whose error has a standard deviation of 2 mmHg. For the decision of the hospital, assume that the prediction should lie within 4 mmHg of the measurement in more than 80% of such patients. All these numbers are made up. Before any result is seen, write down the rival, the split, the threshold, and the independent measurement. Say also what result would make you give up the network, and which statement the study cannot support.

Answers

1.  The solver converges from this start, the equation and the conditions at the inlet and the outlets are the correct ones, the problem has only one solution, the tolerance is strict enough, and the solver has the time to reach it. The bad proposal then costs additional iterations (§1).
2.  The network was trained on states of an undisturbed simulation. Its own corrections change the following states, and after some time they no longer resemble those of the training. Its corrections become worse there, and the errors reinforce each other (§3).
3.  Its additional friction depends only on recent changes of the velocity. In steady flow there are none, so the formula of steady flow remains, whatever the fitted values are. The other formula multiplies the velocity itself by the fitted number 1.50 (§2).
4.  7.4 cm/s, which is 19% too large. [Calculation: Question 4: Rate in radians: 2π × 2 per s = 12.57 per second, inertia 13,320 Pa·s/m²; Simplified: 1,000 ÷ √(13,320² + 1,750²) = 7.4 cm/s; Exact 6.27 cm/s, so the simplified swing is 19% too large]
5.  The flow is 23% too small, and the gradient 30% too large. [Calculation: Question 5: Steady flow: 1 ÷ 1.3 = 0.77, 23% too small; Pressure gradient for a given steady flow: 1.3 times the exact one, 30% too large] An error in percent needs the information which quantity was given (§2).
6.  30% and 10%: it needs 14 iterations instead of 20, and 54 instead of 60. [Calculation: Question 6: 1%: 20 iterations from zero. From the guess the limit is reached after 13.01, so 14 whole iterations are needed, 30% saved; 0.0001%: 60 from zero, and 53.01 from the guess, so 54, 10% saved; Without rounding up: 35% and 12%] The saving is the same, six iterations, and its share becomes smaller as the tolerance becomes stricter (§1).
7.  It says how much time the hybrid saves compared with the reference, which counts as exact here and may be more accurate than the question requires. Missing are the time of the best classical solver at the error of the hybrid, the hardware of both sides, and the cost of the training (§5).
8.  The mean flow or the mean pressure, because a term adjusted to the pulsation can be wrong for the steady part. In the calculation of §2, a perfect fit of the swing made the mean flow a third too small for a given pressure gradient. It should also be asked whether the ten patients were used for the fit.
9.  The result of the solver can react much more strongly to an error in one quantity than in another. A quantity that is learned a little better on average can have single large errors, and five anatomies hardly determine it. This is similar to the explanation given for the quadratic term in §4.
10. The part that causes most of the pressure error. The simulations show which one it is: insert the best values for the vessels alone, then for the branchings alone, and compare. The standard model neglects the loss at the branchings completely, but arteries to the legs have long vessels and few branchings, and in the study of §4 the authors attribute a marked gain in this group to the learned vessels. In vessels that branch many times, the branchings would come first. A learned friction should keep its known limit in steady flow. Whole anatomies, and not single branchings of the same anatomy, are left out for the test. The pressure of the entire network is compared with that of the standard model, and with a measurement if there is one (§4).
11. As a starting guess for the solver, which continues to its tolerance. Each case then provides the time saved and also the error of the prediction, and under the conditions of §1 the result is that of the solver. This error is the difference from the solver. The solver’s own error from the grid therefore has to be well below 5% too, which a finer grid shows for some cases. The guess saves only a part of the three hours. After a sufficient number of cases of the same kind, one can judge whether the prediction alone stays below 5%, and for which shapes. Cases outside this kind continue to be solved (§1, §6).
12. The same solver calculates the same heartbeats of new shapes from two guesses, the prediction of the model and the best simple guess, which is the previous time step or a continuation of the last two. The tolerance is the one required for the wanted quantity, and a stricter one is added. Iterations and total time are counted, including the time of the network. A network of the same architecture trained from scratch shows whether the pretraining mattered. The final results of both runs have to agree within the tolerance (§6).
13. With fixed numbers, the part in step with the velocity is the constant $a$, and the part in step with its change is $b$ times the rate. The first does not grow at all, and the second grows too fast. The pair that fits therefore changes with the rate: $a$ would have to increase and $b$ to decrease (§2).
14. Forty settings differ partly by chance, and the best one is also the luckiest for these anatomies. The setting should be chosen without the anatomies that provide the reported error. For each of the five parts, the choice is repeated with the other four alone, or a further group of anatomies is kept until the end (§6, §11).
15. One possible answer, fixed in writing and dated before the first wire measurement is compared. Other choices are possible if they are justified beforehand.
    - **Rivals.** The most important one is a 0D model with a standard formula for the narrowing, because it needs no training. The same network from scratch, with the same cases and the same effort of tuning, shows what the pretraining adds. A converged solver with the same shape and flow shows what a perfect copy of the simulation would achieve.
    - **Split.** By patient. All images, vessels, and simulations of one person stay on one side. The 40 patients serve neither for the pretraining nor for the fine-tuning, the choice of settings, or the decision when to stop. If the method is to be used elsewhere, they should come from another hospital. Their results are opened once.
    - **Threshold.** The network passes if at least 37 of the 40 predictions lie within 4 mmHg of the measurement. If the true share were only 80%, 36 or more would still agree in 8% of such studies, and 37 or more in 3%. [Calculation: How many of 40 patients have to agree: If the true share is 80%, 36 or more of 40 agree in 8% of such studies; If the true share is 80%, 37 or more of 40 agree in 3% of such studies; If the true share is 90%, 37 or more of 40 agree in 42% of such studies; Perfect prediction, independent normal errors of the wire, standard deviation 2 mmHg: within 4 mmHg in 95% of the patients, and 37 or more of 40 in 89% of such studies] The threshold is strict. A network with a true share of 90% would pass in only 42% of such studies, so a failure would not prove that it is useless. Even a perfect prediction would fail in 11%, because of the error of the wire. This number assumes that the errors of the wire are independent between patients and normally distributed around zero. The standard deviation alone does not determine it. [Calculation: Another distribution with the same standard deviation: Error of the wire: +5 mmHg in 8% of the patients, −5 mmHg in 8%, and none in 84%; Standard deviation: √(0.16 × 5²) = 2 mmHg; A perfect prediction agrees within 4 mmHg in 84% of the patients, and in 37 or more of 40 in 10% of such studies] If this is too uncertain, more patients are needed, and this too has to be decided before the test. In addition, the network has to agree in more patients than the 0D model, by a margin that is also fixed beforehand, because a lead of one or two patients can be chance. The totals alone do not show how uncertain this lead is. Count the patients in whom only the network agrees with the wire and those in whom only the 0D model does. A result of 37 against 35 can come from 2 and 0 such patients, or from 5 and 3. [Calculation: A lead of two patients, if each patient in whom only one method agrees fell to either method with equal chance: 2 and 0: at least this good for the network in ¼ = 25% of such studies; 5 and 3: in 93 ÷ 256 = 36%; 5 and 0: in 1 ÷ 32 = 3%] Neither shows that the network is better.
    - **Independent measurement.** The pressure drop from the wire, at the same places and in the same state of flow for which the prediction is made. It is used neither as an input nor to adjust the outlets, and the person who evaluates it does not know the predictions.
    - **Three results.** The network passes if it reaches the threshold and if its lead over the 0D model, judged by the two counts above, meets the rule fixed beforehand. If it reaches the threshold without such a lead, it agrees with the wire, but the study has shown no gain over the 0D model. If it misses the threshold, it has not passed. With 33 to 36 patients it remains open whether the network is good enough, and a new and larger study would be needed to decide this. With 32 or fewer, a true share of 90% is unlikely. [Calculation: A clear failure: If the true share is 90%, 32 or fewer of 40 agree in 4% of such studies]
    - **Giving up.** The network is given up if 32 predictions or fewer agree, or if the 0D model agrees in at least as many patients, also when the question of the threshold has remained open. The 0D model is used instead only if it reaches the threshold itself. If the converged solver fails too, a network that copies it better is not the remedy. Possible causes are the inputs, the assumptions, the grid, and the error of the wire. They are examined first, because further simulations of the same kind would share the first three.
    - **What remains open.** The study tests the physical goal of §7. The technical goal needs its own comparison, the time of the network and of a solver at the same error against a finer grid. The study also does not show that patients benefit from the prediction, or that it holds for other arteries.

## 11. Limits of the evidence

**In short.** The calculation of the friction concerns one straight, rigid, made-up tube with an exact solution, and nothing in it was learned by a network. The published results are simulations, except for the atmospheric model and one experiment on the canine heart, and mostly come from the authors of the methods.

- **A fit is not a network.** The two numbers of §2 show how an error can move into a quantity that nobody tested. How often this happens with trained networks, the calculation does not show.
- **The numbers of §2 depend on the case.** They hold for a radius of 4 mm, this viscosity, sine curves, and a given pressure gradient. In small vessels, where Wo is below 1, the friction of steady flow is a good approximation, and there is little to correct.
- **Few studies of vessels.** The results of §4 come from one preprint with 32 anatomies. Its networks and their settings were compared by the same cross-validation that provides the reported errors, so these are possibly somewhat too low. The study by Zhao et al. in §1 and §5 is also one preprint, with virtual subjects and a one-dimensional reference.
- **Classical test flows.** The strongest results on training inside a solver concern flows in two dimensions, without moving walls or branchings.
- **Sources known through another.** The studies on learned accelerators in the review by McGreivy and Hakim were not read. The later comparison by the authors of the learned averages is cited from the same review.
- **Our selection.** The papers were chosen for the subject and not by a systematic search. “We found none” refers to them only.

**To remember.** Calculate or measure the size of an error outside the fit anew for each vessel, because it depends on the case. What can be taken from this lecture is the test itself: a quantity and a condition that the fit did not use.

Table of evidence

| Result                                     | Source                                      | Kind of evidence                            | Cases                                                                                                                      | Reference                               |
|:-------------------------------------------|:--------------------------------------------|:--------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------|:----------------------------------------|
| Friction terms at several rates            | this lecture                                | calculation, two fitted numbers             | one made-up artery                                                                                                         | exact solution                          |
| Saving by a starting guess                 | this lecture                                | calculation with an assumed convergence     | none                                                                                                                       | none                                    |
| Learned guess, training inside the solver  | Um et al. 2020, own method                  | simulation                                  | five problems, mostly two dimensions                                                                                       | finer solver                            |
| Learned averages in a flow solver          | Kochkov et al. 2021, own method             | simulation                                  | turbulence in two dimensions                                                                                               | very fine simulation                    |
| The same against a stronger solver         | McGreivy and Hakim 2024                     | repeated comparison                         | the same kind of flow                                                                                                      | stronger classical method               |
| Atmospheric model with learned parts       | Kochkov et al. 2023, own method             | past weather                                | 37 long runs, two controls with shorter training                                                                           | weather reconstructed from observations |
| Learned correction in slow flow            | Gueyffier 2026, preprint, own method        | simulation                                  | mathematical shapes                                                                                                        | exact solver                            |
| Learned operator inside an iteration       | Zhao et al. 2026, preprint, own method      | simulation                                  | about 180 virtual subjects for each of two trees, of 7 and 55 arteries, and 32 with stiff arteries and high blood pressure | one-dimensional solver                  |
| Learned elements of vessel models          | Rubio et al. 2026, preprint, own method     | simulation                                  | 32 anatomies of patients                                                                                                   | 3D simulation, rigid walls              |
| Simplified model of the heart’s activation | Schrotter et al. 2026, own method           | simulation                                  | one model of the whole heart, simpler tests besides                                                                        | detailed model                          |
| PhysCARD                                   | Tran et al. 2026, preprint, own method      | simulation                                  | 25 test simulations, 5 of them on a finer mesh than in the training                                                        | openCARP                                |
| Hybrid models of the heart                 | Vadhavkar et al. 2026, preprint, own method | measurement on the heart and synthetic data | four sites of stimulation in the canine heart, number of animals not stated                                                | electrodes on the heart                 |
| Solver as teacher                          | Wei et al. 2026, preprint, own method       | simulation                                  | seven problems, six models                                                                                                 | numerical solver                        |
| Programs written by language models        | Li et al. 2025, own method                  | simulation                                  | five equations                                                                                                             | reference solutions                     |

## Further reading

- Um et al., *Solver-in-the-Loop* (2020): the clearest comparison of training on single steps and training inside the solver, with a case in which it did not help (Um et al. 2020).
- Kochkov et al., *Machine learning accelerated computational fluid dynamics* (2021): learned averages in a flow solver, compared at equal accuracy (Kochkov et al. 2021). Read it together with the review by McGreivy and Hakim (McGreivy and Hakim 2024).
- Rubio et al. (2026): vessel models with learned resistances, with an open discussion of what did not work (Rubio et al. 2026).
- Gueyffier (2026): a problem in which the learned part can be compared with an exact solution, and both roles of §1 occur (Gueyffier 2026).
- Zhao et al. (2026): a learned operator inside a classical iteration for networks of arteries, with tests on unusual cases (Zhao et al. 2026).
- Wei et al., *Solver-as-Teacher* (2026): a solver in the fine-tuning of pretrained models (Wei et al. 2026).
- Background modules: M2 §6 and §7 for iterative solvers, M5 §7 for the pulsating flow in a tube, and M5 §13 for 0D models.

## References

- Gueyffier 2026. Solver Exactness, Learned Flexibility: Equivariant Boundary-Correction Operators for Stokes Flow. https://arxiv.org/abs/2606.25075
- Kochkov et al. 2021. Machine learning accelerated computational fluid dynamics. https://arxiv.org/abs/2102.01010
- Kochkov et al. 2023. Neural General Circulation Models for Weather and Climate. https://arxiv.org/abs/2311.07222
- Li et al. 2025b. CodePDE: An Inference Framework for LLM-driven PDE Solver Generation. https://arxiv.org/abs/2505.08783
- McGreivy and Hakim 2024. Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations. https://arxiv.org/abs/2407.07218
- Rubio et al. 2026. Accelerated Patient-Specific Hemodynamic Simulations with Hybrid Physics-Based Neural Surrogates. https://arxiv.org/abs/2604.01549
- Schrotter et al. 2026. A physics-informed eikonal model for simulating arrhythmias in the human heart in real-time. https://www.researchgate.net/publication/396671247_A_Physics-Informed_Eikonal_Model_for_Simulating_Arrhythmias_in_the_Human_Heart_in_Real-Time
- Tran et al. 2026. PhysCARD: Physics-Grounded Reaction-Diffusion Learning for Long-Horizon Electrophysiology Simulation in Cardiac Digital Twins. https://arxiv.org/abs/2611.39819
- Um et al. 2020. Solver-in-the-Loop: Learning from Differentiable Physics to Interact with Iterative PDE-Solvers. https://arxiv.org/abs/2007.00016
- Vadhavkar et al. 2026. HAPI-EP: Towards Hybrid, Adaptive, and Predictive Digital Twins of Cardiac Electrophysiology. https://arxiv.org/abs/2606.15637
- Wei et al. 2026. Solver-as-Teacher: Solver-Guided On-Policy Post-Training Framework for PDE Foundation Models. https://arxiv.org/abs/2611.37497
- Zhao et al. 2026. A Bifurcation-Based Domain Decomposition Method with Neural Operators for Blood Flow Simulation. https://arxiv.org/abs/2610.02238
