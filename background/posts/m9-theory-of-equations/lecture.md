# Theory of the equations

Source: https://xserban.github.io/folia/background/posts/m9-theory-of-equations/ · Version 0.13 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Mishra and Molinaro 2020b, Section 2.1 The underlying abstract PDE, ‘2.1.1 The Forward problem’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains when an equation has exactly one stable solution, and what a network that is trained on the equation returns when it has none, several, or one with a jump. It follows a heated steel rod, a pipe, and a road with cars, constructed for this purpose, and ends with a table of the equations that the other lectures name. The lecture can be read alone. The lecture m1, which explains how a residual becomes an error, is a good preparation.*

## Introduction

A neural network can be trained to satisfy an equation. The training reduces the residual, which is what is left over when the output of the network is inserted into the equation, and it also reduces the distance from the values that are prescribed at the boundary. Such a network always returns something. The equation, however, may have no solution, or many of them, or one that changes completely with the last digit of the data. Its solution may also contain a jump, where the residual is not even defined. The training does not report any of this. It ends with a number for the loss and a smooth curve.

The first lecture on this subject, **M1**, follows one question: if the residual is small, how wrong is the solution? It assumes that there is *the* solution. This lecture explains when that is so, and what a trained network returns when it is not. It needs first-year mathematics only.

**Two running examples.** The first is the steel rod of M1. It is 10 cm long and heated evenly by an electric current. With both ends held at 0 °C, it reaches 10 °C in the middle. Now one thing is changed at a time. One end is left without any statement about it, or both ends are packed in perfect insulation, or a third condition is added. In each case we trained ten small networks on the equation and on the conditions that remained. One of the changes gives ten different temperatures, all with a loss close to zero. Two others leave a loss that no training can remove.

The second example is a road with a queue at a red light. The cars that arrive are spread out, and those in the queue stand close together. The end of the queue is a jump in the density of the cars, and it moves. Between the two, a pipe with warm water shows where data are needed. We constructed all these examples, and all their numbers are our own calculations.

**Outline.** The background explains what belongs to an equation besides the equation. Section 1 gives the three conditions of a problem that can be solved reliably, each with a visible failure. Section 2 treats the conditions at the ends, and what a network does if one is missing, wrong, or superfluous. Section 3 explains why it is harder to calculate a cause from its effect than the reverse. Section 4 sorts equations by what they do: they balance, spread, or transport. Section 5 follows the paths on which information travels, and derives from them where the data belong. Section 6 applies this to waves. Sections 7 and 8 explain how a smooth profile becomes a jump, why several solutions then exist, and why the usual loss fails at such a jump. Section 9 returns to the rod and derives the constant that M1 uses, also for other shapes. Section 10 describes the function spaces behind the theory and proves that a solution exists. Section 11 is a table of the named equations that the other lectures use.

**To remember.** A training loss does not say how many solutions a problem has. Whether there is exactly one, and whether it is stable, has to be known from the equation and its data.

## Background: an equation and its data

**In short.** An equation alone describes many situations. Only together with data, such as the heating, the temperatures at the ends, and the temperature at the start, does it become a problem with an answer. A network is trained on a loss with one term for the equation and one for each group of data.

### The rod and its data

In a steady state, all the heat that is produced in the rod flows to its ends. This gives the equation

$$
-u''(x) = f, \qquad f = 80\ \text{°C},
$$

where $u$ is the temperature, $x$ the position from 0 to 1, and $f$ the heating in a scaled form. **M1** derives it in its background section, and nothing more of it is needed here than one sentence: the curvature of the temperature is fixed by the heating. Curves with this curvature are easy to find. One is $40\,x(1-x)$. Every other one differs from it by a straight line,

$$
u(x) = 40\,x(1-x) + a + b\,x ,
$$

with any two numbers $a$ and $b$. The equation describes *all* evenly heated rods of this length. Which of them is meant is said by two further statements, for instance that both ends have 0 °C. They give $a = b = 0$.

If the temperature also changes with time, the equation is

$$
u_t = u_{xx} + f .
$$

A letter at the foot stands for a derivative: $u_t$ is the rate of change in time, and $u_{xx}$ is the second derivative in space. One unit of time is 800 seconds, as in M1. The heat that does not flow away warms the rod. This heat equation needs one more statement, the temperature at the start.

The heating, the values at the ends, and the values at the start are the data. An equation with its data is a *problem*. Two problems with the same equation can behave in opposite ways, and most of this lecture is about the data.

### The loss of a network

A network $u_\theta$ takes the position and returns a temperature. Its weights are called $\theta$. Its residual is $\mathcal R = -u_\theta'' - f$, as in M1. The training lowers a sum of mean squares,

$$
\text{loss} = \underbrace{\text{mean of } \mathcal R^2}_{\text{equation}} \;+\; \underbrace{u_\theta(0)^2 + u_\theta(1)^2}_{\text{conditions at the ends}} ,
$$

and for other problems a term for the start is added. Each term may have a weight, and the weights are chosen by the user. We use the weight 1 everywhere, unless another number is given.

This lecture shows several networks that we trained ourselves. All are small, with two hidden layers of 20 tanh units, and are trained with 20,000 steps of the optimiser Adam. For every setting there are ten, which differ only in their random starting weights, and all ten are shown or counted. What we report about them is an observation. It shows what can happen, and other networks and other training methods can give other results. Where we give a reason for it that we did not test, we call it a possible one.

The conditions of all our training runs

|                            | Rod (Section 2)             | Pipe (Section 5)                   | Road (Section 8)                                |
|:---------------------------|:----------------------------|:-----------------------------------|:------------------------------------------------|
| Unit of the output         | 10 °C                       | height of the pulse                | 150 cars per km                                 |
| Units of length and time   | 10 cm                       | 10 m, 10 s                         | 1 km, 36 s                                      |
| Points for the equation    | 64, fixed and evenly spaced | 1,000 in each step, random and new | 1,000 in each step, random and new              |
| Points for the conditions  | the two ends                | 101 at the start, 201 at one end   | 201 at the start, 101 at each end for the queue |
| Settings with ten networks | 7                           | 2                                  | 3                                               |
| Weights of the terms       | all 1                       | all 1                              | all 1. In the third setting 100 on the start    |

Points, units, and weights of the runs.

The rest is the same for all: one input for each variable, starting weights with the seeds 0 to 9, and a step size of Adam that falls from 0.005 to 0.000005. The units matter, because they decide how much one term counts against another: a loss with the weight 1 has another meaning if the temperature is measured in other units. No run was left out. The programs and all results are kept with the source files of the lecture.

### Waves

One tool of M1 returns in several sections. The functions $\sin(k\pi x)$ have $k$ half-waves along the rod and are zero at both ends. Two derivatives turn such a wave into itself, multiplied by $-(k\pi)^2$. For an equation with constant coefficients it is therefore often enough to ask what happens to each wave.

**To remember.** A problem is an equation together with its data. The equation fixes how the solution bends or changes, and the data select one solution among many.

## 1. Three conditions

**In short.** A problem is called *well posed* if it has a solution, if it has only one, and if small changes of the data change the solution only a little. Three examples show one failure each. An insulated heated rod has no steady temperature. A rod without a statement about one end has infinitely many. Heat run backwards has at most one starting temperature, but the smallest error in the data changes it completely.

### No solution

Pack the whole rod, ends included, in perfect insulation, and leave the current on. Heat is produced and cannot leave. The rod becomes warmer by 0.1 °C every second, for as long as the current flows. A steady temperature does not exist.

> **Calculation.** The insulated rod: 0.4 W/cm³ ÷ 4 J/(cm³ K) = 0.1 °C per second; 10 minutes: 0.1 × 600 = 60 °C

The equation says the same. Insulation means that no heat crosses the ends, so the slope is zero there: $u'(0) = u'(1) = 0$. Integrate $-u'' = f$ over the rod:

$$
u'(0) - u'(1) = \int_0^1 f\,dx .
$$

The left side is the heat that leaves, and the right side is the heat that is produced. With insulated ends the left side is zero. A solution can exist only if the heating and cooling along the rod add up to zero, and for an even heating of 80 °C they do not.

### Several solutions

Hold the left end at 0 °C and say nothing about the right end. Every curve $40\,x(1-x) + b\,x$ satisfies the equation and the condition. If the right end happens to be at 100 °C, the middle has 60 °C. If it is at 0 °C, the middle has 10 °C. The two rods obey the same equation and the same condition.

> **Calculation.** The rod without a condition at the right end: All curves 40x(1 − x) + bx; Right end at 100 °C: b = 100, and the middle has 10 + 50 = 60 °C

Something similar happens if the equation is complete but nonlinear. **M1** describes a rod in which the heating grows with the cube of the temperature and which has two steady states, a cold one and a hot one. There no statement is missing. The equation itself allows both.

### An unstable solution

Hold both ends at 0 °C, switch the current off, and measure the temperature after a while. The question is what it was 80 seconds earlier. There is at most one answer. But a pattern with five half-waves fades within these 80 seconds by a factor of 50 billion, and going backwards multiplies by this factor. An error of one hundred-millionth of a degree in the measurement becomes an error of 520 °C in the answer. M1 follows this example in the section “Equations without a constant”.

> **Calculation.** Heat run backwards by 80 s, wave with five half-waves: Rate: (5π)² = 246.7 per unit of 800 s, so 24.67 in 80 s; Factor: exp(24.67) = 5.2 × 10¹⁰; 10⁻⁸ °C × 5.2 × 10¹⁰ = 520 °C

In the plain steady rod with two held ends nothing of this kind occurs. If one end is wrong by 0.1 °C, the temperature is wrong by at most 0.1 °C everywhere.

### The definition

A problem is well posed if

1.  it has a solution,
2.  it has only one, and
3.  the solution depends continuously on the data, so that the change of the solution becomes as small as desired if the change of the data is small enough.

A problem that misses one of them is called ill-posed. The three conditions go back to the French mathematician Jacques Hadamard. They are not a matter of taste. Measured data always contain errors, and a computer rounds. If the third condition fails, the calculated solution belongs to slightly different data, and it can be entirely different from the one that was wanted.

Papers on physics-informed networks use the same words, but not always with all three conditions. Mishra and Molinaro assume that the problem with complete data is well posed [Mishra and Molinaro 2020b, Section 2.1 The underlying abstract PDE, ‘2.1.1 The Forward problem’], and by this they mean that exactly one solution exists. Their subject is the case in which the boundary values are unknown and the solution is measured in a part of the region. Then the problem is ill-posed, and a bound for the error needs a limit on the solution. For steady heat conduction this is a problem that Hadamard already used as an example [Mishra and Molinaro 2020b, Section 3.1 The underlying inverse problem]. It returns in Section 3.

| What fails        | Example                            | What a small loss can mean                                                           |
|:------------------|:-----------------------------------|:-------------------------------------------------------------------------------------|
| No solution       | insulated rod with heating         | the loss cannot reach zero, or only along curves that grow without limit             |
| Several solutions | rod without a condition at one end | one of many solutions, chosen by the network, its training, and its starting weights |
| No stability      | heat run backwards                 | a solution for slightly different data, which may be far away                        |

The three failures, and what they do to a loss. The first line has two cases. The insulated rod belongs to the first of them, and the Research part of Section 3 gives an example of the second, in the box on two conditions on one side.

**To remember.** Before a network is trained, three questions should have an answer: is there a solution, is it the only one, and does it stay close if the data change slightly? The loss answers none of them.

#### Research: details of the definition (research level)

Stability depends on how changes are measured

Whether the third condition holds depends on the measures of size for the data and for the solution.

Let the temperature of the steady rod be the datum, and the heating the unknown. A wave of the height $10^{-3}$ with $k = 100$ half-waves in the temperature changes the heating by $(100\pi)^2 \times 10^{-3}$, about 99. Measured by heights, the problem is unstable, because the factor grows with $k$ without limit. Now measure a change of the temperature by the size of its second derivative. Then the same change is large from the beginning, and the factor is exactly 1.

With this freedom every linear problem with exactly one solution could be declared stable. The declaration is only useful if the measure fits the real errors. A thermometer limits the height of its error, not the curvature. A statement that a problem is well posed should therefore name both measures, and the measure of the data should be one that the measurement can fulfil.

For linear problems, two conditions imply the third

If a linear problem has exactly one solution for *all* data of a suitable space, stability follows.

Let $A$ be a bounded linear map from one complete space onto another, and let it be one to one. The bounded inverse theorem says that $A^{-1}$ is bounded too: there is a number $C$ with $\|u\| \le C\,\|Au\|$. This is the constant between residual and error that M1 uses, and the theorem says that it exists without giving its value.

Heat run backwards does not contradict the theorem. There the solution is unique, and existence is what fails: most temperature profiles are not the late state of any rod. A profile whose waves have the heights $1/k$ would need a start with the heights $\exp(k^2\pi^2 t)/k$, which is not a function of finite size. So for this problem the first and the third condition fail together.

The theorem needs completeness, which Section 10 explains, and it needs solutions for all data of the space.

Why the constant of an unstable problem is not improved by a finer calculation

On a grid with finitely many points, every linear problem with one solution is stable, because a matrix with an inverse has a finite largest amplification.

For an unstable problem this amplification depends on the grid. In the heat problem backwards, a grid that carries waves up to $k$ half-waves amplifies by $\exp(k^2\pi^2 t)$, and each refinement makes it larger. In a stable problem the amplification approaches a limit. A calculation that becomes worse on finer grids, or with larger networks trained longer, is therefore a typical sign of an ill-posed problem. It is no proof. An explicit method for the ordinary heat equation also explodes if the grid is refined and the time step is kept, and at a jump the usual loss can grow with a larger network (Section 8). A coarse grid hides the instability, and it does so by leaving out the details that cannot be known.

## 2. Conditions at the ends

**In short.** The steady rod needs two conditions, usually one at each end: the temperature, the heat flow, or a rule that connects the two. If the heat flow is prescribed at both ends, the temperature level remains open. If one is missing, the loss can still go to zero, and our ten networks give ten different temperatures. If a condition is wrong and contradicts nothing else, the loss goes to zero too, and our ten networks agree on a wrong temperature. If the conditions contradict each other or the equation, the loss stays above zero, and the network returns a compromise that solves no part of the problem.

### Three kinds of conditions

What happens at an end of the rod depends on what it touches, and there are three standard cases.

**A prescribed value.** The end is held at a known temperature: $u(1) = 0$. The name is Dirichlet condition. In a vessel, the blood at the wall has the velocity of the wall, which is the same kind.

**A prescribed flux.** The heat that crosses the end is known, and with it the slope: $u'(1) = g$. An insulated end has the slope zero. The name is Neumann condition. An outlet of a vessel on which a known force acts is a related case.

**An exchange.** The heat that leaves is proportional to the difference between the temperature of the end and that of the surroundings: $-u'(1) = \kappa\,u(1)$, if the surroundings are at 0 °C. The name is Robin condition, and $\kappa$ is the exchange number. It compares how easily heat crosses the surface with how easily it flows along the rod.

The third kind contains the other two as limits. With an exchange at both ends, the temperature of the rod is

$$
u(x) = 40\,x(1-x) + \frac{40}{\kappa} .
$$

For an assumed heat transfer coefficient of 5,000 W/(m² K), as in fast moving water, $\kappa$ is 10, and the ends are at 4 °C instead of 0. For an assumed 10 W/(m² K), as in still air, it is 0.02, and the ends would reach 2,000 °C, if the steel survived it and lost no heat through its side. For a large $\kappa$ the end behaves like one with a prescribed value, and for a small one like an insulated end. A prescribed value is thus an idealisation, and its accuracy can be estimated.

> **Calculation.** The rod in moving water and in still air: Exchange number: heat transfer coefficient × length ÷ conductivity; Water, 5,000 W/(m² K): 5,000 × 0.1 ÷ 50 = 10, ends at 40 ÷ 10 = 4 °C; Air, 10 W/(m² K): 10 × 0.1 ÷ 50 = 0.02, ends at 40 ÷ 0.02 = 2,000 °C

The two ends may have conditions of different kinds. If the left end is at 0 °C and the right end insulated, all heat leaves on the left, and the right end is the warmest place, with 40 °C. Books speak of mixed boundary conditions.

> **Calculation.** One end at 0 °C, the other insulated: u = 80x − 40x²: slope 80 − 80x is zero at the right end; Right end: 80 − 40 = 40 °C; Mean: 40 − 40/3 = 27 °C

**To remember.** For the steady rod, prescribe one statement at each end about the value, the flux, or an exchange in which a warmer end loses more heat, and at least one that is not a pure flux. Two statements on one side and none on the other do not replace this in a plate or a vessel (Section 3).

### Seven sets of conditions, ten networks each

A network does not know which conditions a problem needs. It lowers the terms that are in the loss. We trained ten networks on the equation of the rod with each of seven sets of conditions. Figure 1 shows the temperatures that they returned.

**Figure 1.** A loss near zero does not say that the solution is unique or correct. Here the loss stays far above zero only where the conditions contradict each other or the equation. Each thin line is one trained network. The dashed line is the temperature of the rod with both ends at 0 °C. The dots show the loss of each network at the end of the training. *Try:* compare “no condition at the right end” with “right end 2 °C too high”. The loss is small in both, and only the first can be recognised by training again. *Simplified:* one size of network, and all terms of the loss have the same weight.

| Conditions in the loss                     | Solutions       | Loss after training, °C² | What the ten networks return                       |
|:-------------------------------------------|:----------------|:-------------------------|:---------------------------------------------------|
| both ends 0 °C                             | one             | at most 0.002            | the correct curve, error at most 0.00019 °C        |
| left end 0 °C, nothing for the right end   | infinitely many | at most 0.002            | ten curves, 7 to 53 °C in the middle               |
| slopes at both ends, 40 and −40            | infinitely many | at most 0.002            | one shape at ten levels, 69 to 91 °C in the middle |
| no condition                               | infinitely many | at most 0.002            | ten curves, 56 to 91 °C in the middle              |
| left end 0 °C, right end 2 °C by mistake   | one             | at most 0.002            | ten equal curves, all wrong by up to 2 °C          |
| both ends insulated                        | none            | 2,133                    | a compromise at ten levels                         |
| both ends 0 °C, and slope zero at the left | none            | 480                      | ten equal compromises                              |

Seven sets of conditions for the rod with 80 °C of heating, ten networks each. The exact loss of a solution is zero in the first five rows. The loss would be 6,400 °C² for a network that returns zero in the first row. Own training runs.

The rows form three groups.

**A condition is missing.** The networks reach a loss that is practically zero, because solutions exist. Each network finds another one, depending on its random starting weights. The size of the remaining loss says nothing about which of them is close to the true rod, since the loss contains no information about the missing end. More training, a larger network, or more points cannot help, because they add no statement about that end.

**A condition is wrong.** The problem has exactly one solution, and all networks find it. It belongs to another rod. The error is a straight line from 0 °C at the left to 2 °C at the right, with a root mean square of 1.15 °C. The residual of the equation is close to zero everywhere, since a straight line has no curvature. Nothing in the training shows the mistake, and the networks even agree with each other. Only a comparison with a measurement or with knowledge from outside can show it.

> **Calculation.** Right end at 2 °C instead of 0 °C: The error is the straight line 2x; Middle: 1 °C, root mean square: 2 ÷ √3 = 1.15 °C

**The conditions contradict each other.** The loss cannot reach zero, and the networks return the curve for which the sum of all violations is smallest. For the insulated rod the smallest loss is 2,133 °C². One third of it comes from the equation and two thirds from the conditions. The curves of the networks bend only two thirds as strongly as the heating demands, and heat flows through ends that were declared insulated. What is returned depends on the weights. If the conditions count 100 times as much, the result is an almost constant temperature with a residual of 78 °C, nearly the whole heating. In both cases the curve describes neither a heated rod nor an insulated one.

> **Calculation.** The smallest loss for the insulated rod: Constant curvature −2q, so the slopes at the ends are +q and −q; Loss: (80 − 2q)² + 2q², smallest at q = 80 ÷ 3 = 26.7; Equation: 26.7² = 711, conditions: 2 × 26.7² = 1422, sum 2,133 °C²; Middle above the ends: q ÷ 4 = 6.7 °C

> **Calculation.** The same with the weight 100 on the conditions: Smallest at q = 80 ÷ 102 = 0.78; Slopes at the ends 0.78, residual 78.4 °C; Middle above the ends: 0.2 °C

**One condition too many.** To the rod with both ends at 0 °C, someone adds the statement that no heat leaves at the left end, $u'(0) = 0$. In the true rod the slope there is 40 °C per length. The best compromise has 12 °C at the left end, −12 °C at the right end, and a slope of 12 °C per length at the left. All three conditions are wrong by the same amount, and the loss is 480 °C². The residual of the equation is only 6.9 °C, less than 9% of the heating, and looks acceptable if it is reported alone.

> **Calculation.** The smallest loss with the third condition u′(0) = 0: Left end 12.0 °C, slope there 12.0 °C per length, right end −12.0 °C; Equation: 48, conditions: 432, sum 480 °C²; Root mean square of the residual: 6.9 °C; Root mean square error of the temperature: 6.9 °C

**To remember.** A loss near zero does not exclude a missing or a wrong condition. Networks that differ are a warning, and networks that agree prove nothing. A loss that stays positive can come from a contradiction, from a failed training (Section 5), or from a jump (Section 8).

### Superfluous data are not always a mistake

A third statement about the rod does no harm if it is true. A thermometer in the middle that reads 10 °C agrees with the solution, and the loss can still reach zero. Measurements are added to the loss of a network for this reason. If they contain errors, the loss no longer reaches zero, and the size that remains should correspond to the accuracy of the thermometer. If it is much larger, the equation, a condition, or the data are wrong, or the training has not found the solution (Section 5), and the loss does not say which.

The case with a prescribed flux at both ends is different. Two conditions are present, and still one degree of freedom is left: the temperature can be raised everywhere by the same amount. At the same time there is one demand on the data, since the heat that is produced must equal the heat that leaves. This pair occurs in steady problems in which only fluxes are prescribed and nothing inside depends on the level. If the rod also lost heat through its side, in proportion to its temperature, the level would be fixed, and any heating would be allowed. In flow simulations it concerns the pressure. If the velocity is prescribed on the whole boundary, the equations of an incompressible fluid contain only pressure differences, and the pressure is determined up to a constant, which has to be fixed separately [Nolte and Bertoglio 2022, Full‐dimensional description].

A network usually fixes the free constant by accident. If only the slope, the heat flow, or the pressure difference is needed, this does no harm. If the value itself is used, the constant has to come from one more piece of data, for instance the value at one point or the mean.

**To remember.** If only fluxes are prescribed, and nothing inside depends on the level, check two things: whether production and outflow balance, and which value fixes the free constant.

#### Research: the same statements in the weak form (research level)

The weak form, explained in **M1**, does not demand the equation at every point. The equation is multiplied by a test function $v$, integrated over the rod, and integrated by parts once, and the result has to hold for every admitted $v$. This form also shows how each condition enters, and when exactly one solution exists. With the heat flow through the ends written out, it reads

$$
\int_0^1 u'v'\,dx \;-\; \big[u'v\big]_0^1 = \int_0^1 f\,v\,dx .
$$

A prescribed value is demanded of $u$ itself, and the test functions are zero there. A prescribed flux $g$ is inserted into the bracket, and the test functions are free. The exchange condition adds $\kappa\,u(0)v(0) + \kappa\,u(1)v(1)$ to the left side. Nothing else changes between the cases, which are treated together in lecture notes such as those of Clason [Clason 2017, Section 7 Weak solution of elliptic PDEs, ‘Robin conditions’].

If one end is left without any statement, the bracket contains an unknown number and the balance cannot be evaluated. This makes a missing condition visible, but only if the bracket is written out. A program that omits the bracket and leaves the test functions free has silently chosen an insulated end. If the test functions are zero at both ends, the bracket disappears, and the missing condition shows as little as in the residual at points.

The same form shows when there is only one solution. Let $w$ be the difference of two solutions. The heating cancels, and we may choose $v = w$.

- *Both values prescribed.* What remains is $\int_0^1 w'^2\,dx = 0$. So $w$ has no slope and is constant. It is zero at the ends, and therefore everywhere: the two solutions are the same.
- *Both fluxes prescribed.* Again $w$ is constant, but now nothing makes it zero. This is the free level of the temperature.

The box turns this into numbers, and adds the existence of a solution.

When each set of conditions gives exactly one solution

The theorem of Lax and Milgram (Section 10) needs more than a positive left side. Tested with the function itself, the left side must be at least a fixed part of the size squared, and the size counts values and slopes: $\|v\|^2 + \|v'\|^2$. Then exactly one solution exists.

One row step by step: if both values are zero, Section 9 shows that $\|v'\|^2$ is at least $\pi^2 = 9.87$ times $\|v\|^2$. In the worst case the size squared consists of 1 part values and 9.87 parts slopes. The left side contains the slopes, which are $9.87/10.87 = 0.908$ of the whole.

| Conditions                | Left side for $v = u$       | Smallest part                         |
|:--------------------------|:----------------------------|:--------------------------------------|
| both values               | $\lVert v'\rVert^2$, with $\lVert v\rVert \le \lVert v'\rVert/\pi$       | $\pi^2/(1+\pi^2) = 0.908$                               |
| one value, one flux       | $\lVert v'\rVert^2$, with $\lVert v\rVert \le 2\lVert v'\rVert/\pi$       | $\pi^2/(4+\pi^2) = 0.712$                               |
| two fluxes, mean zero     | $\lVert v'\rVert^2$, with $\lVert v\rVert \le \lVert v'\rVert/\pi$       | 0.908                                 |
| two fluxes, all functions | $\lVert v'\rVert^2$, zero for constants | 0                                     |
| exchange                  | $\lVert v'\rVert^2 + \kappa v(0)^2 + \kappa v(1)^2$                     | positive for $\kappa > 0$, at most $2\kappa$ |

The smallest part for the plain rod. The inequalities are derived in Section 9. For the exchange, constants show that the part is at most $2\kappa$, and it is at least half of the smaller of 1 and $\kappa$.

For two fluxes the theorem applies to the functions with mean zero. The weak form with $v = 1$ then gives the condition on the data, $\int f + g_1 - g_0 = 0$ with $g_0 = u'(0)$ and $g_1 = u'(1)$. In the language of functional analysis, the constants are the null space, and one may also work with classes of functions that differ by a constant, the quotient space.

In a plate or a vessel, the second row corresponds to a held part of the edge and a prescribed flux on the rest. Exactly one solution exists if the region is connected and the held part has a positive length or area, and single points are not enough.

The lower limit for the exchange follows from $v(x) = v(0) + \int_0^x v'$, which gives $\|v\|^2 \le 2v(0)^2 + \|v'\|^2$, because $(a+b)^2 \le 2a^2 + 2b^2$ and the Cauchy–Schwarz inequality bounds the square of the integral by $x\,\|v'\|^2$.

## 3. From effects to causes

**In short.** Many equations smooth: a rough cause has a smooth effect. Going from the cause to the effect is then easy, and going back amplifies the errors of the measurement, the more the finer the detail. This is a property of the question and not of the method. The way out is additional knowledge about the cause, for instance that it is smooth or has few parameters. Such knowledge has to be stated, because it decides a part of the answer.

### Two questions for one equation

The equation of the rod can be asked in two directions. The heating is known, and the temperature is wanted: this is the forward problem. Or the temperature was measured, and the heating is wanted: this is an inverse problem.

In the forward direction, a wave with $k$ half-waves in the heating is divided by $(k\pi)^2$. A rough heating gives a smooth temperature, and errors of the heating shrink. In the other direction, the same wave is multiplied by $(k\pi)^2$. The smooth temperature has to give back the rough heating, and the small ripples of the measurement are enlarged together with the small traces of the true details.

Suppose the temperature is measured at three neighbouring points with an accuracy of 0.01 °C each, and the curvature is calculated from them. With a distance of 10 mm between the points, the error of the heating is typically 2.4 °C, or 3% of it. With points every 2 mm, which should show finer details, it is 61 °C, or 77%. The thermometers are equally good in both cases. Measuring more densely and calculating in the same way makes the result worse.

> **Calculation.** Heating from three neighbouring temperatures, each with an error of 0.01 °C: Errors add as 1 + 4 + 1 = 6 squares: 0.01 × √6 = 0.0245 °C; Every 10 mm, spacing 0.1: 0.0245 ÷ 0.1² = 2.4 °C, 3% of the heating; Every 2 mm, spacing 0.02: 0.0245 ÷ 0.02² = 61 °C, 77%

Figure 2 shows the inverse problem for a rod that is heated in one zone only. The temperature is measured at 99 points. The heating is calculated wave by wave, and the calculation stops after a chosen number of waves.

**Figure 2.** The more detail is asked for, the more the noise of the measurement takes over the answer. Top: the measured temperature and the one that follows from the calculated heating, which can hardly be distinguished. Bottom: the true heating (dashed) and the one calculated from the measurement. *Try:* increase the number of waves, and find the number with the smallest error. Then make the measurement 100 times more accurate. *Simplified:* one random set of measurement errors, and a heating that we know.

With few waves the heated zone is too wide and too flat. With many, it disappears in the noise. For an accuracy of 0.01 °C the best number is 10 waves, with an expected error of 1.7 °C. With an accuracy of 0.0001 °C, 16 waves are best. A measurement that is 100 times more accurate thus shows six more waves in this smooth heated zone. With sharp edges there would be more to gain. From about ten waves on, all these solutions reproduce the measured temperature within its accuracy, so the measurement cannot decide between them.

> **Calculation.** Heating from 99 temperatures, expected error for the number of waves that are kept: Error 0.01 °C, 5 waves: missing detail 7.2, noise 0.3, together 7.2 °C; 10 waves, the best number: 0.7 and 1.6, together 1.7 °C; 40 waves: 0.0 and 46, together 46 °C; Error 0.0001 °C: best with 16 waves, 0.05 °C

**To remember.** Finer details of a cause are amplified more strongly, and so are the errors in the data. The accuracy and the number of the data set a limit to the detail that can be recovered from them alone, and a better network does not move this limit.

### How fast the amplification grows

Inverse problems differ in how fast the factor grows with the fineness of the detail.

| From the effect to the cause   | Factor for $k$ half-waves | $k = 1$ | $k = 5$ | $k = 10$ |
|:-------------------------------|:------------------------------|:--------|:--------|:--------|
| heating from the temperature   | $(k\pi)^2$                       | 10      | 247     | 987     |
| temperature 80 seconds earlier | $\exp(k^2\pi^2/10)$                       | 2.7     | $5 \times 10^{10}$ | $7 \times 10^{42}$ |

Amplification in two inverse problems of the rod. [Calculation: Amplification of a wave with k half-waves: k = 1: heating (kπ)² = 10, heat 80 s back 2.7; k = 5: heating (kπ)² = 247, heat 80 s back 5.2 × 10¹⁰; k = 10: heating (kπ)² = 987, heat 80 s back 7 × 10⁴²]

If the factor grows like a power of $k$, the problem is called *mildly ill-posed*. More accurate data then give noticeably more detail. If it grows exponentially, the problem is severely ill-posed. Beyond a certain fineness nothing can be recovered with any realistic accuracy.

An example from the heart is severely ill-posed. The electrical potential on the surface of the heart is calculated from electrodes on the chest. Jiang et al., who developed a method for it, call this inverse step challenging because the problem is ill-posed [Jiang et al. 2024, ¶3]. The lecture **hc2** treats it. The problem of heat run backwards returns whenever a process that diffuses is traced back to its origin.

### Additional knowledge

If the data cannot decide, something else has to. All remedies add knowledge about the cause, and this is called regularisation. There are three common forms.

**Fewer unknowns.** The heating is described by a few numbers, for instance the position, the width, and the strength of one heated zone. Then the finest details are excluded from the start. The price is a fixed form: if there are two zones, the answer is still one. The lecture **cm9** chooses between such descriptions for the stiffness of the heart.

**A penalty.** The answer is the heating for which the misfit to the data plus a penalty is smallest. A penalty on the size of the heating is called Tikhonov regularisation. It damps the waves whose trace in the data is weak and leaves the others almost unchanged. Nolte and Bertoglio write in a review on blood flow that regularisation is crucial if a problem is ill-posed, for example with noisy data [Nolte and Bertoglio 2022, General mathematical formulation].

**A limit.** The cause is known to lie between two values. **M1** shows for the heat problem how such a limit gives a bound for the error, which becomes weak far from the data.

A network brings a fourth form, often without a statement. Networks learn smooth functions before rough ones, which **pn3** explains under the name of spectral bias. A network that is trained on noisy data and an equation, and is stopped after some time, often returns a smooth cause. This may be a good choice. But the smoothness comes from the architecture, the optimiser, and the number of steps, and not from the data. If these are changed, the answer can change too.

**To remember.** In an ill-posed problem, a part of the answer comes from the data and a part from an assumption. A paper should name the assumption, and a result that changes with the size or the training time of the network may contain one that was made unnoticed. A result that does not change is no proof that the data decided it.

### Two causes with the same effect

Sometimes even perfect data are not enough. The scaled heating $f$ is the electrical power per volume, multiplied by the square of the length and divided by the conductivity. If the power and the conductivity are both doubled, $f$ stays the same, and with held ends the temperature does too. Steady temperatures can then determine the ratio of the two, and never both. To separate them, more knowledge is needed, such as the heat flow at one end, or the time in which the rod warms up together with its heat capacity.

The artery of the lecture **pn1** has the same property: the velocity depends on the ratio of pressure gradient and viscosity. This is a failure of uniqueness, and more accurate measurements of the same quantity do not remove it. The parameters are then called *not identifiable*. In practice there is a gradual transition. Two parameters may be distinguishable in principle, but only through details that are smaller than the noise.

**To remember.** Before parameters are fitted, ask whether two different sets of them would give the same data. If so, no loss and no amount of data of this kind can tell them apart.

#### Research: Hadamard’s example and the penalty (research level)

Two conditions on one side: the Cauchy problem for Laplace’s equation

In a flat plate without heating, the temperature satisfies Laplace’s equation, $u_{xx} + u_{yy} = 0$. Values or fluxes on all four edges, with values on at least one, give a well-posed problem. The number of conditions is the same if both value *and* flux are prescribed on one edge and nothing on the opposite one. This is the case if only one face of a wall can be reached.

Let the temperature on the edge $y = 0$ be zero and the flux there $\sin(kx)/k$. The solution is

$$
u(x,y) = \frac{\sin(kx)\,\sinh(ky)}{k^2} .
$$

For growing $k$ the data approach zero, and the solution at $y = 1$ grows without limit: 1.18 for $k = 1$, 110 for $k = 10$, and 610,000 for $k = 20$. Measuring the data by their slopes, or by any fixed number of derivatives, does not help, because this multiplies them by a power of $k$, and the solution grows exponentially.

> **Calculation.** Cauchy problem for Laplace’s equation, solution at y = 1: k = 1: 1.18; k = 10: data 0.1, solution 110; k = 20: data 0.05, solution 6.1 × 10⁵

Existence fails as well. Let the data contain all waves with the heights $\exp(-\sqrt k)/k$. This function has derivatives of every order. The solution would contain the waves with the heights $\exp(-\sqrt k)\sinh(ky)/k^2$, which grow without limit at every depth $y > 0$. So there is no solution, however thin the layer is.

Uniqueness holds: data that are exactly zero continue as zero. This property is called unique continuation, and it holds also if the data are given only on a part of the edge. If a limit for the solution on the far side is known, a bound follows, and M1 calculates it in the box on a wall that is accessible from one side.

If, in contrast, the value is given on each of the edges $y = 0$ and $y = 1$, each wave is at most as high inside as at the edges, and the problem is well posed. The place of the conditions matters, and not only their number.

What a Tikhonov penalty does to each wave

Let $d_k$ be the height of the wave $k$ in the measured temperature, and let $g_k$ be the height in the heating that is sought. The temperature that belongs to $g_k$ is $g_k/\lambda_k$ with $\lambda_k = (k\pi)^2$. The smallest value of

$$
\sum_k \Big(\frac{g_k}{\lambda_k} - d_k\Big)^2 + \alpha \sum_k g_k^2
$$

is found for each wave separately by setting the derivative to zero:

$$
g_k = \frac{\lambda_k\,d_k}{1 + \alpha\,\lambda_k^2} .
$$

Without the penalty this is $\lambda_k d_k$, the unstable formula. With it, waves with $\lambda_k \ll 1/\sqrt\alpha$ pass unchanged, and those with $\lambda_k \gg 1/\sqrt\alpha$ are suppressed. The amplification has a largest value, $1/(2\sqrt\alpha)$. The third condition of Section 1 is thus restored, for a different problem. Its solution with perfect data is no longer the true heating, and $\alpha$ balances the two errors. A usual rule is to increase $\alpha$ until the misfit has the size of the noise.

In the language of probability, the same formula gives the most probable heating if the measurement errors of all waves are independent and normally distributed with one variance, and the heights $g_k$ with another, all with the mean zero. Then $\alpha$ is the variance of the errors divided by the variance of the heights. **M4**, section 2, derives such a penalty from a prior.

Problems that are well posed in one direction of time only

The adjoint equation of M1 runs backwards in time and is nevertheless stable.

For the heat equation $u_t = u_{xx}$, the adjoint equation is $-\Psi_t = \Psi_{xx}$ with a condition at the *final* time. Substituting $s = T - t$ gives $\Psi_s = \Psi_{xx}$ with a condition at $s = 0$, which is an ordinary heat problem. The same equation with a condition at the initial time would be ill-posed.

So the sign of the equation and the end at which the data are given belong together. If an adjoint solver explodes, one of the two may have been confused.

## 4. Balance, spreading, travelling

**In short.** Most equations of physics do one of three things, or a mixture of them. They describe a balance, in which every point depends on the whole boundary. They describe spreading, in which differences disappear with time. Or they describe transport, in which a pattern moves with a finite speed and keeps its edges. The kind decides which data a problem needs and where. The names elliptic, parabolic, and hyperbolic belong to these kinds.

### One bump in three equations

Three equations differ only in a sign or in the order of one derivative. In the first two, $x$ is the position along a line and $t$ is the time. In the third, both directions are positions in a plate.

$$
u_t = u_{xx}, \qquad u_{tt} = u_{xx}, \qquad u_{yy} = -u_{xx} .
$$

Give all three the same bump. Figure 3 shows what becomes of it.

**Figure 3.** The same bump spreads, travels, or reaches into the plate, depending on the equation. Spreading: the bump at later times. Travelling: the bump at later times, starting at rest. Balance: the bump is the temperature along the edge of a large plate, and the curves are the temperatures at greater depths. *Try:* move the slider slowly from zero, and watch the point at the distance of 0.3. *Simplified:* an endless line and an endless half-plane, so nothing returns from a boundary. The scales of time and depth are not comparable between the three.

**Spreading.** The heat equation makes the bump lower and wider, and its sharp features disappear at once. The influence has no maximal speed. In a long rod, a hot point raises the temperature 5 cm away immediately, but by an absurdly small amount: after 0.8 seconds, the rise there is $7 \times 10^{-28}$ of that at the point, after 8 seconds 0.2%, and after 80 seconds 54%. Spreading has a direction in time. Forward, it forgets, and backward, it is ill-posed.

> **Calculation.** A hot point in a long rod, temperature 5 cm away divided by that at the point: After 0.8 s, t = 0.001: exp(−0.25 ÷ 0.004) = 7 × 10⁻²⁸; After 8 s, t = 0.01: exp(−0.25 ÷ 0.04) = 0.0019; After 80 s, t = 0.1: exp(−0.25 ÷ 0.4) = 0.54

**Travelling.** The wave equation splits the bump into two halves that move apart with a fixed speed and keep their form. At the distance $d$ nothing happens until the time at which the wave arrives. A sharp edge stays sharp. No information is lost, and the equation can be solved backwards as well as forwards.

**Balance.** The third equation has no time. The temperature at each point of the plate is a weighted mean of the temperatures on the whole edge. Every change at the edge changes every point inside. Fine patterns at the edge do not reach far: at a depth of one wavelength, a ripple has 0.2% of its height. Inside, the solution is smooth, even if the edge values are not.

> **Calculation.** A ripple at the edge of a plate, at a depth of one wavelength: exp(−2π) = 0.0019

**To remember.** Spreading forgets, travelling carries, and a balance connects every point with the whole boundary. Most questions about smoothness and errors can be answered by asking which of the three dominates. The data that are needed follow from the highest derivatives, even if their coefficient is small.

### What each kind needs

|                    | Balance                                                 | Spreading                                                             | Travelling                                                   |
|:-------------------|:--------------------------------------------------------|:----------------------------------------------------------------------|:-------------------------------------------------------------|
| Name of the type   | elliptic                                                | parabolic                                                             | hyperbolic                                                   |
| Examples           | steady temperature, pressure in an incompressible fluid | heating and cooling, diffusion of a drug                              | pulse in an artery, sound, a contrast agent in fast flow     |
| Data               | one condition at every point of the boundary            | values at the start, and one condition at every point of the boundary | values at the start, and conditions where information enters |
| A jump in the data | is smoothed inside                                      | disappears after the start                                            | travels on                                                   |
| A local error      | is felt everywhere, and fades with the distance         | fades with time, except for its mean if all ends are insulated        | is carried along                                             |

Three kinds of equations with two derivatives in space, or one for pure transport. If a balance has only fluxes as conditions, the level stays open (Section 2). Equations with four derivatives need two conditions at every point. The last two rows describe linear equations without sources that amplify.

The table also explains some practical observations. A network for a balance needs data on its whole boundary, and a wrong value anywhere changes the whole solution. A network for a spreading problem should respect the order of time, and **pn3** describes training methods that do so. In a travelling problem an error near the start ends up at another place later, and a loss that is averaged over space and time does not show where it came from.

Giving a balance equation the data of a travelling one leads to an ill-posed problem. If the third equation is used like an equation in time, with the value and the slope given at $y = 0$, a wave with ten half-waves grows by a factor of $4 \times 10^{13}$ within one unit. This is the problem of the wall that is accessible from one side.

> **Calculation.** Balance equation used like an equation in time: A wave with k half-waves grows like exp(kπt); k = 10 after t = 1: exp(31.4) = 4.4 × 10¹³

### Mixtures, and the size of the terms

Real problems combine the kinds. The concentration of a contrast agent is carried by the blood and diffuses a little,

$$
u_t + c\,u_x = \varepsilon\,u_{xx} .
$$

Formally this equation is parabolic, for every positive diffusion $\varepsilon$, however small. If $\varepsilon$ is small, it looks like pure transport almost everywhere, as long as the time is not too long. Diffusion is visible in thin layers, at sharp edges of the concentration, at walls, and at an outlet where the value is prescribed. At such an outlet the thickness is about $\varepsilon/c$. At an edge that moves along it is larger, and grows like $\sqrt{\varepsilon t}$. The type says what is possible in principle and which data are needed. The size of the terms says what is seen. Both are needed to judge a problem. A network that is accurate for $\varepsilon = 0.1$ has shown little for $\varepsilon = 0.0001$.

The equations of blood flow contain all three: the velocity is transported and spreads by friction, and the pressure balances at every instant the whole vessel. The lecture **cm3** reduces them to the travelling part, and **cm1** compares the sizes of the terms.

**To remember.** The type of an equation follows from its highest derivatives, and the behaviour that is seen also depends on the size of the coefficients.

#### Research: the formal classification (research level)

For an equation of second order in two variables,

$$
a\,u_{xx} + 2b\,u_{xy} + c\,u_{yy} + \text{lower derivatives} = 0 ,
$$

the sign of $b^2 - ac$ decides. If it is negative, the equation is elliptic. If it is zero, it is parabolic, and if it is positive, hyperbolic. For the three examples, with $t$ or $y$ as the second variable, $b^2 - ac$ is 0 for $u_{xx} - u_t$, $+1$ for $u_{xx} - u_{tt}$, and $-1$ for $u_{xx} + u_{yy}$. The names were taken from the curves $ax^2 + 2bxy + cy^2 = 1$, which are ellipses or hyperbolas according to the same sign.

Why this sign: directions in which the data do not determine the solution

Suppose that $u$ and its first derivatives are known along a line in the plane. Can all second derivatives there be calculated from the equation?

Choose new coordinates, $\xi$ along the line and $\eta$ across it, where $\eta = \alpha x + \beta y$. All derivatives along the line follow from the data. The only unknown is $u_{\eta\eta}$, and in the equation it has the factor

$$
a\,\alpha^2 + 2b\,\alpha\beta + c\,\beta^2 .
$$

If this factor is not zero, the equation gives $u_{\eta\eta}$. If it is zero, the equation says nothing about it: two solutions may agree along the line with all their first derivatives and differ beyond it. Such lines are called characteristic. The quadratic equation for the ratio $\alpha/\beta$ has two real solutions if $b^2 - ac > 0$, one if it is zero, and none if it is negative.

For $u_{xx} - u_{tt} = 0$ the two directions are $x + t$ and $x - t$, the paths of the two waves. For the heat equation the only characteristic lines are those with constant $t$: on such a line $u$ and $u_t$ cannot be prescribed independently, since $u_t = u_{xx}$. For Laplace’s equation no direction is free, which is another form of the statement that its solutions are smooth.

More variables, systems, and the limits of the scheme

With more variables, $\sum a_{ij}\,\partial_i\partial_j u$ has a symmetric matrix $(a_{ij})$, and its eigenvalues decide. All of one sign means elliptic. One zero and the others of one sign, with a first derivative in the missing direction, means parabolic. One of the other sign means hyperbolic. Other combinations exist, and few problems of physics have them.

*Lower derivatives.* They do not change the type, but they may change the behaviour completely. The equation $u_{xx} = 0$ in the plane, without any derivative in $y$, has $b^2 - ac = 0$ like the heat equation $u_{xx} = u_y$. It is not an evolution at all, but a separate balance for each $y$. The sign alone does not distinguish the two.

*First-order systems.* For $u_t + A\,u_x = 0$ with several unknowns, the matrix $A$ decides. If it has only real eigenvalues and a complete set of eigenvectors, the system is hyperbolic, and its eigenvalues are the speeds of its waves (Section 5). If it has complex eigenvalues, waves of the wave number $k$ grow like $\exp(\gamma_0|k|t)$ with some positive number $\gamma_0$, and the problem with starting values is ill-posed.

*Variable coefficients.* The type may change from place to place. In the flow round a wing it is elliptic where the flow is slower than sound and hyperbolic where it is faster.

*Nonlinear equations.* The type is that of the linearised equation and may depend on the solution.

Some equations belong to none of the three types, for instance the Schrödinger equation and the Korteweg–de Vries equation, whose waves of different length have different speeds. They are called dispersive.

## 5. Where information enters

**In short.** In pure transport, each value travels along a path, called a characteristic. Every path that enters the region, at the start or through the boundary, needs exactly one value at the place where it enters. If these values are known, data at a place where paths leave are superfluous or contradictory. If they replace the values at the inflow, nothing is known about what has not yet arrived. If a loss contains data at the wrong end, a network fills the part without information with something, and the loss can still be small.

### A pipe with warm water

Water flows through a pipe of 10 m length with the velocity $c = 1$ m/s. Diffusion and losses of heat are neglected. A change of the temperature $u$ is then only carried along,

$$
u_t + c\,u_x = 0 .
$$

Move with the water, so that the position is $x = x_0 + c\,t$. The temperature that is seen on this path changes at the rate $u_t + c\,u_x$, which is zero. The temperature is therefore constant along each such path, and the whole solution is

$$
u(x,t) = u_0(x - c\,t) ,
$$

with the starting temperature $u_0$. The paths are the characteristics of the equation. In a diagram with position and time they are straight lines.

To find the temperature at a place and a time, follow the path backwards until it meets a place where the temperature is known. If the water was already in the pipe at the start, this is the starting temperature. Otherwise the water has entered through the inlet, and the temperature at the inlet $x/c$ seconds earlier is the answer. So the problem needs the temperature in the pipe at the start and the temperature at the inlet at all times. At the outlet nothing is needed. What leaves the pipe there has no influence on what is inside. Figure 4 shows the paths for both places of the data.

**Figure 4.** Data at the start and at the inlet determine the whole pipe, and data at the outlet leave a region open. Position runs to the right and time upwards. The shaded bands are pulses of warm water. The dashed line is the path through the chosen point, and the open dot shows where its value comes from. The hatched part is not determined. *Try:* choose the data at the outlet and move the point to a late time near the inlet. Its path ends at the upper edge, where nothing was prescribed. *Simplified:* constant velocity and no diffusion.

### Data at the wrong end

Suppose that the temperature is measured at the outlet and not at the inlet, for 20 seconds. The values travel backwards along the paths to the inlet, so the measurement shows what entered between 0 and 10 seconds. What entered later has not yet arrived. About this water the data say nothing, and the problem has infinitely many solutions.

We trained ten networks on each of the two problems. Two warm pulses with a height of 1 enter the pipe, the first between 2 and 8 seconds and the second between 12 and 18 seconds. With data at the inlet, all ten networks reproduce both pulses, with a typical error of 0.007. With data at the outlet, the residual is as small as before. The first pulse is correct, and the second is missing in all ten networks. In the region without information the error is 0.39 to 0.49, about as large as the pulse itself, whose root mean square there is 0.47.

> **Calculation.** The pipe in scaled units: Length 10 m, velocity 1 m/s: the water needs 10 s, which is the unit of time; Pulses enter between 2 and 8 s and between 12 and 18 s; At the outlet they arrive 10 s later: between 12 and 18 s, and between 22 and 28 s

The networks did not invent a wild solution. They continued the quiet state with small deviations: after the first 11 seconds, their values at the inlet lie between −0.17 and 0.20, whereas the second pulse reaches 1. The quiet state satisfies the equation and all data. This case is dangerous, because nothing in the picture of a single network looks wrong. A comparison of several networks gives a warning: where data exist, their values at the inlet differ by less than 0.02, and in the region without information by up to 0.37.

What happens with data at both ends depends on the data. If the outlet values are measured and exact, they agree with the solution and do no harm. If they are assumed, for instance “the temperature at the outlet stays constant”, they contradict the arriving pulses, and the loss remains positive.

**To remember.** In a transport problem, prescribe values where paths enter the region, at the start and at the inflow. Check for each part of the region whether a path connects it with data.

### Counting the conditions

The rule extends to flow in two and three dimensions. At each point of the boundary, compare the direction of the flow with the direction that points outwards. Where the flow points inwards, one value is needed. Clason calls this part the inflow boundary [Clason 2017, Section 21 Weak formulation of advection-reaction equations] and prescribes values only there. Where it points outwards, at the outflow boundary, or along the boundary, none is needed. At the wall of a vessel the velocity is zero, so pure transport needs no condition there.

Three consequences matter in simulations of blood flow.

- **The inflow may change place.** During a part of the heartbeat, blood can flow backwards through an outlet. The outlet then becomes an inflow, and the concentration, or the velocity, of the returning blood has to be known. Nolte and Bertoglio mention additional terms at such boundaries that keep the problem well posed, at the cost of disturbing the prescribed value [Nolte and Bertoglio 2022, Full‐dimensional description].
- **Diffusion adds conditions.** As soon as a little diffusion is included, the equation is parabolic and needs one condition everywhere on the boundary, also at the outlet and at the walls. If a value is prescribed at the outlet that does not fit what arrives, a thin layer forms in which the solution changes rapidly. A zero slope is often chosen there, because it disturbs the flow least.
- **Regions without connected paths stay unknown.** In a zone where the blood circulates, the paths are closed curves that meet no boundary. Without diffusion, the concentration there is determined by the start alone, and in a steady problem by nothing at all.

The last point also concerns the opposite task, in which the velocity is sought from a transported dye. Raissi et al. discuss it for their network, which calculates velocity and pressure from the concentration. They state that there is normally no guarantee of a unique solution without boundary conditions [Raissi et al. 2018, Section 2 Problem Setup and Solution Methodology], and choose regions in which the concentration varies enough.

### A well-posed problem can still fail in training

The pipe with data at the inlet is well posed in the strict sense. If a residual $\mathcal R$ remains, the error is carried along with the water and is not amplified. For a pipe with correct data at the start and at the inlet,

$$
\|e(t)\| \;\le\; \int_0^t \|\mathcal R(s)\|\,ds .
$$

Nothing damps the error either, so old errors leave only through the outlet.

Yet networks have failed on exactly this equation. Krishnapriyan et al. trained them with data at the start and periodic ends [Krishnapriyan et al. 2021, Section 3 Possible failure modes for physics-informed neural networks, ‘Experiment setup’], where everything that leaves on the right returns on the left. For high velocities the relative error reached almost 100% [Krishnapriyan et al. 2021, Section 3.1 Learning convection, ‘Observations’]. The same network, trained with a gradually increasing velocity [Krishnapriyan et al. 2021, Section 5.1 Curriculum PINN Regularization], was far more accurate: for one velocity the error fell from 90% to 2.0% [Krishnapriyan et al. 2021, Table 1]. So the problem had a stable solution, and the network could represent it. The training did not find it. Being well posed is necessary for a reliable answer, and it is not sufficient.

**To remember.** A good theory of the problem does not guarantee a successful training. If a network fails, ask first whether the problem has one stable solution, and only then look for faults in the training.

#### Research: systems and proofs (research level)

Several unknowns: one condition for each entering path

For a system $u_t + A\,u_x = 0$ with a constant matrix, each eigenvalue of $A$ is the speed of one family of paths.

Let $\ell_i$ be a left eigenvector, $\ell_i A = c_i\,\ell_i$. Multiplying the system by it gives for $w_i = \ell_i u$ the single equation $\partial_t w_i + c_i\,\partial_x w_i = 0$. If there are as many independent left eigenvectors as unknowns, the system falls apart into transport equations. At the left end, the families with $c_i > 0$ enter, and each needs one value. At the right end, those with $c_i < 0$ do. The number of conditions at an end is the number of entering families, and they must determine the entering $w_i$. Prescribing a quantity that leaves does not count.

If eigenvectors are missing, stability is lost. For the matrix with the rows $(0, 1)$ and $(0, 0)$, the second unknown stays constant in time, and the first grows by $-t$ times its slope. Waves of the height 1 with the wave number $k$ cause a change of the height $k\,t$, without limit for fine waves. Such systems are called weakly hyperbolic, and the problem with starting values is not stable in the same measure.

In a real artery the speeds depend on the solution, but the count is the same. The lecture **cm3** uses it: one condition at each end of a vessel, as long as the blood is slower than the pulse wave.

The bound for the error, and its limit in a closed region

Multiply $e_t + c\,e_x = \mathcal R$ by $e$ and integrate over the pipe:

$$
\frac12\,\frac{d}{dt}\|e\|^2 + \frac c2\big(e(1)^2 - e(0)^2\big) = \int \mathcal R\,e\,dx \le \|\mathcal R\|\,\|e\| .
$$

With $e(0) = 0$ at the inlet, the boundary term is not negative and can be dropped. Dividing by $\|e\|$ gives $\frac{d}{dt}\|e\| \le \|\mathcal R\|$, and integration gives the bound. A wrong value at the inlet enters through the boundary term. An error at the outlet has no influence, except that it lowers $\|e\|$.

With a velocity $\beta$ that changes in space and a loss of strength $\mu$, as in $\beta\cdot\nabla u + \mu u = f$, the same step gives a constant for the steady problem if

$$
\mu - \tfrac12 \nabla\cdot\beta \;\ge\; \mu_0 > 0 .
$$

For an incompressible fluid the divergence is zero, and only the loss $\mu$ remains. Without it, the steady problem is controlled only if every path leaves the region after a limited time. The right space for this problem contains the functions whose derivative *along the flow* is finite, and nothing is demanded across it. Section 10 returns to it.

## 6. Waves

**In short.** A wave equation carries information in two directions at once. It needs two pieces of information at the start, the displacement and the velocity, and one condition at each end, for the wave that enters there. A second picture at a later time does not replace the starting velocity. At certain times some waves are invisible in it, so that many solutions remain, and at other times some waves are determined only with large errors. Between held or free ends a wave does not lose energy, so errors do not fade.

### Two travelling parts

The wave equation describes a stretched string, sound in a tube, and with small changes the pulse in an artery:

$$
u_{tt} = c^2\,u_{xx} .
$$

Every solution is a sum of two parts that keep their form,

$$
u(x,t) = F(x - c\,t) + G(x + c\,t) ,
$$

one travelling to the right and one to the left, with the speed $c$. To know both functions, two pieces of information are needed at the start. The displacement gives $F + G$. The velocity gives the difference of their slopes. If a string is pulled into the shape of a bump and released at rest, both parts are equal, and the bump splits into two halves.

At the left end, the part $G$ leaves and the part $F$ enters. One condition is needed there, and it describes what happens to the arriving wave. At the right end the roles are exchanged. Figure 5 compares three conditions.

**Figure 5.** A bump splits in two, and the condition at the end decides what returns. The bump starts at rest. *Try:* move the time slider until the halves have met the ends. With a held end the wave returns upside down, with a free end it returns upright, and with an end that lets it pass nothing returns. *Simplified:* no friction, and the same condition at both ends.

A *held end* keeps the value at zero, and the wave returns with the opposite sign. A *free end* keeps the slope at zero, and the wave returns with the same sign. An *open end* demands that nothing enters, $u_t + c\,u_x = 0$ at the right end, which the part $F$ satisfies by itself. Simulations of a piece of a long vessel need such an end, because otherwise artificial echoes return from the place at which the calculation was cut off. At the branching of an artery a part of the wave returns, and **cm3** calculates how much.

**To remember.** A wave problem needs two functions at the start and one condition at each end. The condition at an end says how much of the arriving wave comes back.

### Two pictures do not replace picture and velocity

The velocity at the start is often unknown. One might think that a second picture at a later time replaces it. Let a string be held at $x = 0$ and $x = 1$, with $c = 1$, and let it be photographed at $t = 0$ and $t = 1$. Consider

$$
u(x,t) = \sin(\pi x)\,\sin(\pi t) .
$$

It satisfies the equation and the conditions at the ends, and it is zero in both pictures. In between it swings out and returns. It can be added to any solution with any height, and neither picture changes. The same is true for every wave with $k$ half-waves. A network that is trained on the equation, the ends, and the two pictures reaches a loss of zero with any of these solutions.

For almost any other time the second picture does determine the solution, but not reliably. Waves for which $\sin(k\pi t)$ is small are then amplified by its inverse, and among infinitely many $k$ there are always some for which it is as small as desired. A second picture *shortly* after the first is a measurement of the velocity, with an error that grows as the time between the pictures shrinks.

### Errors in waves

The total energy of a string with held or free ends, the mean of $\tfrac12 u_t^2 + \tfrac12 c^2 u_x^2$, does not change with time. For the error this means: the energy of an error that was made once stays, and is reflected from end to end. If both ends are free, the error itself can grow. A starting velocity that is wrong by the same small amount everywhere moves the whole string away, in proportion to the time. A residual adds energy. Let $E$ be the size of the error in velocity and slope together. It grows at most in proportion to the time,

$$
E(t) \;\le\; E(0) + \int_0^t \|\mathcal R(s)\|\,ds, \qquad E = \sqrt{\|e_t\|^2 + c^2\|e_x\|^2} ,
$$

for correct conditions at the ends. This lies between the two cases of **M1**. The plain rod forgets its errors, a self-heating rod above its critical value multiplies them, and a wave keeps their energy. The bound is reached, up to a factor, if the residual swings with one of the string’s own frequencies. Then its contributions add up, and the error grows in proportion to the time. Section 9 treats this resonance.

Mishra and Molinaro state for the wave equation the condition that is used here: the problem is well posed only if the starting values are known [Mishra and Molinaro 2020b, Section 5.1 The underlying inverse problem], both displacement and velocity, and they study what can be recovered from measurements in a part of the region over some time. Since a wave carries its information along, such a recovery is possible if the time of observation is long enough for every wave to pass the observed part.

**To remember.** Between held or free ends, a wave equation keeps the energy of an error that was made once. It transports the error, and after a long time the error may be found far from the place where it was made. A residual that remains adds new errors at every instant.

#### Research: the two parts as separate unknowns (research level)

Invariants of the wave equation, and a condition that does not count

The combinations $w_+ = u_t + c\,u_x$ and $w_- = u_t - c\,u_x$ separate the two directions.

Differentiation gives $\partial_t w_+ - c\,\partial_x w_+ = u_{tt} - c^2u_{xx} = 0$. So $w_+$ is constant along $x + ct$ and travels to the left, and $w_-$ travels to the right. They are called Riemann invariants. At the right end $w_-$ arrives and $w_+$ enters, so a condition there must determine $w_+$. A held end, $u_t = 0$, gives $w_+ = -w_-$. A free end, $u_x = 0$, gives $w_+ = w_-$. An open end is $w_+ = 0$.

Prescribing $w_- = 0$ at the right end would be one condition as well, but it concerns what arrives. It contradicts every wave that comes from the inside, and at the same time it leaves $w_+$ open.

If the right end has no condition at all, and the left end is held, all functions $u = G(t + x) - G(t - x)$ with $c = 1$ satisfy the equation and the condition at the left end. If $G$ is zero up to the value 1, they are also zero at the start with zero velocity. They describe waves that enter through the right end after the start. So a loss without a condition at one end has infinitely many minima with the value zero.

For blood in an elastic artery, the two invariants contain the velocity and the speed of the pulse wave, and they are constant only approximately. **cm3** gives their form.

Proof of the bound for the error

Multiply $e_{tt} - c^2e_{xx} = \mathcal R$ by $e_t$ and integrate over the string:

$$
\frac12\,\frac{d}{dt}\Big(\|e_t\|^2 + c^2\|e_x\|^2\Big) - c^2\big[e_x\,e_t\big]_0^1 = \int \mathcal R\,e_t\,dx .
$$

At a held end $e_t = 0$, and at a free end $e_x = 0$, so the bracket vanishes. The right side is at most $\|\mathcal R\|\,E$. This gives $E\,E' \le \|\mathcal R\|\,E$, and after division by $E$ and integration the bound follows. At an open end the bracket has the sign that removes energy, and the bound remains true.

The bound controls the slope and the velocity of the error. If one end is held, the error itself is at most $2/\pi$ times the size of its slope, by Section 9.

## 7. Conservation laws and jumps

**In short.** A conservation law counts: what a stretch gains is what flows in minus what flows out. If the flow is a curved function of the density, as on a road, different densities have different speeds, and a profile may become steeper until it breaks into a jump, although everything was smooth at the start. At the jump the derivatives no longer exist. The count is still valid, and it gives the speed of the jump.

### Counting cars

Let $n(x,t)$ be the density of the cars on a road, in cars per km, and let $q$ be the flow, in cars per hour. On a stretch without entrances, the number of cars changes only because cars cross its two ends,

$$
\frac{d}{dt}\int_a^b n\,dx = q(a,t) - q(b,t) .
$$

This is a conservation law in its integral form. Bressan states it in words for any conserved quantity: the amount in an interval can change only through the flow across its ends [Bressan 2009, Section 1.1 The scalar conservation law], and he uses cars on a road as his first example [Bressan 2009, Section 1.1 The scalar conservation law]. If all functions are smooth, the law holds for every short stretch, and it becomes

$$
n_t + q_x = 0 .
$$

The same law holds for blood in a vessel, with the cross-section as the density, and for mass, charge, and energy.

The flow has to be connected with the density. Our road uses the simplest rule: the more cars, the slower they are, from 100 km/h on an empty road to standstill at 150 cars per km,

$$
v = 100\Big(1 - \frac{n}{150}\Big)\ \text{km/h}, \qquad q = n\,v .
$$

At 30 cars per km the cars drive at 80 km/h, and 2,400 pass per hour. At 75 cars per km the flow has its maximum of 3,750 per hour. At 150 it is zero. Real roads follow such a rule only roughly.

> **Calculation.** The flow at three densities: 30 cars per km: 80 km/h, 30 × 80 = 2,400 cars per hour; 75 cars per km: 50 km/h, 75 × 50 = 3,750 cars per hour; 150 cars per km: 0 km/h, 150 × 0 = 0 cars per hour

### Each density has its own speed

With a flow that depends on the density, $q_x = q'(n)\,n_x$, and the law reads

$$
n_t + q'(n)\,n_x = 0, \qquad q'(n) = 100 - \tfrac43\,n .
$$

This is the transport equation of Section 5, but the speed depends on the solution, because the flow is a curved function of the density. A value $n$ travels along a straight path with the speed $q'(n)$. This is not the speed of the cars. A pattern of 30 cars per km travels at 60 km/h, while its cars drive at 80 and pass through it. At 75 cars per km the pattern stands still. In denser traffic it moves backwards, up to 100 km/h in a standing queue. This is the wave that runs backwards through a queue when the first cars start.

> **Calculation.** The speed of a small change, 100 − 4n/3 km/h: n = 30: 60; n = 75: 0; n = 90: −20; n = 150: −100

If the density increases in the driving direction, the rear part of the profile is faster than the front part. The rear catches up, and the profile becomes steeper. Let the density increase evenly from 30 to 90 cars per km within 1 km. The rear point travels forward at 60 km/h, and the front point backwards at 20. They meet after 45 seconds. At this moment the profile is vertical. If one followed the paths further, the road would have several densities at the same place. Figure 6 shows this for a smooth profile.

> **Calculation.** From 30 to 90 cars per km within 1 km: The rear moves with +60, the front with −20 km/h; They meet after 1 km ÷ 80 km/h = 1/80 h = 45 s; Place: 60 × 1/80 = 0.75 km from the rear point

**Figure 6.** Each density travels with its own speed, so a smooth increase becomes a jump. Top: the density along the road. Bottom: the paths of some values in space and time. The thick line is the jump, which absorbs the paths from both sides. *Try:* move the time forward until the first paths meet. Then reverse the profile, so that the density decreases, and the paths spread. *Simplified:* one flow rule for all drivers, and an endless road.

Bressan describes this as a basic property of nonlinear conservation laws: even for smooth starting values, the solution may develop jumps after a finite time [Bressan 2009, Section 1.5 Loss of regularity]. In the linear pipe of Section 5 this cannot happen. There all values have the same speed, and a jump is present later only if it was present at the start or in the values at the inlet.

**To remember.** If the speed depends on the value, a smooth start does not guarantee a smooth solution. A jump forms where faster values follow slower ones.

### The speed of the jump

When the profile breaks, the equation with derivatives loses its meaning at one point. The count of the cars does not. Let the density be $n_L$ on the left of the jump and $n_R$ on the right, and let the jump move with the speed $s$. In one hour it covers $s$ km, and on this stretch the density changes from $n_R$ to $n_L$. The change in the number of cars, $s\,(n_L - n_R)$, must equal the inflow minus the outflow, $q_L - q_R$. This gives

$$
s = \frac{q_R - q_L}{n_R - n_L} .
$$

The formula is called the Rankine–Hugoniot condition. The speed of a jump is the jump of the flow divided by the jump of the density.

**The end of the queue.** Cars arrive with 30 per km and 80 km/h, and stop at the end of a queue with 150 per km. The flow is 2,400 cars per hour before the jump and zero behind it. The end of the queue moves backwards at 20 km/h, which is 1 km in three minutes. The cars drive forward, and the jump moves backwards.

> **Calculation.** The end of the queue: Arriving 2,400, leaving 0 cars per hour, densities 30 and 150 cars per km; (0 − 2,400) ÷ (150 − 30) = −20 km/h; After 3 minutes: 20 × 0.05 h = 1 km

A function that satisfies the count on every stretch and during every interval of time is called a weak solution. Smooth solutions are weak solutions, and jumps are allowed if they move with the right speed. The name comes from the weak form, in which an equation is multiplied by smooth weights, the test functions, and integrated. **M1** explains it for the rod. Here the integral runs over space and time together, all derivatives are moved to the test function, and the solution itself may jump.

**To remember.** At the jump of a conserved quantity, the equation with derivatives has no meaning, and the balance over a stretch is still valid. It gives the speed of the jump as the jump of the flow divided by the jump of the density.

#### Research: breaking time, and Burgers’ equation (research level)

The best known equation of this kind is Burgers’ equation, $u_t + \big(\tfrac12u^2\big)_x = 0$, in which each value $u$ travels with the speed $u$. Its jumps move with the mean of the two values, $s = (u_L + u_R)/2$. The road is the same equation in other variables. The speed of the pattern, $q'(n)$, satisfies Burgers’ equation, and indeed the queue moves with the mean of 60 and −100 km/h, which is −20.

The time at which a profile breaks

The first jump forms at the breaking time $1/m$, where $m$ is the steepest decrease of the speed along the road at the start.

In Burgers’ equation, a value $u_0(\xi)$ that starts at $\xi$ is found at $x = \xi + t\,u_0(\xi)$. The slope follows from the chain rule:

$$
u_x = \frac{u_0'(\xi)}{1 + t\,u_0'(\xi)} .
$$

Where $u_0'$ is negative, the denominator reaches zero at $t = -1/u_0'(\xi)$. The earliest such time is $-1/\min u_0'$. In Bressan’s example, $u_0 = 1/(1 + x^2)$, it is $8/\sqrt{27}$ [Bressan 2009, Section 1.5 Loss of regularity], or 1.54. For the road, replace $u$ by $q'(n)$.

> **Calculation.** Start 1/(1 + x²) in Burgers’ equation: Steepest descent: −2x/(1 + x²)² at x = 1/√3 is −√27/8 = −0.65; Breaking time: 8 ÷ √27 = 1.54

Before this time the solution is smooth and unique, and the equation with derivatives is a valid description. So the loss of a network has no special difficulty well before the jump. Shortly before it, the slopes are already large: at 99% of the breaking time, the steepest one is 100 times as steep as at the start.

The common test for networks, and how thin its layer is

Many papers test networks on Burgers’ equation with a little diffusion, $u_t + u\,u_x = \nu\,u_{xx}$, and this problem has no jump.

Raissi et al. used the diffusion 0.01/π and the start −sin(πx) [Raissi et al. 2017a, Section 2.1 Example (Burgers’ Equation)] on the interval from −1 to 1, for times up to 1. Without diffusion a jump would form in the middle at $t = 1/\pi = 0.32$. With diffusion the solution stays smooth. A standing layer between the values $+a$ and $-a$ has the form $-a\tanh\big(a\,x/(2\nu)\big)$. At the end, $a = 0.74$, and the layer, measured from 80% of the value on one side to 80% on the other, is about 1% of the interval wide.

> **Calculation.** The layer in the common test with Burgers’ equation: Steepest slope at the start −π, so without diffusion the jump forms at t = 1/π = 0.32; At t = 1 the values are ±0.74 on both sides; Layer from +80% to −80% of them: 4 × 0.00318 × 1.10 ÷ 0.74 = 0.019, or 1% of the interval of length 2

A point set that places many points there, or moves points to large residuals, can resolve this layer. The theorems on the error of a network apply, since the solution is smooth. But their constants contain the steepest slope and grow without limit as the diffusion approaches zero. De Ryck and Mishra conclude that this estimate shows a limitation of these networks for solutions with jumps [De Ryck and Mishra 2024, Section 5.1 Stability for forward problems].

From the count to the weak form

The balance over all stretches and times is equivalent to an integral with test functions.

Let $v(x,t)$ be a smooth function that is zero outside a bounded part of the road and at late times. Multiply the law by $v$, integrate over space and time, and move both derivatives:

$$
\int_0^\infty\!\!\int \big(n\,v_t + q(n)\,v_x\big)\,dx\,dt + \int n_0(x)\,v(x,0)\,dx = 0 .
$$

A bounded function $n$ that satisfies this for every $v$ is a weak solution with the start $n_0$. No derivative of $n$ appears.

Let $n$ be smooth on both sides of a path $x = \sigma(t)$ with a jump on it. Integrating by parts on each side leaves only terms on the path, $\int \big(\sigma'(t)\,(n_R - n_L) - (q_R - q_L)\big)\,v\,dt = 0$. Since $v$ is arbitrary, the bracket must be zero, which is the condition for the speed.

The weak form also depends on which quantity is conserved. Multiplying Burgers’ equation by $2u$ gives $(u^2)_t + (\tfrac23u^3)_x = 0$. For smooth solutions this is the same equation, but its jumps have another speed, $\tfrac23(u_L^3 - u_R^3)/(u_L^2 - u_R^2)$. For a jump from 1 to 0 this is $2/3$ instead of $1/2$. Which one is right is decided by physics: the quantity that is really conserved has to stand under the time derivative.

## 8. Several weak solutions

**In short.** Admitting jumps in a nonlinear law brings too many solutions. When a traffic light turns green, the count of the cars allows that the queue dissolves, and it also allows that all cars stay where they are. A further condition selects the right solution: paths may run into a jump, and never out of it. The usual loss of a network has two faults here. At the jump of such a law it is infinite, and it grows as the network comes closer to the solution. A loss in the weak form avoids this, and it accepts wrong solutions unless the further condition is added.

### The green light

Cars stand in front of a red light at the position 0, with 150 per km. Beyond it the road is empty. At the time 0 the light turns green. The conservation law allows more than one development.

**The cars stay.** The density remains 150 on the left and 0 on the right. The flow is zero on both sides, since on the left nobody moves and on the right there is nobody. The speed of the jump is zero divided by 150, which is zero. The jump stands still with the right speed, so this is a weak solution.

**The queue dissolves.** The first car drives off at 100 km/h, and the others follow with growing distances. The density falls evenly between the last standing car and the first car,

$$
n(x,t) = 75\Big(1 - \frac{x}{100\,t}\Big) \quad\text{for } -100\,t < x < 100\,t ,
$$

with $x$ in km and $t$ in hours. This is called a rarefaction wave, or fan. At the light the density is 75 cars per km, the value with the largest flow. In the first 36 seconds, 37.5 cars pass.

> **Calculation.** Cars that pass the light: Density at the light 75 cars per km, flow 3,750 cars per hour; 36 s: 3,750 ÷ 100 = 37.5 cars

**Something in between.** The density jumps from 150 to 75 and from there to 0. The rear jump moves backwards at 50 km/h, and the front jump forwards at 50. Both have the right speed, so this is a weak solution too. Instead of 75, any other value between 0 and 150 can be chosen. There are infinitely many weak solutions, all with the same start. Figure 7 shows three of them. Bressan notes that in some problems of this kind infinitely many weak solutions [Bressan 2009, Section 2.3 Admissibility conditions] exist.

> **Calculation.** Two jumps with 75 cars per km between them: Rear: (3,750 − 0) ÷ (75 − 150) = −50 km/h; Front: (0 − 3,750) ÷ (0 − 75) = +50 km/h

**Figure 7.** Three solutions of the same law with the same start, and only one is stable. Top: the density 36 seconds after the light turned green, or at the chosen time. Bottom: the paths of the values. *Try:* switch between the three solutions. In the first two, paths begin at a jump, although nothing was prescribed there. In the third, all paths begin at the start. *Simplified:* the same flow rule for all cars, and no reaction time.

### The further condition

In the queue of Section 7, the paths run into the jump from both sides. Their information ends there. At the green light, the two solutions with jumps have paths that begin *at* the jump. They carry values that come from nowhere: neither the start nor a boundary determines them. This suggests a rule. For a flow that is curved in one direction only, as on our road, a jump is admissible if the paths run into it from both sides. Bressan states this condition, which is named after Peter Lax [Bressan 2009, III - Stability conditions], and shows others that lead to the same choice in simple cases. For the road it means that the density may jump upwards in the driving direction, as at the end of a queue, and not downwards.

Two other arguments, a small diffusion and the stability against small changes of the start, select the same solution. The box explains them. A weak solution that fulfils the condition is called the entropy solution. The name comes from gas dynamics, where the condition says that entropy increases in a gas that passes through a shock.

Two further arguments for the same choice

*A small diffusion.* Real drivers look ahead and react to changes of the density. In the equation this acts like a small diffusion, $n_t + q_x = \varepsilon\,n_{xx}$, and for a positive $\varepsilon$ the solution is smooth and unique. Now let $\varepsilon$ become smaller and smaller. At the end of the queue, the smooth transition becomes narrower and approaches the jump. At the green light, the solutions approach the fan. The other weak solutions are not reached. This limit is called vanishing viscosity, after the friction of a fluid that plays this part in a gas.

*Stability.* Replace the sudden change at the light by a smooth one, however steep. Then the solution is smooth and unique, and it is close to the fan. The cars that stay are a solution only for the exact jump, and the smallest change of the start destroys it. So the condition also restores the third requirement of Section 1.

**To remember.** A weak solution is not necessarily the right one. In the right one, no path begins at a jump after the start.

### The loss at a jump

Return to the queue, whose exact solution is a jump from 30 to 150 cars per km that moves backwards at 20 km/h. A network is a smooth function. It can come close to the jump with a steep transition of a width $w$,

$$
n_w(x,t) = 90 + 60\,\tanh\!\Big(\frac{x + 20\,t}{2w}\Big) .
$$

The smaller $w$ is, the better the approximation. The distance between the two curves, added up along the road, gives the misplaced cars: $240\ln 2\;w$, or about $166\,w$, with $w$ in km. The residual is almost zero far from the transition. Inside it, the numbers are easy to compare. With a width of 100 m the residual reaches about 9,200 cars per km and hour. With a width of 10 m it is ten times as high, about 92,000, on a stretch that is ten times as short. The square is 100 times as large on a tenth of the length, so its sum along the road is ten times as large. In general the sum of the squares grows like $1/w$, as Figure 8 shows.

**Figure 8.** As a smoothed jump approaches the true one, its error falls, and its squared residual grows. Left: the smoothed end of the queue and the exact jump. Right: the number of misplaced cars, the root mean square of the residual, and the mean of its absolute value, relative to their values at a width of 100 m. *Try:* make the transition narrower. *Simplified:* one fixed form of the transition, which moves with the exact speed.

| Width $w$ | Misplaced cars | Residual, root mean square | Residual, mean absolute value |
|:---------------|:---------------|:---------------------------|:------------------------------|
| 100 m          | 17             | 3,919                      | 2,400                         |
| 10 m           | 1.7            | 12,394                     | 2,400                         |
| 1 m            | 0.17           | 39,192                     | 2,400                         |

A smoothed jump on 2 km of road. The residual is given in cars per km and hour. [Calculation: A smoothed jump of the width w on 2 km of road: w = 100 m: 17 cars misplaced, root mean square of the residual 3,919 cars per km and hour; w = 10 m: 1.7 cars misplaced, root mean square of the residual 12,394 cars per km and hour; w = 1 m: 0.17 cars misplaced, root mean square of the residual 39,192 cars per km and hour; Mean of the absolute residual: 4,800 ÷ 2 = 2,400 in all three cases]

The usual loss is the mean square. With each step towards the solution it becomes larger, and at the solution it is infinite. A training that lowers this loss is therefore rewarded for a smoother and wrong answer. The fault lies in the measure, and no choice of weights or optimiser removes it. Points that are too sparse only hide it, because a narrow transition can lie between them. De Ryck et al. write about such solutions that the residual at points grows without limit for smooth approximations, so that minimising it is futile [De Ryck et al. 2022b, 1. Introduction].

The mean absolute value does not grow. It does not fall either. Every transition that rises steadily and moves with the exact speed has the same value, whether it is narrow or wide. So this measure does not punish the approach to the solution, and it does not reward it.

**To remember.** At a jump of a nonlinear law, the mean square of the residual grows without limit as a network approaches the solution.

**Where the argument does not hold.** It concerns the exact jump of a nonlinear law. A jump that is only carried along, as by the water in the pipe of Section 5, costs nothing: a smoothed jump that moves with the water has the residual zero for every width. With a given physical diffusion, the transition has a fixed width, and the loss can fall to zero. Then the question is whether the network can resolve this width, and whether the training finds it.

### Ten networks at the red and the green light

We trained ten networks on each of the two problems of the road, with the usual loss and the weight 1 for all terms. For the queue, the exact solution was prescribed at the start and at both ends of a 2 km stretch. For the green light, only the start was prescribed, since no path enters through the ends during the 36 seconds.

**The queue.** In the units of our networks, the smoothed jump of the table has a mean square residual of 0.068 for the width of 100 m, 0.68 for 10 m, and 6.8 for 1 m. The networks reached a much smaller loss. They did not keep the sharp start that was prescribed, and began with a wide, smooth increase of the density, with 37 to 38 cars in the wrong place. Such an increase costs little in the equation, and it becomes steeper by itself, as in Figure 6. After 36 seconds 9.5 to 13.0 cars are still misplaced, as many as in a transition of 57 to 78 m width. The whole loss is 0.034 to 0.038, and about two thirds of it belong to the start. All ten networks agree closely, and all have given up a correct condition. A possible reason is that the sharp jump would have cost more.

> **Calculation.** The smoothed queue as a loss of our networks: Density in units of 150 cars per km, time in units of 36 s, so the residual is divided by 15,000; w = 100 m: (3,919 ÷ 15,000)² = 0.068; w = 10 m: (12,394 ÷ 15,000)² = 0.68; w = 1 m: (39,192 ÷ 15,000)² = 6.8

**The queue, with more weight on the start.** To see what the weight changes, we trained ten new networks with the weight 100 on the start and the weight 1 on the other terms. Everything else was the same.

| Weight of the start | Misplaced cars at the start | Misplaced cars after 36 seconds | Residual, root mean square |
|:--------------------|:----------------------------|:--------------------------------|:---------------------------|
| 1                   | 37 to 38                    | 9.5 to 13.0                     | 0.099 to 0.105             |
| 100                 | 2.7 to 3.6                  | 13.3 to 17.0                    | 0.39 to 0.40               |

The queue with two weights, ten networks each. The residual is given in the units of the networks. Own training runs.

The start is now kept almost exactly. The networks then smooth the jump soon after the start: 9, 18, and 27 seconds later, 18.1 to 24.0 cars are misplaced. After 18 seconds this is still better than with the weight 1, where 27 to 29 cars are misplaced. The residual is about four times as large as before, and the end of the queue after 36 seconds is no better. In all ten networks it is worse than in any of the first ten. In these runs the weight thus decided whether the jump was smoothed at the start or later, and in neither case did a network keep it. This agrees with the calculation above, in which a sharp jump is expensive at every moment. Two weights are not a proof for all others.

**The green light.** Here the loss is only 0.0042 to 0.0061. All ten networks return the fan, a little smoothed. After 36 seconds 39.5 to 40.4 cars are beyond the light, and the exact number is 37.5. Although the loss contains no further condition, no network returned the cars that stay. The reason is probably the fault that was described above: on the road this loss punishes every jump, the right ones and the wrong ones. Cars that stay, with the jump smoothed to a width of 100 m, would cost 0.17 in the equation alone. At the green light the solution has no jump after the start, and so the punishment would help. At the queue it does harm.

### Losses that fit a jump

Four changes of the loss are in use. None of them asks for a derivative at the jump.

**Balances instead of derivatives.** The weak form with test functions in space and time remains finite at a jump. In the same way, a loss may use the count over small cells, as finite volume methods do. Both determine the speed of the jump correctly, if the cells or test functions cover the place of the jump and the integrals are accurate. With few points, a narrow source or jump can lie between them and remain unnoticed.

**The further condition in the loss.** The weak form alone accepts the cars that stay. De Ryck et al. tested this. They trained a weak form on a start in Burgers’ equation from which a fan should develop. The network returned only the standing jump, which is not the entropy solution [De Ryck et al. 2022b, 5.2. Rarefaction Wave]. When the further condition was built into the loss, the error at the end was about 2% [De Ryck et al. 2022b, 5.2. Rarefaction Wave]. For a start with a sine, which forms a jump, they report about 3% over the whole time, and more at the end, against 24% for the usual network [De Ryck et al. 2022b, 5.3. Sine Wave Initial Datum] in an earlier study. The authors tested their own method, and on equations in one dimension.

**A little diffusion.** The equation is changed so that its solution is smooth. This makes the usual loss applicable and adds an error that is about as large as the misplaced cars in the table. The diffusion should be stated, since it is part of the model.

**A known jump.** If the position of the jump is an unknown of the problem, with the condition for its speed as an equation, the two smooth sides can be treated separately. This works as long as the jumps are few and their number is known.

**To remember.** For jumps of a nonlinear law, use a balance over cells or test functions together with the condition that selects the right solution, or state the diffusion that makes the solution smooth.

#### Research: entropy, uniqueness, and the measure of the residual (research level)

The entropy inequality

The condition on the paths can be written as one inequality, the entropy inequality, which also covers solutions with many jumps.

Choose a convex function $E(n)$ and let $Q$ be the function with $Q' = E'\,q'$. For a smooth solution, multiplying the law by $E'(n)$ gives $E(n)_t + Q(n)_x = 0$: every such $E$ is conserved as well. With a small diffusion, the same step gives

$$
E_t + Q_x = \varepsilon\,E_{xx} - \varepsilon\,E''(n)\,n_x^2 \;\le\; \varepsilon\,E_{xx} .
$$

In the limit the first term on the right disappears, and the second does not have to. So the limit satisfies $E_t + Q_x \le 0$ in the weak sense, for every convex $E$. A convex $E$ can thus only be lost at a jump. The entropy of physics increases there, because it corresponds to $-E$. At a jump with the speed $s$ this means $s\,(E_R - E_L) \ge Q_R - Q_L$.

Take the green light with the standing jump from 150 to 0, in units in which $q = n(1-n)$ with $n$ from 0 to 1. For $E = n^2$ one finds $Q = n^2 - \tfrac43 n^3$. With $s = 0$ the inequality requires $0 \ge Q(0) - Q(1) = \tfrac13$, which is false. For the end of the queue, with $n$ from 0.2 to 1 and $s = -0.2$, the left side is −0.192 and the right side −0.363, so the inequality holds.

For a flow $q$ that is curved in one direction only, one convex $E$ is enough to exclude all wrong jumps. In general all $E = |n - k|$ with constants $k$ are used, as introduced by Kruzhkov. For a general flow and a jump from $n_L$ to $n_R$, an equivalent condition is that the graph of $q$ lies on one side of its chord: above it for $n_L < n_R$, and below it for $n_L > n_R$.

Existence, uniqueness, and stability of the entropy solution

For one conserved quantity in one dimension, the theory is complete, and it uses the mean absolute value as its measure.

For a smooth flow function and bounded starting values, exactly one entropy solution exists for all times. Two such solutions $n$ and $\tilde n$ satisfy

$$
\int |n(x,t) - \tilde n(x,t)|\,dx \;\le\; \int |n(x,0) - \tilde n(x,0)|\,dx .
$$

Bressan gives the theorem for one unknown [Bressan 2009, Section 6.1 Unique solutions to the scalar conservation law]. So all three conditions of Section 1 hold, with the measure $L^1$. In the root mean square this inequality does not hold: two jumps that start at the same place with slightly different speeds have a distance that grows with the square root of the time, although their starting values are close.

For systems, such as the equations of a gas, the results in one dimension require small variations of the starting values. In several dimensions, uniqueness of the entropy solution is known to fail for the equations of an ideal gas.

What is left of the residual at a wrong jump

For a function that is constant on both sides of a jump with the speed $\tilde s$, the residual is zero everywhere except on the path of the jump.

There it is a point source that moves, with the strength $q_R - q_L - \tilde s\,(n_R - n_L)$. Collocation points hit the path with probability zero. A network with output units that jump would thus have the loss zero with any speed. This is the cold rod with the heating wire of **M1** in another form.

In the weak form, the residual of such a function is the integral of this strength times the test function along the path. It vanishes for all test functions only if the speed is right.

For the smoothed jump with the right speed, the mean absolute residual does not vanish with $w$, but the weak residual does, in proportion to $w$: inside the transition the residual has two signs, and a smooth test function sees only their difference. This is the reason why a weak measure can recognise the approach to a jump and a measure at points cannot.

## 9. Standing waves and the smallest slope

**In short.** A function that is zero at the ends of a rod and not zero inside must have a slope somewhere. How small its slope can be is a fixed number, which depends on the ends and on the shape of the region. This number gives the constant between residual and error for steady heat conduction. It also gives the time in which heat spreads, the limit of stable self-heating, and the frequencies at which a string resonates. Wide regions and insulated ends make it small, and then errors are large.

### The smallest slope

Let $v$ be zero at both ends of the rod. If $v$ is large in the middle, it has to rise and fall again, so its slope cannot be small everywhere. The exact statement, in root mean squares, is

$$
\|v'\| \;\ge\; \pi\,\|v\| .
$$

It is called the Poincaré inequality. The waves of the background section show where it comes from. The slope of $\sin(k\pi x)$ has the size $k\pi$ times that of the wave. The longest wave, $k = 1$, has the smallest slope. Every other function is a sum of waves, and the squares of the sizes add up, so a mixture cannot do better than its longest wave.

The step to residual and error is short. In the plain rod with correct ends, the wave $k$ in the residual is divided by $(k\pi)^2$. The worst case is again the longest wave, and

$$
\|e\| \;\le\; \frac{1}{\pi^2}\,\|\mathcal R\| .
$$

This is the constant 0.101 of **M1**. The functions that solve $-\phi'' = \lambda\,\phi$ together with the conditions at the ends are called eigenfunctions, and the numbers $\lambda$ are the eigenvalues. For the rod they are the waves and the numbers $(k\pi)^2$. Everything in this section depends on the smallest eigenvalue $\lambda_1$.

**To remember.** For steady heat conduction with correct boundary values, the constant between residual and error is one divided by the smallest eigenvalue of the region.

### Other ends

Change the conditions, and other waves fit.

| Ends of the plain rod      | Longest wave             | $\lambda_1$ | Constant | Error for a residual of 0.8 °C |
|:---------------------------|:-------------------------|:---------|:---------|:-------------------------------|
| both held                  | $\sin(\pi x)$, one half-wave  | $\pi^2$ | 0.101    | at most 0.082 °C               |
| left held, right insulated | $\sin(\tfrac{\pi}{2}x)$, a quarter wave | $\pi^2/4$ | 0.405    | at most 0.33 °C                |
| both insulated, mean zero  | $\cos(\pi x)$, one half-wave  | $\pi^2$ | 0.101    | at most 0.082 °C               |
| both insulated             | constant                 | 0        | none     | unlimited                      |

The constant for different ends, in the root mean square. A residual of 0.8 °C is 1% of the heating. [Calculation: The constant of the plain rod for three kinds of ends: Both ends held: 1 ÷ π² = 0.101, times 0.8 °C is at most 0.082 °C; One end held: 1 ÷ (π/2)² = 0.405, times 0.8 °C is at most 0.33 °C; Both ends insulated, mean zero: as with both ends held] The conditions at the ends are assumed to be satisfied exactly.

With one insulated end the longest wave is twice as long, and the constant is four times as large. In the last row, a constant temperature has no slope at all. This is the free constant of Section 2, seen from another side: no smallest slope exists, no constant between residual and error, and no unique solution. If the mean is prescribed, the constant functions are excluded, and the number of the first row returns.

For several separate rods with insulated ends, one mean for all is not enough. One rod may be warm and the other cold, with zero slope in both. Each connected piece needs its own condition.

### Other shapes

In a plate or a vessel the slope has several components, and the eigenfunctions are standing waves of the region, like the vibrations of a drum. For a square plate with side 1 and held edges, the lowest one is $\sin(\pi x)\sin(\pi y)$, with $\lambda_1 = 2\pi^2 = 19.7$. For a disc with the radius $R$ it is a Bessel function, which looks like a cosine whose first zero lies at 2.405, and

> **Calculation.** A square plate with the side 1: 2π² = 19.7, constant 0.051

$$
\lambda_1 = \Big(\frac{2.405}{R}\Big)^2 \approx \frac{5.78}{R^2} .
$$

This number belongs to a straight vessel with a round cross-section. In the lecture **pn1**, the velocity in an artery is zero at the wall, and a residual of 1% of the pressure gradient allows an error of 1.38% of the mean velocity. The factor is $8/5.78$: the 8 comes from the law of Poiseuille, and 5.78 is the eigenvalue of the disc. Figure 9 compares several regions.

> **Calculation.** The artery of pn1, error divided by the mean velocity U: G = 8μU/R², so a residual of 1% of G, divided by μ, is 0.08 U/R²; Times R² ÷ 5.78: 0.0138 U, or 1.38 times 1%

**Figure 9.** The smallest eigenvalue depends on the ends and on the shape. Left: the longest standing wave of the chosen region. Right: the constant between residual and error for this region and for others. *Try:* stretch the rectangle. Its narrow side decides, and beyond three times the width the long side hardly matters. Then compare the disc with the square of the same area. *Simplified:* constant conductivity, and shapes whose waves can be written down.

Three rules help in estimates, all for held edges and constant conductivity.

- **Across a region of even width, the narrow direction decides.** For a rectangle with the sides $a$ and $b$, $\lambda_1 = \pi^2(1/a^2 + 1/b^2)$. In an artery with a radius of 2 mm and a length of 10 cm, the cross-section contributes more than a thousand times as much as the length. [Calculation: An artery of 2 mm radius and 10 cm length, all walls and ends held: Across: 5.78 ÷ 0.2² = 145 per cm²; Along: π² ÷ 10² = 0.1 per cm²] If the width changes along the vessel, the widest place counts. A long bulge of 10 mm radius in this artery, five times as wide, makes the constant up to 25 times as large.
- **A larger region has a smaller eigenvalue.** If one region contains another, every function of the smaller one can be continued by zero. So the eigenvalue of a surrounding box or cylinder is a safe lower limit for that of an irregular vessel, and it can be calculated by hand.
- **Among regions of equal area, the disc has the smallest eigenvalue.** For the area 1 it is 18.2, against 19.7 for the square. [Calculation: A disc with the radius R: 2.405² = 5.78, constant R² ÷ 5.78 = 0.173 R²; Same area as the unit square: R = 0.564, 5.78 ÷ 0.318 = 18.2, constant 0.055] Compact regions let heat escape least easily.

With insulated edges the second rule fails. The long side decides in a plate, and two large chambers that are connected by a thin channel have a very small eigenvalue, because one can be warm and the other cold with a slope in the channel only.

**To remember.** If the whole edge is held, the constant of an irregular region is at most that of a box or cylinder that contains it. In a long vessel the cross-section matters most, at its widest place.

### The same number in other roles

The list $\pi^2, 4\pi^2, 9\pi^2, \ldots$, in numbers 9.87, 39.5, 88.8, and so on, answers three other questions about the rod with held ends.

**Time.** Without heating, the longest wave decays like $\exp(-\lambda_1 t)$, and all others faster. For the rod this is a time of 81 seconds. After a few multiples of it, the start is forgotten. With insulated ends the mean temperature remains.

**Self-heating.** If the rod produces additional heat $\gamma u$, the equation is $-u'' - \gamma u = f$. Two derivatives still multiply each wave by its number, and the new term subtracts $\gamma$. For $\gamma = 9$ the list becomes 0.87, 30.5, 79.8, and so on. The constant is one divided by the smallest distance from zero, here $1/0.87 = 1.15$ instead of 0.101. At $\gamma = \pi^2$ the first number is zero. Then the longest wave can be added to any solution, and the problem has no solution or infinitely many. This is the critical value of M1, and it belongs to the first two conditions of Section 1. Close to it the constant is large in every measure of the error, because the longest wave itself is amplified.

**Vibration.** A string that is driven with a fixed frequency and responds with the same frequency satisfies the same equation, after scaling. Now $\gamma$ is the square of a number that belongs to the frequency, and it can be large. Then some numbers of the list become negative. Only the distance from zero counts.

- For $\gamma = 64$ the list is −54.1, −24.5, 24.8, and so on. The smallest distance is 24.5, and the constant is 0.041, smaller than that of the plain rod.
- For $\gamma = 88.36$ the third number is 0.47. The constant is 2.1, which is 50 times as large as for $\gamma = 64$. [Calculation: The constant of −u″ − γu = f: Critical values (jπ)²: 9.87, 39.48, 88.83, 157.9; γ = 9: 9.87 − 9 = 0.87, constant 1.15; γ = 64: 64 − 39.48 = 24.5, constant 0.041; γ = 88.36: 88.83 − 88.36 = 0.47, constant 2.1]

At $\gamma = 9\pi^2$ itself the string is in resonance, and no steady vibration exists unless the force has no part in the shape of the third wave. The equation gives no warning: its residual looks the same for all $\gamma$. In this problem, a small change of a coefficient thus decides whether a residual says anything about the error.

The general form, and the name Helmholtz

For $-u'' - \gamma u = f$ with held ends, the eigenvalues are $(j\pi)^2 - \gamma$, where $j$ counts the half-waves. With correct ends,

$$
\|e\| \;\le\; \frac{\|\mathcal R\|}{\min_j\,|(j\pi)^2 - \gamma|} .
$$

Between two critical values a constant exists, also above the first one. A heated rod there has a steady state that is unstable in time, which the steady equation does not show.

For vibrations one usually writes $\gamma = k^2$, and $-\Delta u - k^2u = f$ is the Helmholtz equation. Its $k$ belongs to the frequency and does not count half-waves. The two cases above are $k = 8$ and $k = 9.4$, which is close to $3\pi = 9.42$.

**To remember.** For equations of the form “heat conduction plus a multiple of $u$”, list the eigenvalues. If one of them is close to zero, a small residual says little about the error, and if one is zero, existence or uniqueness fails.

#### Research: proofs (research level)

The inequality for the rod, with both kinds of waves

The proof expands $v'$ and not $v$, which makes it valid for every $v$ with a finite slope.

Let $v$ be continuous on $(0,1)$, zero at both ends, with $\|v'\|$ finite. The functions $1$ and $\sqrt2\cos(k\pi x)$ form an orthonormal basis, in which every function of finite size can be expanded. The coefficients of $v'$ are

$$
\int_0^1 v'\,dx = 0, \qquad \sqrt2\int_0^1 v'\cos(k\pi x)\,dx = k\pi\,\sqrt2\int_0^1 v\,\sin(k\pi x)\,dx = k\pi\,b_k ,
$$

where the integration by parts has no boundary terms because $v$ is zero there, and $b_k$ is the coefficient of $v$ in the sine waves. The sizes follow from Parseval’s identity, by which the square of the size is the sum of the squares of the coefficients:

$$
\|v'\|^2 = \sum_k (k\pi)^2\,b_k^2 \;\ge\; \pi^2\sum_k b_k^2 = \pi^2\,\|v\|^2 .
$$

Equality holds only for multiples of $\sin(\pi x)$.

*Insulated ends, mean zero.* Exchange the roles: expand $v$ in cosines, without the constant because the mean is zero, and $v'$ in sines. The number is again $\pi$. In this form the inequality is named after Poincaré and Wirtinger.

*One held end.* Reflect $v$ at the insulated end. This gives a function on a rod of the length 2 that is zero at both ends. For the length $d$ the number is $\pi/d$, hence $\pi/2$.

General regions: why a smallest eigenvalue exists

For a bounded region with held edges, the eigenfunctions exist and form a basis, as they do for the rod.

Consider the map $S$ that takes a heating $f$ to the temperature $u$ with $-\Delta u = f$ and held edges. It exists by Section 10. It is symmetric, $\int (Sf)\,g = \int f\,(Sg)$, because both sides equal $\int \nabla Sf\cdot\nabla Sg$. It is also *compact*: from every bounded sequence of heatings one can choose a part whose temperatures converge. The reason is that the temperatures have bounded slopes, and bounded slopes exclude finer and finer oscillations.

A symmetric compact map has eigenfunctions that form an orthonormal basis, with eigenvalues that approach zero. This is the theorem of Hilbert and Schmidt, an extension of the diagonalisation of a symmetric matrix. The eigenvalues of $-\Delta$ are the inverses, $0 < \lambda_1 \le \lambda_2 \le \ldots$, and they grow without limit. With $u = \sum u_i\phi_i$,

$$
\int |\nabla u|^2 = \sum_i \lambda_i\,u_i^2 \;\ge\; \lambda_1 \sum_i u_i^2 .
$$

So $\|\nabla u\| \ge \sqrt{\lambda_1}\,\|u\|$, and $\lambda_1$ is the smallest value of the quotient $\|\nabla u\|^2/\|u\|^2$. The rule about larger regions follows at once, since the smaller region has fewer functions to choose from.

For insulated edges the first eigenvalue is zero, and the second decides for functions with mean zero. It is positive if the region is connected and its boundary is not too rough (locally the graph of a Lipschitz function). For a disc with insulated edge it is $(1.841/R)^2 = 3.39/R^2$.

The disc

For a function that depends only on the radius, $-\Delta\phi = \lambda\phi$ becomes an ordinary equation.

It reads $-\frac1r\big(r\,\phi'\big)' = \lambda\,\phi$, and its solution without a singularity at the centre is $J_0(\sqrt\lambda\,r)$, the Bessel function of order zero. Its series is

$$
J_0(z) = 1 - \frac{z^2}{4} + \frac{z^4}{64} - \ldots
$$

The held edge requires $J_0(\sqrt\lambda\,R) = 0$. The zeros are at 2.405, 5.520, and 8.654. Waves that also vary round the circle use the Bessel functions of higher order, whose first zeros are larger. So the smallest eigenvalue belongs to the first zero.

For pulsating flow in an artery, the same numbers appear as the rates with which the profile adapts, $\nu\,(2.405/R)^2$ for the slowest.

The slope of the error, and residuals that are measured differently

The same expansion bounds the slope: $\|e'\| \le \|\mathcal R\|/\pi$ for the plain rod, and $\|\nabla e\| \le \|\mathcal R\|/\sqrt{\lambda_1}$ in general, for held edges with correct values.

In the measure $\|\mathcal R\|_{-1}$ of M1, each wave of the residual is divided by $\sqrt{\lambda_i}$. Then $\|\nabla e\| = \|\mathcal R\|_{-1}$ exactly, and the eigenvalue enters only through $\|\mathcal R\|_{-1} \le \|\mathcal R\|/\sqrt{\lambda_1}$. The constant for the mean square of the residual thus consists of two factors $1/\sqrt{\lambda_1}$, one for each step from a function to its slope.

## 10. The spaces behind the theory

**In short.** A theorem that a solution exists has to say in which set of functions it is sought. The set must be large enough to contain kinks, and it must be complete, so that a sequence of better and better approximations has a limit in it. For balance equations this is the set of functions with finite values and finite slopes, both in the mean square. The theorem of Lax and Milgram then gives a solution, and its two conditions are easy to check. The set also explains why a boundary loss at points controls less than one may expect.

The previous sections said “a solution exists” for the rod, where it can be written down. In a vessel with a real shape nothing can be written down, and existence has to be proved. This section describes the tools. It is mainly for readers who want to follow proofs on physics-informed networks. The others can continue with the table in Section 11.

### Why functions need a space

Begin with numbers. The fractions 1.4, 1.41, 1.414 come closer and closer to each other, and they approach a number whose square is 2. This number is not a fraction. Somebody who knows only fractions has a sequence without a limit. The real numbers fill such gaps, and one calls them *complete*.

The same happens with curves. Heat the rod at one point only, with a thin wire in the middle. The temperature is then a roof: a straight line up and a straight line down, with a kink at the wire. Now round off the kink on a shorter and shorter stretch. Every rounded curve is smooth, and the curves come closer and closer to each other. Their limit, the roof, is the solution, and it is not smooth. Somebody who admits only twice differentiable curves has a sequence without a limit.

So the set has to be larger. A space of functions is complete if every sequence whose members come arbitrarily close to each other has a limit in the space. A complete space in which angles can be measured as well, by an inner product, is a Hilbert space. For heat conduction, the size is measured by the energy of M1, which contains the slopes, and the roof belongs to the space because its slopes are finite.

For a network this is not only theory. Training produces a sequence of smooth functions, and the loss measures them. The sequence approaches the solution under three conditions: the loss belongs to a size in which the space is complete, the problem is stable in this size, and the loss goes to zero. At the jump of Section 8 the loss does not fit. There the functions may approach the solution while the loss rises.

**To remember.** A space of functions is chosen so that limits stay in it and the size of a function says what the problem needs to control.

### Values at the boundary

In the rod the boundary consists of two points with two numbers. In a plate it is a curve, and the values on it form a function. A small error in these values can be a large error in the slopes inside. A ripple shows it (Figure 10). Let the edge of a large plate have the temperature $\cos(kx)$, where the wave number $k$ is no longer a number of half-waves, but $2\pi$ divided by the wavelength. The steady temperature below this edge is $\cos(kx)\,e^{-ky}$. The ripple dies out within its own length, and its steepest slope is $k$ times its height.

Take an error of 0.001 °C at the edge of a plate with the side 1. If it varies slowly, with $k = 1$, the slopes are wrong by 0.001 °C per length. If it is rough, with 100 ripples along the side, $k$ is 628, and the slopes at the edge are wrong by 0.63 °C per length. The temperature is wrong by at most 0.001 °C in both cases.

**Figure 10.** A ripple at the edge dies out within its own length, and its slopes cost the more, the finer it is. Left: the temperature in the plate below an edge with the chosen ripple. Right: the size of the edge values, which does not depend on the ripple, and the size of values and slopes inside taken together. *Try:* make the ripple finer. The disturbed layer becomes thinner, and the slopes become larger. *Simplified:* one wave along an endless edge.

This has a consequence for the boundary term of a network. The usual term is the mean square of the error at boundary points, which measures heights and ignores $k$. If a small error at the boundary remains, with a height of $10^{-3}$, and if the residual is zero, its effect on the *values* inside is at most of this height. Its effect on the *slopes* may be many times larger, if the error is rough, as in the example. Wall shear stress is a slope at the wall. A boundary loss at points does not control it, however small it is. Three remedies are known: the values can be built into the network, as in **pn4**, the boundary term can also contain the slope along the edge, or the boundary term can weight fine ripples more strongly, as the Research part below describes.

**To remember.** For steady heat conduction in two and three dimensions, a small mean square error on the boundary, together with a small residual, bounds the mean square error of the values inside, and not that of the slopes. For a stress at the wall, this difference matters.

#### Research: finite values and finite slopes (research level)

Let $\Omega$ be a region of space. $L^2(\Omega)$ is the set of functions whose square has a finite integral. Two functions that differ only on a set without volume count as the same, so the value at a single point has no meaning. The space $H^1(\Omega)$ contains the functions of $L^2$ whose first derivatives also lie in $L^2$, with

$$
\|u\|_{H^1}^2 = \int_\Omega u^2\,dx + \int_\Omega |\nabla u|^2\,dx .
$$

The derivative is meant in the weak sense: $g$ is the derivative of $u$ if $\int u\,\partial_i v = -\int g\,v$ for all smooth $v$ that are zero near the boundary. A kink has a weak derivative of this kind, and a jump has not. $H^1$ is called a Sobolev space. It is complete, and every function in it can be approximated by smooth ones. Networks with smooth units belong to it on every bounded region, and those with ReLU units as well, because their kinks have finite slopes.

The subspace $H^1_0(\Omega)$ contains the functions that are limits of smooth functions which vanish near the boundary. On it, the Poincaré inequality allows the use of $\|\nabla u\|$ alone as the size.

What a finite slope allows, and what it does not

The answer depends on the number of dimensions.

*One dimension.* For $x < y$, the Cauchy–Schwarz inequality gives

$$
|u(y) - u(x)| = \Big|\int_x^y u'\Big| \le \sqrt{y - x}\;\|u'\| .
$$

So every function of $H^1$ is continuous, and its values at the ends are ordinary numbers. A jump would need an infinite slope.

*Two dimensions.* The function $\ln\ln(e/r)$ on the unit disc, with the distance $r$ from the centre, has a finite size in $H^1$ and is infinite at the centre. Its slope is $1/(r\,\ln(e/r))$ in absolute value, and $\int_0^1 \frac{dr}{r\,\ln^2(e/r)} = 1$ is finite. So a finite energy does not exclude an infinite value at a point, and prescribing a value at a single point is not a meaningful condition for a heat problem in two or three dimensions.

*More derivatives.* If second derivatives are finite in the mean square as well, one speaks of $H^2$. The usual residual of a second-order equation requires this. In a region with a corner that points inwards, the solution of the weak form often lies in $H^1$ and not in $H^2$. Clason notes this for polygons that are not convex [Clason 2017, Section 7 Weak solution of elliptic PDEs, ‘Robin conditions’]. Then the mean square of the residual of a good approximation is large near the corner, for a reason similar to that at a jump.

#### Research: the trace (research level)

A curve has no area, so for a function of $L^2$ the values on it have no meaning. If the slopes are finite, they have one. The operator that takes $u$ to its boundary values is called the trace. Clason explains that it is needed to give prescribed boundary values a sense for weak solutions [Clason 2017, Section 6 Function spaces, ‘Sobolev spaces’].

Not every function of $L^2$ on the edge occurs as the boundary value of a function with finite slopes, because fine ripples cost too much. The size that corresponds to finite slopes inside is a mixture: for the wave number $k$, the square of the height is multiplied by $\sqrt{k^2+1}$. The space with this size is called $H^{1/2}$, since it stands halfway between values and first derivatives.

The calculation for one ripple, and the general theorem

On the half-plane $y > 0$, per unit of length along the edge, $\cos^2$ and $\sin^2$ have the mean $\tfrac12$.

For a continuation $\cos(kx)\,g(y)$ with $g(0) = 1$, the square of the $H^1$ size is $\tfrac12\int_0^\infty \big((1 + k^2)\,g^2 + g'^2\big)\,dy$. It is smallest for $g = e^{-my}$ with $m = \sqrt{k^2 + 1}$, and then it is $\tfrac12\big((1+k^2) + m^2\big)/(2m) = \tfrac12 m$. At the edge the square of the size is $\tfrac12$. The ratio of the sizes is $\sqrt m = (k^2 + 1)^{1/4}$: 1.19 for $k = 1$, 3.17 for $k = 10$, and 10 for $k = 100$. Figure 10 shows this ratio. It can be understood without the calculation: the slopes have the height $k$ on a layer of the thickness $1/k$, so their square sums up to $k^2 \times 1/k = k$.

> **Calculation.** Edge ripple cos(kx), size with slopes inside divided by size at the edge: k = 1: (1 + 1)^¼ = 1.19; k = 10: (100 + 1)^¼ = 3.17; k = 100: (10000 + 1)^¼ = 10.00

For a general boundary function, the waves are added, and this defines the size of $H^{1/2}$ on a straight edge. For a bounded region whose boundary is locally the graph of a Lipschitz function, the trace theorem says that the trace maps $H^1(\Omega)$ onto $H^{1/2}$ of the boundary and that a bounded continuation back into the region exists [Chen, Sobolev spaces notes, 1. SOBOLEV SPACES].

That values inside are controlled by the mean square on the boundary is a separate fact. For Laplace’s equation and the largest value it is the maximum principle: the largest temperature error lies on the edge. For the mean square in a smooth or convex region it follows from the weak form with both derivatives on the test function.

#### Research: sources and the dual space (research level)

The weak form of the heat equation in a region with held edges says that $\int_\Omega \nabla u\cdot\nabla v\,dx = \int_\Omega f\,v\,dx$ for all $v$ in $H^1_0$. In it, the heating appears only as the map $F(v) = \int f v$, which assigns a number to each test function. A map of this kind that is linear and satisfies $|F(v)| \le C\,\|\nabla v\|$ is called a bounded functional on $H^1_0$. All of them together form the dual space, which is written $H^{-1}$. The smallest possible $C$ is the size $\|F\|_{-1}$. A point source in a rod is a functional of this kind, $F(v) = v(x_0)$, although it is not a function.

The theorem of Riesz says that in a Hilbert space every bounded functional is an inner product with exactly one element. With the inner product $\int\nabla u\cdot\nabla v$ on $H^1_0$ it says: for every $F$ in $H^{-1}$ there is exactly one $u$ with

$$
\int_\Omega \nabla u\cdot\nabla v\,dx = F(v) \quad\text{for all } v, \qquad \|\nabla u\| = \|F\|_{-1} .
$$

This *is* the existence of a steady temperature with held edges for every admissible heating, in any bounded region, in one line. It is enough that the region is bounded, or narrow in one direction. Then the Poincaré inequality holds, and $\|\nabla v\|$ is a size in which the space is complete. It also gives the dual measure a picture. The size of a source in $H^{-1}$ is the size of the slopes of the temperature that it causes. Since the error is caused by the residual, $\|\nabla e\| = \|\mathcal R\|_{-1}$, as used in **M1**.

For ordinary functions, $\|f\|_{-1} \le \|f\|/\sqrt{\lambda_1}$. The opposite inequality does not exist: a source of the height 1 with $k$ half-waves has the size $1/(\sqrt2\,k\pi)$ in $H^{-1}$, which becomes as small as desired.

#### Research: the theorem of Lax and Milgram (research level)

Riesz’s theorem requires a symmetric form. If the medium flows, the equation is $-\varepsilon\Delta u + c\cdot\nabla u = f$, and the symmetry is lost. Every linear weak form can be written as $a(u,v) = F(v)$: on the left stands a number that depends on the solution and the test function, and on the right one that depends on the sources and the test function. For the plain rod, $a(u,v) = \int u'v'$. The general statement is as follows. Let $V$ be a Hilbert space, $F$ a bounded functional, and $a(u,v)$ a form that is linear in both places, with two numbers $M$ and $\alpha > 0$ such that for all $u$ and $v$

$$
|a(u,v)| \le M\,\|u\|\,\|v\|, \qquad a(v,v) \ge \alpha\,\|v\|^2 .
$$

Then there is exactly one $u$ in $V$ with $a(u,v) = F(v)$ for all $v$, and $\|u\| \le \|F\|/\alpha$.

The second condition is called coercivity. It says that testing the equation with the solution itself gives an energy of at least a fixed part of the size squared. That the energy is positive is not enough. Clason calls the theorem a generalisation of the one by Riesz [Clason 2017, Section 7 Weak solution of elliptic PDEs, ‘Robin conditions’] and applies it to all three kinds of boundary conditions. All three conditions of Section 1 are contained in its conclusion: existence, uniqueness, and stability with the constant $1/\alpha$.

**To remember.** To show that a linear balance equation is well posed, test it with the solution itself. If at least a fixed positive part of its size squared remains, slopes included, the theorem of Lax and Milgram gives existence, uniqueness, and a constant. If not, the theorem does not decide.

Proof

Stability and uniqueness take one line, and existence uses completeness.

*Stability.* If $u$ is a solution, then $\alpha\|u\|^2 \le a(u,u) = F(u) \le \|F\|\,\|u\|$, hence $\|u\| \le \|F\|/\alpha$. The difference of two solutions belongs to $F = 0$ and is therefore zero.

*Reformulation.* For a fixed $u$, the map $v \mapsto a(u,v)$ is a bounded functional. By Riesz there is exactly one element $Au$ with $a(u,v) = (Au, v)$ for all $v$, and $A$ is linear with $\|Au\| \le M\|u\|$. Likewise $F(v) = (b, v)$. We look for $u$ with $Au = b$.

*A contraction.* For a number $\varrho > 0$ consider the map $T(u) = u - \varrho\,(Au - b)$, whose fixed points are the solutions. For a difference $d$ of two elements,

$$
\|d - \varrho A d\|^2 = \|d\|^2 - 2\varrho\,a(d,d) + \varrho^2\|Ad\|^2 \le \big(1 - 2\varrho\alpha + \varrho^2M^2\big)\,\|d\|^2 .
$$

For $\varrho = \alpha/M^2$ the factor is $1 - \alpha^2/M^2 < 1$. So $T$ shrinks all distances by a fixed factor. Repeated application gives a sequence whose members approach each other like a geometric series. Because $V$ is complete, it has a limit, and the limit is a fixed point.

The proof is also a method of calculation: $T$ is a step of gradient descent if $a$ is symmetric, and the factor shows how the number $M/\alpha$ slows it down.

Coercivity of a general equation, and where it ends

Consider $-\nabla\cdot(K\nabla u) + c\cdot\nabla u + \mu u = f$ with $K \ge K_{\min} > 0$ and held edges.

Testing with $u$ gives

$$
a(u,u) = \int K|\nabla u|^2 + \int \big(\mu - \tfrac12\nabla\cdot c\big)\,u^2 ,
$$

since $\int (c\cdot\nabla u)\,u = \tfrac12\int c\cdot\nabla(u^2) = -\tfrac12\int(\nabla\cdot c)\,u^2$. If $\mu - \tfrac12\nabla\cdot c \ge 0$, the form is coercive with $\alpha = K_{\min}$ in the size $\|\nabla u\|$. For an incompressible flow and $\mu \ge 0$ this is always so. The flow does not enter $\alpha$, but it enters $M$.

If the bracket is negative, with a smallest value $-\gamma$, the Poincaré inequality helps: $\int K|\nabla u|^2 - \gamma\int u^2 \ge (K_{\min} - \gamma/\lambda_1)\,\|\nabla u\|^2$. This is positive as long as $\gamma < K_{\min}\lambda_1$, which is the critical self-heating again.

Beyond that the theorem does not apply. The problem can still be well posed, if zero is not an eigenvalue. The general tool for such cases is the inf-sup condition, which M1 explains in the Research part on the constant between residual and error.

#### Research: other equations, other spaces (research level)

**Transport.** For $\beta\cdot\nabla u + \mu u = f$ no energy of the slopes exists. The solution is sought in the functions of $L^2$ whose derivative along the flow also lies in $L^2$, with zero values on the inflow boundary. The test functions come from all of $L^2$. Candidates and test functions thus lie in different spaces, and the theorem of Lax and Milgram does not apply. Clason calls the space of the candidates the graph space [Clason 2017, Section 21 Weak formulation of advection-reaction equations] and obtains the well-posedness from a theorem for two different spaces [Clason 2017, Section 21 Weak formulation of advection-reaction equations]. He assumes that inflow and outflow boundaries have a distance from each other. For this equation the mean square of the residual is a suitable loss, because its natural space for sources is $L^2$ itself.

**Spreading.** In the heat equation with held edges, $u$ has finite slopes for almost every time, and $u_t$ lies in $H^{-1}$. In addition, the squares of both sizes, $\|\nabla u\|^2$ and $\|u_t\|_{-1}^2$, have a finite integral over time. Together this is sufficient for $u$ to be continuous in time with values in $L^2$, so that a start in $L^2$ makes sense. The starting temperature may have jumps. The box on semigroups in M1 treats the same equation as a family of maps $S(t)$ that take a start to a later temperature. Its generator, $u''$ for the rod, is not defined for all functions of $L^2$. Its domain consists of the functions of $H^1_0$ whose second derivative lies in $L^2$, and for every start and every $t > 0$, $S(t)$ leads into this domain.

**Conservation laws.** For jumps, neither $H^1$ nor $L^2$ is a good choice. The theory of Section 8 uses $L^1$ and functions whose total rise and fall is finite.

| Equation                                        | Space of the solution                                                     | Measure of the residual that fits           |
|:------------------------------------------------|:--------------------------------------------------------------------------|:--------------------------------------------|
| steady heat conduction                          | $H^1_0$                                                                  | $H^{-1}$, the weak form                     |
| steady heat conduction, smooth or convex region | $H^2$                                                                  | $L^2$, the mean square                   |
| transport with loss                             | derivative along the flow in $L^2$                                     | $L^2$, the mean square                   |
| heat conduction in time                         | slopes in $L^2$, rate in $H^{-1}$, both squared and added up over time | $H^{-1}$ at each time, squared and added up |
| conservation law with jumps                     | $L^1$, finite total variation                                          | balances, with the entropy condition        |

Equations, spaces, and measures that fit together.

## 11. Named equations

**In short.** The equations that appear by name in the other lectures are collected here, with their kind, the data that they need, and one property that matters for a network. Names usually say who wrote an equation down or where it is used. Two equations with different names may be the same, and the same name may be used for versions with different boundary data.

The table lists the equations roughly from balance to transport and then to mixtures. The unknown is $u$ unless another letter is given, $\Delta u$ is the sum of the second derivatives in space, and all coefficients are positive. “Boundary” means one condition at every point of the boundary, and “start” means the values at the first instant.

| Name                             | Equation                                                                                                                   | Kind                                                | Data                                                                                | What matters for a network                                                               | Lectures                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
|:---------------------------------|:---------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------|:------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Poisson                          | $-\Delta u = f$                                                                                                                   | balance                                             | boundary                                                                            | every boundary value counts. With slopes only: constant free, and a balance to satisfy   | [pn1](https://xserban.github.io/folia/pinns/posts/pn1-pinn-residuals/index.html "Physics-informed neural networks"), [pn3](https://xserban.github.io/folia/pinns/posts/pn3-optimisation/index.html "Training of physics-informed networks"), [pn6](https://xserban.github.io/folia/pinns/posts/pn6-benchmarks-baselines/index.html "Comparison of learned and classical solvers"), [fm1](https://xserban.github.io/folia/pde-foundation-models/posts/fm1-foundation-models/index.html "Pretraining on many physical systems"), [fm2](https://xserban.github.io/folia/pde-foundation-models/posts/fm2-adaptation/index.html "Adaptation of a trained model to a new case"), [fm3](https://xserban.github.io/folia/pde-foundation-models/posts/fm3-generative/index.html "Generative models for flow fields")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Laplace                          | $\Delta u = 0$                                                                                                                   | balance                                             | boundary                                                                            | no maximum inside. Ill-posed with two conditions on one side                             |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Darcy                            | $-\nabla\cdot(K\nabla p) = f$                                                                                                                   | balance                                             | boundary                                                                            | $K$ may jump, and then the slope of $p$ jumps                                  | [pn2](https://xserban.github.io/folia/pinns/posts/pn2-neural-operators/index.html "Neural operators"), [fm1](https://xserban.github.io/folia/pde-foundation-models/posts/fm1-foundation-models/index.html "Pretraining on many physical systems"), [fm3](https://xserban.github.io/folia/pde-foundation-models/posts/fm3-generative/index.html "Generative models for flow fields"), [t2](https://xserban.github.io/folia/thrombosis-ai/posts/t2-surrogates-operators/index.html "Surrogates and neural operators")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Helmholtz                        | $-\Delta u - k^2u = f$                                                                                                                   | balance that swings                                 | boundary. In an endless region, only waves that leave                               | resonance, short waves                                                                   | [pn3](https://xserban.github.io/folia/pinns/posts/pn3-optimisation/index.html "Training of physics-informed networks"), [fm1](https://xserban.github.io/folia/pde-foundation-models/posts/fm1-foundation-models/index.html "Pretraining on many physical systems"), [fm3](https://xserban.github.io/folia/pde-foundation-models/posts/fm3-generative/index.html "Generative models for flow fields")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Stokes                           | $-\mu\Delta u + \nabla p = f$, $\nabla\cdot u = 0$                                                                                                         | balance                                             | velocity or force on the boundary                                                   | pressure only up to a constant if all velocities are given                               | [pn1](https://xserban.github.io/folia/pinns/posts/pn1-pinn-residuals/index.html "Physics-informed neural networks"), [t5](https://xserban.github.io/folia/thrombosis-ai/posts/t5-fidelity-uncertainty/index.html "Cheap models, and how far to trust them")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Heat, diffusion                  | $u_t = \Delta u$                                                                                                                   | spreading                                           | start, boundary                                                                     | forgets its start, except for the mean if the boundary is insulated. Ill-posed backwards | [pn3](https://xserban.github.io/folia/pinns/posts/pn3-optimisation/index.html "Training of physics-informed networks"), [fm1](https://xserban.github.io/folia/pde-foundation-models/posts/fm1-foundation-models/index.html "Pretraining on many physical systems"), [fm3](https://xserban.github.io/folia/pde-foundation-models/posts/fm3-generative/index.html "Generative models for flow fields"), [t3](https://xserban.github.io/folia/thrombosis-ai/posts/t3-physics-in-the-loss/index.html "Using a known law to infer what cannot be measured")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Allen–Cahn                       | $u_t = \varepsilon\Delta u + u - u^3$                                                                                                                   | spreading with reaction                             | start, boundary                                                                     | thin moving layers between −1 and 1. The state 0 is unstable                             | [pn3](https://xserban.github.io/folia/pinns/posts/pn3-optimisation/index.html "Training of physics-informed networks"), [fm1](https://xserban.github.io/folia/pde-foundation-models/posts/fm1-foundation-models/index.html "Pretraining on many physical systems")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Cahn–Hilliard                    | $u_t = \Delta\,(u^3 - u - \varepsilon\Delta u)$                                                                                                                   | spreading, fourth order                             | start, two conditions at the boundary                                               | four derivatives. The total amount is conserved if nothing flows through the boundary    | [t3](https://xserban.github.io/folia/thrombosis-ai/posts/t3-physics-in-the-loss/index.html "Using a known law to infer what cannot be measured")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Kuramoto–Sivashinsky             | $u_t + u\,u_x + u_{xx} + u_{xxxx} = 0$                                                                                                                   | spreading, fourth order                             | start, periodic                                                                     | long waves grow, short ones are damped. Chaotic on long intervals                        | [pn3](https://xserban.github.io/folia/pinns/posts/pn3-optimisation/index.html "Training of physics-informed networks")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Monodomain                       | $u_t = \nabla\cdot(D\nabla u) + I(u,w)$, and $w$ for the cell                                                                                        | spreading with reaction                             | start, boundary insulated                                                           | a steep front that travels                                                               | [cm8](https://xserban.github.io/folia/cardio-modelling/posts/cm8-numerical-methods/index.html "Numerical methods for blood flow and heart tissue"), [cm11](https://xserban.github.io/folia/cardio-modelling/posts/cm11-electrical-activation/index.html "Electrical activation of the heart"), [hc2](https://xserban.github.io/folia/pinn-cardio/posts/hc2-activation-arrhythmia/index.html "Electrical activation and arrhythmia"), [pn4](https://xserban.github.io/folia/pinns/posts/pn4-hard-constraints/index.html "Built-in constraints, conservation, and symmetry")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Wave                             | $u_{tt} = c^2\Delta u$                                                                                                                   | travelling                                          | start (value and rate), boundary                                                    | errors stay                                                                              | [pn3](https://xserban.github.io/folia/pinns/posts/pn3-optimisation/index.html "Training of physics-informed networks"), [cm3](https://xserban.github.io/folia/cardio-modelling/posts/cm3-arterial-wave-models/index.html "Pressure waves along the arteries")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Transport, advection             | $u_t + c\cdot\nabla u = 0$                                                                                                                   | travelling                                          | start, inflow                                                                       | data at the outlet determine nothing at the inlet later on                               | [pn3](https://xserban.github.io/folia/pinns/posts/pn3-optimisation/index.html "Training of physics-informed networks"), [cm8](https://xserban.github.io/folia/cardio-modelling/posts/cm8-numerical-methods/index.html "Numerical methods for blood flow and heart tissue"), [t3](https://xserban.github.io/folia/thrombosis-ai/posts/t3-physics-in-the-loss/index.html "Using a known law to infer what cannot be measured")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Burgers without diffusion        | $u_t + (\tfrac12u^2)_x = 0$                                                                                                                   | travelling                                          | start, inflow (where it lies depends on the solution)                               | jumps, several weak solutions                                                            |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Burgers with diffusion           | $u_t + u\,u_x = \nu u_{xx}$                                                                                                                   | both                                                | start, boundary                                                                     | smooth, with a layer of the width $\nu$ divided by the jump                           | [pn1](https://xserban.github.io/folia/pinns/posts/pn1-pinn-residuals/index.html "Physics-informed neural networks"), [pn2](https://xserban.github.io/folia/pinns/posts/pn2-neural-operators/index.html "Neural operators"), [pn3](https://xserban.github.io/folia/pinns/posts/pn3-optimisation/index.html "Training of physics-informed networks"), [pn6](https://xserban.github.io/folia/pinns/posts/pn6-benchmarks-baselines/index.html "Comparison of learned and classical solvers"), [fm1](https://xserban.github.io/folia/pde-foundation-models/posts/fm1-foundation-models/index.html "Pretraining on many physical systems"), [fm2](https://xserban.github.io/folia/pde-foundation-models/posts/fm2-adaptation/index.html "Adaptation of a trained model to a new case"), [fm3](https://xserban.github.io/folia/pde-foundation-models/posts/fm3-generative/index.html "Generative models for flow fields"), [fm4](https://xserban.github.io/folia/pde-foundation-models/posts/fm4-hybrid-open-problems/index.html "Hybrid solvers"), [t2](https://xserban.github.io/folia/thrombosis-ai/posts/t2-surrogates-operators/index.html "Surrogates and neural operators")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Pulse equations in one dimension | area $A$ and flow $Q$: $A_t + Q_x = 0$, and a second equation for $Q_t$                                              | travelling                                          | start, one condition at each end                                                    | two waves, steepening of the pulse front                                                 | [cm3](https://xserban.github.io/folia/cardio-modelling/posts/cm3-arterial-wave-models/index.html "Pressure waves along the arteries")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Euler                            | incompressible: as Navier–Stokes, without friction. Compressible: balances of mass, momentum, and energy, without friction | travelling, if incompressible with pressure balance | start, no flow through walls, further values at an inflow and usually at an outflow | jumps if compressible                                                                    | [fm1](https://xserban.github.io/folia/pde-foundation-models/posts/fm1-foundation-models/index.html "Pretraining on many physical systems"), [fm3](https://xserban.github.io/folia/pde-foundation-models/posts/fm3-generative/index.html "Generative models for flow fields"), [pn3](https://xserban.github.io/folia/pinns/posts/pn3-optimisation/index.html "Training of physics-informed networks")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Shallow water                    | depth $h$ and velocity: mass and momentum                                                                             | travelling                                          | start, entering waves                                                               | the same form as the pulse equations                                                     | [fm1](https://xserban.github.io/folia/pde-foundation-models/posts/fm1-foundation-models/index.html "Pretraining on many physical systems")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Advection–diffusion–reaction     | $u_t + c\cdot\nabla u = \varepsilon\Delta u + r(u)$                                                                                                                   | both                                                | start, boundary                                                                     | thin layers if $\varepsilon$ is small, growth if $r$ amplifies                           | [fm1](https://xserban.github.io/folia/pde-foundation-models/posts/fm1-foundation-models/index.html "Pretraining on many physical systems"), [t1](https://xserban.github.io/folia/thrombosis-ai/posts/t1-five-layers/index.html "Five layers and three shear regimes"), [t3](https://xserban.github.io/folia/thrombosis-ai/posts/t3-physics-in-the-loss/index.html "Using a known law to infer what cannot be measured"), [t7](https://xserban.github.io/folia/thrombosis-ai/posts/t7-applications-2/index.html "The design and choice of a device"), [t9](https://xserban.github.io/folia/thrombosis-ai/posts/t9-coupled-frameworks/index.html "Coupled models")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Navier–Stokes, incompressible    | $u_t + u\cdot\nabla u = -\nabla p/\rho + \nu\Delta u$, $\nabla\cdot u = 0$                                                                                                         | all three                                           | start with $\nabla\cdot u = 0$, velocity or force on the boundary                              | uniqueness for long times is proved in two dimensions, and open in three                 | [cm1](https://xserban.github.io/folia/cardio-modelling/posts/cm1-continuum-foundations/index.html "Simplifications in models of blood flow"), [cm5](https://xserban.github.io/folia/cardio-modelling/posts/cm5-flow-and-fsi/index.html "Blood flow in three dimensions and moving walls"), [pn1](https://xserban.github.io/folia/pinns/posts/pn1-pinn-residuals/index.html "Physics-informed neural networks"), [pn2](https://xserban.github.io/folia/pinns/posts/pn2-neural-operators/index.html "Neural operators"), [pn3](https://xserban.github.io/folia/pinns/posts/pn3-optimisation/index.html "Training of physics-informed networks"), [pn4](https://xserban.github.io/folia/pinns/posts/pn4-hard-constraints/index.html "Built-in constraints, conservation, and symmetry"), [hc5](https://xserban.github.io/folia/pinn-cardio/posts/hc5-aorta-arterial-tree/index.html "The aorta: pressure, narrowing, and wall"), [hc7](https://xserban.github.io/folia/pinn-cardio/posts/hc7-lung-congenital-venous/index.html "The lung, congenital heart disease, and veins"), [fm1](https://xserban.github.io/folia/pde-foundation-models/posts/fm1-foundation-models/index.html "Pretraining on many physical systems"), [fm2](https://xserban.github.io/folia/pde-foundation-models/posts/fm2-adaptation/index.html "Adaptation of a trained model to a new case"), [fm3](https://xserban.github.io/folia/pde-foundation-models/posts/fm3-generative/index.html "Generative models for flow fields"), [t1](https://xserban.github.io/folia/thrombosis-ai/posts/t1-five-layers/index.html "Five layers and three shear regimes"), [t2](https://xserban.github.io/folia/thrombosis-ai/posts/t2-surrogates-operators/index.html "Surrogates and neural operators"), [t5](https://xserban.github.io/folia/thrombosis-ai/posts/t5-fidelity-uncertainty/index.html "Cheap models, and how far to trust them") |
| Korteweg–de Vries                | $u_t + u\,u_x + u_{xxx} = 0$                                                                                                                   | dispersive                                          | start, periodic                                                                     | single humps (solitons) keep their form, other waves spread out. Three derivatives       | [fm1](https://xserban.github.io/folia/pde-foundation-models/posts/fm1-foundation-models/index.html "Pretraining on many physical systems"), [fm2](https://xserban.github.io/folia/pde-foundation-models/posts/fm2-adaptation/index.html "Adaptation of a trained model to a new case"), [pn3](https://xserban.github.io/folia/pinns/posts/pn3-optimisation/index.html "Training of physics-informed networks")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Schrödinger                      | $i\,u_t = -\Delta u + Vu$                                                                                                                   | dispersive                                          | start, boundary                                                                     | complex values. The size $\lVert u\rVert$ stays constant if the boundary values are zero         |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Eikonal                          | $v\,\lvert\nabla t_a\rvert = 1$, arrival time $t_a$                                                                                            | travelling, nonlinear                               | arrival time where the wave starts                                                  | kinks where fronts meet, several weak solutions                                          | [cm8](https://xserban.github.io/folia/cardio-modelling/posts/cm8-numerical-methods/index.html "Numerical methods for blood flow and heart tissue"), [cm11](https://xserban.github.io/folia/cardio-modelling/posts/cm11-electrical-activation/index.html "Electrical activation of the heart"), [hc2](https://xserban.github.io/folia/pinn-cardio/posts/hc2-activation-arrhythmia/index.html "Electrical activation and arrhythmia"), [fm4](https://xserban.github.io/folia/pde-foundation-models/posts/fm4-hybrid-open-problems/index.html "Hybrid solvers")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Stefan                           | heat equation on both sides of an edge that moves with the jump of the heat flow                                           | spreading, moving edge                              | start, boundary, first position of the edge                                         | the region is unknown                                                                    |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |

Named equations, with the lectures in which they occur by name or under another name. The codes pn, fm, and hc belong to the series on physics-informed networks, cm to the modelling of the heart and vessels, and t to thrombosis. Equations without a lecture belong to general knowledge, or are common tests in the literature on networks.

**To remember.** When an equation appears by name in a paper, write down its data as well. The name does not say whether the problem has one stable solution.

#### Research: notes on single equations (research level)

Eikonal equation: several solutions without a jump

On a rod with the arrival time zero at both ends and the speed 1, the equation is $|t_a'| = 1$ with $t_a(0) = t_a(1) = 0$.

The physical solution is $\min(x, 1 - x)$: the wave arrives first from the nearer end. Its negative satisfies the same equation and the same conditions, and so does every zigzag line with the slopes 1 and −1. The kinks have no derivative, but a residual at points almost never hits them. The loss is thus zero for all of these functions.

The right one is selected by the same argument as in Section 8. Add a small diffusion, $|t_a'| - \varepsilon\,t_a'' = 1$, and let $\varepsilon$ approach zero. The limit may have kinks that point upwards, where fronts meet, and none that point downwards. It is called the viscosity solution. A network that is trained with points and a smooth output tends to avoid kinks, which does not replace the condition. A check is easy: inside the region the arrival time must have no local minimum except where a wave is started.

Stefan’s problem: an unknown edge

Ice melts from one side. The temperature satisfies the heat equation in the water, and the edge between water and ice moves.

At the edge the temperature is the melting point. The speed of the edge is proportional to the heat that arrives there minus the heat that leaves on the other side. This is a count of energy, as in Section 7, with the latent heat in the place of the density. In the simplest form the ice is at the melting point and all numbers are scaled to 1. Then $u_t = u_{xx}$ holds for $0 < x < \Theta(t)$, and at the edge $u = 0$ and $\Theta' = -u_x$. So at the edge there are two conditions. One serves the heat equation, and the other determines the position. Written for the total energy, the problem has one equation with a jump, and the weak form finds the edge without following it. Hansen et al. use a version of it as the hardest case in a family of diffusion equations [Hansen et al. 2023, 3.3. Stefan Problem: Discontinuous Nonlinear k(u)], on which they test a method that makes networks conserve the total amount.

Navier–Stokes: exact solutions for tests, and what is known

Two flows are common as tests, because their solution or their forcing is known.

*Taylor–Green vortex* (see also **M5**, section 4). In two dimensions, $u = \big(\sin x\cos y,\,-\cos x\sin y\big)\,e^{-2\nu t}$ with the pressure $p = \tfrac{\rho}{4}\big(\cos 2x + \cos 2y\big)\,e^{-4\nu t}$ is an exact solution with periodic data. Its convective term is balanced by the pressure, and so the velocity decays like heat. The decaying vortex in **pn1** and **pn6** is of this kind. A network that is accurate here has not been tested on a flow in which convection matters.

*Kolmogorov flow.* A fluid in a periodic square is driven by a force $\sin(ky)$. The simple layered flow is a solution for all Reynolds numbers, and for $k$ of 2 or more it is unstable above a critical one. Then the same data at the start, with a tiny disturbance, lead to different later flows. Single values cannot be predicted for long times, and comparisons use averages. The lecture **pn2** uses this flow.

In two dimensions, and for a limited time in three, smooth data lead to exactly one smooth solution. Whether this is so for all times in three dimensions is one of the open problems of mathematics. An estimate of the error in the manner of **M1**, section 5, needs here, in addition, a bound on the slopes of one of the two flows.

Advection with little diffusion, and Schrödinger’s equation

Two further properties are useful when a network is judged.

*Layers.* For $-\varepsilon u'' + c\,u' = f$ with values prescribed at both ends, the solution follows the pure transport problem from the inflow, and then corrects its value in a layer of the thickness $\varepsilon/c$ at the outflow. The value prescribed there determines the height of the layer and little else.

*Conservation.* For Schrödinger’s equation with boundary values of zero or periodic data, multiplying by the complex conjugate of $u$ and integrating shows that $\|u\|$ does not change. For the error of a network that satisfies the conditions at the boundary exactly, this gives the same bound as for transport: $\|e(t)\| \le \|e(0)\| + \int_0^t\|\mathcal R\|\,ds$.

## Summary

A network that is trained on an equation always returns a function. Whether this function means anything depends on the problem, and the lecture has followed this dependence through one rod, one pipe, and one road.

**Three conditions.** A problem is well posed if it has a solution, only one, and if small changes of the data change it little. An insulated heated rod violates the first, a rod without a statement about one end the second, and heat run backwards the third.

**Data.** If a condition is missing, the loss can go to zero, and many solutions remain. Contradictory conditions leave a positive loss and a compromise. A failed training can leave a positive loss too, and so does a jump of a nonlinear law. A wrong condition leaves no trace, unless it contradicts another one.

**Causes from effects.** What an equation smooths cannot be recovered from noisy data without additional knowledge. A part of such an answer is an assumption, and it has to be named.

**Three kinds.** A balance like steady heat conduction needs one condition everywhere on the boundary, and not only fluxes. Spreading needs a start as well, and it has a direction in time. Transport needs values where its paths enter, at the start and at the inflow, and nowhere else.

**Jumps.** In a nonlinear law the speed depends on the value, and smooth profiles can break. The balance over a stretch then gives the speed of the jump, and a further condition selects one of several weak solutions. The mean square of the residual grows as a network approaches such a jump, and in our runs the networks smoothed it, whether the start had the weight 1 or 100.

**The smallest slope.** For steady heat conduction with correct boundary values, the constant between residual and error is one divided by the smallest eigenvalue of the region. What happens at the edges decides its size. In a long vessel whose whole edge is held, the cross-section counts most, at its widest place.

**To remember.** If you remember one line from this lecture, let it be this: count the solutions before you train, because the loss does not.

## Open questions

- **Can a training recognise that several solutions exist?** Repeating it with other starting weights shows some cases. In our pipe with data at the outlet, the ten networks differed by up to 0.37 in the region without information, which is a warning. None of them showed the second pulse, so the comparison does not reveal what is missing.
- **How much of an inverse result comes from the network?** For a penalty, the assumption can be written down. For the smoothness that a network prefers, no generally accepted way exists to state it.
- **Which loss is best for jumps?** Weak forms with an entropy condition were tested mostly in one dimension and for one unknown. For the systems of gas dynamics in three dimensions, even the theory of uniqueness is incomplete.
- **How are data at the outlets of a vessel chosen?** The pressure outside the imaged part is unknown, and it changes with the heartbeat. Its influence on the quantity of interest has to be estimated in each case.

## Check yourself

1.  Which of the three conditions of a well-posed problem fails in each case: (a) the steady rod with an insulated left end and no statement about the right end, (b) the steady rod with insulated ends and a heating of 80 °C, (c) the heating calculated from measured temperatures?
2.  The left end of the rod is insulated, and the right end is held at 0 °C. Find the temperature for $f = 80$ °C. How hot is the left end?
3.  A rod with insulated ends is heated in the left half and cooled in the right half, by $80\cos(\pi x)$ °C. Does a steady temperature exist? Is it unique?
4.  Temperatures are measured with an accuracy of 0.01 °C for each wave, and the heating of 80 °C is calculated from them. How large is the error of the heating for the wave with 3 half-waves, and for the one with 20?
5.  Ten networks with different starting weights are trained on a steady problem. All have a loss close to zero, and their solutions differ by a constant. What was probably forgotten? What does it mean if all ten have the same loss of 2,000 °C² instead?
6.  In a pipe, the water flows from both ends to a drain in the middle. Where does the transport equation need values at the boundary? What changes if it flows from the middle to both ends?
7.  Cars arrive at a queue with a density of 45 per km, on the road of Section 7. How fast does the end of the queue move? How far has it moved after two minutes?
8.  On the same road, the density jumps from 100 cars per km on the left to 20 on the right. Is this jump admissible? What happens instead?
9.  A plate is twice as long as wide, with the width 1 and held edges. Give a limit for the error if the residual is 0.5 °C in the root mean square. Compare it with the limits from the square that fits inside and from the square that surrounds the plate. Which of the two is safe?
10. A network solves $-u'' - 40\,u = f$ with held ends. The same residual as for the plain rod is reached. How much larger can the error be than in the plain rod?
11. A paper solves a nonlinear conservation law with a shock, with the usual loss, and reports that the loss rises when the network is made larger. Is this necessarily a fault in the training?
12. A loss checks only the balance of the cars over many small cells, and the start of the green light is prescribed. Name two functions with the loss zero. What has to be added to the loss?
13. Warm water flows through a pipe with some diffusion, and both ends are held at 0 °C, $-0.1\,u'' + 5\,u' = f$. Let $w$ be the difference of two solutions. Multiply its equation by $w$, and integrate over the pipe. Which part remains, and what does it say about the number of solutions?

Answers

The answers follow in the order of the questions.

1.  1.  The second condition: all curves with slope zero at the left and any level are possible. (b) The first. (c) The third, and the measured temperatures may also belong to no heating of finite size.
2.  $u = 40\,(1 - x^2)$. The slope is zero at the left end, and the value is zero at the right end. The left end has 40 °C.
3.  Yes, since heating and cooling add up to zero. The solution is $u = \frac{80}{\pi^2}\cos(\pi x)$ plus any constant, with the height 8.1 °C. It is unique if the mean or one value is prescribed.
4.  0.9 °C for three half-waves, and 39 °C for twenty, which is half of the heating. [Calculation: Exercise 4: Three half-waves: 0.01 × 88.8 = 0.9 °C; Twenty half-waves: 0.01 × 3,948 = 39 °C, 49% of 80 °C]
5.  Probably only fluxes were prescribed, and no value. A common positive loss suggests a contradiction, for instance a heating that does not balance the prescribed fluxes. A training that fails in the same way each time, or a jump in the solution, has to be excluded.
6.  At both ends, since the water enters there. If it flows outwards, no values are needed at the ends. The values then come from the middle, where the water enters.
7.  The flow is 3,150 cars per hour, and the jump moves at −30 km/h. After two minutes the queue is 1 km longer. [Calculation: Exercise 7: Flow: 45 × 70 = 3,150 cars per hour; Speed: −3,150 ÷ 105 = −30 km/h; 2 minutes: 30 ÷ 30 = 1 km]
8.  No. The density falls in the driving direction, so the paths run out of the jump. The speed of the pattern is −33 km/h on the left and +73 km/h on the right. Between them a fan forms, in which the density falls evenly.
9.  $\lambda_1 = \pi^2(1 + \tfrac14) = 12.3$, so the error is at most 0.041 °C. The inner square, with the side 1, gives 0.026 °C, and the surrounding one, with the side 2, gives 0.11 °C. [Calculation: Exercise 9: π² × (1 + 1/4) = 12.3; 0.5 ÷ 12.3 is at most 0.041 °C; Square of side 1: 0.5 ÷ 19.7 is at most 0.026 °C; Square of side 2: 0.5 ÷ 4.93 is at most 0.11 °C] Only the surrounding one is safe, because a larger region has a larger constant.
10. The eigenvalue closest to 40 is $4\pi^2 = 39.48$. The constant is 1.9 instead of 0.101, so the error can be 19 times as large. [Calculation: Exercise 10: Critical values 9.87, 39.48, 88.83; 40 − 39.48 = 0.52, constant 1.9]
11. No. At the exact jump of a nonlinear law the mean square of the residual is infinite. A larger network can come closer to the jump, and its loss can rise although its error falls. The error should be measured in another way, for instance as the mean absolute difference from a reliable reference solution. A balance over cells is not sufficient alone, because the wrong solutions of Section 8 fulfil it too.
12. The cars that stay, and the fan. All solutions with two jumps have the loss zero as well. The further condition of Section 8 has to be added, by which no path begins at a jump after the start, or a stated small diffusion.
13. The heating cancels, so $-0.1\,w'' + 5\,w' = 0$, and $w$ is zero at both ends. The flow gives $\int_0^1 5\,w'w\,dx = \tfrac52\big(w(1)^2 - w(0)^2\big) = 0$. Integrating the first term by parts leaves $0.1\int_0^1 w'^2\,dx = 0$. So $w$ has no slope, and since it is zero at the ends, it is zero everywhere: there is at most one solution. That one exists follows from the theorem of Lax and Milgram, in the Research part of Section 10.

## Limits of the evidence

- **The examples are constructed.** The rod, the pipe, and the road were chosen because their solutions can be written down. They show mechanisms, and not how often they occur in published work.
- **Our training runs are small.** There were ten networks for each setting, with one architecture, one optimiser, and one number of steps. The weights of the terms were equal, except in one run for the queue. Another choice would change the numbers, and in the problems with many solutions also the answers. The loss of a contradictory problem has a smallest value that we calculated exactly. What the networks return in a region without data, or near a jump, is an observation, and our reasons for it are possible ones. The background lists the conditions of all runs.
- **The mathematics is stated from general knowledge.** Definitions, theorems, and derivations are those of textbooks. Where a source is given in the margin, its text was read. None of the texts that we hold contains Hadamard’s own definition, and the history of the names was not checked.
- **The table of equations is a guide.** It gives the usual form and the usual data. Each lecture or paper may use another sign, another scaling, or other data.
- **Flow rule of the road.** Real traffic does not follow one curve of speed against density, and drivers react with a delay. The example serves the calculation.
- **Few studies of networks at jumps.** The comparison of weak and usual losses comes from one group that tested its own method, on problems in one dimension.

Table of evidence

Each source that carries a statement in the text is listed here with the kind of evidence behind it.

| Statement                                                    | Source                    | Kind of evidence                                    | Extent            |
|:-------------------------------------------------------------|:--------------------------|:----------------------------------------------------|:------------------|
| Boundary conditions, existence, inflow boundary, graph space | Clason 2017               | lecture notes with proofs                           | none              |
| Conservation laws, jumps, entropy, uniqueness                | Bressan 2009              | lecture notes                                       | none              |
| Boundary values of functions with finite slopes              | Chen                      | lecture notes                                       | none              |
| Well-posed and ill-posed problems for PINNs                  | Mishra and Molinaro 2020b | theorems and own tests, preprint                    | linear equations  |
| Limits of the theory at jumps                                | De Ryck and Mishra 2024   | review by authors of many of the theorems, preprint | none              |
| Weak loss with entropy condition                             | De Ryck et al. 2022b      | theorem and own tests, preprint                     | one dimension     |
| Failure at fast transport, gradual training                  | Krishnapriyan et al. 2021 | own tests                                           | simple equations  |
| Layer in Burgers’ equation                                   | Raissi et al. 2017        | methods article                                     | one test          |
| Velocity from a transported dye                              | Raissi et al. 2018        | methods article, preprint                           | simulated data    |
| Boundary data and regularisation in blood flow               | Nolte and Bertoglio 2022  | review                                              | none              |
| Inverse problem of the ECG                                   | Jiang et al. 2024         | methods article                                     | introduction only |
| Stefan problem as a test                                     | Hansen et al. 2023        | methods article                                     | one test          |
| Networks for the rod, the pipe, and the road                 | own runs                  | ten networks for each setting                       | small networks    |

Statements on what a theorem says rest on lecture notes, and statements on networks rest on a few tests.

## Further reading

- **Jumps and conservation laws:** Bressan explains the theory with many drawings, starting from the same cars (Bressan 2009).
- **Weak forms and existence:** Clason’s first chapters contain the theorem of Lax and Milgram with its application to all three kinds of boundary conditions (Clason 2017). Meinlschmidt derives the heat equation with its boundary conditions and then the functional analysis behind it (Meinlschmidt 2022).
- **Spaces and boundary values:** Chen’s notes collect the facts on a few pages (Chen, Sobolev spaces notes).
- **Inverse problems with networks:** Mishra and Molinaro show what can be proved if the problem is only conditionally stable (Mishra and Molinaro 2020b). Nolte and Bertoglio review the inverse problems of blood flow (Nolte and Bertoglio 2022).
- **Networks and jumps:** De Ryck and others explain why the usual loss fails and test a weak form (De Ryck et al. 2022b).

The first lecture on analysis, **M1**, explains how a residual becomes an error if the problem is well posed. These lectures of the other series use the present one most:

- **pn1** uses the constant of the disc, and **pn3** describes what else can fail in training.
- **pn4** builds boundary values into a network.
- **cm3** applies the paths of Sections 5 and 6 to the pulse, and **cm11** and **hc2** use the eikonal equation.
- **cm9** estimates parameters that the data determine only in part.

## References

- Bressan 2009. Hyperbolic Conservation Laws An Illustrated Tutorial. https://bpb-us-e1.wpmucdn.com/sites.psu.edu/dist/c/168431/files/2023/07/clawtut09.pdf
- Chen, Sobolev spaces notes. SOBOLEV SPACES AND ELLIPTIC EQUATIONS. https://webapps.math.uci.edu/~chenlong//226/SobolevSpace.pdf
- Clason 2017. Introduction to Finite Element Methods. https://arxiv.org/abs/1709.08618
- De Ryck and Mishra 2024. Numerical analysis of physics-informed neural networks and related models in physics-informed machine learning. https://arxiv.org/abs/2402.10926
- De Ryck et al. 2022b. wPINNs: Weak Physics informed neural networks for approximating entropy solutions of hyperbolic conservation laws. https://arxiv.org/abs/2207.08483
- Hansen et al. 2023. Learning Physical Models that Can Respect Conservation Laws. https://proceedings.mlr.press/v202/hansen23b/hansen23b.pdf
- Jiang et al. 2024. HyPer-EP: Meta-Learning Hybrid Personalized Models for Cardiac Electrophysiology. https://arxiv.org/abs/2403.15433
- Krishnapriyan et al. 2021. Characterizing possible failure modes in physics-informed neural networks. https://arxiv.org/abs/2109.01050
- Meinlschmidt 2022. A PRIMER ON FUNCTIONAL ANALYTIC METHODS FOR PDES. https://dcn.nat.fau.eu/wp-content/uploads/FAU_lectureNotes_hMeinlschmidt_PDE_sum2021.pdf
- Mishra and Molinaro 2020b. Estimates on the generalization error of Physics Informed Neural Networks (PINNs) for approximating a class of inverse problems for PDEs. https://arxiv.org/abs/2007.01138
- Nolte and Bertoglio 2022. Inverse problems in blood flow modeling: A review. https://pmc.ncbi.nlm.nih.gov/articles/PMC9541505/
- Raissi et al. 2017a. Physics Informed Deep Learning (Part I): Data-driven Solutions of Nonlinear Partial Differential Equations. https://arxiv.org/abs/1711.10561
- Raissi et al. 2018. Hidden Fluid Mechanics: A Navier-Stokes Informed Deep Learning Framework for Assimilating Flow Visualization Data. https://arxiv.org/abs/1808.04327
