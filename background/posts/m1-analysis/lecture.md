# Residuals and errors

Source: https://xserban.github.io/folia/background/posts/m1-analysis/ · Version 0.12 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Clason 2017, Section 1 Variational form of elliptic PDEs], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains what the training loss of a network that solves an equation says about its real error, and what it does not. It follows one heated steel rod, constructed for this purpose, from the first equation to a verdict on a reported residual. No other lecture is needed beforehand. A second lecture, m9, treats the theory of the equations themselves.*

## Introduction

Some neural networks are trained without examples. Their output is inserted into an equation, for instance the equation of the flow in an artery, and the training reduces what is left over. This remainder is called the residual, and its mean square is the training loss. A network of this kind is called a physics-informed neural network, or PINN. At the end, the paper reports a small loss. The reader wants to know something else: how far the velocity, the pressure, or the temperature is from the true solution of the equation. This distance is the *error*.

The two are connected, but they are different quantities, and the connection belongs to the equation and not to the network. In one equation a residual of 1% allows an error of about 1%. In another it allows an error larger than the solution itself. In a third there is no limit at all. This lecture explains how to find out which case one has. It needs first-year mathematics: derivatives, integrals, and systems of two linear equations.

**Running example.** A steel rod, 10 cm long, is heated evenly along its length by an electric current. Both ends are held at 0 °C by ice water. After some minutes the temperature no longer changes, and it is highest in the middle, with 10 °C. Instead of a solver, a network has calculated the temperature along the rod, and a report says: “The root mean square of the residual is 1% of the heating.” How wrong can the temperature be?

For the plain rod the answer is less than 0.1 °C in the root mean square. If the rod also produces more heat where it is warmer, the same sentence allows 11 °C, or 800 °C. If the calculation runs backwards in time, it allows any error. We constructed the rod, its variants, and the report. All their numbers are our own calculations.

**Outline.** The background introduces the rod and its equation. Section 1 treats the size of a function, which can be measured in several ways that disagree. Section 2 derives the equation that the error obeys. Section 3 explains the weak form, which needs one derivative less. Section 4 gives the constant between residual and error for several equations. Section 5 follows errors in time, and Section 6 treats equations for which no such constant exists. Section 7 turns to nonlinear equations. Section 8 asks which part of the residual matters for the quantity of interest, and Section 9 uses the same idea to calculate gradients through a solver. Section 10 compares the losses that follow from all this, lists what to check in a paper, and returns to the report.

**To remember.** A training loss measures how well an equation is satisfied. To learn how good the solution is, one also needs to know how this equation turns a residual into an error.

## Background: a heated rod

**In short.** In a rod that is heated evenly and cooled at both ends, the temperature forms a parabola. The equation says that the curvature of the temperature equals the heating. Sine waves are the natural building blocks of this equation, because the second derivative of a sine is the same sine, multiplied by a number that grows with the square of the number of half-waves.

### The balance of heat

Heat flows from warm to cold, and the flow is proportional to the slope of the temperature. In a steady state, the heat that is produced in a short piece of the rod has to leave through its two ends. The slope on the right side of the piece must therefore differ from the slope on the left side, and the difference is proportional to the heat produced between them. The change of the slope is the second derivative. Where heat is produced, the slope falls from left to right, as on the way over a hill, so the second derivative is negative. This is the reason for the minus sign in the equation

$$
-u''(x) = f(x), \qquad u(0) = u(1) = 0 .
$$

Here $u$ is the temperature, $x$ is the position as a fraction of the length, from 0 at the left end to 1 at the right end, and $f$ is the heating. The two statements about the ends are the *boundary conditions*.

The heating is given in a scaled form, as a temperature: the power per volume, multiplied by the square of the length, and divided by the conductivity of the steel. In our rod it is the same everywhere, $f = 80$ °C. The solution is a parabola,

> **Calculation.** The rod in scaled units: Heating: 0.4 W/cm³ = 400,000 W/m³; Times length squared, divided by the conductivity: 400,000 × 0.1² ÷ 50 = 80 °C; Temperature in the middle: 40 × 0.5 × 0.5 = 10 °C; Total power for a cross-section of 1 cm²: 0.4 W/cm³ × 10 cm³ = 4 W

$$
u(x) = 40\,x(1-x),
$$

with 10 °C in the middle and a mean of 6.7 °C. Its slope is 40 °C per length at the left end, zero in the middle, and −40 at the right end. Inserting it is easy: the second derivative is −80 everywhere.

The same equation describes a fluid that is pressed slowly through a flat channel. The velocity takes the place of the temperature, and the pressure gradient that of the heating. The artery of the lecture **pn1** follows its round version.

### Linear equations

The equation is linear: if two heatings are added, the two temperatures are added. Twice the heating gives twice the temperature. Most of this lecture uses this property, and Section 7 shows what happens without it.

### Waves

The functions $\sin(k\pi x)$, with $k = 1, 2, 3, \ldots$, are zero at both ends and have $k$ half-waves along the rod. We call them waves, although nothing moves. The second derivative of such a wave is the wave itself times a number,

$$
-\big(\sin k\pi x\big)'' = (k\pi)^2 \sin k\pi x .
$$

The number is about 10 for one half-wave, 89 for three, and 987 for ten. A heating in the shape of one of these waves thus gives a temperature of the same shape, divided by this number. Every temperature that is zero at the ends can be written as a sum of such waves, so for a linear equation it is enough to understand each wave.

**To remember.** The equation of the rod turns a wave with $k$ half-waves into the same wave times $(k\pi)^2$. Going from the heating to the temperature, short waves are divided by a large number and almost disappear.

## 1. The size of a function

**In short.** A function has no single size. Its largest value, its typical value, and its typical slope are three measures, and they can disagree strongly. A fine ripple can change the temperature by 1% and its second derivative by almost 90%. A training loss measures the typical value of the residual, and it knows the residual only at the chosen points.

The statement “the residual is small” needs a measure of size. Residual and error are functions, with a value at each point of the rod, and a measure condenses them into one number.

### Three measures

The *largest value* of $|v(x)|$ over the rod is the strictest measure. One bad point is enough to make it large.

The root mean square is the typical value. The function is squared, averaged over the rod, and the square root is taken:

$$
\|v\| = \Big(\int_0^1 v(x)^2\,dx\Big)^{1/2} .
$$

In this lecture, $\|v\|$ always means this number. Books call it the *$L^2$ norm*. The word norm stands for any measure of size that obeys a few simple rules, listed in the box below.

The *root mean square of the slope*, $\|v'\|$, says how steep the function typically is. It matters if the wanted quantity depends on a slope, such as the heat that leaves the rod or the friction of blood at the wall of an artery.

**A ripple on the temperature.** Add to the temperature of the rod a ripple of ten half-waves with a height of 0.1 °C. In the root mean square, the temperature changes by 1.0% of its size, the slope by 9.6%, and the second derivative by 87%. With one half-wave of the same height, all three changes are about 1%. A paper could call the first function accurate to 1% or wrong by 87%, and both statements would be correct. Figure 1 shows the three functions.

> **Calculation.** A ripple of 0.1 °C with ten half-waves, root mean square: Temperature: 0.1 ÷ √2 = 0.071 °C, divided by 7.30 °C = 1.0%; Slope: 10π × 0.071 = 2.22 °C per length, divided by 23.1 = 9.6%; Second derivative: (10π)² × 0.071 = 69.8 °C, divided by 80 = 87%

> **Calculation.** The same height with one half-wave: Temperature: 1.0%; Slope: π × 0.071 = 0.22 °C per length, divided by 23.1 = 1.0%; Second derivative: π² × 0.071 = 0.70 °C, divided by 80 = 0.9%

**Figure 1.** A ripple that is invisible in the temperature dominates the second derivative. The three panels show the exact rod and the rod with a ripple of 0.1 °C: the temperature, its slope, and its second derivative with the opposite sign, which should equal the heating of 80 °C. *Try:* change the number of half-waves, and compare the three percentages. *Simplified:* the ripple is a pure sine.

Each derivative multiplies a wave with $k$ half-waves by $k\pi$. This is the reason why the measures disagree, and why no choice among them is the right one in general. The quantity that is needed decides.

**To remember.** “Small” has no meaning without the measure. Ask whether a reported number is the largest or the typical value, whether it concerns the function or its slope, and what it was divided by.

### The loss as an average over points

A network is not checked everywhere. The residual is calculated at $N$ points, the collocation points, and the loss is the mean of its squares there. The square root of the loss is therefore an estimate of $\|\mathcal R\|$, where $\mathcal R$ denotes the residual. Two things can go wrong.

**Chance.** With points drawn at random, the estimate scatters. The scatter falls with the square root of the number of points. For a residual in the shape of a wave, 100 random points give its root mean square with an uncertainty of about 3.5%. This is usually harmless. If the residual is large only in a narrow zone, the scatter is much larger, and a few points may miss the zone altogether.

> **Calculation.** Scatter of a loss from 100 random points, for a residual in the shape of a wave: The square of a sine has the mean 1/2 and the standard deviation 1/√8 = 0.354; Relative scatter of the mean over 100 points: 0.354 ÷ 0.5 ÷ √100 = 7%; Of its square root: half of this, 3.5%

**Blindness.** The loss says nothing about the residual between the points. A flexible network can make the residual small at the points and leave it large elsewhere, above all if the points stay the same during the training. The wave $\sin(N\pi x)$, for instance, is zero at each of the points $0, 1/N, 2/N, \ldots, 1$.

**A residual that the points miss.** Suppose that the residual of a network is $80\sin^2(10\pi x)$ °C. It is zero at the eleven points 0, 0.1, 0.2, up to 1, and it reaches 80 °C half-way between them. A loss at these eleven points is exactly zero. The root mean square over the whole rod is 49 °C, and the temperature is too high by 5 °C in the middle. In Figure 2 the points can be moved.

> **Calculation.** A residual of 80 sin²(10πx): At the points 0, 0.1, 0.2, …, 1 the sine is zero; Root mean square over the rod: 80 × √(3/8) = 49 °C; Its mean is 40 °C, half of the heating, and the ripple round the mean hardly counts; Error in the middle: 40 ÷ 8 = 5.0 °C

**Figure 2.** A residual that vanishes at the points is invisible to the loss. Above, the residual and the points at which it is evaluated. Below, the exact temperature and the temperature that this residual produces. *Try:* move the points by half a distance, or draw them at random. *Simplified:* the residual is chosen for this purpose. A network that is trained on fixed points can come close to it, but rarely this regularly.

New random points in every step remove this particular blindness, because a residual cannot avoid points that it does not know. Independent points that were not used in the training show whether the problem exists, if they are dense enough for the narrowest place where the residual is large. A network whose temperature has a bend as sharp as 0.00001 of the length can be wrong by 5 °C in the middle, and 10,000 random points miss the bend with a probability of 90%.

> **Calculation.** A sharp bend between random points: Error: a tent of 5 °C in the middle, rounded over a zone of 10⁻⁵ of the length. Elsewhere the residual is zero; Probability that 10,000 random points all miss the zone: (1 − 10⁻⁵)^10,000 = 0.90

**To remember.** The loss is the residual at the points, and not the residual. Evaluate the residual again at new and denser points before drawing any conclusion from it, and look separately at sharp bends and concentrated sources.

The family of norms and its rules

The measures of this section belong to one family, and every member obeys the same three rules.

For a number $p \ge 1$, the *$L^p$ norm* is $\big(\int |v|^p\,dx\big)^{1/p}$. The case $p = 1$ is the mean absolute value on an interval of length 1, $p = 2$ gives the root mean square there, and for growing $p$ the value approaches the largest value of $|v|$, which is written $L^\infty$. The functions with a finite value form an $L^p$ space. Two functions that differ only at single points count as the same.

Every norm obeys three rules:

- It is zero only for the zero function.
- Twice the function has twice the size.
- The size of a sum is at most the sum of the sizes (*triangle inequality*).

The measure $\|v'\|$ breaks the first rule for constant functions, unless the value at an end is fixed.

On an interval of length 1, the $L^2$ norm and the root mean square are equal. In general, the $L^2$ norm is the root mean square times the square root of the length, the area, or the volume. On an interval of length 2, the residual $\sin(\pi x)$ has the $L^2$ norm 1 and the root mean square 0.71. A loss is a mean, so its root is the root mean square. A theorem usually contains the $L^2$ norm.

> **Calculation.** Residual sin(πx) on an interval of length 2: Integral of the square: 1, so its L² norm is 1; Mean of the square: 1 ÷ 2, so its root mean square is 0.707

Before inserting a loss into a bound from a book, check whether both are means or both are integrals.

Two inequalities for the integral of a product

Two standard inequalities limit the integral of a product by the sizes of its factors, and the later sections use both.

The Cauchy–Schwarz inequality says that

$$
\Big|\int_0^1 v\,w\,dx\Big| \le \|v\|\,\|w\| .
$$

Equality holds only if one function is a multiple of the other. The Hölder inequality generalises it to

$$
\int |v\,w| \le \Big(\int |v|^p\Big)^{1/p}\Big(\int |w|^q\Big)^{1/q}, \qquad \frac1p + \frac1q = 1 ,
$$

for $p$ and $q$ larger than 1. It also holds for $p = 1$ with the largest value of $|w|$, and for sums in place of integrals.

The integral of a product is at most the product of the sizes, if the two measures belong together as above.

## 2. The equation of the error

**In short.** For a linear equation, the error obeys the same equation as the solution, with the residual in the place of the heating. A network with a residual has solved a slightly different problem exactly: the same rod with some additional heating. In the rod, additional heating of one sign over a long stretch causes a large error, and heating that alternates quickly with cooling has almost no effect. An error at the ends is not visible in the residual at all.

### The residual as additional heating

The network returns a temperature $u_\theta(x)$, where $\theta$ stands for its weights. Insert it into the equation and collect what is left over:

$$
\mathcal R(x) = -u_\theta''(x) - f(x) .
$$

This is the residual. It can be read without any theory. Solved for the second derivative, the line says $-u_\theta'' = f + \mathcal R$. The network’s temperature is therefore the *exact* temperature of a rod that is heated by $f + \mathcal R$ instead of $f$. Where $\mathcal R$ is positive, this other rod receives too much heat, and where it is negative, too little.

The true temperature satisfies $-u'' = f$. Subtract this from $-u_\theta'' = f + \mathcal R$. The heating cancels, and for the error $e = u_\theta - u$ there remains

$$
-e''(x) = \mathcal R(x), \qquad e(0) = u_\theta(0), \qquad e(1) = u_\theta(1) .
$$

The error obeys the same equation as the temperature, with the residual as its source. At the ends it equals whatever the network wrongly returns there. This one line carries the rest of the lecture. It was obtained by subtraction, which needs a linear equation and nothing else. The lecture **pn1** uses it for the flow in an artery, where the residual is defined with the opposite sign.

**A network for the rod.** Suppose that the network returns the curve $10\sin(\pi x)$ °C. It is correct at the ends and in the middle, and it looks almost like the parabola. Its residual is +18.7 °C in the middle and −80 °C at the ends. In the root mean square it is 34.9 °C, or 44% of the heating. Yet the temperature is wrong by at most 0.56 °C, and by 0.36 °C in the root mean square, which is 4.9%. The missing heat near the ends and the surplus in the middle compensate each other to a large part.

> **Calculation.** The curve 10 sin(πx) in the equation of the rod: Minus its second derivative: 10π² sin(πx) = 98.7 sin(πx); Residual in the middle: 98.7 − 80 = 18.7 °C, at the ends: −80 °C; Root mean square of the residual: 34.9 °C, divided by 80 = 44%; Largest error: 0.56 °C at 15% of the length; Root mean square of the error: 0.36 °C, divided by 7.30 = 4.9%

A large residual thus does not prove a large error. The next step shows when a small one hides a large error.

### Long and short waves

Take an error in the shape of a wave with $k$ half-waves and the height $a$. By the rule of the background, its residual has the same shape and the height $(k\pi)^2 a$. The table reads this rule in both directions.

> **Calculation.** Error and residual of a wave with k half-waves: The residual is (kπ)² times the error; k = 1: 9.87 × 0.1 °C = 0.99 °C, and 0.8 ÷ 9.87 = 0.081 °C; k = 3: 88.8 × 0.1 °C = 8.9 °C, and 0.8 ÷ 88.8 = 0.0090 °C; k = 10: 987 × 0.1 °C = 99 °C, and 0.8 ÷ 987 = 0.00081 °C

| Half-waves $k$ | Residual of an error of 0.1 °C | Error behind a residual of 0.8 °C |
|-------------------:|-------------------------------:|----------------------------------:|
|                  1 |                        0.99 °C |                          0.081 °C |
|                  3 |                         8.9 °C |                         0.0090 °C |
|                 10 |                          99 °C |                        0.00081 °C |

Heights of error and residual for three waves in the rod.

The same error can have residuals that differ by a factor of 100, and the same residual can come from errors that differ by a factor of 100. The reason is the additional heating. Ten narrow zones, alternately heated and cooled, exchange their heat over short distances, and hardly any temperature builds up. One wide zone has to send its surplus to the ends of the rod, and for this it has to become warm. Figure 3 shows both cases.

**Figure 3.** The same residual gives a large error as a long wave and a small one as a short wave. Above, the residual, which acts as additional heating where it is positive and as cooling where it is negative. Below, the error that it causes. *Try:* increase the number of half-waves. Then keep the error fixed instead, and watch the residual. *Simplified:* pure waves that are zero at the ends.

This has a consequence for training. A loss made of squared residuals weighs an error in the tenth wave 100 times more heavily than an error of the same height in the first wave, and squared 10,000 times. As far as the loss is concerned, the smooth errors are the least urgent, although at equal height they falsify the temperature just as much. The lecture **pn3** describes how slow this makes the training (section 1), and a tendency of networks that works in the opposite direction, their difficulty with fine detail (section 4).

**To remember.** For a linear equation, the error solves the same equation with the residual as its source. In the plain rod, the smoothest shape hides the largest error behind a given residual.

### Errors at the ends

Suppose that the network returns a temperature that is too high by 0.5 °C everywhere. Its second derivative is correct, and the residual is zero at every point. The error is 0.5 °C at every point. Only the values at the ends, $u_\theta(0)$ and $u_\theta(1)$, reveal it. In the plain rod, wrong end values add a straight line to the error, from $e(0)$ at the left to $e(1)$ at the right. In other equations they add another curve, whose residual is zero as well. In both cases the residual says nothing about this part.

A loss therefore needs a second part for the boundary conditions, the boundary loss, or the network has to be built such that it satisfies them exactly. For a statement about the error both parts have to be known. Section 4 puts them together.

**To remember.** A residual of zero and a wrong solution go together if the boundary values are wrong. Ask for the error at the boundary separately.

### The error from a second calculation

The equation of the error can also be used directly. All its data are known: the residual comes from the network, and so do the values at the ends. Anyone who can solve the equation can thus calculate the error without knowing the true solution, and subtract it.

**A rough solver for the error.** For the curve $10\sin(\pi x)$, we solved $-e'' = \mathcal R$ with only ten cells along the rod. At 10% of the length this gives an error of −0.48 °C, and the true error is −0.51 °C. After subtraction, the largest error at the nine inner points falls from 0.52 to 0.08 °C.

> **Calculation.** The error of the curve from a solver with ten cells: At 10% of the length: computed −0.484 °C, exact −0.510 °C; Largest remaining error at the nine inner points after the correction: 0.08 °C, against 0.52 °C before

This needs a solver, and then one can ask why the network was used. It is still useful as a test: a rough and fast solution for the error shows whether the error is 0.1 °C or 10 °C. A number for the error that is calculated from the residual, without the true solution, is called an *a posteriori* estimate. The estimate of this example can only be as good as its solver, and a residual that is finer than the cells is lost. Section 4 gives estimates that need a constant instead of a solver.

**To remember.** If a linear equation has exactly one solution, the residual and the boundary errors determine the error completely. A rough second solution with the residual as source tells its order of magnitude, if the rough solver is reliable for this equation. Section 4 shows a case in which it is not.

## 3. The weak form

**In short.** The equation can be tested in another way: multiply it by a test function, and compare two integrals instead of two values at a point. Integration by parts moves one derivative from the temperature to the test function. The temperature then needs only a slope and no second derivative, so kinks and joints between two metals are allowed. For some equations, such as that of the plain rod, the solution also has the smallest energy, which gives a further kind of loss.

The equation compares the second derivative with the heating at every point. This is called the strong form. It fails at a kink, where no second derivative exists, and kinks are common: a thin heating wire, a joint between two metals, the edge of a stent. The weak form avoids the second derivative. Books also call it the *variational form*.

### One line with integration by parts

Choose a function $v(x)$ that is zero at both ends, for example one of the waves. It is called a test function. Multiply the equation by it and integrate over the rod:

$$
-\int_0^1 u''\,v\,dx = \int_0^1 f\,v\,dx .
$$

The left side can be changed with the product rule. The derivative of the product $u'v$ is

$$
(u'v)' = u''v + u'v' .
$$

Integrate both sides from 0 to 1. The integral of a derivative is the difference of the end values, so the left side becomes $u'(1)v(1) - u'(0)v(0)$. This is zero, because $v$ vanishes at both ends. There remains

$$
0 = \int_0^1 u''v\,dx + \int_0^1 u'v'\,dx, \qquad\text{or}\qquad -\int_0^1 u''v\,dx = \int_0^1 u'v'\,dx .
$$

This step is integration by parts. One derivative has moved from $u$ to $v$, the sign has changed, and a term at the ends has appeared that is zero here. The weak form of the rod is

$$
\int_0^1 u'v'\,dx = \int_0^1 f\,v\,dx \qquad\text{for every test function } v .
$$

The words “for every” are essential. One test function gives one number on each side, and many functions could satisfy this one balance. Only all test functions together replace the equation at every point.

**The balance in numbers.** With the test function $\sin(\pi x)$, the right side is 50.9 for the heating of 80 °C. The left side is also 50.9 for the exact temperature, and 49.3 for the curve $10\sin(\pi x)$. The difference of −1.6 is the *weak residual* of this curve for this test function. It is the same as the integral of $\mathcal R\,v$, a weighted mean of the residual instead of its value at a point.

> **Calculation.** Both sides of the weak form for v = sin(πx): Right side: 80 × 2 ÷ π = 50.9; Left side for the exact temperature: 50.9; Left side for the curve 10 sin(πx): 10π² ÷ 2 = 49.3; Difference: −1.6, which is also the integral of the residual times v

### One derivative less

Concentrate the heating in a thin wire across the middle of the rod, with the same total power. Away from the wire nothing is heated, so the temperature consists of two straight lines. They meet in the middle at 20 °C, twice as warm as before, because the heat now has the longest way to the ends. At the wire the slope jumps from +40 to −40 °C per length, and there is no second derivative.

> **Calculation.** The same power in a thin wire in the middle: Half of the heat flows to each end, so the slope is 80 ÷ 2 = 40 °C per length; Temperature in the middle: 40 × 0.5 = 20 °C

Now evaluate the strong form at points that do not lie on the wire. The second derivative of the two straight lines is zero, the heating there is zero, and the residual is zero. The same holds for a rod that is 0 °C everywhere: it has no curvature either. At these points, the loss cannot distinguish the hot rod from the cold one, and both have the loss zero. Random points do not help, because they practically never lie on a thin wire.

The weak form does distinguish them. Only the short piece with the wire contributes to the right side, $\int f v\,dx$. The heating in this piece adds up to 80, and $v$ hardly changes across it. For a thin wire the right side is therefore 80 times the value of $v$ in the middle. Take the test function that rises in a straight line from 0 at the ends to 1 in the middle. Then the right side is 80. For the correct temperature, the left side is also 80, and for the cold rod it is 0.

This holds only if the integral on the right side includes the wire. For a wire as wide as a thousandth of the rod, a sum over the middles of 100 equal cells has no point in it. The right side is then calculated as 0, and the cold rod passes again. Figure 4 compares the two rods in both forms.

> **Calculation.** A wire between the points of an integral: Wire from 0.4995 to 0.5005, 100 equal cells; The nearest middles of cells are 0.495 and 0.505, so the sum is 0 instead of 80

**Figure 4.** The loss at points calls a cold rod correct, and the weak balance does not. The rod is heated by a thin wire in the middle. The solid line is a temperature that consists of two straight lines, and the dashed line is the exact one. *Try:* change the temperature at the wire. The residual at the points stays zero, while the weak balance is satisfied only at 20 °C. *Simplified:* one test function, and a wire without thickness.

A network with smooth activation functions has no exact kink. It can only bend sharply, and there its second derivative is very large. The strong loss punishes this, unless no point lies nearby.

A similar case is a joint between two metals, which conduct heat differently. Let the left half have the conductivity 1 and the right half the conductivity 4, hold the ends at 0 and 100 °C, and heat nothing. The same flow of heat passes through both halves, and the flow is conductivity times slope. The slope is therefore 160 °C per length on the left and 40 on the right, and the joint has 80 °C. In the strong form, the equal flow at the joint is an extra condition, an interface condition, which somebody has to write down. In the weak form, $\int K u'v'\,dx = \int f v\,dx$ with the conductivity $K(x)$, it is contained. Every solution of the weak form satisfies it, as integration by parts on each half shows.

> **Calculation.** Two metals, conductivities 1 and 4, ends at 0 and 100 °C: The same flow passes both halves: 1 × slope₁ = 4 × slope₂; slope₁ × 0.5 + slope₂ × 0.5 = 100, so slope₁ = 160 and slope₂ = 40 °C per length; Temperature at the joint: 160 × 0.5 = 80 °C

**To remember.** The weak form admits solutions with kinks. A weak loss recognises them if its test functions and its integrals resolve the place of the kink. With the strong form, a concentrated source or a jump in the material needs an extra condition at its place.

### Other equations, and the boundary

Most linear equations can be treated in the same way: multiply by a test function, integrate by parts, and compare two numbers, one from the unknown and one from the source. In three dimensions the slope becomes the gradient, and the term at the ends becomes an integral over the surface.

The two kinds of boundary conditions enter in different ways. A prescribed temperature is imposed on the candidates: only functions with the correct end values are admitted, and the test functions are zero there. A prescribed flow of heat is not imposed on the candidates. It enters through the balance itself.

**An insulated end.** Let the left end stay at 0 °C, and let the right end be insulated, so that no heat leaves there. The parabola $40x(1-x)$ still has the residual zero at every point inside, but it is wrong, because its slope at the right end is −40 and not zero. Test it with $v = x$, which is zero at the left end only. The left side of the weak form is $\int u'\,dx = u(1) - u(0) = 0$, and the right side is $80 \times \tfrac12 = 40$. The weak form rejects the parabola. The correct temperature is $40x(2-x)$, with 40 °C at the right end, and both sides are 40.

> **Calculation.** The rod with an insulated right end, tested with v = x: Right side: 80 × 1/2 = 40; Parabola 40x(1 − x): u(1) − u(0) = 0, so 40 are missing; Correct temperature 40x(2 − x): second derivative −80, slope at the right end 0, u(1) − u(0) = 40

This is no accident of one test function. At an insulated end, no condition is imposed on $u$ or $v$. Integration by parts then leaves the term $u'(1)v(1)$. The weak form does not contain it, and it must hold also for test functions with $v(1) = 1$. This is possible only if $u'(1) = 0$, so the solution satisfies the condition without being told.

The general form in symbols

Books and finite element programs write the weak form of a linear equation with two letters.

$$
a(u, v) = F(v) \qquad\text{for every test function } v .
$$

The left side $a(u,v)$ contains the unknown and the test function, for the plain rod $\int u'v'\,dx$. It is linear in each of the two. The right side $F(v)$ contains the known source, here $\int f v\,dx$. With self-heating (Section 4), the left side is $\int u'v'\,dx - \gamma\int u\,v\,dx$, and the right side remains.

To read a weak form in a paper, look first for the part with the unknown, which is $a$, and then for the part without it, which is $F$.

Insulated ends and prescribed values in the weak form

Two standard cases show how the boundary conditions change the formulas.

**A prescribed flow.** Let $u(0) = 0$, and let the slope at the right end be given, $u'(1) = g$. The test functions are zero on the left only, and

$$
\int_0^1 u'v'\,dx = \int_0^1 f\,v\,dx + g\,v(1) .
$$

The insulated end is the case $g = 0$. A prescribed slope is a Neumann condition, and a prescribed value is a Dirichlet condition. Since the first is contained in the weak form and the second has to be imposed on the candidates, books call the second kind essential and the first natural [Clason 2017, Section 1 Variational form of elliptic PDEs].

**A prescribed value.** Let $u(1) = \alpha$ instead. Choose any function with the correct end values, here $\alpha x$, and write $u = \alpha x + w$. With the letters $a$ and $F$ of the box on the general form, the unknown $w$ is zero at both ends and satisfies

$$
a(w, v) = F(v) - a(\alpha x, v) .
$$

The chosen function is called a lift. Networks use the same idea: $\alpha x + x(1-x)N_\theta(x)$ has the correct end values for every network $N_\theta$, and the boundary loss disappears.

A prescribed value belongs into the candidates, and a prescribed flow belongs into the balance.

### The choice of test functions

A computer needs finitely many test functions. Three choices are common.

- **Peaks.** A very narrow test function round a point gives the value of the residual at this point. The ordinary loss of a PINN can thus be seen as a balance before the integration by parts, with the second derivative still in it, whose test functions are infinitely narrow peaks at the collocation points [Kharazmi et al. 2020, Section 1 Introduction].
- **Waves or tents.** With nine waves as test functions, the equation becomes nine balances, one for each wave. Finite element programs use tents, which rise from zero to one and fall to zero over two neighbouring cells. If the candidates are sums of the same functions, the balances are a system of linear equations with one unknown for each function.
- **Polynomials for a network.** The candidate is a network, and the test functions are for instance polynomials on parts of the domain. This is called a variational PINN.

The last choice lowers the number of derivatives that the training has to calculate, and it has a price. The integrals have to be approximated, and finitely many test functions leave out a part of the equation [Kharazmi et al. 2020, Section 2 hp -Variational Physics-Informed Neural Network ( hp -VPINN)]. An example is a weak loss for the plain rod with the first five waves as test functions. An error of 1 °C in the shape of the sixth wave has a residual of 355 °C, and all five balances are satisfied exactly.

> **Calculation.** An error in the sixth wave: Its residual: (6π)² × 1 °C = 355 °C; The integral of the sixth wave times any of the first five is zero, so the weak loss is zero

**To remember.** A weak loss sees only what its test functions can see. Ask how many there are, how fine they are, and how the integrals are calculated.

### The energy

For the rod there is a second route without second derivatives. Define for every temperature curve $w$ with the correct end values the number

$$
E(w) = \tfrac12\int_0^1 w'(x)^2\,dx - \int_0^1 f(x)\,w(x)\,dx .
$$

It is called the *energy*, because the same expression describes the energy of a stretched string under a load. Among all curves with the correct end values, the solution of the equation has the smallest energy. This follows by expanding the square. Let $w = u + e$, where $e$ is zero at the ends. Then $\tfrac12(u' + e')^2 = \tfrac12u'^2 + u'e' + \tfrac12e'^2$. The terms with a single $e$ are $\int u'e'\,dx - \int f e\,dx$. This is the weak form of $u$ with the test function $e$, so the difference is zero. There remains

$$
E(u + e) - E(u) = \tfrac12\,\|e'\|^2 .
$$

The surplus of energy is half the mean square of the slope error. For the curve $10\sin(\pi x)$ it is 4.1, the difference between −262.6 and −266.7.

> **Calculation.** Energy of the exact temperature and of the curve 10 sin(πx): Exact: −½ × 80 × mean temperature 6.667 = −266.7; Curve: 25π² − 1,600 ÷ π = −262.6; Difference: 4.1; Half the mean square of the slope error: ½ × 2.87² = 4.1

A network can therefore be trained by lowering the energy. This is the deep Ritz method. The loss needs first derivatives only, and its surplus over the minimum measures the slope of the error. Four conditions limit it:

- The minimum of the energy is not zero, and its value is unknown. The loss of −262.6 does not tell that −266.7 was possible.
- The integrals must be accurate. If they are estimated from points, the small difference between two energies can disappear: with 100 random points, the energy of the exact temperature scatters by about 48. [Calculation: The energy from 100 random points: For the exact temperature, ½u′² − 80u = 800 × (1 − 8x + 8x²), with the mean −266.7 and the standard deviation 477; Divided by √100: 48, against the surplus of 4.1 of the curve 10 sin(πx)] At fixed points, a network can even be flat at every point and rise between them, and the calculated energy then has no lower limit.
- The end values must be correct. A curve with wrong ends can have less energy than the solution. The authors of the method add a penalty with a weight of 500 [E and Yu 2017, Section 3.1 The Poisson equation in two dimension] for this purpose in one example.
- The equation must have such an energy. The left side of the weak form may not change when $u$ and $v$ are exchanged, and it must be positive if both are the same function, other than zero. Transport by a flowing liquid breaks the first requirement, and strong self-heating (Section 4) the second.

**To remember.** For an equation that has one, the energy is a loss with first derivatives that measures the error of the slope. It requires correct boundary values and accurate integrals, and its smallest value is not known in advance.

#### Research: the conditions behind the weak form (research level)

Kinks, existence, and energies each have precise conditions, and a counterexample shows for each what happens without them. The spaces of functions behind them, and the proof that a solution exists, belong to the second lecture on analysis, **m9**. In the boxes, $a(u, v)$ is the left side of the weak form, which contains the unknown and the test function, for the plain rod $\int u'v'\,dx$. The right side $F(v)$ contains the known source, for the plain rod $\int f\,v\,dx$.

Derivatives of kinks, and point sources

A function with a kink has a derivative in a weaker sense, which is defined through integration by parts.

A function $g$ is the weak derivative of $v$ if $\int g\,\psi\,dx = -\int v\,\psi'\,dx$ for every smooth $\psi$ that vanishes near the ends. Where $v$ has an ordinary continuous derivative, both agree. The function $|x - \tfrac12|$ has the weak derivative −1 on the left and +1 on the right. What happens at the single point $\tfrac12$ does not matter for the integral.

This jump from −1 to +1 has itself no weak derivative that is a function. Inserting it in the definition gives $2\psi(\tfrac12)$, twice the value of the test function in the middle. The rule “take the value at the point $y$” is called the Dirac delta $\delta_y$. The wire of this section is the source $80\,\delta_{1/2}$.

In one dimension this source is harmless, because the value of a function that is zero at the ends is limited by its slope,

$$
|v(y)| \le \sqrt{y(1-y)}\;\|v'\| .
$$

In two and three dimensions it is not. On a disc of radius 1, the function that is 1 up to the radius $r_0$ and then falls like $\ln(1/r)/\ln(1/r_0)$ to zero at the edge has the value 1 in the centre, and the integral of its squared gradient is $2\pi/\ln(1/r_0)$, which tends to zero for small $r_0$. A value at a point is then not limited by the gradient, and the weak form of this section cannot take a point source.

A point source fits into the weak form in one dimension. In two or three dimensions, spread it over a small region or use another formulation.

When the weak form has exactly one solution

A theorem named after Lax and Milgram gives sufficient conditions, and a small example shows what happens without them.

Let $\|v\|_V$ be a measure that contains the slope, here $\|v'\|$. The Lax–Milgram theorem (Clason 2017) requires that

- $a(v, v) \ge c\,\|v\|_V^2$ with a number $c > 0$, which is called coercivity,
- $a(v, w) \le C'\,\|v\|_V\,\|w\|_V$ with some number $C'$,
- the source satisfies $F(v) \le C''\,\|v\|_V$.

Then there is exactly one solution, and its size is at most the smallest possible $C''$ divided by $c$. For the rod, $a(v,v) = \|v'\|^2$, so $c = C' = 1$.

The first condition cannot simply be dropped. For the equation $-u'' - \pi^2 u = f$, the wave $\sin(\pi x)$ satisfies $a(u, v) = 0$ for every test function. It can be added to any solution, so there is never exactly one. The condition is sufficient, and Section 4 shows an equation that violates it and still has exactly one solution with a good constant.

If $a(v,v)$ is at least a fixed positive multiple of the squared slope, the weak form has exactly one solution, and this multiple enters the constant between residual and error.

The Galerkin method and its error

The Galerkin solution leaves a residual that its own test functions cannot see, and for the rod this makes it the best candidate available.

A method whose candidates are sums of its own test functions is a Galerkin method. If the two sets differ, as in a variational PINN, it is a Petrov–Galerkin method. Let $V_h$ be the set of candidates, which is also the set of test functions, and let $u_h$ be the solution in this set. Subtracting $a(u_h, v) = F(v)$ from $a(u, v) = F(v)$ gives $a(u - u_h, v) = 0$ for every $v$ in $V_h$. This is Galerkin orthogonality. If $a$ is symmetric and coercive, it follows that $u_h$ has the smallest error among all candidates in $V_h$, with the error measured as $a(e,e)^{1/2}$. This measure is the energy norm, for the rod the root mean square of the slope.

If candidates and test functions differ, coercivity is replaced by two other conditions, which Section 4 explains. Unlike coercivity, they do not pass from all functions to a chosen subset. The expression $a(u, v) = u_1v_2 + u_2v_1$ for pairs of numbers is well behaved for all pairs. On the subset with $u_2 = v_2 = 0$ it is zero, and nothing can be determined. The unstable pairs of velocity and pressure elements in flow solvers are the practical example.

With equal candidates and test functions and a symmetric, coercive $a$, the Galerkin solution is the best candidate in the energy norm. With different ones, the pair has to be checked.

Both derivatives on the test function

Integrating by parts a second time gives the very weak form, in which the solution has no derivative at all.

For the rod,

$$
-\int_0^1 u\,\psi''\,dx = \int_0^1 f\,\psi\,dx - \big(u(1)\psi'(1) - u(0)\psi'(0)\big) .
$$

The test function $\psi$ is zero at the ends and now needs two derivatives. The values of $u$ at the ends appear in the formula, and they have to be inserted there. If $\psi$ also has zero slope at the ends, the boundary disappears from the formula: for $f = 0$, each of the functions $0$, $x$, and $3 - 2x$ then satisfies it.

The more derivatives move to the test function, the rougher the solution may be, and the more easily the boundary values are lost.

The energy method in numbers, and its failure at wrong ends

The heated wire shows how the energy method converges, and a small example shows why the ends must be correct.

Measure the temperature in units of 40 °C, so that the exact curve rises with the slope 1 to 0.5 in the middle. Minimising the energy over the heights of a few waves is the Ritz method. With one wave it gives a height of 0.405 and a root mean square error of the slope of 0.44. With nine waves the slope error is 0.20. The convergence is slow, because smooth waves approximate a kink badly.

> **Calculation.** Energy method for the wire, temperature in units of 40 °C: One wave: height 4 ÷ π² = 0.405, exact 0.5; Its energy lies 0.095 above the minimum of −0.5, so its slope is wrong by √(2 × 0.0947) = 0.44; Nine waves: 0.020 above the minimum, slope wrong by 0.20; The exact slope is 1 in this unit

Setting the derivative of the energy to zero in every direction gives back the weak form, and, if the solution is smooth enough, the equation itself. In this role the equation is called the Euler–Lagrange equation of the energy. With no source and prescribed boundary values, the statement that the solution of Laplace’s equation has the smallest energy is known as Dirichlet’s principle.

Now let the right end be wrong. For a heating of 1 the exact curve is $u = x(1-x)/2$. The curve $u + tx$ is wrong by $t$ at the right end, and its energy differs by $t(t-1)/2$. For $t = 0.5$ it is lower by 0.125 than that of the solution. If the ends are free altogether, the energy has no lower limit, because a constant temperature $c$ has the energy $-c$.

> **Calculation.** Energy of a curve with a wrong end: u = x(1 − x)/2 for a heating of 1, curve u + tx, so the right end is wrong by t; Energy difference: t(t − 1) ÷ 2; For t = 0.5: −0.125, below the minimum with the correct ends

An energy loss below the minimum points to wrong boundary values or to inexact integrals, and not to a better solution.

An equation without this energy

If the heat is also carried along by a flow, minimising the energy of the other terms gives a wrong solution.

Let a liquid flow through a heated pipe from left to right. In scaled form the equation is $-\varepsilon u'' + u' = f$, where $\varepsilon$ is the strength of conduction relative to the flow. In the weak form, the term $\int u'v$ changes its sign if $u$ and $v$ are exchanged. For $u = v$ it vanishes, so the energy $\tfrac12 a(v,v) - F(v)$ does not contain the flow at all. For $\varepsilon = 0.1$ and $f = 1$, its minimum has the value 1.25 in the middle, and the true solution has 0.49.

> **Calculation.** Heat carried along, diffusion 0.1, heating 1: Temperature in the middle: 0.49; Minimum of the energy without the transport: 0.5 × 0.5 ÷ 2 ÷ 0.1 = 1.25

In one dimension there is a remedy. Multiplying the equation by $\exp(-x/\varepsilon)$ turns it into $-\varepsilon\,(\exp(-x/\varepsilon)\,u')' = \exp(-x/\varepsilon)\,f$, which has an energy with the weight $\exp(-x/\varepsilon)$. For small $\varepsilon$ the weight varies over many orders of magnitude, which makes it useless in practice.

Before using an energy as a loss, check that the weak form is symmetric and that $a(v, v)$ is positive. Without symmetry, the minimum belongs to another equation. Without positivity, as for the self-heating $\gamma = 20$ of Section 4, there is no minimum at all.

## 4. The constant between residual and error

**In short.** For many equations, the error is at most a constant times the residual, plus a second constant times the error at the boundary. For the plain rod this second constant is 1. The first constant belongs to the equation, with its length, its material, and its coefficients, and training does not change it. For the plain rod it is 0.1. If the rod produces more heat where it is warmer, the constant grows without limit as the rod approaches the point where it can no longer get rid of its heat. At that point no constant exists, and a residual close to zero does not limit the error.

### The constant of the rod

Any error that is zero at the ends is a sum of waves. The residual contains the same waves, each multiplied by $(k\pi)^2$, and the smallest of these factors is $\pi^2 = 9.87$, for one half-wave. Every wave in the error is therefore at most 1/9.87 times as large as the same wave in the residual. In the root mean square the waves add up independently, so this holds for the sum as well:

$$
\|e\| \;\le\; \frac{1}{\pi^2}\,\|\mathcal R\| \;\approx\; 0.101\,\|\mathcal R\| .
$$

If the values at the ends are wrong, the straight line between them is added. It is nowhere larger than the larger one of the two end errors:

$$
\|e\| \;\le\; \frac{1}{\pi^2}\,\|\mathcal R\| + \max\big(|e(0)|, |e(1)|\big) .
$$

A statement of this kind, a small residual implies a small error, is called a stability estimate. The factor in front of the residual is the constant of this lecture, written $C$.

**The report for the plain rod.** A residual of 1% of the heating is 0.8 °C in the root mean square. If the ends are correct, the temperature is wrong by at most 0.082 °C in the root mean square, about 1% of its typical size. No knowledge of the network is needed for this. For the curve $10\sin(\pi x)$, the bound gives 3.54 °C, and the true error is 0.36 °C. The bound is correct but ten times too large, because the residual of this curve is not a single long wave of one sign.

> **Calculation.** The constant of the rod: Smallest factor between residual and error: π² = 9.87 (one half-wave); Constant: 1 ÷ 9.87 = 0.101; Residual of 0.8 °C: error at most 0.082 °C, or 1.1% of the typical temperature of 7.30 °C

> **Calculation.** The bound for the curve 10 sin(πx): 0.1013 × 34.9 °C = 3.54 °C; Actual error: 0.36 °C, smaller by a factor of 10

The bound holds for the worst shape of the residual, and the worst shape exists: a residual of one half-wave reaches it exactly. A smaller constant is therefore impossible without further knowledge about the residual.

**To remember.** For the plain rod, the error is at most the constant times the residual plus the boundary error. Constant, residual, and boundary error all have to be known. In an equation that amplifies, the boundary error is amplified as well.

### What the constant depends on

**Length.** Let the rod be ten times as long, and let the residual be the same in watts per volume. Heat now has to travel ten times as far, and the slope needed to drive it is ten times as large. The temperature error is 100 times as large, at most 8.2 °C. The constant grows with the square of the length. The comparison is in degrees. If the heating per volume is also the same, the long rod itself is 100 times as warm, and the error is 1.1% of its temperature, as in the short rod.

> **Calculation.** A rod ten times as long with the same residual in watts per volume: The scaled residual grows with the square of the length: 0.8 × 100 = 80 °C; 80 ÷ 9.87 = 8.2 °C

**Conductivity.** If the rod conducts badly in one part, a surplus of heat makes this part warmer. If the smallest conductivity along the rod is $K_{\min}$, measured in units of that of the steel, the constant is at most $1/(\pi^2 K_{\min})$.

**Cooling along the side.** If the rod also loses heat to the air in proportion to its temperature, every surplus finds a second way out. The constant does not become larger.

**Heat produced by heat.** The opposite case is the dangerous one, and the next part treats it.

### Self-heating

Suppose that a chemical reaction in the rod runs faster where it is warmer and produces additional heat in proportion to the temperature. The equation becomes

$$
-u'' - \gamma\,u = f ,
$$

where $\gamma$ is the strength of this self-heating. To compare like with like, we adjust the outer heating $f$ for each $\gamma$ such that the exact temperature remains the same parabola with 10 °C in the middle. For strong self-heating this means that the middle has to be cooled slightly from outside. The total heat, from outside and from the reaction, is then still 80 °C at every place. The residual stays at 0.8 °C, 1% of this total.

The equation of the error is found by subtraction as before, $-e'' - \gamma e = \mathcal R$. A wave with $k$ half-waves is now multiplied by $(k\pi)^2 - \gamma$. The smallest factor for $\gamma$ below $\pi^2$ is $\pi^2 - \gamma$, and the constant is

$$
C = \frac{1}{\pi^2 - \gamma} .
$$

| Self-heating $\gamma$ | Constant $C$ | Error allowed by a residual of 0.8 °C, at most |
|----------------------:|------------------:|-----------------------------------------------:|
|                     0 |             0.101 |                                       0.082 °C |
|                     5 |             0.205 |                                        0.17 °C |
|                     9 |              1.15 |                                        0.92 °C |
|                   9.8 |              14.4 |                                        11.5 °C |
|              $0.9999\,\pi^2$ |             1,013 |                                         811 °C |

The constant between residual and error for a rod with self-heating. Root mean squares, with correct values at both ends. [Calculation: Constants with self-heating: 1 ÷ (π² − γ), with π² = 9.8696; γ = 5: 1 ÷ 4.870 = 0.205; γ = 9: 1 ÷ 0.8696 = 1.15; γ = 9.8: 1 ÷ 0.0696 = 14.4; γ = π² × 0.9999: 1 ÷ 0.000987 = 1,013]

At $\gamma = \pi^2$, a temperature in the shape of one half-wave produces exactly as much heat as it loses through the ends. It can have any height, and its residual is zero. No constant exists. In our rod this happens if each degree adds 0.049 W/cm³.

> **Calculation.** The critical self-heating in watts: 9.87 × 50 ÷ 0.1² = 49,000 W per m³ and °C; 0.049 W/cm³ for each degree

The network, the training, and the loss can look the same for all rows of the table. Only the equation has changed. In the last row but one, the residual of 1% allows an error as large as the temperature itself. In the last row, a temperature that is wrong by 10 °C in the middle leaves a residual of only 0.01 °C. Figure 5 shows the largest error for self-heating between 0 and 30.

> **Calculation.** A residual near the critical self-heating: γ = π² × 0.9999, error 10 sin(πx) °C; The residual is (π² − γ) times the error: 0.000987 × 10 = 0.01 °C; Divided by 80 °C: 0.012%

An error at the ends is amplified in the same way, and the factor 1 in front of it no longer holds. If both ends are wrong by 0.1 °C and the residual is zero, the error in the middle is 1.4 °C for $\gamma = 9$ and 18 °C for $\gamma = 9.8$.

> **Calculation.** Wrong ends with self-heating: An error with residual zero and 0.1 °C at both ends: 0.1 × cos(√γ (x − 1/2)) ÷ cos(√γ ÷ 2); In the middle for γ = 9: 0.1 ÷ cos(1.5) = 1.41 °C; For γ = 9.8: 0.1 ÷ cos(1.565) = 18.0 °C

**Figure 5.** The error that the same residual allows grows without limit near the critical self-heating. On the left, the largest error for a residual of 0.8 °C against the strength of the self-heating, on a logarithmic scale. On the right, the exact temperature, and the two curves with the worst error that this residual permits. *Try:* lower the self-heating from 9.8 to 0, and then move it beyond 9.87. *Simplified:* the outer heating is adjusted so that the exact temperature stays the same.

Beyond the critical value a constant exists again, until the next critical value at $4\pi^2 = 39.5$, where the wave with two half-waves supports itself. For $\gamma = 20$ it is 0.099, as small as for the plain rod, because no wave has a factor near zero. The steady temperature can then be calculated from the equation, but a real rod would not stay at it. Section 5 shows that a small disturbance in the shape of one half-wave grows with time.

> **Calculation.** Self-heating beyond the critical value, γ = 20: One half-wave: 9.87 − 20 = −10.13; Two half-waves: 39.48 − 20 = 19.48; The smallest distance is 10.13, so the constant is 0.099

The behaviour near the critical value is called resonance, the same word as for a system that is driven at one of its own frequencies. There, too, a small cause has a large effect, because one factor is close to zero.

Close to a critical value, a rough solver for the error, as in Section 2, is no safe test. With ten cells its own critical value is 9.79 instead of 9.87. For $\gamma = 9.8$ it therefore turns a true error of 10 °C in the shape of one half-wave into −62 °C.

> **Calculation.** The rough solver near the critical value: Ten cells: smallest factor 400 × sin²(π ÷ 20) = 9.789 instead of 9.870; γ = 9.8: 9.789 − 9.8 = −0.0113 instead of 0.0696; Ratio −6.2, so 10 °C become −62 °C

**To remember.** Training lowers the residual and cannot change the constant. If an equation amplifies its own solution, look for the critical value of the amplification and for the distance from it.

### Transport in a flowing liquid

Let a liquid flow through a heated pipe. In scaled form, the temperature satisfies

$$
-\varepsilon\,u'' + u' = f, \qquad u(0) = u(1) = 0 ,
$$

where $\varepsilon$ compares conduction with transport. In blood vessels the corresponding number is very small, so $\varepsilon = 0.01$ is still a mild case.

Here the constant depends on what is measured. For the temperature it is harmless: in our numerical calculation it is 0.50, 0.62, and 0.64 for $\varepsilon = 0.1$, $0.01$, and $0.001$. For the slope it grows from 2.1 to 7.0 and 22. The reason is a thin layer at the outlet. An error that the flow has collected along the pipe has to fall to the prescribed value within a distance of about $\varepsilon$, and there its slope is very large. If the values at the ends are correct, a small residual therefore limits the error of the temperature, but hardly that of the slope at the outlet. The heat conducted through the outlet is $\varepsilon$ times the slope. Its error stays below the size of the residual, because the small factor $\varepsilon$ cancels the steepness of the layer.

> **Calculation.** Largest ratio of error to residual in a flowing liquid, calculated on a fine grid: Diffusion 0.1: 0.50 for the temperature, 2.1 for its slope; Diffusion 0.01: 0.62 for the temperature, 7.0 for its slope; Diffusion 0.001: 0.64 for the temperature, 22.3 for its slope

> **Calculation.** A uniform residual of 1 in a flowing liquid, diffusion 0.01: The error rises by 1 over the whole length and falls back to 0 in a layer of width about 0.01 at the outlet; Root mean square of its slope: √(1 ÷ 0.02 − 1) = 7.0

**To remember.** The constant belongs to an equation and to a pair of measures. A bound for the value of a quantity says nothing about its slope.

### Published bounds

For PINNs, several groups have turned such estimates into theorems. The general form is the same as here: the distance between two functions is at most a constant times the distance of what the equation makes of them [De Ryck and Mishra 2024, Section 5.1 Stability for forward problems]. The authors of this review also state the limit, that stability does not hold for all equations and all losses [De Ryck and Mishra 2024, Section 5.1 Stability for forward problems]. In many theorems the constant is shown to exist, and its value is not given. Such a theorem justifies the method, but it does not turn a reported loss into an error. For this, the constant has to be calculated for the case at hand, as we did for the rod, and as the lecture **pn1**, section 5, does for an artery. There the relative error of the velocity is at most 1.38 times the relative residual plus the relative error at the wall, if error and residual are root mean squares over the cross-section. A residual of 1% thus allows an error of 1.4% of the mean velocity in the root mean square, if the wall is correct.

> **Calculation.** A residual of 1% in the artery of pn1: 1.38 × 1% = 1.4% of the mean velocity

#### Research: pairs of measures and weaker conditions (research level)

The loss uses the root mean square of the residual, although the equation suggests another measure. By the weak form, the slope of the error is determined by the weak residual $\int \mathcal R\,v$ over all test functions. The natural measure of the residual is therefore

$$
\|\mathcal R\|_{-1} = \max_{v}\,\frac{\int \mathcal R\,v\,dx}{\|v'\|} ,
$$

the largest weak residual of a test function whose slope has the size 1. Books write $H^{-1}$ for it. For the rod with correct ends, $\|e'\| = \|\mathcal R\|_{-1}$ exactly: the residual in this measure is the error of the slope. For a wave, $\|\mathcal R\|_{-1} = \|\mathcal R\|/(k\pi)$. The usual loss thus weighs a slope error in the tenth wave ten times more heavily than one in the first. Three pairs are possible for the rod:

| Error measured by | Residual measured by | Constant |
|:------------------|:---------------------|---------:|
| slope, $\lVert e'\rVert$   | $\lVert\mathcal R\rVert_{-1}$             |        1 |
| slope, $\lVert e'\rVert$   | root mean square     | $1/\pi$ |
| value, $\lVert e\rVert$   | root mean square     | $1/\pi^2$ |

Three pairs of measures for the same equation, all with correct values at the ends.

With $\|\mathcal R\|_{-1}$, a point source has a finite size, and the cold rod with the heating wire is recognised as wrong. In the root mean square, its residual is not even defined. In two and three dimensions the boundary needs similar care: to limit the slope of the error inside, the mean square of the boundary error is not enough, and a stricter measure of it is required. The lecture **m9** introduces the spaces behind these measures.

Derivation with the weak form, for variable conductivity and side cooling

The constants for conductivity and cooling follow in two lines if the error itself is used as the test function.

Let $-(K e')' + c\,e = \mathcal R$ with $K(x) \ge K_{\min} > 0$, $c(x) \ge 0$, and zero end values. Multiply by $e$ and integrate:

$$
K_{\min}\|e'\|^2 \le \int_0^1 \big(K e'^2 + c\,e^2\big)dx = \int_0^1 \mathcal R\,e\,dx \le \|\mathcal R\|\,\|e\| .
$$

For functions that are zero at both ends, $\|e\| \le \|e'\|/\pi$. This is the Poincaré inequality, and the waves show that it is sharp. Inserting it on both sides gives $\|e\| \le \|\mathcal R\|/(\pi^2K_{\min})$. The term with $c$ is positive and was only dropped, so cooling does no harm. If value and slope are measured together as $(\|e\|^2 + \|e'\|^2)^{1/2}$, its square is at most $1 + 1/\pi^2$ times $\|e'\|^2$.

Testing the equation of the error with the error itself gives the constant whenever all terms on the left are positive.

Stability without positive energy: the inf-sup condition

For the self-heating $\gamma = 20$, the previous argument fails, and there is still a constant, so the argument is sufficient and not necessary.

The weak form of $-u'' - \gamma u = f$ has the left side $a(u,v) = \int u'v' - \gamma\int uv$. For $\gamma = 20$ and $u = v = \sin(\pi x)$ it is negative, so coercivity fails. What matters is less: for every $u$ there must be *some* test function that reacts to it, and strongly enough. The inf-sup condition demands a number $c > 0$ with

$$
\max_v \frac{a(u, v)}{\|v'\|} \ge c\,\|u'\| \qquad\text{for every } u .
$$

For a wave with $k$ half-waves the best number is $|1 - \gamma/(k\pi)^2|$. For $\gamma = 20$ the smallest of these is 0.49, at $k = 2$. So $c = 0.49$, and the slope of the error is at most $1/0.49$ times $\|\mathcal R\|_{-1}$.

The condition gives uniqueness and the bound. For existence one also needs that no test function except zero is missed by all $u$, the injectivity condition. Together with a limit on the size of $a$ and $F$, the two form the Banach–Nečas–Babuška theorem (Clason 2017), which is valid also if candidates and test functions come from different sets. If $a$ is symmetric, the second condition follows from the first. Coercivity implies both.

The number $c$ must be the same for all $u$. In heat run backwards (Section 6) every wave is noticed, the short ones ever more weakly, and no constant exists.

In the language of operators, a constant $C$ exists exactly if the inverse of the equation, which takes the source to the solution, is bounded, and the best $C$ is its size. For $\varepsilon$ in the flowing liquid, testing with the error gives $\|e'\| \le \|\mathcal R\|_{-1}/\varepsilon$, and no smaller factor than $1/\varepsilon$ holds for all residuals.

**To remember.** Positive energy is sufficient for a constant, but not necessary. The inf-sup condition asks only that every error is noticed by at least one test function, with at least a strength $c$ that is the same for all errors.

## 5. Errors that add up in time

**In short.** In an equation with time, a residual at one moment makes an error, and the equation then carries this error forward. If the equation damps disturbances, old errors are forgotten, and in the plain rod the error stays as small as in the steady case. If it amplifies them, an early error can grow exponentially, and after enough growth times even a tiny residual allows an error larger than a solution that does not grow itself. The sign and the size of the growth rate decide, for a network in time as well as for a learned step that is applied many times.

### One wave in time

Before the rod reaches its final temperature, the heat that flows in and the heat that flows out are not equal, and the difference warms or cools it. With the self-heating of Section 4, the equation is

$$
\frac{\partial u}{\partial t} = \frac{\partial^2 u}{\partial x^2} + \gamma\,u + f .
$$

One unit of the scaled time $t$ is 800 seconds, or 13 minutes. The residual is the left side minus the right side, with the network inserted. Subtraction gives the equation of the error as before:

> **Calculation.** The unit of time: Heat capacity 4,000,000 J per m³ and °C; 0.1² × 4,000,000 ÷ 50 = 800 s, or 13 minutes

$$
\frac{\partial e}{\partial t} = \frac{\partial^2 e}{\partial x^2} + \gamma\,e + \mathcal R .
$$

Take again an error in the shape of a wave with $k$ half-waves. Its height $a(t)$ changes at the rate

$$
a'(t) = \big(\gamma - (k\pi)^2\big)\,a(t) + r(t) ,
$$

where $r(t)$ is the height of the same wave in the residual. Each wave thus has its own growth rate, $\gamma - (k\pi)^2$. Without self-heating all rates are negative, and even the slowest wave loses most of its height within a few multiples of 81 seconds. The long wave always has the largest rate. We call it $\beta$:

> **Calculation.** How fast a wrong start is forgotten: The slowest wave decays with the rate π² = 9.87 per unit of time; 800 s ÷ 9.87 = 81 s

$$
\beta = \gamma - \pi^2 .
$$

The sign of $\beta$ changes exactly at the critical self-heating of Section 4. For $\gamma = 12$ the rate is 2.13, and a disturbance doubles every 4.3 minutes. The lecture **pn1** writes $\omega$ for this number.

> **Calculation.** Growth rates: γ = 12: 12 − 9.87 = 2.13 per unit of time of 800 s; Doubling time: 800 s × 0.693 ÷ 2.13 = 260 s, or 4.3 minutes

### The sum of all earlier errors

Let the residual be 0.8 °C at all times, in the shape of one half-wave, and divide the time into intervals of 4.3 minutes. For $\gamma = 12$ an error doubles in each interval. In the first one, the residual makes an error of 0.38 °C. In the second one this error doubles, and the residual adds the same amount again, together 1.13 °C. After the third it is 2.63 °C. In the plain rod, only 4% of an error is left after the same time. The first interval makes 0.078 °C, the second raises the sum to 0.081 °C, and there it stays.

> **Calculation.** Errors in intervals of 4.3 minutes, T = 0.325, residual 0.8 °C: γ = 12, factor 2: new error in each interval 0.8 × (2 − 1) ÷ 2.13 = 0.376 °C; Sums: 0.376, 2 × 0.376 + 0.376 = 1.13, 2 × 1.13 + 0.376 = 2.63 °C; Plain rod, factor exp(−9.87 × 0.325) = 0.040: new error 0.8 × (1 − 0.040) ÷ 9.87 = 0.078 °C; Sum after two intervals: 0.040 × 0.078 + 0.078 = 0.081 °C

If the intervals are made ever shorter, the sum becomes an integral. For the longest wave, with the rate $\beta$, the error at the time $T$ is

$$
a(T) = \exp(\beta T)\,a(0) + \int_0^T \exp\!\big(\beta(T-s)\big)\,r(s)\,ds .
$$

This is Duhamel’s formula. In words: the residual at each earlier time $s$ adds a small error, and this error has since grown or decayed for the time $T - s$. The first term is the error of the starting temperature, treated in the same way.

For a damped equation, only the residual of the recent past counts. For a growing one, the earliest residual counts most, because it has had the longest time to grow. Figure 6 shows both cases.

Derivation of Duhamel’s formula

The formula follows from the product rule in two lines.

For the longest wave, the equation reads $a' = \beta a + r$. Multiply it by $\exp(-\beta t)$. The terms with $a$ combine to a derivative:

$$
\big(\exp(-\beta t)\,a(t)\big)' = \exp(-\beta t)\,r(t) .
$$

Integrate from 0 to $T$, and multiply by $\exp(\beta T)$. For a wave with $k$ half-waves, $\gamma - (k\pi)^2$ takes the place of $\beta$.

The formula holds for any residual and for both signs of the rate.

**Figure 6.** The same residual is forgotten in one equation and multiplied in the other. The lines show the largest error over time, in the root mean square, for a residual of 0.8 °C. The dashed lines are the plain rod and the critical case, in which the error grows in a straight line. The solid line belongs to the chosen self-heating. *Try:* lower the self-heating below 9.87, and watch the error level off. Then let the residual act only during the first 80 seconds. *Simplified:* the residual has the worst shape, one half-wave, and the correct starting temperature is known.

### A bound in time

If the values at the ends are correct, all waves together satisfy the same formula as an inequality, because no wave grows faster than $\beta$. If the residual has at most the size $\rho$ at each time, the integral is largest when the residual has this size all the time, and then

$$
\|e(T)\| \;\le\; \exp(\beta T)\,\|e(0)\| + \rho\,\frac{\exp(\beta T) - 1}{\beta} .
$$

For one interval of 4.3 minutes and a correct start, $\exp(\beta T) = 2$, and the bound is $0.8 \times 1 \div 2.13 = 0.38$ °C, the first number of the example above.

The step from a rate to such a bound is known as the Gronwall inequality. For negative $\beta$ the fraction never exceeds $1/|\beta|$. For the plain rod this is $1/\pi^2$, the same constant as in the steady case. For $\beta = 0$ the fraction is replaced by $T$, and for positive $\beta$ it grows exponentially.

**The report for the rod in time.** The residual is 1% of the heating at every time, 0.8 °C, and the starting temperature and the ends are correct.

> **Calculation.** The bound after a time T for a residual of 0.8 °C: Damped, rate −9.87: 0.8 × (1 − exp(−9.87 T)) ÷ 9.87, never more than 0.082; Rate 0: 0.8 × T; Rate 2.13, T = 1: 0.8 × (exp(2.13) − 1) ÷ 2.13 = 2.79; T = 2: 26.3; T = 5: 15,875

| Largest error after    | 13 min, $T = 1$ | 27 min, $T = 2$ | 67 min, $T = 5$ |
|:-----------------------|-----------------:|-----------------:|-----------------:|
| Plain rod, $\gamma = 0$    |         0.082 °C |         0.082 °C |         0.082 °C |
| Self-heating, $\gamma = 12$ |           2.8 °C |          26.3 °C |  above 15,000 °C |

Root mean square of the largest possible error for a residual of 0.8 °C.

The last number is no prediction of a temperature. It says that after an hour the size of the residual no longer limits the error in any useful way. The values are reached by a residual in the shape of one half-wave, so they are not an artefact of a careless estimate.

Two cases are milder than this bound. First, only waves with a positive rate grow. For $\gamma = 12$ an early error in two half-waves falls to 6% within 80 seconds. Second, the error can stay small in comparison with the solution although it grows. In our rod this is not so, because the exact temperature stays the same. If the solution itself grows at the rate $\beta$, a residual that always has 1% of the present size of the solution, in the scaled units of this section, makes a relative error of only about 5% after the time $T = 5$.

> **Calculation.** Errors that do not outgrow the solution: γ = 12, two half-waves: rate 12 − 39.5 = −27.5, after 80 s exp(−2.75) = 0.06; Solution with u′ = βu and a residual of 0.01 u: u grows with β + 0.01, so the relative error after T = 5 is exp(0.05) − 1 = 5%

The bound uses only quantities that can be calculated from the network, and the rate. Hillebrecht and Unger built an error estimator for PINNs on this principle. Their formula contains a factor in front of the exponential, which is 1 for some equations [Hillebrecht and Unger 2022, III-A Hard boundary constraints], and the Research part explains when it is larger. For a heat equation, using the actual decay of the equation made the estimate 2.25 times sharper at the end than assuming only that errors do not grow [Hillebrecht and Unger 2022, V-A Heat equation, ‘Numerical results for hard boundary constraints’].

**To remember.** With time, ask for the growth rate of the equation and for the length of the interval. If the rate is positive, the error that a residual allows grows like the exponential of their product. Compare it with the solution, which may grow as well.

### The order of time in training

An ordinary loss averages the residual over all times and treats them alike. The formula shows that they are not alike. If an equation amplifies, an error in the early times can spoil everything later, even if the later residual is zero, because the network then follows the equation exactly from a wrong state. Wang and others found in their study of PINNs a tendency to reduce the residual at later times first, before the start has been fitted [Wang et al. 2022a, Section 6 Discussion]. Their remedy gives a later time a large weight only after the earlier residuals have become small. The lecture **pn3**, section 6, treats these causal weights. They change the order of the training and not the equation: once the residual has the same size at all times, the bound above holds as before.

### Repeated learned steps

Many networks do not solve an equation over the whole interval. They have learned one step, from the state now to the state a little later, and are applied again and again. This is a rollout. The analysis is the same with a sum in the place of the integral. Each step adds an error of its own, the difference between the learned step and the exact step from the same state. All later steps then carry it forward, and the exact equation multiplies it by $\exp(\beta h)$ in each step of length $h$.

**A learned step for the rod.** A step covers 8 seconds, $h = 0.01$, and each step is wrong by 0.008 °C. For the plain rod, the sum of all errors never exceeds 0.085 °C, however many steps follow. In the critical case it can grow in proportion to the number of steps, to 0.8 °C after 100 steps, if all errors have the same sign and shape. With signs that change at random it would be about 0.08 °C. With the self-heating $\gamma = 12$, it can reach 2.8 °C after 100 steps, or 13 minutes, and 26 °C after 200.

> **Calculation.** Errors of 0.008 °C in each step of 8 s: Damped: factor per step exp(−0.0987) = 0.906, sum 0.008 ÷ (1 − 0.906) = 0.085 °C; Rate 0: 100 × 0.008 = 0.8 °C after 100 steps, with random signs about √100 × 0.008 = 0.08 °C; γ = 12: factor per step exp(0.0213) = 1.0215, after 100 steps 0.008 × (1.0215¹⁰⁰ − 1) ÷ 0.0215 = 2.76 °C; After 200 steps: 26 °C

The numbers agree with the table above, because an error of 0.008 °C per step of 0.01 corresponds to a residual of 0.8 °C. The error of a single step says little without the length of the step. Half the step length with the same error per step means twice the residual.

Two further effects are typical of learned steps. First, a network meets its own errors as input. They are states that it has not seen in training, and its error per step can then grow. Second, a network that is trained on the mean square concentrates on the large structures. An analysis of several learned solvers found that they neglect the waves with a small amplitude, which matter little at once and still affect the course over a long time [Lippe et al. 2023, Section 1 Introduction]. An error that is always of the same sign, such as a loss of 1% in every step, also adds up. The lecture **t2**, section 4, follows such a case for the concentration of a substance.

**To remember.** Judge a learned step by its error over the full number of steps that will be used. The error of one step, multiplied by the number of steps, is a fair estimate only if the equation neither damps nor amplifies and the errors keep their sign.

#### Research: growth in general (research level)

The argument for the rod used waves that do not influence each other. For other equations three tools replace them: an inequality for the size of the error, the family of solution operators, and a factor for waves that interact.

Two forms of the Gronwall inequality, with proofs

Both forms turn a statement about the rate of a quantity into a statement about the quantity itself.

**Differential form.** Let $z'(t) \le \beta(t)\,z(t) + b(t)$ for $0 \le t \le T$, and write $B(s,t) = \int_s^t\beta$. Then

$$
z(t) \le \exp(B(0,t))\,z(0) + \int_0^t \exp(B(s,t))\,b(s)\,ds .
$$

For the proof, multiply by the integrating factor $\exp(-B(0,t))$, as in the derivation of Duhamel’s formula, and integrate. The signs of $z$, $\beta$, and $b$ do not matter. Equality holds if the assumption is an equality, so the exponential growth is real.

**Integral form.** Let $\beta \ge 0$ and $z(t) \le g(t) + \int_0^t\beta(s)z(s)\,ds$, where $g$ never decreases. Then

$$
z(t) \le g(t)\,\exp(B(0,t)) .
$$

For the proof, apply the differential form to $Z(t) = \int_0^t\beta z$, which satisfies $Z' \le \beta Z + \beta g$. Here $\beta \ge 0$ is needed, because the assumption is multiplied by it. For the rate −1 and $g = 1$, the formula would give 0.12 at $t = 2.1$. A function that is zero up to $t = 2$ and then rises in a straight line to 0.9 satisfies the assumption all the same. For general $g$ the result is $z(t) \le g(t) + \int_0^t g(s)\beta(s)\exp(B(s,t))\,ds$.

> **Calculation.** The integral form with the rate −1: Assumption: z(t) ≤ 1 − (integral of z from 0 to t); Zero up to t = 2, then a straight line to 0.9 at t = 2.1: integral 0.045, and 0.9 ≤ 0.955; The formula would give exp(−2.1) = 0.12

The differential form is valid for decay and growth. The integral form requires a rate that is not negative.

The energy estimate: the same bound without waves

For domains of any shape, the waves are not known explicitly, and the bound can be derived from integrals alone.

Multiply $\partial_t e = e'' + \gamma e + \mathcal R$ by $e$ and integrate over the rod. With $z = \|e\|^2$, integration by parts, and zero end values,

$$
\tfrac12 z' = -\|e'\|^2 + \gamma z + \int_0^1 \mathcal R\,e\,dx \le (\gamma - \pi^2)\,z + \|\mathcal R\|\,\sqrt z .
$$

The step $\|e'\|^2 \ge \pi^2\|e\|^2$ is the Poincaré inequality, and other domains have another number in the place of $\pi^2$. Where $z > 0$, dividing by $\sqrt z$ gives $\|e\|' \le \beta\,\|e\| + \|\mathcal R\|$, and the Gronwall inequality gives the bound of the text. This is called an energy estimate, although $z$ is not an energy in the sense of physics.

Books often avoid the division with Young’s inequality, $2\|\mathcal R\|\|e\| \le \delta\|e\|^2 + \|\mathcal R\|^2/\delta$. It costs a part of the damping: with $\delta = \pi^2$ and $\gamma = 0$, the starting error decays only half as fast in the bound as in reality.

To find the growth rate of an equation, multiply the equation of the error by the error and integrate. The Poincaré inequality supplies the damping.

Solution operators and semigroups

The rule that takes a state to the state after the time $t$ is an object of its own, and its properties are used in training foundation models.

Write $S(t)v$ for the temperature after the time $t$ if the rod starts with $v$ and is not heated from outside. Then $S(0)v = v$ and

$$
S(t + s) = S(t)\,S(s) ,
$$

because waiting for $s$ and then for $t$ is the same as waiting for $t + s$. A family with this property is called a semigroup. For a system of ordinary equations $u' = Au$ with a matrix $A$, it is the matrix exponential $\exp(tA)$. For the rod without self-heating, Duhamel’s formula reads

$$
e(T) = S(T)\,e(0) + \int_0^T S(T-s)\,\mathcal R(s)\,ds .
$$

For an error that is not smooth enough to be inserted into the equation, this formula serves as the definition of a solution, called a *mild solution*. The rule of composition needs an equation whose coefficients and sources do not change with time. For $a' = -t\,a$, steps of 0.5 and 1.0 that both start their clock at zero multiply $a$ by 0.54, and the true factor for 1.5 is 0.32. The semigroup property is also no sign of correctness. A rod with a wrong conductivity has it as well. The lecture **fm1**, section 3, uses it to form training pairs.

> **Calculation.** Steps that start their clock at zero, for the equation with the rate −t: Factor for a step of length h: exp(−h²/2); 0.5 and 1.0: 0.882 × 0.607 = 0.54; 1.5 at once: 0.32

The operator that gives the rate of change at the time zero is called the *generator*, here the second derivative together with the conditions at the ends. A semigroup that never increases the size of a state is a contraction semigroup. The plain rod is one.

A learned step that can be composed consistently is not yet a correct step. Consistency and accuracy need separate tests.

Waves that interact: the factor M

If the waves of an equation are not independent, a disturbance can grow for a while although every wave decays.

In general the bound reads $\|S(t)\| \le M\exp(\beta t)$ with a factor $M \ge 1$, and the bound of the error becomes

$$
\|e(T)\| \le M\exp(\beta T)\,\|e(0)\| + \int_0^T M\exp\!\big(\beta(T-s)\big)\,\|\mathcal R(s)\|\,ds .
$$

Take two unknowns with $u_1' = -u_1 + 4u_2$ and $u_2' = -u_2$. Both rates are −1. Yet a disturbance of $u_2$ feeds $u_1$, and the largest possible disturbance first grows to 1.57 times its initial size before it decays. With the rate −0.5, the smallest valid factor is $M = 2.99$. Matrices of this kind are called non-normal. Transport and shear flow lead to them.

> **Calculation.** Largest growth of a disturbance, matrix with −1 on the diagonal and 4 above it: exp(tA) = exp(−t) × (1, 4t; 0, 1), whose largest stretch is exp(−t) × (√(1 + 4t²) + 2t); Largest at t = 0.87: 1.57; Smallest M for the rate −0.5: 2.99

The energy estimate always gives $M = 1$, with a rate that may be larger. It uses the largest eigenvalue of the symmetric part of the matrix, here +1. For symmetric equations such as the rod, both ways agree. For a matrix, every rate above the largest real part of an eigenvalue is possible with some $M$. For general equations this can fail, and the spectral mapping theorem, which excludes the failure, holds only for certain classes.

In a rollout with exact steps, $M$ appears once, and not once per step, because the steps compose to one. Estimating each step by itself would give $M^N$, which is far too large.

For a matrix, negative eigenvalues guarantee decay in the end, and not from the start. For equations with transport, ask how the factor $M$ was obtained.

Nonlinear sources, and a constant that grows needlessly

The argument extends to sources that depend on the temperature, and a careless version of it loses the damping.

Let $\partial_t u = \Delta u + g(u)$ in a bounded domain, with $u$ given at the boundary. Here $\Delta$ is the sum of the second derivatives, and $g$ changes by at most $C_g$ times the change of $u$, which is its Lipschitz constant. Testing the equation of the error with the error gives, for $z = \|e\|^2$,

$$
z' \le -2\|\nabla e\|^2 + (1 + 2C_g)\,z + \|\mathcal R\|^2 .
$$

If the damping term is dropped, the rate is $\beta' = 1 + 2C_g$, and the integral of $z$ over the time $T$ is at most $(\exp(\beta' T) - 1)/\beta'$ times $\|e(0)\|^2 + \int\|\mathcal R\|^2$. Papers often state the simpler and larger factor $T + \beta' T^2\exp(\beta' T)$. Even without any source, $C_g = 0$, this factor is 3,700 for $T = 5$ and $2.2 \times 10^6$ for $T = 10$, although the equation only damps. With the damping of the rod, the factor is 0.053 for every $T$. In general, the bound with damping stays limited if $1 + 2C_g < 2\pi^2$. The bound loses a little here: in the rod, no error grows without a residual as long as $C_g < \pi^2$. Above $\pi^2$, growth depends on the sign of $g$ and not only on $C_g$: a source $C_gu$ amplifies, and a loss $-C_gu$ damps. The factor multiplies *squared* sizes on both sides, so its root belongs to the error itself.

> **Calculation.** The constant without the damping, for C_g = 0: T = 5: 5 + 25 × exp(5) = 3,715; T = 10: 10 + 100 × exp(10) = 2.2 × 10⁶; With the damping of the rod: 1 ÷ (2 × 9.87 − 1) = 0.053 for every T

Bressan states a version for general nonlinear evolutions. Suppose that the distance between two solutions never grows by more than a factor $\Lambda$. Then the distance between an approximate path and the exact solution with the same start is at most $\Lambda$ times the integral of the error rate of the path, because the error made at each time is amplified at most by this factor [Bressan 2009, Section 10.2 An elementary error estimate].

A bound with $\exp(T)$ does not prove that errors grow. Check whether the damping of the equation was dropped in the proof.

## 6. Equations without a constant

**In short.** For some problems there is no constant between residual and error. The standard example is heat run backwards: the temperature now is known, and the temperature a little earlier is wanted. Short waves that are invisible now were large before, so an arbitrarily small error can become arbitrarily large. If a limit for the solution is known from elsewhere, a weaker bound remains. It decreases with the error of the data and with the residual, but often very slowly.

### Heat run backwards

Switch off the heating, and let the rod cool. Any pattern in the temperature decays, and fine patterns decay first. A wave with five half-waves and a height of 5 °C has 0.23 °C after 10 seconds and 0.01 °C after 20. After a minute, hardly more than the longest wave is left, and rods that started with very different patterns look the same.

> **Calculation.** The wave of 5 °C with five half-waves, forward in time: After 10 s: 5 × exp(−246.7 × 10 ÷ 800) = 0.23 °C; After 20 s: 5 × exp(−246.7 × 20 ÷ 800) = 0.010 °C

Now reverse the question. The temperature is measured at one time, and the temperature 80 seconds before is wanted. The equation is the same, and going backwards multiplies each wave by the factor by which it decayed. For the wave with five half-waves, this factor is $5 \times 10^{10}$. An error of one hundred-millionth of a degree in the measurement becomes an error of about 500 °C in the start. For the sixth wave it is much larger, and there is no largest factor. This is why no constant exists. Figure 7 shows the first seconds of the way back.

> **Calculation.** Heat run backwards by 80 s, wave with five half-waves: Rate: (5π)² = 246.7 per unit of 800 s, so 24.67 in 80 s; Factor: exp(24.67) = 5.2 × 10¹⁰; 10⁻⁸ °C × 5.2 × 10¹⁰ = 520 °C

**Figure 7.** Run backwards, an invisible ripple becomes larger than the temperature. The rod cools without heating. The dashed line is the true temperature at the chosen earlier time, and the solid line is the one calculated backwards from a measurement. The measurement contains an error in the shape of five half-waves. *Try:* return to 0 seconds, where the two lines agree, and go back second by second. Then make the measurement 100 times more accurate, and see how many seconds are gained. *Simplified:* one error wave. In a real measurement all waves are present, and the finer ones grow faster.

A measurement that is 100 times better allows one to go back 37 instead of 22 seconds before this error reaches 10 °C. The gain in accuracy is a factor, and the gain in time is a sum.

> **Calculation.** Seconds backwards until the error of five half-waves reaches 10 °C: Growth rate: 246.7 ÷ 800 s = 0.308 per second; From 0.01 °C: ln(1,000) ÷ 0.308 = 22 s; From 0.0001 °C: ln(100,000) ÷ 0.308 = 37 s

A network does not notice the difficulty. It can be trained on the equation and on the measured temperature at the end, both losses can become small, and the starting temperature can be anything that looks the same after 80 seconds. In the words of a study of PINN losses, the inverse heat equation is one of many equations that are unstable [Wang et al. 2022b, Section 4 Failure Mode of PINN on High-Dimensional Stochastic Optimal Control]. Many questions in medicine have this form: the cause is sought, and only its smoothed effect has been measured. The lecture **m9** treats these ill-posed problems as a class.

**To remember.** If an equation damps short waves ever more strongly, as the flow of heat does, its reversal amplifies without limit. A small residual and a good fit to the data then say nothing about the fine details of the cause.

### A bound under a condition

Something can still be said if the starting temperature is known to be limited. Suppose that the error at the start cannot exceed $B$, for instance because the rod was certainly between 0 and 10 °C and only calculated starts in this range are accepted. Let $\xi$ be the error at the time $T$ of the measurement, and let the equation and the values at the ends be satisfied exactly. Then, at any time $t$ between start and measurement,

$$
\|e(t)\| \;\le\; B^{\,1 - t/T}\;\xi^{\,t/T} .
$$

For a single wave this is an equality. Half-way between start and measurement, its height is the square root of the product of the two end heights, because it falls by the same factor in each half. The Research part shows that a sum of waves cannot be worse. The bound is a mixture of the two: near the measurement it is close to $\xi$, and near the start it is close to $B$. At the start itself it is $B$, which was known before. An estimate that holds only together with such a limit is called conditional stability.

**Going back in the rod.** The measurement is accurate to 0.01 °C, and the starting temperature to 10 °C. Half of the way back, the error is at most 0.32 °C. Three quarters of the way back it is at most 1.8 °C, and nine tenths of the way back about 5.0 °C. With a measurement that is 100 times better, the first number falls by a factor of 10, to 0.032 °C, and the last one only to 3.2 °C.

> **Calculation.** The conditional bound, measurement error 0.01 °C, limit for the start 10 °C: Half of the way back: √(10 × 0.01) = 0.32 °C; Three quarters of the way back: 10^0.75 × 0.01^0.25 = 1.8 °C; Nine tenths of the way back: 10^0.9 × 0.01^0.1 = 5.0 °C

> **Calculation.** The same with a measurement error of 0.0001 °C: Half of the way back: √(10 × 0.0001) = 0.032 °C; Nine tenths of the way back: 10^0.9 × 0.0001^0.1 = 3.2 °C

The same accuracy of the data thus has a different value at each place. Close to the data the error follows the data error almost in proportion. Far away, 100 times better data improve the result by less than a factor of two.

For PINNs, Mishra and Molinaro derived bounds of this kind for problems in which a solution is continued from measurements in a part of the domain. Their condition is that the problem is conditionally stable, which requires sufficiently regular solutions and networks [Mishra and Molinaro 2020b, Section 1 Introduction]. The limit $B$ may come from physics, from earlier measurements, or from a penalty on large or rough solutions. Whatever its origin, it is an assumption that the data do not test, and a paper should name it.

**To remember.** Without a constant, a statement about the error needs a limit on the unknown solution. Ask where this limit comes from, and how far from the data the result is used.

#### Research: the conditional bound and its relatives (research level)

Derivation of the bound for the rod, also with a residual

The bound follows wave by wave from the Hölder inequality.

Let $e_k(t) = \exp(-(k\pi)^2t)\,e_k(0)$ be the height of the wave $k$, and write $\vartheta = t/T$. Then

$$
e_k(t)^2 = \big(e_k(0)^2\big)^{1-\vartheta}\,\big(e_k(T)^2\big)^{\vartheta} .
$$

Sum over all $k$, and use the Hölder inequality for sums with the exponents $1/(1-\vartheta)$ and $1/\vartheta$. This gives $\|e(t)\|^2 \le \|e(0)\|^{2(1-\vartheta)}\|e(T)\|^{2\vartheta}$. A single wave satisfies it with equality, so it cannot be improved.

If the equation is violated by a residual of at most $\rho$, split the error into a part that starts at zero and is driven by the residual, and a part without residual. The first is at most $\rho/\pi^2$ at all times by Section 5. The second has the start $\le B$ and the end $\le \xi + \rho/\pi^2$. Hence

$$
\|e(t)\| \le \frac{\rho}{\pi^2} + B^{\,1-\vartheta}\Big(\xi + \frac{\rho}{\pi^2}\Big)^{\vartheta} .
$$

In a conditional bound, a residual of the equation counts like an error of the data.

A wall that is accessible from one side

A steady example is the temperature inside a wall when both temperature and heat flow are measured on one face only.

Let the depth $y$ run from 0 at the accessible face to 1 at the other, and let $e$ satisfy Laplace’s equation, with period $2\pi$ along the wall and mean zero. Let the temperature on the face be exact and the heat flow there have an error of size $\xi$. A wave $\sin(kx)$ in the flow causes the error $\sinh(ky)/k$ at the depth $y$. Without further knowledge it is unlimited: for $k = 20$ and half of the depth, the factor is 551. If the error on the far side is at most $B$, then

$$
\|e(y)\| \le \frac{\sinh y}{(\sinh 1)^y}\;\xi^{\,1-y}\,B^{\,y} .
$$

The factor is 0.481 at half of the depth and 0.888 at nine tenths. For $\xi = 10^{-8}$ and $B = 1$ this allows an error of about $5 \times 10^{-5}$ and of 0.14. The problem is called the Cauchy problem for Laplace’s equation. The electrical potential on the heart, calculated from electrodes on the chest, is a related case.

> **Calculation.** Temperature inside a wall from one side, data error 10⁻⁸, limit 1 on the far side: Half of the depth: 0.481 × (10⁻⁸)^0.5 = 4.8 × 10⁻⁵; Nine tenths: 0.888 × (10⁻⁸)^0.1 = 0.14; Without the limit, wave number 20: error ÷ data error at half of the depth = sinh(10) ÷ 20 = 551

From data on one side, the accuracy is lost step by step with the depth, until only the prior limit remains.

Two speeds of decrease, and the tools behind them

General theorems of this kind differ in how the error bound decreases with the data error $\xi$.

A function that bounds the error and tends to zero with $\xi$ is a modulus of stability. For a stable problem it is $C\xi$. In the examples above it is a power of $\xi$ with an exponent below 1, called *Hölder stability*. In the worst common case it is a power of $1/|\ln\xi|$, called *logarithmic stability*. For a data error of $10^{-8}$ and the exponent one half, the power gives $10^{-4}$ and the logarithm 0.23.

> **Calculation.** Two kinds of weak dependence, data error 10⁻⁸: Power with the exponent 0.5: 10⁻⁴; Logarithm with the exponent 0.5: 1 ÷ √(ln 10⁸) = 1 ÷ √18.4 = 0.23

Problems in which a solution is continued from a part of the domain into the rest are called unique continuation. Inside the domain the bound is usually a power. Up to the far part of the boundary it is in general only logarithmic. Two standard tools prove this. The three-balls inequality limits the size of a solution on a middle ball by its sizes on a smaller and a larger one with the same centre. Carleman estimates work with integrals that are weighted by a steep exponential function. We state this as standard mathematics and hold no source that derives it.

With logarithmic stability, better data help very little. Only more data in other places or more prior knowledge do.

## 7. Nonlinear equations

**In short.** In a nonlinear equation, the error still obeys an equation with the residual as its source, but the coefficients of this equation depend on the exact and the approximate solution. The constant can therefore depend on the state. Some nonlinear terms damp every error. Others allow several solutions of the same equation, and then a residual of zero does not decide which one the network has found.

### The difference of two solutions

Let the rod lose heat to its surroundings in proportion to the cube of its temperature, in scaled units $-u'' + u^3 = f$. Subtracting the equations of the network and of the exact solution now leaves the difference of two cubes. It can be written as a product with the error:

$$
u_\theta^3 - u^3 = (u_\theta^2 + u_\theta u + u^2)\,(u_\theta - u) .
$$

The error therefore satisfies

$$
-e'' + c(x)\,e = \mathcal R, \qquad c = u_\theta^2 + u_\theta u + u^2 .
$$

It looks like a linear equation again, but its coefficient $c$ contains the unknown solution. Here this does no harm. The expression $c$ is never negative, whatever the two temperatures are, so it acts as additional cooling. By Section 4 the constant is at most $1/\pi^2$, as for the plain rod.

If the cube stands on the other side, so that the rod *produces* heat with the cube of its temperature, $-u'' = u^3 + f$, the sign of $c$ is reversed. It now acts like the self-heating $\gamma$, and it grows with the square of the temperature. As long as $c$ stays below $\pi^2$ everywhere, a constant exists. If both temperatures stay between −1.5 and 1.5 in scaled units, it is at most 0.32, and the argument fails above 1.81. For a larger state it may still exist, or it may not.

> **Calculation.** When the constant exists for a heating by the cube: Both temperatures below 1.5: the factor is at most 3 × 1.5² = 6.75, below 9.87; Constant: 1 ÷ (9.87 − 6.75) = 0.32; Limit: √(9.87 ÷ 3) = 1.81

**To remember.** For a nonlinear equation, the constant can depend on the state. A bound that was proved for small solutions need not hold for large ones. Only some equations, such as the rod that loses heat with the cube, have one constant for all states.

### Two states with the residual zero

With the cube as a source of heat and no outer heating, $-u'' = u^3$, one solution is obvious: the cold rod, $u = 0$. There is a second one, which is zero at both ends and reaches 3.71 in the middle. It holds itself at this temperature by the heat that it produces. Both satisfy the equation and the boundary conditions exactly. They are not the only ones: the hot state with the opposite sign is a third. A real rod would not stay at the hot state, because a small disturbance in the shape of a single hill grows with time, as in Section 5 for strong self-heating. Figure 8 shows the cold state, the hot one, and the residual of the temperatures between them.

> **Calculation.** The second state for a heating by the cube of the temperature: Solve w″ = −w³ with w(0) = 0 and w′(0) = 1 up to the next zero, at 3.118, and stretch the curve to the length 1; Slope at the left end: 3.118² = 9.72; Temperature in the middle: 3.71, root mean square 2.51

**Figure 8.** Two temperatures satisfy the equation exactly, so the residual cannot tell which one was found. On the left, a fraction of the hot state. On the right, the size of its residual for every fraction. It is zero for the cold state and for the hot one. *Try:* move from the cold to the hot state across the hill between them. *Simplified:* only multiples of the hot state are shown. In scaled units.

Between the two states, the residual first rises and then falls. A training that starts at small values can be expected to find the cold state, and it has no reason to leave it, because its loss is zero there. If the application is about the hot state, the network is completely wrong with a perfect loss. Flows can behave in the same way: at higher speeds, the equations of a steady flow in a symmetric widened channel can have several solutions, of which one is symmetric.

> **Calculation.** Residual of a fraction s of the hot state: s × u³ − (s × u)³ = (s − s³) × u³; Root mean square of u³: 26.7; Largest at s = 0.58: 0.385 × 26.7 = 10.3

Close to one of its solutions, a nonlinear equation behaves like a linear one. For a small error, the constant is that of the equation linearised at this solution. This is useful, and it has two limits: it says nothing about how small “small” is, and nothing about other solutions.

**To remember.** For a nonlinear equation, a residual of zero everywhere and correct boundary values prove that a solution was found, not that the wanted one was found. Compare with a measurement, or start the training again from very different temperatures. If two starts agree, this is no proof, because both may have found the same unwanted solution.

#### Research: a state without a constant (research level)

Let both ends of the rod with cubic heat production be held at the temperature $s$, and adjust $f$ such that $s$ is the exact temperature everywhere. For a small error $e$, the coefficient $c$ is close to $3s^2$, and the equation of the error is close to

$$
-e'' - 3s^2\,e = \mathcal R .
$$

This is the rod with the self-heating $\gamma = 3s^2$. It is critical for $s = \pi/\sqrt3 = 1.81$. An error $a\sin(\pi x)$ then leaves only the terms with $e^2$ and $e^3$ as its residual, so the ratio of error to residual grows like $1/a$ and has no limit. For heights of 0.1, 0.01, and 0.001, it is 2, 21, and 210. The general rule is the same. Take the derivative of the equation with respect to the solution at the state of interest, its Jacobian, and ask for the constant of this linear equation.

> **Calculation.** Error and residual at the critical state: Residual of the error e: −(3 × 1.81 × e² + e³), because π² × e cancels; Height 0.1: error ÷ residual = 2.1; Height 0.01: error ÷ residual = 21; Height 0.001: error ÷ residual = 212

### An equation for which the usual loss fails

The Hamilton–Jacobi–Bellman equation describes optimal decisions, for instance the steering of a system with many variables. Wang and others showed for a class of these equations that with many variables there is no constant for the mean square. For the trained network this means that it may be arbitrarily far from the solution even if the loss is very small [Wang et al. 2022b, Section 4 Failure Mode of PINN on High-Dimensional Stochastic Optimal Control, ‘Discussio…]. For a part of this class, which contains the test problem below, the error is controlled by the largest values of the residual, in the equation and in the prescribed final values, once these are small [Wang et al. 2022b, Section 5 Solving HJB Equations with Adversarial Training]. The authors therefore trained against points with a large residual, which are searched anew in each step [Wang et al. 2022b, Section 5 Solving HJB Equations with Adversarial Training]. In their own test, a control problem with 100 variables, the relative error in the mean absolute value fell from 3.47% [Wang et al. 2022b, Table 1] to 0.27% [Wang et al. 2022b, Table 1]. In the root mean square it fell from 4.25% [Wang et al. 2022b, Table 1] to 0.33% [Wang et al. 2022b, Table 1].

The example shows that “no constant” can be a statement about the measure and not about the equation. A narrow peak in the residual is invisible in the mean square, and if the equation reacts to peaks, the mean square is the wrong loss.

**To remember.** If a small loss goes together with a large error, first check the boundary values, the points, the constant, and other solutions. Another measure helps if the equation reacts to something that the mean square does not see, such as narrow peaks. Near a critical value no measure helps.

## 8. Influence functions

**In short.** Often one number is needed and not the whole solution: a mean, a pressure drop, the friction at one place. For such a quantity one can calculate how strongly each place of the residual acts on it. This influence function solves a second equation, the adjoint equation. In a linear equation with correct boundary values, the error of the quantity is the residual, weighted with the influence function. A large residual at a place without influence does no harm, and a small one at a sensitive place does.

### Two equations with two unknowns

The idea needs only a system of two equations:

$$
2u_1 + u_2 = 1, \qquad -u_1 + u_2 = 0 .
$$

Its solution is $u_1 = u_2 = 1/3$. Suppose that only $u_2$ is of interest. How much would $u_2$ change if the right side of the first equation were larger by a small amount, or that of the second?

Multiply the first equation by a number $\Psi_1$ and the second by $\Psi_2$, and add them. The left side becomes

$$
(2\Psi_1 - \Psi_2)\,u_1 + (\Psi_1 + \Psi_2)\,u_2 .
$$

Choose the two multipliers such that this is exactly $u_2$. Then the factor of $u_1$ has to be 0 and the factor of $u_2$ has to be 1:

$$
2\Psi_1 - \Psi_2 = 0, \qquad \Psi_1 + \Psi_2 = 1 .
$$

The solution is $\Psi_1 = 1/3$ and $\Psi_2 = 2/3$. For *any* right sides $b_1$ and $b_2$, it follows that $u_2 = \tfrac13b_1 + \tfrac23b_2$. The multipliers are the influences of the two equations on the output.

> **Calculation.** Two unknowns, solved twice: 2u₁ + u₂ = 1 and −u₁ + u₂ = 0 give u₁ = u₂ = 1/3; Transposed: 2Ψ₁ − Ψ₂ = 0 and Ψ₁ + Ψ₂ = 1 give Ψ₁ = 1/3, Ψ₂ = 2/3; Check: Ψ₁ × 1 + Ψ₂ × 0 = 1/3 = u₂

The system for the multipliers contains the same coefficients as the original one, with rows and columns exchanged. In matrix form, the original is $A\mathbf u = \mathbf b$, and the second one is $A^{\mathsf T}\boldsymbol\Psi = \mathbf g$, where $\mathbf g = (0, 1)$ says which output is meant. It is called the *adjoint system*.

Readers who know backpropagation have met this before. There, each layer receives a number for each of its results: how strongly the loss depends on it. These numbers are passed from the last layer to the first, through the transposed matrix of each layer. In a system of equations there is no first and last, since all unknowns depend on each other, and the numbers have to be found together by solving the transposed system. In a lecture note on the subject, backpropagation is the name that adjoint methods have for neural networks [Johnson 2021, Section 1 Introduction].

Now let an approximate solution be $(0.40, 0.30)$. Its residuals, left side minus right side, are 0.10 in the first equation and −0.10 in the second. The error of $u_2$ is the sum of the residuals, weighted with the influences: $\tfrac13 \times 0.10 - \tfrac23 \times 0.10 = -0.033$. This is exact, as $0.30 - 0.333$ shows.

> **Calculation.** Residual and error of the guess (0.40, 0.30): First equation: 2 × 0.40 + 0.30 − 1 = 0.10; Second equation: −0.40 + 0.30 − 0 = −0.10; Weighted: 1/3 × 0.10 − 2/3 × 0.10 = −0.033; Direct: 0.30 − 0.333 = −0.033

**To remember.** The adjoint system answers how strongly one output depends on each equation. It has the transposed matrix, and it costs one more solution.

### The influence function of the rod

For the rod, the sum over two equations becomes an integral over all positions. Let the wanted quantity be a weighted mean of the temperature, $J = \int_0^1 g(x)\,u(x)\,dx$ with a given weight $g$. For the plain mean, $g = 1$. Multiply the equation $-u'' = f$ by a function $\Psi(x)$ that is zero at both ends, and integrate by parts *twice*. All terms at the ends vanish, because $u$ and $\Psi$ are zero there. Both derivatives move to $\Psi$:

$$
\int_0^1 \Psi\,f\,dx = -\int_0^1 \Psi\,u''\,dx = -\int_0^1 \Psi''\,u\,dx .
$$

Choose $\Psi$ such that $-\Psi'' = g$. Then the right side is $J$, and

$$
J = \int_0^1 \Psi(x)\,f(x)\,dx .
$$

The function $\Psi$ is the influence function. Its value at a position says how much $J$ rises if a unit of heating is added there. The equation for it is the adjoint problem. In the literature, such solutions give the influence of an arbitrary source on the quantity of interest [Giles and Pierce 2000, 2.3. PHYSICAL INTERPRETATION].

For the rod, the adjoint equation is the same as the original one, with $g$ as the source. This is a special property of symmetric equations. For a flowing liquid the direction of the flow is reversed in the adjoint equation. This makes sense: what happens at the outlet depends on what was added upstream, so the influence extends against the flow.

Since the error satisfies the same equation with the source $\mathcal R$, the same step gives the error of the quantity:

$$
J(u_\theta) - J(u) = \int_0^1 \Psi(x)\,\mathcal R(x)\,dx .
$$

This is an equality and no bound. It requires a linear equation, a linear quantity, and correct values at the ends.

**The mean temperature of the network.** For the mean, $-\Psi'' = 1$ gives $\Psi = x(1-x)/2$. Heating in the middle raises the mean most, and heating next to the ends hardly at all. For the curve $10\sin(\pi x)$, the weighted residual is −0.30 °C. The mean temperature is thus too low by 4.5%, in agreement with the direct calculation.

> **Calculation.** Error of the mean temperature for the curve 10 sin(πx): Directly: 20 ÷ π − 6.667 = −0.30 °C; From the residual, weighted with x(1 − x)/2: −0.30 °C; Relative: 4.5%

Now add a wave of 8 °C with two half-waves to the curve, warmer on the left and colder on the right. The residual rises from 34.9 to 226 °C, and the error of the temperature from 0.36 to 5.7 °C. The error of the mean remains −0.30 °C, because the influence function is symmetric, and the two halves cancel.

> **Calculation.** The same curve with an added wave of 8 sin(2πx) °C: Root mean square of the residual: 226 °C instead of 34.9 °C; Root mean square of the error: 5.7 °C instead of 0.36 °C; Contribution to the mean temperature: 0, because the two halves cancel

**To remember.** For a linear equation and correct boundary values, the error of a linear quantity is the residual, weighted with the influence function of this quantity. It can be small for a large residual, and large for a small one.

### Three quantities of the same rod

Each quantity has its own influence function. Three are typical.

**The mean temperature** has the parabola above. All places count, those in the middle most.

**The temperature at a sensor** in the middle has an influence function that rises in a straight line from 0 at the ends to 1/4 at the sensor. It has a kink there, like the temperature of the rod with the wire, because its source is concentrated at one point.

**The heat that leaves through the left end** is the slope $u'(0)$. Here the multiplier is $1 - x$, which is 1 at the left end and 0 at the right. Multiply $-u'' = f$ by it, and integrate by parts once:

$$
\int_0^1 (1-x)\,f\,dx = u'(0) - \int_0^1 u'\,dx = u'(0) .
$$

The last integral is $u(1) - u(0)$, which is zero. So the influence function is $1 - x$. For the heating of 80 °C it gives $80 \times \tfrac12 = 40$ °C per length, the slope of the exact parabola. Heat that is produced close to the left end leaves almost entirely through it, and heat from the other side only to a small part. A residual directly at the end, which is almost irrelevant for the mean, has the full weight here.

A uniform residual of 0.8 °C changes the mean by 0.067 °C, the middle by 0.1 °C, and the slope at the left end by 0.4 °C per length.

> **Calculation.** Three sensors, a uniform residual of 0.8 °C: Mean: 0.8 × area under x(1 − x)/2 = 0.8 ÷ 12 = 0.067 °C; Temperature in the middle: 0.8 × area of a triangle of height 1/4 = 0.8 ÷ 8 = 0.1 °C; Slope at the left end: 0.8 × area of a triangle of height 1 = 0.4 °C per length

**The same networks, another quantity.** For the curve $10\sin(\pi x)$, the heat leaving through the left end is too low by 21%, although the mean is wrong by only 4.5%. With the added wave, the mean is still wrong by 4.5%, and the heat through the left end is too high by 104%. Figure 9 compares the three quantities for a residual in one zone.

> **Calculation.** Heat leaving through the left end: Exact slope: 40 °C per length. Curve 10 sin(πx): 10π = 31.4; From the residual, weighted with 1 − x: 8.6 too low, or 21%; With the added wave: 31.4 + 16π = 81.7, so 41.7 too high, or 104%

**Figure 9.** The same residual matters or not, depending on its place and on the quantity. Above, the influence function of the chosen quantity and a zone in which the network has a residual of 80 °C. Below, the temperature error that this zone causes. *Try:* move the zone to the left end, and compare the three quantities. *Simplified:* one zone with a constant residual, one tenth of the rod wide.

In an artery the two most common quantities differ in the same way. The flow rate has an influence function that is largest on the axis and zero at the wall. For the friction at the wall, the wall shear stress, every ring of the cross-section counts in proportion to its area, and the wall has the same weight as the axis. This follows from the balance of forces: the friction carries the whole pressure gradient, and a residual is an additional one. A residual close to the wall therefore hardly changes the flow rate, but it has its full weight in the wall shear stress. The table in the lecture **pn1**, section 5, shows this for single waves.

The influence function is useful for a network in two ways. It turns a residual into the error of the wanted quantity, and it shows where collocation points and a small residual are needed most. It does not replace the sum over the whole domain. Let the residual be zero in the middle half of the rod, where the influence on the mean is largest, and 80 °C in the two outer quarters. The mean is then still too high by 2.1 °C, or 31%.

> **Calculation.** A residual only where the influence is small: Area under x(1 − x)/2 from 0 to 1/4: 0.0130; Two quarters: 2 × 0.0130 × 80 = 2.1 °C, divided by 6.67 = 31%

**To remember.** Decide first which quantity is needed. Then weight the residual with its influence function over the whole domain. A residual that is small only where the influence is largest is not enough.

#### Research: conditions and limits (research level)

Without the sign of the residual, the influence function gives a bound. By the Cauchy–Schwarz inequality, the error of the quantity is at most $\|\Psi\|\,\|\mathcal R\|$. For the mean temperature and the curve $10\sin(\pi x)$, this is 3.2 °C, eleven times the actual value of 0.30 °C. The factor $\|\Psi\|$ is the constant of Section 4 for a single quantity.

> **Calculation.** Limit for the error of the mean: Root mean square of x(1 − x)/2: 0.0913; Times the residual of 34.9 °C: 3.2 °C; Actual: 0.30 °C. Ratio 11

Terms at the ends

If the values at the ends are wrong or the quantity itself lies at an end, additional terms appear.

**Wrong end values.** Integration by parts then leaves

$$
J(u_\theta) - J(u) = \int_0^1 \Psi\,\mathcal R\,dx - \Psi'(1)\,e(1) + \Psi'(0)\,e(0) .
$$

For the mean, $\Psi'(0) = \tfrac12$ and $\Psi'(1) = -\tfrac12$. A network that is too warm by 0.5 °C everywhere has the residual zero, and the formula gives $0.25 + 0.25 = 0.5$ °C, as it must.

**A quantity at an end.** Let the right end be insulated, $u'(1) = 0$, and let the quantity be the mean plus the temperature at this end. The influence function then needs the slope 1 at the right end instead of 0. For a heating of 1, $\Psi = 2x - x^2/2$ gives the correct value 5/6. With the slope 0 one obtains 1/3, the mean alone. In general, quantities at the boundary enter the conditions of the adjoint equation, and quantities inside enter its source.

> **Calculation.** A mean plus the temperature of the right end, heating 1, right end insulated: Exact temperature: x − x²/2, mean 1/3, right end 1/2, sum 5/6; Influence function with slope 1 at the right end: 2x − x²/2, its area 1 − 1/6 = 5/6; With slope 0 at the right end: x − x²/2, area 1/3, so the end is missing

**To remember.** The adjoint equation has boundary conditions of its own. They follow from the boundary terms, and copying those of the original equation can be wrong.

Definition of the adjoint operator, and a case without an influence function

The transposition of a matrix has a counterpart for equations, and it has the same gaps.

Write a linear equation as $\mathcal L u = f$. The adjoint operator $\mathcal L^*$ is defined by $\int \Psi\,(\mathcal L u) = \int (\mathcal L^*\Psi)\,u$ for all $u$ and $\Psi$ that satisfy their boundary conditions. Integration by parts constructs it. The rod, also with a variable conductivity, is self-adjoint, $\mathcal L^* = \mathcal L$. For $\mathcal L u = -\varepsilon u'' + u'$ with zero end values, $\mathcal L^*\Psi = -\varepsilon\Psi'' - \Psi'$.

The adjoint equation need not have a solution. If both ends are insulated, the rod has no steady state for a heating of 1, and the temperature is determined only up to a constant. The mean temperature then depends on this constant, which no source influences, and there is no influence function for it.

If a quantity has no influence function, the equation does not determine this quantity, or it determines it without a constant, as in Section 6.

Error estimates for finite element solutions

For a solution from the same finite elements, the formula looks useless at first, because it gives zero for every test function of the method.

A Galerkin solution $u_h$ is a sum of its own test functions. They form the set $V_h$, and $u_h$ satisfies the weak form for all of them. Its residual, weighted with any $\Psi_h$ of this set, is therefore zero. The error of the quantity is

$$
J(u_h) - J(u) = \int \mathcal R\,(\Psi - \Psi_h)\,dx ,
$$

read as a weak residual at the kinks. Only the part of the influence function that the elements cannot represent contributes. This explains why quantities are often more accurate than the solution. Written as a sum over the elements, it shows which element has to be refined for this quantity, and this is called the dual-weighted residual method. The influence function has to be calculated with finer elements than the solution. With the same ones, the estimate is exactly zero.

If the error itself is chosen as the weight, the same step gives a bound for the whole error from the residual in each element and the size of the element (Clason 2017).

An error estimate that is calculated with the same elements as the solution reports zero, and this is no sign of accuracy.

## 9. Gradients through a solver

**In short.** The influence function also answers how a quantity changes if the equation itself is changed, for example the conductivity of the rod at each place. A change of the equation acts like a residual. After one solution of the equation and one of the adjoint equation, the derivatives with respect to all parameters are known, whether there are ten or a million. This makes it possible to fit many parameters to measurements and to train a network inside a solver.

### Two unknowns again

Give two coefficients of the small system names:

$$
m_1u_1 + u_2 = 1, \qquad -u_1 + m_2u_2 = 0 ,
$$

with $m_1 = 2$ and $m_2 = 1$ as before. How does $u_2$ change if $m_1$ is raised by a small $\delta$? The old solution no longer satisfies the first equation. It has the residual $\delta\,u_1$ there. By Section 8, the old value of $u_2$ differs from the new one by the influence times the residual, $\Psi_1\,\delta\,u_1$. The new value is thus lower by this amount, and

$$
\frac{\partial u_2}{\partial m_1} = -\Psi_1u_1 = -\frac19, \qquad \frac{\partial u_2}{\partial m_2} = -\Psi_2u_2 = -\frac29 .
$$

The direct formula $u_2 = 1/(m_1m_2 + 1)$ gives the same. Each derivative is a product of two known numbers. No further system had to be solved.

> **Calculation.** The gradient with two unknowns: m₁ multiplies u₁ in the first equation: −Ψ₁ × u₁ = −1/3 × 1/3 = −1/9; m₂ multiplies u₂ in the second equation: −Ψ₂ × u₂ = −2/3 × 1/3 = −2/9; Direct: u₂ = 1 ÷ (m₁m₂ + 1), at (2, 1) the derivatives are −1/9 and −2/9

### The conductivity at ten places

Divide the rod into ten equal pieces, and ask how the mean temperature depends on the conductivity of each. The direct way raises the conductivity of one piece by a little, solves the equation again, and compares. With ten pieces this takes eleven solutions.

The other way takes two. Change the conductivity from 1 to $1 + \delta K(x)$. The old temperature then has a weak residual, which is $\int \delta K\,u'v'\,dx$ for the test function $v$. The influence function takes the place of the test function, and the change of the mean is, for small $\delta K$,

$$
\delta J = -\int_0^1 \delta K(x)\;u'(x)\,\Psi'(x)\,dx .
$$

The product of the two slopes, $u'\Psi'$, shows where the conductivity matters. Near the ends both slopes are large, because the whole heat has to pass there. In the middle both are zero, no heat flows, and the conductivity has no effect.

**Ten derivatives from two solutions.** Raising the conductivity of the outermost tenth by 10% lowers the mean temperature by 0.16 °C. The same change in a piece next to the middle lowers it by 0.003 °C, 60 times less. For the outermost piece, a new solution with the changed conductivity gives 0.15 °C. With a change of 50% it gives 0.56 °C, and the derivative predicts 0.81 °C. A derivative describes small changes only, as Figure 10 shows.

> **Calculation.** Conductivity of one tenth of the rod raised by 10%: Change of the mean: −0.1 × area under 20(1 − 2x)² over the piece; Outermost piece: −0.1 × 20 × (1 − 0.8³) ÷ 6 = −0.163 °C; Piece next to the middle: −0.1 × 20 × 0.2³ ÷ 6 = −0.0027 °C; Ratio: 61; All ten together: −0.67 °C, or 10% of 6.67 °C

> **Calculation.** The outermost piece, solved again with the changed conductivity: Conductivity raised by 10%: −0.149 °C, from the gradient −0.163 °C; Raised by 50%: −0.56 °C, from the gradient −0.81 °C

**Figure 10.** One solution for the influence function gives all ten derivatives. The bars show the predicted change of the quantity if the conductivity of one piece is raised. The dots show the change after solving the equation again, once for each piece. *Try:* raise the change from 1% to 50%, and watch the dots leave the bars. Then choose the temperature in the middle as the quantity. *Simplified:* a steady rod with ten pieces.

**To remember.** A change of a parameter leaves a residual in the old solution. Weighted with the influence function, it gives the derivative, for every parameter at once.

### The price

For one quantity and many parameters, the adjoint method needs one additional solution, with a cost that does not depend on the number of parameters [Johnson 2021, Section 1 Introduction]. What remains per parameter is a product, which is cheap. For the ten conductivities and the mean temperature, this made 2 solutions instead of 11. For one parameter and many quantities the direct way is better, because each quantity needs its own influence function. For one conductivity and the three quantities of Section 8, the direct way takes 2 solutions, and the adjoint method 4. The adjoint method wins if there are far fewer quantities than parameters [Giles and Pierce 2000, 2.2. DUALITY AND ADJOINT VARIABLES]. A training loss is one number, so training always belongs to this case.

> **Calculation.** Solutions needed for derivatives of the rod: Ten parameters, one quantity: direct 1 + 10 = 11, adjoint 1 + 1 = 2; One parameter, three quantities: direct 1 + 1 = 2, adjoint 1 + 3 = 4

If the equation is nonlinear, the solver has to iterate. The adjoint equation is still linear and is solved once, but its result is exact only if the iteration has converged.

If the equation contains time, the adjoint equation runs backwards from the last moment to the first. It starts from the quantity at the end and asks at each time how strongly the state influences it. For the derivatives with respect to the parameters, and in a nonlinear equation also for the adjoint equation itself, it needs the states of the forward calculation, and storing them makes the method expensive in memory [Johnson 2021, Section 6 Initial-value problems]. A flow with one million cells, four numbers in each, and 10,000 time steps has 40 billion numbers, or 320 gigabytes. A common way out stores only some states and recalculates the others, which is known as checkpointing [Sapienza et al. 2024, Section 3.3 Automatic differentiation, ‘3.3.2 Reverse mode’].

> **Calculation.** Memory for the states of a flow, an example: 1,000,000 cells × 4 numbers × 10,000 steps = 4 × 10¹⁰ numbers; 8 bytes each: 3.2 × 10¹¹ bytes = 320 gigabytes

Running backwards in time does not create the difficulty of Section 6 here: the adjoint of the heat equation smooths backwards in time, as the heat equation smooths forwards. For an equation that amplifies, the influence of an early state grows with the length of the interval. With $\gamma = 12$, one degree at the start, in the shape of one half-wave, makes 71 °C after 27 minutes, so the derivative is 71. Gradients become very large in this way, as in a deep network.

> **Calculation.** The influence of the start after 27 minutes, γ = 12: T = 2: exp(2 × 2.13) = 71

Solvers that iterate

The steps of an iterative solver need not be followed backwards.

If the equation is nonlinear, the solver has to iterate, but the adjoint equation is still linear, and it is solved once [Sapienza et al. 2024, Section 3.7 Discrete adjoint method, ‘3.7.1 Adjoint state equations’]. A program for automatic differentiation that is applied to the whole solver goes back through every iteration and stores all of them. One can instead apply the adjoint method to the final solution, without the steps that led to it [Johnson 2021, · AD tools often generate suboptimal code for iterative/approximate algorithms]. Both agree if the iteration has converged. If it was stopped early, the formula for the final solution is only approximate.

If a program for automatic differentiation runs out of memory in a solver, differentiate the final solution and not the iterations.

**To remember.** Use the adjoint method for one or a few quantities and many parameters. Check the memory for the time steps, and check that the solver has converged.

### Two orders of the same steps

There are two ways to a program. In the first, the equation is turned into a system of numbers, and the system is transposed. This is the discrete adjoint, and automatic differentiation of a solver gives the same. In the second, the adjoint equation is derived on paper and then solved with any suitable method, the continuous adjoint. The two generally give different numbers, and the difference is expected to shrink as the solver becomes more accurate [Sapienza et al. 2024, Section 3.9 Mathematical comparison of the methods, ‘3.9.4 Consistency: discrete and cont…].

The discrete adjoint has a practical advantage. It is the exact gradient of what the program calculates [Giles and Pierce 2000, 4. Relative Advantages of Two Approaches], so it can be tested by changing a parameter and running the program again. For a rod with ten cells, the derivative of the calculated mean differs by 1% from that of the exact mean (box in the Research part), and both are right, each for its own number. With the continuous adjoint, a small disagreement may be a mistake in the program or only the coarse grid.

What speaks for the continuous adjoint

The continuous adjoint has advantages in programming.

The continuous adjoint is simpler and needs less memory [Giles and Pierce 2000, 4. Relative Advantages of Two Approaches], according to the report of Giles and Pierce, which adds that the difference in memory is small if the discrete program does not store its matrix [Giles and Pierce 2000, 4. Relative Advantages of Two Approaches]. In principle, it can also use a grid of its own, finer where the influence function is steep.

Choose the discrete adjoint for exact gradients of an existing program, and the continuous one if that program cannot be transposed or differentiated.

### Fitting parameters and training in a solver

In an inverse problem, the parameters are wanted and some measurements are known. The quantity $J$ is then the misfit, half the sum of the squared differences between calculation and measurement. Its derivative with respect to the solution is the difference itself, at the places of the measurements. The adjoint equation is thus driven by the errors at the sensors, and it carries them back to the parameters. Each step of the fit costs one solution forward and one backward. In the lecture **cm9**, section 6, 81 stiffness values of a heart wall are found in this way, with 2 solutions per step instead of 82.

A network can take the place of the parameters, for example as an unknown law of friction inside a flow solver. The adjoint method gives the gradient up to the point where the network enters, and backpropagation continues from there to the weights. The lecture **fm4**, section 3, describes this training.

A PINN does without an adjoint solver. The unknown parameters are trained together with the weights, and the equation is only a part of the loss. This is simpler to program. In exchange, the solution satisfies the equation only approximately during the fit, and all questions of the earlier sections return: an error of the parameter can hide in the residual. The lecture **t3** compares the two ways.

Neither way creates information. If a whole family of conductivities gives the same measurements, the misfit does not change along this family, and the fit stops anywhere on it. If the misfit has several valleys, either way can also end in one that is not the deepest.

**To remember.** With an adjoint method, every candidate satisfies the solver’s equation, and the fit has only the misfit to reduce. In a PINN, equation and data compete in one loss. Ask in both cases whether the data determine the parameter.

#### Research: the formulas for systems (research level)

For a system $A(\mathbf m)\,\mathbf u = \mathbf b(\mathbf m)$ with the output $J = \mathbf g^{\mathsf T}\mathbf u$,

$$
A^{\mathsf T}\boldsymbol\Psi = \mathbf g, \qquad
\frac{dJ}{dm_i} = -\boldsymbol\Psi^{\mathsf T}\Big(\frac{\partial A}{\partial m_i}\,\mathbf u - \frac{\partial\mathbf b}{\partial m_i}\Big) .
$$

The bracket is the residual that a unit change of $m_i$ leaves in the old solution. Forgetting the transposition is a common mistake. In the example with two unknowns, it gives $+1/9$ instead of $-1/9$ for the first derivative and the correct value for the second, so a test of one parameter is not enough. The direct way, forward sensitivity, solves $A\,\partial\mathbf u/\partial m_i = \partial\mathbf b/\partial m_i - (\partial A/\partial m_i)\,\mathbf u$ once for each parameter.

> **Calculation.** The system without the transposition: 2a + b = 0 and −a + b = 1 give a = −1/3, b = 2/3; First derivative: −a × u₁ = +1/9, wrong; Second derivative: −b × u₂ = −2/9, correct

For a nonlinear system $\mathbf N(\mathbf u, \mathbf m) = \mathbf 0$ and an output $J(\mathbf u, \mathbf m)$,

$$
\Big(\frac{\partial\mathbf N}{\partial\mathbf u}\Big)^{\!\mathsf T}\boldsymbol\Psi = \Big(\frac{\partial J}{\partial\mathbf u}\Big)^{\!\mathsf T}, \qquad
\frac{dJ}{dm_i} = \frac{\partial J}{\partial m_i} - \boldsymbol\Psi^{\mathsf T}\frac{\partial\mathbf N}{\partial m_i} .
$$

The matrix $\partial\mathbf N/\partial\mathbf u$ has to be invertible at the solution. Where two solutions of a nonlinear equation meet, it is not, and the derivative does not exist.

The two adjoints in numbers

For a rod with a heating of 1, the derivative of the exact mean and that of a program can be calculated by hand, and they differ by one per cent.

Let the conductivity be $1 + s\,x$, and let $J$ be the mean temperature. From the formula with the integral, the derivative at $s = 0$ is $-\int x\,(1-2x)^2/4\,dx = -1/24$. A program with ten cells, which takes the conductivity at the middle of each cell, has a mean temperature of its own, and the exact derivative of this number is $-(1 - h^2)/24$ with $h = 0.1$, one per cent smaller. The difference comes from the integral, which the program approximates by a sum over ten points. Both numbers are correct, for two slightly different quantities. A program for the continuous adjoint on the same ten cells, with straight lines between the points, would also give the second number.

> **Calculation.** Derivative of the mean for a conductivity 1 + sx, heating 1: From the formula: −1/24 = −0.0417; From a program with ten cells: −(1 − 0.1²) ÷ 24 = −0.0413, 1% smaller

Test a gradient against the program for which it was made. An agreement to many digits is expected only for the discrete adjoint.

## 10. Losses, papers, and the report

**In short.** Each way to measure a residual gives a loss, and each loss controls something else. None is best for every equation. In a paper, the loss, the equation with its constant, the boundary error, and the wanted quantity belong together. With them, the report on the rod can be answered: depending on the equation, the same residual of 1% allows an error between less than 0.1 °C and no limit at all.

### The kinds of loss

| Loss                                         | What it controls                                         | What it can miss                                                   |
|:---------------------------------------------|:---------------------------------------------------------|:-------------------------------------------------------------------|
| Mean square of the strong residual at points | the residual at these points                             | the space between the points, point sources, jumps of the material |
| Weak residual for a set of test functions    | the equation as far as the test functions see it         | errors finer than the test functions, inexact integrals            |
| Energy                                       | the slope of the error, if the ends are correct          | the distance from the minimum, which is unknown, inexact integrals |
| Largest residual                             | narrow peaks                                             | wrong end values, and every peak that the search does not find     |
| Strong residual and its derivatives          | slopes of the error more strictly, smooth solutions only | solutions with kinks                                               |
| Residual weighted in the order of time       | the order of the training, early times first             | the growth itself, which remains, and errors at the boundary       |
| Residual weighted with an influence function | one chosen quantity                                      | every other quantity                                               |
| Boundary and data terms                      | wrong end values, the choice among several solutions     | the equation itself                                                |

Kinds of loss. The descriptions assume a linear equation with a known constant unless the text says otherwise.

The last row is a part of every loss and not an alternative. The relative weight of the terms is a question of training and is treated in the lecture **pn3**, section 5. The constant of this lecture gives one orientation: for the plain rod, a boundary error enters the bound with the factor 1, and a residual with the factor $C$. If the equation amplifies, the factor of the boundary error can be much larger than 1 (Section 4).

The fifth row deserves a remark. Adding the derivative of the residual to the loss demands that the residual is not only small but also flat. This makes sense if the true solution is smooth. It raises the number of derivatives that the training has to calculate by one, and it gives even more weight to short waves.

**To remember.** Choose the loss from the wanted quantity and the weakness of the equation: weak or energy form for kinks, weights in time if early errors grow, the largest value if the equation reacts to peaks, and the influence function for one quantity. No choice removes a large constant near a critical value.

### What to check in a paper

The following questions are in the order in which they are easiest to answer.

1.  **Is the error reported at all?** A small residual is no result about the solution. Look for a comparison with an exact solution, a trusted solver, or a measurement.
2.  **Which measure?** Largest or typical value, function or slope, and divided by what. A network that returns 0 °C everywhere in our rod is wrong by 100% in degrees Celsius, and by 2.6% if the same temperatures are given in kelvin. [Calculation: The same error, divided by two numbers: Root mean square of the error: 7.30 °C; In degrees Celsius: 7.30 ÷ 7.30 = 100%; In kelvin: 7.30 ÷ 279.8 = 2.6%]
3.  **At which points?** Was the residual evaluated at new points, and do they include the critical regions?
4.  **How large is the error at the boundary and at the start?** The residual does not contain it.
5.  **Which constant?** Is the equation damping, amplifying, or close to a critical value? Is a value of the constant given, or only its existence?
6.  **How long is the interval of time**, compared with the time in which a disturbance doubles? Does the solution itself grow as fast?
7.  **Is the problem reversed?** If causes are calculated from effects, which limit on the solution was assumed?
8.  **Can there be several solutions?** If so, how was the right one identified?
9.  **Which quantity is needed**, and was its error measured directly?

### The report, read again

The report said: “The root mean square of the residual is 1% of the heating.” For our rod this is 0.8 °C. The table collects what it means. It assumes correct values at the ends and, where time matters, a correct start.

| Equation                                           | Constant |             Error allowed, at most |
|:---------------------------------------------------|---------:|-----------------------------------:|
| Plain rod                                          |    0.101 |                           0.082 °C |
| Rod ten times as long, same residual per volume    |     10.1 |                             8.2 °C |
| Flowing liquid, $\varepsilon = 0.01$, temperature              |     0.62 |                            0.50 °C |
| Flowing liquid, $\varepsilon = 0.01$, slope                    |      7.0 |                  5.7 °C per length |
| Self-heating close to the critical value, $\gamma = 9.8$ |     14.4 |                            11.5 °C |
| Self-heating at the critical value                 |     none |                           no limit |
| Plain rod in time, after any time                  |    0.101 |                           0.082 °C |
| Self-heating $\gamma = 12$, after 27 minutes            |     32.8 |                            26.3 °C |
| Cooling rod, calculated backwards                  |     none | no limit without further knowledge |

The same residual in nine cases. For the long rod, the constant refers to the residual in the scaling of the short one, and with the same heating per volume its temperature is 100 times as high as well. [Calculation: The entries of the table: Long rod: 100 × 0.1013 = 10.1, times 0.8 °C; Flowing liquid: 0.62 × 0.8 = 0.50 °C and 7.04 × 0.8 = 5.63, rounded up 5.7 °C per length; Self-heating 9.8: 14.4 × 0.8 = 11.5 °C; Growth over T = 2: (exp(4.26) − 1) ÷ 2.13 = 33, times 0.8 °C = 26.2 °C, rounded up 26.3 °C]

**An answer to the report.** The sentence is enough for an engineer who knows that the rod is plain, that the ends are correct, and that the residual was averaged over the whole rod. The temperature is then known to better than 0.1 °C in the root mean square. Without this knowledge, the sentence describes the training and not the temperature. The author of the report could have added one line: “The ends are imposed exactly, the residual was evaluated at 10,000 new points and has no sharp peaks, and the constant of the equation is 0.101, so the error is below 0.1 °C in the root mean square.”

The errors in the table are the worst cases for a residual of this size. Actual errors can be much smaller, as the curve $10\sin(\pi x)$ showed. They need not be. If the heights of the waves are trained directly by gradient descent on the loss, the short waves are corrected first. In the plain rod, what remains is a residual in one half-wave, and this is the worst case. A sharper statement about the error therefore needs more knowledge of the residual than its size.

> **Calculation.** What a simple training leaves over: Unknowns: the heights of the waves, start at zero, small steps; The residual of the wave k falls like exp(−c k⁴ t); When the first wave has fallen to one half, the third has the factor 0.5^81, practically zero; The remaining residual is 45% of the heating, and its error is equal to the limit, 3.65 °C

**To remember.** For a linear equation, a residual becomes a statement about the error with three additions: the constant of the equation, the error at the boundary and the start, and the points at which the residual was evaluated.

## Summary

A network that is trained on an equation reports how well the equation is satisfied. The lecture has followed the way from this number to the error of the solution.

**Residual and error.** For a linear equation, the error obeys the same equation, with the residual as its source and the boundary errors as its boundary values. In the plain rod, long waves of one sign cause large errors, and short alternating ones almost none.

**Measures.** A function has several sizes. The loss is the mean square of the residual at the chosen points. The weak form replaces values at points by weighted means and needs one derivative less. The same holds for the energy, if the equation has an energy.

**The constant.** It belongs to the equation, and training does not change it. For the plain rod it grows with the square of the length. With self-heating it grows without limit near the critical value. For heat run backwards it does not exist, and a limit on the solution has to replace it.

**Time.** In an equation that damps, old errors are forgotten. In one that amplifies, they can grow exponentially, and early residuals count most.

**Nonlinear equations.** The constant can depend on the state, and a zero residual may belong to an unwanted solution.

**Quantities and gradients.** For a linear equation, the influence function of a quantity shows which part of the residual matters for it. The same function gives the derivatives with respect to all parameters for the price of one more solution.

**To remember.** If you remember one line from this lecture, let it be this: for a linear equation, the error solves the same equation with the residual as its source. Everything else is the question of what this equation does with a source and with errors at the boundary.

## Open questions

- **How can the constant be calculated for realistic problems?** For blood flow in a real geometry, usable numbers are rare. Bounds from theorems are often so large that they say nothing, and estimates from a second, rough solution are not guaranteed.
- **Which loss fits which equation?** For the rod, the natural measure of the residual is known. For nonlinear equations in many dimensions, the choice of the loss is mostly made by trial.
- **How can a network report its own error?** An estimate that is calculated after the training, with an influence function or a rough solver, costs time. It is open when this is still cheaper than a conventional solver.
- **How does one recognise an unwanted solution?** A residual cannot do this. Systematic searches for several solutions with networks are an active subject.

## Check yourself

1.  To the exact temperature of the plain rod, a network adds the error $0.5\sin(2\pi x)$ °C. How large is the residual at its highest point? How wrong is the mean temperature?
2.  For the plain rod, a residual of 0.4 °C is reported in the root mean square. Give a limit for the error if the ends are correct. How does it change if the self-heating is $\gamma = 8$? How does it change without self-heating if one end is wrong by 0.3 °C?
3.  Two networks solve the equation of the plain rod, both with correct ends. The first has a residual of 2 °C in the shape of ten half-waves, the second one of 0.5 °C in the shape of one half-wave, both given as heights. Which is more accurate?
4.  A rod with the self-heating $\gamma = 11$ is calculated over 40 minutes with a residual of 0.5 °C at each time, a correct start, and correct ends. Does this information show that the result is useful? What is the answer for $\gamma = 0$?
5.  A learned step makes an error of 0.01 °C each time, and the exact step multiplies earlier errors by 1.02. What is the largest error after 200 steps? What changes if the factor is 0.98?
6.  A cooling rod is calculated backwards, halfway from the measurement to the start. The measurement is accurate to 0.02 °C, and the error of the start is at most 20 °C. Give a limit for the error. What does a measurement gain that is 100 times more accurate?
7.  In the plain rod with correct ends, a network has a residual of 80 °C in a zone directly at the right end, one tenth of the rod wide, and none elsewhere. Which of the three quantities of Section 8 is affected most, compared with its exact value? Which least? (The exact values are 6.7 °C for the mean, 10 °C for the middle, and 40 °C per length for the slope at the left end.)
8.  A flow solver has 500 unknown parameters, and the misfit to the measurements is one number. How many solutions does one gradient cost with separate changes, and how many with the adjoint method? What is the answer for three quantities in the adjoint method?
9.  Derive the weak form of $-u'' + u = f$ with $u(0) = u(1) = 0$. Which derivatives of $u$ remain?
10. A paper on a PINN for a steady nonlinear equation reports a residual close to zero and no comparison with another calculation. Name two reasons why the solution can still be wrong.

Answers

The answers follow in the order of the questions.

1.  The wave has two half-waves, so the factor is $(2\pi)^2 = 39.5$. The residual reaches 19.7 °C, a quarter of the heating. The mean temperature is correct, because the two halves of the wave cancel. [Calculation: Exercise 1: Residual: (2π)² × 0.5 = 39.5 × 0.5 = 19.7 °C; Mean temperature: the two halves cancel, 0; Temperature error: 0.5 ÷ √2 = 0.35 °C, and the largest is 0.5 °C]
2.  At most 0.041 °C with correct ends. With $\gamma = 8$ the constant is $1/(9.87 - 8) = 0.53$, and the limit is 0.22 °C. With the wrong end and no self-heating, it is about 0.34 °C, almost entirely from the end. The answer 0.21 °C is right as well. It uses the root mean square of the straight line, 0.17 °C, instead of its largest value. [Calculation: Exercise 2: Without self-heating: 0.4 ÷ 9.87 = 0.041 °C; With γ = 8: 0.4 ÷ (9.87 − 8) = 0.22 °C; With the error of 0.3 °C at one end, no self-heating: 0.041 + 0.3 = 0.34 °C; With the root mean square of the line: 0.041 + 0.3 ÷ √3 = 0.21 °C]
3.  The first. Its error has the height 2 ÷ 987 = 0.002 °C, and that of the second 0.5 ÷ 9.87 = 0.05 °C. The network with the larger residual is 25 times more accurate. [Calculation: Exercise 3: Ten half-waves: 2 ÷ 987 = 0.0020 °C; One half-wave: 0.5 ÷ 9.87 = 0.051 °C; Ratio: 25]
4.  No. The growth rate is 1.13, and 40 minutes are 3 units of time. The limit is 13 °C, more than the temperature in the middle. The result can still be good: a residual in the shape of two half-waves would make an error below 0.02 °C. The size of the residual does not tell which case it is. For $\gamma = 0$ the limit is 0.051 °C, and the result is useful. [Calculation: Exercise 4: Rate 11 − 9.87 = 1.13 per unit of 800 s; 40 minutes are 2,400 ÷ 800 = 3 units: 0.5 × (exp(3.39) − 1) ÷ 1.13 = 13 °C; Two half-waves: 0.5 ÷ (39.5 − 11) = 0.018 °C; For γ = 0: 0.5 ÷ 9.87 = 0.051 °C]
5.  Up to 26 °C, against 2 °C if the errors were only added. With the factor 0.98 the sum stays below 0.5 °C, however many steps follow. [Calculation: Exercise 5: Factor per step 1.02, 200 steps; 0.01 × (1.02²⁰⁰ − 1) ÷ 0.02 = 26 °C; Factor 0.98: 0.01 ÷ 0.02 = 0.5 °C at most, 0.49 °C after 200 steps]
6.  At most $\sqrt{20 \times 0.02}$, about 0.63 °C. The better measurement lowers the limit by a factor of 10, to 0.063 °C. [Calculation: Exercise 6: √(20 × 0.02) = 0.63 °C; With 0.0002 °C: √(20 × 0.0002) = 0.063 °C, ten times smaller]
7.  The influence functions near the right end are small for all three. Averaged over the zone they are 0.023 for the mean, 0.025 for the middle, and 0.05 for the slope at the left end. Multiplied by 80 °C and the width 0.1, this gives errors of 0.19 °C, 0.2 °C, and 0.4 °C per length, or 2.8%, 2.0%, and 1.0% of the exact values. [Calculation: Exercise 7: Mean: 80 × 0.00233 = 0.19 °C, divided by 6.67 = 2.8%; Middle: 80 × 0.0025 = 0.2 °C, divided by 10 = 2.0%; Left end: 80 × 0.005 = 0.4 °C per length, divided by 40 = 1.0%; Right end, weight x: 80 × 0.095 = 7.6, divided by 40 = 19%] The mean is affected most and the heat at the left end least. The heat that leaves through the *right* end, which the question did not mention, would be wrong by 19%.
8.  Separate changes cost 501 solutions. The adjoint method costs 2, and for three quantities 4, if the equation is linear. [Calculation: Exercise 8: Separate runs: 1 + 500 = 501 solutions; With the influence function: 2 solutions for one quantity, 1 + 3 = 4 for three]
9.  Multiply by a test function $v$ that is zero at both ends, integrate, and integrate the first term by parts: $\int u'v' + \int u\,v = \int f v$ for every $v$. Only the first derivative of $u$ remains.
10. Several answers are right. The network may have found another solution of the same equation. The boundary values may be wrong. The residual may have been evaluated only at the training points. The constant may be large in the state that was calculated.

## Limits of the evidence

- **The rod and the report are constructed.** All temperatures and bounds are our own calculations for one-dimensional equations that can be solved on paper. They show what is possible and why, and not how often it happens in published networks.
- **The bounds are worst cases.** They hold for every residual of the given size. The error of a trained network can be much smaller or close to the limit, and the size of the residual does not tell which.
- **Self-heating was chosen for its clarity.** In a steel rod the effect would be much weaker than in our examples. Flow in arteries has other sources of amplification, and their constants have to be found for each case.
- **One constant is numerical only.** The values for the temperature in a flowing liquid come from a calculation on a fine grid for three values of $\varepsilon$, and we did not prove a limit for all of them.
- **Standard mathematics is stated without a source.** Definitions, inequalities, and derivations that stand in textbooks have no note in the margin. Statements on single studies have one. The general facts on logarithmic stability, the three-balls inequality, and Carleman estimates are given from general knowledge, as are the remark on several steady flows in a widened channel and the one on electrodes on the chest.
- **The studies on networks are few.** The error estimator, the causal weights, the training against the largest residual, and the analysis of rollouts each come from one paper, tested by its own authors.

Table of evidence

Each source that carries a statement in the text is listed here with the kind of evidence behind it.

| Statement                                                               | Source                                      | Kind of evidence                                    | Extent                     |
|:------------------------------------------------------------------------|:--------------------------------------------|:----------------------------------------------------|:---------------------------|
| Essential and natural conditions, existence, Galerkin error             | Clason 2017                                 | lecture notes with proofs                           | none                       |
| Peaks as test functions, errors of the integrals                        | Kharazmi et al. 2020                        | methods article, preprint                           | own test cases             |
| Penalty for the boundary in the energy method                           | E and Yu 2017                               | methods article, preprint                           | one example                |
| Form of stability bounds, and their limits                              | De Ryck and Mishra 2024                     | review by authors of many of the theorems, preprint | none                       |
| Loss can be small and the error large, training on the largest residual | Wang et al. 2022b                           | theorem and own tests, preprint                     | 100 and 250 variables      |
| Error estimator in time                                                 | Hillebrecht and Unger 2022                  | theorem and own tests, preprint                     | heat equation quoted here  |
| Later times are fitted first                                            | Wang et al. 2022a                           | analysis and own tests, preprint                    | several equations          |
| Small amplitudes matter in rollouts                                     | Lippe et al. 2023                           | analysis and own tests, preprint                    | several learned solvers    |
| Amplification in nonlinear evolutions                                   | Bressan 2009                                | lecture notes                                       | proof not in the text held |
| Conditional stability for PINNs                                         | Mishra and Molinaro 2020b                   | theorem and own tests, preprint                     | linear equations           |
| Adjoint method, cost, memory                                            | Johnson 2021, Giles and Pierce 2000         | lecture notes, report                               | none                       |
| Discrete and continuous adjoint                                         | Giles and Pierce 2000, Sapienza et al. 2024 | report, review                                      | none                       |

The mathematics is textbook material. What networks do in practice rests on tests by the authors of the methods.

## Further reading

- **The weak form and finite elements:** Clason gives a short and complete introduction, whose first pages start from the same equation as this lecture (Clason 2017).
- **The adjoint method:** Johnson explains it on a few pages with systems of equations (Johnson 2021). Giles and Pierce start from the influence of a source and continue to the design of wings (Giles and Pierce 2000).
- **Gradients through solvers:** Sapienza and others compare all common ways in one review (Sapienza et al. 2024).
- **Error bounds for PINNs:** De Ryck and Mishra collect the theory (De Ryck and Mishra 2024). Wang and others show a case in which the usual loss fails (Wang et al. 2022b).
- **Errors in rollouts:** Koehler and others offer a collection of equations for testing learned steps over many repetitions [Koehler et al. 2024, Abstract].

The second lecture on analysis, **m9**, explains why an equation has a solution, which boundary conditions it needs, and which types of equations exist. These lectures of the other series use the present one most:

- **pn1** connects residual and error in an artery, and **pn3** explains why smooth errors disappear last in training.
- **fm1** uses the composition of time steps, and **fm4** trains networks inside a solver.
- **t2** follows errors in a rollout, and **t3** compares the residual in the loss with the adjoint method.
- **cm8** solves the equations of the heart numerically, and **cm9** fits parameters with the adjoint method.

## References

- Bressan 2009. Hyperbolic Conservation Laws An Illustrated Tutorial. https://bpb-us-e1.wpmucdn.com/sites.psu.edu/dist/c/168431/files/2023/07/clawtut09.pdf
- Clason 2017. Introduction to Finite Element Methods. https://arxiv.org/abs/1709.08618
- De Ryck and Mishra 2024. Numerical analysis of physics-informed neural networks and related models in physics-informed machine learning. https://arxiv.org/abs/2402.10926
- E and Yu 2017. The Deep Ritz method: A deep learning-based numerical algorithm for solving variational problems. https://arxiv.org/abs/1710.00211
- Giles and Pierce 2000. An Introduction to the Adjoint Approach to Design. https://people.maths.ox.ac.uk/gilesm/files/ftc00.pdf
- Hillebrecht and Unger 2022. Certified machine learning: Rigorous a posteriori error bounds for PDE defined PINNs. https://arxiv.org/abs/2210.03426
- Johnson 2021. Notes on Adjoint Methods for 18.335. https://math.mit.edu/~stevenj/18.336/adjoint.pdf
- Kharazmi et al. 2020. hp-VPINNs: Variational Physics-Informed Neural Networks With Domain Decomposition. https://arxiv.org/abs/2003.05385
- Koehler et al. 2024. APEBench: A Benchmark for Autoregressive Neural Emulators of PDEs. https://arxiv.org/abs/2411.00180
- Lippe et al. 2023. PDE-Refiner: Achieving Accurate Long Rollouts with Neural PDE Solvers. https://arxiv.org/abs/2308.05732
- Mishra and Molinaro 2020b. Estimates on the generalization error of Physics Informed Neural Networks (PINNs) for approximating a class of inverse problems for PDEs. https://arxiv.org/abs/2007.01138
- Sapienza et al. 2024. Differentiable Programming for Differential Equations: A Review. https://arxiv.org/abs/2406.09699
- Wang et al. 2022a. Respecting causality is all you need for training physics-informed neural networks. https://arxiv.org/abs/2203.07404
- Wang et al. 2022b. Is $L^2$ Physics-Informed Loss Always Suitable for Training Physics-Informed Neural Network?. https://arxiv.org/abs/2206.02016
