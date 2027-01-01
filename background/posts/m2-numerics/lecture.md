# From equation to numbers

Source: https://xserban.github.io/folia/background/posts/m2-numerics/ · Version 0.13 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Oberkampf and Trucano 2002, Section 3.3.2 A priori Error Information], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how a computer turns an equation into numbers, where the error comes from, and how one finds out how large it is. It follows one steel rod with one end in boiling water, constructed for this purpose, from a calculation by hand to an error budget. The lecture M1 on residuals and errors is useful beforehand, and what is needed from it is recalled here.*

## Introduction

The temperature in a metal rod has a value at every one of its infinitely many points. A computer can store only finitely many numbers, and each of them only to a limited number of digits. A program that solves an equation therefore always solves something else: a finite list of sums that resembles the equation. The result is never exact. The useful questions are where the error comes from, how large it is, and what it costs to make it smaller.

The engineer who presses the button of a simulation program makes these choices without seeing them, or accepts the preset ones. A student of machine learning meets them in the training data, which come from such a program, and in the loss of a network that is trained on an equation. This lecture shows each choice separately on one small problem. It needs first-year mathematics: derivatives, Taylor’s formula, and systems of linear equations.

**Running example.** A steel rod, 20 cm long and 4 mm thick, stands with one end in boiling water. The rest is surrounded by air at 20 °C, and the far end is held at the temperature of the room. Heat travels along the rod, and on the way the air takes some of it away. It is not the rod of **M1**, which is half as long and loses no heat to the air, so the numbers differ. How warm is the middle of the rod? For this rod the equation can be solved on paper, and the answer is 17.0 °C above the temperature of the room. We constructed the rod so that every method of the lecture can be measured against this number.

A first calculation by hand, with only one unknown, gives 18.8 °C. A program with a few more unknowns gives 17.1 °C. A faulty choice of the step in time gives almost a million degrees. With a grid that is far too fine and numbers of too few digits, the computer returns 23 °C. All of these numbers are our own calculations.

**Outline.** The background introduces the rod, its equation, and the exact answer. Sections 1 to 3 turn the equation into a finite number of sums, by differences, by balances over small volumes, and by elements, and they show what changes if the medium flows. Sections 4 and 5 add time. Section 6 solves the systems of linear equations that arise, Section 7 makes large ones faster, and Section 8 treats nonlinear ones. Section 9 treats the limited number of digits, and Section 10 derivatives that a program calculates of itself. Section 11 asks whether a program solves its equation correctly, and Section 12 whether that equation is the right one. Section 13 turns to networks that replace a solver or are trained with one.

**To remember.** A program does not solve an equation but a finite system that resembles it. Grid, step in time, solver, and precision each leave an error, and each of these errors can be estimated. A wrong program or a wrong equation needs tests of its own.

## Background: a rod in boiling water

**In short.** In a steady state, each piece of the rod receives as much heat from its hot side as it passes on to its cold side and to the air. This balance is one differential equation of second order. Its exact solution is known, so the error of every calculation in this lecture can be stated in degrees.

**The balance.** Let $u$ be the temperature above that of the room, and $x$ the position along the rod, which runs from 0 at the boiling water to 1 at the far end. Heat flows from warm to cold, in proportion to the slope of the temperature. In a short piece of the rod, more heat arrives than leaves along the rod if the curve of the temperature bends upwards, that is, if its second derivative $u''$ is positive. The air takes heat away in proportion to $u$. In the steady state the two are equal:

$$
-u'' + 9\,u = 0, \qquad u(0) = 80\ \text{°C}, \quad u(1) = 0 .
$$

The number 9 contains everything about the rod: how well steel conducts, how strongly the air cools, and the thickness and length of the rod. It is called the cooling number here, and it has no unit, because lengths are measured in units of the rod. A longer rod, a thinner rod, or a fan would make it larger.

> **Calculation.** The cooling number: Loss to the air, assumed: 11.25 W per m² and °C; Surface per volume of a round rod: 4 ÷ 0.004 m = 1,000 per m; 11.25 × 1,000 ÷ 50 × 0.2² = 9

**The exact answer.** The solution is

$$
u(x) = 80\,\frac{\sinh\big(3(1-x)\big)}{\sinh 3} ,
$$

where sinh is the combination $(e^{z}-e^{-z})/2$ of two exponentials. The temperature falls from 80 °C quickly at first and then more slowly. In the middle it is 17.0 °C.

> **Calculation.** The exact temperature in the middle: 80 × sinh(1.5) ÷ sinh(3) = 80 × 2.129 ÷ 10.018; = 17.004 °C

**Two quantities.** A calculation has a purpose, and the error that counts is that of the quantity one wants. We follow two. The first is the temperature in the middle. The second is the heat that the rod draws from the water. It is proportional to the slope at the hot end, which is 241 °C per length of the rod and corresponds to 0.76 W.

> **Calculation.** The heat drawn from the water: Slope at the hot end: 80 × 3 × cosh(3) ÷ sinh(3) = 241.2 °C per length; Conductivity × cross-section ÷ length: 50 × π × 0.002² ÷ 0.2 = 0.00314 W per °C; 241.2 × 0.00314 = 0.76 W

**Time.** When the rod is put into the water, it does not have this temperature at once. The heat needs time to travel. The equation then contains the change in time:

$$
\frac{\partial u}{\partial t} = \frac{\partial^2 u}{\partial x^2} - 9\,u .
$$

The natural unit of time follows from the length and the material, and for this rod it is 3,200 s. After two minutes the middle is only 4.3 °C warmer than the room, after ten minutes 16.2 °C.

> **Calculation.** The unit of time: Heat capacity 4,000,000 J per m³ and °C; 0.2² × 4,000,000 ÷ 50 = 3,200 s; The same in other words: length squared divided by the diffusion coefficient of heat, 0.0000125 m²/s

> **Calculation.** The middle while the rod warms up: Steady temperature minus a sum of decaying waves; After 2 minutes: 4.27 °C; After 5 minutes: 12.5 °C; After 10 minutes: 16.2 °C

**Words.** The set of points, or of small pieces, on which a program calculates is the mesh or grid. Replacing the equation by a finite system is called discretisation, and the error that this causes is the *discretisation error*. Everything else, such as an iteration that was stopped early or a limited number of digits, adds errors of its own.

**To remember.** First decide which quantity is wanted. The same calculation can give one quantity accurately and another one poorly.

## 1. Differences on a grid

**In short.** On a grid, a derivative becomes the difference of two neighbouring values, divided by their distance. For the rod with two cells, this gives one equation for one unknown, and an answer that is 1.8 °C too high. With each halving of the distance the error falls to about a quarter. This is what “second order” means: a promise about the ratio, valid for a smooth solution and a grid that is fine enough. It says nothing about the size of the error.

### One unknown by hand

Divide the rod into $N$ equal cells of length $h = 1/N$, and look only at the temperatures $u_0, u_1, \dots, u_N$ at the points between them. The slope between two points is approximately the difference of their temperatures divided by $h$. The second derivative is the change of the slope, so it is the difference of two such slopes, divided by $h$ again:

$$
u''(x_i) \;\approx\; \frac{u_{i-1} - 2u_i + u_{i+1}}{h^2} .
$$

This rule is a finite difference, and the points that it uses form its stencil. Inserted into the equation of the rod, it gives one equation for each inner point, in which only three unknowns appear:

$$
\frac{-u_{i-1} + 2u_i - u_{i+1}}{h^2} + 9\,u_i = 0 .
$$

**Two cells.** With $N = 2$ there is one inner point, the middle of the rod, and its neighbours are the two ends with 80 °C and 0 °C. The equation is $4\,(2u_1 - 80) + 9u_1 = 0$, so $17u_1 = 320$ and $u_1 = 18.8$ °C. The exact value is 17.0 °C. A differential equation has been solved with a pencil, and the error is 1.8 °C.

> **Calculation.** One unknown, h = 1/2: (−80 + 2u − 0) ÷ 0.25 + 9u = 0; 8u − 320 + 9u = 0, so 17u = 320; u = 18.82 °C, and 18.82 − 17.00 = 1.82 °C

### How the error falls

With more cells, a computer solves the same kind of equations, as Section 6 explains. The table shows the result for the middle of the rod.

| Cells $N$ | Middle, °C | Error, °C | Ratio to the row above |
|--------------:|-----------:|----------:|-----------------------:|
|             2 |     18.824 |     1.820 |                        |
|             4 |     17.519 |     0.515 |                    3.5 |
|             8 |     17.137 |     0.134 |                    3.9 |
|            16 |     17.038 |     0.034 |                    4.0 |
|            32 |     17.012 |    0.0084 |                    4.0 |
|            64 |     17.006 |    0.0021 |                    4.0 |

The temperature in the middle of the rod, calculated with central differences. The exact value is 17.004 °C. [Calculation: How the table was calculated: Elimination in double precision for each grid; Error of 8 cells: 17.1374 − 17.0038 = 0.1336 °C; Ratio of the rows with 32 and 64 cells: 0.00845 ÷ 0.00211 = 4.00]

With twice as many cells, the error falls to about a quarter. The reason can be seen from Taylor’s formula. If the exact solution is inserted into the difference rule, the rule does not give $u''$ but

$$
\frac{u(x-h) - 2u(x) + u(x+h)}{h^2} = u''(x) + \frac{h^2}{12}\,u''''(x) + \dots
$$

The extra term is the truncation error. It is a small source of heat that the program adds without being asked, and it falls with $h^2$. The equation then turns this false source into an error of the temperature, in the way that the lecture on residuals and errors (**M1**, Section 2) describes for the residual. For the rod, a source is never amplified, so the error of the temperature falls with $h^2$ as well.

An error that is proportional to $h^p$ for small $h$ belongs to a method of order $p$. Central differences for a second derivative are of order two if the solution is smooth, which here means that four derivatives exist and are bounded. The order promises a ratio. How large the error is depends on the fourth derivative of the solution, which for the rod is 81 times the temperature itself.

**Figure 1.** Twice as many cells leave a quarter of the error. On the left, the exact temperature as a dashed line and the calculated values. On the right, the error in the middle and that of the heat drawn from the water, each divided by its exact value, against the number of cells, on logarithmic scales. *Try:* begin with two cells and double them, and compare how steeply the three errors fall. *Simplified:* all cells have the same length.

**To remember.** The order says how fast the error falls when the grid is refined, not how large it is. It holds for smooth solutions on grids that are fine enough.

### Another quantity from the same calculation

The heat drawn from the water needs the slope at the hot end. The simplest estimate is the slope between the first two points, $(u_0-u_1)/h$. With 16 cells it gives 220 instead of 241, an error of 9%, although the temperature in the middle is wrong by only 0.2%. With 32 cells it is still wrong by 4.6%. The error is halved and not quartered, so this estimate is of first order.

> **Calculation.** Two estimates of the slope at the hot end: Exact: 241.2 °C per length; First two points, 16 cells: 219.8, error −8.9%; 32 cells: 230.2, error −4.6%; With the balance of the half cell, 16 cells: 219.8 + 9 × 80 ÷ 32 = 242.3, error 0.44%; 32 cells: 241.46, error 0.11%

A better estimate uses the balance of the first half cell. What enters from the water leaves to the next cell or to the air, and the air takes $9 \cdot \tfrac{h}{2}\cdot 80$ from this half cell. With this term added, the error at 16 cells is 0.4%, and it is quartered with every halving of $h$. The temperatures are the same as before. Only the last step, from the temperatures to the quantity, has changed.

### What accuracy costs

A tenth of the error needs, at second order, cells that are shorter by the factor $\sqrt{10} = 3.2$. On the rod this means 3.2 times as many unknowns. In a three-dimensional body it means $3.2^3 = 32$ times as many, and if the step in time has to be shortened as well, up to 316 times as many calculations. This is why methods of higher order, and grids that are fine only where the solution changes quickly, are worth their trouble, and why three-dimensional calculations rarely reach errors that are easy to reach on a line.

> **Calculation.** The price of one more digit at second order: Cells shorter by √10 = 3.16; Three dimensions: 3.16³ = 32 times as many unknowns; Steps in time, if they shrink with the square of the cells: 10 times as many, in total 316; If they shrink with the cells: 3.16 times as many, in total 100

### Where the promise fails

Consider a rod that consists of two metals, steel on the first third and a metal that conducts ten times less on the rest, without air cooling. The temperature then has a kink at the joint. If the joint lies inside a cell, and the program uses for this cell the conductivity at its middle, the largest error falls only to a half with each doubling of the cells: 2.8, 1.6, 0.79, and 0.41 °C for 10, 20, 40, and 80 cells. The method is unchanged, but the solution is less smooth than the order assumes. The order returns if a grid point is placed on the joint. Another common remedy is to average the resistances of the two metals within the cell. In this example, which has no cooling, the error then vanishes completely.

> **Calculation.** A rod of two metals: Joint at one third of the length, conductivity 1 and 0.1, no cooling, 80 °C and 0 °C at the ends; The joint never lies on a grid point; Largest error for 10, 20, 40, and 80 cells: 2.82, 1.63, 0.79, 0.41 °C

> **Calculation.** The average of the resistances in the cell with the joint: Conductivity of the cell: 1 ÷ (s + (1 − s) ÷ 0.1), with the part s of the cell in the first metal; Largest error for 10, 20, 40, and 80 cells: below 10⁻¹¹ °C

Kinks, jumps, and sharp corners are common in practice, and they can lower the order also at some distance. For compressible flow, the report by Oberkampf and Trucano describes that the lack of smoothness often lowers the observed order, even far away from the singular place [Oberkampf and Trucano 2002, Section 3.3.2 A priori Error Information].

**To remember.** Put grid lines on joints, edges, and jumps. If the observed order is lower than the promised one, first ask whether the solution is smooth, and then whether a formula at the boundary is less accurate than the rest.

#### Research: from the truncation error to the error (research level)

Let $A_h$ be the matrix of the difference equations, $\mathbf u$ the exact solution at the grid points, and $\mathbf u_h$ the calculated one. The truncation error is what remains when the exact solution is inserted, $\boldsymbol\tau_h = A_h\mathbf u - \mathbf f$. As $A_h\mathbf u_h = \mathbf f$, subtraction gives

$$
A_h(\mathbf u_h - \mathbf u) = -\boldsymbol\tau_h, \qquad \|\mathbf u_h - \mathbf u\| \le \|A_h^{-1}\|\,\|\boldsymbol\tau_h\| .
$$

Two conditions are therefore sufficient. The truncation error has to vanish with $h$, which is called consistency, and $\|A_h^{-1}\|$ has to stay bounded while the matrix grows, which is called stability. Both are statements in a chosen norm. Vuik et al. prove for difference equations of this kind that a stable and consistent scheme converges [Vuik et al. 2023, Example 7.4.1 (Boundary-value problem)]. For $-u'' + c\,u$ with $c \ge 0$ and given end values, the matrix has non-positive entries beside the diagonal and is diagonally dominant. Its inverse is then non-negative, and comparison with the parabola $x(1-x)/2$ gives $\|A_h^{-1}\|_\infty \le 1/8$ for every $h$. With $c=9$, the largest value of $|u''''|$ is $81\times 80$ °C, so that the error is at most $\tfrac{1}{8}\cdot\tfrac{h^2}{12}\cdot 6480 = 67.5\,h^2$ °C. At $N = 16$ this is at most 0.27 °C, and the actual largest error is 0.04 °C.

> **Calculation.** The bound for 16 cells: Largest fourth derivative: 81 × 80 = 6,480 °C; 1/8 × 1/12 × 6,480 ÷ 16² = 0.264 °C, rounded up 0.27 °C; Largest actual error along the rod: 0.040 °C

The argument uses the truncation error at the worst point. At the boundary, a formula of lower order is often harmless: if the far end of the rod is insulated, the balance of the last half cell has a truncation error proportional to $h$, and the temperatures are still of second order. The false source acts only in a piece of the length $h/2$, so its effect is smaller by this factor. A condition that is itself wrong in proportion to $h$, such as a slope taken from the last two values, has no such excuse. Section 11 shows that it lowers the order of the whole solution.

The waves of the grid and their factors

The matrix of the three-point formula can be taken apart into waves, and this explains the largest step in time, the condition number, and the speed of iterative solvers in the later sections.

On a grid with $N$ cells and zero end values, the vectors $\sin(k\pi x_i)$ with $k = 1, \dots, N-1$ are multiplied by the second difference as a whole. The factor of the negative second difference is

$$
\lambda_k = \frac{4}{h^2}\,\sin^2\!\frac{k\pi h}{2} ,
$$

whereas the exact equation has the factor $(k\pi)^2$. For long waves the two agree: with 20 cells the first factor is 9.85 instead of 9.87. The shortest wave, whose values alternate from point to point, has a factor of almost $4/h^2 = 1600$, where the exact one is 3,563. A grid thus treats long waves well and short ones badly, and the ratio of the largest to the smallest factor grows with $N^2$. For the rod, 9 is added to every factor.

> **Calculation.** Factors of the waves on 20 cells: k = 1: 1600 × sin²(π ÷ 40) = 9.85, exact π² = 9.87; k = 19: 1600 × sin²(19π ÷ 40) = 1,590, exact (19π)² = 3,563

For the rod, statements about such a grid can be checked wave by wave, because the coefficients are constant, the end values are given, and the matrix is symmetric. With transport the matrix is no longer symmetric, and the factors alone can mislead, as the Research part of Section 4 shows.

## 2. Volumes and elements

**In short.** Finite volumes balance what flows through the faces of each cell, so that nothing is lost between cells, on any grid. Finite elements describe the solution by simple pieces and demand that the equation holds on average against each piece. They fit curved bodies. For equations with an energy they give the best solution that the pieces allow, measured in this energy. On a uniform grid in one dimension the three methods lead to almost the same sums.

### Finite volumes: nothing is lost

Instead of points, take small volumes. The unknown of each volume is its average temperature. Heat passes from one volume to the next through the face between them, and the flux through a face is estimated from the difference of the two temperatures. The equation of a volume then states: inflow minus outflow minus loss to the air is zero.

For the rod with equal cells this gives the same equations as the differences inside the rod. What is different is the way of counting. Each flux is calculated once and used twice, as the outflow of one volume and as the inflow of the next. If all volumes are added, the inner fluxes cancel, and what remains is an exact statement about the numbers: the heat that enters from the water equals the heat that leaves at the far end and to the air. This holds on a coarse grid, with any formula for the flux, and for varying material, as soon as the equations are solved. If an iteration (Section 6) is stopped early, the balance has a gap. After 20 rounds on eight cells, 7% of the heat that enters is missing.

> **Calculation.** The balance of an unfinished iteration: Eight cells, 20 rounds of the Jacobi method from zero; In: 250.0, to the air: 212.8, at the far end: 20.3; Missing: 16.9

**The balance of eight cells.** With eight cells, the calculated rod receives 245.4 units of heat at the hot end, loses 220.6 to the air, and delivers 24.8 at the far end. The sum is zero up to rounding. The exact values are 241.2, 217.2, and 24.0. Each number has an error of up to 4%, and the balance has none.

> **Calculation.** The heat balance of eight cells, in °C per length: From the water: (80 − 54.95) × 8 + 9 × 80 ÷ 16 = 245.4; To the air, all cells added: 220.6; At the far end: 3.10 × 8 = 24.8; 245.4 − 220.6 − 24.8 = 0; Exact: 241.2, 217.2, and 24.0

An exact balance is thus no sign of an accurate solution. It is still valuable, because an amount that leaks away in every step would falsify a long calculation completely. For transport with sharp fronts it is essential: a method that does not conserve can move a front at a wrong speed, as the lecture **m9**, section 7, explains. The finite volume method is therefore the common choice for flow.

### Finite elements: the best of the simple pieces

The third method describes the temperature as a whole function. Let it be a straight line within each cell, without jumps. Such a function is a sum of hat functions, each with the value 1 at one grid point and 0 at all others, multiplied by the temperatures at the points.

A function with kinks has no second derivative in the ordinary sense, so it cannot be inserted into the equation directly. It can be inserted into the weak form (**M1**, Section 3): the equation is multiplied by a test function $v$ and integrated, and one derivative moves to the test function,

$$
\int_0^1 \big(u'v' + 9\,u\,v\big)\,dx = 0 \qquad\text{for every test function } v \text{ that is zero at the ends.}
$$

The finite element method demands this for each hat function in turn. This gives as many equations as unknowns. If trial and test functions come from the same set, one speaks of a Galerkin method.

**Two elements.** With one hat in the middle of the rod, the integrals give $7u_1 = 100$, so $u_1 = 14.3$ °C, which is 2.7 °C too low. The differences were 1.8 °C too high. With 16 cells the two errors are −0.034 and +0.034 °C. The only difference between the two calculations is the cooling term. Differences use the temperature of the point, and elements an average over the neighbouring cells with the weights 1, 4, 1.

> **Calculation.** One hat in the middle: Slopes: (1/h)(2u − 80) with h = 1/2, so 4u − 160; Cooling: 9 × h/6 × (80 + 4u + 0) = 0.75 × (80 + 4u) = 60 + 3u; 7u = 100, u = 14.29 °C, and 14.29 − 17.00 = −2.72 °C; 16 cells: elements −0.034 °C, differences +0.034 °C

What does the method guarantee? For the rod, as for every equation with an energy, the error of the Galerkin solution is the smallest among all functions of this kind, if the error is measured in the energy, which combines the slope with the cooling. In other words, no choice of the values at the points would give a better solution in this measure. The guarantee needs a symmetric and positive equation, exact integrals, and this particular measure. It does not hold for flow, and the temperature at one point can be less accurate than with another method, as the example shows.

> **Calculation.** The error of two straight pieces in the energy, square root of ∫(e′² + 9e²): Middle at 14.29 °C (elements): 40.9; Middle at the exact 17.00 °C: 41.6; Middle at 18.82 °C (differences): 42.7

**Figure 2.** Three methods keep three different things of the same rod. Differences give values at points. Volumes give an average for each cell and fluxes through the faces, which are written above them. Elements give a continuous function with kinks, here with one of its hats. The dashed line is the exact temperature. *Try:* choose the volumes and add up the fluxes and losses. *Simplified:* in these volumes the outer cells are only half as long, so that the unknowns lie at the same points in all three cases.

### Which method for what

| Method             | What it keeps                                           | Strength                                             | Where it is common                                                                        |
|:-------------------|:--------------------------------------------------------|:-----------------------------------------------------|:------------------------------------------------------------------------------------------|
| Finite differences | the equation at points, up to the truncation error      | simple, high order is easy on regular grids          | waves, problems on regular grids, some training sets of learned solvers                   |
| Finite volumes     | the balance of every cell                               | conserves, accepts cells of any shape                | flow, blood flow in programs for general use                                              |
| Finite elements    | the weak form for every test function of the chosen set | curved bodies, varying material, theory of the error | solids, heart muscle, diffusion, with added stabilisation also flow, for example of blood |
| Spectral methods   | the equation for a sum of waves or polynomials          | very accurate for smooth solutions                   | turbulence in periodic boxes, reference solutions, some training sets of learned solvers  |

Four ways from an equation to a finite system. The last column names common uses, and there are exceptions to every row.

For an engineer, the shape of the body and the property that must not be lost usually decide. For blood flow, **cm8** in the series on cardiovascular modelling describes the choice in detail.

**To remember.** Differences keep the equation at points, volumes keep the balance, and elements keep the weak form. An exact balance, like a small residual, does not show that the solution is accurate.

Integrals by adding values

Elements need integrals, and programs calculate them by adding values at a few chosen points, which is called quadrature and has an order of its own.

The midpoint rule takes the value in the middle of each cell. Gauss quadrature places $m$ points in a cell such that every polynomial up to degree $2m-1$ is integrated exactly. With 16 evaluations of $e^x$ between 0 and 1, the midpoint rule is wrong by $2.8\times10^{-4}$, and Gauss quadrature with two points in each of eight cells by $1.0\times10^{-7}$. Random points (Monte Carlo) have a typical error of 0.12. The error of random points falls only with the square root of their number, but for functions of finite variance this rate does not depend on the dimension, whereas the number of points of a regular grid grows exponentially with it. In low dimensions and for smooth functions, random points are therefore a poor choice.

> **Calculation.** The integral of eˣ from 0 to 1, e − 1 = 1.71828, with 16 evaluations: Midpoint rule, 16 cells: error 2.8 × 10⁻⁴; Gauss, two points in each of 8 cells: error 9.7 × 10⁻⁸; Random points, typical error: standard deviation of eˣ, 0.492, ÷ √16 = 0.12

If the integrals are too rough, the guarantee of the best solution is lost. Two-point Gauss quadrature is exact for the rod with straight pieces. For a network, whose output is no polynomial, a loss of integral form (an energy or a weak form) is only as good as the quadrature, and training can exploit the places that it does not see.

Spectral methods and learned solvers on waves

If the solution is smooth, a sum of few waves can be more accurate than any of the three methods with the same number of unknowns.

A periodic function with infinitely many bounded derivatives has waves whose heights fall faster than any power of their number. A spectral method keeps the first $K$ waves and takes the derivative of each exactly. For an analytic function, its error falls exponentially with $K$, and no fixed order describes it. The price is that every unknown is connected with every other, and that a jump spoils the accuracy everywhere. Neural operators that multiply waves by learned factors inherit both sides, and the lecture **m3** treats them.

Spectral methods in this form suit simple domains and smooth solutions. A vessel with branches is no simple domain. Spectral elements, which use polynomials of high degree within each of many elements, are a way around this.

## 3. When the medium flows

**In short.** If the medium moves, it carries heat in one direction. Central differences, which treat both sides alike, can then produce oscillating temperatures if a cell is longer than twice the diffusion divided by the speed and the temperature changes sharply within a cell. Taking the value from upstream removes the oscillation, at the price of a lower order and of an added, artificial diffusion. The limit holds for steady transport with constant speed on a line, and similar limits appear in most problems of flow. A result without oscillation can still be wrong.

Replace the rod by a thin tube in which water flows from left to right, and leave the air cooling away. Heat is now carried by the flow and spreads by conduction:

$$
U\,u' = D\,u'' ,
$$

with the speed $U$ and the diffusion coefficient $D$. Let the inlet be at 0 °C and the outlet be held at 80 °C. The flow carries the cold water almost to the outlet, and there the temperature rises within a thin layer whose thickness is about $D/U$.

### An impossible temperature

Divide the tube into ten cells, and let the flow be so fast that the layer is a tenth of a cell thick. Central differences give a temperature of −56 °C at the last point before the outlet, in a tube in which nothing is colder than 0 °C. The neighbour has +35 °C, and the sign alternates along the tube. Nothing is wrong with the program. The difference equation has this exact solution.

> **Calculation.** Central differences with the cell Péclet number 5: Each step along the tube multiplies the change by (1 + 5) ÷ (1 − 5) = −1.5; Last point before the outlet: 80 × (1 − (−1.5)⁹) ÷ (1 − (−1.5)¹⁰) = −55.7 °C, divided by 80 = −0.70; The point before it: 34.8 °C

The reason can be read from the equation itself. With the cell Péclet number

$$
\mathrm{Pe}_h = \frac{U h}{2D} ,
$$

which compares transport with diffusion over one cell, the central formula becomes

$$
(1 + \mathrm{Pe}_h)\,u_{i-1} - 2u_i + (1-\mathrm{Pe}_h)\,u_{i+1} = 0 .
$$

Every temperature is a weighted average of its neighbours, and the weights are $(1+\mathrm{Pe}_h)/2$ and $(1-\mathrm{Pe}_h)/2$. If $\mathrm{Pe}_h$ exceeds 1, the second weight is negative. A warmer neighbour downstream then makes the point colder, and the result is no average any more. The textbook by Vuik et al. derives the same limit and adds that it can demand cells that are too small for practice [Vuik et al. 2023, Central differences]. In the example, $\mathrm{Pe}_h$ is 5.

### Looking upstream

The flow brings its temperature from upstream, so it is natural to take the difference in the term $U u'$ between the point and its upstream neighbour. This is the upwind scheme. Both weights are then positive for every speed. In the example the last point has 7.3 °C, and no temperature is negative. The exact value is almost zero.

> **Calculation.** Upwind differences with the cell Péclet number 5: Each step multiplies the change by 1 + 2 × 5 = 11; Last point before the outlet: 80 ÷ 11 = 7.3 °C, divided by 80 = 0.091; Exact: 80 × exp(−10) = 0.0036 °C

The price is visible in the formula. The upwind difference equals the central one plus a second difference, and its effect is that of an additional diffusion of the size $U h/2$. In our example this is five times the real diffusion. The program returns exactly what central differences would give for a fluid that conducts six times as well, and the layer becomes too thick. This numerical diffusion falls only with $h$, so the method is of first order. Vuik et al. call the lower order the price for a solution without oscillation [Vuik et al. 2023, Upwind differences].

**Figure 3.** In this tube, central differences oscillate as soon as the cells are too long for the flow, and upwind differences smear the layer instead. There are ten cells, and the outlet is held at 80 °C. The dashed line is the exact temperature. *Try:* raise the cell Péclet number from 0.5 to 5 and watch the last points before the outlet when it passes 1. *Simplified:* the speed is constant, and the flow is steady and runs along a line.

The same numbers, divided by 80 °C, are −0.70 and 0.091. They return in **cm8**, section 1, which carries the same example over to the transport of blood. That lecture also shows how modern methods add diffusion only along the flow and only as much as needed.

An oscillation is unpleasant, but it is honest. It shows that a layer is not resolved, which upwind differences hide. The opposite conclusion is not allowed: a smooth result of central differences can be wrong as well. With a cell Péclet number of 0.9 nothing oscillates, and the last point has 4.2 °C instead of 13.2 °C. The test is to halve the cells. A smooth picture that then changes was not accurate before.

> **Calculation.** Central differences with the cell Péclet number 0.9: Each step multiplies the change by 1.9 ÷ 0.1 = 19; Last point: 80 ÷ 19 = 4.2 °C; Exact: 80 × exp(−1.8) = 13.2 °C

**To remember.** Compare the cell length with the thickness of the layer. If transport dominates within a cell, central differences can oscillate, and upwind differences replace the oscillation by an artificial diffusion proportional to the cell length. A smooth curve is no proof that the layer is resolved.

## 4. Steps in time

**In short.** An explicit step calculates the next temperatures directly from the present ones. It is cheap, but beyond a largest step the calculation explodes. For heat conduction this largest step falls with the square of the cell length, and transport or a fast reaction in the same step shortens it further. An implicit step solves a system of equations for the next temperatures. For heat conduction the implicit Euler method stays bounded for every step length, and the step is then limited only by the accuracy one wants. Errors of the grid and of the step can also cancel, so each has to be tested separately.

At the beginning the whole rod is at the temperature of the room, and its left end is dipped into the boiling water. We follow it on 20 cells of 1 cm.

### The explicit step

After the differences in space, each inner point has an equation that says how fast its temperature changes. The simplest step uses the present rate for the whole step:

$$
u_i^{\text{new}} = u_i + \Delta t\left(\frac{u_{i-1} - 2u_i + u_{i+1}}{h^2} - 9\,u_i\right) .
$$

This is the explicit Euler method. Each new value follows from three known ones, and nothing has to be solved.

**A step of 5 seconds.** With steps of 3 s the temperatures rise smoothly towards the steady state. With steps of 5 s, a zigzag appears near the hot end after 15 s, and after 50 s some values exceed 100 °C. After three minutes the largest value is almost a million degrees. The limit lies at 4 s. Below it nothing of this happens.

> **Calculation.** Explicit Euler steps of 5 s on 20 cells: First temperature that is higher than that of the point before it: after 15 s; First value beyond 100 °C: after 50 s; Largest value after 180 s: 975,765 °C; Steps of 3 s: all values stay between 0 and 80 °C, and they fall along the rod

The formula explains why. The new value is a weighted average of the old values of the point and its two neighbours, apart from the small loss to the air, and the weight of the point itself is $1 - 2\Delta t/h^2$. If the step is too long, this weight becomes negative. The step then goes too far: a point that is warmer than its neighbours becomes colder than they are, and in the next step warmer again, each time by a larger amount. A limit that is safe for the rod with any number of cells, and almost exact on a fine grid, is

$$
\Delta t \le \frac{2}{4/h^2 + 9} \;\approx\; \frac{h^2}{2} ,
$$

which is 4.0 s for cells of 1 cm. With a diffusion coefficient $D$, the limit on a line is $h^2/(2D)$, and on a square or cubic grid $h^2/(4D)$ or $h^2/(6D)$.

> **Calculation.** The largest explicit step, in seconds: 1 cm, 20 cells: 2 ÷ (1,600 + 9) × 3,200 s = 3.98 s; 5 mm, 40 cells: 2 ÷ (6,400 + 9) × 3,200 s = 1.00 s; 1 mm, 200 cells: 2 ÷ (160,000 + 9) × 3,200 s = 0.040 s; 600 s ÷ 0.04 s = 15,000 steps

The square is the trouble. With cells of 1 mm, the largest step is 0.04 s, and ten minutes need 15,000 steps. Half the cell length means twice as many unknowns on the rod and four times as many steps.

Other processes have other limits. In transport with speed $U$ and upwind differences, the flow must not pass more than one cell in a step, $\Delta t \le h/U$. The ratio $U\Delta t/h$ is the Courant number.

If transport and diffusion act in the same explicit step, it is not enough to respect each limit alone. For upwind differences and explicit Euler steps on a line, the sum $U\Delta t/h + 2D\Delta t/h^2$ must not exceed 1. A step that reaches both limits at once multiplies the shortest wave by −3.

> **Calculation.** Two limits in one step: Factor of the shortest wave, upwind transport and diffusion: 1 − 2UΔt/h − 4DΔt/h²; Step that reaches both limits at once, UΔt/h = 1 and 2DΔt/h² = 1: 1 − 2 − 2 = −3

The limit for transport has a general reason: the calculation must be able to see all data on which the exact solution depends. Trefethen’s text calls this condition necessary for convergence but not sufficient [Trefethen, FD and spectral methods ch. 4, EXPLICIT MODELS OF PARABOLIC PROBLEMS]. Central differences with explicit Euler steps show the second half of this statement. For transport without diffusion they are unstable for every fixed ratio of step to cell length.

**To remember.** For diffusion and transport, the largest step of an explicit method follows from the grid: about $h^2/(2D)$ for diffusion alone on a line and $h/U$ for transport alone with upwind differences. Halving the cells divides the first by four and the second by two. Both together demand a shorter step, and a fast reaction sets a limit of its own.

### The implicit step

The alternative is to use the rate at the end of the step, which is not yet known:

$$
u_i^{\text{new}} - \Delta t\left(\frac{u^{\text{new}}_{i-1} - 2u^{\text{new}}_i + u^{\text{new}}_{i+1}}{h^2} - 9\,u^{\text{new}}_i\right) = u_i .
$$

This is the implicit Euler method. All new values are coupled, so that every step requires the solution of a linear system. In return, each new value is a weighted average of the old value and the new neighbours, with positive weights for every $\Delta t$. Nothing can explode, in this equation, however long the step is.

**Two minutes in two steps.** With two steps of 60 s, fifteen times the explicit limit, the implicit method gives 4.20 °C in the middle after two minutes. The equations of this grid would give 4.34 °C with infinitely small steps. The error of the two long steps is −0.13 °C.

> **Calculation.** Two minutes on 20 cells, temperature in the middle: Infinitely small steps: 4.336 °C; Implicit Euler, 60 s: 4.203 °C, error −0.133 °C; 30 s: error −0.081 °C, 15 s: −0.052 °C, 7.5 s: −0.032 °C; Crank–Nicolson, 15 s: −0.018 °C, 7.5 s: −0.0045 °C

The error falls in proportion to $\Delta t$ when the steps become short, so the method is of first order, like the explicit one. A mean of both, which uses the average of the rates at the beginning and at the end, is of second order. It is the trapezoidal rule, called the Crank–Nicolson scheme for heat conduction. With steps of 7.5 s its error after two minutes is −0.005 °C, and that of the implicit Euler method −0.032 °C.

With one long step of 120 s, however, the scheme gives 108 °C at the first point beside the water, which has 80 °C. It does not explode, but it exaggerates and oscillates, because the sudden dipping contains short waves that it hardly damps. A few implicit Euler steps at the start remove them. The next section explains this with one number for each wave.

> **Calculation.** Crank–Nicolson at the first point beside the water, 20 cells: One step of 120 s: 108 °C, exact after 120 s: 65.5 °C; Steps of 60 s: 94 °C after the first and 45 °C after the second

**Figure 4.** The explicit method explodes just beyond its largest step, and the implicit one does not. The temperature along the rod two minutes after it was dipped into the water, calculated on 20 cells. The dashed line is the exact temperature. *Try:* choose the explicit method with 4 s and then with 5 s. Then take the implicit method and the Crank–Nicolson scheme with 60 s and 120 s. *Simplified:* the far end stays at room temperature, and the step is the same throughout.

### Two errors that cancel

On 20 cells, the grid alone makes the middle 0.07 °C too warm after two minutes, and the implicit steps of 60 s alone make it 0.13 °C too cold. Together the error is −0.07 °C. If the grid is now refined to 80 cells and the step is kept, the error grows to −0.12 °C. The finer and more expensive calculation is worse, because the lucky cancellation is gone.

> **Calculation.** Errors of the grid and of the step after two minutes: Exact: 4.269 °C; Grid alone, 20 cells: 4.336 − 4.269 = +0.068 °C; Grid and steps of 60 s: 4.203 − 4.269 = −0.065 °C; 80 cells and steps of 60 s: 4.152 − 4.269 = −0.117 °C

An equation that changes in space and time therefore needs two studies: one in which only the grid is refined, with a short step, and one in which only the step is shortened. The total error is, for a method of order $p$ in space and $q$ in time, approximately $a\,h^p + b\,\Delta t^q$, and a single series of runs with a fixed rule between $h$ and $\Delta t$ can hide one of the two parts.

**To remember.** For heat conduction, the implicit steps of this section buy freedom from the largest step, not accuracy. Refine space and time separately, because their errors can have opposite signs.

#### Research: convergence of steps in time (research level)

Write one step as $\mathbf u^{n+1} = G\,\mathbf u^n + \Delta t\,\mathbf g^n$, where $G$ is a matrix that depends on $h$ and $\Delta t$. Inserting the exact solution leaves the error of one step, the one-step defect $\Delta t\,\boldsymbol\tau^n$. As in Section 1, subtraction gives an equation for the error, $\mathbf e^{n+1} = G\mathbf e^n - \Delta t\,\boldsymbol\tau^n$, and so

$$
\|\mathbf e^n\| \le \Delta t\sum_{k<n}\|G^{\,n-1-k}\|\,\|\boldsymbol\tau^k\| \le T\,C\,\max_k\|\boldsymbol\tau^k\| \qquad\text{if } \|G^m\| \le C \text{ for all } m\Delta t \le T .
$$

This is the useful half of the Lax equivalence theorem. A scheme that is consistent and stable in this sense converges. The full theorem is for linear, well-posed problems in a fixed norm, and it also says that an unstable consistent scheme does not converge for all data. The constant $C$ has to be independent of $h$ and $\Delta t$.

It is not sufficient to look at the eigenvalues of $G$ if $G$ is not symmetric. Upwind transport with $U\Delta t/h = 1.5$ on a pipe of 25 cells has the matrix $G$ with $-0.5$ on the diagonal and $1.5$ below it. All eigenvalues are −0.5, and the powers finally decay. Before that, they grow beyond $10^{10}$, and with 100 cells beyond $10^{46}$. Such a matrix is called non-normal. The bound $C$ would have to grow with the number of cells, so the scheme is unstable in the sense of the theorem. The Courant condition is violated, and the eigenvalues did not show it.

> **Calculation.** Upwind transport beyond its limit, U Δt/h = 1.5: Each step: −0.5 times the old value plus 1.5 times the value upstream; Largest growth of the size of the powers, 25 cells: 4.8 × 10¹⁰; 100 cells: 1.5 × 10⁴⁶; Measure: the largest sum of the absolute entries of a row

More accurate explicit steps

An explicit method can be of high order if it evaluates the rate several times within a step, and its largest step hardly grows.

Runge–Kutta methods combine the rates at several intermediate points. The classical one needs four evaluations and is of fourth order. For heat conduction its largest step is $2.785/\lambda_{\max}$ instead of $2/\lambda_{\max}$, with the largest factor $\lambda_{\max}$ of the grid, here $4/h^2 + 9$. Per evaluation the allowed time is thus shorter than with Euler steps. Its strength is accuracy in problems whose step is not limited by stability, for example the movement of planets or smooth transport.

Programs for ordinary differential equations estimate the error of each step from two results of different order, and they adapt the step to a given tolerance. The tolerance applies to the error of a single step. The error at the end can be larger or smaller, depending on whether the equation amplifies or damps.

## 5. Stiff problems and splitting

**In short.** One step in time multiplies each wave of the solution by a factor, which depends on the method and on the product of step and decay rate. If this factor is larger than 1 in size for a single wave that should decay, the calculation explodes. In a stiff problem the fastest decay, which is over long before it matters, dictates the step of an explicit method. Suitable implicit methods avoid this, but a stable step can still be inaccurate. If two processes need different treatment, they can be calculated in turn, and the splitting causes an error of its own.

### One factor for each wave

The temperatures on the grid are a sum of waves (box in Section 1), and the excess of each wave over the steady state decays at a rate $\lambda$ of its own. For one wave the equation is simply $w' = -\lambda w$, with the exact solution $e^{-\lambda t}$. One step multiplies it by the amplification factor $G$, which depends only on the product $z = \lambda\,\Delta t$:

| Method                    | Factor $G$ | For $z = 0.5$ | For $z = 3$ |
|:--------------------------|:----------------|-------------:|-------------:|
| exact                     | $e^{-z}$        |        0.607 |        0.050 |
| explicit Euler            | $1 - z$        |        0.500 |           −2 |
| implicit Euler            | $1/(1+z)$        |        0.667 |         0.25 |
| Crank–Nicolson            | $(1 - z/2)/(1 + z/2)$        |        0.600 |         −0.2 |
| Runge–Kutta, fourth order | $1 - z + \tfrac{z^2}{2} - \tfrac{z^3}{6} + \tfrac{z^4}{24}$        |        0.607 |        1.375 |

What one step does to a decaying wave. [Calculation: The factors for z = 3: Explicit: 1 − 3 = −2; Implicit: 1 ÷ 4 = 0.25; Crank–Nicolson: (1 − 1.5) ÷ (1 + 1.5) = −0.2; Runge–Kutta: 1 − 3 + 4.5 − 4.5 + 3.375 = 1.375; Exact: exp(−3) = 0.050]

The explicit factor leaves the range between −1 and 1 at $z = 2$. This is the limit of the previous section, and the first wave to cross it is the shortest one, because it has the largest $\lambda$. The implicit factor is always between 0 and 1. The Crank–Nicolson factor stays between −1 and 1, but for large $z$ it approaches −1. The short waves then change their sign in every step and hardly decay, and this is the oscillation near the hot end.

**Figure 5.** One step multiplies every wave by a factor, and the shortest wave crosses the limit first. The curves show the factor against the product of step and decay rate. The marks are the waves of the rod on 20 cells for the chosen step. Inside the shaded band a wave decays. *Try:* move the step from 1 s to 5 s and follow the mark on the far right, which is the shortest wave. Then choose Crank–Nicolson and 20 s. *Simplified:* a linear equation with given end values. The axis ends at 12, and marks beyond it are drawn at the edge.

### Stiffness

On 20 cells, the slowest wave of the rod falls to 37% of its size in about 170 s, and the fastest in 2 s. The ratio of the two rates is 85. With cells of 1 mm it is 8,500. After a few seconds the short waves are gone from the solution. An explicit method must nevertheless use steps that are short enough for them, for the whole ten minutes, because a wave that is not there grows from rounding errors.

> **Calculation.** The slowest and the fastest wave of the rod: Slowest: 3,200 s ÷ (π² + 9) = 170 s; Fastest on 20 cells: 3,200 s ÷ 1,599 = 2.0 s; Ratio of the factors: 1,599.2 ÷ 18.85 = 85; 200 cells: 8,479

A problem in which the step is dictated by such a fast process that is no longer visible, and not by the accuracy of what one sees, is called stiff. There is no sharp definition. In the words of Trefethen’s text, stability then constrains the step more than accuracy does [Trefethen, FD and spectral methods ch. 1, 1.8. Sti ness]. Diffusion on a fine grid is stiff, and so are the reactions of blood clotting and the channels of a heart cell, where very fast and slow processes stand side by side.

An implicit method such as Euler’s removes the constraint, and it costs a linear system, or a nonlinear one, in each step. Whether this is worthwhile depends on the ratio. Stable does not mean accurate: with one implicit Euler step of ten minutes, the middle of the rod has 11.8 °C instead of 16.3 °C.

> **Calculation.** One implicit Euler step of 600 s, 20 cells: Middle: 11.8 °C; With infinitely small steps: 16.3 °C

All this concerns quantities that decay. For a quantity that grows, a long implicit step can give a bounded result that is wrong even in its sign. For $w' = w$ and a step of 3, the implicit Euler method has the factor $1/(1-3) = -0.5$, and the exact one is 20.

> **Calculation.** One implicit Euler step for a growing quantity: Factor 1 ÷ (1 − 3) = −0.5; Exact: exp(3) = 20.1

**To remember.** If an explicit method needs far shorter steps than the visible changes suggest, the problem is stiff, and an implicit method for decaying processes is usually worth its price. Stability then no longer warns of steps that are too long, so the accuracy has to be tested.

### One process after the other

Often two processes act together, for example heat conduction along the rod and cooling by the air, and for each of them alone a good method is known. Operator splitting calculates them in turn: conduction for one step, then cooling for the same step. The second starts from the result of the first.

If the air cools the rod evenly and both ends are at zero, this alternation is exact. Cooling then multiplies the whole temperature by one number, and it does not matter whether this is done before or after conduction. To see an error that comes from the order alone, we keep both ends at room temperature and make the cooling uneven. Let the rod start warm, and let a fan blow on its right half, so that the air cools it there ten times as strongly. Now the order matters. We calculate both processes exactly and only the alternation approximately.

| Steps in 160 s | In turn | Symmetric |
|---------------:|--------:|----------:|
|              4 |     1.3 |      0.47 |
|              8 |    0.51 |      0.14 |
|             16 |    0.24 |     0.036 |

Largest error along the rod with the fan, in °C. [Calculation: Splitting for a rod with a fan: 10 cells, both ends at 0 °C, start 40 sin(πx) °C, cooling number 9 on the left half and 90 on the right, 160 s; Conduction and cooling each calculated practically exactly; In turn, 4, 8, 16, and 32 steps: 1.34, 0.51, 0.24, 0.12 °C; Symmetric: 0.472, 0.138, 0.036, 0.009 °C; Reference: both together with very short steps]

In turn, the error is roughly halved with each doubling of the steps. The symmetric version consists of half a step of cooling, a step of conduction, and another half step of cooling, and its error falls to about a quarter. It is called Strang splitting and costs hardly more, because two neighbouring half steps can be combined. For linear processes in general, the result is exact if the two can be exchanged [Blanes et al. 2024, Section 1.1 Lie–Trotter and Strang methods]. The splitting error measures how much their order matters.

The heart is the best-known example in this field. The spread of the voltage is calculated implicitly, and the channels of each cell separately, often with an exact formula for a step. **cm8**, section 4, shows what happens if an explicit step is used for the channels: with a step of 0.05 ms and a time constant of 0.02 ms the factor is $1 - 2.5 = -1.5$, and the calculation explodes.

> **Calculation.** An explicit step for a channel: 1 − 0.05 ms ÷ 0.02 ms = 1 − 2.5 = −1.5

**To remember.** Splitting uses the best method for each process. Unless the order of the two processes does not matter, it adds an error that remains even if each single method is exact. Halve the splitting step to see its size.

Regions of stability, and what an implicit method must do with fast decay

The factor alone decides on stability for a single linear equation, and its region in the complex plane is the identity card of a method.

Rates can be complex if the solution oscillates. The stability region is the set of all numbers $-\lambda\Delta t$ for which $|G| \le 1$. For explicit Euler it is the disc with radius 1 around −1. It touches the imaginary axis only at zero, so that an undamped oscillation grows with every step length. The region of the classical Runge–Kutta method contains a piece of this axis, up to 2.83.

A method whose region contains the whole left half-plane is called A-stable. Implicit Euler and the trapezoidal rule are, and no explicit Runge–Kutta or multistep method is. Among the linear multistep methods, which use several earlier values, Dahlquist showed that no A-stable one has an order above two. So not every implicit method is free from a largest step. The third-order one of Adams and Moulton is limited to $z = 6$ for a decaying wave. Implicit Runge–Kutta methods can be A-stable and of high order.

> **Calculation.** The limit of an implicit method: Two-step Adams–Moulton: (1 + 5z/12) G² − (1 − 8z/12) G − z/12 = 0; z = 6: 3.5 G² + 3 G − 0.5 = 0, with the solution G = −1

For stiff problems A-stability is not enough. The factor should also approach zero for very fast decay. Implicit Euler does this, the trapezoidal rule approaches −1. A-stable methods of the first kind are called L-stable.

Order reduction at the boundary

Strang splitting is of second order on paper, and in problems with given boundary values it can fall to first order.

The boundary values belong to both processes together. In a single substep they are in general wrong. Blanes et al. describe that the boundary conditions need not hold for the parts [Blanes et al. 2024, Section 6.1 Splitting, LOD and ADI methods, ‘Example’] and report severe losses of order for reaction and diffusion. In the example with the fan, both processes leave the zero ends unchanged, so the second order is visible.

The order is also lost if a part is calculated with a method of lower order. Strang splitting with implicit Euler steps inside is of first order as a whole. Test the order with your own boundary conditions before you rely on it.

## 6. Systems of linear equations

**In short.** A steady linear equation on a grid, and every implicit step in time, lead to a system of linear equations, and each of these equations contains only a few unknowns. Small and one-dimensional systems are solved by elimination. Large ones are solved by rounds of improvement, which are stopped at some point. The change between two rounds and the residual can be far smaller than the error that is left. How much smaller depends on the condition number, which for heat conduction grows when the grid is refined.

### Elimination

The equations of the rod form a system $A\mathbf u = \mathbf b$. The matrix $A$ has three entries in each row, $-1$, $2 + 9h^2$, and $-1$, if the equations are multiplied by $h^2$. The first equation is used to remove the first unknown from the second one, the second to remove the next, and so on. At the end one unknown is left, and the others follow backwards. For the rod this takes about eight operations per unknown. A million unknowns are no problem.

In two dimensions it is different. Let the rod be replaced by a square plate with a side of 20 cm, with boiling water along the left edge, room temperature at the three others, and the same cooling number.

Each equation now contains five unknowns, and the neighbour above is far away in the list. When an unknown is removed, its neighbours become connected with one another, and the zeros between them fill up, which is called fill-in. On a grid of 64 by 64 cells, simple elimination needs about 16 million multiplications for 3,969 unknowns. A good order of elimination needs fewer, in proportion to $N^3$ instead of $N^4$ on a plate. In three dimensions the best direct methods need time in proportion to $N^6$, the square of the number of unknowns, and much memory. Direct solvers are reliable, in double precision usually precise, and a good choice as long as they fit into the memory. Beyond that, one iterates.

> **Calculation.** Elimination on a plate with 64 × 64 cells: Unknowns: 63 × 63 = 3,969; Each unknown is connected with up to 63 later ones: 3,969 × 63² = 15.8 million multiplications; Growth with the number of cells per side N: N² unknowns × N² = N⁴; With the best order of elimination N³ on a plate, and N⁶ for N³ unknowns in a cube

### Rounds of improvement

The simplest iteration is easy to picture. Start with any temperatures. In each round, give every point the temperature that satisfies its own equation with the present values of its neighbours. This is the Jacobi method. It converges for the plate, and slowly: to reduce the error by a factor of a million, it needs 468 rounds on a grid of 16 by 16 cells, 1,862 on 32 by 32, and 7,431 on 64 by 64.

There are two reasons. Information travels only one cell per round, so the right half does not even feel the boiling water for dozens of rounds. And a long wave in the error looks almost like a solution to each single point: every point is nearly the average of its neighbours, so each correction is small.

### When to stop

An iteration must be stopped, and the program needs a stopping rule. Two rules suggest themselves, and both can mislead.

**The change per round.** After 2,000 rounds of the Jacobi method on the finest of the three grids, the temperature in the middle of the plate changes by 0.0012 °C per round. This looks finished. The remaining error is 0.67 °C, 570 times as large. A slow iteration changes little because it is slow, not because it has arrived.

> **Calculation.** Jacobi on 64 × 64 cells after 2,000 rounds: Error in the middle: 0.666 °C; Change in the next round: 0.00117 °C; Ratio: 570; The long waves lose only 0.175% per round

**The residual.** Insert the present temperatures into the equations and see what is left. After 1,191 rounds the residual is 0.1% of the right side. The temperature in the middle is still 2.7 °C too low, and the true value is 11.2 °C.

> **Calculation.** Residual and error, Jacobi on 64 × 64 cells: Residual and right side measured in the root mean square; Residual below 0.1% of the right side: after 1,191 rounds; Middle: 8.5 °C instead of 11.2 °C, too low by 2.7 °C, or 24%; Error of the whole plate, root mean square: 5.7%

How far the two can differ is described by the condition number $\kappa$ of the matrix. For every linear system,

$$
\frac{\|\mathbf u - \mathbf u_{\text{exact}}\|}{\|\mathbf u_{\text{exact}}\|} \;\le\; \kappa\,\frac{\|\mathbf b - A\mathbf u\|}{\|\mathbf b\|} .
$$

For the matrices of this section, which are symmetric with positive eigenvalues, $\kappa$ is the ratio of the largest to the smallest factor of the waves of the grid. This is the ratio that measured the stiffness in Section 5, and it is 85 for the rod on 20 cells. For the plate it is 71, 285, and 1,140 on the three grids. It grows by a factor of four with each halving of the cells. A relative residual of 0.1% therefore allows, on the finest grid, a relative error of up to 114%, in the root mean square over the whole plate. The inequality is the discrete form of the constant between residual and error in **M1**, Section 4. It describes the worst case. Here the error of the whole plate is 5.7%. The inequality does not hold for a single point, and in the middle the error is 24%.

> **Calculation.** Condition number of the plate: Largest factor ÷ smallest factor: (8N² cos²(π/2N) + 9) ÷ (8N² sin²(π/2N) + 9); 16 cells: 71; 32 cells: 285; 64 cells: 1,140; Rod on 20 cells: 85, and its square 7,198

**A tighter tolerance.** The practical test is to repeat the solution with a tolerance that is ten times smaller. It can fail as well if the condition number is very large. Consider a rod without cooling whose right half is connected on both sides by a cell that conducts a million times less. We solve it with a faster iteration, the conjugate gradient method of Section 7. It stops after 20 rounds for every tolerance from $10^{-3}$ to $10^{-6}$, and each time the right half still has the 0 °C of the start. The solution there is 40 °C. Heat passes the poor cells so slowly that its absence hardly shows in the residual.

> **Calculation.** A tighter tolerance that changes nothing: 40 cells, 80 °C and 0 °C at the ends, conductivity 1, but 10⁻⁶ in cells 21 and 40; Condition number: 3.8 × 10⁷; At three quarters of the length, tolerance 10⁻³, 10⁻⁴, 10⁻⁵, and 10⁻⁶: 0 °C after 20 rounds; Tolerance 10⁻⁸: 40.0 °C after 40 rounds

**To remember.** A small change per round or a small residual does not show that an iteration has arrived. Tighten the tolerance by a factor of ten and see whether the wanted quantity still moves. If it does, the iteration has not arrived. If it does not, this is a good sign, and a guarantee only if the condition number times the tolerance is small.

**How exact is exact enough?** The system itself is only an approximation of the equation. On the finest grid, the middle of the plate is wrong by 0.002 °C even if the system is solved perfectly. It makes no sense to solve it to 12 digits. A common rule is to stop when the error of the iteration is about a tenth of the error of the grid. Two situations need more: a refinement study, in which small differences between grids are evaluated (Section 11), and derivatives calculated through the solver (Section 10).

> **Calculation.** The error of the grid on the plate: Middle on 16, 32, and 64 cells: 11.2572, 11.2320, 11.2256 °C; Limit by extrapolation (Section 11): 11.2235 °C; Error of 64 cells: 0.0021 °C

## 7. Large systems made faster

**In short.** On the plate, the rounds of the simple method grow with the square of the number of cells per side. Three ideas reduce them. Conjugate gradients choose better directions, and they need a symmetric and positive definite matrix. A preconditioner is a rough solver that is used in every round, and it helps if it fits the equation. Multigrid removes the long waves of the error on coarser grids. For equations such as that of the plate, its number of rounds does not grow when the grid is refined. No method is the best for every matrix.

The plate of Section 6 serves for the comparison of the methods. The Jacobi method needs 7,431 rounds on its finest grid.

### Better directions

The Jacobi method treats each point alone. A better method uses the system as a whole. If $A$ is symmetric and positive definite, as for the rod and the plate, the solution is the lowest point of a valley, the function $\tfrac12\mathbf u^\top A\mathbf u - \mathbf b^\top\mathbf u$. Steepest descent goes downhill along the residual, which is gradient descent with the best length for each step. In a long narrow valley it zigzags, and for the plate it needs as many rounds as Jacobi. The conjugate gradient method chooses each direction so that it does not undo the progress of the earlier ones. After $m$ rounds it has found the best solution among all combinations of the directions seen so far, measured in the energy. On the finest grid it needs 143 rounds, and steepest descent 7,425.

A round costs about the same in both, because the product of matrix and vector dominates [Shewchuk 1994, 10. Complexity]. Most entries of these matrices are zero, and such a matrix is called sparse. The product needs only the other entries, and the matrix need not even be stored.

| Method                                            | 16 × 16 cells | 32 × 32 | 64 × 64 | Rounds grow |
|:--------------------------------------------------|--------------:|--------:|--------:|:------------|
| Condition number                                  |            71 |     285 |   1,140 |             |
| Jacobi                                            |           468 |   1,862 |   7,431 | four times  |
| Steepest descent                                  |           465 |   1,860 |   7,425 | four times  |
| Conjugate gradients                               |            34 |      71 |     143 | twice       |
| Conjugate gradients with incomplete factorisation |            14 |      27 |      51 | twice       |
| Multigrid                                         |             8 |       8 |       8 | not at all  |

Rounds until the error of the plate is a millionth of its initial size, root mean square, starting from zero. The temperatures at the edges are known in all methods. [Calculation: How the rounds were counted: Square plate, left edge 80 °C, other edges 0 °C, cooling number 9, equal cells, start at zero; Exact solution of the system: from multigrid, iterated to rounding; Steepest descent was tested every fifth round; Multigrid: two damped rounds before and after the coarse grid, damping 0.8, error divided by 5.9 per cycle on 64 cells]

**Figure 6.** On the plate, the methods differ by a factor of up to about 930 in rounds, and the gap widens with the grid. The curves show the error of the temperatures on the plate against the number of rounds, both on logarithmic scales. *Try:* go from 16 to 64 cells per side. Jacobi and conjugate gradients move to the right, and multigrid stays. *Simplified:* a round of multigrid costs about eight times as much as a round of the Jacobi method, and one of the preconditioned method about twice as much.

### A rough solver as a helper

A large condition number usually means many rounds, so one changes the system. A preconditioner is an approximate solver $M$ that is cheap to apply. Instead of $A\mathbf u = \mathbf b$ one solves $M^{-1}A\mathbf u = M^{-1}\mathbf b$, whose matrix is closer to the identity. Shewchuk describes it as an attempt to make the valley rounder [Shewchuk 1994, 12. Preconditioning] and advises that for large problems conjugate gradients should nearly always have one [Shewchuk 1994, 12. Preconditioning].

The simplest one divides each equation by its diagonal entry. For the plate it changes nothing, because all diagonal entries are equal. It can help if the conductivity varies. If the two halves of a rod have conductivities that differ by a factor of 1,000, it brings the condition number back to that of a single material, at almost no cost. This depends on the arrangement. If the good conductor lies between two poor ones, the condition number falls by less than a half. The incomplete factorisation in the table is an elimination in which every newly created entry is simply dropped.

> **Calculation.** A rod of two materials, conductivities 1 and 1,000, no cooling, 64 cells: Condition number: 415,205; After division by the diagonal: 1,659; One material: 1,659

> **Calculation.** The good conductor in the middle: Conductivities 1, 1,000, and 1 on 21, 22, and 21 cells, no cooling; Condition number: 1,554,991; After division by the diagonal: 924,749

A good preconditioner contains knowledge about the equation. A solver for a simpler, similar equation is often an excellent one. A learned one is possible as well. Its errors then cost only rounds, because the iteration still ends at the solution of the original system, as long as it converges and is stopped by the original residual.

### Multigrid

The Jacobi method has one talent if it is damped, which means that each round goes only a part of the way to the new values. It then removes short waves from the error quickly, and only the long ones stay. Borzì’s notes state this for the damped method as slow decrease, fast smoothing, and independence of the grid [Borzì, multigrid notes, Section 2.1 Iterative methods and the smoothing property]. On a line, two thirds of the way are best for this purpose. Without damping the shortest wave is not removed: it changes its sign in every round and decays as slowly as the longest one. An iteration that is used to remove the short waves is called a smoother.

> **Calculation.** Two thirds of a Jacobi round on a line: Factor of a wave: 1 − (4/3) sin²(kπh/2); For all waves shorter than four cells the factor lies between −1/3 and 1/3; For one half-wave on 64 cells it is 0.9992

**Figure 7.** Damped rounds remove the short waves of the error at once and the long ones hardly. The error along the rod on 32 cells, which at the start consists of a long and a short wave. *Try:* add single rounds and watch which wave disappears. Then switch on the correction from the coarse grid, with no round before it and with two. *Simplified:* one dimension, two waves, and the damped Jacobi method.

What is long on a fine grid is short on a coarse one. Multigrid uses this. After two or three damped rounds, the remaining smooth error is calculated on a grid with cells twice as long, where it solves the equation of the error (**M1**, Section 2), and the result is added as a correction. On the coarse grid the same procedure is used again, down to a grid with one unknown. For the plate, one such cycle reduces the error by a factor of about six on every grid. The whole calculation then costs an amount of work proportional to the number of unknowns.

The gain appears only on fine grids. One cycle costs about as much as eight simple rounds, so eight cycles cost as much as 64 of them. Conjugate gradients, whose rounds cost about as much as simple ones, need 34 of them on 16 by 16 cells and 143 on 64 by 64.

Neither part suffices alone. Without the simple rounds, the correction from the coarse grid does not converge in general [Borzì, multigrid notes, Algorithm 1 (TG scheme)], because the coarse grid does not see short waves. For strong transport, or materials that conduct well in one direction only, the simple version becomes slow or fails. On a plate that conducts a hundred times less in one direction than in the other, it needs 74, 164, and 227 cycles on the three grids. The smoother or the coarse grid then has to be adapted to the equation.

> **Calculation.** Multigrid on a plate with a weak direction: Conductivity 1 from left to right and 0.01 upwards, otherwise as in the table; 16, 32, and 64 cells per side: 74, 164, and 227 cycles instead of 8, 8, and 8

A U-shaped network has a similar structure. This makes the architecture plausible for such problems, but it is no proof that a network learns the method.

**To remember.** For equations such as that of the plate, simple rounds with damping remove the waves of the error that are only a few cells long, and coarse grids remove the longer ones. Together they need a number of rounds that does not grow with the grid.

### Which solver for which matrix

| Matrix                                    | Arises from                                                                          | Method                             |
|:------------------------------------------|:-------------------------------------------------------------------------------------|:-----------------------------------|
| symmetric, positive definite              | diffusion, elastic solids at small load, one implicit step of heat conduction        | conjugate gradients                |
| symmetric, with eigenvalues of both signs | slow flow with velocity and pressure, other problems with a side condition           | MINRES, or a splitting into blocks |
| not symmetric                             | transport, flow at higher speed, linearised heart muscle models in some formulations | GMRES and related methods          |

The properties of the matrix decide on the method. On fine grids, all three rows usually need a preconditioner. A short implicit step of heat conduction is an exception.

Conjugate gradients rely on symmetry and positivity. Applied to the matrix of a flow problem they can fail. The error may fall during the first rounds and then grow again, so the residual has to be followed over many rounds. For matrices that are far from symmetric, the condition number and even the eigenvalues no longer predict the number of rounds of GMRES. For systems with velocity and pressure, **cm8**, section 6, shows the blocks and their preconditioners.

**The square of the residual.** Every invertible matrix can be turned into a symmetric, positive definite one by a trick: instead of $A\mathbf u = \mathbf b$ one minimises $\|A\mathbf u - \mathbf b\|^2$. This leads to the normal equations $A^\top A\mathbf u = A^\top\mathbf b$. The price is high, because the condition number is squared [Shewchuk 1994, 13. Conjugate Gradients on the Normal Equations]. For the rod on 20 cells it grows from 85 to 7,200.

A network that is trained on the mean square of a residual minimises an expression of the same form. If its output were linear in the weights, simple gradient descent would solve the normal equations, which combines the worst matrix with the slowest method. For real networks this is an approximate picture. The lecture **pn3** treats this, and the remedies, which are preconditioners again.

**To remember.** Before choosing an iterative method, ask whether the matrix is symmetric and positive definite. Minimising the square of a residual makes every invertible matrix so, and it squares the condition number.

#### Research: bounds for the number of rounds (research level)

Let the error be measured in the energy norm $\|\mathbf e\|_A = (\mathbf e^\top A\mathbf e)^{1/2}$ for a symmetric positive definite $A$. Steepest descent reduces it per round at least by the factor $(\kappa-1)/(\kappa+1)$, and conjugate gradients satisfy

$$
\|\mathbf e_m\|_A \le 2\left(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\right)^{m}\|\mathbf e_0\|_A .
$$

To reduce the error by a factor $\epsilon$, about $\tfrac{\kappa}{2}\ln\tfrac1\epsilon$ and $\tfrac{\sqrt\kappa}{2}\ln\tfrac2\epsilon$ rounds are sufficient. For a plate without cooling on 64 by 64 cells, $\kappa$ is 1,659, and 11,463 and 296 rounds are sufficient for a millionth. In our calculation with a random solution, steepest descent needed 5,460 and conjugate gradients 137. The bound describes the worst case, and it uses only the two outermost eigenvalues. If the eigenvalues lie in few groups, conjugate gradients need about one round per group. This is why a preconditioner that leaves a few eigenvalues far outside can still be good.

> **Calculation.** Bounds and counts for a plate without cooling, 64 × 64 cells: Condition number: 1 ÷ tan²(π ÷ 128) = 1,659; Steepest descent: 1,659 ÷ 2 × ln(1,000,000) = 11,463 rounds at most; Conjugate gradients: √1,659 ÷ 2 × ln(2,000,000) = 296 rounds at most; Counted with a random solution, error in the energy norm: 5,460 and 137

Conjugate gradients, MINRES, and GMRES are Krylov methods. After $m$ rounds their result lies in the space of $\mathbf b, A\mathbf b, \dots, A^{m-1}\mathbf b$. Each product reaches one cell further, so without a preconditioner that acts over long distances at least as many rounds are needed as there are cells between the source and the place of interest. This fits the doubling in the table, which a local preconditioner does not remove.

For an implicit step of heat conduction the matrix is $I + \Delta t\,A$. Its condition number is below $1 + \Delta t\,(4/h^2+9)$ for the rod and below $1 + \Delta t\,(8/h^2+9)$ for the plate, so for short steps the system is easy, and the previous temperature is a good start.

## 8. Nonlinear equations

**In short.** If the coefficients depend on the solution, the system is no longer linear. Newton’s method replaces it in each round by a linear one. Near a solution at which the derivative is not zero, the number of correct digits about doubles in each round, and far away the method can fail completely. With a wrong derivative it can fail even close to the solution. In a calculation in time, the last step is usually a good start, and one or two rounds per step can be enough.

Warm air rises faster along a hotter rod, so the cooling becomes stronger with the temperature. A simple model multiplies the loss by $1 + u/80$, so that the hot end loses twice as much per degree as before.

**Two cells again.** The equation for the middle is now $17u + 0.1125\,u^2 = 320$. Write it as $F(u) = 17u + 0.1125u^2 - 320 = 0$. Newton’s method replaces the curve by its tangent at the present value and goes to the point where the tangent is zero:

> **Calculation.** One unknown with the stronger cooling: 4 × (2u − 80) + 9u × (1 + u/80) = 0; 17u + (9/80) u² = 320, with 9/80 = 0.1125; Solution: (√(17² + 4 × 0.1125 × 320) − 17) ÷ 0.225 = 16.92734 °C

$$
u_{\text{new}} = u - \frac{F(u)}{F'(u)}, \qquad F'(u) = 17 + 0.225\,u .
$$

From $u = 0$, the first round gives 18.82, the linear answer. The second gives 16.946, the third 16.92734, and the fourth is correct to more than 12 digits. The errors are 1.9, 0.019, 0.000002, and below $10^{-12}$ °C.

> **Calculation.** Four rounds of Newton from zero: Round 1: 18.824, error 1.9; Round 2: 18.824 − (17 × 18.824 + 0.1125 × 18.824² − 320) ÷ (17 + 0.225 × 18.824) = 16.946, error 0.019; Round 3: 16.92734, error 2.0 × 10⁻⁶; Round 4: error below 10⁻¹²

For a whole grid the derivative $F'$ becomes a matrix, the Jacobian $J$, and every round solves one linear system $J\,\boldsymbol\delta = -\mathbf F(\mathbf u)$. The methods of Sections 6 and 7 apply, each to its kind of matrix. With 20 cells the rod needs five rounds.

A simpler way is to take the coefficient from the previous round and to solve the linear equation that results, $(17 + 0.1125\,u_{\text{old}})\,u_{\text{new}} = 320$. This fixed-point or Picard iteration needs no derivative. Its error is reduced by about the same factor in each round, here by 10, and the rod on 20 cells needs 15 rounds for the same accuracy.

> **Calculation.** The two ways compared: Two cells, fixed point, errors of the first four rounds: 1.896, −0.189, 0.019, −0.002 °C; 20 cells, until no temperature changes by more than 10⁻¹¹ °C: Newton 5 rounds, fixed point 15; Middle of the rod with the stronger cooling, 20 cells: 13.90 °C

### When Newton fails

Newton’s method is fast only near a solution at which the derivative is not zero. For the equation $\arctan u = 0$, whose solution is 0, it converges from 1.3. From 1.5 it runs away: −1.69, 2.32, −5.11, 32.3, −1,575.

> **Calculation.** Newton for arctan u = 0: One round: u − arctan(u) × (1 + u²); From 1.5: −1.69, 2.32, −5.11, 32.30, −1,575.32; From 1.3: −1.162, 0.859, −0.374, 0.034

With a wrong derivative the method can fail as well, even close to the solution. Suppose that the cooling grows ten times as strongly with the temperature as above, and that the program forgets this term in the derivative. Each round then multiplies a small error by −1.4, and the values move away from the solution. With a right derivative and a poor start, one goes only part of the way in each round until the residual falls, or one raises the load or the speed in small portions and starts each calculation from the last one.

> **Calculation.** A term forgotten in the derivative: F(u) = 17u + 1.125u² − 320, solution 10.925; Derivative 17 instead of 17 + 2.25u: each round multiplies a small error by 1 − 41.6 ÷ 17 = −1.4, so the rounds move away; With the right derivative, from 0: 18.8, 12.1, 10.96, 10.925

There can also be several solutions, or none. Newton’s method then finds at most one of them, which need not be the one closest to the start, and it gives no hint of the others (**M1**, Section 7).

### Inside a step in time

An implicit step of a nonlinear equation contains a nonlinear system, and so the rounds of Newton stand inside the loop over time, and the rounds of the linear solver inside those of Newton. The value of the previous step is a good start. For the rod with the stronger cooling and steps of 60 s, one round per step gives 13.235 °C in the middle after ten minutes, and fully converged steps give 13.219 °C. The difference of 0.016 °C is small, because the temperature changes little within a step. With steps of 300 s the difference is 0.46 °C.

> **Calculation.** Rounds of Newton inside implicit Euler steps, 20 cells, after 600 s: Steps of 60 s: 13.235 °C with one round per step, 13.219 °C fully converged; Steps of 300 s: 12.15 and 11.69 °C

Each of the nested loops has a tolerance. A tight tolerance inside a loose loop is wasted work, and one that is too loose can slow the outer iteration or prevent it from reaching its own tolerance. If a simulation ends with the message “not converged”, the first useful question is which of the loops it concerns.

**To remember.** Newton’s method doubles the digits only close to a solution where the derivative is not zero. If it fails, first test the derivative against a difference of two runs (Section 10). Then shorten the step in time or raise the load in portions, before you change the solver.

## 9. Numbers in the computer

**In short.** A computer keeps about 16 decimal digits of each number in double precision and about 7 in single precision. Each operation rounds its result. This becomes harmful in two situations. If two nearly equal numbers are subtracted, the digits they have in common disappear and the rounding errors stay. If small numbers are added to a large one, their last digits are lost. On a fine grid, the equations of the rod do both. In single precision, refining the grid of the rod helps up to about a hundred cells and harms beyond a few hundred.

### How a number is stored

A floating-point number consists of a sign, a fixed number of digits, and an exponent. Large and small numbers therefore have the same *relative* accuracy. The largest relative error of rounding to the nearest such number is the unit roundoff, written $\varepsilon$ here.

| Format           | Bits | Unit roundoff $\varepsilon$, at most | Decimal digits, about |
|:-----------------|-----:|--------------------------------:|----------------------:|
| double precision |   64 |                        $1.2\times10^{-16}$ |                    16 |
| single precision |   32 |                        $6.0\times10^{-8}$ |                     7 |
| half precision   |   16 |                        $4.9\times10^{-4}$ |                3 to 4 |
| bfloat16         |   16 |                        $4.0\times10^{-3}$ |                2 to 3 |

Four formats. [Calculation: Unit roundoff: Half the distance from 1 to the next larger number, rounded up; Double: 2⁻⁵³ = 1.11 × 10⁻¹⁶; Single: 2⁻²⁴ = 5.96 × 10⁻⁸; Half: 2⁻¹¹ = 4.88 × 10⁻⁴; Bfloat16: 2⁻⁸ = 3.91 × 10⁻³; Digits: minus the logarithm, 15.95, 7.2, 3.3, and 2.4] The last two are used for training networks. Bfloat16 keeps fewer digits and allows far larger and smaller numbers than half precision.

The result of an addition, subtraction, multiplication, or division is the exact result, rounded, as long as it is neither too large nor too small for the format. Ordinary hardware follows this rule [Higham and Mary 2022, Section 3 Rounding error analysis model]. A single operation is thus never the problem. Shorter numbers are attractive because single precision is typically twice as fast as double [Higham and Mary 2022, Section 1 Introduction] and needs half the memory [Higham and Mary 2022, Section 1 Introduction]. On graphics cards for private use the difference is often much larger.

### The rod in single precision

**Finer and worse.** We solve the equations of the rod by elimination in single precision. With 50 cells the middle is wrong by 0.004 °C, practically the error of the grid. With 1,000 cells it is wrong by 0.07 °C, although the grid alone would leave 0.00001 °C. With 4,000 cells the error is 1.6 °C, and with 10,000 cells the program returns 23.2 °C instead of 17.0 °C. The errors jump from one grid to the next, as rounding errors do, and some grids are better by chance. In double precision the error keeps falling on all of these grids.

> **Calculation.** The middle of the rod in single precision, error against the exact value: 50 cells: +0.0038 °C, in double precision +0.0035 °C; 1,000 cells: −0.071 °C, in double precision +0.000009 °C; 4,000 cells: +1.60 °C; 10,000 cells: +6.21 °C, so the program returns 23.21 °C

The cause can be seen in the matrix. Its diagonal entry is $2 + 9h^2$. With 4,000 cells, $9h^2$ is 0.00000056, and the numbers that single precision can store near 2 are 0.00000024 apart. The cooling is rounded to the nearest of them, and the program calculates with a cooling number of 7.6 instead of 9. With 10,000 cells $9h^2$ is too small to change the stored 2 at all, and the air has disappeared from the equations.

> **Calculation.** The cooling beside the number 2: 4,000 cells: 9 ÷ 4,000² = 5.62 × 10⁻⁷, numbers near 2 are 2.38 × 10⁻⁷ apart; Stored: 2 × 2.38 × 10⁻⁷ = 4.77 × 10⁻⁷, which corresponds to a cooling number of 7.6; The exact rod with this number has 18.9 °C in the middle, 1.9 °C more; 10,000 cells: 9 ÷ 10,000² = 9.0 × 10⁻⁸, less than half the distance, and 2 + this is rounded to 2

Without air, the temperature falls along a straight line, and the middle of the rod has 40 °C. That the program returns 23.2 °C has a second cause: the elimination rounds as well. The condition number (Section 6) of these equations is about 4 × 10⁷. Multiplied by the unit roundoff it exceeds 1, so not a single digit of the result is guaranteed. The 23.2 °C is neither the answer with air nor the one without.

> **Calculation.** Why the program does not return 40 °C either: 10,000 cells without air, condition number: 1 ÷ tan²(π ÷ 20,000) = 4.1 × 10⁷; Times the unit roundoff 6.0 × 10⁻⁸: 2.4; Middle with the stored numbers and an elimination in double precision: 40.0 °C

Both causes have the same root. On a fine grid, neighbouring temperatures are almost equal, and the second difference subtracts them. The information is in the last digits, which are the first to be lost. The rounding error of the second derivative grows with $\varepsilon/h^2$, while the truncation error falls with $h^2$. Their sum has a minimum. Beyond it, a finer grid is worse.

**Figure 8.** In single precision a finer grid makes the result worse beyond some point. The error in the middle of the rod against the number of cells, both on logarithmic scales, solved by elimination with every operation rounded to the chosen precision. *Try:* compare half, single, and double precision, and read off where each curve turns. *Simplified:* one particular order of the operations. Programs that store the cooling separately from the 2 lose fewer digits.

**To remember.** Precision matters when small differences of large numbers carry the information, as on fine grids, in high derivatives, and for matrices with a large condition number, and when many numbers are summed. If refining a grid makes a result noisier, repeat the run in double precision before you search elsewhere.

### Where digits are lost

**Subtraction.** In single precision, 1.0000001 − 1 gives 0.00000012, an error of 19%. The subtraction itself is exact. The number stored before it was already rounded. The cure is to rewrite the formula. For small $x$, $1 - \cos x$ loses most or all digits, and the equal expression $2\sin^2(x/2)$ loses none in this way.

> **Calculation.** 1.0000001 − 1 in single precision: Nearest stored number to 1.0000001: 1 + 2⁻²³ = 1.00000012; Difference: 1.19 × 10⁻⁷ instead of 1.00 × 10⁻⁷, an error of 19%

**Long sums.** A million times 0.1, added one by one in single precision, gives 100,958 instead of 100,000. Each small summand is rounded to the coarse digits of the large sum. If the numbers are added in pairs, the pairs in pairs, and so on, the relative error is below one millionth. Many libraries do this automatically. A loss that is summed over a million points, and the steps of a long calculation in time, are sums of this kind.

> **Calculation.** A million times 0.1 in single precision: One after the other: 100,958, an error of 0.96%; In pairs: 99,999.992, relative error 8 × 10⁻⁸

**Large condition numbers.** As a rule of thumb, a solution can lose one decimal digit for each factor of ten in the condition number. With $\kappa = 10^5$, single precision leaves about two correct digits in the worst case, and double precision eleven. Preconditioning does not remove this loss if the original matrix was already stored with rounded entries.

**What to do in practice.** Solvers mostly calculate in double precision. Networks train in single precision or less, because their error is usually far above $10^{-7}$. Problems arise where the two meet: a residual with second derivatives, a loss that is to fall below $10^{-10}$, or an optimiser that solves linear systems with a large condition number. A common compromise is mixed precision, in which the expensive rounds are calculated in single precision and the residual and the small corrections in double precision.

Rounding errors: bounds, and what usually happens

The model of rounding is one line, $\mathrm{fl}(a \circ b) = (a\circ b)(1+\delta)$ with $|\delta| \le \varepsilon$, and all bounds follow from it by repeated use.

For a sum of $n$ numbers added one after the other, the error is at most about $n\varepsilon\sum|a_i|$. If the summands have the same sign, this is a relative error of $n\varepsilon$. For sums with both signs, it can be arbitrarily large relative to the result. Adding in pairs replaces $n$ by $\log_2 n$.

Such bounds assume that all errors point the same way. Johnson’s notes call them typically too pessimistic [Johnson 2019, Section 3 Average errors], because errors of random sign grow only with $\sqrt n$. The sum of the million equal numbers is a counterexample. Its errors are not random. In each range of the sum they have the same sign, so the result is far worse than the estimate with the root.

In very short formats, small updates are lost completely if they are below half the distance to the next number. Higham and Mary describe this for the training of networks, where the information of the update disappears [Higham and Mary 2022, Section 1.2.3 Machine learning]. Training in 16 bits therefore usually keeps a copy of the weights in 32 bits.

## 10. Derivatives by a program

**In short.** To fit a parameter or to train a network, one needs the derivative of a program’s result. Differences of two runs need a step that is neither too large nor too small, and one run per parameter. Automatic differentiation applies the chain rule to every operation and has no step. Its backward mode gives the derivatives of one result for all parameters at the price of a few runs, and it has to remember the whole calculation. It differentiates the program, with all its errors, and not the equation.

How does the temperature in the middle change if the air cools more strongly? For the rod the exact answer is −1.283 °C per unit of the cooling number.

> **Calculation.** The exact derivative of the middle temperature: Middle as a function of the cooling number c: 40 ÷ cosh(√c ÷ 2); Derivative: −(middle × tanh(√c ÷ 2)) ÷ (4√c); −17.00 × 0.905 ÷ 12 = −1.283 °C

### Two runs and a difference

Run the program with the cooling number 9 and again with $9 + s$, and divide the change by $s$. The error has two parts. If $s$ is large, the curve is not a straight line, and the error grows with $s$. If $s$ is small, the two results agree in almost all digits, and their rounding errors are divided by a tiny number.

**Figure 9.** A step that is too small ruins a derivative as surely as one that is too large. The error of the derivative of the middle temperature, calculated from two runs of the program with 20 cells, against the step in the cooling number, on logarithmic scales. The reference is the exact derivative of the same program, calculated with the discrete adjoint that is explained at the end of this section. *Try:* change from double to single precision, and compare the one-sided with the central difference. *Simplified:* a program with a few dozen operations. Long programs usually have more rounding noise, so that their best step is longer and their smallest error larger.

The best step is a compromise. For a function with values, derivatives, and arguments of ordinary size, a one-sided difference is best with a step of about $2\sqrt\varepsilon$, and about half of the digits are lost. A central difference, with runs at $9+s$ and $9-s$, is best near $(3\varepsilon)^{1/3}$ and loses about a third. In double precision these steps are $2\times10^{-8}$ and $7\times10^{-6}$, and in single precision 0.0005 and 0.006. For the rod the best steps are longer, because its temperature bends only slowly when the cooling number changes. The figure shows about $10^{-4}$ for the central difference in double precision.

> **Calculation.** Best steps for a function of ordinary size: Double, one-sided: 2 × √(1.1 × 10⁻¹⁶) = 2.1 × 10⁻⁸; Double, central: (3.3 × 10⁻¹⁶) to the power 1/3 = 6.9 × 10⁻⁶; Single, one-sided: 0.00049; Single, central: 0.0056

> **Calculation.** The best central step for the rod: Error of the curve: s² × f‴ ÷ 6, rounding error about ε × f ÷ s, so the best step is the cube root of 3εf ÷ f‴; f = 17.0 °C, f‴ = −0.024 °C; Size: the cube root of 3 × 1.1 × 10⁻¹⁶ × 17.0 ÷ 0.024 = 6 × 10⁻⁵

If the result contains more noise than rounding, for example from an iteration stopped early, $\varepsilon$ has to be replaced by the size of this noise, and the best step becomes much larger.

A step far below the best one destroys the result. For the rod in single precision and a step of 0.00001, both runs return the same number, and the derivative comes out as zero.

> **Calculation.** A step of 0.00001 in single precision, 20 cells: The diagonal entry is 2 + c ÷ 400, and it changes by 2.5 × 10⁻⁸; Numbers near 2 are 2.4 × 10⁻⁷ apart, so the stored entry is the same; Both runs give the same temperature

With $n$ parameters, $n+1$ runs are needed. For a network with a million weights this is out of the question. As a test of other methods it is indispensable. It covers only the branch of the program that ran. If upwind differences follow the sign of the speed, for example, both signs have to be tested.

### The chain rule, forwards and backwards

A program is a long list of simple operations, and the derivative of each is known. Automatic differentiation combines them by the chain rule, in numbers and not in formulas. The rod with two cells is a program of three lines. Its inputs are the temperature of the water $T = 80$ and the cooling number $c = 9$. Its result is a measure of the loss to the air, $q$.

| Line     | Value | Forwards, derivative with respect to $c$ | Backwards, derivative of $q$ with respect to this line |
|:---------|------:|----------------------------------------------:|------------------------------------------------------------:|
| $d = 8 + c$ |    17 |                                             1 |                                                       −9.97 |
| $u = 4T/d$ | 18.82 |                                        −1.107 |                                                           9 |
| $q = c\,u$ | 169.4 |                                          8.86 |                                                           1 |

A program of three lines, differentiated in both directions. [Calculation: The entries of the table: u = 4 × 80 ÷ 17 = 18.82, q = 9 × 18.82 = 169.4; Forwards: −4 × 80 ÷ 17² = −1.107, then 18.82 + 9 × (−1.107) = 8.86; Backwards: 1, then c = 9, then 9 × (−1.107) = −9.97; For c: 18.82 − 9.97 = 8.86 (unrounded 18.824 − 9.965); For T: 9 × 4 ÷ 17 = 2.12]

**Forwards**, one follows an input. If $c$ grows by a small amount, $d$ grows by the same amount, $u$ falls by 1.107 times this amount, and $q$ changes by $u + c\cdot(-1.107) = 8.86$. To learn the effect of $T$, a second pass is needed.

**Backwards**, one starts from the result and asks for each line how strongly it affects $q$. For $u$ it is $c = 9$. For $d$ it is $9\cdot(-4T/d^2) = -9.97$. The input $c$ is used twice, directly in the last line and through $d$, and the two contributions are added: $18.82 - 9.97 = 8.86$. For $T$ one finds $9\cdot 4/17 = 2.12$ in the same pass. A single backward pass gives the derivative with respect to all inputs.

Backpropagation is this reverse mode, applied to the loss of a network.

### The price

Let a program have $n$ inputs and $m$ results. Forward mode needs $n$ passes, and reverse mode $m$. Each pass costs a few times as much as the program itself. The survey by Baydin et al. gives a factor that is guaranteed to be below 6 and is typically 2 to 3 [Baydin et al. 2015, Section 3.2 Reverse Mode]. This counts operations, not time on a given machine.

The reverse mode needs all intermediate values, because the backward pass uses them. The memory grows, in the worst case, with the number of operations [Baydin et al. 2015, Section 3.2 Reverse Mode]. For a simulation with thousands of steps this is the real limit. Checkpointing stores only some of the states and calculates the others again, and so exchanges time for memory [Blondel and Roulet 2024, Section 8.5 Checkpointing].

| You have                    | Use                                                         | Passes                                   |
|:----------------------------|:------------------------------------------------------------|:-----------------------------------------|
| one input, many results     | forward mode                                                | 1                                        |
| a loss, many parameters     | reverse mode                                                | 1, with memory for the whole calculation |
| a program you cannot change | differences                                                 | $n+1$ or $2n$                     |
| any derivative code         | a comparison with central differences in a random direction | 2 runs                                   |

Which derivative for which purpose.

**To remember.** Differentiate forwards if there are few inputs and backwards if there are few results. Test every derivative, in each branch of the program, against a central difference, with several steps, in double precision.

### Higher derivatives in networks trained on equations

A network that is trained on the equation of the rod needs $u''$ with respect to its input $x$, and then the derivative of the resulting loss with respect to all weights. Automatic differentiation is applied repeatedly. Three things are worth knowing.

First, the derivatives are exact for the network, up to rounding, and there is no truncation error. This does not make the network a solution. The equation is still tested only at the chosen points.

Second, the price grows with the order and the dimension. In $d$ dimensions the sum of the second derivatives needs $d$ of them, each with a pass of its own. If reverse mode is nested in reverse mode, the stored calculation grows with every level. It is cheaper to differentiate forwards on top of one backward pass, or to carry the first two derivatives along through the layers.

Third, a network with ReLU units is piecewise linear. Its second derivative is zero wherever it exists, so the loss sees only $9u$ and is best satisfied by $u = 0$ inside the rod. Smooth units such as tanh are needed.

Instead of the exact derivatives, one may take differences of the network’s output. Then the step reappears, with both of its errors. Zhu et al. trained one model on ten families of equations in one space dimension and plotted the test error of the trained model against the step. They found curves with a minimum, for every precision [Zhu et al. 2025a, Figure 7]. In their case double and single precision came close to automatic differentiation over a broad range of steps, and the two 16-bit formats had only a narrow range and a larger error [Zhu et al. 2025a, Figure 7]. This concerns the differences. With automatic differentiation in forward mode, the test error was nearly the same in the 16-bit formats and in single precision [Zhu et al. 2025a, Section 4.4 Accuracy and efficiency of differentiation methods].

### Through a solver

A program that solves $A\mathbf u = \mathbf b$ can also be differentiated, and here the structure helps. **M1**, Sections 8 and 9, introduces the influence function, which tells how much each place contributes to one wanted quantity. For a system of equations it is a vector $\boldsymbol\Psi$ with one number for each equation.

**Two unknowns.** With 3 cells, the equations of the rod are $27u_1 - 9u_2 = 720$ and $-9u_1 + 27u_2 = 0$, and their solution is $u_1 = 30$ °C and $u_2 = 10$ °C. The wanted quantity is $u_1$. We ask how it changes if the cooling number grows at one of the two points only.

First we solve the same system once more, with 1 in the first equation and 0 in the second as right side, because $u_1$ is wanted. The result is $\Psi_1 = 1/24$ and $\Psi_2 = 1/72$. If the cooling number at the second point grows by a small amount $s$, the second equation gains the term $s\,u_2 = 10s$ on its left side. This acts like a source of $-10s$ in this equation, and it changes $u_1$ by $-10s/72$, which is −0.14 °C per unit of the cooling number. At the first point the same step gives $-30/24 = -1.25$ °C per unit. One additional solution has given both derivatives.

> **Calculation.** The influence vector for 3 cells: 27Ψ₁ − 9Ψ₂ = 1 and −9Ψ₁ + 27Ψ₂ = 0, so Ψ₁ = 3Ψ₂ and 72Ψ₂ = 1; First point: −30 ÷ 24 = −1.25 °C per unit; Second point: −10 ÷ 72 = −0.139 °C per unit; Check with central differences of two runs: −1.250 and −0.139

In general, the influence vector solves the system with the transposed matrix:

$$
A^\top\boldsymbol\Psi = \mathbf g, \qquad \frac{dq}{dp} = \boldsymbol\Psi\cdot\Big(\frac{d\mathbf b}{dp} - \frac{dA}{dp}\,\mathbf u\Big) .
$$

The vector $\mathbf g$ selects the quantity $q = \mathbf g\cdot\mathbf u$. In the example it is $(1, 0)$, and the matrix is equal to its transpose. The bracket is the source that a change of the parameter $p$ creates. In the example, $\mathbf b$ does not depend on $p$, and $\frac{dA}{dp}\mathbf u$ is $(0, 10)$ for the second point. This is the discrete adjoint. One additional solution serves for all parameters.

**Nineteen places, one more solution.** Let the cooling number be different at each of the 19 inner points of the rod with 20 cells. One solution with $A^\top$ gives the effect of each on the temperature in the middle. All of them together add up to −1.280 °C per unit, close to the exact −1.283. A change near the water, at 5% of the length, has an effect of −0.037, one in the middle −0.128, and one at 95% of the length −0.0006.

> **Calculation.** The effect of each cooling number on the middle, 20 cells: Solve the same system, every equation multiplied by h², with 1 at the middle point as right side; Effect of point i: −h² × influence × temperature; At 5% of the length: −0.0366, at 50%: −0.1280, at 95%: −0.00064 °C per unit; Sum of all 19: −1.280; Check with two runs of the program: −1.280

The −1.280 is the exact derivative of the program with 20 cells. The equation has −1.283. Discretising first and differentiating afterwards gives a derivative that fits the program. This is what an optimiser needs, and it contains the error of the grid.

If the system is solved by rounds of iteration, automatic differentiation would go backwards through every round and store them all. It also differentiates an unfinished result. After 200 rounds of Jacobi, the temperature in the middle of the rod is wrong by 1.4% and its derivative by 5.5%. The derivative arrives later, because it has to wait for the temperature. It is better to finish the iteration and to solve the system with $A^\top$ separately, with its own tolerance. This needs no stored rounds. The result is the derivative of the finished solution, and not that of a program that always stops after 200 rounds.

> **Calculation.** Jacobi on 20 cells, differentiated round by round: After 100 rounds: temperature wrong by 14.6%, derivative by 34.4%; After 200 rounds: temperature wrong by 1.4%, derivative by 5.5%; After 300 rounds: temperature wrong by 0.1%, derivative by 0.7%; Both against the finished solution of the same system

**To remember.** A derivative belongs to the program, not to the equation. If an iterative solver is run until it has arrived, solve the transposed system instead of differentiating every round, and use a tighter tolerance than for the solution alone.

Both modes on a textbook example

The survey by Baydin et al. uses a function with two inputs, and its numbers can be followed line by line.

For $y = \ln x_1 + x_1x_2 - \sin x_2$ at $(2, 5)$, the value is 11.652. Forward mode follows $x_1$: the three terms contribute $1/2$, $5$, and $0$, in total 5.5. A second pass for $x_2$ gives $0 + 2 - \cos 5 = 1.716$. Reverse mode starts with 1 at $y$ and gives both numbers in one pass.

> **Calculation.** The function at (2, 5): ln 2 + 10 − sin 5 = 0.693 + 10 + 0.959 = 11.652; For the first input: 1/2 + 5 = 5.5; For the second input: 2 − cos 5 = 1.716

In the language of matrices, one forward pass calculates a Jacobian-vector product $J\mathbf v$, and one backward pass a vector-Jacobian product $\mathbf w^\top J$. Neither builds $J$. Krylov methods for Newton systems need only such products, and so the Jacobian of a large problem need never be stored.

Curvature at the price of a few runs, and estimates with random directions

A matrix of second derivatives with a million rows cannot be stored, but its product with a vector costs only a few runs of the program.

The product $H\mathbf v$ of the Hessian with a vector is the derivative of the gradient in the direction $\mathbf v$: one forward pass through the backward pass. Its price is a constant multiple of the price of the function [Blondel and Roulet 2024, Section 9.9 Summary]. Optimisers that use curvature rest on this.

The sum of the second derivatives in many dimensions is the trace of a Hessian. The Hutchinson estimator replaces it by $\mathbf v^\top H\mathbf v$ with a random vector $\mathbf v$ whose entries are +1 or −1. On average this is the trace. For $f = -\sin(x_1 + x_2)$ where the sine is 1, all four entries of $H$ are 1, and the trace is 2. The estimate is 4 or 0, each in half of the cases, so its mean is right and its scatter as large as the trace itself.

> **Calculation.** One random direction with four equal entries: Directions (1, 1) and (−1, −1): sum of all entries = 4; Directions (1, −1) and (−1, 1): 1 − 1 − 1 + 1 = 0; Mean 2, standard deviation 2; Mean square of estimate − 2: (4 + 4) ÷ 2 = 4

There is a trap. If the estimate stands inside a squared residual, the mean of the square is too large by the variance. With the target 2 and the residual zero, the mean square is 4 and not 0. Training then also lowers the scatter, which was not intended. Two independent estimates, multiplied with each other, remove this error.

Use exact second derivatives in two or three dimensions, and random directions only if the dimension is large.

## 11. Is the equation solved correctly?

**In short.** A program can run without complaint, give a smooth picture, and solve a different equation. Two kinds of tests are needed. In the first, one invents solutions, calculates the sources that belong to them, and checks that the error falls with the promised order. A fault shows only if the invented solution is sensitive to it, so one takes at least two. The second concerns the real problem: one repeats the calculation on finer grids and estimates from the changes how large the remaining error of the grid is. This works if the grids resolve everything that matters, and it does not reveal a wrong equation.

Two questions have to be kept apart. Does the program solve its equation correctly? This is verification. Is the equation the right one for the real object? This is validation, and Section 12 treats it. Oberkampf and Trucano, following Roache, call the first a matter of mathematics and computer science and not of physics [Oberkampf and Trucano 2002, Section 2.3 Methodology for Verification]. The first must be answered first, because otherwise an error of the program and one of the model can compensate each other.

### Testing the program with an invented solution

For most equations no exact solution is known. One can be made. Choose any smooth function, for example $u(x) = e^x$, and insert it into the equation. For the rod, $-u'' + 9u = 8e^x$. So $e^x$ is the exact solution of the same equation with the additional source $8e^x$ and the end values 1 and $e$. Now give this source and these end values to the program and compare. This is the method of manufactured solutions.

The size of the error says little. The decisive test is its order. If the cells are halved repeatedly and the error falls to a quarter each time, the test has found no fault in the parts of the program that this solution uses. A fault whose effect happens to vanish for this solution remains hidden.

| Program                                | Invented solution | 8 cells |       16 |        32 |        64 | Order |
|:---------------------------------------|:------------------|--------:|---------:|----------:|----------:|------:|
| correct                                | $\sin(\pi x)$          |  0.0067 |   0.0017 |   0.00042 |   0.00011 |   2.0 |
| ignores the value given at the far end | $\sin(\pi x)$          |  0.0067 |   0.0017 |   0.00042 |   0.00011 |   2.0 |
| correct                                | $e^x$          | 0.00014 | 0.000036 | 0.0000089 | 0.0000022 |   2.0 |
| ignores the value given at the far end | $e^x$          |     1.9 |      2.3 |       2.5 |       2.6 |  none |
| cooling number 8 instead of 9          | $e^x$          |    0.11 |     0.12 |      0.12 |      0.12 |     0 |
| insulated end with a rough formula     | $e^x$          |   0.065 |    0.030 |     0.015 |    0.0072 |   1.0 |
| cooling $9u'$ instead of $9u$   | $e^x$          |  0.0027 |  0.00066 |   0.00016 |  0.000041 |   2.0 |
| cooling $9u'$ instead of $9u$   | $\cos x$          |    0.88 |     0.85 |      0.85 |      0.85 |     0 |

Largest error at the inner points of the rod, and for the insulated end also at this end, for a correct program and four faulty ones. [Calculation: How the order is calculated: Correct program, eˣ, 32 and 64 cells: 8.894 × 10⁻⁶ ÷ 2.225 × 10⁻⁶ = 4.00; Order: the logarithm of the ratio to the base 2, here 2.0; Insulated end: 0.01462 ÷ 0.00718 = 2.04, order 1.0] For the insulated end, the slope at the far end is given instead of the temperature, and it is replaced by the difference of the last two values.

The second row is the important one. The program contains a fault: it uses zero at the far end whatever the user enters. The test with $\sin(\pi x)$ cannot find it, because this function is zero at the end. Our running example would not find it either. The test with $e^x$ finds it at once.

The sine hides the rough formula at the insulated end as well, because its second derivative is zero at the end. An invented solution should therefore have no special values at the ends and no symmetry, and it should give every term of the equation something to do.

Even then, one solution is not enough. All derivatives of $e^x$ are equal, so this function cannot tell the terms of the equation apart. The program in the last two rows calculates with $9u'$ instead of $9u$. It passes the test with $e^x$ at second order. With $\cos x$ its error stays near 0.85, however fine the grid is.

> **Calculation.** A fault that the exponential function hides: Program with −u″ + 9u′ instead of −u″ + 9u; eˣ, source 8eˣ, 8 to 64 cells: errors 0.0027, 0.00066, 0.00016, 0.000041, order 2.0; cos x, source 10 cos x: 0.88, 0.85, 0.85, 0.85, order 0

Oberkampf and Trucano report a study in which 21 mistakes were put into programs for flow, and the method found each one that made the equations wrong [Oberkampf and Trucano 2002, Section 3.4.3 Algorithm Testing]. Mistakes that only waste time are not found. A part of the program that the test does not use, for instance another kind of boundary, is not tested.

**Figure 10.** The same faulty program passes one test and fails another. The largest error against the number of cells on logarithmic scales, with a dashed line for second order. *Try:* choose the program that ignores the far end, first with the sine and then with the exponential function. Then test the program with the rough insulated end. Its error falls too slowly with the exponential function, and the sine hides this fault too. The program with $9u'$ passes with $e^x$ and fails with $\cos x$. *Simplified:* only one fault at a time.

**To remember.** A test that a faulty program would also pass says nothing about this fault. Invent at least two solutions of different kinds that are not zero at the boundary, and compare the observed order with the promised one.

### Estimating the error of a real calculation

For the real problem the exact solution is unknown. The difference between two grids is known, and if the error follows $a\,h^p$, this difference tells the error that is left. With grids whose cells differ by the factor $r$,

$$
\text{error of the finer grid} \;\approx\; \frac{u_{\text{coarse}} - u_{\text{fine}}}{r^{\,p} - 1} .
$$

For second order and halved cells this is a third of the last change. Subtracting the estimate gives a better value, which is called Richardson extrapolation.

**The rod on three grids.** With 4, 8, and 16 cells the middle has 17.519, 17.137, and 17.038 °C. The changes are 0.382 and 0.100, and their ratio is 3.8, which corresponds to an observed order of 1.93. The theory says 2, so the grids are fine enough for the estimate. The remaining error on 16 cells is a third of the last change, 0.033 °C. The true one is 0.034. The extrapolated value is 17.0043 °C, and the exact one 17.0038.

> **Calculation.** Three grids: Changes: 17.519 − 17.137 = 0.382 and 17.137 − 17.038 = 0.100 °C; Ratio 3.82, order 1.93; Estimate: 0.0999 ÷ 3 = 0.0333 °C, true error 0.0337 °C; Extrapolated: 17.0376 − 0.0333 = 17.0043 °C, exact 17.0038 °C; With the safety factor: 1.25 × 0.0333 = 0.042 °C

Two grids give a difference. Only a third one shows whether the error follows the assumed order. In the engineering literature the estimate is multiplied by a safety factor and given as a percentage, the grid convergence index. A tutorial of NASA recommends the factor 1.25 for three or more grids [NPARC Alliance (NASA Glenn), grid convergence tutorial, t1] and the factor 3 for two grids [NPARC Alliance (NASA Glenn), grid convergence tutorial, t1]. For the rod on three grids, the factor 1.25 gives 0.042 °C, which includes the true error. The factor comes from experience. The index is no strict bound.

### What three grids do not show

**A wrong program.** A refinement study measures the distance to the limit of the program itself. The program with the cooling number 8 passes it with the order 1.94, although its limit is 18.4 °C and not 17.0 °C. The tests with invented solutions therefore come first.

> **Calculation.** The wrong program on three grids: Cooling number 8; 4, 8, and 16 cells: 18.824, 18.483, 18.394 °C; Ratio 3.84, order 1.94; Limit: 40 ÷ cosh(√8 ÷ 2) = 18.36 °C

**A detail between the points.** The grids must resolve everything that matters. Suppose that a narrow strip of the rod, between 0.30 and 0.31 of its length, is heated. None of the points of the three grids lies in it, so the three temperatures and the order 1.93 are the same as above. The exact middle can be 22.0 °C.

> **Calculation.** A source that three grids miss: Source of 6,700 between x = 0.30 and 0.31, none elsewhere; Points of 4, 8, and 16 cells near it: 0.25 and 0.3125, so the results are unchanged: 17.519, 17.137, 17.038 °C; Exact middle: 17.004 + 4.976 = 21.98 °C

**An accident.** Three numbers can show the promised order by chance, while the error still follows another law. The box at the end of this section gives an example that only a fourth grid reveals.

### Good practice

Refine the whole grid by the same factor. The policy of the Journal of Fluids Engineering recommends a factor above 1.3 in the cell length, from experience [Celik et al., JFE policy statement, Recommended Procedure for estimation of discretization error]. Evaluate the quantity you need, and not only an average. Solve the systems more precisely than the differences you want to interpret. Refine space and time separately. Remember that the observed order is a property of the quantity: in Section 1 the same calculation showed second order for the temperature and first order for a simple estimate of the heat. The lecture **cm10**, section 4, applies this to the flow in an artery.

**To remember.** For a second-order method, the error that remains after halving the cells is about a third of the last change, once the observed order is close to two. At least three grids are needed to see this order, and they have to resolve every detail that matters. They do not show whether the equation is the right one.

When the estimate fails

The estimate rests on a single term $a\,h^p$, and other terms can imitate it or hide it.

- **Too coarse.** Let a quantity behave like $1 + h^2 + 40h^3$. On grids with $h = 0.8$, $0.4$, and $0.2$ the observed order is 2.96, although the method is of second order. [Calculation: An order that is too high: Values for 0.8, 0.4, and 0.2: 22.12, 3.72, 1.36; Changes 18.40 and 2.36, ratio 7.80, order 2.96] An observed order above the promised one is a warning, not a success.
- **Right by accident.** Let the error be $14h + h^3$, so that the method is of first order, although second order was expected. On grids with $h = 4$, $2$, and $1$ the observed order is exactly 2. For this order the estimate is 7, and the true error is 15. A fourth grid shows the fault, with an order of 1.4. [Calculation: An order that looks right: Errors for h = 4, 2, 1, and 0.5: 120, 36, 15, 7.125; Changes 84 and 21, ratio 4, order 2, estimate 21 ÷ 3 = 7; Next change 7.875, ratio 2.67, order 1.4]
- **Oscillating.** If the two changes have different signs, their ratio is negative and the formula gives no order. The editorial policy of the Journal of Fluids Engineering uses the absolute value of the ratio [Celik et al., JFE policy statement, Recommended Procedure for estimation of discretization error] and then still calculates a number. It takes the different signs as a sign of oscillating convergence [Celik et al., JFE policy statement, Recommended Procedure for estimation of discretization error], and the same paper adds that the procedure fails if a change is very close to zero.
- **Coupled refinement.** If the step in time is divided by four whenever the cells are halved, an implicit Euler method shows a ratio of four. It looks as if the time step were of second order as well. We tested this with the rod: the ratio is about 4 in the coupled study, and about 2 if only the step is halved. [Calculation: Two refinement studies for implicit Euler steps, rod after two minutes: Together, 40, 80, and 160 cells with steps of 1.875, 0.469, and 0.117 s: errors 0.00719, 0.00165, 0.00040 °C, last ratio 4.1; Steps alone, 20 cells, 1.875, 0.938, and 0.469 s, against infinitely small steps: −0.0095, −0.0049, −0.0025 °C, last ratio 2.0]
- **The same wrong order.** The index checks itself by comparing two of its own values. This comparison uses the order that was calculated from the same three numbers and is therefore always satisfied. It is not independent evidence.
- **The solver.** If the systems are solved only roughly, the changes between grids contain the error of the iteration.

An estimate for one quantity on one series of grids says nothing about a quantity that was not examined.

## 12. Is it the right equation?

**In short.** A solution without numerical error is still only the solution of an equation. For the rod, an uncertainty of 20% in the cooling changes the middle by more than 2 °C, a hundred times the error of a grid with 20 cells. A budget places all errors of one quantity side by side and shows where more work is worthwhile. It holds for this quantity and this purpose only. If another quantity is wanted, or if two variants are compared on different grids, the order of the errors can change. Agreement with a measurement counts only within the uncertainty of both.

The cooling number 9 contains a coefficient for the transfer of heat to the air, and we assume that this coefficient is known only to 20%. We also assumed that the cooling per degree does not depend on the temperature. All these errors can be expressed in the same quantity, the temperature in the middle:

| Source of the error | Example                                                                               | Change of the middle, °C |
|:--------------------|:--------------------------------------------------------------------------------------|-------------------------:|
| Grid                | 20 cells                                                                              |                   +0.022 |
| Grid                | 8 cells                                                                               |                   +0.134 |
| Solver              | Jacobi, 20 cells, stopped when no temperature changes by more than 0.001 °C per round |                   −0.021 |
| Precision           | single precision, 20 cells                                                            |             below 0.0001 |
| Step in time        | two minutes after the start, steps of 60 s                                            |                    −0.13 |
| Parameter           | cooling number 20% larger or smaller                                                  |             −2.1 or +2.6 |
| Assumption          | cooling per degree grows with the temperature, as in Section 8                        |                     −3.1 |

An error budget for the rod. The exact value of the model is 17.0 °C. [Calculation: The rows of the table: Grid: 17.025 and 17.137 °C instead of 17.004 °C; Solver, 20 cells: stopped after 303 rounds at 17.004 °C, 0.021 °C below the finished solution; Single precision, 20 cells: 0.000028 °C; Cooling number 10.8 or 7.2: 14.9 or 19.6 °C; Cooling 9 × (1 + u/80): 13.9 °C; Two cells: 18.8 °C]

With this table, the next step is clear. A finer grid would change hundredths of a degree, while whole degrees are uncertain. It would be more useful to measure the cooling.

The order of the rows belongs to this quantity and to this purpose. For the heat drawn from the water it is different. Estimated from the first two points of 8 cells, this heat is wrong by 17%, and 20% of cooling changes it by only about 10%. If two variants of the rod are compared, the unknown part of the cooling largely cancels. The error of the grid does so only if both variants use the same grid. One per cent more cooling lowers the middle by 0.11 °C, whether the cooling number is 7.2, 9, or 10.8. With 8 cells for one variant and 16 for the other, the difference comes out almost twice as large, and the grid is then the larger error.

> **Calculation.** The heat drawn from the water: First two points, 8 cells: 200.4 instead of 241.2, error −17%; Cooling number 10.8 or 7.2: +9% or −10%

> **Calculation.** One per cent more cooling: Change of the middle at the cooling numbers 7.2, 9, and 10.8: −0.114, −0.115, and −0.113 °C; First variant on 8 cells and second on 16: −0.214 °C

The table also shows a danger. The error of the grid with 20 cells and that of the early stop are almost equal and have opposite signs, so the unfinished calculation returns 17.004 °C, the exact value. This is an accident. A single comparison with a known answer would have praised the wrong combination.

**Comparing with a measurement.** Suppose that a thermometer in the middle shows 15.5 °C above the room, with an uncertainty of 0.3 °C. The model says 17.0. The difference of 1.5 °C is five times the uncertainty of the measurement and seventy times the error of the grid, so neither explains it. An uncertainty of 20% in the cooling does. The measurement is compatible with the model, and it does not confirm it either, because the version with the stronger cooling would fit as well, with a coefficient that is 15% smaller.

> **Calculation.** The thermometer shows 15.5 °C: Difference: 17.0 − 15.5 = 1.5 °C, five times 0.3 °C; 1.5 ÷ 0.022 = about 70 times the error of 20 cells; The model with even cooling gives 15.5 °C for a cooling number of 10.3, 14% more than 9; The model with the stronger cooling gives it for 7.7, 15% less than 9

If the cooling number is now adjusted until the middle agrees, the same measurement can no longer serve as a test. A test needs something that was not used, and for which the two versions differ by more than the uncertainty of the measurement. After two minutes the middle would differ by only 0.1 °C between the two versions, which this thermometer cannot show. In the steady state at one eighth of the length, they differ by 1.6 °C.

> **Calculation.** Two versions that agree in the middle: Even cooling with the cooling number 10.26, and stronger cooling with 7.69, both 15.5 °C in the middle, 40 cells; Middle after two minutes: 4.1 and 4.2 °C, 0.10 °C apart; At one eighth of the length, steady: 53.5 and 51.9 °C; Largest difference in the right half, steady: 0.3 °C

The numerical error belongs into such a comparison, and it is not the whole uncertainty. The editorial policy quoted in Section 11 says of its own index that it does not include errors of the model [Celik et al., JFE policy statement, Recommended Procedure for estimation of discretization error]. **M4**, section 3, explains how the spread of an input is carried through a formula, **t5**, section 4, carries uncertain inputs through a clotting model, and **cm10** what a validation of heart and vessel models requires.

**To remember.** Write all errors in the unit of the quantity you need, side by side. Work on the largest. Further digits add little if a coefficient that matters as much as the cooling of this rod is known only to 20%. A comparison of two variants can be an exception, because this uncertainty then largely cancels.

## 13. What a learned solver inherits

**In short.** A network that replaces a solver learns from the results of a solver, with their errors. Its reported error is usually the distance to these results, not to the exact solution. A network trained on an equation replaces the grid by points and the solver by an optimiser, and it meets order, conditioning, and precision again under other names. In both cases the tests of Sections 11 and 12 apply.

### Labels with an error

**A perfect student.** A network learns the temperature of rods with different cooling numbers from a solver with 8 cells. Suppose that it reproduces the labels without any error, also for rods it has not seen. Its test error is zero. For our rod it answers 17.137 °C, as its teacher does, and it is wrong by 0.134 °C. No additional training example from the same solver on the same grid can reveal this or reduce it. The error that the grid causes has the same sign in every label. Errors that scatter at random from label to label are different, because they can average out in training.

> **Calculation.** Labels with scattered errors: 200 cooling numbers from 5 to 13, random error of 0.13 °C in each label, fitted by a polynomial of third degree; Typical distance to new labels, 200 repetitions: 0.13 °C; Typical distance to the exact values: 0.019 °C

Two distances therefore have to be reported: from the network to the solver, and from the solver to the exact solution. The second comes from a refinement study (Section 11). Wen et al. describe it for neural operators, whose labels take over the limits of the mesh and its error [Wen et al. 2026, Appendix A Details on Interpolated Neural Operators]. If the first distance is much smaller than the second, further training only copies the error of the solver more faithfully.

A comparison of speed needs the same care. The training data often come from a grid that is much finer than the network’s accuracy requires. Since the error of a second-order solver falls with $h^2$, a somewhat coarser grid can be several times faster, above all in three dimensions. The lecture **pn6**, section 2, works this out, and it also reports comparisons whose verdict was reversed by a stronger classical method.

### The same errors under other names

| In a solver                         | In a learned solver                                                                                                                | What to check                                                                  |
|:------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------|
| Truncation error (Section 1)        | Differences used in the loss carry the same error. Exact derivatives of a network do not                                           | change the spacing in the loss                                                 |
| Conservation (Section 2)            | A network conserves exactly only if this is built into its output, for example by fluxes, or if the output is corrected afterwards | add up the balance, and remember that it is not the accuracy                   |
| Largest step (Section 4)            | A learned step may be long, if the network sees far enough                                                                         | compare its range with the distance over which heat acts in a step             |
| Factor per step (Section 5)         | Errors are multiplied from step to step                                                                                            | let it run much longer than in training                                        |
| Condition number (Sections 6 and 7) | Training on a residual can be slow in the long waves                                                                               | watch long and short waves separately                                          |
| Stopping rule (Section 6)           | A flat loss curve does not show that training has arrived                                                                          | continue with a better optimiser                                               |
| Precision (Section 9)               | Losses stop falling at a level set by the digits                                                                                   | repeat one run in double precision                                             |
| Invented solutions (Section 11)     | They also test the code of a residual loss                                                                                         | insert an exact solution, the loss must fall with the promised order or vanish |

What a learned solver takes over from classical ones.

Three rows deserve a remark.

**Range.** In 60 s, heat in the steel acts over a distance of about 5.5 cm, five to six cells of the grid with 20 cells. A network that predicts the state after 60 s from the two nearest neighbours alone cannot be accurate in general, no matter how it is trained. This is the condition of Courant, Friedrichs, and Lewy in a new setting. An implicit method avoids it because its linear system connects all points, and a network does so by depth, by attention, or by waves.

> **Calculation.** How far heat acts in 60 s: √(4 × 0.0000125 m²/s × 60 s) = 0.055 m; Cells of 1 cm: 5.5

**Many steps.** A learned step that amplifies a single wave by 1% per step multiplies it by 145 after 500 steps. A small error per step does not exclude this, because it averages over waves and because the training has seen only few steps. **M1**, Section 5, derives how such errors add up.

> **Calculation.** A wave that grows by 1% per step: 1.01⁵⁰⁰ = 145

**Precision.** How many digits are needed depends on the task. For networks that predict the Kuramoto–Sivashinsky equation, a chaotic equation in one space dimension, step by step, Lippe et al. found that training in double instead of single precision brought no gain [Lippe et al. 2023, Figure 9]. The authors of a large model for flows and similar motions of continuous media report, without numbers, a clear loss of accuracy with bfloat16 [McCabe et al. 2025, C.1. Pretraining] and unstable training with half precision [McCabe et al. 2025, C.1. Pretraining]. They therefore trained in single precision. Both are observations on their own models. Networks that are trained on a residual to small errors are a different case, and **pn3**, section 7, recommends double precision when they are trained with optimisers that use curvature.

**To remember.** The test error of a learned solver is its distance to the solver that made the data. Its error against the exact solution can be as large as the sum of this distance and the error of that solver.

### What a solver still does better, and where learning helps

For one rod, a classical solver gives many correct digits in a tiny fraction of a second, and a second grid gives an estimate of its error. A network is of interest if the same equation has to be solved very often, if a part of the equation is unknown, or if a fine grid is too expensive. It can also work inside a solver: as a first guess, as a preconditioner, or as a correction on a coarse grid. In the first two roles the final result is still controlled by the residual of the original system, with the restrictions of Section 6. This is a strong argument for such combinations, and the lecture **fm4** describes them. There is an exception. If a nonlinear equation has several solutions, the first guess decides which of them is found (Section 8), and the residual is small for each of them.

## Summary

An equation has infinitely many unknowns. A program solves a finite system instead, and every step on the way leaves an error that can be estimated. The lecture has followed one rod from the pencil to an error budget.

**From the equation to a grid.** Differences keep the equation at points, volumes keep the balance, and elements keep the weak form. For a smooth solution and second-order formulas, half the cell length leaves a quarter of the error. If transport dominates within a cell, central differences can oscillate, and upwind differences add an artificial diffusion. A smooth result is no proof that the grid is fine enough.

**Time.** An explicit step has a largest length, which for diffusion falls with the square of the cell length, and which is shorter still if several processes act in the same step. An implicit Euler step for heat conduction is stable at any length and still has to be short enough to be accurate. In a stiff problem, a fast process that is no longer visible dictates the explicit step.

**Systems.** Large linear systems are solved in rounds. Neither the change per round nor the residual is the error, and the condition number says how far they can differ. The properties of the matrix decide on the method. A suitable preconditioner reduces the number of rounds, and for equations such as that of the plate multigrid keeps it constant when the grid is refined. Newton’s method turns a nonlinear system into a few linear ones, if the start is good and the derivative is right.

**Digits and derivatives.** A finer grid needs more digits, because it subtracts numbers that are more nearly equal and adds small terms to large ones. Long sums lose digits as well. Automatic differentiation has no step and differentiates the program as it is. Its backward mode serves all parameters of one result together and has to store the calculation.

**Trust.** Invented solutions test the program, and each of them only for the faults that would show in it. Three grids estimate the error of the grid in a real calculation, if they resolve everything that matters. They do not show whether the program solves the right equation. A budget in the unit of the wanted quantity shows whether the grid or the model deserves the next hour of work.

**To remember.** If you remember one line from this lecture, let it be this: change one choice at a time, the grid, the step, the tolerance, the precision, and see how much the quantity you need still moves. This shows the errors of the calculation. It does not show a wrong program or a wrong equation, whose result can stand perfectly still. Invented solutions and measurements test these.

## Open questions

- **How can an error bound be guaranteed at a reasonable price?** For simple equations there are methods that give strict bounds. For flow in realistic vessels one relies on refinement studies, and often not even three grids are affordable.
- **How precise do training data have to be?** Errors of the solver, of the grid, and of the network add up in a way that is rarely examined separately.
- **When does a learned part inside a solver pay?** Preconditioners and corrections on coarse grids are promising, and fair comparisons against a well-chosen classical method are few.
- **Which precision does training on a residual need?** Reports differ, and the answer probably depends on the optimiser and on the order of the derivatives.

## Check yourself

1.  A fan doubles the cooling number of the rod to 18. The rod is calculated with 3 cells by central differences. Write down the two equations for the two inner temperatures and solve them.
2.  A second-order method gives an error of 0.8 °C with 20 cells per side. How many cells per side are needed for 0.05 °C? By which factor does the number of unknowns grow in three dimensions?
3.  Heat spreads in copper with $D = 1.1\times10^{-4}$ m²/s. How long may an explicit step be on a line with cells of 2 mm? What if the cells are 1 mm?
4.  A dissolved substance is carried by blood at 0.1 m/s and diffuses with $D = 10^{-9}$ m²/s. How short would the cells have to be for central differences without oscillation? What does this mean in practice?
5.  An implicit Euler step has the factor $1/(1+z)$. A process falls to 37% of its size in 1 ms, and the step is 10 ms. Is the calculation stable? Does it show the decay correctly?
6.  An iterative solver reports a relative residual of $10^{-6}$. The condition number is $10^{5}$. What can be said about the relative error? Which test would you run?
7.  Solve $u^2 = 2$ with Newton’s method, starting from 1. Give three rounds and their errors.
8.  A program calculates in single precision the difference of two pressures of about 13,000 Pa that differ by 0.01 Pa. How accurate is the result? Numbers near 13,000 are about 0.001 apart in this format.
9.  For $q = a\,b + a$ at $a = 2$, $b = 3$, carry out one backward pass and give both derivatives.
10. The pressure drop in a narrowed artery is calculated on three grids with cells halved each time: 212, 203, and 200.75 Pa. Which order do you observe? What is the remaining error on the finest grid?
11. A colleague tests a solver for $-u'' + 9u = f$ with the invented solution $x(1-x)$ and finds errors of the size of rounding on every grid. Is this good news?
12. A network trained on results of a solver has a test error of 0.5%. The solver itself has an error of 2% on the grid that was used. What can you say about the error of the network against the exact solution?
13. Three linear systems have to be solved on fine grids: (a) one implicit step of heat conduction in a plate, (b) steady transport with diffusion, by upwind differences, (c) slow flow with velocity and pressure. For which of them may you use conjugate gradients? What do you use for the others?

Answers

The answers follow in the order of the questions.

1.  With $h = 1/3$ the equations are $9(2u_1 - 80 - u_2) + 18u_1 = 0$ and $9(2u_2 - u_1) + 18u_2 = 0$. The second gives $u_2 = u_1/4$, and then $u_1 = 21.3$ °C and $u_2 = 5.3$ °C. The exact values are 19.4 and 4.4 °C. [Calculation: Exercise 1: Divide by 9: 4u₁ − 80 − u₂ = 0 and 4u₂ − u₁ = 0; u₁ = 4u₂, so 15u₂ = 80; Exact at one third and two thirds: 19.4 and 4.4 °C]
2.  The error has to fall by a factor of 16, so the cells by a factor of 4, to 80 cells per side. In three dimensions this means 64 times as many unknowns. [Calculation: Exercise 2: 0.8 ÷ 0.05 = 16 = 4²; 4 × 20 = 80 cells per side; 4³ = 64] This assumes a smooth solution and a grid on which the order is reached.
3.  At most $h^2/(2D)$, which is 0.018 s, and a quarter of it, 0.0045 s, for 1 mm. [Calculation: Exercise 3: 0.002² ÷ (2 × 0.00011) = 0.018 s; 0.001² ÷ (2 × 0.00011) = 0.0045 s]
4.  To exclude an oscillation everywhere, shorter than $2D/U$, which is 0.02 µm, far smaller than a blood cell. [Calculation: Exercise 4: 2 × 10⁻⁹ m²/s ÷ 0.1 m/s = 2 × 10⁻⁸ m = 0.02 µm] No grid can do this for a whole vessel, and cells that are fine only near the wall do not reach this length either. One needs methods that add a small diffusion along the flow (Section 3). The oscillation itself appears only where the concentration changes sharply along the flow.
5.  It is stable, because the factor is 1/11, between 0 and 1. It is not accurate. The true factor is practically zero, so the calculated decay is far too slow. [Calculation: Exercise 5: Decay rate 1 per ms, step 10 ms: z = 10; Calculated factor: 1 ÷ 11 = 0.091; True factor: exp(−10) = 0.00005] If only the slow processes matter, this can be acceptable.
6.  It is at most $10^{5}\times10^{-6}$, that is 10%. It can be much smaller. Tighten the tolerance to $10^{-7}$ and see whether the wanted quantity changes. The bound is then 1% for the solution as a whole, so this test is reliable here, unless the wanted quantity is much smaller than the rest of the solution.
7.  The rounds give 1.5, 1.41667, and 1.414216. The errors are 0.086, 0.0025, and 0.0000021. [Calculation: Exercise 7: One round: u − (u² − 2) ÷ (2u) = (u + 2/u) ÷ 2; 1.5, 1.41667, 1.414216; Errors: 0.086, 0.0025, 2.1 × 10⁻⁶]
8.  Each pressure is known only to about 0.0005 Pa. The difference of 0.01 Pa can therefore be wrong by about 0.001 Pa, or 10%. [Calculation: Exercise 8: Distance of the stored numbers between 8,192 and 16,384: 2⁻¹⁰ = 0.00098 Pa; Rounding: at most half of it, 0.0005 Pa, for each pressure; Two pressures: at most 0.001 Pa, divided by 0.01 Pa = 10%]
9.  The value is $6 + 2 = 8$. Backwards, the product has the weight 1, so $b$ receives $a = 2$. The input $a$ is used twice and receives $b + 1 = 4$.
10. The changes are 9 and 2.25, and their ratio is 4, so the observed order is 2. If this is also the order of the method, the remaining error is about a third of 2.25, or 0.75 Pa, and the extrapolated value is 200 Pa. [Calculation: Exercise 10: 212 − 203 = 9, 203 − 200.75 = 2.25, ratio 4 = 2²; 2.25 ÷ 3 = 0.75 Pa; 200.75 − 0.75 = 200 Pa]
11. Only partly. Central differences are exact for a parabola, so there is no truncation error that could fall, and the order cannot be observed. The solution is also zero at both ends, so a fault in the end values remains hidden. The rest of the matrix and the source are tested for this one function. Add solutions of other kinds that are not zero at the ends, such as $e^x$ and $\cos x$.
12. The error lies between 1.5% and 2.5%, if both are measured in the same norm and relative to practically the same size. It is dominated by the solver. To improve the result, better data are needed and not more training.
13. Only for (a), whose matrix is symmetric and positive definite. The matrix of (b) is not symmetric, so GMRES or a related method is needed. The matrix of (c) is symmetric and has eigenvalues of both signs, so MINRES or a splitting into blocks is suitable. On fine grids (b) and (c) usually need a preconditioner, and (a) needs one if the step is long.

## Limits of the evidence

- **The rod and the plate are constructed.** All their temperatures, errors, and numbers of rounds are our own calculations for small, linear or mildly nonlinear equations, most of them with smooth solutions. They show mechanisms. The numbers do not carry over to flow in vessels or to moving tissue.
- **The examples in which a test fails were chosen for this purpose.** The heated strip, the rod with two poor joints, and the error $14h + h^3$ show what is possible, and not how often it happens.
- **The error budget belongs to one quantity.** It holds for the temperature in the middle of this rod. Another body, another quantity, or the comparison of two variants on different grids can reverse the order of its rows.
- **The numbers of rounds belong to one setting.** They hold for a square plate with equal cells, a start from zero, and the error in the root mean square. The time per round is not included, and it depends on the computer.
- **Single precision was emulated.** Each operation was rounded in the order of one particular program. Another order of the operations gives other errors, mostly of similar size.
- **Standard numerical mathematics is stated without a source.** Order, stability regions, bounds for iterations, and the price of elimination stand in every textbook. Statements with a note in the margin come from the sources listed below, some of them lecture notes or preprints.
- **Statements on learned solvers rest on few studies.** The remarks on precision come from single papers, each tested by its own authors on its own models. The table in Section 13 is our summary and not the result of a comparison.
- **The comparison with a thermometer is invented.** It shows how to reason, and not how well such a model agrees with reality.

Table of evidence

Each source that carries a statement in the text is listed here with the kind of evidence behind it.

| Statement                                                                | Source                                      | Kind of evidence                                         | Extent                                                |
|:-------------------------------------------------------------------------|:--------------------------------------------|:---------------------------------------------------------|:------------------------------------------------------|
| Limits for central and upwind differences, convergence of stable schemes | Vuik et al. 2023                            | textbook                                                 | none                                                  |
| Meaning of stiffness, necessary condition for steps                      | Trefethen                                   | textbook draft                                           | none                                                  |
| Splitting, exchange of processes, order at the boundary                  | Blanes et al. 2024                          | review, preprint                                         | none                                                  |
| Price of a round, preconditioning, normal equations                      | Shewchuk 1994                               | tutorial                                                 | none                                                  |
| Smoothing and coarse grids                                               | Borzì                                       | lecture notes                                            | none                                                  |
| Rounding and short formats                                               | Higham and Mary 2022                        | review                                                   | none                                                  |
| Rounding in sums                                                         | Johnson 2019                                | lecture notes                                            | none                                                  |
| Price of automatic differentiation                                       | Baydin et al. 2015, Blondel and Roulet 2024 | survey and book, preprints                               | none                                                  |
| Differences instead of exact derivatives in a loss                       | Zhu et al. 2025                             | own tests, preprint                                      | one model, ten families of equations in one dimension |
| Verification, invented solutions, 21 mistakes                            | Oberkampf and Trucano 2002                  | technical report, quoting Roache and Salari and Knupp    | one study of 21 mistakes                              |
| Safety factors, failing estimates, no errors of the model                | NPARC Alliance, Celik et al.                | tutorial and editorial policy                            | experience                                            |
| Labels inherit the error of the mesh                                     | Wen et al. 2026                             | remark with own test, preprint                           | one equation                                          |
| Double precision without gain for a network that predicts step by step   | Lippe et al. 2023                           | own tests, preprint                                      | one chaotic equation                                  |
| Loss of accuracy with bfloat16, unstable training with half precision    | McCabe et al. 2025                          | remark on own training without numbers, conference paper | one model                                             |

The sources behind the statements with a note in the margin.

## Further reading

- **Differential equations step by step**: the book by Vuik et al. (Vuik et al. 2023), which is free and elementary, and the text by Trefethen, whose fourth chapter treats stability thoroughly (Trefethen, FD and spectral methods ch. 4).
- **Iterative solvers**: Shewchuk’s introduction to conjugate gradients with many pictures (Shewchuk 1994), and Borzì’s notes on multigrid (Borzì, multigrid notes).
- **Precision**: the review by Higham and Mary (Higham and Mary 2022).
- **Derivatives by programs**: the survey by Baydin et al. (Baydin et al. 2015) as a start, and the book by Blondel and Roulet (Blondel and Roulet 2024) for details.
- **Trust in calculations**: the report by Oberkampf and Trucano (Oberkampf and Trucano 2002), and the two-page policy by Celik et al. for the practical procedure (Celik et al., JFE policy statement).
- **In this course**: **M1** treats residual and error, and the adjoint. The lecture **m9** treats the theory of the equations. In the series on cardiovascular modelling, **cm8** applies this lecture to blood flow and the heart, **cm7** to coupled models, and **cm10** to verification and validation. In the series on physics-informed networks, **pn1** and **pn3** treat networks as solvers and their training, **pn6** the fair comparison, and **fm4** learned parts inside solvers.

## References

- Baydin et al. 2015. Automatic differentiation in machine learning: a survey. https://arxiv.org/abs/1502.05767
- Blanes et al. 2024. Splitting Methods for differential equations. https://arxiv.org/abs/2401.01722
- Blondel and Roulet 2024. The Elements of Differentiable Programming. https://arxiv.org/abs/2403.14606
- Borzì, multigrid notes. Introduction to multigrid methods. https://www.mathematik.uni-wuerzburg.de/fileadmin/10040900/2019/mgintro.pdf
- Celik et al., JFE policy statement. Journal of Fluids Engineering Editorial Policy Statement on the Control of Numerical Accuracy. https://qa12.asme.org/wwwasmeorg/media/ResourceFiles/Shop/Journals/JFENumAccuracy.pdf
- Higham and Mary 2022. Mixed Precision Algorithms in Numerical Linear Algebra. https://eprints.maths.manchester.ac.uk/2841/1/paper_eprint.pdf
- Johnson 2019. Notes on the accuracy of naive summation. https://old.ocw.mit.edu/courses/mathematics/18-335j-introduction-to-numerical-methods-spring-2019/week-2/MIT18_335JS19_lec3-1.pdf
- Lippe et al. 2023. PDE-Refiner: Achieving Accurate Long Rollouts with Neural PDE Solvers. https://arxiv.org/abs/2308.05732
- McCabe et al. 2025. Walrus: A Cross-Domain Foundation Model for Continuum Dynamics. https://arxiv.org/abs/2511.15684
- NPARC Alliance (NASA Glenn), grid convergence tutorial. Examining Spatial (Grid) Convergence. https://www.grc.nasa.gov/WWW/wind/valid/tutorial/spatconv.html
- Oberkampf and Trucano 2002. Verification and Validation in Computational Fluid Dynamics (SAND2002-0529). https://digital.library.unt.edu/ark:/67531/metadc734067/m2/1/high_res_d/793406.pdf
- Shewchuk 1994. An Introduction to the Conjugate Gradient Method Without the Agonizing Pain Edition 1 1 4 Jonathan Richard Shewchuk. https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf
- Trefethen, FD and spectral methods ch. 1. Chapter 1. Ordinary Differential Equations. https://people.maths.ox.ac.uk/trefethen/1all.pdf
- Trefethen, FD and spectral methods ch. 4. Chapter 4. Accuracy, Stability, and Convergence. https://people.maths.ox.ac.uk/trefethen/4all.pdf
- Vuik et al. 2023. Numerical Methods for Ordinary Differential Equations. https://pure.tudelft.nl/ws/portalfiles/portal/147632924/57_Book_Manuscript_394_1_10_20230209.pdf
- Wen et al. 2026. Preconditioned Physics-Informed Neural Operator Training. https://arxiv.org/abs/2609.36216
- Zhu et al. 2025a. PI-MFM: Physics-informed multimodal foundation model for solving partial differential equations. https://arxiv.org/abs/2512.23056
