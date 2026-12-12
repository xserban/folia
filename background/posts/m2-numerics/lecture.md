# Numerical analysis for learned solvers

Source: https://xserban.github.io/folia/background/posts/m2-numerics/ · Version 0.3 (2026-12-12) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, §5, ¶3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 33 minutes. The introduction may be added in later versions.*

## Reader’s guide

| Lecture  | Sections   | Pointer                                              |
|----------|------------|------------------------------------------------------|
| pn1      | S1, S2, S5 | the stiff relaxation case stays in pn1               |
| pn2      | S1         |                                                      |
| pn3      | S1, S3-S5  | conditioning (S3), Hutchinson’s trace estimator (S5) |
| pn4      | S2         | operator splitting                                   |
| pn5      | S2         | stiffness (S2)                                       |
| pn6      | S1-S3, S6  | grid convergence index (S6)                          |
| fm1      | S4, S5     | finite-difference step (S4)                          |
| fm2      | S3         |                                                      |
| fm4      | S2, S6     | manufactured solutions (S6)                          |
| t1       | S2         | stiffness and the explicit step limit                |
| t2       | S1, S2     | step limits (S2)                                     |
| t3       | S5         | residuals by automatic differentiation               |
| t4       | S1, S2, S4 | θ-method (S2)                                        |
| t5       | S1, S2, S6 |                                                      |
| t9, t6   | S1         | finite elements and finite volumes                   |
| t8       | S4, S6     | Richardson extrapolation (S6)                        |
| cm2, cm5 | S2         |                                                      |
| cm8      | S1-S3      |                                                      |
| cm9      | S1, S3     |                                                      |
| cm10     | S6         |                                                      |

## S1. Discretisation in space

**In short.** A classical solver replaces a differential equation by algebraic equations for values on a grid or coefficients on a mesh, and for smooth solutions the error then falls like a power of the grid spacing, $C h^p$. A residual loss on collocation points is the same kind of discretisation, with exact derivatives in place of the difference stencil.

Take $-u'' = f$ on $(0, 1)$ with $u(0) = u(1) = 0$, the problem of M1 S2. We write $x$ for M1’s $s$. A uniform grid has $N$ intervals of width $h = 1/N$ and nodes $x_j = jh$, $j = 0, \dots, N$. In several dimensions the grid becomes a mesh of cells or elements, and $h$ is their largest diameter.

### The three-point stencil and its truncation error

The finite difference method replaces each derivative by a difference of neighbouring values (Vuik et al.). For $u \in C^4[x - h, x + h]$, Taylor’s theorem with remainder gives $u(x \pm h) = u \pm h u' + \tfrac{h^2}{2} u'' \pm \tfrac{h^3}{6} u''' + \tfrac{h^4}{24} u''''(\xi_\pm)$ with $\xi_\pm$ between $x$ and $x \pm h$. Adding the two expansions cancels the odd terms (ours):

$$
D_h^2 u(x) := \frac{u(x + h) - 2u(x) + u(x - h)}{h^2}, \qquad \bigl| D_h^2 u(x) - u''(x) \bigr| \le \frac{h^2}{12} \max_{[x - h,\, x + h]} |u''''| .
$$

Vuik et al. derive the same stencil and state its error as $u'' - D_h^2 u = -\tfrac{h^2}{12} u''''(\xi)$ for some $\xi \in (x - h, x + h)$.

Writing the equation at the interior nodes gives $A\mathbf u = \mathbf f$, with $\mathbf u = (u_1, \dots, u_{N-1})$, $f_j = f(x_j)$ and $A = h^{-2}\,\mathrm{tridiag}(-1, 2, -1)$, with $2/h^2$ on the diagonal and $-1/h^2$ beside it (Vuik et al.). Non-zero boundary values move to the right-hand side (Vuik et al.). The truncation error $\rho_j = (A\,u(x_\cdot))_j - f_j$ is the residual of the exact solution, so the error $e_j = u_j - u(x_j)$ solves $A\mathbf e = -\boldsymbol\rho$. Vuik et al. show that a scheme that is consistent ($\rho \to 0$) and stable ($\lVert A^{-1} \rVert_2$ bounded as $h \to 0$) converges with at least the order of $\rho$, in the root-mean-square norm. This uniform error-to-residual constant is M1 S5’s stability in discrete form. S2’s per-step stability differs (ours). In the maximum norm (ours): $A$ is an M-matrix (positive diagonal, non-positive off-diagonal entries, diagonally dominant, strictly in the first and last rows), so $A^{-1}$ has no negative entries, the discrete maximum principle (standard background, not read). $A$ maps the nodal values of $x(1 - x)/2$ to all ones, because the stencil is exact for quadratics. Hence, for $u \in C^4[0, 1]$,

$$
|e_j| \le \sum_k (A^{-1})_{jk} |\rho_k| \le \max_k |\rho_k| \, \frac{x_j(1 - x_j)}{2} \le \frac{h^2}{96} \max_{[0, 1]} |u''''| .
$$

### Order of convergence

For $f = \pi^2 \sin(\pi x)$, so that $u = \sin(\pi x)$ and $\max|u''''| = \pi^4$ (ours):

| $N$ | $\max_j \lvert e_j \rvert$ | ratio | bound $h^2\pi^4/96$ |
|--------:|--------:|------:|--------------:|
|       8 | 1.30e-2 |       |       1.59e-2 |
|      16 | 3.22e-3 |  4.02 |       3.97e-3 |
|      32 | 8.04e-4 |  4.01 |       9.91e-4 |
|      64 | 2.01e-4 |  4.00 |       2.48e-4 |

An error that behaves like $C h^p$ has order of convergence $p$: halving $h$ divides it by $2^p$, and $\log_2$ of the ratio of successive errors estimates $p$, here 2. This holds only in the asymptotic range, where the leading Taylor term dominates, and for smooth solutions. In $n$ space dimensions a grid of spacing $h$ has about $h^{-n}$ unknowns, so the error falls like their number to the power $-p/n$ (ours): for $p = 2$ and $n = 3$, dividing the error by 4 costs 8 times the unknowns.

### Discrete eigenvalues

The sines $\sin(k\pi x)$, $k = 1, \dots, N - 1$, sampled at the interior nodes, are the eigenvectors of $A$. Since $\sin(k\pi(x_j + h)) + \sin(k\pi(x_j - h)) = 2\cos(k\pi h)\sin(k\pi x_j)$ and the sines vanish at $x_0$ and $x_N$, the eigenvalues are (ours)

$$
\lambda_k^h = \frac{2 - 2\cos(k\pi h)}{h^2} = \frac{4}{h^2}\sin^2\!\Bigl(\frac{k\pi h}{2}\Bigr) \le (k\pi)^2 ,
$$

using $\sin y \le y$ for $y \ge 0$. For fixed $k$ they tend to the continuous Dirichlet eigenvalues $(k\pi)^2$ of M1 S3 as $h \to 0$, but the largest stays below $4/h^2$. For $N = 64$, $\lambda_1^h = 9.8676$ against $\pi^2 = 9.8696$, and $\lambda_{63}^h = 16{,}374$ against $(63\pi)^2 = 39{,}172$. The largest eigenvalue sets the explicit time-step limit of S2, and its ratio to the smallest, about $1{,}659$ here, the condition number of S3. On the unit square, with grid values $u_{i,j}$, the five-point matrix applies $A$ along each direction (ours):

$$
(A_2 \mathbf u)_{i,j} = \frac{4u_{i,j} - u_{i-1,j} - u_{i+1,j} - u_{i,j-1} - u_{i,j+1}}{h^2}, \qquad A_2 = A \otimes I + I \otimes A .
$$

Its eigenvalues are $\lambda_k^h + \lambda_l^h$, with the same largest-to-smallest ratio.

### Linear finite elements

The finite element method applies the Galerkin method of M1 S2 to the space $V_h$ of continuous functions that are linear on each interval and zero at both ends. Its basis is the hat functions $\phi_j$, equal to 1 at $x_j$, 0 at the other nodes, $j = 1, \dots, N - 1$. With $u_h = \sum_j u_j \phi_j$, the weak form tested against each $\phi_i$ gives $\sum_j u_j \int_0^1 \phi_i' \phi_j' = \int_0^1 f \phi_i$. Each $\phi_j$ is non-zero only on the two intervals next to $x_j$, where $\phi_j' = \pm 1/h$, so the stiffness matrix is tridiagonal and equals $hA$ (ours). If the load $\int f\phi_i$ is approximated by $h f(x_i)$, the trapezoidal rule at the nodes, the finite element equations are $h$ times the difference equations. With exact load integrals, $u_h$ is the best approximation in $\lVert v' \rVert$ (M1 S2), so for $u'' \in L^2$ its error $\lVert (u - u_h)' \rVert$ is at most the interpolant’s, of order 1. Duality gives order 2 in $\lVert u - u_h \rVert$, and in one dimension the nodal values are exact (standard background, not read). On the example above, $N = 32$ and 64 give observed orders 1.00 and 2.00 (ours).

### Finite volumes and conservation

For $-(Ku')' = f$ with $K > 0$ (as M1), the finite volume method starts from the exact balance over a cell $I_j = (x_{j-1}, x_j)$, $[-Ku']_{x_{j-1}}^{x_j} = \int_{I_j} f$: the flux $-Ku'$ out through the faces equals the source inside. A cell-centred scheme keeps one unknown per cell, the average $\bar u_j$, and approximates the flux through an interior face $x_j$ by $-K(x_j)(\bar u_{j+1} - \bar u_j)/h$, the same for both neighbouring cells. Summing the cell balances, every interior face flux appears once with each sign and cancels, so the discrete balance over any union of cells involves only the fluxes on its outer faces, whatever the accuracy of the flux formula (ours). Expanding $-(Ku')' = -Ku'' - K'u'$ and differencing each term centrally keeps the order but in general loses this cancellation: in $h$ times these equations, a value inside a union of cells enters its sum with weight $\tfrac{h^3}{12}K'''' + O(h^5)$, which vanishes when $K$ is a polynomial of degree at most three (ours).

### Quadrature

Quadrature replaces an integral by a weighted sum of function values. The composite midpoint and trapezoidal rules on intervals of width $h$ have error of order $h^2$ for $f \in C^2$ (Vuik et al.). A Gauss rule with $q$ nodes is exact for polynomials of degree up to $2q - 1$, and with one node it is the midpoint rule (Vuik et al.). Applied on each interval, its remainder gives order $h^{2q}$ for $f \in C^{2q}$ (ours, from Vuik et al.’s remainder). M1 S1 read the residual loss as a Monte Carlo estimate, whose root-mean-square error with $N$ random points falls like $N^{-1/2}$ in any dimension, for finite variance. With $N = 16$ evaluations of $\exp(x)$ on $(0, 1)$ the midpoint error is 2.8e-4, two-point Gauss on 8 intervals gives 9.7e-8, and the root-mean-square Monte Carlo error is 0.123 (ours). A tensor-product rule with $N$ points in $n$ dimensions has only $N^{1/n}$ points per direction, so for $f \in C^2$ the midpoint error falls like $N^{-2/n}$, a slower rate than Monte Carlo’s for $n > 4$ (ours). Spectral methods use global interpolants instead of local ones (Trefethen).

### Upwind and central differences

For $-\varepsilon u'' + \vartheta u' = 0$ on $(0, 1)$ with $u(0) = 0$, $u(1) = 1$, diffusion $\varepsilon > 0$ and speed $\vartheta > 0$, the solution increases monotonically, with a boundary layer of width about $\varepsilon/\vartheta$ at $x = 1$. The cell Péclet number $\mathrm{Pe}_h = \vartheta h/(2\varepsilon)$ compares transport with diffusion across one cell. The 2 puts the threshold at 1. Central differences for $u'$ oscillate when $\mathrm{Pe}_h > 1$ (Vuik et al.): the entry $(\mathrm{Pe}_h - 1)\varepsilon/h^2$ above the diagonal turns positive, so the matrix is no longer an M-matrix (ours). First-order upwind differences stay monotone for every $h$, at order 1 (Vuik et al.). Upwinding is central differencing with $\varepsilon + \vartheta h/2$ in place of $\varepsilon$ (ours):

$$
\vartheta\,\frac{u_j - u_{j-1}}{h} = \vartheta\,\frac{u_{j+1} - u_{j-1}}{2h} - \frac{\vartheta h}{2}\, \frac{u_{j+1} - 2u_j + u_{j-1}}{h^2} .
$$

The added $\vartheta h/2$ is numerical diffusion, which smears the layer over a width of order $\varepsilon/\vartheta + h/2$ (ours). For $\vartheta = 1$, $\varepsilon = 0.01$ and $N = 10$ ($\mathrm{Pe}_h = 5$), the central solution reaches $-0.696$ with a local extremum at every interior node, and upwind is monotone. With no node inside the layer, its nodal error, 9.1e-2, says little. For $N = 100$ ($\mathrm{Pe}_h = 0.5$) the numerical diffusion is $\varepsilon/2$, and the maximum errors are 3.5e-2 (central) and 1.3e-1 (upwind) (ours).

### What residual-based learning takes from this

A PINN evaluates the strong-form residual at collocation points, as the difference method does at its nodes, but differentiates the network exactly up to rounding (S5), so no stencil or truncation error enters. What stays discrete is the loss, a quadrature of the squared residual (above and M1 S1). The truncation error is the residual of the exact solution, and only the stability step $\mathbf e = -A^{-1}\boldsymbol\rho$ turns it into an error bound, as M1 S5 does for network residuals. A Ritz or weak-form loss (M1 S2) is the Galerkin counterpart. A loss on cell-integrated residuals is the finite volume counterpart: for a smooth network, cell residuals written as face fluxes minus the cell source telescope, so their sum is the global balance, which a squared loss enforces only as it goes to zero (ours).

**References for this section.**

- C. Vuik, F. J. Vermolen, M. B. van Gijzen, and M. J. Vuik, *Numerical Methods for Ordinary Differential Equations*, TU Delft OPEN Publishing, 2023, doi:10.5074/t.2023.001 (CC BY 4.0). Text read for the second-difference formula and its truncation error, the difference scheme for a two-point boundary value problem with its matrix and with non-zero boundary values, consistency, stability and convergence, the eigenvalues of the difference matrix, composite quadrature rules, Gauss quadrature, and central against upwind differences for convection-diffusion. Text read for the formulas.
- L. N. Trefethen, “Finite Difference Approximations”, chapter 3 of lecture notes dated 1994 (people.maths.ox.ac.uk/trefethen/3all.pdf). Text read for difference operators as derivatives of interpolants and spectral methods as global interpolation. Text read for the wording.
- Standard background, not read for this lecture: the mesh size, the M-matrix property and the non-negative inverse of the difference matrix (discrete maximum principle), the orders of the linear finite element with the duality argument and nodal exactness, and the dimension-free Monte Carlo rate for an integrand of finite variance. The definitions of the linear finite element space and the cell-centred finite volume scheme are ours.
- Ours: the bound form of the truncation error and the maximum-norm error bound, the convergence table, the cost in $n$ dimensions, the derivation of the discrete eigenvalues and the bound by $(k\pi)^2$, the five-point matrix and its eigenvalues, the stiffness matrix $hA$ and the observed finite element orders, the telescoping of finite volume fluxes and the leak of the expanded form, the composite Gauss order and the quadrature comparison, the off-diagonal sign at $\mathrm{Pe}_h > 1$, the upwind identity, the numerical diffusion and the convection-diffusion numbers; all checked by script.

## S2. Time stepping and stiffness

**In short.** A time-stepping scheme multiplies each mode of a linear problem by an amplification factor per step. An explicit scheme keeps it at most one in size only below a step limit set by the fastest mode, with explicit Euler $h^2/(2\varepsilon)$ for diffusion and $h/\lvert\vartheta\rvert$ for first-order upwind advection. If the modes evolve on widely different time scales the problem is stiff: explicit steps must be far smaller than accuracy asks for, while an A-stable implicit scheme, such as implicit Euler or Crank–Nicolson, is stable at any step at the cost of a linear solve per step.

Time is $\tau$ as in M1, the space coordinate $x$, the time step $\Delta\tau$, and the grid spacing $h = 1/N$ (S1).

### The test equation and the amplification factor

Discretised in space (S1), a linear PDE becomes a system $\mathbf u' = B\mathbf u$ of ordinary differential equations for the grid values, the method of lines. If $B = V\Lambda V^{-1}$ is diagonalisable, the coordinates $V^{-1}\mathbf u$ in its eigenvector basis evolve independently, each by the test equation $y' = \lambda y$ with an eigenvalue $\lambda$ of $B$ (Trefethen, text read). A scheme is explicit if it computes $y_{n+1}$ from known values, implicit if each step solves an equation for $y_{n+1}$ (Vuik et al., text read). A one-step scheme then gives $y_{n+1} = Q(z)\,y_n$ with $z = \lambda\Delta\tau$. Vuik et al. call $Q$ the amplification factor: it multiplies an error at every step, and the scheme is stable if $\lvert Q(z) \rvert \le 1$ (text read). For explicit Euler $y_{n+1} = y_n + \Delta\tau f(y_n)$, implicit Euler $y_{n+1} = y_n + \Delta\tau f(y_{n+1})$, Crank–Nicolson (the trapezoidal method), and the classical Runge–Kutta method RK4, $f(y) = \lambda y$ gives (ours; as Vuik et al., text read) $$
\begin{gathered}
Q_{\mathrm{EE}} = 1 + z, \qquad Q_{\mathrm{IE}} = \frac{1}{1 - z}, \qquad Q_{\mathrm{CN}} = \frac{1 + z/2}{1 - z/2}, \qquad Q_{\mathrm{RK4}} = 1 + z + \frac{z^2}{2} + \frac{z^3}{6} + \frac{z^4}{24} , \\
y_{n+1} = y_n + \Delta\tau\,\bigl[(1 - \theta)f(y_n) + \theta f(y_{n+1})\bigr] , \qquad Q_\theta = \frac{1 + (1 - \theta)z}{1 - \theta z} .
\end{gathered}
$$ Each of the four factors differs from the exact factor $\exp(z)$ by a term in $z^{p+1}$: one step errs by order $\Delta\tau^{p+1}$, and the error at a fixed time is of the global order $p = 1, 1, 2, 4$ (Vuik et al., text read). The θ-method of the second line gives explicit Euler, Crank–Nicolson, and implicit Euler for $\theta = 0, 1/2, 1$ (Trefethen, text read; $Q_\theta$ ours). Vuik et al.’s amplification matrix $Q(\Delta\tau B)$, with $I$ for $1$ and inverses for division, such as $(I - \Delta\tau B)^{-1}$, has the eigenvalues $Q(\lambda\Delta\tau)$ (text read).

On the negative real axis explicit Euler is stable for $-2 \le z \le 0$, so $\Delta\tau \le 2/\lvert\lambda\rvert$ (Vuik et al., text read). RK4 is stable for $-2.785 \le z \le 0$, up to the real root $-2.7853$ of $1 + z/2 + z^2/6 + z^3/24$ (ours; Vuik et al. round it to $-2.8$, just outside). At $z = -3$ the four factors are $-2$, $0.25$, $-0.2$, and $1.375$ (ours). Explicit Euler doubles an error per step, $1{,}024$-fold after ten steps, and RK4 amplifies it.

### A-stability and stiffness

A scheme is A-stable if its stability region, the set of $z$ where errors stay bounded, contains the left half-plane $\operatorname{Re} z < 0$ (Trefethen, text read). Implicit Euler and Crank–Nicolson are A-stable, as $\lvert 1 - z \rvert \ge 1$ and $\lvert 1 + z/2 \rvert \le \lvert 1 - z/2 \rvert$ for $\operatorname{Re} z \le 0$, and the θ-method exactly for $\theta \ge 1/2$ (ours; Trefethen states the first two from a figure, text read). Being implicit is not enough: an A-stable linear multistep formula has order at most $2$, and neither the higher-order Adams formulas nor the backward differentiation formulas of orders $3$ to $6$ are A-stable (Trefethen, text read). An explicit Runge–Kutta method with $s$ stages has a polynomial $Q$ of degree at most $s$ beginning $1 + z$, unbounded as $z \to -\infty$, so it is not A-stable (ours). For fast modes, $z \to -\infty$, $Q_{\mathrm{IE}} \to 0$ but $Q_{\mathrm{CN}} \to -1$: Crank–Nicolson barely damps them and flips their sign at every step (ours; Vuik et al., text read).

Stiffness has no single-number definition. Trefethen’s symptoms are widely varying time scales and a step limited by stability rather than accuracy (text read). Vuik et al. call a linear system stiff if some eigenvalues have strongly negative real parts and others nearly zero, or a particular solution varies much more slowly than the homogeneous one (text read). A large ratio of the largest to the smallest $\lvert\lambda\rvert$ signals stiffness in both texts (text read) but ignores the time window that matters (ours). In Vuik et al.’s example with eigenvalues $-1$ and $-10^4$, explicit Euler is held to $\Delta\tau \le 2 \times 10^{-4}$ over the whole run (text read): $25{,}000$ steps to $\tau = 5$, though the fast component is below $10^{-4}$ of its initial size from $\tau = 10^{-3}$ on, after which accuracy would allow far longer steps (ours). Implicit Euler at $\Delta\tau = 0.1$ is stable, with a relative error below $5\%$ in the slow component at $\tau = 1$ (ours), at the cost of a linear system with matrix $I - \Delta\tau B$ per step (S3).

### Step limits for diffusion and advection

Take the heat equation $u_\tau = \varepsilon u_{xx}$ on $(0, 1)$ with $\varepsilon > 0$, zero end values, and S1’s three-point stencil. Then $B = -\varepsilon A$, with S1’s matrix $A = h^{-2}\,\mathrm{tridiag}(-1, 2, -1)$, is symmetric with eigenvalues $-(4\varepsilon/h^2)\sin^2(k\pi h/2)$ for $k = 1, \dots, N - 1$ (S1), all real and negative, so explicit Euler is stable if and only if $\Delta\tau \le 2/\lvert\lambda\rvert_{\max}$. Since $\sin^2 < 1$, the condition (ours) $$
\Delta\tau \le \frac{h^2}{2\varepsilon}
$$ suffices for every $h$ and approaches the exact limit as $h \to 0$. For $\varepsilon = 1$ and $h = 1/50$ the exact limit is $2.00197\ldots \times 10^{-4}$ against $h^2/2 = 2.0 \times 10^{-4}$ (ours), Vuik et al.’s limit for $\varepsilon = 1$ (text read). Here $\lvert\lambda\rvert_{\max}/\lvert\lambda\rvert_{\min} = \cot^2(\pi h/2)$, about $1.0 \times 10^3$ at $h = 1/50$, S3’s condition number $\kappa(A)$, while the implicit Euler matrix $I + \varepsilon\Delta\tau A$ has the smaller $\kappa = (1 + \varepsilon\Delta\tau\lambda_{\max}(A))/(1 + \varepsilon\Delta\tau\lambda_{\min}(A))$ (ours).

Take the transport equation $u_\tau + \vartheta u_x = 0$ with $\vartheta \ne 0$ on a periodic grid, first-order upwind differences (S1), and explicit Euler. $B$ is then circulant, with the orthogonal Fourier eigenvectors $(\exp(\mathrm i j\varphi))_j$, $\varphi = 2\pi k/N$, hence normal, and its eigenvalues $-(\lvert\vartheta\rvert/h)(1 - \exp(-\mathrm i\varphi))$ lie on the circle with centre $-\lvert\vartheta\rvert/h$ and radius $\lvert\vartheta\rvert/h$. With the Courant number $\mathrm{Co} = \lvert\vartheta\rvert\Delta\tau/h$, the factors $1 + z$ lie on the circle with centre $1 - \mathrm{Co}$ and radius $\mathrm{Co}$. This circle lies in the unit disc if and only if $\mathrm{Co} \le 1$ (ours), that is, $$
\Delta\tau \le \frac{h}{\lvert\vartheta\rvert} .
$$ A scheme that reads only the upwind neighbour cannot follow a move of $\lvert\vartheta\rvert\Delta\tau$ longer than $h$ per step, the CFL condition. Trefethen states that it is necessary, not sufficient, for stability of a consistent scheme (the numerical domain of dependence must contain the exact one, along a characteristic of M1 S7) and lists upwind as unstable for $\mathrm{Co} > 1$ (text read).

Stable has a second meaning for a PDE, under refinement with $h$ tied to $\Delta\tau$ (Trefethen, text read): $$
\lVert Q(\Delta\tau B)^n \rVert_2 \le C \quad \text{for } 0 \le n\Delta\tau \le T, \text{ with } C \text{ independent of } \Delta\tau .
$$ By the Lax equivalence theorem a consistent linear scheme converges if and only if it is stable in this sense (Trefethen, stated without proof; Vuik et al. prove one direction for the test equation; text read). Central differences give imaginary eigenvalues and $\lvert Q \rvert > 1$ at every step: explicit Euler is unstable at any fixed $\Delta\tau/h$, yet stable in the second sense for $\Delta\tau = h^2$ (Trefethen, text read, and ours). For a normal step matrix the eigenvalues decide, $\lVert Q(\Delta\tau B)^n \rVert_2 = \max_\lambda \lvert Q(\lambda\Delta\tau) \rvert^n$, and for a diagonalisable one only up to a factor $\kappa(V)$ (ours). Trefethen warns of instability for far-from-normal matrices even with the spectrum in the stability region (text read).

With an inflow boundary instead, the upwind step matrix is similar to a single Jordan block with the eigenvalue $1 - \mathrm{Co}$. The eigenvalue suggests the limit $\mathrm{Co} \le 2$, but at $\mathrm{Co} = 1.5$ the largest $\lVert Q(\Delta\tau B)^n \rVert_2$ grows from $3.6 \times 10^{10}$ on $25$ cells to $1.1 \times 10^{46}$ on $100$ before decaying: unstable, although every eigenvalue is $-0.5$ (ours). A spectral radius below one bounds the long run, not the transient, the discrete counterpart of M1 S6’s non-normal example (standard background, not read for this lecture). For $\mathrm{Co} \le 1$, non-negative entries with row sums at most one give $\lVert Q(\Delta\tau B)^n \rVert_\infty \le 1$ on every grid (ours).

### Operator splitting

Operator splitting advances the parts of $B = B_1 + B_2$ in turn, for example diffusion by an implicit scheme and a reaction exactly. For constant matrices Blanes, Casas, and Murua write the Lie–Trotter step $\exp(\Delta\tau B_2)\exp(\Delta\tau B_1)$ and the Strang step $\exp(\Delta\tau B_1/2)\exp(\Delta\tau B_2)\exp(\Delta\tau B_1/2)$, with matrix exponentials. The exact step minus the Lie–Trotter step is $(\Delta\tau^2/2)[B_1, B_2]$ plus terms of order $\Delta\tau^3$, with the commutator $[B_1, B_2] = B_1B_2 - B_2B_1$. The method is of first order, and exact when the parts commute. The symmetric Strang step has a one-step error of order $\Delta\tau^3$ and is of second order (text read). For the heat example above plus the reaction $-5x\,u$ and an implicit Euler diffusion substep, Strang’s error ratios per halving of $\Delta\tau$ fall from $3.68$ to $2.11$ over $10$ to $320$ steps, towards first order, against $3.96$ with exact substeps (ours). With Dirichlet or Neumann conditions, which the subproblems of a reaction–diffusion problem need not satisfy, Strang splitting loses one order in the maximum norm (Blanes, Casas, and Murua, text read).

### Rollouts of a learned step map

A learned model of $\mathbf u_{n+1}$ from $\mathbf u_n$ is a one-step scheme, applied repeatedly in a rollout. If its states obey $\tilde{\mathbf u}_{n+1} = Q(\Delta\tau B)\tilde{\mathbf u}_n + \boldsymbol\rho_n$, with a defect $\boldsymbol\rho_n$ per step, and a linear scheme’s obey $\mathbf u_{n+1} = Q(\Delta\tau B)\mathbf u_n$, the error $\mathbf e_n = \tilde{\mathbf u}_n - \mathbf u_n$ against the scheme obeys $\mathbf e_{n+1} = Q(\Delta\tau B)\mathbf e_n + \boldsymbol\rho_n$. The error against the PDE adds the scheme’s own. M1 S6 bounds such errors by a discrete Duhamel sum, in which $\lVert Q(\Delta\tau B)^j \rVert_2$ takes the place of the growth bound $M\exp(\omega j\Delta\tau)$. If $Q(\Delta\tau B)$ is normal with all eigenvalues in the closed unit disc, as for Crank–Nicolson on the heat matrix above, then $\lVert Q(\Delta\tau B)^j \rVert_2 \le 1$ and $$
\lVert \mathbf e_n \rVert_2 \le \lVert \mathbf e_0 \rVert_2 + \sum_{j=0}^{n-1} \lVert \boldsymbol\rho_j \rVert_2 ,
$$ so defects add up but are not amplified (ours). For a nonlinear map the Jacobian of the map takes this role only by analogy (ours; Trefethen’s rule of thumb, with the Jacobian of $f$, is likewise not a theorem, text read), and the error is carried by a product of Jacobians, which can grow although each factor has its eigenvalues inside the unit disc (ours).

**References for this section.**

- C. Vuik, F. J. Vermolen, M. B. van Gijzen, and M. J. Vuik, *Numerical Methods for Ordinary Differential Equations*, TU Delft OPEN Publishing, 2023, doi:10.5074/t.2023.001 (CC BY 4.0). Text read for the method of lines, the amplification factors of explicit and implicit Euler, the trapezoidal method and RK4, the amplification matrix, the stability conditions on the real axis, the global orders, Lax’s equivalence theorem for the test equation, stiffness, superstability, and the explicit step limit of the heat equation. Text read for the formulas.
- L. N. Trefethen, chapters 1 (Ordinary differential equations) and 4 (Accuracy, stability, and convergence) of an unpublished textbook on finite difference and spectral methods, 1994, from people.maths.ox.ac.uk/trefethen. Text read for the reduction to scalar test equations and its failure for far-from-normal matrices, the θ-method, A-stability, the second Dahlquist barrier and the stability of Adams and backward differentiation formulas, the symptoms of stiffness and the rule of thumb, stability under refinement and the Lax equivalence theorem, the CFL condition, and the Euler, central and upwind stability limits. Text read for the formulas and some letters.
- S. Blanes, F. Casas, and A. Murua, *Splitting methods for differential equations*, arXiv:2401.01722 (version 3). Text read for the Lie–Trotter and Strang schemes, their one-step errors and orders, and the order reduction caused by boundary conditions.
- Standard background, not read for this lecture: decay without a transient bound for a spectral radius below one.
- Ours: the amplification factors by substitution, the θ-method factor and its A-stability, the RK4 end point to four decimals, the $z = -3$ factors, A-stability of implicit Euler and Crank–Nicolson from their factors, the polynomial factor of explicit Runge–Kutta schemes, the limits of the factors as $z \to -\infty$, the step counts of the stiff example, the diffusion limit $h^2/(2\varepsilon)$ with its exact value, the stiffness ratio and the condition number of the implicit Euler matrix, the advection limit $h/\lvert\vartheta\rvert$ for periodic upwind, central differences at $\Delta\tau = h^2$, the eigenvector bound for diagonalisable step matrices, the inflow counterexample and its maximum-norm bound, the splitting errors with exact and implicit substeps, the rollout bound for a normal step matrix, and the product of Jacobians; all checked by script.

## S3. Linear systems

**In short.** How fast a linear system can be solved, and how large the error behind a small residual can be, both depend on the condition number $\kappa(A)$. For the discrete Laplacian $\kappa(A)$ grows like $h^{-2}$, and gradient descent on a residual loss sees its square. Preconditioning reduces the growth of the work, and multigrid keeps it proportional to the number of unknowns.

A stationary problem (S1) or an implicit time step (S2) ends in a linear system, one unknown per grid node. Our model is S1’s three-point matrix for $-u'' = f$ on $(0, 1)$ with zero boundary values, $A = h^{-2}\,\mathrm{tridiag}(-1, 2, -1)$ with $h = 1/N$ and $N - 1$ rows, in $A\mathbf u = \mathbf b$ ($\mathbf b$ is S1’s $\mathbf f$).

### Three kinds of matrix

Diffusion gives a symmetric positive definite (SPD) matrix: $A = A^{\top}$ and $\mathbf v^{\top}A\mathbf v > 0$ for every $\mathbf v \ne 0$. The three-point matrix is one. Advection adds a first derivative, and its central difference makes $A$ non-symmetric (S1). Incompressible flow and fluid–structure coupling give a saddle-point system

$$
\begin{pmatrix} A & B^{\top} \\ B & 0 \end{pmatrix}
\begin{pmatrix} \mathbf u \\ \mathbf p \end{pmatrix}
=
\begin{pmatrix} \mathbf b \\ \mathbf 0 \end{pmatrix},
$$

in which $B\mathbf u = \mathbf 0$ is the discrete constraint (zero divergence; this $B$ is not S2’s) and the pressure $\mathbf p$ is its Lagrange multiplier. If $A$ is SPD and $B$ has full row rank, the block matrix is invertible but indefinite, with one negative eigenvalue per row of $B$, and eliminating $\mathbf u$ leaves $BA^{-1}B^{\top}\mathbf p = BA^{-1}\mathbf b$, whose matrix, minus the Schur complement of $A$, is SPD (standard background, not read for this lecture; checked on examples by script). Bounds on $\mathbf p$ uniform in $h$ need a discrete inf-sup condition on $B$, in the $H^1$ and $L^2$ norms rather than Euclidean ones, with an $h$-independent constant (standard background, not read for this lecture). M1 S5 has the condition for a single form.

### The condition number

For an invertible $A$ the condition number is $\kappa(A) = \lVert A\rVert_2\,\lVert A^{-1}\rVert_2$ in the Euclidean norm $\lVert\cdot\rVert_2$, the ratio of the extreme singular values (standard background, not read for this lecture). For a symmetric matrix it is $|\lambda|_{\max}(A)/|\lambda|_{\min}(A)$, with eigenvalues in modulus (Vuik et al., text read). Let $\tilde{\mathbf u}$ approximate $\mathbf u$, with residual $\mathbf r = A\tilde{\mathbf u} - \mathbf b$ and error $\mathbf e = \tilde{\mathbf u} - \mathbf u$, M1’s signs. Since $\mathbf e = A^{-1}\mathbf r$ and $\lVert\mathbf b\rVert_2 \le \lVert A\rVert_2\,\lVert\mathbf u\rVert_2$, for $\mathbf b \ne \mathbf 0$

$$
\frac{\lVert\mathbf e\rVert_2}{\lVert\mathbf u\rVert_2} \le \kappa(A)\,\frac{\lVert\mathbf r\rVert_2}{\lVert\mathbf b\rVert_2}
$$

(Vuik et al. derive it for a perturbed right-hand side, text read). Equality holds when $\mathbf b$ lies along the top left singular vector of $A$ and $\mathbf r$ along the bottom one (ours). So up to $\log_{10}\kappa(A)$ significant digits can be lost between residual and error (ours).

The three-point matrix has eigenvalues $4h^{-2}\sin^2(k\pi h/2)$, $k = 1, \dots, N - 1$ (S1). The smallest is at $k = 1$, and the largest, at $k = N - 1$, is $4h^{-2}\cos^2(\pi h/2)$. Hence (ours)

$$
\kappa(A) = \cot^2\frac{\pi h}{2}, \qquad \frac{4}{(\pi h)^2} - \frac{2}{3} < \kappa(A) < \frac{4}{(\pi h)^2},
$$

the upper bound because $\tan y > y$ on $(0, \pi/2)$, the lower one from the series $1/\sin^2 y = \sum_k (y - k\pi)^{-2}$ (ours). So $\kappa(A)$ grows like $h^{-2}$: it is 103.1, 1,659.4 and 26,560.1 at $h = 1/16$, $1/64$ and $1/256$, and $4/(\pi h)^2 = 1{,}660.0$ at $h = 1/64$. The linear finite-element matrix, $h$ times this one (S1), has the same $\kappa$, and so does S1’s five-point matrix on the unit square, whose eigenvalues are sums of two of these (ours). An implicit Euler step for the heat equation $u_\tau = \varepsilon u_{xx}$ (S2) solves with $I + \varepsilon\Delta\tau A$, whose condition number is below $1 + 4\varepsilon\Delta\tau/h^2$ (ours).

At $h = 1/64$ up to 3.22 digits are lost. A format with unit roundoff $\mathsf u$ (S4) carries about $-\log_{10}\mathsf u$ digits:

| Format           | bfloat16 | fp16 | fp32 | fp64 |
|------------------|----------|------|------|------|
| Digits, $-\log_{10}\mathsf u$ | 2.4      | 3.3  | 7.2  | 16.0 |

So fp32 keeps about four digits there, and bfloat16 none (ours).

### Residual losses and the normal equations

Minimising the loss $\mathcal L(\mathbf v) = \lVert A\mathbf v - \mathbf b\rVert_2^2$ over the nodal values $\mathbf v$, a discrete residual loss, means solving the normal equations $A^{\top}A\mathbf v = A^{\top}\mathbf b$, and the Hessian of $\mathcal L$ is $2A^{\top}A$ (ours). The eigenvalues of $A^{\top}A$ are the squared singular values of $A$, so for every invertible $A$ (ours)

$$
\kappa(A^{\top}A) = \kappa(A)^2 ,
$$

which Shewchuk states for conjugate gradients on the normal equations (text read). For the three-point matrix $\kappa(A^{\top}A)$ is just below $16/(\pi h)^4$, of order $h^{-4}$, and equals $2.754 \times 10^6$ at $h = 1/64$. The loss itself is $\lVert\mathbf r\rVert_2^2$, so a small loss bounds the error through $\kappa(A)$, with up to 3.22 digits lost. The square enters between the gradient $2A^{\top}\mathbf r$, the residual of the normal equations, and the error, with up to 6.44 digits lost, and in a solve with $A^{\top}A$ formed explicitly, which in fp32 can leave less than one digit (ours). pn3 adds the network’s part to this discrete core.

### Iterative solvers

Each iteration of the iterative methods below costs one matrix–vector product, with work proportional to the nonzero entries, and a few vector operations (Shewchuk, text read). For SPD $A$, solving $A\mathbf u = \mathbf b$ is the same as minimising $\tfrac12\mathbf v^{\top}A\mathbf v - \mathbf b^{\top}\mathbf v$ (Shewchuk, text read), which exceeds its minimum by $\tfrac12\lVert\mathbf v - \mathbf u\rVert_A^2$ in the energy norm $\lVert\mathbf e\rVert_A = (\mathbf e^{\top}A\mathbf e)^{1/2}$ (ours). Steepest descent (gradient descent with an exact line search) and the conjugate gradient method (CG) both minimise it. CG is a Krylov method: its $i$-th iterate from a zero start lies in the span of $\mathbf b, A\mathbf b, \dots, A^{i-1}\mathbf b$ (Shewchuk, text read). Shewchuk proves, for SPD $A$ and with $\kappa = \kappa(A)$,

$$
\lVert\mathbf e_i\rVert_A \le \Bigl(\frac{\kappa - 1}{\kappa + 1}\Bigr)^{i}\lVert\mathbf e_0\rVert_A \ \ \text{(steepest descent)},
\qquad
\lVert\mathbf e_i\rVert_A \le 2\Bigl(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\Bigr)^{i}\lVert\mathbf e_0\rVert_A \ \ \text{(CG)}
$$

after $i$ iterations, so that reducing the error by a factor $\varepsilon_{\text{tol}}$ takes at most $\lceil\tfrac12\kappa\ln(1/\varepsilon_{\text{tol}})\rceil$ and $\lceil\tfrac12\sqrt\kappa\ln(2/\varepsilon_{\text{tol}})\rceil$ iterations (text read). On S1’s five-point problem with $h = 1/64$ (3,969 unknowns), a random solution and $\varepsilon_{\text{tol}} = 10^{-6}$, the bounds are 11,463 and 296 iterations, and the counts we measured from a zero start are 5,556 and 146 (ours). Since $\kappa \sim h^{-2}$, of order $n_h^{2/n}$ for $n_h$ unknowns in $n$ dimensions, the bounds grow like $h^{-2}$ and $h^{-1}$, and CG’s total work like $n_h^{1 + 1/n}$ (Shewchuk, text read). Gradient descent on the residual loss faces $\kappa(A)^2$ instead (ours).

CG needs an SPD matrix (Shewchuk, text read). On S1’s central advection–diffusion matrix ($\varepsilon = 1/40$, $h = 1/64$) our run diverged, with relative error 54 after 630 iterations (ours). Symmetric indefinite (saddle-point) systems use MINRES, and non-symmetric ones GMRES, two other Krylov methods (standard background, not read for this lecture).

### Preconditioning

A preconditioner is a matrix $P \approx A^{-1}$ that is cheap to apply. One solves $PA\mathbf u = P\mathbf b$ (Shewchuk, text read, who writes $M^{-1}$ for $P$). Preconditioned CG needs an SPD $P$ and is CG on $P^{1/2}AP^{1/2}$, which has the eigenvalues of $PA$ (Shewchuk, text read). So its bound has their ratio $\lambda_{\max}(PA)/\lambda_{\min}(PA) = \kappa(P^{1/2}AP^{1/2})$ in place of $\kappa(A)$, not the Euclidean $\kappa(PA)$, as $PA$ need not be symmetric (ours). Shewchuk’s simplest example is diagonal (Jacobi) scaling, $P = D^{-1}$ with $D$ the diagonal of $A$. On the constant-diagonal three-point matrix it changes nothing. For $-(Ku')' = f$ with $K = 1$ on $(0, \tfrac12)$ and $K = 1{,}000$ on $(\tfrac12, 1)$ at $h = 1/64$, it lowers the ratio from $\kappa(A) = 415{,}205.5$ to 1,659.4, the constant-coefficient value, while $\kappa(D^{-1}A) = 2{,}169.4$. It removes the factor due to the jump, not the growth like $h^{-2}$ (ours). Only a preconditioner whose ratio stays bounded as $h \to 0$, such as a multigrid cycle, makes CG’s work proportional to the unknowns (standard background, not read for this lecture).

### Multigrid

Jacobi’s method iterates $\mathbf u_{i+1} = \mathbf u_i - \omega D^{-1}(A\mathbf u_i - \mathbf b)$, Jacobi scaling used as a step (a sweep), damped for $\omega < 1$ (Borzì, text read). Its error is multiplied by the iteration matrix $I - \omega D^{-1}A$, whose spectral radius $\rho$, the largest eigenvalue modulus, is the asymptotic factor per sweep (standard background, not read for this lecture). On the model problem its eigenvectors are S1’s sampled sines, with eigenvalues $1 - \omega(1 - \cos k\pi h)$, so plain Jacobi converges slowly, with $\rho = \cos(\pi h) = 1 - \pi^2h^2/2 + O(h^4)$ (Borzì, text read, who prints $\pi$ for $\pi^2$; the value is ours). With $\omega = 2/3$, however, every component in the upper half of the spectrum shrinks by at least a factor 3 per sweep (Borzì, text read). The smoothed error’s residual is then restricted to spacing $2h$ by full weighting, $(r_{j-1} + 2r_j + r_{j+1})/4$, the residual equation is solved there, and the correction is interpolated linearly back (coarse-grid correction), which alone does not converge (Borzì, text read). Applied recursively over coarser grids, this is the V-cycle. For the model problem with these transfers and $\omega = 1/2$, Borzì states a theorem proved by Hackbusch: the spectral radius of the two-grid iteration matrix $M$ is bounded uniformly in $h$, however the sweeps are split around the correction, by 0.25 for two sweeps (his Table 1; text read). This is the asymptotic rate per cycle, not a bound for each cycle: with both sweeps after the correction, $\lVert M\rVert_2 = 0.998$ at $h = 1/64$ (ours). Counting only smoothing sweeps (Borzì ignores transfer operations), a three-dimensional V-cycle, each coarser grid having one eighth of the unknowns, costs less than $8/7$ times its fine-grid sweeps (Borzì, text read). Full multigrid, starting from coarse-grid solutions, reaches the size of the $O(h^2)$ discretisation error for the three-dimensional Poisson problem with work proportional to the unknowns (Borzì, text read).

**References for this section.**

- J. R. Shewchuk, *An Introduction to the Conjugate Gradient Method Without the Agonizing Pain*, edition 1¼, School of Computer Science, Carnegie Mellon University, August 1994. Text read for the quadratic form of an SPD system, the Krylov subspace, the convergence bounds of steepest descent and of conjugate gradients in the energy norm and the iteration counts they imply, the cost per iteration, the growth of $\kappa$ with the number of unknowns and the total work of CG, preconditioning (his $M^{-1}$ is our $P$) with its transformed symmetric system, and the squared condition number of the normal equations. Text read for every formula.
- A. Borzì, *Introduction to multigrid methods*, lecture notes, Karl-Franzens-Universität Graz (copy hosted by Universität Würzburg). Text read for Jacobi’s method, its mode factors, slow convergence, and smoothing factor, the coarse-grid correction with full weighting and linear interpolation, the two-grid convergence theorem uniform in $h$ (which he attributes to Hackbusch) and the value 0.25 of his Table 1, the V-cycle, full multigrid, and its work estimate. Text read for the theorem’s formula and the work sums. His expansion of the Jacobi spectral radius has $\pi$ where $\pi^2$ belongs.
- C. Vuik, F. J. Vermolen, M. B. van Gijzen, and M. J. Vuik, *Numerical Methods for Ordinary Differential Equations*, TU Delft OPEN Publishing, 2023, doi:10.5074/t.2023.001 (CC BY 4.0). Text read for the condition number, its eigenvalue form for symmetric matrices, and the relative-error bound. Text read for the formulas.
- Standard background, not read for this lecture: the singular-value form of $\kappa$, the inertia and Schur complement of a saddle-point matrix, the discrete inf-sup condition, GMRES and MINRES, the spectral radius as the asymptotic factor per sweep, preconditioners whose ratio stays bounded in $h$, the series of $1/\sin^2$, and the uniform convergence of the V-cycle beyond the model problem.
- Ours: the condition number $\cot^2(\pi h/2)$ and its bounds, the conditioning of a time step, the equality case of the relative-error bound, the digit counts, $\kappa(A^{\top}A) = \kappa(A)^2$ with the Hessian of the residual loss and the gradient’s amplification, the energy-norm excess of the quadratic, the measured iteration counts, the eigenvalue ratio that governs preconditioned CG, the Jacobi scaling examples, and the per-cycle norm of the two-grid matrix; all checked by script.

## S4. Floating point and finite-difference step choice

**In short.** A computer stores each number with a fixed number of binary digits, so every arithmetic operation may be off by a relative amount up to the unit roundoff, about $6 \times 10^{-8}$ in fp32 and $5 \times 10^{-4}$ in fp16. A finite difference balances this rounding error, which grows as the step shrinks, against its truncation error, which shrinks with the step, so the best step and the best accuracy depend on the precision.

### Unit roundoff and the rounding model

A floating-point number is a signed integer significand of a fixed number of bits times a power of two whose exponent lies in a fixed range. Rounding a real number in the normalised range (below) to the nearest floating-point number changes it by a relative amount of at most the unit roundoff $\mathsf u$, which is 2 to the power minus the number of significand bits, counting the implicit leading bit (Higham and Mary, text read).

| Format         | Significand bits | $\mathsf u$ | $\mathsf u$, rounded up |
|----------------|-----------------:|---------:|---------------------:|
| bfloat16       |                8 | $2^{-8}$ |             $3.91 \times 10^{-3}$ |
| fp16 (float16) |               11 | $2^{-11}$ |             $4.89 \times 10^{-4}$ |
| fp32 (float32) |               24 | $2^{-24}$ |             $5.97 \times 10^{-8}$ |
| fp64 (float64) |               53 | $2^{-53}$ |             $1.12 \times 10^{-16}$ |

The bits are Higham and Mary’s and $\mathsf u$ follows from their formula (text read). Our decimals are rounded up, so they are bounds. The machine epsilon, the distance from 1 to the next floating-point number, is $2\mathsf u$ (text read), and numpy’s `finfo(...).eps` returns it, not $\mathsf u$ (ours).

The standard model of floating-point arithmetic states that for $\mathrm{op}$ one of $+, -, \times, /$ $$
\mathrm{fl}(x \mathbin{\mathrm{op}} y) = (x \mathbin{\mathrm{op}} y)(1 + \delta), \qquad |\delta| \le \mathsf u ,
$$ which IEEE arithmetic satisfies in the absence of underflow and overflow, as it rounds the exact result (Higham and Mary, text read). A result underflows below the smallest normalised number, about $6.10 \times 10^{-5}$ in fp16 and $1.18 \times 10^{-38}$ in fp32 and bfloat16, to zero or a subnormal number with fewer bits, and overflows above the largest, about $6.55 \times 10^4$ in fp16 (Higham and Mary, text read).

### Cancellation and summation

One operation is accurate, but its inputs may already carry errors. If $\hat x = x(1 + \delta_1)$ and $\hat y = y(1 + \delta_2)$ with $|\delta_1|, |\delta_2| \le \mathsf u$, an exact subtraction $\hat x - \hat y$ has relative error up to $\mathsf u\,(|x| + |y|)/|x - y|$, large when $x \approx y$ (ours). In fp64, the subtraction $\mathrm{fl}(1 + 10^{-10}) - 1$ is exact, as the two numbers lie within a factor two (standard background, not read), yet its result differs from $10^{-10}$ by a relative $8.3 \times 10^{-8}$, because the earlier rounding is now relative to a number $10^{10}$ times smaller (ours).

Adding $n$ numbers $x_i$ in sequence gives an error of at most $n\mathsf u\sum_i |x_i|$, to first order in $\mathsf u$ (Johnson, text read; he writes $\epsilon_{\mathrm{machine}}$ for $\mathsf u$). Pairwise summation, which adds neighbours in a tree, has a worst case growing like $\log n$ (Johnson, text read). Summing $10^6$ copies of $\mathrm{fl}(0.1)$ sequentially in fp32 gives 100,958 instead of 100,000, a relative error of $0.96\%$, within the first-order bound $n\mathsf u \approx 6\%$ for positive summands, while pairwise summation gives a relative error below $10^{-6}$ (ours). Floating-point addition is not associative, so the order of a sum matters (ours, with rounding to nearest, ties to even: $(1 + 2^{-53}) + 2^{-53} = 1$ in fp64, while $1 + (2^{-53} + 2^{-53}) = 1 + 2^{-52}$).

### Choosing a finite-difference step

Let $f$ be twice continuously differentiable with $|f''| \le M_2$ on $[x, x + h]$, or three times with $|f'''| \le M_3$ on $[x - h, x + h]$, and let each computed value $\hat f$ have absolute error at most $\varepsilon_f$. The computed forward and central differences are $\hat Q_{\mathrm{f}}(h) = (\hat f(x + h) - \hat f(x))/h$ and $\hat Q_{\mathrm{c}}(h) = (\hat f(x + h) - \hat f(x - h))/(2h)$, with $x \pm h$, the subtraction and the division exact, as in the example below, where $x \in [1, 1.5]$ and $h = 2^{-k} \in [2\mathsf u, 1/4]$, the subtraction by the factor-two rule (ours, checked). Taylor’s theorem bounds the truncation errors by $M_2 h/2$ and $M_3 h^2/6$, and the rounded values add at most $2\varepsilon_f/h$ and $\varepsilon_f/h$, so (central: Vuik et al., text read; forward: ours) $$
|\hat Q_{\mathrm{f}}(h) - f'(x)| \le \frac{M_2 h}{2} + \frac{2\varepsilon_f}{h} , \qquad
|\hat Q_{\mathrm{c}}(h) - f'(x)| \le \frac{M_3 h^2}{6} + \frac{\varepsilon_f}{h} .
$$ The steps that minimise the bounds, and their minima, are (central: Vuik et al., text read; forward: ours) $$
h_{\mathrm{f}}^* = 2\sqrt{\varepsilon_f/M_2} , \quad E_{\mathrm{f}}^* = 2\sqrt{\varepsilon_f M_2} , \qquad
h_{\mathrm{c}}^* = (3\varepsilon_f/M_3)^{1/3} , \quad E_{\mathrm{c}}^* = (9\varepsilon_f^2 M_3/8)^{1/3} .
$$ For a correctly rounded $f$ of size one with derivatives of size one, $\varepsilon_f \approx \mathsf u$. The forward difference keeps three eighths to one half of the digits, the central one about two thirds (ours):

| Format   | $h_{\mathrm{f}}^*$ | $E_{\mathrm{f}}^*$, up | $h_{\mathrm{c}}^*$ | $E_{\mathrm{c}}^*$, up |
|----------|---------:|-------------:|---------:|-------------:|
| bfloat16 |     0.13 |         0.13 |     0.23 |        0.026 |
| fp16     |    0.044 |        0.045 |     0.11 |       0.0065 |
| fp32     | $4.9 \times 10^{-4}$ |     $4.9 \times 10^{-4}$ | $5.6 \times 10^{-3}$ |     $1.6 \times 10^{-5}$ |
| fp64     | $2.1 \times 10^{-8}$ |     $2.2 \times 10^{-8}$ | $6.9 \times 10^{-6}$ |     $2.5 \times 10^{-11}$ |

The table is for first derivatives: a network or solver output has a larger $\varepsilon_f$, hence a larger step, and the second difference $(\hat f(x + h) - 2\hat f(x) + \hat f(x - h))/h^2$ has rounding up to $4\varepsilon_f/h^2$ and its best fp32 step near $0.04$ (ours). For $f = \sin$ at 200 points of $[1, 1.5]$ and steps $h = 2^{-k}$, every observed error is below the bound with measured $\varepsilon_f$, and the largest central-difference error is smallest near $h = 2^{-8} \approx 3.9 \times 10^{-3}$ in fp32 ($2^{-7}$ for 2 of 10 point sets) and at $2^{-17} \approx 7.6 \times 10^{-6}$ in fp64 for all 10 (ours). The same balance holds when $\varepsilon_f$ bounds measurement noise (Vuik et al., text read), and then $h_{\mathrm{c}}^*$ grows like $\varepsilon_f^{1/3}$ (ours).

Automatic differentiation applies the chain rule to each elementary operation (Baydin et al., text read; S5 treats its cost). It has no step, so no truncation error and no division by $h$, and Baydin et al. describe it as accurate to machine precision (text read), though its own operations still round (ours).

**References for this section.**

- N. J. Higham and T. Mary, *Mixed precision algorithms in numerical linear algebra*, MIMS EPrint 2021.20, University of Manchester, 20 December 2021. Text read for the floating-point formats, the unit roundoff and machine epsilon, the normalised range and subnormal numbers, the bfloat16 range, and the standard model of arithmetic. Text read for Table 2.1 and the displays (pp. 8 and 14).
- S. G. Johnson, *Notes on the accuracy of naive summation*, MIT 18.335 lecture notes, 8 February 2019. Text read for the first-order error bound of sequential summation and the $\log n$ worst case of pairwise summation. Text read for the displays (pp. 1 and 2).
- C. Vuik, F. J. Vermolen, M. B. van Gijzen, and M. J. Vuik, *Numerical Methods for Ordinary Differential Equations*, TU Delft OPEN Publishing, 2023, doi:10.5074/t.2023.001 (CC BY 4.0). Text read for the truncation error of the forward and central differences, the rounding-error bound of the computed central difference with its optimal step and minimal error, and the remark on measurement errors. Text read for the displays (book pp. 26 to 28).
- A. G. Baydin, B. A. Pearlmutter, A. A. Radul, and J. M. Siskind, *Automatic differentiation in machine learning: a survey*, arXiv:1502.05767 (version 4). Text read for the chain rule per operation, the accuracy of automatic differentiation and the error sources of numerical differentiation.
- Ours: the cancellation bound and example, the summation and order examples, the forward-difference bound with its optimal step, the table of steps and errors for four formats, the conditions for exact steps, the second-difference step, and the sine experiment; all checked by script.
- Standard background, not read: exact subtraction of two numbers within a factor two of each other (Sterbenz’s lemma) and IEEE rounding with ties to even.

## S5. Automatic differentiation

**In short.** Automatic differentiation applies the chain rule to every elementary operation of a program and returns that program’s derivatives exact up to rounding: forward mode costs one pass per input direction, reverse mode one pass per output, so a gradient costs a small multiple of one evaluation. Second derivatives, such as the Laplacian in a PINN residual, come from applying AD to the derivative program, at one Hessian-vector product per dimension, or from Hutchinson’s random estimate of a trace, unbiased but noisy.

A program computes a function as a sequence of elementary operations (sums, products, $\tanh$, $\sin$) whose derivatives are known. Automatic differentiation (AD) combines these derivatives by the chain rule while the program runs and returns numbers, not formulas (Baydin et al., text read). Unlike a finite difference it has no step and no truncation error (S4), and unlike symbolic differentiation it builds no expressions that swell with nesting (Baydin et al., text read).

### Forward and reverse mode

Baydin et al. use $y = \ln x_1 + x_1x_2 - \sin x_2$ at $(x_1, x_2) = (2, 5)$, evaluated as $$
v_1 = \ln x_1 , \quad v_2 = x_1x_2 , \quad v_3 = \sin x_2 , \quad y = v_1 + v_2 - v_3 = 11.652 .
$$ Forward mode carries with each value its tangent $\dot v_i = \partial v_i/\partial x_1$, seeded with $\dot x_1 = 1$, $\dot x_2 = 0$: $$
\dot v_1 = \frac{\dot x_1}{x_1} , \quad \dot v_2 = \dot x_1 x_2 + x_1\dot x_2 , \quad \dot v_3 = \dot x_2\cos x_2 , \quad \dot y = \dot v_1 + \dot v_2 - \dot v_3 = 5.5 .
$$ A second pass, seeded with $\dot x_2 = 1$, gives $\partial y/\partial x_2 = 2 - \cos 5 = 1.716$. Carrying a value with its tangent is arithmetic with dual numbers, $v + \dot v\,\boldsymbol\epsilon$ with $\boldsymbol\epsilon^2 = 0$. Reverse mode first runs the program and records the operations on a tape, then propagates adjoints $\bar v_i = \partial y/\partial v_i$ backwards from $\bar y = 1$. A variable used by several operations affects $y$ through each of them, so its adjoint sums over those uses (Baydin et al., text read), $$
\bar v_i = \sum_{k \text{ uses } v_i} \bar v_k\,\frac{\partial v_k}{\partial v_i} ,
$$ and the sweep runs in reverse order of recording, so that each $\bar v_k$ is complete before it is used (ours): $$
\bar v_1 = \bar v_2 = 1 , \quad \bar v_3 = -1 , \quad \bar x_1 = \frac{\bar v_1}{x_1} + \bar v_2 x_2 = 5.5 , \quad \bar x_2 = \bar v_2 x_1 + \bar v_3\cos x_2 = 1.716 ,
$$ both derivatives in one pass (method from Baydin et al., text read; formulas and numbers ours).

For $\mathbf F : \mathbb R^{n_{\mathrm{in}}} \to \mathbb R^{n_{\mathrm{out}}}$ with $n_{\mathrm{out}} \times n_{\mathrm{in}}$ Jacobian $\mathbf F'(\mathbf x)$, one forward pass seeded with $\dot{\mathbf x}$ gives the Jacobian-vector product (JVP) $\mathbf F'(\mathbf x)\dot{\mathbf x}$, and one reverse pass seeded with $\bar{\mathbf y}$ the vector-Jacobian product (VJP) $\mathbf F'(\mathbf x)^\top\bar{\mathbf y}$. The whole Jacobian takes $n_{\mathrm{in}}$ forward or $n_{\mathrm{out}}$ reverse passes, each costing less than 6, and typically 2 to 3, times the operation count of $\mathbf F$ (Baydin et al., citing Griewank and Walther, text read). A gradient ($n_{\mathrm{out}} = 1$) therefore costs a small multiple of one evaluation, whatever $n_{\mathrm{in}}$. The price is memory: reverse mode keeps the intermediate values for the backward sweep, so storage grows, in the worst case, in proportion to the number of operations (Baydin et al., text read), and checkpointing stores some and recomputes the rest (Blondel and Roulet, text read).

Reverse mode, also called adjoint mode (Baydin et al., text read), applied to a program that solves $A(\mathbf m)\mathbf u = \mathbf b(\mathbf m)$ exactly, by a direct solver, returns up to rounding the gradient that M1 S9 derives from one transposed solve, the discrete adjoint. Through an iterative solver stopped at a tolerance it returns the derivative of the truncated iteration instead (ours).

### Hessian-vector products and the Laplacian

For a scalar function $u$ of $\mathbf x \in \mathbb R^n$, twice continuously differentiable so that its Hessian $H = \nabla^2 u$ is symmetric, the Hessian-vector product (HVP) $H\mathbf v$ is the derivative of the gradient along $\mathbf v$. A gradient program is again made of elementary operations, so AD applies to it (Baydin et al., text read). An HVP is then the JVP of the reverse-mode gradient (forward over reverse), the gradient of a JVP (reverse over forward, which Baydin et al. attribute to Pearlmutter), or reverse over reverse (Blondel and Roulet; Baydin et al., text read). Blondel and Roulet find the three similar in time, forward over reverse slightly cheaper in memory, and advise a benchmark; an HVP costs a constant times one evaluation of $u$ (text read). The sweep must record its local derivatives as operations on the inputs: stored as plain numbers, they give a zero HVP (ours). For a piecewise-linear ReLU network AD returns a zero Laplacian almost everywhere (ours).

The Laplacian in a second-order PINN residual is the trace of the input Hessian (ours), $$
\Delta u_\theta(\mathbf x) = \operatorname{tr} H = \sum_{i=1}^{n} H_{ii} ,
$$ one entry of the HVP along each coordinate direction, so it needs $n$ HVPs per collocation point. For two tanh units in $n = 2$, $$
u_\theta(\mathbf x) = \sum_{j=1}^{2} a_j \tanh(\mathbf w_j^\top\mathbf x + b_j) , \quad \Delta u_\theta = \sum_{j=1}^{2} a_j\,\mathbf w_j^\top\mathbf w_j \tanh''(\mathbf w_j^\top\mathbf x + b_j) , \quad \tanh'' = -2\tanh\,(1 - \tanh^2) ,
$$ with $(a_1, a_2) = (1, -1/2)$, $\mathbf w_1 = (1, 2)$, $\mathbf w_2 = (-1, 1/2)$, $(b_1, b_2) = (0, 0.1)$ and $\mathbf x = (0.3, -0.2)$, we get $u_\theta = 0.046$, $\Delta u_\theta = 0.654$ and $H_{12} = 0.528$ (ours), also from two HVPs by forward over reverse. A three-point difference with step $10^{-3}$ in each direction differs by $2.0 \times 10^{-6}$, its truncation error (S1).

### Hutchinson’s trace estimator

If $\boldsymbol\chi$ has independent entries with mean 0 and variance 1, then for any square matrix $B$ (ours) $$
\mathbb E\big[\boldsymbol\chi^\top B\boldsymbol\chi\big] = \sum_{i,j} B_{ij}\,\mathbb E[\chi_i\chi_j] = \operatorname{tr} B ,
$$ so the mean of $\boldsymbol\chi^\top H\boldsymbol\chi$ over $n_{\boldsymbol\chi}$ independent probes, one HVP each, is an unbiased estimate of $\Delta u_\theta$. This is the Girard-Hutchinson estimator (Blondel and Roulet; Meyer et al., text read). For Rademacher probes, entries $\pm 1$ with equal probability, $\chi_i^2 = 1$, and for symmetric $B$ (ours) $$
\boldsymbol\chi^\top B\boldsymbol\chi = \operatorname{tr} B + 2\sum_{i<j} B_{ij}\chi_i\chi_j , \qquad
\operatorname{Var}\big[\boldsymbol\chi^\top B\boldsymbol\chi\big] = 4\sum_{i<j} B_{ij}^2 = 2\sum_{i \ne j} B_{ij}^2 ,
$$ because the products $\chi_i\chi_j$ of distinct pairs have mean 0 and variance 1 and are uncorrelated. The diagonal adds no variance. Gaussian probes have variance $2\lVert B\rVert_F^2$, diagonal included (Meyer et al., text read), since the square of a standard normal entry has variance 2 (ours). The mean of $n_{\boldsymbol\chi}$ probes has the variance divided by $n_{\boldsymbol\chi}$ (standard background, not read for this lecture).

In the example the four sign vectors give two values, $0.654 \pm 1.056$, that is $-0.402$ or $1.710$, with variance $4H_{12}^2 = 1.115$, so one sign probe has a standard deviation larger than the value it estimates. A Gaussian probe has variance $2\lVert H\rVert_F^2 = 2.17$ (ours). The estimator saves work when $n$ is large and its variance over $n_{\boldsymbol\chi}$ is small against the accuracy the residual needs, which shrinks during training (ours, judgement). For a positive semidefinite matrix, a relative error at most $\varepsilon_{\mathrm{tol}}$ at a fixed failure probability takes $O(1/\varepsilon_{\mathrm{tol}}^2)$ products with Hutchinson’s estimator and $O(1/\varepsilon_{\mathrm{tol}})$ with Hutch++. For a general square matrix, Hutchinson’s error is bounded by $\varepsilon_{\mathrm{tol}}\lVert B\rVert_F$ instead of $\varepsilon_{\mathrm{tol}}\operatorname{tr}B$ (Meyer et al., text read). An input Hessian need not be positive semidefinite: here $\lVert H\rVert_F = 1.04$ against $\operatorname{tr} H = 0.654$ (ours).

### What this means for PINN residuals

With the estimate in place of $\Delta u_\theta$, the residual $\hat r$ of $-\Delta u = f$ at a point is unbiased, but the loss squares it, and $\mathbb E[\hat r^2] = r^2 + \operatorname{Var}[\hat r]$ (ours). In the example, with $f$ chosen so that $r = 0.1$, one sign probe gives $\mathbb E[\hat r^2] = 1.125$, over a hundred times $r^2$ (ours). With $n_{\boldsymbol\chi}$ sign probes, training on the expected loss therefore also penalises $2\sum_{i \ne j} H_{ij}^2 / n_{\boldsymbol\chi}$ at each point, the squared off-diagonal entries of the input Hessian, and with Gaussian probes $2\lVert H\rVert_F^2 / n_{\boldsymbol\chi}$ (ours). The product of two estimates from independent probes has mean $r^2$ and an unbiased gradient, but a single product can be negative, here $-1.105$ (ours). The weight gradient, by backpropagation (reverse mode, Baydin et al., text read), runs over the program that computes these derivatives in $\mathbf x$, one more level of nesting: a constant times the residual’s cost, storing in the worst case every intermediate value (ours). pn3 discusses published estimators for high-dimensional residuals.

**References for this section.**

- A. G. Baydin, B. A. Pearlmutter, A. A. Radul, and J. M. Siskind, *Automatic differentiation in machine learning: a survey*, arXiv:1502.05767 (version 4). Text read for AD as the evaluation of derivatives by the chain rule during execution, its contrast with symbolic and numerical differentiation, the worked function, forward mode with dual numbers, reverse mode with adjoints summed over the uses of a variable, the pass counts and the cost constant below 6 (citing Griewank and Walther), the worst-case memory of reverse mode, backpropagation, AD applied to code produced by AD, and the reverse-on-forward Hessian-vector product, which they attribute to Pearlmutter.
- M. Blondel and V. Roulet, *The Elements of Differentiable Programming*, arXiv:2403.14606 (version 4). Text read for JVPs and VJPs, the memory of reverse mode and checkpointing, the four ways of computing Hessian-vector products with their costs and the Hessian symmetry they use, and the Girard-Hutchinson estimator.
- R. A. Meyer, C. Musco, C. Musco, and D. P. Woodruff, *Hutch++: Optimal Stochastic Trace Estimation*, arXiv:2010.09649 (version 5). Text read for Hutchinson’s estimator with sign and Gaussian probes, its Gaussian variance, the $O(1/\varepsilon_{\mathrm{tol}}^2)$ and $O(1/\varepsilon_{\mathrm{tol}})$ query counts at a fixed probability of failure for positive semidefinite matrices, and the Frobenius-norm bound for general matrices.
- Standard background, not read for this lecture: the variance of a mean of independent samples.
- Ours: the tangent and adjoint formulas and derivative values of the worked function, the reverse order of the sweep, the derivative of an iterative solve stopped at a tolerance, the zero HVP of a tape with stored partials, the zero Laplacian of a ReLU network, the Laplacian as the trace of the input Hessian and the network example, the unbiasedness and Rademacher variance of Hutchinson’s estimator and the variance of a squared Gaussian entry, the bias of the squared residual with its sign and Gaussian penalties, and the unbiased two-probe product, which can be negative; all checked by script.

## S6. Verification

**In short.** A reference solution carries its own discretisation error, and a study on three grids measures it: the grids give the observed order, an extrapolated value, and an error band called the grid convergence index. Whether the code solves the intended equations at all is a separate check, made with a manufactured solution, and the same check applies to the residual code of a learned solver.

Every error that a lecture reports for a surrogate model is measured against a classical solution. Oberkampf and Trucano adopt the definitions of the American Institute of Aeronautics and Astronautics: verification determines whether a model implementation represents the conceptual model and its solution accurately, and validation determines how accurately the model represents the real world for its intended uses. Verification is a question of mathematics and computing, validation one of physics and mathematics. Within verification they separate code verification, evidence that the code has no algorithmic or programming errors, from calculation verification, evidence that one specific calculation is accurate (Oberkampf and Trucano, text read). Validation belongs to M8 and t8. Where M1 S5 bounds an approximation’s error by its residual, this section estimates the error of the solver that produced the reference.

### Observed order and Richardson extrapolation

Let $G(h)$ be a scalar output of a solver on a grid of spacing $h$, such as a peak displacement, with exact value $G_*$. If the error can be expanded in a Taylor series, it has the form $G(h) = G_* + C h^p + O(h^{p+1})$ with $C \ne 0$ (Vuik et al., text read, with the opposite sign of $C$). The expansion needs a smooth solution, and the grids are in the asymptotic range when $h$ is small enough for the first term to dominate. Run three grids $h_1 < h_2 < h_3$ with one ratio $R = h_2/h_1 = h_3/h_2 > 1$ and write $G_k = G(h_k)$. On an unstructured mesh, $h$ is the cube root of the mean cell volume (Celik et al., text read), so for $N_k$ cells $R = (N_1/N_2)^{1/3}$ (ours). With the higher-order terms dropped, $G_2 - G_1 = C h_1^p (R^p - 1)$ and $G_3 - G_2 = R^p (G_2 - G_1)$, so (ours)

$$
p = \frac{\ln\big((G_3 - G_2)/(G_2 - G_1)\big)}{\ln R} , \qquad G_{\mathrm{ext}} = G_1 + \frac{G_1 - G_2}{R^p - 1} .
$$

The first formula is Vuik et al.’s for $R = 2$, and $G_{\mathrm{ext}}$, the Richardson extrapolation of $G_1$ to $h = 0$, is Celik et al.’s equation (4) (both text read). The observed order of convergence needs nonzero differences of the same sign, and it is positive only if $\lvert G_3 - G_2 \rvert > \lvert G_2 - G_1 \rvert$: a ratio $(G_3 - G_2)/(G_2 - G_1)$ in $(0, 1]$ gives $p \le 0$ and $R^p - 1 \le 0$, so the GCI below is infinite or negative, and a ratio just above 1 makes it very large (ours). Celik et al. note that the procedure fails for a difference very close to zero, read a negative ratio as oscillatory convergence, take $p$ from its absolute value, iterate when the two ratios differ, and recommend ratios above 1.3 (text read). The error model does not support the GCI they still report under oscillation (ours). The observed $p$ is rarely an integer: a lack of smoothness lowers it below the formal order (Oberkampf and Trucano, text read). Outside the asymptotic range the formula returns a wrong order: for $G(h) = 1 + h^2 + 40h^3$, the grids $0.2$, $0.4$, $0.8$ give $p = 2.96$ instead of 2 (ours).

### The grid convergence index

With the relative change $E = \lvert G_1 - G_2 \rvert / \lvert G_1 \rvert$, the fine-grid convergence index is (Celik et al., text read)

$$
\mathrm{GCI} = \frac{1.25\, E}{R^p - 1} .
$$

Since $\lvert G_1 - G_{\mathrm{ext}} \rvert / \lvert G_1 \rvert = E/(R^p - 1)$, the GCI is 1.25 times the estimated error of $G_1$ relative to $\lvert G_1 \rvert$ (ours). Celik et al.’s extrapolated relative error (6) divides by $\lvert G_{\mathrm{ext}} \rvert$ instead: $1.710\%$ in their Table 1 (first column), where their GCI of $2.2\%$ is 1.25 times our $1.740\%$ (ours). An output near zero inflates $E$, as in Celik et al.’s velocity profile (text read); there report the absolute band $1.25\lvert G_1 - G_2 \rvert/(R^p - 1)$ instead (ours). For two grids, with $p$ assumed, the NPARC page recommends a factor of 3 (text read). Celik et al. state that the method was evaluated over several hundred CFD cases (text read). The GCI is an error band, not a bound, with no probability attached in the texts read. pn6’s three meshes ($R = 2$) give 10.0215, 10.0862, and 10.3447 mm for an exact 10 mm, so $p = 1.998$, $E = 0.6456\%$, and $\mathrm{GCI} = 0.269\%$, which contains the true fine-grid error of $0.215\%$ (ours).

Whether the grids are in the asymptotic range needs a check that does not reuse $p$. The NPARC page checks $\mathrm{GCI}_{23} \approx R^p\,\mathrm{GCI}_{12}$ (text read), with $\mathrm{GCI}_{12}$ the GCI above and $\mathrm{GCI}_{23} = 1.25\lvert G_3 - G_2 \rvert/(\lvert G_2 \rvert(R^p - 1))$ the same formula one grid coarser (ours). With $p$ computed from the same three values, the ratio of the two sides equals $G_1/G_2$ exactly, close to 1 whenever the fine values are close, in or out of the asymptotic range (ours; the page’s 1.002019 is $0.97050/0.96854 = 1.002024$ from its rounded GCIs). A check with content compares the observed $p$ with the formal order, whose agreement Celik et al. take as a good indication of the asymptotic range while disagreement need not mean failure (text read), or computes $p$ again with a fourth grid, which should give nearly the same value (ours).

### Manufactured solutions

Code verification needs an exact solution. The method of manufactured solutions constructs one: choose a function $u$, substitute it into the PDE, collect what is left over into a source term, take the boundary data from $u$, and check that the error falls at the formal order as the grid is refined (Oberkampf and Trucano, Tremblay et al., text read). S1’s example $u = \sin(\pi x)$ for its three-point solver of $-u'' = f$ on $(0, 1)$ is already manufactured, with observed orders 2.01, 2.00, and 2.00 for $N = 8$ to 64 cells (ours). Because $\sin(\pi x)$ vanishes at both ends, a solver that ignored its boundary data would pass this test. The choice $u = \exp(x)$, $f = -\exp(x)$, $u(0) = 1$, $u(1) = \exp(1)$ exercises the boundary data: on it the faulty solver’s error at $x = 1$ is $\exp(1) \approx 2.72$, and its largest interior error rises from 2.50 to 2.69 instead of falling (ours). A solver that evaluates the forcing at $x_j + h/2$ instead of $x_j$ still converges, but at order 1 on both problems, so the test must measure the order, not only convergence (ours). The function must also exercise every term of the scheme’s error: a cubic is reproduced exactly by the three-point stencil and shows no order at all (ours). Oberkampf and Trucano report that, of the set of 21 coding mistakes in Salari and Knupp’s study, the method found every one that prevented a correct solution, but not mistakes that only make a solver slower (text read).

### Learned solvers

A reference can grade a surrogate only if its GCI is well below the surrogate’s error (ours, as in pn6). A PINN has no stencil to refine (refining its collocation points refines the quadrature of its loss, S1), but its loss is computed by residual code, and that code can be verified like a solver. Evaluate the residual code on a manufactured $u$, an explicit function rather than a network, where it must return zero up to round-off. For $-u'' = f$ with $u = \exp(x) + \sin(\pi x)$ and the second derivative by forward mode applied twice (S5), the residual is below $10^{-11}$, while a sign error or a dropped forcing term gives maximum residuals of 16.5 and 8.2 (ours). This verifies the loss, not the trained network: the network’s error still needs the stability estimate of M1 S5 and a verified reference.

**References for this section.**

- I. B. Celik, U. Ghia, P. J. Roache, and C. J. Freitas, *Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD Applications*, ASME Journal of Fluids Engineering editorial policy statement (held copy, no year printed). Text read for the representative grid size of an unstructured mesh, the refinement ratio above 1.3, the apparent order with its fixed-point iteration, oscillatory convergence and the failure for a difference close to zero, the extrapolated value, the relative errors, the fine-grid convergence index with the factor 1.25, its evaluation over several hundred cases, the case of a velocity near zero, and the comparison of observed and formal order. Text read for the displays.
- NPARC Alliance (NASA Glenn Research Center), *Examining Spatial (Grid) Convergence*, web page. Text read for the safety factors 3 (two grids) and 1.25 (three or more), the asymptotic-range check over two pairs of grids, and the worked example. The page’s formulas are images and are absent from the held text, so only its prose and numbers were read.
- Tremblay, Étienne, and Pelletier (as in fm4), *Code Verification and the Method of Manufactured Solutions for Fluid-Structure Interaction Problems*, AIAA paper (no year printed), fm4’s source (held text). Text read for the check of the observed order against the expected rate in a manufactured-solution test.
- W. L. Oberkampf and T. G. Trucano, *Verification and Validation in Computational Fluid Dynamics*, Sandia report SAND2002-0529, 2002. Text read for the AIAA definitions of verification and validation, code against calculation verification, the lower observed order without smoothness, the method of manufactured solutions, and its account of Salari and Knupp’s study.
- C. Vuik, F. J. Vermolen, M. B. van Gijzen, and M. J. Vuik, *Numerical Methods for Ordinary Differential Equations*, TU Delft OPEN Publishing, 2023, doi:10.5074/t.2023.001 (CC BY 4.0). Text read for the error model of Richardson extrapolation and the observed order from three step sizes in the ratio 2 (text read).
- Standard background, not read for this lecture: K. Salari and P. Knupp, *Code Verification by the Method of Manufactured Solutions*, Sandia report SAND2000-1444 (held only as a scanned copy; not read), and P. J. Roache’s 1998 book on verification and validation, which presents the GCI (introduced in his 1993 paper, cited by Celik et al.) and its factor 3.
- Ours: the derivation of the observed order and the extrapolated value from the error model, the conditions for a positive order, the GCI as 1.25 times the error estimate relative to the fine value, the absolute band for an output near zero, the cell-count ratio, the identity behind the asymptotic-range ratio, the recomputation of Celik et al.’s Table 1 and of pn6’s example, and the manufactured-solution and residual-code tests with their controls; all checked by script.
