# Analysis for residual-based learning

Source: https://xserban.github.io/folia/background/posts/m1-analysis/ · Version 0.3 (2026-12-12) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, §5, ¶3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Reading time about 58 minutes.*

## Reader’s guide

| Lecture | Sections                  | Pointer                               |
|---------|---------------------------|---------------------------------------|
| pn1     | S1, S3-S9                 | Gronwall (S6), inverse problems (S9)  |
| pn2     | S2, Appendix A            | Petrov–Galerkin methods (S2)          |
| pn3     | S1-S5, S7, S8, Appendix A | small loss and small error (S5)       |
| pn4     | S2, S4, S8                | conservation laws (S8)                |
| pn6     | S1, S7                    |                                       |
| fm1     | S4, S6-S8, Appendix A     | semigroups (S6)                       |
| fm2     | S1, Appendix A            | Sobolev spaces (S1)                   |
| fm3     | S2, S8, Appendix A        | flux at a coefficient jump (S2)       |
| fm4     | S5-S7, S9                 | growth bounds (S6)                    |
| t1      | S7                        |                                       |
| t2      | S1, S4, S6, Appendix A    |                                       |
| t3      | S4, S5, S8, S9            | discrete and continuous adjoints (S9) |
| t4      | S1, S2, S6                |                                       |
| t5      | S4, S6, S7                | rollout error (S6)                    |
| t9      | S4                        |                                       |
| t7      | S7                        |                                       |
| t8      | S1, S6                    |                                       |
| cm3     | S7                        |                                       |
| cm8     | S2, S5                    |                                       |
| cm9     | S2, S9                    |                                       |

## S1. Norms and function spaces

**In short.** Different measures of the size of a function, called norms, can disagree by orders of magnitude because they weigh derivatives differently. For equations with two derivatives, such as the Poisson equation, the matching measures count the error through its slope and the residual through its local averages. The mean-squared training loss uses neither.

A residual is a function on the domain $\Omega$, a bounded open set in $\mathbb{R}^n$ with size $|\Omega|$ (length, area or volume). A norm on a vector space $X$ gives each element a size $\lVert x \rVert \ge 0$ with three properties: $\lVert \lambda x \rVert = |\lambda| \lVert x \rVert$, the triangle inequality $\lVert x + y \rVert \le \lVert x \rVert + \lVert y \rVert$, and $\lVert x \rVert = 0$ only for $x = 0$. Without the last property it is a seminorm (Meinlschmidt).

### Lebesgue spaces

For $1 \le p < \infty$ the space $L^p(\Omega)$ holds the functions with finite norm $\lVert f \rVert_{L^p} = \big(\int_\Omega |f|^p \, dx\big)^{1/p}$. The space $L^\infty(\Omega)$ uses the essential supremum, the smallest $M$ with $|f| \le M$ almost everywhere, outside a set of measure zero. Elements of $L^p$ are classes of functions equal almost everywhere (Clason). For $p = 2$ there is an inner product $(f, g) = \int_\Omega f g \, dx$, and Hölder’s inequality, $\lVert fg \rVert_{L^1} \le \lVert f \rVert_{L^p} \lVert g \rVert_{L^q}$ with $1/p + 1/q = 1$ and $1/\infty = 0$, becomes the Cauchy–Schwarz inequality $|(f, g)| \le \lVert f \rVert_{L^2} \lVert g \rVert_{L^2}$ (Clason). On a bounded domain a function in $L^p$ is also in every Lebesgue space with a smaller exponent (Clason). From here on $\lVert \cdot \rVert$ without a subscript is the $L^2$ norm.

### Discrete and continuous norms

A residual loss is a mean over $N$ collocation points, not an integral. If the points are drawn uniformly over $\Omega$ and the mean is unweighted, $\frac{1}{N}\sum_i r(x_i)^2 \approx \frac{1}{|\Omega|}\int_\Omega r^2 \, dx$ with a Monte Carlo error of order $N^{-1/2}$. The square root of the loss is then a root-mean-square (RMS) size (ours):

$$
\mathrm{RMS}(r) \approx \frac{\lVert r \rVert_{L^2}}{|\Omega|^{1/2}}.
$$

The two differ by the factor $|\Omega|^{1/2}$ and coincide for $|\Omega| = 1$. On $\Omega = (0, 2)$ the residual $r = \sin(\pi x)$ has $\lVert r \rVert^2 = \int_0^2 \sin^2(\pi x)\, dx = 1$ but RMS $1/\sqrt{2} \approx 0.707$ (ours).

The approximation can fail for fixed points: on $(0, 1)$ the residual $r = \sin(N\pi x)$ is zero at the $N$ points $x_i = i/N$, so its discrete RMS is 0 while $\lVert r \rVert = 1/\sqrt{2} \approx 0.707$ (ours). The loss misses such oscillations.

### The Sobolev spaces $H^1$ and $H^1_0$

The $L^2$ norm ignores derivatives, so a function that is small but oscillates fast has a small $L^2$ norm and large derivatives. The Sobolev space $H^1(\Omega)$ holds the functions of $L^2$ whose weak first derivatives (see S2) are also in $L^2$. It is a Hilbert space (a vector space with an inner product, complete in its norm), and its norm is $\lVert v \rVert_{H^1}^2 = \lVert v \rVert^2 + \lVert \nabla v \rVert^2$ (Clason). The subspace $H^1_0(\Omega)$ holds the functions of $H^1$ whose boundary values, in the trace sense below, are zero (Clason). On $H^1_0$ the seminorm $\lVert \nabla v \rVert$ is equivalent to the full norm: each is bounded by a constant times the other. This is the Poincaré inequality, Theorem 2.6 in Clason’s notes. We use $\lVert \nabla v \rVert$ as the norm of $H^1_0$: by Poincaré, $(\nabla u, \nabla v)$ is a definite and complete inner product there, so $H^1_0$ is a Hilbert space with it. S3 derives the constant $C_P$ in $\lVert v \rVert \le C_P \lVert \nabla v \rVert$, which is $1/\pi$ on $(0, 1)$.

### The dual space $H^{-1}$

The dual space of a normed space $X$ is the set of its bounded linear functionals: linear maps $\ell$ from $X$ to $\mathbb{R}$ with $|\ell(x)| \le C \lVert x \rVert_X$ (Meinlschmidt). $H^{-1}(\Omega)$ is the dual of $H^1_0(\Omega)$ (Clason, Chen), and we give it the norm

$$
\lVert \ell \rVert_{H^{-1}} = \sup_{v \in H^1_0,\, v \ne 0} \frac{\ell(v)}{\lVert \nabla v \rVert}.
$$

Clason divides by the full $H^1$ norm instead. The two are equivalent by Poincaré, and ours makes the constants below exact. A residual $f \in L^2$ acts as $\ell_f(v) = \int_\Omega f v \, dx$. It is seen only through its averages against test functions, so fast oscillations, which average out, count little. Two facts follow (ours). First, by Cauchy–Schwarz and then Poincaré, $\int f v \le \lVert f \rVert \lVert v \rVert \le C_P \lVert f \rVert \lVert \nabla v \rVert$, so $\lVert f \rVert_{H^{-1}} \le C_P \lVert f \rVert$ (check D2). Second, the Riesz–Fréchet theorem (Meinlschmidt, Theorem 5.5) says that every bounded linear functional on a Hilbert space is the inner product with a unique element, whose norm equals the norm of the functional. With the inner product $(\nabla u, \nabla v)$ on $H^1_0$, the element that represents $\ell_f$ is the solution $u \in H^1_0$ of $-\Delta u = f$ in its weak formulation (see S2), so $\lVert f \rVert_{H^{-1}} = \lVert \nabla u \rVert$ (check D3). For the Poisson problem, the $H^{-1}$ norm of a residual is therefore the $H^1_0$ norm of the error, provided the approximation meets the Dirichlet condition exactly, so that the error lies in $H^1_0$. With a soft penalty this fails: on $(0, 1)$ take $u^* = 0$ and $\tilde u = x$. The residual $-\tilde u''$ is zero, so its $H^{-1}$ norm is 0, but $\lVert (\tilde u - u^*)' \rVert = 1$ (ours, check D6). The boundary mismatch needs the trace norm below.

### A single Fourier mode

Take the channel of pn1 in wall units, $\Omega = (0, 1)$, and an error that is one mode of a Fourier series, $e(s) = a \sin(k\pi s)$, zero at both walls. For pn1’s equation $w'' = \Gamma$ the residual of $w + e$ is $r = e'' = -a(k\pi)^2 \sin(k\pi s)$. With $\int_0^1 \sin^2(k\pi s)\, ds = \tfrac{1}{2}$ (ours):

$$
\lVert e \rVert = \frac{|a|}{\sqrt 2}, \qquad \lVert e' \rVert = \frac{|a| k\pi}{\sqrt 2}, \qquad \lVert r \rVert = \frac{|a| (k\pi)^2}{\sqrt 2}, \qquad \lVert r \rVert_{H^{-1}} = \frac{|a| k\pi}{\sqrt 2}.
$$

The last follows from the Riesz step: $-u'' = r$ with $u(0) = u(1) = 0$ gives $u = -e$, so $\lVert r \rVert_{H^{-1}} = \lVert e' \rVert$. For $a = 0.01$ (ours, check D4):

| $k$ | $\lVert r \rVert$ | $\lVert r \rVert_{H^{-1}}$ | $\lVert e \rVert / \lVert r \rVert$ | $\lVert e' \rVert / \lVert r \rVert_{H^{-1}}$ |
|---------:|---------:|---------:|---------:|---------:|
|        1 |   0.0698 |   0.0222 |    0.101 |        1 |
|        3 |    0.628 |   0.0666 |   0.0113 |        1 |
|       10 |     6.98 |    0.222 |  0.00101 |        1 |

In the matching pair the ratio is 1 for every $k$. In $L^2$ against $L^2$ it is $1/(k\pi)^2$, so a short-wavelength error is far more visible in the residual than a long one. S5 turns this pairing into a stability estimate.

### Traces and $H^{1/2}$

A function of $H^1$ is fixed only up to sets of zero measure, and the boundary has zero measure, so its boundary value needs a definition (Chen). From here on $\Omega$ has a Lipschitz boundary, as in Clason. Poincaré needs only that $\Omega$ is bounded. For $n \ge 2$ the trace operator, which extends restriction to the boundary from smooth functions, maps $H^1(\Omega)$ continuously onto the space $H^{1/2}(\partial\Omega)$ of boundary values of $H^1$ functions, with a continuous right inverse (Chen, Theorem 1.19). We give $H^{1/2}$ the norm $\lVert g \rVert_{H^{1/2}} = \min \lVert v \rVert_{H^1}$ over all $v \in H^1$ with trace $g$, which the two continuities make equivalent to Chen’s norm (ours). Clason’s trace theorem (Theorem 2.5) bounds the trace in $L^2(\partial\Omega)$ for a $C^m$ boundary or a polygon.

This norm carries half a derivative. On the half-strip $(0, 2\pi) \times (0, \infty)$, periodic in $x$ with boundary $y = 0$ (chosen because the computation is exact), take $g = a\cos(kx)$. Different Fourier modes in $x$ are orthogonal in the $H^1$ inner product and only $\cos(kx)$ has a nonzero trace, so other modes only add energy and extensions $a\cos(kx)\,\varphi(y)$ suffice (check D5b). With $\varphi(0) = 1$ their squared $H^1$ norm is $\pi a^2 \int_0^\infty (\varphi'^2 + (k^2+1)\varphi^2)\, dy$, smallest for $\varphi = e^{-my}$ with $m = \sqrt{k^2+1}$ (ours, check D5):

$$
\lVert g \rVert_{H^{1/2}}^2 = \pi a^2 \sqrt{k^2+1}, \qquad \lVert g \rVert_{L^2}^2 = \pi a^2, \qquad \frac{\lVert g \rVert_{H^{1/2}}}{\lVert g \rVert_{L^2}} = (k^2+1)^{1/4},
$$

which is 1.19 at $k = 1$ and 3.17 at $k = 10$, close to $\sqrt{k}$ for large $k$. The $+1$ comes from the $L^2$ part of the $H^1$ norm, and with the gradient alone the ratio is exactly $\sqrt{k}$. The constants depend on the domain: on a strip of height 1 the ratio at $k = 1$ is 1.12 (check D7). A boundary residual small in $L^2$ can therefore be large in $H^{1/2}$. For $n = 1$ the boundary of $(0, 1)$ is two points, boundary values are plain numbers, and $H^1(0, 1)$ functions have a continuous representative (Clason).

**References for this section.**

- C. Clason, *Introduction to Finite Element Methods*, lecture notes, arXiv:1709.08618 (version 2). Text read for $L^p$ and $L^\infty$, Hölder and Cauchy–Schwarz, $H^1$, $H^1_0$, the Poincaré inequality, $H^{-1}$, the trace bound into $L^q(\partial\Omega)$ (Theorem 2.5), and continuity of $H^1(0,1)$ functions.
- H. Meinlschmidt, *A Primer on Functional Analytic Methods for PDEs*, lecture notes, FAU Erlangen-Nürnberg, summer term 2021. Text read for norm and seminorm, dual space, and the Riesz–Fréchet theorem. Text read for two formulas, the bounded-operator inequality (p85) and the Riesz representation (Theorem 5.5).
- L. Chen, *Sobolev Spaces and Elliptic Equations*, lecture notes (webapps.math.uci.edu/~chenlong). Text read for $H^{-1}$ as a dual space and the trace theorem into $H^{1/2}$.
- Standard background, not read for this lecture: the gloss of the essential supremum.
- Ours: the RMS factor and the aliasing example, the two facts on the $H^{-1}$ norm with the soft-penalty counterexample, the single-mode norms and their table, the minimal-extension norm of $H^{1/2}$ and the half-strip computation; all checked by script.

## S2. Weak form, adjoints and variational principles

**In short.** A weak form multiplies an equation by smooth test functions and integrates by parts, so the unknown needs one derivative fewer and solutions with kinks become admissible, as do point loads in one dimension. For equations such as Poisson’s the same solution also minimises an energy, and a Ritz loss is that energy.

We work on $\Omega = (0, 1)$ with coordinate $s$, as in S1’s Fourier mode. The weak form and the energy carry over to $n$ dimensions with $\nabla$ in place of the derivative, but the point values used for the Dirac delta do not, as shown below.

### Test functions, weak derivatives, and the Dirac delta

A test function $\psi$ is smooth and vanishes, with all its derivatives, near the boundary (Chen, Meinlschmidt). Integration by parts against it has no boundary term, and this defines the weak derivative: a locally integrable $Dv$ is the weak derivative of $v$ if $\int_\Omega Dv\,\psi = -\int_\Omega v\,\psi'$ for every test function $\psi$. Where the classical derivative exists and is continuous the two agree, and the weak derivative is unique up to sets of measure zero (Clason, Meinlschmidt).

The function $|s - \tfrac12|$ has the weak derivative $\operatorname{sign}(s - \tfrac12)$, a step (ours, Clason’s $|x|$ example shifted, check W1). The step has no weak derivative that is a function (Clason, Meinlschmidt). Tested against $\psi$ it gives $-\int_0^1 \operatorname{sign}(s - \tfrac12)\,\psi' = 2\psi(\tfrac12)$ (ours, check W2), which is twice the Dirac delta $\delta_{1/2}$, the functional $\psi \mapsto \psi(\tfrac12)$ (Chen, text read). So $|s - \tfrac12|$ lies in $H^1(0, 1)$, its derivative does not, and its second derivative is $2\delta_{1/2}$ (Chen’s Examples 1.6 and 1.7 make the same point on $(-1, 1)$).

In one dimension the delta belongs to the dual space $H^{-1}$ of S1, with S1’s gradient-norm convention $\lVert \ell \rVert_{H^{-1}} = \sup_{v} \ell(v)/\lVert v' \rVert$ over nonzero $v \in H^1_0$. For $v \in H^1_0(0,1)$, taken as its continuous representative (S1), and $0 < y < 1$, $v(y) = (1-y)\int_0^y v' - y\int_y^1 v'$, and Cauchy–Schwarz gives (ours, check W4)

$$
|v(y)| \le \sqrt{y(1-y)}\;\lVert v' \rVert, \qquad \lVert \delta_y \rVert_{H^{-1}} = \sqrt{y(1-y)},
$$

with equality for $v(s) = \min(s, y)\,(1 - \max(s, y))$. At $y = \tfrac12$ the norm is $\tfrac12$. For $n \ge 2$ functions of $H^1$ have no well-defined point values and the delta is not in $H^{-1}$ (Chen). On the unit disc, for example, the function equal to $1$ for $r < r_0$, to $\ln(1/r)/\ln(1/r_0)$ up to $r = 1$ and $0$ at the boundary has value $1$ at the centre and gradient energy $2\pi/\ln(1/r_0)$, which tends to $0$, so the delta is unbounded on $H^1_0$ (ours).

### The weak form of $-u'' = f$

Take $-u'' = f$ on $(0, 1)$ with the exact Dirichlet conditions $u(0) = u(1) = 0$. Multiply by $v \in H^1_0$ and integrate by parts (ours):

$$
\int_0^1 f v = -\int_0^1 u'' v = \int_0^1 u' v' - \big[u' v\big]_0^1 = \int_0^1 u' v'.
$$

The boundary term drops because $v(0) = v(1) = 0$. For $v = s$, which is not zero at $s = 1$, and $u = \sin(\pi s)$ it equals $u'(1) = -\pi$ (check W5). The weak formulation asks for $u \in H^1_0$ with $a(u, v) = F(v)$ for all $v \in H^1_0$, where $a(u, v) = \int u'v'$ and $F(v) = \int f v$, or any $F \in H^{-1}$ (Chen). Only $u'$ appears. The test space is $H^1_0$ and not only smooth functions, because smooth test functions are dense in it, so an identity that holds for all of them extends to all $v \in H^1_0$ (Chen). The Dirichlet condition is built into the space, an essential condition, and a Neumann condition would enter through the boundary term, a natural condition (Clason), as shown below. If a weak solution is twice continuously differentiable and $f$ continuous, it solves the original problem (Clason, for the same equation with $u'(1) = 0$ at one end).

For a point load, $F(v) = 2v(\tfrac12)$, that is $f = 2\delta_{1/2}$, the solution is the hat $u = \tfrac12 - |s - \tfrac12|$: $\int u'v' = \int_0^{1/2} v' - \int_{1/2}^1 v' = 2v(\tfrac12)$ (ours, check W3). Its pointwise residual is zero everywhere except at $s = \tfrac12$, where it is undefined (ours). This holds in one dimension too: the residual $-2\delta_{1/2}$ of $u = 0$ is also zero at every point except $s = \tfrac12$, so a collocation loss at 50 points off the middle is zero for both the hat and $u = 0$, although the $H^{-1}$ norms of their residuals are $0$ and $1$ (ours, check C1). As S1’s Riesz identity requires, $\lVert u' \rVert = 1 = \lVert 2\delta_{1/2} \rVert_{H^{-1}}$ (checks W3, W4).

Existence and uniqueness come from the Lax–Milgram theorem (Clason, Theorem 2.7). If $V$ is a Hilbert space, $a$ is bilinear, coercive ($a(v, v) \ge c_1 \lVert v \rVert_V^2$ with $c_1 > 0$) and continuous ($a(v, w) \le c_2 \lVert v \rVert_V \lVert w \rVert_V$ with $c_2 > 0$), and $F$ is linear and bounded, then exactly one $u \in V$ solves $a(u, v) = F(v)$ for all $v$, and $\lVert u \rVert_V \le \lVert F \rVert_{V^*}/c_1$. Here $c_1 = c_2 = 1$ in the norm $\lVert v' \rVert$ (ours). The condition $c_1 > 0$ cannot be dropped: for $a(u, v) = \int u'v' - \pi^2\int uv$ the function $\sin(\pi s)$ satisfies $a(u, v) = 0$ for every $v \in H^1_0$, so uniqueness fails (ours, check L2). Clason calls the theorem a generalisation of the Riesz representation theorem, needed because $a$ need not be symmetric.

### A coefficient, Neumann data and nonzero Dirichlet data

With a coefficient $K(s) > 0$ the equation $-(Ku')' = f$ has the weak form $\int K u'v' = \int f v$, so $a(u, v) = \int K u'v'$ (ours; Clason treats a matrix coefficient in $n$ dimensions). Let $K = K_1$ on $(0, \tfrac12)$ and $K = K_2$ on $(\tfrac12, 1)$, and let $u$ satisfy the equation on each side. Integrating by parts on each side separately leaves a boundary term at $s = \tfrac12$: $$
\int_0^1 K u'v' - \int_0^1 f v = \big[K_1 u'(\tfrac12^-) - K_2 u'(\tfrac12^+)\big]\,v(\tfrac12).
$$ The weak form says this is zero for every $v \in H^1_0$, so the flux $Ku'$ is continuous at the jump, $K_1 u'(\tfrac12^-) = K_2 u'(\tfrac12^+)$, while $u'$ itself jumps (ours, check I1). For $f = 0$, $u(0) = 0$, $u(1) = 1$, $K_1 = 1$ and $K_2 = 4$ the flux is $2K_1K_2/(K_1 + K_2) = 1.6$, with $u' = 1.6$ on the left, $0.4$ on the right and $u(\tfrac12) = 0.8$ (check I2).

Other boundary data change the test space. If $u'(1) = g_N$ replaces $u(1) = 0$, the boundary term does not vanish and $v$ must stay free at $s = 1$: $V = \{v \in H^1 : v(0) = 0\}$ and $\int u'v' = \int f v + g_N\,v(1)$ (ours, check N1; Clason treats $g_N = 0$). If $u(1) = \alpha \ne 0$, take any function with the right boundary values, here $\alpha s$, write $u = \alpha s + w$ with $w \in H^1_0$, and solve $a(w, v) = F(v) - a(\alpha s, v)$ for all $v \in H^1_0$ (Clason’s lift, Section 7). Check I2 uses this with $\alpha = 1$.

### Adjoint operators

For a linear differential operator $L$ with homogeneous boundary conditions, the adjoint $L^*$ is defined by $(v, Lu) = (L^* v, u)$ for all $u$, $v$ that satisfy their homogeneous conditions, and integration by parts constructs it (Giles and Pierce, text read). Their example is $Lu = u' - \varepsilon u''$ with $u(0) = u(1) = 0$, whose adjoint is $L^* v = -v' - \varepsilon v''$ with $v(0) = v(1) = 0$: the first-derivative term changes sign, so the direction of convection reverses (check A1). Their table lists $\nabla\cdot(K\nabla u)$ (they write $k$) as its own adjoint, printed without a minus sign and without a $-u''$ row (page image of p. 12), and the operators $-u''$ and $-(Ku')'$ are self-adjoint under zero Dirichlet conditions (ours, checks A1 and A2). Integrating by parts again gives the very weak form, with all derivatives on a test function $\psi$ in $H^2$ and $H^1_0$, and for $-u'' = f$ a boundary term stays: $\int_0^1 u\,(-\psi'') = \int_0^1 f\psi - [u\psi']_0^1$ (ours, check V1). With a compactly supported $\psi$ the boundary term is zero and the identity no longer sees the boundary values: for $f = 0$ it holds for $u = 0$, $u = s$ and $u = 3 - 2s$ alike, and $\psi = \sin(\pi s)$ with $u = s$ gives $\pi$, equal to $-[u\psi']_0^1$. Giles and Pierce also show that $(g, u)$ for the solution of $Lu = f$ equals $(v, f)$ for the solution of $L^* v = g$, which is the basis of the adjoint method in S9.

### Galerkin and Petrov–Galerkin methods

The Galerkin method picks a finite-dimensional subspace $V_h \subset V$ and asks for $u_h \in V_h$ with $a(u_h, v_h) = F(v_h)$ for all $v_h \in V_h$. Lax–Milgram applies on $V_h$, and subtracting the two problems gives Galerkin orthogonality, $a(u - u_h, v_h) = 0$ for all $v_h \in V_h$ (Clason). In a Petrov–Galerkin method the trial space, where $u$ is sought, and the test space differ (Clason). Coercivity is then replaced by an inf-sup condition together with an injectivity condition on the test space (Clason), the subject of S5. Unlike coercivity, the inf-sup condition does not pass to subspaces: $a(u, v) = u_1v_2 + u_2v_1$ on $\mathbb R^2$ has inf-sup constant $1$ and $0$ on the span of $(1, 0)$, so it must be checked for the chosen pair of discrete spaces (ours, check P1).

### Energy, Euler–Lagrange equation and the Ritz method

If $a$ is symmetric and coercive, $u$ solves the weak problem if and only if it minimises $I(v) = \tfrac12 a(v, v) - F(v)$ over $V$ (Clason). For $-u'' = f$ this is $I(v) = \tfrac12\int v'^2 - \int f v$, the Dirichlet energy minus the work of the load. Setting $\tfrac{d}{dt}I(u + tv)\big|_{t=0} = 0$ for every $v \in H^1_0$ gives back the weak form, and for $u \in C^2$ and continuous $f$ one more integration by parts gives $-u'' = f$ at every point, the Euler–Lagrange equation (ours, check EL1). For the step $f = \operatorname{sign}(s - \tfrac12)$ the weak solution has $u'' = +1$ and $-1$ on the two sides, so $-u'' = f$ holds off $s = \tfrac12$, where $u''$ does not exist. Expanding the square gives, for every $w \in H^1_0$,

$$
I(u + w) - I(u) = \tfrac12 \lVert w' \rVert^2,
$$

so the energy gap is half the squared $H^1_0$ error (ours, check E1; Clason makes the same expansion). For the hat, $I(u) = -\tfrac12$. Dirichlet’s principle is the case $f = 0$ with prescribed boundary values $g$, taken as the trace of some $H^1$ function: the weak solution $u$ of Laplace’s equation minimises $\tfrac12\int|\nabla v|^2$ among all $v \in H^1$ with trace $g$. Such a $v$ is $u + w$ with $w \in H^1_0$, and $\int\nabla u\cdot\nabla w = 0$ because $u$ solves the weak problem, so $\tfrac12\int|\nabla(u + w)|^2 = \tfrac12\int|\nabla u|^2 + \tfrac12\int|\nabla w|^2$ (ours, from Clason’s lift and the expansion above; for $u = s$ on $(0,1)$ see check DP1).

The Ritz method minimises $I$ over $V_h$. For symmetric $a$ this is the Galerkin solution, the best approximation of $u$ in the energy norm $a(v, v)^{1/2}$ (Clason). With the single mode $b\sin(\pi s)$ for the hat, $I = \pi^2 b^2/4 - 2b$ is smallest at $b = 4/\pi^2 \approx 0.405$, where $I \approx -0.405$, a gap of $0.095$ and an error $\lVert (u - u_h)' \rVert = 0.435$. With the first nine sines the gap is $0.020$ and the error $0.201$ (ours, check E2). For the convection operator above, with $\varepsilon > 0$, $a(u, v) = \int(u'v + \varepsilon u'v')$ is not symmetric, so the energy theorem does not apply, while Lax–Milgram still does: $\int v'v = 0$ on $H^1_0$, hence $a(v, v) = \varepsilon\lVert v' \rVert^2$ and $c_1 = \varepsilon$. The quantity $\tfrac12 a(v, v)$ drops the convection term, so minimising $\tfrac12 a(v, v) - F(v)$ solves $-\varepsilon u'' = f$ and not $Lu = f$. For $\varepsilon = 0.1$ and $f = 1$ it gives $u(\tfrac12) = 1.25$ against $0.4933$ for the solution. In one dimension an energy still exists after multiplying the equation by $e^{-s/\varepsilon}$, which gives $-\varepsilon(e^{-s/\varepsilon}u')' = e^{-s/\varepsilon}f$ and the weighted energy $\tfrac\varepsilon2\int e^{-s/\varepsilon}v'^2 - \int e^{-s/\varepsilon}fv$, whose minimiser has $u(\tfrac12) = 0.4933$ (ours, check NS1).

The gap identity needs $w \in H^1_0$, that is, a candidate with the exact boundary values. Take $f = 1$, $u = s(1-s)/2$ and $v = u + ts$, which is wrong by $t$ at $s = 1$. Then $I(v) - I(u) = t(t-1)/2$, which is $-\tfrac18$ at $t = \tfrac12$ while $\lVert (v - u)' \rVert = \tfrac12$: the energy falls below its value at the solution (ours, check E3). Over functions free at the boundary it is not even bounded below, since a constant $v = c$ gives $I = -c$ (ours). A Ritz loss for a network therefore needs the boundary condition, imposed exactly or by a penalty (ours).

**References for this section.**

- C. Clason, *Introduction to Finite Element Methods*, lecture notes, arXiv:1709.08618 (version 2). Text read for the weak derivative and the $|x|$ example, the weak form of a two-point problem and with a variable coefficient in $n$ dimensions, the lift for nonzero Dirichlet data, essential and natural conditions, the Lax–Milgram theorem (Theorem 2.7), the Galerkin and Petrov–Galerkin methods, Galerkin orthogonality, the energy characterisation for symmetric forms, and Ritz–Galerkin best approximation.
- H. Meinlschmidt, *A Primer on Functional Analytic Methods for PDEs*, lecture notes, FAU Erlangen-Nürnberg, summer term 2021. Text read for test functions vanishing on the boundary, uniqueness of the weak derivative, and the Heaviside step having no weak derivative.
- L. Chen, *Sobolev Spaces and Elliptic Equations*, lecture notes (webapps.math.uci.edu/~chenlong). Text read for test functions, their density in $H^1_0$ and the test space, the step and $|x|$ examples, right-hand sides in $H^{-1}$, the delta not in $H^{-1}$ for $n \ge 2$, and point values of $H^1$ functions. Text read for the definition of the delta.
- M. B. Giles and N. A. Pierce, *An introduction to the adjoint approach to design*, Oxford University Computing Laboratory, Numerical Analysis Group, Report no. 00/04, March 2000. Text read for the definition of the adjoint operator, the convection–diffusion example and the table of operators and adjoints (the page image of p. 12 shows $\nabla\cdot(K\nabla u)$ without a minus sign).
- Ours: Dirichlet’s principle with prescribed boundary values (from Clason’s lift and the energy expansion), the flux condition at a coefficient jump, the Neumann test space, the very weak identity with its boundary term, and the convection-operator energy; all checked by script.

## S3. Eigenfunctions and Poincaré constants

**In short.** A function that is zero at both ends of an interval can be large only if its slope is large somewhere, and a single half sine wave has the smallest slope for its size. The Poincaré constant, the largest ratio of size to slope, is therefore $1/\pi$ on $(0, 1)$. On other domains it is $1/\sqrt{\lambda_1}$, where $\lambda_1$ is the lowest eigenvalue of $-\Delta$ with zero boundary values.

We work on $(0, 1)$ with coordinate $s$, the $L^2$ norm $\lVert \cdot \rVert$ and S1’s norm $\lVert v' \rVert$ on $H^1_0(0, 1)$. Here $H^1_0$ is the closure in $H^1$ of the smooth functions that vanish near the boundary (Chen), which needs no boundary condition and is S1’s zero-trace space for a Lipschitz boundary (standard background, not read for this lecture). On $(0, 1)$ its elements are continuous with $v(0) = v(1) = 0$ (S1). S1 uses the Poincaré inequality $\lVert v \rVert \le C_P \lVert v' \rVert$. We show that the best constant is $C_P = 1/\pi$.

### Dirichlet eigenfunctions on $(0, 1)$

The functions $\omega_k(s) = \sqrt{2}\sin(k\pi s)$, $k = 1, 2, \dots$, satisfy $-\omega_k'' = \lambda_k \omega_k$ with $\omega_k(0) = \omega_k(1) = 0$ and $\lambda_k = (k\pi)^2$, the eigenfunctions of $-\mathrm{d}^2/\mathrm{d}s^2$ with zero Dirichlet conditions. They form an orthonormal basis of $L^2(0, 1)$: each has norm 1, any two are orthogonal, and finite combinations approximate every $L^2$ function. So do $\kappa_0 = 1$ and $\kappa_k(s) = \sqrt{2}\cos(k\pi s)$, $k \ge 1$ (Meinlschmidt). For a basis, $\lVert v \rVert^2 = \sum_k (v, \omega_k)^2$ (Parseval, Meinlschmidt).

### The constant $1/\pi$

Let $v \in H^1_0(0, 1)$ with coefficients $\beta_k = (v, \omega_k)$. Since $\kappa_k' = -k\pi\,\omega_k$ and $v$ is absolutely continuous (Meinlschmidt), integration by parts gives

$$
(v', \kappa_k) = k\pi\, \beta_k, \qquad k \ge 1, \qquad\text{and}\qquad (v', \kappa_0) = v(1) - v(0) = 0,
$$

because $v$ vanishes at both ends (ours). Parseval for the cosines applied to $v'$, then for the sines applied to $v$, gives (ours)

$$
\lVert v' \rVert^2 \ =\ \sum_{k \ge 1} (k\pi)^2 \beta_k^2 \ \ge\ \pi^2 \sum_{k \ge 1} \beta_k^2 \ =\ \pi^2 \lVert v \rVert^2 .
$$

Hence $\lVert v \rVert \le \lVert v' \rVert/\pi$. Equality forces $\beta_k = 0$ for $k \ge 2$, so $\lVert v - \beta_1\omega_1 \rVert^2 = \sum_{k \ge 2}\beta_k^2 = 0$: only multiples of $\sin(\pi s)$ attain it, and they do. So $C_P = 1/\pi \approx 0.318$. On $(0, d)$ the substitution $s = x/d$ gives $C_P = d/\pi$ (ours), which grows with the size of the domain. On S1’s $(0, 2)$ it is $2/\pi \approx 0.637$.

For a multiple of $\sin(k\pi s)$, as in S1’s single-mode error, the ratio $\lVert v \rVert/\lVert v' \rVert$ is $1/(k\pi)$, largest at $k = 1$, and S1’s bound $\lVert f \rVert_{H^{-1}} \le C_P \lVert f \rVert$ is an equality for $f = \sin(\pi s)$ (ours). The same constant explains S2’s coercivity counterexample: for $a_\gamma(u, v) = \int u'v' - \gamma\int uv$ with $\gamma \ge 0$ the inequality gives $a_\gamma(v, v) \ge (1 - \gamma/\pi^2)\lVert v' \rVert^2$, so $a_\gamma$ is coercive for $\gamma < \pi^2$ and at $\gamma = \pi^2$ the eigenfunction $\sin(\pi s)$ breaks uniqueness (ours).

### The Poincaré–Wirtinger inequality for free ends

Without the boundary condition the inequality fails, since $v = 1$ has $v' = 0$: the constant $\kappa_0$ is the eigenfunction for zero Neumann conditions with eigenvalue 0. Subtracting the mean $\bar v = \int_0^1 v$ removes it. For $v \in H^1(0, 1)$ let $\eta_k = (v, \kappa_k)$, so that $\eta_0 = \bar v$. Integration by parts against $\omega_k$, which vanishes at both ends, gives $(v', \omega_k) = -k\pi \eta_k$ with no condition on $v(0)$ or $v(1)$ (ours). Parseval for both bases, applied to $v'$ and to $v - \bar v = \sum_{k \ge 1} \eta_k \kappa_k$, gives the Poincaré–Wirtinger inequality (ours)

$$
\lVert v - \bar v \rVert \le \frac{1}{\pi} \lVert v' \rVert ,
$$

with equality for $\cos(\pi s)$. The cosines satisfy $-\kappa_k'' = (k\pi)^2 \kappa_k$ with $\kappa_k'(0) = \kappa_k'(1) = 0$, and the constant comes from the first nonzero Neumann eigenvalue, again $\pi^2$.

### Other domains

Let $\Omega \subset \mathbb{R}^n$ be bounded and open, with no condition on its boundary. A symmetric matrix has an orthonormal basis of eigenvectors, and so does $-\Delta$ with zero Dirichlet values, which is symmetric (S2, for $-u''$), once its solution operator $f \mapsto u$ is compact (Meinlschmidt). The result is eigenfunctions $\zeta_k \in H^1_0(\Omega)$ that form an orthonormal basis of $L^2(\Omega)$, with eigenvalues $0 < \lambda_1 \le \lambda_2 \le \dots$. Each satisfies $(\nabla \zeta_k, \nabla v) = \lambda_k (\zeta_k, v)$ for all $v \in H^1_0$, so the $\zeta_k/\sqrt{\lambda_k}$ are orthonormal for $(\nabla u, \nabla v)$, and with $\beta_k = (v, \zeta_k)$

$$
\bigl(\nabla v,\ \nabla\zeta_k/\sqrt{\lambda_k}\bigr) = \sqrt{\lambda_k}\,\beta_k .
$$

Bessel’s inequality, that squared coefficients of an orthonormal family sum to at most $\lVert w \rVert^2$ (from $0 \le \lVert w - \text{partial sum}\rVert^2$, ours), now gives $\lVert \nabla v \rVert^2 \ge \sum_k \lambda_k \beta_k^2 \ge \lambda_1 \sum_k \beta_k^2 = \lambda_1 \lVert v \rVert^2$, the last step by Parseval. So $C_P = 1/\sqrt{\lambda_1}$, attained by $\zeta_1$ (ours).

For free boundary values, with the mean $\bar v = |\Omega|^{-1}\int_\Omega v$, the constant of $\lVert v - \bar v \rVert \le C\lVert \nabla v \rVert$ is $1/\sqrt{\mu_2}$ on a bounded connected domain with a Lipschitz boundary, where $0 = \mu_1 < \mu_2 \le \dots$ are the Neumann eigenvalues and $\mu_1 = 0$ belongs to the constants that the mean removes (standard background, not read for this lecture). Connectedness is needed: on two disjoint intervals of equal length, $+1$ on one and $-1$ on the other has mean zero and zero gradient.

Two values (standard background, not read for this lecture; numbers checked by script). On the unit square, $\sin(\pi x)\sin(\pi y)$ is the first eigenfunction, $\lambda_1 = 2\pi^2$ and $C_P = 1/(\sqrt{2}\pi) \approx 0.225$. On a disc of radius $R$ (pn1’s tube cross-section), $\lambda_1 = (j_{0,1}/R)^2$ with $j_{0,1} \approx 2.405$ the first zero of the Bessel function $J_0$, so $C_P = R/j_{0,1} \approx 0.416\,R$.

**References for this section.**

- H. Meinlschmidt, *A Primer on Functional Analytic Methods for PDEs*, lecture notes, FAU Erlangen-Nürnberg, summer term 2021. Text read for orthonormal bases and Parseval’s identity (Proposition 5.12), the sine and cosine bases of $L^2(0, \pi)$ (his cosine constant at $k = 0$ should be $1/\sqrt{\pi}$), the absolutely continuous representative in one dimension (Lemma 7.8), the Poincaré inequality on a slab with its constant, which is $2d$ for these norms (Proposition 7.10), the mean-zero inequality on connected domains (Lemma 7.4, Proposition 7.22), and the eigenfunction expansion of the solution operator on a bounded domain (Lemma 8.5; his eigenvalues are the reciprocals of the $\lambda_k$ used here) with the example $-u''$ on $(0, \pi)$. Text read for the formulas in these passages.
- L. Chen, *Sobolev Spaces and Elliptic Equations*, lecture notes (webapps.math.uci.edu/~chenlong). Text read for $H^1_0$ as a closure of smooth functions.
- C. Clason, *Introduction to Finite Element Methods*, lecture notes, arXiv:1709.08618 (version 2). Text read for the Poincaré inequality with an unspecified constant and for the zero-trace definition of $H^1_0$.
- Standard background, not read for this lecture: closure and zero-trace definitions of $H^1_0$ agree for a Lipschitz boundary (cited by Clason to Evans, *Partial Differential Equations*, section 5.5), the Neumann eigenvalue as the Poincaré–Wirtinger constant on general domains, and the first Dirichlet eigenvalues of the square and the disc (the numbers are ours, by script).
- Ours: the rescaled eigenpairs, the proof of $C_P = 1/\pi$ and of the Poincaré–Wirtinger constant on $(0, 1)$, the scaling $d/\pi$, the equality cases, the coercivity range, Bessel’s inequality in the gradient inner product, and $C_P = 1/\sqrt{\lambda_1}$ from Meinlschmidt’s expansion; all checked by script.

## S4. Well-posedness and boundary conditions

**In short.** A problem is well-posed when a solution exists, is unique, and changes little when the data change little, each measured in stated norms. Boundary conditions decide all three. A residual loss that omits them or states them wrongly has zero loss on a whole family of functions, on one wrong function, or on none, and with one condition too many the loss stays positive.

We use S1’s norms and S2’s weak problems. The one-dimensional examples are on $(0, 1)$ with coordinate $s$ and the load $f = \pi^2\sin(\pi s)$, whose solution of $-u'' = f$ with $u(0) = u(1) = 0$ is $\sin(\pi s)$.

### Hadamard’s three conditions

A problem takes data (a source, boundary values, initial values) to a solution. It is called well-posed, after Hadamard, if (i) a solution exists for every admissible datum, (ii) it is unique, and (iii) it depends continuously on the data (standard background, not read for this lecture). Condition (iii) needs a norm on the data space $Y$ and one on the solution space $X$, and a problem can be well-posed for one pair of norms and ill-posed for another. When (i) and (ii) hold for a linear problem, the solution map is linear, and a linear map is continuous if and only if it is bounded (Meinlschmidt). Condition (iii) then says that a constant $C$ exists with $\lVert u_1 - u_2 \rVert_X \le C \lVert F_1 - F_2 \rVert_Y$ for any two data and their solutions, a Lipschitz bound. S5 calls such a bound a stability estimate. If the problem is a bounded linear map $A : X \to Y$ between Banach spaces, existence and uniqueness say that $A$ is bijective, and its inverse is then bounded (Meinlschmidt, Theorem 4.9, text read), so (iii) follows. For such problems a failure of (iii) comes with a failure of (i) or (ii), and in both examples below existence fails as well (ours).

### Two ill-posed problems

The Cauchy problem for Laplace’s equation (here: data on one edge, not an initial-value problem) prescribes a value and a normal derivative on one edge and nothing elsewhere. On S1’s half-strip, $x$ periodic on $(0, 2\pi)$ and $y > 0$, take $u_{xx} + u_{yy} = 0$ with $u(x, 0) = 0$ and $u_y(x, 0) = \sin(kx)/k$ for an integer $k \ge 1$. The solution is (ours)

$$
u(x, y) = \frac{\sin(kx)\sinh(ky)}{k^2}.
$$

The data have amplitude $1/k$, and at $y = 1$ the solution has amplitude $\sinh(k)/k^2$, which is about $e^k/(2k^2)$ for large $k$. For $k = 1$, $10$, and $20$ the data are $1$, $0.1$, and $0.05$ and the solution $1.18$, $110$, and $6.1 \times 10^5$ (ours). Data that tend to zero give solutions that blow up, so condition (iii) fails in $L^2(0, 2\pi)$ at every height $y > 0$. No Sobolev norm of the data repairs it: the $H^j$ norm of the data (the square root of the sum of the squared $L^2$ norms of the derivatives up to order $j$, so S1’s $H^1$ is $j = 1$) is of order $k^{j-1}$, a power of $k$, while the solution grows exponentially, so the ratio is unbounded for every $j$ (ours). A norm that weights mode $k$ by $e^{ak}$ does repair it, but only for heights $y \le a$, where the ratio $\sinh(ky)e^{-ak}/k$ stays below $1/(2k)$, and it admits only very smooth data. Restrictions of this kind, an a priori bound on the solution, are what conditional stability uses (S5).

Existence fails too, even for infinitely smooth data. Take $u(x, 0) = 0$ and $u_y(x, 0) = \sum_k e^{-\sqrt{k}}\sin(kx)/k$, whose coefficients decay faster than every power of $k$. Suppose a solution exists that is twice continuously differentiable up to $y = 0$ and periodic in $x$. Its Fourier coefficient $\hat u_k(y) = \frac1\pi\int_0^{2\pi} u\sin(kx)\,dx$ obeys $\hat u_k'' = k^2\hat u_k$ (integrate $u_{yy} = -u_{xx}$ against $\sin(kx)$ twice by parts in $x$, the boundary terms cancel by periodicity), with $\hat u_k(0) = 0$ and $\hat u_k'(0) = e^{-\sqrt k}/k$. Hence $\hat u_k(y) = \sinh(ky)\,e^{-\sqrt k}/k^2$. At $y = 0.1$ these are $1.5 \times 10^3$ for $k = 400$ and $2.5 \times 10^{45}$ for $k = 1600$, and for every $y > 0$ they grow without bound. Coefficients of a function in $L^2(0, 2\pi)$ are square-summable, so no such solution exists (ours). With one condition at $y = 0$, $u(x, 0) = \sin(kx)/k$, and the requirement that $u$ stay bounded as $y \to \infty$, the same equation gives $u = \sin(kx)e^{-ky}/k$, which decays (ours). The two problems have the same number of conditions, imposed in different places.

The heat equation $\partial_\tau u = \partial_s^2 u$ on $(0, 1)$ with $u(0, \tau) = u(1, \tau) = 0$ and initial condition $u(\cdot, 0) = u_0$ is well-posed forwards in time for $u_0 \in L^2(0, 1)$. In S3’s sine basis the coefficients $\beta_k(\tau) = (u(\tau), \omega_k)$ obey $\beta_k' = (\partial_s^2 u, \omega_k) = (u, \omega_k'') = -\lambda_k\beta_k$ with $\lambda_k = (k\pi)^2$ (integrate by parts twice, the boundary terms vanish because $u$ and $\omega_k$ do), so $\beta_k(\tau) = e^{-\lambda_k \tau}\beta_k(0)$ with $\beta_k(0) = (u_0, \omega_k)$ (ours). Parseval gives $\lVert u(\tau) \rVert \le e^{-\pi^2 \tau}\lVert u_0 \rVert$, with equality for $\omega_1$ (ours). Backwards, from a given $u(\cdot, T)$ to $u_0$, the factor becomes $e^{\lambda_k T}$. For $T = 0.1$ it is $2.68$, $7.2 \times 10^3$, $5.2 \times 10^{10}$, and $7 \times 10^{42}$ for $k = 1$, $3$, $5$, and $10$, so an error of $10^{-8}$ in mode 5 of the final state becomes about $500$ in the initial state. Uniqueness holds, since $u(\cdot, T) = 0$ forces every $\beta_k(0) = 0$. Continuous dependence in $L^2$ fails, and so does existence: the final coefficients $\beta_k(T) = 1/k$ are square-summable, but they would need $\beta_k(0) = e^{\lambda_k T}/k$, which are not (ours). Giles and Pierce make the matching remark for adjoints: the adjoint of a parabolic operator is well-posed only when started from data at the final time and run backwards (text read). S6 treats evolution problems.

### Well-posedness of the weak problem

S2’s Lax–Milgram theorem gives all three conditions at once. If $V$ is a Hilbert space, $a$ is bilinear, continuous, and coercive with constant $c_1 > 0$, and $F$ is a bounded linear functional on $V$, then exactly one $u \in V$ solves $a(u, v) = F(v)$ for all $v \in V$, and $\lVert u \rVert_V \le \lVert F \rVert_{V^*}/c_1$ (S2, Clason). The problem is linear, so the difference of two solutions solves the problem with the difference of the data, and $\lVert u_1 - u_2 \rVert_V \le \lVert F_1 - F_2 \rVert_{V^*}/c_1$ (ours). This is condition (iii) with data measured in the dual space $V^*$ and the solution in $V$. For $-u'' = f$ with $u(0) = u(1) = 0$, $V = H^1_0(0, 1)$ with the norm $\lVert v' \rVert$, $c_1 = 1$ (S2) and $\lVert F \rVert_{H^{-1}} \le \lVert f \rVert/\pi$ for $f \in L^2$ (S1, S3), so $\lVert (u_1 - u_2)' \rVert \le \lVert f_1 - f_2 \rVert/\pi$ (ours). Adding $\sin(k\pi s)$ to $f$ changes $u'$ by $1/(\sqrt{2}k\pi)$ in $L^2$, which is $0.225$ at $k = 1$ (ours).

### Dirichlet, Neumann, Robin, and mixed conditions

For heat conduction a Dirichlet condition prescribes the temperature on the boundary, a Neumann condition the heat flux $\partial_\perp u = \mathbf{o}\cdot\nabla u = g$ through it, with $\mathbf{o}$ the outer unit normal and $g = 0$ for an insulated boundary, and a Robin condition a flux proportional to the difference between an exterior temperature and the inside, $\partial_\perp u = \varkappa(u_{\mathrm{ext}} - u)$ for a transfer coefficient $\varkappa$ (Meinlschmidt, who writes $\theta$ and $\alpha$). That is $\partial_\perp u + \varkappa u = g$ with $g = \varkappa u_{\mathrm{ext}}$. Clason’s existence theorem covers all three on a bounded open $\Omega \subset \mathbb{R}^n$ by Lax–Milgram. For $-\Delta u = f$ it gives a unique solution with homogeneous Dirichlet data, while its Neumann case assumes an added zero-order term $c\,u$ with $c$ bounded below by a positive constant, which $-\Delta$ alone does not have (Clason, read with the first-order coefficients set to zero). In one dimension the outward derivative $\partial_\perp u$ is $-u'(0)$ at $s = 0$ and $u'(1)$ at $s = 1$. In $n$ dimensions the boundary terms of the weak form come from Green’s first formula, the multi-dimensional counterpart of this integration by parts, which moves $\nabla$ from $u$ onto the test function at the price of the integral over $\partial\Omega$ of $\partial_\perp u$ times the test function (standard background, not read for this lecture; Chen’s text names a generalized Gauss theorem for $v \in H^1(\Omega)$ at p123, text read for the name only). The Dirichlet case is S2’s problem above, and nonzero values reduce to it by S2’s lift.

**Neumann conditions.** Take $-u'' = f$ on $(0, 1)$ with $-u'(0) = g_0$ and $u'(1) = g_1$. Integration by parts against any $v \in H^1(0, 1)$ gives the weak form on $V = H^1(0, 1)$ (ours, Clason states it in $n$ dimensions):

$$
\int_0^1 u'v' = \int_0^1 f v + g_0\, v(0) + g_1\, v(1) \qquad \text{for all } v \in H^1(0, 1).
$$

The right side is a bounded functional on $H^1$, since $\lvert v(0) \rvert, \lvert v(1) \rvert \le \sqrt2\,\lVert v \rVert_{H^1}$ (ours). The test function $v = 1$ gives the compatibility condition $\int_0^1 f + g_0 + g_1 = 0$: the source must balance the flux through the ends, and without this no solution exists (ours). For $f = \pi^2\sin(\pi s)$, $\int f = 2\pi$, and the fluxes of $\sin(\pi s)$, $g_0 = g_1 = -\pi$, satisfy it, while insulated ends $g_0 = g_1 = 0$ do not (ours). Uniqueness fails as well: with $u$, every $u + \Xi_0$ for a constant $\Xi_0$ is a solution. The constants form the null space of $-d^2/ds^2$ with zero Neumann ends, and the constant $\kappa_0 = 1$ is S3’s eigenfunction of eigenvalue $0$ (the $\mu_1 = 0$ of S3’s general-domain ordering) (ours). Both defects are removed together. On the mean-zero functions of $H^1(0, 1)$, S3’s Poincaré–Wirtinger inequality gives $\lVert v' \rVert^2 \ge \frac{\pi^2}{1 + \pi^2}\lVert v \rVert_{H^1}^2$, so Lax–Milgram applies there with $c_1 = \pi^2/(1 + \pi^2) \approx 0.908$ (ours). If the data are compatible, $F$ vanishes on constants, and the mean-zero solution then satisfies the weak form for every $v \in H^1$, since $v$ is its mean plus a mean-zero function and both sides vanish on constants (ours). The Neumann problem is therefore well-posed for compatible data once the constant is fixed, for example by prescribing the mean. Chen poses it on the quotient space $H^1/\mathbb{R}$, in which functions that differ by a constant are identified (text read). That the problem is solvable exactly for data orthogonal to the constants, and that $H^1/\mathbb{R}$ carries the norm of the derivative alone, are standard facts on the range of a symmetric operator being orthogonal to its null space and on the quotient norm (standard background, not read for this lecture; Chen p93 states the case of the seminorm being a norm on the quotient by polynomials of degree $k$, here $k = 0$, text read). On a domain $\Omega$ the same test gives $\int_\Omega f + \int_{\partial\Omega} g = 0$ (ours), and the mean-zero bound needs S3’s conditions: bounded, connected, with a Lipschitz boundary.

**Robin conditions.** Take $\partial_\perp u + \varkappa u = g$ with a constant $\varkappa > 0$, that is $-u'(0) + \varkappa u(0) = g_0$ and $u'(1) + \varkappa u(1) = g_1$. The weak form on $H^1(0, 1)$ is

$$
a_\varkappa(u, v) = \int_0^1 u'v' + \varkappa\,\bigl(u(0)v(0) + u(1)v(1)\bigr) = \int_0^1 f v + g_0\, v(0) + g_1\, v(1)
$$

(ours, Clason’s form in $n$ dimensions). It is continuous, $\lvert a_\varkappa(u, v) \rvert \le (1 + 4\varkappa)\lVert u \rVert_{H^1}\lVert v \rVert_{H^1}$ by the same point-value bound (ours), and coercive: $v(s) = v(0) + \int_0^s v'$ gives $v(s)^2 \le 2v(0)^2 + 2s\lVert v' \rVert^2$, hence $\lVert v \rVert^2 \le 2v(0)^2 + \lVert v' \rVert^2$ and $a_\varkappa(v, v) \ge \tfrac12\min(1, \varkappa)\lVert v \rVert_{H^1}^2$ (ours). Clason’s theorem covers Robin conditions with a coefficient bounded below by a positive constant, without a zero-order term (text read). For our $f$ with $g_0 = g_1 = 0$ the solution is $u = \sin(\pi s) + \pi/\varkappa$ (ours). It tends to the Dirichlet solution as $\varkappa \to \infty$ and grows like $\pi/\varkappa$ as $\varkappa \to 0^+$, because the limiting Neumann problem has incompatible data. The best coercivity constant tends to zero with $\varkappa$ (it is at most $2\varkappa$, from $v = 1$), and the bound $\lVert u \rVert_{H^1} \le \lVert F \rVert_{(H^1)^*}/c_1$ grows as $\varkappa$ decreases.

**Mixed conditions.** A Dirichlet condition on part of the boundary and a Neumann condition on the rest, as in S2’s $u(0) = 0$, $u'(1) = g_N$ (here $g$), is posed on $V = \{v \in H^1(0, 1) : v(0) = 0\}$, with the weak form $\int_0^1 u'v' = \int_0^1 f v + g\,v(1)$ for all $v \in V$. One Dirichlet end suffices: $v(s)^2 \le s\lVert v' \rVert^2$ gives $\lVert v \rVert^2 \le \tfrac12\lVert v' \rVert^2$ and $a(v, v) \ge \tfrac23\lVert v \rVert_{H^1}^2$ (ours). The best constants are sharper. In $\lVert v \rVert^2 \le C^2\lVert v' \rVert^2$ the best $C^2$ is $4/\pi^2 = 0.405$ (attained by $\sin(\pi s/2)$, eigenvalue $\pi^2/4$), so $2/\pi = 0.637$ is the best unsquared constant $C$ in $\lVert v \rVert \le C\lVert v' \rVert$, and the best coercivity constant is $\pi^2/(\pi^2 + 4) = 0.712$ (ours). In $n$ dimensions, on a bounded connected domain with a Lipschitz boundary, a Dirichlet part of positive surface measure suffices (standard background, not read for this lecture). For first-order transport equations the count is different, a condition where the flow enters and none where it leaves, derived from characteristics in S7.

### Missing and wrong boundary conditions in a residual loss

A PINN loss adds boundary terms to a residual term. If the residual is measured over the whole interval, the functions with zero loss are the solutions of the problem the loss states, which need not be the problem intended. With finitely many collocation points the zero set is larger still (S2). Take our $f$ and unit weights. Every function

$$
v = \sin(\pi s) + \Xi_0 + \Xi_1 s
$$

satisfies $-v'' = f$, so with no boundary term the loss is zero on this two-parameter family, and the error $\lVert \Xi_0 + \Xi_1 s \rVert$ can be as large as we like (ours). With the Neumann terms $(-v'(0) + \pi)^2 + (v'(1) + \pi)^2$ the family shrinks to $\sin(\pi s) + \Xi_0$ with $L^2$ error $|\Xi_0|$, the free eigenvalue-zero mode above. Which member a trained network returns is then set by the initialisation and the optimiser, not by the loss (ours). With the two Dirichlet terms the zero set is the single function $\sin(\pi s)$. A wrong condition gives a single wrong answer: with $u(1) = 0.1$ in place of $0$, the zero-loss function is $\sin(\pi s) + 0.1 s$, with error $0.0577$ in $L^2$ and $0.1$ in slope (ours). One condition too many leaves no zero-loss function when the residual is measured over the whole interval. If $u'(0) = 0$ is added to both Dirichlet values, these force $\Xi_0 = \Xi_1 = 0$, and then $u'(0) = \pi \ne 0$. Within the zero-residual family the three boundary terms are at least $\pi^2/3 \approx 3.29$, reached at $\Xi_0 = \pi/3$ and $\Xi_1 = -2\pi/3$. That number is not the floor of the loss: the full loss $\mathcal{L}(v) = \int_0^1 (-v'' - f)^2 + v(0)^2 + v(1)^2 + v'(0)^2$ also lets the residual be nonzero, and its unique minimiser has $v(0) = -v(1) = v'(0) = 3\pi/10$ and loss $0.3\pi^2 \approx 2.96$, still positive (ours). Before any stability estimate of S5 can turn a small loss into a small error, the loss must state a well-posed problem.

### Inverse problems

An inverse problem infers missing inputs, such as a coefficient, a source, or initial or boundary values, from measurements of the solution. The backward heat problem is one: it recovers an earlier state from a later one. In the unique continuation problem of pn1 the solution is known on a subdomain and nothing is given on the boundary. The known values fix both $u$ and its normal derivative on the edge of the subdomain, which are Cauchy data as in the Laplace example (ours). Such problems often keep uniqueness and lose condition (iii) (standard background, not read for this lecture). What can still be proved is a conditional stability estimate, valid for solutions that obey an a priori bound (S5). The classical way to compute the gradient of a data misfit with respect to the unknown inputs is the adjoint method (S9).

**References for this section.**

- C. Clason, *Introduction to Finite Element Methods*, lecture notes, arXiv:1709.08618 (version 2). Text read for the Lax–Milgram theorem (Theorem 2.7) and its bound, the Neumann and Robin weak forms on $H^1$, and the existence theorem for the Dirichlet, Neumann, and Robin problems with its sign conditions on the zero-order and Robin coefficients.
- H. Meinlschmidt, *A Primer on Functional Analytic Methods for PDEs*, lecture notes, FAU Erlangen-Nürnberg, summer term 2021. Text read for the physical meaning of Dirichlet, Neumann, and Robin conditions in heat conduction, for the equivalence of boundedness and continuity of linear operators (Theorem 2.1), and for the bounded inverse theorem (Theorem 4.9).
- L. Chen, *Sobolev Spaces and Elliptic Equations*, lecture notes (webapps.math.uci.edu/~chenlong). Text read for the trial and test spaces of the homogeneous Neumann problem, $H^1/\mathbb{R}$ and $H^1$. Text read for the formulas.
- M. B. Giles and N. A. Pierce, *An introduction to the adjoint approach to design*, Flow, Turbulence and Combustion 65 (2000), 393–415, the journal version of S2’s Oxford report 00/04 (same title and section structure; the convection–diffusion example, the table of operators and adjoints, and the sentence on the parabolic adjoint agree in both, checked against the page images). Text read for the remark that the adjoint of a parabolic operator is well-posed only backwards in time.
- Standard background, not read for this lecture: Hadamard’s definition of well-posedness (no held text states it), Green’s first formula, the solvability of the Neumann problem exactly for data orthogonal to the constants and the norm of $H^1/\mathbb{R}$, the positive-measure condition for a Dirichlet part in $n$ dimensions, and the typical loss of continuous dependence in inverse problems.
- Ours: the Laplace Cauchy example, its growth and non-existence for smooth data, the decaying one-sided problem, the heat equation by modes with the forward and backward factors, continuous dependence from Lax–Milgram, the one-dimensional Neumann, Robin, and mixed weak forms with their coercivity constants and the compatibility condition, the Robin example, and the zero-residual families and the full-loss minimum of the PINN example; all checked by script.

## S5. Stability estimates

**In short.** A small residual implies a small error only when the equation is stable, that is, when error ≤ C × residual holds in norms that suit the equation. The constant C depends on the coefficients, the domain, and the norms, can be very large near a resonance or under strong convection, and for problems such as S4’s Laplace Cauchy problem exists only under an extra a priori bound on the solution.

Let $u$ solve a linear problem $Lu = f$ in $\Omega$ with $u = g$ on $\partial\Omega$, and let $\tilde u$ be an approximation, such as a trained network. Because $L$ is linear, the error $e = \tilde u - u$ and the residual $r = L\tilde u - f$ satisfy the error equation (ours)

$$
L e = r \ \text{ in } \Omega, \qquad e = \tilde u - g \ \text{ on } \partial\Omega .
$$

The boundary values of $e$ are the boundary residual. Whether $e$ is small when $r$ is small is a property of the problem, not of the way $\tilde u$ was found.

### Stability estimates and bounded inverses

A stability estimate is a bound $\lVert e \rVert_X \le C \lVert r \rVert_Y$ for every $e$ in the solution space $X$, with the residual in a data space $Y$ (S4). For a linear $L$ it says that $L$ is bounded below, $\lVert Lv \rVert_Y \ge \lVert v \rVert_X / C$, so $L$ is injective and its inverse, on the range of $L$, has norm at most $C$. Conversely, a bijection with a bounded inverse satisfies the estimate with the smallest constant $C = \lVert L^{-1} \rVert$ (ours). Between Banach spaces a bounded linear bijection has a bounded inverse automatically (S4, Meinlschmidt), but only in a pair of spaces where $L$ is bounded, such as $H^1_0$ and $H^{-1}$, not $L^2$ against $L^2$, where a second derivative is unbounded and the constants below bound $L^{-1}$ directly (ours).

For a weak problem $a(u, v) = F(v)$ on a trial space $U$ and a test space $V$, write $Au$ for the functional $v \mapsto a(u, v)$. By S1’s dual norm, $\lVert Au \rVert_{V^*} = \sup_{v \ne 0} a(u, v)/\lVert v \rVert_V$, so $A$ bounded below with $C = 1/c_1$ is the inf-sup condition (i) below (ours). For Hilbert spaces $U$ and $V$, Clason’s Banach–Nečas–Babuška theorem (Theorem 8.1) reads: for a continuous bilinear form $a$ on $U \times V$ and a bounded linear functional $F$ on $V$, if (i) $\inf_{u \ne 0}\sup_{v \ne 0} a(u, v)/(\lVert u \rVert_U \lVert v \rVert_V) \ge c_1 > 0$ and (iii) the only $v \in V$ with $a(u, v) = 0$ for every $u \in U$ is $v = 0$, then exactly one $u \in U$ solves the problem, and $\lVert u \rVert_U \le \lVert F \rVert_{V^*}/c_1$. Condition (i) gives uniqueness and the bound, the injectivity condition (iii) existence (Clason, text read; his (ii) is continuity). If $\tilde u$ meets the boundary condition exactly, so that $e \in U$, then $a(e, v) = \langle r, v \rangle$, the value of the functional $r$ at $v$ (the integral $(r, v)$ when $r$ is a function), and $\lVert e \rVert_U \le \lVert r \rVert_{V^*}/c_1$, with the residual in the dual space of the test space (ours). For $U = V$, coercivity implies (i) with the same constant, since $\sup_v a(u, v)/\lVert v \rVert \ge a(u, u)/\lVert u \rVert \ge c_1 \lVert u \rVert$, and (iii), which gives back S2’s Lax–Milgram theorem (Clason, text read, with the one-line inequality ours).

Coercivity is sufficient, not necessary. S3’s form $a_\gamma(u, v) = \int_0^1 u'v' - \gamma\int_0^1 uv$ on $H^1_0(0, 1)$, normed by $\lVert v' \rVert$, with $\gamma = 20 > \pi^2$ has $a_\gamma(\sin \pi s, \sin \pi s) = (\pi^2 - 20)/2 < 0$. In the sine basis scaled to unit norm it is diagonal with entries $1 - \gamma/(k\pi)^2$, so its inf-sup constant is the smallest entry in modulus, $0.493$, at $k = 2$. For a symmetric form (iii) is (i) with $u$ and $v$ exchanged, so the problem is stable, with $L^2$ constant $1/\min_k \lvert (k\pi)^2 - \gamma \rvert = 0.099$, as for every $\gamma \ge 0$ other than $(k\pi)^2$ (ours).

### Matching norms for the Poisson problem

For $-e'' = r$ on $(0, 1)$ with $e(0) = e(1) = 0$, S1 showed $\lVert e' \rVert = \lVert r \rVert_{H^{-1}}$: $-\mathrm{d}^2/\mathrm{d}s^2$ is an isometry from $H^1_0(0, 1)$, normed by $\lVert v' \rVert$, onto $H^{-1}$, and $C = 1$ (S1). S3’s Poincaré inequality gives the other pairs. In $L^2$ against $L^2$,

$$
\lVert e \rVert \le C_P \lVert e' \rVert = C_P \lVert r \rVert_{H^{-1}} \le C_P^2 \lVert r \rVert ,
$$

with $C_P^2 = 1/\pi^2 \approx 0.101$, attained by $\sin(\pi s)$ (ours). The constant carries the size of the domain: $d^2/\pi^2$ on $(0, d)$, $10.1$ on $(0, 10)$, and, with zero boundary values on a bounded domain in $\mathbb{R}^n$, $1/\lambda_1$, with $\lambda_1$ the lowest Dirichlet eigenvalue (S3, ours). In $H^1_0$ against $L^2$, $\lVert e' \rVert \le C_P \lVert r \rVert$. These $L^2$ bounds are reached only by the lowest mode: for $e = \sin(k\pi s)$, $\lVert e' \rVert/\lVert r \rVert = 1/(k\pi)$, so an $L^2$ residual weighs a slope error in mode 10 ten times more heavily than in mode 1 (S1, ours).

If $e(0)$ or $e(1)$ is not zero, write $e = v + e_\partial$ with the linear lift $e_\partial(s) = e(0)(1 - s) + e(1)s$, as in S2. Then $-v'' = r$ with zero end values and $\lvert e_\partial \rvert \le \max(\lvert e(0) \rvert, \lvert e(1) \rvert)$, so $\lVert e \rVert \le \lVert r \rVert/\pi^2 + \max(\lvert e(0) \rvert, \lvert e(1) \rvert)$ (ours). The uniform shift $e = 0.1$, with zero residual, shows that the boundary term cannot be dropped. In two or more dimensions an $H^1$ bound needs the boundary residual in S1’s $H^{1/2}$ norm, which a squared pointwise penalty, an $L^2$ quantity, does not control (S1).

### What the constant depends on

For $-(K e')' = r$ with a coefficient $K(s) \ge K_{\min} > 0$ and zero end values, take $v = e$ in the weak error equation:

$$
K_{\min}\lVert e' \rVert^2 \le a(e, e) = \langle r, e \rangle \le \lVert r \rVert_{H^{-1}}\lVert e' \rVert ,
$$

so $\lVert e' \rVert \le \lVert r \rVert_{H^{-1}}/K_{\min}$ and $\lVert e \rVert \le C_P^2 \lVert r \rVert/K_{\min}$ (ours). A term $c(s)e$ with $c \ge 0$ adds $\int_0^1 c e^2 \ge 0$ to $a(e, e)$ and keeps these constants (ours). In the full $H^1$ norm the coercivity constant is divided by $1 + C_P^2$, since $\lVert v \rVert_{H^1}^2 \le (1 + C_P^2)\lVert v' \rVert^2$ (ours; Meinlschmidt treats the $n$-dimensional case, see the note on the source).

**A reaction term.** For $-e'' - \gamma e = r$ with zero end values and $\gamma < \pi^2$, the sine coefficients satisfy $r_k = ((k\pi)^2 - \gamma)e_k$, so $\lVert e \rVert \le \lVert r \rVert/(\pi^2 - \gamma)$, and for $0 \le \gamma < \pi^2$ also $\lVert e' \rVert \le \lVert r \rVert_{H^{-1}}/(1 - \gamma/\pi^2)$. Both are attained by $\sin(\pi s)$ (ours), and the constant grows without bound as $\gamma$ approaches $\pi^2$:

| $\gamma$ | $0$ | $5$ | $9$ | $9.8$ | $\pi^2(1 - 10^{-4})$ |
|----------|---------:|---------:|---------:|---------:|---------:|
| $1/(\pi^2 - \gamma)$ |    0.101 |    0.205 |     1.15 |     14.4 |     1013 |

At $\gamma = \pi^2$ there is no estimate, because $\sin(\pi s)$ solves the homogeneous problem (S3). The residual gives no warning: at $\gamma = \pi^2(1 - 10^{-4})$ the error $0.1\sin(\pi s)$, of $L^2$ size $0.0707$, has a residual of $L^2$ size $7.0 \times 10^{-5}$ (ours).

**A convection term.** For S2’s operator, $-\varepsilon e'' + e' = r$ with $\varepsilon > 0$ and zero end values, $\int_0^1 e'e = 0$ gives $a(e, e) = \varepsilon\lVert e' \rVert^2$, so $c_1 = \varepsilon$ and $\lVert e' \rVert \le \lVert r \rVert_{H^{-1}}/\varepsilon$ (S2, ours). This constant is the best one, since along $\sin(k\pi s)$ the ratio $\lVert r \rVert_{H^{-1}}/\lVert e' \rVert$ falls towards $\varepsilon$ as $k$ grows, and in $L^2$ against $L^2$ the constant stays below $0.64$ for $\varepsilon = 0.1$, $0.01$, and $0.001$ (both ours, numerical only). First-order transport needs different trial and test spaces, and S7 treats it.

**A monotone nonlinearity.** For $-u'' + u^3 = f$ with exact end values the error solves $-e'' + (\tilde u^2 + \tilde u u + u^2)e = r$, whose coefficient is never negative, so testing with $e$ gives $\lVert e' \rVert \le \lVert r \rVert_{H^{-1}}$ whatever the sizes of $\tilde u$ and $u$ (ours). With $-u^3$ the coefficient enters with the destabilising sign. Testing with $e$ still gives a bound while $\tilde u^2 + \tilde u u + u^2 < \pi^2$ everywhere, with a constant that grows with the sizes. For larger sizes there may be none: $-u'' = u^3$ with zero end values has a nonzero solution besides $u = 0$, with $u'(0) = 9.72$ and maximum $3.71$, so a zero residual allows a nonzero error, and near the constant state $u = \pi/\sqrt3$ the ratio $\lVert e' \rVert/\lVert r \rVert_{H^{-1}}$ is unbounded (ours).

For the heat equation with a residual, S6 derives an energy estimate whose constant does not grow with the final time.

### Conditional stability

S4’s Laplace Cauchy problem has no stability estimate in the usual norms: on S1’s half-strip, data of size $1/k$ produce solutions of size $\sinh(ky)/k^2$ (S4). What remains is a conditional estimate, valid only for errors that obey an a priori bound, an assumed bound on the unknown solution or error that does not come from the data. Let $e$ be harmonic (a solution of Laplace’s equation) for $0 < y < 1$, $2\pi$-periodic in $x$, with $e(x, 0) = 0$ and $e_y(x, 0) = \sum_{k \ge 1} \hat e_k'(0) \sin(kx)$, so the interior residual is zero and only the normal derivative carries a data error. As in S4, the sine coefficients of $e$ are $\hat e_k(y) = \hat e_k'(0)\sinh(ky)/k$. From $\sinh(ky) \le \exp(ky)/2$ and $\sinh(k) \ge \exp(k)(1 - \exp(-2))/2$ for $k \ge 1$, each mode obeys $\lvert \hat e_k(y) \rvert \le C_y \lvert \hat e_k'(0) \rvert^{1-y}\lvert \hat e_k(1) \rvert^{y}$ with $C_y = 2^{y-1}(1 - \exp(-2))^{-y}$, and Hölder’s inequality for sums, with exponents $1/(1-y)$ and $1/y$, and Parseval’s identity on $(0, 2\pi)$, whose factor $\pi$ cancels, give (ours)

$$
\lVert e(\cdot, y) \rVert \le C_y\,\lVert e_y(\cdot, 0) \rVert^{1-y}\,\lVert e(\cdot, 1) \rVert^{y}, \qquad 0 < y < 1 .
$$

An a priori bound $\lVert e(\cdot, 1) \rVert \le B$ turns this into a power of the data error, a Hölder-type estimate (a power law, not Hölder’s inequality). In general a conditional estimate bounds the error of every solution allowed by the a priori bound by a modulus of stability, a function of the data error $\xi$ that tends to $0$ with $\xi$: $C B^{1-\nu}\xi^{\nu}$ with $0 < \nu < 1$ for Hölder stability, $C B \lvert \ln \xi \rvert^{-\nu}$ with $\nu > 0$ and small $\xi$ for logarithmic stability, and $C\xi$ for the stable problems above (standard background, not read for this lecture). The display is the Hölder case with $\xi = \lVert e_y(\cdot, 0) \rVert$ and $\nu = 1 - y$ (ours). Its best constant is $\sinh(y)/\sinh(1)^{y}$, attained by $k = 1$: $0.481$ at $y = 1/2$ (where $C_y = 0.761$) and $0.888$ at $y = 0.9$. With it, a data error of $10^{-8}$ and $B = 1$ bound the error by $4.81 \times 10^{-5}$ at $y = 1/2$ and by $0.141$ at $y = 0.9$, where the data error carries the exponent $0.1$ (ours). Without $B$ the ratio is unbounded, $551$ for $k = 20$ at $y = 1/2$ (ours, from S4’s formula).

The exponent of the data error tends to 0 towards the edge without data. For unique continuation on general domains, interior estimates are of Hölder type and rest on a three-balls inequality (the norm on a ball is at most a constant times a product of powers, adding up to 1, of the norms on a smaller and a larger concentric ball), while estimates up to the part of the boundary without data are in general only logarithmic, with Carleman estimates as the usual tool (standard background, not read for this lecture). With $\nu = 1/2$ (illustrative) and $B = 1$, a data error of $10^{-8}$ gives the Hölder modulus $10^{-4}$ but the logarithmic modulus $\lvert \ln 10^{-8} \rvert^{-1/2} = 0.233$, each up to its constant (ours). pn1 discusses the published results of this kind for PINNs.

### Small loss and small error

A PINN loss is a mean of squared residuals at collocation points, an estimate of $\lVert r \rVert^2/\lvert\Omega\rvert$ (S1), plus boundary terms. It controls the error only through $C$, in the pair of norms $C$ belongs to. A bound error ≤ C × a residual computed from $\tilde u$ is an a posteriori error estimate. Finite element texts call a bound in terms of the unknown exact solution an a priori estimate (Clason, text read), which differs from the a priori bound of the previous subsection. For an $L^2$ residual norm (not loss) of $10^{-3}$ and exact boundary values, except in the last row, where only the boundary datum is in error, this section and S6 give (ours):

| Problem | Bound on the error |
|----|----|
| $-e'' = r$ on $(0, 1)$ | $\lVert e \rVert \le 1.02 \times 10^{-4}$, $\lVert e' \rVert \le 3.19 \times 10^{-4}$ |
| $-e'' = r$ on $(0, 10)$ | $\lVert e \rVert \le 1.02 \times 10^{-2}$ |
| $-e'' - 9.8\,e = r$ | $\lVert e \rVert \le 1.44 \times 10^{-2}$ |
| $-e'' - \pi^2(1 - 10^{-4})\,e = r$ | $\lVert e \rVert \le 1.02$ |
| $-0.01\,e'' + e' = r$ | $\lVert e' \rVert \le 3.19 \times 10^{-2}$ |
| heat equation (S6), residual at most $10^{-3}$ at every time, $e(\cdot, 0) = 0$ | $\lVert e(T) \rVert \le 1.02 \times 10^{-4}$ for every $T$ |
| Laplace Cauchy problem, data error $10^{-3}$, $B = 1$ | $\lVert e(\cdot, 1/2) \rVert \le 1.53 \times 10^{-2}$ |

On $(0, 10)$ the same loss would mean a residual $\sqrt{10}$ times larger (S1). The same residual allows errors four orders of magnitude apart, and near resonance an error of order one. Training does not change $C$. A training loss certifies a small error only together with a known $C$, an exact or separately controlled boundary residual, and, for problems like the Laplace Cauchy problem, an a priori bound.

**References for this section.**

- C. Clason, *Introduction to Finite Element Methods*, lecture notes, arXiv:1709.08618 (version 2). Text read for the Banach–Nečas–Babuška theorem (Theorem 8.1) with its inf-sup and injectivity conditions and its bound, the proof steps in which the inf-sup condition gives uniqueness and the bound and the injectivity condition gives existence, the remark that coercivity on a single Hilbert space implies both conditions, and the use of “a priori” and “a posteriori” for finite element error estimates.
- H. Meinlschmidt, *A Primer on Functional Analytic Methods for PDEs*, lecture notes, FAU Erlangen-Nürnberg, summer term 2021. Text read for the bounded inverse theorem (Theorem 4.9, as in S4) and for the coercivity constant of a uniformly elliptic operator in the full $H^1$ norm from the ellipticity and Poincaré constants (in the proof of Theorem 8.4). Text read for the displays. Note on the source: the proof prints the factor $C_P + 1$, with $C_P$ the constant of the unsquared Poincaré inequality, where $1 + C_P^2$ is correct. With the best constant $C_P$, the printed factor is valid only when $C_P \le 1$. On $(0, 10)$, where $C_P = 10/\pi$, the function $\sin(\pi s/10)$ gives $\lVert v \rVert_{H^1}^2/\lVert v' \rVert^2 = 11.13$ against the printed $4.18$ (ours).
- Standard background, not read for this lecture: the general form of Hölder and logarithmic moduli of conditional stability, the three-balls inequality, Hölder-type interior and logarithmic global estimates for unique continuation, and Carleman estimates. No held text states them.
- Ours: the error equation, the bounded-below reading of a stability estimate and of the inf-sup condition, the inf-sup example without coercivity, the Poisson constants and the boundary term, the coefficient, reaction, convection, and nonlinear constants with the counterexample for the destabilising sign, the factor of the full $H^1$ norm, the Hölder estimate for the Laplace Cauchy problem with its best constant, and the table of worked numbers; all checked by script.

## S6. Evolution problems: Gronwall, Duhamel, semigroups

**In short.** In a time-dependent problem the equation carries a residual committed at one time forward to later times, so the error at time $T$ is bounded by the initial error and the integrated residual, each multiplied by a growth factor of the form $M\exp(\omega T)$. The factor comes from Gronwall’s inequality or from Duhamel’s formula for the solution semigroup, and its rate $\omega$, negative for the heat equation and positive for an unstable reaction, decides whether a small residual stays a small error over a long time window.

We write time as $\tau$ and the final time as $T$, as in S4 (S2’s $t$ is a variation parameter, while pn1 and fm1 write $t$ for time). The norm without a subscript is S1’s $L^2$ norm. Because $e$ is the error, Euler’s exponential is written $\exp(\cdot)$ throughout, as in S5. S5’s error equation acquires a time derivative, $e' = \mathcal A e + r$ with $\mathcal A$ linear in space such as $\partial_s^2$, and Gronwall’s inequality bounds the norm of $e$.

### Gronwall’s inequality

Let $\omega$ and $b$ be continuous functions on $[0, T]$, of either sign, and let $z$ be continuously differentiable on $[0, T]$ with $$
z'(\tau) \le \omega(\tau)\, z(\tau) + b(\tau), \qquad 0 \le \tau \le T .
$$ Write $W(\varsigma, \tau) = \int_\varsigma^\tau \omega$ for the rate integrated from $\varsigma$ to $\tau$. Then (ours) $$
z(\tau) \le \exp(W(0, \tau))\, z(0) + \int_0^\tau \exp(W(\varsigma, \tau))\, b(\varsigma)\, d\varsigma .
$$ The proof is one line with the integrating factor $\exp(-W(0, \tau))$: $\bigl(\exp(-W(0, \tau))z\bigr)' = \exp(-W(0, \tau))(z' - \omega z) \le \exp(-W(0, \tau))\, b$, and integration from $0$ to $\tau$ followed by multiplication with $\exp(W(0, \tau)) > 0$ gives the bound. No sign condition on $z$, $\omega$, or $b$ is needed. Equality holds when $z' = \omega z + b$, so the bound cannot be improved, and for a constant $\omega > 0$ the solution $z(0)\exp(\omega\tau)$ of $z' = \omega z$ shows that the exponential growth is real and not an artefact of the proof (ours). The lemma is standard background, not read for this lecture.

The integral form needs a sign condition. Let $\Phi$ and $z$ be continuous on $[0, T]$ and $\omega$ continuous and non-negative, with $$
z(\tau) \le \Phi(\tau) + \int_0^\tau \omega(\varsigma)\, z(\varsigma)\, d\varsigma , \qquad 0 \le \tau \le T .
$$ Then (ours) $$
z(\tau) \le \Phi(\tau) + \int_0^\tau \Phi(\varsigma)\, \omega(\varsigma)\, \exp(W(\varsigma, \tau))\, d\varsigma ,
$$ and if $\Phi$ is non-decreasing, $z(\tau) \le \Phi(\tau)\exp(W(0, \tau))$. For the proof, $Z(\tau) = \int_0^\tau \omega z$ satisfies $Z' = \omega z \le \omega\Phi + \omega Z$, where multiplying the hypothesis by $\omega$ keeps the inequality only because $\omega \ge 0$. The differential form with $Z(0) = 0$ bounds $Z$, and $z \le \Phi + Z$. For non-decreasing $\Phi$, replace $\Phi(\varsigma)$ by $\Phi(\tau)$ and use $\int_0^\tau \omega(\varsigma)\exp(W(\varsigma, \tau))\, d\varsigma = \exp(W(0, \tau)) - 1$. Without the sign condition the conclusion fails, already for $\omega = -1$ and $\Phi = 1$ (ours).

### An energy estimate for the heat equation

Take S4’s heat equation with a residual, $e_\tau = e_{ss} + r$ on $(0, 1)$ for $0 < \tau \le T$, with $e(0, \tau) = e(1, \tau) = 0$ (exact boundary data), an initial error $e(\cdot, 0) \in L^2(0, 1)$, and $r(\tau) \in L^2(0, 1)$ with a finite supremum of $\lVert r(\tau) \rVert$ over $[0, T]$. For a smooth $e$, differentiation under the integral gives $\tfrac{d}{d\tau}\lVert e \rVert^2 = 2(e_\tau, e)$, and with $z(\tau) = \lVert e(\tau) \rVert^2$, integration by parts with the zero end values and S3’s Poincaré inequality give (ours) $$
\tfrac12 z' = -\lVert e_s \rVert^2 + (r, e) \le -\pi^2 z + \lVert r \rVert\,\lVert e \rVert .
$$ The same holds for a weak solution, which satisfies the equation tested against every $v \in H^1_0$, with $e(\tau) \in H^1_0$ and $e_\tau(\tau) \in H^{-1}$ square-integrable over $(0, T)$. Here $e_\tau$ lies only in $H^{-1}$ because $e(\tau)$ has one derivative in $L^2$, so $e_{ss}$ is in $H^{-1}$ (S5). Clason’s Lemma 11.2, for the spaces $H^1_0 \subset L^2 \subset H^{-1}$, gives $z' = 2\langle e_\tau, e \rangle$ for almost every $\tau$, where $\langle \ell, v \rangle = \ell(v)$ is the pairing of $H^{-1}$ with $H^1_0$, and $z(\tau) - z(0) = \int_0^\tau 2\langle e_\tau, e \rangle$ (text read). So $z$ is the integral of its derivative, which is all the proof of Gronwall’s differential form uses (ours). With $r = 0$, the rate $\omega = -2\pi^2$ and $b = 0$ give $\lVert e(\tau) \rVert \le \exp(-\pi^2\tau)\lVert e(\cdot, 0) \rVert$. This is S4’s decay, obtained without eigenfunctions, so the argument works wherever a Poincaré constant is known (ours). With $r \ne 0$, Young’s inequality $2\lVert e \rVert\lVert r \rVert \le \delta\lVert e \rVert^2 + \lVert r \rVert^2/\delta$ for $\delta > 0$ (Clason, text read), with $\delta = \pi^2$, absorbs half of the decay term: $z' \le -\pi^2 z + \sup_{0 \le \tau \le T}\lVert r(\tau) \rVert^2/\pi^2$. The differential form with the constant rate $\omega = -\pi^2$ and the constant forcing $b = \sup\lVert r \rVert^2/\pi^2$ then gives (ours) $$
\lVert e(T) \rVert^2 \le \exp(-\pi^2 T)\lVert e(\cdot, 0) \rVert^2 + \bigl(1 - \exp(-\pi^2 T)\bigr)\,\frac{\sup_{0 \le \tau \le T}\lVert r(\tau) \rVert^2}{\pi^4} .
$$ The constant does not grow with $T$, because the equation dissipates. A residual $\sin(\pi s)$ that is constant in time reaches the bound as $T$ grows, while the initial error decays in this bound at the rate $\pi^2/2$, half its true rate, which is the cost of Young’s inequality (ours).

### Duhamel’s formula

Bressan writes the solution of a linear system $x' = Ax$, $x(0) = \bar x$, with a constant $n \times n$ matrix $A$ as $x(\tau) = \exp(\tau A)\bar x$ with the power series $\exp(\tau A) = \sum_{k \ge 0} \tau^k A^k/k!$ (text read). For $u' = Au + g$ with a continuous forcing $g$, $\bigl(\exp(-\tau A)u\bigr)' = \exp(-\tau A)\, g$, and integration gives (ours) $$
u(\tau) = \exp(\tau A)\, u(0) + \int_0^\tau \exp((\tau - \varsigma)A)\, g(\varsigma)\, d\varsigma .
$$ This is Duhamel’s formula, also called the variation-of-constants formula (the names are standard background, not read for this lecture). For a scalar $z' = \omega z + b$ with constant $\omega$ it is the equality case of Gronwall’s inequality.

The heat equation with a residual, as in the energy estimate but with $r$ continuous in $\tau$ with values in $L^2(0, 1)$, is the same formula one sine mode at a time. With S3’s sines $\omega_k = \sqrt2\sin(k\pi s)$, $\lambda_k = (k\pi)^2$, $\beta_k(\tau) = (e(\tau), \omega_k)$ and $r_k(\tau) = (r(\tau), \omega_k)$, S4’s two integrations by parts give $\beta_k' = -\lambda_k\beta_k + r_k$, so (ours) $$
\beta_k(\tau) = \exp(-\lambda_k\tau)\,\beta_k(0) + \int_0^\tau \exp(-\lambda_k(\tau - \varsigma))\, r_k(\varsigma)\, d\varsigma .
$$ In operator form, with $\mathcal S(\tau)v = \sum_{k \ge 1} \exp(-\lambda_k\tau)(v, \omega_k)\,\omega_k$, this reads $e(\tau) = \mathcal S(\tau)e(\cdot, 0) + \int_0^\tau \mathcal S(\tau - \varsigma)\, r(\varsigma)\, d\varsigma$. For $e(\cdot, 0) = 0$ and the constant residual $r = \sin(\pi s)$ only $k = 1$ is present, and $e(\tau) = (1 - \exp(-\pi^2\tau))\sin(\pi s)/\pi^2$. At $\tau = 0.1$ the amplitude, here equal to $\lVert e \rVert/\lVert r \rVert$, is $0.064$, $63\%$ of its limit $1/\pi^2 = 0.101$, the ratio at which the energy bound above is attained as $\tau \to \infty$ (ours).

### The semigroup of the heat equation

For the heat equation without forcing, $\mathcal S(\tau)$ maps the initial state to the state at time $\tau$. Since $\exp(-\lambda_k(\tau + \varsigma)) = \exp(-\lambda_k\tau)\exp(-\lambda_k\varsigma)$, it satisfies (ours) $$
\mathcal S(0) = I, \qquad \mathcal S(\tau + \varsigma) = \mathcal S(\tau)\,\mathcal S(\varsigma) \quad \text{for } \tau, \varsigma \ge 0 .
$$ This is the semigroup property: advancing by $\varsigma$ and then by $\tau$ gives the same state as advancing by $\tau + \varsigma$ at once. Bressan defines a semigroup on a closed subset of a Banach space by the same two identities and a Lipschitz bound, and the maps may be nonlinear, as for the hyperbolic conservation laws of S8 (text read). The property needs an autonomous equation, one whose coefficients and forcing do not change with time. For $z' = -\tau z$ the map that starts at time $0$ and advances a state by a duration $\tau$ multiplies it by $\exp(-\tau^2/2)$, and composing the maps for $0.5$ and $1.0$ gives $0.535$ instead of $\exp(-1.125) = 0.325$, while the map from a start time to an end time does compose (ours). The property says nothing about accuracy: diffusivity $1.2$ in place of $1$ composes as well, with first mode $0.306$ against $0.373$ at $\tau = 0.1$ (ours). fm1 uses both facts.

By Parseval’s identity $\lVert \mathcal S(\tau)v \rVert \le \exp(-\pi^2\tau)\lVert v \rVert$, with equality for $\omega_1$ (S4), so $\lVert \mathcal S(\tau) \rVert = \exp(-\pi^2\tau)$ and $\mathcal S$ is a contraction: it never increases the norm. The generator of a semigroup is $\mathcal A v = \lim_{h \to 0^+}(\mathcal S(h)v - v)/h$, defined for the $v$ for which the limit exists in $L^2$. On $\omega_k$ it gives $-\lambda_k\omega_k$, and for a smooth $v$ with zero end values it gives $v''$, so the generator is $\partial_s^2$ together with the boundary conditions (ours). The definition and the exact domain of $\mathcal A$, $H^2 \cap H^1_0$ (Sobolev spaces) for this example, are standard background, not read for this lecture. For a matrix, $\mathcal S(\tau) = \exp(\tau A)$ with generator $A$, and in the same sense the heat semigroup is $\exp(\tau\partial_s^2)$, with the boundary conditions built into the domain (ours).

### Growth bounds

For a strongly continuous semigroup of bounded linear operators on $L^2$ (one with $\mathcal S(h)v \to v$ as $h \to 0^+$ for every $v$) one asks for constants $M \ge 1$ and $\omega$ with $\lVert \mathcal S(\tau) \rVert \le M\exp(\omega\tau)$ for all $\tau \ge 0$. A one-sided energy bound gives $M = 1$. If $(\mathcal A v, v) \le \omega\lVert v \rVert^2$ for every $v$ in the domain of $\mathcal A$, take $u(0)$ in that domain. Then $u(\tau) = \mathcal S(\tau)u(0)$ is differentiable in $L^2$ with $u' = \mathcal A u$ (standard background, not read for this lecture), so $z = \lVert u(\tau) \rVert^2$ obeys $z' = 2(\mathcal A u, u) \le 2\omega z$, and the differential form gives $\lVert u(\tau) \rVert \le \exp(\omega\tau)\lVert u(0) \rVert$ (ours). The bound extends to every $u(0) \in L^2$, and hence $\lVert \mathcal S(\tau) \rVert \le \exp(\omega\tau)$, because the domain is dense and $\mathcal S(\tau)$ is bounded (standard background, not read for this lecture). For a reaction term, $\partial_s^2 + \gamma$ with zero end values, the computation of the energy estimate gives $(v'' + \gamma v, v) \le (\gamma - \pi^2)\lVert v \rVert^2$, so $M = 1$ and $\omega = \gamma - \pi^2$, with equality for $\sin(\pi s)$: for $\gamma = 12$ the factor at $\tau = 1$ is $8.42$ (ours).

The eigenvalues alone do not give $M$. The matrix $A = \begin{pmatrix} -1 & 4 \\ 0 & -1 \end{pmatrix}$ has the double eigenvalue $-1$ and $\exp(\tau A) = \exp(-\tau)\begin{pmatrix} 1 & 4\tau \\ 0 & 1 \end{pmatrix}$. Its Euclidean norm rises to $1.57$ at $\tau = 0.87$ before it decays, and since the norm starts with slope $1$, $M > 1$ for every $\omega < 1$. With $\omega = -1/2$ the smallest $M$ is $2.99$. The energy route gives $M = 1$ with $\omega = 1$, the largest eigenvalue of $(A + A^{\mathsf T})/2$ (ours). For a symmetric generator, such as $\partial_s^2 + \gamma$, the energy route gives $M = 1$ with $\omega$ the largest eigenvalue. For a non-normal matrix such as this one the eigenvalues mislead: the growth bound, the infimum of the admissible $\omega$, is $-1$, but $\omega = -1$ is not admissible, because $\exp(\tau)\lVert \exp(\tau A) \rVert$ grows like $4\tau$ (ours). For a matrix every $\omega$ above the largest real part of an eigenvalue (the spectral bound) admits some $M$ (standard background, not read for this lecture). For semigroups on infinite-dimensional spaces the growth bound can exceed the spectral bound, and the spectral mapping theorem, which implies their equality, holds only for some classes of semigroups (standard background, not read for this lecture). pn1 discusses what this means for a published error bound.

### An error bound from a residual in time

Let $\mathcal S$ be a strongly continuous semigroup with generator $\mathcal A$ and $\lVert \mathcal S(\tau) \rVert \le M\exp(\omega\tau)$. For a classical solution of $u' = \mathcal A u + g$ ($u(\tau)$ in the domain of $\mathcal A$, $u$ differentiable), Duhamel’s formula holds with $\mathcal S(\tau)$ in place of $\exp(\tau A)$; otherwise it defines the mild solution (standard background, not read for this lecture). Let $u$ be either, and let $\tilde u$ be an approximation that is differentiable in $\tau$ and meets the boundary conditions exactly, so that $\tilde u(\tau)$ lies in the domain of $\mathcal A$, with residual $r = \tilde u' - \mathcal A\tilde u - g$ continuous in $\tau$. The error $e = \tilde u - u$ solves $e' = \mathcal A e + r$ in the same sense, and Duhamel’s formula with the norm inequality for integrals gives (ours) $$
\lVert e(T) \rVert \le M\exp(\omega T)\lVert e(0) \rVert + \int_0^T M\exp(\omega(T - \varsigma))\,\lVert r(\varsigma) \rVert\, d\varsigma .
$$ The right side can be computed without $u$, so this is an a posteriori bound (S5). For $\omega > 0$ a residual committed early in the window is amplified most. For $e(0) = 0$ and $\lVert r(\tau) \rVert \le 10^{-3}$ at all times, the heat equation ($M = 1$, $\omega = -\pi^2$) and the reaction $\gamma = 12$ ($M = 1$, $\omega = 12 - \pi^2 = 2.13$) give these values of the bound, rounded up (ours):

|                          | $T = 1$ | $T = 2$ | $T = 5$ |
|--------------------------|----------:|----------:|----------:|
| heat equation, $\gamma = 0$ | $1.02 \times 10^{-4}$ | $1.02 \times 10^{-4}$ | $1.02 \times 10^{-4}$ |
| reaction, $\gamma = 12$      | $3.49 \times 10^{-3}$ | $3.28 \times 10^{-2}$ | $19.9$ |

Both rows are attained by a residual of norm $10^{-3}$ along $\sin(\pi s)$ (ours). After five time units the same residual allows an error about $2 \times 10^5$ times larger when the equation is unstable.

Bressan states a nonlinear version. Let $\mathcal S$ be a semigroup on a closed subset of a Banach space with $\lVert \mathcal S(\tau)v_1 - \mathcal S(\varsigma)v_2 \rVert \le \Lambda\lVert v_1 - v_2 \rVert + \Lambda'\lvert \tau - \varsigma \rvert$ for all states $v_1, v_2$ and times $\tau, \varsigma \ge 0$ (Bressan writes $L$ and $L'$). Then every Lipschitz continuous path $w$ with values in that subset satisfies $$
\lVert w(T) - \mathcal S(T)\,w(0) \rVert \le \Lambda \int_0^T \liminf_{h \to 0^+} \frac{\lVert w(\tau + h) - \mathcal S(h)\,w(\tau) \rVert}{h}\, d\tau ,
$$ where the integrand (for a smooth $w$ simply the limit) is the instantaneous error rate of $w$, amplified at most by the factor $\Lambda$ over $[\tau, T]$ (Bressan, Theorem A.2 and Remark 8, text read; the proof is not in the held text). For a linear semigroup without forcing on $[0, T]$, states with $\lVert \mathcal A v \rVert$ bounded and a smooth $w$ with exact boundary values, the error rate is $\lVert r(\tau) \rVert$, so for $e(0) = 0$ the display above is this case with $M\exp(\omega(T - \varsigma))$ kept inside the integral instead of its maximum $\Lambda = M\exp(\max(\omega, 0)T)$ (ours).

A learned step map applied repeatedly, an autoregressive rollout (t5), is the discrete case. If $\tilde u_{n+1} = \mathcal S(h)\tilde u_n + \rho_n$, with $\rho_n$ the defect of step $n$ and the exact states $u_{n+1} = \mathcal S(h)u_n$ of an equation without forcing, then by induction $e_N = \mathcal S(h)^N e_0 + \sum_{n=0}^{N-1}\mathcal S(h)^{N-1-n}\rho_n$, and with $\mathcal S(h)^m = \mathcal S(mh)$ (ours) $$
\lVert e_N \rVert \le M\exp(\omega Nh)\lVert e_0 \rVert + \sum_{n=0}^{N-1} M\exp(\omega(N-1-n)h)\,\lVert \rho_n \rVert .
$$ For $e_0 = 0$, $h = 0.01$, and defects of norm $10^{-3}$, the heat equation keeps the error below $1.07 \times 10^{-2}$ for every $N$, while the reaction $\gamma = 12$ allows $0.35$ after 100 steps and about $2{,}000$ after 500 (ours). A defect is about $h$ times a residual: defects of $10^{-3}$ per step of $0.01$ match a residual of $0.1$, with heat bound $1.02 \times 10^{-2}$. $M$ enters once, not as $M^N$, because the exact steps compose. For the matrix above $\lVert \exp(hA) \rVert^N$ grows although $\exp(NhA)$ decays (ours).

### The Gronwall step for a semilinear heat equation

Let $u$ solve $u_\tau = \Delta u + f(u)$ on a bounded domain $\Omega$ for $0 < \tau \le T$, with $u = 0$ on $\partial\Omega$ and a nonlinearity $f$ with Lipschitz constant $C_f$, $\lvert f(a) - f(b) \rvert \le C_f\lvert a - b \rvert$ for all real $a, b$. Let $\tilde u$ have the same boundary values, with interior residual $r = \tilde u_\tau - \Delta\tilde u - f(\tilde u)$. The error $e = \tilde u - u$ solves $e_\tau = \Delta e + \bigl(f(\tilde u) - f(u)\bigr) + r$ with $e = 0$ on $\partial\Omega$. For $e$ regular enough for the identity of the energy estimate above, $z(\tau) = \lVert e(\tau) \rVert^2$ obeys (ours) $$
z' = -2\lVert \nabla e \rVert^2 + 2\bigl(f(\tilde u) - f(u), e\bigr) + 2(r, e) \le (1 + 2C_f)\, z + \lVert r \rVert^2 ,
$$ by integration by parts, the Lipschitz bound, and $2(r, e) \le 2\lVert r \rVert\lVert e \rVert \le \lVert r \rVert^2 + \lVert e \rVert^2$ (Cauchy–Schwarz, then Young’s inequality with $\delta = 1$), after dropping $-2\lVert \nabla e \rVert^2 \le 0$. Set $\omega = 1 + 2C_f$ and $\Phi = z(0) + \int_0^T \lVert r \rVert^2$. Integration from $0$ to $\tau$ gives $z(\tau) \le \Phi + \omega\int_0^\tau z$, where $\int_0^\tau \lVert r \rVert^2 \le \int_0^T \lVert r \rVert^2$ because the integrand is non-negative. This is the hypothesis of the integral form for the continuous function $z$, with the free term $\Phi$ (a constant, since $T$ is fixed) and the constant rate $\omega \ge 0$. The non-decreasing case gives $z(\tau) \le \Phi\exp(\omega\tau)$, and integration over $(0, T)$ gives (ours) $$
\int_0^T \lVert e(\tau) \rVert^2\, d\tau \le \frac{\exp(\omega T) - 1}{\omega}\,\Phi \le C\,\Phi , \qquad C = T + \omega T^2\exp(\omega T) .
$$ The second, cruder constant $C$ follows from $\exp(\omega\tau) \le 1 + \omega\tau\exp(\omega\tau) \le 1 + \omega T\exp(\omega T)$ under the integral. Both constants multiply squared norms, and so does $\Phi$. pn1 discusses a published bound of this form that takes the root of the constant but not of $\Phi$. The norm bound is $\bigl(\int_0^T \lVert e \rVert^2\bigr)^{1/2} \le (C\Phi)^{1/2}$. Rooting the constant alone fails in both readings: $\int_0^T \lVert e \rVert^2 \le C^{1/2}\Phi$ in the example below, and $\bigl(\int_0^T \lVert e \rVert^2\bigr)^{1/2} \le C^{1/2}\Phi$ for small errors, since its right side is quadratic in the error (ours). On $(0, \pi)$, with coordinate $x$ and $f(u) = 4u$, so $C_f = 4$ and $\omega = 9$, the exact solution $u = 0$ and the approximation $\tilde u = \exp(3\tau)\sin x$ solve the same equation, since $3 = -1 + 4$. Hence $r = 0$, the boundary values are exact, and $\Phi = \lVert e(0) \rVert^2 = \pi/2$. Then $\int_0^T \lVert e \rVert^2 = \Phi\,(\exp(6T) - 1)/6$, which stays below $C\Phi$ but exceeds $C^{1/2}\Phi$ by a factor of $20$ at $T = 5$ and $1.8 \times 10^4$ at $T = 10$. The norm reading holds here and fails once $\tilde u$ is scaled by a factor below about $1.2 \times 10^{-5}$ at $T = 5$ (ours).

The exponential growth of the constant comes from the dropped dissipation. For $C_f = 0$, $C = T + T^2\exp(T)$ is $3.72 \times 10^3$ at $T = 5$ and $2.2 \times 10^6$ at $T = 10$, although the heat semigroup is a contraction. On $(0, 1)$, keeping $-2\lVert e_s \rVert^2 \le -2\pi^2\lVert e \rVert^2$ from S3 changes the rate to $1 + 2C_f - 2\pi^2$, and for $C_f = 0$ the differential form then gives $\int_0^T \lVert e \rVert^2 \le \Phi/(2\pi^2 - 1) = 0.0534\,\Phi$ for every $T$. For $r = 0$ the semigroup gives $\int_0^T \lVert e \rVert^2 \le \lVert e(0) \rVert^2/(2\pi^2) = 0.051\,\lVert e(0) \rVert^2$ (ours). With the dissipation kept, the rate of the bound is negative whenever $C_f < \pi^2 - 1/2$. The $1/2$ comes from Young’s inequality with $\delta = 1$. With $r = 0$ the rate is $2(C_f - \pi^2)$. So for $\pi^2 - 1/2 < C_f < \pi^2$ the bound grows while, for $r = 0$, no error can, and above $\pi^2$ growth depends on $f$: the error grows for $f(u) = C_f u$ and decays for $f(u) = -C_f u$, with the same Lipschitz constant (ours).

**References for this section.**

- A. Bressan, *Hyperbolic Conservation Laws: An Illustrated Tutorial*, lecture notes, Penn State University, 2009. Text read for the definition of a Lipschitz semigroup by its two identities and a Lipschitz bound, the error estimate for a Lipschitz flow (Theorem A.2) with its remark on the instantaneous error rate, and the matrix exponential of a linear system. Text read for the formulas.
- C. Clason, *Introduction to Finite Element Methods*, lecture notes, arXiv:1709.08618 (version 2). Text read for the generalised Young inequality and the time-derivative identity for the squared norm as a duality pairing (Lemma 11.2).
- Standard background, not read for this lecture: Gronwall’s lemma as a named result, the names Duhamel’s formula and variation of constants, the generator of a semigroup and its domain, the differentiability of orbits that start in the domain, the extension of the bound from the dense domain, Duhamel’s formula for a strongly continuous semigroup and the mild solution, the existence of $M$ for every $\omega$ above the spectral bound of a matrix, and the growth bound, the spectral bound and the spectral mapping theorem for semigroups. No held text states them.
- Ours: both forms of Gronwall’s inequality with their proofs and the counterexample to the integral form without the sign condition, the energy estimate for the heat equation with a residual (moved from S5) and its reaction variant, now in the growth bounds, Duhamel’s formula for a forced linear system and for the heat equation in the sine basis, the semigroup property of the heat semigroup and its failure for a non-autonomous equation, the contraction and the generator of the heat semigroup, the one-sided energy bound with $M = 1$ and the rule for a symmetric generator, the non-normal matrix example, the error bound from a residual in time with the conditions of its comparison with Bressan’s estimate, its rollout form with the defect-residual scaling, the Gronwall step of the semilinear heat bound with its squared constant, counterexample and the rates with and without Young’s inequality, and the worked numbers; all checked by script.

## S7. PDE types and characteristics

**In short.** The type of a linear second-order equation, elliptic, parabolic, or hyperbolic, is read from its highest derivatives (in the parabolic case also from the first-order terms) and decides which boundary and initial data make a problem well-posed. Hyperbolic and first-order equations carry data along characteristics at finite speed and need a condition where a characteristic enters and none where it leaves. A residual loss built on other data can have many zero-loss functions or none.

### Classification of second-order equations

In two variables $x, y$ write the second-order part of a linear equation with constant coefficients as $q_{11}u_{xx} + 2q_{12}u_{xy} + q_{22}u_{yy}$, with the symmetric matrix $Q \ne 0$ of the $q$’s. The equation is elliptic if $\det Q > 0$, parabolic if $\det Q = 0$, and hyperbolic if $\det Q < 0$ (standard background, not read for this lecture). Lower-order terms do not change an elliptic or hyperbolic type, but for $\det Q = 0$ they decide what the equation is: $u_{xx} = f$ is an ordinary differential equation in $x$, $u_{xx} = u_y$ the heat equation (ours), which Clason calls parabolic because its spatial operator is elliptic and only the first time derivative appears (text read). The characteristic directions $(dx, dy)$, with $q_{11}\,dy^2 - 2q_{12}\,dx\,dy + q_{22}\,dx^2 = 0$ (standard background, not read for this lecture), are two, one, or none for hyperbolic, parabolic, and elliptic equations, since this quadratic has discriminant $(2q_{12})^2 - 4q_{11}q_{22} = -4\det Q$ (ours).

Clason’s ellipticity, a uniformly positive definite coefficient matrix in divergence form (text read), is $\det Q > 0$ up to the sign of the equation (ours). The three model equations are $$
-\Delta u = f \;\; (Q = -I,\ \det Q = 1), \qquad u_\tau = u_{ss} \;\; (\det Q = 0), \qquad u_{\tau\tau} = \vartheta^2 u_{ss} \;\; (\det Q = -\vartheta^2),
$$ Poisson’s equation, the heat equation, and the wave equation with speed $\vartheta > 0$ (ours).

### Characteristics of first-order equations

For the transport equation $u_\tau + \vartheta u_s = 0$ with constant speed $\vartheta$ and $u$ continuously differentiable, the chain rule gives $\tfrac{d}{d\tau}u(s_0 + \vartheta\tau, \tau) = u_\tau + \vartheta u_s = 0$. So $u$ is constant on each line $s = s_0 + \vartheta\tau$, a characteristic, and $u(s, \tau) = u_0(s - \vartheta\tau)$ for continuously differentiable initial data $u_0$ on the whole line (ours), Bressan’s travelling wave (text read). Data move at the finite speed $\vartheta$. With a varying speed the characteristics are curves (ours).

For a system $\mathbf u_\tau + A\mathbf u_s = 0$ with a constant matrix $A$, Bressan calls it strictly hyperbolic if $A$ has real, distinct eigenvalues $\vartheta_i$ (text read). Multiplying by a left eigenvector, $\mathbf l_i A = \vartheta_i\mathbf l_i$, gives $(\mathbf l_i\cdot\mathbf u)_\tau + \vartheta_i(\mathbf l_i\cdot\mathbf u)_s = 0$: the system splits into scalar transport equations, one per eigenvector (Bressan, text read). The split needs only real eigenvalues, which may repeat, and a full set of eigenvectors (ours), as in pn1’s definition. For the Jordan block $A = \begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}$ it fails (ours).

### Invariants of the wave equation

For $u_{\tau\tau} = \vartheta^2 u_{ss}$ with $u$ twice continuously differentiable, set $$
w_\pm = u_\tau \pm \vartheta u_s, \qquad (\partial_\tau \mp \vartheta\partial_s)\,w_\pm = u_{\tau\tau} - \vartheta^2 u_{ss} = 0
$$ (ours; the mixed derivatives cancel). $w_+$ is constant along the characteristics $ds/d\tau = -\vartheta$ and $w_-$ along $ds/d\tau = +\vartheta$, the wave equation’s two characteristic directions. Quantities constant along characteristics are called Riemann invariants (standard background, not read for this lecture).

### Boundary and initial data

On $(0, 1)$, a constant-coefficient system with nonzero speeds and a full set of eigenvectors needs initial values and, at each end, one condition for each characteristic that enters there, counted with multiplicity, and none for one that leaves (ours). The conditions must fix the entering invariants from the leaving ones: for the wave equation, $u = 0$ at an end gives $u_\tau = 0$, so $w_+ = -w_-$ there, but $w_+ = 0$ at $s = 0$, where $w_+$ leaves, has the right count and leaves $w_-$ free (ours).

Transport with $\vartheta > 0$ needs a condition at $s = 0$ and none at $s = 1$, as Clason’s boundary condition sits on the inflow boundary only (text read). By the rule, the wave equation needs $u$ and $u_\tau$ at $\tau = 0$ and one condition at each end. With $u = 0$ only at $s = 0$, $u = G(s + \vartheta\tau) - G(\vartheta\tau - s)$, $G$ a bump on $(1, 2)$, has zero data yet enters from the right (ours). The heat equation takes initial values and, like Poisson’s equation, one condition on the whole boundary (S4, S6).

A residual loss does not see the type: its zero-loss functions solve whatever problem its data terms state (S4). Take transport with $\vartheta = 1$, $0 < \tau < 2$, and data at the outflow end $s = 1$ in place of the inflow end. The outflow value at time $\tau$ is the inflow value at time $\tau - 1$, or the initial value $u_0(1 - \tau)$ if $\tau < 1$, so inflow values after time $1$ are never seen. Adding the bump $\sin^2(\pi(z - 1.2)/0.6)$, $1.2 < z < 1.8$, to the inflow values leaves these data unchanged but changes $u(0.3, 1.7)$ by its value at $z = 1.4$, $0.75$ (ours). An extra outflow condition over-determines the problem, and the loss stays positive unless it equals the traced value (S4, ours).

If the error $e$ of transport with $\vartheta > 0$ has zero inflow values and a residual $r$, then $\tfrac{d}{d\tau}\lVert e \rVert^2 = -\vartheta e(1, \tau)^2 + 2(r, e) \le 2\lVert r \rVert\lVert e \rVert$. Where $e \ne 0$ this gives $\tfrac{d}{d\tau}\lVert e \rVert \le \lVert r \rVert$, and $\lVert e(T) \rVert \le \lVert e(\cdot, 0) \rVert + \int_0^T \lVert r \rVert\,d\tau$ (ours). Unlike S6’s heat bound, nothing damps the error, which only leaves through the outflow end.

Clason poses $\boldsymbol\vartheta\cdot\nabla u + \varrho u = f$ with $u = 0$ on the inflow boundary, where $\boldsymbol\vartheta\cdot\mathbf o < 0$ for S4’s outer normal $\mathbf o$, on a polyhedral domain whose inflow and outflow boundaries are separated, with $\boldsymbol\vartheta \in W^{1,\infty}$, $\varrho \in L^\infty$, and $f \in L^2$. Trial functions lie in the subspace of the graph space $W = \{v \in L^2 : \boldsymbol\vartheta\cdot\nabla v \in L^2\}$ that vanishes on the inflow boundary, with norm $$
\lVert v \rVert_W^2 = \lVert v \rVert^2 + \lVert \boldsymbol\vartheta\cdot\nabla v \rVert^2 ,
$$ and test functions in $L^2$. If $\varrho - \tfrac12\nabla\cdot\boldsymbol\vartheta \ge \varrho_0 > 0$ almost everywhere, a unique solution exists with $\lVert u \rVert_W \le C\lVert f \rVert$ (Clason’s Theorem 10.1, an application of S5’s Banach–Nečas–Babuška theorem, text read). The proof integrates by parts, $$
(\boldsymbol\vartheta\cdot\nabla u + \varrho u,\, u) = \int_\Omega (\varrho - \tfrac12\nabla\cdot\boldsymbol\vartheta)\,u^2 + \tfrac12\int_{\partial\Omega}(\boldsymbol\vartheta\cdot\mathbf o)\,u^2\,dS ,
$$ so the inflow condition gives coercivity in the $L^2$ part of the norm, the first step towards the inf-sup condition (text read). With an outflow condition instead, the boundary term is non-positive and this coercivity can fail, but in 1D only the proof breaks: $\vartheta u' + \varrho u = f$ with $u(1) = 0$ has a unique solution for every constant $\varrho$ (ours). Inflow and outflow are relative to the velocity, which is $(\vartheta, 1)$ for transport in the $(s, \tau)$ plane, with inflow at $s = 0$ and $\tau = 0$ (ours).

**References for this section.**

- A. Bressan, *Hyperbolic Conservation Laws: An Illustrated Tutorial*, lecture notes, Penn State University, 2009. Text read for strictly hyperbolic systems, the travelling-wave solution of scalar transport, and the decoupling of a linear system by left eigenvectors. Text read for the formulas.
- C. Clason, *Introduction to Finite Element Methods*, lecture notes, arXiv:1709.08618 (version 2). Text read for the ellipticity condition, the parabolic type of the heat equation, and the advection–reaction equation with its inflow boundary, graph space, integration by parts, coercivity in the $L^2$ part, inf-sup and injectivity steps, and well-posedness theorem (Theorem 10.1).
- Standard background, not read for this lecture: the classification of second-order equations by the discriminant, the characteristic directions of a second-order equation, and the name Riemann invariant. No held text states them.
- Ours: the role of the lower-order terms when $\det Q = 0$, the count of characteristic directions, the agreement of Clason’s ellipticity with the determinant test, the transport solution along characteristics, the decoupling under a full set of eigenvectors and its failure for a Jordan block, the wave invariants, the counting rule for boundary conditions with its examples and the wrong condition $w_+ = 0$, the outflow-data and over-determination examples, the transport error bound, the sign of the boundary term with an outflow condition, the solvability of the 1D outflow problem, and the space-time view of transport; all checked by script.

## S8. Conservation laws: weak and entropy solutions

**In short.** A scalar conservation law can turn smooth data into a jump, a shock, in finite time. It then holds only in a weak form, which has several solutions, and an entropy condition selects one. Near a shock the pointwise residual misleads: for the viscous profile of a unit jump, the sharper the profile, the larger the squared $L^2$ norm of its residual.

We write $u(x, \tau)$ for the conserved quantity, $x \in \mathbb R$ (not S7’s $s$) and time $\tau \ge 0$ as in S6, and $f$ for a smooth flux: $$
u_\tau + f(u)_x = 0, \qquad u(x, 0) = u_0(x) .
$$ Integrated over $[a, b]$ it reads $\tfrac{d}{d\tau}\int_a^b u\,dx = f(u(a, \tau)) - f(u(b, \tau))$: the amount in an interval changes only by the flux through its ends (Bressan, text read).

### Characteristics and shock formation

As for S7’s transport equation, the chain rule along $dx/d\tau = f'(u)$ gives $\tfrac{d}{d\tau}u = u_\tau + f'(u)\,u_x = 0$ for a $C^1$ solution, so $u$ and the speed stay constant on the characteristic $x = x_0 + \tau f'(u_0(x_0))$, a line (ours; Bressan states it, text read). For Burgers’ equation, $f(u) = u^2/2$, let $u_0 \in C^1$ with $u_0$ and $u_0'$ bounded and $\inf u_0' < 0$. The map $x_0 \mapsto x_0 + \tau u_0(x_0)$ has derivative $1 + \tau u_0'(x_0)$, so for $\tau < \tau_* = -1/\inf u_0'$ (for a flux $f \in C^2$, $-1/\inf\,(f'(u_0))'$, ours) it is increasing and onto and characteristics do not cross, while for $\tau > \tau_*$ it is not one-to-one. Along the characteristic from $x_0$ (ours) $$
u_x = \frac{u_0'(x_0)}{1 + \tau\,u_0'(x_0)} ,
$$ which tends to $-\infty$ as $\tau \to \tau_*$ at an $x_0$ where the infimum is attained. Bressan’s example $u_0 = 1/(1 + x^2)$ has $\min u_0' = -3\sqrt3/8$ at $x_0 = 1/\sqrt3$, so $\tau_* = 8/\sqrt{27} \approx 1.5396$, the time he gives (text read), and $u_x$ blows up at $(x, \tau) = (\sqrt3, \tau_*)$ (ours).

### Weak solutions and the Rankine–Hugoniot condition

Bressan calls $u$ a weak solution if (text read) $$
\iint \bigl(u\,\psi_\tau + f(u)\,\psi_x\bigr)\,dx\,d\tau = 0
$$ for every continuously differentiable test function $\psi$ with compact support, which needs only $u$ and $f(u)$ locally integrable. For the initial-value problem he asks this on the open strip $\tau > 0$, with $u$ continuous in time with values in $L^1_{\mathrm{loc}}$ and equal to $u_0$ at $\tau = 0$ (text read). All derivatives are on $\psi$, as in S2’s very weak form, so $u$ may jump.

Let $u$ jump across a $C^1$ path $x = X(\tau)$, from $u_-$ on the left to $u_+$ on the right, and on each side be a classical solution that is $C^1$ up to the path. Splitting $\int_a^b u$ at $X$, with $a < X(\tau) < b$, differentiation gives $X'(u_- - u_+) + f(u(a)) - f(u_-) + f(u_+) - f(u(b))$. We require the integral form across the jump, which a weak solution satisfies for almost every $\tau$. Equating gives the Rankine–Hugoniot condition (ours) $$
X'\,(u_+ - u_-) = f(u_+) - f(u_-) .
$$ For Burgers’ equation $X' = (u_- + u_+)/2$, so the jump from $u_- = 1$ to $u_+ = 0$ moves at speed $1/2$, Bressan’s value (ours, text read).

### Non-uniqueness and entropy conditions

Take Burgers’ equation with $u_0 = 0$ for $x < 0$ and $u_0 = 1$ for $x \ge 0$. The jump at speed $1/2$ is a weak solution. So is the rarefaction, $u = 0$ for $x < 0$, $u = x/\tau$ for $0 \le x \le \tau$, $u = 1$ for $x > \tau$, and so is each member of Bressan’s family with an intermediate state $\alpha \in (0, 1)$ and jumps at speeds $\alpha/2$ and $(1 + \alpha)/2$ (text read).

An entropy condition selects one. Bressan calls $\eta \in C^1$ an entropy, with entropy flux $F$ (he writes $q$), if $F' = \eta' f'$. For a convex $\eta$ with $\eta, F \in C^2$ he derives from vanishing viscosity, the $L^1$ limit of solutions of $u_\tau + f(u)_x = \varepsilon u_{xx}$ as $\varepsilon \to 0^+$, that $\eta(u)_\tau + F(u)_x \le 0$ in the sense of distributions, $\iint (\eta(u)\psi_\tau + F(u)\psi_x) \ge 0$ for every $\psi \ge 0$, and calls a weak solution entropy-admissible if this holds for every convex entropy. Across a jump it reads $X'\,(\eta(u_+) - \eta(u_-)) \ge F(u_+) - F(u_-)$ (text read). Multiplying the viscous equation by $\eta'(u)$ gives $\eta(u)_\tau + F(u)_x = \varepsilon\eta(u)_{xx} - \varepsilon\eta''(u)\,u_x^2 \le \varepsilon\eta(u)_{xx}$ by convexity, and the limit needs $L^1$ convergence, as $\eta$ is nonlinear (ours). In this mathematical convention $\eta$ is dissipated at a shock, and the physical entropy, which does not decrease, corresponds to $-\eta$ (standard background, not read for this lecture). For $L^1$ stability Bressan requires that the speed of a jump be at most that of every intermediate jump from $u_-$ to a state $w$ between $u_-$ and $u_+$ (text read). This chord condition is often called Oleinik’s, a name also given to his bound $u(x + z, \tau) - u(x, \tau) \le Cz/\tau$, $z > 0$, for a uniformly convex flux (standard background, not read for this lecture).

For $u \in L^\infty$, continuous in time as above, and $f$ locally Lipschitz, Kruzkov’s condition takes $|u - c|$ for every $c \in \mathbb R$, with flux $F_c(u) = \operatorname{sign}(u - c)\,(f(u) - f(c))$, and requires $\partial_\tau|u - c| + \partial_x F_c(u) \le 0$ in the sense of distributions (standard background, not read for this lecture). Since a convex $\eta$ is an affine function plus $\tfrac12\int|u - c|\,\eta''(c)\,dc$ on the range of $u$, Kruzkov’s inequalities give Bressan’s (ours). Bressan states that for a smooth flux and $u_0 \in L^\infty$ there is exactly one entropy-admissible weak solution for all $\tau \ge 0$, and that the $L^1$ distance between two such solutions never exceeds its initial value, finite if the initial data differ by an integrable function (Theorem 4, text read).

For the jump from $0$ to $1$ and $c = 1/2$, $|u - c| = 1/2$ on both sides, so the jump inequality reads $0 \ge F_c(1) - F_c(0) = 3/8 - 1/8$ and fails. The rarefaction and the jump from $1$ to $0$ pass for every $c$, and the chord condition agrees (ours). Numerically, for three values of $\varepsilon$, viscous solutions approach the rarefaction (ours).

### Residuals at a shock

At a jump the derivatives in $u_\tau + f(u)_x$ are not functions. If the jump violates the Rankine–Hugoniot condition, the residual is the distribution $\psi \mapsto \int g\,\psi(X(\tau), \tau)\,d\tau$ with $g = f(u_+) - f(u_-) - X'(u_+ - u_-)$, a Dirac delta along the path, zero off it, like S2’s point load, so a collocation loss misses it (ours).

The travelling wave $u_\varepsilon = \tfrac12 - \tfrac12\tanh\bigl((x - \tau/2)/(4\varepsilon)\bigr)$ solves $u_\tau + u u_x = \varepsilon u_{xx}$ (ours) and, like a network, smooths the jump from $1$ to $0$, over a width of order $\varepsilon$. Its residual in Burgers’ equation is $r = \varepsilon\,\partial_x^2 u_\varepsilon$, and at each time, with norms over $\mathbb R$ and $u$ the jump (ours), $$
\lVert r \rVert^2 = \frac{1}{240\,\varepsilon}, \qquad \lVert r \rVert_{L^1} = \frac14, \qquad \lVert u_\varepsilon - u \rVert_{L^1} = 4\ln 2\;\varepsilon .
$$ As $\varepsilon \to 0$ the error vanishes and the squared $L^2$ norm of the residual grows without bound, while the residual tested against a fixed $\psi$, $\varepsilon\iint u_\varepsilon\,\psi_{xx}$, tends to zero (ours). A weak residual avoids the growth but vanishes for every weak solution above, admissible or not, so it needs an entropy condition (ours).

**References for this section.**

- A. Bressan, *Hyperbolic Conservation Laws: An Illustrated Tutorial*, lecture notes, Penn State University, 2009. Text read for the integral form, characteristics and the shock-formation example, the definitions of weak solution, the Rankine–Hugoniot condition, the family of weak solutions, vanishing viscosity, the entropy inequality and its jump form, the stability (chord) condition, and Theorem 4 on well-posedness of the scalar problem. Text read for the formulas.
- Standard background, not read for this lecture: Kruzkov’s family of entropies $|u - c|$ and his condition, the two uses of the name Oleinik condition, and the physical sign of entropy. No held text states them.
- Ours: the straight characteristics, the breaking time and the blow-up of $u_x$, the Rankine–Hugoniot condition from the integral form, the entropy inequality from the viscous equation, the superposition of Kruzkov’s entropies, the Burgers worked examples, the Kruzkov check of the Riemann problem, the residual of a jump with the wrong speed, and the residual norms of the viscous travelling wave; all checked by script except the entropy inequality, a derivation.

## S9. The adjoint method for PDE-constrained inverse problems

**In short.** For one output of a PDE solution, such as its mean, the solution of a second linear problem, the adjoint problem, weights the residual to give the output error. The same adjoint solution gives the output’s gradient with respect to any number of parameters for one extra solve.

We keep S2’s linear operator $L$ on $(0, 1)$ with homogeneous boundary conditions and S5’s residual $r = L\tilde u - f$ and error $e = \tilde u - u$ of an approximation $\tilde u$. An output is a number computed from $u$, here $J(u) = (g, u)$ with a weight $g$. The parameters are $\mathbf{m} = (m_1, \dots, m_{n_{\mathbf{m}}})$. Time-dependent adjoints (backwards in time; Johnson, text read) are left out.

### Adjoint problems and their boundary conditions

S2 defined the adjoint operator by $(\Psi, Lu) = (L^*\Psi, u)$ for all $u$ and $\Psi$ meeting their homogeneous conditions, the adjoint conditions being those that make the boundary terms of the integration by parts vanish. If $L^*$ is invertible, the adjoint problem $L^*\Psi = g$ has one solution, and $$
J(u) = (L^*\Psi, u) = (\Psi, Lu) = (\Psi, f) ,
$$ so one adjoint solve gives $J$ for every source $f$ (Giles and Pierce, text read).

A boundary output changes the adjoint conditions. Take $-u'' = f$ with $u(0) = 0$, $u'(1) = 0$ and $J(u) = (g, u) + u(1)$. For $\Psi(0) = 0$, integration by parts gives (ours) $$
(\Psi, -u'') = (-\Psi'', u) + \big[\Psi' u - \Psi u'\big]_0^1 = (-\Psi'', u) + \Psi'(1)\, u(1) ,
$$ so $J(u) = (\Psi, f)$ when $-\Psi'' = g$, $\Psi(0) = 0$ and $\Psi'(1) = 1$. In general, boundary outputs become inhomogeneous adjoint conditions (Giles and Pierce, text read). For $g = f = 1$, $\Psi = 2s - s^2/2$ and $J = 5/6$, while $\Psi'(1) = 0$ gives $(\Psi, f) = 1/3$, missing $u(1) = 1/2$ (ours).

### The error in an output

If $\tilde u$ meets the boundary conditions of $u$, then $Le = r$, and for the adjoint solution $\Psi$ of $J$, with its conditions (ours) $$
J(\tilde u) - J(u) = (L^*\Psi, e) = (\Psi, Le) = (\Psi, r) .
$$ This is an identity, not a bound. It needs $L$ and $J$ linear, $L^*$ invertible (for $-u''$ with $u'(0) = u'(1) = 0$ the mean has no adjoint, as $(L^*\Psi, 1) = \Psi'(0) - \Psi'(1) = 0 \ne (g, 1)$) and $\tilde u$ smooth enough to integrate by parts, or else $(\Psi, r)$ read as S5’s pairing $\langle r, \Psi \rangle = a(\tilde u, \Psi) - F(\Psi)$ with $a(v, \Psi) = (g, v)$ for all $v$.

For $-u'' = 1$ with zero end values, $u = s(1-s)/2$ and $J(u) = \int_0^1 u = 1/12$. The operator is self-adjoint (S2), so for $g = 1$ also $\Psi = s(1-s)/2$. The approximation $\tilde u = \sin(\pi s)/8$ has $r = (\pi^2/8)\sin(\pi s) - 1$, $\lVert r \rVert = 0.436$ and $J(\tilde u) - J(u) = 1/(4\pi) - 1/12 = -0.00376 = (\Psi, r)$ (ours). Adding $0.1\sin(2\pi s)$ raises $\lVert r \rVert$ to $2.83$ and leaves $J(\tilde u)$ unchanged, because $\Psi$ is symmetric about $s = 1/2$ and the added residual is antisymmetric (ours). The output sees only the residual’s component along $\Psi$, and Cauchy–Schwarz gives $|J(\tilde u) - J(u)| \le \lVert \Psi \rVert\, \lVert r \rVert$ (ours). With wrong end values the integration by parts leaves boundary terms (ours), $$
J(\tilde u) - J(u) = (\Psi, r) - \Psi'(1)\, e(1) + \Psi'(0)\, e(0) ,
$$ here $0.0212$ for $\tilde u + 0.05\,s$, against $(\Psi, r) = -0.00376$.

For a Galerkin solution $u_h$ (S2) in $V_h \subset V$, with $a$ and $F$ integrated exactly, Galerkin orthogonality gives $\langle r, \Psi_h \rangle = 0$ for every $\Psi_h \in V_h$, so $J(u_h) - J(u) = \langle r, \Psi - \Psi_h \rangle$ (ours). Clason takes this step for the weight $g = u - u_h$, whose output error is $-\lVert u - u_h \rVert^2$, and, with an interpolation estimate for $\Psi$, bounds $\lVert u - u_h \rVert$ by $\tfrac12\sum_i h_i^2 \lVert r \rVert_{L^2(I_i)}$ over elements $I_i$ of width $h_i$, an a posteriori estimate (text read). Evaluating the element contributions with an approximate $\Psi$ gives the dual-weighted residual estimate (standard background, not read for this lecture). That $\Psi$ must come from a richer space, as one in $V_h$ gives exactly zero (ours).

### Gradients with respect to parameters

Discretised, the state equation is $A(\mathbf{m})\,\mathbf u = \mathbf b(\mathbf{m})$, $A$ an $n_h \times n_h$ matrix, and $J = \mathbf g^\top \mathbf u$. The forward sensitivities $A\,\partial\mathbf u/\partial m_i = \partial\mathbf b/\partial m_i - (\partial A/\partial m_i)\mathbf u$ cost one solve per parameter. The adjoint method solves once: $$
A^\top \boldsymbol\Psi = \mathbf g , \qquad
\frac{dJ}{dm_i} = -\boldsymbol\Psi^\top\Big(\frac{\partial A}{\partial m_i}\,\mathbf u - \frac{\partial \mathbf b}{\partial m_i}\Big) ,
$$ plus one product per parameter (Johnson, text read). This is the error identity to first order: at $\mathbf{m} + \delta\mathbf{m}$ the old $\mathbf u$ leaves the residual $\delta A\,\mathbf u - \delta\mathbf b$ (ours). For a nonlinear state equation $\mathbf N(\mathbf u, \mathbf{m}) = \mathbf 0$ and an output $J(\mathbf u, \mathbf{m})$ (Johnson, text read) $$
\Big(\frac{\partial \mathbf N}{\partial\mathbf u}\Big)^{\!\top} \boldsymbol\Psi = \Big(\frac{\partial J}{\partial\mathbf u}\Big)^{\!\top} , \qquad
\frac{dJ}{dm_i} = \frac{\partial J}{\partial m_i} - \boldsymbol\Psi^\top \frac{\partial \mathbf N}{\partial m_i} ,
$$ with the Jacobian $\partial\mathbf N/\partial\mathbf u$ invertible at the solution, so the adjoint problem is linear (Sapienza et al., text read). With $n_J$ outputs the adjoint route needs $n_J$ solves and the forward route $n_{\mathbf{m}}$, plus the state solve, so it pays when $n_J \ll n_{\mathbf{m}}$ (Giles and Pierce, text read). Reverse-mode automatic differentiation of the discrete solve gives the same gradient (Johnson, Sapienza et al., text read) when the solve is exact, by a direct solver or an iteration run to convergence, and otherwise the derivative of the truncated iteration (M2 S5).

Example: $A(\mathbf{m}) = \begin{pmatrix} m_1 & 1 \\ -1 & m_2 \end{pmatrix}$, $\mathbf b = (1, 0)^\top$, $J = u_2$, at $\mathbf{m} = (2, 1)$. Then $\mathbf u = (1/3, 1/3)$, $A^\top\boldsymbol\Psi = (0, 1)^\top$ gives $\boldsymbol\Psi = (1/3, 2/3)$, and as $\partial A/\partial m_i$ has a single $1$ at $(i, i)$, $dJ/d\mathbf{m} = (-\Psi_1 u_1, -\Psi_2 u_2) = (-1/9, -2/9)$. Central differences of $J(\mathbf{m}) = 1/(m_1m_2 + 1)$ agree to $10^{-9}$, while $A$ in place of $A^\top$ turns the first component into $+1/9$ and leaves the second (ours).

### Discrete and continuous adjoints

The discrete adjoint transposes the discretised equations. The continuous adjoint derives the adjoint PDE and its boundary conditions, then discretises them. For smooth solutions both should converge to the gradient of the continuous output under grid refinement, but at finite resolution they differ (Giles and Pierce, text read): differentiation and discretisation do not commute in general (Sapienza et al., text read).

For $-(Ku')' = 1$ with zero end values and $J = \int_0^1 u$, a change $\delta K$ gives $-(K\,\delta u')' = (\delta K\, u')'$, and with $-(K\Psi')' = 1$, $\Psi(0) = \Psi(1) = 0$ (ours) $$
\delta J = \big({-(K\Psi')'}, \delta u\big) = \big(\Psi, -(K\,\delta u')'\big) = \big(\Psi, (\delta K\, u')'\big) = -\int_0^1 \delta K\, u'\Psi' .
$$ At $K = 1$, $u' = \Psi' = (1 - 2s)/2$, and $\delta K = s$ gives $-1/24$. Three-point differences on ten cells of width $h = 0.1$, with $K_j$ and $\delta K_j$ taken at cell midpoints and $J = h\sum_i u_i$ ($\mathbf g = h\mathbf 1$), give a discrete $J$ whose derivative, exact from the discrete adjoint, is the midpoint rule for this integral, $-(1 - h^2)/24 = -0.04125$, $1\%$ smaller in size (ours). A continuous-adjoint code with the same piecewise-linear fields gets the same value: the $1\%$ is a quadrature gap between the derivatives of two outputs, not between two adjoint codes (ours). In general, a finite-difference test, which checks the discrete value, confirms a discrete adjoint to rounding, a continuous one only up to the discretisation error, an advantage of the discrete route (Giles and Pierce, text read).

### Inverse problems and PINNs

An inverse problem fits $\mathbf{m}$ to data $d_j$ at grid nodes $s_j$, say by minimising $J = \tfrac12\sum_j (u(s_j; \mathbf{m}) - d_j)^2$. Its $\partial J/\partial\mathbf u$, the adjoint right-hand side, is the misfits $u(s_j) - d_j$ at those nodes (ours), and each gradient costs one forward and one adjoint solve. The search can stop in a local minimum, or fail when the data do not determine $\mathbf{m}$ (identifiability). A PINN instead trains the unknown parameters with the network and needs no adjoint solver (pn1); t3 compares the two routes.

**References for this section.**

- M. B. Giles and N. A. Pierce, *An introduction to the adjoint approach to design*, Flow, Turbulence and Combustion 65 (2000), 393–415 (author’s copy). Text read for the discrete duality $\mathbf v^\top\mathbf f = \mathbf g^\top\mathbf u$ and its cost with many sources and few outputs, the continuous adjoint identity and $(v, f) = (g, u)$, boundary outputs as inhomogeneous adjoint conditions, and the comparison of the discrete and continuous approaches. Text read for the displays (pp. 395, 403 and 405).
- S. G. Johnson, *Notes on Adjoint Methods for 18.335*, MIT lecture notes, updated 30 April 2021. Text read for the adjoint equation and gradient for $A(p)x = b$ and for nonlinear equations, the cost independent of the number of parameters, reverse-mode differentiation, and the backward-in-time adjoint of time-dependent problems. Text read for the displays (p. 2).
- Sapienza et al., *Differentiable programming for differential equations: a review*, arXiv:2406.09699 (version 2). Text read for the linearity of the discrete adjoint system, the equivalence of the discrete adjoint and reverse-mode differentiation, and the non-commuting of discretisation and differentiation.
- C. Clason, *Introduction to Finite Element Methods*, lecture notes, arXiv:1709.08618 (version 2). Text read for the duality argument that writes the squared $L^2$ error as the residual tested with a dual solution minus its interpolant, and the resulting a posteriori estimate.
- Standard background, not read for this lecture: the dual-weighted residual method. No held text names it.
- Ours: the boundary-output adjoint, the Neumann counterexample, the output error identity with its boundary term and examples, the Galerkin form and the zero estimate of an adjoint in $V_h$, the residual reading of the gradient, the $2 \times 2$ gradient, and the coefficient gradient with its derivation and discrete counterpart; all checked by script.

## Appendix A. Named PDEs

**In short.** The table lists the named equations that the pinns, foundation-model, and thrombosis lectures use as benchmarks or models, each with its type and the data that turn it into a problem. Most lectures name these equations without stating them.

Time is $\tau$, the domain is $\Omega \subset \mathbb{R}^n$ with outer unit normal $\mathbf{o}$, and $\varepsilon > 0$ is a diffusion coefficient or kinematic viscosity. Papers scale these equations differently, so a lecture’s coefficients may differ from the table’s. Types are S7’s, read from the highest derivatives, for nonlinear equations by our convention: hyperbolic also covers first-order equations with real characteristic speeds, and other marks equations that S7 does not classify. “One boundary condition” means one Dirichlet, Neumann, or Robin condition at each boundary point (S4), and periodic means that the domain wraps around and has no boundary. The last column lists the lecture notes that state the equation, model with it, or report a result on it, not those that only name it.

| Equation | Form | Type | Data | Lectures |
|----|----|----|----|----|
| Poisson (Laplace for $f = 0$) | $-\Delta u = f$ | elliptic | one boundary condition, no initial data; with Neumann data $\mathbf o\cdot\nabla u = g$ a solution exists only if $\int_\Omega f + \int_{\partial\Omega} g = 0$, and then only up to a constant (S4) | pn1, pn3, pn4, pn5, fm1, fm2, fm3, t5 |
| Heat | $u_\tau = \varepsilon\Delta u + f$ | parabolic | $u(\cdot, 0)$ and one boundary condition | pn1, fm1, fm3, fm4 |
| Wave | $u_{\tau\tau} = \vartheta^2\Delta u$ | hyperbolic | $u(\cdot, 0)$, $u_\tau(\cdot, 0)$, and one boundary condition | pn1, pn3, pn6, fm2 |
| Advection (transport) | $u_\tau + \boldsymbol\vartheta\cdot\nabla u = 0$ | hyperbolic (first order) | $u(\cdot, 0)$; $u$ only where the flow enters, $\boldsymbol\vartheta\cdot\mathbf{o} < 0$ (S7) | pn1, pn3, pn6, fm1 |
| Advection–diffusion–reaction | $u_\tau + \boldsymbol\vartheta\cdot\nabla u = \varepsilon\Delta u + f(u)$ | parabolic; semilinear, nonlinear when $f$ is | $u(\cdot, 0)$ and one boundary condition, outflow included; as $\varepsilon \to 0$ the outflow condition leaves a boundary layer of width about $\varepsilon/\lvert\boldsymbol\vartheta\rvert$, and the limit keeps only the inflow condition (ours, A-B1) | pn1, pn2, pn3, pn4, pn5, pn6, fm1, fm2, fm3, fm4, t1, t2, t3, t5, t6, t7, t9 |
| Burgers | $u_\tau + (u^2/2)_x = \varepsilon u_{xx}$, for smooth $u$ the same as $u_\tau + u u_x = \varepsilon u_{xx}$ | parabolic, nonlinear; for $\varepsilon = 0$ a hyperbolic conservation law (S8) | $u(\cdot, 0)$; one condition at each end, or periodic; for $\varepsilon = 0$ a value only at an end where characteristics enter, set by the sign of $u$, and with shocks only in a weak sense, so the solution need not attain it (standard background, not read for this lecture; S7’s counting rule covers constant coefficients only) | pn1, pn2, pn3, pn4, pn5, pn6, fm2, fm3, fm4, t5 |
| Allen–Cahn | $u_\tau = \varepsilon\Delta u + u - u^3$ | parabolic; the row above with $\boldsymbol\vartheta = 0$ and $f(u) = u - u^3$ | $u(\cdot, 0)$ and one boundary condition, or periodic | pn1, pn3, pn5, fm1, t5 |
| Kuramoto–Sivashinsky | $u_\tau + u u_x + u_{xx} + u_{xxxx} = 0$ | other (fourth order; $u_{xx}$ anti-diffusive, $u_{xxxx}$ damping) | $u(\cdot, 0)$; periodic, or two conditions at each end (standard background, not read for this lecture) | pn3 |
| Helmholtz | $-\Delta u - k^2 u = f$ | elliptic; with $u = 0$ on the boundary coercive for $k^2 < \lambda_1$ (S3), not unique at each $k^2 = \lambda_j$; with Neumann data never coercive for $k > 0$, since $v = 1$ gives $\lVert\nabla v\rVert^2 - k^2\lVert v\rVert^2 = -k^2\lvert\Omega\rvert$ (ours, A-H1) | one boundary condition; with Neumann data $u$ is unique unless $k^2$ is a Neumann eigenvalue (ours, A-H1); on an unbounded domain a radiation condition (outside M1) | pn3, pn5, fm1, fm2, fm3, t5 |
| Schrödinger | $\mathrm{i}\,u_\tau = -\Delta u$, $u$ complex, often with a potential or a term in $\lvert u\rvert^2 u$ | other (dispersive: with the inner product $\int u\bar v$ the norm $\lVert u(\tau)\rVert$ stays constant, so there is no decay or smoothing; ours, A-S1) | $u(\cdot, 0)$ and one boundary condition, or periodic (standard background, not read for this lecture) | pn1 |
| Darcy flow | $-\nabla\cdot(K\nabla u) = f$, $0 < K_{\min} \le K(x) \le K_{\max}$, or $K(x)$ a symmetric matrix with eigenvalues in that range; $u$ a pressure, $-K\nabla u$ the flux | elliptic | as Poisson | pn2, fm3 |
| Stefan problem (one phase, Stefan number scaled to 1) | $u_\tau = u_{xx}$ on $0 < x < \Theta(\tau)$; $u = 0$ and $\Theta' = -u_x$ at $x = \Theta(\tau)$ | parabolic, free boundary; nonlinear, since the domain depends on the solution | $u(\cdot, 0) > 0$ on $(0, \Theta(0))$, $\Theta(0) > 0$, a condition at $x = 0$; the front $\Theta$ is unknown and fixed by the two conditions on it, and $u > 0$ gives $\Theta' \ge 0$ (standard background, not read for this lecture; the sign ours) | pn4 |
| Taylor–Green vortex | velocity $\mathbf u = (\sin x\cos y, -\cos x\sin y)\,e^{-2\varepsilon\tau}$, pressure $p = \tfrac14(\cos 2x + \cos 2y)\,e^{-4\varepsilon\tau}$ up to a constant, on the periodic square $(0, 2\pi)^2$ | as Navier–Stokes (an exact 2D solution with $\mathbf b = 0$; ours, A-TG) | none: its value at $\tau = 0$ is the initial datum | pn1, fm2 |
| Kolmogorov flow | Navier–Stokes on the periodic square $(0, 2\pi)^2$ with body force $\mathbf b = (\sin(ky), 0)$, $k$ a positive integer | as Navier–Stokes | periodic; initial velocity with $\nabla\cdot\mathbf u = 0$ | pn2, pn3, t2 |
| Eikonal | $\vartheta(x)\lvert\nabla u\rvert = 1$, $\vartheta > 0$ the local speed | other (first order, fully nonlinear) | $u = 0$ on a source set, no initial data; the solution is the viscosity solution, the travel time, among many that hold almost everywhere (A-E1) | pn2, pn3, pn4, pn6, fm4 |
| Navier–Stokes | incompressible Navier–Stokes equations, density 1: $\mathbf u_\tau + (\mathbf u\cdot\nabla)\mathbf u + \nabla p = \varepsilon\Delta\mathbf u + \mathbf b$, $\nabla\cdot\mathbf u = 0$, with velocity $\mathbf u$, pressure $p$, body force $\mathbf b$; treated in M5 (to be written) | other: a parabolic momentum equation with the constraint $\nabla\cdot\mathbf u = 0$ and no evolution equation for $p$ (our summary; the classification is M5’s) | $\mathbf u(\cdot, 0)$ with $\nabla\cdot\mathbf u = 0$; velocity on the boundary, or periodic; $p$ only up to a constant | pn1, pn2, pn4, pn6, fm1, fm2, fm3, fm4, t1, t2, t3, t5, t7, t9 |

Poisson, heat, advection, Burgers, and Darcy are text read. Meinlschmidt calls $-\nabla\cdot(K\nabla u) = f$ with a boundary condition a linear elliptic equation, with Poisson’s equation ($K = 1$) the simplest in that class, and gives the heat equation Dirichlet, Neumann, and Robin conditions. Clason calls the heat equation with an initial condition parabolic, since $-\Delta$ is elliptic and only the first time derivative appears, and prescribes the steady advection–reaction solution only on the inflow boundary. Bressan writes the inviscid Burgers equation as $u_\tau + (u^2/2)_x = 0$, with $u$ constant along characteristic lines of slope $u$, and calls a system of conservation laws strictly hyperbolic when the Jacobian of the flux has real distinct eigenvalues. For Burgers that Jacobian is the real number $u$ (ours). Clason’s reason makes the other rows with $\varepsilon\Delta$, real coefficients, and one time derivative parabolic (ours). Entries marked ours are derived here, those with an A- label checked by script, and the rest of the table is standard background, not read for this lecture.

For Helmholtz with $u = 0$ on the boundary, $\lVert\nabla v\rVert^2 - k^2\lVert v\rVert^2$ is coercive for $k^2 < \lambda_1$ by S3’s Poincaré inequality, and at $k^2 = \lambda_1$ uniqueness fails: on $(0, 1)$, $\sin(\pi x)$ solves the problem with $k = \pi$ and $f = 0$ (A-H1). If $k^2$ is not a Dirichlet eigenvalue, S3’s eigenbasis gives $u_j = f_j/(\lambda_j - k^2)$ and $\lVert u \rVert \le \lVert f \rVert/\min_j\lvert\lambda_j - k^2\rvert$, a constant that grows near a resonance (S5; ours, A-H2). On $(0, 1)$ with $u = 0$ at both ends, $\min(x, 1 - x)$ and its negative both satisfy the eikonal equation $\lvert u'\rvert = 1$ away from $x = 1/2$, so a residual cannot select the travel time. The travel time is the limit as $\varepsilon \to 0$ of solutions of $\lvert u'\rvert = 1 + \varepsilon u''$, the viscosity solution (ours, A-E1; the name is standard background, not read for this lecture).

Darcy flow in fm3 writes the coefficient $a$, and t1 and t3 use Darcy’s law only as a drag term inside a clot. The Cahn–Hilliard equation stays in t3 and t9.

**References for this appendix.**

- A. Bressan, *Hyperbolic Conservation Laws: An Illustrated Tutorial* (as S6). Text read for the inviscid Burgers equation and its characteristics, and for strictly hyperbolic systems.
- C. Clason, *Introduction to Finite Element Methods* (as S1). Text read for the heat equation as a parabolic equation and the inflow condition of advection–reaction.
- H. Meinlschmidt, *A Primer on Functional Analytic Methods for PDEs* (as S1). Text read for the Darcy and Poisson forms as elliptic and the boundary conditions of the heat equation.
- Standard background, not read for this lecture: the forms, types and data of the rows that are neither text read nor marked ours, and the name viscosity solution. No held text states them.
- Ours: the entries marked ours in the table and in the two paragraphs below it; those with an A- label are checked by script.
