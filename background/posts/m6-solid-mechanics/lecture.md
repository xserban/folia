# Solid mechanics and constitutive models

Source: https://xserban.github.io/folia/background/posts/m6-solid-mechanics/ · Version 0.3 (2026-12-12) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Han et al. 2024, §5, ¶3], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.

*The introduction may be added in later versions.*

## Reader’s guide

| Lecture           | Sections   | Pointer                                                                      |
|-------------------|------------|------------------------------------------------------------------------------|
| pn1               | S2, S5     | thin-walled tube (S2), standard linear solid and its Kelvin–Voigt limit (S5) |
| pn3               | S2, S4, S6 | first Piola–Kirchhoff stress in Cauchy’s equation                            |
| pn6               | S1, S3     |                                                                              |
| t1                | S3, S5     | multi-mode Maxwell clot law (S5)                                             |
| t3                | S5         | viscoelastic modulus (S5)                                                    |
| t4                | S1-S6      | viscoelastic clots of t4 §4 (S5)                                             |
| t9                | S1, S3, S4 | isochoric–volumetric split (S3)                                              |
| t6                | S2, S3     | wall stress (S2)                                                             |
| cm1, cm3, cm5–cm9 | S1-S6      | cardiac fibre laws, active stress and solvers stay in cm6 and cm8            |

## S1. Kinematics and strain

**In short.** The deformation gradient, the matrix of derivatives of a material point’s new position with respect to its old one, describes how a small neighbourhood is stretched, sheared, rotated, and changed in volume. A strain measure should vanish when the body only rotates: the Green–Lagrange strain does at any size of deformation, while the small-strain tensor, its linearisation, is accurate only when the strain is small and the squared rotation angle much smaller than the strain.

The running example is a thin strip of an incompressible, isotropic soft material pulled from 10 mm to 15 mm along its length and free on its sides, as in t4.

### Deformation gradient, stretch and volume

The unloaded body occupies the reference configuration, in which a material point has position $\mathbf X$. After deformation the same point is at $\mathbf x$ in the current configuration, and its displacement is $\mathbf u = \mathbf x - \mathbf X$ (Ogden, and Mihai and Goriely). The deformation gradient is the $3 \times 3$ matrix $\mathbf F = \partial\mathbf x/\partial\mathbf X$, with entries $F_{ij} = \partial x_i/\partial X_j$. It maps a short material segment $d\mathbf X$ to $d\mathbf x = \mathbf F\,d\mathbf X$, and the displacement gradient, taken with respect to $\mathbf X$, is $\nabla\mathbf u = \mathbf F - \mathbf I$ (Mihai and Goriely). A segment along a unit direction $\mathbf M$ changes its length by the factor $\lambda = |\mathbf F\mathbf M|$, its stretch (Ogden). $J = \det\mathbf F > 0$ is the ratio of a small volume after deformation to the same volume before, and an incompressible material keeps $J = 1$ at every point (Ogden).

For the strip, with orthonormal axes $\mathbf e_1$ along its length and $\mathbf e_2, \mathbf e_3$ across, $\mathbf F = \mathrm{diag}(\lambda, \lambda^{-1/2}, \lambda^{-1/2})$: the axial stretch is $\lambda = 1.5$, and by isotropy the two sides shrink equally, by $\lambda^{-1/2} = 0.816$, so that $J = 1$. When $\mathbf F$ is the same at every point, the deformation is homogeneous, $\mathbf x = \mathbf F\mathbf X$ up to a translation. Four homogeneous modes recur in the lectures, all with $J = 1$ (names standard background, not read, and $J$ ours):

| Mode                         | $\mathbf F$ |
|------------------------------|---------|
| uniaxial tension (the strip) | $\mathrm{diag}(\lambda, \lambda^{-1/2}, \lambda^{-1/2})$ |
| equibiaxial tension          | $\mathrm{diag}(\lambda, \lambda, \lambda^{-2})$ |
| pure shear (planar tension)  | $\mathrm{diag}(\lambda, 1, \lambda^{-1})$ |
| simple shear, amount $\gamma$ | $\mathbf I + \gamma\,\mathbf e_1\mathbf e_2^{\top}$ |

### Rotation, the Cauchy–Green tensor and invariants

$\mathbf F$ mixes stretch with rotation. The polar decomposition writes it in one way only as $\mathbf F = \mathbf R\mathbf U$, with $\mathbf R$ a rotation ($\mathbf R^{\top}\mathbf R = \mathbf I$, $\det\mathbf R = 1$) and $\mathbf U$ symmetric and positive definite, whose eigenvalues are the principal stretches $\lambda_i$ (Ogden, and Mihai and Goriely). These are the singular values of $\mathbf F$: if $\mathbf F = \mathbf W\boldsymbol\Sigma\mathbf V^{\top}$, then $\mathbf R = \mathbf W\mathbf V^{\top}$ and $\mathbf U = \mathbf V\boldsymbol\Sigma\mathbf V^{\top}$ (ours). The strip has $\mathbf R = \mathbf I$; simple shear, the only mode with a non-diagonal $\mathbf F$, also rotates the material. The right Cauchy–Green tensor $\mathbf C = \mathbf F^{\top}\mathbf F = \mathbf U^2$ drops $\mathbf R$, and a rigid rotation $\mathbf Q$ applied after the deformation, $\mathbf F \to \mathbf Q\mathbf F$, leaves it unchanged (Ogden). Its principal invariants (Ogden, and Mihai and Goriely) $$
I_1 = \operatorname{tr}\mathbf C = \textstyle\sum_i \lambda_i^2, \qquad I_2 = \tfrac12\big[(\operatorname{tr}\mathbf C)^2 - \operatorname{tr}(\mathbf C^2)\big] = \lambda_1^2\lambda_2^2 + \lambda_2^2\lambda_3^2 + \lambda_3^2\lambda_1^2, \qquad I_3 = \det\mathbf C = \lambda_1^2\lambda_2^2\lambda_3^2 = J^2
$$ depend only on the eigenvalues $\lambda_i^2$ of $\mathbf C$. If the material is rotated before loading by $\mathbf Q_0$, $\mathbf F \to \mathbf F\mathbf Q_0^{\top}$, $\mathbf C$ becomes $\mathbf Q_0\mathbf C\mathbf Q_0^{\top}$ but keeps its eigenvalues (Ogden; eigenvalues ours). In M3 S4’s terms, $\mathbf C$ is invariant under the first rotation and $I_1, I_2, I_3$ under both: a law written through $\mathbf C$ is objective, one written through the invariants also isotropic (S3). For the strip, $I_1 = \lambda^2 + 2/\lambda = 3.583$ and $I_2 = 2\lambda + \lambda^{-2} = 3.444$ at $\lambda = 1.5$, t4’s values (ours).

### Green–Lagrange strain and small strain

The Green–Lagrange strain $\mathbf E = \tfrac12(\mathbf C - \mathbf I)$ is zero exactly when $\mathbf C = \mathbf I$, that is, when $\mathbf F$ is a rotation (ours). Substituting $\mathbf F = \mathbf I + \nabla\mathbf u$ gives (ours) $$
\mathbf E = \underbrace{\tfrac12\big(\nabla\mathbf u + \nabla\mathbf u^{\top}\big)}_{\boldsymbol\varepsilon} + \tfrac12\,\nabla\mathbf u^{\top}\nabla\mathbf u, \qquad \tfrac{1}{2\sqrt3}\lVert\nabla\mathbf u\rVert_F^2 \le \lVert\mathbf E - \boldsymbol\varepsilon\rVert_F \le \tfrac12\lVert\nabla\mathbf u\rVert_F^2 .
$$ The small-strain tensor $\boldsymbol\varepsilon$ of linear elasticity is the linear part (Mihai and Goriely, and Roylance), the symmetric part of $\nabla\mathbf u$; the skew part $\tfrac12(\nabla\mathbf u - \nabla\mathbf u^{\top})$ describes a small rotation to first order (ours). The bounds hold for every $\mathbf F$ in three dimensions (ours), so $\boldsymbol\varepsilon$ is close to $\mathbf E$ exactly when the whole of $\nabla\mathbf u$, rotation included, is small. A rigid rotation by $30^\circ$ about $\mathbf e_3$ has $\mathbf E = \mathbf 0$, but $\varepsilon_{11} = \varepsilon_{22} = \cos 30^\circ - 1 = -0.134$ (ours): the linear measure reports a 13% shortening of a body that has not deformed. For a rotation by $\theta$ these entries are $\cos\theta - 1 \approx -\theta^2/2$, so, relative to the strain, $\boldsymbol\varepsilon$ is accurate only if $\theta^2 \ll \lVert\mathbf E\rVert_F$: for $\theta = 0.1\ \mathrm{rad}$ after a stretch $\lambda = 1.001$, $E_{11} = 0.0010$ but $\varepsilon_{11} = -0.0040$ (ours).

For the strip at $\lambda = 1.5$ three common axial strains differ: the engineering strain $\lambda - 1 = 0.5$, which here equals $\varepsilon_{11}$, the Green–Lagrange strain $E_{11} = (\lambda^2 - 1)/2 = 0.625$, and the logarithmic strain $\ln\lambda = 0.405$ (ours).

**References for this section.**

- R. W. Ogden, *Nonlinear continuum mechanics and modeling the elasticity of soft biological tissues with a focus on artery walls*, in G. A. Holzapfel and R. W. Ogden (eds.), *Biomechanics: Trends in Modeling and Simulation*, Springer, 2017, doi:10.1007/978-3-319-41475-1_3 (© Springer; free copy on the Graz summer-school site, text read). Text read for the reference and current configurations, the deformation gradient and the gradient with respect to the reference position, the volume ratio and incompressibility, the stretch of a material segment, the right Cauchy–Green tensor, its principal invariants, the polar decomposition, and the superposed rotation and the change of reference configuration, with objectivity and isotropy. Text read for the formulas.
- L. A. Mihai and A. Goriely, *How to characterize a nonlinear elastic material? A review on nonlinear constitutive parameters in isotropic finite elasticity*, Proc. R. Soc. A 473 (2017) 20170607, doi:10.1098/rspa.2017.0607 (CC BY 4.0). Text read for the displacement and its gradient with respect to $\mathbf X$, the polar decomposition, the invariants in terms of the principal stretches, and the family of strain tensors with its small-deformation limit.
- D. Roylance, *The Kinematic Equations*, MIT OpenCourseWare 3.11 Mechanics of Materials, 2000 (CC BY-NC-SA 4.0). Text read for strain as a displacement gradient and for the infinitesimal strain as the linear part of the Lagrangian strain, which fails at large displacement gradients. Text read for the formulas.
- Standard background, not read for this lecture: the names of the homogeneous deformation modes.
- Ours: the volume ratio of the four modes, the equal side stretches of the strip by isotropy, the SVD form of the polar decomposition, the invariance of the eigenvalues of $\mathbf C$ under a similarity, the strip’s stretches and invariants, the expansion of $\mathbf E$ and its bound, the skew part as a small rotation, the relative condition and its example, the rotation example, and the strip’s strains; all checked by script.

## S2. Stress, balance of momentum, the boundary-value problem and the thin-walled tube

**In short.** Stress is force per unit area on an imagined cut through a body, per unit deformed area (Cauchy stress) or undeformed area (first Piola–Kirchhoff stress). Newton’s second law for every piece of the body gives the balance of momentum that solvers start from, and for a thin-walled tube under pressure the hoop stress $p_\mathrm{in} r/h$ of the loaded tube.

### Traction and the Cauchy stress

Cut S1’s strip by a plane with outward unit normal $\mathbf n$: the removed piece exerts on the kept piece a force per unit area, the traction $\mathbf t$. It depends linearly on the orientation of the cut, $\mathbf t = \boldsymbol\sigma\mathbf n$, where the $3 \times 3$ matrix $\boldsymbol\sigma$ is the Cauchy stress (Ogden, Roylance, text read): $\sigma_{ij}$ is the $i$-component of the traction on a face with normal along the $j$-th axis. Diagonal entries are normal stresses, positive in tension, the others shear stresses (Roylance, text read). Without couple stresses or body couples, moment balance makes $\boldsymbol\sigma$ symmetric (Ogden, Roylance, text read).

### The two Piola–Kirchhoff stresses

Per unit reference (undeformed) area the same force gives the first Piola–Kirchhoff stress or nominal stress (Ogden, text read; ours, checked), $$
\mathbf P = J\,\boldsymbol\sigma\,\mathbf F^{-\top},
$$ with $\mathbf F$ and $J = \det\mathbf F$ from S1: an area element $dA$ with outward reference normal $\mathbf N$ becomes $\mathbf n\,da = J\mathbf F^{-\top}\mathbf N\,dA$ (Nanson’s formula, standard background, not read), and $\boldsymbol\sigma\mathbf n\,da = \mathbf P\mathbf N\,dA$. $\mathbf P$ is not symmetric in general. The second Piola–Kirchhoff stress $\mathbf S = \mathbf F^{-1}\mathbf P = J\mathbf F^{-1}\boldsymbol\sigma\mathbf F^{-\top}$ is symmetric but not a force per area, and S3 pairs it with the Green–Lagrange strain. In the strip at $\lambda = 1.5$, S3’s neo-Hookean law with $G = 10$ kPa gives $P_{11} = 10.56$ kPa. The cross-section has shrunk to $1/\lambda$ of its reference area, so $\sigma_{11} = \lambda P_{11} = 15.83$ kPa, and $S_{11} = P_{11}/\lambda = 7.04$ kPa (ours).

### Balance of linear momentum

Newton’s second law for every piece of the body, with the divergence theorem, gives the balance of linear momentum at every point (Ogden, Roylance, text read for the static case): $$
\operatorname{div}\boldsymbol\sigma + \mathbf b = \rho\,\ddot{\mathbf u}, \qquad \operatorname{Div}\mathbf P + \mathbf b_0 = \rho_0\,\ddot{\mathbf u} .
$$ $\operatorname{div}$ differentiates each row with respect to $\mathbf x$, $(\operatorname{div}\boldsymbol\sigma)_i = \sum_j \partial\sigma_{ij}/\partial x_j$, and $\operatorname{Div}$ and $\nabla$ with respect to $\mathbf X$, $(\nabla\mathbf v)_{ij} = \partial v_i/\partial X_j$ as for $\mathbf F$ in S1. $\rho$ is the density, $\mathbf b$ the body force per unit volume, $\ddot{\mathbf u}$ the acceleration of a material point (at fixed $\mathbf X$), $\rho_0 = J\rho$ (mass conservation), and $\mathbf b_0 = J\mathbf b$. Since $\operatorname{Div}\mathbf P = J\operatorname{div}\boldsymbol\sigma$ (Ogden, text read; ours, checked), the two forms are one law. Static and quasi-static analyses set $\ddot{\mathbf u} = \mathbf 0$ (inertial term: standard background, not read).

### Boundary-value problem and virtual work

On one part $\Gamma_u$ of the boundary of the reference body $\Omega_0$ the displacement is prescribed, $\mathbf u = \bar{\mathbf u}$ (an essential condition), and on the rest, $\Gamma_t$, the traction per unit reference area, $\mathbf P\mathbf N = \bar{\mathbf t}_0$ (a natural condition), zero on the strip’s free sides. A fixed $\bar{\mathbf t}_0$ is a dead load. A pressure $p_\mathrm{in}$ on the deformed surface gives $\bar{\mathbf t}_0 = -p_\mathrm{in}J\mathbf F^{-\top}\mathbf N$, which depends on $\mathbf u$ (ours). With a material law (S3) for $\mathbf P$ as a function of $\mathbf F = \mathbf I + \nabla\mathbf u$, the static balance and these boundary conditions form the boundary-value problem of elasticity for $\mathbf u$ (Samaniego et al., text read, linear case), for an incompressible material also for S3’s multiplier $p$ with $J = 1$.

Multiplying the static balance by a virtual displacement $\mathbf v$, any field zero on $\Gamma_u$, and integrating over $\Omega_0$ with $(\operatorname{Div}\mathbf P)\cdot\mathbf v = \operatorname{Div}(\mathbf P^{\top}\mathbf v) - \operatorname{tr}(\mathbf P^{\top}\nabla\mathbf v)$ and the divergence theorem $\int_{\Omega_0}\operatorname{Div}\mathbf w\,dV = \int_{\partial\Omega_0}\mathbf w\cdot\mathbf N\,dA$ gives, for every such $\mathbf v$ (ours), $$
\int_{\Omega_0} \operatorname{tr}\big(\mathbf P^{\top}\nabla\mathbf v\big)\,dV = \int_{\Omega_0} \mathbf b_0\cdot\mathbf v\,dV + \int_{\Gamma_t} \bar{\mathbf t}_0\cdot\mathbf v\,dA ,
$$ with $\operatorname{tr}(\mathbf P^{\top}\nabla\mathbf v) = \sum_{i,j}P_{ij}(\nabla\mathbf v)_{ij}$. Internal virtual work equals the work of the loads: this weak form is the principle of virtual work (Samaniego et al., text read). It needs only first derivatives of $\mathbf u$, $\operatorname{Div}\mathbf P$ second (ours).

### The thin-walled tube

Cut a unit length of tube (inner radius $r$, wall thickness $h$, internal pressure $p_\mathrm{in}$, none outside) along a diameter. The pressure pushes one half off the cut with $p_\mathrm{in}$ times the projected width $2r$, which the two wall sections hold with the circumferential (hoop) stress $\sigma_\theta$: $$
2\,\sigma_\theta\,h = 2\,p_\mathrm{in}\,r, \qquad \sigma_\theta = \frac{p_\mathrm{in}\,r}{h} .
$$ This is Laplace’s law, derived so by Roylance without a material law (text read). By the radial balance, $p_\mathrm{in} r/h$ is exactly the mean Cauchy hoop stress through the wall for any material in static equilibrium, with $r$ and $h$ of the loaded tube (ours). With unloaded values, for an incompressible wall at fixed length and inner stretch 1.2, it is about 1.4 times too low (ours). For $h \ll r$ the hoop stress is nearly uniform (ours), and the radial stress, $-p_\mathrm{in}$ inside, small against it (Roylance, text read).

**References for this section.**

- R. W. Ogden, *Nonlinear continuum mechanics and modeling the elasticity of soft biological tissues with a focus on artery walls*, in G. A. Holzapfel and R. W. Ogden (eds.), *Biomechanics: Trends in Modeling and Simulation*, Springer, 2017, doi:10.1007/978-3-319-41475-1_3 (© Springer; free copy on the Graz summer-school site, text read). Text read for Cauchy’s stress theorem, symmetry of the Cauchy stress by the balance of moments, the static balance in the current and reference forms with the nominal and the second Piola–Kirchhoff stress (his $\mathbf S$ is our $\mathbf P^{\top}$ and his $\mathbf P$ our $\mathbf S$), the radial balance of a thick tube in the deformed radii, and the membrane approximation of a thin-walled tube in reference dimensions (text read for the formulas).
- D. Roylance, *The Equilibrium Equations*, MIT OpenCourseWare 3.11 Mechanics of Materials, 2000 (CC BY-NC-SA 4.0). Text read for the traction, normal and shear stress, Cauchy’s relation, the symmetry of the stress matrix, the static balance through the divergence theorem, and its localisation (text read for the formulas).
- D. Roylance, *Pressure Vessels*, MIT OpenCourseWare 3.11 Mechanics of Materials, 2001 (CC BY-NC-SA 4.0). Text read for the sign convention, the half-vessel force balance, the hoop stress $pr/b$, its independence of the material, and the thin-wall condition (text read for the formulas).
- E. Samaniego, C. Anitescu, S. Goswami, V. M. Nguyen-Thanh, H. Guo, K. Hamdia, T. Rabczuk, and X. Zhuang, *An energy approach to the solution of partial differential equations in computational mechanics via machine learning: concepts, implementation and applications*, arXiv:1908.10407 (version 2), 2019. Text read for the boundary-value problem of linear elasticity with displacement and traction conditions and for the weak form as the principle of virtual work.
- Standard background, not read for this lecture: the area map between reference and current surface elements (Nanson’s formula), body couples, mass conservation, the inertial term of the balance, and the quasi-static approximation; textbook pointer: G. A. Holzapfel, *Nonlinear Solid Mechanics: A Continuum Approach for Engineering*, Wiley, 2000, ISBN 978-0-471-82319-3 (catalogue-confirmed, not read).
- Ours: the tetrahedron and moment checks, the area-map argument, the strip’s three stresses, the first-order agreement of the stresses, the identity between the two forms of the balance, the virtual-work equation from the balance, the reference traction of a pressure on the deformed surface, the mean hoop stress through the wall of the loaded tube in small and finite strain, and the factor for unloaded dimensions; all checked by script.

## S3. Linear and hyperelastic laws, the incompressibility multiplier and the energy form

**In short.** A constitutive law gives the stress a material carries for a given deformation, which closes S2’s balance of momentum. At small strain an isotropic solid needs two constants, at large strain a rubber-like solid stores an energy whose derivative is the stress, and an incompressible solid adds an unknown $p$ that the balance equations and boundary conditions fix.

S2’s momentum balance gives three equations, one per displacement component, while the symmetric Cauchy stress has six independent entries (ours). The missing equations are the constitutive law, the stress as a function of the deformation. Here the law is elastic, without memory (S5 adds it).

### Linear isotropic elasticity

At small strain and small rotation (S1), with the small-strain tensor $\boldsymbol\varepsilon$, the law can be taken linear. A material is isotropic if it responds in the same way in every direction, and then two constants suffice (Roylance, text read). In a pulled bar, Young’s modulus $E$ is axial stress over axial strain, and Poisson’s ratio $\nu$ is the lateral contraction over the axial extension. The shear modulus $G = E/(2(1 + \nu))$ relates shear stress to the engineering shear strain, $\sigma_{12} = G\gamma$ with $\gamma = 2\varepsilon_{12}$, and the bulk modulus $K = E/(3(1 - 2\nu))$ relates the mean stress $\tfrac13\operatorname{tr}\boldsymbol\sigma$ to the volume change $\operatorname{tr}\boldsymbol\varepsilon$ (Roylance, text read). Adding Roylance’s mean part $K\operatorname{tr}(\boldsymbol\varepsilon)\,\mathbf I$ and his deviatoric part $2G\big(\boldsymbol\varepsilon - \tfrac13\operatorname{tr}(\boldsymbol\varepsilon)\,\mathbf I\big)$ gives (ours)

$$
\boldsymbol\sigma = 2G\,\boldsymbol\varepsilon + \lambda_L \operatorname{tr}(\boldsymbol\varepsilon)\,\mathbf I, \qquad \lambda_L = K - \tfrac23 G = \frac{E\nu}{(1 + \nu)(1 - 2\nu)},
$$

the form with the Lamé parameters $\lambda_L$ and $G$ ($\mu$ in many texts) that Haghighat et al. use (text read). As $\nu \to \tfrac12$, $K$ grows without bound, the volume cannot change, and $E = 3G$ (ours).

### Hyperelastic materials

A hyperelastic material stores the work done on it as a strain energy $W(\mathbf F)$, an energy per unit volume of the undeformed (reference) body that it returns on unloading. Without a constraint, S2’s nominal stress is its derivative, entry by entry,

$$
\mathbf P = \frac{\partial W}{\partial \mathbf F}, \qquad P_{ij} = \frac{\partial W}{\partial F_{ij}}
$$

(Ogden, text read). In the same way S2’s $\mathbf S = 2\,\partial W/\partial\mathbf C$ pairs with the Green–Lagrange strain (Ogden, text read). $W$ must not change when a rigid rotation $\mathbf Q$ follows the deformation, $\mathbf F \to \mathbf Q\mathbf F$ (objectivity), which holds exactly when $W$ depends on $\mathbf F$ only through S1’s $\mathbf C = \mathbf F^{\top}\mathbf F$ (Ogden, text read; a constraint in t4). An isotropic material also responds alike when rotated before loading, $W(\mathbf F\mathbf Q_0^{\top}) = W(\mathbf F)$ (S1), and then $W$ depends on $\mathbf C$ only through its three invariants (Ogden, text read),

$$
I_1 = \operatorname{tr}\mathbf C, \qquad I_2 = \tfrac12\big[(\operatorname{tr}\mathbf C)^2 - \operatorname{tr}(\mathbf C^2)\big], \qquad I_3 = \det\mathbf C = J^2 .
$$

With $W_i = \partial W/\partial I_i$, the chain rule needs (Ogden, text read, transposed)

$$
\frac{\partial I_1}{\partial\mathbf F} = 2\mathbf F, \qquad \frac{\partial I_2}{\partial\mathbf F} = 2\big(I_1\mathbf F - \mathbf F\mathbf C\big), \qquad \frac{\partial J}{\partial\mathbf F} = J\,\mathbf F^{-\top},
$$

and S2’s $\mathbf P = J\boldsymbol\sigma\mathbf F^{-\top}$ gives $\boldsymbol\sigma = J^{-1}\mathbf P\mathbf F^{\top}$.

The simplest isotropic law is the neo-Hookean energy $W = \tfrac{G}{2}(I_1 - 3)$ for an incompressible solid (standard background, not read). Some texts write $c_1(I_1 - 3)$, so that $G = 2c_1$ (ours). Mooney–Rivlin adds $c_2(I_2 - 3)$, Yeoh powers of $I_1 - 3$, Demiray an exponential (standard background, not read).

### Incompressibility and the multiplier $p$

Rubber and soft tissue are often modelled as incompressible: $J = \det\mathbf F = 1$ at every point. A stress $-p\,\mathbf I$, equal in all directions, then does no work, so the energy cannot fix it (ours). $p$ is a Lagrange multiplier: an extra unknown that enforces a constraint, whose value the balance equations and boundary conditions fix. With $I_3 = 1$, $W = W(I_1, I_2)$ (Ogden, text read), and with the left Cauchy–Green tensor $\mathbf B = \mathbf F\mathbf F^{\top}$ the derivatives above give

$$
\mathbf P = \frac{\partial W}{\partial \mathbf F} - p\,\mathbf F^{-\top}, \qquad \boldsymbol\sigma = -p\,\mathbf I + 2W_1\mathbf B + 2W_2\big(I_1\mathbf B - \mathbf B^2\big)
$$

(Mihai and Goriely, text read; Ogden, text read), so the neo-Hookean solid has $\boldsymbol\sigma = G\mathbf B - p\,\mathbf I$. Mihai and Goriely’s $-2W_2\mathbf B^{-1}$ form of the last term has the multiplier $p - 2I_2W_2$ (ours).

For S1’s strip, $\mathbf F = \operatorname{diag}(\lambda, \lambda^{-1/2}, \lambda^{-1/2})$ and $\mathbf B = \operatorname{diag}(\lambda^2, \lambda^{-1}, \lambda^{-1})$. Its free sides give $\sigma_{22} = 0$, hence $p = 2W_1/\lambda + 2W_2(\lambda + \lambda^{-2})$, and with S2’s $P_{11} = \sigma_{11}/\lambda$ at $J = 1$, $\mathbf F$ diagonal

$$
\sigma_{11} = 2\big(\lambda^2 - \lambda^{-1}\big)\Big(W_1 + \frac{W_2}{\lambda}\Big), \qquad P = 2\big(\lambda - \lambda^{-2}\big)\Big(W_1 + \frac{W_2}{\lambda}\Big),
$$

the formula t4 prints without derivation (ours). It is also $dw/d\lambda$ for the strip’s energy $w(\lambda) = W(I_1(\lambda), I_2(\lambda))$ (ours). For the neo-Hookean strip with $G = 10$ kPa at $\lambda = 1.5$, $p = G/\lambda = 6.67$ kPa and $P = G(\lambda - \lambda^{-2}) = 10.56$ kPa, S2’s value and Roylance’s for rubber (text read). The pressure, minus the mean stress (Roylance, text read), is $-5.28$ kPa here, not $p$ (ours). For t4’s synthetic energy $W = 2(I_1 - 3) + (I_2 - 3) + e^{(I_1 - 3)^2/2} - 1$ kPa the formula gives t4’s 9.07 kPa at $\lambda = 1.6$ (ours). The ratio $P/(\lambda - \lambda^{-2}) = 2W_1 + 2W_2/\lambda$ is Mihai and Goriely’s shear modulus at stretch $\lambda$: $G$ at every stretch for the neo-Hookean law, stretch-dependent in measured soft tissue (text read; ours for the strip).

At $\lambda = 1 + \varepsilon_{11}$, $P$ and $\sigma_{11}$ are both $3G\varepsilon_{11} + O(\varepsilon_{11}^2)$, so the incompressible neo-Hookean solid has $E = 3G = 30$ kPa, Hooke’s value at $\nu = \tfrac12$ (ours; Mihai and Goriely, text read). $P/(3G\varepsilon_{11})$ is 0.999 at $\varepsilon_{11} = 0.001$ and 0.912 at $\varepsilon_{11} = 0.1$, an error of about $\varepsilon_{11}$ (ours).

### Nearly incompressible materials

Codes such as t9’s often relax $J = 1$. They split $W$ into an isochoric part $W_\mathrm{iso}$, a function of $\bar I_1 = J^{-2/3}I_1$ and $\bar I_2 = J^{-4/3}I_2$, the invariants of $J^{-1/3}\mathbf F$, whose determinant is 1, and a volumetric part such as $\tfrac{K}{2}(J - 1)^2$ (standard background, not read). With $\tfrac{G}{2}(\bar I_1 - 3)$ as the isochoric part, this is Hooke’s law near rest with moduli $G$ and $K$, and $K = 1{,}000\,G$ ($\nu = (3K - 2G)/(6K + 2G) = 0.4995$) keeps the strip within 0.1% of 10.56 kPa at $\lambda = 1.5$ (ours). $K(J - 1)$ is then the mean stress, 5.27 kPa, which tends to the incompressible 5.28 kPa as $K$ grows, not to $p$ (ours). With $I_1$ in place of $\bar I_1$ the material would carry the stress $G\mathbf I$ at rest (ours).

### Total potential energy

Under dead loads, which do not change as the body deforms (S2), the total potential energy of a displacement $\mathbf u$ is the stored energy minus the work of S2’s body force $\mathbf b_0$ and traction $\bar{\mathbf t}_0$ on $\Gamma_t$ (Samaniego et al., text read):

$$
\Pi[\mathbf u] = \int_{\Omega_0} W(\mathbf F)\,dV - \int_{\Omega_0} \mathbf b_0\cdot\mathbf u\,dV - \int_{\Gamma_t} \bar{\mathbf t}_0\cdot\mathbf u\,dA .
$$

The derivative of $W(\mathbf F + t\nabla\mathbf v)$ at $t = 0$ is $\operatorname{tr}(\mathbf P^{\top}\nabla\mathbf v)$, so setting $\tfrac{d}{dt}\Pi[\mathbf u + t\mathbf v]$ to zero for every $\mathbf v$ that vanishes where $\mathbf u$ is prescribed gives S2’s principle of virtual work (ours; Samaniego et al., text read). $\Pi$ is M1 S2’s energy functional for elasticity, though not quadratic: a minimiser need not exist or be unique (t4). S6 minimises it over networks. An incompressible body adds $-\int p\,(J - 1)\,dV$. Stationarity in $\mathbf u$ then returns S2’s weak form with $\mathbf P = \partial W/\partial\mathbf F - p\,\mathbf F^{-\top}$, and stationarity in $p$ returns $J = 1$: a saddle point, as the energy is linear in $p$. Linearised and discretised, this is M2 S3’s saddle-point system (ours).

**References for this section.**

- L. A. Mihai and A. Goriely, *How to characterize a nonlinear elastic material? A review on nonlinear constitutive parameters in isotropic finite elasticity*, Proc. R. Soc. A 473 (2017) 20170607, doi:10.1098/rspa.2017.0607 (CC BY 4.0). Text read for the invariants, objectivity and isotropy through them, the incompressible Cauchy and nominal stresses with the Lagrange multiplier $p$, the second Piola–Kirchhoff stress $2\,\partial W/\partial\mathbf C - p\mathbf C^{-1}$, the nonlinear shear modulus under a small shear superposed on an axial stretch, the positivity of the linear moduli, the ratio $E/G = 3$ for incompressible materials, the names of the classical energies, and the stretch dependence of soft-tissue shear moduli. Text read for the formulas. The tables of energies are images and were not read.
- R. W. Ogden, *Nonlinear continuum mechanics and modeling the elasticity of soft biological tissues with a focus on artery walls*, in G. A. Holzapfel and R. W. Ogden (eds.), *Biomechanics: Trends in Modeling and Simulation*, Springer, 2017, doi:10.1007/978-3-319-41475-1_3 (© Springer; free copy on the Graz summer-school site, text read). Text read for the strain-energy function and the nominal stress as its derivative, the second Piola–Kirchhoff stress as $2\,\partial W/\partial\mathbf C$ and its work conjugacy (Eq. 42), the incompressibility constraint and its multiplier, $W(I_1, I_2)$ for incompressible materials, objectivity through $\mathbf C$, isotropy as invariance under a rotation of the reference configuration and through the invariants, and the derivatives of the invariants with respect to $\mathbf F$ (Eq. 47). His nominal stress $S$ is the transpose of M6’s $\mathbf P$. Text read for the formulas (pp. 94, 95, 97, 99).
- D. Roylance, *Constitutive Equations*, MIT OpenCourseWare 3.11 Mechanics of Materials, 2000 (CC BY-NC-SA 4.0). Text read for isotropic Hooke’s law with $E$, $\nu$, and $G = E/2(1 + \nu)$, the engineering shear strain in $\tau = G\gamma$, the 21 constants of a general anisotropic solid, the mean and deviatoric parts with $K = E/3(1 - 2\nu)$, the hydrostatic pressure as minus the mean normal stress, and the nominal stress $G(\lambda - \lambda^{-2})$ of stretched rubber. Text read for the formulas (pp. 2, 4, 6).
- E. Haghighat, M. Raissi, A. Moure, H. Gomez, and R. Juanes, *A deep learning framework for solution and discovery in solid mechanics*, arXiv:2003.02751 (version 2), 2020. Text read for the Lamé form of Hooke’s law.
- E. Samaniego, C. Anitescu, S. Goswami, V. M. Nguyen-Thanh, H. Guo, K. Hamdia, T. Rabczuk, and X. Zhuang, *An energy approach to the solution of partial differential equations in computational mechanics via machine learning: concepts, implementation and applications*, arXiv:1908.10407 (version 2), 2019. Text read for the total potential energy, its first variation as the principle of virtual work, and the energy as a loss.
- Standard background, not read for this lecture: the neo-Hookean, Mooney–Rivlin, Yeoh, and Demiray energies, and the isochoric–volumetric split. Textbook pointer: G. A. Holzapfel, *Nonlinear Solid Mechanics: A Continuum Approach for Engineering*, Wiley, 2000, ISBN 978-0-471-82319-3 (catalogue-confirmed, not read).
- Ours: the count of unknowns, the Lamé form from Roylance’s two parts, the factor-of-two convention, the transposition of Ogden’s derivatives and $\partial J/\partial\mathbf F$, the work-free multiplier, the strip multiplier in Ogden’s form and the shift $p - 2I_2W_2$ of the $\mathbf B^{-1}$ form, the uniaxial formula and its energy route, the strip’s numbers, the mean stress against $p$, the equality of the strip ratio with Mihai and Goriely’s modulus, the linear limit $E = 3G$ with its error, the linearisation, strip numbers, and mean stress $K(J - 1)$ of the split law, the first variation of $\Pi$, and the saddle point; all checked by script.

## S4. Fibres and anisotropy

**In short.** Collagen fibres stiffen a tissue along their direction, so its law adds to the isotropic invariants of S3 the fibre invariant $I_4$, the fibres’ squared stretch. A fibre term is usually active only for $I_4 > 1$, since fibres are assumed to carry tension but no compression.

### One fibre family

A material is anisotropic when its response depends on the direction of loading. Let the unit vector $\mathbf M$ give the fibre direction in the reference configuration. A short segment along $\mathbf M$ is stretched by $|\mathbf F\mathbf M|$ (S1), so $$
I_4 = \mathbf M\cdot\mathbf C\mathbf M = |\mathbf F\mathbf M|^2
$$ is the fibre’s squared stretch (Ogden, text read; second form ours). Like $\mathbf C$, it ignores a rotation after the deformation. Rotating the material before loading, $\mathbf C \to \mathbf Q_0\mathbf C\mathbf Q_0^{\top}$ (S1), gives $(\mathbf Q_0^{\top}\mathbf M)\cdot\mathbf C\,\mathbf Q_0^{\top}\mathbf M$, which equals $I_4$ for every $\mathbf C$ exactly when $\mathbf Q_0^{\top}\mathbf M = \pm\mathbf M$ (ours). Unlike S1’s $I_1$, it breaks isotropy. With one family the material is transversely isotropic: rotations about $\mathbf M$ and its reversal leave its response unchanged (Ogden, text read).

### The strip with one fibre

For S1’s strip, $\mathbf F = \mathrm{diag}(\lambda, \lambda^{-1/2}, \lambda^{-1/2})$, and a fibre at angle $\varphi$ to its axis, $\mathbf M = (\cos\varphi, \sin\varphi, 0)$, $$
I_4 = \lambda^2\cos^2\varphi + \lambda^{-1}\sin^2\varphi \qquad \text{(ours)},
$$ 2.25 along the axis at $\lambda = 1.5$. Stretching ($\lambda > 1$) shortens fibres with $\cos^2\varphi < 1/(\lambda^2 + \lambda + 1)$, beyond 62.7° at $\lambda = 1.5$ and 54.7° as $\lambda \to 1$ (ours).

### An exponential fibre term

A common fibre term added to S3’s neo-Hookean matrix is $$
W_\mathrm{f} = \frac{k_1}{2k_2}\left(e^{k_2(I_4-1)^2} - 1\right),
$$ with $k_1$ a stress and $k_2$ dimensionless (Ogden, text read, for two families), the fibre part of the Holzapfel–Gasser–Ogden law (standard background, not read). Since $\partial I_4/\partial\mathbf F = 2\mathbf F\mathbf M\mathbf M^{\top}$ (Ogden, text read, transposed), the chain rule adds $2W_4\mathbf F\mathbf M\mathbf M^{\top}$ to S3’s $\mathbf P$, and $\boldsymbol\sigma = \mathbf P\mathbf F^{\top}$ (S2, $J = 1$) gains $$
2W_4\,(\mathbf F\mathbf M)(\mathbf F\mathbf M)^{\top}, \qquad W_4 = \frac{\partial W}{\partial I_4} = k_1(I_4 - 1)\,e^{k_2(I_4-1)^2}
$$ (Ogden, text read; derivation ours). It compresses the fibre when $I_4 < 1$ (ours), and since fibres are assumed to resist no compression, the term is kept only while $I_4 > 1$ (Ogden, text read). For $0 < \varphi < 90°$ a fibre in tension adds shear and unequal lateral entries, so a free strip would shear and contract unequally, and the angles above hold only for the imposed $\mathbf F$ (ours). Along the axis the term adds to $\sigma_{11}$ alone, so the free sides still give $p = G/\lambda$, and $P = \sigma_{11}/\lambda$ gives $$
P = G\left(\lambda - \lambda^{-2}\right) + 2k_1\lambda\left(\lambda^2 - 1\right)e^{k_2(\lambda^2-1)^2} \quad (\lambda \ge 1), \qquad P = G\left(\lambda - \lambda^{-2}\right) \quad (\lambda < 1) \qquad \text{(ours)}.
$$ With $k_1 = G = 10$ kPa and $k_2 = 1$, the ratios Ogden plots, the fibre adds 179 kPa to the matrix’s 10.56 kPa at $\lambda = 1.5$ (ours). Fibres also spread around a mean direction (fibre dispersion), arteries have two fibre families (cm1), and cm6 treats heart muscle.

**References for this section.**

- R. W. Ogden, *Nonlinear continuum mechanics and modeling the elasticity of soft biological tissues with a focus on artery walls*, in G. A. Holzapfel and R. W. Ogden (eds.), *Biomechanics: Trends in Modeling and Simulation*, Springer, 2017, doi:10.1007/978-3-319-41475-1_3 (© Springer; free copy on the Graz summer-school site, text read). Text read for the fibre invariant as the squared fibre stretch, transverse isotropy and its symmetry group (rotations about the fibre and its reversal), the derivative of $I_4$ with respect to $\mathbf F$ (Eq. 55, in his transposed convention), the incompressible stress of a fibre-reinforced material, the exponential fibre term and its constants, the word “matrix” for the tissue around the fibres, and the tension-only assumption. For the hovers, text read for the dispersion invariant with its parameter, two families, and orthotropy. Text read for the displays (pp. 19 and 29; pp. 50-51 for the hovers).
- Ours: the second form of the fibre invariant and the condition under which a rotation of the material leaves it unchanged, the fibre invariant of the strip, the angle beyond which stretching shortens a fibre, the chain-rule derivation of the fibre stress, the shear and unequal lateral contraction of an off-axis strip, the compressive fibre stress without the switch, the strip’s nominal stress with an axial fibre (both branches), and its 179 kPa; all checked by script.
- Standard background, not read: the name Holzapfel–Gasser–Ogden law for the exponential fibre term.

## S5. Linear viscoelasticity

**In short.** A viscoelastic solid stores part of the work done on it and dissipates the rest, so its stress depends on the strain history. In the linear theory the relaxation modulus gives the stress for any history, and creep, relaxation, and oscillation tests measure it.

The force holding a stretched clot at fixed length falls over seconds to minutes (t4 §4).

### Springs, dashpots and the three tests

Everything here is one-dimensional, at small strain $\varepsilon$ (S1; finite strain in t4 §4), with constant parameters and no stress or strain before $t = 0$. A spring carries $\sigma = E\varepsilon$ (S3), a dashpot $\sigma = \eta\dot\varepsilon$, with viscosity $\eta$. Three tests are standard (Roylance, text read): creep under a held stress $\sigma_0$, stress relaxation under a held strain $\varepsilon_0$, and oscillation under a sinusoidal strain.

In a Maxwell element a spring and a dashpot sit in series: they carry the same stress and their strains add, $\dot\varepsilon = \dot\sigma/E + \sigma/\eta$. After a strain step the stress decays as $E\varepsilon_0 e^{-t/\tau_r}$, with relaxation time $\tau_r = \eta/E$, the time to fall by a factor $e$ (text read). Under constant stress the strain $\sigma_0/E + \sigma_0 t/\eta$ grows without bound (ours): the element flows.

In a Kelvin–Voigt element the two sit in parallel: the strains are equal and the stresses add, $\sigma = E\varepsilon + \eta\dot\varepsilon$. Under constant stress it creeps to a limit, $\varepsilon = (\sigma_0/E)(1 - e^{-Et/\eta})$ (text read). It cannot relax: a step needs an infinite stress, and a held strain keeps $E\varepsilon_0$ (ours).

### The standard linear solid

The standard linear solid (SLS) relaxes to a non-zero stress and creeps to a limit. t4 and Roylance put a spring $E_\infty$ in parallel with a Maxwell branch (spring $E_1$, dashpot $\eta$). With $\varepsilon_v$ the dashpot’s strain,

$$
\sigma = E_\infty\varepsilon + E_1(\varepsilon - \varepsilon_v), \qquad \eta\,\dot\varepsilon_v = E_1(\varepsilon - \varepsilon_v),
$$

and a strain step $\varepsilon_0$ gives $\sigma = \varepsilon_0 E_\mathrm{rel}(t)$ with the relaxation modulus (text read)

$$
E_\mathrm{rel}(t) = E_\infty + E_1 e^{-t/\tau_r}, \qquad \tau_r = \eta/E_1 ,
$$

falling from the instantaneous modulus $E_0 = E_\infty + E_1$ to the equilibrium modulus $E_\infty$. Under constant stress the creep compliance $\varepsilon/\sigma_0$ rises from $1/E_0$ to $1/E_\infty$ with the creep (retardation) time $\tau_c = \tau_r E_0/E_\infty$, longer than $\tau_r$ (text read).

pn1 uses the other form, a spring $E_0$ in series with a Kelvin–Voigt unit ($E_\mathrm{KV}$, $\eta_\mathrm{KV}$). Both forms obey (ours)

$$
\dot\sigma + \frac{\sigma}{\tau_r} = E_0\dot\varepsilon + \frac{E_\infty}{\tau_r}\,\varepsilon ,
$$

so with the same $E_0$ they respond identically to every history when $E_\infty = E_0E_\mathrm{KV}/(E_0 + E_\mathrm{KV})$ and $\tau_r = \eta_\mathrm{KV}/(E_0 + E_\mathrm{KV})$, pn1’s map. As $E_0 \to \infty$ with $E_\mathrm{KV}$, $\eta_\mathrm{KV}$ fixed, $E_\infty \to E_\mathrm{KV}$, $\tau_r \to 0$, $\tau_r E_0 \to \eta_\mathrm{KV}$, and the equation tends to the Kelvin–Voigt law $\sigma = E_\mathrm{KV}\varepsilon + \eta_\mathrm{KV}\dot\varepsilon$, pn1’s limit (ours).

The strip takes S3’s $E = 3G = 30$ kPa as $E_\infty$, with $E_1 = 60$ kPa and $\eta = 60$ kPa·s. Then $\tau_r = 1$ s, $\tau_c = 3$ s, and $E_0 = 90$ kPa (ours).

The generalised Maxwell model adds branches, $E_\mathrm{rel}(t) = E_\infty + \sum_j E_j e^{-t/\tau_j}$ with $\tau_j = \eta_j/E_j$ (text read), a Prony series. Without $E_\infty$ it flows (ours). t1’s multi-mode Maxwell clot law keeps it and adds a parallel dashpot (t1).

### Boltzmann superposition

Summing the stresses $E_\mathrm{rel}(t - t')\,\mathrm d\varepsilon(t')$ of all strain increments, which add by linearity, gives the Boltzmann superposition integral (text read)

$$
\sigma(t) = \int_{0^-}^t E_\mathrm{rel}(t - t')\,\dot\varepsilon(t')\,\mathrm dt' ,
$$

a convolution in time, taken from $0^-$ to include a step at $t = 0$ (ours). For t4’s test, a ramp to $\varepsilon_0 = 0.2$ at $t = 0.5$ s and a hold, it gives the strip 15.4 kPa at the ramp’s end, 8.11 kPa at $t = 2$ s, and 6.00 kPa at equilibrium, t4’s curve times 30 kPa. To equilibrium the dashpot dissipates about 1.0 of the 1.6 kJ/m³ of work (ours). At this strain S3’s neo-Hookean strip departs from $3G\varepsilon$ by −16% in nominal and +1% in Cauchy stress (ours).

### Oscillation, storage and loss

Under $\varepsilon = \varepsilon_a\sin\omega t$ the stress settles to a sinusoid of the same frequency that leads the strain by a phase angle $\delta$ (text read). Divided by $\varepsilon_a$, its part in phase with the strain is the storage modulus $E'$ and its part a quarter-period ahead the loss modulus $E''$, with complex modulus $E^* = E' + iE''$ and loss tangent $\tan\delta = E''/E'$. Over a cycle the in-phase part returns its work and the other dissipates $\pi E''\varepsilon_a^2$ per unit volume (text read). For the SLS, with $x = \omega\tau_r$ (text read),

$$
E' = E_\infty + E_1\frac{x^2}{1 + x^2} , \qquad E'' = E_1\frac{x}{1 + x^2} .
$$

Slow loading sees $E_\infty$, fast loading $E_0$, and $E''$ peaks at $\omega\tau_r = 1$, where the strip has $E' = 60$ kPa, $E'' = 30$ kPa, and $\tan\delta = 0.5$ (ours). Shear tests define $G_\mathrm{rel}(t)$, $G'$, and $G''$ alike, and for an isotropic incompressible solid $E_\mathrm{rel} = 3G_\mathrm{rel}$ at every time (Roylance, text read), so $E^* = 3G^*$ and $\tan\delta$ is the same (ours).

### Dissipation and the second law

The dashpot dissipates $\eta\dot\varepsilon_v^2$ per unit volume and time, non-negative for every history only if $\eta \ge 0$, as the second law of thermodynamics requires (standard background, not read; t4’s argument). t4’s counter-example $\eta < 0$ makes it negative, and the stress grows during the hold (t4 §4, ours). When $\tau_r$ is much shorter than the loading time, the branch equation is stiff (M2 S2): explicit Euler in the hold is stable only for $\Delta t \le 2\tau_r$ and free of sign flips only for $\Delta t \le \tau_r$ (ours).

**References for this section.**

- D. Roylance, *Engineering Viscoelasticity*, module notes for MIT OpenCourseWare 3.11 *Mechanics of Materials* (Fall 1999), 24 October 2001, CC BY-NC-SA 4.0. Text read for the three tests, the spring and the dashpot, the Maxwell element and its relaxation time, the standard linear solid in Maxwell form with its relaxation modulus and creep time, the creep compliance and its relation to the relaxation modulus, the Wiechert model and its Prony-series form, superposition and the Boltzmann integral as a form of Duhamel’s formula, the storage and loss moduli, the loss angle and the energy dissipated per cycle, the multiaxial relations with the incompressible case $G = E/3$ (§5.1), and, as exercises, the Voigt form of the standard linear solid, Kelvin–Voigt creep, and the storage and loss moduli of the standard linear solid. Text read for the formulas.
- Standard background, not read for this lecture: the second law of thermodynamics as the requirement of non-negative dissipation, and its form as the Clausius–Duhem inequality (hover only).
- Ours: the creep of a Maxwell element, the Kelvin–Voigt element’s failure to relax, the common equation of the two forms of the standard linear solid, the map between them and the Kelvin–Voigt limit, the lower limit $0^-$ of the Boltzmann integral, the strip’s moduli, times, and ramp-and-hold values with the work and the dissipation to equilibrium, the comparison with the neo-Hookean strip at $\varepsilon = 0.2$ in nominal and Cauchy stress, the storage and loss values of the strip, $E^* = 3G^*$ with the same loss tangent, and the explicit Euler step and sign-flip limits, all checked by script.

## S6. Notation and forms for learned solvers

**In short.** A learned solver of static elasticity minimises the balance residual (strong form), the potential energy (energy form), or either with a stress output (mixed form). They differ in derivatives, boundary terms, and demands on the law.

### Lecture symbols

| Lecture  | Writes                                           | Here                                                     |
|----------|--------------------------------------------------|----------------------------------------------------------|
| pn3      | $\mathbf P$ in Cauchy’s equation                    | first Piola–Kirchhoff (S2)                               |
| t4 §2–§3 | $P$, $F$, $C$, $W$, $\mu$ | $\mathbf P$, $\mathbf F$, $\mathbf C$, $W$, $G$ (S1–S3) |
| t4 §4    | 1D $\sigma$, $\varepsilon$                            | small strain (S1, S5)                                    |
| t9       | $\Psi$, $\Psi_\mathrm{iso}$, $\mathbf F$, $J$           | $W$, $W_\mathrm{iso}$, $\mathbf F$, $J$ (S3)              |
| pn4      | fluid traction, viscosity $\mu$               | M5 (planned)                                             |
| t6       | peak wall stress                                 | measure unnamed                                          |

### Three losses

Take a body filling $\Omega_0$, displacement $\bar{\mathbf u}$ prescribed on $\Gamma_u$, traction $\bar{\mathbf t}_0$ on $\Gamma_t$ (normal $\mathbf N$), body force $\mathbf b_0$, a compressible hyperelastic law $\mathbf P = \partial W/\partial\mathbf F$ (S3), and a network $\mathbf u_\theta$ with $\bar{\mathbf u}$ built in or penalised, $\mathbf F = \mathbf I + \nabla\mathbf u_\theta$ (Fuhg and Bouklas, text read).

The *strong form* (PINN) penalises balance at collocation points and traction on $\Gamma_t$: $$
\mathcal L_\mathrm{s}(\theta) = \frac1{N_\Omega}\sum_{i=1}^{N_\Omega} \big\lvert \operatorname{Div}\mathbf P + \mathbf b_0 \big\rvert^2(\mathbf X_i) + \frac{w_t}{N_t}\sum_{j=1}^{N_t} \big\lvert \mathbf P\mathbf N - \bar{\mathbf t}_0 \big\rvert^2(\mathbf X_j) .
$$ It needs second derivatives of $\mathbf u_\theta$ (not a ReLU network) and $\partial\mathbf P/\partial\mathbf F = \partial^2 W/\partial\mathbf F^2$. Without the traction term, wrong displacements also zero the loss (ours).

The *energy form*, or deep energy method, minimises S3’s total potential energy (dead loads, S2) by quadrature (Samaniego et al.; Fuhg and Bouklas, text read): $$
\Pi[\mathbf u_\theta] = \int_{\Omega_0} W(\mathbf F)\,dV - \int_{\Omega_0}\mathbf b_0\cdot\mathbf u_\theta\,dV - \int_{\Gamma_t}\bar{\mathbf t}_0\cdot\mathbf u_\theta\,dA .
$$ It needs only first derivatives and $W$ itself (ours). The exact minimiser meets the traction condition unaided, a network’s only approximately. Without $\bar{\mathbf u}$, a translation $\mathbf c$ changes $\Pi$ by $-\mathbf c\cdot\mathbf f$, $\mathbf f$ the net load: no minimiser, or none unique if $\mathbf f = \mathbf 0$ (ours).

A *mixed form* adds a stress output $\mathbf P_\theta$ and the constitutive residual $\lVert\mathbf P_\theta - \partial W/\partial\mathbf F\rVert_F^2$, so each output is differentiated at most once (ours). Fuhg and Bouklas add it to $\Pi$, Haghighat et al. to a small-strain balance residual (text read).

A learned $W$ (t4) gives $\mathbf P$ by automatic differentiation (M2 S5). Under incompressibility, S3’s multiplier $p$ can be a strong-form output with the residual $J - 1$, but makes the energy loss a saddle (S3), unbounded below in $p$ (ours). The penalty $(K/2)(J-1)^2$ added to $W_\mathrm{iso}$ instead (standard background, not read) gives the strip’s stress an error of order $G/K$ (ours).

**References for this section.**

- J. N. Fuhg and N. Bouklas, *The mixed deep energy method for resolving concentration features in finite strain hyperelasticity*, arXiv:2104.09623 (version 1), 2021 (CC BY-SA 4.0). Text read for the strong-form, energy, and mixed losses of finite-strain hyperelasticity, the potential energy for conservative loads, the first against second derivatives, the displacement condition built into the trial function or penalised, the traction condition approximated by the energy form and enforced on the stress output in the mixed form, and the stress output tied to the displacement by the constitutive law.
- E. Samaniego, C. Anitescu, S. Goswami, V. M. Nguyen-Thanh, H. Guo, K. Hamdia, T. Rabczuk, and X. Zhuang, *An energy approach to the solution of partial differential equations in computational mechanics via machine learning: concepts, implementation and applications*, arXiv:1908.10407 (version 2), 2019. Text read for the potential energy as the loss evaluated by quadrature, the traction condition met naturally, the displacement condition imposed on the trial function, and ReLU networks in the energy form.
- E. Haghighat, M. Raissi, A. Moure, H. Gomez, and R. Juanes, *A deep learning framework for solution and discovery in solid mechanics*, arXiv:2003.02751 (version 2), 2020. Text read for separate small-strain displacement and stress networks trained on balance and constitutive residuals, and for the poor performance of ReLU networks in their physics-informed training.
- Standard background, not read for this lecture: the multiplier of an incompressible material as an extra unknown field, and the volumetric penalty in its place.
- Ours: the derivative orders of the three losses, the traction term the strong form needs, second derivatives in the strong form and so no ReLU network, no minimiser without a displacement condition under a net load and no unique one without it, the multiplier as a strong-form output and the saddle it makes in the energy form, and the penalty error of order $G/K$ for the strip; all checked by script.
