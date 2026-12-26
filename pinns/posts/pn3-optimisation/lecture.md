# Optimisation and conditioning of physics-informed training

Source: https://xserban.github.io/folia/pinns/posts/pn3-optimisation/ · Version 0.16 (2026-12-17) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Wen et al. 2026, Section 3.1 Poisson Equation, ‘Ill-Conditioning Prevents Physics-Informed Training’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. This lecture builds on pn1 and pn2.*

## Introduction

Take a family of discretised Poisson problems $A\mathbf u = \mathbf f$ on a $65\times 65$ grid, one for each forcing $\mathbf f$, and train a neural operator to solve them in two ways. In the first, the loss compares the prediction with stored solutions. In the second, the loss is the residual $A\mathbf u - \mathbf f$, so no solutions are needed. Both losses have the same minimiser. Yet with the same network, 500 epochs of Adam, and only the loss changed, the un-preconditioned run converges to about 30% relative error, while data-driven training lands below 1% [Wen et al. 2026, Section 3.1 Poisson Equation, ‘Ill-Conditioning Prevents Physics-Informed Training’].

This lecture asks why physics-informed training stalls where supervised training does not, and which remedy addresses which cause. It separates four causes.

1.  *Ill-conditioning.* A differential operator inside the loss stretches the loss surface into a long, narrow valley (§1).
2.  *Spectral bias.* Networks fit smooth components first and sharp ones last (§2).
3.  *Conflicting loss terms.* The residual, boundary, initial, and data terms can differ in gradient size by orders of magnitude, or point in opposite directions (§3).
4.  *Violated causality.* A loss summed over all times lets the network fit late times before the initial condition has reached them (§4).

It then maps remedies onto causes: loss weights (§3, §4), input embeddings (§2), second-order and natural-gradient optimisers (§5), and preconditioned losses (§6). Collocation sampling, domain decomposition, and the cost of derivatives in high dimension share a short section (§7). The lecture ends with a training and debugging checklist (§8) and the evidence behind each remedy (§9). Headline gains are large, for example 2–10x accuracy improvements over existing methods [Wang et al. 2025a, Abstract] for one quasi-second-order optimiser across ten benchmarks (§5). Each headline here is checked against its table and given with the setting in which it was measured.

**Overview.** Every remedy changes one of three things, and each section says which: the weights $\lambda_i$ of the loss terms (§3, §4), the parametrisation of the solution $u_\theta$ (§2), or the metric in which the optimiser takes its step (§5, §6).

### Use case: active contractility and scars in the myocardium

The running cardiac case is a physics-informed estimate of active contractility in heart tissue (Höfler et al. 2025). After an infarction, regions of the heart lose this contractile ability, forming scars that significantly impair cardiac function [Höfler et al. 2025, Section 1 Introduction], and directly measuring active contractility properties is not feasible in clinical settings [Höfler et al. 2025, Section 1 Introduction]. The question is where the tissue has stopped contracting, and how strongly it contracts elsewhere, from displacement and strain alone.

- **Data.** In silico: the FEM numerical solution of the test case considered, uniformly sampled in the domain [Höfler et al. 2025, Section 2.1 Parameter Estimation with PINNs, ‘2.1.2 Solving inverse problems in cardiac b…], on a cube of side length 10 mm [Höfler et al. 2025, Section 3 Results], corrupted by Gaussian noise of limiting dispersion LD = 3σ/max(u) [Höfler et al. 2025, Section 2.1 Parameter Estimation with PINNs, ‘2.1.2 Solving inverse problems in cardiac b…] up to 0.05. Strain is added for heterogeneous fields. The authors note that such data can be accessed in clinical contexts, for example with tagged MRI [Höfler et al. 2025, Section 4 Discussion].
- **Model.** Cauchy’s equation in the time-dependent formulation [Höfler et al. 2025, Section 2.1 Parameter Estimation with PINNs, ‘2.1.1 Governing equations in cardiac biomec…], $\rho\,\partial_t^2\mathbf u - \nabla\cdot\mathbf P(\mathbf u) = \mathbf 0$, where $\rho$ is the tissue density and $\mathbf P$ the first Piola–Kirchhoff stress (the paper’s symbols), with a passive law and an active stress that acts along the fibre direction [Höfler et al. 2025, Section 2.1 Parameter Estimation with PINNs, ‘2.1.1 Governing equations in cardiac biomec…]. The active-stress amplitude is $\sigma_0(\mathbf x)\,S_a^1(t)$: a space-dependent factor times a time profile. A quasi-static variant at a fixed time estimates $S_a$ directly.
- **Method.** Two networks, one for the displacement and one for the active-stress field. Pre-training on the data term [Höfler et al. 2025, Section 2.2 Optimisation scheme], then an Adam phase followed by BFGS [Höfler et al. 2025, Section 2.2 Optimisation scheme]. Gradient-norm loss balancing and residual-based attention are compared (§3). Fourier features are used in the parameter network only (§2).
- **Results.** Quasi-static, constant $S_a$ with ground truth 118 kPa: relative error 1.24% without noise [Höfler et al. 2025, Table 1] and 4.93% at LD = 0.05 [Höfler et al. 2025, Table 1], ten of ten seeds. Time-dependent: 6.10% with seven of ten seeds successful [Höfler et al. 2025, Table 4] without noise. A scar is recovered with a border that is smoother than the truth (§2).
- **Limits.** Synthetic data on a cube, no patient geometry, passive parameters fixed. Up to four of ten seeds fail in the time-dependent case. The space–time separation of the active stress means the network never learns the time order of contraction, so causal weighting is not tested there. Only one test compares weighting schemes, and no optimiser other than Adam and BFGS is tried.

The case shows training difficulty in two places: failed seeds in the time-dependent problem and a smoothed scar border. Each content section closes with what it explains about this paper.

### Toy problem: a contrast bolus in a vessel segment

Contrast imaging records how a contrast agent moves, and the flow quantities a clinician needs have to be inferred from it. The use of scalar transport in conjunction with advanced imaging modalities to quantify blood flow in the vascular networks is now a common practice [Raissi et al. 2020, Abstract], for example coronary CT angiography after the injection of an iodine contrast agent [Raissi et al. 2020, Abstract]. A 4D CT angiography protocol for intracranial aneurysms starts with a test bolus of 10 mL of contrast injected at 5 mL/s to determine the delay time [Quantification of morpho-hemodynamic changes in unruptured i, 4D-CTA data acquisition]. Hidden fluid mechanics showed that the transport of such a passive scalar, advected by the flow and diffused without affecting it [Raissi et al. 2020, Abstract], can be inverted for velocity and pressure in a patient-specific intracranial aneurysm [Raissi et al. 2020, Abstract].

The toy keeps one dimension of this. A bolus of contrast concentration $c(x, t)$ is carried at speed $U$ along a straight segment and spreads with diffusivity $D$:

$$
c_t + U c_x = D\, c_{xx}, \qquad x \in [0, 2\pi)\ \text{periodic}, \quad t\in[0,1], \quad c(x, 0) = \exp\!\left(-\frac{(x-\pi)^2}{2\sigma_{b,0}^2}\right).
$$

Its exact solution is the same Gaussian moving at speed $U$ and widening as $\sigma_b(t)^2 = \sigma_{b,0}^2 + 2Dt$, with $\sigma_{b,0}$ the initial width, which can be checked by substitution (periodic images are negligible for these widths). With our defaults $U = 30$, $D = 0.01$ and $\sigma_{b,0} = 0.2$:

- the Péclet number $U\cdot 2\pi/D \approx 1.9\times10^4$, so transport dominates diffusion by four orders of magnitude over the segment (over the bolus width the number is $U\sigma_{b,0}/D = 600$, still two to three orders),
- the bolus travels round the segment $30/(2\pi) = 4.77$ times,
- at $t = 1$ its width is $s(1) = \sqrt{0.04 + 0.02} = 0.245$ and its peak has fallen to $0.2/0.245 = 0.816$,
- its Fourier coefficients $\propto e^{-k^2 \sigma_{b,0}^2/2}$ fall to 1% at wave number $k \approx 15$, so the moving bolus carries temporal frequencies up to $Uk \approx 455$.

These numbers are ours. With $D = 0$ and the initial profile $\sin x$, the toy becomes the convection benchmark on which physics-informed training is best documented. Its published numbers are the toy’s reference: a regular PINN reaches 89.7% relative error at β = 30, against 2.02% with curriculum training [Krishnapriyan et al. 2021, Table 1], where $\beta$ plays the role of $U$. The toy is the minimal version of two features of the cardiac case. Its sharp bolus flanks are a one-dimensional scar border, the kind of feature spectral bias smooths (§2). And the bolus position at any time depends on everything upstream in time, the order that a space–time network must learn (§4).

**Place in the series.** The series follows one patient-specific question: estimate vessel wall stiffness and the unmeasured pressure from non-invasive data, for many patients, with a stated uncertainty. pn1 set up the inverse problem and showed what a small residual does not certify. pn2 amortised it over many patients with one trained operator. This lecture explains why training stalls on such problems and what to do about it. The cardiac case is the same kind of problem in the heart, a stiffness-like tissue parameter field from imaged displacement, so its remedies carry over to the vessel wall. pn4 adds constraints, pn5 the uncertainty of the answer, and pn6 what the speed costs against a classical solver.

**Related lectures.** The PINN loss and why training error dominates the error budget are in pn1. PINO and physics-informed DeepONet, used in §6 as baselines, are in pn2. Lecture t3 §2 of the thrombosis-ai series works through what a single loss weight does on a one-dimensional advection–diffusion problem. The SOAP and Shampoo update is derived in f3-3 §7 of the frontier-systems series.

## Background: curvature, conditioning, and training dynamics

**In short.** A loss surface can be steep in some directions and almost flat in others. Gradient descent must take steps small enough for the steepest direction, so it crawls along the flat ones. The ratio of the steepest to the flattest curvature, the condition number, says how many steps that costs. Second-order methods measure the curvature and rescale the step so every direction moves at a similar pace. A network also fits some patterns of its target faster than others, and a mathematical object called the neural tangent kernel describes which.

This section collects what the rest of the lecture assumes. Readers who know Hessians, condition numbers, and the neural tangent kernel can go to §1.

### The composite loss

From pn1: a physics-informed network $u_\theta$ is trained on a sum of terms,

$$
L(\theta) = \lambda_r L_r(\theta) + \lambda_{ic} L_{ic}(\theta) + \lambda_{bc} L_{bc}(\theta) + \lambda_d L_d(\theta),
$$

the mean squared PDE residual at collocation points, the misfit of the initial and boundary conditions, and the misfit to data. The weights $\lambda_i$ are chosen by the user or by an algorithm (§3). We write $g_i = \nabla_\theta L_i$ for the gradient of term $i$.

### Hessian and condition number

The Hessian $H = \nabla^2_\theta L$ collects the second derivatives of the loss. Its eigenvalues are the curvatures along its eigenvectors. For a quadratic loss $\tfrac12 \theta^\top H\theta$, gradient descent with step $\eta$ multiplies the component along eigenvector $i$ by $1 - \eta\mu_i$ at each step, where $\mu_i$ is the $i$-th eigenvalue. It is stable only for $\eta < 2/\mu_{\max}$, and with $\eta = 1/\mu_{\max}$ the flattest direction shrinks by $1 - \mu_{\min}/\mu_{\max}$ per step. The condition number $\kappa = \mu_{\max}/\mu_{\min}$ therefore sets the pace: gradient descent requires O(κ log(1/ε_tol)) iterations to converge to an ε_tol-suboptimal point [Rathore et al. 2024, Section 6.2 Intuition From Optimization Theory]. Here $\varepsilon_{\text{tol}}$ is the tolerance, a factor by which the loss above its minimum is reduced. The bound assumes a smooth loss that is strongly convex, or that satisfies the weaker Polyak–Łojasiewicz condition near a minimum (the gradient is large enough compared with the loss above its minimum: $\|\nabla L\|^2 \ge 2\mu\,(L - L_{\min})$ for some $\mu > 0$; standard definition, unchecked against a held text), in which case $\mu_{\min}$ is replaced by the Polyak–Łojasiewicz constant. A network loss has directions of zero or negative curvature, so for it $\kappa$ is only meaningful in this restricted sense, on the region near a solution. For a matrix that is not symmetric and positive definite, $\kappa$ is the ratio of the largest to the smallest singular value, which equals the eigenvalue ratio when the matrix is symmetric and positive definite. A worked case: with $\kappa = 1{,}000$, the bound $\kappa\ln(1/\varepsilon_{\text{tol}})$ for reducing the loss above its minimum by the factor $\varepsilon_{\text{tol}} = 10^{-3}$ is about $1000\cdot\ln 1000 \approx 6{,}900$ steps. With $\kappa = 1$ the bound gives 7, but the actual count is one step, because $1 - \eta\mu_i = 0$ in every direction.

### Saddle points and second-order steps

A saddle point is a stationary point that curves up in some directions and down in others. Newton’s method takes the step $-H^{-1}\nabla L$, which rescales every direction by its curvature and so removes the dependence on $\kappa$ near a minimum. But Newton’s method (which L-BFGS attempts to approximate) is attracted to saddle points [Rathore et al. 2024, Section 6.2 Intuition From Optimization Theory], whereas first-order methods such as gradient descent avoid them [Rathore et al. 2024, Section 6.2 Intuition From Optimization Theory]. Here “avoid” means that, for almost every starting point and a small enough step, gradient descent does not converge to a saddle point with a direction of strictly negative curvature (Lee et al., cited by Rathore et al.). It can still be slow near one. Newton’s step $-H^{-1}\nabla L$ reverses direction along a negative-curvature eigenvector, so it moves towards the saddle instead of away. L-BFGS is a quasi-Newton method: it builds an approximation of $H^{-1}$ from a short memory of recent gradient differences and chooses the step length by line search. A natural gradient measures the step in the space of functions $u_\theta$ instead of the space of parameters $\theta$, through a Gram matrix $G$ of the functions $\partial_{\theta_i}u_\theta$ in a chosen inner product on function space. In §5 that inner product is the one induced by the PDE energy, so $G$ contains the differential operator applied to $\partial_\theta u_\theta$, not $\partial_\theta u_\theta$ alone.

### The neural tangent kernel

Under gradient flow (the small-step limit of gradient descent) on a squared loss, the network’s outputs at the training points change as $\dot{\mathbf u} = -K(\mathbf u - \mathbf u^*)$ where $K = J J^\top$ and $J$ is the Jacobian of the outputs with respect to the parameters. $K$ is the neural tangent kernel (NTK). For very wide networks in the NTK parameterisation (each layer’s weights scaled by one over the square root of the layer width) it stays almost constant during training, and the error along the kernel’s eigenvector $k$ decays at a rate proportional to its eigenvalue $\mu_k$. We use $\mu$ for the eigenvalues of both matrices: the nonzero eigenvalues of $K = JJ^\top$ are those of $J^\top J$, the Gauss–Newton part of the Hessian of a squared loss (ours). Components of the target that lie along small-eigenvalue directions are learned slowly. §2 and §3 use this picture. For a physics-informed loss the vector being fitted is the residual, so $J$ is the Jacobian of the residual vector, which contains the differential operator applied to $u_\theta$, and $K$ has blocks for the residual points and for the boundary and initial points ($K_{rr}$ and $K_{uu}$ in §3).

### Fourier modes

A periodic function on $[0, 2\pi)$ is a sum of Fourier modes $\cos kx$ and $\sin kx$. The wave number $k$ counts oscillations per period. A smooth function needs only small $k$. A sharp edge needs large $k$: the bolus of the toy needs modes up to $k \approx 15$. A derivative multiplies the amplitude of mode $k$ by $k$ (and turns a cosine into a sine), and a second derivative multiplies it by $-k^2$, so $-d^2/dx^2$ multiplies it by $k^2$. This is the source of the ill-conditioning of a residual loss for the second-order operators of §1. The advection part of the toy of §1 ($c_t + Uc_x$, its $D = 0$ limit) is a first-order, non-symmetric operator, and the ill-conditioning of the full toy has a related but different form, described there.

## 1. Ill-conditioning from differential operators

**In short.** A derivative multiplies a wiggle of frequency $k$ by $k$, and a second derivative by $k^2$. A loss built from the residual of a differential equation therefore weighs errors in fine wiggles far more heavily than errors in broad shapes. The loss surface becomes a long, narrow valley: steep across, flat along. Gradient descent zigzags across the valley and crawls along it, and the finer the mesh or the faster the solution varies, the narrower the valley. A loss on the solution itself has no such valley. This is why a physics-informed network can stall at tens of per cent error on a problem where supervised training reaches below one per cent.

### Two losses with the same minimiser

Consider a discretised linear PDE $A\mathbf u = \mathbf f$ with exact discrete solution $\mathbf u^* = A^{-1}\mathbf f$. Train on one of two losses:

$$
L_{\text{data}}(\mathbf u) = \tfrac12\|\mathbf u - \mathbf u^*\|^2, \qquad L_{\text{LS}}(\mathbf u) = \tfrac12\|A\mathbf u - \mathbf f\|^2 = \tfrac12\|A(\mathbf u - \mathbf u^*)\|^2 .
$$

Both losses have the same minimiser and differ only through A [Wen et al. 2026, Section 1 Introduction, ‘Ill-Conditioning of Physics-Informed Losses’]. Yet the Hessian of the supervised loss is the identity, whereas the Hessian of the residual loss is AᵀA, whose condition number grows like h⁻⁴ where h is the mesh size [Wen et al. 2026, Section 1 Introduction, ‘Ill-Conditioning of Physics-Informed Losses’]. The reason is the one from Background: differential operators amplify high frequencies, and the Laplacian scales a mode of frequency ω by ω² [Wen et al. 2026, Section 1 Introduction, ‘Ill-Conditioning of Physics-Informed Losses’]. Squaring the residual squares the amplification. Since the number of gradient descent iterations scales with the condition number [Wen et al. 2026, Section 1 Introduction, ‘Ill-Conditioning of Physics-Informed Losses’], a finer mesh makes training slower, and this is true even for a linear model without any neural network [Wen et al. 2026, Section 1 Introduction, ‘Ill-Conditioning of Physics-Informed Losses’].

**Worked numbers (ours).** Take the finite-difference matrix of $-u''$ on $(0, 1)$, $A = h^{-2}\,\mathrm{tridiag}(-1, 2, -1)$. Its eigenvalues are $4h^{-2}\sin^2(k\pi h/2)$, so $\kappa(A) = \cot^2(\pi h/2)$.

| Mesh $h$ | $\kappa(A)$ | $\kappa(A^\top A)$ | step bound $\kappa\ln(1/\varepsilon_{\text{tol}})$ for $\varepsilon_{\text{tol}} = 10^{-3}$ |
|:--------------|---------:|---------:|---------------------------------:|
| 1/32          |      414 | $1.7\times10^5$ |                         $1.2\times10^6$ |
| 1/64          |    1,659 | $2.8\times10^6$ |                         $1.9\times10^7$ |
| 1/128         |    6,640 | $4.4\times10^7$ |                         $3.0\times10^8$ |

Halving $h$ multiplies $\kappa(A)$ by about 4 and $\kappa(A^\top A)$ by about 16. The supervised loss has $\kappa = 1$ at every mesh, so gradient descent with $\eta = 1/\mu_{\max}$ converges in one step (the bound gives 7).

The same happens without a mesh. Write the trial function as a sine series, $u_\theta(x) = \sum_{k=1}^{N_s}\theta_k \sin(k\pi x)$ with $N_s$ modes. The supervised loss $\tfrac12\int_0^1 (u_\theta - u^*)^2\,dx$ has curvature $\tfrac12$ in every $\theta_k$. The residual loss $\tfrac12\int_0^1(-u_\theta'' - f)^2\,dx$ has curvature $\tfrac12 (k\pi)^4$ in $\theta_k$, so the condition number is $N_s^4$, which is $10^4$ for ten modes (ours). The fourth power is the continuous counterpart of $h^{-4}$.

**Figure 1.** Eigenvalues of the Hessian of the supervised loss (teal, all equal to 1) and of the residual loss $A^\top A$ (magenta) for the one-dimensional finite-difference Laplacian, normalised so that the largest is 1, on a log axis. At the default $h = 1/64$, $\kappa(A) = 1{,}659$ and $\kappa(A^\top A) = 2.75\times10^6$. To reduce the loss above its minimum a thousandfold, gradient descent needs one step on the supervised loss, while the bound $\kappa\ln(1/\varepsilon_{\text{tol}})$ gives about $1.9\times10^7$ steps on the residual loss. *Try:* refine the mesh to $h = 1/256$ and watch the magenta curve drop by a further two decades at its low end. The matrix and the step counts are ours. A network adds conditioning of its own (§6).

### Hessian spectra measured in networks

For networks, the Hessian cannot be written down, but its spectrum can be estimated. Rathore et al. trained PINNs on convection, reaction, and wave problems and found large outlier eigenvalues (above 10⁴ for convection, 10³ for reaction, and 10⁵ for wave) and a significant spectral density near 0, implying that the loss is ill-conditioned [Rathore et al. 2024, Section 5.1 The PINN Loss is Ill-conditioned]. Splitting the loss by term, the residual loss, which contains the differential operator, is the most ill-conditioned among all components [Rathore et al. 2024, Section 5.2 The Ill-conditioning is Due to the Residual Loss]. In their words, the condition number near a solution is often above 10⁴, which leads to slow convergence of first-order methods [Rathore et al. 2024, Section 6.2 Intuition From Optimization Theory].

Ill-conditioning matters because a physics-informed loss must be driven very low before the solution is accurate, and those last decades of loss lie where gradient descent is slowest. PINNs must be trained to near-zero loss to obtain a reasonably low relative L² error [Rathore et al. 2024, Section 4 Good Solutions Require Near-zero Loss]: on the convection PDE, a loss of 10⁻³ yields a relative error around 10⁻¹, and a loss of 10⁻⁵ an error around 10⁻² [Rathore et al. 2024, Section 4 Good Solutions Require Near-zero Loss].

### The toy at increasing speed

In the toy, the residual $c_t + Uc_x - Dc_{xx}$ weighs the transport term by $U$, and its square by $U^2$. Raising $U$ at fixed $D$ raises the temporal frequencies of the solution and, by the analogy with the $k^2$ argument above, the ill-conditioning of the loss. The analogy is not exact. A mode $e^{i(kx-\omega t)}$ has residual symbol $i(Uk-\omega)+Dk^2$ (ours), so at $D = 0$ the residual vanishes for every mode with $\omega = Uk$, that is, for any profile carried along the characteristics, and only the initial condition fixes it. At $D = 0.01$ and $k \le 15$ the diffusion term lifts this by at most $Dk^2 = 2.25$ (ours), so the ratio of the largest to the smallest residual symbol grows with $U/D$ (ours). In the $D = 0$ benchmark, the PINN achieves good solutions only for small values of the convection coefficient, and fails when β becomes larger, reaching a relative error of almost 100% for β \> 10 [Krishnapriyan et al. 2021, Section 3.1 Learning convection, ‘Observations’]. The authors add that the architecture does have enough capacity to find the solution, but the training problem is very difficult to solve [Krishnapriyan et al. 2021, Section 3.1 Learning convection, ‘Observations’]. We have not trained a network on the toy itself. The published benchmark is the reference for its $D = 0$ limit.

### The cardiac case

The quasi-static active-stress problem is a second-order system in the displacement, elliptic when the material law is strongly elliptic, so the argument above applies to the residual of its linearisation. The loss weights of the single-scar case show how far the raw scales of the terms sit apart: data weight 10² and PDE weight 10⁻¹ [Höfler et al. 2025, Table 6], with a boundary weight of order 10⁻⁴ to 10⁻³. In the time-dependent problem, where the authors note the need for careful balancing of loss terms to prevent the temporal derivatives from dominating the optimisation landscape [Höfler et al. 2025, Section 3.1 Homogeneous test case, ‘3.1.2 Time-dependent model’], 7 of 10 seeds succeeded without noise [Höfler et al. 2025, Table 4] and 6 of 10 at LD = 0.05 [Höfler et al. 2025, Table 4].

#### A theorem behind the measurements (research level)

Rathore et al. prove that the conditioning of the PINN problem is governed by an operator built from the differential operator and the kernel of the network: Theorem 8.4 relates the conditioning of the PINN optimisation problem to the conditioning of the operator 𝒜∘𝒦∞(w⋆), where 𝒜 is the Hermitian square of 𝒟 [Rathore et al. 2024, Section 8.2 Ill-conditioned Differential Operators Lead to Challenging Optimization]. The Hermitian square is the operator analogue of $A^\top A$, and $\mathcal K_\infty$ is the limiting NTK. If the spectrum of the composition decays polynomially, the condition number grows with the number of residual points. The finite-difference table above is the special case where the “network” is the identity map on nodal values.

## 2. Spectral bias, Fourier features, and SIREN

**In short.** Neural networks learn the broad shape of a target first and its fine detail last. A sharp edge, such as the border of a scar or the flank of a contrast bolus, is made of fine detail, so a network smooths it, and may never sharpen it in the time available. Two changes to the network help. Fourier features feed the input through sines and cosines of chosen frequencies before the first layer, so fine detail becomes as easy to learn as broad shape. Sine-activated networks (SIREN) build the same idea into every layer. Both need a frequency scale: too low and the result stays blurry, too high and the network fits noise.

### Spectral bias

Rahaman et al. found that networks prioritise learning the low frequency modes, a phenomenon called the spectral bias [Rahaman et al. 2018, Section 1 Introduction]: lower frequencies are learned first [Rahaman et al. 2018, Contributions 1 1 1 Code: https://github.com/nasimrahaman/SpectralBias]. Tancik et al. explained it with the neural tangent kernel and showed that a standard MLP fails to learn high frequencies both in theory and in practice [Tancik et al. 2020, Abstract]. In the kernel picture of Background, the target’s component along kernel eigenvector $k$ is fitted at a rate proportional to eigenvalue $\mu_k$. For a plain network in a low-dimensional input space, the eigenvectors are close to Fourier modes and the eigenvalues fall with frequency. After $n$ steps of size 1 (with the kernel scaled so that its largest eigenvalue is at most 1, since stability needs step size times eigenvalue below 2), a fraction $1 - (1-\mu_k)^n$ of mode $k$ has been learned.

For physics-informed training, spectral bias compounds §1. The residual weighs high-frequency errors more heavily, but the network moves slowly in exactly those directions. For PINNs, Wang, Wang, and Perdikaris put it as a bias towards learning functions along the dominant eigen-directions of the limiting NTK [Wang et al. 2020c, Abstract].

### Fourier feature embeddings

A Fourier feature map replaces the input $\mathbf x$ by

$$
\Phi(\mathbf x) = \begin{bmatrix}\cos(B\mathbf x)\\ \sin(B\mathbf x)\end{bmatrix}, \qquad B \in \mathbb R^{m\times d}\ \text{fixed},\quad B_{ij}\sim\mathcal N(0, \sigma_F^2),
$$

and feeds $\Phi(\mathbf x)$ to an ordinary network. Tancik et al. showed that this transforms the effective NTK into a stationary kernel with a tunable bandwidth [Tancik et al. 2020, Abstract], where σ is chosen for each task and dataset with a hyperparameter sweep [Tancik et al. 2020, Section 6.1 Compared mappings]. (Their definition writes $2\pi B$ in the argument, which only rescales $\sigma_F$.) The scale $\sigma_F$ sets which frequencies are easy. As the scale increases, the error traces out a curve that starts in an underfitting regime (only low frequencies are learned) and ends in an overfitting regime [Tancik et al. 2020, A.4 Visualizing underfitting and overfitting in 2D].

Fourier features are unrelated to the Fourier layer of the Fourier neural operator (pn2, and lecture t2 of the thrombosis-ai series): the first is a fixed map of the input coordinates of one network, the second a learned filter acting on whole functions.

For time-dependent problems, the scales in space and time can differ. Wang, Wang, and Perdikaris note that multi-scale behaviour may exist not only across spatial directions but also across time [Wang et al. 2020c, Section 3.3 Multi-scale Fourier feature embeddings for physics-informed neural networks] and embed the two coordinates separately, for a wave equation with two separate Fourier feature mappings initialised with σ = 1 and 10 on the temporal coordinate [Wang et al. 2020c, Section 4.3 Wave propagation]. They also show that appropriate architectures alone cannot guarantee accurate predictions [Wang et al. 2020c, Section 4.3 Wave propagation].

**The toy.** The bolus needs spatial wave numbers up to $k \approx 15$, and at $U = 30$ temporal frequencies up to about 455. In the $D = 0$ benchmark with initial profile $\sin x$ the solution $\sin(x - 30t)$ has angular frequency 30 in time, $30/(2\pi) \approx 4.77$ cycles per unit time, but angular frequency 1 in space. A separate temporal embedding with $\sigma_F$ near 30 in the convention above matches it (near 4.77 in Tancik et al.’s convention with $2\pi B$). This is our illustration. We found no paper that tests a separate temporal scale on this benchmark, although the expert’s guide below imposes temporal periodicity through a feature map with a trainable period.

**Figure 2.** Spectral bias in a kernel model of training, on the bolus profile. Left: the clean bolus (teal), noisy data (grey) and the fit after $n$ steps (ochre). Right: for each wave number $k$, the kernel eigenvalue (bars) and the fraction of that mode fitted so far (dots). At the default (plain network, 100 steps) the fit has the bolus’s broad shape but a peak of 0.92 instead of 1, mode 15 is only 32% fitted, and the relative error is 8.3%. With Fourier features at $\sigma_F = 10$ the clean bolus is fitted almost exactly after 100 steps, and the error of 2.5% is noise on wave numbers 16 to about 30 that is fitted along with it. At $\sigma_F = 3$ the error is 7.3% (too low, blurry). At $\sigma_F = 40$ noise up to $k = 64$ is fitted, and the error is 4.6%. *Try:* switch to Fourier features and move $\sigma_F$ from 3 to 40. This is an illustration of the kernel argument, not a trained network: the plain network’s eigenvalues $\mu_k = 1/(1+k)^2$ are an assumed decay, and the noise model is ours.

### Sine-activated networks (SIREN)

Sitzmann et al. proposed SIREN, a simple architecture that uses the sine as a periodic activation function [Sitzmann et al. 2020, Section 3.1 Periodic Activations for Implicit Neural Representations]: each layer computes $\sin(W\mathbf h + \mathbf b)$, and the first layer scales its input by $\omega_0$, as $\sin(\omega_0 W\mathbf x + \mathbf b)$. Two properties matter for physics-informed training. Any derivative of a SIREN is itself a SIREN, as the derivative of the sine is a cosine [Sitzmann et al. 2020, Section 3.1 Periodic Activations for Implicit Neural Representations], so the residual of a PDE is built from functions of the same family. And $\omega_0$ sets the frequency content: the authors found ω₀ = 30 to work well for all the applications in their work [Sitzmann et al. 2020, Section 3.2 Distribution of activations, frequencies, and a principled initialization sch…], which included the Poisson equation, and the Helmholtz and wave equations [Sitzmann et al. 2020, Abstract].

In a physics-informed model of myocardial perfusion MRI, ω₀ was matched to the bandwidth of each signal: low for the smooth arterial input (ω₀ = 1), high for the tissue curves with their sharper wash-in (ω₀ = 20), and intermediate for the kinetic parameter maps (ω₀ = 5) [Tsepas et al. 2026, Section 2.2 PINNs with implicit neural representations, ‘Loss function’]. That paper is simulation-only and does not ablate the SIREN choice. A model of an abdominal aortic aneurysm likewise added Fourier features based on the work of Tancik et al. [Arques et al. 2026, Section 3.3 PINN implementation, ‘3.3.1 Problems of the PINN architecture’] inside a modulated Fourier network [Arques et al. 2026, Figure 5].

### The cardiac case: a smoothed scar border

The cardiac paper names spectral bias as the cause of a visible error. The authors explain that myocardial scars and tissue heterogeneities manifest as high-frequency spatial components, although the associated displacement field is typically smooth [Höfler et al. 2025, Section 2.5 Network architecture, ‘2.5.3 Fourier features’]. They therefore use Fourier feature embeddings for the parameter field network only [Höfler et al. 2025, Section 2.5 Network architecture, ‘2.5.3 Fourier features’], with 24 features for one scar [Höfler et al. 2025, Section 3.2 Heterogeneous test case - detection of scars, ‘3.2.1 Single spherical scar in…] and 18 for two [Höfler et al. 2025, Section 3.2 Heterogeneous test case - detection of scars, ‘3.2.2 Two spherical scars’]. The scale had to be small: they observed salt-and-pepper artefacts at too high a frequency, leading to a choice of σ_F between 1 and 3 [Höfler et al. 2025, Section 2.5 Network architecture, ‘2.5.3 Fourier features’], while too low a value gives blurry results [Höfler et al. 2025, Section 2.5 Network architecture, ‘2.5.3 Fourier features’].

Even so, with ground-truth active stress from 7.87 kPa in the scar core to 118.08 kPa in healthy tissue [Höfler et al. 2025, Figure 7], the reconstructed parameter field appears smoother than the ground truth, attributable to spectral bias [Höfler et al. 2025, Section 3.2 Heterogeneous test case - detection of scars, ‘3.2.1 Single spherical scar in…], and thresholding shows a slight underestimation of the scarred area [Höfler et al. 2025, Section 3.2 Heterogeneous test case - detection of scars, ‘3.2.1 Single spherical scar in…]. This is the smoothing of Figure 2 in three dimensions: the flank of the scar is the high-frequency part, and it is learned last. The paper does not compare Fourier features with SIREN or with a plain network on the same case.

## 3. Balancing the loss terms

**In short.** A physics-informed loss adds several terms: how well the equation is satisfied inside the domain, how well the boundary and initial conditions hold, and how well the data are matched. Their gradients can differ in size by orders of magnitude, and the optimiser then serves the loud term and neglects the quiet one. Even gradients of equal size can point in opposite directions, so that a step that helps one term hurts the other. Remedies reweight the terms by their gradient sizes, reweight individual points by their residuals, or edit the gradients so they no longer conflict. In the cardiac case, the most aggressive reweighting made the estimate four times worse while pointwise reweighting made it best, so each weighting scheme has to be tested on the problem at hand.

### Conflicts in magnitude

Wang, Teng, and Perdikaris traced a common failure to an unstable imbalance in the magnitude of the back-propagated gradients during model training [Wang et al. 2020a, Section 1 Introduction]. Their analysis of a one-dimensional Poisson problem shows that when the solution varies quickly, the norm of gradients of the residual term may be much greater than the gradients of the boundary term, thus biasing training towards neglecting the boundary data-fit term [Wang et al. 2020a, Section 2.3 Gradient analysis for physics-informed neural networks]. This is §1 seen from the gradients: the residual carries the operator’s amplification and the boundary term does not. A fixed weight $\lambda_{bc}$ can compensate, but the right value depends on the problem and changes during training (lecture t3 §2 of the thrombosis-ai series shows on an advection–diffusion example what one fixed weight does).

**Learning-rate annealing.** An early adaptive scheme sets each weight from the ratio of gradient sizes and smooths it in time,

$$
\hat\lambda_i = \frac{\max_j |\partial_{\theta_j} L_r|}{\overline{|\partial_{\theta_j} L_i|}}, \qquad \lambda_i \leftarrow (1-\alpha)\lambda_i + \alpha\hat\lambda_i ,
$$

where $j$ runs over the components of the parameter vector, so the numerator is the largest absolute entry of the residual gradient and the bar is the mean absolute entry of the gradient of term $i$ (Wang et al. 2020a). On a Helmholtz problem the same network of 4 hidden layers and 50 neurons after 40,000 iterations reached a relative error of 1.81 × 10⁻¹ with fixed weights [Wang et al. 2020a, Figure 1] and 1.27 × 10⁻² with annealing [Wang et al. 2020a, Figure 6].

**Gradient-norm balancing.** A later form, used in the cardiac paper and in the pipeline of the SOAP study below, equalises the norms of the weighted gradients:

$$
\hat\lambda_i = \frac{\sum_j \|\nabla_\theta L_j\|}{\|\nabla_\theta L_i\|}, \qquad \lambda_i \leftarrow (1-\alpha)\lambda_i + \alpha\hat\lambda_i, \quad 0<\alpha<1 .
$$

In the cardiac paper, the global weights are computed via this balance property [Höfler et al. 2025, Section 2.4 Hyperparameter tuning, ‘2.4.2 Adaptive weighting’] and α is a predefined hyperparameter controlling the moving average [Höfler et al. 2025, Section 2.4 Hyperparameter tuning, ‘2.4.2 Adaptive weighting’].

**NTK-based weights.** Wang, Yu, and Perdikaris looked at the same imbalance through the neural tangent kernel and found a remarkable discrepancy in the convergence rate of the different loss components [Wang et al. 2020b, Abstract]. Each term’s kernel block has an average convergence rate, the mean of its eigenvalues, Tr(K)/N for a block with N points [Wang et al. 2020b, Section 5 Spectral bias in physics-informed neural networks], and the weights are trace ratios,

$$
\lambda_{bc} = \frac{\operatorname{Tr}K}{\operatorname{Tr}K_{uu}}, \qquad \lambda_r = \frac{\operatorname{Tr}K}{\operatorname{Tr}K_{rr}},
$$

where $K_{uu}$ and $K_{rr}$ are the blocks of the kernel for the boundary and residual points (Wang et al. 2020b). Only traces are needed, so it suffices to compute the trace of the corresponding NTK matrices [Wang et al. 2020b, Section 6 Practical insights]. On a one-dimensional Poisson problem with solution $\sin(4\pi x)$, the adaptive weights improved the relative error by about two orders of magnitude [Wang et al. 2020b, Section 7.2 Adaptive training for PINNs]. The cardiac authors chose the more lightweight gradient-based scheme [Höfler et al. 2025, Section 2.4 Hyperparameter tuning, ‘2.4.2 Adaptive weighting’] over this one.

### Pointwise weights: residual-based attention

Global weights treat every collocation point of a term alike. Residual-based attention (RBA) gives each point its own weight, which grows where the residual stays large (Anagnostopoulos et al. 2023). The original is a gradient-less weighting, a bounded function of the evolving cumulative residuals [Anagnostopoulos et al. 2023, Abstract], with an update modelled on the exponentially weighted moving averages of RMSprop and Adam [Anagnostopoulos et al. 2023, 2.2. Residual-based attention (RBA) scheme]. In the form used by the cardiac paper,

$$
\lambda^{n+1}(\mathbf x) = \beta_{\text{RBA}}\,\lambda^n(\mathbf x) + \eta^*\,\frac{e^n(\mathbf x)}{\|e^n\|_\infty} + \lambda_0 ,
$$

where $e^n(\mathbf x)$ is the squared PDE residual at point x after iteration n [Höfler et al. 2025, Section 2.4 Hyperparameter tuning, ‘2.4.3 Residual-Based Attention mechanism’], and β_RBA \> 0 is a decay (the paper’s γ), η\* \> 0 a learning rate, and λ₀ ≥ 0 a lower bound [Höfler et al. 2025, Section 2.4 Hyperparameter tuning, ‘2.4.3 Residual-Based Attention mechanism’]. The cardiac authors update the weights every five iterations for efficiency [Höfler et al. 2025, Section 2.4 Hyperparameter tuning, ‘2.4.3 Residual-Based Attention mechanism’]. The original paper normalises the absolute residual, and in it an offset λ₀ may be added as a lower bound [Anagnostopoulos et al. 2023, 2.2. Residual-based attention (RBA) scheme], which was only used in one of its cases [Anagnostopoulos et al. 2023, 2.2. Residual-based attention (RBA) scheme]. On the Allen–Cahn benchmark it reports a relative error of 5.8 × 10⁻⁵ averaged over five seeds [Anagnostopoulos et al. 2023, 3.1. Dynamic case: 1D Allen-Cahn equation], with Fourier features and a modified MLP alongside. The modified MLP is the architecture of Wang, Teng, and Perdikaris that explicitly accounts for multiplicative interactions between input dimensions and enhances the hidden states with residual connections [Wang et al. 2020a, Section 2.6 An improved fully-connected neural architecture]. Its own ablation, which takes the best of the five seeds as the full model [Anagnostopoulos et al. 2023, 3.1.1. Ablation Study for Allen-Cahn] and so reports a lower figure for it than the five-seed mean, shows how much each part contributes: RBA with Fourier features and the modified MLP with Fourier features both reached 1.0 × 10⁻⁴, and all three together 4.57 × 10⁻⁵ [Anagnostopoulos et al. 2023, 3.1.1. Ablation Study for Allen-Cahn], while RBA alone reached 5.2 × 10⁻³ [Anagnostopoulos et al. 2023, 3.1.1. Ablation Study for Allen-Cahn].

Self-adaptive PINNs reach a similar pointwise weighting by a different route: the network is trained to minimise the losses and maximise the weights at the same time [McClenny and Braga-Neto 2020, Abstract]. GradNorm, from multi-task learning, balances training by dynamically tuning gradient magnitudes [Chen et al. 2017, Abstract].

### Evidence from the cardiac case

The cardiac paper compares the schemes on one homogeneous quasi-static test with noise LD = 0.05 and ten seeds. The relative errors on $S_a$ are 7.18% with fixed weights, 29.0% with gradient balancing at α = 0.5, 9.01% at α = 0.1 and 4.59% with RBA [Höfler et al. 2025, Table 1]. The best estimate of S_a is achieved using RBA on the PDE loss [Höfler et al. 2025, S-2 Comparison of results using adaptive weights / RBA], and the authors use RBA for the PDE loss in all the test cases presented [Höfler et al. 2025, Section 3 Results]. Gradient balancing did not help: the best result is still achieved without weight balancing, and high values of α lead to worse results [Höfler et al. 2025, S-2 Comparison of results using adaptive weights / RBA], while a small α gives results comparable to no balancing, with less variability [Höfler et al. 2025, S-2 Comparison of results using adaptive weights / RBA].

**Figure 3.** Relative error on the active-stress parameter $S_a$ in the quasi-static cardiac test with noise LD = 0.05, averaged over iterations 9,900 to 10,000 and then over ten seeds. Fixed weights 7.18%, gradient-norm balancing 29.0% ($\alpha = 0.5$) and 9.01% ($\alpha = 0.1$), residual-based attention 4.59%. Adaptive weighting is not automatically better: the most aggressive balancing quadrupled the error. One homogeneous test case. The main results table of the same paper reports 4.93% for the same setting with RBA, averaged in the other order.

The paper also analyses the weights as a multi-objective problem. It notes that the overall PINN performance depends crucially on this scalarisation of the multi-objective problem [Höfler et al. 2025, Section 2.4 Hyperparameter tuning, ‘2.4.1 Analysis of the apparent Pareto fronts’] and analyses the apparent Pareto fronts for a representative test case [Höfler et al. 2025, Section 2.4 Hyperparameter tuning, ‘2.4.1 Analysis of the apparent Pareto fronts’].

### Conflicts in direction

Even gradients of equal size can point in nearly opposite directions, and then a step along their sum makes one term worse. The SOAP study names directional gradient conflicts during PINN training as a critical bottleneck [Wang et al. 2025a, Abstract] and measures them with an alignment score of $N_L$ loss gradients $v_i$:

$$
\mathcal S(v_1,\dots,v_{N_L}) = 2\left\|\frac{1}{N_L}\sum_{i=1}^{N_L} \frac{v_i}{\|v_i\|}\right\|^2 - 1 .
$$

For two vectors the alignment score equals their cosine similarity [Wang et al. 2025a, Section 3 Gradient Alignment in PINNs]. It is 1 for parallel gradients, 0 for orthogonal ones, and −1 for opposite ones. For a two-layer network at small random initialisation, the alignment score converges to a binary random variable in the infinite-width limit [Wang et al. 2025a, Section 4 Intra-step Gradient Alignment of PINNs at Initialization], negative with probability one half, so conflict can be present at initialisation.

**Worked example (ours).** Let the boundary gradient be $g_b = (1, 0)$ and the residual gradient ten times longer at 120° to it, $g_r = (-5, 8.66)$. The cosine is −0.5. A small step $-\eta(g_b + g_r)$ changes the boundary loss by $-\eta\, g_b\cdot(g_b + g_r) = -\eta(1 - 5) = +4\eta$: the boundary term gets worse while the residual improves.

**Gradient surgery.** PCGrad removes the conflict: if the gradients of two tasks are in conflict, i.e. their cosine similarity is negative, the gradient of each is projected onto the normal plane of the other [Yu et al. 2020, Section 2.3 ​​​PCGrad: Project Conflicting Gradients]. In the example, $g_r$ loses its component along $g_b$ and $g_b$ its component along $g_r$. The surgered step then lowers both losses to first order. ConFIG ensures a positive dot product between the final update and each loss-specific gradient [Liu et al. 2024a, Abstract], and dual cone gradient descent keeps the update in the region where the inner products with both the residual and the boundary gradients are non-negative [Hwang and Lim 2024, Abstract]. The SOAP study’s assessment is that such first-order variants yield incremental improvements but remain constrained by the limitations of first-order updates [Wang et al. 2025a, Section 5 Gradient Alignment in Quasi Second-Order Optimization], and it argues that second-order methods remove most conflicts on their own (§5).

**Figure 4.** Two loss gradients in the plane: the boundary or initial term $g_b$ (teal), the residual term $g_r$ (magenta), their sum (dashed), and the step after gradient surgery (ochre). At the default, $g_r$ is ten times longer than $g_b$ and 120° away from it. The cosine is −0.50, and a small step along the sum raises the boundary loss while lowering the residual loss. After each gradient is projected onto the normal plane of the other, both losses fall. *Try:* reduce the angle below 90°, where the cosine turns positive and surgery does nothing. Two dimensions stand in for millions of parameters, and only first-order changes are shown.

**The toy.** In the bolus problem the initial-condition term carries the bolus and the residual term carries the transport. At $U = 30$ the residual gradient grows with $U$ while the initial term’s does not, which is the magnitude conflict above. The expert’s guide trained on the closely related advection problem with speed 80 and initial profile $\sin x$ (§9). Removing the gradient-norm weights from its pipeline raised the relative error from 1.02 × 10⁻² to 1.13 [Wang et al. 2023, Table 3], worse than a conventional PINN.

## 4. Causal training for time-dependent problems

**In short.** In a time-dependent problem, what happens later follows from what happened earlier. A physics-informed loss summed over all times ignores that order. The network can satisfy the equation at late times with a wrong, often trivial, solution before the correct initial state has been carried forward, and then it is stuck. Causal training weights each time window by how well all earlier windows are already fitted. Late windows stay silent until the early ones are right, then switch on. On a standard benchmark this alone reduced the error more than three hundredfold.

### The bias towards late times

Wang, Sankaran, and Perdikaris trained a standard PINN on the Allen–Cahn equation and tracked the residual as a function of time. The residual is quite large near the initial state and rapidly decays to nearly zero after t = 0.5 [Wang et al. 2022a, Section 2 Physics-informed neural networks (PINNs), ‘PINNs can violate physical causality’]. A small residual at late times does not by itself show success: it is meaningful only if the PINN is well optimised and yields accurate predictions at the previous time steps [Wang et al. 2022a, Section 2 Physics-informed neural networks (PINNs), ‘PINNs can violate physical causality’]. The convergence rate of the temporal residual was larger at later times, indicating that the network is biased towards minimising the temporal residual for larger t [Wang et al. 2022a, Section 2 Physics-informed neural networks (PINNs), ‘An undesirable implicit bias’], so such models can profoundly violate the temporal causal structure inherent to time-dependent PDE systems [Wang et al. 2022a, Section 2 Physics-informed neural networks (PINNs), ‘An undesirable implicit bias’]. The expert’s guide found the same pattern in its diagnosis of a plain PINN on Allen–Cahn: the network tends to minimise the PDE residuals at later times first [Wang et al. 2023, Section 7.1 Allen-Cahn equation].

### Causal weights

Split the time interval into $N_t$ windows (or time slices) with residual losses $L(t_i, \theta)$. The causal loss is

$$
L(\theta) = \frac{1}{N_t}\sum_{i=1}^{N_t} w_i\, L(t_i,\theta), \qquad w_1 = 1,\quad w_i = \exp\!\Big(-\varepsilon\sum_{j=1}^{i-1} L(t_j,\theta)\Big) .
$$

The weights should be large, and allow minimisation of a window, only if all residuals before it are minimised properly [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘A simple re-formulation’], and ε is a causality parameter that controls the steepness of the weights [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘A simple re-formulation’]. Three details of the method matter in practice:

- The weights are constants for the optimiser: lax.stop_gradient prevents back-propagation through the computation of w_i [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘Causal training for PINN…]. The network cannot lower the loss by making early residuals large.
- The initial loss is treated as a special temporal residual at t = 0 [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘Fitting the initial data’], so nothing is fitted before the initial condition.
- A very small ε can prevent the network from effectively minimising the later temporal residuals, while a large ε makes the optimisation problem more difficult, because the earlier residuals must fall to a very small value before the later weights switch on [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘Sensitivity on the causa…]. The authors therefore anneal ε through an increasing sequence of values [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘Sensitivity on the causa…] and stop training once min_i w_i \> δ for a threshold δ in (0, 1) [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘A stopping criterion for…].

**Worked numbers on the toy (ours).** Split the bolus transport into four windows of length 0.25 and set $\varepsilon = 10$. Early in training, let the window losses be $(0.50, 0.40, 0.30, 0.20)$. Then

$$
w = \big(1,\ e^{-5},\ e^{-9},\ e^{-12}\big) \approx \big(1,\ 6.74\times10^{-3},\ 1.23\times10^{-4},\ 6.14\times10^{-6}\big).
$$

Only the first window, which carries the bolus from its initial position, is trained. Once its loss has fallen to 0.005, $w_2 = e^{-0.05} \approx 0.951$ and the second window is released. In the toy the bolus moves almost five times round the segment, so getting its position right in window 1 is what makes window 2 learnable at all.

**Figure 5.** The bolus toy in four time windows (slate profiles at each window’s middle time), with each window’s loss (grey) and causal weight (slate bars). At the default $\varepsilon = 10$ and window losses $(0.50, 0.40, 0.30, 0.20)$ the weights are $(1,\ 6.74\times10^{-3},\ 1.23\times10^{-4},\ 6.14\times10^{-6})$: later windows are silenced. *Try:* lower the first window’s loss to 0.005 and watch $w_2$ rise to 0.951. Then set $\varepsilon = 100$, the value used on Allen–Cahn, to see how much stricter the order becomes. The window losses are set by hand to show the rule. They are not taken from a trained network.

### Evidence

On Allen–Cahn the authors retrained the same network with ε = 100 for 3 × 10⁵ iterations under exactly the same hyperparameter settings [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘A simple re-formulation’], with no other modification besides the weighted residual loss [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘A simple re-formulation’]. The relative $L^2$ errors are 4.98 × 10⁻¹ for the original formulation, 2.33 × 10⁻² to 1.68 × 10⁻² for adaptive time sampling, self-attention, and time marching, 1.43 × 10⁻³ for causal training with a plain MLP, and 1.39 × 10⁻⁴ with a modified MLP [Wang et al. 2022a, Table 1]. The comparison rows come from other papers, so only the first and the causal MLP row share a protocol: a factor of about 350. Causal training costs little, since the weights are computed from loss values already in the computational graph [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘Causal training for PINN…].

Two cautions apply. First, the authors limited their attention to PDEs with periodic boundary conditions that can be enforced exactly [Wang et al. 2022a, Section 3 Causal training for physics-informed neural networks, ‘Causal training for PINN…]. Exact boundary conditions are the subject of pn4. Second, in the expert’s guide’s ablation on advection at speed 80, removing causal weighting from an otherwise complete pipeline changed the error only from 1.02 × 10⁻² to 1.49 × 10⁻² [Wang et al. 2023, Table 3]. Once Fourier features and gradient-norm weights are in place, the causal weights added little on that problem.

**Related remedies.** Curriculum training approaches the same difficulty by changing the problem instead of the weights: on convection, training first on small β and moving to β = 30 reduced the relative error from 8.97 × 10⁻¹ to 2.02 × 10⁻² [Krishnapriyan et al. 2021, Table 1]. Time marching trains one window after another with separate networks or restarts. Causal weighting keeps one network and one optimisation.

#### Results on chaotic and turbulent problems (research level)

The causal paper extends the method to Kuramoto–Sivashinsky and two-dimensional turbulence. In the regular Kuramoto–Sivashinsky regime the relative error is 3.49 × 10⁻⁴ [Wang et al. 2022a, Figure 6], and in the chaotic regime, with snapshots shown up to $t = 0.5$, 2.26 × 10⁻² [Wang et al. 2022a, Figure 9]. In the chaotic case accuracy depends on how far ahead the model predicts, as for any solver. For two-dimensional decaying turbulence the errors to $T = 1$ are 3.90 × 10⁻², 2.61 × 10⁻², and 3.53 × 10⁻² for the two velocity components and the vorticity [Wang et al. 2022a, Section 5.3 Navier-Stokes equation], and when the simulation is extended to $T = 2$ the relative error is above 10%, although the predictions look qualitatively correct [Wang et al. 2022a, Appendix G Navier-Stokes equation, ‘PINNs implementation’].

### The cardiac case

The cardiac paper sidesteps the time order. Since the active stress amplitude σ₀(x)S_a¹(t) decouples space and time, only one solution of the time trajectory S_a¹(t) is needed [Höfler et al. 2025, Section 3.1 Homogeneous test case, ‘3.1.2 Time-dependent model’], and it is calculated with standard ODE solvers [Höfler et al. 2025, Section 3.1 Homogeneous test case, ‘3.1.2 Time-dependent model’]. The network learns the space-dependent factor $\sigma_0(\mathbf x)$ and the displacement, with time as an input, but the timing of contraction is supplied. Causal weighting is the remedy a fully space–time version would need, one that learns the contraction profile itself, and it has not been tested on this problem.

## 5. Second-order and natural-gradient optimisers

**In short.** Instead of reweighting the loss, one can change how the optimiser steps. Adam rescales each parameter separately by its recent gradient size. Quasi-Newton methods such as L-BFGS estimate the curvature of the loss and step further along flat directions, which is what a narrow valley needs. Natural-gradient methods go further and measure the step in terms of the function the network computes, which on one small Poisson problem in double precision gave errors thousands of times lower than Adam. The common recipe is Adam first, to get away from poor regions and saddle points, then a second-order method to converge. Exact natural gradients are expensive: each step needs a solve with as many unknowns as the network has parameters. Recent work therefore approximates the curvature or moves the solve to the much smaller space of sample points.

### The common form of the update

Every optimiser in this section takes a step of the form

$$
\theta \leftarrow \theta - \eta\, M^{-1}\nabla_\theta L(\theta),
$$

and differs in the metric $M$: the identity (gradient descent), a diagonal second-moment estimate (Adam), a secant approximation of the Hessian built from recent gradients (L-BFGS), the damped Hessian $H + \zeta I$, solved by conjugate gradients with a Nyström preconditioner (NysNewton-CG, abbreviated NNCG), the energy Gram matrix $G$ (energy natural gradient, and SPRING, which adds momentum to it), a Kronecker-factored approximation of $G$ (K-FAC), or a per-layer preconditioner in a slowly rotating eigenbasis (SOAP). The more of the curvature $M$ captures, the less the step depends on the condition number of §1, and the more each step costs.

### Adam, then L-BFGS

Rathore et al. compared the three optimisers most used for PINNs on convection (with β = 40 [Rathore et al. 2024, A.1 Convection]), reaction, and wave problems, reporting the lowest loss for each across all network widths after hyperparameter tuning [Rathore et al. 2024, Table 1]. Adam followed by L-BFGS attains 14.2 times smaller error than Adam on the convection problem and 6.07 times smaller than L-BFGS on the wave problem [Rathore et al. 2024, Section 6.1 Adam+L-BFGS vs Adam or L-BFGS]. The reason for the order is the one from Background: running Adam first avoids saddle points that would attract L-BFGS, and running L-BFGS after Adam reduces the condition number of the problem, which leads to faster local convergence [Rathore et al. 2024, Section 6.2 Intuition From Optimization Theory]. They report that quasi-Newton methods improve the conditioning by 1000 times or more [Rathore et al. 2024, Section 1 Introduction]. The optimiser cannot change the Hessian of the loss. “Conditioning” here is that of the Hessian after rescaling by the quasi-Newton approximation, $\kappa(M^{-1/2}HM^{-1/2})$ in the notation of the step above, a matrix with the same eigenvalues as $M^{-1}H$. Their theory backs the switch: a method that switches from gradient descent to damped Newton after a fixed number of iterations gives fast linear convergence independent of the condition number [Rathore et al. 2024, Section 8 Theory].

| Optimiser            | Convection | Reaction |     Wave |
|:---------------------|-----------:|---------:|---------:|
| Adam                 |   $5.96\times10^{-2}$ | $2.12\times10^{-2}$ | $3.49\times10^{-1}$ |
| L-BFGS               |   $8.26\times10^{-3}$ | $3.83\times10^{-2}$ | $3.35\times10^{-1}$ |
| Adam + L-BFGS        |   $4.19\times10^{-3}$ | $1.92\times10^{-2}$ | $5.52\times10^{-2}$ |
| Adam + L-BFGS + NNCG |   $1.94\times10^{-3}$ | $9.92\times10^{-3}$ | $1.27\times10^{-2}$ |

Relative $L^2$ error after tuning, from Rathore et al. Tables 1 and 2.

Each source row lists the loss and the relative $L^2$ error for convection, reaction, and wave, and the table above keeps the error columns: Adam [Rathore et al. 2024, Table 1], L-BFGS [Rathore et al. 2024, Table 1], and Adam + L-BFGS [Rathore et al. 2024, Table 1] from Table 1, and Adam + L-BFGS + NNCG [Rathore et al. 2024, Table 2] from Table 2. The table rows (Rathore et al. 2024) are the published reference for the toy’s $D = 0$ limit at a speed of 40.

### Energy natural gradient

Müller and Zeinhofer proposed energy natural gradient descent, a natural gradient method with respect to a Hessian-induced Riemannian metric [Müller and Zeinhofer 2023, Abstract]. For a loss $L(\theta) = E(u_\theta)$, the Gram matrix is $G_{ij} = D^2E(u_\theta)[\partial_{\theta_i}u_\theta, \partial_{\theta_j}u_\theta]$, the second derivative of the energy in function space evaluated on the network’s tangent directions, and the step is $\theta \leftarrow \theta - \eta\,G^{+}\nabla L$ with $G^+$ the pseudo-inverse. Its motivation is that the update direction in function space corresponds to the Newton direction modulo an orthogonal projection onto the model’s tangent space [Müller and Zeinhofer 2023, Abstract], so the step is a Newton step on the PDE, taken as far as the network can represent it.

On a two-dimensional Poisson problem with a shallow tanh network of width 64, 257 trainable parameters [Müller and Zeinhofer 2023, 4.1. Poisson Equation], where natural-gradient methods and BFGS ran for 500 iterations and the others for 2 × 10⁵ [Müller and Zeinhofer 2023, 4.1. Poisson Equation], the median relative errors over ten initialisations are 1.1 × 10⁻³ for Adam [Müller and Zeinhofer 2023, 4.1. Poisson Equation], 4.4 × 10⁻⁴ for BFGS [Müller and Zeinhofer 2023, 4.1. Poisson Equation], and 2.4 × 10⁻⁷ for energy natural gradient [Müller and Zeinhofer 2023, 4.1. Poisson Equation], with all experiments run in double precision [Müller and Zeinhofer 2023, Algorithm 1 Energy Natural Gradient with Line Search]. One natural-gradient update costs only two to three Adam iterations [Müller and Zeinhofer 2023, 4.1. Poisson Equation] at this size.

The cost grows quickly with the network: $G$ is an $N_\theta\times N_\theta$ matrix for $N_\theta$ parameters, and natural-gradient and Gauss–Newton methods only scale to networks with a few thousand parameters due to the cost to evaluate, store, and invert the curvature matrix [Dangel et al. 2024, Abstract].

**Figure 6.** Left: relative $L^2$ error after tuning for Adam, L-BFGS, and Adam followed by L-BFGS (three greys, named in the legend) and a further NNCG phase (ochre) on convection ($\beta = 40$), reaction, and wave problems (Rathore et al. 2024). Right: median relative error over ten runs on two-dimensional Poisson with a 257-parameter network in double precision, with energy natural gradient in ochre, 500 iterations for BFGS and energy natural gradient, $2\times10^5$ for gradient descent and Adam (Müller and Zeinhofer 2023). On convection and wave the large gains come from the second-order phases. On reaction, L-BFGS alone is worse than Adam, and the full sequence gains about a factor of 2. The two panels are different problems, networks, and budgets and are not comparable with each other.

### SOAP and gradient alignment

SOAP comes from large-scale deep learning. It builds on Shampoo, a higher-order preconditioning method [Vyas et al. 2024, Abstract] that keeps one preconditioner for each side of a weight matrix, and on Adafactor, a variant of Adam that replaces the second-moment estimate by its best rank-1 approximation to reduce memory [Vyas et al. 2024, Section 2 Notation and Background]. Shampoo is equivalent to running Adafactor in the eigenbasis of Shampoo’s preconditioner [Vyas et al. 2024, Abstract], and SOAP runs AdamW in the eigenbasis provided by Shampoo [Vyas et al. 2024, Section 1 Introduction]. Because it is equivalent to running Adam in a rotated space, it introduces only one additional hyperparameter, the preconditioning frequency [Vyas et al. 2024, Abstract]. Lecture f3-3 §7 of the frontier-systems series derives the update.

For PINNs, the SOAP study argues that (quasi) second-order methods inherently mitigate gradient conflicts, thereby consistently outperforming Adam [Wang et al. 2025a, Abstract], the conflicts of §3. It reports that SOAP achieves state-of-the-art results on 10 PDE benchmarks, including turbulent flows at Reynolds numbers up to 10,000, with 2–10x accuracy improvements over existing methods [Wang et al. 2025a, Abstract]. Its own comparison table, with columns Adam, Adam + L-BFGS, Kron, Muon, and SOAP [Wang et al. 2025a, Table 3], scopes this. Kron and Muon are, like SOAP, quasi-second-order optimisers [Wang et al. 2025a, Section 3 Gradient Alignment in PINNs] from deep learning. SOAP has a lower error than Adam on all ten benchmarks and the lowest of the five optimisers on eight, while Muon is ahead on Kuramoto–Sivashinsky (3.51 × 10⁻² against 3.86 × 10⁻²) [Wang et al. 2025a, Table 3] and Ginzburg–Landau (4.58 × 10⁻³ against 4.78 × 10⁻³) [Wang et al. 2025a, Table 3]. Against Adam, the largest ratios in that table (ours) are on Grey–Scott, 3.61 × 10⁻³ against 1.88 × 10⁻⁴ [Wang et al. 2025a, Table 3], a factor of 19, and Rayleigh–Taylor instability, 7.32 × 10⁻² against 5.22 × 10⁻³ [Wang et al. 2025a, Table 3], a factor of 14. The other two flow benchmarks, lid-driven cavity and Kolmogorov flow, gain factors of 8 and 6: the cavity at Reynolds number 5,000, from 32.4% to 3.99% [Wang et al. 2025a, Section 6 Experiments, ‘Complex fluid dynamics’], and Kolmogorov flow at Reynolds number 10,000, 3.20% against 20.4% with the baseline [Wang et al. 2025a, Section 6 Experiments, ‘Complex fluid dynamics’]. Unlike L-BFGS, SOAP tolerates mini-batches: L-BFGS is unsuitable for large-scale or stochastic training, as gradient noise disrupts its Hessian updates and line search [Wang et al. 2025a, Section 5 Gradient Alignment in Quasi Second-Order Optimization].

### Floating-point precision in optimiser comparisons

The SOAP study also compared natural gradient descent with SOAP on the Poisson problem of the energy natural gradient paper, in both float32 and float64, reporting the best results across ten random seeds [Wang et al. 2025a, Section 5 Gradient Alignment in Quasi Second-Order Optimization]. It concludes that natural gradient underperforms SOAP. On the same network $[2, 256, 1]$ the table also shows the effect of precision: natural gradient reaches 1.56 × 10⁻¹ in float32 and 6.10 × 10⁻⁷ in float64 [Wang et al. 2025a, Table 2], and SOAP 3.06 × 10⁻⁶ in float32 and 6.08 × 10⁻⁷ in float64 [Wang et al. 2025a, Table 2]. In double precision the two are level, and in single precision natural gradient is nearly five orders of magnitude worse, so the ranking depends on the floating-point precision as much as on the optimiser. A plausible reason (ours) is that a natural-gradient step solves a linear system with the Gram matrix, whose small eigenvalues single precision resolves poorly.

### The cardiac case

The cardiac paper uses the Adam-then-quasi-Newton recipe with full batches: 1,000 Adam epochs followed by 10,000 BFGS epochs [Höfler et al. 2025, Section 3.1 Homogeneous test case, ‘3.1.1 Quasi-static approximation’] in the quasi-static case, and in the time-dependent case 1,000 Adam epochs followed by at most 40,000 BFGS epochs [Höfler et al. 2025, Section 3.1 Homogeneous test case, ‘Homogeneous parameter as a scalar trainable parameter’], where BFGS stopped early in every run, after 16,770 and 27,040 epochs on average without and with noise [Höfler et al. 2025, Section 3.1 Homogeneous test case, ‘Homogeneous parameter as a scalar trainable parameter’]. The authors credit the combination, among other choices, for needing a substantially reduced number of neurons, epochs, and training points compared to previous PINNs for inverse problems in elasticity [Höfler et al. 2025, Section 4 Discussion]. Their networks are small: three hidden layers of 32, 16, and 8 neurons for the displacement with constant parameters [Höfler et al. 2025, Section 4 Discussion], and three layers of 30 neurons for the displacement with heterogeneous fields [Höfler et al. 2025, Section 4 Discussion]. That is within the range where an energy natural gradient would be affordable. No optimiser other than Adam and BFGS was tried.

#### Scaling natural gradients (research level)

Three routes make natural gradients affordable beyond a few thousand parameters.

- *Kronecker factorisation.* Dangel, Müller, and Zeinhofer propose Kronecker-factored approximate curvature for PINN losses [Dangel et al. 2024, Abstract], using Taylor-mode automatic differentiation to describe the differential operator’s computation graph as a forward network with shared weights [Dangel et al. 2024, Abstract]. They find it competitive with expensive second-order methods on small problems, scaling more favourably to higher-dimensional networks and PDEs, and consistently outperforming first-order methods and LBFGS [Dangel et al. 2024, Abstract].
- *Sample-space solves.* The step $(J^\top J + \zeta I)^{-1}J^\top r$, with damping $\zeta$, residual vector $r$, and $J = \partial r/\partial\theta$ its Jacobian (so $JJ^\top$ is the kernel of the residuals, not of the outputs), needs an $N_\theta\times N_\theta$ solve. The push-through identity rewrites it as $J^\top(JJ^\top + \zeta I)^{-1}r$, where the kernel matrix JJᵀ lives in sample space and is cheap to invert [Guzmán-Cordero et al. 2025, Section 3 Methods]. The cost falls from O(N_θ³) to O(N²N_θ) [Guzmán-Cordero et al. 2025, Section 3 Methods] for $N$ sample points (the paper writes $P$ for the parameter count), and $JJ^\top$ is the neural tangent kernel [Guzmán-Cordero et al. 2025, Section 3 Methods]. On a five-dimensional Poisson problem with batch size 3,500 [Guzmán-Cordero et al. 2025, Section 4 Experiments, ‘Implementation’], this increases the iteration speed by more than a factor of 30 [Guzmán-Cordero et al. 2025, Section 4 Experiments, ‘Implementation’], and the paper’s headline is the same L² error as the original method up to 75 times faster [Guzmán-Cordero et al. 2025, Abstract].
- *Momentum.* SPRING adds momentum without a line search, attaining an L² error an order of magnitude lower than KFAC on the 9+1-dimensional log-Fokker–Planck problem [Guzmán-Cordero et al. 2025, Section 4 Experiments, ‘Implementation’].

Both papers ran in double precision: in the K-FAC study each individual run is executed in double precision [Dangel et al. 2024, A.1 Hyper-Parameter Tuning Protocol], and in the Woodbury and SPRING study each run is executed in double precision [Guzmán-Cordero et al. 2025, A.1 Hyper-Parameter Tuning Protocol].

NysNewton-CG takes the damped Newton step $\Delta\theta = -(H + \zeta I)^{-1}\nabla L$ with an Armijo line search [Rathore et al. 2024, Section 7.2 NysNewton-CG (NNCG)] and solves for it with preconditioned conjugate gradients implemented with Hessian-vector products [Rathore et al. 2024, Section 7.2 NysNewton-CG (NNCG)]. The Nyström preconditioner exploits the fast spectral decay of the Hessian.

## 6. Preconditioned physics-informed operator losses

**In short.** §5 changed the optimiser to cope with a badly shaped loss. One can instead change the loss so it is well shaped to begin with. Classical solvers have long dealt with the same ill-conditioning: they apply an approximate inverse of the operator, called a preconditioner, before solving. Multiplying the residual by a cheap approximate inverse, such as one multigrid cycle, makes the physics-informed loss nearly as well conditioned as a supervised one. A neural operator trained this way, with no stored solutions at all, came close to supervised training on three test equations, matching it on two and trailing it on the third (3.2% against 2.0% error), and was, in the authors’ summary, four to twenty-five times more accurate than earlier physics-informed operator methods. The method needs a mesh and an operator a multigrid can handle, so it does not yet cover strongly advective flow such as the bolus toy.

### The preconditioned residual loss

The loss of §1 is modified to

$$
L_{\text{PLS}}(\mathbf u) = \tfrac12\|P(A\mathbf u - \mathbf f)\|^2 = \tfrac12\|PA(\mathbf u - \mathbf u^*)\|^2 ,
$$

with an invertible preconditioner $P$. Its Hessian is $(PA)^\top PA$. The choice P = I recovers the residual loss, and P = A⁻¹ recovers the perfectly conditioned supervised loss [Wen et al. 2026, Section 1 Introduction, ‘Preconditioned Physics-Informed Training’]. Between these extremes, approximate inverses computed by multigrid bring the conditioning close to that of supervised training and add negligible overhead [Wen et al. 2026, Section 1 Introduction, ‘Preconditioned Physics-Informed Training’]. The result is ill-conditioning reduced from O(h⁻⁴) to O(1) for elliptic problems and to O(h⁻²) for saddle-point problems [Wen et al. 2026, Section 1.1 Main Contributions], such as the Stokes equations, where velocity and pressure are solved together. This is a saddle-point problem in the linear-algebra sense (a symmetric but indefinite block system), not a saddle point of a loss as in Background. Because P enters only the loss function, the approach works with any neural operator architecture and adds no extra cost at inference [Wen et al. 2026, Section 1 Introduction, ‘Preconditioned Physics-Informed Training’]. For nonlinear residuals, P approximates the inverse Jacobian [Wen et al. 2026, Section 1 Introduction, ‘Preconditioned Physics-Informed Training’].

Compared with §5, the metric has moved from the optimiser into the loss. Gradient descent on $L_{\text{PLS}}$ with $P \approx A^{-1}$ behaves like gradient descent on the supervised loss. The optimiser can stay Adam.

**Worked numbers.** On a $65\times65$ Poisson grid the authors use a mixed preconditioner $P_t = (1-t)I + tA^{-1}$ to interpolate: P_t is a convex mixing between no preconditioning, P₀ = I, and data-driven training, P₁ = A⁻¹ [Wen et al. 2026, Section 3.1 Poisson Equation, ‘Ill-Conditioning Prevents Physics-Informed Training’]. Without preconditioning the Hessian has κ = 6.5 × 10⁵ [Wen et al. 2026, Section 3.1 Poisson Equation, ‘Ill-Conditioning Prevents Physics-Informed Training’], and after 500 Adam epochs the un-preconditioned run is at about 30% error against below 1% for supervised training (Introduction). Making $P$ more accurate stops paying off early: below a conditioning of about 10³ to 10⁴ (t between 0.05 and 0.1) there are diminishing returns, which the authors attribute to ill-conditioning induced by the neural network parametrisation [Wen et al. 2026, Section 3.1 Poisson Equation, ‘Ill-Conditioning Prevents Physics-Informed Training’]. A single multigrid V-cycle is enough: the geometric multigrid preconditioner performs virtually identically to data-driven training [Wen et al. 2026, Section 3.1 Poisson Equation, ‘Ill-Conditioning Prevents Physics-Informed Training’].

The same mix on the one-dimensional matrix of §1 (ours, with $A$ scaled so that its largest eigenvalue is 1): at $h = 1/64$ the Hessian’s condition number is $2.75\times10^6$ at $t = 0$, 391 at $t = 0.05$, 99 at $t = 0.1$, and 1 at $t = 1$. A small admixture of $A^{-1}$ removes almost all of the spread, because it lifts the smallest eigenvalues, which are the problem.

**Figure 7.** Top: the spectra of Figure 1 with a third curve (ochre), the Hessian of the residual loss preconditioned with $P_t = (1-t)I + tA^{-1}$, for the one-dimensional finite-difference Laplacian scaled to a largest eigenvalue of 1. At the default $h = 1/64$ and $t = 0.05$ its condition number is 391, against $2.75\times10^6$ without preconditioning. Bottom: reported relative errors for the preconditioned loss, supervised training, PINO, and physics-informed DeepONet on three equations (three seeds). *Try:* set $t$ to 0.1, then to 0.01. The mix depends on how $A$ is scaled, and our numbers are for the one-dimensional matrix, not the paper’s grid. Multigrid itself is not shown.

### Results

The method trains neural operators with no labelled solutions: an FNO on Poisson and Allen–Cahn on uniform grids, and the Geometry-Aware Operator Transformer (GAOT) [Wen et al. 2026, Appendix E Details of the Stokes Equation Experiment, ‘Neural Operator’], a transformer-based neural operator, on Stokes flow round a circular hole on an unstructured mesh. Errors are means over three seeds [Wen et al. 2026, Table 1].

| Equation         | Preconditioned | Supervised |  PINO | PI-DeepONet |
|:-----------------|---------------:|-----------:|------:|------------:|
| Poisson          |           5.1% |       4.7% | 33.1% |       21.4% |
| Allen–Cahn       |           3.2% |       2.0% |  5.3% |       90.0% |
| Stokes, velocity |           1.6% |       3.3% |     — |       39.7% |
| Stokes, pressure |          0.85% |      1.79% |     — |       36.7% |

Relative $L^2$ test error in per cent over three seeds, from Table 1 of the preconditioning paper. PINO was not run on Stokes.

The rows are Poisson [Wen et al. 2026, Table 1], Allen–Cahn [Wen et al. 2026, Table 1], and Stokes [Wen et al. 2026, Table 1] in the source table. Because no labels are needed, fresh samples can be drawn at every step, and for the Poisson equation this matches supervised training on 4,096 labelled solutions [Wen et al. 2026, Section 1.1 Main Contributions].

The abstract says the method is four to twenty-five times more accurate than previous physics-informed operator learning methods on the Poisson, Allen–Cahn, and stationary Stokes equations [Wen et al. 2026, Abstract]. From the table (our ratios), the baselines are 6.5 times (PINO) and 4.2 times (PI-DeepONet) less accurate on Poisson, and PI-DeepONet is 24.8 times less accurate on Stokes velocity and 43 times on Stokes pressure, well above the stated range. On Allen–Cahn, PI-DeepONet is 28 times less accurate, slightly above the range, and PINO only 1.7 times, below it. The authors explain the Allen–Cahn case: the PINO baseline trails by a factor of at least two, which is not in contradiction to the other results, as time-stepping operators are typically much tamer in their conditioning [Wen et al. 2026, Section 3.2 Allen-Cahn Equation, ‘Discussion’]. The factor of two holds against supervised training (5.3 against 2.0, 2.65 times), not against the preconditioned loss. The range in the abstract therefore spans three equations and two baselines, and individual ratios fall on either side of it.

### The toy and the cardiac case

The bolus toy is the case the method does not yet cover. Multigrid works for elliptic, diffusion-like operators, while $c_t + Uc_x$ at a Péclet number of $1.9\times10^4$ is dominated by advection, a non-symmetric operator for which standard multigrid is not designed. The paper tests no such case: its time-dependent example, Allen–Cahn, is diffusion–reaction.

The quasi-static cardiac residual is elliptic for a strongly elliptic material law, so a preconditioned residual would be a natural candidate. But the cardiac paper trains a PINN on one geometry, with no mesh and no operator learning, so there is no $A$ to precondition. Combining the two would mean training an operator over tissue fields on a finite-element mesh. No paper we read does this.

#### Open directions (research level)

The paper states its scope as linear and nonlinear, steady or time-dependent problems on structured and unstructured meshes. Advection-dominated, shock-forming, and other problems without symmetric positive-definite structure need preconditioners that are themselves an open topic in numerical analysis. A second open question is whether operator preconditioning and a curvature-aware optimiser (SOAP, or natural gradients in the form of §5) combine. The diminishing returns observed below $\kappa \approx 10^3$ point at the network’s own conditioning, which is what those optimisers address. We found no result on the combination.

## 7. Collocation sampling, domain decomposition, and derivative cost

**In short.** The choice of points at which the equation is checked also affects training. Residual-based sampling places more collocation points where the residual is large, such as at a bolus front or a scar border, and it was the best of ten sampling schemes in a broad comparison. Splitting the domain into pieces, each with its own small network, makes each piece easier to learn, but leaves fewer points per piece and can overfit. For equations in many dimensions, the cost of computing second derivatives becomes the bottleneck, and random estimators replace the full calculation.

### Residual-based adaptive sampling

Collocation points can be placed on a grid, at random, by Latin hypercube sampling, or by low-discrepancy sequences (Halton, Hammersley, Sobol), which cover the domain more evenly than random points. Wu et al. compared ten sampling schemes, including two they proposed. One of the two, the residual-based adaptive distribution (RAD), resamples points from

$$
p(\mathbf x) \propto \frac{r^{k_R}(\mathbf x)}{\mathbb E[r^{k_R}(\mathbf x)]} + c_R ,
$$

where $r(\mathbf x)$ is the PDE residual and k_R ≥ 0 and c_R ≥ 0 are two hyperparameters [Wu et al. 2022, Section 2.3 Nonuniform adaptive sampling, ‘2.3.2 Residual-based adaptive distribution (RA…]. The paper writes $k$ and $c$, and the subscript keeps them apart from the wave number and the concentration. Uniform random resampling is the special case k_R = 0 or c_R → ∞ [Wu et al. 2022, Section 2.3 Nonuniform adaptive sampling, ‘2.3.2 Residual-based adaptive distribution (RA…]. The other, RAR-D, keeps the existing points and adds new ones sampled from the same density [Wu et al. 2022, Section 2.3 Nonuniform adaptive sampling, ‘2.3.3 Residual-based adaptive refinement with…], and when k_R → ∞ only points with the largest residual are added [Wu et al. 2022, Section 2.3 Nonuniform adaptive sampling, ‘2.3.3 Residual-based adaptive refinement with…]. The suggested defaults are k_R = 1, c_R = 1 for RAD and k_R = 2, c_R = 0 for RAR-D [Wu et al. 2022, Section 3.4 Allen-Cahn equation].

On Burgers’ equation, whose solution forms a steep front, with 2,000 residual points [Wu et al. 2022, Table 2], the relative errors were 13.7% on a grid [Wu et al. 2022, Table 2], 3.02% with Hammersley points [Wu et al. 2022, Table 2], and 0.02% with RAD [Wu et al. 2022, Table 2]. RAD performed best among the 10 sampling methods on all forward and inverse problems [Wu et al. 2022, Section 3.1 Summary], but for smooth solutions some uniform methods such as Hammersley also produce sufficiently low errors [Wu et al. 2022, Section 3.1 Summary].

**Figure 8.** Residual-based sampling on the bolus. Top: a residual concentrated at the bolus (magenta). Bottom: 500 collocation points drawn from $p \propto r^{k_R}/\mathbb E[r^{k_R}] + c_R$ (ochre). At the recommended $k_R = 1$, $c_R = 1$, 32% of the points fall within three bolus widths of its centre, a stretch that holds 19% of the segment. With $k_R = 2$, $c_R = 0$ it is 73%, and with $k_R = 4$, $c_R = 0$, 96%. *Try:* set $k_R = 0$ for uniform sampling, then raise $k_R$ with $c_R = 0$ until almost no points are left elsewhere. The residual is a stand-in: the pointwise error of a fit that keeps wave numbers up to 5 only.

**The cardiac case.** The single-scar test uses fixed sets of 16,000 PDE and 5,120 boundary collocation points [Höfler et al. 2025, Table 6]. Residual-based attention (§3) does there what adaptive sampling does elsewhere, but by reweighting fixed points instead of moving them. Whether moving points to the scar border would sharpen it was not tested.

### Domain decomposition

Domain decomposition splits the domain into subdomains with a network each. XPINNs, which divide the domain into many subdomains and use separate neural networks in each subdomain [Moseley et al. 2021, Section 1 Introduction], couple neighbouring networks through additional interface loss terms [Moseley et al. 2021, Section 4.1 Workflow overview]. Conservative PINNs (cPINNs) are an earlier variant of the same idea for conservation laws. Hu et al. analysed when this helps. Decomposition splits the solution into simpler parts, which decreases the complexity needed to learn each part and boosts generalisation [Hu et al. 2021b, Abstract], but it leaves less training data in each subdomain, so such a model is prone to overfitting and may become less generalisable [Hu et al. 2021b, Abstract]. On five PDEs they show XPINNs performing better than, similar to, or worse than PINNs [Hu et al. 2021b, Abstract].

Finite-basis PINNs (FBPINNs) remove the interface terms. Networks learn basis functions defined over small, overlapping subdomains [Moseley et al. 2021, Abstract], each confined to its subdomain by multiplying it with a differentiable window function [Moseley et al. 2021, Figure 2], so that interface continuity holds by construction and no additional interface terms are needed in the loss [Moseley et al. 2021, Section 1 Introduction]. They also target spectral bias, using separate input normalisation over each subdomain [Moseley et al. 2021, Abstract]: a feature that is sharp on the whole domain is broad on a small, rescaled subdomain.

### Derivative cost in high dimension

The Laplacian in $d$ dimensions needs $d$ second derivatives per point (a general second-order operator up to $d(d+1)/2$), and automatic differentiation of the full Hessian of $u_\theta$ with respect to its input $\mathbf x$ (not the loss Hessian of Background) is costly. Hutchinson trace estimation uses $\operatorname{Tr}(B) = \mathbb E[\mathbf v^\top B\mathbf v]$ for a square matrix $B$ (here $\nabla^2_{\mathbf x}u_\theta$, whose trace is the Laplacian) and random vectors $\mathbf v$ with independent zero-mean, unit-variance entries, so that the calculation of the entire Hessian matrix becomes a Hessian-vector product [Hu et al. 2023b, Abstract], computed via Taylor-mode automatic differentiation with much lower memory [Hu et al. 2023b, Abstract]. Stochastic dimension gradient descent decomposes the residual gradient into pieces corresponding to different dimensions and samples a subset of them in each iteration [Hu et al. 2023a, Abstract], and solved nonlinear PDEs in 12 hours for 100,000 dimensions on a single GPU [Hu et al. 2023a, Abstract]. Cardiovascular problems are three-dimensional in space, so these estimators matter there mainly when many parameters are added as network inputs.

## 8. A training and debugging checklist

**In short.** Before training, put every term of the problem on a similar scale and check the residual code on a solution you know. During training, log each loss term and its gradient size separately, and for time-dependent problems the loss per time window. Match the symptom to the cause: a boundary or initial term that stalls points to unbalanced terms, late times fitted before early ones to causality, a blurred sharp feature to spectral bias, a slow crawl at low loss to conditioning. Finish with a second-order optimiser in double precision. Judge the result against a reference solution, never by the residual alone.

Each item names the cause it addresses and the section that explains it.

1.  **Nondimensionalise** so that inputs, outputs, and loss terms are of order one. This is the first step of the expert’s guide: the procedure begins with the non-dimensionalisation of the PDE system, ensuring that input and output variables are in a reasonable range [Wang et al. 2023, Figure 1]. Unscaled problems shift the burden to the weights. In the cardiac single-scar case the weights span 10² for data and 10⁻¹ for the PDE [Höfler et al. 2025, Table 6], with the boundary weight lower still (§1).
2.  **Check the residual on a manufactured solution** before training: insert a known function, compute the source it implies, and confirm that the coded residual vanishes. It separates coding errors from training failures (pn1).
3.  **Log per term**: each loss $L_i$, each gradient norm $\|g_i\|$, the alignment score of §3, and, for time-dependent problems, the window losses and $\min_i w_i$ of §4. The expert’s guide diagnosed a failing Allen–Cahn run exactly this way, finding residual gradients dominating those of the initial condition, and the network minimising residuals at later times first [Wang et al. 2023, Section 7.1 Allen-Cahn equation].
4.  **If a boundary or initial term stalls while the residual falls**, balance the terms (§3), starting with a small moving-average rate: in the cardiac case $\alpha = 0.5$ quadrupled the error while $\alpha = 0.1$ did not. For time-dependent problems add causal weights (§4).
5.  **If a sharp feature is blurred**, add Fourier features (§2), on the network that carries the sharp feature, with a scale swept over a small range. Too high a scale fits noise.
6.  **Train with Adam, then a second-order phase** (§5): L-BFGS with full batches, an energy natural gradient or SPRING (energy natural gradient with momentum, §5) when the network is small enough, or SOAP when mini-batches are needed. Run the second-order phase in float64: in the SOAP study’s own table, natural gradient on a $[2, 256, 1]$ network went from $1.56\times10^{-1}$ in float32 to $6.10\times10^{-7}$ in float64, level with SOAP on the same network (§5).
7.  **For operator learning on a mesh**, precondition the residual loss with a multigrid cycle (§6).
8.  **If solutions have fronts**, resample collocation points by residual, starting from $k_R = 1$, $c_R = 1$ (§7).
9.  **Judge by error against a reference solution.** A small residual is not a small error: on convection a loss of 10⁻³ still gave a relative error around 10⁻¹ [Rathore et al. 2024, Section 4 Good Solutions Require Near-zero Loss], and a plain PINN on reaction–diffusion at ρ = 5, ν = 5 reached 93% relative error [Krishnapriyan et al. 2021, Section 3.2 Learning reaction-diffusion, ‘Observations’]. Compare with a tuned classical solver as well (pn6).

| Symptom                                                | Likely cause         | First remedy                               | Section    |
|:-------------------------------------------------------|:---------------------|:-------------------------------------------|:-----------|
| loss falls fast, then crawls, and the error stays high | ill-conditioning     | Adam then L-BFGS, or precondition the loss | §1, §5, §6 |
| boundary or initial term stalls, residual falls        | magnitude conflict   | gradient-norm or NTK weights               | §3         |
| one term’s loss rises when the other falls             | directional conflict | second-order optimiser or gradient surgery | §3, §5     |
| sharp feature blurred, broad shape right               | spectral bias        | Fourier features or SIREN                  | §2         |
| late-time residual small, early-time large             | violated causality   | causal weights, curriculum                 | §4         |
| error concentrated at a front                          | too few points there | residual-based resampling                  | §7         |
| results vary strongly with the seed                    | several of the above | log per term, then the rows above          | §8         |

Symptoms, causes, and first remedies.

**The checklist applied to the cardiac case.** The authors pretrain on data and then use Adam followed by BFGS (item 6), use Fourier features on the parameter network only (item 5), balance terms by residual-based attention after comparing schemes (item 4), and impose Dirichlet conditions exactly, which removes a boundary term (pn4). They train an ensemble of networks with different initial weights [Höfler et al. 2025, Section 4 Discussion] and report the number of successful seeds, which is the right response to the “results vary with the seed” row. Not reported: logs of gradient norms or alignment, a test of precision, and adaptive sampling. Nondimensionalisation is not described. The weights in their tables do the scaling.

## 9. Published evidence

**In short.** Most remedies were tested by their authors on a handful of standard equations, often against weak baselines from other papers, and rarely with more than a few seeds. The strongest evidence is for second-order optimisers after Adam and for causal weights on time-dependent benchmarks. Adaptive loss weights help in some settings and hurt in others. No cardiovascular study we read compares optimisers or tests causal weighting, and the one cardiac comparison of loss weights is a single test case.

The table collects the main result for each remedy with its setting. “Same protocol” means the baseline and the remedy were run by the same authors with the same network and budget, unless the cell says otherwise.

| Remedy                                | Setting                                                                        | Baseline                          | Reported result                                                             | Same protocol                                                                | Assessment                                                                                                         |
|:--------------------------------------|:-------------------------------------------------------------------------------|:----------------------------------|:----------------------------------------------------------------------------|:-----------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------|
| Preconditioned residual loss          | Poisson, Allen–Cahn, and Stokes, FNO and GAOT, three seeds                     | PINO, PI-DeepONet, supervised     | 5.1, 3.2, 1.6% against 33.1, 5.3 (PINO) and 21.4, 90.0, 39.7% (PI-DeepONet) | same authors and data; PINO on the same FNO, PI-DeepONet a different network | strong on elliptic problems, ratio to PINO 1.7 on Allen–Cahn                                                       |
| Adam then L-BFGS                      | convection ($\beta = 40$), reaction, and wave, best over widths after tuning       | Adam, L-BFGS                      | convection $4.19\times10^{-3}$ against $5.96\times10^{-2}$                                        | yes                                                                          | consistent across three problems                                                                                   |
| NNCG after Adam + L-BFGS              | same                                                                           | Adam + L-BFGS                     | convection $1.94\times10^{-3}$, wave $1.27\times10^{-2}$                                          | yes                                                                          | a further factor of about 2 to 4                                                                                   |
| Energy natural gradient               | 2D Poisson, 257 parameters, ten runs, float64, 500 against $2\times10^5$ iterations | Adam, BFGS                        | median $2.4\times10^{-7}$ against $1.1\times10^{-3}$                                            | same network, different iteration budgets                                    | small networks only, precision matters                                                                             |
| SOAP                                  | 10 benchmarks incl. Kolmogorov flow at Re = 10,000                             | Adam within the authors’ pipeline | 3.20% against 20.4% (Kolmogorov)                                            | yes                                                                          | better than Adam on all 10, best of five optimisers on 8, by the authors of the baseline pipeline                  |
| Causal weights                        | Allen–Cahn, same network and settings                                          | original PINN                     | $1.43\times10^{-3}$ against $4.98\times10^{-1}$                                                   | yes                                                                          | strong. Little extra gain on advection once other parts are in place                                               |
| Learning-rate annealing               | Helmholtz, $4\times50$ network, 40,000 iterations                                 | fixed weights                     | $1.27\times10^{-2}$ against $1.81\times10^{-1}$                                                   | yes                                                                          | one problem, single run                                                                                            |
| NTK trace weights                     | 1D Poisson, $\sin(4\pi x)$                                                           | fixed weights                     | about two orders of magnitude lower error                                   | yes                                                                          | simple test problem                                                                                                |
| Gradient balancing, RBA               | cardiac quasi-static, LD = 0.05, ten seeds                                     | fixed weights                     | RBA 4.59%, balancing 29.0% ($\alpha = 0.5$), fixed 7.18%                          | yes                                                                          | one homogeneous case, adaptive not automatically better                                                            |
| RBA (original)                        | Allen–Cahn, five seeds, with Fourier features and modified MLP                 | results from other papers         | $5.8\times10^{-5}$                                                                    | no                                                                           | its ablation gives Fourier features most of the gain                                                               |
| Fourier features (in a full pipeline) | Allen–Cahn and advection at speed 80, ablation                                 | pipeline without them             | Allen–Cahn $5.84\times10^{-4}$ against $4.35\times10^{-1}$                                        | yes                                                                          | the largest single component on Allen–Cahn, third on advection after gradient-norm weights and the temporal period |
| Curriculum on $\beta$                | convection $\beta = 30$                                                            | regular PINN                      | $2.02\times10^{-2}$ against $8.97\times10^{-1}$                                                   | yes                                                                          | one problem family                                                                                                 |
| RAD sampling                          | Burgers, 2,000 points                                                          | grid, Hammersley                  | 0.02% against 13.7% and 3.02%                                               | yes                                                                          | front-dominated problem, uniform sampling suffices for smooth ones                                                 |

Evidence by remedy. Numbers are relative $L^2$ errors unless stated, from the sections cited above and, for the Fourier-feature row, from the paragraph below.

**The advection ablation.** The expert’s guide is the closest published experiment to the bolus toy: advection with speed 80 (the paper’s c = 80) and initial condition sin(x) [Wang et al. 2023, Section 7.2 Advection equation] on a periodic domain. The full pipeline (imposed temporal periodicity, Fourier features, random weight factorisation, gradient-norm weights, and causal weights) reached $1.02\times10^{-2}$. Random weight factorisation writes the weight vector of each neuron as a direction vector times a trainable scale factor assigned to each individual neuron [Wang et al. 2023, Section 4.3 Random weight factorization]. Removing one component at a time gave 7.37 × 10⁻¹ without the temporal period, 4.29 × 10⁻¹ without Fourier features, 1.31 × 10⁻² without random weight factorisation, 1.13 without gradient-norm weights, and 1.49 × 10⁻² without causal weights, against 9.51 × 10⁻¹ for a conventional PINN [Wang et al. 2023, Table 3], with columns in the order time period, Fourier feature, RWF, grad norm, causal [Wang et al. 2023, Table 3]. On this problem, gradient-norm weights, the temporal period, and Fourier features carried the result, in that order, and causal weights added little once they were in place. No seeds or repeats are reported for the ablation. The same paper’s Allen–Cahn ablation, which has no temporal period, ranks Fourier features first: the full pipeline reached 5.84 × 10⁻⁴, and disabling the Fourier feature embedding had the most significant negative impact, at 4.35 × 10⁻¹ [Wang et al. 2023, Section 7.1 Allen-Cahn equation].

**Missing experiments.**

- No cardiovascular study we read compares optimisers, tests causal weighting, or tests SIREN against Fourier features on the same problem.
- Residual-based attention and gradient balancing are compared on one homogeneous cardiac test only.
- No SOAP or natural-gradient result exists on a cardiovascular problem in the papers we read.
- The preconditioned loss has not been tested on advection-dominated transport, which is what contrast imaging produces.

## 10. Summary and defaults

**In short.** Physics-informed training stalls for four separable reasons: the differential operator makes the loss badly conditioned, networks learn fine detail last, the loss terms compete, and time order is ignored. Each has remedies, and several can be used together. A sensible default is to scale the problem, start with Adam and finish with a second-order method in double precision, add Fourier features when a sharp feature is expected, add causal weights for evolution problems, and judge the result against a reference solution.

| Cause              | What it does                          | What changes           | Remedies                                                                            | Section    |
|:-------------------|:--------------------------------------|:-----------------------|:------------------------------------------------------------------------------------|:-----------|
| Ill-conditioning   | Hessian $A^\top A$, $\kappa \propto h^{-4}$            | the metric of the step | L-BFGS, NNCG, energy natural gradient, K-FAC, SPRING, SOAP, preconditioned loss     | §1, §5, §6 |
| Spectral bias      | fine detail learned last              | the parametrisation    | Fourier features, SIREN, subdomain normalisation                                    | §2, §7     |
| Term conflicts     | one term dominates or opposes another | the weights            | annealing, gradient-norm and NTK weights, RBA, gradient surgery, second-order steps | §3, §5     |
| Violated causality | late times fitted first               | the weights            | causal weights, curriculum, time marching                                           | §4         |

The remedy map.

- A residual loss has Hessian $A^\top A$ where a supervised loss has the identity. On the one-dimensional Laplacian at $h = 1/64$ the condition numbers are $2.75\times10^6$ and 1 (§1).
- Networks fit low frequencies first. The cardiac scar border came out smoother than the truth even with Fourier features on the parameter network (§2).
- Adaptive weights are not automatically better: in the cardiac test, aggressive gradient balancing gave 29.0% error against 7.18% for fixed weights and 4.59% for residual-based attention (§3).
- Causal weights reduced the Allen–Cahn error from $4.98\times10^{-1}$ to $1.43\times10^{-3}$ with the same network (§4).
- Adam then L-BFGS beat either alone on three benchmarks. On a small network in double precision an energy natural gradient reached $2.4\times10^{-7}$ where Adam reached $1.1\times10^{-3}$. Comparisons between second-order methods depend on floating-point precision (§5).
- A multigrid-preconditioned residual loss made label-free operator training match supervised training on elliptic problems. It does not yet cover advection-dominated transport (§6).

**Defaults for a new problem.** Nondimensionalise. Check the residual on a manufactured solution. Train with Adam, then L-BFGS in float64 (an energy natural gradient if the network has at most a few thousand parameters). Add causal weights for evolution problems, Fourier features on the network that carries a known sharp feature, and residual-based resampling when solutions have fronts. Log per-term losses and gradient norms throughout, and report errors against a reference solution with the number of successful seeds.

## 11. Open questions

- **Preconditioning beyond elliptic problems.** Operator preconditioning has shown mesh-independent conditioning for elliptic problems and improved conditioning for saddle-point problems. Advection-dominated and shock-forming residuals, which contrast transport in vessels produces, have no tested preconditioned loss.
- **When adaptive weights help.** Gradient-norm balancing was essential in one advection ablation and harmful in the cardiac test. No study we read predicts in advance which setting a problem is in.
- **Second-order methods at the scale of cardiac geometries.** Exact natural gradients are limited to a few thousand parameters. Kronecker factorisation and sample-space solves extend the range, but none has been tested on a three-dimensional patient geometry.
- **Combining remedies.** Whether a preconditioned loss and a curvature-aware optimiser add up has not been tested in the papers we read. Whether causal weights still matter once embeddings and balancing are in place has been measured only in single ablations.
- **Gradient conflicts in stenotic flow.** Directional conflicts between the residual and boundary terms may contribute to training difficulties in stenotic flow. This is a hypothesis: we found no measurement of alignment scores in a cardiovascular problem.

## 12. Check yourself

1.  The losses $\tfrac12\|\mathbf u - \mathbf u^*\|^2$ and $\tfrac12\|A(\mathbf u - \mathbf u^*)\|^2$ have the same minimiser. Why does gradient descent need many more iterations on the second, and why does it get worse as the mesh is refined?
2.  A PINN reconstructs a myocardial scar with a border that is smoother than the ground truth. What causes this, and what did the authors add to which network?
3.  Why does a PINN trained on all of $t\in[0,1]$ at once fail on the Allen–Cahn equation, and how large was the change with causal training?
4.  The bolus toy is split into four time windows, $\varepsilon = 10$, window losses $(0.50, 0.40, 0.30, 0.20)$. What are the weights, and what is $w_2$ once the first window’s loss has fallen to 0.005?
5.  A contrast bolus of width $\sigma_{b,0} = 0.2$ moves at $U = 30$ with diffusivity $D = 0.01$ along a periodic segment of length $2\pi$ for $t\in[0,1]$. What are the Péclet number, the bolus width, and the peak height at $t = 1$, and why is this harder for a PINN than the same bolus at $U = 1$?
6.  In the quasi-static cardiac test with noise LD = 0.05, what relative error on the active stress did fixed weights, gradient-norm balancing with $\alpha = 0.5$, and residual-based attention give, and what does this say about adaptive weighting?
7.  Why do Rathore et al. recommend Adam followed by L-BFGS over either alone, and what did it give on convection?
8.  In $L_{\text{PLS}} = \tfrac12\|P(A\mathbf u - \mathbf f)\|^2$, what does the choice $P = A^{-1}$ give, and what conditioning does a multigrid $P$ give for Poisson?
9.  What density does RAD sample collocation points from, which special case is uniform resampling, and which $k_R$ and $c_R$ did the authors recommend?
10. A preconditioned physics-informed operator loss is reported as four to twenty-five times more accurate than PINO and physics-informed DeepONet. Over which equations is the range taken, and what is the ratio to PINO on Allen–Cahn in the results table?
11. The SOAP study reports that natural gradient descent underperforms SOAP on two-dimensional Poisson. What happens to natural gradient descent when the same networks run in float64?
12. According to Hu et al., when does an XPINN generalise worse than a single PINN?

Answers

1.  The first has the identity as Hessian, the second $A^\top A$, whose condition number grows like $h^{-4}$. Gradient descent needs about $\kappa\log(1/\varepsilon_{\text{tol}})$ iterations. On the one-dimensional Laplacian, halving $h$ multiplies $\kappa(A^\top A)$ by about 16 ($1.7\times10^5$ at $h = 1/32$, $2.8\times10^6$ at $1/64$).
2.  Spectral bias: networks learn low-frequency components faster, and a scar border is a high-frequency feature. The authors added Fourier feature embeddings to the parameter (active-stress) network only, since the displacement field is smooth, with a small scale $\sigma_F$ between 1 and 3.
3.  The network is biased towards minimising residuals at later times before the initial condition has propagated, so it converges to a wrong solution. Causal weights keep later times near zero weight until earlier residuals are small. With the same plain MLP, the relative $L^2$ error fell from $4.98\times10^{-1}$ to $1.43\times10^{-3}$, about 350 times.
4.  $w = (1, e^{-5}, e^{-9}, e^{-12}) \approx (1,\ 6.74\times10^{-3},\ 1.23\times10^{-4},\ 6.14\times10^{-6})$. Then $w_2 = e^{-0.05} \approx 0.951$.
5.  $\mathrm{Pe} = 30\cdot2\pi/0.01 \approx 1.9\times10^4$. $\sigma_b(1) = \sqrt{0.04 + 0.02} = 0.245$ and the peak falls to $0.2/0.245 = 0.816$. At $U = 30$ the bolus sweeps the segment 4.77 times, so the solution carries temporal frequencies 30 times higher, up to about 455 for the $k\approx15$ modes of its flanks, and the residual weights the transport term by $U$ (its square by $U^2$). The $D = 0$ limit is the convection benchmark, on which a plain PINN reached 89.7% error at $\beta = 30$.
6.  7.18%, 29.0%, and 4.59%, each averaged over ten seeds. Adaptive weighting is not automatically better: aggressive gradient balancing quadrupled the error, while RBA on the PDE loss gave the best estimate. It is one homogeneous test.
7.  Adam first avoids saddle points that attract L-BFGS. L-BFGS afterwards reduces the condition number and converges fast locally. On convection ($\beta = 40$) the relative error was $4.19\times10^{-3}$ against $5.96\times10^{-2}$ for Adam alone, 14.2 times smaller.
8.  $P = A^{-1}$ recovers the perfectly conditioned supervised loss. A multigrid preconditioner gives mesh-independent conditioning, $O(1)$ instead of $O(h^{-4})$, for elliptic problems, and $O(h^{-2})$ for the Stokes saddle-point problem.
9.  $p(\mathbf x) \propto r^{k_R}(\mathbf x)/\mathbb E[r^{k_R}(\mathbf x)] + c_R$, with $r$ the PDE residual. $k_R = 0$ or $c_R\to\infty$ gives uniform random resampling. The authors recommend $k_R = 1$, $c_R = 1$ for RAD (and $k_R = 2$, $c_R = 0$ for RAR-D).
10. Poisson, Allen–Cahn, and stationary Stokes together, against two baselines. On Allen–Cahn PINO reaches 5.3% against 3.2%, about 1.7 times, below the stated lower bound. Physics-informed DeepONet reaches 90.0% there, about 28 times, and on Stokes pressure 36.7% against 0.85%, about 43 times, above the stated upper bound.
11. On the $[2, 256, 1]$ network it goes from $1.56\times10^{-1}$ in float32 to $6.10\times10^{-7}$ in float64, level with SOAP’s $6.08\times10^{-7}$ in float64 on the same network (SOAP reaches $3.06\times10^{-6}$ in float32). The comparison depends on precision as much as on the optimiser.
12. Decomposition lowers the complexity each sub-network must learn but leaves fewer training points per subdomain. When the solution is simple or data are few, the second effect wins and the XPINN overfits.

## References

- Anagnostopoulos et al. 2023. Residual-based attention in physics-informed neural networks. https://arxiv.org/abs/2307.00379
- Arques et al. 2026. Physics Informed Neural Network model for the dynamical study of Abdominal Aortic Aneurysm. https://arxiv.org/abs/2609.15104
- Chen et al. 2017. GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks. https://arxiv.org/abs/1711.02257
- Dangel et al. 2024. Kronecker-Factored Approximate Curvature for Physics-Informed Neural Networks. https://arxiv.org/abs/2405.15603
- Guzmán-Cordero et al. 2025. Improving Energy Natural Gradient Descent through Woodbury, Momentum, and Randomization. https://arxiv.org/abs/2505.12149
- Hu et al. 2021b. When Do Extended Physics-Informed Neural Networks (XPINNs) Improve Generalization?. https://arxiv.org/abs/2109.09444
- Hu et al. 2023a. Tackling the Curse of Dimensionality with Physics-Informed Neural Networks. https://arxiv.org/abs/2307.12306
- Hu et al. 2023b. Hutchinson Trace Estimation for High-Dimensional and High-Order Physics-Informed Neural Networks. https://arxiv.org/abs/2312.14499
- Hwang and Lim 2024. Dual Cone Gradient Descent for Training Physics-Informed Neural Networks. https://arxiv.org/abs/2409.18426
- Höfler et al. 2025. Physics-informed neural network estimation of active material properties in time-dependent cardiac biomechanical models. https://arxiv.org/abs/2505.03382
- Krishnapriyan et al. 2021. Characterizing possible failure modes in physics-informed neural networks. https://arxiv.org/abs/2109.01050
- Liu et al. 2024a. ConFIG: Towards Conflict-free Training of Physics Informed Neural Networks. https://arxiv.org/abs/2408.11104
- McClenny and Braga-Neto 2020. Self-Adaptive Physics-Informed Neural Networks using a Soft Attention Mechanism. https://arxiv.org/abs/2009.04544
- Moseley et al. 2021. Finite Basis Physics-Informed Neural Networks (FBPINNs): a scalable domain decomposition approach for solving differential equations. https://arxiv.org/abs/2107.07871
- Müller and Zeinhofer 2023. Achieving High Accuracy with PINNs via Energy Natural Gradient Descent. https://proceedings.mlr.press/v202/muller23b/muller23b.pdf
- Quantification of morpho-hemodynamic changes in unruptured i. Quantification of morpho-hemodynamic changes in unruptured intracranial aneurysms with irregular pulsation during the cardiac cycle using 4D-CTA. https://pmc.ncbi.nlm.nih.gov/articles/PMC11300258/
- Rahaman et al. 2018. On the Spectral Bias of Neural Networks. https://arxiv.org/abs/1806.08734
- Raissi et al. 2020. Hidden fluid mechanics: Learning velocity and pressure fields from flow visualizations. https://pmc.ncbi.nlm.nih.gov/articles/PMC7219083/
- Rathore et al. 2024. Challenges in Training PINNs: A Loss Landscape Perspective. https://arxiv.org/abs/2402.01868
- Sitzmann et al. 2020. Implicit Neural Representations with Periodic Activation Functions. https://arxiv.org/abs/2006.09661
- Tancik et al. 2020. Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains. https://arxiv.org/abs/2006.10739
- Tsepas et al. 2026. Physics-Informed Implicit Neural Representations for Improved Myocardial Perfusion MRI Quantification. https://arxiv.org/abs/2608.11282
- Vyas et al. 2024. SOAP: Improving and Stabilizing Shampoo using Adam. https://arxiv.org/abs/2409.11321
- Wang et al. 2020a. Understanding and mitigating gradient pathologies in physics-informed neural networks. https://arxiv.org/abs/2001.04536
- Wang et al. 2020b. When and why PINNs fail to train: A neural tangent kernel perspective. https://arxiv.org/abs/2007.14527
- Wang et al. 2020c. On the eigenvector bias of Fourier feature networks: From regression to solving multi-scale PDEs with physics-informed neural networks. https://arxiv.org/abs/2012.10047
- Wang et al. 2022a. Respecting causality is all you need for training physics-informed neural networks. https://arxiv.org/abs/2203.07404
- Wang et al. 2023. An Expert's Guide to Training Physics-informed Neural Networks. https://arxiv.org/abs/2308.08468
- Wang et al. 2025a. Gradient Alignment in Physics-informed Neural Networks: A Second-Order Optimization Perspective. https://arxiv.org/abs/2502.00604
- Wen et al. 2026. Preconditioned Physics-Informed Neural Operator Training. https://arxiv.org/abs/2609.36216
- Wu et al. 2022. A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks. https://arxiv.org/abs/2207.10289
- Yu et al. 2020. Gradient Surgery for Multi-Task Learning. https://arxiv.org/abs/2001.06782
