# Three-dimensional tissue mechanics, electrophysiology, and electromechanics

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm6-tissue-and-electrophysiology/ · Version 0.7 (2026-12-14) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Brown et al. 2025, Section 3 Myocardial mesostructure], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. This lecture builds on cm1.*

## Introduction

Each heartbeat starts as an electrical wave that crosses the muscle of the ventricles. Every cell it reaches releases calcium and contracts, each pulling along its own fibre, and together they squeeze the blood out. A model of this process has to say how the muscle resists deformation, how it is activated, and how activation becomes force. Each part can be simplified, and this lecture asks what a simplification assumes and what it costs.

The running example is a block of the wall of the left ventricle, about 1 cm thick, followed through the filling of the heart and the start of its contraction. Three numbers give the scale of the problem.

| Quantity                    | Value                                                                                                                                                                                                 | Remark                                           |
|-----------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------|
| Fibre direction             | +60° inside to −60° outside [Brown et al. 2025, Section 3 Myocardial mesostructure]                                                                                                                   | Nominal, left ventricular free wall              |
| Membrane potential          | from about −80 mV to about 20 mV [Sali 2016, thesis, Section 1.1 Functioning of the heart]                                                                                                            | At rest and after the upstroke                   |
| Wave speed along the fibres | 0.57 [Ten Tusscher and Tomek model comparison 2025, Action potential, APD, and CV restitution] and 0.60 m/s [Ten Tusscher and Tomek model comparison 2025, Action potential, APD, and CV restitution] | Computed with two human cell models in one cable |

**Overview.** §1 describes the fibres and the law for the resting muscle, and computes the stress in one stretch. §2 adds contraction in two ways that agree in one test and disagree in another. §3 treats a cell as an excitable system, and §4 connects such cells into a sheet that carries a wave. §5 derives the monodomain and eikonal models from the bidomain model, with the condition for each step. §6 couples the parts in one organ. §7 traces the origin of the mechanical parameters, and §8 collects the costs.

**Related lectures.** The deformation gradient, stretch, and the neo-Hookean law are in cm1. The numerical solution of the equations of activation is the subject of cm8, the estimation of parameters of cm9, and the verification of codes of cm10. The phases of a heartbeat and the pressure–volume loop are introduced in cm2. The circulation that the heart pumps into, and slow changes of the tissue, are in cm7.

## Background

The ideas below are standard background, stated here without a source read for this lecture.

**Stretch and energy.** The deformation gradient $\mathbf F$ maps a small line element of the unloaded tissue to the loaded one, and the *stretch* $\lambda$ in a direction is the new length divided by the old (cm1). The tensor $\mathbf C = \mathbf F^\top\mathbf F$ holds the squared stretches: for a unit vector $\mathbf f_0$ in the unloaded tissue, $\mathbf f_0\cdot\mathbf C\mathbf f_0$ is the square of the stretch along $\mathbf f_0$. An elastic tissue is described by its strain energy $W$ per unit of unloaded volume. For muscle that keeps its volume, the Cauchy stress, force per deformed area, is $$
\boldsymbol\sigma = \frac{\partial W}{\partial\mathbf F}\,\mathbf F^\top - p_w\,\mathbf I ,
$$ where the pressure-like multiplier $p_w$ enforces the constraint (cm1). In a deformation without shear, the stress along a stretch $\lambda_i$ is $\sigma_i = \lambda_i\,\partial W/\partial\lambda_i - p_w$. The value of $p_w$ follows from a direction in which the stress is known, such as a free side. A heart in the body is never unloaded, so a fit to images has to choose an observed shape that counts as $\lambda = 1$.

**Directions in tensors.** The matrix $\mathbf f\otimes\mathbf f$ has the entries $f_if_j$. It turns a vector $\mathbf n$ into $\mathbf f\,(\mathbf f\cdot\mathbf n)$, so a stress $T_a\,\mathbf f\otimes\mathbf f$ pulls only along $\mathbf f$. A conductivity tensor $\mathbf K = K_\text{along}\,\mathbf f\otimes\mathbf f + K_\text{across}\,(\mathbf I-\mathbf f\otimes\mathbf f)$ turns a gradient of the potential into a current, and $\mathbf n\cdot\mathbf K\mathbf n$ is the conductivity in the direction of a unit vector $\mathbf n$.

**Membrane potential.** A cell membrane separates two salt solutions and acts as a capacitor. The transmembrane potential $V$ is the potential inside minus the potential outside. Charge that crosses the membrane through ion channels changes $V$ at the rate $\mathrm dV/\mathrm dt = -I_\text{ion}/C_m$, where $I_\text{ion}$ is the ionic current per membrane area, positive outwards, and $C_m$ the capacitance per membrane area. For a capacitance of 1 µF/cm², an inward current of 100 µA/cm² raises $V$ by 100 mV in 1 ms.

**Diffusion.** A quantity $v$ that flows from high to low values obeys $\partial v/\partial t = D\,\partial^2 v/\partial x^2$, with $D$ the diffusion coefficient in mm²/ms. In a time $t$ it spreads over a distance of order $\sqrt{Dt}$, with $D = 0.1$ mm²/ms about 0.3 mm in 1 ms and 3 mm in 100 ms. Diffusion alone therefore cannot carry a signal across the heart in time. The membrane must regenerate it on the way.

## 1. Fibres and the passive law

**In short.** The heart wall is made of muscle fibres that turn gradually from the inside to the outside, like the layers of plywood. The resting muscle is soft across the fibres and along them at small stretch, and stiffens quickly when the fibres are pulled. A model adds an energy for the fibres to the energy of a soft matrix. One pulling test cannot fix all its numbers. Two published sets, one from cut pig tissue and one from images of a living human heart, give stresses that differ by a factor of about 18 at a stretch of 15%, for reasons that cannot be separated.

### Fibre architecture

Muscle cells in the ventricle are long and lie nearly parallel to their neighbours. The fibre direction sets the direction of contraction and the preferred direction of propagation [Brown et al. 2025, Section 3 Myocardial mesostructure]. The fibre angle is measured from the direction around the heart. It falls from positive values on the inner surface to negative values on the outer one [Brown et al. 2025, Section 3 Myocardial mesostructure], with +60° to −60° as the standard range in the left ventricular free wall [Brown et al. 2025, Section 3 Myocardial mesostructure]. These are nominal values with significant variation between studies, methods, and individuals [Brown et al. 2025, Section 3 Myocardial mesostructure].

The rotation distributes the pull of the fibres. If every fibre carries the same tension, the part that acts around the heart is the average of the squared cosine of the angle over the wall. For a linear change from $+A$ to $-A$ (in radians) it is $$
\text{share around the heart} = \frac12 + \frac{\sin 2A}{4A} ,
$$ which gives 71% around and 29% along the heart for $A = 60°$ (ours). With all fibres around the heart, none of their tension would act along its axis, and the soft matrix alone would have to balance the pressure there. For comparison, a thin closed tube under pressure needs 67% and 33% (ours), but the ventricle is neither thin nor a tube.

**Figure 1.** Fibres turn through the wall and share their tension between two directions. Left: layers of the wall with the fibres of one layer in teal. Middle: fibre angle against depth. Right: the share of an equal fibre tension that acts around the heart (dark) and along it (light), with the share needed in a thin closed tube (dashed). *Try:* lower the angle at the inner surface to 0. All the tension then acts around the heart and none along its axis. The rotation is linear and the sheet structure is left out.

### The strain energy of the wall

Compared with the neo-Hookean law of cm1, heart muscle needs an energy that rises faster than the square of the strain, and a separate term for the fibres. The widely used law of Holzapfel and Ogden applies the same exponential building block to four measures of deformation: $$
\begin{aligned}
W ={}& \frac{a}{2b}\big(e^{\,b(I_1-3)}-1\big) && \text{matrix} \\
&+ \frac{a_f}{2b_f}\big(e^{\,b_f(I_{4f}-1)^2}-1\big) && \text{fibres} \\
&+ \frac{a_s}{2b_s}\big(e^{\,b_s(I_{4s}-1)^2}-1\big) && \text{sheets} \\
&+ \frac{a_{fs}}{2b_{fs}}\big(e^{\,b_{fs}I_{8fs}^2}-1\big) && \text{shear between fibres and sheets.}
\end{aligned}
$$

- $I_1 = \operatorname{tr}\mathbf C$ is the measure of cm1. For small $b(I_1-3)$ the matrix term becomes $\tfrac a2(I_1-3)$, the neo-Hookean law with shear modulus $a$.
- $I_{4f} = \mathbf f_0\cdot\mathbf C\mathbf f_0 = \lambda_f^2$ is the squared fibre stretch, with $\mathbf f_0$ the unloaded fibre direction. $I_{4s}$ is the same for the direction $\mathbf s_0$ within the thin sheets into which the fibres are grouped.
- $I_{8fs} = \mathbf f_0\cdot\mathbf C\mathbf s_0$ measures shear between fibres and sheets.

$a$ and $b$ describe the matrix, $a_f$ and $b_f$ the fibres [Gao et al. 2015, Section 2.1 Constitutive law for passive myocardium], and the remaining four the sheets and the shear [Gao et al. 2015, Section 2.1 Constitutive law for passive myocardium]. The constants $a, a_f, a_s, a_{fs}$ are in kPa and the exponents have no unit. A fibre is taken to carry load in tension only, so its term counts only for $I_{4f}>1$, and the sheet term only for $I_{4s}>1$ [Brown et al. 2025, Section 4 Constitutive modeling].

Without the last two terms the material is transversely isotropic, the same in every direction across the fibre. The modern consensus is for three distinct directions [Brown et al. 2025, Section 4 Constitutive modeling], called orthotropy. The simpler law is not suitable for the passive response in simple shear tests [Gao et al. 2015, Section 1 Introduction].

### Worked example: a 15% stretch

Stretch a strip of muscle along its fibres by 15%, $\lambda_f = 1.15$, with its sides free. Constant volume makes both transverse stretches $1/\sqrt{1.15} = 0.933$. Then $I_1 = 1.15^2 + 2/1.15 = 3.0616$, $I_{4f}-1 = 0.3225$, $I_{4s} = 1/1.15 = 0.87$, and $I_{8fs}=0$. The sheets are shortened and the shear is zero, so the last two terms vanish. The free sides set the stress across the fibre to zero, which fixes $p_w$. Subtracting it from the stress along the fibre leaves $$
\begin{aligned}
\sigma_{ff} ={}& a\,e^{\,b(I_1-3)}\,\big(\lambda_f^2-1/\lambda_f\big) && \text{matrix} \\
&+ 2a_f\,\lambda_f^2\,(\lambda_f^2-1)\,e^{\,b_f(\lambda_f^2-1)^2} && \text{fibres.}
\end{aligned}
$$

|                         | Pig tissue                                              | Human heart                                                            |
|-------------------------|---------------------------------------------------------|------------------------------------------------------------------------|
| Source of the constants | Shear tests on cut cubes [Balaban et al. 2016, Table 4] | Images of one volunteer [Gao et al. 2015, Section 3.1 Synthetic model] |
| $a$, $b$        | 0.059 kPa, 8.023                                        | 0.1348 kPa, 3.243                                                      |
| $a_f$, $b_f$        | 18.472 kPa, 16.026                                      | 3.1762 kPa, 4.7435                                                     |
| Stress of the matrix    | 0.044 kPa                                               | 0.075 kPa                                                              |
| Stress of the fibres    | 83.4 kPa                                                | 4.44 kPa                                                               |
| $\sigma_{ff}$                 | 83.5 kPa                                                | 4.51 kPa                                                               |

Uniaxial stretch of 1.15. Stresses are ours. The pig constants are the first published fit, as listed in a later paper.

The two sets differ by a factor of 18.5. The factor depends strongly on the stretch: it is 6 at 1.05, 9 at 1.10, and 51 at 1.20 (ours). It does not measure a difference between pigs and people, because several causes are mixed.

- **Kind of test.** The pig constants come from cubes in shear, so a pull along the fibre is an extrapolation. Four further fits to the same series of shear tests [Balaban et al. 2016, Section 3.3 Parameter estimation with experimental stress data, ‘3.3.3 Objective function…] give 75, 109, 127, and 1,229 kPa at this stretch (ours), the last one for another data set of the series.
- **Origin of the human constants.** A pig set [Gao et al. 2015, Section 4 Discussion] was the starting point, with which the simulated cavity held 90.57 mL [Gao et al. 2015, Section 3.1 Synthetic model] at the end of filling, against 143 mL measured [Gao et al. 2015, Section 3.1 Synthetic model]. Five numbers were then estimated [Gao et al. 2015, Section 4 Discussion] from the volume and the strains of one heart: two factors that rescale all constants, $a_f$ and $b_f$ themselves, and a last factor for $a$ and $a_{fs}$.
- **Pressure and unloaded shape.** The filling pressure of 8 mmHg was assumed [Gao et al. 2015, Section 2.3 Study 2: Application to in vivo modelling], and the shape early in filling counts as unloaded [Gao et al. 2015, Section 3.2 In vivo estimation]. With 16 mmHg the factor is 9 (ours).
- **Cut or living tissue.** The gap also appears within one species. At a shear of 0.5, cut human tissue gave 6 to 7 kPa, and laws fitted to living hearts 1.2 to 1.8 kPa [Passive properties of five healthy human hearts, in vivo estimation, Compare with the state-of-the-art]. The second range is computed, not measured. It comes from two hearts at an assumed pressure of 10 mmHg [Passive properties of five healthy human hearts, in vivo estimation, Compare with the state-of-the-art], one of them from the study used here [Passive properties of five healthy human hearts, in vivo estimation, Compare with the state-of-the-art]. The authors suggest that the state of the excised tissue might explain the difference [Passive properties of five healthy human hearts, in vivo estimation, Compare with the state-of-the-art].

### Identifiability from one test

In the worked stretch, four of the eight constants ($a_s, b_s, a_{fs}, b_{fs}$) do not enter at all. The matrix carries 0.05% of the stress with the pig constants and 1.7% with the human ones, so $a$ and $b$ are hidden in the noise. The last two trade against each other. Replace $b_f = 4.7$ by 8 and lower $a_f$ from 3.18 to 2.26 kPa, and the stress at $\lambda_f = 1.15$ is unchanged. Up to that stretch the two curves never differ by more than 0.36 kPa. This is 8% of the stress at the end of the test and 16% at the stretch of 1.11 where it occurs, so only a more accurate test separates the pairs. At $\lambda_f = 1.25$, outside the test, they give 25 and 50 kPa (ours). The pair is therefore poorly identifiable from this test, which matters as soon as the model is used beyond it.

The same happens in a whole heart. The study behind the human constants concluded that the eight parameters are unlikely to be estimated unambiguously [Gao et al. 2015, Section 2.3.1 Sensitivity analysis]. At a fixed pressure, different starting points gave different constants but reasonable agreement in the stress–strain curves of the fibres [Gao et al. 2015, Section 3.2 In vivo estimation]. The pressure, however, was assumed. When the authors repeated the fit with 8, 10, 12, 14, and 16 mmHg, they reached the same cavity volume [Gao et al. 2015, Section 3.2 In vivo estimation] each time. The exponent $b_f$ came out as 4.7 [Gao et al. 2015, Section 3.2 In vivo estimation], 5.5 [Gao et al. 2015, Section 3.2 In vivo estimation], 2.6 [Gao et al. 2015, Section 3.2 In vivo estimation], 3.4 [Gao et al. 2015, Section 3.2 In vivo estimation], and 8.8 [Gao et al. 2015, Section 3.2 In vivo estimation], and $a_f$ between 3.2 and 6.9 kPa, both without a trend. The stress at $\lambda_f = 1.15$ rose steadily, from 4.5 over 5.8, 7.3, and 8.5 to 9.1 kPa (ours). At other stretches the order can differ: at 1.10 the fit for 16 mmHg gives 3.2 kPa, less than the 4.1 kPa of the fit for 14 mmHg (ours). Multiplying the energy and the pressure by the same factor leaves the deformation unchanged, so images without a pressure cannot fix the scale of the law. How such estimates are made and judged is the subject of cm9.

**Figure 2.** One law, very different stresses, and two parameter pairs that a single test hardly separates. Left: stress against fibre stretch on a logarithmic scale for the pig (ochre) and human (teal) constants, with the matrix part dashed. Right: the human constants (teal) and a second pair matched at a stretch of 1.15 (magenta), with the range of the test shaded. *Try:* move the alternative exponent to 12 and compare the curves inside and outside the shaded range. Sides free, constant volume, no viscosity, no active force.

#### Conventions and neglected effects (research level)

**Sign of the fibre angle.** One paper describes the rotation as about 60° on the outer surface to nearly −60° on the inner one [Africa et al. 2022, Cardiac fibers: physiology and modeling], the reverse of the order above. The reversed sign may be another convention for the angle or a slip. A published angle is usable only together with the direction in which it is measured. A benchmark for mechanics codes uses −90° to 90°, steeper than measured [Land et al. 2015, Problem 3: inflation and active contraction of a ventricle], to make errors visible.

**Digits lost in copying.** One table gives the exponent $b$ of an earlier parameter set as 0.810 [Balaban et al. 2016, Table 4]. Another paper, using what appears to be the same set, prints 10.81 [Gao et al. 2015, Section 3.1 Synthetic model]. In the worked stretch the two values change the matrix stress by a factor of 1.85 (ours). The smaller value is very probably a misprint. A third paper also lists 10.81 [Passive properties of five healthy human hearts, in vivo estimation, Define the range of the parameters], and the next row of the second table, 3.243 [Gao et al. 2015, Section 3.1 Synthetic model], is 0.3 times 10.81, as the scaling factor of 0.3 [Gao et al. 2015, Section 3.2 In vivo estimation] demands.

**The printed energy.** The original paper left out the −1 of the matrix term. It does not matter, because only the derivative of the energy has a physical meaning [Brown et al. 2025, Section 4 Constitutive modeling].

**Volume changes.** Constant volume is an approximation. Reported average reductions of the wall volume in systole range from below 2% [Brown et al. 2025, Section 4.2 Compressibility] to 21%. In sheep 15% [Brown et al. 2025, Section 4.2 Compressibility] was found. In healthy people the volume fell to 87% or 79% of its diastolic value, depending on the imaging method [Brown et al. 2025, Section 4.2 Compressibility], which is a reduction of 13% or 21%. In simulations an incompressible wall needed a much higher active stress to match the measured pressure–volume loop [Brown et al. 2025, Section 4.2 Compressibility]. How compressible the wall is remains incompletely understood [Brown et al. 2025, Section 4.2 Compressibility].

**Viscosity and residual stress.** The law has no memory, and the importance of viscous effects during a beat is debated [Brown et al. 2025, Section 4.1 Viscosity]. It also takes the unloaded shape as free of stress.

## 2. Active contraction

**In short.** A contracting fibre can be described as an extra pull added to the resting muscle, or as a fibre whose natural length has become shorter. Both can be tuned to give the same force when a strip is pulled along its fibres. When it is sheared so that the fibres tilt, they disagree: in the example here by 13% for the force across the fibres and by 41% for the force along them. A pulling test alone cannot tell which is right.

### Two descriptions

Activated muscle develops force at constant length and shortens if nothing holds it. A model needs to add this to the passive law, and there are two common ways.

**Active stress.** The total stress is the passive stress plus an active one [Giantesio et al. 2017, 2. Hyperelastic activation]. With a tension $T_a$ along the deformed fibre direction $\mathbf f$, $$
\boldsymbol\sigma = \boldsymbol\sigma_\text{passive}(\mathbf F) + T_a\,\mathbf f\otimes\mathbf f .
$$

**Active strain.** The deformation is split into two steps, $\mathbf F = \mathbf F_e\mathbf F_a$ [Giantesio et al. 2017, 2. Hyperelastic activation]. First the fibres change their natural length by $\mathbf F_a$, which stores no energy [Ambrosi and Pezzuto 2011, Introduction]. Then the elastic part $\mathbf F_e$ fits the shortened material into its actual shape, and only this part is stretched: $$
\boldsymbol\sigma = \boldsymbol\sigma_\text{passive}(\mathbf F_e), \qquad
\mathbf F_a = (1-\zeta)\,\mathbf f_0\otimes\mathbf f_0 + \frac{1}{\sqrt{1-\zeta}}\big(\mathbf I - \mathbf f_0\otimes\mathbf f_0\big) .
$$ The number $\zeta$ is the *active shortening*, 0 at rest and 0.3 if the natural length of the fibre has fallen by 30%. The second factor keeps the volume constant. At $\zeta = 0.3$ and a fibre held at its original length, the elastic stretch is $1/0.7 = 1.43$.

### Comparison in stretch and in shear

The two can be matched. Take any $\zeta$, compute the stress in a strip stretched along its fibres, subtract the passive stress, and call the difference the active tension. By construction both descriptions now agree in every uniaxial stretch. A study of this construction then sheared the material by an amount $\kappa$: of two planes perpendicular to the fibres and 1 apart, one slides by $\kappa$ over the other, so the fibres tilt and stretch by $\sqrt{1+\kappa^2}$. Its passive law is simpler than that of §1, $$
W = c_1(I_1-3) + c_2(I_2-3) + c_3\big(\sqrt{I_{4f}}-1\big)^2 ,
$$ with $c_1 = 4$, $c_2 = 20$, and $c_3 = 40$ kPa [Giantesio et al. 2017, 4. A quantitative example], where $I_2 = \tfrac12\big(I_1^2 - \operatorname{tr}\mathbf C^2\big)$ is a second measure of the deformation of the matrix. The shear stress has two components, both per unloaded area. $P_{nf}$ is the force across the fibres on the planes perpendicular to them, the force that slides these planes. $P_{fn}$ is the force along the original fibre direction on the planes parallel to the fibres. It contains the multiplier $p_w$ and therefore needs a further condition. The source leaves the third direction free of stress [Giantesio et al. 2017, 4. A quantitative example]. We recomputed both from the energy, with the formulas given at research depth below.

| Component at $\kappa = 0.3$                    | Passive  | Active stress, $\zeta = 0.3$ | Active strain, $\zeta = 0.3$ | Difference |
|------------------------------------------|----------|-------------------------|-------------------------|------------|
| $P_{nf}$, slides the planes              | 15.4 kPa | 43.7 kPa                | 38.2 kPa                | 13%        |
| $P_{fn}$, third direction free of stress | 15.5 kPa | 15.5 kPa                | 9.1 kPa                 | 41%        |

Shear stress per unloaded area in the two descriptions (ours).

With an active stress the fibre tension does not change $P_{fn}$ under this condition. With an active strain the shortening also thickens the natural shape of the matrix, which lowers $P_{fn}$ over the range of Figure 3.

The authors conclude that the two produce different results in shear even if they both fit uniaxial data [Giantesio et al. 2017, Abstract], and that uniaxial experiments are not enough to decide between them [Giantesio et al. 2017, Abstract]. They find the same disagreement for skeletal muscle [Giantesio et al. 2017, 5. A more complex energy related to skeletal muscle tissue]. The size of the effect in a beating ventricle does not follow from this example.

**Figure 3.** Two descriptions of contraction, matched in a pull and different in a shear. Left: total force per unloaded area in a uniaxial stretch, where the two curves coincide. Right: the two components of the shear stress when the fibres are tilted, $P_{nf}$ (upper pair) and $P_{fn}$ (lower pair, with the third direction free of stress). Dotted: the passive tissue, which is nearly the same for both components and coincides with $P_{fn}$ of the active stress. All stresses are forces per unloaded area. *Try:* set the active shortening to 0. The curves meet. Raise it again, and the two descriptions separate only in the right panel. One passive law, constants chosen by the source as an example and not fitted to a heart.

### Trade-offs between the two descriptions

|                                                                                                                                         | Active stress                                                                                                                                                                                       | Active strain                                                                                               |
|-----------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------|
| Variable to supply                                                                                                                      | Tension $T_a$                                                                                                                                                                                    | Shortening $\zeta$                                                                                         |
| Link to experiments                                                                                                                     | Direct: muscle strips give a tension                                                                                                                                                                | Indirect: the tension follows from the passive law                                                          |
| Mathematical stability, without which an equilibrium may not exist [Ambrosi and Pezzuto 2011, Section 4.1 Examples from the literature] | Can be lost even if the passive law is stable [Giantesio et al. 2017, 2. Hyperelastic activation]. It is kept if the fibre force per unloaded area, $T_a/\lambda_f$, does not fall with the stretch (ours) | Inherited from the passive law [Giantesio et al. 2017, 2. Hyperelastic activation], for a constant $\zeta$ |
| Flexibility                                                                                                                             | Any dependence on stretch and time                                                                                                                                                                  | None left once the passive law is fixed [Ambrosi and Pezzuto 2011, Final remarks], for a constant $\zeta$  |

The two descriptions compared, from the two studies cited in this section.

The active stress is the choice of the electromechanical models cited in §6. The tension must then depend on the fibre stretch. In single heart cells the active force grows linearly with the stretch up to 1.3 times the original length [Ambrosi and Pezzuto 2011, Section 3 Physiological facts], while the growth in tissue is typically nonlinear [Ambrosi and Pezzuto 2011, Final remarks].

#### Shear stresses and stability of the two descriptions (research level)

**Shear stresses.** With the fibre stretch $\lambda = \sqrt{1+\kappa^2}$ and the matched active tension $P_a(\lambda)$ per unloaded area, the components in the table above are $$
\begin{aligned}
\text{active stress:}\quad & P_{nf} = 2\kappa\,\Big[c_1 + c_2 + c_3\Big(1-\frac1\lambda\Big)\Big] + \frac{\kappa}{\lambda}\,P_a(\lambda), \\
\text{active strain:}\quad & P_{nf} = 2\kappa\,\Big[\frac{c_1}{(1-\zeta)^2} + \frac{c_2}{1-\zeta} + \frac{c_3}{1-\zeta}\Big(\frac{1}{1-\zeta}-\frac1\lambda\Big)\Big], \\[4pt]
\text{active stress:}\quad & P_{fn} = 2\kappa\,\big[c_1 + c_2(1+\kappa^2)\big], \\
\text{active strain:}\quad & P_{fn} = 2\kappa\,\Big[c_1(1-\zeta) + c_2\Big((1-\zeta)^2 + \frac{\kappa^2}{1-\zeta}\Big)\Big] .
\end{aligned}
$$

**Stability.** Stability here means that the equations keep a solution and that disturbances of short wavelength do not grow (standard background, not read for this lecture). If it is lost, no numerical strategy can repair that [Ambrosi and Pezzuto 2011, Section 4.1 Examples from the literature]. One study showed that an active stress along the fibres always keeps it if its scalar tension $S_a$ is an increasing function of $I_{4f}$ [Ambrosi and Pezzuto 2011, Section 4.1 Examples from the literature]. From its definitions we take $S_a$ to be the second Piola–Kirchhoff tension explained below, $S_a = T_a/\lambda_f^2$. This condition is sufficient, not necessary. A disturbance that moves the tissue along $\mathbf a$ and varies along $\mathbf b$, both unit vectors, meets the active stiffness $$
(\mathbf b\cdot\mathbf f_0)^2\,\Big(S_a + \lambda_f\,\frac{\mathrm dS_a}{\mathrm d\lambda_f}\,(\mathbf a\cdot\mathbf f)^2\Big) .
$$ If $S_a$ falls with the stretch, the bracket is smallest for $\mathbf a$ close to the fibre direction $\mathbf f$, where it tends to the derivative of $\lambda_fS_a = T_a/\lambda_f$. The active part is therefore stable if $T_a/\lambda_f$ does not fall with the stretch (ours). A constant $T_a$ does not meet this condition, and stability then rests on the passive law.

#### Stress measures for the tension (research level)

A tension can be given per deformed area, as $T_a$ above, or as a *second Piola–Kirchhoff* tension $S_a$, a measure that refers to the unloaded shape. For constant volume the two are related by $T_a = \lambda_f^2\,S_a$. A benchmark for mechanics codes prescribes a second Piola–Kirchhoff stress of 60 kPa along the fibre [Land et al. 2015, Problem 3: inflation and active contraction of a ventricle]. In a fibre shortened to $\lambda_f = 0.85$ that is a tension of 43 kPa per deformed area, 28% less (ours). The same number used in the other sense gives a stronger heart, and papers do not always say which is meant.

**Tension across the fibres.** Fibres in a small volume are not perfectly parallel. Their dispersion is at least partly responsible for a stress across the mean fibre direction during contraction [Brown et al. 2025, Section 4.3 Fiber Dispersion], which some models add as a second active term.

## 3. The cell as an excitable system

**In short.** A heart cell at rest is like a mousetrap that resets itself. A small push does nothing. A push beyond a threshold triggers the full response, the same each time, and for about a third of a second the cell cannot respond fully to a new push. Two changing quantities are enough to reproduce this. Detailed models use many more, because they also follow calcium, which starts the contraction.

### Threshold, plateau, and recovery

At rest the inside of a heart cell is about 80 mV below the outside. A stimulus that raises $V$ past a threshold opens channels, and $V$ jumps to about 20 mV [Sali 2016, thesis, Section 1.1 Functioning of the heart], stays high for a few hundred milliseconds, and returns. This sequence is the action potential. A system with a stable resting state and a threshold for such an excursion is called *excitable*. While it recovers it is refractory: a second stimulus has no effect or a weaker one.

The simplest description is an excitation wave followed by a refractory region [Herrero Martin et al. 2022, 2.1. Biophysical Models of Cardiac Electrophysiology], and it needs at least two state variables [Herrero Martin et al. 2022, 2.1. Biophysical Models of Cardiac Electrophysiology]. Scale the potential to $v$, with $v=0$ at rest and $v=1$ at the peak, $V = -80\ \text{mV} + 100\ \text{mV}\cdot v$, and let $w$ describe recovery: $$
\frac{\mathrm dv}{\mathrm dt} = k\,v\,(v-v_\text{th})(1-v) - \frac{v\,w}{\tau},
\qquad
\frac{\mathrm dw}{\mathrm dt} = \frac{\varepsilon(v,w)}{\tau}\,\big[-w - k\tau\,v\,(v-v_\text{th}-1)\big] ,
$$ with $\varepsilon = \varepsilon_0 + \mu_1 w/(\mu_2+v)$. The first, fast term is negative for $0<v<v_\text{th}$ and positive for $v_\text{th}<v<1$, so $v$ falls back to 0 or rises to 1. The second brings $v$ down again once $w$ has grown. This is the Aliev–Panfilov model, a description of canine ventricle [Herrero Martin et al. 2022, 2.1. Biophysical Models of Cardiac Electrophysiology], and a published set of constants is $v_\text{th}=0.1$, $k\tau = 8$, $\varepsilon_0 = 0.01$ [Syomin et al. 2021, Electrophysiology and mechano-electrical feedback, ‘The list of the model parameters’], $\mu_1 = 0.2$, $\mu_2 = 0.3$, and $\tau = 12.9$ ms [Syomin et al. 2021, Electrophysiology and mechano-electrical feedback, ‘The list of the model parameters’]. Hence $k = 0.62$ ms⁻¹.

With these constants a start at $v = 0.09$, below the threshold, decays. A start at $v=0.3$ reaches 0.995 and falls below 0.1 again 345 ms after the upstroke (ours). The threshold of 0.1 corresponds to −70 mV.

### Ionic models

The constants above are chosen to reproduce observed signals [Herrero Martin et al. 2022, 2.1. Biophysical Models of Cardiac Electrophysiology] and stand for no single channel. An ionic model replaces the two terms by a sum of measured currents: $$
\frac{\mathrm dV}{\mathrm dt} = -\frac{1}{C_m}\sum_j I_j(V,\mathbf w), \qquad \frac{\mathrm d\mathbf w}{\mathrm dt} = \mathbf g(V,\mathbf w) ,
$$ where $\mathbf w$ now holds the states of the channel gates and the concentrations of calcium, sodium, and potassium. The two-variable model has the same form with one fictitious current and one recovery variable. A widely used model of human ventricular cells was built and tested with human data, including action potentials from over 100 undiseased hearts [O’Hara et al. 2011, ¶12].

The cost of the detail is computing time, since ionic models need a very small time step [Syomin et al. 2021, Introduction]. Leaving it out costs three things. The two-variable model has no calcium to drive the contraction, it cannot represent a drug that blocks one channel, and it has a single rate $k$ for the upstroke, with the consequence computed in the next section.

#### Differences between ionic models (research level)

Two human ventricular models were compared in the same cable with the same conductivities. The computed wave speeds were 0.571 m/s [Ten Tusscher and Tomek model comparison 2025, Action potential, APD, and CV restitution] and 0.5999 m/s [Ten Tusscher and Tomek model comparison 2025, Action potential, APD, and CV restitution] at the smallest time step, a difference of 5% from the cell model alone (ours). Their potential rises to about 33 and 41 mV [Ten Tusscher and Tomek model comparison 2025, Ion currents and action potential morphology], above the nominal 20 mV. A conductivity tuned to match a measured speed belongs to one cell model and should not be copied to another.

**Speed and rhythm.** These speeds hold for one interval between beats. The model built on human data gave 0.45 m/s at one beat per second [O’Hara et al. 2011, ¶42] and 0.70 m/s for a stimulus after rest [O’Hara et al. 2011, ¶42]. Its sodium conductance had been chosen with the speed in mind [O’Hara et al. 2011, ¶42], so the speed is partly an input. The authors report that the first value agrees with experiments in dogs [O’Hara et al. 2011, ¶42] and the second with measurements in living, non-failing human hearts [O’Hara et al. 2011, ¶42]. Those measurements were not read for this lecture.

## 4. Waves in an excitable sheet

**In short.** Excited cells pass current to their resting neighbours and push them over the threshold, so the excitation travels as a wave of constant speed, like a line of falling dominoes. It runs almost three times as fast along the fibres as across them. The jump at the front of the wave is about a millimetre wide or less, and narrowest across the fibres. A computer model has to resolve it. If the grid is too coarse, the computed wave is slow, and most of all across the fibres.

### A front and its speed

Neighbouring cells are connected by gap junctions [Sali 2016, thesis, Section 1.1 Functioning of the heart], channels that let ions pass. Averaged over many cells, they let the potential spread by diffusion. With the cell of §3 at every point, the tissue obeys $$
\frac{\partial v}{\partial t} = \nabla\cdot(\mathbf D\,\nabla v) + k\,v\,(v-v_\text{th})(1-v) - \frac{v\,w}{\tau} ,
$$ where the tensor $\mathbf D$ holds one diffusion coefficient along the fibres and a smaller one across. At the front of the wave the tissue is still rested, $w=0$. Diffusion carries the potential from the excited side into the resting side, and once it has passed the threshold there, the reaction lifts it to 1. The only time scale is $1/k$ and the only length $\sqrt{D/k}$, so the speed must be a multiple of their ratio $\sqrt{kD}$. Inserting a profile that moves without changing shape, $v(x-\vartheta t)$, gives an exact travelling wave, $v = 1/\big(1+e^{(x-\vartheta t)\sqrt{k/2D}}\big)$ (standard background, not read for this lecture). We checked that it solves the equation, which fm4 also uses. Its speed, and its width from 10% to 90% of the step, are $$
\vartheta = \sqrt{\frac{kD}{2}}\,(1-2v_\text{th}), \qquad
\ell = 2\ln 9\,\sqrt{\frac{2D}{k}} \approx 4.4\,\sqrt{\frac{2D}{k}} .
$$ Both grow with the square root of $D$, so a slower direction has a narrower front. The speed grows with the rate $k$ and the width shrinks with it. At a threshold of one half the pull down to 0 and the push up to 1 balance, and the front stands still.

### Speed against width of the front

Take the diffusion coefficient that follows from the conductivities of a benchmark, $D = 0.095$ mm²/ms along the fibres (§5), and ask for a speed of 0.6 m/s, which is 0.6 mm/ms.

| Setting                             | $D$ (mm²/ms) | $k$ (1/ms) | Speed    | Width   | Upstroke at one point |
|-------------------------------------|-------------------|-----------------|----------|---------|-----------------------|
| A. Constants of §3                  | 0.095             | 0.62            | 0.14 m/s | 2.4 mm  | 17.7 ms               |
| B. $D$ raised to fit the speed | 1.81              | 0.62            | 0.60 m/s | 10.6 mm | 17.7 ms               |
| C. $k$ raised to fit the speed | 0.095             | 11.8            | 0.60 m/s | 0.56 mm | 0.9 ms                |

Front of the two-variable model (ours). The upstroke is the width divided by the speed.

With the constants of §3 the wave is four times too slow. Setting B tunes the conductivity to the speed. It needs 19 times the diffusion coefficient and makes the front as wide as the heart wall is thick. Setting C keeps the conductivities and raises the rate 19 times, which is wrong for the rest of the action potential. A front in heart tissue is on the order of millimetres [Sali 2016, thesis, Section 4.1 The need for coupling] according to one thesis, so C is the closer of the two. Ionic models avoid the choice, because a separate, fast current of sodium ions makes the upstroke. The two-variable model with a tuned $D$ gives correct arrival times for a plane wave, but not where the width of the front matters, as near a small stimulus or in a strongly curved front.

### Grid spacing and wave speed

A numerical solution samples the front at points a distance $\Delta x$ apart, and the ratio $\Delta x/\ell$ decides how well. Across the fibres $D$ is 7.6 times smaller (§5), so in setting C the front is only 0.20 mm wide in that direction and moves at 0.22 m/s. The table gives computed speeds for the standard second-order difference formula and sufficiently small time steps. The last column is a three-dimensional simulation of a published test case, a block of 20×7×3 mm [Niederer et al. 2011, Table 3] with its fibres along the longest side, excited in one corner [Niederer et al. 2011, (c). Boundary conditions and initial values]. It is the time at which the opposite corner is reached.

| $\Delta x$ | Speed along the fibres | Speed across the fibres | Last activation of the block |
|----------|------------------------|-------------------------|------------------------------|
| 0.1 mm   | 99%                    | 93%                     | 42.2 ms                      |
| 0.2 mm   | 96%                    | 81%                     | 44.2 ms                      |
| 0.5 mm   | 84%                    | 40%                     | 75.2 ms                      |

Setting C on different grids (ours). Speeds as a share of the exact speed. The last activation converges to about 41.6 ms.

At 0.5 mm the last activation comes 80% too late, although the speed along the fibres is only 16% low. Most of the delay arises across the fibres, and from about 0.63 mm on the front does not move at all in that direction. In setting B, 19 times wider, the speed along the fibres is right within 1% even at 1 mm.

In the published comparison, several codes solved the block with an ionic model. Refined runs placed the true value between about 42.5 and 43 ms [Niederer et al. 2011, (a). Converging simulations], and at 0.5 mm most codes were wrong by 180 to 230% [Niederer et al. 2011, (a). Converging simulations]. The errors of codes are the subject of cm8.

**Figure 4.** A grid that is coarse against the front slows the wave. Left: the front of setting C along the fibres (teal), sampled at the grid points (dots), and across them (teal, dashed), and the front of setting B along the fibres (ochre). Right: computed speed as a share of the exact speed. *Try:* set the spacing to 0.10 mm and then to 0.70 mm. The wave along the fibres is slowed, and the one across them stops. Plane fronts on a line, recovery variable at zero, one difference scheme. Other schemes err differently.

### A sheet with fibres

The conductivities of §5 make $D$ 7.6 times larger along the fibres than across, so the plane wave is $\sqrt{7.6} = 2.75$ times as fast along them. A stimulus in a small region starts a wave that is close to an ellipse, stretched along the fibres. Figure 5 shows it in a sheet of 80 × 40 mm with setting B. The stimulus covers an ellipse that reaches 8 mm along the fibres and 2.9 mm across.

**Figure 5.** A wave in an excitable sheet with horizontal fibres, started in half an ellipse at the left edge, 8 mm long and 2.9 mm to either side. Left: the excited region (teal), and the front of an eikonal model with the same plane-wave speeds (magenta). Right: lines of equal arrival time in both. *Try:* step the time from 20 to 100 ms and compare the fronts, then go to 400 ms and watch the sheet recover. Setting B, with a front much wider than in tissue, which exaggerates the delay of the curved wave. Uniform straight fibres, no flux through the edges, grid of 1 mm.

The sheet lags behind the eikonal model of §5. A point 60 mm along the fibres is reached after 104 ms instead of 87 ms (ours). Most of the delay comes from curvature: at a strongly curved front each excited cell has to feed more resting neighbours. The effect grows with the diffusion coefficient, so in tissue, where $D$ is 19 times smaller than in setting B, the delay would be much smaller than in this figure.

#### Checks of the simulation (research level)

**Curvature.** With $\varrho$ the radius of curvature, the speed falls by about $D/\varrho$ in a sheet, and by $2D/\varrho$ for a spherical front in a block (standard background, not read for this lecture). The reason is the form of the diffusion term in polar coordinates, $\nabla^2 v = \partial_{rr}v + \tfrac1r\partial_r v$. Its second part acts like a speed $D/r$ directed against the front, and is twice as large in spherical coordinates. The length $D/\vartheta$ measures the effect. It is 3.0 mm in setting B and 0.16 mm with the conductivities of §5 (ours). The formula applies after the direction across the fibres has been stretched by $\sqrt{D_\text{along}/D_\text{across}} = 2.75$, which makes $D$ equal in both directions. It assumes a front that is thin against $\varrho$, which is not strictly the case here, since the front of 10.6 mm is wider than the stimulus. Adding the correction to the eikonal model raises the arrival time of 87 ms to 99 ms. The delay of 17 ms in the sheet thus consists of 12 ms from curvature, 3 ms from the start with a step-shaped stimulus, 1 ms from the beginning recovery, and 1 ms from the grid of 1 mm (ours).

**Tuning on a coarse grid.** A conductivity tuned on a coarse grid until the speed is right hides the error for a plane wave along one direction, and not for other directions or curved fronts. The error in the published comparison is larger than that of setting C. A sharper front in the ionic model would explain this, but other differences between models and codes are not excluded.

**Front on a line.** The computed speed along the fibres converges to the exact value: 99.1%, 99.8%, and 99.9% at 0.1, 0.05, and 0.025 mm. The error falls by a factor of four with each halving, as expected for a second-order formula. The time steps are second order as well (Heun’s method), and halving the step at 0.05 mm changes the speed by less than 0.001%.

**Block.** Two independent programs agree within 0.01 ms at 0.5, 0.2, and 0.1 mm.

**Sheet.** The sheet uses simple first-order time steps. The arrival time 60 mm along the fibres at the figure’s resolution (1 mm, 0.1 ms) is within 1.5% of a run with 0.5 mm and 0.025 ms. Across the fibres the front is narrower and the error is below 3.5%. A grid of 4 mm fails across the fibres by more than 10% and serves as the negative control.

**Time step.** The step must resolve the rate $k$. In an explicit scheme (cm8) it must also stay below $\Delta x^2/2D$ on a line, and below $\Delta x^2/\big(2(D_\text{along}+2D_\text{across})\big)$ in a block, where diffusion acts in three directions. At 0.1 mm these limits are 0.052 and 0.042 ms, and the published one for the block is 0.046 ms [Niederer et al. 2011, (b). Failed simulations]. This is why some finite difference codes failed at 0.1 mm and 0.05 ms [Niederer et al. 2011, (b). Failed simulations].

## 5. Bidomain, monodomain, and eikonal models

**In short.** The fullest tissue model follows two potentials, one inside the cells and one outside. If both spaces prefer the fibre direction equally, one potential is enough. If only the arrival time of the wave matters, the potential can be dropped and replaced by a map of speeds. The first step is nearly free for a wave that travels on its own. It fails when current is applied from outside, as in defibrillation. The second loses the shape of the signal, its recovery, and anything that depends on them.

### The bidomain model

Heart tissue is treated as two continuous media that fill the same space: each point belongs to the inside of the cells and to the outside [Sali 2016, thesis, Section 2.1 The Monodomain Model]. Each medium has a potential and a conductivity tensor, $\mathbf K_i$ inside and $\mathbf K_e$ outside, in siemens per metre. With $\phi_e$ the potential outside, the potential inside is $V+\phi_e$. By Ohm’s law [Sali 2016, thesis, Section 2.1.1 Derivation of the model], the current density inside is $-\mathbf K_i\nabla(V+\phi_e)$. Current that leaves the inside crosses the membrane, at the rate $\chi(C_m\partial_t V + I_\text{ion})$ per volume, with $\chi$ the membrane area per volume of tissue. This is the first equation in the table below. All of it enters the outside, so the two current densities together have no source, which is the second equation.

The second equation has no time derivative. It must be solved at every time step [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction], and one estimate puts a heartbeat at about a million core-seconds [Pezzuto et al. 2017, 1. Introduction], or 280 core-hours.

### Three models in one form

| Model      | Unknowns | Equation                | Condition for the step from the row above                                                                     |
|------------|----------|-------------------------|---------------------------------------------------------------------------------------------------------------|
| Bidomain   | $V, \phi_e, \mathbf w$ | $\chi\big(C_m\partial_t V + I_\text{ion}\big) = \nabla\cdot\big(\mathbf K_i\nabla (V+\phi_e)\big)$, with $\nabla\cdot\big((\mathbf K_i+\mathbf K_e)\nabla\phi_e\big) = -\nabla\cdot(\mathbf K_i\nabla V)$ | Two media at each point                                                                                       |
| Monodomain | $V, \mathbf w$ | $\chi\big(C_m\partial_t V + I_\text{ion}\big) = \nabla\cdot(\mathbf K_m\nabla V)$                | $\mathbf K_e = q\,\mathbf K_i$ with one number $q$, and no current applied outside                                             |
| Eikonal    | $t_a$ | $1 = \dfrac{\alpha^2}{\chi}\,\nabla t_a\cdot\mathbf K_m\nabla t_a$                | Front thin against its radius of curvature and the tissue, tissue ahead at rest, upstroke the same everywhere |

The same three ingredients appear in each row: the membrane area $\chi$, a conductivity, and the membrane’s response, which is $I_\text{ion}$ in the first two rows and the constant $\alpha$ in the third.

### Reduction to the monodomain model

Suppose the conductivity outside is a fixed multiple of the one inside, $\mathbf K_e = q\,\mathbf K_i$. The second bidomain equation becomes $(1+q)\nabla\cdot(\mathbf K_i\nabla\phi_e) = -\nabla\cdot(\mathbf K_i\nabla V)$. With insulated edges it is solved by $\phi_e = -V/(1+q)$ up to a constant. Inserted in the first equation, this leaves $V$ alone, with $$
\mathbf K_m = \frac{q}{1+q}\,\mathbf K_i = \mathbf K_i(\mathbf K_i+\mathbf K_e)^{-1}\mathbf K_e .
$$ This is the rule for two resistors in series: the current flows forward in one medium and returns in the other. The condition is usually stated as the same anisotropy ratio, along to across the fibres, in both domains [Pezzuto et al. 2017, 2.1. Reference model].

**The condition does not hold.** The benchmark of §4 uses 0.17 and 0.019 S/m inside, along and across the fibres, and 0.62 and 0.24 S/m outside [Niederer et al. 2011, Table 3], values chosen to be consistent with measurements [Niederer et al. 2011, (b). Geometry of the tissue model] on animal tissue. The ratio along to across is 8.9 inside and 2.6 outside (ours). Nevertheless the monodomain model is reported to be a very good approximation even then [Pezzuto et al. 2017, 2.1. Reference model], provided that $\mathbf K_m$ is the series value above. For a plane front in uniform tissue the monodomain speed is right along and across the fibres and at most 2.2% too low in between (ours).

**The diffusion coefficient.** Dividing the monodomain equation by $\chi C_m$ gives the equation of §4 with $$
\mathbf D = \frac{\mathbf K_m}{\chi\,C_m} ,
$$ and with $-I_\text{ion}/C_m$ equal to the two reaction terms times 100 mV. The benchmark uses $\chi = 140$ mm⁻¹ [Niederer et al. 2011, Table 3] and $C_m = 0.01$ µF/mm² [Niederer et al. 2011, Table 3], so $\chi C_m = 1.4$ µF/mm³. Along the fibres $K_m = 0.133$ S/m, which is 0.133 mS/mm, and $D = 0.095$ mm²/ms. Across them 0.0176 S/m gives 0.0126 mm²/ms (ours).

**Where it fails.** The monodomain model gives accurate solutions if no current is injected outside the cells [Pagani et al. 2017, 2. A parametrized monodomain model for cardiac electrophysiology]. Pacing by an electrode, defibrillation (an electric shock that ends a chaotic rhythm), and the influence of the surrounding blood therefore need the bidomain model or a correction (the list of cases is standard background, not read for this lecture).

### Reduction to the eikonal model

Far from its starting point the front is locally plane and moves at the speed of a plane wave. §4 showed that this speed grows with the square root of the conductivity, so in the direction $\mathbf n$ $$
\vartheta(\mathbf n) = \alpha\,\sqrt{\frac{\mathbf n\cdot\mathbf K_m\mathbf n}{\chi}} ,
$$ where $\alpha$ collects everything about the membrane. For the two-variable model $\alpha = (1-2v_\text{th})\sqrt{k/(2C_m)}$. Let $t_a(\mathbf x)$ be the time at which the front reaches $\mathbf x$, called the *activation time*. Its gradient points along $\mathbf n$ and has length $1/\vartheta$. This gives the eikonal equation in the table, which can also be derived by a perturbation argument from the bidomain equations [Pezzuto et al. 2017, 1. Introduction].

**A worked case.** One study measured the speed in a one-dimensional run of its ionic model and obtained $\alpha = 1.961$ cm ms⁻¹ mS⁻¹ᐟ² [Pezzuto et al. 2017, 3.2. Comparison to bidomain with a tissue slab]. Apply it to the benchmark block, with the values of $\mathbf K_m$ and $\chi$ above. The speeds are 0.61 and 0.22 m/s. From the edge of the stimulated cube of 1.5 mm [Niederer et al. 2011, (c). Boundary conditions and initial values] to the far corner the remaining distances are 18.5, 5.5, and 1.5 mm, so $$
t_a = \sqrt{\Big(\frac{18.5}{0.61}\Big)^2 + \Big(\frac{5.5}{0.22}\Big)^2 + \Big(\frac{1.5}{0.22}\Big)^2}\ \text{ms} = 40\ \text{ms}
$$ (ours, with unrounded speeds). The converged benchmark value is 42.5 to 43 ms [Niederer et al. 2011, (a). Converging simulations]. The estimate is 6 to 7% early. It leaves out the start of the wave and its curvature, which cost about 1 ms in setting C on the same block (ours). It also assumes that $\alpha$ carries over from the other study’s cell model and capacitance, which may account for the rest.

**Accuracy.** The arrival time varies more slowly in space than the potential, so the equation can be solved on a grid of 1 mm [Pezzuto et al. 2017, 1. Introduction] instead of 0.1 mm. The differences given here are against monodomain simulations, not against measurements. In a slab, with both models on a fine grid [Pezzuto et al. 2017, 3.2. Comparison to bidomain with a tissue slab], the arrival times differed by less than 2 ms for 95% of the points [Pezzuto et al. 2017, 3.2. Comparison to bidomain with a tissue slab]. In the heart geometries of six patients [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy], with the eikonal model at 1 mm and with $\alpha$ and the start times tuned [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy], the difference was below 10 ms for 90% of the points on average [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy], and roughly 15% overall [Pezzuto et al. 2017, 4. Discussion]. This is not the price of the simplification alone. The authors believe that most of it is numerical error [Pezzuto et al. 2017, 4.2. Sources of differences between models], also in the monodomain simulation, whose grid could not resolve the front across the fibres [Pezzuto et al. 2017, 4.2. Sources of differences between models], although the two causes are hard to separate [Pezzuto et al. 2017, 4.2. Sources of differences between models]. In one patient the last activation came at 184 ms instead of 225 ms [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy], because the coarse mesh reproduced a thin, late bundle of muscle poorly [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy].

**Losses.** The model gives the position of the front but not its shape [Sali 2016, thesis, Section 1.2 Computational Models]. It assumes that the front enters tissue at rest [Sali 2016, thesis, Section 2.2 The Eikonal Model], and it cannot be used alone at a scar [Sali 2016, thesis, Section 4.1 The need for coupling]. Recovery is absent, so the part of the electrocardiogram produced by recovery, the T wave, cannot be modelled properly [Pezzuto et al. 2017, 3.3. Comparison to bidomain with patient-tailored anatomy]. Waves that re-enter recovering tissue are outside its assumptions.

#### Curvature and the effective conductivity (research level)

**Curvature.** Versions of the eikonal model exist in which the speed depends on the curvature of the front [Pezzuto et al. 2017, 2.2. Eikonal model]. The correction in §4 is the simplest of them. It also predicts a smallest radius from which a wave can start, where the speed falls to zero. In rescaled coordinates this radius is $D/\vartheta$ in a sheet and twice that for a spherical front in a block, 0.16 and 0.32 mm with the benchmark conductivities and 0.6 m/s (ours).

**Plane fronts at an angle.** A plane front with unit normal $\mathbf n$ meets the conductivities $K_i = \mathbf n\cdot\mathbf K_i\mathbf n$ and $K_e = \mathbf n\cdot\mathbf K_e\mathbf n$, and the bidomain model gives exactly the series value $K_iK_e/(K_i+K_e)$ in that direction. The monodomain model uses $\mathbf n\cdot\mathbf K_m\mathbf n$. The two agree along and across the fibres [openCARP manual 7.0, Section 3.3 Monodomain equation]. In between, the monodomain speed is too low, at most by 2.2% at 65° to the fibres (ours).

**The series rule for tensors.** The product $\mathbf K_i(\mathbf K_i+\mathbf K_e)^{-1}\mathbf K_e$ is symmetric only if both tensors have the same axes. That holds here, since both follow the fibres. Using the arithmetic mean of inside and outside, or the inside value alone, gives another speed: $\mathbf K_i$ alone is 27% larger than $\mathbf K_m$ along the fibres (0.17 against 0.133 S/m, ours).

## 6. Electromechanics in one organ

**In short.** The electrical wave releases calcium, calcium switches on the pull of the fibres, and the pull deforms the heart. Many models stop there. In reality the deformation acts back: a stretched fibre pulls harder, and a fibre that shortens quickly pulls less. In a simple estimate, small strips of human heart muscle pull too weakly in the laboratory to explain the pressure of a whole heart. The cell model examined here therefore uses a higher value, chosen with the pumping of the whole heart in mind.

### The chain from potential to force

Each link hands one quantity to the next.

| Step        | Input                       | Output                                      | Equation                                            |
|-------------|-----------------------------|---------------------------------------------|-----------------------------------------------------|
| Activation  | Conductivities, cell model  | Potential $V$ or arrival time $t_a$ | §5                                                  |
| Calcium     | $V$                    | Calcium concentration in the cell           | Part of the ionic model (§3)                        |
| Tension     | Calcium, $\lambda_f$, $\dot\lambda_f$ | $T_a$                                    | Differential equations for the contractile proteins |
| Deformation | $T_a$, cavity pressure   | $\mathbf F$                                    | $\nabla\cdot\mathbf P = 0$ with the stress of §1 and §2               |

When a cell is activated, its calcium concentration rises [Land et al. 2017, Section 3.2 Active tension model], and calcium is the primary input to models of contraction [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction]. The last row is the momentum balance of cm1 without inertia and weight, with $\mathbf P$ the stress per unloaded area and the pressure of the blood acting on the inner surface.

The simplest electromechanical model skips the two middle rows: an arrival time triggers a prescribed tension curve [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction]. It cannot represent a change of calcium, a drug, or a beat that comes too early.

### Estimate of the tension needed

The link from tension to pressure can be estimated by hand. Replace the ventricle by a sphere with an inner radius $r_i = 25$ mm and a wall of 10 mm, an invented geometry of about the right size. Let the fibres at every depth lie in the surface, spread evenly over all directions, and let all carry the same tension $T_a$. Neglect the passive stress. The tension then adds $T_a/2$ to the stress in each direction within the surface and nothing across the wall. Balance of forces on a thin shell of radius $r$ gives $\mathrm d\sigma_{rr}/\mathrm dr = T_a/r$, and integration over the wall gives $$
p_\text{cavity} = T_a\,\ln\frac{r_o}{r_i} ,
$$ with $r_o = r_i + 10$ mm. A pressure of 15 kPa [Land et al. 2015, Problem 3: inflation and active contraction of a ventricle] (113 mmHg), used in a benchmark, needs $T_a = 15/\ln 1.4 = 45$ kPa (ours). The estimate is static and leaves out the fibre stretch.

| Source of the tension                                           | $T_a$                                                                          | Pressure in the sphere (ours) |
|-----------------------------------------------------------------|-----------------------------------------------------------------------------------|-------------------------------|
| Measured, left ventricle, non-failing hearts, 1 Hz              | 13.7 ± 1.8 kPa [Margara et al. 2021, Experimental data]                           | 35 mmHg                       |
| Measured, left ventricle, bypass patients, 1.2 Hz               | 22.8 ± 1.4 kPa [Margara et al. 2021, Experimental data]                           | 58 mmHg                       |
| Measured, right ventricle, donor hearts, 0.5 Hz and fast pacing | 16.7 ± 1.6 and 30.3 ± 4.6 kPa [Margara et al. 2021, Experimental data]            | 42 and 76 mmHg                |
| Model of an intact cell, peak at 1 Hz                           | 51 kPa [Land et al. 2017, Section 3.5 Isometric twitch response in intact muscle] | 129 mmHg                      |

Peak tension of a single contraction (twitch) at fixed length in human muscle, taken as force per deformed area. The definition of the area in the original experiments was not checked. The measurements are quoted from a paper that collected them, and their pacing rates and lengths differ. The ± values are standard errors of the mean, and ± 14.9 in the text below is a standard deviation.

In this estimate the measured tensions do not reach a normal systolic pressure, although the fastest pacing comes closer. The model value does, because of how it was set. Fits to five human cells [Land et al. 2017, Section 3.3 Steady-state force-pCa and length-dependent response] whose membrane had been made permeable gave a maximal tension of 40.5 ± 14.9 kPa [Land et al. 2017, Section 3.3 Steady-state force-pCa and length-dependent response] at full activation. For whole-heart use the authors set the maximum to 120 kPa, which their data did not constrain, as a value consistent with the force needed for the contraction of the organ [Land et al. 2017, C.2 Isometric twitch]. They also raised two rates at which the motor proteins, the molecules that pull, attach and turn over. One was fitted to twitches of intact muscle [Land et al. 2017, Section 3.5 Isometric twitch response in intact muscle]. The other could not be determined from them [Land et al. 2017, Section 3.5 Isometric twitch response in intact muscle] and was chosen by the ejection fraction of a simulated heart [Land et al. 2017, Section 3.6.1 Whole organ simulations]. A normal ejection fraction in such a simulation is therefore partly an input.

### One-way and two-way coupling

In *one-way coupling* the electrical problem is solved first and drives the mechanics. It is used in many studies to reproduce the essential features efficiently [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction]. Three effects run in the other direction.

- **Length to tension.** Stretched fibres produce more force, which underlies the stronger beat of a fuller heart, the Frank–Starling effect [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction].
- **Shortening speed to tension.** Fibres that shorten fast pull less. In one simulation of a whole heart, the authors strengthened this dependence, and volumes, pressures, and flows all came into the normal ranges [Zingaro et al. 2023b, Section 4.2 Calibration of the RDQ20 active contraction model to achieve physiological fl…]. They call the dependence crucial for capturing the behaviour of the whole organ [Zingaro et al. 2023b, Abstract].
- **Deformation to electrical activity.** Deformation changes the conductivity of the tissue [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction] and opens stretch-sensitive channels, and these feedbacks are considered important in disease [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction]. Length can also act without these channels. In one model of human muscle the length changes how many motor proteins attach [Balakina-Vikulova et al. 2020, TP + M model], and these slow the release of calcium from the contractile proteins [Balakina-Vikulova et al. 2020, TP + M model]. Held at 80 to 95% of a reference length [Balakina-Vikulova et al. 2020, Simulation of steady-state isometric twitches: model validation], the muscle had action potentials of 230 to 290 ms [Balakina-Vikulova et al. 2020, Simulation of steady-state isometric twitches: model validation], depending on the length.

The first two act within the mechanics and belong in any model that should predict volumes and flows. The third can be left out as a first step in a healthy heart at a steady rate. This rests only on the statement that it matters in disease, and is not a tested rule.

#### Two scales of time and space (research level)

The two problems need different resolution. Electrophysiology often demands a finer mesh and smaller time steps than mechanics [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction]. A whole-heart model used steps of $5\times10^{-5}$ s [Zingaro et al. 2023b, Table 1] for the electrical part and $10^{-3}$ s [Zingaro et al. 2023b, Table 1] for the mechanical one, a factor of 20. Both parts used one mesh with elements of 2.97 mm on average [Zingaro et al. 2023b, Table 1], quadratic for the electrical part and still far coarser than the 0.1 mm of §4. The quantities must then be passed between meshes and steps, and the feedback from stretch and stretch rate to tension can make a step-by-step exchange unstable [Brown et al. 2025, Section 6.1 Electrophysiology and cellular contraction]. cm8 gives the mesh sizes and time steps reported for the two parts.

**Stretch-sensitive channels.** Their role is recognised, but many details remain poorly understood [Balakina-Vikulova et al. 2020, Introduction].

**Contraction and calcium.** Contraction acts on calcium even without deformation, because the contractile proteins bind it. In a cell model coupled to a contraction model at fixed length [Margara et al. 2021, Single cell implementation and stimulation protocols], the action potential was unchanged [Margara et al. 2021, Evaluation of the human electro-mechanical cellular models] while the calcium transient grew and became faster [Margara et al. 2021, Evaluation of the human electro-mechanical cellular models], owing to the changed binding of calcium [Margara et al. 2021, Evaluation of the human electro-mechanical cellular models]. Under a drug that delays recovery, the same coupling reduced the delay [Margara et al. 2021, Simulation of inotropic and arrhythmogenic effects of multichannel action reference compo…]. Neither is an effect of stretch.

## 7. Parameter values and their sources

**In short.** Some numbers in these models were fitted to experiments on animal tissue, some to images, and some were chosen so that the model heart behaves. The table says which is which.

| Parameter                        | Value                                                                                | Population and origin                                                                                                                                                                                                                                                                                                                                                                                             |
|----------------------------------|--------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| $a, b, a_f, b_f$, human                  | 0.1348 kPa, 3.243, 3.1762 kPa, 4.7435 [Gao et al. 2015, Section 3.1 Synthetic model] | Pig set rescaled, then $a_f$ and $b_f$ fitted, both to images of one healthy volunteer. Filling pressure assumed. Two further volunteers gave 3.9 and 4.0 kPa instead of 4.5 in the test of §1 (ours)                                                                                                                                                                                                       |
| $a, b, a_f, b_f$, pig                    | 0.059 kPa, 8.023, 18.472 kPa, 16.026 [Balaban et al. 2016, Table 4]                  | Fitted to a published figure of shear tests on cubes, quoted from a later paper                                                                                                                                                                                                                                                                                                                                   |
| $a, b, a_f, b_f$, pig, refit             | 0.962 kPa, 7.510, 28.649 kPa, 15.806 [Balaban et al. 2016, Table 4]                  | Fitted to one of six data sets from pig hearts [Balaban et al. 2016, Section 2.5 Description of shearing experiments], with two of its curves exchanged [Balaban et al. 2016, Section 4.1 Choice of shearing experiment datasets] by the authors to agree with the law. The fitted $b_s = 0.010$ is the lower bound they imposed [Balaban et al. 2016, Section 3.3 Parameter estimation with experimental stress data] |
| Maximal tension in a heart model | 120 kPa [Land et al. 2017, C.2 Isometric twitch]                                     | Set, not measured. The two sources named for it are a model study of the mouse heart [Land et al. 2017, References] and a study of relaxation in muscle [Land et al. 2017, References]                                                                                                                                                                                                                            |

Mechanical parameters. The constants of the cell model, the conductivities, and the wave speeds are given with their origin in §3 to §5. None of these values describes a particular patient.

The wave speed depends only on the ratio $\mathbf K_m/\chi$, the membrane capacitance, and the cell model. A value of $\chi$ from one paper, such as the 140 mm⁻¹ of the benchmark or the 1000 cm⁻¹ [Pezzuto et al. 2017, 3.1. Numerical assessment] (100 mm⁻¹) of the eikonal study, should therefore not be combined with the conductivities of another. Published sets for the passive law vary significantly [Balaban et al. 2016, Section 4.2 Discussion of optimal material parameter values]. Their estimation is the subject of cm9.

## 8. Summary and defaults

**In short.** A heart model needs fibres, a law that stiffens, a pull along the fibres, and a wave that switches the pull on. Use the simplest wave model that still contains the thing being asked about, and check which numbers were measured and which were adjusted.

Each simplification has a condition and a price.

| Simplification                                             | Condition                                          | Cost in this lecture                                                                                                                             |
|------------------------------------------------------------|----------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------|
| Isotropic instead of fibre law                             | Not met in the heart wall                          | The fibre term carries more than 98% of the stress at 15% stretch                                                                                |
| Parameters from one test                                   | Use within that test only                          | Equal at 1.15, 25 against 50 kPa at 1.25                                                                                                         |
| Active stress or active strain, fitted in uniaxial stretch | Deformation close to uniaxial                      | In one shear example a difference of 13% in $P_{nf}$ and 41% in $P_{fn}$                                                                         |
| Two-variable cell                                          | Plane waves, no drugs, no calcium                  | At the published rate $k$, speed right only with a front about 1 cm wide                                                                    |
| Monodomain                                                 | No current applied outside                         | At most 2.2% in the speed of a plane front                                                                                                       |
| Eikonal                                                    | Thin front, tissue at rest, healthy tissue         | 6 to 7% in one benchmark. Roughly 15% against monodomain simulations in six patient geometries, numerical errors included. No shape, no recovery |
| Coarse grid                                                | $\Delta x$ small against the front across the fibres | At 0.5 mm in setting C, speed 16% low along and 60% low across the fibres                                                                        |
| One-way coupling                                           | Healthy heart, steady rate                         | No effect of stretch on the electrical activity                                                                                                  |

Conditions and costs. The numbers hold for the cases computed above and are not general bounds.

**Defaults.**

- **Fibres.** Start with a linear rotation from +60° to −60°, state the sign convention, and test other angles.
- **Passive law.** Use the Holzapfel–Ogden form with parameters from human data, and report the pressure assumed in the fit.
- **Contraction.** Use an active stress that depends on fibre stretch and shortening speed. State the stress measure.
- **Activation.** Use the monodomain model with an ionic cell model when recovery, drugs, or arrhythmia matter. Use the eikonal model for the activation sequence of a healthy heart, and the bidomain model when current is applied from outside.
- **Grid.** Show that the wave speed across the fibres no longer changes when $\Delta x$ is halved. Begin at 0.1 mm for a monodomain model with an ionic cell, where some benchmark codes were still more than 10% off.

## 9. Open questions

**In short.** Fibres cannot yet be measured routinely in a living patient, the force of a whole heart is not predicted from the force of its cells, and it is not settled how much detail of the electrical model is needed.

- **Fibres of a patient.** Rules derived from normal hearts replace measurements in the patient [Brown et al. 2025, Section 3 Myocardial mesostructure]. Computations with such smooth rules and with observed structure give significantly different results [Brown et al. 2025, Section 3 Myocardial mesostructure]. How large the effect is for a clinical quantity, such as ejected volume, is not answered in the texts read here.
- **Active stress or active strain.** A shear test on active heart muscle could separate them. The texts read for this lecture report none.
- **From cell to organ.** §6 found a gap between the tension of small preparations and the tension that a heart needs. Damage to the preparation, wrong cross-sections, and missing physiological signals are possible reasons, but the sources read here do not decide between them.
- **The pressure behind the parameters.** Passive constants fitted to images depend on an assumed pressure (§1), which a non-invasive estimate of the filling pressure would replace.

## 10. Check yourself

1.  A strip of heart muscle is stretched by 15% along its fibres with free sides. Which of the eight constants of the law in §1 can this test determine, and which not?
2.  Two models of contraction agree in every uniaxial stretch. Give one deformation that could separate them, and say what happens to the two components of the shear stress.
3.  With $k = 0.62$ ms⁻¹ and $v_\text{th} = 0.1$, which $D$ gives a wave of 0.3 m/s, and how wide is its front?
4.  A colleague wants to simulate (a) the activation sequence of a healthy ventricle, (b) a defibrillation shock, and (c) a wave that circles around a scar. Which of the three tissue models suits each, and why?
5.  A simulated heart reaches a normal ejection fraction. Why does this not show that its cell model predicts the force of the heart?

Answers

1.  $a_s, b_s, a_{fs}, b_{fs}$ do not enter at all. $a$ and $b$ contribute 0.05 to 1.7% of the stress and cannot be determined in practice. $a_f$ and $b_f$ determine the curve together, and different pairs give nearly the same curve within the tested range (§1).
2.  A simple shear that tilts the fibres. The force $P_{nf}$ that slides the planes rises with both, and is 13% lower with the active strain in the example of §2. The other component, $P_{fn}$, stays at its passive value with the active stress and falls by 41% with the active strain, if the third direction is free of stress.
3.  $D = 2\vartheta^2/\big(k(1-2v_\text{th})^2\big) = 2\times0.09/(0.62\times0.64) = 0.45$ mm²/ms. The front is $4.4\sqrt{2D/k} = 5.3$ mm wide (§4).
4.  Case (a): the eikonal model: the front enters resting tissue and only arrival times are needed. Case (b): the bidomain model: the current is applied outside the cells, which the monodomain model cannot represent. Case (c): the monodomain model, or the bidomain one: the wave meets tissue that is recovering and tissue that does not react, and both violate the assumptions of the eikonal model (§5).
5.  Because that result was partly used to build it. In the example of §6 one rate was chosen by the ejection fraction, and the maximal tension was set to 120 kPa as a value that suffices for a whole heart, against 40.5 kPa fitted to permeable cells. An independent test needs a quantity that was not used in the adjustment.

## References

- Africa et al. 2022. An open tool based on lifex for myofibers generation in cardiac computational models. https://arxiv.org/abs/2201.03303
- Ambrosi and Pezzuto 2011. Active stress vs. active strain in mechanobiology: constitutive issues. https://staff.polito.it/davide.ambrosi/Papers/jelast.pdf
- Balaban et al. 2016. Adjoint Multi-Start Based Estimation of Cardiac Hyperelastic Material Parameters using Shear Data. https://arxiv.org/abs/1603.03796
- Balakina-Vikulova et al. 2020. Mechano-calcium and mechano-electric feedbacks in the human cardiomyocyte analyzed in a mathematical model. https://pmc.ncbi.nlm.nih.gov/articles/PMC7028825/
- Brown et al. 2025. Cardiac mechanics modeling: recent developments and current challenges. https://arxiv.org/abs/2509.07971
- Gao et al. 2015. Parameter estimation in a Holzapfel-Ogden law for healthy myocardium. https://www.maths.gla.ac.uk/~xl/PE-online.pdf
- Giantesio et al. 2017. A comparison between active strain and active stress in transversely isotropic hyperelastic materials. https://arxiv.org/abs/1709.04977
- Herrero Martin et al. 2022. EP-PINNs: Cardiac Electrophysiology Characterisation Using Physics-Informed Neural Networks. https://pmc.ncbi.nlm.nih.gov/articles/PMC8850959/
- Land et al. 2015. Verification of cardiac mechanics software: benchmark problems and solutions for testing active and passive material behaviour. https://doi.org/10.1098/rspa.2015.0641
- Land et al. 2017. A model of cardiac contraction based on novel measurements of tension development in human cardiomyocytes. https://kclpure.kcl.ac.uk/ws/files/80721838/A_model_of_cardiac_LAND_Publishedonline7April2017_GREEN_AAM_CC_BY_NC_ND_.pdf
- Margara et al. 2021. In-silico human electro-mechanical ventricular modelling and simulation for drug-induced pro-arrhythmia and inotropic risk assessment. https://pmc.ncbi.nlm.nih.gov/articles/PMC7848595/
- Niederer et al. 2011. Verification of cardiac tissue electrophysiology simulators using an N-version benchmark. https://doi.org/10.1098/rsta.2011.0139
- openCARP manual 7.0. openCARP. https://opencarp.org/manual/opencarp-manual-v7.0.pdf
- Pagani et al. 2017. MATHICSE Technical Report Nr. 25.2017 November 2017. https://www.epfl.ch/labs/mathicse/wp-content/uploads/2018/10/Report-25.2017_SP_AM_AQ.pdf
- Passive properties of five healthy human hearts, in vivo estimation. In vivo estimation of passive biomechanical properties of human myocardium. https://pmc.ncbi.nlm.nih.gov/articles/PMC6096751/
- Pezzuto et al. 2017. Evaluation of a Rapid Anisotropic Model for ECG Simulation. https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2017.00265/full
- Sali 2016, thesis. Coupling of Monodomain and Eikonal Models for Cardiac Electrophysiology. https://opus4.kobv.de/opus4-zib/files/6050/ZR-16-50.pdf
- Syomin et al. 2021. Computationally efficient model of myocardial electromechanics for multiscale simulations. https://pmc.ncbi.nlm.nih.gov/articles/PMC8297763/
- Ten Tusscher and Tomek model comparison 2025. Comparative analysis of the ten Tusscher and Tomek human ventricular cell models at cellular, tissue, and organ levels: Implications for post‐infarct ventricular tachycardia simulation. https://pmc.ncbi.nlm.nih.gov/articles/PMC12246384/
- Zingaro et al. 2023b. An electromechanics-driven fluid dynamics model for the simulation of the whole human heart. https://arxiv.org/abs/2301.02148
