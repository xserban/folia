# One-dimensional arterial wave models

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm3-arterial-wave-models/ · Version 0.7 (2026-12-14) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Epstein et al. 2015, ¶4], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. This lecture builds on cm1 and refers to cm2 for harmonics, impedance, and terminal circuits.*

## Introduction

When the left ventricle ejects, the aorta next to the heart widens first and the arteries of the leg later. The disturbance travels along the vessels as a wave of pressure, flow, and cross-sectional area, roughly ten times faster than the blood at peak flow. A model with a single pressure for the whole arterial system cannot describe this, because its wave speed is assumed to be infinite [Epstein et al. 2015, ¶4]. A one-dimensional model can, and it needs only three unknowns that depend on time and on one coordinate along the vessel. This lecture asks how the three travel along the arteries, what sets the speed of the pulse, and which part of a measured pulse comes from reflection.

The ascending aorta and the common carotid artery of an illustrative adult at rest are the running example, as in cm1, with diameters adopted by a survey of published values (Williamson et al. 2024). The aortic bifurcation, where the abdominal aorta divides into the two common iliac arteries, serves as the example of a reflecting site. The speeds and Womersley numbers in the table are the estimates of cm1, with a density of 1060 kg/m³ and a viscosity of 3.5 mPa·s.

| Quantity                         | Ascending aorta                                                   | Common carotid                                                    |
|----------------------------------|-------------------------------------------------------------------|-------------------------------------------------------------------|
| Diameter at rest                 | 32.0 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’] | 8.00 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’] |
| Peak speed of the blood (cm1)    | 0.32 to 0.71 m/s                                                  | 0.23 to 0.30 m/s                                                  |
| Womersley number at 1.2 Hz (cm1) | 24.2                                                              | 6.0                                                               |

**Overview.** §1 averages the balance laws of cm1 over the cross-section. The average leaves two gaps: the velocity profile, filled by an assumption in §2, and the relation between pressure and area, filled by a tube law in §3. §4 derives the wave speed from the tube law and compares values for the two arteries. §5 follows the waves of the full nonlinear equations along their characteristics. §6 treats reflection at a branching, and §7 the separation of a measured pulse into forward and backward waves. §8 collects what is known about the accuracy of these models and where their parameter values come from.

**Related lectures.** Reynolds and Womersley numbers and the conditions for one dimension are in cm1, lumped models and terminal circuits in cm2, exact velocity profiles in cm4, the coupling to three-dimensional models in cm7, and numerical schemes in cm8.

## Background

The four ideas below are standard background, stated here without a source read for this lecture.

**Travelling waves.** A disturbance that keeps its shape and moves at speed $c$ along the axis $z$ is a function of $t - z/c$ if it moves towards larger $z$, and of $t + z/c$ if it moves towards smaller $z$. If the signal at $z = 0$ peaks at 0.10 s and $c = 5$ m/s, the signal 0.5 m further on peaks at 0.20 s. Both kinds of function solve the wave equation $\partial^2 p/\partial t^2 = c^2\,\partial^2 p/\partial z^2$, and so does any sum of them. A measured signal can therefore contain waves in both directions, and one sensor alone cannot tell them apart.

**Linearisation.** A nonlinear relation is replaced by its tangent at a reference state, which is accurate for small departures. If $A$ grows by 10%, $\sqrt A$ grows by 4.9%, and the tangent gives 5%. Waves of the linearised equations add without interacting.

**Hyperbolic systems.** In a hyperbolic system signals travel at finite speeds along definite paths, two of them for two equations. The wave equation is an example, with the speeds $c$ and $-c$. In a diffusion equation a change is felt everywhere at once and is smoothed, which a viscous wall (§3) or a small Womersley number (§4) brings in.

**Elastic modulus and Poisson’s ratio.** Young’s modulus $E$ is the pulling force per area divided by the relative lengthening, for small stretch. Poisson’s ratio $\nu_{\mathrm P}$, written with a subscript to distinguish it from the kinematic viscosity $\nu$, is the relative narrowing divided by the relative lengthening. For a material that keeps its volume it is one half, and $E$ is three times the shear modulus $G$ of cm1.

## 1. Balance laws for area and flow

**In short.** Cut the artery into thin slices. Blood that enters a slice and does not leave it must widen the slice. The blood in a slice speeds up when the pressure behind it is higher than the pressure in front, and friction at the wall slows it. These two statements give two equations for three quantities: area, flow, and pressure. The details of the flow inside a slice are lost and must be replaced by assumptions.

### Averages over the cross-section

Let $z$ run along the axis of the vessel, away from the heart. The state at each $z$ and $t$ is the area $A$ of the lumen, the volume flow $Q$, and the pressure $p$. The mean velocity is $U = Q/A$. The derivation makes four assumptions.

- The vessel is nearly straight, the flow is symmetric about the axis, and the radius changes slowly along it.
- The wavelength is long against the radius. cm1 found 4.17 m against 16 mm. The pressure is then constant in the radial direction [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’].
- The vessel has a fixed length and is tethered along its axis [Alastruey et al. 2023, 2.1.1. Formulation], so the wall moves only outwards and inwards.
- Blood is incompressible and Newtonian, and none leaves through the wall.

One formal derivation also assumes a small to medium Reynolds number, about 1000 [Čanić et al. 2006, Table with parameter values], which the ascending aorta exceeds at peak flow (cm1).

**Mass.** Take a 10 cm segment that receives 100 mL/s and delivers 90 mL/s. The difference of 10 mL/s is stored, so the mean area grows by 1 cm² per second. In 0.1 s the aorta, with an area of 8.0 cm², widens by 1.2% (ours). In the limit of a thin slice this is $$
\frac{\partial A}{\partial t} + \frac{\partial Q}{\partial z} = 0 .
$$

**Momentum.** The momentum in a slice changes because momentum is carried through its two faces, the pressure differs between them, and the wall drags on the blood: $$
\frac{\partial Q}{\partial t} + \frac{\partial}{\partial z}\!\left(\alpha\,\frac{Q^2}{A}\right) + \frac{A}{\rho}\,\frac{\partial p}{\partial z} = -K_R\,U .
$$ The four terms are unsteady inertia, convective inertia, the pressure gradient, and friction, each divided by the density $\rho$. The *momentum coefficient* $\alpha$, also called the Coriolis coefficient [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’], and the friction coefficient $K_R$ depend on the velocity profile. Some texts use $\alpha$ for the Womersley number, which is written Wo here.

The equations contain three unknowns [Kim and Tithof 2025, Section 3.2 Constitutive equation], and $\alpha$ and $K_R$ are not determined by the averaged quantities either. A velocity profile gives the two coefficients (§2), and a tube law gives $p$ as a function of $A$ (§3).

### Size of the terms

Compare the terms with the unsteady one, for a wave of speed $c$ and angular frequency $\omega$ that enters a vessel at rest. For the convective term the ratio is about $2\alpha U/c$ (ours). In the equation for $U$ used in §5 it is $U/c$, as in cm1, because the mass balance cancels half of the term. For the friction term it is $K_R/(\omega A)$, which with the friction law of §2 becomes $2(\zeta+2)/\mathrm{Wo}^2$, where $\zeta$ describes the profile. The table gives both ratios for $\alpha = 1$, a typical $\zeta = 9$, and $c = 5$ m/s in both vessels, at the first harmonic, 1.2 Hz (ours).

|                                       | Ascending aorta | Common carotid |
|---------------------------------------|-----------------|----------------|
| Convective term against unsteady term | 0.13 to 0.28    | 0.09 to 0.12   |
| Friction term against unsteady term   | 0.04            | 0.60           |

In the aorta friction is small, and the convective term is a correction of up to about 0.3 at peak flow. To a first approximation the pulse is a balance of unsteady inertia and pressure. In the carotid friction is not negligible at the heart rate. With the 7 m/s found for the carotid in §4 its first ratio falls to 0.07 to 0.09.

The friction ratios are those of the assumed profile. The exact solution for an oscillating flow in a rigid tube (cm4) gives 0.09 in the aorta and 0.39 in the carotid (ours). These ratios compare amplitudes. cm2 and cm4 state their inverses, 11.6 and 2.5, as ratios of inertia to friction. In its circuit elements cm2 counts as friction only the part in phase with the flow, and gives exact ratios of inertia to friction of 17 in the aorta and 3.7 in the carotid.

## 2. Velocity profile and friction

**In short.** Blood moves faster in the middle of an artery than at the wall, but a one-dimensional model knows only the average speed. The modeller assumes a shape for the profile. A blunt shape has steep edges and so gives more friction than a rounded one. The choice matters little for pressure and flow in the largest arteries. It matters much for the friction at the wall, which in these models follows from the assumption and is not a prediction.

### A family of profiles

A common assumption is a fixed profile shape with one free exponent $\zeta$ (cm4 writes it as $\gamma$), $$
u(r) = U\,\frac{\zeta+2}{\zeta}\left[1 - \left(\frac{r}{r_{\mathrm w}}\right)^{\zeta}\right],
$$ where $r_{\mathrm w}$ is the current radius of the lumen. For $\zeta = 2$ this is the parabola of steady Poiseuille flow, with twice the mean speed on the axis. For $\zeta = 9$ the profile is blunt, and the speed on the axis is 1.22 times the mean. As $\zeta$ grows the profile approaches a *flat* one, with the same speed everywhere. The two coefficients follow by integration (ours): $$
\alpha = \frac{1}{A U^2}\int_A u^2\,\mathrm dA = \frac{\zeta+2}{\zeta+1},
\qquad
K_R = -\frac{2\pi r_{\mathrm w}\nu}{U}\,\frac{\partial u}{\partial r}\bigg|_{r_{\mathrm w}} = 2(\zeta+2)\,\pi\nu .
$$

| Profile   | $\zeta$ | $\alpha$ | $K_R$ | Friction against the parabola |
|-----------|---------|---------|---------|-------------------------------|
| Parabolic | 2       | 1.333   | $8\pi\nu$ | 1                             |
| Blunt     | 9       | 1.100   | $22\pi\nu$ | 2.75                          |
| Flat      | $\to\infty$ | 1       | $\to\infty$ | $\to\infty$                       |

The two coefficients of three members of the family (ours).

Bluntness lowers $\alpha$ towards 1 and raises the friction, since the speed must fall to zero over a shorter distance.

**Figure 1.** A velocity profile assumed for a one-dimensional model (teal), at the same mean speed as the parabola of steady flow (ochre). The readout gives the two coefficients that enter the momentum balance. *Try:* move the exponent from 2 to 20 and compare how much each coefficient changes. The shape is an assumption, fixed in time. Real arterial profiles change during the beat and lose their symmetry in bends and branches.

### The pair used in practice

Published models take the two coefficients from different profiles. The momentum coefficient is fixed at 1 for most cases, while the exponent of the friction term varies [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’]. One paper states that a flat profile is assumed for the momentum and a parabola for the friction [Acosta et al. 2014, Section 1 Introduction]. It calls this inconsistent, but useful, because the invariants of §5 can then be computed explicitly while the friction stays finite [Acosta et al. 2014, Section 1 Introduction].

Friction terms differ between studies as well, from $22\pi\nu$ for a silicone network [Alastruey et al. 2011, Visco-elastic 1-D formulation] and for the larger arteries [Epstein et al. 2015, One-Dimensional Formulation] to the $8\pi\nu$ of a parabola [Müller et al. 2023, Section 2.4.1 Blood behavior] in a network of arteries and veins. None of these studies reports, in the passages read, a measured profile.

### Consequences for the results

A thesis reports a numerical study that used a time-dependent profile based on Womersley’s theory. By comparison, the assumption of a fixed profile had small effects on the waveforms of pressure and flow, and larger effects on the wall shear stress [Mercuri 2019, thesis, Section 3.2 The governing equations of the 1D nonlinear model]. This agrees with §1 for the aorta. In the carotid, changing $\zeta$ from 2 to 9 moves the friction ratio from 0.22 to 0.60 (ours), on either side of the exact 0.39. At the heart rate a fixed $\zeta = 9$ thus overestimates the friction in the carotid and underestimates it in the aorta. From the third harmonic on it is too low in the carotid as well (ours). Where the mean flow is developed, at best near the end of a long carotid (cm4), it has the parabola, and $\zeta = 9$ makes its friction 2.75 times too large. In the ascending aorta the mean flow does not develop and its friction lies above that of the parabola (cm4), so the excess is smaller.

Wall shear stress is different. In a one-dimensional model it is a consequence of the form of the prescribed velocity profile [Čanić et al. 2006, MODELING VISCOELASTIC BEHAVIOR OF ARTERIAL WALLS AND THEIR INTERACTION WITH PULSATILE BLO…]. With the same $U$ and radius, $\zeta = 9$ gives 2.75 times the wall shear stress of the parabola.

#### Friction that depends on the frequency (research level)

**Frequency.** At large Womersley number the velocity changes only in a thin layer at the wall, and the friction of each harmonic depends on its frequency. It can be significantly enhanced compared with that of the Poiseuille profile [Du et al. 2015, One-dimensional model of blood flow in arteries]. At the $n$-th harmonic the friction ratio of §1 is $n$ times smaller for a fixed profile, while the exact one falls only as about $1/\sqrt n$ at large Womersley number (ours). In the carotid the first three harmonics have the ratios 0.60, 0.30, and 0.20 with $\zeta = 9$, and 0.39, 0.26, and 0.21 in the exact solution (ours), so the two cross between the second and the third. Closures based on the Womersley solution replace $K_R U$ by a separate coefficient for each harmonic, or by a convolution in time (standard background, not read for this lecture). A convolution is a weighted sum over the past, so the friction then depends on the recent history of the flow. The underlying profiles are derived in cm4.

**Justification of the value 9.** One review says that $\zeta = 9$ agrees well with experimental data [Kim and Tithof 2025, Section 3.1 Governing Equations, ‘3.1.2 Conservation of Momentum’]. The experiment was not checked for this lecture. The study of the silicone network, which uses the value, measured all its parameters except the shape of the velocity profile [Alastruey et al. 2011, Introduction]. The value should be read as a convention for blunt flow in large arteries.

**Symmetry.** The real profile is highly influenced by vessel curvature and bifurcation regions [Mercuri 2019, thesis, Section 3.2 The governing equations of the 1D nonlinear model], so no axisymmetric family describes the aortic arch or the region behind a branch.

## 3. Tube laws

**In short.** A tube law says how much an artery widens when the pressure inside it rises. It stands in for the whole vessel wall. Many formulas are in use. They agree for small changes and differ for larger ones, above all in whether the artery becomes stiffer or softer as it widens. Real arteries become stiffer at high pressure, so a formula that softens should be used only for small changes.

### From the elastic ring to a tube law

cm1 balanced the pressure in a thin-walled ring of unloaded radius $r_0$ and thickness $h$ against the tension in its wall (cm1 wrote $R$ and $H$ for these two lengths). With a neo-Hookean wall of shear modulus $G$, no axial stretch, and no wall inertia, the result was $p = G(h/r_0)(1 - \lambda_\theta^{-4})$. The circumferential stretch and the area are linked by $A/A_0 = \lambda_\theta^2$, with $A_0 = \pi r_0^2$, so the same balance reads $$
p - p_{\mathrm{ext}} = \frac{G h}{r_0}\left[1 - \left(\frac{A_0}{A}\right)^{2}\right],
$$ where $p_{\mathrm{ext}}$ is the pressure outside the vessel. The difference $p - p_{\mathrm{ext}}$ is the transmural pressure. This is a *tube law*, a relation between pressure and area at one position. It is local: the wall at $z$ does not feel its neighbours. It is also instantaneous: the area follows the pressure without delay.

### Four laws in a common form

Every elastic tube law can be written as a stiffness times a function of the relative area $a = A/A_0$. It is convenient to express the stiffness by a speed $c_0$, which §4 identifies as the wave speed at $A = A_0$: $$
p - p_{\mathrm{ext}} = \rho c_0^2\; g(a), \qquad g(1) = 0, \quad g'(1) = 1 .
$$ The first law of the table is the usual choice in a recent review (Kim and Tithof 2025), the second and third are used in a model of arterial trees (Du et al. 2015), and the last is the ring of cm1. The common form is ours. With $c_0 = 5$ m/s the stiffness $\rho c_0^2$ is 26.5 kPa, or 199 mmHg, so a 1% rise in area takes about 2 mmHg. The last two columns show the pressure and the local wave speed after the radius has grown by 10%, $a = 1.21$ (ours).

| Law                    | $g(a)$  | Local speed $c/c_0$ | Pressure at $a = 1.21$ | $c$ at $a = 1.21$ |
|------------------------|----------|---------------------|---------------------|--------------------|
| Linear wall            | $2(\sqrt a - 1)$ | $a^{1/4}$            | 39.8 mmHg           | 5.24 m/s           |
| Quadratic              | $\tfrac12(a^2 - 1)$ | $a$            | 46.1 mmHg           | 6.05 m/s           |
| Inverse root           | $2(1 - 1/\sqrt a)$ | $a^{-1/4}$            | 36.1 mmHg           | 4.77 m/s           |
| Neo-Hookean ring (cm1) | $\tfrac12(1 - a^{-2})$ | $a^{-1}$            | 31.5 mmHg           | 4.13 m/s           |

For a change of 1% in area the four pressures agree to within about 2%. At 10% radius the highest exceeds the lowest by 46%. The sign of the trend matters more. With the first two laws the vessel transmits waves faster when it is full, and with the last two more slowly. Artery walls stiffen as their collagen fibres straighten (cm1), so the falling trend is the wrong one at high pressure. One network model uses a law that accounts for the components of the arterial wall [Müller et al. 2023, Section 2.2.1 Blood flow in compliant vessels].

**Figure 2.** Four tube laws with the same stiffness at the reference area. On the left is the pressure above the external pressure, on the right the local wave speed. The curves touch at the reference area and separate as the vessel widens. *Try:* move the radius from 2% to 15% and watch the right panel, where two laws predict a faster pulse and two a slower one. All curves use a reference speed of 5 m/s. None is fitted to an artery.

### Stiffness in the linear-wall law

The linear-wall law follows from the ring with a linear elastic wall, if $1/r$ is approximated by $1/r_0$ [Alastruey et al. 2011, Visco-elastic 1-D formulation]. Without this approximation the same ring gives the inverse-root law of the table (ours). The rising wave speed of the linear-wall law therefore comes from the approximation and not from a stiffening material. It has the direction seen in arteries, but not its cause or size. The law is usually written with a parameter $\beta$: $$
p - p_{\mathrm{ext}} = \frac{\beta}{A_0}\left(\sqrt A - \sqrt{A_0}\right),
\qquad
\beta = \frac{\sqrt\pi\,E h}{1-\nu_{\mathrm P}^2},
\qquad
c_0^2 = \frac{\beta}{2\rho\sqrt{A_0}} .
$$ Some papers include the factor $1/A_0$ in $\beta$, whose unit is then Pa/m and not Pa·m. A value copied without its unit can be wrong by this factor, about $10^{-4}$ m². This lecture therefore states the stiffness as $c_0$, which can also be compared with a measured speed if the reference area is taken at the pressure of the measurement.

#### Reference area, Poisson’s ratio, and wall viscosity (research level)

**Reference area.** $A_0$ is the area at $p = p_{\mathrm{ext}}$, which is not observed in a living artery. Some models use the area at diastolic pressure [Epstein et al. 2015, One-Dimensional Formulation] instead, with the diastolic pressure added to the law. The linear-wall law then keeps its form with another $c_0$. Combining a diastolic area with a stiffness defined at zero pressure is an error of the same kind as mixing the two definitions of $\beta$.

**Poisson’s ratio.** A Poisson ratio of one half is most widely used [Kim and Tithof 2025, Section 3.2 Constitutive equation], because the tissue is taken as incompressible. The factor $1/(1-\nu_{\mathrm P}^2)$, which comes from the fixed length of the vessel, is then 4/3.

**Wall viscosity.** A viscoelastic wall also resists the rate at which it is stretched. For a wall with elastic and viscous parts in parallel the linear-wall law gains a term (standard form, as in (Alastruey et al. 2011)), $$
p - p_{\mathrm{ext}} = \frac{\beta}{A_0}\left(\sqrt A - \sqrt{A_0}\right) + \frac{\Gamma}{A_0\sqrt A}\,\frac{\partial A}{\partial t},
\qquad \Gamma = \tfrac23\sqrt\pi\,\varphi h \quad (\nu_{\mathrm P} = \tfrac12) ,
$$ where $\varphi$ is the viscosity of the wall. The area now lags behind the pressure, and the relation between the two becomes a loop. A sample of the silicone of a model network, stretched slowly in one direction [Alastruey et al. 2011, Numerical parameters from in vitro data], gave $\varphi = 3.0 \pm 0.3$ kPa·s [Alastruey et al. 2011, Numerical parameters from in vitro data], while 24 kPa·s is called more physiological for the carotid and femoral arteries of men with normal blood pressure [Alastruey et al. 2011, Discussion]. The term contains a second derivative of $Q$ along the axis, since $\partial A/\partial t = -\partial Q/\partial z$, so the system is no longer hyperbolic and the method of §5 does not apply directly.

## 4. Pulse wave speed

**In short.** The pulse travels because the wall stretches and springs back while the blood has to be set in motion. A stiffer wall makes the pulse faster, and heavier blood would make it slower. In a young adult the pulse travels from the neck to the groin at about 5 m/s, while the blood moves at less than 1 m/s. The speed of the pulse is therefore a measure of the stiffness of the artery.

### The linear wave equation

Consider small departures from rest in a uniform vessel with area $A_0$, and neglect friction. The equations of §1 become $$
\frac{\partial A}{\partial t} + \frac{\partial Q}{\partial z} = 0, \qquad
\frac{\partial Q}{\partial t} + \frac{A_0}{\rho}\,\frac{\partial p}{\partial z} = 0 .
$$ The tube law turns changes of area into changes of pressure, $\partial A/\partial t = (\mathrm dA/\mathrm dp)\,\partial p/\partial t$. Differentiating the first equation in $t$ and the second in $z$ removes $Q$ and leaves the wave equation of the background section with $$
c^2 = \frac{A}{\rho}\,\frac{\mathrm dp}{\mathrm dA} .
$$ This is the *Bramwell–Hill* relation. The quantity $(1/A)\,\mathrm dA/\mathrm dp$ is the *distensibility*, the relative change of area per unit of pressure. For the linear-wall law, at $A = A_0$, the relation becomes the *Moens–Korteweg* formula, $$
c_0 = \sqrt{\frac{E h}{2\rho r_0\,(1-\nu_{\mathrm P}^2)}} .
$$ This pulse wave speed rises with the elastic modulus and the wall thickness and falls with the radius [Alastruey et al. 2023, 3.2.3. Pulse-wave velocity]. The neo-Hookean ring gives the same $c_0$ with $E = 3G$ and $\nu_{\mathrm P} = 1/2$ (ours).

### Pressure carried by a wave

In a wave that moves only forwards, $p$ and $U$ are functions of $t - z/c$, and the momentum equation gives $$
\Delta p = \rho c\,\Delta U .
$$ This is the *water hammer* relation. With $c = 5$ m/s, a rise of 0.5 m/s in the velocity comes with 2650 Pa, or 19.9 mmHg. In a backward wave the sign changes, $\Delta p = -\rho c\,\Delta U$, so a backward wave that raises the pressure slows the blood.

### Values for the two arteries

Pulse waves in arteries are reported at about 4 to 15 m/s [Epstein et al. 2015, Remark 1]. Four sets of inputs give a speed for the two arteries.

- **Survey.** In-vivo compliance ranges of 29.0 to 37.7 per MPa [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’] for the aorta and 16.8 to 19.3 per MPa [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’] for the carotid. The formula that defines them is missing from the available text. The text calls the quantity a measure of arterial distensibility [Williamson et al. 2024, Compliant Phantoms In-Vitro], so we read it as $(1/A)\,\mathrm dA/\mathrm dp$. Another reading is given in the details.
- **Network model.** Values of $\beta$ and $A_0$ for the ascending aorta [Kim and Tithof 2025, Table 4] and the left carotid [Kim and Tithof 2025, Table 4], copied by the source from an earlier model.
- **Fitted formulas.** $E$ and $h$ as functions of the radius at zero pressure, fitted to data of other studies [Du et al. 2015, One-dimensional model of blood flow in arteries] and evaluated here at the radii of cm1, although these are radii in the body and not at zero pressure.
- **Benchmark.** A carotid with $E = 700$ kPa and $h = 0.30$ mm [Kim and Tithof 2025, Table 2] and an area of 0.220 cm² [Kim and Tithof 2025, Table 2], copied by the source from an earlier study.

| Input           | Aorta          | Carotid        |
|-----------------|----------------|----------------|
| Survey          | 5.0 to 5.7 m/s | 7.0 to 7.5 m/s |
| Network model   | 5.3 m/s        | 6.2 m/s        |
| Fitted formulas | 5.2 m/s        | 8.2 m/s        |
| Benchmark       | not given      | 7.1 m/s        |

Wave speeds computed from published inputs with a density of 1060 kg/m³ and a Poisson’s ratio of one half (ours).

A measured speed of about 500 cm/s at 20 years of age [Westerhof et al. 2020, Pulse Wave Velocity] between the carotid and the femoral artery is of the same size as the aortic values. It is a regional value (see below), reported second-hand, and probably an overestimate of the aortic speed, because measuring the distance on the body overestimates the aortic speed [Westerhof et al. 2020, Pulse Wave Velocity]. This lecture uses 5 m/s as a round value for the aorta.

**Local and regional speed.** The values above are *local*: they belong to one position. A clinical measurement usually gives a *regional* speed, the distance between two sites divided by the delay between them [Alastruey et al. 2023, 3.2.3. Pulse-wave velocity], which averages over the arteries in between.

#### Friction and wave speed (research level)

The linear wave equation assumes that friction is small against unsteady inertia. For large Womersley number and an elastic wall the wave travels without damping [Blood flow lecture notes, Warsaw 2005, 3.4. Wave Propagation]. For small Womersley number inertia drops out, and the wave equation reduces to a diffusion equation [Blood flow lecture notes, Warsaw 2005, 3.4. Wave Propagation], in which a pressure change spreads without a wave speed. The aorta is close to the first limit. The carotid, with a friction ratio of about 0.4 at the heart rate (§1), lies between them, so its first harmonic is damped and delayed relative to $c_0$. The faster parts of the wave are closer to $c_0$.

#### Survey compliance and the value of 5 m/s (research level)

**Meaning of the compliance.** If the compliance of the survey referred to the diameter and not to the area, the speeds would be lower by a factor $\sqrt2$, 3.5 to 4.0 m/s in the aorta and 4.9 to 5.3 m/s in the carotid (ours). The compliance of cm2 is another quantity, a volume per unit of pressure.

**Support for 5 m/s.** The study that reports the measured 5 m/s found a higher speed in its own model. When the model was softened to 5 m/s it gave too small a pulse pressure [Westerhof et al. 2020, Pulse Wave Velocity]. The agreement with the computed values of the table is weak evidence also because the stiffness in a model may itself have been chosen to give a realistic wave speed.

## 5. Characteristics and Riemann invariants

**In short.** Information in an artery travels along two sets of paths, one towards the periphery and one back towards the heart. Along each path one combination of velocity and wave speed stays almost unchanged. The crest of a pulse travels slightly faster than its foot, so the front becomes steeper on its way. Jumps are not observed in healthy people. An estimate with an assumed rise time of a tenth of a second agrees with this: the front steepens along the aorta, but the aorta is too short for it to become a jump.

### Two directions of travel

Take $\alpha = 1$, a uniform vessel, the linear-wall law, and no friction. Insert $Q = AU$ into the equations of §1, subtract $U$ times the mass balance from the momentum balance, and divide by $A$. The equations for $A$ and $U$ are $$
\frac{\partial A}{\partial t} + U\frac{\partial A}{\partial z} + A\frac{\partial U}{\partial z} = 0,
\qquad
\frac{\partial U}{\partial t} + U\frac{\partial U}{\partial z} + \frac{c^2}{A}\frac{\partial A}{\partial z} = 0 ,
$$ where the Bramwell–Hill relation has replaced $\partial p/\partial z$. Multiply the first by $\pm c/A$ and add it to the second. Because $c \propto A^{1/4}$, the combination $(c/A)\,\mathrm dA$ equals $4\,\mathrm dc$, and the two results are $$
\left[\frac{\partial}{\partial t} + (U \pm c)\frac{\partial}{\partial z}\right] w_\pm = 0,
\qquad
w_\pm = U \pm 4c .
$$ The bracket is the rate of change seen by an observer who moves at speed $U + c$ or $U - c$. The paths of these observers are the characteristics, and the quantities $w_\pm$, which do not change along them, are the Riemann invariants. They replace $A$ and $U$ without loss: $U = (w_+ + w_-)/2$ and $c = (w_+ - w_-)/8$.

In the aorta at peak flow, with $U = 0.7$ m/s and $c = 5$ m/s, the two speeds are 5.7 and −4.3 m/s. They are real and different, which makes the system strictly hyperbolic [Kim and Tithof 2025, Section 4.2 Characteristic variables]. They have opposite signs, because the blood is slower than the wave, $|U| < c$. Such a flow is called subsonic [Kim and Tithof 2025, Section 4.2 Characteristic variables], or *subcritical*. At each end of a vessel one invariant arrives from inside and one must be supplied, so one boundary condition is imposed at each end [Shi et al. 2011, Boundary conditions].

### Steepening of the pulse

Let a pulse enter a vessel at rest, with $c = c_0$ ahead of it. Every backward characteristic inside the pulse comes from the undisturbed region, where $w_- = -4c_0$. So $U = 4(c - c_0)$ everywhere in the pulse, and the forward speed is $$
U + c = c_0 + \tfrac54\,U .
$$ The foot of the pulse moves at 5 m/s and a crest with $U = 0.7$ m/s at 5.9 m/s (ours). The characteristic that leaves the inlet at time $s$ follows $z = v(s)\,(t-s)$ with $v = U + c$. It meets its neighbour where $\partial z/\partial s = 0$, which gives $z = v^2/v'$. The first meeting is at the *breaking distance* $$
z_{\mathrm b} = \min_t\ \frac{(U+c)^2}{\tfrac54\,\mathrm dU/\mathrm dt} ,
$$ where $\mathrm dU/\mathrm dt$ is the acceleration at the inlet. For a raised-cosine rise to 0.7 m/s within 100 ms this is 2.1 m. With the quadratic law of §3, which stiffens faster, the forward speed is $c_0 + 2U$ and the distance 1.4 m. The path from the aortic root to the bifurcation is 0.44 m in the network model of §6 (all ours). The front steepens but does not break there. For a given shape and peak the distance is proportional to the rise time.

The equations themselves allow shocks, which are not observed in healthy humans [Čanić et al. 2006, MODELING VISCOELASTIC BEHAVIOR OF ARTERIAL WALLS AND THEIR INTERACTION WITH PULSATILE BLO…]. In this idealised vessel a rise time of 100 ms, an illustrative value, is enough to explain their absence from the aorta for either law. The estimate does not cover the longer path to the leg, because it leaves out friction, wall viscosity, reflection, and the higher wave speed of peripheral arteries.

**Figure 3.** Forward characteristics of a pulse that enters a vessel at rest, in the plane of distance and time, for a raised-cosine pulse and the linear-wall law. Each line starts at the inlet with the velocity of that instant and keeps its slope. Lines from the rising part converge, because later ones are faster. The dashed vertical line marks the length of the aorta, 44 cm, and the magenta one the breaking distance, where the first two lines meet. *Try:* shorten the rise time to 20 ms, and the breaking distance moves to the end of the aorta. Friction, reflection, taper, and the stiffening of the aorta towards its end are left out.

#### Conditions behind the invariants (research level)

The form $w_\pm = U \pm 4c$ holds only under the assumptions made above. Each one changes the result in its own way.

**Other tube laws.** In general $w_\pm = U \pm \int (c/A)\,\mathrm dA$. The integral is $4c$ for the linear wall, $c$ for the quadratic law, $-4c$ for the inverse root, and $-c$ for the neo-Hookean ring, each up to a constant (ours). In the last two the local speed falls as the area grows, and the speed of the crest is $c_0 + \tfrac34 U$ for the inverse root and exactly $c_0$ for the neo-Hookean ring (ours). A front in a neo-Hookean tube would not steepen at all.

**Other profiles.** For constant $\alpha \ne 1$ the speeds are $\alpha U \pm \sqrt{c^2 + \alpha(\alpha-1)U^2}$. With $U = 0.7$ and $c = 5$ m/s they are 5.78 and −4.24 m/s for $\alpha = 1.1$, and 5.96 and −4.09 m/s for $\alpha = 4/3$ (ours). The speeds change by 1 to 5%, but the invariants no longer have a simple explicit form. This is the practical reason for $\alpha = 1$ (§2).

**Supercritical flow.** A flow with $|U| > c$ is *supercritical* and still hyperbolic. In a vessel close to collapse, such as a vein under negative transmural pressure, $c$ falls and this can happen. Two conditions are then needed at one end and none at the other (standard background, not read for this lecture).

**Friction and taper.** Friction adds $-K_R U/A$ to the right-hand side, and a reference speed that varies along the vessel adds a further source. The quantities $w_\pm$ then change along the characteristics, with $\zeta = 9$ at a rate of 0.3 per second times $U$ in the aorta and 4.5 per second times $U$ in the carotid. During the 34 ms that a wave needs for the carotid of the network model the change is about 15% of $U$ (ours). Common boundary treatments neglect the friction near the ends [Kim and Tithof 2025, Section 4.2 Characteristic variables].

**Viscoelastic walls.** An elastic law is what makes the system hyperbolic [Acosta et al. 2014, Section 1 Introduction]. With the wall viscosity of §3 there are no characteristics in this sense.

## 6. Reflection and transmission at junctions

**In short.** Where an artery divides, part of the pulse continues into the branches and part turns back. How much turns back depends on two things: how much total area the branches offer, and how stiff they are. Small or stiff branches send back a wave that raises the pressure upstream. Wide and soft branches send back a wave that lowers it. For the end of the human aorta, published model values give anything from a small returning rise to a small returning fall in pressure, and the sources used here contain no measurement. The result depends strongly on the numbers used.

### Conditions at a branching

A vessel, the parent, divides into daughters 1 and 2. In this section the index 0 means the parent, and $A_i$ and $c_i$ are the reference area and wave speed of vessel $i$. A one-dimensional model treats the junction as a point, because it is small compared with the wavelength [Blood flow lecture notes, Warsaw 2005, 3.5. Wave Reflection]. Three conditions hold there: the flow into the junction equals the flow out of it, and the pressure of each daughter matches that of the parent. With one invariant arriving along each vessel this gives six equations for six unknowns [Kim and Tithof 2025, Section 7 Conjunctions], the area and the flow in each.

For small waves from rest, let a forward pressure wave $p_{\mathrm f}$ arrive in the parent, and let the daughters be long enough that nothing returns from them. By the water hammer relation each wave in vessel $i$ carries the flow $Q = Y_i\,p$, with the sign of its direction, where $$
Y_i = \frac{A_i}{\rho c_i}, \qquad i = 0, 1, 2,
$$ is the *characteristic admittance* of a vessel. Its inverse is the characteristic impedance, density times wave speed over area [Alastruey et al. 2023, 3.2.5. Input impedance and characteristic impedance], which cm2 uses as a circuit element. Write $\mathcal R$, the reflection coefficient, for the reflected and $\mathcal T$ for the transmitted pressure, each divided by $p_{\mathrm f}$. Equal pressures give $1 + \mathcal R = \mathcal T$, and the balance of flow gives $Y_0(1-\mathcal R) = (Y_1+Y_2)\mathcal T$, so $$
\mathcal R = \frac{Y_0 - (Y_1 + Y_2)}{Y_0 + (Y_1 + Y_2)}, \qquad \mathcal T = 1 + \mathcal R .
$$ For two equal daughters only the *area ratio* $(A_1 + A_2)/A_0$ and the *speed ratio* $c_1/c_0$ matter. There is no reflection if the two ratios are equal. With a positive $\mathcal R$ a rise in pressure comes back as a further rise.

### Worked example and its sensitivity

Let the parent have a radius of 8.0 mm, a wall of 1.0 mm, and $E = 500$ kPa, and each daughter 5.2 mm, 0.8 mm, and 700 kPa, with $\nu_{\mathrm P} = 1/2$. These are round values chosen for the example, not measurements. The Moens–Korteweg formula gives 6.270 and 8.230 m/s. The area ratio is 0.845 and the speed ratio 1.313, so $\mathcal R = 0.217$ and $\mathcal T = 1.217$ (ours). With the same areas and equal speeds $\mathcal R$ would be 0.084, so most of the reflection comes from the stiffer daughters.

The same calculation can be repeated with two published sets of model inputs for this site. The source copied both from earlier studies, which were not read for this lecture (Kim and Tithof 2025).

- **Network model.** The last aortic segment [Kim and Tithof 2025, Table 4] has an area of 1.251 cm², and each common iliac artery [Kim and Tithof 2025, Table 4] 0.694 cm².
- **Benchmark.** The table of the source prints an initial cross-sectional area of 0.86 [Kim and Tithof 2025, Table 3] cm² for the aorta and 0.60 cm² for each iliac artery, with $h = 1.03$ [Kim and Tithof 2025, Table 3] and 0.72 mm, and the moduli of the worked example. The two numbers may be radii in cm instead.

| Inputs                   | $c_0$, $c_1$ (m/s) | Area ratio | Speed ratio | $\mathcal R$ |
|--------------------------|--------------------------|------------|-------------|----------|
| Worked example           | 6.27, 8.23               | 0.845      | 1.31        | +0.217   |
| Network model            | 5.08, 5.68               | 1.110      | 1.12        | +0.003   |
| Benchmark, read as radii | 6.14, 7.27               | 0.973      | 1.18        | +0.098   |
| Benchmark, read as areas | 7.87, 8.52               | 1.395      | 1.08        | −0.126   |

Reflection coefficient of the aortic bifurcation for four sets of model inputs (ours).

None of the sources used here reports a reflection coefficient measured at the human aortic bifurcation, so the table shows sensitivity to inputs and not biological variation. A value of $\mathcal R$ for this site should be quoted with its areas and wave speeds.

The last two rows differ only in how one printed quantity is read, and the indirect evidence does not settle which reading is right (see the details).

**Figure 4.** Reflection at a symmetric branching. On the left is the plane of area ratio and speed ratio, with the line of no reflection and the four sets of inputs from the table. On the right are the pressure waves after an incident pulse of height 1 has met the junction, at one instant, with the incident pulse dotted for comparison. *Try:* select the benchmark read as areas, where the reflected wave turns negative, and then raise the speed ratio until the reflection vanishes. Friction, viscoelasticity, and reflections from further downstream are left out.

### Return to the heart

In the network model the path from the aortic root to the bifurcation is 44.4 cm long (cm1 used a round 60 cm). A wave needs 88 ms for it and returns after 176 ms, about a fifth of a beat at 1.2 Hz (ours). The heart is then still ejecting, since ejection at rest lasts about 0.3 s (standard background, not read for this lecture, and the value used in cm2). This is the timing only. With the areas and speeds of the same model almost nothing is reflected at this site ($\mathcal R = +0.003$), so the size of a returning wave must come from other inputs or other sites. A review considers a few distinct reflection sites probably an oversimplification [Alastruey et al. 2023, 3.3.2. Indices of vascular age]. Every gradual narrowing, every branch, and the small vessels at the ends of the network reflect a little, and the returning wave is their sum.

#### Areas or radii in the benchmark (research level)

The source calls the quantity an area and gives it in cm². Three comparisons bear on the two readings (ours).

- **Wall thickness.** Read as radii in cm, 0.86 and 0.60 give a wall of 12% of the radius in both vessels, close to the 11% of the carotid benchmark in the same paper. Read as areas they give 20% and 16%.
- **Outlet resistance.** The paper sets the first resistance of an outlet circuit to $\rho c_0/A_0$, the characteristic impedance, to absorb approaching waves [Kim and Tithof 2025, Section 6.2 Outlet Boundary Condition] (cm2). The printed value for the iliac artery [Kim and Tithof 2025, Table 3] is $8.46\times10^7$ Pa·s/m³. The radii give $6.8\times10^7$, a fifth lower, and the areas $15.0\times10^7$, 78% higher. The first reading is closer, but neither matches, whereas the carotid value is reproduced within 1%.
- **Network model.** Its areas of 1.25 and 0.69 cm² are closer to 0.86 and 0.60 cm² than to the 2.32 and 1.13 cm² that follow from the radii.

Only the original study can settle the question.

#### Input impedance and the bifurcation (research level)

The input impedance is the ratio of pressure to flow at the entrance for one frequency (cm2). With $\mathcal R > 0$ it is smallest where the path is a quarter of a wavelength, since the returning wave then lowers the pressure and raises the flow (ours). A minimum in the input impedance of the aorta, computed from a network model, has been attributed to a reflection from the aortic bifurcation [Blood flow lecture notes, Warsaw 2005, 3.5. Wave Reflection].

#### Pressure conditions and nonlinear waves (research level)

**Total or static pressure.** The junction conditions above use the static pressure $p$. Nonlinear models often require instead that the total pressure [Kim and Tithof 2025, Section 7 Conjunctions] $p + \tfrac12\rho U^2$ be continuous, which conserves energy at the junction. Many authors use the static pressure [Shi et al. 2011, Boundary conditions], since the kinetic energy is much smaller than the pressure [Du et al. 2015, Boundary Conditions]. At 0.7 m/s the kinetic part is 260 Pa, or 1.9 mmHg. For an incident wave with a velocity step of 0.5 m/s into vessels at rest, solving the nonlinear conditions with the worked example gives a reflected pressure of 0.241 of the incident one with total and 0.236 with static pressure, against 0.217 for small waves (ours). The choice changes the result by 0.005, and the size of the wave by 0.02. Neither condition is accurate in a narrowing or a sharp branch.

**Losses.** Both conditions ignore the energy lost in separated flow behind the branching. Most models neglect these losses [Epstein et al. 2015, 55-Artery Model]. In a silicone network they had a secondary effect compared with the viscosity of the wall [Alastruey et al. 2011, Discussion]. Another source names missing pressure losses at junctions [Pegolotti et al. 2023, Section 1 Introduction] as one reason why reduced models sometimes perform poorly.

**Energy of the reflected wave.** The power carried by a wave is $Yp^2$, so the reflected share of the power is $\mathcal R^2$. A reflection of 0.217 in pressure returns 4.7% of the power (ours). The remaining 95.3% enters the daughters, since $1 - \mathcal R^2 = \mathcal T^2 (Y_1+Y_2)/Y_0$.

**Terminal reflection.** A vessel at the edge of the network can be closed by a reflection coefficient between −1 and 1 [Kim and Tithof 2025, Section 6.2 Outlet Boundary Condition] or by a lumped circuit (cm2).

## 7. Wave separation and wave intensity

**In short.** A pressure sensor in an artery records waves from the heart and waves that come back, added together. Measuring the blood velocity at the same place makes it possible to split them, because a returning wave raises the pressure while it slows the blood. The split needs the local wave speed, and an error in that speed creates a returning wave that is not there. Wave intensity shows from which side the stronger wave is coming at each moment.

### Separation into forward and backward waves

Let $p$ and $U$ now be the departures from a reference state, measured at one position. For small waves they are sums of a forward and a backward part, $p = p_{\mathrm f} + p_{\mathrm b}$ and $\rho c\,U = p_{\mathrm f} - p_{\mathrm b}$. Solving for the parts gives $$
p_{\mathrm f} = \tfrac12\,(p + \rho c\,U), \qquad p_{\mathrm b} = \tfrac12\,(p - \rho c\,U) .
$$ Suppose that within one sampling interval the pressure rises by 100 Pa and the velocity by 0.01 m/s, with $c = 5$ m/s. Then $\rho c\,\mathrm dU = 53$ Pa, the forward part rises by 76.5 Pa, and the backward part by 23.5 Pa (ours).

### Wave intensity

Wave intensity is the product of the two increments, in W/m²: $$
\mathrm dI = \mathrm dp\,\mathrm dU = \mathrm dI_+ + \mathrm dI_-, \qquad
\mathrm dI_\pm = \pm\frac{(\mathrm dp \pm \rho c\,\mathrm dU)^2}{4\rho c} .
$$ The example gives 1.00 W/m², made up of 1.10 forward and −0.10 backward (ours). The two parts always sum to the net intensity [Broyd et al. 2017, 2.2. Wave intensity analysis: mathematical derivation]. A positive net value means that the forward wave dominates at that instant, and a negative value the backward wave [Broyd et al. 2017, 2.2. Wave intensity analysis: mathematical derivation]. The net value needs no wave speed [Broyd et al. 2017, 2.2. Wave intensity analysis: mathematical derivation] and is therefore more robust than its parts.

Each part can belong to a wave that raises the pressure (*compression*) or lowers it (*decompression*). The table lists the four cases (ours). For the two backward waves the same source states that compression decelerates the blood, and decompression accelerates it [Broyd et al. 2017, 3.2. Distal (‘myocardial’) originating waves].

| Wave                   | $\mathrm dp$ | $\mathrm dU$ | Effect on the blood | Example                                   |
|------------------------|----------|----------|---------------------|-------------------------------------------|
| Forward compression    | \+       | \+       | accelerates         | onset of ejection                         |
| Forward decompression  | −        | −        | decelerates         | end of ejection                           |
| Backward compression   | \+       | −        | decelerates         | reflection with $\mathcal R > 0$                  |
| Backward decompression | −        | \+       | accelerates         | reflection of a compression with $\mathcal R < 0$ |

### Dependence on the assumed wave speed

Let the separation use a speed $c(1+e)$ in place of the true $c$. The computed backward wave becomes $$
\left(1+\tfrac e2\right)p_{\mathrm b} - \tfrac e2\,p_{\mathrm f} \qquad\text{(ours)}.
$$ A speed that is 20% too high subtracts a tenth of the forward wave. With a true $\mathcal R$ of 0.10 and little delay between the two waves, the reflection almost disappears, and what remains is 0.01 of the forward wave. A speed that is 20% too low doubles it, to 0.19.

**Figure 5.** A synthetic record at a chosen distance upstream of a junction with a reflection of 0.22. The top panel shows the pressure and the true forward and backward waves. The middle panel shows the backward wave obtained with the assumed wave speed (solid) and the true one (dashed). The bottom panel shows the wave intensity per unit of time squared, separated with the same assumed speed, forward above and backward below zero. At 6 m/s, against a true speed of 5 m/s, the backward wave has a false negative part before the reflection arrives. *Try:* lower the assumed speed to 5 m/s, where the two curves coincide, and then to 4 m/s, where the false part changes sign. The record has one pulse, no friction, no noise, and one reflecting site.

#### Limits of interpretation (research level)

**Wave speed from the same record.** The *sum-of-squares* estimate $c = (1/\rho)\sqrt{\sum\mathrm dp^2/\sum\mathrm dU^2}$, with sums over the whole beat [Broyd et al. 2017, 2.2. Wave intensity analysis: mathematical derivation], obtains the speed from the same record. It is exact if the products of the forward and backward increments sum to zero, for instance when the two waves do not overlap in time (ours). For the synthetic pulse of Figure 5, with $\mathcal R = 0.22$ and a true speed of 5 m/s, the estimate is 7.5 m/s at 5 cm from the junction and 4.2 m/s at 44 cm (ours).

**Sampling interval.** $\mathrm dp$ and $\mathrm dU$ are increments over one sampling interval, so the magnitude depends on the sampling frequency [Broyd et al. 2017, 2.2. Wave intensity analysis: mathematical derivation]. Halving the interval divides each value by four. The unit stays the same, and for this reason the error is easily overlooked. The product of the time derivatives, $(\mathrm dp/\mathrm dt)(\mathrm dU/\mathrm dt)$ in W/(m²·s²), does not depend on the interval once it is short enough. The source gives its unit as W/(m²·s), which does not match the definition (ours).

**Timing.** Pressure and velocity must be aligned in time [Alastruey et al. 2023, 3.2.2. Wave intensity analysis], since a shift between them creates artificial waves. **Slow waves.** Products of derivatives stress the fast parts of the signal [Alastruey et al. 2023, 3.2.2. Wave intensity analysis]. In simulations with one-dimensional models the method identified the main waves that shape systole [Alastruey et al. 2023, 3.2.2. Wave intensity analysis], but it missed the contribution of reflections during diastole [Alastruey et al. 2023, 3.2.2. Wave intensity analysis]. **Location.** Separation gives the direction of a wave and not the place where it originated [Alastruey et al. 2023, 3.2.1. Forward- and backward-traveling waveforms].

**Validity of the model.** The water hammer relation rests on the one-dimensional equations. Before wave intensity is applied to a ventricle or another region without a dominant axis, the validity of the one-dimensional model has to be established [Shi et al. 2011, Applications of 1D models].

## 8. Accuracy and parameter values

**In short.** In large healthy arteries a one-dimensional model reproduces the pressure and flow of a full three-dimensional model to within a few per cent. Against experiments and people the errors are larger, and in the laboratory network the flow is reproduced less well than the pressure. The comparison with a full model tests only the simplified equations. The comparison with a person also tests the numbers put into the model, and many of those are copied from older models.

### Comparisons with other models and with measurements

A review collects the reported errors of one-dimensional models against four kinds of reference (Alastruey et al. 2023).

| Reference                            | Arteries                                         | Pressure error                             | Flow error                  |
|--------------------------------------|--------------------------------------------------|--------------------------------------------|-----------------------------|
| 3D model, four comparisons           | large healthy arteries                           | 1.2 to 2.1%                                | 2.1 to 5.0%                 |
| 3D model, one comparison             | with a stenosis or an aneurysm                   | 5.4%                                       | 7.3%                        |
| Laboratory network, two studies      | 37 arteries                                      | 2.5 and 4.0%                               | 10.8 and 25.6%              |
| Two other laboratory models          | 9 arteries, and the aorta alone                  | 10.0 and 5.0%                              | not given                   |
| Measurements in people, four studies | large arteries                                   | 6.0 (without the abdominal aorta) to 13.0% | 7.0 and 11.0% (two studies) |
| Measurements in animals, two studies | an aortic bypass, and the left coronary arteries | not given                                  | 4.2 and 16.7%               |

Relative errors of one-dimensional models, from all entries of the review that give a number for pressure or flow.

The review lists comparisons with 3D models of healthy arteries [Alastruey et al. 2023, A Different types of pulse waves], diseased vessels [Alastruey et al. 2023, A Different types of pulse waves], laboratory models [Alastruey et al. 2023, A Different types of pulse waves], people [Alastruey et al. 2023, A Different types of pulse waves], and animals [Alastruey et al. 2023, A Different types of pulse waves]. The errors are upper bounds [Alastruey et al. 2023, A Different types of pulse waves], and the studies use different error measures and sites. In the study of 94 human arteries the 6.0% excludes the abdominal aorta, where the error was 21% [Alastruey et al. 2023, A Different types of pulse waves].

Against a three-dimensional model with the same properties the errors are small, which supports the reduction itself. The stated scope is large arteries in a steady, repeating beat, in a person lying on the back, over one cycle [Alastruey et al. 2023, 2.1.3. Verification].

### Conditions of use

- **Wavelength long against the radius.** Satisfied in all large arteries at the heart rate.
- **Flow along one axis.** Violated behind a severe narrowing, in an aneurysm, and close to a sharp branch. Reduced models then rely on empirical relations, in particular for stenoses and aneurysms [Pegolotti et al. 2023, Section 1 Introduction], or the region needs three dimensions (cm5).
- **Blood slower than the wave.** Satisfied in arteries, but not always in veins close to collapse (details of §5).
- **Wall law valid over the range of pressure.** A linear wall is acceptable for small changes of radius. In the model of the silicone network the aortic diameter varied by less than 6.5% [Alastruey et al. 2011, Discussion]. With the survey’s values of §4 and a pulse pressure of 40 mmHg (a round value) the diameter of the living aorta would change by 7 to 10% (ours), where the laws of §3 already differ clearly.

### Parameter values

Most parameter values used here are assumed, copied from earlier models, or fitted to data of other studies. The details list their origin. The geometry of a network can be measured in a person. The stiffness of each segment usually cannot, and it enters every result of this lecture through $c$. cm9 treats the estimation of a stiffness that varies along a vessel, from the displacement of its wall.

#### Further comparisons (research level)

**Wall viscosity.** In the silicone network of §2, adding the viscosity of the wall lowered the errors from 3.0 to 2.5% for pressure and from 15.7 to 10.8% for flow [Alastruey et al. 2011, Results], mostly by damping the harmonics from the fifth upwards [Alastruey et al. 2011, Discussion].

**Rigid walls.** A second comparison found average errors of 1.8% for pressure and 3.4% for flow on 72 anatomical models [Pegolotti et al. 2023, Section 1 Introduction]. Its reference simulations had rigid walls, and the one-dimensional models were made correspondingly stiff [Pegolotti et al. 2023, Appendix A Details on one-dimensional models], so it tests pressure losses along and between vessels and not wave propagation.

#### Origin of each parameter (research level)

| Parameter                                          | Value used here       | Origin                                                                                     |
|----------------------------------------------------|-----------------------|--------------------------------------------------------------------------------------------|
| Density, viscosity                                 | 1060 kg/m³, 3.5 mPa·s | assumed in the sources (cm1)                                                               |
| Diameters, aorta and carotid                       | 32 mm, 8 mm           | adopted by the survey from a simulation study and from a paper on a laboratory model (cm1) |
| Wave speed, aorta                                  | 5 m/s                 | measured between carotid and femoral arteries at 20 years, reported second-hand            |
| Profile exponent $\zeta$                          | 2 or 9                | assumed, no measurement reported in the passages read                                      |
| Poisson’s ratio                                    | 0.5                   | assumed, incompressible tissue                                                             |
| $E$, $h$, and areas of benchmark vessels | §4 and §6             | copied from earlier model studies                                                          |
| $E(r_0)$ and $h(r_0)$                              | §4                    | fitted to data of other studies                                                            |
| Wall viscosity $\varphi$                            | 3.0 kPa·s             | measured on a sample of silicone, not in an artery                                         |

## 9. Summary and defaults

**In short.** A one-dimensional model follows the pulse along the arteries with three quantities: area, flow, and pressure. It needs an assumed velocity profile and a rule for the stretch of the wall. The stiffness of the wall sets the speed of the pulse. Branches and stiffer vessels send part of it back. Use such a model for the timing and shape of pressure and flow in large arteries, and not for the friction at the wall.

- **Profile.** $\alpha = 1$ with $K_R = 22\pi\nu$ is a common choice for large arteries. State both numbers, and do not interpret the wall shear stress as a prediction.
- **Tube law.** The linear-wall law for changes of radius of a few per cent. In the ascending aorta the change is larger, about 7 to 10% (§8). Use a law that stiffens there, or compare two laws and report the difference. Give the stiffness as the reference speed $c_0$, or as $\beta$ with its unit, and state at which pressure the reference area is taken.
- **Wave speed.** From the slope of the tube law, about 5 m/s in the aorta and 6 to 8 m/s in the carotid with the inputs of §4.
- **Junctions.** Conservation of flow, with continuity of total pressure. Static pressure is nearly equivalent at normal velocities. Quote a reflection coefficient together with its areas and speeds.
- **Wave separation.** Report the wave speed used and how the backward wave changes when it is varied by 20%. Give wave intensity with time derivatives, or state the sampling interval.

## 10. Open questions

- **Reflection at the aortic bifurcation.** How large it is in people, and how it changes with age. The sources used here contain no measurement. From their model parameters we compute values between −0.13 and +0.10 (§6).
- **Friction at acceptable cost.** The exact friction of one harmonic in a rigid tube is known (cm4), and no fixed profile gives it for the mean flow and all harmonics at once (§2). Which simpler closure is accurate enough, above all in medium-sized arteries, is not settled by the sources used here.
- **Errors of flow against errors of pressure.** Flow errors are several times larger than pressure errors in the laboratory network of §8. The shares of the wall law, the profile, and the terminal conditions are not separated. One of the two studies names the larger uncertainty of the flow measurements [Alastruey et al. 2011, Discussion] as one reason. Its two errors are also not directly comparable, because the pressure error is relative to the current pressure and the flow error to the largest flow [Alastruey et al. 2011, Error calculations].
- **Local stiffness in vivo.** Regional wave speeds average over arteries of different stiffness. Which measurements determine the stiffness of each segment is a question of identifiability (cm9).

## 11. Check yourself

1.  An artery becomes stiffer with age while its size stays the same. Does the pulse arrive at the wrist earlier or later, and does the blood itself arrive earlier?
2.  Why can a one-dimensional model not predict the wall shear stress in the way it predicts the pressure?
3.  Two papers give the stiffness of an artery as $\beta = 4.9\times10^6$ Pa/m and as $\beta = 613$ Pa·m. The area is 1.251 cm². Do they agree, and what is the wave speed?
4.  The two common iliac arteries together have an area ratio of 1.1 to the aorta. For which speed ratio is there no reflection? What happens to a compression wave if the iliac arteries are softer than that?
5.  A separation with an assumed speed of 6 m/s finds no backward wave near a junction. The true speed is 5 m/s. Is there a reflection, and how large is it?
6.  A pulse steepens in a tube with the linear-wall law. What happens in a tube with the neo-Hookean law of cm1, and why?

Answers

1.  The pulse arrives earlier, because the wave speed rises with stiffness. The blood does not, since the flow and the area set its speed (§4).
2.  The wall shear stress depends on the slope of the velocity at the wall, which the averaged equations do not contain, so it is computed from the assumed profile. The pressure follows from the balance laws and the tube law (§2).
3.  They agree. The first contains the factor $1/A_0$: $613/1.251\times10^{-4} = 4.9\times10^6$ Pa/m. The speed is $c_0 = 5.1$ m/s (§3).
4.  For a speed ratio of 1.1. With softer iliac arteries the speed ratio is lower, the daughters accept more flow, and a compression wave returns as a decompression wave, which lowers the pressure upstream (§6).
5.  With $e = 0.2$ the computed backward wave is $1.1\,p_{\mathrm b} - 0.1\,p_{\mathrm f}$. It vanishes for $p_{\mathrm b} = 0.091\,p_{\mathrm f}$, so there is a reflection of about 0.09 (§7).
6.  The front keeps its shape. The local speed falls as the tube widens, by exactly the amount by which the moving blood carries the wave forward, so $U + c = c_0$ at every point of the pulse (§5).

## References

- Acosta et al. 2014. Numerical method of characteristics for one-dimensional blood flow. https://arxiv.org/abs/1411.5574
- Alastruey et al. 2011. Pulse wave propagation in a model human arterial network: Assessment of 1-D visco-elastic simulations against in vitro measurements. https://doi.org/10.1016/j.jbiomech.2011.05.041
- Alastruey et al. 2023. REVIEW. https://ris.utwente.nl/ws/files/307824789/ajpheart.00705.2022.pdf
- Blood flow lecture notes, Warsaw 2005. 6 LECTURE NOTES. http://bluebox.ippt.pan.pl/~tkowale/bf2005/bf2005_book.pdf
- Broyd et al. 2017. Wave intensity analysis and its application to the coronary circulation. https://pmc.ncbi.nlm.nih.gov/articles/PMC5621714/
- Du et al. 2015. Outflow Boundary Conditions for Blood Flow in Arterial Trees. https://pmc.ncbi.nlm.nih.gov/articles/PMC4441455/
- Epstein et al. 2015. Reducing the number of parameters in 1D arterial blood flow modeling: less is more for patient-specific simulations. https://pmc.ncbi.nlm.nih.gov/articles/PMC4491523/
- Kim and Tithof 2025. One-dimensional modeling of blood flow: A comprehensive yet concise review. https://arxiv.org/abs/2508.18484
- Mercuri 2019, thesis. TUNING OF BOUNDARY CONDITIONS PARAMETERS FOR HEMODYNAMICS SIMULATION USING PATIENT DATA. https://etheses.whiterose.ac.uk/id/eprint/27193/1/Mercuri_Massimiliano_Thesis.pdf
- Müller et al. 2023. An anatomically detailed arterial-venous network model. Cerebral and coronary circulation. https://www.frontiersin.org/articles/10.3389/fphys.2023.1162391/pdf
- Pegolotti et al. 2023. Learning Reduced-Order Models for Cardiovascular Simulations with Graph Neural Networks. https://arxiv.org/abs/2303.07310
- Shi et al. 2011. Review of Zero-D and 1-D Models of Blood Flow in the Cardiovascular System. https://pmc.ncbi.nlm.nih.gov/articles/PMC3103466/
- Westerhof et al. 2020. Pressure and Flow Relations in the Systemic Arterial Tree Throughout Development From Newborn to Adult. https://pmc.ncbi.nlm.nih.gov/articles/PMC7248228/
- Williamson et al. 2024. Literature Survey for In-Vivo Reynolds and Womersley Numbers of Various Arteries and Implications for Compliant In-Vitro Modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC11319390/
- Čanić et al. 2006. MODELING VISCOELASTIC BEHAVIOR OF ARTERIAL WALLS AND THEIR INTERACTION WITH PULSATILE BLOOD FLOW∗. https://www.math.uh.edu/~canic/hemodynamics/SIAPviscoelastic.pdf
