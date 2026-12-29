# Three-dimensional blood flow and fluid-structure interaction

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm5-flow-and-fsi/ · Version 0.8 (2026-12-29) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. This lecture builds on cm1, cm2, and cm4.*

## Introduction

Simpler models of the circulation give up detail in exchange for speed. A lumped model keeps pressure and flow at a few points, and a one-dimensional model keeps their change along a vessel. The exact solutions for a tube keep the velocity profile but allow no bends, branches, or narrowings. A three-dimensional simulation has none of these limits. In return it needs a geometry, a condition on every cut surface, a decision about the wall, and far more computing time.

Two quantities motivate most of these simulations: the wall shear stress $\tau_w$, which is the friction of the blood on the vessel wall, and the pressure lost across a narrowing. Both are used in clinical arguments, for example about which aneurysm will rupture or which narrowing needs treatment. This lecture asks what a three-dimensional model adds to the simpler ones, when its wall must move, and how far the two quantities can be trusted.

The running example is the common carotid artery, with a diameter of 8 mm at rest [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’] and a surveyed peak Reynolds number of 556 to 716 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’]. A second example is a straight tube of carotid size, 6 mm wide and 126 mm long, for which simulations with a rigid and with a moving wall have been published (Figueroa et al. 2006).

**Overview.** §1 states the problem and its boundary conditions. §2 treats the wall shear stress, §3 the pressure in a narrowing, and §4 failures at an outlet where blood flows back. §5 lets the wall move, §6 couples it to the flow, and §7 states when it must move. §8 summarises native heart valves, and §9 collects parameters.

**Related lectures.** cm1 introduces the equations of flow and wall, and cm4 the exact tube solutions. Outlet circuits are treated in cm2 and cm7, tube laws and wave speed in cm3, numerical methods in cm8, and verification and validation in cm10. M1 and M2 give the mathematical and numerical background. pn5 treats the uncertainty of learned models.

## Background

This section collects terms that the lecture uses without further explanation. Its statements are standard background, not read for this lecture, unless a source is given.

**Traction.** A fluid pushes and drags on any surface it touches. In blood of constant viscosity $\mu$ the stress is $\boldsymbol\sigma = -p\boldsymbol I + \mu(\nabla\boldsymbol u + \nabla\boldsymbol u^{\mathsf T})$ (cm1), with the pressure $p$, the velocity $\boldsymbol u$, and the unit matrix $\boldsymbol I$. The force per unit area on a surface is the traction $\boldsymbol\sigma\boldsymbol n$, with $\boldsymbol n$ the unit vector perpendicular to it, here pointing out of the fluid. Its part along $\boldsymbol n$ is approximately the pressure, and its part along the wall is the friction $\tau_w$. In steady flow through a straight tube of diameter $D$ at mean speed $U$ it is $8\mu U/D$ (cm4).

**Dynamic pressure.** Blood of density $\rho$ that moves at speed $U$ carries the kinetic energy $\tfrac12\rho U^2$ per unit volume, which has the unit of a pressure. At 1 m/s it is 4.0 mmHg. In steady flow with little friction, a fluid that speeds up loses as much pressure as it gains in $\tfrac12\rho U^2$ (Bernoulli’s equation).

**Separation and secondary flow.** Where the pressure rises along the flow, for example behind a narrowing, the slow layer at the wall can turn back. The main stream then leaves the wall as a jet (separation), and blood circulates beside it (recirculation). Motion across the vessel, for example in a bend, is called secondary flow.

**Transition.** Flow in a smooth vessel is orderly (laminar) at a low Reynolds number $\mathrm{Re} = UD/\nu$, with $\nu = \mu/\rho$. Behind a narrowing the jet can become unstable at values at which the open vessel is still laminar. Flow that is irregular in space and time but not fully turbulent is called transitional.

**Wall inertia and stiffness.** A patch of a thin wall with density $\rho_s$ and thickness $h$ has the mass $\rho_s h$ per unit area. For the simulated carotid tube this is 1.0 g/cm³ times 0.03 cm [Figueroa et al. 2006, 3.1. Flow in an idealized model of the common carotid artery], or 0.30 kg/m². Its stiffness $k$ is the pressure needed per unit of radial displacement.

## 1. The three-dimensional problem and its boundary conditions

**In short.** The equations of flow are the same in every vessel. The result of a simulation depends on the shape of the vessel and on what is assumed where the model is cut from the body: at the inlet, at the wall, and at the outlets. These assumptions are often borrowed from other people and not measured in the patient. When 26 teams simulated the same aneurysms from the same images, their inflows differed much more than their vessel diameters.

### The equations

With constant viscosity, velocity $\boldsymbol u$, and pressure $p$, blood in a vessel obeys the incompressible Navier–Stokes equations (cm1)

$$
\rho\left(\frac{\partial \boldsymbol u}{\partial t} + (\boldsymbol u\cdot\nabla)\boldsymbol u\right) = -\nabla p + \mu\,\Delta\boldsymbol u, \qquad \nabla\cdot\boldsymbol u = 0.
$$

In the straight tube of cm4 the term $(\boldsymbol u\cdot\nabla)\boldsymbol u$ vanishes. In a real vessel it produces what the simpler models cannot show: secondary flow in a bend, separation and jets behind a narrowing or at a branch, and transition. A one-dimensional model replaces these effects by an assumed profile and by empirical losses (cm3).

The equations contain only the gradient of the pressure. If the wall is rigid, adding the same constant to the pressure at every outlet changes no velocity and no wall shear stress. The wall shear stress can therefore be correct at a wrong blood pressure. This does not hold for a moving wall, because the pressure sets its diameter.

### What has to be supplied

| Boundary | Usual condition                                       | Where the values come from                                                                                                                                                                                                                                                   | What it decides                                 |
|----------|-------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------|
| Inlet    | Velocity profile over time                            | Flow rate from ultrasound or magnetic resonance imaging [Ramazanli et al. 2025, 3. Modeling Boundary Conditions in Fluid Domain], or published means. Profile usually flat, parabolic, or Womersley [Ramazanli et al. 2025, 3. Modeling Boundary Conditions in Fluid Domain] | Level of the wall shear stress                  |
| Wall     | Fluid at rest (rigid), or moving with the wall (§5)   | Typically rigid [Colebank et al. 2024, Fluid Mechanics Models]. A moving wall needs stiffness and thickness                                                                                                                                                                  | Waves, storage, pulse pressure                  |
| Outlet   | Traction: zero, a resistance, or a circuit (cm2, cm7) | Pressure inside the vessel requires a catheter [Ramazanli et al. 2025, 3. Modeling Boundary Conditions in Fluid Domain]                                                                                                                                                      | Division of flow among branches, pressure level |

Conditions at the boundaries of a vessel model. The statements on measurement come from a review of models of abdominal aortic aneurysms (Ramazanli et al. 2025).

### How much the choices matter

An international challenge gave the same medical images of five aneurysms of the middle cerebral artery to 26 teams and left all other choices to them (Valen-Sendstad et al. 2018). All teams assumed rigid walls [Valen-Sendstad et al. 2018, Team, Solver, and Segmentation Variability]. Most set zero pressure at every outlet [Valen-Sendstad et al. 2018, Inflow and Outflow Variability], and just over half [Valen-Sendstad et al. 2018, Inflow and Outflow Variability] computed steady flow. The paper reports the spread as a coefficient of dispersion [Valen-Sendstad et al. 2018, Statistical Analysis], which is $(Q_3 - Q_1)/(Q_3 + Q_1)$ for the quartiles $Q_1$ and $Q_3$. At 23% the upper quartile is 1.6 times the lower one (ours).

| Quantity                                 | Median    | Middle half of the submissions                                                             | Dispersion |
|------------------------------------------|-----------|--------------------------------------------------------------------------------------------|------------|
| Diameter of the parent artery            | 2.45 mm   | 2.40 to 2.56 mm [Valen-Sendstad et al. 2018, Team, Solver, and Segmentation Variability]   | 3.4%       |
| Flow rate                                | 2.40 mL/s | 1.82 to 2.91 mL/s [Valen-Sendstad et al. 2018, Team, Solver, and Segmentation Variability] | 23%        |
| Wall shear stress, parent artery         | 8.29 Pa   | 4.50 to 12.2 Pa [Valen-Sendstad et al. 2018, Team, Solver, and Segmentation Variability]   | 46%        |
| Average wall shear stress, aneurysm      | 4.57 Pa   | 2.24 to 6.31 Pa [Valen-Sendstad et al. 2018, Wall Shear Stress Variability]                | 48%        |
| The same, divided by the parent artery’s | 0.561     | 0.405 to 0.583 [Valen-Sendstad et al. 2018, Wall Shear Stress Variability]                 | 18%        |

Spread among the submissions to the 2015 aneurysm challenge, simulated values (Valen-Sendstad et al. 2018). Each submission is first averaged over the five aneurysms, so the spread for a single aneurysm can be larger.

The diameters agree closely and the wall shear stresses do not. The authors attribute the spread to segmentation, boundary conditions, and simulation strategy together [Valen-Sendstad et al. 2018, Summary of Key Findings]. Even small differences in shape matter. Two segmentations of the same images by one experienced team, which also differed in the outflow branches [Valen-Sendstad et al. 2018, Intra-team Variability], gave average wall shear stresses that differed by 42%, and by 4% after division by the value of the parent artery [Valen-Sendstad et al. 2018, Intra-team Variability]. For a second team the wall shear stress in the aneurysms hardly differed [Valen-Sendstad et al. 2018, Intra-team Variability], except for the area on which it is low. The division removes part of the spread, because a wrong flow rate changes both values in the same direction. No value was compared with a measurement, so the challenge shows how far predictions agree and not how accurate they are.

## 2. Wall shear stress over the cycle

**In short.** The friction of the blood on the wall changes during every heartbeat, in strength and sometimes in direction. Three numbers are commonly used to summarise it: an average strength, a measure of how much the direction changes, and a combination of both. The third follows from the first two, and none of them records when or how fast the changes occur. Studies of aneurysms have linked low and also high friction to rupture. Most of them compared vessels that had ruptured already, so they show an association and not a prediction.

### Three indices

At one point of the wall, $\boldsymbol\tau_w(t)$ is a vector that lies in the plane of the wall. Let an overline denote the average over one heartbeat. The usual indices are the time-averaged wall shear stress (TAWSS), the oscillatory shear index (OSI), and the relative residence time (RRT):

$$
\mathrm{TAWSS} = \overline{|\boldsymbol\tau_w|}, \qquad \mathrm{OSI} = \frac12\left(1 - \frac{|\overline{\boldsymbol\tau_w}|}{\overline{|\boldsymbol\tau_w|}}\right), \qquad \mathrm{RRT} = \frac{1}{(1 - 2\,\mathrm{OSI})\,\mathrm{TAWSS}}.
$$

TAWSS averages the strength and ignores direction. OSI compares the strength of the average vector with the average strength. It is 0 if the direction never changes and 0.5 if the vector averages to zero. Inserting the second definition into the third gives

$$
\mathrm{RRT} = \frac{1}{|\overline{\boldsymbol\tau_w}|}.
$$

RRT is undefined if the average vector is zero. The three indices contain two independent numbers, $\overline{|\boldsymbol\tau_w|}$ and $|\overline{\boldsymbol\tau_w}|$. A study that reports an effect of RRT beside TAWSS and OSI has not found a third mechanism. The name comes from the argument that shear stress and OSI together reflect the residence time of blood near the wall [Xiang et al. 2011, Hemodynamic Parameters Calculation, ‘Relative Residence Time (RRT)’]. RRT is nevertheless a measure of the wall shear stress, with the unit 1/Pa, and not a computed time. The time that blood spends in a region needs a transport equation.

### A worked example of what each index misses

Consider four invented signals with the frequency of the heartbeat. The first component points along the vessel, the second across it.

| Signal (Pa)           | TAWSS | OSI  | RRT  | Peak | What is missed               |
|-----------------------|-------|------|------|------|------------------------------|
| A. $(1,\ 0)$, constant  | 1.00  | 0    | 1.00 | 1.00 |                              |
| B. $(1 + \sin\omega t,\ 0)$, pulsating | 1.00  | 0    | 1.00 | 2.00 | The pulsation and the peak   |
| C. Reversing, $(0.25 + \sin\omega t,\ 0)$ | 0.66  | 0.31 | 4.0  | 1.25 |                              |
| D. Swinging, $(0.25,\ 0.924\sin\omega t)$  | 0.66  | 0.31 | 4.0  | 0.96 | That the flow never reverses |

Cycle indices of four signals. Computed values are ours.

A and B have identical indices although B doubles its value in every beat. So have C and D, although C reverses along the vessel for 42% of the cycle and D only swings from side to side. A signal that is played backwards or at another speed keeps its indices as well.

**Figure 1.** The three indices are different readings of two lengths: the average length of the wall shear vector, and the length of the average vector. *Try:* keep the steady part at 0.25 Pa, set the amplitude along the vessel to 0 and the amplitude across it to 0.92 Pa. The path on the left is different from the start, and the indices agree to within 0.01. One harmonic is shown. Real signals contain several, and their path is not a straight line.

### What wall reversal says about the flow

Suppose the flow through the carotid varies as $1 + a\cos\omega t$ times its mean. With a parabolic profile at every instant, the wall shear stress would reverse only together with the flow, for $a > 1$. The exact solution of cm4 multiplies the oscillating part by 1.80 at this Womersley number. The wall shear stress then reverses for $1.80\,a > 1$, that is, $a > 0.56$ (ours, one harmonic, straight rigid tube, flow held). A non-zero OSI can therefore occur in a straight artery without separated flow.

Whether it does depends on the whole waveform and not only on the ratio of peak to mean. Two carotid flows used in or computed by models have ratios of 1.42, from 368 and 521 mL/min [Mancini et al. 2019, Methods], and 1.65, from 6.514 and 10.76 mL/s [Blood flow lecture notes, Warsaw 2005, 3. Results]. We computed the wall shear stress of these two flows for three invented waveforms each (cm4). At 1.42 it never reverses. At 1.65 it reverses during 0 to 18% of the cycle, depending on the waveform, with an OSI of at most 0.02 (ours). cm4 discusses larger ratios, at which the reversal lasts longer. The threshold shows that reversal without separation is possible, but it cannot be applied to the peak of a measured flow.

### What has been found in aneurysms

In the following two studies the vessel shape came from images of patients, the walls were rigid, and the wall shear stress was computed.

|                               | Study 1 (Xiang et al. 2011)                                                                                                                                                                                                                          | Study 2 (Evju et al. 2017)                                                                                         |
|-------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| In whom                       | 119 intracranial aneurysms, 38 ruptured [Xiang et al. 2011, Methods]                                                                                                                                                                                 | 38 aneurysms [Evju et al. 2017, Results] of the middle cerebral artery, 13 ruptured [Evju et al. 2017, Discussion] |
| Inflow                        | Published mean flow rates [Xiang et al. 2011, Computational Fluid Dynamics Modeling], waveform from one healthy subject [Xiang et al. 2011, Computational Fluid Dynamics Modeling]                                                                   | Womersley profile scaled with the area of the section [Evju et al. 2017, Methods]                                  |
| Average wall shear stress     | 0.33 in ruptured, 0.68 in unruptured [Xiang et al. 2011, Differences between ruptured and unruptured groups from univariate analyses, ‘Table 2’], relative to the parent vessel                                                                      | No significant difference                                                                                          |
| OSI                           | 0.016 and 0.0035 [Xiang et al. 2011, Differences between ruptured and unruptured groups from univariate analyses, ‘Table 2’]                                                                                                                         | No significant difference                                                                                          |
| Best separation of the groups | Area under the curve 0.85 for shear stress and OSI [Xiang et al. 2011, Results], 0.83 for the size ratio [Xiang et al. 2011, Results], difference not significant [Xiang et al. 2011, Multivariate logistic regression on the significant variables] | All shape indices [Evju et al. 2017, Results], and one flow index [Evju et al. 2017, Results]                      |

Two retrospective studies of aneurysm rupture. The area under the curve is the probability that a randomly chosen ruptured aneurysm ranks above a randomly chosen unruptured one.

The evidence does not point in one direction. Large studies have associated both low and high wall shear stress [Valen-Sendstad et al. 2018, Introduction] with rupture. Two reasons have been proposed. Low and high values may damage the wall by different routes [Xiang et al. 2011, Hemodynamic Measures], or the studies may differ in their assumptions and definitions [Valen-Sendstad et al. 2018, Introduction]. The second study is small, which its authors name as a possible reason for the missing significance [Evju et al. 2017, Discussion], and a missing significance does not show that there is no difference.

Both studies are retrospective [Evju et al. 2017, Discussion], and rupture may itself change the shape [Evju et al. 2017, Discussion]. They separate ruptured from unruptured aneurysms, and show neither that wall shear stress predicts a future rupture nor that it causes one.

### Which values depend most on the mesh

In the second study the velocity field changed by less than 1.2% [Evju et al. 2017, Results] from a coarse to a fine mesh. The quantities at the wall were more sensitive. In five cases [Evju et al. 2017, Methods] and between the two finest of four meshes, the average wall shear stress still varied by up to 5% [Evju et al. 2017, Results], its maximum and OSI by up to 12% [Evju et al. 2017, Results], and its gradients in space by up to 40% [Evju et al. 2017, Results]. The authors add that the shape of the wall also changed slightly with the mesh [Evju et al. 2017, Discussion], which may contribute. A converged velocity therefore does not imply a converged wall index. In the comparison of the groups, no index gained or lost significance with the mesh [Evju et al. 2017, Results]. For a single patient the differences can matter.

#### Further results of the first study (research level)

Adding the flow indices to the shape raised the area under the curve from 0.83 to 0.89 [Xiang et al. 2011, Results], which was not significant [Xiang et al. 2011, Multivariate logistic regression on the significant variables].

The authors of the first study note that an earlier one found the peak value higher in ruptured aneurysms, 188 against 118 dyn/cm² [Xiang et al. 2011, Hemodynamic Measures], which is 18.8 against 11.8 Pa. The type of aneurysm alone does not explain the contradiction. They repeated the analysis for their 49 aneurysms at branchings [Xiang et al. 2011, Hemodynamic Measures], the type of the earlier study, and again found lower peak values in the ruptured ones [Xiang et al. 2011, Hemodynamic Measures].

#### Averages of an index (research level)

In the first study the mean RRT of the ruptured group is 7.52 [Xiang et al. 2011, Differences between ruptured and unruptured groups from univariate analyses, ‘Table 2’]. Inserting the group means of the other two indices, 0.33 and 0.016, into the formula gives 3.1 (ours, in units of the inverse parent-vessel stress). The two numbers need not agree. RRT is the inverse of a quantity that can be close to zero, so a few points or patients with a very small average vector dominate its mean, and the standard deviation exceeds the mean. Its median or the distribution of $|\overline{\boldsymbol\tau_w}|$ itself is easier to interpret.

For a signal along one line, $\tau_0 + \tau_1\sin\omega t$ with $\tau_0 \ge 0$, $\tau_1 > 0$, and $r = \tau_0/\tau_1 < 1$, the averages have a closed form (ours): $|\overline{\boldsymbol\tau_w}| = \tau_0$ and

$$
\overline{|\boldsymbol\tau_w|} = \frac{2\tau_1}{\pi}\left(\sqrt{1 - r^2} + r\arcsin r\right).
$$

For $r \ge 1$ the signal never reverses, $\overline{|\boldsymbol\tau_w|} = \tau_0$, and OSI is zero whatever the amplitude.

## 3. Flow through a stenosis

**In short.** Blood speeds up in a narrowing, and its pressure falls there. Behind the narrowing the jet slows down and part of the pressure returns. The rest is lost to irregular motion and friction. A pressure difference therefore depends on where it is measured: the drop to the narrowest point is larger than the lasting loss. Ultrasound sees the fast jet and reports the first, and a catheter placed further downstream reports the second. Simple formulas explain this pattern. In the example of this section they gave only about half of the simulated drop to the narrowest point.

### Two pressure differences

Take a carotid with a section-mean speed of $U = 0.3$ m/s that loses half of its diameter. Its open area falls to a quarter, so the speed in the throat is 1.2 m/s. By Bernoulli’s equation the pressure falls by 5.4 mmHg on the way to the throat. Behind it the jet mixes with the slower blood and fills the vessel again. Of the drop 40% returns, and 3.2 mmHg do not (ours).

In general, let the throat have the share $m$ of the open area, so that its speed is $U_t = U/m$. The drop to the throat and the net loss far downstream are

$$
\Delta p_{\mathrm{throat}} = \tfrac12\rho\,(U_t^2 - U^2), \qquad \Delta p_{\mathrm{net}} = \tfrac12\rho\,(U_t - U)^2.
$$

The second formula follows from the balance of momentum while the jet fills the vessel (standard background, derivation in the details on the net loss). The recovered share of the drop is

$$
\frac{\Delta p_{\mathrm{throat}} - \Delta p_{\mathrm{net}}}{\Delta p_{\mathrm{throat}}} = \frac{2m}{1 + m}.
$$

It is 40% for half the diameter and 11% for a stenosis that removes 76% of the diameter. These formulas assume steady flow, flat profiles, a jet that is no narrower than the throat, complete mixing, and no wall friction.

**Figure 2.** Pressure falls to the throat and only partly returns. *Try:* raise the lost diameter from 50% to 70% at a speed of 0.3 m/s. The drop grows from 5.4 to 44 mmHg and the recovered share falls from 40% to 17%. The two levels are computed from the formulas above, and the curve between them is drawn. Wall friction is left out.

### A check against a simulation

The carotid tube was also simulated with a narrowing of 75% of the area, 0.3 cm wide at the throat [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery], with pulsating flow and a moving wall. Its plots show a largest inflow of about 13.6 mL/s (our reading), or a mean speed of 0.48 m/s in the open tube and 1.92 m/s in the throat.

| Largest pressure difference, around peak systole | Formula (ours) | Simulation                                                                                         |
|--------------------------------------------------|----------------|----------------------------------------------------------------------------------------------------|
| Inlet to throat                                  | 13.8 mmHg      | about 30 mmHg [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery] |
| 1.5 cm upstream to 1.5 cm downstream             | 8.3 mmHg       | 15.72 mmHg [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery]    |
| Inlet to outlet                                  | 8.3 mmHg       | 13.20 mmHg [Figueroa et al. 2006, 3.2. Flow in an idealized model of a stenosed carotid artery]    |

Formulas of this section against one published simulation.

The formulas are evaluated at the largest flow. The simulated values are the largest over the beat, which need not occur at the same instant. In every row the formula is too low, by a factor of 1.6 to 2.2. It leaves out wall friction, the contraction of the jet, the uneven velocity profile, and the acceleration of the blood, and the paper does not separate these effects. The simulated recovery is also incomplete 1.5 cm behind the throat, since the drop to the outlet is smaller. Here the formulas give no more than the order of magnitude. cm10 compares simple models and the full steady equations for the same case.

### Comparison with measurements

In a laboratory model of one asymmetric narrowing, with water as the fluid [Gamilov et al. 2026, Validation of the synthetic database], a rigid three-dimensional simulation of steady flow differed from the measured pressure drops by 3.55% on average [Gamilov et al. 2026, Validation of the synthetic database].

In patients with a coarctation, a narrowing of the aorta present from birth, the results are mixed. In a study of 13 patients, with rigid walls and steady flow at peak systole, the computed and the measured pressure difference differed on average by −0.5 ± 3.3 mmHg before the treatment [Goubergrits et al. 2015 (abstract), ¶4] and 3.0 ± 2.9 mmHg after it [Goubergrits et al. 2015 (abstract), ¶4] (mean and standard deviation). We hold the abstract of this study, which does not say which value was subtracted from which. A later thesis studied 11 patients. For these, with a moving wall, even the definition of the pressure difference that agreed best had a mean difference of −9 mmHg, with limits of −28 and +10 mmHg [Mercuri 2019, thesis, Section 6.3.2 Pressure gradients]. cm10 discusses the laboratory model and the thesis further.

### The clinical rule and the recovered pressure

Ultrasound measures the speed $V$ of the jet. The common clinical rule converts it into a pressure difference of $4V^2$, in mmHg with $V$ in m/s. This is Bernoulli’s equation with $\tfrac12\rho = 3.98$ mmHg per (m/s)² and the upstream speed neglected (ours). It estimates the drop to the throat. With the mean throat speed of the simulated stenosis, 1.92 m/s, it gives 14.8 mmHg, 1.8 times the net loss of the formula. In coarctation the rule overestimated the catheter value by 41% [Mercuri 2019, thesis, Section 1.5 Assessment of aortic coarctationwithanumericalmodel] in an earlier study that the thesis reports. The thesis names the return of pressure behind the narrowing [Mercuri 2019, thesis, Section 1.5 Assessment of aortic coarctationwithanumericalmodel] as one of several causes.

This return is called pressure recovery. It separates the readings of ultrasound and catheter at narrowed heart valves as well (details on narrowed valves).

### Transition behind the throat

Between a few hundred and about two thousand, the Reynolds number decides whether the jet stays laminar, and so do small irregularities of the shape (cm4). A detailed simulation of one patient’s carotid, with a narrowing of 76% of the diameter [Mancini et al. 2019, Methods] by the NASCET method, which compares the throat with the healthy artery beyond it, found irregular flow behind the throat for a constant inflow equal to the systolic peak. It became laminar again further downstream [Mancini et al. 2019, General Flow Features]. The narrowing is not the only cause. Because of the branching and the curvature, the flow was unstable already upstream of it [Mancini et al. 2019, General Flow Features]. The fluid was water, which makes the Reynolds number 3.3 times that of blood in the living artery [Mancini et al. 2019, Discussion], and the authors expect the irregular motion to be weaker in the patient [Mancini et al. 2019, Discussion]. The constant flow of 520 mL/min has Re = 1380 [Mancini et al. 2019, Methods]. In blood the same flow has Re = 418 (ours).

#### The net loss (research level)

The formula is a momentum balance (standard background). Immediately behind the throat, the pressure on the whole section is taken as that of the jet. While the jet fills the vessel its momentum flux falls by $\rho U(U_t - U)$ per unit of the full area, and the pressure rises by the same amount. The net loss is the first drop minus this recovery:

$$
\tfrac12\rho\,(U_t^2 - U^2) - \rho U(U_t - U) = \tfrac12\rho\,(U_t - U)^2 .
$$

#### A second study of coarctation (research level)

The thesis reports another earlier study, of five patients with rigid walls and pulsating flow. Its error was −4.2 ± 4.9 mmHg at rest and −4.4 ± 21.9 mmHg under stress [Mercuri 2019, thesis, Section 1.5 Assessment of aortic coarctationwithanumericalmodel]. The average error is similar in both states, but it scatters far more under stress. We know this study only from the thesis.

#### Mesh and subgrid models behind the throat (research level)

In the carotid simulation with water, meshes of 0.2, 2, and 6 million elements differed from the two finest, of 22 and 50 million [Mancini et al. 2019, Spatial Refinement Study]. A large eddy simulation uses a coarser mesh and represents the unresolved motions by an added, subgrid viscosity. Such models missed the fast fluctuations at constant peak flow [Mancini et al. 2019, Discussion] and reproduced them in pulsatile flow [Mancini et al. 2019, Discussion]. Wall shear stress was not studied. From another study the authors report that its time average was relatively insensitive to the solution strategy, whereas OSI changed significantly [Mancini et al. 2019, Discussion].

#### Narrowed valves (research level)

Ultrasound reflects the jet behind a narrowed valve, while a catheter reading after pressure recovery gives the net gradient, and a larger apparent opening [Systemic hypertension and aortic stenosis, study in 24 pigs, Data analysis].

The energy loss coefficient takes the recovered pressure into account. It replaces the opening area $A_{\mathrm{E}}$ found by ultrasound by $A_{\mathrm{E}}A/(A - A_{\mathrm{E}})$, where $A$ is the area of the aorta downstream (ours, obtained by setting the net loss equal to that of an opening without recovery). A teaching text for cardiologists gives the same formula [Aortic stenosis, Pressure recovery and energy loss]. An opening of 1.0 cm² counts as 1.14 cm² in an aorta 32 mm wide and as 1.47 cm² in one 20 mm wide. According to the same text, recovery matters mainly below 30 mm [Aortic stenosis, Pressure recovery and energy loss].

A narrowing can also change with the blood pressure. In 24 pigs with a band around the aorta above the valve [Systemic hypertension and aortic stenosis, study in 24 pigs, Abstract], induced hypertension lowered the largest catheter gradient (the pressure difference measured by catheter) by 40% on average [Systemic hypertension and aortic stenosis, study in 24 pigs, Abstract]. The calculated opening grew by 29% [Systemic hypertension and aortic stenosis, study in 24 pigs, Abstract], and the calculated wall stress of the ventricle rose by 43% [Systemic hypertension and aortic stenosis, study in 24 pigs, Abstract]. In the statistical analysis of the authors, the largest and the mean gradient depended only on the opening, corrected for recovery, and on the flow [Systemic hypertension and aortic stenosis, study in 24 pigs, Abstract]. The difference between the two pressure peaks also depended on the compliance of the arteries [Systemic hypertension and aortic stenosis, study in 24 pigs, Abstract]. The smaller gradient did not mean a smaller load on the heart. The authors caution that the animal model does not necessarily reflect all conditions in patients [Systemic hypertension and aortic stenosis, study in 24 pigs, Study limitations].

#### Shape and severity (research level)

Severity is quoted as a share of the diameter or of the area. Half of the diameter is 75% of the area, and 76% of the diameter is 94% of the area in a round vessel (ours). Since the net loss grows as $(1/m - 1)^2$, confusing the two changes the predicted loss by a large factor: $m = 0.25$ gives $9\cdot\tfrac12\rho U^2$, and $m = 0.058$ gives about $268\cdot\tfrac12\rho U^2$ at the same inflow. At such severities, however, the inflow will not stay the same, because the blood takes other routes.

Severity alone does not fix the loss. The authors of 1620 simulated narrowings in a rigid vessel of 3 mm diameter varied the length, the Reynolds number, and the asymmetry as well. They state, citing an earlier study, that asymmetry has a significant effect on the pressure drop [Gamilov et al. 2026, Synthetic database of pressure drops across stenoses]. In coronary models the uncertainty of the geometry and of the boundary conditions can pass directly into the predicted pressure drop [Zhu et al. 2026, Full-order CFD].

## 4. Outlets and backflow

**In short.** A simulation ends at a cut surface where the vessel continues in reality. Blood can flow back through this surface during part of the heartbeat, at least near the wall. The equations then need to know what the returning blood brings with it, and the usual condition does not say. The simulation can gain energy from nothing and fail. A correction at the outlet prevents this. It is a numerical device and changes the flow close to the outlet.

### Inflow at an outlet

The usual outlet condition prescribes the traction, for example $\boldsymbol\sigma\boldsymbol n = -p_o\boldsymbol n$ with an outlet pressure $p_o$ from a circuit (cm2, cm7). If blood enters, it carries a momentum and a kinetic energy that this condition does not limit.

Backflow does not need a reversal of the whole flow. As in §2, the blood near the wall of the carotid turns back for a flow amplitude above 0.56 times the mean. At an amplitude of 0.8 of a single harmonic the total flow is always directed outwards, yet blood enters through a ring at the wall during 26% of the cycle, at most at 3% of the mean flow rate (ours, exact tube profile). It brings in about a thousandth of the energy that the friction of the mean flow dissipates within one diameter of the vessel (ours), which is unlikely to cause trouble. At an amplitude of 1.5, at which the net flow reverses, the two are equally large. Behind a narrowing or an aneurysm, vortices that reach the outlet cause much stronger inflow.

### The energy argument

Multiplying the momentum equation by $\boldsymbol u$ and integrating over the vessel gives the balance of kinetic energy. Since $\nabla\cdot\boldsymbol u = 0$, the transport term becomes a divergence, $\nabla\cdot(\tfrac12\rho|\boldsymbol u|^2\boldsymbol u)$, and its integral a flux of kinetic energy through the surface. An outlet contributes the rate

$$
-\int_{\mathrm{outlet}} \tfrac12\rho\,|\boldsymbol u|^2\,(\boldsymbol u\cdot\boldsymbol n)\,\mathrm dA .
$$

Where blood leaves, $\boldsymbol u\cdot\boldsymbol n > 0$ and energy is removed. Where it enters, the term is positive, grows with the third power of the speed, and nothing in the condition bounds it. This is the source of the backflow instability, a commonly encountered numerical instability at open boundaries [Dong 2015, Section 1 Introduction]. Some backflow appears harmless at low Reynolds numbers [Dong 2015, Section 1 Introduction]. Beyond a value of several hundred to a thousand, depending on the geometry [Dong 2015, Section 1 Introduction], simulations can fail abruptly. A finer mesh or a smaller time step is observed not to help [Dong 2015, Section 1 Introduction]. The peak Reynolds number of the carotid is inside that range. The range comes from other problems and is only a warning here.

### The correction

A common remedy adds a traction that acts only where blood enters:

$$
\boldsymbol\sigma\boldsymbol n = -p_o\boldsymbol n + \beta\rho\,(\boldsymbol u\cdot\boldsymbol n)_-\,\boldsymbol u, \qquad (\boldsymbol u\cdot\boldsymbol n)_- = \min(\boldsymbol u\cdot\boldsymbol n,\ 0).
$$

Its contribution to the energy balance is $\int\beta\rho(\boldsymbol u\cdot\boldsymbol n)_-|\boldsymbol u|^2\,\mathrm dA$, which is negative. Together with the inflow term the rate is $(\tfrac12 - \beta)\,\rho|\boldsymbol u\cdot\boldsymbol n||\boldsymbol u|^2$ per area. The uncontrolled energy input is cancelled if and only if $\beta \ge \tfrac12$ (ours). Smaller values reduce it without guaranteeing stability. The statement concerns this term only, since an outlet pressure from a circuit can also do work on the entering blood. Published factors and conventions differ (details at the end of the section).

**Figure 3.** Blood can enter at the wall of an outlet while the total flow still leaves. *Try:* set the oscillation to 0.8 and move the time until the shaded ring of inflow appears, then raise $\beta$ from 0 to 0.5. The energy brought in by the ring falls to zero. At an oscillation of 1.5 the inflow carries about a thousand times more energy, and the scale on the right adjusts itself. The velocity is that of a long straight tube. The figure does not simulate an instability.

The correction opposes the inflow, so the velocity and the wall shear stress close to the outlet are altered and should not be interpreted. Alternatives are an outlet far downstream [Dong 2015, Section 1 Introduction], which costs computing time, or an imposed velocity profile, which replaces an unknown error by a chosen one. For heart valves, one group reports that such corrections are not always reliable when the flow changes sign rapidly during closure [Kaiser et al. 2020, Section 3.4 Fluid-structure interaction], and avoids the open boundary.

#### Published values of the factor (research level)

A paper on this instability lists works with the factor ½ and five works without it [Dong 2015, Section 1 Introduction], which corresponds to $\beta = 1$. One of the five also allows any value between 0 and 1 [Dong 2015, Section 1 Introduction]. The numerical value also depends on the convention. The solver lifex-cfd writes the same term with a user-defined $\beta$ [Africa et al. 2023, Section 2.2 Boundary conditions, ‘2.2.3 Neumann boundary conditions’] in front of $\rho/2$, so that its $\beta = 1$ is the $\beta = \tfrac12$ used here.

## 5. The moving wall

**In short.** Arteries widen with every heartbeat. If the wall of a model may move, blood and wall must agree at their common surface in two ways: they move together, and they push on each other with equal and opposite force. The mesh of the fluid then has to follow the moving wall. It may do so without following the blood, and the equations have to account for the movement of the mesh.

### Conditions at the surface

A model in which the flow loads the wall and the wall changes the flow is called a fluid–structure interaction (FSI) model. The wall obeys the momentum balance of cm1 with its own stress, and two conditions hold at the inner surface of the vessel.

| Condition | Equation | Meaning                                                                                                       |
|-----------|----------|---------------------------------------------------------------------------------------------------------------|
| Kinematic | $\boldsymbol u = \partial\boldsymbol d/\partial t$  | Blood at the wall moves with the wall, along it as well as outwards ($\boldsymbol d$ is the displacement of the wall) |
| Dynamic   | $\boldsymbol\sigma_f\boldsymbol n_f + \boldsymbol\sigma_s\boldsymbol n_s = 0$  | Fluid and wall exert equal and opposite tractions                                                             |

The two conditions between fluid (f) and solid (s).

A further difficulty is geometric: the region occupied by the blood changes with time.

### The arbitrary Lagrangian–Eulerian description

A mesh that is fixed in space does not follow the wall. A mesh that moves with the blood does, but the flow soon tears it apart. The arbitrary Lagrangian–Eulerian (ALE) description allows the mesh any velocity $\boldsymbol w$, which should not be confused with the strain energy $W$ of cm1.

A one-dimensional example shows what changes. Fluid fills the interval $0 < x < 1 + t$ and moves at the speed $v = 1$ everywhere, as does the wall at its right end. A point that starts at $x = 0.25$ is followed until $t = 1$.

| Mesh       | Mesh speed $w$ at the point | Position at $t = 1$ | Rate seen by the point | Transport $(v - w)\,\partial q/\partial x$ | Sum |
|------------|---------------------------------|---------------------|------------------------|--------------------|-----|
| Fixed      | 0                               | 0.25                | 0                      | 10                 | 10  |
| Stretching | 0.25                            | 0.50                | 2.5                    | 7.5                | 10  |
| Material   | 1                               | 1.25                | 10                     | 0                  | 10  |

One point in three meshes, for a quantity $q = 10x$ that does not change in time at a fixed place. The positions follow an example in a tutorial report (Yao 2026, tutorial report), and the rates are ours.

The stretching mesh matches the moving boundary while allowing relative motion inside [Yao 2026, tutorial report, Section 2.1 A moving interval: mesh points and fluid particles]. The rate of change for a fluid particle is 10 in each row. The meshes only divide it differently into a part seen by the mesh point and a part due to the motion relative to the mesh. In three dimensions the same bookkeeping gives

$$
\rho\left(\left.\frac{\partial\boldsymbol u}{\partial t}\right|_{\mathrm{mesh}} + \big((\boldsymbol u - \boldsymbol w)\cdot\nabla\big)\boldsymbol u\right) = -\nabla p + \mu\,\Delta\boldsymbol u, \qquad \nabla\cdot\boldsymbol u = 0.
$$

With $\boldsymbol w = 0$ these are the equations of §1. At the wall, $\boldsymbol w = \boldsymbol u$ and nothing is transported relative to the mesh, although momentum is still transferred by the traction [Yao 2026, tutorial report, Section 7.6 FSI interface conditions and energy exchange]. Inside the vessel $\boldsymbol w$ is free, and is usually obtained by spreading the wall displacement smoothly over the mesh.

**Figure 4.** The same fluid motion seen by three meshes. *Try:* move the time from 0 to 1 for each mesh. The stretching mesh ends at the wall and keeps its cells in order, while its marked point moves at a quarter of the speed of the fluid. The example has one dimension and a uniform fluid velocity.

The map from the starting mesh to the current one must stay smooth, so the method cannot represent contact or separation [Yao 2026, tutorial report, Section 8.1 Limits of a boundary-fitted ALE description]. This is no problem for an artery that widens by 5 to 10%, but it is one for a heart valve that closes (§8). A discrete scheme must also compute the changing cell volumes consistently with $\boldsymbol w$ (geometric conservation law), otherwise the moving mesh creates or destroys mass.

### A wall without a moving mesh

If the wall moves little, the mesh can be left in place. The coupled momentum method treats the wall as a thin elastic layer whose inertia and stiffness are added to the fluid equations at the boundary [Figueroa et al. 2006, Abstract]. The geometry on which the flow is computed stays fixed. The method therefore includes the storage of blood and pressure waves, but not the effect of the changing diameter on the flow field. Its authors state that the results will not be equivalent to those of a moving mesh at deformations of 10% and above [Figueroa et al. 2006, 1. Introduction].

## 6. Coupling and added mass

**In short.** It is convenient to solve for the blood and for the wall one after the other, with separate programs. In arteries this often fails. A thin wall that moves outwards by a little must set a long column of blood in motion along the tube, much faster than it moves itself. The blood then resists the acceleration of the wall as if hundreds or thousands of times the mass of the wall were attached to it. If the wall uses the blood’s resistance from the previous time step, it over-reacts, the next correction is larger still, and the calculation fails. Shorter time steps do not cure this. Solving for both together, or repeating the exchange with damped corrections, does.

### Three ways to couple

| Approach                    | Procedure in one time step                                                                                                          | Condition at the surface             |
|-----------------------------|-------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------|
| Loosely coupled (staggered) | Fluid once, wall once, with data from the previous step                                                                             | Satisfied with a delay               |
| Strongly coupled            | Repeat the exchange until it agrees within a tolerance [Yao 2026, tutorial report, Section 7.7 Partitioned and monolithic coupling] | Satisfied up to the tolerance        |
| Monolithic                  | Solve one coupled system [Yao 2026, tutorial report, Section 7.7 Partitioned and monolithic coupling]                               | Satisfied up to the solver tolerance |

Coupling procedures. The first two are partitioned: they keep separate solvers and exchange data [Yao 2026, tutorial report, Section 7.7 Partitioned and monolithic coupling]. The third is monolithic.

### Added mass

Let the radius of a tube of length $L$ and radius $R$ change by $\eta(z, t)$. Volume conservation requires that blood moves along the tube, over distances of order $L$. Accelerating this blood needs a pressure that opposes the acceleration of the wall, $p = -m_A\,\partial^2\eta/\partial t^2$. The factor $m_A$, a mass per area, is called the added mass. Consider one mode, a displacement that varies as a sine along the tube. Its wavenumber $\kappa$ is $2\pi$ divided by the length of one full wave. Without friction and for small displacements, conservation of volume and momentum give (derivation in the next block)

$$
m_A = \frac{2\rho}{\kappa^2 R}, \qquad \frac{m_A}{\rho_s h} = \frac{\rho}{\rho_s}\cdot\frac{2}{\kappa^2 R h} \qquad (\kappa R \ll 1).
$$

The smallest wavenumber is $\kappa = \pi/L$ if the pressure is prescribed at both ends, and $\pi/(2L)$ if the inflow is prescribed at one end. The ratio of the added mass to the mass of the wall is a density ratio multiplied by a factor of geometry.

| Tube                                                                                                                         | $L$, $R$, $h$ (mm) | Density ratio | Pressure at both ends | Inflow at one end |
|------------------------------------------------------------------------------------------------------------------------------|-----------------------------------|---------------|-----------------------|-------------------|
| Carotid size (values of the simulation) [Figueroa et al. 2006, 3.1. Flow in an idealized model of the common carotid artery] | 126, 3, 0.3                       | 1.06          | 3792                  | 15,159            |
| Aortic size (assumed values)                                                                                                 | 100, 10, 1.5                      | 0.96          | 132                   | 522               |
| Carotid size, filled with air                                                                                                | 126, 3, 0.3                       | 0.0012        | 4.3                   | 17                |

Added mass over wall mass for the longest mode. Ours, with the exact factor for a cylinder, which is within 1.3% of the formula above for these tubes.

Blood and wall have similar densities in the first two rows, and the blood in the carotid tube weighs only 5.3 times as much as the wall (ours). The ratios of hundreds to thousands come from the geometry: the blood must move along the tube at up to 27 times the speed at which the wall moves outwards (ours). Even for air the added mass would exceed the mass of this carotid wall. The tutorial cited above states the same in words: a density ratio alone is not a complete criterion [Yao 2026, tutorial report, Section 7.7 Partitioned and monolithic coupling].

The text and the figure below use the column with the pressure prescribed at both ends. The published simulation prescribes the inflow, which is closer to the other column, and the limits on relaxation below are then stricter by a factor of up to four.

#### Derivation of the added mass (research level)

Let $u(z, t)$ be the mean speed along the tube. If the radius grows at the rate $\partial\eta/\partial t$, volume conservation requires $\partial u/\partial z = -(2/R)\,\partial\eta/\partial t$. Without friction the momentum balance is $\rho\,\partial u/\partial t = -\partial p/\partial z$. The derivative of the second equation along the tube, with the first inserted, is

$$
\frac{\partial^2 p}{\partial z^2} = \frac{2\rho}{R}\,\frac{\partial^2\eta}{\partial t^2}.
$$

For $\eta \propto \sin\kappa z$ the left side is $-\kappa^2 p$, so that $p = -(2\rho/(\kappa^2 R))\,\partial^2\eta/\partial t^2$ (ours). The changes of pressure vanish where the pressure is prescribed, and their slope vanishes where the inflow is prescribed. Half a wave fits between two ends of the first kind, and a quarter of a wave between one end of each kind. This gives the two values of $\kappa$. The first equation also shows that the largest speed along the tube is $2/(\kappa R)$ times the largest speed of the wall. The added mass is the mass of blood per area of wall, $\rho R/2$, times the square of this factor.

### Why a staggered scheme fails

For one such mode, the wall obeys $\rho_s h\,\ddot\eta + k\eta = -m_A\ddot\eta$, with $k$ its stiffness. A staggered scheme takes the load on the right from the previous step. Suppose that the computed acceleration has a small error $e$. In the next step the load is wrong by $-m_A e$, and the light wall responds with the acceleration error $-(m_A/\rho_s h)\,e$. A scheme is stable if the factor by which it multiplies an error in each step is at most 1 in size (M2). For the carotid tube this factor is about 3800, and the error also changes its sign.

The time step does not occur in the factor. Load and wall inertia are both proportional to an acceleration, so a smaller $\Delta t$ reduces neither relative to the other. For central differences in time, and a load delayed by one step, the result is precise (ours):

- if $m_A > \rho_s h$, the scheme is unstable for every time step,
- if $m_A < \rho_s h$, it is stable for $k\,\Delta t^2 < 4(\rho_s h - m_A)$.

This is the instability that persists however small the time step is [Yao 2026, tutorial report, Section 7.7 Partitioned and monolithic coupling], which the tutorial reports from an analysis by Causin and co-workers. That analysis concerns particular coupling choices [Yao 2026, tutorial report, Section 7.7 Partitioned and monolithic coupling]. The threshold above likewise holds for our scheme, a straight tube, a thin elastic wall without viscosity, bending, or axial tension, and a fluid without friction. It is not a universal criterion [Yao 2026, tutorial report, Section 7.10 Worked partitioned time step: added mass and relaxation].

**Figure 5.** Smaller time steps do not rescue a staggered scheme if the added mass exceeds the mass of the wall. *Try:* with the staggered scheme, reduce the time step from 1 ms to 0.1 ms: the displacement still grows without bound. Then keep 0.1 ms and shorten the tube until the ratio on the right falls below about 0.8, or select the coupled scheme. Tubes this short only test the formula, since the bending stiffness that is left out would dominate in them. The figure shows one mode of a tube of carotid size, with the pressure prescribed at both ends and without friction. In a real mesh the longest mode decides.

### What works

*Repeat the exchange with relaxation.* Within a time step the fluid load is recomputed for the new wall acceleration, but only a fraction $\omega_r$ of each correction is applied. For one mode with $\Delta t \to 0$ the repetition converges if

$$
0 < \omega_r < \frac{2}{1 + m_A/(\rho_s h)}.
$$

For the carotid tube the limit is 0.0005. A real mesh also contains short modes with a small ratio, and one factor does not suit several modes [Yao 2026, tutorial report, Section 7.10 Worked partitioned time step: added mass and relaxation]. A factor below 0.0005 corrects these short modes by only about 0.05% per exchange, so a single fixed factor converges very slowly (ours). Practical codes adapt the factor or use information from earlier iterations.

*Solve both together.* A monolithic scheme has no delay. It does not remove the physical added mass [Yao 2026, tutorial report, Section 7.7 Partitioned and monolithic coupling], which makes the linear system difficult to solve. The membrane method of §5 belongs here.

*Change the exchanged quantity.* Conditions that combine velocity and traction can keep a staggered scheme stable. The tutorial cites a scheme that was stable and accurate for light structures without repetition, in linearised model problems [Yao 2026, tutorial report, Section 7.7 Partitioned and monolithic coupling]. Added mass rules out schemes of the type analysed above in arteries. It does not establish a general preference for monolithic coupling [Yao 2026, tutorial report, Section 8.3 Conclusions].

#### Relaxation in numbers (research level)

A tutorial example shows the repeated exchange for a ratio of 2. The unrelaxed values are 0, 3, −3, 9, −15, and so on, around the correct value of 1. With $\omega_r = 1/4$ the fourth exchange gives 0.996 (Yao 2026, tutorial report). For a single mode the factor $1/(1 + m_A/(\rho_s h))$ would remove the error in one exchange [Yao 2026, tutorial report, Section 7.10 Worked partitioned time step: added mass and relaxation]. A finite time step relaxes the limit, because the stiffness of the wall then limits its response. For the carotid tube it rises from 0.0005 to 0.021 at a step of 0.8 ms (ours).

#### A scheme that needs a large step (research level)

The statement “unstable for every time step” depends on how the wall is advanced. If the elastic force is taken at the new time while the fluid load is still delayed, the growth factor $s$ of a step solves

$$
(s - 1)^2(\rho_s h\, s + m_A) + k\,\Delta t^2 s^3 = 0,
$$

and the scheme is stable for $k\,\Delta t^2 > 4(m_A - \rho_s h)$ (ours, checked by roots and by time marching). Now large steps are stable and small ones are not. For $m_A \gg \rho_s h$ the condition is $\Delta t > 2\sqrt{m_A/k} = 2L/(\pi c)$, with $c$ the wave speed of the same tube. This is 64% of the time the pulse needs to cross the tube. For the carotid tube with the pressure prescribed at both ends it is 16 ms of 25 ms. With the inflow prescribed at one end the smallest step is twice as long. The scheme is stable only with steps comparable to the time that the pulse needs to cross the tube. The heartbeat would still be resolved, with about 50 steps per beat. The delay between inlet and outlet would not, and a smaller step, taken to check the accuracy, makes the computation fail.

#### Links to the wave speed (research level)

Neglecting the wall mass, the mode oscillates at $\sqrt{k/m_A} = \kappa c$ with $c^2 = kR/(2\rho)$. For a ring of stiffness $k = Eh/R^2$ this is the Moens–Korteweg speed of cm3. Added mass and pulse wave are therefore two views of the same balance between wall stiffness and blood inertia. For the carotid tube the paper quotes 451 cm/s [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model] from this formula and 525 cm/s [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model] from the delay between inlet and outlet. We obtain 451 cm/s only with a blood density of 1.00 g/cm³. With the stated 1.06 g/cm³ it is 438 cm/s, and with the plane-strain stiffness $Eh/(R^2(1 - \nu_{\mathrm P}^2))$ and Poisson’s ratio $\nu_{\mathrm P} = 0.5$ it is 506 cm/s, closer to the simulated delay. The computations of this section use the last form.

## 7. Rigid against moving walls

**In short.** A rigid model cannot show a pressure wave, and it exaggerates the rise and fall of the pressure, because a real artery stores some blood with each beat. According to one earlier study, the flow field changes little if the wall moves only a little. Two reviews report that rigid models tend to overestimate the friction on the wall, and that they miss part of the circulating or reversed flow. Whether the wall must move depends on the question, on how far it moves, and on how long the modelled piece is. A moving wall also needs values for stiffness, thickness, and support that are seldom known for a patient.

### Reported comparisons

| Comparison                                                                                  | In what                                                                                                                                                         | Held the same                                                                                                                                                                                                                                                                                                                                | Result                                                                                                                                                                                                                       |
|---------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Tube of carotid size, rigid and moving wall (Figueroa et al. 2006)                          | Simulation, largest deformation 5% [Figueroa et al. 2006, 3.1. Flow in an idealized model of the common carotid artery]                                         | Inflow, impedance outlet [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model]                                                                                                                                                                                                                                                  | Pulse pressure 25.56 mmHg rigid, 19.96 mmHg moving, a difference of 22% [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model] of the rigid value                                                                |
| Abdominal aorta of one healthy subject (same paper)                                         | Simulation, geometry from imaging, stiffness set for about 10% deformation [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta] | Measured inflow [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta], resistances at all outlets [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta] with a constant offset of 85 mmHg [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta] | Pulse pressure 86.91 mmHg rigid [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta], 47.98 mmHg moving [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta] |
| Healthy carotid, rigid and compliant laboratory models [Williamson et al. 2024, References] | Velocity measured optically                                                                                                                                     | Not stated                                                                                                                                                                                                                                                                                                                                   | Largest relative wall shear stress at peak systole 61% too high with the rigid wall [Williamson et al. 2024, Background]                                                                                                     |
| Abdominal aortic aneurysm (Ramazanli et al. 2025)                                           | Not stated, the review cites a general textbook                                                                                                                 | Not stated                                                                                                                                                                                                                                                                                                                                   | Wall shear stress up to 50% higher [Ramazanli et al. 2025, 2.4. Coupling of Solid and Fluid Domains: Fluid–Structure Interaction (FSI)] with a rigid wall                                                                    |

Comparisons of rigid and moving walls. Pulse pressure is the systolic minus the diastolic value. The first two rows compare two models each. The last two are known to us only through a survey and a review.

**Pressure.** In the first row the rigid pulse pressure is 28% above the moving one, and in the second 81% (ours, from the reported values). The reason is storage: in the moving vessel the outlets receive blood stored during systole [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model]. The second value should be read as an upper case. Its outlets were resistances, so only the wall could store blood, whereas the impedance in the first row stands for a downstream arterial tree that stores blood as well (cm2). The wall of the aorta was also set to move by about 10%, the limit that the authors give for their method [Figueroa et al. 2006, 1. Introduction], and not by 5%. A larger compliance in the outlet circuit could restore part of the storage, and would correct the pulse pressure but not the wave. Neither pressure was compared with one measured in the subject (Figueroa et al. 2006).

**Waves.** With rigid walls the inflow and the outflow are identical at every instant [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model], because the volume is fixed. A moving wall gave a delay of 0.024 s [Figueroa et al. 2006, 3.1.1. Deformable model versus rigid model] over 126 mm.

**Wall shear stress.** The same paper reports, citing an earlier study, that wall motion does not significantly alter the velocity field [Figueroa et al. 2006, 1. Introduction] under normal conditions, but perhaps not where deformations are large, as in the thoracic aorta [Figueroa et al. 2006, 1. Introduction]. A survey states that rigid models tend to over-predict wall shear stress and to under-predict recirculation and reversed flow [Williamson et al. 2024, Compliant Phantoms In-Vitro]. The review of aortic aneurysms reports that they underestimate the development of vortices [Ramazanli et al. 2025, 2.4. Coupling of Solid and Fluid Domains: Fluid–Structure Interaction (FSI)] and overestimate velocity, wall shear stress, and OSI [Ramazanli et al. 2025, 6. Recent Findings]. No source read here separates the type of vessel from the amount of motion (Figueroa et al. 2006) (Williamson et al. 2024) (Ramazanli et al. 2025).

A wrong diameter explains only part of an excess of 50% or 61%: at the same flow, a radius that is 5% too small, the largest deformation of the simulated carotid, raises the wall shear stress by 10 to 16%, and an excess of 61% would need a radius 17 to 27% larger at peak systole (ours, details at the end of the section). We therefore read the 61% as one laboratory result and not as a correction factor for rigid models.

### When must the wall move?

A moving wall changes the flow along a segment of length $L$ by the blood that it stores. For a wave of speed $c$ and frequency $\omega$ this is a share of about $\omega L/c = 2\pi L/\Lambda$ of the oscillating flow, with the wavelength $\Lambda$ (ours, one travelling wave, derivation in the details). With $c = 5$ m/s (cm3) and 1.2 Hz, $\Lambda = 4.17$ m. A segment of 5 cm stores 7.5% and the 12.6 cm carotid tube 19%. Higher harmonics store proportionally more.

| Question                                                                   | Wall                                                           | Reason                                                                                                                                                                                                       |
|----------------------------------------------------------------------------|----------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Mean pressure drop of a short, stiff narrowing                             | Rigid                                                          | Storage averages to zero over a beat. For symmetric narrowings in steady laminar flow, an elastic and a rigid model differed by 2.17% on average [Gamilov et al. 2026, Validation of the synthetic database] |
| Pattern of average wall shear stress in a short segment with little motion | Rigid, with the diameter of the relevant pressure              | At the same flow, an error of about two to three times the relative radius change                                                                                                                            |
| Pulse pressure, or the flow wave downstream                                | Moving, or a rigid wall with the lost compliance in the outlet | Storage                                                                                                                                                                                                      |
| Travel time and reflection of the pulse                                    | Moving, or a one-dimensional model (cm3)                       | No wave in a rigid vessel                                                                                                                                                                                    |
| Thoracic aorta, or any vessel that widens by about 10% or more             | Moving mesh                                                    | The flow region itself changes                                                                                                                                                                               |
| Stress inside the wall                                                     | Solid model of the wall, loaded by the pressure                | The fluid alone has no wall stress                                                                                                                                                                           |

A guide to the choice of the wall. Ours, based on the comparisons and estimates above.

For pressure and flow in the aorta, one-dimensional results were nearly identical to those of three-dimensional FSI [Colebank et al. 2024, Fluid Mechanics Models], as a guideline paper reports from another study.

The outlet conditions matter with either kind of wall. They decide how the flow divides among the branches (cm2), and with a moving wall the outlet pressure also sets the diameter and the stored volume.

#### Diameter and wall shear stress (research level)

A rigid model has one diameter. If it is the diastolic one, the model is too narrow at peak systole. At the same flow, steady wall shear stress grows as $1/R^3$. If the pulse dominates and the friction layer is thin, it grows as $1/R^2$, because the speed changes and the layer does not (cm4). For a radius that is too small by a given amount, the rigid wall shear stress is too high as follows (ours).

| True radius over model radius | $1/R^2$ law | $1/R^3$ law |
|-------------------------------|--------------|--------------|
| 1.05                          | 10%          | 16%          |
| 1.10                          | 21%          | 33%          |
| 1.17                          | 37%          | 60%          |
| 1.27                          | 61%          | 105%         |

Excess of the wall shear stress in a rigid model that is too narrow, developed flow, same flow rate.

The table holds the flow, as the two simulations above do at the inlet. If the pressure drop along the segment were held instead, the narrow model would carry less flow, and the steady part of its wall shear stress would be too low, by about 5% for a radius 5% too small (ours). Distension could then not explain an excess at all.

At equal flow, distension explains the laboratory value of 61% only if the compliant model widened by 17 to 27% at peak systole. Other causes are possible, such as a local maximum at the branch, a different flow in the two models, or the unstated reference of the word “relative”. We do not have the paper behind the number.

#### Flow into the branches (research level)

A rigid wall can also change the wall shear stress by dividing the flow differently. In the simulated abdominal aorta it sent more flow into the branches during systole, and less in diastole [Figueroa et al. 2006, 3.3. Flow in a subject-specific model of the abdominal aorta], for example a peak of about 41 instead of 28 mL/s into the coeliac artery (our reading).

#### The stored share of the flow (research level)

A segment with the compliance $C'$ per unit length takes up the flow $C'L\,\mathrm dp/\mathrm dt$, whose amplitude is $\omega C'L$ times that of the pressure. In one travelling wave the pressure is the flow divided by $C'c$ (cm3). The stored flow is therefore $\omega L/c$ times the flow of the wave (ours). Reflected waves change the relation between pressure and flow, and the share with it.

## 8. Native heart valves

**In short.** Heart valves are thin flaps that the blood itself opens and closes. They move much further than an artery wall, and they touch each other when they close. Many simulations of whole hearts therefore simplify them. The simplest models only switch a resistance on and off, and the most detailed ones compute the motion of each flap.

Heart valves open and close passively [Shi et al. 2011, Models of the heart valves], driven by the pressure difference and the flow around them. The leaflets are thin and light, so the blood acts on them as an added mass [Computational methods for the aortic valve, review 2019, Section 4.1 -. Methods for coupling blood flow with valve dynamics]. They touch each other, and the shape of the fluid region changes its connection [Computational methods for the aortic valve, review 2019, Section 4 -. Simulation approaches for BHV], which a smooth moving mesh cannot follow. The cited review concerns artificial valves made of tissue [Computational methods for the aortic valve, review 2019, Areas covered]. A valve in a lumped model (cm2) only changes a resistance and gives no jet. Three descriptions place the valve in a three-dimensional flow.

| Description                   | Motion of the leaflets                                                                                                                                                            | What it gives                                                                                   | Limitation                                                                                                                                                                                                                                 |
|-------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Resistive surface in the flow | Prescribed [Reduced 3D-0D aortic valve model 2025, Introduction], or from a reduced equation                                                                                      | Jet and opening, at negligible extra cost [Reduced 3D-0D aortic valve model 2025, Introduction] | No stress in the leaflets                                                                                                                                                                                                                  |
| Immersed boundary             | Computed, on a mesh separate from that of the fluid [Computational methods for the aortic valve, review 2019, Section 4.1 -. Methods for coupling blood flow with valve dynamics] | Motion, contact, and leaflet load                                                               | Weaker resolution of the flow next to the leaflet [Computational methods for the aortic valve, review 2019, Section 4.1 -. Methods for coupling blood flow with valve dynamics]                                                            |
| Moving mesh                   | Computed, on a fitted mesh                                                                                                                                                        | Flow resolved up to the surface                                                                 | Strong distortion of the mesh [Computational methods for the aortic valve, review 2019, Section 4.1 -. Methods for coupling blood flow with valve dynamics], limited success for heart valves [Kaiser et al. 2020, Section 1 Introduction] |

Descriptions of a native valve in a three-dimensional flow, from simple to detailed. The rows draw on (Reduced 3D-0D aortic valve model 2025), (Computational methods for the aortic valve, review 2019), and (Kaiser et al. 2020).

A simulated valve that closes without leaking is a success of the method and not yet a validation against the valve of a patient.

#### Closure and shear stress with an immersed boundary (research level)

Closure is the hardest part of the cycle, because leaks must be prevented only by the balance of elastic and fluid forces [Kaiser et al. 2020, Section 1 Introduction]. The authors of a model of the aortic valve with the immersed boundary method report that it seals under physiological pressures and opens freely over several beats [Kaiser et al. 2020, Abstract]. Wall shear stress on the leaflets is uncertain in such models, since its accuracy is a known problem of immersed boundary methods [Computational methods for the aortic valve, review 2019, Section 6 -. Expert commentary].

## 9. Parameters

**In short.** Of the further inputs listed here, only the Reynolds numbers are stated to be measurements in living people. The stiffness, density, and thickness of the wall in the published examples were assumed or chosen.

The density and the viscosity of blood are the values of the series, 1060 kg/m³ and 3.5 mPa·s (cm1), unless a published simulation with other values is discussed.

| Quantity                                        | Value                                                                                                  | Kind of value                                                           | Source                                  |
|-------------------------------------------------|--------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------|-----------------------------------------|
| Carotid diameter at rest                        | 8.0 mm                                                                                                 | Adopted by a survey from one paper, population not stated in the survey | (Williamson et al. 2024)                |
| Carotid peak Reynolds number                    | 556 to 716, an average of the ranges of two studies, standard deviations 129 and 72                    | Measured in vivo, collected by the same survey                          | (Williamson et al. 2024)                |
| Carotid tube: modulus                           | 0.407 MPa [Figueroa et al. 2006, 3.1. Flow in an idealized model of the common carotid artery]         | Chosen to give 5% deformation                                           | (Figueroa et al. 2006)                  |
| Carotid tube: density and thickness of the wall | 1.0 g/cm³, 0.3 mm [Figueroa et al. 2006, 3.1. Flow in an idealized model of the common carotid artery] | Assumed                                                                 | same                                    |
| Leaflet density and thickness                   | that of blood, 0.25 mm [Reduced 3D-0D aortic valve model 2025, Lumped-parameters mechanical model]     | Assumed                                                                 | (Reduced 3D-0D aortic valve model 2025) |

Further parameters used in this lecture. Only the Reynolds numbers are stated to be measurements in living people.

## 10. Summary and defaults

**In short.** A three-dimensional model adds the local picture: friction on the wall, jets, and turning flow. Different teams agree better on the pattern of this friction than on its size. The pressure lost in a narrowing is better defined, if both measuring points are given. The wall may be kept rigid if the segment is short, the vessel widens little, and the pulse itself is not the question.

**What the third dimension adds.** Local wall shear stress, secondary flow, separation, jets, and transition. For mean pressure and flow in a vessel without strong narrowing, a one-dimensional model is often sufficient and much cheaper.

**Wall shear stress.** After division by the value of the parent artery, teams agreed better on patterns and rankings [Valen-Sendstad et al. 2018, Summary of Key Findings] than on absolute values. Whether the agreed pattern is correct was not tested. TAWSS, OSI, and RRT contain two independent numbers and carry no information about timing, frequency, or the kind of direction change.

**Pressure.** The pressure drop of a narrowing is better defined than the wall shear stress, provided that the two measuring points are stated. It grows roughly with the square of the flow and the inverse square of the narrowest area, which amplifies the errors of both. Its agreement with catheter values in patients varies widely between studies. The blood pressure level itself is an input and not a result.

**Defaults** (ours):

- State which boundary values were measured in the patient, and which were assumed or copied.
- Report $\overline{|\boldsymbol\tau_w|}$ and $|\overline{\boldsymbol\tau_w}|$, or TAWSS and OSI, with the definitions and the normalisation. Do not count RRT as further evidence.
- Show mesh convergence for the reported quantity and not only for the velocity.
- Give a pressure drop together with both positions, and say whether it includes recovery.
- If blood re-enters at an outlet, use a backflow term with $\beta \ge \tfrac12$ in the form of §4, name the convention, and exclude the region near the outlet.
- Start with a rigid wall if the segment is short, the radius changes by less than about 5%, and neither the pulse pressure nor the travel time of the pulse is the question. Use the diameter at the relevant pressure.
- For a moving wall of an artery, use a monolithic or a strongly coupled scheme. If a staggered scheme is used, show that it is stable for the longest mode.
- Report a comparison between two simulations as agreement or verification, and reserve “validation” for a comparison with measurements (cm10).

## 11. Open questions

- *Is a computed wall shear stress correct in a patient?* The studies of this lecture compare models with each other or with laboratory flows, and none compares absolute values with a measurement in the same living artery.
- *Does a wall shear index predict an event?* The aneurysm studies are retrospective, and a prospective study with a threshold fixed in advance would be needed.
- *How large is the effect of wall motion on the wall shear stress?* The values range from insignificant to 61%, and a comparison that fixes the flow at every outlet and reports the diameter of the rigid model would separate distension from the other causes.
- *How much transition occurs in living stenosed arteries?* The carotid simulation of §3 used water and a rigid wall, and its authors note that a compliant wall might damp part of the unstable flow [Mancini et al. 2019, Discussion].
- *Which wall properties should be assigned?* Stiffness, thickness, and the support by the surrounding tissue vary along the vessel and are rarely measured, and the stiffness in both simulations of §7 was chosen to give a desired deformation.

## 12. Check yourself

1.  At one point of the wall the shear stress is $0.5 + \sin\omega t$ along the vessel. At another it is a constant 0.5 Pa. Which of TAWSS, OSI, and RRT differ?
2.  The flow in a carotid never reverses. A simulation shows OSI \> 0 at a straight part of the wall. Does this indicate separated flow?
3.  A narrowing leaves 25% of the area. Ultrasound finds a pressure difference of 28 mmHg with the $4V^2$ rule. A catheter well downstream finds 16 mmHg. Is one of the measurements wrong?
4.  A staggered simulation of an artery becomes unstable after a few steps. What happens if the time step is halved, and what if the tube were only 0.5 mm long?
5.  A rigid model of the abdominal aorta has plain resistances at its outlets. It gives the right mean pressure and a pulse pressure that is 80% too high. Which property is missing, and what are two ways to supply it?

Answers

1.  TAWSS and OSI differ. The first signal has a TAWSS of 0.72 Pa and an OSI of 0.15, and the constant one has 0.5 Pa and 0. RRT is 2.0 per Pa for both, because the average vector is the same (ours, §2).
2.  Not by itself. In a straight tube of this size, a sinusoidal pulsation reverses the wall shear stress once its amplitude exceeds 0.56 times the mean flow, while the flow itself reverses only above 1 (§2).
3.  Not necessarily. The first is close to the drop to the throat, and the second to the net loss after recovery. With 25% of the area left, 40% of the drop returns in the idealised formula (§3).
4.  It becomes unstable again, usually after a similar number of steps. The error is multiplied by the ratio of added mass to wall mass, which does not contain the time step. For a tube of 0.5 mm with the wall of the carotid example and the pressure prescribed at both ends, the ratio is about 0.6, and sufficiently small steps would be stable. In reality a wall this short would be governed by bending, which the model leaves out (§6).
5.  The compliance of the modelled vessel, which with such outlets is the only compliance in the model. Either the wall is allowed to move, or the compliance is added to the outlet circuit, which does not restore the travel time of the wave (§7).

## References

- Africa et al. 2023. lifex-cfd: an open-source computational fluid dynamics solver for cardiovascular applications. https://arxiv.org/abs/2304.12032
- Aortic stenosis. Aortic stenosis. https://cardioboardexam.com/library/aortic-stenosis/
- Blood flow lecture notes, Warsaw 2005. 6 LECTURE NOTES. http://bluebox.ippt.pan.pl/~tkowale/bf2005/bf2005_book.pdf
- Colebank et al. 2024. REVIEW. https://cheslerlab.org/wp-content/uploads/2024/10/colebank-et-al-2024-guidelines-for-mechanistic-modeling-and-analysis-in-cardiovascular-research.pdf
- Computational methods for the aortic valve, review 2019. Computational Methods for the Aortic Heart Valve and its Replacements. https://pmc.ncbi.nlm.nih.gov/articles/PMC6542368/
- Dong 2015. A Convective-like Energy-Stable Open Boundary Condition for Simulations of Incompressible Flows. https://arxiv.org/abs/1506.01320
- Evju et al. 2017. Robustness of common hemodynamic indicators with respect to numerical resolution in 38 middle cerebral artery aneurysms. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0177566
- Figueroa et al. 2006. A coupled momentum method for modeling blood flow in three-dimensional deformable arteries. https://bloodflow.engin.umich.edu/wp-content/uploads/sites/165/2014/07/CMM-CMAME-2006.pdf
- Gamilov et al. 2026. COMPUTER RESEARCH AND MODELING 2026 VOL. 18 NO. 3 P. e621-e641. https://crm-en.ics.org.ru/uploads/crmissues/crm_2026_3/14_gamilov_en.pdf
- Goubergrits et al. 2015 (abstract). MRI-based computational fluid dynamics for diagnosis and treatment prediction: clinical validation study in patients with coarctation of aorta. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/24723299?resultType=core&format=json
- Kaiser et al. 2020. A Design-Based Model of the Aortic Valve for Fluid-Structure Interaction. https://arxiv.org/abs/2010.02346
- Mancini et al. 2019. High-Frequency Fluctuations in Post-stenotic Patient Specific Carotid Stenosis Fluid Dynamics: A Computational Fluid Dynamics Strategy Study. https://pmc.ncbi.nlm.nih.gov/articles/PMC6527791/
- Mercuri 2019, thesis. TUNING OF BOUNDARY CONDITIONS PARAMETERS FOR HEMODYNAMICS SIMULATION USING PATIENT DATA. https://etheses.whiterose.ac.uk/id/eprint/27193/1/Mercuri_Massimiliano_Thesis.pdf
- Ramazanli et al. 2025. Modeling Techniques and Boundary Conditions in Abdominal Aortic Aneurysm Analysis: Latest Developments in Simulation and Integration of Machine Learning and Data-Driven Approaches. https://pmc.ncbi.nlm.nih.gov/articles/PMC12108684/
- Reduced 3D-0D aortic valve model 2025. A reduced 3D-0D fluid–structure interaction model of the aortic valve that includes leaflet curvature. https://pmc.ncbi.nlm.nih.gov/articles/PMC12245969/
- Shi et al. 2011. Review of Zero-D and 1-D Models of Blood Flow in the Cardiovascular System. https://pmc.ncbi.nlm.nih.gov/articles/PMC3103466/
- Systemic hypertension and aortic stenosis, study in 24 pigs. Impact of systemic hypertension on the assessment of aortic stenosis. https://pmc.ncbi.nlm.nih.gov/articles/PMC1768735/
- Valen-Sendstad et al. 2018. Real-World Variability in the Prediction of Intracranial Aneurysm Wall Shear Stress: The 2015 International Aneurysm CFD Challenge. https://pmc.ncbi.nlm.nih.gov/articles/PMC6290689/
- Williamson et al. 2024. Literature Survey for In-Vivo Reynolds and Womersley Numbers of Various Arteries and Implications for Compliant In-Vitro Modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC11319390/
- Xiang et al. 2011. Hemodynamic-Morphologic Discriminants for Intracranial Aneurysm Rupture. https://pmc.ncbi.nlm.nih.gov/articles/PMC3021316/
- Yao 2026, tutorial report. Arbitrary Lagrangian-Eulerian (ALE) Formulation. https://research.chalmers.se/publication/551355/file/551355_Fulltext.pdf
- Zhu et al. 2026. Imaging-Derived Coronary Fractional Flow Reserve: Advances in Physics-Based, Machine Learning, and Physics-Informed Methods. https://pmc.ncbi.nlm.nih.gov/articles/PMC12935008/
