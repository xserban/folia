# Zero-dimensional lumped models

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm2-lumped-models/ · Version 0.7 (2026-12-14) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Shi et al. 2011, Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions.
*Hover to see the passage they rest on. This lecture builds on cm1.*

## Introduction

The heart ejects blood for about a third of each beat, and yet blood flows through the tissues all the time. The large arteries widen during ejection and give the stored blood back while the aortic valve is closed. This behaviour can be described without following the blood through any vessel. One number says how much the arteries widen, another how strongly the small vessels resist the flow, and a differential equation in time connects them. Such a model is called zero-dimensional, or lumped-parameter, because it assumes a uniform pressure, flow, and volume within each compartment [Shi et al. 2011, Introduction].

This lecture asks how much of the circulation can be described by a few resistances, compliances, and inertances, and when a single pressure per compartment is no longer enough.

The running example is the systemic circulation of an illustrative adult at rest, seen from the ascending aorta of cm1. The inflow is the same in §1 to §4 and in §6: one half of a sine wave per beat. It is ours and idealised, and no measured waveform was used.

| Quantity                        | Value                                                             | Origin                                                     |
|---------------------------------|-------------------------------------------------------------------|------------------------------------------------------------|
| Heart rate, period $T$       | 1.2 Hz, 0.833 s                                                   | cm1                                                        |
| Stroke volume, ejection time    | 70 mL, 0.30 s                                                     | Our choice                                                 |
| Mean flow $\bar Q$                | 84 mL/s, or 5.0 L/min                                             | Ours, from the two rows above                              |
| Peak flow                       | 367 mL/s                                                          | Ours, half sine                                            |
| Diameter of the ascending aorta | 32.0 mm [Williamson et al. 2024, Part 2: Case Studies, ‘Table 2’] | At rest, adopted by a survey from a simulation study (cm1) |

The mean flow agrees with a cardiac output of 5 L/min at 20 years [Westerhof et al. 2020, Cardiac Output and Heart Rate], as used in a model of the arterial tree. The peak flow gives a mean speed over the section of 0.46 m/s and a Reynolds number of 4,400 (ours), inside the surveyed range of 3144 to 6836 [Williamson et al. 2024, Part 1: Literature Search, ‘Table 4’], for which the survey averages the ranges of its studies [Williamson et al. 2024, Part 1: Literature Search]. The peak is 4.4 times the mean, slightly more than the typical factor of 3 to 4 [Williamson et al. 2024, Part 1: Literature Search]. Real aortic flow rises faster than it falls (standard background, not read for this lecture), and the half sine does not show this.

**Overview.** §1 derives the three elements from the balance laws of a vessel segment and gives their values. §2 builds the Windkessel family in one common form and compares four models in time and in frequency. §3 treats a frequent error, the use of the total resistance as the distal one. §4 asks which parameters pressure and flow can separate. §5 adds the heart and closes the loop. §6 replaces one compartment by several and shows where a single pressure fails. §7 describes the use as an outlet condition, and §8 collects the parameter values.

**Related lectures.** cm1 states the conditions for dropping dimensions. Waves and tube laws are the subject of cm3, coupling to three-dimensional models of cm7, and calibration methods of cm9. The uncertainty of a single diastolic decay is worked out in pn5. Numerical methods for ordinary differential equations are in M2.

## Background

The ideas below are standard background, not read for this lecture, except where a source is given.

**One heartbeat.** The left ventricle is the chamber that pumps blood into the aorta. In systole it contracts. Once its pressure exceeds the aortic pressure, the aortic valve opens and ejection begins [Walley 2016, Ventricular pressure–volume loops]. The *stroke volume* is the volume ejected in one beat [Walley 2016, Ventricular pressure–volume loops, ‘Ejection phase “c”’]. In diastole it relaxes, the aortic valve is closed, and the left atrium refills it through the mitral valve. From the aorta the blood runs through ever smaller arteries to the *arterioles*, the narrowest ones, then through the capillaries, the veins, the right heart, and the lungs. *Contractility* is the strength of the heart muscle at a given volume, and a *reflex* is a control by the nervous system.

**Units.** Pressure is given in mmHg, with 1 mmHg = 133.3 Pa, and volume in mL. A resistance then has the unit mmHg·s/mL, a compliance mL/mmHg, and an inertance mmHg·s²/mL.

**The electrical analogy.** Pressure corresponds to voltage, flow to current, and stored volume to charge. Flow resistance, compliance, and inertance correspond to a resistor, a capacitor, and an inductor. Two elements are *in series* if the same flow passes through both, and *in parallel* if both see the same pressure difference. At a junction the flows add to zero, which is the balance of volume.

**Oscillations and impedance.** A periodic flow is a sum of a mean value and harmonics, sinusoids at 1.2 Hz, 2.4 Hz, 3.6 Hz, and so on (Fourier series). In a *linear* model whose coefficients do not change in time, each harmonic of the flow produces a pressure at the same frequency and no other. The pair is written with complex numbers, $Q = \mathrm{Re}(\hat Q e^{i\omega t})$ and $p = \mathrm{Re}(\hat p e^{i\omega t})$, with $\omega = 2\pi f$. The impedance $Z(\omega) = \hat p/\hat Q$ collects two numbers. Its modulus $|Z|$ is the amplitude of the pressure for a flow of unit amplitude, and its phase is the angle by which the pressure leads the flow. At $\omega = 0$ the impedance is the ratio of mean pressure to mean flow. A time derivative becomes a factor $i\omega$, so a differential equation becomes an algebraic one. The impedance at the entrance of the arterial system is its *input impedance*.

## 1. From a vessel segment to three elements

**In short.** A piece of artery does three things to the blood that passes through it. Friction holds it back, which costs pressure. The elastic wall gives way, which stores blood. And the mass of the blood resists being sped up or slowed down. Each effect is one number. In wide arteries friction is almost negligible and the other two matter. In the smallest arteries it is the reverse. This is why one simple picture of the circulation works: the large vessels store, and the small vessels resist.

### Balance laws averaged over a segment

Take a vessel segment of length $\ell$, cross-section $A = \pi r_0^2$, and volume $V$. cm3 averages the flow equations over the cross-section. With the convective term dropped, averaging them along the segment as well leaves two ordinary differential equations: one for the balance of mass and one for momentum, together with a relation between volume and pressure [Shi et al. 2011, Introduction].

**Compliance.** The volume grows by the difference between inflow and outflow, $dV/dt = Q_{\text{in}} - Q_{\text{out}}$. If the volume depends only on the pressure, then $$
C\,\frac{dp}{dt} = Q_{\text{in}} - Q_{\text{out}}, \qquad C = \frac{dV}{dp} = \frac{A\,\ell}{\rho c^2} .
$$ The *compliance* $C$ is the volume stored per unit rise of pressure. The last form expresses the stiffness of the wall by the speed $c$ of the pulse wave, since $c^2 = A/(\rho\,dA/dp)$ (standard background, derived in cm3). A stiff wall has a fast wave and a small compliance.

**Inertance and resistance.** The mass of the blood in the segment is $\rho A\ell$, and the net pressure force on it is $A\,(p_{\text{in}} - p_{\text{out}})$ minus friction. Newton’s law gives $$
L\,\frac{dQ}{dt} + R\,Q = p_{\text{in}} - p_{\text{out}}, \qquad L = \frac{\rho\,\ell}{A}, \qquad R = \frac{8\mu\,\ell}{\pi r_0^4} .
$$ The *inertance* $L$ is the pressure difference per unit rate of change of the flow. The *resistance* $R$ is the pressure difference per unit of steady flow. The value given is that of steady Poiseuille flow (cm4).

### Values for three segments

| Segment                            | $R$ (mmHg·s/mL) | $L$ (mmHg·s²/mL) | $C$ (mL/mmHg) | $\omega L/R$ at 1.2 Hz |
|------------------------------------|---------------------|----------------------|-------------------|-------------------|
| Aorta, 32 mm wide, 30 cm long      | 0.00031             | 0.0030               | 1.21              | 73                |
| Carotid, 8 mm wide, 5 cm long      | 0.013               | 0.0079               | 0.0126            | 4.6               |
| Small artery, 2 mm wide, 5 cm long | 3.3                 | 0.13                 | 0.00079           | 0.29              |

Ours, with $\rho = 1060$ kg/m³, $\mu = 3.5$ mPa·s, and $c = 5$ m/s in all three, a round value measured between the carotid and the femoral artery (cm3). In the carotid the wave is faster, 6 to 8 m/s in cm3, so its compliance is about 0.4 to 0.65 of the value shown. In small arteries it is faster still. The lengths and the 2 mm artery are illustrative.

At the mean flow of 84 mL/s, the 30 cm of aorta would cost 0.03 mmHg by friction. The resistance grows with the fourth power of the inverse radius, so a pressure drop of the order of 90 mmHg has to arise elsewhere. It is mainly found in the smallest arteries and the arterioles [Westerhof et al. 2009, Section 1 Introduction].

The last column compares the two parts of the pressure difference, inertia and friction. It depends only on the Womersley number of cm1: $$
\frac{\omega L}{R} = \frac{\mathrm{Wo}^2}{8} .
$$ The two are equal at Wo = 2.8, which at 1.2 Hz is a diameter of 3.7 mm (ours). Both elements are approximations there. $R$ assumes the parabolic velocity profile of steady flow, and $L$ a flat profile. The exact solution for an oscillating flow (cm4) gives equality at Wo = 2.5, or 3.3 mm (ours). In wide vessels $R$ underestimates the friction of the oscillating part, and the exact ratio is 17 in the aorta and 3.7 in the carotid. In the 2 mm artery $L$ is a quarter too small, and the ratio is 0.38 (ours). These numbers compare the parts of the pressure difference out of phase and in phase with the flow, as the two elements do. The amplitudes of inertia and wall friction have the ratios 11.6 in the aorta and 2.5 in the carotid (cm4), and they are equal at Wo = 3.0, or 4.0 mm (ours).

**Figure 1.** Friction and inertia in a vessel segment at 1.2 Hz. Left: the segment, drawn with the chosen diameter. Right: the share of inertia (teal) and of friction (ochre) in the pressure difference along the segment, as amplitudes, against the diameter. *Try:* move the diameter from 32 mm to 2 mm. Inertia carries almost everything in the aorta, and friction takes over below 3.7 mm. The two parts are a quarter of a period apart, so their squares add to one. Friction is that of a parabolic profile, so its share is too small where the Womersley number is large.

### Conditions for a single compartment

cm1 gives two conditions for describing a segment by one pressure. The blood must be slow against the pulse wave, and the segment must be short against the wavelength $\Lambda = c/f$. In the running example the first ratio is $U/c = 0.46/5 = 0.09$ at peak flow, with $U$ the mean speed over the section. In the equation for $Q$ the neglected convective term is about $2U/c$ of the unsteady one along a uniform stretch, or a fifth (ours). In an equation for $U$ it is $U/c$ (cm1, cm3). It is not small at a narrowing.

The second condition can be read from the elements. Two exact relations follow from their definitions (ours): $$
\sqrt{L\,C} = \frac{\ell}{c}, \qquad \sqrt{\frac LC} = \frac{\rho c}{A} = Z_c .
$$ The first is the time the pulse wave needs to cross the segment: 60 ms for 30 cm of aorta, or 7% of the beat. The second is the characteristic impedance, the ratio of pressure to flow in a wave that travels in one direction without reflection. It does not depend on the length. For the ascending aorta $Z_c = 0.049$ mmHg·s/mL.

For the arterial system as a whole the second condition is doubtful: a path of 60 cm is 14% of the wavelength at 1.2 Hz (cm1). §6 shows what follows from this.

## 2. The Windkessel family

**In short.** The oldest model of the arteries has two parts: an elastic reservoir that fills during ejection, and a resistance through which it drains. Windkessel is the German name of the air chamber that did the same job in old fire engines. The model explains why pressure falls slowly between beats. It gives a poor pressure during ejection, when blood pushes against the stiffness and the mass of the first piece of aorta. Adding one or two elements at the entrance improves this. The models differ little between beats and more during ejection.

### One form for four models

All members of the family contain the same *bed*, a compliance $C$ in parallel with a distal resistance $R_d$. It stores what the heart ejects and drains into the veins at a pressure $p_v$. The members differ only in what lies between the aortic valve and the bed. With the pressure $p_C$ in the bed, $$
p(t) = p_{\text{prox}}(t) + p_C(t), \qquad C\,\frac{dp_C}{dt} = Q - \frac{p_C - p_v}{R_d},
$$ and in frequency $$
Z(\omega) = Z_{\text{prox}}(\omega) + \frac{R_d}{1 + i\omega R_d C} .
$$

| Model                   | Elements at the entrance        | $Z_{\text{prox}}(\omega)$ | $Z$ at $\omega = 0$ | $\lvert Z\rvert$ as $\omega\to\infty$ |
|-------------------------|---------------------------------|---------|--------------------|--------------------|
| Two elements            | None                            | $0$ | $R_d$            | $0$            |
| Three elements          | $Z_c$                         | $Z_c$ | $Z_c + R_d$            | $Z_c$            |
| Four elements, parallel | $Z_c$ and $L$ in parallel | $\dfrac{i\omega L\,Z_c}{Z_c + i\omega L}$ | $R_d$            | $Z_c$            |
| Four elements, series   | $Z_c$ and $L$ in series   | $Z_c + i\omega L$ | $Z_c + R_d$            | $\infty$            |

**Two elements.** The bed alone describes the whole system by two parameters that have a physiological meaning [Westerhof et al. 2009, Section 1 Introduction].

**Three elements.** Measurements showed what the first model lacks. At high frequency its impedance becomes negligible, whereas the modulus measured in mammals settles on a plateau with a phase near zero [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel]. The plateau equals the characteristic impedance of the proximal aorta, wave speed times density divided by the cross-section [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel]. The third element represents, by a single number, that a fast change of flow meets only the first part of the aorta, before any reflection returns.

**Four elements, parallel.** Characteristic impedance is not a resistance [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel], but the three-element model uses it as one, also for the steady flow. A fourth element was proposed to reduce the resulting errors at low frequency [Westerhof et al. 2009, Section 3 The four-element Windkessel]: the total arterial inertance, the sum of all inertances of the system. Placed in parallel with $Z_c$, it lets steady and slow flow bypass $Z_c$.

**Four elements, series.** Other authors placed an inertance in series with the characteristic impedance [Westerhof et al. 2009, Section 3 The four-element Windkessel]. It acts at high frequencies and not at low ones [Westerhof et al. 2009, Section 3 The four-element Windkessel]. The modulus then rises without bound, against the measured plateau, and the inertance is in practice chosen so small that the effect is small [Westerhof et al. 2009, Section 3 The four-element Windkessel].

The two four-element models share a name and a list of parameters. Their inertances differ in meaning and size, so a value fitted with one must not be used in the other.

### The running example in time

Take a total resistance of 1.0 mmHg·s/mL, $Z_c = 0.05$ mmHg·s/mL, $C = 1.5$ mL/mmHg, and $p_v = 5$ mmHg. The sources are in §8. In the models with $Z_c$ in the steady path the distal resistance is $R_d = 1.0 - 0.05 = 0.95$. The parallel model has $L = 0.0075$ mmHg·s²/mL, the total of a published model of the arterial tree at 20 years. The series model has $L = 0.0005$, the inertance of the first 5 cm of the aorta (ours).

For the half-sine inflow each model has an exact periodic solution (details at the end of this section). It gives these pressures.

| Model                   | Systolic | Diastolic | Pulse pressure | Mean |
|-------------------------|----------|-----------|----------------|------|
| Two elements            | 105.0    | 74.1      | 31.0           | 89.0 |
| Three elements          | 111.2    | 70.3      | 40.9           | 89.0 |
| Four elements, parallel | 104.0    | 74.2      | 29.8           | 89.0 |
| Four elements, series   | 110.0    | 70.3      | 39.7           | 89.0 |

Pressures in mmHg, ours. *Systolic* and *diastolic* are the highest and lowest pressure of the beat, and *pulse pressure* is their difference.

All values lie within normal ranges quoted for adults, 90 to 140 mmHg [Heldt et al. 2002, Testing Hypotheses] and 60 to 90 mmHg [Heldt et al. 2002, Testing Hypotheses]. The mean is the same by construction, because over a periodic beat the compliance stores nothing and $\bar p = p_v + Z(0)\,\bar Q$. The pulse pressure differs by 11 mmHg between models with the same compliance. A compliance is therefore a property of a model as well as of an artery.

**Figure 2.** Four Windkessel models with the same inflow. Top: the half-sine inflow (grey area). Bottom: the aortic pressure. Three elements in ochre, two elements in grey and dashed, parallel inertance in teal, and series inertance in blue. *Try:* halve the compliance. The pulse pressure grows in all models and the mean stays at 89 mmHg. Then raise the total resistance and see the mean move. The steps of 1.9 mmHg in the blue curve when the valve opens and closes come from the corners of the half sine. The inflow is imposed, so the heart does not react to the pressure as it does in §5.

### Diastolic decay

After the valve closes the inflow is zero. In the models without a parallel inertance, the bed then drains as $$
p(t) - p_v = \left(p(t_0) - p_v\right)e^{-(t - t_0)/\tau}, \qquad \tau = R_d\,C .
$$ In the example $\tau = 0.95\times1.5 = 1.43$ s, longer than the diastole of 0.53 s, so the pressure falls by only a third of its excess before the next beat (ours). With a parallel inertance, a second and faster decay is added. A measured value of 1.9 s [Heldt et al. 2002, Parameter Assignments] is quoted for the arterial system by the authors of a closed-loop model, who chose a compliance of 2.0 mL/mmHg to reproduce it.

In a comparison with a model of 55 arteries, a single compartment captured the diastolic decay precisely and the systolic pressure poorly [Epstein et al. 2015, Normotensive 55-Artery Model], because during diastole pressure changes can be assumed to be synchronous throughout the arterial tree [Alastruey et al. 2023, A Different types of pulse waves].

### Impedance of the four models

Figure 3 shows the same models in frequency. At 1.2 Hz the two-element modulus is 0.088 mmHg·s/mL and the three-element modulus 0.105. At 12 Hz they are 0.009 and 0.051, a factor of nearly six (ours).

The parallel inertance is described as affecting only the mean term and very low frequencies [Westerhof et al. 2009, Section 3 The four-element Windkessel]. With the values used here it reaches further. $\omega L$ equals $Z_c$ at 1.06 Hz, just below the heart rate, and at 1.2 Hz the modulus is 0.072 against 0.105 without the inertance (ours). This is why its pulse pressure differs so much from that of the three-element model. The exact size matters less. Variations of the inertance by 50% have limited impact [Alastruey et al. 2023, 2.2.3. Heart models and elastance] in the four-element model of another review, and here they change the pulse pressure from 29.8 to 26.0 or 32.6 mmHg (ours).

**Figure 3.** Input impedance of the four models against frequency: modulus (top, logarithmic scale) and phase (bottom). Dots mark the harmonics of the heart rate, the only frequencies present in a periodic beat. *Try:* raise the series inertance and watch the blue modulus leave the plateau at $Z_c$. Then raise the parallel inertance: the teal curve moves towards the ochre one. When it is small, the teal curve follows the two-element curve at low frequency, dips where inertance and compliance resonate, and returns to the plateau. No model contains a reflection, so the curves are smooth.

The oscillations of a measured impedance are not represented by the three-element model [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel]. In time, this means that the inflection point and the augmentation of the aortic pressure are missing [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel]. Augmentation is a second rise of the pressure late in systole, and the inflection point marks its start. Both come from reflected waves, which need a length (§6).

Even so, the predicted waveforms are close to the measured pressures [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel]. Another review is more reserved. It judges that the model represents the load on the heart well for the stroke volume, the work, and the systolic and diastolic pressure [Shi et al. 2011, Mono-compartment descriptions], but that it underestimates the peak flow and does not give realistic waveforms [Shi et al. 2011, Mono-compartment descriptions] in comparison with a realistic model of the arterial impedance and the same contraction of the ventricle.

#### Periodic solution for a half sine (research level)

Let $y_\tau(t)$ be the periodic solution of $\tau\dot y + y = Q$, a smoothed and delayed copy of the flow. With $a = \pi/T_s$, ejection time $T_s$, and peak flow $Q_{\max}$, $$
y_\tau(t) = \frac{Q_{\max}\,(\sin at - a\tau\cos at)}{1 + a^2\tau^2} + K e^{-t/\tau}, \qquad
K = \frac{Q_{\max}\,a\tau}{1 + a^2\tau^2}\;\frac{1 + e^{-(T - T_s)/\tau}}{1 - e^{-T/\tau}}
$$ during ejection, followed by exponential decay. The bed pressure is $p_C = p_v + R_d\,y_{R_dC}$, and the parallel pair adds $Z_c\,(Q - y_{L/Z_c})$ (ours).

#### Disagreement on the fourth element (research level)

**Which topology.** One review reports, from in-vivo comparisons, that one of the two four-element models reproduces impedance data best [Shi et al. 2011, Mono-compartment descriptions]. It adds that the parameters of four elements are much more difficult to identify than those of three [Shi et al. 2011, Mono-compartment descriptions]. One of the two studies it cites measured infants and children. The review attributes the other model to the group that proposed the total inertance [Shi et al. 2011, Mono-compartment descriptions], so the one that fitted best is probably the series form. This is our reading: the circuits are drawn only in a figure that was not available to us, and the review spells their labels in two ways. A review that shares authors with the paper on the total inertance makes the same objection and concludes that the inertance is very difficult to estimate, which is an argument for three elements [Westerhof et al. 2009, Section 3 The four-element Windkessel].

**Decay with a parallel inertance.** When the inflow stops, the flow in the inertance continues through $Z_c$ and dies out with the time constant $L/Z_c = 0.15$ s. The pressure at the entrance is lowered during this time, and the decay looks slower. In the example $R_dC$ is 1.50 s, and a straight line through the logarithm of $p - p_v$ gives 1.80 s if the fit starts 10% of a period after valve closure, the delay recommended for such fits [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance] (ours). The bias is a property of this model. Whether it occurs in arteries is not tested here.

**Non-constant elements.** Compliance and resistance depend on pressure. Constant values are called possibly justifiable for arteries, and not for veins, at least when these collapse [Shi et al. 2011, Pressure-dependent constitutive equations and vessel properties].

## 3. Distal and total resistance

**In short.** The average pressure in the aorta tells us the total resistance of the circulation. A model with several elements divides this total among them. If the total is given to one element and the others are added on top, the model has too much resistance and the average pressure comes out too high.

Suppose a mean aortic pressure of 89 mmHg, a venous pressure of 5 mmHg, and a mean flow of 84 mL/s have been measured. The total resistance is $$
R_T = \frac{\bar p - p_v}{\bar Q} = \frac{89 - 5}{84} = 1.0\ \text{mmHg·s/mL} .
$$ In the three-element model the ratio of mean pressure to mean flow is $R + Z_c$ [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel]. The distal resistance is therefore $R_d = R_T - Z_c = 0.95$, and not 1.0. With $R_d = R_T$ the model returns a mean pressure of 93.2 mmHg instead of 89. Systolic and diastolic pressure rise by the same 4.2 mmHg, and the pulse pressure hardly changes (ours). The error has the size $$
\Delta\bar p = Z_c\,\bar Q , \qquad \frac{\Delta\bar p}{\bar p - p_v} = \frac{Z_c}{R_T} .
$$ For the aorta this is 5%, consistent with a characteristic impedance of about 5 to 7% of the peripheral resistance [Westerhof et al. 2009, Section 2 Improvement of Frank's Windkessel: the three-element Windkessel].

Which models need the correction follows from the column $Z(0)$ of the table in §2. The three-element and the series model do. The two-element and the parallel model do not. Subtracting $Z_c$ there would make the mean pressure too low by the same amount. A resistance taken from a paper should therefore be traced to its model and its definition: mean pressure over mean flow, or the resistance element of a fitted circuit.

In a side branch, too, the two resistances must add up to the resistance that the branch presents to the mean flow.

## 4. Parameters that pressure and flow can separate

**In short.** Pressure alone can show how fast the arteries drain. It does not show whether this is due to a stiff reservoir with a high resistance or a soft one with a low resistance. A measurement of flow removes the ambiguity. Even with pressure and flow, two different models can fit equally well and give different values for the same quantity.

### Flow of unknown scale

If only the pressure is known, the three-element model has an exact symmetry. Multiply the flow by any factor $k$, divide $R_d$ and $Z_c$ by $k$, and multiply $C$ by $k$. Every pressure stays the same, at every time. A pressure waveform alone therefore determines neither the resistance nor the compliance. If in addition the venous pressure is known, and the inflow is known to be zero while the valve is closed, it determines the time constant $R_dC$ and the ratio $Z_c/R_d$. Without any knowledge of the flow it determines none of them, because every set of parameters reproduces the pressure with some inflow (ours). Figure 4 shows what a measurement of the flow adds. pn5 treats the same ambiguity for a single diastolic decay.

**Figure 4.** Misfit between the pressure of the running example and a three-element model with another total resistance and compliance. Light cells fit well. The cross marks the true values. With pressure alone, a valley of equally good fits follows the curve of constant product $R_TC$. *Try:* add the measured flow. The valley closes to a single minimum. Synthetic pressure without noise, venous pressure known, and $Z_c$ in a fixed proportion to the resistance. The shape of the inflow is assumed known, and without the flow measurement its size is free.

### Pressure and flow over a beat

The means give $R_T = (\bar p - p_v)/\bar Q$. The early rise, or the impedance at high frequency, gives $Z_c$, and so $R_d = R_T - Z_c$. The diastolic decay gives $\tau$, and then $C = \tau/R_d$.

Assume that the model is correct, the flow is known exactly, and the pressure is sampled at 100 Hz over one beat, 84 samples, with independent Gaussian noise of 2 mmHg. For small errors, the smallest standard errors of an unbiased estimate are then given by the Cramér–Rao bound (ours, method in cm9):

| Fitted parameters                       | $R_T$ | $C$ | $Z_c$ | $L$         | $p_v$ |
|-----------------------------------------|----------|----------|----------|------------------|----------|
| Three elements, $p_v$ known          | 0.3%     | 2.3%     | 3.4%     | Not in the model | Known    |
| Three elements, $p_v$ fitted         | 51%      | 2.4%     | 7.2%     | Not in the model | 43 mmHg  |
| Four elements, parallel, $p_v$ known | 0.3%     | 4.0%     | 8.3%     | 8.9%             | Known    |

First, resistance and venous pressure cannot both be read from one beat, because the mean pressure fixes only the sum $p_v + R_T\bar Q$. The errors in the second row are too large for the small-error approximation and mean “not determined from one beat”. Many beats would reduce them, because the diastolic decay bends towards $p_v$ (cm9). Knowing the venous pressure to 3 mmHg already reduces the error of $R_T$ to 3.6% (ours). The pressure towards which diastole decays is not easy to obtain, which makes estimates of $RC$ inaccurate [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance]. A fit that assumes decay to zero gives 1.52 s in place of 1.43 s (ours). Second, in the four-element model the inertance and $Z_c$ are the least certain. If the venous pressure is fitted too, the error of the inertance rises to 26% (ours), in line with reports that its estimate is usually poor [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance].

### Values that depend on the model

Generate the pressure with the parallel four-element model, $C = 1.5$ mL/mmHg and $Z_c = 0.05$ mmHg·s/mL, and fit the three-element model to it. The best fit is good, with a root-mean-square difference of 0.85 mmHg. Its compliance is 2.16, 44% too high, and its characteristic impedance 0.036, 28% too low (ours).

The same pattern is reported for measurements. One review states that the three-element model overestimates compliance [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance], citing a study of the pulmonary arteries of dogs and pigs. Another review quotes, for one human study, compliances of 1.28 to 2.48 [Shi et al. 2011, Parameter settings of 0D models], labelled *in vivo measured* without the method, and fitted ones of 1.75 to 5.16 mL/mmHg [Shi et al. 2011, Parameter settings of 0D models], with characteristic impedances of 0.058 to 0.070 [Shi et al. 2011, Parameter settings of 0D models] and 0.030 to 0.033 mmHg·s/mL [Shi et al. 2011, Parameter settings of 0D models].

A simpler estimate divides the stroke volume by the pulse pressure. It overestimates compliance, by up to 60%, because part of the stroke volume leaves during ejection [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance]. In the running example it gives 1.71 mL/mmHg for the three-element and 2.26 for the two-element pressure, 14% and 51% above the true 1.5 (ours). A direct check is impossible, since it would require sealing off the arterial tree [Alastruey et al. 2023, 3.2.4. Compliance].

As elements are added the problem grows. With insufficient data, more than one set of parameters can satisfy the same pressure and flow [Shi et al. 2011, Parameter settings of 0D models]. Methods for calibration and for deciding which parameters to fix are in cm9.

## 5. The heart and the closed loop

**In short.** So far the heart was a given flow. In the body the heart and the arteries settle the flow between them. A pumping chamber can be pictured as a balloon whose wall stiffens and softens once per beat. When it is soft it fills, and when it is stiff it pushes blood out. Valves let blood pass in one direction only. Connecting this chamber to the arteries and the veins gives a closed circuit in which no blood is lost. In it, a higher resistance raises the pressure and lowers the volume pumped with each beat. The main reason is that the heart ejects less against the higher pressure. In this small circuit the heart also fills less, because more blood stays in the arteries.

### A chamber with time-varying elastance

The elastance of a chamber is the inverse of its compliance: the rise of pressure per unit of added volume. In the most common heart model of integrated simulations [Shi et al. 2011, Integrated cardiovascular system models], the ventricular pressure is a function of the elastance and of the volume beyond an unstressed value [Shi et al. 2011, Isolated chamber models]: $$
p_{lv}(t) = E(t)\left(V(t) - V_0\right), \qquad E(t) = E_{\min} + (E_{\max} - E_{\min})\,e(t) .
$$ Here $V$ is the volume of the left ventricle, $V_0$ the volume at which it exerts no pressure, and $e(t)$ an activation curve between 0 and 1. The ventricle cycles from a low elastance in diastole to a high elastance at the end of systole [Walley 2016, Time-varying elastance]. With $E_{\min} = 0.06$ [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…] and $E_{\max} = 2.0$ mmHg/mL [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…], a volume of 122 mL above $V_0$ gives 7.3 mmHg when relaxed and 244 mmHg if it could not eject (ours).

The activation is a “double Hill” curve [Fu et al. 2020, The Heart, ‘Ventricle’]. It reaches its maximum at $t_{\max} = 0.15\,T + 0.2$ s [Fu et al. 2020, The Heart, ‘Ventricle’], which is 0.325 s in the running example. Its shape constants are given in a review of heart models [Yusuf et al. 2026, Section 2.1 Deterministic Models, ‘2.1.1 Time-Varying Elastance Model’] (details below).

### Valves as diodes

The simplest valve is a diode with a resistance [Shi et al. 2011, Models of the heart valves]: for a forward pressure difference $\Delta p$ the flow is $\Delta p/R_v$, and for a backward one it is zero [Shi et al. 2011, Models of the heart valves]. In one formula, $$
Q_v = \frac{\max(\Delta p, 0)}{R_v} .
$$ The equation is no longer linear, and $E(t)$ varies in time. For both reasons the impedance of §2 cannot be used for the heart. The diode closes at once and without backflow, whereas aortic valves observed by ultrasound in 20 people after valve repair [Shi et al. 2011, Models of the heart valves] showed a rapid opening, a slow closing during mid-systole, and a rapid final closing [Shi et al. 2011, Models of the heart valves].

### The closed loop

Most of the blood only fills the vessels without stretching them (standard background, not read for this lecture). This *unstressed volume*, in one model an assumed 715 mL of the roughly 900 mL in the arteries [Heldt et al. 2002, Parameter Assignments], produces no pressure and drops out of the equations. The rest is the *stressed volume*. Three stressed volumes describe the smallest loop: those of the ventricle, of the arterial bed, and of the veins. The arteries are the three-element model of §2, and the veins are a second compliance $C_v$ with pressure $p_v$, which now varies. The right heart and the lungs are left out, and the veins feed the left ventricle directly. A constant $C_v$ assumes that the veins stay open. With mitral flow $Q_m$ and aortic flow $Q_a$, $$
\frac{dV}{dt} = Q_m - Q_a, \qquad
C\,\frac{dp_C}{dt} = Q_a - \frac{p_C - p_v}{R_d}, \qquad
C_v\,\frac{dp_v}{dt} = \frac{p_C - p_v}{R_d} - Q_m .
$$ The right-hand sides add to zero. The total stressed volume $V_s = (V - V_0) + C\,p_C + C_v\,p_v$ is therefore constant. It is a parameter that must be chosen, and the mean pressures depend on it. With $V_s = 320$ mL the stroke volume comes close to the 70 mL of the open model (ours).

After about five beats the solution repeats itself. The ventricle fills to 132 mL and empties to 63 mL, with a stroke volume of 69 mL. The ratio of stroke volume to filled volume, the ejection fraction, is 0.52. The aortic pressure is 112 over 71 mmHg with a mean of 91. The venous pressure is now a result, 8.8 mmHg on average, and not the 5 mmHg of the open model (ours).

Plotting $p_{lv}$ against $V$ gives a loop with four phases. The ventricle fills along the lower edge. It then contracts at constant volume [Walley 2016, Ventricular pressure–volume loops], ejects along the upper edge, and relaxes at constant volume. The upper left corner lies close to the line $p = E_{\max}(V - V_0)$, the end-systolic pressure–volume relation. In experiments on ventricles under different loads this relation is approximately a straight line [Walley 2016, The end-systolic pressure–volume relationship and Emax]. The area of the loop is the mechanical work of one beat [Walley 2016, Other features of pressure–volume relationships], here 0.95 J (ours).

**Figure 5.** A ventricle connected to the Windkessel and the veins, in the periodic state. Left: the pressure–volume loop (ochre), passed counter-clockwise, with the lines of greatest and least elastance (grey). The thin loop is the reference state. Right: ventricular (ochre) and aortic (teal) pressure over one beat. *Try:* raise the distal resistance to 1.45 mmHg·s/mL. The loop becomes taller and narrower: the pressure rises and the stroke volume falls. The ventricle fills less and empties less, and these two changes are not separate causes. Then halve the maximal elastance. The heart rate, the blood volume, and all other parameters stay fixed, so no reflex corrects the pressure.

### Imposed flow against closed loop

Raise the distal resistance from 0.95 to 1.45 mmHg·s/mL. With the imposed inflow of §2 the mean pressure would rise from 89 to 131 mmHg, since the same 84 mL/s must pass. In the closed loop the stroke volume falls from 69 to 52 mL, and the mean pressure rises only from 91 to 101 mmHg (ours). The ventricle now fills to 119 instead of 132 mL and empties to 67 instead of 63 mL (ours).

These volumes do not separate the causes, because a ventricle that fills less also empties further. To separate them, raise the resistance and add blood, here 37 mL, until the old filling is restored. The stroke volume then falls by 10.6 mL, the effect of the higher load. The reduced filling costs the other 6.1 mL. In the opposite order the load costs 9.5 and the filling 7.2 mL, so the load is the larger effect in both (ours).

The filling falls because the total volume is fixed and the arteries hold 17 mL more on average (ours). This second effect depends on the circuit. Here the systemic veins feed the left ventricle directly. In the loop of cm7, with a right heart and lungs between them, the filling hardly changes. Its numbers for the present loop differ slightly, since cm7 raises the resistance by 50% and this lecture to 1.45, or 53%.

A model with imposed inflow therefore tells which pressure belongs to a given flow, and not how the circulation responds. The closed loop does this only in part, since in the body reflexes change the heart rate, the resistance, and the contractility within seconds (cm7).

### Ejection time and peak flow

Ejection in our loop lasts 0.245 s with a peak flow of 486 mL/s, against 0.30 s and 367 mL/s imposed in the open model. The peak Reynolds number is 5,900, within the surveyed values (ours). The timing of the activation controls the ejection time, because the valve closes soon after the largest elastance. An earlier peak shortens the ejection at nearly the same pressures (details below), so plausible pressures alone do not validate the flow.

#### Activation curve, linearity of the elastance, unstressed volume, and larger loops (research level)

**Activation curve.** With $x = t/t_{\max}$ and $t$ counted from the start of contraction, we use $$
e(t) = 1.556\;\frac{(x/0.7)^{1.9}}{1 + (x/0.7)^{1.9}}\;\frac{1}{1 + (x/1.17)^{21.9}} .
$$ The first fraction rises early and the second one ends the contraction. The four shape constants are those of a published review [Yusuf et al. 2026, Section 2.1 Deterministic Models, ‘2.1.1 Time-Varying Elastance Model’], which rounds the factor to 1.55. With 1.556 the maximum equals 1, and it lies within 1 ms of $t_{\max}$ (ours). The review does not say from which hearts the constants were obtained. The formula for $t_{\max}$ comes from a model of patients with a congenital heart defect.

**Effect of an earlier peak.** A model with a heart period of 0.58 s [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…] lets the activation peak at 0.30 [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…] and end at 0.45 [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…] of the period. With these fractions and a half cosine, our loop peaks at 0.25 s and ejects for only 0.18 s, with a peak flow of 647 mL/s, at nearly the same stroke volume and mean pressure (ours).

**Straight lines.** The model assumes that at each moment of the beat pressure and volume lie on a straight line through one fixed point on the volume axis [Lankhaar et al. 2009, Introduction]. In measurements on five sheep [Lankhaar et al. 2009, Discussion] these curves were nonlinear, above all during isovolumic relaxation [Lankhaar et al. 2009, Discussion]. Yet six models, linear and nonlinear, did not differ much in how well they described the loops [Lankhaar et al. 2009, Discussion]. The filling curve is also not exactly linear, because the ventricle stiffens as it fills [Walley 2016, Time-varying elastance].

**Unstressed volume.** We take $V_0 = 10$ mL. Published models use very different values: 50 mL, as an assumption [Heldt et al. 2002, Parameter Assignments], in the model of standing up, and 5 mL [Fu et al. 2020, Determining the LPM Parameters, ‘TABLE 1’] in a model of patients with a congenital heart defect. In the equations above $V_0$ only shifts the loop along the volume axis. With 50 mL in place of 10 mL all pressures and the stroke volume stay the same, and the ejection fraction falls from 0.52 to 0.40 (ours). An ejection fraction computed by such a model is therefore only as good as its $V_0$.

**Sensitivity.** In an unregulated one-chamber loop, most outputs are dominated by the minimal elastance [Tlałka et al. 2024, One-chamber], which controls the filling. The minimum ventricular pressure is the exception [Tlałka et al. 2024, One-chamber].

**Larger loops.** A model with 12 compartments [Heldt et al. 2002, THE HEMODYNAMIC MODEL], two ventricles, and reflexes was built to simulate the response to standing up. Its authors note that it cannot simulate the propagation of pulse waves but gives realistic beat-by-beat values [Heldt et al. 2002, DISCUSSION].

## 6. The limit of a single pressure

**In short.** One compartment has one pressure, so its two ends rise and fall together. In a real artery the far end follows later, and its pulse is larger, because the wave is reflected where the vessels narrow and branch. Cutting the artery into several compartments brings this back. How many are needed depends on the question and on how fast the pressure changes.

### A tube as a test case

Take a uniform tube with the diameter of the ascending aorta, 30 cm long, without friction, with a wave speed of 5 m/s. At its end sits a three-element Windkessel whose values are chosen so that the whole system has the totals of §2: $R_T = 1.0$ mmHg·s/mL and $C = 1.5$ mL/mmHg. The tube itself holds 1.21 mL/mmHg of this compliance. For each harmonic the one-dimensional equations can be solved exactly (cm3), and the sum of the harmonics gives the pressure at both ends (ours).

The pressure at the inlet is 103 over 74 mmHg. At the outlet it is 108 over 71, with a lowest point that comes 60 ms later, the time of one transit. The pulse pressure grows from 29 to 37 mmHg along the tube while the mean stays the same. The reason is reflection: the resistance downstream is twenty times the characteristic impedance, and slow waves return from it with the same sign and nearly the same size.

### From one compartment to several

Now replace the tube by $n$ compartments, each with one pressure and the compliance $C_{\text{tube}}/n$, joined by $n - 1$ inertances $L_{\text{tube}}/n$, so a fraction $1/n$ of the inertance is left out.

| Compartments | Pulse pressure, inlet | Pulse pressure, outlet | RMS error, inlet | RMS error, outlet |
|--------------|-----------------------|------------------------|------------------|-------------------|
| 1            | 31.6                  | 31.6                   | 2.4              | 1.6               |
| 2            | 30.7                  | 33.6                   | 1.5              | 0.8               |
| 4            | 29.9                  | 36.1                   | 0.7              | 0.3               |
| 8            | 29.6                  | 36.7                   | 0.3              | 0.2               |
| Tube         | 29.1                  | 37.1                   | 0                | 0                 |

In mmHg, ours. The error is the root-mean-square difference from the tube over one beat.

One compartment gives the mean pressure exactly and the diastolic pressure to within 3 mmHg at both ends. It cannot show the growth of the pulse or its delay. Doubling the number of compartments roughly halves the error, as expected of a first-order discretisation of a linear one-dimensional system [Shi et al. 2011, 1D cardiovascular models]. This holds for the one-sided arrangement used here. With half of each inertance on either side of its compliance, four compartments have an error of 0.2 mmHg at both ends (ours). A chain of compartments is thus a coarse one-dimensional model.

**Figure 6.** A tube with a wave and its description by compartments. Top: the tube, divided into $n$ compartments of one pressure each. Bottom: the pressure at the inlet (teal) and the outlet (ochre). Thin lines are the exact solution, and thick lines the compartments. *Try:* start with one compartment, where the two thick lines coincide, and add compartments until they separate and follow the thin ones. The whole peripheral bed sits at the end of the tube, so nearly all of a slow wave is reflected at one point, 89% of its pressure at 1.2 Hz. In an artery the reflections are spread over many sites.

### The frequency at which one compartment fails

The same limit appears in the impedance. At the inlet of the tube the modulus falls to a deep minimum near 3.5 Hz, and then rises and falls again, as measured impedances do in a milder form. A wave that runs to the far end and back covers $2\ell$. At the frequency $c/(4\ell) = 4.2$ Hz this is half a wavelength, so the returning pressure nearly cancels the outgoing one at the inlet, while the flows add, and $\lvert Z\rvert$ is small. The minimum lies lower than 4.2 Hz because the compliance beyond the tube delays the reflection (ours). The three-element model with the same totals has no minimum, and at the third harmonic, 3.6 Hz, its modulus is nine times higher.

For the tube above, the inlet impedance of one compartment is 8% too high at a quarter of the frequency $c/(4\ell)$, and 46% at half of it (ours). As a working rule, one compartment is accurate to about a tenth up to a quarter of $c/(4\ell)$, where its length is a sixteenth of the wavelength.

The rule does not carry over to each compartment of a one-sided chain. Up to the frequency at which every compartment is a sixteenth of the wavelength long, the modulus is wrong by as much as 25, 91, and 40% for two, four, and eight compartments, the last two near the minimum. With half of each inertance on either side of its compliance, the largest error is 2 to 4% for one to eight compartments (ours). These numbers belong to this tube and are not a general bound.

For a path of 60 cm, $c/(4\ell)$ is 2.1 Hz, and a quarter of it lies below the heart rate. For the arterial system as a whole, one pressure is therefore a description of the mean, of slow changes, and of late diastole, when the wave has died out. Likewise, distributed models reduce to the Windkessel when the wavelength is long against the arterial tree [Westerhof et al. 2009, Section 5 Estimation of total arterial compliance].

Equal totals do not give equal pressures. The three-element model of §2, with the same $R_T$, $C$, and $Z_c$, has a pulse pressure of 41 mmHg against 29 at the inlet of this tube. With the same totals the two-element model has 31 and the parallel model 30 mmHg, closer to the tube (ours). This tube, with its load at one point, is not a model of the arterial system and does not rank the circuits. It shows that the elements have to be fitted to the entrance, and are then effective values (§4).

#### Input impedance of the tube (research level)

Let $Z_L$ be the impedance at the end of the tube and $Z_c = \rho c/A$. A wave that arrives there returns with the factor $\Gamma = (Z_L - Z_c)/(Z_L + Z_c)$, the reflection coefficient $\mathcal R$ of cm3 at one frequency, and it needs the time $2\ell/c$ for the way there and back. The sum of both waves at the inlet gives $$
Z_{\text{in}} = Z_c\,\frac{1 + \Gamma e^{-2i\omega\ell/c}}{1 - \Gamma e^{-2i\omega\ell/c}} = Z_c\,\frac{Z_L + iZ_c\tan(\omega\ell/c)}{Z_c + iZ_L\tan(\omega\ell/c)}
$$ (ours). The modulus is least where the phase of $\Gamma e^{-2i\omega\ell/c}$ is $-180°$. In the example the phase of $\Gamma$ is about $-30°$ near 3.5 Hz, so the travel has to supply only 150°, and the minimum lies at about $150/180$ of $c/(4\ell)$.

### What the quantity of interest requires

Whether the loss matters depends on the question.

- **Entrance of the arterial system.** In the comparison with 55 arteries of §2, the relative error of the aortic-root pressure stayed below 5% even when the whole tree was replaced by one two-element Windkessel [Epstein et al. 2015, Effect of Wave Reflections on Aortic Pressure and Flow Waveforms]. The error concerned the shape in systole and early diastole [Epstein et al. 2015, Effect of Wave Reflections on Aortic Pressure and Flow Waveforms].
- **Pressure elsewhere.** Pressures inside a fitted Windkessel have little meaning [Westerhof et al. 2009, Section 6 Windkessel as full description of the arterial system], so $p_C$ is not the pressure in the arm or the leg. Wave travel and the distribution of flow cannot be studied [Westerhof et al. 2009, Section 7 Limitation of the Windkessels].
- **Pressures and flows in a network.** Compartments placed along the vessels of a patient’s geometry come close to three-dimensional simulations on average. In a comparison on 72 cardiovascular models [Pegolotti et al. 2023, Section 1 Introduction], zero-dimensional networks differed from three-dimensional simulations by 2.1% in pressure and 3.9% in flow on average, and one-dimensional models by 1.8% and 3.4% [Pegolotti et al. 2023, Section 1 Introduction]. The reference simulations had rigid walls [Pegolotti et al. 2023, Appendix A Details on one-dimensional models], so the comparison tests pressure losses and not storage or waves (cm3). The paper that reports these numbers adds that such models sometimes perform poorly, because they miss pressure losses at junctions and rely on empirical laws at a stenosis or an aneurysm [Pegolotti et al. 2023, Section 1 Introduction].
- **Local flow.** Profiles, separation, and wall shear stress are absent from every model of this lecture (cm4, cm5).

## 7. Windkessels as outlet conditions

**In short.** A detailed simulation covers only a short piece of the arteries and must be told what lies beyond its ends. A small Windkessel at each outlet can play this part. It decides how the blood divides between the branches and how the pressure rises and falls.

A three-dimensional or one-dimensional model of a few vessels ends at artificial cuts. If the same pressure is imposed at all outlets, the flow divides according to the resistance of the modelled branches alone [Vignon-Clementel et al. 2006, 1. Introduction], although most of the resistance lies beyond the cuts. In a model of the aortic bifurcation with a narrowing in one branch, a constant outlet pressure sent about 70% of the flow to the normal side and 30% to the narrowed side [Vignon-Clementel et al. 2006, 3. Results]. Equal outlet impedances with a physiological resistance gave 50% to each [Vignon-Clementel et al. 2006, 3. Results].

A resistance alone corrects the division of the flow but not the pulse. In a model of a carotid artery in the same paper it led to an unrealistically large pressure amplitude [Vignon-Clementel et al. 2006, 3. Results], because pressure then follows the flow without storage. With the three-element model, $R_d + Z_c$ sets the mean, $C$ mainly the pulse, and $Z_c$ the response to a fast wave. If $Z_c$ equals the characteristic impedance of the vessel that is cut, fast waves leave without reflection, since the bed contributes nothing at high frequency (ours, from $Z(\infty) = Z_c$). Windkessel models, also with more than two elements [Alastruey et al. 2023, 2.2.2. The Windkessel model], are common choices for outflow conditions [Alastruey et al. 2023, 2.2.2. The Windkessel model].

Two cautions follow from the earlier sections. The compliance already contained in deforming three-dimensional or one-dimensional vessels must be subtracted from the total, as was done for the tube in §6. And as a model of a peripheral bed the three-element circuit is a very rough representation, because the characteristic impedance is a real quantity only for large vessels [Westerhof et al. 2009, Section 4 Use and clinical relevance of the Windkessel]. How the two models exchange pressure and flow, and what can go wrong, is the subject of cm7.

## 8. Parameter values and their sources

**In short.** The numbers of a lumped model are not properties that can be looked up. They depend on the person, on the model they were fitted with, and on how they were obtained. The table gives the values used here and says which of them were measured, assumed, or copied.

| Parameter                                                 | Used here | Published values                                                                                                                                                                                                                             | Status in the source                                                                                                                                                                                                                    |
|-----------------------------------------------------------|-----------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Total resistance $R_T$ (mmHg·s/mL)                     | 1.0       | 1.0 [Heldt et al. 2002, Parameter Assignments], with a normal range of 0.68 to 1.05 [Heldt et al. 2002, Testing Hypotheses]                                                                                                                  | Set by the authors, range copied from a reference                                                                                                                                                                                       |
| Wave speed $c$ (m/s)                                 | 5         | About 5 at 20 years [Westerhof et al. 2020, Pulse Wave Velocity]                                                                                                                                                                             | Measured between the carotid and the femoral artery, reported second-hand                                                                                                                                                               |
| Characteristic impedance $Z_c$ (mmHg·s/mL)             | 0.05      | 0.058 to 0.070 [Shi et al. 2011, Parameter settings of 0D models], and 0.035 to 0.109 [Shi et al. 2011, Parameter settings of 0D models]                                                                                                     | Two entries of a review’s table of human data. The first is labelled “in vivo measured”, method not stated. The second comes from a four-element model, in a study whose title names a mathematical model of pressure-overloaded hearts |
| Arterial compliance $C$ (mL/mmHg)                    | 1.5       | 1.28 to 2.48 [Shi et al. 2011, Parameter settings of 0D models], 0.68 to 1.32 [Shi et al. 2011, Parameter settings of 0D models], and 2.0 [Heldt et al. 2002, Parameter Assignments]                                                         | The same two entries, and a value chosen to match a decay time                                                                                                                                                                          |
| Total inertance $L$, parallel (mmHg·s²/mL)           | 0.0075    | 10.0 g/cm⁴ at 20 years [Westerhof et al. 2020, Results]                                                                                                                                                                                      | Computed from a model of the arterial tree                                                                                                                                                                                              |
| Venous pressure $p_v$ (mmHg)                           | 5         | 5, right filling pressure [Heldt et al. 2002, Parameter Assignments]                                                                                                                                                                         | Assumed                                                                                                                                                                                                                                 |
| Elastance $E_{\min}$, $E_{\max}$ (mmHg/mL)                    | 0.06, 2.0 | 0.06 [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…], 2.00 [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…] | Model values, copied from a reference                                                                                                                                                                                                   |
| Time of the largest elastance $t_{\max}$ (s)                | 0.325     | $0.15\,T + 0.2$ [Fu et al. 2020, The Heart, ‘Ventricle’]                                                                                                                                                                                            | Formula of a model for patients with a heart defect                                                                                                                                                                                     |
| Venous compliance $C_v$ (mL/mmHg)                      | 11        | 11.0 [Tlałka et al. 2024, Mechanical one-chamber model, ‘Mechanical parameters for cardiovascular one-chamber (1CH)…]                                                                                                                        | Model value, copied, loop without lungs                                                                                                                                                                                                 |
| Valve resistance $R_v$ (mmHg·s/mL)                     | 0.01      | 0.01, inflow of the left ventricle [Heldt et al. 2002, Parameter Assignments]                                                                                                                                                                | Chosen from earlier estimates                                                                                                                                                                                                           |
| Unstressed volume $V_0$, stressed volume $V_s$ (mL) | 10, 320   | See §5                                                                                                                                                                                                                                       | Our choices                                                                                                                                                                                                                             |

The value of $Z_c$ is our estimate $\rho c/A$ with the wave speed of the table and the diameter of cm1, 0.049, rounded. The speed is a regional value and probably an overestimate for the aorta (cm3). The estimate of $Z_c$ lies below the range of the first study, whose resistances of 0.63 to 0.79 mmHg·s/mL are also lower than ours, and inside that of the second, whose values were obtained with a four-element circuit (§2) and whose compliances are lower. The venous pressure of the table holds for §1 to §4 and §6, and is a result in §5. Since $Z_c$ goes with the inverse square of the diameter, an aorta of 29 mm instead of 32 mm would give 0.060 (ours).

None of these values describes a particular person. The effect of uncertain parameters is the subject of cm9.

#### Printed units of one source (research level)

The source of the inertance also lists, for 20 years, $Z_c = 80$ and $R = 1425$ g·cm⁻⁴·s⁻¹, which are 0.060 and 1.07 mmHg·s/mL, and a compliance of 2.459 in a unit that would make $RC$ almost one hour. The values make sense only with a factor of 10⁻³ missing from the printed unit: 3.3 mL/mmHg and $RC = 3.5$ s (ours). Even so the compliance is above both ranges of the table, and the authors suggest, mainly for the younger ages, that the stiffness of their model is too low [Westerhof et al. 2020, Discussion]. We do not use it. The inertance does not depend on the stiffness.

## 9. Summary and defaults

**In short.** A handful of numbers describes the mean pressure, the pulse at the entrance of the arteries, and the slow fall of pressure between beats. It does not describe the travel of the pulse. Use one compartment for the whole arterial system when the question is about the heart and its load, and several, or a model with a length, when the place matters.

- **Elements.** A segment has a compliance, an inertance, and a resistance. Inertia exceeds friction where Wo is above about 2.5 to 3, at 1.2 Hz in vessels wider than 3 to 4 mm. The steady resistance formula holds for the mean flow and for small Wo.
- **Model.** Start with three elements for the load of the heart. They reproduce the plateau of the impedance, but the reviews disagree on their waveforms (§2), and in the tube of §6 two elements come closer to the pulse pressure. Two elements are enough for the mean pressure and the diastolic decay. A fourth element needs a stated topology and a reason.
- **Resistance.** Compute $R_T = (\bar p - p_v)/\bar Q$ first, then set $R_d = R_T - Z_c$ in the three-element model. Check that the mean pressure comes out right.
- **Estimation.** Pressure alone gives $R_dC$, if the venous pressure is known. Pressure and flow give $R_T$, $C$, and $Z_c$ if the venous pressure is known. Report the model together with the values.
- **Heart.** Use a closed loop when the question is how the circulation responds to a change. Check the flow as well as the pressure.
- **Limit.** For an error of about a tenth in the impedance at some harmonic, a single compartment must be shorter than about a sixteenth of the wavelength there. In a chain, put half of each inertance on either side of its compliance. In the tube of §6 compartments of this length then give errors of 2 to 4%, against up to about 90% with the one-sided arrangement (ours). This is one tube and not a general bound.

## 10. Open questions

- **The fourth element.** One review reports that one of the two four-element models reproduces impedance data best. It adds that its parameters are much more difficult to identify, which is also the argument of another review for three elements (§2). The texts read for this lecture contain no comparison of the two four-element models in adults. A comparison on common data would settle the question.
- **The meaning of fitted compliance.** A compliance that depends on the model cannot be compared between studies that used different models. It is not clear how a common definition should be anchored, since total compliance cannot be measured directly.
- **Number of compartments.** The quarter-wavelength rule of §6 comes from one uniform tube without friction. How it carries over to a branching and tapering tree has to be tested with the models of cm3.
- **Constant elements under changing load.** Resistance, compliance, and elastance are fixed here. How far a model calibrated at rest predicts exercise or a change of posture depends on regulation that the model does not contain.

## 11. Check yourself

1.  A carotid segment is 8 mm wide and 5 cm long. Which is larger at 1.2 Hz, the pressure difference due to inertia or that due to friction, and by what factor? Use $\omega L/R = \mathrm{Wo}^2/8$ and Wo = 6.0.
2.  At very high frequency, which of the four Windkessel models have an impedance that settles at $Z_c$? Which goes to zero, and which grows without bound?
3.  Mean aortic pressure is 89 mmHg, venous pressure 5 mmHg, mean flow 84 mL/s, and $Z_c = 0.05$ mmHg·s/mL. Which distal resistance belongs in the three-element model, and which in the parallel four-element model?
4.  An arterial pressure waveform is known at every moment of the beat, but the flow was not measured. Which combinations of $R_d$, $C$, and $Z_c$ can be determined?
5.  The distal resistance rises by about half. Why does a model with imposed inflow predict a larger rise of mean pressure than a closed loop?
6.  Can a single compartment show that the pulse pressure is larger in the abdominal aorta than at the heart? What has to be changed?

Answers

1.  Inertia, by a factor of about 4.5 ($6.0^2/8$). The true factor is smaller, about 3.7 for the parts out of phase and in phase with the flow, because friction in oscillating flow exceeds the steady value at this Womersley number (§1).
2.  The three-element model and the four-element model with parallel inertance settle at $Z_c$. The two-element impedance goes to zero, and the one with series inertance grows without bound (§2).
3.  The total is $84/84 = 1.0$ mmHg·s/mL. The three-element model needs $1.0 - 0.05 = 0.95$. The parallel model needs 1.0, because its inertance carries the steady flow past $Z_c$ (§3).
4.  The time constant $R_dC$ and the ratio $Z_c/R_d$, provided that the venous pressure is known and that no blood enters while the valve is closed. Scaling the flow by $k$, the resistances by $1/k$, and the compliance by $k$ leaves the pressure unchanged (§4).
5.  With imposed inflow the same flow has to pass through the higher resistance. In the closed loop the ventricle ejects less against the higher pressure. It also fills less, because the arteries keep more of a fixed volume of blood. The stroke volume falls from 69 to 52 mL in the example, and about 11 of the 17 mL are due to the higher load at unchanged filling (§5).
6.  No. It has one pressure. Dividing the aorta into several compartments joined by inertances, or using a one-dimensional model, allows the wave to be reflected and the pulse to grow (§6).

## References

- Alastruey et al. 2023. REVIEW. https://ris.utwente.nl/ws/files/307824789/ajpheart.00705.2022.pdf
- Epstein et al. 2015. Reducing the number of parameters in 1D arterial blood flow modeling: less is more for patient-specific simulations. https://pmc.ncbi.nlm.nih.gov/articles/PMC4491523/
- Fu et al. 2020. Numerical Simulation of the Effect of Pulmonary Vascular Resistance on the Hemodynamics of Reoperation After Failure of One and a Half Ventricle Repair. https://pmc.ncbi.nlm.nih.gov/articles/PMC7090855/
- Heldt et al. 2002. Computational modeling of cardiovascular response to orthostatic stress. https://incci.mit.edu/wp-content/uploads/2024/07/heldt-et-al-2002-computational-modeling-of-cardiovascular-response-to-orthostatic-stress.pdf
- Lankhaar et al. 2009. Modeling the Instantaneous Pressure–Volume Relation of the Left Ventricle: A Comparison of Six Models. https://pmc.ncbi.nlm.nih.gov/articles/PMC3233835/
- Pegolotti et al. 2023. Learning Reduced-Order Models for Cardiovascular Simulations with Graph Neural Networks. https://arxiv.org/abs/2303.07310
- Shi et al. 2011. Review of Zero-D and 1-D Models of Blood Flow in the Cardiovascular System. https://pmc.ncbi.nlm.nih.gov/articles/PMC3103466/
- Tlałka et al. 2024. Sensitivity analysis of closed-loop one-chamber and four-chamber models with baroreflex. https://pmc.ncbi.nlm.nih.gov/articles/PMC11706439/
- Vignon-Clementel et al. 2006. Outflow boundary conditions for three-dimensional finite element modeling of blood flow and pressure in arteries. https://bloodflow.engin.umich.edu/wp-content/uploads/sites/165/2014/08/BC-CMAME-2006.pdf
- Walley 2016. Left ventricular function: time-varying elastance and left ventricular aortic coupling. https://pmc.ncbi.nlm.nih.gov/articles/PMC5018161/
- Westerhof et al. 2009. The arterial Windkessel. https://link.springer.com/content/pdf/10.1007/s11517-008-0359-2.pdf
- Westerhof et al. 2020. Pressure and Flow Relations in the Systemic Arterial Tree Throughout Development From Newborn to Adult. https://pmc.ncbi.nlm.nih.gov/articles/PMC7248228/
- Williamson et al. 2024. Literature Survey for In-Vivo Reynolds and Womersley Numbers of Various Arteries and Implications for Compliant In-Vitro Modelling. https://pmc.ncbi.nlm.nih.gov/articles/PMC11319390/
- Yusuf et al. 2026. Advances in Modeling Techniques for Ventricular Assist Devices: A Comprehensive Review and Future Directions. https://arxiv.org/abs/2609.20518
