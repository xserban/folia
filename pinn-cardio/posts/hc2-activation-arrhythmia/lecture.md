# Electrical activation and arrhythmia

Source: https://xserban.github.io/folia/pinn-cardio/posts/hc2-activation-arrhythmia/ · Version 0.12 (2026-12-30) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Stanciulescu and Vatasescu 2024, 1. Introduction], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how an electrical wave can circle in a scar of the heart, how the place for an ablation is chosen, and what models learned from data contribute to this choice. The lecture assumes that you know neural networks and vectors. Medical terms are explained where they are first used. Lecture 1 describes how the evidence for such models is judged, and pn1 and pn2 in the series on physics-informed networks explain the two kinds of learned model in detail.*

## Introduction

An infarction leaves a scar in the wall of the heart. Years later, this scar can cause a dangerous fast rhythm of the main chambers, called ventricular tachycardia (VT). An implanted defibrillator can end an episode, but it does not prevent the next one, because the scar remains as it was [Stanciulescu and Vatasescu 2024, 1. Introduction]. The alternative considered here is catheter ablation, in which a thin instrument is advanced into the heart and destroys a small area of tissue. For patients with coronary artery disease whose VT keeps returning with symptoms in spite of the drug amiodarone, the European guideline of 2022 recommends it in its strongest class [Stanciulescu and Vatasescu 2024, 5. Indications for VT Ablation], according to a review. The American guideline of 2017 (Al-Khatib et al. 2018 (AHA/ACC/HRS guideline, record)) gives drugs a stronger recommendation than ablation [Stanciulescu and Vatasescu 2024, 5. Indications for VT Ablation], according to the same review, which does not say whether this comparison concerns the same patients. The difficult question is which area.

**A made-up patient.** A man of 66 had a large infarction eleven years ago. He has a defibrillator, and in the past three months it had to end five episodes of VT, although he takes a drug against them. A computed tomography (CT) scan shows a thin, scarred region in the wall of the left ventricle. His team has decided on an ablation. The scar measures several centimetres, and one lesion of the catheter only several millimetres. The team therefore has to choose where to place the lesions. The patient and all his numbers were invented by us.

| Line              | For this patient                                                                                                                                          |
|:------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Decision**      | At which places in the scar should the lesions be made?                                                                                                   |
| **Measured**      | The scar in the CT scan, the electrocardiogram during an episode, and arrival times of the electrical wave at some hundred points touched by the catheter |
| **Assumed**       | The speed of the wave, the direction of the muscle fibres, and the wall thickness below which tissue counts as scar                                       |
| **Computed**      | A complete map of arrival times, the paths on which a wave can circle, and the place at which such a path can be cut                                      |
| **Compared with** | The usual procedure, in which a cardiologist specialised in heart rhythm (electrophysiologist) finds the place with the catheter and without a model      |

A learned model can enter at several points. It can complete the map from few measurements, estimate the direction of the fibres, or replace the slow solver that searches for the circling paths. Programs that interpret recorded signals and return a place, but no map or path of the wave, are a different kind, and two clinical studies of them are told in §7. This lecture takes the uses of the first kind one after the other and asks each time what the network adds to a calculation or a measurement that is available without it.

Two studies accompany the example. One trained an operator on the simulated activation of hearts from about a thousand scans. The other compared a classical model with the recorded arrhythmias of fourteen patients. The first has many heart shapes and no measured rhythm. The second has measured rhythms and no learned model of the wave.

**Outline.** §1 explains the circuit in the scar and calculates when it can persist. §2 completes a map from few points, and §3 derives the direction of the fibres from three speeds, which is the main calculation. §4 shows why a good fit of the voltage does not confirm the tissue parameters. §5 describes the operator for many hearts, and §6 applies such models to the place of a pacemaker lead. §7 turns to patients: the fourteen cases and the trials of guided ablation. §8 asks what can be learned from the electrocardiogram alone.

**To remember.** The target of the ablation is a path that keeps the wave circling, and not the scar as a whole. Judge a model in this lecture by whether it finds this path in a patient, and not only by its error in arrival times.

## Background

**Activation.** At rest, the inside of a heart muscle cell is about 80 millivolts negative against the outside. A sufficient stimulus reverses this voltage for a fraction of a second, and the cell contracts. This change is the action potential. It excites the neighbouring cells, so a wave travels through the muscle. The time at which it reaches a point is the activation time of this point, here also called arrival time and written $t_a$. After the wave has passed, the tissue cannot be excited again until it has recovered. We call this period the recovery time. In the clinic it is called the refractory period.

**Fibres.** Heart muscle consists of elongated cells that are aligned locally. The wave travels faster along them than across them. A model therefore needs two speeds, $v_\ell$ along the fibres and $v_t$ across them, and the direction of the fibres at every point.

**Catheter maps.** During a procedure, an electrode at the tip of a catheter touches the inner surface of the heart and records a local voltage, the electrogram. Its position and the arrival time are stored. Many points give a map. The size of the signal is mapped as well: above 1.5 millivolts it is considered normal, and below 0.5 it suggests dense scar [Stanciulescu and Vatasescu 2024, 3.6. Substrate Mapping].

**Electrocardiogram (ECG).** Electrodes on the skin record the sum of the electrical activity of the whole heart. The large deflection caused by the activation of the ventricles is the QRS complex. Its shape depends on where the wave starts and how it spreads.

**Two levels of equations.** The monodomain model describes the voltage $V$ at every point and instant, with one equation for its spread and further ones for the reaction of the cells. It is detailed and expensive, because the voltage rises within a very short distance and the mesh has to resolve this. The eikonal equation describes only the arrival times. It states that the arrival time increases more rapidly with distance where the wave is slow. In tissue with one speed $v$ in all directions it reads

$$
v\,|\nabla t_a| = 1 .
$$

Here $\nabla t_a$ is the gradient of the arrival time, in milliseconds per millimetre. With a speed of 0.6 mm/ms, the arrival time increases by 1.7 ms per millimetre. The unit mm/ms equals metres per second. The derivation of both models belongs to cm11 (§§2 and 4) in the series on computational cardiovascular modelling.

**Two kinds of learned model.** A physics-informed neural network (PINN) is trained for one heart. It has to match the measured points, and it is penalised where it violates an equation (see pn1 in the series on physics-informed networks). A neural operator is trained once on many solved cases, and then computes the answer for a new heart in one evaluation (see pn2 in the same series). The first is used here to infer unknown properties of one patient, the second to replace a slow solver.

**To remember.** Arrival times contain the speed of the wave. They do not say directly why the wave is slow at a place: scar, fibre direction, and a detour can all delay it.

## 1. The circuit in a scar

**In short.** After an infarction, strands of living tissue can remain inside the scar and conduct slowly. A wave can then circle through such a corridor and back through healthy tissue. It persists only if one trip lasts longer than the tissue needs to recover. In our made-up patient this holds with the slow corridor, and it would not hold on the same path without it. Cutting the corridor ends the circuit, and this is the purpose of the ablation.

### The path and its parts

A scar after an infarction is rarely uniform. Dense scar does not conduct. Between its parts, and at its edge, living cells can remain. Such a corridor between two areas of dense scar is called an isthmus. A wave can enter it at one end, leave it at the other, spread through the healthy muscle around the scar, and arrive at the entrance again. If the tissue there has recovered, the wave enters once more. This is called re-entry. The parts of such a circuit were described from recordings in patients in 1993: an exit, a central isthmus, an entrance, loops inside and outside the scar, and side branches that take no part [Stanciulescu and Vatasescu 2024, 2. Retrospective Analysis and Historical Overview].

The parts are not equally suitable as targets. Ablation at the entrance, the isthmus, or the exit can end the tachycardia, and ablation of a loop or a side branch has not been shown to do so [Stanciulescu and Vatasescu 2024, 3.4. Entrainment Mapping]. The reason is geometric. The isthmus is narrow and every wave has to pass through it. The outer loop is wide, and a wave can go round a lesion.

### Length, speed, and recovery

Whether a wave can circle on a path that is fixed by the scar depends on two times. The first is the duration of one trip. The second is the recovery time $T_r$ of the tissue. The front of the wave meets excitable tissue only if the trip takes longer:

$$
\frac{L_1}{v_1} + \frac{L_2}{v_2} > T_r .
$$

Here $L_1$ and $v_1$ are the length and speed in healthy tissue, and $L_2$ and $v_2$ those in the isthmus. If the speed $v$ is the same everywhere, the condition becomes $L > v\,T_r$: the circuit must be longer than speed times recovery time. The product $v\,T_r$ is the length of tissue that is still recovering behind the front.

For the patient we assume an isthmus of 30 mm with a speed of 0.15 mm/ms and a path of 90 mm through healthy tissue with 0.6 mm/ms. The recovery time is 250 ms everywhere. One trip then lasts 350 ms, which corresponds to a pulse of 171 beats per minute. When the wave returns, the tissue has been excitable for 100 ms, and the circuit persists.

> **Calculation.** One trip around the circuit: Healthy tissue: 90 mm ÷ 0.6 mm/ms = 150 ms; Isthmus: 30 mm ÷ 0.15 mm/ms = 200 ms; Together: 350 ms, or 60,000 ÷ 350 = 171 beats per minute

With healthy speed in the whole path, the same 120 mm would take only 200 ms. The wave would meet tissue that is still recovering, and it would stop. A circuit at this speed would need at least 150 mm. The isthmus makes the circuit possible once its speed falls below 0.3 mm/ms.

> **Calculation.** The same path without a slow part: 120 mm ÷ 0.6 mm/ms = 200 ms, less than 250 ms; Shortest path at this speed: 0.6 mm/ms × 250 ms = 150 mm

> **Calculation.** Speed at which the circuit becomes possible: Left for the isthmus: 250 ms − 150 ms = 100 ms; 30 mm ÷ 100 ms = 0.3 mm/ms

The values are ours, but not arbitrary. The model of fourteen patients by Qadri et al. (§7) uses 0.63 mm/ms along the fibres, 0.30 across them, and 0.15 in the border zone [Qadri et al. 2026, Electrophysiological modeling], the partly damaged tissue around the dense scar. The recovery time is a round number chosen by us. In reality it varies between places and becomes shorter at a fast rate.

**Figure 1.** A wave persists on this path only if one trip lasts longer than the recovery. The scar is grey, the isthmus runs between its two halves, and the wave returns around the upper one. The coloured band is the tissue still recovering behind the front, and the thin line is tissue that can be excited again. *Try:* raise the speed in the isthmus above 0.3 mm/ms, lengthen the recovery as some drugs do, or cut the isthmus. *Simplified:* one flat path with two speeds and one recovery time, our values. In a real scar there are often several corridors, and a cut can leave another circuit.

The condition also shows how a drug can act. One that lengthens the recovery beyond 350 ms would end this circuit. One that slows the wave would lengthen the trip and could stabilise it. The same calculation therefore explains why the effect of a drug cannot be judged without knowing the circuit.

### Finding the isthmus in the clinic

The most direct method is to start the tachycardia during the procedure and to follow the wave with the catheter. It requires a patient whose circulation tolerates the fast rhythm [Stanciulescu and Vatasescu 2024, 3.3. Activation Mapping]. For the others, the scar is mapped while the heart beats slowly [Stanciulescu and Vatasescu 2024, 3.6. Substrate Mapping], and the circuit has to be inferred. This is the gap in which a model could help. It can start the tachycardia in a computer, where no circulation fails.

After the ablation, the team tries to start the tachycardia again. If this is impossible, the procedure counts as successful for the day. The review calls this the traditional end point, with limited reproducibility [Stanciulescu and Vatasescu 2024, 3.6. Substrate Mapping]. It is measured within minutes. Whether the patient remains free of VT is seen only in the following months.

**To remember.** A slow, narrow corridor makes the circuit possible and is also the best place to cut it. A model that locates the scar has not yet located the corridor.

## 2. A map from few points

**In short.** A catheter measures arrival times at separate points, and the map between them is calculated. Ordinary interpolation is good where the wave spreads smoothly. It fails at a line of block, where neighbouring points are reached at very different times, and this is where the isthmus lies. In one study on a simulated atrium, networks trained with the equation of the arrival times had smaller errors than linear interpolation. Against a stronger classical method the results were mixed. None of the studies found here tested a trained network at a line of block.

### Where interpolation fails

Interpolation assumes that neighbouring points have similar values. For arrival times this is usually correct. Next to dense scar it is not: a point on the far side can be 5 mm away and be reached much later, because the wave has to go round.

We take a square of 40 mm from the patient’s ventricle, with a line of scar across the middle. A gap of 4 mm conducts at 0.15 mm/ms, and the rest at 0.6 mm/ms. The wave starts at one corner. We calculate its arrival everywhere with a classical solver, take 60 points as catheter measurements without noise, and interpolate between the four nearest points. The mean error is 7.2 ms within 3 mm of the line and 2.2 ms elsewhere. Of all places with an error above 10 ms, 93% lie within 6 mm of the line. This draw of the points is typical: in fifty others, the medians of the two errors are 7.4 and 2.3 ms.

**Figure 2.** The interpolation error collects at the line of block. The panels show the calculated arrival times, whose shade changes steadily with the distance travelled from the circle, the map interpolated from the catheter points, and the size of its error. *Try:* increase the number of points. Both errors fall, but the one near the line remains two and a half to three and a half times as large. *Simplified:* a flat sheet with one speed outside the scar, exact measurements, and a simple interpolation from four neighbours, all of our own making. A mapping system interpolates in a different way.

With 200 points instead of 60, the error near the line falls by a factor of about 2.8, and elsewhere by 2.3 (medians of the same fifty draws). Near the line it is then still about two and a half times as large as elsewhere. More points help, but they do not remove the cause. An interpolation that knows where the scar lies could avoid averaging across it. This requires no network, only the voltage map.

### A network with the equation

A PINN for this task receives a position and returns the arrival time. A second network returns the speed. The loss contains the measured times, the residual $\mathcal R = v\,|\nabla t_a| - 1$ of the eikonal equation at collocation points, and a term that favours a smooth speed.

Sahli Costabal et al. tested the idea on a simulated left atrium, one of the two smaller chambers that fill the ventricles, with 1.05 measurements per square centimetre [Sahli Costabal et al. 2020, 3.4. Left Atrium]. The median error over thirty draws was 1.5 ms with the network and 3.9 ms with linear interpolation [Sahli Costabal et al. 2020, 3.4. Left Atrium] when all tissue conducted equally. When half of the atrium conducted less well, the errors were 2.2 and 4.8 ms [Sahli Costabal et al. 2020, 3.4. Left Atrium]. The authors tested their own method, and only on synthetic data [Sahli Costabal et al. 2020, 4. DISCUSSION].

Linear interpolation is a weak rival. In a flat test problem, the authors also compared Gaussian process regression, a classical interpolation with an estimate of its uncertainty. There, with noise of 5%, the errors in the arrival times were nearly equal, 3.4 for the network and 3.3 for the regression [Sahli Costabal et al. 2020, 3.1. Benchmark Problem] in normalised units. Without noise, a network trained without the equation was as good in the arrival times as the one with it [Sahli Costabal et al. 2020, 3.1. Benchmark Problem]. With noise of 5%, however, the network without the equation had an error of 11.0, more than three times as large [Sahli Costabal et al. 2020, 3.1. Benchmark Problem]. In the speed, the network with the equation was the best at every level of noise. The gain through the equation thus depends on the rival and on the quantity.

A classical method can use the equation as well. It adjusts the speeds in a solver until the calculated arrival times match the measured ones. Grandits et al. compared their PINN, which also estimates the direction of the fibres (see §3), with such a method (Grandits et al. 2021). In one patient, the PINN had the smaller error at points that had been withheld, 5.6 against 6.9 ms [Grandits et al. 2021, Section 3 Numerical experiments]. On one simulated atrium without noise the order was reversed, 2.2 against 1.0 ms [Grandits et al. 2021, Table 1], and the classical method was also better at every level of noise tested. The authors call the two comparable and ask for tests with more data [Grandits et al. 2021, Section 4 Discussion and outlook].

The atria in these studies have no line of block with a slow gap. Whether a network places such a line correctly has therefore not been shown. The smoothness term may even work against it, because a line of block is an abrupt change of the speed. In the flat test problem, which contains a jump in speed, the network returned a smoother transition than the true one [Sahli Costabal et al. 2020, 3.1. Benchmark Problem].

**To remember.** An equation helps between the points where it holds and where the speed varies slowly. For the patient’s isthmus, the needed test is one with a line of block, and it is missing.

The uncertainty of a map

If several networks are trained from different starting points, their disagreement can be read as an uncertainty. Sahli Costabal et al. found that regions of high uncertainty and high error coincide [Sahli Costabal et al. 2020, 3.2. Uncertainty Quantification] in their flat example. They then let the uncertainty choose the next point to measure. On the simulated atrium, the network reached the error of linear interpolation with a median of about 0.2 points per square centimetre [Sahli Costabal et al. 2020, 3.4. Left Atrium], against the 1.05 of the interpolation. This is the encouraging half of the result.

The other half concerns what the uncertainty contains. The noise of the electrode was not included [Sahli Costabal et al. 2020, 4. DISCUSSION]. All networks also share the same equation, so a wrong assumption, for example equal speed in all directions, does not make them disagree. The same holds for the direction of the fibres. In a study on seven atria with simulated maps, the disagreement followed the error closely [Magaña et al. 2024, Section 3.2 Atrial geometries with diffusion tensor fibers]. The newer method that provides this uncertainty was, however, more sensitive to noise above 2 ms than its predecessor [Magaña et al. 2024, Section 4 Discussion].

**To remember.** Disagreement between networks shows where the data leave freedom. It does not show an error that all of them share.

## 3. Fibre direction

**In short.** The wave travels faster along the fibres than across them. For a flat wave in uniform tissue, the squared speed depends on three unknown numbers: the direction of the fibres and the two speeds. Three waves in clearly different directions therefore determine them, and a short calculation by hand is sufficient. One or two waves are not, and a network that still returns an answer has supplied the rest from its assumptions. In a study with fibres measured in atria after death, one map without noise gave median errors of 22 to 31°, and three maps 17 to 23°. With noise of 2 ms, neither was much better than a random direction, by our comparison. A later study with more points and other settings was less sensitive to noise.

### Three unknowns

The direction of the fibres matters for the circuit, because it decides how long a path takes. It cannot be measured directly in a living atrium [Magaña et al. 2024, Section 4 Discussion]. Models usually take it from rules that depend on the shape of the heart alone. The alternative is to infer it from the wave itself.

Consider a small area of uniform tissue. The fibres point in the direction $\varphi$. A flat wave travels in the direction $\theta$ with the speed $c$. The eikonal equation for tissue with two speeds then gives

$$
c(\theta)^2 = v_\ell^2 \cos^2(\theta-\varphi) + v_t^2 \sin^2(\theta-\varphi).
$$

For a wave along the fibres, $\theta=\varphi$, this is $v_\ell^2$, and for a wave across them it is $v_t^2$. In between, the *squared* speeds are averaged. We call this the ellipse assumption, because it describes the tissue at one point by an ellipse with two axes and one direction. The relation is easier to solve in another form, with double angles:

$$
c(\theta)^2 = A + B\cos 2\theta + C\sin 2\theta .
$$

$A$ is the mean of the two squared speeds, $\tfrac12(v_\ell^2+v_t^2)$. The pair $(B, C)$ has the length $\tfrac12(v_\ell^2-v_t^2)$ and points in the direction $2\varphi$. Three unknown properties of the tissue have become three unknown numbers, and they enter linearly. Every measured speed supplies one equation. The three directions have to be clearly different. Waves that travel along nearly the same line give almost the same equation three times, and the result is then decided by the errors of measurement. Directions 60° apart, as in the following calculation, are the best choice.

### The calculation

During the procedure, the heart is stimulated at three places, so that a wave crosses the same area at the edge of the patient’s scar in the directions 0°, 60°, and 120°. Electrodes 10 mm apart in each direction record a delay of 11.25, 11.25, and 25 ms. This gives two squared speeds of 0.79 and one of 0.16.

> **Calculation.** Squared speeds from the arrival times: 10 mm ÷ 11.25 ms = 0.889 mm/ms, squared 0.79; 10 mm ÷ 25 ms = 0.4 mm/ms, squared 0.16

For these three directions the equations have a simple solution, with $c_0$, $c_{60}$, and $c_{120}$ as the three speeds:

$$
A = \tfrac13\,(c_0^2 + c_{60}^2 + c_{120}^2),\qquad
B = \tfrac13\,(2c_0^2 - c_{60}^2 - c_{120}^2),\qquad
C = \tfrac{1}{\sqrt3}\,(c_{60}^2 - c_{120}^2).
$$

The result is $A = 0.58$, $B = 0.21$, and $C = 0.364$. The pair $(B, C)$ has the length 0.42 and points in the direction 60°, and half of this angle is the direction of the fibres. **The fibres run at 30°, and the speeds are 1.0 mm/ms along them and 0.4 mm/ms across them.**

> **Calculation.** Fibre angle and speeds from three directions: A = (0.79 + 0.79 + 0.16) ÷ 3 = 0.58; B = (2 × 0.79 − 0.79 − 0.16) ÷ 3 = 0.21; C = (0.79 − 0.16) ÷ √3 = 0.364; Length of (B, C): √(0.21² + 0.364²) = 0.42; Angle: ½ × arctan(0.364 ÷ 0.21) = 30°; Speeds: √(0.58 + 0.42) = 1.0 and √(0.58 − 0.42) = 0.4 mm/ms

These speeds are round numbers chosen for the calculation. The single speed of 0.6 mm/ms in §1 lies between them. The angle is found without any assumption about its value, and without a trained network. The squares are essential. An average of the speeds themselves would give wrong values.

With two directions, one unknown remains free. If only the first two waves are available, a fibre direction of 30° and one of 120° both reproduce the measurements exactly, with many combinations of speeds. With one direction almost nothing is determined.

**Figure 3.** Three directions determine the tissue, one or two do not. The curves show the speed of a flat wave in every direction. The thick one is the true tissue, and the thin ones are other tissues that reproduce the measured speeds exactly. *Try:* begin with two directions, and then compare one and three. *Simplified:* one small uniform area, exact speeds, and limits on the speeds chosen by us, at most 1.25 and at least 0.10 mm/ms. With two waves, only two fibre directions remain possible here because the two measured speeds are equal. In general a range of directions remains.

**To remember.** Three unknowns require three clearly different directions. Where they were measured, the calculation needs no network. Where they were not, no network can replace them.

### A wrong time and a wrong assumption

Suppose that the first arrival is read 1 ms too early, so that the delay is 10.25 instead of 11.25 ms. The first speed is then 10% too high. The calculation gives fibres at 24.4° instead of 30°, and speeds of 1.06 and 0.39 mm/ms. The error in the angle is almost 6°, and nothing in the three numbers indicates it, because three equations with three unknowns always fit.

> **Calculation.** One arrival time 1 ms too early: First speed: 10 ÷ 10.25 = 0.976 mm/ms, squared 0.952; A = 0.634, B = 0.318, C = 0.364; Angle: 24.4° instead of 30°; Speeds: 1.06 and 0.39 mm/ms instead of 1.00 and 0.40

A fourth wave can show it. The mean of the squared speeds in two perpendicular directions is always $A$, so the three measurements predict the speed at 90°. For the true tissue it is 0.61 mm/ms, and from the wrong measurement one would predict 0.56. Over 10 mm the two differ by 1.4 ms. This is too little to be noticed, because the prediction itself is built from three measured times. With random errors of about 1 ms on all four times, the difference already varies by about 3 ms without any fault. Electrodes at larger distances, or several waves, would improve the test.

> **Calculation.** What the ellipse predicts at 90°: True tissue: √(2 × 0.58 − 0.79) = 0.61 mm/ms, or 16.4 ms over 10 mm; With the wrong time: √(2 × 0.634 − 0.952) = 0.56 mm/ms, or 17.8 ms

> **Calculation.** Noise of the test with a fourth direction: Random errors with a standard deviation of 1 ms on all four times, 20,000 draws; The difference between predicted and measured time varies with a standard deviation of about 3 ms

The ellipse assumption itself can fail in several ways. The area can contain two kinds of tissue, or layers of the wall with different fibre directions. The wave can be curved. The last case is easy to calculate.

Suppose that the heart is stimulated inside the area, and that the three speeds are measured along rays from this point. A wave from a point reaches the distance $r$ in the direction $\theta$ at a speed that follows a different rule: here $1/c^2$ is averaged, and not $c^2$. The same tissue then shows 0.66, 0.66, and 0.40 mm/ms. Inserted into the formulas for flat waves, these values give the correct angle of 30°, because the directions lie symmetrically, but a speed of 0.72 instead of 1.0 mm/ms along the fibres. The most important speed is 28% too low. The angle is right only because of the symmetry. With fibres at 15°, the same procedure would give 5°. In our case a fourth direction shows the contradiction, at 20.0 against 22.2 ms over 10 mm, if the times are accurate enough.

> **Calculation.** Speeds along rays from a point, used as if the wave were flat: Speeds at 0°, 60°, and 120°: 0.658, 0.658, and 0.4 mm/ms; Result: angle 30°, speeds 0.72 and 0.40 mm/ms; At 90° the ellipse predicts 0.50 mm/ms, and 0.45 mm/ms would be measured

> **Calculation.** Rays from a point with fibres at 15°: Speeds along rays at 0°, 60°, and 120°, used in the formulas for flat waves; Result: 5° instead of 15°

A method that uses the whole arrival map and solves the eikonal equation includes the curvature of the wave. This is a genuine advantage over local formulas, and classical inverse methods share it with PINNs.

**To remember.** Three measurements always give an answer, right or wrong. Only a further measurement can test it. Over 10 mm, this test needs times that are accurate to well below a millisecond. Otherwise the electrodes have to lie farther apart.

### What a network adds, and what was tested

FiberNet is a PINN that uses several maps at once. One network for each map represents the arrival times, and a shared one the direction and the two speeds at every point (Herrera et al. 2022). It differs from our calculation in that the waves need not be flat and the measured points need not coincide between maps. In addition, a term in the loss favours a smooth result. With one map, this preference decides between the many possible directions, and not the measurements [Herrera et al. 2022, Section 3.3 Identifiability].

The main test used seven left atria examined after death, whose fibres had been measured by magnetic resonance imaging [Herrera et al. 2022, Section 5 Atrial geometries with diffusion tensor fibers]. The arrival maps were not measured. They were calculated with the eikonal equation from these fibres [Herrera et al. 2022, Section 5 Atrial geometries with diffusion tensor fibers], the equation that the network also uses. The total number of points was the same in all rows.

| Noise in the arrival times | One map                                  | Three maps                               |
|:---------------------------|:-----------------------------------------|:-----------------------------------------|
| none                       | 22 to 31° [Herrera et al. 2022, Table 2] | 17 to 23° [Herrera et al. 2022, Table 2] |
| 1 ms                       | 37 to 46° [Herrera et al. 2022, Table 2] | 30 to 39° [Herrera et al. 2022, Table 2] |
| 2 ms                       | 36 to 48° [Herrera et al. 2022, Table 2] | 36 to 44° [Herrera et al. 2022, Table 2] |

Median error of the fibre direction in FiberNet, as the range over the seven atria, from the table in the appendix of the paper.

A direction chosen at random would have a median error of 45°, because the error between two axes on a surface lies between 0 and 90°. This comparison is ours. Three maps were better than one in every atrium and at every level of noise. With noise of 2 ms, however, the result was hardly better than a random direction even with three maps. With five maps, the medians were 31 to 43° [Herrera et al. 2022, Table 2]. The authors remark that the settings had been chosen for data without noise [Herrera et al. 2022, Section 5 Atrial geometries with diffusion tensor fibers] and could be improved. The text of the paper gives partly different averages, and we use its table.

A later study on the same atria supports the remark on the settings (Magaña et al. 2024). It chose them on one of the atria, at a noise of 2 ms and with 16 points per square centimetre [Magaña et al. 2024, Section 3 Numerical assessment]. With more than 24 points per square centimetre, noise of 4 ms raised the mean error of FiberNet by only 1° [Magaña et al. 2024, Section 3.2 Atrial geometries with diffusion tensor fibers]. The sensitivity in the table thus belongs at least partly to few points and unsuitable settings. The error that remains without noise, more than 20° on average, is not explained by them.

In one patient, three measured maps were available. The network reproduced them with an error of 2.1 ms [Herrera et al. 2022, Section 6.2 Results], which describes the fit to its own data. The true fibres of this patient are unknown [Herrera et al. 2022, Section 6.2 Results]. The method also assumes that all points of a map belong to the same beat or pattern, so it cannot be used during atrial fibrillation [Herrera et al. 2022, Section 7 Concluding remarks]. The later study also proposed a new version of the method. It reached a mean error of 21.6° at best, against 23.1° for FiberNet [Magaña et al. 2024, Section 3.2 Atrial geometries with diffusion tensor fibers] on the same seven atria. Its authors note that three maps are uncommon in clinical practice [Magaña et al. 2024, Section 4 Discussion].

Most of these errors are larger than the 6° in our example. The fibres of a real atrium change direction abruptly, whereas our area was uniform. Our tissue is also favourable, because its two speeds differ by a factor of 2.5. With 0.6 and 0.5 mm/ms, the same error of 1 ms would turn the angle by 10 or 13°. If the two speeds were equal, the tissue would have no preferred direction to find. A comparison of FiberNet with the local calculation, on the same maps, is not reported in the paper. It is the test that would show what the network adds.

> **Calculation.** The same timing error in tissue with less different speeds: True tissue: fibres at 30°, 0.6 and 0.5 mm/ms; First time 1 ms too early or too late: the angle changes by 10 or 13°

#### The general form (research level)

The formula for $c(\theta)^2$ follows from the anisotropic eikonal equation

$$
\nabla t_a\cdot \mathbf M\,\nabla t_a = 1,\qquad
\mathbf M = v_\ell^2\,\mathbf f\mathbf f^{\mathsf T} + v_t^2\,(\mathbf I-\mathbf f\mathbf f^{\mathsf T}),
$$

where $\mathbf f$ is the unit vector along the fibres and $\mathbf M$ the tensor of squared speeds. For a flat wave in the direction $\mathbf n$ the gradient is $\nabla t_a=\mathbf n/c$, hence $c^2=\mathbf n\cdot\mathbf M\,\mathbf n$. This is linear in the three independent entries of $\mathbf M$.

For three general directions $\theta_1,\theta_2,\theta_3$, the determinant of the linear system for these entries is

$$
-2\,\sin(\theta_1-\theta_2)\,\sin(\theta_1-\theta_3)\,\sin(\theta_2-\theta_3).
$$

It vanishes if two of the waves travel along the same line, also in opposite directions. The largest absolute value, at angles of 60° between the directions, is $3\sqrt3/4\approx1.3$. Directions close to each other make the system sensitive to errors.

A wave from a point has the arrival time $t_a(\mathbf x)=\sqrt{\mathbf x\cdot\mathbf M^{-1}\mathbf x}$ in uniform tissue. The speed along a ray in the direction $\mathbf u$ is therefore $1/\sqrt{\mathbf u\cdot\mathbf M^{-1}\mathbf u}$, which averages $1/c^2$. The two speeds agree only along and across the fibres.

## 4. When the voltage fits and the tissue is wrong

**In short.** Networks trained with the full equations of the voltage can reproduce a wave almost exactly and still return wrong values for the properties of the tissue. In one study the diffusion coefficient was wrong by more than 40%, and its authors found that a smaller error in the voltage did not imply a smaller error in the parameters. A good fit is a condition for trusting the parameters, but no confirmation of them.

Arrival times describe the wave front. The recovery of the tissue, which decides whether the wave can circle, is part of the voltage behind the front. Some networks therefore use the monodomain model. They receive the voltage at some points and instants and return the whole wave together with unknown parameters of the tissue.

EP-PINNs is an example, tested on voltages calculated with a simple cell model [Herrero Martin et al. 2022, 3.3. Forward Solution of EP Models, ‘3.3.1. 1D Cable Geometry’] on lines and squares. If a single parameter was unknown, its error did not exceed 27% on average, even with noise [Herrero Martin et al. 2022, 4.2. Inverse Estimation of EP Parameters, ‘4.2.1. Homogeneous 1D and 2D Geometries’]. The parameter that sets the duration of the excitation was found within 3%, and the diffusion coefficient within 35%. If two parameters were unknown, the error of the excitation threshold reached 100% with noise [Herrero Martin et al. 2022, 4.2. Inverse Estimation of EP Parameters, ‘4.2.1. Homogeneous 1D and 2D Geometries’]. The voltage was well reproduced in all these tests. In a further test, the network estimated the diffusion coefficient at every point. It located an area with a lower value well [Herrero Martin et al. 2022, 4.2. Inverse Estimation of EP Parameters, ‘4.2.2. Estimation of EP Parameter Heterogeneit…], and the authors regard its values there as very accurate [Herrero Martin et al. 2022, 4.2. Inverse Estimation of EP Parameters, ‘4.2.2. Estimation of EP Parameter Heterogeneit…]. The authors also used optical recordings of the voltage in preparations of rat heart cells. There, the network recognised in which direction two drugs change the duration of the excitation [Herrero Martin et al. 2022, 4.3. Parameter Estimation using Optical Mapping Data], for one of them without statistical significance. The quality of the estimate thus differs from test to test, while the voltage fits in all of them.

Chiu et al. reached a similar result with a more detailed cell model on a square (Chiu et al. 2024). Some parameters of the cells were found accurately, one of them within 0.5%, and most others within 40%. The diffusion coefficient was wrong by more than 40% [Chiu et al. 2024, Section 3.2 Inverse estimation of EP parameters], both for a flat and for a rotating wave. The authors state that a lower error in the voltage need not mean a lower error in the parameters [Chiu et al. 2024, Section 4 Discussion]. All measurements were simulated with the same model.

What would an error of 40% in the diffusion coefficient mean for our patient? For these models the speed of the wave is proportional to the square root of the coefficient. The speed would be about 23% too low or 18% too high. If the fitted wave nevertheless arrives at the right times, another parameter or the network itself has compensated for the difference. A prediction for a new rhythm, or for the tissue after an ablation, no longer benefits from this compensation.

> **Calculation.** Speed when the diffusion coefficient is wrong by 40%: 40% too small: √0.6 = 0.77, a speed 23% too low; 40% too large: √1.4 = 1.18, a speed 18% too high

Voltages of this kind are also not available in a patient. A catheter records the electrogram outside the cells, and the voltage across the cell membrane is measured in preparations in the laboratory. For the decision about the ablation, these studies are therefore a warning about method. They are not a candidate for use in the clinic.

**To remember.** Test an estimated tissue parameter on a situation that was not used for the fit, for example a wave from another place or at another rate.

## 5. One operator for many hearts

**In short.** DIMON maps every heart onto one reference shape and trains a single operator there. After training on simulated beats of hearts from about nine hundred scans, it calculates the arrival times for a new heart in less than a second, where the detailed solver needs three hours on a large computer. The mean error of the arrival times was 4.5%, if we assign the numbers of the paper correctly. In the three hearts shown as examples, the errors reached about 20 ms. All of this was measured against simulations with the same assumptions, in hearts without a modelled scar and without an arrhythmia.

### The task

To find all circuits of the patient, a model has to be stimulated from many places, and the calculation has to be repeated after every virtual lesion. With a detailed solver this takes hours or days. A PINN is no remedy, because it is trained anew for each heart. An operator that has learned the relation between shape, place of stimulation, and arrival times could answer each question at once.

The obstacle is the shape. Hearts differ in size, thickness, and form, and every mesh has other points. A network that expects its values on a fixed grid cannot be applied to them.

### One reference shape

DIMON was developed by Yin et al. for this purpose (Yin et al. 2024). It consists of four steps.

1.  **Coordinates.** Every point of a left ventricle receives three coordinates that have the same meaning in all hearts: its height between the tip and the base, its angle around the axis, and its depth in the wall. A point halfway up in the middle of the front wall can thus be found in every heart.
2.  **Reference.** The same coordinates are defined on a simple shape, half of a hollow sphere [Yin et al. 2024, ¶68]. Each heart is mapped onto it smoothly and reversibly. Such a map is called a diffeomorphism.
3.  **Shape as a list of numbers.** The mapping itself describes how the heart differs from the reference. A principal component analysis reduces it to a few numbers.
4.  **Operator.** One part of the network receives these numbers, a second one the place of stimulation, and a third one a point on the reference shape. The products of their outputs are added and give the arrival time at this point. The result is then carried back to the real heart. The design extends DeepONet, which pn2 §4 explains.

The equation does not disappear through this mapping. A straight wave in the heart becomes a distorted one on the reference shape, and the same place is reached at a different time in every heart. The operator has to learn this dependence on the shape from the examples.

**Figure 4.** The same place on the reference shape is reached at different times in different hearts. Above are three simplified cross-sections with the same speed of the wave, below the arrival times along the inner surface in common coordinates. *Try:* move the place of stimulation. *Simplified:* two-dimensional shapes of our own, one speed in all directions, and no scar. The real method works in three dimensions with fibres.

In the figure, the last point is reached after 73 to 80 ms, depending on the heart. This looks like a small difference. At the same place of the reference shape, however, the times differ by up to 24 ms. The information about the shape is therefore necessary.

### What was tested

The material is unusually large: 1,006 magnetic resonance scans [Yin et al. 2024, ¶65] of more than 850 patients [Yin et al. 2024, ¶99] of one hospital. All of them had hypertrophic cardiomyopathy [Yin et al. 2024, ¶99], a disease with thickened heart muscle. For each heart, one beat was simulated from a place in each of seven areas [Yin et al. 2024, ¶101]. The network learned the arrival times and the *repolarisation times*, the moments at which the voltage of a point has fallen again. The recovery time of the Background and of §1 is, by contrast, a duration. It was tested on the tenth of the scans that was left out, in ten rounds [Yin et al. 2024, ¶73].

| Question                       | Result                                                                                                                                                                                    | What it was compared with                                                                                                                                                        |
|:-------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Mean relative error            | 4.5% for the arrival and 1.8% for the repolarisation times [Yin et al. 2024, ¶73]. The paper gives the two means without saying which belongs to which, and the assignment is our reading | the simulation                                                                                                                                                                   |
| Largest errors in the examples | about 20 ms [Yin et al. 2024, ¶70]                                                                                                                                                        | the simulation, for three test hearts shown in the paper                                                                                                                         |
| Where the errors are larger    | at the tip of the ventricle [Yin et al. 2024, ¶72], and in three hearts whose shape had been reconstructed badly from the images [Yin et al. 2024, ¶72]                                   | the simulation                                                                                                                                                                   |
| Time for one beat              | less than 1 second on one graphics processor, after 9 minutes of training [Yin et al. 2024, ¶74]                                                                                          | 3 hours on 48 processor nodes [Yin et al. 2024, ¶74] with the finite element solver openCARP and the monodomain model. The text does not name the type of the graphics processor |

Results of DIMON on the left ventricle, all reported by its authors.

An error of 20 ms corresponds to 12 mm at the healthy speed of our patient. This is more than the length of a typical lesion, about 9 mm [Prakosa et al. 2018, VAAT Proof-of-concept Studies]. The 12 mm is the distance that the wave travels in this time. It does not say how far a target would move, because an error that is equal over a whole region leaves the pattern of the wave unchanged. The mean error is also much smaller, so the location of the large errors matters.

> **Calculation.** An error in time as a distance: 20 ms × 0.6 mm/ms = 12 mm

The authors also report that DIMON was more accurate and efficient than another operator for varying shapes [Yin et al. 2024, ¶76], with the numbers in a supplement that we do not hold.

The time of nine minutes does not include the simulations from which the network learned. If each of the 7,042 beats took three hours, one computer of this size would have been occupied for more than two years. The investment is worthwhile if very many hearts follow. The comparison is also one with the detailed solver only. An eikonal solver calculates arrival times much faster and without training, as §6 shows.

> **Calculation.** Solver time behind the training: 1,006 scans × 7 pacing sites = 7,042 simulations; 7,042 × 3 h = 21,126 h, or 880 days on this computer

### What was not tested

- **Measurements.** The reference in all tests is the simulation. Whether the simulation agrees with the patient is not part of the study.
- **Scar.** The article describes no modelled scar. Its scans can show scar, and the authors say only that including such features would need training data with the resolution of the images [Yin et al. 2024, ¶74]. A corridor in a scar also differs from heart to heart in number and arrangement. It is not a small deformation of a reference shape. Shapes with a different topology are outside the scope of the method [Yin et al. 2024, ¶79].
- **Fibres.** They were assigned by a rule, and the operator assumes that they follow from the shape alone [Yin et al. 2024, ¶69]. A patient whose fibres deviate from the rule cannot be recognised.
- **Rhythm.** Single stimulated beats were calculated, and no circling wave.
- **Separate patients.** The scans were divided at random. Some patients had several scans, and the text does not say that these were kept together. The error for a completely new patient may therefore be somewhat larger.
- **Another hospital or disease.** All scans come from one hospital and one disease.

For our patient, DIMON would be fast and would not yet help. His question concerns a corridor of slow tissue in a scar, and the article describes neither among its examples. He also has a different disease from the patients whose hearts were used for the training.

The value of the study lies elsewhere. It shows that one network can serve many real shapes, which was the main technical obstacle. The authors present it as a method and name the search for arrhythmias as an application that could follow [Yin et al. 2024, ¶78].

**To remember.** DIMON shows that one operator can cover many heart shapes, with small average errors against its own solver. It does not show that the solver is right for a patient, and it contains no scar in which a wave could circle.

## 6. The place of a pacemaker lead

**In short.** A fast model can try thousands of places for a pacemaker lead in half a minute. In one simulated example, two trained networks chose places 16 mm apart and predicted nearly the same benefit for both. The model then does not determine one best place, but a region of equally good ones. The inputs in the clinic are less complete than in this example. For simulations of the whole voltage over time, a second difficulty arises: small errors accumulate from step to step and can imitate an arrhythmia.

### A decision with many trials

Our patient’s decision requires the search for a circuit. A related decision is easier to calculate, because it needs only the arrival times of a single beat. In some patients with heart failure, one part of the left ventricle is activated late, and the heart contracts unevenly. Cardiac resynchronisation therapy stimulates the ventricle at a second place to correct this. Not all patients improve. In the studies of a review of 2021, between about half and three quarters counted as having responded [Bennett et al. 2021, Results for septal flash in predicting overall cardiac resynchronization therapy response], by different definitions. The place of the lead is one of the possible reasons.

Naghavi et al. trained two networks on simulated left ventricles, a graph network and a neural operator called GINO, and used them in two steps (Naghavi et al. 2026). First, the networks received an arrival map and found the place where the activation starts and the conductivity of the tissue. Then they searched for the second place that makes the latest arrival as early as possible. How accurate the two networks are on real heart shapes is described in pn2 §7. Here the decision is of interest.

### Two answers, 16 mm apart

The example was one simulated heart with added noise [Naghavi et al. 2026, Application case: CRT patient simulation]. Both networks found the start of the activation to within about 2 mm. For the second place, however, their answers were 16.4 mm apart, and the predicted results nearly equal [Naghavi et al. 2026, Application case: CRT patient simulation].

This is less a failure of the networks than a property of the question in this example. The latest arrival changes little when the lead is moved: a shift of more than about 20 mm was needed to change it by more than 5 ms [Naghavi et al. 2026, Discussion]. Near the best place the curve is flat, and a small error of the model moves the minimum far. The useful output is therefore the whole region in which the predicted result is almost as good. From this region the physician can choose a place that a lead can reach, which has a vein, and which avoids scar.

The speed is real. The two steps with 5,000 evaluations took about 25 seconds with GINO and 1.5 minutes with the graph network [Naghavi et al. 2026, Application case: CRT patient simulation] on one graphics processor, at most about 5 ms for one evaluation with GINO, because the 25 seconds contain all steps of the search. With the finite element solver of the study, which calculates the full voltage on 32 processor cores, at 10 minutes each [Naghavi et al. 2026, Characteristics of the generated dataset], the same search would last 35 days. The fairer rival is an eikonal solver. The authors give for it more than one second on a mesh of 266,000 elements [Naghavi et al. 2026, Discussion], without its computer or accuracy. The search would then take at least 1.4 hours. For a planned operation a few hours would also be acceptable, and no training would be needed. A better search needs fewer evaluations as well.

> **Calculation.** Time of one evaluation: 25 s ÷ 5,000 = 5 ms; With the finite element solver: 5,000 × 10 min = 35 days; With an eikonal solver at 1 s or more: at least 5,000 s = 1.4 h

### What is missing before a use in patients

The authors name the gaps themselves (Naghavi et al. 2026). The tissue is assumed to be uniform, without scar [Naghavi et al. 2026, Discussion]. Only the left ventricle is modelled, and the fast conducting fibres of the heart are left out [Naghavi et al. 2026, Discussion]. The search allowed every place on the surface [Naghavi et al. 2026, Discussion], although only a few can be reached. The arrival map required as the input is difficult to obtain and not measured routinely [Naghavi et al. 2026, Discussion]. And the latest arrival is a calculated quantity. Whether a better value helps the patient has not been examined here.

**To remember.** If two good models give different places and the same predicted benefit, report the region and not the point. The region holds only under the assumptions of the models, here uniform tissue without scar. The final choice then depends on what the model does not contain.

### Long simulations step by step

Arrival times are sufficient for one beat. A circling wave needs the full course of the voltage, because the recovery decides whether the wave can return. A network for this task predicts the state of the tissue a short time ahead, and its output becomes the next input. This is a rollout. An error made in one step enters all later ones.

PhysCARD by Tran et al. is a network of this kind for simulated hearts with the scars of 37 patients after an infarction [Tran et al. 2026, Section 4.1 Dataset Construction and Simulation]. Its construction and its voltage errors are treated in pn4 §7. The reference is the monodomain model, and the test used 20 heart meshes of patients whom the networks had not seen. For arrhythmia, one result of the comparison is particularly instructive. Two other graph networks excited on average 36% and 40% of the points a second time [Tran et al. 2026, Table 5], although no second wave exists in the reference solution. The authors point out that this could be misread as an arrhythmia [Tran et al. 2026, Section 4.6 Electrophysiology Fidelity]. PhysCARD itself produced none.

Four limits apply to this result. The tests begin with the reference solution, after the wave has already started [Tran et al. 2026, Table 2]. The scar is insulating, without a border zone [Tran et al. 2026, Section 4.1 Dataset Construction and Simulation], so the slow corridor of our patient could not occur in it. The rhythm was a single beat, and whether the network can represent circling waves “remains to be established” [Tran et al. 2026, Section 5 Discussion and Conclusion]. The authors chose and adapted the rivals of their own method themselves.

A classical rival exists here too. An extended eikonal model by Schrotter et al. simulated five seconds of VT in a whole heart in about 4 minutes, against 17 hours for the detailed model [Schrotter et al. 2026, Performance benchmarks], and it contains nothing learned. The authors measured both times themselves, and not under equal conditions. The simplified model ran on 32 processor cores with a mesh of 1 mm, the detailed one on 192 cores with 0.25 mm [Schrotter et al. 2026, Performance benchmarks]. For the question whether a wave circles, this is the time that a learned model has to beat. Its accuracy is discussed in fm4 §5 in the series on foundation models.

**To remember.** For arrhythmia, a small mean error is not enough. A simulated second wave that the reference does not contain is a wrong diagnosis, so count such cases separately.

## 7. Fourteen patients and the trials

**In short.** In fourteen patients, a classical model found at least one circuit with an electrocardiogram similar to the recorded one in all eleven who had an inducible tachycardia. This circuit was the best of many, selected by the same recording. The places agreed well in seven patients, judged by eye. Trials of ablation guided by images, by measured maps, or by simulations exist. Among those for VT, one randomised trial found shorter procedures with processed CT images, and no proven difference in the recurrence. For atrial fibrillation, a randomised trial of simulated targets has reported fewer recurrences in a press release. In a trial paid for by its manufacturer, a learned program that marks patterns in recorded signals reduced the recurrence of atrial fibrillation after one procedure, though not of all atrial arrhythmias, and the procedure took almost twice as long. No trial in the material we hold tests a learned model that computes the electrical wave.

The previous sections compared models with simulations. The patient’s team needs to know two other things. Does a model find the circuit that causes the tachycardia? And do patients fare better if the lesions are placed according to a model? The first question is one of agreement, the second needs a trial.

### Circuits calculated from a CT scan

Qadri et al. in London and Graz studied fourteen patients with a planned ablation, eleven of them after an infarction [Qadri et al. 2026, Clinical data]. Their method corresponds closely to the situation of our made-up patient, and nothing in the calculation of the wave is learned. Trained programs only outlined the organs in the images. The thickness of the wall is measured in the CT scan, and thin places count as scar or border zone. A fast classical solver of the eikonal type then searches for all circuits in this geometry. For each circuit, an ECG is calculated and compared with the one recorded during the tachycardia. The isthmuses of the best matches are added up in a map of proposed targets.

The assumption in the third line of our opening table, the wall thickness that counts as scar, turns out to be decisive. The study varied the threshold between 2 and 10 mm [Qadri et al. 2026, Myocardial LVWT-driven substrate characterization with uncertainty quantification], with six widths of the border zone for each. This gives 102 settings for one patient. In one patient, lowering the threshold by half a millimetre removed all circuits [Qadri et al. 2026, Implication of uncertainty in scar threshold and VT inducibility]. No threshold can be called the right one in advance.

> **Calculation.** Settings of the scar: 17 thresholds × 6 widths of the border zone = 102 settings; 102 × 5 min = 8.5 h at most

What was found, and under which conditions:

- **Resemblance of the ECG.** In all eleven patients with an inducible VT, at least one calculated circuit resembled the recorded ECG, with a highest correlation between 0.75 and 0.92 [Qadri et al. 2026, ECG correlation analysis of simulated VT circuits against clinical ECGs]. This is the best of 6 to 45 circuits [Qadri et al. 2026, Implication of uncertainty in scar threshold and VT inducibility] in many settings, chosen by its resemblance to the ECG it is judged by. The calculated ECG was also stretched or compressed in time to fit [Qadri et al. 2026, Quantitative ECG comparison], and the correlation is the mean of the ten best of the twelve leads [Qadri et al. 2026, Quantitative ECG comparison]. The authors note that electrophysiologists usually require more than 0.95 when they compare a stimulated beat with the tachycardia [Qadri et al. 2026, Validation of VT circuit ECG signatures].
- **Agreement of the place.** In seven patients the proposed region agreed well with the measurements during the procedure. In three of them the circuit itself had been mapped, and in the other four the comparison mostly used stimulation at many points [Qadri et al. 2026, Comparison of SATHe Map predictions with clinical measurements]. This judgement was made by eye.
- **Weaker agreement in three.** Patients 3, 5, and 8 [Qadri et al. 2026, Comparison of SATHe Map predictions with clinical measurements] had hardly any thin wall. For patient 3, the required correlation was lowered from 0.8 to 0.7 [Qadri et al. 2026, Combining spatial isthmus regions], because otherwise no target would have appeared. One further patient of the eleven was not ablated.
- **No circuit where none was found.** In the three patients without an infarction, no VT could be started and the model found no circuit [Qadri et al. 2026, Utility of model in predicting non-inducibility]. They had no thin wall either, so this test was an easy one.
- **Interests.** The search method is the subject of a patent application [Qadri et al. 2026, Code availability], and several authors work for or advise the company that supplies the software [Qadri et al. 2026, Competing interests]. The clinical data were analysed without knowledge of the simulations [Qadri et al. 2026, Statistics and reproducibility].

The ablations themselves were placed as the operator decided [Qadri et al. 2026, Clinical ablation procedure and electro-anatomical mapping]. The study therefore shows a resemblance and no benefit. The authors ask for a prospective trial in which the simulation guides the ablation [Qadri et al. 2026, Future work].

A learned solver could make the 102 settings cheaper. At less than five minutes for each on a desktop computer [Qadri et al. 2026, ECG VT simulation], however, the classical method already needs only one night. The difficult part is the scar and not the speed.

**To remember.** The definition of the scar is a large uncertainty of the calculated target, and the only one that this study varied. A faster network with the same scar would return the same uncertainty sooner.

### Trials of guided ablation

The table lists the studies we found in which an ablation was guided by an image, a map, a simulation, or a learned program. “VT” means ventricular tachycardia, after an infarction in most studies. Ho et al. also include other diseases of the heart muscle. “AF” means atrial fibrillation. The standard ablation for AF isolates the veins of the lungs, so that abnormal signals from them do not reach the atria [Boyle et al. 2019, ¶1].

| Study                                                                                                                              | What guided the ablation                                                                                                                                         | Compared with                                                                           | Main end point                                                                                                                | Result                                                                                                                                                                                                                                  |
|:-----------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| InEurHeart 2026, 113 patients, VT, randomised, 14 centres (Sacher et al. 2026 (InEurHeart))                                        | Channels of better preserved wall within the thinned scar on CT, segmented by software and marked by physicians [Sacher et al. 2026 (InEurHeart), Interventions] | Catheter mapping without the CT model                                                   | Duration of the procedure [Sacher et al. 2026 (InEurHeart), Trial endpoints]                                                  | 19% shorter, 95% interval 7 to 32% [Sacher et al. 2026 (InEurHeart), Procedure and primary endpoint]                                                                                                                                    |
| TWIN-VT 2026, 10 patients, VT (Chrispin et al. 2026 (TWIN-VT))                                                                     | Targets from a classical simulation of the scarred heart                                                                                                         | none                                                                                    | VT cannot be started after ablation [Chrispin et al. 2026 (TWIN-VT), To the Editor]                                           | 6 of 7 after the model’s first targets [Chrispin et al. 2026 (TWIN-VT), To the Editor], and the seventh after one more ablation. One treated patient was not tested again                                                               |
| CUVIA-PRR 2025, 304 patients, persistent AF, randomised, 4 centres (European Society of Cardiology 2025 (CUVIA-PRR press release)) | Additional targets from a simulation of the atrium                                                                                                               | Standard ablation alone                                                                 | Any atrial arrhythmia of 30 s or more, after three months [European Society of Cardiology 2025 (CUVIA-PRR press release), ¶6] | 78% against 60% free of it at 18 months, hazard ratio 0.52, 95% interval 0.33 to 0.82 [European Society of Cardiology 2025 (CUVIA-PRR press release), ¶8]. Press release only                                                           |
| Meta-analysis of 2026, 8 randomised trials, 1,656 patients, persistent AF (Kivan et al. 2026)                                      | Areas of low voltage in the catheter map, without a model                                                                                                        | The comparison treatment of each trial [Kivan et al. 2026, Introduction]                | Recurrence of an atrial arrhythmia                                                                                            | Risk ratio 0.77, 95% interval 0.65 to 0.91 [Kivan et al. 2026, Primary Outcome, ‘Atrial Arrhythmia Recurrence’]                                                                                                                         |
| Ho et al. 2026, 60 patients, VT with unstable circulation (Ho et al. 2026)                                                         | Place of the exit from the ECG, by a program that uses a library of simulated arrhythmias [Ho et al. 2026, Workflow], followed by mapping with the catheter      | 30 earlier patients of the same operators, not randomised [Ho et al. 2026, Limitations] | No recurrence that needed the defibrillator, and survival, at one year [Ho et al. 2026, Endpoints]                            | 80% against 43%, adjusted hazard ratio 0.25, 95% interval 0.10 to 0.64 [Ho et al. 2026, Outcomes]                                                                                                                                       |
| TAILORED-AF 2025, 374 patients, persistent AF, randomised, 26 centres (Deisenhofer et al. 2025 (TAILORED-AF))                      | Additional targets from a learned program that marks a pattern in the electrograms [Deisenhofer et al. 2025 (TAILORED-AF), Machine-learning algorithm]           | Standard ablation alone                                                                 | No AF of more than 30 s, after three months and one procedure [Deisenhofer et al. 2025 (TAILORED-AF), Endpoints]              | 88% against 70% at 12 months, 357 patients analysed [Deisenhofer et al. 2025 (TAILORED-AF), Primary efficacy endpoint], hazard ratio 0.34, 95% interval 0.21 to 0.57 [Deisenhofer et al. 2025 (TAILORED-AF), Primary efficacy endpoint] |

Studies of guided ablation. Three more, without a control group or without a result, are in the box below.

Two measures in the table need an explanation. A hazard ratio compares how frequently an event occurs in two groups over time, and a risk ratio compares the shares of patients with the event. In both, values below 1 favour the guided group, and an interval that includes 1 leaves the direction open.

Two early studies without a control group, and a planned one

| Study                                                                            | What guided the ablation                                     | Compared with                                                                                                                                  | Main end point                                                                                                         | Result                                                                                                                                                                            |
|:---------------------------------------------------------------------------------|:-------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Prakosa et al. 2018, 5 prospective patients, VT (Prakosa et al. 2018)            | Targets from a classical simulation, without earlier mapping | none                                                                                                                                           | Feasibility [Prakosa et al. 2018, VAAT Proof-of-concept Studies]                                                       | 3 ablated at the targets. In the other 2, the model had correctly predicted that no VT could be started                                                                           |
| Boyle et al. 2019, 10 patients, AF (Boyle et al. 2019)                           | Targets from a classical simulation with scar from images    | none                                                                                                                                           | Feasibility, no evaluation of outcomes [Boyle et al. 2019, Discussion]                                                 | 4 of 9 patients still took drugs against arrhythmia [Boyle et al. 2019, Discussion]. No persistent AF returned, and one patient was ablated again [Boyle et al. 2019, Discussion] |
| APOLO-VT 2026, 60 patients planned, VT (Bhagirath et al. 2026 (APOLO-VT design)) | Scar on images and electrical maps calculated from the ECG   | none, only earlier results of the centre [Bhagirath et al. 2026 (APOLO-VT design), 2.7. Statistical Considerations, ‘2.7.1. General Approach’] | Recurrence of VT within 12 months [Bhagirath et al. 2026 (APOLO-VT design), 2.4. Endpoints, ‘2.4.1. Primary Endpoint’] | Design only, no result in the text we hold                                                                                                                                        |

APOLO-VT also includes other diseases of the heart muscle than the scar of an infarction.

**The randomised trial for VT.** In InEurHeart, the physicians in one arm received a three-dimensional model of the scar, in which the channels of better preserved wall were marked. A learned program helped to outline the heart in the CT scan. It chose no target. The procedure lasted 120 instead of 149 minutes [Sacher et al. 2026 (InEurHeart), Procedure and primary endpoint] on average, counted from the introduction of the catheter [Sacher et al. 2026 (InEurHeart), Trial endpoints], so without the preparation of the model. Not everything was in favour of the CT group. Among the patients who were tested at the end, VT could no longer be started in 45 of 51 with the CT model and in 48 of 51 without it [Sacher et al. 2026 (InEurHeart), Procedure and primary endpoint]. The time during which tissue was heated was longer, at 44 against 37 minutes [Sacher et al. 2026 (InEurHeart), Procedure and primary endpoint], although not significantly [Sacher et al. 2026 (InEurHeart), Discussion]. After twelve months, 77% were free of VT against 67%, a difference of 9.5 percentage points with a 95% interval from −10 to 29 [Sacher et al. 2026 (InEurHeart), Follow-up]. This interval includes a clear benefit and a clear harm. The authors calculated that 316 patients in each group would be needed to detect a difference of 10 points [Sacher et al. 2026 (InEurHeart), Discussion]. The two readers of the same CT scan agreed on 87% of the single channels, and on the complete set of channels in 64% of the patients [Sacher et al. 2026 (InEurHeart), Substrate characteristics]. Where they disagreed, a third reader was involved [Sacher et al. 2026 (InEurHeart), Interventions]. Several authors hold shares in or advise the company that produces the models [Sacher et al. 2026 (InEurHeart), Disclosure of Interest].

**Simulated targets for VT.** TWIN-VT comes closest to our patient’s decision. Before the procedure, circuits were started in a classical model of each heart, and lesions were tried in the computer until no VT could be started. During the procedure, a VT could be started in eight of the ten patients [Chrispin et al. 2026 (TWIN-VT), To the Editor], and these eight were ablated at the calculated places. One of them was not tested again, because the circulation was unstable [Chrispin et al. 2026 (TWIN-VT), To the Editor]. The letter nevertheless counts all ten as without an inducible VT at the end [Chrispin et al. 2026 (TWIN-VT), To the Editor]. After the ablation, this was tested in seven. Over a mean of 405 days, 8 of 10 patients remained free of VT without drugs against arrhythmia [Chrispin et al. 2026 (TWIN-VT), To the Editor]. The other two had one episode each within a month, which the defibrillator ended [Chrispin et al. 2026 (TWIN-VT), To the Editor]. The published letter gives no interval. Our own calculation for 8 of 10 gives 44 to 97%. Both recurrences came after an ablation, so 6 of the 8 treated patients had none, with an interval from 35 to 97%. There was no control group, and the main end point was judged by the physician who performed the ablation. The number of patients was limited to ten by the American regulatory agency [Chrispin et al. 2026 (TWIN-VT), To the Editor], and the authors describe the result as feasibility [Chrispin et al. 2026 (TWIN-VT), To the Editor].

> **Calculation.** 95% interval for 8 of 10, exact binomial: Lower end: with a true share of 44%, 8 or more of 10 occur with a probability of 2.5%; Upper end: with a true share of 97%, 8 or fewer of 10 occur with a probability of 2.5%

> **Calculation.** 95% interval for 6 of 8, exact binomial: Same method as for 8 of 10: 35 to 97%

**Simulated targets for AF.** CUVIA-PRR is the only randomised comparison in our material in which a simulation chose targets. We know it from a press release of 31 August 2025 [European Society of Cardiology 2025 (CUVIA-PRR press release), ¶3] of the European Society of Cardiology, and not from a paper with methods and tables. The difference without drugs was smaller, 46% against 32%, with a hazard ratio of 0.74 and an interval from 0.55 to 0.99 [European Society of Cardiology 2025 (CUVIA-PRR press release), ¶8]. Additional targets were found and ablated in only 43% of the guided group [European Society of Cardiology 2025 (CUVIA-PRR press release), ¶7]. By our calculation in the box, the additional targets would have to be very effective to explain the whole gain. Complications and the duration of the procedure did not differ significantly [European Society of Cardiology 2025 (CUVIA-PRR press release), ¶8].

How effective would the additional targets have to be?

How much can additional targets achieve if most patients have none? If the patients with targets had otherwise the average risk, even perfect success in all of them would improve the result of the group by 17.5 percentage points. The reported gain is 18.4 points. This is no contradiction. The interval of the hazard ratio allows gains between about 6 and 25 points, and patients with such targets may have a higher risk than the others. The calculation shows only that the targets would have to be very effective.

> **Calculation.** Largest gain through the additional targets: Recurrence with the standard ablation: 100% − 59.5% = 40.5%; Patients with additional targets: 43.2%; If none of them had a recurrence: 0.432 × 40.5 = 17.5 percentage points

> **Calculation.** Gains that the interval of the hazard ratio allows: Free of arrhythmia with the standard ablation: 59.5%, or 0.595; Hazard ratio 0.82: 0.595 to the power 0.82 = 0.653, a gain of 6 points; Hazard ratio 0.33: 0.595 to the power 0.33 = 0.843, a gain of 25 points

**Maps without a model.** The meta-analysis shows a simpler rival. Tissue with a low voltage is ablated in addition, as measured by the catheter, and no simulation is needed. The average effect favours this strategy. The range expected for the result of a new trial, called the prediction interval, however, reaches from 0.51 to 1.17 [Kivan et al. 2026, Primary Outcome, ‘Atrial Arrhythmia Recurrence’], so a new trial could also show no benefit. A model that chooses targets in AF should be compared with this strategy, and not only with the standard ablation.

**A learned program for AF.** TAILORED-AF is a randomised trial of a program that was trained and that chooses targets (Deisenhofer et al. 2025 (TAILORED-AF)). While the catheter touches the atrium, the program receives the electrograms and marks places at which neighbouring signals are spread over the whole cycle of the arrhythmia. It was trained on 275,020 electrograms with annotations [Deisenhofer et al. 2025 (TAILORED-AF), Machine-learning algorithm]. It recognises a pattern that experts also recognise, and it computes neither arrival times nor a path of the wave.

The result in the table counts only AF, after one procedure. If all arrhythmias of the atria are counted, the difference disappears: 60% in both groups, hazard ratio 0.94, 95% interval 0.68 to 1.31 [Deisenhofer et al. 2025 (TAILORED-AF), Secondary efficacy endpoints]. After one or two procedures it was 76% against 71%, with an interval that includes 1 [Deisenhofer et al. 2025 (TAILORED-AF), Secondary efficacy endpoints]. Among the patients without a major deviation from the plan of the trial, this second difference was significant [Deisenhofer et al. 2025 (TAILORED-AF), Secondary efficacy endpoints], and the one after one procedure was not [Deisenhofer et al. 2025 (TAILORED-AF), Secondary efficacy endpoints]. When an arrhythmia returned in the guided group, it was mostly a regular fast rhythm of the atria instead of AF [Deisenhofer et al. 2025 (TAILORED-AF), Discussion]. The authors note that such a rhythm is easier to treat, and regard it as a step towards a normal one [Deisenhofer et al. 2025 (TAILORED-AF), Discussion]. The guided procedure lasted 178 instead of 92 minutes, with 42 instead of 20 minutes of heating [Deisenhofer et al. 2025 (TAILORED-AF), Index procedure characteristics]. Serious events occurred in 4 and 3% of the patients [Deisenhofer et al. 2025 (TAILORED-AF), Safety endpoint], too few for a comparison. The trial was paid for by the manufacturer of the program [Deisenhofer et al. 2025 (TAILORED-AF), Trial design], which also designed it, with input from a steering committee led by the first author [Deisenhofer et al. 2025 (TAILORED-AF), Trial design]. The data were collected and first analysed by an independent organisation [Deisenhofer et al. 2025 (TAILORED-AF), Trial design]. Four of the authors work for the manufacturer.

The trial compares more ablation at marked places with less ablation. It cannot separate the choice of the places from the larger amount. This is our remark. A third group with the same amount of ablation at places chosen in another way would answer it.

**A program that reads the ECG of the VT.** Ho et al. come closer to our patient (Ho et al. 2026). His circulation may not tolerate the tachycardia for long. The program estimates from the ECG where the wave leaves the scar, after a short episode. The catheter is then placed there, and a second short episode is used for mapping. The estimated place was a median of 4 mm from the critical place found with the catheter [Ho et al. 2026, Mapping]. The mapping began at the estimated place, so the two are not independent. The better course of the guided patients in the table must be read with caution. The comparison group was treated earlier, from 2017 to 2020 [Ho et al. 2026, Enrollment], so everything else that changed in these years also counts. The guided group had the higher risk at the start [Ho et al. 2026, Baseline characteristics], which speaks for the program. The groups also differed in the kind of heart disease, however, and an adjustment by calculation cannot remove every such difference. The end point also joins several events. The gain lies mostly in episodes that the defibrillator ended by rapid stimulation, from which 97% were free against 60% [Ho et al. 2026, Outcomes]. The groups were closer in shocks, 87 against 80% without any, and in survival, 97 against 93% [Ho et al. 2026, Outcomes]. The authors call for larger randomised trials [Ho et al. 2026, Conclusion]. The text calls the program artificial intelligence and does not describe what in it was learned. It names simulations as its basis, but the program gives a place and no path of the wave. Several authors, among them the first, hold equity in the company Vektor [Ho et al. 2026, References], and the text does not say whether the program is its product.

### What these trials do not test

As far as their texts say, none of the studies tests a learned model that predicts arrival times, voltage, or circuits. Where a simulation chose the targets and its kind is described, it was a classical one, and the learned programs outlined images or interpreted recorded signals.

The trials also do not test the accuracy of a calculated arrival time. A guided strategy can succeed because the map shows the scar well, because the physicians ablate more tissue, or because the procedure becomes shorter. Conversely, an operator with an error of 1% has not been shown to help a patient. For a learned model of the wave, the necessary trial would let it choose the targets and compare it with the same workflow without it. There is no such study in the material that we hold, as of 29 December 2026.

**To remember.** The clinical results belong to images, measured maps, simulations, and programs that interpret recorded signals. They support the idea of guiding an ablation, and they cannot be credited to a learned model of the wave.

## 8. What the ECG leaves open

**In short.** An electrocardiogram is available for every patient and needs no catheter. It contains only a few signals from the surface of the body, so different activations of the heart can produce nearly the same recording. Networks trained on simulations alone were often worse than classical methods on recordings of real patients. Adding recordings of the patients to the training improved the result, in six persons.

### Many hearts behind one recording

For the ablation, the ECG shows which kind of tachycardia has to be found. It would be convenient to calculate the complete activation from it before the procedure. This is an inverse problem with little data: twelve signals on the skin, and an unknown arrival time at every point of the heart.

Álvarez-Barrientos et al. examined what the ECG says about the Purkinje network, the fast fibres that distribute the beat (Álvarez-Barrientos et al. 2023). They tested their own method, which uses the eikonal equation, on one simulated case and on four patients [Álvarez-Barrientos et al. 2023, Section 3 Results]. They did not search for one best network. They collected a whole set whose calculated ECG deviates only slightly from the given one [Álvarez-Barrientos et al. 2023, Abstract]. Within this set the properties varied widely. In the simulated case, in which the fibres on the left side are blocked, their shape hardly affected the ECG at all [Álvarez-Barrientos et al. 2023, Section 3.1 Synthetic case], so it could not be recovered from it. In the patients, however, a large uncertainty of some of these properties did not necessarily imply a large uncertainty of the arrival times [Álvarez-Barrientos et al. 2023, Section 4 Discussion]. A question about the last activated area can therefore be answerable although the network behind it remains unknown.

The surroundings matter as well. Camps et al. fitted models to the ECG and images of six persons and name the positions of the electrodes on the chest as a source of uncertainty [Camps et al. 2023, Section 4.1 Limitations]. The study of the fourteen patients in §7 likewise had to use standard positions in six of them [Qadri et al. 2026, ECG electrode identification]. Neither method uses a trained network of the wave.

### Learned methods on real recordings

A network can be trained to calculate the activation from the ECG with simulated pairs of both. A test on recordings shows how well this transfers. Jiang et al. (2024) used 120 electrodes and six persons whose hearts were stimulated at known places [Jiang et al. 2024, ¶51]. The error is the distance between the calculated and the true place. The text does not state the unit, which is probably millimetres.

| Method                                                                                      | Training on recordings                                | Mean error and scatter            |
|:--------------------------------------------------------------------------------------------|:------------------------------------------------------|:----------------------------------|
| Classical, simple smoothness                                                                | none                                                  | 40 ± 23 [Jiang et al. 2024, ¶53]  |
| Classical, smoothness through the wall                                                      | none                                                  | 34 ± 21 [Jiang et al. 2024, ¶53]  |
| Four networks trained on simulations only                                                   | none                                                  | 38 to 49 [Jiang et al. 2024, ¶53] |
| Authors’ network with a known relation between heart and skin, simulations of other persons | recordings of the test persons without the true place | 27 ± 12 [Jiang et al. 2024, ¶60]  |
| The same, simulations of the test persons                                                   | the same                                              | 24 ± 11 [Jiang et al. 2024, ¶59]  |

Error in the place of the first activation, six persons, reported by the authors of the last two methods.

All four networks trained on simulations alone were worse than the better classical method, and three of them also worse than the simple one. The improvement came with recordings of the persons to be tested. These recordings contained other places of stimulation, so the method had seen each person before. For a new patient without such recordings, the table gives no answer. The true places were known, but the authors read the calculated place from the result by eye [Jiang et al. 2024, ¶52].

A smaller animal experiment, in a box here, compares several learned and classical models on recordings taken directly from the heart. None was the best in both the arrival times and the repolarisation times (see §5).

Six methods on recordings from the canine heart

A smaller experiment used electrodes directly on the heart. Vadhavkar et al. adapted several models to recordings from the canine heart, without stating the number of animals, with three places of stimulation for the adaptation and the fourth for the test, each place in turn (Vadhavkar et al. 2026). It does not show what the recordings contributed, because no model was tested without them. Their combination of equations and network predicted the arrival times with a mean error of 5.1 ms in 32 seconds [Vadhavkar et al. 2026, Table 5]. A method that fits a classical solver to each case needed 27 minutes and had an error of 10.2 ms [Vadhavkar et al. 2026, Table 5]. The text does not name the computer. This is only half of the table. Three other learned approaches had errors of 6.4 to 6.7 ms and were just as fast or faster [Vadhavkar et al. 2026, Table 5]. With a scatter of 1.3 to 2.7 ms over four places of stimulation, these cannot be separated from the best in the arrival times. For the repolarisation times (see §5), the order was different. The combination had an error of 11.4 ms, the classical fit 12.2 ms, and two of the three fast approaches about 16 ms [Vadhavkar et al. 2026, Table 5]. The third gives none. The smallest error, 9.3 ms [Vadhavkar et al. 2026, Table 5], belonged to another combination of equations and network, which needed 55 minutes and had one of the largest errors in the arrival times, 9.6 ms. In the duration of the action potential, the combination of Vadhavkar et al. had the smallest mean error, 9.6 ± 4.3 ms against 10.9 ± 1.0 ms for the combination that needed 55 minutes. These values also come from four places only and scatter by 1 to 4.5 ms.

For our patient, this means that the ECG of his tachycardia can serve as a filter. A calculated circuit whose ECG looks clearly different becomes less probable. It can be excluded only as far as the calculation of the ECG is accurate. In the patients of §7, even the best circuit reached only 0.75 to 0.92, so a poor match can also come from errors in this calculation. A circuit whose ECG looks similar is not thereby proven, because several circuits can look alike. The fourteen patients of §7 show both.

**To remember.** The ECG can speak against an activation better than it can prove one, and both only as far as the calculated ECG can be trusted. Training on simulations alone does not close the gap to real recordings.

## 9. Summary

**In short.** The target of an ablation is the slow corridor on which a wave can circle. Three measured directions give the fibre angle and the speeds without a network. Learned models complete maps, estimate fibres, and replace solvers in simulations. The studies in patients use images, measured maps, classical models, and programs that interpret recorded signals. The definition of the scar is a large uncertainty of the calculated circuit.

- **Circuit.** A wave persists if one trip lasts longer than the recovery of the tissue. In our made-up patient, 200 ms in the slow isthmus and 150 ms outside give 350 ms, against an assumed recovery time of 250 ms (§1).
- **Map.** Interpolation from few points fails next to a line of block. In one study, PINNs had smaller errors than linear interpolation on a simulated atrium. Against stronger classical methods the result was mixed, and no study found here tested a line of block with a slow gap (§2).
- **Fibres.** For flat waves in uniform tissue, three clearly different directions determine the fibre angle and the two speeds. One error of 1 ms over 10 mm changed our angle from 30° to 24°, by our calculation. Three numbers never reveal their own error, and a fourth direction can if the times are accurate enough. A network tested on seven atria was, by our comparison, hardly better than a random direction with noise of 2 ms. More points and other settings reduced the effect of noise in a later study (§3).
- **Parameters.** Voltages can be reproduced well with wrong tissue parameters. In simulations, the diffusion coefficient was wrong by more than 40% in one study (§4).
- **DIMON.** One operator covered the shapes of more than 850 patients of one hospital, with mean errors of a few percent against its own simulations. It was tested without a modelled scar, without a circling wave, and without measurements (§5).
- **Pacemaker lead.** Two networks chose places 16 mm apart with nearly equal predicted results in one simulated heart. The region of good places is the useful answer. In step-by-step simulations, errors can grow into a false second wave (§6).
- **Patients.** A classical model found at least one circuit with a similar ECG in all eleven patients with an inducible VT, as the best of many circuits selected by this ECG. The place agreed well in seven, judged by eye. For patient 3 the required correlation with the ECG had been lowered, and several authors have a commercial interest (§7).
- **Trials.** CT images shortened the procedure for VT by 19%. The recurrence did not differ demonstrably, and slightly fewer patients were free of an inducible VT at the end. Simulated targets have been tested in small series without a control group for VT, and in one randomised trial for AF that we know only from a press release. In a trial paid for by its manufacturer, a learned program that marks patterns in electrograms reduced the recurrence of AF after one procedure from 30 to 12%, but not that of all atrial arrhythmias, and it almost doubled the duration of the procedure. No trial in our material tested a learned model of the wave (§7).
- **ECG.** Several activations fit the same recording. Networks trained only on simulations were not better on six persons than the better classical method (§8).

For the made-up patient, a team could proceed as follows, as an illustration and not as medical advice. The scar and its channels come from the CT scan. A classical solver calculates the circuits for several definitions of the scar, and the ECG of the tachycardia makes those that do not fit less probable. The remaining isthmuses are checked with the catheter. A learned model of the wave has no proven place in this sequence yet. It could make the repetition over many definitions faster, or use measured recordings to correct what the equations miss.

**To remember.** Without a learned model of the wave, one gets as far as the images, the measured times, and the classical equations allow. The clinical trials of this lecture were done without a learned model of the wave. Learned programs outlined images or interpreted recorded signals. What remains for a learned model of the wave is speed over many variants and the correction of wrong equations with measurements.

## 10. Open questions

- **Does a trained network find a line of block?** A test needs a simulated scar with a slow gap, a realistic distribution of catheter points, and a classical method that uses the voltage map. The measure should be whether the isthmus is found, and not the mean error of the arrival times.
- **What does a network add to three speeds?** On the same maps, the local calculation of §3, a classical fit of the eikonal equation, and a PINN could be compared for increasing noise. We found no such comparison.
- **Can one operator represent scars?** Scars differ in number, position, and channels. Shape coordinates on a common reference do not describe them. The operator would need the scar as an additional input, and examples with circling waves.
- **How should the uncertainty of the scar enter the target?** The study of Qadri et al. varies the threshold and adds up the results. Whether the places on which many settings agree are better targets has to be shown by the outcome after ablation.
- **Which trial would test a learned model of the wave?** Both groups would need the same images and the same workflow, and the target would come from the learned model in one group only. For VT, the calculation of the authors of InEurHeart (§7) suggests several hundred patients in each group if the recurrence is the end point.
- **Will the randomised result for simulated targets be confirmed?** The full publication of CUVIA-PRR, and a trial that compares simulated targets with ablation of low-voltage areas, would show whether the simulation adds something to the measured map.
- **What does the program of TAILORED-AF add to more ablation?** A comparison with the same amount of ablation at places chosen in another way would show it. It should count all atrial arrhythmias from the beginning.

## 11. Check yourself

**In short.** The questions repeat the calculations with other numbers and ask what a result does or does not show.

1.  The isthmus of the patient is only 15 mm long, with everything else unchanged. Can the wave circle?
2.  A drug lengthens the recovery time of the made-up patient to 380 ms and leaves all speeds unchanged. What happens to the circuit? What could happen instead if the drug also slowed the wave?
3.  Why do the errors of an interpolated map collect at a line of block, and why do more points not remove the cause?
4.  The speeds in the directions 0°, 60°, and 120° are 0.5, 0.8, and 0.8 mm/ms. Calculate the direction of the fibres and the two speeds.
5.  A network trained on one arrival map returns a smooth map of fibre directions and fits the arrival times within 1 ms. What do you know about the fibres?
6.  DIMON has a mean relative error of 4.5% in the arrival times, by our reading of the paper. Name three things that this number does not say about our patient.
7.  Two models choose places for a pacemaker lead that are 16 mm apart, with the same predicted benefit. Which further information would you request?
8.  In a series, the best of 102 settings gives a correlation of 0.85 with the recorded ECG. Why is this weaker evidence than a correlation of 0.85 in a new patient with settings fixed in advance?
9.  A colleague says that InEurHeart proves the benefit of artificial intelligence in VT ablation. What do you reply?
10. In a new series, 10 of 10 patients remain free of VT. The exact 95% interval is 69 to 100%. What is missing for a statement about benefit?
11. After an ablation guided by a learned program, 88% of the patients in TAILORED-AF were free of AF, against 70% with the standard ablation. A colleague concludes that learned models of the electrical wave improve ablation. Name three objections, and describe the trial that would support the statement.

Answers

1.  The trip lasts 150 + 15 ÷ 0.15 = 250 ms. This is exactly the recovery time, so the tissue has no reserve, and the circuit is at the limit. A slightly shorter path or a slightly longer recovery ends it.
2.  The trip lasts 350 ms and the tissue needs 380 ms. The wave meets tissue that cannot be excited, and the circuit ends. If the drug also slowed the wave, the trip would become longer. At 10% lower speed everywhere it would last 389 ms, and the circuit could persist.
3.  Interpolation averages the values of neighbours. On the two sides of the line, neighbours have very different arrival times, because the wave has to go round. More points narrow the strip in which this occurs, but as long as points from both sides are averaged, the assumption remains wrong.
4.  The squares are 0.25, 0.64, and 0.64. This gives $A = 0.51$, $B = -0.26$, and $C = 0$. The pair $(B, C)$ points in the direction 180°, so the fibres run at 90°. The speeds are $\sqrt{0.77} = 0.88$ and $\sqrt{0.25} = 0.5$ mm/ms.
5.  Very little. Many combinations of direction and speeds fit one map, and the preference for smooth results has selected one of them. A second and a third map from other places of stimulation would be needed, or another map as a test.
6.  For example: whether the simulation agrees with a patient, how large the error is near a scar, and whether a circling wave is found. The number is an average over hearts without a modelled scar, and over all points of the heart.
7.  The predicted benefit in the whole neighbourhood, the position of scar and veins, the uncertainty of the arrival map used as the input, and the evidence that the calculated quantity is related to the course of the patients.
8.  The setting was chosen because it fits this ECG. With 102 attempts and several circuits in each, a high correlation can arise by selection. With settings fixed in advance, the comparison is a genuine test.
9.  The learned part outlined the heart in the CT scan, and physicians marked the targets. The trial showed a shorter procedure. The recurrence was a secondary end point, and its difference had an interval that includes zero. No learned model of the electrical wave was tested.
10. A comparison group and a fixed duration of observation. Even with ten successes, a true rate of about 70% remains compatible with the data, and some patients would have remained free of VT with another treatment.
11. The program recognises a pattern in recorded signals and computes no wave. For all atrial arrhythmias after one procedure, the result was 60% in both groups. The guided group also received about twice the time of ablation, so the choice of the places is not tested separately. The trial that is needed would give both groups the same images, measurements, and amount of ablation. In one group only, a learned model of the wave would choose the places. The main end point would count all arrhythmias.

## 12. Limits of the evidence

**In short.** Our calculations concern a made-up patient with simple geometry. Most learned models of this lecture were tested by their authors on simulations from the same kind of equations. The studies in patients are small, or they test another strategy, and two of the sources are not full reports of results.

- **The example is simplified.** One flat path, two speeds, and one recovery time explain why a circuit is possible. They cannot predict a real tachycardia, whose path is three-dimensional and whose recovery changes with the rate.
- **The reference is usually a simulation.** This applies to the maps with a line of block, to the fibre studies with their calculated arrival times, to DIMON, and to the search for a lead position. If the equations are wrong for a patient, all these errors remain invisible.
- **Methods were mostly tested by their authors.** This includes the choice of the rivals and of the settings. We know of no independent repetition of the learned methods in this lecture.
- **The clinical studies are few.** The fourteen patients come from one hospital. The series with simulated targets for VT include five and ten patients. CUVIA-PRR is known from a press release and APOLO-VT from its plan. Two studies tested learned or computer-aided programs that interpret signals, one of them paid for by the manufacturer. We hold no trial of a learned model of the wave as of 29 December 2026, and there may be one that we have not found.
- **Impossible to start is not the same as cured.** Several studies use the failed attempt to start a VT as their end point. It is measured on the day of the procedure and is only partly reproducible.

**To remember.** Read each result with its reference. A small error against a simulation, a resemblance to a recorded ECG, and fewer recurrences in a trial are three different kinds of evidence.

Table of evidence

| Result                                        | Source                                | Kind of evidence                                                             | Cases and check                                                                                     |
|:----------------------------------------------|:--------------------------------------|:-----------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------|
| Circuit, fibre angle, interpolation           | ours                                  | calculation                                                                  | made-up patient, exact values                                                                       |
| Map with the eikonal equation                 | Sahli Costabal et al. 2020            | authors’ own method, simulation                                              | one atrium, two kinds of tissue, 30 draws of points                                                 |
| Fibres from one map                           | Grandits et al. 2021                  | authors’ own method, against a classical one                                 | one simulated atrium, one patient with withheld points                                              |
| Fibres from several maps                      | Herrera et al. 2022                   | authors’ own method, measured fibres and calculated arrival times            | seven atria after death, one patient without known fibres                                           |
| Fibres with uncertainty                       | Magaña et al. 2024                    | authors’ own method, as above                                                | the same kind of data, seven atria                                                                  |
| Tissue parameters from the voltage            | EP-PINNs 2021, Chiu et al. 2024       | authors’ own methods, simulation, for EP-PINNs also a laboratory measurement | lines and squares, for EP-PINNs also preparations of rat heart cells                                |
| Arrival times in many hearts                  | Yin et al. 2024                       | authors’ own method, simulation                                              | 1,006 scans of more than 850 patients, division by scan                                             |
| Place of a lead                               | Naghavi et al. 2026                   | authors’ own networks, simulation                                            | one example for the search                                                                          |
| Second excitation in step-by-step simulations | Tran et al. 2026                      | authors’ own method, simulation                                              | hearts of 37 patients, start from the reference                                                     |
| Circuits from CT                              | Qadri et al. 2026                     | authors’ own classical method, comparison with recordings                    | 14 patients, one hospital, required correlation lowered for one, patent application and company     |
| CT-guided ablation                            | InEurHeart 2026                       | randomised trial                                                             | 113 patients, 14 centres, not powered for recurrence                                                |
| Simulated targets for VT                      | TWIN-VT 2026, Prakosa et al. 2018     | series without a control group                                               | 10 and 5 patients                                                                                   |
| Simulated targets for AF                      | CUVIA-PRR 2025                        | randomised trial, press release only                                         | 304 patients                                                                                        |
| Simulated targets for AF                      | Boyle et al. 2019                     | feasibility study                                                            | 10 patients                                                                                         |
| Learned program for electrograms in AF        | Deisenhofer et al. 2025 (TAILORED-AF) | randomised trial, paid for by the manufacturer                               | 374 patients, 26 centres, after one procedure a difference in AF and none in all atrial arrhythmias |
| Place of the exit from the ECG in VT          | Ho et al. 2026                        | comparison with earlier patients, not randomised                             | 30 and 30 patients, two centres                                                                     |
| Low-voltage areas for AF                      | Kivan et al. 2026                     | meta-analysis of randomised trials                                           | 8 trials, 1,656 patients                                                                            |
| Combined imaging for VT                       | APOLO-VT 2026                         | plan of a trial without randomisation                                        | 60 patients planned                                                                                 |
| Purkinje network from the ECG                 | Álvarez-Barrientos et al. 2023        | authors’ own method                                                          | one simulated case and recorded ECGs of four patients                                               |
| First activation from 120 electrodes          | Jiang et al. 2024                     | authors’ own method, known place of stimulation                              | six persons                                                                                         |
| Combination of equations and network          | Vadhavkar et al. 2026                 | authors’ own method, measurement on the heart                                | recordings from the canine heart, four places, number of animals not stated                         |

## Further reading

- Stanciulescu and Vatasescu, *Ventricular Tachycardia Catheter Ablation* (2024): a readable review of circuits, mapping, and trials (Stanciulescu and Vatasescu 2024).
- Qadri et al. (2026): fourteen patients, with a description of a complete calculation from the CT scan to the proposed target, with its weak cases (Qadri et al. 2026).
- Yin et al., DIMON (2024): the method in general form, with two simpler examples before the heart (Yin et al. 2024).
- Herrera et al., FiberNet (2022): Sections 2 and 3 for the question of what one, two, and three maps determine (Herrera et al. 2022).
- Sacher et al., InEurHeart (2026): the randomised trial, with its discussion of the number of patients needed (Sacher et al. 2026 (InEurHeart)).
- Related lectures: cm11 for the equations of the voltage and the arrival times, pn2 §7 for operators on varying shapes, pn4 §7 for the construction of PhysCARD, and fm4 §5 for learned solvers and simplified physics.

## References

- Al-Khatib et al. 2018 (AHA/ACC/HRS guideline, record). 2017 AHA/ACC/HRS Guideline for Management of Patients With Ventricular Arrhythmias and the Prevention of Sudden Cardiac Death. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/29084731?resultType=core&format=json
- Bennett et al. 2021. Septal Flash as a Predictor of Cardiac Resynchronization Therapy Response: A Systematic Review and Meta-Analysis. https://pmc.ncbi.nlm.nih.gov/articles/PMC8893106/
- Bhagirath et al. 2026 (APOLO-VT design). Digital Twin Guided Ventricular Tachycardia Ablation: Design and Rationale of the APOLO‐VT Trial. https://pmc.ncbi.nlm.nih.gov/articles/PMC13475173/
- Boyle et al. 2019. Computationally guided personalized targeted ablation of persistent atrial fibrillation. https://pmc.ncbi.nlm.nih.gov/articles/PMC6842421/
- Camps et al. 2023. Digital Twinning of the Human Ventricular Activation Sequence to Clinical 12-lead ECGs and Magnetic Resonance Imaging Using Realistic Purkinje Networks for in Silico Clinical Trials. https://arxiv.org/abs/2306.13740
- Chiu et al. 2024. Physics-Informed Neural Networks can accurately model cardiac electrophysiology in 3D geometries and fibrillatory conditions. https://arxiv.org/abs/2409.12712
- Chrispin et al. 2026 (TWIN-VT). Digital Twin-Guided Ablation for Ventricular Tachycardia. https://pmc.ncbi.nlm.nih.gov/articles/PMC13052048/
- Deisenhofer et al. 2025 (TAILORED-AF). Artificial intelligence for individualized treatment of persistent atrial fibrillation: a randomized controlled trial. https://pmc.ncbi.nlm.nih.gov/articles/PMC12003177/
- European Society of Cardiology 2025 (CUVIA-PRR press release). Digital twin technology helps reduce the recurrence of atrial arrhythmias after catheter ablation for persistent atrial fibrillation. https://www.escardio.org/news/press/press-releases/Digital-twin-technology-helps-reduce-the-recurrence-of-atrial-arrhythmias-after-catheter-ablation-for-persistent-atrial-fibrillation/
- Grandits et al. 2021. Learning atrial fiber orientations and conductivity tensors from intracardiac maps using physics-informed neural networks. https://arxiv.org/abs/2102.10863
- Herrera et al. 2022. Physics-informed neural networks to learn cardiac fiber orientation from multiple electroanatomical maps. https://arxiv.org/abs/2201.12362
- Herrero Martin et al. 2022. EP-PINNs: Cardiac Electrophysiology Characterisation Using Physics-Informed Neural Networks. https://www.frontiersin.org/journals/cardiovascular-medicine/articles/10.3389/fcvm.2021.768419/full
- Ho et al. 2026. Artificial intelligence ECG localization facilitates focused activation mapping and improves outcomes in hemodynamically unstable ventricular tachycardia. https://pmc.ncbi.nlm.nih.gov/articles/PMC12954385/
- Jiang et al. 2024. HyPer-EP: Meta-Learning Hybrid Personalized Models for Cardiac Electrophysiology. https://arxiv.org/abs/2403.15433
- Kivan et al. 2026. Low‐Voltage Area–Guided Ablation for Persistent Atrial Fibrillation: A Meta‐Analysis of Randomized Trials. https://pmc.ncbi.nlm.nih.gov/articles/PMC13778602/
- Magaña et al. 2024. Ensemble learning of the atrial fiber orientation with physics-informed neural networks. https://arxiv.org/abs/2410.23388
- Naghavi et al. 2026. Rapid prediction of cardiac activation in the left ventricle with geometric deep learning: a step towards cardiac resynchronization therapy planning. https://pmc.ncbi.nlm.nih.gov/articles/PMC12992576/
- Prakosa et al. 2018. Personalized virtual-heart technology for guiding the ablation of infarct-related ventricular tachycardia. https://pmc.ncbi.nlm.nih.gov/articles/PMC6400313/
- Qadri et al. 2026. Accounting for uncertainty in computational models of ventricular tachycardia improves ablation guidance. https://pmc.ncbi.nlm.nih.gov/articles/PMC13561879/
- Sacher et al. 2026 (InEurHeart). Computed tomography-guided vs conventional catheter ablation for ventricular tachycardia: the InEurHeart trial. https://pmc.ncbi.nlm.nih.gov/articles/PMC13291909/
- Sahli Costabal et al. 2020. Physics-Informed Neural Networks for Cardiac Activation Mapping. https://www.frontiersin.org/articles/10.3389/fphy.2020.00042/pdf
- Schrotter et al. 2026. A physics-informed eikonal model for simulating arrhythmias in the human heart in real-time. https://www.researchgate.net/publication/396671247_A_Physics-Informed_Eikonal_Model_for_Simulating_Arrhythmias_in_the_Human_Heart_in_Real-Time
- Stanciulescu and Vatasescu 2024. Ventricular Tachycardia Catheter Ablation: Retrospective Analysis and Prospective Outlooks—A Comprehensive Review. https://pmc.ncbi.nlm.nih.gov/articles/PMC10886924/
- Tran et al. 2026. PhysCARD: Physics-Grounded Reaction-Diffusion Learning for Long-Horizon Electrophysiology Simulation in Cardiac Digital Twins. https://arxiv.org/abs/2611.39819
- Vadhavkar et al. 2026. HAPI-EP: Towards Hybrid, Adaptive, and Predictive Digital Twins of Cardiac Electrophysiology. https://arxiv.org/abs/2606.15637
- Yin et al. 2024. DIMON: Learning Solution Operators of Partial Differential Equations on a Diffeomorphic Family of Domains. https://arxiv.org/abs/2402.07250
- Álvarez-Barrientos et al. 2023. Probabilistic learning of the Purkinje network from the electrocardiogram. https://arxiv.org/abs/2312.09887
